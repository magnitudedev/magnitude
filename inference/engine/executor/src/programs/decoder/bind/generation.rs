//! Compile the zero-block decoder's generated entries and bind the templates
//! before device formation. Shapes stand in for unopened tensor allocations.
use super::*;
use crate::{EmbeddingBinding, ReadoutBinding, ReadoutHead};
use seismic::kernel::compile_for_device_with_regime;

fn plan() -> TargetProgramPlan {
    let f16 = Element::f16();
    TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        Vec::new(),
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        seismic::DType::F16,
    )
}

fn binder<E: KernelEntry>(
    spec: &E::Spec,
) -> impl Fn(&TemplateArgBuilder) -> Result<(), StepGraphError> {
    let prepared = compile_for_device_with_regime(
        E::SOURCE_MODULE,
        E::ENTRY_NAME,
        &E::encode_spec(spec),
        E::spec_precision(spec).clone(),
        &crate::offline_verify::cpu_target().device_spec,
        RowRegime::Decode,
    )
    .unwrap_or_else(|e| panic!("{}: {e:?}", E::ENTRY_NAME));
    move |args| {
        let map = args.args.iter().map(|arg| (arg.arg_name(), arg)).collect();
        merge_region_args(0, &prepared.dispatch_layout().region_bindings, &[map]).map(drop)
    }
}

#[test]
fn generation_binds_all_unshaped_decoder_entries() {
    let plan = plan();
    let precision = PrecisionContract::Exact;
    let embedding = compiled_ops::target_embedding_spec(&plan, precision.clone());
    let mut args = TemplateArgBuilder::with_capacity(8);
    args.push_tensor_or_elided("table", None, &[64, 64], false);
    args.push_dynamic_tensor("tokens", DynamicTensorSlot::InputTokens, false);
    args.push_opt_tensor("directory", None, false);
    args.push_scalar_f32("scale", 1.);
    args.push_scalar_f32("eps", 0.);
    args.push_tensor_or_elided("embedded", None, &[1, 64], true);
    args.push_tensor_or_elided("widened", None, &[1, 64], true);
    args.push_dim("X", 64);
    let bind = binder::<entries::embedding_rows::Entry>(&embedding);
    bind(&args).unwrap();
    args.args.pop();
    assert!(
        matches!(bind(&args), Err(StepGraphError::DispatchFailed(message))
        if message.contains("missing explicit dim `X`"))
    );

    let head = compiled_ops::readout_head_spec_from_binding(
        &plan.readout(),
        true,
        None,
        precision.clone(),
    );
    let mut args = TemplateArgBuilder::with_capacity(7);
    args.push_tensor_or_elided("hidden", None, &[1, 1, 64], false);
    args.push_tensor_or_elided("norm", None, &[64], false);
    args.push_tensor_or_elided("weight", None, &[64, 64], false);
    args.push_dynamic_tensor("out_rows", DynamicTensorSlot::ScratchOutRows, false);
    args.push_opt_tensor("weight_scale", None, false);
    args.push_scalar_f32("eps", 1e-6);
    args.push_dynamic_tensor("out", DynamicTensorSlot::OutputLogits, true);
    binder::<entries::readout_head_rows::Entry>(&head)(&args).unwrap();

    for masked in [false, true] {
        let sample = compiled_ops::sample_rows_spec(masked, precision.clone());
        let mut args = TemplateArgBuilder::with_capacity(5);
        args.push_dynamic_tensor("logits", DynamicTensorSlot::OutputLogits, false);
        if masked {
            args.push_dynamic_tensor("mask", DynamicTensorSlot::ScratchMask, false);
        } else {
            args.push_opt_tensor("mask", None, false);
        }
        args.push_dynamic_tensor("draws", DynamicTensorSlot::ScratchDraws, false);
        args.push_dynamic_tensor("tokens", DynamicTensorSlot::OutputSampledTokens, true);
        args.push_dynamic_tensor("status", DynamicTensorSlot::OutputSampledStatus, true);
        binder::<entries::sample_rows::Entry>(&sample)(&args).unwrap();
    }
}

#[test]
fn generation_guards_only_the_active_directory_or_direct_index() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, MonomorphError};
    type Entry = entries::embedding_rows::Entry;
    let source = Entry::SOURCE_MODULE;
    let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
    for (present, fields, logical, valid) in [
        (false, 0, 64, true),
        (false, 1, 65, false),
        (true, 0, 64, false),
        (true, 1, 65, true),
        (true, 2, 65, true),
    ] {
        let spec = compiled_ops::embedding_rows_spec(
            &plan().embedding(),
            false,
            present,
            PrecisionContract::Exact,
        );
        let mut bindings = Entry::encode_spec(&spec);
        bindings.known_dims.extend([
            ("V".into(), 64),
            ("X".into(), logical),
            ("F".into(), fields),
        ]);
        match monomorphize_entry(
            &checked,
            Entry::ENTRY_NAME,
            bindings,
            PrecisionContract::Exact,
        ) {
            Ok(_) => assert!(valid),
            Err(MonomorphError::UnsatisfiedWherePredicate { .. }) => assert!(!valid),
            Err(e) => panic!("{e:?}"),
        }
    }
}

#[test]
fn elided_region_dimension_requires_exact_extent_from_its_own_entry() {
    use seismic::kernel::{DispatchRegionBindings, DispatchRegionDimBinding};
    let project = |extent, divisor| {
        let other = BoundArgTemplate::ElidedShape { name: "input", shape: vec![12] };
        let source = BoundArgTemplate::ElidedShape { name: "input", shape: vec![extent] };
        let bindings = DispatchRegionBindings {
            explicit_dims: vec![DispatchRegionDimBinding {
                region_dim_name: "local_width".into(),
                source: DispatchDimSource::FromTensorExtent {
                    local_idx: 1, orig_port_name: "input".into(), axis: 0, divisor, packed: None,
                },
            }],
            ..Default::default()
        };
        merge_region_args(0, &bindings, &[
            HashMap::from([("input", &other)]),
            HashMap::from([("input", &source)]),
        ])
    };
    for (extent, expected) in [(0, 0), (18, 6)] {
        let args = project(extent, 3).unwrap();
        assert!(matches!(args.as_slice(),
            [BoundArgTemplate::StaticDim { value, .. }] if *value == expected));
    }
    assert!(project(17, 3).is_err());
    assert!(project(18, 0).is_err());
    let packed = DispatchDimSource::FromTensorExtent {
        local_idx: 0, orig_port_name: "history_k".into(), axis: 1, divisor: 2,
        packed: Some(seismic::kernel::DispatchMultiPlaneSpec {
            codes_elems_per_u32: 4, group: 32, coeffs_per_group: 2,
        }),
    };
    assert_eq!(packed.project_extent(&[3, 8]).unwrap(), 16);
    assert!(packed.project_extent(&[3, u64::MAX]).is_err());
}

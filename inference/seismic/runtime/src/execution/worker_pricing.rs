//! Price the actual worker programs using an isolated caller and a complete
//! synthetic service table. No device discovery, compiled native image or
//! issue authority is needed to detect missing symbolic work.
use super::*;
use seismic_codegen::cpu::{CpuIsa, CpuTarget};
use seismic_lang::program::ConstValue;
use seismic_operand::{DialectVersionFloor, PhysicalIdentity};

const SITE: &str = include_str!("../../../../engine/kernels/computations/expert_site.seismic");
const ROUTED: &str = include_str!("../../../../engine/kernels/computations/routed.seismic");

fn caller() -> DeviceSpec {
    let (_, mut caps, limits, _, hierarchy) =
        crate::compile_bridge::x86_64_baseline_device_spec(None).into_parts();
    assert_eq!(hierarchy.execution_domain_ids.len(), 1);
    let cpu = CpuTarget::from_isa(CpuIsa::X86Avx512Vnni);
    caps.packed_dots = cpu.packed_dots;
    caps.matrix_atoms = cpu.matrix_atoms;
    DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "worker-pricing".into(),
        },
        caps,
        limits,
        DialectVersionFloor::CpuIsa {
            arch: cpu.arch,
            simd_lanes: cpu.simd_lanes,
        },
        hierarchy,
    )
    .unwrap()
}

fn price(
    spec: &DeviceSpec,
    entry: &str,
    bindings: &StagedBindings,
) -> Result<GlobalPartitionSearchResult, CompilationError> {
    let physics = spec.calibrate_fixture(|_| Ok(1.0)).unwrap();
    let precision = PrecisionContract::default_fidelity_margin();
    let options = RowRegime::General
        .entry_options(spec, bindings, &precision)?
        .with_admit_quantized_act_i8(entry == "routed_site_project");
    let source = if entry == "block_fwht_256" {
        ROUTED
    } else {
        SITE
    };
    let request = EntryRequest::new(source, entry, bindings, &precision, spec, &options);
    let plan = request.plan_on(
        SearchTarget::Calibrated(&physics),
        SearchPurpose {
            objective: SearchObjective::Optimize,
            ..Default::default()
        },
    )?;
    Ok(plan.selection.complete().search_result)
}

fn shape(dimensions: &[(&str, u32)]) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.known_dims
        .extend(dimensions.iter().map(|&(k, v)| (k.into(), v)));
    b
}

fn check(entry: &str, bindings: StagedBindings) {
    price(&caller(), entry, &bindings)
        .and_then(|result| authorize_selection(&result))
        .unwrap_or_else(|e| panic!("{entry} {bindings:?}: {e}"));
}

#[test]
fn projection() {
    // The BF16 and F32 full widths failed before activation on Zen 4.
    // Include both the shared gate/up record and the down projection.
    for (w, m, k, c) in [
        ("bf16", 1, 64, 64),
        ("f32", 1, 256, 256),
        ("bf16", 4, 128, 128),
        ("q4k@mma16", 1, 512, 512),
        ("q4k@mma16", 1, 512, 256),
        ("q5k@mma16", 4, 256, 256),
    ] {
        let mut b = shape(&[("M", m), ("T", 16), ("K", k), ("C", c)]);
        b.reprs.insert(
            "W".into(),
            seismic_lang::registry::representation(w).unwrap(),
        );
        check("routed_site_project", b);
    }
}

#[test]
fn exact_cpu_panel_preserves_reduction_order() {
    use seismic_schedule::{ReductionOrder, RootExecutionMode, StepNode, WarpRowLayout};
    let spec = caller();
    let mut bindings = shape(&[("M", 1), ("T", 16), ("K", 256), ("C", 256)]);
    bindings.reprs.insert(
        "W".into(),
        seismic_lang::registry::representation("q4k@mma16").unwrap(),
    );
    let entry = RegionEntrySourceSpec {
        source: SITE,
        entry_name: "routed_site_project".into(),
        bindings,
        precision: PrecisionContract::Exact,
        port_wires: vec![],
        barrier_flags: Default::default(),
        shared_input_key: None,
        parallel_domain: Default::default(),
        resource_estimate: Default::default(),
    };
    let (composed, options, alternatives) =
        inspect_entry_alternatives(&entry, RowRegime::General, 1, &spec).unwrap();
    let candidate = alternatives
        .into_iter()
        .find(|candidate| {
            candidate.origin_sub_dags.iter().any(|sub| {
                matches!(
                    &sub.alternative.payload,
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::ContractMultiRowWarp { realization, .. }
                    ) if realization.preserves_exact_order()
                )
            })
        })
        .expect("ordered CPU tile must be admitted");
    let (artifact, _, _, _) = crate::execution::compile::inspect_selected_region(
        &entry.entry_name,
        &composed,
        &candidate.into_execution(0, vec![0]),
        &spec,
        &options,
    )
    .unwrap();
    let [StepNode::Kernel(kernel)] = artifact.step_graph().nodes() else {
        panic!("expected a single projection");
    };
    assert_eq!(
        kernel.multi_row_warp_mapping().unwrap().row_layout,
        WarpRowLayout::LanePerRow
    );
    assert_eq!(
        kernel.coordinate_map().root_mode,
        RootExecutionMode::CooperativeTiledExact
    );
    assert_eq!(kernel.reduction_order(), ReductionOrder::ExactSerial);
    assert!(kernel.requires_exact_math());
}

#[test]
fn activation() {
    // UpActivation::{Silu, Relu2}. The clamped SiLU worker uses 10.
    for (ordinal, gate, clamp) in [(2, true, false), (0, false, false), (2, true, true)] {
        let mut b = shape(&[("N", 16)]);
        b.consts.insert(
            "ACT".into(),
            ConstValue::EnumVariant {
                enum_name: "UpActivation".into(),
                ordinal,
            },
        );
        if clamp {
            b.consts
                .insert("GLU_LIMIT".into(), ConstValue::F32Bits(10.0f32.to_bits()));
        }
        b.optional_ports.insert("gate".into(), gate);
        check("routed_site_activate", b);
    }
}

#[test]
fn join() {
    check("routed_site_join", shape(&[("N", 16)]));
}

#[test]
fn squares() {
    for n in [16, 32, 64] {
        check("routed_site_squares", shape(&[("N", n)]));
    }
}

#[test]
fn inverse() {
    // The fifth worker has no channels but supplies a zero partial.
    for w in [1, 2, 5] {
        check("routed_site_inv_rms", shape(&[("W", w)]));
    }
}

#[test]
fn accumulation() {
    for (norm, n) in [(false, 16), (true, 16), (true, 32), (true, 64)] {
        let mut b = shape(&[("N", n)]);
        b.optional_ports.insert("norm".into(), norm);
        check("routed_site_accumulate", b);
    }
}

#[test]
fn rotation() {
    let mut b = shape(&[("R", 1), ("W", 256)]);
    b.reprs
        .insert("A".into(), seismic_lang::registry::dense(DType::F32));
    check("block_fwht_256", b);
}

#[test]
fn shared_core_needs_its_own_interference_evidence() {
    let mut b = shape(&[("M", 4), ("T", 16), ("K", 128), ("C", 128)]);
    b.reprs
        .insert("W".into(), seismic_lang::registry::dense(DType::BF16));
    let shared = caller().with_cpu_sibling_owners(vec![0]).unwrap();
    let result = price(&shared, "routed_site_project", &b).unwrap();
    let gap = measurement_gap(&shared, &result)
        .unwrap()
        .expect("a complete image can be timed with explicit missing pricing evidence");
    assert!(gap.contains("cpu_sibling_interference"), "{gap}");
    let error = authorize_selection(&result).unwrap_err();
    assert!(
        error.to_string().contains("cpu_sibling_interference"),
        "{error}"
    );
}

#[test]
fn cpu_attention_participant_geometry() {
    let spec = caller();
    let source = include_str!("../../../../engine/kernels/computations/attention.seismic");
    let precision = PrecisionContract::default_fidelity_margin();
    let mut b = shape(&[("M", 1), ("T", 1), ("P", 8), ("S", 16), ("I", 32), ("KV", 1), ("G", 1), ("R", 1)]);
    for name in ["A", "K", "V"] {
        b.reprs.insert(name.into(), seismic_lang::registry::dense(DType::F16));
    }
    for (name, ty) in [("ROTARY_LAYOUT", "RotaryLayout"), ("ROTARY_PLACEMENT", "RotaryPlacement"), ("GATE_FN", "GateFunction")] {
        b.consts.insert(name.into(), ConstValue::EnumVariant { enum_name: ty.into(), ordinal: 0 });
    }
    for name in ["OUTPUT_ROTARY", "STORED_KEY_VALUE", "KEY_ROUNDING", "INTERLEAVED_GATE"] {
        b.consts.insert(name.into(), ConstValue::Bool(name == "INTERLEAVED_GATE"));
    }
    for name in ["fresh_k", "fresh_v", "query_norm", "key_norm", "history_v"] {
        b.optional_ports.insert(name.into(), true);
    }
    for name in ["gate", "value_norm", "sinks", "selection", "selected_rows", "selected"] {
        b.optional_ports.insert(name.into(), false);
    }
    let options = RowRegime::Decode.entry_options(&spec, &b, &precision).unwrap();
    let request = EntryRequest::new(source, "attention_kv", &b, &precision, &spec, &options);
    let plan = request.plan(SearchPurpose {
        objective: SearchObjective::Qualify, ..Default::default()
    }).unwrap();
    assert!(plan.selection.search_result.is_qualification());
    let physics = spec.calibrate_fixture(|_| Ok(1.0)).unwrap();
    let optimized = request.plan_on(SearchTarget::Calibrated(&physics), SearchPurpose::default()).unwrap();
    let outcome = optimized.selection.complete().search_result;
    assert!(!outcome.is_qualification());
}

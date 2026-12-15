use super::*;
use crate::compute::interp::eval_computation;
use crate::compute::lift_ast::lift_monomorphized_entry;
use crate::interp::{InterpArg, InterpTensor};
use seismic_lang::precision::PrecisionBound;
use seismic_lang::program::{StagedBindings, check_module, monomorphize_entry, parse_module};
use seismic_lang::reference_math::ReferenceScalar;

// A reassociated dot can change zero to one. The exact output contains only
// literals. The other output shares the predicate, but has its own sum.
#[test]
fn predicate_controls_exact_store_without_aliasing_independent_sum() {
    let src = r#"
fn choose(x: &[3] f32, w: &[3] f32, flag: &mut [1] f32, out: &mut [1] f32) {
    let dot: f32 = contract for k in 0..3 { (x[k], w[k]) };
    let total: f32 = reduce(Sum) for j in 0..3 { x[j] };
    if dot > 0.0 {
        flag[0] = 1.0;
        out[0] = total;
    } else {
        flag[0] = 0.0;
        out[0] = 0.0;
    }
}
"#;
    let flag = ObservableTarget::MutableParam(2);
    let out = ObservableTarget::MutableParam(3);
    let policy = PrecisionContract::try_per_observable(
        PrecisionBound::fidelity_margin_default(),
        vec![(flag.clone(), vec![PrecisionBound::Exact])],
    )
    .unwrap();
    let checked = check_module(src, &parse_module(src).unwrap()).unwrap();
    let mono = monomorphize_entry(&checked, "choose", StagedBindings::default(), policy).unwrap();
    let lifted = lift_monomorphized_entry(&mono).unwrap();
    let program = &lifted.program;
    let dot = program
        .body
        .stmts
        .iter()
        .find_map(|(_, stmt)| match stmt {
            Statement::Contract(spec) => spec.precision_target.as_ref(),
            _ => None,
        })
        .unwrap();
    let total = program
        .body
        .stmts
        .iter()
        .find_map(|(_, stmt)| match stmt {
            Statement::Reduce {
                precision_target, ..
            } => precision_target.as_ref(),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        *dot,
        ObservableTarget::Shared(Box::new(flag), vec![out.clone()])
    );
    assert_eq!(*total, out);
    assert!(program.precision.exact_for(dot, &program.provenance));
    assert!(!program.precision.exact_for(total, &program.provenance));
    for (id, stmt) in &program.body.stmts {
        match stmt {
            Statement::Contract(_) | Statement::If { .. } => {
                assert!(program.requires_exact_arithmetic(*id))
            }
            Statement::Reduce { .. } => assert!(!program.requires_exact_arithmetic(*id)),
            _ => {}
        }
    }
    let tensor = |xs: &[f32]| InterpArg::Tensor(InterpTensor::from_f32(vec![xs.len()], xs));
    let result = eval_computation(
        program,
        &[
            tensor(&[16777216.0, 1.0, -16777216.0]),
            tensor(&[1.0; 3]),
            tensor(&[1.0]),
            tensor(&[1.0]),
        ],
    );
    let flag = lifted.param_tensors[&mono.entry.schema.parameters[2].id];
    assert_eq!(result.tensors[&flag].data, vec![ReferenceScalar::F32(0)]);

    // Erasing the only consumer invalidates both bindings. The absent
    // consumer must never grant the policy of a fictitious return leaf.
    let mut pruned = lifted.program;
    pruned
        .body
        .stmts
        .retain(|(_, stmt)| !matches!(stmt, Statement::If { .. }));
    pruned.resolve_observables();
    for (_, stmt) in &pruned.body.stmts {
        let target = match stmt {
            Statement::Contract(spec) => &spec.precision_target,
            Statement::Reduce {
                precision_target, ..
            } => precision_target,
            _ => continue,
        };
        assert_eq!(*target, None);
        assert!(pruned.exact_floors.requires_exact(
            &pruned.precision,
            false,
            target.as_ref(),
            &pruned.provenance
        ));
    }
}

fn block(stmts: Vec<(u32, Statement)>) -> ComputationBlock {
    ComputationBlock {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: stmts
            .into_iter()
            .map(|(id, stmt)| (StmtId(id), stmt))
            .collect(),
        yields: vec![],
        local_scratches: vec![],
    }
}

fn val(id: u32) -> PureExpr {
    PureExpr::Val(ValId(id))
}

fn flow(mut block: ComputationBlock, demands: &[(TensorId, ObservableTarget)]) -> Flow {
    let mut flow = Flow::default();
    for (tensor, target) in demands {
        flow.demands
            .entry(Value::Tensor(*tensor))
            .or_default()
            .insert(target.clone());
    }
    visit(&mut block, None, &mut |id, stmt, parent| {
        flow.statement(id, stmt, parent)
    });
    flow.propagate();
    flow
}

#[test]
fn checked_failure_is_exact_even_without_a_return_or_store() {
    let test = Statement::Check { cond: val(3), code: crate::CheckReason::MissingValue };
    let body = Statement::While {
        domain: WorkDomainId(0),
        carries: vec![],
        cond: val(1),
        cond_block: block(vec![]),
        body: block(vec![(1, test)]),
    };
    let f = flow(block(vec![(0, body)]), &[]);
    assert_eq!(f.strict, HashSet::from([
        Value::Control(StmtId(0)), Value::Control(StmtId(1)),
        Value::Scalar(ValId(1)), Value::Scalar(ValId(3)),
    ]));
}

#[test]
fn nested_loops_and_addresses_reach_guards_even_without_carries() {
    let load = Statement::Load {
        scope: ControlScopeId(0),
        tensor: TensorId(0),
        dst: ValId(10),
        indices: vec![val(0)],
        dtype: DType::Bool,
        component: None,
    };
    let store = Statement::Store {
        scope: ControlScopeId(0),
        tensor: TensorId(1),
        indices: vec![val(1)],
        value: val(2),
    };
    let control_loop = Statement::While {
        domain: WorkDomainId(0),
        carries: vec![],
        cond: val(10),
        cond_block: block(vec![(0, load)]),
        body: block(vec![(1, store)]),
    };
    let seq = Statement::SeqFor {
        domain: WorkDomainId(0),
        body: block(vec![(2, control_loop)]),
        axes: vec![IterationDomain::RaggedRange {
            axis: AxisId(1),
            start: val(3),
            end: val(4),
        }],
    };
    let par = Statement::ParFor {
        domain: WorkDomainId(0),
        body: block(vec![(3, seq)]),
        axes: vec![IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Param(ValId(5)),
            end: SymExpr::Param(ValId(6)),
            step: SymExpr::Param(ValId(7)),
        }],
    };
    let target = ObservableTarget::scoped(46, Some(&ObservableTarget::MutableParam(1)));
    let flow = flow(block(vec![(4, par)]), &[(TensorId(1), target.clone())]);
    for value in (0..8)
        .map(|i| Value::Scalar(ValId(i)))
        .chain([Value::Tensor(TensorId(0))])
    {
        assert_eq!(
            flow.demands[&value],
            BTreeSet::from([target.clone()]),
            "{value:?}"
        );
    }
}

#[test]
fn scatter_address_and_chained_span_bounds_are_dependencies() {
    let dst = TensorId(1);
    let reduction = Statement::Reduce {
        iter_domain: IterationDomain::Chained {
            ordinal_axis: AxisId(0),
            elem_axis: AxisId(1),
            source_tag_val: ValId(10),
            segments: vec![IterationDomain::SpanList {
                axis: AxisId(2),
                ranges_tensor: TensorId(0),
                outer_indices: vec![val(0)],
                span_count: SymExpr::Param(ValId(1)),
            }],
        },
        domain: WorkDomainId(0),
        law: CertifiedLaw::ScatterReduce {
            op: ScatterMonoidOp::Add,
            dst,
            indices: vec![val(2)],
            dtype: DType::F32,
            index_certified_unique: false,
        },
        pre_prune_body: None,
        prune: None,
        element_body: ComputationBlock {
            yields: vec![RegionValue::Scalar(val(3), DType::F32)],
            ..block(vec![])
        },
        outputs: vec![],
        exact_floor: false,
        precision_target: None,
    };
    let target = ObservableTarget::MutableParam(1);
    let flow = flow(block(vec![(1, reduction)]), &[(dst, target.clone())]);
    for value in (0..4)
        .map(|i| Value::Scalar(ValId(i)))
        .chain([Value::Tensor(TensorId(0))])
    {
        assert_eq!(
            flow.demands[&value],
            BTreeSet::from([target.clone()]),
            "{value:?}"
        );
    }
}

#[test]
fn ordered_scan_controls_share_state_but_keep_checkpoint_stride_and_tape_address_local() {
    let checkpoint = ObservableTarget::Checkpoint(0);
    let tape = ObservableTarget::MutableParam(1);
    let step = ComputationBlock {
        params: vec![RegionParam::Scalar(ValId(10), DType::F32)],
        yields: vec![RegionValue::Scalar(val(11), DType::F32)],
        ..block(vec![(
            1,
            Statement::If {
                cond: val(0),
                then_block: block(vec![]),
                else_block: block(vec![]),
                joins: vec![(
                    RegionParam::Scalar(ValId(11), DType::F32),
                    RegionValue::Scalar(val(10), DType::F32),
                    RegionValue::Scalar(val(1), DType::F32),
                )],
            },
        )])
    };
    let scan = Statement::Scan {
        domain: WorkDomainId(0),
        iter_domain: IterationDomain::RaggedRange {
            axis: AxisId(0),
            start: val(2),
            end: val(3),
        },
        law: RecurrenceLaw::OrderedStep {
            state_dtypes: vec![DType::F32],
            step_body: step,
        },
        segment_reset: Some(val(4)),
        state_in: vec![RegionValue::Scalar(val(5), DType::F32)],
        state_out: vec![RegionParam::Scalar(ValId(12), DType::F32)],
        tape_outputs: vec![TapeOutputDesc {
            tensor: TensorId(1),
            indices: vec![val(6)],
            dtype: DType::F32,
            precision_target: None,
        }],
        checkpoints: vec![CheckpointDesc {
            tensor: TensorId(0),
            stride_steps: Some(SymExpr::Param(ValId(7))),
            target: checkpoint.clone(),
        }],
        exact_floor: false,
        state_precision_target: None,
    };
    let flow = flow(block(vec![(0, scan)]), &[(TensorId(1), tape.clone())]);
    let both = BTreeSet::from([checkpoint.clone(), tape.clone()]);
    assert_eq!(flow.targets(StmtId(0)), both);
    for i in 0..6 {
        assert_eq!(flow.demands[&Value::Scalar(ValId(i))], both, "val {i}");
    }
    assert_eq!(
        flow.demands[&Value::Scalar(ValId(6))],
        BTreeSet::from([tape])
    );
    assert_eq!(
        flow.demands[&Value::Scalar(ValId(7))],
        BTreeSet::from([checkpoint])
    );
}

#[test]
fn lexical_floors_follow_helper_and_let_without_creating_checkpoints() {
    let src = r#"
exact fn reference(x: f32) -> f32 { exp(x) }
fn scoped(x: f32, y: &mut [1] f32) {
    let a = reference(x);
    let b = rsqrt(x);
    exact let c = exp(b);
    let d = exp(x);
    y[0] = a + c + d;
}
"#;
    let checked = check_module(src, &parse_module(src).unwrap()).unwrap();
    let mono = monomorphize_entry(
        &checked,
        "scoped",
        StagedBindings::default(),
        PrecisionContract::default_fidelity_margin(),
    )
    .unwrap();
    let program = lift_monomorphized_entry(&mono).unwrap().program;
    assert!(program.exact_floors.exact_targets.is_empty());
    let math: Vec<_> = program
        .body
        .stmts
        .iter()
        .filter_map(|(sid, stmt)| match stmt {
            Statement::Let {
                expr: PureExpr::Math { .. },
                ..
            } => Some(program.requires_exact_arithmetic(*sid)),
            _ => None,
        })
        .collect();
    // Exact helper, predecessor of an exact let, exact let, independent exp.
    assert_eq!(math, [true, true, true, false]);
}

#[test]
fn storage_windows_keep_overlap_local_and_include_decode_coefficients() {
    use crate::{StorageAccess, StorageId};
    use seismic_lang::registry::{dense, representation};
    let view = |offset, extent, stride, generation| PhysicalView {
        storage: StorageId(0),
        repr: dense(DType::F32),
        decoded_dtype: DType::F32,
        extents: vec![SymExpr::Const(extent)],
        strides: vec![SymExpr::Const(stride)],
        byte_offset: SymExpr::Const(offset),
        generation,
        access: StorageAccess::DeviceReadWrite,
        slab: None,
    };
    let left = view(4, 2, -1, 0);
    let right = view(8, 2, 1, 0);
    let whole = view(0, 4, 1, 0);
    let next = view(0, 1, 1, 1);
    assert_eq!(decoding_window(&left), Some(0..64));
    assert_eq!(decoding_window(&right), Some(64..128));
    let mut prov = DeclaredProvenance::default();
    let mut flow = Flow::default();
    let views = [left, right, whole, next].into_iter().enumerate().map(|(i, view)| {
        let id = TensorId(i as u32);
        let target = ObservableTarget::result(id.0);
        prov.record_tensor_write(id.0, target.clone());
        flow.demands.entry(Value::Tensor(id)).or_default().insert(target);
        ViewDecl::Physical {
            id, view, role: TensorRole::Output,
            layout: TractableLayout {
                modes: Vec::new(), is_canonical_contiguous: false, min_origin_align_bytes: 4,
            },
            granularity: WriteGranularity {
                data_word_elems: 1, data_word_bytes: 4,
                scale_block_elems: None, scale_block_bytes: None, packed_axis: None,
            },
        }
    }).collect::<Vec<_>>();
    flow.strict.insert(Value::Tensor(TensorId(0)));
    flow.storage_aliases(&views, &mut prov);
    flow.propagate();
    let [l, r, w, n] = [0, 1, 2, 3].map(ObservableTarget::result);
    assert_eq!(prov.aliased_targets(&l), vec![l.clone(), w.clone()]);
    assert_eq!(prov.aliased_targets(&n), vec![n.clone()]);
    assert_eq!(flow.demands[&Value::Tensor(TensorId(0))], BTreeSet::from([l, w, n]));
    assert!(flow.strict.contains(&Value::Tensor(TensorId(2))));
    assert!(!flow.strict.contains(&Value::Tensor(TensorId(1))));
    assert!(!flow.demands[&Value::Tensor(TensorId(0))].contains(&r));

    let mut quant = view(0, 1, 1, 0);
    quant.repr = representation("gguf_q8_0").unwrap();
    // Even a single lane depends on the F16 scale of its 32-code packet.
    assert_eq!(decoding_window(&quant), Some(0..34 * 8));
    quant.byte_offset = SymExpr::Param(ValId(0));
    assert_eq!(decoding_window(&quant), None);
    quant.extents = vec![SymExpr::Const(0)];
    assert_eq!(decoding_window(&quant), Some(0..0));
}

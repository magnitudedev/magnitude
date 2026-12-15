//! Stage 1 — Lane A Semantic Foundation Tests:
//! 1. Scoped per-`EntryInstanceId` `ValEquiv` normalization & fact isolation across multi-entry regions.
//! 2. Wired-view dim unification emitting pre-union `ProofObligation::DimEqual` witnesses (Astra m8jfs8 / marg6y).
//! 3. Full `PlanGraph` op coverage (`Contract`, `Reduce`, `Scan`, `Map`, `IndexedAccess`, `OrderedRegion`)
//!    with rich typed payloads and generated `ProofObligation`s.
//! 4. `EmittedGraphAnalysis::verify_realization_bijection` distinguishing N:M origin coverage
//!    (fusion, fission, protocol, checked elimination) from 1:1 per-launch physical SMEM/storage bijection,
//!    failing closed on unaccounted origins, illegal eliminations, or SMEM/storage divergence.

mod common;

use seismic_lang::precision::{ObservableTarget, PrecisionContract};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_lang::program::{
    DeclaredProvenance, ExactFloorSet, TractableLayout, WriteGranularity,
};
use seismic_loop_ir::compute::{EntryInstanceId, OriginEffect, OriginRole};
use seismic_loop_ir::compute::{
    ComputationBlock, CertifiedLaw, ContractAxis, ContractEpilogue, ContractOperand, ContractSpec,
    IterationDomain, Computation, RecurrenceLaw, ReduceOutput, ScatterMonoidOp, Statement,
    ViewDecl,
};
use seismic_loop_ir::{
    AxisId, ControlScopeId, PhysicalView, PureBinaryOp, PureExpr, RegionParam, RegionValue,
    StmtId, StorageAccess, StorageId, SymExpr, TensorId, TensorRole, ValId, WorkDomainId,
    WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::DeviceSpec;
use seismic_schedule::planning::plan_graph::{
    build_plan_graph_for_device_spec, build_plan_graph_from_composed_for_device_spec,
    IndexedAccessCollisionLaw, OrderedRegionSemantics, OriginCoverageEntry, OriginCoverageKind,
};
use seismic_schedule::planning::region_compose::compose_region_for_device_spec;
use seismic_schedule::planning::{
    EmittedLaunchBijection, EntryPortBinding, EntryResourceEstimate, ParallelDomainSummary,
    ProofObligation, RegionDispatchRegime, RegionEntryInput, RegionPortTarget, RegionValueId,
    EmittedGraphAnalysis, ScheduledOpKind, ScheduledTarget,
};
use seismic_schedule::StepNodeId;

fn test_target_cuda() -> DeviceSpec {
    common::sm86_device_spec()
}

fn f32_repr() -> seismic_lang::ids::RepresentationId {
    representation("f32").expect("builtin f32 repr")
}

fn u32_repr() -> seismic_lang::ids::RepresentationId {
    representation("u32").expect("builtin u32 repr")
}

fn make_physical_view(
    id: TensorId,
    storage: StorageId,
    dtype: DType,
    extents: Vec<SymExpr>,
    strides: Vec<SymExpr>,
    role: TensorRole,
    min_origin_align_bytes: u32,
) -> ViewDecl {
    let repr = if dtype == DType::U32 {
        u32_repr()
    } else {
        f32_repr()
    };
    ViewDecl::Physical {
        id,
        view: PhysicalView {
            storage,
            repr,
            decoded_dtype: dtype,
            extents,
            strides,
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: match role {
                TensorRole::Input => StorageAccess::DeviceRead,
                TensorRole::Output | TensorRole::InOut | TensorRole::Scratch => {
                    StorageAccess::DeviceReadWrite
                }
            },
            slab: None,
        },
        layout: TractableLayout {
            modes: Vec::new(),
            is_canonical_contiguous: true,
            min_origin_align_bytes,
        },
        granularity: WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: dtype.bytes().max(1) as u32,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        },
        role,
    }
}

fn empty_block(scope: ControlScopeId, domain: WorkDomainId) -> ComputationBlock {
    ComputationBlock {
        scope,
        domain,
        params: Vec::new(),
        stmts: Vec::new(),
        yields: Vec::new(),
        local_scratches: Vec::new(),
    }
}

fn make_program(
    source_hash: u64,
    params: Vec<RegionParam>,
    views: Vec<ViewDecl>,
    stmts: Vec<(StmtId, Statement)>,
    work_domains: Vec<WorkDomainRecord>,
) -> Computation {
    Computation {
        dim_facts: Default::default(),
        extent_bounds: Vec::new(),
        source_hash,
        params,
        views,
        rings: Vec::new(),
        lease_params: Vec::new(),
        lease_returns: Vec::new(),
        body: ComputationBlock {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts,
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(Vec::new()),
        use_edges: Vec::new(),
        precision: PrecisionContract::default_fidelity_margin(),
        exact_floors: ExactFloorSet::default(),
        provenance: DeclaredProvenance::default(),
        work_domains,
    }
}

/// Build a simple 1-entry program with a local scalar param `ValId(0)` (M), a local
/// scalar param `ValId(1)` (entry-local dim), and an optional constant `Let` binding.
fn make_wired_entry_program(
    source_hash: u64,
    in_is_mut: bool,
    out_is_mut: bool,
    local_const_w: Option<u32>,
) -> Computation {
    let m = ValId(0);
    let local_dim = ValId(1);
    let c_w = ValId(2);
    let load_val = ValId(3);

    let views = vec![
        make_physical_view(
            TensorId(0),
            StorageId(0),
            DType::F32,
            vec![SymExpr::Param(m), SymExpr::Const(16)],
            vec![SymExpr::Const(16), SymExpr::Const(1)],
            if in_is_mut {
                TensorRole::InOut
            } else {
                TensorRole::Input
            },
            16,
        ),
        make_physical_view(
            TensorId(1),
            StorageId(1),
            DType::F32,
            vec![SymExpr::Param(m), SymExpr::Const(16)],
            vec![SymExpr::Const(16), SymExpr::Const(1)],
            if out_is_mut {
                TensorRole::Output
            } else {
                TensorRole::InOut
            },
            16,
        ),
    ];

    let mut stmts = Vec::new();
    if let Some(w_val) = local_const_w {
        stmts.push((
            StmtId(1),
            Statement::Let {
                dst: c_w,
                dtype: DType::U32,
                expr: PureExpr::Const(ReferenceScalar::U32(w_val)),
            },
        ));
    }
    stmts.push((
        StmtId(2),
        Statement::ParFor {
            domain: WorkDomainId(1),
            axes: vec![
                IterationDomain::Range {
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: SymExpr::Param(m),
                    step: SymExpr::Const(1),
                },
                IterationDomain::Range {
                    axis: AxisId(1),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(16),
                    step: SymExpr::Const(1),
                },
            ],
            body: ComputationBlock {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: Vec::new(),
                stmts: vec![
                    (
                        StmtId(3),
                        Statement::Load {
                            scope: ControlScopeId(1),
                            dst: load_val,
                            tensor: TensorId(0),
                            indices: vec![
                                PureExpr::Axis(AxisId(0)),
                                PureExpr::Axis(AxisId(1)),
                            ],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(4),
                        Statement::Store {
                            scope: ControlScopeId(1),
                            tensor: TensorId(1),
                            indices: vec![
                                PureExpr::Axis(AxisId(0)),
                                PureExpr::Axis(AxisId(1)),
                            ],
                            value: PureExpr::Val(load_val),
                        },
                    ),
                ],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
    ));

    make_program(
        source_hash,
        vec![
            RegionParam::Scalar(m, DType::U32),
            RegionParam::Scalar(local_dim, DType::U32),
            RegionParam::Tensor(TensorId(0)),
            RegionParam::Tensor(TensorId(1)),
        ],
        views,
        stmts,
        vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    )
}

#[test]
fn ordered_scan_propagates_all_tape_demands_through_aliases_and_epilogue_stores() {
    use seismic_loop_ir::compute::TapeOutputDesc;
    let mut program = make_wired_entry_program(42, false, true, None);
    let target = ObservableTarget::scoped(7, Some(&ObservableTarget::MutableParam(3)));
    program.exact_floors.exact_targets = vec![ObservableTarget::scoped(7, None)];
    program.provenance.record_tensor_write(1, target.clone());
    let tape_target = ObservableTarget::MutableParam(2);
    program.provenance.record_tensor_write(0, tape_target.clone());

    // The scan reads a different logical view of the same bytes that the
    // producer wrote. No return statement or output_tensor shortcut links them.
    for tensor in [2, 3] {
        program.views.push(make_physical_view(
            TensorId(tensor), StorageId(2), DType::F32, vec![SymExpr::Const(16)],
            vec![SymExpr::Const(1)], TensorRole::Scratch, 4,
        ));
    }
    let mut epilogue = empty_block(ControlScopeId(2), WorkDomainId(2));
    epilogue.stmts.push((StmtId(12), Statement::Store {
        scope: ControlScopeId(2), tensor: TensorId(2),
        indices: vec![PureExpr::Axis(AxisId(0))], value: PureExpr::Val(ValId(10)),
    }));
    let operand = |tensor| ContractOperand {
        tensor: TensorId(tensor), access_map: vec![], use_repr: f32_repr(),
        input_transform: None, exact_floor: false, aux_planes: vec![],
    };
    let producer = Statement::Contract(ContractSpec {
        domain: WorkDomainId(2), batch_axes: vec![], m_axes: vec![], n_axes: vec![],
        k_axes: vec![ContractAxis { axis: AxisId(4), extent: SymExpr::Const(16) }],
        lhs: operand(4), rhs: operand(5), accum_dtype: DType::F32,
        outputs: vec![(ValId(10), DType::F32)],
        epilogue: Some(ContractEpilogue { body: epilogue, accum_val: ValId(10), output_tensor: None }),
        exact_floor: false, precision_target: Some(ObservableTarget::result(0)),
    });
    let range = IterationDomain::Range {
        axis: AxisId(2), start: SymExpr::Const(0),
        end: SymExpr::Const(16), step: SymExpr::Const(1),
    };
    let mut step_body = empty_block(ControlScopeId(3), WorkDomainId(3));
    step_body.stmts.push((StmtId(13), Statement::Load {
        scope: ControlScopeId(3), dst: ValId(11), tensor: TensorId(3),
        indices: vec![PureExpr::Axis(AxisId(2))], component: None, dtype: DType::F32,
    }));
    step_body.yields.push(RegionValue::Scalar(PureExpr::Val(ValId(11)), DType::F32));
    let scan = Statement::Scan {
        domain: WorkDomainId(3), iter_domain: range.clone(),
        law: RecurrenceLaw::OrderedStep { state_dtypes: vec![DType::F32], step_body },
        segment_reset: None, state_in: vec![], state_out: vec![], checkpoints: vec![],
        tape_outputs: vec![TapeOutputDesc {
            tensor: TensorId(0), indices: vec![PureExpr::Axis(AxisId(2))],
            dtype: DType::F32, precision_target: None,
        }],
        exact_floor: false, state_precision_target: None,
    };
    let scatter = Statement::Reduce {
        domain: WorkDomainId(4), iter_domain: range,
        law: CertifiedLaw::ScatterReduce {
            dst: TensorId(1), op: ScatterMonoidOp::Add, indices: vec![PureExpr::Axis(AxisId(2))],
            dtype: DType::F32, index_certified_unique: false,
        },
        element_body: empty_block(ControlScopeId(4), WorkDomainId(4)),
        pre_prune_body: None, prune: None, outputs: vec![], exact_floor: false, precision_target: None,
    };
    program.body.stmts.insert(0, (StmtId(10), producer));
    program.body.stmts.insert(1, (StmtId(11), scan));
    program.body.stmts.push((StmtId(14), scatter));
    program.resolve_observables();
    let Statement::Contract(spec) = &program.body.stmts[0].1 else { unreachable!() };
    assert!(spec.exact_floor);
    let Statement::Scan { tape_outputs, exact_floor, .. } = &program.body.stmts[1].1 else { unreachable!() };
    assert!(*exact_floor);
    let subjects = program.provenance.aliased_targets(tape_outputs[0].precision_target.as_ref().unwrap());
    assert!(subjects.contains(&target) && subjects.contains(&tape_target));
    assert_eq!(program.provenance.tensor_demands[&2], program.provenance.tensor_demands[&3]);
    assert!(matches!(program.body.stmts.last().unwrap().1,
        Statement::Reduce { exact_floor: true, .. }
    ));
}

#[test]
fn composed_precision_scopes_shared_producers_without_constraining_disjoint_outputs() {
    use seismic_lang::precision::PrecisionBound;
    use seismic_lang::program::{StagedBindings, check_module, monomorphize_entry, parse_module};
    use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;

    let source = r#"
fn branches<dim M, dim N, dim K>(
    x: &[M, K] f32, w: &[N, K] f32, other: &[N, K] f32,
    y: &mut [M, N] f32, z: &mut [M, N] f32, state: &mut [M, N] f32,
) {
    par for (row, col) in (0..M, 0..N) {
        let shared: f32 = contract for k in 0..K { (x[row, k], w[col, k]) };
        let independent: f32 = contract for k in 0..K { (x[row, k], other[col, k]) };
        y[row, col] = shared;
        z[row, col] = independent;
        state[row, col] = shared + 1.0;
    }
}
"#;
    let module = check_module(source, &parse_module(source).unwrap()).unwrap();
    let state = ObservableTarget::MutableParam(5);
    let precision = PrecisionContract::try_per_observable(
        PrecisionBound::fidelity_margin_default(), [(state.clone(), vec![PrecisionBound::Exact])]
    ).unwrap();
    let mono = monomorphize_entry(&module, "branches", StagedBindings::default(), precision).unwrap();
    let program = lift_monomorphized_entry(&mono).unwrap().program;
    let Statement::ParFor { body, .. } = &program.body.stmts[0].1 else { panic!("expected parallel body") };
    let contracts = body.stmts.iter().filter_map(|(_, stmt)| match stmt {
        Statement::Contract(c) => c.precision_target.as_ref(),
        _ => None,
    }).collect::<Vec<_>>();
    assert_eq!(contracts.len(), 2);
    assert!(program.precision.exact_for(contracts[0], &program.provenance));
    assert!(!program.precision.exact_for(contracts[1], &program.provenance));
    assert_eq!(contracts[1], &ObservableTarget::MutableParam(4));
    assert!(!program.precision.exact_for(&ObservableTarget::MutableParam(3), &program.provenance));
}

#[test]
fn composed_precision_scopes_repeated_entries_and_meets_shared_writes() {
    use seismic_lang::precision::{Finite, PrecisionBound};
    let target = test_target_cuda();
    let local = ObservableTarget::MutableParam(3);
    let make = |name: &str, exact: bool, noise: f64| {
        let mut program = make_wired_entry_program(100, false, true, None);
        program.precision = if exact {
            PrecisionContract::Exact
        } else {
            PrecisionContract::relative_rms(0.003).unwrap()
                .intersect(&PrecisionContract::default_fidelity_margin())
        };
        program.provenance.record_tensor_write(1, local.clone());
        program.provenance.set_weight_noise(local.clone(), Finite::new(noise).unwrap());
        program.result = RegionValue::Tuple(vec![
            RegionValue::Tensor(TensorId(1)),
            RegionValue::Scalar(PureExpr::Const(ReferenceScalar::U32(1)), DType::U32),
        ]);
        RegionEntryInput {
            entry_name: "copy".into(),
            bindings_signature: "copy".into(),
            program,
            port_bindings: [(0, "input"), (1, name)].into_iter().map(|(id, port)| EntryPortBinding {
                local_tensor: TensorId(id),
                port_name: port.into(),
                target: RegionPortTarget::External { name: port.into(), is_mut: id == 1 },
            }).collect(),
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("M".into()),
                col_extent: Some("16".into()),
                row_owned_cta: true,
            },
            resource_estimate: EntryResourceEstimate { smem_bytes: 0, regs_per_thread: 16 },
        }
    };
    let entries = [make("a", false, 0.04), make("b", true, 0.005), make("b", false, 0.001)];
    let composed = compose_region_for_device_spec(&entries, RegionDispatchRegime::General, &target).unwrap();
    let program = &composed.program;
    let policy = &program.precision;
    let prov = &program.provenance;
    let target_for = |i| ObservableTarget::scoped(i, Some(&local));
    assert!(!policy.is_exact());
    assert!(!policy.exact_for(&target_for(0), prov));
    assert!(policy.exact_for(&target_for(1), prov));
    assert!(policy.exact_for(&target_for(2), prov));
    assert!(policy.exact_for(&ObservableTarget::scoped(2, Some(&ObservableTarget::result(0))), prov));
    let required = policy.required_observables(prov);
    for entry in 0..3 {
        assert!(required.contains(&ObservableTarget::scoped(entry, Some(&ObservableTarget::result(1)))));
        assert!(!required.contains(&ObservableTarget::scoped(entry, None)));
    }
    let bounds = policy.effective_bounds_for(&target_for(0), prov);
    assert!(bounds.iter().any(|b| matches!(b, PrecisionBound::RelativeRms(_))));
    assert!(bounds.iter().any(|b| matches!(b, PrecisionBound::FidelityMargin { .. })));
    assert_eq!(prov.weight_noise_for(&target_for(0)), Some(0.04));
    assert_eq!(prov.weight_noise_for(&target_for(1)), Some(0.005));
    assert_eq!(prov.weight_noise_for(&target_for(2)), Some(0.001));
    let graph = build_plan_graph_from_composed_for_device_spec(&composed, &target, Some(1), None, None, None).unwrap();
    let exact = graph.ops.iter().filter_map(|op| match &op.kind {
        ScheduledOpKind::Map(map) => Some(map.exact_required),
        _ => None,
    }).collect::<Vec<_>>();
    assert_eq!(exact, [false, true, true]);

    // A separate exact consumer must constrain its relaxed producer through
    // the wire, without aliasing the original and final output storage.
    let producer = make("temporary", false, 0.02);
    let mut consumer = make("final", true, 0.001);
    consumer.port_bindings[0].target = RegionPortTarget::External {
        name: "temporary".into(), is_mut: false,
    };
    let wired = compose_region_for_device_spec(
        &[producer, consumer], RegionDispatchRegime::General, &target,
    ).unwrap();
    let graph = build_plan_graph_from_composed_for_device_spec(
        &wired, &target, Some(1), None, None, None,
    ).unwrap();
    assert_eq!(graph.maps().map(|(_, map)| map.exact_required).collect::<Vec<_>>(), [true, true]);
    assert!(!wired.program.provenance.aliased_targets(&target_for(0)).contains(&target_for(1)));
}

#[test]
fn scalar_forwarding_retains_the_producer_floor_and_statement_identity() {
    let make = |producer: bool| {
        let mut program = make_wired_entry_program(7, false, true, None);
        let name = if producer { "producer" } else { "consumer" };
        if producer {
            program.precision = PrecisionContract::Exact;
        }
        program.provenance.record_tensor_write(1, ObservableTarget::MutableParam(1));
        let wire = RegionPortTarget::Intermediate {
            value_id: RegionValueId(0),
            is_producer: producer,
            escaped_external: false,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        };
        let external = RegionPortTarget::External { name: name.into(), is_mut: !producer };
        let targets = if producer { [external, wire] } else { [wire, external] };
        RegionEntryInput {
            entry_name: name.into(),
            bindings_signature: name.into(),
            program,
            port_bindings: targets.into_iter().enumerate().map(|(i, target)| EntryPortBinding {
                local_tensor: TensorId(i as u32), port_name: format!("t{i}"), target,
            }).collect(),
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("M".into()), col_extent: Some("16".into()), row_owned_cta: true,
            },
            resource_estimate: EntryResourceEstimate { smem_bytes: 0, regs_per_thread: 16 },
        }
    };
    let region = compose_region_for_device_spec(
        &[make(true), make(false)], RegionDispatchRegime::General, &test_target_cuda(),
    ).unwrap();
    let [(_, Statement::ParFor { body, .. })] = region.program.body.stmts.as_slice() else {
        panic!("expected a single fused row loop");
    };
    let sid = region.instances[0].stmt_remap[&StmtId(4)];
    let (_, Statement::Let { dst, .. }) = body.stmts.iter().find(|(id, _)| *id == sid).unwrap()
        else { panic!("elision must keep the defining statement as a scalar") };
    let target = ObservableTarget::scoped(0, Some(&ObservableTarget::MutableParam(1)));
    assert_eq!(region.program.provenance.scalar_results[&target], [dst.0]);
    assert!(region.program.requires_exact_arithmetic(sid));
    assert!(!region.program.requires_exact_arithmetic(region.instances[1].stmt_remap[&StmtId(4)]));
}

#[test]
fn nested_regions_preserve_local_policy_scalar_results_and_internal_writes() {
    let device = test_target_cuda();
    let local = ObservableTarget::MutableParam(9);
    let make = |name: &str, exact: bool| {
        let mut program = make_wired_entry_program(100, false, true, None);
        program.precision = if exact { PrecisionContract::Exact } else { PrecisionContract::default() };
        program.exact_floors.whole_entry = exact;
        program.provenance.record_tensor_write(1, local.clone());
        program.result = RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::U32);
        RegionEntryInput {
            entry_name: name.into(),
            bindings_signature: name.into(),
            program,
            port_bindings: [(0, "input"), (1, name)].into_iter().map(|(id, port)| EntryPortBinding {
                local_tensor: TensorId(id),
                port_name: port.into(),
                target: RegionPortTarget::External { name: port.into(), is_mut: id == 1 },
            }).collect(),
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("M".into()), col_extent: Some("16".into()), row_owned_cta: true,
            },
            resource_estimate: EntryResourceEstimate { smem_bytes: 0, regs_per_thread: 16 },
        }
    };

    let mut unknown = make("unknown", false);
    unknown.program.provenance.tensor_writes.clear();
    let mut inner = compose_region_for_device_spec(
        &[make("a", false), make("b", true), unknown], RegionDispatchRegime::General, &device,
    ).unwrap();
    // View role and ABI position are insufficient to infer a source ordinal.
    assert!(!inner.program.provenance.tensor_writes.contains_key(&inner.external_tensors["unknown"].0));

    // The intermediate remains covered by the original schema, even when
    // hidden from the surrounding call. No outer parameter names it.
    let internal = inner.external_tensors.remove("b").unwrap();
    inner.program.params.retain(|param| *param != RegionParam::Tensor(internal));
    inner.program.body.local_scratches.push(internal);
    for view in &mut inner.program.views {
        if let ViewDecl::Physical {id, role, ..} = view {
            if *id == internal { *role = TensorRole::Scratch; }
        }
    }
    let scalar = inner.instances[1].val_remap[&ValId(1)];
    let outer_input = RegionEntryInput {
        program: inner.program,
        port_bindings: inner.external_tensors.into_iter().map(|(name, local_tensor)| EntryPortBinding {
            local_tensor,
            port_name: name.clone(),
            target: RegionPortTarget::External { is_mut: name != "input", name },
        }).collect(),
        ..make("outer", false)
    };
    let outer = compose_region_for_device_spec(
        &[outer_input], RegionDispatchRegime::General, &device,
    ).unwrap();
    let nested = |entry, leaf: &ObservableTarget| {
        ObservableTarget::scoped(0, Some(&ObservableTarget::scoped(entry, Some(leaf))))
    };
    let prog = &outer.program;
    let prov = &prog.provenance;
    let exact = nested(1, &local);
    let relaxed = nested(0, &local);
    assert!(prog.precision.exact_for(&exact, prov));
    assert!(!prog.precision.exact_for(&relaxed, prov));
    assert!(prog.exact_floors.applies_to(Some(&exact), prov));
    assert!(!prog.exact_floors.applies_to(Some(&relaxed), prov));
    let mapped = &outer.instances[0];
    assert_eq!(prov.tensor_writes[&mapped.tensor_remap[&internal].0], vec![exact]);
    assert_eq!(prov.scalar_results[&nested(1, &ObservableTarget::result(0))],
        vec![mapped.val_remap[&scalar].0]);
}

#[test]
fn multi_entry_region_preserves_entry_local_known_consts_without_leaking_and_emits_pre_union_dim_equal()
{
    let target = test_target_cuda();
    let p0 = make_wired_entry_program(0x1001, false, true, Some(128));
    let p1 = make_wired_entry_program(0x1002, false, true, None);

    let entries = vec![
        RegionEntryInput {
            entry_name: "entry_prod".to_string(),
            bindings_signature: "prod(W=128)".to_string(),
            program: p0,
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: TensorId(0),
                    port_name: "x".to_string(),
                    target: RegionPortTarget::External {
                        name: "x".to_string(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: TensorId(1),
                    port_name: "mid".to_string(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(0),
                        is_producer: true,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
            ],
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("M".to_string()),
                col_extent: Some("16".to_string()),
                row_owned_cta: true,
            },
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 0,
                regs_per_thread: 32,
            },
        },
        RegionEntryInput {
            entry_name: "entry_cons".to_string(),
            bindings_signature: "cons(dynamic)".to_string(),
            program: p1,
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: TensorId(0),
                    port_name: "mid".to_string(),
                    target: RegionPortTarget::Intermediate {
                        value_id: RegionValueId(0),
                        is_producer: false,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: TensorId(1),
                    port_name: "y".to_string(),
                    target: RegionPortTarget::External {
                        name: "y".to_string(),
                        is_mut: true,
                    },
                },
            ],
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("M".to_string()),
                col_extent: Some("16".to_string()),
                row_owned_cta: true,
            },
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 0,
                regs_per_thread: 32,
            },
        },
    ];

    let mut composed =
        compose_region_for_device_spec(&entries, RegionDispatchRegime::Decode { batch_m: 1 }, &target)
        .expect("compose_region should succeed");

    let e0 = EntryInstanceId(0);
    let e1 = EntryInstanceId(1);

    // 1. Entry 0's IR-extracted local constant (`ValId(2) == 128`) is preserved and NEVER leaks to Entry 1.
    assert_eq!(composed.val_equiv.entry_known_const(e0, ValId(2)), Some(128));
    assert_eq!(composed.val_equiv.entry_known_const(e1, ValId(2)), None);

    // Explicitly record an entry-local dynamic fact (`W = 64`) on Entry 0's local `ValId(1)`:
    // Entry 0 keeps it, Entry 1's unrelated `ValId(1)` MUST NOT observe it.
    composed.val_equiv.record_entry_const(e0, ValId(1), 64);
    composed.val_equiv.record_entry_bounds(e0, ValId(1), Some(32), Some(128));
    composed.val_equiv.record_entry_divisibility(e0, ValId(1), 16);

    assert_eq!(composed.val_equiv.entry_known_const(e0, ValId(1)), Some(64));
    assert_eq!(composed.val_equiv.entry_known_const(e1, ValId(1)), None);
    assert_eq!(composed.val_equiv.entry_bounds(e1, ValId(1)), None);
    assert_eq!(composed.val_equiv.entry_divisibility(e1, ValId(1)), None);

    // Composed `ValId` lookup also keeps Entry 0 and Entry 1's unwired dims isolated.
    let e0_local1_composed = composed.instances[0].val_remap[&ValId(1)];
    let e1_local1_composed = composed.instances[1].val_remap[&ValId(1)];
    assert_ne!(e0_local1_composed, e1_local1_composed);
    assert_eq!(composed.val_equiv.known_const_of(e0_local1_composed), Some(64));
    assert_eq!(composed.val_equiv.known_const_of(e1_local1_composed), None);

    // 2. Wired-view dim unification MUST emit `ProofObligation::DimEqual` with two independent
    //    PRE-UNION ABI expressions (`lhs != rhs`) — never collapsing to tautological `M == M`!
    let e0_m = composed.instances[0].val_remap[&ValId(0)];
    let e1_m = composed.instances[1].val_remap[&ValId(0)];
    assert_ne!(e0_m, e1_m, "pre-union composed ValIds for M and M' must be distinct");

    let dim_eq = composed
        .proof_obligations
        .iter()
        .find_map(|obl| match obl {
            ProofObligation::DimEqual { origin, lhs, rhs } => Some((origin, lhs, rhs)),
            _ => None,
        })
        .expect("wired view must emit ProofObligation::DimEqual");
    assert_ne!(
        dim_eq.1, dim_eq.2,
        "DimEqual must preserve distinct pre-union ABI expressions (never tautological M == M)"
    );
    assert_eq!(dim_eq.1, &SymExpr::Param(e0_m));
    assert_eq!(dim_eq.2, &SymExpr::Param(e1_m));

    // Proof-to-parameter map survives elision & canonicalization:
    assert_eq!(
        composed.val_equiv.composed_val_abi_origin(e0_m),
        Some((e0, ValId(0)))
    );
    assert_eq!(
        composed.val_equiv.composed_val_abi_origin(e1_m),
        Some((e1, ValId(0)))
    );
    assert_eq!(
        composed.val_equiv.canonical_val(e0_m),
        composed.val_equiv.canonical_val(e1_m)
    );

    // 3. Layout facts and separately proven `no_alias` facts:
    let x_tid = composed.external_tensors["x"];
    let y_tid = composed.external_tensors["y"];
    let x_layout = composed
        .val_equiv
        .layout_of(x_tid)
        .expect("external input x must have layout provenance");
    assert!(x_layout.contiguous);
    assert_eq!(x_layout.origin_align_bytes, 16);

    // External storages `x` and `y` are NOT assumed non-aliasing without separate proof.
    let x_sid = match composed.program.views.iter().find(|v| matches!(v, ViewDecl::Physical { id, .. } if *id == x_tid)) {
        Some(ViewDecl::Physical { view, .. }) => view.storage,
        _ => panic!("missing x view"),
    };
    let y_sid = match composed.program.views.iter().find(|v| matches!(v, ViewDecl::Physical { id, .. } if *id == y_tid)) {
        Some(ViewDecl::Physical { view, .. }) => view.storage,
        _ => panic!("missing y view"),
    };
    assert!(
        !composed.val_equiv.proven_no_alias(x_sid, y_sid),
        "external buffers must not be assumed no_alias without separate proof"
    );
    composed.val_equiv.record_no_alias(x_sid, y_sid);
    assert!(composed.val_equiv.proven_no_alias(x_sid, y_sid));
    assert!(composed.val_equiv.proven_no_alias(y_sid, x_sid));

    // 4. `emit_extent_bound_obligation` discharges statically bounded dims and emits for unbounded dims.
    let mut obls = Vec::new();
    assert!(
        !composed.val_equiv.emit_extent_bound_obligation(
            "bounded_w",
            SymExpr::Param(e0_local1_composed),
            128,
            &mut obls,
        ),
        "known const 64 <= 128 should be statically discharged"
    );
    assert!(obls.is_empty());

    assert!(
        composed.val_equiv.emit_extent_bound_obligation(
            "dynamic_m",
            SymExpr::Param(e1_m),
            256,
            &mut obls,
        ),
        "unbounded symbolic M must emit ProofObligation::ExtentAtMost"
    );
    assert!(matches!(
        obls.as_slice(),
        [ProofObligation::ExtentAtMost { max_cap: 256, .. }]
    ));

    // 5. Building `PlanGraph` from composed region carries forward `val_equiv` and `proof_obligations`.
    let plan = build_plan_graph_from_composed_for_device_spec(
        &composed,
        &target,
        Some(1),
        None,
        None,
        None,
    )
    .expect("build_plan_graph_from_composed");
    assert!(plan
        .proof_obligations
        .iter()
        .any(|o| matches!(o, ProofObligation::DimEqual { lhs, rhs, .. } if lhs != rhs)));
    assert_eq!(plan.val_equiv.entry_known_const(e0, ValId(1)), Some(64));
    assert_eq!(plan.val_equiv.entry_known_const(e1, ValId(1)), None);
}

#[test]
fn plan_graph_covers_all_op_kinds_with_rich_payloads_and_proof_obligations() {
    let target = test_target_cuda();
    let precision = PrecisionContract::default_fidelity_margin();

    let k_lhs = ValId(0);
    let k_rhs = ValId(1);
    let seq_n = ValId(2);
    let idx_val = ValId(10);
    let gather_val = ValId(11);
    let plain_val = ValId(12);
    let red_out = ValId(13);

    // Views:
    // T0 (S0): LHS [64, k_lhs] (align=4 -> triggers AlignedOrigin/AlignedStride 16B obligations)
    // T1 (S1): RHS [64, k_rhs] (k_lhs != k_rhs -> triggers DimEqual obligation)
    // T2 (S2): Out [64, 64]
    // T3 (S3): Index table [64] u32
    // T4 (S4): Gather/Scatter table [64] f32
    // T5 (S5): Scan state / tape [64] f32
    // T6 (S6): Local scratch [64] f32 (proven no_alias with all others)
    let views = vec![
        make_physical_view(
            TensorId(0),
            StorageId(0),
            DType::F32,
            vec![SymExpr::Const(64), SymExpr::Param(k_lhs)],
            vec![SymExpr::Param(k_lhs), SymExpr::Const(1)],
            TensorRole::Input,
            4,
        ),
        make_physical_view(
            TensorId(1),
            StorageId(1),
            DType::F32,
            vec![SymExpr::Const(64), SymExpr::Param(k_rhs)],
            vec![SymExpr::Param(k_rhs), SymExpr::Const(1)],
            TensorRole::Input,
            4,
        ),
        make_physical_view(
            TensorId(2),
            StorageId(2),
            DType::F32,
            vec![SymExpr::Const(64), SymExpr::Const(64)],
            vec![SymExpr::Const(64), SymExpr::Const(1)],
            TensorRole::Output,
            16,
        ),
        make_physical_view(
            TensorId(3),
            StorageId(3),
            DType::U32,
            vec![SymExpr::Const(64)],
            vec![SymExpr::Const(1)],
            TensorRole::Input,
            16,
        ),
        make_physical_view(
            TensorId(4),
            StorageId(4),
            DType::F32,
            vec![SymExpr::Const(64)],
            vec![SymExpr::Const(1)],
            TensorRole::InOut,
            16,
        ),
        make_physical_view(
            TensorId(5),
            StorageId(5),
            DType::F32,
            vec![SymExpr::Const(64)],
            vec![SymExpr::Const(1)],
            TensorRole::InOut,
            16,
        ),
        make_physical_view(
            TensorId(6),
            StorageId(6),
            DType::F32,
            vec![SymExpr::Const(64)],
            vec![SymExpr::Const(1)],
            TensorRole::Scratch,
            16,
        ),
    ];

    let contract_stmt = Statement::Contract(ContractSpec {
        domain: WorkDomainId(1),
        batch_axes: Vec::new(),
        m_axes: vec![ContractAxis {
            axis: AxisId(10),
            extent: SymExpr::Const(64),
        }],
        n_axes: vec![ContractAxis {
            axis: AxisId(11),
            extent: SymExpr::Const(64),
        }],
        k_axes: vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Param(k_lhs),
        }],
        lhs: ContractOperand {
            tensor: TensorId(0),
            access_map: vec![PureExpr::Axis(AxisId(10)), PureExpr::Axis(AxisId(0))],
            use_repr: f32_repr(),
            input_transform: None,
            exact_floor: false,
            aux_planes: Vec::new(),
        },
        rhs: ContractOperand {
            tensor: TensorId(1),
            access_map: vec![PureExpr::Axis(AxisId(11)), PureExpr::Axis(AxisId(0))],
            use_repr: f32_repr(),
            input_transform: None,
            exact_floor: false,
            aux_planes: Vec::new(),
        },
        accum_dtype: DType::F32,
        outputs: vec![(ValId(20), DType::F32)],
        epilogue: Some(ContractEpilogue {
            accum_val: ValId(20),
            body: empty_block(ControlScopeId(1), WorkDomainId(1)),
            output_tensor: Some(TensorId(2)),
        }),
        exact_floor: false,
        precision_target: Some(ObservableTarget::result(0)),
    });

    let reduce_stmt = Statement::Reduce {
        domain: WorkDomainId(2),
        iter_domain: IterationDomain::Range {
            axis: AxisId(1),
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
        },
        law: CertifiedLaw::Sum { dtype: DType::F32 },
        pre_prune_body: None,
        prune: None,
        element_body: empty_block(ControlScopeId(2), WorkDomainId(2)),
        outputs: vec![ReduceOutput::Scalar {
            dst: red_out,
            dtype: DType::F32,
        }],
        exact_floor: false,
        precision_target: None,
    };

    let scan_stmt = Statement::Scan {
        domain: WorkDomainId(3),
        iter_domain: IterationDomain::Range {
            axis: AxisId(2),
            start: SymExpr::Const(0),
            end: SymExpr::Param(seq_n),
            step: SymExpr::Const(1),
        },
        law: RecurrenceLaw::OrderedStep {
            step_body: empty_block(ControlScopeId(3), WorkDomainId(3)),
            state_dtypes: vec![DType::F32],
        },
        segment_reset: None,
        state_in: vec![RegionValue::Tensor(TensorId(5))],
        state_out: vec![RegionParam::Tensor(TensorId(5))],
        tape_outputs: Vec::new(),
        checkpoints: Vec::new(),
        exact_floor: true,
        state_precision_target: None,
    };

    let seq_for_stmt = Statement::SeqFor {
        domain: WorkDomainId(4),
        axes: vec![IterationDomain::RaggedRange {
            axis: AxisId(3),
            start: PureExpr::Const(ReferenceScalar::U32(0)),
            end: PureExpr::Val(seq_n),
        }],
        body: ComputationBlock {
            scope: ControlScopeId(4),
            domain: WorkDomainId(4),
            params: Vec::new(),
            stmts: vec![
                // Plain load -> feeds indirect gather & plain map store
                (
                    StmtId(201),
                    Statement::Load {
                        scope: ControlScopeId(4),
                        dst: idx_val,
                        tensor: TensorId(3),
                        indices: vec![PureExpr::Axis(AxisId(3))],
                        dtype: DType::U32,
                        component: None,
                    },
                ),
                // Indirect gather Load -> IndexedAccess { is_scatter: false, ReadOnlyGather }
                (
                    StmtId(202),
                    Statement::Load {
                        scope: ControlScopeId(4),
                        dst: gather_val,
                        tensor: TensorId(4),
                        indices: vec![PureExpr::Val(idx_val)],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                // Plain direct Store -> Map
                (
                    StmtId(203),
                    Statement::Store {
                        scope: ControlScopeId(4),
                        tensor: TensorId(2),
                        indices: vec![
                            PureExpr::Axis(AxisId(3)),
                            PureExpr::Const(ReferenceScalar::U32(0)),
                        ],
                        value: PureExpr::Val(gather_val),
                    },
                ),
                // Indirect scatter Store -> IndexedAccess { is_scatter: true, UncheckedScatterOverwrite }
                (
                    StmtId(204),
                    Statement::Store {
                        scope: ControlScopeId(4),
                        tensor: TensorId(4),
                        indices: vec![PureExpr::Val(idx_val)],
                        value: PureExpr::Val(plain_val),
                    },
                ),
            ],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
    };

    let reduce_by_index_stmt = Statement::ReduceByIndex {
        domain: WorkDomainId(5),
        iter_domain: IterationDomain::Range {
            axis: AxisId(4),
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
        },
        op: ScatterMonoidOp::Add,
        dst: TensorId(4),
        dtype: DType::F32,
        index_certified_unique: false,
        body: empty_block(ControlScopeId(5), WorkDomainId(5)),
    };

    let while_stmt = Statement::While {
        domain: WorkDomainId(6),
        cond_block: empty_block(ControlScopeId(6), WorkDomainId(6)),
        cond: PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
            rhs: Box::new(PureExpr::Val(seq_n)),
            dtype: DType::Bool,
        },
        carries: vec![(
            ValId(30),
            DType::U32,
            PureExpr::Const(ReferenceScalar::U32(0)),
            PureExpr::Const(ReferenceScalar::U32(1)),
        )],
        body: empty_block(ControlScopeId(7), WorkDomainId(6)),
    };

    let prog = make_program(
        0x2001,
        vec![
            RegionParam::Scalar(k_lhs, DType::U32),
            RegionParam::Scalar(k_rhs, DType::U32),
            RegionParam::Scalar(seq_n, DType::U32),
            RegionParam::Tensor(TensorId(0)),
            RegionParam::Tensor(TensorId(1)),
            RegionParam::Tensor(TensorId(2)),
            RegionParam::Tensor(TensorId(3)),
            RegionParam::Tensor(TensorId(4)),
            RegionParam::Tensor(TensorId(5)),
        ],
        views,
        vec![
            (StmtId(100), contract_stmt),
            (StmtId(101), reduce_stmt),
            (StmtId(102), scan_stmt),
            (StmtId(103), seq_for_stmt),
            (StmtId(104), reduce_by_index_stmt),
            (StmtId(105), while_stmt),
        ],
        (0..=6)
            .map(|i| WorkDomainRecord {
                id: WorkDomainId(i),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            })
            .collect(),
    );

    let plan = build_plan_graph_for_device_spec(&prog, &target, &precision, Some(64), None)
        .expect("build_plan_graph should cover all 6 op families");

    // Verify all 6 structured op families are explicitly represented in `PlanGraph::ops`.
    assert_eq!(plan.contracts().count(), 1);
    assert_eq!(plan.reductions().count(), 1);
    assert_eq!(plan.scans().count(), 1);
    assert_eq!(plan.maps().count(), 1);
    assert_eq!(plan.indexed_accesses().count(), 3); // gather + scatter store + reduce_by_index
    assert_eq!(plan.ordered_regions().count(), 2); // seq_for + while

    // Verify rich typed payloads on `Map`, `IndexedAccess`, and `OrderedRegion` (Hold 2).
    let (_, map_op) = plan.maps().next().expect("map op");
    assert_eq!(map_op.stmt_ids, vec![StmtId(203)]);
    assert_eq!(map_op.output_tensors, vec![TensorId(2)]);
    assert_eq!(map_op.input_tensors, vec![TensorId(4)]);
    assert_eq!(map_op.guards.len(), 1);

    let indexed: Vec<_> = plan.indexed_accesses().collect();
    assert_eq!(indexed[0].0, StmtId(202));
    assert!(!indexed[0].1.is_scatter);
    assert_eq!(
        indexed[0].1.collision_law,
        IndexedAccessCollisionLaw::ReadOnlyGather
    );
    assert_eq!(indexed[1].0, StmtId(204));
    assert!(indexed[1].1.is_scatter);
    assert_eq!(
        indexed[1].1.collision_law,
        IndexedAccessCollisionLaw::UncheckedScatterOverwrite
    );
    assert_eq!(indexed[2].0, StmtId(104));
    assert!(indexed[2].1.is_scatter);
    assert_eq!(
        indexed[2].1.collision_law,
        IndexedAccessCollisionLaw::ScatterReduce {
            op: ScatterMonoidOp::Add,
            index_certified_unique: false,
        }
    );
    assert!(indexed[2].1.iter_domain.is_some());

    let ordered: Vec<_> = plan.ordered_regions().collect();
    assert_eq!(ordered[0].0, StmtId(103));
    assert!(matches!(
        &ordered[0].1.order_semantics,
        OrderedRegionSemantics::SequentialFor {
            has_ragged_or_dynamic_domain: true,
            ..
        }
    ));
    assert!(ordered[0].1.stmt_ids.contains(&StmtId(201)));
    assert!(ordered[0].1.input_tensors.contains(&TensorId(3)));
    assert!(ordered[0].1.output_tensors.contains(&TensorId(2)));

    assert_eq!(ordered[1].0, StmtId(105));
    assert!(matches!(
        &ordered[1].1.order_semantics,
        OrderedRegionSemantics::DataDependentWhile { carry_count: 1, .. }
    ));

    // Verify `val_equiv` and generated `proof_obligations`:
    assert!(plan.val_equiv.proven_no_alias(StorageId(6), StorageId(0)));
    assert!(!plan.val_equiv.proven_no_alias(StorageId(0), StorageId(2)));
    assert!(plan.proof_obligations.iter().any(|o| matches!(
        o,
        ProofObligation::DimEqual { lhs, rhs, .. }
            if *lhs == SymExpr::Param(k_lhs) && *rhs == SymExpr::Param(k_rhs)
    )));
    assert!(plan
        .proof_obligations
        .iter()
        .any(|o| matches!(o, ProofObligation::AlignedOrigin { tensor: TensorId(0), align_bytes: 16, .. })));
    assert!(plan
        .proof_obligations
        .iter()
        .any(|o| matches!(o, ProofObligation::AlignedStride { tensor: TensorId(0), align_bytes: 16, .. })));
    assert!(plan
        .proof_obligations
        .iter()
        .any(|o| matches!(o, ProofObligation::NoAlias { a: StorageId(0), b: StorageId(2), .. })));
}

#[test]
fn verify_realization_bijection_supports_nm_coverage_and_fails_closed_on_mismatches() {
    let target = test_target_cuda();
    let precision = PrecisionContract::default_fidelity_margin();

    // Build a plan graph with 3 ops:
    // - StmtId(10): Map (Store to Output T1)
    // - StmtId(11): Reduce (Sum -> scalar)
    // - StmtId(12): OrderedRegion (SeqFor, no mandatory BufferCert)
    let views = vec![
        make_physical_view(
            TensorId(0),
            StorageId(0),
            DType::F32,
            vec![SymExpr::Const(32)],
            vec![SymExpr::Const(1)],
            TensorRole::Input,
            16,
        ),
        make_physical_view(
            TensorId(1),
            StorageId(1),
            DType::F32,
            vec![SymExpr::Const(32)],
            vec![SymExpr::Const(1)],
            TensorRole::Output,
            16,
        ),
    ];
    let prog = make_program(
        0x3001,
        vec![
            RegionParam::Tensor(TensorId(0)),
            RegionParam::Tensor(TensorId(1)),
        ],
        views,
        vec![
            (
                StmtId(10),
                Statement::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                },
            ),
            (
                StmtId(11),
                Statement::Reduce {
                    domain: WorkDomainId(1),
                    iter_domain: IterationDomain::Range {
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(32),
                        step: SymExpr::Const(1),
                    },
                    law: CertifiedLaw::Sum { dtype: DType::F32 },
                    pre_prune_body: None,
                    prune: None,
                    element_body: empty_block(ControlScopeId(1), WorkDomainId(1)),
                    outputs: vec![ReduceOutput::Scalar {
                        dst: ValId(1),
                        dtype: DType::F32,
                    }],
                    exact_floor: false,
                    precision_target: None,
                },
            ),
            (
                StmtId(12),
                Statement::SeqFor {
                    domain: WorkDomainId(2),
                    axes: vec![IterationDomain::Range {
                        axis: AxisId(1),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                    }],
                    body: empty_block(ControlScopeId(2), WorkDomainId(2)),
                },
            ),
        ],
        (0..=2)
            .map(|i| WorkDomainRecord {
                id: WorkDomainId(i),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            })
            .collect(),
    );

    let plan = build_plan_graph_for_device_spec(&prog, &target, &precision, Some(1), None)
        .expect("plan graph");
    assert_eq!(plan.ops.len(), 3);
    assert!(matches!(plan.ops[0].kind, ScheduledOpKind::Map(_)));
    assert!(matches!(plan.ops[1].kind, ScheduledOpKind::Reduce(_)));
    assert!(matches!(plan.ops[2].kind, ScheduledOpKind::OrderedRegion(_)));

    let o_map = plan.ops[0].origin;
    let o_red = plan.ops[1].origin;
    let o_seq = plan.ops[2].origin;

    // Valid N:M coverage:
    // - `o_map` realized in launch 0
    // - `o_red` fissioned across launch 0 (SplitPartial) and launch 1 (SplitMerge) — N:M fusion + fission!
    // - `o_seq` legally eliminated (zero-trip loop, no mandatory observable effect)
    // - 1:1 per-launch physical bijection holds for both launches.
    let valid_analysis = EmittedGraphAnalysis {
        hazards: Vec::new(),
        live_ranges: Vec::new(),
        rounding_points: Vec::new(),
        launch_bijection_checks: vec![
            EmittedLaunchBijection {
                launch_index: 0,
                expected_smem_bytes: 4096,
                emitted_smem_bytes: 4096,
                storage_bijection_ok: true,
            },
            EmittedLaunchBijection {
                launch_index: 1,
                expected_smem_bytes: 2048,
                emitted_smem_bytes: 2048,
                storage_bijection_ok: true,
            },
        ],
        origin_coverage: vec![
            OriginCoverageEntry {
                origin: o_map,
                kind: OriginCoverageKind::Emitted {
                    targets: vec![ScheduledTarget::KernelNode {
                        step_node: StepNodeId(0),
                        node_index: 0,
                    }],
                    roles: vec![OriginRole::PrimaryCompute],
                    effects: vec![OriginEffect::ExternallyVisibleWrite],
                },
            },
            OriginCoverageEntry {
                origin: o_red,
                kind: OriginCoverageKind::Emitted {
                    targets: vec![
                        ScheduledTarget::KernelNode {
                            step_node: StepNodeId(0),
                            node_index: 1,
                        },
                        ScheduledTarget::KernelNode {
                            step_node: StepNodeId(1),
                            node_index: 0,
                        },
                    ],
                    roles: vec![OriginRole::SplitPartial, OriginRole::SplitMerge],
                    effects: vec![OriginEffect::ReductionResult],
                },
            },
            OriginCoverageEntry {
                origin: o_seq,
                kind: OriginCoverageKind::CheckedEliminated {
                    domain: WorkDomainId(2),
                    reason: "proven zero-trip SeqFor".to_string(),
                },
            },
        ],
        unaccounted_origins: Vec::new(),
    };
    assert!(valid_analysis.unaccounted_origins.is_empty());
    valid_analysis
        .verify_realization_bijection(&plan)
        .expect("valid N:M coverage + 1:1 launch bijection must pass");

    // Fail-closed 1: unaccounted origin present.
    let mut missing_origin = valid_analysis.clone();
    missing_origin.unaccounted_origins.push(o_map);
    assert!(
        missing_origin.verify_realization_bijection(&plan).is_err(),
        "must fail closed when unaccounted_origins is non-empty"
    );

    // Fail-closed 2: origin dropped from `origin_coverage`.
    let mut dropped_cov = valid_analysis.clone();
    dropped_cov.origin_coverage.pop();
    assert!(
        dropped_cov.verify_realization_bijection(&plan).is_err(),
        "must fail closed when a planned op is missing from origin_coverage"
    );

    // Fail-closed 3: mandatory observable effect (`Reduce`) illegally marked `CheckedEliminated`.
    let mut illegal_elim = valid_analysis.clone();
    illegal_elim.origin_coverage[1].kind = OriginCoverageKind::CheckedEliminated {
        domain: WorkDomainId(1),
        reason: "bogus elimination".to_string(),
    };
    assert!(
        illegal_elim.verify_realization_bijection(&plan).is_err(),
        "must fail closed when a mandatory observable effect is eliminated"
    );

    // Fail-closed 4: emitted SMEM diverges from sealed plan.
    let mut smem_mismatch = valid_analysis.clone();
    smem_mismatch.launch_bijection_checks[0].emitted_smem_bytes = 8192;
    assert!(
        smem_mismatch.verify_realization_bijection(&plan).is_err(),
        "must fail closed when emitted_smem_bytes != expected_smem_bytes"
    );

    // Fail-closed 5: storage bijection failure.
    let mut storage_mismatch = valid_analysis.clone();
    storage_mismatch.launch_bijection_checks[1].storage_bijection_ok = false;
    assert!(
        storage_mismatch.verify_realization_bijection(&plan).is_err(),
        "must fail closed when storage_bijection_ok is false"
    );
}

#[test]
fn shared_scratch_external_storage_is_never_proven_no_alias_in_compose_or_plan_graph() {
    let target = test_target_cuda();
    let precision = PrecisionContract::Exact;

    // T0 (S0, Input) shares StorageId(0) with T2 (S0, Scratch).
    // T1 (S1, Output) is a distinct external output storage.
    // T3 (S3, Scratch) is exclusively scratch (only Scratch views on StorageId(3)).
    let views = vec![
        make_physical_view(
            TensorId(0),
            StorageId(0),
            DType::F32,
            vec![SymExpr::Const(64)],
            vec![SymExpr::Const(1)],
            TensorRole::Input,
            16,
        ),
        make_physical_view(
            TensorId(1),
            StorageId(1),
            DType::F32,
            vec![SymExpr::Const(64)],
            vec![SymExpr::Const(1)],
            TensorRole::Output,
            16,
        ),
        make_physical_view(
            TensorId(2),
            StorageId(0),
            DType::F32,
            vec![SymExpr::Const(64)],
            vec![SymExpr::Const(1)],
            TensorRole::Scratch,
            16,
        ),
        make_physical_view(
            TensorId(3),
            StorageId(3),
            DType::F32,
            vec![SymExpr::Const(64)],
            vec![SymExpr::Const(1)],
            TensorRole::Scratch,
            16,
        ),
    ];

    let mut program = make_program(
        0x51a7_u64,
        vec![
            RegionParam::Tensor(TensorId(0)),
            RegionParam::Tensor(TensorId(1)),
        ],
        views,
        vec![(
            StmtId(10),
            Statement::ParFor {
                domain: WorkDomainId(1),
                axes: vec![IterationDomain::Range {
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(64),
                    step: SymExpr::Const(1),
                }],
                body: ComputationBlock {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: Vec::new(),
                    stmts: vec![
                        (
                            StmtId(11),
                            Statement::Load {
                                scope: ControlScopeId(1),
                                dst: ValId(0),
                                tensor: TensorId(0),
                                indices: vec![PureExpr::Axis(AxisId(0))],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            StmtId(12),
                            Statement::Store {
                                scope: ControlScopeId(1),
                                tensor: TensorId(1),
                                indices: vec![PureExpr::Axis(AxisId(0))],
                                value: PureExpr::Val(ValId(0)),
                            },
                        ),
                    ],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
            },
        )],
        vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    );
    program.body.local_scratches = vec![TensorId(2), TensorId(3)];
    program.precision = precision.clone();

    // 1. Direct PlanGraph path: shared StorageId(0) MUST NOT be proven no_alias with StorageId(1),
    //    while exclusively-scratch StorageId(3) MUST still be proven no_alias with both.
    let plan = build_plan_graph_for_device_spec(&program, &target, &precision, Some(1), None)
        .expect("build_plan_graph should succeed");
    assert!(
        !plan.val_equiv.proven_no_alias(StorageId(0), StorageId(1)),
        "shared scratch+external StorageId(0) must NOT be proven no_alias with external StorageId(1)"
    );
    assert!(
        plan.val_equiv.proven_no_alias(StorageId(3), StorageId(0)),
        "exclusively-scratch StorageId(3) must be proven no_alias with StorageId(0)"
    );
    assert!(
        plan.val_equiv.proven_no_alias(StorageId(3), StorageId(1)),
        "exclusively-scratch StorageId(3) must be proven no_alias with StorageId(1)"
    );
    assert!(
        plan.proof_obligations.iter().any(|o| matches!(
            o,
            ProofObligation::NoAlias { a, b, .. }
                if (*a == StorageId(0) && *b == StorageId(1))
                    || (*a == StorageId(1) && *b == StorageId(0))
        )),
        "PlanGraph must still emit ProofObligation::NoAlias between shared S0 and external S1"
    );

    // 2. Region composition path: same exclusive-scratch ownership invariant must hold.
    let composed = compose_region_for_device_spec(
        &[RegionEntryInput {
            entry_name: "mixed_entry".to_string(),
            bindings_signature: "mixed".to_string(),
            program,
            port_bindings: vec![
                EntryPortBinding {
                    local_tensor: TensorId(0),
                    port_name: "x".to_string(),
                    target: RegionPortTarget::External {
                        name: "x".to_string(),
                        is_mut: false,
                    },
                },
                EntryPortBinding {
                    local_tensor: TensorId(1),
                    port_name: "y".to_string(),
                    target: RegionPortTarget::External {
                        name: "y".to_string(),
                        is_mut: true,
                    },
                },
            ],
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("64".to_string()),
                col_extent: None,
                row_owned_cta: true,
            },
            resource_estimate: EntryResourceEstimate {
                smem_bytes: 0,
                regs_per_thread: 32,
            },
        }],
        RegionDispatchRegime::Decode { batch_m: 1 },
        &target,
    )
    .expect("compose_region should succeed");

    let x_tid = composed.external_tensors["x"];
    let y_tid = composed.external_tensors["y"];
    let x_sid = match composed
        .program
        .views
        .iter()
        .find(|v| matches!(v, ViewDecl::Physical { id, .. } if *id == x_tid))
    {
        Some(ViewDecl::Physical { view, .. }) => view.storage,
        _ => panic!("missing composed x view"),
    };
    let y_sid = match composed
        .program
        .views
        .iter()
        .find(|v| matches!(v, ViewDecl::Physical { id, .. } if *id == y_tid))
    {
        Some(ViewDecl::Physical { view, .. }) => view.storage,
        _ => panic!("missing composed y view"),
    };
    let exclusive_scratch_sid = composed
        .program
        .views
        .iter()
        .find_map(|v| match v {
            ViewDecl::Physical { view, role, .. }
                if *role == TensorRole::Scratch && view.storage != x_sid =>
            {
                Some(view.storage)
            }
            _ => None,
        })
        .expect("composed program must retain exclusively-scratch storage");

    assert!(
        !composed.val_equiv.proven_no_alias(x_sid, y_sid),
        "compose_region must NOT record proven_no_alias for storage shared by scratch and external view"
    );
    assert!(
        composed
            .val_equiv
            .proven_no_alias(exclusive_scratch_sid, x_sid),
        "compose_region must still record proven_no_alias for exclusively-scratch storage"
    );
    assert!(
        composed
            .val_equiv
            .proven_no_alias(exclusive_scratch_sid, y_sid),
        "compose_region must still record proven_no_alias for exclusively-scratch storage"
    );
}

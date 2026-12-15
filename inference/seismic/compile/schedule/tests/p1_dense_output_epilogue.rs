mod common;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
use seismic_loop_ir::compute::{
    Computation, ComputationBlock, ContractEpilogue, IterationDomain, Statement, ViewDecl,
};
use seismic_loop_ir::{
    AxisId, ControlScopeId, PureBinaryOp, PureExpr, PureMathOp, StmtId, SymExpr, TensorId,
    WorkDomainId,
};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    StorageCapabilities,
};
use seismic_operand::{DeviceSpec, OperandFormat};
use seismic_schedule::planner::MissingServiceRates;
use seismic_schedule::planning::partition::propose_plan_graph_alternatives_for_device_spec;
use seismic_schedule::planning::plan_graph::{
    build_plan_graph_for_device_spec, build_plan_graph_from_composed_for_device_spec,
    ScheduledOpKind,
};
use seismic_schedule::planning::providers::contract_map::{
    propose_map_frontier_for_device_spec, MovementProviderRequest, MovementRead,
};
use seismic_schedule::planning::providers::{
    ContractMapPayload, ProviderPlanContext, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    compose_region_for_device_spec, EntryPortBinding, EntryResourceEstimate, ParallelDomainSummary,
    RegionDispatchRegime, RegionEntryInput, RegionPortTarget,
};
use seismic_schedule::{CtaSwizzlePolicy, EpilogueFusionPolicy};

const FEED_FORWARD_SRC: &str =
    include_str!("../../../../engine/kernels/computations/feed_forward.seismic");

const FORBIDDEN_PROOFS: [MissingServiceRates; 3] = [
    MissingServiceRates::MOVEMENT_BODY,
    MissingServiceRates::MOVEMENT_ACCESS,
    MissingServiceRates::SYMBOLIC_DOMAIN,
];

fn lift_real_dense_output(
    rows: u32,
    h: u32,
    f: u32,
    sn: u32,
    a: &str,
    dw: &str,
) -> Computation {
    let parsed = parse_module(FEED_FORWARD_SRC).expect("parse feed_forward.seismic");
    let checked = check_module(FEED_FORWARD_SRC, &parsed).expect("check feed_forward.seismic");
    let mut b = StagedBindings::default();
    b.known_dims.insert("M".into(), rows);
    b.known_dims.insert("O".into(), rows);
    b.known_dims.insert("H".into(), h);
    b.known_dims.insert("F".into(), f);
    b.known_dims.insert("SN".into(), sn);
    b.known_dims.insert("IN".into(), 0);
    b.known_dims.insert("DOWN_RUNS".into(), 0);
    b.optional_ports.insert("inject".into(), false);
    b.optional_ports.insert("down_scale".into(), false);
    b.optional_ports.insert("down_bound".into(), false);
    b.reprs.insert("A".into(), representation(a).expect("A repr"));
    b.reprs.insert("DW".into(), representation(dw).expect("DW repr"));
    let mono = monomorphize_entry(
        &checked,
        "dense_output",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize dense_output");
    lift_monomorphized_entry(&mono)
        .expect("lift dense_output")
        .program
}

/// Absorb the trailing residual-add `ParFor` of lifted `feed_forward.seismic::dense_output`
/// directly into `ContractSpec.epilogue`, either inlining unit `lane -> Const(0)` (when
/// `inline_unit_lane = true`) or preserving the inner `ParFor(lane: 0..SN)` (when `false`).
fn with_absorbed_dense_output_epilogue(
    base: &Computation,
    inline_unit_lane: bool,
) -> Computation {
    let mut program = base.clone();
    assert_eq!(
        program.body.stmts.len(),
        2,
        "expected lifted dense_output to have producer ParFor + residual ParFor"
    );
    let (res_par_sid, res_par_stmt) = program.body.stmts.pop().expect("residual ParFor");
    let Statement::ParFor {
        domain: res_domain,
        axes: res_axes,
        body: res_body,
    } = res_par_stmt
    else {
        panic!("expected second top-level stmt to be ParFor");
    };
    let [IterationDomain::Range { axis: res_row, .. }, lane_dom @ IterationDomain::Range { axis: res_lane, .. }, IterationDomain::Range { axis: res_col, .. }] =
        res_axes.as_slice()
    else {
        panic!("expected 3D residual ParFor(row, lane, col), got {res_axes:?}");
    };
    let lane_dom = lane_dom.clone();
    let (res_row, res_lane, res_col) = (*res_row, *res_lane, *res_col);

    let (_, Statement::ParFor { axes: prod_axes, body: prod_body, .. }) =
        &mut program.body.stmts[0]
    else {
        panic!("expected first top-level stmt to be producer ParFor");
    };
    let [IterationDomain::Range { axis: prod_row, .. }, IterationDomain::Range { axis: prod_col, .. }] =
        prod_axes.as_slice()
    else {
        panic!("expected 2D producer ParFor(row, col)");
    };
    let (prod_row, prod_col) = (*prod_row, *prod_col);

    let (_, Statement::Contract(spec)) = &mut prod_body.stmts[0] else {
        panic!("expected Contract inside producer ParFor");
    };
    let accum_val = spec.outputs[0].0;
    let old_ep = spec
        .epilogue
        .as_ref()
        .expect("producer Contract must have initial projected epilogue");
    let projected_tid = old_ep
        .output_tensor
        .expect("initial epilogue must write projected scratch");
    let ep_scope = old_ep.body.scope;
    let ep_domain = old_ep.body.domain;

    // Identify the ValId loaded from `projected[row, col]` and forward it to `accum_val`.
    let mut forwarded_val = None;
    let mut remapped_stmts = Vec::new();
    let remap_expr = |expr: &PureExpr, fwd: Option<seismic_loop_ir::ValId>| -> PureExpr {
        fn go(
            e: &PureExpr,
            fwd: Option<seismic_loop_ir::ValId>,
            acc: seismic_loop_ir::ValId,
            res_row: AxisId,
            prod_row: AxisId,
            res_col: AxisId,
            prod_col: AxisId,
            res_lane: AxisId,
            inline_lane: bool,
        ) -> PureExpr {
            match e {
                PureExpr::Val(v) if Some(*v) == fwd => PureExpr::Val(acc),
                PureExpr::Axis(a) if *a == res_row => PureExpr::Axis(prod_row),
                PureExpr::Axis(a) if *a == res_col => PureExpr::Axis(prod_col),
                PureExpr::Axis(a) if *a == res_lane && inline_lane => {
                    PureExpr::Const(ReferenceScalar::U32(0))
                }
                PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
                    op: *op,
                    arg: Box::new(go(arg, fwd, acc, res_row, prod_row, res_col, prod_col, res_lane, inline_lane)),
                    dtype: *dtype,
                },
                PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
                    arg: Box::new(go(arg, fwd, acc, res_row, prod_row, res_col, prod_col, res_lane, inline_lane)),
                    repr: *repr,
                    dtype: *dtype,
                },
                PureExpr::Cast { arg, from, to } => PureExpr::Cast {
                    arg: Box::new(go(arg, fwd, acc, res_row, prod_row, res_col, prod_col, res_lane, inline_lane)),
                    from: *from,
                    to: *to,
                },
                PureExpr::Binary { op, lhs, rhs, dtype } => PureExpr::Binary {
                    op: *op,
                    lhs: Box::new(go(lhs, fwd, acc, res_row, prod_row, res_col, prod_col, res_lane, inline_lane)),
                    rhs: Box::new(go(rhs, fwd, acc, res_row, prod_row, res_col, prod_col, res_lane, inline_lane)),
                    dtype: *dtype,
                },
                other => other.clone(),
            }
        }
        go(
            expr,
            fwd,
            accum_val,
            res_row,
            prod_row,
            res_col,
            prod_col,
            res_lane,
            inline_unit_lane,
        )
    };

    let mut out_tid = None;
    let target_scope = if inline_unit_lane {
        ep_scope
    } else {
        res_body.scope
    };
    for (sid, stmt) in res_body.stmts {
        match stmt {
            Statement::Load { dst, tensor, .. } if tensor == projected_tid => {
                forwarded_val = Some(dst);
            }
            Statement::Let { dst, dtype, expr } => {
                remapped_stmts.push((
                    sid,
                    Statement::Let {
                        dst,
                        dtype,
                        expr: remap_expr(&expr, forwarded_val),
                    },
                ));
            }
            Statement::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                remapped_stmts.push((
                    sid,
                    Statement::Load {
                        scope: target_scope,
                        dst,
                        tensor,
                        indices: indices
                            .iter()
                            .map(|ix| remap_expr(ix, forwarded_val))
                            .collect(),
                        dtype,
                        component,
                    },
                ));
            }
            Statement::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                out_tid = Some(tensor);
                remapped_stmts.push((
                    sid,
                    Statement::Store {
                        scope: target_scope,
                        tensor,
                        indices: indices
                            .iter()
                            .map(|ix| remap_expr(ix, forwarded_val))
                            .collect(),
                        value: remap_expr(&value, forwarded_val),
                    },
                ));
            }
            other => panic!("unexpected stmt in dense_output residual body: {other:?}"),
        }
    }
    assert!(
        forwarded_val.is_some(),
        "expected projected load to forward to Contract accumulator"
    );
    let ep_stmts = if inline_unit_lane {
        remapped_stmts
    } else {
        vec![(
            res_par_sid,
            Statement::ParFor {
                domain: res_domain,
                axes: vec![lane_dom],
                body: ComputationBlock {
                    scope: res_body.scope,
                    domain: res_domain,
                    params: vec![],
                    stmts: remapped_stmts,
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        )]
    };

    spec.epilogue = Some(ContractEpilogue {
        accum_val,
        body: ComputationBlock {
            scope: ep_scope,
            domain: ep_domain,
            params: vec![],
            stmts: ep_stmts,
            yields: vec![],
            local_scratches: vec![],
        },
        output_tensor: out_tid,
    });

    // Drop the elided `projected` scratch from local_scratches and views.
    program.body.local_scratches.retain(|&t| t != projected_tid);
    program.views.retain(|v| match v {
        ViewDecl::Physical { id, .. } => *id != projected_tid,
        _ => true,
    });
    program
}

fn assert_no_forbidden_proofs(label: &str, unresolved: MissingServiceRates) {
    let bad: Vec<_> = FORBIDDEN_PROOFS
        .into_iter()
        .filter(|&flag| unresolved.contains(flag))
        .collect();
    assert!(
        bad.is_empty(),
        "{label}: unexpected forbidden missing proofs {bad:?} (full: {unresolved:?})"
    );
}

fn with_mma_capabilities(base: DeviceSpec, atoms: Vec<MatrixAtomSpec>) -> DeviceSpec {
    let (id, mut caps, limits, dialect, hierarchy) = base.into_parts();
    caps.matrix_atoms = atoms;
    caps.storage = StorageCapabilities {
        storage_buffer_16bit: true,
        storage_buffer_8bit: true,
        workgroup_16bit: true,
        shader_float16: true,
        ..StorageCapabilities::default()
    };
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).expect("valid MMA DeviceSpec")
}

fn apple9_mma_device_spec() -> DeviceSpec {
    let mk = |elem| MatrixAtomSpec {
        m: 8,
        n: 8,
        k: 8,
        a: elem,
        b: elem,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    with_mma_capabilities(
        common::apple9_device_spec(),
        vec![mk(MatrixElem::F16), mk(MatrixElem::BF16)],
    )
}

fn sm86_mma_device_spec() -> DeviceSpec {
    let mk_fp = |elem| MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 16,
        a: elem,
        b: elem,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let s8 = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 32,
        a: MatrixElem::S8,
        b: MatrixElem::S8,
        acc: MatrixElem::S32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    with_mma_capabilities(
        common::sm86_device_spec(),
        vec![mk_fp(MatrixElem::F16), mk_fp(MatrixElem::BF16), s8],
    )
}

#[test]
fn absorbed_dense_output_residual_epilogue_fuses_into_single_launch_at_decode_and_prefill() {
    let h = 2560u32;
    let f = 4096u32;
    let sn = 1u32;
    let devices: [(&str, DeviceSpec); 2] = [
        ("apple9", apple9_mma_device_spec()),
        ("sm86", sm86_mma_device_spec()),
    ];

    for (regime, rows, is_prefill) in [("decode", 1u32, false), ("prefill", 512u32, true)] {
        for (a_name, dw_name) in [("f16", "q8g32s"), ("f16", "f16")] {
            let base = lift_real_dense_output(rows, h, f, sn, a_name, dw_name);
            let a_fmt = OperandFormat::from_registry_name(a_name).expect("A format");
            let dw_fmt = OperandFormat::from_registry_name(dw_name).expect("DW format");
            let a_bytes = u64::from(rows)
                * u64::from(f).div_ceil(u64::from(a_fmt.elems_per_block()))
                * u64::from(a_fmt.bytes_per_block());
            let dw_bytes = u64::from(h)
                * u64::from(f).div_ceil(u64::from(dw_fmt.elems_per_block()))
                * u64::from(dw_fmt.bytes_per_block());
            let out_rows_bytes = u64::from(rows) * 4;
            let residual_bytes = u64::from(rows) * u64::from(h) * 4;
            let out_bytes = u64::from(rows) * u64::from(h) * 4;
            let expected_fused_global_bytes =
                a_bytes + dw_bytes + out_rows_bytes + residual_bytes + out_bytes;

            for inline_unit_lane in [true, false] {
                let program = with_absorbed_dense_output_epilogue(&base, inline_unit_lane);
                let mode = if inline_unit_lane {
                    "inlined_sn1_zero"
                } else {
                    "nested_sn1_parfor"
                };

                for (dev_name, device) in &devices {
                    let label = format!(
                        "dense_output({regime}, M={rows}, {a_name}x{dw_name}, {mode}, {dev_name})"
                    );
                    let graph = build_plan_graph_for_device_spec(
                        &program,
                        device,
                        &program.precision,
                        Some(rows),
                        None,
                    )
                    .unwrap_or_else(|e| panic!("{label}: build_plan_graph failed: {e:?}"));
                    let contract_ops = graph
                        .ops
                        .iter()
                        .filter(|op| matches!(op.kind, ScheduledOpKind::Contract { .. }))
                        .count();
                    assert_eq!(contract_ops, 1, "{label}: expected exactly 1 Contract op");

                    let alts = propose_plan_graph_alternatives_for_device_spec(
                        &graph,
                        &program,
                        is_prefill,
                        device,
                        false,
                        None,
                    )
                    .unwrap_or_else(|e| {
                        panic!("{label}: propose_plan_graph_alternatives failed: {e:?}")
                    });
                    assert!(!alts.alternatives.is_empty(), "{label}: empty frontier");

                    let mut saw_single_launch_mrw = false;
                    let mut saw_single_launch_mma = false;
                    for alt in &alts.alternatives {
                        let is_split_k = alt.alternative.diagnostic_label == "contract_split_k";
                        if is_split_k {
                            assert_eq!(
                                alt.launch_units.len(),
                                2,
                                "{label}: split-K must attach absorbed epilogue to merge launch (2 launches total, never 3)"
                            );
                        } else {
                            assert_eq!(
                                alt.launch_units.len(),
                                1,
                                "{label}: direct absorbed dense_output must fuse into 1 launch (zero separate residual-add launch), got {} ({:?})",
                                alt.launch_units.len(),
                                alt.launch_units
                                    .iter()
                                    .map(|u| &u.launch_payload.physical_spec.id)
                                    .collect::<Vec<_>>()
                            );
                            let fused = &alt.launch_units[0].launch_payload.physical_spec;
                            assert_no_forbidden_proofs(&label, fused.instruction_demand.unresolved);
                            assert_eq!(
                                fused.global_bytes, expected_fused_global_bytes,
                                "{label}: fused global_bytes must equal exact DRAM floor (A+W+out_rows+residual+out, zero phantom accumulator scratch write/read)"
                            );
                        }

                        for unit in &alt.launch_units {
                            assert_no_forbidden_proofs(
                                &label,
                                unit.launch_payload
                                    .physical_spec
                                    .instruction_demand
                                    .unresolved,
                            );
                        }

                        match &alt.launch_units[0].payload {
                            TypedOpExecutionPayload::ContractMap(
                                ContractMapPayload::ContractMultiRowWarp { .. },
                            ) if !is_split_k => {
                                saw_single_launch_mrw = true;
                            }
                            TypedOpExecutionPayload::ContractMap(
                                ContractMapPayload::ContractTensorCoreMma { realization, .. },
                            ) => {
                                saw_single_launch_mma = true;
                                assert_eq!(
                                    realization.tile_pipeline.epilogue,
                                    EpilogueFusionPolicy::SharedStageFusedConsumer,
                                    "{label}: MMA with absorbed residual epilogue must use SharedStageFusedConsumer"
                                );
                                assert_eq!(
                                    realization.tile_pipeline.cta_swizzle,
                                    CtaSwizzlePolicy::None,
                                    "{label}: SharedStageFusedConsumer must forbid SerpentineM swizzle"
                                );
                            }
                            _ => {}
                        }
                    }

                    assert!(
                        saw_single_launch_mrw,
                        "{label}: expected at least one single-launch fused MRW alternative"
                    );
                    if is_prefill {
                        assert!(
                            saw_single_launch_mma,
                            "{label}: expected at least one single-launch fused MMA alternative for prefill"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn trailing_singleton_sn1_packs_20_ctas_per_row_not_2560() {
    let h = 2560u32;
    let f = 4096u32;
    let sn = 1u32;
    let device = common::sm86_device_spec();

    for (label, rows, regime, is_prefill) in [
        ("decode", 1u32, RegionDispatchRegime::Decode { batch_m: 1 }, false),
        (
            "prefill",
            512u32,
            RegionDispatchRegime::Prefill { batch_m: 512 },
            true,
        ),
    ] {
        let program = lift_real_dense_output(rows, h, f, sn, "f16", "q8g32s");
        let port_bindings: Vec<EntryPortBinding> = program
            .params
            .iter()
            .enumerate()
            .filter_map(|(i, p)| match p {
                seismic_loop_ir::RegionParam::Tensor(tid) => Some(EntryPortBinding {
                    port_name: format!("p{i}"),
                    local_tensor: *tid,
                    target: RegionPortTarget::External {
                        name: format!("ext_{i}"),
                        is_mut: i + 1 == program.params.len(),
                    },
                }),
                _ => None,
            })
            .collect();

        // 1. Direct standalone movement provider check on `out: &[O, SN=1, H=2560] f32`:
        //    proves `block_threads = 128` packs `2560 / 128 = 20` CTAs/row (NEVER `2,560` CTAs/row).
        let graph_raw = build_plan_graph_for_device_spec(
            &program,
            &device,
            &program.precision,
            Some(rows),
            None,
        )
        .expect("build_plan_graph");
        let map_op = graph_raw
            .ops
            .iter()
            .find_map(|op| match &op.kind {
                ScheduledOpKind::Map(m) => Some(m),
                _ => None,
            })
            .expect("expected residual Map op in lifted dense_output");
        let out_tid = map_op.output_tensors[0];
        let out_view = program
            .views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == out_tid => Some(view),
                _ => None,
            })
            .expect("out physical view");
        let ctx = ProviderPlanContext {
            device: &device,
            val_equiv: &graph_raw.val_equiv,
            is_prefill,
            exact_precision: false,
        };
        let req = MovementProviderRequest {
            contract_axes: &graph_raw.contract_axes,
            origin: "dense_output_sn1_packing",
            primary_view: (Some(out_tid), out_view),
            reads: &[MovementRead::Tensor(out_view.storage, DType::F32)],
            output_storages: &[out_view.storage],
            staging_tile_elems: None,
        };
        let frontier = propose_map_frontier_for_device_spec(&ctx, &device, map_op, &req)
            .expect("propose_map_frontier");
        let scalar = frontier
            .frontier
            .into_surviving_records()
            .into_iter()
            .find(|r| r.alternative.physical_spec.id == "map_thread_strided_scalar")
            .expect("scalar thread-strided candidate");
        let spec = &scalar.alternative.physical_spec;
        assert_eq!(spec.block_threads, 128);
        let total_ctas: u64 = spec.estimated_grid.into_iter().product();
        assert_eq!(
            total_ctas,
            u64::from(rows) * 20,
            "{label}: SN=1 must pack 20 CTAs/row (total {}), never 2,560 CTAs/row ({})",
            u64::from(rows) * 20,
            u64::from(rows) * 2560
        );

        // 2. Composed real `feed_forward.seismic::dense_output` check: every emitted movement
        //    unit is fully proved (zero missing movement/symbolic flags) and never explodes to
        //    2,560 CTAs/row.
        let composed = compose_region_for_device_spec(
            &[RegionEntryInput {
                entry_name: "dense_output".into(),
                bindings_signature: format!("p1_{label}_{rows}"),
                program,
                port_bindings,
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            }],
            regime,
            &device,
        )
        .expect("compose_region");
        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &device,
            Some(rows),
            None,
            None,
            None,
        )
        .expect("build_plan_graph_from_composed");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &composed.program,
            is_prefill,
            &device,
            false,
            None,
        )
        .expect("propose_plan_graph_alternatives");
        assert!(!alts.alternatives.is_empty());
        for alt in &alts.alternatives {
            for unit in &alt.launch_units {
                let u_spec = &unit.launch_payload.physical_spec;
                assert_no_forbidden_proofs(label, u_spec.instruction_demand.unresolved);
                if matches!(
                    unit.payload,
                    TypedOpExecutionPayload::ContractMap(
                        ContractMapPayload::Map { .. } | ContractMapPayload::IndexedAccess { .. }
                    )
                ) {
                    let ctas: u64 = u_spec.estimated_grid.into_iter().product();
                    assert!(
                        ctas < u64::from(rows) * 2560,
                        "{label}: movement unit must never launch 2,560 CTAs/row (got {:?})",
                        u_spec.estimated_grid
                    );
                }
            }
        }
    }
}

fn epilogue_unresolved_flags(program: &Computation, rows: u32, device: &DeviceSpec) -> MissingServiceRates {
    let graph = build_plan_graph_for_device_spec(
        program,
        device,
        &program.precision,
        Some(rows),
        None,
    )
    .expect("build_plan_graph");
    let alts = propose_plan_graph_alternatives_for_device_spec(
        &graph,
        program,
        false,
        device,
        false,
        None,
    )
    .expect("propose_plan_graph_alternatives");
    alts.alternatives
        .iter()
        .flat_map(|alt| alt.launch_units.iter())
        .fold(MissingServiceRates::default(), |mut acc, u| {
            acc |= u.launch_payload.physical_spec.instruction_demand.unresolved;
            acc
        })
}

fn mutate_absorbed_epilogue(
    program: &mut Computation,
    f: impl FnOnce(&mut ContractEpilogue),
) {
    let (_, Statement::ParFor { body, .. }) = &mut program.body.stmts[0] else {
        panic!("expected top-level ParFor");
    };
    let (_, Statement::Contract(spec)) = &mut body.stmts[0] else {
        panic!("expected Contract");
    };
    f(spec.epilogue.as_mut().expect("expected absorbed epilogue"));
}

#[test]
fn negative_controls_reject_aliasing_out_of_domain_and_non_elementwise_epilogues() {
    let device = common::sm86_device_spec();
    let base = lift_real_dense_output(4, 256, 512, 1, "f16", "f16");
    let absorbed_clean = with_absorbed_dense_output_epilogue(&base, true);
    assert_no_forbidden_proofs("clean baseline", epilogue_unresolved_flags(&absorbed_clean, 4, &device));

    // Negative control 1: Out-of-domain singleton-zero (`out[row, 0, col]` when `SN = 4 != 1`).
    {
        let mut bad_sn = absorbed_clean.clone();
        // Change SN dim fact from 1 to 4 while keeping `Const(0)` in `out[row, 0, col]`.
        let sn_param = bad_sn
            .views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == TensorId(4) => match &view.extents[1] {
                    SymExpr::Param(vid) => Some(*vid),
                    _ => None,
                },
                _ => None,
            })
            .expect("SN param on out view");
        bad_sn.dim_facts.known_consts.insert(sn_param, 4);
        let flags = epilogue_unresolved_flags(&bad_sn, 4, &device);
        assert!(
            flags.contains(MissingServiceRates::MOVEMENT_ACCESS),
            "out[row, 0, col] with SN=4 must fail closed with MOVEMENT_ACCESS, got {flags:?}"
        );
    }

    // Negative control 2: Unproven symbolic `SN` (`out[row, 0, col]` without `SN == 1` fact).
    {
        let mut unproven_sn = absorbed_clean.clone();
        let sn_param = unproven_sn
            .views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == TensorId(4) => match &view.extents[1] {
                    SymExpr::Param(vid) => Some(*vid),
                    _ => None,
                },
                _ => None,
            })
            .expect("SN param on out view");
        unproven_sn.dim_facts.known_consts.remove(&sn_param);
        let flags = epilogue_unresolved_flags(&unproven_sn, 4, &device);
        assert!(
            flags.contains(MissingServiceRates::MOVEMENT_ACCESS),
            "out[row, 0, col] with unproven symbolic SN must fail closed with MOVEMENT_ACCESS, got {flags:?}"
        );
    }

    // Negative control 3: Out-of-bounds constant index (`out[row, 1, col]` even when `SN == 1`).
    {
        let mut oob_const = absorbed_clean.clone();
        mutate_absorbed_epilogue(&mut oob_const, |ep| {
            for (_, stmt) in &mut ep.body.stmts {
                if let Statement::Store { indices, .. } = stmt {
                    indices[1] = PureExpr::Const(ReferenceScalar::U32(1));
                }
            }
        });
        let flags = epilogue_unresolved_flags(&oob_const, 4, &device);
        assert!(
            flags.contains(MissingServiceRates::MOVEMENT_ACCESS),
            "out[row, 1, col] must fail closed with MOVEMENT_ACCESS, got {flags:?}"
        );
    }

    // Negative control 4: Non-elementwise cross-column dependency (`residual[row, 0, col + 1]`).
    {
        let mut shifted = absorbed_clean.clone();
        mutate_absorbed_epilogue(&mut shifted, |ep| {
            for (_, stmt) in &mut ep.body.stmts {
                if let Statement::Load { tensor, indices, .. } = stmt {
                    if *tensor == TensorId(0) {
                        let col = indices[2].clone();
                        indices[2] = PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(col),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            dtype: DType::U32,
                        };
                    }
                }
            }
        });
        let flags = epilogue_unresolved_flags(&shifted, 4, &device);
        assert!(
            flags.contains(MissingServiceRates::MOVEMENT_ACCESS),
            "cross-column shifted residual[r, 0, col + 1] must fail closed with MOVEMENT_ACCESS, got {flags:?}"
        );
    }

    // Negative control 5: Distinct input tensor aliasing `out`'s `StorageId` in direct epilogue read.
    {
        let mut aliased = absorbed_clean.clone();
        let out_storage = aliased
            .views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == TensorId(4) => Some(view.storage),
                _ => None,
            })
            .expect("out storage");
        for v in &mut aliased.views {
            if let ViewDecl::Physical { id, view, .. } = v {
                if *id == TensorId(0) {
                    view.storage = out_storage;
                }
            }
        }
        // Replace gathered residual[out_rows[row], 0, col] with direct aliased load residual[row, 0, col]
        // so `checked_map_work` owns the load directly and MUST reject the distinct-TensorId StorageId alias.
        mutate_absorbed_epilogue(&mut aliased, |ep| {
            let row_axis = ep
                .body
                .stmts
                .iter()
                .find_map(|(_, s)| match s {
                    Statement::Store { indices, .. } => Some(indices[0].clone()),
                    _ => None,
                })
                .expect("row axis");
            ep.body
                .stmts
                .retain(|(_, s)| !matches!(s, Statement::Load { tensor, .. } if *tensor == TensorId(3)));
            for (_, stmt) in &mut ep.body.stmts {
                if let Statement::Load { tensor, indices, .. } = stmt {
                    if *tensor == TensorId(0) {
                        indices[0] = row_axis.clone();
                    }
                }
            }
        });
        let flags = epilogue_unresolved_flags(&aliased, 4, &device);
        assert!(
            flags.contains(MissingServiceRates::MOVEMENT_ACCESS),
            "distinct TensorId aliasing out's StorageId must fail closed with MOVEMENT_ACCESS, got {flags:?}"
        );
    }

    // Negative control 6: Opaque uncalibrated math op (`Sin`) inside the absorbed epilogue.
    {
        let mut opaque = absorbed_clean.clone();
        mutate_absorbed_epilogue(&mut opaque, |ep| {
            for (_, stmt) in &mut ep.body.stmts {
                if let Statement::Store { value, .. } = stmt {
                    *value = PureExpr::Math {
                        op: PureMathOp::Sin,
                        args: vec![value.clone()],
                        dtype: DType::F32,
                    };
                }
            }
        });
        let flags = epilogue_unresolved_flags(&opaque, 4, &device);
        assert!(
            flags.contains(MissingServiceRates::MOVEMENT_BODY),
            "uncalibrated Sin op in absorbed epilogue must fail closed with MOVEMENT_BODY, got {flags:?}"
        );
    }

    let _ = (ControlScopeId(0), StmtId(0), WorkDomainId(0));
}

fn external_port_bindings_for(program: &Computation) -> Vec<EntryPortBinding> {
    program
        .params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| match p {
            seismic_loop_ir::RegionParam::Tensor(tid) => {
                let is_mut = program.views.iter().any(|v| match v {
                    ViewDecl::Physical { id, view, .. } if id == tid => view.access.is_mutable(),
                    _ => false,
                });
                Some(EntryPortBinding {
                    port_name: format!("p{i}"),
                    local_tensor: *tid,
                    target: RegionPortTarget::External {
                        name: format!("ext_{i}"),
                        is_mut,
                    },
                })
            }
            _ => None,
        })
        .collect()
}

fn compose_single_entry(
    entry_name: &str,
    sig: &str,
    program: Computation,
    regime: RegionDispatchRegime,
    device: &DeviceSpec,
) -> seismic_schedule::planning::region_compose::ComposedRegion {
    let port_bindings = external_port_bindings_for(&program);
    compose_region_for_device_spec(
        &[RegionEntryInput {
            entry_name: entry_name.into(),
            bindings_signature: sig.into(),
            program,
            port_bindings,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }],
        regime,
        device,
    )
    .expect("compose_region_for_device_spec")
}

fn find_single_contract_in_program(program: &Computation) -> &seismic_loop_ir::compute::ContractSpec {
    fn walk<'a>(
        block: &'a ComputationBlock,
        out: &mut Vec<&'a seismic_loop_ir::compute::ContractSpec>,
    ) {
        for (_, st) in &block.stmts {
            match st {
                Statement::Contract(spec) => out.push(spec),
                Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => walk(body, out),
                _ => {}
            }
        }
    }
    let mut found = Vec::new();
    walk(&program.body, &mut found);
    assert_eq!(found.len(), 1, "expected exactly 1 Contract in program");
    found[0]
}

fn block_has_nested_par_for(block: &ComputationBlock) -> bool {
    block.stmts.iter().any(|(_, st)| match st {
        Statement::ParFor { .. } => true,
        Statement::SeqFor { body, .. } => block_has_nested_par_for(body),
        _ => false,
    })
}

#[test]
fn untouched_feed_forward_dense_output_auto_absorbs_epilogue_and_fuses_to_single_launch() {
    let h = 2560u32;
    let f = 4096u32;
    let sn = 1u32;
    let devices: [(&str, DeviceSpec); 2] = [
        ("apple9", apple9_mma_device_spec()),
        ("sm86", sm86_mma_device_spec()),
    ];

    for (regime_name, rows, regime, is_prefill) in [
        ("decode", 1u32, RegionDispatchRegime::Decode { batch_m: 1 }, false),
        (
            "prefill",
            512u32,
            RegionDispatchRegime::Prefill { batch_m: 512 },
            true,
        ),
    ] {
        for (a_name, dw_name) in [("f16", "q8g32s"), ("f16", "f16")] {
            let a_fmt = OperandFormat::from_registry_name(a_name).expect("A format");
            let dw_fmt = OperandFormat::from_registry_name(dw_name).expect("DW format");
            let a_bytes = u64::from(rows)
                * u64::from(f).div_ceil(u64::from(a_fmt.elems_per_block()))
                * u64::from(a_fmt.bytes_per_block());
            let dw_bytes = u64::from(h)
                * u64::from(f).div_ceil(u64::from(dw_fmt.elems_per_block()))
                * u64::from(dw_fmt.bytes_per_block());
            let out_rows_bytes = u64::from(rows) * 4;
            let residual_bytes = u64::from(rows) * u64::from(h) * 4;
            let out_bytes = u64::from(rows) * u64::from(h) * 4;
            let expected_fused_global_bytes =
                a_bytes + dw_bytes + out_rows_bytes + residual_bytes + out_bytes;

            for (dev_name, device) in &devices {
                let label = format!(
                    "untouched_dense_output({regime_name}, M={rows}, {a_name}x{dw_name}, {dev_name})"
                );
                // Strictly UNMODIFIED, UNTOUCHED feed_forward.seismic::dense_output!
                let base = lift_real_dense_output(rows, h, f, sn, a_name, dw_name);
                let composed = compose_single_entry(
                    "dense_output",
                    &format!("untouched_{regime_name}_{rows}_{a_name}_{dw_name}"),
                    base,
                    regime,
                    device,
                );

                // 1. Structural proof: `compose_region` automatically inlined unit `lane: 0..SN`,
                //    forwarded `projected` from `Contract`, absorbed residual-add into `ContractSpec.epilogue`,
                //    and eliminated `projected` scratch completely.
                assert_eq!(
                    composed.program.body.stmts.len(),
                    1,
                    "{label}: expected 1 fused top-level ParFor after compose_region"
                );
                assert!(
                    composed.program.body.local_scratches.is_empty(),
                    "{label}: projected scratch must be completely elided, got {:?}",
                    composed.program.body.local_scratches
                );
                assert!(
                    !composed.program.views.iter().any(|v| matches!(
                        v,
                        ViewDecl::Physical {
                            role: seismic_loop_ir::TensorRole::Scratch,
                            ..
                        }
                    )),
                    "{label}: zero Scratch physical views may remain after absorption"
                );
                let spec = find_single_contract_in_program(&composed.program);
                let ep = spec
                    .epilogue
                    .as_ref()
                    .unwrap_or_else(|| panic!("{label}: expected absorbed ContractSpec.epilogue"));
                assert!(
                    !ep.is_direct_terminal_store(),
                    "{label}: epilogue must be the absorbed residual-add, not direct projected store"
                );
                assert!(
                    ep.output_tensor.is_some(),
                    "{label}: absorbed epilogue must record destination `out` tensor"
                );

                // 2. Real planner + scheduler proof: 1 fused launch with exact DRAM floor
                //    `global_bytes` and zero forbidden missing proofs.
                let graph = build_plan_graph_from_composed_for_device_spec(
                    &composed,
                    device,
                    Some(rows),
                    None,
                    None,
                    None,
                )
                .unwrap_or_else(|e| panic!("{label}: build_plan_graph_from_composed failed: {e:?}"));
                let contract_ops = graph
                    .ops
                    .iter()
                    .filter(|op| matches!(op.kind, ScheduledOpKind::Contract { .. }))
                    .count();
                assert_eq!(contract_ops, 1, "{label}: expected exactly 1 Contract op");

                let alts = propose_plan_graph_alternatives_for_device_spec(
                    &graph,
                    &composed.program,
                    is_prefill,
                    device,
                    false,
                    None,
                )
                .unwrap_or_else(|e| {
                    panic!("{label}: propose_plan_graph_alternatives failed: {e:?}")
                });
                assert!(!alts.alternatives.is_empty(), "{label}: empty frontier");

                let mut saw_single_launch_mrw = false;
                let mut saw_single_launch_mma = false;
                for alt in &alts.alternatives {
                    let is_split_k = alt.alternative.diagnostic_label == "contract_split_k";
                    if is_split_k {
                        assert_eq!(
                            alt.launch_units.len(),
                            2,
                            "{label}: split-K must attach absorbed epilogue to merge launch (2 launches total)"
                        );
                    } else {
                        assert_eq!(
                            alt.launch_units.len(),
                            1,
                            "{label}: direct untouched dense_output must fuse into 1 launch, got {} ({:?})",
                            alt.launch_units.len(),
                            alt.launch_units
                                .iter()
                                .map(|u| &u.launch_payload.physical_spec.id)
                                .collect::<Vec<_>>()
                        );
                        let fused = &alt.launch_units[0].launch_payload.physical_spec;
                        assert_no_forbidden_proofs(&label, fused.instruction_demand.unresolved);
                        assert_eq!(
                            fused.global_bytes, expected_fused_global_bytes,
                            "{label}: fused global_bytes must equal exact DRAM floor (zero projected scratch)"
                        );
                    }
                    for unit in &alt.launch_units {
                        assert_no_forbidden_proofs(
                            &label,
                            unit.launch_payload
                                .physical_spec
                                .instruction_demand
                                .unresolved,
                        );
                    }
                    match &alt.launch_units[0].payload {
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractMultiRowWarp { .. },
                        ) if !is_split_k => {
                            saw_single_launch_mrw = true;
                        }
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractTensorCoreMma { realization, .. },
                        ) => {
                            saw_single_launch_mma = true;
                            assert_eq!(
                                realization.tile_pipeline.epilogue,
                                EpilogueFusionPolicy::SharedStageFusedConsumer,
                                "{label}: MMA with absorbed epilogue must use SharedStageFusedConsumer"
                            );
                            assert_eq!(
                                realization.tile_pipeline.cta_swizzle,
                                CtaSwizzlePolicy::None,
                                "{label}: SharedStageFusedConsumer must forbid SerpentineM swizzle"
                            );
                        }
                        _ => {}
                    }
                }
                assert!(
                    saw_single_launch_mrw,
                    "{label}: expected at least one single-launch fused MRW alternative"
                );
                if is_prefill {
                    assert!(
                        saw_single_launch_mma,
                        "{label}: expected at least one single-launch fused MMA alternative for prefill"
                    );
                }
            }
        }
    }
}

#[test]
fn general_contract_bias_activation_epilogue_auto_absorbs_without_dense_output_hardcoding() {
    let source = r#"
fn linear_bias_relu<dim M, dim N, dim K, A: Float, W: Numeric>(
    x: &[M, K] A,
    w: &[N, K] W,
    bias: &[N] f32,
    out: &mut [M, N] f32,
) where K % 32 == 0 {
    let prod: [M, N] f32 = par for (row, col) in (0..M, 0..N) {
        contract for k in 0..K {
            (x[row, k], w[col, k])
        }
    };
    par for (row, col) in (0..M, 0..N) {
        let v = prod[row, col] + bias[col];
        out[row, col] = max(v, 0.0);
    }
}
"#;
    let parsed = parse_module(source).expect("parse linear_bias_relu");
    let checked = check_module(source, &parsed).expect("check linear_bias_relu");
    let mut b = StagedBindings::default();
    b.known_dims.insert("M".into(), 16);
    b.known_dims.insert("N".into(), 256);
    b.known_dims.insert("K".into(), 512);
    b.reprs.insert("A".into(), representation("f16").unwrap());
    b.reprs.insert("W".into(), representation("f16").unwrap());
    let mono = monomorphize_entry(
        &checked,
        "linear_bias_relu",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize");
    let program = lift_monomorphized_entry(&mono).expect("lift").program;

    let device = sm86_mma_device_spec();
    let composed = compose_single_entry(
        "linear_bias_relu",
        "general_bias_relu",
        program,
        RegionDispatchRegime::Prefill { batch_m: 16 },
        &device,
    );
    assert_eq!(composed.program.body.stmts.len(), 1);
    assert!(
        composed.program.body.local_scratches.is_empty(),
        "general linear_bias_relu scratch must be elided"
    );
    let spec = find_single_contract_in_program(&composed.program);
    let ep = spec
        .epilogue
        .as_ref()
        .expect("bias + relu must be absorbed into ContractSpec.epilogue");
    assert!(!ep.is_direct_terminal_store());
    assert!(ep.output_tensor.is_some());
}

#[test]
fn compose_region_negative_controls_fail_closed_on_sn_aliasing_multi_consumer_and_shifted_access() {
    let device = common::sm86_device_spec();
    let rows = 4u32;
    let regime = RegionDispatchRegime::Decode { batch_m: rows };

    // Helper: identify `SN` param ValId on `out` (TensorId(4)) of lifted dense_output.
    let find_sn_param = |p: &Computation| -> seismic_loop_ir::ValId {
        p.views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == TensorId(4) => match &view.extents[1]
                {
                    SymExpr::Param(vid) => Some(*vid),
                    _ => None,
                },
                _ => None,
            })
            .expect("SN param on out view")
    };

    // Helper: assert `projected` scratch was NOT elided and `ContractSpec.epilogue` did NOT absorb `out`.
    let assert_not_elided_or_absorbed = |label: &str, composed: &seismic_schedule::planning::region_compose::ComposedRegion| {
        assert!(
            !composed.program.body.local_scratches.is_empty(),
            "{label}: projected scratch must NOT be elided"
        );
        let spec = find_single_contract_in_program(&composed.program);
        let ep = spec
            .epilogue
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: expected original direct projected epilogue"));
        assert!(
            ep.is_direct_terminal_store(),
            "{label}: epilogue must remain the original direct terminal store to projected (never absorbed)"
        );
        let ep_out = ep.output_tensor.expect("direct store output tensor");
        assert!(
            composed.program.body.local_scratches.contains(&ep_out),
            "{label}: Contract epilogue output must remain the projected scratch, not external out"
        );
    };

    // Negative Control 1: `SN = 4` MUST NOT inline `lane -> 0` and MUST NOT absorb or elide `projected`.
    {
        let mut prog = lift_real_dense_output(rows, 256, 512, 1, "f16", "f16");
        let sn_param = find_sn_param(&prog);
        prog.dim_facts.known_consts.insert(sn_param, 4);
        let composed = compose_single_entry("dense_output", "neg_sn4", prog, regime, &device);
        assert_not_elided_or_absorbed("SN=4", &composed);
        let (_, Statement::ParFor { body, .. }) = &composed.program.body.stmts[0] else {
            panic!("expected top-level ParFor");
        };
        assert!(
            block_has_nested_par_for(body),
            "SN=4 must preserve nested ParFor(lane: 0..4) instead of falsely inlining lane -> 0"
        );
    }

    // Negative Control 2: Unproven symbolic `SN` MUST NOT inline `lane -> 0` and MUST NOT absorb or elide `projected`.
    {
        let mut prog = lift_real_dense_output(rows, 256, 512, 1, "f16", "f16");
        let sn_param = find_sn_param(&prog);
        prog.dim_facts.known_consts.remove(&sn_param);
        let composed =
            compose_single_entry("dense_output", "neg_symbolic_sn", prog, regime, &device);
        assert_not_elided_or_absorbed("unproven_SN", &composed);
        let (_, Statement::ParFor { body, .. }) = &composed.program.body.stmts[0] else {
            panic!("expected top-level ParFor");
        };
        assert!(
            block_has_nested_par_for(body),
            "unproven symbolic SN must preserve nested ParFor(lane: 0..SN) instead of falsely inlining lane -> 0"
        );
    }

    // Negative Control 3: Distinct `TensorId` (`residual`) aliasing `out`'s `StorageId` MUST NOT elide or absorb.
    {
        let mut prog = lift_real_dense_output(rows, 256, 512, 1, "f16", "f16");
        let out_storage = prog
            .views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == TensorId(4) => Some(view.storage),
                _ => None,
            })
            .expect("out storage");
        for v in &mut prog.views {
            if let ViewDecl::Physical { id, view, .. } = v {
                if *id == TensorId(0) {
                    view.storage = out_storage;
                }
            }
        }
        let composed =
            compose_single_entry("dense_output", "neg_alias_residual_out", prog, regime, &device);
        assert_not_elided_or_absorbed("residual_aliases_out", &composed);
    }

    // Negative Control 4: `out` aliasing contraction input `product`'s `StorageId` MUST NOT fuse, elide, or absorb.
    {
        let mut prog = lift_real_dense_output(rows, 256, 512, 1, "f16", "f16");
        let prod_storage = prog
            .views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == TensorId(1) => Some(view.storage),
                _ => None,
            })
            .expect("product storage");
        for v in &mut prog.views {
            if let ViewDecl::Physical { id, view, .. } = v {
                if *id == TensorId(4) {
                    view.storage = prod_storage;
                }
            }
        }
        let composed =
            compose_single_entry("dense_output", "neg_alias_input_out", prog, regime, &device);
        assert_eq!(
            composed.program.body.stmts.len(),
            2,
            "out aliasing contraction input must refuse ParFor fusion entirely"
        );
        assert_not_elided_or_absorbed("out_aliases_contract_input", &composed);
    }

    // Negative Control 5: Multi-consumer `projected` scratch MUST NOT elide or absorb.
    {
        let source = r#"
fn multi_consumer_projected<dim M, dim N, dim K, A: Float, W: Numeric>(
    x: &[M, K] A,
    w: &[N, K] W,
    bias: &[N] f32,
    out1: &mut [M, N] f32,
    out2: &mut [M, N] f32,
) where K % 32 == 0 {
    let projected: [M, N] f32 = par for (row, col) in (0..M, 0..N) {
        contract for k in 0..K {
            (x[row, k], w[col, k])
        }
    };
    par for (row, col) in (0..M, 0..N) {
        out1[row, col] = projected[row, col] + bias[col];
    }
    par for (row, col) in (0..M, 0..N) {
        out2[row, col] = projected[row, col] * 2.0;
    }
}
"#;
        let parsed = parse_module(source).expect("parse multi_consumer");
        let checked = check_module(source, &parsed).expect("check multi_consumer");
        let mut b = StagedBindings::default();
        b.known_dims.insert("M".into(), 4);
        b.known_dims.insert("N".into(), 256);
        b.known_dims.insert("K".into(), 512);
        b.reprs.insert("A".into(), representation("f16").unwrap());
        b.reprs.insert("W".into(), representation("f16").unwrap());
        let mono = monomorphize_entry(
            &checked,
            "multi_consumer_projected",
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize multi_consumer");
        let prog = lift_monomorphized_entry(&mono).expect("lift multi_consumer").program;
        let composed = compose_single_entry(
            "multi_consumer_projected",
            "neg_multi_consumer",
            prog,
            regime,
            &device,
        );
        assert_not_elided_or_absorbed("multi_consumer_projected", &composed);
    }

    // Negative Control 6: Cross-column shifted index (`residual[out_rows[row], lane, col + 1]`) MUST NOT elide or absorb.
    {
        let mut prog = lift_real_dense_output(rows, 256, 512, 1, "f16", "f16");
        let (_, Statement::ParFor { body, .. }) = &mut prog.body.stmts[1] else {
            panic!("expected residual ParFor");
        };
        let mut mutated = false;
        for (_, st) in &mut body.stmts {
            if let Statement::Load { tensor, indices, .. } = st {
                if *tensor == TensorId(0) {
                    let col = indices[2].clone();
                    indices[2] = PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(col),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                        dtype: DType::U32,
                    };
                    mutated = true;
                }
            }
        }
        assert!(mutated, "expected residual load to mutate");
        let composed =
            compose_single_entry("dense_output", "neg_shifted_col", prog, regime, &device);
        assert_not_elided_or_absorbed("shifted_cross_column_residual", &composed);
    }

    // Negative Control 7: `projected` scratch aliasing another view's `StorageId` MUST NOT elide or absorb.
    {
        let mut prog = lift_real_dense_output(rows, 256, 512, 1, "f16", "f16");
        let projected_tid = prog.body.local_scratches[0];
        let residual_storage = prog
            .views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == TensorId(0) => Some(view.storage),
                _ => None,
            })
            .expect("residual storage");
        for v in &mut prog.views {
            if let ViewDecl::Physical { id, view, .. } = v {
                if *id == projected_tid {
                    view.storage = residual_storage;
                }
            }
        }
        let composed =
            compose_single_entry("dense_output", "neg_alias_projected", prog, regime, &device);
        assert_not_elided_or_absorbed("projected_aliases_residual", &composed);
    }
}

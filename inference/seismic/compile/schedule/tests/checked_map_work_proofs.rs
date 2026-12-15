mod common;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
use seismic_loop_ir::compute::{Computation, Statement};
use seismic_loop_ir::{AxisId, ControlScopeId, PureExpr, StmtId, SymExpr, ValId};
use seismic_operand::{CpuArchKind, DevicePhysics, DeviceSpec, DialectVersionFloor};
use seismic_schedule::planner::{evaluate_physical_candidates, MissingServiceRates};
use seismic_schedule::planning::partition::{
    propose_plan_graph_alternatives_for_device_spec,
};
use seismic_schedule::planning::plan_graph::{
    build_plan_graph_for_device_spec, ControlGuard, ScheduledOpKind,
};
use seismic_schedule::planning::providers::{ContractMapPayload, TypedOpExecutionPayload};

fn zen4_avx512_cpu_device_spec() -> DeviceSpec {
    let (id, caps, mut limits, _, hierarchy) = common::cpu_device_spec().into_parts();
    limits.max_threads_per_cta = 16;
    limits.max_local_size = [16, 16, 16];
    DeviceSpec::try_new(
        id,
        caps,
        limits,
        DialectVersionFloor::CpuIsa {
            simd_lanes: 16,
            arch: CpuArchKind::X86_64,
        },
        hierarchy,
    )
    .expect("valid Zen 4 AVX-512 test DeviceSpec")
}

fn all_target_devices() -> Vec<(&'static str, DeviceSpec)> {
    vec![
        ("metal_apple9", common::apple9_device_spec()),
        ("cuda_sm120", common::sm120_device_spec()),
        ("vulkan_rdna3", common::rdna3_device_spec()),
        ("cpu_zen4_avx512", zen4_avx512_cpu_device_spec()),
    ]
}

fn lift_source(
    source: &str,
    entry: &str,
    bindings: StagedBindings,
    precision: PrecisionContract,
) -> Computation {
    let parsed = parse_module(source).expect("parse_module");
    let checked = check_module(source, &parsed).expect("check_module");
    let mono = monomorphize_entry(&checked, entry, bindings, precision).expect("monomorphize_entry");
    lift_monomorphized_entry(&mono)
        .expect("lift_monomorphized_entry")
        .program
}

const FORBIDDEN_PROOFS: [MissingServiceRates; 3] = [
    MissingServiceRates::MOVEMENT_BODY,
    MissingServiceRates::MOVEMENT_ACCESS,
    MissingServiceRates::SYMBOLIC_DOMAIN,
];

fn forbidden_proofs(unresolved: MissingServiceRates) -> Vec<MissingServiceRates> {
    FORBIDDEN_PROOFS
        .into_iter()
        .filter(|&flag| unresolved.contains(flag))
        .collect()
}

fn cpu_physics_for(device: &DeviceSpec) -> DevicePhysics {
    DevicePhysics::test_fixture(device, |_| Ok(1_000.0))
        .expect("calibrated CPU test DevicePhysics")
}

fn assert_all_movement_ops_proved(
    label: &str,
    program: &Computation,
    device: &DeviceSpec,
    batch_rows: Option<u32>,
    is_prefill: bool,
) {
    let graph = build_plan_graph_for_device_spec(
        program,
        device,
        &program.precision,
        batch_rows,
        None,
    )
    .unwrap_or_else(|e| panic!("{label}: build_plan_graph failed: {e:?}"));
    let alts = propose_plan_graph_alternatives_for_device_spec(
        &graph,
        program,
        is_prefill,
        device,
        false,
        None,
    )
    .unwrap_or_else(|e| panic!("{label}: propose_plan_graph_alternatives failed: {e:?}"));
    assert!(
        !alts.alternatives.is_empty(),
        "{label}: expected at least one alternative"
    );
    let mut cpu_has_matching_alt = device.cpu_simd_lanes().is_none();
    let cpu_physics = device.cpu_simd_lanes().map(|_| cpu_physics_for(device));
    assert!(
        graph
            .ops
            .iter()
            .any(|op| matches!(op.kind, ScheduledOpKind::Map(_) | ScheduledOpKind::IndexedAccess(_))),
        "{label}: expected at least one movement op in PlanGraph"
    );
    for (alt_idx, alt) in alts.alternatives.iter().enumerate() {
        let mut alt_cpu_ok = true;
        for (u_idx, unit) in alt.launch_units.iter().enumerate() {
            let is_movement = matches!(
                unit.payload,
                TypedOpExecutionPayload::ContractMap(
                    ContractMapPayload::Map { .. } | ContractMapPayload::IndexedAccess { .. }
                )
            );
            let spec = &unit.launch_payload.physical_spec;
            let bad = forbidden_proofs(spec.instruction_demand.unresolved);
            if is_movement {
                assert!(
                    bad.is_empty(),
                    "{label}: alt[{alt_idx}] unit[{u_idx}] ({}) has forbidden missing proofs: {:?} (all missing: {:?})",
                    spec.id,
                    bad,
                    spec.instruction_demand.unresolved,
                );
            } else {
                // Non-movement units (e.g. guarded/3D/ArgMax reductions with coupled movement ops)
                // must never fail with movement-body or movement-access missing proofs.
                assert!(
                    !spec
                        .instruction_demand
                        .unresolved
                        .contains(MissingServiceRates::MOVEMENT_BODY)
                        && !spec
                            .instruction_demand
                            .unresolved
                            .contains(MissingServiceRates::MOVEMENT_ACCESS),
                    "{label}: alt[{alt_idx}] unit[{u_idx}] ({}) has unexpected movement missing proofs: {:?}",
                    spec.id,
                    spec.instruction_demand.unresolved,
                );
            }
            if let (Some(lanes), Some(physics)) = (device.cpu_simd_lanes(), cpu_physics.as_ref()) {
                let arith = spec.instruction_demand.arithmetic;
                if arith.requires_scalar_scope() {
                    let selected = evaluate_physical_candidates(&[spec.clone()], physics)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{label}: alt[{alt_idx}] unit[{u_idx}] ({}) evaluate_physical_candidates failed: {e}",
                                spec.id
                            )
                        });
                    let fits_cpu = !selected
                        .cost
                        .service_load
                        .missing
                        .contains(MissingServiceRates::SCALAR)
                        && if arith.packet_axis_slot().is_some() {
                            arith.fits(spec.block_threads, lanes)
                        } else {
                            spec.block_threads <= lanes
                        };
                    if !fits_cpu {
                        alt_cpu_ok = false;
                    }
                }
            }
        }
        if alt_cpu_ok {
            cpu_has_matching_alt = true;
        }
    }
    assert!(
        cpu_has_matching_alt,
        "{label}: expected at least one CPU alternative whose movement units all match simd_lanes={:?}",
        device.cpu_simd_lanes(),
    );
}

#[test]
fn embedding_rows_proves_movement_body_and_access_on_all_backends() {
    let source = r#"
fn embedding_rows<
    dim M, dim V, dim D,
    const NORMALIZE: bool,
    A: Float, EW: Numeric,
>(
    table:    &[V, D] EW,
    tokens:   &[M] Option<Index<V>>,
    scale:    f32,
    eps:      f32,
    embedded: &mut [M, D] A,
    widened:  &mut [M, D] f32,
) {
    par for row in 0..M {
        if let Some(t) = tokens[row] {
            let scaled: [D] f32 = par for col in 0..D {
                f32(table[t, col]) * scale
            };
            let inv = if NORMALIZE {
                let sq: f32 = reduce(Sum) for col in 0..D {
                    let v = scaled[col];
                    v * v
                };
                rsqrt(sq / f32(D) + eps)
            } else {
                1.0
            };
            par for col in 0..D {
                let q = A(scaled[col] * inv);
                embedded[row, col] = q;
                widened[row, col] = f32(q);
            }
        } else {
            par for col in 0..D {
                embedded[row, col] = A(0.0);
                widened[row, col] = 0.0;
            }
        }
    }
}
"#;
    for (ew_name, normalize) in [("f16", false), ("q4g32s", false), ("f16", true)] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("M".into(), 4);
        bindings.known_dims.insert("V".into(), 128);
        bindings.known_dims.insert("D".into(), 256);
        bindings.consts.insert("NORMALIZE".into(), ConstValue::Bool(normalize));
        bindings.reprs.insert("A".into(), representation("f16").unwrap());
        bindings.reprs.insert("EW".into(), representation(ew_name).unwrap());
        let program = lift_source(
            source,
            "embedding_rows",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        );
        for (name, device) in all_target_devices() {
            assert_all_movement_ops_proved(
                &format!("embedding_rows({ew_name}, norm={normalize}) on {name}"),
                &program,
                &device,
                Some(4),
                true,
            );
        }
    }
}

#[test]
fn dense_output_verify_proves_contract_epilogue_and_gather_on_all_backends() {
    let source = r#"
fn dense_output<
    dim M, dim O, dim H, dim SN, dim F,
    A: Float, DW: Numeric,
>(
    residual:    &[M, SN, H] f32,
    product:     &[O, F] A,
    down_weight: &[H, F] DW,
    out_rows:    &[O] Index<M>,
    out:         &mut [O, SN, H] f32,
) where SN == 1, F % 32 == 0 {
    let projected: [O, H] f32 = par for (row, col) in (0..O, 0..H) {
        contract for k in 0..F {
            (product[row, k], down_weight[col, k])
        }
    };
    par for (row, lane, col) in (0..O, 0..SN, 0..H) {
        let p = f32(A(projected[row, col]));
        out[row, lane, col] = residual[out_rows[row], lane, col] + p;
    }
}
"#;
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("M".into(), 8);
    bindings.known_dims.insert("O".into(), 4);
    bindings.known_dims.insert("H".into(), 256);
    bindings.known_dims.insert("SN".into(), 1);
    bindings.known_dims.insert("F".into(), 512);
    bindings.reprs.insert("A".into(), representation("f16").unwrap());
    bindings.reprs.insert("DW".into(), representation("f16").unwrap());
    let program = lift_source(
        source,
        "dense_output",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    );
    for (name, device) in all_target_devices() {
        assert_all_movement_ops_proved(
            &format!("dense_output_verify on {name}"),
            &program,
            &device,
            Some(4),
            true,
        );
    }
}

#[test]
fn sample_rows_proves_guarded_scalar_stores_on_all_backends() {
    let source = r#"
enum SampleStatus { Ok, NoCompeting, NonFinite }

exact fn sample_rows<dim SX, dim V>(
    logits: &[SX, V] f32,
    tokens: &mut [SX] Option<Index<V>>,
    status: &mut [SX] SampleStatus,
) {
    par for row in 0..SX {
        let (bad, best) = reduce(
            (bad: Or, best: ArgMaxTieLowest)
        ) for token in 0..V {
            let value = logits[row, token];
            let is_bad = value != value || value == inf;
            let admitted = !is_bad && value > -inf;
            let best_elem = if admitted {
                Some((value, token))
            } else {
                None
            };
            (is_bad, best_elem)
        };

        if bad {
            tokens[row] = None;
            status[row] = SampleStatus::NonFinite;
        } else if let Some((_, winner)) = best {
            tokens[row] = Some(winner);
            status[row] = SampleStatus::Ok;
        } else {
            tokens[row] = None;
            status[row] = SampleStatus::NoCompeting;
        }
    }
}
"#;
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("SX".into(), 4);
    bindings.known_dims.insert("V".into(), 256);
    let program = lift_source(source, "sample_rows", bindings, PrecisionContract::Exact);
    for (name, device) in all_target_devices() {
        assert_all_movement_ops_proved(
            &format!("sample_rows on {name}"),
            &program,
            &device,
            Some(4),
            false,
        );
    }
}

#[test]
fn copy_rows_proves_repack_movement_under_seq_for_and_if_on_all_backends() {
    let source = r#"
exact fn copy_rows<
    dim N, dim T, dim KV, dim W,
    A: Repr,
>(
    rows:      &mut [T, KV, W] A @ Slab(slab_rows),
    from:      &[N] Option<Index<T>>,
    to:        &[N] Option<Index<T>>,
    slab_rows: u32,
) {
    for item in 0..N {
        if let (Some(src), Some(dst)) = (from[item], to[item]) {
            par for head in 0..KV {
                rows[dst, head, ..] = rows[src, head, ..];
            }
        }
    }
}
"#;
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("N".into(), 4);
    bindings.known_dims.insert("T".into(), 64);
    bindings.known_dims.insert("KV".into(), 4);
    bindings.known_dims.insert("W".into(), 128);
    bindings.reprs.insert("A".into(), representation("f16").unwrap());
    let program = lift_source(source, "copy_rows", bindings, PrecisionContract::Exact);
    for (name, device) in all_target_devices() {
        let graph = build_plan_graph_for_device_spec(
            &program,
            &device,
            &program.precision,
            Some(4),
            None,
        )
        .unwrap_or_else(|e| panic!("copy_rows on {name}: build_plan_graph failed: {e:?}"));
        // `rows[dst, head, ..] = rows[src, head, ..]` scatters through an
        // optional index loaded from `to[item]` across an `If` join, so
        // `plan_graph` truthfully classifies it as an indirect scatter
        // (`IndexedAccess { is_scatter: true }`) or a `Repack` `Map`.
        let has_movement = graph.ops.iter().any(|op| {
            matches!(&op.kind, ScheduledOpKind::Map(_))
                || matches!(&op.kind, ScheduledOpKind::IndexedAccess(idx) if idx.is_scatter)
        });
        assert!(
            has_movement,
            "copy_rows on {name}: expected ScheduledOpKind::Map or scatter IndexedAccess"
        );
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &program,
            false,
            &device,
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("copy_rows on {name}: propose_plan_graph_alternatives failed: {e:?}"));
        let mut checked_units = 0usize;
        for alt in &alts.alternatives {
            for unit in &alt.launch_units {
                let spec = &unit.launch_payload.physical_spec;
                checked_units += 1;
                let bad = forbidden_proofs(spec.instruction_demand.unresolved);
                assert!(
                    bad.is_empty(),
                    "copy_rows on {name}: launch unit ({}) has forbidden missing proofs: {:?}",
                    spec.id,
                    bad,
                );
            }
        }
        assert!(
            checked_units > 0,
            "copy_rows on {name}: expected at least one launch unit"
        );
    }
}

#[test]
fn attention_kv_delegated_inner_loop_matches_cpu_packet_width_16_and_all_backends() {
    let source = r#"
fn attention_inner_prep<
    dim M, dim KV, dim G, dim W,
    A: Float,
>(
    q:   &[M, KV, G, W] A,
    w:   &[W] f32,
    eps: f32,
    out: &mut [M, KV, G, W] A,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let sq: f32 = reduce(Sum) for c in 0..W {
            let v = f32(q[row, kv, g, c]);
            v * v
        };
        let inv = rsqrt(sq / f32(W) + eps);
        let qh: [W] f32 = par for c in 0..W {
            f32(A(f32(q[row, kv, g, c]) * inv * w[c]))
        };
        par for c in 0..W {
            out[row, kv, g, c] = A(qh[c]);
        }
    }
}
"#;
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("M".into(), 1);
    bindings.known_dims.insert("KV".into(), 4);
    bindings.known_dims.insert("G".into(), 4);
    bindings.known_dims.insert("W".into(), 128);
    bindings.reprs.insert("A".into(), representation("f16").unwrap());
    let program = lift_source(
        source,
        "attention_inner_prep",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    );
    for (name, device) in all_target_devices() {
        assert_all_movement_ops_proved(
            &format!("attention_kv_inner_prep on {name}"),
            &program,
            &device,
            Some(1),
            false,
        );
    }
}

#[test]
fn opaque_unprovable_map_body_still_fails_closed() {
    let source = r#"
fn simple_map<dim N>(x: &[N] f32, y: &mut [N] f32) {
    par for i in 0..N {
        y[i] = x[i] + 1.0;
    }
}
"#;
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("N".into(), 64);
    let mut program = lift_source(
        source,
        "simple_map",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    );
    // Replace the pure Add with an uncalibrated/opaque Bitcast op so checked_map_work MUST fail closed.
    let mut replaced = false;
    for (_, stmt) in &mut program.body.stmts {
        if let Statement::ParFor { body, .. } = stmt {
            for (_, inner) in &mut body.stmts {
                if let Statement::Store { value, .. } = inner {
                    *value = PureExpr::Bitcast {
                        arg: Box::new(value.clone()),
                        to: DType::F32,
                    };
                    replaced = true;
                }
            }
        }
    }
    assert!(replaced, "expected Store in ParFor body");

    let device = common::apple9_device_spec();
    let graph = build_plan_graph_for_device_spec(
        &program,
        &device,
        &program.precision,
        Some(64),
        None,
    )
    .expect("build_plan_graph");
    let alts = propose_plan_graph_alternatives_for_device_spec(
        &graph,
        &program,
        false,
        &device,
        false,
        None,
    )
    .expect("propose_plan_graph_alternatives");
    let any_missing_body = alts.alternatives.iter().any(|alt| {
        alt.launch_units.iter().any(|u| {
            u.launch_payload
                .physical_spec
                .instruction_demand
                .unresolved
                .contains(MissingServiceRates::MOVEMENT_BODY)
        })
    });
    assert!(
        any_missing_body,
        "genuinely opaque/uncalibrated map body must fail closed with MOVEMENT_BODY"
    );

    // Also verify that an out-of-bounds constant-indexed load (`x[64]` on `N=64`)
    // AND an unproved non-affine load (`x[i ^ 1]`) both fail closed with MOVEMENT_ACCESS.
    for (bad_label, bad_idx) in [
        (
            "out-of-bounds constant x[64]",
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U32(64)),
        ),
        (
            "unproved non-affine x[i ^ 1]",
            PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::BitXor,
                lhs: Box::new(PureExpr::Axis(AxisId(0))),
                rhs: Box::new(PureExpr::Const(
                    seismic_lang::reference_math::ReferenceScalar::U32(1),
                )),
                dtype: DType::U32,
            },
        ),
    ] {
        let mut bad_access = lift_source(
            source,
            "simple_map",
            {
                let mut b = StagedBindings::default();
                b.known_dims.insert("N".into(), 64);
                b
            },
            PrecisionContract::default_fidelity_margin(),
        );
        for (_, stmt) in &mut bad_access.body.stmts {
            if let Statement::ParFor { body, .. } = stmt {
                for (_, inner) in &mut body.stmts {
                    if let Statement::Load { indices, .. } = inner {
                        indices[0] = bad_idx.clone();
                    }
                }
            }
        }
        let graph = build_plan_graph_for_device_spec(
            &bad_access,
            &device,
            &bad_access.precision,
            Some(64),
            None,
        )
        .expect("build_plan_graph");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &bad_access,
            false,
            &device,
            false,
            None,
        )
        .expect("propose_plan_graph_alternatives");
        let any_missing_access = alts.alternatives.iter().any(|alt| {
            alt.launch_units.iter().any(|u| {
                u.launch_payload
                    .physical_spec
                    .instruction_demand
                    .unresolved
                    .contains(MissingServiceRates::MOVEMENT_ACCESS)
            })
        });
        assert!(
            any_missing_access,
            "{bad_label} must fail closed with MOVEMENT_ACCESS"
        );
    }
    let _ = (AxisId(0), ControlScopeId(0), StmtId(0), SymExpr::Const(0), ValId(0), ControlGuard::ContractEpilogue { stmt_id: StmtId(0) });
}

#[test]
fn packing_bound_proves_two_distinct_valid_r_and_fails_closed_on_unbound_or_invalid_r() {
    use seismic_lang::program::MonomorphError;
    use seismic_loop_ir::compute::IterationDomain;
    use seismic_operand::OperandFormat;

    const PACKING_BOUND_SOURCE: &str = r#"
exact fn packing_bound<dim N, dim K, dim R, W: Numeric>(
    weight: &[N, K] W,
    bound:  &mut [R] f32,
) where R > 0, K % R == 0 {
    let run_len = K / R;
    par for run in 0..R {
        let first = run * run_len;
        let low = quantized_code_min(weight, 0, first);
        let centre = if low >= 0 {
            (quantized_code_max(weight, 0, first) + 1) / 2
        } else {
            0
        };
        let largest: i32 = reduce(Max) for n in 0..N {
            reduce(Sum) for c in 0..run_len {
                let centred = quantized_code(weight, n, first + c) - centre;
                centred * centred
            }
        };
        bound[run] = f32(largest);
    }
}
"#;

    let n = 64u32;
    let k = 128u32;

    for w_name in ["q4g32s", "q8g32s"] {
        let fmt = OperandFormat::from_registry_name(w_name).expect("valid weight format");
        let bpb = u64::from(fmt.bytes_per_block());
        let epb = u64::from(fmt.elems_per_block());
        let weight_bytes = u64::from(n) * (u64::from(k).div_ceil(epb)) * bpb;

        for (dev_name, device) in all_target_devices() {
            let mut stats_by_r: Vec<(u32, [u64; 3], u64, u64)> = Vec::new();
            for r in [2u32, 4u32, 8u32] {
                let mut bindings = StagedBindings::default();
                bindings.known_dims.insert("N".into(), n);
                bindings.known_dims.insert("K".into(), k);
                bindings.known_dims.insert("R".into(), r);
                bindings
                    .reprs
                    .insert("W".into(), representation(w_name).unwrap());
                let program = lift_source(
                    PACKING_BOUND_SOURCE,
                    "packing_bound",
                    bindings,
                    PrecisionContract::Exact,
                );
                let graph = build_plan_graph_for_device_spec(
                    &program,
                    &device,
                    &program.precision,
                    Some(r),
                    None,
                )
                .unwrap_or_else(|e| {
                    panic!("packing_bound({w_name}, R={r}) on {dev_name}: build_plan_graph failed: {e:?}")
                });

                // Prove `run_len = K / R` was folded into `ValEquiv` for the inner reduce.
                let expected_run_len = u64::from(k / r);
                let inner_end_resolved = graph.ops.iter().any(|op| {
                    if let ScheduledOpKind::Reduce(red) = &op.kind {
                        if let IterationDomain::Range { end, .. } = &red.iter_domain {
                            return graph.val_equiv.eval_sym_u64(end) == Some(expected_run_len);
                        }
                    }
                    false
                });
                assert!(
                    inner_end_resolved,
                    "packing_bound({w_name}, R={r}) on {dev_name}: expected inner reduce end to fold to run_len={expected_run_len}"
                );

                let alts = propose_plan_graph_alternatives_for_device_spec(
                    &graph,
                    &program,
                    false,
                    &device,
                    false,
                    None,
                )
                .unwrap_or_else(|e| {
                    panic!("packing_bound({w_name}, R={r}) on {dev_name}: propose failed: {e:?}")
                });
                assert!(!alts.alternatives.is_empty());

                let mut total_global = 0u64;
                let mut total_repeated = 0u64;
                let mut total_residual = 0.0_f64;
                let mut saw_i32_to_f32 = false;
                let mut saw_unsupported_eval = false;
                let physics = DevicePhysics::test_fixture(&device, |_| Ok(1_000.0))
                    .expect("calibrated test DevicePhysics");
                let mut grid = [0u64; 3];
                for (alt_idx, alt) in alts.alternatives.iter().enumerate() {
                    let mut alt_global = 0u64;
                    let mut alt_repeated = 0u64;
                    let mut alt_residual = 0.0_f64;
                    for (u_idx, unit) in alt.launch_units.iter().enumerate() {
                        let spec = &unit.launch_payload.physical_spec;
                        assert!(
                            spec.instruction_demand.unresolved.is_empty(),
                            "packing_bound({w_name}, R={r}) on {dev_name}: alt[{alt_idx}] unit[{u_idx}] ({}) has unexpected unresolved rates: {:?}",
                            spec.id,
                            spec.instruction_demand.unresolved,
                        );
                        alt_global += spec.global_bytes;
                        alt_repeated += spec.repeated_read_bytes;
                        alt_residual += spec.compute.unpriced_residual_ops();
                        if spec
                            .instruction_demand
                            .arithmetic
                            .iter()
                            .any(|(op, _, _)| op == seismic_operand::CpuScalarOp::I32ToF32)
                        {
                            saw_i32_to_f32 = true;
                        }
                        if alt_idx == 0 && spec.compute.unpriced_residual_ops() > 0.0 {
                            let eval = evaluate_physical_candidates(&[spec.clone()], &physics)
                                .expect("evaluate_physical_candidates on integer reduce");
                            assert!(
                                eval.cost
                                    .service_load
                                    .missing
                                    .contains(MissingServiceRates::UNSUPPORTED),
                                "packing_bound({w_name}, R={r}) on {dev_name}: unit {} with unpriced_residual_ops={} must fail closed with UNSUPPORTED, got {:?}",
                                spec.id,
                                spec.compute.unpriced_residual_ops(),
                                eval.cost.service_load.missing,
                            );
                            saw_unsupported_eval = true;
                        }
                        if alt_idx == 0 && u_idx == 0 {
                            grid = spec.estimated_grid;
                        }
                    }
                    if alt_idx == 0 {
                        total_global = alt_global;
                        total_repeated = alt_repeated;
                        total_residual = alt_residual;
                    }
                }
                assert!(
                    saw_i32_to_f32,
                    "packing_bound({w_name}, R={r}) on {dev_name}: must bill I32ToF32 in arithmetic demand"
                );
                assert!(
                    total_residual > 0.0 && saw_unsupported_eval,
                    "packing_bound({w_name}, R={r}) on {dev_name}: integer ALU ops must publish non-zero unpriced_residual_ops (got {total_residual}) and fail closed under Optimize pricing"
                );
                assert_eq!(
                    grid,
                    [u64::from(r), 1, 1],
                    "packing_bound({w_name}, R={r}) on {dev_name}: grid must scale with R"
                );
                assert_eq!(
                    total_global,
                    weight_bytes + u64::from(r) * 4,
                    "packing_bound({w_name}, R={r}) on {dev_name}: global bytes must equal packed weight ({weight_bytes}) + bound[R] ({})",
                    u64::from(r) * 4,
                );
                if u64::from(k / r) >= epb {
                    assert_eq!(
                        total_repeated, 0,
                        "packing_bound({w_name}, R={r}) on {dev_name}: block-aligned runs have 0 repeated block reads"
                    );
                } else {
                    assert_eq!(
                        total_repeated, weight_bytes,
                        "packing_bound({w_name}, R={r}) on {dev_name}: sub-block runs (run_len={} < epb={epb}) must account for shared block reads",
                        k / r,
                    );
                }
                stats_by_r.push((r, grid, total_global, total_repeated));
            }
            // Two distinct valid R values (R=2 vs R=4) for the same K=128 scale grid and bound bytes.
            assert_eq!(stats_by_r[0].0, 2);
            assert_eq!(stats_by_r[1].0, 4);
            assert_eq!(stats_by_r[1].2 - stats_by_r[0].2, 8);
            assert_ne!(stats_by_r[0].1, stats_by_r[1].1);
        }
    }

    // Unbound R must fail closed with SYMBOLIC_DOMAIN.
    {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".into(), n);
        bindings.known_dims.insert("K".into(), k);
        bindings
            .reprs
            .insert("W".into(), representation("q4g32s").unwrap());
        let program = lift_source(
            PACKING_BOUND_SOURCE,
            "packing_bound",
            bindings,
            PrecisionContract::Exact,
        );
        let device = common::apple9_device_spec();
        let graph = build_plan_graph_for_device_spec(&program, &device, &program.precision, None, None)
            .expect("build_plan_graph with unbound R");
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &program,
            false,
            &device,
            false,
            None,
        )
        .expect("propose with unbound R");
        let any_symbolic = alts.alternatives.iter().any(|alt| {
            alt.launch_units.iter().any(|u| {
                u.launch_payload
                    .physical_spec
                    .instruction_demand
                    .unresolved
                    .contains(MissingServiceRates::SYMBOLIC_DOMAIN)
            })
        });
        assert!(
            any_symbolic,
            "packing_bound with unbound R must fail closed with SYMBOLIC_DOMAIN"
        );
    }

    // Invalid R (`R = 0` and `K % R != 0`) must fail closed at monomorphization AND in ValEquiv.
    let parsed = parse_module(PACKING_BOUND_SOURCE).expect("parse packing_bound");
    let checked = check_module(PACKING_BOUND_SOURCE, &parsed).expect("check packing_bound");
    for bad_r in [0u32, 3u32] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".into(), n);
        bindings.known_dims.insert("K".into(), k);
        bindings.known_dims.insert("R".into(), bad_r);
        bindings
            .reprs
            .insert("W".into(), representation("q4g32s").unwrap());
        let err = monomorphize_entry(&checked, "packing_bound", bindings, PrecisionContract::Exact)
            .expect_err(&format!("packing_bound must reject invalid R={bad_r}"));
        assert!(
            matches!(err, MonomorphError::UnsatisfiedWherePredicate { .. }),
            "expected UnsatisfiedWherePredicate for R={bad_r}, got {err:?}"
        );

        // Even if a Computation lifted with unbound R has `dim_facts` mutated directly
        // to R=0 or R=3, `ValEquiv::record_stmt_const_fact` must refuse to divide by zero
        // or silently truncate `K / R`, so scheduling still fails closed!
        let mut unbound_bindings = StagedBindings::default();
        unbound_bindings.known_dims.insert("N".into(), n);
        unbound_bindings.known_dims.insert("K".into(), k);
        unbound_bindings
            .reprs
            .insert("W".into(), representation("q4g32s").unwrap());
        let mut mutated = lift_source(
            PACKING_BOUND_SOURCE,
            "packing_bound",
            unbound_bindings,
            PrecisionContract::Exact,
        );
        let r_val = mutated
            .views
            .iter()
            .find_map(|decl| match decl {
                seismic_loop_ir::compute::ViewDecl::Physical { view, .. }
                    if view.extents.len() == 1 =>
                {
                    match view.extents[0] {
                        SymExpr::Param(vid) => Some(vid),
                        _ => None,
                    }
                }
                _ => None,
            })
            .expect("find R ValId on bound: &mut [R] f32");
        mutated.dim_facts.known_consts.insert(r_val, bad_r);
        let device = common::apple9_device_spec();
        let graph =
            build_plan_graph_for_device_spec(&mutated, &device, &mutated.precision, None, None)
                .expect("build_plan_graph with mutated bad R");
        // Verify `ValEquiv::record_stmt_const_fact` refused to fold `let run_len = K / R`
        // for invalid `R` (never divides by zero or silently truncates an unverified remainder).
        let run_len_dst = mutated
            .body
            .stmts
            .iter()
            .find_map(|(_, st)| match st {
                Statement::DivRem {
                    dst, is_rem: false, ..
                } => Some(*dst),
                _ => None,
            })
            .expect("find run_len = K / R DivRem in packing_bound body");
        assert_eq!(
            graph.val_equiv.known_const_of(run_len_dst),
            None,
            "ValEquiv must never fold K / R for invalid R={bad_r}"
        );
        let propose_res = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &mutated,
            false,
            &device,
            false,
            None,
        );
        if bad_r == 0 {
            let failed_closed = match propose_res {
                Err(_) => true,
                Ok(alts) => alts.alternatives.iter().any(|alt| {
                    alt.launch_units.iter().any(|u| {
                        let m = u.launch_payload.physical_spec.instruction_demand.unresolved;
                        !m.is_empty() && !m.only_work_envelope()
                    })
                }),
            };
            assert!(
                failed_closed,
                "packing_bound with mutated invalid R=0 must fail closed"
            );
        } else {
            let alts = propose_res.expect("propose with mutated R=3");
            let unresolved: Vec<_> = alts
                .alternatives
                .iter()
                .flat_map(|alt| {
                    alt.launch_units
                        .iter()
                        .map(|u| u.launch_payload.physical_spec.instruction_demand.unresolved)
                })
                .collect();
            let failed_closed = unresolved
                .iter()
                .any(|u| !u.is_empty() && !u.only_work_envelope());
            assert!(
                failed_closed,
                "packing_bound with mutated invalid R={bad_r} must fail closed; got unresolved={unresolved:?}"
            );
        }
    }
}

#[test]
fn sample_rows_with_prune_and_draws_proves_guarded_work_without_symbolic_domain() {
    const FULL_SAMPLE_ROWS_SOURCE: &str = r#"
enum SampleStatus { Ok, NoCompeting, NonFinite }

exact fn sample_rows<dim SX, dim V>(
    logits: &[SX, V] f32,
    mask:   Option<&[SX, (V + 31) / 32] u32>,
    draws:  &[SX, 6] u32,
    tokens: &mut [SX] Option<Index<V>>,
    status: &mut [SX] SampleStatus,
) {
    par for row in 0..SX {
        let use_gumbel = draws[row, 0] == 1u32;
        let seed = (draws[row, 1], draws[row, 2]);
        let step = (draws[row, 3], draws[row, 4], draws[row, 5]);
        let (bad, best) = reduce(
            (bad: Or, best: ArgMaxTieLowest),
            prune_when(GumbelPhiloxUpperBound(16.75f32))
        ) for token in 0..V {
            let value = logits[row, token];
            let is_bad = value != value || value == inf;
            let admitted = !is_bad && value > -inf && (
                if let Some(m) = mask {
                    ((m[row, token / 32] >> (token % 32)) & 1u32) != 0u32
                } else {
                    true
                }
            );
            let best_elem = if admitted {
                let cand = if use_gumbel {
                    gumbel_candidate(value, seed, step, token)
                } else {
                    exact_candidate(value)
                };
                Some((cand.bounded_score, token))
            } else {
                None
            };
            (is_bad, best_elem)
        };

        if bad {
            tokens[row] = None;
            status[row] = SampleStatus::NonFinite;
        } else if let Some((_, winner)) = best {
            tokens[row] = Some(winner);
            status[row] = SampleStatus::Ok;
        } else {
            tokens[row] = None;
            status[row] = SampleStatus::NoCompeting;
        }
    }
}
"#;

    for has_mask in [false, true] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("SX".into(), 4);
        bindings.known_dims.insert("V".into(), 256);
        bindings.optional_ports.insert("mask".into(), has_mask);
        let program = lift_source(
            FULL_SAMPLE_ROWS_SOURCE,
            "sample_rows",
            bindings,
            PrecisionContract::Exact,
        );
        for (dev_name, device) in all_target_devices() {
            let graph = build_plan_graph_for_device_spec(
                &program,
                &device,
                &program.precision,
                Some(4),
                None,
            )
            .unwrap_or_else(|e| {
                panic!("sample_rows(mask={has_mask}) on {dev_name}: build_plan_graph failed: {e:?}")
            });
            let alts = propose_plan_graph_alternatives_for_device_spec(
                &graph,
                &program,
                false,
                &device,
                false,
                None,
            )
            .unwrap_or_else(|e| {
                panic!("sample_rows(mask={has_mask}) on {dev_name}: propose failed: {e:?}")
            });
            assert!(!alts.alternatives.is_empty());
            let mut saw_guarded = false;
            for (alt_idx, alt) in alts.alternatives.iter().enumerate() {
                for (u_idx, unit) in alt.launch_units.iter().enumerate() {
                    let missing = unit
                        .launch_payload
                        .physical_spec
                        .instruction_demand
                        .unresolved;
                    let bad = forbidden_proofs(missing);
                    assert!(
                        bad.is_empty(),
                        "sample_rows(mask={has_mask}) on {dev_name}: alt[{alt_idx}] unit[{u_idx}] ({}) has forbidden missing proofs: {:?} (all: {:?})",
                        unit.launch_payload.physical_spec.id,
                        bad,
                        missing,
                    );
                    if missing.contains(MissingServiceRates::GUARDED_WORK) {
                        assert!(
                            missing.only_work_envelope(),
                            "sample_rows(mask={has_mask}) on {dev_name}: guarded unit must only carry envelope-pricable rates, got {:?}",
                            missing,
                        );
                        saw_guarded = true;
                    }
                }
            }
            assert!(
                saw_guarded,
                "sample_rows(mask={has_mask}) on {dev_name}: expected GUARDED_WORK on pruned/branched reduction"
            );
        }
    }

    // Unbound V must still fail closed with SYMBOLIC_DOMAIN.
    let mut unbound = StagedBindings::default();
    unbound.known_dims.insert("SX".into(), 4);
    unbound.optional_ports.insert("mask".into(), false);
    let program = lift_source(
        FULL_SAMPLE_ROWS_SOURCE,
        "sample_rows",
        unbound,
        PrecisionContract::Exact,
    );
    let device = common::apple9_device_spec();
    let graph = build_plan_graph_for_device_spec(&program, &device, &program.precision, Some(4), None)
        .expect("build_plan_graph with unbound V");
    let alts = propose_plan_graph_alternatives_for_device_spec(
        &graph,
        &program,
        false,
        &device,
        false,
        None,
    )
    .expect("propose with unbound V");
    let any_symbolic = alts.alternatives.iter().any(|alt| {
        alt.launch_units.iter().any(|u| {
            u.launch_payload
                .physical_spec
                .instruction_demand
                .unresolved
                .contains(MissingServiceRates::SYMBOLIC_DOMAIN)
        })
    });
    assert!(
        any_symbolic,
        "sample_rows with unbound V must fail closed with SYMBOLIC_DOMAIN"
    );
}

#[test]
fn fold_pricing_distinguishes_arithmetic_and_cta_vs_serial() {
    use seismic_operand::CpuScalarOp;

    const PLAIN_REDUCE: &str = r#"
fn reduce_plain<dim M, dim K>(x: &[M, K] f32, out: &mut [M] f32) {
    par for r in 0..M {
        let s: f32 = reduce(Sum) for c in 0..K { x[r, c] };
        out[r] = s;
    }
}
"#;
    const HEAVY_REDUCE: &str = r#"
fn reduce_heavy<dim M, dim K>(x: &[M, K] f32, out: &mut [M] f32) {
    par for r in 0..M {
        let s: f32 = reduce(Sum) for c in 0..K {
            let v = x[r, c];
            let e = exp(v);
            e * v + rsqrt(e)
        };
        out[r] = s;
    }
}
"#;
    const SERIAL_EXACT_REDUCE: &str = r#"
exact fn reduce_exact<dim M, dim K>(x: &[M, K] f32, out: &mut [M] f32) {
    par for r in 0..M {
        let s: f32 = reduce(Sum) for c in 0..K { x[r, c] };
        out[r] = s;
    }
}
"#;
    const I32_TO_F32_REDUCE: &str = r#"
fn reduce_cast_i32<dim M, dim K>(x: &[M, K] i32, out: &mut [M] f32) {
    par for r in 0..M {
        let s: f32 = reduce(Sum) for c in 0..K { f32(x[r, c]) };
        out[r] = s;
    }
}
"#;

    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("M".into(), 16);
    bindings.known_dims.insert("K".into(), 1024);

    let plain_prog = lift_source(
        PLAIN_REDUCE,
        "reduce_plain",
        bindings.clone(),
        PrecisionContract::default_fidelity_margin(),
    );
    let heavy_prog = lift_source(
        HEAVY_REDUCE,
        "reduce_heavy",
        bindings.clone(),
        PrecisionContract::default_fidelity_margin(),
    );
    let exact_prog = lift_source(
        SERIAL_EXACT_REDUCE,
        "reduce_exact",
        bindings.clone(),
        PrecisionContract::Exact,
    );
    let cast_prog = lift_source(
        I32_TO_F32_REDUCE,
        "reduce_cast_i32",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    );

    let first_reduce_unit = |program: &Computation, device: &DeviceSpec| {
        let graph =
            build_plan_graph_for_device_spec(program, device, &program.precision, Some(16), None)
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
            .find(|u| u.launch_payload.physical_spec.id.starts_with("reduce_"))
            .expect("expected reduce launch unit")
            .clone()
    };

    // 1. Same bytes, different arithmetic (FP32 + calibrated Exp2F32/RsqrtF32 + I32ToF32).
    let gpu = common::apple9_device_spec();
    let gpu_physics = DevicePhysics::test_fixture(&gpu, |_| Ok(1_000.0))
        .expect("calibrated GPU test physics");

    let plain_u = first_reduce_unit(&plain_prog, &gpu);
    let heavy_u = first_reduce_unit(&heavy_prog, &gpu);
    let plain_spec = &plain_u.launch_payload.physical_spec;
    let heavy_spec = &heavy_u.launch_payload.physical_spec;

    assert_eq!(plain_spec.global_bytes, heavy_spec.global_bytes);
    assert!(
        heavy_spec.compute.vector_fp32_ops() > plain_spec.compute.vector_fp32_ops(),
        "heavy reduction must bill strictly more FP32 ops: heavy={} vs plain={}",
        heavy_spec.compute.vector_fp32_ops(),
        plain_spec.compute.vector_fp32_ops(),
    );
    assert_eq!(plain_spec.compute.unpriced_residual_ops(), 0.0);
    assert_eq!(heavy_spec.compute.unpriced_residual_ops(), 0.0);

    let heavy_ops: Vec<CpuScalarOp> = heavy_spec
        .instruction_demand
        .arithmetic
        .iter()
        .map(|(op, _, _)| op)
        .collect();
    assert!(
        heavy_ops.contains(&CpuScalarOp::Exp2F32) && heavy_ops.contains(&CpuScalarOp::RsqrtF32),
        "heavy reduction must bill Exp2F32 and RsqrtF32 in arithmetic demand, got {heavy_ops:?}"
    );
    assert!(
        !plain_spec
            .instruction_demand
            .arithmetic
            .requires_scalar_scope(),
        "plain F32 sum reduction should not bill scalar special ops"
    );

    let plain_eval = evaluate_physical_candidates(&[plain_spec.clone()], &gpu_physics)
        .expect("evaluate plain reduce");
    let heavy_eval = evaluate_physical_candidates(&[heavy_spec.clone()], &gpu_physics)
        .expect("evaluate heavy reduce");
    assert!(
        plain_eval.cost.service_load.missing.is_empty(),
        "plain reduce must be fully priced: {:?}",
        plain_eval.cost.service_load.missing
    );
    assert!(
        heavy_eval.cost.service_load.missing.is_empty(),
        "heavy reduce with calibrated Exp2F32/RsqrtF32 must be fully priced: {:?}",
        heavy_eval.cost.service_load.missing
    );
    assert!(
        heavy_eval.cost.compute_us > plain_eval.cost.compute_us,
        "calibrated compute cost must strictly distinguish heavier arithmetic at identical bytes: heavy={}us vs plain={}us",
        heavy_eval.cost.compute_us,
        plain_eval.cost.compute_us,
    );
    assert!(
        heavy_eval.cost.total_service_us > plain_eval.cost.total_service_us,
        "calibrated total service cost must strictly distinguish heavier arithmetic at identical bytes: heavy={}us vs plain={}us",
        heavy_eval.cost.total_service_us,
        plain_eval.cost.total_service_us,
    );

    // Calibrated I32 -> F32 cast inside a fold body bills I32ToF32 with 0 residual ops.
    let cast_u = first_reduce_unit(&cast_prog, &gpu);
    let cast_spec = &cast_u.launch_payload.physical_spec;
    assert_eq!(cast_spec.global_bytes, plain_spec.global_bytes);
    assert_eq!(cast_spec.compute.unpriced_residual_ops(), 0.0);
    assert!(
        cast_spec
            .instruction_demand
            .arithmetic
            .iter()
            .any(|(op, _, _)| op == CpuScalarOp::I32ToF32),
        "f32(i32) fold must bill CpuScalarOp::I32ToF32 in arithmetic demand"
    );

    // 2. Serial (`reduce_serial_exact`) vs CTA (`reduce_partitioned_tree`) on GPU.
    let exact_u = first_reduce_unit(&exact_prog, &gpu);
    let exact_spec = &exact_u.launch_payload.physical_spec;
    assert_eq!(exact_u.diagnostic_label, "reduce_serial_exact");
    assert_eq!(plain_u.diagnostic_label, "reduce_partitioned_tree");
    assert_eq!(
        exact_spec.instruction_demand.cta_folds, 0,
        "reduce_serial_exact must have cta_folds == 0"
    );
    assert_eq!(
        plain_spec.instruction_demand.cta_folds, 16,
        "reduce_partitioned_tree must have cta_folds == M (16)"
    );
    assert_eq!(exact_spec.global_bytes, plain_spec.global_bytes);
    assert_eq!(
        exact_spec.compute.vector_fp32_ops(),
        plain_spec.compute.vector_fp32_ops()
    );
    assert_eq!(
        exact_spec.instruction_demand.arithmetic,
        plain_spec.instruction_demand.arithmetic
    );
}

#[test]
fn guarded_access_relation_proves_h3_m1_and_h6a_movement_patterns_on_all_backends() {
    // H3: singleton M=1, KV=1, and M=32 prefill with bounded modulo slices `w + (c % I)` and `c % U`.
    let h3_source = r#"
fn h3_attention_gate<dim M, dim KV, dim G, dim W, dim I, dim U, A: Float>(
    q:   &[M, KV, G, W + I] A,
    gt:  &[M, KV, G, U] A,
    out: &mut [M, KV, G, W] A,
) where W >= 1, I >= 1, U >= 1 {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let local: [W] f32 = par for c in 0..W {
            f32(q[row, kv, g, c])
        };
        par for c in 0..W {
            let gv = f32(q[row, kv, g, W + (c % I)]) + f32(gt[row, kv, g, c % U]);
            out[row, kv, g, c] = A(local[c] / (1.0 + exp(-gv)));
        }
    }
}
"#;
    for (label, m, kv, is_prefill) in [
        ("h3_m1_kv4", 1u32, 4u32, false),
        ("h3_m1_kv1", 1u32, 1u32, false),
        ("h3_m32_kv4", 32u32, 4u32, true),
    ] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("M".into(), m);
        bindings.known_dims.insert("KV".into(), kv);
        bindings.known_dims.insert("G".into(), 4);
        bindings.known_dims.insert("W".into(), 64);
        bindings.known_dims.insert("I".into(), 16);
        bindings.known_dims.insert("U".into(), 8);
        bindings.reprs.insert("A".into(), representation("f16").unwrap());
        let program = lift_source(
            h3_source,
            "h3_attention_gate",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        );
        for (name, device) in all_target_devices() {
            assert_all_movement_ops_proved(
                &format!("{label} on {name}"),
                &program,
                &device,
                Some(m),
                is_prefill,
            );
        }
    }

    // M1: multi-plane quantized KV affine trailing slices `coeffs[row, kv, grp * 2 + slot]`
    // and `codes[row, kv, grp * W + w]` for both decode (M=1) and prefill (M=32).
    let m1_source = r#"
fn m1_multi_plane_pack<dim M, dim KV, dim G, dim W>(
    src:    &[M, KV, G * W] f32,
    coeffs: &mut [M, KV, G * 2] f32,
    codes:  &mut [M, KV, G * W] f32,
) where G >= 1, W >= 1 {
    par for (row, kv) in (0..M, 0..KV) {
        for grp in 0..G {
            for slot in 0..2 {
                coeffs[row, kv, grp * 2 + slot] = 1.0;
            }
            for w in 0..W {
                codes[row, kv, grp * W + w] = src[row, kv, grp * W + w];
            }
        }
    }
}
"#;
    for (m, is_prefill) in [(1u32, false), (32u32, true)] {
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("M".into(), m);
        bindings.known_dims.insert("KV".into(), 4);
        bindings.known_dims.insert("G".into(), 4);
        bindings.known_dims.insert("W".into(), 32);
        let program = lift_source(
            m1_source,
            "m1_multi_plane_pack",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        );
        for (name, device) in all_target_devices() {
            assert_all_movement_ops_proved(
                &format!("m1_multi_plane_pack(M={m}) on {name}"),
                &program,
                &device,
                Some(m),
                is_prefill,
            );
        }
    }

    // H6a: `gated[row, k / W, k % W]`, `result[row, s * H + col]`, `streams`, `state_space_gate`.
    let h6a_source = r#"
fn h6a_flatten_div_rem<dim M, dim Q, dim W, A: Float>(
    gated: &[M, Q, W] A,
    flat:  &mut [M, Q * W] A,
) where Q >= 1, W >= 1 {
    par for (row, k) in (0..M, 0..(Q * W)) {
        flat[row, k] = gated[row, k / W, k % W];
    }
}

exact fn h6a_repeat_rows<dim M, dim H, dim S>(
    rows:   &[M, H] f32,
    scales: &[S] f32,
    result: &mut [M, S * H] f32,
) where S >= 1, H >= 1 {
    par for (row, s, col) in (0..M, 0..S, 0..H) {
        result[row, s * H + col] = rows[row, col] * scales[s];
    }
}

fn h6a_state_space_gate<dim M, dim G, dim U, dim P, dim J, A: Float>(
    mixed:      &[M, G * U, P] A,
    projection: &[M, J] A,
    state_norm: &[G, U, P] f32,
    eps:        f32,
    out:        &mut [M, G * U, P] A,
) where J >= G * U * P, U >= 1, P >= 1 {
    par for (row, group) in (0..M, 0..G) {
        let gated: [U, P] f32 = par for (local, ch) in (0..U, 0..P) {
            let head = group * U + local;
            let z = f32(projection[row, head * P + ch]);
            f32(mixed[row, head, ch]) * (z / (1.0 + exp(-z)))
        };
        let sq: f32 = reduce(Sum) for idx in 0..(U * P) {
            let v = gated[idx / P, idx % P];
            v * v
        };
        let inv = rsqrt(sq / f32(U * P) + eps);
        par for (local, ch) in (0..U, 0..P) {
            let head = group * U + local;
            out[row, head, ch] = A(gated[local, ch] * inv * state_norm[group, local, ch]);
        }
    }
}
"#;
    {
        let mut b = StagedBindings::default();
        b.known_dims.insert("M".into(), 4);
        b.known_dims.insert("Q".into(), 8);
        b.known_dims.insert("W".into(), 64);
        b.reprs.insert("A".into(), representation("f16").unwrap());
        let prog = lift_source(
            h6a_source,
            "h6a_flatten_div_rem",
            b,
            PrecisionContract::default_fidelity_margin(),
        );
        for (name, device) in all_target_devices() {
            assert_all_movement_ops_proved(
                &format!("h6a_flatten_div_rem on {name}"),
                &prog,
                &device,
                Some(4),
                true,
            );
        }
    }
    {
        let mut b = StagedBindings::default();
        b.known_dims.insert("M".into(), 4);
        b.known_dims.insert("H".into(), 128);
        b.known_dims.insert("S".into(), 4);
        let prog = lift_source(h6a_source, "h6a_repeat_rows", b, PrecisionContract::Exact);
        for (name, device) in all_target_devices() {
            assert_all_movement_ops_proved(
                &format!("h6a_repeat_rows on {name}"),
                &prog,
                &device,
                Some(4),
                true,
            );
        }
    }
    {
        let mut b = StagedBindings::default();
        b.known_dims.insert("M".into(), 4);
        b.known_dims.insert("G".into(), 2);
        b.known_dims.insert("U".into(), 4);
        b.known_dims.insert("P".into(), 32);
        b.known_dims.insert("J".into(), 512); // J > G * U * P (= 256)
        b.reprs.insert("A".into(), representation("f16").unwrap());
        let prog = lift_source(
            h6a_source,
            "h6a_state_space_gate",
            b,
            PrecisionContract::default_fidelity_margin(),
        );
        for (name, device) in all_target_devices() {
            assert_all_movement_ops_proved(
                &format!("h6a_state_space_gate on {name}"),
                &prog,
                &device,
                Some(4),
                true,
            );
        }
    }
}

#[test]
fn dense_attention_kv_prefill_scatter_proves_all_movement_ops() {
    use seismic_lang::program::ConstValue;
    let source = include_str!("../../../../engine/kernels/computations/attention.seismic");
    let bf16 = representation("bf16").unwrap();
    for (label, m, kv, t) in [
        ("prefill_kv1", 32u32, 1u32, 4u32),
        ("prefill_kv4", 32u32, 4u32, 64u32),
        ("decode_kv1", 1u32, 1u32, 4u32),
        ("decode_t1024", 1u32, 1u32, 1024u32),
    ] {
        let mut b = StagedBindings::default();
        b.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(true));
        b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
        b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
        b.consts.insert(
            "ROTARY_LAYOUT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryLayout".into(),
                ordinal: 0,
            },
        );
        b.consts.insert(
            "ROTARY_PLACEMENT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryPlacement".into(),
                ordinal: 0,
            },
        );
        b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
        b.reprs.insert("A".into(), bf16);
        b.reprs.insert("K".into(), bf16);
        b.reprs.insert("V".into(), bf16);
        b.optional_ports.insert("fresh_k".into(), true);
        b.optional_ports.insert("fresh_v".into(), true);
        b.optional_ports.insert("gate".into(), false);
        b.optional_ports.insert("history_v".into(), true);
        b.optional_ports.insert("key_norm".into(), true);
        b.optional_ports.insert("query_norm".into(), true);
        b.optional_ports.insert("selected".into(), false);
        b.optional_ports.insert("selected_rows".into(), false);
        b.optional_ports.insert("selection".into(), false);
        b.optional_ports.insert("sinks".into(), false);
        b.optional_ports.insert("value_norm".into(), false);
        b.known_dims.insert("G".into(), 1);
        b.known_dims.insert("I".into(), 32);
        b.known_dims.insert("KV".into(), kv);
        b.known_dims.insert("M".into(), m);
        b.known_dims.insert("P".into(), 8);
        b.known_dims.insert("R".into(), 1);
        b.known_dims.insert("S".into(), 16);
        b.known_dims.insert("T".into(), t);
        let prog = lift_source(
            source,
            "attention_kv",
            b,
            PrecisionContract::default_fidelity_margin(),
        );
        for (name, device) in all_target_devices() {
            if !name.contains("cuda") && !name.contains("metal") {
                continue;
            }
            use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
            use seismic_schedule::planning::region_compose::{
                compose_region_for_device_spec, EntryPortBinding, RegionDispatchRegime,
                RegionEntryInput, RegionPortTarget,
            };
            let port_bindings: Vec<EntryPortBinding> = prog
                .params
                .iter()
                .enumerate()
                .filter_map(|(i, p)| match p {
                    seismic_loop_ir::RegionParam::Tensor(tid) => {
                        let is_mut = prog.views.iter().any(|v| {
                            let seismic_loop_ir::compute::ViewDecl::Physical { id, view, .. } = v;
                            *id == *tid && view.access.is_mutable()
                        });
                        let name = format!("p{i}");
                        Some(EntryPortBinding {
                            local_tensor: *tid,
                            port_name: name.clone(),
                            target: RegionPortTarget::External { name, is_mut },
                        })
                    }
                    _ => None,
                })
                .collect();
            let composed = compose_region_for_device_spec(
                &[RegionEntryInput {
                    entry_name: "attention_kv".into(),
                    bindings_signature: String::new(),
                    program: prog.clone(),
                    port_bindings,
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                if m == 1 {
                    RegionDispatchRegime::Decode { batch_m: 1 }
                } else {
                    RegionDispatchRegime::Prefill { batch_m: m }
                },
                &device,
            )
            .unwrap();
            let history = seismic_measure::pricing::ObservedHistory {
                primary: if m == 1 {
                    seismic_measure::pricing::HistoryTraversal::Uniform(t)
                } else {
                    seismic_measure::pricing::HistoryTraversal::Segmented {
                        cached: vec![std::sync::Arc::from([t]); m as usize].into(),
                        fresh: vec![0u32; m as usize].into(),
                        nested: true,
                    }
                },
                picked: None,
            };
            let history_map = std::collections::BTreeMap::from([(0usize, history)]);
            let _ = history_map;
            let graph = build_plan_graph_from_composed_for_device_spec(
                &composed,
                &device,
                Some(m),
                None,
                None,
                None,
            )
            .unwrap();
            let alts = propose_plan_graph_alternatives_for_device_spec(
                &graph,
                &composed.program,
                m > 1,
                &device,
                false,
                None,
            )
            .unwrap();
            for (ai, alt) in alts.alternatives.iter().enumerate() {
                for (ui, unit) in alt.launch_units.iter().enumerate() {
                    let unres = unit.launch_payload.physical_spec.instruction_demand.unresolved;
                    assert!(
                        !unres.contains(MissingServiceRates::MOVEMENT_ACCESS),
                        "composed attention_kv_dense({label}) on {name}: alt[{ai}] unit[{ui}] ({}) has MOVEMENT_ACCESS: {unres:?} | owned_origins={:?}",
                        unit.launch_payload.physical_spec.id,
                        unit.owned_origins,
                    );
                }
            }
        }
    }
}

#[test]
fn attention_project_decode_metal_alternatives_and_compression_diag() {
    use seismic_lang::program::ConstValue;
    let source = include_str!("../../../../engine/kernels/computations/attention.seismic");
    let bf16 = representation("bf16").unwrap();
    let f32_r = representation("f32").unwrap();
    let mut b = StagedBindings::default();
    b.consts.insert(
        "MODE".into(),
        ConstValue::EnumVariant {
            enum_name: "ProjectMode".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), bf16);
    b.reprs.insert("NW".into(), bf16);
    b.reprs.insert("Y".into(), bf16);
    b.reprs.insert("IY".into(), f32_r);
    b.reprs.insert("QW".into(), bf16);
    b.reprs.insert("GW".into(), bf16);
    b.reprs.insert("KW".into(), bf16);
    b.reprs.insert("VW".into(), bf16);
    b.reprs.insert("IQW".into(), bf16);
    b.reprs.insert("IKW".into(), bf16);
    b.optional_ports.insert("input_norm".into(), true);
    b.optional_ports.insert("query_weight".into(), false);
    b.optional_ports.insert("gate_weight".into(), false);
    b.optional_ports.insert("key_weight".into(), true);
    b.optional_ports.insert("value_weight".into(), false);
    b.optional_ports.insert("indexer_query_weight".into(), false);
    b.optional_ports.insert("indexer_key_weight".into(), false);
    b.optional_ports.insert("query_scale".into(), false);
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("key_scale".into(), false);
    b.optional_ports.insert("value_scale".into(), false);
    b.optional_ports.insert("query_bound".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b.optional_ports.insert("key_bound".into(), false);
    b.optional_ports.insert("value_bound".into(), false);
    b.optional_ports.insert("query_out".into(), false);
    b.optional_ports.insert("gate_out".into(), false);
    b.optional_ports.insert("key_out".into(), true);
    b.optional_ports.insert("value_out".into(), false);
    b.optional_ports.insert("indexer_query_out".into(), false);
    b.optional_ports.insert("indexer_key_out".into(), false);
    b.known_dims.insert("M".into(), 1);
    b.known_dims.insert("D".into(), 128);
    b.known_dims.insert("Q".into(), 0);
    b.known_dims.insert("GR".into(), 0);
    b.known_dims.insert("K".into(), 64);
    b.known_dims.insert("V".into(), 0);
    b.known_dims.insert("IQ".into(), 0);
    b.known_dims.insert("IK".into(), 0);
    b.known_dims.insert("QUERY_RUNS".into(), 0);
    b.known_dims.insert("GATE_RUNS".into(), 0);
    b.known_dims.insert("KEY_RUNS".into(), 0);
    b.known_dims.insert("VALUE_RUNS".into(), 0);
    let prog = lift_source(
        source,
        "attention_project",
        b,
        PrecisionContract::default_fidelity_margin(),
    );
    for (name, device) in all_target_devices() {
        if !name.contains("metal") && !name.contains("cuda") {
            continue;
        }
        let graph = build_plan_graph_for_device_spec(
            &prog,
            &device,
            &prog.precision,
            Some(1),
            None,
        )
        .unwrap();
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &graph,
            &prog,
            false,
            &device,
            false,
            None,
        )
        .unwrap();
        let physics = DevicePhysics::test_fixture(&device, |_| Ok(1_000.0)).unwrap();
        assert!(!alts.alternatives.is_empty(), "{name}: expected attention_project alternatives");
        for a in alts.alternatives.iter().take(16) {
            for u in &a.launch_units {
                let s = &u.launch_payload.physical_spec;
                assert!(
                    !s.instruction_demand
                        .unresolved
                        .contains(MissingServiceRates::MOVEMENT_ACCESS),
                    "{name}: {} must not have MOVEMENT_ACCESS",
                    s.id
                );
                let _ = evaluate_physical_candidates(&[s.clone()], &physics)
                    .unwrap_or_else(|e| panic!("{name}: {} failed pricing: {e}", s.id));
            }
        }
    }
}

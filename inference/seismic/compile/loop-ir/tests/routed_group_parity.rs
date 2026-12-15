//! Exhaustive structural and execution parity tests for Seismic
//! `routed_group`, `routed_experts`, and `routed_experts_up` in
//! `inference/engine/kernels/computations/routed.seismic`.

use std::path::PathBuf;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::representation;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, MonomorphizedKernelEntry,
    StagedBindings,
};

use seismic_loop_ir::interp::{InterpArg, InterpTensor};
use seismic_loop_ir::compute::interp::{eval_computation, InterpOutcome};
use seismic_loop_ir::compute::lift::LiftedKernelEntry;
use seismic_loop_ir::compute::lift_ast::lift_monomorphized_entry;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::compute::{ComputationBlock, ContractSpec, Statement};
use seismic_loop_ir::SymExpr;

fn param_tensor<'a>(
    mono: &MonomorphizedKernelEntry,
    lifted: &LiftedKernelEntry,
    out: &'a InterpOutcome,
    name: &str,
) -> &'a InterpTensor {
    let pid = mono
        .entry
        .schema
        .parameters
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("parameter `{name}` not found in schema"))
        .id;
    let tid = lifted
        .param_tensors
        .get(&pid)
        .unwrap_or_else(|| panic!("tensor id for parameter `{name}` not found"));
    out.tensors
        .get(tid)
        .unwrap_or_else(|| panic!("output tensor for parameter `{name}` ({tid:?}) not found"))
}

fn routed_source() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../engine/kernels/computations/routed.seismic");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn i32_tensor(shape: Vec<usize>, vals: Vec<i32>) -> InterpTensor {
    InterpTensor::from_i32(shape, &vals)
}

fn u32_tensor(shape: Vec<usize>, vals: Vec<u32>) -> InterpTensor {
    InterpTensor::from_u32(shape, &vals)
}

fn f32_tensor(shape: Vec<usize>, vals: Vec<f32>) -> InterpTensor {
    InterpTensor::from_f32(shape, &vals)
}

fn as_i32_vec(t: &InterpTensor) -> Vec<i32> {
    t.data
        .iter()
        .map(|s| match *s {
            ReferenceScalar::I32(v) => v,
            ReferenceScalar::U32(v) => v as i32,
            other => panic!("expected I32/U32, got {other:?}"),
        })
        .collect()
}

fn as_u32_vec(t: &InterpTensor) -> Vec<u32> {
    t.data
        .iter()
        .map(|s| match *s {
            ReferenceScalar::U32(v) => v,
            ReferenceScalar::I32(v) => v as u32,
            other => panic!("expected U32/I32, got {other:?}"),
        })
        .collect()
}

fn as_f32_vec(t: &InterpTensor) -> Vec<f32> {
    t.data
        .iter()
        .map(|s| match *s {
            ReferenceScalar::F32(bits) => f32::from_bits(bits),
            other => panic!("expected F32, got {other:?}"),
        })
        .collect()
}

fn collect_contracts<'a>(block: &'a ComputationBlock, out: &mut Vec<&'a ContractSpec>) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::Contract(spec) => out.push(spec),
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                collect_contracts(body, out);
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                collect_contracts(then_block, out);
                collect_contracts(else_block, out);
            }
            _ => {}
        }
    }
}

/// Independent reference oracle for `routed_group` implementing the exact stable
/// expert-major, then `(row, choice)` ABI contract.
fn reference_routed_group(
    m: usize,
    e_count: usize,
    k: usize,
    b_cap: usize,
    t: usize,
    first: usize,
    active_rows: usize,
    routes: &[i32],
) -> (Vec<u32>, Vec<i32>, Vec<i32>, Vec<u32>, u32) {
    let mut counts = vec![0u32; e_count];
    let mut order = vec![-1i32; b_cap * t];
    let mut inverse = vec![-1i32; m * k];
    let mut blocks = vec![0u32; b_cap];

    let mut cur_block = 0usize;
    for e in 0..e_count {
        let mut lane = 0usize;
        let mut count = 0u32;
        for row in 0..m {
            if row >= first && row < first + active_rows {
                for choice in 0..k {
                    if routes[row * k + choice] == e as i32 {
                        if lane == 0 {
                            blocks[cur_block] = e as u32;
                        }
                        order[cur_block * t + lane] = row as i32;
                        inverse[row * k + choice] = (cur_block * t + lane) as i32;
                        lane += 1;
                        count += 1;
                        if lane == t {
                            lane = 0;
                            cur_block += 1;
                        }
                    }
                }
            }
        }
        counts[e] = count;
        if lane > 0 {
            cur_block += 1;
        }
    }
    (counts, order, inverse, blocks, cur_block as u32)
}

#[test]
fn routed_group_exact_stable_abi_parity() {
    let src = routed_source();
    let ast = parse_module(&src).expect("parse routed.seismic");
    let checked = check_module(&src, &ast).expect("check routed.seismic");
    let mono = monomorphize_entry(
        &checked,
        "routed_group",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize routed_group");
    let lifted = lift_monomorphized_entry(&mono).expect("lift routed_group");
    verify_computation(&lifted.program).expect("verify routed_group");

    // Scenario covering every edge case simultaneously:
    // - T = 4, E = 6, M = 8, K = 2, B = 8
    // - first = 1, active_rows = 6 -> rows 0 and 7 are INACTIVE (must be ignored & get inverse = None)
    // - Expert 0: empty (count == 0)
    // - Expert 1: 5 = T + 1 hits -> spills across 2 blocks (4 live + 1 live & 3 None padded lanes),
    //             including duplicate choice on the same row (row 2 hits expert 1 on choice 0 AND choice 1)
    // - Expert 2: empty (count == 0)
    // - Expert 3: 4 = T hits -> exact full single block (0 padded lanes)
    // - Expert 4: 1 hit -> single block with 1 live lane and 3 None padded lanes
    // - Expert 5: empty (count == 0)
    // - Active rows also contain `None` (-1) route entries!
    let m = 8usize;
    let e_count = 6usize;
    let k = 2usize;
    let b_cap = 8usize;
    let t = 4usize;
    let first = 1usize;
    let active_rows = 6usize;

    // routes[row, choice]: -1 means None
    let routes: Vec<i32> = vec![
        1, 3, // row 0 (inactive! must not be counted)
        1, 3, // row 1: e1 (#0), e3 (#0)
        1, 1, // row 2: duplicate choice e1 (#1), e1 (#2)
        -1, 3, // row 3: None, e3 (#1)
        4, 1, // row 4: e4 (#0), e1 (#3)
        3, -1, // row 5: e3 (#2), None
        1, 3, // row 6: e1 (#4 -> spills to 2nd block!), e3 (#3 -> exact full block)
        4, 5, // row 7 (inactive! must not be counted)
    ];

    let (ref_counts, ref_order, ref_inverse, ref_blocks, ref_used) =
        reference_routed_group(m, e_count, k, b_cap, t, first, active_rows, &routes);

    // Sanity check expected block layout:
    // e0: 0 blocks
    // e1: 5 hits -> ceil_div(5, 4) = 2 blocks (blocks 0, 1)
    // e2: 0 blocks
    // e3: 4 hits -> ceil_div(4, 4) = 1 block (block 2)
    // e4: 1 hit  -> ceil_div(1, 4) = 1 block (block 3)
    // e5: 0 blocks
    // total used = 4
    assert_eq!(ref_counts, vec![0, 5, 0, 4, 1, 0]);
    assert_eq!(ref_used, 4);

    // Pre-poison all output buffers to verify routed_group initializes cleanly.
    // Param order in Computation: scalars (first, active_rows), dims (M, E, K, B, T), tensors.
    let args = vec![
        InterpArg::Scalar(ReferenceScalar::U32(first as u32)),
        InterpArg::Scalar(ReferenceScalar::U32(active_rows as u32)),
        InterpArg::Scalar(ReferenceScalar::I32(m as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(e_count as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(k as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(b_cap as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(t as i32)),
        InterpArg::Tensor(i32_tensor(vec![m, k], routes.clone())),
        InterpArg::Tensor(u32_tensor(vec![e_count], vec![99u32; e_count])),
        InterpArg::Tensor(i32_tensor(vec![b_cap, t], vec![777i32; b_cap * t])),
        InterpArg::Tensor(i32_tensor(vec![m, k], vec![888i32; m * k])),
        InterpArg::Tensor(u32_tensor(vec![b_cap], vec![0; b_cap])),
        InterpArg::Tensor(u32_tensor(vec![1], vec![555u32])),
    ];

    let out = eval_computation(&lifted.program, &args);
    let got_counts = as_u32_vec(param_tensor(&mono, &lifted, &out, "counts"));
    let got_order = as_i32_vec(param_tensor(&mono, &lifted, &out, "order"));
    let got_inverse = as_i32_vec(param_tensor(&mono, &lifted, &out, "inverse"));
    let got_blocks = as_u32_vec(param_tensor(&mono, &lifted, &out, "blocks"));
    let got_used = as_u32_vec(param_tensor(&mono, &lifted, &out, "used"));

    assert_eq!(got_counts, ref_counts, "counts mismatch");
    assert_eq!(got_used, vec![ref_used], "used[0] mismatch");
    assert_eq!(
        &got_blocks[..ref_used as usize],
        &ref_blocks[..ref_used as usize],
        "active blocks mismatch"
    );
    assert_eq!(got_order, ref_order, "order (and None padding) mismatch");
    assert_eq!(got_inverse, ref_inverse, "inverse mismatch");

    // Verify exact inverse roundtrip & stable (expert, row, choice) ordering.
    for row in 0..m {
        for choice in 0..k {
            let inv = got_inverse[row * k + choice];
            let active = row >= first && row < first + active_rows;
            let route = routes[row * k + choice];
            if active && route >= 0 {
                assert!(inv >= 0, "active routed ({row}, {choice}) must have Some(inv)");
                let b = (inv as usize) / t;
                let lane = (inv as usize) % t;
                assert!(b < ref_used as usize);
                assert_eq!(got_blocks[b], u32::try_from(route).unwrap());
                assert_eq!(got_order[b * t + lane], row as i32);
            } else {
                assert_eq!(
                    inv, -1,
                    "inactive or None-routed ({row}, {choice}) must have inverse == None"
                );
            }
        }
    }
}

#[test]
fn routed_experts_grouped_m_tile_and_poisoned_padding() {
    check_grouped_experts(None);
}

#[test]
fn routed_experts_softcap_on_bank_and_tier_keeps_f32_caps() {
    check_grouped_experts(Some((1.003, 1.005)));
}

fn check_grouped_experts(caps: Option<(f32, f32)>) {
    let src = routed_source();
    let ast = parse_module(&src).expect("parse routed.seismic");
    let checked = check_module(&src, &ast).expect("check routed.seismic");

    let mut bindings = StagedBindings::default();
    bindings.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0, // Silu
        },
    );
    if let Some((gate, up)) = caps {
        bindings.consts.insert("GATE_CAP".into(), ConstValue::from_f32(gate));
        bindings.consts.insert("UP_CAP".into(), ConstValue::from_f32(up));
    } else {
        bindings.consts.insert("GLU_LIMIT".into(), ConstValue::from_f32(10.0));
    }
    bindings
        .reprs
        .insert("A".into(), representation("f32").unwrap());
    bindings
        .reprs
        .insert("EGW".into(), representation("f32").unwrap());
    bindings
        .reprs
        .insert("EUW".into(), representation("f32").unwrap());
    bindings
        .reprs
        .insert("EDW".into(), representation("f32").unwrap());
    bindings.optional_ports.insert("records_gate".into(), true);
    bindings.optional_ports.insert("records_up".into(), true);
    bindings.optional_ports.insert("records_down".into(), true);
    bindings.optional_ports.insert("gate_scale".into(), true);
    bindings.optional_ports.insert("up_scale".into(), true);

    let mono = monomorphize_entry(
        &checked,
        "routed_experts",
        bindings,
        PrecisionContract::Exact,
    )
    .expect("monomorphize routed_experts");
    let lifted = lift_monomorphized_entry(&mono).expect("lift routed_experts");
    verify_computation(&lifted.program).expect("verify routed_experts");

    // Structural check: EVERY Contract in routed_experts MUST have M = T (NOT M = 1)!
    let mut contracts = Vec::new();
    collect_contracts(&lifted.program.body, &mut contracts);
    assert_eq!(
        contracts.len(),
        6,
        "routed_experts must have 6 grouped contracts (gate, up, down for Bank and Tier)"
    );
    for (i, c) in contracts.iter().enumerate() {
        assert_eq!(
            c.m_axes.len(),
            1,
            "contract {i} must have 1 M-axis (grouped tile T), got {:?}",
            c.m_axes
        );
        assert_ne!(
            c.m_axes[0].extent,
            SymExpr::Const(1),
            "contract {i} M-axis must be tile dimension T, not scalar 1"
        );
    }

    // Execution check with poisoned padding in order and blocks!
    // Dimensions: M=4, H=3, E=3, F=2, B=4, T=2, R=2
    // used = 3 blocks:
    //   block 0 -> expert 0 (Tier(0)): lanes [Some(0), Some(2)] (full tile)
    //   block 1 -> expert 0 (Tier(0)): lanes [Some(3), None]    (spilled T+1 block with None pad!)
    //   block 2 -> expert 1 (Bank(1)): lanes [Some(1), None]    (Bank slot with None pad!)
    //   block 3 -> POISONED unused block (b >= used): valid expert and row IDs from a previous request.
    let m = 4usize;
    let h = 3usize;
    let e_count = 3usize;
    let f_dim = 2usize;
    let b_cap = 4usize;
    let t = 2usize;
    let r_cap = 2usize;
    let used = 3u32;

    let normalized: Vec<f32> = vec![
        1.0, 0.5, -0.5, // row 0
        -1.0, 2.0, 0.25, // row 1
        0.5, -0.5, 1.5, // row 2
        2.0, 1.0, -1.0, // row 3
    ];
    let order: Vec<i32> = vec![
        0, 2, // block 0
        3, -1, // block 1 (lane 1 is None!)
        1, -1, // block 2 (lane 1 is None!)
        1, 0, // block 3 (b >= used, POISONED!)
    ];
    let blocks: Vec<u32> = vec![
        0, // block 0 -> expert 0
        0, // block 1 -> expert 0
        1, // block 2 -> expert 1
        1, // block 3 -> POISONED!
    ];
    // ExpertSlot niche encoding: Absent = -1, Bank(r) = r >= 0, Tier(s) = -2 - s
    let placement: Vec<i32> = vec![
        -2, // expert 0 -> Tier(0)
        1,  // expert 1 -> Bank(1)
        -1, // expert 2 -> Absent
    ];

    let expert_gate: Vec<f32> = (0..(e_count * f_dim * h))
        .map(|i| ((i as f32) * 0.13 - 0.7).sin())
        .collect();
    let expert_up: Vec<f32> = (0..(e_count * f_dim * h))
        .map(|i| ((i as f32) * 0.17 + 0.3).cos())
        .collect();
    let expert_down: Vec<f32> = (0..(e_count * h * f_dim))
        .map(|i| ((i as f32) * 0.23 - 0.2).sin())
        .collect();

    let records_gate: Vec<f32> = (0..(r_cap * f_dim * h))
        .map(|i| ((i as f32) * 0.19 + 0.5).sin())
        .collect();
    let records_up: Vec<f32> = (0..(r_cap * f_dim * h))
        .map(|i| ((i as f32) * 0.11 - 0.4).cos())
        .collect();
    let records_down: Vec<f32> = (0..(r_cap * h * f_dim))
        .map(|i| ((i as f32) * 0.29 + 0.1).cos())
        .collect();

    let gate_scale = vec![1.25f32, 0.75, 1.0];
    let up_scale = vec![0.8f32, 1.5, 1.0];
    let sentinel = -777.0f32;
    let out_init = vec![sentinel; b_cap * t * h];

    // Param order: dims (M, H, E, F, B, T, R, TR), tensors (normalized, order, blocks, used, ...).
    let args = vec![
        InterpArg::Scalar(ReferenceScalar::I32(m as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(h as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(e_count as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(f_dim as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(b_cap as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(t as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(r_cap as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(e_count as i32)), // TR
        InterpArg::Tensor(f32_tensor(vec![m, h], normalized.clone())),
        InterpArg::Tensor(i32_tensor(vec![b_cap, t], order.clone())),
        InterpArg::Tensor(u32_tensor(vec![b_cap], blocks.clone())),
        InterpArg::Tensor(u32_tensor(vec![1], vec![used])),
        InterpArg::Tensor(i32_tensor(vec![e_count], placement.clone())),
        InterpArg::Tensor(f32_tensor(vec![e_count, f_dim, h], expert_gate.clone())),
        InterpArg::Tensor(f32_tensor(vec![e_count, f_dim, h], expert_up.clone())),
        InterpArg::Tensor(f32_tensor(vec![e_count, h, f_dim], expert_down.clone())),
        InterpArg::Tensor(f32_tensor(vec![r_cap, f_dim, h], records_gate.clone())),
        InterpArg::Tensor(f32_tensor(vec![r_cap, f_dim, h], records_up.clone())),
        InterpArg::Tensor(f32_tensor(vec![r_cap, h, f_dim], records_down.clone())),
        InterpArg::Tensor(f32_tensor(vec![e_count], gate_scale.clone())),
        InterpArg::Tensor(f32_tensor(vec![e_count], up_scale.clone())),
        InterpArg::Tensor(f32_tensor(vec![b_cap, t, h], out_init)),
    ];

    let res = eval_computation(&lifted.program, &args);
    let got_out = as_f32_vec(param_tensor(&mono, &lifted, &res, "out"));

    // Compare every (b, lane, col) against exact mathematical reference.
    for b in 0..b_cap {
        for lane in 0..t {
            if b >= used as usize || order[b * t + lane] < 0 {
                for col in 0..h {
                    assert_eq!(
                        got_out[(b * t + lane) * h + col],
                        sentinel,
                        "padded or unused slot (b={b}, lane={lane}, col={col}) must not be overwritten"
                    );
                }
                continue;
            }
            let row = order[b * t + lane] as usize;
            let e = blocks[b] as usize;
            let gs = gate_scale[e];
            let us = up_scale[e];
            let (g_w, u_w, d_w, slot_idx) = if placement[e] >= 0 {
                (&records_gate, &records_up, &records_down, placement[e] as usize)
            } else {
                (&expert_gate, &expert_up, &expert_down, (-2 - placement[e]) as usize)
            };

            let mut prod = vec![0.0f32; f_dim];
            for fi in 0..f_dim {
                let mut g_raw = 0.0f32;
                let mut u_raw = 0.0f32;
                for ki in 0..h {
                    let x = normalized[row * h + ki];
                    g_raw += x * g_w[(slot_idx * f_dim + fi) * h + ki];
                    u_raw += x * u_w[(slot_idx * f_dim + fi) * h + ki];
                }
                let (g, u) = (g_raw * gs, u_raw * us);
                prod[fi] = if let Some((a, b)) = caps {
                    a * (g / a).tanh() / (1.0 + (-g).exp()) * (b * (u / b).tanh())
                } else {
                    let gc = g.min(10.0);
                    gc / (1.0 + (-gc).exp()) * u.clamp(-10.0, 10.0)
                };
            }
            for col in 0..h {
                let mut expected = 0.0f32;
                for fi in 0..f_dim {
                    expected += prod[fi] * d_w[(slot_idx * h + col) * f_dim + fi];
                }
                let actual = got_out[(b * t + lane) * h + col];
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "routed_experts mismatch at (b={b}, lane={lane}, col={col}): got {actual}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn routed_experts_up_grouped_m_tile_and_poisoned_padding() {
    let src = routed_source();
    let ast = parse_module(&src).expect("parse routed.seismic");
    let checked = check_module(&src, &ast).expect("check routed.seismic");

    let mut bindings = StagedBindings::default();
    bindings.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "UpActivation".into(),
            ordinal: 0, // Relu2
        },
    );
    bindings.consts.insert("USE_RHT".into(), ConstValue::Bool(false));
    bindings
        .reprs
        .insert("A".into(), representation("f32").unwrap());
    bindings
        .reprs
        .insert("EUW".into(), representation("f32").unwrap());
    bindings
        .reprs
        .insert("EDW".into(), representation("f32").unwrap());
    bindings.optional_ports.insert("records_up".into(), false);
    bindings.optional_ports.insert("records_down".into(), false);
    bindings.optional_ports.insert("up_scale".into(), false);

    let mono = monomorphize_entry(
        &checked,
        "routed_experts_up",
        bindings,
        PrecisionContract::Exact,
    )
    .expect("monomorphize routed_experts_up");
    let lifted = lift_monomorphized_entry(&mono).expect("lift routed_experts_up");
    verify_computation(&lifted.program).expect("verify routed_experts_up");

    // Structural check: EVERY Contract in routed_experts_up MUST have M = T!
    let mut contracts = Vec::new();
    collect_contracts(&lifted.program.body, &mut contracts);
    assert!(
        !contracts.is_empty(),
        "routed_experts_up must emit grouped contracts"
    );
    for (i, c) in contracts.iter().enumerate() {
        assert_eq!(
            c.m_axes.len(),
            1,
            "routed_experts_up contract {i} must have 1 M-axis (T), got {:?}",
            c.m_axes
        );
        assert_ne!(c.m_axes[0].extent, SymExpr::Const(1));
    }

    // Execution check with poisoned padding!
    let m = 3usize;
    let h = 2usize;
    let e_count = 2usize;
    let f_dim = 2usize;
    let b_cap = 2usize;
    let t = 2usize;
    let used = 1u32;

    let normalized = vec![1.0f32, -0.5, 0.25, 2.0, -1.0, 0.5];
    let order = vec![
        2, -1, // block 0: row 2 + None pad
        1, 0, // block 1 (b >= used): POISONED!
    ];
    let blocks = vec![1u32, 1];
    let placement = vec![-1, -3]; // expert 0: Absent, expert 1: Tier(1)
    let expert_up = vec![
        0.0f32, 0.0, 0.0, 0.0, // expert 0
        1.0, 2.0, -1.0, 3.0, // expert 1
    ];
    let expert_down = vec![
        0.0f32, 0.0, 0.0, 0.0, // expert 0
        0.5, -0.25, 1.5, 0.75, // expert 1
    ];
    let sentinel = -555.0f32;
    let out_init = vec![sentinel; b_cap * t * h];

    // Param order: scalars (rht_seed, rht_layer), dims (M, H, E, F, B, T, R, TR), tensors.
    let args = vec![
        InterpArg::Scalar(ReferenceScalar::U64(0)),
        InterpArg::Scalar(ReferenceScalar::U32(0)),
        InterpArg::Scalar(ReferenceScalar::I32(m as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(h as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(e_count as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(f_dim as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(b_cap as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(t as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(1)), // R (unused when records_* absent)
        InterpArg::Scalar(ReferenceScalar::I32(e_count as i32)), // TR
        InterpArg::Tensor(f32_tensor(vec![m, h], normalized.clone())),
        InterpArg::Tensor(i32_tensor(vec![b_cap, t], order.clone())),
        InterpArg::Tensor(u32_tensor(vec![b_cap], blocks.clone())),
        InterpArg::Tensor(u32_tensor(vec![1], vec![used])),
        InterpArg::Tensor(i32_tensor(vec![e_count], placement)),
        InterpArg::Tensor(f32_tensor(vec![e_count, f_dim, h], expert_up.clone())),
        InterpArg::Tensor(f32_tensor(vec![e_count, h, f_dim], expert_down.clone())),
        InterpArg::Tensor(f32_tensor(vec![b_cap, t, h], out_init)),
    ];

    let res = eval_computation(&lifted.program, &args);
    let got_out = as_f32_vec(param_tensor(&mono, &lifted, &res, "out"));

    // Block 0, lane 0: row 2 = [-1.0, 0.5], expert 1:
    // u[0] = -1.0 * 1.0 + 0.5 * 2.0 = 0.0 -> relu2 = 0.0
    // u[1] = -1.0 * -1.0 + 0.5 * 3.0 = 2.5 -> relu2 = 6.25
    // down[0] = 0.0 * 0.5 + 6.25 * -0.25 = -1.5625
    // down[1] = 0.0 * 1.5 + 6.25 * 0.75 = 4.6875
    assert!((got_out[0] - (-1.5625)).abs() < 1e-5, "got {}", got_out[0]);
    assert!((got_out[1] - 4.6875).abs() < 1e-5, "got {}", got_out[1]);
    // Block 0, lane 1 (None pad) and block 1 (unused) must remain untouched sentinel:
    for idx in 2..(b_cap * t * h) {
        assert_eq!(got_out[idx], sentinel, "padded/unused index {idx} overwritten");
    }
}

#[test]
fn routed_group_multi_chunk_stable_abi_parity() {
    // Spans 3 contiguous 64-item chunks (M=96, K=2 -> N=192 items) to verify
    // chunk histogram, per-expert chunk prefix scan, and local rank stability
    // across chunk boundaries (63 -> 64, 127 -> 128).
    let src = routed_source();
    let ast = parse_module(&src).expect("parse routed.seismic");
    let checked = check_module(&src, &ast).expect("check routed.seismic");
    let mono = monomorphize_entry(
        &checked,
        "routed_group",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize routed_group");
    let lifted = lift_monomorphized_entry(&mono).expect("lift routed_group");
    verify_computation(&lifted.program).expect("verify routed_group");

    let m = 96usize;
    let e_count = 8usize;
    let k = 2usize;
    let t = 8usize;
    let first = 5usize;
    let active_rows = 85usize; // rows 5..90 active; rows 0..5 and 90..96 inactive
    let n = m * k;
    let e_min = n.min(e_count);
    let b_cap = e_min + (n - e_min) / t;

    let routes: Vec<i32> = (0..n)
        .map(|i| {
            if i % 11 == 0 {
                -1
            } else {
                ((i * 7 + 3) % e_count) as i32
            }
        })
        .collect();

    let (ref_counts, ref_order, ref_inverse, ref_blocks, ref_used) =
        reference_routed_group(m, e_count, k, b_cap, t, first, active_rows, &routes);

    let args = vec![
        InterpArg::Scalar(ReferenceScalar::U32(first as u32)),
        InterpArg::Scalar(ReferenceScalar::U32(active_rows as u32)),
        InterpArg::Scalar(ReferenceScalar::I32(m as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(e_count as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(k as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(b_cap as i32)),
        InterpArg::Scalar(ReferenceScalar::I32(t as i32)),
        InterpArg::Tensor(i32_tensor(vec![m, k], routes)),
        InterpArg::Tensor(u32_tensor(vec![e_count], vec![99u32; e_count])),
        InterpArg::Tensor(i32_tensor(vec![b_cap, t], vec![777i32; b_cap * t])),
        InterpArg::Tensor(i32_tensor(vec![m, k], vec![888i32; m * k])),
        InterpArg::Tensor(u32_tensor(vec![b_cap], vec![0; b_cap])),
        InterpArg::Tensor(u32_tensor(vec![1], vec![555u32])),
    ];

    let out = eval_computation(&lifted.program, &args);
    let got_counts = as_u32_vec(param_tensor(&mono, &lifted, &out, "counts"));
    let got_order = as_i32_vec(param_tensor(&mono, &lifted, &out, "order"));
    let got_inverse = as_i32_vec(param_tensor(&mono, &lifted, &out, "inverse"));
    let got_blocks = as_u32_vec(param_tensor(&mono, &lifted, &out, "blocks"));
    let got_used = as_u32_vec(param_tensor(&mono, &lifted, &out, "used"));

    assert_eq!(got_counts, ref_counts, "multi-chunk counts mismatch");
    assert_eq!(got_used, vec![ref_used], "multi-chunk used[0] mismatch");
    assert_eq!(
        &got_blocks[..ref_used as usize],
        &ref_blocks[..ref_used as usize],
        "multi-chunk active blocks mismatch"
    );
    assert_eq!(got_order, ref_order, "multi-chunk order mismatch");
    assert_eq!(got_inverse, ref_inverse, "multi-chunk inverse mismatch");
}

#[test]
fn block_fwht_256_matches_packed_signs_and_dense_sylvester_product() {
    use seismic_lang::rht::{transform_row_f32, Role};

    let src = routed_source();
    let ast = parse_module(&src).unwrap();
    let module = check_module(&src, &ast).unwrap();
    let mut bindings = StagedBindings::default();
    bindings.reprs.insert("A".into(), representation("f32").unwrap());
    let mono = monomorphize_entry(&module, "block_fwht_256", bindings, PrecisionContract::Exact)
        .unwrap();
    let lifted = lift_monomorphized_entry(&mono).unwrap();
    verify_computation(&lifted.program).unwrap();

    // Independent little-endian <QIBIB> fixture. For each consecutive
    // 64 lanes the low bit is lane zero and a set bit denotes a negative sign.
    // Crossing 2^24 moves a block bit from the second to the third hash word.
    let seed = 0xfedc_ba98_7654_3210;
    let layer = 0xcdef_0123;
    let offset = 0x00ff_ffff;
    let negative: [[u64; 4]; 2] = [
        [0x7bb1_3de0_3525_2f55, 0x5992_eb16_92de_5f75, 0xafff_fae0_3830_c915, 0x5397_55c0_e4bb_be95],
        [0x8f2a_acda_e0d2_27ed, 0x3afb_7984_be4f_c9af, 0x9f95_5bee_630b_46d2, 0x1cbe_abff_2360_7e76],
    ];
    let input: Vec<_> = (0..512).map(|i| (i * 17 % 251) as f32 - 125.0).collect();
    let args = [
        InterpArg::Scalar(ReferenceScalar::U64(seed)),
        InterpArg::Scalar(ReferenceScalar::U32(layer)),
        InterpArg::Scalar(ReferenceScalar::U32(Role::Down as u32)),
        InterpArg::Scalar(ReferenceScalar::U32(offset)),
        InterpArg::Scalar(ReferenceScalar::I32(1)),
        InterpArg::Scalar(ReferenceScalar::I32(512)),
        InterpArg::Tensor(f32_tensor(vec![1, 512], input.clone())),
        InterpArg::Tensor(f32_tensor(vec![1, 512], vec![f32::NAN; 512])),
    ];
    let result = eval_computation(&lifted.program, &args);
    let got = as_f32_vec(param_tensor(&mono, &lifted, &result, "result"));
    let mut host = input.clone();
    transform_row_f32(&mut host, seed, layer, Role::Down, offset);

    // Small integers make this direct H[i,j] dot product exact in f32.
    // It shares neither the hash recipe nor the butterfly evaluation order.
    for (block, signs) in negative.iter().enumerate() {
        for j in 0usize..256 {
            let expected = (0usize..256)
                .map(|i| {
                    let flip = (signs[i / 64] >> (i % 64)) & 1;
                    let x = input[block * 256 + i];
                    if flip ^ u64::from((i & j).count_ones() & 1) == 0 { x } else { -x }
                })
                .sum::<f32>() / 16.0;
            let index = block * 256 + j;
            assert_eq!(host[index].to_bits(), expected.to_bits(), "host lane {index}");
            assert_eq!(got[index].to_bits(), expected.to_bits(), "lifted lane {index}");
        }
    }
}

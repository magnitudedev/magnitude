//! Adversarial Boundary-Lattice Validator (Deep-Dive 44) for `seismic-loop-ir`.
//!
//! Systematically evaluates static-proof helpers (`SymExpr::simplify_u32_exact`,
//! `RangeEnv::eval_sym_range`, and `opt_recurrence`'s `pure_sym_strict_upper_bound`,
//! `pure_nonneg_upper_bound`, `pure_is_nonneg`) across an adversarial boundary
//! lattice of integer edge cases (`0, 1, 2, 15, 16, 32767, 32768, 65535, 65536,
//! 2^28, i32::MAX, i32::MIN, u32::MAX - 1, u32::MAX`) and asserts that every
//! accepted proof actually holds in exact modular `u32`/`i32` arithmetic.
//!
//! Deterministic, zero randomness, runs in `< 100 ms`.

use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;

use crate::analysis::RangeEnv;
use crate::bounds::{pure_is_nonneg, pure_nonneg_upper_bound, pure_sym_strict_upper_bound};
use crate::{AxisId, PureBinaryOp, PureExpr, SymExpr, ValId};

const U32_LATTICE: &[u32] = &[
    0,
    1,
    2,
    3,
    15,
    16,
    17,
    31,
    32,
    64,
    255,
    256,
    32767,
    32768,
    65535,
    65536,
    (1 << 28) - 1,
    1 << 28,
    (1 << 28) + 1,
    (1 << 31) - 1,
    1 << 31,
    u32::MAX - 1,
    u32::MAX,
];

const I32_LATTICE: &[i32] = &[
    i32::MIN,
    i32::MIN + 1,
    -65536,
    -32768,
    -1,
    0,
    1,
    2,
    15,
    16,
    32767,
    32768,
    65535,
    65536,
    1 << 28,
    i32::MAX - 1,
    i32::MAX,
];

/// Exact modular `u32` evaluator mirroring emitted GPU/CPU `eval_sym_expr_u32`.
/// Returns `None` on division by zero.
fn eval_sym_u32_modular(expr: &SymExpr, params: &HashMap<ValId, u32>) -> Option<u32> {
    match expr {
        SymExpr::Const(c) => Some(*c as u32),
        SymExpr::Param(vid) => Some(*params.get(vid).unwrap_or(&0)),
        SymExpr::Axis(_) | SymExpr::Extent { .. } => Some(0),
        SymExpr::Add(a, b) => Some(
            eval_sym_u32_modular(a, params)?.wrapping_add(eval_sym_u32_modular(b, params)?),
        ),
        SymExpr::Sub(a, b) => Some(
            eval_sym_u32_modular(a, params)?.wrapping_sub(eval_sym_u32_modular(b, params)?),
        ),
        SymExpr::Mul(a, b) => Some(
            eval_sym_u32_modular(a, params)?.wrapping_mul(eval_sym_u32_modular(b, params)?),
        ),
        SymExpr::FloorDiv(a, b) => {
            let av = eval_sym_u32_modular(a, params)?;
            let bv = eval_sym_u32_modular(b, params)?;
            if bv == 0 {
                None
            } else {
                Some(av / bv)
            }
        }
        SymExpr::CeilDiv(a, b) => {
            let av = eval_sym_u32_modular(a, params)?;
            let bv = eval_sym_u32_modular(b, params)?;
            if bv == 0 {
                None
            } else if av == 0 {
                Some(0)
            } else {
                Some((av - 1) / bv + 1)
            }
        }
        SymExpr::Min(a, b) => Some(eval_sym_u32_modular(a, params)?.min(eval_sym_u32_modular(b, params)?)),
        SymExpr::Max(a, b) => Some(eval_sym_u32_modular(a, params)?.max(eval_sym_u32_modular(b, params)?)),
    }
}

/// Item 4 witness + exhaustive lattice oracle for `SymExpr::simplify_u32_exact`.
#[test]
fn boundary_oracle_simplify_u32_exact_matches_modular_u32_arithmetic() {
    let p_id = ValId(0);
    let q_id = ValId(1);
    let p = SymExpr::Param(p_id);
    let q = SymExpr::Param(q_id);

    // Explicit Item 4 witness: `(P * 16) / P` evaluates to `0` at `P = 2^28` in
    // emitted `u32`, so `simplify_u32_exact` MUST NOT simplify it to `16`.
    let item4 = SymExpr::FloorDiv(
        Box::new(SymExpr::Mul(Box::new(p.clone()), Box::new(SymExpr::Const(16)))),
        Box::new(p.clone()),
    );
    assert!(
        !matches!(item4.simplify_u32_exact(), SymExpr::Const(_)),
        "Item 4 regression: `(P * 16) / P` must not fold to a constant in u32 (wraps to 0 at P = 2^28)"
    );
    let mut at_2_28 = HashMap::new();
    at_2_28.insert(p_id, 1u32 << 28);
    assert_eq!(eval_sym_u32_modular(&item4, &at_2_28), Some(0));

    // Systematic adversarial expression corpus covering all SymExpr operators.
    let mut exprs: Vec<SymExpr> = Vec::new();
    for &c in &[0i64, 1, 2, 15, 16, 32767, 32768, 65535, 65536, 1 << 28, u32::MAX as i64] {
        let kc = SymExpr::Const(c);
        // (P * c) / P  and  (c * P) / P
        exprs.push(SymExpr::FloorDiv(
            Box::new(SymExpr::Mul(Box::new(p.clone()), Box::new(kc.clone()))),
            Box::new(p.clone()),
        ));
        exprs.push(SymExpr::FloorDiv(
            Box::new(SymExpr::Mul(Box::new(kc.clone()), Box::new(p.clone()))),
            Box::new(p.clone()),
        ));
        // (P * c) / c  and  ceil((P * c) / c)
        exprs.push(SymExpr::FloorDiv(
            Box::new(SymExpr::Mul(Box::new(p.clone()), Box::new(kc.clone()))),
            Box::new(kc.clone()),
        ));
        exprs.push(SymExpr::CeilDiv(
            Box::new(SymExpr::Mul(Box::new(p.clone()), Box::new(kc.clone()))),
            Box::new(kc.clone()),
        ));
        // (P + c) - P  (ring identity — holds in modular u32!)
        exprs.push(SymExpr::Sub(
            Box::new(SymExpr::Add(Box::new(p.clone()), Box::new(kc.clone()))),
            Box::new(p.clone()),
        ));
        // P - P
        exprs.push(SymExpr::Sub(Box::new(p.clone()), Box::new(p.clone())));
        // 0 * P, 1 * P
        exprs.push(SymExpr::Mul(Box::new(kc.clone()), Box::new(p.clone())));
        // min(P, P), max(P, P)
        exprs.push(SymExpr::Min(Box::new(p.clone()), Box::new(p.clone())));
        exprs.push(SymExpr::Max(Box::new(p.clone()), Box::new(p.clone())));
        // Constant-only compound expressions across overflow edges
        exprs.push(SymExpr::Add(Box::new(kc.clone()), Box::new(SymExpr::Const(1))));
        exprs.push(SymExpr::Mul(Box::new(kc.clone()), Box::new(SymExpr::Const(16))));
        exprs.push(SymExpr::FloorDiv(Box::new(kc.clone()), Box::new(SymExpr::Const(16))));
        exprs.push(SymExpr::CeilDiv(Box::new(kc.clone()), Box::new(SymExpr::Const(16))));
    }
    // Two-parameter expressions: (P * Q) / P, (P + Q) - Q
    exprs.push(SymExpr::FloorDiv(
        Box::new(SymExpr::Mul(Box::new(p.clone()), Box::new(q.clone()))),
        Box::new(p.clone()),
    ));
    exprs.push(SymExpr::Sub(
        Box::new(SymExpr::Add(Box::new(p.clone()), Box::new(q.clone()))),
        Box::new(q.clone()),
    ));

    let mut env = HashMap::new();
    for expr in &exprs {
        let simp = expr.simplify_u32_exact();
        for &pv in U32_LATTICE {
            env.insert(p_id, pv);
            for &qv in &[0u32, 1, 16, 32768, 65536, 1 << 28, u32::MAX] {
                env.insert(q_id, qv);
                if let Some(expected) = eval_sym_u32_modular(expr, &env) {
                    let got = eval_sym_u32_modular(&simp, &env).unwrap_or_else(|| {
                        panic!(
                            "simplify_u32_exact introduced div-by-zero for {expr:?} -> {simp:?} at P={pv}, Q={qv}"
                        )
                    });
                    assert_eq!(
                        got, expected,
                        "simplify_u32_exact mismatch for {expr:?} -> {simp:?} at P={pv}, Q={qv}"
                    );
                }
            }
        }
    }
}

/// Item 3 witness + exhaustive lattice oracle for `opt_recurrence` div-mul proofs
/// (`pure_sym_strict_upper_bound`, `pure_nonneg_upper_bound`, `pure_is_nonneg`).
#[test]
fn boundary_oracle_opt_recurrence_div_mul_overflow_soundness() {
    let ax_h = AxisId(0);
    let q_val = ValId(0);
    let defs: HashMap<ValId, PureExpr> = HashMap::new();
    let if_join_defs: HashMap<ValId, (PureExpr, PureExpr)> = HashMap::new();
    let nonneg_vals: HashSet<ValId> = HashSet::new();
    let tensors = Vec::new();

    // Explicit Item 3 witness: signed `i32` `q = (h * 65536) / 65536` with `h in 0..65536`.
    // At `h = 32768`, `h.wrapping_mul(65536) == i32::MIN`, so `q == -32768 < 0`!
    {
        let mut axis_ends = HashMap::new();
        axis_ends.insert(ax_h, SymExpr::Const(65536));
        let mut val_dtypes = HashMap::new();
        val_dtypes.insert(q_val, DType::I32);
        let mul_expr = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Axis(ax_h)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(65536))),
            dtype: DType::I32,
        };
        let mut div_rem_defs = HashMap::new();
        div_rem_defs.insert(
            q_val,
            (mul_expr, PureExpr::Const(ReferenceScalar::I32(65536)), false),
        );
        let q_expr = PureExpr::Val(q_val);

        assert_eq!(
            pure_sym_strict_upper_bound(
                &q_expr,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &axis_ends,
                &tensors,
                0,
            ),
            None,
            "Item 3 regression: signed i32 (h * 65536) / 65536 for h in 0..65536 wraps to -32768 at h=32768"
        );
        assert!(
            !pure_is_nonneg(
                &q_expr,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &axis_ends,
                &tensors,
                None,
                0,
            ),
            "Item 3 regression: signed i32 (h * 65536) / 65536 must not be proven non-negative"
        );
        // Verify the exact witness value in modular i32 arithmetic.
        let h_witness: i32 = 32768;
        let q_witness = h_witness.wrapping_mul(65536).wrapping_div(65536);
        assert_eq!(q_witness, -32768);
    }

    // Systematic lattice sweep over `(dtype, end_h, c)`:
    // For EVERY accepted `pure_sym_strict_upper_bound`, `pure_nonneg_upper_bound`,
    // or `pure_is_nonneg` proof, verify the exact modular i32/u32 result holds at
    // EVERY boundary point `h in 0..end_h`.
    let ends: &[i64] = &[1, 2, 15, 16, 32767, 32768, 32769, 65535, 65536, 65537];
    let mults: &[i64] = &[1, 2, 15, 16, 32767, 32768, 65535, 65536];

    for &dtype in &[DType::I32, DType::U32] {
        for &end_h in ends {
            for &c in mults {
                let mut axis_ends = HashMap::new();
                axis_ends.insert(ax_h, SymExpr::Const(end_h));
                let mut val_dtypes = HashMap::new();
                val_dtypes.insert(q_val, dtype);
                let c_scalar = match dtype {
                    DType::I32 => ReferenceScalar::I32(c as i32),
                    DType::U32 => ReferenceScalar::U32(c as u32),
                    _ => unreachable!(),
                };
                let mul_expr = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Axis(ax_h)),
                    rhs: Box::new(PureExpr::Const(c_scalar)),
                    dtype,
                };
                let mut div_rem_defs = HashMap::new();
                div_rem_defs.insert(q_val, (mul_expr, PureExpr::Const(c_scalar), false));
                let q_expr = PureExpr::Val(q_val);

                let strict_ub = pure_sym_strict_upper_bound(
                    &q_expr,
                    &defs,
                    &div_rem_defs,
                    &if_join_defs,
                    &val_dtypes,
                    &nonneg_vals,
                    &axis_ends,
                    &tensors,
                    0,
                );
                let nonneg_ub = pure_nonneg_upper_bound(
                    &q_expr,
                    &defs,
                    &div_rem_defs,
                    &if_join_defs,
                    &val_dtypes,
                    &nonneg_vals,
                    &axis_ends,
                    &tensors,
                    0,
                );
                let proven_nonneg = pure_is_nonneg(
                    &q_expr,
                    &defs,
                    &div_rem_defs,
                    &if_join_defs,
                    &val_dtypes,
                    &nonneg_vals,
                    &axis_ends,
                    &tensors,
                    None,
                    0,
                );

                // Check every boundary point `h` in `0..end_h`.
                let sample_hs = [
                    0i64,
                    1,
                    2,
                    end_h / 2,
                    32767,
                    32768,
                    65535,
                    65536,
                    end_h - 1,
                ];
                for &h in &sample_hs {
                    if h < 0 || h >= end_h {
                        continue;
                    }
                    let eval_val: i128 = match dtype {
                        DType::I32 => i128::from((h as i32).wrapping_mul(c as i32).wrapping_div(c as i32)),
                        DType::U32 => i128::from((h as u32).wrapping_mul(c as u32) / (c as u32)),
                        _ => unreachable!(),
                    };
                    if let Some(SymExpr::Const(b)) = strict_ub {
                        assert!(
                            eval_val >= 0 && eval_val < i128::from(b),
                            "pure_sym_strict_upper_bound unsound for {dtype:?} end={end_h} c={c} h={h}: eval={eval_val}, claimed < {b}"
                        );
                    }
                    if let Some(ub) = nonneg_ub {
                        assert!(
                            eval_val >= 0 && eval_val <= ub as i128,
                            "pure_nonneg_upper_bound unsound for {dtype:?} end={end_h} c={c} h={h}: eval={eval_val}, claimed <= {ub}"
                        );
                    }
                    if proven_nonneg {
                        assert!(
                            eval_val >= 0,
                            "pure_is_nonneg unsound for {dtype:?} end={end_h} c={c} h={h}: eval={eval_val}"
                        );
                    }
                }
            }
        }
    }
}

/// Exhaustive boundary-lattice soundness oracle for `RangeEnv::eval_sym_range`.
#[test]
fn boundary_oracle_range_env_soundness() {
    let p = SymExpr::Param(ValId(0));
    let intervals: &[(i64, i64)] = &[
        (0, 0),
        (0, 1),
        (0, 16),
        (0, 32767),
        (0, 32768),
        (0, 65535),
        (0, 65536),
        (1, 65536),
        (-16, 16),
        (i32::MIN as i64, i32::MAX as i64),
        (0, i32::MAX as i64),
    ];

    for &(lo, hi) in intervals {
        let mut env = RangeEnv::default();
        env.sym_bounds.insert(p.clone(), (Some(lo), Some(hi)));

        let exprs = [
            SymExpr::Add(Box::new(p.clone()), Box::new(SymExpr::Const(16))),
            SymExpr::Sub(Box::new(p.clone()), Box::new(SymExpr::Const(16))),
            SymExpr::Mul(Box::new(p.clone()), Box::new(SymExpr::Const(16))),
            SymExpr::FloorDiv(Box::new(p.clone()), Box::new(SymExpr::Const(16))),
            SymExpr::CeilDiv(Box::new(p.clone()), Box::new(SymExpr::Const(16))),
            SymExpr::Min(Box::new(p.clone()), Box::new(SymExpr::Const(65535))),
            SymExpr::Max(Box::new(p.clone()), Box::new(SymExpr::Const(0))),
        ];

        for expr in &exprs {
            let Some(range) = env.eval_sym_range(expr) else {
                continue;
            };
            assert!(range.lo <= range.hi, "inverted range {range:?} for {expr:?} on [{lo}, {hi}]");
            for &x_i32 in I32_LATTICE {
                let x = i64::from(x_i32);
                if x < lo || x > hi {
                    continue;
                }
                let exact: i128 = match expr {
                    SymExpr::Add(_, _) => i128::from(x) + 16,
                    SymExpr::Sub(_, _) => i128::from(x) - 16,
                    SymExpr::Mul(_, _) => i128::from(x) * 16,
                    SymExpr::FloorDiv(_, _) => i128::from(x).div_euclid(16),
                    SymExpr::CeilDiv(_, _) => {
                        if x >= 0 {
                            (i128::from(x) + 15) / 16
                        } else {
                            continue;
                        }
                    }
                    SymExpr::Min(_, _) => i128::from(x).min(65535),
                    SymExpr::Max(_, _) => i128::from(x).max(0),
                    _ => unreachable!(),
                };
                assert!(
                    exact >= range.lo && exact <= range.hi,
                    "RangeEnv unsound for {expr:?} on [{lo}, {hi}] at x={x}: exact={exact} not in [{}, {}]",
                    range.lo,
                    range.hi
                );
            }
        }
    }
}

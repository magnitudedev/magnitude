//! Check symbolic simplification and interval bounds at machine-width limits.

use std::collections::HashMap;

use crate::analysis::RangeEnv;
use crate::{SymExpr, ValId};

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
        SymExpr::Param(vid) => Some(params[vid]),
        SymExpr::Axis(_) | SymExpr::Extent { .. } => unreachable!("unbound shape in modular test"),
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

/// Modular arithmetic oracle for `SymExpr::simplify_u32_exact`.
#[test]
fn simplify_u32_exact_matches_modular_u32_arithmetic() {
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

/// Exhaustive boundary-lattice soundness oracle for `RangeEnv::eval_sym_range`.
#[test]
fn range_env_soundness() {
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

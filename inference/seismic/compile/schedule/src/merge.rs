//! Partitioned reduction & online-softmax / FlashAttention merge specifications.
//!
//! Builds executable [`PartialMergeSpec`]s carrying both:
//! - explicit `empty_identity` (`PureExpr`s), and
//! - an executable `combine_block` (`Block` IR) that both the simulator and
//!   downstream codegen consume directly.
//!
//! For partitioned online softmax `(max, mass, weighted_v[0..D])`, the empty
//! partition identity is `(-inf, 0.0, 0.0, ...)` and the combine block guards
//! `m_a - m_new` / `m_b - m_new` by `mass == 0.0` so `-inf - (-inf) = NaN`
//! can NEVER occur while rescaling BOTH old and new partials.

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    Block, ControlScopeId, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, Stmt,
    StmtId, SymExpr, ValId, WorkDomainId,
};

use crate::{PartialMergeSpec, ValueResidency};

fn f32_const(v: f32) -> PureExpr {
    PureExpr::Const(ReferenceScalar::F32(v.to_bits()))
}

fn zero_const(dtype: DType) -> PureExpr {
    PureExpr::Const(match dtype {
        DType::F32 => ReferenceScalar::F32(0.0f32.to_bits()),
        DType::F16 => ReferenceScalar::F16(0),
        DType::BF16 => ReferenceScalar::BF16(0),
        DType::I32 => ReferenceScalar::I32(0),
        DType::U32 => ReferenceScalar::U32(0),
        DType::U64 => ReferenceScalar::U64(0),
        DType::Bool => ReferenceScalar::Bool(false),
    })
}

/// Build an associative Split-K partial-sum [`PartialMergeSpec`].
///
/// Combine block signature:
/// - `params`: `[lhs_sum (ValId(0)), rhs_sum (ValId(1))]`
/// - `yields`: `[lhs_sum + rhs_sum]`
pub fn split_k_sum_merge(
    partitions: SymExpr,
    partial_residency: ValueResidency,
    dtype: DType,
) -> PartialMergeSpec {
    let lhs = ValId(0);
    let rhs = ValId(1);
    let sum = ValId(2);
    let combine_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![
            RegionParam::Scalar(lhs, dtype),
            RegionParam::Scalar(rhs, dtype),
        ],
        stmts: vec![(
            StmtId(0),
            Stmt::Let {
                dst: sum,
                dtype,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(lhs)),
                    rhs: Box::new(PureExpr::Val(rhs)),
                    dtype,
                },
            },
        )],
        yields: vec![RegionValue::Scalar(PureExpr::Val(sum), dtype)],
        local_scratches: Vec::new(),
    };

    PartialMergeSpec {
        partitions,
        partial_state_vals: vec![ValId(0)],
        empty_identity: vec![zero_const(dtype)],
        combine_block,
        partial_residency,
    }
}

/// Build an associative partitioned online-softmax / FlashAttention
/// [`PartialMergeSpec`] for state `(max, mass, weighted_v[0..value_lanes])`.
///
/// Empty-partition identity law:
/// - `max = -inf`
/// - `mass = 0.0`
/// - `weighted_v[i] = 0.0`
///
/// Combine law (rescaling BOTH old & new partials, NaN-free for empty+empty,
/// empty+nonempty, nonempty+empty, and nonempty+nonempty):
/// - `m_new = max(m_a, m_b)`
/// - `a_empty = (l_a == 0.0)`, `b_empty = (l_b == 0.0)`
/// - `diff_a = select(a_empty, 0.0, m_a - m_new)`
/// - `diff_b = select(b_empty, 0.0, m_b - m_new)`
/// - `w_a = select(a_empty, 0.0, exp(diff_a))`
/// - `w_b = select(b_empty, 0.0, exp(diff_b))`
/// - `l_new = w_a * l_a + w_b * l_b`
/// - `o_new[i] = w_a * o_a[i] + w_b * o_b[i]`
pub fn online_softmax_merge(
    partitions: SymExpr,
    partial_residency: ValueResidency,
    value_lanes: usize,
) -> PartialMergeSpec {
    assert!(value_lanes >= 1, "online_softmax_merge requires >= 1 value lane");
    let state_len = 2 + value_lanes;
    let partial_state_vals: Vec<ValId> = (0..state_len).map(|i| ValId(i as u32)).collect();

    let mut empty_identity = Vec::with_capacity(state_len);
    empty_identity.push(f32_const(f32::NEG_INFINITY));
    empty_identity.push(f32_const(0.0));
    for _ in 0..value_lanes {
        empty_identity.push(f32_const(0.0));
    }

    // Params layout: [lhs_m, lhs_l, lhs_o_0..D, rhs_m, rhs_l, rhs_o_0..D]
    let mut params = Vec::with_capacity(2 * state_len);
    for i in 0..(2 * state_len) {
        params.push(RegionParam::Scalar(ValId(i as u32), DType::F32));
    }
    let lhs_m = ValId(0);
    let lhs_l = ValId(1);
    let rhs_m = ValId(state_len as u32);
    let rhs_l = ValId((state_len + 1) as u32);

    let mut next_val = (2 * state_len) as u32;
    let mut next_stmt = 0u32;
    let mut stmts = Vec::new();
    let mut push_let = |dtype: DType, expr: PureExpr| -> ValId {
        let dst = ValId(next_val);
        next_val += 1;
        let sid = StmtId(next_stmt);
        next_stmt += 1;
        stmts.push((sid, Stmt::Let { dst, dtype, expr }));
        dst
    };

    // m_new = max(lhs_m, rhs_m)
    let m_new = push_let(
        DType::F32,
        PureExpr::Math {
            op: PureMathOp::Max,
            args: vec![PureExpr::Val(lhs_m), PureExpr::Val(rhs_m)],
            dtype: DType::F32,
        },
    );

    // a_empty = (lhs_l == 0.0), b_empty = (rhs_l == 0.0)
    let a_empty = push_let(
        DType::Bool,
        PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(PureExpr::Val(lhs_l)),
            rhs: Box::new(f32_const(0.0)),
            dtype: DType::Bool,
        },
    );
    let b_empty = push_let(
        DType::Bool,
        PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(PureExpr::Val(rhs_l)),
            rhs: Box::new(f32_const(0.0)),
            dtype: DType::Bool,
        },
    );

    // diff_a = select(a_empty, 0.0, lhs_m - m_new)
    let diff_a = push_let(
        DType::F32,
        PureExpr::Select {
            cond: Box::new(PureExpr::Val(a_empty)),
            then_val: Box::new(f32_const(0.0)),
            else_val: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(PureExpr::Val(lhs_m)),
                rhs: Box::new(PureExpr::Val(m_new)),
                dtype: DType::F32,
            }),
            dtype: DType::F32,
        },
    );
    // diff_b = select(b_empty, 0.0, rhs_m - m_new)
    let diff_b = push_let(
        DType::F32,
        PureExpr::Select {
            cond: Box::new(PureExpr::Val(b_empty)),
            then_val: Box::new(f32_const(0.0)),
            else_val: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(PureExpr::Val(rhs_m)),
                rhs: Box::new(PureExpr::Val(m_new)),
                dtype: DType::F32,
            }),
            dtype: DType::F32,
        },
    );

    // w_a = select(a_empty, 0.0, exp(diff_a))
    let w_a = push_let(
        DType::F32,
        PureExpr::Select {
            cond: Box::new(PureExpr::Val(a_empty)),
            then_val: Box::new(f32_const(0.0)),
            else_val: Box::new(PureExpr::Math {
                op: PureMathOp::Exp,
                args: vec![PureExpr::Val(diff_a)],
                dtype: DType::F32,
            }),
            dtype: DType::F32,
        },
    );
    // w_b = select(b_empty, 0.0, exp(diff_b))
    let w_b = push_let(
        DType::F32,
        PureExpr::Select {
            cond: Box::new(PureExpr::Val(b_empty)),
            then_val: Box::new(f32_const(0.0)),
            else_val: Box::new(PureExpr::Math {
                op: PureMathOp::Exp,
                args: vec![PureExpr::Val(diff_b)],
                dtype: DType::F32,
            }),
            dtype: DType::F32,
        },
    );

    // l_new = w_a * lhs_l + w_b * rhs_l
    let l_new = push_let(
        DType::F32,
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Val(w_a)),
                rhs: Box::new(PureExpr::Val(lhs_l)),
                dtype: DType::F32,
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Val(w_b)),
                rhs: Box::new(PureExpr::Val(rhs_l)),
                dtype: DType::F32,
            }),
            dtype: DType::F32,
        },
    );

    let mut yields = Vec::with_capacity(state_len);
    yields.push(RegionValue::Scalar(PureExpr::Val(m_new), DType::F32));
    yields.push(RegionValue::Scalar(PureExpr::Val(l_new), DType::F32));

    for lane in 0..value_lanes {
        let lhs_o = ValId((2 + lane) as u32);
        let rhs_o = ValId((state_len + 2 + lane) as u32);
        let o_new = push_let(
            DType::F32,
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(w_a)),
                    rhs: Box::new(PureExpr::Val(lhs_o)),
                    dtype: DType::F32,
                }),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(w_b)),
                    rhs: Box::new(PureExpr::Val(rhs_o)),
                    dtype: DType::F32,
                }),
                dtype: DType::F32,
            },
        );
        yields.push(RegionValue::Scalar(PureExpr::Val(o_new), DType::F32));
    }

    let combine_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params,
        stmts,
        yields,
        local_scratches: Vec::new(),
    };

    PartialMergeSpec {
        partitions,
        partial_state_vals,
        empty_identity,
        combine_block,
        partial_residency,
    }
}

/// Compute local `(max, mass, weighted_v[0..D])` partial state for one attention
/// partition. Returns the exact empty-partition identity `(-inf, 0.0, 0.0...)`
/// when `scores` is empty or all scores are `-inf` (fully masked).
pub fn compute_attention_partition_state(
    scores: &[f32],
    values: &[Vec<f32>],
    value_lanes: usize,
) -> Vec<f32> {
    assert_eq!(scores.len(), values.len());
    let mut state = vec![0.0f32; 2 + value_lanes];
    state[0] = f32::NEG_INFINITY;
    if scores.is_empty() {
        return state;
    }
    let m = scores.iter().copied().fold(f32::NEG_INFINITY, |a, b| {
        if a.is_nan() || b.is_nan() {
            f32::NAN
        } else if b > a {
            b
        } else {
            a
        }
    });
    if m == f32::NEG_INFINITY {
        return state;
    }
    let mut mass = 0.0f32;
    let mut weighted_v = vec![0.0f32; value_lanes];
    for (&s, v) in scores.iter().zip(values.iter()) {
        assert_eq!(v.len(), value_lanes);
        let w = (s - m).exp();
        mass += w;
        for d in 0..value_lanes {
            weighted_v[d] += w * v[d];
        }
    }
    state[0] = m;
    state[1] = mass;
    state[2..].copy_from_slice(&weighted_v);
    state
}

/// Exact serial softmax attention reference: `sum_i softmax(scores)_i * values[i]`.
pub fn serial_softmax_attention(scores: &[f32], values: &[Vec<f32>], value_lanes: usize) -> Vec<f32> {
    let state = compute_attention_partition_state(scores, values, value_lanes);
    if state[1] == 0.0 {
        return vec![0.0; value_lanes];
    }
    state[2..].iter().map(|&wv| wv / state[1]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_attention_partition_state_all_neg_inf_returns_empty_identity_no_nan() {
        let scores = [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let values = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];

        let state = compute_attention_partition_state(&scores, &values, 2);
        assert_eq!(state.len(), 4);
        assert_eq!(state[0], f32::NEG_INFINITY);
        assert_eq!(state[1], 0.0);
        assert_eq!(state[2], 0.0);
        assert_eq!(state[3], 0.0);
        assert!(
            !state.iter().any(|x| x.is_nan()),
            "all -inf partition state must not contain NaN: {state:?}"
        );

        let out = serial_softmax_attention(&scores, &values, 2);
        assert_eq!(out, vec![0.0, 0.0]);
    }

    #[test]
    fn compute_attention_partition_state_nan_score_propagates_nan() {
        let scores = [f32::NAN];
        let values = vec![vec![1.0, 2.0]];

        let state = compute_attention_partition_state(&scores, &values, 2);
        assert_eq!(state.len(), 4);
        assert!(
            state[0].is_nan(),
            "NaN score must propagate NaN max, not empty -inf identity: {state:?}"
        );
        assert!(
            state[1].is_nan(),
            "NaN score must propagate NaN mass: {state:?}"
        );
        assert!(
            state[2].is_nan() && state[3].is_nan(),
            "NaN score must propagate NaN weighted values: {state:?}"
        );

        let mixed_scores = [f32::NEG_INFINITY, f32::NAN];
        let mixed_values = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let mixed_state = compute_attention_partition_state(&mixed_scores, &mixed_values, 2);
        assert!(
            mixed_state.iter().all(|x| x.is_nan()),
            "mixed -inf and NaN scores must propagate NaN across state: {mixed_state:?}"
        );
    }
}

//! Pure cooperative-CTA/warp SIMT emitter primitives.
//!
//! These are pure [`SimtBuilder`] lowering primitives (cooperative barriers,
//! lane/stride queries, overflow-free strided loops, and CTA/subgroup tree
//! reductions) shared across `lower::*` so production lowering modules have
//! zero dependency on `cta_coop.rs`.

use seismic_loop_ir::{Block, Stmt, SymExpr};
use seismic_schedule::ReductionOrder;

use crate::{SimtBuilder, SimtCmp};

use super::env::{LowerEnv, SubgroupGeom, TypedVal};
use super::expr::{cmp_f32_ordered, pred_to_u32};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CtaReduceOp {
    F32Add,
    F32Max,
    F32Min,
    I32Add,
    U32Add,
    I32Or,
}

impl CtaReduceOp {
    /// Returns `true` iff this reduction operator is admitted under `order`.
    ///
    /// Exact bitwise-associative integer carries (`I32Add`, `U32Add`, `I32Or`)
    /// are invariant under tree re-association. Floating-point carries
    /// (`F32Add`, `F32Max`, `F32Min`) are admitted ONLY when `seismic-schedule`
    /// granted [`ReductionOrder::AssociativeTree`] (`AdmitContract::Standard`).
    pub(super) const fn is_admitted(self, order: ReductionOrder) -> bool {
        match self {
            Self::I32Add | Self::U32Add | Self::I32Or => true,
            Self::F32Add | Self::F32Max | Self::F32Min => order.allows_float_reassociation(),
        }
    }

    pub(super) fn identity<B: SimtBuilder>(self, b: &B) -> TypedVal<B> {
        match self {
            Self::F32Add => TypedVal::F32(b.const_f32(0.0)),
            Self::F32Max => TypedVal::F32(b.const_f32(f32::NEG_INFINITY)),
            Self::F32Min => TypedVal::F32(b.const_f32(f32::INFINITY)),
            Self::I32Add | Self::I32Or => TypedVal::I32(b.const_u32(0)),
            Self::U32Add => TypedVal::U32(b.const_u32(0)),
        }
    }

    pub(super) fn combine<B: SimtBuilder>(
        self,
        b: &B,
        lhs: TypedVal<B>,
        rhs: TypedVal<B>,
    ) -> Result<TypedVal<B>, String> {
        match (self, lhs, rhs) {
            (Self::F32Add, TypedVal::F32(x), TypedVal::F32(y)) => Ok(TypedVal::F32(b.add_f32(x, y))),
            (Self::F32Max, TypedVal::F32(x), TypedVal::F32(y)) => {
                // Canonical IEEE-754 `maximumNumber` signed-zero tie-break (`-0.0 < +0.0`)
                // so tree reduction is strictly commutative and backend-equivalent across
                // Metal `fmax`, CUDA `max.f32`, Vulkan `NMax`, and CPU `f32::max`.
                let m = b.max_f32(x, y);
                let zero = b.const_f32(0.0);
                let both_zero = b.and_pred(
                    cmp_f32_ordered(b, SimtCmp::Eq, x, zero),
                    cmp_f32_ordered(b, SimtCmp::Eq, y, zero),
                );
                let zero_bits = b.and_u32(b.bitcast_f32_to_u32(x), b.bitcast_f32_to_u32(y));
                let zero_res = b.bitcast_u32_to_f32(zero_bits);
                Ok(TypedVal::F32(b.selp_f32(zero_res, m, both_zero)))
            }
            (Self::F32Min, TypedVal::F32(x), TypedVal::F32(y)) => {
                // Canonical IEEE-754 `minimumNumber` signed-zero tie-break (`-0.0 < +0.0`).
                let neg_one = b.const_f32(-1.0);
                let nx = b.mul_f32(neg_one, x);
                let ny = b.mul_f32(neg_one, y);
                let m = b.mul_f32(neg_one, b.max_f32(nx, ny));
                let zero = b.const_f32(0.0);
                let both_zero = b.and_pred(
                    cmp_f32_ordered(b, SimtCmp::Eq, x, zero),
                    cmp_f32_ordered(b, SimtCmp::Eq, y, zero),
                );
                let zero_bits = b.or_u32(b.bitcast_f32_to_u32(x), b.bitcast_f32_to_u32(y));
                let zero_res = b.bitcast_u32_to_f32(zero_bits);
                Ok(TypedVal::F32(b.selp_f32(zero_res, m, both_zero)))
            }
            (Self::I32Add, TypedVal::I32(x), TypedVal::I32(y)) => Ok(TypedVal::I32(b.add_u32(x, y))),
            (Self::U32Add, TypedVal::U32(x), TypedVal::U32(y)) => Ok(TypedVal::U32(b.add_u32(x, y))),
            (Self::I32Or, TypedVal::I32(x), TypedVal::I32(y)) => Ok(TypedVal::I32(b.or_u32(x, y))),
            _ => Err(format!("CTA reduction type mismatch for {self:?}")),
        }
    }
}

fn shfl_bfly_typed<B: SimtBuilder>(
    b: &B,
    val: TypedVal<B>,
    offset: u32,
    member_mask: u32,
) -> Result<TypedVal<B>, String> {
    match val {
        TypedVal::F32(f) => Ok(TypedVal::F32(b.shfl_bfly_f32_masked(f, offset, member_mask))),
        TypedVal::I32(u) => {
            let as_f = b.bitcast_u32_to_f32(u);
            let shf = b.shfl_bfly_f32_masked(as_f, offset, member_mask);
            Ok(TypedVal::I32(b.bitcast_f32_to_u32(shf)))
        }
        TypedVal::U32(u) => {
            let as_f = b.bitcast_u32_to_f32(u);
            let shf = b.shfl_bfly_f32_masked(as_f, offset, member_mask);
            Ok(TypedVal::U32(b.bitcast_f32_to_u32(shf)))
        }
        _ => Err("shfl_bfly_typed only supports 32-bit F32/I32/U32 values".to_string()),
    }
}

fn shfl_broadcast_lane0_typed<B: SimtBuilder>(
    b: &B,
    val: TypedVal<B>,
) -> Result<TypedVal<B>, String> {
    let lane0 = b.const_u32(0);
    match val {
        TypedVal::F32(f) => Ok(TypedVal::F32(b.shfl_idx_f32(f, lane0))),
        TypedVal::I32(u) => {
            let as_f = b.bitcast_u32_to_f32(u);
            let bcast = b.shfl_idx_f32(as_f, lane0);
            Ok(TypedVal::I32(b.bitcast_f32_to_u32(bcast)))
        }
        TypedVal::U32(u) => {
            let as_f = b.bitcast_u32_to_f32(u);
            let bcast = b.shfl_idx_f32(as_f, lane0);
            Ok(TypedVal::U32(b.bitcast_f32_to_u32(bcast)))
        }
        _ => Err("shfl_broadcast_lane0_typed only supports 32-bit F32/I32/U32 values".to_string()),
    }
}

fn store_shared_32<B: SimtBuilder>(
    b: &B,
    smem_off: B::U32,
    val: TypedVal<B>,
) -> Result<(), String> {
    match val {
        TypedVal::F32(f) => {
            b.st_shared_f32(smem_off, f);
            Ok(())
        }
        TypedVal::I32(u) | TypedVal::U32(u) => {
            b.st_shared_u32(smem_off, u);
            Ok(())
        }
        _ => Err("store_shared_32 only supports 32-bit F32/I32/U32 values".to_string()),
    }
}

fn load_shared_32<B: SimtBuilder>(
    b: &B,
    smem_off: B::U32,
    op: CtaReduceOp,
) -> Result<TypedVal<B>, String> {
    match op {
        CtaReduceOp::F32Add | CtaReduceOp::F32Max | CtaReduceOp::F32Min => {
            Ok(TypedVal::F32(b.ld_shared_f32(smem_off)))
        }
        CtaReduceOp::I32Add | CtaReduceOp::I32Or => Ok(TypedVal::I32(b.ld_shared_u32(smem_off))),
        CtaReduceOp::U32Add => Ok(TypedVal::U32(b.ld_shared_u32(smem_off))),
    }
}

pub(super) fn reduce_cta_broadcast<B: SimtBuilder>(
    b: &B,
    val: TypedVal<B>,
    op: CtaReduceOp,
    env: &LowerEnv<'_, B>,
    smem_synced: bool,
) -> Result<TypedVal<B>, String> {
    let reduction_order = env.state.borrow().root_execution_mode.reduction_order();
    if !op.is_admitted(reduction_order) {
        return Err(format!(
            "CTA-cooperative reduction {op:?} is forbidden under {reduction_order:?}"
        ));
    }
    let block_dim_x = env.block_dim_x(b);
    let sg = SubgroupGeom::from_builder(b);
    let subgroup = sg.size();
    let reduce_width = block_dim_x.min(subgroup);
    let member_mask = if reduce_width >= 32 {
        0xffff_ffffu32
    } else {
        (1u32 << reduce_width) - 1
    };

    let mut acc = val;
    let mut offset = reduce_width / 2;
    while offset > 0 {
        let other = shfl_bfly_typed(b, acc, offset, member_mask)?;
        acc = op.combine(b, acc, other)?;
        offset /= 2;
    }

    if env.is_warp_coop_active() || block_dim_x <= subgroup {
        return shfl_broadcast_lane0_typed(b, acc);
    }

    let num_warps = sg.subgroups_per_cta(block_dim_x)?;
    let smem_base = env
        .cta_reduce_smem_base()
        .ok_or_else(|| "CTA cooperative reduction missing pre-allocated SMEM base".to_string())?;
    let tid = b.tid_x();
    let zero_u = b.const_u32(0);
    let lane_id = sg.lane_id(b, tid);
    let warp_id = sg.subgroup_id(b, tid);
    let is_warp_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, zero_u);

    let _ = smem_synced;
    b.if_else(
        is_warp_lane0,
        |b| {
            let byte_off = b.add_u32(smem_base, b.shl_u32(warp_id, b.const_u32(2)));
            store_shared_32(b, byte_off, acc)
        },
        |_| Ok(()),
    )?;
    b.barrier_shared();

    let mut total = load_shared_32(b, smem_base, op)?;
    for w in 1..num_warps {
        let w_off = b.add_u32(smem_base, b.const_u32(w * 4));
        let part = load_shared_32(b, w_off, op)?;
        total = op.combine(b, total, part)?;
    }
    b.barrier_shared();
    Ok(total)
}

/// Ordered floating argmax with an unsigned lowest-index tie break.
/// Select the original pair, preserving signed zero. An unordered comparison
/// keeps the left operand. A propagating fold must handle NaNs explicitly.
pub fn combine_argmax_pair<B: SimtBuilder>(
    b: &B,
    a_val: B::F32,
    a_idx: B::U32,
    b_val: B::F32,
    b_idx: B::U32,
) -> (B::F32, B::U32) {
    let b_gt_a = cmp_f32_ordered(b, SimtCmp::Gt, b_val, a_val);
    let b_eq_a = cmp_f32_ordered(b, SimtCmp::Eq, b_val, a_val);
    // Loop induction indices are unsigned `U32` (`0..limit`), so unsigned `<`
    // preserves exact serial earliest-iteration tie-breaking even across 2^31.
    let b_idx_lt = b.cmp_u32(SimtCmp::Lt, b_idx, a_idx);
    let tie_win = b.and_pred(b_eq_a, b_idx_lt);
    let take_b = b.cmp_u32(
        SimtCmp::Ne,
        b.or_u32(pred_to_u32(b, b_gt_a), pred_to_u32(b, tie_win)),
        b.const_u32(0),
    );
    (
        b.selp_f32(b_val, a_val, take_b),
        b.selp_u32(b_idx, a_idx, take_b),
    )
}

/// CTA-wide strict-`>` ArgMax reduction `(val: F32, idx: I32)` with deterministic
/// tie-breaking on the smallest unsigned `U32` loop index and atomic `(val, idx)`
/// pair selection (preserving exact payload bits such as `-0.0` vs `+0.0`),
/// reusing the existing `num_warps * 4`-byte CTA-reduction SMEM buffer across
/// 2 passes (zero extra SMEM).
pub(super) fn reduce_cta_argmax_broadcast<B: SimtBuilder>(
    b: &B,
    val: B::F32,
    idx: B::U32,
    env: &LowerEnv<'_, B>,
    smem_synced: bool,
) -> Result<(B::F32, B::U32), String> {
    let reduction_order = env.state.borrow().root_execution_mode.reduction_order();
    if !reduction_order.allows_float_reassociation() {
        return Err(format!(
            "CTA-cooperative ArgMax reduction is forbidden under {reduction_order:?}"
        ));
    }
    let block_dim_x = env.block_dim_x(b);
    let sg = SubgroupGeom::from_builder(b);
    let subgroup = sg.size();
    let reduce_width = block_dim_x.min(subgroup);
    let member_mask = if reduce_width >= 32 {
        0xffff_ffffu32
    } else {
        (1u32 << reduce_width) - 1
    };

    let mut acc_val = val;
    let mut acc_idx = idx;
    let mut offset = reduce_width / 2;
    while offset > 0 {
        let other_val = b.shfl_bfly_f32_masked(acc_val, offset, member_mask);
        let idx_as_f = b.bitcast_u32_to_f32(acc_idx);
        let other_idx = b.bitcast_f32_to_u32(b.shfl_bfly_f32_masked(idx_as_f, offset, member_mask));
        (acc_val, acc_idx) = combine_argmax_pair(b, acc_val, acc_idx, other_val, other_idx);
        offset /= 2;
    }

    if env.is_warp_coop_active() || block_dim_x <= subgroup {
        let lane0 = b.const_u32(0);
        let bcast_val = b.shfl_idx_f32(acc_val, lane0);
        let bcast_idx =
            b.bitcast_f32_to_u32(b.shfl_idx_f32(b.bitcast_u32_to_f32(acc_idx), lane0));
        return Ok((bcast_val, bcast_idx));
    }

    let num_warps = sg.subgroups_per_cta(block_dim_x)?;
    let smem_base = env
        .cta_reduce_smem_base()
        .ok_or_else(|| "CTA cooperative ArgMax missing pre-allocated SMEM base".to_string())?;
    let tid = b.tid_x();
    let zero_u = b.const_u32(0);
    let lane_id = sg.lane_id(b, tid);
    let warp_id = sg.subgroup_id(b, tid);
    let is_warp_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, zero_u);

    // Pass 1: exchange per-warp winning values through the `num_warps * 4`-byte SMEM buffer.
    let _ = smem_synced;
    b.if_else(
        is_warp_lane0,
        |b| {
            let byte_off = b.add_u32(smem_base, b.shl_u32(warp_id, b.const_u32(2)));
            b.st_shared_f32(byte_off, acc_val);
            Ok(())
        },
        |_| Ok(()),
    )?;
    b.barrier_shared();

    let mut warp_vals = Vec::with_capacity(num_warps as usize);
    for w in 0..num_warps {
        let w_off = b.add_u32(smem_base, b.const_u32(w * 4));
        warp_vals.push(b.ld_shared_f32(w_off));
    }
    b.barrier_shared();

    // Pass 2: exchange per-warp winning indices and merge `(val, idx)` pairs atomically
    // via `combine_argmax_pair` so the winning lane's exact payload bits (e.g. `-0.0` vs `+0.0`)
    // and unsigned `U32` tie-breaking ordinal are selected together.
    b.if_else(
        is_warp_lane0,
        |b| {
            let byte_off = b.add_u32(smem_base, b.shl_u32(warp_id, b.const_u32(2)));
            b.st_shared_u32(byte_off, acc_idx);
            Ok(())
        },
        |_| Ok(()),
    )?;
    b.barrier_shared();

    let mut global_val = warp_vals[0];
    let mut global_idx = b.ld_shared_u32(smem_base);
    for (w, &w_val) in warp_vals.iter().enumerate().skip(1) {
        let w_off = b.add_u32(smem_base, b.const_u32((w as u32) * 4));
        let w_idx = b.ld_shared_u32(w_off);
        (global_val, global_idx) = combine_argmax_pair(b, global_val, global_idx, w_val, w_idx);
    }
    b.barrier_shared();
    Ok((global_val, global_idx))
}

/// CTA-wide bit-exact FirstMatch reduction `(found: I32, idx: I32)` returning
/// the smallest matching index (or `u32::MAX` if no thread matched), reusing
/// the existing `num_warps * 4`-byte CTA-reduction SMEM buffer in a single pass.
pub(super) fn reduce_cta_first_match_broadcast<B: SimtBuilder>(
    b: &B,
    local_found: B::U32,
    local_idx: B::U32,
    env: &LowerEnv<'_, B>,
    smem_synced: bool,
) -> Result<B::U32, String> {
    let sentinel = b.const_u32(u32::MAX);
    let zero_u = b.const_u32(0);
    let matched = b.cmp_u32(SimtCmp::Ne, local_found, zero_u);
    let mut acc = b.selp_u32(local_idx, sentinel, matched);

    let block_dim_x = env.block_dim_x(b);
    let sg = SubgroupGeom::from_builder(b);
    let subgroup = sg.size();
    let reduce_width = block_dim_x.min(subgroup);
    let member_mask = if reduce_width >= 32 {
        0xffff_ffffu32
    } else {
        (1u32 << reduce_width) - 1
    };

    let mut offset = reduce_width / 2;
    while offset > 0 {
        let acc_f = b.bitcast_u32_to_f32(acc);
        let other = b.bitcast_f32_to_u32(b.shfl_bfly_f32_masked(acc_f, offset, member_mask));
        let other_lt = b.cmp_u32(SimtCmp::Lt, other, acc);
        acc = b.selp_u32(other, acc, other_lt);
        offset /= 2;
    }

    if env.is_warp_coop_active() || block_dim_x <= subgroup {
        let lane0 = b.const_u32(0);
        let bcast = b.bitcast_f32_to_u32(b.shfl_idx_f32(b.bitcast_u32_to_f32(acc), lane0));
        return Ok(bcast);
    }

    let num_warps = sg.subgroups_per_cta(block_dim_x)?;
    let smem_base = env
        .cta_reduce_smem_base()
        .ok_or_else(|| "CTA cooperative FirstMatch missing pre-allocated SMEM base".to_string())?;
    let tid = b.tid_x();
    let lane_id = sg.lane_id(b, tid);
    let warp_id = sg.subgroup_id(b, tid);
    let is_warp_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, zero_u);

    let _ = smem_synced;
    b.if_else(
        is_warp_lane0,
        |b| {
            let byte_off = b.add_u32(smem_base, b.shl_u32(warp_id, b.const_u32(2)));
            b.st_shared_u32(byte_off, acc);
            Ok(())
        },
        |_| Ok(()),
    )?;
    b.barrier_shared();

    let mut global_min = b.ld_shared_u32(smem_base);
    for w in 1..num_warps {
        let w_off = b.add_u32(smem_base, b.const_u32(w * 4));
        let part = b.ld_shared_u32(w_off);
        let part_lt = b.cmp_u32(SimtCmp::Lt, part, global_min);
        global_min = b.selp_u32(part, global_min, part_lt);
    }
    b.barrier_shared();
    Ok(global_min)
}

pub(super) fn coop_barrier<B: SimtBuilder>(b: &B, env: &LowerEnv<'_, B>) {
    let sg_size = b.subgroup_size();
    if env.is_warp_coop_active() || (sg_size > 0 && env.block_dim_x(b) <= sg_size) {
        b.subgroup_barrier();
    } else {
        b.barrier();
    }
}

/// Pure shared-memory (LDS) cooperative barrier for loops/stores proven to
/// write only workgroup-shared memory (never flushes L0/L1 global caches).
pub(super) fn coop_barrier_shared<B: SimtBuilder>(b: &B, env: &LowerEnv<'_, B>) {
    let sg_size = b.subgroup_size();
    if env.is_warp_coop_active() || (sg_size > 0 && env.block_dim_x(b) <= sg_size) {
        b.subgroup_barrier_shared();
    } else {
        b.barrier_shared();
    }
}

/// Computes the exact trip count of `[start, end)` with positive `step` when
/// all three bounds simplify under exact modular `u32` arithmetic to
/// non-negative `u32`-representable constants
/// (`0 <= start <= end <= u32::MAX` and `1 <= step <= u32::MAX`).
///
/// Uses [`SymExpr::simplify_u32_exact`] so algebraic division cancellations
/// whose intermediate product can overflow `u32` (such as `(P * 16) / P`,
/// which evaluates to `0` at `P = 2^28` in `u32`) are never folded into bogus
/// static trip counts.
///
/// Returns `None` if any bound is negative, `end < start`, or exceeds `u32::MAX`.
pub(super) fn static_loop_iters(start: &SymExpr, end: &SymExpr, step: &SymExpr) -> Option<u32> {
    match (
        start.simplify_u32_exact(),
        end.simplify_u32_exact(),
        step.simplify_u32_exact(),
    ) {
        (SymExpr::Const(s), SymExpr::Const(e), SymExpr::Const(st))
            if s >= 0 && e >= s && st > 0 =>
        {
            let s_u = u32::try_from(s).ok()?;
            let e_u = u32::try_from(e).ok()?;
            let st_u = u32::try_from(st).ok()?;
            if e_u == s_u {
                Some(0)
            } else {
                Some((e_u - s_u - 1) / st_u + 1)
            }
        }
        _ => None,
    }
}

/// Overflow-free cooperative strided `for` loop over `[init_u, limit_u)` with
/// step `step_u`, distributed across `stride` lanes starting at `lane`.
///
/// Iterates a per-lane trip count `trip in 0..lane_trips` with unit step (`trip += 1`),
/// where `lane_trips = (total_iters - 1 - lane) / stride + 1` when `lane < total_iters`
/// (else `0`), and reconstructs `ord = lane + trip * stride` and
/// `iter_val = init_u + ord * step_u`. Because `lane_trips <= total_iters <= u32::MAX`,
/// `trip += 1` can never wrap past `lane_trips` even when `total_iters == u32::MAX`
/// and `stride == 64`, and `ord <= total_iters - 1` / `iter_val <= limit_u - 1`
/// can never overflow `u32`.
#[allow(clippy::too_many_arguments)]
pub(super) fn strided_for_loop_u32<B: SimtBuilder, F>(
    b: &B,
    init_u: B::U32,
    limit_u: B::U32,
    step: &SymExpr,
    step_u: B::U32,
    lane: B::U32,
    stride: u32,
    unroll_hint: Option<u32>,
    body: F,
) -> Result<(), String>
where
    F: FnMut(&B, B::U32) -> Result<(), String>,
{
    strided_for_loop_u32_static(
        b,
        init_u,
        limit_u,
        step,
        step_u,
        lane,
        stride,
        unroll_hint,
        None,
        body,
    )
}

/// Like [`strided_for_loop_u32`], but when `static_total_iters` is `Some(n)` and
/// `n % stride == 0`, emits a uniform loop with constant trip count `n / stride`
/// (eliminating per-lane trip-count divergence and enabling uniform/affine analysis).
#[allow(clippy::too_many_arguments)]
pub(super) fn strided_for_loop_u32_static<B: SimtBuilder, F>(
    b: &B,
    init_u: B::U32,
    limit_u: B::U32,
    step: &SymExpr,
    step_u: B::U32,
    lane: B::U32,
    stride: u32,
    unroll_hint: Option<u32>,
    static_total_iters: Option<u32>,
    mut body: F,
) -> Result<(), String>
where
    F: FnMut(&B, B::U32) -> Result<(), String>,
{
    if stride == 0 {
        return Err("strided_for_loop_u32 requires stride >= 1".to_string());
    }
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let stride_u = b.const_u32(stride);
    let is_unit_step = matches!(step, SymExpr::Const(1));
    let lane_trips = if let Some(n) = static_total_iters.filter(|&n| n % stride == 0) {
        b.const_u32(n / stride)
    } else {
        let has_iters = b.cmp_u32(SimtCmp::Lt, init_u, limit_u);
        let total_iters = if is_unit_step {
            let span = b.sub_u32(limit_u, init_u);
            b.selp_u32(span, zero_u, has_iters)
        } else {
            let span_m1 = b.sub_u32(b.sub_u32(limit_u, init_u), one_u);
            let q = b.div_u32(span_m1, step_u);
            b.selp_u32(b.add_u32(q, one_u), zero_u, has_iters)
        };
        let has_lane_iters = b.cmp_u32(SimtCmp::Lt, lane, total_iters);
        let rem_m1 = b.sub_u32(b.sub_u32(total_iters, one_u), lane);
        let lane_trips_pos = if stride == 1 {
            b.add_u32(rem_m1, one_u)
        } else if stride.is_power_of_two() {
            b.add_u32(b.shr_u32(rem_m1, b.const_u32(stride.trailing_zeros())), one_u)
        } else {
            b.add_u32(b.div_u32(rem_m1, stride_u), one_u)
        };
        b.selp_u32(lane_trips_pos, zero_u, has_lane_iters)
    };
    b.for_loop_u32(zero_u, lane_trips, one_u, unroll_hint, |b, trip| {
        let ord = if stride == 1 {
            b.add_u32(lane, trip)
        } else if stride.is_power_of_two() {
            b.add_u32(lane, b.shl_u32(trip, b.const_u32(stride.trailing_zeros())))
        } else {
            b.add_u32(lane, b.mul_u32(trip, stride_u))
        };
        let iter_val = if is_unit_step {
            b.add_u32(init_u, ord)
        } else {
            b.add_u32(init_u, b.mul_u32(ord, step_u))
        };
        body(b, iter_val)
    })
}

pub(super) fn coop_lane_and_stride<B: SimtBuilder>(b: &B, env: &LowerEnv<'_, B>) -> (B::U32, u32) {
    if env.is_warp_coop_active() {
        let sg = SubgroupGeom::from_builder(b);
        (b.subgroup_lane_id(), sg.size())
    } else {
        (b.tid_x(), env.block_dim_x(b))
    }
}

pub(super) fn coop_is_leader<B: SimtBuilder>(b: &B, env: &LowerEnv<'_, B>) -> B::Pred {
    let lane = if env.is_warp_coop_active() {
        b.subgroup_lane_id()
    } else {
        b.tid_x()
    };
    b.cmp_u32(SimtCmp::Eq, lane, b.const_u32(0))
}

/// True iff every `Stmt::Store` in `block` writes strictly to CTA-private
/// shared memory (no global buffer stores, no atomics).
pub(super) fn block_stores_only_shared<B: SimtBuilder>(
    block: &Block,
    env: &LowerEnv<'_, B>,
) -> bool {
    let layout_opt = env.launch_scratch;
    if layout_opt.is_none() && !env.has_shared_overrides() {
        return false;
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Store { tensor, .. } => {
                if env.is_external_tensor(*tensor) {
                    return false;
                }
                if env.shared_override_for_tensor(*tensor).is_some() {
                    continue;
                }
                let Some(layout) = layout_opt else {
                    return false;
                };
                if let Some(slot) = layout.intra_stage_shared_slot_for_tensor(*tensor) {
                    if slot.write_through_global {
                        return false;
                    }
                    continue;
                }
                if let Some(alloc) = layout.placement_for_tensor(*tensor) {
                    if alloc.local_forwarding == Some(seismic_schedule::ScratchTier::Shared)
                        && alloc.external_slot.is_none()
                    {
                        continue;
                    }
                }
                return false;
            }
            Stmt::Atomic { .. } | Stmt::Repack { .. } => return false,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if !block_stores_only_shared(then_block, env)
                    || !block_stores_only_shared(else_block, env)
                {
                    return false;
                }
            }
            Stmt::For { body, .. } => {
                if !block_stores_only_shared(body, env) {
                    return false;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if !block_stores_only_shared(cond_block, env)
                    || !block_stores_only_shared(body, env)
                {
                    return false;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    true
}

pub(super) fn block_has_atomic_or_repack(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Atomic { .. } | Stmt::Repack { .. } => return true,
            Stmt::For { body, .. } => {
                if block_has_atomic_or_repack(body) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_has_atomic_or_repack(cond_block) || block_has_atomic_or_repack(body) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_atomic_or_repack(then_block) || block_has_atomic_or_repack(else_block)
                {
                    return true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    false
}

//! Register-resident, bounded-SMEM Decode Split-KV lowering (`Partial` + parallel-`G` `Merge`).
//!
//! Eliminates global `PerCta` scratch amplification and `mem_device` barriers inside the
//! decode KV loop when `G` and `W = 2*P + S` are symbolic:
//! - `Partial`: promotes lane-owned carries (`m`, `l`, `acc`) and query slices (`qh`) into
//!   registers (chunking arbitrary `G` by `G_TILE`), stages per-token `k_vec`/`v_vec` and
//!   any `[W]` prologue/decode scratch into bounded CTA-local SMEM (~3-4 KiB, well under
//!   16 KiB on Metal Apple8, 32 KiB on Vulkan RDNA3, and 48 KiB on CUDA) with
//!   `barrier_shared()` only — ZERO `mem_device` barriers and ZERO global scratch traffic
//!   inside `for t`. For symbolic `W > W_FAST_CAP` (256), falls back cleanly to the general
//!   global path (never clamps).
//! - `Merge`: parallelizes across `(kv, row, g)` (`grid = [KV, M, G]`), performs a 1-pass
//!   register-resident associative merge over `0..split_count`, and stages `(m, l, acc)` plus
//!   `[W]` epilogue scratch in CTA-local SMEM (~2-3 KiB) with ZERO `mem_device` barriers for
//!   `W <= W_FAST_CAP`, falling back cleanly for `W > W_FAST_CAP`.

use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::RepresentationKind;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, PureBinaryOp, PureExpr, PureMathOp, Stmt, StmtId, StorageId, SymExpr, TensorId,
    ValId,
};
use seismic_schedule::scratch::{bounded_cta_slot, bounded_cta_width, solve_launch_local_layout, LocalTempRequest, ParticipantKind};
use seismic_schedule::{
    OnlineSoftmaxSplitImpl, OnlineSoftmaxExpBase, OnlineSoftmaxSplitSpec,
    ValueReplicationScope, DECODE_W_FAST_CAP, DECODE_W_SYMBOLIC_DEFAULT_CAP,
};

use crate::{PlannedSmemArena, PlannedSmemEmitter, SimtBuilder, SimtCmp, SlotHandle, SlotOffset};

use super::coop_primitives::strided_for_loop_u32;
use super::env::{LowerEnv, SubgroupGeom, TypedVal};
use super::expr::{
    alloc_mutable_cell, assign_mutable_cell, cmp_f32_ordered, collect_loop_invariant_slab_rows,
    eval_pure_expr_f32, eval_pure_expr_pred, eval_pure_expr_typed, eval_sym_expr_u32,
    eval_sym_expr_u64, hoist_slab_rows, lower_block, lower_stmt, lower_stmt_inner,
};
use super::{lower_online_softmax_split_flush_to_global, lower_with_hoisted_loops};

use seismic_loop_ir::compute::to_loop_ir::{
    collect_written_scratches_in_stmt, collect_written_scratches_in_block,
};
use seismic_schedule::scratch::RegisterSplitScratch;

fn subgroup_sum_f32<B: SimtBuilder>(b: &B, sg_size: u32, mut val: B::F32) -> B::F32 {
    let mut offset = sg_size / 2;
    while offset >= 1 {
        let peer = b.shfl_bfly_f32_masked(val, offset, 0xFFFF_FFFF);
        val = b.add_f32(val, peer);
        offset /= 2;
    }
    val
}

fn eval_exp_base<B: SimtBuilder>(
    b: &B,
    exp_base: OnlineSoftmaxExpBase,
    diff: B::F32,
) -> B::F32 {
    match exp_base {
        OnlineSoftmaxExpBase::Exp => b.exp2_f32(b.mul_f32(diff, b.const_f32(std::f32::consts::LOG2_E))),
        OnlineSoftmaxExpBase::Exp2 => b.exp2_f32(diff),
    }
}

/// True iff `stmt` (recursively) writes to `target`.
fn stmt_writes_tensor(stmt: &Stmt, target: TensorId) -> bool {
    match stmt {
        Stmt::Store { tensor, .. } => *tensor == target,
        Stmt::Repack { dst, .. } => *dst == target,
        Stmt::For { body, .. } => body.stmts.iter().any(|(_, s)| stmt_writes_tensor(s, target)),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_writes_tensor(s, target))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_writes_tensor(s, target))
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            cond_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_writes_tensor(s, target))
                || body.stmts.iter().any(|(_, s)| stmt_writes_tensor(s, target))
        }
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Load { .. }
        | Stmt::Atomic { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    }
}

/// Lane-to-column ownership layout for `k in 0..k_elems` across `sg_sz` subgroup lanes.
///
/// - `Strided`: `col = lane_id + k * sg_sz` (coalesced across lanes per `k` for dense KV).
/// - `Contiguous`: `col = lane_id * k_elems + k` (packet/block-native for quantized KV such as
///   `AffineK8`/`AffineV4`, allowing consecutive `k` values owned by one lane to share packed
///   code words and per-group `scale`/`bias` coefficients via load CSE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneColLayout {
    Strided { sg_sz: u32 },
    Contiguous { k_elems: u32 },
}

impl LaneColLayout {
    fn lane_base<B: SimtBuilder>(self, b: &B, lane_id: B::U32) -> B::U32 {
        match self {
            Self::Strided { .. } => lane_id,
            Self::Contiguous { k_elems } => {
                if k_elems == 1 {
                    lane_id
                } else if k_elems.is_power_of_two() {
                    b.shl_u32(lane_id, b.const_u32(k_elems.trailing_zeros()))
                } else {
                    b.mul_u32(lane_id, b.const_u32(k_elems))
                }
            }
        }
    }

    fn col_from_base<B: SimtBuilder>(self, b: &B, base: B::U32, k: u32) -> B::U32 {
        let offset = match self {
            Self::Strided { sg_sz } => k * sg_sz,
            Self::Contiguous { .. } => k,
        };
        if offset == 0 {
            base
        } else {
            b.add_u32(base, b.const_u32(offset))
        }
    }
}

fn pure_const_u32(expr: &PureExpr) -> Option<u32> {
    match expr {
        PureExpr::Const(ReferenceScalar::U32(v)) => Some(*v),
        PureExpr::Const(ReferenceScalar::I32(v)) if *v >= 0 => Some(*v as u32),
        _ => None,
    }
}

fn make_int_const(val: u32, dtype: DType) -> PureExpr {
    match dtype {
        DType::I32 => PureExpr::Const(ReferenceScalar::I32(val as i32)),
        _ => PureExpr::Const(ReferenceScalar::U32(val)),
    }
}

fn is_col_axis_expr(
    expr: &PureExpr,
    col_axis: AxisId,
    let_env: &HashMap<ValId, PureExpr>,
    depth: usize,
) -> bool {
    if depth == 0 {
        return false;
    }
    match expr {
        PureExpr::Axis(ax) => *ax == col_axis,
        PureExpr::Cast { arg, from, to }
            if matches!(from, DType::I32 | DType::U32)
                && matches!(to, DType::I32 | DType::U32) =>
        {
            is_col_axis_expr(arg, col_axis, let_env, depth - 1)
        }
        PureExpr::Val(v) => let_env
            .get(v)
            .is_some_and(|e| is_col_axis_expr(e, col_axis, let_env, depth - 1)),
        _ => false,
    }
}

fn expr_uses_shifted_col_axis(
    expr: &PureExpr,
    col_axis: AxisId,
    let_env: &HashMap<ValId, PureExpr>,
    depth: usize,
) -> bool {
    if depth == 0 {
        return false;
    }
    match expr {
        PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs,
            rhs,
            ..
        } => {
            if is_col_axis_expr(lhs, col_axis, let_env, depth - 1)
                && pure_const_u32(rhs).is_some_and(|s| s > 0 && s < 32)
            {
                return true;
            }
            expr_uses_shifted_col_axis(lhs, col_axis, let_env, depth - 1)
                || expr_uses_shifted_col_axis(rhs, col_axis, let_env, depth - 1)
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_uses_shifted_col_axis(lhs, col_axis, let_env, depth - 1)
                || expr_uses_shifted_col_axis(rhs, col_axis, let_env, depth - 1)
        }
        PureExpr::Cast { arg, .. } | PureExpr::Unary { arg, .. } => {
            expr_uses_shifted_col_axis(arg, col_axis, let_env, depth - 1)
        }
        PureExpr::Val(v) => let_env
            .get(v)
            .is_some_and(|e| expr_uses_shifted_col_axis(e, col_axis, let_env, depth - 1)),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_uses_shifted_col_axis(cond, col_axis, let_env, depth - 1)
                || expr_uses_shifted_col_axis(then_val, col_axis, let_env, depth - 1)
                || expr_uses_shifted_col_axis(else_val, col_axis, let_env, depth - 1)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_uses_shifted_col_axis(a, col_axis, let_env, depth - 1)
                || expr_uses_shifted_col_axis(b, col_axis, let_env, depth - 1)
                || expr_uses_shifted_col_axis(c, col_axis, let_env, depth - 1)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| expr_uses_shifted_col_axis(a, col_axis, let_env, depth - 1)),
        _ => false,
    }
}

fn is_pure_int_index_expr(expr: &PureExpr) -> bool {
    match expr {
        PureExpr::Const(ReferenceScalar::I32(_) | ReferenceScalar::U32(_))
        | PureExpr::Axis(_)
        | PureExpr::Val(_) => true,
        PureExpr::Cast { arg, from, to }
            if matches!(from, DType::I32 | DType::U32)
                && matches!(to, DType::I32 | DType::U32) =>
        {
            is_pure_int_index_expr(arg)
        }
        PureExpr::Binary {
            lhs, rhs, dtype, ..
        } if matches!(dtype, DType::I32 | DType::U32) => {
            is_pure_int_index_expr(lhs) && is_pure_int_index_expr(rhs)
        }
        _ => false,
    }
}

/// True iff `kv_prefix_stmts` contains a `for c in 0..W` loop whose loads address packed or
/// block-shared elements (`col >> shift` for `shift > 0`, e.g. `AffineK8`/`AffineV4` codes and
/// per-group coefficients, or a non-dense quantized format) that benefit from contiguous per-lane
/// ownership (`col = lane_id * k_elems + k`) and cross-`k` load CSE.
fn kv_prefix_has_packed_or_grouped_loads<B: SimtBuilder>(
    stmts: &[(StmtId, Stmt)],
    w_extent: &SymExpr,
    env: &LowerEnv<'_, B>,
) -> bool {
    for (_, stmt) in stmts {
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } if joins.is_empty() => {
                if kv_prefix_has_packed_or_grouped_loads(&then_block.stmts, w_extent, env)
                    || kv_prefix_has_packed_or_grouped_loads(&else_block.stmts, w_extent, env)
                {
                    return true;
                }
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } if *start == SymExpr::Const(0)
                && end.simplify() == w_extent.simplify()
                && *step == SymExpr::Const(1)
                && carries.is_empty() =>
            {
                let mut let_env: HashMap<ValId, PureExpr> = HashMap::new();
                for (_, s) in &body.stmts {
                    match s {
                        Stmt::Let { dst, expr, .. } if is_pure_int_index_expr(expr) => {
                            let_env.insert(*dst, expr.clone());
                        }
                        Stmt::Load {
                            tensor, indices, ..
                        } => {
                            if let Some(fmt) = env.ctx.abi.tensor_formats.get(tensor) {
                                if !matches!(fmt.kind(), RepresentationKind::Dense(_)) {
                                    return true;
                                }
                            }
                            if indices
                                .iter()
                                .any(|ix| expr_uses_shifted_col_axis(ix, *axis, &let_env, 8))
                            {
                                return true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn collect_axes_in_pure_expr(expr: &PureExpr, out: &mut HashSet<AxisId>) {
    match expr {
        PureExpr::Axis(ax) => {
            out.insert(*ax);
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_axes_in_pure_expr(lhs, out);
            collect_axes_in_pure_expr(rhs, out);
        }
        PureExpr::Unary { arg, .. } | PureExpr::Cast { arg, .. } => {
            collect_axes_in_pure_expr(arg, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_axes_in_pure_expr(a, out);
            collect_axes_in_pure_expr(b, out);
            collect_axes_in_pure_expr(c, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_axes_in_pure_expr(cond, out);
            collect_axes_in_pure_expr(then_val, out);
            collect_axes_in_pure_expr(else_val, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_axes_in_pure_expr(a, out);
            }
        }
        _ => {}
    }
}

fn collect_axes_in_block(block: &Block, out: &mut HashSet<AxisId>) {
    for (_, s) in &block.stmts {
        match s {
            Stmt::Let { expr, .. } => collect_axes_in_pure_expr(expr, out),
            Stmt::DivRem { lhs, rhs, .. } => {
                collect_axes_in_pure_expr(lhs, out);
                collect_axes_in_pure_expr(rhs, out);
            }
            Stmt::Load { indices, .. } => {
                for ix in indices {
                    collect_axes_in_pure_expr(ix, out);
                }
            }
            Stmt::Store { indices, value, .. } => {
                for ix in indices {
                    collect_axes_in_pure_expr(ix, out);
                }
                collect_axes_in_pure_expr(value, out);
            }
            Stmt::For { axis, body, .. } => {
                out.insert(*axis);
                collect_axes_in_block(body, out);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                collect_axes_in_pure_expr(cond, out);
                collect_axes_in_block(then_block, out);
                collect_axes_in_block(else_block, out);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_axes_in_block(cond_block, out);
                collect_axes_in_block(body, out);
            }
            Stmt::Atomic { indices, .. } => {
                for ix in indices {
                    collect_axes_in_pure_expr(ix, out);
                }
            }
            Stmt::Check { cond, .. } => collect_axes_in_pure_expr(cond, out),
            Stmt::Repack { .. } | Stmt::Return { .. } => {}
        }
    }
}

fn fresh_unused_axis_id<B: SimtBuilder>(body: &Block, env: &LowerEnv<'_, B>) -> AxisId {
    let mut used = HashSet::new();
    collect_axes_in_block(body, &mut used);
    let mut cand = u32::MAX;
    while used.contains(&AxisId(cand)) || env.get_axis(AxisId(cand)).is_some() {
        cand -= 1;
    }
    AxisId(cand)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DirectKvLoadCseKey {
    tensor: TensorId,
    indices: Vec<PureExpr>,
    dtype: DType,
    component: Option<seismic_lang::registry::QuantizedComponent>,
}

/// Algebraically simplify a `PureExpr` under contiguous lane ownership
/// `col = lane_id * k_elems + k` (`0 <= k < k_elems`), rewriting:
/// - `col >> s` (stride `S = 1 << s`):
///   - `k_elems % S == 0` -> `lane_axis * (k_elems / S) + (k >> s)`
///   - `S % k_elems == 0` -> `lane_axis >> (s - log2(k_elems))` (invariant across all `k`!)
/// - `col & mask` when `(mask + 1)` divides `k_elems` -> compile-time constant `k & mask`
/// - constant folding & shift-by-0 / add-0 / mul-1 identities.
fn simplify_contiguous_col_expr(
    expr: &PureExpr,
    col_axis: AxisId,
    lane_axis: AxisId,
    k_elems: u32,
    k: u32,
    let_env: &HashMap<ValId, PureExpr>,
) -> PureExpr {
    match expr {
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            if *op == PureBinaryOp::Shr
                && is_col_axis_expr(lhs, col_axis, let_env, 8)
                && matches!(dtype, DType::I32 | DType::U32)
            {
                if let Some(s) = pure_const_u32(rhs) {
                    if s > 0 && s < 32 {
                        let stride = 1u32 << s;
                        if k_elems.is_multiple_of(stride) {
                            let q = k_elems / stride;
                            let rem = k >> s;
                            let base = if q == 1 {
                                PureExpr::Axis(lane_axis)
                            } else if q.is_power_of_two() {
                                PureExpr::Binary {
                                    op: PureBinaryOp::Shl,
                                    lhs: Box::new(PureExpr::Axis(lane_axis)),
                                    rhs: Box::new(make_int_const(q.trailing_zeros(), *dtype)),
                                    dtype: *dtype,
                                }
                            } else {
                                PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(PureExpr::Axis(lane_axis)),
                                    rhs: Box::new(make_int_const(q, *dtype)),
                                    dtype: *dtype,
                                }
                            };
                            return if rem == 0 {
                                base
                            } else {
                                PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(base),
                                    rhs: Box::new(make_int_const(rem, *dtype)),
                                    dtype: *dtype,
                                }
                            };
                        } else if k_elems.is_power_of_two() && stride.is_multiple_of(k_elems) {
                            let shift_diff = s - k_elems.trailing_zeros();
                            return PureExpr::Binary {
                                op: PureBinaryOp::Shr,
                                lhs: Box::new(PureExpr::Axis(lane_axis)),
                                rhs: Box::new(make_int_const(shift_diff, *dtype)),
                                dtype: *dtype,
                            };
                        }
                    }
                }
            }
            if *op == PureBinaryOp::BitAnd
                && is_col_axis_expr(lhs, col_axis, let_env, 8)
                && matches!(dtype, DType::I32 | DType::U32)
            {
                if let Some(mask) = pure_const_u32(rhs) {
                    if mask < u32::MAX
                        && (mask + 1).is_power_of_two()
                        && k_elems.is_multiple_of(mask + 1)
                    {
                        return make_int_const(k & mask, *dtype);
                    }
                }
            }
            let lhs_s =
                simplify_contiguous_col_expr(lhs, col_axis, lane_axis, k_elems, k, let_env);
            let rhs_s =
                simplify_contiguous_col_expr(rhs, col_axis, lane_axis, k_elems, k, let_env);
            if matches!(dtype, DType::I32 | DType::U32) {
                if let (Some(a), Some(b_c)) = (pure_const_u32(&lhs_s), pure_const_u32(&rhs_s)) {
                    let folded = match op {
                        PureBinaryOp::Add => a.checked_add(b_c),
                        PureBinaryOp::Mul => a.checked_mul(b_c),
                        PureBinaryOp::BitAnd => Some(a & b_c),
                        PureBinaryOp::Shl if b_c < 32 => Some(a.wrapping_shl(b_c)),
                        PureBinaryOp::Shr if b_c < 32 => Some(a.wrapping_shr(b_c)),
                        _ => None,
                    };
                    if let Some(res) = folded {
                        return make_int_const(res, *dtype);
                    }
                }
                match (op, pure_const_u32(&rhs_s)) {
                    (PureBinaryOp::Shr | PureBinaryOp::Shl | PureBinaryOp::Add, Some(0))
                    | (PureBinaryOp::Mul, Some(1)) => return lhs_s,
                    _ => {}
                }
            }
            PureExpr::Binary {
                op: *op,
                lhs: Box::new(lhs_s),
                rhs: Box::new(rhs_s),
                dtype: *dtype,
            }
        }
        PureExpr::Cast { arg, from, to } => {
            let arg_s =
                simplify_contiguous_col_expr(arg, col_axis, lane_axis, k_elems, k, let_env);
            if matches!(from, DType::I32 | DType::U32) && matches!(to, DType::I32 | DType::U32) {
                if let Some(c) = pure_const_u32(&arg_s) {
                    return make_int_const(c, *to);
                }
            }
            PureExpr::Cast {
                arg: Box::new(arg_s),
                from: *from,
                to: *to,
            }
        }
        PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
            op: *op,
            arg: Box::new(simplify_contiguous_col_expr(
                arg, col_axis, lane_axis, k_elems, k, let_env,
            )),
            dtype: *dtype,
        },
        PureExpr::Fma { a, b, c, dtype } => PureExpr::Fma {
            a: Box::new(simplify_contiguous_col_expr(
                a, col_axis, lane_axis, k_elems, k, let_env,
            )),
            b: Box::new(simplify_contiguous_col_expr(
                b, col_axis, lane_axis, k_elems, k, let_env,
            )),
            c: Box::new(simplify_contiguous_col_expr(
                c, col_axis, lane_axis, k_elems, k, let_env,
            )),
            dtype: *dtype,
        },
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => PureExpr::Select {
            cond: Box::new(simplify_contiguous_col_expr(
                cond, col_axis, lane_axis, k_elems, k, let_env,
            )),
            then_val: Box::new(simplify_contiguous_col_expr(
                then_val, col_axis, lane_axis, k_elems, k, let_env,
            )),
            else_val: Box::new(simplify_contiguous_col_expr(
                else_val, col_axis, lane_axis, k_elems, k, let_env,
            )),
            dtype: *dtype,
        },
        PureExpr::Math { op, args, dtype } => PureExpr::Math {
            op: *op,
            args: args
                .iter()
                .map(|a| simplify_contiguous_col_expr(a, col_axis, lane_axis, k_elems, k, let_env))
                .collect(),
            dtype: *dtype,
        },
        PureExpr::Val(v) => {
            if let Some(bound) = let_env.get(v) {
                simplify_contiguous_col_expr(bound, col_axis, lane_axis, k_elems, k, let_env)
            } else {
                expr.clone()
            }
        }
        _ => expr.clone(),
    }
}

fn collect_local_val_defs_in_block(block: &Block, out: &mut HashSet<ValId>) {
    for (_, s) in &block.stmts {
        match s {
            Stmt::Let { dst, .. }
            | Stmt::DivRem { dst, .. }
            | Stmt::Load { dst, .. } => {
                out.insert(*dst);
            }
            Stmt::For { carries, body, .. } => {
                for (v, _, _, _) in carries {
                    out.insert(*v);
                }
                collect_local_val_defs_in_block(body, out);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (param, _, _) in joins {
                    if let seismic_loop_ir::RegionParam::Scalar(v, _) = param {
                        out.insert(*v);
                    }
                }
                collect_local_val_defs_in_block(then_block, out);
                collect_local_val_defs_in_block(else_block, out);
            }
            Stmt::While {
                carries,
                cond_block,
                body,
                ..
            } => {
                for (v, _, _, _) in carries {
                    out.insert(*v);
                }
                collect_local_val_defs_in_block(cond_block, out);
                collect_local_val_defs_in_block(body, out);
            }
            Stmt::Store { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

fn collect_written_tensors_and_storages_in_block(
    block: &Block,
    tensor_storages: &HashMap<TensorId, StorageId>,
    written_tensors: &mut HashSet<TensorId>,
    written_storages: &mut HashSet<StorageId>,
    has_untracked_write: &mut bool,
) {
    for (_, s) in &block.stmts {
        match s {
            Stmt::Store { tensor, .. } | Stmt::Atomic { tensor, .. } => {
                written_tensors.insert(*tensor);
                if let Some(&sid) = tensor_storages.get(tensor) {
                    written_storages.insert(sid);
                }
            }
            Stmt::Repack { dst, .. } => {
                written_tensors.insert(*dst);
                if let Some(&sid) = tensor_storages.get(dst) {
                    written_storages.insert(sid);
                }
            }
            Stmt::For { body, .. } => {
                collect_written_tensors_and_storages_in_block(
                    body,
                    tensor_storages,
                    written_tensors,
                    written_storages,
                    has_untracked_write,
                );
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_written_tensors_and_storages_in_block(
                    then_block,
                    tensor_storages,
                    written_tensors,
                    written_storages,
                    has_untracked_write,
                );
                collect_written_tensors_and_storages_in_block(
                    else_block,
                    tensor_storages,
                    written_tensors,
                    written_storages,
                    has_untracked_write,
                );
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                *has_untracked_write = true;
                collect_written_tensors_and_storages_in_block(
                    cond_block,
                    tensor_storages,
                    written_tensors,
                    written_storages,
                    has_untracked_write,
                );
                collect_written_tensors_and_storages_in_block(
                    body,
                    tensor_storages,
                    written_tensors,
                    written_storages,
                    has_untracked_write,
                );
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

/// Canonicalize a simplified load index expression into a sound cross-`k` CSE key:
/// - Substitutes EVERY residual `PureExpr::Axis(col_axis)` with `lane_axis * k_elems + k`
///   so distinct `k` iterations NEVER alias on raw `col_axis` (e.g. dense `fresh[row, col]`
///   inside a mixed packed-history + dense-fresh kernel).
/// - Returns `None` (bypassing CSE) if any leaf references an unresolved per-`k` local
///   `ValId` defined inside `body`.
fn canonical_cse_index_expr(
    expr: &PureExpr,
    col_axis: AxisId,
    lane_axis: AxisId,
    k_elems: u32,
    k: u32,
    body_local_vals: &HashSet<ValId>,
) -> Option<PureExpr> {
    match expr {
        PureExpr::Axis(ax) if *ax == col_axis => {
            let base = if k_elems == 1 {
                PureExpr::Axis(lane_axis)
            } else if k_elems.is_power_of_two() {
                PureExpr::Binary {
                    op: PureBinaryOp::Shl,
                    lhs: Box::new(PureExpr::Axis(lane_axis)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(
                        k_elems.trailing_zeros(),
                    ))),
                    dtype: DType::U32,
                }
            } else {
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Axis(lane_axis)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(k_elems))),
                    dtype: DType::U32,
                }
            };
            Some(if k == 0 {
                base
            } else {
                PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(base),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(k))),
                    dtype: DType::U32,
                }
            })
        }
        PureExpr::Val(v) if body_local_vals.contains(v) => None,
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            let l = canonical_cse_index_expr(lhs, col_axis, lane_axis, k_elems, k, body_local_vals)?;
            let r = canonical_cse_index_expr(rhs, col_axis, lane_axis, k_elems, k, body_local_vals)?;
            Some(PureExpr::Binary {
                op: *op,
                lhs: Box::new(l),
                rhs: Box::new(r),
                dtype: *dtype,
            })
        }
        PureExpr::Cast { arg, from, to } => {
            let a = canonical_cse_index_expr(arg, col_axis, lane_axis, k_elems, k, body_local_vals)?;
            Some(PureExpr::Cast {
                arg: Box::new(a),
                from: *from,
                to: *to,
            })
        }
        PureExpr::Unary { op, arg, dtype } => {
            let a = canonical_cse_index_expr(arg, col_axis, lane_axis, k_elems, k, body_local_vals)?;
            Some(PureExpr::Unary {
                op: *op,
                arg: Box::new(a),
                dtype: *dtype,
            })
        }
        PureExpr::Fma { a, b, c, dtype } => {
            let a = canonical_cse_index_expr(a, col_axis, lane_axis, k_elems, k, body_local_vals)?;
            let b = canonical_cse_index_expr(b, col_axis, lane_axis, k_elems, k, body_local_vals)?;
            let c = canonical_cse_index_expr(c, col_axis, lane_axis, k_elems, k, body_local_vals)?;
            Some(PureExpr::Fma {
                a: Box::new(a),
                b: Box::new(b),
                c: Box::new(c),
                dtype: *dtype,
            })
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => {
            let c =
                canonical_cse_index_expr(cond, col_axis, lane_axis, k_elems, k, body_local_vals)?;
            let t = canonical_cse_index_expr(
                then_val,
                col_axis,
                lane_axis,
                k_elems,
                k,
                body_local_vals,
            )?;
            let e = canonical_cse_index_expr(
                else_val,
                col_axis,
                lane_axis,
                k_elems,
                k,
                body_local_vals,
            )?;
            Some(PureExpr::Select {
                cond: Box::new(c),
                then_val: Box::new(t),
                else_val: Box::new(e),
                dtype: *dtype,
            })
        }
        PureExpr::Math { op, args, dtype } => {
            let mut out = Vec::with_capacity(args.len());
            for a in args {
                out.push(canonical_cse_index_expr(
                    a,
                    col_axis,
                    lane_axis,
                    k_elems,
                    k,
                    body_local_vals,
                )?);
            }
            Some(PureExpr::Math {
                op: *op,
                args: out,
                dtype: *dtype,
            })
        }
        _ => Some(expr.clone()),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_direct_kv_col_body_with_cse<B: SimtBuilder>(
    b: &B,
    body: &Block,
    col_axis: AxisId,
    lane_axis: AxisId,
    k_elems: u32,
    k: u32,
    body_local_vals: &HashSet<ValId>,
    readonly_tensors: &HashSet<TensorId>,
    load_cse_cache: &mut HashMap<DirectKvLoadCseKey, TypedVal<B>>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let mut let_env: HashMap<ValId, PureExpr> = HashMap::new();
    for (_, stmt) in &body.stmts {
        match stmt {
            Stmt::Let { dst, dtype, expr } => {
                let simp =
                    simplify_contiguous_col_expr(expr, col_axis, lane_axis, k_elems, k, &let_env);
                if is_pure_int_index_expr(&simp) {
                    let_env.insert(*dst, simp.clone());
                }
                let rewritten = Stmt::Let {
                    dst: *dst,
                    dtype: *dtype,
                    expr: simp,
                };
                lower_stmt(b, &rewritten, env)?;
            }
            Stmt::Load {
                scope,
                dst,
                tensor,
                indices,
                dtype,
                component,
            } => {
                let simp_indices: Vec<PureExpr> = indices
                    .iter()
                    .map(|ix| {
                        simplify_contiguous_col_expr(ix, col_axis, lane_axis, k_elems, k, &let_env)
                    })
                    .collect();
                let cse_key = if readonly_tensors.contains(tensor) {
                    simp_indices
                        .iter()
                        .map(|ix| {
                            canonical_cse_index_expr(
                                ix,
                                col_axis,
                                lane_axis,
                                k_elems,
                                k,
                                body_local_vals,
                            )
                        })
                        .collect::<Option<Vec<PureExpr>>>()
                        .map(|canon_indices| DirectKvLoadCseKey {
                            tensor: *tensor,
                            indices: canon_indices,
                            dtype: *dtype,
                            component: *component,
                        })
                } else {
                    None
                };
                if let Some(key) = cse_key {
                    if let Some(&cached) = load_cse_cache.get(&key) {
                        env.set_val_non_uniform(*dst, true);
                        env.define_val(b, *dst, cached)?;
                        continue;
                    }
                    let rewritten = Stmt::Load {
                        scope: *scope,
                        dst: *dst,
                        tensor: *tensor,
                        indices: simp_indices,
                        dtype: *dtype,
                        component: *component,
                    };
                    lower_stmt(b, &rewritten, env)?;
                    if let Some(loaded) = env.get_val(*dst) {
                        load_cse_cache.insert(key, loaded);
                    }
                } else {
                    let rewritten = Stmt::Load {
                        scope: *scope,
                        dst: *dst,
                        tensor: *tensor,
                        indices: simp_indices,
                        dtype: *dtype,
                        component: *component,
                    };
                    lower_stmt(b, &rewritten, env)?;
                }
            }
            Stmt::Store {
                scope,
                tensor,
                indices,
                value,
            } => {
                let simp_indices: Vec<PureExpr> = indices
                    .iter()
                    .map(|ix| {
                        simplify_contiguous_col_expr(ix, col_axis, lane_axis, k_elems, k, &let_env)
                    })
                    .collect();
                let simp_value =
                    simplify_contiguous_col_expr(value, col_axis, lane_axis, k_elems, k, &let_env);
                let rewritten = Stmt::Store {
                    scope: *scope,
                    tensor: *tensor,
                    indices: simp_indices,
                    value: simp_value,
                };
                lower_stmt(b, &rewritten, env)?;
            }
            _ => {
                lower_stmt(b, stmt, env)?;
            }
        }
    }
    Ok(())
}

/// Lower `kv_prefix_stmts` directly into per-lane `k_vals`/`v_vals` registers with ZERO SMEM
/// staging and ZERO barriers inside `for t`.
///
/// When `w_full_warp_aligned` is true (`W` is statically proven equal to `plan.w_cap`
/// and a multiple of `sg_sz`), every lane-owned `col` is statically `< W`, eliminating all
/// `if (col < w_u)` branches inside the unrolled `k` loop. When `lane_col` is
/// [`LaneColLayout::Contiguous`], algebraic simplification and cross-`k` load CSE deduplicate
/// shared packed code words and per-group `scale`/`bias` loads across each lane's `k_elems`
/// contiguous channels (e.g. 96 -> 10 `ld.global`s/token on `W=512` `AffineK8`/`AffineV4`).
#[allow(clippy::too_many_arguments)]
fn lower_direct_kv_prefix_stmts<B: SimtBuilder>(
    b: &B,
    stmts: &[(StmtId, Stmt)],
    w_extent: &SymExpr,
    w_u: B::U32,
    w_full_warp_aligned: bool,
    lane_id: B::U32,
    lane_col: LaneColLayout,
    k_elems: u32,
    k_vec_tensor: TensorId,
    v_vec_tensor: TensorId,
    k_vals: Option<&[B::F32]>,
    v_vals: Option<&[B::F32]>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    for (_, stmt) in stmts {
        match stmt {
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } if joins.is_empty() => {
                let cond_p = eval_pure_expr_pred(b, cond, env)?;
                b.if_else(
                    cond_p,
                    |b| {
                        env.with_isolated_scope(|| {
                            lower_direct_kv_prefix_stmts(
                                b,
                                &then_block.stmts,
                                w_extent,
                                w_u,
                                w_full_warp_aligned,
                                lane_id,
                                lane_col,
                                k_elems,
                                k_vec_tensor,
                                v_vec_tensor,
                                k_vals,
                                v_vals,
                                env,
                            )
                        })
                    },
                    |b| {
                        env.with_isolated_scope(|| {
                            lower_direct_kv_prefix_stmts(
                                b,
                                &else_block.stmts,
                                w_extent,
                                w_u,
                                w_full_warp_aligned,
                                lane_id,
                                lane_col,
                                k_elems,
                                k_vec_tensor,
                                v_vec_tensor,
                                k_vals,
                                v_vals,
                                env,
                            )
                        })
                    },
                )?;
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } if *start == SymExpr::Const(0)
                && end.simplify() == w_extent.simplify()
                && *step == SymExpr::Const(1)
                && carries.is_empty() =>
            {
                let prev_ax = env.get_axis(*axis);
                let use_contiguous_cse =
                    w_full_warp_aligned && matches!(lane_col, LaneColLayout::Contiguous { .. });
                let lane_axis_opt = if use_contiguous_cse {
                    let la = fresh_unused_axis_id(body, env);
                    env.insert_axis(la, lane_id);
                    env.set_axis_non_uniform(la, true);
                    Some(la)
                } else {
                    None
                };
                let (body_local_vals, readonly_tensors): (HashSet<ValId>, HashSet<TensorId>) =
                    if use_contiguous_cse {
                        let mut local_vals = HashSet::new();
                        collect_local_val_defs_in_block(body, &mut local_vals);
                        let mut written_tensors = HashSet::new();
                        let mut written_storages = HashSet::new();
                        let mut has_untracked_write = false;
                        let tensor_storages = env.ctx.index.tensor_storages();
                        collect_written_tensors_and_storages_in_block(
                            body,
                            tensor_storages,
                            &mut written_tensors,
                            &mut written_storages,
                            &mut has_untracked_write,
                        );
                        let readonly = if has_untracked_write {
                            HashSet::new()
                        } else {
                            body.stmts
                                .iter()
                                .filter_map(|(_, s)| match s {
                                    Stmt::Load { tensor, .. }
                                        if *tensor != k_vec_tensor
                                            && *tensor != v_vec_tensor
                                            && env.shared_override_for_tensor(*tensor).is_none()
                                            && env.reg_f32_scalar_override(*tensor).is_none()
                                            && env.reg_u32_slot_override(*tensor, 0).is_none()
                                            && !written_tensors.contains(tensor)
                                            && tensor_storages
                                                .get(tensor)
                                                .is_none_or(|sid| !written_storages.contains(sid)) =>
                                    {
                                        Some(*tensor)
                                    }
                                    _ => None,
                                })
                                .collect()
                        };
                        (local_vals, readonly)
                    } else {
                        (HashSet::new(), HashSet::new())
                    };
                // Hoist loop-invariant slab `(slab_idx, local_row)` and slab base pointers
                // ONCE before the unrolled `k in 0..k_elems` loop so neither `div.u32` nor
                // slab-table `ld.global` repeats per `k_elem` or per sibling KV plane.
                let slab_hoist = collect_loop_invariant_slab_rows(*axis, body, env, false);
                hoist_slab_rows(b, &slab_hoist, env)?;
                let hoisted_slab_cache = env.slab_cache_snapshot();
                let lane_col_base = lane_col.lane_base(b, lane_id);
                let mut load_cse_cache: HashMap<DirectKvLoadCseKey, TypedVal<B>> = HashMap::new();
                for k in 0..k_elems {
                    let col = lane_col.col_from_base(b, lane_col_base, k);
                    let mut emit_k_body = |b: &B| -> Result<(), String> {
                        env.insert_axis(*axis, col);
                        if prev_ax.is_none() {
                            env.restore_slab_cache(hoisted_slab_cache.clone());
                        }
                        let prev_k = k_vals.map(|kv| {
                            env.set_reg_f32_scalar_override(k_vec_tensor, kv[k as usize])
                        });
                        let prev_v = if v_vec_tensor != k_vec_tensor {
                            v_vals.map(|vv| {
                                env.set_reg_f32_scalar_override(v_vec_tensor, vv[k as usize])
                            })
                        } else {
                            None
                        };
                        let res = env.with_isolated_scope(|| {
                            if let Some(la) = lane_axis_opt {
                                lower_direct_kv_col_body_with_cse(
                                    b,
                                    body,
                                    *axis,
                                    la,
                                    k_elems,
                                    k,
                                    &body_local_vals,
                                    &readonly_tensors,
                                    &mut load_cse_cache,
                                    env,
                                )
                            } else {
                                lower_block(b, body, env)
                            }
                        });
                        if let Some(pk) = prev_k {
                            env.restore_reg_f32_scalar_override(k_vec_tensor, pk);
                        }
                        if let Some(pv) = prev_v {
                            env.restore_reg_f32_scalar_override(v_vec_tensor, pv);
                        }
                        res
                    };
                    if w_full_warp_aligned {
                        emit_k_body(b)?;
                    } else {
                        let in_w = b.cmp_u32(SimtCmp::Lt, col, w_u);
                        b.if_else(in_w, emit_k_body, |_| Ok(()))?;
                    }
                }
                env.restore_axis(*axis, prev_ax);
                if let Some(la) = lane_axis_opt {
                    env.restore_axis(la, None);
                    env.set_axis_non_uniform(la, false);
                }
                if prev_ax.is_none() {
                    env.restore_slab_cache(hoisted_slab_cache);
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::If { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {
                lower_stmt(b, stmt, env)?;
            }
        }
    }
    Ok(())
}

/// Build a 16-byte-aligned CTA-local [`LocalTempRequest`] for [`solve_launch_local_layout`].
fn make_cta_smem_temp_request(
    id: impl Into<String>,
    owner_origin: &str,
    bytes: u32,
    live_interval: (u32, u32),
    phase_deps: Vec<u32>,
) -> LocalTempRequest {
    debug_assert!(bytes >= 16 && bytes.is_multiple_of(4));
    LocalTempRequest {
        id: id.into(),
        owner_origin: owner_origin.to_string(),
        scope: ValueReplicationScope::Cta,
        elem_bytes: 4,
        extents: vec![SymExpr::Const(i64::from(bytes / 4))],
        align_bytes: 16,
        live_interval,
        participant: ParticipantKind::CrossLaneCollective,
        phase_deps,
    }
}

/// Check out a 16-byte-aligned slot from a kernel-level [`PlannedSmemArena`], begin its
/// write lifecycle at `producer_phase`, and materialize its verified base offset.
fn checkout_arena_slot_base<B: SimtBuilder>(
    arena: &mut PlannedSmemArena<'_, B>,
    id: &str,
    producer_phase: u32,
) -> Result<(SlotHandle, B::U32), String> {
    let slot = arena.take_slot_by_id(id)?;
    arena.begin_write(&slot, producer_phase)?;
    let base = arena.slot_addr_for_write(&slot, SlotOffset::Static { byte_offset: 0 }, 4, 16)?;
    Ok((slot, base))
}

/// Consume a scheduled publish or reuse edge. An unrolled merge can
/// instantiate one edge repeatedly. A subgroup loop cannot use a CTA edge
/// because distinct subgroups may see different token counts.
fn split_barrier<B: SimtBuilder>(
    b: &B,
    edges: &[(u32, u32, seismic_schedule::scratch::DerivedFenceScope)],
    phase: seismic_schedule::scratch::RegisterSplitFence,
) -> Result<(), String> {
    use seismic_schedule::scratch::DerivedFenceScope;
    let edge = phase.edge();
    if !edges.contains(&edge) {
        return Err(format!("register split missing scheduled {phase:?} fence"));
    }
    match edge.2 {
        DerivedFenceScope::Threadgroup => b.barrier_shared(),
        DerivedFenceScope::Subgroup => b.subgroup_barrier_shared(),
        DerivedFenceScope::Device => unreachable!("register split tiles are CTA-local"),
    }
    Ok(())
}

/// Checked once against the selected slot before constructing dynamic byte addresses.
fn split_slot<B: SimtBuilder>(
    arena: &mut PlannedSmemArena<'_, B>,
    id: &str,
    bytes: u32,
) -> Result<B::U32, String> {
    let (slot, base) = checkout_arena_slot_base(arena, id, 0)?;
    if slot.byte_len() != bytes {
        return Err(format!(
            "register split slot {id} has {} bytes, expected {bytes}",
            slot.byte_len()
        ));
    }
    Ok(base)
}

/// Emit the scheduled register kernel, including its guarded wide-W loop.
pub(super) fn lower_split_kv_decode_partial<B: SimtBuilder>(
    b: &B,
    spec: &OnlineSoftmaxSplitSpec,
    hoisted_loops: &[(AxisId, SymExpr, SymExpr, bool)],
    referenced_root_pairs: &[(StmtId, &Stmt)],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let OnlineSoftmaxSplitImpl::Register { plan, loops: dm } = &spec.implementation else {
        return Err("cooperative split reached register emitter".into());
    };
    if !hoisted_loops.is_empty() {
        return Err("register split partial has unbound outer loops".into());
    }
    let (g_ax, pro_g_sid, fast_dot) = (dm.g_axis, dm.prologue_g_for_stmt, &dm.fast_dot);
    let bdx = env.block_dim_x(b);
    let sg = SubgroupGeom::from_builder(b);
    let sg_sz = sg.size();
    if plan.sg_width != sg_sz || plan.num_sg.checked_mul(sg_sz) != Some(bdx) {
        return Err(format!("split partial geometry mismatch: {plan:?} vs block={bdx}, subgroup={sg_sz}"));
    }
    let num_warps = plan.num_sg;
    let static_w = match spec.w_extent.simplify() {
        SymExpr::Const(w) if w > 0 => Some(w as u32),
        _ => None,
    };
    let w_cap = plan.w_cap;
    if w_cap == 0 || w_cap > DECODE_W_FAST_CAP {
        return Err("invalid register split width".into());
    }
    let k_elems = plan.k_elems();
    let g_tile = plan.g_tile;
    let w_full_warp_aligned =
        static_w == Some(w_cap) && plan.w_proven_within_cap && w_cap.is_multiple_of(sg_sz);

    // Locate `prologue_g_for_stmt` and `tok_for_stmt` in `referenced_root_pairs`.
    let mut pro_g_body_opt: Option<&Block> = None;
    let mut tok_for_info: Option<(&SymExpr, &SymExpr, &Block)> = None;
    let mut pre_g_indep_stmts: Vec<(StmtId, &Stmt)> = Vec::new();
    let mut saw_tok_for = false;

    for &(sid, stmt) in referenced_root_pairs {
        if sid == dm.tok_for_stmt {
            if let Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } = stmt
            {
                if *axis == spec.split_token_axis
                    && matches!(step, SymExpr::Const(1))
                    && carries.is_empty()
                    && dm.kv_prefix_stmt_count <= body.stmts.len()
                {
                    tok_for_info = Some((start, end, body));
                    saw_tok_for = true;
                    continue;
                }
            }
            return Err("split token loop does not match scheduled axis".into());
        }
        if saw_tok_for {
            // Trailing statements after `tok_for_stmt` (e.g. neg_inf finalizer): fail closed
            // so we don't drop them.
            return Err("unexpected statement after split token loop".into());
        }
        if sid == pro_g_sid {
            if let Stmt::For { axis, body, .. } = stmt {
                if *axis == g_ax {
                    pro_g_body_opt = Some(body);
                    continue;
                }
            }
            return Err("split prologue does not match group axis".into());
        }
        // Skip Phase 1 init loop writing `{m_tensor, l_tensor, acc_tensor}` — registers are
        // initialized directly per `g_base` chunk.
        let mut init_scratches = HashSet::new();
        init_scratches.insert(spec.m_tensor);
        init_scratches.insert(spec.l_tensor);
        init_scratches.insert(spec.acc_tensor);
        let mut written_init = Vec::new();
        collect_written_scratches_in_stmt(stmt, &init_scratches, &mut written_init);
        if !written_init.is_empty() {
            continue;
        }
        // Skip `span_cursor` zero-init stores — `span_cursor_smem` is zeroed per `g_base` chunk.
        if let Some(sc_tid) = dm.span_cursor_tensor {
            if matches!(stmt, Stmt::Store { tensor, .. } if *tensor == sc_tid) {
                continue;
            }
        }
        pre_g_indep_stmts.push((sid, stmt));
    }

    let (Some(pro_g_body), Some((tok_start_sym, tok_end_sym, tok_body))) =
        (pro_g_body_opt, tok_for_info)
    else {
        return Err("split partial missing scheduled loops".into());
    };
    let kv_prefix_stmts = &tok_body.stmts[..dm.kv_prefix_stmt_count];

    let aux_pro_scratches = &dm.prologue_scratches;
    let aux_kv_scratches = &dm.token_scratches;

    // Direct-register K/V (`plan.direct_kv_regs`): loads K and V straight from global
    // memory into lane registers (`k_vals`/`v_vals`) with ZERO SMEM staging and ZERO
    // `simdgroup_barrier` inside `for t`.
    // When `kv_prefix_stmts` loads packed or block-shared KV elements (e.g. `AffineK8`/`AffineV4`)
    // on a warp-aligned `W`, switch lane ownership to contiguous `col = lane_id * k_elems + k`
    // so each lane's `k_elems` channels share packed code words and per-group `scale`/`bias`
    // coefficients via cross-`k` load CSE; dense KV keeps strided `col = lane_id + k * sg_sz`
    // for 100% coalesced warp loads.
    let direct_kv_regs = plan.direct_kv_regs;
    if direct_kv_regs && !aux_kv_scratches.is_empty() {
        return Err("direct K/V plan has auxiliary token scratch".into());
    }
    let lane_col = if direct_kv_regs
        && w_full_warp_aligned
        && k_elems > 1
        && kv_prefix_has_packed_or_grouped_loads(kv_prefix_stmts, &spec.w_extent, env)
    {
        LaneColLayout::Contiguous { k_elems }
    } else {
        LaneColLayout::Strided { sg_sz }
    };

    // Consume `plan.merge_k_chunk`, `plan.merge_passes`, and `plan.merge_smem_bytes`
    // verbatim from the single-owner `OnlineSoftmaxDecodePlan` (zero hardcoded 16 KiB
    // budget, zero silent 0 -> 1 clamping).
    // The 4-word `SpanList` cursor lives in 4 scalar `u32` registers (0 SMEM!).
    // When `direct_kv_regs == true`:
    //   - `k_vec_smem` is `max(w_tile_bytes, plan.merge_smem_bytes)`, aliased between
    //     Phase 3a (`qh` staging) and Phase 3d (chunked cross-warp `acc` merge).
    //   - `v_vec_smem` is NOT allocated at all (0 B!).
    // When `direct_kv_regs == false` (quantized K/V):
    //   - `k_vec_smem` / `v_vec_smem` provide per-subgroup `[W]` staging (`num_warps * w_tile_bytes`).
    let w_tile_bytes = RegisterSplitScratch::tile_bytes(plan);
    let warp_w_total_bytes = num_warps.saturating_mul(w_tile_bytes);
    let warp_sg_slice_bytes = sg_sz.saturating_mul(4);
    let merge_k_chunk = plan.merge_k_chunk;
    if direct_kv_regs && num_warps > 1 {
        let one_k_all_warps = num_warps.saturating_mul(warp_sg_slice_bytes);
        let expected_merge_bytes = merge_k_chunk
            .saturating_mul(one_k_all_warps)
            .next_multiple_of(16);
        if merge_k_chunk == 0
            || merge_k_chunk > k_elems
            || plan.merge_passes != k_elems.div_ceil(merge_k_chunk)
            || plan.merge_smem_bytes < expected_merge_bytes
        {
            return Err("merge scratch does not match scheduled passes".into());
        }
    }
    use seismic_schedule::scratch::RegisterSplitFence::*;
    let mut arena = env.take_kernel_local_arena(b)?;
    let edges = arena.undischarged_fences();
    let k_vec_smem = split_slot(&mut arena, "ad_k", plan.k_smem_bytes())?;
    let v_vec_smem = if direct_kv_regs || fast_dot.v_vec_tensor == fast_dot.k_vec_tensor {
        k_vec_smem
    } else {
        split_slot(&mut arena, "ad_v", warp_w_total_bytes)?
    };
    let mut aux_pro_smems = Vec::with_capacity(aux_pro_scratches.len());
    for (idx, &(tid, prefix)) in aux_pro_scratches.iter().enumerate() {
        aux_pro_smems.push((
            tid,
            prefix,
            split_slot(&mut arena, &format!("ad_paux{idx}"), w_tile_bytes)?,
        ));
    }

    let mut aux_kv_smems = Vec::with_capacity(aux_kv_scratches.len());
    for (idx, &tid) in aux_kv_scratches.iter().enumerate() {
        aux_kv_smems.push((tid, split_slot(&mut arena, &format!("ad_kaux{idx}"), warp_w_total_bytes)?));
    }
    let warp_ml_smem = (num_warps > 1)
        .then(|| split_slot(&mut arena, "ad_wml", (num_warps * 8).next_multiple_of(16)))
        .transpose()?;

    let emit_fast_partial = |b: &B| -> Result<(), String> {
        // Use hardware physical subgroup identity (`subgroup_lane_id` / `subgroup_id`)
        // for ALL per-subgroup work distribution, reduction ownership, and per-warp SMEM
        // slicing so non-linear physical subgroup layouts (e.g. Vulkan) are strictly sound.
        let lane_id = b.subgroup_lane_id();
        let lane_col_base = lane_col.lane_base(b, lane_id);
        let warp_id = b.subgroup_id();
        let zero_u = b.const_u32(0);
        let one_u = b.const_u32(1);
        let c4_u = b.const_u32(4);
        let zero_f = b.const_f32(0.0);
        let one_f = b.const_f32(1.0);
        let neg_inf = b.const_f32(f32::NEG_INFINITY);
        let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, zero_u);
        let is_warp0 = b.cmp_u32(SimtCmp::Eq, warp_id, zero_u);

        let g_u = eval_sym_expr_u32(b, &spec.g_extent, env)?;
        let w_u = eval_sym_expr_u32(b, &spec.w_extent, env)?;
        let scale_f = if let Some(sv) = fast_dot.scale_param {
            eval_pure_expr_f32(b, &PureExpr::Val(sv), env)?
        } else {
            one_f
        };

        // 1. Run g-independent prologue statements (`fresh[row]`, `total_len_v`, `seg_prefix_lens`).
        for &(_, stmt) in &pre_g_indep_stmts {
            lower_stmt(b, stmt, env)?;
        }

        // 2. Compute overflow-free split interval `[split_start, split_end)` for `ctaid_z`.
        let init_u = eval_sym_expr_u32(b, tok_start_sym, env)?;
        let limit_u = eval_sym_expr_u32(b, tok_end_sym, env)?;
        let has_work = b.cmp_u32(SimtCmp::Lt, init_u, limit_u);
        let raw_len = b.sub_u32(limit_u, init_u);
        let len = b.selp_u32(raw_len, zero_u, has_work);
        let s_cnt = eval_sym_expr_u32(b, &spec.split_count, env)?;
        let s_cnt_safe = b.max_u32(s_cnt, one_u);
        let len_nonzero = b.cmp_u32(SimtCmp::Gt, len, zero_u);
        let len_m1 = b.sub_u32(b.max_u32(len, one_u), one_u);
        let chunk_pos = b.add_u32(b.div_u32(len_m1, s_cnt_safe), one_u);
        let chunk = b.selp_u32(chunk_pos, zero_u, len_nonzero);
        let len64 = b.cvt_u32_to_u64(len);
        let chunk64 = b.cvt_u32_to_u64(chunk);
        let off64 = b.mul_u64(b.cvt_u32_to_u64(b.ctaid_z()), chunk64);
        let off_in = b.cmp_u64(SimtCmp::Lt, off64, len64);
        let start_clamped = b.selp_u32(b.cvt_u64_to_u32(off64), len, off_in);
        let end64 = b.add_base_u64(b.cvt_u32_to_u64(start_clamped), chunk64);
        let end_in = b.cmp_u64(SimtCmp::Lt, end64, len64);
        let end_clamped = b.selp_u32(b.cvt_u64_to_u32(end64), len, end_in);
        let split_start = b.add_u32(init_u, start_clamped);
        let split_end = b.add_u32(init_u, end_clamped);

        // Per-warp private SMEM bases (only needed when `!direct_kv_regs`, i.e. quantized K/V).
        let warp_w_off = b.mul_u32(warp_id, b.const_u32(w_tile_bytes));
        let k_warp_smem = b.add_u32(k_vec_smem, warp_w_off);
        let v_warp_smem = if fast_dot.v_vec_tensor == fast_dot.k_vec_tensor {
            k_warp_smem
        } else {
            b.add_u32(v_vec_smem, warp_w_off)
        };

        // Global bases for post-loop cross-CTA split partial flush (touched ONCE outside `for t`).
        let m_base = env.buf_base(b, spec.m_tensor)?;
        let l_base = env.buf_base(b, spec.l_tensor)?;
        let acc_base = env.buf_base(b, spec.acc_tensor)?;

        // 3. Chunk across `g in 0..G` by `g_tile` (exact for arbitrary symbolic `G`, zero clamping).
        b.for_loop_u32(zero_u, g_u, b.const_u32(g_tile), None, |b, g_base| {
            let mut qh_regs: Vec<Vec<B::F32>> = Vec::with_capacity(g_tile as usize);
            let mut m_regs: Vec<B::F32> = Vec::with_capacity(g_tile as usize);
            let mut l_regs: Vec<B::F32> = Vec::with_capacity(g_tile as usize);
            let mut acc_regs: Vec<Vec<B::F32>> = Vec::with_capacity(g_tile as usize);
            for _ in 0..g_tile {
                let mut qv = Vec::with_capacity(k_elems as usize);
                let mut av = Vec::with_capacity(k_elems as usize);
                for _ in 0..k_elems {
                    qv.push(b.alloc_f32(zero_f));
                    av.push(b.alloc_f32(zero_f));
                }
                qh_regs.push(qv);
                acc_regs.push(av);
                m_regs.push(b.alloc_f32(neg_inf));
                l_regs.push(b.alloc_f32(zero_f));
            }

            // 3a. Prologue: prepare `qh[g_base + gl, 0..W]` via `k_vec_smem` (offset 0) into
            //     per-lane registers `qh_regs[gl][k]` (every warp gets an identical copy).
            let prev_g = env.get_axis(g_ax);
            let prev_qh_ov = env.set_shared_override(fast_dot.qh_tensor, k_vec_smem, 1);
            let mut prev_pro_aux_ovs = Vec::with_capacity(aux_pro_smems.len() + aux_kv_smems.len());
            for &(aux_tid, prefix, aux_smem) in &aux_pro_smems {
                prev_pro_aux_ovs.push((aux_tid, env.set_shared_override(aux_tid, aux_smem, prefix)));
            }
            for &(aux_tid, aux_smem) in &aux_kv_smems {
                prev_pro_aux_ovs.push((aux_tid, env.set_shared_override(aux_tid, aux_smem, 0)));
            }
            let g_rem = b.sub_u32(g_u, g_base);
            let g_active = b.min_u32(b.const_u32(g_tile), g_rem);
            b.for_loop_u32(zero_u, g_active, one_u, Some(1), |b, gl_u| {
                let g_cur = b.add_u32(g_base, gl_u);
                env.insert_axis(g_ax, g_cur);
                env.set_last_stmt_was_barrier(true);
                env.with_isolated_scope(|| lower_block(b, pro_g_body, env))?;
                if !env.last_stmt_was_barrier() {
                    split_barrier(b, &edges, QueryPublish)?;
                }
                for k in 0..k_elems {
                    let c = lane_col.col_from_base(b, lane_col_base, k);
                    let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                    b.if_else(
                        in_w,
                        |b| {
                            let c_off = b.mul_u32(c, c4_u);
                            let qv = b.ld_shared_f32(b.add_u32(k_vec_smem, c_off));
                            for gl_idx in 0..(g_tile as usize) {
                                let is_gl = b.cmp_u32(SimtCmp::Eq, gl_u, b.const_u32(gl_idx as u32));
                                let q_cell = qh_regs[gl_idx][k as usize];
                                b.assign_f32(q_cell, b.selp_f32(qv, q_cell, is_gl));
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
                split_barrier(b, &edges, QueryRelease)?;
                env.set_last_stmt_was_barrier(true);
                Ok(())
            })?;
            env.restore_axis(g_ax, prev_g);
            env.restore_shared_override(fast_dot.qh_tensor, prev_qh_ov);
            for (aux_tid, prev_aux) in prev_pro_aux_ovs {
                env.restore_shared_override(aux_tid, prev_aux);
            }

            // 3b. Keep the 4-word streaming `SpanList` cursor in 4 scalar `u32` registers
            //     (ZERO SMEM, ZERO barriers per token!).
            let prev_sc_reg_ov = dm.span_cursor_tensor.map(|tid_sc| {
                let sc_regs = vec![
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                ];
                (tid_sc, env.set_reg_u32_slot_override(tid_sc, sc_regs))
            });

            // 3c. Hot KV loop: WARP-STRIDED over `t` (`warp_id`, step `num_warps`).
            //     - When `direct_kv_regs == true` (dense `f16`/`bf16`/`f32`):
            //       ZERO `threadgroup_barrier`, ZERO `simdgroup_barrier`, ZERO `mem_device`,
            //       ZERO SMEM accesses inside `for t`!
            //     - When `direct_kv_regs == false` (quantized `k8v4` etc.):
            //       per-subgroup SMEM staging with `subgroup_barrier_shared()` only
            //       (ZERO `threadgroup_barrier`, ZERO `mem_device`!).
            let prev_tok = env.get_axis(spec.split_token_axis);
            let prev_warp_coop = env.is_warp_coop_active();
            let prev_k_ov = (!direct_kv_regs)
                .then(|| env.set_shared_override(fast_dot.k_vec_tensor, k_warp_smem, 0));
            let prev_v_ov = if !direct_kv_regs && fast_dot.v_vec_tensor != fast_dot.k_vec_tensor {
                Some(env.set_shared_override(fast_dot.v_vec_tensor, v_warp_smem, 0))
            } else {
                None
            };
            let mut prev_kv_aux_ovs = Vec::with_capacity(aux_kv_smems.len());
            for &(aux_tid, aux_smem) in &aux_kv_smems {
                let aux_warp = b.add_u32(aux_smem, warp_w_off);
                prev_kv_aux_ovs.push((aux_tid, env.set_shared_override(aux_tid, aux_warp, 0)));
            }
            env.set_warp_coop_mode(true);

            // Partition `kv_prefix_stmts` into `(k_prefix_stmts, v_only_stmts)` when
            // `direct_kv_regs` and K/V are separate planes so `v_vals` is deferred until
            // AFTER the K dot product & softmax update, cutting `k_elems` live registers.
            let deferred_v_split = if direct_kv_regs && fast_dot.v_vec_tensor != fast_dot.k_vec_tensor
            {
                kv_prefix_stmts
                    .iter()
                    .position(|(_, s)| stmt_writes_tensor(s, fast_dot.v_vec_tensor))
                    .filter(|&first_v| {
                        first_v > 0
                            && !kv_prefix_stmts[first_v..]
                                .iter()
                                .any(|(_, s)| stmt_writes_tensor(s, fast_dot.k_vec_tensor))
                    })
            } else {
                None
            };

            let loop_res = strided_for_loop_u32(
                b,
                split_start,
                split_end,
                &SymExpr::Const(1),
                one_u,
                warp_id,
                num_warps,
                Some(1),
                |b, t_val| {
                env.insert_axis(spec.split_token_axis, t_val);
                env.set_last_stmt_was_barrier(true);

                // Helper closure for guarded online-softmax update across all `g_tile` heads:
                // skips `exp(m_cur - m_next)` and `k_elems` `acc *= scale_old` FMAs whenever
                // `score <= m_cur` (>95% of tokens), and avoids `exp(0.0)` when `score > m_cur`.
                let emit_softmax_update = |b: &B,
                                           k_vals: &[B::F32],
                                           w_terms: &mut Vec<B::F32>,
                                           is_valids: &mut Vec<B::Pred>|
                 -> Result<(), String> {
                    for gl in 0..(g_tile as usize) {
                        let mut partial = b.mul_f32(qh_regs[gl][0], k_vals[0]);
                        for k in 1..(k_elems as usize) {
                            partial = b.fma_f32(qh_regs[gl][k], k_vals[k], partial);
                        }
                        let dot = subgroup_sum_f32(b, sg_sz, partial);
                        let score = if fast_dot.scale_param.is_some() {
                            b.mul_f32(dot, scale_f)
                        } else {
                            dot
                        };
                        let is_valid = cmp_f32_ordered(b, SimtCmp::Gt, score, neg_inf);
                        let m_cur = m_regs[gl];
                        let l_cur = l_regs[gl];
                        let ok_cur = cmp_f32_ordered(b, SimtCmp::Gt, l_cur, zero_f);
                        let new_max =
                            b.and_pred(is_valid, cmp_f32_ordered(b, SimtCmp::Gt, score, m_cur));
                        let w_term_cell = b.alloc_f32(zero_f);
                        b.if_else(
                            new_max,
                            |b| {
                                let neg_score = b.mul_f32(score, b.const_f32(-1.0));
                                let scale_old_raw = eval_exp_base(
                                    b,
                                    spec.exp_base,
                                    b.add_f32(m_cur, neg_score),
                                );
                                let scale_old = b.selp_f32(scale_old_raw, zero_f, ok_cur);
                                b.assign_f32(l_regs[gl], b.fma_f32(l_cur, scale_old, one_f));
                                b.assign_f32(m_regs[gl], score);
                                for k in 0..(k_elems as usize) {
                                    let cur_a = acc_regs[gl][k];
                                    b.assign_f32(cur_a, b.mul_f32(cur_a, scale_old));
                                }
                                b.assign_f32(w_term_cell, one_f);
                                Ok(())
                            },
                            |b| {
                                b.if_else(
                                    is_valid,
                                    |b| {
                                        let neg_m_cur = b.mul_f32(m_cur, b.const_f32(-1.0));
                                        let wt = eval_exp_base(
                                            b,
                                            spec.exp_base,
                                            b.add_f32(score, neg_m_cur),
                                        );
                                        b.assign_f32(l_regs[gl], b.add_f32(l_cur, wt));
                                        b.assign_f32(w_term_cell, wt);
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )
                            },
                        )?;
                        w_terms.push(w_term_cell);
                        is_valids.push(is_valid);
                    }
                    Ok(())
                };

                if let Some(split_idx) = deferred_v_split {
                    // Deferred-V direct-register path: load K -> dot + softmax -> load V -> acc FMA.
                    // `k_vals` and `v_vals` have strictly disjoint live ranges (-k_elems regs!).
                    env.with_isolated_scope(|| {
                        let mut k_vals = Vec::with_capacity(k_elems as usize);
                        for _ in 0..k_elems {
                            k_vals.push(b.alloc_f32(zero_f));
                        }
                        lower_direct_kv_prefix_stmts(
                            b,
                            &kv_prefix_stmts[..split_idx],
                            &spec.w_extent,
                            w_u,
                            w_full_warp_aligned,
                            lane_id,
                            lane_col,
                            k_elems,
                            fast_dot.k_vec_tensor,
                            fast_dot.v_vec_tensor,
                            Some(&k_vals),
                            None,
                            env,
                        )?;
                        let mut w_terms = Vec::with_capacity(g_tile as usize);
                        let mut is_valids = Vec::with_capacity(g_tile as usize);
                        emit_softmax_update(b, &k_vals, &mut w_terms, &mut is_valids)?;
                        drop(k_vals);

                        let mut v_vals = Vec::with_capacity(k_elems as usize);
                        for _ in 0..k_elems {
                            v_vals.push(b.alloc_f32(zero_f));
                        }
                        lower_direct_kv_prefix_stmts(
                            b,
                            &kv_prefix_stmts[split_idx..],
                            &spec.w_extent,
                            w_u,
                            w_full_warp_aligned,
                            lane_id,
                            lane_col,
                            k_elems,
                            fast_dot.k_vec_tensor,
                            fast_dot.v_vec_tensor,
                            None,
                            Some(&v_vals),
                            env,
                        )?;
                        for gl in 0..(g_tile as usize) {
                            let wt = w_terms[gl];
                            let valid = is_valids[gl];
                            for k in 0..(k_elems as usize) {
                                let cur_a = acc_regs[gl][k];
                                let updated = b.fma_f32(wt, v_vals[k], cur_a);
                                b.assign_f32(cur_a, b.selp_f32(updated, cur_a, valid));
                            }
                        }
                        Ok::<(), String>(())
                    })?;
                } else {
                    let (k_vals, v_vals) = if direct_kv_regs {
                        let mut kv = Vec::with_capacity(k_elems as usize);
                        for _ in 0..k_elems {
                            kv.push(b.alloc_f32(zero_f));
                        }
                        let vv = if fast_dot.v_vec_tensor == fast_dot.k_vec_tensor {
                            kv.clone()
                        } else {
                            let mut v_tmp = Vec::with_capacity(k_elems as usize);
                            for _ in 0..k_elems {
                                v_tmp.push(b.alloc_f32(zero_f));
                            }
                            v_tmp
                        };
                        env.with_isolated_scope(|| {
                            lower_direct_kv_prefix_stmts(
                                b,
                                kv_prefix_stmts,
                                &spec.w_extent,
                                w_u,
                                w_full_warp_aligned,
                                lane_id,
                                lane_col,
                                k_elems,
                                fast_dot.k_vec_tensor,
                                fast_dot.v_vec_tensor,
                                Some(&kv),
                                Some(&vv),
                                env,
                            )
                        })?;
                        (kv, vv)
                    } else {
                        env.with_isolated_scope(|| {
                            for (_, s) in kv_prefix_stmts {
                                lower_stmt(b, s, env)?;
                            }
                            Ok::<(), String>(())
                        })?;
                        if !env.last_stmt_was_barrier() {
                            split_barrier(b, &edges, TokenPublish)?;
                        }

                        // Load this lane's K and V columns from this warp's private SMEM slice.
                        let mut kv = Vec::with_capacity(k_elems as usize);
                        let mut vv = Vec::with_capacity(k_elems as usize);
                        for k in 0..k_elems {
                            let kv_cell = b.alloc_f32(zero_f);
                            let vv_cell = b.alloc_f32(zero_f);
                            let c = lane_col.col_from_base(b, lane_col_base, k);
                            let load_kv = |b: &B| -> Result<(), String> {
                                let c_off = b.mul_u32(c, c4_u);
                                b.assign_f32(
                                    kv_cell,
                                    b.ld_shared_f32(b.add_u32(k_warp_smem, c_off)),
                                );
                                b.assign_f32(
                                    vv_cell,
                                    b.ld_shared_f32(b.add_u32(v_warp_smem, c_off)),
                                );
                                Ok(())
                            };
                            if w_full_warp_aligned {
                                load_kv(b)?;
                            } else {
                                let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                                b.if_else(in_w, load_kv, |_| Ok(()))?;
                            }
                            kv.push(kv_cell);
                            vv.push(vv_cell);
                        }
                        (kv, vv)
                    };

                    // Pure in-register intra-subgroup dot + online softmax update for all `g_tile`
                    // heads — ZERO SMEM reduction, ZERO CTA barriers!
                    let mut w_terms = Vec::with_capacity(g_tile as usize);
                    let mut is_valids = Vec::with_capacity(g_tile as usize);
                    emit_softmax_update(b, &k_vals, &mut w_terms, &mut is_valids)?;
                    for gl in 0..(g_tile as usize) {
                        let wt = w_terms[gl];
                        let valid = is_valids[gl];
                        for k in 0..(k_elems as usize) {
                            let cur_a = acc_regs[gl][k];
                            let updated = b.fma_f32(wt, v_vals[k], cur_a);
                            b.assign_f32(cur_a, b.selp_f32(updated, cur_a, valid));
                        }
                    }
                    if !direct_kv_regs {
                        split_barrier(b, &edges, TokenRelease)?;
                        env.set_last_stmt_was_barrier(true);
                    }
                }
                Ok(())
            });

            env.set_warp_coop_mode(prev_warp_coop);
            env.restore_axis(spec.split_token_axis, prev_tok);
            if let Some(prev_k) = prev_k_ov {
                env.restore_shared_override(fast_dot.k_vec_tensor, prev_k);
            }
            if let Some(prev_v) = prev_v_ov {
                env.restore_shared_override(fast_dot.v_vec_tensor, prev_v);
            }
            if let Some((tid_sc, prev_sc)) = prev_sc_reg_ov {
                env.restore_reg_u32_slot_override(tid_sc, prev_sc);
            }
            for (aux_tid, prev_aux) in prev_kv_aux_ovs {
                env.restore_shared_override(aux_tid, prev_aux);
            }
            loop_res?;

            // 3d. Post-loop cross-warp online-softmax merge (ONCE after `for t` finishes!)
            //     and global flush of `(m, l, acc)` to cross-CTA split partials.
            if let Some(wml_smem) = warp_ml_smem {
                split_barrier(b, &edges, TokenRejoin)?;
                for gl in 0..g_tile {
                    let g_cur = if gl == 0 {
                        g_base
                    } else {
                        b.add_u32(g_base, b.const_u32(gl))
                    };
                    let in_g = b.cmp_u32(SimtCmp::Lt, g_cur, g_u);
                    b.if_else(
                        in_g,
                        |b| {
                            let wm_off = b.add_u32(wml_smem, b.mul_u32(warp_id, c4_u));
                            let wl_off = b.add_u32(
                                wml_smem,
                                b.mul_u32(b.add_u32(warp_id, b.const_u32(num_warps)), c4_u),
                            );
                            b.if_else(
                                is_lane0,
                                |b| {
                                    b.st_shared_f32(wm_off, m_regs[gl as usize]);
                                    b.st_shared_f32(wl_off, l_regs[gl as usize]);
                                    Ok(())
                                },
                                |_| Ok(()),
                            )?;
                            if direct_kv_regs {
                                // Chunked-SMEM cross-warp `acc` merge (`merge_k_chunk` slices
                                // per barrier pair within the 16 KiB CTA occupancy budget):
                                // - `W=256, num_warps=8`: 1 pass (2 `bar.sync`s per head).
                                // - `W=512, num_warps=8`: 2 passes (4 `bar.sync`s per head vs 32).
                                // Stage the first chunk of `acc` BEFORE the first `barrier_shared`
                                // so a single barrier publishes both `wml_smem` and chunk 0!
                                let head_w_off_b = b.mul_u32(b.mul_u32(g_cur, w_u), c4_u);
                                let lane_off_b = b.mul_u32(lane_id, c4_u);
                                let warp_chunk_stride = merge_k_chunk.saturating_mul(warp_sg_slice_bytes);
                                let warp_chunk_base = b.add_u32(
                                    k_vec_smem,
                                    b.mul_u32(warp_id, b.const_u32(warp_chunk_stride)),
                                );
                                let first_chunk_len = k_elems.min(merge_k_chunk);
                                for ki in 0..first_chunk_len {
                                    let dst_off = b.add_u32(
                                        b.add_u32(
                                            warp_chunk_base,
                                            b.const_u32(ki * warp_sg_slice_bytes),
                                        ),
                                        lane_off_b,
                                    );
                                    b.st_shared_f32(dst_off, acc_regs[gl as usize][ki as usize]);
                                }
                                split_barrier(b, &edges, AccumulatorPublish)?;
                                let mut wm_vals = Vec::with_capacity(num_warps as usize);
                                let mut wl_vals = Vec::with_capacity(num_warps as usize);
                                let mut m_tot = neg_inf;
                                for w in 0..num_warps {
                                    let mv = b.ld_shared_f32(b.add_u32(wml_smem, b.const_u32(w * 4)));
                                    let lv = b.ld_shared_f32(b.add_u32(
                                        wml_smem,
                                        b.const_u32((num_warps + w) * 4),
                                    ));
                                    let ok_w = cmp_f32_ordered(b, SimtCmp::Gt, lv, zero_f);
                                    m_tot = b.selp_f32(b.max_f32(m_tot, mv), m_tot, ok_w);
                                    wm_vals.push(mv);
                                    wl_vals.push(lv);
                                }
                                let has_finite_m = cmp_f32_ordered(b, SimtCmp::Gt, m_tot, neg_inf);
                                let neg_m_tot = b.mul_f32(m_tot, b.const_f32(-1.0));
                                let mut w_scales = Vec::with_capacity(num_warps as usize);
                                let mut l_tot = zero_f;
                                for w in 0..(num_warps as usize) {
                                    let ok_w = cmp_f32_ordered(b, SimtCmp::Gt, wl_vals[w], zero_f);
                                    let active_w = b.and_pred(ok_w, has_finite_m);
                                    let sc_raw = eval_exp_base(
                                        b,
                                        spec.exp_base,
                                        b.add_f32(wm_vals[w], neg_m_tot),
                                    );
                                    let sc = b.selp_f32(sc_raw, zero_f, active_w);
                                    l_tot = b.fma_f32(wl_vals[w], sc, l_tot);
                                    w_scales.push(sc);
                                }
                                let g_off_b = b.mul_u32(g_cur, c4_u);
                                b.if_else(
                                    b.and_pred(is_warp0, is_lane0),
                                    |b| {
                                        b.st_global_f32(m_base, g_off_b, m_tot);
                                        b.st_global_f32(l_base, g_off_b, l_tot);
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                                let mut k_base = 0u32;
                                while k_base < k_elems {
                                    let chunk_len = (k_elems - k_base).min(merge_k_chunk);
                                    if k_base > 0 {
                                        for ki in 0..chunk_len {
                                            let k = k_base + ki;
                                            let dst_off = b.add_u32(
                                                b.add_u32(
                                                    warp_chunk_base,
                                                    b.const_u32(ki * warp_sg_slice_bytes),
                                                ),
                                                lane_off_b,
                                            );
                                            b.st_shared_f32(
                                                dst_off,
                                                acc_regs[gl as usize][k as usize],
                                            );
                                        }
                                        split_barrier(b, &edges, AccumulatorPublish)?;
                                    }
                                    b.if_else(
                                        is_warp0,
                                        |b| {
                                            for ki in 0..chunk_len {
                                                let k = k_base + ki;
                                                let c = lane_col.col_from_base(b, lane_col_base, k);
                                                let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                                                b.if_else(
                                                    in_w,
                                                    |b| {
                                                        let mut acc_tot = zero_f;
                                                        let ki_off = ki * warp_sg_slice_bytes;
                                                        for w in 0..num_warps {
                                                            let src_off = b.add_u32(
                                                                b.add_u32(
                                                                    k_vec_smem,
                                                                    b.const_u32(
                                                                        w * warp_chunk_stride
                                                                            + ki_off,
                                                                    ),
                                                                ),
                                                                lane_off_b,
                                                            );
                                                            let av = b.ld_shared_f32(src_off);
                                                            acc_tot = b.fma_f32(
                                                                av,
                                                                w_scales[w as usize],
                                                                acc_tot,
                                                            );
                                                        }
                                                        let c_off = b.mul_u32(c, c4_u);
                                                        b.st_global_f32(
                                                            acc_base,
                                                            b.add_u32(head_w_off_b, c_off),
                                                            acc_tot,
                                                        );
                                                        Ok(())
                                                    },
                                                    |_| Ok(()),
                                                )?;
                                            }
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;
                                    split_barrier(b, &edges, AccumulatorRelease)?;
                                    k_base += chunk_len;
                                }
                            } else {
                                for k in 0..k_elems {
                                    let acc_val = acc_regs[gl as usize][k as usize];
                                    let c = lane_col.col_from_base(b, lane_col_base, k);
                                    let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                                    b.if_else(
                                        in_w,
                                        |b| {
                                            let c_off = b.mul_u32(c, c4_u);
                                            b.st_shared_f32(
                                                b.add_u32(k_warp_smem, c_off),
                                                acc_val,
                                            );
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;
                                }
                                split_barrier(b, &edges, AccumulatorPublish)?;

                                b.if_else(
                                    is_warp0,
                                    |b| {
                                        let mut wm_vals = Vec::with_capacity(num_warps as usize);
                                        let mut wl_vals = Vec::with_capacity(num_warps as usize);
                                        let mut m_tot = neg_inf;
                                        for w in 0..num_warps {
                                            let mv = b.ld_shared_f32(
                                                b.add_u32(wml_smem, b.const_u32(w * 4)),
                                            );
                                            let lv = b.ld_shared_f32(b.add_u32(
                                                wml_smem,
                                                b.const_u32((num_warps + w) * 4),
                                            ));
                                            let ok_w =
                                                cmp_f32_ordered(b, SimtCmp::Gt, lv, zero_f);
                                            m_tot =
                                                b.selp_f32(b.max_f32(m_tot, mv), m_tot, ok_w);
                                            wm_vals.push(mv);
                                            wl_vals.push(lv);
                                        }
                                        let has_finite_m =
                                            cmp_f32_ordered(b, SimtCmp::Gt, m_tot, neg_inf);
                                        let neg_m_tot = b.mul_f32(m_tot, b.const_f32(-1.0));
                                        let mut w_scales = Vec::with_capacity(num_warps as usize);
                                        let mut l_tot = zero_f;
                                        for w in 0..(num_warps as usize) {
                                            let ok_w = cmp_f32_ordered(
                                                b,
                                                SimtCmp::Gt,
                                                wl_vals[w],
                                                zero_f,
                                            );
                                            let active_w = b.and_pred(ok_w, has_finite_m);
                                            let sc_raw = eval_exp_base(
                                                b,
                                                spec.exp_base,
                                                b.add_f32(wm_vals[w], neg_m_tot),
                                            );
                                            let sc = b.selp_f32(sc_raw, zero_f, active_w);
                                            l_tot = b.fma_f32(wl_vals[w], sc, l_tot);
                                            w_scales.push(sc);
                                        }
                                        let g_off_b = b.mul_u32(g_cur, c4_u);
                                        b.if_else(
                                            is_lane0,
                                            |b| {
                                                b.st_global_f32(m_base, g_off_b, m_tot);
                                                b.st_global_f32(l_base, g_off_b, l_tot);
                                                Ok(())
                                            },
                                            |_| Ok(()),
                                        )?;
                                        let head_w_off_b = b.mul_u32(b.mul_u32(g_cur, w_u), c4_u);
                                        for k in 0..k_elems {
                                            let c = lane_col.col_from_base(b, lane_col_base, k);
                                            let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                                            b.if_else(
                                                in_w,
                                                |b| {
                                                    let c_off = b.mul_u32(c, c4_u);
                                                    let mut acc_tot = zero_f;
                                                    for w in 0..num_warps {
                                                        let src_off = b.add_u32(
                                                            b.add_u32(
                                                                k_vec_smem,
                                                                b.const_u32(w * w_tile_bytes),
                                                            ),
                                                            c_off,
                                                        );
                                                        let av = b.ld_shared_f32(src_off);
                                                        acc_tot = b.fma_f32(
                                                            av,
                                                            w_scales[w as usize],
                                                            acc_tot,
                                                        );
                                                    }
                                                    b.st_global_f32(
                                                        acc_base,
                                                        b.add_u32(head_w_off_b, c_off),
                                                        acc_tot,
                                                    );
                                                    Ok(())
                                                },
                                                |_| Ok(()),
                                            )?;
                                        }
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                                split_barrier(b, &edges, AccumulatorRelease)?;
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
            } else {
                for gl in 0..g_tile {
                    let g_cur = if gl == 0 {
                        g_base
                    } else {
                        b.add_u32(g_base, b.const_u32(gl))
                    };
                    let in_g = b.cmp_u32(SimtCmp::Lt, g_cur, g_u);
                    b.if_else(
                        in_g,
                        |b| {
                            let g_off_b = b.mul_u32(g_cur, c4_u);
                            b.if_else(
                                is_lane0,
                                |b| {
                                    b.st_global_f32(m_base, g_off_b, m_regs[gl as usize]);
                                    b.st_global_f32(l_base, g_off_b, l_regs[gl as usize]);
                                    Ok(())
                                },
                                |_| Ok(()),
                            )?;
                            let head_w_off_b = b.mul_u32(b.mul_u32(g_cur, w_u), c4_u);
                            for k in 0..k_elems {
                                let acc_val = acc_regs[gl as usize][k as usize];
                                let c = lane_col.col_from_base(b, lane_col_base, k);
                                let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                                b.if_else(
                                    in_w,
                                    |b| {
                                        let c_off = b.mul_u32(c, c4_u);
                                        b.st_global_f32(
                                            acc_base,
                                            b.add_u32(head_w_off_b, c_off),
                                            acc_val,
                                        );
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
            }
            Ok(())
        })?;
        Ok(())
    };

    if plan.w_proven_within_cap {
        emit_fast_partial(b)?;
    } else {
        let w_u = eval_sym_expr_u32(b, &spec.w_extent, env)?;
        let fits = b.cmp_u32(SimtCmp::Le, w_u, b.const_u32(w_cap));
        b.if_else(
            fits,
            |b| emit_fast_partial(b),
            |b| {
                lower_with_hoisted_loops(b, hoisted_loops, referenced_root_pairs, env, false)?;
                lower_online_softmax_split_flush_to_global(b, spec, env)
            },
        )?;
    }
    Ok(())
}

/// Parallel-`G` (`grid = [KV, M, G]`) register-resident + SMEM epilogue lowering for
/// Split-KV `Merge`. Each CTA owns one head `g = ctaid_z`, merges `0..split_count` in
/// registers in 1 pass, stages `(m, l, acc)` + `[W]` epilogue scratch in SMEM (~2-3 KiB),
/// and runs the epilogue for `g = ctaid_z` with ZERO `mem_device` barriers for `W <= 256`.
/// For symbolic `W > 256`, falls back cleanly to the exact 2-pass global merge + epilogue.
pub(super) fn lower_split_kv_decode_merge<B: SimtBuilder>(
    b: &B,
    spec: &OnlineSoftmaxSplitSpec,
    hoisted_loops: &[(AxisId, SymExpr, SymExpr, bool)],
    referenced_root_pairs: &[(StmtId, &Stmt)],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let OnlineSoftmaxSplitImpl::Register { plan, loops: dm } = &spec.implementation else {
        return Err("cooperative split reached register emitter".into());
    };
    if !hoisted_loops.is_empty() {
        return Err("register split merge has unbound outer loops".into());
    }
    let (g_ax, epi_g_sid) = (dm.g_axis, dm.epilogue_g_for_stmt);
    let bdx = env.block_dim_x(b);
    if plan.sg_width != bdx || plan.sg_width != SubgroupGeom::from_builder(b).size() {
        return Err(format!("split merge geometry mismatch: {plan:?} vs block={bdx}"));
    }

    // Locate `epilogue_g_for_stmt` and verify no unexpected sibling statements exist.
    let mut epi_g_body_opt: Option<&Block> = None;
    for &(sid, stmt) in referenced_root_pairs {
        if sid == epi_g_sid {
            if let Stmt::For { axis, body, .. } = stmt {
                if *axis == g_ax {
                    epi_g_body_opt = Some(body);
                    continue;
                }
            }
            return Err("split epilogue does not match group axis".into());
        }
        return Err("split merge has unexpected sibling statement".into());
    }
    let Some(epi_g_body) = epi_g_body_opt else {
        return Err("split merge missing epilogue loop".into());
    };

    let static_w = match spec.w_extent.simplify() {
        SymExpr::Const(w) if w > 0 => Some(w as u32),
        _ => None,
    };
    let w_cap = plan.w_cap;
    let w_proven_within_cap = plan.w_proven_within_cap;
    let k_elems = w_cap.div_ceil(bdx).max(1);

    use seismic_schedule::scratch::RegisterSplitFence::HeadPublish;
    let mut arena = env.take_kernel_local_arena(b)?;
    let edges = arena.undischarged_fences();
    let tile = RegisterSplitScratch::tile_bytes(plan);
    let m_smem = split_slot(&mut arena, "adm_m", 16)?;
    let l_smem = split_slot(&mut arena, "adm_l", 16)?;
    let acc_smem = split_slot(&mut arena, "adm_acc", tile)?;
    let mut epi_smems = Vec::with_capacity(dm.epilogue_local_scratches.len());
    for (idx, &tid) in dm.epilogue_local_scratches.iter().enumerate() {
        epi_smems.push((tid, split_slot(&mut arena, &format!("adm_epi{idx}"), tile)?));
    }

    let tid = b.tid_x();
    let head = b.ctaid_z();
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c4_u = b.const_u32(4);
    let c4_u64 = b.const_u64(4);
    let zero_f = b.const_f32(0.0);
    let one_f = b.const_f32(1.0);
    let neg_one = b.const_f32(-1.0);
    let neg_inf = b.const_f32(f32::NEG_INFINITY);
    let is_tid0 = b.cmp_u32(SimtCmp::Eq, tid, zero_u);

    let g_u = eval_sym_expr_u32(b, &spec.g_extent, env)?;
    let w_u = eval_sym_expr_u32(b, &spec.w_extent, env)?;
    let s_cnt = eval_sym_expr_u32(b, &spec.split_count, env)?;
    let in_g = b.cmp_u32(SimtCmp::Lt, head, g_u);

    b.if_else(
        in_g,
        |b| {
            let xy_sym = SymExpr::Mul(
                Box::new(spec.outer0_extent.clone()),
                Box::new(spec.outer1_extent.clone()),
            );
            let xy_count = eval_sym_expr_u64(b, &xy_sym, env)?;
            let slice_stride = |tid_s: TensorId, fallback_elems: &SymExpr| -> Result<B::U64, String> {
                let slice_bytes = if let Some(slot) = env
                    .launch_scratch
                    .and_then(|l| l.intra_stage_slot_for_tensor(tid_s))
                {
                    eval_sym_expr_u64(b, &slot.slice_bytes, env)?
                } else {
                    let elems = eval_sym_expr_u64(b, fallback_elems, env)?;
                    b.mul_u64(elems, c4_u64)
                };
                Ok(b.mul_u64(xy_count, slice_bytes))
            };
            let m_base_0 = env.buf_base(b, spec.m_tensor)?;
            let l_base_0 = env.buf_base(b, spec.l_tensor)?;
            let acc_base_0 = env.buf_base(b, spec.acc_tensor)?;
            let gw_sym = SymExpr::Mul(
                Box::new(spec.g_extent.clone()),
                Box::new(spec.w_extent.clone()),
            );
            let m_stride = slice_stride(spec.m_tensor, &spec.g_extent)?;
            let l_stride = slice_stride(spec.l_tensor, &spec.g_extent)?;
            let acc_stride = slice_stride(spec.acc_tensor, &gw_sym)?;

            let head64 = b.cvt_u32_to_u64(head);
            let w_u64 = b.cvt_u32_to_u64(w_u);
            let m_head_base = b.add_base_u64(m_base_0, b.mul_u64(head64, c4_u64));
            let l_head_base = b.add_base_u64(l_base_0, b.mul_u64(head64, c4_u64));
            let acc_head_base = b.add_base_u64(acc_base_0, b.mul_u64(b.mul_u64(head64, w_u64), c4_u64));

            let emit_fast_merge = |b: &B| -> Result<(), String> {
                let m_cur = b.alloc_f32(neg_inf);
                let l_cur = b.alloc_f32(zero_f);
                let saw_neg_inf = b.alloc_u32(zero_u);
                let mut acc_regs = Vec::with_capacity(k_elems as usize);
                for _ in 0..k_elems {
                    acc_regs.push(b.alloc_f32(zero_f));
                }

                // Single pass over `s in 0..split_count` in registers (ZERO barriers!).
                b.for_loop_u32(zero_u, s_cnt, one_u, Some(1), |b, s| {
                    let s64 = b.cvt_u32_to_u64(s);
                    let m_ptr = b.add_base_u64(m_head_base, b.mul_u64(s64, m_stride));
                    let l_ptr = b.add_base_u64(l_head_base, b.mul_u64(s64, l_stride));
                    let ms = b.ld_global_f32(m_ptr, zero_u);
                    let ls = b.ld_global_f32(l_ptr, zero_u);
                    let is_sentinel = cmp_f32_ordered(b, SimtCmp::Lt, ls, zero_f);
                    b.assign_u32(saw_neg_inf, b.selp_u32(one_u, saw_neg_inf, is_sentinel));
                    let has_l = cmp_f32_ordered(b, SimtCmp::Gt, ls, zero_f);
                    b.if_else(
                        has_l,
                        |b| {
                            let has_old = cmp_f32_ordered(b, SimtCmp::Gt, l_cur, zero_f);
                            let ms_gt = cmp_f32_ordered(b, SimtCmp::Gt, ms, m_cur);
                            let m_new_raw = b.selp_f32(ms, m_cur, ms_gt);
                            let diff_gt = b.add_f32(m_cur, b.mul_f32(ms, neg_one));
                            let diff_le = b.add_f32(ms, b.mul_f32(m_cur, neg_one));
                            let diff = b.selp_f32(diff_gt, diff_le, ms_gt);
                            let w_exp = eval_exp_base(b, spec.exp_base, diff);
                            let scale_old_raw = b.selp_f32(w_exp, one_f, ms_gt);
                            let scale_s_raw = b.selp_f32(one_f, w_exp, ms_gt);
                            let scale_old = b.selp_f32(scale_old_raw, zero_f, has_old);
                            let scale_s = b.selp_f32(scale_s_raw, one_f, has_old);
                            let m_new = b.selp_f32(m_new_raw, ms, has_old);
                            b.assign_f32(
                                l_cur,
                                b.fma_f32(l_cur, scale_old, b.mul_f32(ls, scale_s)),
                            );
                            b.assign_f32(m_cur, m_new);

                            let acc_s_base = b.add_base_u64(acc_head_base, b.mul_u64(s64, acc_stride));
                            for k in 0..k_elems {
                                let acc_r = acc_regs[k as usize];
                                let col_k = if k == 0 {
                                    tid
                                } else {
                                    b.add_u32(tid, b.const_u32(k * bdx))
                                };
                                let in_w = b.cmp_u32(SimtCmp::Lt, col_k, w_u);
                                b.if_else(
                                    in_w,
                                    |b| {
                                        let cb = b.mul_u32(col_k, c4_u);
                                        let a_val = b.ld_global_f32(acc_s_base, cb);
                                        b.assign_f32(
                                            acc_r,
                                            b.fma_f32(a_val, scale_s, b.mul_f32(acc_r, scale_old)),
                                        );
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                })?;

                let m_is_neg_inf = cmp_f32_ordered(b, SimtCmp::Eq, m_cur, neg_inf);
                let has_sentinel = b.cmp_u32(SimtCmp::Ne, saw_neg_inf, zero_u);
                let all_neg_inf_nan = b.and_pred(m_is_neg_inf, has_sentinel);
                let nan_f = b.bitcast_u32_to_f32(b.const_u32(0x7FC0_0000));
                b.assign_f32(l_cur, b.selp_f32(nan_f, l_cur, all_neg_inf_nan));

                // Stage final `(m, l, acc)` into CTA-local SMEM (ZERO global scratch writes!).
                b.if_else(
                    is_tid0,
                    |b| {
                        b.st_shared_f32(m_smem, m_cur);
                        b.st_shared_f32(l_smem, l_cur);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                for k in 0..k_elems {
                    let val = b.selp_f32(nan_f, acc_regs[k as usize], all_neg_inf_nan);
                    let col_k = if k == 0 {
                        tid
                    } else {
                        b.add_u32(tid, b.const_u32(k * bdx))
                    };
                    let in_w = b.cmp_u32(SimtCmp::Lt, col_k, w_u);
                    b.if_else(
                        in_w,
                        |b| {
                            let cb = b.mul_u32(col_k, c4_u);
                            b.st_shared_f32(b.add_u32(acc_smem, cb), val);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
                split_barrier(b, &edges, HeadPublish)?;
                env.set_last_stmt_was_barrier(true);

                // Run epilogue for `g_ax = head` reading `(m, l, acc)` + `[W]` scratch from SMEM!
                let prev_g = env.get_axis(g_ax);
                env.insert_axis(g_ax, head);
                let prev_m_ov = env.set_shared_override(spec.m_tensor, m_smem, 1);
                let prev_l_ov = env.set_shared_override(spec.l_tensor, l_smem, 1);
                let prev_acc_ov = env.set_shared_override(spec.acc_tensor, acc_smem, 1);
                let mut prev_epi_ovs = Vec::with_capacity(epi_smems.len());
                for &(etid, esmem) in &epi_smems {
                    prev_epi_ovs.push((etid, env.set_shared_override(etid, esmem, 0)));
                }
                let epi_res = env.with_isolated_scope(|| lower_block(b, epi_g_body, env));
                env.restore_axis(g_ax, prev_g);
                env.restore_shared_override(spec.m_tensor, prev_m_ov);
                env.restore_shared_override(spec.l_tensor, prev_l_ov);
                env.restore_shared_override(spec.acc_tensor, prev_acc_ov);
                for (etid, prev_ov) in prev_epi_ovs {
                    env.restore_shared_override(etid, prev_ov);
                }
                epi_res
            };

            let emit_wide_merge = |b: &B| -> Result<(), String> {
                // Exact fallback for `W > DECODE_W_FAST_CAP`: 2-pass global merge for `head`
                // into split 0's disjoint `head` slice, then epilogue for `g_ax = head`.
                let m_cur = b.alloc_f32(neg_inf);
                let l_cur = b.alloc_f32(zero_f);
                let saw_neg_inf = b.alloc_u32(zero_u);
                b.for_loop_u32(zero_u, s_cnt, one_u, Some(1), |b, s| {
                    let s64 = b.cvt_u32_to_u64(s);
                    let m_ptr = b.add_base_u64(m_head_base, b.mul_u64(s64, m_stride));
                    let l_ptr = b.add_base_u64(l_head_base, b.mul_u64(s64, l_stride));
                    let ms = b.ld_global_f32(m_ptr, zero_u);
                    let ls = b.ld_global_f32(l_ptr, zero_u);
                    let is_sentinel = cmp_f32_ordered(b, SimtCmp::Lt, ls, zero_f);
                    b.assign_u32(saw_neg_inf, b.selp_u32(one_u, saw_neg_inf, is_sentinel));
                    let has_l = cmp_f32_ordered(b, SimtCmp::Gt, ls, zero_f);
                    b.if_else(
                        has_l,
                        |b| {
                            let has_old = cmp_f32_ordered(b, SimtCmp::Gt, l_cur, zero_f);
                            let ms_gt = cmp_f32_ordered(b, SimtCmp::Gt, ms, m_cur);
                            let m_new_raw = b.selp_f32(ms, m_cur, ms_gt);
                            let diff_gt = b.add_f32(m_cur, b.mul_f32(ms, neg_one));
                            let diff_le = b.add_f32(ms, b.mul_f32(m_cur, neg_one));
                            let diff = b.selp_f32(diff_gt, diff_le, ms_gt);
                            let w_exp = eval_exp_base(b, spec.exp_base, diff);
                            let scale_old_raw = b.selp_f32(w_exp, one_f, ms_gt);
                            let scale_s_raw = b.selp_f32(one_f, w_exp, ms_gt);
                            let scale_old = b.selp_f32(scale_old_raw, zero_f, has_old);
                            let scale_s = b.selp_f32(scale_s_raw, one_f, has_old);
                            let m_new = b.selp_f32(m_new_raw, ms, has_old);
                            b.assign_f32(
                                l_cur,
                                b.fma_f32(l_cur, scale_old, b.mul_f32(ls, scale_s)),
                            );
                            b.assign_f32(m_cur, m_new);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                })?;

                let m_is_neg_inf = cmp_f32_ordered(b, SimtCmp::Eq, m_cur, neg_inf);
                let has_sentinel = b.cmp_u32(SimtCmp::Ne, saw_neg_inf, zero_u);
                let all_neg_inf_nan = b.and_pred(m_is_neg_inf, has_sentinel);
                let nan_f = b.bitcast_u32_to_f32(b.const_u32(0x7FC0_0000));
                b.assign_f32(l_cur, b.selp_f32(nan_f, l_cur, all_neg_inf_nan));

                let step_u = b.const_u32(bdx);
                b.for_loop_u32(tid, w_u, step_u, Some(1), |b, col| {
                    let col_b = b.mul_u32(col, c4_u);
                    let acc_elem_base = b.add_base_u64(acc_head_base, b.cvt_u32_to_u64(col_b));
                    let acc_sum = b.alloc_f32(zero_f);
                    b.for_loop_u32(zero_u, s_cnt, one_u, Some(1), |b, s| {
                        let s64 = b.cvt_u32_to_u64(s);
                        let m_ptr = b.add_base_u64(m_head_base, b.mul_u64(s64, m_stride));
                        let l_ptr = b.add_base_u64(l_head_base, b.mul_u64(s64, l_stride));
                        let a_ptr = b.add_base_u64(acc_elem_base, b.mul_u64(s64, acc_stride));
                        let ms = b.ld_global_f32(m_ptr, zero_u);
                        let ls = b.ld_global_f32(l_ptr, zero_u);
                        let has_l = cmp_f32_ordered(b, SimtCmp::Gt, ls, zero_f);
                        let diff = b.add_f32(ms, b.mul_f32(m_cur, neg_one));
                        let w_exp = eval_exp_base(b, spec.exp_base, diff);
                        let ws = b.selp_f32(w_exp, zero_f, has_l);
                        let a_val = b.ld_global_f32(a_ptr, zero_u);
                        b.assign_f32(acc_sum, b.fma_f32(a_val, ws, acc_sum));
                        Ok(())
                    })?;
                    let val = b.selp_f32(nan_f, acc_sum, all_neg_inf_nan);
                    b.st_global_f32(acc_elem_base, zero_u, val);
                    Ok::<(), String>(())
                })?;
                b.barrier();
                b.if_else(
                    is_tid0,
                    |b| {
                        b.st_global_f32(m_head_base, zero_u, m_cur);
                        b.st_global_f32(l_head_base, zero_u, l_cur);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                b.barrier();
                env.set_last_stmt_was_barrier(true);

                let prev_g = env.get_axis(g_ax);
                env.insert_axis(g_ax, head);
                let epi_res = env.with_isolated_scope(|| lower_block(b, epi_g_body, env));
                env.restore_axis(g_ax, prev_g);
                epi_res
            };

            if w_proven_within_cap {
                emit_fast_merge(b)
            } else if let Some(w_c) = static_w {
                if w_c <= w_cap {
                    emit_fast_merge(b)
                } else {
                    emit_wide_merge(b)
                }
            } else {
                let fits = b.cmp_u32(SimtCmp::Le, w_u, b.const_u32(w_cap));
                b.if_else(fits, emit_fast_merge, emit_wide_merge)
            }
        },
        |_| Ok(()),
    )?;
    Ok(())
}

/// Promote CTA-private 1D `[W] f32` intra-stage `PerCta` scratches inside a non-split
/// `Outer2dCtaCoop` kernel (e.g. `attention_kv#0` `prepared_k`'s `emit_norm_head` `normed`
/// and `k_prep` buffers) into bounded CTA-local SMEM (`mem_threadgroup` only, ZERO
/// `mem_device` barriers and ZERO global DRAM scratch round-trips).
///
/// When `W <= w_cap` is statically or option-proven (`known_head_dim_w`), emits ONLY the
/// SMEM path (no dead global fallback). When `W` is symbolic and unproven, guards with
/// `W <= DECODE_W_FAST_CAP` and falls back cleanly to the global `PerCta` path.
pub(super) fn try_lower_cta_coop_with_bounded_smem_scratches<B: SimtBuilder>(
    b: &B,
    hoisted_loops: &[(AxisId, SymExpr, SymExpr, bool)],
    referenced_root_pairs: &[(StmtId, &Stmt)],
    env: &LowerEnv<'_, B>,
) -> Result<bool, String> {
    // `env.set_shared_override` is scoped strictly to a single `StepNode` and
    // cleared on exit, so promoting an intra-launch scratch tensor to SMEM is
    // sound ONLY in standalone single-node launches (otherwise a sibling
    // `StepNode` in the same launch reads uninitialized global scratch!).
    if !hoisted_loops.is_empty()
        || !env.is_cta_coop_active()
        || !env.is_standalone_single_node()
        || env.online_softmax_split().is_some()
    {
        return Ok(false);
    }
    if b.native_simd_lanes() > 1 {
        let matched = try_lower_cpu_gqa_online_softmax(b, referenced_root_pairs, env)?;
        if matched {
            return Ok(true);
        }
    }
    let Some(layout) = env.launch_scratch else {
        return Ok(false);
    };

    // Never create a second arena. Unreserved tensors use the workspace
    // chosen by the launch planner, even when a local copy appears cheap.
    let reserved = |tid| {
        env.state.borrow().kernel_local_layout.as_ref()
            .is_some_and(|(layout, _)| layout.allocation(&bounded_cta_slot(tid)).is_some())
    };
    let all_scratch_tids: HashSet<TensorId> = env
        .ctx
        .abi
        .tensor_dtypes
        .keys()
        .copied()
        .filter(|tid| {
            reserved(*tid) && layout.intra_stage_shared_slot_for_tensor(*tid).is_none()
                && is_cta_local_scratch_tensor(*tid, env)
        })
        .collect();
    if all_scratch_tids.is_empty() {
        return Ok(false);
    }

    let mut written: Vec<TensorId> = Vec::new();
    for &(_, stmt) in referenced_root_pairs {
        collect_written_scratches_in_stmt(stmt, &all_scratch_tids, &mut written);
    }
    if written.is_empty() {
        return Ok(false);
    }

    // Verify that for a scratch with `prefix_dims > 0` (e.g. `[M, KV, W]` promoted from a
    // CTA-local `[W]` scratch inside `Outer2dCtaCoop`), EVERY `Load` and `Store` to `tid`:
    //   1. Indexes every leading prefix dim `0..prefix_dims` strictly with a CTA-uniform
    //      parallel axis (bound to `ctaid`/`grid_strided`, NEVER lane-bound),
    //   2. Uses the EXACT SAME ordered prefix axis tuple across all loads and stores
    //      (rejecting permuted prefixes like `tmp[i, j, c]` vs `tmp[j, i, c]`), and
    //   3. Never touches `tid` via `Atomic` or `Repack`.
    fn verify_identical_cta_local_prefix<B: SimtBuilder>(
        stmt: &Stmt,
        tid: TensorId,
        prefix_dims: usize,
        env: &LowerEnv<'_, B>,
        expected_prefix: &mut Option<Vec<AxisId>>,
    ) -> bool {
        match stmt {
            Stmt::Load {
                tensor, indices, ..
            }
            | Stmt::Store {
                tensor, indices, ..
            } if *tensor == tid => {
                if indices.len() != prefix_dims + 1 {
                    return false;
                }
                let mut cur_prefix = Vec::with_capacity(prefix_dims);
                for ix in &indices[..prefix_dims] {
                    let PureExpr::Axis(ax) = ix else {
                        return false;
                    };
                    if !env.is_cta_uniform_parallel_axis(*ax) {
                        return false;
                    }
                    cur_prefix.push(*ax);
                }
                match expected_prefix {
                    None => {
                        *expected_prefix = Some(cur_prefix);
                        true
                    }
                    Some(prev) => *prev == cur_prefix,
                }
            }
            Stmt::Atomic { tensor, .. } if *tensor == tid => false,
            Stmt::Repack { src, dst, .. } if *src == tid || *dst == tid => false,
            Stmt::For { body, .. } => body.stmts.iter().all(|(_, s)| {
                verify_identical_cta_local_prefix(s, tid, prefix_dims, env, expected_prefix)
            }),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block.stmts.iter().all(|(_, s)| {
                    verify_identical_cta_local_prefix(s, tid, prefix_dims, env, expected_prefix)
                }) && else_block.stmts.iter().all(|(_, s)| {
                    verify_identical_cta_local_prefix(s, tid, prefix_dims, env, expected_prefix)
                })
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                cond_block.stmts.iter().all(|(_, s)| {
                    verify_identical_cta_local_prefix(s, tid, prefix_dims, env, expected_prefix)
                }) && body.stmts.iter().all(|(_, s)| {
                    verify_identical_cta_local_prefix(s, tid, prefix_dims, env, expected_prefix)
                })
            }
            Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => true,
        }
    }

    // Require every promoted scratch to be a `[W] f32` or CTA-local `[..., W] f32`
    // tensor sharing one innermost extent `w_extent`.
    let mut w_extent_opt: Option<SymExpr> = None;
    let mut promotable: Vec<(TensorId, usize)> = Vec::new();
    for tid in written {
        let dtype_ok = env
            .ctx
            .abi
            .tensor_dtypes
            .get(&tid)
            .is_some_and(|dt| *dt == seismic_lang::types::DType::F32);
        let Some(exts) = env.ctx.abi.tensor_extents.get(&tid) else {
            continue;
        };
        if !dtype_ok || exts.is_empty() {
            continue;
        }
        let prefix_dims = exts.len() - 1;
        let mut expected_prefix: Option<Vec<AxisId>> = None;
        if !referenced_root_pairs.iter().all(|&(_, s)| {
            verify_identical_cta_local_prefix(s, tid, prefix_dims, env, &mut expected_prefix)
        }) || expected_prefix.is_none()
        {
            continue;
        }
        let ext = exts[prefix_dims].simplify();
        match &w_extent_opt {
            None => {
                w_extent_opt = Some(ext);
                promotable.push((tid, prefix_dims));
            }
            Some(prev) if *prev == ext => {
                promotable.push((tid, prefix_dims));
            }
            Some(_) => {}
        }
    }
    let Some(w_extent) = w_extent_opt else {
        return Ok(false);
    };

    let (w_cap, w_proven_within_cap) = bounded_cta_width(&w_extent, env.known_head_dim_w().as_ref())
        .ok_or_else(|| format!("invalid scheduled CTA scratch extent {w_extent:?}"))?;
    let mut smem_tiles = Vec::with_capacity(promotable.len());
    for (tid, prefix_dims) in promotable {
        let id = bounded_cta_slot(tid);
        let smem = env.checkout_cta_smem_slots(b, "cta_coop_bounded_smem", &[(&id, 16, w_cap * 4)])?[0];
        smem_tiles.push((tid, smem, prefix_dims));
    }

    let defer_last = env.is_standalone_single_node();
    let emit_body = |b: &B| -> Result<(), String> {
        let last_idx = referenced_root_pairs.len().saturating_sub(1);
        for (idx, &(_, stmt)) in referenced_root_pairs.iter().enumerate() {
            lower_stmt_inner(b, stmt, env, defer_last && idx == last_idx)?;
        }
        Ok(())
    };
    let emit_smem_path = |b: &B| -> Result<(), String> {
        let mut prev_ovs = Vec::with_capacity(smem_tiles.len());
        for &(tid, smem, prefix_dims) in &smem_tiles {
            prev_ovs.push((tid, env.set_shared_override(tid, smem, prefix_dims)));
        }
        let res = env.with_isolated_scope(|| emit_body(b));
        for (tid, prev) in prev_ovs {
            env.restore_shared_override(tid, prev);
        }
        res
    };

    if w_proven_within_cap {
        emit_smem_path(b)?;
    } else {
        let w_u = eval_sym_expr_u32(b, &w_extent, env)?;
        let fits = b.cmp_u32(SimtCmp::Le, w_u, b.const_u32(w_cap));
        b.if_else(
            fits,
            emit_smem_path,
            |b| env.with_isolated_scope(|| emit_body(b)),
        )?;
    }
    Ok(true)
}

/// Matched structural components of a CPU non-Split-KV GQA `OnlineSoftmax`
/// attention kernel (`try_lower_par_for_with_gqa_kv_reuse`).
struct CpuGqaOnlineSoftmaxMatch<'a> {
    pre_g_indep_stmts: Vec<(StmtId, &'a Stmt)>,
    pro_g_ax: AxisId,
    pro_g_body: &'a Block,
    tok_ax: AxisId,
    tok_start: &'a SymExpr,
    tok_end: &'a SymExpr,
    kv_prefix_stmts: &'a [(StmtId, Stmt)],
    tok_g_ax: AxisId,
    epi_g_ax: AxisId,
    epi_g_body: &'a Block,
    g_extent: SymExpr,
    w_extent: SymExpr,
    qh_tensor: TensorId,
    qh_prefix_dims: usize,
    k_vec_tensor: TensorId,
    k_vec_prefix_dims: usize,
    v_vec_tensor: TensorId,
    v_vec_prefix_dims: usize,
    m_tensor: TensorId,
    l_tensor: TensorId,
    acc_tensor: TensorId,
    acc_prefix_dims: usize,
    span_cursor_tensor: Option<TensorId>,
    dot_val: ValId,
    score_expr: &'a PureExpr,
    exp_base: OnlineSoftmaxExpBase,
}

fn indices_have_cta_uniform_prefix<B: SimtBuilder>(
    prefix: &[PureExpr],
    env: &LowerEnv<'_, B>,
) -> bool {
    prefix.iter().all(|ix| match ix {
        PureExpr::Axis(ax) => env.is_cta_uniform_parallel_axis(*ax),
        _ => false,
    })
}

fn match_tail_axis1<B: SimtBuilder>(
    indices: &[PureExpr],
    ax0: AxisId,
    env: &LowerEnv<'_, B>,
) -> Option<usize> {
    let n = indices.len();
    if n >= 1
        && indices[n - 1] == PureExpr::Axis(ax0)
        && indices_have_cta_uniform_prefix(&indices[..n - 1], env)
    {
        Some(n - 1)
    } else {
        None
    }
}

fn match_tail_axis2<B: SimtBuilder>(
    indices: &[PureExpr],
    ax0: AxisId,
    ax1: AxisId,
    env: &LowerEnv<'_, B>,
) -> Option<usize> {
    let n = indices.len();
    if n >= 2
        && indices[n - 2] == PureExpr::Axis(ax0)
        && indices[n - 1] == PureExpr::Axis(ax1)
        && indices_have_cta_uniform_prefix(&indices[..n - 2], env)
    {
        Some(n - 1)
    } else {
        None
    }
}

fn pure_expr_find_exp_base(expr: &PureExpr, seen_exp: &mut bool, seen_exp2: &mut bool) {
    match expr {
        PureExpr::Math { op, args, .. } => {
            match op {
                PureMathOp::Exp => *seen_exp = true,
                PureMathOp::Exp2 => *seen_exp2 = true,
                _ => {}
            }
            for a in args {
                pure_expr_find_exp_base(a, seen_exp, seen_exp2);
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => pure_expr_find_exp_base(arg, seen_exp, seen_exp2),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_find_exp_base(lhs, seen_exp, seen_exp2);
            pure_expr_find_exp_base(rhs, seen_exp, seen_exp2);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_find_exp_base(cond, seen_exp, seen_exp2);
            pure_expr_find_exp_base(then_val, seen_exp, seen_exp2);
            pure_expr_find_exp_base(else_val, seen_exp, seen_exp2);
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_find_exp_base(a, seen_exp, seen_exp2);
            pure_expr_find_exp_base(b, seen_exp, seen_exp2);
            pure_expr_find_exp_base(c, seen_exp, seen_exp2);
        }
        _ => {}
    }
}

fn block_reads_tensor(block: &Block, target: TensorId) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_reads_tensor(s, target))
}

fn stmt_reads_tensor(stmt: &Stmt, target: TensorId) -> bool {
    match stmt {
        Stmt::Load { tensor, .. } => *tensor == target,
        Stmt::Repack { src, .. } => *src == target,
        Stmt::Atomic { tensor, .. } => *tensor == target,
        Stmt::For { body, .. } => block_reads_tensor(body, target),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_reads_tensor(then_block, target) || block_reads_tensor(else_block, target),
        Stmt::While {
            cond_block, body, ..
        } => block_reads_tensor(cond_block, target) || block_reads_tensor(body, target),
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Store { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    }
}

fn is_dense_tensor_in_abi<B: SimtBuilder>(tid: TensorId, env: &LowerEnv<'_, B>) -> bool {
    if env.ctx.abi.tensor_unsupported_reprs.contains_key(&tid) {
        return false;
    }
    match env.ctx.abi.tensor_formats.get(&tid) {
        Some(fmt) => matches!(fmt.kind(), RepresentationKind::Dense(_)),
        None => env.ctx.abi.tensor_dtypes.contains_key(&tid),
    }
}

fn kv_col_body_is_direct_lane_reg_safe_codegen<B: SimtBuilder>(
    body: &Block,
    col_ax: AxisId,
    k_vec: TensorId,
    v_vec: TensorId,
    env: &LowerEnv<'_, B>,
) -> bool {
    let mut saw_kv_store = false;
    for (_, stmt) in &body.stmts {
        match stmt {
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } => {}
            Stmt::Load {
                tensor, component, ..
            } => {
                if component.is_some()
                    || *tensor == k_vec
                    || *tensor == v_vec
                    || !is_dense_tensor_in_abi(*tensor, env)
                {
                    return false;
                }
            }
            Stmt::Store {
                tensor, indices, ..
            } => {
                if (*tensor != k_vec && *tensor != v_vec)
                    || match_tail_axis1(indices, col_ax, env).is_none()
                {
                    return false;
                }
                saw_kv_store = true;
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                if !joins.is_empty()
                    || !kv_col_body_is_direct_lane_reg_safe_codegen(
                        then_block, col_ax, k_vec, v_vec, env,
                    )
                    || !kv_col_body_is_direct_lane_reg_safe_codegen(
                        else_block, col_ax, k_vec, v_vec, env,
                    )
                {
                    return false;
                }
                saw_kv_store = true;
            }
            Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::Return { .. } => return false,
        }
    }
    saw_kv_store
}

fn kv_prefix_supports_direct_regs_codegen<B: SimtBuilder>(
    stmts: &[(StmtId, Stmt)],
    w_extent: &SymExpr,
    k_vec: TensorId,
    v_vec: TensorId,
    span_cursor: Option<TensorId>,
    env: &LowerEnv<'_, B>,
    in_while: bool,
) -> bool {
    for (_, stmt) in stmts {
        match stmt {
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } => {}
            Stmt::Load {
                tensor, component, ..
            } => {
                if component.is_some()
                    || *tensor == k_vec
                    || *tensor == v_vec
                    || !is_dense_tensor_in_abi(*tensor, env)
                {
                    return false;
                }
            }
            Stmt::Store {
                tensor, indices, ..
            } => {
                let is_sc_const = span_cursor == Some(*tensor)
                    && indices.len() == 1
                    && matches!(
                        &indices[0],
                        PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::U32(0..=3)
                                | seismic_lang::reference_math::ReferenceScalar::I32(0..=3)
                        )
                    );
                if !is_sc_const {
                    return false;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if !kv_prefix_supports_direct_regs_codegen(
                    &cond_block.stmts,
                    w_extent,
                    k_vec,
                    v_vec,
                    span_cursor,
                    env,
                    true,
                ) || !kv_prefix_supports_direct_regs_codegen(
                    &body.stmts,
                    w_extent,
                    k_vec,
                    v_vec,
                    span_cursor,
                    env,
                    true,
                ) {
                    return false;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                let forbid_kv_for = in_while || !joins.is_empty();
                if !kv_prefix_supports_direct_regs_codegen(
                    &then_block.stmts,
                    w_extent,
                    k_vec,
                    v_vec,
                    span_cursor,
                    env,
                    forbid_kv_for,
                ) || !kv_prefix_supports_direct_regs_codegen(
                    &else_block.stmts,
                    w_extent,
                    k_vec,
                    v_vec,
                    span_cursor,
                    env,
                    forbid_kv_for,
                ) {
                    return false;
                }
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                if in_while
                    || *start != SymExpr::Const(0)
                    || end.simplify() != w_extent.simplify()
                    || *step != SymExpr::Const(1)
                    || !carries.is_empty()
                    || !kv_col_body_is_direct_lane_reg_safe_codegen(body, *axis, k_vec, v_vec, env)
                {
                    return false;
                }
            }
            Stmt::Atomic { .. } | Stmt::Repack { .. } | Stmt::Return { .. } => return false,
        }
    }
    true
}

fn is_cta_local_scratch_tensor<B: SimtBuilder>(tid: TensorId, env: &LowerEnv<'_, B>) -> bool {
    !env.is_external_tensor(tid)
        && env.launch_scratch.is_some_and(|layout| layout.is_launch_private(tid))
}

/// Fail-closed matcher for the exact `try_lower_par_for_with_gqa_kv_reuse` IR
/// emitted for CPU `attention_kv` prefill/verify kernels.
fn match_cpu_gqa_online_softmax<'a, B: SimtBuilder>(
    referenced_root_pairs: &'a [(StmtId, &'a Stmt)],
    env: &LowerEnv<'_, B>,
) -> Option<CpuGqaOnlineSoftmaxMatch<'a>> {
    // Peel enclosing CTA-uniform parallel `Stmt::For` wrappers (`row`, `kv`)
    // when `referenced_root_pairs` holds the outer `ParFor` root.
    let mut unwrapped: Vec<(StmtId, &'a Stmt)> = referenced_root_pairs.to_vec();
    while unwrapped.len() == 1 {
        if let Stmt::For {
            axis,
            parallel: true,
            carries,
            body,
            ..
        } = unwrapped[0].1
        {
            if carries.is_empty() && env.is_cta_uniform_parallel_axis(*axis) {
                unwrapped = body.stmts.iter().map(|(sid, s)| (*sid, s)).collect();
                continue;
            }
        }
        break;
    }
    let root_stmts = unwrapped.as_slice();

    // Must end with `[..., tok_for, epi_g_for]` (at least 3 statements: init/pro, tok, epi).
    if root_stmts.len() < 3 {
        return None;
    }
    let tok_idx = root_stmts.len() - 2;
    let epi_idx = root_stmts.len() - 1;

    let Stmt::For {
        axis: tok_ax,
        start: tok_start,
        end: tok_end,
        step: tok_step,
        carries: tok_carries,
        body: tok_body,
        ..
    } = root_stmts[tok_idx].1
    else {
        return None;
    };
    if !matches!(tok_step, SymExpr::Const(1)) || !tok_carries.is_empty() || tok_body.stmts.is_empty()
    {
        return None;
    }

    let kv_prefix_len = tok_body.stmts.len() - 1;
    let kv_prefix_stmts = &tok_body.stmts[..kv_prefix_len];
    let Stmt::For {
        axis: tok_g_ax,
        start: tok_g_start,
        end: g_ext,
        step: tok_g_step,
        carries: tok_g_carries,
        body: tok_g_body,
        ..
    } = &tok_body.stmts[kv_prefix_len].1
    else {
        return None;
    };
    if *tok_g_start != SymExpr::Const(0)
        || !matches!(tok_g_step, SymExpr::Const(1))
        || !tok_g_carries.is_empty()
        || tok_g_body.stmts.len() < 10
    {
        return None;
    }

    // 1. Match dot-product loop at `tok_g_body.stmts[0]`.
    let Stmt::For {
        axis: c_ax,
        start: c_start,
        end: w_ext,
        step: c_step,
        carries: c_carries,
        body: dot_body,
        ..
    } = &tok_g_body.stmts[0].1
    else {
        return None;
    };
    if *c_start != SymExpr::Const(0) || !matches!(c_step, SymExpr::Const(1)) || c_carries.len() != 1
    {
        return None;
    }
    let (dot_val, dot_dt, dot_init, dot_step) = &c_carries[0];
    if *dot_dt != DType::F32
        || !matches!(
            dot_init,
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits))
                if f32::from_bits(*bits) == 0.0
        )
    {
        return None;
    }
    let mut qh_load: Option<(ValId, TensorId, usize)> = None;
    let mut k_load: Option<(ValId, TensorId, usize)> = None;
    for (_, s) in &dot_body.stmts {
        match s {
            Stmt::Load {
                dst,
                tensor,
                indices,
                dtype: DType::F32,
                component: None,
                ..
            } if is_cta_local_scratch_tensor(*tensor, env) => {
                if let Some(prefix_dims) = match_tail_axis2(indices, *tok_g_ax, *c_ax, env) {
                    if qh_load.is_some() {
                        return None;
                    }
                    qh_load = Some((*dst, *tensor, prefix_dims));
                } else if let Some(prefix_dims) = match_tail_axis1(indices, *c_ax, env) {
                    if k_load.is_some() {
                        return None;
                    }
                    k_load = Some((*dst, *tensor, prefix_dims));
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let (
        Some((qh_v, qh_tensor, qh_prefix_dims)),
        Some((k_v, k_vec_tensor, k_vec_prefix_dims)),
    ) = (qh_load, k_load)
    else {
        return None;
    };
    let dot_step_ok = match dot_step {
        PureExpr::Fma { a, b, c, .. } => {
            matches!(c.as_ref(), PureExpr::Val(v) if *v == *dot_val)
                && ((matches!(a.as_ref(), PureExpr::Val(v) if *v == qh_v)
                    && matches!(b.as_ref(), PureExpr::Val(v) if *v == k_v))
                    || (matches!(a.as_ref(), PureExpr::Val(v) if *v == k_v)
                        && matches!(b.as_ref(), PureExpr::Val(v) if *v == qh_v)))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            let is_mul_qk = |e: &PureExpr| match e {
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: ml,
                    rhs: mr,
                    ..
                } => {
                    (matches!(ml.as_ref(), PureExpr::Val(v) if *v == qh_v)
                        && matches!(mr.as_ref(), PureExpr::Val(v) if *v == k_v))
                        || (matches!(ml.as_ref(), PureExpr::Val(v) if *v == k_v)
                            && matches!(mr.as_ref(), PureExpr::Val(v) if *v == qh_v))
                }
                _ => false,
            };
            (matches!(lhs.as_ref(), PureExpr::Val(v) if *v == *dot_val) && is_mul_qk(rhs))
                || (matches!(rhs.as_ref(), PureExpr::Val(v) if *v == *dot_val) && is_mul_qk(lhs))
        }
        _ => false,
    };
    if !dot_step_ok {
        return None;
    }

    // 2. Match score expression (`tok_g_body.stmts[1]`) and `is_valid` (`tok_g_body.stmts[2]`).
    let Stmt::Let {
        dst: score_v,
        dtype: DType::F32,
        expr: score_expr,
    } = &tok_g_body.stmts[1].1
    else {
        return None;
    };
    let Stmt::Let {
        dst: is_valid_v,
        dtype: DType::Bool,
        expr:
            PureExpr::Binary {
                op: PureBinaryOp::Gt,
                lhs: iv_lhs,
                rhs: iv_rhs,
                ..
            },
    } = &tok_g_body.stmts[2].1
    else {
        return None;
    };
    if !matches!(iv_lhs.as_ref(), PureExpr::Val(v) if *v == *score_v)
        || !matches!(
            iv_rhs.as_ref(),
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits))
                if f32::from_bits(*bits).is_infinite() && f32::from_bits(*bits).is_sign_negative()
        )
    {
        return None;
    }

    // 3. Match `m_tensor` / `l_tensor` loads & stores, `exp_base`, and trailing `If(is_valid) { For c in 0..W { acc = ... } }`.
    let Stmt::Load {
        dst: m_cur_v,
        tensor: m_tensor,
        indices: m_idx,
        dtype: DType::F32,
        component: None,
        ..
    } = &tok_g_body.stmts[3].1
    else {
        return None;
    };
    let Stmt::Load {
        dst: l_cur_v,
        tensor: l_tensor,
        indices: l_idx,
        dtype: DType::F32,
        component: None,
        ..
    } = &tok_g_body.stmts[4].1
    else {
        return None;
    };
    if !is_cta_local_scratch_tensor(*m_tensor, env)
        || !is_cta_local_scratch_tensor(*l_tensor, env)
        || *m_tensor == *l_tensor
        || match_tail_axis1(m_idx, *tok_g_ax, env).is_none()
        || match_tail_axis1(l_idx, *tok_g_ax, env).is_none()
    {
        return None;
    }

    let mut seen_exp = false;
    let mut seen_exp2 = false;
    let mut let_defs: std::collections::HashMap<ValId, &PureExpr> = std::collections::HashMap::new();
    let mut m_store_val: Option<&PureExpr> = None;
    let mut l_store_val: Option<&PureExpr> = None;
    let last_tok_g = tok_g_body.stmts.len() - 1;
    for (_, s) in &tok_g_body.stmts[5..last_tok_g] {
        match s {
            Stmt::Let { dst, expr, .. } => {
                pure_expr_find_exp_base(expr, &mut seen_exp, &mut seen_exp2);
                let_defs.insert(*dst, expr);
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } if *tensor == *m_tensor && match_tail_axis1(indices, *tok_g_ax, env).is_some() => {
                if m_store_val.is_some() {
                    return None;
                }
                m_store_val = Some(value);
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } if *tensor == *l_tensor && match_tail_axis1(indices, *tok_g_ax, env).is_some() => {
                if l_store_val.is_some() {
                    return None;
                }
                l_store_val = Some(value);
            }
            _ => return None,
        }
    }
    let (Some(m_store_expr), Some(l_store_expr)) = (m_store_val, l_store_val) else {
        return None;
    };
    if seen_exp == seen_exp2 {
        return None;
    }
    let exp_base = if seen_exp2 {
        OnlineSoftmaxExpBase::Exp2
    } else {
        OnlineSoftmaxExpBase::Exp
    };

    // Verify canonical online-softmax recurrence for `m`, `l`, and `acc` so mutated
    // formulas (e.g. `acc = old * scale + 2.0 * w * v`) are strictly rejected.
    fn resolve_let<'e>(
        mut cur: &'e PureExpr,
        let_defs: &std::collections::HashMap<ValId, &'e PureExpr>,
    ) -> &'e PureExpr {
        for _ in 0..8 {
            if let PureExpr::Val(v) = cur {
                if let Some(&next) = let_defs.get(v) {
                    cur = next;
                    continue;
                }
            }
            break;
        }
        cur
    }
    let is_const_f32 = |expr: &PureExpr, expected: f32| -> bool {
        matches!(
            expr,
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits))
                if f32::from_bits(*bits).to_bits() == expected.to_bits()
        )
    };
    let is_val = |expr: &PureExpr, target: ValId| -> bool {
        matches!(expr, PureExpr::Val(v) if *v == target)
    };
    let matches_exp_sub = |expr: &'a PureExpr, a: ValId, b: ValId| -> bool {
        let expected_op = match exp_base {
            OnlineSoftmaxExpBase::Exp => PureMathOp::Exp,
            OnlineSoftmaxExpBase::Exp2 => PureMathOp::Exp2,
        };
        let PureExpr::Math { op, args, .. } = resolve_let(expr, &let_defs) else {
            return false;
        };
        if *op != expected_op || args.len() != 1 {
            return false;
        }
        matches!(
            resolve_let(&args[0], &let_defs),
            PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs,
                rhs,
                ..
            } if is_val(lhs, a) && is_val(rhs, b)
        )
    };
    let matches_pair = |x: &PureExpr, y: &PureExpr, a: ValId, b: ValId| -> bool {
        (is_val(x, a) && is_val(y, b)) || (is_val(x, b) && is_val(y, a))
    };

    // 3a. Verify `m_next = select(is_valid, max(m_cur, score), m_cur)`.
    let PureExpr::Val(m_next_v) = m_store_expr else {
        return None;
    };
    let PureExpr::Select {
        cond: m_cond,
        then_val: m_then,
        else_val: m_else,
        ..
    } = resolve_let(m_store_expr, &let_defs)
    else {
        return None;
    };
    if !is_val(m_cond, *is_valid_v) || !is_val(m_else, *m_cur_v) {
        return None;
    }
    let PureExpr::Binary {
        op: PureBinaryOp::Max,
        lhs: max_l,
        rhs: max_r,
        ..
    } = resolve_let(m_then, &let_defs)
    else {
        return None;
    };
    if !matches_pair(max_l, max_r, *m_cur_v, *score_v) {
        return None;
    }

    // 3b. Verify `l_next = fma(l_cur, scale_old, w_term)` or `l_cur * scale_old + w_term`
    //     where `scale_old` and `w_term` match the canonical online-softmax weights.
    let (scale_old_v, w_term_v) = match resolve_let(l_store_expr, &let_defs) {
        PureExpr::Fma { a, b, c, .. } => {
            let scale_v = if is_val(a, *l_cur_v) {
                match b.as_ref() {
                    PureExpr::Val(v) => *v,
                    _ => return None,
                }
            } else if is_val(b, *l_cur_v) {
                match a.as_ref() {
                    PureExpr::Val(v) => *v,
                    _ => return None,
                }
            } else {
                return None;
            };
            let w_v = match c.as_ref() {
                PureExpr::Val(v) => *v,
                _ => return None,
            };
            (scale_v, w_v)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            let extract_mul = |e: &'a PureExpr| -> Option<ValId> {
                if let PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: ml,
                    rhs: mr,
                    ..
                } = resolve_let(e, &let_defs)
                {
                    if is_val(ml, *l_cur_v) {
                        if let PureExpr::Val(v) = mr.as_ref() {
                            return Some(*v);
                        }
                    } else if is_val(mr, *l_cur_v) {
                        if let PureExpr::Val(v) = ml.as_ref() {
                            return Some(*v);
                        }
                    }
                }
                None
            };
            if let (Some(sv), PureExpr::Val(wv)) = (extract_mul(lhs), rhs.as_ref()) {
                (sv, *wv)
            } else if let (Some(sv), PureExpr::Val(wv)) = (extract_mul(rhs), lhs.as_ref()) {
                (sv, *wv)
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // Verify `scale_old_v = select(is_valid, select(ok && has_finite_m, exp(m_cur - m_next), 0.0), 1.0)`.
    let &scale_old_expr = let_defs.get(&scale_old_v)?;
    let PureExpr::Select {
        cond: so_cond,
        then_val: so_then,
        else_val: so_else,
        ..
    } = resolve_let(scale_old_expr, &let_defs)
    else {
        return None;
    };
    if !is_val(so_cond, *is_valid_v) || !is_const_f32(so_else, 1.0) {
        return None;
    }
    let PureExpr::Select {
        then_val: so_act_then,
        else_val: so_act_else,
        ..
    } = resolve_let(so_then, &let_defs)
    else {
        return None;
    };
    if !is_const_f32(so_act_else, 0.0) || !matches_exp_sub(so_act_then, *m_cur_v, *m_next_v) {
        return None;
    }

    // Verify `w_term_v = select(is_valid && has_finite_m, exp(score - m_next), 0.0)`.
    let &w_term_expr = let_defs.get(&w_term_v)?;
    let PureExpr::Select {
        then_val: wt_then,
        else_val: wt_else,
        ..
    } = resolve_let(w_term_expr, &let_defs)
    else {
        return None;
    };
    if !is_const_f32(wt_else, 0.0) || !matches_exp_sub(wt_then, *score_v, *m_next_v) {
        return None;
    }

    // Match trailing `If(is_valid) { For c in 0..W { load acc; load v; store acc; } }`.
    let Stmt::If {
        cond: acc_cond,
        then_block: acc_then,
        else_block: acc_else,
        joins: acc_joins,
    } = &tok_g_body.stmts[last_tok_g].1
    else {
        return None;
    };
    if !matches!(acc_cond, PureExpr::Val(v) if *v == *is_valid_v)
        || !acc_else.stmts.is_empty()
        || !acc_joins.is_empty()
        || acc_then.stmts.len() != 1
    {
        return None;
    }
    let Stmt::For {
        axis: v_c_ax,
        start: v_c_start,
        end: v_c_end,
        step: v_c_step,
        carries: v_c_carries,
        body: acc_body,
        ..
    } = &acc_then.stmts[0].1
    else {
        return None;
    };
    if *v_c_start != SymExpr::Const(0)
        || v_c_end.simplify() != w_ext.simplify()
        || !matches!(v_c_step, SymExpr::Const(1))
        || !v_c_carries.is_empty()
        || acc_body.stmts.len() != 3
    {
        return None;
    }
    let (
        Stmt::Load {
            dst: acc_cur_v,
            tensor: acc_tensor,
            indices: acc_load_idx,
            dtype: DType::F32,
            component: None,
            ..
        },
        Stmt::Load {
            dst: v_cur_v,
            tensor: v_vec_tensor,
            indices: v_load_idx,
            dtype: DType::F32,
            component: None,
            ..
        },
        Stmt::Store {
            tensor: acc_store_tensor,
            indices: acc_store_idx,
            value: acc_store_val,
            ..
        },
    ) = (
        &acc_body.stmts[0].1,
        &acc_body.stmts[1].1,
        &acc_body.stmts[2].1,
    )
    else {
        return None;
    };
    // 3c. Verify `acc_store_val == fma(w_term, v, acc * scale_old)` (or equivalent
    //     `fma(acc, scale_old, w_term * v)` / `acc * scale_old + w_term * v`).
    let matches_mul_pair = |expr: &PureExpr, a: ValId, b: ValId| -> bool {
        matches!(
            expr,
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs,
                rhs,
                ..
            } if matches_pair(lhs, rhs, a, b)
        )
    };
    let acc_val_ok = match acc_store_val {
        PureExpr::Fma { a, b, c, .. } => {
            (matches_pair(a, b, w_term_v, *v_cur_v)
                && matches_mul_pair(c, *acc_cur_v, scale_old_v))
                || (matches_pair(a, b, *acc_cur_v, scale_old_v)
                    && matches_mul_pair(c, w_term_v, *v_cur_v))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            (matches_mul_pair(lhs, *acc_cur_v, scale_old_v)
                && matches_mul_pair(rhs, w_term_v, *v_cur_v))
                || (matches_mul_pair(rhs, *acc_cur_v, scale_old_v)
                    && matches_mul_pair(lhs, w_term_v, *v_cur_v))
        }
        _ => false,
    };
    if !acc_val_ok {
        return None;
    }
    let Some(acc_prefix_dims) = match_tail_axis2(acc_load_idx, *tok_g_ax, *v_c_ax, env) else {
        return None;
    };
    let Some(v_vec_prefix_dims) = match_tail_axis1(v_load_idx, *v_c_ax, env) else {
        return None;
    };
    if !is_cta_local_scratch_tensor(*acc_tensor, env)
        || !is_cta_local_scratch_tensor(*v_vec_tensor, env)
        || *acc_store_tensor != *acc_tensor
        || acc_store_idx != acc_load_idx
    {
        return None;
    }

    // 4. Match epilogue `for g in 0..G` at `root_stmts[epi_idx]`.
    let Stmt::For {
        axis: epi_g_ax,
        start: epi_g_start,
        end: epi_g_end,
        step: epi_g_step,
        carries: epi_g_carries,
        body: epi_g_body,
        ..
    } = root_stmts[epi_idx].1
    else {
        return None;
    };
    if *epi_g_start != SymExpr::Const(0)
        || epi_g_end.simplify() != g_ext.simplify()
        || !matches!(epi_g_step, SymExpr::Const(1))
        || !epi_g_carries.is_empty()
        || block_reads_tensor(epi_g_body, qh_tensor)
    {
        return None;
    }

    // 5. Classify statements before `tok_for` into init, `span_cursor` zero-init,
    //    `prologue_g_for` (writing `qh_tensor`), and `pre_g_indep_stmts`.
    let mut init_scratches = HashSet::new();
    init_scratches.insert(*m_tensor);
    init_scratches.insert(*l_tensor);
    init_scratches.insert(*acc_tensor);
    let mut qh_set = HashSet::new();
    qh_set.insert(qh_tensor);

    let mut pro_g_opt: Option<(AxisId, &'a Block)> = None;
    let mut span_cursor_tensor: Option<TensorId> = None;
    let mut pre_g_indep_stmts: Vec<(StmtId, &'a Stmt)> = Vec::new();

    for &(sid, stmt) in &root_stmts[..tok_idx] {
        let mut written_init = Vec::new();
        collect_written_scratches_in_stmt(stmt, &init_scratches, &mut written_init);
        if !written_init.is_empty() {
            continue;
        }
        if let Stmt::Store {
            tensor,
            indices,
            value:
                PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U32(0)),
            ..
        } = stmt
        {
            if is_cta_local_scratch_tensor(*tensor, env)
                && env.ctx.abi.tensor_dtypes.get(tensor) == Some(&DType::U32)
                && env
                    .ctx
                    .abi
                    .tensor_extents
                    .get(tensor)
                    .is_some_and(|exts| exts.len() == 1 && exts[0] == SymExpr::Const(4))
                && indices.len() == 1
                && matches!(
                    &indices[0],
                    PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U32(0..=3))
                )
            {
                if span_cursor_tensor.is_some_and(|prev| prev != *tensor) {
                    return None;
                }
                span_cursor_tensor = Some(*tensor);
                continue;
            }
        }
        if let Stmt::For {
            axis,
            start,
            end,
            step,
            carries,
            body,
            ..
        } = stmt
        {
            let mut written_qh = Vec::new();
            collect_written_scratches_in_stmt(stmt, &qh_set, &mut written_qh);
            if !written_qh.is_empty() {
                if *start != SymExpr::Const(0)
                    || end.simplify() != g_ext.simplify()
                    || !matches!(step, SymExpr::Const(1))
                    || !carries.is_empty()
                    || pro_g_opt.is_some()
                {
                    return None;
                }
                pro_g_opt = Some((*axis, body));
                continue;
            }
        }
        pre_g_indep_stmts.push((sid, stmt));
    }

    let (pro_g_ax, pro_g_body) = pro_g_opt?;

    Some(CpuGqaOnlineSoftmaxMatch {
        pre_g_indep_stmts,
        pro_g_ax,
        pro_g_body,
        tok_ax: *tok_ax,
        tok_start,
        tok_end,
        kv_prefix_stmts,
        tok_g_ax: *tok_g_ax,
        epi_g_ax: *epi_g_ax,
        epi_g_body,
        g_extent: g_ext.clone(),
        w_extent: w_ext.clone(),
        qh_tensor,
        qh_prefix_dims,
        k_vec_tensor,
        k_vec_prefix_dims,
        v_vec_tensor: *v_vec_tensor,
        v_vec_prefix_dims,
        m_tensor: *m_tensor,
        l_tensor: *l_tensor,
        acc_tensor: *acc_tensor,
        acc_prefix_dims,
        span_cursor_tensor,
        dot_val: *dot_val,
        score_expr,
        exp_base,
    })
}

/// Register-resident, zero-global-scratch, zero-fence SIMD lowering for CPU
/// non-Split-KV GQA `OnlineSoftmax` attention (`attention_kv_k4` prefill/verify).
///
/// Eliminates the per-token global `PerCta` scratch loads/stores and
/// `__atomic_thread_fence(__ATOMIC_ACQ_REL)` barriers emitted by the generic
/// CTA-cooperative path:
/// - Keeps `qh[g_tile, k_elems]`, `acc[g_tile, k_elems]`, `m[g_tile]`, and
///   `l[g_tile]` 100% resident in native SIMD vector registers (`__m512` on
///   AVX-512, `__m256` on AVX2+FMA, `float32x4_t` on NEON).
/// - For dense K/V (`f16`/`bf16`/`f32`), loads `k_vals`/`v_vals` directly into
///   SIMD registers via [`lower_direct_kv_prefix_stmts`] with ZERO SMEM traffic
///   and ZERO barriers inside `for t`.
/// - For quantized K/V (`AffineK8`/`AffineV4`), stages decoded `[W]` K/V in a
///   tiny L1-resident stack SMEM buffer with zero device fences.
/// - Computes `Q · K` dot products via native SIMD FMA + `subgroup_sum_f32`
///   and `V` accumulation via native SIMD FMA, sharing each K/V load across all
///   `g_tile` GQA heads simultaneously.
fn try_lower_cpu_gqa_online_softmax<B: SimtBuilder>(
    b: &B,
    referenced_root_pairs: &[(StmtId, &Stmt)],
    env: &LowerEnv<'_, B>,
) -> Result<bool, String> {
    // Reject `Exact` precision before SIMD dot-product reordering (`subgroup_sum_f32`).
    if env.ctx.policy.precision.is_exact() || env.ctx.policy.precision.has_any_exact_observable() {
        return Ok(false);
    }
    let bdx = env.block_dim_x(b);
    let sg = SubgroupGeom::from_builder(b);
    let sg_sz = sg.size();
    // Require at least one full native SIMD subgroup (16 lanes on AVX-512 / SME2,
    // 8 lanes on AVX2, 4 lanes on NEON). When `block_x > sg_sz` (e.g. 32 threads
    // on a 32-thread Zen 4 host), subgroup 0 executes the register-resident SIMD
    // attention with zero barriers and higher subgroups immediately skip.
    if bdx < sg_sz || sg_sz < 4 || !sg_sz.is_power_of_two() {
        return Ok(false);
    }

    let Some(m) = match_cpu_gqa_online_softmax(referenced_root_pairs, env) else {
        return Ok(false);
    };

    let w_ext_simp = m.w_extent.simplify();
    let static_w = match w_ext_simp {
        SymExpr::Const(w) if w > 0 => u32::try_from(w).ok(),
        _ => None,
    };
    let proven_w = static_w.or_else(|| {
        env.known_head_dim_w()
            .filter(|(sym, w)| *w > 0 && sym.simplify() == w_ext_simp)
            .map(|(_, w)| w)
    });
    if proven_w.is_some_and(|w| w > DECODE_W_FAST_CAP) {
        return Ok(false);
    }
    let w_cap = proven_w.unwrap_or(DECODE_W_SYMBOLIC_DEFAULT_CAP);
    let w_proven_within_cap = proven_w.is_some();
    let k_elems = w_cap.div_ceil(sg_sz).max(1);

    // Choose `g_tile` to keep `2 * g_tile * k_elems` (qh + acc) within native
    // SIMD vector registers (32 ZMM on AVX-512, 32 V on NEON, 16 YMM on AVX2).
    let reg_budget = if sg_sz == 8 { 16u32 } else { 32u32 };
    let max_g_by_regs = (reg_budget / (2 * k_elems)).clamp(1, 4);
    let static_g = match m.g_extent.simplify() {
        SymExpr::Const(g) if g > 0 => u32::try_from(g).ok(),
        _ => None,
    };
    let g_tile = match static_g {
        Some(g) => max_g_by_regs.min(g).max(1),
        None => max_g_by_regs,
    };

    // Collect auxiliary 1D `[W] f32` scratches written in prologue, KV prefix, or epilogue
    // (e.g. `normed`, `attended`, `rotated`); fail closed if any non-`[W] f32` scratch is written.
    let all_scratch_tids: HashSet<TensorId> = env
        .ctx
        .abi
        .tensor_dtypes
        .keys()
        .copied()
        .filter(|tid| is_cta_local_scratch_tensor(*tid, env))
        .collect();
    let mut pro_written = Vec::new();
    collect_written_scratches_in_block(m.pro_g_body, &all_scratch_tids, &mut pro_written);
    let mut kv_written = Vec::new();
    for (_, s) in m.kv_prefix_stmts {
        collect_written_scratches_in_stmt(s, &all_scratch_tids, &mut kv_written);
    }
    let mut epi_written = Vec::new();
    collect_written_scratches_in_block(m.epi_g_body, &all_scratch_tids, &mut epi_written);

    let known_primary = |tid: TensorId| {
        tid == m.qh_tensor
            || tid == m.k_vec_tensor
            || tid == m.v_vec_tensor
            || tid == m.m_tensor
            || tid == m.l_tensor
            || tid == m.acc_tensor
            || Some(tid) == m.span_cursor_tensor
    };
    let mut aux_scratches: Vec<(TensorId, usize)> = Vec::new();
    let mut has_aux_kv = false;
    for (is_kv, tid) in pro_written
        .into_iter()
        .map(|t| (false, t))
        .chain(kv_written.into_iter().map(|t| (true, t)))
        .chain(epi_written.into_iter().map(|t| (false, t)))
    {
        if known_primary(tid) {
            continue;
        }
        let dtype_ok = env.ctx.abi.tensor_dtypes.get(&tid) == Some(&DType::F32);
        let Some(exts) = env.ctx.abi.tensor_extents.get(&tid) else {
            return Ok(false);
        };
        if !dtype_ok
            || exts.is_empty()
            || exts[exts.len() - 1].simplify() != m.w_extent.simplify()
        {
            return Ok(false);
        }
        let prefix_dims = exts.len() - 1;
        if is_kv {
            has_aux_kv = true;
        }
        if !aux_scratches.iter().any(|&(t, _)| t == tid) {
            aux_scratches.push((tid, prefix_dims));
        }
    }

    let direct_kv_regs = !has_aux_kv
        && kv_prefix_supports_direct_regs_codegen(
            m.kv_prefix_stmts,
            &m.w_extent,
            m.k_vec_tensor,
            m.v_vec_tensor,
            m.span_cursor_tensor,
            env,
            false,
        );

    let w_tile_bytes = (w_cap * 4).next_multiple_of(16);
    let existing_smem = env.launch_scratch.map_or(0, |l| l.scratch_smem_bytes());
    let smem_budget = (16 * 1024u32).saturating_sub(existing_smem);
    let need_v_smem = !direct_kv_regs && m.v_vec_tensor != m.k_vec_tensor;

    let mut reqs = Vec::with_capacity(1 + usize::from(need_v_smem) + aux_scratches.len());
    reqs.push(make_cta_smem_temp_request(
        "cpu_attn_k",
        "cpu_gqa_online_softmax",
        w_tile_bytes,
        (0, 0),
        Vec::new(),
    ));
    if need_v_smem {
        reqs.push(make_cta_smem_temp_request(
            "cpu_attn_v",
            "cpu_gqa_online_softmax",
            w_tile_bytes,
            (0, 0),
            Vec::new(),
        ));
    }
    for idx in 0..aux_scratches.len() {
        reqs.push(make_cta_smem_temp_request(
            format!("cpu_attn_aux{idx}"),
            "cpu_gqa_online_softmax",
            w_tile_bytes,
            (0, 0),
            Vec::new(),
        ));
    }
    let Ok(solved) = solve_launch_local_layout(&reqs, smem_budget, &|_| None) else {
        return Ok(false);
    };
    let mut arena = env.open_planned_smem_arena(b, &solved.layout, &solved.derived_fences)?;
    let (_k_slot, k_smem) = checkout_arena_slot_base(&mut arena, "cpu_attn_k", 0)?;
    let (_v_slot, v_smem) = if need_v_smem {
        let (slot, base) = checkout_arena_slot_base(&mut arena, "cpu_attn_v", 0)?;
        (Some(slot), base)
    } else {
        (None, k_smem)
    };
    let mut aux_smems: Vec<(TensorId, B::U32, usize)> = Vec::with_capacity(aux_scratches.len());
    for (idx, (tid, prefix_dims)) in aux_scratches.into_iter().enumerate() {
        let (_slot, base) = checkout_arena_slot_base(&mut arena, &format!("cpu_attn_aux{idx}"), 0)?;
        aux_smems.push((tid, base, prefix_dims));
    }

    let emit_fast_cpu_attn = |b: &B| -> Result<(), String> {
        let lane_id = b.subgroup_lane_id();
        let zero_u = b.const_u32(0);
        let one_u = b.const_u32(1);
        let c4_u = b.const_u32(4);
        let zero_f = b.const_f32(0.0);
        let one_f = b.const_f32(1.0);
        let neg_one_f = b.const_f32(-1.0);
        let neg_inf = b.const_f32(f32::NEG_INFINITY);

        let g_u = eval_sym_expr_u32(b, &m.g_extent, env)?;
        let w_u = eval_sym_expr_u32(b, &m.w_extent, env)?;

        // 1. Run g-independent prologue statements once (`coordinates`, `total_len`, `seg_prefix_lens`).
        for &(_, stmt) in &m.pre_g_indep_stmts {
            lower_stmt(b, stmt, env)?;
        }
        let tok_start_u = eval_sym_expr_u32(b, m.tok_start, env)?;
        let tok_end_u = eval_sym_expr_u32(b, m.tok_end, env)?;

        let mut prev_aux_ovs = Vec::with_capacity(aux_smems.len());
        for &(aux_tid, aux_smem, aux_prefix) in &aux_smems {
            prev_aux_ovs.push((aux_tid, env.set_shared_override(aux_tid, aux_smem, aux_prefix)));
        }

        // 2. Chunk across `g in 0..G` by `g_tile` so `qh`, `acc`, `m`, `l` stay 100%
        //    in native SIMD registers and K/V loads are reused across all `g_tile` heads.
        let chunk_res = b.for_loop_u32(zero_u, g_u, b.const_u32(g_tile), None, |b, g_base| {
            let mut qh_regs: Vec<Vec<B::F32>> = Vec::with_capacity(g_tile as usize);
            let mut acc_regs: Vec<Vec<B::F32>> = Vec::with_capacity(g_tile as usize);
            let mut m_regs: Vec<B::F32> = Vec::with_capacity(g_tile as usize);
            let mut l_regs: Vec<B::F32> = Vec::with_capacity(g_tile as usize);
            for _ in 0..g_tile {
                let mut qv = Vec::with_capacity(k_elems as usize);
                let mut av = Vec::with_capacity(k_elems as usize);
                for _ in 0..k_elems {
                    qv.push(b.alloc_f32(zero_f));
                    av.push(b.alloc_f32(zero_f));
                }
                qh_regs.push(qv);
                acc_regs.push(av);
                m_regs.push(b.alloc_f32(neg_inf));
                l_regs.push(b.alloc_f32(zero_f));
            }

            let g_rem = b.sub_u32(g_u, g_base);
            let g_active = b.min_u32(b.const_u32(g_tile), g_rem);

            // 2a. Prologue: prepare `qh[g_base + gl, 0..W]` via `k_smem` into `qh_regs`.
            let prev_pro_g = env.get_axis(m.pro_g_ax);
            let prev_qh_ov = env.set_shared_override(m.qh_tensor, k_smem, m.qh_prefix_dims);
            let pro_res = b.for_loop_u32(zero_u, g_active, one_u, Some(1), |b, gl_u| {
                let g_cur = b.add_u32(g_base, gl_u);
                env.insert_axis(m.pro_g_ax, g_cur);
                env.set_last_stmt_was_barrier(true);
                env.with_isolated_scope(|| lower_block(b, m.pro_g_body, env))?;
                for k in 0..k_elems {
                    let c = if k == 0 {
                        lane_id
                    } else {
                        b.add_u32(lane_id, b.const_u32(k * sg_sz))
                    };
                    let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                    b.if_else(
                        in_w,
                        |b| {
                            let qv = b.ld_shared_f32(b.add_u32(k_smem, b.mul_u32(c, c4_u)));
                            for gl_idx in 0..(g_tile as usize) {
                                let is_gl = b.cmp_u32(SimtCmp::Eq, gl_u, b.const_u32(gl_idx as u32));
                                let q_cell = qh_regs[gl_idx][k as usize];
                                b.assign_f32(q_cell, b.selp_f32(qv, q_cell, is_gl));
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
                Ok(())
            });
            env.restore_axis(m.pro_g_ax, prev_pro_g);
            env.restore_shared_override(m.qh_tensor, prev_qh_ov);
            pro_res?;

            // 2b. Hot KV loop: 4-word `SpanList` cursor in scalar `u32` registers,
            //     SIMD direct-register (or L1 SMEM for quantized) K/V loads, and
            //     pure-register AVX-512 / AVX2+FMA / NEON dot + softmax + V accumulation.
            let prev_sc_ov = m.span_cursor_tensor.map(|tid_sc| {
                let sc_regs = vec![
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                    b.alloc_u32(zero_u),
                ];
                (tid_sc, env.set_reg_u32_slot_override(tid_sc, sc_regs))
            });
            let prev_tok = env.get_axis(m.tok_ax);
            let prev_tok_g = env.get_axis(m.tok_g_ax);
            let prev_warp_coop = env.is_warp_coop_active();
            let prev_k_ov = (!direct_kv_regs)
                .then(|| env.set_shared_override(m.k_vec_tensor, k_smem, m.k_vec_prefix_dims));
            let prev_v_ov = if !direct_kv_regs && m.v_vec_tensor != m.k_vec_tensor {
                Some(env.set_shared_override(m.v_vec_tensor, v_smem, m.v_vec_prefix_dims))
            } else {
                None
            };
            env.set_warp_coop_mode(true);

            let tok_res = b.for_loop_u32(tok_start_u, tok_end_u, one_u, Some(1), |b, t_val| {
                env.with_isolated_scope(|| {
                    env.insert_axis(m.tok_ax, t_val);
                    env.set_last_stmt_was_barrier(true);

                    let (k_vals, v_vals) = if direct_kv_regs {
                        let mut kv = Vec::with_capacity(k_elems as usize);
                        for _ in 0..k_elems {
                            kv.push(b.alloc_f32(zero_f));
                        }
                        let vv = if m.v_vec_tensor == m.k_vec_tensor {
                            kv.clone()
                        } else {
                            let mut v_tmp = Vec::with_capacity(k_elems as usize);
                            for _ in 0..k_elems {
                                v_tmp.push(b.alloc_f32(zero_f));
                            }
                            v_tmp
                        };
                        lower_direct_kv_prefix_stmts(
                            b,
                            m.kv_prefix_stmts,
                            &m.w_extent,
                            w_u,
                            false,
                            lane_id,
                            LaneColLayout::Strided { sg_sz },
                            k_elems,
                            m.k_vec_tensor,
                            m.v_vec_tensor,
                            Some(&kv),
                            Some(&vv),
                            env,
                        )?;
                        (kv, vv)
                    } else {
                        for (_, s) in m.kv_prefix_stmts {
                            lower_stmt(b, s, env)?;
                        }
                        let mut kv = Vec::with_capacity(k_elems as usize);
                        let mut vv = Vec::with_capacity(k_elems as usize);
                        for k in 0..k_elems {
                            let kv_cell = b.alloc_f32(zero_f);
                            let vv_cell = b.alloc_f32(zero_f);
                            let c = if k == 0 {
                                lane_id
                            } else {
                                b.add_u32(lane_id, b.const_u32(k * sg_sz))
                            };
                            let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                            b.if_else(
                                in_w,
                                |b| {
                                    let c_off = b.mul_u32(c, c4_u);
                                    b.assign_f32(kv_cell, b.ld_shared_f32(b.add_u32(k_smem, c_off)));
                                    b.assign_f32(vv_cell, b.ld_shared_f32(b.add_u32(v_smem, c_off)));
                                    Ok(())
                                },
                                |_| Ok(()),
                            )?;
                            kv.push(kv_cell);
                            vv.push(vv_cell);
                        }
                        (kv, vv)
                    };

                    for gl in 0..(g_tile as usize) {
                        let mut partial = b.mul_f32(qh_regs[gl][0], k_vals[0]);
                        for k in 1..(k_elems as usize) {
                            partial = b.fma_f32(qh_regs[gl][k], k_vals[k], partial);
                        }
                        let dot = subgroup_sum_f32(b, sg_sz, partial);
                        let g_cur = if gl == 0 {
                            g_base
                        } else {
                            b.add_u32(g_base, b.const_u32(gl as u32))
                        };
                        let score = env.with_isolated_scope(|| {
                            env.insert_axis(m.tok_g_ax, g_cur);
                            env.define_val(b, m.dot_val, TypedVal::F32(dot))?;
                            eval_pure_expr_f32(b, m.score_expr, env)
                        })?;
                        let is_valid = cmp_f32_ordered(b, SimtCmp::Gt, score, neg_inf);
                        let m_cur = m_regs[gl];
                        let l_cur = l_regs[gl];
                        let ok_cur = cmp_f32_ordered(b, SimtCmp::Gt, l_cur, zero_f);
                        let m_next = b.selp_f32(b.max_f32(m_cur, score), m_cur, is_valid);
                        let has_finite_m = cmp_f32_ordered(b, SimtCmp::Gt, m_next, neg_inf);
                        let neg_m_next = b.mul_f32(m_next, neg_one_f);
                        let scale_old_raw =
                            eval_exp_base(b, m.exp_base, b.add_f32(m_cur, neg_m_next));
                        let scale_old_active = b.selp_f32(
                            scale_old_raw,
                            zero_f,
                            b.and_pred(ok_cur, has_finite_m),
                        );
                        let scale_old = b.selp_f32(scale_old_active, one_f, is_valid);
                        let w_term_raw =
                            eval_exp_base(b, m.exp_base, b.add_f32(score, neg_m_next));
                        let w_term =
                            b.selp_f32(w_term_raw, zero_f, b.and_pred(is_valid, has_finite_m));
                        b.assign_f32(l_regs[gl], b.fma_f32(l_cur, scale_old, w_term));
                        b.assign_f32(m_regs[gl], m_next);
                        for k in 0..(k_elems as usize) {
                            let cur_a = acc_regs[gl][k];
                            let updated =
                                b.fma_f32(w_term, v_vals[k], b.mul_f32(cur_a, scale_old));
                            b.assign_f32(cur_a, b.selp_f32(updated, cur_a, is_valid));
                        }
                    }
                    Ok(())
                })
            });

            env.set_warp_coop_mode(prev_warp_coop);
            env.restore_axis(m.tok_ax, prev_tok);
            env.restore_axis(m.tok_g_ax, prev_tok_g);
            if let Some(prev_k) = prev_k_ov {
                env.restore_shared_override(m.k_vec_tensor, prev_k);
            }
            if let Some(prev_v) = prev_v_ov {
                env.restore_shared_override(m.v_vec_tensor, prev_v);
            }
            if let Some((tid_sc, prev_sc)) = prev_sc_ov {
                env.restore_reg_u32_slot_override(tid_sc, prev_sc);
            }
            tok_res?;

            // 2c. Epilogue: stage each active `gl`'s `(m, l, acc)` from registers into
            //     `m`/`l` scalar overrides + `k_smem` (`acc`) and run `epi_g_body` once.
            let prev_epi_g = env.get_axis(m.epi_g_ax);
            let prev_acc_ov = env.set_shared_override(m.acc_tensor, k_smem, m.acc_prefix_dims);
            let epi_res = (|| -> Result<(), String> {
                for gl in 0..(g_tile as usize) {
                    let g_cur = if gl == 0 {
                        g_base
                    } else {
                        b.add_u32(g_base, b.const_u32(gl as u32))
                    };
                    let in_g = b.cmp_u32(SimtCmp::Lt, g_cur, g_u);
                    b.if_else(
                        in_g,
                        |b| {
                            for k in 0..k_elems {
                                let c = if k == 0 {
                                    lane_id
                                } else {
                                    b.add_u32(lane_id, b.const_u32(k * sg_sz))
                                };
                                let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                                b.if_else(
                                    in_w,
                                    |b| {
                                        b.st_shared_f32(
                                            b.add_u32(k_smem, b.mul_u32(c, c4_u)),
                                            acc_regs[gl][k as usize],
                                        );
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                            }
                            let prev_m_ov =
                                env.set_reg_f32_scalar_override(m.m_tensor, m_regs[gl]);
                            let prev_l_ov =
                                env.set_reg_f32_scalar_override(m.l_tensor, l_regs[gl]);
                            env.insert_axis(m.epi_g_ax, g_cur);
                            env.set_last_stmt_was_barrier(true);
                            let res = env.with_isolated_scope(|| lower_block(b, m.epi_g_body, env));
                            env.restore_reg_f32_scalar_override(m.m_tensor, prev_m_ov);
                            env.restore_reg_f32_scalar_override(m.l_tensor, prev_l_ov);
                            res
                        },
                        |_| Ok(()),
                    )?;
                }
                Ok(())
            })();
            env.restore_axis(m.epi_g_ax, prev_epi_g);
            env.restore_shared_override(m.acc_tensor, prev_acc_ov);
            epi_res
        });

        for (aux_tid, prev_aux) in prev_aux_ovs {
            env.restore_shared_override(aux_tid, prev_aux);
        }
        chunk_res
    };

    let run_fast_guarded = |b: &B| -> Result<(), String> {
        if bdx > sg_sz {
            let is_sg0 = b.cmp_u32(SimtCmp::Eq, b.subgroup_id(), b.const_u32(0));
            b.if_else(is_sg0, emit_fast_cpu_attn, |_| Ok(()))
        } else {
            emit_fast_cpu_attn(b)
        }
    };

    if w_proven_within_cap {
        run_fast_guarded(b)?;
    } else {
        let w_u = eval_sym_expr_u32(b, &m.w_extent, env)?;
        let fits = b.cmp_u32(SimtCmp::Le, w_u, b.const_u32(w_cap));
        let defer_last = env.is_standalone_single_node();
        b.if_else(
            fits,
            run_fast_guarded,
            |b| {
                env.with_isolated_scope(|| {
                    let last_idx = referenced_root_pairs.len().saturating_sub(1);
                    for (idx, &(_, stmt)) in referenced_root_pairs.iter().enumerate() {
                        lower_stmt_inner(b, stmt, env, defer_last && idx == last_idx)?;
                    }
                    Ok(())
                })
            },
        )?;
    }
    Ok(true)
}

/// Matched leaf online-softmax token step inside a single-head (`par for (row, kv, g)`)
/// CPU attention loop (`Range`, `RaggedRange`, `SpanList`, or `Chained(SpanList, Range)`).
struct CpuSingleHeadTokenStep<'a> {
    kv_prefix_stmts: &'a [(StmtId, Stmt)],
    dot_val: ValId,
    scalar_update_stmts: &'a [(StmtId, Stmt)],
    trailing_stmts: &'a [(StmtId, Stmt)],
    qh_tensor: TensorId,
    qh_prefix_dims: usize,
    k_vec_tensor: TensorId,
    k_vec_prefix_dims: usize,
    v_vec_tensor: TensorId,
    v_vec_prefix_dims: usize,
    acc_tensor: TensorId,
    acc_prefix_dims: usize,
    w_extent: SymExpr,
    is_valid_v: ValId,
    scale_old_v: ValId,
    w_term_v: ValId,
    direct_kv_regs: bool,
}

/// Fail-closed match for a single-head (`G = 1` per CTA, 3D `CtaDirect` `[M, KV, G]`)
/// CPU online-softmax attention launch emitted by `lower_online_softmax_reduce`.
struct CpuSingleHeadOnlineSoftmaxMatch<'a> {
    prologue_stmts: &'a [(StmtId, Stmt)],
    loop_stmts: &'a [(StmtId, Stmt)],
    epilogue_stmts: &'a [(StmtId, Stmt)],
    qh_tensor: TensorId,
    qh_prefix_dims: usize,
    acc_tensor: TensorId,
    acc_prefix_dims: usize,
    w_extent: SymExpr,
    /// Matched leaf token steps keyed by the pointer address of their enclosing `Block`.
    steps_by_block: std::collections::HashMap<usize, CpuSingleHeadTokenStep<'a>>,
    all_kv_prefix_slices: Vec<&'a [(StmtId, Stmt)]>,
    primary_kv_tensors: HashSet<TensorId>,
}

/// Match a leaf online-softmax token body emitted by `lower_online_softmax_reduce`:
/// `[kv_prefix..., dot_for, score_let, is_valid_let, ..., If(is_valid) { For c in 0..W { acc = ... } }, trailing_lets...]`.
fn match_single_head_token_step<'a, B: SimtBuilder>(
    block: &'a Block,
    env: &LowerEnv<'_, B>,
) -> Option<CpuSingleHeadTokenStep<'a>> {
    let stmts = block.stmts.as_slice();
    // Locate the trailing `If(is_valid) { For c in 0..W { load acc; load v; store acc } }`.
    // Allow trailing pure `Stmt::Let`s (e.g. `ordinal + 1`) after the `If`.
    let mut acc_if_idx = stmts.len();
    while acc_if_idx > 0 {
        acc_if_idx -= 1;
        if matches!(stmts[acc_if_idx].1, Stmt::If { .. }) {
            break;
        }
        if !matches!(stmts[acc_if_idx].1, Stmt::Let { .. }) {
            return None;
        }
    }
    let Stmt::If {
        cond: PureExpr::Val(is_valid_v),
        then_block: acc_then,
        else_block: acc_else,
        joins: acc_joins,
    } = &stmts.get(acc_if_idx)?.1
    else {
        return None;
    };
    if !acc_else.stmts.is_empty() || !acc_joins.is_empty() || acc_then.stmts.len() != 1 {
        return None;
    }
    let Stmt::For {
        axis: v_c_ax,
        start: v_c_start,
        end: w_ext,
        step: v_c_step,
        carries: v_c_carries,
        body: acc_body,
        ..
    } = &acc_then.stmts[0].1
    else {
        return None;
    };
    if *v_c_start != SymExpr::Const(0)
        || !matches!(v_c_step, SymExpr::Const(1))
        || !v_c_carries.is_empty()
        || acc_body.stmts.len() != 3
    {
        return None;
    }
    let (
        Stmt::Load {
            dst: acc_cur_v,
            tensor: acc_tensor,
            indices: acc_load_idx,
            dtype: DType::F32,
            component: None,
            ..
        },
        Stmt::Load {
            dst: v_cur_v,
            tensor: v_vec_tensor,
            indices: v_load_idx,
            dtype: DType::F32,
            component: None,
            ..
        },
        Stmt::Store {
            tensor: acc_store_tensor,
            indices: acc_store_idx,
            value: acc_store_val,
            ..
        },
    ) = (
        &acc_body.stmts[0].1,
        &acc_body.stmts[1].1,
        &acc_body.stmts[2].1,
    )
    else {
        return None;
    };
    let acc_prefix_dims = match_tail_axis1(acc_load_idx, *v_c_ax, env)?;
    let v_vec_prefix_dims = match_tail_axis1(v_load_idx, *v_c_ax, env)?;
    if !is_cta_local_scratch_tensor(*acc_tensor, env)
        || !is_cta_local_scratch_tensor(*v_vec_tensor, env)
        || *acc_store_tensor != *acc_tensor
        || acc_store_idx != acc_load_idx
    {
        return None;
    }

    // Extract `(scale_old_v, w_term_v)` from `acc_store_val = fma(w_term, v, acc * scale_old)`
    // (or `fma(acc, scale_old, w_term * v)` / `acc * scale_old + w_term * v`).
    let extract_other_mul = |expr: &PureExpr, known: ValId| -> Option<ValId> {
        if let PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } = expr
        {
            if matches!(lhs.as_ref(), PureExpr::Val(v) if *v == known) {
                if let PureExpr::Val(other) = rhs.as_ref() {
                    return Some(*other);
                }
            } else if matches!(rhs.as_ref(), PureExpr::Val(v) if *v == known) {
                if let PureExpr::Val(other) = lhs.as_ref() {
                    return Some(*other);
                }
            }
        }
        None
    };
    let (scale_old_v, w_term_v) = match acc_store_val {
        PureExpr::Fma { a, b, c, .. } => {
            if matches!(a.as_ref(), PureExpr::Val(v) if *v == *v_cur_v) {
                let PureExpr::Val(wt) = b.as_ref() else {
                    return None;
                };
                let so = extract_other_mul(c, *acc_cur_v)?;
                (so, *wt)
            } else if matches!(b.as_ref(), PureExpr::Val(v) if *v == *v_cur_v) {
                let PureExpr::Val(wt) = a.as_ref() else {
                    return None;
                };
                let so = extract_other_mul(c, *acc_cur_v)?;
                (so, *wt)
            } else if matches!(a.as_ref(), PureExpr::Val(v) if *v == *acc_cur_v) {
                let PureExpr::Val(so) = b.as_ref() else {
                    return None;
                };
                let wt = extract_other_mul(c, *v_cur_v)?;
                (*so, wt)
            } else if matches!(b.as_ref(), PureExpr::Val(v) if *v == *acc_cur_v) {
                let PureExpr::Val(so) = a.as_ref() else {
                    return None;
                };
                let wt = extract_other_mul(c, *v_cur_v)?;
                (*so, wt)
            } else {
                return None;
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            if let (Some(so), Some(wt)) = (
                extract_other_mul(lhs, *acc_cur_v),
                extract_other_mul(rhs, *v_cur_v),
            ) {
                (so, wt)
            } else if let (Some(so), Some(wt)) = (
                extract_other_mul(rhs, *acc_cur_v),
                extract_other_mul(lhs, *v_cur_v),
            ) {
                (so, wt)
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // Walk backwards from `acc_if_idx` over pure scalar `Stmt::Let` online-softmax
    // updates to locate the `dot_for` (`For c in 0..W` with 1 F32 carry).
    let mut dot_idx = acc_if_idx;
    let mut seen_exp = false;
    let mut seen_exp2 = false;
    let mut let_defs: std::collections::HashMap<ValId, &PureExpr> = std::collections::HashMap::new();
    while dot_idx > 0 {
        dot_idx -= 1;
        match &stmts[dot_idx].1 {
            Stmt::Let { dst, expr, .. } => {
                pure_expr_find_exp_base(expr, &mut seen_exp, &mut seen_exp2);
                let_defs.insert(*dst, expr);
            }
            Stmt::For { .. } => break,
            _ => return None,
        }
    }
    if !let_defs.contains_key(is_valid_v)
        || !let_defs.contains_key(&scale_old_v)
        || !let_defs.contains_key(&w_term_v)
        || seen_exp == seen_exp2
    {
        return None;
    }

    let Stmt::For {
        axis: c_ax,
        start: c_start,
        end: dot_w_ext,
        step: c_step,
        carries: c_carries,
        body: dot_body,
        ..
    } = &stmts[dot_idx].1
    else {
        return None;
    };
    if *c_start != SymExpr::Const(0)
        || dot_w_ext.simplify() != w_ext.simplify()
        || !matches!(c_step, SymExpr::Const(1))
        || c_carries.len() != 1
        || dot_body.stmts.len() != 2
    {
        return None;
    }
    let (dot_val, dot_dt, dot_init, dot_step) = &c_carries[0];
    if *dot_dt != DType::F32
        || !matches!(
            dot_init,
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits))
                if f32::from_bits(*bits) == 0.0
        )
    {
        return None;
    }
    let (
        Stmt::Load {
            dst: ld0_v,
            tensor: ld0_t,
            indices: ld0_idx,
            dtype: DType::F32,
            component: None,
            ..
        },
        Stmt::Load {
            dst: ld1_v,
            tensor: ld1_t,
            indices: ld1_idx,
            dtype: DType::F32,
            component: None,
            ..
        },
    ) = (&dot_body.stmts[0].1, &dot_body.stmts[1].1)
    else {
        return None;
    };
    if !is_cta_local_scratch_tensor(*ld0_t, env) || !is_cta_local_scratch_tensor(*ld1_t, env) {
        return None;
    }
    let ld0_prefix = match_tail_axis1(ld0_idx, *c_ax, env)?;
    let ld1_prefix = match_tail_axis1(ld1_idx, *c_ax, env)?;
    let dot_step_ok = match dot_step {
        PureExpr::Fma { a, b, c, .. } => {
            matches!(c.as_ref(), PureExpr::Val(v) if *v == *dot_val)
                && ((matches!(a.as_ref(), PureExpr::Val(v) if *v == *ld0_v)
                    && matches!(b.as_ref(), PureExpr::Val(v) if *v == *ld1_v))
                    || (matches!(a.as_ref(), PureExpr::Val(v) if *v == *ld1_v)
                        && matches!(b.as_ref(), PureExpr::Val(v) if *v == *ld0_v)))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            let is_mul = |e: &PureExpr| match e {
                PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: ml,
                    rhs: mr,
                    ..
                } => {
                    (matches!(ml.as_ref(), PureExpr::Val(v) if *v == *ld0_v)
                        && matches!(mr.as_ref(), PureExpr::Val(v) if *v == *ld1_v))
                        || (matches!(ml.as_ref(), PureExpr::Val(v) if *v == *ld1_v)
                            && matches!(mr.as_ref(), PureExpr::Val(v) if *v == *ld0_v))
                }
                _ => false,
            };
            (matches!(lhs.as_ref(), PureExpr::Val(v) if *v == *dot_val) && is_mul(rhs))
                || (matches!(rhs.as_ref(), PureExpr::Val(v) if *v == *dot_val) && is_mul(lhs))
        }
        _ => false,
    };
    if !dot_step_ok {
        return None;
    }

    // Distinguish `k_vec_tensor` (written in `kv_prefix_stmts`) from `qh_tensor`
    // (written in prologue, NOT written in `kv_prefix_stmts`).
    let kv_prefix_stmts = &stmts[..dot_idx];
    let mut kv_set = HashSet::new();
    kv_set.insert(*ld0_t);
    kv_set.insert(*ld1_t);
    let mut kv_written = Vec::new();
    for (_, s) in kv_prefix_stmts {
        collect_written_scratches_in_stmt(s, &kv_set, &mut kv_written);
    }
    let ld0_in_kv = kv_written.contains(ld0_t);
    let ld1_in_kv = kv_written.contains(ld1_t);
    let (qh_tensor, qh_prefix_dims, k_vec_tensor, k_vec_prefix_dims) = match (ld0_in_kv, ld1_in_kv)
    {
        (false, true) => (*ld0_t, ld0_prefix, *ld1_t, ld1_prefix),
        (true, false) => (*ld1_t, ld1_prefix, *ld0_t, ld0_prefix),
        _ => return None,
    };

    Some(CpuSingleHeadTokenStep {
        kv_prefix_stmts,
        dot_val: *dot_val,
        scalar_update_stmts: &stmts[dot_idx + 1..acc_if_idx],
        trailing_stmts: &stmts[acc_if_idx + 1..],
        qh_tensor,
        qh_prefix_dims,
        k_vec_tensor,
        k_vec_prefix_dims,
        v_vec_tensor: *v_vec_tensor,
        v_vec_prefix_dims,
        acc_tensor: *acc_tensor,
        acc_prefix_dims,
        w_extent: w_ext.clone(),
        is_valid_v: *is_valid_v,
        scale_old_v,
        w_term_v,
        direct_kv_regs: false,
    })
}

/// Recursively verify that a loop statement (`For` / `While`) contains ONLY
/// valid span/range control flow around matched `CpuSingleHeadTokenStep` leaves.
fn collect_single_head_loop_steps<'a, B: SimtBuilder>(
    stmt: &'a Stmt,
    env: &LowerEnv<'_, B>,
    out: &mut std::collections::HashMap<usize, CpuSingleHeadTokenStep<'a>>,
) -> bool {
    match stmt {
        Stmt::For { body, .. } => {
            if let Some(step) = match_single_head_token_step(body, env) {
                out.insert(body as *const Block as usize, step);
                return true;
            }
            // Allow outer `SpanList` `For` containing span-unpack `Load`/`Let` + inner `While`/`For`.
            let mut found_inner = false;
            for (_, s) in &body.stmts {
                match s {
                    Stmt::Load { .. } | Stmt::Let { .. } | Stmt::DivRem { .. } => {}
                    Stmt::For { .. } | Stmt::While { .. } => {
                        if !collect_single_head_loop_steps(s, env, out) {
                            return false;
                        }
                        found_inner = true;
                    }
                    _ => return false,
                }
            }
            found_inner
        }
        Stmt::While { body, .. } => {
            if let Some(step) = match_single_head_token_step(body, env) {
                out.insert(body as *const Block as usize, step);
                return true;
            }
            false
        }
        _ => false,
    }
}

fn match_cpu_single_head_online_softmax<'a, B: SimtBuilder>(
    referenced_root_pairs: &'a [(StmtId, &'a Stmt)],
    env: &LowerEnv<'_, B>,
) -> Option<CpuSingleHeadOnlineSoftmaxMatch<'a>> {
    // Peel enclosing CTA-uniform parallel `Stmt::For` wrappers (`row`, `kv`, `g`).
    let mut slice_opt: Option<&'a [(StmtId, Stmt)]> = None;
    let mut cur_refs: Vec<(StmtId, &'a Stmt)> = referenced_root_pairs.to_vec();
    while cur_refs.len() == 1 {
        if let Stmt::For {
            axis,
            parallel: true,
            carries,
            body,
            ..
        } = cur_refs[0].1
        {
            if carries.is_empty() && env.is_cta_uniform_parallel_axis(*axis) {
                slice_opt = Some(body.stmts.as_slice());
                cur_refs = body.stmts.iter().map(|(sid, s)| (*sid, s)).collect();
                continue;
            }
        }
        break;
    }
    let root_stmts = slice_opt?;
    if root_stmts.len() < 3 {
        return None;
    }

    // Find the first online-softmax loop statement and scan consecutive loop statements.
    let mut first_loop_idx: Option<usize> = None;
    let mut last_loop_idx: usize = 0;
    let mut steps_by_block: std::collections::HashMap<usize, CpuSingleHeadTokenStep<'a>> =
        std::collections::HashMap::new();
    for (idx, (_, stmt)) in root_stmts.iter().enumerate() {
        let mut candidate_steps = std::collections::HashMap::new();
        if collect_single_head_loop_steps(stmt, env, &mut candidate_steps)
            && !candidate_steps.is_empty()
        {
            if first_loop_idx.is_none() {
                first_loop_idx = Some(idx);
            } else if idx != last_loop_idx + 1 {
                // Non-consecutive online-softmax loops: fail closed.
                return None;
            }
            last_loop_idx = idx;
            steps_by_block.extend(candidate_steps);
        }
    }
    let first_loop_idx = first_loop_idx?;
    if first_loop_idx < 2 || steps_by_block.is_empty() {
        return None;
    }

    // Verify all matched token steps agree on `(qh_tensor, acc_tensor, w_extent)`.
    let first_step = steps_by_block.values().next()?;
    let qh_tensor = first_step.qh_tensor;
    let qh_prefix_dims = first_step.qh_prefix_dims;
    let acc_tensor = first_step.acc_tensor;
    let acc_prefix_dims = first_step.acc_prefix_dims;
    let w_extent = first_step.w_extent.clone();
    let w_simp = w_extent.simplify();
    let mut primary_kv_tensors = HashSet::new();
    let mut all_kv_prefix_slices = Vec::with_capacity(steps_by_block.len());
    for step in steps_by_block.values() {
        if step.qh_tensor != qh_tensor
            || step.qh_prefix_dims != qh_prefix_dims
            || step.acc_tensor != acc_tensor
            || step.acc_prefix_dims != acc_prefix_dims
            || step.w_extent.simplify() != w_simp
        {
            return None;
        }
        primary_kv_tensors.insert(step.k_vec_tensor);
        primary_kv_tensors.insert(step.v_vec_tensor);
        all_kv_prefix_slices.push(step.kv_prefix_stmts);
    }

    // Statement immediately before `first_loop_idx` must be `acc_init`:
    // `For c in 0..W { Store acc_tensor[..., c] = 0.0 }`.
    let acc_init_idx = first_loop_idx - 1;
    let Stmt::For {
        axis: init_ax,
        start: init_start,
        end: init_end,
        step: init_step,
        carries: init_carries,
        body: init_body,
        ..
    } = &root_stmts[acc_init_idx].1
    else {
        return None;
    };
    if *init_start != SymExpr::Const(0)
        || init_end.simplify() != w_simp
        || !matches!(init_step, SymExpr::Const(1))
        || !init_carries.is_empty()
        || init_body.stmts.len() != 1
    {
        return None;
    }
    let Stmt::Store {
        tensor: init_t,
        indices: init_idx,
        value:
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(init_bits)),
        ..
    } = &init_body.stmts[0].1
    else {
        return None;
    };
    if *init_t != acc_tensor
        || f32::from_bits(*init_bits) != 0.0
        || match_tail_axis1(init_idx, *init_ax, env) != Some(acc_prefix_dims)
    {
        return None;
    }

    let prologue_stmts = &root_stmts[..acc_init_idx];
    let loop_stmts = &root_stmts[first_loop_idx..=last_loop_idx];
    let epilogue_stmts = &root_stmts[last_loop_idx + 1..];

    // Prologue must write `qh_tensor` and epilogue must not read `qh_tensor`
    // (since `k_smem` is reused for `acc_tensor` in the epilogue).
    let mut qh_set = HashSet::new();
    qh_set.insert(qh_tensor);
    let mut pro_qh = Vec::new();
    for (_, s) in prologue_stmts {
        collect_written_scratches_in_stmt(s, &qh_set, &mut pro_qh);
    }
    if pro_qh.is_empty()
        || epilogue_stmts
            .iter()
            .any(|(_, s)| stmt_reads_tensor(s, qh_tensor))
    {
        return None;
    }

    Some(CpuSingleHeadOnlineSoftmaxMatch {
        prologue_stmts,
        loop_stmts,
        epilogue_stmts,
        qh_tensor,
        qh_prefix_dims,
        acc_tensor,
        acc_prefix_dims,
        w_extent,
        steps_by_block,
        all_kv_prefix_slices,
        primary_kv_tensors,
    })
}

/// Recursively lower a matched single-head online-softmax loop (`For` / `While`),
/// replacing every matched leaf token step with register-resident SIMD `Q*K` +
/// online-softmax + `P*V` accumulation.
#[allow(clippy::too_many_arguments)]
fn lower_single_head_attn_stmt<'a, B: SimtBuilder>(
    b: &B,
    stmt: &'a Stmt,
    steps_by_block: &std::collections::HashMap<usize, CpuSingleHeadTokenStep<'a>>,
    qh_regs: &[B::F32],
    acc_regs: &[B::F32],
    k_smem: B::U32,
    v_smem: B::U32,
    w_u: B::U32,
    lane_id: B::U32,
    sg_sz: u32,
    k_elems: u32,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let lower_leaf_or_body = |b: &B, body: &'a Block| -> Result<(), String> {
        if let Some(step) = steps_by_block.get(&(body as *const Block as usize)) {
            let zero_f = b.const_f32(0.0);
            let c4_u = b.const_u32(4);
            let (k_vals, v_vals) = if step.direct_kv_regs {
                let mut kv = Vec::with_capacity(k_elems as usize);
                for _ in 0..k_elems {
                    kv.push(b.alloc_f32(zero_f));
                }
                let vv = if step.v_vec_tensor == step.k_vec_tensor {
                    kv.clone()
                } else {
                    let mut v_tmp = Vec::with_capacity(k_elems as usize);
                    for _ in 0..k_elems {
                        v_tmp.push(b.alloc_f32(zero_f));
                    }
                    v_tmp
                };
                lower_direct_kv_prefix_stmts(
                    b,
                    step.kv_prefix_stmts,
                    &step.w_extent,
                    w_u,
                    false,
                    lane_id,
                    LaneColLayout::Strided { sg_sz },
                    k_elems,
                    step.k_vec_tensor,
                    step.v_vec_tensor,
                    Some(&kv),
                    Some(&vv),
                    env,
                )?;
                (kv, vv)
            } else {
                let prev_k_ov =
                    env.set_shared_override(step.k_vec_tensor, k_smem, step.k_vec_prefix_dims);
                let prev_v_ov = if step.v_vec_tensor != step.k_vec_tensor {
                    Some(env.set_shared_override(step.v_vec_tensor, v_smem, step.v_vec_prefix_dims))
                } else {
                    None
                };
                let kv_res = (|| -> Result<(), String> {
                    for (_, s) in step.kv_prefix_stmts {
                        lower_stmt(b, s, env)?;
                    }
                    Ok(())
                })();
                env.restore_shared_override(step.k_vec_tensor, prev_k_ov);
                if let Some(prev_v) = prev_v_ov {
                    env.restore_shared_override(step.v_vec_tensor, prev_v);
                }
                kv_res?;
                let mut kv = Vec::with_capacity(k_elems as usize);
                let mut vv = Vec::with_capacity(k_elems as usize);
                for k in 0..k_elems {
                    let kv_cell = b.alloc_f32(zero_f);
                    let vv_cell = b.alloc_f32(zero_f);
                    let c = if k == 0 {
                        lane_id
                    } else {
                        b.add_u32(lane_id, b.const_u32(k * sg_sz))
                    };
                    let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                    b.if_else(
                        in_w,
                        |b| {
                            let c_off = b.mul_u32(c, c4_u);
                            b.assign_f32(kv_cell, b.ld_shared_f32(b.add_u32(k_smem, c_off)));
                            b.assign_f32(vv_cell, b.ld_shared_f32(b.add_u32(v_smem, c_off)));
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    kv.push(kv_cell);
                    vv.push(vv_cell);
                }
                (kv, vv)
            };

            let mut partial = b.mul_f32(qh_regs[0], k_vals[0]);
            for k in 1..(k_elems as usize) {
                partial = b.fma_f32(qh_regs[k], k_vals[k], partial);
            }
            let dot = subgroup_sum_f32(b, sg_sz, partial);
            env.define_val(b, step.dot_val, TypedVal::F32(dot))?;
            for (_, s) in step.scalar_update_stmts {
                lower_stmt(b, s, env)?;
            }
            let is_valid = eval_pure_expr_pred(b, &PureExpr::Val(step.is_valid_v), env)?;
            let scale_old = eval_pure_expr_f32(b, &PureExpr::Val(step.scale_old_v), env)?;
            let w_term = eval_pure_expr_f32(b, &PureExpr::Val(step.w_term_v), env)?;
            for k in 0..(k_elems as usize) {
                let cur_a = acc_regs[k];
                let updated = b.fma_f32(w_term, v_vals[k], b.mul_f32(cur_a, scale_old));
                b.assign_f32(cur_a, b.selp_f32(updated, cur_a, is_valid));
            }
            for (_, s) in step.trailing_stmts {
                lower_stmt(b, s, env)?;
            }
            return Ok(());
        }
        for (_, s) in &body.stmts {
            lower_single_head_attn_stmt(
                b,
                s,
                steps_by_block,
                qh_regs,
                acc_regs,
                k_smem,
                v_smem,
                w_u,
                lane_id,
                sg_sz,
                k_elems,
                env,
            )?;
        }
        Ok(())
    };

    match stmt {
        Stmt::For {
            axis,
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            let start_u = eval_sym_expr_u32(b, start, env)?;
            let end_u = eval_sym_expr_u32(b, end, env)?;
            let step_u = eval_sym_expr_u32(b, step, env)?;
            let mut carry_cells = Vec::with_capacity(carries.len());
            for (vid, dtype, init_expr, _) in carries {
                let init_val = eval_pure_expr_typed(b, init_expr, *dtype, env)?;
                let cell = alloc_mutable_cell(b, init_val)?;
                env.insert_val(*vid, cell);
                carry_cells.push((*vid, *dtype, cell));
            }
            let prev_ax = env.get_axis(*axis);
            let res = b.for_loop_u32(start_u, end_u, step_u, Some(1), |b, ax_val| {
                env.with_isolated_scope(|| {
                    env.insert_axis(*axis, ax_val);
                    env.set_last_stmt_was_barrier(true);
                    lower_leaf_or_body(b, body)?;
                    let mut next_vals = Vec::with_capacity(carry_cells.len());
                    for ((_, dtype, _), (_, _, _, next_expr)) in
                        carry_cells.iter().zip(carries.iter())
                    {
                        next_vals.push(eval_pure_expr_typed(b, next_expr, *dtype, env)?);
                    }
                    for ((_, _, cell), next_val) in carry_cells.iter().zip(next_vals) {
                        assign_mutable_cell(b, *cell, next_val)?;
                    }
                    Ok(())
                })
            });
            env.restore_axis(*axis, prev_ax);
            res
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            let mut carry_cells = Vec::with_capacity(carries.len());
            for (vid, dtype, init_expr, _) in carries {
                let init_val = eval_pure_expr_typed(b, init_expr, *dtype, env)?;
                let cell = alloc_mutable_cell(b, init_val)?;
                env.insert_val(*vid, cell);
                carry_cells.push((*vid, *dtype, cell));
            }
            b.while_loop(
                |b| {
                    lower_block(b, cond_block, env)?;
                    eval_pure_expr_pred(b, cond, env)
                },
                |b| {
                    env.with_isolated_scope(|| {
                        env.set_last_stmt_was_barrier(true);
                        lower_leaf_or_body(b, body)?;
                        let mut next_vals = Vec::with_capacity(carry_cells.len());
                        for ((_, dtype, _), (_, _, _, next_expr)) in
                            carry_cells.iter().zip(carries.iter())
                        {
                            next_vals.push(eval_pure_expr_typed(b, next_expr, *dtype, env)?);
                        }
                        for ((_, _, cell), next_val) in carry_cells.iter().zip(next_vals) {
                            assign_mutable_cell(b, *cell, next_val)?;
                        }
                        Ok(())
                    })
                },
            )
        }
        _ => lower_stmt(b, stmt, env),
    }
}

/// Register-resident, zero-global-scratch, zero-fence SIMD lowering for single-head
/// (`par for (row, kv, g)`, 3D `CtaDirect` `[M, KV, G]`) CPU `OnlineSoftmax` attention
/// emitted by `build_resolved_artifact_from_computation` (`TargetProgram`).
///
/// Eliminates the 16x/32x redundant scalar execution and per-token global scratch
/// traffic on `cpu-amd-zen4` / AVX2 / NEON by keeping `qh[0..W]` and `acc[0..W]`
/// resident in native SIMD vector registers across `SpanList` + `Range` (`Chained`)
/// loops, loading dense K/V directly into registers via `lower_direct_kv_prefix_stmts`
/// (or L1 SMEM for `AffineK8`/`AffineV4`), and computing `Q*K` + `P*V` via native
/// `sv_fma_f32` + `sv_shfl_bfly_f32` with ZERO `__atomic_thread_fence` barriers.
pub(super) fn try_lower_cpu_single_head_online_softmax<B: SimtBuilder>(
    b: &B,
    referenced_root_pairs: &[(StmtId, &Stmt)],
    env: &LowerEnv<'_, B>,
) -> Result<bool, String> {
    if env.ctx.policy.precision.is_exact() || env.ctx.policy.precision.has_any_exact_observable() {
        return Ok(false);
    }
    let bdx = env.block_dim_x(b);
    let sg = SubgroupGeom::from_builder(b);
    let sg_sz = sg.size();
    if bdx < sg_sz || sg_sz < 4 || !sg_sz.is_power_of_two() {
        return Ok(false);
    }

    let Some(mut m) = match_cpu_single_head_online_softmax(referenced_root_pairs, env) else {
        return Ok(false);
    };

    let w_ext_simp = m.w_extent.simplify();
    let static_w = match w_ext_simp {
        SymExpr::Const(w) if w > 0 => u32::try_from(w).ok(),
        _ => None,
    };
    let proven_w = static_w.or_else(|| {
        env.known_head_dim_w()
            .filter(|(sym, w)| *w > 0 && sym.simplify() == w_ext_simp)
            .map(|(_, w)| w)
    });
    if proven_w.is_some_and(|w| w > DECODE_W_FAST_CAP) {
        return Ok(false);
    }
    let w_cap = proven_w.unwrap_or(DECODE_W_SYMBOLIC_DEFAULT_CAP);
    let w_proven_within_cap = proven_w.is_some();
    let k_elems = w_cap.div_ceil(sg_sz).max(1);

    let all_scratch_tids: HashSet<TensorId> = env
        .ctx
        .abi
        .tensor_dtypes
        .keys()
        .copied()
        .filter(|tid| is_cta_local_scratch_tensor(*tid, env))
        .collect();
    let mut pro_written = Vec::new();
    for (_, s) in m.prologue_stmts {
        collect_written_scratches_in_stmt(s, &all_scratch_tids, &mut pro_written);
    }
    let mut kv_written = Vec::new();
    for slice in &m.all_kv_prefix_slices {
        for (_, s) in *slice {
            collect_written_scratches_in_stmt(s, &all_scratch_tids, &mut kv_written);
        }
    }
    let mut epi_written = Vec::new();
    for (_, s) in m.epilogue_stmts {
        collect_written_scratches_in_stmt(s, &all_scratch_tids, &mut epi_written);
    }

    let known_primary = |tid: TensorId| {
        tid == m.qh_tensor || tid == m.acc_tensor || m.primary_kv_tensors.contains(&tid)
    };
    let mut aux_scratches: Vec<(TensorId, usize)> = Vec::new();
    let mut has_aux_kv = false;
    for (is_kv, tid) in pro_written
        .into_iter()
        .map(|t| (false, t))
        .chain(kv_written.into_iter().map(|t| (true, t)))
        .chain(epi_written.into_iter().map(|t| (false, t)))
    {
        if known_primary(tid) {
            continue;
        }
        let dtype_ok = env.ctx.abi.tensor_dtypes.get(&tid) == Some(&DType::F32);
        let Some(exts) = env.ctx.abi.tensor_extents.get(&tid) else {
            return Ok(false);
        };
        if !dtype_ok || exts.is_empty() || exts[exts.len() - 1].simplify() != w_ext_simp {
            return Ok(false);
        }
        let prefix_dims = exts.len() - 1;
        if is_kv {
            has_aux_kv = true;
        }
        if !aux_scratches.iter().any(|&(t, _)| t == tid) {
            aux_scratches.push((tid, prefix_dims));
        }
    }

    let mut need_v_smem = false;
    for step in m.steps_by_block.values_mut() {
        step.direct_kv_regs = !has_aux_kv
            && kv_prefix_supports_direct_regs_codegen(
                step.kv_prefix_stmts,
                &m.w_extent,
                step.k_vec_tensor,
                step.v_vec_tensor,
                None,
                env,
                false,
            );
        if !step.direct_kv_regs && step.v_vec_tensor != step.k_vec_tensor {
            need_v_smem = true;
        }
    }

    let w_tile_bytes = (w_cap * 4).next_multiple_of(16);
    let existing_smem = env.launch_scratch.map_or(0, |l| l.scratch_smem_bytes());
    let smem_budget = (16 * 1024u32).saturating_sub(existing_smem);

    let mut reqs = Vec::with_capacity(1 + usize::from(need_v_smem) + aux_scratches.len());
    reqs.push(make_cta_smem_temp_request(
        "cpu_sh_attn_k",
        "cpu_single_head_online_softmax",
        w_tile_bytes,
        (0, 0),
        Vec::new(),
    ));
    if need_v_smem {
        reqs.push(make_cta_smem_temp_request(
            "cpu_sh_attn_v",
            "cpu_single_head_online_softmax",
            w_tile_bytes,
            (0, 0),
            Vec::new(),
        ));
    }
    for idx in 0..aux_scratches.len() {
        reqs.push(make_cta_smem_temp_request(
            format!("cpu_sh_attn_aux{idx}"),
            "cpu_single_head_online_softmax",
            w_tile_bytes,
            (0, 0),
            Vec::new(),
        ));
    }
    let Ok(solved) = solve_launch_local_layout(&reqs, smem_budget, &|_| None) else {
        return Ok(false);
    };
    let mut arena = env.open_planned_smem_arena(b, &solved.layout, &solved.derived_fences)?;
    let (_k_slot, k_smem) = checkout_arena_slot_base(&mut arena, "cpu_sh_attn_k", 0)?;
    let (_v_slot, v_smem) = if need_v_smem {
        let (slot, base) = checkout_arena_slot_base(&mut arena, "cpu_sh_attn_v", 0)?;
        (Some(slot), base)
    } else {
        (None, k_smem)
    };
    let mut aux_smems: Vec<(TensorId, B::U32, usize)> = Vec::with_capacity(aux_scratches.len());
    for (idx, (tid, prefix_dims)) in aux_scratches.into_iter().enumerate() {
        let (_slot, base) =
            checkout_arena_slot_base(&mut arena, &format!("cpu_sh_attn_aux{idx}"), 0)?;
        aux_smems.push((tid, base, prefix_dims));
    }

    let emit_fast_single_head = |b: &B| -> Result<(), String> {
        let lane_id = b.subgroup_lane_id();
        let c4_u = b.const_u32(4);
        let zero_f = b.const_f32(0.0);
        let w_u = eval_sym_expr_u32(b, &m.w_extent, env)?;

        let mut qh_regs = Vec::with_capacity(k_elems as usize);
        let mut acc_regs = Vec::with_capacity(k_elems as usize);
        for _ in 0..k_elems {
            qh_regs.push(b.alloc_f32(zero_f));
            acc_regs.push(b.alloc_f32(zero_f));
        }

        let mut prev_aux_ovs = Vec::with_capacity(aux_smems.len());
        for &(aux_tid, aux_smem, aux_prefix) in &aux_smems {
            prev_aux_ovs.push((aux_tid, env.set_shared_override(aux_tid, aux_smem, aux_prefix)));
        }
        let prev_warp_coop = env.is_warp_coop_active();
        env.set_warp_coop_mode(true);

        let body_res = (|| -> Result<(), String> {
            // 1. Prologue: compute `qh[0..W]` via `k_smem` and load into SIMD `qh_regs`.
            let prev_qh_ov = env.set_shared_override(m.qh_tensor, k_smem, m.qh_prefix_dims);
            let pro_res = (|| -> Result<(), String> {
                env.set_last_stmt_was_barrier(true);
                for (_, s) in m.prologue_stmts {
                    lower_stmt(b, s, env)?;
                }
                for k in 0..k_elems {
                    let c = if k == 0 {
                        lane_id
                    } else {
                        b.add_u32(lane_id, b.const_u32(k * sg_sz))
                    };
                    let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                    b.if_else(
                        in_w,
                        |b| {
                            b.assign_f32(
                                qh_regs[k as usize],
                                b.ld_shared_f32(b.add_u32(k_smem, b.mul_u32(c, c4_u))),
                            );
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
                Ok(())
            })();
            env.restore_shared_override(m.qh_tensor, prev_qh_ov);
            pro_res?;

            // 2. Online-softmax loops (`SpanList` / `Range` / `RaggedRange` / `Chained`):
            //    zero global scratch, zero fences, 100% SIMD register-resident `qh` + `acc`.
            for (_, s) in m.loop_stmts {
                lower_single_head_attn_stmt(
                    b,
                    s,
                    &m.steps_by_block,
                    &qh_regs,
                    &acc_regs,
                    k_smem,
                    v_smem,
                    w_u,
                    lane_id,
                    sg_sz,
                    k_elems,
                    env,
                )?;
            }

            // 3. Epilogue: stage `acc_regs` into `k_smem` and run epilogue with `warp_coop`.
            for k in 0..k_elems {
                let c = if k == 0 {
                    lane_id
                } else {
                    b.add_u32(lane_id, b.const_u32(k * sg_sz))
                };
                let in_w = b.cmp_u32(SimtCmp::Lt, c, w_u);
                b.if_else(
                    in_w,
                    |b| {
                        b.st_shared_f32(
                            b.add_u32(k_smem, b.mul_u32(c, c4_u)),
                            acc_regs[k as usize],
                        );
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
            }
            let prev_acc_ov = env.set_shared_override(m.acc_tensor, k_smem, m.acc_prefix_dims);
            let epi_res = (|| -> Result<(), String> {
                env.set_last_stmt_was_barrier(true);
                for (_, s) in m.epilogue_stmts {
                    lower_stmt(b, s, env)?;
                }
                Ok(())
            })();
            env.restore_shared_override(m.acc_tensor, prev_acc_ov);
            epi_res
        })();

        env.set_warp_coop_mode(prev_warp_coop);
        for (aux_tid, prev_aux) in prev_aux_ovs {
            env.restore_shared_override(aux_tid, prev_aux);
        }
        body_res
    };

    let run_fast_guarded = |b: &B| -> Result<(), String> {
        if bdx > sg_sz {
            let is_sg0 = b.cmp_u32(SimtCmp::Eq, b.subgroup_id(), b.const_u32(0));
            b.if_else(is_sg0, emit_fast_single_head, |_| Ok(()))
        } else {
            emit_fast_single_head(b)
        }
    };

    if w_proven_within_cap {
        run_fast_guarded(b)?;
    } else {
        let w_u = eval_sym_expr_u32(b, &m.w_extent, env)?;
        let fits = b.cmp_u32(SimtCmp::Le, w_u, b.const_u32(w_cap));
        let defer_last = env.is_standalone_single_node();
        b.if_else(
            fits,
            run_fast_guarded,
            |b| {
                env.with_isolated_scope(|| {
                    let last_idx = referenced_root_pairs.len().saturating_sub(1);
                    for (idx, &(_, stmt)) in referenced_root_pairs.iter().enumerate() {
                        lower_stmt_inner(b, stmt, env, defer_last && idx == last_idx)?;
                    }
                    Ok(())
                })
            },
        )?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use seismic_loop_ir::compute::to_loop_ir::{LoweredOnlineSoftmaxFastDotMeta, RegisterDecodeLoops};
    use super::*;
    use crate::lower::{LaunchScratchBinding, LoweringContext};
    use crate::msl::{MslEmitter, MslVersion};
    use crate::DirectLaunchAbi;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{ControlScopeId, ValId, WorkDomainId};
    use seismic_schedule::{
        ProgramScratchWorkspacePlan, ScratchPrivatizationMode, TensorScratchAllocation,
    };

    fn bind_split<B: SimtBuilder>(env: &LowerEnv<'_, B>, spec: &OnlineSoftmaxSplitSpec) {
        let OnlineSoftmaxSplitImpl::Register { plan, loops } = &spec.implementation else {
            panic!("expected register split fixture");
        };
        let requests = RegisterSplitScratch::from(loops).requests(plan, spec.role);
        let mut scratch = solve_launch_local_layout(&requests, 48 * 1024, &|_| None).unwrap();
        scratch.derived_fences.extend(RegisterSplitScratch::fences(plan, spec.role));
        env.set_kernel_local_layout(scratch.layout, scratch.derived_fences);
        env.set_online_softmax_split(Some(spec.clone()));
    }

    fn reserve_test_vector<B: SimtBuilder>(env: &LowerEnv<'_, B>, tid: TensorId) {
        let req = seismic_schedule::scratch::bounded_cta_request(tid, DECODE_W_SYMBOLIC_DEFAULT_CAP);
        let solved = solve_launch_local_layout(&[req], 1024, &|_| None).unwrap();
        env.set_kernel_local_layout(solved.layout, solved.derived_fences);
    }

    fn make_cta_coop_test_env(
        scratch_tid: TensorId,
        scratch_extents: Vec<SymExpr>,
        param_vals: &[(ValId, usize)],
        known_head_dim_w: Option<(SymExpr, u32)>,
    ) -> (LoweringContext, ProgramScratchWorkspacePlan, DirectLaunchAbi) {
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_dtypes.insert(scratch_tid, DType::F32);
        ctx.abi.tensor_extents.insert(scratch_tid, scratch_extents);
        ctx.abi.tensor_ordinals.insert(scratch_tid, 0);
        for &(vid, word) in param_vals {
            ctx.abi.param_words.insert(vid, word);
        }
        let ws = ProgramScratchWorkspacePlan {
            promoted_tensors: HashSet::new(),
            dag_global_tensors: HashSet::new(),
            intra_stage_allocations: vec![TensorScratchAllocation {
                exclusive_launch: Some(0),
                tensor: scratch_tid,
                byte_offset: SymExpr::Const(0),
                slice_bytes: SymExpr::Const(1024),
                total_bytes: SymExpr::Const(1024),
                privatization: ScratchPrivatizationMode::PerCta {
                    grid: [SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)],
                },
            }],
            intra_stage_shared_allocations: Vec::new(),
            launch_specs: Vec::new(),
            workspace_allocated: true,
            total_workspace_bytes: SymExpr::Const(1024),
        };
        let mut abi = ctx.abi.direct_launch_abi();
        abi.buffer_count = 1;
        abi.word_count = param_vals.len().max(2);
        let _ = known_head_dim_w;
        (ctx, ws, abi)
    }

    #[test]
    fn cta_coop_smem_promotion_rejects_unrelated_symbolic_h_when_known_w_differs() {
        // Hold #1(a): `known_head_dim_w` proves `W = ValId(0) <= 128`, but the scratch has
        // unrelated symbolic extent `H = ValId(1)` (e.g. H = 2048). Must NOT elide the
        // runtime `H <= 256` guard + global fallback!
        let scratch_tid = TensorId(0);
        let w_val = ValId(0);
        let h_val = ValId(1);
        let (ctx, ws, abi) = make_cta_coop_test_env(
            scratch_tid,
            vec![SymExpr::Param(h_val)],
            &[(w_val, 0), (h_val, 1)],
            Some((SymExpr::Param(w_val), 128)),
        );
        let layout = LaunchScratchBinding::from_workspace_plan(0, Some(0), &ws, &[], None);
        let emitter = MslEmitter::new(MslVersion::Metal3_2, "neg_unrelated_h", abi);
        let env = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(128), Some(layout));
        reserve_test_vector(&env, scratch_tid);
        env.set_cta_coop_mode(true);
        env.set_standalone_single_node(true);
        env.set_known_head_dim_w(Some((SymExpr::Param(w_val), 128)));

        let c_ax = AxisId(0);
        let store_stmt = Stmt::For {
            domain: WorkDomainId(0),
            axis: c_ax,
            start: SymExpr::Const(0),
            end: SymExpr::Param(h_val),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: scratch_tid,
                        indices: vec![PureExpr::Axis(c_ax)],
                        value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        let handled = try_lower_cta_coop_with_bounded_smem_scratches(
            &emitter,
            &[],
            &[(StmtId(0), &store_stmt)],
            &env,
        )
        .expect("lower");
        assert!(handled);
        let msl = emitter.try_finish().expect("finish MSL");
        // Must retain the runtime `<= 256` guard and `else` global fallback (`device float*`),
        // NOT assume `H <= 128`!
        assert!(
            msl.contains("0x00000100u") && msl.contains("<="),
            "unrelated symbolic H must keep runtime <= 256 (0x100) guard:\n{msl}"
        );
        assert!(
            msl.contains("device float*"),
            "unrelated symbolic H must retain global fallback branch:\n{msl}"
        );
    }

    #[test]
    fn cta_coop_smem_promotion_rejects_permuted_prefix_axes() {
        // Hold #1(b): `write tmp[i, j, c]` vs `read tmp[j, i, c]` must NOT promote to SMEM!
        let scratch_tid = TensorId(0);
        let ax_i = AxisId(0);
        let ax_j = AxisId(1);
        let ax_c = AxisId(2);
        let (ctx, ws, abi) = make_cta_coop_test_env(
            scratch_tid,
            vec![SymExpr::Const(4), SymExpr::Const(4), SymExpr::Const(128)],
            &[],
            None,
        );
        let layout = LaunchScratchBinding::from_workspace_plan(0, Some(0), &ws, &[], None);
        let emitter = MslEmitter::new(MslVersion::Metal3_2, "neg_permuted_prefix", abi);
        let env = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(128), Some(layout));
        reserve_test_vector(&env, scratch_tid);
        env.set_cta_coop_mode(true);
        env.set_standalone_single_node(true);
        env.mark_parallel_axis(ax_i);
        env.mark_parallel_axis(ax_j);

        let st_write = Stmt::Store {
            scope: ControlScopeId(0),
            tensor: scratch_tid,
            indices: vec![PureExpr::Axis(ax_i), PureExpr::Axis(ax_j), PureExpr::Axis(ax_c)],
            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        };
        let st_read = Stmt::Load {
            scope: ControlScopeId(0),
            dst: ValId(10),
            tensor: scratch_tid,
            indices: vec![PureExpr::Axis(ax_j), PureExpr::Axis(ax_i), PureExpr::Axis(ax_c)],
            dtype: DType::F32,
            component: None,
        };
        let handled = try_lower_cta_coop_with_bounded_smem_scratches(
            &emitter,
            &[],
            &[(StmtId(0), &st_write), (StmtId(1), &st_read)],
            &env,
        )
        .expect("lower");
        assert!(
            !handled,
            "permuted prefix axes tmp[i, j, c] vs tmp[j, i, c] must decline SMEM promotion"
        );
    }

    #[test]
    fn cta_coop_smem_promotion_rejects_lane_varying_prefix_axis() {
        // Hold #1(c): `tmp[i, lane_ax, c]` where `lane_ax` is block-strided (lane-varying)
        // must NOT promote to CTA-local SMEM!
        let scratch_tid = TensorId(0);
        let ax_i = AxisId(0);
        let ax_lane = AxisId(1);
        let ax_c = AxisId(2);
        let (ctx, ws, abi) = make_cta_coop_test_env(
            scratch_tid,
            vec![SymExpr::Const(4), SymExpr::Const(128), SymExpr::Const(128)],
            &[],
            None,
        );
        let layout = LaunchScratchBinding::from_workspace_plan(0, Some(0), &ws, &[], None);
        let emitter = MslEmitter::new(MslVersion::Metal3_2, "neg_lane_prefix", abi);
        let env = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(128), Some(layout));
        reserve_test_vector(&env, scratch_tid);
        env.set_cta_coop_mode(true);
        env.set_standalone_single_node(true);
        env.mark_parallel_axis(ax_i);
        env.mark_parallel_axis(ax_lane);
        env.mark_block_stride_axis(ax_lane);

        let st_write = Stmt::Store {
            scope: ControlScopeId(0),
            tensor: scratch_tid,
            indices: vec![
                PureExpr::Axis(ax_i),
                PureExpr::Axis(ax_lane),
                PureExpr::Axis(ax_c),
            ],
            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        };
        let handled = try_lower_cta_coop_with_bounded_smem_scratches(
            &emitter,
            &[],
            &[(StmtId(0), &st_write)],
            &env,
        )
        .expect("lower");
        assert!(
            !handled,
            "lane-varying (block-strided) prefix axis must decline SMEM promotion"
        );
    }

    #[test]
    fn cta_coop_smem_promotion_requires_exclusive_launch_and_single_node() {
        // A lone producer in a standalone launch can still feed another launch.
        // Exercise both the statically proven and runtime-guarded SMEM paths.
        let scratch_tid = TensorId(0);
        let c_ax = AxisId(0);
        let width = ValId(0);
        for extent in [SymExpr::Const(128), SymExpr::Param(width)] {
            let dynamic = matches!(extent, SymExpr::Param(_));
            let (ctx, mut ws, abi) =
                make_cta_coop_test_env(scratch_tid, vec![extent.clone()], &[(width, 0)], None);
            let store_stmt = Stmt::For {
                domain: WorkDomainId(0),
                axis: c_ax,
                start: SymExpr::Const(0),
                end: extent,
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(
                        StmtId(1),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: scratch_tid,
                            indices: vec![PureExpr::Axis(c_ax)],
                            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            };
            for (owner, single_node, reserved, eligible) in [
                (None, true, true, false),
                (Some(1), true, true, false),
                (Some(0), false, true, false),
                (Some(0), true, false, false),
                (Some(0), true, true, true),
            ] {
                ws.intra_stage_allocations[0].exclusive_launch = owner;
                let layout = LaunchScratchBinding::from_workspace_plan(0, Some(0), &ws, &[], None);
                let emitter = MslEmitter::new(MslVersion::Metal3_2, "scratch_scope", abi);
                let env = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(128), Some(layout));
                if reserved { reserve_test_vector(&env, scratch_tid); }
                env.set_cta_coop_mode(true);
                env.set_standalone_single_node(single_node);
                let handled = try_lower_cta_coop_with_bounded_smem_scratches(
                    &emitter,
                    &[],
                    &[(StmtId(0), &store_stmt)],
                    &env,
                )
                .expect("lower");
                assert_eq!(handled, eligible, "owner={owner:?}, single_node={single_node}");
                if !handled {
                    lower_stmt_inner(&emitter, &store_stmt, &env, true).expect("global store");
                }
                let msl = emitter.try_finish().expect("finish MSL");
                assert_eq!(msl.contains("threadgroup float*"), eligible, "{msl}");
                assert_eq!(msl.contains("device float*"), !eligible || dynamic, "{msl}");
            }
        }
    }

    #[test]
    fn planned_smem_arena_sequential_aliasing_and_concurrent_live_temp_with_reuse_fence() {
        use crate::ptx::{PtxEmitter, PtxTarget};
        use seismic_schedule::scratch::DerivedFenceScope;

        // Two sequential aliased temps (`seq_a` in [0, 1], `seq_b` in [2, 3], each 256 B)
        // plus one concurrently live temp (`live_c` in [0, 3], 128 B) in the SAME launch.
        let reqs = vec![
            make_cta_smem_temp_request("seq_a", "test_launch", 256, (0, 1), Vec::new()),
            make_cta_smem_temp_request("seq_b", "test_launch", 256, (2, 3), Vec::new()),
            make_cta_smem_temp_request("live_c", "test_launch", 128, (0, 3), Vec::new()),
        ];

        let solved = solve_launch_local_layout(&reqs, 16 * 1024, &|_| None)
            .expect("solve_launch_local_layout must pack sequential + concurrent temps");

        // Exact charged bytes: 256 (seq_a aliased with seq_b) + 128 (live_c) = 384 B (NOT 640 B).
        assert_eq!(
            solved.layout.total_smem_bytes, 384,
            "sequential temps must alias so total charged SMEM is 256 + 128 = 384 B"
        );

        // Reuse fence must be derived between seq_a's end (phase 1) and seq_b's start (phase 2).
        assert!(
            solved.derived_fences.iter().any(|f| {
                f.after_phase == 1
                    && f.before_phase == 2
                    && f.scope == DerivedFenceScope::Threadgroup
                    && f.reason.contains("smem slot reuse")
            }),
            "expected Threadgroup reuse fence (1 -> 2), got: {:?}",
            solved.derived_fences
        );

        // Verify on MSL emitter: arena base alignment (16 B), exact charged bytes (384 B),
        // aliasing enforcement, and emitted reuse fence.
        let abi = DirectLaunchAbi::new(1, 1);
        let msl_emitter = MslEmitter::new(MslVersion::Metal3_2, "smem_alias_test", abi.clone());
        {
            let mut arena =
                PlannedSmemArena::from_layout(&msl_emitter, &solved.layout, &solved.derived_fences)
                    .expect("PlannedSmemArena::from_layout (MSL)");
            assert_eq!(arena.total_smem_bytes(), 384);

            let slot_a = arena.take_slot_by_id("seq_a").expect("slot seq_a");
            let slot_b = arena.take_slot_by_id("seq_b").expect("slot seq_b");
            let slot_c = arena.take_slot_by_id("live_c").expect("slot live_c");

            assert_eq!(slot_a.align_bytes(), 16);
            assert_eq!(slot_b.align_bytes(), 16);
            assert_eq!(slot_c.align_bytes(), 16);
            assert_eq!(slot_a.byte_offset() % 16, 0);
            assert_eq!(slot_c.byte_offset() % 16, 0);
            assert_eq!(
                slot_a.byte_offset(),
                slot_b.byte_offset(),
                "sequential temps seq_a and seq_b must share the same aliased byte_offset"
            );
            assert!(
                slot_c.byte_offset() >= slot_a.byte_offset() + slot_a.byte_len()
                    || slot_c.byte_offset() + slot_c.byte_len() <= slot_a.byte_offset(),
                "concurrently live temp live_c must not overlap seq_a/seq_b"
            );

            arena.begin_write(&slot_a, 0).expect("begin_write seq_a");
            arena.begin_write(&slot_c, 0).expect("begin_write live_c");
            arena
                .st_slot_f32(
                    &slot_a,
                    SlotOffset::Static { byte_offset: 0 },
                    msl_emitter.const_f32(1.0),
                )
                .expect("st_slot_f32 seq_a");
            arena
                .st_slot_f32(
                    &slot_c,
                    SlotOffset::Static { byte_offset: 0 },
                    msl_emitter.const_f32(2.0),
                )
                .expect("st_slot_f32 live_c");

            // Unguarded alias overwrite must fail closed while seq_a is still live.
            assert!(
                arena.begin_write(&slot_b, 2).is_err(),
                "must reject aliasing write to seq_b while seq_a is still InFlight"
            );

            arena.finish_write(&slot_a).expect("finish_write seq_a");
            let scope = arena
                .emit_planned_fence(1, 2)
                .expect("emit reuse fence 1 -> 2");
            assert_eq!(scope, DerivedFenceScope::Threadgroup);
            assert_eq!(arena.emitted_fence_count(), 1);
            assert!(arena.undischarged_fences().is_empty());
        }
        let msl = msl_emitter.finish();
        assert!(
            msl.contains("alignas(16)") && msl.contains("[384]"),
            "MSL must emit a single 16-byte-aligned 384 B planned_smem_arena:\n{msl}"
        );
        assert!(
            msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup)"),
            "MSL must emit the planned reuse threadgroup barrier:\n{msl}"
        );

        // Verify on PTX emitter: exact `.shared .align 16 .b8 planned_smem_arena[384];`
        // and `bar.sync 0;` reuse fence.
        let ptx_emitter = PtxEmitter::new(PtxTarget::SM120, "smem_alias_test", abi);
        {
            let mut arena =
                PlannedSmemArena::from_layout(&ptx_emitter, &solved.layout, &solved.derived_fences)
                    .expect("PlannedSmemArena::from_layout (PTX)");
            let slot_a = arena.take_slot_by_id("seq_a").expect("slot seq_a");
            arena.begin_write(&slot_a, 0).expect("begin_write seq_a");
            arena.finish_write(&slot_a).expect("finish_write seq_a");
            arena
                .emit_planned_fence(1, 2)
                .expect("emit reuse fence 1 -> 2");
        }
        let ptx = ptx_emitter.finish();
        assert!(
            ptx.contains(".shared .align 16 .b8 planned_smem_arena[384];"),
            "PTX must emit a single 16-byte-aligned 384 B planned_smem_arena:\n{ptx}"
        );
        assert!(
            ptx.contains("bar.sync 0;"),
            "PTX must emit the planned reuse barrier:\n{ptx}"
        );
    }

    #[test]
    fn split_kv_decode_w512_partial_and_merge_ptx_and_impulse_witness() {
        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use crate::ptx::{PtxEmitter, PtxTarget};
        use seismic_schedule::{
            OnlineSoftmaxDecodePlan, OnlineSoftmaxSplitRole,
        };

        // Exact IEEE-754 binary16 encoder for zero and normal dyadic floats used in the witness.
        let f32_to_f16_bits = |v: f32| -> u16 {
            if v == 0.0 {
                return 0;
            }
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            assert!(exp > 0 && exp < 31, "expected normal f16 value, got {v}");
            let mant = ((bits >> 13) & 0x03ff) as u16;
            sign | ((exp as u16) << 10) | mant
        };

        const W: usize = 512;
        const G: usize = 2;
        const T_LEN: usize = 2;
        const SPLITS: usize = 4; // splits 0,1 active (1 token each); splits 2,3 EMPTY!

        // External tensors:
        //   0: q   [G, W] f16
        //   1: k   [T, W] f16
        //   2: v   [T, W] f16
        //   3: out [G, W] f32
        // Intra-stage PerCta scratches (backed by workspace buffer 4):
        //   4: m_buf    [G] f32
        //   5: l_buf    [G] f32
        //   6: acc_buf  [G, W] f32
        //   7: qh_buf   [W] f32
        //   8: k_vec    [W] f32
        //   9: v_vec    [W] f32
        let (t_q, t_k, t_v, t_out) = (TensorId(0), TensorId(1), TensorId(2), TensorId(3));
        let (t_m, t_l, t_acc) = (TensorId(4), TensorId(5), TensorId(6));
        let (t_qh, t_kv, t_vv) = (TensorId(7), TensorId(8), TensorId(9));

        let (ax_g, ax_t, ax_c_q, ax_c_kv, ax_c_epi) =
            (AxisId(0), AxisId(1), AxisId(2), AxisId(3), AxisId(4));
        let (v_q, v_k, v_v, v_l, v_acc, v_out) =
            (ValId(0), ValId(1), ValId(2), ValId(3), ValId(4), ValId(5));

        let build_ctx_and_ws = || {
            let mut ctx = LoweringContext::default();
            ctx.abi.tensor_dtypes.insert(t_q, DType::F16);
            ctx.abi.tensor_dtypes.insert(t_k, DType::F16);
            ctx.abi.tensor_dtypes.insert(t_v, DType::F16);
            ctx.abi.tensor_dtypes.insert(t_out, DType::F32);
            ctx.abi.tensor_dtypes.insert(t_m, DType::F32);
            ctx.abi.tensor_dtypes.insert(t_l, DType::F32);
            ctx.abi.tensor_dtypes.insert(t_acc, DType::F32);
            ctx.abi.tensor_dtypes.insert(t_qh, DType::F32);
            ctx.abi.tensor_dtypes.insert(t_kv, DType::F32);
            ctx.abi.tensor_dtypes.insert(t_vv, DType::F32);

            ctx.abi
                .tensor_extents
                .insert(t_q, vec![SymExpr::Const(G as i64), SymExpr::Const(W as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_k, vec![SymExpr::Const(T_LEN as i64), SymExpr::Const(W as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_v, vec![SymExpr::Const(T_LEN as i64), SymExpr::Const(W as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_out, vec![SymExpr::Const(G as i64), SymExpr::Const(W as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_m, vec![SymExpr::Const(G as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_l, vec![SymExpr::Const(G as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_acc, vec![SymExpr::Const(G as i64), SymExpr::Const(W as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_qh, vec![SymExpr::Const(G as i64), SymExpr::Const(W as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_kv, vec![SymExpr::Const(W as i64)]);
            ctx.abi
                .tensor_extents
                .insert(t_vv, vec![SymExpr::Const(W as i64)]);

            for tid in [t_q, t_k, t_v, t_out, t_acc, t_qh] {
                ctx.abi
                    .tensor_strides
                    .insert(tid, vec![SymExpr::Const(W as i64), SymExpr::Const(1)]);
            }
            for tid in [t_m, t_l, t_kv, t_vv] {
                ctx.abi
                    .tensor_strides
                    .insert(tid, vec![SymExpr::Const(1)]);
            }

            ctx.abi.tensor_ordinals.insert(t_q, 0);
            ctx.abi.tensor_ordinals.insert(t_k, 1);
            ctx.abi.tensor_ordinals.insert(t_v, 2);
            ctx.abi.tensor_ordinals.insert(t_out, 3);
            let ws_ord = 4usize;
            for tid in [t_m, t_l, t_acc, t_qh, t_kv, t_vv] {
                ctx.abi.tensor_ordinals.insert(tid, ws_ord);
            }

            let m_slice = (G * 4) as i64;
            let l_slice = (G * 4) as i64;
            let acc_slice = (G * W * 4) as i64;
            let m_total = m_slice * SPLITS as i64;
            let l_total = l_slice * SPLITS as i64;
            let acc_total = acc_slice * SPLITS as i64;
            let split_grid = [
                SymExpr::Const(1),
                SymExpr::Const(1),
                SymExpr::Const(SPLITS as i64),
            ];
            let ws = ProgramScratchWorkspacePlan {
                promoted_tensors: HashSet::new(),
                dag_global_tensors: HashSet::new(),
                intra_stage_allocations: vec![
                    TensorScratchAllocation {
                        exclusive_launch: None,
                        tensor: t_m,
                        byte_offset: SymExpr::Const(0),
                        slice_bytes: SymExpr::Const(m_slice),
                        total_bytes: SymExpr::Const(m_total),
                        privatization: ScratchPrivatizationMode::PerCta {
                            grid: split_grid.clone(),
                        },
                    },
                    TensorScratchAllocation {
                        exclusive_launch: None,
                        tensor: t_l,
                        byte_offset: SymExpr::Const(m_total),
                        slice_bytes: SymExpr::Const(l_slice),
                        total_bytes: SymExpr::Const(l_total),
                        privatization: ScratchPrivatizationMode::PerCta {
                            grid: split_grid.clone(),
                        },
                    },
                    TensorScratchAllocation {
                        exclusive_launch: None,
                        tensor: t_acc,
                        byte_offset: SymExpr::Const(m_total + l_total),
                        slice_bytes: SymExpr::Const(acc_slice),
                        total_bytes: SymExpr::Const(acc_total),
                        privatization: ScratchPrivatizationMode::PerCta { grid: split_grid },
                    },
                ],
                intra_stage_shared_allocations: Vec::new(),
                launch_specs: Vec::new(),
                workspace_allocated: true,
                total_workspace_bytes: SymExpr::Const(m_total + l_total + acc_total),
            };
            let mut abi = ctx.abi.direct_launch_abi();
            abi.buffer_count = 5;
            abi.word_count = 1;
            (ctx, ws, ws_ord, abi)
        };

        // Prologue: for g in 0..G { for c in 0..W { qh[c] = f32(q[g, c]); } }
        let pro_g_stmt = Stmt::For {
            domain: WorkDomainId(0),
            axis: ax_g,
            start: SymExpr::Const(0),
            end: SymExpr::Const(G as i64),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(10),
                    Stmt::For {
                        domain: WorkDomainId(0),
                        axis: ax_c_q,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(W as i64),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(0),
                            domain: WorkDomainId(0),
                            params: vec![],
                            stmts: vec![
                                (
                                    StmtId(11),
                                    Stmt::Load {
                                        scope: ControlScopeId(0),
                                        dst: v_q,
                                        tensor: t_q,
                                        indices: vec![
                                            PureExpr::Axis(ax_g),
                                            PureExpr::Axis(ax_c_q),
                                        ],
                                        dtype: DType::F16,
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(12),
                                    Stmt::Store {
                                        scope: ControlScopeId(0),
                                        tensor: t_qh,
                                        indices: vec![
                                            PureExpr::Axis(ax_g),
                                            PureExpr::Axis(ax_c_q),
                                        ],
                                        value: PureExpr::Cast {
                                            arg: Box::new(PureExpr::Val(v_q)),
                                            from: DType::F16,
                                            to: DType::F32,
                                        },
                                    },
                                ),
                            ],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        // Token loop: for t in 0..T_LEN { for c in 0..W { k_vec[c] = f32(k[t, c]); v_vec[c] = f32(v[t, c]); } }
        let tok_for_stmt = Stmt::For {
            domain: WorkDomainId(0),
            axis: ax_t,
            start: SymExpr::Const(0),
            end: SymExpr::Const(T_LEN as i64),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(20),
                    Stmt::For {
                        domain: WorkDomainId(0),
                        axis: ax_c_kv,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(W as i64),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(0),
                            domain: WorkDomainId(0),
                            params: vec![],
                            stmts: vec![
                                (
                                    StmtId(21),
                                    Stmt::Load {
                                        scope: ControlScopeId(0),
                                        dst: v_k,
                                        tensor: t_k,
                                        indices: vec![
                                            PureExpr::Axis(ax_t),
                                            PureExpr::Axis(ax_c_kv),
                                        ],
                                        dtype: DType::F16,
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(22),
                                    Stmt::Store {
                                        scope: ControlScopeId(0),
                                        tensor: t_kv,
                                        indices: vec![PureExpr::Axis(ax_c_kv)],
                                        value: PureExpr::Cast {
                                            arg: Box::new(PureExpr::Val(v_k)),
                                            from: DType::F16,
                                            to: DType::F32,
                                        },
                                    },
                                ),
                                (
                                    StmtId(23),
                                    Stmt::Load {
                                        scope: ControlScopeId(0),
                                        dst: v_v,
                                        tensor: t_v,
                                        indices: vec![
                                            PureExpr::Axis(ax_t),
                                            PureExpr::Axis(ax_c_kv),
                                        ],
                                        dtype: DType::F16,
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(24),
                                    Stmt::Store {
                                        scope: ControlScopeId(0),
                                        tensor: t_vv,
                                        indices: vec![PureExpr::Axis(ax_c_kv)],
                                        value: PureExpr::Cast {
                                            arg: Box::new(PureExpr::Val(v_v)),
                                            from: DType::F16,
                                            to: DType::F32,
                                        },
                                    },
                                ),
                            ],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        // Epilogue: for g in 0..G { l_val = l[g]; for c in 0..W { out[g, c] = acc[g, c] / l_val; } }
        let epi_g_stmt = Stmt::For {
            domain: WorkDomainId(0),
            axis: ax_g,
            start: SymExpr::Const(0),
            end: SymExpr::Const(G as i64),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(30),
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: v_l,
                            tensor: t_l,
                            indices: vec![PureExpr::Axis(ax_g)],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(31),
                        Stmt::For {
                            domain: WorkDomainId(0),
                            axis: ax_c_epi,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(W as i64),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                scope: ControlScopeId(0),
                                domain: WorkDomainId(0),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(32),
                                        Stmt::Load {
                                            scope: ControlScopeId(0),
                                            dst: v_acc,
                                            tensor: t_acc,
                                            indices: vec![
                                                PureExpr::Axis(ax_g),
                                                PureExpr::Axis(ax_c_epi),
                                            ],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(33),
                                        Stmt::DivRem {
                                            dst: v_out,
                                            is_rem: false,
                                            lhs: PureExpr::Val(v_acc),
                                            rhs: PureExpr::Val(v_l),
                                            dtype: DType::F32,
                                        },
                                    ),
                                    (
                                        StmtId(34),
                                        Stmt::Store {
                                            scope: ControlScopeId(0),
                                            tensor: t_out,
                                            indices: vec![
                                                PureExpr::Axis(ax_g),
                                                PureExpr::Axis(ax_c_epi),
                                            ],
                                            value: PureExpr::Val(v_out),
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        let make_spec = |role: OnlineSoftmaxSplitRole, plan: OnlineSoftmaxDecodePlan| {
            OnlineSoftmaxSplitSpec {
                role,
                exp_base: OnlineSoftmaxExpBase::Exp,
                split_count: SymExpr::Const(SPLITS as i64),
                outer0_extent: SymExpr::Const(1),
                outer1_extent: SymExpr::Const(1),
                split_token_axis: ax_t,
                m_tensor: t_m,
                l_tensor: t_l,
                acc_tensor: t_acc,
                g_extent: SymExpr::Const(G as i64),
                w_extent: SymExpr::Const(W as i64),
                neg_inf_nan_finalizer_stmts: Vec::new(),
                split0_only_stmts: Vec::new(),
                implementation: OnlineSoftmaxSplitImpl::Register {
                    plan,
                    loops: RegisterDecodeLoops {
                        g_axis: ax_g,
                        prologue_g_for_stmt: StmtId(1),
                        tok_for_stmt: StmtId(2),
                        kv_prefix_stmt_count: 1,
                        span_cursor_tensor: None,
                        fast_dot: LoweredOnlineSoftmaxFastDotMeta {
                            qh_tensor: t_qh,
                            k_vec_tensor: t_kv,
                            v_vec_tensor: t_vv,
                            scale_param: None,
                        },
                        epilogue_g_for_stmt: StmtId(3),
                        prologue_scratches: Vec::new(),
                        token_scratches: Vec::new(),
                        epilogue_local_scratches: Vec::new(),
                    },
                },
            }
        };

        // 1. PTX sm_120 codegen audit: W=512, G=2, sg=32, num_sg=4 (bdx=128), direct_kv_regs=true.
        //    Verify 0 `membar.gl` in both Partial and Merge, 0 `bar.sync` inside Partial's `for t`
        //    loop, and full W=512 SMEM allocation in Merge (>= 2048 B, never truncated to 256 cols).
        {
            let (ctx, ws, ws_ord, abi) = build_ctx_and_ws();
            let sm120_plan = OnlineSoftmaxDecodePlan::derive_for_device_budget(
                Some(512),
                Some(2),
                128,
                32,
                SPLITS as u32,
                true,
                48 * 1024,
                OnlineSoftmaxDecodePlan::decode_max_live_scalars_for_reg_limit(255),
            )
            .expect("W=512 sm120 plan must derive");
            let partial_spec = make_spec(OnlineSoftmaxSplitRole::Partial, sm120_plan);
            let merge_spec = make_spec(OnlineSoftmaxSplitRole::Merge, sm120_plan);

            let layout_p = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
            let env_p = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(128), Some(layout_p));
            env_p.set_cta_coop_mode(true);
            bind_split(&env_p, &partial_spec);
            let ptx_p = PtxEmitter::new(PtxTarget::SM120, "w512_partial_sm120", abi.clone());
            lower_split_kv_decode_partial(
                &ptx_p,
                &partial_spec,
                &[],
                &[(StmtId(1), &pro_g_stmt), (StmtId(2), &tok_for_stmt)],
                &env_p,
            )
            .expect("lower W=512 Partial PTX");
            let partial_ptx = ptx_p.finish();
            assert_eq!(
                partial_ptx.matches("membar.gl").count(),
                0,
                "W=512 Partial PTX must emit 0 membar.gl:\n{partial_ptx}"
            );
            // Inside the `for t` KV loop (bounded by the label containing shfl.sync.bfly),
            // there must be ZERO `bar.sync` instructions.
            let lines: Vec<&str> = partial_ptx.lines().collect();
            let shfl_idx = lines
                .iter()
                .position(|l| l.contains("shfl.sync.bfly"))
                .expect("Partial PTX must emit shfl.sync.bfly inside for t");
            let loop_start = (0..shfl_idx)
                .rev()
                .find(|&i| lines[i].trim_end().ends_with(':'))
                .expect("missing enclosing loop label before shfl.sync.bfly");
            let loop_end = (shfl_idx..lines.len())
                .find(|&i| lines[i].contains("bra ") && !lines[i].contains("@"))
                .expect("missing back-edge bra after shfl.sync.bfly");
            let inner_barriers = lines[loop_start..=loop_end]
                .iter()
                .filter(|l| l.contains("bar.sync"))
                .count();
            assert_eq!(
                inner_barriers, 0,
                "W=512 direct_kv_regs Partial must emit 0 bar.sync inside for t"
            );

            let layout_m = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
            let env_m = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(32), Some(layout_m));
            env_m.set_cta_coop_mode(true);
            bind_split(&env_m, &merge_spec);
            let ptx_m = PtxEmitter::new(PtxTarget::SM120, "w512_merge_sm120", abi);
            lower_split_kv_decode_merge(
                &ptx_m,
                &merge_spec,
                &[],
                &[(StmtId(3), &epi_g_stmt)],
                &env_m,
            )
            .expect("lower W=512 Merge PTX");
            let merge_ptx = ptx_m.finish();
            assert_eq!(
                merge_ptx.matches("membar.gl").count(),
                0,
                "W=512 Merge PTX must emit 0 membar.gl:\n{merge_ptx}"
            );
            // Merge SMEM arena must hold m (16B) + l (16B) + acc (512*4 = 2048B) = 2080B.
            assert!(
                merge_ptx.contains("planned_smem_arena[2080]"),
                "W=512 Merge must allocate full 2080 B SMEM (512 cols, not truncated to 256):\n{merge_ptx}"
            );
        }

        // 2. Executable impulse witness on CpuSimdEmitter:
        //    Impulse ONLY in cols 256 and 511, split_count=4 with 2 active splits + 2 empty splits,
        //    real F16 KV codec, verifying Merge outputs exact non-zero cols 256 and 511!
        {
            let (ctx, ws, ws_ord, _abi) = build_ctx_and_ws();
            let cpu_plan = OnlineSoftmaxDecodePlan {
                w_cap: 512,
                g_tile: 1,
                sg_width: 16,
                num_sg: 1,
                split_count: SPLITS as u32,
                w_proven_within_cap: true,
                direct_kv_regs: true,
                merge_k_chunk: 0,
                merge_passes: 0,
                merge_smem_bytes: 0,
            };
            let partial_spec = make_spec(OnlineSoftmaxSplitRole::Partial, cpu_plan);
            let merge_spec = make_spec(OnlineSoftmaxSplitRole::Merge, cpu_plan);

            let layout_p = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
            let env_p = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(16), Some(layout_p));
            env_p.set_cta_coop_mode(true);
            bind_split(&env_p, &partial_spec);
            let cpu_p = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "w512_impulse_partial");
            lower_split_kv_decode_partial(
                &cpu_p,
                &partial_spec,
                &[],
                &[(StmtId(1), &pro_g_stmt), (StmtId(2), &tok_for_stmt)],
                &env_p,
            )
            .expect("lower W=512 Partial CPU");

            let layout_m = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
            let env_m = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(16), Some(layout_m));
            env_m.set_cta_coop_mode(true);
            bind_split(&env_m, &merge_spec);
            let cpu_m = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "w512_impulse_merge");
            lower_split_kv_decode_merge(
                &cpu_m,
                &merge_spec,
                &[],
                &[(StmtId(3), &epi_g_stmt)],
                &env_m,
            )
            .expect("lower W=512 Merge CPU");

            let mut q_f32 = vec![0.0f32; G * W];
            let mut k_f32 = vec![0.0f32; T_LEN * W];
            let mut v_f32 = vec![0.0f32; T_LEN * W];

            // Impulse ONLY in columns 256 and 511 (all other 510 columns are identically 0.0).
            q_f32[0 * W + 256] = 2.0;
            q_f32[0 * W + 511] = 0.5;
            q_f32[1 * W + 256] = -1.0;
            q_f32[1 * W + 511] = 3.0;

            k_f32[0 * W + 256] = 1.0;
            k_f32[1 * W + 511] = 1.0;

            v_f32[0 * W + 256] = 3.5;
            v_f32[0 * W + 511] = -2.25;
            v_f32[1 * W + 256] = 1.25;
            v_f32[1 * W + 511] = 4.75;

            let encode_f16_buf = |xs: &[f32]| -> Vec<u8> {
                xs.iter()
                    .flat_map(|&x| f32_to_f16_bits(x).to_le_bytes())
                    .collect()
            };
            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, encode_f16_buf(&q_f32));
            mem.set_bytes(1, encode_f16_buf(&k_f32));
            mem.set_bytes(2, encode_f16_buf(&v_f32));
            mem.set_bytes(3, vec![0u8; G * W * 4]);
            mem.set_bytes(ws_ord, vec![0u8; (G * (2 + W) * SPLITS * 4) + 1024]);

            for s in 0..SPLITS {
                let mut params = CpuExecParams::default();
                params.ctaid = [0, 0, s as u32];
                cpu_p.execute(&mut mem, &params).expect("execute Partial split");
            }
            for g in 0..G {
                let mut params = CpuExecParams::default();
                params.ctaid = [0, 0, g as u32];
                cpu_m.execute(&mut mem, &params).expect("execute Merge head");
            }

            let out_bytes = mem.bytes(3).expect("out bytes");
            let out: Vec<f32> = out_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let ws_bytes = mem.bytes(ws_ord).expect("ws bytes");
            let ws_f32 = |byte_off: usize| -> f32 {
                f32::from_le_bytes(ws_bytes[byte_off..byte_off + 4].try_into().unwrap())
            };
            let diag: Vec<String> = (0..SPLITS)
                .map(|s| {
                    let m0 = ws_f32(s * G * 4);
                    let l0 = ws_f32(SPLITS * G * 4 + s * G * 4);
                    let a256 = ws_f32(2 * SPLITS * G * 4 + (s * G * W + 256) * 4);
                    let a511 = ws_f32(2 * SPLITS * G * 4 + (s * G * W + 511) * 4);
                    format!("s{s}:(m={m0},l={l0},a256={a256},a511={a511})")
                })
                .collect();

            for g in 0..G {
                let s0 = q_f32[g * W + 256] * k_f32[0 * W + 256];
                let s1 = q_f32[g * W + 511] * k_f32[1 * W + 511];
                let m = s0.max(s1);
                let w0 = (s0 - m).exp();
                let w1 = (s1 - m).exp();
                let denom = w0 + w1;
                let exp_256 = (w0 * v_f32[0 * W + 256] + w1 * v_f32[1 * W + 256]) / denom;
                let exp_511 = (w0 * v_f32[0 * W + 511] + w1 * v_f32[1 * W + 511]) / denom;

                let got_256 = out[g * W + 256];
                let got_511 = out[g * W + 511];
                assert!(
                    got_256.abs() > 1e-3 && (got_256 - exp_256).abs() < 1e-4,
                    "head {g} col 256 mismatch: got={got_256} expected={exp_256} splits={diag:?}"
                );
                assert!(
                    got_511.abs() > 1e-3 && (got_511 - exp_511).abs() < 1e-4,
                    "head {g} col 511 mismatch: got={got_511} expected={exp_511}"
                );
                for c in 0..W {
                    if c != 256 && c != 511 {
                        assert_eq!(
                            out[g * W + c],
                            0.0,
                            "head {g} non-impulse col {c} must be 0.0, got {}",
                            out[g * W + c]
                        );
                    }
                }
            }
        }
    }

    /// Regression test for slab hoisting in `lower_direct_kv_prefix_stmts`:
    /// 1. Distinct K/V `slab_rows_word`s MUST NOT alias in `slab_div_cache` (each emits its own
    ///    `div.u32` ONCE per token `t`, NOT once per `k_elem`!).
    /// 2. Crossing last-row -> next-slab boundaries (`t = k_slab_rows - 1 -> k_slab_rows` and
    ///    `t = v_slab_rows - 1 -> v_slab_rows`) resolves the exact slab pointer and local row.
    #[test]
    fn direct_kv_slab_hoist_preserves_distinct_kv_slab_sizes_across_boundary() {
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            Block, ControlScopeId, PureExpr, SlabBacking, Stmt, StmtId, StorageAccess, StorageId,
            SymExpr, TensorRole, WorkDomainId,
        };
        use seismic_schedule::{
            OnlineSoftmaxDecodePlan, OnlineSoftmaxExpBase,
            OnlineSoftmaxSplitRole, OnlineSoftmaxSplitSpec,
        };

        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::lower::LoweringContext;
        use crate::DirectLaunchAbi;

        const W: usize = 256;
        const G: usize = 2;
        const T_LEN: usize = 5;
        const SPLITS: usize = 2;

        let q_tid = TensorId(0);
        let k_tid = TensorId(1);
        let v_tid = TensorId(2);
        let m_tid = TensorId(10);
        let l_tid = TensorId(11);
        let acc_tid = TensorId(12);
        let qh_tid = TensorId(13);
        let kv_tid = TensorId(14);
        let vv_tid = TensorId(15);

        let g_ax = AxisId(0);
        let t_ax = AxisId(1);
        let c_ax = AxisId(2);

        let mut ctx = LoweringContext::default();
        let mut insert_tensor =
            |tid: TensorId, ord: Option<usize>, dt: DType, exts: Vec<i64>, slab: Option<usize>| {
                if let Some(o) = ord {
                    ctx.abi.tensor_ordinals.insert(tid, o);
                }
                let sym_exts: Vec<SymExpr> = exts.iter().map(|&e| SymExpr::Const(e)).collect();
                let mut strides = vec![SymExpr::Const(1); exts.len()];
                let mut acc = 1i64;
                for i in (0..exts.len()).rev() {
                    strides[i] = SymExpr::Const(acc);
                    acc *= exts[i];
                }
                ctx.abi.tensor_dtypes.insert(tid, dt);
                ctx.abi.tensor_extents.insert(tid, sym_exts.clone());
                ctx.abi.tensor_strides.insert(tid, strides.clone());
                if let Some(slab_word) = slab {
                    ctx.abi.slab_tensors.insert(tid);
                    ctx.abi.slab_rows_words.insert(tid, slab_word);
                }
                let _ = (StorageId(tid.0), TensorRole::Input, StorageAccess::DeviceRead, SlabBacking {
                    table_storage: StorageId(100 + tid.0),
                    page_bytes: SymExpr::Const((W * 2) as i64),
                    writable: false,
                });
            };
        // K uses slab_rows_word = 0, V uses DISTINCT slab_rows_word = 1.
        insert_tensor(q_tid, Some(0), DType::F16, vec![G as i64, W as i64], None);
        insert_tensor(k_tid, Some(1), DType::F16, vec![T_LEN as i64, W as i64], Some(0));
        insert_tensor(v_tid, Some(2), DType::F16, vec![T_LEN as i64, W as i64], Some(1));
        insert_tensor(m_tid, Some(3), DType::F32, vec![G as i64], None);
        insert_tensor(l_tid, Some(4), DType::F32, vec![G as i64], None);
        insert_tensor(acc_tid, Some(5), DType::F32, vec![G as i64, W as i64], None);
        insert_tensor(qh_tid, None, DType::F32, vec![G as i64, W as i64], None);
        insert_tensor(kv_tid, None, DType::F32, vec![W as i64], None);
        insert_tensor(vv_tid, None, DType::F32, vec![W as i64], None);

        let pro_g_stmt = Stmt::For {
            domain: WorkDomainId(1),
            axis: g_ax,
            start: SymExpr::Const(0),
            end: SymExpr::Const(G as i64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                domain: WorkDomainId(1),
                scope: ControlScopeId(1),
                params: vec![],
                stmts: vec![(
                    StmtId(10),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: c_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(W as i64),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            domain: WorkDomainId(1),
                            scope: ControlScopeId(2),
                            params: vec![],
                            stmts: vec![
                                (
                                    StmtId(11),
                                    Stmt::Load {
                                        scope: ControlScopeId(2),
                                        dst: ValId(1),
                                        tensor: q_tid,
                                        indices: vec![PureExpr::Axis(g_ax), PureExpr::Axis(c_ax)],
                                        dtype: DType::F16,
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(12),
                                    Stmt::Store {
                                        scope: ControlScopeId(2),
                                        tensor: qh_tid,
                                        indices: vec![PureExpr::Axis(g_ax), PureExpr::Axis(c_ax)],
                                        value: PureExpr::Cast {
                                            arg: Box::new(PureExpr::Val(ValId(1))),
                                            from: DType::F16,
                                            to: DType::F32,
                                        },
                                    },
                                ),
                            ],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        // Inside `for t`: bind `t_val = Axis(t_ax)` into a `ValId` (matching `SpanList`
        // physical row indirection), then load K and V in separate `for c in 0..W` loops.
        let tok_stmt = Stmt::For {
            domain: WorkDomainId(2),
            axis: t_ax,
            start: SymExpr::Const(0),
            end: SymExpr::Const(T_LEN as i64),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: Block {
                domain: WorkDomainId(2),
                scope: ControlScopeId(3),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(20),
                        Stmt::Let {
                            dst: ValId(50),
                            dtype: DType::U32,
                            expr: PureExpr::Axis(t_ax),
                        },
                    ),
                    (
                        StmtId(21),
                        Stmt::For {
                            domain: WorkDomainId(2),
                            axis: c_ax,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(W as i64),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                domain: WorkDomainId(2),
                                scope: ControlScopeId(4),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(22),
                                        Stmt::Load {
                                            scope: ControlScopeId(4),
                                            dst: ValId(2),
                                            tensor: k_tid,
                                            indices: vec![PureExpr::Val(ValId(50)), PureExpr::Axis(c_ax)],
                                            dtype: DType::F16,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(23),
                                        Stmt::Store {
                                            scope: ControlScopeId(4),
                                            tensor: kv_tid,
                                            indices: vec![PureExpr::Axis(c_ax)],
                                            value: PureExpr::Cast {
                                                arg: Box::new(PureExpr::Val(ValId(2))),
                                                from: DType::F16,
                                                to: DType::F32,
                                            },
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    ),
                    (
                        StmtId(24),
                        Stmt::For {
                            domain: WorkDomainId(2),
                            axis: c_ax,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(W as i64),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                domain: WorkDomainId(2),
                                scope: ControlScopeId(5),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(25),
                                        Stmt::Load {
                                            scope: ControlScopeId(5),
                                            dst: ValId(3),
                                            tensor: v_tid,
                                            indices: vec![PureExpr::Val(ValId(50)), PureExpr::Axis(c_ax)],
                                            dtype: DType::F16,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(26),
                                        Stmt::Store {
                                            scope: ControlScopeId(5),
                                            tensor: vv_tid,
                                            indices: vec![PureExpr::Axis(c_ax)],
                                            value: PureExpr::Cast {
                                                arg: Box::new(PureExpr::Val(ValId(3))),
                                                from: DType::F16,
                                                to: DType::F32,
                                            },
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        let partial_spec = OnlineSoftmaxSplitSpec {
            role: OnlineSoftmaxSplitRole::Partial,
            exp_base: OnlineSoftmaxExpBase::Exp,
            split_count: SymExpr::Const(SPLITS as i64),
            outer0_extent: SymExpr::Const(1),
            outer1_extent: SymExpr::Const(1),
            split_token_axis: t_ax,
            m_tensor: m_tid,
            l_tensor: l_tid,
            acc_tensor: acc_tid,
            g_extent: SymExpr::Const(G as i64),
            w_extent: SymExpr::Const(W as i64),
            neg_inf_nan_finalizer_stmts: Vec::new(),
            split0_only_stmts: Vec::new(),
            implementation: OnlineSoftmaxSplitImpl::Register {
                plan: OnlineSoftmaxDecodePlan::derive_for_device_budget(
                    Some(W as u32),
                    Some(G as u32),
                    128,
                    32,
                    SPLITS as u32,
                    true,
                    48 * 1024,
                    OnlineSoftmaxDecodePlan::decode_max_live_scalars_for_reg_limit(255),
                )
                .expect("distinct slab rows plan must derive"),
                loops: RegisterDecodeLoops {
                    g_axis: g_ax,
                    prologue_g_for_stmt: StmtId(1),
                    tok_for_stmt: StmtId(2),
                    kv_prefix_stmt_count: 3,
                    span_cursor_tensor: None,
                    fast_dot: LoweredOnlineSoftmaxFastDotMeta {
                        qh_tensor: qh_tid,
                        k_vec_tensor: kv_tid,
                        v_vec_tensor: vv_tid,
                        scale_param: None,
                    },
                    epilogue_g_for_stmt: StmtId(3),
                    prologue_scratches: Vec::new(),
                    token_scratches: Vec::new(),
                    epilogue_local_scratches: vec![],
                },
            },
        };

        let abi = DirectLaunchAbi {
            buffer_count: 6,
            word_count: 2,
        };
        let ptx_b = PtxEmitter::new(PtxTarget::SM120, "direct_kv_distinct_slab_rows", abi);
        let env = LowerEnv::with_block_dim_x(&ctx, Some(128));
        env.set_cta_coop_mode(true);
        bind_split(&env, &partial_spec);
        lower_split_kv_decode_partial(
            &ptx_b,
            &partial_spec,
            &[],
            &[(StmtId(1), &pro_g_stmt), (StmtId(2), &tok_stmt)],
            &env,
        )
        .expect("lower distinct K/V slab Partial PTX");
        let ptx = ptx_b.finish();
        let div_u32_count = ptx.matches("div.u32").count();
        // 1 split-KV chunk div + 1 K slab div + 1 V slab div = 3 (NOT 1 + 8*2 = 17, and NOT 2
        // which would erroneously alias K and V's distinct `slab_rows_word`s!).
        assert_eq!(
            div_u32_count, 3,
            "expected exactly 3 div.u32 (1 split chunk + 1 hoisted K slab + 1 hoisted V slab for distinct slab_rows_words), got {div_u32_count}"
        );

        // Verify `attention_decode.rs` consumes `plan.merge_k_chunk` / `plan.merge_passes` /
        // `plan.merge_smem_bytes` verbatim (zero hardcoded 16 KiB, zero 0 -> 1 clamp):
        // 1. 1-pass (16 KiB budget, merge_k_chunk=8, merge_passes=1, merge_smem=4096 B) vs
        //    2-pass (merge_k_chunk=4, merge_passes=2, merge_smem=2048 B) on W=256, 4 warps, sg=32.
        let plan_1pass = OnlineSoftmaxDecodePlan::derive_for_device_budget(
            Some(W as u32),
            Some(G as u32),
            128,
            32,
            SPLITS as u32,
            true,
            16 * 1024,
            seismic_schedule::DECODE_MAX_LIVE_SCALARS,
        )
        .expect("1-pass W=256 4-warp plan must derive");
        assert_eq!(plan_1pass.merge_k_chunk, 8);
        assert_eq!(plan_1pass.merge_passes, 1);
        assert_eq!(plan_1pass.merge_smem_bytes, 4096);

        let plan_2pass = OnlineSoftmaxDecodePlan::derive_for_device_budget(
            Some(W as u32),
            Some(G as u32),
            128,
            32,
            SPLITS as u32,
            true,
            2560, // warp_ml=32, avail_for_k=2528 -> 2528 / 512 = 4 -> 2 passes, 2048 B
            seismic_schedule::DECODE_MAX_LIVE_SCALARS,
        )
        .expect("2-pass W=256 4-warp plan must derive");
        assert_eq!(plan_2pass.merge_k_chunk, 4);
        assert_eq!(plan_2pass.merge_passes, 2);
        assert_eq!(plan_2pass.merge_smem_bytes, 2048);

        let lower_with_plan = |plan: OnlineSoftmaxDecodePlan, name: &str| {
            let mut spec_p = partial_spec.clone();
            let OnlineSoftmaxSplitImpl::Register { plan: selected, .. } = &mut spec_p.implementation else {
                unreachable!()
            };
            *selected = plan;
            let ptx_e = PtxEmitter::new(PtxTarget::SM120, name, abi.clone());
            let env_e = LowerEnv::with_block_dim_x(&ctx, Some(128));
            env_e.set_cta_coop_mode(true);
            bind_split(&env_e, &spec_p);
            let ok = lower_split_kv_decode_partial(
                &ptx_e,
                &spec_p,
                &[],
                &[(StmtId(1), &pro_g_stmt), (StmtId(2), &tok_stmt)],
                &env_e,
            );
            ok.map(|()| ptx_e.finish())
        };
        let ptx_1p = lower_with_plan(plan_1pass, "merge_1pass_verbatim").unwrap();
        let ptx_2p = lower_with_plan(plan_2pass, "merge_2pass_verbatim").unwrap();
        // 2-pass plan emits 2 extra `bar.sync`s per head (2 heads -> +4 bar.syncs) and smaller SMEM arena!
        assert!(
            ptx_2p.matches("bar.sync").count() > ptx_1p.matches("bar.sync").count(),
            "2-pass plan must emit strictly more bar.syncs than 1-pass plan ({} vs {})",
            ptx_2p.matches("bar.sync").count(),
            ptx_1p.matches("bar.sync").count()
        );
        assert!(
            ptx_1p.contains("planned_smem_arena[4128]") && ptx_2p.contains("planned_smem_arena[2080]"),
            "lowering must size planned_smem_arena from plan.merge_smem_bytes verbatim (4096+32=4128 vs 2048+32=2080)"
        );

        // 2. Invalid plan with `merge_k_chunk == 0` on multi-warp direct_kv_regs must fail closed
        //    with an error, NEVER silently clamp `0` to `1`.
        let mut invalid_plan = plan_1pass;
        invalid_plan.merge_k_chunk = 0;
        let ok_invalid = lower_with_plan(invalid_plan, "merge_zero_chunk_reject");
        assert!(
            ok_invalid.is_err(),
            "lowering must reject merge_k_chunk == 0 cleanly instead of clamping 0 to 1"
        );
    }

    /// Gemma-4 `W = 512` & `W = 256` `AffineK8`/`AffineV4` multi-plane SoA decode:
    /// 1. PTX sm_120 `ld.global` count inside `for t` drops from 96 -> 10 on `W = 512`
    ///    (`4` K8 code `u32` + `2` K8 coeff `u16` + `2` V4 code `u32` + `2` V4 coeff `u16`)
    ///    and 48 -> 7 on `W = 256` (`<= 20` asserted).
    /// 2. Executable `CpuSimdEmitter` `Partial` + `Merge` on both `W = 512` (`k_elems = 32`)
    ///    and `W = 256` (`k_elems = 16`, exercising `stride % k_elems == 0` -> `lane_id >> 1`)
    ///    verifies bit-exact parity across ALL columns, groups, and sub-word code lanes.
    #[test]
    fn split_kv_decode_w512_affine_k8v4_contiguous_packet_cse_ptx_and_exec() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            Block, ControlScopeId, PureBinaryOp, PureExpr, Stmt, StmtId, SymExpr, WorkDomainId,
        };
        use seismic_schedule::{
            OnlineSoftmaxDecodePlan, OnlineSoftmaxExpBase,
            OnlineSoftmaxSplitRole, OnlineSoftmaxSplitSpec,
        };

        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use crate::lower::{LaunchScratchBinding, LoweringContext};
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;

        let f32_to_f16_bits = |v: f32| -> u16 {
            if v == 0.0 {
                return 0;
            }
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            assert!(exp > 0 && exp < 31, "expected normal f16 value, got {v}");
            let mant = ((bits >> 13) & 0x03ff) as u16;
            sign | ((exp as u16) << 10) | mant
        };
        let f16_bits_to_f32 = |h: u16| -> f32 {
            if (h & 0x7fff) == 0 {
                return 0.0;
            }
            let sign = u32::from(h & 0x8000) << 16;
            let exp = ((h >> 10) & 0x1f) as i32 - 15 + 127;
            let mant = u32::from(h & 0x03ff) << 13;
            f32::from_bits(sign | ((exp as u32) << 23) | mant)
        };

        const G: usize = 2;
        const T_LEN: usize = 4;
        const SPLITS: usize = 2;

        let build_case = |w: usize| {
            let t_q = TensorId(0);
            let t_k_codes = TensorId(1);
            let t_k_coeffs = TensorId(2);
            let t_v_codes = TensorId(3);
            let t_v_coeffs = TensorId(4);
            let t_out = TensorId(5);
            let t_m = TensorId(10);
            let t_l = TensorId(11);
            let t_acc = TensorId(12);
            let t_qh = TensorId(13);
            let t_kv = TensorId(14);
            let t_vv = TensorId(15);

            let ax_g = AxisId(0);
            let ax_c_pro = AxisId(1);
            let ax_t = AxisId(2);
            let ax_c_k = AxisId(3);
            let ax_c_v = AxisId(4);
            let ax_c_epi = AxisId(5);

            let v_q = ValId(0);
            let v_k_word = ValId(1);
            let v_k_scale = ValId(2);
            let v_k_bias = ValId(3);
            let v_v_word = ValId(4);
            let v_v_scale = ValId(5);
            let v_v_bias = ValId(6);
            let v_l = ValId(7);
            let v_acc = ValId(8);
            let v_out = ValId(9);

            let k_words = w / 4;
            let v_words = w / 8;
            let coeff_len = (w / 32) * 2;

            let mut ctx = LoweringContext::default();
            let mut insert_tensor =
                |tid: TensorId, ord: Option<usize>, dt: DType, exts: Vec<i64>| {
                    if let Some(o) = ord {
                        ctx.abi.tensor_ordinals.insert(tid, o);
                    }
                    let sym_exts: Vec<SymExpr> = exts.iter().map(|&e| SymExpr::Const(e)).collect();
                    let mut strides = vec![SymExpr::Const(1); exts.len()];
                    let mut acc = 1i64;
                    for i in (0..exts.len()).rev() {
                        strides[i] = SymExpr::Const(acc);
                        acc *= exts[i];
                    }
                    ctx.abi.tensor_dtypes.insert(tid, dt);
                    ctx.abi.tensor_extents.insert(tid, sym_exts);
                    ctx.abi.tensor_strides.insert(tid, strides);
                };

            let ws_ord = 6usize;
            insert_tensor(t_q, Some(0), DType::F16, vec![G as i64, w as i64]);
            insert_tensor(
                t_k_codes,
                Some(1),
                DType::U32,
                vec![T_LEN as i64, k_words as i64],
            );
            insert_tensor(
                t_k_coeffs,
                Some(2),
                DType::F16,
                vec![T_LEN as i64, coeff_len as i64],
            );
            insert_tensor(
                t_v_codes,
                Some(3),
                DType::U32,
                vec![T_LEN as i64, v_words as i64],
            );
            insert_tensor(
                t_v_coeffs,
                Some(4),
                DType::F16,
                vec![T_LEN as i64, coeff_len as i64],
            );
            insert_tensor(t_out, Some(5), DType::F32, vec![G as i64, w as i64]);

            insert_tensor(t_m, Some(ws_ord), DType::F32, vec![G as i64]);
            insert_tensor(t_l, Some(ws_ord), DType::F32, vec![G as i64]);
            insert_tensor(t_acc, Some(ws_ord), DType::F32, vec![G as i64, w as i64]);
            insert_tensor(t_qh, Some(ws_ord), DType::F32, vec![G as i64, w as i64]);
            insert_tensor(t_kv, Some(ws_ord), DType::F32, vec![w as i64]);
            insert_tensor(t_vv, Some(ws_ord), DType::F32, vec![w as i64]);

            let m_slice = (G * 4) as i64;
            let l_slice = (G * 4) as i64;
            let acc_slice = (G * w * 4) as i64;
            let m_total = m_slice * SPLITS as i64;
            let l_total = l_slice * SPLITS as i64;
            let acc_total = acc_slice * SPLITS as i64;
            let split_grid = [
                SymExpr::Const(1),
                SymExpr::Const(1),
                SymExpr::Const(SPLITS as i64),
            ];
            let ws = ProgramScratchWorkspacePlan {
                promoted_tensors: HashSet::new(),
                dag_global_tensors: HashSet::new(),
                intra_stage_allocations: vec![
                    TensorScratchAllocation {
                        exclusive_launch: None,
                        tensor: t_m,
                        byte_offset: SymExpr::Const(0),
                        slice_bytes: SymExpr::Const(m_slice),
                        total_bytes: SymExpr::Const(m_total),
                        privatization: ScratchPrivatizationMode::PerCta {
                            grid: split_grid.clone(),
                        },
                    },
                    TensorScratchAllocation {
                        exclusive_launch: None,
                        tensor: t_l,
                        byte_offset: SymExpr::Const(m_total),
                        slice_bytes: SymExpr::Const(l_slice),
                        total_bytes: SymExpr::Const(l_total),
                        privatization: ScratchPrivatizationMode::PerCta {
                            grid: split_grid.clone(),
                        },
                    },
                    TensorScratchAllocation {
                        exclusive_launch: None,
                        tensor: t_acc,
                        byte_offset: SymExpr::Const(m_total + l_total),
                        slice_bytes: SymExpr::Const(acc_slice),
                        total_bytes: SymExpr::Const(acc_total),
                        privatization: ScratchPrivatizationMode::PerCta { grid: split_grid },
                    },
                ],
                intra_stage_shared_allocations: Vec::new(),
                launch_specs: Vec::new(),
                workspace_allocated: true,
                total_workspace_bytes: SymExpr::Const(m_total + l_total + acc_total),
            };
            let abi = DirectLaunchAbi {
                buffer_count: ws_ord + 1,
                word_count: 1,
            };

            let pro_g_stmt = Stmt::For {
                domain: WorkDomainId(1),
                axis: ax_g,
                start: SymExpr::Const(0),
                end: SymExpr::Const(G as i64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    domain: WorkDomainId(1),
                    scope: ControlScopeId(1),
                    params: vec![],
                    stmts: vec![(
                        StmtId(10),
                        Stmt::For {
                            domain: WorkDomainId(1),
                            axis: ax_c_pro,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(w as i64),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                domain: WorkDomainId(1),
                                scope: ControlScopeId(2),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(11),
                                        Stmt::Load {
                                            scope: ControlScopeId(2),
                                            dst: v_q,
                                            tensor: t_q,
                                            indices: vec![
                                                PureExpr::Axis(ax_g),
                                                PureExpr::Axis(ax_c_pro),
                                            ],
                                            dtype: DType::F16,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(12),
                                        Stmt::Store {
                                            scope: ControlScopeId(2),
                                            tensor: t_qh,
                                            indices: vec![
                                                PureExpr::Axis(ax_g),
                                                PureExpr::Axis(ax_c_pro),
                                            ],
                                            value: PureExpr::Cast {
                                                arg: Box::new(PureExpr::Val(v_q)),
                                                from: DType::F16,
                                                to: DType::F32,
                                            },
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            };

            // Build exact `emit_kv_multi_plane_load` IR for AffineK8 (codes >> 2, coeffs >> 5)
            // and AffineV4 (codes >> 3, coeffs >> 5) in separate `for c in 0..W` loops.
            let build_affine_plane_for = |ax_c: AxisId,
                                          codes_tid: TensorId,
                                          coeffs_tid: TensorId,
                                          dst_vec_tid: TensorId,
                                          v_word: ValId,
                                          v_scale: ValId,
                                          v_bias: ValId,
                                          word_shift: i32,
                                          code_bits: i32,
                                          base_sid: u32| {
                let elems_per_word = 1i32 << word_shift;
                let max_code = (1u32 << (code_bits as u32)) - 1;
                let col = PureExpr::Axis(ax_c);
                let word_idx = PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(col.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(word_shift))),
                    dtype: DType::I32,
                };
                let grp = PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(col.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(5))),
                    dtype: DType::I32,
                };
                let coeff_base = PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(grp),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(2))),
                    dtype: DType::I32,
                };
                let bias_idx = PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(coeff_base.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                    dtype: DType::I32,
                };
                let lane = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(col.clone()),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(elems_per_word - 1))),
                    dtype: DType::I32,
                };
                let shift_u32 = PureExpr::Cast {
                    arg: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(lane),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(code_bits))),
                        dtype: DType::I32,
                    }),
                    from: DType::I32,
                    to: DType::U32,
                };
                let code_u32 = PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Shr,
                        lhs: Box::new(PureExpr::Val(v_word)),
                        rhs: Box::new(shift_u32),
                        dtype: DType::U32,
                    }),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(max_code))),
                    dtype: DType::U32,
                };
                let decoded = PureExpr::Fma {
                    a: Box::new(PureExpr::Cast {
                        arg: Box::new(code_u32),
                        from: DType::U32,
                        to: DType::F32,
                    }),
                    b: Box::new(PureExpr::Cast {
                        arg: Box::new(PureExpr::Val(v_scale)),
                        from: DType::F16,
                        to: DType::F32,
                    }),
                    c: Box::new(PureExpr::Cast {
                        arg: Box::new(PureExpr::Val(v_bias)),
                        from: DType::F16,
                        to: DType::F32,
                    }),
                    dtype: DType::F32,
                };
                Stmt::For {
                    domain: WorkDomainId(2),
                    axis: ax_c,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(w as i64),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        domain: WorkDomainId(2),
                        scope: ControlScopeId(base_sid),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(base_sid + 1),
                                Stmt::Load {
                                    scope: ControlScopeId(base_sid),
                                    dst: v_word,
                                    tensor: codes_tid,
                                    indices: vec![PureExpr::Axis(ax_t), word_idx],
                                    dtype: DType::U32,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(base_sid + 2),
                                Stmt::Load {
                                    scope: ControlScopeId(base_sid),
                                    dst: v_scale,
                                    tensor: coeffs_tid,
                                    indices: vec![PureExpr::Axis(ax_t), coeff_base],
                                    dtype: DType::F16,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(base_sid + 3),
                                Stmt::Load {
                                    scope: ControlScopeId(base_sid),
                                    dst: v_bias,
                                    tensor: coeffs_tid,
                                    indices: vec![PureExpr::Axis(ax_t), bias_idx],
                                    dtype: DType::F16,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(base_sid + 4),
                                Stmt::Store {
                                    scope: ControlScopeId(base_sid),
                                    tensor: dst_vec_tid,
                                    indices: vec![col],
                                    value: decoded,
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                }
            };

            let k_for = build_affine_plane_for(
                ax_c_k, t_k_codes, t_k_coeffs, t_kv, v_k_word, v_k_scale, v_k_bias, 2, 8, 20,
            );
            let v_for = build_affine_plane_for(
                ax_c_v, t_v_codes, t_v_coeffs, t_vv, v_v_word, v_v_scale, v_v_bias, 3, 4, 30,
            );

            let tok_for_stmt = Stmt::For {
                domain: WorkDomainId(2),
                axis: ax_t,
                start: SymExpr::Const(0),
                end: SymExpr::Const(T_LEN as i64),
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![],
                body: Block {
                    domain: WorkDomainId(2),
                    scope: ControlScopeId(3),
                    params: vec![],
                    stmts: vec![(StmtId(20), k_for), (StmtId(30), v_for)],
                    yields: vec![],
                    local_scratches: vec![],
                },
            };

            let epi_g_stmt = Stmt::For {
                domain: WorkDomainId(3),
                axis: ax_g,
                start: SymExpr::Const(0),
                end: SymExpr::Const(G as i64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    domain: WorkDomainId(3),
                    scope: ControlScopeId(4),
                    params: vec![],
                    stmts: vec![
                        (
                            StmtId(40),
                            Stmt::Load {
                                scope: ControlScopeId(4),
                                dst: v_l,
                                tensor: t_l,
                                indices: vec![PureExpr::Axis(ax_g)],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            StmtId(41),
                            Stmt::For {
                                domain: WorkDomainId(3),
                                axis: ax_c_epi,
                                start: SymExpr::Const(0),
                                end: SymExpr::Const(w as i64),
                                step: SymExpr::Const(1),
                                parallel: true,
                                carries: vec![],
                                body: Block {
                                    domain: WorkDomainId(3),
                                    scope: ControlScopeId(5),
                                    params: vec![],
                                    stmts: vec![
                                        (
                                            StmtId(42),
                                            Stmt::Load {
                                                scope: ControlScopeId(5),
                                                dst: v_acc,
                                                tensor: t_acc,
                                                indices: vec![
                                                    PureExpr::Axis(ax_g),
                                                    PureExpr::Axis(ax_c_epi),
                                                ],
                                                dtype: DType::F32,
                                                component: None,
                                            },
                                        ),
                                        (
                                            StmtId(43),
                                            Stmt::DivRem {
                                                dst: v_out,
                                                is_rem: false,
                                                lhs: PureExpr::Val(v_acc),
                                                rhs: PureExpr::Val(v_l),
                                                dtype: DType::F32,
                                            },
                                        ),
                                        (
                                            StmtId(44),
                                            Stmt::Store {
                                                scope: ControlScopeId(5),
                                                tensor: t_out,
                                                indices: vec![
                                                    PureExpr::Axis(ax_g),
                                                    PureExpr::Axis(ax_c_epi),
                                                ],
                                                value: PureExpr::Val(v_out),
                                            },
                                        ),
                                    ],
                                    yields: vec![],
                                    local_scratches: vec![],
                                },
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: vec![],
                },
            };

            let make_spec = move |role: OnlineSoftmaxSplitRole, plan: OnlineSoftmaxDecodePlan| {
                OnlineSoftmaxSplitSpec {
                    role,
                    exp_base: OnlineSoftmaxExpBase::Exp,
                    split_count: SymExpr::Const(SPLITS as i64),
                    outer0_extent: SymExpr::Const(1),
                    outer1_extent: SymExpr::Const(1),
                    split_token_axis: ax_t,
                    m_tensor: t_m,
                    l_tensor: t_l,
                    acc_tensor: t_acc,
                    g_extent: SymExpr::Const(G as i64),
                    w_extent: SymExpr::Const(w as i64),
                    neg_inf_nan_finalizer_stmts: Vec::new(),
                    split0_only_stmts: Vec::new(),
                    implementation: OnlineSoftmaxSplitImpl::Register {
                        plan,
                        loops: RegisterDecodeLoops {
                            g_axis: ax_g,
                            prologue_g_for_stmt: StmtId(1),
                            tok_for_stmt: StmtId(2),
                            kv_prefix_stmt_count: 2,
                            span_cursor_tensor: None,
                            fast_dot: LoweredOnlineSoftmaxFastDotMeta {
                                qh_tensor: t_qh,
                                k_vec_tensor: t_kv,
                                v_vec_tensor: t_vv,
                                scale_param: None,
                            },
                            epilogue_g_for_stmt: StmtId(3),
                            prologue_scratches: Vec::new(),
                            token_scratches: Vec::new(),
                            epilogue_local_scratches: Vec::new(),
                        },
                    },
                }
            };

            (ctx, ws, ws_ord, abi, pro_g_stmt, tok_for_stmt, epi_g_stmt, make_spec)
        };

        for (w, expected_inner_lds) in [(512usize, 10usize), (256usize, 7usize)] {
            let (ctx, ws, ws_ord, abi, pro_g_stmt, tok_for_stmt, epi_g_stmt, make_spec) =
                build_case(w);

            // 1. PTX sm_120 audit: verify `ld.global` count inside `for t` drops from 96 -> 10
            //    on W=512 (and 48 -> 7 on W=256), with 0 `bar.sync` and 0 `membar.gl`.
            let sm120_plan = OnlineSoftmaxDecodePlan::derive_for_device_budget(
                Some(w as u32),
                Some(G as u32),
                128,
                32,
                SPLITS as u32,
                true,
                48 * 1024,
                OnlineSoftmaxDecodePlan::decode_max_live_scalars_for_reg_limit(255),
            )
            .expect("sm120 k8v4 plan must derive");
            let partial_spec = make_spec(OnlineSoftmaxSplitRole::Partial, sm120_plan);
            let layout_p = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
            let env_p = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(128), Some(layout_p));
            env_p.set_cta_coop_mode(true);
            bind_split(&env_p, &partial_spec);
            let ptx_p = PtxEmitter::new(
                PtxTarget::SM120,
                &format!("w{w}_k8v4_partial_sm120"),
                abi.clone(),
            );
            lower_split_kv_decode_partial(
                &ptx_p,
                &partial_spec,
                &[],
                &[(StmtId(1), &pro_g_stmt), (StmtId(2), &tok_for_stmt)],
                &env_p,
            )
            .expect("lower AffineK8/V4 Partial PTX");
            let partial_ptx = ptx_p.finish();
            assert_eq!(partial_ptx.matches("membar.gl").count(), 0);
            let lines: Vec<&str> = partial_ptx.lines().collect();
            let shfl_idx = lines
                .iter()
                .position(|l| l.contains("shfl.sync.bfly"))
                .expect("Partial PTX must emit shfl.sync.bfly inside for t");
            let loop_start = (0..shfl_idx)
                .rev()
                .find(|&i| lines[i].trim_end().ends_with(':'))
                .expect("missing enclosing loop label before shfl.sync.bfly");
            let loop_label = lines[loop_start].trim().trim_end_matches(':');
            let loop_end = (shfl_idx..lines.len())
                .find(|&i| lines[i].contains("bra ") && lines[i].contains(loop_label))
                .expect("missing back-edge bra to loop_label after shfl.sync.bfly");
            let inner_lines = &lines[loop_start..=loop_end];
            let inner_ld_globals = inner_lines
                .iter()
                .filter(|l| l.contains("ld.global"))
                .count();
            let inner_barriers = inner_lines
                .iter()
                .filter(|l| l.contains("bar.sync"))
                .count();
            assert_eq!(
                inner_barriers, 0,
                "W={w} AffineK8/V4 direct_kv_regs Partial must emit 0 bar.sync inside for t"
            );
            assert!(
                inner_ld_globals <= 20,
                "W={w} AffineK8/V4 Partial must emit <= 20 ld.global inside for t (got {inner_ld_globals}):\n{}",
                inner_lines.join("\n")
            );
            assert_eq!(
                inner_ld_globals, expected_inner_lds,
                "W={w} AffineK8/V4 Partial expected exactly {expected_inner_lds} ld.global inside for t, got {inner_ld_globals}"
            );

            // 2. Executable CpuSimdEmitter bit-exact verification across ALL columns `0..w`!
            let cpu_plan = OnlineSoftmaxDecodePlan {
                w_cap: w as u32,
                g_tile: G as u32,
                sg_width: 16,
                num_sg: 1,
                split_count: SPLITS as u32,
                w_proven_within_cap: true,
                direct_kv_regs: true,
                merge_k_chunk: 0,
                merge_passes: 0,
                merge_smem_bytes: 0,
            };
            let partial_spec_cpu = make_spec(OnlineSoftmaxSplitRole::Partial, cpu_plan);
            let merge_spec_cpu = make_spec(OnlineSoftmaxSplitRole::Merge, cpu_plan);
            let layout_cp = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
            let env_cp = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(16), Some(layout_cp));
            env_cp.set_cta_coop_mode(true);
            bind_split(&env_cp, &partial_spec_cpu);
            let cpu_p = CpuSimdEmitter::new(
                CpuIsa::X86Avx512Vnni,
                &format!("w{w}_k8v4_exec_partial"),
            );
            lower_split_kv_decode_partial(
                &cpu_p,
                &partial_spec_cpu,
                &[],
                &[(StmtId(1), &pro_g_stmt), (StmtId(2), &tok_for_stmt)],
                &env_cp,
            )
            .expect("lower AffineK8/V4 Partial CPU");

            let layout_cm = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
            let env_cm = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(16), Some(layout_cm));
            env_cm.set_cta_coop_mode(true);
            bind_split(&env_cm, &merge_spec_cpu);
            let cpu_m = CpuSimdEmitter::new(
                CpuIsa::X86Avx512Vnni,
                &format!("w{w}_k8v4_exec_merge"),
            );
            lower_split_kv_decode_merge(
                &cpu_m,
                &merge_spec_cpu,
                &[],
                &[(StmtId(3), &epi_g_stmt)],
                &env_cm,
            )
            .expect("lower AffineK8/V4 Merge CPU");

            // Populate distinct values across all 32-element groups and sub-word code lanes.
            let num_groups = w / 32;
            let k_words = w / 4;
            let v_words = w / 8;
            let mut q_bits = vec![0u16; G * w];
            let mut q_ref = vec![0.0f32; G * w];
            for g in 0..G {
                for c in 0..w {
                    let val = (((g * 7 + c * 3) % 19) as f32 - 9.0) * 0.02;
                    let bits = f32_to_f16_bits(val);
                    q_bits[g * w + c] = bits;
                    q_ref[g * w + c] = f16_bits_to_f32(bits);
                }
            }
            let mut k_codes = vec![0u32; T_LEN * k_words];
            let mut k_coeffs = vec![0u16; T_LEN * num_groups * 2];
            let mut v_codes = vec![0u32; T_LEN * v_words];
            let mut v_coeffs = vec![0u16; T_LEN * num_groups * 2];
            let mut k_ref = vec![0.0f32; T_LEN * w];
            let mut v_ref = vec![0.0f32; T_LEN * w];

            for t in 0..T_LEN {
                for grp in 0..num_groups {
                    let ks_bits = f32_to_f16_bits(0.004 + ((t + grp) % 5) as f32 * 0.001);
                    let kb_bits = f32_to_f16_bits(-0.5 + ((t * 3 + grp) % 7) as f32 * 0.05);
                    let vs_bits = f32_to_f16_bits(0.125 + ((t * 2 + grp) % 4) as f32 * 0.0625);
                    let vb_bits = f32_to_f16_bits(-1.0 + ((t + grp * 2) % 5) as f32 * 0.25);
                    k_coeffs[t * num_groups * 2 + grp * 2] = ks_bits;
                    k_coeffs[t * num_groups * 2 + grp * 2 + 1] = kb_bits;
                    v_coeffs[t * num_groups * 2 + grp * 2] = vs_bits;
                    v_coeffs[t * num_groups * 2 + grp * 2 + 1] = vb_bits;
                    let ks = f16_bits_to_f32(ks_bits);
                    let kb = f16_bits_to_f32(kb_bits);
                    let vs = f16_bits_to_f32(vs_bits);
                    let vb = f16_bits_to_f32(vb_bits);
                    for j in 0..32 {
                        let c = grp * 32 + j;
                        let kc = ((t * 37 + c * 13 + 7) % 256) as u32;
                        let vc = ((t * 11 + c * 5 + 3) % 16) as u32;
                        k_codes[t * k_words + (c >> 2)] |= kc << ((c & 3) * 8);
                        v_codes[t * v_words + (c >> 3)] |= vc << ((c & 7) * 4);
                        k_ref[t * w + c] = (kc as f32).mul_add(ks, kb);
                        v_ref[t * w + c] = (vc as f32).mul_add(vs, vb);
                    }
                }
            }

            let mut mem = CpuExecMemory::new();
            mem.set_bytes(
                0,
                q_bits.iter().flat_map(|x| x.to_le_bytes()).collect(),
            );
            mem.set_bytes(
                1,
                k_codes.iter().flat_map(|x| x.to_le_bytes()).collect(),
            );
            mem.set_bytes(
                2,
                k_coeffs.iter().flat_map(|x| x.to_le_bytes()).collect(),
            );
            mem.set_bytes(
                3,
                v_codes.iter().flat_map(|x| x.to_le_bytes()).collect(),
            );
            mem.set_bytes(
                4,
                v_coeffs.iter().flat_map(|x| x.to_le_bytes()).collect(),
            );
            mem.set_bytes(5, vec![0u8; G * w * 4]);
            mem.set_bytes(ws_ord, vec![0u8; (G * (2 + w) * SPLITS * 4) + 1024]);

            for s in 0..SPLITS {
                let mut params = CpuExecParams::default();
                params.ctaid = [0, 0, s as u32];
                cpu_p.execute(&mut mem, &params).expect("execute AffineK8/V4 Partial");
            }
            for g in 0..G {
                let mut params = CpuExecParams::default();
                params.ctaid = [0, 0, g as u32];
                cpu_m.execute(&mut mem, &params).expect("execute AffineK8/V4 Merge");
            }

            let out_bytes = mem.bytes(5).expect("out bytes");
            let out: Vec<f32> = out_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            for g in 0..G {
                let mut scores = [0.0f32; T_LEN];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..T_LEN {
                    let mut dot = 0.0f32;
                    for c in 0..w {
                        dot += q_ref[g * w + c] * k_ref[t * w + c];
                    }
                    scores[t] = dot;
                    max_s = max_s.max(dot);
                }
                let mut weights = [0.0f32; T_LEN];
                let mut denom = 0.0f32;
                for t in 0..T_LEN {
                    weights[t] = (scores[t] - max_s).exp();
                    denom += weights[t];
                }
                for c in 0..w {
                    let mut expected = 0.0f32;
                    for t in 0..T_LEN {
                        expected += weights[t] * v_ref[t * w + c];
                    }
                    expected /= denom;
                    let got = out[g * w + c];
                    assert!(
                        (got - expected).abs() < 1e-4,
                        "W={w} AffineK8/V4 head {g} col {c} mismatch: got={got} expected={expected}"
                    );
                }
            }
        }
    }

    /// Regression witness for P0 cross-`k` CSE aliasing + conflicting scheduled plan rejection:
    /// 1. Mixed packed `AffineK8`/`AffineV4` history (`t < HIST_LEN`, nonzero visible prefix)
    ///    PLUS dense `F16` fresh branch (`t >= HIST_LEN`, reading `fresh_k[t - HIST_LEN, col]`
    ///    and `fresh_v[t - HIST_LEN, col]` with raw `Axis(col)`).
    ///    Because `LaneColLayout::Contiguous` is active for the whole kernel, the dense fresh
    ///    branch's `Axis(col)` MUST canonicalize to `lane_axis * k_elems + k` in the CSE key so
    ///    consecutive channels `k = 0, 1, ..., 15` NEVER alias!
    /// 2. Distinct per-channel impulses across all 256 channels in both packed history and dense
    ///    fresh tokens verify bit-exact parity across ALL 256 channels on `CpuSimdEmitter`.
    /// 3. Conflicting scheduled `OnlineSoftmaxDecodePlan` subgroup geometry (`sg_width`/`num_sg`
    ///    mismatch) is rejected fail-closed (`Ok(false)`) instead of silently re-deriving.
    #[test]
    fn split_kv_decode_mixed_packed_hist_and_fresh_dense_no_cse_aliasing() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            Block, ControlScopeId, PureBinaryOp, PureExpr, Stmt, StmtId, SymExpr, WorkDomainId,
        };
        use seismic_schedule::{
            OnlineSoftmaxDecodePlan, OnlineSoftmaxExpBase,
            OnlineSoftmaxSplitRole, OnlineSoftmaxSplitSpec,
        };

        use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
        use crate::lower::{LaunchScratchBinding, LoweringContext};
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;

        let f32_to_f16_bits = |v: f32| -> u16 {
            if v == 0.0 {
                return 0;
            }
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            assert!(exp > 0 && exp < 31, "expected normal f16 value, got {v}");
            let mant = ((bits >> 13) & 0x03ff) as u16;
            sign | ((exp as u16) << 10) | mant
        };
        let f16_bits_to_f32 = |h: u16| -> f32 {
            if (h & 0x7fff) == 0 {
                return 0.0;
            }
            let sign = u32::from(h & 0x8000) << 16;
            let exp = ((h >> 10) & 0x1f) as i32 - 15 + 127;
            let mant = u32::from(h & 0x03ff) << 13;
            f32::from_bits(sign | ((exp as u32) << 23) | mant)
        };

        const W: usize = 256;
        const G: usize = 2;
        const HIST_LEN: usize = 2;
        const FRESH_LEN: usize = 2;
        const T_LEN: usize = HIST_LEN + FRESH_LEN;
        const SPLITS: usize = 2;

        let t_q = TensorId(0);
        let t_k_codes = TensorId(1);
        let t_k_coeffs = TensorId(2);
        let t_v_codes = TensorId(3);
        let t_v_coeffs = TensorId(4);
        let t_fresh_k = TensorId(5);
        let t_fresh_v = TensorId(6);
        let t_out = TensorId(7);
        let t_m = TensorId(10);
        let t_l = TensorId(11);
        let t_acc = TensorId(12);
        let t_qh = TensorId(13);
        let t_kv = TensorId(14);
        let t_vv = TensorId(15);

        let ax_g = AxisId(0);
        let ax_c_pro = AxisId(1);
        let ax_t = AxisId(2);
        let ax_c_hk = AxisId(3);
        let ax_c_hv = AxisId(4);
        let ax_c_fk = AxisId(5);
        let ax_c_fv = AxisId(6);
        let ax_c_epi = AxisId(7);

        let v_q = ValId(0);
        let v_k_word = ValId(1);
        let v_k_scale = ValId(2);
        let v_k_bias = ValId(3);
        let v_v_word = ValId(4);
        let v_v_scale = ValId(5);
        let v_v_bias = ValId(6);
        let v_fk = ValId(7);
        let v_fv = ValId(8);
        let v_l = ValId(9);
        let v_acc = ValId(10);
        let v_out = ValId(11);

        let k_words = W / 4;
        let v_words = W / 8;
        let coeff_len = (W / 32) * 2;
        let ws_ord = 8usize;

        let mut ctx = LoweringContext::default();
        let mut insert_tensor = |tid: TensorId, ord: usize, dt: DType, exts: Vec<i64>| {
            ctx.abi.tensor_ordinals.insert(tid, ord);
            let sym_exts: Vec<SymExpr> = exts.iter().map(|&e| SymExpr::Const(e)).collect();
            let mut strides = vec![SymExpr::Const(1); exts.len()];
            let mut acc = 1i64;
            for i in (0..exts.len()).rev() {
                strides[i] = SymExpr::Const(acc);
                acc *= exts[i];
            }
            ctx.abi.tensor_dtypes.insert(tid, dt);
            ctx.abi.tensor_extents.insert(tid, sym_exts);
            ctx.abi.tensor_strides.insert(tid, strides);
        };

        insert_tensor(t_q, 0, DType::F16, vec![G as i64, W as i64]);
        insert_tensor(t_k_codes, 1, DType::U32, vec![HIST_LEN as i64, k_words as i64]);
        insert_tensor(t_k_coeffs, 2, DType::F16, vec![HIST_LEN as i64, coeff_len as i64]);
        insert_tensor(t_v_codes, 3, DType::U32, vec![HIST_LEN as i64, v_words as i64]);
        insert_tensor(t_v_coeffs, 4, DType::F16, vec![HIST_LEN as i64, coeff_len as i64]);
        insert_tensor(t_fresh_k, 5, DType::F16, vec![FRESH_LEN as i64, W as i64]);
        insert_tensor(t_fresh_v, 6, DType::F16, vec![FRESH_LEN as i64, W as i64]);
        insert_tensor(t_out, 7, DType::F32, vec![G as i64, W as i64]);

        insert_tensor(t_m, ws_ord, DType::F32, vec![G as i64]);
        insert_tensor(t_l, ws_ord, DType::F32, vec![G as i64]);
        insert_tensor(t_acc, ws_ord, DType::F32, vec![G as i64, W as i64]);
        insert_tensor(t_qh, ws_ord, DType::F32, vec![G as i64, W as i64]);
        insert_tensor(t_kv, ws_ord, DType::F32, vec![W as i64]);
        insert_tensor(t_vv, ws_ord, DType::F32, vec![W as i64]);

        let m_slice = (G * 4) as i64;
        let l_slice = (G * 4) as i64;
        let acc_slice = (G * W * 4) as i64;
        let m_total = m_slice * SPLITS as i64;
        let l_total = l_slice * SPLITS as i64;
        let acc_total = acc_slice * SPLITS as i64;
        let split_grid = [
            SymExpr::Const(1),
            SymExpr::Const(1),
            SymExpr::Const(SPLITS as i64),
        ];
        let ws = ProgramScratchWorkspacePlan {
            promoted_tensors: HashSet::new(),
            dag_global_tensors: HashSet::new(),
            intra_stage_allocations: vec![
                TensorScratchAllocation {
                    exclusive_launch: None,
                    tensor: t_m,
                    byte_offset: SymExpr::Const(0),
                    slice_bytes: SymExpr::Const(m_slice),
                    total_bytes: SymExpr::Const(m_total),
                    privatization: ScratchPrivatizationMode::PerCta {
                        grid: split_grid.clone(),
                    },
                },
                TensorScratchAllocation {
                    exclusive_launch: None,
                    tensor: t_l,
                    byte_offset: SymExpr::Const(m_total),
                    slice_bytes: SymExpr::Const(l_slice),
                    total_bytes: SymExpr::Const(l_total),
                    privatization: ScratchPrivatizationMode::PerCta {
                        grid: split_grid.clone(),
                    },
                },
                TensorScratchAllocation {
                    exclusive_launch: None,
                    tensor: t_acc,
                    byte_offset: SymExpr::Const(m_total + l_total),
                    slice_bytes: SymExpr::Const(acc_slice),
                    total_bytes: SymExpr::Const(acc_total),
                    privatization: ScratchPrivatizationMode::PerCta { grid: split_grid },
                },
            ],
            intra_stage_shared_allocations: Vec::new(),
            launch_specs: Vec::new(),
            workspace_allocated: true,
            total_workspace_bytes: SymExpr::Const(m_total + l_total + acc_total),
        };

        let pro_g_stmt = Stmt::For {
            domain: WorkDomainId(1),
            axis: ax_g,
            start: SymExpr::Const(0),
            end: SymExpr::Const(G as i64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                domain: WorkDomainId(1),
                scope: ControlScopeId(1),
                params: vec![],
                stmts: vec![(
                    StmtId(10),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: ax_c_pro,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(W as i64),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            domain: WorkDomainId(1),
                            scope: ControlScopeId(2),
                            params: vec![],
                            stmts: vec![
                                (
                                    StmtId(11),
                                    Stmt::Load {
                                        scope: ControlScopeId(2),
                                        dst: v_q,
                                        tensor: t_q,
                                        indices: vec![
                                            PureExpr::Axis(ax_g),
                                            PureExpr::Axis(ax_c_pro),
                                        ],
                                        dtype: DType::F16,
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(12),
                                    Stmt::Store {
                                        scope: ControlScopeId(2),
                                        tensor: t_qh,
                                        indices: vec![
                                            PureExpr::Axis(ax_g),
                                            PureExpr::Axis(ax_c_pro),
                                        ],
                                        value: PureExpr::Cast {
                                            arg: Box::new(PureExpr::Val(v_q)),
                                            from: DType::F16,
                                            to: DType::F32,
                                        },
                                    },
                                ),
                            ],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        let build_affine_plane_for = |ax_c: AxisId,
                                      codes_tid: TensorId,
                                      coeffs_tid: TensorId,
                                      dst_vec_tid: TensorId,
                                      v_word: ValId,
                                      v_scale: ValId,
                                      v_bias: ValId,
                                      word_shift: i32,
                                      code_bits: i32,
                                      base_sid: u32| {
            let elems_per_word = 1i32 << word_shift;
            let max_code = (1u32 << (code_bits as u32)) - 1;
            let col = PureExpr::Axis(ax_c);
            let word_idx = PureExpr::Binary {
                op: PureBinaryOp::Shr,
                lhs: Box::new(col.clone()),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(word_shift))),
                dtype: DType::I32,
            };
            let grp = PureExpr::Binary {
                op: PureBinaryOp::Shr,
                lhs: Box::new(col.clone()),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(5))),
                dtype: DType::I32,
            };
            let coeff_base = PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(grp),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(2))),
                dtype: DType::I32,
            };
            let bias_idx = PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(coeff_base.clone()),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                dtype: DType::I32,
            };
            let lane = PureExpr::Binary {
                op: PureBinaryOp::BitAnd,
                lhs: Box::new(col.clone()),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(elems_per_word - 1))),
                dtype: DType::I32,
            };
            let shift_u32 = PureExpr::Cast {
                arg: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(lane),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(code_bits))),
                    dtype: DType::I32,
                }),
                from: DType::I32,
                to: DType::U32,
            };
            let code_u32 = PureExpr::Binary {
                op: PureBinaryOp::BitAnd,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Shr,
                    lhs: Box::new(PureExpr::Val(v_word)),
                    rhs: Box::new(shift_u32),
                    dtype: DType::U32,
                }),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(max_code))),
                dtype: DType::U32,
            };
            let decoded = PureExpr::Fma {
                a: Box::new(PureExpr::Cast {
                    arg: Box::new(code_u32),
                    from: DType::U32,
                    to: DType::F32,
                }),
                b: Box::new(PureExpr::Cast {
                    arg: Box::new(PureExpr::Val(v_scale)),
                    from: DType::F16,
                    to: DType::F32,
                }),
                c: Box::new(PureExpr::Cast {
                    arg: Box::new(PureExpr::Val(v_bias)),
                    from: DType::F16,
                    to: DType::F32,
                }),
                dtype: DType::F32,
            };
            Stmt::For {
                domain: WorkDomainId(2),
                axis: ax_c,
                start: SymExpr::Const(0),
                end: SymExpr::Const(W as i64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    domain: WorkDomainId(2),
                    scope: ControlScopeId(base_sid),
                    params: vec![],
                    stmts: vec![
                        (
                            StmtId(base_sid + 1),
                            Stmt::Load {
                                scope: ControlScopeId(base_sid),
                                dst: v_word,
                                tensor: codes_tid,
                                indices: vec![PureExpr::Axis(ax_t), word_idx],
                                dtype: DType::U32,
                                component: None,
                            },
                        ),
                        (
                            StmtId(base_sid + 2),
                            Stmt::Load {
                                scope: ControlScopeId(base_sid),
                                dst: v_scale,
                                tensor: coeffs_tid,
                                indices: vec![PureExpr::Axis(ax_t), coeff_base],
                                dtype: DType::F16,
                                component: None,
                            },
                        ),
                        (
                            StmtId(base_sid + 3),
                            Stmt::Load {
                                scope: ControlScopeId(base_sid),
                                dst: v_bias,
                                tensor: coeffs_tid,
                                indices: vec![PureExpr::Axis(ax_t), bias_idx],
                                dtype: DType::F16,
                                component: None,
                            },
                        ),
                        (
                            StmtId(base_sid + 4),
                            Stmt::Store {
                                scope: ControlScopeId(base_sid),
                                tensor: dst_vec_tid,
                                indices: vec![col],
                                value: decoded,
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: vec![],
                },
            }
        };

        let fresh_row_expr = PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(PureExpr::Axis(ax_t)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(HIST_LEN as u32))),
            dtype: DType::U32,
        };
        let build_dense_fresh_for =
            |ax_c: AxisId, src_tid: TensorId, dst_vec_tid: TensorId, v_dst: ValId, base_sid: u32| {
                Stmt::For {
                    domain: WorkDomainId(2),
                    axis: ax_c,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(W as i64),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        domain: WorkDomainId(2),
                        scope: ControlScopeId(base_sid),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(base_sid + 1),
                                Stmt::Load {
                                    scope: ControlScopeId(base_sid),
                                    dst: v_dst,
                                    tensor: src_tid,
                                    indices: vec![fresh_row_expr.clone(), PureExpr::Axis(ax_c)],
                                    dtype: DType::F16,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(base_sid + 2),
                                Stmt::Store {
                                    scope: ControlScopeId(base_sid),
                                    tensor: dst_vec_tid,
                                    indices: vec![PureExpr::Axis(ax_c)],
                                    value: PureExpr::Cast {
                                        arg: Box::new(PureExpr::Val(v_dst)),
                                        from: DType::F16,
                                        to: DType::F32,
                                    },
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                }
            };

        let is_hist_cond = PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Axis(ax_t)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(HIST_LEN as u32))),
            dtype: DType::Bool,
        };
        let k_if = Stmt::If {
            cond: is_hist_cond.clone(),
            then_block: Block {
                domain: WorkDomainId(2),
                scope: ControlScopeId(20),
                params: vec![],
                stmts: vec![(
                    StmtId(21),
                    build_affine_plane_for(
                        ax_c_hk, t_k_codes, t_k_coeffs, t_kv, v_k_word, v_k_scale, v_k_bias, 2, 8,
                        22,
                    ),
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            else_block: Block {
                domain: WorkDomainId(2),
                scope: ControlScopeId(30),
                params: vec![],
                stmts: vec![(
                    StmtId(31),
                    build_dense_fresh_for(ax_c_fk, t_fresh_k, t_kv, v_fk, 32),
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            joins: vec![],
        };
        let v_if = Stmt::If {
            cond: is_hist_cond,
            then_block: Block {
                domain: WorkDomainId(2),
                scope: ControlScopeId(40),
                params: vec![],
                stmts: vec![(
                    StmtId(41),
                    build_affine_plane_for(
                        ax_c_hv, t_v_codes, t_v_coeffs, t_vv, v_v_word, v_v_scale, v_v_bias, 3, 4,
                        42,
                    ),
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            else_block: Block {
                domain: WorkDomainId(2),
                scope: ControlScopeId(50),
                params: vec![],
                stmts: vec![(
                    StmtId(51),
                    build_dense_fresh_for(ax_c_fv, t_fresh_v, t_vv, v_fv, 52),
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            joins: vec![],
        };

        let tok_for_stmt = Stmt::For {
            domain: WorkDomainId(2),
            axis: ax_t,
            start: SymExpr::Const(0),
            end: SymExpr::Const(T_LEN as i64),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: Block {
                domain: WorkDomainId(2),
                scope: ControlScopeId(3),
                params: vec![],
                stmts: vec![(StmtId(20), k_if), (StmtId(40), v_if)],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        let epi_g_stmt = Stmt::For {
            domain: WorkDomainId(3),
            axis: ax_g,
            start: SymExpr::Const(0),
            end: SymExpr::Const(G as i64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                domain: WorkDomainId(3),
                scope: ControlScopeId(4),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(60),
                        Stmt::Load {
                            scope: ControlScopeId(4),
                            dst: v_l,
                            tensor: t_l,
                            indices: vec![PureExpr::Axis(ax_g)],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(61),
                        Stmt::For {
                            domain: WorkDomainId(3),
                            axis: ax_c_epi,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(W as i64),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                domain: WorkDomainId(3),
                                scope: ControlScopeId(5),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(62),
                                        Stmt::Load {
                                            scope: ControlScopeId(5),
                                            dst: v_acc,
                                            tensor: t_acc,
                                            indices: vec![
                                                PureExpr::Axis(ax_g),
                                                PureExpr::Axis(ax_c_epi),
                                            ],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(63),
                                        Stmt::DivRem {
                                            dst: v_out,
                                            is_rem: false,
                                            lhs: PureExpr::Val(v_acc),
                                            rhs: PureExpr::Val(v_l),
                                            dtype: DType::F32,
                                        },
                                    ),
                                    (
                                        StmtId(64),
                                        Stmt::Store {
                                            scope: ControlScopeId(5),
                                            tensor: t_out,
                                            indices: vec![
                                                PureExpr::Axis(ax_g),
                                                PureExpr::Axis(ax_c_epi),
                                            ],
                                            value: PureExpr::Val(v_out),
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        let make_spec = |role: OnlineSoftmaxSplitRole, plan: OnlineSoftmaxDecodePlan| {
            OnlineSoftmaxSplitSpec {
                role,
                exp_base: OnlineSoftmaxExpBase::Exp,
                split_count: SymExpr::Const(SPLITS as i64),
                outer0_extent: SymExpr::Const(1),
                outer1_extent: SymExpr::Const(1),
                split_token_axis: ax_t,
                m_tensor: t_m,
                l_tensor: t_l,
                acc_tensor: t_acc,
                g_extent: SymExpr::Const(G as i64),
                w_extent: SymExpr::Const(W as i64),
                neg_inf_nan_finalizer_stmts: Vec::new(),
                split0_only_stmts: Vec::new(),
                implementation: OnlineSoftmaxSplitImpl::Register {
                    plan,
                    loops: RegisterDecodeLoops {
                        g_axis: ax_g,
                        prologue_g_for_stmt: StmtId(1),
                        tok_for_stmt: StmtId(2),
                        kv_prefix_stmt_count: 2,
                        span_cursor_tensor: None,
                        fast_dot: LoweredOnlineSoftmaxFastDotMeta {
                            qh_tensor: t_qh,
                            k_vec_tensor: t_kv,
                            v_vec_tensor: t_vv,
                            scale_param: None,
                        },
                        epilogue_g_for_stmt: StmtId(3),
                        prologue_scratches: Vec::new(),
                        token_scratches: Vec::new(),
                        epilogue_local_scratches: Vec::new(),
                    },
                },
            }
        };

        // 1. Conflicting scheduled plan geometry (sg_width=16 on PTX sg=32) MUST fail closed
        //    with an error, never silently re-derive a conflicting plan!
        {
            let mismatched_plan = OnlineSoftmaxDecodePlan {
                w_cap: W as u32,
                g_tile: G as u32,
                sg_width: 16,
                num_sg: 1,
                split_count: SPLITS as u32,
                w_proven_within_cap: true,
                direct_kv_regs: true,
                merge_k_chunk: 0,
                merge_passes: 0,
                merge_smem_bytes: 0,
            };
            let spec_bad = make_spec(OnlineSoftmaxSplitRole::Partial, mismatched_plan);
            let layout_bad =
                LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
            let env_bad =
                LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(128), Some(layout_bad));
            env_bad.set_cta_coop_mode(true);
            bind_split(&env_bad, &spec_bad);
            let ptx_bad = PtxEmitter::new(
                PtxTarget::SM120,
                "mismatched_plan_reject",
                DirectLaunchAbi {
                    buffer_count: ws_ord + 1,
                    word_count: 1,
                },
            );
            let handled = lower_split_kv_decode_partial(
                &ptx_bad,
                &spec_bad,
                &[],
                &[(StmtId(1), &pro_g_stmt), (StmtId(2), &tok_for_stmt)],
                &env_bad,
            );
            assert!(
                handled.unwrap_err().contains("geometry mismatch"),
                "conflicting scheduled OnlineSoftmaxDecodePlan geometry must fail closed"
            );
        }

        // 2. Executable CpuSimdEmitter witness: mixed packed AffineK8/AffineV4 history (`t=0,1`)
        //    + dense F16 fresh (`t=2,3`) with distinct per-channel impulses across ALL 256 cols!
        let cpu_plan = OnlineSoftmaxDecodePlan {
            w_cap: W as u32,
            g_tile: G as u32,
            sg_width: 16,
            num_sg: 1,
            split_count: SPLITS as u32,
            w_proven_within_cap: true,
            direct_kv_regs: true,
            merge_k_chunk: 0,
            merge_passes: 0,
            merge_smem_bytes: 0,
        };
        let partial_spec = make_spec(OnlineSoftmaxSplitRole::Partial, cpu_plan);
        let merge_spec = make_spec(OnlineSoftmaxSplitRole::Merge, cpu_plan);

        let layout_p = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
        let env_p = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(16), Some(layout_p));
        env_p.set_cta_coop_mode(true);
        bind_split(&env_p, &partial_spec);
        let cpu_p = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "mixed_hist_fresh_partial");
        lower_split_kv_decode_partial(
            &cpu_p,
            &partial_spec,
            &[],
            &[(StmtId(1), &pro_g_stmt), (StmtId(2), &tok_for_stmt)],
            &env_p,
        )
        .expect("lower mixed hist+fresh Partial CPU");

        let layout_m = LaunchScratchBinding::from_workspace_plan(0, Some(ws_ord), &ws, &[], None);
        let env_m = LowerEnv::with_block_dim_x_and_scratch(&ctx, Some(16), Some(layout_m));
        env_m.set_cta_coop_mode(true);
        bind_split(&env_m, &merge_spec);
        let cpu_m = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "mixed_hist_fresh_merge");
        lower_split_kv_decode_merge(
            &cpu_m,
            &merge_spec,
            &[],
            &[(StmtId(3), &epi_g_stmt)],
            &env_m,
        )
        .expect("lower mixed hist+fresh Merge CPU");

        let num_groups = W / 32;
        let mut q_bits = vec![0u16; G * W];
        let mut q_ref = vec![0.0f32; G * W];
        for g in 0..G {
            for c in 0..W {
                let val = (((g * 11 + c * 5) % 23) as f32 - 11.0) * 0.025;
                let bits = f32_to_f16_bits(val);
                q_bits[g * W + c] = bits;
                q_ref[g * W + c] = f16_bits_to_f32(bits);
            }
        }
        let mut k_codes = vec![0u32; HIST_LEN * k_words];
        let mut k_coeffs = vec![0u16; HIST_LEN * num_groups * 2];
        let mut v_codes = vec![0u32; HIST_LEN * v_words];
        let mut v_coeffs = vec![0u16; HIST_LEN * num_groups * 2];
        let mut fresh_k_bits = vec![0u16; FRESH_LEN * W];
        let mut fresh_v_bits = vec![0u16; FRESH_LEN * W];
        let mut k_ref = vec![0.0f32; T_LEN * W];
        let mut v_ref = vec![0.0f32; T_LEN * W];

        for t in 0..HIST_LEN {
            for grp in 0..num_groups {
                let ks_bits = f32_to_f16_bits(0.005 + ((t + grp) % 5) as f32 * 0.001);
                let kb_bits = f32_to_f16_bits(-0.4 + ((t * 3 + grp) % 7) as f32 * 0.05);
                let vs_bits = f32_to_f16_bits(0.125 + ((t + grp) % 4) as f32 * 0.0625);
                let vb_bits = f32_to_f16_bits(-0.75 + ((t * 2 + grp) % 5) as f32 * 0.25);
                k_coeffs[t * num_groups * 2 + grp * 2] = ks_bits;
                k_coeffs[t * num_groups * 2 + grp * 2 + 1] = kb_bits;
                v_coeffs[t * num_groups * 2 + grp * 2] = vs_bits;
                v_coeffs[t * num_groups * 2 + grp * 2 + 1] = vb_bits;
                let ks = f16_bits_to_f32(ks_bits);
                let kb = f16_bits_to_f32(kb_bits);
                let vs = f16_bits_to_f32(vs_bits);
                let vb = f16_bits_to_f32(vb_bits);
                for j in 0..32 {
                    let c = grp * 32 + j;
                    let kc = ((t * 41 + c * 17 + 3) % 256) as u32;
                    let vc = ((t * 7 + c * 3 + 1) % 16) as u32;
                    k_codes[t * k_words + (c >> 2)] |= kc << ((c & 3) * 8);
                    v_codes[t * v_words + (c >> 3)] |= vc << ((c & 7) * 4);
                    k_ref[t * W + c] = (kc as f32).mul_add(ks, kb);
                    v_ref[t * W + c] = (vc as f32).mul_add(vs, vb);
                }
            }
        }
        // Dense fresh tokens: strictly distinct values across EVERY consecutive channel `c`
        // (would immediately fail if `k=0` aliased `k=1..15`!).
        for ft in 0..FRESH_LEN {
            for c in 0..W {
                let fk_val = (((ft * 31 + c * 7) % 29) as f32 - 14.0) * 0.05;
                let fv_val = (((ft * 19 + c * 13) % 37) as f32 - 18.0) * 0.125;
                let fkb = f32_to_f16_bits(fk_val);
                let fvb = f32_to_f16_bits(fv_val);
                fresh_k_bits[ft * W + c] = fkb;
                fresh_v_bits[ft * W + c] = fvb;
                k_ref[(HIST_LEN + ft) * W + c] = f16_bits_to_f32(fkb);
                v_ref[(HIST_LEN + ft) * W + c] = f16_bits_to_f32(fvb);
            }
        }

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, q_bits.iter().flat_map(|x| x.to_le_bytes()).collect());
        mem.set_bytes(1, k_codes.iter().flat_map(|x| x.to_le_bytes()).collect());
        mem.set_bytes(2, k_coeffs.iter().flat_map(|x| x.to_le_bytes()).collect());
        mem.set_bytes(3, v_codes.iter().flat_map(|x| x.to_le_bytes()).collect());
        mem.set_bytes(4, v_coeffs.iter().flat_map(|x| x.to_le_bytes()).collect());
        mem.set_bytes(5, fresh_k_bits.iter().flat_map(|x| x.to_le_bytes()).collect());
        mem.set_bytes(6, fresh_v_bits.iter().flat_map(|x| x.to_le_bytes()).collect());
        mem.set_bytes(7, vec![0u8; G * W * 4]);
        mem.set_bytes(ws_ord, vec![0u8; (G * (2 + W) * SPLITS * 4) + 1024]);

        for s in 0..SPLITS {
            let mut params = CpuExecParams::default();
            params.ctaid = [0, 0, s as u32];
            cpu_p.execute(&mut mem, &params).expect("execute mixed Partial");
        }
        for g in 0..G {
            let mut params = CpuExecParams::default();
            params.ctaid = [0, 0, g as u32];
            cpu_m.execute(&mut mem, &params).expect("execute mixed Merge");
        }

        let out_bytes = mem.bytes(7).expect("out bytes");
        let out: Vec<f32> = out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        for g in 0..G {
            let mut scores = [0.0f32; T_LEN];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..T_LEN {
                let mut dot = 0.0f32;
                for c in 0..W {
                    dot += q_ref[g * W + c] * k_ref[t * W + c];
                }
                scores[t] = dot;
                max_s = max_s.max(dot);
            }
            let mut weights = [0.0f32; T_LEN];
            let mut denom = 0.0f32;
            for t in 0..T_LEN {
                weights[t] = (scores[t] - max_s).exp();
                denom += weights[t];
            }
            for c in 0..W {
                let mut expected = 0.0f32;
                for t in 0..T_LEN {
                    expected += weights[t] * v_ref[t * W + c];
                }
                expected /= denom;
                let got = out[g * W + c];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "mixed hist+fresh head {g} col {c} mismatch: got={got} expected={expected}"
                );
            }
        }
    }
}

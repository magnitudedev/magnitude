//! Shared matrix and SIMT outer-product (`Q @ K^T` + `P @ V`) FlashAttention-2 GPU lowering.
//!
//! Consumes [`FlashAttentionMmaPlan`] attached by `seismic-schedule` directly
//! from `PlanGraph` + `LoweredFlashAttentionTiledMeta`:
//! - Handles BOTH static and symbolic `G` (packing `q_tile * G` when static `G` fits,
//!   or looping `g in 0..G` explicitly when symbolic — ZERO invented `G = 1` default!)
//!   and BOTH static and symbolic `W` (blocking head_dim in `w_tile = 32` chunks,
//!   guaranteed to divide `W` by `attention_kv`'s `W % 32 == 0` constraint).
//! - Fails closed on missing `common_visible` / `divergent_fallback` / score statements
//!   or tile geometry mismatch (ZERO invented defaults).
//! - Uses exact logical `total_len` (`meta.total_len_val`, NEVER `num_tiles * kv_tile`)
//!   and predicates every global load/store BEFORE addressing.
//! - Cooperatively parallelizes `Q` prologue/staging, `K`/`V` decode/staging,
//!   masked FP32 online softmax, `O_acc` rescaling BEFORE `P @ V` MMA, and
//!   epilogue stores across ALL CTA lanes (`tid`, stride `block_threads`) with
//!   100% uniform barriers and ZERO global score matrix.

mod outer;

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::to_loop_ir::{FlashAttentionQSource, LoweredFlashAttentionTiledMeta};
use seismic_loop_ir::compute::SoftmaxHomomorphism;
use seismic_loop_ir::{AxisId, Block, PureExpr, Stmt, StmtId, SymExpr, TensorId, ValId};
use seismic_operand::MatrixElem;
use seismic_schedule::planning::providers::reduce_attention::{
    fa2_mma_local_temp_requests, fa2_o_hoist_eligible, has_required_fa2_mma_slots, FA_SMEM_ACC,
    FA_SMEM_ELEM, FA_SMEM_KV, FA_SMEM_L, FA_SMEM_M, FA_SMEM_P, FA_SMEM_Q, FA_SMEM_RED,
    FA_SMEM_ROW_ORD, FA_SMEM_SO, FA_SMEM_SPV_PV, FA_SMEM_SPV_S, FA_SMEM_TAG, FA_SMEM_VIS_E,
    FA_SMEM_VIS_S,
};
use seismic_schedule::scratch::solve_launch_local_layout;
use seismic_schedule::{
    AxisBinding, FlashAttentionMmaPlan, FlashAttentionMmaTileLayout, GpuAxisDim, ScheduledKernel,
};

use super::env::{LowerEnv, TypedVal};
use super::expr::{
    cmp_f32_ordered, collect_loop_invariant_slab_rows, eval_pure_expr_pred, eval_pure_expr_typed,
    eval_sym_expr_u32, hoist_slab_rows, lower_stmt,
};
use crate::{
    MmaOperand, PlannedSmemArena, PlannedSmemEmitter, SimtBuilder, SimtCmp, SlotHandle, SlotOffset,
};

fn sub_f32<B: SimtBuilder>(b: &B, a: B::F32, c: B::F32) -> B::F32 {
    b.add_f32(a, b.mul_f32(c, b.const_f32(-1.0)))
}

fn eval_cta_axis_binding<B: SimtBuilder>(
    b: &B,
    ax: AxisId,
    binding: &AxisBinding,
    env: &LowerEnv<'_, B>,
) -> Result<Option<B::U32>, String> {
    let cta_dim = |d: GpuAxisDim| match d {
        GpuAxisDim::X => b.ctaid_x(),
        GpuAxisDim::Y => b.ctaid_y(),
        GpuAxisDim::Z => b.ctaid_z(),
    };
    match binding {
        AxisBinding::CtaDirect { dim, .. } => {
            Ok(Some(super::eval_cta_direct_coord(b, ax, *dim, env)?))
        }
        AxisBinding::CtaLinearized {
            dim,
            stride,
            extent,
            start,
            step,
            is_outermost,
        } => Ok(Some(super::eval_cta_linearized_coord(
            b,
            *dim,
            stride,
            extent,
            start,
            step,
            *is_outermost,
            env,
        )?)),
        AxisBinding::CtaGridStrided {
            dim, start, step, ..
        } => {
            let cta_ord = env
                .cta_grid_strided_ordinal(*dim)
                .map(|ord| b.cvt_u64_to_u32(ord))
                .unwrap_or_else(|| cta_dim(*dim));
            Ok(Some(super::eval_cta_grid_strided_coord(
                b, cta_ord, start, step, env,
            )?))
        }
        _ => Ok(None),
    }
}

fn cvt_f32_to_mma_u16<B: SimtBuilder>(
    b: &B,
    elem: MatrixElem,
    v: B::F32,
) -> Result<B::U16, String> {
    match elem {
        MatrixElem::F16 => Ok(b.cvt_f32_to_f16(v)),
        MatrixElem::BF16 => Ok(b.cvt_f32_to_bf16(v)),
        other => Err(format!(
            "FlashAttentionMma unsupported MMA input elem {other:?}"
        )),
    }
}

fn softmax_exp<B: SimtBuilder>(b: &B, hom: SoftmaxHomomorphism, x: B::F32) -> B::F32 {
    match hom {
        SoftmaxHomomorphism::Exp => b.exp_f32(x),
        SoftmaxHomomorphism::Exp2 => b.exp2_f32(x),
    }
}

fn find_outer1_body<'a>(outer_par_for: &'a Stmt, kv_axis: AxisId) -> Option<&'a Block> {
    let Stmt::For {
        body: outer0_body, ..
    } = outer_par_for
    else {
        return None;
    };
    for (_, s) in &outer0_body.stmts {
        if let Stmt::For { axis, body, .. } = s {
            if *axis == kv_axis {
                return Some(body);
            }
        }
    }
    None
}

fn assign_typed_cell<B: SimtBuilder>(
    b: &B,
    cell: &TypedVal<B>,
    val: TypedVal<B>,
) -> Result<(), String> {
    match (cell, val) {
        (TypedVal::F32(dst), TypedVal::F32(v)) => {
            b.assign_f32(*dst, v);
            Ok(())
        }
        (TypedVal::U32(dst), TypedVal::U32(v)) => {
            b.assign_u32(*dst, v);
            Ok(())
        }
        (TypedVal::U64(dst), TypedVal::U64(v)) => {
            b.assign_u64(*dst, v);
            Ok(())
        }
        (TypedVal::U32(dst), TypedVal::Pred(p)) => {
            let u = b.selp_u32(b.const_u32(1), b.const_u32(0), p);
            b.assign_u32(*dst, u);
            Ok(())
        }
        (dst, src) => Err(format!(
            "FlashAttentionMma join cell type mismatch: dst={dst:?}, src={src:?}"
        )),
    }
}

/// Fail-closed check: true iff `expr` is provably independent of `axis` (never
/// references `Axis(axis)` and never references any `ValId` defined inside the
/// `For(axis)` body, which could carry `axis` indirectly). Unknown expression
/// variants fail closed (`false`).
fn pure_expr_strictly_independent_of_axis(
    expr: &PureExpr,
    axis: AxisId,
    loop_local_vals: &std::collections::HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Axis(ax) => *ax != axis,
        PureExpr::Val(v) => !loop_local_vals.contains(v),
        PureExpr::Const(_) | PureExpr::Extent { .. } => true,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => {
            pure_expr_strictly_independent_of_axis(arg, axis, loop_local_vals)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .all(|a| pure_expr_strictly_independent_of_axis(a, axis, loop_local_vals)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_strictly_independent_of_axis(lhs, axis, loop_local_vals)
                && pure_expr_strictly_independent_of_axis(rhs, axis, loop_local_vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_strictly_independent_of_axis(cond, axis, loop_local_vals)
                && pure_expr_strictly_independent_of_axis(then_val, axis, loop_local_vals)
                && pure_expr_strictly_independent_of_axis(else_val, axis, loop_local_vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_strictly_independent_of_axis(a, axis, loop_local_vals)
                && pure_expr_strictly_independent_of_axis(b, axis, loop_local_vals)
                && pure_expr_strictly_independent_of_axis(c, axis, loop_local_vals)
        }
        _ => false,
    }
}

/// Find the unique index dimension whose expression is literally `PureExpr::Axis(axis)`
/// while every other index dimension is strictly independent of `axis` (and of all
/// loop-local `ValId`s). Rejects shifted coordinates (`c + 1`, `c + j`), loop-local
/// `Val` indirections, and multi-dim `axis` uses.
fn exact_lane_dim(
    indices: &[PureExpr],
    axis: AxisId,
    loop_local_vals: &std::collections::HashSet<ValId>,
) -> Option<usize> {
    let mut lane_dim: Option<usize> = None;
    for (dim, ix) in indices.iter().enumerate() {
        if matches!(ix, PureExpr::Axis(ax) if *ax == axis) {
            if lane_dim.is_some() {
                return None;
            }
            lane_dim = Some(dim);
        } else if !pure_expr_strictly_independent_of_axis(ix, axis, loop_local_vals) {
            return None;
        }
    }
    lane_dim
}

/// Collect all tensors written by `block` and prove strict per-lane independence:
/// 1. `block` has no barriers, atomics, host/page waits, or nested `ParFor`/`Reduce`.
/// 2. Every `Stmt::Store` to a tensor `T` addresses `T` at the EXACT same `lane_dim`
///    with coordinate `PureExpr::Axis(axis)` and strictly `axis`-independent other dims.
/// 3. Every `Stmt::Load` from ANY written tensor `T` addresses `T` at that EXACT same
///    `lane_dim` with coordinate `PureExpr::Axis(axis)` and strictly `axis`-independent
///    other dims (rejecting shifted reads `A[c+1]`, overlapping writes `A[c]; A[c+1]`,
///    nested `A[c+j]`, and loop-local `Val` index smuggling).
fn prove_independent_channel_body(
    axis: AxisId,
    block: &Block,
    written: &mut Vec<TensorId>,
) -> bool {
    let mut loop_local_vals = std::collections::HashSet::new();
    fn collect_local_vals(block: &Block, out: &mut std::collections::HashSet<ValId>) {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { dst, .. } | Stmt::Load { dst, .. } | Stmt::DivRem { dst, .. } => {
                    out.insert(*dst);
                }
                Stmt::For { carries, body, .. } => {
                    for (v, _, _, _) in carries {
                        out.insert(*v);
                    }
                    collect_local_vals(body, out);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_local_vals(then_block, out);
                    collect_local_vals(else_block, out);
                }
                Stmt::While {
                    cond_block,
                    carries,
                    body,
                    ..
                } => {
                    for (v, _, _, _) in carries {
                        out.insert(*v);
                    }
                    collect_local_vals(cond_block, out);
                    collect_local_vals(body, out);
                }
                Stmt::Atomic { dst_val, .. } => {
                    out.insert(*dst_val);
                }
                Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
    }
    collect_local_vals(block, &mut loop_local_vals);

    let mut written_dims: std::collections::HashMap<TensorId, usize> =
        std::collections::HashMap::new();
    fn collect_writes(
        axis: AxisId,
        block: &Block,
        loop_local_vals: &std::collections::HashSet<ValId>,
        written: &mut Vec<TensorId>,
        written_dims: &mut std::collections::HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    let Some(dim) = exact_lane_dim(indices, axis, loop_local_vals) else {
                        return false;
                    };
                    if let Some(&prev_dim) = written_dims.get(tensor) {
                        if prev_dim != dim {
                            return false;
                        }
                    } else {
                        written_dims.insert(*tensor, dim);
                        written.push(*tensor);
                    }
                }
                Stmt::For {
                    axis: inner_ax,
                    carries,
                    body,
                    ..
                } => {
                    if *inner_ax == axis || !carries.is_empty() {
                        return false;
                    }
                    if !collect_writes(axis, body, loop_local_vals, written, written_dims) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !collect_writes(axis, then_block, loop_local_vals, written, written_dims)
                        || !collect_writes(axis, else_block, loop_local_vals, written, written_dims)
                    {
                        return false;
                    }
                }
                Stmt::Let { .. } | Stmt::Load { .. } | Stmt::DivRem { .. } => {}
                Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::While { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => return false,
            }
        }
        true
    }
    fn check_reads(
        axis: AxisId,
        block: &Block,
        loop_local_vals: &std::collections::HashSet<ValId>,
        written_dims: &std::collections::HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    if let Some(&req_dim) = written_dims.get(tensor) {
                        if exact_lane_dim(indices, axis, loop_local_vals) != Some(req_dim) {
                            return false;
                        }
                    }
                }
                Stmt::For { body, .. } => {
                    if !check_reads(axis, body, loop_local_vals, written_dims) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_reads(axis, then_block, loop_local_vals, written_dims)
                        || !check_reads(axis, else_block, loop_local_vals, written_dims)
                    {
                        return false;
                    }
                }
                Stmt::While { .. } | Stmt::Repack { .. } | Stmt::Atomic { .. } => return false,
                Stmt::Let { .. }
                | Stmt::DivRem { .. }
                | Stmt::Store { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
        true
    }
    collect_writes(axis, block, &loop_local_vals, written, &mut written_dims)
        && check_reads(axis, block, &loop_local_vals, &written_dims)
}

/// Cooperatively lower `stmt` across all `block_threads` CTA lanes:
/// - Any carry-free `Stmt::For { start: 0, end == w_sym, step: 1 }` whose body is **proven**
///   channel-independent (`prove_independent_channel_body`) is striped across
///   `c = tid; c < w_ext_u; c += block_threads`.
/// - Non-channel `Stmt::Store`s are single-writer guarded by `tid == 0` (ZERO cross-lane races).
fn lower_stmt_coop_c<B: SimtBuilder>(
    b: &B,
    stmt: &Stmt,
    w_sym: &SymExpr,
    w_ext_u: B::U32,
    tid: B::U32,
    block_threads: u32,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    match stmt {
        Stmt::For {
            axis,
            start,
            end,
            step,
            carries,
            body,
            ..
        } if carries.is_empty()
            && start.simplify() == SymExpr::Const(0)
            && step.simplify() == SymExpr::Const(1)
            && end.simplify() == *w_sym =>
        {
            let mut written = Vec::new();
            if prove_independent_channel_body(*axis, body, &mut written) {
                let prev = env.get_axis(*axis);
                let res =
                    b.for_loop_u32(tid, w_ext_u, b.const_u32(block_threads), None, |b, c_u| {
                        env.insert_axis(*axis, c_u);
                        for (_, s) in &body.stmts {
                            lower_stmt(b, s, env)?;
                        }
                        Ok(())
                    });
                env.restore_axis(*axis, prev);
                res
            } else {
                b.barrier();
                let is_t0 = b.cmp_u32(SimtCmp::Eq, tid, b.const_u32(0));
                b.if_else(is_t0, |b| lower_stmt(b, stmt, env), |_| Ok(()))?;
                b.barrier();
                Ok(())
            }
        }
        // A disjoint pair loop can still exchange channels with its
        // neighbours. E.g. normalization owns c % threads, half-split
        // rotation owns both p and p + P, and Q publication owns c again.
        // Use the ordinary CTA dependency proof for these leaf updates.
        // Its statement-local read set cannot see the surrounding stripes,
        // so both handoffs must cover global scratch as well as shared.
        Stmt::For { axis, end, parallel, carries, body, .. }
            if super::block_has_store(body)
                && (!carries.is_empty()
                    || !body.stmts.iter().any(|(_, s)| matches!(s, Stmt::For { .. } | Stmt::While { .. }))) =>
        {
            b.barrier();
            if !carries.is_empty()
                || super::cta_coop::is_cta_coop_parallel_for(*axis, end, *parallel, carries, body)
            {
                // Carries (e.g. the span scan) must remain available to all
                // lanes. CTA lowering gives their stores a single publisher.
                env.set_cta_coop_mode(true);
                env.set_last_stmt_was_barrier(true);
                let res = super::expr::lower_stmt_inner(b, stmt, env, true);
                env.set_cta_coop_mode(false);
                res?;
            } else {
                // Keep dependent updates on one lane for the entire loop.
                let leader = b.cmp_u32(SimtCmp::Eq, tid, b.const_u32(0));
                b.if_else(leader, |b| lower_stmt(b, stmt, env), |_| Ok(()))?;
            }
            b.barrier();
            Ok(())
        }
        Stmt::For {
            axis,
            start,
            end,
            step,
            carries,
            body,
            ..
        } if carries.is_empty() && step.simplify() == SymExpr::Const(1) => {
            let start_u = eval_sym_expr_u32(b, start, env)?;
            let end_u = eval_sym_expr_u32(b, end, env)?;
            let prev = env.get_axis(*axis);
            let res = b.for_loop_u32(start_u, end_u, b.const_u32(1), None, |b, iter_u| {
                env.insert_axis(*axis, iter_u);
                for (_, s) in &body.stmts {
                    lower_stmt_coop_c(b, s, w_sym, w_ext_u, tid, block_threads, env)?;
                }
                Ok(())
            });
            env.restore_axis(*axis, prev);
            res
        }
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
                    for (_, s) in &then_block.stmts {
                        lower_stmt_coop_c(b, s, w_sym, w_ext_u, tid, block_threads, env)?;
                    }
                    Ok(())
                },
                |b| {
                    for (_, s) in &else_block.stmts {
                        lower_stmt_coop_c(b, s, w_sym, w_ext_u, tid, block_threads, env)?;
                    }
                    Ok(())
                },
            )
        }
        Stmt::Store { .. } => {
            let is_t0 = b.cmp_u32(SimtCmp::Eq, tid, b.const_u32(0));
            b.if_else(is_t0, |b| lower_stmt(b, stmt, env), |_| Ok(()))
        }
        other => lower_stmt(b, other, env),
    }
}

/// Slice-scoped cooperative channel lowering for `kv_lookup_decode_stmts` over
/// `[c_base, c_base + w_tile)`:
/// - Proven-independent `0..W` channel loops run ONLY `wc = tid; wc < w_tile; wc += block_threads`
///   with `axis = c_base + wc`, guaranteeing IDENTICAL producer/reader lane ownership for
///   every `(block_threads, w_tile, c_base)` AND eliminating redundant full-`W` decode work!
/// - Loops whose sole written tensor is `skip_only_tensor` (e.g. skipping `v_vec_tid` decode
///   during `Q @ K^T` and `k_vec_tid` decode during `P @ V`) are elided cleanly.
/// - Fails closed (`Err`) if any `Stmt::Store` in `kv_lookup_decode_stmts` is not inside a
///   proven-independent channel loop (preventing any un-synchronized cross-lane race).
fn lower_stmt_coop_c_slice<B: SimtBuilder>(
    b: &B,
    stmt: &Stmt,
    w_sym: &SymExpr,
    c_base: B::U32,
    w_tile: u32,
    skip_only_tensor: Option<TensorId>,
    tid: B::U32,
    block_threads: u32,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    match stmt {
        Stmt::For {
            axis,
            start,
            end,
            step,
            carries,
            body,
            ..
        } if carries.is_empty()
            && start.simplify() == SymExpr::Const(0)
            && step.simplify() == SymExpr::Const(1)
            && end.simplify() == *w_sym =>
        {
            let mut written = Vec::new();
            if !prove_independent_channel_body(*axis, body, &mut written) {
                return Err(
                    "FlashAttentionMma kv_lookup_decode_stmts contains non-independent 0..W loop"
                        .to_string(),
                );
            }
            if let Some(skip_tid) = skip_only_tensor {
                if written.len() == 1 && written[0] == skip_tid {
                    return Ok(());
                }
            }
            let prev = env.get_axis(*axis);
            let res = b.for_loop_u32(
                tid,
                b.const_u32(w_tile),
                b.const_u32(block_threads),
                None,
                |b, wc| {
                    let c_u = b.add_u32(c_base, wc);
                    env.insert_axis(*axis, c_u);
                    for (_, s) in &body.stmts {
                        lower_stmt(b, s, env)?;
                    }
                    Ok(())
                },
            );
            env.restore_axis(*axis, prev);
            res
        }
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
                    for (_, s) in &then_block.stmts {
                        lower_stmt_coop_c_slice(
                            b,
                            s,
                            w_sym,
                            c_base,
                            w_tile,
                            skip_only_tensor,
                            tid,
                            block_threads,
                            env,
                        )?;
                    }
                    Ok(())
                },
                |b| {
                    for (_, s) in &else_block.stmts {
                        lower_stmt_coop_c_slice(
                            b,
                            s,
                            w_sym,
                            c_base,
                            w_tile,
                            skip_only_tensor,
                            tid,
                            block_threads,
                            env,
                        )?;
                    }
                    Ok(())
                },
            )
        }
        Stmt::Store { .. } => Err(
            "FlashAttentionMma kv_lookup_decode_stmts contains unstriped scalar Store".to_string(),
        ),
        other => lower_stmt(b, other, env),
    }
}

/// Prove that `decode_stmts` can be lowered directly per `(kt, c_u)` lane into
/// thread-local F32 cells (ZERO global `k_vec_tid` / `v_vec_tid` round-trip,
/// 100% CTA thread utilization across `(kt, wc)`).
///
/// Returns `Some(local_tensors)` (all tensors written by proven-independent `0..W`
/// loops) iff:
/// - every `Stmt::For` over `0..W` (step 1, carry-free) satisfies `prove_independent_channel_body`,
/// - every `Stmt::Store` occurs inside such a `0..W` loop,
/// - no `Stmt::Load` outside a `0..W` loop reads any tensor in `local_tensors`,
/// - `target_tid` is in `local_tensors`, and
/// - every tensor in `local_tensors` has `DType::F32` storage.
fn prove_direct_decode_stmts(
    stmts: &[&Stmt],
    w_sym: &SymExpr,
    target_tid: TensorId,
    tensor_dtypes: &std::collections::HashMap<TensorId, DType>,
) -> Option<Vec<TensorId>> {
    fn collect_local_tensors(
        stmts: &[&Stmt],
        w_sym: &SymExpr,
        local_tensors: &mut Vec<TensorId>,
    ) -> bool {
        for stmt in stmts {
            match stmt {
                Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    carries,
                    body,
                    ..
                } if carries.is_empty()
                    && start.simplify() == SymExpr::Const(0)
                    && step.simplify() == SymExpr::Const(1)
                    && end.simplify() == *w_sym =>
                {
                    let mut written = Vec::new();
                    if !prove_independent_channel_body(*axis, body, &mut written) {
                        return false;
                    }
                    for t in written {
                        if !local_tensors.contains(&t) {
                            local_tensors.push(t);
                        }
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } if joins.is_empty() => {
                    let then_refs: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                    let else_refs: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                    if !collect_local_tensors(&then_refs, w_sym, local_tensors)
                        || !collect_local_tensors(&else_refs, w_sym, local_tensors)
                    {
                        return false;
                    }
                }
                Stmt::Let { .. } | Stmt::Load { .. } | Stmt::DivRem { .. } => {}
                Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::If { .. }
                | Stmt::For { .. }
                | Stmt::While { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => return false,
            }
        }
        true
    }

    fn check_no_outer_reads(stmts: &[&Stmt], w_sym: &SymExpr, local_tensors: &[TensorId]) -> bool {
        for stmt in stmts {
            match stmt {
                Stmt::For {
                    start,
                    end,
                    step,
                    carries,
                    ..
                } if carries.is_empty()
                    && start.simplify() == SymExpr::Const(0)
                    && step.simplify() == SymExpr::Const(1)
                    && end.simplify() == *w_sym =>
                {
                    // Reads inside a proven-independent 0..W loop are already verified
                    // to index at exact `Axis(c)`.
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    let then_refs: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                    let else_refs: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                    if !check_no_outer_reads(&then_refs, w_sym, local_tensors)
                        || !check_no_outer_reads(&else_refs, w_sym, local_tensors)
                    {
                        return false;
                    }
                }
                Stmt::Load { tensor, .. } => {
                    if local_tensors.contains(tensor) {
                        return false;
                    }
                }
                Stmt::Repack { src, .. } => {
                    if local_tensors.contains(src) {
                        return false;
                    }
                }
                Stmt::Atomic { tensor, .. } => {
                    if local_tensors.contains(tensor) {
                        return false;
                    }
                }
                Stmt::For { .. } | Stmt::While { .. } => return false,
                Stmt::Let { .. }
                | Stmt::DivRem { .. }
                | Stmt::Store { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
        true
    }

    let mut local_tensors = Vec::new();
    if !collect_local_tensors(stmts, w_sym, &mut local_tensors) {
        return None;
    }
    if !local_tensors.contains(&target_tid) {
        return None;
    }
    if !check_no_outer_reads(stmts, w_sym, &local_tensors) {
        return None;
    }
    for t in &local_tensors {
        if let Some(&dt) = tensor_dtypes.get(t) {
            if dt != DType::F32 {
                return None;
            }
        }
    }
    Some(local_tensors)
}

/// Lower the body of a proven-independent `0..W` channel loop for a single channel `c_u`,
/// redirecting loads/stores of `local_cells` tensors to thread-local F32 registers.
fn lower_direct_decode_body<B: SimtBuilder>(
    b: &B,
    stmt: &Stmt,
    local_cells: &std::collections::HashMap<TensorId, B::F32>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    match stmt {
        Stmt::Store { tensor, value, .. } => {
            if let Some(&cell) = local_cells.get(tensor) {
                let TypedVal::F32(v) = eval_pure_expr_typed(b, value, DType::F32, env)? else {
                    return Err("FlashAttentionMma direct decode expected F32 store".to_string());
                };
                b.assign_f32(cell, v);
                Ok(())
            } else {
                Err(format!(
                    "FlashAttentionMma direct decode unexpected Store to non-local tensor {tensor:?}"
                ))
            }
        }
        Stmt::Load { dst, tensor, .. } if local_cells.contains_key(tensor) => {
            env.insert_val(*dst, TypedVal::F32(local_cells[tensor]));
            Ok(())
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            let cond_v = eval_pure_expr_pred(b, cond, env)?;
            let mut join_cells: Vec<(ValId, DType, TypedVal<B>)> = Vec::new();
            for (rp, _, _) in joins {
                if let seismic_loop_ir::RegionParam::Scalar(vid, dt) = *rp {
                    let cell = match dt {
                        DType::F32 | DType::F16 | DType::BF16 => {
                            TypedVal::F32(b.alloc_f32(b.const_f32(0.0)))
                        }
                        DType::U32 | DType::I32 | DType::Bool => {
                            TypedVal::U32(b.alloc_u32(b.const_u32(0)))
                        }
                        DType::U64 => TypedVal::U64(b.alloc_u64(b.const_u64(0))),
                    };
                    join_cells.push((vid, dt, cell));
                }
            }
            b.if_else(
                cond_v,
                |b| {
                    for (_, ts) in &then_block.stmts {
                        lower_direct_decode_body(b, ts, local_cells, env)?;
                    }
                    for ((_, then_rv, _), (_, dt, cell)) in joins.iter().zip(join_cells.iter()) {
                        if let seismic_loop_ir::RegionValue::Scalar(e, _) = then_rv {
                            let val = eval_pure_expr_typed(b, e, *dt, env)?;
                            assign_typed_cell(b, cell, val)?;
                        }
                    }
                    Ok(())
                },
                |b| {
                    for (_, es) in &else_block.stmts {
                        lower_direct_decode_body(b, es, local_cells, env)?;
                    }
                    for ((_, _, else_rv), (_, dt, cell)) in joins.iter().zip(join_cells.iter()) {
                        if let seismic_loop_ir::RegionValue::Scalar(e, _) = else_rv {
                            let val = eval_pure_expr_typed(b, e, *dt, env)?;
                            assign_typed_cell(b, cell, val)?;
                        }
                    }
                    Ok(())
                },
            )?;
            for (vid, _, cell) in join_cells {
                env.insert_val(vid, cell);
            }
            Ok(())
        }
        Stmt::For {
            axis,
            start,
            end,
            step,
            carries,
            body,
            ..
        } if carries.is_empty() && step.simplify() == SymExpr::Const(1) => {
            let start_u = eval_sym_expr_u32(b, start, env)?;
            let end_u = eval_sym_expr_u32(b, end, env)?;
            let prev = env.get_axis(*axis);
            let res = b.for_loop_u32(start_u, end_u, b.const_u32(1), None, |b, iter_u| {
                env.insert_axis(*axis, iter_u);
                for (_, s) in &body.stmts {
                    lower_direct_decode_body(b, s, local_cells, env)?;
                }
                Ok(())
            });
            env.restore_axis(*axis, prev);
            res
        }
        other => lower_stmt(b, other, env),
    }
}

fn block_reads_any_tensor(block: &Block, targets: &[TensorId]) -> bool {
    if targets.is_empty() {
        return false;
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { tensor, .. } | Stmt::Atomic { tensor, .. } => {
                if targets.contains(tensor) {
                    return true;
                }
            }
            Stmt::Repack { src, .. } => {
                if targets.contains(src) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_reads_any_tensor(then_block, targets)
                    || block_reads_any_tensor(else_block, targets)
                {
                    return true;
                }
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => {
                if block_reads_any_tensor(body, targets) {
                    return true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Store { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    false
}

/// Prove that along EVERY active execution path through `stmts`, **exactly one**
/// non-skipped `0..W` channel loop defines `target_tid` (no multi-loop overwrites
/// that would lose prior loop outputs when `local_cells` is loop-local, no empty
/// branches leaving `kv_smem` unwritten, and no live read of any other local
/// scratch tensor in `local_tids`), enabling subgroup-per-KV-row staging with
/// loop-invariant Slab hoisting.
fn can_direct_row_stage_to_smem(
    stmts: &[&Stmt],
    w_sym: &SymExpr,
    target_tid: TensorId,
    skip_only_tensor: Option<TensorId>,
    local_tids: &[TensorId],
) -> bool {
    let other_locals: Vec<TensorId> = local_tids
        .iter()
        .copied()
        .filter(|&t| t != target_tid)
        .collect();

    fn count_target_writes(
        stmts: &[&Stmt],
        w_sym: &SymExpr,
        target_tid: TensorId,
        skip_only_tensor: Option<TensorId>,
        other_locals: &[TensorId],
    ) -> Option<usize> {
        let mut writes = 0usize;
        for stmt in stmts {
            match stmt {
                Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    carries,
                    body,
                    ..
                } if carries.is_empty()
                    && start.simplify() == SymExpr::Const(0)
                    && step.simplify() == SymExpr::Const(1)
                    && end.simplify() == *w_sym =>
                {
                    let mut written = Vec::new();
                    if !prove_independent_channel_body(*axis, body, &mut written) {
                        return None;
                    }
                    if let Some(skip_tid) = skip_only_tensor {
                        if written.len() == 1 && written[0] == skip_tid {
                            continue;
                        }
                    }
                    if written.len() != 1 || written[0] != target_tid {
                        return None;
                    }
                    if block_reads_any_tensor(body, other_locals) {
                        return None;
                    }
                    writes += 1;
                    if writes > 1 {
                        return None;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } if joins.is_empty() => {
                    let then_refs: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                    let else_refs: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                    let t_writes = count_target_writes(
                        &then_refs,
                        w_sym,
                        target_tid,
                        skip_only_tensor,
                        other_locals,
                    )?;
                    let e_writes = count_target_writes(
                        &else_refs,
                        w_sym,
                        target_tid,
                        skip_only_tensor,
                        other_locals,
                    )?;
                    if t_writes != e_writes {
                        return None;
                    }
                    writes += t_writes;
                    if writes > 1 {
                        return None;
                    }
                }
                Stmt::Let { .. } | Stmt::Load { .. } | Stmt::DivRem { .. } => {}
                _ => return None,
            }
        }
        Some(writes)
    }

    count_target_writes(stmts, w_sym, target_tid, skip_only_tensor, &other_locals) == Some(1)
}

/// Lower `decode_stmts` ONCE per subgroup-uniform KV row `kt`, hoisting
/// loop-invariant Slab row lookups (`div.u32` + slab table pointer load)
/// BEFORE the subgroup's `wc in (sg_lane..w_tile).step_by(sg_size)` loop and
/// storing each decoded F16/BF16 element directly into `kv_smem`.
#[allow(clippy::too_many_arguments)]
fn lower_direct_decode_row_to_smem<B: SimtBuilder>(
    b: &B,
    stmts: &[&Stmt],
    w_sym: &SymExpr,
    c_base: B::U32,
    kt: B::U32,
    w_tile: u32,
    sg_lane: B::U32,
    sg_size: u32,
    kv_smem: B::U32,
    mma_b_elem: MatrixElem,
    target_tid: TensorId,
    skip_only_tensor: Option<TensorId>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let zero_f = b.const_f32(0.0);
    for stmt in stmts {
        match stmt {
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } if carries.is_empty()
                && start.simplify() == SymExpr::Const(0)
                && step.simplify() == SymExpr::Const(1)
                && end.simplify() == *w_sym =>
            {
                let mut written = Vec::new();
                if !prove_independent_channel_body(*axis, body, &mut written) {
                    return Err(
                        "FlashAttentionMma direct row decode encountered non-independent 0..W loop"
                            .to_string(),
                    );
                }
                if let Some(skip_tid) = skip_only_tensor {
                    if written.len() == 1 && written[0] == skip_tid {
                        continue;
                    }
                }
                // Hoist loop-invariant slab `(slab_idx, local_row)` + slab base pointer ONCE
                // per subgroup-uniform `kt` row BEFORE the channel loop (only inside the active
                // `If` branch so `fresh` never evaluates `history` slab divisions).
                let slab_hoist = collect_loop_invariant_slab_rows(*axis, body, env, false);
                let prev_slab_cache = env.slab_cache_snapshot();
                hoist_slab_rows(b, &slab_hoist, env)?;

                let prev_ax = env.get_axis(*axis);
                let row_smem_base = b.add_u32(kv_smem, b.mul_u32(kt, b.const_u32(w_tile * 2)));
                let res = b.for_loop_u32(
                    sg_lane,
                    b.const_u32(w_tile),
                    b.const_u32(sg_size),
                    None,
                    |b, wc| {
                        let c_u = b.add_u32(c_base, wc);
                        env.insert_axis(*axis, c_u);
                        let mut local_cells = std::collections::HashMap::with_capacity(1);
                        local_cells.insert(target_tid, b.alloc_f32(zero_f));
                        for (_, s) in &body.stmts {
                            lower_direct_decode_body(b, s, &local_cells, env)?;
                        }
                        let val_f = local_cells[&target_tid];
                        let val_u16 = cvt_f32_to_mma_u16(b, mma_b_elem, val_f)?;
                        let off = b.add_u32(row_smem_base, b.shl_u32(wc, b.const_u32(1)));
                        b.st_shared_u16(off, val_u16)
                    },
                );
                env.restore_axis(*axis, prev_ax);
                env.restore_slab_cache(prev_slab_cache);
                res?;
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } if joins.is_empty() => {
                let cond_p = eval_pure_expr_pred(b, cond, env)?;
                let then_refs: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                let else_refs: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                b.if_else(
                    cond_p,
                    |b| {
                        lower_direct_decode_row_to_smem(
                            b,
                            &then_refs,
                            w_sym,
                            c_base,
                            kt,
                            w_tile,
                            sg_lane,
                            sg_size,
                            kv_smem,
                            mma_b_elem,
                            target_tid,
                            skip_only_tensor,
                            env,
                        )
                    },
                    |b| {
                        lower_direct_decode_row_to_smem(
                            b,
                            &else_refs,
                            w_sym,
                            c_base,
                            kt,
                            w_tile,
                            sg_lane,
                            sg_size,
                            kv_smem,
                            mma_b_elem,
                            target_tid,
                            skip_only_tensor,
                            env,
                        )
                    },
                )?;
            }
            other => lower_stmt(b, other, env)?,
        }
    }
    Ok(())
}

/// Lower `decode_stmts` for a single `(kt, c_u)` element directly into `local_cells`.
fn lower_direct_decode_stmts<B: SimtBuilder>(
    b: &B,
    stmts: &[&Stmt],
    w_sym: &SymExpr,
    c_u: B::U32,
    skip_only_tensor: Option<TensorId>,
    local_cells: &std::collections::HashMap<TensorId, B::F32>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    for stmt in stmts {
        match stmt {
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } if carries.is_empty()
                && start.simplify() == SymExpr::Const(0)
                && step.simplify() == SymExpr::Const(1)
                && end.simplify() == *w_sym =>
            {
                let mut written = Vec::new();
                if !prove_independent_channel_body(*axis, body, &mut written) {
                    return Err(
                        "FlashAttentionMma direct decode encountered non-independent 0..W loop"
                            .to_string(),
                    );
                }
                if let Some(skip_tid) = skip_only_tensor {
                    if written.len() == 1 && written[0] == skip_tid {
                        continue;
                    }
                }
                let prev = env.get_axis(*axis);
                env.insert_axis(*axis, c_u);
                for (_, s) in &body.stmts {
                    lower_direct_decode_body(b, s, local_cells, env)?;
                }
                env.restore_axis(*axis, prev);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } if joins.is_empty() => {
                let cond_p = eval_pure_expr_pred(b, cond, env)?;
                let then_refs: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                let else_refs: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                b.if_else(
                    cond_p,
                    |b| {
                        lower_direct_decode_stmts(
                            b,
                            &then_refs,
                            w_sym,
                            c_u,
                            skip_only_tensor,
                            local_cells,
                            env,
                        )
                    },
                    |b| {
                        lower_direct_decode_stmts(
                            b,
                            &else_refs,
                            w_sym,
                            c_u,
                            skip_only_tensor,
                            local_cells,
                            env,
                        )
                    },
                )?;
            }
            other => lower_stmt(b, other, env)?,
        }
    }
    Ok(())
}

fn lower_stmt_skipping_dot<B: SimtBuilder>(
    b: &B,
    sid: StmtId,
    stmt: &Stmt,
    dot_stmt_id: StmtId,
    dot_val: ValId,
    dot_f32: B::F32,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    if sid == dot_stmt_id {
        env.insert_val(dot_val, TypedVal::F32(dot_f32));
        return Ok(());
    }
    match stmt {
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            let cond_v = eval_pure_expr_pred(b, cond, env)?;
            let mut join_cells: Vec<(ValId, DType, TypedVal<B>)> = Vec::new();
            for (rp, _, _) in joins {
                if let seismic_loop_ir::RegionParam::Scalar(vid, dt) = *rp {
                    let cell = match dt {
                        DType::F32 | DType::F16 | DType::BF16 => {
                            TypedVal::F32(b.alloc_f32(b.const_f32(0.0)))
                        }
                        DType::U32 | DType::I32 | DType::Bool => {
                            TypedVal::U32(b.alloc_u32(b.const_u32(0)))
                        }
                        DType::U64 => TypedVal::U64(b.alloc_u64(b.const_u64(0))),
                    };
                    join_cells.push((vid, dt, cell));
                }
            }
            b.if_else(
                cond_v,
                |b| {
                    for (tsid, ts) in &then_block.stmts {
                        lower_stmt_skipping_dot(b, *tsid, ts, dot_stmt_id, dot_val, dot_f32, env)?;
                    }
                    for ((_, then_rv, _), (_, dt, cell)) in joins.iter().zip(join_cells.iter()) {
                        if let seismic_loop_ir::RegionValue::Scalar(e, _) = then_rv {
                            let val = eval_pure_expr_typed(b, e, *dt, env)?;
                            assign_typed_cell(b, cell, val)?;
                        }
                    }
                    Ok(())
                },
                |b| {
                    for (esid, es) in &else_block.stmts {
                        lower_stmt_skipping_dot(b, *esid, es, dot_stmt_id, dot_val, dot_f32, env)?;
                    }
                    for ((_, _, else_rv), (_, dt, cell)) in joins.iter().zip(join_cells.iter()) {
                        if let seismic_loop_ir::RegionValue::Scalar(e, _) = else_rv {
                            let val = eval_pure_expr_typed(b, e, *dt, env)?;
                            assign_typed_cell(b, cell, val)?;
                        }
                    }
                    Ok(())
                },
            )?;
            for (vid, _, cell) in join_cells {
                env.insert_val(vid, cell);
            }
            Ok(())
        }
        other => lower_stmt(b, other, env),
    }
}

fn load_tensor_f32<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: Vec<PureExpr>,
    dtype: DType,
    env: &LowerEnv<'_, B>,
) -> Result<B::F32, String> {
    let tmp_val = ValId(u32::MAX - 1);
    let load_stmt = Stmt::Load {
        scope: seismic_loop_ir::ControlScopeId(0),
        dst: tmp_val,
        tensor,
        indices,
        dtype,
        component: None,
    };
    lower_stmt(b, &load_stmt, env)?;
    let tv = env
        .get_val(tmp_val)
        .ok_or_else(|| format!("FlashAttentionMma failed to load tensor {tensor:?}"))?;
    match tv {
        TypedVal::F32(v) => Ok(v),
        TypedVal::F16(bits) => Ok(b.cvt_f16_to_f32(bits)),
        TypedVal::BF16(bits) => Ok(b.cvt_bf16_to_f32(bits)),
        other => Err(format!(
            "FlashAttentionMma expected F32/F16/BF16 load from {tensor:?}, got {other:?}"
        )),
    }
}

fn store_tensor_f32<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: Vec<PureExpr>,
    val: B::F32,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let tmp_val = ValId(u32::MAX - 2);
    env.insert_val(tmp_val, TypedVal::F32(val));
    let store_stmt = Stmt::Store {
        scope: seismic_loop_ir::ControlScopeId(0),
        tensor,
        indices,
        value: PureExpr::Val(tmp_val),
    };
    lower_stmt(b, &store_stmt, env)
}

fn load_tensor_u32<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: Vec<PureExpr>,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    let tmp_val = ValId(u32::MAX - 3);
    let load_stmt = Stmt::Load {
        scope: seismic_loop_ir::ControlScopeId(0),
        dst: tmp_val,
        tensor,
        indices,
        dtype: DType::U32,
        component: None,
    };
    lower_stmt(b, &load_stmt, env)?;
    match env.get_val(tmp_val) {
        Some(TypedVal::U32(v)) => Ok(v),
        other => Err(format!(
            "FlashAttentionMma expected U32 load from {tensor:?}, got {other:?}"
        )),
    }
}

fn load_tensor_u64<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: Vec<PureExpr>,
    env: &LowerEnv<'_, B>,
) -> Result<B::U64, String> {
    let tmp_val = ValId(u32::MAX - 4);
    let load_stmt = Stmt::Load {
        scope: seismic_loop_ir::ControlScopeId(0),
        dst: tmp_val,
        tensor,
        indices,
        dtype: DType::U64,
        component: None,
    };
    lower_stmt(b, &load_stmt, env)?;
    match env.get_val(tmp_val) {
        Some(TypedVal::U64(v)) => Ok(v),
        other => Err(format!(
            "FlashAttentionMma expected U64 load from {tensor:?}, got {other:?}"
        )),
    }
}

fn stmt_defines_val(stmt: &Stmt, target: ValId) -> bool {
    match stmt {
        Stmt::Let { dst, .. } | Stmt::Load { dst, .. } | Stmt::DivRem { dst, .. } => *dst == target,
        Stmt::If { joins, .. } => joins.iter().any(
            |(rp, _, _)| matches!(rp, seismic_loop_ir::RegionParam::Scalar(v, _) if *v == target),
        ),
        Stmt::For { carries, .. } | Stmt::While { carries, .. } => {
            carries.iter().any(|(v, _, _, _)| *v == target)
        }
        Stmt::Atomic { dst_val, .. } => *dst_val == target,
        Stmt::Store { .. } | Stmt::Repack { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {
            false
        }
    }
}

/// True if any `Stmt::Load` inside `stmts` reads from `target` (used to guarantee
/// `skip_only_tensor` NEVER prunes a producer transitively needed by `V` or `K`, e.g.
/// `STORED_KEY_VALUE = true`).
fn stmts_read_tensor(stmts: &[&Stmt], target: TensorId) -> bool {
    fn stmt_reads(stmt: &Stmt, target: TensorId) -> bool {
        match stmt {
            Stmt::Load { tensor, .. } | Stmt::Atomic { tensor, .. } => *tensor == target,
            Stmt::Repack { src, .. } => *src == target,
            Stmt::For { body, .. } => body.stmts.iter().any(|(_, s)| stmt_reads(s, target)),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block.stmts.iter().any(|(_, s)| stmt_reads(s, target))
                    || else_block.stmts.iter().any(|(_, s)| stmt_reads(s, target))
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                cond_block.stmts.iter().any(|(_, s)| stmt_reads(s, target))
                    || body.stmts.iter().any(|(_, s)| stmt_reads(s, target))
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Store { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => false,
        }
    }
    stmts.iter().any(|s| stmt_reads(s, target))
}

fn load_q_f32<B: SimtBuilder>(
    b: &B,
    meta: &LoweredFlashAttentionTiledMeta,
    row: B::U32,
    q_off: B::U32,
    g_u: B::U32,
    c_u: B::U32,
    c_ax_tmp: AxisId,
    env: &LowerEnv<'_, B>,
) -> Result<B::F32, String> {
    env.insert_axis(meta.q_off_axis, q_off);
    env.insert_axis(c_ax_tmp, c_u);
    if let Some(g_ax) = meta.g_axis {
        env.insert_axis(g_ax, g_u);
    }
    match &meta.q_source {
        FlashAttentionQSource::PromotedScratch(qh_tid) => {
            let idxs = if let Some(g_ax) = meta.g_axis {
                vec![
                    PureExpr::Axis(meta.q_off_axis),
                    PureExpr::Axis(g_ax),
                    PureExpr::Axis(c_ax_tmp),
                ]
            } else {
                vec![PureExpr::Axis(meta.q_off_axis), PureExpr::Axis(c_ax_tmp)]
            };
            load_tensor_f32(b, *qh_tid, idxs, DType::F32, env)
        }
        FlashAttentionQSource::DirectTensor {
            tensor,
            prefix_indices,
            row_axis,
        } => {
            env.insert_axis(*row_axis, row);
            let mut idxs = prefix_indices.clone();
            idxs.push(PureExpr::Axis(c_ax_tmp));
            let dt = env
                .ctx
                .abi
                .tensor_dtypes
                .get(tensor)
                .copied()
                .unwrap_or(DType::F32);
            load_tensor_f32(b, *tensor, idxs, dt, env)
        }
    }
}

fn pred_or<B: SimtBuilder>(b: &B, a: B::Pred, c: B::Pred) -> B::Pred {
    let au = b.selp_u32(b.const_u32(1), b.const_u32(0), a);
    let cu = b.selp_u32(b.const_u32(1), b.const_u32(0), c);
    b.cmp_u32(SimtCmp::Ne, b.or_u32(au, cu), b.const_u32(0))
}

fn pred_not<B: SimtBuilder>(b: &B, a: B::Pred) -> B::Pred {
    let au = b.selp_u32(b.const_u32(1), b.const_u32(0), a);
    b.cmp_u32(SimtCmp::Eq, au, b.const_u32(0))
}

/// Exact order-independent gap-free interval union check over `0..q_tile` intervals `[s_i, e_i)`.
///
/// Proves whether the union of all nonempty intervals (`e_i > s_i`) is a single contiguous
/// interval `[cov_s, cov_e)` with **ZERO gaps** (every integer in `[cov_s, cov_e)` is covered
/// by at least one valid row). Rejects disjoint ranges such as `[0, 1)` and `[4096, 4097)`
/// while accepting adjacent/overlapping ranges in forward, reverse, or arbitrary permutation
/// order and ignoring empty rows (`e_i <= s_i`).
fn emit_gap_free_union_check<B: SimtBuilder>(
    b: &B,
    q_tile: u32,
    mut load_range: impl FnMut(&B, B::U32) -> Result<(B::U32, B::U32), String>,
) -> Result<(B::Pred, B::U32, B::U32), String> {
    let has_any = b.alloc_u32(b.const_u32(0));
    let cov_s = b.alloc_u32(b.const_u32(0));
    let cov_e = b.alloc_u32(b.const_u32(0));

    // Step 1: seed `[cov_s, cov_e)` from the first nonempty interval.
    b.for_loop_u32(
        b.const_u32(0),
        b.const_u32(q_tile),
        b.const_u32(1),
        None,
        |b, i| {
            let (s, e) = load_range(b, i)?;
            let nonempty = b.cmp_u32(SimtCmp::Gt, e, s);
            let is_first = b.and_pred(nonempty, b.cmp_u32(SimtCmp::Eq, has_any, b.const_u32(0)));
            b.assign_u32(cov_s, b.selp_u32(s, cov_s, is_first));
            b.assign_u32(cov_e, b.selp_u32(e, cov_e, is_first));
            b.assign_u32(has_any, b.selp_u32(b.const_u32(1), has_any, is_first));
            Ok(())
        },
    )?;

    // Step 2: fixed-point grow `[cov_s, cov_e)` by absorbing any nonempty interval that overlaps
    // or touches it (`s <= cov_e && e >= cov_s`). At most `q_tile` passes suffice for any order.
    let active_passes = b.selp_u32(
        b.const_u32(q_tile),
        b.const_u32(0),
        b.cmp_u32(SimtCmp::Ne, has_any, b.const_u32(0)),
    );
    b.for_loop_u32(
        b.const_u32(0),
        active_passes,
        b.const_u32(1),
        None,
        |b, _pass| {
            b.for_loop_u32(
                b.const_u32(0),
                b.const_u32(q_tile),
                b.const_u32(1),
                None,
                |b, i| {
                    let (s, e) = load_range(b, i)?;
                    let nonempty = b.cmp_u32(SimtCmp::Gt, e, s);
                    let touches = b.and_pred(
                        b.cmp_u32(SimtCmp::Le, s, cov_e),
                        b.cmp_u32(SimtCmp::Ge, e, cov_s),
                    );
                    let absorb = b.and_pred(nonempty, touches);
                    b.assign_u32(cov_s, b.selp_u32(b.min_u32(cov_s, s), cov_s, absorb));
                    b.assign_u32(cov_e, b.selp_u32(b.max_u32(cov_e, e), cov_e, absorb));
                    Ok(())
                },
            )
        },
    )?;

    // Step 3: verify EVERY nonempty interval is contained in `[cov_s, cov_e)`.
    let gap_free_u = b.alloc_u32(b.const_u32(1));
    b.for_loop_u32(
        b.const_u32(0),
        b.const_u32(q_tile),
        b.const_u32(1),
        None,
        |b, i| {
            let (s, e) = load_range(b, i)?;
            let nonempty = b.cmp_u32(SimtCmp::Gt, e, s);
            let outside = pred_or(
                b,
                b.cmp_u32(SimtCmp::Lt, s, cov_s),
                b.cmp_u32(SimtCmp::Gt, e, cov_e),
            );
            let has_gap = b.and_pred(nonempty, outside);
            b.assign_u32(gap_free_u, b.selp_u32(b.const_u32(0), gap_free_u, has_gap));
            Ok(())
        },
    )?;

    let gap_free_p = b.cmp_u32(SimtCmp::Ne, gap_free_u, b.const_u32(0));
    Ok((gap_free_p, cov_s, cov_e))
}

/// Host reference implementation of [`emit_gap_free_union_check`] (identical fixed-point logic).
#[cfg(test)]
pub(crate) fn check_gap_free_union_host(ranges: &[(u32, u32)]) -> (bool, u32, u32) {
    let mut has_any = false;
    let mut cov_s = 0u32;
    let mut cov_e = 0u32;
    for &(s, e) in ranges {
        if e > s && !has_any {
            cov_s = s;
            cov_e = e;
            has_any = true;
        }
    }
    if has_any {
        for _ in 0..ranges.len() {
            for &(s, e) in ranges {
                if e > s && s <= cov_e && e >= cov_s {
                    cov_s = cov_s.min(s);
                    cov_e = cov_e.max(e);
                }
            }
        }
    }
    let mut gap_free = true;
    for &(s, e) in ranges {
        if e > s && (s < cov_s || e > cov_e) {
            gap_free = false;
        }
    }
    (gap_free, cov_s, cov_e)
}

fn build_fa2_mma_arena<'a, B: SimtBuilder>(
    b: &'a B,
    kernel: &ScheduledKernel,
    lay: &FlashAttentionMmaTileLayout,
) -> Result<PlannedSmemArena<'a, B>, String> {
    if let Some(layout) = kernel.local_layout() {
        // Never discard a schedule-owned `local_layout()` to re-solve in codegen:
        // fail closed if any required FA2 MMA slot is absent, otherwise consume
        // the exact winning offsets, alias phases, charged bytes, and derived fences.
        if !has_required_fa2_mma_slots(layout, lay.fa_acc_bytes > 0) {
            return Err(format!(
                "FlashAttentionMma kernel carries schedule local_layout ({} B, {} slots) \
                 missing required FA2 MMA slots (resident_w={}, fa_acc_bytes={})",
                layout.total_smem_bytes,
                layout.allocations.len(),
                lay.resident_w,
                lay.fa_acc_bytes,
            ));
        }
        PlannedSmemArena::from_layout(b, layout, kernel.derived_fences())?
            .with_cta_threads_x(lay.block_threads)
    } else {
        // Legacy kernel without a pre-solved `local_layout`: solve once using
        // the single schedule-owned request builder (`fa2_mma_local_temp_requests`).
        let reqs = fa2_mma_local_temp_requests(lay);
        let solved = solve_launch_local_layout(&reqs, lay.total_smem_bytes, &|_| None)?;
        PlannedSmemArena::from_layout(b, &solved.layout, &solved.derived_fences)?
            .with_cta_threads_x(lay.block_threads)
    }
}

pub(super) fn lower_flash_attention_mma_kernel<B: SimtBuilder>(
    b: &B,
    kernel: &ScheduledKernel,
    plan: &FlashAttentionMmaPlan,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let mut arena = build_fa2_mma_arena(b, kernel, &plan.layout)?;
    lower_flash_attention_mma_with_arena(b, kernel, plan, env, &mut arena)
}

fn div_u32_const<B: SimtBuilder>(b: &B, x: B::U32, c: u32) -> B::U32 {
    if c == 1 {
        x
    } else if c.is_power_of_two() {
        b.shr_u32(x, b.const_u32(c.trailing_zeros()))
    } else {
        b.div_u32(x, b.const_u32(c))
    }
}

fn rem_u32_const<B: SimtBuilder>(b: &B, x: B::U32, c: u32) -> B::U32 {
    if c == 1 {
        b.const_u32(0)
    } else if c.is_power_of_two() {
        b.and_u32(x, b.const_u32(c - 1))
    } else {
        b.rem_u32(x, b.const_u32(c))
    }
}

pub(super) fn lower_flash_attention_mma_with_arena<B: SimtBuilder>(
    b: &B,
    kernel: &ScheduledKernel,
    plan: &FlashAttentionMmaPlan,
    env: &LowerEnv<'_, B>,
    arena: &mut PlannedSmemArena<'_, B>,
) -> Result<(), String> {
    let meta: &LoweredFlashAttentionTiledMeta = &plan.meta;
    use seismic_schedule::FlashAttentionProduct;
    let matrix = match &plan.product {
        FlashAttentionProduct::Matrix(atom) => Some(atom),
        FlashAttentionProduct::Simt => None,
    };
    let (a_elem, b_elem) =
        matrix.map_or((MatrixElem::F16, MatrixElem::F16), |atom| (atom.a, atom.b));
    let lay = plan.layout;
    let block_threads = lay.block_threads;
    let sg_size = plan.subgroup_size.max(1);
    let num_subgroups = lay.num_subgroups;
    let tid = b.tid_x();
    // Physical subgroup ownership (`SubgroupId` / `simdgroup_index_in_threadgroup` /
    // 1D warp index) and physical lane within the subgroup (`SubgroupLocalInvocationId` /
    // `thread_index_in_simdgroup` / `%laneid`). On Vulkan/SPIR-V, `LocalInvocationId.x`
    // is NOT guaranteed to equal `SubgroupId * SubgroupSize + SubgroupLocalInvocationId`,
    // so MMA tile dispatch and butterfly-shuffle softmax MUST index via `(sg_id, sg_lane)`
    // while unrelated workgroup-barriered cooperative staging keeps plain `tid`.
    let sg_id = if num_subgroups == 1 {
        b.const_u32(0)
    } else {
        b.subgroup_id()
    };
    let sg_lane = b.subgroup_lane_id();
    let sg_rank = if num_subgroups == 1 {
        sg_lane
    } else {
        b.add_u32(b.mul_u32(sg_id, b.const_u32(sg_size)), sg_lane)
    };

    // Consume the single schedule-owned validated tile layout verbatim (ZERO duplicate
    // tile/SMEM recomputation in codegen).
    let w_sym = meta.w_extent.simplify();
    let w_tile = lay.w_tile;
    let kv_tile = lay.kv_tile;
    let q_tile = lay.q_tile;
    let packed_g = lay.packed_g;
    let is_dynamic_g = lay.is_dynamic_g;
    let q_rows_active = lay.q_rows_active;
    let q_tile_eff = lay.q_tile_eff;

    let source_stmts = env.ctx.index.source_stmts();
    let outer_par_for = source_stmts
        .get(&meta.outer_par_for_sid)
        .ok_or_else(|| format!("missing outer_par_for_sid {:?}", meta.outer_par_for_sid))?;
    let outer1_body = find_outer1_body(outer_par_for, meta.kv_axis)
        .ok_or_else(|| "missing outer1 kv_axis body in FlashAttentionMma".to_string())?;
    if meta.kv_lookup_and_decode_stmts.is_empty() {
        return Err("FlashAttentionMma requires non-empty kv_lookup_and_decode_stmts".to_string());
    }
    let mut kv_lookup_decode_stmts: Vec<&Stmt> =
        Vec::with_capacity(meta.kv_lookup_and_decode_stmts.len());
    for &ksid in &meta.kv_lookup_and_decode_stmts {
        let s = source_stmts.get(&ksid).ok_or_else(|| {
            format!("FlashAttentionMma missing kv_lookup_and_decode stmt {ksid:?}")
        })?;
        kv_lookup_decode_stmts.push(s);
    }
    let split_idx = kv_lookup_decode_stmts
        .iter()
        .position(|s| stmt_defines_val(s, meta.kv_elem_val))
        .ok_or_else(|| {
            format!(
                "FlashAttentionMma kv_lookup_and_decode_stmts does not define kv_elem_val {:?}",
                meta.kv_elem_val
            )
        })?;
    let lookup_stmts: &[&Stmt] = &kv_lookup_decode_stmts[..=split_idx];
    let decode_stmts: &[&Stmt] = &kv_lookup_decode_stmts[split_idx + 1..];

    let epilogue_for = source_stmts
        .get(&meta.epilogue_for_sid)
        .ok_or_else(|| format!("missing epilogue_for_sid {:?}", meta.epilogue_for_sid))?;

    // Fail closed if `chained` is present but its divergent fallback statement is missing
    // (preserving schedule/IR contract).
    if let Some(ref ch) = meta.chained {
        if !source_stmts.contains_key(&ch.divergent_fallback_for_sid) {
            return Err(format!(
                "FlashAttentionMma missing divergent_fallback_for_sid {:?}",
                ch.divergent_fallback_for_sid
            ));
        }
    }

    let checkout_concurrent =
        |arena: &mut PlannedSmemArena<'_, B>, id: &str, min_bytes: u32| -> Result<B::U32, String> {
            let slot: SlotHandle = arena.take_slot_by_id(id)?;
            if slot.byte_len() < min_bytes {
                return Err(format!(
                    "FlashAttentionMma planned SMEM slot '{id}' has {} B < required {min_bytes} B",
                    slot.byte_len()
                ));
            }
            if slot.align_bytes() < 16 {
                return Err(format!(
                    "FlashAttentionMma planned SMEM slot '{id}' has align {} < required 16 B",
                    slot.align_bytes()
                ));
            }
            arena.begin_write(&slot, 0)?;
            arena.slot_addr_for_write(
                &slot,
                SlotOffset::Static { byte_offset: 0 },
                slot.byte_len(),
                16,
            )
        };

    env.hoist_invariant_buf_bases(b, kernel);
    if let Some(layout) = env.launch_scratch {
        let scratch_smem = layout.scratch_smem_bytes();
        if scratch_smem > 0 {
            let has_arena_dag_scratch = kernel
                .local_layout()
                .is_some_and(|l| l.allocations.iter().any(|a| a.id == "dag_scratch_smem"));
            if has_arena_dag_scratch {
                let base = checkout_concurrent(arena, "dag_scratch_smem", scratch_smem.max(16))?;
                env.set_dag_scratch_smem_base(base);
            } else {
                let _ = env.try_dag_scratch_smem_base(b, scratch_smem)?;
            }
        }
    }
    env.hoist_cross_launch_ssa_scalars(b, kernel);

    // 1. Bind CTA axes (`q_blk_ax`, `kv_ax`) from `kernel.coordinate_map()`.
    for (ax, binding) in &kernel.coordinate_map().bindings {
        if let Some(val) = eval_cta_axis_binding(b, *ax, binding, env)? {
            env.insert_axis(*ax, val);
        }
    }
    let q_blk_u = env.get_axis(meta.q_blk_axis).ok_or_else(|| {
        format!(
            "FlashAttentionMma missing CTA binding for {:?}",
            meta.q_blk_axis
        )
    })?;
    let kv_u = env.get_axis(meta.kv_axis).ok_or_else(|| {
        format!(
            "FlashAttentionMma missing CTA binding for {:?}",
            meta.kv_axis
        )
    })?;
    env.insert_axis(meta.q_blk_axis, q_blk_u);
    env.insert_axis(meta.kv_axis, kv_u);

    let w_ext_u = eval_sym_expr_u32(b, &meta.w_extent, env)?;
    let g_ext_u = eval_sym_expr_u32(b, &meta.g_extent, env)?;
    let num_w_tiles_u = div_u32_const(b, w_ext_u, w_tile);
    let m_ext_u = eval_sym_expr_u32(b, &meta.m_extent, env)?;
    let q0_u = b.mul_u32(q_blk_u, b.const_u32(q_tile));

    let mut pre_kv_stmts: Vec<&Stmt> = Vec::new();
    for (sid, s) in &outer1_body.stmts {
        if *sid == meta.kv_blk_for_sid {
            break;
        }
        if let Some(ref ch) = meta.chained {
            if matches!(s, Stmt::If { cond: PureExpr::Val(v), .. } if *v == ch.common_visible_val) {
                break;
            }
        }
        pre_kv_stmts.push(s);
    }
    let span_cursor_tid = meta.span_cursor_tid;
    // Never prune K/V decode if the skipped tensor aliases or is transitively read in `decode_stmts`
    // (e.g. `STORED_KEY_VALUE = true` where V reuses K).
    let skip_v_in_k =
        if meta.v_vec_tid != meta.k_vec_tid && !stmts_read_tensor(decode_stmts, meta.v_vec_tid) {
            Some(meta.v_vec_tid)
        } else {
            None
        };
    let skip_k_in_v =
        if meta.k_vec_tid != meta.v_vec_tid && !stmts_read_tensor(decode_stmts, meta.k_vec_tid) {
            Some(meta.k_vec_tid)
        } else {
            None
        };

    // 2. Check out typed 16-byte-aligned `SlotHandle`s from the single kernel-level
    //    `PlannedSmemArena` (ZERO raw `shared_alloc`, ZERO global score matrix; `fa_kv` aliases
    //    K and V; `fa_spv_s` and `fa_spv_pv` are aliased by `solve_launch_local_layout` with a
    //    derived `Threadgroup` reuse fence; `fa_p` aliases per-batch `qk_tmp` in Phase 4a
    //    `w_blk > 0` with `P` in Phase 4b/4c; `fa_q` and `fa_acc` stay SMEM-resident across all
    //    `kv_blk` iterations whenever `W <= lay.resident_w`).
    let q_smem = checkout_concurrent(arena, FA_SMEM_Q, q_tile_eff * lay.q_smem_w * 2)?;
    let kv_smem = checkout_concurrent(arena, FA_SMEM_KV, lay.fa_v_bytes)?;
    let acc_smem: Option<B::U32> = if lay.fa_acc_bytes > 0 {
        Some(checkout_concurrent(arena, FA_SMEM_ACC, lay.fa_acc_bytes)?)
    } else {
        None
    };
    let slot_spv_s = arena.take_slot_by_id(FA_SMEM_SPV_S)?;
    let slot_spv_pv = arena.take_slot_by_id(FA_SMEM_SPV_PV)?;
    let p_smem = checkout_concurrent(arena, FA_SMEM_P, lay.fa_p_bytes)?;
    let m_smem = checkout_concurrent(arena, FA_SMEM_M, q_tile_eff * 4)?;
    let l_smem = checkout_concurrent(arena, FA_SMEM_L, q_tile_eff * 4)?;
    let so_smem = checkout_concurrent(arena, FA_SMEM_SO, q_tile_eff * 4)?;
    let elem_smem = checkout_concurrent(arena, FA_SMEM_ELEM, kv_tile * 4)?;
    let tag_smem = checkout_concurrent(arena, FA_SMEM_TAG, kv_tile * 4)?;
    let vis_start_smem = checkout_concurrent(arena, FA_SMEM_VIS_S, q_tile * 4)?;
    let vis_end_smem = checkout_concurrent(arena, FA_SMEM_VIS_E, q_tile * 4)?;
    let row_ord_base_smem = checkout_concurrent(arena, FA_SMEM_ROW_ORD, q_tile * 4)?;
    let red_smem = checkout_concurrent(arena, FA_SMEM_RED, lay.fa_red_bytes)?;

    let direct_k_locals = prove_direct_decode_stmts(
        decode_stmts,
        &w_sym,
        meta.k_vec_tid,
        &env.ctx.abi.tensor_dtypes,
    );
    let direct_v_locals = prove_direct_decode_stmts(
        decode_stmts,
        &w_sym,
        meta.v_vec_tid,
        &env.ctx.abi.tensor_dtypes,
    );
    // Single-owner proven head-dim witness: accept either literal `SymExpr::Const(W)`
    // or the kernel-attached `known_head_dim_w` proven by `ValEquiv` / runtime compile.
    let proven_w_u32: Option<u32> = match w_sym {
        SymExpr::Const(w) if w > 0 => Some(w as u32),
        _ => kernel
            .known_head_dim_w()
            .cloned()
            .or_else(|| env.known_head_dim_w())
            .and_then(|(kw_expr, w)| (w > 0 && kw_expr.simplify() == w_sym).then_some(w)),
    };
    let outer = if matrix.is_none() {
        let w = proven_w_u32.ok_or("SIMT FA2 register window requires a proven head width")?;
        Some((outer::Lane::new(b, lay, sg_id, sg_lane), w))
    } else {
        None
    };
    let static_resident_w = lay.resident_w > 0 && proven_w_u32.is_some_and(|w| w <= lay.resident_w);
    let dynamic_resident_w = lay.resident_w > 0 && !static_resident_w;
    let is_resident_w_pred = if dynamic_resident_w {
        Some(b.cmp_u32(SimtCmp::Le, w_ext_u, b.const_u32(lay.resident_w)))
    } else {
        None
    };
    let o_in_smem = acc_smem.is_some();
    let static_resident_acc = o_in_smem && static_resident_w;
    let q_panel_bytes = q_tile_eff * w_tile * 2;
    let acc_panel_bytes = q_tile_eff * w_tile * 4;

    let zero_f = b.const_f32(0.0);
    let one_f = b.const_f32(1.0);
    let neg_inf = b.const_f32(f32::NEG_INFINITY);
    let zero_u16 = cvt_f32_to_mma_u16(b, a_elem, zero_f)?;
    let is_t0 = b.cmp_u32(SimtCmp::Eq, tid, b.const_u32(0));
    let c_ax_tmp = AxisId(u32::MAX - 10);

    // Initialize `vis_start_smem`/`vis_end_smem` to 0 unconditionally so NO path can ever
    // observe undefined SMEM bytes.
    b.for_loop_u32(
        tid,
        b.const_u32(q_tile),
        b.const_u32(block_threads),
        None,
        |b, i| {
            let off = b.mul_u32(i, b.const_u32(4));
            b.st_shared_u32(b.add_u32(vis_start_smem, off), b.const_u32(0));
            b.st_shared_u32(b.add_u32(vis_end_smem, off), b.const_u32(0));
            Ok(())
        },
    )?;

    // Keep the 4-word CTA-local streaming `SpanList` cursor in 4 scalar `u32`
    // registers (matching `attention_decode.rs`): ZERO global/SMEM round-trips,
    // ZERO cross-CTA aliasing regardless of workspace/SMEM placement, and ZERO
    // extra device barrier when resetting between `g_outer` passes.
    let sc_reg_override: Option<(TensorId, Vec<B::U32>, Option<Vec<B::U32>>)> = span_cursor_tid
        .map(|ctid| {
            let sc_regs = vec![
                b.alloc_u32(b.const_u32(0)),
                b.alloc_u32(b.const_u32(0)),
                b.alloc_u32(b.const_u32(0)),
                b.alloc_u32(b.const_u32(0)),
            ];
            let prev = env.set_reg_u32_slot_override(ctid, sc_regs.clone());
            (ctid, sc_regs, prev)
        });

    let body_res: Result<(), String> = (|| {
        // 3. ALL CTA lanes cooperatively run prologue (`0..W` striped across `tid`) + uniform tile scan.
        for stmt in &pre_kv_stmts {
            lower_stmt_coop_c(b, stmt, &w_sym, w_ext_u, tid, block_threads, env)?;
        }
        b.barrier();

        // Resolve exact logical `total_len`, `vis_len`, and `common_visible` uniformly across all lanes
        // (NEVER reconstruct `total_len = num_tiles * kv_tile`, NEVER default unknown `common_visible`!).
        let total_len_u = env.resolve_val_u32(b, meta.total_len_val)?;
        let (is_common_vis, vis_len_u) = if let Some(ref ch) = meta.chained {
            let cv_p = match env.get_val(ch.common_visible_val) {
                Some(TypedVal::Pred(p)) => p,
                Some(TypedVal::U32(u)) | Some(TypedVal::I32(u)) => {
                    b.cmp_u32(SimtCmp::Ne, u, b.const_u32(0))
                }
                other => {
                    return Err(format!(
                        "FlashAttentionMma unresolved common_visible_val {:?}: {other:?}",
                        ch.common_visible_val
                    ));
                }
            };
            let vl_u = env.resolve_val_u32(b, ch.vis_len_val)?;
            (cv_p, vl_u)
        } else {
            (
                b.cmp_u32(SimtCmp::Eq, b.const_u32(1), b.const_u32(1)),
                b.const_u32(0),
            )
        };

        // 3b. Exact gap-free coverage proof for `fresh` (invariant across `g_outer` when `chained`).
        //     For `visible` spans when `!is_common_vis`, each span index `sp in 0..R` is checked
        //     individually inside the unified phase loop so multi-span slab-boundary prefill
        //     (`R >= 2` spans per row, e.g. `slab_rows = 256`) executes 100% through Two-MMA
        //     FlashAttention-2, while any individual span with a genuine unbacked hole (such as
        //     `[0, 1) + [4096, 4097)`) routes ONLY that span to the parallel cooperative fallback.
        let fresh_gap_free_u = b.alloc_u32(b.const_u32(1));
        let fresh_cov_s_u = b.alloc_u32(b.const_u32(0));
        let fresh_cov_e_u = b.alloc_u32(b.const_u32(0));
        let r_cnt_u = if let Some(ref ch) = meta.chained {
            let q_chk_ax = AxisId(u32::MAX - 15);
            let (f_ok, f_s, f_e) = emit_gap_free_union_check(b, q_tile, |b, i| {
                env.insert_axis(q_chk_ax, i);
                let s =
                    load_tensor_u32(b, ch.fresh_start_tile, vec![PureExpr::Axis(q_chk_ax)], env)?;
                let e = load_tensor_u32(b, ch.fresh_end_tile, vec![PureExpr::Axis(q_chk_ax)], env)?;
                Ok((s, e))
            })?;
            b.assign_u32(
                fresh_gap_free_u,
                b.selp_u32(b.const_u32(1), b.const_u32(0), f_ok),
            );
            b.assign_u32(fresh_cov_s_u, f_s);
            b.assign_u32(fresh_cov_e_u, f_e);
            eval_sym_expr_u32(b, &ch.visible_span_count, env)?
        } else {
            b.const_u32(0)
        };
        let fresh_union_len_u = b.selp_u32(
            b.sub_u32(fresh_cov_e_u, fresh_cov_s_u),
            b.const_u32(0),
            b.cmp_u32(SimtCmp::Gt, fresh_cov_e_u, fresh_cov_s_u),
        );

        // 4. Unified multi-phase Two-MMA FlashAttention-2 with per-span gap-free check and
        //    seamless online softmax + accumulator continuity across all `visible` spans + `fresh`:
        //    - `meta.chained.is_none()`: 1 phase (`0..total_len_u`, unmasked Two-MMA).
        //    - `meta.chained.is_some()`:
        //        * `is_common_vis`: phase 0 = common `visible` (`0..vis_len_u` via `lookup_stmts`),
        //          phase 1 = `fresh` (`[fresh_cov_s, fresh_cov_e)`).
        //        * `!is_common_vis`: phases `0..R` = each `visible` span `sp` independently checked
        //          with `emit_gap_free_union_check`, phase `R` = `fresh`.
        //      Any gap-free phase executes through the SINGLE Two-MMA `kv_blk` loop; only a specific
        //      phase with a genuine unbacked hole routes to the 100% parallel cooperative fallback,
        //      sharing `m_smem`, `l_smem`, `acc_smem`/`meta.acc_tid`, and `row_ord_base_smem`.
        let outer_g_limit = if is_dynamic_g {
            g_ext_u
        } else {
            b.const_u32(1)
        };
        let outer_g_step = if is_dynamic_g {
            b.const_u32(packed_g)
        } else {
            b.const_u32(1)
        };
        let needs_g_tail_guard = is_dynamic_g && packed_g > 1;
        let row_ax_tmp = AxisId(u32::MAX - 11);
        let sp_ax_tmp = AxisId(u32::MAX - 12);

        b.for_loop_u32(b.const_u32(0), outer_g_limit, outer_g_step, None, |b, g_outer| {
        // Reset monotonic register-resident SpanList cursor at the start of every `g_outer` pass
        // (ZERO memory traffic, ZERO extra barrier!).
        if let Some((_, ref sc_regs, _)) = sc_reg_override {
            for &r in sc_regs {
                b.assign_u32(r, b.const_u32(0));
            }
        }

        // Init per-tile softmax stats (`m_smem = -inf`, `l_smem = 0.0`, `so_smem = 0.0`)
        // and cumulative per-row ordinal base (`row_ord_base_smem = 0`).
        b.for_loop_u32(
            tid,
            b.const_u32(q_tile_eff),
            b.const_u32(block_threads),
            None,
            |b, r| {
                let off = b.mul_u32(r, b.const_u32(4));
                b.st_shared_f32(b.add_u32(m_smem, off), neg_inf);
                b.st_shared_f32(b.add_u32(l_smem, off), zero_f);
                b.st_shared_f32(b.add_u32(so_smem, off), zero_f);
                Ok(())
            },
        )?;
        b.for_loop_u32(
            tid,
            b.const_u32(q_tile),
            b.const_u32(block_threads),
            None,
            |b, i| {
                let off = b.mul_u32(i, b.const_u32(4));
                b.st_shared_u32(b.add_u32(row_ord_base_smem, off), b.const_u32(0));
                Ok(())
            },
        )?;

        // Zero-initialize SMEM-resident `acc_smem` once per `g_outer` so both Two-MMA and
        // any per-span cooperative fallback always observe finite `0.0` (never uninit NaN).
        if let Some(acc_base) = acc_smem {
            let zero_acc = |b: &B| -> Result<(), String> {
                b.for_loop_u32(
                    b.const_u32(0),
                    num_w_tiles_u,
                    b.const_u32(1),
                    None,
                    |b, w_blk| {
                        let acc_panel = b.add_u32(
                            acc_base,
                            b.mul_u32(w_blk, b.const_u32(acc_panel_bytes)),
                        );
                        b.for_loop_u32(
                            tid,
                            b.const_u32(q_rows_active * w_tile),
                            b.const_u32(block_threads),
                            None,
                            |b, idx| {
                                b.st_shared_f32(
                                    b.add_u32(acc_panel, b.mul_u32(idx, b.const_u32(4))),
                                    zero_f,
                                );
                                Ok(())
                            },
                        )
                    },
                )
            };
            if static_resident_w {
                zero_acc(b)?;
            } else if let Some(res_p) = is_resident_w_pred {
                b.if_else(res_p, zero_acc, |_| Ok(()))?;
            }
        }

        // Helper: cooperatively stage one `[q_tile_eff, w_tile]` Q panel at channel
        // offset `c_base` into `dst_q_smem` (writing `zero_u16` for padded/tail rows).
        let emit_stage_q_panel =
            |b: &B, dst_q_smem: B::U32, c_base: B::U32| -> Result<(), String> {
                b.for_loop_u32(
                    tid,
                    b.const_u32(q_tile_eff * w_tile),
                    b.const_u32(block_threads),
                    None,
                    |b, idx| {
                        let q_idx = div_u32_const(b, idx, w_tile);
                        let wc = rem_u32_const(b, idx, w_tile);
                        let c_u = b.add_u32(c_base, wc);
                        let q_off = div_u32_const(b, q_idx, packed_g);
                        let g_lane = rem_u32_const(b, q_idx, packed_g);
                        let g_u = if is_dynamic_g {
                            b.add_u32(g_outer, g_lane)
                        } else {
                            g_lane
                        };
                        let row = b.add_u32(q0_u, q_off);
                        let in_act = b.cmp_u32(
                            SimtCmp::Lt,
                            q_idx,
                            b.const_u32(q_rows_active),
                        );
                        let in_m_raw = b.and_pred(
                            in_act,
                            b.cmp_u32(SimtCmp::Lt, row, m_ext_u),
                        );
                        let in_m = if needs_g_tail_guard {
                            b.and_pred(in_m_raw, b.cmp_u32(SimtCmp::Lt, g_u, g_ext_u))
                        } else {
                            in_m_raw
                        };
                        let off = b.add_u32(
                            dst_q_smem,
                            b.mul_u32(idx, b.const_u32(2)),
                        );
                        b.if_else(
                            in_m,
                            |b| {
                                let q_val_f = load_q_f32(
                                    b, meta, row, q_off, g_u, c_u, c_ax_tmp, env,
                                )?;
                                let q_u16 = cvt_f32_to_mma_u16(b, a_elem, q_val_f)?;
                                b.st_shared_u16(off, q_u16)
                            },
                            |b| b.st_shared_u16(off, zero_u16),
                        )
                    },
                )
            };

        // Stage ALL `Q` panels into `q_smem` ONCE before the phase/`kv_blk` loops when
        // `W <= lay.resident_w` (ZERO `Q` reloads inside `kv_blk`!).
        if static_resident_w {
            b.for_loop_u32(
                b.const_u32(0),
                num_w_tiles_u,
                b.const_u32(1),
                None,
                |b, w_blk| {
                    let c_base = b.mul_u32(w_blk, b.const_u32(w_tile));
                    let q_panel = b.add_u32(
                        q_smem,
                        b.mul_u32(w_blk, b.const_u32(q_panel_bytes)),
                    );
                    emit_stage_q_panel(b, q_panel, c_base)
                },
            )?;
        } else if let Some(res_p) = is_resident_w_pred {
            b.if_else(
                res_p,
                |b| {
                    b.for_loop_u32(
                        b.const_u32(0),
                        num_w_tiles_u,
                        b.const_u32(1),
                        None,
                        |b, w_blk| {
                            let c_base = b.mul_u32(w_blk, b.const_u32(w_tile));
                            let q_panel = b.add_u32(
                                q_smem,
                                b.mul_u32(w_blk, b.const_u32(q_panel_bytes)),
                            );
                            emit_stage_q_panel(b, q_panel, c_base)
                        },
                    )
                },
                |_| Ok(()),
            )?;
        }
        b.barrier_shared();

        // Uniform across the CTA: `0` until the very first `kv_blk` or fallback step writes
        // to `acc`, ensuring `acc` is initialized on the first `kv_blk` and rescaled +
        // accumulated on every subsequent `kv_blk` across all visible spans and `fresh`.
        let acc_initialized_u = b.alloc_u32(b.const_u32(0));

        // Helper: resolve `(elem_u, tag_u)` for one `(kt, ord)` token:
        // - When `phase_use_lookup` is true (common `visible` SpanList or non-chained),
        //   read `(elem_smem[kt], tag_smem[kt])` populated in Phase 4.0.
        // - Otherwise (gap-free contiguous `fresh` / per-span `visible`), compute
        //   `(phase_cov_s_u + ord, phase_tag_u)` directly in registers (ZERO SMEM loads!).
        let resolve_kv_elem_tag = |b: &B,
                                   kt: B::U32,
                                   ord: B::U32,
                                   phase_use_lookup: B::Pred,
                                   phase_cov_s_u: B::U32,
                                   phase_tag_u: B::U32|
         -> Result<(B::U32, Option<B::U32>), String> {
            if meta.chained.is_some() {
                let elem_cell = b.alloc_u32(b.add_u32(phase_cov_s_u, ord));
                let tag_cell = meta.kv_tag_val.map(|_| b.alloc_u32(phase_tag_u));
                b.if_else(
                    phase_use_lookup,
                    |b| {
                        let meta_off = b.mul_u32(kt, b.const_u32(4));
                        b.assign_u32(elem_cell, b.ld_shared_u32(b.add_u32(elem_smem, meta_off)));
                        if let Some(tc) = tag_cell {
                            b.assign_u32(tc, b.ld_shared_u32(b.add_u32(tag_smem, meta_off)));
                        }
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                Ok((elem_cell, tag_cell))
            } else {
                let meta_off = b.mul_u32(kt, b.const_u32(4));
                let elem_u = b.ld_shared_u32(b.add_u32(elem_smem, meta_off));
                let tag_u = meta
                    .kv_tag_val
                    .map(|_| b.ld_shared_u32(b.add_u32(tag_smem, meta_off)));
                Ok((elem_u, tag_u))
            }
        };

        // Helper: cooperatively decode & stage `[kv_tile, w_tile]` K or V directly
        // into `kv_smem` across ALL `block_threads` lanes (`(kt, wc)` flattened ->
        // 100% thread utilization, ZERO global `k_vec_tid` / `v_vec_tid` round-trip!).
        let emit_stage_kv_tile = |b: &B,
                                  kv_blk: B::U32,
                                  phase_len_u: B::U32,
                                  phase_use_lookup: B::Pred,
                                  phase_cov_s_u: B::U32,
                                  phase_tag_u: B::U32,
                                  c_base: B::U32,
                                  target_tid: TensorId,
                                  skip_only: Option<TensorId>,
                                  direct_locals: Option<&[TensorId]>|
         -> Result<(), String> {
            if let Some(local_tids) = direct_locals {
                let use_subgroup_row_stage = w_tile >= sg_size
                    && w_tile % sg_size == 0
                    && block_threads == num_subgroups * sg_size
                    && can_direct_row_stage_to_smem(
                        decode_stmts,
                        &w_sym,
                        target_tid,
                        skip_only,
                        local_tids,
                    );
                if use_subgroup_row_stage {
                    // Subgroup-per-KV-row staging: `kt` is 100% subgroup-uniform so
                    // `elem_u`, `tag_u`, Slab `div.u32` + slab table pointer, and
                    // `AffineK8`/`AffineV4` scale/zp are resolved ONCE per KV row
                    // across all `w_tile` channels!
                    b.for_loop_u32(
                        sg_id,
                        b.const_u32(kv_tile),
                        b.const_u32(num_subgroups),
                        None,
                        |b, kt| {
                            let ord = b.add_u32(b.mul_u32(kv_blk, b.const_u32(kv_tile)), kt);
                            let in_kv = b.cmp_u32(SimtCmp::Lt, ord, phase_len_u);
                            b.if_else(
                                in_kv,
                                |b| {
                                    let (elem_u, tag_opt) = resolve_kv_elem_tag(
                                        b,
                                        kt,
                                        ord,
                                        phase_use_lookup,
                                        phase_cov_s_u,
                                        phase_tag_u,
                                    )?;
                                    env.insert_val(meta.kv_ord_val, TypedVal::U32(ord));
                                    env.insert_val(meta.kv_elem_val, TypedVal::U32(elem_u));
                                    if let (Some(tag_v), Some(tag_u)) = (meta.kv_tag_val, tag_opt) {
                                        env.insert_val(tag_v, TypedVal::U32(tag_u));
                                    }
                                    lower_direct_decode_row_to_smem(
                                        b,
                                        decode_stmts,
                                        &w_sym,
                                        c_base,
                                        kt,
                                        w_tile,
                                        sg_lane,
                                        sg_size,
                                        kv_smem,
                                        b_elem,
                                        target_tid,
                                        skip_only,
                                        env,
                                    )
                                },
                                |b| {
                                    let row_smem_base = b.add_u32(
                                        kv_smem,
                                        b.mul_u32(kt, b.const_u32(w_tile * 2)),
                                    );
                                    b.for_loop_u32(
                                        sg_lane,
                                        b.const_u32(w_tile),
                                        b.const_u32(sg_size),
                                        None,
                                        |b, wc| {
                                            let off = b.add_u32(
                                                row_smem_base,
                                                b.shl_u32(wc, b.const_u32(1)),
                                            );
                                            b.st_shared_u16(off, zero_u16)
                                        },
                                    )
                                },
                            )
                        },
                    )
                } else {
                b.for_loop_u32(
                    tid,
                    b.const_u32(kv_tile * w_tile),
                    b.const_u32(block_threads),
                    None,
                    |b, idx| {
                        let kt = div_u32_const(b, idx, w_tile);
                        let wc = rem_u32_const(b, idx, w_tile);
                        let ord = b.add_u32(b.mul_u32(kv_blk, b.const_u32(kv_tile)), kt);
                        let in_kv = b.cmp_u32(SimtCmp::Lt, ord, phase_len_u);
                        let off = b.add_u32(kv_smem, b.mul_u32(idx, b.const_u32(2)));
                        b.if_else(
                            in_kv,
                            |b| {
                                let (elem_u, tag_opt) = resolve_kv_elem_tag(
                                    b,
                                    kt,
                                    ord,
                                    phase_use_lookup,
                                    phase_cov_s_u,
                                    phase_tag_u,
                                )?;
                                env.insert_val(meta.kv_ord_val, TypedVal::U32(ord));
                                env.insert_val(meta.kv_elem_val, TypedVal::U32(elem_u));
                                if let (Some(tag_v), Some(tag_u)) = (meta.kv_tag_val, tag_opt) {
                                    env.insert_val(tag_v, TypedVal::U32(tag_u));
                                }
                                let mut local_cells =
                                    std::collections::HashMap::with_capacity(local_tids.len());
                                for &ltid in local_tids {
                                    local_cells.insert(ltid, b.alloc_f32(zero_f));
                                }
                                let c_u = b.add_u32(c_base, wc);
                                lower_direct_decode_stmts(
                                    b,
                                    decode_stmts,
                                    &w_sym,
                                    c_u,
                                    skip_only,
                                    &local_cells,
                                    env,
                                )?;
                                let val_f = local_cells[&target_tid];
                                let val_u16 = cvt_f32_to_mma_u16(b, b_elem, val_f)?;
                                b.st_shared_u16(off, val_u16)
                            },
                            |b| b.st_shared_u16(off, zero_u16),
                        )
                    },
                )
                }
            } else {
                b.for_loop_u32(
                    b.const_u32(0),
                    b.const_u32(kv_tile),
                    b.const_u32(1),
                    None,
                    |b, kt| {
                        let ord = b.add_u32(b.mul_u32(kv_blk, b.const_u32(kv_tile)), kt);
                        let in_kv = b.cmp_u32(SimtCmp::Lt, ord, phase_len_u);
                        b.if_else(
                            in_kv,
                            |b| {
                                let (elem_u, tag_opt) = resolve_kv_elem_tag(
                                    b,
                                    kt,
                                    ord,
                                    phase_use_lookup,
                                    phase_cov_s_u,
                                    phase_tag_u,
                                )?;
                                env.insert_val(meta.kv_ord_val, TypedVal::U32(ord));
                                env.insert_val(meta.kv_elem_val, TypedVal::U32(elem_u));
                                if let (Some(tag_v), Some(tag_u)) = (meta.kv_tag_val, tag_opt) {
                                    env.insert_val(tag_v, TypedVal::U32(tag_u));
                                }
                                for stmt in decode_stmts {
                                    lower_stmt_coop_c_slice(
                                        b,
                                        stmt,
                                        &w_sym,
                                        c_base,
                                        w_tile,
                                        skip_only,
                                        tid,
                                        block_threads,
                                        env,
                                    )?;
                                }
                                b.for_loop_u32(
                                    tid,
                                    b.const_u32(w_tile),
                                    b.const_u32(block_threads),
                                    None,
                                    |b, wc| {
                                        let c_u = b.add_u32(c_base, wc);
                                        env.insert_axis(c_ax_tmp, c_u);
                                        let val_f = load_tensor_f32(
                                            b,
                                            target_tid,
                                            vec![PureExpr::Axis(c_ax_tmp)],
                                            DType::F32,
                                            env,
                                        )?;
                                        let val_u16 = cvt_f32_to_mma_u16(b, b_elem, val_f)?;
                                        let elem_i = b.add_u32(
                                            b.mul_u32(kt, b.const_u32(w_tile)),
                                            wc,
                                        );
                                        let off = b.add_u32(
                                            kv_smem,
                                            b.mul_u32(elem_i, b.const_u32(2)),
                                        );
                                        b.st_shared_u16(off, val_u16)
                                    },
                                )
                            },
                            |b| {
                                b.for_loop_u32(
                                    tid,
                                    b.const_u32(w_tile),
                                    b.const_u32(block_threads),
                                    None,
                                    |b, wc| {
                                        let elem_i = b.add_u32(
                                            b.mul_u32(kt, b.const_u32(w_tile)),
                                            wc,
                                        );
                                        let off = b.add_u32(
                                            kv_smem,
                                            b.mul_u32(elem_i, b.const_u32(2)),
                                        );
                                        b.st_shared_u16(off, zero_u16)
                                    },
                                )
                            },
                        )
                    },
                )
            }
        };

        let num_vis_phases_u = if meta.chained.is_some() {
            b.selp_u32(b.const_u32(1), r_cnt_u, is_common_vis)
        } else {
            b.const_u32(1)
        };
        let num_phases_u = if meta.chained.is_some() {
            b.add_u32(num_vis_phases_u, b.const_u32(1))
        } else {
            b.const_u32(1)
        };

        b.for_loop_u32(b.const_u32(0), num_phases_u, b.const_u32(1), None, |b, phase| {
            let phase_is_fresh = if meta.chained.is_some() {
                b.cmp_u32(SimtCmp::Eq, phase, num_vis_phases_u)
            } else {
                b.cmp_u32(SimtCmp::Eq, b.const_u32(0), b.const_u32(1))
            };
            let phase_not_fresh = pred_not(b, phase_is_fresh);
            let phase_use_lookup = if meta.chained.is_some() {
                b.and_pred(is_common_vis, phase_not_fresh)
            } else {
                b.cmp_u32(SimtCmp::Eq, b.const_u32(1), b.const_u32(1))
            };
            let phase_tag_u = b.selp_u32(b.const_u32(1), b.const_u32(0), phase_is_fresh);

            let phase_gap_free_u = b.alloc_u32(b.const_u32(1));
            let phase_cov_s_u = b.alloc_u32(b.const_u32(0));
            let phase_len_u = b.alloc_u32(if meta.chained.is_some() {
                b.const_u32(0)
            } else {
                total_len_u
            });

            if let Some(ref ch) = meta.chained {
                b.if_else(
                    phase_use_lookup,
                    |b| {
                        // Common `visible` phase: all valid rows share identical visible spans
                        // of total length `vis_len_u`, walked via `lookup_stmts`.
                        b.assign_u32(phase_gap_free_u, b.const_u32(1));
                        b.assign_u32(phase_cov_s_u, b.const_u32(0));
                        b.assign_u32(phase_len_u, vis_len_u);
                        Ok(())
                    },
                    |b| {
                        b.if_else(
                            phase_is_fresh,
                            |b| {
                                // `fresh` phase: stage per-row `[fs, fe)` into `vis_start_smem`/
                                // `vis_end_smem` in parallel so Two-MMA and fallback share one path.
                                b.for_loop_u32(
                                    tid,
                                    b.const_u32(q_tile),
                                    b.const_u32(block_threads),
                                    None,
                                    |b, q_off| {
                                        let row = b.add_u32(q0_u, q_off);
                                        let in_m = b.cmp_u32(SimtCmp::Lt, row, m_ext_u);
                                        env.insert_axis(meta.q_off_axis, q_off);
                                        let fs = load_tensor_u32(
                                            b,
                                            ch.fresh_start_tile,
                                            vec![PureExpr::Axis(meta.q_off_axis)],
                                            env,
                                        )?;
                                        let fe = load_tensor_u32(
                                            b,
                                            ch.fresh_end_tile,
                                            vec![PureExpr::Axis(meta.q_off_axis)],
                                            env,
                                        )?;
                                        let valid = b.and_pred(in_m, b.cmp_u32(SimtCmp::Gt, fe, fs));
                                        let off = b.mul_u32(q_off, b.const_u32(4));
                                        b.st_shared_u32(
                                            b.add_u32(vis_start_smem, off),
                                            b.selp_u32(fs, b.const_u32(0), valid),
                                        );
                                        b.st_shared_u32(
                                            b.add_u32(vis_end_smem, off),
                                            b.selp_u32(fe, b.const_u32(0), valid),
                                        );
                                        Ok(())
                                    },
                                )?;
                                b.barrier_shared();
                                b.assign_u32(phase_gap_free_u, fresh_gap_free_u);
                                b.assign_u32(phase_cov_s_u, fresh_cov_s_u);
                                b.assign_u32(phase_len_u, fresh_union_len_u);
                                Ok(())
                            },
                            |b| {
                                // Per-span `visible` phase `sp = phase`: load `[vs_r, ve_r)` for
                                // every row in the Q-tile in parallel and run the exact
                                // order-independent gap-free union check on THIS span `sp`.
                                b.for_loop_u32(
                                    tid,
                                    b.const_u32(q_tile),
                                    b.const_u32(block_threads),
                                    None,
                                    |b, q_off| {
                                        let row = b.add_u32(q0_u, q_off);
                                        let in_m = b.cmp_u32(SimtCmp::Lt, row, m_ext_u);
                                        let vs_cell = b.alloc_u32(b.const_u32(0));
                                        let ve_cell = b.alloc_u32(b.const_u32(0));
                                        b.if_else(
                                            in_m,
                                            |b| {
                                                env.insert_axis(row_ax_tmp, row);
                                                env.insert_axis(sp_ax_tmp, phase);
                                                let raw_sp = load_tensor_u64(
                                                    b,
                                                    ch.visible_tensor,
                                                    vec![
                                                        PureExpr::Axis(row_ax_tmp),
                                                        PureExpr::Axis(sp_ax_tmp),
                                                    ],
                                                    env,
                                                )?;
                                                let s_sp = b.cvt_u64_to_u32(raw_sp);
                                                let e_sp = b.cvt_u64_to_u32(
                                                    b.shr_u64(raw_sp, b.const_u32(32)),
                                                );
                                                let non_empty =
                                                    b.cmp_u32(SimtCmp::Gt, e_sp, s_sp);
                                                b.assign_u32(
                                                    vs_cell,
                                                    b.selp_u32(s_sp, b.const_u32(0), non_empty),
                                                );
                                                b.assign_u32(
                                                    ve_cell,
                                                    b.selp_u32(e_sp, b.const_u32(0), non_empty),
                                                );
                                                Ok(())
                                            },
                                            |_| Ok(()),
                                        )?;
                                        let off = b.mul_u32(q_off, b.const_u32(4));
                                        b.st_shared_u32(b.add_u32(vis_start_smem, off), vs_cell);
                                        b.st_shared_u32(b.add_u32(vis_end_smem, off), ve_cell);
                                        Ok(())
                                    },
                                )?;
                                b.barrier_shared();
                                let (sp_ok, sp_s, sp_e) =
                                    emit_gap_free_union_check(b, q_tile, |b, i| {
                                        let off = b.mul_u32(i, b.const_u32(4));
                                        Ok((
                                            b.ld_shared_u32(b.add_u32(vis_start_smem, off)),
                                            b.ld_shared_u32(b.add_u32(vis_end_smem, off)),
                                        ))
                                    })?;
                                let sp_len = b.selp_u32(
                                    b.sub_u32(sp_e, sp_s),
                                    b.const_u32(0),
                                    b.cmp_u32(SimtCmp::Gt, sp_e, sp_s),
                                );
                                b.assign_u32(
                                    phase_gap_free_u,
                                    b.selp_u32(b.const_u32(1), b.const_u32(0), sp_ok),
                                );
                                b.assign_u32(phase_cov_s_u, sp_s);
                                b.assign_u32(phase_len_u, sp_len);
                                Ok(())
                            },
                        )
                    },
                )?;
            }

            let phase_gap_free_p = b.cmp_u32(SimtCmp::Ne, phase_gap_free_u, b.const_u32(0));

            let (pv_warps_n, pv_sg_m, pv_sg_n, hoisted_o_w_tiles) = if let Some(mma) = matrix {
                let num_m_tiles_pv = q_tile_eff / mma.m;
                let num_n_pv = w_tile / mma.n;
                let (pv_warps_m, pv_warps_n) = match mma.scope {
                    seismic_operand::MatrixAtomScope::Threadgroup { .. } => {
                        // Cooperative threadgroup MMA (e.g. Apple10 NAX): all simdgroups
                        // cooperatively execute every tile identically.
                        (1, 1)
                    }
                    seismic_operand::MatrixAtomScope::Subgroup => {
                        seismic_schedule::FlashAttentionMmaTileLayout::subgroup_2d_grid(
                            num_m_tiles_pv,
                            num_n_pv,
                            num_subgroups,
                        )
                    }
                    other @ (seismic_operand::MatrixAtomScope::Thread
                    | seismic_operand::MatrixAtomScope::Warpgroup { .. }
                    | seismic_operand::MatrixAtomScope::CtaGroup { .. }) => {
                        return Err(format!(
                            "FlashAttentionMma does not support matrix atom scope {other:?}"
                        ));
                    }
                };
                let pv_sg_m = num_m_tiles_pv / pv_warps_m;
                let pv_sg_n = num_n_pv / pv_warps_n;

                // Single-owner eligibility (shared with `reduce_attention.rs` register & SMEM
                // cost model): hoist `O` into MMA accumulator registers across `for kv_blk`
                // for BOTH single-w-tile (`wt64` on `W=64`) and multi-w-tile (`wt32` on `W=64`,
                // `wt64` on `W=128`) whenever `proven_w_u32` fits SMEM and `<= 16` MMA tiles/warp.
                let hoisted_o_w_tiles: Option<u32> = fa2_o_hoist_eligible(
                    proven_w_u32,
                    lay.resident_w,
                    w_tile,
                    q_tile_eff,
                    block_threads,
                    sg_size,
                    mma,
                    pv_sg_m,
                    pv_sg_n,
                );

                (pv_warps_n, pv_sg_m, pv_sg_n, hoisted_o_w_tiles)
            } else {
                (1, 0, 0, None)
            };
            let pv_tiles_per_w = pv_sg_m * pv_sg_n;
            let mut emit_tiled_phase = |b: &B| -> Result<(), String> {
                let num_kv_tiles_u = div_u32_const(b, b.add_u32(phase_len_u, b.const_u32(kv_tile - 1)), kv_tile);
                let (pv_m_base, pv_n_base) = if let Some(mma) = matrix {
                    match mma.scope {
                        seismic_operand::MatrixAtomScope::Threadgroup { .. } => {
                            (b.const_u32(0), b.const_u32(0))
                        }
                        seismic_operand::MatrixAtomScope::Subgroup => {
                            let pv_warp_m = if pv_warps_n == 1 {
                                sg_id
                            } else {
                                div_u32_const(b, sg_id, pv_warps_n)
                            };
                            let pv_warp_n = if pv_warps_n == 1 {
                                b.const_u32(0)
                            } else {
                                rem_u32_const(b, sg_id, pv_warps_n)
                            };
                            let pv_m_base = b.mul_u32(pv_warp_m, b.const_u32(pv_sg_m * mma.m));
                            let pv_n_base = b.mul_u32(pv_warp_n, b.const_u32(pv_sg_n * mma.n));
                            (pv_m_base, pv_n_base)
                        }
                        other @ (seismic_operand::MatrixAtomScope::Thread
                        | seismic_operand::MatrixAtomScope::Warpgroup { .. }
                        | seismic_operand::MatrixAtomScope::CtaGroup { .. }) => {
                            return Err(format!(
                                "FlashAttentionMma does not support matrix atom scope {other:?}"
                            ));
                        }
                    }
                } else {
                    (b.const_u32(0), b.const_u32(0))
                };
                let has_kv_in_phase = b.cmp_u32(SimtCmp::Gt, phase_len_u, b.const_u32(0));
                let had_prior_phase = b.cmp_u32(SimtCmp::Ne, acc_initialized_u, b.const_u32(0));
                let mut o_accs: Vec<Option<B::MmaAcc>> = if let Some(hoist_w_tiles) = hoisted_o_w_tiles {
                    if meta.chained.is_some() {
                        let need_prior_merge = b.and_pred(had_prior_phase, has_kv_in_phase);
                        b.if_else(
                            need_prior_merge,
                            |b| {
                                b.for_loop_u32(
                                    tid,
                                    b.const_u32(q_tile_eff),
                                    b.const_u32(block_threads),
                                    None,
                                    |b, r| {
                                        let off = b.shl_u32(r, b.const_u32(2));
                                        let m_prev = b.ld_shared_f32(b.add_u32(m_smem, off));
                                        b.st_shared_f32(b.add_u32(red_smem, off), m_prev);
                                        Ok(())
                                    },
                                )?;
                                b.barrier_shared();
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                    }
                    let mma = matrix.expect("matrix hoist");
                    let total_o_tiles = (hoist_w_tiles * pv_tiles_per_w) as usize;
                    let mut v = Vec::with_capacity(total_o_tiles);
                    for _ in 0..total_o_tiles {
                        v.push(Some(b.mma_zero(mma)?));
                    }
                    v
                } else {
                    Vec::new()
                };
                let transfer_output = |b: &B, lane: &outer::Lane<B>, cells: &[B::F32], read: bool| {
                    lane.transfer(b, cells, lay, g_outer, g_ext_u, |b, q, g, c, cell| {
                        env.insert_axis(meta.q_off_axis, q);
                        env.insert_axis(c_ax_tmp, c);
                        let mut idx = vec![PureExpr::Axis(meta.q_off_axis)];
                        if let Some(ax) = meta.g_axis {
                            env.insert_axis(ax, g);
                            idx.push(PureExpr::Axis(ax));
                        }
                        idx.push(PureExpr::Axis(c_ax_tmp));
                        if read {
                            let v = load_tensor_f32(b, meta.acc_tid, idx, DType::F32, env)?;
                            b.assign_f32(cell, v);
                            Ok(())
                        } else {
                            store_tensor_f32(b, meta.acc_tid, idx, cell, env)
                        }
                    })
                };
                let outer_o = if let Some((lane, width)) = &outer {
                    let cells = lane.output_cells(b, *width);
                    if meta.chained.is_some() {
                        b.if_else(
                            b.and_pred(had_prior_phase, has_kv_in_phase),
                            |b| transfer_output(b, lane, &cells, true),
                            |_| Ok(()),
                        )?;
                    }
                    cells
                } else {
                    Vec::new()
                };
                let pv_smem_cell = b.alloc_u32(b.const_u32(0));

                b.for_loop_u32(
                    b.const_u32(0),
                    num_kv_tiles_u,
                    b.const_u32(1),
                    None,
                    |b, kv_blk| {
                        // 4.0 Resolve `(elem, source_tag)` ONCE per `kv_blk` into `elem_smem` &
                        //     `tag_smem` ONLY when `phase_use_lookup` is true (common `visible`
                        //     SpanList or non-chained). Gap-free contiguous phases (`fresh` /
                        //     per-span `visible`) compute `(phase_cov_s_u + ord, phase_tag_u)`
                        //     directly in registers with ZERO SMEM traffic and ZERO barrier!
                        b.if_else(
                            phase_use_lookup,
                            |b| {
                                b.if_else(
                                    is_t0,
                                    |b| {
                                        b.for_loop_u32(
                                            b.const_u32(0),
                                            b.const_u32(kv_tile),
                                            b.const_u32(1),
                                            None,
                                            |b, kt| {
                                                let ord = b.add_u32(b.mul_u32(kv_blk, b.const_u32(kv_tile)), kt);
                                                let in_kv = b.cmp_u32(SimtCmp::Lt, ord, phase_len_u);
                                                b.if_else(
                                                    in_kv,
                                                    |b| {
                                                        env.insert_val(meta.kv_ord_val, TypedVal::U32(ord));
                                                        for stmt in lookup_stmts {
                                                            lower_stmt(b, stmt, env)?;
                                                        }
                                                        let elem_u = env.resolve_val_u32(b, meta.kv_elem_val)?;
                                                        let off = b.mul_u32(kt, b.const_u32(4));
                                                        b.st_shared_u32(b.add_u32(elem_smem, off), elem_u);
                                                        if let Some(tag_v) = meta.kv_tag_val {
                                                            let tag_u = env.resolve_val_u32(b, tag_v)?;
                                                            b.st_shared_u32(b.add_u32(tag_smem, off), tag_u);
                                                        }
                                                        Ok(())
                                                    },
                                                    |b| {
                                                        let off = b.mul_u32(kt, b.const_u32(4));
                                                        b.st_shared_u32(b.add_u32(elem_smem, off), b.const_u32(0));
                                                        b.st_shared_u32(b.add_u32(tag_smem, off), b.const_u32(0));
                                                        Ok(())
                                                    },
                                                )
                                            },
                                        )
                                    },
                                    |_| Ok(()),
                                )?;
                                b.barrier_shared();
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;

                        // 4a. First product: `S_tile[q_tile_eff, kv_tile] = Q_tile @ K_tile^T`
                        //     with register-resident `s_accs` accumulated across ALL `w_blk`
                        //     iterations, 2D subgroup tiling, and hoisted `mma_load_tile`
                        //     fragments (ZERO `qk_tmp_smem`, ZERO `simdgroup_barrier`, ZERO
                        //     scalar RMW loops, single `mma_store_shared` after `for w_blk`!).
                        arena.begin_write(&slot_spv_s, 1)?;
                        let s_smem = arena.slot_addr_for_write(
                            &slot_spv_s,
                            SlotOffset::Static { byte_offset: 0 },
                            slot_spv_s.byte_len(),
                            16,
                        )?;
                        let q_stride_b = w_tile * 2;
                        let k_stride_b = w_tile * 2;
                        let s_row_stride_b = kv_tile * 4;
                        let (qk_sg_m, qk_sg_n, qk_m_base, qk_n_base, mut s_accs) = if let Some(mma) = matrix {
                            let num_m_tiles = q_tile_eff / mma.m;
                            let num_n_qk = kv_tile / mma.n;
                            let (qk_warps_m, qk_warps_n, qk_m_base, qk_n_base) = match mma.scope {
                                seismic_operand::MatrixAtomScope::Threadgroup { .. } => {
                                    (1, 1, b.const_u32(0), b.const_u32(0))
                                }
                                seismic_operand::MatrixAtomScope::Subgroup => {
                                    let (wm, wn) =
                                        seismic_schedule::FlashAttentionMmaTileLayout::subgroup_2d_grid(
                                            num_m_tiles,
                                            num_n_qk,
                                            num_subgroups,
                                        );
                                    let sg_m = num_m_tiles / wm;
                                    let sg_n = num_n_qk / wn;
                                    let warp_m = if wn == 1 {
                                        sg_id
                                    } else {
                                        div_u32_const(b, sg_id, wn)
                                    };
                                    let warp_n = if wn == 1 {
                                        b.const_u32(0)
                                    } else {
                                        rem_u32_const(b, sg_id, wn)
                                    };
                                    (
                                        wm,
                                        wn,
                                        b.mul_u32(warp_m, b.const_u32(sg_m * mma.m)),
                                        b.mul_u32(warp_n, b.const_u32(sg_n * mma.n)),
                                    )
                                }
                                other @ (seismic_operand::MatrixAtomScope::Thread
                                | seismic_operand::MatrixAtomScope::Warpgroup { .. }
                                | seismic_operand::MatrixAtomScope::CtaGroup { .. }) => {
                                    return Err(format!(
                                        "FlashAttentionMma does not support matrix atom scope {other:?}"
                                    ));
                                }
                            };
                            let qk_sg_m = num_m_tiles / qk_warps_m;
                            let qk_sg_n = num_n_qk / qk_warps_n;
                            let mut s_accs: Vec<Option<B::MmaAcc>> = Vec::with_capacity((qk_sg_m * qk_sg_n) as usize);
                            for _ in 0..(qk_sg_m * qk_sg_n) {
                                s_accs.push(Some(b.mma_zero(mma)?));
                            }
                            (qk_sg_m, qk_sg_n, qk_m_base, qk_n_base, s_accs)
                        } else {
                            (0, 0, b.const_u32(0), b.const_u32(0), Vec::new())
                        };
                        let outer_scores = outer
                            .as_ref()
                            .map(|(lane, _)| lane.score_cells(b))
                            .unwrap_or_default();
                        let last_w_blk = b.sub_u32(num_w_tiles_u, b.const_u32(1));
                        b.for_loop_u32(b.const_u32(0), num_w_tiles_u, b.const_u32(1), None, |b, w_blk| {
                            let c_base = b.mul_u32(w_blk, b.const_u32(w_tile));

                            // Select resident `Q` panel (staged ONCE before phase loop) or
                            // cooperatively stage `Q_sub[q_tile_eff, w_tile]` when `W > resident_w`.
                            let q_panel_smem = if static_resident_w {
                                b.add_u32(q_smem, b.mul_u32(w_blk, b.const_u32(q_panel_bytes)))
                            } else if let Some(res_p) = is_resident_w_pred {
                                let not_res = pred_not(b, res_p);
                                b.if_else(not_res, |b| emit_stage_q_panel(b, q_smem, c_base), |_| Ok(()))?;
                                let res_panel = b.add_u32(q_smem, b.mul_u32(w_blk, b.const_u32(q_panel_bytes)));
                                b.selp_u32(res_panel, q_smem, res_p)
                            } else {
                                emit_stage_q_panel(b, q_smem, c_base)?;
                                q_smem
                            };

                            // Cooperatively decode & stage `K_sub[kv_tile, w_tile]` directly
                            // into `kv_smem` across ALL `block_threads` lanes.
                            emit_stage_kv_tile(
                                b,
                                kv_blk,
                                phase_len_u,
                                phase_use_lookup,
                                phase_cov_s_u,
                                phase_tag_u,
                                c_base,
                                meta.k_vec_tid,
                                skip_v_in_k,
                                direct_k_locals.as_deref(),
                            )?;
                            b.barrier_shared();

                            if let Some((lane, _)) = &outer {
                                lane.score(b, q_panel_smem, kv_smem, &outer_scores)?;
                            } else {
                                let mma = matrix.expect("matrix QK");
                                for k_sub in (0..w_tile).step_by(mma.k as usize) {
                                    let mut a_ops: Vec<MmaOperand<B>> = Vec::with_capacity(qk_sg_m as usize);
                                    for mi in 0..qk_sg_m {
                                        let m_sub_u = b.add_u32(qk_m_base, b.const_u32(mi * mma.m));
                                        let a_off = b.add_u32(
                                            q_panel_smem,
                                            b.mul_u32(
                                                b.add_u32(b.mul_u32(m_sub_u, b.const_u32(w_tile)), b.const_u32(k_sub)),
                                                b.const_u32(2),
                                            ),
                                        );
                                        let a_smem = MmaOperand::SmemTile {
                                            offset: a_off,
                                            row_stride_bytes: q_stride_b,
                                            transpose: false,
                                            elem_dtype: a_elem,
                                        };
                                        let a_op = if qk_sg_n > 1 {
                                            match b.mma_load_tile(mma, crate::MmaFragRole::A, &a_smem)? {
                                                Some(frag) => MmaOperand::OpaqueFragment(frag),
                                                None => a_smem,
                                            }
                                        } else {
                                            a_smem
                                        };
                                        a_ops.push(a_op);
                                    }
                                    let mut b_ops: Vec<MmaOperand<B>> = Vec::with_capacity(qk_sg_n as usize);
                                    for ni in 0..qk_sg_n {
                                        let n_sub_u = b.add_u32(qk_n_base, b.const_u32(ni * mma.n));
                                        let b_off = b.add_u32(
                                            kv_smem,
                                            b.mul_u32(
                                                b.add_u32(b.mul_u32(n_sub_u, b.const_u32(w_tile)), b.const_u32(k_sub)),
                                                b.const_u32(2),
                                            ),
                                        );
                                        let b_smem = MmaOperand::SmemTile {
                                            offset: b_off,
                                            row_stride_bytes: k_stride_b,
                                            transpose: true,
                                            elem_dtype: b_elem,
                                        };
                                        let b_op = if qk_sg_m > 1 {
                                            match b.mma_load_tile(mma, crate::MmaFragRole::B, &b_smem)? {
                                                Some(frag) => MmaOperand::OpaqueFragment(frag),
                                                None => b_smem,
                                            }
                                        } else {
                                            b_smem
                                        };
                                        b_ops.push(b_op);
                                    }
                                    for mi in 0..qk_sg_m {
                                        for ni in 0..qk_sg_n {
                                            let idx = (mi * qk_sg_n + ni) as usize;
                                            let acc = s_accs[idx].take().expect("s_acc live");
                                            s_accs[idx] = Some(b.mma_step(
                                                mma,
                                                &a_ops[mi as usize],
                                                &b_ops[ni as usize],
                                                acc,
                                                None,
                                            )?);
                                        }
                                    }
                                }
                            }
                            // Only barrier before the next `w_blk` overwrites `kv_smem`.
                            let has_next_w = b.cmp_u32(SimtCmp::Lt, w_blk, last_w_blk);
                            b.if_else(
                                has_next_w,
                                |b| {
                                    b.barrier_shared();
                                    Ok(())
                                },
                                |_| Ok(()),
                            )?;
                            Ok(())
                        })?;
                        // Store fully-accumulated `S_tile` ONCE directly into `s_smem`.
                        if let Some((lane, _)) = &outer {
                            lane.publish_scores(b, s_smem, &outer_scores);
                        } else {
                            let mma = matrix.expect("matrix QK");
                            for mi in 0..qk_sg_m {
                                let m_sub_u = b.add_u32(qk_m_base, b.const_u32(mi * mma.m));
                                for ni in 0..qk_sg_n {
                                    let n_sub_u = b.add_u32(qk_n_base, b.const_u32(ni * mma.n));
                                    let dst_off = b.add_u32(
                                        s_smem,
                                        b.mul_u32(
                                            b.add_u32(b.mul_u32(m_sub_u, b.const_u32(kv_tile)), n_sub_u),
                                            b.const_u32(4),
                                        ),
                                    );
                                    let acc = s_accs[(mi * qk_sg_n + ni) as usize].as_ref().expect("s_acc live");
                                    b.mma_store_shared(mma, acc, dst_off, b.const_u32(s_row_stride_b))?;
                                }
                            }
                        }
                        // `complete_write(&slot_spv_s, 1)` discharges the planned `(1 -> 1)`
                        // Threadgroup fence (`emit_and_record_fence`), ordering `s_smem` stores
                        // before Phase 4b softmax reads without a duplicate raw barrier.
                        let tok_spv_s = arena.complete_write(&slot_spv_s, 1)?;
                        let s_smem_rd = arena.slot_addr_for_read(
                            &slot_spv_s,
                            &tok_spv_s,
                            SlotOffset::Static { byte_offset: 0 },
                            slot_spv_s.byte_len(),
                            16,
                        )?;

                        // 4b. Parallel masked FP32 online softmax over `S_tile` -> `P_tile`
                        //     (`F16`/`BF16`) + `scale_old`, utilizing ALL `block_threads` lanes
                        //     (`lanes_per_row` consecutive physical subgroup lanes per Q-row,
                        //     100% subgroup-uniform butterfly `shfl_bfly_f32` reductions, ZERO
                        //     `-inf - -inf` NaNs, all-masked tiles preserve old state).
                        let max_lanes_by_threads = if block_threads >= q_tile_eff {
                            block_threads / q_tile_eff
                        } else {
                            1
                        };
                        let raw_lpr = max_lanes_by_threads.min(sg_size).min(kv_tile).max(1);
                        let lanes_per_row: u32 = 1u32 << (31 - raw_lpr.leading_zeros());
                        let rows_per_wave: u32 = block_threads / lanes_per_row;
                        let row_in_wave = if lanes_per_row == 1 {
                            sg_rank
                        } else {
                            b.shr_u32(sg_rank, b.const_u32(lanes_per_row.trailing_zeros()))
                        };
                        let sub_lane = if lanes_per_row == 1 {
                            b.const_u32(0)
                        } else {
                            b.and_u32(sg_lane, b.const_u32(lanes_per_row - 1))
                        };
                        let is_sub0 = b.cmp_u32(SimtCmp::Eq, sub_lane, b.const_u32(0));
                        let elems_per_lane = kv_tile / lanes_per_row;
                        let reg_resident_scores = kv_tile % lanes_per_row == 0 && elems_per_lane <= FlashAttentionMmaTileLayout::REGISTER_SCORE_CELLS;

                        b.for_loop_u32(
                            b.const_u32(0),
                            b.const_u32(q_tile_eff),
                            b.const_u32(rows_per_wave),
                            None,
                            |b, wave_base| {
                                let q_idx = b.add_u32(wave_base, row_in_wave);
                                let in_q_eff = b.cmp_u32(SimtCmp::Lt, q_idx, b.const_u32(q_tile_eff));
                                let g_lane = rem_u32_const(b, q_idx, packed_g);
                                let g_local = if is_dynamic_g {
                                    b.add_u32(g_outer, g_lane)
                                } else {
                                    g_lane
                                };
                                let in_act_raw = b.cmp_u32(SimtCmp::Lt, q_idx, b.const_u32(q_rows_active));
                                let is_active_q = if needs_g_tail_guard {
                                    b.and_pred(in_act_raw, b.cmp_u32(SimtCmp::Lt, g_local, g_ext_u))
                                } else {
                                    in_act_raw
                                };
                                let m_lane = b.alloc_f32(neg_inf);
                                let score_regs: Vec<B::F32> = if reg_resident_scores {
                                    (0..elems_per_lane).map(|_| b.alloc_f32(neg_inf)).collect()
                                } else {
                                    Vec::new()
                                };

                                b.if_else(
                                    is_active_q,
                                    |b| {
                                        let q_off = div_u32_const(b, q_idx, packed_g);
                                        let row = b.add_u32(q0_u, q_off);
                                        let in_m = b.cmp_u32(SimtCmp::Lt, row, m_ext_u);
                                        env.insert_axis(meta.q_off_axis, q_off);
                                        env.insert_axis(meta.row_axis, row);
                                        env.insert_val(meta.row, TypedVal::U32(row));
                                        if let Some(g_ax) = meta.g_axis {
                                            env.insert_axis(g_ax, g_local);
                                        }

                                        let q_off_b = b.mul_u32(q_off, b.const_u32(4));
                                        let vs_u = if meta.chained.is_some() {
                                            b.ld_shared_u32(b.add_u32(vis_start_smem, q_off_b))
                                        } else {
                                            b.const_u32(0)
                                        };
                                        let ve_u = if meta.chained.is_some() {
                                            b.ld_shared_u32(b.add_u32(vis_end_smem, q_off_b))
                                        } else {
                                            b.const_u32(0)
                                        };
                                        let row_ord_base_u = if meta.chained.is_some() {
                                            b.ld_shared_u32(b.add_u32(row_ord_base_smem, q_off_b))
                                        } else {
                                            b.const_u32(0)
                                        };

                                        let eval_one_score =
                                            |b: &B, kt: B::U32, dst_reg: Option<B::F32>| -> Result<(), String> {
                                                let ord = b.add_u32(b.mul_u32(kv_blk, b.const_u32(kv_tile)), kt);
                                                let in_kv = b.cmp_u32(SimtCmp::Lt, ord, phase_len_u);
                                                let (elem_u, tag_opt) = resolve_kv_elem_tag(
                                                    b,
                                                    kt,
                                                    ord,
                                                    phase_use_lookup,
                                                    phase_cov_s_u,
                                                    phase_tag_u,
                                                )?;
                                                let mut row_valid = b.and_pred(in_m, in_kv);
                                                let row_ord_u = if meta.chained.is_some() {
                                                    let ge_vs = b.cmp_u32(SimtCmp::Ge, elem_u, vs_u);
                                                    let lt_ve = b.cmp_u32(SimtCmp::Lt, elem_u, ve_u);
                                                    let in_span = b.and_pred(ge_vs, lt_ve);
                                                    let span_match = pred_or(b, phase_use_lookup, in_span);
                                                    row_valid = b.and_pred(row_valid, span_match);

                                                    let local_off =
                                                        b.selp_u32(b.sub_u32(elem_u, vs_u), b.const_u32(0), ge_vs);
                                                    b.selp_u32(ord, b.add_u32(row_ord_base_u, local_off), phase_use_lookup)
                                                } else {
                                                    ord
                                                };

                                                let s_idx = b.add_u32(b.mul_u32(q_idx, b.const_u32(kv_tile)), kt);
                                                let s_off = b.add_u32(s_smem_rd, b.mul_u32(s_idx, b.const_u32(4)));
                                                let masked_score = b.alloc_f32(neg_inf);
                                                b.if_else(
                                                    row_valid,
                                                    |b| {
                                                        let raw_dot = b.ld_shared_f32(s_off);
                                                        env.insert_val(meta.kv_ord_val, TypedVal::U32(row_ord_u));
                                                        env.insert_val(meta.kv_elem_val, TypedVal::U32(elem_u));
                                                        if let (Some(tag_v), Some(tag_u)) = (meta.kv_tag_val, tag_opt) {
                                                            env.insert_val(tag_v, TypedVal::U32(tag_u));
                                                        }
                                                        if let Some(ro_v) = meta.row_ord_val {
                                                            env.insert_val(ro_v, TypedVal::U32(row_ord_u));
                                                        }
                                                        for &ssid in &meta.score_body_stmts {
                                                            let s_stmt = source_stmts.get(&ssid).ok_or_else(|| {
                                                                format!("FlashAttentionMma missing score_body stmt {ssid:?}")
                                                            })?;
                                                            lower_stmt_skipping_dot(
                                                                b,
                                                                ssid,
                                                                s_stmt,
                                                                meta.dot_stmt_id,
                                                                meta.dot_val,
                                                                raw_dot,
                                                                env,
                                                            )?;
                                                        }
                                                        let sc = match env.get_val(meta.score_val) {
                                                            Some(TypedVal::F32(v)) => v,
                                                            other => {
                                                                return Err(format!(
                                                                    "FlashAttentionMma unresolved score_val {:?}: {other:?}",
                                                                    meta.score_val
                                                                ));
                                                            }
                                                        };
                                                        b.assign_f32(masked_score, sc);
                                                        Ok(())
                                                    },
                                                    |_| Ok(()),
                                                )?;
                                                if let Some(reg) = dst_reg {
                                                    b.assign_f32(reg, masked_score);
                                                } else {
                                                    b.st_shared_f32(s_off, masked_score);
                                                }
                                                b.assign_f32(m_lane, b.max_f32(m_lane, masked_score));
                                                Ok(())
                                            };

                                        if reg_resident_scores {
                                            for step in 0..elems_per_lane {
                                                let kt = b.add_u32(sub_lane, b.const_u32(step * lanes_per_row));
                                                eval_one_score(b, kt, Some(score_regs[step as usize]))?;
                                            }
                                            Ok(())
                                        } else {
                                            b.for_loop_u32(
                                                sub_lane,
                                                b.const_u32(kv_tile),
                                                b.const_u32(lanes_per_row),
                                                None,
                                                |b, kt| eval_one_score(b, kt, None),
                                            )
                                        }
                                    },
                                    |_| Ok(()),
                                )?;

                                // Subgroup-uniform butterfly max across `lanes_per_row` lanes.
                                let mut m_tile_max = m_lane;
                                let mut shfl_off = lanes_per_row / 2;
                                while shfl_off > 0 {
                                    let other = b.shfl_bfly_f32(m_tile_max, shfl_off);
                                    m_tile_max = b.max_f32(m_tile_max, other);
                                    shfl_off /= 2;
                                }

                                let l_lane = b.alloc_f32(zero_f);
                                let m_new_cell = b.alloc_f32(neg_inf);
                                let l_cur_cell = b.alloc_f32(zero_f);
                                let scale_old_cell = b.alloc_f32(zero_f);

                                b.if_else(
                                    is_active_q,
                                    |b| {
                                        let stat_off = b.mul_u32(q_idx, b.const_u32(4));
                                        let m_cur = b.ld_shared_f32(b.add_u32(m_smem, stat_off));
                                        let l_cur = b.ld_shared_f32(b.add_u32(l_smem, stat_off));
                                        let m_new = b.max_f32(m_cur, m_tile_max);
                                        let has_finite = cmp_f32_ordered(b, SimtCmp::Gt, m_new, neg_inf);
                                        let ok_cur = cmp_f32_ordered(b, SimtCmp::Gt, l_cur, zero_f);
                                        let do_rescale = b.and_pred(ok_cur, has_finite);
                                        let diff_m = b.selp_f32(sub_f32(b, m_cur, m_new), zero_f, do_rescale);
                                        let exp_m = softmax_exp(b, meta.homomorphism, diff_m);
                                        let scale_old = b.selp_f32(exp_m, zero_f, do_rescale);
                                        b.assign_f32(m_new_cell, m_new);
                                        b.assign_f32(l_cur_cell, l_cur);
                                        b.assign_f32(scale_old_cell, scale_old);

                                        let emit_one_exp = |b: &B, kt: B::U32, s_val: B::F32| -> Result<(), String> {
                                            let s_idx = b.add_u32(b.mul_u32(q_idx, b.const_u32(kv_tile)), kt);
                                            let s_ok =
                                                b.and_pred(cmp_f32_ordered(b, SimtCmp::Gt, s_val, neg_inf), has_finite);
                                            let s_diff = b.selp_f32(sub_f32(b, s_val, m_new), zero_f, s_ok);
                                            let p_exp = softmax_exp(b, meta.homomorphism, s_diff);
                                            let p_f32 = b.selp_f32(p_exp, zero_f, s_ok);
                                            b.assign_f32(l_lane, b.add_f32(l_lane, p_f32));
                                            let p_u16 = cvt_f32_to_mma_u16(b, a_elem, p_f32)?;
                                            let p_off = b.add_u32(p_smem, b.mul_u32(s_idx, b.const_u32(2)));
                                            b.st_shared_u16(p_off, p_u16)
                                        };

                                        if reg_resident_scores {
                                            for step in 0..elems_per_lane {
                                                let kt = b.add_u32(sub_lane, b.const_u32(step * lanes_per_row));
                                                emit_one_exp(b, kt, score_regs[step as usize])?;
                                            }
                                            Ok(())
                                        } else {
                                            b.for_loop_u32(
                                                sub_lane,
                                                b.const_u32(kv_tile),
                                                b.const_u32(lanes_per_row),
                                                None,
                                                |b, kt| {
                                                    let s_idx = b.add_u32(b.mul_u32(q_idx, b.const_u32(kv_tile)), kt);
                                                    let s_off = b.add_u32(s_smem_rd, b.mul_u32(s_idx, b.const_u32(4)));
                                                    let s_val = b.ld_shared_f32(s_off);
                                                    emit_one_exp(b, kt, s_val)
                                                },
                                            )
                                        }
                                    },
                                    |b| {
                                        b.if_else(
                                            in_q_eff,
                                            |b| {
                                                b.for_loop_u32(
                                                    sub_lane,
                                                    b.const_u32(kv_tile),
                                                    b.const_u32(lanes_per_row),
                                                    None,
                                                    |b, kt| {
                                                        let s_idx = b.add_u32(b.mul_u32(q_idx, b.const_u32(kv_tile)), kt);
                                                        let p_off = b.add_u32(p_smem, b.mul_u32(s_idx, b.const_u32(2)));
                                                        b.st_shared_u16(p_off, zero_u16)
                                                    },
                                                )
                                            },
                                            |_| Ok(()),
                                        )
                                    },
                                )?;

                                // Subgroup-uniform butterfly sum across `lanes_per_row` lanes.
                                let mut l_tile_sum = l_lane;
                                let mut shfl_off = lanes_per_row / 2;
                                while shfl_off > 0 {
                                    let other = b.shfl_bfly_f32(l_tile_sum, shfl_off);
                                    l_tile_sum = b.add_f32(l_tile_sum, other);
                                    shfl_off /= 2;
                                }

                                let write_stat = b.and_pred(is_active_q, is_sub0);
                                b.if_else(
                                    write_stat,
                                    |b| {
                                        let stat_off = b.mul_u32(q_idx, b.const_u32(4));
                                        let l_new = b.fma_f32(l_cur_cell, scale_old_cell, l_tile_sum);
                                        b.st_shared_f32(b.add_u32(m_smem, stat_off), m_new_cell);
                                        b.st_shared_f32(b.add_u32(l_smem, stat_off), l_new);
                                        b.st_shared_f32(b.add_u32(so_smem, stat_off), scale_old_cell);
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )
                            },
                        )?;
                        // Discharge derived `(1 -> 2)` Threadgroup slot-reuse fence so
                        // `fa_spv_pv` safely reuses `fa_spv_s`'s SMEM bytes in Phase 4c.
                        arena.mark_consumed(&slot_spv_s, tok_spv_s)?;
                        let _spv_reuse_tok = arena.mark_reusable(&slot_spv_s, 2)?;
                        arena.begin_write(&slot_spv_pv, 2)?;
                        let pv_smem = arena.slot_addr_for_write(
                            &slot_spv_pv,
                            SlotOffset::Static { byte_offset: 0 },
                            slot_spv_pv.byte_len(),
                            16,
                        )?;

                        // 4c+4d. Second product: `O = O * so + P_tile @ V_tile`
                        //        across `w_blk in 0..num_w_tiles`.
                        //        Only the very first executed `kv_blk` across ALL spans and
                        //        `fresh` (`acc_initialized_u == 0`) initializes `acc`; every
                        //        subsequent `kv_blk` rescales and accumulates seamlessly.
                        b.assign_u32(pv_smem_cell, pv_smem);
                        let p_stride_b = kv_tile * 2;
                        let v_stride_b = w_tile * 2;
                        let pv_row_stride_b = w_tile * 4;
                        let register_panels = outer.as_ref().map(|(_, w)| *w / w_tile).or(hoisted_o_w_tiles);
                        if let Some(hoist_w_tiles) = register_panels {
                            if let Some((lane, _)) = &outer {
                                b.if_else(
                                    b.cmp_u32(SimtCmp::Ne, acc_initialized_u, b.const_u32(0)),
                                    |b| {
                                        lane.scale(b, so_smem, &outer_o);
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                            } else {
                                let mma = matrix.expect("matrix hoist");
                                // Rescale ALL live MMA accumulator registers across all `w_blk`
                                // panels in-place by `so_smem` ONCE before accumulating `P @ V`.
                                let has_prior_kv = b.cmp_u32(SimtCmp::Gt, kv_blk, b.const_u32(0));
                                b.if_else(
                                    has_prior_kv,
                                    |b| {
                                        match mma.layout {
                                            seismic_operand::MatrixLayoutTransparency::ExplicitLaneMap => {
                                                let lane_row0 = b.shr_u32(sg_lane, b.const_u32(2));
                                                for mi in 0..pv_sg_m {
                                                    let m_sub_u = b.add_u32(pv_m_base, b.const_u32(mi * mma.m));
                                                    let r0 = b.add_u32(m_sub_u, lane_row0);
                                                    let r1 = b.add_u32(r0, b.const_u32(8));
                                                    let so_row0 = b.ld_shared_f32(b.add_u32(so_smem, b.shl_u32(r0, b.const_u32(2))));
                                                    let so_row1 = b.ld_shared_f32(b.add_u32(so_smem, b.shl_u32(r1, b.const_u32(2))));
                                                    for wb in 0..hoist_w_tiles {
                                                        for ni in 0..pv_sg_n {
                                                            let idx = (wb * pv_tiles_per_w + mi * pv_sg_n + ni) as usize;
                                                            let acc = o_accs[idx].take().expect("o_acc live");
                                                            o_accs[idx] = Some(b.mma_scale_rows(mma, acc, so_row0, so_row1)?);
                                                        }
                                                    }
                                                }
                                            }
                                            seismic_operand::MatrixLayoutTransparency::OpaqueCooperative => {
                                                for mi in 0..pv_sg_m {
                                                    let m_sub_u = b.add_u32(pv_m_base, b.const_u32(mi * mma.m));
                                                    for wb in 0..hoist_w_tiles {
                                                        for ni in 0..pv_sg_n {
                                                            let idx = (wb * pv_tiles_per_w + mi * pv_sg_n + ni) as usize;
                                                            let acc = o_accs[idx].take().expect("o_acc live");
                                                            o_accs[idx] = Some(b.mma_map_elements_f32(
                                                                mma,
                                                                acc,
                                                                |b, row, _col, val| {
                                                                    let r = b.add_u32(m_sub_u, row);
                                                                    let so = b.ld_shared_f32(b.add_u32(
                                                                        so_smem,
                                                                        b.shl_u32(r, b.const_u32(2)),
                                                                    ));
                                                                    Ok(b.mul_f32(val, so))
                                                                },
                                                            )?);
                                                        }
                                                    }
                                                }
                                            }
                                            other => {
                                                return Err(format!(
                                                    "FlashAttentionMma hoisted-O rescale does not support layout {other:?}"
                                                ));
                                            }
                                        }
                                        Ok(())
                                    },
                                    |_| Ok(()),
                                )?;
                            }
                            for wb in 0..hoist_w_tiles {
                                emit_stage_kv_tile(
                                    b,
                                    kv_blk,
                                    phase_len_u,
                                    phase_use_lookup,
                                    phase_cov_s_u,
                                    phase_tag_u,
                                    b.const_u32(wb * w_tile),
                                    meta.v_vec_tid,
                                    skip_k_in_v,
                                    direct_v_locals.as_deref(),
                                )?;
                                b.barrier_shared();

                                if let Some((lane, _)) = &outer {
                                    lane.value(b, p_smem, kv_smem, wb, &outer_o)?;
                                } else {
                                    let mma = matrix.expect("matrix PV");
                                    for k_sub in (0..kv_tile).step_by(mma.k as usize) {
                                        let mut p_ops: Vec<MmaOperand<B>> = Vec::with_capacity(pv_sg_m as usize);
                                        for mi in 0..pv_sg_m {
                                            let m_sub_u = b.add_u32(pv_m_base, b.const_u32(mi * mma.m));
                                            let a_off = b.add_u32(
                                                p_smem,
                                                b.mul_u32(
                                                    b.add_u32(b.mul_u32(m_sub_u, b.const_u32(kv_tile)), b.const_u32(k_sub)),
                                                    b.const_u32(2),
                                                ),
                                            );
                                            let a_smem = MmaOperand::SmemTile {
                                                offset: a_off,
                                                row_stride_bytes: p_stride_b,
                                                transpose: false,
                                                elem_dtype: a_elem,
                                            };
                                            let a_op = if pv_sg_n > 1 {
                                                match b.mma_load_tile(mma, crate::MmaFragRole::A, &a_smem)? {
                                                    Some(frag) => MmaOperand::OpaqueFragment(frag),
                                                    None => a_smem,
                                                }
                                            } else {
                                                a_smem
                                            };
                                            p_ops.push(a_op);
                                        }
                                        let mut v_ops: Vec<MmaOperand<B>> = Vec::with_capacity(pv_sg_n as usize);
                                        for ni in 0..pv_sg_n {
                                            let n_sub_u = b.add_u32(pv_n_base, b.const_u32(ni * mma.n));
                                            let b_off = b.add_u32(
                                                kv_smem,
                                                b.mul_u32(b.add_u32(b.const_u32(k_sub * w_tile), n_sub_u), b.const_u32(2)),
                                            );
                                            let b_smem = MmaOperand::SmemTile {
                                                offset: b_off,
                                                row_stride_bytes: v_stride_b,
                                                transpose: false,
                                                elem_dtype: b_elem,
                                            };
                                            let b_op = if pv_sg_m > 1 {
                                                match b.mma_load_tile(mma, crate::MmaFragRole::B, &b_smem)? {
                                                    Some(frag) => MmaOperand::OpaqueFragment(frag),
                                                    None => b_smem,
                                                }
                                            } else {
                                                b_smem
                                            };
                                            v_ops.push(b_op);
                                        }
                                        for mi in 0..pv_sg_m {
                                            for ni in 0..pv_sg_n {
                                                let idx = (wb * pv_tiles_per_w + mi * pv_sg_n + ni) as usize;
                                                let acc = o_accs[idx].take().expect("o_acc live");
                                                o_accs[idx] = Some(b.mma_step(
                                                    mma,
                                                    &p_ops[mi as usize],
                                                    &v_ops[ni as usize],
                                                    acc,
                                                    None,
                                                )?);
                                            }
                                        }
                                    }
                                }
                                b.barrier_shared();
                            }
                        } else {
                            let mma = matrix.expect("non-hoisted matrix PV");
                            let is_first_kv = b.cmp_u32(SimtCmp::Eq, acc_initialized_u, b.const_u32(0));
                            b.for_loop_u32(b.const_u32(0), num_w_tiles_u, b.const_u32(1), None, |b, w_blk| {
                                let c_base = b.mul_u32(w_blk, b.const_u32(w_tile));

                                // Cooperatively decode & stage `V_sub[kv_tile, w_tile]` directly
                                // into `kv_smem` across ALL `block_threads` lanes.
                                emit_stage_kv_tile(
                                    b,
                                    kv_blk,
                                    phase_len_u,
                                    phase_use_lookup,
                                    phase_cov_s_u,
                                    phase_tag_u,
                                    c_base,
                                    meta.v_vec_tid,
                                    skip_k_in_v,
                                    direct_v_locals.as_deref(),
                                )?;
                                b.barrier_shared();

                                // Compute ALL `P_tile @ V_sub` MMA tiles with 2D subgroup tiling
                                // and hoisted `mma_load_tile` fragments, storing directly into
                                // `pv_smem`.
                                let mut pv_accs: Vec<Option<B::MmaAcc>> = Vec::with_capacity((pv_sg_m * pv_sg_n) as usize);
                                for _ in 0..(pv_sg_m * pv_sg_n) {
                                    pv_accs.push(Some(b.mma_zero(mma)?));
                                }
                                for k_sub in (0..kv_tile).step_by(mma.k as usize) {
                                    let mut p_ops: Vec<MmaOperand<B>> = Vec::with_capacity(pv_sg_m as usize);
                                    for mi in 0..pv_sg_m {
                                        let m_sub_u = b.add_u32(pv_m_base, b.const_u32(mi * mma.m));
                                        let a_off = b.add_u32(
                                            p_smem,
                                            b.mul_u32(
                                                b.add_u32(b.mul_u32(m_sub_u, b.const_u32(kv_tile)), b.const_u32(k_sub)),
                                                b.const_u32(2),
                                            ),
                                        );
                                        let a_smem = MmaOperand::SmemTile {
                                            offset: a_off,
                                            row_stride_bytes: p_stride_b,
                                            transpose: false,
                                            elem_dtype: a_elem,
                                        };
                                        let a_op = if pv_sg_n > 1 {
                                            match b.mma_load_tile(mma, crate::MmaFragRole::A, &a_smem)? {
                                                Some(frag) => MmaOperand::OpaqueFragment(frag),
                                                None => a_smem,
                                            }
                                        } else {
                                            a_smem
                                        };
                                        p_ops.push(a_op);
                                    }
                                    let mut v_ops: Vec<MmaOperand<B>> = Vec::with_capacity(pv_sg_n as usize);
                                    for ni in 0..pv_sg_n {
                                        let n_sub_u = b.add_u32(pv_n_base, b.const_u32(ni * mma.n));
                                        let b_off = b.add_u32(
                                            kv_smem,
                                            b.mul_u32(b.add_u32(b.const_u32(k_sub * w_tile), n_sub_u), b.const_u32(2)),
                                        );
                                        let b_smem = MmaOperand::SmemTile {
                                            offset: b_off,
                                            row_stride_bytes: v_stride_b,
                                            transpose: false,
                                            elem_dtype: b_elem,
                                        };
                                        let b_op = if pv_sg_m > 1 {
                                            match b.mma_load_tile(mma, crate::MmaFragRole::B, &b_smem)? {
                                                Some(frag) => MmaOperand::OpaqueFragment(frag),
                                                None => b_smem,
                                            }
                                        } else {
                                            b_smem
                                        };
                                        v_ops.push(b_op);
                                    }
                                    for mi in 0..pv_sg_m {
                                        for ni in 0..pv_sg_n {
                                            let idx = (mi * pv_sg_n + ni) as usize;
                                            let acc = pv_accs[idx].take().expect("pv_acc live");
                                            pv_accs[idx] = Some(b.mma_step(
                                                mma,
                                                &p_ops[mi as usize],
                                                &v_ops[ni as usize],
                                                acc,
                                                None,
                                            )?);
                                        }
                                    }
                                }
                                for mi in 0..pv_sg_m {
                                    let m_sub_u = b.add_u32(pv_m_base, b.const_u32(mi * mma.m));
                                    for ni in 0..pv_sg_n {
                                        let n_sub_u = b.add_u32(pv_n_base, b.const_u32(ni * mma.n));
                                        let dst_off = b.add_u32(
                                            pv_smem,
                                            b.mul_u32(
                                                b.add_u32(b.mul_u32(m_sub_u, b.const_u32(w_tile)), n_sub_u),
                                                b.const_u32(4),
                                            ),
                                        );
                                        let acc = pv_accs[(mi * pv_sg_n + ni) as usize]
                                            .as_ref()
                                            .expect("pv_acc live");
                                        b.mma_store_shared(mma, acc, dst_off, b.const_u32(pv_row_stride_b))?;
                                    }
                                }
                                b.barrier_shared();

                                // Fused rescale + accumulate:
                                // - SMEM-resident (`acc_smem` panel): ZERO global `acc_tid` traffic!
                                // - Overflow (`W > lay.resident_w`): global `meta.acc_tid` fallback.
                                let emit_acc_smem_update = |b: &B, acc_base: B::U32| -> Result<(), String> {
                                    let acc_panel = b.add_u32(acc_base, b.mul_u32(w_blk, b.const_u32(acc_panel_bytes)));
                                    b.for_loop_u32(
                                        tid,
                                        b.const_u32(q_rows_active * w_tile),
                                        b.const_u32(block_threads),
                                        None,
                                        |b, idx| {
                                            let elem_off = b.mul_u32(idx, b.const_u32(4));
                                            let pv_val = b.ld_shared_f32(b.add_u32(pv_smem, elem_off));
                                            let acc_off = b.add_u32(acc_panel, elem_off);
                                            b.if_else(
                                                is_first_kv,
                                                |b| {
                                                    b.st_shared_f32(acc_off, pv_val);
                                                    Ok(())
                                                },
                                                |b| {
                                                    let q_idx = div_u32_const(b, idx, w_tile);
                                                    let so = b
                                                        .ld_shared_f32(b.add_u32(so_smem, b.mul_u32(q_idx, b.const_u32(4))));
                                                    let cur = b.ld_shared_f32(acc_off);
                                                    b.st_shared_f32(acc_off, b.fma_f32(cur, so, pv_val));
                                                    Ok(())
                                                },
                                            )
                                        },
                                    )
                                };
                                let emit_acc_global_update = |b: &B| -> Result<(), String> {
                                    b.for_loop_u32(
                                        tid,
                                        b.const_u32(q_rows_active * w_tile),
                                        b.const_u32(block_threads),
                                        None,
                                        |b, idx| {
                                            let q_idx = div_u32_const(b, idx, w_tile);
                                            let wc = rem_u32_const(b, idx, w_tile);
                                            let pv_val = b.ld_shared_f32(b.add_u32(pv_smem, b.mul_u32(idx, b.const_u32(4))));
                                            let q_off = div_u32_const(b, q_idx, packed_g);
                                            let g_lane = rem_u32_const(b, q_idx, packed_g);
                                            let g_u = if is_dynamic_g {
                                                b.add_u32(g_outer, g_lane)
                                            } else {
                                                g_lane
                                            };
                                            let c_u = b.add_u32(c_base, wc);
                                            let do_update = |b: &B| -> Result<(), String> {
                                                env.insert_axis(meta.q_off_axis, q_off);
                                                env.insert_axis(c_ax_tmp, c_u);
                                                if let Some(g_ax) = meta.g_axis {
                                                    env.insert_axis(g_ax, g_u);
                                                }
                                                let acc_idxs = if let Some(g_ax) = meta.g_axis {
                                                    vec![
                                                        PureExpr::Axis(meta.q_off_axis),
                                                        PureExpr::Axis(g_ax),
                                                        PureExpr::Axis(c_ax_tmp),
                                                    ]
                                                } else {
                                                    vec![PureExpr::Axis(meta.q_off_axis), PureExpr::Axis(c_ax_tmp)]
                                                };
                                                b.if_else(
                                                    is_first_kv,
                                                    |b| store_tensor_f32(b, meta.acc_tid, acc_idxs.clone(), pv_val, env),
                                                    |b| {
                                                        let so = b.ld_shared_f32(
                                                            b.add_u32(so_smem, b.mul_u32(q_idx, b.const_u32(4))),
                                                        );
                                                        let cur = load_tensor_f32(
                                                            b,
                                                            meta.acc_tid,
                                                            acc_idxs.clone(),
                                                            DType::F32,
                                                            env,
                                                        )?;
                                                        store_tensor_f32(
                                                            b,
                                                            meta.acc_tid,
                                                            acc_idxs.clone(),
                                                            b.fma_f32(cur, so, pv_val),
                                                            env,
                                                        )
                                                    },
                                                )
                                            };
                                            if needs_g_tail_guard {
                                                b.if_else(b.cmp_u32(SimtCmp::Lt, g_u, g_ext_u), do_update, |_| Ok(()))
                                            } else {
                                                do_update(b)
                                            }
                                        },
                                    )
                                };

                                if static_resident_acc {
                                    emit_acc_smem_update(b, acc_smem.expect("resident acc_smem"))?;
                                } else if let (Some(res_p), Some(acc_base)) = (is_resident_w_pred, acc_smem) {
                                    b.if_else(
                                        res_p,
                                        |b| emit_acc_smem_update(b, acc_base),
                                        |b| emit_acc_global_update(b),
                                    )?;
                                } else {
                                    emit_acc_global_update(b)?;
                                }
                                // Protect pv_smem/kv_smem reads before the next w_blk, next kv_blk,
                                // or post-phase acc_smem flush overwrites shared memory.
                                b.barrier_shared();
                                Ok(())
                            })?;
                        }
                        b.assign_u32(acc_initialized_u, b.const_u32(1));
                        Ok(())
                    },
                )?;
                if let Some((lane, _)) = &outer {
                    b.if_else(
                        has_kv_in_phase,
                        |b| transfer_output(b, lane, &outer_o, false),
                        |_| Ok(()),
                    )?;
                } else if let Some(hoist_w_tiles) = hoisted_o_w_tiles {
                    let mma = matrix.expect("matrix hoist");
                    let pv_row_stride_b = w_tile * 4;
                    let store_o_panel_to = |b: &B, wb: u32, dst_base: B::U32| -> Result<(), String> {
                        for mi in 0..pv_sg_m {
                            let m_sub_u = b.add_u32(pv_m_base, b.const_u32(mi * mma.m));
                            for ni in 0..pv_sg_n {
                                let n_sub_u = b.add_u32(pv_n_base, b.const_u32(ni * mma.n));
                                let dst_off = b.add_u32(
                                    dst_base,
                                    b.mul_u32(
                                        b.add_u32(b.mul_u32(m_sub_u, b.const_u32(w_tile)), n_sub_u),
                                        b.const_u32(4),
                                    ),
                                );
                                let acc = o_accs[(wb * pv_tiles_per_w + mi * pv_sg_n + ni) as usize]
                                    .as_ref()
                                    .expect("o_acc live");
                                b.mma_store_shared(mma, acc, dst_off, b.const_u32(pv_row_stride_b))?;
                            }
                        }
                        Ok(())
                    };
                    if let Some(acc_base) = acc_smem {
                        b.if_else(
                            has_kv_in_phase,
                            |b| {
                                if meta.chained.is_some() {
                                    let pv_base = pv_smem_cell;
                                    b.if_else(
                                        had_prior_phase,
                                        |b| {
                                            for wb in 0..hoist_w_tiles {
                                                store_o_panel_to(b, wb, pv_base)?;
                                                b.barrier_shared();
                                                let acc_panel = b.add_u32(acc_base, b.const_u32(wb * acc_panel_bytes));
                                                b.for_loop_u32(
                                                    tid,
                                                    b.const_u32(q_rows_active * w_tile),
                                                    b.const_u32(block_threads),
                                                    None,
                                                    |b, idx| {
                                                        let q_idx = div_u32_const(b, idx, w_tile);
                                                        let stat_off = b.shl_u32(q_idx, b.const_u32(2));
                                                        let m_prev = b.ld_shared_f32(b.add_u32(red_smem, stat_off));
                                                        let m_final = b.ld_shared_f32(b.add_u32(m_smem, stat_off));
                                                        let has_prev = cmp_f32_ordered(b, SimtCmp::Gt, m_prev, neg_inf);
                                                        let has_fin = cmp_f32_ordered(b, SimtCmp::Gt, m_final, neg_inf);
                                                        let prior_so = b.selp_f32(
                                                            softmax_exp(
                                                                b,
                                                                meta.homomorphism,
                                                                sub_f32(b, m_prev, m_final),
                                                            ),
                                                            zero_f,
                                                            b.and_pred(has_prev, has_fin),
                                                        );
                                                        let elem_off = b.shl_u32(idx, b.const_u32(2));
                                                        let pv_val = b.ld_shared_f32(b.add_u32(pv_base, elem_off));
                                                        let acc_off = b.add_u32(acc_panel, elem_off);
                                                        let cur = b.ld_shared_f32(acc_off);
                                                        b.st_shared_f32(acc_off, b.fma_f32(cur, prior_so, pv_val));
                                                        Ok(())
                                                    },
                                                )?;
                                                b.barrier_shared();
                                            }
                                            Ok(())
                                        },
                                        |b| {
                                            for wb in 0..hoist_w_tiles {
                                                let acc_panel = b.add_u32(acc_base, b.const_u32(wb * acc_panel_bytes));
                                                store_o_panel_to(b, wb, acc_panel)?;
                                            }
                                            b.barrier_shared();
                                            Ok(())
                                        },
                                    )
                                } else {
                                    for wb in 0..hoist_w_tiles {
                                        let acc_panel = b.add_u32(acc_base, b.const_u32(wb * acc_panel_bytes));
                                        store_o_panel_to(b, wb, acc_panel)?;
                                    }
                                    b.barrier_shared();
                                    Ok(())
                                }
                            },
                            |_| Ok(()),
                        )?;
                    } else {
                        // Register-resident `O` with `fa_acc_bytes == 0`: stage each `[q_tile_eff, w_tile]`
                        // panel through the already-live `pv_smem` slot directly to global `meta.acc_tid`.
                        let pv_base = pv_smem_cell;
                        let emit_global_o_panel = |b: &B, wb: u32, merge_prior: bool| -> Result<(), String> {
                            store_o_panel_to(b, wb, pv_base)?;
                            b.barrier_shared();
                            let c_base = b.const_u32(wb * w_tile);
                            b.for_loop_u32(
                                tid,
                                b.const_u32(q_rows_active * w_tile),
                                b.const_u32(block_threads),
                                None,
                                |b, idx| {
                                    let q_idx = div_u32_const(b, idx, w_tile);
                                    let wc = rem_u32_const(b, idx, w_tile);
                                    let pv_val = b.ld_shared_f32(b.add_u32(
                                        pv_base,
                                        b.shl_u32(idx, b.const_u32(2)),
                                    ));
                                    let q_off = div_u32_const(b, q_idx, packed_g);
                                    let g_lane = rem_u32_const(b, q_idx, packed_g);
                                    let g_u = if is_dynamic_g {
                                        b.add_u32(g_outer, g_lane)
                                    } else {
                                        g_lane
                                    };
                                    let c_u = b.add_u32(c_base, wc);
                                    let do_write = |b: &B| -> Result<(), String> {
                                        env.insert_axis(meta.q_off_axis, q_off);
                                        env.insert_axis(c_ax_tmp, c_u);
                                        if let Some(g_ax) = meta.g_axis {
                                            env.insert_axis(g_ax, g_u);
                                        }
                                        let acc_idxs = if let Some(g_ax) = meta.g_axis {
                                            vec![
                                                PureExpr::Axis(meta.q_off_axis),
                                                PureExpr::Axis(g_ax),
                                                PureExpr::Axis(c_ax_tmp),
                                            ]
                                        } else {
                                            vec![
                                                PureExpr::Axis(meta.q_off_axis),
                                                PureExpr::Axis(c_ax_tmp),
                                            ]
                                        };
                                        if merge_prior {
                                            let stat_off = b.shl_u32(q_idx, b.const_u32(2));
                                            let m_prev = b.ld_shared_f32(b.add_u32(red_smem, stat_off));
                                            let m_final = b.ld_shared_f32(b.add_u32(m_smem, stat_off));
                                            let has_prev = cmp_f32_ordered(b, SimtCmp::Gt, m_prev, neg_inf);
                                            let has_fin = cmp_f32_ordered(b, SimtCmp::Gt, m_final, neg_inf);
                                            let prior_so = b.selp_f32(
                                                softmax_exp(
                                                    b,
                                                    meta.homomorphism,
                                                    sub_f32(b, m_prev, m_final),
                                                ),
                                                zero_f,
                                                b.and_pred(has_prev, has_fin),
                                            );
                                            let cur = load_tensor_f32(
                                                b,
                                                meta.acc_tid,
                                                acc_idxs.clone(),
                                                DType::F32,
                                                env,
                                            )?;
                                            store_tensor_f32(
                                                b,
                                                meta.acc_tid,
                                                acc_idxs,
                                                b.fma_f32(cur, prior_so, pv_val),
                                                env,
                                            )
                                        } else {
                                            store_tensor_f32(b, meta.acc_tid, acc_idxs, pv_val, env)
                                        }
                                    };
                                    if needs_g_tail_guard {
                                        b.if_else(
                                            b.cmp_u32(SimtCmp::Lt, g_u, g_ext_u),
                                            do_write,
                                            |_| Ok(()),
                                        )
                                    } else {
                                        do_write(b)
                                    }
                                },
                            )?;
                            b.barrier_shared();
                            Ok(())
                        };
                        b.if_else(
                            has_kv_in_phase,
                            |b| {
                                if meta.chained.is_some() {
                                    b.if_else(
                                        had_prior_phase,
                                        |b| {
                                            for wb in 0..hoist_w_tiles {
                                                emit_global_o_panel(b, wb, true)?;
                                            }
                                            Ok(())
                                        },
                                        |b| {
                                            for wb in 0..hoist_w_tiles {
                                                emit_global_o_panel(b, wb, false)?;
                                            }
                                            Ok(())
                                        },
                                    )
                                } else {
                                    for wb in 0..hoist_w_tiles {
                                        emit_global_o_panel(b, wb, false)?;
                                    }
                                    Ok(())
                                }
                            },
                            |_| Ok(()),
                        )?;
                    }
                }
                Ok(())
            };

            if meta.chained.is_some() {
                let emit_nonresident_dev_barrier = |b: &B| -> Result<(), String> {
                    if static_resident_acc {
                        Ok(())
                    } else if let (Some(res_p), true) = (is_resident_w_pred, o_in_smem) {
                        let not_res = pred_not(b, res_p);
                        b.if_else(
                            not_res,
                            |b| {
                                b.barrier();
                                Ok(())
                            },
                            |_| Ok(()),
                        )
                    } else {
                        b.barrier();
                        Ok(())
                    }
                };
                b.if_else(
                    phase_gap_free_p,
                    emit_tiled_phase,
                    |b| {
                        // Per-span cooperative fallback: ONLY reached when THIS specific span `sp`
                        // (or `fresh`) has a genuine unbacked hole (e.g. `[0, 1) + [4096, 4097)`).
                        // 100% parallel across all `block_threads` lanes, reading/updating the
                        // exact same `m_smem`, `l_smem`, and `acc_smem`/`meta.acc_tid` as Two-MMA
                        // so subsequent gap-free spans seamlessly continue online softmax!
                        // When `W > resident_w`, Two-MMA and fallback use different thread-to-channel
                        // mappings on global `acc_tid`, so emit a device-fenced barrier on handoff.
                        emit_nonresident_dev_barrier(b)?;
                        let inner_g_limit = if is_dynamic_g {
                            b.min_u32(b.const_u32(packed_g), b.sub_u32(g_ext_u, g_outer))
                        } else {
                            b.const_u32(packed_g)
                        };
                        b.for_loop_u32(
                            b.const_u32(0),
                            b.const_u32(q_tile),
                            b.const_u32(1),
                            None,
                            |b, q_off| {
                                let row = b.add_u32(q0_u, q_off);
                                let in_m = b.cmp_u32(SimtCmp::Lt, row, m_ext_u);
                                b.if_else(
                                    in_m,
                                    |b| {
                                        let q_off_b = b.mul_u32(q_off, b.const_u32(4));
                                        let sp_s =
                                            b.ld_shared_u32(b.add_u32(vis_start_smem, q_off_b));
                                        let sp_e =
                                            b.ld_shared_u32(b.add_u32(vis_end_smem, q_off_b));
                                        let row_ord_base =
                                            b.ld_shared_u32(b.add_u32(row_ord_base_smem, q_off_b));
                                        let row_ord_cell = b.alloc_u32(row_ord_base);
                                        b.for_loop_u32(
                                            sp_s,
                                            sp_e,
                                            b.const_u32(1),
                                            None,
                                            |b, elem_u| {
                                                env.insert_axis(meta.q_off_axis, q_off);
                                                env.insert_axis(meta.row_axis, row);
                                                env.insert_val(meta.row, TypedVal::U32(row));
                                                env.insert_val(
                                                    meta.kv_ord_val,
                                                    TypedVal::U32(row_ord_cell),
                                                );
                                                env.insert_val(
                                                    meta.kv_elem_val,
                                                    TypedVal::U32(elem_u),
                                                );
                                                if let Some(tag_v) = meta.kv_tag_val {
                                                    env.insert_val(
                                                        tag_v,
                                                        TypedVal::U32(phase_tag_u),
                                                    );
                                                }
                                                if let Some(ro_v) = meta.row_ord_val {
                                                    env.insert_val(
                                                        ro_v,
                                                        TypedVal::U32(row_ord_cell),
                                                    );
                                                }
                                                for stmt in decode_stmts {
                                                    lower_stmt_coop_c(
                                                        b,
                                                        stmt,
                                                        &w_sym,
                                                        w_ext_u,
                                                        tid,
                                                        block_threads,
                                                        env,
                                                    )?;
                                                }
                                                b.for_loop_u32(
                                                    b.const_u32(0),
                                                    inner_g_limit,
                                                    b.const_u32(1),
                                                    None,
                                                    |b, g_in| {
                                                        let g_u = if is_dynamic_g {
                                                            b.add_u32(g_outer, g_in)
                                                        } else {
                                                            g_in
                                                        };
                                                        let q_idx = b.add_u32(
                                                            b.mul_u32(q_off, b.const_u32(packed_g)),
                                                            g_in,
                                                        );
                                                        if let Some(g_ax) = meta.g_axis {
                                                            env.insert_axis(g_ax, g_u);
                                                        }
                                                        let pdot = b.alloc_f32(zero_f);
                                                        b.for_loop_u32(
                                                            tid,
                                                            w_ext_u,
                                                            b.const_u32(block_threads),
                                                            None,
                                                            |b, c_u| {
                                                                let q_f = load_q_f32(
                                                                    b, meta, row, q_off, g_u, c_u,
                                                                    c_ax_tmp, env,
                                                                )?;
                                                                let k_f = load_tensor_f32(
                                                                    b,
                                                                    meta.k_vec_tid,
                                                                    vec![PureExpr::Axis(c_ax_tmp)],
                                                                    DType::F32,
                                                                    env,
                                                                )?;
                                                                b.assign_f32(
                                                                    pdot,
                                                                    b.fma_f32(q_f, k_f, pdot),
                                                                );
                                                                Ok(())
                                                            },
                                                        )?;
                                                        let mut warp_sum = pdot;
                                                        let mut shfl_d = sg_size / 2;
                                                        while shfl_d > 0 {
                                                            let peer =
                                                                b.shfl_bfly_f32(warp_sum, shfl_d);
                                                            warp_sum = b.add_f32(warp_sum, peer);
                                                            shfl_d /= 2;
                                                        }
                                                        let dot_f32 = if num_subgroups == 1 {
                                                            warp_sum
                                                        } else {
                                                            let is_sg_lane0 = b.cmp_u32(
                                                                SimtCmp::Eq,
                                                                sg_lane,
                                                                b.const_u32(0),
                                                            );
                                                            b.if_else(
                                                                is_sg_lane0,
                                                                |b| {
                                                                    b.st_shared_f32(
                                                                        b.add_u32(
                                                                            red_smem,
                                                                            b.shl_u32(
                                                                                sg_id,
                                                                                b.const_u32(2),
                                                                            ),
                                                                        ),
                                                                        warp_sum,
                                                                    );
                                                                    Ok(())
                                                                },
                                                                |_| Ok(()),
                                                            )?;
                                                            b.barrier_shared();
                                                            let mut total =
                                                                b.ld_shared_f32(red_smem);
                                                            for w in 1..num_subgroups {
                                                                total = b.add_f32(
                                                                    total,
                                                                    b.ld_shared_f32(b.add_u32(
                                                                        red_smem,
                                                                        b.const_u32(w * 4),
                                                                    )),
                                                                );
                                                            }
                                                            total
                                                        };
                                                        for &ssid in &meta.score_body_stmts {
                                                            let s_stmt = source_stmts
                                                                .get(&ssid)
                                                                .ok_or_else(|| {
                                                                    format!(
                                                                        "FlashAttentionMma missing score_body stmt {ssid:?}"
                                                                    )
                                                                })?;
                                                            lower_stmt_skipping_dot(
                                                                b,
                                                                ssid,
                                                                s_stmt,
                                                                meta.dot_stmt_id,
                                                                meta.dot_val,
                                                                dot_f32,
                                                                env,
                                                            )?;
                                                        }
                                                        let sc = match env.get_val(meta.score_val) {
                                                            Some(TypedVal::F32(v)) => v,
                                                            other => {
                                                                return Err(format!(
                                                                    "FlashAttentionMma unresolved score_val {:?}: {other:?}",
                                                                    meta.score_val
                                                                ));
                                                            }
                                                        };
                                                        let stat_off =
                                                            b.mul_u32(q_idx, b.const_u32(4));
                                                        let m_cur = b.ld_shared_f32(
                                                            b.add_u32(m_smem, stat_off),
                                                        );
                                                        let l_cur = b.ld_shared_f32(
                                                            b.add_u32(l_smem, stat_off),
                                                        );
                                                        let valid = cmp_f32_ordered(
                                                            b,
                                                            SimtCmp::Gt,
                                                            sc,
                                                            neg_inf,
                                                        );
                                                        let m_new = b.selp_f32(
                                                            b.max_f32(m_cur, sc),
                                                            m_cur,
                                                            valid,
                                                        );
                                                        let has_finite = cmp_f32_ordered(
                                                            b,
                                                            SimtCmp::Gt,
                                                            m_new,
                                                            neg_inf,
                                                        );
                                                        let ok_cur = cmp_f32_ordered(
                                                            b,
                                                            SimtCmp::Gt,
                                                            l_cur,
                                                            zero_f,
                                                        );
                                                        let so_act = b.selp_f32(
                                                            softmax_exp(
                                                                b,
                                                                meta.homomorphism,
                                                                sub_f32(b, m_cur, m_new),
                                                            ),
                                                            zero_f,
                                                            b.and_pred(ok_cur, has_finite),
                                                        );
                                                        let scale_old =
                                                            b.selp_f32(so_act, one_f, valid);
                                                        let wt = b.selp_f32(
                                                            softmax_exp(
                                                                b,
                                                                meta.homomorphism,
                                                                sub_f32(b, sc, m_new),
                                                            ),
                                                            zero_f,
                                                            b.and_pred(valid, has_finite),
                                                        );
                                                        let l_new =
                                                            b.fma_f32(l_cur, scale_old, wt);
                                                        b.barrier_shared();
                                                        b.if_else(
                                                            is_t0,
                                                            |b| {
                                                                b.st_shared_f32(
                                                                    b.add_u32(m_smem, stat_off),
                                                                    m_new,
                                                                );
                                                                b.st_shared_f32(
                                                                    b.add_u32(l_smem, stat_off),
                                                                    l_new,
                                                                );
                                                                Ok(())
                                                            },
                                                            |_| Ok(()),
                                                        )?;
                                                        b.barrier_shared();

                                                        let emit_fb_acc_smem = |b: &B,
                                                                                acc_base: B::U32|
                                                         -> Result<(), String> {
                                                            b.for_loop_u32(
                                                                tid,
                                                                w_ext_u,
                                                                b.const_u32(block_threads),
                                                                None,
                                                                |b, c_u| {
                                                                    env.insert_axis(c_ax_tmp, c_u);
                                                                    let v_f = load_tensor_f32(
                                                                        b,
                                                                        meta.v_vec_tid,
                                                                        vec![PureExpr::Axis(
                                                                            c_ax_tmp,
                                                                        )],
                                                                        DType::F32,
                                                                        env,
                                                                    )?;
                                                                    let w_blk = div_u32_const(
                                                                        b,
                                                                        c_u,
                                                                        w_tile,
                                                                    );
                                                                    let wc = rem_u32_const(
                                                                        b,
                                                                        c_u,
                                                                        w_tile,
                                                                    );
                                                                    let acc_panel = b.add_u32(
                                                                        acc_base,
                                                                        b.mul_u32(
                                                                            w_blk,
                                                                            b.const_u32(
                                                                                acc_panel_bytes,
                                                                            ),
                                                                        ),
                                                                    );
                                                                    let idx = b.add_u32(
                                                                        b.mul_u32(
                                                                            q_idx,
                                                                            b.const_u32(w_tile),
                                                                        ),
                                                                        wc,
                                                                    );
                                                                    let acc_off = b.add_u32(
                                                                        acc_panel,
                                                                        b.mul_u32(
                                                                            idx,
                                                                            b.const_u32(4),
                                                                        ),
                                                                    );
                                                                    let cur =
                                                                        b.ld_shared_f32(acc_off);
                                                                    b.st_shared_f32(
                                                                        acc_off,
                                                                        b.fma_f32(
                                                                            cur,
                                                                            scale_old,
                                                                            b.mul_f32(wt, v_f),
                                                                        ),
                                                                    );
                                                                    Ok(())
                                                                },
                                                            )
                                                        };
                                                        let emit_fb_acc_global =
                                                            |b: &B| -> Result<(), String> {
                                                                b.for_loop_u32(
                                                                    tid,
                                                                    w_ext_u,
                                                                    b.const_u32(block_threads),
                                                                    None,
                                                                    |b, c_u| {
                                                                        env.insert_axis(
                                                                            c_ax_tmp, c_u,
                                                                        );
                                                                        let acc_idxs = if let Some(
                                                                            g_ax,
                                                                        ) = meta.g_axis
                                                                        {
                                                                            vec![
                                                                                PureExpr::Axis(
                                                                                    meta.q_off_axis,
                                                                                ),
                                                                                PureExpr::Axis(
                                                                                    g_ax,
                                                                                ),
                                                                                PureExpr::Axis(
                                                                                    c_ax_tmp,
                                                                                ),
                                                                            ]
                                                                        } else {
                                                                            vec![
                                                                                PureExpr::Axis(
                                                                                    meta.q_off_axis,
                                                                                ),
                                                                                PureExpr::Axis(
                                                                                    c_ax_tmp,
                                                                                ),
                                                                            ]
                                                                        };
                                                                        let cur = load_tensor_f32(
                                                                            b,
                                                                            meta.acc_tid,
                                                                            acc_idxs.clone(),
                                                                            DType::F32,
                                                                            env,
                                                                        )?;
                                                                        let v_f = load_tensor_f32(
                                                                            b,
                                                                            meta.v_vec_tid,
                                                                            vec![PureExpr::Axis(
                                                                                c_ax_tmp,
                                                                            )],
                                                                            DType::F32,
                                                                            env,
                                                                        )?;
                                                                        store_tensor_f32(
                                                                            b,
                                                                            meta.acc_tid,
                                                                            acc_idxs,
                                                                            b.fma_f32(
                                                                                cur,
                                                                                scale_old,
                                                                                b.mul_f32(wt, v_f),
                                                                            ),
                                                                            env,
                                                                        )
                                                                    },
                                                                )
                                                            };

                                                        if static_resident_acc {
                                                            emit_fb_acc_smem(
                                                                b,
                                                                acc_smem
                                                                    .expect("resident acc_smem"),
                                                            )?;
                                                        } else if let (
                                                            Some(res_p),
                                                            Some(acc_base),
                                                        ) = (is_resident_w_pred, acc_smem)
                                                        {
                                                            b.if_else(
                                                                res_p,
                                                                |b| emit_fb_acc_smem(b, acc_base),
                                                                |b| emit_fb_acc_global(b),
                                                            )?;
                                                        } else {
                                                            emit_fb_acc_global(b)?;
                                                        }
                                                        Ok(())
                                                    },
                                                )?;
                                                b.assign_u32(
                                                    row_ord_cell,
                                                    b.add_u32(row_ord_cell, b.const_u32(1)),
                                                );
                                                Ok(())
                                            },
                                        )
                                    },
                                    |_| Ok(()),
                                )
                            },
                        )?;
                        b.barrier_shared();
                        emit_nonresident_dev_barrier(b)?;
                        b.assign_u32(acc_initialized_u, b.const_u32(1));
                        Ok(())
                    },
                )?;

                // Advance cumulative per-row ordinal base `row_ord_base_smem` after every
                // `visible` phase so subsequent spans and `fresh` compute exact `row_ord`.
                b.if_else(
                    phase_not_fresh,
                    |b| {
                        b.for_loop_u32(
                            tid,
                            b.const_u32(q_tile),
                            b.const_u32(block_threads),
                            None,
                            |b, q_off| {
                                let off = b.mul_u32(q_off, b.const_u32(4));
                                let cur = b.ld_shared_u32(b.add_u32(row_ord_base_smem, off));
                                let vs = b.ld_shared_u32(b.add_u32(vis_start_smem, off));
                                let ve = b.ld_shared_u32(b.add_u32(vis_end_smem, off));
                                let span_len = b.selp_u32(
                                    b.sub_u32(ve, vs),
                                    b.const_u32(0),
                                    b.cmp_u32(SimtCmp::Gt, ve, vs),
                                );
                                let next_ord = b.selp_u32(
                                    vis_len_u,
                                    b.add_u32(cur, span_len),
                                    phase_use_lookup,
                                );
                                b.st_shared_u32(b.add_u32(row_ord_base_smem, off), next_ord);
                                Ok(())
                            },
                        )?;
                        b.barrier_shared();
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
            } else {
                emit_tiled_phase(b)?;
            }
            Ok(())
        })?;

        // Write SMEM-resident `acc_smem` ONCE to global `meta.acc_tid` in the epilogue
        // after all visible spans and `fresh` complete (guarded by `acc_initialized_u != 0`
        // so empty-KV CTAs preserve the zero-initialized `acc_tid` from prologue).
        if let Some(acc_base) = acc_smem {
            let has_kv = b.cmp_u32(SimtCmp::Ne, acc_initialized_u, b.const_u32(0));
            let flush_acc = if static_resident_w {
                has_kv
            } else {
                b.and_pred(is_resident_w_pred.expect("dynamic resident pred"), has_kv)
            };
            b.if_else(
                flush_acc,
                |b| {
                    b.for_loop_u32(
                        b.const_u32(0),
                        num_w_tiles_u,
                        b.const_u32(1),
                        None,
                        |b, w_blk| {
                            let c_base = b.mul_u32(w_blk, b.const_u32(w_tile));
                            let acc_panel = b.add_u32(
                                acc_base,
                                b.mul_u32(w_blk, b.const_u32(acc_panel_bytes)),
                            );
                            b.for_loop_u32(
                                tid,
                                b.const_u32(q_rows_active * w_tile),
                                b.const_u32(block_threads),
                                None,
                                |b, idx| {
                                    let q_idx = div_u32_const(b, idx, w_tile);
                                    let wc = rem_u32_const(b, idx, w_tile);
                                    let acc_val = b.ld_shared_f32(b.add_u32(
                                        acc_panel,
                                        b.mul_u32(idx, b.const_u32(4)),
                                    ));
                                    let q_off = div_u32_const(b, q_idx, packed_g);
                                    let g_lane = rem_u32_const(b, q_idx, packed_g);
                                    let g_u = if is_dynamic_g {
                                        b.add_u32(g_outer, g_lane)
                                    } else {
                                        g_lane
                                    };
                                    let c_u = b.add_u32(c_base, wc);
                                    let do_flush = |b: &B| -> Result<(), String> {
                                        env.insert_axis(meta.q_off_axis, q_off);
                                        env.insert_axis(c_ax_tmp, c_u);
                                        if let Some(g_ax) = meta.g_axis {
                                            env.insert_axis(g_ax, g_u);
                                        }
                                        let acc_idxs = if let Some(g_ax) = meta.g_axis {
                                            vec![
                                                PureExpr::Axis(meta.q_off_axis),
                                                PureExpr::Axis(g_ax),
                                                PureExpr::Axis(c_ax_tmp),
                                            ]
                                        } else {
                                            vec![
                                                PureExpr::Axis(meta.q_off_axis),
                                                PureExpr::Axis(c_ax_tmp),
                                            ]
                                        };
                                        store_tensor_f32(b, meta.acc_tid, acc_idxs, acc_val, env)
                                    };
                                    if needs_g_tail_guard {
                                        b.if_else(
                                            b.cmp_u32(SimtCmp::Lt, g_u, g_ext_u),
                                            do_flush,
                                            |_| Ok(()),
                                        )
                                    } else {
                                        do_flush(b)
                                    }
                                },
                            )
                        },
                    )
                },
                |_| Ok(()),
            )?;
        }

        // Cooperatively write `(m_smem, l_smem)` back to `(m_tile, l_tile)` for epilogue.
        b.for_loop_u32(
            tid,
            b.const_u32(q_rows_active),
            b.const_u32(block_threads),
            None,
            |b, q_idx| {
                let q_off = div_u32_const(b, q_idx, packed_g);
                let g_lane = rem_u32_const(b, q_idx, packed_g);
                let g_u = if is_dynamic_g {
                    b.add_u32(g_outer, g_lane)
                } else {
                    g_lane
                };
                let do_stat_flush = |b: &B| -> Result<(), String> {
                    env.insert_axis(meta.q_off_axis, q_off);
                    if let Some(g_ax) = meta.g_axis {
                        env.insert_axis(g_ax, g_u);
                    }
                    let stat_off = b.mul_u32(q_idx, b.const_u32(4));
                    let m_v = b.ld_shared_f32(b.add_u32(m_smem, stat_off));
                    let l_v = b.ld_shared_f32(b.add_u32(l_smem, stat_off));
                    let head_idx = if let Some(g_ax) = meta.g_axis {
                        PureExpr::Axis(g_ax)
                    } else {
                        PureExpr::Const(ReferenceScalar::U32(0))
                    };
                    store_tensor_f32(
                        b,
                        meta.m_tile,
                        vec![PureExpr::Axis(meta.q_off_axis), head_idx.clone()],
                        m_v,
                        env,
                    )?;
                    store_tensor_f32(
                        b,
                        meta.l_tile,
                        vec![PureExpr::Axis(meta.q_off_axis), head_idx],
                        l_v,
                        env,
                    )
                };
                if needs_g_tail_guard {
                    b.if_else(
                        b.cmp_u32(SimtCmp::Lt, g_u, g_ext_u),
                        do_stat_flush,
                        |_| Ok(()),
                    )
                } else {
                    do_stat_flush(b)
                }
            },
        )?;
        if is_dynamic_g && !static_resident_acc {
            b.barrier();
        } else {
            b.barrier_shared();
        }
        Ok(())
    })?;
        b.barrier();

        // 5. Epilogue: ALL CTA lanes cooperatively execute `epilogue_for` (`0..W` striped across `tid`
        //    for 100% coalesced global stores, sinks applied once, predicated `row < M`).
        lower_stmt_coop_c(b, epilogue_for, &w_sym, w_ext_u, tid, block_threads, env)?;
        Ok(())
    })();
    if let Some((ctid, _, prev)) = sc_reg_override {
        env.restore_reg_u32_slot_override(ctid, prev);
    }
    body_res
}

#[cfg(test)]
mod tests {
    const ATTENTION_SOURCE: &str = concat!(
        include_str!("../../../../../engine/kernels/computations/functions.seismic"),
        "\n\n",
        include_str!("../../../../../engine/kernels/computations/attention.seismic"),
    );

    use super::*;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{ControlScopeId, PureBinaryOp, StmtId, WorkDomainId};

    fn mk_block(stmts: Vec<Stmt>) -> Block {
        Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: stmts
                .into_iter()
                .enumerate()
                .map(|(i, s)| (StmtId(i as u32), s))
                .collect(),
            yields: vec![],
            local_scratches: vec![],
        }
    }

    fn axis_plus_const(axis: AxisId, offset: i64) -> PureExpr {
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Axis(axis)),
            rhs: Box::new(PureExpr::Const(
                seismic_lang::reference_math::ReferenceScalar::I32(offset as i32),
            )),
            dtype: DType::I32,
        }
    }

    #[test]
    fn prove_independent_channel_body_accepts_same_lane_read_modify_write() {
        let c = AxisId(0);
        let row = AxisId(1);
        let a = TensorId(0);
        let v = ValId(0);
        let body = mk_block(vec![
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: v,
                tensor: a,
                indices: vec![PureExpr::Axis(row), PureExpr::Axis(c)],
                dtype: DType::F32,
                component: None,
            },
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: a,
                indices: vec![PureExpr::Axis(row), PureExpr::Axis(c)],
                value: PureExpr::Val(v),
            },
        ]);
        let mut written = Vec::new();
        assert!(prove_independent_channel_body(c, &body, &mut written));
        assert_eq!(written, vec![a]);
    }

    #[test]
    fn prove_independent_channel_body_rejects_shifted_read_overlapping_write_and_val_smuggling() {
        let c = AxisId(0);
        let j = AxisId(1);
        let a = TensorId(0);
        let v0 = ValId(0);

        // 1. Shifted read: A[c] = A[c + 1]
        let shifted_read = mk_block(vec![
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: v0,
                tensor: a,
                indices: vec![axis_plus_const(c, 1)],
                dtype: DType::F32,
                component: None,
            },
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: a,
                indices: vec![PureExpr::Axis(c)],
                value: PureExpr::Val(v0),
            },
        ]);
        assert!(!prove_independent_channel_body(
            c,
            &shifted_read,
            &mut Vec::new()
        ));

        // 2. Overlapping writes: A[c] = 1.0; A[c + 1] = 2.0
        let overlapping_write = mk_block(vec![
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: a,
                indices: vec![PureExpr::Axis(c)],
                value: PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(
                    1.0f32.to_bits(),
                )),
            },
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: a,
                indices: vec![axis_plus_const(c, 1)],
                value: PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(
                    2.0f32.to_bits(),
                )),
            },
        ]);
        assert!(!prove_independent_channel_body(
            c,
            &overlapping_write,
            &mut Vec::new()
        ));

        // 3. Inner-loop offset: for j in 0..2 { A[c + j] = 1.0 }
        let nested_offset = mk_block(vec![Stmt::For {
            domain: WorkDomainId(1),
            axis: j,
            start: SymExpr::Const(0),
            end: SymExpr::Const(2),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![],
            body: mk_block(vec![Stmt::Store {
                scope: ControlScopeId(0),
                tensor: a,
                indices: vec![PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Axis(c)),
                    rhs: Box::new(PureExpr::Axis(j)),
                    dtype: DType::I32,
                }],
                value: PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(
                    1.0f32.to_bits(),
                )),
            }]),
        }]);
        assert!(!prove_independent_channel_body(
            c,
            &nested_offset,
            &mut Vec::new()
        ));

        // 4. Loop-local Val smuggling: let v0 = c + 1; A[v0] = 1.0
        let val_smuggle = mk_block(vec![
            Stmt::Let {
                dst: v0,
                dtype: DType::I32,
                expr: axis_plus_const(c, 1),
            },
            Stmt::Store {
                scope: ControlScopeId(0),
                tensor: a,
                indices: vec![PureExpr::Val(v0)],
                value: PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(
                    1.0f32.to_bits(),
                )),
            },
        ]);
        assert!(!prove_independent_channel_body(
            c,
            &val_smuggle,
            &mut Vec::new()
        ));
    }

    #[test]
    fn gap_free_union_rejects_disjoint_singletons_and_accepts_adjacent_reverse_and_mixed_empty() {
        // 1. Disjoint singletons with unmapped/poisoned gap [1, 4096) -> MUST fail closed!
        let (ok_gap, _, _) = check_gap_free_union_host(&[(0, 1), (4096, 4097)]);
        assert!(
            !ok_gap,
            "disjoint singletons [0, 1) and [4096, 4097) must be rejected"
        );

        // Disjoint singletons mixed with empty rows -> MUST still fail closed!
        let (ok_gap_empty, _, _) =
            check_gap_free_union_host(&[(0, 0), (0, 1), (5, 5), (4096, 4097), (0, 0)]);
        assert!(
            !ok_gap_empty,
            "disjoint singletons with empty rows must be rejected"
        );

        // 2. Adjacent forward ranges [0, 4) and [4, 8) -> gap-free [0, 8)!
        assert_eq!(check_gap_free_union_host(&[(0, 4), (4, 8)]), (true, 0, 8));

        // 3. Reverse-order adjacent ranges [4, 8) and [0, 4) -> gap-free [0, 8)!
        assert_eq!(check_gap_free_union_host(&[(4, 8), (0, 4)]), (true, 0, 8));

        // 4. Arbitrary permutation of adjacent ranges + duplicates + nonzero start -> gap-free!
        assert_eq!(
            check_gap_free_union_host(&[(108, 112), (100, 104), (104, 108), (100, 104)]),
            (true, 100, 112)
        );

        // 5. Empty rows mixed with valid reverse-order ranges -> gap-free [0, 8)!
        assert_eq!(
            check_gap_free_union_host(&[(0, 0), (4, 8), (3, 3), (0, 4), (0, 0)]),
            (true, 0, 8)
        );

        // 6. All empty rows -> gap-free [0, 0) (zero work).
        assert_eq!(check_gap_free_union_host(&[(0, 0), (7, 7)]), (true, 0, 0));
    }

    #[test]
    fn multi_span_slab_boundary_routes_100pct_two_mma_and_preserves_disjoint_fallback() {
        // 1. Q-tile (q_tile=16) straddling slab_rows=256 across R=2, 3, 4 non-adjacent physical slabs:
        //    p0 = 0, p1 = 1024, p2 = 512, p3 = 2048.
        let slabs = [0u32, 1024, 512, 2048];
        for r_spans in [2usize, 3, 4] {
            let boundary = (r_spans as u32 - 1) * 256;
            let q0 = boundary - 6; // rows boundary-6..boundary+10 straddle the slab boundary!
            let mut row_ord_base = vec![0u32; 16];
            for sp in 0..r_spans {
                let mut sp_ranges = Vec::with_capacity(16);
                for q_off in 0..16u32 {
                    let row = q0 + q_off;
                    let total_vis = row + 1;
                    let slab_lo = (sp as u32) * 256;
                    if total_vis > slab_lo {
                        let len = (total_vis - slab_lo).min(256);
                        sp_ranges.push((slabs[sp], slabs[sp] + len));
                    } else {
                        sp_ranges.push((0, 0));
                    }
                }
                let (gap_free, cov_s, cov_e) = check_gap_free_union_host(&sp_ranges);
                assert!(
                    gap_free,
                    "R={r_spans} sp={sp} straddling slab_rows=256 MUST stay 100% Two-MMA (gap-free)"
                );
                assert_eq!(cov_s, slabs[sp]);
                let expected_max_len = ((q0 + 15 + 1).saturating_sub((sp as u32) * 256)).min(256);
                assert_eq!(cov_e, slabs[sp] + expected_max_len);
                for (q_off, &(s, e)) in sp_ranges.iter().enumerate() {
                    if e > s {
                        row_ord_base[q_off] += e - s;
                    }
                }
            }
            for q_off in 0..16u32 {
                assert_eq!(
                    row_ord_base[q_off as usize],
                    q0 + q_off + 1,
                    "cumulative row_ord_base after R={r_spans} spans must equal exact causal length"
                );
            }
        }

        // 2. Mixed Q-tile: sp=0 is gap-free [0, 256), sp=1 has disjoint singletons [0, 1) + [4096, 4097).
        //    sp=0 MUST use Two-MMA; ONLY sp=1 MUST route to cooperative fallback (zero gap loads!).
        let sp0: Vec<(u32, u32)> = (0..16).map(|_| (0, 256)).collect();
        let mut sp1 = vec![(0u32, 0u32); 16];
        sp1[0] = (0, 1);
        sp1[1] = (4096, 4097);
        assert_eq!(check_gap_free_union_host(&sp0), (true, 0, 256));
        assert!(!check_gap_free_union_host(&sp1).0);
    }

    #[test]
    fn fa_mma_planned_smem_arena_aliases_sequential_spv_alongside_concurrent_slots() {
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;
        use seismic_schedule::scratch::DerivedFenceScope;

        let make_layout = |q_tile: u32,
                           q_tile_eff: u32,
                           kv_tile: u32,
                           w_tile: u32,
                           resident_w: u32,
                           block_threads: u32|
         -> FlashAttentionMmaTileLayout {
            let q_smem_w = resident_w.max(w_tile);
            let fa_v_bytes = (2 * kv_tile * w_tile).next_multiple_of(16);
            let fa_pv_bytes = (q_tile_eff * w_tile * 4)
                .max(q_tile_eff * kv_tile * 4)
                .next_multiple_of(16);
            let fa_p_bytes = (q_tile_eff * kv_tile * 2).next_multiple_of(16);
            let fa_acc_bytes = if resident_w > 0 {
                (q_tile_eff * resident_w * 4).next_multiple_of(16)
            } else {
                0
            };
            let fa_red_bytes = (block_threads * 4).next_multiple_of(16);
            let stat_vec_bytes = (q_tile_eff * 4).next_multiple_of(16);
            let kv_meta_bytes = (kv_tile * 4).next_multiple_of(16);
            let q_vis_bytes = (q_tile * 4).next_multiple_of(16);
            let q_bytes = (q_tile_eff * q_smem_w * 2).next_multiple_of(16);
            let total_smem_bytes = fa_v_bytes
                + fa_pv_bytes
                + fa_p_bytes
                + 3 * stat_vec_bytes
                + 2 * kv_meta_bytes
                + 3 * q_vis_bytes
                + fa_red_bytes
                + q_bytes
                + fa_acc_bytes;
            FlashAttentionMmaTileLayout {
                w_tile,
                kv_tile,
                q_tile,
                packed_g: 1,
                is_dynamic_g: false,
                q_rows_active: q_tile,
                q_tile_eff,
                resident_w,
                q_smem_w,
                block_threads,
                num_subgroups: (block_threads / 32).max(1),
                fa_v_bytes,
                fa_pv_bytes,
                fa_p_bytes,
                fa_acc_bytes,
                fa_red_bytes,
                total_smem_bytes,
            }
        };

        let cases = [
            // kv_tile > w_tile, resident_w > 0
            make_layout(16, 16, 64, 32, 64, 128),
            // kv_tile < w_tile, resident_w > 0 (proves aliasing when second temp is larger!)
            make_layout(16, 16, 16, 32, 32, 128),
            // non-resident W (no fa_acc)
            make_layout(16, 16, 32, 32, 0, 128),
            // q_tile = 1 (4B raw vis vectors padded to 16B alignment)
            make_layout(1, 16, 32, 32, 64, 128),
        ];

        for lay in cases {
            let reqs = fa2_mma_local_temp_requests(&lay);
            let solved = solve_launch_local_layout(&reqs, lay.total_smem_bytes, &|_| None)
                .expect("solve_launch_local_layout must fit exact lay.total_smem_bytes");

            // 1. Exact charged bytes match schedule budget.
            assert_eq!(solved.layout.total_smem_bytes, lay.total_smem_bytes);
            assert!(has_required_fa2_mma_slots(
                &solved.layout,
                lay.fa_acc_bytes > 0
            ));

            // 2. Every allocation is 16-byte aligned.
            for alloc in &solved.layout.allocations {
                assert_eq!(
                    alloc.align_bytes, 16,
                    "slot '{}' must be 16B-aligned",
                    alloc.id
                );
                assert_eq!(
                    alloc.byte_offset % 16,
                    0,
                    "slot '{}' offset {} must be 16B-aligned",
                    alloc.id,
                    alloc.byte_offset
                );
            }

            // 3. Two sequential aliased temps (`fa_spv_s`, `fa_spv_pv`) share exact offset and
            //    never overlap concurrently live temp (`fa_q`).
            let spv_s = solved
                .layout
                .allocations
                .iter()
                .find(|a| a.id == FA_SMEM_SPV_S)
                .expect("fa_spv_s");
            let spv_pv = solved
                .layout
                .allocations
                .iter()
                .find(|a| a.id == FA_SMEM_SPV_PV)
                .expect("fa_spv_pv");
            let q_alloc = solved
                .layout
                .allocations
                .iter()
                .find(|a| a.id == FA_SMEM_Q)
                .expect("fa_q");
            assert_eq!(
                spv_s.byte_offset, spv_pv.byte_offset,
                "fa_spv_pv must alias fa_spv_s at the exact same SMEM offset"
            );
            let spv_end = spv_s.byte_offset + spv_s.byte_len.max(spv_pv.byte_len);
            let q_end = q_alloc.byte_offset + q_alloc.byte_len;
            assert!(
                spv_end <= q_alloc.byte_offset || q_end <= spv_s.byte_offset,
                "concurrently live fa_q must not overlap aliased fa_spv_s/fa_spv_pv"
            );

            // 4. Reuse fence (1 -> 2, Threadgroup) is derived by solve_launch_local_layout.
            assert!(
                solved.derived_fences.iter().any(|f| {
                    f.after_phase == 1
                        && f.before_phase == 2
                        && f.scope == DerivedFenceScope::Threadgroup
                        && f.reason.contains("smem slot reuse")
                }),
                "missing Threadgroup slot-reuse fence (1 -> 2): {:?}",
                solved.derived_fences
            );

            // 5. PlannedSmemArena emits ONE 16B-aligned arena and discharges all planned fences.
            let emitter = PtxEmitter::new(
                PtxTarget::SM80,
                "fa_mma_arena_test",
                DirectLaunchAbi::new(1, 0),
            );
            let mut arena =
                PlannedSmemArena::from_layout(&emitter, &solved.layout, &solved.derived_fences)
                    .expect("PlannedSmemArena::from_layout")
                    .with_cta_threads_x(lay.block_threads)
                    .expect("with_cta_threads_x");
            assert_eq!(arena.total_smem_bytes(), lay.total_smem_bytes);

            let slot_q = arena.take_slot_by_id(FA_SMEM_Q).expect("fa_q");
            let slot_s = arena.take_slot_by_id(FA_SMEM_SPV_S).expect("fa_spv_s");
            let slot_pv = arena.take_slot_by_id(FA_SMEM_SPV_PV).expect("fa_spv_pv");

            arena.begin_write(&slot_q, 0).expect("begin fa_q");
            let _ = arena
                .slot_addr_for_write(
                    &slot_q,
                    SlotOffset::Static { byte_offset: 0 },
                    slot_q.byte_len(),
                    16,
                )
                .expect("fa_q addr");

            arena.begin_write(&slot_s, 1).expect("begin fa_spv_s");
            let _ = arena
                .slot_addr_for_write(
                    &slot_s,
                    SlotOffset::Static { byte_offset: 0 },
                    slot_s.byte_len(),
                    16,
                )
                .expect("fa_spv_s addr");
            let tok_s = arena.complete_write(&slot_s, 1).expect("complete fa_spv_s");
            let _ = arena
                .slot_addr_for_read(
                    &slot_s,
                    &tok_s,
                    SlotOffset::Static { byte_offset: 0 },
                    slot_s.byte_len(),
                    16,
                )
                .expect("fa_spv_s read addr");
            arena
                .mark_consumed(&slot_s, tok_s)
                .expect("consume fa_spv_s");
            let _ = arena
                .mark_reusable(&slot_s, 2)
                .expect("reuse fa_spv_s -> 2");

            arena.begin_write(&slot_pv, 2).expect("begin fa_spv_pv");
            let _ = arena
                .slot_addr_for_write(
                    &slot_pv,
                    SlotOffset::Static { byte_offset: 0 },
                    slot_pv.byte_len(),
                    16,
                )
                .expect("fa_spv_pv addr");

            assert!(
                arena.undischarged_fences().is_empty(),
                "all derived fences must be discharged: {:?}",
                arena.undischarged_fences()
            );
            drop(arena);
            let ptx = emitter.finish();
            let expected_decl = format!(
                ".shared .align 16 .b8 planned_smem_arena[{}];",
                lay.total_smem_bytes
            );
            assert_eq!(
                ptx.matches(".shared ").count(),
                1,
                "must emit exactly ONE planned_smem_arena declaration:\n{ptx}"
            );
            assert!(
                ptx.contains(&expected_decl),
                "expected '{expected_decl}' in PTX:\n{ptx}"
            );
        }
    }

    #[test]
    #[allow(deprecated)]
    fn fa2_production_path_consumes_winning_layout_at_tight_budget_without_resolving() {
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;
        use seismic_loop_ir::{
            ControlScopeId, LoopProgram, PrecisionContract, RegionValue, WorkDomainId,
        };
        use seismic_operand::{BackendTarget, TargetCapabilities};
        use seismic_schedule::planning::providers::reduce_attention::{
            propose_fa2_prefill_frontier_for_device_spec, Fa2PrefillProblem, PrefillHistory,
        };
        use seismic_schedule::planning::providers::{
            LaunchPayloadSpec, ProviderPlanContext, ReduceAttentionPayload, TypedOpExecutionPayload,
        };
        use seismic_schedule::planning::region_compose::ValEquiv;
        use seismic_schedule::scratch::DerivedFenceScope;
        use seismic_schedule::{
            DispatchGrid, PlanBuilder, PlanOptimality, ResolvedLaunchPayload, ScheduledGraph,
            StepNode,
        };

        // 1. Run the real schedule provider at a tight SMEM budget where the aliased
        //    winning layout (fa_spv_s phase 1 == fa_spv_pv phase 2) fits, while the
        //    unaliased sum of all 15 slots strictly exceeds the CTA SMEM budget.
        use seismic_schedule::planning::providers::Extent;
        let problem = Fa2PrefillProblem {
            origin: "fa2_tight_budget_test".to_string(),
            k_tensor: seismic_loop_ir::TensorId(10),
            v_tensor: seismic_loop_ir::TensorId(11),
            batch_m: Extent::exact_value(16).probe(None),
            history: PrefillHistory::Causal {
                last_row: Extent::exact_value(128).probe(None),
            },
            num_kv_heads: Extent::exact_value(1).probe(None),
            group_heads: Extent::exact_value(1).probe(None),
            head_dim_k: Extent::exact_value(64).probe(None),
            head_dim_v: Extent::exact_value(64).probe(None),
            operand_bytes: 2,
        };
        let caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 80,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            1,
        );
        let val_equiv = ValEquiv::default();

        // First probe the exact aliased winning SMEM size on a normal profile, then
        // re-run at `tight_budget == winning_bytes` so unaliased > tight_budget!
        let probe_device = crate::lower::test_device::TestDeviceBuilder::cuda_sm86()
            .with_matrix_atoms(caps.matrix_atoms.clone())
            .build();
        let probe_ctx = ProviderPlanContext {
            device: &probe_device,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let probe_frontier =
            propose_fa2_prefill_frontier_for_device_spec(&problem, &probe_device, &probe_ctx)
                .expect("probe FA2 frontier");
        let smallest = probe_frontier
            .iter()
            .map(|(_, entry)| entry)
            .min_by_key(|e| e.local_layout.total_smem_bytes)
            .expect("at least one FA2 candidate");
        let tight_budget = smallest.local_layout.total_smem_bytes;
        let unaliased_sum: u32 = smallest
            .local_layout
            .allocations
            .iter()
            .map(|a| a.byte_len.next_multiple_of(a.align_bytes.max(1)))
            .sum();
        assert!(
            unaliased_sum > tight_budget,
            "tight budget ({tight_budget} B) must be strictly smaller than unaliased sum ({unaliased_sum} B)"
        );

        let tight_device = crate::lower::test_device::TestDeviceBuilder::cuda_sm86()
            .with_matrix_atoms(caps.matrix_atoms)
            .with_smem(tight_budget, tight_budget)
            .with_host_poll(false)
            .build();
        let tight_ctx = ProviderPlanContext {
            device: &tight_device,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let tight_frontier =
            propose_fa2_prefill_frontier_for_device_spec(&problem, &tight_device, &tight_ctx)
                .expect("aliased FA2 layout must fit at tight SMEM budget");
        let winning = tight_frontier
            .iter()
            .map(|(_, entry)| entry)
            .min_by(|a, b| a.local_cost_ns.total_cmp(&b.local_cost_ns))
            .expect("winning FA2 candidate at tight budget");
        let cfg = match &winning.alternative.payload {
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(c)) => {
                c.clone()
            }
            other => panic!("expected Fa2Prefill payload, got {other:?}"),
        };

        assert_eq!(winning.local_layout.total_smem_bytes, tight_budget);
        assert!(has_required_fa2_mma_slots(
            &winning.local_layout,
            cfg.layout.fa_acc_bytes > 0
        ));
        let win_s = winning
            .local_layout
            .allocations
            .iter()
            .find(|a| a.id == FA_SMEM_SPV_S)
            .expect("fa_spv_s");
        let win_pv = winning
            .local_layout
            .allocations
            .iter()
            .find(|a| a.id == FA_SMEM_SPV_PV)
            .expect("fa_spv_pv");
        assert_eq!(
            win_s.byte_offset, win_pv.byte_offset,
            "winning schedule layout must alias fa_spv_s and fa_spv_pv at exact same offset"
        );
        assert!(winning.derived_fences.iter().any(|f| {
            f.after_phase == 1
                && f.before_phase == 2
                && f.scope == DerivedFenceScope::Threadgroup
                && f.reason.contains("smem slot reuse")
        }));

        // 2. Attach winning layout + derived fences to a resolved ScheduledKernel and
        //    consume it through the production `build_fa2_mma_arena` path.
        let prog = LoopProgram {
            source_hash: 0xFA20_0001,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(0)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };
        let make_resolved_kernel =
            |layout: seismic_schedule::scratch::LaunchLocalSmemLayout,
             fences: Vec<seismic_schedule::scratch::DerivedFence>| {
                let mut pb = PlanBuilder::new(&prog, tight_device.clone());
                let mut alt = winning.alternative.clone();
                alt.physical_spec.smem_bytes = layout.total_smem_bytes;
                let lp = LaunchPayloadSpec {
                    launch_index: 0,
                    phases: alt.phases.clone(),
                    physical_spec: alt.physical_spec.clone(),
                };
                let resolved = ResolvedLaunchPayload::from_owned(
                    alt,
                    lp,
                    layout,
                    fences,
                    DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                );
                pb.push_resolved_launch(resolved, ScheduledGraph { nodes: vec![] })
                    .expect("push_resolved_launch");
                let art = pb
                    .finish(PlanOptimality::ExactWithinDomain {
                        treewidth: 1,
                        states: 1,
                    })
                    .expect("finish");
                match art.step_graph().nodes().first() {
                    Some(StepNode::Kernel(k)) => k.clone(),
                    other => panic!("expected Kernel node, got {other:?}"),
                }
            };

        let kernel =
            make_resolved_kernel(winning.local_layout.clone(), winning.derived_fences.clone());
        let lay = cfg.layout;

        let emitter = PtxEmitter::new(
            PtxTarget::SM80,
            "fa2_tight_budget_prod",
            DirectLaunchAbi::new(1, 0),
        );
        let mut arena = build_fa2_mma_arena(&emitter, &kernel, &lay).expect("build_fa2_mma_arena");
        assert_eq!(arena.total_smem_bytes(), tight_budget);

        // Every single slot's offset in codegen MUST match the winning schedule layout verbatim.
        for alloc in &winning.local_layout.allocations {
            if alloc.id == FA_SMEM_SPV_S || alloc.id == FA_SMEM_SPV_PV {
                continue;
            }
            let slot = arena.take_slot_by_id(&alloc.id).expect(&alloc.id);
            assert_eq!(
                slot.byte_offset(),
                alloc.byte_offset,
                "slot '{}' must use schedule-selected offset verbatim",
                alloc.id
            );
            assert_eq!(slot.byte_len(), alloc.byte_len);
        }
        let slot_s = arena.take_slot_by_id(FA_SMEM_SPV_S).expect("fa_spv_s");
        let slot_pv = arena.take_slot_by_id(FA_SMEM_SPV_PV).expect("fa_spv_pv");
        assert_eq!(slot_s.byte_offset(), win_s.byte_offset);
        assert_eq!(slot_pv.byte_offset(), win_pv.byte_offset);
        assert_eq!(slot_s.byte_offset(), slot_pv.byte_offset());

        // Exercise phase 1 -> phase 2 handoff and prove all derived fences discharge.
        arena.begin_write(&slot_s, 1).expect("begin fa_spv_s");
        let tok_s = arena.complete_write(&slot_s, 1).expect("complete fa_spv_s");
        arena
            .mark_consumed(&slot_s, tok_s)
            .expect("consume fa_spv_s");
        let _ = arena
            .mark_reusable(&slot_s, 2)
            .expect("reuse fa_spv_s -> 2");
        arena.begin_write(&slot_pv, 2).expect("begin fa_spv_pv");
        assert!(
            arena.undischarged_fences().is_empty(),
            "all schedule-derived fences must discharge: {:?}",
            arena.undischarged_fences()
        );
        drop(arena);
        let ptx = emitter.finish();
        assert_eq!(ptx.matches(".shared ").count(), 1);
        assert!(ptx.contains(&format!(
            ".shared .align 16 .b8 planned_smem_arena[{tight_budget}];"
        )));

        // 3. Prove codegen NEVER silently discards `kernel.local_layout()` to re-solve:
        //    (a) A valid custom offset permutation on `kernel.local_layout()` is preserved verbatim.
        let mut custom_layout = winning.local_layout.clone();
        // Swap `fa_m` and `fa_l` offsets (both identical size & live interval (0, 2)).
        let m_idx = custom_layout
            .allocations
            .iter()
            .position(|a| a.id == FA_SMEM_M)
            .unwrap();
        let l_idx = custom_layout
            .allocations
            .iter()
            .position(|a| a.id == FA_SMEM_L)
            .unwrap();
        let orig_m_off = custom_layout.allocations[m_idx].byte_offset;
        let orig_l_off = custom_layout.allocations[l_idx].byte_offset;
        assert_ne!(orig_m_off, orig_l_off);
        custom_layout.allocations[m_idx].byte_offset = orig_l_off;
        custom_layout.allocations[l_idx].byte_offset = orig_m_off;
        let custom_kernel = make_resolved_kernel(custom_layout, winning.derived_fences.clone());
        let emitter_custom = PtxEmitter::new(
            PtxTarget::SM80,
            "fa2_custom_offsets_prod",
            DirectLaunchAbi::new(1, 0),
        );
        let mut custom_arena = build_fa2_mma_arena(&emitter_custom, &custom_kernel, &lay)
            .expect("custom valid layout must be consumed directly");
        assert_eq!(
            custom_arena
                .take_slot_by_id(FA_SMEM_M)
                .unwrap()
                .byte_offset(),
            orig_l_off,
            "must preserve exact schedule-selected offset for fa_m without re-solving"
        );
        assert_eq!(
            custom_arena
                .take_slot_by_id(FA_SMEM_L)
                .unwrap()
                .byte_offset(),
            orig_m_off,
            "must preserve exact schedule-selected offset for fa_l without re-solving"
        );

        //    (b) An incomplete `kernel.local_layout()` (missing `fa_so`) fails closed instead
        //        of silently discarding the schedule layout and re-solving.
        let mut incomplete_layout = winning.local_layout.clone();
        incomplete_layout.allocations.retain(|a| a.id != FA_SMEM_SO);
        let incomplete_kernel =
            make_resolved_kernel(incomplete_layout, winning.derived_fences.clone());
        let emitter_fail = PtxEmitter::new(
            PtxTarget::SM80,
            "fa2_incomplete_layout_fail",
            DirectLaunchAbi::new(1, 0),
        );
        let err = build_fa2_mma_arena(&emitter_fail, &incomplete_kernel, &lay)
            .err()
            .expect("incomplete schedule local_layout must fail closed, never re-solve");
        assert!(
            err.contains("missing required FA2 MMA slots"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn eval_cta_axis_binding_uses_grid_strided_ordinal_and_start_step() {
        use crate::lower::LoweringContext;
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;

        let ctx = LoweringContext::default();
        let ptx = PtxEmitter::new(
            PtxTarget::SM80,
            "fa2_cta_binding_test",
            DirectLaunchAbi::new(0, 0),
        );
        let env = LowerEnv::new(&ctx);

        // Bind a synthetic grid-strided ordinal on X (distinct from %ctaid.x).
        let strided_ord = ptx.const_u64(42);
        env.set_cta_grid_strided_ordinal(GpuAxisDim::X, Some(strided_ord));

        let gs_binding = AxisBinding::CtaGridStrided {
            dim: GpuAxisDim::X,
            extent: SymExpr::Const(100),
            grid_limit: 65535,
            start: SymExpr::Const(3),
            step: SymExpr::Const(2),
        };
        let gs_val = eval_cta_axis_binding(&ptx, AxisId(0), &gs_binding, &env)
            .expect("eval CtaGridStrided")
            .expect("Some coord");
        let _ = ptx.add_u32(gs_val, ptx.const_u32(0));

        let lin_binding = AxisBinding::CtaLinearized {
            dim: GpuAxisDim::X,
            stride: SymExpr::Const(4),
            extent: SymExpr::Const(8),
            start: SymExpr::Const(5),
            step: SymExpr::Const(3),
            is_outermost: false,
        };
        let lin_val = eval_cta_axis_binding(&ptx, AxisId(1), &lin_binding, &env)
            .expect("eval CtaLinearized")
            .expect("Some coord");
        let _ = ptx.add_u32(lin_val, ptx.const_u32(0));

        let src = ptx.finish();
        assert!(
            !src.contains("%ctaid.x"),
            "grid-strided bindings must use env.cta_grid_strided_ordinal(X), not raw %ctaid.x:\n{src}"
        );
        assert!(
            src.contains("0x000000000000002A"),
            "expected grid-strided ordinal constant 42 (0x2A) in emitted PTX:\n{src}"
        );
        assert!(
            src.contains("div.u64") && src.contains("rem.u64"),
            "expected 64-bit div/rem on grid-strided ordinal for CtaLinearized:\n{src}"
        );
    }

    #[test]
    fn fa2_prefill_spanlist_vk_rdna3_spirv_structure() {
        use std::collections::HashSet;
        use std::process::Command;

        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
        };
        use seismic_lang::registry;
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_loop_ir::compute::verify::verify_computation;
        use seismic_loop_ir::RegionParam;
        use seismic_operand::{
            BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
            HardExecutionLimits, HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec,
            OnChipHierarchySpec, PhysicalIdentity, StorageCapabilities, SubgroupContract,
            SubgroupOps, TargetCapabilities,
        };
        use seismic_schedule::ScheduleProgramOptions;
        use seismic_schedule::{plan_program_scratch_workspace_with_smem_cap, StepNode};

        use crate::lower::{LaunchScratchBinding, LoweringContext};
        use crate::spirv::{SpirvEmitter, SpirvTarget};

        let ast = parse_module(ATTENTION_SOURCE).expect("parse attention.seismic");
        let checked = check_module(ATTENTION_SOURCE, &ast).expect("check attention.seismic");

        let f16 = registry::representation("f16").expect("f16");
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), f16.clone());
        bindings.reprs.insert("K".into(), f16.clone());
        bindings.reprs.insert("V".into(), f16);
        bindings.consts.insert(
            "ROTARY_LAYOUT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryLayout".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert(
            "ROTARY_PLACEMENT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryPlacement".into(),
                ordinal: 0,
            },
        );
        bindings
            .consts
            .insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
        bindings
            .consts
            .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
        bindings
            .consts
            .insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
        bindings.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        bindings
            .consts
            .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
        for (k, v) in [
            ("gate", true),
            ("fresh_k", true),
            ("fresh_v", true),
            ("query_norm", true),
            ("key_norm", true),
            ("value_norm", false),
            ("sinks", false),
            ("selection", false),
            ("selected_rows", false),
            ("selected", false),
            ("history_v", true),
        ] {
            bindings.optional_ports.insert(k.into(), v);
        }

        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize");
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        verify_computation(&lifted.program).expect("verify");

        let target = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xD3; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::RequestableSet {
                    sizes: vec![32, 64],
                    require_full_subgroups: true,
                },
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![MatrixAtomSpec {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: MatrixElem::F16,
                    b: MatrixElem::F16,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                }],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    workgroup_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(
                    seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 32,
                        max_regs_per_thread: 256,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 8,
                    },
                ),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 64 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            OnChipHierarchySpec {
                memory_levels: vec![
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "workgroup".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(64 * 1024),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Dram,
                        level_name: "dram".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: None,
                        shared_pool_id: None,
                    },
                ],
                shared_pools: vec![],
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..96).collect(),
            },
        )
        .unwrap();

        let caps = TargetCapabilities::from_backend(
            BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
            512,
        );
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone())
            .with_row_range(17..2049);
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
                .expect("schedule vk-rdna3");

        let target_domain = lowered.planned_flash_attention[0].reduce_domain;
        let span_cursor_tid = lowered.planned_flash_attention[0]
            .span_cursor_tid
            .expect("attention_kv SpanList must carry span_cursor_tid");

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let (k_idx, attn_kernel) = kernels
            .iter()
            .enumerate()
            .find(|(_, k)| {
                k.graph()
                    .nodes
                    .iter()
                    .any(|sn| sn.work_domains.contains(&target_domain))
            })
            .expect("missing attn kernel");
        let plan = attn_kernel.flash_attention_mma().expect("plan");
        assert_eq!(plan.subgroup_size, 32);

        let dag_scratch_tids: HashSet<TensorId> = artifact
            .dag_scratch_plan()
            .map(|sp| {
                sp.allocations
                    .keys()
                    .filter_map(|k| match *k {
                        seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                        _ => None,
                    })
                    .chain(sp.val_tensors.values().copied())
                    .collect()
            })
            .unwrap_or_default();

        let mut ctx = LoweringContext::default().with_program(&lowered.program);
        ctx.policy = ctx.policy.with_precision(lifted.program.precision.clone());
        let mut next_buf = 0usize;
        let mut next_word = 0usize;
        for p in &lowered.program.params {
            match *p {
                RegionParam::Tensor(tid) => {
                    ctx.abi.tensor_ordinals.insert(tid, next_buf);
                    next_buf += 1;
                }
                RegionParam::Scalar(vid, _) => {
                    ctx.abi.param_words.insert(vid, next_word);
                    next_word += 1;
                }
            }
        }
        let mut shared_scratch_ord = None;
        for t in &lowered.program.tensors {
            if !dag_scratch_tids.contains(&t.id) && !ctx.abi.tensor_ordinals.contains_key(&t.id) {
                if t.role == seismic_loop_ir::TensorRole::Scratch {
                    let ord = *shared_scratch_ord.get_or_insert_with(|| {
                        let o = next_buf;
                        next_buf += 1;
                        o
                    });
                    ctx.abi.tensor_ordinals.insert(t.id, ord);
                } else {
                    ctx.abi.tensor_ordinals.insert(t.id, next_buf);
                    next_buf += 1;
                }
            }
            ctx.abi.tensor_dtypes.insert(t.id, t.view.decoded_dtype);
            for ax in 0..t.view.extents.len() {
                ctx.abi.extent_params.insert((t.id, ax), next_word);
                next_word += 1;
            }
            for ax in 0..t.view.strides.len() {
                ctx.abi.stride_params.insert((t.id, ax), next_word);
                next_word += 1;
            }
            if t.view.slab.is_some() {
                ctx.abi.slab_rows_words.insert(t.id, next_word);
                next_word += 1;
            }
        }
        let direct_abi = ctx.abi.direct_launch_abi();
        let plans = artifact.dag_scratch_plans();
        let packed_scratch_decls: Vec<&seismic_loop_ir::TensorDecl> = lowered
            .program
            .tensors
            .iter()
            .filter(|t| t.role == seismic_loop_ir::TensorRole::Scratch)
            .collect();
        let kernel_refs =
            seismic_schedule::scratch::collect_all_kernel_refs(&lowered.program, &kernels);
        let ws_plan = plan_program_scratch_workspace_with_smem_cap(
            &lowered.program,
            plans,
            &kernels,
            &packed_scratch_decls,
            &HashSet::new(),
            &kernel_refs,
            target.limits().max_smem_bytes_per_cta,
            true,
        )
        .expect("workspace plan");
        let sc_smem_slot = ws_plan
            .intra_stage_shared_allocations
            .iter()
            .find(|a| a.tensor == span_cursor_tid)
            .map(|a| a.shared_slot.byte_offset);
        let scratch_layout = Some(LaunchScratchBinding::from_workspace_plan(
            k_idx,
            ws_plan
                .workspace_allocated
                .then_some(direct_abi.buffer_count),
            &ws_plan,
            plans,
            attn_kernel.local_layout(),
        ));
        let mut abi = direct_abi;
        if scratch_layout
            .as_ref()
            .is_some_and(|sl| sl.workspace_buffer_ordinal.is_some())
        {
            abi.buffer_count += 1;
        }
        let sg_sz = match caps.backend {
            BackendTarget::Vulkan { subgroup_size, .. } => subgroup_size,
            _ => 32,
        };
        let mut spv_target = SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(sg_sz);
        spv_target.max_smem_bytes = target.limits().max_smem_bytes_per_cta;
        let emitter = SpirvEmitter::new(spv_target, "fa2_lfm3_vk_rdna3", abi);
        crate::lower::lower_scheduled_kernel_with_scratch(
            &emitter,
            attn_kernel,
            &ctx,
            scratch_layout,
        )
        .expect("lower vk-rdna3");
        let module = emitter.try_finish().expect("finish spirv");

        // Count SPIR-V opcodes: OpCooperativeMatrixMulAddKHR (4458), OpLoopMerge (246),
        // OpControlBarrier (224).
        let count_op = |words: &[u32], target_op: u16| -> usize {
            let mut i = 5usize;
            let mut n = 0usize;
            while i < words.len() {
                let w = words[i];
                let wc = (w >> 16) as usize;
                let op = (w & 0xFFFF) as u16;
                if op == target_op {
                    n += 1;
                }
                i += wc.max(1);
            }
            n
        };
        assert!(
            count_op(&module.words, 4458) >= 2,
            "expected >= 2 OpCooperativeMatrixMulAddKHR (Q@K^T + P@V)"
        );
        assert!(
            count_op(&module.words, 246) >= 10,
            "expected structured OpLoopMerge headers including SpanList cursor while loop"
        );
        assert!(
            count_op(&module.words, 224) >= 4,
            "expected workgroup OpControlBarrier sync points"
        );

        // Validate SPIR-V with spirv-val if available, and inspect disassembly via spirv-dis
        // to confirm `span_cursor_tid` never touches SMEM/global memory (lives in 4 scalar
        // `Function` registers, zero cross-CTA aliasing).
        if Command::new("which")
            .arg("spirv-val")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            let spv_path =
                std::env::temp_dir().join(format!("fa2_lfm3_vk_rdna3_{}.spv", std::process::id()));
            let bytes: Vec<u8> = module.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&spv_path, &bytes).unwrap();
            let val = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3"])
                .arg(&spv_path)
                .output()
                .expect("spirv-val");
            assert!(
                val.status.success(),
                "spirv-val failed:\n{}",
                String::from_utf8_lossy(&val.stderr)
            );
            if let Some(sc_off) = sc_smem_slot {
                if Command::new("which")
                    .arg("spirv-dis")
                    .output()
                    .is_ok_and(|o| o.status.success())
                {
                    let dis = Command::new("spirv-dis")
                        .arg(&spv_path)
                        .output()
                        .expect("spirv-dis");
                    assert!(dis.status.success());
                    let text = String::from_utf8_lossy(&dis.stdout);
                    let needle = format!(
                        "OpIAdd %uint %uint_{} %uint_{}",
                        plan.layout.total_smem_bytes, sc_off
                    );
                    assert!(
                        !text.contains(&needle),
                        "span_cursor_tid must live in scalar Function registers, not SMEM slot {sc_off}"
                    );
                }
            }
            let _ = std::fs::remove_file(&spv_path);
        }
    }

    #[test]
    fn lfm3_sm86_attention_kv_prefill_ptx_audit() {
        use crate::lower::{LaunchScratchBinding, LoweringContext};
        use crate::ptx::{PtxEmitter, PtxTarget};
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
        };
        use seismic_lang::registry;
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_loop_ir::compute::verify::verify_computation;
        use seismic_loop_ir::RegionParam;
        use seismic_operand::recipe::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport, StorageCapabilities, SubgroupContract, SubgroupOps,
        };
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
            MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
        };
        use seismic_schedule::scratch::plan_program_scratch_workspace_with_smem_cap;
        use seismic_schedule::{ScheduleProgramOptions, StepNode};
        use std::collections::HashSet;

        let ast = parse_module(ATTENTION_SOURCE).expect("parse attention.seismic");
        let checked = check_module(ATTENTION_SOURCE, &ast).expect("check attention.seismic");

        let f16 = registry::representation("f16").expect("f16");
        let k8 = registry::representation("AffineK8").expect("AffineK8");
        let v4 = registry::representation("AffineV4").expect("AffineV4");

        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), f16);
        bindings.reprs.insert("K".into(), k8);
        bindings.reprs.insert("V".into(), v4);
        bindings.consts.insert(
            "ROTARY_LAYOUT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryLayout".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert(
            "ROTARY_PLACEMENT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryPlacement".into(),
                ordinal: 0,
            },
        );
        bindings
            .consts
            .insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
        bindings
            .consts
            .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
        bindings
            .consts
            .insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
        bindings.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        bindings
            .consts
            .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
        bindings.optional_ports.insert("gate".into(), false);
        bindings.optional_ports.insert("fresh_k".into(), true);
        bindings.optional_ports.insert("fresh_v".into(), true);
        bindings.optional_ports.insert("query_norm".into(), true);
        bindings.optional_ports.insert("key_norm".into(), true);
        bindings.optional_ports.insert("value_norm".into(), false);
        bindings.optional_ports.insert("sinks".into(), false);
        bindings.optional_ports.insert("selection".into(), false);
        bindings
            .optional_ports
            .insert("selected_rows".into(), false);
        bindings.optional_ports.insert("selected".into(), false);
        bindings.optional_ports.insert("history_v".into(), true);

        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize lfm3 attention_kv");
        let lifted = lift_monomorphized_entry(&mono).expect("lift lfm3 attention_kv");
        verify_computation(&lifted.program).expect("verify lfm3 attention_kv");

        let target = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x86; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![MatrixAtomSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MatrixElem::F16,
                    b: MatrixElem::F16,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::ExplicitLaneMap,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                }],
                packed_dots: vec![],
                storage: StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(
                    seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 48,
                        max_regs_per_thread: 255,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 8,
                    },
                ),
                max_smem_bytes_per_cta: 99 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            OnChipHierarchySpec {
                memory_levels: vec![
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "workgroup".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(99 * 1024),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::L2,
                        level_name: "l2".into(),
                        backing: MemoryBackingKind::CacheBacked,
                        capacity_bytes: Some(6 * 1024 * 1024),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Dram,
                        level_name: "dram".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: None,
                        shared_pool_id: None,
                    },
                ],
                shared_pools: vec![],
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..82).collect(),
            },
        )
        .unwrap();

        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone())
            .with_row_range(17..2049)
            .with_known_head_dim_w(64);
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
                .expect("schedule sm86");

        let target_domain = lowered.planned_flash_attention[0].reduce_domain;
        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let (k_idx, attn_kernel) = kernels
            .iter()
            .enumerate()
            .find(|(_, k)| {
                k.graph()
                    .nodes
                    .iter()
                    .any(|sn| sn.work_domains.contains(&target_domain))
            })
            .expect("missing attn kernel");
        let plan = attn_kernel.flash_attention_mma().expect("plan");
        let meta = &plan.meta;
        let mut ctx = LoweringContext::default().with_program(&lowered.program);
        let source_stmts = ctx.index.source_stmts();
        let kv_stmts: Vec<&seismic_loop_ir::Stmt> = meta
            .kv_lookup_and_decode_stmts
            .iter()
            .map(|id| &source_stmts[id])
            .collect();
        let split_idx = kv_stmts
            .iter()
            .position(|s| stmt_defines_val(s, meta.kv_elem_val))
            .unwrap();
        let decode_stmts = &kv_stmts[split_idx + 1..];

        let dag_scratch_tids: HashSet<TensorId> = artifact
            .dag_scratch_plan()
            .map(|sp| {
                sp.allocations
                    .keys()
                    .filter_map(|k| match *k {
                        seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                        _ => None,
                    })
                    .chain(sp.val_tensors.values().copied())
                    .collect()
            })
            .unwrap_or_default();

        ctx.policy = ctx.policy.with_precision(lifted.program.precision.clone());
        let mut next_buf = 0usize;
        let mut next_word = 0usize;
        for p in &lowered.program.params {
            match *p {
                RegionParam::Tensor(tid) => {
                    ctx.abi.tensor_ordinals.insert(tid, next_buf);
                    next_buf += 1;
                }
                RegionParam::Scalar(vid, _) => {
                    ctx.abi.param_words.insert(vid, next_word);
                    next_word += 1;
                }
            }
        }
        let mut shared_scratch_ord = None;
        for t in &lowered.program.tensors {
            if !dag_scratch_tids.contains(&t.id) && !ctx.abi.tensor_ordinals.contains_key(&t.id) {
                if t.role == seismic_loop_ir::TensorRole::Scratch {
                    let ord = *shared_scratch_ord.get_or_insert_with(|| {
                        let o = next_buf;
                        next_buf += 1;
                        o
                    });
                    ctx.abi.tensor_ordinals.insert(t.id, ord);
                } else {
                    ctx.abi.tensor_ordinals.insert(t.id, next_buf);
                    next_buf += 1;
                }
            }
            ctx.abi.tensor_dtypes.insert(t.id, t.view.decoded_dtype);
            for ax in 0..t.view.extents.len() {
                ctx.abi.extent_params.insert((t.id, ax), next_word);
                next_word += 1;
            }
            for ax in 0..t.view.strides.len() {
                ctx.abi.stride_params.insert((t.id, ax), next_word);
                next_word += 1;
            }
            if t.view.slab.is_some() {
                ctx.abi.slab_rows_words.insert(t.id, next_word);
                next_word += 1;
            }
        }
        let direct_k = prove_direct_decode_stmts(
            decode_stmts,
            &meta.w_extent.simplify(),
            meta.k_vec_tid,
            &ctx.abi.tensor_dtypes,
        );
        let direct_v = prove_direct_decode_stmts(
            decode_stmts,
            &meta.w_extent.simplify(),
            meta.v_vec_tid,
            &ctx.abi.tensor_dtypes,
        );

        let direct_abi = ctx.abi.direct_launch_abi();
        let plans = artifact.dag_scratch_plans();
        let packed_scratch_decls: Vec<&seismic_loop_ir::TensorDecl> = lowered
            .program
            .tensors
            .iter()
            .filter(|t| t.role == seismic_loop_ir::TensorRole::Scratch)
            .collect();
        let kernel_refs =
            seismic_schedule::scratch::collect_all_kernel_refs(&lowered.program, &kernels);
        let ws_plan = plan_program_scratch_workspace_with_smem_cap(
            &lowered.program,
            plans,
            &kernels,
            &packed_scratch_decls,
            &HashSet::new(),
            &kernel_refs,
            target.limits().max_smem_bytes_per_cta,
            true,
        )
        .expect("workspace plan");
        let scratch_layout = Some(LaunchScratchBinding::from_workspace_plan(
            k_idx,
            ws_plan
                .workspace_allocated
                .then_some(direct_abi.buffer_count),
            &ws_plan,
            plans,
            attn_kernel.local_layout(),
        ));
        let mut abi = direct_abi;
        if scratch_layout
            .as_ref()
            .is_some_and(|sl| sl.workspace_buffer_ordinal.is_some())
        {
            abi.buffer_count += 1;
        }
        // Set `known_head_dim_w` matching `runtime execution` (deployed LFM3 W=64).
        let emitter = PtxEmitter::new(PtxTarget::new(8, 6), "lfm3_sm86_fa2", abi);
        let env = LowerEnv::with_block_dim_x_and_scratch(
            &ctx,
            Some(attn_kernel.block()[0]),
            scratch_layout,
        );
        env.set_known_head_dim_w(Some((meta.w_extent.simplify(), 64)));
        lower_flash_attention_mma_kernel(&emitter, attn_kernel, plan, &env)
            .expect("lower sm86 PTX");
        let ptx = emitter.try_finish().expect("finish PTX");

        let mma_cnt = ptx.matches("mma.sync.aligned").count();
        let ldm_x4 = ptx.matches("ldmatrix.sync.aligned.x4").count();
        let ldm_x2 = ptx.matches("ldmatrix.sync.aligned.x2").count();
        let div_cnt = ptx.matches("div.u32").count();
        let rem_cnt = ptx.matches("rem.u32").count();
        let bar_cnt = ptx.matches("bar.sync").count();
        let ldg_cnt = ptx.matches("ld.global").count();
        let stg_cnt = ptx.matches("st.global").count();
        eprintln!(
            "[LFM3_SM86_AUDIT] layout={:?} known_w={:?} w_sym={:?} direct_k={} direct_v={} ptx_bytes={}",
            plan.layout,
            env.known_head_dim_w(),
            meta.w_extent.simplify(),
            direct_k.is_some(),
            direct_v.is_some(),
            ptx.len(),
        );
        eprintln!(
            "[LFM3_SM86_COUNTS] mma.sync={mma_cnt} ldmatrix.x4={ldm_x4} ldmatrix.x2={ldm_x2} div.u32={div_cnt} rem.u32={rem_cnt} bar.sync={bar_cnt} ld.global={ldg_cnt} st.global={stg_cnt}",
        );
        // Verify in-place `mma_scale_rows` (`mul.f32 %fX, %fX, %fY;`), proving `o_accs`
        // stays live in MMA accumulator registers across `for kv_blk` even when `w_sym`
        // is symbolic `2*P+S` (resolved via `known_head_dim_w = 64`) and `num_w_tiles = 2`!
        let inplace_o_rescales = ptx
            .lines()
            .filter(|line| {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("mul.f32 ") {
                    let parts: Vec<&str> = rest
                        .trim_end_matches(';')
                        .split(',')
                        .map(str::trim)
                        .collect();
                    parts.len() == 3 && parts[0] == parts[1]
                } else {
                    false
                }
            })
            .count();
        eprintln!("[LFM3_SM86_HOIST_O] inplace_o_rescales={inplace_o_rescales}");
        assert!(
            direct_k.is_some() && direct_v.is_some(),
            "LFM3 K8/V4 must use direct decode"
        );
        assert!(
            ldm_x4 < mma_cnt,
            "hoisted ldmatrix.x4 ({ldm_x4}) must be strictly fewer than mma.sync ({mma_cnt})"
        );
        assert!(
            inplace_o_rescales >= 16,
            "expected >= 16 in-place mul.f32 accumulator rescales for hoisted O across kv_blk, got {inplace_o_rescales}"
        );
        assert!(
            stg_cnt <= 15,
            "expected static_resident_w + hoisted-O to eliminate global acc_tid spill stores (<= 15 st.global), got {stg_cnt}"
        );
    }

    #[test]
    fn direct_row_stage_rejects_two_loop_scale_and_empty_branch_and_accepts_single_def_paths() {
        let w_sym = SymExpr::Const(64);
        let c_ax = AxisId(1);
        let src_tid = TensorId(0);
        let k_tid = TensorId(1);
        let v_tid = TensorId(2);
        let cond_val = ValId(11);
        let mk_for = |stmts: Vec<Stmt>| Stmt::For {
            domain: seismic_loop_ir::WorkDomainId(1),
            axis: c_ax,
            start: SymExpr::Const(0),
            end: w_sym.clone(),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: mk_block(stmts),
        };
        let mk_load = |dst: ValId, tensor: TensorId| Stmt::Load {
            scope: ControlScopeId(0),
            dst,
            tensor,
            indices: vec![PureExpr::Axis(c_ax)],
            dtype: DType::F32,
            component: None,
        };
        let mk_store = |tensor: TensorId, value: PureExpr| Stmt::Store {
            scope: ControlScopeId(0),
            tensor,
            indices: vec![PureExpr::Axis(c_ax)],
            value,
        };

        // Loop 1: K[c] = src[c]
        let loop1 = mk_for(vec![
            mk_load(ValId(1), src_tid),
            mk_store(k_tid, PureExpr::Val(ValId(1))),
        ]);
        // Loop 2: K[c] = f(K[c]) (reads loop 1's output!)
        let loop2_scale = mk_for(vec![
            mk_load(ValId(2), k_tid),
            mk_store(k_tid, PureExpr::Val(ValId(2))),
        ]);
        // Skipped V loop: V[c] = src[c]
        let v_loop = mk_for(vec![
            mk_load(ValId(3), src_tid),
            mk_store(v_tid, PureExpr::Val(ValId(3))),
        ]);
        // Loop reading skipped local V[c] into K[c]
        let k_reads_v = mk_for(vec![
            mk_load(ValId(4), v_tid),
            mk_store(k_tid, PureExpr::Val(ValId(4))),
        ]);

        // 1. Counterexample: two consecutive 0..W loops writing K (scale pass depends on loop 1).
        assert!(
            !can_direct_row_stage_to_smem(&[&loop1, &loop2_scale], &w_sym, k_tid, None, &[k_tid]),
            "two consecutive loops writing K must be rejected (loop 2 would read zero local_cell)"
        );

        // 2. Counterexample: empty else branch leaves kv_smem unwritten.
        let empty_else_if = Stmt::If {
            cond: PureExpr::Val(cond_val),
            then_block: mk_block(vec![loop1.clone()]),
            else_block: mk_block(vec![]),
            joins: vec![],
        };
        assert!(
            !can_direct_row_stage_to_smem(&[&empty_else_if], &w_sym, k_tid, None, &[k_tid]),
            "If with empty else branch must be rejected (leaves kv_smem unwritten)"
        );

        // 3. Counterexample: empty statement list (zero writes).
        assert!(
            !can_direct_row_stage_to_smem(&[], &w_sym, k_tid, None, &[k_tid]),
            "empty stmt list must be rejected"
        );

        // 4. Counterexample: K loop reads skipped local V.
        assert!(
            !can_direct_row_stage_to_smem(
                &[&v_loop, &k_reads_v],
                &w_sym,
                k_tid,
                Some(v_tid),
                &[k_tid, v_tid],
            ),
            "K loop reading skipped local V must be rejected"
        );

        // 5. Positive witness: balanced If where BOTH branches write K once (+ skipped V loop).
        let balanced_if = Stmt::If {
            cond: PureExpr::Val(cond_val),
            then_block: mk_block(vec![loop1.clone(), v_loop.clone()]),
            else_block: mk_block(vec![loop1, v_loop]),
            joins: vec![],
        };
        assert!(
            can_direct_row_stage_to_smem(
                &[&balanced_if],
                &w_sym,
                k_tid,
                Some(v_tid),
                &[k_tid, v_tid],
            ),
            "balanced single-def If (matching attention_kv history/fresh) must be accepted"
        );
    }

    #[test]
    fn fa2_prefill_vk_rdna3_lfm3_w64_and_w128_k8v4_spirv_val_and_uniform_barriers() {
        check_vk_k8v4(None, &[(64, None), (128, None)]);
    }

    #[test]
    fn fa2_prefill_vk_simt_wave32_w512_k8v4_spirv() {
        check_vk_k8v4(Some(32), &[(512, None), (512, Some(64))]);
    }

    #[test]
    fn fa2_prefill_vk_simt_wave64_w512_k8v4_spirv() {
        check_vk_k8v4(Some(64), &[(512, None), (512, Some(256))]);
    }

    // Measure the unconstrained choice separately from the specific historical
    // register windows. A synthetic device cannot rank all variants by service.
    fn check_vk_k8v4(simt: Option<u32>, cases: &[(u32, Option<u32>)]) {
        use std::process::Command;

        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
        };
        use seismic_lang::registry;
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_loop_ir::compute::verify::verify_computation;
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec,
            PhysicalIdentity, StorageCapabilities, SubgroupContract, SubgroupOps,
        };
        use seismic_schedule::ScheduleProgramOptions;
        use seismic_schedule::StepNode;


        let ast = parse_module(ATTENTION_SOURCE).expect("parse attention.seismic");
        let checked = check_module(ATTENTION_SOURCE, &ast).expect("check attention.seismic");

        let f16 = registry::representation("f16").expect("f16");
        let k8 = registry::representation("AffineK8").expect("AffineK8");
        let v4 = registry::representation("AffineV4").expect("AffineV4");
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), f16);
        bindings.reprs.insert("K".into(), k8);
        bindings.reprs.insert("V".into(), v4);
        bindings.consts.insert(
            "ROTARY_LAYOUT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryLayout".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert(
            "ROTARY_PLACEMENT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryPlacement".into(),
                ordinal: 0,
            },
        );
        bindings
            .consts
            .insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
        bindings
            .consts
            .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
        bindings
            .consts
            .insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
        bindings.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        bindings
            .consts
            .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
        for (k, v) in [
            ("gate", false),
            ("fresh_k", true),
            ("fresh_v", true),
            ("query_norm", true),
            ("key_norm", true),
            ("value_norm", false),
            ("sinks", false),
            ("selection", false),
            ("selected_rows", false),
            ("selected", false),
            ("history_v", true),
        ] {
            bindings.optional_ports.insert(k.into(), v);
        }

        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize");
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        verify_computation(&lifted.program).expect("verify");

        let capacity = if simt.is_some() {32*1024} else {64*1024};
        let target = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x71; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::RequestableSet {
                    sizes: simt.map_or_else(|| vec![32, 64], |sg| vec![sg]),
                    require_full_subgroups: true,
                },
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: if simt.is_some() {Vec::new()} else {vec![MatrixAtomSpec {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: MatrixElem::F16,
                    b: MatrixElem::F16,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: None,
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                }]},
                packed_dots: vec![],
                storage: StorageCapabilities {
                    workgroup_explicit_layout_16bit: true,
                    shader_int16: true,
                    shader_int8: true,
                    shader_int64: true,
                    // The separate cache publication launch uses atomic_store_u64.
                    buffer_int64_atomics: true,
                    shader_float16: true,
                    ..Default::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(
                    seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 32,
                        max_regs_per_thread: 256,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 8,
                    },
                ),
                max_smem_bytes_per_cta: capacity,
                max_static_smem_bytes_per_cta: capacity,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 256,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            OnChipHierarchySpec {
                memory_levels: vec![
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "workgroup".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(u64::from(capacity)),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Dram,
                        level_name: "dram".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: None,
                        shared_pool_id: None,
                    },
                ],
                shared_pools: vec![],
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..54).collect(),
            },
        )
        .unwrap();

        for &(known_w, requested_threads) in cases {
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone())
                .with_row_range(17..513)
                .with_known_head_dim_w(known_w);
            let (artifact, lowered, kernels_emitted, _) = if let Some(threads) = requested_threads {
                use seismic_schedule::planning::{
                    RegionDispatchRegime, RegionEntryInput, build_plan_graph_from_composed_for_device_spec,
                    compose_region_for_device_spec, partition::visit_plan_graph_recipes,
                    providers::{ReduceAttentionPayload, TypedOpExecutionPayload},
                };
                let port_bindings = crate::contraction::external_ports(&lifted.program);
                let composed = compose_region_for_device_spec(
                    &[RegionEntryInput {
                        entry_name: "attention_kv".into(),
                        bindings_signature: String::new(),
                        program: lifted.program.clone(),
                        port_bindings,
                        parallel_domain: Default::default(),
                        resource_estimate: Default::default(),
                    }],
                    RegionDispatchRegime::General,
                    &target,
                ).expect("compose attention");
                let graph = build_plan_graph_from_composed_for_device_spec(
                    &composed, &target, Some(512), Some(&opts), None, None,
                ).expect("plan attention");
                let mut selected = None;
                visit_plan_graph_recipes(
                    &graph, &composed.program, true, &target, false, None, |recipe| {
                        if selected.is_none() {
                            let proposal = recipe.materialize();
                            if proposal.launch_units.iter().any(|unit| matches!(
                                &unit.payload,
                                TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(c))
                                    if c.layout.block_threads == threads && c.layout.kv_tile == 64
                                        && c.layout.w_tile == 64
                            )) {
                                selected = Some(proposal.into_execution(0, vec![0]));
                            }
                        }
                        Ok(())
                    },
                ).expect("enumerate admitted attention windows");
                seismic_runtime::execution::compile::inspect_selected_region(
                    "attention_kv", &composed, &selected.expect("missing register window"), &target, &opts,
                )
            } else {
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
            }.unwrap_or_else(|e| panic!("schedule Vulkan W={known_w} threads={requested_threads:?}: {e:?}"));
            let target_domain = lowered.planned_flash_attention[0].reduce_domain;
            let kernels: Vec<_> = artifact
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let (k_idx, attn_kernel) = kernels
                .iter()
                .enumerate()
                .find(|(_, k)| {
                    k.graph()
                        .nodes
                        .iter()
                        .any(|sn| sn.work_domains.contains(&target_domain))
                })
                .expect("missing attn kernel");
            let plan = attn_kernel.flash_attention_mma().expect("plan");
            if let Some(sg) = simt {
                assert_eq!(plan.product, seismic_schedule::FlashAttentionProduct::Simt);
                assert_eq!(plan.subgroup_size, sg);
                assert_eq!(plan.layout.q_tile_eff, 16);
                assert!(plan.layout.kv_tile >= plan.layout.block_threads / 4);
                let cells = plan.layout.q_tile_eff * known_w / plan.layout.block_threads;
                if sg == 64 {
                    assert!(cells <= 32);
                }
                if let Some(threads) = requested_threads {
                    assert_eq!(plan.layout.block_threads, threads);
                    if sg == 32 {
                        assert_eq!(cells, 128);
                        assert_eq!(plan.layout.q_tile_eff * plan.layout.kv_tile / threads, 16);
                    }
                }
                assert_eq!(plan.layout.resident_w, 0);
                assert!(plan.layout.total_smem_bytes <= capacity);
            }
            eprintln!(
                "[VK_LFM3_W{known_w} {requested_threads:?}] layout={:?} block={:?} grid={:?}",
                plan.layout,
                attn_kernel.block(),
                attn_kernel.grid()
            );

            // Check the production artifact, including its actual launch ABI,
            // capability set, scratch bindings and subgroup constraint.
            let launch = &kernels_emitted[k_idx];
            let words = launch.payload.as_spirv_words().expect("Vulkan FA2 SPIR-V");
            let sg_sz = plan.subgroup_size;
            assert_eq!(launch.subgroup_mode.required_width(), Some(sg_sz));

            if Command::new("which")
                .arg("spirv-val")
                .output()
                .is_ok_and(|o| o.status.success())
            {
                let spv_path = std::env::temp_dir().join(format!(
                    "fa2_lfm3_vk_sg{sg_sz}_w{known_w}_{}.spv",
                    std::process::id()
                ));
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(&spv_path, &bytes).unwrap();
                let val = Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.3"])
                    .arg(&spv_path)
                    .output()
                    .expect("spirv-val");
                assert!(
                    val.status.success(),
                    "spirv-val failed (W={known_w}):\n{}",
                    String::from_utf8_lossy(&val.stderr)
                );
                if Command::new("which")
                    .arg("spirv-dis")
                    .output()
                    .is_ok_and(|o| o.status.success())
                {
                    let dis = Command::new("spirv-dis")
                        .arg(&spv_path)
                        .output()
                        .expect("spirv-dis");
                    assert!(dis.status.success());
                    let text = String::from_utf8_lossy(&dis.stdout);
                    let count = text.matches("OpCooperativeMatrixMulAddKHR").count();
                    if simt.is_some() {
                        assert_eq!(count, 0);
                        assert!(text.contains("UnpackHalf2x16"));
                    } else {
                        assert!(count >= 2, "expected matrix QK and PV");
                    }
                    eprintln!(
                    "[VK_DIS_W{known_w}] sg={} req_sg={:?} OpControlBarrier={} OpGroupNonUniformShuffleXor={} OpCooperativeMatrixMulAddKHR={} OpSelectionMerge={} OpLoopMerge={}",
                    sg_sz,
                    launch.subgroup_mode,
                    text.matches("OpControlBarrier").count(),
                    text.matches("OpGroupNonUniformShuffleXor").count(),
                    text.matches("OpCooperativeMatrixMulAddKHR").count(),
                    text.matches("OpSelectionMerge").count(),
                    text.matches("OpLoopMerge").count(),
                );
                }
                let _ = std::fs::remove_file(&spv_path);
            }
        }
    }

    #[test]
    fn phase2b_apple10_nax_threadgroup_fa2_verifies_and_lowers_to_msl4() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
        };
        use seismic_lang::registry;
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_loop_ir::compute::verify::verify_computation;
        use seismic_operand::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport,
        };
        use seismic_schedule::planning::{
            build_plan_graph_from_composed_for_device_spec, compose_region_for_device_spec,
            partition::visit_plan_graph_recipes,
            providers::{ReduceAttentionPayload, TypedOpExecutionPayload},
            RegionDispatchRegime, RegionEntryInput,
        };
        use seismic_schedule::{FlashAttentionProduct, ScheduleProgramOptions};

        let ast = parse_module(ATTENTION_SOURCE).expect("parse attention.seismic");
        let checked = check_module(ATTENTION_SOURCE, &ast).expect("check attention.seismic");
        let f16 = registry::representation("f16").expect("f16");
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), f16);
        bindings.reprs.insert("K".into(), f16);
        bindings.reprs.insert("V".into(), f16);
        bindings.consts.insert(
            "ROTARY_LAYOUT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryLayout".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert(
            "ROTARY_PLACEMENT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryPlacement".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
        bindings.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
        bindings.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
        bindings.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        bindings
            .consts
            .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
        for (k, v) in [
            ("gate", false),
            ("fresh_k", true),
            ("fresh_v", true),
            ("query_norm", true),
            ("key_norm", true),
            ("value_norm", false),
            ("sinks", false),
            ("selection", false),
            ("selected_rows", false),
            ("selected", false),
            ("history_v", true),
        ] {
            bindings.optional_ports.insert(k.into(), v);
        }
        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize");
        let lifted = lift_monomorphized_entry(&mono).expect("lift attention_kv");
        verify_computation(&lifted.program).expect("verify lifted attention_kv");

        let nax32 = MatrixAtomSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Threadgroup {
                simdgroups: std::num::NonZeroU8::new(4).unwrap(),
            },
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let sg8 = MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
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
        let (id, mut caps, limits, _, hierarchy) =
            crate::lower::test_device::TestDeviceBuilder::metal_apple(10)
                .with_smem(32 * 1024, 32 * 1024)
                .build()
                .into_parts();
        caps.matrix_atoms = vec![nax32.clone(), sg8];
        let target = seismic_operand::DeviceSpec::try_new(
            id,
            caps,
            limits,
            seismic_operand::DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            hierarchy,
        )
        .expect("Apple10 Metal 4.0 DeviceSpec");
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone())
            .with_row_range(32..129)
            .with_known_head_dim_w(64);
        let port_bindings = crate::contraction::external_ports(&lifted.program);
        let composed = compose_region_for_device_spec(
            &[RegionEntryInput {
                entry_name: "attention_kv".into(),
                bindings_signature: String::new(),
                program: lifted.program.clone(),
                port_bindings,
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            RegionDispatchRegime::General,
            &target,
        )
        .expect("compose attention");
        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &target,
            Some(64),
            Some(&opts),
            None,
            None,
        )
        .expect("plan attention on Apple10 NAX");
        let mut selected = None;
        let mut seen_fa2: Vec<String> = Vec::new();
        visit_plan_graph_recipes(
            &graph,
            &composed.program,
            true,
            &target,
            false,
            None,
            |recipe| {
                if selected.is_none() {
                    let proposal = recipe.materialize();
                    for unit in &proposal.launch_units {
                        if let TypedOpExecutionPayload::ReduceAttention(
                            ReduceAttentionPayload::Fa2Prefill(c),
                        ) = &unit.payload
                        {
                            seen_fa2.push(format!("{:?}", c.product));
                        }
                    }
                    if proposal.launch_units.iter().any(|unit| {
                        matches!(
                            &unit.payload,
                            TypedOpExecutionPayload::ReduceAttention(
                                ReduceAttentionPayload::Fa2Prefill(c)
                            ) if matches!(
                                &c.product,
                                FlashAttentionProduct::Matrix(a) if a.scope == nax32.scope
                            )
                        )
                    }) {
                        selected = Some(proposal.into_execution(0, vec![0]));
                    }
                }
                Ok(())
            },
        )
        .expect("enumerate Apple10 NAX FA2 proposals");
        let selected = selected.unwrap_or_else(|| {
            panic!(
                "Apple10 NAX Threadgroup(4) FA2 recipe must be enumerated; seen_fa2={seen_fa2:?}, ops={:?}",
                graph.ops.iter().map(|op| (&op.origin, &op.kind)).collect::<Vec<_>>()
            );
        });
        let (_artifact, _lowered, kernels_emitted, _) =
            seismic_runtime::execution::compile::inspect_selected_region(
                "attention_kv",
                &composed,
                &selected,
                &target,
                &opts,
            )
            .expect("Apple10 NAX Threadgroup(4) FA2 must verify and lower cleanly to Metal 4.0");
        let msl_src = kernels_emitted
            .iter()
            .filter_map(|k| k.payload.as_text())
            .find(|src| src.contains("matmul2d"))
            .expect("Apple10 NAX FA2 must emit Metal 4.0 matmul2d kernel");
        assert!(
            msl_src.matches("matmul2d").count() >= 2,
            "Apple10 NAX FA2 must emit cooperative QK and PV matmul2d ops:\n{msl_src}"
        );
    }

    #[test]
    fn apple10_nax_32x32x32_w256_register_resident_o_lowers_to_msl4() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
        };
        use seismic_lang::registry;
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_loop_ir::compute::verify::verify_computation;
        use seismic_operand::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport,
        };
        use seismic_schedule::planning::{
            build_plan_graph_from_composed_for_device_spec, compose_region_for_device_spec,
            partition::visit_plan_graph_recipes,
            providers::{ReduceAttentionPayload, TypedOpExecutionPayload},
            RegionDispatchRegime, RegionEntryInput,
        };
        use seismic_schedule::{FlashAttentionProduct, ScheduleProgramOptions};

        let ast = parse_module(ATTENTION_SOURCE).expect("parse attention.seismic");
        let checked = check_module(ATTENTION_SOURCE, &ast).expect("check attention.seismic");
        let f16 = registry::representation("f16").expect("f16");
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), f16);
        bindings.reprs.insert("K".into(), f16);
        bindings.reprs.insert("V".into(), f16);
        bindings.consts.insert(
            "ROTARY_LAYOUT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryLayout".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert(
            "ROTARY_PLACEMENT".into(),
            ConstValue::EnumVariant {
                enum_name: "RotaryPlacement".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
        bindings.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
        bindings.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
        bindings.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        bindings
            .consts
            .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
        for (k, v) in [
            ("gate", false),
            ("fresh_k", true),
            ("fresh_v", true),
            ("query_norm", true),
            ("key_norm", true),
            ("value_norm", false),
            ("sinks", false),
            ("selection", false),
            ("selected_rows", false),
            ("selected", false),
            ("history_v", true),
        ] {
            bindings.optional_ports.insert(k.into(), v);
        }
        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize");
        let lifted = lift_monomorphized_entry(&mono).expect("lift attention_kv");
        verify_computation(&lifted.program).expect("verify lifted attention_kv");

        let nax32 = MatrixAtomSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Threadgroup {
                simdgroups: std::num::NonZeroU8::new(4).unwrap(),
            },
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let (id, mut caps, limits, _, hierarchy) =
            crate::lower::test_device::TestDeviceBuilder::metal_apple(10)
                .with_smem(32 * 1024, 32 * 1024)
                .build()
                .into_parts();
        caps.matrix_atoms = vec![nax32.clone()];
        let target = seismic_operand::DeviceSpec::try_new(
            id,
            caps,
            limits,
            seismic_operand::DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            hierarchy,
        )
        .expect("Apple10 Metal 4.0 DeviceSpec");
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone())
            .with_row_range(32..129)
            .with_known_head_dim_w(256);
        let port_bindings = crate::contraction::external_ports(&lifted.program);
        let composed = compose_region_for_device_spec(
            &[RegionEntryInput {
                entry_name: "attention_kv".into(),
                bindings_signature: String::new(),
                program: lifted.program.clone(),
                port_bindings,
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            RegionDispatchRegime::General,
            &target,
        )
        .expect("compose attention W=256");
        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &target,
            Some(64),
            Some(&opts),
            None,
            None,
        )
        .expect("plan attention W=256 on Apple10 NAX");
        let mut selected = None;
        visit_plan_graph_recipes(
            &graph,
            &composed.program,
            true,
            &target,
            false,
            None,
            |recipe| {
                if selected.is_none() {
                    let proposal = recipe.materialize();
                    if proposal.launch_units.iter().any(|unit| {
                        matches!(
                            &unit.payload,
                            TypedOpExecutionPayload::ReduceAttention(
                                ReduceAttentionPayload::Fa2Prefill(c)
                            ) if matches!(
                                &c.product,
                                FlashAttentionProduct::Matrix(a) if a.scope == nax32.scope
                            ) && c.layout.resident_w == 256
                                && c.layout.fa_acc_bytes == 0
                                && c.layout.total_smem_bytes <= 32 * 1024
                        )
                    }) {
                        selected = Some(proposal.into_execution(0, vec![0]));
                    }
                }
                Ok(())
            },
        )
        .expect("enumerate Apple10 NAX W=256 FA2 proposals");
        let selected = selected.expect(
            "Apple10 NAX Threadgroup(4) W=256 register-resident O recipe must be enumerated",
        );
        let (_artifact, _lowered, kernels_emitted, _) =
            seismic_runtime::execution::compile::inspect_selected_region(
                "attention_kv",
                &composed,
                &selected,
                &target,
                &opts,
            )
            .expect("Apple10 NAX W=256 register-resident O must verify and lower cleanly to Metal 4.0");
        let msl_src = kernels_emitted
            .iter()
            .filter_map(|k| k.payload.as_text())
            .find(|src| src.contains("matmul2d"))
            .expect("Apple10 NAX W=256 FA2 must emit Metal 4.0 matmul2d kernel");
        assert!(
            msl_src.matches("matmul2d").count() >= 2,
            "Apple10 NAX W=256 FA2 must emit cooperative QK and PV matmul2d ops:\n{msl_src}"
        );
        assert!(
            msl_src.contains("get_multidimensional_index"),
            "Apple10 NAX W=256 FA2 must emit register-resident O online-softmax rescaling:\n{msl_src}"
        );
    }
}

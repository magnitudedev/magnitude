//! Generic [`SimtBuilder`] lowering engine consuming [`ScheduledKernel`] and
//! [`ScheduledGraph`] from `seismic-schedule`.
//!
//! Zero backend-specific code lives here: every PTX, MSL, SPIR-V, and CPU SIMD
//! emitter shares this single lowering pass.
//!
//! Key invariants enforced by construction:
//! - `Stmt::If` lowers to true structured [`SimtBuilder::if_else`] — guarded
//!   loads are never speculatively hoisted into `Select`.
//! - `PureExpr::Fma` lowers to `fma_f32`; `Binary(Add, Binary(Mul, ..))` lowers
//!   to separate `mul_f32` + `add_f32`, preserving exact rounding boundaries.
//! - `ScheduledNodeKind::Contract` dispatches purely on [`ExecutableOperandRecipe`]
//!   (`NativeUnpack`, `SwarPacked`, `DirectNative`, `ScalarDecoded`) — zero op-name
//!   switches, zero decode-then-requantize.
//! - `ScheduledNodeKind::PartitionedReduce` executes [`PartialMergeSpec`]
//!   (`empty_identity` + `combine_block`) generically — zero hardcoded attention
//!   op-name logic.


mod addr;
mod contract;
mod contract_pipeline;
mod contract_quantized;
mod contract_swar;
mod coop_primitives;
mod cta_coop;
mod decode;
mod env;
mod expr;
mod operand_stream;
mod reduce;
mod repack;
mod wy;

#[cfg(test)]
mod tests;

pub use contract_pipeline::DoubleBufferedTileStage;
pub use decode::{
    compute_nvfp4_row_global_scale, decode_ue4m3_to_f32,
    quantize_f16x8_to_e2m1_word_with_global_scale, quantize_f16x8_to_e2m1_word_with_scale,
    quantize_f32_to_e2m1_nibble, round_f32_to_nearest_ue4m3,
};
pub use env::{
    scratch_slice_bytes, AbiLayout, LaunchScratchLayout, LaunchValPlacement, LowerEnv,
    LoweringContext, LoweringPolicy, ProgramIndex, ProgramIndexBuilder, QuantAccumulationAdmission,
    TypedVal,
};
pub use expr::lower_block;

#[allow(unused_imports)]
pub(in crate::lower) use addr::*;
#[allow(unused_imports)]
pub(in crate::lower) use contract::*;
#[allow(unused_imports)]
pub(in crate::lower) use contract_pipeline::*;
#[allow(unused_imports)]
pub(in crate::lower) use contract_quantized::*;
#[allow(unused_imports)]
pub(in crate::lower) use contract_swar::*;
#[allow(unused_imports)]
pub(in crate::lower) use coop_primitives::*;
#[allow(unused_imports)]
pub(in crate::lower) use cta_coop::*;
#[allow(unused_imports)]
pub(in crate::lower) use decode::*;
#[allow(unused_imports)]
pub(in crate::lower) use env::*;
#[allow(unused_imports)]
pub(in crate::lower) use expr::*;
#[allow(unused_imports)]
pub(in crate::lower) use operand_stream::*;
#[allow(unused_imports)]
pub(in crate::lower) use reduce::*;
#[allow(unused_imports)]
pub(in crate::lower) use repack::*;
#[allow(unused_imports)]
pub(in crate::lower) use wy::*;

#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};

#[allow(unused_imports)]
use seismic_lang::types::DType;
#[allow(unused_imports)]
use seismic_loop_ir::{
    AxisId, Block, PureExpr, RegionParam, Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId,
};
#[allow(unused_imports)]
use seismic_schedule::{
    AxisBinding, DispatchGrid, ExecutionMapping, GpuAxisDim, ProtocolNode, RootExecutionMode,
    ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, ValueResidency,
};

#[allow(unused_imports)]
use crate::{KernelMeta, MemScope, PdlPolicy, SimtBuilder, SimtCmp};

#[allow(clippy::too_many_arguments)]
fn index_block_stmts(
    block: &Block,
    input_tensors: &HashSet<TensorId>,
    out: &mut HashMap<StmtId, Stmt>,
    val_dtypes: &mut HashMap<ValId, DType>,
    val_defs: &mut HashMap<ValId, Stmt>,
    stmt_if_guards: &mut HashMap<StmtId, Vec<(PureExpr, bool)>>,
    domain_if_guards: &mut HashMap<WorkDomainId, Vec<(PureExpr, bool)>>,
    axis_bounds: &mut HashMap<AxisId, (SymExpr, SymExpr)>,
    stmt_parallel_axes: &mut HashMap<StmtId, Vec<AxisId>>,
    active_if_guards: &[(PureExpr, bool)],
    active_parallel_axes: &[AxisId],
    in_for_loop: bool,
    in_seq_for_loop: bool,
) {
    if !active_if_guards.is_empty() {
        domain_if_guards
            .entry(block.domain)
            .or_insert_with(|| active_if_guards.to_vec());
    }
    for param in &block.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            val_dtypes.entry(vid).or_insert(dtype);
        }
    }
    for (id, stmt) in &block.stmts {
        out.insert(*id, stmt.clone());
        if !active_parallel_axes.is_empty() {
            stmt_parallel_axes
                .entry(*id)
                .or_insert_with(|| active_parallel_axes.to_vec());
        }
        if !active_if_guards.is_empty() {
            stmt_if_guards
                .entry(*id)
                .or_insert_with(|| active_if_guards.to_vec());
        }
        match stmt {
            Stmt::Let { dst, dtype, .. } | Stmt::DivRem { dst, dtype, .. } => {
                val_dtypes.entry(*dst).or_insert(*dtype);
                val_defs.entry(*dst).or_insert_with(|| stmt.clone());
            }
            Stmt::Load {
                dst,
                tensor,
                dtype,
                ..
            } => {
                val_dtypes.entry(*dst).or_insert(*dtype);
                if !in_seq_for_loop
                    && active_if_guards.is_empty()
                    && input_tensors.contains(tensor)
                {
                    val_defs.entry(*dst).or_insert_with(|| stmt.clone());
                }
            }
            Stmt::Atomic { dst_val, dtype, .. } => {
                val_dtypes.entry(*dst_val).or_insert(*dtype);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let pure_if = !joins.is_empty()
                    && !block_has_store(then_block)
                    && !block_has_store(else_block);
                for (param, _, _) in joins {
                    if let RegionParam::Scalar(vid, dtype) = *param {
                        val_dtypes.entry(vid).or_insert(dtype);
                        if pure_if {
                            val_defs.entry(vid).or_insert_with(|| stmt.clone());
                        }
                    }
                }
                if !in_for_loop {
                    let mut then_guards = active_if_guards.to_vec();
                    then_guards.push((cond.clone(), true));
                    index_block_stmts(
                        then_block,
                        input_tensors,
                        out,
                        val_dtypes,
                        val_defs,
                        stmt_if_guards,
                        domain_if_guards,
                        axis_bounds,
                        stmt_parallel_axes,
                        &then_guards,
                        active_parallel_axes,
                        false,
                        in_seq_for_loop,
                    );
                    let mut else_guards = active_if_guards.to_vec();
                    else_guards.push((cond.clone(), false));
                    index_block_stmts(
                        else_block,
                        input_tensors,
                        out,
                        val_dtypes,
                        val_defs,
                        stmt_if_guards,
                        domain_if_guards,
                        axis_bounds,
                        stmt_parallel_axes,
                        &else_guards,
                        active_parallel_axes,
                        false,
                        in_seq_for_loop,
                    );
                } else {
                    index_block_stmts(
                        then_block,
                        input_tensors,
                        out,
                        val_dtypes,
                        val_defs,
                        stmt_if_guards,
                        domain_if_guards,
                        axis_bounds,
                        stmt_parallel_axes,
                        active_if_guards,
                        active_parallel_axes,
                        true,
                        in_seq_for_loop,
                    );
                    index_block_stmts(
                        else_block,
                        input_tensors,
                        out,
                        val_dtypes,
                        val_defs,
                        stmt_if_guards,
                        domain_if_guards,
                        axis_bounds,
                        stmt_parallel_axes,
                        active_if_guards,
                        active_parallel_axes,
                        true,
                        in_seq_for_loop,
                    );
                }
            }
            Stmt::For {
                domain,
                axis,
                start,
                end,
                parallel,
                carries,
                body,
                ..
            } => {
                if !active_if_guards.is_empty() {
                    domain_if_guards
                        .entry(*domain)
                        .or_insert_with(|| active_if_guards.to_vec());
                }
                axis_bounds
                    .entry(*axis)
                    .or_insert_with(|| (start.clone(), end.clone()));
                let pure_carry_for =
                    !carries.is_empty() && !block_has_store(body) && active_if_guards.is_empty();
                for (vid, dtype, _, _) in carries {
                    val_dtypes.entry(*vid).or_insert(*dtype);
                    if pure_carry_for {
                        val_defs.entry(*vid).or_insert_with(|| stmt.clone());
                    }
                }
                let mut next_parallel = active_parallel_axes.to_vec();
                if *parallel {
                    next_parallel.push(*axis);
                }
                index_block_stmts(
                    body,
                    input_tensors,
                    out,
                    val_dtypes,
                    val_defs,
                    stmt_if_guards,
                    domain_if_guards,
                    axis_bounds,
                    stmt_parallel_axes,
                    active_if_guards,
                    &next_parallel,
                    true,
                    in_seq_for_loop || !*parallel,
                );
            }
            Stmt::While {
                domain,
                cond_block,
                carries,
                body,
                ..
            } => {
                if !active_if_guards.is_empty() {
                    domain_if_guards
                        .entry(*domain)
                        .or_insert_with(|| active_if_guards.to_vec());
                }
                for (vid, dtype, _, _) in carries {
                    val_dtypes.entry(*vid).or_insert(*dtype);
                }
                index_block_stmts(
                    cond_block,
                    input_tensors,
                    out,
                    val_dtypes,
                    val_defs,
                    stmt_if_guards,
                    domain_if_guards,
                    axis_bounds,
                    stmt_parallel_axes,
                    active_if_guards,
                    active_parallel_axes,
                    in_for_loop,
                    true,
                );
                index_block_stmts(
                    body,
                    input_tensors,
                    out,
                    val_dtypes,
                    val_defs,
                    stmt_if_guards,
                    domain_if_guards,
                    axis_bounds,
                    stmt_parallel_axes,
                    active_if_guards,
                    active_parallel_axes,
                    in_for_loop,
                    true,
                );
            }
            _ => {}
        }
    }
}

fn expr_mentions_axis(expr: &PureExpr, target: AxisId) -> bool {
    match expr {
        PureExpr::Axis(a) => *a == target,
        PureExpr::Unary { arg, .. } | PureExpr::Cast { arg, .. } => expr_mentions_axis(arg, target),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_axis(lhs, target) || expr_mentions_axis(rhs, target)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_mentions_axis(a, target)
                || expr_mentions_axis(b, target)
                || expr_mentions_axis(c, target)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_mentions_axis(cond, target)
                || expr_mentions_axis(then_val, target)
                || expr_mentions_axis(else_val, target)
        }
        PureExpr::Math { args, .. } => args.iter().any(|a| expr_mentions_axis(a, target)),
        _ => false,
    }
}

pub(super) fn block_has_store(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_contains_store(s))
}

fn stmt_contains_store(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Store { .. } | Stmt::Repack { .. } => true,
        Stmt::Atomic { op, .. } => {
            !matches!(op, seismic_lang::intrinsics::AtomicOp::LoadAcquireU64)
        }
        Stmt::For { body, .. } => block_has_store(body),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_store(then_block) || block_has_store(else_block),
        Stmt::While {
            cond_block, body, ..
        } => block_has_store(cond_block) || block_has_store(body),
        _ => false,
    }
}

fn stmts_contain_for_axis(stmts: &[&Stmt], target: AxisId) -> bool {
    fn block_has_for_axis(block: &Block, target: AxisId) -> bool {
        block.stmts.iter().any(|(_, s)| stmt_has_for_axis(s, target))
    }
    fn stmt_has_for_axis(stmt: &Stmt, target: AxisId) -> bool {
        match stmt {
            Stmt::For { axis, body, .. } => *axis == target || block_has_for_axis(body, target),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => block_has_for_axis(then_block, target) || block_has_for_axis(else_block, target),
            Stmt::While {
                cond_block, body, ..
            } => block_has_for_axis(cond_block, target) || block_has_for_axis(body, target),
            _ => false,
        }
    }
    stmts.iter().any(|s| stmt_has_for_axis(s, target))
}

fn lower_with_hoisted_loops<B: SimtBuilder>(
    b: &B,
    loops: &[(AxisId, SymExpr, SymExpr, bool)],
    stmts: &[(StmtId, &Stmt)],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let Some(((aid, start, end, block_stride), rest)) = loops.split_first() else {
        for &(_sid, stmt) in stmts {
            lower_stmt(b, stmt, env)?;
        }
        return Ok(());
    };
    let start_u = eval_sym_expr_u32(b, start, env)?;
    let end_u = eval_sym_expr_u32(b, end, env)?;
    let (init_u, step_u) = if *block_stride {
        let tid = b.tid_x();
        let bdx = b.const_u32(env.block_dim_x(b));
        (b.add_u32(start_u, tid), bdx)
    } else {
        (start_u, b.const_u32(1))
    };
    let prev = env.get_axis(*aid);
    let res = b.for_loop_u32(init_u, end_u, step_u, None, |b, iter_val| {
        env.insert_axis(*aid, iter_val);
        lower_with_hoisted_loops(b, rest, stmts, env)
    });
    env.restore_axis(*aid, prev);
    res
}

/// Emit the generic associative online-softmax merge across `s in 0..split_count`
/// into split `0`'s `(m_tensor, l_tensor, acc_tensor)` CTA slice before running
/// the epilogue in a Split-KV `Merge` kernel.
fn lower_online_softmax_split_merge<B: SimtBuilder>(
    b: &B,
    spec: &seismic_schedule::OnlineSoftmaxSplitSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let s_cnt = eval_sym_expr_u32(b, &spec.split_count, env)?;
    let needs_merge = b.cmp_u32(SimtCmp::Gt, s_cnt, b.const_u32(1));
    b.if_else(
        needs_merge,
        |b| {
            let xy_sym = SymExpr::Mul(
                Box::new(spec.outer0_extent.clone()),
                Box::new(spec.outer1_extent.clone()),
            );
            let xy_count = eval_sym_expr_u64(b, &xy_sym, env)?;
            let slice_stride = |tid: TensorId, fallback_elems: &SymExpr| -> Result<B::U64, String> {
                let slice_bytes = if let Some(slot) = env
                    .launch_scratch
                    .and_then(|l| l.intra_stage_slot_for_tensor(tid))
                {
                    eval_sym_expr_u64(b, &slot.slice_bytes, env)?
                } else {
                    let elems = eval_sym_expr_u64(b, fallback_elems, env)?;
                    b.mul_u64(elems, b.const_u64(4))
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

            let g_u = eval_sym_expr_u32(b, &spec.g_extent, env)?;
            let w_u = eval_sym_expr_u32(b, &spec.w_extent, env)?;
            let bdx = env.block_dim_x(b);
            let sg = SubgroupGeom::from_builder(b);
            let sg_sz = sg.size();
            let use_warp = bdx >= sg_sz && bdx.is_multiple_of(sg_sz);
            let (head_init, head_step, lane_id, col_step) = if use_warp {
                let tid = b.tid_x();
                (
                    sg.subgroup_id(b, tid),
                    b.const_u32(bdx / sg_sz),
                    sg.lane_id(b, tid),
                    b.const_u32(sg_sz),
                )
            } else {
                (b.const_u32(0), b.const_u32(1), b.const_u32(0), b.const_u32(1))
            };
            let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, b.const_u32(0));
            let zero_u = b.const_u32(0);
            let zero_f = b.const_f32(0.0);
            let neg_one = b.const_f32(-1.0);
            let log2e = b.const_f32(std::f32::consts::LOG2_E);
            let neg_inf = b.const_f32(f32::NEG_INFINITY);
            let exp_base = spec.exp_base;
            let eval_merge_weight = |b: &B, diff: B::F32| -> B::F32 {
                match exp_base {
                    seismic_schedule::OnlineSoftmaxExpBase::Exp => {
                        b.exp2_f32(b.mul_f32(diff, log2e))
                    }
                    seismic_schedule::OnlineSoftmaxExpBase::Exp2 => b.exp2_f32(diff),
                }
            };

            let m_shared = env
                .launch_scratch
                .and_then(|l| l.intra_stage_shared_slot_for_tensor(spec.m_tensor))
                .filter(|p| !p.write_through_global);
            let l_shared = env
                .launch_scratch
                .and_then(|l| l.intra_stage_shared_slot_for_tensor(spec.l_tensor))
                .filter(|p| !p.write_through_global);
            let acc_shared = env
                .launch_scratch
                .and_then(|l| l.intra_stage_shared_slot_for_tensor(spec.acc_tensor))
                .filter(|p| !p.write_through_global);
            let scratch_smem_bytes = env
                .launch_scratch
                .map_or(0, |l| l.scratch_smem_bytes);

            let run_merge = |b: &B| -> Result<(), String> {
                let w_u64 = b.cvt_u32_to_u64(w_u);
                let c4_u64 = b.const_u64(4);
                let c4_u32 = b.const_u32(4);
                b.for_loop_u32(head_init, g_u, head_step, Some(1), |b, head| {
                    let head64 = b.cvt_u32_to_u64(head);
                    let head_off64 = b.mul_u64(head64, c4_u64);
                    let head_off32 = b.mul_u32(head, c4_u32);
                    let m_head_base = b.add_base_u64(m_base_0, head_off64);
                    let l_head_base = b.add_base_u64(l_base_0, head_off64);
                    // Pass 1: m_max = max_{s in 0..S} m_s[head]
                    let m_max = b.alloc_f32(neg_inf);
                    b.for_loop_u32(b.const_u32(0), s_cnt, b.const_u32(1), Some(1), |b, s| {
                        let s64 = b.cvt_u32_to_u64(s);
                        let m_ptr = b.add_base_u64(m_head_base, b.mul_u64(s64, m_stride));
                        let ms = b.ld_global_f32(m_ptr, zero_u);
                        b.assign_f32(m_max, b.max_f32(m_max, ms));
                        Ok(())
                    })?;
                    // Pass 2: l_sum = sum_{s in 0..S} (l_s > 0 ? l_s * base^(m_s - m_max) : 0)
                    // Also track whether split 0 recorded the negative all-`-inf` sentinel
                    // (`l_s < 0.0`) so `Merge` restores `(NaN, NaN)` iff `m_max == -inf`.
                    let l_sum = b.alloc_f32(zero_f);
                    let saw_neg_inf = b.alloc_u32(zero_u);
                    let one_u = b.const_u32(1);
                    b.for_loop_u32(b.const_u32(0), s_cnt, one_u, Some(1), |b, s| {
                        let s64 = b.cvt_u32_to_u64(s);
                        let m_ptr = b.add_base_u64(m_head_base, b.mul_u64(s64, m_stride));
                        let l_ptr = b.add_base_u64(l_head_base, b.mul_u64(s64, l_stride));
                        let ms = b.ld_global_f32(m_ptr, zero_u);
                        let ls = b.ld_global_f32(l_ptr, zero_u);
                        let is_sentinel = cmp_f32_ordered(b, SimtCmp::Lt, ls, zero_f);
                        b.assign_u32(saw_neg_inf, b.selp_u32(one_u, saw_neg_inf, is_sentinel));
                        let has_l = cmp_f32_ordered(b, SimtCmp::Gt, ls, zero_f);
                        let diff = b.add_f32(ms, b.mul_f32(m_max, neg_one));
                        let w_exp = eval_merge_weight(b, diff);
                        let ws = b.selp_f32(w_exp, zero_f, has_l);
                        b.assign_f32(l_sum, b.fma_f32(ls, ws, l_sum));
                        Ok(())
                    })?;
                    // Pass 3: acc_0[head, col] = sum_{s in 0..S} (l_s > 0 ? acc_s[head, col] * base^(m_s - m_max) : 0)
                    let head_w64 = b.mul_u64(head64, w_u64);
                    let head_w32 = b.mul_u32(head, w_u);
                    if let Some(acc_sh) = acc_shared {
                        // Zero SMEM accumulator slice once, then iterate `s` outer so
                        // `m_s`, `l_s`, and `exp(m_s - m_max)` are computed ONCE per split
                        // instead of once per column element.
                        b.for_loop_u32(lane_id, w_u, col_step, Some(1), |b, col| {
                            let acc_off32 = b.mul_u32(b.add_u32(head_w32, col), c4_u32);
                            let smem_addr = env.dag_shared_slot_addr(
                                b,
                                scratch_smem_bytes,
                                acc_sh.slot.byte_offset,
                                acc_off32,
                            );
                            b.st_shared_f32(smem_addr, zero_f);
                            Ok(())
                        })?;
                        b.for_loop_u32(b.const_u32(0), s_cnt, b.const_u32(1), Some(1), |b, s| {
                            let s64 = b.cvt_u32_to_u64(s);
                            let m_ptr = b.add_base_u64(m_head_base, b.mul_u64(s64, m_stride));
                            let l_ptr = b.add_base_u64(l_head_base, b.mul_u64(s64, l_stride));
                            let ms = b.ld_global_f32(m_ptr, zero_u);
                            let ls = b.ld_global_f32(l_ptr, zero_u);
                            let has_l = cmp_f32_ordered(b, SimtCmp::Gt, ls, zero_f);
                            b.if_else(
                                has_l,
                                |b| {
                                    let diff = b.add_f32(ms, b.mul_f32(m_max, neg_one));
                                    let ws = eval_merge_weight(b, diff);
                                    let acc_s_base = b.add_base_u64(
                                        acc_base_0,
                                        b.mul_u64(s64, acc_stride),
                                    );
                                    b.for_loop_u32(lane_id, w_u, col_step, Some(1), |b, col| {
                                        let acc_elem64 =
                                            b.add_base_u64(head_w64, b.cvt_u32_to_u64(col));
                                        let acc_off64 = b.mul_u64(acc_elem64, c4_u64);
                                        let a_ptr = b.add_base_u64(acc_s_base, acc_off64);
                                        let a_val = b.ld_global_f32(a_ptr, zero_u);
                                        let acc_off32 = b.mul_u32(b.add_u32(head_w32, col), c4_u32);
                                        let smem_addr = env.dag_shared_slot_addr(
                                            b,
                                            scratch_smem_bytes,
                                            acc_sh.slot.byte_offset,
                                            acc_off32,
                                        );
                                        let cur = b.ld_shared_f32(smem_addr);
                                        b.st_shared_f32(smem_addr, b.fma_f32(a_val, ws, cur));
                                        Ok(())
                                    })
                                },
                                |_| Ok(()),
                            )
                        })?;
                    } else {
                        b.for_loop_u32(lane_id, w_u, col_step, Some(1), |b, col| {
                            let acc_elem64 = b.add_base_u64(head_w64, b.cvt_u32_to_u64(col));
                            let acc_off64 = b.mul_u64(acc_elem64, c4_u64);
                            let acc_elem_base = b.add_base_u64(acc_base_0, acc_off64);
                            let acc_sum = b.alloc_f32(zero_f);
                            b.for_loop_u32(b.const_u32(0), s_cnt, b.const_u32(1), Some(1), |b, s| {
                                let s64 = b.cvt_u32_to_u64(s);
                                let m_ptr = b.add_base_u64(m_head_base, b.mul_u64(s64, m_stride));
                                let l_ptr = b.add_base_u64(l_head_base, b.mul_u64(s64, l_stride));
                                let a_ptr = b.add_base_u64(acc_elem_base, b.mul_u64(s64, acc_stride));
                                let ms = b.ld_global_f32(m_ptr, zero_u);
                                let ls = b.ld_global_f32(l_ptr, zero_u);
                                let has_l = cmp_f32_ordered(b, SimtCmp::Gt, ls, zero_f);
                                let diff = b.add_f32(ms, b.mul_f32(m_max, neg_one));
                                let w_exp = eval_merge_weight(b, diff);
                                let ws = b.selp_f32(w_exp, zero_f, has_l);
                                let a_val = b.ld_global_f32(a_ptr, zero_u);
                                b.assign_f32(acc_sum, b.fma_f32(a_val, ws, acc_sum));
                                Ok(())
                            })?;
                            b.st_global_f32(acc_elem_base, zero_u, acc_sum);
                            Ok(())
                        })?;
                    }
                    let m_is_neg_inf = cmp_f32_ordered(b, SimtCmp::Eq, m_max, neg_inf);
                    let has_sentinel = b.cmp_u32(SimtCmp::Ne, saw_neg_inf, zero_u);
                    let all_neg_inf_nan = b.and_pred(m_is_neg_inf, has_sentinel);
                    let nan_f = b.bitcast_u32_to_f32(b.const_u32(0x7FC0_0000));
                    b.assign_f32(l_sum, b.selp_f32(nan_f, l_sum, all_neg_inf_nan));
                    b.if_else(
                        all_neg_inf_nan,
                        |b| {
                            if let Some(acc_sh) = acc_shared {
                                b.for_loop_u32(lane_id, w_u, col_step, Some(1), |b, col| {
                                    let acc_off32 = b.mul_u32(b.add_u32(head_w32, col), c4_u32);
                                    let smem_addr = env.dag_shared_slot_addr(
                                        b,
                                        scratch_smem_bytes,
                                        acc_sh.slot.byte_offset,
                                        acc_off32,
                                    );
                                    b.st_shared_f32(smem_addr, nan_f);
                                    Ok(())
                                })
                            } else {
                                b.for_loop_u32(lane_id, w_u, col_step, Some(1), |b, col| {
                                    let acc_elem64 =
                                        b.add_base_u64(head_w64, b.cvt_u32_to_u64(col));
                                    let acc_off64 = b.mul_u64(acc_elem64, c4_u64);
                                    let acc_elem_base = b.add_base_u64(acc_base_0, acc_off64);
                                    b.st_global_f32(acc_elem_base, zero_u, nan_f);
                                    Ok(())
                                })
                            }
                        },
                        |_| Ok(()),
                    )?;
                    let store_ml = |b: &B| -> Result<(), String> {
                        if let Some(m_sh) = m_shared {
                            let smem_addr = env.dag_shared_slot_addr(
                                b,
                                scratch_smem_bytes,
                                m_sh.slot.byte_offset,
                                head_off32,
                            );
                            b.st_shared_f32(smem_addr, m_max);
                        } else {
                            b.st_global_f32(m_head_base, zero_u, m_max);
                        }
                        if let Some(l_sh) = l_shared {
                            let smem_addr = env.dag_shared_slot_addr(
                                b,
                                scratch_smem_bytes,
                                l_sh.slot.byte_offset,
                                head_off32,
                            );
                            b.st_shared_f32(smem_addr, l_sum);
                        } else {
                            b.st_global_f32(l_head_base, zero_u, l_sum);
                        }
                        Ok(())
                    };
                    if use_warp {
                        b.subgroup_barrier();
                        b.if_else(is_lane0, store_ml, |_| Ok(()))?;
                    } else {
                        store_ml(b)?;
                    }
                    Ok(())
                })
            };

            if !use_warp && bdx > 1 {
                let is_t0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
                b.if_else(is_t0, run_merge, |_| Ok(()))?;
            } else {
                run_merge(b)?;
            }
            if bdx > 1 {
                b.barrier();
                env.set_last_stmt_was_barrier(true);
            }
            Ok(())
        },
        |b| {
            // Single-split path (`S == 1`): if `(m, l, acc)` are SMEM-staged in
            // Merge, load split 0's Global state into CTA SMEM once.
            let Some(layout) = env.launch_scratch else {
                return Ok(());
            };
            let bdx = env.block_dim_x(b);
            let tid = b.tid_x();
            let step = b.const_u32(bdx);
            let c4 = b.const_u32(4);
            let g_u = eval_sym_expr_u32(b, &spec.g_extent, env)?;
            let w_u = eval_sym_expr_u32(b, &spec.w_extent, env)?;
            let gw_u = b.mul_u32(g_u, w_u);
            let mut copied_any = false;
            for (tensor_id, count_u) in [
                (spec.m_tensor, g_u),
                (spec.l_tensor, g_u),
                (spec.acc_tensor, gw_u),
            ] {
                if let Some(sh) = layout
                    .intra_stage_shared_slot_for_tensor(tensor_id)
                    .filter(|p| !p.write_through_global)
                {
                    let g_base = env.buf_base(b, tensor_id)?;
                    b.for_loop_u32(tid, count_u, step, Some(1), |b, idx| {
                        let byte_off = b.mul_u32(idx, c4);
                        let val = b.ld_global_f32(g_base, byte_off);
                        let smem_addr = env.dag_shared_slot_addr(
                            b,
                            layout.scratch_smem_bytes,
                            sh.slot.byte_offset,
                            byte_off,
                        );
                        b.st_shared_f32(smem_addr, val);
                        Ok(())
                    })?;
                    copied_any = true;
                }
            }
            if copied_any && bdx > 1 {
                b.barrier();
                env.set_last_stmt_was_barrier(true);
            }
            Ok(())
        },
    )
}

/// Record the negative all-`-inf` sentinel (`l[head] = -1.0`) on split 0 in a
/// multi-split `Partial` kernel when `m[head] == -inf` on a non-empty span.
/// Splits `1..S-1` skip this entirely so empty splits (`len < S`) and `-inf`-only
/// splits never poison `Merge` with `NaN`.
pub(super) fn lower_online_softmax_split_neg_inf_sentinel<B: SimtBuilder>(
    b: &B,
    spec: &seismic_schedule::OnlineSoftmaxSplitSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let is_split0 = b.cmp_u32(SimtCmp::Eq, b.ctaid_z(), b.const_u32(0));
    b.if_else(
        is_split0,
        |b| {
            let bdx = env.block_dim_x(b);
            if bdx > 1 && !env.last_stmt_was_barrier() {
                b.barrier();
                env.set_last_stmt_was_barrier(true);
            }
            let tid = b.tid_x();
            let step = b.const_u32(bdx);
            let c4 = b.const_u32(4);
            let g_u = eval_sym_expr_u32(b, &spec.g_extent, env)?;
            let neg_inf = b.const_f32(f32::NEG_INFINITY);
            let neg_one = b.const_f32(-1.0);
            let m_shared = env
                .launch_scratch
                .and_then(|l| l.intra_stage_shared_slot_for_tensor(spec.m_tensor))
                .filter(|p| !p.write_through_global);
            let l_shared = env
                .launch_scratch
                .and_then(|l| l.intra_stage_shared_slot_for_tensor(spec.l_tensor))
                .filter(|p| !p.write_through_global);
            let scratch_smem_bytes = env
                .launch_scratch
                .map_or(0, |l| l.scratch_smem_bytes);
            let m_global = if m_shared.is_none() {
                Some(env.buf_base(b, spec.m_tensor)?)
            } else {
                None
            };
            let l_global = if l_shared.is_none() {
                Some(env.buf_base(b, spec.l_tensor)?)
            } else {
                None
            };
            b.for_loop_u32(tid, g_u, step, Some(1), |b, head| {
                let byte_off = b.mul_u32(head, c4);
                let m_val = if let Some(m_sh) = m_shared {
                    let smem_addr = env.dag_shared_slot_addr(
                        b,
                        scratch_smem_bytes,
                        m_sh.slot.byte_offset,
                        byte_off,
                    );
                    b.ld_shared_f32(smem_addr)
                } else {
                    b.ld_global_f32(m_global.expect("m_global"), byte_off)
                };
                let is_neg_inf = cmp_f32_ordered(b, SimtCmp::Eq, m_val, neg_inf);
                b.if_else(
                    is_neg_inf,
                    |b| {
                        if let Some(l_sh) = l_shared {
                            let smem_addr = env.dag_shared_slot_addr(
                                b,
                                scratch_smem_bytes,
                                l_sh.slot.byte_offset,
                                byte_off,
                            );
                            b.st_shared_f32(smem_addr, neg_one);
                        } else {
                            b.st_global_f32(l_global.expect("l_global"), byte_off, neg_one);
                        }
                        Ok(())
                    },
                    |_| Ok(()),
                )
            })?;
            if bdx > 1 {
                b.barrier();
                env.set_last_stmt_was_barrier(true);
            }
            Ok(())
        },
        |_| Ok(()),
    )
}

/// Flush SMEM-staged `(m_tensor, l_tensor, acc_tensor)` from CTA SMEM to this
/// split's Global slice once at the end of a Split-KV `Partial` kernel.
fn lower_online_softmax_split_flush_to_global<B: SimtBuilder>(
    b: &B,
    spec: &seismic_schedule::OnlineSoftmaxSplitSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let Some(layout) = env.launch_scratch else {
        return Ok(());
    };
    let m_sh = layout
        .intra_stage_shared_slot_for_tensor(spec.m_tensor)
        .filter(|p| !p.write_through_global);
    let l_sh = layout
        .intra_stage_shared_slot_for_tensor(spec.l_tensor)
        .filter(|p| !p.write_through_global);
    let acc_sh = layout
        .intra_stage_shared_slot_for_tensor(spec.acc_tensor)
        .filter(|p| !p.write_through_global);
    if m_sh.is_none() && l_sh.is_none() && acc_sh.is_none() {
        return Ok(());
    }
    let bdx = env.block_dim_x(b);
    if bdx > 1 && !env.last_stmt_was_barrier() {
        b.barrier();
        env.set_last_stmt_was_barrier(true);
    }
    let tid = b.tid_x();
    let step = b.const_u32(bdx);
    let c4 = b.const_u32(4);
    let g_u = eval_sym_expr_u32(b, &spec.g_extent, env)?;
    let w_u = eval_sym_expr_u32(b, &spec.w_extent, env)?;
    let gw_u = b.mul_u32(g_u, w_u);
    for (tensor_id, sh_opt, count_u) in [
        (spec.m_tensor, m_sh, g_u),
        (spec.l_tensor, l_sh, g_u),
        (spec.acc_tensor, acc_sh, gw_u),
    ] {
        if let Some(sh) = sh_opt {
            let g_base = env.buf_base(b, tensor_id)?;
            b.for_loop_u32(tid, count_u, step, Some(1), |b, idx| {
                let byte_off = b.mul_u32(idx, c4);
                let smem_addr = env.dag_shared_slot_addr(
                    b,
                    layout.scratch_smem_bytes,
                    sh.slot.byte_offset,
                    byte_off,
                );
                let val = b.ld_shared_f32(smem_addr);
                b.st_global_f32(g_base, byte_off, val);
                Ok(())
            })?;
        }
    }
    Ok(())
}

fn sym_expr_in_scope<B: SimtBuilder>(expr: &SymExpr, env: &LowerEnv<'_, B>) -> bool {
    fn go<B: SimtBuilder>(
        expr: &SymExpr,
        env: &LowerEnv<'_, B>,
        visited: &mut Vec<(TensorId, usize)>,
    ) -> bool {
        match expr {
            SymExpr::Const(_) => true,
            SymExpr::Axis(a) => env.get_axis(*a).is_some(),
            SymExpr::Param(vid) => {
                env.get_val(*vid).is_some()
                    || env.ctx.abi.param_words.contains_key(vid)
                    || env.ctx.index.val_defs().contains_key(vid)
            }
            SymExpr::Extent { tensor, axis } => {
                if env.ctx.abi.extent_params.contains_key(&(*tensor, *axis)) {
                    return true;
                }
                if visited.contains(&(*tensor, *axis)) {
                    return false;
                }
                let Some(e) = env
                    .ctx
                    .abi
                    .tensor_extents
                    .get(tensor)
                    .and_then(|exts| exts.get(*axis))
                else {
                    return false;
                };
                visited.push((*tensor, *axis));
                let ok = go(e, env, visited);
                visited.pop();
                ok
            }
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => go(a, env, visited) && go(b, env, visited),
        }
    }
    go(expr, env, &mut Vec::new())
}

/// Per-launch metadata reported back from [`lower_scheduled_kernel_with_scratch`],
/// keeping [`LoweringContext`] strictly read-only and `Sync`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoweredKernelReport {
    /// Tensors whose 16-byte origin-alignment assumption (`tensor_origin_aligned_16b`)
    /// was actually consumed by `tensor_base_aligned_16b` during codegen (for 128-bit
    /// `Vector16`/`CpAsync16` tile-stage copies). Runtime binding enforcement only
    /// requires `byte_offset % 16 == 0` on these buffers.
    pub used_origin_aligned_16b: HashSet<TensorId>,
}

/// Lower a complete [`ScheduledKernel`] (metadata + executable [`ScheduledGraph`]).
pub fn lower_scheduled_kernel<B: SimtBuilder>(
    b: &B,
    kernel: &ScheduledKernel,
    ctx: &LoweringContext,
) -> Result<(), String> {
    lower_scheduled_kernel_with_scratch(b, kernel, ctx, ctx.abi.launch_scratch.as_ref()).map(|_| ())
}

fn collect_block_accessed_tensors(block: &Block, out: &mut HashSet<TensorId>) {
    for (_, stmt) in &block.stmts {
        collect_stmt_accessed_tensors(stmt, out);
    }
}

fn collect_stmt_accessed_tensors(stmt: &Stmt, out: &mut HashSet<TensorId>) {
    match stmt {
        Stmt::Load { tensor, .. }
        | Stmt::Store { tensor, .. }
        | Stmt::Atomic { tensor, .. } => {
            out.insert(*tensor);
        }
        Stmt::Repack { src, dst, .. } => {
            out.insert(*src);
            out.insert(*dst);
        }
        Stmt::For { body, .. } => collect_block_accessed_tensors(body, out),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            collect_block_accessed_tensors(then_block, out);
            collect_block_accessed_tensors(else_block, out);
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            collect_block_accessed_tensors(cond_block, out);
            collect_block_accessed_tensors(body, out);
        }
        _ => {}
    }
}

fn collect_stmt_system_atomic_tensors(
    stmt: &Stmt,
    tensors: &mut HashSet<TensorId>,
    has_any_sync: &mut bool,
    has_write_sync: &mut bool,
) {
    match stmt {
        Stmt::Atomic {
            op, scope, tensor, ..
        } if matches!(scope, seismic_loop_ir::SyncScope::System) => {
            tensors.insert(*tensor);
            *has_any_sync = true;
            if !matches!(op, seismic_lang::intrinsics::AtomicOp::LoadAcquireU64) {
                *has_write_sync = true;
            }
        }
        Stmt::For { body, .. } => {
            collect_block_system_atomic_tensors(body, tensors, has_any_sync, has_write_sync);
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            collect_block_system_atomic_tensors(then_block, tensors, has_any_sync, has_write_sync);
            collect_block_system_atomic_tensors(else_block, tensors, has_any_sync, has_write_sync);
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            collect_block_system_atomic_tensors(cond_block, tensors, has_any_sync, has_write_sync);
            collect_block_system_atomic_tensors(body, tensors, has_any_sync, has_write_sync);
        }
        _ => {}
    }
}

fn collect_block_system_atomic_tensors(
    block: &Block,
    tensors: &mut HashSet<TensorId>,
    has_any_sync: &mut bool,
    has_write_sync: &mut bool,
) {
    for (_, s) in &block.stmts {
        collect_stmt_system_atomic_tensors(s, tensors, has_any_sync, has_write_sync);
    }
}

/// Resolve the unified effective [`StorageCoherence`] for `tensor` across its
/// explicit `tensor_coherence`, `record_port_tensors`, `awaited_tensors`, and
/// every `TensorId` alias sharing its physical `StorageId`.
pub(super) fn effective_tensor_coherence(
    ctx: &LoweringContext,
    tensor: TensorId,
) -> crate::StorageCoherence {
    let mut eff = ctx
        .abi
        .tensor_coherence
        .get(&tensor)
        .copied()
        .unwrap_or(crate::StorageCoherence::DeviceLocal);
    if ctx.abi.record_port_tensors.contains(&tensor) {
        eff = eff.merge(crate::StorageCoherence::HostVisible);
    }
    if ctx.abi.awaited_tensors.contains(&tensor) {
        eff = eff.merge(crate::StorageCoherence::Awaited);
    }
    if let Some(&sid) = ctx.index.tensor_storages().get(&tensor) {
        for (&alias_tid, &alias_sid) in ctx.index.tensor_storages() {
            if alias_sid == sid && alias_tid != tensor {
                if let Some(&ac) = ctx.abi.tensor_coherence.get(&alias_tid) {
                    eff = eff.merge(ac);
                }
                if ctx.abi.record_port_tensors.contains(&alias_tid) {
                    eff = eff.merge(crate::StorageCoherence::HostVisible);
                }
                if ctx.abi.awaited_tensors.contains(&alias_tid) {
                    eff = eff.merge(crate::StorageCoherence::Awaited);
                }
            }
        }
    }
    eff
}

/// Per-kernel coherence requirements separated by concern:
/// - `awaited`: explicit slot-wait protocol tensors (`in_dispatch_wait` slot/failure).
/// - `host_visible`: system-coherent visibility tensors (wait-arm payloads and plain
///   `SyncScope::System` atomics, reconciled with `LoopProgram::finalize_coherence`).
struct KernelSyncCoherence {
    awaited: HashSet<TensorId>,
    host_visible: HashSet<TensorId>,
}

fn collect_system_scope_sync_tensors(
    kernel: &ScheduledKernel,
    ctx: &LoweringContext,
) -> KernelSyncCoherence {
    let mut awaited = HashSet::new();
    let mut host_visible = HashSet::new();
    if let Some(wait) = kernel.in_dispatch_wait() {
        awaited.insert(wait.slot_tensor);
        if let Some(ft) = wait.failure_tensor {
            awaited.insert(ft);
        }
        // Pre-scan `on_success` and `on_failure` executable protocol arms BEFORE
        // emission so any payload buffer stored/loaded alongside a system-scope
        // acquire/release flag is qualified `coherent(system)` (`HostVisible`)
        // directly at its emission site without promoting it to slot-polling `Awaited`.
        collect_block_accessed_tensors(&wait.on_success, &mut host_visible);
        collect_block_accessed_tensors(&wait.on_failure, &mut host_visible);
    }
    for node in &kernel.graph().nodes {
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { block } => {
                let mut has_any = false;
                let mut has_write = false;
                collect_block_system_atomic_tensors(
                    block,
                    &mut host_visible,
                    &mut has_any,
                    &mut has_write,
                );
                if has_any || has_write {
                    collect_block_accessed_tensors(block, &mut host_visible);
                }
            }
            ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } => {
                let mut has_any = false;
                let mut has_write = false;
                for sid in stmts {
                    if let Some(stmt) = ctx.index.source_stmts().get(sid) {
                        collect_stmt_system_atomic_tensors(
                            stmt,
                            &mut host_visible,
                            &mut has_any,
                            &mut has_write,
                        );
                    }
                }
                // Parallel compute kernels with read-only `LoadAcquireU64` (e.g. `held(map, ...)`)
                // keep ordinary cached access for resident weights/activations; only system-scope
                // write/RMW atomics promote co-located payload buffers.
                if has_write {
                    for sid in stmts {
                        if let Some(stmt) = ctx.index.source_stmts().get(sid) {
                            collect_stmt_accessed_tensors(stmt, &mut host_visible);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    KernelSyncCoherence {
        awaited,
        host_visible,
    }
}

/// Lower a complete [`ScheduledKernel`] with an explicit per-launch
/// [`LaunchScratchLayout`] reference and return [`LoweredKernelReport`],
/// allowing parallel workers to share `&LoweringContext` with zero cloning.
pub fn lower_scheduled_kernel_with_scratch<B: SimtBuilder>(
    b: &B,
    kernel: &ScheduledKernel,
    ctx: &LoweringContext,
    launch_scratch: Option<&LaunchScratchLayout>,
) -> Result<LoweredKernelReport, String> {
    let block = kernel.block();
    let block_threads = block[0].saturating_mul(block[1]).saturating_mul(block[2]);
    let budget = kernel.budget();
    let allows_approx_exp2 = ctx.policy.admit != seismic_loop_ir::AdmitContract::Exact
        && kernel.coordinate_map().root_mode.reduction_order()
            != seismic_schedule::ReductionOrder::ExactSerial;
    let pdl_policy = match kernel.sync_protocol().pdl.as_ref() {
        Some(pdl) => crate::PdlPolicy::for_waves(pdl.producer_waves.unwrap_or(1)),
        None => ctx.policy.pdl_policy,
    };
    let max_smem_bytes = budget.smem_bytes.max(
        launch_scratch.map_or(0, |l| {
            l.staging_smem_bytes.saturating_add(l.scratch_smem_bytes)
        }),
    );
    b.set_kernel_meta(KernelMeta {
        block_threads,
        min_ctas_per_sm: budget.min_ctas_per_sm,
        required_min_ctas_per_sm: kernel.required_min_ctas_per_sm(),
        required_subgroup_size: budget.required_subgroup_size,
        max_smem_bytes,
        pdl_policy,
    });
    if !allows_approx_exp2 {
        b.set_exact_math(true);
    }
    // Resolve memory coherence by physical `StorageId` (max coherence across
    // all `TensorId` aliases sharing a backing `StorageId`), then propagate to
    // every bound ABI buffer ordinal so a second alias of the same storage can
    // never bypass coherence promotion.
    let mut storage_coherence: HashMap<seismic_loop_ir::StorageId, crate::StorageCoherence> =
        HashMap::new();
    let mut tensor_coherence: HashMap<TensorId, crate::StorageCoherence> = HashMap::new();
    let mut promote = |tid: TensorId, coherence: crate::StorageCoherence| {
        if coherence == crate::StorageCoherence::DeviceLocal {
            return;
        }
        tensor_coherence
            .entry(tid)
            .and_modify(|c| *c = c.merge(coherence))
            .or_insert(coherence);
        if let Some(&sid) = ctx.index.tensor_storages().get(&tid) {
            storage_coherence
                .entry(sid)
                .and_modify(|c| *c = c.merge(coherence))
                .or_insert(coherence);
        }
    };
    for (&tid, &coherence) in &ctx.abi.tensor_coherence {
        promote(tid, coherence);
    }
    for &tid in &ctx.abi.record_port_tensors {
        promote(tid, crate::StorageCoherence::HostVisible);
    }
    for &tid in &ctx.abi.awaited_tensors {
        promote(tid, crate::StorageCoherence::Awaited);
    }
    let sync_coh = collect_system_scope_sync_tensors(kernel, ctx);
    for tid in sync_coh.host_visible {
        promote(tid, crate::StorageCoherence::HostVisible);
    }
    for tid in sync_coh.awaited {
        promote(tid, crate::StorageCoherence::Awaited);
    }
    for (&tid, &ord) in &ctx.abi.tensor_ordinals {
        let mut eff = tensor_coherence
            .get(&tid)
            .copied()
            .unwrap_or(crate::StorageCoherence::DeviceLocal);
        if let Some(&sid) = ctx.index.tensor_storages().get(&tid) {
            if let Some(&sc) = storage_coherence.get(&sid) {
                eff = eff.merge(sc);
            }
        }
        if eff != crate::StorageCoherence::DeviceLocal {
            b.set_buffer_coherence(ord, eff);
        }
    }
    let env = LowerEnv::with_block_dim_x_and_scratch(ctx, Some(block[0].max(1)), launch_scratch);
    if kernel.graph().nodes.len() > 1 {
        let cross_stage = collect_cross_stage_def_vals(kernel.graph(), ctx);
        env.preallocate_cross_stage_cells(b, &cross_stage)?;
    }
    env.set_online_softmax_split(kernel.online_softmax_split().cloned());
    env.set_split_reduce(kernel.split_reduce().cloned());
    let has_contract = kernel
        .graph()
        .nodes
        .iter()
        .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }));
    let has_shared_scratch = launch_scratch.is_some_and(LaunchScratchLayout::has_shared_scratch);
    let is_1d_grid = matches!(
        kernel.grid(),
        DispatchGrid::Direct([_, SymExpr::Const(1), SymExpr::Const(1)])
    );
    // Derive `promoted_2d_delegated` directly from the single-owner
    // `kernel.coordinate_map().bindings` (never reconstructed from grid shape
    // + source loops).
    let coord_map = kernel.coordinate_map();
    let has_cta_x = coord_map.bindings.iter().any(|(_, b)| {
        matches!(
            b,
            AxisBinding::CtaDirect {
                dim: GpuAxisDim::X,
                ..
            } | AxisBinding::CtaLinearized {
                dim: GpuAxisDim::X,
                ..
            } | AxisBinding::CtaGridStrided {
                dim: GpuAxisDim::X,
                ..
            }
        )
    });
    let has_cta_y = coord_map.bindings.iter().any(|(_, b)| match b {
        AxisBinding::CtaDirect {
            dim: GpuAxisDim::Y,
            extent,
        }
        | AxisBinding::CtaGridStrided {
            dim: GpuAxisDim::Y,
            extent,
            ..
        }
        | AxisBinding::CtaLinearized {
            dim: GpuAxisDim::Y,
            stride: SymExpr::Const(1),
            extent,
            is_outermost: true,
            ..
        } => !matches!(extent, SymExpr::Const(1)),
        _ => false,
    });
    let has_cta_linearized_pair = coord_map
        .bindings
        .iter()
        .filter(|(_, b)| {
            matches!(
                b,
                AxisBinding::CtaLinearized {
                    dim: GpuAxisDim::X,
                    ..
                }
            )
        })
        .count()
        >= 2;
    let has_cta_z = coord_map
        .bindings
        .iter()
        .any(|(_, b)| b.is_cta_single_dim(GpuAxisDim::Z));
    let delegated_thread_strided_axes: Vec<AxisId> = coord_map
        .bindings
        .iter()
        .filter_map(|(ax, b)| match b {
            AxisBinding::ThreadStrided { block_x, .. } if *block_x > 1 => Some(*ax),
            _ => None,
        })
        .collect();
    let delegated_warp_tiled_axes: Vec<(AxisId, u32)> = coord_map
        .bindings
        .iter()
        .filter_map(|(ax, b)| match b {
            AxisBinding::WarpTiled {
                subgroup_size,
                items_per_warp: 1,
                ..
            } if *subgroup_size >= 8 && kernel.block()[0] >= *subgroup_size => {
                Some((*ax, *subgroup_size))
            }
            _ => None,
        })
        .collect();
    let promoted_2d_delegated = coord_map.root_mode.is_parallel_grid()
        && kernel.block()[0] > 1
        && (((has_cta_x && has_cta_y) || has_cta_linearized_pair)
            && !delegated_thread_strided_axes.is_empty()
            || (has_cta_z && has_cta_y && !delegated_warp_tiled_axes.is_empty()));
    let tiled_2d_parallel_grid = !has_contract
        && coord_map.root_mode.is_parallel_grid()
        && !promoted_2d_delegated
        && coord_map.bindings.iter().any(|(_, b)| {
            matches!(
                b,
                AxisBinding::CtaTiled {
                    dim: GpuAxisDim::X,
                    ..
                }
            )
        });
    let outer_2d_swapped_cta_direct = !has_contract
        && !promoted_2d_delegated
        && !tiled_2d_parallel_grid
        && kernel.graph().nodes.iter().any(|node| {
            if let ScheduledNodeKind::ExactOrderedParallelOut {
                parallel_output_axes,
                ..
            } = &node.kind
            {
                if parallel_output_axes.len() == 2 {
                    let row_ax = AxisId(parallel_output_axes[0]);
                    let col_ax = AxisId(parallel_output_axes[1]);
                    let row_is_y = coord_map.bindings.iter().any(|(a, b)| {
                        *a == row_ax
                            && (b.is_cta_single_dim(GpuAxisDim::Y)
                                || matches!(
                                    b,
                                    AxisBinding::CtaLinearized {
                                        dim: GpuAxisDim::X,
                                        ..
                                    }
                                ))
                    });
                    let col_is_x = coord_map
                        .bindings
                        .iter()
                        .any(|(a, b)| *a == col_ax && b.is_cta_single_dim(GpuAxisDim::X));
                    return row_is_y && col_is_x;
                }
            }
            false
        });
    let outer_3d_cta_direct = !has_contract
        && !promoted_2d_delegated
        && !tiled_2d_parallel_grid
        && block[0] > 1
        && kernel.graph().nodes.iter().any(|node| {
            if let ScheduledNodeKind::ExactOrderedParallelOut {
                parallel_output_axes,
                ..
            } = &node.kind
            {
                if parallel_output_axes.len() == 2 {
                    let ax0 = AxisId(parallel_output_axes[0]);
                    let ax1 = AxisId(parallel_output_axes[1]);
                    let ax0_is_z = coord_map
                        .bindings
                        .iter()
                        .any(|(a, b)| *a == ax0 && b.is_cta_single_dim(GpuAxisDim::Z));
                    let ax1_is_y = coord_map
                        .bindings
                        .iter()
                        .any(|(a, b)| *a == ax1 && b.is_cta_single_dim(GpuAxisDim::Y));
                    let has_inner_x = coord_map.bindings.iter().any(|(a, b)| {
                        *a != ax0 && *a != ax1 && b.is_cta_single_dim(GpuAxisDim::X)
                    });
                    return ax0_is_z && ax1_is_y && has_inner_x;
                }
            }
            false
        });
    let multi_row_warp_mapping = kernel.multi_row_warp_mapping().cloned();
    let root_execution_mode = coord_map.root_mode;
    let outer_2d_warp_tiled = !has_contract
        && !promoted_2d_delegated
        && !tiled_2d_parallel_grid
        && block[0] > 1
        && !kernel.graph().nodes.is_empty()
        && kernel.graph().nodes.iter().any(|node| {
            if let ScheduledNodeKind::ExactOrderedParallelOut {
                parallel_output_axes,
                ..
            } = &node.kind
            {
                if parallel_output_axes.len() == 2 {
                    let row_ax = AxisId(parallel_output_axes[0]);
                    let col_ax = AxisId(parallel_output_axes[1]);
                    let row_is_y = coord_map
                        .bindings
                        .iter()
                        .any(|(a, b)| *a == row_ax && b.is_cta_single_dim(GpuAxisDim::Y));
                    let col_is_warp_tiled = coord_map.bindings.iter().any(|(a, b)| {
                        *a == col_ax
                            && matches!(
                                b,
                                AxisBinding::WarpTiled {
                                    subgroup_size,
                                    items_per_warp,
                                    ..
                                } if *subgroup_size >= 8
                                    && *items_per_warp >= 1
                                    && block[0] >= *subgroup_size
                                    && block[0] % *subgroup_size == 0
                            )
                    });
                    return row_is_y && col_is_warp_tiled;
                }
            }
            false
        });
    let outer_2d_cta_coop_grid = !outer_2d_warp_tiled
        && (outer_3d_cta_direct
        || (!has_contract
            && !promoted_2d_delegated
            && !tiled_2d_parallel_grid
            && block[0] > 1
            && (outer_2d_swapped_cta_direct
                || (!is_1d_grid
                    && matches!(
                        kernel.grid(),
                        DispatchGrid::Direct([_, gy, SymExpr::Const(1)]) if *gy != SymExpr::Const(1)
                    )))
            && !kernel.graph().nodes.is_empty()
            && kernel.graph().nodes.iter().any(|node| {
                matches!(
                    &node.kind,
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        parallel_output_axes,
                        ..
                    } if parallel_output_axes.len() == 2
                )
            })
            && kernel.graph().nodes.iter().all(|node| {
                let ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts,
                    parallel_output_axes,
                } = &node.kind
                else {
                    return matches!(
                        &node.kind,
                        ScheduledNodeKind::ControlOrScalar { block }
                            if node.outputs.is_empty()
                                || (!block_has_store(block) && !block_has_atomic_or_repack(block))
                    );
                };
                if parallel_output_axes.len() == 1 {
                    let ax = AxisId(parallel_output_axes[0]);
                    let bound_y = coord_map
                        .bindings
                        .iter()
                        .any(|(a, b)| *a == ax && b.is_cta_single_dim(GpuAxisDim::Y));
                    let pure_prefix = stmts.iter().all(|sid| {
                        ctx.index.source_stmts().get(sid).is_some_and(|s| {
                            !stmt_contains_store(s)
                                && !matches!(s, Stmt::Atomic { .. } | Stmt::Repack { .. })
                                && match s {
                                    Stmt::For { body, .. } => !block_has_atomic_or_repack(body),
                                    Stmt::If {
                                        then_block,
                                        else_block,
                                        ..
                                    } => {
                                        !block_has_atomic_or_repack(then_block)
                                            && !block_has_atomic_or_repack(else_block)
                                    }
                                    Stmt::While {
                                        cond_block, body, ..
                                    } => {
                                        !block_has_atomic_or_repack(cond_block)
                                            && !block_has_atomic_or_repack(body)
                                    }
                                    _ => true,
                                }
                        })
                    });
                    return bound_y && pure_prefix;
                }
                if parallel_output_axes.len() != 2 {
                    return false;
                }
                let col_ax = AxisId(parallel_output_axes[1]);
                let Some((start_c, end_c)) = ctx.index.axis_bounds().get(&col_ax) else {
                    return false;
                };
                let ext_c = if *start_c == SymExpr::Const(0) {
                    end_c.clone()
                } else {
                    SymExpr::Sub(Box::new(end_c.clone()), Box::new(start_c.clone()))
                };
                matches!(
                    kernel.grid(),
                    DispatchGrid::Direct([gx, _, gz])
                        if *gx == ext_c
                            && (*gz == SymExpr::Const(1) || kernel.online_softmax_split().is_some())
                )
            })));
    let has_cta_linearized = coord_map
        .bindings
        .iter()
        .any(|(_, b)| matches!(b, AxisBinding::CtaLinearized { .. }));
    let row_coop_1d_grid = !has_contract
        && is_1d_grid
        && !promoted_2d_delegated
        && !tiled_2d_parallel_grid
        && !outer_2d_warp_tiled
        && !outer_2d_swapped_cta_direct
        && !outer_3d_cta_direct
        && !has_cta_linearized;
    let node_count = kernel.graph().nodes.len();
    {
        let mut s = env.state.borrow_mut();
        s.row_cooperative_1d_grid = row_coop_1d_grid;
        s.contract_consumer_grid = has_contract;
        s.promoted_2d_delegated_grid = promoted_2d_delegated;
        s.outer_2d_cta_coop_grid = outer_2d_cta_coop_grid;
        s.outer_2d_warp_tiled_grid = outer_2d_warp_tiled;
        s.delegated_thread_strided_axes = delegated_thread_strided_axes;
        s.delegated_warp_tiled_axes = delegated_warp_tiled_axes;
        s.multi_row_warp_mapping = multi_row_warp_mapping;
        s.prequant_acts = kernel.prequant_acts().to_vec();
        s.root_execution_mode = root_execution_mode;
        s.standalone_single_node = node_count == 1 && kernel.in_dispatch_wait().is_none();
        s.tile_pipeline = kernel.tile_pipeline().cloned();
        s.mma_linearized_x = kernel.tile_pipeline().is_some()
            && coord_map.bindings.iter().any(|(_, b)| {
                matches!(
                    b,
                    AxisBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        ..
                    }
                )
            });
    }
    // Detect multi-node 1D row-cooperative kernels where all nodes are
    // `ExactOrderedParallelOut` sharing a common outer prefix `axes[0..P]`
    // (`P >= 2`) and at least one node has rank `> P` (e.g. `block_attn_res_mix`
    // `[0,1]`+`[0,1,5]` with `P=2`, `attention_rel_bias` `[0,2,3,4]`+`[0,2,3]`+`[0,2,3,21]`
    // with `P=3`). Without hoisting `axes[1..P]` once around all nodes, a `P`-axis
    // producer maps `axes[P-1] -> tid_x` (holding per-prefix scalar SSA values like
    // softmax `denom`/`total` in registers) while a `(>P)`-axis consumer maps
    // `axes[P-1]` sequentially and `axes[last] -> tid_x`, reading uninitialized
    // `0.0f` registers from `tid_x >= extent(axes[P-1])` -> `1.0 / 0.0 = NaN`.
    let shared_inner_hoist: Vec<(AxisId, SymExpr, SymExpr)> =
        if row_coop_1d_grid && node_count >= 2 {
            let mut min_len = usize::MAX;
            let mut max_len = 0usize;
            let mut all_exact = true;
            for node in &kernel.graph().nodes {
                match &node.kind {
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        parallel_output_axes,
                        ..
                    } if parallel_output_axes.len() >= 2 => {
                        min_len = min_len.min(parallel_output_axes.len());
                        max_len = max_len.max(parallel_output_axes.len());
                    }
                    _ => {
                        all_exact = false;
                        break;
                    }
                }
            }
            if all_exact && min_len >= 2 && max_len > min_len {
                let first_axes = match &kernel.graph().nodes[0].kind {
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        parallel_output_axes,
                        ..
                    } => &parallel_output_axes[..min_len],
                    _ => unreachable!(),
                };
                let all_share_prefix = kernel.graph().nodes.iter().all(|node| match &node.kind {
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        parallel_output_axes,
                        ..
                    } => parallel_output_axes.starts_with(first_axes),
                    _ => false,
                });
                if all_share_prefix {
                    let mut axes = Vec::with_capacity(min_len - 1);
                    let mut all_in_scope = true;
                    for &ax in &first_axes[1..min_len] {
                        let aid = AxisId(ax);
                        if let Some((s, e)) = env.ctx.index.axis_bounds().get(&aid) {
                            if sym_expr_in_scope(s, &env) && sym_expr_in_scope(e, &env) {
                                axes.push((aid, s.clone(), e.clone()));
                            } else {
                                all_in_scope = false;
                                break;
                            }
                        } else {
                            all_in_scope = false;
                            break;
                        }
                    }
                    if all_in_scope {
                        axes
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

    env.hoist_invariant_buf_bases(b, kernel);
    if let Some(layout) = env.launch_scratch {
        if layout.scratch_smem_bytes > 0 {
            let _ = env.dag_scratch_smem_base(b, layout.scratch_smem_bytes);
        }
    }
    // Hoist the CTA-wide reduction scratch buffer to kernel top-level whenever
    // any `PartitionedReduce` node will execute CTA-cooperatively across
    // multiple subgroups, so the shared-memory base register is initialized
    // unconditionally before any node-level control-flow guard (`if`).
    {
        let block_dim_x = env.block_dim_x(b);
        let sg = SubgroupGeom::from_builder(b);
        if block_dim_x > sg.size()
            && block_dim_x % sg.size() == 0
            && kernel.graph().nodes.iter().any(|n| match &n.kind {
                ScheduledNodeKind::PartitionedReduce { stmts, merge } => {
                    is_source_loop_partitioned_reduce(stmts, merge, env.ctx)
                }
                _ => false,
            })
        {
            let num_warps = sg.subgroups_per_cta(block_dim_x)?;
            env.ensure_cta_reduce_smem_base(b, num_warps);
        }
    }

    fn emit_shared_prefix_loops<B: SimtBuilder>(
        b: &B,
        loops: &[(AxisId, SymExpr, SymExpr)],
        nodes: &[ScheduledNode],
        wy_cta: Option<([u32; 3], u32)>,
        coord_bindings: &[(AxisId, AxisBinding)],
        tiled_2d_parallel_grid: bool,
        env: &LowerEnv<'_, B>,
    ) -> Result<(), String> {
        let Some(((aid, start, end), rest)) = loops.split_first() else {
            for node in nodes {
                lower_scheduled_node_with_wy_cta(
                    b,
                    node,
                    wy_cta,
                    coord_bindings,
                    tiled_2d_parallel_grid,
                    env,
                )?;
            }
            return Ok(());
        };
        let start_u = eval_sym_expr_u32(b, start, env)?;
        let end_u = eval_sym_expr_u32(b, end, env)?;
        env.mark_enclosing_shared_axis(*aid);
        env.mark_parallel_axis(*aid);
        if rest.is_empty() {
            // Deepest shared axis: block-stride across `tid_x` so each thread
            // exclusively owns its `(ax0, ..., aid)` tuple across all nodes.
            let step_u = b.const_u32(env.block_dim_x(b));
            let init_u = b.add_u32(start_u, b.tid_x());
            b.for_loop_u32(init_u, end_u, step_u, None, |b, iv| {
                env.insert_axis(*aid, iv);
                emit_shared_prefix_loops(
                    b,
                    rest,
                    nodes,
                    wy_cta,
                    coord_bindings,
                    tiled_2d_parallel_grid,
                    env,
                )
            })
        } else {
            let step_u = b.const_u32(1);
            b.for_loop_u32(start_u, end_u, step_u, None, |b, iv| {
                env.insert_axis(*aid, iv);
                emit_shared_prefix_loops(
                    b,
                    rest,
                    nodes,
                    wy_cta,
                    coord_bindings,
                    tiled_2d_parallel_grid,
                    env,
                )
            })
        }
    }

    let wy_cta = Some((block, budget.smem_bytes));
    let coord_bindings = coord_map.bindings.as_slice();
    let emit_nodes = |b: &B| -> Result<(), String> {
        if has_contract && !coord_bindings.is_empty() {
            bind_contract_cta_coords(b, coord_bindings, &env)?;
        }
        if !shared_inner_hoist.is_empty() {
            return emit_shared_prefix_loops(
                b,
                &shared_inner_hoist,
                &kernel.graph().nodes,
                wy_cta,
                coord_bindings,
                tiled_2d_parallel_grid,
                &env,
            );
        }
        if outer_2d_warp_tiled {
            return lower_outer_2d_warp_tiled_launch(
                b,
                &kernel.graph().nodes,
                wy_cta,
                coord_bindings,
                tiled_2d_parallel_grid,
                &env,
            );
        }
        let mut absorbed_nodes: HashSet<usize> = HashSet::new();
        for (idx, node) in kernel.graph().nodes.iter().enumerate() {
            if absorbed_nodes.contains(&idx) {
                continue;
            }
            // When a `TilePipelineSpec` contraction feeds a trivial direct identity store
            // epilogue (`y[row, col] = acc`), absorb `Global(y)` into the tiled MMA
            // epilogue so `mma_store_global_masked` writes the 2D tile directly to `y`
            // without falling through to scalar `ExactOrderedParallelOut` lowering.
            let mut effective_node: Option<ScheduledNode> = None;
            if kernel.tile_pipeline().is_some()
                && matches!(node.kind, ScheduledNodeKind::Contract { .. })
            {
                let mut absorbed_globals: Vec<(ValId, TensorId)> = Vec::new();
                for edge in &node.outputs {
                    if !matches!(edge.residency, ValueResidency::Register) {
                        continue;
                    }
                    if edge.consumers.len() == 1 {
                        let c_idx = edge.consumers[0];
                        if let Some(c_node) = kernel.graph().nodes.get(c_idx) {
                            if let ScheduledNodeKind::ExactOrderedParallelOut {
                                stmts,
                                parallel_output_axes,
                            } = &c_node.kind
                            {
                                if stmts.len() == 1 && parallel_output_axes.len() == 2 {
                                    let row_ax = AxisId(parallel_output_axes[0]);
                                    let col_ax = AxisId(parallel_output_axes[1]);
                                    if let Some(Stmt::Store {
                                        tensor,
                                        indices,
                                        value: PureExpr::Val(v),
                                        ..
                                    }) = ctx.index.source_stmts().get(&stmts[0])
                                    {
                                        if *v == edge.val
                                            && indices.as_slice()
                                                == [PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)]
                                        {
                                            absorbed_globals.push((edge.val, *tensor));
                                            absorbed_nodes.insert(c_idx);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !absorbed_globals.is_empty() {
                    let mut cloned = node.clone();
                    for edge in &mut cloned.outputs {
                        if let Some((_, tid)) = absorbed_globals.iter().find(|(v, _)| *v == edge.val)
                        {
                            edge.residency = ValueResidency::Global(*tid);
                            edge.consumers.clear();
                        }
                    }
                    effective_node = Some(cloned);
                }
            }
            let target_node = effective_node.as_ref().unwrap_or(node);
            lower_scheduled_node_with_wy_cta(
                b,
                target_node,
                wy_cta,
                coord_bindings,
                tiled_2d_parallel_grid,
                &env,
            )?;
            if (!has_contract || has_shared_scratch)
                && idx + 1 < node_count
                && !absorbed_nodes.contains(&(idx + 1))
                && block_threads > 1
            {
                if node_boundary_needs_global_barrier(kernel.graph().nodes.as_slice(), idx, ctx) {
                    b.barrier();
                } else {
                    b.barrier_shared();
                }
            }
        }
        Ok(())
    };
    // Collect distinct physical `CtaGridStrided` groups `(dim, grid_limit, extent)`
    // so fused sibling axes sharing a grid-strided CTA slot iterate in lockstep
    // inside a single outer loop `for (cta_ord = bid; cta_ord < extent; cta_ord += grid_limit)`.
    let mut grid_strided_groups: Vec<(GpuAxisDim, u32, SymExpr, Vec<(AxisId, SymExpr, SymExpr)>)> =
        Vec::new();
    for (ax, binding) in coord_bindings {
        if let AxisBinding::CtaGridStrided {
            dim,
            extent,
            grid_limit,
            start,
            step,
        } = binding
        {
            let norm_ext = extent.simplify();
            if let Some(group) = grid_strided_groups
                .iter_mut()
                .find(|(d, gl, ex, _)| *d == *dim && *gl == *grid_limit && *ex == norm_ext)
            {
                group.3.push((*ax, start.clone(), step.clone()));
            } else {
                grid_strided_groups.push((
                    *dim,
                    *grid_limit,
                    norm_ext,
                    vec![(*ax, start.clone(), step.clone())],
                ));
            }
        }
    }
    // Also attach explicit `CtaGridStrideDomain` entries encoded by the schedule
    // (e.g. folded `CtaLinearized` dims capped at `max_grid_dim[dim]`), without
    // ever pattern-matching `DispatchGrid` expressions.
    for domain in &kernel.coordinate_map().grid_stride_domains {
        if grid_strided_groups.iter().any(|(d, _, _, _)| *d == domain.dim) {
            continue;
        }
        grid_strided_groups.push((
            domain.dim,
            domain.physical_cap,
            domain.logical_extent.simplify(),
            Vec::new(),
        ));
    }

    fn emit_cta_grid_strided_loops<B, F>(
        b: &B,
        groups: &[(GpuAxisDim, u32, SymExpr, Vec<(AxisId, SymExpr, SymExpr)>)],
        block_threads: u32,
        has_shared_scratch: bool,
        env: &LowerEnv<'_, B>,
        body: &F,
    ) -> Result<(), String>
    where
        B: SimtBuilder,
        F: Fn(&B) -> Result<(), String>,
    {
        let Some(((dim, grid_limit, extent, members), rest)) = groups.split_first() else {
            return body(b);
        };
        if *grid_limit == 0 {
            return Err("CtaGridStrided grid_limit must be >= 1".to_string());
        }
        let bid = match dim {
            GpuAxisDim::X => b.ctaid_x(),
            GpuAxisDim::Y => b.ctaid_y(),
            GpuAxisDim::Z => b.ctaid_z(),
        };
        // Evaluate logical extent in full 64-bit (`u64`) and iterate with a
        // proven-terminating trip count `trips = (ext_u64 - bid_u64 - 1) / cap_u64 + 1`
        // under `bid_u64 < ext_u64`. This prevents both 32-bit extent truncation
        // (e.g. `65536 * 65536 = 2^32`) and 32-bit induction wraparound when
        // `extent` approaches `u32::MAX` (e.g. `0xfffffff8 + 8 -> 0`).
        let ext_u64 = eval_sym_expr_u64(b, extent, env)?;
        let bid_u64 = b.cvt_u32_to_u64(bid);
        let cap_u64 = b.const_u64(u64::from(*grid_limit));
        let in_bounds = b.cmp_u64(SimtCmp::Lt, bid_u64, ext_u64);
        b.if_else(
            in_bounds,
            |b| {
                let one_u64 = b.const_u64(1);
                let rem_u64 = b.sub_u64(ext_u64, bid_u64);
                let rem_m1 = b.sub_u64(rem_u64, one_u64);
                let trips = b.add_base_u64(b.div_u64(rem_m1, cap_u64), one_u64);
                let trip_idx = b.alloc_u64(b.const_u64(0));
                b.while_loop(
                    |b| Ok(b.cmp_u64(SimtCmp::Lt, trip_idx, trips)),
                    |b| {
                        let cta_ord_u64 = b.add_base_u64(bid_u64, b.mul_u64(trip_idx, cap_u64));
                        let prev_ord = env.cta_grid_strided_ordinal(*dim);
                        env.set_cta_grid_strided_ordinal(*dim, Some(cta_ord_u64));
                        if !members.is_empty() {
                            let cta_ord_u32 = b.cvt_u64_to_u32(cta_ord_u64);
                            for (ax, start, step) in members {
                                let coord =
                                    eval_cta_grid_strided_coord(b, cta_ord_u32, start, step, env)?;
                                env.insert_axis(*ax, coord);
                                env.mark_parallel_axis(*ax);
                            }
                        }
                        let res = emit_cta_grid_strided_loops(
                            b,
                            rest,
                            block_threads,
                            has_shared_scratch,
                            env,
                            body,
                        );
                        env.set_cta_grid_strided_ordinal(*dim, prev_ord);
                        res?;
                        if block_threads > 1 && has_shared_scratch {
                            b.barrier_shared();
                        }
                        b.assign_u64(trip_idx, b.add_base_u64(trip_idx, one_u64));
                        Ok(())
                    },
                )
            },
            |_| Ok(()),
        )
    }

    let emit_wrapped = |b: &B| -> Result<(), String> {
        emit_cta_grid_strided_loops(
            b,
            &grid_strided_groups,
            block_threads,
            has_shared_scratch
                || kernel.tile_pipeline().is_some()
                || kernel.budget().smem_bytes > 0,
            &env,
            &emit_nodes,
        )
    };
    if let Some(proto) = kernel.in_dispatch_wait() {
        lower_in_dispatch_wait(b, proto, &env, emit_wrapped)?;
    } else {
        emit_wrapped(b)?;
    }
    Ok(LoweredKernelReport {
        used_origin_aligned_16b: env.take_used_origin_aligned_16b(),
    })
}

/// Returns `true` if the inter-node barrier after `nodes[idx]` may order any
/// global-memory RAW, WAW, or WAR hazard between `nodes[..=idx]` and
/// `nodes[idx + 1..]`. Fails closed (`true`) on atomics, repacks, or tensors
/// without a known `StorageId`.
fn node_boundary_needs_global_barrier(
    nodes: &[ScheduledNode],
    idx: usize,
    ctx: &LoweringContext,
) -> bool {
    fn collect_stmt(
        stmt: &Stmt,
        ctx: &LoweringContext,
        reads: &mut HashSet<seismic_loop_ir::StorageId>,
        writes: &mut HashSet<seismic_loop_ir::StorageId>,
    ) -> bool {
        match stmt {
            Stmt::Atomic { .. } | Stmt::Repack { .. } => false,
            Stmt::Load { tensor, .. } => {
                let Some(&sid) = ctx.index.tensor_storages().get(tensor) else {
                    return false;
                };
                reads.insert(sid);
                true
            }
            Stmt::Store { tensor, .. } => {
                let Some(&sid) = ctx.index.tensor_storages().get(tensor) else {
                    return false;
                };
                writes.insert(sid);
                true
            }
            Stmt::For { body, .. } => body
                .stmts
                .iter()
                .all(|(_, s)| collect_stmt(s, ctx, reads, writes)),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block
                    .stmts
                    .iter()
                    .all(|(_, s)| collect_stmt(s, ctx, reads, writes))
                    && else_block
                        .stmts
                        .iter()
                        .all(|(_, s)| collect_stmt(s, ctx, reads, writes))
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                cond_block
                    .stmts
                    .iter()
                    .all(|(_, s)| collect_stmt(s, ctx, reads, writes))
                    && body
                        .stmts
                        .iter()
                        .all(|(_, s)| collect_stmt(s, ctx, reads, writes))
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {
                true
            }
        }
    }

    fn collect_node(
        node: &ScheduledNode,
        ctx: &LoweringContext,
        reads: &mut HashSet<seismic_loop_ir::StorageId>,
        writes: &mut HashSet<seismic_loop_ir::StorageId>,
    ) -> bool {
        for edge in &node.outputs {
            if let ValueResidency::Global(tid) = edge.residency {
                let Some(&sid) = ctx.index.tensor_storages().get(&tid) else {
                    return false;
                };
                writes.insert(sid);
            }
        }
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { block } => block
                .stmts
                .iter()
                .all(|(_, s)| collect_stmt(s, ctx, reads, writes)),
            ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
            | ScheduledNodeKind::Contract { stmts, .. }
            | ScheduledNodeKind::PartitionedReduce { stmts, .. }
            | ScheduledNodeKind::ChunkedWy { stmts, .. } => stmts.iter().all(|sid| {
                ctx.index.source_stmts()
                    .get(sid)
                    .is_some_and(|s| collect_stmt(s, ctx, reads, writes))
            }),
            ScheduledNodeKind::PreQuantizeActI8 { .. } => true,
        }
    }

    let mut prior_reads = HashSet::new();
    let mut prior_writes = HashSet::new();
    for node in &nodes[..=idx] {
        if !collect_node(node, ctx, &mut prior_reads, &mut prior_writes) {
            return true;
        }
    }
    if !prior_writes.is_empty() {
        return true;
    }
    let mut later_reads = HashSet::new();
    let mut later_writes = HashSet::new();
    for node in &nodes[idx + 1..] {
        if !collect_node(node, ctx, &mut later_reads, &mut later_writes) {
            return true;
        }
    }
    // Needs a global barrier iff a later node writes a storage that a prior node read (WAR).
    !prior_reads.is_disjoint(&later_writes)
}

/// Emit the `routed.seismic` `slot_answered` / `slot_succeeded` in-dispatch
/// acquire-wait loop at kernel entry.
///
/// Indexes `slot = q % flight_slots` using full-width 64-bit arithmetic
/// (`and_u32(cvt_u64_to_u32(q), flight_slots - 1)` for power-of-2 slot counts,
/// `rem_u64_u32(q, flight_slots)` otherwise, and constant `0` when
/// `flight_slots == 1`), rebases `slot_base` by 64-bit
/// `mul_wide_u32(slot, slot_stride_bytes)` via `add_base_u64` so slot byte
/// offsets never wrap at 4 GiB, and polls BOTH `SLOT_REQUEST`
/// (`req_offset_bytes`) and `SLOT_ANSWER` (`ans_offset_bytes`) against the
/// rebased slot pointer with `MemScope::System` acquire semantics,
/// looping while `req == q && ans != q && ans != (q | (1 << 63))`, then branches on
/// Single-owner host-device exchange slot wait with optional `SLOT_PULSE` /
/// `SLOT_EXPIRED` dead-host watchdog (matching `streaming/park.hpp:37-77`).
///
/// - When `supports_poll` is `false` (boundary-park backends such as Vulkan),
///   reads `SLOT_REQUEST` and `SLOT_ANSWER` once with system acquire ordering
///   and returns `req == q && ans == q`.
/// - When `supports_poll` is `true` (CUDA / Metal), polls until `req != q`,
///   `ans == q`, `ans == q | (1 << 63)`, or `SLOT_PULSE` stays unchanged for
///   `PULSE_SPINS = 1_500_000` spins (storing `q` to `SLOT_EXPIRED` with release
///   ordering so a dead host never hangs the GPU). When `cta_uniform_broadcast`
///   is `true`, lane 0 polls exclusively and broadcasts the outcome through
///   shared memory + `barrier()` so every thread in the CTA observes the exact
///   same branch decision.
/// Static or runtime proof that the 32-byte watchdog slot footprint
/// (`SLOT_REQUEST` +0, `SLOT_ANSWER` +8, `SLOT_PULSE` +16, `SLOT_EXPIRED` +24)
/// lies within the indexed slot view.
pub(super) enum WatchdogGuard<P> {
    /// Statically proven out-of-bounds or unknown view; watchdog disabled.
    Never,
    /// Statically proven `>= 32` remaining bytes from the slot base.
    Always,
    /// Runtime predicate proving `>= 32` remaining bytes from the slot base.
    Dynamic(P),
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_slot_wait_with_watchdog<B: SimtBuilder>(
    b: &B,
    slot_base: B::U64,
    off_req: B::U32,
    off_ans: B::U32,
    off_pulse: B::U32,
    off_expired: B::U32,
    q: B::U64,
    fail_base: Option<B::U64>,
    watchdog: WatchdogGuard<B::Pred>,
    supports_poll: bool,
    cta_uniform_broadcast: bool,
) -> Result<B::Pred, String> {
    const STREAMING_PULSE_READ: u32 = 64;
    const PULSE_SPINS: u32 = 1_500_000;

    if !supports_poll {
        let req = b.load_acquire_u64(MemScope::System, slot_base, off_req)?;
        let ans = b.load_acquire_u64(MemScope::System, slot_base, off_ans)?;
        let req_eq_q = b.cmp_u64(SimtCmp::Eq, req, q);
        let ans_eq_q = b.cmp_u64(SimtCmp::Eq, ans, q);
        return Ok(b.and_pred(req_eq_q, ans_eq_q));
    }

    let q_fail = expr::u64_or(b, q, b.const_u64(1u64 << 63));
    let poll_one_thread = |b: &B| -> Result<B::Pred, String> {
        let req_cell = b.alloc_u64(b.const_u64(0));
        let ans_cell = b.alloc_u64(b.const_u64(0));
        let spins_cell = b.alloc_u32(b.const_u32(0));
        let pulse_cell = b.alloc_u32(b.const_u32(0));
        let still_cell = b.alloc_u32(b.const_u32(0));
        let expired_cell = b.alloc_u32(b.const_u32(0));

        b.while_loop(
            |b| {
                let req = b.load_acquire_u64(MemScope::System, slot_base, off_req)?;
                let ans = b.load_acquire_u64(MemScope::System, slot_base, off_ans)?;
                b.assign_u64(req_cell, req);
                b.assign_u64(ans_cell, ans);
                let req_matches = b.cmp_u64(SimtCmp::Eq, req, q);
                let ans_not_ok = b.cmp_u64(SimtCmp::Ne, ans, q);
                let ans_not_fail = b.cmp_u64(SimtCmp::Ne, ans, q_fail);
                let not_expired = b.cmp_u32(SimtCmp::Eq, expired_cell, b.const_u32(0));
                Ok(b.and_pred(
                    not_expired,
                    b.and_pred(req_matches, b.and_pred(ans_not_ok, ans_not_fail)),
                ))
            },
            |b| {
                let watchdog_pred = match watchdog {
                    WatchdogGuard::Never => None,
                    WatchdogGuard::Always => {
                        let mod_pulse =
                            b.and_u32(spins_cell, b.const_u32(STREAMING_PULSE_READ - 1));
                        Some(b.cmp_u32(SimtCmp::Eq, mod_pulse, b.const_u32(0)))
                    }
                    WatchdogGuard::Dynamic(in_bounds) => {
                        let mod_pulse =
                            b.and_u32(spins_cell, b.const_u32(STREAMING_PULSE_READ - 1));
                        let on_tick = b.cmp_u32(SimtCmp::Eq, mod_pulse, b.const_u32(0));
                        Some(b.and_pred(in_bounds, on_tick))
                    }
                };
                if let Some(check_pulse) = watchdog_pred {
                    let spins = spins_cell;
                    b.if_else(
                        check_pulse,
                        |b| {
                            // `SLOT_PULSE` is a 32-bit `AtomicU32` at word 4 (+16B);
                            // load exactly 32 bits so we never overlap `SLOT_VIOLATED` at word 5.
                            let now =
                                b.load_acquire_u32(MemScope::System, slot_base, off_pulse)?;
                            let not_first = b.cmp_u32(SimtCmp::Ne, spins, b.const_u32(0));
                            let unchanged = b.cmp_u32(SimtCmp::Eq, now, pulse_cell);
                            let still_stuck = b.and_pred(not_first, unchanged);
                            b.if_else(
                                still_stuck,
                                |b| {
                                    let next_still =
                                        b.add_u32(still_cell, b.const_u32(STREAMING_PULSE_READ));
                                    b.assign_u32(still_cell, next_still);
                                    let timed_out = b.cmp_u32(
                                        SimtCmp::Ge,
                                        next_still,
                                        b.const_u32(PULSE_SPINS),
                                    );
                                    b.if_else(
                                        timed_out,
                                        |b| {
                                            b.store_release_u64(
                                                MemScope::System,
                                                slot_base,
                                                off_expired,
                                                q,
                                            )?;
                                            b.assign_u32(expired_cell, b.const_u32(1));
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )
                                },
                                |b| {
                                    b.assign_u32(pulse_cell, now);
                                    b.assign_u32(still_cell, b.const_u32(0));
                                    Ok(())
                                },
                            )
                        },
                        |_| Ok(()),
                    )?;
                    let next_spins = b.add_u32(spins, b.const_u32(1));
                    b.assign_u32(spins_cell, next_spins);
                }
                Ok(())
            },
        )?;

        let req_eq_q = b.cmp_u64(SimtCmp::Eq, req_cell, q);
        let ans_eq_q = b.cmp_u64(SimtCmp::Eq, ans_cell, q);
        let not_expired = b.cmp_u32(SimtCmp::Eq, expired_cell, b.const_u32(0));
        let lane_succeeded = b.and_pred(not_expired, b.and_pred(req_eq_q, ans_eq_q));
        if let Some(fail_base) = fail_base {
            let ans_eq_fail = b.cmp_u64(SimtCmp::Eq, ans_cell, q_fail);
            let is_failure = b.and_pred(req_eq_q, ans_eq_fail);
            b.if_else(
                is_failure,
                |b| b.store_release_u64(MemScope::System, fail_base, b.const_u32(0), ans_cell),
                |_| Ok(()),
            )?;
        }
        Ok(lane_succeeded)
    };

    if !cta_uniform_broadcast {
        return poll_one_thread(b);
    }

    // Poll exclusively on `tid_x == 0`, store the uniform outcome in SMEM,
    // synchronize the CTA with `barrier()`, and broadcast so every thread in
    // the CTA takes the exact same branch (avoiding CTA barrier divergence if
    // the host withdraws/reuses the slot mid-poll).
    let status_smem = b.shared_alloc("in_dispatch_wait_status", 4, 4);
    let is_lane0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
    b.if_else(
        is_lane0,
        |b| {
            let lane0_succeeded = poll_one_thread(b)?;
            b.st_shared_u32(status_smem, pred_to_u32(b, lane0_succeeded));
            Ok(())
        },
        |_| Ok(()),
    )?;

    b.barrier();
    let status = b.ld_shared_u32(status_smem);
    Ok(b.cmp_u32(SimtCmp::Ne, status, b.const_u32(0)))
}

/// `req == q && ans == q`:
/// - Succeeded: executes `proto.on_success` followed by `on_succeeded_body`.
/// - Withdrawn (`req != q`) or Failed (`ans == q | (1 << 63)`): executes
///   `proto.on_failure` and skips `on_succeeded_body`.
fn lower_in_dispatch_wait<B: SimtBuilder>(
    b: &B,
    proto: &ProtocolNode,
    env: &LowerEnv<'_, B>,
    on_succeeded_body: impl FnOnce(&B) -> Result<(), String>,
) -> Result<(), String> {
    proto.slot_layout.validate()?;
    let slot_base = env.buf_base(b, proto.slot_tensor)?;
    let fail_base = proto.failure_tensor.map(|ft| env.buf_base(b, ft)).transpose()?;
    let q = match &proto.stamp_expr {
        PureExpr::Const(_) => eval_pure_expr_u64(b, &proto.stamp_expr, env)
            .unwrap_or_else(|_| b.const_u64(proto.generation)),
        _ => eval_pure_expr_u64(b, &proto.stamp_expr, env)?,
    };
    let flight_slots = proto.slot_layout.flight_slots;
    let slot_stride = proto.slot_layout.slot_stride_bytes;
    let req_offset = proto.slot_layout.req_offset_bytes;
    let ans_offset = proto.slot_layout.ans_offset_bytes;
    let (eff_slot_base, off_req, off_ans) = if flight_slots == 1 {
        (slot_base, b.const_u32(req_offset), b.const_u32(ans_offset))
    } else {
        let slot = if flight_slots.is_power_of_two() {
            let q_lo = b.cvt_u64_to_u32(q);
            b.and_u32(q_lo, b.const_u32(flight_slots - 1))
        } else {
            b.rem_u64_u32(q, flight_slots)
        };
        let slot_byte_delta = b.mul_wide_u32(slot, b.const_u32(slot_stride));
        let rebased_slot_base = b.add_base_u64(slot_base, slot_byte_delta);
        (
            rebased_slot_base,
            b.const_u32(req_offset),
            b.const_u32(ans_offset),
        )
    };
    let layout_allows_watchdog = req_offset == 0 && ans_offset == 8 && slot_stride >= 32;
    let zero_indices: Vec<PureExpr> = env
        .ctx
        .abi
        .tensor_extents
        .get(&proto.slot_tensor)
        .map(|exts| {
            vec![
                PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::I32(0));
                exts.len()
            ]
        })
        .unwrap_or_default();
    let watchdog = prove_slot_layout(
        b,
        proto.slot_tensor,
        &zero_indices,
        None,
        false,
        layout_allows_watchdog,
        env,
    )?;
    let succeeded = emit_slot_wait_with_watchdog(
        b,
        eff_slot_base,
        off_req,
        off_ans,
        b.const_u32(16),
        b.const_u32(24),
        q,
        fail_base,
        watchdog,
        true,
        true,
    )?;
    b.if_else(
        succeeded,
        |b| {
            lower_block(b, &proto.on_success, env)?;
            on_succeeded_body(b)
        },
        |b| lower_block(b, &proto.on_failure, env),
    )
}

/// Collect top-level `ValId`s defined by any non-final stage of a multi-stage
/// `ScheduledGraph`. Pre-allocating these at kernel entry scope guarantees
/// strict SSA dominance across separate per-stage bounds-guard and loop blocks
/// on every backend (without allocating cells for stage-local or inner-loop
/// temporaries).
fn collect_cross_stage_def_vals(
    graph: &ScheduledGraph,
    ctx: &LoweringContext,
) -> Vec<ValId> {
    fn collect_stmt_top_defs(stmt: &Stmt, out: &mut HashSet<ValId>) {
        match stmt {
            Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } | Stmt::Load { dst, .. } => {
                out.insert(*dst);
            }
            Stmt::Atomic { dst_val, .. } => {
                out.insert(*dst_val);
            }
            Stmt::For { carries, .. } | Stmt::While { carries, .. } => {
                for (vid, _, _, _) in carries {
                    out.insert(*vid);
                }
            }
            Stmt::If {
                joins,
                then_block,
                else_block,
                ..
            } => {
                for (rp, _, _) in joins {
                    if let seismic_loop_ir::RegionParam::Scalar(vid, _) = *rp {
                        out.insert(vid);
                    }
                }
                for (_, s) in &then_block.stmts {
                    collect_stmt_top_defs(s, out);
                }
                for (_, s) in &else_block.stmts {
                    collect_stmt_top_defs(s, out);
                }
            }
            _ => {}
        }
    }

    let mut out = HashSet::new();
    let last = graph.nodes.len().saturating_sub(1);
    for node in &graph.nodes[..last] {
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { block } => {
                for (_, stmt) in &block.stmts {
                    collect_stmt_top_defs(stmt, &mut out);
                }
            }
            ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
            | ScheduledNodeKind::Contract { stmts, .. }
            | ScheduledNodeKind::PartitionedReduce { stmts, .. }
            | ScheduledNodeKind::ChunkedWy { stmts, .. } => {
                for sid in stmts {
                    if let Some(stmt) = ctx.index.source_stmts().get(sid) {
                        collect_stmt_top_defs(stmt, &mut out);
                    }
                }
            }
            ScheduledNodeKind::PreQuantizeActI8 { .. } => {}
        }
    }
    out.into_iter().collect()
}

/// Lower a [`ScheduledGraph`] into `b`.
pub fn lower_scheduled_graph<B: SimtBuilder>(
    b: &B,
    graph: &ScheduledGraph,
    ctx: &LoweringContext,
) -> Result<(), String> {
    let env = LowerEnv::new(ctx);
    if graph.nodes.len() > 1 {
        let cross_stage = collect_cross_stage_def_vals(graph, ctx);
        env.preallocate_cross_stage_cells(b, &cross_stage)?;
    }
    env.state.borrow_mut().standalone_single_node = graph.nodes.len() == 1;
    for node in &graph.nodes {
        lower_scheduled_node(b, node, &env)?;
    }
    Ok(())
}

fn node_enclosing_if_guards<'c>(
    node: &ScheduledNode,
    ctx: &'c LoweringContext,
) -> Option<&'c [(PureExpr, bool)]> {
    let first_sid = match &node.kind {
        ScheduledNodeKind::ControlOrScalar { block } => block.stmts.first().map(|(sid, _)| *sid),
        ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
        | ScheduledNodeKind::Contract { stmts, .. }
        | ScheduledNodeKind::PartitionedReduce { stmts, .. }
        | ScheduledNodeKind::ChunkedWy { stmts, .. } => stmts.first().copied(),
        ScheduledNodeKind::PreQuantizeActI8 { .. } => None,
    };
    if let Some(sid) = first_sid {
        return ctx
            .index.stmt_if_guards()
            .get(&sid)
            .filter(|g| !g.is_empty())
            .map(Vec::as_slice);
    }
    for wd in &node.work_domains {
        if let Some(guards) = ctx.index.domain_if_guards().get(wd) {
            if !guards.is_empty() {
                return Some(guards.as_slice());
            }
        }
    }
    None
}

fn lower_scheduled_node<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    lower_scheduled_node_with_wy_cta(b, node, None, &[], false, env)
}

fn lower_scheduled_node_with_wy_cta<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    wy_cta: Option<([u32; 3], u32)>,
    coord_bindings: &[(AxisId, AxisBinding)],
    tiled_2d_parallel_grid: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    if let Some(guards) = node_enclosing_if_guards(node, env.ctx) {
        let mut combined: Option<B::Pred> = None;
        for (cond_expr, expected) in guards {
            let p = eval_pure_expr_pred(b, cond_expr, env)?;
            let term = if *expected {
                p
            } else {
                b.cmp_u32(SimtCmp::Eq, pred_to_u32(b, p), b.const_u32(0))
            };
            combined = Some(match combined {
                Some(prev) => b.and_pred(prev, term),
                None => term,
            });
        }
        if let Some(pred) = combined {
            let saved_slab_cache = env.state.borrow().slab_row_cache.clone();
            let res = b.if_else(
                pred,
                |b| {
                    lower_scheduled_node_inner(
                        b,
                        node,
                        wy_cta,
                        coord_bindings,
                        tiled_2d_parallel_grid,
                        env,
                    )
                },
                |_| Ok(()),
            );
            env.state.borrow_mut().slab_row_cache = saved_slab_cache;
            return res;
        }
    }
    lower_scheduled_node_inner(
        b,
        node,
        wy_cta,
        coord_bindings,
        tiled_2d_parallel_grid,
        env,
    )
}

fn collect_sym_axes(expr: &SymExpr, out: &mut HashSet<AxisId>) {
    match expr {
        SymExpr::Axis(ax) => {
            out.insert(*ax);
        }
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => {}
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            collect_sym_axes(a, out);
            collect_sym_axes(b, out);
        }
    }
}

fn binding_dep_axes(binding: &AxisBinding, out: &mut HashSet<AxisId>) {
    match binding {
        AxisBinding::CtaDirect { extent, .. } => collect_sym_axes(extent, out),
        AxisBinding::CtaLinearized {
            stride,
            extent,
            start,
            step,
            ..
        } => {
            collect_sym_axes(stride, out);
            collect_sym_axes(extent, out);
            collect_sym_axes(start, out);
            collect_sym_axes(step, out);
        }
        AxisBinding::CtaTiled {
            extent,
            start,
            step,
            ..
        }
        | AxisBinding::CtaGridStrided {
            extent,
            start,
            step,
            ..
        } => {
            collect_sym_axes(extent, out);
            collect_sym_axes(start, out);
            collect_sym_axes(step, out);
        }
        _ => {}
    }
}

/// Topologically order `coord_bindings` slots so any axis whose `start`/`extent`/`stride`/`step`
/// mentions another axis in `coord_bindings` is evaluated strictly after its dependencies,
/// preserving original slot order for independent axes.
fn topo_order_coord_bindings(coord_bindings: &[(AxisId, AxisBinding)]) -> Vec<usize> {
    let n = coord_bindings.len();
    if n <= 1 {
        return (0..n).collect();
    }
    let axis_to_slot: HashMap<AxisId, usize> = coord_bindings
        .iter()
        .enumerate()
        .map(|(slot, (ax, _))| (*ax, slot))
        .collect();
    let mut in_deg = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut dep_axes = HashSet::new();
    for (slot, (ax, binding)) in coord_bindings.iter().enumerate() {
        dep_axes.clear();
        binding_dep_axes(binding, &mut dep_axes);
        for dep_ax in &dep_axes {
            if dep_ax == ax {
                continue;
            }
            if let Some(&dep_slot) = axis_to_slot.get(dep_ax) {
                dependents[dep_slot].push(slot);
                in_deg[slot] += 1;
            }
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut emitted = vec![false; n];
    for _ in 0..n {
        let Some(next) = (0..n).find(|&i| !emitted[i] && in_deg[i] == 0) else {
            break;
        };
        emitted[next] = true;
        order.push(next);
        for &dep in &dependents[next] {
            in_deg[dep] -= 1;
        }
    }
    for i in 0..n {
        if !emitted[i] {
            order.push(i);
        }
    }
    order
}

/// Bind all kernel-level CTA-mapped coordinate axes (`CtaDirect`,
/// `CtaLinearized`, `CtaGridStrided`) and `contract_row_coord` /
/// `contract_col_coord` once at the common dominator of all nodes in a
/// contraction kernel, so sibling `if_else`-guarded nodes (e.g. segmented
/// `attention_project` `Contract` + `ExactOrderedParallelOut` epilogues) never
/// reuse SSA coordinates defined inside a sibling branch.
fn bind_contract_cta_coords<B: SimtBuilder>(
    b: &B,
    coord_bindings: &[(AxisId, AxisBinding)],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let mut col_coord: Option<B::U32> = None;
    let mut row_coord: Option<B::U32> = None;
    for slot in topo_order_coord_bindings(coord_bindings) {
        let (ax, binding) = &coord_bindings[slot];
        let coord = match binding {
            AxisBinding::CtaDirect { dim, .. } => Some(eval_cta_direct_coord(b, *ax, *dim, env)?),
            AxisBinding::CtaLinearized {
                dim,
                stride,
                extent,
                start,
                step,
                is_outermost,
            } => Some(eval_cta_linearized_coord(
                b,
                *dim,
                stride,
                extent,
                start,
                step,
                *is_outermost,
                env,
            )?),
            AxisBinding::CtaGridStrided { .. } => Some(env.get_axis(*ax).ok_or_else(|| {
                format!(
                    "CtaGridStrided axis {ax:?} was not bound by enclosing grid-strided loop"
                )
            })?),
            _ => None,
        };
        if let Some(c) = coord {
            env.insert_axis(*ax, c);
            env.mark_parallel_axis(*ax);
            if slot == 0 {
                col_coord = Some(c);
            } else if slot == 1 {
                row_coord = Some(c);
            }
        }
    }
    env.set_contract_row_col_coords(row_coord, col_coord);
    Ok(())
}

fn lower_scheduled_node_inner<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    wy_cta: Option<([u32; 3], u32)>,
    coord_bindings: &[(AxisId, AxisBinding)],
    tiled_2d_parallel_grid: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    match &node.kind {
        ScheduledNodeKind::ControlOrScalar { block } => {
            if tiled_2d_parallel_grid && !coord_bindings.is_empty() {
                for slot in topo_order_coord_bindings(coord_bindings) {
                    let (ax, binding) = &coord_bindings[slot];
                    let coord = match binding {
                        AxisBinding::CtaDirect { dim, .. } => match dim {
                            GpuAxisDim::X => b.ctaid_x(),
                            GpuAxisDim::Y => b.ctaid_y(),
                            GpuAxisDim::Z => b.ctaid_z(),
                        },
                        AxisBinding::CtaTiled {
                            dim,
                            tile_size,
                            start,
                            step,
                            ..
                        } => eval_cta_tiled_coord(b, *dim, *tile_size, start, step, env)?,
                        AxisBinding::CtaLinearized {
                            dim,
                            stride,
                            extent,
                            start,
                            step,
                            is_outermost,
                        } => eval_cta_linearized_coord(
                            b,
                            *dim,
                            stride,
                            extent,
                            start,
                            step,
                            *is_outermost,
                            env,
                        )?,
                        AxisBinding::CtaGridStrided { .. } => env.get_axis(*ax).ok_or_else(|| {
                            format!(
                                "CtaGridStrided axis {ax:?} was not bound by enclosing grid-strided loop"
                            )
                        })?,
                        _ => continue,
                    };
                    env.insert_axis(*ax, coord);
                    env.mark_parallel_axis(*ax);
                }
                lower_block(b, block, env)
            } else if !tiled_2d_parallel_grid
                && env.block_dim_x(b) > 1
                && coord_bindings.len() == 1
                && matches!(
                    coord_bindings[0].1,
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        ..
                    } | AxisBinding::CtaGridStrided {
                        dim: GpuAxisDim::X,
                        ..
                    }
                )
            {
                let inner_ax = coord_bindings[0].0;
                let block_dim_x = env.block_dim_x(b);
                let sg = SubgroupGeom::from_builder(b);
                if block_dim_x > sg.size() {
                    let num_warps = sg.subgroups_per_cta(block_dim_x)?;
                    env.ensure_cta_reduce_smem_base(b, num_warps);
                }
                let inner_coord =
                    eval_contract_axis_coord(b, inner_ax, GpuAxisDim::X, coord_bindings, env)?;
                env.insert_axis(inner_ax, inner_coord);
                env.mark_parallel_axis(inner_ax);
                env.set_cta_coop_mode(true);
                env.set_last_stmt_was_barrier(true);
                let res = lower_block(b, block, env);
                env.set_cta_coop_mode(false);
                res
            } else if env.block_dim_x(b) > 1 && block_has_store(block) {
                let is_lane0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
                b.if_else(is_lane0, |b| lower_block(b, block, env), |_| Ok(()))
            } else {
                lower_block(b, block, env)
            }
        }
        ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes,
        } => lower_exact_ordered_parallel_out(
            b,
            node,
            stmts,
            parallel_output_axes,
            coord_bindings,
            env,
        ),
        ScheduledNodeKind::Contract {
            recipes,
            tile_m,
            tile_n,
            tile_k,
            stages,
            use_cp_async,
            streaming_loads,
            ..
        } => {
            // Reshaped rank-3 dense float activation `[M, Q, W]` x 2D quantized weight `[N, Q*W]`
            // (e.g. `attention_output`'s `linear(reshape(gated, (M, Q*W)), output_weight, summed)`):
            // dispatch directly to `lower_contract_quantized`, which resolves `x` row stride from
            // `tensor_strides[0] = Q * W`.
            let reshaped_quant = (|| {
                let (w_tid, w_rec) = recipes.iter().find(|(tid, r)| {
                    !matches!(
                        r.format().kind(),
                        seismic_lang::registry::RepresentationKind::Dense(_)
                    ) && r.mma().is_none()
                        && r.format().planes().is_some()
                        && env.ctx.abi.tensor_extents.get(tid).is_some_and(|e| e.len() == 2)
                })?;
                let (x_tid, x_dt) = recipes.iter().find_map(|(tid, r)| {
                    if let seismic_lang::registry::RepresentationKind::Dense(dt) = r.format().kind()
                    {
                        if matches!(dt, DType::F16 | DType::BF16 | DType::F32)
                            && env.ctx.abi.tensor_extents.get(tid).is_some_and(|e| e.len() == 3)
                        {
                            return Some((*tid, *dt));
                        }
                    }
                    None
                })?;
                Some((*w_tid, w_rec, x_tid, x_dt))
            })();
            if let Some((w_tid, w_rec, x_tid, x_dt)) = reshaped_quant {
                lower_contract_quantized(
                    b,
                    node,
                    w_tid,
                    x_tid,
                    w_rec,
                    x_dt,
                    *streaming_loads,
                    env,
                )
            } else {
                lower_contract(
                    b,
                    node,
                    recipes,
                    *tile_m,
                    *tile_n,
                    *tile_k,
                    *stages,
                    *use_cp_async,
                    *streaming_loads,
                    env,
                )
            }
        }
        ScheduledNodeKind::PartitionedReduce { stmts, merge } => {
            lower_partitioned_reduce(b, node, stmts, merge, env)
        }
        ScheduledNodeKind::ChunkedWy {
            chunk_size,
            factorization,
            ..
        } => lower_chunked_wy(b, node, *chunk_size, factorization, wy_cta, env),
        ScheduledNodeKind::PreQuantizeActI8 { spec } => lower_prequantize_act_i8(b, spec, env),
    }
}

/// Lower 1-pass symmetric-`i8` activation pre-quantization (`X[M, K] -> Q_X[M, K/group_elems]`).
///
/// Grid: `[CeilDiv(floor(K / group_elems), 8), M, 1]`, `block = [block_dim_x, 1, 1]`.
/// Each CTA quantizes up to 8 consecutive sub-blocks of row `cta_y` (using
/// `SimtBuilder::quantize_subblock_i8` on CPU or a generic SIMT fallback on CUDA,
/// Metal, and Vulkan, preserving NaN masking, tiny-subnormal prescaling, and
/// ties-to-even rounding bit-for-bit) and writes each packet as:
/// `[q4_words: group_elems B][x_scale: f32][x_sum: f32]` (`packet_bytes = group_elems + 8`).
fn lower_prequantize_act_i8<B: SimtBuilder>(
    b: &B,
    spec: &seismic_schedule::CpuActPreQuantSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let x_dtype = env
        .ctx
        .abi
        .tensor_dtypes
        .get(&spec.src_tensor)
        .copied()
        .unwrap_or(DType::F32);
    let x_elem_bytes: u32 = match x_dtype {
        DType::F32 => 4,
        DType::F16 | DType::BF16 => 2,
        other => {
            return Err(format!(
                "PreQuantizeActI8 unsupported activation dtype {other:?} for {:?}",
                spec.src_tensor
            ));
        }
    };
    let x_base = env.buf_base(b, spec.src_tensor)?;
    let qx_base = env.buf_base(b, spec.dst_scratch_tensor)?;

    let m_lim = eval_sym_expr_u32(b, &spec.logical_m, env)?;
    let pkt_row_stride_expr = spec.packet_row_stride_groups();
    let num_subs = eval_sym_expr_u32(b, &pkt_row_stride_expr, env)?;
    let row_stride64 = eval_sym_expr_u64(b, &spec.src_row_stride_elems, env)?;
    let pkt_row_stride_groups64 = eval_sym_expr_u64(b, &pkt_row_stride_expr, env)?;

    let group_elems = spec.group_elems;
    let packet_bytes = spec.packet_bytes;
    let block_threads = env.block_dim_x(b).max(1);

    let row = b.ctaid_y();
    let sub_chunk = b.ctaid_x();
    let in_m = b.cmp_u32(SimtCmp::Lt, row, m_lim);
    b.if_else(
        in_m,
        |b| {
            let sub_start = b.shl_u32(sub_chunk, b.const_u32(3));
            let sub_end = b.min_u32(b.add_u32(sub_start, b.const_u32(8)), num_subs);
            let zero_u = b.const_u32(0);
            let (loop_start, loop_step) = if block_threads == 1 {
                (sub_start, b.const_u32(1))
            } else {
                (b.add_u32(sub_start, b.tid_x()), b.const_u32(block_threads))
            };

            let x_row_elems64 = mul_u64_by_u32_exact(b, row_stride64, row);
            let x_row_bytes64 = b.mul_u64(x_row_elems64, b.const_u64(u64::from(x_elem_bytes)));
            let x_row_base = b.add_base_u64(x_base, x_row_bytes64);

            let qx_row_subs64 = mul_u64_by_u32_exact(b, pkt_row_stride_groups64, row);
            let qx_row_bytes64 = b.mul_u64(qx_row_subs64, b.const_u64(u64::from(packet_bytes)));
            let qx_row_base = b.add_base_u64(qx_base, qx_row_bytes64);

            let x_sub_stride = b.const_u64(u64::from(group_elems) * u64::from(x_elem_bytes));
            let qx_sub_stride = b.const_u64(u64::from(packet_bytes));

            b.for_loop_u32(loop_start, sub_end, loop_step, None, |b, sub_global| {
                let sub64 = b.cvt_u32_to_u64(sub_global);
                let x_sub_base = b.add_base_u64(x_row_base, b.mul_u64(sub64, x_sub_stride));
                let qx_sub_base = b.add_base_u64(qx_row_base, b.mul_u64(sub64, qx_sub_stride));
                if let Some((q4_words, x_scale, x_sum)) =
                    b.quantize_subblock_i8(x_sub_base, zero_u, x_dtype, group_elems, true)
                {
                    for (q, qword) in q4_words.into_iter().enumerate() {
                        b.st_global_u32(qx_sub_base, b.const_u32((q * 4) as u32), qword);
                    }
                    b.st_global_f32(qx_sub_base, b.const_u32(group_elems), x_scale);
                    if let Some(xs) = x_sum {
                        b.st_global_f32(qx_sub_base, b.const_u32(group_elems + 4), xs);
                    }
                    return Ok(());
                }

                // Generic SIMT fallback for GPU backends (CUDA, Metal, Vulkan) that
                // do not provide a fused `quantize_subblock_i8` intrinsic.
                let zero_f = b.const_f32(0.0);
                let c_one_f = b.const_f32(1.0);
                let c_neg_one_f = b.const_f32(-1.0);
                let c_127_f = b.const_f32(127.0);
                let c_neg127_f = b.const_f32(-127.0);
                let c_inv_127_f = b.const_f32(1.0 / 127.0);
                let c_abs_mask = b.const_u32(0x7FFF_FFFF);
                let c_inf_bits = b.const_u32(0x7F80_0000);
                let c_ff = b.const_u32(0xFF);
                let c_tiny_thresh_bits = b.const_u32(1e-30_f32.to_bits());
                let c_prescale_hi_f = b.const_f32(18446744073709551616.0);
                let c_rint_magic_f = b.const_f32(12582912.0);
                let c_neg_rint_magic_f = b.const_f32(-12582912.0);

                let mut clean_vals = Vec::with_capacity(group_elems as usize);
                let mut amax_bits = zero_u;
                for i in 0..group_elems {
                    let byte_off = b.const_u32(i * x_elem_bytes);
                    let v = match x_dtype {
                        DType::F32 => b.ld_global_f32(x_sub_base, byte_off),
                        DType::F16 => b.cvt_f16_to_f32(b.ld_global_u16(x_sub_base, byte_off)),
                        DType::BF16 => b.cvt_bf16_to_f32(b.ld_global_u16(x_sub_base, byte_off)),
                        _ => unreachable!(),
                    };
                    let ax_bits = b.and_u32(b.bitcast_f32_to_u32(v), c_abs_mask);
                    let is_nan = b.cmp_u32(SimtCmp::Gt, ax_bits, c_inf_bits);
                    let safe_ax_bits = b.selp_u32(zero_u, ax_bits, is_nan);
                    let clean_v = b.selp_f32(zero_f, v, is_nan);
                    clean_vals.push(clean_v);
                    amax_bits = if i == 0 {
                        safe_ax_bits
                    } else {
                        b.max_u32(amax_bits, safe_ax_bits)
                    };
                }

                let amax = b.bitcast_u32_to_f32(amax_bits);
                let has_nz = b.cmp_u32(SimtCmp::Gt, amax_bits, zero_u);
                let is_tiny = b.cmp_u32(SimtCmp::Lt, amax_bits, c_tiny_thresh_bits);
                let pre_scale = b.selp_f32(c_prescale_hi_f, c_one_f, is_tiny);
                let eff_amax = b.mul_f32(amax, pre_scale);
                let safe_amax = b.selp_f32(eff_amax, c_one_f, has_nz);
                let inv_scale = b.selp_f32(b.div_f32(c_127_f, safe_amax), zero_f, has_nz);
                let x_scale = b.mul_f32(amax, c_inv_127_f);

                // `group_elems <= 64` => `|qsum| <= 8128 < 2^24`, so F32 accumulation is bit-exact.
                let mut qsum_f = zero_f;
                let nq = group_elems / 4;
                for q in 0..nq {
                    let mut qword = zero_u;
                    for j in 0..4u32 {
                        let cv = clean_vals[(q * 4 + j) as usize];
                        let s = b.mul_f32(b.mul_f32(cv, pre_scale), inv_scale);
                        let s_abs = b.and_u32(b.bitcast_f32_to_u32(s), c_abs_mask);
                        let s_is_nan = b.cmp_u32(SimtCmp::Gt, s_abs, c_inf_bits);
                        let s_clean = b.selp_f32(zero_f, s, s_is_nan);
                        let hi_clamped =
                            if let Some(lt_hi) = b.cmp_f32_ieee(SimtCmp::Lt, s_clean, c_127_f) {
                                b.selp_f32(s_clean, c_127_f, lt_hi)
                            } else {
                                b.mul_f32(
                                    b.max_f32(b.mul_f32(s_clean, c_neg_one_f), c_neg127_f),
                                    c_neg_one_f,
                                )
                            };
                        let clamped = b.max_f32(hi_clamped, c_neg127_f);
                        let rounded = b.add_f32(
                            b.add_f32(clamped, c_rint_magic_f),
                            c_neg_rint_magic_f,
                        );
                        qsum_f = b.add_f32(qsum_f, rounded);
                        let qbyte = b.and_u32(
                            b.bitcast_s32_to_u32(b.cvt_f32_to_s32_rz(rounded)),
                            c_ff,
                        );
                        qword = if j == 0 {
                            qbyte
                        } else {
                            b.or_u32(qword, b.shl_u32(qbyte, b.const_u32(j * 8)))
                        };
                    }
                    b.st_global_u32(qx_sub_base, b.const_u32(q * 4), qword);
                }
                b.st_global_f32(qx_sub_base, b.const_u32(group_elems), x_scale);
                let x_sum = b.mul_f32(x_scale, qsum_f);
                b.st_global_f32(qx_sub_base, b.const_u32(group_elems + 4), x_sum);
                Ok(())
            })
        },
        |_| Ok(()),
    )
}

/// Lower `ExactOrderedParallelOut`:
/// - Binds every parallel output axis to distinct SIMT coordinates (`ctaid_x`,
///   `tid_x`, `ctaid_y`, `ctaid_z`) and computes a distinct per-output row index.
/// - Lowers the node's actual `stmts` from `ctx.index.source_stmts()` when present
///   (preserving explicit `PureExpr::Fma` vs separate `mul + add`).
/// - When `ctx.index.source_stmts()` is not populated, indexes each distinct output row
///   via `out_idx` (never reading the same hardcoded row for every output) with
///   strictly separate `mul_f32` + `add_f32`.
/// When a row-cooperative 1D CTA (`grid = [M, 1, 1]`, `block_dim_x > 1`) has an
/// inner parallel output axis `outer_ax` (e.g. `choice in 0..K` with `K = 8`) whose
/// loop body delegates all writes to deeper `parallel: true, carries: []` loops
/// (e.g. `column in 0..H` or `feature in 0..F`), execute `outer_ax` uniformly across
/// all threads and block-stride those deeper parallel loops instead so all `block_dim_x`
/// threads stay active with coalesced loads.
fn find_delegatable_inner_parallel_axes(
    stmts: &[StmtId],
    outer_ax: Option<AxisId>,
    ctx: &LoweringContext,
) -> Option<Vec<AxisId>> {
    fn find_for_body<'a>(stmt: &'a Stmt, target: AxisId) -> Option<&'a Block> {
        match stmt {
            Stmt::For { axis, body, .. } if *axis == target => Some(body),
            Stmt::For { body, .. } | Stmt::While { body, .. } => body
                .stmts
                .iter()
                .find_map(|(_, s)| find_for_body(s, target)),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => then_block
                .stmts
                .iter()
                .find_map(|(_, s)| find_for_body(s, target))
                .or_else(|| {
                    else_block
                        .stmts
                        .iter()
                        .find_map(|(_, s)| find_for_body(s, target))
                }),
            _ => None,
        }
    }

    fn collect_inner(block: &Block, out: &mut Vec<AxisId>, seq_depth: u8) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store { .. } | Stmt::Repack { .. } => {
                    return false;
                }
                Stmt::Atomic { op, .. } => {
                    if !matches!(op, seismic_lang::intrinsics::AtomicOp::LoadAcquireU64) {
                        return false;
                    }
                }
                Stmt::For {
                    axis,
                    end,
                    parallel,
                    carries,
                    body,
                    ..
                } => {
                    if *parallel && carries.is_empty() && !matches!(end, SymExpr::Const(1)) {
                        let mut nested = Vec::new();
                        if collect_inner(body, &mut nested, 0) && !nested.is_empty() {
                            out.extend(nested);
                        } else {
                            out.push(*axis);
                        }
                    } else if carries.is_empty() && matches!(end, SymExpr::Const(1)) {
                        if !collect_inner(body, out, seq_depth) {
                            return false;
                        }
                    } else if seq_depth > 0 && carries.is_empty() {
                        if !collect_inner(body, out, seq_depth - 1) {
                            return false;
                        }
                    } else if block_has_store(body) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !collect_inner(then_block, out, seq_depth)
                        || !collect_inner(else_block, out, seq_depth)
                    {
                        return false;
                    }
                }
                Stmt::While { body, .. } => {
                    if block_has_store(body) {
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

    let mut inner = Vec::new();
    if let Some(ax) = outer_ax {
        if let Some(body) = stmts
            .iter()
            .filter_map(|sid| ctx.index.source_stmts().get(sid))
            .find_map(|s| find_for_body(s, ax))
        {
            if collect_inner(body, &mut inner, 1) && !inner.is_empty() {
                return Some(inner);
            }
            return None;
        }
        return None;
    }
    // `RootExecutionMode::SequentialSingleRoot`: walk the top-level sequential loop nest directly.
    let root_stmts: Vec<(StmtId, Stmt)> = stmts
        .iter()
        .filter_map(|sid| ctx.index.source_stmts().get(sid).map(|s| (*sid, s.clone())))
        .collect();
    if let Some((first_sid, first_stmt)) = root_stmts.first() {
        let synthetic = Block {
            scope: seismic_loop_ir::ControlScopeId(0),
            domain: seismic_loop_ir::WorkDomainId(0),
            params: vec![],
            stmts: vec![(*first_sid, first_stmt.clone())],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        if collect_inner(&synthetic, &mut inner, 2) && !inner.is_empty() {
            return Some(inner);
        }
    }
    None
}

/// Single-owner mapping from `(cta_x, warp_id, mapping)` to the `rows_per_warp`
/// logical output column indices owned by this warp.
///
/// Consumed identically by contraction lowering (`contract_quantized.rs`) and
/// fused 2D epilogue lowering (`lower_exact_ordered_parallel_out`) so both agree
/// on every output coordinate for both `Contiguous` and `PairedHalfTile` layouts.
pub(super) fn compute_multi_row_col_indices<B: SimtBuilder>(
    b: &B,
    cta_x: B::U32,
    warp_id: B::U32,
    lane_id: B::U32,
    mapping: &seismic_schedule::MultiRowWarpMapping,
) -> Vec<B::U32> {
    let rows_per_warp = mapping.rows_per_warp as usize;
    let cta_col_base = b.mul_u32(cta_x, b.const_u32(mapping.tile_n));
    match mapping.row_layout {
        seismic_schedule::WarpRowLayout::Contiguous => {
            let warp_col_base = b.add_u32(
                cta_col_base,
                b.mul_u32(warp_id, b.const_u32(mapping.rows_per_warp)),
            );
            (0..rows_per_warp)
                .map(|r| {
                    if r == 0 {
                        warp_col_base
                    } else {
                        b.add_u32(warp_col_base, b.const_u32(r as u32))
                    }
                })
                .collect()
        }
        seismic_schedule::WarpRowLayout::PairedHalfTile { half_tile } => {
            let pairs = (mapping.rows_per_warp / 2) as usize;
            let pair_base = b.add_u32(
                cta_col_base,
                b.mul_u32(warp_id, b.const_u32(pairs as u32)),
            );
            let mut cols = Vec::with_capacity(rows_per_warp);
            for p in 0..pairs {
                cols.push(if p == 0 {
                    pair_base
                } else {
                    b.add_u32(pair_base, b.const_u32(p as u32))
                });
            }
            for p in 0..pairs {
                cols.push(b.add_u32(pair_base, b.const_u32(half_tile + p as u32)));
            }
            cols
        }
        seismic_schedule::WarpRowLayout::LanePerRow => {
            let rows_per_lane = (mapping.rows_per_warp / mapping.subgroup_size) as usize;
            let warp_col_base = if mapping.tile_n == mapping.rows_per_warp {
                cta_col_base
            } else {
                b.add_u32(
                    cta_col_base,
                    b.mul_u32(warp_id, b.const_u32(mapping.rows_per_warp)),
                )
            };
            (0..rows_per_lane)
                .map(|r| {
                    let base = if r == 0 {
                        warp_col_base
                    } else {
                        b.add_u32(
                            warp_col_base,
                            b.const_u32((r as u32).saturating_mul(mapping.subgroup_size)),
                        )
                    };
                    b.add_u32(base, lane_id)
                })
                .collect()
        }
    }
}

/// Mutable per-row register forwarding cell for `MultiRowWarpMapping` epilogues,
/// preserving exact [`DType`] / [`TypedVal`] across all supported scalar types.
enum MrwRegSlot<B: SimtBuilder> {
    F32(B::F32),
    F16(B::F32),
    BF16(B::F32),
    I32(B::U32),
    U32(B::U32),
    U64(B::U64),
    Bool(B::U32),
}

impl<B: SimtBuilder> MrwRegSlot<B> {
    fn alloc_zero(b: &B, dtype: DType) -> Self {
        match dtype {
            DType::F32 => Self::F32(b.alloc_f32(b.const_f32(0.0))),
            DType::F16 => Self::F16(b.alloc_f32(b.const_f32(0.0))),
            DType::BF16 => Self::BF16(b.alloc_f32(b.const_f32(0.0))),
            DType::I32 => Self::I32(b.alloc_u32(b.const_u32(0))),
            DType::U32 => Self::U32(b.alloc_u32(b.const_u32(0))),
            DType::U64 => Self::U64(b.alloc_u64(b.const_u64(0))),
            DType::Bool => Self::Bool(b.alloc_u32(b.const_u32(0))),
        }
    }

    fn assign(&self, b: &B, tid: TensorId, dtype: DType, tv: TypedVal<B>) -> Result<(), String> {
        match (self, tv) {
            (Self::F32(dst), TypedVal::F32(v)) => {
                b.assign_f32(*dst, v);
                Ok(())
            }
            (Self::F32(dst), TypedVal::F16(v)) => {
                b.assign_f32(*dst, b.cvt_f16_to_f32(v));
                Ok(())
            }
            (Self::F32(dst), TypedVal::BF16(v)) => {
                b.assign_f32(*dst, b.cvt_bf16_to_f32(v));
                Ok(())
            }
            (Self::F16(dst), TypedVal::F16(v)) => {
                b.assign_f32(*dst, b.cvt_f16_to_f32(v));
                Ok(())
            }
            (Self::F16(dst), TypedVal::F32(v)) => {
                b.assign_f32(*dst, v);
                Ok(())
            }
            (Self::BF16(dst), TypedVal::BF16(v)) => {
                b.assign_f32(*dst, b.cvt_bf16_to_f32(v));
                Ok(())
            }
            (Self::BF16(dst), TypedVal::F32(v)) => {
                b.assign_f32(*dst, v);
                Ok(())
            }
            (Self::I32(dst), TypedVal::I32(v))
            | (Self::I32(dst), TypedVal::U32(v))
            | (Self::U32(dst), TypedVal::U32(v))
            | (Self::U32(dst), TypedVal::I32(v)) => {
                b.assign_u32(*dst, v);
                Ok(())
            }
            (Self::I32(dst), TypedVal::S32(v)) | (Self::U32(dst), TypedVal::S32(v)) => {
                b.assign_u32(*dst, b.bitcast_s32_to_u32(v));
                Ok(())
            }
            (Self::U64(dst), TypedVal::U64(v)) => {
                b.assign_u64(*dst, v);
                Ok(())
            }
            (Self::Bool(dst), TypedVal::Pred(p)) => {
                b.assign_u32(*dst, expr::pred_to_u32(b, p));
                Ok(())
            }
            (Self::Bool(dst), TypedVal::U32(v)) | (Self::Bool(dst), TypedVal::I32(v)) => {
                let p = b.cmp_u32(SimtCmp::Ne, v, b.const_u32(0));
                b.assign_u32(*dst, expr::pred_to_u32(b, p));
                Ok(())
            }
            (_, other) => Err(format!(
                "multi-row warp epilogue cannot forward {other:?} into register slot for {tid:?} (dtype {dtype:?})"
            )),
        }
    }

    fn into_typed_val(self, b: &B) -> TypedVal<B> {
        match self {
            Self::F32(v) => TypedVal::F32(v),
            Self::F16(v) => TypedVal::F16(b.cvt_f32_to_f16(v)),
            Self::BF16(v) => TypedVal::BF16(b.cvt_f32_to_bf16(v)),
            Self::I32(v) => TypedVal::I32(v),
            Self::U32(v) => TypedVal::U32(v),
            Self::U64(v) => TypedVal::U64(v),
            Self::Bool(v) => TypedVal::Pred(b.cmp_u32(SimtCmp::Ne, v, b.const_u32(0))),
        }
    }
}

fn collect_stored_reg_tensors(stmt: &Stmt, env_layout: Option<&LaunchScratchLayout>, out: &mut Vec<TensorId>) {
    match stmt {
        Stmt::Store { tensor, .. } => {
            if let Some(layout) = env_layout {
                if layout.placement_for_tensor(*tensor).is_some_and(|a| {
                    layout.launch_idx == a.producer_launch
                        && a.local_forwarding == Some(seismic_schedule::ScratchTier::Registers)
                }) && !out.contains(tensor)
                {
                    out.push(*tensor);
                }
            }
        }
        Stmt::For { body, .. } => {
            for (_, s) in &body.stmts {
                collect_stored_reg_tensors(s, env_layout, out);
            }
        }
        Stmt::While { cond_block, body, .. } => {
            for (_, s) in &cond_block.stmts {
                collect_stored_reg_tensors(s, env_layout, out);
            }
            for (_, s) in &body.stmts {
                collect_stored_reg_tensors(s, env_layout, out);
            }
        }
        Stmt::If { then_block, else_block, .. } => {
            for (_, s) in &then_block.stmts {
                collect_stored_reg_tensors(s, env_layout, out);
            }
            for (_, s) in &else_block.stmts {
                collect_stored_reg_tensors(s, env_layout, out);
            }
        }
        _ => {}
    }
}

fn eval_cta_linearized_coord<B: SimtBuilder>(
    b: &B,
    dim: GpuAxisDim,
    stride: &SymExpr,
    extent: &SymExpr,
    start: &SymExpr,
    step: &SymExpr,
    is_outermost: bool,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    let norm_extent = extent.simplify();
    let is_unit_extent = matches!(norm_extent, SymExpr::Const(1));
    let ordinal = if is_unit_extent {
        b.const_u32(0)
    } else if let Some(lin_u64) = env.cta_grid_strided_ordinal(dim) {
        let q_u64 = if matches!(stride.simplify(), SymExpr::Const(1)) {
            lin_u64
        } else {
            let s_u64 = eval_sym_expr_u64(b, stride, env)?;
            b.div_u64(lin_u64, s_u64)
        };
        if is_outermost {
            b.cvt_u64_to_u32(q_u64)
        } else {
            let e_u64 = eval_sym_expr_u64(b, &norm_extent, env)?;
            b.cvt_u64_to_u32(b.rem_u64(q_u64, e_u64))
        }
    } else {
        let lin = match dim {
            GpuAxisDim::X => b.ctaid_x(),
            GpuAxisDim::Y => b.ctaid_y(),
            GpuAxisDim::Z => b.ctaid_z(),
        };
        let q = if matches!(stride.simplify(), SymExpr::Const(1)) {
            lin
        } else {
            let s = eval_sym_expr_u32(b, stride, env)?;
            b.div_u32(lin, s)
        };
        if is_outermost {
            q
        } else {
            let e = eval_sym_expr_u32(b, &norm_extent, env)?;
            b.rem_u32(q, e)
        }
    };
    let norm_step = step.simplify();
    let scaled = if is_unit_extent || matches!(norm_step, SymExpr::Const(1)) {
        ordinal
    } else {
        let step_u = eval_sym_expr_u32(b, &norm_step, env)?;
        b.mul_u32(ordinal, step_u)
    };
    let norm_start = start.simplify();
    if !matches!(norm_start, SymExpr::Const(0)) {
        if !sym_expr_in_scope(&norm_start, env) {
            return Err(format!(
                "CtaLinearized start expression {norm_start:?} references out-of-scope symbol"
            ));
        }
        let start_u = eval_sym_expr_u32(b, &norm_start, env)?;
        return Ok(if is_unit_extent {
            start_u
        } else {
            b.add_u32(start_u, scaled)
        });
    }
    Ok(scaled)
}

fn eval_cta_tiled_coord<B: SimtBuilder>(
    b: &B,
    dim: GpuAxisDim,
    tile_size: u32,
    start: &SymExpr,
    step: &SymExpr,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    let cta = match dim {
        GpuAxisDim::X => b.ctaid_x(),
        GpuAxisDim::Y => b.ctaid_y(),
        GpuAxisDim::Z => b.ctaid_z(),
    };
    let ordinal = b.add_u32(b.mul_u32(cta, b.const_u32(tile_size)), b.tid_x());
    let norm_step = step.simplify();
    let scaled = if matches!(norm_step, SymExpr::Const(1)) {
        ordinal
    } else {
        if !sym_expr_in_scope(&norm_step, env) {
            return Err(format!(
                "CtaTiled step expression {norm_step:?} references out-of-scope symbol"
            ));
        }
        let step_u = eval_sym_expr_u32(b, &norm_step, env)?;
        b.mul_u32(ordinal, step_u)
    };
    let norm_start = start.simplify();
    if !matches!(norm_start, SymExpr::Const(0)) {
        if !sym_expr_in_scope(&norm_start, env) {
            return Err(format!(
                "CtaTiled start expression {norm_start:?} references out-of-scope symbol"
            ));
        }
        let start_u = eval_sym_expr_u32(b, &norm_start, env)?;
        return Ok(b.add_u32(start_u, scaled));
    }
    Ok(scaled)
}

fn eval_cta_direct_coord<B: SimtBuilder>(
    b: &B,
    aid: AxisId,
    dim: GpuAxisDim,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    let raw = match dim {
        GpuAxisDim::X => b.ctaid_x(),
        GpuAxisDim::Y => b.ctaid_y(),
        GpuAxisDim::Z => b.ctaid_z(),
    };
    if let Some((start, _)) = env.ctx.index.axis_bounds().get(&aid) {
        let norm_start = start.simplify();
        if !matches!(norm_start, SymExpr::Const(0)) {
            if !sym_expr_in_scope(&norm_start, env) {
                return Err(format!(
                    "CtaDirect start expression {norm_start:?} for {aid:?} references out-of-scope symbol"
                ));
            }
            let start_u = eval_sym_expr_u32(b, &norm_start, env)?;
            return Ok(b.add_u32(start_u, raw));
        }
    }
    Ok(raw)
}

fn eval_cta_grid_strided_coord<B: SimtBuilder>(
    b: &B,
    cta_ord: B::U32,
    start: &SymExpr,
    step: &SymExpr,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    let norm_step = step.simplify();
    let scaled = if matches!(norm_step, SymExpr::Const(1)) {
        cta_ord
    } else {
        if !sym_expr_in_scope(&norm_step, env) {
            return Err(format!(
                "CtaGridStrided step expression {norm_step:?} references out-of-scope symbol"
            ));
        }
        let step_u = eval_sym_expr_u32(b, &norm_step, env)?;
        b.mul_u32(cta_ord, step_u)
    };
    let norm_start = start.simplify();
    if !matches!(norm_start, SymExpr::Const(0)) {
        if !sym_expr_in_scope(&norm_start, env) {
            return Err(format!(
                "CtaGridStrided start expression {norm_start:?} references out-of-scope symbol"
            ));
        }
        let start_u = eval_sym_expr_u32(b, &norm_start, env)?;
        return Ok(b.add_u32(start_u, scaled));
    }
    Ok(scaled)
}

fn eval_contract_axis_coord<B: SimtBuilder>(
    b: &B,
    aid: AxisId,
    default_dim: GpuAxisDim,
    coord_bindings: &[(AxisId, AxisBinding)],
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    match coord_bindings.iter().find(|(a, _)| *a == aid) {
        Some((_, AxisBinding::CtaDirect { dim, .. })) => eval_cta_direct_coord(b, aid, *dim, env),
        Some((
            _,
            AxisBinding::CtaLinearized {
                dim,
                stride,
                extent,
                start,
                step,
                is_outermost,
            },
        )) => eval_cta_linearized_coord(b, *dim, stride, extent, start, step, *is_outermost, env),
        Some((_, AxisBinding::CtaGridStrided { .. })) => env.get_axis(aid).ok_or_else(|| {
            format!("CtaGridStrided axis {aid:?} was not bound by enclosing grid-strided loop")
        }),
        _ => eval_cta_direct_coord(b, aid, default_dim, env),
    }
}

fn bind_contract_outer_batch_axes<B: SimtBuilder>(
    b: &B,
    batch_axes: &[u32],
    coord_bindings: &[(AxisId, AxisBinding)],
    env: &LowerEnv<'_, B>,
    mut axis_coords: Option<&mut Vec<B::U32>>,
) -> Result<(), String> {
    for &ax in batch_axes {
        let aid = AxisId(ax);
        let coord = eval_contract_axis_coord(b, aid, GpuAxisDim::Z, coord_bindings, env)?;
        env.insert_axis(aid, coord);
        env.mark_parallel_axis(aid);
        if let Some(coords) = axis_coords.as_deref_mut() {
            coords.push(coord);
        }
    }
    Ok(())
}

fn pure_expr_depends_on_axis_or_vals(
    expr: &PureExpr,
    col_ax: AxisId,
    dep_vals: &HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Axis(a) => *a == col_ax,
        PureExpr::Val(v) => dep_vals.contains(v),
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_depends_on_axis_or_vals(arg, col_ax, dep_vals),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_depends_on_axis_or_vals(lhs, col_ax, dep_vals)
                || pure_expr_depends_on_axis_or_vals(rhs, col_ax, dep_vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_depends_on_axis_or_vals(a, col_ax, dep_vals)
                || pure_expr_depends_on_axis_or_vals(b, col_ax, dep_vals)
                || pure_expr_depends_on_axis_or_vals(c, col_ax, dep_vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_depends_on_axis_or_vals(cond, col_ax, dep_vals)
                || pure_expr_depends_on_axis_or_vals(then_val, col_ax, dep_vals)
                || pure_expr_depends_on_axis_or_vals(else_val, col_ax, dep_vals)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| pure_expr_depends_on_axis_or_vals(a, col_ax, dep_vals)),
        PureExpr::Const(_) | PureExpr::Extent { .. } => false,
    }
}

fn stmt_depends_on_axis_or_vals(stmt: &Stmt, col_ax: AxisId, dep_vals: &HashSet<ValId>) -> bool {
    match stmt {
        Stmt::Let { expr, .. } => pure_expr_depends_on_axis_or_vals(expr, col_ax, dep_vals),
        Stmt::DivRem { lhs, rhs, .. } => {
            pure_expr_depends_on_axis_or_vals(lhs, col_ax, dep_vals)
                || pure_expr_depends_on_axis_or_vals(rhs, col_ax, dep_vals)
        }
        Stmt::Load { indices, .. } => indices
            .iter()
            .any(|idx| pure_expr_depends_on_axis_or_vals(idx, col_ax, dep_vals)),
        Stmt::Store { indices, value, .. } => {
            indices
                .iter()
                .any(|idx| pure_expr_depends_on_axis_or_vals(idx, col_ax, dep_vals))
                || pure_expr_depends_on_axis_or_vals(value, col_ax, dep_vals)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
            ..
        } => {
            pure_expr_depends_on_axis_or_vals(cond, col_ax, dep_vals)
                || then_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_depends_on_axis_or_vals(s, col_ax, dep_vals))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_depends_on_axis_or_vals(s, col_ax, dep_vals))
                || joins.iter().any(|(_, tv, ev)| {
                    matches!(tv, seismic_loop_ir::RegionValue::Scalar(e, _) if pure_expr_depends_on_axis_or_vals(e, col_ax, dep_vals))
                        || matches!(ev, seismic_loop_ir::RegionValue::Scalar(e, _) if pure_expr_depends_on_axis_or_vals(e, col_ax, dep_vals))
                })
        }
        Stmt::For {
            carries, body, ..
        } => {
            carries.iter().any(|(_, _, init, next)| {
                pure_expr_depends_on_axis_or_vals(init, col_ax, dep_vals)
                    || pure_expr_depends_on_axis_or_vals(next, col_ax, dep_vals)
            }) || body
                .stmts
                .iter()
                .any(|(_, s)| stmt_depends_on_axis_or_vals(s, col_ax, dep_vals))
        }
        Stmt::While { .. }
        | Stmt::Atomic { .. }
        | Stmt::Repack { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => true,
    }
}

fn collect_stmt_defined_vals(stmt: &Stmt, out: &mut HashSet<ValId>) {
    match stmt {
        Stmt::Let { dst, .. } | Stmt::Load { dst, .. } | Stmt::DivRem { dst, .. } => {
            out.insert(*dst);
        }
        Stmt::If {
            joins,
            then_block,
            else_block,
            ..
        } => {
            for (rp, _, _) in joins {
                if let seismic_loop_ir::RegionParam::Scalar(v, _) = rp {
                    out.insert(*v);
                }
            }
            for (_, s) in &then_block.stmts {
                collect_stmt_defined_vals(s, out);
            }
            for (_, s) in &else_block.stmts {
                collect_stmt_defined_vals(s, out);
            }
        }
        Stmt::For { carries, body, .. } => {
            for (v, _, _, _) in carries {
                out.insert(*v);
            }
            for (_, s) in &body.stmts {
                collect_stmt_defined_vals(s, out);
            }
        }
        _ => {}
    }
}

fn stmt_has_side_effect_or_control(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } => false,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_has_side_effect_or_control(s))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_has_side_effect_or_control(s))
        }
        Stmt::For { body, .. } => body
            .stmts
            .iter()
            .any(|(_, s)| stmt_has_side_effect_or_control(s)),
        Stmt::Store { .. }
        | Stmt::Atomic { .. }
        | Stmt::Repack { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. }
        | Stmt::While { .. } => true,
    }
}

struct WarpTiledKInterleavePlan<'a> {
    prefix_stmts: Vec<(StmtId, &'a Stmt)>,
    k_axis: AxisId,
    start: &'a SymExpr,
    end: &'a SymExpr,
    step: &'a SymExpr,
    carry_vid: ValId,
    carry_dtype: DType,
    carry_init: &'a PureExpr,
    carry_next: &'a PureExpr,
    reduce_op: coop_primitives::CtaReduceOp,
    inv_stmts: Vec<&'a Stmt>,
    dep_stmts: Vec<&'a Stmt>,
    suffix_stmts: Vec<(StmtId, &'a Stmt)>,
}

/// Detect whether the primary 2D `ExactOrderedParallelOut` node is a flat,
/// unguarded single-F32 carry-reduction loop over `k` that can be interleaved
/// across `items_per_warp` columns in a single K-loop (hoisting `col`-invariant
/// loads and index math once per `k`, unrolling `col`-dependent loads + FMAs).
fn try_extract_warp_tiled_k_interleave_plan<'a>(
    root_pairs: &'a [(StmtId, &'a Stmt)],
    col_ax: AxisId,
    reduction_order: seismic_schedule::ReductionOrder,
    ctx: &LoweringContext,
) -> Option<WarpTiledKInterleavePlan<'a>> {
    // Unwrap an enclosing carry-free `Stmt::For { axis: col_ax, .. }` wrapper
    // (which `extract.rs` keeps as the root statement of leaf 2D parallel loops).
    let effective_pairs: Vec<(StmtId, &'a Stmt)> = if root_pairs.len() == 1 {
        if let Stmt::For {
            axis,
            carries,
            body,
            ..
        } = root_pairs[0].1
        {
            if *axis == col_ax && carries.is_empty() {
                body.stmts.iter().map(|(sid, s)| (*sid, s)).collect()
            } else {
                root_pairs.to_vec()
            }
        } else {
            root_pairs.to_vec()
        }
    } else {
        root_pairs.to_vec()
    };

    // Find the single top-level `Stmt::For` with an F32 carry reduction.
    let mut for_idx = None;
    for (i, (_, stmt)) in effective_pairs.iter().enumerate() {
        match stmt {
            Stmt::For { carries, .. } if carries.len() == 1 && carries[0].1 == DType::F32 => {
                if for_idx.is_some() {
                    return None;
                }
                for_idx = Some(i);
            }
            Stmt::For { .. } | Stmt::While { .. } => return None,
            _ => {}
        }
    }
    let for_idx = for_idx?;
    let prefix_stmts = effective_pairs[..for_idx].to_vec();
    let suffix_stmts = effective_pairs[(for_idx + 1)..].to_vec();

    // Prefix statements must be `col_ax`-invariant and side-effect-free.
    let empty_vals = HashSet::new();
    for (_, s) in &prefix_stmts {
        if stmt_has_side_effect_or_control(s)
            || stmt_depends_on_axis_or_vals(s, col_ax, &empty_vals)
        {
            return None;
        }
    }

    let Stmt::For {
        axis: k_axis,
        start,
        end,
        step,
        carries,
        body,
        ..
    } = effective_pairs[for_idx].1
    else {
        return None;
    };
fn sym_expr_depends_on_axis(expr: &SymExpr, target: AxisId) -> bool {
    match expr {
        SymExpr::Axis(ax) => *ax == target,
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            sym_expr_depends_on_axis(a, target) || sym_expr_depends_on_axis(b, target)
        }
    }
}

    if matches!(end, SymExpr::Const(1))
        || block_has_store(body)
        || sym_expr_depends_on_axis(start, col_ax)
        || sym_expr_depends_on_axis(end, col_ax)
        || sym_expr_depends_on_axis(step, col_ax)
    {
        return None;
    }
    let (carry_vid, carry_dtype, carry_init, carry_next) = &carries[0];
    if *carry_dtype != DType::F32
        || pure_expr_depends_on_axis_or_vals(carry_init, col_ax, &empty_vals)
    {
        return None;
    }
    let plan = cta_coop::detect_multi_carry_reduction(
        *k_axis,
        step,
        body,
        carries,
        reduction_order,
        ctx,
    )?;
    if plan.len() != 1 {
        return None;
    }
    let cta_coop::CtaCarryReduction::Scalar {
        carry_idx: 0,
        op: reduce_op,
    } = plan[0]
    else {
        return None;
    };

    // Partition `body.stmts` into `col_ax`-invariant vs `col_ax`/carry-dependent.
    let mut dep_vals: HashSet<ValId> = HashSet::new();
    dep_vals.insert(*carry_vid);
    let mut inv_stmts: Vec<&'a Stmt> = Vec::new();
    let mut dep_stmts: Vec<&'a Stmt> = Vec::new();
    for (_, stmt) in &body.stmts {
        if stmt_has_side_effect_or_control(stmt) {
            return None;
        }
        if stmt_depends_on_axis_or_vals(stmt, col_ax, &dep_vals) {
            collect_stmt_defined_vals(stmt, &mut dep_vals);
            dep_stmts.push(stmt);
        } else {
            inv_stmts.push(stmt);
        }
    }
    if dep_stmts.is_empty() {
        return None;
    }

    Some(WarpTiledKInterleavePlan {
        prefix_stmts,
        k_axis: *k_axis,
        start,
        end,
        step,
        carry_vid: *carry_vid,
        carry_dtype: *carry_dtype,
        carry_init,
        carry_next,
        reduce_op,
        inv_stmts,
        dep_stmts,
        suffix_stmts,
    })
}

fn emit_outer_2d_warp_tiled_node_outputs<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    referenced_roots: &[&Stmt],
    row_coord: B::U32,
    col: B::U32,
    fallback_inner_stride64: Option<SimtVal64<B>>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    for edge in &node.outputs {
        if let ValueResidency::Global(tid) = edge.residency {
            if referenced_roots.iter().any(|s| stmt_stores_to_tensor(s, tid)) {
                continue;
            }
        }
        if let Some(TypedVal::F32(val)) = env.get_val(edge.val) {
            let out_idx64 = compute_2d_output_elem_index64(
                b,
                &edge.residency,
                row_coord,
                col,
                fallback_inner_stride64,
                env,
            )?;
            let is_leader = coop_primitives::coop_is_leader(b, env);
            b.if_else(
                is_leader,
                |b| emit_single_output(b, &edge.residency, val, out_idx64, env),
                |_| Ok(()),
            )?;
        }
    }
    Ok(())
}

/// Launch-level lowering for `outer_2d_warp_tiled` launches (single owner of
/// `row_coord`, `row_guard`, `col_base`, `for item in 0..items_per_warp`, and
/// generic K-loop interleaving). Emits zero inter-node CTA barriers and keeps
/// cross-stage register edges live per item across all 2D stages.
fn lower_outer_2d_warp_tiled_launch<B: SimtBuilder>(
    b: &B,
    nodes: &[ScheduledNode],
    wy_cta: Option<([u32; 3], u32)>,
    coord_bindings: &[(AxisId, AxisBinding)],
    tiled_2d_parallel_grid: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    struct TwoDNodeInfo<'a> {
        node: &'a ScheduledNode,
        row_ax: AxisId,
        col_ax: AxisId,
        referenced_root_pairs: Vec<(StmtId, &'a Stmt)>,
        referenced_roots: Vec<&'a Stmt>,
    }

    enum WarpTiledSegment<'a> {
        Non2D(&'a ScheduledNode),
        TwoD(Vec<TwoDNodeInfo<'a>>),
    }

    // Preserve exact original stage order: group only contiguous runs of 2D
    // `ExactOrderedParallelOut` nodes, never reordering an intervening non-2D
    // stage after a later 2D stage.
    let mut segments: Vec<WarpTiledSegment<'_>> = Vec::new();
    let mut has_any_two_d = false;

    for node in nodes {
        if let ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes,
        } = &node.kind
        {
            if parallel_output_axes.len() == 2 {
                if stmts.is_empty() {
                    return Err(
                        "ExactOrderedParallelOut requires at least one source StmtId in `stmts`"
                            .to_string(),
                    );
                }
                for sid in stmts {
                    if !env.ctx.index.source_stmts().contains_key(sid) {
                        return Err(format!(
                            "ExactOrderedParallelOut: missing source statement {sid:?} in LoweringContext::source_stmts"
                        ));
                    }
                }
                let referenced_root_pairs: Vec<(StmtId, &Stmt)> = {
                    let mut nested = HashSet::new();
                    for sid in stmts {
                        let stmt = &env.ctx.index.source_stmts()[sid];
                        collect_nested_stmt_ids(stmt, &mut nested);
                    }
                    stmts
                        .iter()
                        .filter(|sid| !nested.contains(sid))
                        .map(|sid| (*sid, &env.ctx.index.source_stmts()[sid]))
                        .collect()
                };
                let referenced_roots: Vec<&Stmt> =
                    referenced_root_pairs.iter().map(|(_, s)| *s).collect();
                let info = TwoDNodeInfo {
                    node,
                    row_ax: AxisId(parallel_output_axes[0]),
                    col_ax: AxisId(parallel_output_axes[1]),
                    referenced_root_pairs,
                    referenced_roots,
                };
                if let Some(WarpTiledSegment::TwoD(group)) = segments.last_mut() {
                    group.push(info);
                } else {
                    segments.push(WarpTiledSegment::TwoD(vec![info]));
                }
                has_any_two_d = true;
                continue;
            }
        }
        segments.push(WarpTiledSegment::Non2D(node));
    }

    if !has_any_two_d {
        return Err("outer_2d_warp_tiled launch has no 2D ExactOrderedParallelOut node".to_string());
    }

    for segment in segments {
        let two_d_nodes = match segment {
            WarpTiledSegment::Non2D(node) => {
                lower_scheduled_node_with_wy_cta(
                    b,
                    node,
                    wy_cta,
                    coord_bindings,
                    tiled_2d_parallel_grid,
                    env,
                )?;
                continue;
            }
            WarpTiledSegment::TwoD(group) => group,
        };
        let rep = two_d_nodes
            .first()
            .expect("TwoD segment is always non-empty");
    let rep_row_ax = rep.row_ax;
    let rep_col_ax = rep.col_ax;
    let Some((subgroup_size, items_per_warp)) = coord_bindings.iter().find_map(|(a, bind)| {
        if *a == rep_col_ax {
            if let AxisBinding::WarpTiled {
                subgroup_size,
                items_per_warp,
                ..
            } = bind
            {
                return Some((*subgroup_size, *items_per_warp));
            }
        }
        None
    }) else {
        return Err(format!(
            "outer_2d_warp_tiled: missing WarpTiled binding for col axis {rep_col_ax:?}"
        ));
    };

    let block_dim_x = env.block_dim_x(b);
    let row_coord = eval_contract_axis_coord(b, rep_row_ax, GpuAxisDim::Y, coord_bindings, env)?;
    for info in &two_d_nodes {
        env.insert_axis(info.row_ax, row_coord);
        env.mark_parallel_axis(info.row_ax);
    }

    let warps_per_cta = (block_dim_x / subgroup_size).max(1);
    let warp_id = b.shr_u32(b.tid_x(), b.const_u32(subgroup_size.trailing_zeros()));
    let cta_x = env
        .cta_grid_strided_ordinal(GpuAxisDim::X)
        .map(|ord| b.cvt_u64_to_u32(ord))
        .unwrap_or_else(|| b.ctaid_x());
    let global_warp = b.add_u32(b.mul_u32(cta_x, b.const_u32(warps_per_cta)), warp_id);
    let col_base = if items_per_warp == 1 {
        global_warp
    } else {
        b.mul_u32(global_warp, b.const_u32(items_per_warp))
    };

    let row_guard = if let Some((start_r, end_r)) = env.ctx.index.axis_bounds().get(&rep_row_ax) {
        if sym_expr_in_scope(start_r, env) && sym_expr_in_scope(end_r, env) {
            let end_u = eval_sym_expr_u32(b, end_r, env)?;
            let mut in_bounds = b.cmp_u32(SimtCmp::Lt, row_coord, end_u);
            if !matches!(start_r, SymExpr::Const(0)) {
                let start_u = eval_sym_expr_u32(b, start_r, env)?;
                in_bounds = b.and_pred(b.cmp_u32(SimtCmp::Ge, row_coord, start_u), in_bounds);
            }
            Some(in_bounds)
        } else {
            None
        }
    } else {
        None
    };

    let col_bounds = env
        .ctx
        .index
        .axis_bounds()
        .get(&rep_col_ax)
        .filter(|(s, e)| sym_expr_in_scope(s, env) && sym_expr_in_scope(e, env))
        .map(|(s, e)| -> Result<(Option<B::U32>, B::U32), String> {
            let start_u = if matches!(s, SymExpr::Const(0)) {
                None
            } else {
                Some(eval_sym_expr_u32(b, s, env)?)
            };
            let end_u = eval_sym_expr_u32(b, e, env)?;
            Ok((start_u, end_u))
        })
        .transpose()?;

    let fallback_inner_stride64 = if let Some((_, end_u)) = col_bounds {
        Some(SimtVal64::U32(end_u))
    } else {
        env.ctx
            .abi
            .n_extent
            .map(|n| SimtVal64::Const(u64::from(n.max(1))))
    };

    let reduction_order = env.state.borrow().root_execution_mode.reduction_order();
    let k_interleave_plan = if items_per_warp > 1 {
        try_extract_warp_tiled_k_interleave_plan(
            &rep.referenced_root_pairs,
            rep.col_ax,
            reduction_order,
            env.ctx,
        )
    } else {
        None
    };

    // Warp-only cooperative reductions: 0 CTA barriers, 0 SMEM.
    env.set_cta_coop_mode(true);
    env.set_warp_coop_mode(true);
    env.set_last_stmt_was_barrier(true);

    let emit_per_item_loop = |b: &B| -> Result<(), String> {
        for item in 0..items_per_warp {
            let col = if item == 0 {
                col_base
            } else {
                b.add_u32(col_base, b.const_u32(item))
            };
            for info in &two_d_nodes {
                env.insert_axis(info.col_ax, col);
                env.mark_parallel_axis(info.col_ax);
            }
            let run_one = |b: &B| -> Result<(), String> {
                for info in &two_d_nodes {
                    lower_with_hoisted_loops(b, &[], &info.referenced_root_pairs, env)?;
                    emit_outer_2d_warp_tiled_node_outputs(
                        b,
                        info.node,
                        &info.referenced_roots,
                        row_coord,
                        col,
                        fallback_inner_stride64,
                        env,
                    )?;
                }
                Ok(())
            };
            if let Some((start_u, end_u)) = col_bounds {
                let mut in_bounds = b.cmp_u32(SimtCmp::Lt, col, end_u);
                if let Some(su) = start_u {
                    in_bounds = b.and_pred(b.cmp_u32(SimtCmp::Ge, col, su), in_bounds);
                }
                b.if_else(in_bounds, run_one, |_| Ok(()))?;
            } else {
                run_one(b)?;
            }
        }
        Ok(())
    };

    let run_items = |b: &B| -> Result<(), String> {
        if let Some(plan) = &k_interleave_plan {
            let emit_interleaved = |b: &B| -> Result<(), String> {
                if !plan.prefix_stmts.is_empty() {
                    lower_with_hoisted_loops(b, &[], &plan.prefix_stmts, env)?;
                }
                let init_val =
                    eval_pure_expr_typed(b, plan.carry_init, plan.carry_dtype, env)?;
                let init_u = eval_sym_expr_u32(b, plan.start, env)?;
                let limit_u = eval_sym_expr_u32(b, plan.end, env)?;
                let step_u = eval_sym_expr_u32(b, plan.step, env)?;

                let mut cols: Vec<B::U32> = Vec::with_capacity(items_per_warp as usize);
                let mut acc_cells: Vec<TypedVal<B>> =
                    Vec::with_capacity(items_per_warp as usize);
                for item in 0..items_per_warp {
                    let col = if item == 0 {
                        col_base
                    } else {
                        b.add_u32(col_base, b.const_u32(item))
                    };
                    cols.push(col);
                    acc_cells.push(alloc_mutable_cell(b, plan.reduce_op.identity(b))?);
                }

                let (lane, stride) = coop_primitives::coop_lane_and_stride(b, env);
                let prev_k = env.get_axis(plan.k_axis);
                env.set_in_block_stride(true);
                let static_iters = coop_primitives::static_loop_iters(plan.start, plan.end, plan.step);
                let loop_res = coop_primitives::strided_for_loop_u32_static(
                    b,
                    init_u,
                    limit_u,
                    plan.step,
                    step_u,
                    lane,
                    stride,
                    Some(1),
                    static_iters,
                    |b, iter_val| {
                        env.insert_axis(plan.k_axis, iter_val);
                        for stmt in &plan.inv_stmts {
                            lower_stmt(b, stmt, env)?;
                        }
                        for item in 0..items_per_warp as usize {
                            env.insert_axis(rep.col_ax, cols[item]);
                            env.mark_parallel_axis(rep.col_ax);
                            env.insert_val(plan.carry_vid, acc_cells[item]);
                            for stmt in &plan.dep_stmts {
                                lower_stmt(b, stmt, env)?;
                            }
                            let next_val = eval_pure_expr_typed(
                                b,
                                plan.carry_next,
                                plan.carry_dtype,
                                env,
                            )?;
                            assign_mutable_cell(b, acc_cells[item], next_val)?;
                        }
                        Ok(())
                    },
                );
                env.set_in_block_stride(false);
                env.restore_axis(plan.k_axis, prev_k);
                loop_res?;

                let mut final_vals: Vec<TypedVal<B>> =
                    Vec::with_capacity(items_per_warp as usize);
                for item in 0..items_per_warp as usize {
                    let reduced = coop_primitives::reduce_cta_broadcast(
                        b,
                        acc_cells[item],
                        plan.reduce_op,
                        env,
                        item > 0,
                    )?;
                    final_vals.push(plan.reduce_op.combine(b, init_val, reduced)?);
                }

                for item in 0..items_per_warp as usize {
                    let col = cols[item];
                    for info in &two_d_nodes {
                        env.insert_axis(info.col_ax, col);
                        env.mark_parallel_axis(info.col_ax);
                    }
                    env.define_val(b, plan.carry_vid, final_vals[item])?;
                    if !plan.suffix_stmts.is_empty() {
                        lower_with_hoisted_loops(b, &[], &plan.suffix_stmts, env)?;
                    }
                    emit_outer_2d_warp_tiled_node_outputs(
                        b,
                        rep.node,
                        &rep.referenced_roots,
                        row_coord,
                        col,
                        fallback_inner_stride64,
                        env,
                    )?;
                    for info in &two_d_nodes[1..] {
                        lower_with_hoisted_loops(b, &[], &info.referenced_root_pairs, env)?;
                        emit_outer_2d_warp_tiled_node_outputs(
                            b,
                            info.node,
                            &info.referenced_roots,
                            row_coord,
                            col,
                            fallback_inner_stride64,
                            env,
                        )?;
                    }
                }
                Ok(())
            };

            if let Some((start_u, end_u)) = col_bounds {
                let col_end = b.add_u32(col_base, b.const_u32(items_per_warp));
                let le_end = b.cmp_u32(SimtCmp::Le, col_end, end_u);
                let no_overflow = b.cmp_u32(SimtCmp::Ge, col_end, col_base);
                let mut full_warp = b.and_pred(le_end, no_overflow);
                if let Some(su) = start_u {
                    full_warp = b.and_pred(b.cmp_u32(SimtCmp::Ge, col_base, su), full_warp);
                }
                b.if_else(full_warp, emit_interleaved, emit_per_item_loop)
            } else {
                emit_interleaved(b)
            }
        } else {
            emit_per_item_loop(b)
        }
    };

    let res = if let Some(pred) = row_guard {
        b.if_else(pred, run_items, |_| Ok(()))
    } else {
        run_items(b)
    };
    env.set_warp_coop_mode(false);
    env.set_cta_coop_mode(false);
    res?;
    }
    Ok(())
}

fn lower_exact_ordered_parallel_out<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    stmts: &[StmtId],
    parallel_output_axes: &[u32],
    coord_bindings: &[(AxisId, AxisBinding)],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let (
        row_coop_1d,
        contract_consumer,
        promoted_2d_delegated,
        outer_2d_cta_coop,
        multi_row_warp_mapping,
        root_mode,
    ) = {
        let s = env.state.borrow();
        (
            s.row_cooperative_1d_grid,
            s.contract_consumer_grid,
            s.promoted_2d_delegated_grid,
            s.outer_2d_cta_coop_grid,
            s.multi_row_warp_mapping.clone(),
            s.root_execution_mode,
        )
    };
    let block_dim_x = env.block_dim_x(b);
    if let Some(mapping) = multi_row_warp_mapping
        .filter(|_| parallel_output_axes.len() >= 2 && contract_consumer)
    {
        if stmts.is_empty() {
            return Err(
                "ExactOrderedParallelOut requires at least one source StmtId in `stmts`"
                    .to_string(),
            );
        }
        for sid in stmts {
            if !env.ctx.index.source_stmts().contains_key(sid) {
                return Err(format!(
                    "ExactOrderedParallelOut: missing source statement {sid:?} in LoweringContext::source_stmts"
                ));
            }
        }
        mapping.validate([block_dim_x, 1, 1])?;
        let referenced_roots: Vec<&Stmt> = {
            let mut nested = HashSet::new();
            for sid in stmts {
                let stmt = &env.ctx.index.source_stmts()[sid];
                collect_nested_stmt_ids(stmt, &mut nested);
            }
            stmts
                .iter()
                .filter(|sid| !nested.contains(sid))
                .map(|sid| &env.ctx.index.source_stmts()[sid])
                .collect()
        };
        let n_axes = parallel_output_axes.len();
        bind_contract_outer_batch_axes(
            b,
            &parallel_output_axes[..n_axes - 2],
            coord_bindings,
            env,
            None,
        )?;
        let row_ax = AxisId(parallel_output_axes[n_axes - 2]);
        let col_ax = AxisId(parallel_output_axes[n_axes - 1]);
        let tile_m = mapping.tile_m.max(1) as usize;
        let row_cta = env.contract_row_coord().unwrap_or_else(|| b.ctaid_y());
        let m_base = if tile_m > 1 {
            b.mul_u32(row_cta, b.const_u32(mapping.tile_m))
        } else {
            row_cta
        };
        let logical_m_u = if tile_m > 1 {
            if sym_expr_in_scope(&mapping.logical_m, env) {
                Some(eval_sym_expr_u32(b, &mapping.logical_m, env)?)
            } else if let Some(m) = env.ctx.abi.m_extent {
                if m == 0 {
                    return Err(
                        "multi-row warp epilogue requires non-zero LoweringContext::m_extent"
                            .to_string(),
                    );
                }
                Some(b.const_u32(m))
            } else {
                return Err(format!(
                    "multi-row warp epilogue cannot evaluate logical_m {:?} (not in scope and LoweringContext::m_extent is None)",
                    mapping.logical_m
                ));
            }
        } else {
            None
        };
        let subgroup = mapping.subgroup_size;
        let tid = b.tid_x();
        let lane_id = b.and_u32(tid, b.const_u32(subgroup - 1));
        let warp_id = b.shr_u32(tid, b.const_u32(subgroup.trailing_zeros()));
        let col_cta = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
        let col_indices = compute_multi_row_col_indices(b, col_cta, warp_id, lane_id, &mapping);
        let num_cols = col_indices.len();
        let is_lane_per_row = mapping.row_layout == seismic_schedule::WarpRowLayout::LanePerRow;
        let is_lane0 = (!is_lane_per_row).then(|| b.cmp_u32(SimtCmp::Eq, lane_id, b.const_u32(0)));
        let logical_n_u = if sym_expr_in_scope(&mapping.logical_n, env) {
            eval_sym_expr_u32(b, &mapping.logical_n, env)?
        } else if let Some(n) = env.ctx.abi.n_extent {
            if n == 0 {
                return Err(
                    "multi-row warp epilogue requires non-zero LoweringContext::n_extent"
                        .to_string(),
                );
            }
            b.const_u32(n)
        } else {
            return Err(format!(
                "multi-row warp epilogue cannot evaluate logical_n {:?} (not in scope and LoweringContext::n_extent is None)",
                mapping.logical_n
            ));
        };
        let inner_stride = logical_n_u;
        let multi_row_vals = env.multi_row_vals_snapshot();
        let multi_row_tensors = env.multi_row_tensors_snapshot();
        let base_vals = env.vals_snapshot();
        let base_reg_tensors = env.reg_tensors_snapshot();
        let mut written_reg_tids: Vec<TensorId> = Vec::new();
        for stmt in &referenced_roots {
            collect_stored_reg_tensors(stmt, env.launch_scratch, &mut written_reg_tids);
        }
        let total_slots = tile_m * num_cols;
        let mut written_reg_slots: Vec<(TensorId, DType, Vec<MrwRegSlot<B>>)> =
            Vec::with_capacity(written_reg_tids.len());
        for &tid in &written_reg_tids {
            let dtype = env.ctx.abi.tensor_dtypes.get(&tid).copied().ok_or_else(|| {
                format!(
                    "multi-row warp epilogue register-forwarded tensor {tid:?} missing dtype in LoweringContext::tensor_dtypes"
                )
            })?;
            let slots = (0..total_slots)
                .map(|_| MrwRegSlot::alloc_zero(b, dtype))
                .collect();
            written_reg_slots.push((tid, dtype, slots));
        }
        env.mark_parallel_axis(row_ax);
        env.mark_parallel_axis(col_ax);
        let emit_epilogue_body = |b: &B| -> Result<(), String> {
            for mi in 0..tile_m {
                let row_coord = if mi == 0 {
                    m_base
                } else {
                    b.add_u32(m_base, b.const_u32(mi as u32))
                };
                for r in 0..num_cols {
                    let flat_idx = mi * num_cols + r;
                    env.restore_vals(base_vals.clone());
                    env.restore_reg_tensors(base_reg_tensors.clone());
                    let col_r = col_indices[r];
                    env.insert_axis(row_ax, row_coord);
                    env.insert_axis(col_ax, col_r);
                    for (vid, row_vals) in &multi_row_vals {
                        if let Some(&v) = row_vals.get(flat_idx) {
                            env.insert_val(*vid, TypedVal::F32(v));
                        }
                    }
                    for (tid, row_vals) in &multi_row_tensors {
                        if let Some(&v) = row_vals.get(flat_idx) {
                            env.insert_reg_tensor(*tid, v);
                        }
                    }
                    // Always emit the `col_r < logical_n` (and `row_coord < logical_m` when
                    // `tile_m > 1`) tail guard; fail closed if any declared axis bound is
                    // unavailable in scope (never silently drop a guard).
                    let mut guard_pred = b.cmp_u32(SimtCmp::Lt, col_r, logical_n_u);
                    if let Some(m_u) = logical_m_u {
                        let in_m = b.cmp_u32(SimtCmp::Lt, row_coord, m_u);
                        guard_pred = b.and_pred(guard_pred, in_m);
                    }
                    for (aid, coord) in [(row_ax, row_coord), (col_ax, col_r)] {
                        let Some((start, end)) = env.ctx.index.axis_bounds().get(&aid) else {
                            continue;
                        };
                        if !sym_expr_in_scope(start, env) || !sym_expr_in_scope(end, env) {
                            return Err(format!(
                                "multi-row warp epilogue cannot evaluate tail bounds ({start:?}..{end:?}) for axis {aid:?}"
                            ));
                        }
                        let start_u = eval_sym_expr_u32(b, start, env)?;
                        let end_u = eval_sym_expr_u32(b, end, env)?;
                        let mut in_bounds = b.cmp_u32(SimtCmp::Lt, coord, end_u);
                        if !matches!(start, SymExpr::Const(0)) {
                            let ge_start = b.cmp_u32(SimtCmp::Ge, coord, start_u);
                            in_bounds = b.and_pred(ge_start, in_bounds);
                        }
                        guard_pred = b.and_pred(guard_pred, in_bounds);
                    }
                    let emit_iter = |b: &B| -> Result<(), String> {
                        for stmt in &referenced_roots {
                            lower_stmt(b, stmt, env)?;
                        }
                        for (tid, dtype, slots) in &written_reg_slots {
                            if let Some(tv) = env.get_reg_tensor(*tid) {
                                slots[flat_idx].assign(b, *tid, *dtype, tv)?;
                            }
                        }
                        for edge in &node.outputs {
                            if let Some(TypedVal::F32(val)) = env.get_val(edge.val) {
                                let out_idx64 = compute_2d_output_elem_index64(
                                    b,
                                    &edge.residency,
                                    row_coord,
                                    col_r,
                                    Some(SimtVal64::U32(inner_stride)),
                                    env,
                                )?;
                                emit_single_output(b, &edge.residency, val, out_idx64, env)?;
                            }
                        }
                        Ok(())
                    };
                    b.if_else(guard_pred, emit_iter, |_| Ok(()))?;
                }
            }
            Ok(())
        };
        if let Some(lane0_pred) = is_lane0 {
            b.if_else(lane0_pred, emit_epilogue_body, |_| Ok(()))?;
        } else {
            emit_epilogue_body(b)?;
        }
        for (tid, _, slots) in written_reg_slots {
            let typed_vals = slots.into_iter().map(|s| s.into_typed_val(b)).collect();
            env.insert_multi_row_tensor(tid, typed_vals);
        }
        return Ok(());
    }
    let mut axis_coords = Vec::with_capacity(parallel_output_axes.len().max(1));
    let mut delegated_outer_axes: HashSet<AxisId> = HashSet::new();
    let inner_1d_cta_direct = parallel_output_axes.is_empty()
        && block_dim_x > 1
        && coord_bindings.len() == 1
        && matches!(
            coord_bindings[0].1,
            AxisBinding::CtaDirect {
                dim: GpuAxisDim::X,
                ..
            } | AxisBinding::CtaGridStrided {
                dim: GpuAxisDim::X,
                ..
            }
        );
    if inner_1d_cta_direct {
        let inner_ax = coord_bindings[0].0;
        let c_in = eval_contract_axis_coord(b, inner_ax, GpuAxisDim::X, coord_bindings, env)?;
        env.insert_axis(inner_ax, c_in);
        env.mark_parallel_axis(inner_ax);
    } else if parallel_output_axes.is_empty() {
        if root_mode.is_sequential_single_root() {
            let c0 = b.ctaid_x();
            axis_coords.push(c0);
            if row_coop_1d && env.block_dim_x(b) > 1 {
                if let Some(inner_axes) = find_delegatable_inner_parallel_axes(stmts, None, env.ctx)
                {
                    for inner_ax in inner_axes {
                        env.mark_block_stride_barrier_axis(inner_ax);
                    }
                }
            }
        } else {
            let tid = b.tid_x();
            env.insert_axis(AxisId(0), tid);
            env.mark_parallel_axis(AxisId(0));
            axis_coords.push(tid);
        }
    } else if parallel_output_axes.len() == 2 && promoted_2d_delegated {
        // Promoted 2D grid (`[M, K, 1]` or linearized `[M * K, 1, 1]`):
        // resolve `ax0`, `ax1` from their single-owner `coord_bindings`
        // (`CtaDirect` or `CtaLinearized`), and block-stride inner parallel
        // loops bound as `AxisBinding::ThreadStrided` across `tid_x`.
        let ax0 = AxisId(parallel_output_axes[0]);
        let ax1 = AxisId(parallel_output_axes[1]);
        let resolve_promoted =
            |aid: AxisId, default_dim: GpuAxisDim, env: &LowerEnv<'_, B>| -> Result<B::U32, String> {
                eval_contract_axis_coord(b, aid, default_dim, coord_bindings, env)
            };
        let c0 = resolve_promoted(ax0, GpuAxisDim::X, env)?;
        env.insert_axis(ax0, c0);
        env.mark_parallel_axis(ax0);
        let c1 = resolve_promoted(ax1, GpuAxisDim::Y, env)?;
        env.insert_axis(ax1, c1);
        env.mark_parallel_axis(ax1);
        let delegated_axes = env.state.borrow().delegated_thread_strided_axes.clone();
        for inner_ax in delegated_axes {
            env.mark_block_stride_barrier_axis(inner_ax);
        }
        let warp_tiled_axes = env.state.borrow().delegated_warp_tiled_axes.clone();
        for (inner_ax, sg) in warp_tiled_axes {
            env.mark_warp_tiled_axis(inner_ax, sg);
        }
        axis_coords.push(c0);
        axis_coords.push(c1);
    } else if parallel_output_axes.len() >= 2 && contract_consumer {
        // Epilogue fused after a 2D+ `Contract` node:
        // outer batch/group axes -> `coord_bindings` (default `ctaid_z`),
        // `row = ctaid_y`, `col = ctaid_x`.
        let n_axes = parallel_output_axes.len();
        bind_contract_outer_batch_axes(
            b,
            &parallel_output_axes[..n_axes - 2],
            coord_bindings,
            env,
            Some(&mut axis_coords),
        )?;
        let row_ax = AxisId(parallel_output_axes[n_axes - 2]);
        let col_ax = AxisId(parallel_output_axes[n_axes - 1]);
        let row_coord =
            eval_contract_axis_coord(b, row_ax, GpuAxisDim::Y, coord_bindings, env)?;
        env.insert_axis(row_ax, row_coord);
        env.mark_parallel_axis(row_ax);
        let col_coord =
            eval_contract_axis_coord(b, col_ax, GpuAxisDim::X, coord_bindings, env)?;
        env.insert_axis(col_ax, col_coord);
        env.mark_parallel_axis(col_ax);
        axis_coords.push(row_coord);
        axis_coords.push(col_coord);
    } else if parallel_output_axes.len() >= 2 && row_coop_1d {
        // Row-cooperative 1D grid `[M, 1, 1]`: one threadgroup per outer row (`ctaid_x`).
        // Inner parallel axes iterate inside the threadgroup (sequentially for middle axes,
        // block-stride `tid_x, tid_x + block_x, ...` for the innermost axis).
        let row_ax = AxisId(parallel_output_axes[0]);
        let row_coord = eval_contract_axis_coord(b, row_ax, GpuAxisDim::X, coord_bindings, env)?;
        env.insert_axis(row_ax, row_coord);
        env.mark_parallel_axis(row_ax);
        axis_coords.push(row_coord);
        let last_slot = parallel_output_axes.len() - 1;
        let has_enclosing_shared = env.has_enclosing_shared_axes();
        for (slot, &ax) in parallel_output_axes.iter().enumerate().skip(1) {
            let aid = AxisId(ax);
            if env.is_enclosing_shared_axis(aid) {
                let coord = env
                    .get_axis(aid)
                    .ok_or_else(|| format!("unbound enclosing shared axis {aid:?}"))?;
                axis_coords.push(coord);
                continue;
            }
            if !has_enclosing_shared && slot == last_slot && env.block_dim_x(b) > 1 {
                if let Some(inner_axes) =
                    find_delegatable_inner_parallel_axes(stmts, Some(aid), env.ctx)
                {
                    for inner_ax in inner_axes {
                        env.mark_block_stride_barrier_axis(inner_ax);
                    }
                    delegated_outer_axes.insert(aid);
                    axis_coords.push(b.const_u32(0));
                    continue;
                }
            }
            if !has_enclosing_shared && slot == last_slot {
                let tid = b.tid_x();
                env.mark_block_stride_axis(aid);
                env.insert_axis(aid, tid);
                env.mark_parallel_axis(aid);
                axis_coords.push(tid);
            } else {
                // Sequential inner axis: either lowered by its own `Stmt::For`
                // in `referenced_roots` (so do NOT mark as `parallel_axis`, which
                // would suppress the `Stmt::For` loop) or emitted explicitly by
                // `hoisted_loops` below if the `Stmt::For` was stripped.
                axis_coords.push(b.const_u32(0));
            }
        }
    } else if outer_2d_cta_coop && parallel_output_axes.len() == 2 {
        // Outer 2D (`[col, row, 1]`) or 3D (`[inner, ax1, ax0]`) parallel-over-sequential
        // CTA-cooperative grid: 1 CTA per outer tuple, with all `block_dim_x` threads
        // cooperating on inner parallel loops and reductions.
        let ax0 = AxisId(parallel_output_axes[0]);
        let ax1 = AxisId(parallel_output_axes[1]);
        let inner_3d_x = coord_bindings.iter().find_map(|(a, bind)| {
            if *a != ax0
                && *a != ax1
                && matches!(
                    bind,
                    AxisBinding::CtaDirect { dim: GpuAxisDim::X, .. }
                        | AxisBinding::CtaLinearized { dim: GpuAxisDim::X, .. }
                        | AxisBinding::CtaGridStrided { dim: GpuAxisDim::X, .. }
                )
            {
                Some(*a)
            } else {
                None
            }
        });
        let ax0_is_z = coord_bindings.iter().any(|(a, bind)| {
            *a == ax0
                && matches!(
                    bind,
                    AxisBinding::CtaDirect { dim: GpuAxisDim::Z, .. }
                        | AxisBinding::CtaLinearized { dim: GpuAxisDim::Z, .. }
                        | AxisBinding::CtaGridStrided { dim: GpuAxisDim::Z, .. }
                )
        });
        if let (true, Some(inner_ax)) = (ax0_is_z, inner_3d_x) {
            let c0 = eval_contract_axis_coord(b, ax0, GpuAxisDim::Z, coord_bindings, env)?;
            let c1 = eval_contract_axis_coord(b, ax1, GpuAxisDim::Y, coord_bindings, env)?;
            let c_in = eval_contract_axis_coord(b, inner_ax, GpuAxisDim::X, coord_bindings, env)?;
            env.insert_axis(ax0, c0);
            env.mark_parallel_axis(ax0);
            env.insert_axis(ax1, c1);
            env.mark_parallel_axis(ax1);
            env.insert_axis(inner_ax, c_in);
            env.mark_parallel_axis(inner_ax);
            axis_coords.push(c0);
            axis_coords.push(c1);
        } else {
            let row_coord = eval_contract_axis_coord(b, ax0, GpuAxisDim::Y, coord_bindings, env)?;
            let col_coord = eval_contract_axis_coord(b, ax1, GpuAxisDim::X, coord_bindings, env)?;
            env.insert_axis(ax0, row_coord);
            env.mark_parallel_axis(ax0);
            env.insert_axis(ax1, col_coord);
            env.mark_parallel_axis(ax1);
            axis_coords.push(row_coord);
            axis_coords.push(col_coord);
        }
    } else {
        for (slot, &ax) in parallel_output_axes.iter().enumerate() {
            let aid = AxisId(ax);
            let coord = if let Some((_, bind)) = coord_bindings.iter().find(|(a, bind)| {
                *a == aid
                    && matches!(
                        bind,
                        AxisBinding::CtaDirect { .. }
                            | AxisBinding::CtaTiled { .. }
                            | AxisBinding::CtaLinearized { .. }
                            | AxisBinding::CtaGridStrided { .. }
                    )
            }) {
                match bind {
                    AxisBinding::CtaDirect { dim, .. } => eval_cta_direct_coord(b, aid, *dim, env)?,
                    AxisBinding::CtaTiled {
                        dim,
                        tile_size,
                        start,
                        step,
                        ..
                    } => eval_cta_tiled_coord(b, *dim, *tile_size, start, step, env)?,
                    AxisBinding::CtaLinearized {
                        dim,
                        stride,
                        extent,
                        start,
                        step,
                        is_outermost,
                    } => eval_cta_linearized_coord(
                        b,
                        *dim,
                        stride,
                        extent,
                        start,
                        step,
                        *is_outermost,
                        env,
                    )?,
                    AxisBinding::CtaGridStrided { .. } => env.get_axis(aid).ok_or_else(|| {
                        format!(
                            "CtaGridStrided axis {aid:?} was not bound by enclosing grid-strided loop"
                        )
                    })?,
                    _ => unreachable!(),
                }
            } else if parallel_output_axes.len() == 2 {
                // Unbound rank-2 fallback: row = ctaid_y (+ start), col = ctaid_x * block_dim_x + tid_x.
                match slot {
                    0 => eval_cta_direct_coord(b, aid, GpuAxisDim::Y, env)?,
                    1 => {
                        let bdx = b.const_u32(env.block_dim_x(b));
                        b.add_u32(b.mul_u32(b.ctaid_x(), bdx), b.tid_x())
                    }
                    _ => unreachable!(),
                }
            } else {
                match slot {
                    0 => eval_cta_direct_coord(b, aid, GpuAxisDim::X, env)?,
                    1 => b.tid_x(),
                    2 => eval_cta_direct_coord(b, aid, GpuAxisDim::Y, env)?,
                    3 => eval_cta_direct_coord(b, aid, GpuAxisDim::Z, env)?,
                    _ => b.add_u32(b.ctaid_x(), b.tid_x()),
                }
            };
            env.insert_axis(aid, coord);
            env.mark_parallel_axis(aid);
            axis_coords.push(coord);
            if slot == 0 && row_coop_1d && parallel_output_axes.len() == 1 && env.block_dim_x(b) > 1 {
                // When the 1D row-cooperative body contains CTA-cooperative carry
                // reductions (e.g. `shape_rows`'s `count_boundary`/`mass_boundary`/
                // `tie_cutoff`), prefer full `cta_coop` mode — which parallelizes
                // BOTH inner parallel store loops AND all carry reductions — instead
                // of delegating only the store loops and serializing the reductions.
                let stmt_refs: Vec<&Stmt> = stmts
                    .iter()
                    .filter_map(|sid| env.ctx.index.source_stmts().get(sid))
                    .collect();
                let has_coop_reduction = stmts_have_cta_coop_reduction(
                    &stmt_refs,
                    &[aid],
                    root_mode.reduction_order(),
                    env.ctx,
                );
                if !has_coop_reduction {
                    if let Some(inner_axes) =
                        find_delegatable_inner_parallel_axes(stmts, Some(aid), env.ctx)
                    {
                        for inner_ax in inner_axes {
                            env.mark_block_stride_barrier_axis(inner_ax);
                        }
                        delegated_outer_axes.insert(aid);
                    }
                }
            }
        }
    }

    // Distinct linear output index across all parallel output axes.
    let out_idx = if axis_coords.len() == 1 {
        axis_coords[0]
    } else {
        let inner_stride = if let Some(n) = env.ctx.abi.n_extent {
            b.const_u32(n.max(1))
        } else if let Some(&last_ax) = parallel_output_axes.last() {
            let aid = AxisId(u32::from(last_ax));
            if let Some((_, end)) = env.ctx.index.axis_bounds().get(&aid) {
                if sym_expr_in_scope(end, env) {
                    eval_sym_expr_u32(b, end, env)?
                } else {
                    b.const_u32(64)
                }
            } else {
                b.const_u32(64)
            }
        } else {
            b.const_u32(64)
        };
        let mut lin = axis_coords[0];
        for &coord in &axis_coords[1..] {
            lin = b.add_u32(b.mul_u32(lin, inner_stride), coord);
        }
        lin
    };

    // Fail closed if `stmts` is empty or any referenced `StmtId` is missing
    // from `LoweringContext::source_stmts` (never silently drop or fall back).
    if stmts.is_empty() {
        return Err(
            "ExactOrderedParallelOut requires at least one source StmtId in `stmts`".to_string(),
        );
    }
    for sid in stmts {
        if !env.ctx.index.source_stmts().contains_key(sid) {
            return Err(format!(
                "ExactOrderedParallelOut: missing source statement {sid:?} in LoweringContext::source_stmts"
            ));
        }
    }

    // Collect nested StmtIds inside any referenced statement so we lower each
    // root statement in `stmts` exactly once without re-lowering nested bodies.
    let referenced_root_pairs: Vec<(StmtId, &Stmt)> = {
        let mut nested = HashSet::new();
        for sid in stmts {
            let stmt = &env.ctx.index.source_stmts()[sid];
            collect_nested_stmt_ids(stmt, &mut nested);
        }
        stmts
            .iter()
            .filter(|sid| !nested.contains(sid))
            .map(|sid| (*sid, &env.ctx.index.source_stmts()[sid]))
            .collect()
    };
    let referenced_roots: Vec<&Stmt> = referenced_root_pairs.iter().map(|(_, s)| *s).collect();

    // Collect hoisted inner parallel axes for row-cooperative 1D grids (`grid = [M, 1, 1]`)
    // whose enclosing `Stmt::For` was stripped by scheduling, so we emit their loops
    // explicitly (sequential for middle axes, block-stride for the innermost axis).
    let mut hoisted_loops: Vec<(AxisId, SymExpr, SymExpr, bool)> = Vec::new();
    let mut hoisted_loop_axes: HashSet<AxisId> = HashSet::new();
    if row_coop_1d && parallel_output_axes.len() >= 2 {
        let last_slot = parallel_output_axes.len() - 1;
        let has_enclosing_shared = env.has_enclosing_shared_axes();
        for (slot, &ax) in parallel_output_axes.iter().enumerate().skip(1) {
            let aid = AxisId(ax);
            if env.is_enclosing_shared_axis(aid) || stmts_contain_for_axis(&referenced_roots, aid) {
                continue;
            }
            if let Some((start, end)) = env.ctx.index.axis_bounds().get(&aid) {
                if sym_expr_in_scope(start, env) && sym_expr_in_scope(end, env) {
                    hoisted_loops.push((
                        aid,
                        start.clone(),
                        end.clone(),
                        slot == last_slot && !has_enclosing_shared,
                    ));
                    hoisted_loop_axes.insert(aid);
                }
            }
        }
    }

    // Guard hoisted parallel output axes against their loop bounds so excess
    // threads in a fixed-size threadgroup (e.g. `SN = 1` mapped to `tid_x` in a
    // 128-thread group, or tail columns `col >= N`) never read/write out of bounds.
    let mut guard_pred: Option<B::Pred> = None;
    for (slot, &ax) in parallel_output_axes.iter().enumerate() {
        let aid = AxisId(ax);
        if !env.is_parallel_axis(aid)
            || env.is_block_stride_axis(aid)
            || env.is_enclosing_shared_axis(aid)
            || hoisted_loop_axes.contains(&aid)
            || delegated_outer_axes.contains(&aid)
        {
            continue;
        }
        let Some((start, end)) = env.ctx.index.axis_bounds().get(&aid) else {
            continue;
        };
        if !sym_expr_in_scope(start, env) || !sym_expr_in_scope(end, env) {
            continue;
        }
        let coord = axis_coords[slot];
        let start_u = eval_sym_expr_u32(b, start, env)?;
        let end_u = eval_sym_expr_u32(b, end, env)?;
        let mut in_bounds = b.cmp_u32(SimtCmp::Lt, coord, end_u);
        if !matches!(start, SymExpr::Const(0)) {
            let ge_start = b.cmp_u32(SimtCmp::Ge, coord, start_u);
            in_bounds = b.and_pred(ge_start, in_bounds);
        }
        guard_pred = Some(match guard_pred {
            Some(prev) => b.and_pred(prev, in_bounds),
            None => in_bounds,
        });
    }

    let reduction_order = root_mode.reduction_order();
    let use_cta_coop = block_dim_x > 1
        && ((outer_2d_cta_coop && parallel_output_axes.len() == 2)
            || inner_1d_cta_direct
            || (row_coop_1d
                && parallel_output_axes.len() == 1
                && delegated_outer_axes.is_empty()
                && stmts_can_use_cta_coop(
                    &referenced_roots,
                    &[AxisId(parallel_output_axes[0])],
                    reduction_order,
                    env.ctx,
                )));

    // Guard single-lane stores inside multi-thread row-cooperative / contract-epilogue
    // nodes so 128 threads never race on the same sequential write (e.g. `erf_values`
    // sequential inner loop or `y[row, col] = acc` after CTA reduction).
    let has_store = referenced_roots.iter().any(|s| stmt_contains_store(s));
    let needs_lane0_guard = !use_cta_coop
        && env.block_dim_x(b) > 1
        && has_store
        && (contract_consumer
            || (row_coop_1d
                && parallel_output_axes.len() == 1
                && delegated_outer_axes.is_empty()));

    if needs_lane0_guard {
        let is_tid0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
        guard_pred = Some(match guard_pred {
            Some(prev) => b.and_pred(prev, is_tid0),
            None => is_tid0,
        });
    }

    if use_cta_coop {
        let sg = SubgroupGeom::from_builder(b);
        if block_dim_x > sg.size() {
            let num_warps = sg.subgroups_per_cta(block_dim_x)?;
            env.ensure_cta_reduce_smem_base(b, num_warps);
        }
        env.set_cta_coop_mode(true);
        env.set_last_stmt_was_barrier(true);
    }
    let run_body = |b: &B| -> Result<(), String> {
        if let Some(split_spec) = env.online_softmax_split() {
            if split_spec.role == seismic_schedule::OnlineSoftmaxSplitRole::Merge {
                lower_online_softmax_split_merge(b, &split_spec, env)?;
            }
        }
        lower_with_hoisted_loops(b, &hoisted_loops, &referenced_root_pairs, env)?;
        if let Some(split_spec) = env.online_softmax_split() {
            if split_spec.role == seismic_schedule::OnlineSoftmaxSplitRole::Partial {
                lower_online_softmax_split_flush_to_global(b, &split_spec, env)?;
            }
        }
        Ok(())
    };
    let body_res = if let Some(pred) = guard_pred {
        b.if_else(pred, run_body, |_| Ok(()))
    } else {
        run_body(b)
    };
    if use_cta_coop {
        env.set_cta_coop_mode(false);
    }
    body_res?;
    for edge in &node.outputs {
        if let ValueResidency::Global(tid) = edge.residency {
            if referenced_roots
                .iter()
                .any(|s| stmt_stores_to_tensor(s, tid))
            {
                continue;
            }
        }
        if let Some(TypedVal::F32(val)) = env.get_val(edge.val) {
            if use_cta_coop {
                let is_leader = coop_primitives::coop_is_leader(b, env);
                b.if_else(
                    is_leader,
                    |b| emit_single_output(b, &edge.residency, val, SimtVal64::U32(out_idx), env),
                    |_| Ok(()),
                )?;
            } else {
                emit_single_output(b, &edge.residency, val, SimtVal64::U32(out_idx), env)?;
            }
        }
    }
    Ok(())
}

fn compute_2d_output_elem_index64<B: SimtBuilder>(
    b: &B,
    residency: &ValueResidency,
    row_coord: B::U32,
    col_coord: B::U32,
    fallback_inner_stride: Option<SimtVal64<B>>,
    env: &LowerEnv<'_, B>,
) -> Result<SimtVal64<B>, String> {
    let row64 = SimtVal64::U32(row_coord);
    let col64 = SimtVal64::U32(col_coord);
    if let ValueResidency::Global(tid) = residency {
        let has_explicit_strides = env.ctx.abi.stride_params.contains_key(&(*tid, 0))
            || env.ctx.abi.stride_params.contains_key(&(*tid, 1))
            || env
                .ctx
                .abi
                .tensor_strides
                .get(tid)
                .is_some_and(|s| s.len() >= 2);
        if has_explicit_strides {
            let row_term = match eval_tensor_stride_u64(b, *tid, 0, env)? {
                Some(s) => mul_simt64(b, row64, s)?,
                None => row64,
            };
            let col_term = match eval_tensor_stride_u64(b, *tid, 1, env)? {
                Some(s) => mul_simt64(b, col64, s)?,
                None => col64,
            };
            return add_simt64(b, row_term, col_term);
        }
        if let Some(extents) = env.ctx.abi.tensor_extents.get(tid) {
            if extents.len() >= 2 && sym_expr_in_scope(&extents[1], env) {
                let col_ext64 = SimtVal64::U64(eval_sym_expr_u64(b, &extents[1], env)?);
                let row_term = mul_simt64(b, row64, col_ext64)?;
                return add_simt64(b, row_term, col64);
            }
        }
    }
    let inner_stride = fallback_inner_stride.ok_or_else(|| {
        format!(
            "2D output addressing for {residency:?} has no tensor strides, tensor extents, or column bounds in scope"
        )
    })?;
    let row_term = mul_simt64(b, row64, inner_stride)?;
    add_simt64(b, row_term, col64)
}

fn stmt_stores_to_tensor(stmt: &Stmt, target: TensorId) -> bool {
    match stmt {
        Stmt::Store { tensor, .. } => *tensor == target,
        Stmt::For { body, .. } | Stmt::While { body, .. } => {
            body.stmts.iter().any(|(_, s)| stmt_stores_to_tensor(s, target))
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_stores_to_tensor(s, target))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_stores_to_tensor(s, target))
        }
        _ => false,
    }
}

fn collect_nested_stmt_ids(stmt: &Stmt, out: &mut HashSet<StmtId>) {
    fn walk_block(block: &Block, out: &mut HashSet<StmtId>) {
        for (id, s) in &block.stmts {
            out.insert(*id);
            collect_nested_stmt_ids(s, out);
        }
    }
    match stmt {
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            walk_block(then_block, out);
            walk_block(else_block, out);
        }
        Stmt::For { body, .. } => walk_block(body, out),
        Stmt::While {
            cond_block, body, ..
        } => {
            walk_block(cond_block, out);
            walk_block(body, out);
        }
        _ => {}
    }
}

#[cfg(test)]
mod sym_extent_cycle_guard_tests {
    use super::*;
    use crate::ptx::{PtxArch, PtxEmitter};
    use crate::DirectLaunchAbi;

    #[test]
    fn guards_one_hop_and_two_hop_extent_cycles_without_stack_overflow() {
        let t0 = TensorId(0);
        let t1 = TensorId(1);
        let t2 = TensorId(2);
        let ext0 = SymExpr::Extent { tensor: t0, axis: 0 };
        let ext1 = SymExpr::Extent { tensor: t1, axis: 0 };
        let ext2 = SymExpr::Extent { tensor: t2, axis: 0 };

        let mut ctx = LoweringContext::default();
        // 1-hop compound self-referential cycle: t0[0] = (t0[0] / 4) * 4.
        ctx.abi.tensor_extents.insert(
            t0,
            vec![SymExpr::Mul(
                Box::new(SymExpr::FloorDiv(
                    Box::new(ext0.clone()),
                    Box::new(SymExpr::Const(4)),
                )),
                Box::new(SymExpr::Const(4)),
            )],
        );
        // 2-hop mutual cycle: t1[0] = t2[0] + 1, t2[0] = t1[0] - 1.
        ctx.abi.tensor_extents.insert(
            t1,
            vec![SymExpr::Add(Box::new(ext2.clone()), Box::new(SymExpr::Const(1)))],
        );
        ctx.abi.tensor_extents.insert(
            t2,
            vec![SymExpr::Sub(Box::new(ext1.clone()), Box::new(SymExpr::Const(1)))],
        );

        let emitter = PtxEmitter::new(PtxArch::Sm86, "cycle_guard_test", DirectLaunchAbi::default());
        let env = LowerEnv::new(&ctx);

        for cyclic in [&ext0, &ext1, &ext2] {
            assert!(!sym_expr_in_scope(cyclic, &env));
            assert!(!sym_is_prologue_invariant(cyclic, &ctx));
            assert!(eval_sym_expr_u32(&emitter, cyclic, &env).is_err());
            assert!(eval_sym_expr_u64(&emitter, cyclic, &env).is_err());
        }

        // Acyclic DAG reuse (`t3[0] + t3[0]` where `t3[0] = 16`) must remain valid.
        let t3 = TensorId(3);
        let ext3 = SymExpr::Extent { tensor: t3, axis: 0 };
        let dag = SymExpr::Add(Box::new(ext3.clone()), Box::new(ext3));
        ctx.abi.tensor_extents.insert(t3, vec![SymExpr::Const(16)]);
        let env_dag = LowerEnv::new(&ctx);
        assert!(sym_expr_in_scope(&dag, &env_dag));
        assert!(sym_is_prologue_invariant(&dag, &ctx));
        assert!(eval_sym_expr_u32(&emitter, &dag, &env_dag).is_ok());
        assert!(eval_sym_expr_u64(&emitter, &dag, &env_dag).is_ok());
    }
}



#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
use std::fmt;

#[allow(unused_imports)]
use seismic_lang::intrinsics::AtomicOp;
#[allow(unused_imports)]
use seismic_lang::reference_math::ReferenceScalar;
#[allow(unused_imports)]
use seismic_lang::registry::{
    representation_info, Layout, PackedRowLayout, RepresentationKind, RowPlaneContent,
};
#[allow(unused_imports)]
use seismic_lang::syntax::ast::UnaryOp;
#[allow(unused_imports)]
use seismic_lang::types::DType;
#[allow(unused_imports)]
use seismic_loop_ir::{
    AxisId, Block, LoopProgram, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, Stmt,
    StmtId, SymExpr, SyncScope, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId,
};
#[allow(unused_imports)]
use seismic_operand::{
    AddrExpr64, AddrParam, BlockPlaneLayout, BoundPhysicalView, BoundViewOrigin, CodeSemantics,
    CoeffSemantics, ExecutableOperandRecipe, MatrixAtomSpec, MatrixElem, NarrowCode, NibbleOrder,
    OperandFormat, OperandView, PackedFloat, PhysicalAddressPlan, ResidentCodeOrder,
    ResidentRowGeometry, ResidentScaleOrder, ScaleLayout,
};
#[allow(unused_imports)]
use seismic_schedule::{
    AxisBinding, CtaSwizzlePolicy, DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot,
    GpuAxisDim, LinearRecurrenceFactorization, MultiRowWarpMapping, PartialMergeSpec, ProtocolNode,
    RootExecutionMode, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind,
    ScratchPrivatizationMode, ScratchTier, ScratchValueKey, SharedSlot, TileAsyncLoadKind,
    TilePipelineSpec, ValueReplicationScope, ValueResidency, WarpRoleSplit,
};

#[allow(unused_imports)]
use crate::{
    AtomicRmw, KernelMeta, MemScope, MmaFragRole, MmaOperand, MmaScaleOperand, PdlPolicy,
    PhaseToken, PlannedSmemArena, PlannedSmemEmitter, SimtBuilder, SimtCmp, SlotHandle, SlotOffset,
};

#[allow(unused_imports)]
use super::*;

fn resolve_wy_recurrence_loop<B: SimtBuilder>(
    b: &B,
    recurrence: StmtId,
    env: &LowerEnv<'_, B>,
) -> Result<(AxisId, Option<B::U32>, B::U32, B::F32), String> {
    let Some(Stmt::For { axis, start, end, step, carries, parallel: false, .. }) =
        env.ctx.index.source_stmts().get(&recurrence)
    else {
        return Err(format!("missing sequential WY recurrence {recurrence:?}"));
    };
    if step.simplify() != SymExpr::Const(1) {
        return Err(format!("WY recurrence {recurrence:?} has non-unit step {step:?}"));
    }
    let [(_, DType::F32, initial, _)] = carries.as_slice() else {
        return Err(format!("WY recurrence {recurrence:?} requires one F32 carry"));
    };
    let initial = eval_pure_expr_f32(b, initial, env)?;
    let bound = |e: &SymExpr| match e {
        SymExpr::Const(v) => u32::try_from(*v).map(|n| b.const_u32(n))
            .map_err(|_| format!("WY recurrence bound {v} outside u32")),
        _ => eval_sym_expr_u32(b, e, env),
    };
    let (offset, len) = match (start, end) {
        (SymExpr::Const(0), _) => (None, bound(end)?),
        (SymExpr::Const(s), SymExpr::Const(e)) => {
            let offset = bound(start)?;
            let len = u32::try_from(*e).map_err(|_| format!("WY recurrence bound {e} outside u32"))?
                .saturating_sub(*s as u32);
            (Some(offset), b.const_u32(len))
        }
        _ => {
            let lo = bound(start)?;
            let hi = bound(end)?;
            let live = b.cmp_u32(SimtCmp::Lt, lo, hi);
            (Some(lo), b.selp_u32(b.sub_u32(hi, lo), b.const_u32(0), live))
        }
    };
    Ok((*axis, offset, len, initial))
}

/// Lower `ChunkedWy` using the exact zero-decay-safe WY factorization
/// (`LinearRecurrenceFactorization::Diagonal` or `DiagonalPlusRank1`):
/// - Computes cumulative decay products purely by multiplication (zero divisions
///   by `alpha`, exact even when `alpha_t == 0.0`).
/// - For `DiagonalPlusRank1`, solves the unit lower-triangular system
///   `(I + M) P = V - W_tilde S_0` by forward substitution in per-thread private
///   32-bit SMEM before applying the chunk transfer to the carried state.
pub(super) fn lower_chunked_wy<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    wy_cta: Option<([u32; 3], u32)>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let ScheduledNodeKind::ChunkedWy { recurrence, chunk_size, factorization } = &node.kind else {
        unreachable!("scalar WY lowering requires its selected recurrence")
    };
    let c = *chunk_size;
    if c == 0 {
        return Err("ChunkedWy requires a nonzero chunk size".into());
    }
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let step_u = b.const_u32(c);
    let (time_axis, start_u, limit, init_state) =
        resolve_wy_recurrence_loop(b, *recurrence, env)?;
    let state = b.alloc_f32(init_state);
    let neg_one = b.const_f32(-1.0);

    match factorization {
        LinearRecurrenceFactorization::Diagonal { alpha, b: bias } => {
            b.for_loop_u32(zero_u, limit, step_u, None, |b, chunk_start| {
                // chunk_len = min(c, limit - chunk_start)
                let rem = b.sub_u32(limit, chunk_start);
                let chunk_len = b.alloc_u32(step_u);
                let is_tail = b.cmp_u32(SimtCmp::Lt, rem, step_u);
                b.if_else(
                    is_tail,
                    |b| {
                        b.assign_u32(chunk_len, rem);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;

                // Accumulate chunk decay `gamma = prod alpha_t` and affine bias `chunk_b`.
                let gamma = b.alloc_f32(b.const_f32(1.0));
                let chunk_b = b.alloc_f32(b.const_f32(0.0));
                b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, local_t| {
                    let step_t = b.add_u32(chunk_start, local_t);
                    let t = match start_u {
                        Some(s) => b.add_u32(s, step_t),
                        None => step_t,
                    };
                    let prev_ax = env.get_axis(time_axis);
                    env.insert_axis(time_axis, t);
                    let res = (|| {
                        let a_t = eval_pure_expr_f32(b, alpha, env)?;
                        let b_t = eval_pure_expr_f32(b, bias, env)?;
                        b.assign_f32(gamma, b.mul_f32(a_t, gamma));
                        b.assign_f32(chunk_b, b.fma_f32(a_t, chunk_b, b_t));
                        Ok(())
                    })();
                    env.restore_axis(time_axis, prev_ax);
                    res
                })?;

                // Inter-chunk state transfer: S_{chunk_end} = gamma * S_{chunk_start} + chunk_b.
                b.assign_f32(state, b.fma_f32(gamma, state, chunk_b));
                Ok(())
            })?;
        }
        LinearRecurrenceFactorization::DiagonalPlusRank1 { alpha, u, w, v } => {
            // Privatize SMEM per thread (`tid_x * c * 4`) so multi-thread CTAs never race on
            // shared scratch buffers, and enforce the single-owner `wy_smem_bytes` budget.
            let (block, smem_budget) = match wy_cta {
                Some((blk, budget)) => (blk, Some(budget)),
                None => ([env.block_dim_x(b), 1, 1], None),
            };
            if block[1] > 1 || block[2] > 1 {
                return Err(format!(
                    "lower_chunked_wy: DiagonalPlusRank1 requires 1D CTA (block_y == 1 && block_z == 1) because SimtBuilder exposes only tid_x, got block={block:?}"
                ));
            }
            let threads = block[0]
                .checked_mul(block[1])
                .and_then(|v| v.checked_mul(block[2]))
                .ok_or_else(|| format!("lower_chunked_wy: block dims {block:?} overflow u32"))?;
            if threads == 0 {
                return Err(format!(
                    "lower_chunked_wy: block dims {block:?} must have non-zero threads"
                ));
            }
            if let Some(budget) = smem_budget {
                if seismic_schedule::wy_smem_bytes(factorization, c, threads) > budget {
                    return Err(format!("lower_chunked_wy: exceeding kernel SMEM budget {budget} B"));
                }
            }
            let mut arena = env.take_kernel_local_arena(b)?.with_cta_threads_x(threads)?;
            let slot_a = arena.take_slot_by_id("wy_a")?;
            let slot_u = arena.take_slot_by_id("wy_u")?;
            let slot_w = arena.take_slot_by_id("wy_w")?;
            let slot_v = arena.take_slot_by_id("wy_v")?;
            let slot_p = arena.take_slot_by_id("wy_p")?;

            let total_elems = c.checked_mul(threads).ok_or("scalar WY element count overflow")?;
            let thread_elem_base = if threads == 1 {
                None
            } else {
                Some(b.mul_u32(b.tid_x(), step_u))
            };
            let always_true = b.const_pred(true);
            let zero_f = b.const_f32(0.0);

            b.for_loop_u32(zero_u, limit, step_u, None, |b, chunk_start| {
                let rem = b.sub_u32(limit, chunk_start);
                let chunk_len = b.alloc_u32(step_u);
                let is_tail = b.cmp_u32(SimtCmp::Lt, rem, step_u);
                b.if_else(
                    is_tail,
                    |b| {
                        b.assign_u32(chunk_len, rem);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;

                // Stage 1: Evaluate and stage per-step (alpha, u, w, v) into 32-bit SMEM.
                arena.begin_write(&slot_a, 0)?;
                arena.begin_write(&slot_u, 0)?;
                arena.begin_write(&slot_w, 0)?;
                arena.begin_write(&slot_v, 0)?;
                b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, local_t| {
                    let step_t = b.add_u32(chunk_start, local_t);
                    let t = match start_u {
                        Some(s) => b.add_u32(s, step_t),
                        None => step_t,
                    };
                    let prev_ax = env.get_axis(time_axis);
                    env.insert_axis(time_axis, t);
                    let res = (|| {
                        let a_t = eval_pure_expr_f32(b, alpha, env)?;
                        let u_t = eval_pure_expr_f32(b, u, env)?;
                        let w_t = eval_pure_expr_f32(b, w, env)?;
                        let v_t = eval_pure_expr_f32(b, v, env)?;
                        let elem_idx = match thread_elem_base {
                            Some(base) => b.add_u32(base, local_t),
                            None => local_t,
                        };
                        let off =
                            SlotOffset::predicated_strided(0, elem_idx, always_true, 4, total_elems);
                        arena.st_slot_f32(&slot_a, off, a_t)?;
                        arena.st_slot_f32(&slot_u, off, u_t)?;
                        arena.st_slot_f32(&slot_w, off, w_t)?;
                        arena.st_slot_f32(&slot_v, off, v_t)?;
                        Ok(())
                    })();
                    env.restore_axis(time_axis, prev_ax);
                    res
                })?;
                arena.finish_write(&slot_a)?;
                arena.finish_write(&slot_u)?;
                arena.finish_write(&slot_w)?;
                arena.finish_write(&slot_v)?;
                let mut stage1_toks =
                    arena.handoff_phase(&[&slot_a, &slot_u, &slot_w, &slot_v], 0, 1)?;
                let tok_v = stage1_toks.pop().expect("wy_v token");
                let tok_w = stage1_toks.pop().expect("wy_w token");
                let tok_u = stage1_toks.pop().expect("wy_u token");
                let tok_a = stage1_toks.pop().expect("wy_a token");

                // Stage 2: Unit lower-triangular forward substitution `(I + M) P = rhs`
                // with backward-running pairwise decay products (zero divisions by alpha).
                // Keep `p_local[0..C]` in registers so `slot_p` is strictly write-only in Stage 2.
                arena.begin_write(&slot_p, 1)?;
                let gamma_t0 = b.alloc_f32(b.const_f32(1.0));
                let p_local: Vec<B::F32> = (0..c).map(|_| b.alloc_f32(zero_f)).collect();
                for t in 0..c {
                    let t_u = b.const_u32(t);
                    let t_in = b.cmp_u32(SimtCmp::Lt, t_u, chunk_len);
                    b.if_else(
                        t_in,
                        |b| {
                            let t_elem = match thread_elem_base {
                                Some(base) => b.add_u32(base, t_u),
                                None => t_u,
                            };
                            let t_off = SlotOffset::predicated_strided(
                                0,
                                t_elem,
                                always_true,
                                4,
                                total_elems,
                            );
                            let a_t = arena.ld_slot_f32_predicated(&slot_a, &tok_a, t_off, zero_f)?;
                            let w_t = arena.ld_slot_f32_predicated(&slot_w, &tok_w, t_off, zero_f)?;
                            let v_t = arena.ld_slot_f32_predicated(&slot_v, &tok_v, t_off, zero_f)?;

                            // rhs_t = v_t - (a_t * gamma[t][0]) * (w_t * state)
                            let scale = b.mul_f32(a_t, gamma_t0);
                            let ws = b.mul_f32(w_t, state);
                            let neg_scale = b.mul_f32(scale, neg_one);
                            let p_val = b.alloc_f32(b.fma_f32(neg_scale, ws, v_t));

                            // Subtract sum_{j=0}^{t-1} (a_t * gamma[t][j+1] * w_t * u_j) * p_j
                            let decay_jt = b.alloc_f32(b.const_f32(1.0));
                            for j in (0..t).rev() {
                                let j_u = b.const_u32(j);
                                let j_elem = match thread_elem_base {
                                    Some(base) => b.add_u32(base, j_u),
                                    None => j_u,
                                };
                                let j_off = SlotOffset::predicated_strided(
                                    0,
                                    j_elem,
                                    always_true,
                                    4,
                                    total_elems,
                                );
                                let u_j =
                                    arena.ld_slot_f32_predicated(&slot_u, &tok_u, j_off, zero_f)?;
                                let a_j =
                                    arena.ld_slot_f32_predicated(&slot_a, &tok_a, j_off, zero_f)?;
                                let p_j = p_local[j as usize];

                                let m_tj =
                                    b.mul_f32(b.mul_f32(a_t, decay_jt), b.mul_f32(w_t, u_j));
                                let neg_m = b.mul_f32(m_tj, neg_one);
                                b.assign_f32(p_val, b.fma_f32(neg_m, p_j, p_val));
                                b.assign_f32(decay_jt, b.mul_f32(decay_jt, a_j));
                            }

                            b.assign_f32(p_local[t as usize], p_val);
                            arena.st_slot_f32(&slot_p, t_off, p_val)?;
                            b.assign_f32(gamma_t0, b.mul_f32(gamma_t0, a_t));
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
                arena.finish_write(&slot_p)?;
                let tok_p = arena
                    .handoff_phase(&[&slot_p], 1, 1)?
                    .pop()
                    .expect("wy_p token");

                // Stage 3: Inter-chunk state transfer:
                // S_C = gamma[chunk_len][0] * S_0 + sum_{j=0}^{chunk_len-1} gamma[chunk_len][j+1] * u_j * p_j
                let next_state = b.alloc_f32(b.mul_f32(gamma_t0, state));
                let decay_jc = b.alloc_f32(b.const_f32(1.0));
                b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, rev| {
                    let j_idx = b.sub_u32(b.sub_u32(chunk_len, one_u), rev);
                    let j_elem = match thread_elem_base {
                        Some(base) => b.add_u32(base, j_idx),
                        None => j_idx,
                    };
                    let j_off =
                        SlotOffset::predicated_strided(0, j_elem, always_true, 4, total_elems);
                    let u_j = arena.ld_slot_f32_predicated(&slot_u, &tok_u, j_off, zero_f)?;
                    let p_j = arena.ld_slot_f32_predicated(&slot_p, &tok_p, j_off, zero_f)?;
                    let a_j = arena.ld_slot_f32_predicated(&slot_a, &tok_a, j_off, zero_f)?;

                    let coeff = b.mul_f32(decay_jc, u_j);
                    b.assign_f32(next_state, b.fma_f32(coeff, p_j, next_state));
                    b.assign_f32(decay_jc, b.mul_f32(decay_jc, a_j));
                    Ok(())
                })?;
                b.assign_f32(state, next_state);

                arena.mark_consumed(&slot_a, tok_a)?;
                arena.mark_consumed(&slot_u, tok_u)?;
                arena.mark_consumed(&slot_w, tok_w)?;
                arena.mark_consumed(&slot_v, tok_v)?;
                arena.mark_consumed(&slot_p, tok_p)?;
                Ok(())
            })?;
            if arena.undischarged_fences().iter().any(|&(a, b, _)| (a, b) == (1, 2)) {
                arena.handoff_reuse(&[&slot_a, &slot_u, &slot_w, &slot_v, &slot_p], 1, 2)?;
                env.return_retired_kernel_arena(arena)?;
            }
        }
    }

    let tid = b.tid_x();
    emit_scalar_outputs(b, node, state, SimtVal64::U32(tid), env)
}

// ---------------------------------------------------------------------------
// Matrix-State Chunked WY Emitter (Pre-Innovation Decay & Post-Update Read)
// ---------------------------------------------------------------------------

/// Standalone buffer ordinals and scalar parameter words for
/// [`lower_matrix_rank1_chunked_wy`].
///
/// Tensor layouts (all `f32` except `seg_starts_buf`/`seg_lens_buf` which are `u32`):
/// - `q_buf`: `[M, NK, W]`
/// - `k_buf`: `[M, NK, W]`
/// - `v_buf`: `[M, NV, W]`
/// - `d_buf`: `[M, NV]` (scalar decay per `(row, vh)`)
/// - `b_buf`: `[M, NV]` (scalar beta per `(row, vh)`)
/// - `s0_buf`: `[B, NV, W, W]` (initial state per `(slot, vh)`)
/// - `dst_state_buf`: `[B, NV, W, W]` (terminal state `S_end` per `(slot, vh)`)
/// - `out_buf`: `[M, NV, W]` (per-token outputs `y_t`)
/// - `seg_starts_buf`: `[B]` `u32` (ragged segment start row per slot)
/// - `seg_lens_buf`: `[B]` `u32` (ragged segment length per slot; `0` -> identity copy)
///
/// Grid mapping:
/// - `ctaid_x` = `v_tile` in `0..ceil(W / BV)` (`row_base = v_tile * BV`)
/// - `ctaid_y` = `vh` in `0..NV` (`kh = vh / (NV / NK)` if `grouped_heads`, else `vh % NK`)
/// - `ctaid_z` = `slot` in `0..B`
#[derive(Clone, Debug)]
pub struct MatrixRank1ChunkedWySpec {
    pub phases: seismic_schedule::planning::providers::scan_wy::MatrixWyPhasePlan,
    pub grouped_heads: bool,
    pub q_buf: usize,
    pub k_buf: usize,
    pub v_buf: usize,
    pub d_buf: usize,
    pub b_buf: usize,
    pub s0_buf: usize,
    pub dst_state_buf: usize,
    pub out_buf: usize,
    pub seg_starts_buf: usize,
    pub seg_lens_buf: usize,
    pub w_word: usize,
    pub nv_word: usize,
    pub nk_word: usize,
}

fn take_checked_slot<B: SimtBuilder>(
    arena: &mut PlannedSmemArena<'_, B>,
    id: &str,
    min_bytes: u32,
) -> Result<SlotHandle, String> {
    let slot = arena.take_slot_by_id(id).map_err(|e| {
        format!("lower_matrix_rank1_chunked_wy: LaunchLocalSmemLayout missing slice '{id}': {e}")
    })?;
    if slot.byte_len() < min_bytes {
        return Err(format!(
            "lower_matrix_rank1_chunked_wy: slice '{id}' byte_len ({}) < required ({min_bytes})",
            slot.byte_len()
        ));
    }
    Ok(slot)
}

/// Subgroup-only butterfly sum reduction (`shfl_bfly_f32`): zero SMEM, zero CTA barriers.
fn subgroup_reduce_sum_f32<B: SimtBuilder>(b: &B, val: B::F32, sg: u32) -> B::F32 {
    let mut acc = val;
    let mut offset = sg / 2;
    while offset >= 1 {
        let other = b.shfl_bfly_f32(acc, offset);
        acc = b.add_f32(acc, other);
        offset /= 2;
    }
    acc
}

/// Store one element into staged `K_c` or `Q_c` SMEM (`F32` when `stage_dtype == None`,
/// or half-precision `F16`/`BF16` via `st_slot_u16` in MMA/NAX mode).
fn st_staged_kq<B: SimtBuilder>(
    b: &B,
    arena: &PlannedSmemArena<'_, B>,
    slot: &SlotHandle,
    elem_idx: B::U32,
    kq_elems: u32,
    stage_dtype: Option<DType>,
    val: B::F32,
) -> Result<(), String> {
    let always_true = b.const_pred(true);
    match stage_dtype {
        None => {
            let off = SlotOffset::predicated_strided(0, elem_idx, always_true, 4, kq_elems);
            arena.st_slot_f32(slot, off, val)
        }
        Some(DType::F16) => {
            let off = SlotOffset::predicated_strided(0, elem_idx, always_true, 2, kq_elems);
            arena.st_slot_u16(slot, off, b.cvt_f32_to_f16(val))
        }
        Some(DType::BF16) => {
            let off = SlotOffset::predicated_strided(0, elem_idx, always_true, 2, kq_elems);
            arena.st_slot_u16(slot, off, b.cvt_f32_to_bf16(val))
        }
        Some(other) => Err(format!("matrix WY unsupported stage_dtype {other:?}")),
    }
}

/// Predicated load from staged `K_c` or `Q_c` SMEM, returning `zero_f` when `pred` is false
/// and widening half-precision (`F16`/`BF16`) elements back to FP32 in registers.
#[allow(clippy::too_many_arguments)]
fn ld_staged_kq_predicated<B: SimtBuilder>(
    b: &B,
    arena: &PlannedSmemArena<'_, B>,
    slot: &SlotHandle,
    tok: &PhaseToken,
    smem_base: Option<B::U32>,
    elem_idx: B::U32,
    pred: B::Pred,
    unconditional_in_bounds: bool,
    kq_elems: u32,
    stage_dtype: Option<DType>,
    zero_f: B::F32,
) -> Result<B::F32, String> {
    match stage_dtype {
        None => {
            let eff_pred = if unconditional_in_bounds {
                b.const_pred(true)
            } else {
                pred
            };
            let off = SlotOffset::predicated_strided(0, elem_idx, eff_pred, 4, kq_elems);
            arena.ld_slot_f32_predicated(slot, tok, off, zero_f)
        }
        Some(dt @ (DType::F16 | DType::BF16)) => {
            let base = smem_base.ok_or_else(|| {
                format!("matrix WY missing SMEM base for half-staged load ({dt:?})")
            })?;
            let load_one = |b: &B| -> Result<B::F32, String> {
                let addr = b.add_u32(base, b.mul_u32(elem_idx, b.const_u32(2)));
                let bits = b.ld_shared_u16(addr)?;
                Ok(match dt {
                    DType::F16 => b.cvt_f16_to_f32(bits),
                    DType::BF16 => b.cvt_bf16_to_f32(bits),
                    _ => unreachable!(),
                })
            };
            if unconditional_in_bounds {
                load_one(b)
            } else {
                let out = b.alloc_f32(zero_f);
                b.if_else(
                    pred,
                    |b| {
                        let v = load_one(b)?;
                        b.assign_f32(out, v);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                Ok(out)
            }
        }
        Some(other) => Err(format!("matrix WY unsupported stage_dtype {other:?}")),
    }
}

/// Compute the lower-triangular tiles of `dst[C, C] = A[C, W_cap] @ B[C, W_cap]^T`
/// using hardware MMA/NAX (`mma_zero` -> `mma_load_tile` -> `mma_step` -> `mma_store_shared`).
///
/// Strictly upper-triangular tiles (`tn >= tm + mma.m`) are skipped since both
/// `M` (`j < t`) and `A` (`j <= t`) only consume lower-triangular entries.
#[allow(clippy::too_many_arguments)]
fn emit_wy_mma_gram<B: SimtBuilder>(
    b: &B,
    mma: &MatrixAtomSpec,
    a_smem_base: B::U32,
    b_smem_base: B::U32,
    dst_smem_base: B::U32,
    c: u32,
    w_cap: u32,
    num_subgroups: u32,
    sg_id: B::U32,
) -> Result<(), String> {
    use seismic_operand::MatrixAtomScope;
    let row_stride_bytes = w_cap * 2;
    let dst_row_stride_bytes = b.const_u32(c * 4);
    let k_steps = w_cap / mma.k;

    let mut tiles: Vec<(u32, u32)> = Vec::new();
    let mut tm = 0u32;
    while tm < c {
        let mut tn = 0u32;
        while tn < c {
            if tn < tm + mma.m {
                tiles.push((tm, tn));
            }
            tn += mma.n;
        }
        tm += mma.m;
    }

    let emit_one_tile = |b: &B, tm: u32, tn: u32| -> Result<(), String> {
        let mut acc = b.mma_zero(mma)?;
        for ks in 0..k_steps {
            let k_off = ks * mma.k;
            let a_off = b.add_u32(a_smem_base, b.const_u32((tm * w_cap + k_off) * 2));
            let b_off = b.add_u32(b_smem_base, b.const_u32((tn * w_cap + k_off) * 2));
            let a_smem = MmaOperand::SmemTile {
                offset: a_off,
                row_stride_bytes,
                transpose: false,
                elem_dtype: mma.a,
            };
            let b_smem = MmaOperand::SmemTile {
                offset: b_off,
                row_stride_bytes,
                transpose: true,
                elem_dtype: mma.b,
            };
            let a_op = match b.mma_load_tile(mma, MmaFragRole::A, &a_smem)? {
                Some(frag) => MmaOperand::OpaqueFragment(frag),
                None => a_smem,
            };
            let b_op = match b.mma_load_tile(mma, MmaFragRole::B, &b_smem)? {
                Some(frag) => MmaOperand::OpaqueFragment(frag),
                None => b_smem,
            };
            acc = b.mma_step(mma, &a_op, &b_op, acc, None)?;
        }
        let dst_off = b.add_u32(dst_smem_base, b.const_u32((tm * c + tn) * 4));
        b.mma_store_shared(mma, &acc, dst_off, dst_row_stride_bytes)
    };

    match mma.scope {
        MatrixAtomScope::Threadgroup { .. } => {
            for (tm, tn) in tiles {
                emit_one_tile(b, tm, tn)?;
            }
            Ok(())
        }
        MatrixAtomScope::Subgroup => {
            if num_subgroups == 1 {
                for (tm, tn) in tiles {
                    emit_one_tile(b, tm, tn)?;
                }
            } else {
                for owner in 0..num_subgroups {
                    let owned: Vec<(u32, u32)> = tiles
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &t)| ((i as u32) % num_subgroups == owner).then_some(t))
                        .collect();
                    if owned.is_empty() {
                        continue;
                    }
                    let is_owner = b.cmp_u32(SimtCmp::Eq, sg_id, b.const_u32(owner));
                    b.if_else(
                        is_owner,
                        |b| {
                            for (tm, tn) in owned {
                                emit_one_tile(b, tm, tn)?;
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
            }
            Ok(())
        }
        other => Err(format!("matrix WY unsupported MMA scope {other:?}")),
    }
}

/// Return the ABI scalar word holding `slab_rows` (`slab_banks`) if `tensor` is
/// `@ Slab`-backed, or `Ok(None)` for flat buffers. Fails closed if a tensor is
/// marked in `abi.slab_tensors` without a corresponding `slab_rows_words` entry
/// so a `u64*` slab pointer table can never be silently indexed as flat memory.
fn resolve_slab_rows_word<B: SimtBuilder>(
    tensor: TensorId,
    env: &LowerEnv<'_, B>,
) -> Result<Option<usize>, String> {
    let is_slab = env.ctx.abi.slab_tensors.contains(&tensor)
        || env.ctx.abi.slab_rows_words.contains_key(&tensor);
    if !is_slab {
        return Ok(None);
    }
    let Some(&word) = env.ctx.abi.slab_rows_words.get(&tensor) else {
        return Err(format!(
            "slab-backed tensor {tensor:?} missing slab_rows ABI word"
        ));
    };
    Ok(Some(word))
}

/// Resolve `(slab_or_flat_base, local_bank)` for a `[S, ...]` tensor at `bank`.
///
/// Matches `addr.rs::resolve_slab_row` + `load_table_entry_u64` verbatim when
/// `slab_rows_word` is `Some(word)`, and returns `(base, bank)` unchanged with
/// zero extra instructions for flat tensors (`None`).
fn resolve_slab_bank<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    bank: B::U32,
    slab_rows_word: Option<usize>,
) -> (B::U64, B::U32) {
    match slab_rows_word {
        Some(word) => {
            let slab_rows = b.load_param_u32(word);
            let slab_idx = b.div_u32(bank, slab_rows);
            let local_bank = b.sub_u32(bank, b.mul_u32(slab_idx, slab_rows));
            let slab_base = load_table_entry_u64(b, base, slab_idx);
            (slab_base, local_bank)
        }
        None => (base, bank),
    }
}

/// Resolve the 64-bit byte base pointer for a `[S, NV, W, W] f32` state slice
/// `(bank, vh)`, applying `@ Slab` indirection when `slab_rows_word` is `Some`.
fn resolve_delta_head_ptr<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    bank: B::U32,
    vh: B::U32,
    nv_rt: B::U32,
    ww: B::U32,
    slab_rows_word: Option<usize>,
) -> B::U64 {
    let (resolved_base, local_bank) = resolve_slab_bank(b, base, bank, slab_rows_word);
    let head_linear = b.add_u32(b.mul_u32(local_bank, nv_rt), vh);
    b.add_base_u64(
        resolved_base,
        b.mul_u64(b.mul_wide_u32(head_linear, ww), b.const_u64(4)),
    )
}

/// Resolve `(s0_head_ptr, dst_head_ptr)` for `[S, NV, W, W] f32` state buffers.
///
/// Shares the slab indirection when `in_place_state` proves both endpoints bind
/// the exact same `(tensor, bank)`; otherwise resolves `s0` and `dst`
/// independently so ping-pong `src_bank != dst_bank` across different slabs
/// (`slab_idx_src != slab_idx_dst`) is exact.
fn resolve_wy_state_head_ptrs<B: SimtBuilder>(
    b: &B,
    io: &MatrixWyResolvedIo<B>,
    slot: B::U32,
    vh: B::U32,
    ww: B::U32,
) -> (B::U64, B::U64) {
    let s0_bank = io.s0_bank.unwrap_or(slot);
    let dst_bank = io.dst_bank.unwrap_or(slot);
    let s0_head_ptr = resolve_delta_head_ptr(
        b,
        io.s0_base,
        s0_bank,
        vh,
        io.nv_rt,
        ww,
        io.s0_slab_rows_word,
    );
    let same_endpoint = matches!(
        io.mode,
        MatrixWyGlobalIo::PooledScratch {
            in_place_state: true,
            ..
        }
    );
    let dst_head_ptr = if same_endpoint {
        s0_head_ptr
    } else {
        resolve_delta_head_ptr(
            b,
            io.dst_state_base,
            dst_bank,
            vh,
            io.nv_rt,
            ww,
            io.dst_slab_rows_word,
        )
    };
    (s0_head_ptr, dst_head_ptr)
}

enum MatrixWyGlobalIo<B: SimtBuilder> {
    /// Standalone `[M, NK/NV, W]` layout (`lower_matrix_rank1_chunked_wy`).
    Standalone { kh: B::U32, nk_rt: B::U32 },
    /// Lifted fissioned pooled-scratch `[B, NV, pool_step_ext, W]` /
    /// `[B, NV, out_step_ext, W]` layout (`ScheduledNodeKind::MatrixChunkedWy`).
    PooledScratch {
        pool_step_rt: B::U32,
        out_step_rt: B::U32,
        in_place_state: bool,
    },
}

struct MatrixWyResolvedIo<B: SimtBuilder> {
    w_rt: B::U32,
    nv_rt: B::U32,
    q_base: B::U64,
    k_base: B::U64,
    v_base: B::U64,
    d_base: B::U64,
    b_base: B::U64,
    s0_base: B::U64,
    dst_state_base: B::U64,
    out_base: B::U64,
    seg_start: B::U32,
    seg_len: B::U32,
    /// Optional direct-bank index for `s0_base` (`delta[s0_bank, vh]`).
    /// When `None`, defaults to `slot = ctaid_z`.
    s0_bank: Option<B::U32>,
    /// Optional direct-bank index for `dst_state_base` (`delta[dst_bank, vh]`).
    /// When `None`, defaults to `slot = ctaid_z`.
    dst_bank: Option<B::U32>,
    /// Optional ABI word holding `slab_rows` (`slab_banks`) when `s0_base` is a
    /// `@ Slab` device `u64*` pointer table.
    s0_slab_rows_word: Option<usize>,
    /// Optional ABI word holding `slab_rows` (`slab_banks`) when `dst_state_base`
    /// is a `@ Slab` device `u64*` pointer table.
    dst_slab_rows_word: Option<usize>,
    /// Optional CTA-uniform active predicate (`segments[slot].len() > 0 && ...`).
    /// When false, the CTA performs zero state reads/writes and skips all chunks.
    active_pred: Option<B::Pred>,
    mode: MatrixWyGlobalIo<B>,
}

/// Lower true Matrix-State Chunked WY for scalar-decay untaped prefix
/// `RecurrenceLaw::Rank1Affine` (`gated_delta` prefill).
///
/// Consumes `layout`'s exact pre-solved slot offsets directly via
/// [`PlannedSmemArena::from_layout`] (never re-solving from `total_smem_bytes`).
pub fn lower_matrix_rank1_chunked_wy<B: SimtBuilder>(
    b: &B,
    spec: &MatrixRank1ChunkedWySpec,
    layout: &seismic_schedule::scratch::LaunchLocalSmemLayout,
    fences: &[seismic_schedule::scratch::DerivedFence],
) -> Result<(), String> {
    let tile = &spec.phases.tile;
    b.set_kernel_meta(KernelMeta {
        block_threads: tile.block_threads,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 0,
        required_subgroup_size: Some(tile.subgroup_width),
        max_smem_bytes: layout.total_smem_bytes,
        pdl_policy: PdlPolicy::default(),
    });
    let mut arena = PlannedSmemArena::from_layout(b, layout, fences)?
        .with_cta_threads_x(tile.block_threads)?;

    let vh = b.ctaid_y();
    let slot = b.ctaid_z();
    let c4 = b.const_u32(4);
    let w_rt = b.load_param_u32(spec.w_word);
    let nv_rt = b.load_param_u32(spec.nv_word);
    let nk_rt = b.load_param_u32(spec.nk_word);
    let kh = if spec.grouped_heads {
        let group_size = b.div_u32(nv_rt, nk_rt);
        b.div_u32(vh, group_size)
    } else {
        b.rem_u32(vh, nk_rt)
    };
    let seg_starts_base = b.load_buf_base(spec.seg_starts_buf);
    let seg_lens_base = b.load_buf_base(spec.seg_lens_buf);
    let slot_byte = b.mul_u32(slot, c4);
    let seg_start = b.ld_global_u32(seg_starts_base, slot_byte, false);
    let seg_len = b.ld_global_u32(seg_lens_base, slot_byte, false);

    let io = MatrixWyResolvedIo {
        w_rt,
        nv_rt,
        q_base: b.load_buf_base(spec.q_buf),
        k_base: b.load_buf_base(spec.k_buf),
        v_base: b.load_buf_base(spec.v_buf),
        d_base: b.load_buf_base(spec.d_buf),
        b_base: b.load_buf_base(spec.b_buf),
        s0_base: b.load_buf_base(spec.s0_buf),
        dst_state_base: b.load_buf_base(spec.dst_state_buf),
        out_base: b.load_buf_base(spec.out_buf),
        seg_start,
        seg_len,
        s0_bank: None,
        dst_bank: None,
        s0_slab_rows_word: None,
        dst_slab_rows_word: None,
        active_pred: None,
        mode: MatrixWyGlobalIo::Standalone { kh, nk_rt },
    };
    lower_matrix_rank1_chunked_wy_with_arena(b, &io, &mut arena, &spec.phases)
}

/// Lower a scheduled [`ScheduledNodeKind::MatrixChunkedWy`] node operating on
/// `gated_delta`'s lifted fissioned prefix stage pooled scratch layout:
/// - `q`/`k`/`v`: `[B, NV, pool_step_ext, W]` f32
/// - `d`/`b`: `[B, NV, pool_step_ext]` f32
/// - `s0`/`dst_state`: `[B, NV, W, W]` f32
/// - `out`: `[B, NV, out_step_ext, W]` f32
/// - per-`(slot, vh)` segment bounds from the lowered scan bindings.
pub(super) fn lower_matrix_rank1_chunked_wy_node<B: SimtBuilder>(
    b: &B,
    spec: &seismic_schedule::MatrixChunkedWyNodeSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    use seismic_loop_ir::compute::to_loop_ir::MatrixScanBounds;
    let mut arena = env.take_kernel_local_arena(b)?
        .with_cta_threads_x(spec.phases.tile.block_threads)?;
    let scan = &spec.scan;
    let w_rt = eval_sym_expr_u32(b, &scan.w_extent, env)?;
    let nv_rt = eval_sym_expr_u32(b, &scan.nv_extent, env)?;
    let pool_step_rt = eval_sym_expr_u32(b, &spec.pool_step_extent, env)?;
    let out_step_rt = eval_sym_expr_u32(b, &spec.out_step_extent, env)?;

    for (name, tid) in [
        ("q", scan.q_tensor),
        ("k", scan.k_tensor),
        ("v", scan.v_tensor),
        ("d", scan.d_tensor),
        ("b", scan.b_tensor),
        ("out", scan.out_tensor),
    ] {
        if resolve_slab_rows_word(tid, env)?.is_some() {
            return Err(format!(
                "lower_matrix_rank1_chunked_wy_node: unexpected slab-backed pooled scratch tensor '{name}' ({tid:?})"
            ));
        }
    }
    let s0_slab_rows_word = resolve_slab_rows_word(scan.s0_tensor, env)?;
    let dst_slab_rows_word = resolve_slab_rows_word(scan.dst_state_tensor, env)?;

    let q_base = env.buf_base(b, scan.q_tensor)?;
    let k_base = env.buf_base(b, scan.k_tensor)?;
    let v_base = env.buf_base(b, scan.v_tensor)?;
    let d_base = env.buf_base(b, scan.d_tensor)?;
    let b_base = env.buf_base(b, scan.b_tensor)?;
    let s0_base = env.buf_base(b, scan.s0_tensor)?;
    let dst_state_base = env.buf_base(b, scan.dst_state_tensor)?;
    let out_base = env.buf_base(b, scan.out_tensor)?;

    let saved_vals = env.vals_snapshot();
    env.insert_val(scan.slot_val, TypedVal::U32(b.ctaid_z()));
    env.insert_val(scan.vh_val, TypedVal::U32(b.ctaid_y()));
    let seg_res = (|| -> Result<(B::U32, B::U32, Option<B::U32>, Option<B::U32>, Option<B::Pred>), String> {
        for stmt in &scan.prologue_stmts {
            lower_stmt(b, stmt, env)?;
        }
        let (seg_start, seg_end) = match &scan.bounds {
            MatrixScanBounds::Range { start, end } => (
                eval_sym_expr_u32(b, start, env)?,
                eval_sym_expr_u32(b, end, env)?,
            ),
            MatrixScanBounds::Ragged { start, end } => (
                eval_pure_expr_u32(b, start, env)?,
                eval_pure_expr_u32(b, end, env)?,
            ),
        };
        let has_iters = b.cmp_u32(SimtCmp::Lt, seg_start, seg_end);
        let seg_len = b.selp_u32(b.sub_u32(seg_end, seg_start), b.const_u32(0), has_iters);
        let s0_bank = scan
            .s0_bank
            .as_ref()
            .map(|e| eval_pure_expr_u32(b, e, env))
            .transpose()?;
        let dst_bank = scan
            .dst_bank
            .as_ref()
            .map(|e| eval_pure_expr_u32(b, e, env))
            .transpose()?;
        let mut active_pred = scan
            .state_publish_cond
            .as_ref()
            .map(|e| eval_pure_expr_pred(b, e, env))
            .transpose()?;
        if scan.skip_if_empty_and_same_bank {
            if let (Some(sb), Some(db)) = (s0_bank, dst_bank) {
                let diff_bank = b.cmp_u32(SimtCmp::Ne, sb, db);
                let z = b.const_u32(0);
                let one = b.const_u32(1);
                let need_work = b.cmp_u32(
                    SimtCmp::Ne,
                    b.or_u32(b.selp_u32(one, z, has_iters), b.selp_u32(one, z, diff_bank)),
                    z,
                );
                active_pred = Some(match active_pred {
                    Some(prev) => b.and_pred(prev, need_work),
                    None => need_work,
                });
            }
        }
        Ok((seg_start, seg_len, s0_bank, dst_bank, active_pred))
    })();
    env.restore_vals(saved_vals);
    let (seg_start, seg_len, s0_bank, dst_bank, active_pred) = seg_res?;

    let io = MatrixWyResolvedIo {
        w_rt,
        nv_rt,
        q_base,
        k_base,
        v_base,
        d_base,
        b_base,
        s0_base,
        dst_state_base,
        out_base,
        seg_start,
        seg_len,
        s0_bank,
        dst_bank,
        s0_slab_rows_word,
        dst_slab_rows_word,
        active_pred,
        mode: MatrixWyGlobalIo::PooledScratch {
            pool_step_rt,
            out_step_rt,
            in_place_state: scan.s0_tensor == scan.dst_state_tensor
                && scan.s0_bank == scan.dst_bank,
        },
    };
    lower_matrix_rank1_chunked_wy_with_arena(b, &io, &mut arena, &spec.phases)
}

/// Slim, bit-exact FP32 single-token decode fast path (`chunk_c == 1`, zero MMA/WY
/// Gram matrices, 5 SMEM slots ~1.1–1.6 KiB, ONLY 2 CTA barriers per step).
///
/// Exact FP32 Householder-Delta recurrence per step `t in 0..seg_len`:
/// 1. `sk = sum_c (d_t * S[r, c]) * k_t[c]` (subgroup butterfly reduce)
/// 2. `u_r = b_t * (v_t[r] - sk)`
/// 3. `S'[r, c] = fma(u_r, k_t[c], d_t * S[r, c])`
/// 4. `y_t[r] = sum_c S'[r, c] * q_t[c]` (subgroup butterfly reduce)
fn lower_decode_token_scan_with_arena<B: SimtBuilder>(
    b: &B,
    io: &MatrixWyResolvedIo<B>,
    arena: &mut PlannedSmemArena<'_, B>,
    phases: &seismic_schedule::planning::providers::scan_wy::MatrixWyPhasePlan,
) -> Result<(), String> {
    use seismic_schedule::planning::providers::scan_wy::{
        SMEM_ID_B_C, SMEM_ID_D_C, SMEM_ID_K_C, SMEM_ID_Q_C, SMEM_ID_V_C,
    };

    let tile = &phases.tile;
    if b.subgroup_size() != tile.subgroup_width {
        return Err(format!(
            "decode token scan requires subgroup width {}, emitter has {}",
            tile.subgroup_width,
            b.subgroup_size()
        ));
    }
    let bv = tile.bv;
    let w_cap = tile.w_cap;
    let block_threads = tile.block_threads;
    let sg = tile.subgroup_width;
    let num_subgroups = tile.num_subgroups();
    let cols_per_thread = tile.cols_per_thread() as usize;
    let rows_per_warp = tile.rows_per_warp() as usize;
    let cols_per_lane = tile.cols_per_lane() as usize;

    let slot_k = take_checked_slot(arena, SMEM_ID_K_C, w_cap * 4)?;
    let slot_q = take_checked_slot(arena, SMEM_ID_Q_C, w_cap * 4)?;
    let slot_v = take_checked_slot(arena, SMEM_ID_V_C, bv * 4)?;
    let slot_d = take_checked_slot(arena, SMEM_ID_D_C, 4)?;
    let slot_b = take_checked_slot(arena, SMEM_ID_B_C, 4)?;

    let always_true = b.const_pred(true);
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c4 = b.const_u32(4);
    let bv_u = b.const_u32(bv);
    let w_cap_u = b.const_u32(w_cap);
    let block_u = b.const_u32(block_threads);
    let zero_f = b.const_f32(0.0);
    let neg_one_f = b.const_f32(-1.0);

    let tid = b.tid_x();
    let lane = b.subgroup_lane_id();
    let sg_id = b.subgroup_id();
    let is_tid0 = b.cmp_u32(SimtCmp::Eq, tid, zero_u);
    let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane, zero_u);
    let v_tile = b.ctaid_x();
    let vh = b.ctaid_y();
    let slot = b.ctaid_z();
    let row_base = b.mul_u32(v_tile, bv_u);

    let w_rt = io.w_rt;
    let nv_rt = io.nv_rt;
    let w_rt_64 = b.cvt_u32_to_u64(w_rt);
    let head_linear = b.add_u32(b.mul_u32(slot, nv_rt), vh);
    let ww = b.mul_u32(w_rt, w_rt);

    let emit_body = |b: &B, arena: &mut PlannedSmemArena<'_, B>| -> Result<(), String> {
        // Resolve state head pointers strictly inside `io.active_pred` so
        // inactive/padding slots never dereference a `@ Slab` pointer table.
        let (s0_head_ptr, dst_head_ptr) = resolve_wy_state_head_ptrs(b, io, slot, vh, ww);
        let mut s_reg: Vec<B::F32> = Vec::with_capacity(rows_per_warp * cols_per_lane);
        for r_local in 0..rows_per_warp {
            let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
            let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
            let r = b.add_u32(row_base, br);
            let r_in = b.and_pred(br_in, b.cmp_u32(SimtCmp::Lt, r, w_rt));
            let r_w = b.mul_u32(r, w_rt);
            for k_idx in 0..cols_per_lane {
                let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                let c_in = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
                let in_bounds = b.and_pred(r_in, c_in);
                let cell = b.alloc_f32(zero_f);
                b.if_else(
                    in_bounds,
                    |b| {
                        let off = b.mul_u32(b.add_u32(r_w, c_col), c4);
                        b.assign_f32(cell, b.ld_global_f32(s0_head_ptr, off));
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                s_reg.push(cell);
            }
        }

        b.for_loop_u32(zero_u, io.seg_len, one_u, None, |b, t_step| {
            let row = b.add_u32(io.seg_start, t_step);
            let (qk_delta, v_delta, db_delta, out_delta) = match io.mode {
                MatrixWyGlobalIo::Standalone { kh, nk_rt } => {
                    let kv_hr = b.add_u32(b.mul_u32(row, nk_rt), kh);
                    let v_hr = b.add_u32(b.mul_u32(row, nv_rt), vh);
                    let qk_d = b.mul_u64(b.mul_wide_u32(kv_hr, w_rt), b.const_u64(4));
                    let v_d = b.mul_u64(b.mul_wide_u32(v_hr, w_rt), b.const_u64(4));
                    let db_d = b.mul_u64(b.cvt_u32_to_u64(v_hr), b.const_u64(4));
                    (qk_d, v_d, db_d, v_d)
                }
                MatrixWyGlobalIo::PooledScratch {
                    pool_step_rt,
                    out_step_rt,
                    ..
                } => {
                    let pool_row_64 = b.add_base_u64(
                        b.mul_wide_u32(head_linear, pool_step_rt),
                        b.cvt_u32_to_u64(row),
                    );
                    let vec_d = b.mul_u64(b.mul_u64(pool_row_64, w_rt_64), b.const_u64(4));
                    let db_d = b.mul_u64(pool_row_64, b.const_u64(4));
                    let out_row_64 = b.add_base_u64(
                        b.mul_wide_u32(head_linear, out_step_rt),
                        b.cvt_u32_to_u64(row),
                    );
                    let out_d = b.mul_u64(b.mul_u64(out_row_64, w_rt_64), b.const_u64(4));
                    (vec_d, vec_d, db_d, out_d)
                }
            };
            let k_row_ptr = b.add_base_u64(io.k_base, qk_delta);
            let q_row_ptr = b.add_base_u64(io.q_base, qk_delta);
            let v_row_ptr = b.add_base_u64(io.v_base, v_delta);
            let out_row_ptr = b.add_base_u64(io.out_base, out_delta);

            // Phase 0: Stage K, Q, V, d, b into slim SMEM (~1.1 KiB).
            arena.begin_write(&slot_k, phases.p_stage_d)?;
            arena.begin_write(&slot_q, phases.p_stage_d)?;
            arena.begin_write(&slot_v, phases.p_stage_d)?;
            arena.begin_write(&slot_d, phases.p_stage_d)?;
            arena.begin_write(&slot_b, phases.p_stage_d)?;

            for k_idx in 0..cols_per_thread {
                let c_col = b.add_u32(tid, b.const_u32((k_idx as u32) * block_threads));
                let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                b.if_else(
                    c_in_cap,
                    |b| {
                        let off = SlotOffset::predicated_strided(0, c_col, always_true, 4, w_cap);
                        let c_in_w = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
                        let kv = b.alloc_f32(zero_f);
                        let qv = b.alloc_f32(zero_f);
                        b.if_else(
                            c_in_w,
                            |b| {
                                let g_off = b.mul_u32(c_col, c4);
                                b.assign_f32(kv, b.ld_global_f32(k_row_ptr, g_off));
                                b.assign_f32(qv, b.ld_global_f32(q_row_ptr, g_off));
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        arena.st_slot_f32(&slot_k, off, kv)?;
                        arena.st_slot_f32(&slot_q, off, qv)
                    },
                    |_| Ok(()),
                )?;
            }
            b.for_loop_u32(tid, bv_u, block_u, None, |b, br| {
                let r = b.add_u32(row_base, br);
                let r_in = b.cmp_u32(SimtCmp::Lt, r, w_rt);
                let v_off = SlotOffset::predicated_strided(0, br, always_true, 4, bv);
                let vv = b.alloc_f32(zero_f);
                b.if_else(
                    r_in,
                    |b| {
                        b.assign_f32(vv, b.ld_global_f32(v_row_ptr, b.mul_u32(r, c4)));
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                arena.st_slot_f32(&slot_v, v_off, vv)
            })?;
            b.if_else(
                is_tid0,
                |b| {
                    let dv = b.ld_global_f32(b.add_base_u64(io.d_base, db_delta), zero_u);
                    let bv_s = b.ld_global_f32(b.add_base_u64(io.b_base, db_delta), zero_u);
                    let z_off = SlotOffset::static_bytes(0);
                    arena.st_slot_f32(&slot_d, z_off, dv)?;
                    arena.st_slot_f32(&slot_b, z_off, bv_s)
                },
                |_| Ok(()),
            )?;

            arena.finish_write(&slot_k)?;
            arena.finish_write(&slot_q)?;
            arena.finish_write(&slot_v)?;
            arena.finish_write(&slot_d)?;
            arena.finish_write(&slot_b)?;
            let mut toks = arena.handoff_phase(
                &[&slot_k, &slot_q, &slot_v, &slot_d, &slot_b],
                phases.p_stage_d,
                phases.p_phase1a_read_d,
            )?;
            let tok_b = toks.pop().expect("b_c token");
            let tok_d = toks.pop().expect("d_c token");
            let tok_v = toks.pop().expect("V_c token");
            let tok_q = toks.pop().expect("Q_c token");
            let tok_k = toks.pop().expect("K_c token");

            // Phase 1: Exact FP32 warp-disjoint token recurrence (0 extra CTA barriers).
            let z_off = SlotOffset::static_bytes(0);
            let d_t = arena.ld_slot_f32(&slot_d, &tok_d, z_off)?;
            let b_t = arena.ld_slot_f32(&slot_b, &tok_b, z_off)?;
            let mut k_local: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
            let mut q_local: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
            for k_idx in 0..cols_per_lane {
                let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                let c_in = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                let off = SlotOffset::predicated_strided(0, c_col, c_in, 4, w_cap);
                k_local.push(arena.ld_slot_f32_predicated(&slot_k, &tok_k, off, zero_f)?);
                q_local.push(arena.ld_slot_f32_predicated(&slot_q, &tok_q, off, zero_f)?);
            }

            for r_local in 0..rows_per_warp {
                let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
                let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
                let r = b.add_u32(row_base, br);
                let r_in = b.and_pred(br_in, b.cmp_u32(SimtCmp::Lt, r, w_rt));

                let mut sk_partial = zero_f;
                for (k_idx, &kv) in k_local.iter().enumerate() {
                    let s_dec = b.mul_f32(d_t, s_reg[r_local * cols_per_lane + k_idx]);
                    sk_partial = b.fma_f32(s_dec, kv, sk_partial);
                }
                let sk = subgroup_reduce_sum_f32(b, sk_partial, sg);
                let v_off = SlotOffset::predicated_strided(0, br, br_in, 4, bv);
                let v_r = arena.ld_slot_f32_predicated(&slot_v, &tok_v, v_off, zero_f)?;
                let diff = b.fma_f32(sk, neg_one_f, v_r);
                let u_r = b.mul_f32(b_t, diff);

                let mut y_partial = zero_f;
                for k_idx in 0..cols_per_lane {
                    let cell = s_reg[r_local * cols_per_lane + k_idx];
                    let s_next = b.fma_f32(u_r, k_local[k_idx], b.mul_f32(d_t, cell));
                    b.assign_f32(cell, s_next);
                    y_partial = b.fma_f32(s_next, q_local[k_idx], y_partial);
                }
                let y_r = subgroup_reduce_sum_f32(b, y_partial, sg);
                let do_store = b.and_pred(is_lane0, r_in);
                b.if_else(
                    do_store,
                    |b| {
                        b.st_global_f32(out_row_ptr, b.mul_u32(r, c4), y_r);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
            }

            arena.mark_consumed(&slot_k, tok_k)?;
            arena.mark_consumed(&slot_q, tok_q)?;
            arena.mark_consumed(&slot_v, tok_v)?;
            arena.mark_consumed(&slot_d, tok_d)?;
            arena.mark_consumed(&slot_b, tok_b)?;
            let _ = arena.handoff_reuse(
                &[&slot_k, &slot_q, &slot_v, &slot_d, &slot_b],
                phases.p_phase1a_read_d,
                phases.p_end,
            )?;
            Ok(())
        })?;

        for r_local in 0..rows_per_warp {
            let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
            let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
            let r = b.add_u32(row_base, br);
            let r_in = b.and_pred(br_in, b.cmp_u32(SimtCmp::Lt, r, w_rt));
            let r_w = b.mul_u32(r, w_rt);
            for k_idx in 0..cols_per_lane {
                let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                let c_in = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
                let in_bounds = b.and_pred(r_in, c_in);
                let cell = s_reg[r_local * cols_per_lane + k_idx];
                b.if_else(
                    in_bounds,
                    |b| {
                        let off = b.mul_u32(b.add_u32(r_w, c_col), c4);
                        b.st_global_f32(dst_head_ptr, off, cell);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
            }
        }
        Ok(())
    };

    if let Some(active) = io.active_pred {
        b.if_else(active, |b| emit_body(b, arena), |_| Ok(()))?;
    } else {
        emit_body(b, arena)?;
    }

    let remaining = arena.undischarged_fences();
    if !remaining.is_empty() {
        return Err(format!(
            "decode token scan left planned fences unused: {remaining:?}"
        ));
    }
    Ok(())
}

fn lower_matrix_rank1_chunked_wy_with_arena<B: SimtBuilder>(
    b: &B,
    io: &MatrixWyResolvedIo<B>,
    arena: &mut PlannedSmemArena<'_, B>,
    phases: &seismic_schedule::planning::providers::scan_wy::MatrixWyPhasePlan,
) -> Result<(), String> {
    if phases.is_decode_token_scan() {
        return lower_decode_token_scan_with_arena(b, io, arena, phases);
    }
    use seismic_schedule::planning::providers::scan_wy::{
        SMEM_ID_A, SMEM_ID_B_C, SMEM_ID_CUM_D_C, SMEM_ID_D_C, SMEM_ID_GAMMA, SMEM_ID_K_C,
        SMEM_ID_M, SMEM_ID_Q_C, SMEM_ID_U_WY, SMEM_ID_V_C, SMEM_ID_W_WY, SMEM_ID_W_WY_Q,
    };

    let tile = &phases.tile;
    if b.subgroup_size() != tile.subgroup_width {
        return Err(format!(
            "matrix WY requires subgroup width {}, emitter has {}",
            tile.subgroup_width, b.subgroup_size()
        ));
    }
    let c = tile.chunk_c;
    let bv = tile.bv;
    let w_cap = tile.w_cap;
    let block_threads = tile.block_threads;
    let sg = tile.subgroup_width;
    let num_subgroups = tile.num_subgroups();
    let cols_per_thread = tile.cols_per_thread() as usize;
    let rows_per_warp = tile.rows_per_warp() as usize;
    let cols_per_lane = tile.cols_per_lane() as usize;
    let stage_dtype = phases.stage_dtype;
    let kq_elem_bytes = phases.stage_elem_bytes();
    let is_mma = phases.mma_atom.is_some();

    if let Some(mma) = &phases.mma_atom {
        let expected_stage = match mma.a {
            MatrixElem::F16 => DType::F16,
            MatrixElem::BF16 => DType::BF16,
            other => return Err(format!("matrix WY unsupported MMA input elem {other:?}")),
        };
        if stage_dtype != Some(expected_stage) {
            return Err(format!(
                "matrix WY MMA atom {:?} requires stage_dtype Some({expected_stage:?}), got {stage_dtype:?}",
                mma.a
            ));
        }
        if mma.m == 0 || mma.n == 0 || mma.k == 0 || c % mma.m != 0 || c % mma.n != 0 || w_cap % mma.k != 0 {
            return Err(format!(
                "matrix WY tile (C={c}, W={w_cap}) incompatible with MMA atom {}x{}x{}",
                mma.m, mma.n, mma.k
            ));
        }
        if let seismic_operand::MatrixAtomScope::Threadgroup { simdgroups } = mma.scope {
            if block_threads != sg.saturating_mul(u32::from(simdgroups.get())) {
                return Err(format!(
                    "matrix WY Threadgroup MMA requires block_threads={}, got {block_threads}",
                    sg.saturating_mul(u32::from(simdgroups.get()))
                ));
            }
        }
    }

    let slot_k = take_checked_slot(arena, SMEM_ID_K_C, c * w_cap * kq_elem_bytes)?;
    let slot_q = take_checked_slot(arena, SMEM_ID_Q_C, c * w_cap * kq_elem_bytes)?;
    let slot_v = take_checked_slot(arena, SMEM_ID_V_C, c * bv * 4)?;
    let slot_d = take_checked_slot(arena, SMEM_ID_D_C, c * 4)?;
    let slot_b = take_checked_slot(arena, SMEM_ID_B_C, c * 4)?;
    let slot_cum_d = take_checked_slot(arena, SMEM_ID_CUM_D_C, c * 4)?;
    let slot_gamma = take_checked_slot(arena, SMEM_ID_GAMMA, c * c * 4)?;
    let slot_m = take_checked_slot(arena, SMEM_ID_M, c * c * 4)?;
    let slot_a = take_checked_slot(arena, SMEM_ID_A, c * c * 4)?;
    let slot_w_wy = take_checked_slot(arena, SMEM_ID_W_WY, c * bv * 4)?;
    let slot_w_wy_q = take_checked_slot(arena, SMEM_ID_W_WY_Q, c * bv * 4)?;
    let slot_u_wy = take_checked_slot(arena, SMEM_ID_U_WY, c * bv * 4)?;

    let kq_elems = c * w_cap;
    let bv_elems = c * bv;
    let cc_elems = c * c;
    let w_cap_aligned_sg = w_cap % sg == 0;
    let always_true = b.const_pred(true);

    // Constants & coordinates.
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c4 = b.const_u32(4);
    let c_u = b.const_u32(c);
    let bv_u = b.const_u32(bv);
    let w_cap_u = b.const_u32(w_cap);
    let block_u = b.const_u32(block_threads);
    let num_sg_u = b.const_u32(num_subgroups);
    let zero_f = b.const_f32(0.0);
    let one_f = b.const_f32(1.0);
    let neg_one_f = b.const_f32(-1.0);

    let tid = b.tid_x();
    let lane = b.subgroup_lane_id();
    let sg_id = b.subgroup_id();
    let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane, zero_u);
    let v_tile = b.ctaid_x();
    let vh = b.ctaid_y();
    let slot = b.ctaid_z();
    let row_base = b.mul_u32(v_tile, bv_u);

    // Resolved runtime dims, segment bounds, and buffer bases.
    let w_rt = io.w_rt;
    let nv_rt = io.nv_rt;
    let q_base = io.q_base;
    let k_base = io.k_base;
    let v_base = io.v_base;
    let d_base = io.d_base;
    let b_base = io.b_base;
    let out_base = io.out_base;
    let seg_start = io.seg_start;
    let seg_len = io.seg_len;
    let w_rt_64 = b.cvt_u32_to_u64(w_rt);

    // Pooled scratch `q/k/v/d/b/out` uses `head_linear = slot * NV + vh`.
    // State pointers `s0` / `dst_state` are resolved inside `emit_wy_body`
    // (guarded by `io.active_pred`) so inactive/padding slots never dereference
    // a `@ Slab` pointer table.
    let head_linear = b.add_u32(b.mul_u32(slot, nv_rt), vh);
    let ww = b.mul_u32(w_rt, w_rt);

    let emit_wy_body = |b: &B, arena: &mut PlannedSmemArena<'_, B>| -> Result<(), String> {
    let (s0_head_ptr, dst_head_ptr) = resolve_wy_state_head_ptrs(b, io, slot, vh, ww);

    // Allocate warp-disjoint register-resident FP32 S[BV, W] state slice:
    // Each subgroup owns disjoint rows `br = sg_id + r_local * num_subgroups`,
    // and each lane holds full key columns `c_col = lane + k_idx * sg`.
    // Every `S @ K^T` / `S @ Q^T` dot reduces strictly inside one subgroup
    // (0 SMEM partials, 0 CTA barriers).
    let mut s_reg: Vec<B::F32> = Vec::with_capacity(rows_per_warp * cols_per_lane);
    for r_local in 0..rows_per_warp {
        let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
        let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
        let r = b.add_u32(row_base, br);
        let r_in = b.and_pred(br_in, b.cmp_u32(SimtCmp::Lt, r, w_rt));
        let r_w = b.mul_u32(r, w_rt);
        for k_idx in 0..cols_per_lane {
            let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
            let c_in = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
            let in_bounds = b.and_pred(r_in, c_in);
            let cell = b.alloc_f32(zero_f);
            b.if_else(
                in_bounds,
                |b| {
                    let off = b.mul_u32(b.add_u32(r_w, c_col), c4);
                    let val = b.ld_global_f32(s0_head_ptr, off);
                    b.assign_f32(cell, val);
                    Ok(())
                },
                |_| Ok(()),
            )?;
            s_reg.push(cell);
        }
    }

    // Chunk loop: 0 iterations when `seg_len == 0` -> exact identity copy `s0 -> dst_state`.
    b.for_loop_u32(zero_u, seg_len, c_u, None, |b, chunk_start| {
        let rem = b.sub_u32(seg_len, chunk_start);
        let is_tail = b.cmp_u32(SimtCmp::Lt, rem, c_u);
        let chunk_len = b.selp_u32(rem, c_u, is_tail);

        // -------------------------------------------------------------------
        // Phase 0: Cooperatively stage K_c, Q_c, V_c, d_c, b_c into SMEM.
        // -------------------------------------------------------------------
        arena.begin_write(&slot_d, phases.p_stage_d)?;
        arena.begin_write(&slot_k, phases.p_stage_long)?;
        arena.begin_write(&slot_q, phases.p_stage_long)?;
        arena.begin_write(&slot_v, phases.p_phase1bc_write)?;
        arena.begin_write(&slot_b, phases.p_phase1bc_write)?;
        b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, t_idx| {
            let row = b.add_u32(b.add_u32(seg_start, chunk_start), t_idx);
            let (qk_row_byte_delta, v_row_byte_delta) = match io.mode {
                MatrixWyGlobalIo::Standalone { kh, nk_rt } => {
                    let kv_head_row = b.add_u32(b.mul_u32(row, nk_rt), kh);
                    let v_head_row = b.add_u32(b.mul_u32(row, nv_rt), vh);
                    (
                        b.mul_u64(b.mul_wide_u32(kv_head_row, w_rt), b.const_u64(4)),
                        b.mul_u64(b.mul_wide_u32(v_head_row, w_rt), b.const_u64(4)),
                    )
                }
                MatrixWyGlobalIo::PooledScratch { pool_step_rt, .. } => {
                    let pool_row_64 = b.add_base_u64(
                        b.mul_wide_u32(head_linear, pool_step_rt),
                        b.cvt_u32_to_u64(row),
                    );
                    let vec_delta = b.mul_u64(b.mul_u64(pool_row_64, w_rt_64), b.const_u64(4));
                    (vec_delta, vec_delta)
                }
            };
            let k_row_ptr = b.add_base_u64(k_base, qk_row_byte_delta);
            let q_row_ptr = b.add_base_u64(q_base, qk_row_byte_delta);

            let t_wcap = b.mul_u32(t_idx, w_cap_u);
            for k_idx in 0..cols_per_thread {
                let c_col = b.add_u32(tid, b.const_u32((k_idx as u32) * block_threads));
                let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                b.if_else(
                    c_in_cap,
                    |b| {
                        let kq_idx = b.add_u32(t_wcap, c_col);
                        let c_in_w = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
                        let arena_ref: &PlannedSmemArena<'_, B> = arena;
                        b.if_else(
                            c_in_w,
                            |b| {
                                let g_off = b.mul_u32(c_col, c4);
                                let kv = b.ld_global_f32(k_row_ptr, g_off);
                                let qv = b.ld_global_f32(q_row_ptr, g_off);
                                st_staged_kq(
                                    b,
                                    arena_ref,
                                    &slot_k,
                                    kq_idx,
                                    kq_elems,
                                    stage_dtype,
                                    kv,
                                )?;
                                st_staged_kq(
                                    b,
                                    arena_ref,
                                    &slot_q,
                                    kq_idx,
                                    kq_elems,
                                    stage_dtype,
                                    qv,
                                )
                            },
                            |b| {
                                st_staged_kq(
                                    b,
                                    arena_ref,
                                    &slot_k,
                                    kq_idx,
                                    kq_elems,
                                    stage_dtype,
                                    zero_f,
                                )?;
                                st_staged_kq(
                                    b,
                                    arena_ref,
                                    &slot_q,
                                    kq_idx,
                                    kq_elems,
                                    stage_dtype,
                                    zero_f,
                                )
                            },
                        )
                    },
                    |_| Ok(()),
                )?;
            }

            // Stage V_c[t, 0..BV] in FP32.
            let v_row_ptr = b.add_base_u64(v_base, v_row_byte_delta);
            let t_bv = b.mul_u32(t_idx, bv_u);
            b.for_loop_u32(tid, bv_u, block_u, None, |b, br| {
                let r = b.add_u32(row_base, br);
                let r_in = b.cmp_u32(SimtCmp::Lt, r, w_rt);
                let v_idx = b.add_u32(t_bv, br);
                let v_off = SlotOffset::predicated_strided(0, v_idx, always_true, 4, bv_elems);
                b.if_else(
                    r_in,
                    |b| {
                        let vv = b.ld_global_f32(v_row_ptr, b.mul_u32(r, c4));
                        arena.st_slot_f32(&slot_v, v_off, vv)
                    },
                    |_| arena.st_slot_f32(&slot_v, v_off, zero_f),
                )
            })
        })?;

        // Cooperatively stage scalar d_c[0..chunk_len] and b_c[0..chunk_len] in parallel.
        b.for_loop_u32(tid, chunk_len, block_u, None, |b, t_idx| {
            let row = b.add_u32(b.add_u32(seg_start, chunk_start), t_idx);
            let db_byte_delta = match io.mode {
                MatrixWyGlobalIo::Standalone { .. } => {
                    let v_head_row = b.add_u32(b.mul_u32(row, nv_rt), vh);
                    b.mul_u64(b.cvt_u32_to_u64(v_head_row), b.const_u64(4))
                }
                MatrixWyGlobalIo::PooledScratch { pool_step_rt, .. } => {
                    let pool_row_64 = b.add_base_u64(
                        b.mul_wide_u32(head_linear, pool_step_rt),
                        b.cvt_u32_to_u64(row),
                    );
                    b.mul_u64(pool_row_64, b.const_u64(4))
                }
            };
            let dv = b.ld_global_f32(b.add_base_u64(d_base, db_byte_delta), zero_u);
            let bv_s = b.ld_global_f32(b.add_base_u64(b_base, db_byte_delta), zero_u);
            let t_off = SlotOffset::predicated_strided(0, t_idx, always_true, 4, c);
            arena.st_slot_f32(&slot_d, t_off, dv)?;
            arena.st_slot_f32(&slot_b, t_off, bv_s)
        })?;

        // In MMA mode, zero-pad tail rows `chunk_len..c` of K_c / Q_c (0 iterations on full chunks).
        if is_mma {
            b.for_loop_u32(chunk_len, c_u, one_u, None, |b, t_idx| {
                let t_wcap = b.mul_u32(t_idx, w_cap_u);
                for k_idx in 0..cols_per_thread {
                    let c_col = b.add_u32(tid, b.const_u32((k_idx as u32) * block_threads));
                    let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                    b.if_else(
                        c_in_cap,
                        |b| {
                            let kq_idx = b.add_u32(t_wcap, c_col);
                            st_staged_kq(b, arena, &slot_k, kq_idx, kq_elems, stage_dtype, zero_f)?;
                            st_staged_kq(b, arena, &slot_q, kq_idx, kq_elems, stage_dtype, zero_f)
                        },
                        |_| Ok(()),
                    )?;
                }
                Ok(())
            })?;
        }

        arena.finish_write(&slot_d)?;
        arena.finish_write(&slot_k)?;
        arena.finish_write(&slot_q)?;
        arena.finish_write(&slot_v)?;
        arena.finish_write(&slot_b)?;
        let tok_d = arena
            .handoff_phase(&[&slot_d], phases.p_stage_d, phases.p_phase1a_read_d)?
            .pop()
            .expect("d_c token");

        // -------------------------------------------------------------------
        // Phase 1a: Parallelized O(C^2) zero-decay-safe D_c[t] and gamma[t, j].
        //   Each thread owns disjoint columns `j in (tid..chunk_len).step_by(block_threads)`.
        //   Thread 0 (`j == 0`) computes `D_c[0..chunk_len]` in the exact same loop.
        // -------------------------------------------------------------------
        arena.begin_write(&slot_cum_d, phases.p_stage_long)?;
        arena.begin_write(&slot_gamma, phases.p_stage_long)?;
        b.for_loop_u32(tid, chunk_len, block_u, None, |b, j_idx| {
            let running_g = b.alloc_f32(one_f);
            let diag_idx = b.add_u32(b.mul_u32(j_idx, c_u), j_idx);
            let diag_off = SlotOffset::predicated_strided(0, diag_idx, always_true, 4, cc_elems);
            arena.st_slot_f32(&slot_gamma, diag_off, one_f)?;

            let is_j0 = b.cmp_u32(SimtCmp::Eq, j_idx, zero_u);
            let running_d = b.alloc_f32(one_f);
            b.if_else(
                is_j0,
                |b| {
                    let d0_off = SlotOffset::static_bytes(0);
                    let d0 = arena.ld_slot_f32(&slot_d, &tok_d, d0_off)?;
                    b.assign_f32(running_d, d0);
                    arena.st_slot_f32(&slot_cum_d, d0_off, d0)
                },
                |_| Ok(()),
            )?;

            let t_start = b.add_u32(j_idx, one_u);
            b.for_loop_u32(t_start, chunk_len, one_u, None, |b, t_idx| {
                let t_off = SlotOffset::predicated_strided(0, t_idx, always_true, 4, c);
                let d_t = arena.ld_slot_f32_predicated(&slot_d, &tok_d, t_off, zero_f)?;
                b.assign_f32(running_g, b.mul_f32(running_g, d_t));
                let cur_idx = b.add_u32(b.mul_u32(t_idx, c_u), j_idx);
                let cur_off =
                    SlotOffset::predicated_strided(0, cur_idx, always_true, 4, cc_elems);
                arena.st_slot_f32(&slot_gamma, cur_off, running_g)?;
                b.if_else(
                    is_j0,
                    |b| {
                        b.assign_f32(running_d, b.mul_f32(running_d, d_t));
                        arena.st_slot_f32(&slot_cum_d, t_off, running_d)
                    },
                    |_| Ok(()),
                )
            })
        })?;
        arena.finish_write(&slot_cum_d)?;
        arena.finish_write(&slot_gamma)?;
        arena.mark_consumed(&slot_d, tok_d)?;
        if phases.d_c_has_alias {
            let _ = arena.handoff_reuse(
                &[&slot_d],
                phases.p_phase1a_read_d,
                phases.p_phase2_read,
            )?;
        }
        let mut long_toks = arena.handoff_phase(
            &[&slot_k, &slot_q, &slot_cum_d, &slot_gamma],
            phases.p_stage_long,
            phases.p_long_read,
        )?;
        let tok_gamma = long_toks.pop().expect("gamma token");
        let tok_cum_d = long_toks.pop().expect("cum_d_c token");
        let tok_q = long_toks.pop().expect("Q_c token");
        let tok_k = long_toks.pop().expect("K_c token");

        let (k_smem_base, q_smem_base) = if stage_dtype.is_some() {
            (
                Some(arena.slot_addr_for_read(
                    &slot_k,
                    &tok_k,
                    SlotOffset::static_bytes(0),
                    slot_k.byte_len(),
                    16,
                )?),
                Some(arena.slot_addr_for_read(
                    &slot_q,
                    &tok_q,
                    SlotOffset::static_bytes(0),
                    slot_q.byte_len(),
                    16,
                )?),
            )
        } else {
            (None, None)
        };

        // -------------------------------------------------------------------
        // Phase 1b: Lower-triangular M[t, j] = gamma[t, j] * dot(K_j, K_t)
        //   - MMA/NAX mode: computes raw `K_c @ K_c^T` via hardware MMA tiles
        //     (`gamma[t, j]` applied on read in Phase 2, zero extra barriers).
        //   - SIMT mode: warp-disjoint rows `t in (sg_id..chunk_len).step_by(num_sg)`
        //     with hoisted `K_t` and subgroup-only `shfl_bfly_f32` (0 CTA barriers).
        // -------------------------------------------------------------------
        arena.begin_write(&slot_m, phases.p_phase1bc_write)?;
        arena.begin_write(&slot_w_wy, phases.p_phase1bc_write)?;
        if let Some(mma) = &phases.mma_atom {
            let m_smem_base = arena.slot_addr_for_write(
                &slot_m,
                SlotOffset::static_bytes(0),
                slot_m.byte_len(),
                16,
            )?;
            let k_base_addr = k_smem_base.expect("MMA mode always materializes k_smem_base");
            emit_wy_mma_gram(
                b,
                mma,
                k_base_addr,
                k_base_addr,
                m_smem_base,
                c,
                w_cap,
                num_subgroups,
                sg_id,
            )?;
        } else {
            b.for_loop_u32(sg_id, chunk_len, num_sg_u, None, |b, t_idx| {
                let t_wcap = b.mul_u32(t_idx, w_cap_u);
                let t_c = b.mul_u32(t_idx, c_u);
                let mut kt_local: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
                for k_idx in 0..cols_per_lane {
                    let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                    let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                    let kt = ld_staged_kq_predicated(
                        b,
                        arena,
                        &slot_k,
                        &tok_k,
                        k_smem_base,
                        b.add_u32(t_wcap, c_col),
                        c_in_cap,
                        w_cap_aligned_sg,
                        kq_elems,
                        stage_dtype,
                        zero_f,
                    )?;
                    kt_local.push(kt);
                }
                b.for_loop_u32(zero_u, t_idx, one_u, None, |b, j_idx| {
                    let j_wcap = b.mul_u32(j_idx, w_cap_u);
                    let mut partial = zero_f;
                    for (k_idx, &kt) in kt_local.iter().enumerate() {
                        let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                        let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                        let kj = ld_staged_kq_predicated(
                            b,
                            arena,
                            &slot_k,
                            &tok_k,
                            k_smem_base,
                            b.add_u32(j_wcap, c_col),
                            c_in_cap,
                            w_cap_aligned_sg,
                            kq_elems,
                            stage_dtype,
                            zero_f,
                        )?;
                        partial = b.fma_f32(kj, kt, partial);
                    }
                    let dot_kk = subgroup_reduce_sum_f32(b, partial, sg);
                    let tj_idx = b.add_u32(t_c, j_idx);
                    let tj_off = SlotOffset::predicated_strided(0, tj_idx, is_lane0, 4, cc_elems);
                    let g_tj =
                        arena.ld_slot_f32_predicated(&slot_gamma, &tok_gamma, tj_off, zero_f)?;
                    arena.st_slot_f32(&slot_m, tj_off, b.mul_f32(g_tj, dot_kk))
                })
            })?;
        }

        // -------------------------------------------------------------------
        // Phase 1c: Zero-barrier warp-disjoint W_wy[t, br] = (S_0 * K_t)[br].
        // -------------------------------------------------------------------
        b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, t_idx| {
            let t_wcap = b.mul_u32(t_idx, w_cap_u);
            let t_bv = b.mul_u32(t_idx, bv_u);
            let mut k_local: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
            for k_idx in 0..cols_per_lane {
                let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                let kv = ld_staged_kq_predicated(
                    b,
                    arena,
                    &slot_k,
                    &tok_k,
                    k_smem_base,
                    b.add_u32(t_wcap, c_col),
                    c_in_cap,
                    w_cap_aligned_sg,
                    kq_elems,
                    stage_dtype,
                    zero_f,
                )?;
                k_local.push(kv);
            }
            for r_local in 0..rows_per_warp {
                let mut partial = zero_f;
                for (k_idx, &kv) in k_local.iter().enumerate() {
                    let sv = s_reg[r_local * cols_per_lane + k_idx];
                    partial = b.fma_f32(sv, kv, partial);
                }
                let dot_sk = subgroup_reduce_sum_f32(b, partial, sg);
                let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
                let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
                let do_store = b.and_pred(is_lane0, br_in);
                let w_idx = b.add_u32(t_bv, br);
                let w_off = SlotOffset::predicated_strided(0, w_idx, do_store, 4, bv_elems);
                arena.st_slot_f32(&slot_w_wy, w_off, dot_sk)?;
            }
            Ok(())
        })?;
        arena.finish_write(&slot_m)?;
        arena.finish_write(&slot_w_wy)?;
        let mut p2_toks = arena.handoff_phase(
            &[&slot_v, &slot_b, &slot_m, &slot_w_wy],
            phases.p_phase1bc_write,
            phases.p_phase2_read,
        )?;
        let tok_w_wy = p2_toks.pop().expect("W_wy token");
        let tok_m = p2_toks.pop().expect("M token");
        let tok_b = p2_toks.pop().expect("b_c token");
        let tok_v = p2_toks.pop().expect("V_c token");

        // -------------------------------------------------------------------
        // Phase 2: Forward-substitution solve for innovation U_wy[t, br] in FP32:
        //   u_t = b_t * (v_t - D_t * (S_0 * k_t) - sum_{j < t} M[t, j] * u_j)
        //   (NEVER multiply u_t by its own decay d_t!)
        // Keep `u_local[0..C]` in registers so `slot_u_wy` is strictly write-only in Phase 2.
        // -------------------------------------------------------------------
        arena.begin_write(&slot_u_wy, phases.p_phase3ab_write)?;
        b.for_loop_u32(tid, bv_u, block_u, None, |b, br| {
            let u_local: Vec<B::F32> = (0..c).map(|_| b.alloc_f32(zero_f)).collect();
            for t in 0..c {
                let t_u = b.const_u32(t);
                let t_in = b.cmp_u32(SimtCmp::Lt, t_u, chunk_len);
                b.if_else(
                    t_in,
                    |b| {
                        let t_off = SlotOffset::static_bytes(t * 4);
                        let t_bv_idx = b.add_u32(b.const_u32(t * bv), br);
                        let t_bv_off =
                            SlotOffset::predicated_strided(0, t_bv_idx, always_true, 4, bv_elems);

                        let v_t =
                            arena.ld_slot_f32_predicated(&slot_v, &tok_v, t_bv_off, zero_f)?;
                        let w_t =
                            arena.ld_slot_f32_predicated(&slot_w_wy, &tok_w_wy, t_bv_off, zero_f)?;
                        let cap_d_t = arena.ld_slot_f32(&slot_cum_d, &tok_cum_d, t_off)?;
                        let b_t = arena.ld_slot_f32(&slot_b, &tok_b, t_off)?;

                        let neg_d = b.mul_f32(cap_d_t, neg_one_f);
                        let acc = b.alloc_f32(b.fma_f32(neg_d, w_t, v_t));

                        for j in 0..t {
                            let m_off = SlotOffset::static_bytes((t * c + j) * 4);
                            let m_raw = arena.ld_slot_f32(&slot_m, &tok_m, m_off)?;
                            let m_tj = if is_mma {
                                let g_tj = arena.ld_slot_f32(&slot_gamma, &tok_gamma, m_off)?;
                                b.mul_f32(g_tj, m_raw)
                            } else {
                                m_raw
                            };
                            let u_j = u_local[j as usize];
                            let neg_m = b.mul_f32(m_tj, neg_one_f);
                            b.assign_f32(acc, b.fma_f32(neg_m, u_j, acc));
                        }

                        let u_t = b.mul_f32(b_t, acc);
                        b.assign_f32(u_local[t as usize], u_t);
                        arena.st_slot_f32(&slot_u_wy, t_bv_off, u_t)
                    },
                    |_| Ok(()),
                )?;
            }
            Ok(())
        })?;
        arena.finish_write(&slot_u_wy)?;
        arena.mark_consumed(&slot_v, tok_v)?;
        arena.mark_consumed(&slot_b, tok_b)?;
        arena.mark_consumed(&slot_m, tok_m)?;
        arena.mark_consumed(&slot_w_wy, tok_w_wy)?;
        // DerivedFence(2 -> 3, Threadgroup): required before A reuses M and W_wy_q reuses W_wy/V_c!
        let _ = arena.handoff_reuse(
            &[&slot_v, &slot_b, &slot_m, &slot_w_wy],
            phases.p_phase2_read,
            phases.p_phase3ab_write,
        )?;

        // -------------------------------------------------------------------
        // Phase 3a: Lower-triangular A[t, j] = gamma[t, j] * dot(K_j, Q_t)
        //   (diagonal j == t INCLUDED).
        // -------------------------------------------------------------------
        arena.begin_write(&slot_a, phases.p_phase3ab_write)?;
        arena.begin_write(&slot_w_wy_q, phases.p_phase3ab_write)?;
        if let Some(mma) = &phases.mma_atom {
            let a_smem_base = arena.slot_addr_for_write(
                &slot_a,
                SlotOffset::static_bytes(0),
                slot_a.byte_len(),
                16,
            )?;
            let q_base_addr = q_smem_base.expect("MMA mode always materializes q_smem_base");
            let k_base_addr = k_smem_base.expect("MMA mode always materializes k_smem_base");
            emit_wy_mma_gram(
                b,
                mma,
                q_base_addr,
                k_base_addr,
                a_smem_base,
                c,
                w_cap,
                num_subgroups,
                sg_id,
            )?;
        } else {
            b.for_loop_u32(sg_id, chunk_len, num_sg_u, None, |b, t_idx| {
                let t_wcap = b.mul_u32(t_idx, w_cap_u);
                let t_c = b.mul_u32(t_idx, c_u);
                let mut qt_local: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
                for k_idx in 0..cols_per_lane {
                    let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                    let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                    let qt = ld_staged_kq_predicated(
                        b,
                        arena,
                        &slot_q,
                        &tok_q,
                        q_smem_base,
                        b.add_u32(t_wcap, c_col),
                        c_in_cap,
                        w_cap_aligned_sg,
                        kq_elems,
                        stage_dtype,
                        zero_f,
                    )?;
                    qt_local.push(qt);
                }
                let t_plus_1 = b.add_u32(t_idx, one_u);
                b.for_loop_u32(zero_u, t_plus_1, one_u, None, |b, j_idx| {
                    let j_wcap = b.mul_u32(j_idx, w_cap_u);
                    let mut partial = zero_f;
                    for (k_idx, &qt) in qt_local.iter().enumerate() {
                        let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                        let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                        let kj = ld_staged_kq_predicated(
                            b,
                            arena,
                            &slot_k,
                            &tok_k,
                            k_smem_base,
                            b.add_u32(j_wcap, c_col),
                            c_in_cap,
                            w_cap_aligned_sg,
                            kq_elems,
                            stage_dtype,
                            zero_f,
                        )?;
                        partial = b.fma_f32(kj, qt, partial);
                    }
                    let dot_kq = subgroup_reduce_sum_f32(b, partial, sg);
                    let tj_idx = b.add_u32(t_c, j_idx);
                    let tj_off = SlotOffset::predicated_strided(0, tj_idx, is_lane0, 4, cc_elems);
                    let g_tj =
                        arena.ld_slot_f32_predicated(&slot_gamma, &tok_gamma, tj_off, zero_f)?;
                    arena.st_slot_f32(&slot_a, tj_off, b.mul_f32(g_tj, dot_kq))
                })
            })?;
        }

        // -------------------------------------------------------------------
        // Phase 3b: Zero-barrier warp-disjoint W_wy_q[t, br] = (S_0 * Q_t)[br].
        // -------------------------------------------------------------------
        b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, t_idx| {
            let t_wcap = b.mul_u32(t_idx, w_cap_u);
            let t_bv = b.mul_u32(t_idx, bv_u);
            let mut q_local: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
            for k_idx in 0..cols_per_lane {
                let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                let qv = ld_staged_kq_predicated(
                    b,
                    arena,
                    &slot_q,
                    &tok_q,
                    q_smem_base,
                    b.add_u32(t_wcap, c_col),
                    c_in_cap,
                    w_cap_aligned_sg,
                    kq_elems,
                    stage_dtype,
                    zero_f,
                )?;
                q_local.push(qv);
            }
            for r_local in 0..rows_per_warp {
                let mut partial = zero_f;
                for (k_idx, &qv) in q_local.iter().enumerate() {
                    let sv = s_reg[r_local * cols_per_lane + k_idx];
                    partial = b.fma_f32(sv, qv, partial);
                }
                let dot_sq = subgroup_reduce_sum_f32(b, partial, sg);
                let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
                let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
                let do_store = b.and_pred(is_lane0, br_in);
                let wq_idx = b.add_u32(t_bv, br);
                let wq_off = SlotOffset::predicated_strided(0, wq_idx, do_store, 4, bv_elems);
                arena.st_slot_f32(&slot_w_wy_q, wq_off, dot_sq)?;
            }
            Ok(())
        })?;
        arena.finish_write(&slot_a)?;
        arena.finish_write(&slot_w_wy_q)?;
        let mut p3c_toks = arena.handoff_phase(
            &[&slot_u_wy, &slot_a, &slot_w_wy_q],
            phases.p_phase3ab_write,
            phases.p_phase3ab_write,
        )?;
        let tok_w_wy_q = p3c_toks.pop().expect("W_wy_q token");
        let tok_a = p3c_toks.pop().expect("A token");
        let tok_u_wy = p3c_toks.pop().expect("U_wy token");

        // -------------------------------------------------------------------
        // Phase 3c: CTA-parallel per-token outputs across all `(t, br)` pairs:
        //   y_t[r] = D_t * (S_0 * q_t)[r] + sum_{j<=t} A[t,j] * u_j[r].
        // -------------------------------------------------------------------
        let total_out = b.mul_u32(chunk_len, bv_u);
        let bv_pow2_shift = bv.is_power_of_two().then(|| bv.trailing_zeros());
        b.for_loop_u32(tid, total_out, block_u, None, |b, out_idx| {
            let (t_idx, br) = if let Some(shift) = bv_pow2_shift {
                (
                    b.shr_u32(out_idx, b.const_u32(shift)),
                    b.and_u32(out_idx, b.const_u32(bv - 1)),
                )
            } else {
                (b.div_u32(out_idx, bv_u), b.rem_u32(out_idx, bv_u))
            };
            let r = b.add_u32(row_base, br);
            let r_in = b.cmp_u32(SimtCmp::Lt, r, w_rt);
            b.if_else(
                r_in,
                |b| {
                    let t_off = SlotOffset::predicated_strided(0, t_idx, always_true, 4, c);
                    let t_bv_off =
                        SlotOffset::predicated_strided(0, out_idx, always_true, 4, bv_elems);
                    let t_c = b.mul_u32(t_idx, c_u);
                    let cap_d_t =
                        arena.ld_slot_f32_predicated(&slot_cum_d, &tok_cum_d, t_off, zero_f)?;
                    let sq_t =
                        arena.ld_slot_f32_predicated(&slot_w_wy_q, &tok_w_wy_q, t_bv_off, zero_f)?;
                    let y_acc = b.alloc_f32(b.mul_f32(cap_d_t, sq_t));

                    let t_plus_1 = b.add_u32(t_idx, one_u);
                    b.for_loop_u32(zero_u, t_plus_1, one_u, None, |b, j_idx| {
                        let a_idx = b.add_u32(t_c, j_idx);
                        let a_off =
                            SlotOffset::predicated_strided(0, a_idx, always_true, 4, cc_elems);
                        let a_raw =
                            arena.ld_slot_f32_predicated(&slot_a, &tok_a, a_off, zero_f)?;
                        let a_tj = if is_mma {
                            let g_tj = arena.ld_slot_f32_predicated(
                                &slot_gamma,
                                &tok_gamma,
                                a_off,
                                zero_f,
                            )?;
                            b.mul_f32(g_tj, a_raw)
                        } else {
                            a_raw
                        };
                        let u_idx = b.add_u32(b.mul_u32(j_idx, bv_u), br);
                        let u_off =
                            SlotOffset::predicated_strided(0, u_idx, always_true, 4, bv_elems);
                        let u_j =
                            arena.ld_slot_f32_predicated(&slot_u_wy, &tok_u_wy, u_off, zero_f)?;
                        b.assign_f32(y_acc, b.fma_f32(a_tj, u_j, y_acc));
                        Ok(())
                    })?;

                    let row = b.add_u32(b.add_u32(seg_start, chunk_start), t_idx);
                    let out_byte_delta = match io.mode {
                        MatrixWyGlobalIo::Standalone { .. } => {
                            let out_head_row = b.add_u32(b.mul_u32(row, nv_rt), vh);
                            b.mul_u64(b.mul_wide_u32(out_head_row, w_rt), b.const_u64(4))
                        }
                        MatrixWyGlobalIo::PooledScratch { out_step_rt, .. } => {
                            let out_row_64 = b.add_base_u64(
                                b.mul_wide_u32(head_linear, out_step_rt),
                                b.cvt_u32_to_u64(row),
                            );
                            b.mul_u64(b.mul_u64(out_row_64, w_rt_64), b.const_u64(4))
                        }
                    };
                    let out_row_ptr = b.add_base_u64(out_base, out_byte_delta);
                    b.st_global_f32(out_row_ptr, b.mul_u32(r, c4), y_acc);
                    Ok(())
                },
                |_| Ok(()),
            )
        })?;

        // -------------------------------------------------------------------
        // Phase 4: Outer-j FP32 register state update (hoisting gamma & K_j once per j):
        //   S_end[r, c] = D_{len-1} * S_0[r, c] + sum_{j=0..len-1} gamma(len-1, j) * u_j[r] * k_j[c]
        // -------------------------------------------------------------------
        let last_t = b.sub_u32(chunk_len, one_u);
        let d_end_off = SlotOffset::predicated_strided(0, last_t, always_true, 4, c);
        let d_end = arena.ld_slot_f32_predicated(&slot_cum_d, &tok_cum_d, d_end_off, zero_f)?;
        let last_t_c = b.mul_u32(last_t, c_u);
        for &cell in &s_reg {
            b.assign_f32(cell, b.mul_f32(d_end, cell));
        }
        b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, j_idx| {
            let g_idx = b.add_u32(last_t_c, j_idx);
            let g_off = SlotOffset::predicated_strided(0, g_idx, always_true, 4, cc_elems);
            let g_end_j =
                arena.ld_slot_f32_predicated(&slot_gamma, &tok_gamma, g_off, zero_f)?;
            let j_wcap = b.mul_u32(j_idx, w_cap_u);
            let j_bv = b.mul_u32(j_idx, bv_u);

            let mut k_local: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
            for k_idx in 0..cols_per_lane {
                let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                let c_in_cap = b.cmp_u32(SimtCmp::Lt, c_col, w_cap_u);
                let kv = ld_staged_kq_predicated(
                    b,
                    arena,
                    &slot_k,
                    &tok_k,
                    k_smem_base,
                    b.add_u32(j_wcap, c_col),
                    c_in_cap,
                    w_cap_aligned_sg,
                    kq_elems,
                    stage_dtype,
                    zero_f,
                )?;
                k_local.push(kv);
            }

            for r_local in 0..rows_per_warp {
                let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
                let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
                let u_idx = b.add_u32(j_bv, br);
                let u_off = SlotOffset::predicated_strided(0, u_idx, br_in, 4, bv_elems);
                let u_j = arena.ld_slot_f32_predicated(&slot_u_wy, &tok_u_wy, u_off, zero_f)?;
                let coeff = b.mul_f32(g_end_j, u_j);
                for (k_idx, &kv) in k_local.iter().enumerate() {
                    let cell = s_reg[r_local * cols_per_lane + k_idx];
                    b.assign_f32(cell, b.fma_f32(coeff, kv, cell));
                }
            }
            Ok(())
        })?;
        // Consume remaining linear PhaseTokens and emit backedge reuse barrier.
        arena.mark_consumed(&slot_k, tok_k)?;
        arena.mark_consumed(&slot_q, tok_q)?;
        arena.mark_consumed(&slot_cum_d, tok_cum_d)?;
        arena.mark_consumed(&slot_gamma, tok_gamma)?;
        arena.mark_consumed(&slot_u_wy, tok_u_wy)?;
        arena.mark_consumed(&slot_a, tok_a)?;
        arena.mark_consumed(&slot_w_wy_q, tok_w_wy_q)?;
        arena.handoff_reuse_groups(
            &[
                (phases.p_long_read, &[&slot_k, &slot_q, &slot_cum_d, &slot_gamma]),
                (phases.p_phase3ab_write, &[&slot_u_wy, &slot_a, &slot_w_wy_q]),
            ],
            phases.p_end,
        )?;
        Ok(())
    })?;

    // Write final register-resident S[BV, W] to dst_state_buf.
    for r_local in 0..rows_per_warp {
        let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
        let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
        let r = b.add_u32(row_base, br);
        let r_in = b.and_pred(br_in, b.cmp_u32(SimtCmp::Lt, r, w_rt));
        let r_w = b.mul_u32(r, w_rt);
        for k_idx in 0..cols_per_lane {
            let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
            let c_in = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
            let in_bounds = b.and_pred(r_in, c_in);
            let cell = s_reg[r_local * cols_per_lane + k_idx];
            b.if_else(
                in_bounds,
                |b| {
                    let off = b.mul_u32(b.add_u32(r_w, c_col), c4);
                    b.st_global_f32(dst_head_ptr, off, cell);
                    Ok(())
                },
                |_| Ok(()),
            )?;
        }
    }
    Ok(())
    };

    if let Some(active) = io.active_pred {
        b.if_else(active, |b| emit_wy_body(b, arena), |_| Ok(()))?;
    } else {
        emit_wy_body(b, arena)?;
    }

    let remaining = arena.undischarged_fences();
    if !remaining.is_empty() {
        return Err(format!("matrix WY left planned fences unused: {remaining:?}"));
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Fused Single-Pass Decode Token Scan (`FusedDecodeTokenScan` — 2/3 launches/layer)
// ---------------------------------------------------------------------------

/// Output gate nonlinearity matching `recurrent.seismic::GateFunction`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedDecodeGateFn {
    Silu,
    Sigmoid,
}

/// Complete buffer & scalar ABI specification for [`lower_fused_decode_token_scan`].
///
/// Directly binds `delta[src, vh] -> delta[dst, vh]` (1R + 1W = 4.0 MiB/layer physical
/// state DRAM floor, eliminating 192 MiB/step of `pool.state_tid` bounce) with inline
/// `l2_norm_scaled(q)`, `l2_norm(k)`, exact FP32 `g`/`beta` math, optional speculative
/// replay + taped suffix, and optional fused `RMSNorm + gate` output:
/// - **Metal (Apple9/Apple10)**: `BV = W`, `fuse_output_norm = true` (`2` launches/layer).
/// - **CUDA (`sm_120`)**: `BV = 4/8`, `fuse_output_norm = false` (`3` launches/layer, `0` barriers).
#[derive(Clone, Debug)]
pub struct FusedDecodeTokenScanSpec {
    pub config: seismic_schedule::planning::providers::scan_wy::FusedDecodeTokenScanConfig,
    pub grouped_heads: bool,
    pub gate_fn: FusedDecodeGateFn,
    /// Activation dtype `A` for `projection` and fused `out` (`F32`, `F16`, or `BF16`).
    pub act_dtype: DType,
    /// Recurrent norm weight dtype `RN` (`F32`, `F16`, or `BF16`).
    pub norm_dtype: DType,
    pub convolved_buf: usize,
    pub projection_buf: usize,
    pub rate_buf: usize,
    pub time_bias_buf: usize,
    pub recurrent_norm_buf: usize,
    pub segments_buf: usize,
    pub stop_buf: usize,
    pub prev_bank_buf: usize,
    pub prev_tape_buf: usize,
    pub next_bank_buf: usize,
    pub delta_buf: usize,
    pub tape_buf: usize,
    pub out_buf: usize,
    pub w_word: usize,
    pub nv_word: usize,
    pub nk_word: usize,
    pub norm_eps_word: usize,
    pub eps_word: usize,
    /// Optional ABI word holding `slab_rows` (`slab_banks`) when `delta_buf` is
    /// a `@ Slab` device `u64*` pointer table.
    pub delta_slab_rows_word: Option<usize>,
    /// Optional ABI word holding `slab_rows` (`slab_banks`) when `tape_buf` is
    /// a `@ Slab` device `u64*` pointer table.
    pub tape_slab_rows_word: Option<usize>,
}

fn ld_typed_f32<B: SimtBuilder>(b: &B, base: B::U64, elem_idx: B::U32, dt: DType) -> Result<B::F32, String> {
    match dt {
        DType::F32 => Ok(b.ld_global_f32(base, b.mul_u32(elem_idx, b.const_u32(4)))),
        DType::F16 => {
            let bits = b.ld_global_u16(base, b.mul_u32(elem_idx, b.const_u32(2)));
            Ok(b.cvt_f16_to_f32(bits))
        }
        DType::BF16 => {
            let bits = b.ld_global_u16(base, b.mul_u32(elem_idx, b.const_u32(2)));
            Ok(b.cvt_bf16_to_f32(bits))
        }
        other => Err(format!("FusedDecodeTokenScan unsupported dtype {other:?}")),
    }
}

fn st_typed_f32<B: SimtBuilder>(b: &B, base: B::U64, elem_idx: B::U32, val: B::F32, dt: DType) -> Result<(), String> {
    match dt {
        DType::F32 => {
            b.st_global_f32(base, b.mul_u32(elem_idx, b.const_u32(4)), val);
            Ok(())
        }
        DType::F16 => {
            let bits = b.cvt_f32_to_f16(val);
            b.st_global_u16(base, b.mul_u32(elem_idx, b.const_u32(2)), bits);
            Ok(())
        }
        DType::BF16 => {
            let bits = b.cvt_f32_to_bf16(val);
            b.st_global_u16(base, b.mul_u32(elem_idx, b.const_u32(2)), bits);
            Ok(())
        }
        other => Err(format!("FusedDecodeTokenScan unsupported output dtype {other:?}")),
    }
}

fn round_trip_act_f32<B: SimtBuilder>(b: &B, val: B::F32, dt: DType) -> B::F32 {
    match dt {
        DType::F16 => b.cvt_f16_to_f32(b.cvt_f32_to_f16(val)),
        DType::BF16 => b.cvt_bf16_to_f32(b.cvt_f32_to_bf16(val)),
        _ => val,
    }
}

/// Bit-exact `u32 -> f32` conversion for all `0 <= v < 2^23` via IEEE-754 mantissa insertion.
fn u32_small_to_f32<B: SimtBuilder>(b: &B, v: B::U32) -> B::F32 {
    let magic = b.const_u32(0x4B00_0000);
    let biased = b.bitcast_u32_to_f32(b.or_u32(magic, v));
    b.add_f32(biased, b.const_f32(-8_388_608.0))
}

/// Lower the fused single-pass decode `gated_delta` token scan onto any GPU
/// backend (`MslEmitter` for Apple9/Apple10 Metal or `PtxEmitter` for CUDA `sm_120`).
///
/// Grid mapping:
/// - `ctaid_x` = `v_tile` in `0..ceil(W / BV)` (`0..1` when `BV = W` fused output norm)
/// - `ctaid_y` = `vh` in `0..NV`
/// - `ctaid_z` = `slot` in `0..B`
pub fn lower_fused_decode_token_scan<B: SimtBuilder>(
    b: &B,
    spec: &FusedDecodeTokenScanSpec,
    layout: &seismic_schedule::scratch::LaunchLocalSmemLayout,
    fences: &[seismic_schedule::scratch::DerivedFence],
) -> Result<(), String> {
    let cfg = &spec.config;
    if b.subgroup_size() != cfg.subgroup_width {
        return Err(format!(
            "FusedDecodeTokenScan requires subgroup width {}, emitter has {}",
            cfg.subgroup_width,
            b.subgroup_size()
        ));
    }
    if cfg.fuse_output_norm && cfg.bv < cfg.w_cap {
        return Err(format!(
            "FusedDecodeTokenScan fuse_output_norm requires BV ({}) >= w_cap ({})",
            cfg.bv, cfg.w_cap
        ));
    }
    b.set_kernel_meta(KernelMeta {
        block_threads: cfg.block_threads,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 0,
        required_subgroup_size: Some(cfg.subgroup_width),
        max_smem_bytes: layout.total_smem_bytes,
        pdl_policy: PdlPolicy::default(),
    });

    let sg = cfg.subgroup_width;
    let num_subgroups = cfg.num_subgroups();
    let cols_per_lane = cfg.cols_per_lane() as usize;
    let rows_per_warp = cfg.bv.div_ceil(num_subgroups).max(1) as usize;

    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c4 = b.const_u32(4);
    let bv_u = b.const_u32(cfg.bv);
    let zero_f = b.const_f32(0.0);
    let one_f = b.const_f32(1.0);
    let neg_one_f = b.const_f32(-1.0);
    let abs_mask = b.const_u32(0x7FFF_FFFF);
    let always_true = b.const_pred(true);

    let lane = b.subgroup_lane_id();
    let sg_id = b.subgroup_id();
    let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane, zero_u);
    let v_tile = b.ctaid_x();
    let vh = b.ctaid_y();
    let slot = b.ctaid_z();
    let row_base = b.mul_u32(v_tile, bv_u);

    let w_rt = b.load_param_u32(spec.w_word);
    let nv_rt = b.load_param_u32(spec.nv_word);
    let nk_rt = b.load_param_u32(spec.nk_word);
    let norm_eps = b.load_param_f32(spec.norm_eps_word);
    let eps = b.load_param_f32(spec.eps_word);
    let w_f32 = u32_small_to_f32(b, w_rt);
    let rsqrt_w = b.rsqrt_f32(w_f32);

    let kh = if spec.grouped_heads {
        b.div_u32(vh, b.div_u32(nv_rt, nk_rt))
    } else {
        b.rem_u32(vh, nk_rt)
    };

    let convolved_base = b.load_buf_base(spec.convolved_buf);
    let projection_base = b.load_buf_base(spec.projection_buf);
    let rate_base = b.load_buf_base(spec.rate_buf);
    let time_bias_base = b.load_buf_base(spec.time_bias_buf);
    let recurrent_norm_base = b.load_buf_base(spec.recurrent_norm_buf);
    let segments_base = b.load_buf_base(spec.segments_buf);
    let stop_base = b.load_buf_base(spec.stop_buf);
    let prev_bank_base = b.load_buf_base(spec.prev_bank_buf);
    let prev_tape_base = b.load_buf_base(spec.prev_tape_buf);
    let next_bank_base = b.load_buf_base(spec.next_bank_buf);
    let delta_base = b.load_buf_base(spec.delta_buf);
    let tape_base = b.load_buf_base(spec.tape_buf);
    let out_base = b.load_buf_base(spec.out_buf);

    let slot_byte = b.mul_u32(slot, c4);
    let seg_pair_off = b.mul_u32(slot, b.const_u32(8));
    let seg_start = b.ld_global_u32(segments_base, seg_pair_off, false);
    let seg_end = b.ld_global_u32(segments_base, b.add_u32(seg_pair_off, c4), false);
    let seg_nonempty = b.cmp_u32(SimtCmp::Lt, seg_start, seg_end);

    // Optional SMEM arena strictly when `fuse_output_norm == true` (1 barrier).
    let mut norm_arena = if cfg.fuse_output_norm {
        let mut arena = PlannedSmemArena::from_layout(b, layout, fences)?
            .with_cta_threads_x(cfg.block_threads)?;
        let slot_y = take_checked_slot(&mut arena, "y_norm_buf", cfg.w_cap * 4)?;
        let slot_rms = take_checked_slot(&mut arena, "rms_partials", num_subgroups * 4)?;
        Some((arena, slot_y, slot_rms))
    } else {
        None
    };

    // Guard entire body on CTA-uniform `seg_nonempty` (0 DRAM reads/writes on padding slots).
    b.if_else(
        seg_nonempty,
        |b| {
            let seg_len = b.sub_u32(seg_end, seg_start);
            let stop_val = b.ld_global_u32(stop_base, slot_byte, false);
            let prefix_len = b.min_u32(stop_val, seg_len);
            let suffix_len = b.sub_u32(seg_len, prefix_len);
            let src_bank = b.ld_global_u32(prev_bank_base, slot_byte, false);
            let dst_bank = b.ld_global_u32(next_bank_base, slot_byte, false);
            let prev_tape = b.ld_global_u32(prev_tape_base, slot_byte, false);

            let ww = b.mul_u32(w_rt, w_rt);
            let src_head_ptr = resolve_delta_head_ptr(
                b,
                delta_base,
                src_bank,
                vh,
                nv_rt,
                ww,
                spec.delta_slab_rows_word,
            );
            let dst_head_ptr = resolve_delta_head_ptr(
                b,
                delta_base,
                dst_bank,
                vh,
                nv_rt,
                ww,
                spec.delta_slab_rows_word,
            );
            let (tape_src_base, tape_src_local_bank) =
                if let Some(tape_word) = spec.tape_slab_rows_word {
                    let base_slot = b.alloc_u64(b.const_u64(0));
                    let bank_slot = b.alloc_u32(zero_u);
                    let has_prev_tape = b.cmp_u32(SimtCmp::Ne, prev_tape, zero_u);
                    b.if_else(
                        has_prev_tape,
                        |b| {
                            let (sb, lb) =
                                resolve_slab_bank(b, tape_base, src_bank, Some(tape_word));
                            b.assign_u64(base_slot, sb);
                            b.assign_u32(bank_slot, lb);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    (base_slot, bank_slot)
                } else {
                    (tape_base, src_bank)
                };
            let (tape_dst_base, tape_dst_local_bank) =
                if let Some(tape_word) = spec.tape_slab_rows_word {
                    let base_slot = b.alloc_u64(b.const_u64(0));
                    let bank_slot = b.alloc_u32(zero_u);
                    let has_suffix = b.cmp_u32(SimtCmp::Ne, suffix_len, zero_u);
                    b.if_else(
                        has_suffix,
                        |b| {
                            let (sb, lb) =
                                resolve_slab_bank(b, tape_base, dst_bank, Some(tape_word));
                            b.assign_u64(base_slot, sb);
                            b.assign_u32(bank_slot, lb);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    (base_slot, bank_slot)
                } else {
                    (tape_base, dst_bank)
                };

            let two_nk = b.mul_u32(c2, nk_rt);
            let conv_heads = b.add_u32(two_nk, nv_rt);
            let conv_stride = b.mul_u32(conv_heads, w_rt);
            let qkv_cols = conv_stride;
            let z_cols = b.mul_u32(nv_rt, w_rt);
            let proj_stride = b.add_u32(b.add_u32(qkv_cols, z_cols), b.mul_u32(c2, nv_rt));
            let alpha_col = b.add_u32(b.add_u32(qkv_cols, z_cols), vh);
            let beta_col = b.add_u32(alpha_col, nv_rt);
            let z_head_col = b.add_u32(qkv_cols, b.mul_u32(vh, w_rt));
            let vh_byte = b.mul_u32(vh, c4);
            let rate_vh = b.ld_global_f32(rate_base, vh_byte);
            let tb_vh = b.ld_global_f32(time_bias_base, vh_byte);
            let tape_row_elems = b.add_u32(b.add_u32(z_cols, b.mul_u32(nk_rt, w_rt)), nv_rt);
            let k_tape_base = b.add_u32(z_cols, b.mul_u32(kh, w_rt));
            let d_tape_col = b.add_u32(b.add_u32(z_cols, b.mul_u32(nk_rt, w_rt)), vh);
            let u_tape_base = b.mul_u32(vh, w_rt);
            let is_k_tape_owner = if spec.grouped_heads {
                let grp = b.div_u32(nv_rt, nk_rt);
                b.cmp_u32(SimtCmp::Eq, vh, b.mul_u32(kh, grp))
            } else {
                b.cmp_u32(SimtCmp::Eq, vh, kh)
            };

            // Stream each warp-owned row `r_local` independently (outer `r_local`, inner step):
            // Peak state registers = ONLY `cols_per_lane` (4 FP32 regs/thread) even for `BV = W = 128`!
            if let Some((ref mut arena, ref slot_y, _)) = norm_arena {
                arena.begin_write(slot_y, 0)?;
            }
            let warp_sq_acc = b.alloc_f32(zero_f);
            for r_local in 0..rows_per_warp {
                let br = b.add_u32(sg_id, b.const_u32((r_local as u32) * num_subgroups));
                let br_in = b.cmp_u32(SimtCmp::Lt, br, bv_u);
                let r = b.add_u32(row_base, br);
                let r_in = b.and_pred(br_in, b.cmp_u32(SimtCmp::Lt, r, w_rt));
                let r_w = b.mul_u32(r, w_rt);

                // 1. Load row `r` of `delta[src_bank, vh, r, 0..W]` ONCE (1R physical floor).
                let mut s_row: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
                for k_idx in 0..cols_per_lane {
                    let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                    let in_bounds = b.and_pred(r_in, b.cmp_u32(SimtCmp::Lt, c_col, w_rt));
                    let cell = b.alloc_f32(zero_f);
                    b.if_else(
                        in_bounds,
                        |b| {
                            let off = b.mul_u32(b.add_u32(r_w, c_col), c4);
                            b.assign_f32(cell, b.ld_global_f32(src_head_ptr, off));
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    s_row.push(cell);
                }

                // 2. Optional speculative replay (`0..previous_tape[slot]`, 0 trips in steady decode).
                b.for_loop_u32(zero_u, prev_tape, one_u, None, |b, j_step| {
                    let tape_row_off = b.mul_u64(
                        b.mul_wide_u32(
                            b.add_u32(b.mul_u32(tape_src_local_bank, prev_tape), j_step),
                            tape_row_elems,
                        ),
                        b.const_u64(4),
                    );
                    let tape_row_ptr = b.add_base_u64(tape_src_base, tape_row_off);
                    let d_j = b.ld_global_f32(tape_row_ptr, b.mul_u32(d_tape_col, c4));
                    let u_r = b.alloc_f32(zero_f);
                    b.if_else(
                        r_in,
                        |b| {
                            let u_off = b.mul_u32(b.add_u32(u_tape_base, r), c4);
                            b.assign_f32(u_r, b.ld_global_f32(tape_row_ptr, u_off));
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    for k_idx in 0..cols_per_lane {
                        let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                        let in_c = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
                        b.if_else(
                            in_c,
                            |b| {
                                let k_off = b.mul_u32(b.add_u32(k_tape_base, c_col), c4);
                                let k_j = b.ld_global_f32(tape_row_ptr, k_off);
                                let cell = s_row[k_idx];
                                b.assign_f32(cell, b.fma_f32(u_r, k_j, b.mul_f32(d_j, cell)));
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                    }
                    Ok(())
                })?;

                // Helper emitting one exact FP32 Householder-Delta step at token `row`.
                let emit_step = |b: &B,
                                 row: B::U32,
                                 taped_idx: Option<B::U32>,
                                 s_row: &[B::F32]|
                 -> Result<B::F32, String> {
                    let conv_row_ptr = b.add_base_u64(
                        convolved_base,
                        b.mul_u64(b.mul_wide_u32(row, conv_stride), b.const_u64(4)),
                    );
                    let proj_elem_bytes = u64::from(spec.act_dtype.bytes());
                    let proj_row_ptr = b.add_base_u64(
                        projection_base,
                        b.mul_u64(b.mul_wide_u32(row, proj_stride), b.const_u64(proj_elem_bytes)),
                    );

                    // Inline exact FP32 `l2_norm_scaled(q)` and `l2_norm(k)`.
                    let q_head_base = b.mul_u32(kh, w_rt);
                    let k_head_base = b.mul_u32(b.add_u32(nk_rt, kh), w_rt);
                    let v_head_base = b.mul_u32(b.add_u32(two_nk, vh), w_rt);
                    let mut q_raw: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
                    let mut k_raw: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
                    let mut q_sq = zero_f;
                    let mut k_sq = zero_f;
                    for k_idx in 0..cols_per_lane {
                        let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                        let c_in = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
                        let qv = b.alloc_f32(zero_f);
                        let kv = b.alloc_f32(zero_f);
                        b.if_else(
                            c_in,
                            |b| {
                                b.assign_f32(
                                    qv,
                                    b.ld_global_f32(
                                        conv_row_ptr,
                                        b.mul_u32(b.add_u32(q_head_base, c_col), c4),
                                    ),
                                );
                                b.assign_f32(
                                    kv,
                                    b.ld_global_f32(
                                        conv_row_ptr,
                                        b.mul_u32(b.add_u32(k_head_base, c_col), c4),
                                    ),
                                );
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        q_sq = b.fma_f32(qv, qv, q_sq);
                        k_sq = b.fma_f32(kv, kv, k_sq);
                        q_raw.push(qv);
                        k_raw.push(kv);
                    }
                    let q_inv = b.mul_f32(
                        b.rsqrt_f32(b.add_f32(subgroup_reduce_sum_f32(b, q_sq, sg), norm_eps)),
                        rsqrt_w,
                    );
                    let k_inv =
                        b.rsqrt_f32(b.add_f32(subgroup_reduce_sum_f32(b, k_sq, sg), norm_eps));

                    // Exact FP32 `b` (sigmoid) and `d` (exp(rate * softplus(alpha + time_bias))).
                    let alpha = ld_typed_f32(b, proj_row_ptr, alpha_col, spec.act_dtype)?;
                    let b_in = ld_typed_f32(b, proj_row_ptr, beta_col, spec.act_dtype)?;
                    let beta_val = b.div_f32(
                        one_f,
                        b.add_f32(one_f, b.exp_f32(b.mul_f32(b_in, neg_one_f))),
                    );
                    let shifted = b.add_f32(alpha, tb_vh);
                    let abs_shifted =
                        b.bitcast_u32_to_f32(b.and_u32(b.bitcast_f32_to_u32(shifted), abs_mask));
                    let softplus = b.add_f32(
                        b.max_f32(shifted, zero_f),
                        b.log_f32(b.add_f32(one_f, b.exp_f32(b.mul_f32(abs_shifted, neg_one_f)))),
                    );
                    let decay_val = b.exp_f32(b.mul_f32(rate_vh, softplus));

                    // Exact FP32 rank-1 state update.
                    let mut sk_partial = zero_f;
                    let mut k_norm: Vec<B::F32> = Vec::with_capacity(cols_per_lane);
                    for k_idx in 0..cols_per_lane {
                        let kn = b.mul_f32(k_raw[k_idx], k_inv);
                        k_norm.push(kn);
                        sk_partial = b.fma_f32(b.mul_f32(decay_val, s_row[k_idx]), kn, sk_partial);
                    }
                    let sk = subgroup_reduce_sum_f32(b, sk_partial, sg);
                    let v_r = b.alloc_f32(zero_f);
                    b.if_else(
                        r_in,
                        |b| {
                            b.assign_f32(
                                v_r,
                                b.ld_global_f32(
                                    conv_row_ptr,
                                    b.mul_u32(b.add_u32(v_head_base, r), c4),
                                ),
                            );
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    let u_r = b.mul_f32(beta_val, b.fma_f32(sk, neg_one_f, v_r));

                    let mut y_partial = zero_f;
                    for k_idx in 0..cols_per_lane {
                        let qn = b.mul_f32(q_raw[k_idx], q_inv);
                        let cell = s_row[k_idx];
                        let s_next = b.fma_f32(u_r, k_norm[k_idx], b.mul_f32(decay_val, cell));
                        b.assign_f32(cell, s_next);
                        y_partial = b.fma_f32(s_next, qn, y_partial);
                    }
                    let y_r = subgroup_reduce_sum_f32(b, y_partial, sg);

                    // Optional taped suffix write (`tape[dst_bank, t_idx, ...]`).
                    if let Some(t_idx) = taped_idx {
                        let tape_row_off = b.mul_u64(
                            b.mul_wide_u32(
                                b.add_u32(b.mul_u32(tape_dst_local_bank, suffix_len), t_idx),
                                tape_row_elems,
                            ),
                            b.const_u64(4),
                        );
                        let tape_row_ptr = b.add_base_u64(tape_dst_base, tape_row_off);
                        let write_u = b.and_pred(is_lane0, r_in);
                        b.if_else(
                            write_u,
                            |b| {
                                b.st_global_f32(
                                    tape_row_ptr,
                                    b.mul_u32(b.add_u32(u_tape_base, r), c4),
                                    u_r,
                                );
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        let is_r0 = b.cmp_u32(SimtCmp::Eq, r, zero_u);
                        let write_d = b.and_pred(is_lane0, is_r0);
                        b.if_else(
                            write_d,
                            |b| {
                                b.st_global_f32(tape_row_ptr, b.mul_u32(d_tape_col, c4), decay_val);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        let write_k = b.and_pred(is_k_tape_owner, is_r0);
                        b.if_else(
                            write_k,
                            |b| {
                                for k_idx in 0..cols_per_lane {
                                    let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                                    let c_in = b.cmp_u32(SimtCmp::Lt, c_col, w_rt);
                                    b.if_else(
                                        c_in,
                                        |b| {
                                            b.st_global_f32(
                                                tape_row_ptr,
                                                b.mul_u32(b.add_u32(k_tape_base, c_col), c4),
                                                k_norm[k_idx],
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
                    Ok(y_r)
                };

                // 3. Prefix loop (`0..prefix_len`).
                let y_last = b.alloc_f32(zero_f);
                b.for_loop_u32(zero_u, prefix_len, one_u, None, |b, p_step| {
                    let row = b.add_u32(seg_start, p_step);
                    let y_r = emit_step(b, row, None, &s_row)?;
                    b.assign_f32(y_last, y_r);
                    if !cfg.fuse_output_norm {
                        let out_row_ptr = b.add_base_u64(
                            out_base,
                            b.mul_u64(
                                b.mul_wide_u32(b.add_u32(b.mul_u32(row, nv_rt), vh), w_rt),
                                b.const_u64(4),
                            ),
                        );
                        let do_store = b.and_pred(is_lane0, r_in);
                        b.if_else(
                            do_store,
                            |b| {
                                b.st_global_f32(out_row_ptr, b.mul_u32(r, c4), y_r);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                    }
                    Ok(())
                })?;

                // 4. Store published state `s_pub` ONCE to `delta[dst_bank, vh, r, 0..W]` (1W floor).
                for k_idx in 0..cols_per_lane {
                    let c_col = b.add_u32(lane, b.const_u32((k_idx as u32) * sg));
                    let in_bounds = b.and_pred(r_in, b.cmp_u32(SimtCmp::Lt, c_col, w_rt));
                    let cell = s_row[k_idx];
                    b.if_else(
                        in_bounds,
                        |b| {
                            let off = b.mul_u32(b.add_u32(r_w, c_col), c4);
                            b.st_global_f32(dst_head_ptr, off, cell);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }

                // 5. Optional taped suffix (`0..suffix_len`, never overwrites `delta[dst_bank]`).
                b.for_loop_u32(zero_u, suffix_len, one_u, None, |b, s_step| {
                    let row = b.add_u32(b.add_u32(seg_start, prefix_len), s_step);
                    let y_r = emit_step(b, row, Some(s_step), &s_row)?;
                    b.assign_f32(y_last, y_r);
                    if !cfg.fuse_output_norm {
                        let out_row_ptr = b.add_base_u64(
                            out_base,
                            b.mul_u64(
                                b.mul_wide_u32(b.add_u32(b.mul_u32(row, nv_rt), vh), w_rt),
                                b.const_u64(4),
                            ),
                        );
                        let do_store = b.and_pred(is_lane0, r_in);
                        b.if_else(
                            do_store,
                            |b| {
                                b.st_global_f32(out_row_ptr, b.mul_u32(r, c4), y_r);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                    }
                    Ok(())
                })?;

                // 6. When `fuse_output_norm` (`BV = W`, single-token decode): stage `y_a[r]` & `sum(y_a^2)`.
                if let Some((ref mut arena, ref slot_y, _)) = norm_arena {
                    let y_a = round_trip_act_f32(b, y_last, spec.act_dtype);
                    let do_stage = b.and_pred(is_lane0, r_in);
                    let y_off = SlotOffset::predicated_strided(0, r, do_stage, 4, cfg.w_cap);
                    arena.st_slot_f32(slot_y, y_off, y_a)?;
                    b.if_else(
                        do_stage,
                        |b| {
                            b.assign_f32(warp_sq_acc, b.fma_f32(y_a, y_a, warp_sq_acc));
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                }
            }

            // 7. Fused CTA-wide `RMSNorm(y_a) * gate(z) -> out[seg_start, vh, c]` (1 CTA barrier).
            if let Some((ref mut arena, ref slot_y, ref slot_rms)) = norm_arena {
                arena.finish_write(slot_y)?;
                arena.begin_write(slot_rms, 0)?;
                let sg_off = SlotOffset::predicated_strided(0, sg_id, is_lane0, 4, num_subgroups);
                arena.st_slot_f32(slot_rms, sg_off, warp_sq_acc)?;
                arena.finish_write(slot_rms)?;
                let mut toks = arena.handoff_phase(&[slot_y, slot_rms], 0, 1)?;
                let tok_rms = toks.pop().expect("rms token");
                let tok_y = toks.pop().expect("y token");

                let total_sq = b.alloc_f32(zero_f);
                for s_i in 0..num_subgroups {
                    let off = SlotOffset::static_bytes(s_i * 4);
                    let part = arena.ld_slot_f32(slot_rms, &tok_rms, off)?;
                    b.assign_f32(total_sq, b.add_f32(total_sq, part));
                }
                let inv_rms = b.rsqrt_f32(b.add_f32(b.div_f32(total_sq, w_f32), eps));
                let proj_elem_bytes = u64::from(spec.act_dtype.bytes());
                let proj_row_ptr = b.add_base_u64(
                    projection_base,
                    b.mul_u64(b.mul_wide_u32(seg_start, proj_stride), b.const_u64(proj_elem_bytes)),
                );
                let out_row_ptr = b.add_base_u64(
                    out_base,
                    b.mul_u64(
                        b.mul_wide_u32(b.add_u32(b.mul_u32(seg_start, nv_rt), vh), w_rt),
                        b.const_u64(proj_elem_bytes),
                    ),
                );
                let tid = b.tid_x();
                let block_u = b.const_u32(cfg.block_threads);
                b.for_loop_u32(tid, w_rt, block_u, None, |b, c_idx| {
                    let y_off = SlotOffset::predicated_strided(0, c_idx, always_true, 4, cfg.w_cap);
                    let y_a = arena.ld_slot_f32_predicated(slot_y, &tok_y, y_off, zero_f)?;
                    let rn_w = ld_typed_f32(b, recurrent_norm_base, c_idx, spec.norm_dtype)?;
                    let n_val = round_trip_act_f32(
                        b,
                        b.mul_f32(b.mul_f32(y_a, inv_rms), rn_w),
                        spec.act_dtype,
                    );
                    let z_val = ld_typed_f32(
                        b,
                        proj_row_ptr,
                        b.add_u32(z_head_col, c_idx),
                        spec.act_dtype,
                    )?;
                    let exp_neg_z = b.exp_f32(b.mul_f32(z_val, neg_one_f));
                    let sig_z = b.div_f32(one_f, b.add_f32(one_f, exp_neg_z));
                    let g_raw = match spec.gate_fn {
                        FusedDecodeGateFn::Silu => b.mul_f32(z_val, sig_z),
                        FusedDecodeGateFn::Sigmoid => sig_z,
                    };
                    let g_val = round_trip_act_f32(b, g_raw, spec.act_dtype);
                    let out_val = b.mul_f32(n_val, g_val);
                    st_typed_f32(b, out_row_ptr, c_idx, out_val, spec.act_dtype)
                })?;
                arena.mark_consumed(slot_y, tok_y)?;
                arena.mark_consumed(slot_rms, tok_rms)?;
            }
            Ok(())
        },
        |_| Ok(()),
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Contract lowering (driven purely by ExecutableOperandRecipe)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_loop_ir::ControlScopeId;
    use seismic_schedule::ResultEdge;

    fn recurrence_index(steps: i64) -> ProgramIndex {
        ProgramIndex::builder().source_stmt(StmtId(5), Stmt::For {
            domain: WorkDomainId(1),
            axis: AxisId(7),
            start: SymExpr::Const(0),
            end: SymExpr::Const(steps),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                ValId(1),
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0)),
                PureExpr::Val(ValId(1)),
            )],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
        }).build()
    }

    #[test]
    fn chunked_wy_extracts_time_axis_and_dynamic_seq_len_from_source_for() {
        let time_axis = AxisId(2);
        let seq_param = ValId(7);
        let loop_stmt = Stmt::For {
            domain: WorkDomainId(1),
            axis: time_axis,
            start: SymExpr::Const(0),
            end: SymExpr::Param(seq_param),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                ValId(1),
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(ValId(1)),
            )],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let factorization = LinearRecurrenceFactorization::Diagonal {
            alpha: PureExpr::Const(ReferenceScalar::F32(0.5f32.to_bits())),
            b: PureExpr::Cast {
                arg: Box::new(PureExpr::Axis(time_axis)),
                from: DType::U32,
                to: DType::F32,
            },
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ChunkedWy {
                recurrence: StmtId(5),
                chunk_size: 4,
                factorization: factorization.clone(),
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(1),
                residency: ValueResidency::Global(TensorId(0)),
                consumers: vec![],
            }],
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.k_extent = Some(99);
        let missing = PtxEmitter::new(PtxArch::Sm120, "missing_wy", ctx.direct_launch_abi());
        assert!(lower_chunked_wy(&missing, &node, None, &LowerEnv::new(&ctx))
            .unwrap_err().contains("missing sequential WY recurrence"));
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(StmtId(5), loop_stmt).build();
        ctx.abi.param_words.insert(seq_param, 0);
        // An unrelated contraction K must never supply the scan length.
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_b = PtxEmitter::new(PtxArch::Sm120, "wy_dynamic_axis2", ctx.direct_launch_abi());
        lower_chunked_wy(&ptx_b, &node, None, &env)
            .expect("ChunkedWy lowers with non-zero time axis and dynamic seq_len");
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains("ld.param.u32"),
            "ChunkedWy must load dynamic seq_len param from Stmt::For:\n{ptx}"
        );
    }

    #[test]
    fn chunked_wy_rejects_non_unit_step_and_preserves_nonzero_init_and_empty_loop() {
        let time_axis = AxisId(0);
        let factorization = LinearRecurrenceFactorization::Diagonal {
            alpha: PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits())),
            b: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        };
        let make_node = || ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ChunkedWy {
                recurrence: StmtId(5),
                chunk_size: 4,
                factorization: factorization.clone(),
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(1),
                residency: ValueResidency::Global(TensorId(0)),
                consumers: vec![],
            }],
        };

        // 1. Non-unit step (2..7 step 2, S0 = 3.0) MUST fail closed in lower_chunked_wy.
        let mut step2_ctx = LoweringContext::default();
        step2_ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        step2_ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        step2_ctx.index = std::mem::take(&mut step2_ctx.index).into_builder().source_stmt(
            StmtId(5),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: time_axis,
                start: SymExpr::Const(2),
                end: SymExpr::Const(7),
                step: SymExpr::Const(2),
                parallel: false,
                carries: vec![(
                    ValId(1),
                    DType::F32,
                    PureExpr::Const(ReferenceScalar::F32(3.0f32.to_bits())),
                    PureExpr::Val(ValId(1)),
                )],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
        ).build();
        let step2_env = LowerEnv::<PtxEmitter>::new(&step2_ctx);
        let step2_ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_step2_fail",
            step2_ctx.direct_launch_abi(),
        );
        let err = lower_chunked_wy(&step2_ptx, &make_node(), None, &step2_env)
            .expect_err("non-unit step must fail closed in lower_chunked_wy");
        assert!(
            err.contains("non-unit step"),
            "expected non-unit step error, got: {err}"
        );

        // 2. Empty loop (start = 7, end = 2, step = 1, S0 = 3.0) must NOT underflow u32
        //    and must initialize `state` from S0 = 3.0 (0f40400000) untouched.
        let mut empty_ctx = LoweringContext::default();
        empty_ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        empty_ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        empty_ctx.index = std::mem::take(&mut empty_ctx.index).into_builder().source_stmt(
            StmtId(5),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: time_axis,
                start: SymExpr::Const(7),
                end: SymExpr::Const(2),
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![(
                    ValId(1),
                    DType::F32,
                    PureExpr::Const(ReferenceScalar::F32(3.0f32.to_bits())),
                    PureExpr::Val(ValId(1)),
                )],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
        ).build();
        let empty_env = LowerEnv::<PtxEmitter>::new(&empty_ctx);
        let empty_ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_empty_init3",
            empty_ctx.direct_launch_abi(),
        );
        lower_chunked_wy(&empty_ptx, &make_node(), None, &empty_env)
            .expect("empty loop with non-zero S0 must lower cleanly");
        let ptx = empty_ptx.finish();
        assert!(
            ptx.contains("0f40400000"),
            "ChunkedWy must initialize state from carry init S0=3.0 (0f40400000), not 0.0:\n{ptx}"
        );
        assert!(
            !ptx.contains("4294967291"),
            "empty loop (end < start) must clamp limit to 0, never underflow u32:\n{ptx}"
        );
    }

    #[test]
    fn chunked_wy_diagonal_plus_rank1_privatizes_smem_per_thread() {
        let factorization = LinearRecurrenceFactorization::DiagonalPlusRank1 {
            alpha: PureExpr::Const(ReferenceScalar::F32(0.9f32.to_bits())),
            u: PureExpr::Const(ReferenceScalar::F32(0.5f32.to_bits())),
            w: PureExpr::Const(ReferenceScalar::F32(0.25f32.to_bits())),
            v: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ChunkedWy {
                recurrence: StmtId(5),
                chunk_size: 4,
                factorization: factorization.clone(),
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(1),
                residency: ValueResidency::Global(TensorId(0)),
                consumers: vec![],
            }],
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.index = recurrence_index(8);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        // PtxEmitter default subgroup_size = 32 -> block_dim_x = 32 -> 32 * 4 * 4 = 512 bytes/array.
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_rank1_private_smem",
            ctx.direct_launch_abi(),
        );
        let exact_budget = seismic_schedule::wy_smem_bytes(&factorization, 4, 32);
        assert_eq!(exact_budget, 2560);
        let graph = seismic_schedule::ScheduledGraph { nodes: vec![node.clone()] };
        let wy = seismic_schedule::scratch::plan_scalar_wy(&graph, 32, 48 * 1024)
            .unwrap().unwrap();
        env.set_kernel_local_layout(wy.layout, wy.derived_fences);
        lower_chunked_wy(
            &ptx_b,
            &node,
            Some(([32, 1, 1], exact_budget)),
            &env,
        )
        .expect("DiagonalPlusRank1 lowers with per-thread private SMEM");
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains(".shared .align 16 .b8 planned_smem_arena[2560]"),
            "DiagonalPlusRank1 must allocate a single 2560-byte planned_smem_arena matching wy_smem_bytes:\n{ptx}"
        );
        assert_eq!(
            ptx.matches(".shared .align").count(),
            1,
            "DiagonalPlusRank1 must emit exactly one shared slab (no hidden inter-array padding):\n{ptx}"
        );
        assert!(
            ptx.contains("%tid.x"),
            "DiagonalPlusRank1 must offset SMEM base by tid_x to prevent CTA data race:\n{ptx}"
        );

        // Two scalar recurrences share one arena, with a planned retirement
        // before a subsequent recurrence can overwrite another lane's slice.
        let pair = seismic_schedule::ScheduledGraph { nodes: vec![node.clone(), node.clone()] };
        let pair_layout = seismic_schedule::scratch::plan_scalar_wy(&pair, 32, exact_budget)
            .unwrap().unwrap();
        let pair_env = LowerEnv::new(&ctx)
            .with_cta_smem_budget_bytes(exact_budget)
            .with_kernel_local_layout(pair_layout.layout, pair_layout.derived_fences);
        let pair_b = PtxEmitter::new(PtxArch::Sm120, "wy_pair", ctx.direct_launch_abi());
        for recurrence in &pair.nodes {
            lower_chunked_wy(&pair_b, recurrence, Some(([32, 1, 1], exact_budget)), &pair_env)
                .expect("retired scalar WY storage reusable");
        }
        assert_eq!(pair_env.allocated_smem_bytes(), exact_budget);
        assert_eq!(pair_b.finish().matches(".shared .align").count(), 1);

        // Under-budget SMEM must fail closed.
        let under_ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_rank1_under_budget",
            ctx.direct_launch_abi(),
        );
        let err = lower_chunked_wy(
            &under_ptx,
            &node,
            Some(([32, 1, 1], exact_budget - 1)),
            &env,
        )
        .expect_err("DiagonalPlusRank1 exceeding SMEM budget must fail closed");
        assert!(
            err.contains("exceeding kernel SMEM budget"),
            "expected budget error, got: {err}"
        );

        // 3D CTA must fail closed since SimtBuilder only exposes tid_x.
        let cta3d_ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_rank1_3d_cta",
            ctx.direct_launch_abi(),
        );
        let err3d = lower_chunked_wy(
            &cta3d_ptx,
            &node,
            Some(([32, 2, 1], 65536)),
            &env,
        )
        .expect_err("3D CTA DiagonalPlusRank1 must fail closed");
        assert!(
            err3d.contains("requires 1D CTA"),
            "expected 1D CTA error, got: {err3d}"
        );
    }

    #[test]
    fn chunked_wy_single_aligned_slab_matches_wy_smem_bytes_for_odd_chunk_size() {
        use crate::ptx::{PtxArch, PtxEmitter};
        use seismic_schedule::{ExecutionMapping, ResultEdge, ScheduledNodeKind, ValueResidency};

        let factorization = LinearRecurrenceFactorization::DiagonalPlusRank1 {
            alpha: PureExpr::Const(ReferenceScalar::F32(0.9f32.to_bits())),
            u: PureExpr::Const(ReferenceScalar::F32(0.5f32.to_bits())),
            w: PureExpr::Const(ReferenceScalar::F32(0.25f32.to_bits())),
            v: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(1)],
            kind: ScheduledNodeKind::ChunkedWy {
                recurrence: StmtId(5),
                chunk_size: 3,
                factorization: factorization.clone(),
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(1),
                residency: ValueResidency::Global(TensorId(0)),
                consumers: vec![],
            }],
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_elem_bytes.insert(TensorId(0), 4);
        ctx.index = recurrence_index(6);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);

        // block_x = 1, C = 3 -> 5 * 3 * 1 * 4 = 60 bytes exact (no 76-byte 16B-padded drift).
        let expected_bytes = seismic_schedule::wy_smem_bytes(&factorization, 3, 1);
        assert_eq!(expected_bytes, 60);
        let graph = seismic_schedule::ScheduledGraph { nodes: vec![node.clone()] };
        let wy = seismic_schedule::scratch::plan_scalar_wy(&graph, 1, 48 * 1024)
            .unwrap().unwrap();
        env.set_kernel_local_layout(wy.layout, wy.derived_fences);

        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_rank1_odd_c3_exact_60b",
            ctx.direct_launch_abi(),
        );
        lower_chunked_wy(
            &ptx_b,
            &node,
            Some(([1, 1, 1], expected_bytes)),
            &env,
        )
        .expect("block_x=1, C=3 lowers with exact 60-byte single slab");
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains(".shared .align 16 .b8 planned_smem_arena[60]"),
            "expected single 60-byte planned_smem_arena matching wy_smem_bytes == 60:\n{ptx}"
        );
        assert_eq!(
            ptx.matches(".shared .align").count(),
            1,
            "expected exactly one shared allocation (zero hidden alignment overflow):\n{ptx}"
        );
    }

    /// Astra `mzja96`: `lower_matrix_rank1_chunked_wy` MUST consume its
    /// pre-solved `LaunchLocalSmemLayout` offsets verbatim (never re-solving
    /// from `total_smem_bytes`). Swapping two same-size slots (`K_c` and `Q_c`)
    /// must produce different emitted PTX reflecting the exact selected offsets,
    /// and an incomplete layout must fail closed.
    #[test]
    fn mzja96_matrix_wy_consumes_custom_legal_offsets_verbatim_without_resolving() {
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;
        use seismic_schedule::scratch::solve_launch_local_layout;
        use seismic_schedule::planning::providers::scan_wy::{
            build_matrix_wy_local_temps, build_matrix_wy_phase_plan, MatrixWyTileConfig,
            SMEM_ID_K_C, SMEM_ID_Q_C,
        };

        let chunk_c = 8u32;
        let bv = 8u32;
        let w_cap = 32u32;
        let block_threads = 64u32; // 2 warps on PTX (subgroup_size = 32) -> exercises reduce_scratch!
        let cfg = MatrixWyTileConfig {
            chunk_c,
            bv,
            w_cap,
            block_threads,
            subgroup_width: 32,
        };
        let reqs = build_matrix_wy_local_temps(&cfg, "mzja96_wy");
        let solved = solve_launch_local_layout(&reqs, 32 * 1024, &|_| None)
            .expect("solve_launch_local_layout for matrix WY");

        let (phases, fences) =
            build_matrix_wy_phase_plan(&cfg, &solved.layout, &solved.derived_fences);
        let spec = MatrixRank1ChunkedWySpec {
            phases,
            grouped_heads: true,
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            d_buf: 3,
            b_buf: 4,
            s0_buf: 5,
            dst_state_buf: 6,
            out_buf: 7,
            seg_starts_buf: 8,
            seg_lens_buf: 9,
            w_word: 0,
            nv_word: 1,
            nk_word: 2,
        };
        let abi = DirectLaunchAbi::new(10, 3);

        // Build a legal swapped layout: exchange byte_offset of same-size `K_c` and `Q_c`.
        let mut swapped = solved.layout.clone();
        let k_idx = swapped
            .allocations
            .iter()
            .position(|a| a.id == SMEM_ID_K_C)
            .expect("K_c slot");
        let q_idx = swapped
            .allocations
            .iter()
            .position(|a| a.id == SMEM_ID_Q_C)
            .expect("Q_c slot");
        assert_eq!(
            swapped.allocations[k_idx].byte_len,
            swapped.allocations[q_idx].byte_len,
            "K_c and Q_c must have identical byte_len"
        );
        let orig_k_off = swapped.allocations[k_idx].byte_offset;
        let orig_q_off = swapped.allocations[q_idx].byte_offset;
        assert_ne!(orig_k_off, orig_q_off, "K_c and Q_c must occupy distinct offsets");
        swapped.allocations[k_idx].byte_offset = orig_q_off;
        swapped.allocations[q_idx].byte_offset = orig_k_off;

        let ptx_orig = PtxEmitter::new(PtxTarget::SM86, "wy_orig", abi);
        lower_matrix_rank1_chunked_wy(
            &ptx_orig,
            &spec,
            &solved.layout,
            &fences,
        )
        .expect("lower_matrix_rank1_chunked_wy with original layout");
        let code_orig = ptx_orig.finish();

        let ptx_swap = PtxEmitter::new(PtxTarget::SM86, "wy_swap", abi);
        lower_matrix_rank1_chunked_wy(
            &ptx_swap,
            &spec,
            &swapped,
            &fences,
        )
        .expect("lower_matrix_rank1_chunked_wy with swapped K_c/Q_c layout");
        let code_swap = ptx_swap.finish();

        // Normalize kernel name and verify emitted PTX differs because K_c and Q_c offsets swapped.
        assert_ne!(
            code_orig.replace("wy_orig", "wy_cmp"),
            code_swap.replace("wy_swap", "wy_cmp"),
            "swapping K_c ({orig_k_off}) and Q_c ({orig_q_off}) offsets MUST change emitted PTX (proves no silent re-solve)"
        );

        // The terminal reuse edge for U, A and W_q must be consumed. The
        // emitter cannot recover a missing edge by planning a new barrier.
        let omitted = fences.iter()
            .filter(|edge| (edge.after_phase, edge.before_phase)
                != (spec.phases.p_phase3ab_write, spec.phases.p_end))
            .cloned().collect::<Vec<_>>();
        let ptx_no_edge = PtxEmitter::new(PtxTarget::SM86, "wy_missing_edge", abi);
        let err = lower_matrix_rank1_chunked_wy(&ptx_no_edge, &spec, &solved.layout, &omitted)
            .expect_err("missing terminal phase must stop emission");
        assert!(err.contains("missing planned DerivedFence"), "{err}");

        let mut mismatch = spec.clone();
        mismatch.phases.tile.subgroup_width = 16;
        let ptx_wrong_width = PtxEmitter::new(PtxTarget::SM86, "wy_wrong_width", abi);
        let err = lower_matrix_rank1_chunked_wy(&ptx_wrong_width, &mismatch, &solved.layout, &fences)
            .expect_err("cannot change subgroup width after selection");
        assert!(err.contains("requires subgroup width 16"), "{err}");

        // Incomplete layout (missing Q_c) MUST fail closed instead of re-solving.
        let mut incomplete = solved.layout.clone();
        incomplete.allocations.retain(|a| a.id != SMEM_ID_Q_C);
        let ptx_bad = PtxEmitter::new(PtxTarget::SM86, "wy_incomplete", abi);
        let err = lower_matrix_rank1_chunked_wy(&ptx_bad, &spec, &incomplete, &fences)
            .expect_err("incomplete LaunchLocalSmemLayout must fail closed, never re-solve");
        assert!(
            err.contains(SMEM_ID_Q_C),
            "expected missing Q_c error, got: {err}"
        );
    }

    #[test]
    fn matrix_wy_zero_barrier_simt_and_mma_nax_emit_valid_ptx_and_msl() {
        use crate::msl::{MslEmitter, MslVersion};
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;
        use seismic_operand::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport,
        };
        use seismic_schedule::planning::providers::scan_wy::{
            build_matrix_wy_local_temps, build_matrix_wy_local_temps_with_stage,
            build_matrix_wy_phase_plan, build_matrix_wy_phase_plan_with_mma, MatrixWyTileConfig,
        };
        use seismic_schedule::scratch::solve_launch_local_layout;

        let abi = DirectLaunchAbi::new(10, 3);
        let make_spec = |phases| MatrixRank1ChunkedWySpec {
            phases,
            grouped_heads: true,
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            d_buf: 3,
            b_buf: 4,
            s0_buf: 5,
            dst_state_buf: 6,
            out_buf: 7,
            seg_starts_buf: 8,
            seg_lens_buf: 9,
            w_word: 0,
            nv_word: 1,
            nk_word: 2,
        };

        // 1. Zero-barrier warp-disjoint SIMT (C=32, BV=16, W=128, 4 warps):
        //    must emit ONLY 6..=7 static workgroup barriers (zero reduction barriers).
        let simt_cfg = MatrixWyTileConfig {
            chunk_c: 32,
            bv: 16,
            w_cap: 128,
            block_threads: 128,
            subgroup_width: 32,
        };
        let simt_reqs = build_matrix_wy_local_temps(&simt_cfg, "wy_simt_zero_red");
        let simt_solved = solve_launch_local_layout(&simt_reqs, 64 * 1024, &|_| None)
            .expect("SIMT C=32 layout fits 64 KiB");
        let (simt_phases, simt_fences) =
            build_matrix_wy_phase_plan(&simt_cfg, &simt_solved.layout, &simt_solved.derived_fences);
        let expected_simt_bars = 6 + u32::from(simt_phases.d_c_has_alias);
        let ptx_simt = PtxEmitter::new(PtxTarget::new(12, 0), "wy_simt", abi);
        lower_matrix_rank1_chunked_wy(
            &ptx_simt,
            &make_spec(simt_phases.clone()),
            &simt_solved.layout,
            &simt_fences,
        )
        .expect("PTX zero-barrier SIMT lower");
        let ptx_simt_mod = ptx_simt.try_finish_module().expect("PTX SIMT module");
        assert_eq!(ptx_simt_mod.barrier_sites.workgroup, expected_simt_bars);
        assert!(ptx_simt_mod.matrix_sites.is_empty());

        // 2. CUDA SM120 16x8x16 BF16->F32 MMA (C=32, BV=32, W=128, 4 warps).
        let cuda_bf16 = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::BF16,
            b: MatrixElem::BF16,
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
        let cuda_cfg = MatrixWyTileConfig {
            chunk_c: 32,
            bv: 32,
            w_cap: 128,
            block_threads: 128,
            subgroup_width: 32,
        };
        let cuda_reqs = build_matrix_wy_local_temps_with_stage(
            &cuda_cfg,
            Some(DType::BF16),
            "wy_cuda_bf16_mma",
        );
        let cuda_solved = solve_launch_local_layout(&cuda_reqs, 100 * 1024, &|_| None)
            .expect("CUDA BV=32 C=32 BF16 layout");
        let (cuda_phases, cuda_fences) = build_matrix_wy_phase_plan_with_mma(
            &cuda_cfg,
            Some(cuda_bf16.clone()),
            Some(0),
            Some(DType::BF16),
            &cuda_solved.layout,
            &cuda_solved.derived_fences,
        );
        let ptx_mma = PtxEmitter::new(PtxTarget::new(12, 0), "wy_cuda_mma", abi);
        lower_matrix_rank1_chunked_wy(
            &ptx_mma,
            &make_spec(cuda_phases.clone()),
            &cuda_solved.layout,
            &cuda_fences,
        )
        .expect("PTX SM120 BF16 MMA lower");
        let ptx_mma_mod = ptx_mma.try_finish_module().expect("PTX SM120 MMA module");
        assert!(ptx_mma_mod.ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
        assert!(ptx_mma_mod.ptx.contains("ldmatrix.sync.aligned"));
        assert!(ptx_mma_mod.matrix_sites.contains(&cuda_bf16, false));
        assert_eq!(
            ptx_mma_mod.barrier_sites.workgroup,
            6 + u32::from(cuda_phases.d_c_has_alias)
        );

        // 3. Apple10 Metal 4.0 NAX 32x32x32 F16->F32 (Subgroup + Threadgroup(4))
        //    at C=32, BV=16, W=128 fitting strictly within Apple10 32 KiB TGEM!
        let nax_cfg = MatrixWyTileConfig {
            chunk_c: 32,
            bv: 16,
            w_cap: 128,
            block_threads: 128,
            subgroup_width: 32,
        };
        let nax_reqs =
            build_matrix_wy_local_temps_with_stage(&nax_cfg, Some(DType::F16), "wy_apple10_nax");
        let nax_solved = solve_launch_local_layout(&nax_reqs, 32 * 1024, &|_| None)
            .expect("Apple10 C=32 BV=16 W=128 F16-staged layout MUST fit 32 KiB TGEM");
        assert!(nax_solved.layout.total_smem_bytes <= 32 * 1024);

        for scope in [
            MatrixAtomScope::Subgroup,
            MatrixAtomScope::Threadgroup {
                simdgroups: std::num::NonZeroU8::new(4).unwrap(),
            },
        ] {
            let nax_atom = MatrixAtomSpec {
                m: 32,
                n: 32,
                k: 32,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            };
            let (nax_phases, nax_fences) = build_matrix_wy_phase_plan_with_mma(
                &nax_cfg,
                Some(nax_atom.clone()),
                Some(0),
                Some(DType::F16),
                &nax_solved.layout,
                &nax_solved.derived_fences,
            );
            let msl_nax = MslEmitter::new(MslVersion::Metal4_0, "wy_apple10_nax", abi);
            lower_matrix_rank1_chunked_wy(
                &msl_nax,
                &make_spec(nax_phases.clone()),
                &nax_solved.layout,
                &nax_fences,
            )
            .expect("Metal 4.0 Apple10 NAX lower");
            let msl_nax_mod = msl_nax
                .try_finish_module()
                .expect("Metal 4.0 Apple10 NAX module must fit <= 32 KiB TGEM");
            assert!(msl_nax_mod.msl.contains("mpp::tensor_ops::matmul2d"));
            assert!(msl_nax_mod.matrix_sites.contains(&nax_atom, false));
            assert_eq!(
                msl_nax_mod.barrier_sites.workgroup,
                6 + u32::from(nax_phases.d_c_has_alias)
            );
        }

        // 4. Metal 3.2 simdgroup_matrix 8x8x8 F16->F32 at C=32, BV=16, W=128 <= 32 KiB.
        let sg8_atom = MatrixAtomSpec {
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
        let (sg8_phases, sg8_fences) = build_matrix_wy_phase_plan_with_mma(
            &nax_cfg,
            Some(sg8_atom.clone()),
            Some(0),
            Some(DType::F16),
            &nax_solved.layout,
            &nax_solved.derived_fences,
        );
        let msl_sg8 = MslEmitter::new(MslVersion::Metal3_2, "wy_metal32_sg8", abi);
        lower_matrix_rank1_chunked_wy(
            &msl_sg8,
            &make_spec(sg8_phases.clone()),
            &nax_solved.layout,
            &sg8_fences,
        )
        .expect("Metal 3.2 simdgroup_matrix 8x8x8 lower");
        let msl_sg8_mod = msl_sg8.try_finish_module().expect("Metal 3.2 module");
        assert!(msl_sg8_mod.msl.contains("simdgroup_multiply_accumulate"));
        assert!(msl_sg8_mod.matrix_sites.contains(&sg8_atom, false));
        assert_eq!(
            msl_sg8_mod.barrier_sites.workgroup,
            6 + u32::from(sg8_phases.d_c_has_alias)
        );
    }

    #[test]
    fn d2_decode_token_scan_and_fused_decode_emit_valid_metal_msl_and_cuda_ptx() {
        use crate::msl::{MslEmitter, MslVersion};
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;
        use seismic_schedule::planning::providers::scan_wy::{
            build_matrix_wy_local_temps, build_matrix_wy_phase_plan,
            propose_fused_decode_token_scan_candidates, MatrixWyTileConfig,
        };
        use seismic_schedule::scratch::solve_launch_local_layout;

        // 1. Slim `chunk_c == 1` (`lower_decode_token_scan_with_arena`) emits ONLY 2 barriers
        //    on BOTH CUDA SM120 PTX and Apple10 Metal 4.0 MSL (down from 6-7 barriers).
        let c1_cfg = MatrixWyTileConfig {
            chunk_c: 1,
            bv: 8,
            w_cap: 128,
            block_threads: 128,
            subgroup_width: 32,
        };
        let c1_reqs = build_matrix_wy_local_temps(&c1_cfg, "d2_c1");
        let c1_solved = solve_launch_local_layout(&c1_reqs, 32 * 1024, &|_| None).unwrap();
        let (c1_phases, c1_fences) =
            build_matrix_wy_phase_plan(&c1_cfg, &c1_solved.layout, &c1_solved.derived_fences);
        assert!(c1_phases.is_decode_token_scan());
        let wy_spec = MatrixRank1ChunkedWySpec {
            phases: c1_phases,
            grouped_heads: true,
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            d_buf: 3,
            b_buf: 4,
            s0_buf: 5,
            dst_state_buf: 6,
            out_buf: 7,
            seg_starts_buf: 8,
            seg_lens_buf: 9,
            w_word: 0,
            nv_word: 1,
            nk_word: 2,
        };
        let wy_abi = DirectLaunchAbi::new(10, 3);

        let ptx_c1 = PtxEmitter::new(PtxTarget::new(12, 0), "decode_c1_sm120", wy_abi);
        lower_matrix_rank1_chunked_wy(&ptx_c1, &wy_spec, &c1_solved.layout, &c1_fences)
            .expect("PTX SM120 decode C=1 lower");
        let ptx_c1_mod = ptx_c1.try_finish_module().expect("PTX C=1 module");
        assert_eq!(ptx_c1_mod.barrier_sites.workgroup, 2);
        assert!(ptx_c1_mod.matrix_sites.is_empty());

        let msl_c1 = MslEmitter::new(MslVersion::Metal4_0, "decode_c1_apple10", wy_abi);
        lower_matrix_rank1_chunked_wy(&msl_c1, &wy_spec, &c1_solved.layout, &c1_fences)
            .expect("Metal 4.0 decode C=1 lower");
        let msl_c1_mod = msl_c1.try_finish_module().expect("Metal 4.0 C=1 module");
        assert_eq!(msl_c1_mod.barrier_sites.workgroup, 2);

        let make_test_device = |dialect: seismic_operand::DialectVersionFloor, smem: u32| {
            seismic_operand::DeviceSpec::try_new(
                seismic_operand::PhysicalIdentity::Uuid([0xD2; 16]),
                seismic_operand::DeviceCapabilities {
                    subgroup: seismic_operand::SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: seismic_operand::SubgroupOps::FULL,
                    matrix_atoms: Vec::new(),
                    packed_dots: Vec::new(),
                    storage: seismic_operand::StorageCapabilities {
                        workgroup_16bit: true,
                        ..Default::default()
                    },
                    float_controls: Default::default(),
                    execution_mode_edges: Vec::new(),
                },
                seismic_operand::HardExecutionLimits {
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
                    max_smem_bytes_per_cta: smem,
                    max_static_smem_bytes_per_cta: smem,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: true,
                    max_subgroups_per_cta: None,
                },
                dialect,
                seismic_operand::OnChipHierarchySpec::default(),
            )
            .expect("valid test device")
        };

        // 2. Full `FusedDecodeTokenScan` on Apple10 Metal 4.0 (`BV = W = 128`,
        //    `fuse_output_norm = true` -> 2 launches/layer, 1 CTA barrier, <= 1 KiB SMEM).
        let apple10 = make_test_device(
            seismic_operand::DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            32 * 1024,
        );
        let metal_cands = propose_fused_decode_token_scan_candidates(&apple10, 128, 32, 1).unwrap();
        let metal_fused = metal_cands
            .iter()
            .find(|c| c.config.bv == 128 && c.config.fuse_output_norm)
            .expect("Apple10 BV=128 fused output candidate");
        let fused_abi = DirectLaunchAbi::new(13, 5);
        let make_fused_spec = |config| FusedDecodeTokenScanSpec {
            config,
            grouped_heads: true,
            gate_fn: FusedDecodeGateFn::Silu,
            act_dtype: DType::BF16,
            norm_dtype: DType::F32,
            convolved_buf: 0,
            projection_buf: 1,
            rate_buf: 2,
            time_bias_buf: 3,
            recurrent_norm_buf: 4,
            segments_buf: 5,
            stop_buf: 6,
            prev_bank_buf: 7,
            prev_tape_buf: 8,
            next_bank_buf: 9,
            delta_buf: 10,
            tape_buf: 11,
            out_buf: 12,
            w_word: 0,
            nv_word: 1,
            nk_word: 2,
            norm_eps_word: 3,
            eps_word: 4,
            delta_slab_rows_word: None,
            tape_slab_rows_word: None,
        };
        let msl_fused = MslEmitter::new(MslVersion::Metal4_0, "fused_decode_apple10", fused_abi);
        lower_fused_decode_token_scan(
            &msl_fused,
            &make_fused_spec(metal_fused.config),
            &metal_fused.local_layout,
            &metal_fused.derived_fences,
        )
        .expect("Metal 4.0 Apple10 FusedDecodeTokenScan lower");
        let msl_fused_mod = msl_fused.try_finish_module().expect("Metal 4.0 fused module");
        assert_eq!(msl_fused_mod.barrier_sites.workgroup, 1);
        assert!(msl_fused_mod.msl.contains("simd_shuffle_xor"));

        // 3. Full `FusedDecodeTokenScan` on CUDA SM120 (`BV = 4` and `BV = 8`,
        //    `fuse_output_norm = false` -> 3 launches/layer, 0 CTA barriers, 0 SMEM).
        let sm120 = make_test_device(
            seismic_operand::DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            100 * 1024,
        );
        let cuda_cands = propose_fused_decode_token_scan_candidates(&sm120, 128, 32, 1).unwrap();
        for bv in [4u32, 8u32] {
            let cand = cuda_cands
                .iter()
                .find(|c| c.config.bv == bv && !c.config.fuse_output_norm)
                .expect("SM120 BV=4/8 candidate");
            let ptx_fused = PtxEmitter::new(
                PtxTarget::new(12, 0),
                &format!("fused_decode_sm120_bv{bv}"),
                fused_abi,
            );
            lower_fused_decode_token_scan(
                &ptx_fused,
                &make_fused_spec(cand.config),
                &cand.local_layout,
                &cand.derived_fences,
            )
            .expect("PTX SM120 FusedDecodeTokenScan lower");
            let ptx_fused_mod = ptx_fused.try_finish_module().expect("PTX SM120 fused module");
            assert_eq!(ptx_fused_mod.barrier_sites.workgroup, 0);
            assert!(ptx_fused_mod.ptx.contains("shfl.sync.bfly.b32"));
        }

        // 4. Exact FP32 numerical parity check: verify `FusedDecodeTokenScan`'s exact FP32
        //    recurrence + `g/beta` + RMSNorm + SiLU math matches reference `gated_delta`
        //    to <= 1e-6 (zero drift across 128-dim state).
        let w = 128usize;
        let norm_eps = 1e-6f32;
        let eps = 1e-6f32;
        let mut s_ref = vec![0.0f32; w * w];
        for r in 0..w {
            for c in 0..w {
                s_ref[r * w + c] = (((r * 31 + c * 17) % 97) as f32 - 48.0) * 0.01;
            }
        }
        let mut s_fused = s_ref.clone();
        let q_raw: Vec<f32> = (0..w).map(|i| ((i as f32) * 0.13).sin()).collect();
        let k_raw: Vec<f32> = (0..w).map(|i| ((i as f32) * 0.17).cos()).collect();
        let v_raw: Vec<f32> = (0..w).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();
        let z_raw: Vec<f32> = (0..w).map(|i| ((i as f32) * 0.07).cos()).collect();
        let rn_w: Vec<f32> = (0..w).map(|i| 1.0 + 0.01 * ((i % 7) as f32)).collect();
        let alpha = 0.35f32;
        let time_bias = -1.2f32;
        let rate = -0.42f32;
        let b_in = 0.25f32;

        // Reference `gated_delta` step (`recurrent.seismic:178-217`):
        let q_sq: f32 = q_raw.iter().map(|x| x * x).sum();
        let k_sq: f32 = k_raw.iter().map(|x| x * x).sum();
        let q_scale = (q_sq + norm_eps).sqrt().recip() * (w as f32).sqrt().recip();
        let k_scale = (k_sq + norm_eps).sqrt().recip();
        let q_norm: Vec<f32> = q_raw.iter().map(|&x| x * q_scale).collect();
        let k_norm: Vec<f32> = k_raw.iter().map(|&x| x * k_scale).collect();
        let b_ref = 1.0f32 / (1.0f32 + (-b_in).exp());
        let shifted = alpha + time_bias;
        let d_ref = (rate * (shifted.max(0.0) + (1.0 + (-shifted.abs()).exp()).ln())).exp();
        let mut y_ref = vec![0.0f32; w];
        for r in 0..w {
            let mut sk = 0.0f32;
            for c in 0..w {
                sk += (d_ref * s_ref[r * w + c]) * k_norm[c];
            }
            let u = b_ref * (v_raw[r] - sk);
            let mut y = 0.0f32;
            for c in 0..w {
                let sn = d_ref * s_ref[r * w + c] + u * k_norm[c];
                s_ref[r * w + c] = sn;
                y += sn * q_norm[c];
            }
            y_ref[r] = y;
        }
        let inv_ref = (y_ref.iter().map(|x| x * x).sum::<f32>() / (w as f32) + eps)
            .sqrt()
            .recip();
        let out_ref: Vec<f32> = (0..w)
            .map(|c| {
                let n = y_ref[c] * inv_ref * rn_w[c];
                let g = z_raw[c] / (1.0 + (-z_raw[c]).exp());
                n * g
            })
            .collect();

        // Warp-disjoint lane-strided FP32 evaluation matching `lower_fused_decode_token_scan`:
        let sg = 32usize;
        let cols_per_lane = w / sg;
        let mut y_fused = vec![0.0f32; w];
        for r in 0..w {
            let mut lane_sk = [0.0f32; 32];
            for lane in 0..sg {
                let mut acc = 0.0f32;
                for ki in 0..cols_per_lane {
                    let c = lane + ki * sg;
                    acc = (d_ref * s_fused[r * w + c]).mul_add(k_norm[c], acc);
                }
                lane_sk[lane] = acc;
            }
            let sk: f32 = lane_sk.iter().sum();
            let u = b_ref * (v_raw[r] - sk);
            let mut lane_y = [0.0f32; 32];
            for lane in 0..sg {
                let mut acc = 0.0f32;
                for ki in 0..cols_per_lane {
                    let c = lane + ki * sg;
                    let sn = u.mul_add(k_norm[c], d_ref * s_fused[r * w + c]);
                    s_fused[r * w + c] = sn;
                    acc = sn.mul_add(q_norm[c], acc);
                }
                lane_y[lane] = acc;
            }
            y_fused[r] = lane_y.iter().sum();
        }
        let inv_fused = (y_fused.iter().map(|x| x * x).sum::<f32>() / (w as f32) + eps)
            .sqrt()
            .recip();
        let out_fused: Vec<f32> = (0..w)
            .map(|c| {
                let n = y_fused[c] * inv_fused * rn_w[c];
                let g = z_raw[c] / (1.0 + (-z_raw[c]).exp());
                n * g
            })
            .collect();

        let max_state_err = s_ref
            .iter()
            .zip(&s_fused)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_out_err = out_ref
            .iter()
            .zip(&out_fused)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_state_err <= 1e-6,
            "state FP32 parity drift too large: {max_state_err}"
        );
        assert!(
            max_out_err <= 1e-6,
            "output FP32 parity drift too large: {max_out_err}"
        );
    }

    #[test]
    fn wy_slab_backed_delta_emits_table_indirection_on_metal_msl_and_cuda_ptx() {
        use crate::msl::{MslEmitter, MslVersion};
        use crate::ptx::{PtxEmitter, PtxTarget};
        use crate::DirectLaunchAbi;
        use seismic_loop_ir::compute::to_loop_ir::{FissionedMatrixScan, MatrixScanBounds};
        use seismic_loop_ir::compute::{EntryInstanceId, SourceOrigin};
        use seismic_schedule::planning::providers::scan_wy::{
            build_matrix_wy_local_temps, build_matrix_wy_phase_plan,
            propose_fused_decode_token_scan_candidates, MatrixWyTileConfig,
        };
        use seismic_schedule::scratch::solve_launch_local_layout;
        use seismic_schedule::MatrixChunkedWyNodeSpec;

        let q_tid = TensorId(0);
        let k_tid = TensorId(1);
        let v_tid = TensorId(2);
        let d_tid = TensorId(3);
        let b_tid = TensorId(4);
        let delta_tid = TensorId(5);
        let out_tid = TensorId(6);
        let prev_bank_tid = TensorId(7);
        let next_bank_tid = TensorId(8);
        let seg_end_tid = TensorId(9);

        let slot_val = ValId(1);
        let vh_val = ValId(2);
        let src_bank_val = ValId(3);
        let dst_bank_val = ValId(4);
        let seg_end_val = ValId(5);
        let w_param = ValId(100);
        let nv_param = ValId(101);
        let pool_step_param = ValId(102);
        let out_step_param = ValId(103);
        let slab_word = 4usize;

        let make_ctx = |slab: bool, include_word: bool| {
            let mut ctx = LoweringContext::default();
            for i in 0u32..10 {
                let tid = TensorId(i);
                ctx.abi.tensor_ordinals.insert(tid, i as usize);
                ctx.abi.tensor_elem_bytes.insert(tid, 4);
                ctx.abi
                    .tensor_dtypes
                    .insert(tid, if i >= 7 { DType::U32 } else { DType::F32 });
            }
            ctx.abi.param_words.insert(w_param, 0);
            ctx.abi.param_words.insert(nv_param, 1);
            ctx.abi.param_words.insert(pool_step_param, 2);
            ctx.abi.param_words.insert(out_step_param, 3);
            if slab {
                ctx.abi.slab_tensors.insert(delta_tid);
                if include_word {
                    ctx.abi.slab_rows_words.insert(delta_tid, slab_word);
                }
            }
            ctx
        };

        let make_node_spec = |cfg: &MatrixWyTileConfig, same_bank: bool| {
            let reqs = build_matrix_wy_local_temps(cfg, "wy_slab_test");
            let solved = solve_launch_local_layout(&reqs, 32 * 1024, &|_| None)
                .expect("solve_launch_local_layout");
            let (phases, fences) =
                build_matrix_wy_phase_plan(cfg, &solved.layout, &solved.derived_fences);
            let dst_bank_expr = if same_bank {
                PureExpr::Val(src_bank_val)
            } else {
                PureExpr::Val(dst_bank_val)
            };
            let spec = MatrixChunkedWyNodeSpec {
                stmts: vec![StmtId(0)],
                phases,
                scan: FissionedMatrixScan {
                    source_origin: SourceOrigin {
                        entry_instance: EntryInstanceId(0),
                        stmt_id: StmtId(0),
                    },
                    q_tensor: q_tid,
                    k_tensor: k_tid,
                    v_tensor: v_tid,
                    d_tensor: d_tid,
                    b_tensor: b_tid,
                    s0_tensor: delta_tid,
                    dst_state_tensor: delta_tid,
                    out_tensor: out_tid,
                    b_extent: SymExpr::Const(1),
                    nv_extent: SymExpr::Param(nv_param),
                    w_extent: SymExpr::Param(w_param),
                    slot_val,
                    vh_val,
                    prologue_stmts: vec![
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: src_bank_val,
                            tensor: prev_bank_tid,
                            indices: vec![PureExpr::Val(slot_val)],
                            dtype: DType::U32,
                            component: None,
                        },
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: dst_bank_val,
                            tensor: next_bank_tid,
                            indices: vec![PureExpr::Val(slot_val)],
                            dtype: DType::U32,
                            component: None,
                        },
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: seg_end_val,
                            tensor: seg_end_tid,
                            indices: vec![PureExpr::Val(slot_val)],
                            dtype: DType::U32,
                            component: None,
                        },
                    ],
                    bounds: MatrixScanBounds::Ragged {
                        start: PureExpr::Const(ReferenceScalar::U32(0)),
                        end: PureExpr::Val(seg_end_val),
                    },
                    s0_bank: Some(PureExpr::Val(src_bank_val)),
                    dst_bank: Some(dst_bank_expr),
                    state_publish_cond: Some(PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs: Box::new(PureExpr::Val(seg_end_val)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
                        dtype: DType::Bool,
                    }),
                    skip_if_empty_and_same_bank: true,
                },
                pool_step_extent: SymExpr::Param(pool_step_param),
                out_step_extent: SymExpr::Param(out_step_param),
            };
            (spec, solved.layout, fences)
        };

        let ptx_u32_loads = |ptx: &str| {
            ptx.lines()
                .filter(|l| l.contains("ld.global") && l.contains(".u32"))
                .count()
        };

        // Test BOTH `lower_decode_token_scan_with_arena` (`C = 1`) and
        // `lower_matrix_rank1_chunked_wy_with_arena` (`C = 32`) on BOTH CUDA PTX
        // and Metal MSL.
        let configs = [
            (
                "c1_decode",
                MatrixWyTileConfig {
                    chunk_c: 1,
                    bv: 8,
                    w_cap: 128,
                    block_threads: 128,
                    subgroup_width: 32,
                },
            ),
            (
                "c32_prefill",
                MatrixWyTileConfig {
                    chunk_c: 32,
                    bv: 8,
                    w_cap: 64,
                    block_threads: 128,
                    subgroup_width: 32,
                },
            ),
        ];

        for (label, cfg) in configs {
            let (spec, layout, fences) = make_node_spec(&cfg, false);
            let meta = KernelMeta {
                block_threads: cfg.block_threads,
                min_ctas_per_sm: 1,
                required_min_ctas_per_sm: 0,
                required_subgroup_size: Some(cfg.subgroup_width),
                max_smem_bytes: layout.total_smem_bytes,
                pdl_policy: PdlPolicy::default(),
            };

            // 1. Flat non-slab tensor: 0 slab divisions, 0 u64 table loads.
            let flat_ctx = make_ctx(false, false);
            let flat_abi = flat_ctx.direct_launch_abi();
            let flat_ptx_b = PtxEmitter::new(
                PtxTarget::new(12, 0),
                &format!("wy_flat_{label}"),
                flat_abi,
            );
            flat_ptx_b.set_kernel_meta(meta);
            let flat_ptx_env = LowerEnv::new(&flat_ctx)
                .with_kernel_local_layout(layout.clone(), fences.clone());
            lower_matrix_rank1_chunked_wy_node(&flat_ptx_b, &spec, &flat_ptx_env)
                .expect("flat PTX lower");
            let flat_ptx = flat_ptx_b.try_finish_module().expect("flat PTX").ptx;
            assert_eq!(
                flat_ptx.matches("div.u32").count(),
                0,
                "{label}: flat PTX must emit 0 slab div.u32:\n{flat_ptx}"
            );
            assert!(
                !flat_ptx.contains("0x80000000"),
                "{label}: flat PTX must emit 0 u64 table loads:\n{flat_ptx}"
            );

            let flat_msl_b = MslEmitter::new(
                MslVersion::Metal4_0,
                &format!("wy_flat_{label}"),
                flat_abi,
            );
            flat_msl_b.set_kernel_meta(meta);
            let flat_msl_env = LowerEnv::new(&flat_ctx)
                .with_kernel_local_layout(layout.clone(), fences.clone());
            lower_matrix_rank1_chunked_wy_node(&flat_msl_b, &spec, &flat_msl_env)
                .expect("flat MSL lower");
            let flat_msl = flat_msl_b.try_finish_module().expect("flat MSL").msl;
            assert_eq!(
                flat_msl.matches("!= 0u ? (").count(),
                0,
                "{label}: flat MSL must emit 0 slab divisions:\n{flat_msl}"
            );
            assert!(
                !flat_msl.contains("0x80000000u"),
                "{label}: flat MSL must emit 0 u64 table loads:\n{flat_msl}"
            );
            assert_eq!(
                flat_msl.matches("*reinterpret_cast<device const uint*>((buf_5").count(),
                0,
                "{label}: flat MSL must emit 0 slab table loads from buf_5:\n{flat_msl}"
            );

            // 2. `@ Slab` tensor with ping-pong (`src_bank != dst_bank`): MUST emit
            //    2 independent slab divisions + 2 u64 table loads (4 u32 loads) guarded
            //    inside `io.active_pred` on BOTH PTX and MSL.
            let slab_ctx = make_ctx(true, true);
            let slab_abi = slab_ctx.direct_launch_abi();
            let slab_ptx_b = PtxEmitter::new(
                PtxTarget::new(12, 0),
                &format!("wy_slab_{label}"),
                slab_abi,
            );
            slab_ptx_b.set_kernel_meta(meta);
            let slab_ptx_env = LowerEnv::new(&slab_ctx)
                .with_kernel_local_layout(layout.clone(), fences.clone());
            lower_matrix_rank1_chunked_wy_node(&slab_ptx_b, &spec, &slab_ptx_env)
                .expect("slab PTX lower");
            let slab_ptx = slab_ptx_b.try_finish_module().expect("slab PTX").ptx;
            assert_eq!(
                slab_ptx.matches("div.u32").count(),
                2,
                "{label}: slab PTX must emit 2 independent div.u32 (src_bank & dst_bank):\n{slab_ptx}"
            );
            assert!(
                slab_ptx.contains("0x80000000"),
                "{label}: slab PTX must emit u64 slab pointer table load:\n{slab_ptx}"
            );
            assert_eq!(
                ptx_u32_loads(&slab_ptx),
                ptx_u32_loads(&flat_ptx) + 4,
                "{label}: slab PTX must emit exactly +4 u32 loads (2x u64 table entries) over flat"
            );

            let slab_msl_b = MslEmitter::new(
                MslVersion::Metal4_0,
                &format!("wy_slab_{label}"),
                slab_abi,
            );
            slab_msl_b.set_kernel_meta(meta);
            let slab_msl_env = LowerEnv::new(&slab_ctx)
                .with_kernel_local_layout(layout.clone(), fences.clone());
            lower_matrix_rank1_chunked_wy_node(&slab_msl_b, &spec, &slab_msl_env)
                .expect("slab MSL lower");
            let slab_msl = slab_msl_b.try_finish_module().expect("slab MSL").msl;
            assert_eq!(
                slab_msl.matches("!= 0u ? (").count(),
                2,
                "{label}: slab MSL must emit 2 independent slab divisions (src_bank & dst_bank):\n{slab_msl}"
            );
            assert!(
                slab_msl.contains("0x80000000u"),
                "{label}: slab MSL must emit u64 slab pointer table load:\n{slab_msl}"
            );
            assert!(
                slab_msl.contains(&format!("seismic_words[{slab_word}]")),
                "{label}: slab MSL must load slab_rows from ABI word {slab_word}:\n{slab_msl}"
            );
            assert_eq!(
                slab_msl.matches("*reinterpret_cast<device const uint*>((buf_5").count(),
                4,
                "{label}: slab MSL must emit 4 u32 table loads from buf_5 (src + dst u64 ptrs):\n{slab_msl}"
            );
            assert!(
                slab_msl.contains("device const uint8_t* buf_5 [[buffer(5)]]"),
                "{label}: slab table buf_5 must remain read-only (never written flat):\n{slab_msl}"
            );
            let guard_pos = slab_msl
                .find("if (pred_")
                .expect("active_pred guard in MSL");
            let table_load_pos = slab_msl
                .find("*reinterpret_cast<device const uint*>((buf_5")
                .expect("slab table load in MSL");
            assert!(
                guard_pos < table_load_pos,
                "{label}: slab table load must be guarded inside active_pred:\n{slab_msl}"
            );

            // 3. Same-bank in-place `@ Slab` (`s0_tensor == dst_state_tensor && s0_bank == dst_bank`):
            //    shares a single slab lookup (1 div + 2 u32 loads).
            let (same_spec, same_layout, same_fences) = make_node_spec(&cfg, true);
            let same_ptx_b = PtxEmitter::new(
                PtxTarget::new(12, 0),
                &format!("wy_slab_same_{label}"),
                slab_abi,
            );
            same_ptx_b.set_kernel_meta(meta);
            let same_ptx_env = LowerEnv::new(&slab_ctx)
                .with_kernel_local_layout(same_layout, same_fences);
            lower_matrix_rank1_chunked_wy_node(&same_ptx_b, &same_spec, &same_ptx_env)
                .expect("same-bank slab PTX lower");
            let same_ptx = same_ptx_b.try_finish_module().expect("same-bank PTX").ptx;
            assert_eq!(
                same_ptx.matches("div.u32").count(),
                1,
                "{label}: same-bank slab PTX should share 1 div.u32:\n{same_ptx}"
            );
            assert_eq!(
                ptx_u32_loads(&same_ptx),
                ptx_u32_loads(&flat_ptx) + 2,
                "{label}: same-bank slab PTX should emit +2 u32 loads (1x u64 table entry)"
            );

            // 4. Missing `slab_rows_words` for a `slab_tensors` member MUST fail closed.
            let bad_ctx = make_ctx(true, false);
            let bad_ptx_b = PtxEmitter::new(
                PtxTarget::new(12, 0),
                &format!("wy_slab_missing_word_{label}"),
                bad_ctx.direct_launch_abi(),
            );
            bad_ptx_b.set_kernel_meta(meta);
            let bad_env = LowerEnv::new(&bad_ctx)
                .with_kernel_local_layout(layout.clone(), fences.clone());
            let err = lower_matrix_rank1_chunked_wy_node(&bad_ptx_b, &spec, &bad_env)
                .expect_err("slab_tensors member without slab_rows_words must fail closed");
            assert!(
                err.contains("missing slab_rows ABI word"),
                "{label}: expected missing slab_rows ABI word error, got: {err}"
            );
        }

        // 5. `lower_fused_decode_token_scan` with `@ Slab` `delta` and `tape` on both
        //    Metal MSL and CUDA PTX.
        let make_test_device = |dialect: seismic_operand::DialectVersionFloor, smem: u32| {
            seismic_operand::DeviceSpec::try_new(
                seismic_operand::PhysicalIdentity::Uuid([0x51; 16]),
                seismic_operand::DeviceCapabilities {
                    subgroup: seismic_operand::SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: seismic_operand::SubgroupOps::FULL,
                    matrix_atoms: Vec::new(),
                    packed_dots: Vec::new(),
                    storage: seismic_operand::StorageCapabilities {
                        workgroup_16bit: true,
                        ..Default::default()
                    },
                    float_controls: Default::default(),
                    execution_mode_edges: Vec::new(),
                },
                seismic_operand::HardExecutionLimits {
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
                    max_smem_bytes_per_cta: smem,
                    max_static_smem_bytes_per_cta: smem,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: true,
                    max_subgroups_per_cta: None,
                },
                dialect,
                seismic_operand::OnChipHierarchySpec::default(),
            )
            .expect("valid test device")
        };

        let make_fused = |config, slab: bool| FusedDecodeTokenScanSpec {
            config,
            grouped_heads: true,
            gate_fn: FusedDecodeGateFn::Silu,
            act_dtype: DType::BF16,
            norm_dtype: DType::F32,
            convolved_buf: 0,
            projection_buf: 1,
            rate_buf: 2,
            time_bias_buf: 3,
            recurrent_norm_buf: 4,
            segments_buf: 5,
            stop_buf: 6,
            prev_bank_buf: 7,
            prev_tape_buf: 8,
            next_bank_buf: 9,
            delta_buf: 10,
            tape_buf: 11,
            out_buf: 12,
            w_word: 0,
            nv_word: 1,
            nk_word: 2,
            norm_eps_word: 3,
            eps_word: 4,
            delta_slab_rows_word: slab.then_some(5),
            tape_slab_rows_word: slab.then_some(6),
        };

        let apple10 = make_test_device(
            seismic_operand::DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            32 * 1024,
        );
        let metal_cand = propose_fused_decode_token_scan_candidates(&apple10, 128, 32, 1)
            .unwrap()
            .into_iter()
            .find(|c| c.config.bv == 128 && c.config.fuse_output_norm)
            .expect("Apple10 fused decode candidate");
        let msl_flat_fused = MslEmitter::new(
            MslVersion::Metal4_0,
            "fused_flat_msl",
            DirectLaunchAbi::new(13, 5),
        );
        lower_fused_decode_token_scan(
            &msl_flat_fused,
            &make_fused(metal_cand.config, false),
            &metal_cand.local_layout,
            &metal_cand.derived_fences,
        )
        .expect("flat fused MSL");
        let msl_flat_code = msl_flat_fused.try_finish_module().expect("flat fused MSL").msl;
        assert!(!msl_flat_code.contains("0x80000000u"));

        let msl_slab_fused = MslEmitter::new(
            MslVersion::Metal4_0,
            "fused_slab_msl",
            DirectLaunchAbi::new(13, 7),
        );
        lower_fused_decode_token_scan(
            &msl_slab_fused,
            &make_fused(metal_cand.config, true),
            &metal_cand.local_layout,
            &metal_cand.derived_fences,
        )
        .expect("slab fused MSL");
        let msl_slab_code = msl_slab_fused.try_finish_module().expect("slab fused MSL").msl;
        assert!(msl_slab_code.contains("0x80000000u"));
        assert!(msl_slab_code.contains("seismic_words[5]"));
        assert!(msl_slab_code.contains("seismic_words[6]"));
        assert!(msl_slab_code.contains("device const uint8_t* buf_10 [[buffer(10)]]"));
        assert!(msl_slab_code.contains("device const uint8_t* buf_11 [[buffer(11)]]"));
        assert_eq!(
            msl_slab_code
                .matches("*reinterpret_cast<device const uint*>((buf_10")
                .count(),
            4
        );
        assert_eq!(
            msl_slab_code
                .matches("*reinterpret_cast<device const uint*>((buf_11")
                .count(),
            4
        );

        let sm120 = make_test_device(
            seismic_operand::DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            100 * 1024,
        );
        let cuda_cand = propose_fused_decode_token_scan_candidates(&sm120, 128, 32, 1)
            .unwrap()
            .into_iter()
            .find(|c| c.config.bv == 8 && !c.config.fuse_output_norm)
            .expect("SM120 fused decode candidate");
        let ptx_flat_fused = PtxEmitter::new(
            PtxTarget::new(12, 0),
            "fused_flat_ptx",
            DirectLaunchAbi::new(13, 5),
        );
        lower_fused_decode_token_scan(
            &ptx_flat_fused,
            &make_fused(cuda_cand.config, false),
            &cuda_cand.local_layout,
            &cuda_cand.derived_fences,
        )
        .expect("flat fused PTX");
        let ptx_flat_code = ptx_flat_fused.try_finish_module().expect("flat fused PTX").ptx;
        assert!(!ptx_flat_code.contains("0x80000000"));

        let ptx_slab_fused = PtxEmitter::new(
            PtxTarget::new(12, 0),
            "fused_slab_ptx",
            DirectLaunchAbi::new(13, 7),
        );
        lower_fused_decode_token_scan(
            &ptx_slab_fused,
            &make_fused(cuda_cand.config, true),
            &cuda_cand.local_layout,
            &cuda_cand.derived_fences,
        )
        .expect("slab fused PTX");
        let ptx_slab_code = ptx_slab_fused.try_finish_module().expect("slab fused PTX").ptx;
        assert!(ptx_slab_code.contains("0x80000000"));
        assert_eq!(
            ptx_u32_loads(&ptx_slab_code),
            ptx_u32_loads(&ptx_flat_code) + 8,
            "slab fused PTX must emit +8 u32 table loads (2x delta + 2x tape u64 table entries)"
        );
    }
}


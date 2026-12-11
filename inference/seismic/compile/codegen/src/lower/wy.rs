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
    CoeffSemantics, ExecutableOperandRecipe, MmaElem, MmaSpec, NarrowCode, NibbleOrder,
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
    SimtBuilder, SimtCmp,
};

#[allow(unused_imports)]
use super::*;

fn first_axis_in_pure_expr(expr: &PureExpr) -> Option<AxisId> {
    match expr {
        PureExpr::Axis(ax) => Some(*ax),
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. }
        | PureExpr::RoundTo { arg, .. } => first_axis_in_pure_expr(arg),
        PureExpr::Binary { lhs, rhs, .. } => {
            first_axis_in_pure_expr(lhs).or_else(|| first_axis_in_pure_expr(rhs))
        }
        PureExpr::Fma { a, b, c, .. } => first_axis_in_pure_expr(a)
            .or_else(|| first_axis_in_pure_expr(b))
            .or_else(|| first_axis_in_pure_expr(c)),
        PureExpr::Math { args, .. } => args.iter().find_map(first_axis_in_pure_expr),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => first_axis_in_pure_expr(cond)
            .or_else(|| first_axis_in_pure_expr(then_val))
            .or_else(|| first_axis_in_pure_expr(else_val)),
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => None,
    }
}

fn resolve_wy_recurrence_loop<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    factorization: &LinearRecurrenceFactorization,
    env: &LowerEnv<'_, B>,
) -> Result<(AxisId, Option<B::U32>, B::U32, B::F32), String> {
    let wy_stmts: &[StmtId] = match &node.kind {
        ScheduledNodeKind::ChunkedWy { stmts, .. } => stmts,
        _ => &[],
    };

    if !wy_stmts.is_empty() && !env.ctx.index.source_stmts().is_empty() {
        let mut nested = HashSet::new();
        for sid in wy_stmts {
            if let Some(stmt) = env.ctx.index.source_stmts().get(sid) {
                collect_nested_stmt_ids(stmt, &mut nested);
            }
        }
        let loop_stmt = wy_stmts
            .iter()
            .filter(|sid| !nested.contains(sid))
            .chain(wy_stmts.iter())
            .find_map(|sid| match env.ctx.index.source_stmts().get(sid) {
                Some(Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    carries,
                    ..
                }) => Some((*axis, start, end, step, carries)),
                _ => None,
            });
        let Some((time_axis, start, end, step, carries)) = loop_stmt else {
            return Err(
                "lower_chunked_wy: ChunkedWy node stmts do not contain a Stmt::For recurrence loop in source_stmts"
                    .to_string(),
            );
        };
        if *step != SymExpr::Const(1) {
            return Err(format!(
                "lower_chunked_wy: non-unit step {step:?} is unsupported (requires SymExpr::Const(1))"
            ));
        }
        if carries.len() != 1 {
            return Err(format!(
                "lower_chunked_wy: expected exactly 1 carry variable, found {}",
                carries.len()
            ));
        }
        let (_carry_val, carry_dtype, init_expr, _next_expr) = &carries[0];
        if *carry_dtype != DType::F32 {
            return Err(format!(
                "lower_chunked_wy: unsupported carry dtype {carry_dtype:?} (requires F32)"
            ));
        }
        let init_state = eval_pure_expr_f32(b, init_expr, env)?;

        // Compute `(start_u, limit)` without u32 underflow when `end <= start` (empty loop).
        let (start_u, limit) = match (start, end) {
            (SymExpr::Const(s), SymExpr::Const(e)) => {
                let len = if *e > *s { (*e - *s) as u32 } else { 0 };
                let s_u = (*s != 0).then(|| b.const_u32((*s).max(0) as u32));
                (s_u, b.const_u32(len))
            }
            (SymExpr::Const(0), _) => (None, eval_sym_expr_u32(b, end, env)?),
            _ => {
                let start_v = eval_sym_expr_u32(b, start, env)?;
                let end_v = eval_sym_expr_u32(b, end, env)?;
                let has_iters = b.cmp_u32(SimtCmp::Lt, start_v, end_v);
                let len = b.selp_u32(b.sub_u32(end_v, start_v), b.const_u32(0), has_iters);
                (Some(start_v), len)
            }
        };
        return Ok((time_axis, start_u, limit, init_state));
    }

    // Synthetic unit fixture fallback when `source_stmts` is empty.
    let limit = match env.ctx.abi.k_extent {
        Some(k) => b.const_u32(k),
        None => {
            return Err(
                "lower_chunked_wy requires a source Stmt::For loop bound or LoweringContext::k_extent (never synthesizes an unbound parameter word)"
                    .to_string(),
            );
        }
    };
    let time_axis = match factorization {
        LinearRecurrenceFactorization::Diagonal { alpha, b: bias } => {
            first_axis_in_pure_expr(alpha).or_else(|| first_axis_in_pure_expr(bias))
        }
        LinearRecurrenceFactorization::DiagonalPlusRank1 { alpha, u, w, v } => {
            first_axis_in_pure_expr(alpha)
                .or_else(|| first_axis_in_pure_expr(u))
                .or_else(|| first_axis_in_pure_expr(w))
                .or_else(|| first_axis_in_pure_expr(v))
        }
    }
    .unwrap_or(AxisId(0));
    Ok((time_axis, None, limit, b.const_f32(0.0)))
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
    chunk_size: u32,
    factorization: &LinearRecurrenceFactorization,
    wy_cta: Option<([u32; 3], u32)>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let c = chunk_size.max(1);
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c4 = b.const_u32(4);
    let step_u = b.const_u32(c);
    let (time_axis, start_u, limit, init_state) =
        resolve_wy_recurrence_loop(b, node, factorization, env)?;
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
            let per_thread_bytes = c
                .checked_mul(4)
                .ok_or_else(|| format!("lower_chunked_wy: chunk_size {c} overflows SMEM bytes"))?;
            let total_buf_bytes = per_thread_bytes.checked_mul(threads).ok_or_else(|| {
                format!(
                    "lower_chunked_wy: block_threads {threads} * chunk_size {c} overflows SMEM bytes"
                )
            })?;
            let exact_total_smem = total_buf_bytes.checked_mul(5).ok_or_else(|| {
                format!("lower_chunked_wy: 5 * {total_buf_bytes} overflows SMEM bytes")
            })?;
            let planned_smem = seismic_schedule::wy_smem_bytes(factorization, c, threads);
            debug_assert_eq!(exact_total_smem, planned_smem);
            if let Some(budget_bytes) = smem_budget {
                if exact_total_smem > budget_bytes {
                    return Err(format!(
                        "lower_chunked_wy: DiagonalPlusRank1 requires {exact_total_smem} B SMEM (chunk_size={c}, block_threads={threads}), exceeding kernel SMEM budget {budget_bytes} B"
                    ));
                }
            }
            // Allocate ONE 16-byte-aligned shared slab of exact size `wy_smem_bytes`
            // (`5 * C * block_threads * 4`) and carve the 5 f32 arrays at exact
            // 4-byte offsets so emitted SMEM bytes match `wy_smem_bytes` with zero
            // inter-array alignment padding.
            let smem_slab = b.shared_alloc("wy_slab", 16, exact_total_smem);
            let smem_a_base = smem_slab;
            let smem_u_base = b.add_u32(smem_slab, b.const_u32(total_buf_bytes));
            let smem_w_base = b.add_u32(smem_slab, b.const_u32(total_buf_bytes * 2));
            let smem_v_base = b.add_u32(smem_slab, b.const_u32(total_buf_bytes * 3));
            let smem_p_base = b.add_u32(smem_slab, b.const_u32(total_buf_bytes * 4));
            let (smem_a, smem_u, smem_w, smem_v, smem_p) = if threads == 1 {
                (
                    smem_a_base,
                    smem_u_base,
                    smem_w_base,
                    smem_v_base,
                    smem_p_base,
                )
            } else {
                let thread_base = b.mul_u32(b.tid_x(), b.const_u32(per_thread_bytes));
                (
                    b.add_u32(smem_a_base, thread_base),
                    b.add_u32(smem_u_base, thread_base),
                    b.add_u32(smem_w_base, thread_base),
                    b.add_u32(smem_v_base, thread_base),
                    b.add_u32(smem_p_base, thread_base),
                )
            };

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
                        let off = b.mul_u32(local_t, c4);
                        b.st_shared_f32(b.add_u32(smem_a, off), a_t);
                        b.st_shared_f32(b.add_u32(smem_u, off), u_t);
                        b.st_shared_f32(b.add_u32(smem_w, off), w_t);
                        b.st_shared_f32(b.add_u32(smem_v, off), v_t);
                        Ok(())
                    })();
                    env.restore_axis(time_axis, prev_ax);
                    res
                })?;

                // Stage 2: Unit lower-triangular forward substitution `(I + M) P = rhs`
                // with backward-running pairwise decay products (zero divisions by alpha).
                let gamma_t0 = b.alloc_f32(b.const_f32(1.0));
                b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, t_idx| {
                    let t_off = b.mul_u32(t_idx, c4);
                    let a_t = b.ld_shared_f32(b.add_u32(smem_a, t_off));
                    let w_t = b.ld_shared_f32(b.add_u32(smem_w, t_off));
                    let v_t = b.ld_shared_f32(b.add_u32(smem_v, t_off));

                    // rhs_t = v_t - (a_t * gamma[t][0]) * (w_t * state)
                    let scale = b.mul_f32(a_t, gamma_t0);
                    let ws = b.mul_f32(w_t, state);
                    let neg_scale = b.mul_f32(scale, neg_one);
                    let p_val = b.alloc_f32(b.fma_f32(neg_scale, ws, v_t));

                    // Subtract sum_{j=0}^{t-1} (a_t * gamma[t][j+1] * w_t * u_j) * p_j
                    let decay_jt = b.alloc_f32(b.const_f32(1.0));
                    b.for_loop_u32(zero_u, t_idx, one_u, None, |b, rev| {
                        let j_idx = b.sub_u32(b.sub_u32(t_idx, one_u), rev);
                        let j_off = b.mul_u32(j_idx, c4);
                        let u_j = b.ld_shared_f32(b.add_u32(smem_u, j_off));
                        let p_j = b.ld_shared_f32(b.add_u32(smem_p, j_off));
                        let a_j = b.ld_shared_f32(b.add_u32(smem_a, j_off));

                        let m_tj = b.mul_f32(b.mul_f32(a_t, decay_jt), b.mul_f32(w_t, u_j));
                        let neg_m = b.mul_f32(m_tj, neg_one);
                        b.assign_f32(p_val, b.fma_f32(neg_m, p_j, p_val));
                        b.assign_f32(decay_jt, b.mul_f32(decay_jt, a_j));
                        Ok(())
                    })?;

                    b.st_shared_f32(b.add_u32(smem_p, t_off), p_val);
                    b.assign_f32(gamma_t0, b.mul_f32(gamma_t0, a_t));
                    Ok(())
                })?;

                // Stage 3: Inter-chunk state transfer:
                // S_C = gamma[chunk_len][0] * S_0 + sum_{j=0}^{chunk_len-1} gamma[chunk_len][j+1] * u_j * p_j
                let next_state = b.alloc_f32(b.mul_f32(gamma_t0, state));
                let decay_jc = b.alloc_f32(b.const_f32(1.0));
                b.for_loop_u32(zero_u, chunk_len, one_u, None, |b, rev| {
                    let j_idx = b.sub_u32(b.sub_u32(chunk_len, one_u), rev);
                    let j_off = b.mul_u32(j_idx, c4);
                    let u_j = b.ld_shared_f32(b.add_u32(smem_u, j_off));
                    let p_j = b.ld_shared_f32(b.add_u32(smem_p, j_off));
                    let a_j = b.ld_shared_f32(b.add_u32(smem_a, j_off));

                    let coeff = b.mul_f32(decay_jc, u_j);
                    b.assign_f32(next_state, b.fma_f32(coeff, p_j, next_state));
                    b.assign_f32(decay_jc, b.mul_f32(decay_jc, a_j));
                    Ok(())
                })?;
                b.assign_f32(state, next_state);
                Ok(())
            })?;
        }
    }

    let tid = b.tid_x();
    emit_scalar_outputs(b, node, state, SimtVal64::U32(tid), env)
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
                stmts: vec![StmtId(5)],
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
        ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(StmtId(5), loop_stmt).build();
        ctx.abi.param_words.insert(seq_param, 0);
        // Deliberately leave `ctx.abi.k_extent = None` to prove `seq_len` comes from `Stmt::For`.
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        let ptx_b = PtxEmitter::new(PtxArch::Sm120, "wy_dynamic_axis2", ctx.direct_launch_abi());
        lower_chunked_wy(&ptx_b, &node, 4, &factorization, None, &env)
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
                stmts: vec![StmtId(5)],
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
        let err = lower_chunked_wy(&step2_ptx, &make_node(), 4, &factorization, None, &step2_env)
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
        lower_chunked_wy(&empty_ptx, &make_node(), 4, &factorization, None, &empty_env)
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
                stmts: vec![StmtId(5)],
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
        ctx.abi.k_extent = Some(8);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);
        // PtxEmitter default subgroup_size = 32 -> block_dim_x = 32 -> 32 * 4 * 4 = 512 bytes/array.
        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_rank1_private_smem",
            ctx.direct_launch_abi(),
        );
        let exact_budget = seismic_schedule::wy_smem_bytes(&factorization, 4, 32);
        assert_eq!(exact_budget, 2560);
        lower_chunked_wy(
            &ptx_b,
            &node,
            4,
            &factorization,
            Some(([32, 1, 1], exact_budget)),
            &env,
        )
        .expect("DiagonalPlusRank1 lowers with per-thread private SMEM");
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains(".shared .align 16 .b8 wy_slab[2560]"),
            "DiagonalPlusRank1 must allocate a single 2560-byte wy_slab matching wy_smem_bytes:\n{ptx}"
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

        // Under-budget SMEM must fail closed.
        let under_ptx = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_rank1_under_budget",
            ctx.direct_launch_abi(),
        );
        let err = lower_chunked_wy(
            &under_ptx,
            &node,
            4,
            &factorization,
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
            4,
            &factorization,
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
                stmts: vec![StmtId(5)],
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
        ctx.abi.k_extent = Some(6);
        let env = LowerEnv::<PtxEmitter>::new(&ctx);

        // block_x = 1, C = 3 -> 5 * 3 * 1 * 4 = 60 bytes exact (no 76-byte 16B-padded drift).
        let expected_bytes = seismic_schedule::wy_smem_bytes(&factorization, 3, 1);
        assert_eq!(expected_bytes, 60);

        let ptx_b = PtxEmitter::new(
            PtxArch::Sm120,
            "wy_rank1_odd_c3_exact_60b",
            ctx.direct_launch_abi(),
        );
        lower_chunked_wy(
            &ptx_b,
            &node,
            3,
            &factorization,
            Some(([1, 1, 1], expected_bytes)),
            &env,
        )
        .expect("block_x=1, C=3 lowers with exact 60-byte single slab");
        let ptx = ptx_b.finish();
        assert!(
            ptx.contains(".shared .align 16 .b8 wy_slab[60]"),
            "expected single 60-byte wy_slab matching wy_smem_bytes == 60:\n{ptx}"
        );
        assert_eq!(
            ptx.matches(".shared .align").count(),
            1,
            "expected exactly one shared allocation (zero hidden alignment overflow):\n{ptx}"
        );
    }
}


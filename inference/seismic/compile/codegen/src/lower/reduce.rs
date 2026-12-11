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

pub(super) fn collect_free_axes_in_sym(expr: &SymExpr, bound: &HashSet<AxisId>, out: &mut Vec<AxisId>) {
    match expr {
        SymExpr::Axis(a) => {
            if !bound.contains(a) && !out.contains(a) {
                out.push(*a);
            }
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            collect_free_axes_in_sym(a, bound, out);
            collect_free_axes_in_sym(b, bound, out);
        }
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => {}
    }
}

pub(super) fn collect_free_axes_in_expr(expr: &PureExpr, bound: &HashSet<AxisId>, out: &mut Vec<AxisId>) {
    match expr {
        PureExpr::Axis(a) => {
            if !bound.contains(a) && !out.contains(a) {
                out.push(*a);
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            collect_free_axes_in_expr(arg, bound, out);
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_free_axes_in_expr(lhs, bound, out);
            collect_free_axes_in_expr(rhs, bound, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_free_axes_in_expr(a, bound, out);
            collect_free_axes_in_expr(b, bound, out);
            collect_free_axes_in_expr(c, bound, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_free_axes_in_expr(cond, bound, out);
            collect_free_axes_in_expr(then_val, bound, out);
            collect_free_axes_in_expr(else_val, bound, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_free_axes_in_expr(a, bound, out);
            }
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => {}
    }
}

pub(super) fn collect_free_axes_in_stmt(stmt: &Stmt, bound: &mut HashSet<AxisId>, out: &mut Vec<AxisId>) {
    fn walk_block(block: &Block, bound: &mut HashSet<AxisId>, out: &mut Vec<AxisId>) {
        for (_, s) in &block.stmts {
            collect_free_axes_in_stmt(s, bound, out);
        }
    }
    match stmt {
        Stmt::Let { expr, .. } => collect_free_axes_in_expr(expr, bound, out),
        Stmt::DivRem { lhs, rhs, .. } => {
            collect_free_axes_in_expr(lhs, bound, out);
            collect_free_axes_in_expr(rhs, bound, out);
        }
        Stmt::Load { indices, .. } => {
            for idx in indices {
                collect_free_axes_in_expr(idx, bound, out);
            }
        }
        Stmt::Store { indices, value, .. } => {
            for idx in indices {
                collect_free_axes_in_expr(idx, bound, out);
            }
            collect_free_axes_in_expr(value, bound, out);
        }
        Stmt::Repack {
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            for idx in src_batch_indices {
                collect_free_axes_in_expr(idx, bound, out);
            }
            if let Some(off) = src_byte_offset {
                collect_free_axes_in_expr(off, bound, out);
            }
            for idx in dst_batch_indices {
                collect_free_axes_in_expr(idx, bound, out);
            }
            if let Some(ru) = row_unit {
                collect_free_axes_in_expr(ru, bound, out);
            }
            collect_free_axes_in_expr(k_unit, bound, out);
        }
        Stmt::Atomic { indices, args, .. } => {
            for idx in indices {
                collect_free_axes_in_expr(idx, bound, out);
            }
            for a in args {
                collect_free_axes_in_expr(a, bound, out);
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            collect_free_axes_in_expr(cond, bound, out);
            walk_block(then_block, bound, out);
            walk_block(else_block, bound, out);
            for (_, t, e) in joins {
                if let RegionValue::Scalar(expr, _) = t {
                    collect_free_axes_in_expr(expr, bound, out);
                }
                if let RegionValue::Scalar(expr, _) = e {
                    collect_free_axes_in_expr(expr, bound, out);
                }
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
            collect_free_axes_in_sym(start, bound, out);
            collect_free_axes_in_sym(end, bound, out);
            collect_free_axes_in_sym(step, bound, out);
            for (_, _, init, _) in carries {
                collect_free_axes_in_expr(init, bound, out);
            }
            let inserted = bound.insert(*axis);
            walk_block(body, bound, out);
            for (_, _, _, next) in carries {
                collect_free_axes_in_expr(next, bound, out);
            }
            if inserted {
                bound.remove(axis);
            }
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            for (_, _, init, _) in carries {
                collect_free_axes_in_expr(init, bound, out);
            }
            walk_block(cond_block, bound, out);
            collect_free_axes_in_expr(cond, bound, out);
            walk_block(body, bound, out);
            for (_, _, _, next) in carries {
                collect_free_axes_in_expr(next, bound, out);
            }
        }
        Stmt::Check { .. } | Stmt::Return { .. } => {}
    }
}

pub(super) fn is_source_loop_partitioned_reduce(
    stmts: &[StmtId],
    merge: &PartialMergeSpec,
    ctx: &LoweringContext,
) -> bool {
    !stmts.is_empty()
        && matches!(merge.partial_residency, ValueResidency::Register)
        && stmts.iter().all(|sid| ctx.index.source_stmts().contains_key(sid))
}

pub(super) fn lower_split_partitioned_reduce<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    stmts: &[StmtId],
    split_spec: &seismic_schedule::SplitReduceSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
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
    if referenced_roots.len() != 1 {
        return Err(format!(
            "SplitReduceSpec requires a single root Stmt::For, got {}",
            referenced_roots.len()
        ));
    }
    let Stmt::For {
        axis,
        start,
        end,
        step,
        carries,
        body,
        ..
    } = referenced_roots[0]
    else {
        return Err("SplitReduceSpec root statement must be Stmt::For".to_string());
    };

    let reduction_order = env.state.borrow().root_execution_mode.reduction_order();
    let plan = super::cta_coop::detect_multi_carry_reduction(
        *axis,
        step,
        body,
        carries,
        reduction_order,
        env.ctx,
    )
    .ok_or_else(|| "SplitReduceSpec: failed to detect scalar carry reduction plan".to_string())?;
    let mut scalar_ops: Vec<(usize, super::coop_primitives::CtaReduceOp)> = Vec::with_capacity(plan.len());
    for item in &plan {
        match *item {
            super::cta_coop::CtaCarryReduction::Scalar { carry_idx, op } => {
                scalar_ops.push((carry_idx, op));
            }
            _ => {
                return Err(
                    "SplitReduceSpec only supports scalar carry reductions".to_string(),
                );
            }
        }
    }

    let block_dim_x = env.block_dim_x(b);
    let sg = SubgroupGeom::from_builder(b);
    let use_cta_coop = block_dim_x > 1
        && !env.is_cta_coop_active()
        && (block_dim_x <= sg.size() || block_dim_x % sg.size() == 0);
    if use_cta_coop {
        if block_dim_x > sg.size() {
            let num_warps = sg.subgroups_per_cta(block_dim_x)?;
            env.ensure_cta_reduce_smem_base(b, num_warps);
        }
        env.set_cta_coop_mode(true);
        env.set_last_stmt_was_barrier(true);
    }

    let partial_base = env.buf_base(b, split_spec.partial_tensor)?;
    let p_u = b.const_u32(split_spec.partitions);
    let state_len_u = b.const_u32(split_spec.state_len.max(1));

    let (row_ordinal, prev_row_ax, row_guard) = if let Some(row_ax) = split_spec.outer_axis {
        // Look up the outer axis's `(start, end, step)` from source statements
        // (falling back to `axis_bounds` with unit step) so packed CTA ordinals
        // (`0..len`) remain distinct from source loop coordinates
        // (`start + ordinal * step`) in BOTH Stage 1 (Partial) and Stage 2 (Merge)
        // (Astra mcsgv5 #4).
        let outer_bounds: Option<(SymExpr, SymExpr, SymExpr)> = env
            .ctx
            .index
            .source_stmts()
            .values()
            .find_map(|s| match s {
                Stmt::For {
                    axis: a,
                    start: st,
                    end: en,
                    step: sp,
                    ..
                } if *a == row_ax => Some((st.clone(), en.clone(), sp.clone())),
                _ => None,
            })
            .or_else(|| {
                env.ctx
                    .index
                    .axis_bounds()
                    .get(&row_ax)
                    .map(|(st, en)| (st.clone(), en.clone(), SymExpr::Const(1)))
            });

        let bounds_in_scope = outer_bounds.as_ref().is_some_and(|(st, en, sp)| {
            sym_expr_in_scope(st, env) && sym_expr_in_scope(en, env) && sym_expr_in_scope(sp, env)
        });

        let prev = env.get_axis(row_ax);
        let (row_ord, row_coord, guard) = if bounds_in_scope {
            let (start_r, end_r, step_r) = outer_bounds.as_ref().expect("checked");
            let start_s = start_r.simplify();
            let step_s = step_r.simplify();
            let is_zero_start = matches!(start_s, SymExpr::Const(0));
            let is_unit_step = matches!(step_s, SymExpr::Const(1));
            let start_u = if is_zero_start {
                b.const_u32(0)
            } else {
                eval_sym_expr_u32(b, &start_s, env)?
            };
            let end_u = eval_sym_expr_u32(b, end_r, env)?;
            let step_u = if is_unit_step {
                b.const_u32(1)
            } else {
                eval_sym_expr_u32(b, &step_s, env)?
            };

            let map_ordinal_to_coord = |ord: B::U32| -> (B::U32, B::Pred) {
                if is_zero_start && is_unit_step {
                    (ord, b.cmp_u32(SimtCmp::Lt, ord, end_u))
                } else {
                    let ord_64 = b.cvt_u32_to_u64(ord);
                    let start_64 = b.cvt_u32_to_u64(start_u);
                    let end_64 = b.cvt_u32_to_u64(end_u);
                    let scaled_64 = if is_unit_step {
                        ord_64
                    } else {
                        b.mul_wide_u32(ord, step_u)
                    };
                    let coord_64 = b.add_base_u64(start_64, scaled_64);
                    let in_bounds = b.and_pred(
                        b.cmp_u64(SimtCmp::Lt, start_64, end_64),
                        b.cmp_u64(SimtCmp::Lt, coord_64, end_64),
                    );
                    (b.cvt_u64_to_u32(coord_64), in_bounds)
                }
            };

            match split_spec.role {
                seismic_schedule::SplitReduceRole::Partial => {
                    let ord = b.ctaid_y();
                    let (coord, in_bounds) = map_ordinal_to_coord(ord);
                    (ord, coord, Some(in_bounds))
                }
                seismic_schedule::SplitReduceRole::Merge => {
                    if let Some(existing_rc) = prev {
                        let mut in_bounds = b.cmp_u32(SimtCmp::Lt, existing_rc, end_u);
                        if !is_zero_start {
                            in_bounds = b.and_pred(
                                b.cmp_u32(SimtCmp::Ge, existing_rc, start_u),
                                in_bounds,
                            );
                        }
                        let diff = if is_zero_start {
                            existing_rc
                        } else {
                            b.sub_u32(existing_rc, start_u)
                        };
                        let ord = if is_unit_step {
                            diff
                        } else {
                            b.div_u32(diff, step_u)
                        };
                        (ord, existing_rc, Some(in_bounds))
                    } else {
                        let ord = b.ctaid_x();
                        let (coord, in_bounds) = map_ordinal_to_coord(ord);
                        (ord, coord, Some(in_bounds))
                    }
                }
            }
        } else {
            let rc = match split_spec.role {
                seismic_schedule::SplitReduceRole::Partial => b.ctaid_y(),
                seismic_schedule::SplitReduceRole::Merge => {
                    prev.unwrap_or_else(|| b.ctaid_x())
                }
            };
            (rc, rc, None)
        };
        env.insert_axis(row_ax, row_coord);
        (row_ord, Some((row_ax, prev)), guard)
    } else {
        (b.const_u32(0), None, None)
    };

    let run_stage = |b: &B| -> Result<(), String> {
        match split_spec.role {
            seismic_schedule::SplitReduceRole::Partial => {
                let part_id = b.ctaid_x();
                let start_u = eval_sym_expr_u32(b, start, env)?;
                let limit_u = eval_sym_expr_u32(b, end, env)?;
                let step_u = eval_sym_expr_u32(b, step, env)?;
                let has_span = b.cmp_u32(SimtCmp::Lt, start_u, limit_u);
                let span = b.selp_u32(b.sub_u32(limit_u, start_u), b.const_u32(0), has_span);
                // Compute ceil-div and partition bounds in `u64` so wide `K`
                // (up to `u32::MAX`) never wraps `span + (P - 1)` to `0`.
                let span_64 = b.cvt_u32_to_u64(span);
                let p_64 = b.const_u64(u64::from(split_spec.partitions));
                let chunk_64 = b.div_u64(
                    b.add_base_u64(
                        span_64,
                        b.const_u64(u64::from(split_spec.partitions.saturating_sub(1))),
                    ),
                    p_64,
                );
                let chunk = b.cvt_u64_to_u32(chunk_64);
                let start_64 = b.cvt_u32_to_u64(start_u);
                let limit_64 = b.cvt_u32_to_u64(limit_u);
                let off_64 = b.mul_wide_u32(part_id, chunk);
                let raw_start_64 = b.add_base_u64(start_64, off_64);
                let start_ok = b.cmp_u64(SimtCmp::Lt, raw_start_64, limit_64);
                let part_start = b.selp_u32(b.cvt_u64_to_u32(raw_start_64), limit_u, start_ok);
                let raw_end_64 = b.add_base_u64(b.cvt_u32_to_u64(part_start), chunk_64);
                let end_ok = b.cmp_u64(SimtCmp::Lt, raw_end_64, limit_64);
                let part_end = b.selp_u32(b.cvt_u64_to_u32(raw_end_64), limit_u, end_ok);

                let mut local_cells: Vec<Option<TypedVal<B>>> = vec![None; carries.len()];
                for &(carry_idx, op) in &scalar_ops {
                    let cell = alloc_mutable_cell(b, op.identity(b))?;
                    env.insert_val(carries[carry_idx].0, cell);
                    local_cells[carry_idx] = Some(cell);
                }
                let local_cells: Vec<TypedVal<B>> = local_cells
                    .into_iter()
                    .map(|c| c.expect("every carry in plan has a local cell"))
                    .collect();

                let (lane, stride) = super::coop_primitives::coop_lane_and_stride(b, env);
                let prev_ax = env.get_axis(*axis);
                env.set_in_block_stride(true);
                let loop_res = super::coop_primitives::strided_for_loop_u32_static(
                    b,
                    part_start,
                    part_end,
                    step,
                    step_u,
                    lane,
                    stride,
                    Some(1),
                    None,
                    |b, iter_val| {
                        env.insert_axis(*axis, iter_val);
                        lower_block(b, body, env)?;
                        let mut next_vals = Vec::with_capacity(carries.len());
                        for (_, dtype, _, next_expr) in carries {
                            next_vals.push(eval_pure_expr_typed(b, next_expr, *dtype, env)?);
                        }
                        for ((vid, _, _, _), (&cell, next_val)) in
                            carries.iter().zip(local_cells.iter().zip(next_vals))
                        {
                            assign_mutable_cell(b, cell, next_val)?;
                            env.insert_val(*vid, cell);
                        }
                        Ok(())
                    },
                );
                env.set_in_block_stride(false);
                env.restore_axis(*axis, prev_ax);
                loop_res?;

                let mut reduced_vals: Vec<(usize, TypedVal<B>)> =
                    Vec::with_capacity(scalar_ops.len());
                for (plan_idx, &(carry_idx, op)) in scalar_ops.iter().enumerate() {
                    let reduced = super::coop_primitives::reduce_cta_broadcast(
                        b,
                        local_cells[carry_idx],
                        op,
                        env,
                        plan_idx > 0,
                    )?;
                    reduced_vals.push((carry_idx, reduced));
                }

                let is_tid0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
                let row_part = b.add_u32(b.mul_u32(row_ordinal, p_u), part_id);
                let elem_base = b.mul_u32(row_part, state_len_u);
                b.if_else(
                    is_tid0,
                    |b| {
                        for &(carry_idx, val) in &reduced_vals {
                            let TypedVal::F32(fv) = val else {
                                return Err("SplitReduceSpec Partial expects F32 carry".to_string());
                            };
                            let elem_idx = if carry_idx == 0 {
                                elem_base
                            } else {
                                b.add_u32(elem_base, b.const_u32(carry_idx as u32))
                            };
                            let byte_off = b.shl_u32(elem_idx, b.const_u32(2));
                            b.st_global_f32(partial_base, byte_off, fv);
                        }
                        Ok(())
                    },
                    |_| Ok(()),
                )
            }
            seismic_schedule::SplitReduceRole::Merge => {
                let mut init_vals: Vec<TypedVal<B>> = Vec::with_capacity(carries.len());
                for (_, dtype, init_expr, _) in carries {
                    init_vals.push(eval_pure_expr_typed(b, init_expr, *dtype, env)?);
                }
                let mut local_cells: Vec<Option<TypedVal<B>>> = vec![None; carries.len()];
                for &(carry_idx, op) in &scalar_ops {
                    let cell = alloc_mutable_cell(b, op.identity(b))?;
                    local_cells[carry_idx] = Some(cell);
                }
                let local_cells: Vec<TypedVal<B>> = local_cells
                    .into_iter()
                    .map(|c| c.expect("every carry in plan has a local cell"))
                    .collect();

                let row_off = b.mul_u32(row_ordinal, p_u);
                b.for_loop_u32(
                    b.tid_x(),
                    p_u,
                    b.const_u32(block_dim_x.max(1)),
                    None,
                    |b, part_idx| {
                        let elem_base = b.mul_u32(b.add_u32(row_off, part_idx), state_len_u);
                        for &(carry_idx, op) in &scalar_ops {
                            let elem_idx = if carry_idx == 0 {
                                elem_base
                            } else {
                                b.add_u32(elem_base, b.const_u32(carry_idx as u32))
                            };
                            let byte_off = b.shl_u32(elem_idx, b.const_u32(2));
                            let loaded = TypedVal::F32(b.ld_global_f32(partial_base, byte_off));
                            let combined = op.combine(b, local_cells[carry_idx], loaded)?;
                            assign_mutable_cell(b, local_cells[carry_idx], combined)?;
                        }
                        Ok(())
                    },
                )?;

                for (plan_idx, &(carry_idx, op)) in scalar_ops.iter().enumerate() {
                    let reduced = super::coop_primitives::reduce_cta_broadcast(
                        b,
                        local_cells[carry_idx],
                        op,
                        env,
                        plan_idx > 0,
                    )?;
                    let final_val = op.combine(b, init_vals[carry_idx], reduced)?;
                    env.define_val(b, carries[carry_idx].0, final_val)?;
                }
                Ok(())
            }
        }
    };

    let body_res = if let Some(pred) = row_guard {
        b.if_else(pred, run_stage, |_| Ok(()))
    } else {
        run_stage(b)
    };
    if let Some((row_ax, prev)) = prev_row_ax {
        env.restore_axis(row_ax, prev);
    }
    if use_cta_coop {
        env.set_cta_coop_mode(false);
    }
    body_res?;

    if split_spec.role == seismic_schedule::SplitReduceRole::Merge {
        let tid = b.tid_x();
        for edge in &node.outputs {
            if let Some(TypedVal::F32(val)) = env.get_val(edge.val) {
                if !matches!(edge.residency, ValueResidency::Register) {
                    if use_cta_coop {
                        let is_tid0 = b.cmp_u32(SimtCmp::Eq, tid, b.const_u32(0));
                        b.if_else(
                            is_tid0,
                            |b| emit_single_output(b, &edge.residency, val, SimtVal64::U32(tid), env),
                            |_| Ok(()),
                        )?;
                    } else {
                        emit_single_output(b, &edge.residency, val, SimtVal64::U32(tid), env)?;
                    }
                }
            }
        }
    }

    Ok(())
}

pub(super) fn lower_partitioned_reduce<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    stmts: &[StmtId],
    merge: &PartialMergeSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    if merge.partial_state_vals.len() != merge.empty_identity.len() {
        return Err(format!(
            "PartialMergeSpec mismatch: {} state vals vs {} empty identities",
            merge.partial_state_vals.len(),
            merge.empty_identity.len()
        ));
    }

    // Generic 2-stage multi-CTA split for wide `PartitionedReduce` (`SplitReduceSpec`):
    // - `Partial` (`grid = [P, O, 1]`): each CTA reduces its contiguous chunk of `0..V`
    //   and writes `state_len` F32 partials to `partial_tensor[(row * P + part_id) * state_len + s]`.
    // - `Merge` (`grid = [O, 1, 1]`): each CTA reduces the `P` partials from `partial_tensor`,
    //   combines with the loop's initial carry values, publishes `carries[i].0` via `define_val`,
    //   and lets any fused trailing epilogue nodes run in the same launch.
    if is_source_loop_partitioned_reduce(stmts, merge, env.ctx) {
        if let Some(split_spec) = env.split_reduce() {
            return lower_split_partitioned_reduce(b, node, stmts, &split_spec, env);
        }
    }

    // When `stmts` carries the actual reduction loop (e.g. `rms_norm` `sum_any_order`)
    // and partials are not coming from an upstream `Shared` tile, lower the source
    // reduction loop directly so every carry `ValId` is computed from live memory
    // and bound into `env` for downstream consumers.
    if is_source_loop_partitioned_reduce(stmts, merge, env.ctx) {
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
        // Bind any enclosing outer parallel axis (e.g. `row` in a row-cooperative
        // 1D grid `[M, 1, 1]`) referenced by the reduction statements so it maps to
        // `ctaid_x()` with proper loop bounds instead of falling back to `tid_x()`.
        let mut free_axes = Vec::new();
        let mut bound_axes = HashSet::new();
        for stmt in &referenced_roots {
            collect_free_axes_in_stmt(stmt, &mut bound_axes, &mut free_axes);
        }
        let outer_axis = free_axes
            .into_iter()
            .find(|ax| env.get_axis(*ax).is_none());
        let block_dim_x = env.block_dim_x(b);
        let sg = SubgroupGeom::from_builder(b);
        let use_cta_coop = block_dim_x > 1
            && !env.is_cta_coop_active()
            && (block_dim_x <= sg.size() || block_dim_x % sg.size() == 0);
        if use_cta_coop {
            if block_dim_x > sg.size() {
                let num_warps = sg.subgroups_per_cta(block_dim_x)?;
                env.ensure_cta_reduce_smem_base(b, num_warps);
            }
            env.set_cta_coop_mode(true);
            env.set_last_stmt_was_barrier(true);
        }
        let body_res = if let Some(row_ax) = outer_axis {
            let row_coord = b.ctaid_x();
            let prev = env.get_axis(row_ax);
            env.insert_axis(row_ax, row_coord);
            let guard_pred = if let Some((start, end)) = env.ctx.index.axis_bounds().get(&row_ax) {
                if sym_expr_in_scope(start, env) && sym_expr_in_scope(end, env) {
                    let start_u = eval_sym_expr_u32(b, start, env)?;
                    let end_u = eval_sym_expr_u32(b, end, env)?;
                    let mut in_bounds = b.cmp_u32(SimtCmp::Lt, row_coord, end_u);
                    if !matches!(start, SymExpr::Const(0)) {
                        let ge_start = b.cmp_u32(SimtCmp::Ge, row_coord, start_u);
                        in_bounds = b.and_pred(ge_start, in_bounds);
                    }
                    Some(in_bounds)
                } else {
                    None
                }
            } else {
                None
            };
            let res = if let Some(pred) = guard_pred {
                b.if_else(
                    pred,
                    |b| {
                        for stmt in &referenced_roots {
                            lower_stmt(b, stmt, env)?;
                        }
                        Ok(())
                    },
                    |_| Ok(()),
                )
            } else {
                let mut r = Ok(());
                for stmt in &referenced_roots {
                    if let Err(e) = lower_stmt(b, stmt, env) {
                        r = Err(e);
                        break;
                    }
                }
                r
            };
            env.restore_axis(row_ax, prev);
            res
        } else {
            let mut r = Ok(());
            for stmt in &referenced_roots {
                if let Err(e) = lower_stmt(b, stmt, env) {
                    r = Err(e);
                    break;
                }
            }
            r
        };
        if use_cta_coop {
            env.set_cta_coop_mode(false);
        }
        body_res?;
        let tid = b.tid_x();
        for edge in &node.outputs {
            if let Some(TypedVal::F32(val)) = env.get_val(edge.val) {
                if !matches!(edge.residency, ValueResidency::Register) {
                    if use_cta_coop {
                        let is_tid0 = b.cmp_u32(SimtCmp::Eq, tid, b.const_u32(0));
                        b.if_else(
                            is_tid0,
                            |b| emit_single_output(b, &edge.residency, val, SimtVal64::U32(tid), env),
                            |_| Ok(()),
                        )?;
                    } else {
                        emit_single_output(b, &edge.residency, val, SimtVal64::U32(tid), env)?;
                    }
                }
            }
        }
        return Ok(());
    }

    // 1. Evaluate partition count in the outer environment before isolating
    //    `combine_block`'s local `ValId` namespace (`ValId(0..)` in `PartialMergeSpec`
    //    is local to the merge region and must not collide with outer `LoopProgram` `ValId`s).
    let part_count = eval_sym_expr_u32(b, &merge.partitions, env)?;
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c4 = b.const_u32(4);

    let state_len = merge.partial_state_vals.len().max(1) as u32;
    let part_count_bound = match merge.partitions {
        SymExpr::Const(n) if n > 0 => n as u32,
        _ => env.block_dim_x(b),
    };
    let shared_bytes = part_count_bound
        .saturating_mul(state_len)
        .saturating_mul(4)
        .max(16);
    let shared_src = match &merge.partial_residency {
        ValueResidency::Shared { smem_offset, .. } => {
            Some(env.get_or_alloc_shared(*smem_offset, || {
                b.shared_alloc("partial_reduce", 16, shared_bytes)
            }))
        }
        _ => None,
    };

    let saved_vals = std::mem::take(&mut env.state.borrow_mut().vals);

    // 2. Initialize partial state cells directly from `empty_identity` inside the
    //    isolated merge namespace.
    let mut state_cells = Vec::with_capacity(merge.partial_state_vals.len());
    for (&vid, init_expr) in merge
        .partial_state_vals
        .iter()
        .zip(merge.empty_identity.iter())
    {
        let init_val = eval_pure_expr(b, init_expr, env)?;
        let cell = alloc_mutable_cell(b, init_val)?;
        env.insert_val(vid, cell);
        state_cells.push((vid, cell));
    }

    // 3. Iterate over partitions and execute `combine_block` generically.
    let state_len_u = b.const_u32(state_len);
    let loop_res = b.for_loop_u32(zero_u, part_count, one_u, None, |b, part_idx| {
        // Bind all `combine_block.params` with their exact `RegionParam` dtype:
        // - state-carried params keep their mutable `state_cells`,
        // - incoming partition params load from 32-bit SMEM at
        //   `part_idx * state_len + (p_i - state_cells.len())` when `shared_src` is
        //   present, or zero-initialize in their exact `DType` otherwise.
        for (p_i, param) in merge.combine_block.params.iter().enumerate() {
            if let RegionParam::Scalar(vid, dtype) = *param {
                let is_state = state_cells.iter().any(|(sv, _)| *sv == vid);
                if let Some(smem_base) = shared_src {
                    if !is_state || p_i >= state_cells.len() {
                        let field_idx = p_i.saturating_sub(state_cells.len()) as u32;
                        let part_base = b.mul_u32(part_idx, state_len_u);
                        let elem_idx = if field_idx == 0 {
                            part_base
                        } else {
                            b.add_u32(part_base, b.const_u32(field_idx))
                        };
                        let addr = b.add_u32(smem_base, b.mul_u32(elem_idx, c4));
                        let loaded = match dtype {
                            DType::F32 => TypedVal::F32(b.ld_shared_f32(addr)),
                            DType::U32 => TypedVal::U32(b.ld_shared_u32(addr)),
                            DType::I32 => TypedVal::I32(b.ld_shared_u32(addr)),
                            DType::U64 => TypedVal::U64(b.cvt_u32_to_u64(b.ld_shared_u32(addr))),
                            DType::Bool => TypedVal::Pred(b.cmp_u32(
                                SimtCmp::Ne,
                                b.ld_shared_u32(addr),
                                zero_u,
                            )),
                            DType::F16 => TypedVal::F16(b.cvt_f32_to_f16(b.ld_shared_f32(addr))),
                            DType::BF16 => TypedVal::BF16(b.cvt_f32_to_bf16(b.ld_shared_f32(addr))),
                        };
                        env.insert_val(vid, loaded);
                    }
                } else if !is_state {
                    let loaded = match dtype {
                        DType::F32 => TypedVal::F32(b.const_f32(0.0)),
                        DType::U32 => TypedVal::U32(zero_u),
                        DType::I32 => TypedVal::I32(zero_u),
                        DType::U64 => TypedVal::U64(b.const_u64(0)),
                        DType::Bool => TypedVal::Pred(b.const_pred(false)),
                        DType::F16 => TypedVal::F16(b.cvt_f32_to_f16(b.const_f32(0.0))),
                        DType::BF16 => TypedVal::BF16(b.cvt_f32_to_bf16(b.const_f32(0.0))),
                    };
                    env.insert_val(vid, loaded);
                }
            }
        }
        lower_block(b, &merge.combine_block, env)?;
        // Update mutable state cells from `combine_block.yields` if present.
        for ((vid, cell), yld) in state_cells.iter().zip(merge.combine_block.yields.iter()) {
            if let RegionValue::Scalar(expr, _) = yld {
                let next_val = eval_pure_expr(b, expr, env)?;
                assign_mutable_cell(b, *cell, next_val)?;
                env.insert_val(*vid, *cell);
            }
        }
        Ok(())
    });

    // Restore the outer `ValId` environment before returning or emitting outputs.
    let merge_vals = std::mem::replace(&mut env.state.borrow_mut().vals, saved_vals);
    loop_res?;

    // 4. Emit final merged outputs to their scheduled residency, mapping
    //    `node.outputs[i]` explicitly to `state_cells[i]`.
    let tid = b.tid_x();
    for (out_i, edge) in node.outputs.iter().enumerate() {
        let out_val = merge_vals
            .get(&edge.val)
            .copied()
            .or_else(|| state_cells.get(out_i).map(|(_, c)| *c));
        if let Some(TypedVal::F32(val)) = out_val {
            if matches!(env.ctx.index.val_dtypes().get(&edge.val), None | Some(DType::F32)) {
                env.insert_val(edge.val, TypedVal::F32(val));
            }
            emit_single_output(b, &edge.residency, val, SimtVal64::U32(tid), env)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use seismic_lang::checked::SourceSet;
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::{dense, representation};
    use seismic_lang::source::{load, NativeAssets};
    use seismic_lang::types::DType;
    use seismic_loop_ir::lift::try_lift_entry_with_statics;
    use seismic_loop_ir::{AdmitContract, LoopProgram, StorageAccess, TensorRole};
    use seismic_operand::{BackendTarget, TargetCapabilities};
    use seismic_schedule::{
        schedule_program_with_options, ScheduleProgramOptions, StepNode, TargetContext,
        SM120_NVFP4_MMA,
    };

    use crate::lower::{lower_scheduled_kernel, LoweringContext};
    use crate::ptx::{PtxArch, PtxEmitter};

    fn build_ctx(prog: &LoopProgram) -> LoweringContext {
        let mut ctx = LoweringContext::default().with_program(prog);
        let mut next_param = 0usize;
        for (ord, decl) in prog.tensors.iter().enumerate() {
            ctx.abi.tensor_ordinals.insert(decl.id, ord);
            if matches!(decl.view.access, StorageAccess::Slab { .. }) {
                ctx.abi.slab_rows_words.insert(decl.id, next_param);
                next_param += 1;
            }
            if decl.role != TensorRole::Scratch {
                for ax in 0..decl.view.extents.len() {
                    ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                        let p = next_param;
                        next_param += 1;
                        p
                    });
                }
            }
        }
        for p in &prog.params {
            if let seismic_loop_ir::RegionParam::Scalar(vid, _) = *p {
                ctx.abi.param_words.insert(vid, next_param);
                next_param += 1;
            }
        }
        ctx
    }

    #[test]
    fn wave3b_reduce_mtp_head_ptx_lowering_sm120() {
        let inf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent().unwrap()
            .parent().unwrap()
            .parent().unwrap()
            .to_path_buf();
        let roots = [
            inf.join("seismic-std/lib"),
            inf.join("engine/kernels/kernels"),
        ];
        let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
            .expect("load corpus")
            .module;

        let target = TargetContext {
            name: "rtx5090-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![SM120_NVFP4_MMA],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let mut opts = ScheduleProgramOptions::for_tests();
        opts.physics.num_sms = 170;
        opts.physics.stream_bw_gb_s = 1500.0;

        // 1. draft_top_k: BOTH k0 (64-CTA partitioned top-K) and k1 (merge top-K)
        //    must emit CTA-cooperative ArgMax shfl.sync.bfly.b32 reductions.
        let dtk_info = module.entries().iter().find(|e| e.name == "draft_top_k").unwrap();
        let dtk_entry = module.entry(dtk_info.id, &ElementBindings::new()).unwrap();
        let mut dtk_statics = BTreeMap::new();
        dtk_statics.insert("M".to_string(), 1u64);
        dtk_statics.insert("V".to_string(), 248_320u64);
        dtk_statics.insert("K".to_string(), 64u64);
        let dtk_prog = try_lift_entry_with_statics(&dtk_entry, AdmitContract::Standard, &dtk_statics).unwrap();
        let dtk_art = schedule_program_with_options(&dtk_prog, &target, caps, &opts).unwrap();
        let dtk_ctx = build_ctx(&dtk_prog);
        let dtk_ks: Vec<_> = dtk_art.step_graph().nodes().iter().filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        }).collect();
        assert_eq!(dtk_ks.len(), 2);
        for (i, k) in dtk_ks.iter().enumerate() {
            let ptx = PtxEmitter::new(PtxArch::Sm120, &format!("draft_top_k_k{i}"), dtk_ctx.direct_launch_abi());
            lower_scheduled_kernel(&ptx, k, &dtk_ctx).unwrap_or_else(|e| panic!("draft_top_k k{i} PTX failed: {e}"));
            let s = ptx.finish();
            let shfls = s.matches("shfl.sync.bfly.b32").count();
            assert!(shfls >= 10, "draft_top_k k{i} must emit CTA-coop ArgMax shfls, got {shfls}");
            assert!(
                s.contains("ld.global.v4.u32"),
                "draft_top_k k{i} must emit vectorized 128-bit ld.global.v4.u32 loads"
            );
        }

        // 2. readout_project_rows: I=0 (q2g64@rows16 & bf16) and I=1 (q4k@rows32)
        //    must all lower cleanly to SM120 PTX.
        let rpr_info = module.entries().iter().find(|e| e.name == "readout_project_rows").unwrap();
        for (label, ow_name, s_val, i_val) in [
            ("coarse_I0_q2g64_rows16", "q2g64@rows16", 248_320u64, 0u64),
            ("coarse_I0_bf16", "bf16", 248_320u64, 0u64),
            ("refine_I1_q4k_rows32", "q4k@rows32", 64u64, 1u64),
        ] {
            let ow = if ow_name == "bf16" {
                dense(DType::BF16)
            } else {
                representation(ow_name).expect(ow_name)
            };
            let bindings = ElementBindings::new()
                .bind("A", dense(DType::BF16))
                .bind("OW", ow);
            let entry = module.entry(rpr_info.id, &bindings).unwrap();
            let mut statics = BTreeMap::new();
            statics.insert("V".to_string(), 248_320u64);
            statics.insert("D".to_string(), 2560u64);
            statics.insert("S".to_string(), s_val);
            statics.insert("I".to_string(), i_val);
            statics.insert("WS".to_string(), 0u64);
            let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics).unwrap();
            let art = schedule_program_with_options(&prog, &target, caps, &opts).unwrap();
            let mut ctx = build_ctx(&prog);
            for decl in &prog.tensors {
                ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
            }
            let ks: Vec<_> = art.step_graph().nodes().iter().filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            }).collect();
            assert_eq!(ks.len(), 2, "readout_project_rows [{label}] expected 2 kernels");
            if i_val == 0 {
                assert!(
                    ks[1].multi_row_warp_mapping().is_some(),
                    "readout_project_rows [{label}] k1 must use MultiRowWarpMapping"
                );
            }
            for (i, k) in ks.iter().enumerate() {
                let ptx = PtxEmitter::new(PtxArch::Sm120, &format!("rpr_{label}_k{i}"), ctx.direct_launch_abi());
                lower_scheduled_kernel(&ptx, k, &ctx)
                    .unwrap_or_else(|e| panic!("readout_project_rows [{label}] k{i} PTX failed: {e}"));
                let s = ptx.finish();
                if label == "coarse_I0_q2g64_rows16" && i == 1 {
                    let v4_loads = s
                        .matches("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32")
                        .count();
                    let v2_streaming_loads = s
                        .matches("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32")
                        .count();
                    assert!(
                        v4_loads >= 4,
                        "q2g64@rows16 k1 must emit 128-bit v4.u32 streaming weight loads (1 per row), got {v4_loads}"
                    );
                    assert_eq!(
                        v2_streaming_loads, 0,
                        "q2g64@rows16 k1 must not split 16B groups into strided 8B v2.u32 streaming loads"
                    );
                    let loop_headers = s
                        .lines()
                        .filter(|l| l.trim_start().starts_with("L_for_head_"))
                        .count();
                    assert_eq!(
                        loop_headers,
                        1,
                        "q2g64@rows16 k1 must have a single K-subblock loop with no inner chunk loop"
                    );
                }
                assert!(!s.is_empty(), "readout_project_rows [{label}] k{i} PTX must be non-empty");
            }
        }
    }
}


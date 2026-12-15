pub(super) mod word;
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
    SimtBuilder, SimtCmp,
};

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Structured Block / Stmt / PureExpr lowering
// ---------------------------------------------------------------------------

/// Conservative set of tensors and physical storages read anywhere in the
/// enclosing root block / statement being lowered.
///
/// Used to elide device-scope `membar.gl` / `coop_barrier` on write-only
/// global outputs (never read back within the same launch; inter-launch
/// visibility is guaranteed by the kernel boundary) while strictly preserving
/// device-scope barriers for any global tensor (or physical storage alias)
/// read in the same launch.
struct LaunchReadSet {
    complete: bool,
    tensors: std::collections::HashSet<TensorId>,
    storages: std::collections::HashSet<seismic_loop_ir::StorageId>,
}

impl LaunchReadSet {
    fn from_block<B: SimtBuilder>(block: &Block, env: &LowerEnv<'_, B>) -> Self {
        let mut set = Self {
            complete: true,
            tensors: std::collections::HashSet::new(),
            storages: std::collections::HashSet::new(),
        };
        set.collect_block(block, env.ctx.index.tensor_storages());
        set
    }

    fn from_stmt<B: SimtBuilder>(stmt: &Stmt, env: &LowerEnv<'_, B>) -> Self {
        let mut set = Self {
            complete: true,
            tensors: std::collections::HashSet::new(),
            storages: std::collections::HashSet::new(),
        };
        set.collect_stmt(stmt, env.ctx.index.tensor_storages());
        set
    }

    fn record_read(
        &mut self,
        tensor: TensorId,
        tensor_storages: &HashMap<TensorId, seismic_loop_ir::StorageId>,
    ) {
        self.tensors.insert(tensor);
        if !tensor_storages.is_empty() {
            if let Some(&sid) = tensor_storages.get(&tensor) {
                self.storages.insert(sid);
            } else {
                self.complete = false;
            }
        }
    }

    fn collect_block(
        &mut self,
        block: &Block,
        tensor_storages: &HashMap<TensorId, seismic_loop_ir::StorageId>,
    ) {
        for (_, stmt) in &block.stmts {
            self.collect_stmt(stmt, tensor_storages);
        }
    }

    fn collect_stmt(
        &mut self,
        stmt: &Stmt,
        tensor_storages: &HashMap<TensorId, seismic_loop_ir::StorageId>,
    ) {
        match stmt {
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Store { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
            Stmt::Load { tensor, .. } => self.record_read(*tensor, tensor_storages),
            Stmt::Repack { src, .. } => self.record_read(*src, tensor_storages),
            Stmt::Atomic { tensor, .. } => self.record_read(*tensor, tensor_storages),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                self.collect_block(then_block, tensor_storages);
                self.collect_block(else_block, tensor_storages);
            }
            Stmt::For { body, .. } => self.collect_block(body, tensor_storages),
            Stmt::While {
                cond_block, body, ..
            } => {
                self.collect_block(cond_block, tensor_storages);
                self.collect_block(body, tensor_storages);
            }
        }
    }
}

/// Returns `true` if a global store to `tensor` may be read back by another
/// thread/warp in the SAME launch (either directly, through a `StorageId`
/// alias, or via a `DagScratchPlan` intra-launch boundary).
///
/// Write-only global outputs return `false` and require ZERO `membar.gl`
/// barriers inside `cta_coop` (inter-launch visibility is guaranteed by the
/// kernel launch boundary).
fn global_tensor_needs_intra_launch_barrier<B: SimtBuilder>(
    tensor: TensorId,
    env: &LowerEnv<'_, B>,
    read_set: &LaunchReadSet,
) -> bool {
    if !read_set.complete || read_set.tensors.contains(&tensor) {
        return true;
    }
    let tensor_storages = env.ctx.index.tensor_storages();
    if !tensor_storages.is_empty() {
        match tensor_storages.get(&tensor) {
            Some(sid) => {
                if read_set.storages.contains(sid) {
                    return true;
                }
            }
            None => return true,
        }
    }
    if let Some(layout) = env.launch_scratch.filter(|_| !env.is_external_tensor(tensor)) {
        if let Some(plan) = layout.dag_plan {
            let eff_launch = layout.effective_launch_idx();
            if let Some(boundary) = plan.boundary(eff_launch) {
                if let Some(alloc) = layout.placement_for_tensor(tensor) {
                    if boundary.internal_vals.contains(&alloc.key)
                        || boundary.live_ins.contains(&alloc.key)
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Returns `true` if `block` contains any global write whose destination
/// tensor may be read back in the SAME launch.
fn block_writes_any_read_global<B: SimtBuilder>(
    block: &Block,
    env: &LowerEnv<'_, B>,
    read_set: &LaunchReadSet,
) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Store { tensor, indices, .. } => {
                if indices.len() == 1 {
                    let const_slot = match &indices[0] {
                        PureExpr::Const(ReferenceScalar::U32(i)) => Some(*i as usize),
                        PureExpr::Const(ReferenceScalar::I32(i)) if *i >= 0 => Some(*i as usize),
                        _ => None,
                    };
                    if let Some(slot) = const_slot {
                        if env.reg_u32_slot_override(*tensor, slot).is_some() {
                            continue;
                        }
                    }
                }
                if env.reg_f32_scalar_override(*tensor).is_some() {
                    continue;
                }
                if !env.is_external_tensor(*tensor) {
                    if env.shared_override_for_tensor(*tensor).is_some() {
                        continue;
                    }
                    if let Some(layout) = env.launch_scratch {
                        if let Some(slot) = layout.intra_stage_shared_slot_for_tensor(*tensor) {
                            if !slot.write_through_global {
                                continue;
                            }
                            if global_tensor_needs_intra_launch_barrier(*tensor, env, read_set) {
                                return true;
                            }
                            continue;
                        }
                        if let Some(alloc) = layout.placement_for_tensor(*tensor) {
                            if layout.external_slot_for_alloc(alloc).is_none() {
                                continue;
                            }
                            if global_tensor_needs_intra_launch_barrier(*tensor, env, read_set) {
                                return true;
                            }
                            continue;
                        }
                    }
                }
                if global_tensor_needs_intra_launch_barrier(*tensor, env, read_set) {
                    return true;
                }
            }
            Stmt::Atomic { .. } => return true,
            Stmt::Repack { dst, .. } => {
                if global_tensor_needs_intra_launch_barrier(*dst, env, read_set) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_writes_any_read_global(then_block, env, read_set)
                    || block_writes_any_read_global(else_block, env, read_set)
                {
                    return true;
                }
            }
            Stmt::For { body, .. } => {
                if block_writes_any_read_global(body, env, read_set) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_writes_any_read_global(cond_block, env, read_set)
                    || block_writes_any_read_global(body, env, read_set)
                {
                    return true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    false
}

/// Emit a cooperative barrier whose memory domain matches whether any
/// intra-launch-read global memory has been dirtied since the last device
/// barrier (`coop_barrier` if `cta_dirty_global`, else `coop_barrier_shared`).
fn flush_coop_barrier<B: SimtBuilder>(b: &B, env: &LowerEnv<'_, B>) {
    if env.cta_dirty_global() {
        coop_barrier(b, env);
        env.set_cta_dirty_global(false);
    } else {
        super::coop_primitives::coop_barrier_shared(b, env);
    }
    env.set_last_stmt_was_barrier(true);
}

/// Lower a structured [`Block`] into `b`.
fn collect_block_tensor_rw(
    block: &Block,
    reads: &mut std::collections::HashSet<TensorId>,
    writes: &mut std::collections::HashSet<TensorId>,
) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            // A failing overwrite leaves part of the previous initialization
            // observable. A pair of read/write sets cannot represent that.
            Stmt::Check { .. } => return false,
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Return { .. } => {}
            Stmt::Load { tensor, .. } => {
                reads.insert(*tensor);
            }
            Stmt::Store { tensor, .. } => {
                writes.insert(*tensor);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if !collect_block_tensor_rw(then_block, reads, writes)
                    || !collect_block_tensor_rw(else_block, reads, writes)
                {
                    return false;
                }
            }
            Stmt::For { body, .. } => {
                if !collect_block_tensor_rw(body, reads, writes) {
                    return false;
                }
            }
            Stmt::Repack { .. } | Stmt::Atomic { .. } | Stmt::While { .. } => return false,
        }
    }
    true
}

fn is_unconditional_cta_coop_for<B: SimtBuilder>(
    stmt: &Stmt,
    env: &LowerEnv<'_, B>,
    b: &B,
) -> bool {
    let Stmt::For {
        axis,
        end,
        parallel,
        carries,
        body,
        ..
    } = stmt
    else {
        return false;
    };
    env.is_cta_coop_active()
        && env.block_dim_x(b) > 1
        && carries.is_empty()
        && !env.is_block_stride_axis(*axis)
        && !env.is_parallel_axis(*axis)
        && is_cta_coop_parallel_for(*axis, end, *parallel, carries, body)
        && !block_has_nested_parallel_for(body)
}

fn is_sym_expr_cta_uniform<B: SimtBuilder>(expr: &SymExpr, env: &LowerEnv<'_, B>) -> bool {
    match expr {
        SymExpr::Const(_) | SymExpr::Extent { .. } => true,
        SymExpr::Param(vid) => !env.is_val_non_uniform(*vid),
        SymExpr::Axis(aid) => !env.is_axis_non_uniform(*aid),
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            is_sym_expr_cta_uniform(a, env) && is_sym_expr_cta_uniform(b, env)
        }
    }
}

pub(super) fn is_pure_expr_cta_uniform<B: SimtBuilder>(expr: &PureExpr, env: &LowerEnv<'_, B>) -> bool {
    match expr {
        PureExpr::Const(_) | PureExpr::Extent { .. } => true,
        PureExpr::Val(vid) => !env.is_val_non_uniform(*vid),
        PureExpr::Axis(aid) => !env.is_axis_non_uniform(*aid),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => is_pure_expr_cta_uniform(arg, env),
        PureExpr::Math { args, .. } => args.iter().all(|a| is_pure_expr_cta_uniform(a, env)),
        PureExpr::Binary { lhs, rhs, .. } => {
            is_pure_expr_cta_uniform(lhs, env) && is_pure_expr_cta_uniform(rhs, env)
        }
        PureExpr::Fma { a, b, c, .. } => {
            is_pure_expr_cta_uniform(a, env)
                && is_pure_expr_cta_uniform(b, env)
                && is_pure_expr_cta_uniform(c, env)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            is_pure_expr_cta_uniform(cond, env)
                && is_pure_expr_cta_uniform(then_val, env)
                && is_pure_expr_cta_uniform(else_val, env)
        }
    }
}

/// Fixed-point pre-scan of a loop (`Stmt::For` or `Stmt::While`) BEFORE lowering
/// its body so any carry whose backedge `next_expr` depends on a lane-divergent
/// expression (e.g. `atomicAdd`, `tid`, non-uniform `Load`, or a nested loop's
/// non-uniform carry) is marked non-uniform from iteration 0.
///
/// Returns `(non_uniform_carries, body_ctrl_non_uniform)`.
fn prescan_loop_non_uniform_carries<B: SimtBuilder>(
    env: &LowerEnv<'_, B>,
    init_ctrl_nu: bool,
    loop_axis: Option<(AxisId, bool)>,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    cond_block: Option<&Block>,
    cond: Option<&PureExpr>,
    body: &Block,
) -> (HashSet<ValId>, bool) {
    fn sym_uniform<B: SimtBuilder>(
        expr: &SymExpr,
        nu_vals: &HashSet<ValId>,
        nu_axes: &HashSet<AxisId>,
        env: &LowerEnv<'_, B>,
    ) -> bool {
        match expr {
            SymExpr::Const(_) | SymExpr::Extent { .. } => true,
            SymExpr::Param(vid) => !nu_vals.contains(vid) && !env.is_val_non_uniform(*vid),
            SymExpr::Axis(aid) => !nu_axes.contains(aid) && !env.is_axis_non_uniform(*aid),
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                sym_uniform(a, nu_vals, nu_axes, env) && sym_uniform(b, nu_vals, nu_axes, env)
            }
        }
    }

    fn expr_uniform<B: SimtBuilder>(
        expr: &PureExpr,
        nu_vals: &HashSet<ValId>,
        nu_axes: &HashSet<AxisId>,
        env: &LowerEnv<'_, B>,
    ) -> bool {
        match expr {
            PureExpr::Const(_) | PureExpr::Extent { .. } => true,
            PureExpr::Val(vid) => !nu_vals.contains(vid) && !env.is_val_non_uniform(*vid),
            PureExpr::Axis(aid) => !nu_axes.contains(aid) && !env.is_axis_non_uniform(*aid),
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => expr_uniform(arg, nu_vals, nu_axes, env),
            PureExpr::Math { args, .. } => args.iter().all(|a| expr_uniform(a, nu_vals, nu_axes, env)),
            PureExpr::Binary { lhs, rhs, .. } => {
                expr_uniform(lhs, nu_vals, nu_axes, env) && expr_uniform(rhs, nu_vals, nu_axes, env)
            }
            PureExpr::Fma { a, b, c, .. } => {
                expr_uniform(a, nu_vals, nu_axes, env)
                    && expr_uniform(b, nu_vals, nu_axes, env)
                    && expr_uniform(c, nu_vals, nu_axes, env)
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                expr_uniform(cond, nu_vals, nu_axes, env)
                    && expr_uniform(then_val, nu_vals, nu_axes, env)
                    && expr_uniform(else_val, nu_vals, nu_axes, env)
            }
        }
    }

    fn rval_uniform<B: SimtBuilder>(
        rv: &RegionValue,
        nu_vals: &HashSet<ValId>,
        nu_axes: &HashSet<AxisId>,
        env: &LowerEnv<'_, B>,
    ) -> bool {
        match rv {
            RegionValue::Scalar(e, _) => expr_uniform(e, nu_vals, nu_axes, env),
            RegionValue::Tensor(_) => true,
            RegionValue::Tuple(vs) => vs.iter().all(|v| rval_uniform(v, nu_vals, nu_axes, env)),
        }
    }

    fn scan_block<B: SimtBuilder>(
        block: &Block,
        ctrl_nu: bool,
        nu_vals: &mut HashSet<ValId>,
        nu_axes: &mut HashSet<AxisId>,
        env: &LowerEnv<'_, B>,
    ) {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    if ctrl_nu || !expr_uniform(expr, nu_vals, nu_axes, env) {
                        nu_vals.insert(*dst);
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    if ctrl_nu
                        || !expr_uniform(lhs, nu_vals, nu_axes, env)
                        || !expr_uniform(rhs, nu_vals, nu_axes, env)
                    {
                        nu_vals.insert(*dst);
                    }
                }
                Stmt::Load { dst, indices, .. } => {
                    if ctrl_nu || indices.iter().any(|ix| !expr_uniform(ix, nu_vals, nu_axes, env))
                    {
                        nu_vals.insert(*dst);
                    }
                }
                Stmt::Atomic {
                    dst_val,
                    op,
                    indices,
                    args,
                    ..
                } => {
                    let non_uni = match op {
                        seismic_lang::intrinsics::AtomicOp::LoadAcquireU64 => {
                            ctrl_nu
                                || indices
                                    .iter()
                                    .any(|ix| !expr_uniform(ix, nu_vals, nu_axes, env))
                        }
                        seismic_lang::intrinsics::AtomicOp::StoreReleaseU64 => {
                            ctrl_nu
                                || args
                                    .iter()
                                    .any(|a| !expr_uniform(a, nu_vals, nu_axes, env))
                        }
                        seismic_lang::intrinsics::AtomicOp::AwaitSlot => {
                            ctrl_nu
                                || indices
                                    .iter()
                                    .any(|ix| !expr_uniform(ix, nu_vals, nu_axes, env))
                                || args
                                    .iter()
                                    .any(|a| !expr_uniform(a, nu_vals, nu_axes, env))
                        }
                        _ => true,
                    };
                    if non_uni {
                        nu_vals.insert(*dst_val);
                    }
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    let if_nu = ctrl_nu || !expr_uniform(cond, nu_vals, nu_axes, env);
                    scan_block(then_block, if_nu, nu_vals, nu_axes, env);
                    scan_block(else_block, if_nu, nu_vals, nu_axes, env);
                    for (param, tv, ev) in joins {
                        if let RegionParam::Scalar(jvid, _) = *param {
                            if if_nu
                                || !rval_uniform(tv, nu_vals, nu_axes, env)
                                || !rval_uniform(ev, nu_vals, nu_axes, env)
                            {
                                nu_vals.insert(jvid);
                            }
                        }
                    }
                }
                Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    parallel,
                    carries: inner_carries,
                    body: inner_body,
                    ..
                } => {
                    let inner_nu = ctrl_nu
                        || *parallel
                        || !sym_uniform(start, nu_vals, nu_axes, env)
                        || !sym_uniform(end, nu_vals, nu_axes, env)
                        || !sym_uniform(step, nu_vals, nu_axes, env);
                    let inserted_ax = inner_nu && nu_axes.insert(*axis);
                    for (cv, _, init_e, _) in inner_carries {
                        if inner_nu || !expr_uniform(init_e, nu_vals, nu_axes, env) {
                            nu_vals.insert(*cv);
                        }
                    }
                    loop {
                        let before = nu_vals.len();
                        scan_block(inner_body, inner_nu, nu_vals, nu_axes, env);
                        for (cv, _, _, next_e) in inner_carries {
                            if inner_nu || !expr_uniform(next_e, nu_vals, nu_axes, env) {
                                nu_vals.insert(*cv);
                            }
                        }
                        if nu_vals.len() == before {
                            break;
                        }
                    }
                    if inserted_ax {
                        nu_axes.remove(axis);
                    }
                }
                Stmt::While {
                    cond_block: cb,
                    cond: c,
                    carries: wc,
                    body: wb,
                    ..
                } => {
                    let mut w_ctrl_nu = ctrl_nu;
                    for (cv, _, init_e, _) in wc {
                        if w_ctrl_nu || !expr_uniform(init_e, nu_vals, nu_axes, env) {
                            nu_vals.insert(*cv);
                        }
                    }
                    loop {
                        let before_vals = nu_vals.len();
                        let before_ctrl = w_ctrl_nu;
                        scan_block(cb, w_ctrl_nu, nu_vals, nu_axes, env);
                        if !expr_uniform(c, nu_vals, nu_axes, env) {
                            w_ctrl_nu = true;
                        }
                        scan_block(wb, w_ctrl_nu, nu_vals, nu_axes, env);
                        for (cv, _, _, next_e) in wc {
                            if w_ctrl_nu || !expr_uniform(next_e, nu_vals, nu_axes, env) {
                                nu_vals.insert(*cv);
                            }
                        }
                        if nu_vals.len() == before_vals && w_ctrl_nu == before_ctrl {
                            break;
                        }
                    }
                }
                Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
    }

    let mut nu_vals: HashSet<ValId> = HashSet::new();
    let mut nu_axes: HashSet<AxisId> = HashSet::new();
    let mut cur_ctrl_nu = init_ctrl_nu;
    if let Some((ax, ax_nu)) = loop_axis {
        if ax_nu {
            nu_axes.insert(ax);
        }
    }
    for (vid, _, init_expr, _) in carries {
        if cur_ctrl_nu || !expr_uniform(init_expr, &nu_vals, &nu_axes, env) {
            nu_vals.insert(*vid);
        }
    }
    loop {
        let before_vals = nu_vals.len();
        let before_ctrl = cur_ctrl_nu;
        if let Some(cb) = cond_block {
            scan_block(cb, cur_ctrl_nu, &mut nu_vals, &mut nu_axes, env);
        }
        if let Some(c) = cond {
            if !expr_uniform(c, &nu_vals, &nu_axes, env) {
                cur_ctrl_nu = true;
            }
        }
        scan_block(body, cur_ctrl_nu, &mut nu_vals, &mut nu_axes, env);
        for (vid, _, _, next_expr) in carries {
            if cur_ctrl_nu || !expr_uniform(next_expr, &nu_vals, &nu_axes, env) {
                nu_vals.insert(*vid);
            }
        }
        if nu_vals.len() == before_vals && cur_ctrl_nu == before_ctrl {
            break;
        }
    }
    let nu_carries = carries
        .iter()
        .map(|(vid, _, _, _)| *vid)
        .filter(|vid| nu_vals.contains(vid))
        .collect();
    (nu_carries, cur_ctrl_nu)
}

fn block_ends_with_coop_barrier<B: SimtBuilder>(
    block: &Block,
    env: &LowerEnv<'_, B>,
    b: &B,
) -> bool {
    let Some((_, last_stmt)) = block.stmts.last() else {
        return false;
    };
    if is_unconditional_cta_coop_for(last_stmt, env, b) {
        return true;
    }
    if let Stmt::For {
        axis,
        end,
        parallel,
        carries,
        body,
        ..
    } = last_stmt
    {
        if env.is_cta_wide_coop_active()
            && !env.is_block_stride_axis(*axis)
            && !env.is_parallel_axis(*axis)
        {
            let sg = SubgroupGeom::from_builder(b);
            let bdx = env.block_dim_x(b);
            let reduction_order = env.state.borrow().root_execution_mode.reduction_order();
            if bdx > sg.size()
                && bdx % sg.size() == 0
                && is_warp_coop_parallel_for(
                    *axis,
                    end,
                    *parallel,
                    carries,
                    body,
                    reduction_order,
                    env.ctx,
                )
            {
                return true;
            }
        }
    }
    false
}

fn collect_block_storage_rw<B: SimtBuilder>(
    block: &Block,
    env: &LowerEnv<'_, B>,
    reads: &mut std::collections::HashSet<seismic_loop_ir::StorageId>,
    writes: &mut std::collections::HashSet<seismic_loop_ir::StorageId>,
) -> bool {
    let mut tensor_reads = std::collections::HashSet::new();
    let mut tensor_writes = std::collections::HashSet::new();
    if !collect_block_tensor_rw(block, &mut tensor_reads, &mut tensor_writes) {
        return false;
    }
    for tid in tensor_reads {
        let Some(&sid) = env.ctx.index.tensor_storages().get(&tid) else {
            return false;
        };
        reads.insert(sid);
    }
    for tid in tensor_writes {
        let Some(&sid) = env.ctx.index.tensor_storages().get(&tid) else {
            return false;
        };
        writes.insert(sid);
    }
    true
}

fn is_dead_init_overwritten_by_next<B: SimtBuilder>(
    stmt: &Stmt,
    next: &Stmt,
    env: &LowerEnv<'_, B>,
) -> bool {
    let Stmt::For {
        axis: a1,
        start: s1,
        end: e1,
        step: SymExpr::Const(1),
        carries: c1,
        body: b1,
        ..
    } = stmt
    else {
        return false;
    };
    if !c1.is_empty() {
        return false;
    }
    let init_tensor = match b1.stmts.as_slice() {
        [(
            _,
            Stmt::Store {
                tensor,
                indices,
                value: PureExpr::Const(_),
                ..
            },
        )] if indices.len() == 1 && indices[0] == PureExpr::Axis(*a1) => *tensor,
        [
            (_, Stmt::Let { dst, expr: PureExpr::Const(_), .. }),
            (
                _,
                Stmt::Store {
                    tensor,
                    indices,
                    value: PureExpr::Val(v),
                    ..
                },
            ),
        ] if v == dst && indices.len() == 1 && indices[0] == PureExpr::Axis(*a1) => *tensor,
        _ => return false,
    };
    let Some(&init_storage) = env.ctx.index.tensor_storages().get(&init_tensor) else {
        return false;
    };
    let Stmt::For {
        axis: a2,
        start: s2,
        end: e2,
        step: SymExpr::Const(1),
        carries: c2,
        body: b2,
        ..
    } = next
    else {
        return false;
    };
    if !c2.is_empty() || s1 != s2 || e1 != e2 {
        return false;
    }
    let mut next_reads = std::collections::HashSet::new();
    let mut next_writes = std::collections::HashSet::new();
    if !collect_block_storage_rw(b2, env, &mut next_reads, &mut next_writes) {
        return false;
    }
    if next_reads.contains(&init_storage) {
        return false;
    }
    b2.stmts.iter().any(|(_, s)| {
        matches!(
            s,
            Stmt::Store { tensor, indices, .. }
                if *tensor == init_tensor && indices.len() == 1 && indices[0] == PureExpr::Axis(*a2)
        )
    })
}

struct EarlyExitFor<'a> {
    prefix_lets: &'a [(StmtId, Stmt)],
    resolved_cond: PureExpr,
    then_block: &'a Block,
    then_next_exprs: Vec<PureExpr>,
}

fn subst_pure_expr(expr: &PureExpr, map: &HashMap<ValId, PureExpr>) -> PureExpr {
    match expr {
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => expr.clone(),
        PureExpr::Val(vid) => map.get(vid).cloned().unwrap_or_else(|| expr.clone()),
        PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
            op: *op,
            arg: Box::new(subst_pure_expr(arg, map)),
            dtype: *dtype,
        },
        PureExpr::Math { op, args, dtype } => PureExpr::Math {
            op: *op,
            args: args.iter().map(|a| subst_pure_expr(a, map)).collect(),
            dtype: *dtype,
        },
        PureExpr::Binary { op, lhs, rhs, dtype } => PureExpr::Binary {
            op: *op,
            lhs: Box::new(subst_pure_expr(lhs, map)),
            rhs: Box::new(subst_pure_expr(rhs, map)),
            dtype: *dtype,
        },
        PureExpr::Fma { a, b, c, dtype } => PureExpr::Fma {
            a: Box::new(subst_pure_expr(a, map)),
            b: Box::new(subst_pure_expr(b, map)),
            c: Box::new(subst_pure_expr(c, map)),
            dtype: *dtype,
        },
        PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
            arg: Box::new(subst_pure_expr(arg, map)),
            repr: *repr,
            dtype: *dtype,
        },
        PureExpr::Cast { arg, from, to } => PureExpr::Cast {
            arg: Box::new(subst_pure_expr(arg, map)),
            from: *from,
            to: *to,
        },
        PureExpr::Bitcast { arg, to } => PureExpr::Bitcast {
            arg: Box::new(subst_pure_expr(arg, map)),
            to: *to,
        },
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => PureExpr::Select {
            cond: Box::new(subst_pure_expr(cond, map)),
            then_val: Box::new(subst_pure_expr(then_val, map)),
            else_val: Box::new(subst_pure_expr(else_val, map)),
            dtype: *dtype,
        },
    }
}

fn pure_expr_mentions_axis(expr: &PureExpr, target: AxisId) -> bool {
    match expr {
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
        PureExpr::Axis(ax) => *ax == target,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_mentions_axis(arg, target),
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_expr_mentions_axis(a, target)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_mentions_axis(lhs, target) || pure_expr_mentions_axis(rhs, target)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_mentions_axis(a, target)
                || pure_expr_mentions_axis(b, target)
                || pure_expr_mentions_axis(c, target)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_mentions_axis(cond, target)
                || pure_expr_mentions_axis(then_val, target)
                || pure_expr_mentions_axis(else_val, target)
        }
    }
}

fn pure_expr_mentions_any_val(expr: &PureExpr, targets: &HashSet<ValId>) -> bool {
    match expr {
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
        PureExpr::Val(vid) => targets.contains(vid),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_mentions_any_val(arg, targets),
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_expr_mentions_any_val(a, targets)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_mentions_any_val(lhs, targets) || pure_expr_mentions_any_val(rhs, targets)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_mentions_any_val(a, targets)
                || pure_expr_mentions_any_val(b, targets)
                || pure_expr_mentions_any_val(c, targets)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_mentions_any_val(cond, targets)
                || pure_expr_mentions_any_val(then_val, targets)
                || pure_expr_mentions_any_val(else_val, targets)
        }
    }
}

/// Detect a sequential `Stmt::For` whose entire body is a guarded `Stmt::If`
/// (with empty `else_block`, plus optional pure `Stmt::Let`s before/after) where:
/// 1. When `cond` is false, no side effects execute and every carry is a strict
///    fixed point (`next_carry == carry`).
/// 2. `cond` depends on at least one carry and does NOT depend on the loop `axis`.
///
/// By induction, once `cond` becomes false, all remaining iterations are exact
/// no-ops, so lowering as `while (iter < limit && cond)` is strictly equivalent
/// while avoiding spinning through millions of dead iterations (e.g. `gathered_row`).
fn match_early_exit_for<'a>(
    axis: AxisId,
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    body: &'a Block,
) -> Option<EarlyExitFor<'a>> {
    if carries.is_empty() {
        return None;
    }
    let if_idx = body
        .stmts
        .iter()
        .position(|(_, s)| matches!(s, Stmt::If { .. }))?;
    let prefix_lets = &body.stmts[..if_idx];
    let suffix_lets = &body.stmts[if_idx + 1..];
    let mut prefix_map: HashMap<ValId, PureExpr> = HashMap::new();
    for (_, s) in prefix_lets {
        let Stmt::Let { dst, expr, .. } = s else {
            return None;
        };
        prefix_map.insert(*dst, subst_pure_expr(expr, &prefix_map));
    }
    for (_, s) in suffix_lets {
        if !matches!(s, Stmt::Let { .. }) {
            return None;
        }
    }
    let Stmt::If {
        cond,
        then_block,
        else_block,
        joins,
    } = &body.stmts[if_idx].1
    else {
        unreachable!()
    };
    if !else_block.stmts.is_empty() {
        return None;
    }
    let resolved_cond = subst_pure_expr(cond, &prefix_map);
    if pure_expr_mentions_axis(&resolved_cond, axis) {
        return None;
    }
    let carry_vids: HashSet<ValId> = carries.iter().map(|(v, _, _, _)| *v).collect();
    if !pure_expr_mentions_any_val(&resolved_cond, &carry_vids) {
        return None;
    }

    let mut else_map: HashMap<ValId, PureExpr> = prefix_map.clone();
    let mut then_map: HashMap<ValId, PureExpr> = HashMap::new();
    for (param, then_rv, else_rv) in joins {
        let (
            RegionParam::Scalar(jvid, _),
            RegionValue::Scalar(then_e, _),
            RegionValue::Scalar(else_e, _),
        ) = (param, then_rv, else_rv)
        else {
            return None;
        };
        else_map.insert(*jvid, subst_pure_expr(else_e, &prefix_map));
        then_map.insert(*jvid, then_e.clone());
    }
    for (_, s) in suffix_lets {
        let Stmt::Let { dst, expr, .. } = s else {
            unreachable!()
        };
        else_map.insert(*dst, subst_pure_expr(expr, &else_map));
        then_map.insert(*dst, subst_pure_expr(expr, &then_map));
    }

    let mut then_next_exprs = Vec::with_capacity(carries.len());
    for (cvid, _, _, next_expr) in carries {
        if subst_pure_expr(next_expr, &else_map) != PureExpr::Val(*cvid) {
            return None;
        }
        then_next_exprs.push(subst_pure_expr(next_expr, &then_map));
    }
    Some(EarlyExitFor {
        prefix_lets,
        resolved_cond,
        then_block,
        then_next_exprs,
    })
}

pub fn lower_block<B: SimtBuilder>(
    b: &B,
    block: &Block,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let read_set = LaunchReadSet::from_block(block, env);
    lower_block_in_scope(b, block, env, true, false, &read_set)
}

fn lower_block_in_scope<B: SimtBuilder>(
    b: &B,
    block: &Block,
    env: &LowerEnv<'_, B>,
    isolate_slab_cache: bool,
    defer_final_coop_barrier: bool,
    read_set: &LaunchReadSet,
) -> Result<(), String> {
    let saved_slab_cache = isolate_slab_cache.then(|| env.slab_cache_snapshot());
    let res = (|| {
        let lookup_storage = |tid: TensorId| env.ctx.index.tensor_storages().get(&tid).copied();
        let mut deferred_reads: std::collections::HashSet<seismic_loop_ir::StorageId> =
            std::collections::HashSet::new();
        let mut deferred_writes: std::collections::HashSet<seismic_loop_ir::StorageId> =
            std::collections::HashSet::new();
        let mut deferred_schedules: std::collections::HashMap<
            seismic_loop_ir::StorageId,
            Option<seismic_schedule::LanePrivateSchedule>,
        > = std::collections::HashMap::new();
        let mut has_deferred = false;
        for (idx, (sid, stmt)) in block.stmts.iter().enumerate() {
            if let Some(split_spec) = env.online_softmax_split() {
                if split_spec.role == seismic_schedule::OnlineSoftmaxSplitRole::Partial {
                    if split_spec.neg_inf_nan_finalizer_stmts.contains(sid) {
                        if has_deferred {
                            flush_coop_barrier(b, env);
                            deferred_reads.clear();
                            deferred_writes.clear();
                            deferred_schedules.clear();
                            has_deferred = false;
                        }
                        let s_cnt = eval_sym_expr_u32(b, &split_spec.split_count, env)?;
                        let is_multi_split = b.cmp_u32(SimtCmp::Gt, s_cnt, b.const_u32(1));
                        let before_scope = env.scope_snapshot();
                        let split_res = b.if_else(
                            is_multi_split,
                            |b| super::lower_online_softmax_split_neg_inf_sentinel(b, &split_spec, env),
                            |b| {
                                env.restore_scope(before_scope.clone());
                                lower_stmt_with_reads(b, stmt, env, false, read_set)
                            },
                        );
                        env.restore_scope(before_scope);
                        split_res?;
                        continue;
                    }
                    if split_spec.split0_only_stmts.contains(sid) {
                        if has_deferred {
                            flush_coop_barrier(b, env);
                            deferred_reads.clear();
                            deferred_writes.clear();
                            deferred_schedules.clear();
                            has_deferred = false;
                        }
                        let is_split0 = b.cmp_u32(SimtCmp::Eq, b.ctaid_z(), b.const_u32(0));
                        env.with_isolated_scope(|| {
                            b.if_else(
                                is_split0,
                                |b| lower_stmt_with_reads(b, stmt, env, false, read_set),
                                |_| Ok(()),
                            )
                        })?;
                        continue;
                    }
                }
            }
            if let Some((_, next_stmt)) = block.stmts.get(idx + 1) {
                if is_dead_init_overwritten_by_next(stmt, next_stmt, env) {
                    continue;
                }
            }
            if seismic_schedule::stmt_is_pure_memory_free_static(stmt) {
                lower_stmt_with_reads(b, stmt, env, false, read_set)?;
                continue;
            }
            if is_unconditional_cta_coop_for(stmt, env, b) {
                let Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    body,
                    ..
                } = stmt
                else {
                    unreachable!()
                };
                let profile = seismic_schedule::cta_coop_loop_storage_profile(
                    *axis,
                    start,
                    end,
                    step,
                    body,
                    &lookup_storage,
                );
                if has_deferred {
                    // Single-owner barrier-free check shared with
                    // `estimate_cta_coop_stmt_list_barriers`: disjoint storages
                    // OR identical lane-private schedules preserve visibility
                    // in single-thread program order without a CTA barrier.
                    let barrier_free = profile.as_ref().is_some_and(|(r, w, s)| {
                        seismic_schedule::cta_coop_accesses_barrier_free(
                            &deferred_reads,
                            &deferred_writes,
                            &deferred_schedules,
                            r,
                            w,
                            s,
                        )
                    });
                    if barrier_free {
                        env.set_last_stmt_was_barrier(true);
                    } else {
                        flush_coop_barrier(b, env);
                        deferred_reads.clear();
                        deferred_writes.clear();
                        deferred_schedules.clear();
                        has_deferred = false;
                    }
                }
                let next_mem = block.stmts[idx + 1..]
                    .iter()
                    .map(|(_, s)| s)
                    .find(|s| !seismic_schedule::stmt_is_pure_memory_free_static(s));
                let can_defer_trailing = match (&profile, next_mem) {
                    (Some((cur_r, cur_w, cur_s)), Some(next_s))
                        if is_unconditional_cta_coop_for(next_s, env, b) =>
                    {
                        let Stmt::For {
                            axis: na,
                            start: ns,
                            end: ne,
                            step: nst,
                            body: nb,
                            ..
                        } = next_s
                        else {
                            unreachable!()
                        };
                        seismic_schedule::cta_coop_loop_storage_profile(
                            *na,
                            ns,
                            ne,
                            nst,
                            nb,
                            &lookup_storage,
                        )
                        .is_some_and(|(nr, nw, ns_map)| {
                            seismic_schedule::cta_coop_accesses_barrier_free(
                                cur_r, cur_w, cur_s, &nr, &nw, &ns_map,
                            ) && (!has_deferred
                                || seismic_schedule::cta_coop_accesses_barrier_free(
                                    &deferred_reads,
                                    &deferred_writes,
                                    &deferred_schedules,
                                    &nr,
                                    &nw,
                                    &ns_map,
                                ))
                        })
                    }
                    (_, None) => defer_final_coop_barrier,
                    _ => false,
                };
                lower_stmt_with_reads(b, stmt, env, can_defer_trailing, read_set)?;
                if can_defer_trailing {
                    if let Some((cur_r, cur_w, cur_s)) = profile {
                        deferred_reads.extend(cur_r);
                        deferred_writes.extend(cur_w);
                        seismic_schedule::merge_deferred_schedules(&mut deferred_schedules, cur_s);
                    }
                    has_deferred = true;
                } else {
                    deferred_reads.clear();
                    deferred_writes.clear();
                    deferred_schedules.clear();
                    has_deferred = false;
                }
            } else {
                if has_deferred {
                    flush_coop_barrier(b, env);
                    deferred_reads.clear();
                    deferred_writes.clear();
                    deferred_schedules.clear();
                    has_deferred = false;
                }
                let is_last_mem = block.stmts[idx + 1..]
                    .iter()
                    .all(|(_, s)| seismic_schedule::stmt_is_pure_memory_free_static(s));
                lower_stmt_with_reads(
                    b,
                    stmt,
                    env,
                    defer_final_coop_barrier && is_last_mem,
                    read_set,
                )?;
            }
        }
        if has_deferred && !defer_final_coop_barrier {
            flush_coop_barrier(b, env);
        }
        Ok(())
    })();
    if let Some(saved) = saved_slab_cache {
        env.restore_slab_cache(saved);
    }
    res
}

/// Collect `(TensorId, AxisId)` slab row lookups executed unconditionally inside
/// `block` whose outer row index is a loop-invariant `AxisId` already bound in
/// `env` (and not shadowed by `excluded_axes`).
///
/// When `require_uniform_axis` is true (thread-strided / CTA-coop loops where
/// some lanes may execute 0 iterations), only CTA-uniform axes are collected so
fn sym_expr_provably_nonneg(expr: &SymExpr) -> bool {
    match expr {
        SymExpr::Const(c) => *c >= 0,
        SymExpr::Param(_) | SymExpr::Extent { .. } => true,
        SymExpr::Add(a, b) | SymExpr::Mul(a, b) | SymExpr::Max(a, b) | SymExpr::Min(a, b) => {
            sym_expr_provably_nonneg(a) && sym_expr_provably_nonneg(b)
        }
        SymExpr::FloorDiv(a, b) | SymExpr::CeilDiv(a, b) => {
            sym_expr_provably_nonneg(a) && sym_expr_provably_positive(b)
        }
        SymExpr::Sub(_, _) | SymExpr::Axis(_) => false,
    }
}

fn sym_expr_provably_positive(expr: &SymExpr) -> bool {
    match expr {
        SymExpr::Const(c) => *c > 0,
        SymExpr::Add(a, b) => {
            (sym_expr_provably_positive(a) && sym_expr_provably_nonneg(b))
                || (sym_expr_provably_nonneg(a) && sym_expr_provably_positive(b))
        }
        SymExpr::Mul(a, b) => sym_expr_provably_positive(a) && sym_expr_provably_positive(b),
        SymExpr::Max(a, b) => sym_expr_provably_positive(a) || sym_expr_provably_positive(b),
        SymExpr::CeilDiv(a, b) => sym_expr_provably_positive(a) && sym_expr_provably_positive(b),
        _ => false,
    }
}

fn sym_loop_provably_nonempty(start: &SymExpr, end: &SymExpr, step: &SymExpr) -> bool {
    if super::coop_primitives::static_loop_iters(start, end, step).is_some_and(|n| n > 0) {
        return true;
    }
    start.simplify() == SymExpr::Const(0)
        && matches!(step.simplify(), SymExpr::Const(s) if s > 0)
        && sym_expr_provably_positive(&end.simplify())
}

/// hoisting never dereferences a slab table entry for an inactive lane's
/// divergent row index.
fn collect_unconditional_invariant_slab_rows<B: SimtBuilder>(
    block: &Block,
    env: &LowerEnv<'_, B>,
    excluded_axes: &mut HashSet<AxisId>,
    require_uniform_axis: bool,
    seen: &mut HashSet<(TensorId, SlabRowKey)>,
    out: &mut Vec<(TensorId, SlabRowKey)>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load {
                tensor, indices, ..
            }
            | Stmt::Store {
                tensor, indices, ..
            }
            | Stmt::Atomic {
                tensor, indices, ..
            } => {
                if !env.ctx.abi.slab_rows_words.contains_key(tensor) {
                    continue;
                }
                let rk = match indices.first() {
                    Some(PureExpr::Axis(ax)) => {
                        if excluded_axes.contains(ax) || env.get_axis(*ax).is_none() {
                            continue;
                        }
                        if require_uniform_axis && env.is_axis_non_uniform(*ax) {
                            continue;
                        }
                        SlabRowKey::Axis(*ax)
                    }
                    Some(PureExpr::Val(vid)) => {
                        if require_uniform_axis || env.get_val(*vid).is_none() {
                            continue;
                        }
                        SlabRowKey::Val(*vid)
                    }
                    _ => continue,
                };
                if env
                    .state
                    .borrow()
                    .slab_row_cache
                    .contains_key(&(*tensor, rk))
                {
                    continue;
                }
                if seen.insert((*tensor, rk)) {
                    out.push((*tensor, rk));
                }
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                body,
                ..
            } => {
                if sym_loop_provably_nonempty(start, end, step) {
                    let inserted = excluded_axes.insert(*axis);
                    collect_unconditional_invariant_slab_rows(
                        body,
                        env,
                        excluded_axes,
                        require_uniform_axis,
                        seen,
                        out,
                    );
                    if inserted {
                        excluded_axes.remove(axis);
                    }
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                if let Some(const_cond) = try_eval_const_bool(cond, env, 32) {
                    let taken = if const_cond { then_block } else { else_block };
                    collect_unconditional_invariant_slab_rows(
                        taken,
                        env,
                        excluded_axes,
                        require_uniform_axis,
                        seen,
                        out,
                    );
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Repack { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

pub(super) fn collect_loop_invariant_slab_rows<B: SimtBuilder>(
    loop_axis: AxisId,
    body: &Block,
    env: &LowerEnv<'_, B>,
    require_uniform_axis: bool,
) -> Vec<(TensorId, SlabRowKey)> {
    use seismic_loop_ir::analysis::{block_effect_mask, EffectMask};
    // Even a constant nonempty trip count doesn't entitle us to dereference
    // the row table before a guarding check in this loop or a nested region.
    if env.ctx.abi.slab_rows_words.is_empty()
        || (env.ctx.abi.check_status_ordinal.is_some()
            && block_effect_mask(body).contains(EffectMask::MAY_FAIL))
    {
        return Vec::new();
    }
    let mut excluded_axes = HashSet::new();
    excluded_axes.insert(loop_axis);
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    collect_unconditional_invariant_slab_rows(
        body,
        env,
        &mut excluded_axes,
        require_uniform_axis,
        &mut seen,
        &mut out,
    );
    out
}

pub(super) fn hoist_slab_rows<B: SimtBuilder>(
    b: &B,
    candidates: &[(TensorId, SlabRowKey)],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    for &(tensor, rk) in candidates {
        let row_expr = match rk {
            SlabRowKey::Axis(ax) => PureExpr::Axis(ax),
            SlabRowKey::Val(vid) => PureExpr::Val(vid),
        };
        let _ = resolve_slab_row(b, tensor, &row_expr, env)?;
    }
    Ok(())
}

pub(super) fn lower_stmt<B: SimtBuilder>(
    b: &B,
    stmt: &Stmt,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let read_set = LaunchReadSet::from_stmt(stmt, env);
    lower_stmt_with_reads(b, stmt, env, false, &read_set)
}

pub(super) fn lower_stmt_inner<B: SimtBuilder>(
    b: &B,
    stmt: &Stmt,
    env: &LowerEnv<'_, B>,
    defer_trailing_coop_barrier: bool,
) -> Result<(), String> {
    let read_set = LaunchReadSet::from_stmt(stmt, env);
    lower_stmt_with_reads(b, stmt, env, defer_trailing_coop_barrier, &read_set)
}

fn lower_stmt_with_reads<B: SimtBuilder>(
    b: &B,
    stmt: &Stmt,
    env: &LowerEnv<'_, B>,
    defer_trailing_coop_barrier: bool,
    read_set: &LaunchReadSet,
) -> Result<(), String> {
    match stmt {
        Stmt::Let { dst, expr, .. } => {
            let val = eval_pure_expr(b, expr, env)?;
            let non_uniform = !env.is_cta_control_uniform() || !is_pure_expr_cta_uniform(expr, env);
            env.set_val_non_uniform(*dst, non_uniform);
            env.define_val(b, *dst, val)
        }
        Stmt::DivRem {
            dst,
            is_rem,
            lhs,
            rhs,
            dtype,
        } => {
            let non_uniform = !env.is_cta_control_uniform()
                || !is_pure_expr_cta_uniform(lhs, env)
                || !is_pure_expr_cta_uniform(rhs, env);
            env.set_val_non_uniform(*dst, non_uniform);
            match *dtype {
                dtype if env.exact_math && dtype.is_float() => {
                    let lf = eval_pure_expr_f32(b, lhs, env)?;
                    let rf = eval_pure_expr_f32(b, rhs, env)?;
                    let result = reference::div_rem(b, lf, rf, *is_rem, dtype)?;
                    env.define_val(b, *dst, TypedVal::F32(result))
                }
                DType::F32 if !*is_rem => {
                    let lf = eval_pure_expr_f32(b, lhs, env)?;
                    let rf = eval_pure_expr_f32(b, rhs, env)?;
                    env.define_val(b, *dst, TypedVal::F32(b.div_f32(lf, rf)))
                }
                DType::U32 => {
                    let lu = eval_pure_expr_u32(b, lhs, env)?;
                    let ru = eval_pure_expr_u32(b, rhs, env)?;
                    let const_rhs = const_u32_val(rhs, env.ctx);
                    let res = emit_divrem_u32(b, lu, ru, const_rhs, *is_rem)?;
                    env.define_val(b, *dst, TypedVal::U32(res))
                }
                DType::I32 => {
                    let lu = eval_pure_expr_u32(b, lhs, env)?;
                    let ru = eval_pure_expr_u32(b, rhs, env)?;
                    let const_rhs = const_i32_val(rhs, env.ctx);
                    let res = emit_divrem_i32(b, lu, ru, const_rhs, *is_rem)?;
                    env.define_val(b, *dst, TypedVal::I32(res))
                }
                DType::U64 => {
                    let lu = eval_pure_expr_u64(b, lhs, env)?;
                    let ru = eval_pure_expr_u64(b, rhs, env)?;
                    let const_rhs = const_u64_val(rhs, env.ctx);
                    let res = emit_divrem_u64(b, lu, ru, const_rhs, *is_rem)?;
                    env.define_val(b, *dst, TypedVal::U64(res))
                }
                DType::F32 | DType::F16 | DType::BF16 | DType::Bool => {
                    Err(format!("unsupported DivRem dtype {dtype:?} (is_rem={is_rem})"))
                }
            }
        }
        Stmt::Load {
            dst,
            tensor,
            indices,
            dtype,
            component,
            ..
        } => {
            let load_non_uniform = !env.is_cta_control_uniform()
                || !indices.iter().all(|ix| is_pure_expr_cta_uniform(ix, env));
            env.set_val_non_uniform(*dst, load_non_uniform);
            let is_read_only = env.ctx.index.tensor_role(*tensor) == Some(TensorRole::Input)
                || env.state.borrow().read_only_scratch_tensors.contains(tensor);
            if env.is_cta_coop_active() && !is_read_only {
                env.set_last_stmt_was_barrier(false);
            }
            if let Some(err) = env.ctx.abi.tensor_unsupported_reprs.get(tensor) {
                return Err(err.clone());
            }
            if let Some(format) = env.ctx.abi.tensor_formats.get(tensor) {
                match format.kind() {
                    RepresentationKind::Dense(_) => {
                        if let Some(role) = component {
                            return Err(format!(
                                "QuantizedComponent::{role:?} load from dense tensor {tensor:?} ('{}') is invalid",
                                format.name()
                            ));
                        }
                    }
                    RepresentationKind::PackedRows(_)
                    | RepresentationKind::External(_)
                    | RepresentationKind::Packed(_) => {
                        let loaded = load_quantized_elem(
                            b,
                            *tensor,
                            indices,
                            format,
                            *dtype,
                            *component,
                            env,
                        )?;
                        return env.define_val(b, *dst, loaded);
                    }
                }
            } else if let Some(role) = component {
                return Err(format!(
                    "QuantizedComponent::{role:?} load from tensor {tensor:?} missing OperandFormat"
                ));
            }
            if indices.len() == 1 {
                let const_slot = match &indices[0] {
                    PureExpr::Const(ReferenceScalar::U32(i)) => Some(*i as usize),
                    PureExpr::Const(ReferenceScalar::I32(i)) if *i >= 0 => Some(*i as usize),
                    _ => None,
                };
                if let Some(slot) = const_slot {
                    if let Some(reg) = env.reg_u32_slot_override(*tensor, slot) {
                        return env.define_val(b, *dst, TypedVal::U32(reg));
                    }
                }
            }
            if let Some(reg) = env.reg_f32_scalar_override(*tensor) {
                return env.define_val(b, *dst, TypedVal::F32(reg));
            }
            if let Some((smem_base, prefix_dims)) = env.shared_override_for_tensor(*tensor) {
                let elem_byte_off = compute_shared_byte_offset_from(
                    b,
                    *tensor,
                    &indices[prefix_dims..],
                    prefix_dims,
                    env,
                )?;
                let smem_addr = b.add_u32(smem_base, elem_byte_off);
                let loaded = load_shared_typed(
                    b,
                    smem_addr,
                    *dtype,
                    env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                )?;
                return env.define_val(b, *dst, loaded);
            }
            if let Some(layout) = env.launch_scratch.filter(|_| !env.is_external_tensor(*tensor)) {
                if let Some(shared) = layout.intra_stage_shared_slot_for_tensor(*tensor) {
                    let elem_byte_off = compute_shared_byte_offset_from(
                        b,
                        *tensor,
                        &indices[shared.cta_direct_prefix_dims..],
                        shared.cta_direct_prefix_dims,
                        env,
                    )?;
                    let smem_addr = env.dag_shared_slot_addr(
                        b,
                        layout.scratch_smem_bytes(),
                        shared.shared_slot.byte_offset,
                        elem_byte_off,
                    );
                    let loaded = load_shared_typed(
                        b,
                        smem_addr,
                        *dtype,
                        env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                    )?;
                    return env.define_val(b, *dst, loaded);
                }
                if let Some(alloc) = layout.placement_for_tensor(*tensor) {
                    if layout.effective_launch_idx() == alloc.producer_launch {
                        if alloc.local_forwarding == Some(ScratchTier::Shared) {
                            if let Some(slot) = alloc.shared_slot {
                                let elem_byte_off =
                                    compute_shared_byte_offset_from(b, *tensor, indices, 0, env)?;
                                let smem_addr = env.dag_shared_slot_addr(
                                    b,
                                    layout.scratch_smem_bytes(),
                                    slot.byte_offset,
                                    elem_byte_off,
                                );
                                let loaded = load_shared_typed(
                                    b,
                                    smem_addr,
                                    *dtype,
                                    env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                                )?;
                                return env.define_val(b, *dst, loaded);
                            }
                        } else if alloc.local_forwarding == Some(ScratchTier::Registers) {
                            let storage_dtype = env.ctx.abi.tensor_dtypes.get(tensor).copied();
                            if let Some(v) = env.get_reg_tensor(*tensor) {
                                let loaded = match (v, *dtype, storage_dtype) {
                                    (TypedVal::F16(u), DType::F32, _) => {
                                        TypedVal::F32(b.cvt_f16_to_f32(u))
                                    }
                                    (TypedVal::BF16(u), DType::F32, _) => {
                                        TypedVal::F32(b.cvt_bf16_to_f32(u))
                                    }
                                    (TypedVal::F32(f), DType::F16, _) => {
                                        TypedVal::F16(b.cvt_f32_to_f16(f))
                                    }
                                    (TypedVal::F32(f), DType::BF16, _) => {
                                        TypedVal::BF16(b.cvt_f32_to_bf16(f))
                                    }
                                    _ => v,
                                };
                                return env.define_val(b, *dst, loaded);
                            }
                            if indices.is_empty() {
                                if let Some(val_id) = alloc.key.ssa() {
                                    if let Some(v) = env.get_val(val_id) {
                                        return env.define_val(b, *dst, v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let (base, byte_off) = resolve_tensor_access(b, *tensor, indices, env)?;
            let loaded = load_global_typed(
                b,
                base,
                byte_off,
                *dtype,
                env.ctx.abi.tensor_dtypes.get(tensor).copied(),
            );
            env.define_val(b, *dst, loaded)
        }
        Stmt::Store {
            tensor,
            indices,
            value,
            ..
        } => {
            if let Some(err) = env.ctx.abi.tensor_unsupported_reprs.get(tensor) {
                return Err(err.clone());
            }
            if let Some(format) = env.ctx.abi.tensor_formats.get(tensor) {
                match format.kind() {
                    RepresentationKind::Dense(_) => {}
                    RepresentationKind::PackedRows(_)
                    | RepresentationKind::External(_)
                    | RepresentationKind::Packed(_) => {
                        return Err(format!(
                            "Stmt::Store cannot write dense scalar into non-dense tensor {tensor:?} ('{}')",
                            format.name()
                        ));
                    }
                }
            }
            if indices.len() == 1 {
                let const_slot = match &indices[0] {
                    PureExpr::Const(ReferenceScalar::U32(i)) => Some(*i as usize),
                    PureExpr::Const(ReferenceScalar::I32(i)) if *i >= 0 => Some(*i as usize),
                    _ => None,
                };
                if let Some(slot) = const_slot {
                    if let Some(reg) = env.reg_u32_slot_override(*tensor, slot) {
                        let val_u = eval_pure_expr_u32(b, value, env)?;
                        b.assign_u32(reg, val_u);
                        return Ok(());
                    }
                }
            }
            if let Some(reg) = env.reg_f32_scalar_override(*tensor) {
                let val_f = eval_pure_expr_f32(b, value, env)?;
                b.assign_f32(reg, val_f);
                return Ok(());
            }
            let cta_coop_guard = env.is_cta_coop_active();
            if let Some((smem_base, prefix_dims)) = env.shared_override_for_tensor(*tensor) {
                let val = eval_pure_expr(b, value, env)?;
                let shared_byte_off = compute_shared_byte_offset_from(
                    b,
                    *tensor,
                    &indices[prefix_dims..],
                    prefix_dims,
                    env,
                )?;
                let smem_addr = b.add_u32(smem_base, shared_byte_off);
                let storage_dtype = env.ctx.abi.tensor_dtypes.get(tensor).copied();
                if cta_coop_guard {
                    if !env.last_stmt_was_barrier() {
                        super::coop_primitives::coop_barrier_shared(b, env);
                    }
                    let is_leader = coop_is_leader(b, env);
                    b.if_else(
                        is_leader,
                        |b| store_shared_typed(b, smem_addr, val, storage_dtype),
                        |_| Ok(()),
                    )?;
                    super::coop_primitives::coop_barrier_shared(b, env);
                    env.set_last_stmt_was_barrier(true);
                } else {
                    store_shared_typed(b, smem_addr, val, storage_dtype)?;
                }
                return Ok(());
            }
            if let Some(layout) = env.launch_scratch.filter(|_| !env.is_external_tensor(*tensor)) {
                if let Some(shared) = layout.intra_stage_shared_slot_for_tensor(*tensor) {
                    let val = eval_pure_expr(b, value, env)?;
                    let shared_byte_off = compute_shared_byte_offset_from(
                        b,
                        *tensor,
                        &indices[shared.cta_direct_prefix_dims..],
                        shared.cta_direct_prefix_dims,
                        env,
                    )?;
                    let smem_addr = env.dag_shared_slot_addr(
                        b,
                        layout.scratch_smem_bytes(),
                        shared.shared_slot.byte_offset,
                        shared_byte_off,
                    );
                    let storage_dtype = env.ctx.abi.tensor_dtypes.get(tensor).copied();
                    let emit_stores = |b: &B| -> Result<(), String> {
                        store_shared_typed(b, smem_addr, val, storage_dtype)?;
                        if shared.write_through_global {
                            if shared.cta_direct_prefix_dims == 0 {
                                let base = env.buf_base(b, *tensor)?;
                                let global_byte_off =
                                    compute_byte_offset_from(b, *tensor, indices, 0, env)?;
                                store_global_typed(b, base, global_byte_off, val, storage_dtype)?;
                            } else {
                                let (base, global_byte_off) =
                                    resolve_tensor_access(b, *tensor, indices, env)?;
                                store_global_typed(b, base, global_byte_off, val, storage_dtype)?;
                            }
                        }
                        Ok(())
                    };
                    if cta_coop_guard {
                        let shared_only = !shared.write_through_global
                            || !global_tensor_needs_intra_launch_barrier(*tensor, env, read_set);
                        if !env.last_stmt_was_barrier() {
                            if shared_only {
                                super::coop_primitives::coop_barrier_shared(b, env);
                            } else {
                                coop_barrier(b, env);
                            }
                        }
                        let is_leader = coop_is_leader(b, env);
                        b.if_else(is_leader, emit_stores, |_| Ok(()))?;
                        if shared_only {
                            super::coop_primitives::coop_barrier_shared(b, env);
                        } else {
                            coop_barrier(b, env);
                        }
                        env.set_last_stmt_was_barrier(true);
                    } else {
                        emit_stores(b)?;
                    }
                    return Ok(());
                }
                if let Some(alloc) = layout.placement_for_tensor(*tensor) {
                    let val = eval_pure_expr(b, value, env)?;
                    let elem_byte_off = compute_byte_offset_from(b, *tensor, indices, 0, env)?;
                    let has_external_slot = layout.external_slot_for_alloc(alloc).is_some();
                    let needs_global_barrier = has_external_slot
                        && global_tensor_needs_intra_launch_barrier(*tensor, env, read_set);
                    let mut wrote_any = false;
                    let mut wrote_shared = false;
                    let mut wrote_global_needing_barrier = false;
                    if layout.effective_launch_idx() == alloc.producer_launch {
                        if alloc.local_forwarding == Some(ScratchTier::Shared) {
                            if let Some(slot) = alloc.shared_slot {
                                let shared_byte_off =
                                    compute_shared_byte_offset_from(b, *tensor, indices, 0, env)?;
                                let smem_addr = env.dag_shared_slot_addr(
                                    b,
                                    layout.scratch_smem_bytes(),
                                    slot.byte_offset,
                                    shared_byte_off,
                                );
                                if cta_coop_guard {
                                    if !env.last_stmt_was_barrier() {
                                        if needs_global_barrier {
                                            coop_barrier(b, env);
                                        } else {
                                            super::coop_primitives::coop_barrier_shared(b, env);
                                        }
                                    }
                                    let is_leader = coop_is_leader(b, env);
                                    b.if_else(
                                        is_leader,
                                        |b| {
                                            store_shared_typed(
                                                b,
                                                smem_addr,
                                                val,
                                                env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                                            )
                                        },
                                        |_| Ok(()),
                                    )?;
                                } else {
                                    store_shared_typed(
                                        b,
                                        smem_addr,
                                        val,
                                        env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                                    )?;
                                }
                                wrote_any = true;
                                wrote_shared = true;
                            }
                        } else if alloc.local_forwarding == Some(ScratchTier::Registers) {
                            let storage_dtype = env.ctx.abi.tensor_dtypes.get(tensor).copied();
                            let stored = match (val, storage_dtype) {
                                (TypedVal::F32(f), Some(DType::F16)) => {
                                    TypedVal::F16(b.cvt_f32_to_f16(f))
                                }
                                (TypedVal::F32(f), Some(DType::BF16)) => {
                                    TypedVal::BF16(b.cvt_f32_to_bf16(f))
                                }
                                _ => val,
                            };
                            env.insert_reg_tensor(*tensor, stored);
                            if indices.is_empty() {
                                if let Some(val_id) = alloc.key.ssa() {
                                    env.insert_val(val_id, val);
                                }
                            }
                            wrote_any = true;
                        }
                    }
                    if has_external_slot {
                        let base = env.buf_base(b, *tensor)?;
                        if cta_coop_guard {
                            if needs_global_barrier
                                && !wrote_shared
                                && !env.last_stmt_was_barrier()
                            {
                                coop_barrier(b, env);
                            }
                            let is_leader = coop_is_leader(b, env);
                            b.if_else(
                                is_leader,
                                |b| {
                                    store_global_typed(
                                        b,
                                        base,
                                        elem_byte_off,
                                        val,
                                        env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                                    )
                                },
                                |_| Ok(()),
                            )?;
                        } else {
                            store_global_typed(
                                b,
                                base,
                                elem_byte_off,
                                val,
                                env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                            )?;
                        }
                        wrote_any = true;
                        if needs_global_barrier {
                            wrote_global_needing_barrier = true;
                        }
                    }
                    if wrote_any {
                        if cta_coop_guard {
                            if wrote_global_needing_barrier {
                                coop_barrier(b, env);
                                env.set_last_stmt_was_barrier(true);
                            } else if wrote_shared {
                                super::coop_primitives::coop_barrier_shared(b, env);
                                env.set_last_stmt_was_barrier(true);
                            }
                        }
                        return Ok(());
                    }
                }
            }
            let (base, byte_off) = resolve_tensor_access(b, *tensor, indices, env)?;
            let val = eval_pure_expr(b, value, env)?;
            if cta_coop_guard {
                let needs_barrier =
                    global_tensor_needs_intra_launch_barrier(*tensor, env, read_set);
                if needs_barrier && !env.last_stmt_was_barrier() {
                    coop_barrier(b, env);
                }
                let is_leader = coop_is_leader(b, env);
                b.if_else(
                    is_leader,
                    |b| {
                        store_global_typed(
                            b,
                            base,
                            byte_off,
                            val,
                            env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                        )
                    },
                    |_| Ok(()),
                )?;
                if needs_barrier {
                    coop_barrier(b, env);
                    env.set_last_stmt_was_barrier(true);
                }
            } else {
                store_global_typed(
                    b,
                    base,
                    byte_off,
                    val,
                    env.ctx.abi.tensor_dtypes.get(tensor).copied(),
                )?;
            }
            Ok(())
        }
        Stmt::Repack {
            op,
            src,
            dst,
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => lower_repack_stmt(
            b,
            *op,
            *src,
            *dst,
            src_batch_indices,
            src_byte_offset.as_ref(),
            dst_batch_indices,
            row_unit.as_ref(),
            k_unit,
            env,
        ),
        Stmt::Atomic {
            dst_val,
            op,
            tensor,
            indices,
            args,
            scope,
            dtype,
            slot_view,
            ..
        } => {
            let (base, byte_off) = resolve_tensor_access(b, *tensor, indices, env)?;
            let mem_scope = map_sync_scope(*scope);
            match op {
                AtomicOp::LoadAcquireU64 => {
                    // Lane-0 broadcast through CTA barriers is sound ONLY when:
                    // 1. Full CTA participates (`is_cta_wide_coop_active()`),
                    // 2. Control flow is CTA-uniform (`is_cta_control_uniform()`),
                    // 3. Address indices are CTA-uniform (no `tid`/lane dependence).
                    let indices_cta_uniform =
                        indices.iter().all(|ix| is_pure_expr_cta_uniform(ix, env));
                    let broadcast_smem = if env.is_cta_wide_coop_active()
                        && env.is_cta_control_uniform()
                        && indices_cta_uniform
                        && !env.ctx.abi.awaited_tensors.contains(tensor)
                        && env.block_dim_x(b)
                            >= SubgroupGeom::from_builder(b).size().saturating_mul(2)
                    {
                        env.cta_reduce_smem_base()
                    } else {
                        None
                    };
                    let v = if let Some(smem_base) = broadcast_smem {
                        // Broadcast acquire load from lane 0 across the CTA so every
                        // thread observes the exact same value even if the host updates
                        // the record map concurrently (prevents divergent barriers).
                        b.barrier_shared();
                        let is_t0 = b.cmp_u32(SimtCmp::Eq, b.tid_x(), b.const_u32(0));
                        b.if_else(
                            is_t0,
                            |b| {
                                let raw = b.load_acquire_u64(mem_scope, base, byte_off)?;
                                let lo = b.cvt_u64_to_u32(raw);
                                let hi = b.cvt_u64_to_u32(b.shr_u64(raw, b.const_u32(32)));
                                b.st_shared_u32(smem_base, lo);
                                b.st_shared_u32(b.add_u32(smem_base, b.const_u32(4)), hi);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        b.barrier_explicit(
                            crate::ExecScope::Workgroup,
                            mem_scope,
                            crate::MemOrder::AcqRel,
                            crate::MemDomain::SharedAndDevice,
                        );
                        let lo = b.ld_shared_u32(smem_base);
                        let hi = b.ld_shared_u32(b.add_u32(smem_base, b.const_u32(4)));
                        b.barrier_shared();
                        let lo64 = b.cvt_u32_to_u64(lo);
                        let hi64 = b.mul_u64(b.cvt_u32_to_u64(hi), b.const_u64(1u64 << 32));
                        b.add_base_u64(hi64, lo64)
                    } else {
                        b.load_acquire_u64(mem_scope, base, byte_off)?
                    };
                    env.set_val_non_uniform(*dst_val, broadcast_smem.is_none());
                    env.define_val(b, *dst_val, TypedVal::U64(v))
                }
                AtomicOp::StoreReleaseU64 => {
                    let val_expr = args
                        .first()
                        .ok_or_else(|| "StoreReleaseU64 requires value operand".to_string())?;
                    let val = eval_pure_expr_u64(b, val_expr, env)?;
                    b.store_release_u64(mem_scope, base, byte_off, val)?;
                    let non_uniform = !env.is_cta_control_uniform()
                        || !is_pure_expr_cta_uniform(val_expr, env);
                    env.set_val_non_uniform(*dst_val, non_uniform);
                    env.define_val(b, *dst_val, TypedVal::U64(val))
                }
                AtomicOp::AwaitSlot => {
                    let q_expr = args
                        .first()
                        .ok_or_else(|| "AwaitSlot requires step sequence operand".to_string())?;
                    let q = eval_pure_expr_u64(b, q_expr, env)?;
                    let off_req = byte_off;
                    let off_ans = b.add_u32(byte_off, b.const_u32(8));
                    let off_pulse = b.add_u32(byte_off, b.const_u32(16));
                    let off_expired = b.add_u32(byte_off, b.const_u32(24));
                    let indices_uniform = indices.iter().all(|ix| is_pure_expr_cta_uniform(ix, env));
                    let q_uniform = is_pure_expr_cta_uniform(q_expr, env);
                    let cta_uniform = env.is_cta_control_uniform()
                        && env.is_cta_wide_coop_active()
                        && indices_uniform
                        && q_uniform;
                    // Single-owner physical slot layout proof: validates 8-byte
                    // alignment, mandatory 16-byte `(request, answer)` record in
                    // BOTH the physical tensor and the logical view (`slot_view`),
                    // and watchdog eligibility (write permission + `>= 32` bytes
                    // remaining in both physical and logical view).
                    let watchdog = prove_slot_layout(
                        b,
                        *tensor,
                        indices,
                        slot_view.as_ref(),
                        true,
                        true,
                        env,
                    )?;
                    let succeeded = super::emit_slot_wait_with_watchdog(
                        b,
                        base,
                        off_req,
                        off_ans,
                        off_pulse,
                        off_expired,
                        q,
                        None,
                        watchdog,
                        env.ctx.policy.supports_in_dispatch_host_poll,
                        if cta_uniform {
                            super::WaitParticipation::Inline
                        } else {
                            super::WaitParticipation::Independent
                        },
                        env,
                    )?;
                    env.set_val_non_uniform(*dst_val, !cta_uniform);
                    env.define_val(b, *dst_val, TypedVal::Pred(succeeded))
                }
                AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                    env.set_val_non_uniform(*dst_val, true);
                    let val_expr = args
                        .first()
                        .ok_or_else(|| format!("AtomicOp::{op:?} requires value operand"))?;
                    let val = eval_pure_expr_u32(b, val_expr, env)?;
                    let rmw = match (op, dtype) {
                        (AtomicOp::Add, _) => AtomicRmw::AddU32,
                        (AtomicOp::Max, DType::I32) => AtomicRmw::MaxS32,
                        (AtomicOp::Max, _) => AtomicRmw::MaxU32,
                        (AtomicOp::Min, DType::I32) => AtomicRmw::MinS32,
                        (AtomicOp::Min, _) => AtomicRmw::MinU32,
                        _ => unreachable!(),
                    };
                    let old = b.atomic_rmw_u32(rmw, mem_scope, base, byte_off, val, None)?;
                    env.define_val(b, *dst_val, TypedVal::U32(old))
                }
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            if let Some(const_cond) = try_eval_const_bool(cond, env, 16) {
                let taken = if const_cond { then_block } else { else_block };
                let before_vals = env.state.borrow().vals.clone();
                // Compile-time-constant `If` emits no branch; `taken` executes
                // unconditionally in the current dominating block so hoisted
                // slab row/div entries stay live for sibling statements.
                lower_block_in_scope(b, taken, env, false, defer_trailing_coop_barrier, read_set)?;
                let mut joined_vals = Vec::with_capacity(joins.len());
                for (param, then_yld, else_yld) in joins {
                    match *param {
                        RegionParam::Scalar(vid, dtype) => {
                            let yld = if const_cond { then_yld } else { else_yld };
                            if let RegionValue::Scalar(expr, _) = yld {
                                let v = eval_pure_expr_typed(b, expr, dtype, env)?;
                                joined_vals.push((vid, v));
                            }
                        }
                        RegionParam::Tensor(tid) => {
                            return Err(format!(
                                "unmaterialized Stmt::If tensor join on {tid:?} reached SIMT lowering"
                            ));
                        }
                    }
                }
                env.retain_slab_cache_for_vals(&before_vals);
                env.state.borrow_mut().vals = before_vals;
                for (vid, v) in joined_vals {
                    env.define_val(b, vid, v)?;
                }
                return Ok(());
            }
            let pred = eval_pure_expr_pred(b, cond, env)?;
            // Allocate mutable join cells BEFORE branching so both arms assign into them.
            let mut join_cells = Vec::with_capacity(joins.len());
            for (param, _, _) in joins {
                match *param {
                    RegionParam::Scalar(vid, dtype) => {
                        let cell = alloc_zero_cell(b, dtype)?;
                        join_cells.push(Some((vid, dtype, cell)));
                    }
                    RegionParam::Tensor(tid) => {
                        return Err(format!(
                            "unmaterialized Stmt::If tensor join on {tid:?} reached SIMT lowering"
                        ));
                    }
                }
            }

            // True structured `if_else`: guarded loads inside `then_block` / `else_block`
            // execute ONLY on their taken branch and are NEVER hoisted into `Select`.
            // Isolate branch-local `ValId` bindings so values defined or lazily resolved
            // in `then_block` never leak into `else_block` or after the join.
            let cond_cta_uniform =
                env.is_cta_control_uniform() && is_pure_expr_cta_uniform(cond, env);
            let before_scope = env.scope_snapshot();
            let before_barrier = env.last_stmt_was_barrier();
            let mut then_ended_barrier = false;
            let mut else_ended_barrier = false;
            let mut then_join_nu = vec![!cond_cta_uniform; join_cells.len()];
            let mut else_join_nu = vec![!cond_cta_uniform; join_cells.len()];
            if !cond_cta_uniform {
                env.enter_non_uniform_control();
            }
            let arm_defer = defer_trailing_coop_barrier && joins.is_empty();
            let if_res = b.if_else(
                pred,
                |b| {
                    env.set_last_stmt_was_barrier(before_barrier);
                    lower_block_in_scope(b, then_block, env, true, arm_defer, read_set)?;
                    for ((slot, (_, then_yld, _)), nu) in
                        join_cells.iter().zip(joins.iter()).zip(then_join_nu.iter_mut())
                    {
                        if let (Some((_, dtype, cell)), RegionValue::Scalar(expr, _)) = (slot, then_yld) {
                            if !is_pure_expr_cta_uniform(expr, env) {
                                *nu = true;
                            }
                            let v = eval_pure_expr_typed(b, expr, *dtype, env)?;
                            assign_mutable_cell(b, *cell, v)?;
                        }
                    }
                    then_ended_barrier = env.last_stmt_was_barrier();
                    Ok(())
                },
                |b| {
                    env.restore_scope(before_scope.clone());
                    env.set_last_stmt_was_barrier(before_barrier);
                    lower_block_in_scope(b, else_block, env, true, arm_defer, read_set)?;
                    for ((slot, (_, _, else_yld)), nu) in
                        join_cells.iter().zip(joins.iter()).zip(else_join_nu.iter_mut())
                    {
                        if let (Some((_, dtype, cell)), RegionValue::Scalar(expr, _)) = (slot, else_yld) {
                            if !is_pure_expr_cta_uniform(expr, env) {
                                *nu = true;
                            }
                            let v = eval_pure_expr_typed(b, expr, *dtype, env)?;
                            assign_mutable_cell(b, *cell, v)?;
                        }
                    }
                    else_ended_barrier = env.last_stmt_was_barrier();
                    Ok(())
                },
            );
            if !cond_cta_uniform {
                env.exit_non_uniform_control();
            }
            env.restore_scope(before_scope);
            if_res?;
            if env.is_cta_coop_active() {
                env.set_last_stmt_was_barrier(then_ended_barrier && else_ended_barrier);
            }

            for ((slot, t_nu), e_nu) in join_cells
                .into_iter()
                .zip(then_join_nu)
                .zip(else_join_nu)
            {
                if let Some(slot) = slot {
                    env.set_val_non_uniform(slot.0, t_nu || e_nu);
                    env.define_val(b, slot.0, slot.2)?;
                }
            }
            Ok(())
        }
        Stmt::For {
            axis,
            start,
            end,
            step,
            parallel,
            carries,
            body,
            ..
        } => {
            if let (SymExpr::Const(lo), SymExpr::Const(hi), SymExpr::Const(st)) = (start, end, step)
            {
                if *st > 0 && *lo >= *hi {
                    for (vid, dtype, init_expr, _) in carries {
                        let v = eval_pure_expr_typed(b, init_expr, *dtype, env)?;
                        env.define_val(b, *vid, v)?;
                    }
                    return Ok(());
                }
            }
            let mut init_u = eval_sym_expr_u32(b, start, env)?;
            let mut limit_u = eval_sym_expr_u32(b, end, env)?;
            let mut effective_static_iters = super::coop_primitives::static_loop_iters(start, end, step);
            if let Some(split_spec) = env.online_softmax_split() {
                if split_spec.role == seismic_schedule::OnlineSoftmaxSplitRole::Partial
                    && *axis == split_spec.split_token_axis
                    && carries.is_empty()
                    && matches!(step, SymExpr::Const(1))
                {
                    let zero_u = b.const_u32(0);
                    let one_u = b.const_u32(1);
                    let has_work = b.cmp_u32(SimtCmp::Lt, init_u, limit_u);
                    let raw_len = b.sub_u32(limit_u, init_u);
                    let len = b.selp_u32(raw_len, zero_u, has_work);
                    let s_cnt = eval_sym_expr_u32(b, &split_spec.split_count, env)?;
                    let s_cnt_safe = b.max_u32(s_cnt, one_u);
                    // Overflow-free `ceil_div(len, s_cnt_safe)` in u32 (zero `div.u64`):
                    //   len == 0 ? 0 : ((len - 1) / s_cnt_safe) + 1.
                    let len_nonzero = b.cmp_u32(SimtCmp::Gt, len, zero_u);
                    let len_m1 = b.sub_u32(b.max_u32(len, one_u), one_u);
                    let chunk_pos = b.add_u32(b.div_u32(len_m1, s_cnt_safe), one_u);
                    let chunk = b.selp_u32(chunk_pos, zero_u, len_nonzero);
                    // Overflow-free 64-bit split range clamped against `len` before narrowing to u32.
                    let len64 = b.cvt_u32_to_u64(len);
                    let chunk64 = b.cvt_u32_to_u64(chunk);
                    let off64 = b.mul_u64(b.cvt_u32_to_u64(b.ctaid_z()), chunk64);
                    let off_in = b.cmp_u64(SimtCmp::Lt, off64, len64);
                    let start_clamped = b.selp_u32(b.cvt_u64_to_u32(off64), len, off_in);
                    let end64 = b.add_base_u64(b.cvt_u32_to_u64(start_clamped), chunk64);
                    let end_in = b.cmp_u64(SimtCmp::Lt, end64, len64);
                    let end_clamped = b.selp_u32(b.cvt_u64_to_u32(end64), len, end_in);
                    limit_u = b.add_u32(init_u, end_clamped);
                    init_u = b.add_u32(init_u, start_clamped);
                    // Partition bounds depend on `ctaid_z` at runtime, so the un-narrowed
                    // `(start, end)` trip count is no longer valid for this partition.
                    effective_static_iters = None;
                }
            }
            if carries.is_empty() {
                if let Some(sg) = env.warp_tiled_axis_subgroup(*axis) {
                    let bdx = env.block_dim_x(b);
                    let warps_per_cta = (bdx / sg).max(1);
                    let warp_id = b.shr_u32(b.tid_x(), b.const_u32(sg.trailing_zeros()));
                    let cta_x = env
                        .cta_grid_strided_ordinal(GpuAxisDim::X)
                        .map(|o| b.cvt_u64_to_u32(o))
                        .unwrap_or_else(|| b.ctaid_x());
                    let coord = b.add_u32(
                        b.mul_u32(cta_x, b.const_u32(warps_per_cta)),
                        warp_id,
                    );
                    let ge_start = b.cmp_u32(SimtCmp::Ge, coord, init_u);
                    let lt_end = b.cmp_u32(SimtCmp::Lt, coord, limit_u);
                    let in_bounds = b.and_pred(ge_start, lt_end);
                    let prev_ax = env.get_axis(*axis);
                    let (prev_cta, prev_warp, prev_bs, prev_bar) = {
                        let s = env.state.borrow();
                        (
                            s.cta_coop_mode,
                            s.warp_coop_mode,
                            s.in_block_stride,
                            s.last_stmt_was_barrier,
                        )
                    };
                    let res = env.with_isolated_scope(|| {
                        b.if_else(
                            in_bounds,
                            |b| {
                                env.insert_axis(*axis, coord);
                                {
                                    let mut s = env.state.borrow_mut();
                                    s.cta_coop_mode = true;
                                    s.warp_coop_mode = true;
                                    s.in_block_stride = false;
                                    s.last_stmt_was_barrier = true;
                                }
                                lower_block_in_scope(b, body, env, true, false, read_set)
                            },
                            |_| Ok(()),
                        )
                    });
                    env.restore_axis(*axis, prev_ax);
                    {
                        let mut s = env.state.borrow_mut();
                        s.cta_coop_mode = prev_cta;
                        s.warp_coop_mode = prev_warp;
                        s.in_block_stride = prev_bs;
                        s.last_stmt_was_barrier = prev_bar;
                    }
                    return res;
                }
            }
            if carries.is_empty() && env.is_block_stride_axis(*axis) {
                if effective_static_iters.is_some_and(|n| n > 0) {
                    let hoist = collect_loop_invariant_slab_rows(*axis, body, env, true);
                    hoist_slab_rows(b, &hoist, env)?;
                }
                let step_u = eval_sym_expr_u32(b, step, env)?;
                let tid = b.tid_x();
                let bdx = env.block_dim_x(b);
                let prev_ax = env.get_axis(*axis);
                let prev_ax_nu = env.is_axis_non_uniform(*axis);
                let unroll_hint = if env.is_block_stride_barrier_axis(*axis) {
                    Some(1)
                } else {
                    None
                };
                env.set_axis_non_uniform(*axis, true);
                env.enter_non_uniform_control();
                let res = env.with_isolated_scope(|| {
                    super::coop_primitives::strided_for_loop_u32_static(
                        b,
                        init_u,
                        limit_u,
                        step,
                        step_u,
                        tid,
                        bdx,
                        unroll_hint,
                        effective_static_iters,
                        |b, iter_val| {
                            env.insert_axis(*axis, iter_val);
                            lower_block_in_scope(b, body, env, true, false, read_set)
                        },
                    )
                });
                env.exit_non_uniform_control();
                env.restore_axis(*axis, prev_ax);
                env.set_axis_non_uniform(*axis, prev_ax_nu);
                if res.is_ok() && env.is_block_stride_barrier_axis(*axis) && env.block_dim_x(b) > 1 {
                    b.barrier();
                }
                return res;
            }
            if carries.is_empty() && env.is_parallel_axis(*axis) {
                let coord = env.get_axis(*axis).ok_or_else(|| {
                    format!("parallel axis {axis:?} must be bound before lowering Stmt::For")
                })?;
                let ge_start = b.cmp_u32(SimtCmp::Ge, coord, init_u);
                let lt_end = b.cmp_u32(SimtCmp::Lt, coord, limit_u);
                let mut in_bounds = b.and_pred(ge_start, lt_end);
                match step {
                    SymExpr::Const(1) => {}
                    SymExpr::Const(c) if *c <= 0 => {
                        return Err(format!("parallel Stmt::For requires positive step, got {c}"));
                    }
                    SymExpr::Const(c) if (*c as u32).is_power_of_two() => {
                        let delta = b.sub_u32(coord, init_u);
                        let rem = b.and_u32(delta, b.const_u32((*c as u32) - 1));
                        let aligned = b.cmp_u32(SimtCmp::Eq, rem, b.const_u32(0));
                        in_bounds = b.and_pred(in_bounds, aligned);
                    }
                    _ => {
                        let step_u = eval_sym_expr_u32(b, step, env)?;
                        let delta = b.sub_u32(coord, init_u);
                        let rem = b.rem_u32(delta, step_u);
                        let aligned = b.cmp_u32(SimtCmp::Eq, rem, b.const_u32(0));
                        in_bounds = b.and_pred(in_bounds, aligned);
                    }
                }
                let par_uniform = env.is_cta_control_uniform()
                    && !env.is_axis_non_uniform(*axis)
                    && is_sym_expr_cta_uniform(start, env)
                    && is_sym_expr_cta_uniform(end, env)
                    && is_sym_expr_cta_uniform(step, env);
                if !par_uniform {
                    env.enter_non_uniform_control();
                }
                let res = env.with_isolated_scope(|| {
                    b.if_else(
                        in_bounds,
                        |b| {
                            lower_block_in_scope(
                                b,
                                body,
                                env,
                                true,
                                defer_trailing_coop_barrier,
                                read_set,
                            )
                        },
                        |_| Ok(()),
                    )
                });
                if !par_uniform {
                    env.exit_non_uniform_control();
                }
                return res;
            }
            if env.is_cta_coop_active() && env.block_dim_x(b) > 1 {
                if env.is_cta_wide_coop_active() {
                    let sg = SubgroupGeom::from_builder(b);
                    let bdx = env.block_dim_x(b);
                    let reduction_order = env.state.borrow().root_execution_mode.reduction_order();
                    if bdx > sg.size()
                        && bdx % sg.size() == 0
                        && is_warp_coop_parallel_for(
                            *axis,
                            end,
                            *parallel,
                            carries,
                            body,
                            reduction_order,
                            env.ctx,
                        )
                    {
                        if !env.last_stmt_was_barrier() {
                            b.barrier();
                        }
                        if effective_static_iters.is_some_and(|n| n > 0) {
                            let hoist = collect_loop_invariant_slab_rows(*axis, body, env, true);
                            hoist_slab_rows(b, &hoist, env)?;
                        }
                        let step_u = eval_sym_expr_u32(b, step, env)?;
                        let warp_id = sg.subgroup_id(b, b.tid_x());
                        let num_warps = bdx / sg.size();
                        let prev_ax = env.get_axis(*axis);
                        env.set_warp_coop_mode(true);
                        let res = env.with_isolated_scope(|| {
                            super::coop_primitives::strided_for_loop_u32_static(
                                b,
                                init_u,
                                limit_u,
                                step,
                                step_u,
                                warp_id,
                                num_warps,
                                Some(1),
                                effective_static_iters,
                                |b, iter_val| {
                                    env.set_last_stmt_was_barrier(false);
                                    env.insert_axis(*axis, iter_val);
                                    lower_block_in_scope(b, body, env, true, false, read_set)
                                },
                            )
                        });
                        env.set_warp_coop_mode(false);
                        env.restore_axis(*axis, prev_ax);
                        res?;
                        if !defer_trailing_coop_barrier {
                            b.barrier();
                            env.set_last_stmt_was_barrier(true);
                        }
                        return Ok(());
                    }
                }
                if is_cta_coop_parallel_for(*axis, end, *parallel, carries, body)
                    && !block_has_nested_parallel_for(body)
                {
                    let shared_only = super::coop_primitives::block_stores_only_shared(body, env);
                    let writes_read_global =
                        !shared_only && block_writes_any_read_global(body, env, read_set);
                    if !env.last_stmt_was_barrier() {
                        if shared_only || !env.cta_dirty_global() {
                            super::coop_primitives::coop_barrier_shared(b, env);
                        } else {
                            coop_barrier(b, env);
                            env.set_cta_dirty_global(false);
                        }
                    }
                    let step_u = eval_sym_expr_u32(b, step, env)?;
                    let (lane, stride) = coop_lane_and_stride(b, env);
                    let hoist = collect_loop_invariant_slab_rows(*axis, body, env, true);
                    let prev_ax = env.get_axis(*axis);
                    env.set_in_block_stride(true);
                    let res = if !hoist.is_empty() && effective_static_iters.is_some_and(|n| n > 0)
                    {
                        hoist_slab_rows(b, &hoist, env)?;
                        env.with_isolated_scope(|| {
                            super::coop_primitives::strided_for_loop_u32_static(
                                b,
                                init_u,
                                limit_u,
                                step,
                                step_u,
                                lane,
                                stride,
                                Some(1),
                                effective_static_iters,
                                |b, iter_val| {
                                    env.insert_axis(*axis, iter_val);
                                    lower_block_in_scope(b, body, env, true, false, read_set)
                                },
                            )
                        })
                    } else if !hoist.is_empty()
                        && is_sym_expr_cta_uniform(start, env)
                        && is_sym_expr_cta_uniform(end, env)
                    {
                        let has_iters = b.cmp_u32(SimtCmp::Lt, init_u, limit_u);
                        env.with_isolated_scope(|| {
                            b.if_else(
                                has_iters,
                                |b| {
                                    hoist_slab_rows(b, &hoist, env)?;
                                    super::coop_primitives::strided_for_loop_u32_static(
                                        b,
                                        init_u,
                                        limit_u,
                                        step,
                                        step_u,
                                        lane,
                                        stride,
                                        Some(1),
                                        effective_static_iters,
                                        |b, iter_val| {
                                            env.insert_axis(*axis, iter_val);
                                            lower_block_in_scope(
                                                b, body, env, true, false, read_set,
                                            )
                                        },
                                    )
                                },
                                |_| Ok(()),
                            )
                        })
                    } else {
                        env.with_isolated_scope(|| {
                            super::coop_primitives::strided_for_loop_u32_static(
                                b,
                                init_u,
                                limit_u,
                                step,
                                step_u,
                                lane,
                                stride,
                                Some(1),
                                effective_static_iters,
                                |b, iter_val| {
                                    env.insert_axis(*axis, iter_val);
                                    lower_block_in_scope(b, body, env, true, false, read_set)
                                },
                            )
                        })
                    };
                    env.set_in_block_stride(false);
                    env.restore_axis(*axis, prev_ax);
                    res?;
                    if writes_read_global {
                        env.set_cta_dirty_global(true);
                    }
                    if !defer_trailing_coop_barrier {
                        if !writes_read_global {
                            super::coop_primitives::coop_barrier_shared(b, env);
                        } else {
                            coop_barrier(b, env);
                            env.set_cta_dirty_global(false);
                        }
                        env.set_last_stmt_was_barrier(true);
                    }
                    return Ok(());
                }
                if !carries.is_empty() {
                    if effective_static_iters.is_some_and(|n| n > 0) {
                        let hoist = collect_loop_invariant_slab_rows(*axis, body, env, true);
                        hoist_slab_rows(b, &hoist, env)?;
                    }
                    if try_lower_cta_coop_carry_for(
                        b, *axis, start, init_u, limit_u, end, step, carries, body, env,
                    )? {
                        return Ok(());
                    }
                }
            }
            let step_u = eval_sym_expr_u32(b, step, env)?;

            if let Some(early_exit) = match_early_exit_for(*axis, carries, body) {
                let seq_loop_uniform = env.is_cta_control_uniform()
                    && is_sym_expr_cta_uniform(start, env)
                    && is_sym_expr_cta_uniform(end, env)
                    && is_sym_expr_cta_uniform(step, env);
                let (prescanned_nu_carries, while_ctrl_nu) = prescan_loop_non_uniform_carries(
                    env,
                    !seq_loop_uniform,
                    Some((*axis, !seq_loop_uniform)),
                    carries,
                    None,
                    Some(&early_exit.resolved_cond),
                    body,
                );
                let loop_nu = !seq_loop_uniform || while_ctrl_nu;
                let mut carry_cells = Vec::with_capacity(carries.len());
                for (vid, dtype, init_expr, _) in carries {
                    let init_val = eval_pure_expr_typed(b, init_expr, *dtype, env)?;
                    let cell = alloc_mutable_cell(b, init_val)?;
                    env.insert_val(*vid, cell);
                    env.set_val_non_uniform(
                        *vid,
                        prescanned_nu_carries.contains(vid)
                            || loop_nu
                            || !is_pure_expr_cta_uniform(init_expr, env),
                    );
                    carry_cells.push((*vid, *dtype, cell));
                }

                let iter_var = b.alloc_u32(init_u);
                let prev_ax = env.get_axis(*axis);
                let prev_ax_nu = env.is_axis_non_uniform(*axis);
                env.set_axis_non_uniform(*axis, loop_nu);
                let coop_active = env.is_cta_coop_active();
                let entered_nu = loop_nu && env.is_cta_control_uniform();
                if entered_nu {
                    env.enter_non_uniform_control();
                }
                let res = env.with_isolated_scope(|| {
                    b.while_loop(
                        |b| {
                            if coop_active {
                                env.set_last_stmt_was_barrier(false);
                            }
                            let in_bounds = b.cmp_u32(SimtCmp::Lt, iter_var, limit_u);
                            let guard = eval_pure_expr_pred(b, &early_exit.resolved_cond, env)?;
                            Ok(b.and_pred(in_bounds, guard))
                        },
                        |b| {
                            if coop_active {
                                env.set_last_stmt_was_barrier(false);
                            }
                            env.insert_axis(*axis, iter_var);
                            for (_, p_stmt) in early_exit.prefix_lets {
                                lower_stmt_with_reads(b, p_stmt, env, false, read_set)?;
                            }
                            lower_block_in_scope(b, early_exit.then_block, env, true, false, read_set)?;
                            let mut next_vals = Vec::with_capacity(carry_cells.len());
                            for ((vid, dtype, _), next_expr) in
                                carry_cells.iter().zip(early_exit.then_next_exprs.iter())
                            {
                                if loop_nu || !is_pure_expr_cta_uniform(next_expr, env) {
                                    env.set_val_non_uniform(*vid, true);
                                }
                                next_vals.push(eval_pure_expr_typed(b, next_expr, *dtype, env)?);
                            }
                            for ((vid, _, cell), next_val) in
                                carry_cells.iter().zip(next_vals.into_iter())
                            {
                                assign_mutable_cell(b, *cell, next_val)?;
                                env.insert_val(*vid, *cell);
                            }
                            let next_iter = b.add_u32(iter_var, step_u);
                            b.assign_u32(iter_var, next_iter);
                            Ok(())
                        },
                    )
                });
                if entered_nu {
                    env.exit_non_uniform_control();
                }
                env.restore_axis(*axis, prev_ax);
                env.set_axis_non_uniform(*axis, prev_ax_nu);
                if coop_active {
                    env.set_last_stmt_was_barrier(false);
                }
                res?;
                for (vid, _, cell) in carry_cells {
                    env.define_val(b, vid, cell)?;
                }
                return Ok(());
            }

            let seq_loop_uniform = env.is_cta_control_uniform()
                && is_sym_expr_cta_uniform(start, env)
                && is_sym_expr_cta_uniform(end, env)
                && is_sym_expr_cta_uniform(step, env);
            let (prescanned_nu_carries, _) = prescan_loop_non_uniform_carries(
                env,
                !seq_loop_uniform,
                Some((*axis, !seq_loop_uniform)),
                carries,
                None,
                None,
                body,
            );
            let mut carry_cells = Vec::with_capacity(carries.len());
            for (vid, dtype, init_expr, _) in carries {
                let init_val = eval_pure_expr_typed(b, init_expr, *dtype, env)?;
                let cell = alloc_mutable_cell(b, init_val)?;
                env.insert_val(*vid, cell);
                env.set_val_non_uniform(
                    *vid,
                    prescanned_nu_carries.contains(vid)
                        || !seq_loop_uniform
                        || !is_pure_expr_cta_uniform(init_expr, env),
                );
                carry_cells.push((*vid, *dtype, cell));
            }

            let prev_ax = env.get_axis(*axis);
            let prev_ax_nu = env.is_axis_non_uniform(*axis);
            env.set_axis_non_uniform(*axis, !seq_loop_uniform);
            let coop_active = env.is_cta_coop_active();
            let seq_unroll = if coop_active { Some(1) } else { None };
            let preserve_loop_barrier = coop_active
                && env.block_dim_x(b) > 1
                && carries.is_empty()
                && block_ends_with_coop_barrier(body, env, b);
            if preserve_loop_barrier && !env.last_stmt_was_barrier() {
                flush_coop_barrier(b, env);
            }
            let seq_hoist = collect_loop_invariant_slab_rows(*axis, body, env, false);
            if !seq_hoist.is_empty() && effective_static_iters.is_some_and(|n| n > 0) {
                hoist_slab_rows(b, &seq_hoist, env)?;
            }
            if !seq_loop_uniform {
                env.enter_non_uniform_control();
            }
            let emit_seq_loop = |b: &B| -> Result<(), String> {
                b.for_loop_u32(init_u, limit_u, step_u, seq_unroll, |b, iter_val| {
                    if coop_active {
                        env.set_last_stmt_was_barrier(preserve_loop_barrier);
                    }
                    env.insert_axis(*axis, iter_val);
                    lower_block_in_scope(b, body, env, true, false, read_set)?;
                    let mut next_vals = Vec::with_capacity(carries.len());
                    for ((vid, dtype, _), (_, _, _, next_expr)) in
                        carry_cells.iter().zip(carries.iter())
                    {
                        if !seq_loop_uniform || !is_pure_expr_cta_uniform(next_expr, env) {
                            env.set_val_non_uniform(*vid, true);
                        }
                        next_vals.push(eval_pure_expr_typed(b, next_expr, *dtype, env)?);
                    }
                    for ((vid, _, cell), next_val) in carry_cells.iter().zip(next_vals) {
                        assign_mutable_cell(b, *cell, next_val)?;
                        env.insert_val(*vid, *cell);
                    }
                    Ok(())
                })
            };
            let res = env.with_isolated_scope(|| {
                if !seq_hoist.is_empty()
                    && effective_static_iters.is_none()
                    && (!preserve_loop_barrier || seq_loop_uniform)
                {
                    let has_iters = b.cmp_u32(SimtCmp::Lt, init_u, limit_u);
                    b.if_else(
                        has_iters,
                        |b| {
                            hoist_slab_rows(b, &seq_hoist, env)?;
                            emit_seq_loop(b)
                        },
                        |_| Ok(()),
                    )
                } else {
                    emit_seq_loop(b)
                }
            });
            if !seq_loop_uniform {
                env.exit_non_uniform_control();
            }
            env.restore_axis(*axis, prev_ax);
            env.set_axis_non_uniform(*axis, prev_ax_nu);
            if coop_active {
                env.set_last_stmt_was_barrier(preserve_loop_barrier);
            }
            res?;
            for (vid, _, cell) in carry_cells {
                env.define_val(b, vid, cell)?;
            }
            Ok(())
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            let (prescanned_nu_carries, while_ctrl_nu) = prescan_loop_non_uniform_carries(
                env,
                !env.is_cta_control_uniform(),
                None,
                carries,
                Some(cond_block),
                Some(cond),
                body,
            );
            let mut carry_cells = Vec::with_capacity(carries.len());
            for (vid, dtype, init_expr, _) in carries {
                let init_val = eval_pure_expr_typed(b, init_expr, *dtype, env)?;
                let cell = alloc_mutable_cell(b, init_val)?;
                env.insert_val(*vid, cell);
                env.set_val_non_uniform(
                    *vid,
                    prescanned_nu_carries.contains(vid)
                        || !env.is_cta_control_uniform()
                        || !is_pure_expr_cta_uniform(init_expr, env),
                );
                carry_cells.push((*vid, *dtype, cell));
            }

            let coop_active = env.is_cta_coop_active();
            let cond_cta_uniform = std::cell::Cell::new(!while_ctrl_nu);
            let entered_while_nu = while_ctrl_nu && env.is_cta_control_uniform();
            if entered_while_nu {
                env.enter_non_uniform_control();
            }
            let res = env.with_isolated_scope(|| {
                b.while_loop(
                    |b| {
                        if coop_active {
                            env.set_last_stmt_was_barrier(false);
                        }
                        lower_block_in_scope(b, cond_block, env, true, false, read_set)?;
                        // Update any carry cell whose value was produced inside `cond_block`
                        // (e.g. awaited `LoadAcquireU64` polling) so the final observed value
                        // survives in `cell` on the exiting iteration when `body` does not run.
                        for ((vid, dtype, cell), (_, _, _, next_expr)) in
                            carry_cells.iter().zip(carries.iter())
                        {
                            if matches!(next_expr, PureExpr::Val(v) if v == vid) {
                                let next_val = eval_pure_expr_typed(b, next_expr, *dtype, env)?;
                                assign_mutable_cell(b, *cell, next_val)?;
                            }
                        }
                        cond_cta_uniform.set(
                            !while_ctrl_nu
                                && env.is_cta_control_uniform()
                                && is_pure_expr_cta_uniform(cond, env),
                        );
                        eval_pure_expr_pred(b, cond, env)
                    },
                    |b| {
                        if coop_active {
                            env.set_last_stmt_was_barrier(false);
                        }
                        let cond_uni = cond_cta_uniform.get();
                        if !cond_uni {
                            env.enter_non_uniform_control();
                        }
                        let body_res = (|| -> Result<(), String> {
                            lower_block_in_scope(b, body, env, true, false, read_set)?;
                            let mut next_vals = Vec::with_capacity(carries.len());
                            for ((vid, dtype, _), (_, _, _, next_expr)) in
                                carry_cells.iter().zip(carries.iter())
                            {
                                if !cond_uni || !is_pure_expr_cta_uniform(next_expr, env) {
                                    env.set_val_non_uniform(*vid, true);
                                }
                                next_vals.push(eval_pure_expr_typed(b, next_expr, *dtype, env)?);
                            }
                            for ((vid, _, cell), next_val) in carry_cells.iter().zip(next_vals) {
                                assign_mutable_cell(b, *cell, next_val)?;
                                env.insert_val(*vid, *cell);
                            }
                            Ok(())
                        })();
                        if !cond_uni {
                            env.exit_non_uniform_control();
                        }
                        body_res
                    },
                )
            });
            if entered_while_nu {
                env.exit_non_uniform_control();
            }
            if coop_active {
                env.set_last_stmt_was_barrier(false);
            }
            res?;
            for (vid, _, cell) in carry_cells {
                env.define_val(b, vid, cell)?;
            }
            Ok(())
        }
        Stmt::Check { cond, code } => {
            let ordinal = env.ctx.abi.check_status_ordinal
                .ok_or("checked invocation lacks its status buffer")?;
            assert_ne!(*code, 0, "zero is reserved for successful completion");
            let valid = eval_pure_expr_pred(b, cond, env)?;
            let status = b.load_buf_base(ordinal);
            // The host reads the aggregate after launch completion. No lane
            // polls another lane's status or suppresses its independent work.
            b.if_else(
                valid,
                |_| Ok(()),
                |b| {
                    let checks = env.ctx.index.checks();
                    let (slot, axes) = checks.site(*code);
                    let axis = |id| env.get_axis(seismic_loop_ir::AxisId(id))
                        .ok_or_else(|| format!("unbound logical check axis {id}"));
                    if checks.stride() == 0 {
                        let mut rank = b.const_u32(0);
                        for &(id, radix) in axes {
                            rank = b.add_u32(b.mul_u32(rank, b.const_u32(radix)), axis(id)?);
                        }
                        b.atomic_rmw_u32(crate::AtomicRmw::MaxU32, MemScope::Device,
                            status, b.const_u32(slot * 4), b.sub_u32(b.const_u32(u32::MAX), rank), None)?;
                    } else {
                        let index = b.atomic_rmw_u32(crate::AtomicRmw::AddU32, MemScope::Device,
                            status, b.const_u32(0), b.const_u32(1), None)?;
                        let base = b.mul_u32(index, b.const_u32(checks.stride() * 4));
                        b.st_global_u32(status, b.add_u32(base, b.const_u32(4)), b.const_u32(*code));
                        for i in 0..checks.stride()-1 {
                            let coord = match axes.get(i as usize) {
                                Some(&(id,_)) => axis(id)?,
                                None => b.const_u32(0),
                            };
                            b.st_global_u32(status, b.add_u32(base, b.const_u32(8 + i * 4)), coord);
                        }
                    }
                    Ok(())
                },
            )?;
            b.exit_unless(valid)
        }
        Stmt::Return { .. } => Ok(()),
    }
}

pub(super) fn eval_pure_expr<B: SimtBuilder>(
    b: &B,
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
) -> Result<TypedVal<B>, String> {
    match expr {
        PureExpr::Const(sc) => Ok(match *sc {
            ReferenceScalar::F32(bits) => TypedVal::F32(b.const_f32(f32::from_bits(bits))),
            ReferenceScalar::U32(v) => TypedVal::U32(b.const_u32(v)),
            ReferenceScalar::I32(v) => TypedVal::I32(b.const_u32(v as u32)),
            ReferenceScalar::U64(v) => TypedVal::U64(b.const_u64(v)),
            ReferenceScalar::Bool(v) => TypedVal::Pred(b.const_pred(v)),
            ReferenceScalar::F16(_) => {
                TypedVal::F16(b.cvt_f32_to_f16(b.const_f32(sc.to_f64() as f32)))
            }
            ReferenceScalar::BF16(bits) => {
                TypedVal::BF16(b.cvt_f32_to_bf16(b.const_f32(f32::from_bits(u32::from(bits) << 16))))
            }
        }),
        PureExpr::Val(vid) => env.resolve_val(b, *vid),
        PureExpr::Axis(aid) => {
            let v = env
                .get_axis(*aid)
                .ok_or_else(|| format!("unbound axis {aid:?} in PureExpr"))?;
            Ok(TypedVal::U32(v))
        }
        PureExpr::Extent { tensor, axis } => {
            let v = eval_sym_expr_u32(
                b,
                &SymExpr::Extent {
                    tensor: *tensor,
                    axis: *axis,
                },
                env,
            )?;
            Ok(TypedVal::U32(v))
        }
        PureExpr::Unary { op, arg, dtype } => {
            let v = eval_pure_expr(b, arg, env)?;
            match (op, v, dtype) {
                (UnaryOp::Neg, TypedVal::F32(f), _) => {
                    let bits = b.xor_u32(b.bitcast_f32_to_u32(f), b.const_u32(1 << 31));
                    Ok(TypedVal::F32(b.bitcast_u32_to_f32(bits)))
                }
                (UnaryOp::Neg, TypedVal::U32(u), _) => {
                    Ok(TypedVal::U32(b.sub_u32(b.const_u32(0), u)))
                }
                (UnaryOp::Neg, TypedVal::I32(u), _) => {
                    Ok(TypedVal::I32(b.sub_u32(b.const_u32(0), u)))
                }
                (UnaryOp::BitNot, TypedVal::U32(u), _) => Ok(TypedVal::U32(b.not_u32(u))),
                (UnaryOp::BitNot, TypedVal::I32(u), _) => Ok(TypedVal::I32(b.not_u32(u))),
                (UnaryOp::Not, TypedVal::Pred(p), _) => {
                    let bits = pred_to_u32(b, p);
                    Ok(TypedVal::Pred(b.cmp_u32(SimtCmp::Eq, bits, b.const_u32(0))))
                }
                (UnaryOp::Not, TypedVal::U32(u), DType::Bool)
                | (UnaryOp::Not, TypedVal::I32(u), DType::Bool) => {
                    Ok(TypedVal::Pred(b.cmp_u32(SimtCmp::Eq, u, b.const_u32(0))))
                }
                (UnaryOp::Not, TypedVal::U32(u), _) => Ok(TypedVal::U32(b.not_u32(u))),
                (UnaryOp::Not, TypedVal::I32(u), _) => Ok(TypedVal::I32(b.not_u32(u))),
                _ => Err(format!("unsupported Unary {op:?} on {v:?}")),
            }
        }
        PureExpr::Math { op, args, dtype } => match dtype {
            DType::I32 => {
                let mut u_args = Vec::with_capacity(args.len());
                for a in args {
                    u_args.push(eval_pure_expr_u32(b, a, env)?);
                }
                let res = match (op, u_args.as_slice()) {
                    (PureMathOp::Max, [x, y]) => b.max_i32(*x, *y),
                    (PureMathOp::Min, [x, y]) => b.min_i32(*x, *y),
                    (PureMathOp::Abs, [x]) => b.max_i32(*x, b.sub_u32(b.const_u32(0), *x)),
                    _ => {
                        return Err(format!(
                            "unsupported I32 PureMathOp::{op:?} with {} args",
                            u_args.len()
                        ));
                    }
                };
                Ok(TypedVal::I32(res))
            }
            DType::U32 => {
                let mut u_args = Vec::with_capacity(args.len());
                for a in args {
                    u_args.push(eval_pure_expr_u32(b, a, env)?);
                }
                let res = match (op, u_args.as_slice()) {
                    (PureMathOp::Max, [x, y]) => b.max_u32(*x, *y),
                    (PureMathOp::Min, [x, y]) => {
                        let lt = b.cmp_u32(SimtCmp::Lt, *x, *y);
                        b.selp_u32(*x, *y, lt)
                    }
                    (PureMathOp::Abs, [x]) => *x,
                    _ => {
                        return Err(format!(
                            "unsupported U32 PureMathOp::{op:?} with {} args",
                            u_args.len()
                        ));
                    }
                };
                Ok(TypedVal::U32(res))
            }
            DType::U64 => {
                let mut u_args = Vec::with_capacity(args.len());
                for a in args {
                    u_args.push(eval_pure_expr_u64(b, a, env)?);
                }
                let res = match (op, u_args.as_slice()) {
                    (PureMathOp::Max, [x, y]) => {
                        let cell = b.alloc_u64(*y);
                        let gt = b.cmp_u64(SimtCmp::Gt, *x, *y);
                        b.if_else(
                            gt,
                            |b| {
                                b.assign_u64(cell, *x);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        cell
                    }
                    (PureMathOp::Min, [x, y]) => {
                        let cell = b.alloc_u64(*y);
                        let lt = b.cmp_u64(SimtCmp::Lt, *x, *y);
                        b.if_else(
                            lt,
                            |b| {
                                b.assign_u64(cell, *x);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        cell
                    }
                    (PureMathOp::Abs, [x]) => *x,
                    _ => {
                        return Err(format!(
                            "unsupported U64 PureMathOp::{op:?} with {} args",
                            u_args.len()
                        ));
                    }
                };
                Ok(TypedVal::U64(res))
            }
            DType::F32 | DType::F16 | DType::BF16 => {
                let mut f_args = Vec::with_capacity(args.len());
                for a in args {
                    f_args.push(eval_pure_expr_f32(b, a, env)?);
                }
                if env.exact_math {
                    return reference::math(b, *op, &f_args, *dtype).map(TypedVal::F32);
                }
                let res = match (op, f_args.as_slice()) {
                    (PureMathOp::Max, [x, y]) => b.max_f32(*x, *y),
                    (PureMathOp::Min, [x, y]) => {
                        let nx = b.mul_f32(*x, b.const_f32(-1.0));
                        let ny = b.mul_f32(*y, b.const_f32(-1.0));
                        b.mul_f32(b.max_f32(nx, ny), b.const_f32(-1.0))
                    }
                    (PureMathOp::Exp2, [x]) => b.exp2_f32(*x),
                    (PureMathOp::Exp, [x]) => {
                        let log2_e = b.const_f32(std::f32::consts::LOG2_E);
                        b.exp2_f32(b.mul_f32(*x, log2_e))
                    }
                    (PureMathOp::Log, [x]) => b.log_f32(*x),
                    (PureMathOp::Cos, [x]) => b.cos_f32(*x),
                    (PureMathOp::Sin, [x]) => b.sin_f32(*x),
                    (PureMathOp::Rsqrt, [x]) => b.rsqrt_f32(*x),
                    (PureMathOp::Sqrt, [x]) => b.sqrt_f32(*x),
                    (PureMathOp::Tanh, [x]) => {
                        // Overflow-safe tanh(x) = copysign((1 - exp(-2|x|)) / (1 + exp(-2|x|)), x).
                        let bits = b.bitcast_f32_to_u32(*x);
                        let sign_bit = b.and_u32(bits, b.const_u32(0x8000_0000));
                        let abs_x = b.bitcast_u32_to_f32(b.and_u32(bits, b.const_u32(0x7FFF_FFFF)));
                        let neg2_log2_e = b.const_f32(-2.0 * std::f32::consts::LOG2_E);
                        let e = b.exp2_f32(b.mul_f32(abs_x, neg2_log2_e));
                        let one = b.const_f32(1.0);
                        let num = b.add_f32(one, b.mul_f32(e, b.const_f32(-1.0)));
                        let den = b.add_f32(one, e);
                        let mag = b.div_f32(num, den);
                        b.bitcast_u32_to_f32(b.or_u32(b.bitcast_f32_to_u32(mag), sign_bit))
                    }
                    (PureMathOp::Abs, [x]) => {
                        let bits = b.bitcast_f32_to_u32(*x);
                        b.bitcast_u32_to_f32(b.and_u32(bits, b.const_u32(0x7FFF_FFFF)))
                    }
                    (PureMathOp::Rint, [x]) => {
                        // Exact IEEE-754 round-to-nearest-even via signed 2^23 magic bias:
                        // for |x| < 2^23, (x + copysign(2^23, x)) - copysign(2^23, x);
                        // for |x| >= 2^23, x is already integral (or Inf/NaN).
                        let bits = b.bitcast_f32_to_u32(*x);
                        let sign = b.and_u32(bits, b.const_u32(0x8000_0000));
                        let abs_bits = b.and_u32(bits, b.const_u32(0x7FFF_FFFF));
                        let small = b.cmp_u32(SimtCmp::Lt, abs_bits, b.const_u32(0x4B00_0000));
                        let magic = b.bitcast_u32_to_f32(b.or_u32(sign, b.const_u32(0x4B00_0000)));
                        let neg_magic = b.mul_f32(magic, b.const_f32(-1.0));
                        let rounded = b.add_f32(b.add_f32(*x, magic), neg_magic);
                        b.selp_f32(rounded, *x, small)
                    }
                    _ => return Err(format!("unsupported PureMathOp::{op:?} with {} args", f_args.len())),
                };
                Ok(TypedVal::F32(res))
            }
            DType::Bool => Err(format!("unsupported Bool PureMathOp::{op:?}")),
        },
        PureExpr::Binary { op, lhs, rhs, dtype } => {
            eval_binary(b, *op, lhs, rhs, *dtype, env)
        }
        PureExpr::Fma { a, b: b_expr, c, dtype } => {
            let fa = eval_pure_expr_f32(b, a, env)?;
            let fb = eval_pure_expr_f32(b, b_expr, env)?;
            let fc = eval_pure_expr_f32(b, c, env)?;
            if env.exact_math {
                return reference::fma(b, fa, fb, fc, *dtype).map(TypedVal::F32);
            }
            Ok(TypedVal::F32(b.fma_f32(fa, fb, fc)))
        }
        PureExpr::RoundTo { arg, repr, dtype } => {
            let value = eval_pure_expr_f32(b, arg, env)?;
            let storage = representation_info(*repr).decoded;
            let round = |v, ty| reference::round_to(b, v, ty, env.exact_math);
            // A wider consumer still observes the producer's storage precision.
            let stored = round(value, storage)?;
            Ok(TypedVal::F32(if storage == *dtype {
                stored
            } else {
                round(stored, *dtype)?
            }))
        }
        PureExpr::Cast { arg, from, to } => {
            let v = eval_pure_expr(b, arg, env)?;
            if from == to {
                return Ok(v);
            }
            // Dense F16/BF16 loads and explicit narrowing casts preserve the
            // raw storage bits. RoundTo already returns a widened F32, so
            // only the raw variants need a conversion at this cast site.
            if matches!(from, DType::F32 | DType::F16 | DType::BF16) {
                let f = match (from, v) {
                    (DType::F32, TypedVal::F32(f)) => f,
                    (DType::F16, TypedVal::F16(h)) => b.cvt_f16_to_f32(h),
                    (DType::BF16, TypedVal::BF16(h)) => b.cvt_bf16_to_f32(h),
                    (DType::F16 | DType::BF16, TypedVal::F32(f)) => f,
                    _ => {
                        return Err(format!(
                            "unsupported PureExpr::Cast from {from:?} to {to:?}"
                        ));
                    }
                };
                return match to {
                    DType::F32 => Ok(TypedVal::F32(f)),
                    DType::F16 => Ok(TypedVal::F16(b.cvt_f32_to_f16(f))),
                    DType::BF16 => Ok(TypedVal::BF16(b.cvt_f32_to_bf16(f))),
                    DType::I32 => Ok(TypedVal::I32(f32_to_i32_rz(b, f))),
                    DType::U32 => Ok(TypedVal::U32(f32_to_u32_rz(b, f))),
                    DType::U64 => Ok(TypedVal::U64(f32_to_u64_rz(b, f))),
                    DType::Bool => Ok(TypedVal::Pred(cmp_f32_ordered(
                        b,
                        SimtCmp::Ne,
                        f,
                        b.const_f32(0.0),
                    ))),
                };
            }
            match (from, to, v) {
                (DType::I32, DType::F32, TypedVal::S32(s)) => Ok(TypedVal::F32(b.cvt_s32_to_f32(s))),
                (DType::I32, DType::F32, TypedVal::I32(u))
                | (DType::I32, DType::F32, TypedVal::U32(u)) => {
                    Ok(TypedVal::F32(i32_bits_to_f32(b, u)))
                }
                (DType::I32, DType::F16, TypedVal::S32(s)) => {
                    Ok(TypedVal::F16(b.cvt_f32_to_f16(b.cvt_s32_to_f32(s))))
                }
                (DType::I32, DType::F16, TypedVal::I32(u))
                | (DType::I32, DType::F16, TypedVal::U32(u)) => {
                    Ok(TypedVal::F16(b.cvt_f32_to_f16(i32_bits_to_f32(b, u))))
                }
                (DType::I32, DType::BF16, TypedVal::S32(s)) => {
                    Ok(TypedVal::BF16(b.cvt_f32_to_bf16(b.cvt_s32_to_f32(s))))
                }
                (DType::I32, DType::BF16, TypedVal::I32(u))
                | (DType::I32, DType::BF16, TypedVal::U32(u)) => {
                    Ok(TypedVal::BF16(b.cvt_f32_to_bf16(i32_bits_to_f32(b, u))))
                }
                (DType::U32, DType::F32, TypedVal::U32(u))
                | (DType::U32, DType::F32, TypedVal::I32(u)) => {
                    Ok(TypedVal::F32(u32_to_f32(b, u)))
                }
                (DType::U32, DType::F16, TypedVal::U32(u))
                | (DType::U32, DType::F16, TypedVal::I32(u)) => {
                    Ok(TypedVal::F16(b.cvt_f32_to_f16(u32_to_f32(b, u))))
                }
                (DType::U32, DType::BF16, TypedVal::U32(u))
                | (DType::U32, DType::BF16, TypedVal::I32(u)) => {
                    Ok(TypedVal::BF16(b.cvt_f32_to_bf16(u32_to_f32(b, u))))
                }
                (DType::I32, DType::U32, TypedVal::I32(u))
                | (DType::I32, DType::U32, TypedVal::U32(u)) => Ok(TypedVal::U32(u)),
                (DType::I32, DType::U32, TypedVal::S32(s)) => {
                    Ok(TypedVal::U32(b.bitcast_s32_to_u32(s)))
                }
                (DType::U32, DType::I32, TypedVal::U32(u))
                | (DType::U32, DType::I32, TypedVal::I32(u)) => Ok(TypedVal::I32(u)),
                (DType::U32, DType::U64, TypedVal::U32(u))
                | (DType::U32, DType::U64, TypedVal::I32(u)) => {
                    Ok(TypedVal::U64(b.cvt_u32_to_u64(u)))
                }
                (DType::I32, DType::U64, TypedVal::I32(u))
                | (DType::I32, DType::U64, TypedVal::U32(u)) => {
                    let is_neg = b.cmp_u32(
                        SimtCmp::Ne,
                        b.and_u32(u, b.const_u32(0x8000_0000)),
                        b.const_u32(0),
                    );
                    let hi = b.selp_u32(b.const_u32(0xFFFF_FFFF), b.const_u32(0), is_neg);
                    Ok(TypedVal::U64(u64_join(b, hi, u)))
                }
                (DType::I32, DType::U64, TypedVal::S32(s)) => {
                    let u = b.bitcast_s32_to_u32(s);
                    let is_neg = b.cmp_u32(
                        SimtCmp::Ne,
                        b.and_u32(u, b.const_u32(0x8000_0000)),
                        b.const_u32(0),
                    );
                    let hi = b.selp_u32(b.const_u32(0xFFFF_FFFF), b.const_u32(0), is_neg);
                    Ok(TypedVal::U64(u64_join(b, hi, u)))
                }
                (DType::U64, DType::U32, TypedVal::U64(u)) => Ok(TypedVal::U32(b.cvt_u64_to_u32(u))),
                (DType::U64, DType::I32, TypedVal::U64(u)) => Ok(TypedVal::I32(b.cvt_u64_to_u32(u))),
                (DType::U64, DType::F32, TypedVal::U64(u)) => {
                    let (hi, lo) = u64_split(b, u);
                    let hi_f = b.mul_f32(u32_to_f32(b, hi), b.const_f32(4_294_967_296.0));
                    let lo_f = u32_to_f32(b, lo);
                    Ok(TypedVal::F32(b.add_f32(hi_f, lo_f)))
                }
                (DType::Bool, to, TypedVal::U32(u)) | (DType::Bool, to, TypedVal::I32(u)) => {
                    let p = b.cmp_u32(SimtCmp::Ne, u, b.const_u32(0));
                    match to {
                        DType::Bool => Ok(TypedVal::Pred(p)),
                        DType::U32 => Ok(TypedVal::U32(pred_to_u32(b, p))),
                        DType::I32 => Ok(TypedVal::I32(pred_to_u32(b, p))),
                        DType::U64 => Ok(TypedVal::U64(b.cvt_u32_to_u64(pred_to_u32(b, p)))),
                        DType::F32 => {
                            Ok(TypedVal::F32(b.selp_f32(b.const_f32(1.0), b.const_f32(0.0), p)))
                        }
                        DType::F16 => Ok(TypedVal::F16(b.cvt_f32_to_f16(
                            b.selp_f32(b.const_f32(1.0), b.const_f32(0.0), p),
                        ))),
                        DType::BF16 => Ok(TypedVal::BF16(b.cvt_f32_to_bf16(
                            b.selp_f32(b.const_f32(1.0), b.const_f32(0.0), p),
                        ))),
                    }
                }
                (DType::Bool, DType::U32, TypedVal::Pred(p)) => Ok(TypedVal::U32(pred_to_u32(b, p))),
                (DType::Bool, DType::I32, TypedVal::Pred(p)) => Ok(TypedVal::I32(pred_to_u32(b, p))),
                (DType::Bool, DType::U64, TypedVal::Pred(p)) => {
                    Ok(TypedVal::U64(b.cvt_u32_to_u64(pred_to_u32(b, p))))
                }
                (DType::Bool, DType::F32, TypedVal::Pred(p)) => {
                    Ok(TypedVal::F32(b.selp_f32(b.const_f32(1.0), b.const_f32(0.0), p)))
                }
                (DType::Bool, DType::F16, TypedVal::Pred(p)) => Ok(TypedVal::F16(
                    b.cvt_f32_to_f16(b.selp_f32(b.const_f32(1.0), b.const_f32(0.0), p)),
                )),
                (DType::Bool, DType::BF16, TypedVal::Pred(p)) => Ok(TypedVal::BF16(
                    b.cvt_f32_to_bf16(b.selp_f32(b.const_f32(1.0), b.const_f32(0.0), p)),
                )),
                _ => Err(format!("unsupported PureExpr::Cast from {from:?} to {to:?}")),
            }
        }
        PureExpr::Bitcast { arg, to } => {
            let v = eval_pure_expr(b, arg, env)?;
            match (v, to) {
                (TypedVal::U32(u), DType::F32) | (TypedVal::I32(u), DType::F32) => {
                    Ok(TypedVal::F32(b.bitcast_u32_to_f32(u)))
                }
                (TypedVal::F32(f), DType::U32) => Ok(TypedVal::U32(b.bitcast_f32_to_u32(f))),
                (TypedVal::F32(f), DType::I32) => Ok(TypedVal::I32(b.bitcast_f32_to_u32(f))),
                _ => Ok(v),
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => {
            let p = eval_pure_expr_pred(b, cond, env)?;
            match dtype {
                DType::F32 => {
                    let t = eval_pure_expr_f32(b, then_val, env)?;
                    let f = eval_pure_expr_f32(b, else_val, env)?;
                    Ok(TypedVal::F32(b.selp_f32(t, f, p)))
                }
                DType::U32 => {
                    let t = eval_pure_expr_u32(b, then_val, env)?;
                    let f = eval_pure_expr_u32(b, else_val, env)?;
                    Ok(TypedVal::U32(b.selp_u32(t, f, p)))
                }
                DType::I32 => {
                    let t = eval_pure_expr_u32(b, then_val, env)?;
                    let f = eval_pure_expr_u32(b, else_val, env)?;
                    Ok(TypedVal::I32(b.selp_u32(t, f, p)))
                }
                DType::Bool => {
                    let t = pred_to_u32(b, eval_pure_expr_pred(b, then_val, env)?);
                    let f = pred_to_u32(b, eval_pure_expr_pred(b, else_val, env)?);
                    let sel = b.selp_u32(t, f, p);
                    Ok(TypedVal::Pred(b.cmp_u32(SimtCmp::Ne, sel, b.const_u32(0))))
                }
                DType::U64 => {
                    let t = eval_pure_expr_u64(b, then_val, env)?;
                    let f = eval_pure_expr_u64(b, else_val, env)?;
                    let cell = b.alloc_u64(f);
                    b.if_else(
                        p,
                        |b| {
                            b.assign_u64(cell, t);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    Ok(TypedVal::U64(cell))
                }
                DType::F16 => {
                    let t = eval_pure_expr_f32(b, then_val, env)?;
                    let f = eval_pure_expr_f32(b, else_val, env)?;
                    Ok(TypedVal::F16(b.cvt_f32_to_f16(b.selp_f32(t, f, p))))
                }
                DType::BF16 => {
                    let t = eval_pure_expr_f32(b, then_val, env)?;
                    let f = eval_pure_expr_f32(b, else_val, env)?;
                    Ok(TypedVal::BF16(b.cvt_f32_to_bf16(b.selp_f32(t, f, p))))
                }
            }
        }
    }
}

pub(super) fn eval_binary<B: SimtBuilder>(
    b: &B,
    op: PureBinaryOp,
    lhs: &PureExpr,
    rhs: &PureExpr,
    dtype: DType,
    env: &LowerEnv<'_, B>,
) -> Result<TypedVal<B>, String> {
    // Comparisons return Pred.
    if let Some(cmp) = match op {
        PureBinaryOp::Eq => Some(SimtCmp::Eq),
        PureBinaryOp::Ne => Some(SimtCmp::Ne),
        PureBinaryOp::Lt => Some(SimtCmp::Lt),
        PureBinaryOp::Le => Some(SimtCmp::Le),
        PureBinaryOp::Gt => Some(SimtCmp::Gt),
        PureBinaryOp::Ge => Some(SimtCmp::Ge),
        _ => None,
    } {
        let lv = eval_pure_expr(b, lhs, env)?;
        let rv = eval_pure_expr(b, rhs, env)?;
        return match (lv, rv) {
            (TypedVal::U64(a), TypedVal::U64(c)) => Ok(TypedVal::Pred(b.cmp_u64(cmp, a, c))),
            (TypedVal::U64(a), TypedVal::U32(c)) | (TypedVal::U64(a), TypedVal::I32(c)) => {
                Ok(TypedVal::Pred(b.cmp_u64(cmp, a, b.cvt_u32_to_u64(c))))
            }
            (TypedVal::U32(a), TypedVal::U64(c)) | (TypedVal::I32(a), TypedVal::U64(c)) => {
                Ok(TypedVal::Pred(b.cmp_u64(cmp, b.cvt_u32_to_u64(a), c)))
            }
            (TypedVal::U32(a), TypedVal::U32(c)) => Ok(TypedVal::Pred(b.cmp_u32(cmp, a, c))),
            (TypedVal::I32(a), TypedVal::I32(c))
            | (TypedVal::U32(a), TypedVal::I32(c))
            | (TypedVal::I32(a), TypedVal::U32(c)) => {
                Ok(TypedVal::Pred(cmp_signed_i32_bits(b, cmp, a, c)))
            }
            (TypedVal::S32(a), TypedVal::S32(c)) => Ok(TypedVal::Pred(cmp_signed_i32_bits(
                b,
                cmp,
                b.bitcast_s32_to_u32(a),
                b.bitcast_s32_to_u32(c),
            ))),
            (TypedVal::U32(a), TypedVal::S32(c)) | (TypedVal::I32(a), TypedVal::S32(c)) => {
                Ok(TypedVal::Pred(cmp_signed_i32_bits(
                    b,
                    cmp,
                    a,
                    b.bitcast_s32_to_u32(c),
                )))
            }
            (TypedVal::S32(a), TypedVal::U32(c)) | (TypedVal::S32(a), TypedVal::I32(c)) => {
                Ok(TypedVal::Pred(cmp_signed_i32_bits(
                    b,
                    cmp,
                    b.bitcast_s32_to_u32(a),
                    c,
                )))
            }
            (TypedVal::F16(a), TypedVal::F16(c)) => Ok(TypedVal::Pred(cmp_f32_ordered(
                b,
                cmp,
                b.cvt_f16_to_f32(a),
                b.cvt_f16_to_f32(c),
            ))),
            (TypedVal::BF16(a), TypedVal::BF16(c)) => Ok(TypedVal::Pred(cmp_f32_ordered(
                b,
                cmp,
                b.cvt_bf16_to_f32(a),
                b.cvt_bf16_to_f32(c),
            ))),
            (TypedVal::F32(a), TypedVal::F32(c)) => {
                Ok(TypedVal::Pred(cmp_f32_ordered(b, cmp, a, c)))
            }
            (TypedVal::Pred(a), TypedVal::Pred(c)) => {
                Ok(TypedVal::Pred(b.cmp_u32(cmp, pred_to_u32(b, a), pred_to_u32(b, c))))
            }
            (TypedVal::Pred(a), TypedVal::U32(c)) | (TypedVal::Pred(a), TypedVal::I32(c)) => {
                Ok(TypedVal::Pred(b.cmp_u32(cmp, pred_to_u32(b, a), c)))
            }
            (TypedVal::U32(a), TypedVal::Pred(c)) | (TypedVal::I32(a), TypedVal::Pred(c)) => {
                Ok(TypedVal::Pred(b.cmp_u32(cmp, a, pred_to_u32(b, c))))
            }
            _ => Err(format!("unsupported comparison {op:?} on ({lv:?}, {rv:?})")),
        };
    }

    if matches!(op, PureBinaryOp::LogicalAnd) {
        let a = eval_pure_expr_pred(b, lhs, env)?;
        let c = eval_pure_expr_pred(b, rhs, env)?;
        return Ok(TypedVal::Pred(b.and_pred(a, c)));
    }
    if matches!(op, PureBinaryOp::LogicalOr) {
        let a = eval_pure_expr_pred(b, lhs, env)?;
        let c = eval_pure_expr_pred(b, rhs, env)?;
        let bits = b.or_u32(pred_to_u32(b, a), pred_to_u32(b, c));
        return Ok(TypedVal::Pred(b.cmp_u32(SimtCmp::Ne, bits, b.const_u32(0))));
    }

    match dtype {
        dtype if env.exact_math && dtype.is_float() => {
            let a = eval_pure_expr_f32(b, lhs, env)?;
            let c = eval_pure_expr_f32(b, rhs, env)?;
            reference::binary(b, op, a, c, dtype).map(TypedVal::F32)
        }
        DType::F32 => {
            let a = eval_pure_expr_f32(b, lhs, env)?;
            let c = eval_pure_expr_f32(b, rhs, env)?;
            let res = match op {
                PureBinaryOp::Add => b.add_f32(a, c),
                PureBinaryOp::Sub => b.add_f32(a, b.mul_f32(c, b.const_f32(-1.0))),
                PureBinaryOp::Mul => b.mul_f32(a, c),
                PureBinaryOp::Max => b.max_f32(a, c),
                PureBinaryOp::Min => {
                    let na = b.mul_f32(a, b.const_f32(-1.0));
                    let nc = b.mul_f32(c, b.const_f32(-1.0));
                    b.mul_f32(b.max_f32(na, nc), b.const_f32(-1.0))
                }
                _ => return Err(format!("unsupported F32 binary op {op:?}")),
            };
            Ok(TypedVal::F32(res))
        }
        DType::I32 => {
            let a = eval_pure_expr_u32(b, lhs, env)?;
            let c = eval_pure_expr_u32(b, rhs, env)?;
            let res = match op {
                PureBinaryOp::Add => b.add_u32(a, c),
                PureBinaryOp::Sub => b.sub_u32(a, c),
                PureBinaryOp::Mul => b.mul_u32(a, c),
                PureBinaryOp::BitAnd => b.and_u32(a, c),
                PureBinaryOp::BitOr => b.or_u32(a, c),
                PureBinaryOp::BitXor => b.xor_u32(a, c),
                PureBinaryOp::Shl => b.shl_u32(a, c),
                PureBinaryOp::Shr => b.shr_i32(a, c),
                PureBinaryOp::Min => b.min_i32(a, c),
                PureBinaryOp::Max => b.max_i32(a, c),
                _ => return Err(format!("unsupported I32 binary op {op:?}")),
            };
            Ok(TypedVal::I32(res))
        }
        DType::U64 => {
            let a = eval_pure_expr_u64(b, lhs, env)?;
            let const_shift = match rhs {
                PureExpr::Const(ReferenceScalar::U64(v)) => Some(*v as u32),
                PureExpr::Const(ReferenceScalar::U32(v)) => Some(*v),
                PureExpr::Const(ReferenceScalar::I32(v)) if *v >= 0 => Some(*v as u32),
                _ => None,
            };
            let res = match op {
                PureBinaryOp::Add => {
                    let c = eval_pure_expr_u64(b, rhs, env)?;
                    b.add_base_u64(a, c)
                }
                PureBinaryOp::Sub => {
                    let c = eval_pure_expr_u64(b, rhs, env)?;
                    let (a_hi, a_lo) = u64_split(b, a);
                    let (c_hi, c_lo) = u64_split(b, c);
                    let lo = b.sub_u32(a_lo, c_lo);
                    let borrow = pred_to_u32(b, b.cmp_u32(SimtCmp::Lt, a_lo, c_lo));
                    let hi = b.sub_u32(b.sub_u32(a_hi, c_hi), borrow);
                    u64_join(b, hi, lo)
                }
                PureBinaryOp::Mul => {
                    let c = eval_pure_expr_u64(b, rhs, env)?;
                    word::product(b, a, c)
                }
                PureBinaryOp::Max => {
                    let c = eval_pure_expr_u64(b, rhs, env)?;
                    let cell = b.alloc_u64(c);
                    let gt = b.cmp_u64(SimtCmp::Gt, a, c);
                    b.if_else(
                        gt,
                        |b| {
                            b.assign_u64(cell, a);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    cell
                }
                PureBinaryOp::Min => {
                    let c = eval_pure_expr_u64(b, rhs, env)?;
                    let cell = b.alloc_u64(c);
                    let lt = b.cmp_u64(SimtCmp::Lt, a, c);
                    b.if_else(
                        lt,
                        |b| {
                            b.assign_u64(cell, a);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    cell
                }
                PureBinaryOp::BitOr => {
                    let c = eval_pure_expr_u64(b, rhs, env)?;
                    u64_or(b, a, c)
                }
                PureBinaryOp::BitAnd => {
                    let c = eval_pure_expr_u64(b, rhs, env)?;
                    word::bit_and(b, a, c)
                }
                PureBinaryOp::BitXor => {
                    let c = eval_pure_expr_u64(b, rhs, env)?;
                    word::bit_xor(b, a, c)
                }
                PureBinaryOp::Shl => match const_shift {
                    Some(k) => word::shl(b, a, k),
                    None => {
                        let s = b.and_u32(eval_pure_expr_u32(b, rhs, env)?, b.const_u32(63));
                        let zero_u = b.const_u32(0);
                        let c32 = b.const_u32(32);
                        let (a_hi, a_lo) = u64_split(b, a);
                        let is_zero = b.cmp_u32(SimtCmp::Eq, s, zero_u);
                        let ge_32 = b.cmp_u32(SimtCmp::Ge, s, c32);
                        let lo_lt32 = b.shl_u32(a_lo, s);
                        let hi_lt32 =
                            b.or_u32(b.shl_u32(a_hi, s), b.shr_u32(a_lo, b.sub_u32(c32, s)));
                        let hi_lt32 = b.selp_u32(a_hi, hi_lt32, is_zero);
                        let hi_ge32 = b.shl_u32(a_lo, b.sub_u32(s, c32));
                        let hi = b.selp_u32(hi_ge32, hi_lt32, ge_32);
                        let lo = b.selp_u32(zero_u, lo_lt32, ge_32);
                        u64_join(b, hi, lo)
                    }
                },
                PureBinaryOp::Shr => match const_shift {
                    Some(k) => word::shr(b, a, k),
                    None => {
                        let s = b.and_u32(eval_pure_expr_u32(b, rhs, env)?, b.const_u32(63));
                        let zero_u = b.const_u32(0);
                        let c32 = b.const_u32(32);
                        let (a_hi, a_lo) = u64_split(b, a);
                        let is_zero = b.cmp_u32(SimtCmp::Eq, s, zero_u);
                        let ge_32 = b.cmp_u32(SimtCmp::Ge, s, c32);
                        let hi_lt32 = b.shr_u32(a_hi, s);
                        let lo_lt32 =
                            b.or_u32(b.shr_u32(a_lo, s), b.shl_u32(a_hi, b.sub_u32(c32, s)));
                        let lo_lt32 = b.selp_u32(a_lo, lo_lt32, is_zero);
                        let lo_ge32 = b.shr_u32(a_hi, b.sub_u32(s, c32));
                        let hi = b.selp_u32(zero_u, hi_lt32, ge_32);
                        let lo = b.selp_u32(lo_ge32, lo_lt32, ge_32);
                        u64_join(b, hi, lo)
                    }
                },
                _ => return Err(format!("unsupported U64 binary op {op:?}")),
            };
            Ok(TypedVal::U64(res))
        }
        DType::U32 | DType::Bool => {
            let a = eval_pure_expr_u32(b, lhs, env)?;
            let c = eval_pure_expr_u32(b, rhs, env)?;
            let res = match op {
                PureBinaryOp::Add => b.add_u32(a, c),
                PureBinaryOp::Sub => b.sub_u32(a, c),
                PureBinaryOp::Mul => b.mul_u32(a, c),
                PureBinaryOp::BitAnd => b.and_u32(a, c),
                PureBinaryOp::BitOr => b.or_u32(a, c),
                PureBinaryOp::BitXor => b.xor_u32(a, c),
                PureBinaryOp::Shl => b.shl_u32(a, c),
                PureBinaryOp::Shr => b.shr_u32(a, c),
                PureBinaryOp::Max => b.max_u32(a, c),
                PureBinaryOp::Min => {
                    let lt = b.cmp_u32(SimtCmp::Lt, a, c);
                    b.selp_u32(a, c, lt)
                }
                _ => return Err(format!("unsupported integer binary op {op:?}")),
            };
            Ok(TypedVal::U32(res))
        }
        DType::F16 | DType::BF16 => Err(format!("unsupported Binary {op:?} on {dtype:?}")),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub(super) fn eval_pure_expr_typed<B: SimtBuilder>(
    b: &B,
    expr: &PureExpr,
    dtype: DType,
    env: &LowerEnv<'_, B>,
) -> Result<TypedVal<B>, String> {
    match dtype {
        DType::F32 => Ok(TypedVal::F32(eval_pure_expr_f32(b, expr, env)?)),
        DType::U32 => Ok(TypedVal::U32(eval_pure_expr_u32(b, expr, env)?)),
        DType::I32 => Ok(TypedVal::I32(eval_pure_expr_u32(b, expr, env)?)),
        DType::U64 => Ok(TypedVal::U64(eval_pure_expr_u64(b, expr, env)?)),
        DType::Bool => Ok(TypedVal::Pred(eval_pure_expr_pred(b, expr, env)?)),
        DType::F16 | DType::BF16 => eval_pure_expr(b, expr, env),
    }
}

pub(super) fn eval_pure_expr_f32<B: SimtBuilder>(
    b: &B,
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
) -> Result<B::F32, String> {
    match eval_pure_expr(b, expr, env)? {
        TypedVal::F32(v) => Ok(v),
        TypedVal::U32(v) => Ok(b.bitcast_u32_to_f32(v)),
        TypedVal::I32(v) => Ok(i32_bits_to_f32(b, v)),
        TypedVal::S32(v) => Ok(b.cvt_s32_to_f32(v)),
        TypedVal::F16(v) => Ok(b.cvt_f16_to_f32(v)),
        TypedVal::BF16(v) => Ok(b.cvt_bf16_to_f32(v)),
        other => Err(format!("expected F32 expression, got {other:?}")),
    }
}

pub(super) fn eval_pure_expr_u32<B: SimtBuilder>(
    b: &B,
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    coerce_to_u32(b, eval_pure_expr(b, expr, env)?)
}

pub(super) fn coerce_to_u32<B: SimtBuilder>(b: &B, val: TypedVal<B>) -> Result<B::U32, String> {
    match val {
        TypedVal::U32(v) | TypedVal::I32(v) => Ok(v),
        TypedVal::U64(v) => Ok(b.cvt_u64_to_u32(v)),
        TypedVal::F32(v) => Ok(b.bitcast_f32_to_u32(v)),
        TypedVal::F16(v) => Ok(b.bitcast_f32_to_u32(b.cvt_f16_to_f32(v))),
        TypedVal::BF16(v) => Ok(b.bitcast_f32_to_u32(b.cvt_bf16_to_f32(v))),
        TypedVal::S32(v) => Ok(b.bitcast_s32_to_u32(v)),
        TypedVal::Pred(p) => Ok(pred_to_u32(b, p)),
    }
}

pub(super) fn pred_to_u32<B: SimtBuilder>(b: &B, p: B::Pred) -> B::U32 {
    b.selp_u32(b.const_u32(1), b.const_u32(0), p)
}

/// Exact two's-complement signed 32-bit comparison using unsigned `cmp_u32`:
/// XORing both operands with `0x8000_0000` is an order-preserving bijection
/// from `[i32::MIN, i32::MAX]` onto `[0, u32::MAX]`.
pub(super) fn cmp_signed_i32_bits<B: SimtBuilder>(b: &B, cmp: SimtCmp, a: B::U32, c: B::U32) -> B::Pred {
    match cmp {
        SimtCmp::Eq | SimtCmp::Ne => b.cmp_u32(cmp, a, c),
        SimtCmp::Lt | SimtCmp::Le | SimtCmp::Gt | SimtCmp::Ge => {
            let sign_mask = b.const_u32(0x8000_0000);
            let ab = b.xor_u32(a, sign_mask);
            let cb = b.xor_u32(c, sign_mask);
            b.cmp_u32(cmp, ab, cb)
        }
    }
}

/// Convert a non-NaN IEEE-754 F32 bit pattern (with `-0.0` normalized to `+0.0`)
/// into a monotonically ordered U32 key so `cmp_u32` compares signed floats accurately.
pub(super) fn f32_bits_to_ordered_u32<B: SimtBuilder>(b: &B, bits: B::U32) -> B::U32 {
    let sign_mask = b.const_u32(0x8000_0000);
    let zero_u = b.const_u32(0);
    let abs_bits = b.and_u32(bits, b.const_u32(0x7FFF_FFFF));
    let is_zero = b.cmp_u32(SimtCmp::Eq, abs_bits, zero_u);
    let norm_bits = b.selp_u32(zero_u, bits, is_zero);
    let is_neg = b.cmp_u32(SimtCmp::Ne, b.and_u32(norm_bits, sign_mask), zero_u);
    let pos_key = b.xor_u32(norm_bits, sign_mask);
    let neg_key = b.xor_u32(norm_bits, b.const_u32(0xFFFF_FFFF));
    b.selp_u32(neg_key, pos_key, is_neg)
}

/// Exact IEEE-754 F32 comparison (immune to backend fast-math NaN folding):
/// - `-0.0 == +0.0`
/// - `NaN != x` and `x != NaN` (including `NaN != NaN`) are `true`
/// - `==`, `<`, `<=`, `>`, `>=` with any `NaN` operand are `false`
pub fn cmp_f32_ordered<B: SimtBuilder>(b: &B, cmp: SimtCmp, a: B::F32, c: B::F32) -> B::Pred {
    if let Some(p) = b.cmp_f32_ieee(cmp, a, c) {
        return p;
    }
    let a_bits = b.bitcast_f32_to_u32(a);
    let c_bits = b.bitcast_f32_to_u32(c);
    let abs_mask = b.const_u32(0x7FFF_FFFF);
    let inf_bits = b.const_u32(0x7F80_0000);
    let a_nan = b.cmp_u32(SimtCmp::Gt, b.and_u32(a_bits, abs_mask), inf_bits);
    let c_nan = b.cmp_u32(SimtCmp::Gt, b.and_u32(c_bits, abs_mask), inf_bits);
    let ak = f32_bits_to_ordered_u32(b, a_bits);
    let ck = f32_bits_to_ordered_u32(b, c_bits);
    let ord = b.cmp_u32(cmp, ak, ck);
    let a_nan_u = pred_to_u32(b, a_nan);
    let c_nan_u = pred_to_u32(b, c_nan);
    let any_nan_u = b.or_u32(a_nan_u, c_nan_u);
    let ord_u = pred_to_u32(b, ord);
    match cmp {
        SimtCmp::Ne => b.cmp_u32(SimtCmp::Ne, b.or_u32(any_nan_u, ord_u), b.const_u32(0)),
        _ => {
            let not_nan_u = b.xor_u32(any_nan_u, b.const_u32(1));
            b.cmp_u32(SimtCmp::Ne, b.and_u32(not_nan_u, ord_u), b.const_u32(0))
        }
    }
}

/// Convert `f32` to `u64` with exact IEEE-754 round-toward-zero and saturating
/// bounds (`NaN` and `< 1.0` -> `0`, `>= 2^64` -> `u64::MAX`), matching Rust
/// `f as u64` and `seismic_lang::reference_math` across all SIMT backends.
pub(super) fn f32_to_u64_rz<B: SimtBuilder>(b: &B, f: B::F32) -> B::U64 {
    let bits = b.bitcast_f32_to_u32(f);
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let abs_bits = b.and_u32(bits, b.const_u32(0x7FFF_FFFF));
    let is_nan = b.cmp_u32(SimtCmp::Gt, abs_bits, b.const_u32(0x7F80_0000));
    let is_neg = b.cmp_u32(SimtCmp::Ne, b.and_u32(bits, b.const_u32(0x8000_0000)), zero_u);
    let exp = b.and_u32(b.shr_u32(bits, b.const_u32(23)), b.const_u32(0xFF));
    let frac = b.and_u32(bits, b.const_u32(0x007F_FFFF));
    let mant = b.or_u32(frac, b.const_u32(0x0080_0000));

    let lt_one = b.cmp_u32(SimtCmp::Lt, exp, b.const_u32(127));
    let is_zero_bits = b.or_u32(
        b.or_u32(pred_to_u32(b, is_nan), pred_to_u32(b, is_neg)),
        pred_to_u32(b, lt_one),
    );
    let is_zero_out = b.cmp_u32(SimtCmp::Ne, is_zero_bits, zero_u);

    let ge_2p64 = b.and_pred(
        b.cmp_u32(SimtCmp::Ge, exp, b.const_u32(191)),
        b.cmp_u32(SimtCmp::Eq, is_zero_bits, zero_u),
    );

    // Unbiased exponent e = exp - 127 (valid for 127 <= exp <= 190, i.e. 0 <= e <= 63).
    let in_a = b.cmp_u32(SimtCmp::Le, exp, b.const_u32(150)); // 0 <= e <= 23
    let in_b = b.and_pred(
        b.cmp_u32(SimtCmp::Gt, exp, b.const_u32(150)),
        b.cmp_u32(SimtCmp::Le, exp, b.const_u32(181)),
    ); // 24 <= e <= 54 (1 <= s <= 31)
    let in_c = b.and_pred(
        b.cmp_u32(SimtCmp::Gt, exp, b.const_u32(181)),
        b.cmp_u32(SimtCmp::Lt, exp, b.const_u32(191)),
    ); // 55 <= e <= 63 (0 <= lshift <= 8)

    // Case A (0 <= e <= 23): rshift = 150 - exp in 0..=23
    let rshift_a = b.selp_u32(b.sub_u32(b.const_u32(150), exp), zero_u, in_a);
    let lo_a = b.shr_u32(mant, rshift_a);

    // Case B (24 <= e <= 54): s = exp - 150 in 1..=31, 32 - s in 1..=31
    let s_b = b.selp_u32(b.sub_u32(exp, b.const_u32(150)), one_u, in_b);
    let lo_b = b.shl_u32(mant, s_b);
    let hi_b = b.shr_u32(mant, b.sub_u32(b.const_u32(32), s_b));

    // Case C (55 <= e <= 63): lshift = exp - 182 in 0..=8
    let lshift_c = b.selp_u32(b.sub_u32(exp, b.const_u32(182)), zero_u, in_c);
    let hi_c = b.shl_u32(mant, lshift_c);

    let lo_bc = b.selp_u32(lo_b, zero_u, in_b);
    let hi_bc = b.selp_u32(hi_b, hi_c, in_b);
    let mut lo = b.selp_u32(lo_a, lo_bc, in_a);
    let mut hi = b.selp_u32(zero_u, hi_bc, in_a);

    let max_u32 = b.const_u32(u32::MAX);
    lo = b.selp_u32(max_u32, lo, ge_2p64);
    hi = b.selp_u32(max_u32, hi, ge_2p64);
    lo = b.selp_u32(zero_u, lo, is_zero_out);
    hi = b.selp_u32(zero_u, hi, is_zero_out);

    let half = b.mul_wide_u32(hi, b.const_u32(0x8000_0000));
    let hi64 = b.add_base_u64(half, half);
    b.add_base_u64(hi64, b.cvt_u32_to_u64(lo))
}

pub(super) fn u64_join<B: SimtBuilder>(b: &B, hi: B::U32, lo: B::U32) -> B::U64 {
    let half = b.mul_wide_u32(hi, b.const_u32(0x8000_0000));
    let hi64 = b.add_base_u64(half, half);
    b.add_base_u64(hi64, b.cvt_u32_to_u64(lo))
}

pub(super) fn u64_split<B: SimtBuilder>(b: &B, x: B::U64) -> (B::U32, B::U32) {
    let lo = b.cvt_u64_to_u32(x);
    let hi = b.cvt_u64_to_u32(b.shr_u64(x, b.const_u32(32)));
    (hi, lo)
}

pub(super) fn u64_or<B: SimtBuilder>(b: &B, a: B::U64, c: B::U64) -> B::U64 {
    let (a_hi, a_lo) = u64_split(b, a);
    let (c_hi, c_lo) = u64_split(b, c);
    u64_join(b, b.or_u32(a_hi, c_hi), b.or_u32(a_lo, c_lo))
}

/// Convert `f32` to `i32` (as two's-complement `B::U32`) with round-toward-zero
/// and saturating bounds (`NaN` -> `0`, `<= -2^31` -> `i32::MIN`, `>= 2^31` -> `i32::MAX`),
/// ensuring `cvt_f32_to_s32_rz` is never called with out-of-range/NaN inputs (zero C11 UB).
pub(super) fn f32_to_i32_rz<B: SimtBuilder>(b: &B, f: B::F32) -> B::U32 {
    if let Some(v) = b.cvt_f32_to_s32_rz_sat(f) {
        return v;
    }
    let bits = b.bitcast_f32_to_u32(f);
    let abs_bits = b.and_u32(bits, b.const_u32(0x7FFF_FFFF));
    let is_nan = b.cmp_u32(SimtCmp::Gt, abs_bits, b.const_u32(0x7F80_0000));
    let ge_max = cmp_f32_ordered(b, SimtCmp::Ge, f, b.const_f32(2_147_483_648.0));
    let le_min = cmp_f32_ordered(b, SimtCmp::Le, f, b.const_f32(-2_147_483_648.0));
    let zero_f = b.const_f32(0.0);
    let safe_lo = b.selp_f32(zero_f, f, le_min);
    let safe_hi = b.selp_f32(zero_f, safe_lo, ge_max);
    let safe_f = b.selp_f32(zero_f, safe_hi, is_nan);
    let raw = b.bitcast_s32_to_u32(b.cvt_f32_to_s32_rz(safe_f));
    let res = b.selp_u32(b.const_u32(i32::MIN as u32), raw, le_min);
    let res = b.selp_u32(b.const_u32(i32::MAX as u32), res, ge_max);
    b.selp_u32(b.const_u32(0), res, is_nan)
}

/// Convert `f32` to `u32` with round-toward-zero and saturating bounds
/// (`NaN` and `<= 0.0` -> `0`, `>= 2^32` -> `u32::MAX`), matching Rust `f as u32`
/// and `reference_math` across all SIMT backends with zero C11 UB.
pub(super) fn f32_to_u32_rz<B: SimtBuilder>(b: &B, f: B::F32) -> B::U32 {
    if let Some(v) = b.cvt_f32_to_u32_rz_sat(f) {
        return v;
    }
    let bits = b.bitcast_f32_to_u32(f);
    let abs_bits = b.and_u32(bits, b.const_u32(0x7FFF_FFFF));
    let not_nan = b.cmp_u32(SimtCmp::Le, abs_bits, b.const_u32(0x7F80_0000));
    let is_pos = cmp_f32_ordered(b, SimtCmp::Gt, f, b.const_f32(0.0));
    let valid_pos = b.and_pred(is_pos, not_nan);
    let f_nonneg = b.selp_f32(f, b.const_f32(0.0), valid_pos);
    let two_pow_31 = b.const_f32(2_147_483_648.0);
    let two_pow_32 = b.const_f32(4_294_967_296.0);
    let ge_2p31 = cmp_f32_ordered(b, SimtCmp::Ge, f_nonneg, two_pow_31);
    let ge_2p32 = cmp_f32_ordered(b, SimtCmp::Ge, f_nonneg, two_pow_32);
    let lo_f = b.selp_f32(b.const_f32(0.0), f_nonneg, ge_2p31);
    let lo_u = b.bitcast_s32_to_u32(b.cvt_f32_to_s32_rz(lo_f));
    let hi_f_raw = b.selp_f32(
        b.add_f32(f_nonneg, b.const_f32(-2_147_483_648.0)),
        b.const_f32(0.0),
        ge_2p31,
    );
    // Clamp out `f_nonneg >= 2^32` before calling `cvt_f32_to_s32_rz` so C11/MSL/SPIR-V never see UB.
    let hi_f = b.selp_f32(b.const_f32(0.0), hi_f_raw, ge_2p32);
    let hi_u = b.add_u32(
        b.bitcast_s32_to_u32(b.cvt_f32_to_s32_rz(hi_f)),
        b.const_u32(0x8000_0000),
    );
    let in_range = b.selp_u32(hi_u, lo_u, ge_2p31);
    b.selp_u32(b.const_u32(u32::MAX), in_range, ge_2p32)
}

/// Convert a signed 32-bit two's-complement bit pattern in `B::U32` to `B::F32`
/// via exact IEEE-754 bias trick (`2^23` for low 16 bits + `2^39` for high signed 16 bits).
pub fn i32_bits_to_f32<B: SimtBuilder>(b: &B, v: B::U32) -> B::F32 {
    let lo_mask = b.const_u32(0x0000_FFFF);
    let c16 = b.const_u32(16);
    let lo_u = b.and_u32(v, lo_mask);
    let hi_u = b.shr_u32(v, c16);
    // Low 16 bits as exact F32: (0x4B00_0000 | lo_u) - 8388608.0
    let lo_f = b.add_f32(
        b.bitcast_u32_to_f32(b.or_u32(lo_u, b.const_u32(0x4B00_0000))),
        b.const_f32(-8_388_608.0),
    );
    // High 16 bits (signed via XOR 0x8000): ((0x4B00_0000 | (hi_u ^ 0x8000)) - (8388608.0 + 32768.0)) * 65536.0
    let hi_biased = b.xor_u32(hi_u, b.const_u32(0x8000));
    let hi_f = b.add_f32(
        b.bitcast_u32_to_f32(b.or_u32(hi_biased, b.const_u32(0x4B00_0000))),
        b.const_f32(-(8_388_608.0 + 32_768.0)),
    );
    b.add_f32(b.mul_f32(hi_f, b.const_f32(65_536.0)), lo_f)
}

/// Convert an unsigned 32-bit integer in `B::U32` to `B::F32` via exact IEEE-754 bias trick.
pub(super) fn u32_to_f32<B: SimtBuilder>(b: &B, v: B::U32) -> B::F32 {
    let lo_mask = b.const_u32(0x0000_FFFF);
    let c16 = b.const_u32(16);
    let lo_u = b.and_u32(v, lo_mask);
    let hi_u = b.shr_u32(v, c16);
    let lo_f = b.add_f32(
        b.bitcast_u32_to_f32(b.or_u32(lo_u, b.const_u32(0x4B00_0000))),
        b.const_f32(-8_388_608.0),
    );
    let hi_f = b.add_f32(
        b.bitcast_u32_to_f32(b.or_u32(hi_u, b.const_u32(0x4B00_0000))),
        b.const_f32(-8_388_608.0),
    );
    b.add_f32(b.mul_f32(hi_f, b.const_f32(65_536.0)), lo_f)
}

fn scalar_as_u32(sc: ReferenceScalar) -> Option<u32> {
    match sc {
        ReferenceScalar::U32(v) => Some(v),
        ReferenceScalar::I32(v) if v >= 0 => Some(v as u32),
        ReferenceScalar::U64(v) => u32::try_from(v).ok(),
        _ => None,
    }
}

fn scalar_as_i32(sc: ReferenceScalar) -> Option<i32> {
    match sc {
        ReferenceScalar::I32(v) => Some(v),
        ReferenceScalar::U32(v) if v <= i32::MAX as u32 => Some(v as i32),
        ReferenceScalar::U64(v) if v <= i32::MAX as u64 => Some(v as i32),
        _ => None,
    }
}

fn scalar_as_u64(sc: ReferenceScalar) -> Option<u64> {
    match sc {
        ReferenceScalar::U64(v) => Some(v),
        ReferenceScalar::U32(v) => Some(u64::from(v)),
        ReferenceScalar::I32(v) if v >= 0 => Some(v as u64),
        _ => None,
    }
}

/// Constant-fold an integer [`PureExpr`] through SSA `Stmt::Let` / `Stmt::DivRem`
/// definitions, static (non-parameterized) tensor extents, casts, negations, and
/// integer binary ops so power-of-two / constant divisors (e.g. `32 / 8`,
/// `let stride = 32`) lower to single-cycle shifts and masks.
fn fold_const_int(expr: &PureExpr, ctx: &LoweringContext, depth: u8) -> Option<ReferenceScalar> {
    if depth == 0 {
        return None;
    }
    match expr {
        PureExpr::Const(
            sc @ (ReferenceScalar::U32(_) | ReferenceScalar::I32(_) | ReferenceScalar::U64(_)),
        ) => Some(*sc),
        PureExpr::Val(vid) => match ctx.index.val_defs().get(vid)? {
            Stmt::Let { expr, .. } => fold_const_int(expr, ctx, depth - 1),
            Stmt::DivRem {
                lhs,
                rhs,
                is_rem,
                dtype,
                ..
            } => {
                let l = fold_const_int(lhs, ctx, depth - 1)?;
                let r = fold_const_int(rhs, ctx, depth - 1)?;
                match dtype {
                    DType::U32 => {
                        let a = scalar_as_u32(l)?;
                        let c = scalar_as_u32(r)?;
                        let v = if c == 0 {
                            0
                        } else if *is_rem {
                            a % c
                        } else {
                            a / c
                        };
                        Some(ReferenceScalar::U32(v))
                    }
                    DType::I32 => {
                        let a = scalar_as_i32(l)?;
                        let c = scalar_as_i32(r)?;
                        let v = if c == 0 {
                            0
                        } else if *is_rem {
                            if a == i32::MIN && c == -1 {
                                0
                            } else {
                                a.rem_euclid(c)
                            }
                        } else if a == i32::MIN && c == -1 {
                            i32::MIN
                        } else {
                            a.div_euclid(c)
                        };
                        Some(ReferenceScalar::I32(v))
                    }
                    DType::U64 => {
                        let a = scalar_as_u64(l)?;
                        let c = scalar_as_u64(r)?;
                        let v = if c == 0 {
                            0
                        } else if *is_rem {
                            a % c
                        } else {
                            a / c
                        };
                        Some(ReferenceScalar::U64(v))
                    }
                    DType::F32 | DType::F16 | DType::BF16 | DType::Bool => None,
                }
            }
            Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::If { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => None,
        },
        PureExpr::Extent { tensor, axis } => {
            if ctx.abi.extent_params.contains_key(&(*tensor, *axis)) {
                return None;
            }
            match ctx.abi.tensor_extents.get(tensor).and_then(|e| e.get(*axis)) {
                Some(SymExpr::Const(v)) if *v >= 0 && *v <= i64::from(u32::MAX) => {
                    Some(ReferenceScalar::U32(*v as u32))
                }
                _ => None,
            }
        }
        PureExpr::Cast { arg, to, .. } => {
            let v = fold_const_int(arg, ctx, depth - 1)?;
            match (v, to) {
                (ReferenceScalar::U32(x), DType::U32) => Some(ReferenceScalar::U32(x)),
                (ReferenceScalar::U32(x), DType::I32) => Some(ReferenceScalar::I32(x as i32)),
                (ReferenceScalar::U32(x), DType::U64) => Some(ReferenceScalar::U64(u64::from(x))),
                (ReferenceScalar::I32(x), DType::I32) => Some(ReferenceScalar::I32(x)),
                (ReferenceScalar::I32(x), DType::U32) => Some(ReferenceScalar::U32(x as u32)),
                (ReferenceScalar::I32(x), DType::U64) => Some(ReferenceScalar::U64(x as i64 as u64)),
                (ReferenceScalar::U64(x), DType::U64) => Some(ReferenceScalar::U64(x)),
                (ReferenceScalar::U64(x), DType::U32) => Some(ReferenceScalar::U32(x as u32)),
                (ReferenceScalar::U64(x), DType::I32) => Some(ReferenceScalar::I32(x as i32)),
                _ => None,
            }
        }
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            dtype,
        } => {
            let v = fold_const_int(arg, ctx, depth - 1)?;
            match dtype {
                DType::I32 => Some(ReferenceScalar::I32(scalar_as_i32(v)?.wrapping_neg())),
                DType::U32 => Some(ReferenceScalar::U32(scalar_as_u32(v)?.wrapping_neg())),
                DType::F32 | DType::F16 | DType::BF16 | DType::Bool | DType::U64 => None,
            }
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            let l = fold_const_int(lhs, ctx, depth - 1)?;
            let r = fold_const_int(rhs, ctx, depth - 1)?;
            match dtype {
                DType::U32 => {
                    let a = scalar_as_u32(l)?;
                    let c = scalar_as_u32(r)?;
                    let v = match op {
                        PureBinaryOp::Add => a.wrapping_add(c),
                        PureBinaryOp::Sub => a.wrapping_sub(c),
                        PureBinaryOp::Mul => a.wrapping_mul(c),
                        PureBinaryOp::BitAnd => a & c,
                        PureBinaryOp::BitOr => a | c,
                        PureBinaryOp::BitXor => a ^ c,
                        PureBinaryOp::Shl => a.wrapping_shl(c),
                        PureBinaryOp::Shr => a.wrapping_shr(c),
                        PureBinaryOp::Min => a.min(c),
                        PureBinaryOp::Max => a.max(c),
                        _ => return None,
                    };
                    Some(ReferenceScalar::U32(v))
                }
                DType::I32 => {
                    let a = scalar_as_i32(l)?;
                    let c = scalar_as_i32(r)?;
                    let v = match op {
                        PureBinaryOp::Add => a.wrapping_add(c),
                        PureBinaryOp::Sub => a.wrapping_sub(c),
                        PureBinaryOp::Mul => a.wrapping_mul(c),
                        PureBinaryOp::BitAnd => a & c,
                        PureBinaryOp::BitOr => a | c,
                        PureBinaryOp::BitXor => a ^ c,
                        PureBinaryOp::Shl => a.wrapping_shl(c as u32),
                        PureBinaryOp::Shr => a.wrapping_shr(c as u32),
                        PureBinaryOp::Min => a.min(c),
                        PureBinaryOp::Max => a.max(c),
                        _ => return None,
                    };
                    Some(ReferenceScalar::I32(v))
                }
                DType::U64 => {
                    let a = scalar_as_u64(l)?;
                    let c = scalar_as_u64(r)?;
                    let v = match op {
                        PureBinaryOp::Add => a.wrapping_add(c),
                        PureBinaryOp::Sub => a.wrapping_sub(c),
                        PureBinaryOp::Mul => a.wrapping_mul(c),
                        PureBinaryOp::BitAnd => a & c,
                        PureBinaryOp::BitOr => a | c,
                        PureBinaryOp::BitXor => a ^ c,
                        PureBinaryOp::Shl => a.wrapping_shl(c as u32),
                        PureBinaryOp::Shr => a.wrapping_shr(c as u32),
                        PureBinaryOp::Min => a.min(c),
                        PureBinaryOp::Max => a.max(c),
                        _ => return None,
                    };
                    Some(ReferenceScalar::U64(v))
                }
                DType::F32 | DType::F16 | DType::BF16 | DType::Bool => None,
            }
        }
        _ => None,
    }
}

pub(super) fn const_u32_val(expr: &PureExpr, ctx: &LoweringContext) -> Option<u32> {
    fold_const_int(expr, ctx, 16).and_then(scalar_as_u32)
}

pub(super) fn const_i32_val(expr: &PureExpr, ctx: &LoweringContext) -> Option<i32> {
    fold_const_int(expr, ctx, 16).and_then(scalar_as_i32)
}

pub(super) fn const_u64_val(expr: &PureExpr, ctx: &LoweringContext) -> Option<u64> {
    fold_const_int(expr, ctx, 16).and_then(scalar_as_u64)
}

/// Exact non-trapping 32-bit unsigned division / remainder:
/// - Returns `0` for `const_rhs == Some(0)`, identity / `0` for `const_rhs == Some(1)`.
/// - Single shift (`shr_u32`) or mask (`and_u32`) when `rhs` is a compile-time power of 2.
/// - Native non-trapping `div_u32` / `rem_u32` for arbitrary runtime or non-power-of-2
///   divisors (returning `0` on divide-by-zero).
pub(super) fn emit_divrem_u32<B: SimtBuilder>(
    b: &B,
    lu: B::U32,
    ru: B::U32,
    const_rhs: Option<u32>,
    is_rem: bool,
) -> Result<B::U32, String> {
    if let Some(d) = const_rhs {
        if d == 0 {
            return Ok(b.const_u32(0));
        }
        if d == 1 {
            return Ok(if is_rem { b.const_u32(0) } else { lu });
        }
        if d.is_power_of_two() {
            return Ok(if is_rem {
                b.and_u32(lu, b.const_u32(d - 1))
            } else {
                b.shr_u32(lu, b.const_u32(d.trailing_zeros()))
            });
        }
    }
    Ok(if is_rem {
        b.rem_u32(lu, ru)
    } else {
        b.div_u32(lu, ru)
    })
}

/// Exact non-trapping 32-bit signed Euclidean division / remainder, matching
/// `seismic_lang::reference_math` (`i32::div_euclid` / `i32::rem_euclid`, so
/// `(-1i32) % 4 == +3`, `(-1i32) / 4 == -1`, `0 <= rem < |rhs|`).
///
/// For compile-time positive powers of two `d = 2^k` (`1 <= k <= 30`):
/// - `a.div_euclid(2^k) == a >> k` (`shr_i32`), exact for all `i32` in two's complement.
/// - `a.rem_euclid(2^k) == (a as u32) & (2^k - 1)` (`and_u32`), exact for all `i32`.
///
/// For arbitrary divisors, uses branchless native unsigned `div_u32` / `rem_u32`
/// on unsigned magnitudes so `b == 0` yields `0` and `i32::MIN / -1` never traps.
pub fn emit_divrem_i32<B: SimtBuilder>(
    b: &B,
    lu: B::U32,
    ru: B::U32,
    const_rhs: Option<i32>,
    is_rem: bool,
) -> Result<B::U32, String> {
    if let Some(d) = const_rhs {
        if d == 0 {
            return Ok(b.const_u32(0));
        }
        if d == 1 {
            return Ok(if is_rem { b.const_u32(0) } else { lu });
        }
        if d > 0 && (d as u32).is_power_of_two() {
            let du = d as u32;
            return Ok(if is_rem {
                b.and_u32(lu, b.const_u32(du - 1))
            } else {
                b.shr_i32(lu, b.const_u32(du.trailing_zeros()))
            });
        }
    }

    let zero_u = b.const_u32(0);
    let sign_mask = b.const_u32(0x8000_0000);
    let l_neg = b.cmp_u32(SimtCmp::Ne, b.and_u32(lu, sign_mask), zero_u);
    let r_neg = b.cmp_u32(SimtCmp::Ne, b.and_u32(ru, sign_mask), zero_u);

    let abs_l = b.selp_u32(b.sub_u32(zero_u, lu), lu, l_neg);
    let abs_r = b.selp_u32(b.sub_u32(zero_u, ru), ru, r_neg);
    let abs_const_rhs = const_rhs.map(|d| d.unsigned_abs());

    if is_rem {
        let r_mag = emit_divrem_u32(b, abs_l, abs_r, abs_const_rhs, true)?;
        let r_nonzero = b.cmp_u32(SimtCmp::Ne, r_mag, zero_u);
        let need_adjust = b.and_pred(l_neg, r_nonzero);
        Ok(b.selp_u32(b.sub_u32(abs_r, r_mag), r_mag, need_adjust))
    } else {
        let q_mag = emit_divrem_u32(b, abs_l, abs_r, abs_const_rhs, false)?;
        let sign_xor = b.xor_u32(b.and_u32(lu, sign_mask), b.and_u32(ru, sign_mask));
        let sign_diff = b.cmp_u32(SimtCmp::Ne, sign_xor, zero_u);
        let q_trunc = b.selp_u32(b.sub_u32(zero_u, q_mag), q_mag, sign_diff);
        let rem_mag = b.sub_u32(abs_l, b.mul_u32(q_mag, abs_r));
        let r_nonzero = b.cmp_u32(SimtCmp::Ne, rem_mag, zero_u);
        let denom_nonzero = b.cmp_u32(SimtCmp::Ne, abs_r, zero_u);
        let need_adjust = b.and_pred(l_neg, b.and_pred(r_nonzero, denom_nonzero));
        // When `a < 0` and `r_mag != 0`: `q_euc = q_trunc - 1` if `b > 0`, `q_trunc + 1` if `b < 0`.
        let adj = b.selp_u32(b.const_u32(1), b.const_u32(0u32.wrapping_sub(1)), r_neg);
        Ok(b.selp_u32(b.add_u32(q_trunc, adj), q_trunc, need_adjust))
    }
}

/// Exact non-trapping 64-bit unsigned division / remainder with power-of-two shift/mask
/// fast paths and guarded native `div_u64` / `rem_u64`.
pub(super) fn emit_divrem_u64<B: SimtBuilder>(
    b: &B,
    lu: B::U64,
    ru: B::U64,
    const_rhs: Option<u64>,
    is_rem: bool,
) -> Result<B::U64, String> {
    if let Some(d) = const_rhs {
        if d == 0 {
            return Ok(b.const_u64(0));
        }
        if d == 1 {
            return Ok(if is_rem { b.const_u64(0) } else { lu });
        }
        if d.is_power_of_two() {
            let k = d.trailing_zeros();
            return Ok(if is_rem {
                if k < 32 {
                    b.cvt_u32_to_u64(b.and_u32(b.cvt_u64_to_u32(lu), b.const_u32((d - 1) as u32)))
                } else if k == 32 {
                    b.cvt_u32_to_u64(b.cvt_u64_to_u32(lu))
                } else {
                    let (hi, lo) = u64_split(b, lu);
                    let hi_masked = b.and_u32(hi, b.const_u32(((d >> 32) - 1) as u32));
                    u64_join(b, hi_masked, lo)
                }
            } else if k < 32 {
                let (hi, lo) = u64_split(b, lu);
                let new_hi = b.shr_u32(hi, b.const_u32(k));
                let new_lo = b.or_u32(
                    b.shr_u32(lo, b.const_u32(k)),
                    b.shl_u32(hi, b.const_u32(32 - k)),
                );
                u64_join(b, new_hi, new_lo)
            } else if k == 32 {
                let (hi, _) = u64_split(b, lu);
                b.cvt_u32_to_u64(hi)
            } else {
                let (hi, _) = u64_split(b, lu);
                b.cvt_u32_to_u64(b.shr_u32(hi, b.const_u32(k - 32)))
            });
        }
        return Ok(if is_rem {
            b.rem_u64(lu, ru)
        } else {
            b.div_u64(lu, ru)
        });
    }

    let zero64 = b.const_u64(0);
    let res = b.alloc_u64(zero64);
    let nonzero = b.cmp_u64(SimtCmp::Ne, ru, zero64);
    b.if_else(
        nonzero,
        |b| {
            let v = if is_rem {
                b.rem_u64(lu, ru)
            } else {
                b.div_u64(lu, ru)
            };
            b.assign_u64(res, v);
            Ok(())
        },
        |_| Ok(()),
    )?;
    Ok(res)
}

pub(super) fn eval_pure_expr_u64<B: SimtBuilder>(
    b: &B,
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
) -> Result<B::U64, String> {
    if let PureExpr::Val(vid) = expr {
        if env.get_val(*vid).is_none()
            && !env.ctx.index.val_defs().contains_key(vid)
            && !env.ctx.index.val_dtypes().contains_key(vid)
        {
            let &w = env.ctx.abi.param_words.get(vid).ok_or_else(|| {
                format!("missing U64 scalar ABI parameter word for {vid:?} in LoweringContext::param_words")
            })?;
            let v = b.load_param_u64(w);
            env.insert_val(*vid, TypedVal::U64(v));
            return Ok(v);
        }
    }
    match eval_pure_expr(b, expr, env)? {
        TypedVal::U64(v) => Ok(v),
        TypedVal::U32(v) | TypedVal::I32(v) => Ok(b.cvt_u32_to_u64(v)),
        other => Err(format!("expected U64 expression, got {other:?}")),
    }
}

pub(super) fn eval_pure_expr_pred<B: SimtBuilder>(
    b: &B,
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
) -> Result<B::Pred, String> {
    match eval_pure_expr(b, expr, env)? {
        TypedVal::Pred(p) => Ok(p),
        TypedVal::U32(u) | TypedVal::I32(u) => Ok(b.cmp_u32(SimtCmp::Ne, u, b.const_u32(0))),
        TypedVal::U64(u) => Ok(b.cmp_u64(SimtCmp::Ne, u, b.const_u64(0))),
        other => Err(format!("expected Pred expression, got {other:?}")),
    }
}

pub(super) fn eval_sym_expr_u32<B: SimtBuilder>(
    b: &B,
    sym: &SymExpr,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    fn go<B: SimtBuilder>(
        b: &B,
        sym: &SymExpr,
        env: &LowerEnv<'_, B>,
        visited: &mut Vec<(TensorId, usize)>,
    ) -> Result<B::U32, String> {
        match sym {
            SymExpr::Const(v) => Ok(b.const_u32((*v).max(0) as u32)),
            SymExpr::Param(vid) => env.resolve_val_u32(b, *vid),
            SymExpr::Axis(aid) => env
                .get_axis(*aid)
                .ok_or_else(|| format!("unbound axis {aid:?} in SymExpr (u32)")),
            SymExpr::Extent { tensor, axis } => {
                if let Some(&w) = env.ctx.abi.extent_params.get(&(*tensor, *axis)) {
                    Ok(b.load_param_u32(w))
                } else if visited.contains(&(*tensor, *axis)) {
                    Err(format!(
                        "missing ABI extent parameter for cyclic/self-referential extent ({tensor:?}, axis={axis}) in LoweringContext::extent_params"
                    ))
                } else if let Some(ext) = env
                    .ctx
                    .abi
                    .tensor_extents
                    .get(tensor)
                    .and_then(|exts| exts.get(*axis))
                {
                    visited.push((*tensor, *axis));
                    let res = go(b, ext, env, visited);
                    visited.pop();
                    res
                } else {
                    Err(format!(
                        "missing extent for ({tensor:?}, axis={axis}) in LoweringContext::extent_params / tensor_extents"
                    ))
                }
            }
            SymExpr::Add(a, c) => {
                let va = go(b, a, env, visited)?;
                let vc = go(b, c, env, visited)?;
                Ok(b.add_u32(va, vc))
            }
            SymExpr::Sub(a, c) => {
                let va = go(b, a, env, visited)?;
                let vc = go(b, c, env, visited)?;
                Ok(b.sub_u32(va, vc))
            }
            SymExpr::Mul(a, c) => {
                let va = go(b, a, env, visited)?;
                let vc = go(b, c, env, visited)?;
                Ok(b.mul_u32(va, vc))
            }
            SymExpr::FloorDiv(a, c) => {
                let va = go(b, a, env, visited)?;
                if let SymExpr::Const(k) = c.as_ref() {
                    if *k > 0 && (*k as u32).is_power_of_two() {
                        let shift = (*k as u32).trailing_zeros();
                        return Ok(if shift == 0 {
                            va
                        } else {
                            b.shr_u32(va, b.const_u32(shift))
                        });
                    }
                }
                let vc = go(b, c, env, visited)?;
                Ok(b.div_u32(va, vc))
            }
            SymExpr::CeilDiv(a, c) => {
                let va = go(b, a, env, visited)?;
                if let SymExpr::Const(k) = c.as_ref() {
                    if *k > 0 && (*k as u32).is_power_of_two() {
                        let ku = *k as u32;
                        let shift = ku.trailing_zeros();
                        return Ok(if shift == 0 {
                            va
                        } else {
                            // Overflow-free unsigned ceil(va / 2^shift) =
                            // (va >> shift) + ((va & (2^shift - 1)) != 0).
                            let q = b.shr_u32(va, b.const_u32(shift));
                            let rem = b.and_u32(va, b.const_u32(ku - 1));
                            let nonzero = b.cmp_u32(SimtCmp::Ne, rem, b.const_u32(0));
                            let bump = b.selp_u32(b.const_u32(1), b.const_u32(0), nonzero);
                            b.add_u32(q, bump)
                        });
                    }
                }
                let vc = go(b, c, env, visited)?;
                // Overflow-free unsigned ceil(va / vc) = (va / vc) + ((va % vc) != 0).
                let q = b.div_u32(va, vc);
                let r = b.rem_u32(va, vc);
                let nonzero = b.cmp_u32(SimtCmp::Ne, r, b.const_u32(0));
                let bump = b.selp_u32(b.const_u32(1), b.const_u32(0), nonzero);
                Ok(b.add_u32(q, bump))
            }
            SymExpr::Max(a, c) => {
                let va = go(b, a, env, visited)?;
                let vc = go(b, c, env, visited)?;
                Ok(b.max_u32(va, vc))
            }
            SymExpr::Min(a, c) => {
                let va = go(b, a, env, visited)?;
                let vc = go(b, c, env, visited)?;
                Ok(b.min_u32(va, vc))
            }
        }
    }
    go(b, sym, env, &mut Vec::new())
}

pub(super) fn sym_is_prologue_invariant(sym: &SymExpr, ctx: &LoweringContext) -> bool {
    fn go(sym: &SymExpr, ctx: &LoweringContext, visited: &mut Vec<(TensorId, usize)>) -> bool {
        match sym {
            SymExpr::Const(_) => true,
            SymExpr::Param(vid) => ctx.abi.param_words.contains_key(vid),
            SymExpr::Axis(_) => false,
            SymExpr::Extent { tensor, axis } => {
                if ctx.abi.extent_params.contains_key(&(*tensor, *axis)) {
                    true
                } else if visited.contains(&(*tensor, *axis)) {
                    false
                } else if let Some(ext) = ctx
                    .abi
                    .tensor_extents
                    .get(tensor)
                    .and_then(|exts| exts.get(*axis))
                {
                    visited.push((*tensor, *axis));
                    let ok = go(ext, ctx, visited);
                    visited.pop();
                    ok
                } else {
                    false
                }
            }
            SymExpr::Add(a, c)
            | SymExpr::Sub(a, c)
            | SymExpr::Mul(a, c)
            | SymExpr::FloorDiv(a, c)
            | SymExpr::CeilDiv(a, c)
            | SymExpr::Max(a, c)
            | SymExpr::Min(a, c) => go(a, ctx, visited) && go(c, ctx, visited),
        }
    }
    go(sym, ctx, &mut Vec::new())
}

pub(super) fn collect_kernel_referenced_tensors(
    kernel: &ScheduledKernel,
    ctx: &LoweringContext,
) -> Vec<TensorId> {
    fn walk_block(block: &Block, seen: &mut HashSet<TensorId>, out: &mut Vec<TensorId>) {
        for (_, stmt) in &block.stmts {
            walk_stmt(stmt, seen, out);
        }
    }
    fn walk_stmt(stmt: &Stmt, seen: &mut HashSet<TensorId>, out: &mut Vec<TensorId>) {
        match stmt {
            Stmt::Load { tensor, .. }
            | Stmt::Store { tensor, .. }
            | Stmt::Atomic { tensor, .. } => {
                if seen.insert(*tensor) {
                    out.push(*tensor);
                }
            }
            Stmt::Repack { src, dst, .. } => {
                if seen.insert(*src) {
                    out.push(*src);
                }
                if seen.insert(*dst) {
                    out.push(*dst);
                }
            }
            Stmt::For { body, .. } => walk_block(body, seen, out),
            Stmt::While {
                cond_block, body, ..
            } => {
                walk_block(cond_block, seen, out);
                walk_block(body, seen, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                walk_block(then_block, seen, out);
                walk_block(else_block, seen, out);
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for node in &kernel.graph().nodes {
        match &node.kind {
            ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } => {
                for sid in stmts {
                    if let Some(stmt) = ctx.index.source_stmts().get(sid) {
                        walk_stmt(stmt, &mut seen, &mut out);
                    }
                }
            }
            ScheduledNodeKind::ControlOrScalar { block } => {
                walk_block(block, &mut seen, &mut out);
            }
            ScheduledNodeKind::Contract { .. }
            | ScheduledNodeKind::PartitionedReduce { .. }
            | ScheduledNodeKind::ChunkedWy { .. }
            | ScheduledNodeKind::MatrixChunkedWy { .. }
            | ScheduledNodeKind::PreQuantizeActI8 { .. } => {}
        }
    }
    out
}

/// Evaluate a [`SymExpr`] in full 64-bit unsigned arithmetic (`SimtVal64`) so
/// symbolic byte offsets and per-CTA workspace strides above 4 GiB (e.g.
/// `M * 256` at `M = 2^24`) never wrap in 32-bit intermediate multiplies.
pub(super) fn eval_sym_expr_u64<B: SimtBuilder>(
    b: &B,
    sym: &SymExpr,
    env: &LowerEnv<'_, B>,
) -> Result<B::U64, String> {
    eval_sym_expr_u64_memo(b, sym, env, None)
}

pub(super) fn eval_sym_expr_u64_memo<B: SimtBuilder>(
    b: &B,
    sym: &SymExpr,
    env: &LowerEnv<'_, B>,
    mut memo: Option<&mut HashMap<SymExpr, SimtVal64<B>>>,
) -> Result<B::U64, String> {
    fn sub_u64<B: SimtBuilder>(b: &B, lhs: B::U64, rhs: B::U64) -> B::U64 {
        b.sub_u64(lhs, rhs)
    }

    fn eval_64<B: SimtBuilder>(
        b: &B,
        sym: &SymExpr,
        env: &LowerEnv<'_, B>,
        memo: &mut Option<&mut HashMap<SymExpr, SimtVal64<B>>>,
        visited: &mut Vec<(TensorId, usize)>,
    ) -> Result<SimtVal64<B>, String> {
        if let Some(cache) = memo.as_deref() {
            if let Some(&hit) = cache.get(sym) {
                return Ok(hit);
            }
        }
        let val = match sym {
            SymExpr::Const(v) => {
                let u = u64::try_from(*v)
                    .map_err(|_| format!("negative symbolic 64-bit byte expression {v}"))?;
                SimtVal64::Const(u)
            }
            SymExpr::Param(vid) => match env.resolve_val(b, *vid)? {
                TypedVal::U64(v) => SimtVal64::U64(v),
                other => SimtVal64::U32(coerce_to_u32(b, other)?),
            },
            SymExpr::Axis(aid) => SimtVal64::U32(
                env.get_axis(*aid)
                    .ok_or_else(|| format!("unbound axis {aid:?} in SymExpr (u64)"))?,
            ),
            SymExpr::Extent { tensor, axis } => {
                if let Some(&w) = env.ctx.abi.extent_params.get(&(*tensor, *axis)) {
                    SimtVal64::U32(b.load_param_u32(w))
                } else if visited.contains(&(*tensor, *axis)) {
                    return Err(format!(
                        "missing ABI extent parameter for cyclic/self-referential extent ({tensor:?}, axis={axis}) in LoweringContext::extent_params"
                    ));
                } else if let Some(ext) = env
                    .ctx
                    .abi
                    .tensor_extents
                    .get(tensor)
                    .and_then(|exts| exts.get(*axis))
                {
                    visited.push((*tensor, *axis));
                    let res = eval_64(b, ext, env, memo, visited);
                    visited.pop();
                    res?
                } else {
                    return Err(format!(
                        "missing extent for ({tensor:?}, axis={axis}) in LoweringContext::extent_params / tensor_extents"
                    ));
                }
            }
            SymExpr::Add(a, c) => {
                let va = eval_64(b, a, env, memo, visited)?;
                let vc = eval_64(b, c, env, memo, visited)?;
                add_simt64(b, va, vc)?
            }
            SymExpr::Sub(a, c) => {
                let va = eval_64(b, a, env, memo, visited)?;
                let vc = eval_64(b, c, env, memo, visited)?;
                match (va, vc) {
                    (SimtVal64::Const(x), SimtVal64::Const(y)) => x
                        .checked_sub(y)
                        .map(SimtVal64::Const)
                        .ok_or_else(|| format!("SymExpr u64 sub underflow: {x} - {y}"))?,
                    (x, SimtVal64::Const(0)) => x,
                    (x, y) => SimtVal64::U64(sub_u64(b, x.into_u64(b), y.into_u64(b))),
                }
            }
            SymExpr::Mul(a, c) => {
                let va = eval_64(b, a, env, memo, visited)?;
                let vc = eval_64(b, c, env, memo, visited)?;
                mul_simt64(b, va, vc)?
            }
            SymExpr::FloorDiv(a, c) => {
                let va = eval_64(b, a, env, memo, visited)?;
                let vc = eval_64(b, c, env, memo, visited)?;
                match (va, vc) {
                    (_, SimtVal64::Const(0)) => {
                        return Err("SymExpr u64 FloorDiv by zero".to_string());
                    }
                    (x, SimtVal64::Const(1)) => x,
                    (SimtVal64::Const(x), SimtVal64::Const(y)) => SimtVal64::Const(x / y),
                    (SimtVal64::U32(x), SimtVal64::Const(y))
                        if y.is_power_of_two() && y <= u64::from(u32::MAX) =>
                    {
                        SimtVal64::U32(b.shr_u32(x, b.const_u32(y.trailing_zeros())))
                    }
                    (SimtVal64::U64(x), SimtVal64::Const(y)) if y.is_power_of_two() => {
                        SimtVal64::U64(b.shr_u64(x, b.const_u32(y.trailing_zeros())))
                    }
                    (SimtVal64::U32(x), SimtVal64::U32(y)) => SimtVal64::U32(b.div_u32(x, y)),
                    (x, y) => SimtVal64::U64(b.div_u64(x.into_u64(b), y.into_u64(b))),
                }
            }
            SymExpr::CeilDiv(a, c) => {
                let va = eval_64(b, a, env, memo, visited)?;
                let vc = eval_64(b, c, env, memo, visited)?;
                match (va, vc) {
                    (_, SimtVal64::Const(0)) => {
                        return Err("SymExpr u64 CeilDiv by zero".to_string());
                    }
                    (x, SimtVal64::Const(1)) => x,
                    (SimtVal64::Const(x), SimtVal64::Const(y)) => {
                        SimtVal64::Const(x.div_ceil(y))
                    }
                    (x, SimtVal64::Const(k)) if k.is_power_of_two() => {
                        // Overflow-free power-of-2 ceil(x / k): if x == 0 { 0 } else { ((x - 1) >> shift) + 1 }.
                        let x64 = x.into_u64(b);
                        let zero = b.const_u64(0);
                        let one = b.const_u64(1);
                        let cell = b.alloc_u64(zero);
                        let nz = b.cmp_u64(SimtCmp::Ne, x64, zero);
                        b.if_else(
                            nz,
                            |b| {
                                let xm1 = sub_u64(b, x64, one);
                                let q = b.shr_u64(xm1, b.const_u32(k.trailing_zeros()));
                                b.assign_u64(cell, b.add_base_u64(q, one));
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        SimtVal64::U64(cell)
                    }
                    (x, y) => {
                        // Overflow-free unsigned ceil(x / y): if x == 0 { 0 } else { (x - 1) / y + 1 }.
                        let x64 = x.into_u64(b);
                        let y64 = y.into_u64(b);
                        let zero = b.const_u64(0);
                        let one = b.const_u64(1);
                        let cell = b.alloc_u64(zero);
                        let nz = b.cmp_u64(SimtCmp::Ne, x64, zero);
                        b.if_else(
                            nz,
                            |b| {
                                let xm1 = sub_u64(b, x64, one);
                                let q = b.div_u64(xm1, y64);
                                b.assign_u64(cell, b.add_base_u64(q, one));
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        SimtVal64::U64(cell)
                    }
                }
            }
            SymExpr::Max(a, c) => {
                let va = eval_64(b, a, env, memo, visited)?;
                let vc = eval_64(b, c, env, memo, visited)?;
                match (va, vc) {
                    (SimtVal64::Const(x), SimtVal64::Const(y)) => SimtVal64::Const(x.max(y)),
                    (x, y) => {
                        let x64 = x.into_u64(b);
                        let y64 = y.into_u64(b);
                        let cell = b.alloc_u64(y64);
                        let gt = b.cmp_u64(SimtCmp::Gt, x64, y64);
                        b.if_else(
                            gt,
                            |b| {
                                b.assign_u64(cell, x64);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        SimtVal64::U64(cell)
                    }
                }
            }
            SymExpr::Min(a, c) => {
                let va = eval_64(b, a, env, memo, visited)?;
                let vc = eval_64(b, c, env, memo, visited)?;
                match (va, vc) {
                    (SimtVal64::Const(x), SimtVal64::Const(y)) => SimtVal64::Const(x.min(y)),
                    (x, y) => {
                        let x64 = x.into_u64(b);
                        let y64 = y.into_u64(b);
                        let cell = b.alloc_u64(y64);
                        let lt = b.cmp_u64(SimtCmp::Lt, x64, y64);
                        b.if_else(
                            lt,
                            |b| {
                                b.assign_u64(cell, x64);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                        SimtVal64::U64(cell)
                    }
                }
            }
        };
        if let Some(cache) = memo.as_deref_mut() {
            cache.insert(sym.clone(), val);
        }
        Ok(val)
    }

    Ok(eval_64(b, sym, env, &mut memo, &mut Vec::new())?.into_u64(b))
}

pub(super) fn map_sync_scope(scope: SyncScope) -> MemScope {
    match scope {
        SyncScope::Workgroup => MemScope::Workgroup,
        SyncScope::Device => MemScope::Device,
        SyncScope::System => MemScope::System,
    }
}

/// Return the minimum column count required for a `+8`-byte `SLOT_ANSWER`
/// companion word when `tensor` is structurally proven to be an unpitched,
/// dense-contiguous 2D awaited exchange-slot ring table:
fn try_const_i64_index_in_maps(
    expr: &PureExpr,
    val_defs: &HashMap<ValId, Stmt>,
) -> Option<i64> {
    let scalar = match expr {
        PureExpr::Const(c) => Some(*c),
        PureExpr::Val(vid) => match val_defs.get(vid) {
            Some(Stmt::Let {
                expr: PureExpr::Const(c),
                ..
            }) => Some(*c),
            Some(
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
                | Stmt::Return { .. },
            )
            | None => None,
        },
        _ => None,
    }?;
    match scalar {
        ReferenceScalar::I32(v) => Some(i64::from(v)),
        ReferenceScalar::U32(v) => Some(i64::from(v)),
        ReferenceScalar::U64(v) => i64::try_from(v).ok(),
        _ => None,
    }
}

fn try_const_i64_index<B: SimtBuilder>(expr: &PureExpr, env: &LowerEnv<'_, B>) -> Option<i64> {
    try_const_i64_index_in_maps(expr, env.ctx.index.val_defs())
}

/// Representable signed `i64` subset `[min, max]` of an integer `DType` in which
/// wrapping target-width arithmetic is guaranteed to match exact mathematical
/// arithmetic (`mwwpbu #2`). Returns `None` for float and `Bool` types.
fn int_dtype_bounds(dtype: DType) -> Option<(i64, i64)> {
    match dtype {
        DType::I32 => Some((i64::from(i32::MIN), i64::from(i32::MAX))),
        DType::U32 => Some((0, i64::from(u32::MAX))),
        DType::U64 => Some((0, i64::MAX)),
        DType::F32 | DType::F16 | DType::BF16 | DType::Bool => None,
    }
}

/// Admit `[lo, hi]` only when every value in the interval fits strictly within
/// `dtype` without wrapping or truncation.
fn fits_int_dtype(lo: i64, hi: i64, dtype: DType) -> Option<(i64, i64)> {
    let (min_v, max_v) = int_dtype_bounds(dtype)?;
    (lo <= hi && lo >= min_v && hi <= max_v).then_some((lo, hi))
}

/// Conservatively prove an inclusive static integer range `[lo, hi]` such that
/// `lo <= expr <= hi` holds for every runtime evaluation of `expr` without
/// target-width wrapping or narrowing truncation (`mv9avh`, `mwwpbu #2`).
///
/// Recognizes constants, bounded loop axes (`axis_bounds`), `Let`-bound
/// expressions, modulo (`x % M`), bitmask (`x & mask`), integer division,
/// exact non-narrowing integer casts, and target-width-checked affine
/// combinations (`+`, `-`, `*`, `<<`, `Select`).
/// Returns `None` whenever a sound static bound cannot be established.
fn try_i64_index_range_in_maps(
    expr: &PureExpr,
    val_defs: &HashMap<ValId, Stmt>,
    axis_bounds: &HashMap<AxisId, (SymExpr, SymExpr)>,
    depth: usize,
) -> Option<(i64, i64)> {
    if depth > 16 {
        return None;
    }
    if let Some(k) = try_const_i64_index_in_maps(expr, val_defs) {
        return Some((k, k));
    }
    match expr {
        PureExpr::Axis(aid) => {
            let (start, end) = axis_bounds.get(aid)?;
            match (start.simplify(), end.simplify()) {
                (SymExpr::Const(s), SymExpr::Const(e)) if e > s => Some((s, e - 1)),
                _ => None,
            }
        }
        PureExpr::Val(vid) => match val_defs.get(vid) {
            Some(Stmt::Let { expr, .. }) => {
                try_i64_index_range_in_maps(expr, val_defs, axis_bounds, depth + 1)
            }
            Some(Stmt::DivRem {
                is_rem: true,
                lhs,
                rhs,
                dtype,
                ..
            }) => {
                let m = try_const_i64_index_in_maps(rhs, val_defs)?;
                if m <= 0 {
                    return None;
                }
                let lhs_nonneg = matches!(dtype, DType::U32 | DType::U64)
                    || try_i64_index_range_in_maps(lhs, val_defs, axis_bounds, depth + 1)
                        .is_some_and(|(lo, _)| lo >= 0);
                if lhs_nonneg {
                    fits_int_dtype(0, m - 1, *dtype)
                } else {
                    None
                }
            }
            Some(Stmt::DivRem {
                is_rem: false,
                lhs,
                rhs,
                dtype,
                ..
            }) => {
                let d = try_const_i64_index_in_maps(rhs, val_defs)?;
                if d <= 0 {
                    return None;
                }
                let (lo, hi) =
                    try_i64_index_range_in_maps(lhs, val_defs, axis_bounds, depth + 1)?;
                if lo >= 0 {
                    fits_int_dtype(lo / d, hi / d, *dtype)
                } else {
                    None
                }
            }
            Some(
                Stmt::Load { .. }
                | Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::If { .. }
                | Stmt::For { .. }
                | Stmt::While { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. },
            )
            | None => None,
        },
        PureExpr::Cast { arg, from, to } => {
            // Preserve exact integer-to-integer casts whose proven `[lo, hi]`
            // fits strictly within BOTH `from` and `to` without wrapping or
            // truncation (`mwwpbu #2`, `mg7sxe #2`).
            if int_dtype_bounds(*from).is_none() || int_dtype_bounds(*to).is_none() {
                return None;
            }
            let (lo, hi) = try_i64_index_range_in_maps(arg, val_defs, axis_bounds, depth + 1)?;
            let (lo, hi) = fits_int_dtype(lo, hi, *from)?;
            fits_int_dtype(lo, hi, *to)
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => match op {
            PureBinaryOp::Add => {
                let (l_lo, l_hi) =
                    try_i64_index_range_in_maps(lhs, val_defs, axis_bounds, depth + 1)?;
                let (r_lo, r_hi) =
                    try_i64_index_range_in_maps(rhs, val_defs, axis_bounds, depth + 1)?;
                fits_int_dtype(l_lo.checked_add(r_lo)?, l_hi.checked_add(r_hi)?, *dtype)
            }
            PureBinaryOp::Sub => {
                let (l_lo, l_hi) =
                    try_i64_index_range_in_maps(lhs, val_defs, axis_bounds, depth + 1)?;
                let (r_lo, r_hi) =
                    try_i64_index_range_in_maps(rhs, val_defs, axis_bounds, depth + 1)?;
                fits_int_dtype(l_lo.checked_sub(r_hi)?, l_hi.checked_sub(r_lo)?, *dtype)
            }
            PureBinaryOp::Mul => {
                let (l_lo, l_hi) =
                    try_i64_index_range_in_maps(lhs, val_defs, axis_bounds, depth + 1)?;
                let (r_lo, r_hi) =
                    try_i64_index_range_in_maps(rhs, val_defs, axis_bounds, depth + 1)?;
                if l_lo >= 0 && r_lo >= 0 {
                    fits_int_dtype(l_lo.checked_mul(r_lo)?, l_hi.checked_mul(r_hi)?, *dtype)
                } else {
                    None
                }
            }
            PureBinaryOp::Shl => {
                let max_shift = match dtype {
                    DType::I32 => 31,
                    DType::U32 => 32,
                    DType::U64 => 63,
                    DType::F32 | DType::F16 | DType::BF16 | DType::Bool => return None,
                };
                let (l_lo, l_hi) =
                    try_i64_index_range_in_maps(lhs, val_defs, axis_bounds, depth + 1)?;
                let shift = try_const_i64_index_in_maps(rhs, val_defs)?;
                if l_lo >= 0 && (0..max_shift).contains(&shift) {
                    let scale = 1i64 << shift;
                    fits_int_dtype(
                        l_lo.checked_mul(scale)?,
                        l_hi.checked_mul(scale)?,
                        *dtype,
                    )
                } else {
                    None
                }
            }
            PureBinaryOp::BitAnd => {
                int_dtype_bounds(*dtype)?;
                if let Some(mask) = try_const_i64_index_in_maps(rhs, val_defs) {
                    if mask >= 0 {
                        return fits_int_dtype(0, mask, *dtype);
                    }
                }
                if let Some(mask) = try_const_i64_index_in_maps(lhs, val_defs) {
                    if mask >= 0 {
                        return fits_int_dtype(0, mask, *dtype);
                    }
                }
                None
            }
            _ => None,
        },
        PureExpr::Select {
            then_val,
            else_val,
            dtype,
            ..
        } => {
            let (t_lo, t_hi) =
                try_i64_index_range_in_maps(then_val, val_defs, axis_bounds, depth + 1)?;
            let (e_lo, e_hi) =
                try_i64_index_range_in_maps(else_val, val_defs, axis_bounds, depth + 1)?;
            fits_int_dtype(t_lo.min(e_lo), t_hi.max(e_hi), *dtype)
        }
        _ => None,
    }
}

fn try_i64_index_range<B: SimtBuilder>(
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
    depth: usize,
) -> Option<(i64, i64)> {
    try_i64_index_range_in_maps(
        expr,
        env.ctx.index.val_defs(),
        env.ctx.index.axis_bounds(),
        depth,
    )
}

fn gcd_i64_nonneg(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Conservatively compute a non-negative constant divisor `d` such that `d | expr`
/// (`d == 0` denotes exact zero, divisible by every integer; `d == 1` denotes unknown).
/// Binds domain-proven divisors strictly to the exact simplified `SymExpr`.
fn sym_expr_const_divisor(expr: &SymExpr, proven_divisors: &[(SymExpr, i64)]) -> i64 {
    let s = expr.simplify();
    let known = proven_divisors
        .iter()
        .find_map(|(pe, d)| (*pe == s && *d > 1).then_some(*d))
        .unwrap_or(1);
    let structural = match s {
        SymExpr::Const(v) => v.abs(),
        SymExpr::Mul(a, b) => {
            let da = sym_expr_const_divisor(&a, proven_divisors);
            let db = sym_expr_const_divisor(&b, proven_divisors);
            if da == 0 || db == 0 {
                0
            } else {
                da.saturating_mul(db)
            }
        }
        SymExpr::Add(a, b) | SymExpr::Sub(a, b) => {
            let da = sym_expr_const_divisor(&a, proven_divisors);
            let db = sym_expr_const_divisor(&b, proven_divisors);
            gcd_i64_nonneg(da, db)
        }
        _ => 1,
    };
    if structural == 0 {
        0
    } else if known > 1 {
        let g = gcd_i64_nonneg(known, structural);
        if g > 0 {
            (known / g).saturating_mul(structural)
        } else {
            known
        }
    } else {
        structural
    }
}

/// Conservatively compute a non-negative constant divisor `d` such that `d | expr`
/// (`d == 0` denotes exact zero, divisible by every integer; `d == 1` denotes unknown).
/// Follows SSA `PureExpr::Val` bindings through `env.ctx.index.val_defs()`.
fn pure_expr_const_divisor<B: SimtBuilder>(
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
    depth: usize,
) -> i64 {
    if depth > 16 {
        return 1;
    }
    if let Some(c) = try_const_i64_index(expr, env) {
        return c.abs();
    }
    match expr {
        PureExpr::Val(v) => match env.ctx.index.val_defs().get(v) {
            Some(Stmt::Let { expr: def, .. }) => pure_expr_const_divisor(def, env, depth + 1),
            Some(
                Stmt::DivRem { .. }
                | Stmt::Load { .. }
                | Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::If { .. }
                | Stmt::For { .. }
                | Stmt::While { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. },
            )
            | None => 1,
        },
        PureExpr::Cast { arg, from, to } => {
            if int_dtype_bounds(*from).is_some() && int_dtype_bounds(*to).is_some() {
                let d = pure_expr_const_divisor(arg, env, depth + 1);
                if to.bytes() >= from.bytes() {
                    d
                } else {
                    let bits = u32::from(to.bytes()) * 8;
                    if bits < 63 {
                        gcd_i64_nonneg(d, 1i64 << bits)
                    } else {
                        d
                    }
                }
            } else {
                1
            }
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            let raw_div = match op {
                PureBinaryOp::Add | PureBinaryOp::Sub => gcd_i64_nonneg(
                    pure_expr_const_divisor(lhs, env, depth + 1),
                    pure_expr_const_divisor(rhs, env, depth + 1),
                ),
                PureBinaryOp::Mul => {
                    let dl = pure_expr_const_divisor(lhs, env, depth + 1);
                    let dr = pure_expr_const_divisor(rhs, env, depth + 1);
                    if dl == 0 || dr == 0 {
                        0
                    } else {
                        dl.saturating_mul(dr)
                    }
                }
                PureBinaryOp::Shl => {
                    if let Some(s) = try_const_i64_index(rhs, env) {
                        if (0..=30).contains(&s) {
                            let dl = pure_expr_const_divisor(lhs, env, depth + 1);
                            if dl == 0 {
                                0
                            } else {
                                dl.saturating_mul(1i64 << s)
                            }
                        } else {
                            1
                        }
                    } else {
                        1
                    }
                }
                PureBinaryOp::BitAnd => {
                    let mut d = 1i64;
                    if let Some(m) = try_const_i64_index(rhs, env) {
                        d = if m == 0 {
                            0
                        } else {
                            d.max(1i64 << m.trailing_zeros().min(30))
                        };
                    }
                    if let Some(m) = try_const_i64_index(lhs, env) {
                        d = if m == 0 {
                            0
                        } else {
                            d.max(1i64 << m.trailing_zeros().min(30))
                        };
                    }
                    return d;
                }
                _ => return 1,
            };
            // Modular arithmetic on N-bit integers (`mod 2^N`) only preserves
            // divisors that divide `2^N` unless the expression is statically
            // proven not to wrap in `dtype` (e.g., `10 * 858993460 == 8 (mod 2^32)`,
            // so `gcd(10, 2^32) = 2`, NOT 10 — Astra `mg7sxe` #2).
            let bits = u32::from(dtype.bytes()) * 8;
            if bits > 0 && bits < 63 && try_i64_index_range(expr, env, 0).is_none() {
                gcd_i64_nonneg(raw_div, 1i64 << bits)
            } else {
                raw_div
            }
        }
        PureExpr::Select {
            then_val, else_val, ..
        } => gcd_i64_nonneg(
            pure_expr_const_divisor(then_val, env, depth + 1),
            pure_expr_const_divisor(else_val, env, depth + 1),
        ),
        _ => 1,
    }
}

/// Convert a `PureExpr` into an equivalent `SymExpr` (peeling `Let` bindings
/// and non-narrowing integer casts) for symbolic extent/modulus matching.
fn pure_expr_as_sym_expr<B: SimtBuilder>(
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
    depth: usize,
) -> Option<SymExpr> {
    if depth > 16 {
        return None;
    }
    if let Some(c) = try_const_i64_index(expr, env) {
        return Some(SymExpr::Const(c));
    }
    match expr {
        PureExpr::Val(v) => match env.ctx.index.val_defs().get(v) {
            Some(Stmt::Let { expr: def, .. }) => pure_expr_as_sym_expr(def, env, depth + 1),
            Some(Stmt::DivRem {
                is_rem: false,
                lhs,
                rhs,
                ..
            }) => Some(
                SymExpr::FloorDiv(
                    Box::new(pure_expr_as_sym_expr(lhs, env, depth + 1)?),
                    Box::new(pure_expr_as_sym_expr(rhs, env, depth + 1)?),
                )
                .simplify(),
            ),
            Some(
                Stmt::DivRem { is_rem: true, .. }
                | Stmt::Load { .. }
                | Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::If { .. }
                | Stmt::For { .. }
                | Stmt::While { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. },
            )
            | None => Some(SymExpr::Param(*v)),
        },
        PureExpr::Extent { tensor, axis } => Some(SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        }),
        PureExpr::Axis(a) => Some(SymExpr::Axis(*a)),
        PureExpr::Cast { arg, from, to }
            if matches!(from, DType::I32 | DType::U32 | DType::U64)
                && matches!(to, DType::I32 | DType::U32 | DType::U64) =>
        {
            pure_expr_as_sym_expr(arg, env, depth + 1)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => Some(
            SymExpr::Add(
                Box::new(pure_expr_as_sym_expr(lhs, env, depth + 1)?),
                Box::new(pure_expr_as_sym_expr(rhs, env, depth + 1)?),
            )
            .simplify(),
        ),
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => Some(
            SymExpr::Sub(
                Box::new(pure_expr_as_sym_expr(lhs, env, depth + 1)?),
                Box::new(pure_expr_as_sym_expr(rhs, env, depth + 1)?),
            )
            .simplify(),
        ),
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => Some(
            SymExpr::Mul(
                Box::new(pure_expr_as_sym_expr(lhs, env, depth + 1)?),
                Box::new(pure_expr_as_sym_expr(rhs, env, depth + 1)?),
            )
            .simplify(),
        ),
        _ => None,
    }
}

/// Factor a positive constant `d` out of `expr`, returning `q` such that
/// `expr == d * q` identically.
fn sym_expr_factor_out_const(expr: &SymExpr, d: i64) -> Option<SymExpr> {
    if d <= 0 {
        return None;
    }
    let s = expr.simplify();
    match s {
        SymExpr::Const(c) if c >= d && c % d == 0 => Some(SymExpr::Const(c / d)),
        SymExpr::Mul(a, b) => {
            if let SymExpr::Const(c) = *a {
                if c > 0 && c % d == 0 {
                    return Some(SymExpr::Mul(Box::new(SymExpr::Const(c / d)), b).simplify());
                }
            }
            if let SymExpr::Const(c) = *b {
                if c > 0 && c % d == 0 {
                    return Some(SymExpr::Mul(a, Box::new(SymExpr::Const(c / d))).simplify());
                }
            }
            if let Some(qa) = sym_expr_factor_out_const(&a, d) {
                return Some(SymExpr::Mul(Box::new(qa), b).simplify());
            }
            if let Some(qb) = sym_expr_factor_out_const(&b, d) {
                return Some(SymExpr::Mul(a, Box::new(qb)).simplify());
            }
            None
        }
        _ => None,
    }
}

/// Sound block-multiple record coverage proof (Astra `mg7sxe` #2):
/// proves BOTH `0 <= idx < ext_s` AND no target-width wrap on `idx = k * D`
/// with `D >= min_record_elems`, `ext_s == D * M`, `M >= 1`, and `0 <= k < M`,
/// so `0 <= k * D <= ext_s - D < ext_s <= i32::MAX` and `ext_s - idx >= D >= min_record_elems`.
///
/// Rejects unbounded `10 * x` (32-bit wrap `10 * 858993460 == 8`) and
/// out-of-bounds constants (`idx = 10` on `W = 10`).
fn prove_bounded_block_multiple<B: SimtBuilder>(
    ext_s: &SymExpr,
    idx: &PureExpr,
    min_record_elems: i64,
    proven_min_extent: Option<i64>,
    proven_divisors: &[(SymExpr, i64)],
    env: &LowerEnv<'_, B>,
) -> bool {
    let val_defs = env.ctx.index.val_defs();
    // 1. Peel `Let` bindings and wide integer casts (`I32 | U32 | U64`) on `idx`.
    let mut cur = idx;
    for _ in 0..16 {
        match cur {
            PureExpr::Val(v) => match val_defs.get(v) {
                Some(Stmt::Let { expr: def, .. }) => cur = def,
                Some(
                    Stmt::DivRem { .. }
                    | Stmt::Load { .. }
                    | Stmt::Store { .. }
                    | Stmt::Repack { .. }
                    | Stmt::Atomic { .. }
                    | Stmt::If { .. }
                    | Stmt::For { .. }
                    | Stmt::While { .. }
                    | Stmt::Check { .. }
                    | Stmt::Return { .. },
                )
                | None => break,
            },
            PureExpr::Cast { arg, from, to }
                if matches!(from, DType::I32 | DType::U32 | DType::U64)
                    && matches!(to, DType::I32 | DType::U32 | DType::U64) =>
            {
                cur = arg;
            }
            _ => break,
        }
    }

    // 2. Match `cur` as `k * D` (or `D * k` or `k << s`) in a wide integer dtype.
    let (k_expr, block_d) = match cur {
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            dtype,
        } if matches!(dtype, DType::I32 | DType::U32 | DType::U64) => {
            if let Some(d) = try_const_i64_index(rhs, env) {
                (lhs.as_ref(), d)
            } else if let Some(d) = try_const_i64_index(lhs, env) {
                (rhs.as_ref(), d)
            } else {
                return false;
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Shl,
            lhs,
            rhs,
            dtype,
        } if matches!(dtype, DType::I32 | DType::U32 | DType::U64) => {
            let Some(s) = try_const_i64_index(rhs, env) else {
                return false;
            };
            if !(0..=30).contains(&s) {
                return false;
            }
            (lhs.as_ref(), 1i64 << s)
        }
        _ => return false,
    };

    if block_d < min_record_elems {
        return false;
    }

    // 3. Require `ext_s == block_d * M` with `M >= 1` proven (`min_extent >= block_d`).
    //    When `block_d | ext_s` is domain-proven in `proven_divisors` (e.g.
    //    `scratch.extent(1)` where `LANES = scratch.extent(1) / 10`), `M` is
    //    exactly `FloorDiv(ext_s, block_d)`.
    let quotient_m = if let Some(q) = sym_expr_factor_out_const(ext_s, block_d) {
        q
    } else {
        let ext_div = sym_expr_const_divisor(ext_s, proven_divisors);
        if ext_div > 0 && ext_div % block_d == 0 {
            SymExpr::FloorDiv(Box::new(ext_s.clone()), Box::new(SymExpr::Const(block_d))).simplify()
        } else {
            return false;
        }
    };
    let min_ok = match ext_s {
        SymExpr::Const(e) => *e >= block_d && (*e - block_d) <= i64::from(i32::MAX),
        _ => proven_min_extent.is_some_and(|min_e| min_e >= block_d),
    };
    if !min_ok {
        return false;
    }

    // 4. Prove `0 <= k_expr < quotient_m` (no wrap in `I32`/`U32`/`U64` since
    //    `0 <= k * D <= ext_s - D < ext_s <= i32::MAX`).
    let mut k_cur = k_expr;
    for _ in 0..16 {
        match k_cur {
            PureExpr::Val(v) => match val_defs.get(v) {
                Some(Stmt::Let { expr: def, .. }) => k_cur = def,
                Some(Stmt::DivRem {
                    is_rem: true,
                    lhs,
                    rhs,
                    dtype,
                    ..
                }) => {
                    let nonneg = matches!(dtype, DType::U32 | DType::U64)
                        || try_i64_index_range(lhs, env, 0).is_some_and(|(lo, _)| lo >= 0);
                    if nonneg
                        && pure_expr_as_sym_expr(rhs, env, 0)
                            .is_some_and(|r| r.simplify() == quotient_m)
                    {
                        return true;
                    }
                    return false;
                }
                Some(
                    Stmt::DivRem { is_rem: false, .. }
                    | Stmt::Load { .. }
                    | Stmt::Store { .. }
                    | Stmt::Repack { .. }
                    | Stmt::Atomic { .. }
                    | Stmt::If { .. }
                    | Stmt::For { .. }
                    | Stmt::While { .. }
                    | Stmt::Check { .. }
                    | Stmt::Return { .. },
                )
                | None => break,
            },
            PureExpr::Cast { arg, from, to }
                if matches!(from, DType::I32 | DType::U32 | DType::U64)
                    && matches!(to, DType::I32 | DType::U32 | DType::U64) =>
            {
                k_cur = arg;
            }
            PureExpr::Axis(aid) => {
                if let Some((start, end)) = env.ctx.index.axis_bounds().get(aid) {
                    if matches!(start.simplify(), SymExpr::Const(s) if s >= 0)
                        && end.simplify() == quotient_m
                    {
                        return true;
                    }
                }
                return false;
            }
            _ => break,
        }
    }

    if let SymExpr::Const(m) = quotient_m {
        if try_i64_index_range(k_expr, env, 0).is_some_and(|(lo, hi)| lo >= 0 && hi < m) {
            return true;
        }
    }
    false
}

/// Single-owner physical slot layout & watchdog eligibility proof shared by
/// BOTH inline `AtomicOp::AwaitSlot` and `ProtocolNode` (`lower_in_dispatch_wait`).
///
/// Proves:
/// 1. Element size (`elem_bytes` in `{4, 8}`), unit innermost stride, and
///    contiguous logical view (`slot_view != Some(SlotViewBound::NonContiguous)`).
/// 2. 8-byte alignment of the slot base address (required by 64-bit `req`/`ans`
///    system-scope atomics): tensor `byte_offset` is 8-byte aligned and for
///    4-byte elements, the linear element offset is provably even.
/// 3. Mandatory 16-byte `(SLOT_REQUEST, SLOT_ANSWER)` record fits within BOTH
///    the physical tensor's innermost remaining extent AND (when present) the
///    logical view's innermost remaining extent (`slot_view`).
///    When `require_exact_record` is `true` (inline `AwaitSlot`), fails closed
///    with `Err` on any alignment, contiguity, or 16-byte record violation.
/// 4. Watchdog eligibility (`WatchdogGuard`): requires `allow_watchdog`,
///    write permission on `tensor`, AND `>= 32` contiguous bytes remaining
///    (`SLOT_REQUEST` +0B, `SLOT_ANSWER` +8B, `SLOT_PULSE` +16B, `SLOT_EXPIRED`
///    +24B) in BOTH the physical tensor AND the logical view (`slot_view`).
pub(super) fn prove_slot_layout<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: &[PureExpr],
    slot_view: Option<&seismic_loop_ir::SlotViewBound>,
    require_exact_record: bool,
    allow_watchdog: bool,
    env: &LowerEnv<'_, B>,
) -> Result<super::WatchdogGuard<B::Pred>, String> {
    // Owner 1 (`loop-ir` lift) fast path: consume the proven `RingSlotRef`
    // directly without re-proving ad-hoc AST bounds. Only discharge physical
    // ABI obligations that `loop-ir` cannot observe (`tensor_byte_offsets` and
    // non-`&await` dynamic `stride_params`).
    if let Some(seismic_loop_ir::SlotViewBound::Contiguous {
        ring_slot: Some(ring_slot),
        ..
    }) = slot_view
    {
        if ring_slot.tensor != tensor || ring_slot.record_bytes < 16 {
            if require_exact_record {
                return Err(format!(
                    "AwaitSlot on {tensor:?} has invalid RingSlotRef (tensor={:?}, record_bytes={})",
                    ring_slot.tensor, ring_slot.record_bytes
                ));
            }
            return Ok(super::WatchdogGuard::Never);
        }
        let align = i64::from(ring_slot.origin_align_bytes.max(8));
        let byte_off_aligned = match env.ctx.abi.tensor_byte_offsets.get(&tensor) {
            None => true,
            Some(off) => matches!(off.simplify(), SymExpr::Const(v) if v >= 0 && v % align == 0),
        };
        if !byte_off_aligned {
            if require_exact_record {
                return Err(format!(
                    "AwaitSlot on {tensor:?} has non-{align}-byte-aligned tensor byte_offset"
                ));
            }
            return Ok(super::WatchdogGuard::Never);
        }
        let bind_enforced_ring_layout = env.ctx.abi.awaited_tensors.contains(&tensor);
        if !bind_enforced_ring_layout {
            if let Some(strides) = env.ctx.abi.tensor_strides.get(&tensor) {
                let last_ax = strides.len().saturating_sub(1);
                if env.ctx.abi.stride_params.contains_key(&(tensor, last_ax)) {
                    if require_exact_record {
                        return Err(format!(
                            "AwaitSlot on {tensor:?} has dynamic runtime innermost stride parameter (not statically unit stride)"
                        ));
                    }
                    return Ok(super::WatchdogGuard::Never);
                }
                if strides.last().is_some_and(|s| s.simplify() != SymExpr::Const(1)) {
                    if require_exact_record {
                        return Err(format!(
                            "AwaitSlot on {tensor:?} requires unit innermost stride"
                        ));
                    }
                    return Ok(super::WatchdogGuard::Never);
                }
            }
        }
        return Ok(
            if allow_watchdog && ring_slot.writable && ring_slot.record_bytes >= 32 {
                super::WatchdogGuard::Always
            } else {
                super::WatchdogGuard::Never
            },
        );
    }

    if matches!(slot_view, Some(seismic_loop_ir::SlotViewBound::NonContiguous)) {
        if require_exact_record {
            return Err(format!(
                "AwaitSlot on {tensor:?} requires a contiguous innermost view (non-contiguous transform rejected)"
            ));
        }
        return Ok(super::WatchdogGuard::Never);
    }

    let elem_bytes = match env.ctx.elem_bytes(tensor) {
        Ok(eb) if eb == 4 || eb == 8 => eb,
        Ok(eb) => {
            if require_exact_record {
                return Err(format!(
                    "AwaitSlot on {tensor:?} requires 4-byte or 8-byte elements, got {eb}"
                ));
            }
            return Ok(super::WatchdogGuard::Never);
        }
        Err(err) => {
            if require_exact_record {
                return Err(err);
            }
            return Ok(super::WatchdogGuard::Never);
        }
    };
    let min_record_elems = i64::from(16 / elem_bytes);
    let min_watchdog_elems = i64::from(32 / elem_bytes);

    let Some(exts) = env.ctx.abi.tensor_extents.get(&tensor) else {
        if require_exact_record {
            return Err(format!(
                "AwaitSlot on {tensor:?} missing tensor_extents metadata"
            ));
        }
        return Ok(super::WatchdogGuard::Never);
    };
    let Some(strides) = env.ctx.abi.tensor_strides.get(&tensor) else {
        if require_exact_record {
            return Err(format!(
                "AwaitSlot on {tensor:?} missing tensor_strides metadata"
            ));
        }
        return Ok(super::WatchdogGuard::Never);
    };
    if exts.is_empty() || exts.len() != indices.len() || strides.len() != indices.len() {
        if require_exact_record {
            return Err(format!(
                "AwaitSlot on {tensor:?} rank mismatch: extents={}, strides={}, indices={}",
                exts.len(),
                strides.len(),
                indices.len()
            ));
        }
        return Ok(super::WatchdogGuard::Never);
    }
    let last_ax = strides.len() - 1;
    // Runtime bind enforcement (`native/mod.rs` + `native/graph.rs`) requires
    // canonical contiguous strides (`BindRequirement::ContiguousLayout`) on
    // every `&await` tensor (`awaited_tensors`), so their runtime `stride_params`
    // match `tensor_strides`. For any other tensor, a runtime `stride_params`
    // entry overrides `tensor_strides` (`addr.rs:565`) with an unproven stride.
    let bind_enforced_contiguous = env.ctx.abi.awaited_tensors.contains(&tensor);
    if !bind_enforced_contiguous && env.ctx.abi.stride_params.contains_key(&(tensor, last_ax)) {
        if require_exact_record {
            return Err(format!(
                "AwaitSlot on {tensor:?} has dynamic runtime innermost stride parameter (not statically unit stride)"
            ));
        }
        return Ok(super::WatchdogGuard::Never);
    }
    let last_stride = strides.last().expect("non-empty strides").simplify();
    if last_stride != SymExpr::Const(1) {
        if require_exact_record {
            return Err(format!(
                "AwaitSlot on {tensor:?} requires unit innermost stride, got {last_stride:?}"
            ));
        }
        return Ok(super::WatchdogGuard::Never);
    }

    // 8-byte alignment proof: base byte_offset must be 8-byte aligned, and for
    // 4-byte elements every axis term `indices[k] * strides[k]` must be provably even.
    let byte_off_aligned = match env.ctx.abi.tensor_byte_offsets.get(&tensor) {
        None => true,
        Some(off) => matches!(off.simplify(), SymExpr::Const(v) if v >= 0 && v % 8 == 0),
    };
    if !byte_off_aligned {
        if require_exact_record {
            return Err(format!(
                "AwaitSlot on {tensor:?} has non-8-byte-aligned tensor byte_offset"
            ));
        }
        return Ok(super::WatchdogGuard::Never);
    }
    let (proven_divisors, phys_proven_min_extent, view_proven_min_extent) = match slot_view {
        Some(seismic_loop_ir::SlotViewBound::Contiguous {
            proven_divisors,
            phys_proven_min_extent,
            view_proven_min_extent,
            ..
        }) => (
            proven_divisors.as_slice(),
            *phys_proven_min_extent,
            *view_proven_min_extent,
        ),
        _ => (&[][..], None, None),
    };
    if elem_bytes == 4 {
        let linear_even = indices
            .iter()
            .zip(strides.iter())
            .enumerate()
            .all(|(ax, (idx, stride))| {
                let i_div = pure_expr_const_divisor(idx, env, 0);
                if i_div == 0 || i_div % 2 == 0 {
                    return true;
                }
                // Discharge 8-byte alignment against the actual bound stride
                // (`addr.rs:565`): if a runtime stride param exists without
                // bind-time contiguity enforcement, decline rather than trusting
                // nominal `tensor_strides` (Astra `m4nppp` #1).
                if !bind_enforced_contiguous
                    && env.ctx.abi.stride_params.contains_key(&(tensor, ax))
                {
                    return false;
                }
                let s_div = sym_expr_const_divisor(stride, proven_divisors);
                s_div == 0 || s_div % 2 == 0
            });
        if !linear_even {
            if require_exact_record {
                return Err(format!(
                    "AwaitSlot on {tensor:?} is not provably 8-byte aligned"
                ));
            }
            return Ok(super::WatchdogGuard::Never);
        }
    }

    let check_record_bound = |ext: &SymExpr,
                              idx: &PureExpr,
                              proven_min_extent: Option<i64>,
                              label: &str|
     -> Result<(), String> {
        let ext_s = ext.simplify();
        let const_idx = try_const_i64_index(idx, env);
        if let Some(k) = const_idx {
            if k < 0 {
                return Err(format!(
                    "AwaitSlot on {tensor:?} ({label}) has negative index {k}"
                ));
            }
        }
        if let (SymExpr::Const(e), Some(i)) = (&ext_s, const_idx) {
            if *e < 0 || (*e - i) < min_record_elems {
                return Err(format!(
                    "AwaitSlot on {tensor:?} ({label}) has only {} elements remaining from index {i} (need >= {min_record_elems} for 16-byte record)",
                    e - i
                ));
            }
        } else if let SymExpr::Const(e) = ext_s {
            // Dynamic index on a static extent: prove `0 <= lo <= idx <= hi` and
            // `e - hi >= min_record_elems` via static interval bounds (loop axes,
            // `% M`, `& mask`, affine combinations); fail closed if unproven (`mv9avh`).
            let proven = try_i64_index_range(idx, env, 0).is_some_and(|(lo, hi)| {
                lo >= 0 && e >= 0 && hi <= e && (e - hi) >= min_record_elems
            });
            if !proven {
                return Err(format!(
                    "AwaitSlot on {tensor:?} ({label}) has dynamic index {idx:?} on extent {e}; remaining record coverage (>= {min_record_elems} elements for 16-byte record) is not statically proven"
                ));
            }
        } else {
            // Symbolic extent (e.g. `[W] i32`): fail closed unless statically proven
            // `ext - idx >= min_record_elems` (Astra mcsgv5 #3), domain-proven
            // `proven_min_extent - idx >= min_record_elems` (e.g. `where FW >= FILE_ENTRY(M * K)`),
            // or block-multiple tiled (`S | ext`, `S | idx`, `S >= min_record_elems`, and
            // `proven_min_extent >= min_record_elems`, e.g. `scratch[slot, lane]` with `S = 10`).
            let const_proven = const_idx.is_some_and(|i| {
                matches!(
                    SymExpr::Sub(Box::new(ext_s.clone()), Box::new(SymExpr::Const(i))).simplify(),
                    SymExpr::Const(rem) if rem >= min_record_elems
                ) || proven_min_extent.is_some_and(|min_e| min_e.saturating_sub(i) >= min_record_elems)
            });
            let block_proven = if !const_proven {
                prove_bounded_block_multiple(
                    &ext_s,
                    idx,
                    min_record_elems,
                    proven_min_extent,
                    proven_divisors,
                    env,
                )
            } else {
                false
            };
            if !const_proven && !block_proven {
                return Err(format!(
                    "AwaitSlot on {tensor:?} ({label}) has symbolic extent {ext_s:?} not statically proven >= offset + {min_record_elems} elements for 16-byte record"
                ));
            }
        }
        Ok(())
    };

    let phys_ext = exts.last().expect("non-empty extents");
    let phys_idx = indices.last().expect("non-empty indices");
    if require_exact_record {
        check_record_bound(phys_ext, phys_idx, phys_proven_min_extent, "physical")?;
        if let Some(seismic_loop_ir::SlotViewBound::Contiguous {
            last_extent,
            last_index,
            ..
        }) = slot_view
        {
            check_record_bound(last_extent, last_index, view_proven_min_extent, "logical view")?;
        }
    }

    // Watchdog eligibility requires write permission on `tensor` AND >= 32 bytes
    // remaining in BOTH the physical tensor and the logical view.
    // Immutable `&await` (`TensorRole::Input` + `StorageAccess::Awaited`) MUST
    // NEVER enable watchdog writes (Astra mcsgv5 #3).
    let is_writable = match env.ctx.index.tensor_access(tensor) {
        Some(seismic_loop_ir::StorageAccess::Awaited) => matches!(
            env.ctx.index.tensor_role(tensor),
            Some(
                seismic_loop_ir::TensorRole::InOut
                    | seismic_loop_ir::TensorRole::Output
                    | seismic_loop_ir::TensorRole::Scratch
            )
        ),
        Some(access) => access.is_mutable(),
        None => false,
    };
    if !allow_watchdog || !is_writable {
        return Ok(super::WatchdogGuard::Never);
    }

    let guard_for_bound =
        |ext: &SymExpr, idx: &PureExpr| -> Result<super::WatchdogGuard<B::Pred>, String> {
            let ext_s = ext.simplify();
            let const_idx = try_const_i64_index(idx, env);
            if let Some(k) = const_idx {
                if k < 0 {
                    return Ok(super::WatchdogGuard::Never);
                }
            }
            if let (SymExpr::Const(e), Some(i)) = (&ext_s, const_idx) {
                return Ok(if *e >= 0 && (*e - i) >= min_watchdog_elems {
                    super::WatchdogGuard::Always
                } else {
                    super::WatchdogGuard::Never
                });
            }
            if let SymExpr::Const(e) = ext_s {
                if e < min_watchdog_elems {
                    return Ok(super::WatchdogGuard::Never);
                }
            }
            let ext_u = eval_sym_expr_u32(b, &ext_s, env)?;
            let idx_u = eval_pure_expr_u32(b, idx, env)?;
            let min_w_u = b.const_u32(min_watchdog_elems as u32);
            let ext_ok = b.cmp_u32(SimtCmp::Ge, ext_u, min_w_u);
            let max_idx = b.sub_u32(ext_u, min_w_u);
            let idx_ok = b.cmp_u32(SimtCmp::Le, idx_u, max_idx);
            Ok(super::WatchdogGuard::Dynamic(b.and_pred(ext_ok, idx_ok)))
        };

    let phys_guard = guard_for_bound(phys_ext, phys_idx)?;
    let Some(seismic_loop_ir::SlotViewBound::Contiguous {
        last_extent,
        last_index,
        ..
    }) = slot_view
    else {
        return Ok(phys_guard);
    };
    let view_guard = guard_for_bound(last_extent, last_index)?;
    Ok(match (phys_guard, view_guard) {
        (super::WatchdogGuard::Never, _) | (_, super::WatchdogGuard::Never) => {
            super::WatchdogGuard::Never
        }
        (super::WatchdogGuard::Always, other) | (other, super::WatchdogGuard::Always) => other,
        (super::WatchdogGuard::Dynamic(p1), super::WatchdogGuard::Dynamic(p2)) => {
            super::WatchdogGuard::Dynamic(b.and_pred(p1, p2))
        }
    })
}

pub(super) fn alloc_mutable_cell<B: SimtBuilder>(b: &B, init: TypedVal<B>) -> Result<TypedVal<B>, String> {
    match init {
        TypedVal::F32(v) => Ok(TypedVal::F32(b.alloc_f32(v))),
        TypedVal::U32(v) => Ok(TypedVal::U32(b.alloc_u32(v))),
        TypedVal::I32(v) => Ok(TypedVal::I32(b.alloc_u32(v))),
        TypedVal::U64(v) => Ok(TypedVal::U64(b.alloc_u64(v))),
        TypedVal::Pred(p) => Ok(TypedVal::U32(b.alloc_u32(pred_to_u32(b, p)))),
        other => Err(format!("cannot allocate mutable loop/join cell for {other:?}")),
    }
}

pub(super) fn alloc_zero_cell<B: SimtBuilder>(b: &B, dtype: DType) -> Result<TypedVal<B>, String> {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => Ok(TypedVal::F32(b.alloc_f32(b.const_f32(0.0)))),
        DType::U32 | DType::Bool => Ok(TypedVal::U32(b.alloc_u32(b.const_u32(0)))),
        DType::I32 => Ok(TypedVal::I32(b.alloc_u32(b.const_u32(0)))),
        DType::U64 => Ok(TypedVal::U64(b.alloc_u64(b.const_u64(0)))),
    }
}

pub(super) fn assign_mutable_cell<B: SimtBuilder>(
    b: &B,
    cell: TypedVal<B>,
    val: TypedVal<B>,
) -> Result<(), String> {
    match (cell, val) {
        (TypedVal::F32(dst), TypedVal::F32(v)) => {
            b.assign_f32(dst, v);
            Ok(())
        }
        (TypedVal::F32(dst), TypedVal::F16(v)) => {
            b.assign_f32(dst, b.cvt_f16_to_f32(v));
            Ok(())
        }
        (TypedVal::F32(dst), TypedVal::BF16(v)) => {
            b.assign_f32(dst, b.cvt_bf16_to_f32(v));
            Ok(())
        }
        (TypedVal::U32(dst), TypedVal::U32(v))
        | (TypedVal::U32(dst), TypedVal::I32(v))
        | (TypedVal::I32(dst), TypedVal::I32(v))
        | (TypedVal::I32(dst), TypedVal::U32(v)) => {
            b.assign_u32(dst, v);
            Ok(())
        }
        (TypedVal::U32(dst), TypedVal::S32(v)) | (TypedVal::I32(dst), TypedVal::S32(v)) => {
            b.assign_u32(dst, b.bitcast_s32_to_u32(v));
            Ok(())
        }
        (TypedVal::U32(dst), TypedVal::Pred(p)) => {
            b.assign_u32(dst, pred_to_u32(b, p));
            Ok(())
        }
        (TypedVal::U64(dst), TypedVal::U64(v)) => {
            b.assign_u64(dst, v);
            Ok(())
        }
        _ => Err(format!("mismatched cell assignment: {cell:?} <- {val:?}")),
    }
}

pub(super) fn load_global_typed<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    byte_off: B::U32,
    dtype: DType,
    storage_dtype: Option<DType>,
) -> TypedVal<B> {
    match dtype {
        DType::F32 => match storage_dtype {
            Some(DType::F16) => TypedVal::F32(b.cvt_f16_to_f32(b.ld_global_u16(base, byte_off))),
            Some(DType::BF16) => TypedVal::F32(b.cvt_bf16_to_f32(b.ld_global_u16(base, byte_off))),
            Some(DType::F32 | DType::I32 | DType::U32 | DType::Bool | DType::U64) | None => {
                TypedVal::F32(b.ld_global_f32(base, byte_off))
            }
        },
        DType::U32 => TypedVal::U32(b.ld_global_u32(base, byte_off, false)),
        DType::I32 => TypedVal::I32(b.ld_global_u32(base, byte_off, false)),
        DType::F16 => TypedVal::F16(b.ld_global_u16(base, byte_off)),
        DType::BF16 => TypedVal::BF16(b.ld_global_u16(base, byte_off)),
        DType::Bool => {
            let raw = b.ld_global_u8(base, byte_off);
            TypedVal::Pred(b.cmp_u32(SimtCmp::Ne, raw, b.const_u32(0)))
        }
        DType::U64 => {
            let lo = b.ld_global_u32(base, byte_off, false);
            let hi = b.ld_global_u32(base, b.add_u32(byte_off, b.const_u32(4)), false);
            let half = b.mul_wide_u32(hi, b.const_u32(0x8000_0000));
            let hi64 = b.add_base_u64(half, half);
            TypedVal::U64(b.add_base_u64(hi64, b.cvt_u32_to_u64(lo)))
        }
    }
}

pub(super) fn store_global_typed<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    byte_off: B::U32,
    val: TypedVal<B>,
    storage_dtype: Option<DType>,
) -> Result<(), String> {
    match val {
        TypedVal::F32(v) => match storage_dtype {
            Some(DType::F16) => {
                b.st_global_u16(base, byte_off, b.cvt_f32_to_f16(v));
                Ok(())
            }
            Some(DType::BF16) => {
                b.st_global_u16(base, byte_off, b.cvt_f32_to_bf16(v));
                Ok(())
            }
            Some(DType::F32) | None => {
                b.st_global_f32(base, byte_off, v);
                Ok(())
            }
            Some(other @ (DType::I32 | DType::U32 | DType::Bool | DType::U64)) => Err(format!(
                "store_global_typed: refusing cross-class F32 store into {other:?} storage"
            )),
        },
        TypedVal::U32(v) | TypedVal::I32(v) => match storage_dtype {
            Some(DType::Bool) => {
                b.st_global_u8(base, byte_off, v);
                Ok(())
            }
            Some(DType::I32 | DType::U32) | None => {
                b.st_global_u32(base, byte_off, v);
                Ok(())
            }
            Some(other @ (DType::F32 | DType::F16 | DType::BF16 | DType::U64)) => Err(format!(
                "store_global_typed: refusing cross-class integer store into {other:?} storage"
            )),
        },
        TypedVal::F16(v) => match storage_dtype {
            Some(DType::F16) | None => {
                b.st_global_u16(base, byte_off, v);
                Ok(())
            }
            Some(other) => Err(format!(
                "store_global_typed: refusing cross-class F16 store into {other:?} storage"
            )),
        },
        TypedVal::BF16(v) => match storage_dtype {
            Some(DType::BF16) | None => {
                b.st_global_u16(base, byte_off, v);
                Ok(())
            }
            Some(other) => Err(format!(
                "store_global_typed: refusing cross-class BF16 store into {other:?} storage"
            )),
        },
        TypedVal::S32(v) => match storage_dtype {
            Some(DType::I32 | DType::U32) | None => {
                b.st_global_u32(base, byte_off, b.bitcast_s32_to_u32(v));
                Ok(())
            }
            Some(other @ (DType::F32 | DType::F16 | DType::BF16 | DType::Bool | DType::U64)) => {
                Err(format!(
                    "store_global_typed: refusing cross-class S32 store into {other:?} storage"
                ))
            }
        },
        TypedVal::U64(v) => match storage_dtype {
            Some(DType::U64) | None => {
                let lo = b.cvt_u64_to_u32(v);
                b.st_global_u32(base, byte_off, lo);
                let hi = b.cvt_u64_to_u32(b.shr_u64(v, b.const_u32(32)));
                b.st_global_u32(base, b.add_u32(byte_off, b.const_u32(4)), hi);
                Ok(())
            }
            Some(DType::U32 | DType::I32) => {
                let lo = b.cvt_u64_to_u32(v);
                b.st_global_u32(base, byte_off, lo);
                Ok(())
            }
            Some(other @ (DType::F32 | DType::F16 | DType::BF16 | DType::Bool)) => Err(format!(
                "store_global_typed: refusing cross-class U64 store into {other:?} storage"
            )),
        },
        TypedVal::Pred(p) => {
            let bits = pred_to_u32(b, p);
            match storage_dtype {
                Some(DType::Bool) | None => {
                    b.st_global_u8(base, byte_off, bits);
                    Ok(())
                }
                Some(DType::I32 | DType::U32) => {
                    b.st_global_u32(base, byte_off, bits);
                    Ok(())
                }
                Some(other @ (DType::F32 | DType::F16 | DType::BF16 | DType::U64)) => Err(format!(
                    "store_global_typed: refusing cross-class Pred store into {other:?} storage"
                )),
            }
        }
    }
}

pub(super) fn load_shared_typed<B: SimtBuilder>(
    b: &B,
    smem_addr: B::U32,
    dtype: DType,
    storage_dtype: Option<DType>,
) -> Result<TypedVal<B>, String> {
    match dtype {
        DType::F32 => match storage_dtype {
            Some(DType::F16) => Ok(TypedVal::F32(b.cvt_f16_to_f32(b.ld_shared_u16(smem_addr)?))),
            Some(DType::BF16) => Ok(TypedVal::F32(b.cvt_bf16_to_f32(b.ld_shared_u16(smem_addr)?))),
            Some(DType::F32) | None => Ok(TypedVal::F32(b.ld_shared_f32(smem_addr))),
            Some(other @ (DType::I32 | DType::U32 | DType::Bool | DType::U64)) => Err(format!(
                "load_shared_typed: refusing cross-class F32 load from {other:?} storage"
            )),
        },
        DType::U32 => Ok(TypedVal::U32(b.ld_shared_u32(smem_addr))),
        DType::I32 => Ok(TypedVal::I32(b.ld_shared_u32(smem_addr))),
        DType::Bool => {
            let raw = b.ld_shared_u32(smem_addr);
            Ok(TypedVal::Pred(b.cmp_u32(SimtCmp::Ne, raw, b.const_u32(0))))
        }
        DType::U64 => {
            let lo = b.ld_shared_u32(smem_addr);
            let hi = b.ld_shared_u32(b.add_u32(smem_addr, b.const_u32(4)));
            Ok(TypedVal::U64(u64_join(b, hi, lo)))
        }
        DType::F16 => Ok(TypedVal::F16(b.ld_shared_u16(smem_addr)?)),
        DType::BF16 => Ok(TypedVal::BF16(b.ld_shared_u16(smem_addr)?)),
    }
}

pub(super) fn store_shared_typed<B: SimtBuilder>(
    b: &B,
    smem_addr: B::U32,
    val: TypedVal<B>,
    storage_dtype: Option<DType>,
) -> Result<(), String> {
    match val {
        TypedVal::F32(v) => match storage_dtype {
            Some(DType::F16) => b.st_shared_u16(smem_addr, b.cvt_f32_to_f16(v)),
            Some(DType::BF16) => b.st_shared_u16(smem_addr, b.cvt_f32_to_bf16(v)),
            Some(DType::F32) | None => {
                b.st_shared_f32(smem_addr, v);
                Ok(())
            }
            Some(other @ (DType::I32 | DType::U32 | DType::Bool | DType::U64)) => Err(format!(
                "store_shared_typed: refusing cross-class F32 store into {other:?} storage"
            )),
        },
        TypedVal::U32(v) | TypedVal::I32(v) => match storage_dtype {
            Some(DType::I32 | DType::U32 | DType::Bool) | None => {
                b.st_shared_u32(smem_addr, v);
                Ok(())
            }
            Some(other @ (DType::F32 | DType::F16 | DType::BF16 | DType::U64)) => Err(format!(
                "store_shared_typed: refusing cross-class integer store into {other:?} storage"
            )),
        },
        TypedVal::S32(v) => match storage_dtype {
            Some(DType::I32 | DType::U32) | None => {
                b.st_shared_u32(smem_addr, b.bitcast_s32_to_u32(v));
                Ok(())
            }
            Some(other @ (DType::F32 | DType::F16 | DType::BF16 | DType::Bool | DType::U64)) => {
                Err(format!(
                    "store_shared_typed: refusing cross-class S32 store into {other:?} storage"
                ))
            }
        },
        TypedVal::U64(v) => match storage_dtype {
            Some(DType::U64) | None => {
                let (hi, lo) = u64_split(b, v);
                b.st_shared_u32(smem_addr, lo);
                b.st_shared_u32(b.add_u32(smem_addr, b.const_u32(4)), hi);
                Ok(())
            }
            Some(DType::U32 | DType::I32) => {
                let (_, lo) = u64_split(b, v);
                b.st_shared_u32(smem_addr, lo);
                Ok(())
            }
            Some(other @ (DType::F32 | DType::F16 | DType::BF16 | DType::Bool)) => Err(format!(
                "store_shared_typed: refusing cross-class U64 store into {other:?} storage"
            )),
        },
        TypedVal::Pred(p) => match storage_dtype {
            Some(DType::Bool | DType::I32 | DType::U32) | None => {
                b.st_shared_u32(smem_addr, pred_to_u32(b, p));
                Ok(())
            }
            Some(other @ (DType::F32 | DType::F16 | DType::BF16 | DType::U64)) => Err(format!(
                "store_shared_typed: refusing cross-class Pred store into {other:?} storage"
            )),
        },
        TypedVal::F16(v) => match storage_dtype {
            Some(DType::F16) | None => b.st_shared_u16(smem_addr, v),
            Some(other) => Err(format!(
                "store_shared_typed: refusing cross-class F16 store into {other:?} storage"
            )),
        },
        TypedVal::BF16(v) => match storage_dtype {
            Some(DType::BF16) | None => b.st_shared_u16(smem_addr, v),
            Some(other) => Err(format!(
                "store_shared_typed: refusing cross-class BF16 store into {other:?} storage"
            )),
        },
    }
}

fn store_global_scalar_f32_idx64<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    idx: SimtVal64<B>,
    storage_dtype: Option<DType>,
    val: B::F32,
) -> Result<(), String> {
    let elem_bytes = match storage_dtype {
        Some(DType::F16 | DType::BF16) => 2u32,
        Some(DType::F32 | DType::I32 | DType::U32 | DType::Bool | DType::U64) | None => 4u32,
    };
    let (ptr, byte_off_u32) = match idx {
        SimtVal64::U32(idx_u32) => (base, b.mul_u32(idx_u32, b.const_u32(elem_bytes))),
        SimtVal64::Const(c) if c.checked_mul(u64::from(elem_bytes)).is_some_and(|v| v <= u64::from(u32::MAX)) => {
            (base, b.const_u32((c * u64::from(elem_bytes)) as u32))
        }
        other => {
            let byte_off64 = mul_simt64(b, other, SimtVal64::Const(u64::from(elem_bytes)))?;
            let ptr = b.add_base_u64(base, byte_off64.into_u64(b));
            (ptr, b.const_u32(0))
        }
    };
    match storage_dtype {
        Some(DType::F16) => b.st_global_u16(ptr, byte_off_u32, b.cvt_f32_to_f16(val)),
        Some(DType::BF16) => b.st_global_u16(ptr, byte_off_u32, b.cvt_f32_to_bf16(val)),
        Some(DType::F32 | DType::I32 | DType::U32 | DType::Bool | DType::U64) | None => {
            b.st_global_f32(ptr, byte_off_u32, val)
        }
    }
    Ok(())
}

pub(super) fn emit_scalar_outputs<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    val: B::F32,
    idx: SimtVal64<B>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let c4 = b.const_u32(4);
    for edge in &node.outputs {
        let bound_val = if let Some(cell @ TypedVal::F32(_)) = env.cross_stage_cell(edge.val) {
            assign_mutable_cell(b, cell, TypedVal::F32(val))?;
            cell
        } else {
            TypedVal::F32(val)
        };
        if matches!(env.ctx.index.val_dtypes().get(&edge.val), None | Some(DType::F32)) {
            env.insert_val(edge.val, bound_val);
        }
        if let Some(layout) = env.launch_scratch {
            if let Some(alloc) = layout.placement_for_val(edge.val) {
                let mut wrote_any = false;
                let alloc_tensor = layout.tensor_for_alloc(alloc);
                let storage_dtype = alloc_tensor
                    .and_then(|tid| env.ctx.abi.tensor_dtypes.get(&tid).copied())
                    .or_else(|| env.ctx.index.val_dtypes().get(&edge.val).copied());
                // Pure scalar SSA slots (`alloc_tensor.is_none()`) are reloaded at
                // offset 0 by `resolve_val`; only tensor-backed placements use `idx`.
                let alloc_idx = if alloc_tensor.is_some() {
                    idx
                } else {
                    SimtVal64::Const(0)
                };
                let eff_launch = layout.effective_launch_idx();
                if eff_launch == alloc.producer_launch
                    && alloc.local_forwarding == Some(ScratchTier::Registers)
                {
                    if let Some(tid) = alloc_tensor {
                        env.insert_reg_tensor(tid, bound_val);
                    }
                }
                if eff_launch == alloc.producer_launch
                    && alloc.local_forwarding == Some(ScratchTier::Shared)
                {
                    if let Some(slot) = alloc.shared_slot {
                        let elem_stride = match storage_dtype {
                            Some(DType::F16 | DType::BF16) => b.const_u32(2),
                            Some(DType::F32 | DType::I32 | DType::U32 | DType::Bool | DType::U64)
                            | None => c4,
                        };
                        let idx_u32 = match alloc_idx {
                            SimtVal64::Const(c) => b.const_u32(c as u32),
                            SimtVal64::U32(v) => v,
                            SimtVal64::U64(v) => b.cvt_u64_to_u32(v),
                        };
                        let smem_addr = env.dag_shared_slot_addr(
                            b,
                            layout.scratch_smem_bytes(),
                            slot.byte_offset,
                            b.mul_u32(idx_u32, elem_stride),
                        );
                        store_shared_typed(b, smem_addr, TypedVal::F32(val), storage_dtype)?;
                        wrote_any = true;
                    }
                } else if eff_launch == alloc.producer_launch
                    && alloc.local_forwarding == Some(ScratchTier::Registers)
                {
                    // Value is forwarded in registers within this launch; only emit
                    // a global store below if `external_slot_for_alloc(alloc).is_some()`.
                    wrote_any = true;
                }
                if let Some(gslot) = layout.external_slot_for_alloc(alloc) {
                    let base = env.dag_global_slot_base(b, &gslot, alloc.footprint.scope())?;
                    store_global_scalar_f32_idx64(b, base, alloc_idx, storage_dtype, val)?;
                    wrote_any = true;
                }
                // Only suppress `emit_single_output` when `alloc` actually owns the
                // edge's residency destination. When an edge has BOTH a scalar SSA
                // slot (for cross-launch `resolve_val`) AND an external `Global(tid)`
                // buffer, publish to both using each destination's own layout.
                let alloc_covers_residency = match edge.residency {
                    ValueResidency::Register => true,
                    ValueResidency::Global(tid) => alloc_tensor == Some(tid),
                    ValueResidency::Shared { .. } => false,
                };
                if wrote_any && alloc_covers_residency {
                    continue;
                }
                if alloc.local_forwarding.is_none()
                    && matches!(edge.residency, ValueResidency::Register)
                {
                    if let Some(tid) = alloc_tensor {
                        emit_single_output(b, &ValueResidency::Global(tid), val, idx, env)?;
                        continue;
                    }
                }
            }
        }
        emit_single_output(b, &edge.residency, val, idx, env)?;
    }
    Ok(())
}

pub(super) fn emit_single_output<B: SimtBuilder>(
    b: &B,
    residency: &ValueResidency,
    val: B::F32,
    idx: SimtVal64<B>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let c4 = b.const_u32(4);
    match residency {
        ValueResidency::Register => Ok(()),
        ValueResidency::Shared { smem_offset, .. } => {
            let base = env.resolve_planned_shared_slot(b, *smem_offset)?;
            let idx_u32 = match idx {
                SimtVal64::Const(c) => b.const_u32(c as u32),
                SimtVal64::U32(v) => v,
                SimtVal64::U64(v) => b.cvt_u64_to_u32(v),
            };
            let addr = b.add_u32(base, b.mul_u32(idx_u32, c4));
            b.st_shared_f32(addr, val);
            Ok(())
        }
        ValueResidency::Global(out_tensor) => {
            if let Some(layout) = env.launch_scratch.filter(|_| !env.is_external_tensor(*out_tensor)) {
                if let Some(shared) = layout.intra_stage_shared_slot_for_tensor(*out_tensor) {
                    if shared.cta_direct_prefix_dims == 0 {
                        let storage_dtype = env.ctx.abi.tensor_dtypes.get(out_tensor).copied();
                        let elem_stride = match storage_dtype {
                            Some(DType::F16 | DType::BF16) => b.const_u32(2),
                            Some(DType::F32 | DType::I32 | DType::U32 | DType::Bool | DType::U64)
                            | None => c4,
                        };
                        let idx_u32 = match idx {
                            SimtVal64::Const(c) => b.const_u32(c as u32),
                            SimtVal64::U32(v) => v,
                            SimtVal64::U64(v) => b.cvt_u64_to_u32(v),
                        };
                        let smem_addr = env.dag_shared_slot_addr(
                            b,
                            layout.scratch_smem_bytes(),
                            shared.shared_slot.byte_offset,
                            b.mul_u32(idx_u32, elem_stride),
                        );
                        store_shared_typed(b, smem_addr, TypedVal::F32(val), storage_dtype)?;
                        if !shared.write_through_global {
                            return Ok(());
                        }
                    }
                }
                if let Some(alloc) = layout.placement_for_tensor(*out_tensor) {
                    if layout.effective_launch_idx() == alloc.producer_launch
                        && alloc.local_forwarding == Some(ScratchTier::Registers)
                        && layout.external_slot_for_alloc(alloc).is_none()
                    {
                        return Ok(());
                    }
                }
            }
            let base = env.buf_base(b, *out_tensor)?;
            let storage_dtype = env.ctx.abi.tensor_dtypes.get(out_tensor).copied();
            store_global_scalar_f32_idx64(b, base, idx, storage_dtype, val)
        }
    }
}

/// Exact typed integer comparison between two constant-folded `ReferenceScalar`s
/// produced by [`fold_const_int`].
fn cmp_const_int(l: ReferenceScalar, r: ReferenceScalar) -> Option<std::cmp::Ordering> {
    match (l, r) {
        (ReferenceScalar::I32(a), ReferenceScalar::I32(b)) => Some(a.cmp(&b)),
        (ReferenceScalar::U32(a), ReferenceScalar::U32(b)) => Some(a.cmp(&b)),
        (ReferenceScalar::U64(a), ReferenceScalar::U64(b)) => Some(a.cmp(&b)),
        (ReferenceScalar::I32(a), ReferenceScalar::U32(b)) => {
            Some(i64::from(a).cmp(&i64::from(b)))
        }
        (ReferenceScalar::U32(a), ReferenceScalar::I32(b)) => {
            Some(i64::from(a).cmp(&i64::from(b)))
        }
        (ReferenceScalar::U64(a), ReferenceScalar::U32(b)) => Some(a.cmp(&u64::from(b))),
        (ReferenceScalar::U32(a), ReferenceScalar::U64(b)) => Some(u64::from(a).cmp(&b)),
        (ReferenceScalar::I32(a), ReferenceScalar::U64(b)) => {
            if a < 0 {
                Some(std::cmp::Ordering::Less)
            } else {
                Some((a as u64).cmp(&b))
            }
        }
        (ReferenceScalar::U64(a), ReferenceScalar::I32(b)) => {
            if b < 0 {
                Some(std::cmp::Ordering::Greater)
            } else {
                Some(a.cmp(&(b as u64)))
            }
        }
        _ => None,
    }
}

/// Pure, SSA-only compile-time boolean constant evaluator for `Stmt::If`
/// constant folding. Delegates integer evaluation to [`fold_const_int`] so
/// Euclidean remainder (`rem_euclid`), narrowing casts (`u32(1u64 << 32) == 0`),
/// and dynamic extent parameters match runtime semantics exactly.
pub(super) fn try_eval_const_bool<B: SimtBuilder>(
    expr: &PureExpr,
    env: &LowerEnv<'_, B>,
    depth: u8,
) -> Option<bool> {
    if depth == 0 {
        return None;
    }
    match expr {
        PureExpr::Const(ReferenceScalar::Bool(b)) => Some(*b),
        PureExpr::Val(vid) => match env.ctx.index.val_defs().get(vid)? {
            Stmt::Let { expr, .. } => try_eval_const_bool(expr, env, depth - 1),
            Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::If { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => None,
        },
        PureExpr::Unary {
            op: UnaryOp::Not,
            arg,
            ..
        } => Some(!try_eval_const_bool(arg, env, depth - 1)?),
        PureExpr::Binary { op, lhs, rhs, .. } => match op {
            PureBinaryOp::LogicalAnd => {
                let l = try_eval_const_bool(lhs, env, depth - 1);
                let r = try_eval_const_bool(rhs, env, depth - 1);
                match (l, r) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                }
            }
            PureBinaryOp::LogicalOr => {
                let l = try_eval_const_bool(lhs, env, depth - 1);
                let r = try_eval_const_bool(rhs, env, depth - 1);
                match (l, r) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                }
            }
            PureBinaryOp::Eq => {
                if let (Some(l), Some(r)) = (
                    fold_const_int(lhs, env.ctx, depth - 1),
                    fold_const_int(rhs, env.ctx, depth - 1),
                ) {
                    Some(cmp_const_int(l, r)? == std::cmp::Ordering::Equal)
                } else if let (Some(l), Some(r)) = (
                    try_eval_const_bool(lhs, env, depth - 1),
                    try_eval_const_bool(rhs, env, depth - 1),
                ) {
                    Some(l == r)
                } else {
                    None
                }
            }
            PureBinaryOp::Ne => {
                if let (Some(l), Some(r)) = (
                    fold_const_int(lhs, env.ctx, depth - 1),
                    fold_const_int(rhs, env.ctx, depth - 1),
                ) {
                    Some(cmp_const_int(l, r)? != std::cmp::Ordering::Equal)
                } else if let (Some(l), Some(r)) = (
                    try_eval_const_bool(lhs, env, depth - 1),
                    try_eval_const_bool(rhs, env, depth - 1),
                ) {
                    Some(l != r)
                } else {
                    None
                }
            }
            PureBinaryOp::Lt => Some(
                cmp_const_int(
                    fold_const_int(lhs, env.ctx, depth - 1)?,
                    fold_const_int(rhs, env.ctx, depth - 1)?,
                )? == std::cmp::Ordering::Less,
            ),
            PureBinaryOp::Le => Some(
                cmp_const_int(
                    fold_const_int(lhs, env.ctx, depth - 1)?,
                    fold_const_int(rhs, env.ctx, depth - 1)?,
                )? != std::cmp::Ordering::Greater,
            ),
            PureBinaryOp::Gt => Some(
                cmp_const_int(
                    fold_const_int(lhs, env.ctx, depth - 1)?,
                    fold_const_int(rhs, env.ctx, depth - 1)?,
                )? == std::cmp::Ordering::Greater,
            ),
            PureBinaryOp::Ge => Some(
                cmp_const_int(
                    fold_const_int(lhs, env.ctx, depth - 1)?,
                    fold_const_int(rhs, env.ctx, depth - 1)?,
                )? != std::cmp::Ordering::Less,
            ),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod mwwpbu2_tests {
    use super::*;

    #[test]
    fn index_range_rejects_narrowing_float_casts_and_wrapping_arithmetic() {
        let val_defs = HashMap::new();
        let mut axis_bounds = HashMap::new();
        let ax = AxisId(0);
        axis_bounds.insert(ax, (SymExpr::Const(0), SymExpr::Const(16)));

        // Narrowing integer casts (U64 -> U32, U64 -> I32, U32 -> I32) MUST fail closed.
        for (from, to) in [
            (DType::U64, DType::U32),
            (DType::U64, DType::I32),
            (DType::U32, DType::I32),
        ] {
            let narrowing = PureExpr::Cast {
                arg: Box::new(PureExpr::Axis(ax)),
                from,
                to,
            };
            assert_eq!(
                try_i64_index_range_in_maps(&narrowing, &val_defs, &axis_bounds, 0),
                None,
                "narrowing cast {from:?} -> {to:?} must fail closed"
            );
        }

        // Float casts MUST fail closed.
        let float_cast = PureExpr::Cast {
            arg: Box::new(PureExpr::Axis(ax)),
            from: DType::F32,
            to: DType::I32,
        };
        assert_eq!(
            try_i64_index_range_in_maps(&float_cast, &val_defs, &axis_bounds, 0),
            None
        );

        // Wrapping I32 addition (2_000_000_000 + axis in [0, 15] is ok; + 2_000_000_000 wraps i32!).
        let wrapping_i32_add = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::I32(2_000_000_000))),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Axis(ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(200_000_000))),
                dtype: DType::I32,
            }),
            dtype: DType::I32,
        };
        assert_eq!(
            try_i64_index_range_in_maps(&wrapping_i32_add, &val_defs, &axis_bounds, 0),
            None,
            "wrapping i32 addition must fail closed"
        );

        // Wrapping U32 subtraction (0u32 - axis in [0, 15]) MUST fail closed.
        let wrapping_u32_sub = PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0))),
            rhs: Box::new(PureExpr::Axis(ax)),
            dtype: DType::U32,
        };
        assert_eq!(
            try_i64_index_range_in_maps(&wrapping_u32_sub, &val_defs, &axis_bounds, 0),
            None,
            "underflowing u32 subtraction must fail closed"
        );

        // Exact widening integer cast (I32 -> U64 on [0, 15]) and non-wrapping I32 add succeed.
        let exact_widening = PureExpr::Cast {
            arg: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Axis(ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(4))),
                dtype: DType::I32,
            }),
            from: DType::I32,
            to: DType::U64,
        };
        assert_eq!(
            try_i64_index_range_in_maps(&exact_widening, &val_defs, &axis_bounds, 0),
            Some((4, 19))
        );
    }

    #[test]
    fn cta_coop_write_only_global_store_elides_device_barrier_while_raw_preserves_it() {
        use crate::msl::{MslEmitter, MslVersion};
        use crate::ptx::{PtxArch, PtxEmitter};
        use seismic_loop_ir::{ControlScopeId, StmtId, StorageId, WorkDomainId};

        let build_ptx_and_msl = |block: &Block, alias_read_to_out: bool| -> (String, String) {
            let mut ctx = LoweringContext::default();
            ctx.abi.block_dim_x = Some(256);
            for (ord, tid) in [TensorId(0), TensorId(1), TensorId(2)].into_iter().enumerate() {
                ctx.abi.tensor_ordinals.insert(tid, ord);
                ctx.abi.tensor_dtypes.insert(tid, DType::F32);
                ctx.abi.tensor_extents.insert(tid, vec![SymExpr::Const(64)]);
                ctx.abi.tensor_strides.insert(tid, vec![SymExpr::Const(1)]);
            }
            ctx.index = ProgramIndex::builder()
                .tensor_storage(TensorId(0), StorageId(0))
                .tensor_storage(TensorId(1), StorageId(1))
                .tensor_storage(
                    TensorId(2),
                    if alias_read_to_out {
                        StorageId(1)
                    } else {
                        StorageId(2)
                    },
                )
                .build();

            let ptx = PtxEmitter::new(
                PtxArch::Sm120,
                "cta_coop_write_only_test",
                ctx.direct_launch_abi(),
            );
            let env_ptx = LowerEnv::new(&ctx);
            env_ptx.set_cta_coop_mode(true);
            env_ptx.set_last_stmt_was_barrier(true);
            lower_block(&ptx, block, &env_ptx).expect("lower cta_coop block to PTX");

            let msl = MslEmitter::new(
                MslVersion::Metal3_2,
                "cta_coop_write_only_test",
                ctx.direct_launch_abi(),
            );
            let env_msl = LowerEnv::new(&ctx);
            env_msl.set_cta_coop_mode(true);
            env_msl.set_last_stmt_was_barrier(true);
            lower_block(&msl, block, &env_msl).expect("lower cta_coop block to MSL");

            (ptx.finish(), msl.finish())
        };

        let make_block = |stmts: Vec<(StmtId, Stmt)>| Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts,
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };

        let ax_i = AxisId(0);
        let par_write_out = Stmt::For {
            domain: WorkDomainId(0),
            axis: ax_i,
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: Vec::new(),
            body: make_block(vec![
                (
                    StmtId(1),
                    Stmt::Load {
                        scope: ControlScopeId(0),
                        dst: ValId(0),
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Axis(ax_i)],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(1),
                        indices: vec![PureExpr::Axis(ax_i)],
                        value: PureExpr::Val(ValId(0)),
                    },
                ),
            ]),
        };

        let leader_write_out = Stmt::Store {
            scope: ControlScopeId(0),
            tensor: TensorId(1),
            indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
            value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
        };

        // Case 1a: Write-only leader Stmt::Store emits ZERO barriers on PTX and ZERO `mem_device` on MSL.
        let write_only_store_block = make_block(vec![(StmtId(9), leader_write_out.clone())]);
        let (wo_store_ptx, wo_store_msl) = build_ptx_and_msl(&write_only_store_block, false);
        assert_eq!(
            wo_store_ptx.matches("membar.gl").count(),
            0,
            "write-only global store in cta_coop must emit ZERO membar.gl:\n{wo_store_ptx}"
        );
        assert_eq!(
            wo_store_ptx.matches("bar.sync").count(),
            0,
            "write-only global leader store in cta_coop must emit ZERO bar.sync:\n{wo_store_ptx}"
        );
        assert_eq!(
            wo_store_msl.matches("mem_device").count(),
            0,
            "write-only global store in cta_coop must emit ZERO mem_device:\n{wo_store_msl}"
        );

        // Case 1b: Write-only CTA-coop parallel For + leader store emits ZERO `membar.gl` on PTX
        // and ZERO `mem_device` on MSL.
        let write_only_block = make_block(vec![
            (StmtId(10), par_write_out.clone()),
            (StmtId(11), leader_write_out.clone()),
        ]);
        let (write_only_ptx, write_only_msl) = build_ptx_and_msl(&write_only_block, false);
        assert_eq!(
            write_only_ptx.matches("membar.gl").count(),
            0,
            "write-only global stores in cta_coop must emit ZERO membar.gl:\n{write_only_ptx}"
        );
        assert_eq!(
            write_only_msl.matches("mem_device").count(),
            0,
            "write-only global stores in cta_coop must emit ZERO mem_device:\n{write_only_msl}"
        );

        // Case 2: Read-after-write global scratch in the SAME launch (direct Stmt::Store -> Load)
        // MUST emit a cooperative barrier (`bar.sync` on PTX, `mem_device` on MSL).
        let raw_store_block = make_block(vec![
            (StmtId(20), leader_write_out.clone()),
            (
                StmtId(21),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(1),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(22),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(ValId(1)),
                },
            ),
        ]);
        let (raw_store_ptx, raw_store_msl) = build_ptx_and_msl(&raw_store_block, false);
        assert!(
            raw_store_ptx.contains("bar.sync"),
            "RAW global scratch store in same cta_coop launch MUST emit bar.sync:\n{raw_store_ptx}"
        );
        assert!(
            raw_store_msl.contains("mem_device"),
            "RAW global scratch store in same cta_coop launch MUST emit mem_device:\n{raw_store_msl}"
        );

        // Case 3: Read-after-write via CTA-coop parallel For -> Load in the SAME launch
        // MUST emit a device-domain cooperative barrier (`bar.sync` on PTX, `mem_device` on MSL).
        let raw_par_block = make_block(vec![
            (StmtId(30), par_write_out.clone()),
            (
                StmtId(31),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(2),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    dtype: DType::F32,
                    component: None,
                },
            ),
            (
                StmtId(32),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Val(ValId(2)),
                },
            ),
        ]);
        let (raw_par_ptx, raw_par_msl) = build_ptx_and_msl(&raw_par_block, false);
        assert!(
            raw_par_ptx.contains("bar.sync"),
            "RAW global scratch parallel For in same cta_coop launch MUST emit bar.sync:\n{raw_par_ptx}"
        );
        assert!(
            raw_par_msl.contains("mem_device"),
            "RAW global scratch parallel For in same cta_coop launch MUST emit mem_device:\n{raw_par_msl}"
        );

        // Case 4: Aliased StorageId (writes TensorId(1), reads TensorId(2) sharing StorageId(1))
        // MUST emit a device-domain cooperative barrier (`bar.sync` on PTX, `mem_device` on MSL).
        let aliased_block = make_block(vec![
            (StmtId(40), leader_write_out),
            (
                StmtId(41),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(3),
                    tensor: TensorId(2),
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    dtype: DType::F32,
                    component: None,
                },
            ),
        ]);
        let (aliased_ptx, aliased_msl) = build_ptx_and_msl(&aliased_block, true);
        assert!(
            aliased_ptx.contains("bar.sync"),
            "Aliased StorageId read in same cta_coop launch MUST emit bar.sync:\n{aliased_ptx}"
        );
        assert!(
            aliased_msl.contains("mem_device"),
            "Aliased StorageId read in same cta_coop launch MUST emit mem_device:\n{aliased_msl}"
        );
    }
}


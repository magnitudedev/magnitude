//! Workspace packing and allocation for launches selected by the partitioner.

mod register_split;
pub use register_split::{RegisterSplitFence, RegisterSplitScratch};

use std::collections::{HashMap, HashSet};
use std::fmt;

use seismic_lang::reference_math::ReferenceScalar;
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, LoopProgram, PureBinaryOp, PureExpr, RegionParam, ScopeTree,
    Stmt, StmtId, SymExpr, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
};

use seismic_operand::DeviceSpec;

use crate::{AxisBinding, DispatchGrid, ScheduledKernel, StepNodeId};

/// Distinct identity for an intermediate value tracked across the launch DAG,
/// [`GroupLiveBoundary`], and [`DagScratchPlan`].
///
/// Strictly separates SSA values (`ValId`) from tensor-backed dependencies
/// (`TensorId`), eliminating sentinel `ValId(0)` invention and `ValId`-keyed
/// footprint overwrites by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ScratchValueKey {
    Ssa(ValId),
    Tensor(TensorId),
}

impl ScratchValueKey {
    pub const fn ssa(self) -> Option<ValId> {
        match self {
            Self::Ssa(v) => Some(v),
            Self::Tensor(_) => None,
        }
    }

    pub const fn tensor(self) -> Option<TensorId> {
        match self {
            Self::Ssa(_) => None,
            Self::Tensor(t) => Some(t),
        }
    }

    const fn sort_key(self) -> (u8, u32) {
        match self {
            Self::Ssa(v) => (0, v.0),
            Self::Tensor(t) => (1, t.0),
        }
    }
}

impl Ord for ScratchValueKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for ScratchValueKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl From<ValId> for ScratchValueKey {
    fn from(v: ValId) -> Self {
        Self::Ssa(v)
    }
}

impl From<TensorId> for ScratchValueKey {
    fn from(t: TensorId) -> Self {
        Self::Tensor(t)
    }
}

/// Exact, sorted, deduplicated value-liveness boundary of one fused launch
/// group, derived structurally from the launch DAG def-use sets and RAW edges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupLiveBoundary {
    /// Index of the launch in the partition.
    pub launch_idx: usize,
    /// Stage indices belonging to this fused group (in topological order).
    pub stage_indices: Vec<usize>,
    /// Values read by stages in this group that are NOT produced by an earlier
    /// stage in the same group (sorted, deduplicated).
    pub live_ins: Vec<ScratchValueKey>,
    /// Values produced by stages in this group that escape to another group or
    /// are graph-external outputs (sorted, deduplicated). Internal-only values
    /// whose producer and all consumers reside in this group are excluded.
    pub live_outs: Vec<ScratchValueKey>,
    /// Values produced and consumed strictly inside this group (zero external
    /// consumers), eligible for on-chip (`Registers` / `Shared`) promotion
    /// (sorted, deduplicated).
    pub internal_vals: Vec<ScratchValueKey>,
}

/// 16-byte alignment for CTA shared memory allocations (vector/bank friendly).
pub const SHARED_SCRATCH_ALIGN: u32 = 16;

/// Physical element stride (in bytes) for values stored in CTA shared memory.
///
/// `DType::Bool` uses a 4-byte `u32` slot in shared memory (matching
/// `ld_shared_u32` / `st_shared_u32` across PTX, MSL, and SPIR-V); all other
/// dtypes use their natural byte width.
pub fn shared_scratch_elem_bytes(dtype: seismic_lang::types::DType) -> u32 {
    match dtype {
        seismic_lang::types::DType::Bool => 4,
        other => other.bytes() as u32,
    }
}

/// Single-owner compact row-major element strides and total element count for a
/// CTA shared-memory slice with logical extents `slice_extents`.
///
/// Shared-memory promoted scratch buffers are newly allocated CTA-private
/// buffers, so their physical shared layout is always compact row-major of the
/// logical slice extents — never inheriting sparse or padded global strides.
///
/// Returns `Some((strides, elem_count))` iff every extent in `slice_extents`
/// simplifies to a positive constant without `u64` overflow.
pub fn compact_shared_slice_layout(slice_extents: &[SymExpr]) -> Option<(Vec<u64>, u64)> {
    let mut strides = vec![1u64; slice_extents.len()];
    let mut running = 1u64;
    for (i, ext) in slice_extents.iter().enumerate().rev() {
        let c = match ext.simplify() {
            SymExpr::Const(c) if c > 0 => c as u64,
            _ => return None,
        };
        strides[i] = running;
        running = running.checked_mul(c)?;
    }
    Some((strides, running))
}

/// 256-byte alignment for global workspace arena slices (cacheline / TMA friendly).
pub const GLOBAL_WORKSPACE_ALIGN: u64 = seismic_memory::BUFFER_ALIGNMENT;

/// Hardware residency tier for an intermediate scratch value or tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ScratchTier {
    /// Lane-local register-resident (0 SMEM, 0 DRAM, 0 CTA barriers).
    Registers,
    /// CTA-local shared memory (0 DRAM, CTA-scoped).
    Shared,
    /// Global workspace arena (cross-launch or SMEM-overflow spill, with
    /// happens-before slot reuse).
    Global,
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        val
    } else {
        val.div_ceil(align).saturating_mul(align)
    }
}

/// Execution scope at which a value's storage is replicated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ValueReplicationScope {
    /// One private instance per thread/lane (e.g., scalar SSA value inside a
    /// thread-private parallel loop body).
    Lane,
    /// One shared instance per CTA / workgroup (e.g., CTA-privatized loop-local
    /// scratch tile or CTA-uniform scalar).
    Cta,
    /// One global instance for the entire kernel invocation (e.g., tensor live
    /// across CTAs or launches).
    Invocation,
}

fn sym_add(lhs: SymExpr, rhs: SymExpr) -> SymExpr {
    match (lhs, rhs) {
        (SymExpr::Const(0), r) => r,
        (l, SymExpr::Const(0)) => l,
        (SymExpr::Const(a), SymExpr::Const(b)) => SymExpr::Const(a.saturating_add(b)),
        (l, r) => SymExpr::Add(Box::new(l), Box::new(r)),
    }
}

fn sym_mul(lhs: SymExpr, rhs: SymExpr) -> SymExpr {
    match (lhs, rhs) {
        (SymExpr::Const(0), _) | (_, SymExpr::Const(0)) => SymExpr::Const(0),
        (SymExpr::Const(1), r) => r,
        (l, SymExpr::Const(1)) => l,
        (SymExpr::Const(a), SymExpr::Const(b)) => SymExpr::Const(a.saturating_mul(b)),
        (l, r) => SymExpr::Mul(Box::new(l), Box::new(r)),
    }
}

fn sym_max(lhs: SymExpr, rhs: SymExpr) -> SymExpr {
    match (lhs, rhs) {
        (SymExpr::Const(a), SymExpr::Const(b)) => SymExpr::Const(a.max(b)),
        (l, r) if l == r => l,
        (l, r) => SymExpr::Max(Box::new(l), Box::new(r)),
    }
}

fn sym_is_aligned(expr: &SymExpr, align: u64) -> bool {
    if align <= 1 {
        return true;
    }
    let a = align as i64;
    match expr {
        SymExpr::Const(c) => *c >= 0 && (*c % a == 0),
        SymExpr::Add(l, r) | SymExpr::Sub(l, r) | SymExpr::Max(l, r) | SymExpr::Min(l, r) => {
            sym_is_aligned(l, align) && sym_is_aligned(r, align)
        }
        SymExpr::Mul(l, r) => sym_is_aligned(l, align) || sym_is_aligned(r, align),
        SymExpr::Param(_)
        | SymExpr::Axis(_)
        | SymExpr::Extent { .. }
        | SymExpr::FloorDiv(_, _)
        | SymExpr::CeilDiv(_, _) => false,
    }
}

fn sym_align_up(expr: SymExpr, align: u64) -> SymExpr {
    if align <= 1 || sym_is_aligned(&expr, align) {
        return expr;
    }
    match expr {
        SymExpr::Const(c) if c >= 0 => SymExpr::Const(align_up_u64(c as u64, align) as i64),
        other => sym_mul(
            SymExpr::CeilDiv(Box::new(other), Box::new(SymExpr::Const(align as i64))),
            SymExpr::Const(align as i64),
        ),
    }
}

fn sym_grid_cta_count(grid: &[SymExpr; 3]) -> SymExpr {
    sym_mul(sym_mul(grid[0].clone(), grid[1].clone()), grid[2].clone())
}

/// True iff every axis of `grid` is either a positive constant or a symbolic
/// expression (rejecting `[0, ...]` or negative constant sentinel bounds).
pub fn sym_grid_has_positive_envelope(grid: &[SymExpr; 3]) -> bool {
    grid.iter().all(|axis| !matches!(axis, SymExpr::Const(c) if *c <= 0))
}

fn pure_expr_mentions_axis(expr: &PureExpr, target: AxisId) -> bool {
    match expr {
        PureExpr::Axis(a) => *a == target,
        PureExpr::Unary { arg, .. } | PureExpr::Cast { arg, .. } => {
            pure_expr_mentions_axis(arg, target)
        }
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
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_expr_mentions_axis(a, target)),
        _ => false,
    }
}

fn stmt_accesses_tensor(stmt: &Stmt, target: TensorId) -> bool {
    match stmt {
        Stmt::Load { tensor, .. }
        | Stmt::Store { tensor, .. }
        | Stmt::Atomic { tensor, .. } => *tensor == target,
        Stmt::Repack { src, dst, .. } => *src == target || *dst == target,
        Stmt::For { body, .. } => block_accesses_tensor(body, target),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_accesses_tensor(then_block, target) || block_accesses_tensor(else_block, target),
        Stmt::While {
            cond_block, body, ..
        } => block_accesses_tensor(cond_block, target) || block_accesses_tensor(body, target),
        _ => false,
    }
}

fn block_accesses_tensor(block: &Block, target: TensorId) -> bool {
    block
        .stmts
        .iter()
        .any(|(_, stmt)| stmt_accesses_tensor(stmt, target))
}

/// True iff `sym` can be evaluated at host dispatch time from entry scalar
/// parameters, constants, and non-scratch tensor extents.
pub fn sym_is_dispatch_resolvable(
    sym: &SymExpr,
    entry_params: &HashSet<ValId>,
    tensors: &[TensorDecl],
) -> bool {
    match sym {
        SymExpr::Const(_) => true,
        SymExpr::Param(vid) => entry_params.contains(vid),
        SymExpr::Axis(_) => false,
        SymExpr::Extent { tensor, axis } => match tensors.iter().find(|d| d.id == *tensor) {
            Some(d) if d.role != TensorRole::Scratch => true,
            Some(d) => d
                .view
                .extents
                .get(*axis)
                .is_some_and(|e| sym_is_dispatch_resolvable(e, entry_params, tensors)),
            None => true,
        },
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            sym_is_dispatch_resolvable(a, entry_params, tensors)
                && sym_is_dispatch_resolvable(b, entry_params, tensors)
        }
    }
}

/// True iff `expr` is a direct unit-stride linear index in `target` (`Axis(target)`
/// or `offset + Axis(target)` with a non-negative `target`-free offset), so
/// `0 <= expr < extent` strictly bounds the loop extent `<= extent`.
///
/// Rejects contracting or non-injective expressions such as `i / 4`, `i % 8`,
/// `i >> 2`, `i & 7`, `i - k`, or `Select(...)`.
fn is_direct_linear_axis_index(expr: &PureExpr, target: AxisId) -> bool {
    fn is_non_negative_offset(e: &PureExpr, target: AxisId) -> bool {
        if pure_expr_mentions_axis(e, target) {
            return false;
        }
        match e {
            PureExpr::Const(ReferenceScalar::I32(v)) => *v >= 0,
            PureExpr::Const(ReferenceScalar::U32(_) | ReferenceScalar::U64(_)) => true,
            PureExpr::Const(_) => false,
            _ => true,
        }
    }
    match expr {
        PureExpr::Axis(a) => *a == target,
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            (is_direct_linear_axis_index(lhs, target) && is_non_negative_offset(rhs, target))
                || (is_non_negative_offset(lhs, target) && is_direct_linear_axis_index(rhs, target))
        }
        _ => false,
    }
}

fn eval_static_sym_const(expr: &SymExpr, tensors: &[TensorDecl], depth: u8) -> Option<i64> {
    if depth == 0 {
        return None;
    }
    match expr {
        SymExpr::Const(c) => Some(*c),
        SymExpr::Param(_) | SymExpr::Axis(_) => None,
        SymExpr::Extent { tensor, axis } => {
            let decl = tensors.iter().find(|d| d.id == *tensor)?;
            let ext = decl.view.extents.get(*axis)?;
            if ext == expr {
                return None;
            }
            eval_static_sym_const(ext, tensors, depth - 1)
        }
        SymExpr::Add(a, b) => eval_static_sym_const(a, tensors, depth - 1)?
            .checked_add(eval_static_sym_const(b, tensors, depth - 1)?),
        SymExpr::Sub(a, b) => eval_static_sym_const(a, tensors, depth - 1)?
            .checked_sub(eval_static_sym_const(b, tensors, depth - 1)?),
        SymExpr::Mul(a, b) => eval_static_sym_const(a, tensors, depth - 1)?
            .checked_mul(eval_static_sym_const(b, tensors, depth - 1)?),
        SymExpr::FloorDiv(a, b) => {
            let lhs = eval_static_sym_const(a, tensors, depth - 1)?;
            let rhs = eval_static_sym_const(b, tensors, depth - 1)?;
            (rhs > 0).then(|| lhs.div_euclid(rhs))
        }
        SymExpr::CeilDiv(a, b) => {
            let lhs = eval_static_sym_const(a, tensors, depth - 1)?;
            let rhs = eval_static_sym_const(b, tensors, depth - 1)?;
            if rhs <= 0 {
                return None;
            }
            let q = if lhs >= 0 {
                (i128::from(lhs) + i128::from(rhs) - 1) / i128::from(rhs)
            } else {
                i128::from(lhs) / i128::from(rhs)
            };
            i64::try_from(q).ok()
        }
        SymExpr::Max(a, b) => Some(
            eval_static_sym_const(a, tensors, depth - 1)?
                .max(eval_static_sym_const(b, tensors, depth - 1)?),
        ),
        SymExpr::Min(a, b) => Some(
            eval_static_sym_const(a, tensors, depth - 1)?
                .min(eval_static_sym_const(b, tensors, depth - 1)?),
        ),
    }
}

/// True iff a nested `Stmt::For` loop is statically guaranteed to execute at
/// least one iteration (`start < end` with `step > 0`, resolving constant
/// `SymExpr::Extent` bounds through `tensors`).
///
/// Syntactic `end != start` is NOT sufficient when `end` is a runtime scalar
/// (e.g. `for j in 0..J` where `J` can be `0` at runtime).
fn sym_loop_statically_non_empty(
    start: &SymExpr,
    end: &SymExpr,
    step: &SymExpr,
    tensors: &[TensorDecl],
) -> bool {
    match (
        eval_static_sym_const(start, tensors, 8),
        eval_static_sym_const(end, tensors, 8),
        eval_static_sym_const(step, tensors, 8),
    ) {
        (Some(s), Some(e), Some(st)) => st > 0 && s < e,
        _ => false,
    }
}

/// Find a dispatch-resolvable upper bound for a loop-local dynamic extent `ext`
/// (e.g. `hi - lo` from `history_key[lo : hi]`) by locating a unit-step `For`
/// loop bounded by `ext` and inspecting an **unconditional** `Stmt::Load`
/// directly linearly indexed by that loop's axis.
///
/// Soundness invariants:
/// - Requires `step == SymExpr::Const(1)` on the `0..ext` loop (a non-unit step
///   like `step = 2` only constrains touched indices, not `ext`).
/// - Only descends into a nested `Stmt::For` when statically proven non-empty
///   (`Const(start) < Const(end)` with positive constant step).
/// - Never descends into conditional `Stmt::If` or `Stmt::While` branches
///   inside the `For` loop body, so a guarded access like
///   `if i < 4 { load(input4[i]) }` inside a `0..E` loop can never falsely
///   bound `E` to `4`.
pub fn find_dynamic_extent_upper_bound(
    block: &Block,
    scratch_tid: TensorId,
    ext: &SymExpr,
    entry_params: &HashSet<ValId>,
    tensors: &[TensorDecl],
) -> Option<SymExpr> {
    fn find_load_bound(
        b: &Block,
        loop_axis: AxisId,
        scratch_tid: TensorId,
        entry_params: &HashSet<ValId>,
        tensors: &[TensorDecl],
    ) -> Option<SymExpr> {
        for (_, stmt) in &b.stmts {
            match stmt {
                Stmt::Load {
                    tensor, indices, ..
                } if *tensor != scratch_tid => {
                    for (ax_idx, idx_expr) in indices.iter().enumerate() {
                        if is_direct_linear_axis_index(idx_expr, loop_axis) {
                            if let Some(decl) = tensors.iter().find(|d| d.id == *tensor) {
                                if decl.role != TensorRole::Scratch {
                                    return Some(SymExpr::Extent {
                                        tensor: *tensor,
                                        axis: ax_idx,
                                    });
                                } else if let Some(src_ext) = decl.view.extents.get(ax_idx) {
                                    if sym_is_dispatch_resolvable(src_ext, entry_params, tensors) {
                                        return Some(src_ext.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                Stmt::For {
                    start,
                    end,
                    step,
                    body,
                    ..
                } if sym_loop_statically_non_empty(start, end, step, tensors) => {
                    if let Some(found) =
                        find_load_bound(body, loop_axis, scratch_tid, entry_params, tensors)
                    {
                        return Some(found);
                    }
                }
                // Never descend into conditional `Stmt::If`, `Stmt::While`, or
                // potentially empty nested `Stmt::For` inside the `0..ext` loop.
                _ => {}
            }
        }
        None
    }

    fn search(
        block: &Block,
        scratch_tid: TensorId,
        ext: &SymExpr,
        entry_params: &HashSet<ValId>,
        tensors: &[TensorDecl],
        all_accesses_inside_block: bool,
    ) -> Option<SymExpr> {
        for (idx, (_, stmt)) in block.stmts.iter().enumerate() {
            let other_stmts_access = || {
                block
                    .stmts
                    .iter()
                    .enumerate()
                    .any(|(j, (_, s))| j != idx && stmt_accesses_tensor(s, scratch_tid))
            };
            match stmt {
                Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    let loop_ext = if *start == SymExpr::Const(0) {
                        end.clone()
                    } else {
                        SymExpr::Sub(Box::new(end.clone()), Box::new(start.clone()))
                    };
                    if *step == SymExpr::Const(1) && loop_ext == *ext {
                        if let Some(found) =
                            find_load_bound(body, *axis, scratch_tid, entry_params, tensors)
                        {
                            return Some(found);
                        }
                    }
                    let child_exclusive = all_accesses_inside_block && !other_stmts_access();
                    if sym_loop_statically_non_empty(start, end, step, tensors) || child_exclusive {
                        if let Some(found) = search(
                            body,
                            scratch_tid,
                            ext,
                            entry_params,
                            tensors,
                            child_exclusive,
                        ) {
                            return Some(found);
                        }
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    // Only descend into a conditional branch when `scratch_tid` is
                    // exclusively accessed inside that single branch across the
                    // entire enclosing scope (zero accesses in sibling statements
                    // before/after this `If` or in the other branch), so a branch
                    // guard like `if E <= 4` cannot falsely bound a scratch tensor
                    // also accessed outside the guarded branch.
                    if all_accesses_inside_block && !other_stmts_access() {
                        let in_then = block_accesses_tensor(then_block, scratch_tid);
                        let in_else = block_accesses_tensor(else_block, scratch_tid);
                        if in_then && !in_else {
                            if let Some(found) = search(
                                then_block,
                                scratch_tid,
                                ext,
                                entry_params,
                                tensors,
                                true,
                            ) {
                                return Some(found);
                            }
                        } else if in_else && !in_then {
                            if let Some(found) = search(
                                else_block,
                                scratch_tid,
                                ext,
                                entry_params,
                                tensors,
                                true,
                            ) {
                                return Some(found);
                            }
                        }
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if all_accesses_inside_block
                        && !other_stmts_access()
                        && !block_accesses_tensor(cond_block, scratch_tid)
                        && block_accesses_tensor(body, scratch_tid)
                    {
                        if let Some(found) =
                            search(body, scratch_tid, ext, entry_params, tensors, true)
                        {
                            return Some(found);
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    search(block, scratch_tid, ext, entry_params, tensors, true)
}

/// Resolve every extent of `decl` to a dispatch-resolvable [`SymExpr`],
/// replacing any loop-local non-dispatch extent (such as a dynamic slice length
/// `hi - lo` in `attention_update`) with its proven upper bound from
/// [`find_dynamic_extent_upper_bound`].
///
/// Single owner of dynamic scratch extent bounding across workspace planning,
/// DAG scratch footprints, and codegen. Fails closed with `Err` if any extent
/// cannot be statically bounded by a dispatch-resolvable expression.
pub fn bounded_tensor_decl_extents(
    program: &LoopProgram,
    decl: &TensorDecl,
) -> Result<Vec<SymExpr>, String> {
    let entry_params: HashSet<ValId> = program
        .params
        .iter()
        .filter_map(|p| match *p {
            RegionParam::Scalar(vid, _) => Some(vid),
            RegionParam::Tensor(_) => None,
        })
        .collect();
    let mut bounded_extents = Vec::with_capacity(decl.view.extents.len());
    for (axis_idx, ext) in decl.view.extents.iter().enumerate() {
        let bounded = if sym_is_dispatch_resolvable(ext, &entry_params, &program.tensors) {
            ext.clone()
        } else {
            find_dynamic_extent_upper_bound(
                &program.body,
                decl.id,
                ext,
                &entry_params,
                &program.tensors,
            )
            .ok_or_else(|| {
                format!(
                    "unbounded dynamic scratch extent {ext:?} on {:?} axis {axis_idx}; cannot size scratch slice safely",
                    decl.id
                )
            })?
        };
        bounded_extents.push(bounded);
    }
    Ok(bounded_extents)
}

fn bounded_tensor_decl_slice_bytes_aligned(
    program: &LoopProgram,
    decl: &TensorDecl,
    align: u64,
) -> Result<SymExpr, String> {
    let elem_bytes = i64::from(decl.view.decoded_dtype.bytes()).max(1);
    let mut elems = SymExpr::Const(1);
    for ext in bounded_tensor_decl_extents(program, decl)? {
        elems = sym_mul(elems, ext);
    }
    let raw = sym_mul(elems, SymExpr::Const(elem_bytes));
    Ok(sym_align_up(raw, align))
}

/// 16-byte-aligned byte size of a single instance of `decl` (for scratch
/// workspace sizing), replacing any loop-local non-dispatch extent (such as a
/// dynamic slice length `hi - lo` in `attention_update`) with its exact
/// dispatch-resolvable upper bound from the sliced source tensor so host
/// workspace allocation and device `buf_base` offsets always agree.
///
/// Fails closed with `Err` if any dynamic extent cannot be statically bounded
/// by a dispatch-resolvable expression (never falls back to `Const(1)`).
pub fn scratch_slice_bytes(program: &LoopProgram, decl: &TensorDecl) -> Result<SymExpr, String> {
    bounded_tensor_decl_slice_bytes_aligned(program, decl, u64::from(SHARED_SCRATCH_ALIGN))
}

fn tensor_decl_slice_bytes(program: &LoopProgram, decl: &TensorDecl) -> Result<SymExpr, String> {
    bounded_tensor_decl_slice_bytes_aligned(program, decl, GLOBAL_WORKSPACE_ALIGN)
}

/// Exact typed byte footprint of an intermediate [`ValId`], derived from its
/// [`TensorDecl`] or `LoopIR` scalar `DType`, logical shape, and replication
/// scope — never guessed from `output_tile_extent * 4`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValFootprint {
    /// Statically known exact byte size (`elem_bytes * elem_count`).
    Static {
        elem_bytes: u32,
        elem_count: u64,
        scope: ValueReplicationScope,
    },
    /// Typed value whose logical shape depends on runtime symbolic extents.
    /// Symbolic element count is preserved verbatim as [`SymExpr`] (never
    /// erased to `0`); routed cleanly to `Global` Zone 1 symbolic arena.
    Dynamic {
        elem_bytes: u32,
        elem_count: SymExpr,
        scope: ValueReplicationScope,
    },
}

impl ValFootprint {
    /// Construct a static footprint from exact `(elem_bytes, elem_count, scope)`.
    pub const fn static_bytes(
        elem_bytes: u32,
        elem_count: u64,
        scope: ValueReplicationScope,
    ) -> Self {
        Self::Static {
            elem_bytes,
            elem_count,
            scope,
        }
    }

    /// Construct a dynamic symbolic footprint from exact `(elem_bytes, elem_count, scope)`.
    pub fn dynamic(elem_bytes: u32, elem_count: SymExpr, scope: ValueReplicationScope) -> Self {
        Self::Dynamic {
            elem_bytes,
            elem_count,
            scope,
        }
    }

    /// Construct a static footprint from an exact byte count and replication scope.
    pub const fn from_static_bytes(bytes: u64, scope: ValueReplicationScope) -> Self {
        Self::Static {
            elem_bytes: 1,
            elem_count: bytes,
            scope,
        }
    }

    /// Construct a static scalar footprint from an element byte width and scope.
    pub const fn scalar(elem_bytes: u32, scope: ValueReplicationScope) -> Self {
        Self::Static {
            elem_bytes,
            elem_count: 1,
            scope,
        }
    }

    /// Derive an exact typed footprint from a [`TensorDecl`] and replication
    /// scope, bounding any loop-local dynamic scratch extents via the single
    /// owner [`bounded_tensor_decl_extents`].
    pub fn from_tensor_decl(
        program: &LoopProgram,
        decl: &TensorDecl,
        scope: ValueReplicationScope,
    ) -> Self {
        let elem_bytes = u32::from(decl.view.decoded_dtype.bytes()).max(1);
        if decl.view.extents.is_empty() {
            return Self::Static {
                elem_bytes,
                elem_count: 1,
                scope,
            };
        }
        let bounded_extents = bounded_tensor_decl_extents(program, decl)
            .unwrap_or_else(|_| decl.view.extents.clone());
        let mut all_const = true;
        let mut static_elems = 1u64;
        let mut sym_elems = SymExpr::Const(1);
        for ext in &bounded_extents {
            match ext {
                SymExpr::Const(c) if *c > 0 => {
                    static_elems = static_elems.saturating_mul(*c as u64);
                    sym_elems = sym_mul(sym_elems, ext.clone());
                }
                SymExpr::Const(_) => {
                    return Self::Static {
                        elem_bytes,
                        elem_count: 0,
                        scope,
                    };
                }
                _ => {
                    all_const = false;
                    sym_elems = sym_mul(sym_elems, ext.clone());
                }
            }
        }
        if all_const {
            Self::Static {
                elem_bytes,
                elem_count: static_elems,
                scope,
            }
        } else {
            Self::Dynamic {
                elem_bytes,
                elem_count: sym_elems,
                scope,
            }
        }
    }

    /// Exact logical byte length for static footprints, or `None` for dynamic footprints.
    pub const fn static_byte_len(&self) -> Option<u64> {
        match self {
            Self::Static {
                elem_bytes,
                elem_count,
                ..
            } => Some(elem_count.saturating_mul(*elem_bytes as u64)),
            Self::Dynamic { .. } => None,
        }
    }

    /// Physical CTA shared-memory byte length for static footprints, matching
    /// [`shared_scratch_elem_bytes`] (4-byte `u32` slots for `DType::Bool`,
    /// preserving raw byte footprints created via [`Self::from_static_bytes`]).
    pub fn static_shared_byte_len(
        &self,
        dtype: Option<seismic_lang::types::DType>,
    ) -> Option<u64> {
        match self {
            Self::Static {
                elem_bytes,
                elem_count,
                ..
            } => {
                let shared_eb = match dtype {
                    Some(dt) if *elem_bytes == u32::from(dt.bytes()).max(1) => {
                        shared_scratch_elem_bytes(dt)
                    }
                    _ if *elem_bytes == 1 && *elem_count == 1 => 4,
                    _ => *elem_bytes,
                };
                Some(elem_count.saturating_mul(u64::from(shared_eb)))
            }
            Self::Dynamic { .. } => None,
        }
    }

    /// Exact logical byte length as a [`SymExpr`] for both static and dynamic footprints.
    pub fn symbolic_byte_len(&self) -> SymExpr {
        match self {
            Self::Static {
                elem_bytes,
                elem_count,
                ..
            } => SymExpr::Const(elem_count.saturating_mul(*elem_bytes as u64) as i64),
            Self::Dynamic {
                elem_bytes,
                elem_count,
                ..
            } => sym_mul(elem_count.clone(), SymExpr::Const(i64::from(*elem_bytes))),
        }
    }

    /// 256-byte aligned symbolic byte length of a single replica.
    pub fn aligned_symbolic_byte_len(&self, align: u64) -> SymExpr {
        let raw = self.symbolic_byte_len();
        if matches!(raw, SymExpr::Const(0)) {
            SymExpr::Const(0)
        } else {
            sym_align_up(raw, align)
        }
    }

    /// Replication scope of this value.
    pub const fn scope(&self) -> ValueReplicationScope {
        match self {
            Self::Static { scope, .. } | Self::Dynamic { scope, .. } => *scope,
        }
    }
}

/// Explicit CTA-local shared memory slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SharedSlot {
    pub byte_offset: u32,
    pub byte_len: u32,
    pub aligned_bytes: u32,
}

/// Privatization mode for a global workspace arena slot.
/// Checked zero-based ordinal mapping for one enclosing parallel `Stmt::For`
/// loop axis: maps live loop coordinate `c in [start, end)` with positive stride
/// `step > 0` to zero-based slice ordinal `ord(c) = (c - start) / step` in
/// `[0, extent)`.
///
/// Single owner of both slice reservation (`extent = ceil_div(end - start, step)`)
/// and runtime addressing (`(Axis(axis) - start) / step`), preventing any
/// mismatch between reserved slice count and addressed slice indices.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ParallelAxisOrdinal {
    pub axis: AxisId,
    pub start: SymExpr,
    pub step: SymExpr,
    pub extent: SymExpr,
}

impl ParallelAxisOrdinal {
    /// Construct a checked ordinal map from a parallel `Stmt::For` loop's
    /// `(axis, start, end, step)`. Fails closed on any non-positive constant
    /// `step <= 0`.
    pub fn from_loop(
        axis: AxisId,
        start: SymExpr,
        end: SymExpr,
        step: SymExpr,
    ) -> Result<Self, String> {
        if let SymExpr::Const(s) = step {
            if s <= 0 {
                return Err(format!(
                    "parallel loop axis {:?} has non-positive step {s}; cannot map scratch slice ordinals",
                    axis
                ));
            }
        }
        let span = match (&end, &start) {
            (SymExpr::Const(e), SymExpr::Const(s)) => SymExpr::Const((*e - *s).max(0)),
            (_, SymExpr::Const(0)) => end,
            _ => SymExpr::Sub(Box::new(end), Box::new(start.clone())),
        };
        let extent = match (&span, &step) {
            (_, SymExpr::Const(1)) => span,
            (SymExpr::Const(n), SymExpr::Const(st)) => {
                let count = if *n <= 0 { 0 } else { (*n + *st - 1) / *st };
                SymExpr::Const(count)
            }
            _ => SymExpr::CeilDiv(Box::new(span), Box::new(step.clone())),
        };
        Ok(Self {
            axis,
            start,
            step,
            extent,
        })
    }

    /// Construct a zero-based unit-step ordinal map (`start = 0, step = 1`).
    pub fn zero_based(axis: AxisId, extent: SymExpr) -> Self {
        Self {
            axis,
            start: SymExpr::Const(0),
            step: SymExpr::Const(1),
            extent,
        }
    }

    /// Returns `true` when this axis is already zero-based with unit step
    /// (`start == 0 && step == 1`).
    pub fn is_zero_based_unit_step(&self) -> bool {
        self.start == SymExpr::Const(0) && self.step == SymExpr::Const(1)
    }

    /// Symbolic zero-based slice ordinal `(Axis(axis) - start) / step` in
    /// `[0, extent)`.
    pub fn ordinal_expr(&self) -> SymExpr {
        let shifted = if self.start == SymExpr::Const(0) {
            SymExpr::Axis(self.axis)
        } else {
            SymExpr::Sub(
                Box::new(SymExpr::Axis(self.axis)),
                Box::new(self.start.clone()),
            )
        };
        if self.step == SymExpr::Const(1) {
            shifted
        } else {
            SymExpr::FloorDiv(Box::new(shifted), Box::new(self.step.clone()))
        }
    }
}

/// Privatization mode for a global workspace slot or intra-stage scratch
/// allocation.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ScratchPrivatizationMode {
    /// Single invocation-wide instance (shared across CTAs/launches).
    None,
    /// Replicated once per CTA of a launch (`replica_idx = cta_linear_id`).
    PerCta { grid: [SymExpr; 3] },
    /// Replicated across one or more enclosing parallel loop axes.
    ///
    /// `extra_axes` holds all outer enclosing parallel axes in outer-to-inner
    /// order, and `(axis, start, step, extent)` is the innermost enclosing
    /// parallel axis. For a single enclosing axis, `extra_axes` is empty. Total
    /// replicas equal the product of all enclosing axis extents, and distinct
    /// multi-axis coordinate tuples `(c_0, ..., c_{k-1})` map via zero-based
    /// `(c_i - start_i) / step_i` ordinals to disjoint slices in `[0, total)`.
    PerAxis {
        axis: AxisId,
        start: SymExpr,
        step: SymExpr,
        extent: SymExpr,
        extra_axes: Vec<ParallelAxisOrdinal>,
    },
}

impl ScratchPrivatizationMode {
    /// Construct a privatization mode from all enclosing parallel axes in
    /// outer-to-inner nesting order.
    pub fn from_parallel_axes(axes: &[ParallelAxisOrdinal]) -> Self {
        match axes.split_last() {
            None => Self::None,
            Some((inner, outer)) => Self::PerAxis {
                axis: inner.axis,
                start: inner.start.clone(),
                step: inner.step.clone(),
                extent: inner.extent.clone(),
                extra_axes: outer.to_vec(),
            },
        }
    }

    /// All enclosing parallel axes in outer-to-inner order (`empty` for `None`
    /// and `PerCta`).
    pub fn enclosing_axes(&self) -> Vec<ParallelAxisOrdinal> {
        match self {
            Self::None | Self::PerCta { .. } => Vec::new(),
            Self::PerAxis {
                axis,
                start,
                step,
                extent,
                extra_axes,
            } => {
                let mut all = Vec::with_capacity(extra_axes.len() + 1);
                all.extend(extra_axes.iter().cloned());
                all.push(ParallelAxisOrdinal {
                    axis: *axis,
                    start: start.clone(),
                    step: step.clone(),
                    extent: extent.clone(),
                });
                all
            }
        }
    }

    /// Total number of replicas across every privatization dimension.
    pub fn replica_count(&self) -> SymExpr {
        match self {
            Self::None => SymExpr::Const(1),
            Self::PerCta { grid } => sym_grid_cta_count(grid),
            Self::PerAxis {
                extent, extra_axes, ..
            } => {
                let mut acc = extent.clone();
                for ax in extra_axes.iter().rev() {
                    acc = sym_mul(ax.extent.clone(), acc);
                }
                acc
            }
        }
    }

    /// Symbolic byte offset contributed by outer enclosing parallel axes
    /// (`extra_axes`) using zero-based `(axis - start) / step` ordinals, so
    /// adding `ord(inner) * slice_bytes` for the innermost axis yields the exact
    /// linearized multi-axis byte offset:
    /// `((((ord_0 * E_1 + ord_1) * ... ) * E_{k-1}) + ord_{k-1}) * slice_bytes`.
    ///
    /// Returns `None` when there are no outer axes (`None`, `PerCta`, or
    /// single-axis `PerAxis`).
    pub fn outer_axes_byte_offset(&self, slice_bytes: &SymExpr) -> Option<SymExpr> {
        let Self::PerAxis {
            extent, extra_axes, ..
        } = self
        else {
            return None;
        };
        if extra_axes.is_empty() {
            return None;
        }
        let mut outer_linear = extra_axes[0].ordinal_expr();
        for ax in &extra_axes[1..] {
            outer_linear = sym_add(sym_mul(outer_linear, ax.extent.clone()), ax.ordinal_expr());
        }
        let outer_stride = sym_mul(extent.clone(), slice_bytes.clone());
        Some(sym_mul(outer_linear, outer_stride))
    }

    /// Symbolic byte offset across ALL enclosing parallel axes (both outer
    /// `extra_axes` and the innermost axis) using zero-based
    /// `(axis - start) / step` ordinals.
    ///
    /// Returns `None` for `None` and `PerCta`.
    pub fn all_axes_byte_offset(&self, slice_bytes: &SymExpr) -> Option<SymExpr> {
        let axes = self.enclosing_axes();
        let first = axes.first()?;
        let mut linear = first.ordinal_expr();
        for ax in &axes[1..] {
            linear = sym_add(sym_mul(linear, ax.extent.clone()), ax.ordinal_expr());
        }
        Some(sym_mul(linear, slice_bytes.clone()))
    }
}

/// Unified static + symbolic global workspace arena slot (256-byte aligned,
/// happens-before colored across Zone 0 static + Zone 1 symbolic arenas).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GlobalSlot {
    /// Byte offset from the workspace arena base (`SymExpr::Const(off)` for
    /// Zone 0 static slots; symbolic `static_arena_bytes + dyn_off` for Zone 1).
    pub byte_offset: SymExpr,
    /// Logical byte size of one replica.
    pub byte_len: SymExpr,
    /// Aligned byte size of one replica (256-byte aligned).
    pub slice_bytes: SymExpr,
    /// Number of replicas (`Const(1)` for `None`, `grid_x * grid_y * grid_z` for
    /// `PerCta`, or `extent` for `PerAxis`).
    pub replica_count: SymExpr,
    /// Total reserved bytes (`slice_bytes * replica_count`, 256-byte aligned).
    pub total_bytes: SymExpr,
    /// Privatization mode for this slot.
    pub privatization: ScratchPrivatizationMode,
}

impl GlobalSlot {
    /// Construct a static (Zone 0) global workspace slot with `ScratchPrivatizationMode::None`.
    pub fn static_slot(byte_offset: u64, byte_len: u64, aligned_bytes: u64) -> Self {
        Self {
            byte_offset: SymExpr::Const(byte_offset as i64),
            byte_len: SymExpr::Const(byte_len as i64),
            slice_bytes: SymExpr::Const(aligned_bytes as i64),
            replica_count: SymExpr::Const(1),
            total_bytes: SymExpr::Const(aligned_bytes as i64),
            privatization: ScratchPrivatizationMode::None,
        }
    }

    /// Construct a symbolic (Zone 1 or privatized) global workspace slot.
    pub fn symbolic_slot(
        byte_offset: SymExpr,
        byte_len: SymExpr,
        slice_bytes: SymExpr,
        privatization: ScratchPrivatizationMode,
    ) -> Self {
        let replica_count = privatization.replica_count();
        let total_bytes = sym_mul(slice_bytes.clone(), replica_count.clone());
        Self {
            byte_offset,
            byte_len,
            slice_bytes,
            replica_count,
            total_bytes,
            privatization,
        }
    }

    /// Static byte offset if `byte_offset` is a non-negative constant.
    pub fn static_byte_offset(&self) -> Option<u64> {
        match self.byte_offset {
            SymExpr::Const(c) if c >= 0 => Some(c as u64),
            _ => None,
        }
    }

    /// Static aligned replica size if `slice_bytes` is a non-negative constant.
    pub fn static_aligned_bytes(&self) -> Option<u64> {
        match self.slice_bytes {
            SymExpr::Const(c) if c >= 0 => Some(c as u64),
            _ => None,
        }
    }

    /// Static logical byte size if `byte_len` is a non-negative constant.
    pub fn static_byte_len(&self) -> Option<u64> {
        match self.byte_len {
            SymExpr::Const(c) if c >= 0 => Some(c as u64),
            _ => None,
        }
    }

    /// True iff this slot reserves a non-zero number of bytes (either a
    /// positive constant or a symbolic expression).
    pub fn is_non_empty(&self) -> bool {
        !matches!(self.total_bytes, SymExpr::Const(c) if c <= 0)
    }

    /// Return a copy of this slot shifted by `const_base_offset`.
    pub fn with_const_base(&self, const_base_offset: u64) -> Self {
        let mut shifted = self.clone();
        if const_base_offset > 0 {
            shifted.byte_offset = sym_add(
                self.byte_offset.clone(),
                SymExpr::Const(const_base_offset as i64),
            );
        }
        shifted
    }

    /// Return a copy of this slot with its `byte_offset` replaced.
    pub fn with_byte_offset(&self, byte_offset: SymExpr) -> Self {
        let mut updated = self.clone();
        updated.byte_offset = byte_offset;
        updated
    }
}

/// Physical scratch allocation assigned to a single intermediate
/// [`ScratchValueKey`] (SSA [`ValId`] or unbound [`TensorId`]) in a partitioned
/// the launch DAG.
///
/// Supports per-use forwarding alongside external publication: a mixed fan-out
/// value with BOTH intra-group fused consumers and external/cross-launch
/// consumers receives `local_forwarding: Some(Registers | Shared)` (with
/// `shared_slot` when `Shared`) AND `external_slot: Some(GlobalSlot)` so fused
/// consumers never pay a global round-trip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValScratchAllocation {
    pub key: ScratchValueKey,
    /// Primary backing tier (`Global` when `external_slot` is present, else
    /// `Shared` when `shared_slot` is present, else `Registers`).
    pub tier: ScratchTier,
    /// Producer stage index in the launch DAG.
    pub producer_stage: usize,
    /// Producer launch index in the launch list.
    pub producer_launch: usize,
    /// Exact typed footprint of this value.
    pub footprint: ValFootprint,
    /// On-chip forwarding tier (`Registers` or `Shared`) for intra-group fused
    /// consumers, even when the value is also published externally to `Global`.
    /// `None` when there are no intra-group consumers or when local forwarding
    /// spilled to `Global`.
    pub local_forwarding: Option<ScratchTier>,
    /// CTA-local shared memory slot when `local_forwarding == Some(ScratchTier::Shared)`.
    pub shared_slot: Option<SharedSlot>,
    /// Global workspace arena slot when published for cross-launch/external
    /// readers or when spilled from on-chip tiers.
    pub external_slot: Option<GlobalSlot>,
    /// Static byte offset of the primary backing slot (`0` for `Registers` or
    /// Zone 1 symbolic slots whose offset lives in `external_slot.byte_offset`).
    pub byte_offset: u64,
    /// Static logical byte size of the value (`0` for [`ValFootprint::Dynamic`]).
    pub byte_len: u64,
    /// Static aligned slot size of the primary backing slot (`0` for
    /// [`ScratchTier::Registers`] or dynamic footprints).
    pub aligned_bytes: u64,
}

/// Producer/consumer synchronization participant class for a logical temporary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ParticipantKind {
    LaneSsa,
    CrossLaneCollective,
    CrossCtaGlobal,
}

/// Typed logical temporary request declared by a kernel recipe provider
/// (never allocating SMEM privately).
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct LocalTempRequest {
    pub id: String,
    pub owner_origin: String,
    pub scope: ValueReplicationScope,
    pub elem_bytes: u32,
    pub extents: Vec<SymExpr>,
    pub align_bytes: u32,
    pub live_interval: (u32, u32),
    pub participant: ParticipantKind,
    pub phase_deps: Vec<u32>,
}

/// Fixed graphs have no provider alternative. Solve their per-lane scalar
/// WY arrays before lowering, using the same phase edges as the emitter.
pub fn plan_scalar_wy(
    graph: &crate::ScheduledGraph,
    threads: u32,
    capacity: u32,
) -> Result<Option<LocalLayoutSolveResult>, String> {
    let mut chunks = graph.nodes.iter().filter_map(|node| match &node.kind {
        crate::ScheduledNodeKind::ChunkedWy {
            chunk_size,
            factorization: crate::LinearRecurrenceFactorization::DiagonalPlusRank1 { .. },
            ..
        } => Some(*chunk_size),
        _ => None,
    });
    let Some(first) = chunks.next() else { return Ok(None) };
    let tail = chunks.max();
    let chunk = first.max(tail.unwrap_or(0));
    let elements = chunk.checked_mul(threads).ok_or("scalar WY element count overflow")?;
    let requests = ["wy_a", "wy_u", "wy_w", "wy_v", "wy_p"].map(|id| {
        let is_solution = id == "wy_p";
        LocalTempRequest {
            id: id.into(),
            owner_origin: "scalar_wy".into(),
            scope: ValueReplicationScope::Lane,
            elem_bytes: 4,
            extents: vec![SymExpr::Const(i64::from(elements))],
            align_bytes: 4,
            live_interval: (u32::from(is_solution), 2),
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: if is_solution { vec![0, 1] } else { vec![] },
        }
    });
    let mut solved = solve_launch_local_layout(&requests, capacity, &|_| None)?;
    if tail.is_some() {
        // Later recurrences can use a different stride and overwrite slices
        // previously owned by a different lane or subgroup.
        solved.derived_fences.push(DerivedFence {
            after_phase: 1,
            before_phase: 2,
            scope: DerivedFenceScope::Threadgroup,
            reason: "sequential scalar WY array reuse".into(),
        });
    }
    Ok(Some(solved))
}

pub const CTA_REDUCE_PARTIALS: &str = "cta_coop_reduce_partials";

/// The CTA reduction publishes one word per subgroup, reads all words,
/// then synchronizes before any lane may reuse the partials for another
/// reduction. Both transitions are required even for a single output.
pub fn cta_reduce_request(
    origin: &str,
    block_threads: u32,
    subgroup_width: u32,
) -> Option<LocalTempRequest> {
    let bytes = crate::planner::cta_coop_reduce_smem_bytes(block_threads, subgroup_width);
    (bytes != 0).then(|| LocalTempRequest {
        id: CTA_REDUCE_PARTIALS.into(),
        owner_origin: origin.into(),
        scope: ValueReplicationScope::Cta,
        elem_bytes: 4,
        extents: vec![SymExpr::Const(i64::from(bytes / 4))],
        align_bytes: 4,
        live_interval: (0, 1),
        participant: ParticipantKind::CrossLaneCollective,
        phase_deps: vec![0, 1],
    })
}

/// Hardware fence scope derived from the phase/participant dependence graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum DerivedFenceScope {
    Subgroup,
    Threadgroup,
    Device,
}

/// Fence obligation derived from producer/consumer phase dependencies.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct DerivedFence {
    pub after_phase: u32,
    pub before_phase: u32,
    pub scope: DerivedFenceScope,
    pub reason: String,
}

/// Packed CTA-local shared-memory allocation for one [`LocalTempRequest`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct LocalTempAllocation {
    pub id: String,
    pub byte_offset: u32,
    pub byte_len: u32,
    pub align_bytes: u32,
    pub participant: ParticipantKind,
}

/// Unified CTA-local shared-memory layout for one launch.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct LaunchLocalSmemLayout {
    pub total_smem_bytes: u32,
    pub allocations: Vec<LocalTempAllocation>,
}

impl LaunchLocalSmemLayout {
    /// Identify the complete publication/read-completion loop on a
    /// solitary CTA partials slot. Independent protocol edges are not
    /// part of this loop and remain live after mapping specialization.
    pub(crate) fn cta_reduce_loop(
        &self,
        requests: &[LocalTempRequest],
        fences: &[DerivedFence],
    ) -> Option<(u32, u32)> {
        let mut shared = requests.iter().filter(|r| r.participant != ParticipantKind::LaneSsa);
        let req = shared.next()?;
        let slot = self.allocation(CTA_REDUCE_PARTIALS)?;
        let (start, end) = req.live_interval;
        (shared.next().is_none()
            && req.id == CTA_REDUCE_PARTIALS
            && req.participant == ParticipantKind::CrossLaneCollective
            && req.scope == ValueReplicationScope::Cta
            && start.checked_add(1) == Some(end)
            && req.phase_deps == [start, end]
            && slot.participant == req.participant
            && self.allocations.iter().all(|a| a.participant == ParticipantKind::LaneSsa || a.id == req.id)
            && [start, end].into_iter().all(|phase| fences.iter().any(|f| {
                f.scope == DerivedFenceScope::Threadgroup
                    && f.before_phase == start && f.after_phase == phase
            }))).then_some((start, end))
    }

    /// Look up a named CTA-local SMEM allocation by `id`.
    pub fn allocation(&self, id: &str) -> Option<&LocalTempAllocation> {
        self.allocations.iter().find(|a| a.id == id)
    }

    /// Byte offset of named CTA-local SMEM allocation `id`, if present.
    pub fn offset_of(&self, id: &str) -> Option<u32> {
        self.allocation(id).map(|a| a.byte_offset)
    }

    /// Byte length of named CTA-local SMEM allocation `id` (`0` if absent).
    pub fn len_of(&self, id: &str) -> u32 {
        self.allocation(id).map_or(0, |a| a.byte_len)
    }
}

/// Derive compact symbolic row-major logical strides directly from a temporary's
/// logical `extents` (never altered by dynamic backing upper bounds).
pub fn compute_logical_strides(extents: &[SymExpr]) -> Vec<SymExpr> {
    let mut strides = vec![SymExpr::Const(1); extents.len()];
    let mut running = SymExpr::Const(1);
    for (i, ext) in extents.iter().enumerate().rev() {
        strides[i] = running.clone();
        running = sym_mul(running, ext.clone());
    }
    strides
}

fn checked_align_up_u32(val: u32, align: u32) -> Result<u32, String> {
    if align == 0 || !align.is_power_of_two() {
        return Err(format!(
            "alignment {align} must be a non-zero power of two"
        ));
    }
    if align == 1 {
        return Ok(val);
    }
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| format!("u32 overflow aligning {val} up to {align} bytes"))
    }
}

fn eval_sym_interval(
    expr: &SymExpr,
    origin: &str,
    known_intervals: &dyn Fn(&SymExpr) -> Option<(u64, u64)>,
    obligations: &mut Vec<crate::planning::region_compose::ProofObligation>,
) -> Result<(u64, u64), String> {
    let mut check_interval = |(lo, hi): (u64, u64), e: &SymExpr| -> Result<(u64, u64), String> {
        if lo > hi {
            return Err(format!(
                "invalid dynamic interval [{lo}, {hi}] (lo > hi) for {e:?}"
            ));
        }
        obligations.push(crate::planning::region_compose::ProofObligation::ExtentAtMost {
            origin: origin.to_string(),
            expr: e.clone(),
            max_cap: hi,
        });
        Ok((lo, hi))
    };

    if let Some(iv) = known_intervals(expr) {
        return check_interval(iv, expr);
    }
    let simplified = expr.simplify();
    if simplified != *expr {
        if let Some(iv) = known_intervals(&simplified) {
            return check_interval(iv, &simplified);
        }
    }
    match &simplified {
        SymExpr::Const(c) => {
            if *c < 0 {
                Err(format!("negative extent constant {c} in {expr:?}"))
            } else {
                let v = *c as u64;
                Ok((v, v))
            }
        }
        SymExpr::Add(a, b) => {
            let (a_lo, a_hi) = eval_sym_interval(a, origin, known_intervals, obligations)?;
            let (b_lo, b_hi) = eval_sym_interval(b, origin, known_intervals, obligations)?;
            let lo = a_lo
                .checked_add(b_lo)
                .ok_or_else(|| format!("u64 interval Add lo overflow in {expr:?}"))?;
            let hi = a_hi
                .checked_add(b_hi)
                .ok_or_else(|| format!("u64 interval Add hi overflow in {expr:?}"))?;
            Ok((lo, hi))
        }
        SymExpr::Sub(a, b) => {
            let (a_lo, a_hi) = eval_sym_interval(a, origin, known_intervals, obligations)?;
            let (b_lo, b_hi) = eval_sym_interval(b, origin, known_intervals, obligations)?;
            let hi = a_hi.checked_sub(b_lo).ok_or_else(|| {
                format!(
                    "negative interval upper bound in {expr:?}: a=[{a_lo}, {a_hi}], b=[{b_lo}, {b_hi}]"
                )
            })?;
            let lo = a_lo.saturating_sub(b_hi);
            Ok((lo, hi))
        }
        SymExpr::Mul(a, b) => {
            let (a_lo, a_hi) = eval_sym_interval(a, origin, known_intervals, obligations)?;
            let (b_lo, b_hi) = eval_sym_interval(b, origin, known_intervals, obligations)?;
            let lo = a_lo
                .checked_mul(b_lo)
                .ok_or_else(|| format!("u64 interval Mul lo overflow in {expr:?}"))?;
            let hi = a_hi
                .checked_mul(b_hi)
                .ok_or_else(|| format!("u64 interval Mul hi overflow in {expr:?}"))?;
            Ok((lo, hi))
        }
        SymExpr::FloorDiv(a, b) => {
            let (a_lo, a_hi) = eval_sym_interval(a, origin, known_intervals, obligations)?;
            let (b_lo, b_hi) = eval_sym_interval(b, origin, known_intervals, obligations)?;
            if b_lo == 0 {
                return Err(format!(
                    "FloorDiv divisor lower bound is 0 in {expr:?} (divisor interval [{b_lo}, {b_hi}]); division by zero unproven"
                ));
            }
            Ok((a_lo / b_hi, a_hi / b_lo))
        }
        SymExpr::CeilDiv(a, b) => {
            let (a_lo, a_hi) = eval_sym_interval(a, origin, known_intervals, obligations)?;
            let (b_lo, b_hi) = eval_sym_interval(b, origin, known_intervals, obligations)?;
            if b_lo == 0 {
                return Err(format!(
                    "CeilDiv divisor lower bound is 0 in {expr:?} (divisor interval [{b_lo}, {b_hi}]); division by zero unproven"
                ));
            }
            Ok((a_lo.div_ceil(b_hi), a_hi.div_ceil(b_lo)))
        }
        SymExpr::Max(a, b) => {
            let (a_lo, a_hi) = eval_sym_interval(a, origin, known_intervals, obligations)?;
            let (b_lo, b_hi) = eval_sym_interval(b, origin, known_intervals, obligations)?;
            Ok((a_lo.max(b_lo), a_hi.max(b_hi)))
        }
        SymExpr::Min(a, b) => {
            let (a_lo, a_hi) = eval_sym_interval(a, origin, known_intervals, obligations)?;
            let (b_lo, b_hi) = eval_sym_interval(b, origin, known_intervals, obligations)?;
            Ok((a_lo.min(b_lo), a_hi.min(b_hi)))
        }
        SymExpr::Param(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => Err(format!(
            "unproven dynamic extent {simplified:?} with no known interval [lo, hi]"
        )),
    }
}

/// Complete result of [`solve_launch_local_layout`]: packed CTA-local SMEM
/// layout, exact derived fences, and consumed dynamic-bound [`ProofObligation`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalLayoutSolveResult {
    pub layout: LaunchLocalSmemLayout,
    pub derived_fences: Vec<DerivedFence>,
    pub proof_obligations: Vec<crate::planning::region_compose::ProofObligation>,
}

fn fence_scope_for_replication(scope: ValueReplicationScope) -> Result<DerivedFenceScope, String> {
    match scope {
        ValueReplicationScope::Lane => Ok(DerivedFenceScope::Subgroup),
        ValueReplicationScope::Cta => Ok(DerivedFenceScope::Threadgroup),
        ValueReplicationScope::Invocation => Err(
            "Invocation-scoped temporary cannot be placed in CTA-local SMEM; must stay in global workspace"
                .to_string(),
        ),
    }
}

const fn fence_scope_rank(scope: DerivedFenceScope) -> u8 {
    match scope {
        DerivedFenceScope::Subgroup => 0,
        DerivedFenceScope::Threadgroup => 1,
        DerivedFenceScope::Device => 2,
    }
}

const fn widen_fence_scope(a: DerivedFenceScope, b: DerivedFenceScope) -> DerivedFenceScope {
    if fence_scope_rank(a) >= fence_scope_rank(b) {
        a
    } else {
        b
    }
}

struct ResolvedSmemReq {
    req_idx: usize,
    id: String,
    fence_scope: DerivedFenceScope,
    byte_len: u32,
    aligned_len: u32,
    align_bytes: u32,
    live_start: u32,
    live_end: u32,
    has_backedge: bool,
    phase_deps: Vec<u32>,
}

impl ResolvedSmemReq {
    // A backedge can carry the value across any intervening phase. No
    // other slot may overlap it without a proof closing that backedge.
    fn occupies(&self, phase: u32) -> bool {
        self.has_backedge || (self.live_start <= phase && phase <= self.live_end)
    }

    fn conflicts(&self, other: &Self) -> bool {
        self.has_backedge
            || other.has_backedge
            || (self.live_start <= other.live_end && other.live_start <= self.live_end)
    }
}

/// Pack the slots in phase order to obtain an incumbent. Overflow excludes
/// this particular placement only. Another address order can still fit.
fn first_fit_smem(slots: &[ResolvedSmemReq], capacity: u32) -> Option<(u32, Vec<u32>)> {
    let mut offsets = Vec::<u32>::with_capacity(slots.len());
    let mut peak = 0;
    let mut intervals = Vec::with_capacity(slots.len());
    for slot in slots {
        intervals.clear();
        for (other, &base) in slots.iter().zip(&offsets) {
            if slot.conflicts(other) {
                intervals.push((base, base + other.aligned_len));
            }
        }
        intervals.sort_unstable();
        let mut offset = 0u32;
        for &(base, end) in &intervals {
            if offset.checked_add(slot.aligned_len)? <= base {
                break;
            }
            if offset < end {
                offset = end.checked_next_multiple_of(slot.align_bytes)?;
            }
        }
        peak = peak.max(offset.checked_add(slot.aligned_len)?);
        if peak > capacity {
            return None;
        }
        offsets.push(offset);
    }
    Some((peak, offsets))
}

/// A prefix in increasing address order leaves just one lower bound per
/// remaining slot. Every later base must be at least the most recent base,
/// and at least the end of each already placed conflicting slot. Sorting
/// any legal layout by base and placing each slot at its earliest aligned
/// address can only move it left (by induction). Thus an optimum occurs
/// among these orders, without enumerating any arbitrary byte positions.
struct SmemPacking<'a> {
    slots: &'a [ResolvedSmemReq],
    capacity: u32,
    floor: u32,
    best: Option<(u32, Vec<u32>)>,
    // None in a key means this slot is already placed. The same remaining
    // bounds permit identical continuations, so a smaller peak dominates.
    visited: HashMap<Vec<Option<u32>>, u32>,
}

impl SmemPacking<'_> {
    fn search(&mut self, bounds: Vec<Option<u32>>, offsets: &mut [u32], peak: u32) {
        let limit = self.best.as_ref().map_or(self.capacity, |(bytes, _)| bytes - 1);
        if peak > limit {
            return;
        }
        if bounds.iter().all(Option::is_none) {
            self.best = Some((peak, offsets.to_vec()));
            return;
        }
        if self.visited.get(&bounds).is_some_and(|&seen| seen <= peak) {
            return;
        }
        self.visited.insert(bounds.clone(), peak);

        for (i, &base) in bounds.iter().enumerate() {
            let Some(base) = base else { continue };
            let cur = &self.slots[i];
            // Equal sizes and identical conflict rows are interchangeable
            // for peak. Assign their physical slots in request order.
            if self.slots[..i].iter().enumerate().any(|(j, other)| {
                bounds[j] == Some(base)
                    && cur.aligned_len == other.aligned_len
                    && cur.align_bytes == other.align_bytes
                    && cur.live_start == other.live_start
                    && cur.live_end == other.live_end
                    && cur.has_backedge == other.has_backedge
            }) {
                continue;
            }

            let mut next = bounds.clone();
            next[i] = None;
            let end = base + cur.aligned_len;
            let fits = next.iter_mut().zip(self.slots).all(|(entry, slot)| {
                let Some(lower) = entry else { return true };
                let start = (*lower).max(if slot.conflicts(cur) { end } else { base });
                let Some(aligned) = start.checked_next_multiple_of(slot.align_bytes) else {
                    return false;
                };
                *lower = aligned;
                slot.aligned_len <= limit && aligned <= limit - slot.aligned_len
            });
            if fits {
                offsets[i] = base;
                self.search(next, offsets, peak.max(end));
                if self.best.as_ref().is_some_and(|(size, _)| *size == self.floor) {
                    return;
                }
            }
        }
    }
}

fn pack_smem_component(slots: &[ResolvedSmemReq], capacity: u32) -> Result<(u32, Vec<u32>), String> {
    // Simultaneously occupied slots have disjoint storage, and any peak
    // occurs at a start phase. Charge the same padded spans as placement.
    let mut floor = 0;
    for anchor in slots {
        let mut live = 0u32;
        for slot in slots {
            if slot.occupies(anchor.live_start) {
                live = live.checked_add(slot.aligned_len).filter(|&n| n <= capacity)
                    .ok_or_else(|| format!(
                        "simultaneous local SMEM at phase {} exceeds smem_cap_bytes ({capacity} B)",
                        anchor.live_start
                    ))?;
            }
        }
        floor = floor.max(live);
    }
    let mut packing = SmemPacking {
        slots,
        capacity,
        floor,
        best: first_fit_smem(slots, capacity),
        visited: HashMap::new(),
    };
    if packing.best.as_ref().is_none_or(|(bytes, _)| *bytes > floor) {
        packing.search(vec![Some(0); slots.len()], &mut vec![0; slots.len()], 0);
    }
    packing.best.ok_or_else(|| format!(
        "no aligned local SMEM layout fits smem_cap_bytes ({capacity} B)"
    ))
}

/// Single-owner CTA-local SMEM/register & fence solver for all algorithm-private
/// and launch-local temporaries (FA2 `Q/K/V/S/PV/P/O`, WY `A/K/Q/V/W/U`, decode
/// `k_vec/v_vec/warp_ml`, scan `row_s`, `#0` `normed`, split partials).
///
/// Enforces:
/// - `ParticipantKind::LaneSsa` stays in registers (0 SMEM bytes, 0 fences).
/// - `ParticipantKind::CrossLaneCollective` packs into CTA-local SMEM with exact
///   `align_bytes` alignment and derives exact `DerivedFence` obligations
///   (`Subgroup` vs `Threadgroup`) from BOTH producer and consumer participants
///   (cross-subgroup readers always require `Threadgroup` scope!).
/// - `ParticipantKind::CrossCtaGlobal` (and `ValueReplicationScope::Invocation`)
///   are hard-rejected from CTA-local SMEM (must live in `DagScratchPlan`'s
///   global workspace because no CTA barrier can order arbitrary CTAs).
/// - Minimize aligned peak for the supplied lifetimes and backedge exclusions.
/// - SMEM slot reuse strictly requires `prev.live_interval.1 < next.live_interval.0`
///   (forbidding unguarded reuse across loop backedges unless a backedge fence
///   is explicitly inserted) AND emits a `DerivedFence` between reuse phases.
/// - Dynamic extent intervals (`known_intervals`) use sound checked interval
///   arithmetic (`[lo, hi]`) to size backing capacity ONLY without altering
///   logical strides, emit a consumed [`ProofObligation`] for every dynamic
///   bound premise, and reject arithmetic overflow, division by potentially-zero
///   divisors, unproven extents, or `total_smem_bytes > smem_cap_bytes`.
pub fn solve_launch_local_layout(
    requests: &[LocalTempRequest],
    smem_cap_bytes: u32,
    known_intervals: &dyn Fn(&SymExpr) -> Option<(u64, u64)>,
) -> Result<LocalLayoutSolveResult, String> {
    let mut seen_ids: HashSet<&str> = HashSet::with_capacity(requests.len());

    let mut allocations: Vec<Option<LocalTempAllocation>> = vec![None; requests.len()];
    let mut smem_reqs: Vec<ResolvedSmemReq> = Vec::new();
    let mut raw_fences: Vec<DerivedFence> = Vec::new();
    let mut proof_obligations: Vec<crate::planning::region_compose::ProofObligation> = Vec::new();

    for (req_idx, req) in requests.iter().enumerate() {
        if req.id.is_empty() {
            return Err("LocalTempRequest id must not be empty".to_string());
        }
        if !seen_ids.insert(req.id.as_str()) {
            return Err(format!("duplicate LocalTempRequest id '{}'", req.id));
        }
        if req.elem_bytes == 0 {
            return Err(format!(
                "LocalTempRequest '{}' elem_bytes must be > 0",
                req.id
            ));
        }
        if req.live_interval.0 > req.live_interval.1 {
            return Err(format!(
                "LocalTempRequest '{}' has invalid live_interval ({}, {}) (start > end)",
                req.id, req.live_interval.0, req.live_interval.1
            ));
        }

        match req.participant {
            ParticipantKind::CrossCtaGlobal => {
                return Err(format!(
                    "LocalTempRequest '{}' has ParticipantKind::CrossCtaGlobal: rejected from CTA-local SMEM (must stay in global workspace; no CTA barrier can order arbitrary CTAs)",
                    req.id
                ));
            }
            ParticipantKind::LaneSsa => {
                if req.scope == ValueReplicationScope::Invocation {
                    return Err(format!(
                        "LocalTempRequest '{}' has Invocation scope: rejected from CTA-local layout",
                        req.id
                    ));
                }
                // Lane-local SSA stays strictly in registers: 0 SMEM bytes, 0 cross-lane barriers.
                allocations[req_idx] = Some(LocalTempAllocation {
                    id: req.id.clone(),
                    byte_offset: 0,
                    byte_len: 0,
                    align_bytes: 0,
                    participant: ParticipantKind::LaneSsa,
                });
            }
            ParticipantKind::CrossLaneCollective => {
                let fence_scope = fence_scope_for_replication(req.scope).map_err(|e| {
                    format!("LocalTempRequest '{}': {e}", req.id)
                })?;
                if req.align_bytes == 0 || !req.align_bytes.is_power_of_two() {
                    return Err(format!(
                        "LocalTempRequest '{}' align_bytes ({}) must be a non-zero power of two",
                        req.id, req.align_bytes
                    ));
                }

                // Dynamic upper bounds size backing capacity ONLY (never mutating logical extents/strides),
                // using sound checked interval arithmetic [lo, hi].
                let mut elem_hi = 1u64;
                for (axis_idx, ext) in req.extents.iter().enumerate() {
                    let (_lo, hi) = eval_sym_interval(
                        ext,
                        &req.owner_origin,
                        known_intervals,
                        &mut proof_obligations,
                    )
                    .map_err(|e| {
                        format!(
                            "LocalTempRequest '{}' extent axis {axis_idx} ({ext:?}): {e}",
                            req.id
                        )
                    })?;
                    if hi == 0 {
                        return Err(format!(
                            "LocalTempRequest '{}' extent axis {axis_idx} resolved to upper bound 0",
                            req.id
                        ));
                    }
                    elem_hi = elem_hi.checked_mul(hi).ok_or_else(|| {
                        format!(
                            "LocalTempRequest '{}' element count overflow at axis {axis_idx}",
                            req.id
                        )
                    })?;
                }
                let raw_bytes_u64 = elem_hi
                    .checked_mul(u64::from(req.elem_bytes))
                    .ok_or_else(|| {
                        format!(
                            "LocalTempRequest '{}' byte size overflow ({elem_hi} * {})",
                            req.id, req.elem_bytes
                        )
                    })?;
                let byte_len = u32::try_from(raw_bytes_u64).map_err(|_| {
                    format!(
                        "LocalTempRequest '{}' byte size ({raw_bytes_u64} B) exceeds u32 capacity",
                        req.id
                    )
                })?;
                let aligned_len = checked_align_up_u32(byte_len, req.align_bytes)?;

                smem_reqs.push(ResolvedSmemReq {
                    req_idx,
                    id: req.id.clone(),
                    fence_scope,
                    byte_len,
                    aligned_len,
                    align_bytes: req.align_bytes,
                    live_start: req.live_interval.0,
                    live_end: req.live_interval.1,
                    has_backedge: req.phase_deps.iter().any(|&dep| dep > req.live_interval.0),
                    phase_deps: req.phase_deps.clone(),
                });
            }
        }
    }

    // Derive phase-dependency fences from BOTH producer and consumer participants:
    // if any producer active at `dep` OR the consumer has `Cta` scope (cross-subgroup
    // access), the derived fence MUST be `DerivedFenceScope::Threadgroup`!
    for cur in &smem_reqs {
        for &dep in &cur.phase_deps {
            let mut required_scope = cur.fence_scope;
            for prod in &smem_reqs {
                if prod.req_idx != cur.req_idx && prod.live_start <= dep && dep <= prod.live_end {
                    required_scope = widen_fence_scope(required_scope, prod.fence_scope);
                }
            }
            raw_fences.push(DerivedFence {
                after_phase: dep,
                before_phase: cur.live_start,
                scope: required_scope,
                reason: format!(
                    "phase dep for {} (phase {} -> {})",
                    cur.id, dep, cur.live_start
                ),
            });
        }
    }

    // Separate phase ranges where every prior slot is dead can use the
    // same arena. Their optima combine by max, avoiding a product of
    // unrelated address orders. A loop-carried slot connects all ranges.
    smem_reqs.sort_unstable_by_key(|slot| {
        (slot.live_start, std::cmp::Reverse(slot.aligned_len), slot.req_idx)
    });
    let mut active_until = if smem_reqs.iter().any(|slot| slot.has_backedge) {
        u32::MAX
    } else {
        0
    };
    let mut offsets = Vec::with_capacity(smem_reqs.len());
    let mut total_smem_bytes = 0;
    for (i, slot) in smem_reqs.iter().enumerate() {
        active_until = active_until.max(slot.live_end);
        if smem_reqs.get(i + 1).is_some_and(|next| next.live_start <= active_until) {
            continue;
        }
        let component = &smem_reqs[offsets.len()..=i];
        let (peak, bases) = pack_smem_component(component, smem_cap_bytes)?;
        total_smem_bytes = total_smem_bytes.max(peak);
        offsets.extend(bases);
    }
    // Derive reuse fences in phase order across the entire arena, including
    // reuse between components, from the selected addresses alone.
    for (i, (cur, &byte_offset)) in smem_reqs.iter().zip(&offsets).enumerate() {
        let cur_end = byte_offset + cur.aligned_len;
        for (prev, &prev_offset) in smem_reqs[..i].iter().zip(&offsets) {
            let prev_end = prev_offset + prev.aligned_len;
            if prev_offset < cur_end && byte_offset < prev_end {
                debug_assert!(!prev.conflicts(cur));
                raw_fences.push(DerivedFence {
                    after_phase: prev.live_end,
                    before_phase: cur.live_start,
                    scope: widen_fence_scope(prev.fence_scope, cur.fence_scope),
                    reason: format!(
                        "smem slot reuse: {} [{}..{}) -> {} [{}..{})",
                        prev.id, prev_offset, prev_end, cur.id, byte_offset, cur_end
                    ),
                });
            }
        }
        allocations[cur.req_idx] = Some(LocalTempAllocation {
            id: cur.id.clone(),
            byte_offset,
            byte_len: cur.byte_len,
            align_bytes: cur.align_bytes,
            participant: ParticipantKind::CrossLaneCollective,
        });
    }

    // Deduplicate fences sharing the same (after_phase, before_phase) by taking
    // the widest hardware scope and joining distinct reasons deterministically.
    let mut merged: HashMap<(u32, u32), (DerivedFenceScope, Vec<String>)> = HashMap::new();
    for f in raw_fences {
        let entry = merged
            .entry((f.after_phase, f.before_phase))
            .or_insert_with(|| (f.scope, Vec::new()));
        entry.0 = widen_fence_scope(entry.0, f.scope);
        if !entry.1.contains(&f.reason) {
            entry.1.push(f.reason);
        }
    }
    let mut derived_fences: Vec<DerivedFence> = merged
        .into_iter()
        .map(|((after_phase, before_phase), (scope, mut reasons))| {
            reasons.sort();
            DerivedFence {
                after_phase,
                before_phase,
                scope,
                reason: reasons.join("; "),
            }
        })
        .collect();
    derived_fences.sort_by(|a, b| {
        a.after_phase
            .cmp(&b.after_phase)
            .then_with(|| a.before_phase.cmp(&b.before_phase))
            .then_with(|| fence_scope_rank(a.scope).cmp(&fence_scope_rank(b.scope)))
    });

    let final_allocs: Vec<LocalTempAllocation> = allocations
        .into_iter()
        .map(|a| a.expect("every accepted LocalTempRequest produces an allocation"))
        .collect();

    Ok(LocalLayoutSolveResult {
        layout: LaunchLocalSmemLayout {
            total_smem_bytes,
            allocations: final_allocs,
        },
        derived_fences,
        proof_obligations,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagScratchPlan {
    /// Per-value allocation for every intermediate value in the DAG.
    pub allocations: HashMap<ScratchValueKey, ValScratchAllocation>,
    /// Explicit SSA `ValId -> TensorId` binding derived from the launch graph
    /// (`ResultEdge::residency` or paired `DagEdge::tensor`), keeping SSA and
    /// tensor namespaces strictly distinct.
    pub val_tensors: HashMap<ValId, TensorId>,
    /// Exact per-group `(live_ins, live_outs, internal_vals)` boundaries
    /// (inherited directly from the finalized post-legalization partition).
    pub group_boundaries: Vec<GroupLiveBoundary>,
    /// Required MMA / tile staging SMEM bytes per launch deducted from
    /// `target.max_smem_bytes_per_cta` before placing `Shared` scratch slots.
    pub launch_staging_smem_bytes: Vec<u32>,
    /// Peak packed CTA shared scratch bytes per launch (guaranteed
    /// `launch_staging_smem_bytes[i] + launch_smem_bytes[i] <= target.max_smem_bytes_per_cta`).
    pub launch_smem_bytes: Vec<u32>,
    /// Total Zone 0 static global workspace arena bytes across all launches
    /// (reusing offsets across proven happens-before edges via the dependency graph).
    pub total_global_workspace_bytes: u64,
    /// Total unified global workspace bytes across Zone 0 (static) + Zone 1
    /// (symbolic dynamic-extent happens-before chains).
    pub total_workspace_bytes: SymExpr,
    /// Unified per-launch CTA-local SMEM layouts covering algorithm-private tiles
    /// and scratch temporaries.
    pub launch_local_layouts: Vec<LaunchLocalSmemLayout>,
    /// Per-launch derived fences ordered by phase dependencies.
    pub launch_fences: Vec<Vec<DerivedFence>>,
}

impl DagScratchPlan {
    pub fn allocation(&self, key: impl Into<ScratchValueKey>) -> Option<&ValScratchAllocation> {
        self.allocations.get(&key.into())
    }

    pub fn tier(&self, key: impl Into<ScratchValueKey>) -> Option<ScratchTier> {
        self.allocations.get(&key.into()).map(|a| a.tier)
    }

    pub fn boundary(&self, launch_idx: usize) -> Option<&GroupLiveBoundary> {
        self.group_boundaries.get(launch_idx)
    }

    /// Insert a companion launch immediately BEFORE `before_launch_idx` (e.g. a
    /// scheduler-synthesized 1-pass CPU `PreQuantizeActI8` launch), keeping
    /// `DagScratchPlan` 1-to-1 with `StepGraph` kernels.
    pub fn insert_companion_launch_before(&mut self, before_launch_idx: usize) {
        let insert_at = before_launch_idx.min(self.group_boundaries.len());
        self.group_boundaries.insert(
            insert_at,
            GroupLiveBoundary {
                launch_idx: insert_at,
                stage_indices: Vec::new(),
                live_ins: Vec::new(),
                live_outs: Vec::new(),
                internal_vals: Vec::new(),
            },
        );
        for (idx, b) in self.group_boundaries.iter_mut().enumerate() {
            b.launch_idx = idx;
        }
        if insert_at <= self.launch_staging_smem_bytes.len() {
            self.launch_staging_smem_bytes.insert(insert_at, 0);
        }
        if insert_at <= self.launch_smem_bytes.len() {
            self.launch_smem_bytes.insert(insert_at, 0);
        }
        if !self.launch_local_layouts.is_empty() && insert_at <= self.launch_local_layouts.len() {
            self.launch_local_layouts
                .insert(insert_at, LaunchLocalSmemLayout::default());
        }
        if !self.launch_fences.is_empty() && insert_at <= self.launch_fences.len() {
            self.launch_fences.insert(insert_at, Vec::new());
        }
        for alloc in self.allocations.values_mut() {
            if alloc.producer_launch >= insert_at {
                alloc.producer_launch += 1;
            }
        }
    }

    /// Insert an empty merge launch immediately after `after_launch_idx` so
    /// `DagScratchPlan` remains 1-to-1 with `StepGraph` kernels when a launch
    /// splits into a `(Partial, Merge)` pair.
    pub fn insert_split_merge_launch(&mut self, after_launch_idx: usize) {
        let insert_at = (after_launch_idx + 1).min(self.group_boundaries.len());
        self.group_boundaries.insert(
            insert_at,
            GroupLiveBoundary {
                launch_idx: insert_at,
                stage_indices: Vec::new(),
                live_ins: Vec::new(),
                live_outs: Vec::new(),
                internal_vals: Vec::new(),
            },
        );
        for (idx, b) in self.group_boundaries.iter_mut().enumerate() {
            b.launch_idx = idx;
        }
        if insert_at <= self.launch_staging_smem_bytes.len() {
            self.launch_staging_smem_bytes.insert(insert_at, 0);
        }
        if insert_at <= self.launch_smem_bytes.len() {
            self.launch_smem_bytes.insert(insert_at, 0);
        }
        if !self.launch_local_layouts.is_empty() && insert_at <= self.launch_local_layouts.len() {
            self.launch_local_layouts
                .insert(insert_at, LaunchLocalSmemLayout::default());
        }
        if !self.launch_fences.is_empty() && insert_at <= self.launch_fences.len() {
            self.launch_fences.insert(insert_at, Vec::new());
        }
        for alloc in self.allocations.values_mut() {
            if alloc.producer_launch > after_launch_idx {
                alloc.producer_launch += 1;
            }
        }
    }

    /// Explicitly linked [`TensorId`] for a [`ScratchValueKey`], if any.
    pub fn tensor_for_key(&self, key: ScratchValueKey) -> Option<TensorId> {
        match key {
            ScratchValueKey::Tensor(tid) => Some(tid),
            ScratchValueKey::Ssa(val) => self.val_tensors.get(&val).copied(),
        }
    }

    /// Explicitly linked [`TensorId`] for an intermediate SSA [`ValId`], if any.
    pub fn tensor_for_val(&self, val: ValId) -> Option<TensorId> {
        self.val_tensors.get(&val).copied()
    }

    /// Explicitly linked SSA [`ValId`] for a [`TensorId`], if any (deterministic
    /// smallest `ValId` when multiple SSA values share one backing tensor).
    pub fn val_for_tensor(&self, tid: TensorId) -> Option<ValId> {
        self.val_tensors
            .iter()
            .filter_map(|(&val, &t)| (t == tid).then_some(val))
            .min_by_key(|v| v.0)
    }

    /// Allocation for a [`TensorId`] (either directly keyed as
    /// [`ScratchValueKey::Tensor`] or linked via [`Self::val_tensors`]).
    pub fn allocation_for_tensor(&self, tid: TensorId) -> Option<&ValScratchAllocation> {
        self.allocations
            .get(&ScratchValueKey::Tensor(tid))
            .or_else(|| {
                self.val_for_tensor(tid)
                    .and_then(|val| self.allocations.get(&ScratchValueKey::Ssa(val)))
            })
    }

    /// Required MMA / tile staging SMEM bytes reserved for `launch_idx`.
    pub fn staging_smem_bytes(&self, launch_idx: usize) -> u32 {
        self.launch_staging_smem_bytes
            .get(launch_idx)
            .copied()
            .unwrap_or(0)
    }

    /// Peak packed CTA shared scratch bytes for `launch_idx`.
    pub fn scratch_smem_bytes(&self, launch_idx: usize) -> u32 {
        self.launch_smem_bytes
            .get(launch_idx)
            .copied()
            .unwrap_or(0)
    }

    /// Combined staging + shared scratch SMEM bytes for `launch_idx`.
    pub fn total_launch_smem_bytes(&self, launch_idx: usize) -> u32 {
        self.staging_smem_bytes(launch_idx)
            .saturating_add(self.scratch_smem_bytes(launch_idx))
    }
}

/// Derive physical replication scope (`Invocation | Cta (Workgroup) | Lane`)
/// strictly from whole-program [`seismic_loop_ir::analysis::LogicalValDep`] and
/// the selected [`crate::LogicalParticipantMap`] (S3.1, Astra `mn79u8`).
///
/// Zero caller-supplied closures, and unseen `ValId`s fail closed via
/// `LogicalDepMap::val_dep_or_opaque` (`opaque_divergent = true` -> `Lane`).
pub fn derive_physical_scope(
    dep: &seismic_loop_ir::analysis::LogicalValDep,
    logical_deps: &seismic_loop_ir::analysis::LogicalDepMap,
    participants: Option<&crate::LogicalParticipantMap>,
) -> ValueReplicationScope {
    if dep.opaque_divergent {
        return ValueReplicationScope::Lane;
    }
    let join_scope = |a: ValueReplicationScope, b: ValueReplicationScope| match (a, b) {
        (ValueReplicationScope::Lane, _) | (_, ValueReplicationScope::Lane) => {
            ValueReplicationScope::Lane
        }
        (ValueReplicationScope::Cta, _) | (_, ValueReplicationScope::Cta) => {
            ValueReplicationScope::Cta
        }
        (ValueReplicationScope::Invocation, ValueReplicationScope::Invocation) => {
            ValueReplicationScope::Invocation
        }
    };
    let mut scope = ValueReplicationScope::Invocation;
    for &ax in &dep.axes {
        let ax_scope = if let Some(pm) = participants {
            match pm.axes.iter().find(|pa| pa.axis == ax) {
                Some(pa) => match pa.binding {
                    crate::ParticipantBinding::CtaDirect { .. }
                    | crate::ParticipantBinding::CtaLinearized { .. }
                    | crate::ParticipantBinding::CtaTiled { .. }
                    | crate::ParticipantBinding::CtaGridStrided { .. }
                    | crate::ParticipantBinding::SplitPartition { .. } => {
                        ValueReplicationScope::Cta
                    }
                    crate::ParticipantBinding::WarpTiled { .. }
                    | crate::ParticipantBinding::LaneStrided { .. }
                    | crate::ParticipantBinding::ThreadStrided { .. } => {
                        ValueReplicationScope::Lane
                    }
                    crate::ParticipantBinding::SequentialTiled { .. }
                    | crate::ParticipantBinding::SequentialExact => {
                        ValueReplicationScope::Invocation
                    }
                },
                None if logical_deps.parallel_axes().contains(&ax) => ValueReplicationScope::Lane,
                None => ValueReplicationScope::Invocation,
            }
        } else if logical_deps.parallel_axes().contains(&ax) {
            ValueReplicationScope::Lane
        } else {
            ValueReplicationScope::Invocation
        };
        scope = join_scope(scope, ax_scope);
        if scope == ValueReplicationScope::Lane {
            break;
        }
    }
    scope
}

// ---- Single-Owner Program-Wide Scratch Workspace Packing ----

/// Allocation for a single intra-stage or non-DAG [`TensorRole::Scratch`]
/// tensor packed into the unified workspace by `seismic-schedule::scratch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorScratchAllocation {
    pub tensor: TensorId,
    /// Sole program-wide launch touching this scratch, if proven. A workspace
    /// slot can also carry values across launches, regardless of privatization.
    pub exclusive_launch: Option<usize>,
    pub byte_offset: SymExpr,
    pub slice_bytes: SymExpr,
    pub total_bytes: SymExpr,
    pub privatization: ScratchPrivatizationMode,
}

/// Per-launch workspace arena base and CTA privatization envelope derived by
/// `seismic-schedule::scratch` for one launch of a [`DagScratchPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchWorkspaceLayoutSpec {
    pub plan_index: usize,
    pub local_launch_idx: usize,
    pub global_arena_base: SymExpr,
    pub cta_privatization: Option<([SymExpr; 3], SymExpr)>,
    /// Repacked plan-relative byte offsets for surviving `DagScratchPlan`
    /// global slots whenever `PerAxis` promotion or mixed `Invocation`/`Cta`
    /// zoning repacks the plan's arena. Empty when original `DagScratchPlan`
    /// offsets are used verbatim.
    pub slot_byte_offsets: HashMap<ScratchValueKey, SymExpr>,
}

/// Error returned by [`plan_program_scratch_workspace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramScratchWorkspaceError {
    /// A launch with CTA-private global scratch uses [`DispatchGrid::Indirect`]
    /// without a valid positive upper-bound envelope in `max_grid`.
    UnboundedIndirectCtaScratch {
        launch_idx: usize,
        command_tensor: TensorId,
        producer_step: StepNodeId,
        detail: String,
    },
    /// A `DagScratchPlan` launch index has no corresponding [`ScheduledKernel`].
    MissingScheduledKernel {
        launch_idx: usize,
        detail: String,
    },
    /// An enclosing parallel loop cannot be mapped to a checked zero-based
    /// scratch slice ordinal (e.g. non-positive `step <= 0` or duplicate/missing
    /// loop axis).
    InvalidParallelAxis {
        axis: AxisId,
        detail: String,
    },
}

impl fmt::Display for ProgramScratchWorkspaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnboundedIndirectCtaScratch { detail, .. }
            | Self::MissingScheduledKernel { detail, .. }
            | Self::InvalidParallelAxis { detail, .. } => f.write_str(detail),
        }
    }
}

impl std::error::Error for ProgramScratchWorkspaceError {}

/// An intra-stage `TensorRole::Scratch` tensor promoted into CTA-local shared
/// memory (`dag_scratch_smem`) for a single launch `launch_idx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntraStageSharedAllocation {
    /// Launch index in `StepGraph` owning this CTA-local SMEM slot.
    pub launch_idx: usize,
    /// Scratch tensor backed by `shared_slot` within `launch_idx`.
    pub tensor: TensorId,
    /// Byte offset + length inside `dag_scratch_smem` (disjoint from any
    /// `DagScratchPlan` shared slots and staging SMEM in `launch_idx`).
    pub shared_slot: SharedSlot,
    /// When `true`, stores also write through to the tensor's Global
    /// `intra_stage_allocations` slot (so downstream launches can read it),
    /// while intra-launch loads read directly from SMEM.
    pub write_through_global: bool,
    /// Number of leading tensor dimensions indexed exclusively by distinct
    /// `CtaDirect`/`CtaLinearized` axes of `launch_idx` (stripped when computing
    /// CTA-local SMEM offsets, retained for any write-through global store).
    pub cta_direct_prefix_dims: usize,
}

/// Complete, single-owner program-wide global scratch workspace plan produced
/// by [`plan_program_scratch_workspace`] covering **100%** of
/// `TensorRole::Scratch` tensors (both inter-stage `DagScratchPlan` Zone 0/1
/// slots AND intra-stage loop-local scratch tensors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramScratchWorkspacePlan {
    /// Scratch tensors promoted off DRAM (`Registers` / `Shared` only).
    pub promoted_tensors: HashSet<TensorId>,
    /// Scratch tensors backed by a `DagScratchPlan` global slot (Zone 0 static
    /// or Zone 1 symbolic).
    pub dag_global_tensors: HashSet<TensorId>,
    /// Intra-stage or non-DAG `TensorRole::Scratch` tensors packed into the
    /// unified workspace arena with resolved [`ScratchPrivatizationMode`].
    pub intra_stage_allocations: Vec<TensorScratchAllocation>,
    /// Intra-stage `TensorRole::Scratch` tensors promoted to CTA-local SMEM
    /// (`dag_scratch_smem`) within their owning launch (zero Global traffic for
    /// single-launch CTA-private scratch, and SMEM staging/write-through for
    /// Split-KV `Partial`/`Merge` state).
    pub intra_stage_shared_allocations: Vec<IntraStageSharedAllocation>,
    /// Per-launch `DagScratchPlan` arena bases and CTA privatization specs.
    pub launch_specs: Vec<LaunchWorkspaceLayoutSpec>,
    /// Whether any global workspace buffer is required.
    pub workspace_allocated: bool,
    /// Total unified workspace size in bytes (Zone 0 + Zone 1 + intra-stage).
    pub total_workspace_bytes: SymExpr,
}

/// Returns `true` if `target` is accessed at least once in `block` and every
/// `Load`, `Store`, and `Atomic` to `target` indexes `target` with
/// `PureExpr::Axis(axis)` at the same index position `pos`.
///
/// When `true`, distinct iterations of `axis` already address strictly disjoint
/// slices of `target`, so `target` must NOT be replicated per CTA along `axis`.
fn tensor_accesses_disjoint_along_axis(block: &Block, target: TensorId, axis: AxisId) -> bool {
    fn walk(
        block: &Block,
        target: TensorId,
        axis: AxisId,
        axis_pos: &mut Option<usize>,
    ) -> bool {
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
                } if *tensor == target => {
                    let Some(pos) = indices
                        .iter()
                        .position(|ix| matches!(ix, PureExpr::Axis(a) if *a == axis))
                    else {
                        return false;
                    };
                    if let Some(prev) = *axis_pos {
                        if prev != pos {
                            return false;
                        }
                    } else {
                        *axis_pos = Some(pos);
                    }
                }
                Stmt::Repack { src, dst, .. } if *src == target || *dst == target => {
                    return false;
                }
                Stmt::For { body, .. } => {
                    if !walk(body, target, axis, axis_pos) {
                        return false;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if !walk(cond_block, target, axis, axis_pos)
                        || !walk(body, target, axis, axis_pos)
                    {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !walk(then_block, target, axis, axis_pos)
                        || !walk(else_block, target, axis, axis_pos)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
    let mut axis_pos = None;
    walk(block, target, axis, &mut axis_pos) && axis_pos.is_some()
}

// Launch fission gives each executable shell a distinct statement ID.
// Its logical participants still share a single scratch coordinate across
// every projection, even when producer and consumer grids differ.
type ParallelLoopIndex = HashMap<(ControlScopeId, AxisId), (ControlScopeId, WorkDomainId, usize)>;

fn collect_parallel_loops_in_block(
    block: &Block,
    domain_kinds: &HashMap<WorkDomainId, WorkDomainKind>,
    index: &mut ParallelLoopIndex,
    out: &mut Vec<(ControlScopeId, ParallelAxisOrdinal)>,
) -> Result<(), ProgramScratchWorkspaceError> {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For {
                domain,
                axis,
                start,
                end,
                step,
                parallel,
                body,
                ..
            } => {
                let is_par =
                    *parallel || domain_kinds.get(domain) == Some(&WorkDomainKind::Parallel);
                if is_par {
                    let ordinal = ParallelAxisOrdinal::from_loop(
                        *axis,
                        start.clone(),
                        end.clone(),
                        step.clone(),
                    )
                    .map_err(|detail| ProgramScratchWorkspaceError::InvalidParallelAxis {
                        axis: *axis,
                        detail,
                    })?;
                    let (parent, owner, position) = *index.entry((body.scope, *axis))
                        .or_insert((block.scope, *domain, out.len()));
                    if position == out.len() {
                        out.push((body.scope, ordinal));
                    } else if parent != block.scope || owner != *domain || out[position].1 != ordinal {
                        return Err(ProgramScratchWorkspaceError::InvalidParallelAxis {
                            axis: *axis,
                            detail: format!("inconsistent projections of parallel axis {axis:?} in {:?}", body.scope),
                        });
                    }
                }
                collect_parallel_loops_in_block(body, domain_kinds, index, out)?;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_parallel_loops_in_block(then_block, domain_kinds, index, out)?;
                collect_parallel_loops_in_block(else_block, domain_kinds, index, out)?;
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_parallel_loops_in_block(cond_block, domain_kinds, index, out)?;
                collect_parallel_loops_in_block(body, domain_kinds, index, out)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Returns `Some(used_cta_dims)` iff every enclosing parallel axis in
/// `enclosing_axes` is structurally proven to map 1:1 to a CTA grid coordinate
/// (`AxisBinding::CtaDirect`, `AxisBinding::CtaLinearized`, or
/// `AxisBinding::CtaGridStrided`) in `kernel.coordinate_map()`, guaranteeing
/// zero intra-CTA concurrency across those axes.
fn enclosing_axes_cta_dims(
    kernel: &ScheduledKernel,
    enclosing_axes: &[ParallelAxisOrdinal],
) -> Option<HashSet<crate::GpuAxisDim>> {
    let mut used_direct_dims = HashSet::with_capacity(enclosing_axes.len());
    let mut used_linearized_dims = HashSet::with_capacity(enclosing_axes.len());
    let mut used_linearized_axes = HashSet::with_capacity(enclosing_axes.len());
    let ok = enclosing_axes.iter().all(|ord| {
        kernel
            .coordinate_map()
            .bindings
            .iter()
            .find(|(axis, _)| *axis == ord.axis)
            .is_some_and(|(_, binding)| match binding {
                AxisBinding::CtaDirect { dim, .. } => {
                    !used_linearized_dims.contains(dim) && used_direct_dims.insert(*dim)
                }
                AxisBinding::CtaLinearized { dim, .. }
                | AxisBinding::CtaGridStrided { dim, .. } => {
                    !used_direct_dims.contains(dim) && {
                        used_linearized_dims.insert(*dim);
                        used_linearized_axes.insert(ord.axis)
                    }
                }
                AxisBinding::CtaTiled { .. }
                | AxisBinding::WarpTiled { .. }
                | AxisBinding::LaneStrided { .. }
                | AxisBinding::ThreadStrided { .. }
                | AxisBinding::SplitPartition { .. }
                | AxisBinding::SequentialTiled { .. }
                | AxisBinding::SequentialExact { .. } => false,
            })
    });
    if !ok {
        return None;
    }
    used_direct_dims.extend(used_linearized_dims);
    Some(used_direct_dims)
}

/// True iff every grid dimension NOT occupied by `used_dims` is statically `1`,
/// ensuring `PerCta { grid }` never over-replicates a scratch slice across grid
/// dimensions along which the tensor is already disjoint.
fn grid_has_only_unit_unused_dims(
    grid: &[SymExpr; 3],
    used_dims: &HashSet<crate::GpuAxisDim>,
) -> bool {
    [
        (0usize, crate::GpuAxisDim::X),
        (1usize, crate::GpuAxisDim::Y),
        (2usize, crate::GpuAxisDim::Z),
    ]
    .iter()
    .all(|&(idx, dim)| used_dims.contains(&dim) || grid[idx].simplify() == SymExpr::Const(1))
}

/// Resolve the enclosing parallel loop axes that require privatization for a
/// `TensorRole::Scratch` tensor `tid` (pruning any axis along which every access
/// to `tid` is already proven disjoint).
fn enclosing_parallel_axes_for_scratch_tensor(
    program: &LoopProgram,
    tid: TensorId,
    scratch_owners: &HashMap<TensorId, ControlScopeId>,
    scope_tree: &ScopeTree,
    parallel_loops: &[(ControlScopeId, ParallelAxisOrdinal)],
) -> Result<Vec<ParallelAxisOrdinal>, ProgramScratchWorkspaceError> {
    let Some(&owner) = scratch_owners.get(&tid) else {
        return Ok(Vec::new());
    };
    let enclosing_axes: Vec<ParallelAxisOrdinal> = parallel_loops
        .iter()
        .filter(|(loop_scope, ord)| {
            scope_tree.is_inside(owner, *loop_scope)
                && !tensor_accesses_disjoint_along_axis(&program.body, tid, ord.axis)
        })
        .map(|(_, ord)| ord.clone())
        .collect();
    let mut seen_axes = HashSet::with_capacity(enclosing_axes.len());
    for ord in &enclosing_axes {
        if !seen_axes.insert(ord.axis) {
            return Err(ProgramScratchWorkspaceError::InvalidParallelAxis {
                axis: ord.axis,
                detail: format!(
                    "duplicate enclosing parallel axis {:?} for scratch tensor {:?}",
                    ord.axis, tid
                ),
            });
        }
    }
    Ok(enclosing_axes)
}

/// Single-owner privatization resolver for a loop-local scratch tensor with
/// `enclosing_axes` touched by global launch indices `touching`:
/// - Touched by `> 1` launch (cross-launch) -> `PerAxis` (indexed by logical
///   source coordinates, identical across launches regardless of per-launch grid).
/// - Touched by a single launch whose coordinate map does NOT prove every
///   enclosing axis is 1:1 `CtaDirect` (e.g., 2D tiled / warp / lane / sequential)
///   -> `PerAxis`.
/// - Touched by a single launch where every enclosing axis is proven `CtaDirect`
///   -> `PerCta` (or `None` for `[1, 1, 1]` grid, or `PerAxis` for unbounded
///   indirect grid).
fn resolve_scratch_privatization_for_touching_launches(
    _tid: TensorId,
    enclosing_axes: &[ParallelAxisOrdinal],
    touching: &[usize],
    kernels: &[&ScheduledKernel],
) -> ScratchPrivatizationMode {
    if enclosing_axes.is_empty() {
        return ScratchPrivatizationMode::None;
    }
    match touching {
        [] => ScratchPrivatizationMode::None,
        [only_idx]
            if kernels
                .get(*only_idx)
                .and_then(|k| enclosing_axes_cta_dims(k, enclosing_axes))
                .is_some() =>
        {
            let used_dims =
                enclosing_axes_cta_dims(kernels[*only_idx], enclosing_axes).expect("checked above");
            match kernels[*only_idx].grid().clone() {
                DispatchGrid::Direct([
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]) => ScratchPrivatizationMode::None,
                DispatchGrid::Direct(grid) => {
                    if grid_has_only_unit_unused_dims(&grid, &used_dims) {
                        ScratchPrivatizationMode::PerCta { grid }
                    } else {
                        ScratchPrivatizationMode::from_parallel_axes(enclosing_axes)
                    }
                }
                DispatchGrid::Indirect { max_grid, .. } => {
                    if sym_grid_has_positive_envelope(&max_grid)
                        && grid_has_only_unit_unused_dims(&max_grid, &used_dims)
                    {
                        ScratchPrivatizationMode::PerCta { grid: max_grid }
                    } else {
                        ScratchPrivatizationMode::from_parallel_axes(enclosing_axes)
                    }
                }
            }
        }
        [p_idx, m_idx]
            if kernels.get(*p_idx).is_some_and(|kp| {
                kp.online_softmax_split().is_some_and(|sp| {
                    sp.role == crate::OnlineSoftmaxSplitRole::Partial
                })
            }) && kernels.get(*m_idx).is_some_and(|km| {
                km.online_softmax_split()
                    .is_some_and(|sm| sm.role == crate::OnlineSoftmaxSplitRole::Merge)
            }) =>
        {
            match kernels[*p_idx].grid().clone() {
                DispatchGrid::Direct(grid) => ScratchPrivatizationMode::PerCta { grid },
                _ => ScratchPrivatizationMode::from_parallel_axes(enclosing_axes),
            }
        }
        _ => ScratchPrivatizationMode::from_parallel_axes(enclosing_axes),
    }
}

/// Plan the complete, single-owner global scratch workspace for `program`
/// across all `plans` and `kernels`.
///
/// Owns **100%** of scratch placement, privatization (`PerCta` / `PerAxis`),
/// symbolic Zone 0 + Zone 1 arena packing, and intra-stage loop-local scratch
/// allocation so downstream `compile_bridge` performs zero independent scratch
/// offset arithmetic or `ScopeTree` discovery.
pub fn plan_program_scratch_workspace(
    program: &LoopProgram,
    plans: &[DagScratchPlan],
    kernels: &[&ScheduledKernel],
    packed_scratch_decls: &[&TensorDecl],
    indirect_command_tensors: &HashSet<TensorId>,
    kernel_refs: &[(HashSet<ValId>, HashSet<TensorId>)],
) -> Result<ProgramScratchWorkspacePlan, ProgramScratchWorkspaceError> {
    plan_program_scratch_workspace_with_smem_cap(
        program,
        plans,
        kernels,
        packed_scratch_decls,
        indirect_command_tensors,
        kernel_refs,
        0,
        false,
    )
}

/// Same as [`plan_program_scratch_workspace`], additionally promoting eligible
/// CTA-private static-size intra-stage `TensorRole::Scratch` tensors (and
/// Split-KV `Partial`/`Merge` online-softmax state) into CTA `__shared__` memory
/// up to `smem_cap_per_cta` bytes per launch.
#[allow(clippy::too_many_arguments)]
pub fn plan_program_scratch_workspace_with_smem_cap(
    program: &LoopProgram,
    plans: &[DagScratchPlan],
    kernels: &[&ScheduledKernel],
    packed_scratch_decls: &[&TensorDecl],
    indirect_command_tensors: &HashSet<TensorId>,
    kernel_refs: &[(HashSet<ValId>, HashSet<TensorId>)],
    smem_cap_per_cta: u32,
    supports_shared_u16: bool,
) -> Result<ProgramScratchWorkspacePlan, ProgramScratchWorkspaceError> {
    let mut launch_specs: Vec<LaunchWorkspaceLayoutSpec> = Vec::with_capacity(kernels.len());
    let mut promoted_tensors: HashSet<TensorId> = HashSet::new();
    let mut dag_global_tensors: HashSet<TensorId> = HashSet::new();
    let mut running_workspace_bytes = SymExpr::Const(0);
    let mut has_any_dag_global = false;

    // Collect scratch tensors that MUST stay in global memory (never promoted
    // into CTA-private SMEM): `Stmt::Atomic` (device/system publication signals
    // and cross-CTA atomics) and `Stmt::Repack` (always lower via `buf_base`).
    let mut global_only_tensors: HashSet<TensorId> = HashSet::new();
    fn collect_global_only_in_block(block: &seismic_loop_ir::Block, out: &mut HashSet<TensorId>) {
        for (_, stmt) in &block.stmts {
            match stmt {
                seismic_loop_ir::Stmt::Atomic { tensor, .. } => {
                    out.insert(*tensor);
                }
                seismic_loop_ir::Stmt::Repack { src, dst, .. } => {
                    out.insert(*src);
                    out.insert(*dst);
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    collect_global_only_in_block(body, out);
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_global_only_in_block(cond_block, out);
                    collect_global_only_in_block(body, out);
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_global_only_in_block(then_block, out);
                    collect_global_only_in_block(else_block, out);
                }
                _ => {}
            }
        }
    }
    collect_global_only_in_block(&program.body, &mut global_only_tensors);
    for k in kernels {
        for node in &k.graph().nodes {
            if let crate::ScheduledNodeKind::ControlOrScalar { block } = &node.kind {
                collect_global_only_in_block(block, &mut global_only_tensors);
            }
        }
    }

    // Collect enclosing parallel loops once when any `TensorRole::Scratch` tensor
    // exists in `program` or `packed_scratch_decls`, so both cross-launch
    // `DagScratchPlan` global slots and intra-stage scratch allocations share the
    // exact same single-owner privatization analysis.
    let has_any_scratch_decl = !packed_scratch_decls.is_empty()
        || program
            .tensors
            .iter()
            .any(|d| d.role == TensorRole::Scratch && !indirect_command_tensors.contains(&d.id));
    let mut scratch_owners: HashMap<TensorId, ControlScopeId> = HashMap::new();
    let mut scope_tree: Option<ScopeTree> = None;
    let mut parallel_loops: Vec<(ControlScopeId, ParallelAxisOrdinal)> = Vec::new();
    if has_any_scratch_decl {
        scratch_owners = program.scratch_owner_scopes();
        scope_tree = Some(ScopeTree::build(&program.body));
        let domain_kinds: HashMap<WorkDomainId, WorkDomainKind> = program
            .work_domains
            .iter()
            .map(|wd| (wd.id, wd.kind))
            .collect();
        collect_parallel_loops_in_block(
            &program.body, &domain_kinds, &mut ParallelLoopIndex::new(), &mut parallel_loops,
        )?;
    }

    // Pre-pass across all `DagScratchPlan`s: identify any `TensorRole::Scratch`
    // tensor backed by a `GlobalSlot` that is owned inside enclosing parallel loop
    // axes and either crosses launches (`> 1` touching launch) OR whose single
    // touching launch does not prove all enclosing axes are 1:1 `CtaDirect`.
    // Those slots MUST use logical-coordinate `PerAxis` privatization (identical
    // across all launches regardless of per-launch grid) rather than per-launch
    // `cta_privatization`.
    let mut per_axis_dag_priv: HashMap<TensorId, ScratchPrivatizationMode> = HashMap::new();
    if let Some(ref stree) = scope_tree {
        let mut dag_tensor_launches: HashMap<TensorId, Vec<usize>> = HashMap::new();
        let mut dag_global_scratch_tids: Vec<TensorId> = Vec::new();
        let mut seen_dag_tids: HashSet<TensorId> = HashSet::new();
        let mut pre_cursor = 0usize;
        for plan in plans {
            let plan_launches = plan.group_boundaries.len();
            for (&key, alloc) in &plan.allocations {
                let Some(gslot) = alloc.external_slot.as_ref().filter(|s| s.is_non_empty()) else {
                    continue;
                };
                let _ = gslot;
                let Some(tid) = plan.tensor_for_key(key) else {
                    continue;
                };
                if indirect_command_tensors.contains(&tid) {
                    continue;
                }
                if !program
                    .tensors
                    .iter()
                    .any(|d| d.id == tid && d.role == TensorRole::Scratch)
                {
                    continue;
                }
                if seen_dag_tids.insert(tid) {
                    dag_global_scratch_tids.push(tid);
                }
                let entry = dag_tensor_launches.entry(tid).or_default();
                for local_idx in 0..plan_launches {
                    let k_idx = pre_cursor + local_idx;
                    let boundary = plan.boundary(local_idx);
                    let touched = alloc.producer_launch == local_idx
                        || boundary.is_some_and(|b| {
                            b.live_ins.contains(&key)
                                || b.live_outs.contains(&key)
                                || b.internal_vals.contains(&key)
                        })
                        || kernel_refs.get(k_idx).is_some_and(|(vals, tensors)| {
                            matches!(key, ScratchValueKey::Ssa(v) if vals.contains(&v))
                                || tensors.contains(&tid)
                        });
                    if touched {
                        entry.push(k_idx);
                    }
                }
            }
            pre_cursor += plan_launches;
        }
        // Also union any launch referencing `tid` in `kernel_refs` outside its plan.
        for (k_idx, (_, tensors)) in kernel_refs.iter().enumerate() {
            for &tid in tensors {
                if seen_dag_tids.contains(&tid) {
                    dag_tensor_launches.entry(tid).or_default().push(k_idx);
                }
            }
        }
        dag_global_scratch_tids.sort_unstable();
        for tid in dag_global_scratch_tids {
            let enclosing_axes = enclosing_parallel_axes_for_scratch_tensor(
                program,
                tid,
                &scratch_owners,
                stree,
                &parallel_loops,
            )?;
            if enclosing_axes.is_empty() {
                continue;
            }
            let touching = dag_tensor_launches.entry(tid).or_default();
            touching.sort_unstable();
            touching.dedup();
            let priv_mode = resolve_scratch_privatization_for_touching_launches(
                tid,
                &enclosing_axes,
                touching,
                kernels,
            );
            if matches!(priv_mode, ScratchPrivatizationMode::PerAxis { .. }) {
                per_axis_dag_priv.insert(tid, priv_mode);
            }
        }
    }

    let mut launch_cursor = 0usize;

    for (plan_index, plan) in plans.iter().enumerate() {
        let plan_launches = plan.group_boundaries.len();
        let is_per_axis_promoted = |key: ScratchValueKey| -> bool {
            plan.tensor_for_key(key)
                .is_some_and(|tid| per_axis_dag_priv.contains_key(&tid))
        };

        let mut has_non_per_axis_global_slots = false;
        let mut has_per_axis_promoted_slots = false;
        for (&key, alloc) in &plan.allocations {
            if alloc
                .external_slot
                .as_ref()
                .is_some_and(GlobalSlot::is_non_empty)
            {
                if is_per_axis_promoted(key) {
                    has_per_axis_promoted_slots = true;
                } else {
                    has_non_per_axis_global_slots = true;
                }
            }
        }

        let plan_raw_bytes = if matches!(plan.total_workspace_bytes, SymExpr::Const(0))
            && plan.total_global_workspace_bytes > 0
        {
            SymExpr::Const(plan.total_global_workspace_bytes as i64)
        } else {
            plan.total_workspace_bytes.clone()
        };
        let plan_has_bytes =
            has_non_per_axis_global_slots && !matches!(plan_raw_bytes, SymExpr::Const(c) if c <= 0);
        let plan_arena_bytes = if plan_has_bytes {
            has_any_dag_global = true;
            sym_align_up(plan_raw_bytes, GLOBAL_WORKSPACE_ALIGN)
        } else {
            SymExpr::Const(0)
        };

        let plan_arena_base = if plan_has_bytes {
            let aligned = sym_align_up(running_workspace_bytes, GLOBAL_WORKSPACE_ALIGN);
            running_workspace_bytes = aligned.clone();
            aligned
        } else {
            running_workspace_bytes.clone()
        };

        for (&key, alloc) in &plan.allocations {
            let Some(tid) = plan.tensor_for_key(key) else {
                continue;
            };
            if indirect_command_tensors.contains(&tid) {
                continue;
            }
            if program
                .tensors
                .iter()
                .find(|d| d.id == tid)
                .is_some_and(|d| d.role != TensorRole::Scratch)
            {
                continue;
            }
            match &alloc.external_slot {
                None => {
                    // Only mark `tid` as region-wide promoted when no launch
                    // outside this `DagScratchPlan`'s launch span references it
                    // and it is not a global-only Atomic/Repack tensor.
                    let touched_outside_plan =
                        kernel_refs.iter().enumerate().any(|(k_idx, (_, tensors))| {
                            !(launch_cursor..launch_cursor + plan_launches).contains(&k_idx)
                                && tensors.contains(&tid)
                        });
                    if !touched_outside_plan && !global_only_tensors.contains(&tid) {
                        promoted_tensors.insert(tid);
                    }
                }
                Some(gslot) if gslot.is_non_empty() => {
                    // PerAxis-promoted scratch tensors are packed with exact
                    // logical-coordinate `PerAxis` privatization below instead
                    // of per-launch `cta_privatization`.
                    if !per_axis_dag_priv.contains_key(&tid) {
                        dag_global_tensors.insert(tid);
                    }
                }
                Some(_) => {}
            }
        }

        // Partition surviving (non-PerAxis-promoted) global slots into:
        // - `fixed_allocs`: Invocation-scoped or already-PerAxis slots (not
        //   multiplied by `max_cta_replicas`).
        // - `cta_allocs`: CTA-scoped slots replicated per CTA.
        let mut fixed_allocs: Vec<&ValScratchAllocation> = Vec::new();
        let mut cta_allocs: Vec<&ValScratchAllocation> = Vec::new();
        for alloc in plan.allocations.values() {
            let Some(gslot) = alloc.external_slot.as_ref().filter(|s| s.is_non_empty()) else {
                continue;
            };
            if is_per_axis_promoted(alloc.key) {
                continue;
            }
            match alloc.footprint.scope() {
                ValueReplicationScope::Invocation => fixed_allocs.push(alloc),
                ValueReplicationScope::Cta => {
                    if matches!(gslot.privatization, ScratchPrivatizationMode::PerAxis { .. }) {
                        fixed_allocs.push(alloc);
                    } else {
                        cta_allocs.push(alloc);
                    }
                }
                ValueReplicationScope::Lane => {
                    if matches!(gslot.privatization, ScratchPrivatizationMode::PerAxis { .. }) {
                        fixed_allocs.push(alloc);
                    }
                }
            }
        }
        fixed_allocs.sort_unstable_by_key(|a| a.key);
        cta_allocs.sort_unstable_by_key(|a| a.key);

        let needs_repack = has_per_axis_promoted_slots || !fixed_allocs.is_empty();
        let mut slot_byte_offsets: HashMap<ScratchValueKey, SymExpr> = HashMap::new();
        let (inv_zone_bytes, cta_zone_stride) = if !needs_repack {
            // Pure CTA-only plan with zero PerAxis promotions: preserve
            // `plan_dag_scratch`'s interference-colored offsets verbatim.
            (SymExpr::Const(0), plan_arena_bytes.clone())
        } else {
            // Repack surviving slots tightly from offset 0 while preserving
            // `plan_dag_scratch`'s interference-graph colors within each zone so
            // disjoint ordered lifetimes still reuse 1 colored slot instead of
            // expanding to `k` separate slots:
            //   [0 .. inv_zone_bytes)                                  : fixed slots
            //   [inv_zone_bytes + c * cta_zone_stride .. +stride)      : CTA `c` slots
            fn repack_colored_zone(
                allocs: &[&ValScratchAllocation],
                base_offset: SymExpr,
                size_of: impl Fn(&GlobalSlot) -> SymExpr,
                slot_byte_offsets: &mut HashMap<ScratchValueKey, SymExpr>,
            ) -> SymExpr {
                let mut color_order: Vec<(ValueReplicationScope, SymExpr)> = Vec::new();
                let mut color_members: HashMap<
                    (ValueReplicationScope, SymExpr),
                    Vec<&ValScratchAllocation>,
                > = HashMap::new();
                for &alloc in allocs {
                    let Some(gslot) = &alloc.external_slot else {
                        continue;
                    };
                    let color = (alloc.footprint.scope(), gslot.byte_offset.clone());
                    let entry = color_members.entry(color.clone()).or_insert_with(|| {
                        color_order.push(color);
                        Vec::new()
                    });
                    entry.push(alloc);
                }
                let mut cursor = SymExpr::Const(0);
                for color in color_order {
                    let members = &color_members[&color];
                    let slot_off = sym_add(base_offset.clone(), cursor.clone());
                    let mut color_width: Option<SymExpr> = None;
                    for &alloc in members {
                        let gslot = alloc.external_slot.as_ref().expect("external_slot checked");
                        slot_byte_offsets.insert(alloc.key, slot_off.clone());
                        let aligned = sym_align_up(size_of(gslot), GLOBAL_WORKSPACE_ALIGN);
                        color_width = Some(match color_width {
                            Some(prev) => sym_max(prev, aligned),
                            None => aligned,
                        });
                    }
                    if let Some(width) = color_width {
                        cursor = sym_add(cursor, width);
                    }
                }
                sym_align_up(cursor, GLOBAL_WORKSPACE_ALIGN)
            }

            let inv_bytes = repack_colored_zone(
                &fixed_allocs,
                SymExpr::Const(0),
                |gslot| gslot.total_bytes.clone(),
                &mut slot_byte_offsets,
            );
            let cta_stride = repack_colored_zone(
                &cta_allocs,
                inv_bytes.clone(),
                |gslot| gslot.slice_bytes.clone(),
                &mut slot_byte_offsets,
            );
            (inv_bytes, cta_stride)
        };

        let mut max_cta_replicas: Option<SymExpr> = None;

        for local_idx in 0..plan_launches {
            let k_idx = launch_cursor + local_idx;
            let boundary = plan.boundary(local_idx);
            let mut touches_cta_global_slot = false;
            if plan_has_bytes {
                for alloc in plan.allocations.values() {
                    let Some(gslot) = alloc.external_slot.as_ref().filter(|s| s.is_non_empty())
                    else {
                        continue;
                    };
                    if is_per_axis_promoted(alloc.key) {
                        continue;
                    }
                    let touched_by_launch = alloc.producer_launch == local_idx
                        || boundary.is_some_and(|b| {
                            b.live_ins.contains(&alloc.key)
                                || b.live_outs.contains(&alloc.key)
                                || b.internal_vals.contains(&alloc.key)
                        })
                        || kernel_refs.get(k_idx).is_some_and(|(vals, tensors)| {
                            matches!(alloc.key, ScratchValueKey::Ssa(v) if vals.contains(&v))
                                || plan
                                    .tensor_for_key(alloc.key)
                                    .is_some_and(|tid| tensors.contains(&tid))
                        });
                    if !touched_by_launch {
                        continue;
                    }
                    match alloc.footprint.scope() {
                        ValueReplicationScope::Invocation => {}
                        ValueReplicationScope::Cta => {
                            if !matches!(
                                gslot.privatization,
                                ScratchPrivatizationMode::PerAxis { .. }
                            ) {
                                touches_cta_global_slot = true;
                            }
                        }
                        ValueReplicationScope::Lane => {
                            if !matches!(
                                gslot.privatization,
                                ScratchPrivatizationMode::PerAxis { .. }
                            ) {
                                return Err(ProgramScratchWorkspaceError::InvalidParallelAxis {
                                    axis: AxisId(0),
                                    detail: format!(
                                        "launch {k_idx} places ValueReplicationScope::Lane value {:?} in Global workspace without per-lane privatization (privatization={:?})",
                                        alloc.key, gslot.privatization
                                    ),
                                });
                            }
                        }
                    }
                }
            }

            let cta_priv = if touches_cta_global_slot {
                match kernels.get(k_idx).map(|k| k.grid().clone()) {
                    Some(DispatchGrid::Direct(grid)) => {
                        let replicas = sym_grid_cta_count(&grid);
                        max_cta_replicas = Some(match max_cta_replicas {
                            None => replicas,
                            Some(cur) => sym_max(cur, replicas),
                        });
                        Some((grid, cta_zone_stride.clone()))
                    }
                    Some(DispatchGrid::Indirect {
                        command_tensor,
                        producer_step,
                        max_grid,
                    }) => {
                        if !sym_grid_has_positive_envelope(&max_grid) {
                            return Err(ProgramScratchWorkspaceError::UnboundedIndirectCtaScratch {
                                launch_idx: k_idx,
                                command_tensor,
                                producer_step,
                                detail: format!(
                                    "launch {k_idx} uses CTA-private global scratch ({plan_arena_bytes:?} B/CTA) with DispatchGrid::Indirect without a valid positive max_grid upper-bound envelope"
                                ),
                            });
                        }
                        let replicas = sym_grid_cta_count(&max_grid);
                        max_cta_replicas = Some(match max_cta_replicas {
                            None => replicas,
                            Some(cur) => sym_max(cur, replicas),
                        });
                        Some((max_grid, cta_zone_stride.clone()))
                    }
                    None => {
                        return Err(ProgramScratchWorkspaceError::MissingScheduledKernel {
                            launch_idx: k_idx,
                            detail: format!(
                                "missing ScheduledKernel for launch {k_idx} with CTA-private global scratch"
                            ),
                        });
                    }
                }
            } else {
                None
            };

            launch_specs.push(LaunchWorkspaceLayoutSpec {
                plan_index,
                local_launch_idx: local_idx,
                global_arena_base: plan_arena_base.clone(),
                cta_privatization: cta_priv,
                slot_byte_offsets: slot_byte_offsets.clone(),
            });
        }

        if plan_has_bytes {
            let plan_total_bytes = if !needs_repack {
                match max_cta_replicas {
                    Some(replicas) => sym_mul(replicas, cta_zone_stride),
                    None => cta_zone_stride,
                }
            } else if cta_allocs.is_empty() {
                inv_zone_bytes
            } else {
                match max_cta_replicas {
                    Some(replicas) => sym_add(inv_zone_bytes, sym_mul(replicas, cta_zone_stride)),
                    None => sym_add(inv_zone_bytes, cta_zone_stride),
                }
            };
            running_workspace_bytes = sym_add(running_workspace_bytes, plan_total_bytes);
        }
        launch_cursor += plan_launches;
    }

    // Pack any remaining `TensorRole::Scratch` tensors — both intra-stage-only
    // scratch tensors AND cross-launch / non-CTA-only `DagScratchPlan` global
    // slots promoted to logical-coordinate `PerAxis` privatization — under the
    // exact same single owner.
    let mut remaining_decls: Vec<&TensorDecl> = packed_scratch_decls
        .iter()
        .copied()
        .filter(|decl| {
            !promoted_tensors.contains(&decl.id) && !dag_global_tensors.contains(&decl.id)
        })
        .collect();
    if !per_axis_dag_priv.is_empty() {
        let already_included: HashSet<TensorId> = remaining_decls.iter().map(|d| d.id).collect();
        let mut extra_per_axis: Vec<&TensorDecl> = program
            .tensors
            .iter()
            .filter(|decl| {
                per_axis_dag_priv.contains_key(&decl.id) && !already_included.contains(&decl.id)
            })
            .collect();
        extra_per_axis.sort_unstable_by_key(|d| d.id);
        remaining_decls.extend(extra_per_axis);
    }

    let mut intra_stage_allocations: Vec<TensorScratchAllocation> =
        Vec::with_capacity(remaining_decls.len());
    let mut intra_stage_shared_allocations: Vec<IntraStageSharedAllocation> = Vec::new();

    // Per-launch CTA SMEM tracking for intra-stage SMEM promotion.
    let mut launch_used_smem: Vec<u32> = vec![0; kernels.len()];
    let mut launch_scratch_smem_cursor: Vec<u32> = vec![0; kernels.len()];
    let mut launch_smem_eligible: Vec<bool> = vec![false; kernels.len()];
    if smem_cap_per_cta > 0 {
        for (l_idx, k) in kernels.iter().enumerate() {
            let has_direct_global_node = k.graph().nodes.iter().any(|n| {
                matches!(
                    n.kind,
                    crate::ScheduledNodeKind::Contract { .. }
                        | crate::ScheduledNodeKind::ChunkedWy { .. }
                        | crate::ScheduledNodeKind::MatrixChunkedWy { .. }
                        | crate::ScheduledNodeKind::PreQuantizeActI8 { .. }
                )
            });
            // A failed lane can exit before a later shared-memory reuse barrier,
            // direct-global node lowerings (Contract/WY/PreQuantize) resolve
            // operands via `buf_base` rather than `intra_stage_shared_slot_for_tensor`,
            // and scheduled alternatives already committed their exact CTA SMEM,
            // workgroup traffic, and barrier counts in `PhysicalCandidateSpec`
            // (except Split-KV `online_softmax_split`, whose Case 2 SMEM state is
            // explicitly priced in `reduce_attention.rs`). Never inject unpriced
            // SMEM behind `PlanBuilder`'s back.
            let scheduler_committed_smem =
                k.is_resolved_from_alternative() && k.online_softmax_split().is_none();
            launch_smem_eligible[l_idx] = !has_direct_global_node
                && !scheduler_committed_smem
                && !k.has_checks()
                && k.block()[0] > 1;
            let mut dag_staging = 0u32;
            let mut dag_scratch = 0u32;
            if let Some(spec) = launch_specs.get(l_idx) {
                if let Some(plan) = plans.get(spec.plan_index) {
                    dag_staging = plan.staging_smem_bytes(spec.local_launch_idx);
                    dag_scratch = plan.scratch_smem_bytes(spec.local_launch_idx);
                }
            }
            let budget_smem = if let Some(layout) = k.local_layout() {
                let already_dag_scratch = layout
                    .allocations
                    .iter()
                    .find(|a| a.id == "dag_scratch_smem")
                    .map_or(0, |a| (a.byte_len + 15) & !15);
                k.budget().smem_bytes.max(layout.total_smem_bytes)
                    .saturating_sub(already_dag_scratch).next_multiple_of(16)
            } else {
                k.budget().smem_bytes
            };
            let aligned_dag_scratch = (dag_scratch + 15) & !15;
            launch_scratch_smem_cursor[l_idx] = aligned_dag_scratch;
            launch_used_smem[l_idx] = dag_staging
                .saturating_add(aligned_dag_scratch)
                .saturating_add(budget_smem);
        }
    }

    let is_single_cta_grid = |grid: &DispatchGrid| -> bool {
        matches!(
            grid,
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
        )
    };

    if !remaining_decls.is_empty() {
        let stree = scope_tree
            .as_ref()
            .expect("scope_tree initialized when remaining_decls is non-empty");

        for decl in remaining_decls {
            let slice_bytes = tensor_decl_slice_bytes(program, decl).map_err(|detail| {
                ProgramScratchWorkspaceError::InvalidParallelAxis {
                    axis: AxisId(0),
                    detail,
                }
            })?;
            let touching: Vec<usize> = if decl.role == TensorRole::Scratch {
                kernel_refs
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, (_, tensors))| {
                        let is_split_state = kernels.get(idx).and_then(|k| k.online_softmax_split()).is_some_and(|sp| {
                            decl.id == sp.m_tensor || decl.id == sp.l_tensor || decl.id == sp.acc_tensor
                        });
                        (tensors.contains(&decl.id) || is_split_state).then_some(idx)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            // DAG-backed and indirect command buffers have consumers beyond
            // the ordinary statement references. Never elide their publication.
            let exclusive_launch = match touching.as_slice() {
                &[idx] if kernel_refs.len() == kernels.len()
                    && !per_axis_dag_priv.contains_key(&decl.id)
                    && !dag_global_tensors.contains(&decl.id)
                    && !indirect_command_tensors.contains(&decl.id)
                    && !global_only_tensors.contains(&decl.id) => Some(idx),
                _ => None,
            };
            let privatization = if let Some(priv_mode) = per_axis_dag_priv.get(&decl.id) {
                priv_mode.clone()
            } else if decl.role == TensorRole::Scratch {
                let enclosing_axes = enclosing_parallel_axes_for_scratch_tensor(
                    program,
                    decl.id,
                    &scratch_owners,
                    stree,
                    &parallel_loops,
                )?;
                resolve_scratch_privatization_for_touching_launches(
                    decl.id,
                    &enclosing_axes,
                    &touching,
                    kernels,
                )
            } else {
                ScratchPrivatizationMode::None
            };

            let dtype_smem_ok = !matches!(
                decl.view.decoded_dtype,
                seismic_lang::types::DType::F16 | seismic_lang::types::DType::BF16
            ) || supports_shared_u16;
            // Single-owner physical CTA shared-memory footprint (`Bool` = 4-byte
            // `u32` slot) for whole-tensor SMEM promotion (Cases 1 and 2).
            let static_bytes_opt =
                static_shared_slice_bytes(program, decl, 0, smem_cap_per_cta);

            // Case 1: Pure single-launch CTA-private static scratch -> promote
            // completely off Global workspace into CTA SMEM.
            //
            // Soundness (EP3):
            // - `PerCta` -> 1 replica per CTA.
            // - `None` on a `[1, 1, 1]` grid -> 1 CTA total.
            // - `PerAxis` where every enclosing parallel axis is either
            //   `CtaDirect` (distinct CTAs have disjoint SMEM) or unbound in
            //   `coordinate_map().bindings` (runs strictly sequentially inside
            //   the CTA because `decl` is not indexed by that axis, so
            //   `block_stores_disjoint_along_axis` forbids thread/warp coop).
            if let Some(l_idx) = exclusive_launch.filter(|_| smem_cap_per_cta > 0 && dtype_smem_ok) {
                let cta_private = match &privatization {
                    ScratchPrivatizationMode::PerCta { .. } => true,
                    ScratchPrivatizationMode::None => is_single_cta_grid(kernels[l_idx].grid()),
                    ScratchPrivatizationMode::PerAxis {
                        axis, extra_axes, ..
                    } => {
                        let bindings = &kernels[l_idx].coordinate_map().bindings;
                        std::iter::once(*axis)
                            .chain(extra_axes.iter().map(|a| a.axis))
                            .all(|ax| {
                                match bindings.iter().find(|(b_ax, _)| *b_ax == ax) {
                                    None => true,
                                    Some((
                                        _,
                                        crate::AxisBinding::CtaDirect { .. }
                                        | crate::AxisBinding::CtaLinearized { .. }
                                        | crate::AxisBinding::CtaGridStrided { .. },
                                    )) => true,
                                    Some(_) => false,
                                }
                            })
                    }
                };
                if cta_private && launch_smem_eligible[l_idx] {
                    if let Some(raw_bytes) = static_bytes_opt {
                        let aligned_bytes = (raw_bytes + 15) & !15;
                        if launch_used_smem[l_idx].saturating_add(aligned_bytes) <= smem_cap_per_cta
                        {
                            let slot = SharedSlot {
                                byte_offset: launch_scratch_smem_cursor[l_idx],
                                byte_len: raw_bytes,
                                aligned_bytes,
                            };
                            launch_scratch_smem_cursor[l_idx] =
                                launch_scratch_smem_cursor[l_idx].saturating_add(aligned_bytes);
                            launch_used_smem[l_idx] =
                                launch_used_smem[l_idx].saturating_add(aligned_bytes);
                            intra_stage_shared_allocations.push(IntraStageSharedAllocation {
                                launch_idx: l_idx,
                                tensor: decl.id,
                                shared_slot: slot,
                                write_through_global: false,
                                cta_direct_prefix_dims: 0,
                            });
                            promoted_tensors.insert(decl.id);
                            continue;
                        }
                    }
                } else if !cta_private
                    && matches!(privatization, ScratchPrivatizationMode::None)
                    && launch_smem_eligible[l_idx]
                    && !kernels[l_idx].graph().nodes.iter().any(|n| {
                        n.outputs.iter().any(|o| {
                            matches!(o.residency, crate::ValueResidency::Global(tid) if tid == decl.id)
                        })
                    })
                {
                    if let Some((prefix_dims, raw_bytes)) = detect_cta_direct_prefix_smem(
                        kernels[l_idx],
                        decl,
                        program,
                        smem_cap_per_cta,
                    ) {
                        let aligned_bytes = (raw_bytes + 15) & !15;
                        if launch_used_smem[l_idx].saturating_add(aligned_bytes) <= smem_cap_per_cta
                        {
                            let slot = SharedSlot {
                                byte_offset: launch_scratch_smem_cursor[l_idx],
                                byte_len: raw_bytes,
                                aligned_bytes,
                            };
                            launch_scratch_smem_cursor[l_idx] =
                                launch_scratch_smem_cursor[l_idx].saturating_add(aligned_bytes);
                            launch_used_smem[l_idx] =
                                launch_used_smem[l_idx].saturating_add(aligned_bytes);
                            intra_stage_shared_allocations.push(IntraStageSharedAllocation {
                                launch_idx: l_idx,
                                tensor: decl.id,
                                shared_slot: slot,
                                write_through_global: false,
                                cta_direct_prefix_dims: prefix_dims,
                            });
                            promoted_tensors.insert(decl.id);
                            continue;
                        }
                    }
                }
            }

            let aligned_base = sym_align_up(running_workspace_bytes, GLOBAL_WORKSPACE_ALIGN);
            running_workspace_bytes = aligned_base.clone();

            let replica_count = privatization.replica_count();
            let total_bytes = sym_mul(slice_bytes.clone(), replica_count);
            running_workspace_bytes = sym_add(running_workspace_bytes, total_bytes.clone());

            intra_stage_allocations.push(TensorScratchAllocation {
                tensor: decl.id,
                exclusive_launch,
                byte_offset: aligned_base,
                slice_bytes,
                total_bytes,
                privatization: privatization.clone(),
            });

            // Case 2: Split-KV `(Partial, Merge)` cross-launch state (`m`, `l`,
            // `acc` staged in SMEM and flushed/merged once; `PerCta` static
            // read-reused intermediates like `qt` write-through cached in SMEM).
            if smem_cap_per_cta > 0
                && dtype_smem_ok
                && decl.role == TensorRole::Scratch
                && touching.len() > 1
            {
                if let Some(raw_bytes) = static_bytes_opt {
                    let aligned_bytes = (raw_bytes + 15) & !15;
                    for &l_idx in &touching {
                        if !launch_smem_eligible[l_idx] {
                            continue;
                        }
                        let Some(split) = kernels[l_idx].online_softmax_split() else {
                            continue;
                        };
                        let is_split_state = decl.id == split.m_tensor
                            || decl.id == split.l_tensor
                            || decl.id == split.acc_tensor;
                        let is_cta_private_priv = match &privatization {
                            ScratchPrivatizationMode::PerCta { .. } => true,
                            ScratchPrivatizationMode::PerAxis {
                                axis, extra_axes, ..
                            } => {
                                let bindings = &kernels[l_idx].coordinate_map().bindings;
                                std::iter::once(*axis)
                                    .chain(extra_axes.iter().map(|a| a.axis))
                                    .all(|ax| {
                                        match bindings.iter().find(|(b_ax, _)| *b_ax == ax) {
                                            None => true,
                                            Some((
                                                _,
                                                crate::AxisBinding::CtaDirect { .. }
                                                | crate::AxisBinding::CtaLinearized { .. },
                                            )) => true,
                                            Some(_) => false,
                                        }
                                    })
                            }
                            ScratchPrivatizationMode::None => false,
                        };
                        let is_partial_write_through =
                            split.role == crate::OnlineSoftmaxSplitRole::Partial
                                && is_cta_private_priv
                                && touching.first() == Some(&l_idx)
                                && !kernels[..l_idx]
                                    .iter()
                                    .any(|prev| kernel_touches_tensor(prev, decl.id))
                                && kernel_writes_tensor_before_any_read(
                                    kernels[l_idx],
                                    decl,
                                    0,
                                    program,
                                );
                        if !is_split_state && !is_partial_write_through {
                            continue;
                        }
                        if launch_used_smem[l_idx].saturating_add(aligned_bytes) <= smem_cap_per_cta
                        {
                            let slot = SharedSlot {
                                byte_offset: launch_scratch_smem_cursor[l_idx],
                                byte_len: raw_bytes,
                                aligned_bytes,
                            };
                            launch_scratch_smem_cursor[l_idx] =
                                launch_scratch_smem_cursor[l_idx].saturating_add(aligned_bytes);
                            launch_used_smem[l_idx] =
                                launch_used_smem[l_idx].saturating_add(aligned_bytes);
                            intra_stage_shared_allocations.push(IntraStageSharedAllocation {
                                launch_idx: l_idx,
                                tensor: decl.id,
                                shared_slot: slot,
                                write_through_global: !is_split_state,
                                cta_direct_prefix_dims: 0,
                            });
                        }
                    }
                }
            }
        }
    }

    // Case 3: Producer-launch CTA-direct prefix SMEM caching for cross-launch
    // `TensorRole::Scratch` tensors (`dag_global_tensors` or multi-touch
    // `intra_stage_allocations`): when the first launch touching `decl` indexes
    // leading dims `0..p` exclusively by distinct `CtaDirect`/`CtaLinearized`
    // axes, has a static trailing slice fitting in `smem_cap_per_cta`, and
    // writes before reading, cache the slice in SMEM with `write_through_global`
    // so intra-launch reads and RMW chains hit SMEM instead of global L2/DRAM.
    if smem_cap_per_cta > 0 {
        let already_shared: HashSet<(usize, TensorId)> = intra_stage_shared_allocations
            .iter()
            .map(|a| (a.launch_idx, a.tensor))
            .collect();
        for decl in &program.tensors {
            if decl.role != TensorRole::Scratch || promoted_tensors.contains(&decl.id) {
                continue;
            }
            let dtype_smem_ok = !matches!(
                decl.view.decoded_dtype,
                seismic_lang::types::DType::F16 | seismic_lang::types::DType::BF16
            ) || supports_shared_u16;
            if !dtype_smem_ok {
                continue;
            }
            let Some(l_idx) = kernel_refs
                .iter()
                .enumerate()
                .find_map(|(idx, (_, tensors))| tensors.contains(&decl.id).then_some(idx))
            else {
                continue;
            };
            if already_shared.contains(&(l_idx, decl.id)) || !launch_smem_eligible[l_idx] {
                continue;
            }
            if let Some((prefix_dims, raw_bytes)) =
                detect_cta_direct_prefix_smem(kernels[l_idx], decl, program, smem_cap_per_cta)
            {
                if !kernel_writes_tensor_before_any_read(
                    kernels[l_idx],
                    decl,
                    prefix_dims,
                    program,
                ) {
                    continue;
                }
                let aligned_bytes = (raw_bytes + 15) & !15;
                if launch_used_smem[l_idx].saturating_add(aligned_bytes) <= smem_cap_per_cta {
                    let slot = SharedSlot {
                        byte_offset: launch_scratch_smem_cursor[l_idx],
                        byte_len: raw_bytes,
                        aligned_bytes,
                    };
                    launch_scratch_smem_cursor[l_idx] =
                        launch_scratch_smem_cursor[l_idx].saturating_add(aligned_bytes);
                    launch_used_smem[l_idx] = launch_used_smem[l_idx].saturating_add(aligned_bytes);
                    intra_stage_shared_allocations.push(IntraStageSharedAllocation {
                        launch_idx: l_idx,
                        tensor: decl.id,
                        shared_slot: slot,
                        write_through_global: true,
                        cta_direct_prefix_dims: prefix_dims,
                    });
                }
            }
        }
    }

    // Allocate global workspace slices for any scheduler-synthesized CPU
    // activation pre-quantization buffers (`PreQuantizeActI8`).
    let mut seen_prequant_tids: HashSet<TensorId> = HashSet::new();
    for kernel in kernels {
        for node in &kernel.graph().nodes {
            if let crate::ScheduledNodeKind::PreQuantizeActI8 { spec } = &node.kind {
                if seen_prequant_tids.insert(spec.dst_scratch_tensor) {
                    let aligned_base = sym_align_up(running_workspace_bytes, GLOBAL_WORKSPACE_ALIGN);
                    let total_bytes = spec.total_bytes_expr();
                    running_workspace_bytes = sym_add(aligned_base.clone(), total_bytes.clone());
                    intra_stage_allocations.push(TensorScratchAllocation {
                        exclusive_launch: None,
                        tensor: spec.dst_scratch_tensor,
                        byte_offset: aligned_base,
                        slice_bytes: total_bytes.clone(),
                        total_bytes,
                        privatization: ScratchPrivatizationMode::None,
                    });
                }
            }
        }
    }

    // Allocate global workspace slices for any scheduler-synthesized 2-stage
    // multi-CTA `PartitionedReduce` partial buffers (`SplitReduceSpec`).
    let mut seen_split_reduce_tids: HashSet<TensorId> = HashSet::new();
    for kernel in kernels {
        if let Some(spec) = kernel.split_reduce() {
            // A semantic split already declares its accumulator as a scratch
            // tensor. Its view goes through the ordinary lifetime allocator
            // above, even if it is backed by a DAG slot. Only undeclared
            // scheduler-owned state requires an additional allocation.
            if seen_split_reduce_tids.insert(spec.partial_tensor)
                && !program.tensors.iter().any(|decl| decl.id == spec.partial_tensor)
            {
                let aligned_base = sym_align_up(running_workspace_bytes, GLOBAL_WORKSPACE_ALIGN);
                let total_bytes = spec.total_bytes_expr();
                running_workspace_bytes = sym_add(aligned_base.clone(), total_bytes.clone());
                intra_stage_allocations.push(TensorScratchAllocation {
                    exclusive_launch: None,
                    tensor: spec.partial_tensor,
                    byte_offset: aligned_base,
                    slice_bytes: total_bytes.clone(),
                    total_bytes,
                    privatization: ScratchPrivatizationMode::None,
                });
            }
        }
    }

    let workspace_allocated = has_any_dag_global || !intra_stage_allocations.is_empty();
    Ok(ProgramScratchWorkspacePlan {
        promoted_tensors,
        dag_global_tensors,
        intra_stage_allocations,
        intra_stage_shared_allocations,
        launch_specs,
        workspace_allocated,
        total_workspace_bytes: running_workspace_bytes,
    })
}

fn index_program_stmts_and_val_defs<'a>(
    block: &'a Block,
    source_stmts: &mut HashMap<StmtId, &'a Stmt>,
    val_defs: &mut HashMap<ValId, &'a Stmt>,
) {
    for (sid, stmt) in &block.stmts {
        source_stmts.insert(*sid, stmt);
        match stmt {
            Stmt::Let { dst, .. }
            | Stmt::DivRem { dst, .. }
            | Stmt::Load { dst, .. } => {
                val_defs.insert(*dst, stmt);
            }
            Stmt::Atomic { dst_val, .. } => {
                val_defs.insert(*dst_val, stmt);
            }
            Stmt::For { carries, body, .. } => {
                for (v, _, _, _) in carries {
                    val_defs.insert(*v, stmt);
                }
                index_program_stmts_and_val_defs(body, source_stmts, val_defs);
            }
            Stmt::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                for (v, _, _, _) in carries {
                    val_defs.insert(*v, stmt);
                }
                index_program_stmts_and_val_defs(cond_block, source_stmts, val_defs);
                index_program_stmts_and_val_defs(body, source_stmts, val_defs);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (param, _, _) in joins {
                    if let seismic_loop_ir::RegionParam::Scalar(v, _) = param {
                        val_defs.insert(*v, stmt);
                    }
                }
                index_program_stmts_and_val_defs(then_block, source_stmts, val_defs);
                index_program_stmts_and_val_defs(else_block, source_stmts, val_defs);
            }
            Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

fn collect_pure_expr_vals(expr: &seismic_loop_ir::PureExpr, vals: &mut HashSet<ValId>) {
    use seismic_loop_ir::PureExpr;
    match expr {
        PureExpr::Val(v) => {
            vals.insert(*v);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_pure_expr_vals(arg, vals),
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_expr_vals(a, vals);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_expr_vals(lhs, vals);
            collect_pure_expr_vals(rhs, vals);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_expr_vals(a, vals);
            collect_pure_expr_vals(b, vals);
            collect_pure_expr_vals(c, vals);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_expr_vals(cond, vals);
            collect_pure_expr_vals(then_val, vals);
            collect_pure_expr_vals(else_val, vals);
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
    }
}

fn collect_sym_expr_vals(sym: &SymExpr, vals: &mut HashSet<ValId>) {
    match sym {
        SymExpr::Param(v) => {
            vals.insert(*v);
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            collect_sym_expr_vals(a, vals);
            collect_sym_expr_vals(b, vals);
        }
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
    }
}

fn collect_rv_refs(
    rv: &seismic_loop_ir::RegionValue,
    vals: &mut HashSet<ValId>,
    tensors: &mut HashSet<TensorId>,
) {
    use seismic_loop_ir::RegionValue;
    match rv {
        RegionValue::Scalar(e, _) => collect_pure_expr_vals(e, vals),
        RegionValue::Tensor(t) => {
            tensors.insert(*t);
        }
        RegionValue::Tuple(items) => {
            for item in items {
                collect_rv_refs(item, vals, tensors);
            }
        }
    }
}

fn collect_stmt_val_and_tensor_refs(
    stmt: &Stmt,
    vals: &mut HashSet<ValId>,
    tensors: &mut HashSet<TensorId>,
) {
    match stmt {
        Stmt::Let { dst, expr, .. } => {
            vals.insert(*dst);
            collect_pure_expr_vals(expr, vals);
        }
        Stmt::DivRem { dst, lhs, rhs, .. } => {
            vals.insert(*dst);
            collect_pure_expr_vals(lhs, vals);
            collect_pure_expr_vals(rhs, vals);
        }
        Stmt::Load {
            dst,
            tensor,
            indices,
            ..
        } => {
            vals.insert(*dst);
            tensors.insert(*tensor);
            for idx in indices {
                collect_pure_expr_vals(idx, vals);
            }
        }
        Stmt::Store {
            tensor,
            indices,
            value,
            ..
        } => {
            tensors.insert(*tensor);
            for idx in indices {
                collect_pure_expr_vals(idx, vals);
            }
            collect_pure_expr_vals(value, vals);
        }
        Stmt::Atomic {
            dst_val,
            tensor,
            indices,
            args,
            ..
        } => {
            vals.insert(*dst_val);
            tensors.insert(*tensor);
            for idx in indices {
                collect_pure_expr_vals(idx, vals);
            }
            for a in args {
                collect_pure_expr_vals(a, vals);
            }
        }
        Stmt::Repack {
            src,
            dst,
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            tensors.insert(*src);
            tensors.insert(*dst);
            for idx in src_batch_indices {
                collect_pure_expr_vals(idx, vals);
            }
            if let Some(off) = src_byte_offset {
                collect_pure_expr_vals(off, vals);
            }
            for idx in dst_batch_indices {
                collect_pure_expr_vals(idx, vals);
            }
            if let Some(ru) = row_unit {
                collect_pure_expr_vals(ru, vals);
            }
            collect_pure_expr_vals(k_unit, vals);
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            collect_sym_expr_vals(start, vals);
            collect_sym_expr_vals(end, vals);
            collect_sym_expr_vals(step, vals);
            for (v, _, init, next) in carries {
                vals.insert(*v);
                collect_pure_expr_vals(init, vals);
                collect_pure_expr_vals(next, vals);
            }
            collect_block_val_and_tensor_refs(body, vals, tensors);
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            for (v, _, init, next) in carries {
                vals.insert(*v);
                collect_pure_expr_vals(init, vals);
                collect_pure_expr_vals(next, vals);
            }
            collect_block_val_and_tensor_refs(cond_block, vals, tensors);
            collect_pure_expr_vals(cond, vals);
            collect_block_val_and_tensor_refs(body, vals, tensors);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            collect_pure_expr_vals(cond, vals);
            collect_block_val_and_tensor_refs(then_block, vals, tensors);
            collect_block_val_and_tensor_refs(else_block, vals, tensors);
            for (param, t_val, e_val) in joins {
                if let seismic_loop_ir::RegionParam::Scalar(v, _) = param {
                    vals.insert(*v);
                }
                collect_rv_refs(t_val, vals, tensors);
                collect_rv_refs(e_val, vals, tensors);
            }
        }
        Stmt::Check { cond, .. } => collect_pure_expr_vals(cond, vals),
        Stmt::Return { value } => collect_rv_refs(value, vals, tensors),
    }
}

fn collect_block_val_and_tensor_refs(
    block: &Block,
    vals: &mut HashSet<ValId>,
    tensors: &mut HashSet<TensorId>,
) {
    for (_, stmt) in &block.stmts {
        collect_stmt_val_and_tensor_refs(stmt, vals, tensors);
    }
    for y in &block.yields {
        collect_rv_refs(y, vals, tensors);
    }
}

/// Single-owner collector of `(referenced ValIds, referenced TensorIds)` per
/// scheduled launch, including transitive expansion across `LoopProgram` SSA
/// definitions. Shared by both scheduler-side SMEM layout finalization and
/// runtime scratch-workspace materialization so both observe identical refs.
pub fn collect_all_kernel_refs(
    program: &LoopProgram,
    kernels: &[&ScheduledKernel],
) -> Vec<(HashSet<ValId>, HashSet<TensorId>)> {
    let mut source_stmts: HashMap<StmtId, &Stmt> = HashMap::new();
    let mut val_defs: HashMap<ValId, &Stmt> = HashMap::new();
    index_program_stmts_and_val_defs(&program.body, &mut source_stmts, &mut val_defs);

    kernels
        .iter()
        .map(|kernel| {
            let mut vals = HashSet::new();
            let mut tensors = HashSet::new();
            if let Some(split) = kernel.split_reduce() {
                tensors.insert(split.partial_tensor);
            }
            for node in &kernel.graph().nodes {
                for out in &node.outputs {
                    vals.insert(out.val);
                    if let crate::ValueResidency::Global(tid) = out.residency {
                        tensors.insert(tid);
                    }
                }
                if let crate::ScheduledNodeKind::Contract { contract_map: Some(map), .. } = &node.kind {
                    if let Some(body) = &map.output_body {
                        for sid in &body.stmts {
                            let stmt = source_stmts.get(sid)
                                .expect("bound output body must reference a lowered statement");
                            collect_stmt_val_and_tensor_refs(stmt, &mut vals, &mut tensors);
                        }
                    }
                }
                match &node.kind {
                    crate::ScheduledNodeKind::ControlOrScalar { block } => {
                        collect_block_val_and_tensor_refs(block, &mut vals, &mut tensors);
                    }
                    crate::ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    | crate::ScheduledNodeKind::Contract { .. }
                    | crate::ScheduledNodeKind::PartitionedReduce { .. }
                    | crate::ScheduledNodeKind::ChunkedWy { .. } => {
                        if let crate::ScheduledNodeKind::Contract { recipes, .. } = &node.kind {
                            tensors.extend(recipes.iter().map(|(tid, _)| *tid));
                        }
                        for sid in node.statement_ids() {
                            if let Some(stmt) = source_stmts.get(sid) {
                                collect_stmt_val_and_tensor_refs(stmt, &mut vals, &mut tensors);
                            }
                        }
                    }
                    crate::ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                        tensors.insert(spec.src_tensor);
                        tensors.insert(spec.dst_scratch_tensor);
                    }
                    crate::ScheduledNodeKind::MatrixChunkedWy { spec } => {
                        let spec = &spec.scan;
                        tensors.insert(spec.q_tensor);
                        tensors.insert(spec.k_tensor);
                        tensors.insert(spec.v_tensor);
                        tensors.insert(spec.d_tensor);
                        tensors.insert(spec.b_tensor);
                        tensors.insert(spec.s0_tensor);
                        tensors.insert(spec.dst_state_tensor);
                        tensors.insert(spec.out_tensor);
                        for stmt in &spec.prologue_stmts {
                            collect_stmt_val_and_tensor_refs(stmt, &mut vals, &mut tensors);
                        }
                    }
                }
            }
            let mut worklist: Vec<ValId> = vals.iter().copied().collect();
            let mut expanded: HashSet<ValId> = HashSet::new();
            while let Some(vid) = worklist.pop() {
                if !expanded.insert(vid) {
                    continue;
                }
                if let Some(def_stmt) = val_defs.get(&vid) {
                    let mut newly_found = HashSet::new();
                    collect_stmt_val_and_tensor_refs(def_stmt, &mut newly_found, &mut tensors);
                    for nv in newly_found {
                        if vals.insert(nv) {
                            worklist.push(nv);
                        }
                    }
                }
            }
            (vals, tensors)
        })
        .collect()
}

pub const WAIT_STATUS: &str = "in_dispatch_wait_status";

/// Inline waits may execute repeatedly, so all lanes must load the status
/// before the next iteration overwrites it. The launch prologue polls once.
pub fn wait_status_request(repeated: bool) -> LocalTempRequest {
    LocalTempRequest {
        id: WAIT_STATUS.into(),
        owner_origin: WAIT_STATUS.into(),
        scope: ValueReplicationScope::Cta,
        elem_bytes: 4,
        extents: vec![SymExpr::Const(1)],
        align_bytes: 4,
        live_interval: (0, u32::from(repeated)),
        participant: ParticipantKind::CrossLaneCollective,
        phase_deps: if repeated { vec![0, 1] } else { vec![0] },
    }
}

fn append_cta_smem_slot(
    kernel: &mut ScheduledKernel,
    req: LocalTempRequest,
    smem_cap_per_cta: u32,
) -> Result<(), String> {
    let layout = kernel.local_layout.get_or_insert_with(Default::default);
    let slot_id = req.id.as_str();
    let owner_origin = req.owner_origin.as_str();
    let align_bytes = req.align_bytes;
    if layout.allocation(slot_id).is_some() {
        return Ok(());
    }
    let align_mask = align_bytes.saturating_sub(1);
    let base_offset = layout
        .total_smem_bytes
        .checked_add(align_mask)
        .map(|v| v & !align_mask)
        .ok_or_else(|| format!("{owner_origin}: CTA SMEM offset overflow for '{slot_id}'"))?;
    if base_offset > smem_cap_per_cta {
        return Err(format!(
            "{owner_origin}: CTA SMEM base offset {base_offset} B for '{slot_id}' exceeds device cap {smem_cap_per_cta} B"
        ));
    }
    let remaining_cap = smem_cap_per_cta.saturating_sub(base_offset);
    let solved = solve_launch_local_layout(std::slice::from_ref(&req), remaining_cap, &|_| None).map_err(|e| {
        format!(
            "{owner_origin}: failed to solve '{slot_id}' (align {align_bytes}) into remaining CTA SMEM ({remaining_cap} B of {smem_cap_per_cta} B cap): {e}"
        )
    })?;
    for mut alloc in solved.layout.allocations {
        alloc.byte_offset = alloc
            .byte_offset
            .checked_add(base_offset)
            .ok_or_else(|| format!("{owner_origin}: CTA SMEM offset overflow for '{}'", alloc.id))?;
        layout.allocations.push(alloc);
    }
    layout.total_smem_bytes = base_offset
        .checked_add(solved.layout.total_smem_bytes)
        .ok_or_else(|| format!("{owner_origin}: total CTA SMEM overflow for '{slot_id}'"))?;
    // A launch may gain a collective after the original provider solve.
    // Keep the proof on the same launch as the physical allocation.
    if let Some(alt) = &mut kernel.resolved_alternative {
        alt.local_temps.push(req);
        alt.physical_spec.smem_bytes = alt.physical_spec.smem_bytes.max(layout.total_smem_bytes);
    }
    kernel.budget.smem_bytes = kernel.budget.smem_bytes.max(layout.total_smem_bytes);
    if !solved.derived_fences.is_empty() {
        let plan = kernel.sync_protocol.barrier_plan.get_or_insert_with(Default::default);
        crate::append_fence_intervals(plan, &solved.derived_fences);
        kernel.derived_fences.extend(solved.derived_fences);
    }
    Ok(())
}

/// The optional local copy keeps its global backing for widths outside the
/// guard. Only the exact proven dimension may eliminate that guard.
pub fn bounded_cta_width(extent: &SymExpr, known: Option<&(SymExpr, u32)>) -> Option<(u32, bool)> {
    let ext = extent.simplify();
    let exact = match &ext {
        SymExpr::Const(w) => Some(u32::try_from(*w).ok()?),
        _ => known.filter(|(sym, w)| *w > 0 && sym.simplify() == ext).map(|(_, w)| *w),
    };
    let cap = exact.unwrap_or(crate::DECODE_W_SYMBOLIC_DEFAULT_CAP);
    (cap > 0 && cap <= crate::DECODE_W_FAST_CAP).then_some((cap, exact.is_some()))
}

pub fn bounded_cta_slot(tid: TensorId) -> String {
    format!("cc_w{}", tid.0)
}

pub fn bounded_cta_request(tid: TensorId, width: u32) -> LocalTempRequest {
    LocalTempRequest {
        id: bounded_cta_slot(tid),
        owner_origin: "cta_coop_bounded_smem".into(),
        scope: ValueReplicationScope::Cta,
        elem_bytes: 4,
        extents: vec![SymExpr::Const(i64::from(width.next_multiple_of(4)))],
        align_bytes: 16,
        live_interval: (0, 0),
        participant: ParticipantKind::CrossLaneCollective,
        phase_deps: Vec::new(),
    }
}

fn bounded_cta_end(used: u32, width: u32, limit: u32) -> Option<u32> {
    let base = used.checked_next_multiple_of(16)?;
    let bytes = width.checked_mul(4)?.checked_next_multiple_of(16)?;
    base.checked_add(bytes).filter(|&end| end <= limit)
}

/// Finalize every resolved [`ScheduledKernel`]'s [`LaunchLocalSmemLayout`] in
/// `nodes` before `CompiledArtifact` construction so ONE solved layout owns
/// provider temps, CTA-cooperative reduction partials (`cta_coop_reduce_partials`),
/// and launch-scoped DAG / intra-stage promoted scratch (`dag_scratch_smem`)
/// against the real `target.max_smem_bytes_per_cta` limit.
pub(crate) fn finalize_launch_local_smem_layouts(
    program: &LoopProgram,
    target: &DeviceSpec,
    dag_scratch_plans: &[DagScratchPlan],
    nodes: &mut [crate::StepNode],
    row_reduces: &dyn Fn(seismic_loop_ir::AxisId, &[seismic_loop_ir::StmtId], crate::ReductionOrder) -> bool,
) -> Result<(), String> {
    let smem_per_sm = crate::physics::device_max_smem_per_sm_for_spec(target);
    let smem_cap_per_cta = crate::physics::device_avail_smem_per_cta(target).min(smem_per_sm);
    let preferred_sg = target.capabilities().subgroup.fixed_width_or_scalar();
    let supports_shared_u16 = target.capabilities().storage.workgroup_16bit;

    // Both explicit and inline CTA-uniform waits share one status word.
    for node in nodes.iter_mut() {
        let crate::StepNode::Kernel(k) = node else { continue };
        let inline = target.limits().supports_in_dispatch_host_poll && k.has_inline_await_slot();
        if k.in_dispatch_wait().is_some() || inline {
            append_cta_smem_slot(k, wait_status_request(inline), smem_cap_per_cta)?;
        }
    }
    if !nodes.iter().any(|n| matches!(n, crate::StepNode::Kernel(k) if k.local_layout().is_some())) {
        return Ok(());
    }

    // Pass 1: Reserve `cta_coop_reduce_partials` before intra-stage scratch
    // promotion so scratch promotion sees the exact post-reduce SMEM budget.
    for node in nodes.iter_mut() {
        let crate::StepNode::Kernel(k) = node else {
            continue;
        };
        if k.local_layout().is_none() {
            continue;
        }
        let sg_size = k
            .budget()
            .required_subgroup_size
            .filter(|&s| s > 0)
            .unwrap_or(preferred_sg);
        if sg_size > 1 && (k.split_reduce().is_some()
            || k.coordinate_map().may_use_cta_partials(
                k.graph(), k.block()[0], k.online_softmax_split().is_some(),
            ))
        {
            if k.local_layout().unwrap().allocation(CTA_REDUCE_PARTIALS).is_some() {
                continue;
            }
            if k.split_reduce().is_none() && k.online_softmax_split().is_none()
                && matches!(k.grid(), crate::DispatchGrid::Direct([_, SymExpr::Const(1), SymExpr::Const(1)]))
                && k.graph().nodes.iter().all(|node| match &node.kind {
                    crate::ScheduledNodeKind::ExactOrderedParallelOut { stmts, parallel_output_axes } => {
                        matches!(parallel_output_axes.as_slice(), [axis]
                            if !row_reduces(seismic_loop_ir::AxisId(*axis), stmts, k.reduction_order()))
                    }
                    _ => false,
                })
            {
                continue;
            }
            if let Some(req) = cta_reduce_request("env_cta_coop_reduce_partials", k.block()[0], sg_size) {
                append_cta_smem_slot(k, req, smem_cap_per_cta)?;
            }
        }
    }

    // Pass 2: Plan DAG + intra-stage promoted scratch via the single-owner
    // workspace planner and merge `dag_scratch_smem` into each resolved launch's
    // `LaunchLocalSmemLayout`.
    let (kernel_node_indices, ws_plan) = {
        let mut kernel_node_indices: Vec<usize> = Vec::new();
        let mut kernels: Vec<&ScheduledKernel> = Vec::new();
        let mut indirect_command_tensors: HashSet<TensorId> = HashSet::new();
        for (idx, node) in nodes.iter().enumerate() {
            if let crate::StepNode::Kernel(k) = node {
                if let DispatchGrid::Indirect { command_tensor, .. } = k.grid() {
                    indirect_command_tensors.insert(*command_tensor);
                }
                kernel_node_indices.push(idx);
                kernels.push(k);
            }
        }
        let packed_scratch_decls: Vec<&TensorDecl> = program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let kernel_refs = collect_all_kernel_refs(program, &kernels);
        let ws_plan = plan_program_scratch_workspace_with_smem_cap(
            program,
            dag_scratch_plans,
            &kernels,
            &packed_scratch_decls,
            &indirect_command_tensors,
            &kernel_refs,
            smem_cap_per_cta,
            supports_shared_u16,
        )
        .map_err(|e| e.to_string())?;
        (kernel_node_indices, ws_plan)
    };

    for (l_idx, &node_idx) in kernel_node_indices.iter().enumerate() {
        let crate::StepNode::Kernel(k) = &mut nodes[node_idx] else {
            continue;
        };
        if k.local_layout().is_none() {
            continue;
        }
        let mut dag_scratch_bytes = 0u32;
        if let Some(spec) = ws_plan.launch_specs.get(l_idx) {
            if let Some(plan) = dag_scratch_plans.get(spec.plan_index) {
                dag_scratch_bytes =
                    dag_scratch_bytes.max(plan.scratch_smem_bytes(spec.local_launch_idx));
            }
        }
        for alloc in &ws_plan.intra_stage_shared_allocations {
            if alloc.launch_idx != l_idx {
                continue;
            }
            let end = alloc
                .shared_slot
                .byte_offset
                .saturating_add(alloc.shared_slot.byte_len);
            let aligned_end = (end + 15) & !15;
            dag_scratch_bytes = dag_scratch_bytes.max(aligned_end);
        }
        if dag_scratch_bytes == 0 {
            continue;
        }
        let already_present = k
            .local_layout()
            .is_some_and(|l| l.allocations.iter().any(|a| a.id == "dag_scratch_smem"));
        if already_present {
            continue;
        }
        let prior_budget = k.budget().smem_bytes;
        let req = LocalTempRequest {
            id: "dag_scratch_smem".into(),
            owner_origin: "env_dag_scratch_smem".into(),
            scope: ValueReplicationScope::Cta,
            elem_bytes: 1,
            extents: vec![SymExpr::Const(i64::from(dag_scratch_bytes))],
            align_bytes: 16,
            live_interval: (0, 0),
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: Vec::new(),
        };
        append_cta_smem_slot(k, req, smem_cap_per_cta)?;
        let aligned_dag = (dag_scratch_bytes + 15) & !15;
        let budget = k.budget_mut();
        let aligned_base = (prior_budget + 15) & !15;
        budget.smem_bytes = aligned_base.saturating_add(aligned_dag).max(budget.smem_bytes);
    }

    // Keep global backing for widths outside the guard. Only reserve vectors
    // after mandatory slots and preserve the selected launch's residency.
    for (launch, &node) in kernel_node_indices.iter().enumerate() {
        let crate::StepNode::Kernel(k) = &mut nodes[node] else { continue };
        if k.local_layout().is_none()
            || k.block()[0] <= 1
            || k.has_checks()
            || k.online_softmax_split().is_some()
            || k.split_reduce().is_some()
            || k.graph().nodes.len() != 1
            || !matches!(k.graph().nodes[0].kind, crate::ScheduledNodeKind::ExactOrderedParallelOut { .. })
            || !k.coordinate_map().may_use_cta_partials(k.graph(), k.block()[0], false)
        {
            continue;
        }
        let resident = k.budget().min_ctas_per_sm.max(k.required_min_ctas_per_sm()).max(1);
        let limit = smem_cap_per_cta.min(smem_per_sm / resident);
        let mut guard = None;
        for alloc in &ws_plan.intra_stage_allocations {
            if alloc.exclusive_launch != Some(launch) { continue; }
            let Some(decl) = program.tensors.iter().find(|d| d.id == alloc.tensor) else { continue };
            if decl.view.decoded_dtype != seismic_lang::types::DType::F32 { continue; }
            let Some(ext) = decl.view.extents.last().map(SymExpr::simplify) else { continue };
            if guard.as_ref().is_some_and(|prev| *prev != ext) { continue; }
            let Some((width, _)) = bounded_cta_width(&ext, k.known_head_dim_w()) else { continue };
            let layout = k.local_layout().unwrap();
            let used = k.budget().smem_bytes.max(layout.total_smem_bytes);
            let Some(end) = bounded_cta_end(used, width, limit) else { continue };
            let rank = decl.view.extents.len();
            if rank > 1 && cta_direct_prefix_dims(k, decl, program) != Some(rank - 1) { continue; }
            let req = bounded_cta_request(alloc.tensor, width);
            if layout.allocation(&req.id).is_some() { continue; }
            append_cta_smem_slot(k, req, limit)?;
            k.budget_mut().smem_bytes = end;
            guard = Some(ext);
        }
    }

    Ok(())
}

/// Returns `true` if `kernel` references `tid` in any node (read or write),
/// conservatively returning `true` for any non-`ControlOrScalar` node whose
/// outputs or recipes reference `tid` (or any opaque non-`ControlOrScalar`
/// kernel node that may write a live-in scratch tensor).
fn kernel_touches_tensor(kernel: &ScheduledKernel, tid: TensorId) -> bool {
    if kernel.online_softmax_split().is_some_and(|sp| {
        tid == sp.m_tensor || tid == sp.l_tensor || tid == sp.acc_tensor
    }) {
        return true;
    }
    if kernel
        .split_reduce()
        .is_some_and(|sp| sp.partial_tensor == tid)
    {
        return true;
    }
    for node in &kernel.graph().nodes {
        if node.outputs.iter().any(|edge| {
            matches!(
                edge.residency,
                crate::ValueResidency::Global(t) if t == tid
            )
        }) {
            return true;
        }
        match &node.kind {
            crate::ScheduledNodeKind::ControlOrScalar { block } => {
                let mut reads = false;
                let mut writes = false;
                block_touches_tensor(block, tid, &mut reads, &mut writes);
                if reads || writes {
                    return true;
                }
            }
            crate::ScheduledNodeKind::Contract { recipes, .. } => {
                if recipes.iter().any(|(t, _)| *t == tid) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Checks if every load/store of `decl.id` in `kernel` indexes leading dims `0..p`
/// (`1 <= p < rank`) exclusively by the same distinct `CtaDirect`/`CtaLinearized`
/// axes of `kernel`, and trailing dims `p..rank` have a static byte size `<= cap`.
fn detect_cta_direct_prefix_smem(
    kernel: &ScheduledKernel,
    decl: &TensorDecl,
    program: &LoopProgram,
    smem_cap_per_cta: u32,
) -> Option<(usize, u32)> {
    let prefix_dims = cta_direct_prefix_dims(kernel, decl, program)?;
    let tail_bytes = static_shared_slice_bytes(program, decl, prefix_dims, smem_cap_per_cta)?;
    Some((prefix_dims, tail_bytes))
}

fn cta_direct_prefix_dims(
    kernel: &ScheduledKernel,
    decl: &TensorDecl,
    program: &LoopProgram,
) -> Option<usize> {
    let rank = decl.view.extents.len();
    if rank < 2 {
        return None;
    }
    let cta_axes: HashSet<AxisId> = kernel
        .coordinate_map()
        .bindings
        .iter()
        .filter_map(|(ax, b)| {
            matches!(
                b,
                crate::AxisBinding::CtaDirect { .. } | crate::AxisBinding::CtaLinearized { .. }
            )
            .then_some(*ax)
        })
        .collect();
    if cta_axes.is_empty() {
        return None;
    }

    let mut observed: Option<Vec<Option<AxisId>>> = None;
    let mut saw_any = false;
    let mut visit_indices = |indices: &[seismic_loop_ir::PureExpr]| -> bool {
        if indices.len() != rank {
            return false;
        }
        saw_any = true;
        let cur: Vec<Option<AxisId>> = indices
            .iter()
            .map(|e| match e {
                seismic_loop_ir::PureExpr::Axis(ax) if cta_axes.contains(ax) => Some(*ax),
                _ => None,
            })
            .collect();
        match &mut observed {
            None => observed = Some(cur),
            Some(prev) => {
                for (p, c) in prev.iter_mut().zip(cur.iter()) {
                    if *p != *c {
                        *p = None;
                    }
                }
            }
        }
        true
    };
    fn walk_stmt(
        stmt: &seismic_loop_ir::Stmt,
        tid: TensorId,
        f: &mut impl FnMut(&[seismic_loop_ir::PureExpr]) -> bool,
    ) -> bool {
        match stmt {
            seismic_loop_ir::Stmt::Load {
                tensor, indices, ..
            }
            | seismic_loop_ir::Stmt::Store {
                tensor, indices, ..
            } => {
                if *tensor == tid {
                    return f(indices);
                }
                true
            }
            seismic_loop_ir::Stmt::For { body, .. } => {
                body.stmts.iter().all(|(_, s)| walk_stmt(s, tid, f))
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block.stmts.iter().all(|(_, s)| walk_stmt(s, tid, f))
                    && else_block.stmts.iter().all(|(_, s)| walk_stmt(s, tid, f))
            }
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                cond_block.stmts.iter().all(|(_, s)| walk_stmt(s, tid, f))
                    && body.stmts.iter().all(|(_, s)| walk_stmt(s, tid, f))
            }
            seismic_loop_ir::Stmt::Let { .. }
            | seismic_loop_ir::Stmt::DivRem { .. }
            | seismic_loop_ir::Stmt::Check { .. }
            | seismic_loop_ir::Stmt::Return { .. } => true,
            _ => false,
        }
    }

    for node in &kernel.graph().nodes {
        let stmts: &[seismic_loop_ir::StmtId] = match &node.kind {
            crate::ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } => stmts,
            crate::ScheduledNodeKind::ControlOrScalar { block } => {
                if !block
                    .stmts
                    .iter()
                    .all(|(_, s)| walk_stmt(s, decl.id, &mut visit_indices))
                {
                    return None;
                }
                continue;
            }
            _ => return None,
        };
        for &sid in stmts {
            let stmt = find_stmt_in_block(&program.body, sid)?;
            if !walk_stmt(stmt, decl.id, &mut visit_indices) {
                return None;
            }
        }
    }
    if !saw_any {
        return None;
    }
    let axes = observed?;
    let mut prefix_dims = 0usize;
    let mut seen_axes = HashSet::new();
    for a in &axes {
        if let Some(ax) = a {
            if seen_axes.insert(*ax) {
                prefix_dims += 1;
                continue;
            }
        }
        break;
    }
    if prefix_dims == 0 || prefix_dims >= rank {
        return None;
    }
    Some(prefix_dims)
}

/// Single-owner physical CTA shared-memory byte size for the trailing slice
/// `decl.view.extents[prefix_dims..]` using [`shared_scratch_elem_bytes`]
/// (e.g. 4-byte `u32` slots for `DType::Bool`), shared by both whole-tensor
/// (`prefix_dims == 0`) and CTA-direct prefix (`prefix_dims > 0`) promotion.
fn static_shared_slice_bytes(
    program: &LoopProgram,
    decl: &TensorDecl,
    prefix_dims: usize,
    smem_cap_per_cta: u32,
) -> Option<u32> {
    let elem_bytes = u64::from(shared_scratch_elem_bytes(decl.view.decoded_dtype));
    let extents = if prefix_dims == 0 {
        bounded_tensor_decl_extents(program, decl).ok()?
    } else {
        decl.view.extents.clone()
    };
    if prefix_dims > extents.len() {
        return None;
    }
    let (_strides, elems) = compact_shared_slice_layout(&extents[prefix_dims..])?;
    let bytes = elems.checked_mul(elem_bytes)?;
    if bytes == 0 || bytes > u64::from(smem_cap_per_cta) {
        return None;
    }
    Some(bytes as u32)
}

fn find_stmt_in_block(
    block: &seismic_loop_ir::Block,
    target: seismic_loop_ir::StmtId,
) -> Option<&seismic_loop_ir::Stmt> {
    for (sid, stmt) in &block.stmts {
        if *sid == target {
            return Some(stmt);
        }
        match stmt {
            seismic_loop_ir::Stmt::For { body, .. } => {
                if let Some(found) = find_stmt_in_block(body, target) {
                    return Some(found);
                }
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = find_stmt_in_block(then_block, target)
                    .or_else(|| find_stmt_in_block(else_block, target))
                {
                    return Some(found);
                }
            }
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                if let Some(found) = find_stmt_in_block(cond_block, target)
                    .or_else(|| find_stmt_in_block(body, target))
                {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_unconditional_stmt_with_enclosing_axes<'a>(
    block: &'a seismic_loop_ir::Block,
    target: seismic_loop_ir::StmtId,
    cta_axes: &HashSet<AxisId>,
    tensors: &[TensorDecl],
    enclosing_axes: &mut HashMap<AxisId, SymExpr>,
) -> Option<&'a seismic_loop_ir::Stmt> {
    for (sid, stmt) in &block.stmts {
        if *sid == target {
            return Some(stmt);
        }
        if let seismic_loop_ir::Stmt::For {
            axis,
            start,
            end,
            step,
            body,
            ..
        } = stmt
        {
            if cta_axes.contains(axis) || sym_loop_statically_non_empty(start, end, step, tensors) {
                let inserted = !cta_axes.contains(axis)
                    && *start == SymExpr::Const(0)
                    && *step == SymExpr::Const(1);
                let prev = if inserted {
                    enclosing_axes.insert(*axis, end.clone())
                } else {
                    None
                };
                if let Some(found) = find_unconditional_stmt_with_enclosing_axes(
                    body,
                    target,
                    cta_axes,
                    tensors,
                    enclosing_axes,
                ) {
                    return Some(found);
                }
                if inserted {
                    match prev {
                        Some(old) => {
                            enclosing_axes.insert(*axis, old);
                        }
                        None => {
                            enclosing_axes.remove(axis);
                        }
                    }
                }
            }
        }
    }
    None
}

fn sym_extent_matches(a: &SymExpr, b: &SymExpr, tensors: &[TensorDecl]) -> bool {
    if a == b {
        return true;
    }
    matches!(
        (
            eval_static_sym_const(a, tensors, 8),
            eval_static_sym_const(b, tensors, 8),
        ),
        (Some(va), Some(vb)) if va == vb
    )
}

fn stmt_definitely_initializes_full_slice(
    stmt: &seismic_loop_ir::Stmt,
    decl: &TensorDecl,
    prefix_dims: usize,
    cta_axes: &HashSet<AxisId>,
    active_axes: &mut HashMap<AxisId, SymExpr>,
    tensors: &[TensorDecl],
) -> bool {
    let tail_extents = &decl.view.extents[prefix_dims..];
    match stmt {
        seismic_loop_ir::Stmt::Store {
            tensor, indices, ..
        } if *tensor == decl.id => {
            if indices.len() != decl.view.extents.len() {
                return false;
            }
            let mut used_axes: HashSet<AxisId> = HashSet::new();
            for (j, ext) in tail_extents.iter().enumerate() {
                if eval_static_sym_const(ext, tensors, 8) == Some(1) {
                    continue;
                }
                match &indices[prefix_dims + j] {
                    seismic_loop_ir::PureExpr::Axis(ax) => {
                        let Some(loop_ext) = active_axes.get(ax) else {
                            return false;
                        };
                        if !sym_extent_matches(loop_ext, ext, tensors) || !used_axes.insert(*ax) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            true
        }
        seismic_loop_ir::Stmt::For {
            axis,
            start,
            end,
            step,
            body,
            ..
        } => {
            if !cta_axes.contains(axis) && !sym_loop_statically_non_empty(start, end, step, tensors)
            {
                return false;
            }
            let inserted = !cta_axes.contains(axis)
                && *start == SymExpr::Const(0)
                && *step == SymExpr::Const(1);
            let prev = if inserted {
                active_axes.insert(*axis, end.clone())
            } else {
                None
            };
            let mut inner_full_init = false;
            let ok = kernel_writes_tensor_before_any_read_in_stmts(
                &body.stmts,
                decl,
                prefix_dims,
                cta_axes,
                active_axes,
                tensors,
                &mut inner_full_init,
            ) && inner_full_init;
            if inserted {
                match prev {
                    Some(old) => {
                        active_axes.insert(*axis, old);
                    }
                    None => {
                        active_axes.remove(axis);
                    }
                }
            }
            ok
        }
        seismic_loop_ir::Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            let mut then_full_init = false;
            let mut else_full_init = false;
            kernel_writes_tensor_before_any_read_in_stmts(
                &then_block.stmts,
                decl,
                prefix_dims,
                cta_axes,
                active_axes,
                tensors,
                &mut then_full_init,
            ) && then_full_init
                && kernel_writes_tensor_before_any_read_in_stmts(
                    &else_block.stmts,
                    decl,
                    prefix_dims,
                    cta_axes,
                    active_axes,
                    tensors,
                    &mut else_full_init,
                )
                && else_full_init
        }
        _ => false,
    }
}

fn kernel_writes_tensor_before_any_read_in_stmts(
    stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::Stmt)],
    decl: &TensorDecl,
    prefix_dims: usize,
    cta_axes: &HashSet<AxisId>,
    active_axes: &mut HashMap<AxisId, SymExpr>,
    tensors: &[TensorDecl],
    saw_full_init: &mut bool,
) -> bool {
    for (_, stmt) in stmts {
        let mut reads = false;
        let mut writes = false;
        stmt_touches_tensor(stmt, decl.id, &mut reads, &mut writes);
        if !reads && !writes {
            continue;
        }
        if !*saw_full_init {
            if reads {
                return false;
            }
            if writes
                && stmt_definitely_initializes_full_slice(
                    stmt,
                    decl,
                    prefix_dims,
                    cta_axes,
                    active_axes,
                    tensors,
                )
            {
                *saw_full_init = true;
            }
        }
    }
    true
}

/// Returns `true` iff `kernel` definitely and unconditionally initializes the
/// entire CTA slice `decl.view.extents[prefix_dims..]` before any read of
/// `decl.id` (rejecting partial writes, 0-trip/potentially-empty `For` loops,
/// single-branch `If`, disjoint `If`/`Else`, `While`, and `Repack`).
fn kernel_writes_tensor_before_any_read(
    kernel: &ScheduledKernel,
    decl: &TensorDecl,
    prefix_dims: usize,
    program: &LoopProgram,
) -> bool {
    let cta_axes: HashSet<AxisId> = kernel
        .coordinate_map()
        .bindings
        .iter()
        .filter_map(|(ax, b)| {
            matches!(
                b,
                crate::AxisBinding::CtaDirect { .. } | crate::AxisBinding::CtaLinearized { .. }
            )
            .then_some(*ax)
        })
        .collect();
    let mut saw_full_init = false;
    for node in &kernel.graph().nodes {
        match &node.kind {
            crate::ScheduledNodeKind::ControlOrScalar { block } => {
                let mut active_axes = HashMap::new();
                if !kernel_writes_tensor_before_any_read_in_stmts(
                    &block.stmts,
                    decl,
                    prefix_dims,
                    &cta_axes,
                    &mut active_axes,
                    &program.tensors,
                    &mut saw_full_init,
                ) {
                    return false;
                }
            }
            crate::ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } => {
                for &sid in stmts {
                    let mut active_axes = HashMap::new();
                    if let Some(stmt) = find_unconditional_stmt_with_enclosing_axes(
                        &program.body,
                        sid,
                        &cta_axes,
                        &program.tensors,
                        &mut active_axes,
                    ) {
                        if !kernel_writes_tensor_before_any_read_in_stmts(
                            &[(sid, stmt.clone())],
                            decl,
                            prefix_dims,
                            &cta_axes,
                            &mut active_axes,
                            &program.tensors,
                            &mut saw_full_init,
                        ) {
                            return false;
                        }
                    } else if let Some(stmt) = find_stmt_in_block(&program.body, sid) {
                        let (mut reads, mut writes) = (false, false);
                        stmt_touches_tensor(stmt, decl.id, &mut reads, &mut writes);
                        if !saw_full_init && reads {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
            }
            _ => return false,
        }
    }
    saw_full_init
}

fn block_touches_tensor(
    block: &seismic_loop_ir::Block,
    tid: TensorId,
    reads: &mut bool,
    writes: &mut bool,
) {
    for (_, stmt) in &block.stmts {
        stmt_touches_tensor(stmt, tid, reads, writes);
    }
}

fn stmt_touches_tensor(
    stmt: &seismic_loop_ir::Stmt,
    tid: TensorId,
    reads: &mut bool,
    writes: &mut bool,
) {
    use seismic_loop_ir::Stmt;
    match stmt {
        Stmt::Load { tensor, .. } if *tensor == tid => *reads = true,
        Stmt::Store { tensor, .. } if *tensor == tid => *writes = true,
        Stmt::Atomic { tensor, .. } if *tensor == tid => {
            *reads = true;
            *writes = true;
        }
        Stmt::Repack { src, dst, .. } => {
            if *src == tid {
                *reads = true;
            }
            if *dst == tid {
                *writes = true;
            }
        }
        Stmt::For { body, .. } => block_touches_tensor(body, tid, reads, writes),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            block_touches_tensor(then_block, tid, reads, writes);
            block_touches_tensor(else_block, tid, reads, writes);
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            block_touches_tensor(cond_block, tid, reads, writes);
            block_touches_tensor(body, tid, reads, writes);
        }
        _ => {}
    }
}

/// Verify that **100%** of `program.tensors` with `role == TensorRole::Scratch`
/// (excluding dedicated `indirect_command_tensors`) are owned by
/// `workspace_plan` (`promoted_tensors`, `dag_global_tensors`, or
/// `intra_stage_allocations`).
pub fn verify_program_scratch_coverage(
    program: &LoopProgram,
    workspace_plan: &ProgramScratchWorkspacePlan,
    indirect_command_tensors: &HashSet<TensorId>,
) -> Result<(), String> {
    let intra_set: HashSet<TensorId> = workspace_plan
        .intra_stage_allocations
        .iter()
        .map(|a| a.tensor)
        .collect();
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch || indirect_command_tensors.contains(&decl.id) {
            continue;
        }
        let covered = workspace_plan.promoted_tensors.contains(&decl.id)
            || workspace_plan.dag_global_tensors.contains(&decl.id)
            || intra_set.contains(&decl.id);
        if !covered {
            return Err(format!(
                "TensorRole::Scratch {:?} is not covered by ProgramScratchWorkspacePlan",
                decl.id
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ExecutionMapping, ResourceBudget, ScheduledNode, ScheduledNodeKind,
    };
    use seismic_loop_ir::{StmtId, TensorId, ValId, WorkDomainId};

    fn smem_slot(id: &str, size: u32, align: u32, phases: (u32, u32)) -> LocalTempRequest {
        LocalTempRequest {
            id: id.into(),
            owner_origin: "layout".into(),
            scope: ValueReplicationScope::Cta,
            elem_bytes: 1,
            extents: vec![SymExpr::Const(i64::from(size))],
            align_bytes: align,
            live_interval: phases,
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: Vec::new(),
        }
    }

    #[test]
    fn smem_packing_recovers_fragmented_layout_and_derives_its_reuse_fence() {
        // Phase-order first fit puts the persistent slot between two holes.
        // B+C are simultaneously live, proving that 48 KiB is minimal.
        let mut slots = [
            smem_slot("A", 24 * 1024, 16, (0, 0)),
            smem_slot("B", 12 * 1024, 16, (0, 2)),
            smem_slot("C", 36 * 1024, 16, (1, 2)),
        ];
        slots[0].scope = ValueReplicationScope::Lane;
        for cap in [48 * 1024, 72 * 1024] {
            let solved = solve_launch_local_layout(&slots, cap, &|_| None).unwrap();
            let layout = &solved.layout;
            assert_eq!(layout.total_smem_bytes, 48 * 1024);
            let a = layout.offset_of("A").unwrap();
            let b = layout.offset_of("B").unwrap();
            let c = layout.offset_of("C").unwrap();
            assert!(b + 12 * 1024 <= c || c + 36 * 1024 <= b);
            assert!(a >= c && a + 24 * 1024 <= c + 36 * 1024);
            let [fence] = solved.derived_fences.as_slice() else {
                panic!("expected one A to C reuse fence");
            };
            assert_eq!((fence.after_phase, fence.before_phase), (0, 1));
            assert_eq!(fence.scope, DerivedFenceScope::Threadgroup);
        }
        assert!(solve_launch_local_layout(&slots, 48 * 1024 - 1, &|_| None).is_err());
        // Loop-carried A cannot alias C even if the forward intervals fit.
        slots[0].phase_deps.push(2);
        assert!(solve_launch_local_layout(&slots, 48 * 1024, &|_| None).is_err());
    }

    #[test]
    fn smem_packing_overflow_eliminates_only_the_offending_address_order() {
        let unit = 1 << 29;
        let slots = [
            smem_slot("short", 3 * unit, 16, (0, 0)),
            smem_slot("persistent", unit, 16, (0, 1)),
            smem_slot("long", 5 * unit, 16, (1, 1)),
        ];
        let solved = solve_launch_local_layout(&slots, u32::MAX, &|_| None).unwrap();
        assert_eq!(solved.layout.total_smem_bytes, 6 * unit);
    }

    #[test]
    fn smem_packing_matches_direct_byte_enumeration() {
        // Compare every aligned byte placement in an eight-byte arena with
        // the search over compact address orders, including infeasible cases.
        const CAP: u32 = 8;
        let shapes = [(1, 1), (2, 1), (2, 2), (3, 4)];
        let phases = [(0, 0), (0, 1), (1, 2), (2, 2)];
        for a in shapes {
            for b in shapes {
                for c in shapes {
                    let specs = [a, b, c, (2, 2)];
                    let slots = std::array::from_fn::<_, 4, _>(|i| {
                        let (bytes, align) = specs[i];
                        smem_slot(&i.to_string(), bytes, align, phases[i])
                    });
                    let sizes = specs.map(|(n, align)| n.next_multiple_of(align));
                    let legal = |bases: [u32; 4]| {
                        (0..4).all(|i| {
                            bases[i].is_multiple_of(specs[i].1)
                                && bases[i] + sizes[i] <= CAP
                                && (0..i).all(|j| {
                                    phases[j].1 < phases[i].0
                                        || bases[i] + sizes[i] <= bases[j]
                                        || bases[j] + sizes[j] <= bases[i]
                                })
                        })
                    };
                    let mut optimum = None;
                    for index in 0..CAP.pow(4) {
                        let bases = std::array::from_fn(|i| (index / CAP.pow(i as u32)) % CAP);
                        if legal(bases) {
                            let peak = (0..4).map(|i| bases[i] + sizes[i]).max().unwrap();
                            optimum = Some(peak.min(optimum.unwrap_or(CAP)));
                        }
                    }
                    let result = solve_launch_local_layout(&slots, CAP, &|_| None);
                    assert_eq!(
                        result.as_ref().ok().map(|solved| solved.layout.total_smem_bytes),
                        optimum,
                        "slots {specs:?}",
                    );
                    if let Ok(solved) = result {
                        assert!(legal(std::array::from_fn(|i| {
                            solved.layout.allocations[i].byte_offset
                        })));
                    }
                }
            }
        }
    }

    #[test]
    fn multi_axis_loop_local_scratch_privatizes_all_enclosing_parallel_axes() {
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
            RegionValue, Stmt, StorageAccess, StorageId, TensorDecl, TensorRole, WorkDomainKind,
            WorkDomainRecord, WorkDomainStatus,
        };

        fn eval_sym(expr: &SymExpr, axes: &HashMap<AxisId, i64>) -> i64 {
            match expr {
                SymExpr::Const(v) => *v,
                SymExpr::Axis(a) => *axes.get(a).expect("axis coordinate provided"),
                SymExpr::Add(a, b) => eval_sym(a, axes) + eval_sym(b, axes),
                SymExpr::Sub(a, b) => eval_sym(a, axes) - eval_sym(b, axes),
                SymExpr::Mul(a, b) => eval_sym(a, axes) * eval_sym(b, axes),
                SymExpr::FloorDiv(a, b) => eval_sym(a, axes) / eval_sym(b, axes),
                SymExpr::CeilDiv(a, b) => {
                    let num = eval_sym(a, axes);
                    let den = eval_sym(b, axes);
                    (num + den - 1) / den
                }
                SymExpr::Min(a, b) => eval_sym(a, axes).min(eval_sym(b, axes)),
                SymExpr::Max(a, b) => eval_sym(a, axes).max(eval_sym(b, axes)),
                other => panic!("unexpected symbolic node in test: {other:?}"),
            }
        }

        let axis_b = AxisId(10);
        let axis_kv = AxisId(11);
        let ext_b: i64 = 4;
        let ext_kv: i64 = 6;
        let scratch_tid = TensorId(7);
        let f32_repr = representation("f32").expect("f32 repr");

        // Temporary `scratch_tid` (16 x f32 = 64 B -> 256 B aligned slice) owned
        // inside TWO nested parallel loops: `for b in 0..4 { for kv in 0..6 { ... } }`.
        let scratch_decl = TensorDecl {
            id: scratch_tid,
            view: PhysicalView {
                storage: StorageId(0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(16)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role: TensorRole::Scratch,
        };

        let inner_body = Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: Vec::new(),
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Store {
                        scope: ControlScopeId(2),
                        tensor: scratch_tid,
                        indices: vec![PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::U32(0),
                        )],
                        value: PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::F32(1.0_f32.to_bits()),
                        ),
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Load {
                        scope: ControlScopeId(2),
                        dst: ValId(1),
                        tensor: scratch_tid,
                        indices: vec![PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::U32(0),
                        )],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
            ],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };

        let outer_body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: Vec::new(),
            stmts: vec![(
                StmtId(3),
                Stmt::For {
                    domain: WorkDomainId(2),
                    axis: axis_kv,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(ext_kv),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: Vec::new(),
                    body: inner_body,
                },
            )],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };

        let root_body = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![(
                StmtId(4),
                Stmt::For {
                    domain: WorkDomainId(1),
                    axis: axis_b,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(ext_b),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: Vec::new(),
                    body: outer_body,
                },
            )],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };

        let program = LoopProgram {
            source_hash: 0xDEAD_BEEF,
            precision: PrecisionContract::default_fidelity_margin(),
            params: Vec::new(),
            tensors: vec![scratch_decl.clone()],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            use_edges: Vec::new(),
            body: root_body,
            result: RegionValue::Tuple(Vec::new()),
        };

        // Two launches both reference `scratch_tid` (multi-launch residual scratch).
        let kernel_refs = vec![
            (HashSet::new(), HashSet::from([scratch_tid])),
            (HashSet::new(), HashSet::from([scratch_tid])),
        ];

        let ws_plan = plan_program_scratch_workspace(
            &program,
            &[],
            &[],
            &[&scratch_decl],
            &HashSet::new(),
            &kernel_refs,
        )
        .expect("multi-axis residual scratch workspace planning must succeed");

        assert!(ws_plan.workspace_allocated);
        assert_eq!(ws_plan.intra_stage_allocations.len(), 1);
        let alloc = &ws_plan.intra_stage_allocations[0];
        assert_eq!(alloc.tensor, scratch_tid);

        // Must capture BOTH enclosing parallel axes `B` and `KV` in outer-to-inner order.
        let axes = alloc.privatization.enclosing_axes();
        assert_eq!(
            axes,
            vec![
                ParallelAxisOrdinal::zero_based(axis_b, SymExpr::Const(ext_b)),
                ParallelAxisOrdinal::zero_based(axis_kv, SymExpr::Const(ext_kv)),
            ],
            "multi-axis privatization must preserve both enclosing parallel axes (B, KV)"
        );

        let empty_axes = HashMap::new();
        let slice_bytes = eval_sym(&alloc.slice_bytes, &empty_axes);
        let total_bytes = eval_sym(&alloc.total_bytes, &empty_axes);
        let base_bytes = eval_sym(&alloc.byte_offset, &empty_axes);
        assert_eq!(slice_bytes, 256);
        assert_eq!(
            total_bytes,
            slice_bytes * ext_b * ext_kv,
            "total_bytes must reserve slice_bytes * E_B * E_KV replicas"
        );

        // Evaluate the exact runtime byte offset for every `(b, kv)` instance and
        // prove all `E_B * E_KV = 24` instances occupy pairwise-disjoint byte
        // intervals within `[base_bytes, base_bytes + total_bytes)`.
        let outer_off_expr = alloc
            .privatization
            .outer_axes_byte_offset(&alloc.slice_bytes)
            .expect("two enclosing axes must produce a non-empty outer_axes_byte_offset");
        let inner_axis = match &alloc.privatization {
            ScratchPrivatizationMode::PerAxis { axis, .. } => *axis,
            other => panic!("expected PerAxis privatization, got {other:?}"),
        };

        let mut seen_offsets: HashSet<i64> = HashSet::new();
        for b in 0..ext_b {
            for kv in 0..ext_kv {
                let coords = HashMap::from([(axis_b, b), (axis_kv, kv)]);
                let outer_delta = eval_sym(&outer_off_expr, &coords);
                let inner_delta = coords[&inner_axis] * slice_bytes;
                let off = base_bytes + outer_delta + inner_delta;
                assert!(
                    off >= base_bytes && off + slice_bytes <= base_bytes + total_bytes,
                    "instance (b={b}, kv={kv}) offset {off} out of bounds [{base_bytes}, {})",
                    base_bytes + total_bytes
                );
                assert!(
                    seen_offsets.insert(off),
                    "instance (b={b}, kv={kv}) aliased byte offset {off}"
                );
            }
        }
        assert_eq!(seen_offsets.len(), (ext_b * ext_kv) as usize);

        // Fission the same logical loops into a producer and consumer.
        // Distinct shell IDs must not square the replication factor.
        let mut split = program.clone();
        let mut consumer = split.body.stmts[0].clone();
        consumer.0 = StmtId(6);
        let Stmt::For { body: outer, .. } = &mut consumer.1 else { unreachable!() };
        outer.stmts[0].0 = StmtId(5);
        let Stmt::For { body: inner, .. } = &mut outer.stmts[0].1 else { unreachable!() };
        inner.stmts.remove(0);
        let Stmt::For { body: outer, .. } = &mut split.body.stmts[0].1 else { unreachable!() };
        let Stmt::For { body: inner, .. } = &mut outer.stmts[0].1 else { unreachable!() };
        inner.stmts.remove(1);
        split.body.stmts.push(consumer);
        let plan = |program: &LoopProgram| plan_program_scratch_workspace(
            program, &[], &[], &[&scratch_decl], &HashSet::new(), &kernel_refs,
        );
        let split_alloc = &plan(&split).unwrap().intra_stage_allocations[0];
        assert_eq!(split_alloc.privatization, alloc.privatization);
        assert_eq!(split_alloc.total_bytes, alloc.total_bytes);
        let Stmt::For { end, .. } = &mut split.body.stmts[1].1 else { unreachable!() };
        *end = SymExpr::Const(ext_b + 1);
        assert!(matches!(plan(&split), Err(ProgramScratchWorkspaceError::InvalidParallelAxis { .. })));
    }

    #[test]
    fn per_axis_nonzero_start_and_step_map_strictly_to_zero_based_slices() {
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, PhysicalView, PureExpr, RegionValue, Stmt, StorageAccess, StorageId,
            TensorDecl, WorkDomainRecord, WorkDomainStatus,
        };

        fn eval_sym(expr: &SymExpr, axes: &HashMap<AxisId, i64>) -> i64 {
            match expr {
                SymExpr::Const(v) => *v,
                SymExpr::Axis(a) => *axes.get(a).expect("axis coordinate provided"),
                SymExpr::Add(a, b) => eval_sym(a, axes) + eval_sym(b, axes),
                SymExpr::Sub(a, b) => eval_sym(a, axes) - eval_sym(b, axes),
                SymExpr::Mul(a, b) => eval_sym(a, axes) * eval_sym(b, axes),
                SymExpr::FloorDiv(a, b) => eval_sym(a, axes) / eval_sym(b, axes),
                SymExpr::CeilDiv(a, b) => {
                    let num = eval_sym(a, axes);
                    let den = eval_sym(b, axes);
                    (num + den - 1) / den
                }
                SymExpr::Min(a, b) => eval_sym(a, axes).min(eval_sym(b, axes)),
                SymExpr::Max(a, b) => eval_sym(a, axes).max(eval_sym(b, axes)),
                other => panic!("unexpected symbolic node in test: {other:?}"),
            }
        }

        let axis_outer = AxisId(20);
        let axis_inner = AxisId(21);
        let scratch_tid = TensorId(9);
        let f32_repr = representation("f32").expect("f32 repr");

        let make_program = |outer_start: i64, outer_end: i64, outer_step: i64| {
            let scratch_decl = TensorDecl {
                id: scratch_tid,
                role: TensorRole::Scratch,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(16)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            };

            let inner_body = Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(1),
                    Stmt::Store {
                        scope: ControlScopeId(2),
                        tensor: scratch_tid,
                        indices: vec![PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::I32(0),
                        )],
                        value: PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::F32(1.0_f32.to_bits()),
                        ),
                    },
                )],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            };
            let outer_body = Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(2),
                    Stmt::For {
                        domain: WorkDomainId(2),
                        axis: axis_inner,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: Vec::new(),
                        body: inner_body,
                    },
                )],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            };
            let root_body = Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(3),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: axis_outer,
                        start: SymExpr::Const(outer_start),
                        end: SymExpr::Const(outer_end),
                        step: SymExpr::Const(outer_step),
                        parallel: true,
                        carries: Vec::new(),
                        body: outer_body,
                    },
                )],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            };
            let program = LoopProgram {
                source_hash: 0x57_0507,
                precision: PrecisionContract::default_fidelity_margin(),
                params: Vec::new(),
                tensors: vec![scratch_decl.clone()],
                work_domains: vec![
                    WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::SequentialCarry,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(1),
                        kind: WorkDomainKind::Parallel,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(2),
                        kind: WorkDomainKind::Parallel,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                ],
                use_edges: Vec::new(),
                body: root_body,
                result: RegionValue::Tuple(Vec::new()),
            };
            (program, scratch_decl)
        };

        let kernel_refs = vec![
            (HashSet::new(), HashSet::from([scratch_tid])),
            (HashSet::new(), HashSet::from([scratch_tid])),
        ];

        // Case 1: outer 5..7 (step 1), inner 0..2 (step 1) -> 4 slices reserved,
        // and all 4 (outer, inner) instances map strictly to slices 0..4 (NOT 10..13!).
        let (program, scratch_decl) = make_program(5, 7, 1);
        let ws_plan = plan_program_scratch_workspace(
            &program,
            &[],
            &[],
            &[&scratch_decl],
            &HashSet::new(),
            &kernel_refs,
        )
        .expect("non-zero-start parallel scratch planning must succeed");

        assert_eq!(ws_plan.intra_stage_allocations.len(), 1);
        let alloc = &ws_plan.intra_stage_allocations[0];
        let empty = HashMap::new();
        let slice_bytes = eval_sym(&alloc.slice_bytes, &empty);
        let total_bytes = eval_sym(&alloc.total_bytes, &empty);
        let base_bytes = eval_sym(&alloc.byte_offset, &empty);
        assert_eq!(slice_bytes, 256);
        assert_eq!(
            total_bytes,
            4 * slice_bytes,
            "outer 5..7 x inner 0..2 must reserve exactly 4 slices"
        );

        let outer_off_expr = alloc
            .privatization
            .outer_axes_byte_offset(&alloc.slice_bytes)
            .expect("outer 5..7 must produce outer_axes_byte_offset");
        let all_off_expr = alloc
            .privatization
            .all_axes_byte_offset(&alloc.slice_bytes)
            .expect("must produce all_axes_byte_offset");

        let mut slice_indices = Vec::new();
        for outer in 5..7 {
            for inner in 0..2 {
                let coords = HashMap::from([(axis_outer, outer), (axis_inner, inner)]);
                let outer_delta = eval_sym(&outer_off_expr, &coords);
                let inner_delta = inner * slice_bytes;
                let combined = outer_delta + inner_delta;
                assert_eq!(
                    combined,
                    eval_sym(&all_off_expr, &coords),
                    "outer_axes_byte_offset + inner_delta must equal all_axes_byte_offset"
                );
                assert_eq!(combined % slice_bytes, 0);
                let slice_idx = combined / slice_bytes;
                let off = base_bytes + combined;
                assert!(
                    off >= base_bytes && off + slice_bytes <= base_bytes + total_bytes,
                    "(outer={outer}, inner={inner}) mapped to slice {slice_idx} (OOB!)"
                );
                slice_indices.push(slice_idx);
            }
        }
        assert_eq!(
            slice_indices,
            vec![0, 1, 2, 3],
            "outer 5..7 x inner 0..2 must map strictly to slices 0..4, never 10..13"
        );

        // Case 2: outer 5..9 step 2 (values 5, 7) x inner 0..2 -> still 4 slices in 0..4.
        let (strided_prog, strided_decl) = make_program(5, 9, 2);
        let strided_plan = plan_program_scratch_workspace(
            &strided_prog,
            &[],
            &[],
            &[&strided_decl],
            &HashSet::new(),
            &kernel_refs,
        )
        .expect("strided parallel scratch planning must succeed");
        let s_alloc = &strided_plan.intra_stage_allocations[0];
        assert_eq!(eval_sym(&s_alloc.total_bytes, &empty), 4 * slice_bytes);
        let s_outer_expr = s_alloc
            .privatization
            .outer_axes_byte_offset(&s_alloc.slice_bytes)
            .expect("strided outer_axes_byte_offset");
        let mut strided_slices = Vec::new();
        for outer in [5i64, 7] {
            for inner in 0..2 {
                let coords = HashMap::from([(axis_outer, outer), (axis_inner, inner)]);
                let combined = eval_sym(&s_outer_expr, &coords) + inner * slice_bytes;
                strided_slices.push(combined / slice_bytes);
            }
        }
        assert_eq!(strided_slices, vec![0, 1, 2, 3]);

        // Case 3: fail closed on non-positive step (step == 0 or step == -1).
        for bad_step in [0i64, -1] {
            let (bad_prog, bad_decl) = make_program(5, 7, bad_step);
            let err = plan_program_scratch_workspace(
                &bad_prog,
                &[],
                &[],
                &[&bad_decl],
                &HashSet::new(),
                &kernel_refs,
            )
            .expect_err("non-positive step must fail closed");
            assert!(
                matches!(err, ProgramScratchWorkspaceError::InvalidParallelAxis { axis, .. } if axis == axis_outer),
                "expected InvalidParallelAxis for step={bad_step}, got {err:?}"
            );
        }
    }


    #[test]
    fn single_kernel_intra_cta_parallel_scratch_uses_per_axis_not_per_cta_or_none() {
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, PhysicalView, PureExpr, RegionValue, Stmt, StorageAccess, StorageId,
            TensorDecl, WorkDomainRecord, WorkDomainStatus,
        };
        use crate::{
            GpuAxisDim, KernelSyncProtocol, RootExecutionMode, ScheduledCoordinateMap,
            ScheduledGraph,
        };

        let f32_repr = representation("f32").expect("f32 repr");
        let scratch_tid = TensorId(42);
        let scratch_decl = TensorDecl {
            id: scratch_tid,
            role: TensorRole::Scratch,
            view: PhysicalView {
                storage: StorageId(0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(16)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };

        let make_kernel = |grid: [SymExpr; 3],
                           block: [u32; 3],
                           bindings: Vec<(AxisId, AxisBinding)>| {
            ScheduledKernel {
                graph: ScheduledGraph { nodes: Vec::new() },
                grid: DispatchGrid::Direct(grid),
                block,
                budget: ResourceBudget {
                    regs_per_thread: 32,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(32),
                },
                required_min_ctas_per_sm: 1,
                bind_requirements: Vec::new(),
                in_dispatch_wait: None,
                sync_protocol: KernelSyncProtocol::default(),
                multi_row_warp_mapping: None,
                coordinate_map: ScheduledCoordinateMap {
                    root_mode: RootExecutionMode::ParallelGrid,
                    subgroup_size: 32,
                    bindings,
                    grid_stride_domains: Vec::new(),
                },
                tile_pipeline: None,
                online_softmax_split: None,
                split_reduce: None,
                prequant_acts: Vec::new(),
                flash_attention_mma: None,
                known_head_dim_w: None,
                exact_math: false,
                has_checks: false,
                resolved_alternative: None,
                local_layout: None,
                derived_fences: Vec::new(),
                resolved_phases: Vec::new(),
                absorbed_node_stmts: std::collections::BTreeMap::new(),
            }
        };

        // Case A: Single kernel with grid=[1,1,1], block=[64,1,1] and ThreadStrided parallel loop.
        // Must NOT collapse to `None` (which would cause a 64-thread intra-CTA data race).
        let axis_t = AxisId(1);
        let prog_thread = LoopProgram {
            source_hash: 0x1001,
            precision: PrecisionContract::default_fidelity_margin(),
            params: Vec::new(),
            tensors: vec![scratch_decl.clone()],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            use_edges: Vec::new(),
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(1),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: axis_t,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(64),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: Vec::new(),
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: Vec::new(),
                            stmts: vec![(
                                StmtId(2),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: scratch_tid,
                                    indices: vec![PureExpr::Const(
                                        seismic_lang::reference_math::ReferenceScalar::I32(0),
                                    )],
                                    value: PureExpr::Const(
                                        seismic_lang::reference_math::ReferenceScalar::F32(
                                            1.0_f32.to_bits(),
                                        ),
                                    ),
                                },
                            )],
                            yields: Vec::new(),
                            local_scratches: Vec::new(),
                        },
                    },
                )],
                yields: Vec::new(),
                            local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
        };

        let kernel_thread = make_kernel(
            [SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)],
            [64, 1, 1],
            vec![(
                axis_t,
                AxisBinding::ThreadStrided {
                    block_x: 64,
                    extent: SymExpr::Const(64),
                },
            )],
        );
        let kernel_refs = vec![(HashSet::new(), HashSet::from([scratch_tid]))];
        let ws_a = plan_program_scratch_workspace(
            &prog_thread,
            &[],
            &[&kernel_thread],
            &[&scratch_decl],
            &HashSet::new(),
            &kernel_refs,
        )
        .expect("Case A workspace planning must succeed");
        let alloc_a = &ws_a.intra_stage_allocations[0];
        assert!(
            matches!(
                alloc_a.privatization,
                ScratchPrivatizationMode::PerAxis { axis, .. } if axis == axis_t
            ),
            "ThreadStrided single-kernel scratch must use PerAxis, got {:?}",
            alloc_a.privatization
        );
        assert_eq!(alloc_a.total_bytes, SymExpr::Const(64 * 256));

        // Case B: Single kernel with grid=[4,1,1], nested [CtaDirect(X, 4), WarpTiled(4)].
        // Must NOT collapse to `PerCta { grid: [4,1,1] }` (would race across warps within CTA).
        let axis_cta = AxisId(2);
        let axis_warp = AxisId(3);
        let prog_nested = LoopProgram {
            source_hash: 0x1002,
            precision: PrecisionContract::default_fidelity_margin(),
            params: Vec::new(),
            tensors: vec![scratch_decl.clone()],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            use_edges: Vec::new(),
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(1),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: axis_cta,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(4),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: Vec::new(),
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: Vec::new(),
                            stmts: vec![(
                                StmtId(2),
                                Stmt::For {
                                    domain: WorkDomainId(2),
                                    axis: axis_warp,
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(4),
                                    step: SymExpr::Const(1),
                                    parallel: true,
                                    carries: Vec::new(),
                                    body: Block {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(2),
                                        params: Vec::new(),
                                        stmts: vec![(
                                            StmtId(3),
                                            Stmt::Store {
                                                scope: ControlScopeId(2),
                                                tensor: scratch_tid,
                                                indices: vec![PureExpr::Const(
                                                    seismic_lang::reference_math::ReferenceScalar::I32(0),
                                                )],
                                                value: PureExpr::Const(
                                                    seismic_lang::reference_math::ReferenceScalar::F32(
                                                        1.0_f32.to_bits(),
                                                    ),
                                                ),
                                            },
                                        )],
                                        yields: Vec::new(),
                                        local_scratches: Vec::new(),
                                    },
                                },
                            )],
                            yields: Vec::new(),
                                        local_scratches: Vec::new(),
                        },
                    },
                )],
                yields: Vec::new(),
                                        local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
        };

        let kernel_nested = make_kernel(
            [SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)],
            [128, 1, 1],
            vec![
                (
                    axis_cta,
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(4),
                    },
                ),
                (
                    axis_warp,
                    AxisBinding::WarpTiled {
                        subgroup_size: 32,
                        items_per_warp: 1,
                        extent: SymExpr::Const(4),
                    },
                ),
            ],
        );
        let ws_b = plan_program_scratch_workspace(
            &prog_nested,
            &[],
            &[&kernel_nested],
            &[&scratch_decl],
            &HashSet::new(),
            &kernel_refs,
        )
        .expect("Case B workspace planning must succeed");
        let alloc_b = &ws_b.intra_stage_allocations[0];
        assert_eq!(
            alloc_b.privatization.enclosing_axes(),
            vec![
                ParallelAxisOrdinal::zero_based(axis_cta, SymExpr::Const(4)),
                ParallelAxisOrdinal::zero_based(axis_warp, SymExpr::Const(4)),
            ],
            "Nested CtaDirect + WarpTiled must preserve both axes in PerAxis"
        );
        assert_eq!(alloc_b.total_bytes, SymExpr::Const(16 * 256));

        // Case C (positive control): Single kernel with enclosing axis proven CtaDirect(X, 4)
        // cleanly uses `PerCta { grid: [4, 1, 1] }`.
        let kernel_cta_only = make_kernel(
            [SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)],
            [128, 1, 1],
            vec![(
                axis_t,
                AxisBinding::CtaDirect {
                    dim: GpuAxisDim::X,
                    extent: SymExpr::Const(4),
                },
            )],
        );
        let ws_c = plan_program_scratch_workspace(
            &prog_thread,
            &[],
            &[&kernel_cta_only],
            &[&scratch_decl],
            &HashSet::new(),
            &kernel_refs,
        )
        .expect("Case C workspace planning must succeed");
        assert_eq!(
            ws_c.intra_stage_allocations[0].privatization,
            ScratchPrivatizationMode::PerCta {
                grid: [SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)],
            }
        );
        assert_eq!(ws_c.intra_stage_allocations[0].exclusive_launch, Some(0));

        // Identical CTA coordinates do not share memory across launches.
        // Only complete reference information can prove an exclusive owner.
        let touches = kernel_refs[0].clone();
        for (refs, expected) in [
            (vec![touches.clone(), touches.clone()], None),
            (vec![Default::default(), touches.clone()], Some(1)),
            (vec![touches], None),
        ] {
            let workspace = plan_program_scratch_workspace(
                &prog_thread,
                &[],
                &[&kernel_cta_only, &kernel_cta_only],
                &[&scratch_decl],
                &HashSet::new(),
                &refs,
            )
            .expect("two-launch workspace");
            assert_eq!(workspace.intra_stage_allocations[0].exclusive_launch, expected);
        }
    }


    #[test]
    fn loop_local_dynamic_scratch_extent_bounds_program_workspace_and_footprint() {
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole,
            WorkDomainId,
        };

        let history_tid = TensorId(0);
        let scratch_tid = TensorId(1);
        let loop_local_len = ValId(397);
        let dyn_ext = SymExpr::Param(loop_local_len);
        let lo_val = ValId(395);

        let make_view = |id: u32, extents: Vec<SymExpr>| PhysicalView {
            storage: StorageId(id),
            repr: dense(DType::F32),
            decoded_dtype: DType::F32,
            extents,
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        };

        // Unconditional `load(history[lo + i])` inside `for i in 0..ValId(397)`
        // (matching `attention_update` slicing `history_key[lo : hi]`).
        let program = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                TensorDecl {
                    id: history_tid,
                    role: TensorRole::Input,
                    view: make_view(0, vec![SymExpr::Const(128)]),
                },
                TensorDecl {
                    id: scratch_tid,
                    role: TensorRole::Scratch,
                    view: make_view(1, vec![dyn_ext.clone()]),
                },
            ],
            work_domains: vec![],
            use_edges: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: dyn_ext.clone(),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![
                                (
                                    StmtId(1),
                                    Stmt::Load {
                                        dst: ValId(1),
                                        tensor: history_tid,
                                        indices: vec![PureExpr::Binary {
                                            op: PureBinaryOp::Add,
                                            lhs: Box::new(PureExpr::Val(lo_val)),
                                            rhs: Box::new(PureExpr::Axis(AxisId(0))),
                                            dtype: DType::U32,
                                        }],
                                        dtype: DType::F32,
                                        scope: ControlScopeId(1),
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(2),
                                    Stmt::Store {
                                        tensor: scratch_tid,
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        value: PureExpr::Val(ValId(1)),
                                        scope: ControlScopeId(1),
                                    },
                                ),
                            ],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                    },
                )],
                yields: vec![],
                            local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(vec![]),
            precision: PrecisionContract::default_fidelity_margin(),
        };

        let entry_params = HashSet::new();
        assert!(
            !sym_is_dispatch_resolvable(&dyn_ext, &entry_params, &program.tensors),
            "loop-local Param(ValId(397)) must not be dispatch-resolvable"
        );

        // 1. `plan_program_scratch_workspace` must produce a dispatch-resolvable
        //    `total_workspace_bytes` with zero unresolved loop-local `Param`s.
        let packed_scratch: Vec<&TensorDecl> = program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let ws_plan = plan_program_scratch_workspace(
            &program,
            &[],
            &[],
            &packed_scratch,
            &HashSet::new(),
            &[],
        )
        .expect("workspace plan must bound loop-local scratch extent");
        assert!(ws_plan.workspace_allocated);
        assert!(
            sym_is_dispatch_resolvable(
                &ws_plan.total_workspace_bytes,
                &entry_params,
                &program.tensors
            ),
            "total_workspace_bytes must be dispatch-resolvable with zero loop-local Params: {:?}",
            ws_plan.total_workspace_bytes
        );

        // 2. `ValFootprint::from_tensor_decl`
        //    must likewise bound the scratch tensor footprint via the single owner.
        let scratch_fp = ValFootprint::from_tensor_decl(
            &program, &program.tensors[1], ValueReplicationScope::Cta,
        );
        let fp_bytes = scratch_fp.symbolic_byte_len();
        assert!(
            sym_is_dispatch_resolvable(&fp_bytes, &entry_params, &program.tensors),
            "ValFootprint symbolic_byte_len must be dispatch-resolvable: {fp_bytes:?}"
        );

        // 3. `scratch_slice_bytes` must resolve to the same bounded source extent.
        let slice_bytes = scratch_slice_bytes(&program, &program.tensors[1])
            .expect("scratch_slice_bytes must resolve");
        assert!(
            sym_is_dispatch_resolvable(&slice_bytes, &entry_params, &program.tensors),
            "scratch_slice_bytes must be dispatch-resolvable: {slice_bytes:?}"
        );
    }

    #[test]
    fn conditional_if_load_does_not_falsely_bound_dynamic_scratch_extent() {
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole,
            WorkDomainId,
        };

        let input4_tid = TensorId(0);
        let scratch_tid = TensorId(1);
        let dyn_ext = SymExpr::Param(ValId(500));

        let make_view = |id: u32, ext: SymExpr| PhysicalView {
            storage: StorageId(id),
            repr: dense(DType::F32),
            decoded_dtype: DType::F32,
            extents: vec![ext],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        };

        // Regression test for AS-13: `for i in 0..E { if i < 4 { load(input4[i]) }; store(scratch[i]) }`
        // MUST NOT infer upper bound `4` for `E`!
        let guarded_program = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                TensorDecl {
                    id: input4_tid,
                    role: TensorRole::Input,
                    view: make_view(0, SymExpr::Const(4)),
                },
                TensorDecl {
                    id: scratch_tid,
                    role: TensorRole::Scratch,
                    view: make_view(1, dyn_ext.clone()),
                },
            ],
            work_domains: vec![],
            use_edges: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: dyn_ext.clone(),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![
                                (
                                    StmtId(1),
                                    Stmt::If {
                                        cond: PureExpr::Binary {
                                            op: PureBinaryOp::Lt,
                                            lhs: Box::new(PureExpr::Axis(AxisId(0))),
                                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(4))),
                                            dtype: DType::Bool,
                                        },
                                        then_block: Block {
                                            scope: ControlScopeId(2),
                                            domain: WorkDomainId(1),
                                            params: vec![],
                                            stmts: vec![(
                                                StmtId(2),
                                                Stmt::Load {
                                                    dst: ValId(1),
                                                    tensor: input4_tid,
                                                    indices: vec![PureExpr::Axis(AxisId(0))],
                                                    dtype: DType::F32,
                                                    scope: ControlScopeId(2),
                                                    component: None,
                                                },
                                            )],
                                            yields: vec![],
                                            local_scratches: Vec::new(),
                                        },
                                        else_block: Block {
                                            scope: ControlScopeId(3),
                                            domain: WorkDomainId(1),
                                            params: vec![],
                                            stmts: vec![],
                                            yields: vec![],
                                            local_scratches: Vec::new(),
                                        },
                                        joins: vec![],
                                    },
                                ),
                                (
                                    StmtId(3),
                                    Stmt::Store {
                                        tensor: scratch_tid,
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        value: PureExpr::Const(ReferenceScalar::F32(0)),
                                        scope: ControlScopeId(1),
                                    },
                                ),
                            ],
                            yields: vec![],
                                            local_scratches: Vec::new(),
                        },
                    },
                )],
                yields: vec![],
                                            local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(vec![]),
            precision: PrecisionContract::default_fidelity_margin(),
        };

        let err = scratch_slice_bytes(&guarded_program, &guarded_program.tensors[1])
            .expect_err("conditional `if i < 4 { load(input4[i]) }` must NOT bound E to 4");
        assert!(
            err.contains("unbounded dynamic scratch extent"),
            "unexpected error: {err}"
        );

        let packed_scratch: Vec<&TensorDecl> = guarded_program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let ws_err = plan_program_scratch_workspace(
            &guarded_program,
            &[],
            &[],
            &packed_scratch,
            &HashSet::new(),
            &[],
        )
        .expect_err("workspace planner must fail closed when only guarded load exists");
        assert!(
            ws_err
                .to_string()
                .contains("unbounded dynamic scratch extent"),
            "unexpected workspace error: {ws_err}"
        );
    }

    #[test]
    fn non_unit_step_and_potentially_empty_nested_loop_fail_closed() {
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
            RegionParam, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl,
            TensorRole, WorkDomainId,
        };

        let input4_tid = TensorId(0);
        let scratch_tid = TensorId(1);
        let dyn_ext = SymExpr::Param(ValId(500));
        let runtime_j = SymExpr::Param(ValId(501));

        let make_view = |id: u32, ext: SymExpr| PhysicalView {
            storage: StorageId(id),
            repr: dense(DType::F32),
            decoded_dtype: DType::F32,
            extents: vec![ext],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        };

        let make_program = |outer_step: SymExpr, inner_end: Option<SymExpr>| LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Scalar(ValId(501), DType::U32)],
            tensors: vec![
                TensorDecl {
                    id: input4_tid,
                    role: TensorRole::Input,
                    view: make_view(0, SymExpr::Const(4)),
                },
                TensorDecl {
                    id: scratch_tid,
                    role: TensorRole::Scratch,
                    view: make_view(1, dyn_ext.clone()),
                },
            ],
            work_domains: vec![],
            use_edges: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: dyn_ext.clone(),
                        step: outer_step,
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: match inner_end {
                                Some(j_end) => vec![(
                                    StmtId(1),
                                    Stmt::For {
                                        domain: WorkDomainId(2),
                                        axis: AxisId(1),
                                        start: SymExpr::Const(0),
                                        end: j_end,
                                        step: SymExpr::Const(1),
                                        parallel: false,
                                        carries: vec![],
                                        body: Block {
                                            scope: ControlScopeId(2),
                                            domain: WorkDomainId(2),
                                            params: vec![],
                                            stmts: vec![(
                                                StmtId(2),
                                                Stmt::Load {
                                                    dst: ValId(1),
                                                    tensor: input4_tid,
                                                    indices: vec![PureExpr::Axis(AxisId(0))],
                                                    dtype: DType::F32,
                                                    scope: ControlScopeId(2),
                                                    component: None,
                                                },
                                            )],
                                            yields: vec![],
                                            local_scratches: Vec::new(),
                                        },
                                    },
                                )],
                                None => vec![(
                                    StmtId(1),
                                    Stmt::Load {
                                        dst: ValId(1),
                                        tensor: input4_tid,
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        dtype: DType::F32,
                                        scope: ControlScopeId(1),
                                        component: None,
                                    },
                                )],
                            },
                            yields: vec![],
                                            local_scratches: Vec::new(),
                        },
                    },
                )],
                yields: vec![],
                                            local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(vec![]),
            precision: PrecisionContract::default_fidelity_margin(),
        };

        // Regression test for AS-17 (case 1): `for i in 0..E step 2 { load(input4[i]) }`
        // must fail closed because non-unit step does not bound `E`.
        let step2_prog = make_program(SymExpr::Const(2), None);
        let step2_err = scratch_slice_bytes(&step2_prog, &step2_prog.tensors[1])
            .expect_err("step=2 loop must NOT bound dynamic extent E");
        assert!(
            step2_err.contains("unbounded dynamic scratch extent"),
            "unexpected error: {step2_err}"
        );

        // Regression test for AS-17 (case 2): `for i in 0..E { for j in 0..J { load(input4[i]) } }`
        // must fail closed because runtime `J` could be `0`.
        let dyn_nested_prog = make_program(SymExpr::Const(1), Some(runtime_j));
        let nested_err = scratch_slice_bytes(&dyn_nested_prog, &dyn_nested_prog.tensors[1])
            .expect_err("potentially-empty nested loop 0..J must NOT bound dynamic extent E");
        assert!(
            nested_err.contains("unbounded dynamic scratch extent"),
            "unexpected error: {nested_err}"
        );

        // Positive control: statically non-empty nested loop `0..4 step 1` inside
        // a unit-step `0..E` loop DOES prove `E <= Extent(input4, 0)`.
        let static_nested_prog = make_program(SymExpr::Const(1), Some(SymExpr::Const(4)));
        let bounded = bounded_tensor_decl_extents(&static_nested_prog, &static_nested_prog.tensors[1])
            .expect("statically non-empty nested loop must resolve upper bound");
        assert_eq!(
            bounded,
            vec![SymExpr::Extent {
                tensor: input4_tid,
                axis: 0,
            }]
        );
    }

    #[test]
    fn conditional_if_with_sibling_access_does_not_bound_dynamic_scratch_extent() {
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole,
            WorkDomainId,
        };

        let input4_tid = TensorId(0);
        let input16_tid = TensorId(1);
        let scratch_tid = TensorId(2);
        let dyn_ext = SymExpr::Param(ValId(500));

        let make_view = |id: u32, ext: SymExpr| PhysicalView {
            storage: StorageId(id),
            repr: dense(DType::F32),
            decoded_dtype: DType::F32,
            extents: vec![ext],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        };

        let make_if_stmt = |stmt_id: u32| {
            (
                StmtId(stmt_id),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: PureBinaryOp::Le,
                        lhs: Box::new(PureExpr::Val(ValId(500))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(4))),
                        dtype: DType::Bool,
                    },
                    then_block: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![(
                            StmtId(stmt_id + 1),
                            Stmt::For {
                                domain: WorkDomainId(1),
                                axis: AxisId(0),
                                start: SymExpr::Const(0),
                                end: dyn_ext.clone(),
                                step: SymExpr::Const(1),
                                parallel: false,
                                carries: vec![],
                                body: Block {
                                    scope: ControlScopeId(2),
                                    domain: WorkDomainId(1),
                                    params: vec![],
                                    stmts: vec![
                                        (
                                            StmtId(stmt_id + 2),
                                            Stmt::Load {
                                                dst: ValId(1),
                                                tensor: input4_tid,
                                                indices: vec![PureExpr::Axis(AxisId(0))],
                                                dtype: DType::F32,
                                                scope: ControlScopeId(2),
                                                component: None,
                                            },
                                        ),
                                        (
                                            StmtId(stmt_id + 3),
                                            Stmt::Store {
                                                tensor: scratch_tid,
                                                indices: vec![PureExpr::Axis(AxisId(0))],
                                                value: PureExpr::Val(ValId(1)),
                                                scope: ControlScopeId(2),
                                            },
                                        ),
                                    ],
                                    yields: vec![],
                                    local_scratches: Vec::new(),
                                },
                            },
                        )],
                        yields: vec![],
                                    local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    joins: vec![],
                },
            )
        };

        let make_sibling_store_loop = |stmt_id: u32, load_tid: Option<TensorId>| {
            let mut body_stmts = Vec::new();
            let store_val = if let Some(tid) = load_tid {
                body_stmts.push((
                    StmtId(stmt_id + 1),
                    Stmt::Load {
                        dst: ValId(2),
                        tensor: tid,
                        indices: vec![PureExpr::Axis(AxisId(1))],
                        dtype: DType::F32,
                        scope: ControlScopeId(4),
                        component: None,
                    },
                ));
                PureExpr::Val(ValId(2))
            } else {
                PureExpr::Const(ReferenceScalar::F32(0))
            };
            body_stmts.push((
                StmtId(stmt_id + 2),
                Stmt::Store {
                    tensor: scratch_tid,
                    indices: vec![PureExpr::Axis(AxisId(1))],
                    value: store_val,
                    scope: ControlScopeId(4),
                },
            ));
            (
                StmtId(stmt_id),
                Stmt::For {
                    domain: WorkDomainId(2),
                    axis: AxisId(1),
                    start: SymExpr::Const(0),
                    end: dyn_ext.clone(),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(4),
                        domain: WorkDomainId(2),
                        params: vec![],
                        stmts: body_stmts,
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
            )
        };

        let make_program = |stmts: Vec<(StmtId, Stmt)>| LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                TensorDecl {
                    id: input4_tid,
                    role: TensorRole::Input,
                    view: make_view(0, SymExpr::Const(4)),
                },
                TensorDecl {
                    id: input16_tid,
                    role: TensorRole::Input,
                    view: make_view(1, SymExpr::Const(16)),
                },
                TensorDecl {
                    id: scratch_tid,
                    role: TensorRole::Scratch,
                    view: make_view(2, dyn_ext.clone()),
                },
            ],
            work_domains: vec![],
            use_edges: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts,
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(vec![]),
            precision: PrecisionContract::default_fidelity_margin(),
        };

        // Regression test for AS-20:
        // `if E <= 4 { for i in 0..E { load input4[i]; store t[i] } }; for i in 0..E { store t[i] }`
        // MUST NOT infer bound `4` because `t` is also accessed in a sibling statement!
        let witness = make_program(vec![make_if_stmt(0), make_sibling_store_loop(10, None)]);
        let err = scratch_slice_bytes(&witness, &witness.tensors[2])
            .expect_err("sibling access after `if E <= 4` must NOT infer bound 4");
        assert!(
            err.contains("unbounded dynamic scratch extent"),
            "unexpected error: {err}"
        );

        // Nested `for outer in 0..2 { if E <= 4 { ... t ... } }; for i in 0..E { store t[i] }`
        // MUST ALSO fail closed because an outer sibling accesses `t`.
        let nested_witness = make_program(vec![
            (
                StmtId(20),
                Stmt::For {
                    domain: WorkDomainId(3),
                    axis: AxisId(2),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(2),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(5),
                        domain: WorkDomainId(3),
                        params: vec![],
                        stmts: vec![make_if_stmt(0)],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
            ),
            make_sibling_store_loop(10, None),
        ]);
        let nested_err = scratch_slice_bytes(&nested_witness, &nested_witness.tensors[2])
            .expect_err("outer sibling access must prevent descending into nested `if E <= 4`");
        assert!(
            nested_err.contains("unbounded dynamic scratch extent"),
            "unexpected nested error: {nested_err}"
        );

        // When an unconditional sibling loop loads `input16[i]`, skip the `If` and
        // accept the unconditional `input16` bound (not `input4`).
        let unconditional_fallback = make_program(vec![
            make_if_stmt(0),
            make_sibling_store_loop(10, Some(input16_tid)),
        ]);
        let bounded = bounded_tensor_decl_extents(
            &unconditional_fallback,
            &unconditional_fallback.tensors[2],
        )
        .expect("unconditional sibling loop must provide valid bound");
        assert_eq!(
            bounded,
            vec![SymExpr::Extent {
                tensor: input16_tid,
                axis: 0,
            }]
        );

        // Positive control: when `t` is exclusively accessed inside `if E <= 4`
        // (zero sibling or else-branch accesses), bound `input4` IS sound.
        let exclusive_if = make_program(vec![make_if_stmt(0)]);
        let exclusive_bounded =
            bounded_tensor_decl_extents(&exclusive_if, &exclusive_if.tensors[2])
                .expect("exclusive single-branch `if` must still resolve bound");
        assert_eq!(
            exclusive_bounded,
            vec![SymExpr::Extent {
                tensor: input4_tid,
                axis: 0,
            }]
        );
    }


    #[test]
    fn eval_static_sym_const_handles_div_minmax_and_self_referential_short_circuit() {
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{PhysicalView, StorageAccess, StorageId};

        let f32_repr = dense(DType::F32);
        let tensors = vec![TensorDecl {
            id: TensorId(0),
            view: PhysicalView {
                storage: StorageId(0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![
                    SymExpr::Extent {
                        tensor: TensorId(0),
                        axis: 0,
                    },
                    SymExpr::Const(16),
                ],
                strides: vec![SymExpr::Const(16), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceRead,
                slab: None,
            },
            role: TensorRole::Input,
        }];

        // FloorDiv(Extent(0, 1), Const(4)) -> 16 / 4 = 4
        let floor_div = SymExpr::FloorDiv(
            Box::new(SymExpr::Extent {
                tensor: TensorId(0),
                axis: 1,
            }),
            Box::new(SymExpr::Const(4)),
        );
        assert_eq!(eval_static_sym_const(&floor_div, &tensors, 8), Some(4));
        assert!(sym_loop_statically_non_empty(
            &SymExpr::Const(0),
            &floor_div,
            &SymExpr::Const(1),
            &tensors
        ));

        // CeilDiv positive, negative, and non-positive divisor guards
        let ceil_div = SymExpr::CeilDiv(
            Box::new(SymExpr::Add(
                Box::new(SymExpr::Extent {
                    tensor: TensorId(0),
                    axis: 1,
                }),
                Box::new(SymExpr::Const(1)),
            )),
            Box::new(SymExpr::Const(4)),
        );
        assert_eq!(eval_static_sym_const(&ceil_div, &tensors, 8), Some(5));
        assert_eq!(
            eval_static_sym_const(
                &SymExpr::FloorDiv(Box::new(SymExpr::Const(16)), Box::new(SymExpr::Const(0))),
                &tensors,
                8
            ),
            None
        );
        assert_eq!(
            eval_static_sym_const(
                &SymExpr::FloorDiv(Box::new(SymExpr::Const(16)), Box::new(SymExpr::Const(-4))),
                &tensors,
                8
            ),
            None
        );
        assert_eq!(
            eval_static_sym_const(
                &SymExpr::CeilDiv(Box::new(SymExpr::Const(16)), Box::new(SymExpr::Const(0))),
                &tensors,
                8
            ),
            None
        );

        // Max / Min
        let max_expr = SymExpr::Max(
            Box::new(SymExpr::Extent {
                tensor: TensorId(0),
                axis: 1,
            }),
            Box::new(SymExpr::Const(32)),
        );
        let min_expr = SymExpr::Min(
            Box::new(SymExpr::Extent {
                tensor: TensorId(0),
                axis: 1,
            }),
            Box::new(SymExpr::Const(8)),
        );
        assert_eq!(eval_static_sym_const(&max_expr, &tensors, 8), Some(32));
        assert_eq!(eval_static_sym_const(&min_expr, &tensors, 8), Some(8));

        // Self-referential Extent(0, 0) short-circuits immediately without burning depth
        let self_ext = SymExpr::Extent {
            tensor: TensorId(0),
            axis: 0,
        };
        assert_eq!(eval_static_sym_const(&self_ext, &tensors, 1), None);
        assert_eq!(eval_static_sym_const(&self_ext, &tensors, 8), None);
        assert!(!sym_loop_statically_non_empty(
            &SymExpr::Const(0),
            &self_ext,
            &SymExpr::Const(1),
            &tensors
        ));
    }

    #[test]
    fn find_dynamic_extent_upper_bound_rejects_zero_trip_outer_for_and_repack_sibling() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            ControlScopeId, PhysicalView, PureExpr, RepackOp, StorageAccess, StorageId, StmtId,
            WorkDomainId,
        };

        let f32_repr = dense(DType::F32);
        let input4 = TensorId(0);
        let scratch = TensorId(1);
        let dst = TensorId(2);
        let dyn_e = SymExpr::Param(ValId(10));
        let dyn_j = SymExpr::Param(ValId(11));

        let make_decl = |id: TensorId, ext: SymExpr, role: TensorRole| TensorDecl {
            id,
            view: PhysicalView {
                storage: StorageId(id.0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![ext],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role,
        };
        let tensors = vec![
            make_decl(input4, SymExpr::Const(4), TensorRole::Input),
            make_decl(scratch, dyn_e.clone(), TensorRole::Scratch),
            make_decl(dst, dyn_e.clone(), TensorRole::Output),
        ];
        let entry_params = HashSet::new();

        let inner_load_loop = (
            StmtId(1),
            Stmt::For {
                axis: AxisId(1),
                start: SymExpr::Const(0),
                end: dyn_e.clone(),
                step: SymExpr::Const(1),
                parallel: false,
                domain: WorkDomainId(1),
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![(
                        StmtId(2),
                        Stmt::Load {
                            scope: ControlScopeId(1),
                            dst: ValId(20),
                            dtype: DType::F32,
                            tensor: input4,
                            indices: vec![PureExpr::Axis(AxisId(1))],
                            component: None,
                        },
                    )],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
        );

        let outer_zero_trip_for = (
            StmtId(0),
            Stmt::For {
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: dyn_j.clone(),
                step: SymExpr::Const(1),
                parallel: false,
                domain: WorkDomainId(0),
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![inner_load_loop.clone()],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
        );

        // 1. Zero-trip enclosing `for j in 0..J` followed by an unconditional sibling
        //    accessing `scratch` via `Stmt::Store` must NOT infer bound 4.
        let sibling_store_loop = (
            StmtId(3),
            Stmt::For {
                axis: AxisId(2),
                start: SymExpr::Const(0),
                end: dyn_e.clone(),
                step: SymExpr::Const(1),
                parallel: false,
                domain: WorkDomainId(2),
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(2),
                    domain: WorkDomainId(2),
                    params: vec![],
                    stmts: vec![(
                        StmtId(4),
                        Stmt::Store {
                            scope: ControlScopeId(2),
                            tensor: scratch,
                            indices: vec![PureExpr::Axis(AxisId(2))],
                            value: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                        },
                    )],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            },
        );
        let root_with_store = Block {
            scope: ControlScopeId(10),
            domain: WorkDomainId(10),
            params: vec![],
            stmts: vec![outer_zero_trip_for.clone(), sibling_store_loop],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        assert_eq!(
            find_dynamic_extent_upper_bound(&root_with_store, scratch, &dyn_e, &entry_params, &tensors),
            None,
            "runtime-0 outer For with sibling scratch access must not infer bound 4"
        );

        // 2. Post-branch `Stmt::Repack` referencing `scratch` must be recognized as a
        //    sibling access and block descending into a conditional `Stmt::If` or
        //    zero-trip `Stmt::For`.
        let sibling_repack = (
            StmtId(5),
            Stmt::Repack {
                scope: ControlScopeId(10),
                op: RepackOp::Identity(f32_repr),
                src: scratch,
                dst,
                src_batch_indices: vec![],
                src_byte_offset: None,
                dst_batch_indices: vec![],
                row_unit: None,
                k_unit: PureExpr::Const(ReferenceScalar::I32(0)),
            },
        );
        assert!(stmt_accesses_tensor(&sibling_repack.1, scratch));
        assert!(stmt_accesses_tensor(&sibling_repack.1, dst));
        let root_with_repack = Block {
            scope: ControlScopeId(10),
            domain: WorkDomainId(10),
            params: vec![],
            stmts: vec![outer_zero_trip_for, sibling_repack],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        assert_eq!(
            find_dynamic_extent_upper_bound(&root_with_repack, scratch, &dyn_e, &entry_params, &tensors),
            None,
            "sibling Stmt::Repack referencing scratch must block zero-trip outer For bound"
        );
    }



    #[test]
    fn as36_mixed_per_axis_and_per_cta_repacks_offsets_without_cta_collision() {
        use crate::{
            AxisBinding, DispatchGrid, KernelSyncProtocol, RootExecutionMode,
            ScheduledCoordinateMap, ScheduledGraph, ScheduledKernel,
        };
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr, RegionValue,
            Stmt, StorageAccess, StorageId, TensorDecl, TensorRole, WorkDomainKind,
            WorkDomainRecord, WorkDomainStatus,
        };

        // Exact 3-slot collision case from AS-36:
        // Three simultaneous 256-byte Cta-scoped scratch slots in one DagScratchPlan:
        //   - A (TensorId(10)) @ offset 0   (survives as PerCta)
        //   - B (TensorId(11)) @ offset 256 (promoted to PerAxis on `row`, extent 4)
        //   - C (TensorId(12)) @ offset 512 (survives as PerCta)
        // Across `num_ctas = 2`, CTA 0 and CTA 1 MUST NOT collide at byte 512
        // (and all (cta, slot) + (axis, B) byte ranges must be pairwise disjoint).
        let f32_repr = representation("f32").expect("f32 repr");
        let tid_a = TensorId(10);
        let tid_b = TensorId(11);
        let tid_c = TensorId(12);
        let row_axis = AxisId(0);
        let rows_const = 4i64;
        let num_ctas = 2i64;
        let slice_bytes = 256i64;

        let make_scratch_decl = |id: TensorId, storage: u32| TensorDecl {
            id,
            role: TensorRole::Scratch,
            view: PhysicalView {
                storage: StorageId(storage),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(64)], // 64 * 4B = 256B
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };

        let decl_a = make_scratch_decl(tid_a, 10);
        let decl_b = make_scratch_decl(tid_b, 11);
        let decl_c = make_scratch_decl(tid_c, 12);

        // A and C are accessed at root scope (no enclosing parallel axis -> stay PerCta);
        // B is accessed ONLY inside the parallel `row` loop -> promoted to PerAxis across launches.
        let program = LoopProgram {
            source_hash: 0xA536,
            precision: PrecisionContract::default_fidelity_margin(),
            params: Vec::new(),
            tensors: vec![decl_a.clone(), decl_b.clone(), decl_c.clone()],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            use_edges: Vec::new(),
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: tid_a,
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: tid_c,
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::For {
                            axis: row_axis,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(rows_const),
                            step: SymExpr::Const(1),
                            parallel: true,
                            domain: WorkDomainId(1),
                            carries: Vec::new(),
                            body: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: Vec::new(),
                                stmts: vec![(
                                    StmtId(3),
                                    Stmt::Store {
                                        scope: ControlScopeId(1),
                                        tensor: tid_b,
                                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                        value: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                                    },
                                )],
                                yields: Vec::new(),
                                local_scratches: Vec::new(),
                            },
                        },
                    ),
                ],
                yields: Vec::new(),
                                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
        };

        let key_a = ScratchValueKey::Tensor(tid_a);
        let key_b = ScratchValueKey::Tensor(tid_b);
        let key_c = ScratchValueKey::Tensor(tid_c);
        let fp = ValFootprint::from_static_bytes(slice_bytes as u64, ValueReplicationScope::Cta);

        let make_alloc = |key: ScratchValueKey, off: u64| ValScratchAllocation {
            key,
            tier: ScratchTier::Global,
            producer_stage: 0,
            producer_launch: 0,
            footprint: fp.clone(),
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(off, slice_bytes as u64, slice_bytes as u64)),
            byte_offset: off,
            byte_len: slice_bytes as u64,
            aligned_bytes: slice_bytes as u64,
        };

        let mut allocations = HashMap::new();
        allocations.insert(key_a, make_alloc(key_a, 0));
        allocations.insert(key_b, make_alloc(key_b, 256));
        allocations.insert(key_c, make_alloc(key_c, 512));

        let all_keys = vec![key_a, key_b, key_c];
        let dag_plan = DagScratchPlan {
            allocations,
            val_tensors: HashMap::new(),
            group_boundaries: vec![
                GroupLiveBoundary {
                    launch_idx: 0,
                    stage_indices: vec![0],
                    live_ins: Vec::new(),
                    live_outs: all_keys.clone(),
                    internal_vals: Vec::new(),
                },
                GroupLiveBoundary {
                    launch_idx: 1,
                    stage_indices: vec![1],
                    live_ins: all_keys,
                    live_outs: Vec::new(),
                    internal_vals: Vec::new(),
                },
            ],
            launch_staging_smem_bytes: vec![0, 0],
            launch_smem_bytes: vec![0, 0],
            total_global_workspace_bytes: (3 * slice_bytes) as u64,
            total_workspace_bytes: SymExpr::Const(3 * slice_bytes),
            launch_fences: Vec::new(),
            launch_local_layouts: Vec::new(),
        };

        let make_kernel = |grid_x: i64| ScheduledKernel {
            graph: ScheduledGraph { nodes: Vec::new() },
            grid: DispatchGrid::Direct([
                SymExpr::Const(grid_x),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            block: [256, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: Vec::new(),
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
            coordinate_map: ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![(
                    row_axis,
                    AxisBinding::WarpTiled {
                        subgroup_size: 32,
                        items_per_warp: 1,
                        extent: SymExpr::Const(rows_const),
                    },
                )],
                grid_stride_domains: Vec::new(),
            },
            tile_pipeline: None,
        };
        let k0 = make_kernel(num_ctas);
        let k1 = make_kernel(num_ctas);
        let refs = vec![
            (HashSet::new(), HashSet::from([tid_a, tid_b, tid_c])),
            (HashSet::new(), HashSet::from([tid_a, tid_b, tid_c])),
        ];

        let ws_plan = plan_program_scratch_workspace(
            &program,
            &[dag_plan.clone()],
            &[&k0, &k1],
            &[&decl_a, &decl_b, &decl_c],
            &HashSet::new(),
            &refs,
        )
        .expect("plan_program_scratch_workspace must succeed");

        let spec = &ws_plan.launch_specs[0];
        let arena_base = match spec.global_arena_base {
            SymExpr::Const(c) => c,
            ref other => panic!("expected Const global_arena_base, got {other:?}"),
        };
        let (_, cta_stride) = match &spec.cta_privatization {
            Some((_, SymExpr::Const(s))) => (num_ctas, *s),
            other => panic!("expected Const cta_privatization stride, got {other:?}"),
        };
        assert_eq!(cta_stride, 512, "two surviving 256B PerCta slots must pack to 512B stride");

        let total_bytes = match ws_plan.total_workspace_bytes {
            SymExpr::Const(c) => c,
            ref other => panic!("expected Const total_workspace_bytes, got {other:?}"),
        };

        // Collect EVERY concrete byte range `[start, end)` for:
        // - every `(cta, slot)` for `cta in 0..num_ctas` and surviving `PerCta` slots `A`, `C`
        // - every `(row, B)` for `row in 0..rows_const` for promoted `PerAxis` slot `B`
        let mut ranges: Vec<(String, i64, i64)> = Vec::new();
        for (name, key) in [("A", key_a), ("C", key_c)] {
            let slot_off = match spec
                .slot_byte_offsets
                .get(&key)
                .unwrap_or(&dag_plan.allocations[&key].external_slot.as_ref().unwrap().byte_offset)
            {
                SymExpr::Const(c) => *c,
                other => panic!("expected Const offset for {name}, got {other:?}"),
            };
            for cta in 0..num_ctas {
                let start = arena_base + slot_off + cta * cta_stride;
                let end = start + slice_bytes;
                ranges.push((format!("cta{cta}.{name}"), start, end));
            }
        }
        assert_eq!(ws_plan.intra_stage_allocations.len(), 1);
        let b_alloc = &ws_plan.intra_stage_allocations[0];
        assert_eq!(b_alloc.tensor, tid_b);
        let b_base = match b_alloc.byte_offset {
            SymExpr::Const(c) => c,
            ref other => panic!("expected Const byte_offset for B, got {other:?}"),
        };
        for row in 0..rows_const {
            let start = b_base + row * slice_bytes;
            let end = start + slice_bytes;
            ranges.push((format!("row{row}.B"), start, end));
        }

        // Assert every range is in bounds and ALL pairs are strictly disjoint!
        for (label, start, end) in &ranges {
            assert!(
                *start >= 0 && *end <= total_bytes,
                "{label} [{start}, {end}) out of total workspace bounds [0, {total_bytes})"
            );
        }
        for i in 0..ranges.len() {
            for j in (i + 1)..ranges.len() {
                let (li, si, ei) = &ranges[i];
                let (lj, sj, ej) = &ranges[j];
                let disjoint = ei <= sj || ej <= si;
                assert!(
                    disjoint,
                    "workspace byte collision between {li} [{si}, {ei}) and {lj} [{sj}, {ej})"
                );
            }
        }
    }

    /// AS-39 witness: a 2-element tensor (`elem_count == 2`) written and read
    /// within a single lane (even when `2 <= block_threads`) must NEVER be placed
    /// in `ScratchTier::Registers`, and `verify_partition_and_scratch_plan` must
    /// reject it if forced to `ScratchTier::Registers`.


    #[test]
    fn as62_partial_write_through_rejects_live_in_scratch_written_by_earlier_launch() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr, RegionValue,
            Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole, WorkDomainId,
            WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let f32_repr = registry::dense(DType::F32);
        let qt_tid = TensorId(0);
        let m_tid = TensorId(1);
        let l_tid = TensorId(2);
        let acc_tid = TensorId(3);

        let decl_f32 = |id: TensorId| TensorDecl {
            id,
            role: TensorRole::Scratch,
            view: PhysicalView {
                storage: StorageId(id.0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(16)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };

        let prog = LoopProgram {
            source_hash: 0,
            params: Vec::new(),
            tensors: vec![
                decl_f32(qt_tid),
                decl_f32(m_tid),
                decl_f32(l_tid),
                decl_f32(acc_tid),
            ],
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
            use_edges: Vec::new(),
            precision: PrecisionContract::default_fidelity_margin(),
        };

        let write_qt_block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![(
                StmtId(0),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: qt_tid,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                },
            )],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };
        let read_qt_block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![(
                StmtId(1),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(0),
                    tensor: qt_tid,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    dtype: DType::F32,
                    component: None,
                },
            )],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };

        let make_kernel = |block: Block, split: Option<crate::OnlineSoftmaxSplitSpec>| ScheduledKernel {
            graph: crate::ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ControlOrScalar { block },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 0,
                    },
                    outputs: Vec::new(),
                }],
            },
            grid: DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)]),
            block: [32, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: Vec::new(),
            in_dispatch_wait: None,
            sync_protocol: crate::KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            online_softmax_split: split,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
            coordinate_map: crate::ScheduledCoordinateMap {
                root_mode: crate::RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: Vec::new(),
                grid_stride_domains: Vec::new(),
            },
            tile_pipeline: None,
        };

        let partial_spec = crate::OnlineSoftmaxSplitSpec {
            role: crate::OnlineSoftmaxSplitRole::Partial,
            exp_base: crate::OnlineSoftmaxExpBase::Exp2,
            split_count: SymExpr::Const(2),
            outer0_extent: SymExpr::Const(1),
            outer1_extent: SymExpr::Const(1),
            split_token_axis: AxisId(0),
            m_tensor: m_tid,
            l_tensor: l_tid,
            acc_tensor: acc_tid,
            g_extent: SymExpr::Const(1),
            w_extent: SymExpr::Const(16),
            neg_inf_nan_finalizer_stmts: Vec::new(),
            split0_only_stmts: Vec::new(),
            implementation: crate::OnlineSoftmaxSplitImpl::Cooperative,
        };

        // Launch 0 writes `qt`, Launch 1 (Partial) reads `qt` (and even writes `qt` later).
        // Even if `kernel_refs` omits `qt` from Launch 0, `kernel_touches_tensor` sees Launch 0
        // writes `qt` so Launch 1 MUST NOT get a write-through SMEM allocation for `qt`!
        let k0 = make_kernel(write_qt_block.clone(), None);
        let k1 = make_kernel(write_qt_block, Some(partial_spec));
        let k2 = make_kernel(read_qt_block, None);
        let kernels = [&k0, &k1, &k2];
        let refs = vec![
            (HashSet::new(), HashSet::new()),
            (HashSet::new(), HashSet::from([qt_tid])),
            (HashSet::new(), HashSet::from([qt_tid])),
        ];

        let ws = plan_program_scratch_workspace_with_smem_cap(
            &prog,
            &[],
            &kernels,
            &[],
            &HashSet::new(),
            &refs,
            49152,
            true,
        )
        .expect("plan_program_scratch_workspace_with_smem_cap");

        assert!(
            !ws.intra_stage_shared_allocations
                .iter()
                .any(|a| a.launch_idx == 1 && a.tensor == qt_tid),
            "AS-62: live-in scratch written by earlier launch 0 must NOT get SMEM write-through in launch 1"
        );
    }

    /// AS-65 witness: 2D contraction output consumed by a 2D epilogue with
    /// non-identity column indexing (`tmp[r, 1 - c]` or `tmp[r, c ^ 1]`) MUST
    /// NOT be admitted to `ScratchTier::Registers`, whereas exact identity
    /// `tmp[r, c]` IS admitted to `ScratchTier::Registers`.

    /// AS-65r witness: when a scratch tensor has MULTIPLE reaching writers
    /// (e.g. stage 0 Contraction + stage 1 2D epilogue storing `tmp[r, 1 - c]`),
    /// EVERY writer's coordinates must be checked before admitting `ScratchTier::Registers`.

    /// m5ecmw #3 witness: shared `Bool` scratch must allocate 4-byte `u32` slots
    /// matching `ld_shared_u32` / `st_shared_u32` so elements never alias or overrun.
    #[test]
    fn m5ecmw_3_shared_bool_scratch_uses_4byte_slot_stride() {
        assert_eq!(shared_scratch_elem_bytes(seismic_lang::types::DType::Bool), 4);
        assert_eq!(shared_scratch_elem_bytes(seismic_lang::types::DType::F16), 2);
        assert_eq!(shared_scratch_elem_bytes(seismic_lang::types::DType::F32), 4);
        assert_eq!(shared_scratch_elem_bytes(seismic_lang::types::DType::U64), 8);

        let fp_bool = ValFootprint::static_bytes(1, 64, ValueReplicationScope::Cta);
        assert_eq!(fp_bool.static_byte_len(), Some(64));
        assert_eq!(
            fp_bool.static_shared_byte_len(Some(seismic_lang::types::DType::Bool)),
            Some(256),
            "m5ecmw #3: 64-element Bool scratch in shared memory requires 64 * 4 = 256 bytes"
        );
        let fp_raw = ValFootprint::from_static_bytes(8192, ValueReplicationScope::Cta);
        assert_eq!(
            fp_raw.static_shared_byte_len(Some(seismic_lang::types::DType::F16)),
            Some(8192),
            "raw byte footprint for F16 must not be scaled by 4"
        );
    }


    #[test]
    fn bounded_cta_vectors_respect_aligned_remaining_launch_storage() {
        // The live arena already contains the provider and promoted DAG scratch.
        let mut used = 26_320;
        for _ in 0..6 {
            used = bounded_cta_end(used, 256, 32_768).unwrap();
        }
        assert_eq!(used, 32_464);
        assert_eq!(bounded_cta_end(used, 256, 32_768), None);
        assert_eq!(bounded_cta_end(used + 1, 71, 32_768), Some(32_768));
        assert_eq!(bounded_cta_end(used + 1, 73, 32_768), None);
        assert_eq!(bounded_cta_end(u32::MAX, 1, u32::MAX), None);
    }

    /// m33b6x #3 witness: whole-tensor CTA shared-memory promotion for `DType::Bool`
    /// must size from `shared_scratch_elem_bytes(Bool) == 4` (256 elements -> 1024 B,
    /// NOT 256 B) and refuse promotion when `smem_cap_per_cta < 1024`.
    #[test]
    fn m33b6x_3_whole_tensor_shared_bool_promotion_uses_4byte_stride() {
        use crate::{ExecutionMapping, ScheduledGraph};
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr, RegionValue,
            Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole, WorkDomainId,
            WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let flags_tid = TensorId(0);
        let prog = LoopProgram {
            source_hash: 0,
            precision: PrecisionContract::default_fidelity_margin(),
            params: vec![],
            tensors: vec![TensorDecl {
                id: flags_tid,
                role: TensorRole::Scratch,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::Bool),
                    decoded_dtype: DType::Bool,
                    extents: vec![SymExpr::Const(256)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            }],
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::Store {
                        tensor: flags_tid,
                        indices: vec![PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::U32(0),
                        )],
                        value: PureExpr::Const(
                            seismic_lang::reference_math::ReferenceScalar::Bool(true),
                        ),
                        scope: ControlScopeId(0),
                    },
                )],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(vec![]),
            use_edges: vec![],
        };

        let kernel = ScheduledKernel {
            graph: ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![StmtId(0)],
                        parallel_output_axes: vec![],
                    },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![],
                }],
            },
            grid: DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            block: [32, 1, 1],
            budget: ResourceBudget {
                smem_bytes: 0,
                regs_per_thread: 32,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: Vec::new(),
            in_dispatch_wait: None,
            sync_protocol: crate::KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map: crate::ScheduledCoordinateMap {
                root_mode: crate::RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: Vec::new(),
                grid_stride_domains: Vec::new(),
            },
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        let krefs: Vec<(HashSet<ValId>, HashSet<TensorId>)> =
            vec![(HashSet::new(), [flags_tid].into_iter().collect())];
        let no_indirect = HashSet::new();

        let packed_decls: Vec<&TensorDecl> = prog.tensors.iter().collect();
        let plan_fits = plan_program_scratch_workspace_with_smem_cap(
            &prog,
            &[],
            &[&kernel],
            &packed_decls,
            &no_indirect,
            &krefs,
            4096,
            true,
        )
        .expect("plan fits");
        let alloc = plan_fits
            .intra_stage_shared_allocations
            .iter()
            .find(|a| a.tensor == flags_tid)
            .expect("256-elem Bool scratch must promote to SMEM when cap=4096");
        assert_eq!(
            alloc.shared_slot.byte_len, 1024,
            "m33b6x #3: 256-elem Bool whole-tensor SMEM promotion must reserve 1024 B (4 B/elem)"
        );

        let plan_tight = plan_program_scratch_workspace_with_smem_cap(
            &prog,
            &[],
            &[&kernel],
            &packed_decls,
            &no_indirect,
            &krefs,
            512,
            true,
        )
        .expect("plan tight");
        assert!(
            !plan_tight
                .intra_stage_shared_allocations
                .iter()
                .any(|a| a.tensor == flags_tid),
            "m33b6x #3: 256-elem Bool scratch (1024 B in SMEM) must NOT promote when cap=512"
        );
    }

    /// m33b6x #7 witness: when `ScratchValueKey::Ssa(val)` is backed by `TensorId(tid)`
    /// and `Tensor(tid)` is absent from `val_footprints`, `resolve_val_footprint` must
    /// consult `stage.tensor_bytes[tid]` (or fail closed) and NEVER fall back to a
    /// 4-byte scalar `Ssa(val)` entry.

    /// mnnmhv #2 witness (part B): when a producer's `ValId` is linked to a
    /// caller-owned external tensor `t_ext` AND a consumer in a later launch
    /// directly reads `ValId` as an SSA scalar, `plan_dag_scratch_with_external_tensors`
    /// must keep the scalar `Ssa(val)` cross-launch scratch slot while NEVER
    /// binding `val_tensors[val] = t_ext` (so `t_ext` is never hijacked).

    /// mnye5s #4 witness: `LaunchScratchEstimator::plan_launch_scratch_for_geometry`
    /// uses the single-owner scratch allocator (never a competing naive sum):
    /// 1. Two disjoint 32 KiB shared scratch lifetimes inside a launch reuse the
    ///    same SMEM offset via happens-before and evaluate to 32 KiB (NOT 64 KiB),
    ///    preserving multi-warp occupancy on a 48 KiB SMEM target.
    /// 2. A register-overflowing `ValueReplicationScope::Lane` value spills to
    ///    Shared and contributes its actual `threads * lane_bytes` spill bytes
    ///    (never 0).

    #[test]
    fn m4nppp_3_invocation_uniformity_tracks_extent_dependencies() {
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
            RegionParam, RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl,
            TensorId, TensorRole, ValId, WorkDomainId,
        };

        let f32_repr = seismic_lang::registry::representation("f32").unwrap();
        let make_tensor = |id: u32, role: TensorRole, ext: SymExpr| TensorDecl {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(id),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![ext],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };

        let uniform_param = ValId(1);
        let lane_val = ValId(2);
        let unseen_val = ValId(99);
        let tensors = vec![
            // External self-referential extent: invocation-uniform.
            make_tensor(
                0,
                TensorRole::Input,
                SymExpr::Extent {
                    tensor: TensorId(0),
                    axis: 0,
                },
            ),
            // Scratch whose extent depends on a parallel loop axis: NOT invocation-uniform!
            make_tensor(1, TensorRole::Scratch, SymExpr::Axis(AxisId(0))),
            // Scratch whose extent depends on a Lane-scoped SSA value: NOT invocation-uniform!
            make_tensor(2, TensorRole::Scratch, SymExpr::Param(lane_val)),
            // Scratch whose extent depends on an Invocation-scoped SSA value: invocation-uniform.
            make_tensor(3, TensorRole::Scratch, SymExpr::Param(uniform_param)),
            // Scratch whose extent depends on an unseen SSA value: fails closed to Lane!
            make_tensor(4, TensorRole::Scratch, SymExpr::Param(unseen_val)),
        ];

        let program = LoopProgram {
            source_hash: 0x53_0001,
            params: vec![RegionParam::Scalar(uniform_param, DType::I32)],
            tensors,
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(32),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(2),
                                Stmt::Let {
                                    dst: lane_val,
                                    dtype: DType::I32,
                                    expr: PureExpr::Axis(AxisId(0)),
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(0)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![],
        };

        let deps = seismic_loop_ir::analysis::LogicalDepMap::from_program(&program);
        let scope_of_ext = |tid: u32, pm: Option<&crate::LogicalParticipantMap>| {
            let dep = deps.eval_pure_expr(
                &PureExpr::Extent {
                    tensor: TensorId(tid),
                    axis: 0,
                },
                &program.tensors,
            );
            derive_physical_scope(&dep, &deps, pm)
        };

        assert_eq!(scope_of_ext(0, None), ValueReplicationScope::Invocation);
        assert_eq!(
            scope_of_ext(1, None),
            ValueReplicationScope::Lane,
            "Extent depending on parallel SymExpr::Axis must NOT be invocation-uniform"
        );
        assert_eq!(
            scope_of_ext(2, None),
            ValueReplicationScope::Lane,
            "Extent depending on Lane-scoped SymExpr::Param must NOT be invocation-uniform"
        );
        assert_eq!(scope_of_ext(3, None), ValueReplicationScope::Invocation);
        assert_eq!(
            scope_of_ext(4, None),
            ValueReplicationScope::Lane,
            "mvu2yh #3: unseen ValId must fail closed to Lane, never default to uniform"
        );

        // With a LogicalParticipantMap binding AxisId(0) to CtaDirect, both
        // AxisId(0) and lane_val derive Workgroup (Cta) uniformity strictly from
        // (LogicalDepMap, LogicalParticipantMap).
        let cta_pm = crate::LogicalParticipantMap {
            root_mode: crate::RootExecutionMode::ParallelGrid,
            grid: crate::DispatchGrid::Direct([
                SymExpr::Const(32),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            block: [32, 1, 1],
            subgroup_size: 32,
            axes: vec![crate::ParticipantAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(32),
                start: SymExpr::Const(0),
                step: SymExpr::Const(1),
                binding: crate::ParticipantBinding::CtaDirect {
                    dim: crate::GpuAxisDim::X,
                },
            }],
            coop_reduction: None,
            multi_row_warp_mapping: None,
            online_softmax_split_eligible: false,
            promoted_output_axes: vec![],
            grid_stride_domains: vec![],
        };
        assert_eq!(scope_of_ext(1, Some(&cta_pm)), ValueReplicationScope::Cta);
        assert_eq!(scope_of_ext(2, Some(&cta_pm)), ValueReplicationScope::Cta);
        assert_eq!(scope_of_ext(4, Some(&cta_pm)), ValueReplicationScope::Lane);
    }

    #[test]
    fn partial_or_conditional_scratch_writes_rejected_from_uninitialized_smem() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
            RegionParam, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl,
            TensorRole, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let f32_repr = registry::dense(DType::F32);
        let s_tid = TensorId(0);
        let cta_ax = AxisId(0);
        let d_ax = AxisId(1);
        let cond_val = ValId(10);
        let dyn_n_val = ValId(11);

        let decl_s = TensorDecl {
            id: s_tid,
            role: TensorRole::Scratch,
            view: PhysicalView {
                storage: StorageId(0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(4), SymExpr::Const(16)],
                strides: vec![SymExpr::Const(16), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };

        let prog = LoopProgram {
            source_hash: 0,
            params: vec![
                RegionParam::Scalar(cond_val, DType::Bool),
                RegionParam::Scalar(dyn_n_val, DType::I32),
            ],
            tensors: vec![decl_s],
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
            use_edges: Vec::new(),
            precision: PrecisionContract::default_fidelity_margin(),
        };

        let mk_block = |stmts: Vec<(StmtId, Stmt)>| Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts,
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };

        let store_s = |sid: u32, idx_d: PureExpr| {
            (
                StmtId(sid),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: s_tid,
                    indices: vec![PureExpr::Axis(cta_ax), idx_d],
                    value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                },
            )
        };
        let load_s = |sid: u32, idx_d: PureExpr| {
            (
                StmtId(sid),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst: ValId(sid),
                    tensor: s_tid,
                    indices: vec![PureExpr::Axis(cta_ax), idx_d],
                    dtype: DType::F32,
                    component: None,
                },
            )
        };
        let for_d = |sid: u32, end: SymExpr, body_stmts: Vec<(StmtId, Stmt)>| {
            (
                StmtId(sid),
                Stmt::For {
                    domain: WorkDomainId(0),
                    axis: d_ax,
                    start: SymExpr::Const(0),
                    end,
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: Vec::new(),
                    body: mk_block(body_stmts),
                },
            )
        };

        let make_kernel = |block: Block| ScheduledKernel {
            graph: crate::ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ControlOrScalar { block },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 0,
                    },
                    outputs: Vec::new(),
                }],
            },
            grid: DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)]),
            block: [32, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: Vec::new(),
            in_dispatch_wait: None,
            sync_protocol: crate::KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
            coordinate_map: crate::ScheduledCoordinateMap {
                root_mode: crate::RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![(
                    cta_ax,
                    crate::AxisBinding::CtaDirect {
                        dim: crate::GpuAxisDim::X,
                        extent: SymExpr::Const(4),
                    },
                )],
                grid_stride_domains: Vec::new(),
            },
            tile_pipeline: None,
        };

        let promoted_to_smem = |init_block: Block| -> bool {
            let k0 = make_kernel(init_block);
            // Second launch also reads `s_tid` so `s_tid` is cross-launch (Case 3).
            let k1 = make_kernel(mk_block(vec![load_s(99, PureExpr::Const(ReferenceScalar::I32(0)))]));
            let kernels = [&k0, &k1];
            let refs = vec![
                (HashSet::new(), HashSet::from([s_tid])),
                (HashSet::new(), HashSet::from([s_tid])),
            ];
            let ws = plan_program_scratch_workspace_with_smem_cap(
                &prog,
                &[],
                &kernels,
                &[],
                &HashSet::new(),
                &refs,
                49152,
                true,
            )
            .expect("plan_program_scratch_workspace_with_smem_cap");
            ws.intra_stage_shared_allocations
                .iter()
                .any(|a| a.launch_idx == 0 && a.tensor == s_tid && a.write_through_global)
        };

        // 1. Partial single-element write `S[cta, 0] = 1.0; y = S[cta, 1]`.
        assert!(
            !promoted_to_smem(mk_block(vec![
                store_s(0, PureExpr::Const(ReferenceScalar::I32(0))),
                load_s(1, PureExpr::Const(ReferenceScalar::I32(1))),
            ])),
            "partial write S[cta, 0] = x MUST NOT promote S to uninitialized SMEM"
        );

        // 2. Single-branch `If` write (empty `else_block`).
        assert!(
            !promoted_to_smem(mk_block(vec![
                (
                    StmtId(0),
                    Stmt::If {
                        cond: PureExpr::Val(cond_val),
                        then_block: mk_block(vec![for_d(
                            1,
                            SymExpr::Const(16),
                            vec![store_s(2, PureExpr::Axis(d_ax))],
                        )]),
                        else_block: mk_block(Vec::new()),
                        joins: Vec::new(),
                    },
                ),
                load_s(3, PureExpr::Const(ReferenceScalar::I32(0))),
            ])),
            "single-branch If write MUST NOT promote S to uninitialized SMEM"
        );

        // 3. Disjoint `If`/`Else` writes (`S[cta, 0]` vs `S[cta, 1]`).
        assert!(
            !promoted_to_smem(mk_block(vec![
                (
                    StmtId(0),
                    Stmt::If {
                        cond: PureExpr::Val(cond_val),
                        then_block: mk_block(vec![store_s(
                            1,
                            PureExpr::Const(ReferenceScalar::I32(0)),
                        )]),
                        else_block: mk_block(vec![store_s(
                            2,
                            PureExpr::Const(ReferenceScalar::I32(1)),
                        )]),
                        joins: Vec::new(),
                    },
                ),
                load_s(3, PureExpr::Const(ReferenceScalar::I32(1))),
            ])),
            "disjoint If/Else partial writes MUST NOT promote S to uninitialized SMEM"
        );

        // 4. Potentially-empty 0-trip `For` loop (`0..dyn_n`).
        assert!(
            !promoted_to_smem(mk_block(vec![
                for_d(
                    0,
                    SymExpr::Param(dyn_n_val),
                    vec![store_s(1, PureExpr::Axis(d_ax))],
                ),
                load_s(2, PureExpr::Const(ReferenceScalar::I32(0))),
            ])),
            "potentially-empty 0-trip For loop MUST NOT promote S to uninitialized SMEM"
        );

        // 5. Partial `For` loop (`0..8` on extent `16`).
        assert!(
            !promoted_to_smem(mk_block(vec![
                for_d(
                    0,
                    SymExpr::Const(8),
                    vec![store_s(1, PureExpr::Axis(d_ax))],
                ),
                load_s(2, PureExpr::Const(ReferenceScalar::I32(12))),
            ])),
            "partial For loop (0..8 on extent 16) MUST NOT promote S to uninitialized SMEM"
        );

        // 6. Control: unconditional full-slice `For` loop (`0..16` on extent `16`) DOES promote.
        assert!(
            promoted_to_smem(mk_block(vec![
                for_d(
                    0,
                    SymExpr::Const(16),
                    vec![store_s(1, PureExpr::Axis(d_ax))],
                ),
                load_s(2, PureExpr::Const(ReferenceScalar::I32(0))),
            ])),
            "unconditional full-slice For (0..16) initialization should promote S to SMEM"
        );
    }

}

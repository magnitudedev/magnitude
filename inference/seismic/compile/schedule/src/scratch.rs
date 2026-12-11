//! Value-Level DAG Scratch Liveness, Tier Placement & Workspace Planning (`seismic-schedule::scratch`).
//!
//! Single-owner authority ([`DagScratchPlan`] / [`plan_dag_scratch`]) for
//! placing every intermediate value and [`TensorRole::Scratch`] tensor in a
//! [`StageDag`] / [`LoopProgram`] along the 3-tier hardware residency hierarchy:
//! 1. [`ScratchTier::Registers`] — lane-local register residency (0 SMEM, 0 DRAM).
//! 2. [`ScratchTier::Shared`] — CTA-local shared memory, interval-colored via
//!    linear-scan `StorageRewrite` and strictly bounded by
//!    `launch_staging_smem_bytes[i] + launch_smem_bytes[i] <= target.max_smem_bytes_per_cta`.
//! 3. [`ScratchTier::Global`] — arena-packed global workspace (256-byte aligned,
//!    happens-before colored across launches via [`StageDag::can_reach`]), with
//!    mixed-fan-out local forwarding preserved whenever a live-out value also has
//!    local consumers.

use std::collections::{HashMap, HashSet};
use std::fmt;

use seismic_lang::reference_math::ReferenceScalar;
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, LoopProgram, PureBinaryOp, PureExpr, RegionParam, ScopeTree,
    Stmt, StmtId, SymExpr, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
};

use crate::fusion::{
    stage_consumed_keys, stage_produced_keys, FusedLaunch, FusedLaunchPlan, FusionRule,
    GroupLiveBoundary, ScratchValueKey, StageAccess, StageDag, StagePattern,
};
use crate::{AxisBinding, DispatchGrid, ScheduledKernel, StepNodeId, TargetContext, ValueResidency};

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

fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        val
    } else {
        val.div_ceil(align).saturating_mul(align)
    }
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        val
    } else {
        val.div_ceil(align).saturating_mul(align)
    }
}

/// Linear-scan first-fit interval coloring (`StorageRewrite`).
///
/// Given `(id, start, end, aligned_len)` with inclusive intervals `[start, end]`,
/// assigns the lowest `align`-aligned offset not overlapping any active interval
/// (`active.end >= candidate.start`). Two intervals with `end_a < start_b` are
/// strictly disjoint and reuse the exact same `[0..N)` bytes!
fn first_fit_offset_u32(
    conflicting: impl IntoIterator<Item = (u32, u32)>, // (offset, aligned_len)
    aligned_len: u32,
    align: u32,
) -> u32 {
    let mut intervals: Vec<(u32, u32)> = conflicting
        .into_iter()
        .map(|(off, len)| (off, off.saturating_add(len)))
        .collect();
    intervals.sort_unstable_by_key(|&(s, _)| s);

    let mut candidate = 0u32;
    for (s, e) in intervals {
        let cand_end = candidate.saturating_add(aligned_len);
        if cand_end <= s {
            break;
        }
        if candidate < e {
            candidate = align_up_u32(e, align);
        }
    }
    candidate
}

/// Build a [`seismic_memory::placement::DagTopology`] over the stage+launch
/// happens-before graph so Zone 0 static global workspace packing shares the
/// single-owner POIG allocator (`seismic_memory::placement::place_dag`).
fn build_schedule_dag_topology(
    launches: &[FusedLaunch],
    dag: &StageDag,
    stage_to_launch: &[usize],
) -> seismic_memory::placement::DagTopology {
    let num_stages = dag.stages.len();
    let num_launches = launches.len();
    let launch_in = |l: usize| num_stages + 2 * l;
    let launch_out = |l: usize| num_stages + 2 * l + 1;
    let mut edges = Vec::with_capacity(dag.edges.len() + 2 * num_stages);
    for (l, launch) in launches.iter().enumerate() {
        for &s in &launch.stage_indices {
            edges.push((launch_in(l), s));
            edges.push((s, launch_out(l)));
        }
    }
    for e in &dag.edges {
        if e.from == e.to {
            continue;
        }
        let l_from = stage_to_launch[e.from];
        let l_to = stage_to_launch[e.to];
        if l_from == l_to {
            edges.push((e.from, e.to));
        } else {
            edges.push((launch_out(l_from), launch_in(l_to)));
        }
    }
    seismic_memory::placement::DagTopology {
        node_count: num_stages + 2 * num_launches,
        edges,
        barriers: Vec::new(),
    }
}

/// Convert a [`ValDefUse`] into a [`seismic_memory::placement::DagBufferLife`]
/// in the stage+launch topology produced by [`build_schedule_dag_topology`].
fn val_dag_buffer_life(
    du: &ValDefUse,
    num_stages: usize,
) -> seismic_memory::placement::DagBufferLife {
    let launch_in = |l: usize| num_stages + 2 * l;
    let launch_out = |l: usize| num_stages + 2 * l + 1;
    if du.touched_launches.len() == 1 {
        if du.writer_stages.is_empty() {
            return seismic_memory::placement::DagBufferLife::default();
        }
        let mut last_touches = du.writer_stages.clone();
        last_touches.extend_from_slice(&du.consumer_stages);
        last_touches.sort_unstable();
        last_touches.dedup();
        seismic_memory::placement::DagBufferLife {
            producers: du.writer_stages.clone(),
            last_touches,
        }
    } else {
        let producers: Vec<usize> = du.touched_launches.iter().map(|&l| launch_in(l)).collect();
        let last_touches: Vec<usize> = du
            .touched_launches
            .iter()
            .map(|&l| launch_out(l))
            .collect();
        seismic_memory::placement::DagBufferLife {
            producers,
            last_touches,
        }
    }
}

/// Build a launch-to-launch happens-before matrix `hb[l1][l2]` (true iff
/// launch `l1` strictly happens-before launch `l2`).
///
/// `l1` happens-before `l2` iff `l1 != l2` and there is a directed path in the
/// launch DAG induced by `dag.can_reach(s1, s2)` for stages `s1 ∈ launches[l1]`
/// and `s2 ∈ launches[l2]`.
fn build_launch_happens_before(launches: &[FusedLaunch], dag: &StageDag) -> Vec<Vec<bool>> {
    let n = launches.len();
    let mut hb = vec![vec![false; n]; n];

    for l1 in 0..n {
        for l2 in 0..n {
            if l1 == l2 {
                continue;
            }
            let reaches = launches[l1].stage_indices.iter().any(|&s1| {
                launches[l2]
                    .stage_indices
                    .iter()
                    .any(|&s2| dag.can_reach(s1, s2))
            });
            if reaches {
                hb[l1][l2] = true;
            }
        }
    }

    // Transitive closure over launches (handles multi-hop chains through
    // horizontally fused launches).
    for k in 0..n {
        for i in 0..n {
            if !hb[i][k] {
                continue;
            }
            for j in 0..n {
                if i != j && hb[k][j] {
                    hb[i][j] = true;
                }
            }
        }
    }

    hb
}

// ---- Value-Level DAG Scratch Planning & Structural Invariant Verification ----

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

fn sym_mentions_axis(expr: &SymExpr, target: AxisId) -> bool {
    match expr {
        SymExpr::Axis(a) => *a == target,
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => sym_mentions_axis(a, target) || sym_mentions_axis(b, target),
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
/// [`StageDag`].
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
    /// Producer stage index in [`StageDag::stages`].
    pub producer_stage: usize,
    /// Producer launch index in [`FusedLaunchPlan::launches`].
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

/// Complete value-level scratch plan across a partitioned [`StageDag`], mapping
/// every intermediate [`ScratchValueKey`] (both intra-group internal values and
/// cross-launch cut values) to [`ScratchTier::Registers`],
/// [`ScratchTier::Shared`], or [`ScratchTier::Global`], with per-use local
/// forwarding for mixed fan-out values and unified CTA SMEM budgeting
/// (`launch_staging_smem_bytes[i] + launch_smem_bytes[i] <= max_smem_bytes_per_cta`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagScratchPlan {
    /// Per-value allocation for every intermediate value in the DAG.
    pub allocations: HashMap<ScratchValueKey, ValScratchAllocation>,
    /// Explicit SSA `ValId -> TensorId` binding derived from `StageDag`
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
    /// (reusing offsets across proven happens-before edges via [`StageDag::can_reach`]).
    pub total_global_workspace_bytes: u64,
    /// Total unified global workspace bytes across Zone 0 (static) + Zone 1
    /// (symbolic dynamic-extent happens-before chains).
    pub total_workspace_bytes: SymExpr,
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

/// Structural invariant violation reported by
/// [`verify_partition_and_scratch_plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScratchPlanVerifyError {
    /// Partition does not cover every stage in `StageDag` exactly once.
    PartitionStageMismatch { detail: String },
    /// `group_boundaries` length, launch index, stage list, or sorting is invalid.
    MalformedGroupBoundary { launch_idx: usize, detail: String },
    /// A consumer stage reads a value neither present in its group's `live_ins`
    /// nor produced by an earlier stage in the same group.
    MissingLiveIn {
        launch_idx: usize,
        stage_idx: usize,
        val: ScratchValueKey,
    },
    /// A value crossing a launch cut is missing from `live_outs`/`live_ins` or
    /// is not allocated an external `Global` slot.
    CrossLaunchTierViolation {
        val: ScratchValueKey,
        producer_launch: usize,
        consumer_launch: usize,
        detail: String,
    },
    /// A [`ValScratchAllocation`] violates its internal slot/tier invariants
    /// (e.g., `local_forwarding == Some(Global)`, or `Shared` forwarding without
    /// a `shared_slot`).
    InvalidAllocation {
        val: ScratchValueKey,
        detail: String,
    },
    /// Two simultaneously live `Shared` slots in the same launch overlap in
    /// byte range (neither strictly happens-before the other in `StageDag`).
    OverlappingSharedSlots {
        launch_idx: usize,
        val_a: ScratchValueKey,
        val_b: ScratchValueKey,
        range_a: (u64, u64),
        range_b: (u64, u64),
    },
    /// Combined `staging + Shared scratch` bytes in a launch exceeds
    /// `target.max_smem_bytes_per_cta`.
    SharedMemoryOverflow {
        launch_idx: usize,
        used_bytes: u64,
        cap_bytes: u64,
    },
    /// Two simultaneously live `Global` slots overlap in byte range (neither
    /// strictly happens-before the other in `StageDag`).
    OverlappingGlobalSlots {
        val_a: ScratchValueKey,
        val_b: ScratchValueKey,
        range_a: (u64, u64),
        range_b: (u64, u64),
    },
}

impl fmt::Display for ScratchPlanVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PartitionStageMismatch { detail } => {
                write!(f, "partition stage mismatch: {detail}")
            }
            Self::MalformedGroupBoundary { launch_idx, detail } => {
                write!(f, "malformed group boundary for launch {launch_idx}: {detail}")
            }
            Self::MissingLiveIn {
                launch_idx,
                stage_idx,
                val,
            } => write!(
                f,
                "launch {launch_idx} stage {stage_idx} reads {:?} which is neither in live_ins nor produced earlier in the group",
                val
            ),
            Self::CrossLaunchTierViolation {
                val,
                producer_launch,
                consumer_launch,
                detail,
            } => write!(
                f,
                "cross-launch value {:?} (launch {producer_launch} -> {consumer_launch}): {detail}",
                val
            ),
            Self::InvalidAllocation { val, detail } => {
                write!(f, "invalid scratch allocation for {:?}: {detail}", val)
            }
            Self::OverlappingSharedSlots {
                launch_idx,
                val_a,
                val_b,
                range_a,
                range_b,
            } => write!(
                f,
                "launch {launch_idx} has overlapping simultaneously-live Shared slots for {:?} [{}, {}) and {:?} [{}, {})",
                val_a, range_a.0, range_a.1, val_b, range_b.0, range_b.1
            ),
            Self::SharedMemoryOverflow {
                launch_idx,
                used_bytes,
                cap_bytes,
            } => write!(
                f,
                "launch {launch_idx} uses {used_bytes} B of CTA SMEM (staging + Shared scratch), exceeding cap {cap_bytes} B"
            ),
            Self::OverlappingGlobalSlots {
                val_a,
                val_b,
                range_a,
                range_b,
            } => write!(
                f,
                "overlapping simultaneously-live Global slots for {:?} [{}, {}) and {:?} [{}, {})",
                val_a, range_a.0, range_a.1, val_b, range_b.0, range_b.1
            ),
        }
    }
}

impl std::error::Error for ScratchPlanVerifyError {}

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

fn collect_block_val_footprints(
    block: &Block,
    logical_deps: &seismic_loop_ir::analysis::LogicalDepMap,
    participants: Option<&crate::LogicalParticipantMap>,
    out: &mut HashMap<ScratchValueKey, ValFootprint>,
) {
    let scope_of = |val: ValId| -> ValueReplicationScope {
        let dep = logical_deps.val_dep_or_opaque(val);
        derive_physical_scope(&dep, logical_deps, participants)
    };
    for p in &block.params {
        if let RegionParam::Scalar(val, dtype) = p {
            out.entry(ScratchValueKey::Ssa(*val)).or_insert_with(|| {
                ValFootprint::scalar(u32::from(dtype.bytes()).max(1), scope_of(*val))
            });
        }
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, dtype, .. }
            | Stmt::DivRem { dst, dtype, .. }
            | Stmt::Load { dst, dtype, .. } => {
                out.entry(ScratchValueKey::Ssa(*dst)).or_insert_with(|| {
                    ValFootprint::scalar(u32::from(dtype.bytes()).max(1), scope_of(*dst))
                });
            }
            Stmt::Atomic { dst_val, dtype, .. } => {
                out.entry(ScratchValueKey::Ssa(*dst_val))
                    .or_insert_with(|| {
                        ValFootprint::scalar(u32::from(dtype.bytes()).max(1), scope_of(*dst_val))
                    });
            }
            Stmt::For { carries, body, .. } => {
                for (val, dtype, _, _) in carries {
                    out.entry(ScratchValueKey::Ssa(*val)).or_insert_with(|| {
                        ValFootprint::scalar(u32::from(dtype.bytes()).max(1), scope_of(*val))
                    });
                }
                collect_block_val_footprints(body, logical_deps, participants, out);
            }
            Stmt::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                for (val, dtype, _, _) in carries {
                    out.entry(ScratchValueKey::Ssa(*val)).or_insert_with(|| {
                        ValFootprint::scalar(u32::from(dtype.bytes()).max(1), scope_of(*val))
                    });
                }
                collect_block_val_footprints(cond_block, logical_deps, participants, out);
                collect_block_val_footprints(body, logical_deps, participants, out);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (param, _, _) in joins {
                    if let RegionParam::Scalar(val, dtype) = param {
                        out.entry(ScratchValueKey::Ssa(*val)).or_insert_with(|| {
                            ValFootprint::scalar(u32::from(dtype.bytes()).max(1), scope_of(*val))
                        });
                    }
                }
                collect_block_val_footprints(then_block, logical_deps, participants, out);
                collect_block_val_footprints(else_block, logical_deps, participants, out);
            }
            Stmt::Store { .. } | Stmt::Repack { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {
            }
        }
    }
}

/// Derive exact typed [`ValFootprint`]s for every SSA value and tensor in
/// `program` in strictly disjoint namespaces (`ScratchValueKey::Ssa` vs
/// `ScratchValueKey::Tensor`) — never overwriting an SSA footprint with a
/// `TensorDecl` footprint.
pub fn derive_program_val_footprints(
    program: &LoopProgram,
    dag: &StageDag,
) -> HashMap<ScratchValueKey, ValFootprint> {
    derive_program_val_footprints_with_participants(program, dag, None)
}

/// Derive exact typed [`ValFootprint`]s for every SSA value and tensor in
/// `program`, deriving physical uniformity (`Invocation | Cta | Lane`) strictly
/// from `(LogicalDepMap, LogicalParticipantMap)`.
pub fn derive_program_val_footprints_with_participants(
    program: &LoopProgram,
    _dag: &StageDag,
    participants: Option<&crate::LogicalParticipantMap>,
) -> HashMap<ScratchValueKey, ValFootprint> {
    let logical_deps = seismic_loop_ir::analysis::LogicalDepMap::from_program(program);
    let mut out: HashMap<ScratchValueKey, ValFootprint> = HashMap::new();
    for p in &program.params {
        if let RegionParam::Scalar(val, dtype) = p {
            out.entry(ScratchValueKey::Ssa(*val)).or_insert_with(|| {
                ValFootprint::scalar(
                    u32::from(dtype.bytes()).max(1),
                    derive_physical_scope(
                        &logical_deps.val_dep_or_opaque(*val),
                        &logical_deps,
                        participants,
                    ),
                )
            });
        }
    }
    collect_block_val_footprints(&program.body, &logical_deps, participants, &mut out);

    let scratch_owners = program.scratch_owner_scopes();
    let scope_tree = ScopeTree::build(&program.body);
    let domain_kinds: HashMap<WorkDomainId, WorkDomainKind> = program
        .work_domains
        .iter()
        .map(|wd| (wd.id, wd.kind))
        .collect();
    let mut parallel_loops: Vec<(ControlScopeId, ParallelAxisOrdinal)> = Vec::new();
    let _ = collect_parallel_loops_in_block(&program.body, &domain_kinds, &mut parallel_loops);
    let tensor_scope = |decl: &TensorDecl| -> ValueReplicationScope {
        if decl.role == TensorRole::Scratch {
            if let Some(&owner) = scratch_owners.get(&decl.id) {
                let needs_privatization = parallel_loops.iter().any(|(loop_scope, ord)| {
                    scope_tree.is_inside(owner, *loop_scope)
                        && !tensor_accesses_disjoint_along_axis(&program.body, decl.id, ord.axis)
                });
                if needs_privatization {
                    return ValueReplicationScope::Cta;
                }
            }
        }
        ValueReplicationScope::Invocation
    };

    for decl in &program.tensors {
        out.insert(
            ScratchValueKey::Tensor(decl.id),
            ValFootprint::from_tensor_decl(program, decl, tensor_scope(decl)),
        );
    }

    out
}

#[derive(Clone, Debug)]
struct ValDefUse {
    key: ScratchValueKey,
    producer_stage: usize,
    producer_launch: usize,
    writer_stages: Vec<usize>,
    consumer_stages: Vec<usize>,
    touched_launches: Vec<usize>,
}

fn linked_tensor_for_stage_val(
    dag: &StageDag,
    stage_idx: usize,
    val: ValId,
) -> Option<TensorId> {
    dag.stages[stage_idx]
        .stage
        .node
        .outputs
        .iter()
        .find_map(|edge| match edge.residency {
            ValueResidency::Global(tid) if edge.val == val => Some(tid),
            _ => None,
        })
        .or_else(|| {
            dag.edges.iter().find_map(|e| {
                (e.from == stage_idx && e.val == Some(val))
                    .then_some(e.tensor)
                    .flatten()
            })
        })
}

fn collect_val_def_uses(
    dag: &StageDag,
    stage_to_launch: &[usize],
    external_tensors: &HashSet<TensorId>,
) -> HashMap<ScratchValueKey, ValDefUse> {
    let n = dag.stages.len();
    let produced_per_stage: Vec<Vec<ScratchValueKey>> =
        (0..n).map(|s| stage_produced_keys(dag, s)).collect();
    let consumed_per_stage: Vec<Vec<ScratchValueKey>> =
        (0..n).map(|s| stage_consumed_keys(dag, s)).collect();

    let mut writers_of: HashMap<ScratchValueKey, Vec<usize>> = HashMap::new();
    for (s, keys) in produced_per_stage.iter().enumerate() {
        for &k in keys {
            writers_of.entry(k).or_default().push(s);
        }
    }

    let mut consumers_of: HashMap<ScratchValueKey, Vec<usize>> = HashMap::new();
    for (s, keys) in consumed_per_stage.iter().enumerate() {
        for &k in keys {
            consumers_of.entry(k).or_default().push(s);
        }
    }

    let mut out = HashMap::new();
    for (key, mut w_stages) in writers_of {
        if let ScratchValueKey::Tensor(tid) = key {
            if external_tensors.contains(&tid) {
                continue;
            }
        }
        w_stages.sort_unstable();
        w_stages.dedup();
        if w_stages.is_empty() {
            continue;
        }
        let Some(mut c_stages) = consumers_of.remove(&key) else {
            // Graph-external output (zero DAG consumers): not compiler-owned scratch.
            continue;
        };
        c_stages.sort_unstable();
        c_stages.dedup();
        if c_stages.is_empty() {
            continue;
        }
        let p_stage = w_stages[0];
        let p_launch = stage_to_launch[p_stage];
        if let ScratchValueKey::Ssa(val) = key {
            let backed_by_external = w_stages.iter().any(|&w| {
                linked_tensor_for_stage_val(dag, w, val)
                    .is_some_and(|tid| external_tensors.contains(&tid))
            });
            if backed_by_external {
                // Only suppress `Ssa(val)` when there is NO cross-launch direct
                // `ValId` scalar consumer (i.e. consumers only read the external
                // tensor or stay in the producer launch). When a later launch
                // consumes `ValId` directly as an SSA scalar, keep the scalar
                // scratch slot while never binding `val_tensors[val] = external_tid`.
                let has_cross_launch_ssa_consumer = c_stages.iter().any(|&c| {
                    stage_to_launch[c] != p_launch && dag.stages[c].reads_vals.contains(&val)
                });
                if !has_cross_launch_ssa_consumer {
                    continue;
                }
            }
        }
        let mut touched_launches: Vec<usize> = w_stages
            .iter()
            .chain(c_stages.iter())
            .map(|&st| stage_to_launch[st])
            .collect();
        touched_launches.sort_unstable();
        touched_launches.dedup();
        out.insert(
            key,
            ValDefUse {
                key,
                producer_stage: p_stage,
                producer_launch: p_launch,
                writer_stages: w_stages,
                consumer_stages: c_stages,
                touched_launches,
            },
        );
    }
    out
}

/// Resolve the exact typed [`ValFootprint`] for `key` produced by `producer_stage`.
///
/// Fails closed if `key` has neither an explicit [`ValFootprint`] nor a linked
/// typed tensor byte footprint in `dag` (no `output_tile_extent * 4` guesswork).
fn resolve_val_footprint(
    dag: &StageDag,
    producer_stage: usize,
    key: ScratchValueKey,
    val_footprints: &HashMap<ScratchValueKey, ValFootprint>,
    external_tensors: &HashSet<TensorId>,
) -> Result<ValFootprint, String> {
    let ds = &dag.stages[producer_stage];
    // When an SSA key is backed by a compiler-owned scratch `TensorId` (either
    // via a stage output with `ValueResidency::Global(tid)` or a DAG edge
    // carrying both `val` and `tensor`), its scratch allocation backs the
    // entire tensor (e.g. a multi-element `[B, T] i32` acquire-prefix buffer),
    // NOT a single scalar element. Once non-external tensor backing `tid` is
    // established, ALWAYS resolve through `Tensor(tid)` / `stage.tensor_bytes[tid]`
    // (or fail closed) — never accept a dynamic/unknown `Ssa(val)` footprint and
    // never fall back to a 4-byte scalar `ScratchValueKey::Ssa(val)` when
    // `tensor_bytes[tid]` is absent.
    //
    // Conversely, if `tid` is an external caller-owned tensor (`external_tensors`),
    // the scratch slot is purely for a cross-launch direct SSA scalar consumer of
    // `val` (the external tensor itself is caller-allocated), so resolve `Ssa(val)`
    // normally from `val_footprints`.
    if let ScratchValueKey::Ssa(val) = key {
        if let Some(tid) = linked_tensor_for_stage_val(dag, producer_stage, val) {
            if !external_tensors.contains(&tid) {
                if let Some(fp) = val_footprints.get(&ScratchValueKey::Tensor(tid)) {
                    return Ok(fp.clone());
                }
                if let Some(&bytes) = ds.tensor_bytes.get(&tid) {
                    if let Some(fp) = val_footprints.get(&ScratchValueKey::Ssa(val)) {
                        // Never truncate a multi-element tensor backing to a smaller
                        // or unknown/dynamic `Ssa(val)` footprint, while preserving
                        // full static typed footprints that provably cover `bytes`.
                        if fp.static_byte_len().is_some_and(|b| b >= bytes) {
                            return Ok(fp.clone());
                        }
                    }
                    return Ok(ValFootprint::from_static_bytes(
                        bytes,
                        ValueReplicationScope::Cta,
                    ));
                }
                return Err(format!(
                    "cannot determine typed byte footprint for tensor-backed intermediate {:?} (backing {:?}) produced by stage {producer_stage}",
                    key, tid
                ));
            }
        }
    }
    if let Some(fp) = val_footprints.get(&key) {
        return Ok(fp.clone());
    }
    if let ScratchValueKey::Tensor(tid) = key {
        if let Some(&bytes) = ds.tensor_bytes.get(&tid) {
            return Ok(ValFootprint::from_static_bytes(
                bytes,
                ValueReplicationScope::Cta,
            ));
        }
    }
    Err(format!(
        "cannot determine typed byte footprint for intermediate {:?} produced by stage {producer_stage}",
        key
    ))
}

/// True iff value `a`'s intra-launch live range in `launch_idx` strictly
/// finishes before any writer of value `b` in `launch_idx`, proven structurally
/// via [`StageDag::can_reach`].
fn val_strictly_precedes_in_launch(
    dag: &StageDag,
    launch_idx: usize,
    stage_to_launch: &[usize],
    a: &ValDefUse,
    b: &ValDefUse,
) -> bool {
    if a.key == b.key || a.producer_launch != launch_idx || b.producer_launch != launch_idx {
        return false;
    }
    let b_writers_in_launch: Vec<usize> = b
        .writer_stages
        .iter()
        .copied()
        .filter(|&w| stage_to_launch[w] == launch_idx)
        .collect();
    if b_writers_in_launch.is_empty() {
        return false;
    }
    a.writer_stages
        .iter()
        .chain(a.consumer_stages.iter())
        .copied()
        .filter(|&st| stage_to_launch[st] == launch_idx)
        .all(|sa| {
            b_writers_in_launch
                .iter()
                .all(|&wb| dag.can_reach(sa, wb))
        })
}

/// True iff value `a` strictly finishes across all launches before any writer
/// of value `b` executes, proven structurally via [`StageDag::can_reach`].
fn val_strictly_precedes(
    dag: &StageDag,
    launch_hb: &[Vec<bool>],
    a: &ValDefUse,
    b: &ValDefUse,
) -> bool {
    if a.key == b.key {
        return false;
    }
    // Same single launch: every stage touching `a` (all writers and all
    // consumers) must strictly reach every writer of `b` in `dag`.
    if a.touched_launches.len() == 1
        && b.touched_launches.len() == 1
        && a.touched_launches[0] == b.touched_launches[0]
    {
        if a.writer_stages.is_empty() || b.writer_stages.is_empty() {
            return false;
        }
        return a
            .writer_stages
            .iter()
            .chain(a.consumer_stages.iter())
            .all(|&sa| b.writer_stages.iter().all(|&wb| dag.can_reach(sa, wb)));
    }

    // Across launches: every launch touching `a` (including all writers and
    // consumers) must strictly happen-before every launch touching `b` in the
    // launch DAG induced by `dag.can_reach`.
    if a.touched_launches.is_empty() || b.touched_launches.is_empty() {
        return false;
    }
    a.touched_launches.iter().all(|&la| {
        b.touched_launches
            .iter()
            .all(|&lb| launch_hb[la][lb] && !launch_hb[lb][la])
    })
}

fn local_consumers_require_shared(
    dag: &StageDag,
    launch: &FusedLaunch,
    key: ScratchValueKey,
    du: &ValDefUse,
    fp: &ValFootprint,
    stage_to_launch: &[usize],
) -> bool {
    let p_stage = &dag.stages[du.producer_stage];
    // Pure scalar control/preamble stages (`ControlOrScalar`) execute identically
    // in registers on every thread of the CTA, so their scalar SSA results
    // (e.g. `operands(weight) == 0` branch flags) never need CTA-shared SMEM
    // staging to feed a contraction — keeping register-only contractions at
    // `smem_bytes == 0` for the CUDA MaxL1 carveout.
    if matches!(key, ScratchValueKey::Ssa(_))
        && matches!(
            p_stage.stage.node.kind,
            crate::ScheduledNodeKind::ControlOrScalar { .. }
        )
    {
        return false;
    }
    let p_pat = p_stage.pattern;
    let local_consumers: Vec<usize> = du
        .consumer_stages
        .iter()
        .copied()
        .filter(|&c| stage_to_launch[c] == du.producer_launch)
        .collect();
    let contraction_consumers = local_consumers
        .iter()
        .filter(|&&c| dag.stages[c].pattern == StagePattern::Contraction)
        .count();

    // Reduction / sequential producer feeding a contraction (e.g. rmsnorm -> q/k/v
    // or rmsnorm -> gate/up) requires CTA-shared visibility across warps.
    if matches!(
        p_pat,
        StagePattern::TileLocalReduce | StagePattern::TileLocalSequential
    ) && contraction_consumers > 0
    {
        return true;
    }

    // Multiple contraction consumers sharing one internal intermediate (e.g. QKV
    // or gate+up siblings) share the staged activation in CTA SMEM.
    if contraction_consumers > 1 {
        return true;
    }

    // PrologueInline feeding a contraction stages the prologue output in SMEM.
    if contraction_consumers > 0
        && launch.applied_rules.iter().any(|&(p, c, rule)| {
            p == du.producer_stage
                && local_consumers.contains(&c)
                && rule == FusionRule::PrologueInline
        })
    {
        return true;
    }

    // Any multi-element intermediate consumed by a local stage that reduces
    // across lanes, scans sequentially across tile elements, or permutes
    // indices across lanes requires CTA-shared visibility (never lane-local
    // Registers), regardless of producer pattern. Single-element scalars
    // (`elem_count <= 1`) are uniform per-thread values and remain in Registers.
    let is_multi_element = !matches!(fp, ValFootprint::Static { elem_count, .. } if *elem_count <= 1);
    if is_multi_element
        && local_consumers.iter().any(|&c| {
            matches!(
                dag.stages[c].pattern,
                StagePattern::TileLocalReduce
                    | StagePattern::TileLocalSequential
                    | StagePattern::InjectivePerm
            ) || matches!(
                dag.stages[c].stage.access,
                StageAccess::TileContainedReduction {
                    reduction_extent,
                    ..
                } if reduction_extent > 1
            ) || matches!(
                dag.stages[c].stage.access,
                StageAccess::IntraTilePermutation { .. }
            )
        })
    {
        return true;
    }

    false
}

/// True iff a static-footprint value produced by `du.producer_stage` cannot be
/// proven to have at most 1 live element per lane in `ScratchTier::Registers`
/// (`reg_tensors`) and therefore requires indexed on-chip (`Shared`) or `Global`
/// backing.
///
/// Structural admission rules (EP3 — Correct by Construction):
/// 1. Scalars (`elem_count <= 1`) are always safe in `Registers`.
/// 2. Multi-element `ValueReplicationScope::Lane` values (`elem_count > 1`) have
///    multiple elements inside a single lane and NEVER fit in scalar `reg_tensors`.
/// 3. Contraction outputs (`StagePattern::Contraction`) forwarding into same-domain
///    epilogues (MRW per-row registers or single-output contraction epilogue) are
///    explicitly allowed (cross-lane / multi-contraction cases are rejected by
///    `local_consumers_require_shared`).
/// 4. Same-domain 2D contraction epilogues (`Pointwise` `ExactOrderedParallelOut`
///    with 2 parallel output axes downstream of a `Contraction` in the same launch)
///    forwarding exclusively into same-domain 2D `ExactOrderedParallelOut`
///    epilogues are explicitly allowed (lowered via per-row `multi_row_tensors`
///    in MRW mode or 1-element-per-CTA in 2D contraction-consumer mode).
/// 5. ALL other multi-element values (`elem_count > 1`) require indexed backing
///    (`Shared`, spilling cleanly to `Global` if > SMEM cap). Comparing
///    `elem_count <= block_threads` is unsound because pre-fusion `block_threads`
///    proves neither committed launch geometry nor 1:1 per-lane ownership.
fn collect_stmt_map<'a>(block: &'a Block, out: &mut HashMap<StmtId, &'a Stmt>) {
    for (sid, stmt) in &block.stmts {
        out.insert(*sid, stmt);
        match stmt {
            Stmt::For { body, .. } => collect_stmt_map(body, out),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_stmt_map(then_block, out);
                collect_stmt_map(else_block, out);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_stmt_map(cond_block, out);
                collect_stmt_map(body, out);
            }
            _ => {}
        }
    }
}

/// Structurally verify that every `Stmt::Load` of `tid` in `stmt` (recursively)
/// uses exact identity 2D indices `[PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)]`
/// with no component projection, atomic access, or repack.
fn stmt_loads_tensor_exact_2d_identity(
    stmt: &Stmt,
    tid: TensorId,
    row_ax: AxisId,
    col_ax: AxisId,
) -> bool {
    match stmt {
        Stmt::Load {
            tensor,
            indices,
            component,
            ..
        } if *tensor == tid => {
            component.is_none()
                && indices.len() == 2
                && indices[0] == PureExpr::Axis(row_ax)
                && indices[1] == PureExpr::Axis(col_ax)
        }
        Stmt::Atomic { tensor, .. } if *tensor == tid => false,
        Stmt::Repack { src, .. } if *src == tid => false,
        Stmt::For { body, .. } => body
            .stmts
            .iter()
            .all(|(_, s)| stmt_loads_tensor_exact_2d_identity(s, tid, row_ax, col_ax)),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .all(|(_, s)| stmt_loads_tensor_exact_2d_identity(s, tid, row_ax, col_ax))
                && else_block
                    .stmts
                    .iter()
                    .all(|(_, s)| stmt_loads_tensor_exact_2d_identity(s, tid, row_ax, col_ax))
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            cond_block
                .stmts
                .iter()
                .all(|(_, s)| stmt_loads_tensor_exact_2d_identity(s, tid, row_ax, col_ax))
                && body
                    .stmts
                    .iter()
                    .all(|(_, s)| stmt_loads_tensor_exact_2d_identity(s, tid, row_ax, col_ax))
        }
        _ => true,
    }
}

/// Structurally verify that every `Stmt::Store` of `tid` in `stmt` (recursively)
/// uses exact identity 2D indices `[PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)]`.
fn stmt_stores_tensor_exact_2d_identity(
    stmt: &Stmt,
    tid: TensorId,
    row_ax: AxisId,
    col_ax: AxisId,
) -> bool {
    match stmt {
        Stmt::Store {
            tensor, indices, ..
        } if *tensor == tid => {
            indices.len() == 2
                && indices[0] == PureExpr::Axis(row_ax)
                && indices[1] == PureExpr::Axis(col_ax)
        }
        Stmt::Atomic { tensor, .. } if *tensor == tid => false,
        Stmt::Repack { dst, .. } if *dst == tid => false,
        Stmt::For { body, .. } => body
            .stmts
            .iter()
            .all(|(_, s)| stmt_stores_tensor_exact_2d_identity(s, tid, row_ax, col_ax)),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .all(|(_, s)| stmt_stores_tensor_exact_2d_identity(s, tid, row_ax, col_ax))
                && else_block
                    .stmts
                    .iter()
                    .all(|(_, s)| stmt_stores_tensor_exact_2d_identity(s, tid, row_ax, col_ax))
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            cond_block
                .stmts
                .iter()
                .all(|(_, s)| stmt_stores_tensor_exact_2d_identity(s, tid, row_ax, col_ax))
                && body
                    .stmts
                    .iter()
                    .all(|(_, s)| stmt_stores_tensor_exact_2d_identity(s, tid, row_ax, col_ax))
        }
        _ => true,
    }
}

/// Structurally verify that every local consumer stage in `du` is a 2D
/// `ExactOrderedParallelOut` whose every `Stmt::Load` of `tid` indexes strictly
/// `[PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)]` (rejecting permuted,
/// reversed, or bit-flipped indices such as `tmp[r, 1 - c]` or `tmp[r, c ^ 1]`).
fn local_consumers_load_exact_2d_identity(
    dag: &StageDag,
    du: &ValDefUse,
    tid: TensorId,
    stage_to_launch: &[usize],
    stmt_map: &HashMap<StmtId, &Stmt>,
) -> bool {
    du.consumer_stages
        .iter()
        .copied()
        .filter(|&c| stage_to_launch[c] == du.producer_launch)
        .all(|c| {
            let crate::ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes,
                ..
            } = &dag.stages[c].stage.node.kind
            else {
                return false;
            };
            if parallel_output_axes.len() != 2 {
                return false;
            }
            let row_ax = AxisId(parallel_output_axes[0]);
            let col_ax = AxisId(parallel_output_axes[1]);
            stmts.iter().all(|sid| {
                stmt_map.get(sid).is_some_and(|stmt| {
                    stmt_loads_tensor_exact_2d_identity(stmt, tid, row_ax, col_ax)
                })
            })
        })
}

fn requires_indexed_on_chip_backing(
    dag: &StageDag,
    launch: &FusedLaunch,
    key: ScratchValueKey,
    du: &ValDefUse,
    fp: &ValFootprint,
    stage_to_launch: &[usize],
    stmt_map: Option<&HashMap<StmtId, &Stmt>>,
) -> bool {
    let scope = match *fp {
        ValFootprint::Static { elem_count, scope, .. } => {
            if elem_count <= 1 {
                return false;
            }
            scope
        }
        ValFootprint::Dynamic { scope, .. } => scope,
    };
    if scope == ValueReplicationScope::Lane {
        return true;
    }
    if du.writer_stages.is_empty()
        || du
            .writer_stages
            .iter()
            .any(|&w| stage_to_launch[w] != du.producer_launch)
    {
        return true;
    }
    let backed_tensor: Option<TensorId> = match key {
        ScratchValueKey::Tensor(tid) => Some(tid),
        ScratchValueKey::Ssa(val) => du.writer_stages.iter().find_map(|&w| {
            dag.stages[w].stage.node.outputs.iter().find_map(|o| {
                if o.val == val {
                    match o.residency {
                        ValueResidency::Global(tid) => Some(tid),
                        _ => None,
                    }
                } else {
                    None
                }
            })
        }),
    };
    // Same-domain 2D contraction epilogue chain (e.g. Contraction -> Epilogue 1 -> Epilogue 2)
    // owns 1 scalar per `(row, col_r)` output coordinate in MRW per-row registers or 2D CTA grid.
    let is_2d_epilogue = |stage_idx: usize| -> bool {
        let st = &dag.stages[stage_idx];
        st.pattern == StagePattern::Pointwise
            && matches!(
                &st.stage.node.kind,
                crate::ScheduledNodeKind::ExactOrderedParallelOut {
                    parallel_output_axes,
                    ..
                } if parallel_output_axes.len() == 2
            )
    };
    let mut has_epilogue_writer = false;
    for &w in &du.writer_stages {
        let writer = &dag.stages[w];
        if writer.pattern == StagePattern::Contraction {
            continue;
        }
        if !is_2d_epilogue(w) {
            return true;
        }
        has_epilogue_writer = true;
        let has_contraction_ancestor_in_launch = launch.stage_indices.iter().any(|&st| {
            dag.stages[st].pattern == StagePattern::Contraction && dag.can_reach(st, w)
        });
        if !has_contraction_ancestor_in_launch {
            return true;
        }
        if let Some(tid) = backed_tensor {
            let Some(map) = stmt_map else {
                // Fail closed: without IR statements we cannot prove that this
                // 2D epilogue writer stores exact 2D identity coordinates.
                return true;
            };
            let writer_stores_identity = match &writer.stage.node.kind {
                crate::ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts,
                    parallel_output_axes,
                    ..
                } if parallel_output_axes.len() == 2 => {
                    let row_ax = AxisId(parallel_output_axes[0]);
                    let col_ax = AxisId(parallel_output_axes[1]);
                    stmts.iter().all(|sid| {
                        map.get(sid).is_some_and(|stmt| {
                            stmt_stores_tensor_exact_2d_identity(stmt, tid, row_ax, col_ax)
                        })
                    })
                }
                _ => false,
            };
            if !writer_stores_identity {
                return true;
            }
        } else if stmt_map.is_none() {
            return true;
        }
    }
    if has_epilogue_writer {
        let all_local_consumers_same_2d_epilogue = du
            .consumer_stages
            .iter()
            .copied()
            .filter(|&c| stage_to_launch[c] == du.producer_launch)
            .all(is_2d_epilogue);
        if !all_local_consumers_same_2d_epilogue {
            return true;
        }
    }
    if let Some(tid) = backed_tensor {
        let Some(map) = stmt_map else {
            // Fail closed: without IR statements we cannot prove that all local
            // consumers load exact 2D identity coordinates from `tid`.
            return true;
        };
        if !local_consumers_load_exact_2d_identity(dag, du, tid, stage_to_launch, map) {
            return true;
        }
    }
    false
}

/// Plan explicit 3-tier scratch allocations (`Registers` / `Shared` / `Global`)
/// for every intermediate [`ValId`] in a finalized partitioned [`StageDag`].
///
/// - Consumes `plan.group_boundaries` directly (computed ONCE after final
///   legalization — never recomputed).
/// - Supports per-use forwarding + external publication: a mixed fan-out value
///   with BOTH intra-group fused consumers and external/cross-launch consumers
///   receives `local_forwarding: Some(Registers | Shared)` (with `shared_slot`
///   when `Shared`) AND `external_slot: Some(GlobalSlot)` so fused consumers
///   never pay a global round-trip.
/// - Enforces ONE unified CTA SMEM budget per launch:
///   `launch_staging_smem_bytes[l] + launch_smem_bytes[l] <= max_smem_bytes_per_cta`,
///   spilling cleanly to `Global` when combined staging + scratch would exceed
///   the hardware CTA cap.
/// - Fails closed on any intermediate value without an exact typed [`ValFootprint`].
pub fn plan_dag_scratch(
    dag: &StageDag,
    plan: &FusedLaunchPlan,
    val_footprints: &HashMap<ScratchValueKey, ValFootprint>,
    launch_staging_smem_bytes: &[u32],
    target: &TargetContext,
) -> Result<DagScratchPlan, String> {
    plan_dag_scratch_with_external_tensors(
        dag,
        plan,
        val_footprints,
        launch_staging_smem_bytes,
        target,
        &HashSet::new(),
    )
}

fn ssa_replicated_into_launch(
    plan: &FusedLaunchPlan,
    producer_stage: usize,
    consumer_launch: usize,
) -> bool {
    plan.launches.get(consumer_launch).is_some_and(|launch| {
        launch.applied_rules.iter().any(|&(src, _, rule)| {
            src == producer_stage && rule == FusionRule::ScalarPreambleReplicate
        })
    })
}

pub fn plan_dag_scratch_with_external_tensors(
    dag: &StageDag,
    plan: &FusedLaunchPlan,
    val_footprints: &HashMap<ScratchValueKey, ValFootprint>,
    launch_staging_smem_bytes: &[u32],
    target: &TargetContext,
    external_tensors: &HashSet<TensorId>,
) -> Result<DagScratchPlan, String> {
    plan_dag_scratch_with_program(
        dag,
        plan,
        val_footprints,
        launch_staging_smem_bytes,
        target,
        external_tensors,
        None,
    )
}

/// Result of running the single-owner per-launch local scratch placement and
/// happens-before shared-memory lifetime-reuse allocator for one launch.
#[derive(Clone, Debug)]
struct LaunchLocalScratchPlan {
    local_reg_vals: HashSet<ScratchValueKey>,
    local_shared_slots: HashMap<ScratchValueKey, SharedSlot>,
    spilled_to_global: Vec<ScratchValueKey>,
    peak_smem_bytes: u32,
}

/// Single-owner per-launch local scratch classifier and happens-before shared
/// memory packer, shared directly by [`plan_dag_scratch_with_program`] and
/// [`LaunchScratchEstimator::plan_launch_scratch_for_geometry`].
#[allow(clippy::too_many_arguments)]
fn plan_launch_local_scratch(
    dag: &StageDag,
    plan: &FusedLaunchPlan,
    launch_idx: usize,
    stage_to_launch: &[usize],
    def_uses: &HashMap<ScratchValueKey, ValDefUse>,
    footprints: &HashMap<ScratchValueKey, ValFootprint>,
    needs_external_set: &HashSet<ScratchValueKey>,
    stmt_map: Option<&HashMap<StmtId, &Stmt>>,
    program: Option<&LoopProgram>,
    target: &TargetContext,
    staging_smem_bytes: u32,
    block_threads_override: Option<u32>,
) -> LaunchLocalScratchPlan {
    let cta_smem_cap = target
        .max_smem_bytes_per_cta
        .min(target.max_smem_bytes_per_sm);
    let scratch_smem_cap = cta_smem_cap.saturating_sub(staging_smem_bytes);
    let launch = &plan.launches[launch_idx];

    let mut local_keys: Vec<ScratchValueKey> = def_uses
        .iter()
        .filter(|(_, du)| {
            du.producer_launch == launch_idx
                && du
                    .consumer_stages
                    .iter()
                    .any(|&c| stage_to_launch[c] == launch_idx)
        })
        .map(|(&k, _)| k)
        .collect();
    local_keys.sort_unstable_by(|a, b| {
        let da = &def_uses[a];
        let db = &def_uses[b];
        da.producer_stage
            .cmp(&db.producer_stage)
            .then_with(|| a.cmp(b))
    });

    let mut local_reg_vals: HashSet<ScratchValueKey> = HashSet::new();
    let mut local_shared_slots: HashMap<ScratchValueKey, SharedSlot> = HashMap::new();
    let mut spilled_to_global: Vec<ScratchValueKey> = Vec::new();
    let mut smem_candidates: Vec<ScratchValueKey> = Vec::new();
    let mut used_regs: u64 = 0;

    let threads_for_stage = |producer_stage: usize| -> u32 {
        block_threads_override
            .unwrap_or(dag.stages[producer_stage].block_threads)
            .max(1)
    };

    for &key in &local_keys {
        let du = &def_uses[&key];
        let fp = &footprints[&key];

        let needs_shared = local_consumers_require_shared(dag, launch, key, du, fp, stage_to_launch)
            || requires_indexed_on_chip_backing(
                dag,
                launch,
                key,
                du,
                fp,
                stage_to_launch,
                stmt_map,
            );

        let Some(static_bytes) = fp.static_byte_len() else {
            if !needs_shared {
                let elem_bytes = match *fp {
                    ValFootprint::Dynamic { elem_bytes, .. } => u64::from(elem_bytes).max(1),
                    ValFootprint::Static { elem_bytes, .. } => u64::from(elem_bytes).max(1),
                };
                let regs_per_thread = elem_bytes.div_ceil(4);
                let next_regs = used_regs.saturating_add(regs_per_thread);
                if next_regs <= u64::from(target.max_regs_per_thread) {
                    used_regs = next_regs;
                    local_reg_vals.insert(key);
                    continue;
                }
            }
            if !needs_external_set.contains(&key) {
                spilled_to_global.push(key);
            }
            continue;
        };

        if needs_shared {
            smem_candidates.push(key);
        } else {
            let threads = threads_for_stage(du.producer_stage);
            let bytes_per_thread = match fp.scope() {
                ValueReplicationScope::Lane => static_bytes,
                ValueReplicationScope::Cta | ValueReplicationScope::Invocation => {
                    static_bytes.div_ceil(u64::from(threads))
                }
            };
            let regs_per_thread = bytes_per_thread.div_ceil(4);
            let next_regs = used_regs.saturating_add(regs_per_thread);
            if next_regs <= u64::from(target.max_regs_per_thread) {
                used_regs = next_regs;
                local_reg_vals.insert(key);
            } else {
                // Spill register-overflow to Shared (which may further spill to Global).
                smem_candidates.push(key);
            }
        }
    }

    let dtype_for_key = |key: ScratchValueKey| -> Option<seismic_lang::types::DType> {
        let prog = program?;
        match key {
            ScratchValueKey::Tensor(tid) => prog
                .tensors
                .iter()
                .find(|d| d.id == tid)
                .map(|d| d.view.decoded_dtype),
            ScratchValueKey::Ssa(_) => None,
        }
    };
    let shared_bytes_for = |key: ScratchValueKey| -> u64 {
        let du = &def_uses[&key];
        let fp = &footprints[&key];
        let base = fp.static_shared_byte_len(dtype_for_key(key)).unwrap_or(0);
        match fp.scope() {
            ValueReplicationScope::Lane => {
                let threads = threads_for_stage(du.producer_stage);
                base.saturating_mul(u64::from(threads))
            }
            ValueReplicationScope::Cta | ValueReplicationScope::Invocation => base,
        }
    };

    smem_candidates.sort_unstable_by(|&a, &b| {
        let da = &def_uses[&a];
        let db = &def_uses[&b];
        da.producer_stage
            .cmp(&db.producer_stage)
            .then_with(|| shared_bytes_for(b).cmp(&shared_bytes_for(a)))
            .then_with(|| a.cmp(&b))
    });

    let mut placed_smem: Vec<(ScratchValueKey, u32, u32)> = Vec::new();
    let mut peak_smem = 0u32;

    for key in smem_candidates {
        let du = &def_uses[&key];
        let fp = &footprints[&key];
        // Admit 16-bit SharedSlot placement ONLY when the target supports
        // 16-bit shared loads/stores; cleanly fall back to Global otherwise.
        if matches!(fp, ValFootprint::Static { elem_bytes: 2, .. }) && !target.supports_shared_u16()
        {
            if !needs_external_set.contains(&key) {
                spilled_to_global.push(key);
            }
            continue;
        }
        let shared_bytes = shared_bytes_for(key);
        if shared_bytes > u64::from(scratch_smem_cap) {
            if !needs_external_set.contains(&key) {
                spilled_to_global.push(key);
            }
            continue;
        }
        let raw_len = shared_bytes.min(u64::from(u32::MAX)) as u32;
        let aligned_len = align_up_u32(raw_len.max(1), SHARED_SCRATCH_ALIGN);
        let conflicting: Vec<(u32, u32)> = placed_smem
            .iter()
            .filter(|&&(other_key, _, _)| {
                let other_du = &def_uses[&other_key];
                !(val_strictly_precedes_in_launch(
                    dag,
                    launch_idx,
                    stage_to_launch,
                    other_du,
                    du,
                ) || val_strictly_precedes_in_launch(
                    dag,
                    launch_idx,
                    stage_to_launch,
                    du,
                    other_du,
                ))
            })
            .map(|&(_, off, len)| (off, len))
            .collect();

        let offset = first_fit_offset_u32(conflicting, aligned_len, SHARED_SCRATCH_ALIGN);
        let end_offset = offset.saturating_add(aligned_len);
        if end_offset <= scratch_smem_cap {
            placed_smem.push((key, offset, aligned_len));
            peak_smem = peak_smem.max(end_offset);
            local_shared_slots.insert(
                key,
                SharedSlot {
                    byte_offset: offset,
                    byte_len: raw_len,
                    aligned_bytes: aligned_len,
                },
            );
        } else if !needs_external_set.contains(&key) {
            // Exceeds remaining CTA SMEM budget (cap - staging): spill cleanly to Global.
            spilled_to_global.push(key);
        }
    }

    LaunchLocalScratchPlan {
        local_reg_vals,
        local_shared_slots,
        spilled_to_global,
        peak_smem_bytes: peak_smem,
    }
}

/// Precomputed per-DAG context for evaluating the actual single-owner scratch
/// placement & happens-before lifetime-reuse allocator on candidate launch
/// geometries before committing a [`crate::LogicalParticipantMap`].
pub(crate) struct LaunchScratchEstimator<'a> {
    dag: &'a StageDag,
    plan: &'a FusedLaunchPlan,
    program: Option<&'a LoopProgram>,
    stage_to_launch: Vec<usize>,
    def_uses: HashMap<ScratchValueKey, ValDefUse>,
    footprints: HashMap<ScratchValueKey, ValFootprint>,
    stmt_map: Option<HashMap<StmtId, &'a Stmt>>,
    empty_external: HashSet<ScratchValueKey>,
}

impl<'a> LaunchScratchEstimator<'a> {
    pub(crate) fn new(
        dag: &'a StageDag,
        plan: &'a FusedLaunchPlan,
        val_footprints: &HashMap<ScratchValueKey, ValFootprint>,
        external_tensors: &HashSet<TensorId>,
        program: Option<&'a LoopProgram>,
    ) -> Self {
        let n = dag.stages.len();
        let mut stage_to_launch = vec![usize::MAX; n];
        for (launch_idx, launch) in plan.launches.iter().enumerate() {
            for &st in &launch.stage_indices {
                if st < n {
                    stage_to_launch[st] = launch_idx;
                }
            }
        }
        let def_uses = collect_val_def_uses(dag, &stage_to_launch, external_tensors);
        let mut footprints = HashMap::with_capacity(def_uses.len());
        for (&key, du) in &def_uses {
            if let Ok(fp) = resolve_val_footprint(
                dag,
                du.producer_stage,
                key,
                val_footprints,
                external_tensors,
            ) {
                footprints.insert(key, fp);
            }
        }
        let stmt_map = program.map(|prog| {
            let mut map = HashMap::new();
            collect_stmt_map(&prog.body, &mut map);
            map
        });
        Self {
            dag,
            plan,
            program,
            stage_to_launch,
            def_uses,
            footprints,
            stmt_map,
            empty_external: HashSet::new(),
        }
    }

    /// Evaluate the exact shared-memory scratch bytes required by `launch_idx`
    /// for candidate `(candidate_block_threads, candidate_staging_smem_bytes)` using
    /// the single-owner [`plan_launch_local_scratch`] allocator (including register
    /// placement, lane spills, staging-aware cap enforcement, and happens-before
    /// shared-memory lifetime reuse).
    ///
    /// Returns `None` iff this candidate geometry is infeasible for final scratch
    /// placement (either `candidate_staging_smem_bytes` exceeds the CTA SMEM cap, or
    /// a `ValueReplicationScope::Lane` value spills out of Shared and cannot be
    /// placed in Global workspace).
    pub(crate) fn plan_launch_scratch_for_geometry(
        &self,
        launch_idx: usize,
        candidate_block_threads: u32,
        candidate_staging_smem_bytes: u32,
        target: &TargetContext,
    ) -> Option<u32> {
        let cta_smem_cap = target
            .max_smem_bytes_per_cta
            .min(target.max_smem_bytes_per_sm);
        if candidate_staging_smem_bytes > cta_smem_cap {
            return None;
        }
        if self.plan.group_boundaries.len() != self.plan.launches.len()
            || launch_idx >= self.plan.launches.len()
        {
            return Some(0);
        }
        let filtered_def_uses: HashMap<ScratchValueKey, ValDefUse> = self
            .def_uses
            .iter()
            .filter(|(k, du)| du.producer_launch == launch_idx && self.footprints.contains_key(k))
            .map(|(&k, v)| (k, v.clone()))
            .collect();
        if filtered_def_uses.is_empty() {
            return Some(0);
        }
        let local_plan = plan_launch_local_scratch(
            self.dag,
            self.plan,
            launch_idx,
            &self.stage_to_launch,
            &filtered_def_uses,
            &self.footprints,
            &self.empty_external,
            self.stmt_map.as_ref(),
            self.program,
            target,
            candidate_staging_smem_bytes,
            Some(candidate_block_threads.max(1)),
        );
        if local_plan
            .spilled_to_global
            .iter()
            .any(|k| self.footprints[k].scope() == ValueReplicationScope::Lane)
        {
            return None;
        }
        Some(local_plan.peak_smem_bytes)
    }
}

pub fn plan_dag_scratch_with_program(
    dag: &StageDag,
    plan: &FusedLaunchPlan,
    val_footprints: &HashMap<ScratchValueKey, ValFootprint>,
    launch_staging_smem_bytes: &[u32],
    target: &TargetContext,
    external_tensors: &HashSet<TensorId>,
    program: Option<&LoopProgram>,
) -> Result<DagScratchPlan, String> {
    let n = dag.stages.len();
    let mut stage_to_launch = vec![usize::MAX; n];
    for (launch_idx, launch) in plan.launches.iter().enumerate() {
        for &st in &launch.stage_indices {
            if st >= n {
                return Err(format!(
                    "launch {launch_idx} references out-of-range stage {st} (dag has {n})"
                ));
            }
            if stage_to_launch[st] != usize::MAX {
                return Err(format!("stage {st} assigned to multiple launches"));
            }
            stage_to_launch[st] = launch_idx;
        }
    }
    for (st, &l) in stage_to_launch.iter().enumerate() {
        if l == usize::MAX {
            return Err(format!("stage {st} is missing from FusedLaunchPlan"));
        }
    }

    if plan.group_boundaries.len() != plan.launches.len() {
        return Err(format!(
            "FusedLaunchPlan::group_boundaries len {} != launches len {} (must be built once after legalization)",
            plan.group_boundaries.len(),
            plan.launches.len()
        ));
    }
    for (launch_idx, (launch, boundary)) in plan
        .launches
        .iter()
        .zip(plan.group_boundaries.iter())
        .enumerate()
    {
        if boundary.launch_idx != launch_idx || boundary.stage_indices != launch.stage_indices {
            return Err(format!(
                "FusedLaunchPlan::group_boundaries[{launch_idx}] does not match finalized launch"
            ));
        }
    }

    if launch_staging_smem_bytes.len() != plan.launches.len() {
        return Err(format!(
            "launch_staging_smem_bytes len {} != launches len {}",
            launch_staging_smem_bytes.len(),
            plan.launches.len()
        ));
    }

    let cta_smem_cap = target
        .max_smem_bytes_per_cta
        .min(target.max_smem_bytes_per_sm);
    for (launch_idx, &staging) in launch_staging_smem_bytes.iter().enumerate() {
        if staging > cta_smem_cap {
            return Err(format!(
                "launch {launch_idx} staging SMEM ({staging} B) exceeds CTA SMEM cap ({cta_smem_cap} B)"
            ));
        }
    }

    let group_boundaries = plan.group_boundaries.clone();
    let def_uses = collect_val_def_uses(dag, &stage_to_launch, external_tensors);
    let launch_hb = build_launch_happens_before(&plan.launches, dag);
    let stmt_map: Option<HashMap<StmtId, &Stmt>> = program.map(|prog| {
        let mut map = HashMap::new();
        collect_stmt_map(&prog.body, &mut map);
        map
    });

    // Resolve exact typed footprints for every intermediate value (fail-closed).
    let mut footprints: HashMap<ScratchValueKey, ValFootprint> =
        HashMap::with_capacity(def_uses.len());
    for (&key, du) in &def_uses {
        let fp = resolve_val_footprint(
            dag,
            du.producer_stage,
            key,
            val_footprints,
            external_tensors,
        )?;
        footprints.insert(key, fp);
    }

    let mut local_reg_vals: HashSet<ScratchValueKey> = HashSet::new();
    let mut local_shared_slots: HashMap<ScratchValueKey, SharedSlot> = HashMap::new();
    let mut global_slots: HashMap<ScratchValueKey, GlobalSlot> = HashMap::new();

    let mut global_candidates: Vec<ScratchValueKey> = Vec::new();
    let mut needs_external_set: HashSet<ScratchValueKey> = HashSet::new();

    // Sort all intermediate values deterministically by (producer_launch, producer_stage, key).
    let mut all_keys: Vec<ScratchValueKey> = def_uses.keys().copied().collect();
    all_keys.sort_unstable_by(|a, b| {
        let da = &def_uses[a];
        let db = &def_uses[b];
        da.producer_launch
            .cmp(&db.producer_launch)
            .then_with(|| da.producer_stage.cmp(&db.producer_stage))
            .then_with(|| a.cmp(b))
    });

    // Classify external publication (`GlobalSlot`) independently from local
    // forwarding (`Registers` / `Shared`), so mixed fan-out values receive BOTH.
    for &key in &all_keys {
        let du = &def_uses[&key];
        let boundary = &group_boundaries[du.producer_launch];

        let has_non_replicated_external_consumer = match key {
            ScratchValueKey::Ssa(_) => du.consumer_stages.iter().any(|&c| {
                let c_launch = stage_to_launch[c];
                c_launch != du.producer_launch
                    && !ssa_replicated_into_launch(plan, du.producer_stage, c_launch)
            }),
            ScratchValueKey::Tensor(_) => du.touched_launches.len() > 1,
        };
        let needs_external =
            has_non_replicated_external_consumer || !boundary.internal_vals.contains(&key);

        if needs_external {
            needs_external_set.insert(key);
            global_candidates.push(key);
        }
    }

    // Run the single-owner per-launch local scratch classifier and happens-before
    // shared-memory packer for every launch.
    let mut launch_smem_bytes = vec![0u32; plan.launches.len()];
    for launch_idx in 0..plan.launches.len() {
        let local_plan = plan_launch_local_scratch(
            dag,
            plan,
            launch_idx,
            &stage_to_launch,
            &def_uses,
            &footprints,
            &needs_external_set,
            stmt_map.as_ref(),
            program,
            target,
            launch_staging_smem_bytes[launch_idx],
            None,
        );
        local_reg_vals.extend(local_plan.local_reg_vals);
        local_shared_slots.extend(local_plan.local_shared_slots);
        global_candidates.extend(local_plan.spilled_to_global);
        launch_smem_bytes[launch_idx] = local_plan.peak_smem_bytes;
    }

    // Pack Global workspace arena with happens-before reuse (`StageDag::can_reach`).
    global_candidates.sort_unstable_by(|a, b| {
        let da = &def_uses[a];
        let db = &def_uses[b];
        let ba = footprints[a].static_byte_len().unwrap_or(0);
        let bb = footprints[b].static_byte_len().unwrap_or(0);
        da.producer_launch
            .cmp(&db.producer_launch)
            .then_with(|| da.producer_stage.cmp(&db.producer_stage))
            .then_with(|| bb.cmp(&ba))
            .then_with(|| a.cmp(b))
    });
    global_candidates.dedup();

    // Fail closed if any `ValueReplicationScope::Lane` value escapes to Global:
    // global workspace slots have no per-thread/lane privatization mode, so
    // placing a lane-scoped value in Global would cause an intra-CTA data race.
    for &key in &global_candidates {
        let fp = &footprints[&key];
        match fp.scope() {
            ValueReplicationScope::Invocation | ValueReplicationScope::Cta => {}
            ValueReplicationScope::Lane => {
                let du = &def_uses[&key];
                return Err(format!(
                    "ValueReplicationScope::Lane value {:?} (produced by stage {}) cannot be placed in Global workspace without per-lane privatization",
                    key, du.producer_stage
                ));
            }
        }
    }

    // Partition into Invocation-scoped slots first (`[0 .. inv_zone_end)`) and
    // CTA-scoped slots second (`[inv_zone_end .. total_workspace_bytes)`) so
    // `plan_program_scratch_workspace` replicates ONLY the CTA-scoped zone per CTA
    // without multiplying Invocation-scoped tensors by `max_cta_replicas`.
    let (inv_candidates, cta_candidates): (Vec<ScratchValueKey>, Vec<ScratchValueKey>) =
        global_candidates
            .into_iter()
            .partition(|k| footprints[k].scope() == ValueReplicationScope::Invocation);

    let schedule_dag = build_schedule_dag_topology(&plan.launches, dag, &stage_to_launch);
    let mut total_global_workspace_bytes = 0u64;
    let mut running_sym = SymExpr::Const(0);
    let mut has_any_dynamic = false;

    for group in [inv_candidates, cta_candidates] {
        if group.is_empty() {
            continue;
        }
        let mut static_items: Vec<(ScratchValueKey, u64, u64)> = Vec::new();
        let mut dag_buffers: Vec<seismic_memory::placement::DagBuffer> = Vec::new();
        let mut dynamic_keys: Vec<ScratchValueKey> = Vec::new();

        for key in group {
            let fp = &footprints[&key];
            let Some(byte_len) = fp.static_byte_len() else {
                dynamic_keys.push(key);
                continue;
            };
            let aligned_len = if byte_len == 0 {
                0
            } else {
                align_up_u64(byte_len, GLOBAL_WORKSPACE_ALIGN)
            };
            let du = &def_uses[&key];
            dag_buffers.push(seismic_memory::placement::DagBuffer {
                life: val_dag_buffer_life(du, dag.stages.len()),
                bytes: aligned_len,
            });
            static_items.push((key, byte_len, aligned_len));
        }

        let placed = seismic_memory::placement::place_dag(&schedule_dag, &dag_buffers);
        let group_static_bytes = placed.bytes;
        for ((key, byte_len, aligned_len), offset) in
            static_items.into_iter().zip(placed.offsets)
        {
            if !has_any_dynamic {
                let base_u64 = match &running_sym {
                    SymExpr::Const(c) => *c as u64,
                    _ => 0,
                };
                let abs_off = base_u64.saturating_add(offset);
                total_global_workspace_bytes =
                    total_global_workspace_bytes.max(abs_off.saturating_add(aligned_len));
                global_slots.insert(key, GlobalSlot::static_slot(abs_off, byte_len, aligned_len));
            } else {
                let abs_sym = sym_add(running_sym.clone(), SymExpr::Const(offset as i64));
                global_slots.insert(
                    key,
                    GlobalSlot::symbolic_slot(
                        abs_sym,
                        SymExpr::Const(byte_len as i64),
                        SymExpr::Const(aligned_len as i64),
                        ScratchPrivatizationMode::None,
                    ),
                );
            }
        }

        if group_static_bytes > 0 {
            let group_static_aligned = align_up_u64(group_static_bytes, GLOBAL_WORKSPACE_ALIGN);
            running_sym = sym_add(running_sym, SymExpr::Const(group_static_aligned as i64));
        }

        if !dynamic_keys.is_empty() {
            has_any_dynamic = true;
            struct DynChain {
                members: Vec<(ScratchValueKey, SymExpr, SymExpr)>,
                width: SymExpr,
            }
            let mut chains: Vec<DynChain> = Vec::new();
            for key in dynamic_keys {
                let du = &def_uses[&key];
                let fp = &footprints[&key];
                let byte_len = fp.symbolic_byte_len();
                let slice_bytes = fp.aligned_symbolic_byte_len(GLOBAL_WORKSPACE_ALIGN);

                let mut attached = false;
                for chain in &mut chains {
                    let last_key = chain.members.last().expect("chain non-empty").0;
                    let last_du = &def_uses[&last_key];
                    if val_strictly_precedes(dag, &launch_hb, last_du, du) {
                        chain.width = sym_max(chain.width.clone(), slice_bytes.clone());
                        chain
                            .members
                            .push((key, byte_len.clone(), slice_bytes.clone()));
                        attached = true;
                        break;
                    }
                }
                if !attached {
                    chains.push(DynChain {
                        width: slice_bytes.clone(),
                        members: vec![(key, byte_len, slice_bytes)],
                    });
                }
            }

            running_sym = sym_align_up(running_sym, GLOBAL_WORKSPACE_ALIGN);
            for chain in chains {
                let chain_base = running_sym.clone();
                for (key, byte_len, slice_bytes) in chain.members {
                    global_slots.insert(
                        key,
                        GlobalSlot::symbolic_slot(
                            chain_base.clone(),
                            byte_len,
                            slice_bytes,
                            ScratchPrivatizationMode::None,
                        ),
                    );
                }
                running_sym = sym_add(running_sym, chain.width);
            }
        }
    }

    let total_workspace_bytes = if has_any_dynamic {
        running_sym
    } else {
        SymExpr::Const(total_global_workspace_bytes as i64)
    };

    // Assemble final per-value allocations and explicit `ValId -> TensorId` bindings.
    let mut allocations: HashMap<ScratchValueKey, ValScratchAllocation> =
        HashMap::with_capacity(all_keys.len());
    let mut val_tensors: HashMap<ValId, TensorId> = HashMap::new();
    for key in all_keys {
        let du = &def_uses[&key];
        let fp = footprints[&key].clone();
        if let ScratchValueKey::Ssa(val) = key {
            if let Some(tid) = linked_tensor_for_stage_val(dag, du.producer_stage, val) {
                if !external_tensors.contains(&tid) {
                    val_tensors.insert(val, tid);
                }
            }
        }
        let shared_slot = local_shared_slots.get(&key).copied();
        let external_slot = global_slots.get(&key).cloned();
        let local_forwarding = if local_reg_vals.contains(&key) {
            Some(ScratchTier::Registers)
        } else if shared_slot.is_some() {
            Some(ScratchTier::Shared)
        } else {
            None
        };
        let (tier, byte_offset, aligned_bytes) = if let Some(ref g) = external_slot {
            (
                ScratchTier::Global,
                g.static_byte_offset().unwrap_or(0),
                g.static_aligned_bytes().unwrap_or(0),
            )
        } else if let Some(s) = shared_slot {
            (
                ScratchTier::Shared,
                u64::from(s.byte_offset),
                u64::from(s.aligned_bytes),
            )
        } else {
            (ScratchTier::Registers, 0, 0)
        };
        let byte_len = if tier == ScratchTier::Shared {
            let key_dtype = program.and_then(|prog| match key {
                ScratchValueKey::Tensor(tid) => prog
                    .tensors
                    .iter()
                    .find(|d| d.id == tid)
                    .map(|d| d.view.decoded_dtype),
                ScratchValueKey::Ssa(_) => None,
            });
            fp.static_shared_byte_len(key_dtype).unwrap_or(0)
        } else {
            fp.static_byte_len().unwrap_or(0)
        };
        allocations.insert(
            key,
            ValScratchAllocation {
                key,
                tier,
                producer_stage: du.producer_stage,
                producer_launch: du.producer_launch,
                footprint: fp,
                local_forwarding,
                shared_slot,
                external_slot,
                byte_offset,
                byte_len,
                aligned_bytes,
            },
        );
    }

    Ok(DagScratchPlan {
        allocations,
        val_tensors,
        group_boundaries,
        launch_staging_smem_bytes: launch_staging_smem_bytes.to_vec(),
        launch_smem_bytes,
        total_global_workspace_bytes,
        total_workspace_bytes,
    })
}

fn is_sorted_unique_keys(keys: &[ScratchValueKey]) -> bool {
    keys.windows(2).all(|w| w[0] < w[1])
}

fn ranges_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < a.1 && b.0 < b.1 && a.0 < b.1 && b.0 < a.1
}

/// Structurally verify all invariants of a [`FusedLaunchPlan`] and its
/// [`DagScratchPlan`] against `dag` and `target`:
///
/// 1. Every stage in `dag` belongs to exactly one launch, and `group_boundaries`
///    are sorted, deduplicated, and aligned 1:1 with `plan.launches`.
/// 2. **Live-in soundness:** No consumer stage reads a value not in its group's
///    `live_ins` or produced by an earlier stage in the same group.
/// 3. **Cross-launch soundness:** Every cross-launch RAW value appears in its
///    producer's `live_outs`, its consumer's `live_ins`, and is allocated in
///    [`ScratchTier::Global`].
/// 4. **Non-overlapping `Shared` & `Global` slots:** No two simultaneously live
///    `Shared` or `Global` slots overlap in byte range (using
///    [`StageDag::can_reach`]).
/// 5. **SMEM capacity:** Total `Shared` bytes per group
///    `<= target.max_smem_bytes_per_cta`.
pub fn verify_partition_and_scratch_plan(
    dag: &StageDag,
    plan: &FusedLaunchPlan,
    scratch: &DagScratchPlan,
    target: &TargetContext,
) -> Result<(), ScratchPlanVerifyError> {
    verify_partition_and_scratch_plan_with_external_tensors(
        dag,
        plan,
        scratch,
        target,
        &HashSet::new(),
    )
}

pub fn verify_partition_and_scratch_plan_with_external_tensors(
    dag: &StageDag,
    plan: &FusedLaunchPlan,
    scratch: &DagScratchPlan,
    target: &TargetContext,
    external_tensors: &HashSet<TensorId>,
) -> Result<(), ScratchPlanVerifyError> {
    verify_partition_and_scratch_plan_with_program(
        dag,
        plan,
        scratch,
        target,
        external_tensors,
        None,
    )
}

pub fn verify_partition_and_scratch_plan_with_program(
    dag: &StageDag,
    plan: &FusedLaunchPlan,
    scratch: &DagScratchPlan,
    target: &TargetContext,
    external_tensors: &HashSet<TensorId>,
    program: Option<&LoopProgram>,
) -> Result<(), ScratchPlanVerifyError> {
    let n = dag.stages.len();
    let mut stage_to_launch = vec![usize::MAX; n];
    let mut stage_to_local = vec![usize::MAX; n];
    for (launch_idx, launch) in plan.launches.iter().enumerate() {
        for (local_idx, &st) in launch.stage_indices.iter().enumerate() {
            if st >= n {
                return Err(ScratchPlanVerifyError::PartitionStageMismatch {
                    detail: format!("launch {launch_idx} references out-of-range stage {st}"),
                });
            }
            if stage_to_launch[st] != usize::MAX {
                return Err(ScratchPlanVerifyError::PartitionStageMismatch {
                    detail: format!("stage {st} appears in multiple launches"),
                });
            }
            stage_to_launch[st] = launch_idx;
            stage_to_local[st] = local_idx;
        }
    }
    for (st, &l) in stage_to_launch.iter().enumerate() {
        if l == usize::MAX {
            return Err(ScratchPlanVerifyError::PartitionStageMismatch {
                detail: format!("stage {st} missing from partition"),
            });
        }
    }

    if scratch.group_boundaries.len() != plan.launches.len() {
        return Err(ScratchPlanVerifyError::MalformedGroupBoundary {
            launch_idx: 0,
            detail: format!(
                "group_boundaries len {} != launches len {}",
                scratch.group_boundaries.len(),
                plan.launches.len()
            ),
        });
    }

    // 1 & 2. Validate boundary well-formedness and live-in soundness per group.
    for (launch_idx, (launch, boundary)) in plan
        .launches
        .iter()
        .zip(scratch.group_boundaries.iter())
        .enumerate()
    {
        if boundary.launch_idx != launch_idx || boundary.stage_indices != launch.stage_indices {
            return Err(ScratchPlanVerifyError::MalformedGroupBoundary {
                launch_idx,
                detail: "boundary launch_idx or stage_indices mismatch".to_string(),
            });
        }
        if !is_sorted_unique_keys(&boundary.live_ins)
            || !is_sorted_unique_keys(&boundary.live_outs)
            || !is_sorted_unique_keys(&boundary.internal_vals)
        {
            return Err(ScratchPlanVerifyError::MalformedGroupBoundary {
                launch_idx,
                detail: "live_ins, live_outs, and internal_vals must be sorted and deduplicated"
                    .to_string(),
            });
        }

        let mut available: HashSet<ScratchValueKey> = boundary.live_ins.iter().copied().collect();
        for &(src, _, rule) in &launch.applied_rules {
            if rule == FusionRule::ScalarPreambleReplicate && src < n {
                for key in stage_produced_keys(dag, src) {
                    if matches!(key, ScratchValueKey::Ssa(_)) {
                        available.insert(key);
                    }
                }
            }
        }
        for &st in &launch.stage_indices {
            for key in stage_consumed_keys(dag, st) {
                if !available.contains(&key) {
                    return Err(ScratchPlanVerifyError::MissingLiveIn {
                        launch_idx,
                        stage_idx: st,
                        val: key,
                    });
                }
            }
            for key in stage_produced_keys(dag, st) {
                available.insert(key);
            }
        }
    }

    // Reconstruct def-use & launch happens-before from `StageDag::can_reach`.
    let def_uses = collect_val_def_uses(dag, &stage_to_launch, external_tensors);
    let launch_hb = build_launch_happens_before(&plan.launches, dag);

    if scratch.launch_smem_bytes.len() != plan.launches.len()
        || scratch.launch_staging_smem_bytes.len() != plan.launches.len()
    {
        return Err(ScratchPlanVerifyError::MalformedGroupBoundary {
            launch_idx: 0,
            detail: format!(
                "launch SMEM vectors (staging={}, scratch={}) must match launches len {}",
                scratch.launch_staging_smem_bytes.len(),
                scratch.launch_smem_bytes.len(),
                plan.launches.len()
            ),
        });
    }

    // 3. Validate per-allocation internal invariants and cross-launch soundness.
    let stmt_map: Option<HashMap<StmtId, &Stmt>> = program.map(|prog| {
        let mut map = HashMap::new();
        collect_stmt_map(&prog.body, &mut map);
        map
    });
    for alloc in scratch.allocations.values() {
        if let Some(tid) = scratch.tensor_for_key(alloc.key) {
            if external_tensors.contains(&tid) {
                return Err(ScratchPlanVerifyError::InvalidAllocation {
                    val: alloc.key,
                    detail: format!(
                        "external caller-owned tensor {tid:?} must never be allocated in DagScratchPlan"
                    ),
                });
            }
        }
        if alloc.local_forwarding == Some(ScratchTier::Global) {
            return Err(ScratchPlanVerifyError::InvalidAllocation {
                val: alloc.key,
                detail: "local_forwarding must be None, Registers, or Shared (never Global)"
                    .to_string(),
            });
        }
        if alloc.local_forwarding == Some(ScratchTier::Registers) {
            if let Some(du) = def_uses.get(&alloc.key) {
                let launch = &plan.launches[du.producer_launch];
                if local_consumers_require_shared(
                    dag,
                    launch,
                    alloc.key,
                    du,
                    &alloc.footprint,
                    &stage_to_launch,
                ) || requires_indexed_on_chip_backing(
                    dag,
                    launch,
                    alloc.key,
                    du,
                    &alloc.footprint,
                    &stage_to_launch,
                    stmt_map.as_ref(),
                ) {
                    return Err(ScratchPlanVerifyError::InvalidAllocation {
                        val: alloc.key,
                        detail: "ScratchTier::Registers is unsound for cross-lane/reduction consumers or multi-element-per-thread non-contraction tensors".to_string(),
                    });
                }
            }
        }
        if (alloc.local_forwarding == Some(ScratchTier::Shared)) != alloc.shared_slot.is_some() {
            return Err(ScratchPlanVerifyError::InvalidAllocation {
                val: alloc.key,
                detail: "local_forwarding == Some(Shared) must match shared_slot.is_some()"
                    .to_string(),
            });
        }
        if alloc.shared_slot.is_some()
            && matches!(alloc.footprint, ValFootprint::Static { elem_bytes: 2, .. })
            && !target.supports_shared_u16()
        {
            return Err(ScratchPlanVerifyError::InvalidAllocation {
                val: alloc.key,
                detail: format!(
                    "16-bit SharedSlot admitted on target '{}' without supports_shared_u16",
                    target.name
                ),
            });
        }
        if let Some(slot) = &alloc.external_slot {
            if alloc.tier != ScratchTier::Global {
                return Err(ScratchPlanVerifyError::InvalidAllocation {
                    val: alloc.key,
                    detail: format!(
                        "allocation with external_slot must have tier Global, got {:?}",
                        alloc.tier
                    ),
                });
            }
            if slot.is_non_empty() {
                match alloc.footprint.scope() {
                    ValueReplicationScope::Invocation | ValueReplicationScope::Cta => {}
                    ValueReplicationScope::Lane => {
                        if !matches!(slot.privatization, ScratchPrivatizationMode::PerAxis { .. }) {
                            return Err(ScratchPlanVerifyError::InvalidAllocation {
                                val: alloc.key,
                                detail: format!(
                                    "ValueReplicationScope::Lane value placed in Global workspace without per-lane privatization (privatization={:?})",
                                    slot.privatization
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    let verify_cross_launch = |p_launch: usize,
                               c_launch: usize,
                               key: ScratchValueKey|
     -> Result<(), ScratchPlanVerifyError> {
        if !scratch.group_boundaries[p_launch]
            .live_outs
            .contains(&key)
        {
            return Err(ScratchPlanVerifyError::CrossLaunchTierViolation {
                val: key,
                producer_launch: p_launch,
                consumer_launch: c_launch,
                detail: "missing from producer live_outs".to_string(),
            });
        }
        if !scratch.group_boundaries[c_launch]
            .live_ins
            .contains(&key)
        {
            return Err(ScratchPlanVerifyError::CrossLaunchTierViolation {
                val: key,
                producer_launch: p_launch,
                consumer_launch: c_launch,
                detail: "missing from consumer live_ins".to_string(),
            });
        }
        match scratch.allocations.get(&key) {
            Some(alloc) if alloc.tier == ScratchTier::Global && alloc.external_slot.is_some() => {
                Ok(())
            }
            other => Err(ScratchPlanVerifyError::CrossLaunchTierViolation {
                val: key,
                producer_launch: p_launch,
                consumer_launch: c_launch,
                detail: format!(
                    "expected ScratchTier::Global with external_slot, got {:?}",
                    other.map(|a| (a.tier, a.external_slot.is_some()))
                ),
            }),
        }
    };

    for du in def_uses.values() {
        for &c_stage in &du.consumer_stages {
            let c_launch = stage_to_launch[c_stage];
            match du.key {
                ScratchValueKey::Ssa(_) => {
                    let locally_defined_before_use = du.writer_stages.iter().any(|&w| {
                        stage_to_launch[w] == c_launch
                            && stage_to_local[w] < stage_to_local[c_stage]
                    }) || ssa_replicated_into_launch(plan, du.producer_stage, c_launch);
                    if c_launch != du.producer_launch && !locally_defined_before_use {
                        verify_cross_launch(du.producer_launch, c_launch, du.key)?;
                    }
                }
                ScratchValueKey::Tensor(_) => {
                    // For mutable tensor memory, an earlier write inside `c_launch`
                    // may only be a partial overwrite and does NOT kill an incoming
                    // cross-launch definition from another launch.
                    for &w_stage in &du.writer_stages {
                        let w_launch = stage_to_launch[w_stage];
                        if w_launch != c_launch && dag.can_reach(w_stage, c_stage) {
                            verify_cross_launch(w_launch, c_launch, du.key)?;
                        }
                    }
                }
            }
        }
    }

    // 4 & 5. Check ALL Shared slots per launch (both Shared-only and mixed fan-out
    //        local_forwarding slots): unified staging + scratch SMEM cap + non-overlap.
    let smem_cap = u64::from(target.max_smem_bytes_per_cta);
    let mut shared_by_launch: HashMap<usize, Vec<(ScratchValueKey, SharedSlot)>> = HashMap::new();
    let mut global_slots: Vec<(ScratchValueKey, GlobalSlot)> = Vec::new();

    for alloc in scratch.allocations.values() {
        if let Some(slot) = alloc.shared_slot {
            shared_by_launch
                .entry(alloc.producer_launch)
                .or_default()
                .push((alloc.key, slot));
        }
        if let Some(slot) = &alloc.external_slot {
            global_slots.push((alloc.key, slot.clone()));
        }
    }

    for launch_idx in 0..plan.launches.len() {
        let staging = u64::from(scratch.launch_staging_smem_bytes[launch_idx]);
        let reported_scratch = u64::from(scratch.launch_smem_bytes[launch_idx]);
        let total_reported = staging.saturating_add(reported_scratch);
        if total_reported > smem_cap {
            return Err(ScratchPlanVerifyError::SharedMemoryOverflow {
                launch_idx,
                used_bytes: total_reported,
                cap_bytes: smem_cap,
            });
        }
    }

    for (launch_idx, mut slots) in shared_by_launch {
        slots.sort_unstable_by_key(|(v, _)| *v);
        let staging = u64::from(
            scratch
                .launch_staging_smem_bytes
                .get(launch_idx)
                .copied()
                .unwrap_or(0),
        );
        let mut peak_end = 0u64;
        for &(_, slot) in &slots {
            let slot_len = u64::from(slot.aligned_bytes.max(slot.byte_len));
            let end = u64::from(slot.byte_offset).saturating_add(slot_len);
            peak_end = peak_end.max(end);
        }
        let total_used = staging.saturating_add(peak_end);
        if total_used > smem_cap {
            return Err(ScratchPlanVerifyError::SharedMemoryOverflow {
                launch_idx,
                used_bytes: total_used,
                cap_bytes: smem_cap,
            });
        }
        for i in 0..slots.len() {
            let (va, sa) = slots[i];
            let ra = (
                u64::from(sa.byte_offset),
                u64::from(sa.byte_offset)
                    .saturating_add(u64::from(sa.aligned_bytes.max(sa.byte_len))),
            );
            for &(vb, sb) in &slots[(i + 1)..] {
                let rb = (
                    u64::from(sb.byte_offset),
                    u64::from(sb.byte_offset)
                        .saturating_add(u64::from(sb.aligned_bytes.max(sb.byte_len))),
                );
                if ranges_overlap(ra, rb) {
                    let ordered = match (def_uses.get(&va), def_uses.get(&vb)) {
                        (Some(da), Some(db)) => {
                            val_strictly_precedes_in_launch(
                                dag,
                                launch_idx,
                                &stage_to_launch,
                                da,
                                db,
                            ) || val_strictly_precedes_in_launch(
                                dag,
                                launch_idx,
                                &stage_to_launch,
                                db,
                                da,
                            )
                        }
                        _ => false,
                    };
                    if !ordered {
                        return Err(ScratchPlanVerifyError::OverlappingSharedSlots {
                            launch_idx,
                            val_a: va,
                            val_b: vb,
                            range_a: ra,
                            range_b: rb,
                        });
                    }
                }
            }
        }
    }

    // Check Global slots: non-overlapping unless strictly ordered via `StageDag::can_reach`.
    global_slots.sort_unstable_by_key(|(v, _)| *v);
    for i in 0..global_slots.len() {
        let (va, ga) = &global_slots[i];
        let static_ra = match (ga.static_byte_offset(), ga.static_aligned_bytes(), ga.static_byte_len()) {
            (Some(off), Some(aligned), Some(len)) => Some((off, off.saturating_add(aligned.max(len)))),
            _ => None,
        };
        for (vb, gb) in &global_slots[(i + 1)..] {
            let static_rb = match (gb.static_byte_offset(), gb.static_aligned_bytes(), gb.static_byte_len()) {
                (Some(off), Some(aligned), Some(len)) => {
                    Some((off, off.saturating_add(aligned.max(len))))
                }
                _ => None,
            };
            let overlaps = match (static_ra, static_rb) {
                (Some(ra), Some(rb)) => ranges_overlap(ra, rb).then_some((ra, rb)),
                _ => (ga.is_non_empty() && gb.is_non_empty() && ga.byte_offset == gb.byte_offset)
                    .then_some(((0, 1), (0, 1))),
            };
            if let Some((ra, rb)) = overlaps {
                let ordered = match (def_uses.get(va), def_uses.get(vb)) {
                    (Some(da), Some(db)) => {
                        val_strictly_precedes(dag, &launch_hb, da, db)
                            || val_strictly_precedes(dag, &launch_hb, db, da)
                    }
                    _ => false,
                };
                if !ordered {
                    return Err(ScratchPlanVerifyError::OverlappingGlobalSlots {
                        val_a: *va,
                        val_b: *vb,
                        range_a: ra,
                        range_b: rb,
                    });
                }
            }
        }
    }

    Ok(())
}

// ---- Single-Owner Program-Wide Scratch Workspace Packing ----

/// Allocation for a single intra-stage or non-DAG [`TensorRole::Scratch`]
/// tensor packed into the unified workspace by `seismic-schedule::scratch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorScratchAllocation {
    pub tensor: TensorId,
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

fn collect_parallel_loops_in_block(
    block: &Block,
    domain_kinds: &HashMap<WorkDomainId, WorkDomainKind>,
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
                    out.push((body.scope, ordinal));
                }
                collect_parallel_loops_in_block(body, domain_kinds, out)?;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_parallel_loops_in_block(then_block, domain_kinds, out)?;
                collect_parallel_loops_in_block(else_block, domain_kinds, out)?;
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_parallel_loops_in_block(cond_block, domain_kinds, out)?;
                collect_parallel_loops_in_block(body, domain_kinds, out)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Returns `true` iff every enclosing parallel axis in `enclosing_axes` is
/// structurally proven to map 1:1 to a CTA grid coordinate
/// (`AxisBinding::CtaDirect` or `AxisBinding::CtaLinearized`) in
/// `kernel.coordinate_map()`, guaranteeing zero intra-CTA concurrency across
/// those axes.
fn enclosing_axes_proven_cta_only(
    kernel: &ScheduledKernel,
    enclosing_axes: &[ParallelAxisOrdinal],
) -> bool {
    if enclosing_axes.is_empty() {
        return true;
    }
    let mut used_direct_dims = HashSet::with_capacity(enclosing_axes.len());
    let mut used_linearized_dims = HashSet::with_capacity(enclosing_axes.len());
    let mut used_linearized_axes = HashSet::with_capacity(enclosing_axes.len());
    enclosing_axes.iter().all(|ord| {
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
    })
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
/// Returns `true` iff `tid` is a `TensorRole::Scratch` tensor whose non-disjoint
/// enclosing parallel axes are non-empty and contained exclusively within
/// `cta_axes` (1:1 CTA-bound outer axes), guaranteeing `PerCta` (or CTA-local
/// `Shared`) privatization whenever `tid` is touched by only one launch.
pub(crate) fn scratch_is_cta_private_under_axes(
    program: &LoopProgram,
    tid: TensorId,
    cta_axes: &[AxisId],
) -> bool {
    let is_scratch = program
        .tensors
        .iter()
        .any(|d| d.id == tid && d.role == TensorRole::Scratch);
    if !is_scratch {
        return false;
    }
    let scratch_owners = program.scratch_owner_scopes();
    let scope_tree = ScopeTree::build(&program.body);
    let domain_kinds: HashMap<WorkDomainId, WorkDomainKind> = program
        .work_domains
        .iter()
        .map(|wd| (wd.id, wd.kind))
        .collect();
    let mut parallel_loops: Vec<(ControlScopeId, ParallelAxisOrdinal)> = Vec::new();
    if collect_parallel_loops_in_block(&program.body, &domain_kinds, &mut parallel_loops).is_err() {
        return false;
    }
    let Ok(enclosing_axes) = enclosing_parallel_axes_for_scratch_tensor(
        program,
        tid,
        &scratch_owners,
        &scope_tree,
        &parallel_loops,
    ) else {
        return false;
    };
    !enclosing_axes.is_empty()
        && enclosing_axes
            .iter()
            .all(|ord| cta_axes.contains(&ord.axis))
}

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
                .is_some_and(|k| enclosing_axes_proven_cta_only(k, enclosing_axes)) =>
        {
            match kernels[*only_idx].grid().clone() {
                DispatchGrid::Direct([
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]) => ScratchPrivatizationMode::None,
                DispatchGrid::Direct(grid) => ScratchPrivatizationMode::PerCta { grid },
                DispatchGrid::Indirect { max_grid, .. } => {
                    if sym_grid_has_positive_envelope(&max_grid) {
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
        collect_parallel_loops_in_block(&program.body, &domain_kinds, &mut parallel_loops)?;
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
                    promoted_tensors.insert(tid);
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
            let has_contract = k
                .graph()
                .nodes
                .iter()
                .any(|n| matches!(n.kind, crate::ScheduledNodeKind::Contract { .. }));
            launch_smem_eligible[l_idx] = !has_contract && k.block()[0] > 1;
            let mut dag_staging = 0u32;
            let mut dag_scratch = 0u32;
            if let Some(spec) = launch_specs.get(l_idx) {
                if let Some(plan) = plans.get(spec.plan_index) {
                    dag_staging = plan.staging_smem_bytes(spec.local_launch_idx);
                    dag_scratch = plan.scratch_smem_bytes(spec.local_launch_idx);
                }
            }
            let budget_smem = k.budget().smem_bytes;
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
            if smem_cap_per_cta > 0
                && dtype_smem_ok
                && decl.role == TensorRole::Scratch
                && touching.len() == 1
                && !per_axis_dag_priv.contains_key(&decl.id)
            {
                let l_idx = touching[0];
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
                                        | crate::AxisBinding::CtaLinearized { .. },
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
            if seen_split_reduce_tids.insert(spec.partial_tensor) {
                let aligned_base = sym_align_up(running_workspace_bytes, GLOBAL_WORKSPACE_ALIGN);
                let total_bytes = spec.total_bytes_expr();
                running_workspace_bytes = sym_add(aligned_base.clone(), total_bytes.clone());
                intra_stage_allocations.push(TensorScratchAllocation {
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

/// Returns `true` iff `kernel` strictly defines `tid` before any read of `tid`
/// within its own launch body (i.e. `tid` is NOT live-in to `kernel`).
/// Conservatively returns `false` if any non-`ControlOrScalar` node exists, if
/// Checks if every load/store of `decl.id` in `kernel` indexes leading dims `0..p`
/// (`1 <= p < rank`) exclusively by the same distinct `CtaDirect`/`CtaLinearized`
/// axes of `kernel`, and trailing dims `p..rank` have a static byte size `<= cap`.
fn detect_cta_direct_prefix_smem(
    kernel: &ScheduledKernel,
    decl: &TensorDecl,
    program: &LoopProgram,
    smem_cap_per_cta: u32,
) -> Option<(usize, u32)> {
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
    let tail_bytes = static_shared_slice_bytes(program, decl, prefix_dims, smem_cap_per_cta)?;
    Some((prefix_dims, tail_bytes))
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
    use crate::fusion::{
        compute_launch_live_boundaries, partition_and_fuse_dag, DagStage, FusionCostModel,
        FusionStage, StageAccess, StageDag, StagePattern,
    };
    use crate::{
        ExecutionMapping, ResourceBudget, ResultEdge, ScheduledNode, ScheduledNodeKind,
        ValueResidency,
    };
    use seismic_loop_ir::{StmtId, TensorId, ValId, WorkDomainId};

    fn test_target(max_smem_bytes_per_cta: u32) -> TargetContext {
        TargetContext {
            name: "test-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta,
            max_smem_bytes_per_sm: max_smem_bytes_per_cta.saturating_mul(2),
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: Vec::new(),
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        }
    }

    fn test_cost_model() -> FusionCostModel {
        FusionCostModel {
            launch_overhead_us: 3.0,
            dram_bw_gb_s: 1000.0,
            dynamic_caching_union_tax: false,
        }
    }

    fn simt_mapping() -> ExecutionMapping {
        ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        }
    }

    fn make_stage(
        id: u32,
        pattern: StagePattern,
        reads_tensors: Vec<TensorId>,
        writes_tensors: Vec<TensorId>,
        reads_vals: Vec<ValId>,
        writes_vals: Vec<ValId>,
        out_val: ValId,
        out_tensor: TensorId,
        tensor_bytes: Vec<(TensorId, u64)>,
        split_k: u32,
    ) -> DagStage {
        let kind = match pattern {
            StagePattern::Contraction => ScheduledNodeKind::Contract {
                stmts: vec![StmtId(id)],
                recipes: Vec::new(),
                tile_m: 1,
                tile_n: 128,
                tile_k: 64,
                stages: 2,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            _ => ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(id)],
                parallel_output_axes: if pattern == StagePattern::Pointwise {
                    vec![0, 1]
                } else {
                    vec![0]
                },
            },
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(id)],
            kind,
            mapping: simt_mapping(),
            outputs: vec![ResultEdge {
                val: out_val,
                residency: ValueResidency::Global(out_tensor),
                consumers: Vec::new(),
            }],
        };
        let mut ds = DagStage::from_fusion_stage(
            FusionStage {
                node,
                output_tile_extent: 128,
                split_k,
                access: StageAccess::Root,
            },
            pattern,
        );
        ds.reads_tensors = reads_tensors;
        ds.writes_tensors = writes_tensors;
        ds.reads_vals = reads_vals;
        ds.writes_vals = writes_vals;
        ds.tensor_bytes = tensor_bytes.into_iter().collect();
        ds.budget = ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        };
        ds
    }

    /// Test 1: `rmsnorm -> qkv` fuses into 1 group, promotes `normalized` to
    /// `ScratchTier::Shared` (zero global round-trip), and computes exact
    /// `(live_ins, live_outs, internal_vals)` structurally.
    #[test]
    fn rmsnorm_to_qkv_promotes_normalized_zero_global_roundtrip() {
        let t_x = TensorId(0);
        let t_norm = TensorId(1);
        let t_wq = TensorId(2);
        let t_wk = TensorId(3);
        let t_wv = TensorId(4);
        let t_q = TensorId(5);
        let t_k = TensorId(6);
        let t_v = TensorId(7);

        let v_x = ValId(0);
        let v_norm = ValId(1);
        let v_wq = ValId(2);
        let v_wk = ValId(3);
        let v_wv = ValId(4);
        let v_q = ValId(5);
        let v_k = ValId(6);
        let v_v = ValId(7);

        let rmsnorm = make_stage(
            0,
            StagePattern::TileLocalReduce,
            vec![t_x],
            vec![t_norm],
            vec![v_x],
            vec![v_norm],
            v_norm,
            t_norm,
            vec![(t_x, 8192), (t_norm, 8192)],
            1,
        );
        let q_proj = make_stage(
            1,
            StagePattern::Contraction,
            vec![t_norm, t_wq],
            vec![t_q],
            vec![v_norm, v_wq],
            vec![v_q],
            v_q,
            t_q,
            vec![(t_norm, 8192), (t_q, 8192)],
            1,
        );
        let k_proj = make_stage(
            2,
            StagePattern::Contraction,
            vec![t_norm, t_wk],
            vec![t_k],
            vec![v_norm, v_wk],
            vec![v_k],
            v_k,
            t_k,
            vec![(t_norm, 8192), (t_k, 4096)],
            1,
        );
        let v_proj = make_stage(
            3,
            StagePattern::Contraction,
            vec![t_norm, t_wv],
            vec![t_v],
            vec![v_norm, v_wv],
            vec![v_v],
            v_v,
            t_v,
            vec![(t_norm, 8192), (t_v, 4096)],
            1,
        );

        let dag = StageDag::from_stages(vec![rmsnorm, q_proj, k_proj, v_proj]).expect("dag");
        let target = test_target(48 * 1024);
        let plan = partition_and_fuse_dag(&dag, &target, &test_cost_model()).expect("fuse");

        assert_eq!(
            plan.launches.len(),
            1,
            "rmsnorm -> qkv should fuse into 1 launch"
        );
        assert_eq!(plan.group_boundaries.len(), 1);
        let b = &plan.group_boundaries[0];
        assert_eq!(
            b.live_ins,
            vec![
                ScratchValueKey::Ssa(v_x),
                ScratchValueKey::Ssa(v_wq),
                ScratchValueKey::Ssa(v_wk),
                ScratchValueKey::Ssa(v_wv),
            ]
        );
        assert_eq!(b.internal_vals, vec![ScratchValueKey::Ssa(v_norm)]);
        assert_eq!(
            b.live_outs,
            vec![
                ScratchValueKey::Ssa(v_q),
                ScratchValueKey::Ssa(v_k),
                ScratchValueKey::Ssa(v_v),
            ]
        );
        assert!(
            !b.live_outs.contains(&ScratchValueKey::Ssa(v_norm)),
            "normalized activation must be excluded from global live_outs"
        );

        let scratch = plan_dag_scratch(&dag, &plan, &HashMap::new(), &[0], &target)
            .expect("scratch");
        assert_eq!(scratch.tier(v_norm), Some(ScratchTier::Shared));
        assert_eq!(
            scratch.allocation(v_norm).unwrap().local_forwarding,
            Some(ScratchTier::Shared)
        );
        assert!(scratch.allocation(v_norm).unwrap().shared_slot.is_some());
        assert!(scratch.allocation(v_norm).unwrap().external_slot.is_none());
        assert_eq!(scratch.total_global_workspace_bytes, 0);
        assert_eq!(scratch.launch_smem_bytes, vec![8192]);

        verify_partition_and_scratch_plan(&dag, &plan, &scratch, &target)
            .expect("rmsnorm -> qkv plan must pass all structural invariants");
    }

    /// Test 2: `gate * up -> silu -> down` diamond fan-out + SMEM overflow
    /// fallback to `Global` with happens-before slot reuse across sequential cuts.
    #[test]
    fn gate_up_silu_down_diamond_and_smem_overflow_happens_before_reuse() {
        // Stage 0: rmsnorm (writes v_norm, 16 KiB)
        // Stage 1: gate_proj (reads v_norm, w_gate -> writes v_gate, 2 KiB)
        // Stage 2: up_proj   (reads v_norm, w_up   -> writes v_up,   2 KiB)
        // Stage 3: silu_mul  (reads v_gate, v_up   -> writes v_act,  4 KiB)
        // Stage 4: down_proj (reads v_act, w_down  -> writes v_mid,  4 KiB, split_k = 2 -> cut!)
        // Stage 5: tail_norm (reads v_mid          -> writes v_out,  4 KiB)
        let (t_x, t_norm, t_wg, t_wu, t_gate, t_up, t_act, t_wd, t_mid, t_out) = (
            TensorId(0),
            TensorId(1),
            TensorId(2),
            TensorId(3),
            TensorId(4),
            TensorId(5),
            TensorId(6),
            TensorId(7),
            TensorId(8),
            TensorId(9),
        );
        let (v_x, v_norm, v_wg, v_wu, v_gate, v_up, v_act, v_wd, v_mid, v_out) = (
            ValId(0),
            ValId(1),
            ValId(2),
            ValId(3),
            ValId(4),
            ValId(5),
            ValId(6),
            ValId(7),
            ValId(8),
            ValId(9),
        );

        let s0 = make_stage(
            0,
            StagePattern::TileLocalReduce,
            vec![t_x],
            vec![t_norm],
            vec![v_x],
            vec![v_norm],
            v_norm,
            t_norm,
            vec![(t_norm, 16 * 1024)],
            1,
        );
        let s1 = make_stage(
            1,
            StagePattern::Contraction,
            vec![t_norm, t_wg],
            vec![t_gate],
            vec![v_norm, v_wg],
            vec![v_gate],
            v_gate,
            t_gate,
            vec![(t_norm, 16 * 1024), (t_gate, 2048)],
            1,
        );
        let s2 = make_stage(
            2,
            StagePattern::Contraction,
            vec![t_norm, t_wu],
            vec![t_up],
            vec![v_norm, v_wu],
            vec![v_up],
            v_up,
            t_up,
            vec![(t_norm, 16 * 1024), (t_up, 2048)],
            1,
        );
        let s3 = make_stage(
            3,
            StagePattern::Pointwise,
            vec![t_gate, t_up],
            vec![t_act],
            vec![v_gate, v_up],
            vec![v_act],
            v_act,
            t_act,
            vec![(t_act, 4096)],
            1,
        );
        let s4 = make_stage(
            4,
            StagePattern::Contraction,
            vec![t_act, t_wd],
            vec![t_mid],
            vec![v_act, v_wd],
            vec![v_mid],
            v_mid,
            t_mid,
            vec![(t_mid, 4096)],
            2, // split_k > 1 forces launch cut before and after down_proj
        );
        let s5 = make_stage(
            5,
            StagePattern::Pointwise,
            vec![t_mid],
            vec![t_out],
            vec![v_mid],
            vec![v_out],
            v_out,
            t_out,
            vec![(t_out, 4096)],
            1,
        );

        let dag = StageDag::from_stages(vec![s0, s1, s2, s3, s4, s5]).expect("dag");

        // Tight SMEM cap (8 KiB): `v_norm` (16 KiB) cannot fit in SMEM and MUST
        // spill cleanly to Global, while `v_gate` and `v_up` stay in Registers!
        let tight_target = test_target(8 * 1024);
        let plan = partition_and_fuse_dag(&dag, &tight_target, &test_cost_model()).expect("fuse");

        // Group 0: [s0, s1, s2, s3], Group 1: [s4], Group 2: [s5]
        assert_eq!(plan.launches.len(), 3);
        assert_eq!(plan.launches[0].stage_indices, vec![0, 1, 2, 3]);
        assert_eq!(plan.launches[1].stage_indices, vec![4]);
        assert_eq!(plan.launches[2].stage_indices, vec![5]);

        // Verify explicit boundaries.
        assert_eq!(
            plan.group_boundaries[0].live_ins,
            vec![
                ScratchValueKey::Ssa(v_x),
                ScratchValueKey::Ssa(v_wg),
                ScratchValueKey::Ssa(v_wu),
            ]
        );
        assert_eq!(
            plan.group_boundaries[0].internal_vals,
            vec![
                ScratchValueKey::Ssa(v_norm),
                ScratchValueKey::Ssa(v_gate),
                ScratchValueKey::Ssa(v_up),
            ]
        );
        assert_eq!(
            plan.group_boundaries[0].live_outs,
            vec![ScratchValueKey::Ssa(v_act)]
        );
        assert_eq!(
            plan.group_boundaries[1].live_ins,
            vec![ScratchValueKey::Ssa(v_act), ScratchValueKey::Ssa(v_wd)]
        );
        assert_eq!(
            plan.group_boundaries[1].live_outs,
            vec![ScratchValueKey::Ssa(v_mid)]
        );
        assert_eq!(
            plan.group_boundaries[2].live_ins,
            vec![ScratchValueKey::Ssa(v_mid)]
        );
        assert_eq!(
            plan.group_boundaries[2].live_outs,
            vec![ScratchValueKey::Ssa(v_out)]
        );

        let mut footprints = HashMap::new();
        footprints.insert(
            ScratchValueKey::Tensor(t_gate),
            ValFootprint::static_bytes(4, 1, ValueReplicationScope::Cta),
        );
        footprints.insert(
            ScratchValueKey::Tensor(t_up),
            ValFootprint::static_bytes(4, 1, ValueReplicationScope::Cta),
        );
        let scratch = plan_dag_scratch(&dag, &plan, &footprints, &[0, 0, 0], &tight_target)
            .expect("scratch");

        // `v_gate` & `v_up` are 1:1 Contraction -> Pointwise epilogue -> Registers!
        assert_eq!(scratch.tier(v_gate), Some(ScratchTier::Registers));
        assert_eq!(scratch.tier(v_up), Some(ScratchTier::Registers));

        // `v_norm` (16 KiB) overflowed 8 KiB SMEM -> cleanly spilled to Global!
        assert_eq!(scratch.tier(v_norm), Some(ScratchTier::Global));
        assert_eq!(scratch.launch_smem_bytes[0], 0);

        // `v_act` (launch 0 -> 1) and `v_mid` (launch 1 -> 2) are Global.
        // `v_norm` (only launch 0) strictly happens-before `v_mid` (launches 1, 2)
        // via `StageDag::can_reach`, so `v_mid` REUSES `v_norm`'s Global slot at offset 0!
        assert_eq!(scratch.tier(v_act), Some(ScratchTier::Global));
        assert_eq!(scratch.tier(v_mid), Some(ScratchTier::Global));
        assert_eq!(scratch.allocation(v_norm).unwrap().byte_offset, 0);
        assert_eq!(
            scratch.allocation(v_mid).unwrap().byte_offset,
            0,
            "v_mid should reuse v_norm's global workspace offset via happens-before"
        );
        // `v_act` overlaps with `v_norm` in launch 0, so it gets a non-overlapping offset.
        assert!(
            scratch.allocation(v_act).unwrap().byte_offset >= 16 * 1024,
            "v_act must not overlap v_norm in launch 0"
        );

        verify_partition_and_scratch_plan(&dag, &plan, &scratch, &tight_target)
            .expect("spilled diamond plan must pass all invariants");
    }

    /// Test 3: Structural invariant verifier catches missing live-ins,
    /// overlapping simultaneously-live Shared/Global slots, and SMEM overflow.
    #[test]
    fn invariant_verifier_catches_missing_live_in_overlapping_slots_and_smem_overflow() {
        let (t_x, t_a, t_b, t_c, t_out) = (
            TensorId(0),
            TensorId(1),
            TensorId(2),
            TensorId(3),
            TensorId(4),
        );
        let (v_x, v_a, v_b, v_c, v_out) = (ValId(0), ValId(1), ValId(2), ValId(3), ValId(4));

        // Diamond with two concurrent branches in separate launches (via split_k=2):
        // s0 (norm) -> s1 (branch A, split_k=2) and s2 (branch B, split_k=2) -> s3 (join)
        let s0 = make_stage(
            0,
            StagePattern::TileLocalReduce,
            vec![t_x],
            vec![t_a],
            vec![v_x],
            vec![v_a],
            v_a,
            t_a,
            vec![(t_a, 4096)],
            2,
        );
        let s1 = make_stage(
            1,
            StagePattern::Contraction,
            vec![t_a],
            vec![t_b],
            vec![v_a],
            vec![v_b],
            v_b,
            t_b,
            vec![(t_b, 4096)],
            2,
        );
        let s2 = make_stage(
            2,
            StagePattern::Contraction,
            vec![t_a],
            vec![t_c],
            vec![v_a],
            vec![v_c],
            v_c,
            t_c,
            vec![(t_c, 4096)],
            2,
        );
        let s3 = make_stage(
            3,
            StagePattern::Pointwise,
            vec![t_b, t_c],
            vec![t_out],
            vec![v_b, v_c],
            vec![v_out],
            v_out,
            t_out,
            vec![(t_out, 4096)],
            1,
        );

        let dag = StageDag::from_stages(vec![s0, s1, s2, s3]).expect("dag");
        let target = test_target(16 * 1024);
        let plan = partition_and_fuse_dag(&dag, &target, &test_cost_model()).expect("fuse");
        let staging_zeros = vec![0u32; plan.launches.len()];
        let scratch = plan_dag_scratch(&dag, &plan, &HashMap::new(), &staging_zeros, &target)
            .expect("scratch");

        // Baseline valid plan passes.
        verify_partition_and_scratch_plan(&dag, &plan, &scratch, &target).expect("valid baseline");

        // 1. Corrupt live_ins: remove `v_a` from launch 1's live_ins.
        let mut bad_live_in = scratch.clone();
        bad_live_in.group_boundaries[1].live_ins.clear();
        let err = verify_partition_and_scratch_plan(&dag, &plan, &bad_live_in, &target)
            .expect_err("must catch missing live-in");
        assert!(matches!(
            err,
            ScratchPlanVerifyError::MissingLiveIn {
                launch_idx: 1,
                val,
                ..
            } if val == ScratchValueKey::Ssa(v_a)
        ));

        // 2. Corrupt Global slots: force concurrent `v_b` and `v_c` to overlap at offset 0.
        let mut bad_global = scratch.clone();
        bad_global
            .allocations
            .get_mut(&ScratchValueKey::Ssa(v_b))
            .unwrap()
            .byte_offset = 0;
        bad_global
            .allocations
            .get_mut(&ScratchValueKey::Ssa(v_b))
            .unwrap()
            .external_slot
            .as_mut()
            .unwrap()
            .byte_offset = SymExpr::Const(0);
        bad_global
            .allocations
            .get_mut(&ScratchValueKey::Ssa(v_c))
            .unwrap()
            .byte_offset = 0;
        bad_global
            .allocations
            .get_mut(&ScratchValueKey::Ssa(v_c))
            .unwrap()
            .external_slot
            .as_mut()
            .unwrap()
            .byte_offset = SymExpr::Const(0);
        let err = verify_partition_and_scratch_plan(&dag, &plan, &bad_global, &target)
            .expect_err("must catch overlapping concurrent global slots");
        assert!(matches!(
            err,
            ScratchPlanVerifyError::OverlappingGlobalSlots { .. }
        ));

        // 3. Corrupt Shared slots: place two simultaneously-live Shared slots at offset 0
        //    AND test SMEM overflow check (including staging + scratch).
        let mut bad_shared = scratch.clone();
        bad_shared.allocations.insert(
            ScratchValueKey::Ssa(v_b),
            ValScratchAllocation {
                key: ScratchValueKey::Ssa(v_b),
                tier: ScratchTier::Shared,
                producer_stage: 1,
                producer_launch: 0,
                footprint: ValFootprint::from_static_bytes(4096, ValueReplicationScope::Cta),
                local_forwarding: Some(ScratchTier::Shared),
                shared_slot: Some(SharedSlot {
                    byte_offset: 0,
                    byte_len: 4096,
                    aligned_bytes: 4096,
                }),
                external_slot: None,
                byte_offset: 0,
                byte_len: 4096,
                aligned_bytes: 4096,
            },
        );
        bad_shared.allocations.insert(
            ScratchValueKey::Ssa(v_c),
            ValScratchAllocation {
                key: ScratchValueKey::Ssa(v_c),
                tier: ScratchTier::Shared,
                producer_stage: 2,
                producer_launch: 0,
                footprint: ValFootprint::from_static_bytes(4096, ValueReplicationScope::Cta),
                local_forwarding: Some(ScratchTier::Shared),
                shared_slot: Some(SharedSlot {
                    byte_offset: 0,
                    byte_len: 4096,
                    aligned_bytes: 4096,
                }),
                external_slot: None,
                byte_offset: 0,
                byte_len: 4096,
                aligned_bytes: 4096,
            },
        );
        // Use a single-launch plan wrapper for the Shared overlap test so cross-launch
        // check doesn't trigger first.
        let mut single_plan = plan.clone();
        single_plan.launches = vec![FusedLaunch {
            graph: crate::ScheduledGraph {
                nodes: dag.stages.iter().map(|s| s.stage.node.clone()).collect(),
            },
            stage_indices: vec![0, 1, 2, 3],
            applied_rules: Vec::new(),
            output_residencies: Vec::new(),
        }];
        single_plan.group_boundaries = compute_launch_live_boundaries(&dag, &single_plan.launches);
        bad_shared.group_boundaries = single_plan.group_boundaries.clone();
        bad_shared.launch_staging_smem_bytes = vec![0];
        bad_shared.launch_smem_bytes = vec![4096];
        let err = verify_partition_and_scratch_plan(&dag, &single_plan, &bad_shared, &target)
            .expect_err("must catch overlapping shared slots");
        assert!(matches!(
            err,
            ScratchPlanVerifyError::OverlappingSharedSlots {
                launch_idx: 0,
                ..
            }
        ));

        // 4. SMEM overflow: staging + scratch exceeds target SMEM cap.
        let tiny_target = test_target(2048);
        let err = verify_partition_and_scratch_plan(&dag, &single_plan, &bad_shared, &tiny_target)
            .expect_err("must catch SMEM overflow");
        assert!(matches!(
            err,
            ScratchPlanVerifyError::SharedMemoryOverflow {
                launch_idx: 0,
                used_bytes: 4096,
                cap_bytes: 2048,
            }
        ));
    }

    /// Test 4 (Discriminating): Combines:
    /// (a) multi-CTA private scratch (`Cta` + `Lane` footprints),
    /// (b) mixed fan-out value with BOTH an intra-group fused reader AND an
    ///     external cross-launch reader (verifying `local_forwarding` + `external_slot`),
    /// (c) tight CTA staging SMEM budget where `staging + scratch > cap` forces
    ///     spill to `Global` cleanly while `verify_partition_and_scratch_plan` passes.
    #[test]
    fn mixed_fanout_local_forwarding_and_unified_staging_smem_budget() {
        // Stage 0: rmsnorm (writes v_norm: 4 KiB CTA-private scratch)
        // Stage 1: fused_proj (Contraction in launch 0, reads v_norm -> writes v_fused: 2 KiB)
        // Stage 2: fused_epilogue (Pointwise in launch 0, reads v_fused -> writes v_local_out: 2 KiB)
        // Stage 3: ext_consumer (Contraction with split_k=2 -> cut into launch 1,
        //          reads v_norm AND v_fused across the launch boundary!)
        //
        // Notice:
        // - `v_norm` has BOTH a fused Contraction consumer (stage 1, needs Shared) AND
        //   an external cross-launch consumer (stage 3, needs Global)!
        // - `v_fused` has BOTH a fused Pointwise consumer (stage 2, needs Registers) AND
        //   an external cross-launch consumer (stage 3, needs Global)!
        let (t_x, t_norm, t_w0, t_fused, t_local_out, t_w1, t_ext_out) = (
            TensorId(0),
            TensorId(1),
            TensorId(2),
            TensorId(3),
            TensorId(4),
            TensorId(5),
            TensorId(6),
        );
        let (v_x, v_norm, v_w0, v_fused, v_local_out, v_w1, v_ext_out) = (
            ValId(0),
            ValId(1),
            ValId(2),
            ValId(3),
            ValId(4),
            ValId(5),
            ValId(6),
        );

        let s0 = make_stage(
            0,
            StagePattern::TileLocalReduce,
            vec![t_x],
            vec![t_norm],
            vec![v_x],
            vec![v_norm],
            v_norm,
            t_norm,
            vec![(t_norm, 4096)],
            1,
        );
        let s1 = make_stage(
            1,
            StagePattern::Contraction,
            vec![t_norm, t_w0],
            vec![t_fused],
            vec![v_norm, v_w0],
            vec![v_fused],
            v_fused,
            t_fused,
            vec![(t_norm, 4096), (t_fused, 2048)],
            1,
        );
        let s2 = make_stage(
            2,
            StagePattern::Pointwise,
            vec![t_fused],
            vec![t_local_out],
            vec![v_fused],
            vec![v_local_out],
            v_local_out,
            t_local_out,
            vec![(t_local_out, 2048)],
            1,
        );
        let s3 = make_stage(
            3,
            StagePattern::Contraction,
            vec![t_norm, t_fused, t_w1],
            vec![t_ext_out],
            vec![v_norm, v_fused, v_w1],
            vec![v_ext_out],
            v_ext_out,
            t_ext_out,
            vec![(t_ext_out, 4096)],
            2, // split_k > 1 forces stage 3 into its own external launch
        );

        let dag = StageDag::from_stages(vec![s0, s1, s2, s3]).expect("dag");
        let target = test_target(16 * 1024); // 16 KiB CTA SMEM cap

        // Build finalized post-legalization partition: launch 0 = [0, 1, 2], launch 1 = [3].
        let launches = vec![
            FusedLaunch {
                graph: crate::ScheduledGraph {
                    nodes: vec![
                        dag.stages[0].stage.node.clone(),
                        dag.stages[1].stage.node.clone(),
                        dag.stages[2].stage.node.clone(),
                    ],
                },
                stage_indices: vec![0, 1, 2],
                applied_rules: vec![(0, 1, FusionRule::PrologueInline)],
                output_residencies: Vec::new(),
            },
            FusedLaunch {
                graph: crate::ScheduledGraph {
                    nodes: vec![dag.stages[3].stage.node.clone()],
                },
                stage_indices: vec![3],
                applied_rules: Vec::new(),
                output_residencies: Vec::new(),
            },
        ];
        let group_boundaries = compute_launch_live_boundaries(&dag, &launches);
        let plan = FusedLaunchPlan {
            launches,
            cuts: Vec::new(),
            group_boundaries,
        };

        // Explicit typed footprints: CTA-private `v_norm` (4 KiB = 1024 x f32),
        // CTA-private `v_fused` (2 KiB = 512 x f32).
        let mut footprints = HashMap::new();
        footprints.insert(
            ScratchValueKey::Ssa(v_norm),
            ValFootprint::static_bytes(4, 1024, ValueReplicationScope::Cta),
        );
        footprints.insert(
            ScratchValueKey::Tensor(t_fused),
            ValFootprint::static_bytes(4, 1, ValueReplicationScope::Cta),
        );

        // Case A: Ample SMEM headroom (8 KiB MMA staging + 4 KiB scratch = 12 KiB <= 16 KiB).
        // Both mixed fan-out values receive BOTH local forwarding AND external publication!
        let scratch_fit = plan_dag_scratch(&dag, &plan, &footprints, &[8 * 1024, 4 * 1024], &target)
            .expect("mixed fan-out with headroom");

        let norm_alloc = scratch_fit.allocation(v_norm).expect("v_norm alloc");
        assert_eq!(norm_alloc.tier, ScratchTier::Global);
        assert_eq!(
            norm_alloc.local_forwarding,
            Some(ScratchTier::Shared),
            "fused Contraction consumer must read v_norm from CTA Shared (zero global round-trip)"
        );
        assert!(
            norm_alloc.shared_slot.is_some(),
            "v_norm must have an explicit SharedSlot for intra-group fused consumers"
        );
        assert!(
            norm_alloc.external_slot.is_some(),
            "v_norm must ALSO have an explicit GlobalSlot published for external launch 1"
        );

        let fused_alloc = scratch_fit.allocation(v_fused).expect("v_fused alloc");
        assert_eq!(fused_alloc.tier, ScratchTier::Global);
        assert_eq!(
            fused_alloc.local_forwarding,
            Some(ScratchTier::Registers),
            "fused Pointwise consumer must read v_fused from Registers (zero global round-trip)"
        );
        assert!(fused_alloc.shared_slot.is_none());
        assert!(
            fused_alloc.external_slot.is_some(),
            "v_fused must ALSO be published to GlobalSlot for external launch 1"
        );
        assert_eq!(scratch_fit.launch_staging_smem_bytes, vec![8 * 1024, 4 * 1024]);
        assert_eq!(scratch_fit.launch_smem_bytes, vec![4096, 0]);
        assert_eq!(scratch_fit.total_launch_smem_bytes(0), 12 * 1024);
        verify_partition_and_scratch_plan(&dag, &plan, &scratch_fit, &target)
            .expect("mixed fan-out plan must pass all structural invariants");

        // Case B: Tight MMA staging SMEM budget (14 KiB staging + 4 KiB scratch = 18 KiB > 16 KiB cap!).
        // `v_norm`'s Shared local forwarding MUST spill cleanly so combined staging + scratch <= 16 KiB,
        // while `v_fused` STILL forwards in Registers (0 SMEM) and both keep their GlobalSlots!
        let scratch_tight =
            plan_dag_scratch(&dag, &plan, &footprints, &[14 * 1024, 4 * 1024], &target)
                .expect("tight staging SMEM must spill cleanly to Global");

        let norm_spilled = scratch_tight.allocation(v_norm).expect("v_norm spilled");
        assert_eq!(norm_spilled.tier, ScratchTier::Global);
        assert_eq!(
            norm_spilled.local_forwarding, None,
            "14 KiB staging + 4 KiB scratch > 16 KiB cap must spill v_norm's Shared forwarding"
        );
        assert!(norm_spilled.shared_slot.is_none());
        assert!(norm_spilled.external_slot.is_some());
        assert_eq!(scratch_tight.launch_smem_bytes, vec![0, 0]);
        assert_eq!(scratch_tight.total_launch_smem_bytes(0), 14 * 1024);

        let fused_still_reg = scratch_tight.allocation(v_fused).expect("v_fused reg");
        assert_eq!(
            fused_still_reg.local_forwarding,
            Some(ScratchTier::Registers),
            "register forwarding uses 0 SMEM and survives tight staging budget"
        );
        assert!(fused_still_reg.external_slot.is_some());

        verify_partition_and_scratch_plan(&dag, &plan, &scratch_tight, &target)
            .expect("tight-staging spilled plan must pass all structural invariants");

        // Also verify that if someone corrupts staging + scratch > cap, the verifier rejects it.
        let mut bad_staging = scratch_fit.clone();
        bad_staging.launch_staging_smem_bytes[0] = 14 * 1024; // 14 KiB + 4 KiB = 18 KiB > 16 KiB
        let err = verify_partition_and_scratch_plan(&dag, &plan, &bad_staging, &target)
            .expect_err("verifier must reject staging + scratch > CTA SMEM cap");
        assert!(matches!(
            err,
            ScratchPlanVerifyError::SharedMemoryOverflow {
                launch_idx: 0,
                used_bytes: 18_432,
                cap_bytes: 16_384,
            }
        ));
    }

    /// Test 5 (EP3 Fail-Closed): Unknown/untyped intermediate value without a
    /// resolvable typed `ValFootprint` MUST fail closed (never guess `output_tile_extent * 4`).
    #[test]
    fn untyped_intermediate_val_fails_closed_without_guesswork() {
        let (v_in, v_untyped, v_out) = (ValId(10), ValId(11), ValId(12));
        let (t_in, t_out) = (TensorId(10), TensorId(11));

        let mut s0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![t_in],
            vec![],
            vec![v_in],
            vec![v_untyped],
            v_untyped,
            t_out,
            vec![], // intentionally no tensor_bytes
            1,
        );
        s0.stage.node.outputs[0].residency = ValueResidency::Register;
        let s1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![],
            vec![t_out],
            vec![v_untyped],
            vec![v_out],
            v_out,
            t_out,
            vec![(t_out, 1024)],
            1,
        );
        let dag = StageDag::from_stages(vec![s0, s1]).expect("dag");
        let target = test_target(16 * 1024);
        let plan = partition_and_fuse_dag(&dag, &target, &test_cost_model()).expect("fuse");
        let staging = vec![0u32; plan.launches.len()];

        let err = plan_dag_scratch(&dag, &plan, &HashMap::new(), &staging, &target)
            .expect_err("untyped intermediate value must fail closed");
        assert!(
            err.contains("cannot determine typed byte footprint"),
            "unexpected error: {err}"
        );
    }

    /// Test 6 (EP3 No Sentinel / No Overwrite): An SSA `ValId(0)` and a separate
    /// unbound tensor dependency `TensorId(5)` on the SAME launch MUST receive
    /// completely independent identities (`ScratchValueKey::Ssa(ValId(0))` vs
    /// `ScratchValueKey::Tensor(TensorId(5))`), independent footprints, and
    /// independent slots with zero collision or overwrite.
    #[test]
    fn ssa_val0_and_separate_tensor_dependency_do_not_collide() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, LoopProgram, PhysicalView, PureExpr, RegionValue, StorageAccess,
            StorageId, WorkDomainId,
        };

        let ssa_v0 = ValId(0);
        let t_in = TensorId(0);
        let t_dep = TensorId(5);
        let t_out = TensorId(6);

        let f32_repr = seismic_lang::registry::representation("f32").unwrap();
        let make_view = |sid: u32, len: i64| PhysicalView {
            storage: StorageId(sid),
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(len)],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        };

        let program = LoopProgram {
            source_hash: 0x55A0_0005,
            admit: AdmitContract::Standard,
            params: vec![RegionParam::Scalar(ssa_v0, DType::F32)],
            tensors: vec![
                TensorDecl {
                    id: t_in,
                    role: TensorRole::Input,
                    view: make_view(0, 256),
                },
                TensorDecl {
                    id: t_dep,
                    role: TensorRole::Scratch,
                    view: make_view(5, 256),
                },
                TensorDecl {
                    id: t_out,
                    role: TensorRole::Output,
                    view: make_view(6, 256),
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::Let {
                        dst: ssa_v0,
                        dtype: DType::F32,
                        expr: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                    },
                )],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(t_out),
            use_edges: vec![],
            work_domains: vec![],
        };

        // Stage 0: produces pure SSA `ValId(0)` (4 bytes, Register).
        let s0_ssa = DagStage {
            stage: FusionStage {
                node: ScheduledNode {
                    work_domains: vec![],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![StmtId(0)],
                        parallel_output_axes: vec![0],
                    },
                    mapping: crate::ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![crate::ResultEdge {
                        val: ssa_v0,
                        residency: ValueResidency::Register,
                        consumers: vec![],
                    }],
                },
                output_tile_extent: 1,
                split_k: 1,
                access: StageAccess::Root,
            },
            pattern: StagePattern::Pointwise,
            reads_tensors: vec![t_in],
            writes_tensors: vec![],
            reads_vals: vec![],
            writes_vals: vec![ssa_v0],
            storage_aliases: vec![],
            has_observable_effect: false,
            tensor_bytes: HashMap::new(),
            budget: ResourceBudget {
                regs_per_thread: 16,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            block_threads: 128,
            batch_m: 1,
            consumer_cta_fanout: 1,
        };

        // Stage 1: pure tensor-writing stage for `t_dep` (NO primary SSA ValId, NO sentinel ValId(0)!).
        let s1_tensor = DagStage {
            stage: FusionStage {
                node: ScheduledNode {
                    work_domains: vec![],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![StmtId(1)],
                        parallel_output_axes: vec![0],
                    },
                    mapping: crate::ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![],
                },
                output_tile_extent: 256,
                split_k: 1,
                access: StageAccess::Root,
            },
            pattern: StagePattern::TileLocalReduce,
            reads_tensors: vec![t_in],
            writes_tensors: vec![t_dep],
            reads_vals: vec![],
            writes_vals: vec![],
            storage_aliases: vec![],
            has_observable_effect: false,
            tensor_bytes: HashMap::from([(t_dep, 1024)]),
            budget: ResourceBudget {
                regs_per_thread: 16,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            block_threads: 128,
            batch_m: 1,
            consumer_cta_fanout: 1,
        };

        // Stage 2: Contraction consumer reading BOTH SSA `ValId(0)` and tensor `t_dep`.
        let s2_consumer = DagStage {
            stage: FusionStage {
                node: ScheduledNode {
                    work_domains: vec![],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![StmtId(2)],
                        parallel_output_axes: vec![0],
                    },
                    mapping: crate::ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![],
                },
                output_tile_extent: 256,
                split_k: 1,
                access: StageAccess::PrologueInline {
                    producer: 1,
                    slice: None,
                },
            },
            pattern: StagePattern::Contraction,
            reads_tensors: vec![t_dep],
            writes_tensors: vec![t_out],
            reads_vals: vec![ssa_v0],
            writes_vals: vec![],
            storage_aliases: vec![],
            has_observable_effect: false,
            tensor_bytes: HashMap::from([(t_dep, 1024), (t_out, 1024)]),
            budget: ResourceBudget {
                regs_per_thread: 16,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            block_threads: 128,
            batch_m: 1,
            consumer_cta_fanout: 1,
        };

        let dag = StageDag::from_stages(vec![s0_ssa, s1_tensor, s2_consumer]).expect("dag");
        let footprints = derive_program_val_footprints(&program, &dag);

        // Both namespaces coexist with exact footprints (ZERO overwrite!).
        assert_eq!(
            footprints.get(&ScratchValueKey::Ssa(ssa_v0)),
            Some(&ValFootprint::scalar(4, ValueReplicationScope::Invocation)),
            "SSA ValId(0) must keep its 4-byte scalar footprint"
        );
        assert_eq!(
            footprints.get(&ScratchValueKey::Tensor(t_dep)),
            Some(&ValFootprint::static_bytes(
                4,
                256,
                ValueReplicationScope::Invocation
            )),
            "TensorId(5) must keep its 1024-byte tensor footprint under ScratchValueKey::Tensor"
        );

        // Single fused launch containing all 3 stages.
        let launches = vec![FusedLaunch {
            graph: crate::ScheduledGraph {
                nodes: dag.stages.iter().map(|s| s.stage.node.clone()).collect(),
            },
            stage_indices: vec![0, 1, 2],
            applied_rules: vec![(1, 2, FusionRule::PrologueInline)],
            output_residencies: vec![],
        }];
        let group_boundaries = compute_launch_live_boundaries(&dag, &launches);
        let plan = FusedLaunchPlan {
            launches,
            cuts: vec![],
            group_boundaries,
        };

        let target = test_target(16 * 1024);
        let scratch = plan_dag_scratch(&dag, &plan, &footprints, &[0], &target)
            .expect("plan_dag_scratch with both Ssa(ValId(0)) and Tensor(TensorId(5))");
        verify_partition_and_scratch_plan(&dag, &plan, &scratch, &target)
            .expect("verify_partition_and_scratch_plan");

        let ssa_alloc = scratch
            .allocation(ScratchValueKey::Ssa(ssa_v0))
            .expect("SSA ValId(0) must have its own allocation");
        let tensor_alloc = scratch
            .allocation(ScratchValueKey::Tensor(t_dep))
            .expect("TensorId(5) must have its own allocation");

        assert_eq!(ssa_alloc.byte_len, 4);
        assert_eq!(ssa_alloc.tier, ScratchTier::Registers);
        assert_eq!(tensor_alloc.byte_len, 1024);
        assert_eq!(tensor_alloc.tier, ScratchTier::Shared);
        assert!(tensor_alloc.shared_slot.is_some());
        assert_ne!(ssa_alloc.key, tensor_alloc.key);
        assert_eq!(scratch.allocation_for_tensor(t_dep), Some(tensor_alloc));
    }

    /// Test 7 (EP3 Target Admission): 16-bit `SharedSlot` placement is admitted
    /// ONLY when `target.supports_shared_u16()` is true; targets without 16-bit
    /// shared support cleanly choose `Global` instead, and the verifier rejects
    /// any manually forged 16-bit `SharedSlot` on such a target.
    #[test]
    fn shared_u16_slot_admitted_only_when_target_supports_shared_u16() {
        let (t_x, t_norm, t_out) = (TensorId(0), TensorId(1), TensorId(2));
        let (v_x, v_norm, v_out) = (ValId(0), ValId(1), ValId(2));

        let s0 = make_stage(
            0,
            StagePattern::TileLocalReduce,
            vec![t_x],
            vec![t_norm],
            vec![v_x],
            vec![v_norm],
            v_norm,
            t_norm,
            vec![(t_norm, 2048)],
            1,
        );
        let s1 = make_stage(
            1,
            StagePattern::Contraction,
            vec![t_norm],
            vec![t_out],
            vec![v_norm],
            vec![v_out],
            v_out,
            t_out,
            vec![(t_out, 2048)],
            1,
        );
        let dag = StageDag::from_stages(vec![s0, s1]).expect("dag");
        let target_yes = test_target(16 * 1024);
        let plan = partition_and_fuse_dag(&dag, &target_yes, &test_cost_model()).expect("fuse");
        assert_eq!(plan.launches.len(), 1);

        let footprints = HashMap::from([(
            ScratchValueKey::Ssa(v_norm),
            ValFootprint::static_bytes(2, 1024, ValueReplicationScope::Cta),
        )]);

        let scratch_yes = plan_dag_scratch(&dag, &plan, &footprints, &[0], &target_yes)
            .expect("16-bit shared admitted when target supports_shared_u16");
        assert_eq!(scratch_yes.tier(v_norm), Some(ScratchTier::Shared));
        assert!(scratch_yes.allocation(v_norm).unwrap().shared_slot.is_some());
        verify_partition_and_scratch_plan(&dag, &plan, &scratch_yes, &target_yes)
            .expect("valid 16-bit shared plan");

        let mut target_no = target_yes.clone();
        target_no.supports_shared_u16 = false;
        let scratch_no = plan_dag_scratch(&dag, &plan, &footprints, &[0], &target_no)
            .expect("target without shared_u16 must cleanly fall back to Global");
        assert_eq!(scratch_no.tier(v_norm), Some(ScratchTier::Global));
        assert!(scratch_no.allocation(v_norm).unwrap().shared_slot.is_none());
        assert_eq!(scratch_no.launch_smem_bytes, vec![0]);
        verify_partition_and_scratch_plan(&dag, &plan, &scratch_no, &target_no)
            .expect("spilled fallback plan must pass verifier");

        // Verifier must reject a forged 16-bit SharedSlot on target_no.
        let err = verify_partition_and_scratch_plan(&dag, &plan, &scratch_yes, &target_no)
            .expect_err("verifier must reject 16-bit SharedSlot when supports_shared_u16 is false");
        assert!(matches!(
            err,
            ScratchPlanVerifyError::InvalidAllocation { .. }
        ));
    }

    #[test]
    fn symbolic_two_zone_dag_scratch_reuses_sequential_offsets_via_max_and_isolates_concurrent() {
        // Build a 6-stage DAG across separate launches (forced via split_k=2 cuts):
        //   s0 (produces v_static [256 B] + v_dyn_a [M * 512 * 4 B])
        //     -> s1 (consumes v_static, v_dyn_a; produces v_mid [256 B])
        //     -> s2 (consumes v_mid; produces v_dyn_b [M * 1024 * 4 B])
        //     -> s3 (consumes v_dyn_b)
        //   s0 -> s4 (concurrent with s1/s2/s3; produces v_dyn_c [M * 256 * 4 B])
        //     -> s5 (consumes v_dyn_c)
        // Here `v_dyn_a` is strictly dead after `s1` and `v_dyn_b` is only
        // produced in `s2` (s1 -> s2), so `v_dyn_a` strictly happens-before
        // `v_dyn_b` and MUST reuse the exact same Zone 1 chain offset!
        let (t_in, t_s, t_a, t_mid, t_b, t_c, t_out1, t_out2) = (
            TensorId(0),
            TensorId(1),
            TensorId(2),
            TensorId(3),
            TensorId(4),
            TensorId(5),
            TensorId(6),
            TensorId(7),
        );
        let (v_s, v_a, v_mid, v_b, v_c, v_o1, v_o2) = (
            ValId(10),
            ValId(11),
            ValId(12),
            ValId(13),
            ValId(14),
            ValId(15),
            ValId(16),
        );

        let s0 = make_stage(
            0,
            StagePattern::Contraction,
            vec![t_in],
            vec![t_s, t_a],
            vec![],
            vec![v_s, v_a],
            v_a,
            t_a,
            vec![(t_s, 256)],
            2,
        );
        let s1 = make_stage(
            1,
            StagePattern::Contraction,
            vec![t_s, t_a],
            vec![t_mid],
            vec![v_s, v_a],
            vec![v_mid],
            v_mid,
            t_mid,
            vec![(t_mid, 256)],
            2,
        );
        let s2 = make_stage(
            2,
            StagePattern::Contraction,
            vec![t_mid],
            vec![t_b],
            vec![v_mid],
            vec![v_b],
            v_b,
            t_b,
            vec![],
            2,
        );
        let s3 = make_stage(
            3,
            StagePattern::Pointwise,
            vec![t_b],
            vec![t_out1],
            vec![v_b],
            vec![v_o1],
            v_o1,
            t_out1,
            vec![(t_out1, 256)],
            1,
        );
        let s4 = make_stage(
            4,
            StagePattern::Contraction,
            vec![t_s],
            vec![t_c],
            vec![v_s],
            vec![v_c],
            v_c,
            t_c,
            vec![],
            2,
        );
        let s5 = make_stage(
            5,
            StagePattern::Pointwise,
            vec![t_c],
            vec![t_out2],
            vec![v_c],
            vec![v_o2],
            v_o2,
            t_out2,
            vec![(t_out2, 256)],
            1,
        );

        let dag = StageDag::from_stages(vec![s0, s1, s2, s3, s4, s5]).expect("dag");
        let target = test_target(16 * 1024);
        let plan = partition_and_fuse_dag(&dag, &target, &test_cost_model()).expect("fuse");
        let staging = vec![0u32; plan.launches.len()];

        let m_sym = SymExpr::Param(ValId(100));
        let fp_a = ValFootprint::dynamic(
            4,
            SymExpr::Mul(Box::new(m_sym.clone()), Box::new(SymExpr::Const(512))),
            ValueReplicationScope::Invocation,
        );
        let fp_b = ValFootprint::dynamic(
            4,
            SymExpr::Mul(Box::new(m_sym.clone()), Box::new(SymExpr::Const(1024))),
            ValueReplicationScope::Invocation,
        );
        let fp_c = ValFootprint::dynamic(
            4,
            SymExpr::Mul(Box::new(m_sym.clone()), Box::new(SymExpr::Const(256))),
            ValueReplicationScope::Invocation,
        );
        let footprints = HashMap::from([
            (
                ScratchValueKey::Ssa(v_s),
                ValFootprint::static_bytes(4, 64, ValueReplicationScope::Invocation),
            ),
            (
                ScratchValueKey::Ssa(v_mid),
                ValFootprint::static_bytes(4, 64, ValueReplicationScope::Invocation),
            ),
            (ScratchValueKey::Ssa(v_a), fp_a.clone()),
            (ScratchValueKey::Tensor(t_a), fp_a),
            (ScratchValueKey::Ssa(v_b), fp_b.clone()),
            (ScratchValueKey::Tensor(t_b), fp_b),
            (ScratchValueKey::Ssa(v_c), fp_c.clone()),
            (ScratchValueKey::Tensor(t_c), fp_c),
        ]);

        let scratch = plan_dag_scratch(&dag, &plan, &footprints, &staging, &target)
            .expect("two-zone symbolic plan_dag_scratch");
        verify_partition_and_scratch_plan(&dag, &plan, &scratch, &target)
            .expect("two-zone symbolic scratch plan must pass verifier");

        // Zone 0 static slot at offset 0 (256 B); `t_s` is also tracked as its
        // own `ScratchValueKey::Tensor(t_s)` key in `make_stage`, so Zone 0 is
        // non-zero and 256-byte aligned.
        let slot_s = scratch
            .allocation(v_s)
            .and_then(|a| a.external_slot.as_ref())
            .expect("v_s global slot");
        assert!(slot_s.static_byte_offset().is_some());
        assert!(scratch.total_global_workspace_bytes >= 256);

        // Zone 1 sequential dynamic buffers `v_a -> v_b` MUST share the exact same
        // symbolic base offset (`256`) via happens-before chain coloring!
        let slot_a = scratch
            .allocation(v_a)
            .and_then(|a| a.external_slot.as_ref())
            .expect("v_a dynamic global slot");
        let slot_b = scratch
            .allocation(v_b)
            .and_then(|a| a.external_slot.as_ref())
            .expect("v_b dynamic global slot");
        let slot_c = scratch
            .allocation(v_c)
            .and_then(|a| a.external_slot.as_ref())
            .expect("v_c dynamic global slot");
        assert!(slot_a.is_non_empty());
        assert!(slot_b.is_non_empty());
        assert!(slot_c.is_non_empty());
        assert_eq!(
            slot_a.byte_offset, slot_b.byte_offset,
            "sequential dynamic buffers v_a -> v_b must reuse the same Zone 1 chain offset"
        );
        assert_ne!(
            slot_a.byte_offset, slot_c.byte_offset,
            "concurrent dynamic buffer v_c must occupy a disjoint Zone 1 chain offset"
        );
        // Total workspace bytes must be symbolic (not Const(0)) and combine Zone 0 + Max(v_a, v_b) + v_c.
        assert!(
            !matches!(scratch.total_workspace_bytes, SymExpr::Const(_)),
            "total_workspace_bytes must be a symbolic SymExpr, got {:?}",
            scratch.total_workspace_bytes
        );

        // Forging concurrent `v_c` to share `v_a`'s offset MUST fail verifier!
        let mut bad = scratch.clone();
        bad.allocations
            .get_mut(&ScratchValueKey::Ssa(v_c))
            .unwrap()
            .external_slot
            .as_mut()
            .unwrap()
            .byte_offset = slot_a.byte_offset.clone();
        let err = verify_partition_and_scratch_plan(&dag, &plan, &bad, &target)
            .expect_err("forged overlapping concurrent symbolic slots must fail verifier");
        assert!(matches!(
            err,
            ScratchPlanVerifyError::OverlappingGlobalSlots { .. }
        ));
    }

    #[test]
    fn multi_axis_loop_local_scratch_privatizes_all_enclosing_parallel_axes() {
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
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
            admit: AdmitContract::Standard,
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
    }

    #[test]
    fn per_axis_nonzero_start_and_step_map_strictly_to_zero_based_slices() {
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, PhysicalView, PureExpr, RegionValue, Stmt, StorageAccess, StorageId,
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
                admit: AdmitContract::Standard,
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
    fn lane_scoped_value_escaping_to_global_fails_closed() {
        use seismic_loop_ir::{AdmitContract, RegionValue};

        // 2-stage DAG across 2 launches so intermediate `t_lane` (ValueReplicationScope::Lane)
        // must cross a launch boundary into Global.
        let t_in = TensorId(0);
        let t_lane = TensorId(1);
        let t_out = TensorId(2);
        let s0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![t_in],
            vec![t_lane],
            vec![],
            vec![ValId(1)],
            ValId(1),
            t_lane,
            vec![(t_lane, 16)],
            1,
        );
        let s1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![t_lane],
            vec![t_out],
            vec![ValId(1)],
            vec![ValId(2)],
            ValId(2),
            t_out,
            vec![(t_out, 16)],
            1,
        );
        let dag = StageDag::from_stages(vec![s0, s1]).expect("valid 2-stage DAG");
        let launches = vec![
            FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![0],
                applied_rules: vec![],
                output_residencies: vec![],
            },
            FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![1],
                applied_rules: vec![],
                output_residencies: vec![],
            },
        ];
        let boundaries = compute_launch_live_boundaries(&dag, &launches);
        let plan = FusedLaunchPlan {
            launches,
            cuts: vec![],
            group_boundaries: boundaries.clone(),
        };
        let target = test_target(48 * 1024);
        let footprints = HashMap::from([
            (
                ScratchValueKey::Tensor(t_lane),
                ValFootprint::from_static_bytes(16, ValueReplicationScope::Lane),
            ),
            (
                ScratchValueKey::Ssa(ValId(1)),
                ValFootprint::from_static_bytes(4, ValueReplicationScope::Lane),
            ),
        ]);

        // 1. `plan_dag_scratch` must fail closed when a Lane-scoped value escapes to Global.
        let err = plan_dag_scratch(&dag, &plan, &footprints, &[0, 0], &target)
            .expect_err("Lane-scoped Global spill/cut must fail closed in plan_dag_scratch");
        assert!(
            err.contains("ValueReplicationScope::Lane"),
            "unexpected error: {err}"
        );

        // 2. `verify_scratch_plan` and `plan_program_scratch_workspace` must also reject
        //    a manually constructed Lane-scoped GlobalSlot with `ScratchPrivatizationMode::None`.
        let key = ScratchValueKey::Tensor(t_lane);
        let bad_slot = GlobalSlot::static_slot(0, 16, GLOBAL_WORKSPACE_ALIGN);
        let mut allocations = HashMap::new();
        allocations.insert(
            key,
            ValScratchAllocation {
                key,
                footprint: ValFootprint::from_static_bytes(16, ValueReplicationScope::Lane),
                producer_stage: 0,
                producer_launch: 0,
                tier: ScratchTier::Global,
                byte_len: 16,
                byte_offset: 0,
                aligned_bytes: GLOBAL_WORKSPACE_ALIGN,
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(bad_slot),
            },
        );
        let bad_scratch = DagScratchPlan {
            allocations,
            val_tensors: HashMap::new(),
            group_boundaries: boundaries,
            launch_staging_smem_bytes: vec![0, 0],
            launch_smem_bytes: vec![0, 0],
            total_global_workspace_bytes: GLOBAL_WORKSPACE_ALIGN,
            total_workspace_bytes: SymExpr::Const(GLOBAL_WORKSPACE_ALIGN as i64),
        };
        let verify_err = verify_partition_and_scratch_plan(&dag, &plan, &bad_scratch, &target)
            .expect_err("verify_partition_and_scratch_plan must reject unprivatized Lane GlobalSlot");
        assert!(
            matches!(verify_err, ScratchPlanVerifyError::InvalidAllocation { val, .. } if val == key),
            "unexpected verify error: {verify_err:?}"
        );

        let empty_program = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            params: Vec::new(),
            tensors: Vec::new(),
            work_domains: Vec::new(),
            use_edges: Vec::new(),
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
        };
        let ws_err = plan_program_scratch_workspace(
            &empty_program,
            &[bad_scratch],
            &[],
            &[],
            &HashSet::new(),
            &[],
        )
        .expect_err("plan_program_scratch_workspace must reject unprivatized Lane GlobalSlot");
        assert!(
            matches!(ws_err, ProgramScratchWorkspaceError::InvalidParallelAxis { .. }),
            "unexpected workspace error: {ws_err:?}"
        );
    }

    #[test]
    fn single_kernel_intra_cta_parallel_scratch_uses_per_axis_not_per_cta_or_none() {
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, PhysicalView, PureExpr, RegionValue, Stmt, StorageAccess, StorageId,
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
            }
        };

        // Case A: Single kernel with grid=[1,1,1], block=[64,1,1] and ThreadStrided parallel loop.
        // Must NOT collapse to `None` (which would cause a 64-thread intra-CTA data race).
        let axis_t = AxisId(1);
        let prog_thread = LoopProgram {
            source_hash: 0x1001,
            admit: AdmitContract::Standard,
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
            admit: AdmitContract::Standard,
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
    }

    #[test]
    fn multi_writer_scratch_tensor_blocks_premature_aliasing() {
        // 5-stage linear chain:
        //   stage 0: writes t_a
        //   stage 1: reads t_a (only consumer of t_a)
        //   stage 2: writes t_b
        //   stage 3: writes t_a AGAIN (second writer — would clobber t_b if aliased!)
        //   stage 4: reads t_b
        let t_in = TensorId(0);
        let t_a = TensorId(10);
        let t_b = TensorId(11);
        let t_c = TensorId(12);
        let t_d = TensorId(13);
        let t_out = TensorId(14);

        let mut s0 = make_stage(
            0,
            StagePattern::TileLocalReduce,
            vec![t_in],
            vec![t_a],
            vec![],
            vec![],
            ValId(0),
            t_a,
            vec![(t_a, 1024)],
            1,
        );
        let mut s1 = make_stage(
            1,
            StagePattern::Contraction,
            vec![t_a],
            vec![t_c],
            vec![],
            vec![],
            ValId(1),
            t_c,
            vec![(t_c, 256)],
            1,
        );
        let mut s2 = make_stage(
            2,
            StagePattern::TileLocalReduce,
            vec![t_c],
            vec![t_b],
            vec![],
            vec![],
            ValId(2),
            t_b,
            vec![(t_b, 1024)],
            1,
        );
        let mut s3 = make_stage(
            3,
            StagePattern::Pointwise,
            vec![t_c],
            vec![t_a, t_d],
            vec![],
            vec![],
            ValId(3),
            t_d,
            vec![(t_a, 1024), (t_d, 256)],
            1,
        );
        let mut s4 = make_stage(
            4,
            StagePattern::Contraction,
            vec![t_b, t_d],
            vec![t_out],
            vec![],
            vec![],
            ValId(4),
            t_out,
            vec![(t_out, 256)],
            1,
        );
        // Clear synthetic SSA `ResultEdge`s so intermediates are tracked as
        // mutable `ScratchValueKey::Tensor(tid)` across all writer/reader stages.
        for s in [&mut s0, &mut s1, &mut s2, &mut s3, &mut s4] {
            s.stage.node.outputs.clear();
        }

        let dag = StageDag::from_stages(vec![s0, s1, s2, s3, s4]).expect("valid 5-stage DAG");
        let footprints = HashMap::from([
            (
                ScratchValueKey::Tensor(t_a),
                ValFootprint::from_static_bytes(1024, ValueReplicationScope::Cta),
            ),
            (
                ScratchValueKey::Tensor(t_b),
                ValFootprint::from_static_bytes(1024, ValueReplicationScope::Cta),
            ),
            (
                ScratchValueKey::Tensor(t_c),
                ValFootprint::from_static_bytes(256, ValueReplicationScope::Cta),
            ),
            (
                ScratchValueKey::Tensor(t_d),
                ValFootprint::from_static_bytes(256, ValueReplicationScope::Cta),
            ),
        ]);

        // 1. Single-launch Shared placement: `t_a` and `t_b` MUST NOT share SMEM offset 0.
        let single_launches = vec![FusedLaunch {
            graph: crate::ScheduledGraph { nodes: Vec::new() },
            stage_indices: vec![0, 1, 2, 3, 4],
            applied_rules: vec![],
            output_residencies: vec![],
        }];
        let single_plan = FusedLaunchPlan {
            group_boundaries: compute_launch_live_boundaries(&dag, &single_launches),
            launches: single_launches,
            cuts: vec![],
        };
        let target = test_target(48 * 1024);
        let smem_scratch =
            plan_dag_scratch(&dag, &single_plan, &footprints, &[0], &target).expect("smem plan");
        verify_partition_and_scratch_plan(&dag, &single_plan, &smem_scratch, &target)
            .expect("smem plan must verify");
        let sa = smem_scratch
            .allocation_for_tensor(t_a)
            .and_then(|a| a.shared_slot)
            .expect("t_a in Shared");
        let sb = smem_scratch
            .allocation_for_tensor(t_b)
            .and_then(|a| a.shared_slot)
            .expect("t_b in Shared");
        let ra = (
            u64::from(sa.byte_offset),
            u64::from(sa.byte_offset) + u64::from(sa.aligned_bytes),
        );
        let rb = (
            u64::from(sb.byte_offset),
            u64::from(sb.byte_offset) + u64::from(sb.aligned_bytes),
        );
        assert!(
            !ranges_overlap(ra, rb),
            "multi-writer t_a {ra:?} must not alias overlapping t_b {rb:?} in Shared"
        );

        // 2. Multi-launch Global placement (1 stage per launch): `t_a` (written in launch 0 and 3)
        //    and `t_b` (written in launch 2, read in launch 4) MUST NOT alias in Global.
        let multi_launches: Vec<FusedLaunch> = (0..5)
            .map(|st| FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![st],
                applied_rules: vec![],
                output_residencies: vec![],
            })
            .collect();
        let multi_plan = FusedLaunchPlan {
            group_boundaries: compute_launch_live_boundaries(&dag, &multi_launches),
            launches: multi_launches,
            cuts: vec![],
        };
        let glob_scratch = plan_dag_scratch(&dag, &multi_plan, &footprints, &[0; 5], &target)
            .expect("global plan");
        verify_partition_and_scratch_plan(&dag, &multi_plan, &glob_scratch, &target)
            .expect("global plan must verify");
        let ga = glob_scratch
            .allocation_for_tensor(t_a)
            .and_then(|a| a.external_slot.as_ref())
            .expect("t_a in Global");
        let gb = glob_scratch
            .allocation_for_tensor(t_b)
            .and_then(|a| a.external_slot.as_ref())
            .expect("t_b in Global");
        let gra = (
            ga.static_byte_offset().unwrap(),
            ga.static_byte_offset().unwrap() + ga.static_aligned_bytes().unwrap(),
        );
        let grb = (
            gb.static_byte_offset().unwrap(),
            gb.static_byte_offset().unwrap() + gb.static_aligned_bytes().unwrap(),
        );
        assert!(
            !ranges_overlap(gra, grb),
            "multi-writer t_a {gra:?} must not alias overlapping t_b {grb:?} in Global"
        );
    }

    #[test]
    fn loop_local_dynamic_scratch_extent_bounds_program_workspace_and_footprint() {
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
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
            admit: AdmitContract::Standard,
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

        // 2. `derive_program_val_footprints` (`ValFootprint::from_tensor_decl`)
        //    must likewise bound the scratch tensor footprint via the single owner.
        let empty_dag = StageDag::from_stages(vec![]).expect("empty dag");
        let footprints = derive_program_val_footprints(&program, &empty_dag);
        let scratch_fp = footprints
            .get(&ScratchValueKey::Tensor(scratch_tid))
            .expect("scratch tensor footprint");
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
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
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
            admit: AdmitContract::Standard,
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
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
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
            admit: AdmitContract::Standard,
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
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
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
            admit: AdmitContract::Standard,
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
    fn mutable_tensor_partial_overwrite_preserves_cross_launch_live_in_and_global_tier() {
        let t_in = TensorId(0);
        let t_mut = TensorId(1);
        let t_u = TensorId(2);
        let t_out = TensorId(3);
        let key_mut = ScratchValueKey::Tensor(t_mut);
        let target = test_target(48 * 1024);

        // (a) AS-21 partial-overwrite witness:
        // Launch P (stage 0) writes `t_mut[0:2]`.
        // Launch C (stage 1 writes `t_mut[0]`, stage 2 reads `t_mut[1]`).
        let mut s0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![t_in],
            vec![t_mut],
            vec![],
            vec![],
            ValId(0),
            t_mut,
            vec![(t_mut, 256)],
            1,
        );
        let mut s1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![t_in],
            vec![t_mut],
            vec![],
            vec![],
            ValId(1),
            t_mut,
            vec![(t_mut, 256)],
            1,
        );
        let mut s2 = make_stage(
            2,
            StagePattern::Pointwise,
            vec![t_mut],
            vec![t_out],
            vec![],
            vec![],
            ValId(2),
            t_out,
            vec![(t_out, 256)],
            1,
        );
        for s in [&mut s0, &mut s1, &mut s2] {
            s.stage.node.outputs.clear();
        }

        let dag = StageDag::from_stages(vec![s0, s1, s2]).expect("valid 3-stage DAG");
        let launches = vec![
            FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![0],
                applied_rules: vec![],
                output_residencies: vec![],
            },
            FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![1, 2],
                applied_rules: vec![],
                output_residencies: vec![],
            },
        ];
        let plan = FusedLaunchPlan {
            group_boundaries: compute_launch_live_boundaries(&dag, &launches),
            launches,
            cuts: vec![],
        };
        assert!(
            plan.group_boundaries[0].live_outs.contains(&key_mut),
            "Launch P must export mutable Tensor(t_mut) in live_outs"
        );
        assert!(
            plan.group_boundaries[1].live_ins.contains(&key_mut),
            "Launch C must keep mutable Tensor(t_mut) in live_ins despite earlier local overwrite"
        );

        let footprints = HashMap::from([(
            key_mut,
            ValFootprint::from_static_bytes(256, ValueReplicationScope::Cta),
        )]);
        let scratch = plan_dag_scratch(&dag, &plan, &footprints, &[0, 0], &target)
            .expect("plan_dag_scratch must succeed");
        let alloc = scratch
            .allocation(key_mut)
            .expect("Tensor(t_mut) must have a scratch allocation");
        assert_eq!(alloc.tier, ScratchTier::Global);
        assert!(
            alloc.external_slot.is_some(),
            "cross-launch mutable Tensor(t_mut) must have Global external_slot"
        );
        verify_partition_and_scratch_plan(&dag, &plan, &scratch, &target)
            .expect("sound partial-overwrite plan must verify");

        // Verifier must reject omitting `Tensor(t_mut)` from Launch C's `live_ins`
        // even though Launch C wrote `t_mut` in stage 1 before reading it in stage 2.
        let mut tampered = scratch.clone();
        tampered.group_boundaries[1]
            .live_ins
            .retain(|&k| k != key_mut);
        let verify_err = verify_partition_and_scratch_plan(&dag, &plan, &tampered, &target)
            .expect_err("omitting cross-launch mutable Tensor from consumer live_ins must fail");
        assert!(
            matches!(
                verify_err,
                ScratchPlanVerifyError::CrossLaunchTierViolation {
                    val,
                    producer_launch: 0,
                    consumer_launch: 1,
                    ref detail,
                } if val == key_mut && detail.contains("missing from consumer live_ins")
            ),
            "expected CrossLaunchTierViolation for missing consumer live_ins, got {verify_err:?}"
        );

        // (b) `routed_select`-style multi-launch mutable scratch:
        // Launch 0: stage 0 writes `t_mut`, stage 1 reads `t_mut` -> writes `t_u`.
        // Launch 1: stage 2 writes `t_mut`, stage 3 reads `t_mut` and `t_u` -> writes `t_out`.
        let mut r0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![t_in],
            vec![t_mut],
            vec![],
            vec![],
            ValId(10),
            t_mut,
            vec![(t_mut, 256)],
            1,
        );
        let mut r1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![t_mut],
            vec![t_u],
            vec![],
            vec![],
            ValId(11),
            t_u,
            vec![(t_u, 256)],
            1,
        );
        let mut r2 = make_stage(
            2,
            StagePattern::Pointwise,
            vec![t_in],
            vec![t_mut],
            vec![],
            vec![],
            ValId(12),
            t_mut,
            vec![(t_mut, 256)],
            1,
        );
        let mut r3 = make_stage(
            3,
            StagePattern::Pointwise,
            vec![t_mut, t_u],
            vec![t_out],
            vec![],
            vec![],
            ValId(13),
            t_out,
            vec![(t_out, 256)],
            1,
        );
        for s in [&mut r0, &mut r1, &mut r2, &mut r3] {
            s.stage.node.outputs.clear();
        }
        let rs_dag = StageDag::from_stages(vec![r0, r1, r2, r3]).expect("valid routed_select DAG");
        let rs_launches = vec![
            FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![0, 1],
                applied_rules: vec![],
                output_residencies: vec![],
            },
            FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![2, 3],
                applied_rules: vec![],
                output_residencies: vec![],
            },
        ];
        let rs_plan = FusedLaunchPlan {
            group_boundaries: compute_launch_live_boundaries(&rs_dag, &rs_launches),
            launches: rs_launches,
            cuts: vec![],
        };
        assert!(
            !rs_plan.group_boundaries[0].live_ins.contains(&key_mut),
            "Launch 0 defines t_mut locally before reading it and has no prior launch writer"
        );
        assert!(rs_plan.group_boundaries[0].live_outs.contains(&key_mut));
        assert!(rs_plan.group_boundaries[1].live_ins.contains(&key_mut));
        let rs_footprints = HashMap::from([
            (
                key_mut,
                ValFootprint::from_static_bytes(256, ValueReplicationScope::Cta),
            ),
            (
                ScratchValueKey::Tensor(t_u),
                ValFootprint::from_static_bytes(256, ValueReplicationScope::Cta),
            ),
        ]);
        let rs_scratch = plan_dag_scratch(&rs_dag, &rs_plan, &rs_footprints, &[0, 0], &target)
            .expect("routed_select scratch plan must succeed");
        assert_eq!(
            rs_scratch.allocation(key_mut).map(|a| a.tier),
            Some(ScratchTier::Global)
        );
        verify_partition_and_scratch_plan(&rs_dag, &rs_plan, &rs_scratch, &target)
            .expect("routed_select-style multi-launch mutable scratch must verify cleanly");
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
    fn cross_launch_loop_local_dag_global_slot_uses_per_axis_privatization() {
        use seismic_lang::registry::representation;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, PhysicalView, PureExpr, RegionParam, RegionValue, Stmt, StorageAccess,
            StorageId, TensorDecl, WorkDomainRecord, WorkDomainStatus,
        };
        use crate::{
            GpuAxisDim, KernelSyncProtocol, RootExecutionMode, ScheduledCoordinateMap,
            ScheduledGraph,
        };

        // Models the exact `vision_linear` cross-launch loop-local scratch pattern:
        //   for row in 0..rows {
        //       let mut activated: [1024] f32; // loop-local scratch (4096 B/row)
        //       // launch 0 (grid = [4, rows, 1]): writes activated[0..1024]
        //       // launch 1 (grid = [1024, rows, 1]): reads activated[0..1024]
        //   }
        // Launch 0 and launch 1 have DIFFERENT grids (`4*rows` vs `1024*rows`).
        // Per-launch `cta_privatization` would corrupt every element except `(0, 0)`
        // AND bloat workspace 1024x (`4 MiB/row` instead of `4 KiB/row`).
        let f32_repr = representation("f32").expect("f32 repr");
        let rows_param = ValId(100);
        let rows_sym = SymExpr::Param(rows_param);
        let row_axis = AxisId(1);
        let activated_tid = TensorId(7);
        let activated_decl = TensorDecl {
            id: activated_tid,
            role: TensorRole::Scratch,
            view: PhysicalView {
                storage: StorageId(0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(1024)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };

        let program = LoopProgram {
            source_hash: 0x4401,
            admit: AdmitContract::Standard,
            params: vec![RegionParam::Scalar(rows_param, DType::I32)],
            tensors: vec![activated_decl.clone()],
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
                    StmtId(0),
                    Stmt::For {
                        axis: row_axis,
                        start: SymExpr::Const(0),
                        end: rows_sym.clone(),
                        step: SymExpr::Const(1),
                        parallel: true,
                        domain: WorkDomainId(1),
                        carries: Vec::new(),
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: Vec::new(),
                            stmts: vec![
                                (
                                    StmtId(1),
                                    Stmt::Store {
                                        scope: ControlScopeId(1),
                                        tensor: activated_tid,
                                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                        value: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                                    },
                                ),
                                (
                                    StmtId(2),
                                    Stmt::Load {
                                        scope: ControlScopeId(1),
                                        dst: ValId(1),
                                        dtype: DType::F32,
                                        tensor: activated_tid,
                                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                        component: None,
                                    },
                                ),
                            ],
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

        let t_in = TensorId(0);
        let t_out = TensorId(1);
        let s0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![t_in],
            vec![activated_tid],
            vec![],
            vec![ValId(10)],
            ValId(10),
            activated_tid,
            vec![(activated_tid, 1024)],
            1,
        );
        let s1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![activated_tid],
            vec![t_out],
            vec![ValId(10)],
            vec![ValId(11)],
            ValId(11),
            t_out,
            vec![(t_out, 1024)],
            1,
        );
        let dag = StageDag::from_stages(vec![s0, s1]).expect("valid 2-stage DAG");
        let launches = vec![
            FusedLaunch {
                graph: ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![0],
                applied_rules: vec![],
                output_residencies: vec![],
            },
            FusedLaunch {
                graph: ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![1],
                applied_rules: vec![],
                output_residencies: vec![],
            },
        ];
        let boundaries = compute_launch_live_boundaries(&dag, &launches);
        let fused_plan = FusedLaunchPlan {
            launches,
            cuts: vec![],
            group_boundaries: boundaries,
        };
        let target = test_target(48 * 1024);
        let mut footprints = derive_program_val_footprints(&program, &dag);
        footprints.insert(
            ScratchValueKey::Ssa(ValId(10)),
            footprints[&ScratchValueKey::Tensor(activated_tid)].clone(),
        );
        footprints.insert(
            ScratchValueKey::Ssa(ValId(11)),
            ValFootprint::from_static_bytes(4096, ValueReplicationScope::Invocation),
        );
        let external_tensors = HashSet::from([t_in, t_out]);
        let dag_scratch = plan_dag_scratch_with_external_tensors(
            &dag,
            &fused_plan,
            &footprints,
            &[0, 0],
            &target,
            &external_tensors,
        )
        .expect("plan_dag_scratch must succeed");
        assert!(
            dag_scratch
                .allocations
                .values()
                .any(|a| a.external_slot.is_some()),
            "cross-launch `activated` must have a GlobalSlot in DagScratchPlan"
        );

        let make_kernel = |grid: [SymExpr; 3], bindings: Vec<(AxisId, AxisBinding)>| {
            ScheduledKernel {
                graph: ScheduledGraph { nodes: Vec::new() },
                grid: DispatchGrid::Direct(grid),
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
            }
        };

        let k1 = make_kernel(
            [SymExpr::Const(4), rows_sym.clone(), SymExpr::Const(1)],
            vec![(
                row_axis,
                AxisBinding::CtaDirect {
                    dim: GpuAxisDim::Y,
                    extent: rows_sym.clone(),
                },
            )],
        );
        let k2 = make_kernel(
            [SymExpr::Const(1024), rows_sym.clone(), SymExpr::Const(1)],
            vec![(
                row_axis,
                AxisBinding::CtaDirect {
                    dim: GpuAxisDim::Y,
                    extent: rows_sym.clone(),
                },
            )],
        );
        let refs = vec![
            (HashSet::new(), HashSet::from([activated_tid])),
            (HashSet::new(), HashSet::from([activated_tid])),
        ];

        let ws_plan = plan_program_scratch_workspace(
            &program,
            &[dag_scratch.clone()],
            &[&k1, &k2],
            &[&activated_decl],
            &HashSet::new(),
            &refs,
        )
        .expect("plan_program_scratch_workspace must succeed");

        // 1. `activated` must be promoted to `PerAxis` privatization on `row`,
        //    NOT per-launch `cta_privatization`!
        assert_eq!(ws_plan.launch_specs.len(), 2);
        assert_eq!(
            ws_plan.launch_specs[0].cta_privatization, None,
            "k1 must NOT use per-launch cta_privatization for PerAxis-privatized activated"
        );
        assert_eq!(
            ws_plan.launch_specs[1].cta_privatization, None,
            "k2 must NOT use per-launch cta_privatization for PerAxis-privatized activated"
        );
        assert!(
            !ws_plan.dag_global_tensors.contains(&activated_tid),
            "PerAxis-promoted activated must be owned by intra_stage_allocations, not CTA-replicated dag_global_tensors"
        );
        assert_eq!(ws_plan.intra_stage_allocations.len(), 1);
        let alloc = &ws_plan.intra_stage_allocations[0];
        assert_eq!(alloc.tensor, activated_tid);
        assert_eq!(alloc.byte_offset, SymExpr::Const(0));
        assert_eq!(alloc.slice_bytes, SymExpr::Const(4096));
        assert_eq!(
            alloc.privatization,
            ScratchPrivatizationMode::PerAxis {
                axis: row_axis,
                start: SymExpr::Const(0),
                step: SymExpr::Const(1),
                extent: rows_sym.clone(),
                extra_axes: Vec::new(),
            }
        );

        // 2. Total workspace size is exactly `4096 * rows` (4 KiB/row),
        //    NOT `1024 * rows * 4096` (4 MiB/row)!
        let expected_total = sym_mul(SymExpr::Const(4096), rows_sym.clone());
        assert_eq!(ws_plan.total_workspace_bytes, expected_total);
        assert!(ws_plan.workspace_allocated);
        verify_program_scratch_coverage(&program, &ws_plan, &HashSet::new())
            .expect("100% scratch coverage must hold");

        // 3. Single-launch non-CTA-only case (e.g. WarpTiled on `row`) must ALSO
        //    use `PerAxis` privatization instead of per-CTA replication.
        let single_dag = StageDag::from_stages(vec![make_stage(
            0,
            StagePattern::Pointwise,
            vec![t_in],
            vec![activated_tid],
            vec![],
            vec![ValId(10)],
            ValId(10),
            activated_tid,
            vec![(activated_tid, 1024)],
            1,
        )])
        .expect("valid 1-stage DAG");
        let single_launches = vec![FusedLaunch {
            graph: ScheduledGraph { nodes: Vec::new() },
            stage_indices: vec![0],
            applied_rules: vec![],
            output_residencies: vec![],
        }];
        let single_boundaries = compute_launch_live_boundaries(&single_dag, &single_launches);
        let single_plan = FusedLaunchPlan {
            launches: single_launches,
            cuts: vec![],
            group_boundaries: single_boundaries,
        };
        let single_scratch = plan_dag_scratch_with_external_tensors(
            &single_dag,
            &single_plan,
            &footprints,
            &[0],
            &target,
            &external_tensors,
        )
        .expect("single-launch dag scratch plan");
        let k_warp = make_kernel(
            [SymExpr::Const(4), rows_sym.clone(), SymExpr::Const(1)],
            vec![(
                row_axis,
                AxisBinding::WarpTiled {
                    subgroup_size: 32,
                    items_per_warp: 1,
                    extent: rows_sym.clone(),
                },
            )],
        );
        let single_ws = plan_program_scratch_workspace(
            &program,
            &[single_scratch],
            &[&k_warp],
            &[&activated_decl],
            &HashSet::new(),
            &[(HashSet::new(), HashSet::from([activated_tid]))],
        )
        .expect("single-launch non-CTA-only workspace plan");
        assert_eq!(single_ws.launch_specs[0].cta_privatization, None);
        assert_eq!(single_ws.intra_stage_allocations.len(), 1);
        assert!(matches!(
            single_ws.intra_stage_allocations[0].privatization,
            ScratchPrivatizationMode::PerAxis { axis, .. } if axis == row_axis
        ));
        assert_eq!(single_ws.total_workspace_bytes, expected_total);
    }

    #[test]
    fn pointwise_reduction_and_multi_elem_per_thread_tensors_never_use_registers() {
        // Models fused `rms_norm` at static W=4096 (512 threads => 8 elems/thread) and
        // static W=256 (512 threads => 1 elem/thread, but consumed by TileLocalReduce):
        //   stage 0 (Pointwise, block=512): produces `t_wide` [4096 f32] (multi-elem/thread)
        //   stage 1 (Pointwise, block=512): produces `t_sq` [256 f32] (consumed by TileLocalReduce)
        //   stage 2 (TileLocalReduce, block=512): consumes `t_sq`, produces scalar `v_ss` [1 f32]
        //   stage 3 (Pointwise, block=512): consumes `t_wide` and `v_ss`, writes external `t_out`
        let t_wide = TensorId(10);
        let t_sq = TensorId(11);
        let t_out = TensorId(12);
        let v_wide = ValId(10);
        let v_sq = ValId(11);
        let v_ss = ValId(12);
        let v_out = ValId(13);

        let mut s0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![],
            vec![t_wide],
            vec![],
            vec![v_wide],
            v_wide,
            t_wide,
            vec![(t_wide, 4096 * 4)],
            1,
        );
        s0.block_threads = 512;

        let mut s1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![],
            vec![t_sq],
            vec![],
            vec![v_sq],
            v_sq,
            t_sq,
            vec![(t_sq, 256 * 4)],
            1,
        );
        s1.block_threads = 512;

        let mut s2 = make_stage(
            2,
            StagePattern::TileLocalReduce,
            vec![t_sq],
            vec![],
            vec![v_sq],
            vec![v_ss],
            v_ss,
            TensorId(99),
            vec![],
            1,
        );
        s2.stage.access = StageAccess::TileContainedReduction {
            producer: 1,
            reduction_extent: 256,
            slice: None,
        };
        // `s2` is a pure scalar reduction (`writes_tensors: vec![]`), not tensor-backed.
        for out in &mut s2.stage.node.outputs {
            out.residency = ValueResidency::Register;
        }
        s2.block_threads = 512;

        let mut s3 = make_stage(
            3,
            StagePattern::Pointwise,
            vec![t_wide],
            vec![t_out],
            vec![v_wide, v_ss],
            vec![v_out],
            v_out,
            t_out,
            vec![(t_out, 4096 * 4)],
            1,
        );
        s3.block_threads = 512;

        let dag = StageDag::from_stages(vec![s0, s1, s2, s3]).expect("dag");
        let launches = vec![FusedLaunch {
            graph: crate::ScheduledGraph {
                nodes: dag.stages.iter().map(|s| s.stage.node.clone()).collect(),
            },
            stage_indices: vec![0, 1, 2, 3],
            applied_rules: Vec::new(),
            output_residencies: Vec::new(),
        }];
        let group_boundaries = compute_launch_live_boundaries(&dag, &launches);
        let plan = FusedLaunchPlan {
            launches,
            cuts: Vec::new(),
            group_boundaries,
        };

        let mut footprints = HashMap::new();
        footprints.insert(
            ScratchValueKey::Ssa(v_wide),
            ValFootprint::static_bytes(4, 4096, ValueReplicationScope::Cta),
        );
        footprints.insert(
            ScratchValueKey::Ssa(v_sq),
            ValFootprint::static_bytes(4, 256, ValueReplicationScope::Cta),
        );
        footprints.insert(
            ScratchValueKey::Ssa(v_ss),
            ValFootprint::scalar(4, ValueReplicationScope::Cta),
        );

        let target = test_target(64 * 1024);
        let scratch = plan_dag_scratch(&dag, &plan, &footprints, &[0], &target)
            .expect("plan_dag_scratch");
        verify_partition_and_scratch_plan(&dag, &plan, &scratch, &target)
            .expect("verify_partition_and_scratch_plan");

        // Multi-element-per-thread Pointwise->Pointwise tensor MUST be Shared, never Registers.
        let wide_alloc = scratch.allocation(v_wide).expect("v_wide alloc");
        assert_eq!(wide_alloc.tier, ScratchTier::Shared);
        assert_eq!(wide_alloc.local_forwarding, Some(ScratchTier::Shared));

        // Pointwise->TileLocalReduce tensor MUST be Shared, never Registers.
        let sq_alloc = scratch.allocation(v_sq).expect("v_sq alloc");
        assert_eq!(sq_alloc.tier, ScratchTier::Shared);
        assert_eq!(sq_alloc.local_forwarding, Some(ScratchTier::Shared));

        // Single-element scalar `v_ss` stays in Registers (0 SMEM).
        let ss_alloc = scratch.allocation(v_ss).expect("v_ss alloc");
        assert_eq!(ss_alloc.tier, ScratchTier::Registers);
        assert_eq!(ss_alloc.local_forwarding, Some(ScratchTier::Registers));

        // Verifier must reject corrupting `v_sq` or `v_wide` back to Registers.
        for bad_val in [v_sq, v_wide] {
            let mut corrupted = scratch.clone();
            let a = corrupted
                .allocations
                .get_mut(&ScratchValueKey::Ssa(bad_val))
                .expect("alloc");
            a.tier = ScratchTier::Registers;
            a.local_forwarding = Some(ScratchTier::Registers);
            a.shared_slot = None;
            assert!(
                verify_partition_and_scratch_plan(&dag, &plan, &corrupted, &target).is_err(),
                "verifier must reject Registers for {bad_val:?}"
            );
        }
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
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr, RegionValue,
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
            admit: AdmitContract::Standard,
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
    fn as39_two_element_tensor_never_admitted_to_registers_even_when_le_block_threads() {
        for scope in [ValueReplicationScope::Cta, ValueReplicationScope::Lane] {
            let t_in = TensorId(0);
            let t_pair = TensorId(1);
            let t_scalar = TensorId(2);
            let t_out = TensorId(3);
            let v_pair = ValId(1);
            let v_scalar = ValId(2);
            let v_out = ValId(3);

            // Producer writes a 2-element tensor `t_pair` (`elem_count == 2`) with
            // `block_threads == 128` (`2 <= 128`). Without structural 1:1 per-lane
            // proof, scalar `reg_tensors[tid]` would clobber `t_pair[0]` on `t_pair[1]`.
            let mut s0 = make_stage(
                0,
                StagePattern::Pointwise,
                vec![t_in],
                vec![t_pair],
                vec![],
                vec![v_pair],
                v_pair,
                t_pair,
                vec![(t_pair, 8)],
                1,
            );
            s0.block_threads = 128;

            let mut s1 = make_stage(
                1,
                StagePattern::Pointwise,
                vec![t_in],
                vec![t_scalar],
                vec![],
                vec![v_scalar],
                v_scalar,
                t_scalar,
                vec![(t_scalar, 4)],
                1,
            );
            s1.block_threads = 128;

            let mut s2 = make_stage(
                2,
                StagePattern::Pointwise,
                vec![t_pair, t_scalar],
                vec![t_out],
                vec![v_pair, v_scalar],
                vec![v_out],
                v_out,
                t_out,
                vec![(t_out, 8)],
                1,
            );
            s2.block_threads = 128;

            let dag = StageDag::from_stages(vec![s0, s1, s2]).expect("dag");
            let launches = vec![FusedLaunch {
                graph: crate::ScheduledGraph {
                    nodes: dag.stages.iter().map(|s| s.stage.node.clone()).collect(),
                },
                stage_indices: vec![0, 1, 2],
                applied_rules: Vec::new(),
                output_residencies: Vec::new(),
            }];
            let group_boundaries = compute_launch_live_boundaries(&dag, &launches);
            let plan = FusedLaunchPlan {
                launches,
                cuts: Vec::new(),
                group_boundaries,
            };

            let mut footprints = HashMap::new();
            footprints.insert(
                ScratchValueKey::Ssa(v_pair),
                ValFootprint::static_bytes(4, 2, scope),
            );
            footprints.insert(
                ScratchValueKey::Ssa(v_scalar),
                ValFootprint::scalar(4, scope),
            );

            let target = test_target(64 * 1024);
            let scratch = plan_dag_scratch(&dag, &plan, &footprints, &[0], &target)
                .expect("plan_dag_scratch");
            verify_partition_and_scratch_plan(&dag, &plan, &scratch, &target)
                .expect("verify_partition_and_scratch_plan");

            // 2-element tensor MUST NOT be in Registers (must use Shared).
            let pair_alloc = scratch.allocation(v_pair).expect("v_pair alloc");
            assert_eq!(
                pair_alloc.tier,
                ScratchTier::Shared,
                "scope={scope:?}: 2-element tensor must never be placed in Registers"
            );
            assert_eq!(pair_alloc.local_forwarding, Some(ScratchTier::Shared));

            // 1-element scalar stays in Registers.
            let scalar_alloc = scratch.allocation(v_scalar).expect("v_scalar alloc");
            assert_eq!(scalar_alloc.tier, ScratchTier::Registers);
            assert_eq!(scalar_alloc.local_forwarding, Some(ScratchTier::Registers));

            // Verifier MUST reject forcing the 2-element tensor into Registers.
            let mut corrupted = scratch.clone();
            let a = corrupted
                .allocations
                .get_mut(&ScratchValueKey::Ssa(v_pair))
                .expect("v_pair alloc");
            a.tier = ScratchTier::Registers;
            a.local_forwarding = Some(ScratchTier::Registers);
            a.shared_slot = None;
            assert!(
                verify_partition_and_scratch_plan(&dag, &plan, &corrupted, &target).is_err(),
                "scope={scope:?}: verifier must reject Registers for 2-element tensor"
            );
        }
    }

    #[test]
    fn as36_repack_preserves_interference_coloring_across_invocation_slots() {
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, RegionValue,
            StorageAccess, StorageId, TensorDecl, TensorId, TensorRole, WorkDomainId,
        };
        use crate::{
            DispatchGrid, KernelSyncProtocol, ResourceBudget, RootExecutionMode,
            ScheduledCoordinateMap, ScheduledGraph, ScheduledKernel,
        };

        // 4 disjoint ordered Invocation-scoped slots that `plan_dag_scratch`
        // colored to the same offset `0` (256 B each) across 5 sequential launches:
        //   L0 -> t0 -> L1 -> t1 -> L2 -> t2 -> L3 -> t3 -> L4.
        // Repacking `Invocation` zone in `plan_program_scratch_workspace` MUST
        // preserve their shared interference color so all 4 pack into 1 slot (256 B),
        // not 4 separate slots (1024 B).
        let slot_bytes: i64 = 256;
        let tids: Vec<TensorId> = (0..4).map(TensorId).collect();
        let make_decl = |id: TensorId| TensorDecl {
            id,
            role: TensorRole::Scratch,
            view: PhysicalView {
                storage: StorageId(id.0),
                repr: dense(DType::F32),
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(64)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };
        let prog = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            params: Vec::new(),
            tensors: tids.iter().copied().map(make_decl).collect(),
            work_domains: Vec::new(),
            use_edges: Vec::new(),
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
        };

        let fp = ValFootprint::from_static_bytes(slot_bytes as u64, ValueReplicationScope::Invocation);
        let mut allocations = HashMap::new();
        for (i, &tid) in tids.iter().enumerate() {
            let key = ScratchValueKey::Tensor(tid);
            allocations.insert(
                key,
                ValScratchAllocation {
                    key,
                    tier: ScratchTier::Global,
                    producer_stage: i,
                    producer_launch: i,
                    footprint: fp.clone(),
                    local_forwarding: None,
                    shared_slot: None,
                    external_slot: Some(GlobalSlot::static_slot(
                        0,
                        slot_bytes as u64,
                        slot_bytes as u64,
                    )),
                    byte_offset: 0,
                    byte_len: slot_bytes as u64,
                    aligned_bytes: slot_bytes as u64,
                },
            );
        }

        let mut boundaries = Vec::new();
        for launch_idx in 0..5 {
            let live_ins = if launch_idx > 0 {
                vec![ScratchValueKey::Tensor(tids[launch_idx - 1])]
            } else {
                Vec::new()
            };
            let live_outs = if launch_idx < 4 {
                vec![ScratchValueKey::Tensor(tids[launch_idx])]
            } else {
                Vec::new()
            };
            boundaries.push(GroupLiveBoundary {
                launch_idx,
                stage_indices: vec![launch_idx],
                live_ins,
                live_outs,
                internal_vals: Vec::new(),
            });
        }

        let dag_plan = DagScratchPlan {
            allocations,
            val_tensors: HashMap::new(),
            group_boundaries: boundaries,
            launch_staging_smem_bytes: vec![0; 5],
            launch_smem_bytes: vec![0; 5],
            total_global_workspace_bytes: slot_bytes as u64,
            total_workspace_bytes: SymExpr::Const(slot_bytes),
        };

        let make_kernel = || ScheduledKernel {
            graph: ScheduledGraph { nodes: Vec::new() },
            grid: DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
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
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            coordinate_map: ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: Vec::new(),
                grid_stride_domains: Vec::new(),
            },
            tile_pipeline: None,
        };
        let kernels: Vec<ScheduledKernel> = (0..5).map(|_| make_kernel()).collect();
        let kernel_refs_slice: Vec<&ScheduledKernel> = kernels.iter().collect();
        let refs: Vec<(HashSet<ValId>, HashSet<TensorId>)> = (0..5)
            .map(|i| {
                let mut ts = HashSet::new();
                if i > 0 {
                    ts.insert(tids[i - 1]);
                }
                if i < 4 {
                    ts.insert(tids[i]);
                }
                (HashSet::new(), ts)
            })
            .collect();

        let ws_plan = plan_program_scratch_workspace(
            &prog,
            &[dag_plan],
            &kernel_refs_slice,
            &[],
            &HashSet::new(),
            &refs,
        )
        .expect("plan_program_scratch_workspace");

        assert_eq!(
            ws_plan.total_workspace_bytes,
            SymExpr::Const(slot_bytes),
            "4 disjoint ordered Invocation slots must pack into 1 colored slot ({slot_bytes} B), not 4 ({} B)",
            4 * slot_bytes
        );
        for (i, &tid) in tids.iter().enumerate() {
            let slot_off = ws_plan.launch_specs[i]
                .slot_byte_offsets
                .get(&ScratchValueKey::Tensor(tid))
                .expect("slot_byte_offset");
            assert_eq!(
                *slot_off,
                SymExpr::Const(0),
                "disjoint Invocation slot {i} must reuse colored byte_offset 0"
            );
        }
    }

    #[test]
    fn as62_partial_write_through_rejects_live_in_scratch_written_by_earlier_launch() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr, RegionValue,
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
            admit: AdmitContract::Standard,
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
    #[test]
    fn as65_2d_epilogue_non_identity_loads_rejected_from_registers() {
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, Block, PhysicalView, RegionValue, StorageAccess, StorageId, TensorDecl,
            TensorRole, WorkDomainId,
        };

        let target = test_target(32 * 1024);
        let row_ax = AxisId(0);
        let col_ax = AxisId(1);
        let t_in = TensorId(0);
        let t_tmp = TensorId(1);
        let t_out = TensorId(2);

        let make_decl = |id: TensorId, role: TensorRole| TensorDecl {
            id,
            role,
            view: PhysicalView {
                storage: StorageId(id.0),
                repr: dense(DType::F32),
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Param(ValId(0)), SymExpr::Const(2)],
                strides: vec![SymExpr::Const(2), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };

        let run_case = |col_index: PureExpr| -> Option<ScratchTier> {
            let load_sid = StmtId(10);
            let store_sid = StmtId(11);
            let prog = LoopProgram {
                source_hash: 0,
                admit: AdmitContract::Standard,
                params: vec![RegionParam::Scalar(ValId(0), DType::U32)],
                tensors: vec![
                    make_decl(t_in, TensorRole::Input),
                    make_decl(t_tmp, TensorRole::Scratch),
                    make_decl(t_out, TensorRole::Output),
                ],
                work_domains: Vec::new(),
                use_edges: Vec::new(),
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: Vec::new(),
                    stmts: vec![
                        (
                            load_sid,
                            Stmt::Load {
                                scope: ControlScopeId(0),
                                dst: ValId(1),
                                tensor: t_tmp,
                                indices: vec![PureExpr::Axis(row_ax), col_index],
                                component: None,
                                dtype: DType::F32,
                            },
                        ),
                        (
                            store_sid,
                            Stmt::Store {
                                scope: ControlScopeId(0),
                                tensor: t_out,
                                indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
                                value: PureExpr::Val(ValId(1)),
                            },
                        ),
                    ],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
                result: RegionValue::Tensor(t_out),
            };

            let mut s0 = make_stage(
                0,
                StagePattern::Contraction,
                vec![t_in],
                vec![t_tmp],
                vec![],
                vec![],
                ValId(100),
                t_tmp,
                vec![(t_tmp, 16)],
                1,
            );
            s0.writes_vals.clear();
            s0.stage.node.outputs.clear();
            let mut s1 = make_stage(
                1,
                StagePattern::Pointwise,
                vec![t_tmp],
                vec![t_out],
                vec![],
                vec![],
                ValId(101),
                t_out,
                vec![(t_out, 16)],
                1,
            );
            s1.writes_vals.clear();
            s1.stage.node.outputs.clear();
            s1.stage.node.kind = crate::ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![load_sid, store_sid],
                parallel_output_axes: vec![row_ax.0, col_ax.0],
            };

            let dag = StageDag::from_stages(vec![s0, s1]).expect("dag");
            let launches = vec![FusedLaunch {
                graph: crate::ScheduledGraph {
                    nodes: dag.stages.iter().map(|s| s.stage.node.clone()).collect(),
                },
                stage_indices: vec![0, 1],
                applied_rules: Vec::new(),
                output_residencies: Vec::new(),
            }];
            let group_boundaries = crate::fusion::compute_launch_live_boundaries(&dag, &launches);
            let plan = FusedLaunchPlan {
                launches,
                cuts: Vec::new(),
                group_boundaries,
            };
            let mut footprints = HashMap::new();
            footprints.insert(
                ScratchValueKey::Tensor(t_tmp),
                ValFootprint::Dynamic {
                    elem_bytes: 4,
                    scope: ValueReplicationScope::Cta,
                    elem_count: SymExpr::Mul(
                        Box::new(SymExpr::Param(ValId(0))),
                        Box::new(SymExpr::Const(2)),
                    ),
                },
            );
            let external: HashSet<TensorId> = [t_in, t_out].into_iter().collect();
            let scratch_no_ir = plan_dag_scratch_with_external_tensors(
                &dag,
                &plan,
                &footprints,
                &[0],
                &target,
                &external,
            )
            .expect("plan_dag_scratch_with_external_tensors");
            assert_ne!(
                scratch_no_ir
                    .allocations
                    .get(&ScratchValueKey::Tensor(t_tmp))
                    .and_then(|a| a.local_forwarding),
                Some(ScratchTier::Registers),
                "AS-65r: public scratch planner without IR must fail closed and never admit Registers"
            );
            let scratch = plan_dag_scratch_with_program(
                &dag,
                &plan,
                &footprints,
                &[0],
                &target,
                &external,
                Some(&prog),
            )
            .expect("plan_dag_scratch_with_program");
            scratch
                .allocations
                .get(&ScratchValueKey::Tensor(t_tmp))
                .and_then(|a| a.local_forwarding)
        };

        // 1. Reversed column `1 - c` must NOT be admitted to Registers.
        let reversed = PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
            rhs: Box::new(PureExpr::Axis(col_ax)),
            dtype: DType::U32,
        };
        assert_ne!(
            run_case(reversed),
            Some(ScratchTier::Registers),
            "AS-65: tmp[r, 1 - c] must NOT be admitted to ScratchTier::Registers"
        );

        // 2. Bit-flipped / pair-swapped column `c ^ 1` must NOT be admitted to Registers.
        let xor_swapped = PureExpr::Binary {
            op: PureBinaryOp::BitXor,
            lhs: Box::new(PureExpr::Axis(col_ax)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
            dtype: DType::U32,
        };
        assert_ne!(
            run_case(xor_swapped),
            Some(ScratchTier::Registers),
            "AS-65: tmp[r, c ^ 1] must NOT be admitted to ScratchTier::Registers"
        );

        // 3. Exact identity `tmp[r, c]` IS admitted to Registers.
        assert_eq!(
            run_case(PureExpr::Axis(col_ax)),
            Some(ScratchTier::Registers),
            "AS-65: exact identity tmp[r, c] must remain eligible for ScratchTier::Registers"
        );
    }

    /// AS-65r witness: when a scratch tensor has MULTIPLE reaching writers
    /// (e.g. stage 0 Contraction + stage 1 2D epilogue storing `tmp[r, 1 - c]`),
    /// EVERY writer's coordinates must be checked before admitting `ScratchTier::Registers`.
    #[test]
    fn as65r_multi_writer_non_identity_second_writer_forbids_registers() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PureBinaryOp, PureExpr,
            RegionValue, Stmt, StmtId, WorkDomainId,
        };

        let target = test_target(64 * 1024);
        let t_in = TensorId(0);
        let t_tmp = TensorId(1);
        let t_out = TensorId(2);
        let row_ax = AxisId(0);
        let col_ax = AxisId(1);

        let run_multi_writer = |second_writer_col: PureExpr| -> Option<ScratchTier> {
            let w1_store_sid = StmtId(10);
            let c_load_sid = StmtId(11);
            let c_store_sid = StmtId(12);
            let prog = LoopProgram {
                source_hash: 0,
                admit: AdmitContract::Standard,
                params: Vec::new(),
                tensors: Vec::new(),
                work_domains: Vec::new(),
                use_edges: Vec::new(),
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: Vec::new(),
                    stmts: vec![
                        (
                            w1_store_sid,
                            Stmt::Store {
                                scope: ControlScopeId(0),
                                tensor: t_tmp,
                                indices: vec![PureExpr::Axis(row_ax), second_writer_col],
                                value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                            },
                        ),
                        (
                            c_load_sid,
                            Stmt::Load {
                                scope: ControlScopeId(0),
                                dst: ValId(1),
                                tensor: t_tmp,
                                indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            c_store_sid,
                            Stmt::Store {
                                scope: ControlScopeId(0),
                                tensor: t_out,
                                indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
                                value: PureExpr::Val(ValId(1)),
                            },
                        ),
                    ],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
                result: RegionValue::Tensor(t_out),
            };

            let mut s0 = make_stage(
                0,
                StagePattern::Contraction,
                vec![t_in],
                vec![t_tmp],
                vec![],
                vec![],
                ValId(100),
                t_tmp,
                vec![(t_tmp, 16)],
                1,
            );
            s0.writes_vals.clear();
            s0.stage.node.outputs.clear();
            let mut s1 = make_stage(
                1,
                StagePattern::Pointwise,
                vec![],
                vec![t_tmp],
                vec![],
                vec![],
                ValId(101),
                t_tmp,
                vec![(t_tmp, 16)],
                1,
            );
            s1.writes_vals.clear();
            s1.stage.node.outputs.clear();
            s1.stage.node.kind = crate::ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![w1_store_sid],
                parallel_output_axes: vec![row_ax.0, col_ax.0],
            };
            let mut s2 = make_stage(
                2,
                StagePattern::Pointwise,
                vec![t_tmp],
                vec![t_out],
                vec![],
                vec![],
                ValId(102),
                t_out,
                vec![(t_out, 16)],
                1,
            );
            s2.writes_vals.clear();
            s2.stage.node.outputs.clear();
            s2.stage.node.kind = crate::ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![c_load_sid, c_store_sid],
                parallel_output_axes: vec![row_ax.0, col_ax.0],
            };

            let dag = StageDag::from_stages(vec![s0, s1, s2]).expect("dag");
            let launches = vec![FusedLaunch {
                graph: crate::ScheduledGraph {
                    nodes: dag.stages.iter().map(|s| s.stage.node.clone()).collect(),
                },
                stage_indices: vec![0, 1, 2],
                applied_rules: Vec::new(),
                output_residencies: Vec::new(),
            }];
            let group_boundaries = crate::fusion::compute_launch_live_boundaries(&dag, &launches);
            let plan = FusedLaunchPlan {
                launches,
                cuts: Vec::new(),
                group_boundaries,
            };
            let mut footprints = HashMap::new();
            footprints.insert(
                ScratchValueKey::Tensor(t_tmp),
                ValFootprint::Dynamic {
                    elem_bytes: 4,
                    scope: ValueReplicationScope::Cta,
                    elem_count: SymExpr::Mul(
                        Box::new(SymExpr::Param(ValId(0))),
                        Box::new(SymExpr::Const(2)),
                    ),
                },
            );
            let external: HashSet<TensorId> = [t_in, t_out].into_iter().collect();
            let scratch_no_ir = plan_dag_scratch_with_external_tensors(
                &dag,
                &plan,
                &footprints,
                &[0],
                &target,
                &external,
            )
            .expect("plan_dag_scratch_with_external_tensors");
            assert_ne!(
                scratch_no_ir
                    .allocations
                    .get(&ScratchValueKey::Tensor(t_tmp))
                    .and_then(|a| a.local_forwarding),
                Some(ScratchTier::Registers),
                "AS-65r: public scratch planner without IR must fail closed and never admit Registers"
            );
            let scratch = plan_dag_scratch_with_program(
                &dag,
                &plan,
                &footprints,
                &[0],
                &target,
                &external,
                Some(&prog),
            )
            .expect("plan_dag_scratch_with_program");
            scratch
                .allocations
                .get(&ScratchValueKey::Tensor(t_tmp))
                .and_then(|a| a.local_forwarding)
        };

        let reversed = PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
            rhs: Box::new(PureExpr::Axis(col_ax)),
            dtype: DType::U32,
        };
        assert_ne!(
            run_multi_writer(reversed),
            Some(ScratchTier::Registers),
            "AS-65r: second writer storing tmp[r, 1 - c] must forbid ScratchTier::Registers"
        );
        assert_eq!(
            run_multi_writer(PureExpr::Axis(col_ax)),
            Some(ScratchTier::Registers),
            "AS-65r: second writer storing exact identity tmp[r, c] remains eligible for Registers"
        );
    }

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
    fn external_tensor_bound_to_ssa_result_edge_is_never_allocated_in_scratch() {
        let t_ext = TensorId(9);
        let v_edge = ValId(3);

        let s0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![],
            vec![t_ext],
            vec![],
            vec![v_edge],
            v_edge,
            t_ext,
            vec![(t_ext, 128)],
            1,
        );
        let mut s1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![t_ext],
            vec![t_ext],
            vec![],
            vec![],
            ValId(4),
            t_ext,
            vec![(t_ext, 128)],
            1,
        );
        s1.stage.node.outputs.clear();

        let dag = StageDag::from_stages(vec![s0, s1]).expect("valid 2-stage DAG");
        let launches = vec![
            FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![0],
                applied_rules: vec![],
                output_residencies: vec![],
            },
            FusedLaunch {
                graph: crate::ScheduledGraph { nodes: Vec::new() },
                stage_indices: vec![1],
                applied_rules: vec![],
                output_residencies: vec![],
            },
        ];
        let boundaries = compute_launch_live_boundaries(&dag, &launches);
        let fused_plan = FusedLaunchPlan {
            launches,
            cuts: vec![],
            group_boundaries: boundaries,
        };
        let target = test_target(32 * 1024);
        let mut footprints = HashMap::new();
        footprints.insert(
            ScratchValueKey::Ssa(v_edge),
            ValFootprint::scalar(1, ValueReplicationScope::Invocation),
        );
        footprints.insert(
            ScratchValueKey::Tensor(t_ext),
            ValFootprint::from_static_bytes(128, ValueReplicationScope::Invocation),
        );
        let external_tensors = HashSet::from([t_ext]);

        let mut plan = plan_dag_scratch_with_external_tensors(
            &dag,
            &fused_plan,
            &footprints,
            &[0, 0],
            &target,
            &external_tensors,
        )
        .expect("plan_dag_scratch_with_external_tensors must succeed");
        assert!(
            plan.allocations.is_empty(),
            "external tensor bound via ResultEdge::Global must not be allocated in scratch: {:?}",
            plan.allocations
        );
        assert!(
            plan.val_tensors.is_empty(),
            "external tensor must not appear in DagScratchPlan::val_tensors: {:?}",
            plan.val_tensors
        );
        verify_partition_and_scratch_plan_with_external_tensors(
            &dag,
            &fused_plan,
            &plan,
            &target,
            &external_tensors,
        )
        .expect("verifier accepts clean plan");

        // Structural invariant: verifier must reject any DagScratchPlan that attempts
        // to allocate a caller-owned external tensor via `val_tensors`.
        plan.val_tensors.insert(v_edge, t_ext);
        plan.allocations.insert(
            ScratchValueKey::Ssa(v_edge),
            ValScratchAllocation {
                key: ScratchValueKey::Ssa(v_edge),
                tier: ScratchTier::Global,
                producer_stage: 0,
                producer_launch: 0,
                footprint: footprints[&ScratchValueKey::Tensor(t_ext)].clone(),
                local_forwarding: None,
                shared_slot: None,
                external_slot: Some(GlobalSlot::static_slot(0, 128, 256)),
                byte_offset: 0,
                byte_len: 128,
                aligned_bytes: 256,
            },
        );
        let err = verify_partition_and_scratch_plan_with_external_tensors(
            &dag,
            &fused_plan,
            &plan,
            &target,
            &external_tensors,
        )
        .expect_err("verifier must reject external tensor allocated in DagScratchPlan");
        assert!(
            matches!(err, ScratchPlanVerifyError::InvalidAllocation { .. }),
            "expected InvalidAllocation, got {err:?}"
        );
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
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr, RegionValue,
            Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole, WorkDomainId,
            WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let flags_tid = TensorId(0);
        let prog = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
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
    #[test]
    fn m33b6x_7_resolve_val_footprint_never_falls_back_to_scalar_ssa_for_tensor_backed_val() {
        use crate::fusion::{DagStage, FusionStage, StageAccess, StageDag, StagePattern};
        use crate::{ExecutionMapping, ResultEdge};
        use seismic_loop_ir::WorkDomainId;

        let val = ValId(0);
        let tid = TensorId(7);
        let mk_dag = |with_tensor_bytes: bool| -> StageDag {
            let mut tensor_bytes = HashMap::new();
            if with_tensor_bytes {
                tensor_bytes.insert(tid, 1024u64);
            }
            let st = DagStage {
                stage: FusionStage {
                    node: ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: vec![],
                            parallel_output_axes: vec![],
                        },
                        mapping: ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![ResultEdge {
                            val,
                            residency: ValueResidency::Global(tid),
                            consumers: vec![],
                        }],
                    },
                    access: StageAccess::Root,
                    output_tile_extent: 1,
                    split_k: 1,
                },
                pattern: StagePattern::Pointwise,
                reads_tensors: vec![],
                writes_tensors: vec![tid],
                reads_vals: vec![],
                writes_vals: vec![val],
                tensor_bytes,
                storage_aliases: vec![],
                has_observable_effect: false,
                budget: ResourceBudget {
                    smem_bytes: 0,
                    regs_per_thread: 32,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: None,
                },
                block_threads: 32,
                batch_m: 1,
                consumer_cta_fanout: 1,
            };
            StageDag::from_stages(vec![st]).expect("dag")
        };

        let mut footprints = HashMap::new();
        footprints.insert(
            ScratchValueKey::Ssa(val),
            ValFootprint::static_bytes(4, 1, ValueReplicationScope::Cta),
        );

        let no_ext = HashSet::new();
        let dag_with_bytes = mk_dag(true);
        let fp = resolve_val_footprint(
            &dag_with_bytes,
            0,
            ScratchValueKey::Ssa(val),
            &footprints,
            &no_ext,
        )
        .expect("must resolve from stage.tensor_bytes");
        assert_eq!(
            fp.static_byte_len(),
            Some(1024),
            "m33b6x #7: tensor-backed Ssa(val) must resolve to 1024 B from stage.tensor_bytes, not 4 B Ssa(val)"
        );

        let dag_missing = mk_dag(false);
        assert!(
            resolve_val_footprint(
                &dag_missing,
                0,
                ScratchValueKey::Ssa(val),
                &HashMap::new(),
                &no_ext,
            )
            .is_err(),
            "m33b6x #7: tensor-backed Ssa(val) with missing Tensor(tid), tensor_bytes, and Ssa(val) must fail closed"
        );
        // mnnmhv #5: even when scalar Ssa(val) IS present in val_footprints,
        // missing Tensor(tid) AND missing stage.tensor_bytes[tid] must fail closed.
        assert!(
            resolve_val_footprint(
                &dag_missing,
                0,
                ScratchValueKey::Ssa(val),
                &footprints,
                &no_ext,
            )
            .is_err(),
            "mnnmhv #5: tensor-backed Ssa(val) with missing tensor_bytes must never fall back to scalar Ssa(val)"
        );

        // mnnmhv #5: a dynamic (unknown static_byte_len) Ssa(val) footprint must
        // never override a known stage.tensor_bytes[tid] = 1024 B backing.
        let mut dyn_footprints = HashMap::new();
        dyn_footprints.insert(
            ScratchValueKey::Ssa(val),
            ValFootprint::Dynamic {
                elem_bytes: 4,
                elem_count: SymExpr::Param(ValId(99)),
                scope: ValueReplicationScope::Cta,
            },
        );
        let fp_dyn = resolve_val_footprint(
            &dag_with_bytes,
            0,
            ScratchValueKey::Ssa(val),
            &dyn_footprints,
            &no_ext,
        )
        .expect("must fall back to 1024 B tensor_bytes when Ssa(val) is dynamic");
        assert_eq!(
            fp_dyn.static_byte_len(),
            Some(1024),
            "mnnmhv #5: dynamic Ssa(val) must not override known 1024 B tensor_bytes"
        );
    }

    /// mnnmhv #2 witness (part B): when a producer's `ValId` is linked to a
    /// caller-owned external tensor `t_ext` AND a consumer in a later launch
    /// directly reads `ValId` as an SSA scalar, `plan_dag_scratch_with_external_tensors`
    /// must keep the scalar `Ssa(val)` cross-launch scratch slot while NEVER
    /// binding `val_tensors[val] = t_ext` (so `t_ext` is never hijacked).
    #[test]
    fn mnnmhv_2_cross_launch_external_backed_ssa_keeps_scalar_slot_without_hijacking_tensor() {
        let t_ext = TensorId(40);
        let t_out = TensorId(41);
        let v_edge = ValId(5);
        let s0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![],
            vec![t_ext],
            vec![],
            vec![v_edge],
            v_edge,
            t_ext,
            vec![(t_ext, 1024)],
            1,
        );
        let mut s1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![],
            vec![t_out],
            vec![v_edge],
            vec![],
            ValId(6),
            t_out,
            vec![(t_out, 64)],
            1,
        );
        s1.stage.node.outputs.clear();

        let dag = StageDag::from_stages(vec![s0.clone(), s1.clone()]).expect("dag");
        let launches = vec![
            FusedLaunch {
                stage_indices: vec![0],
                graph: crate::ScheduledGraph {
                    nodes: vec![s0.stage.node.clone()],
                },
                applied_rules: vec![],
                output_residencies: vec![],
            },
            FusedLaunch {
                stage_indices: vec![1],
                graph: crate::ScheduledGraph {
                    nodes: vec![s1.stage.node.clone()],
                },
                applied_rules: vec![],
                output_residencies: vec![],
            },
        ];
        let boundaries = compute_launch_live_boundaries(&dag, &launches);
        let plan = FusedLaunchPlan {
            launches,
            cuts: vec![],
            group_boundaries: boundaries,
        };

        let mut footprints = HashMap::new();
        footprints.insert(
            ScratchValueKey::Ssa(v_edge),
            ValFootprint::static_bytes(4, 1, ValueReplicationScope::Cta),
        );
        let external_tensors = HashSet::from([t_ext]);
        let target = test_target(48 * 1024);
        let scratch = plan_dag_scratch_with_external_tensors(
            &dag,
            &plan,
            &footprints,
            &[32, 32],
            &target,
            &external_tensors,
        )
        .expect("cross-launch external-backed SSA must plan cleanly");

        assert!(
            scratch.allocations.contains_key(&ScratchValueKey::Ssa(v_edge)),
            "mnnmhv #2: cross-launch direct SSA consumer of {v_edge:?} must keep scalar Ssa scratch slot"
        );
        assert!(
            !scratch.val_tensors.contains_key(&v_edge),
            "mnnmhv #2: val_tensors must never bind {v_edge:?} -> external {t_ext:?}"
        );
        assert!(
            !scratch
                .allocations
                .contains_key(&ScratchValueKey::Tensor(t_ext)),
            "mnnmhv #2: external tensor {t_ext:?} must never be allocated as scratch"
        );
        verify_partition_and_scratch_plan_with_external_tensors(
            &dag,
            &plan,
            &scratch,
            &target,
            &external_tensors,
        )
        .expect("mnnmhv #2: verifier must accept scalar SSA slot with unbound external tensor");
    }

    /// mnye5s #4 witness: `LaunchScratchEstimator::plan_launch_scratch_for_geometry`
    /// uses the single-owner scratch allocator (never a competing naive sum):
    /// 1. Two disjoint 32 KiB shared scratch lifetimes inside a launch reuse the
    ///    same SMEM offset via happens-before and evaluate to 32 KiB (NOT 64 KiB),
    ///    preserving multi-warp occupancy on a 48 KiB SMEM target.
    /// 2. A register-overflowing `ValueReplicationScope::Lane` value spills to
    ///    Shared and contributes its actual `threads * lane_bytes` spill bytes
    ///    (never 0).
    #[test]
    fn mnye5s_4_launch_scratch_estimator_reuses_disjoint_smem_and_counts_lane_spills() {
        // Part A: Two disjoint 32 KiB CTA-scoped shared scratch lifetimes:
        // s0 ->(t0: 32 KiB)-> s1 ->(v_chain)-> s2 ->(t1: 32 KiB)-> s3
        // Because s1 strictly precedes s2, t0 and t1 have disjoint lifetimes.
        let t0 = TensorId(10);
        let t1 = TensorId(11);
        let t_out = TensorId(12);
        let v_chain = ValId(20);

        let s0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![],
            vec![t0],
            vec![],
            vec![],
            ValId(10),
            t0,
            vec![(t0, 32 * 1024)],
            128,
        );
        let mut s1 = make_stage(
            1,
            StagePattern::TileLocalReduce,
            vec![t0],
            vec![],
            vec![],
            vec![v_chain],
            v_chain,
            TensorId(99),
            vec![],
            128,
        );
        s1.stage.access = crate::StageAccess::TileContainedReduction {
            producer: 0,
            reduction_extent: 8 * 1024,
            slice: None,
        };
        let s2 = make_stage(
            2,
            StagePattern::Pointwise,
            vec![],
            vec![t1],
            vec![v_chain],
            vec![],
            ValId(12),
            t1,
            vec![(t1, 32 * 1024)],
            128,
        );
        let mut s3 = make_stage(
            3,
            StagePattern::TileLocalReduce,
            vec![t1],
            vec![t_out],
            vec![],
            vec![],
            ValId(13),
            t_out,
            vec![(t_out, 64)],
            128,
        );
        s3.stage.access = crate::StageAccess::TileContainedReduction {
            producer: 2,
            reduction_extent: 8 * 1024,
            slice: None,
        };
        s3.stage.node.outputs.clear();

        let dag =
            StageDag::from_stages(vec![s0.clone(), s1.clone(), s2.clone(), s3.clone()]).expect("dag");
        let launches = vec![FusedLaunch {
            stage_indices: vec![0, 1, 2, 3],
            graph: crate::ScheduledGraph {
                nodes: vec![
                    s0.stage.node.clone(),
                    s1.stage.node.clone(),
                    s2.stage.node.clone(),
                    s3.stage.node.clone(),
                ],
            },
            applied_rules: vec![],
            output_residencies: vec![],
        }];
        let boundaries = compute_launch_live_boundaries(&dag, &launches);
        let plan = FusedLaunchPlan {
            launches,
            cuts: vec![],
            group_boundaries: boundaries,
        };

        let mut footprints = HashMap::new();
        footprints.insert(
            ScratchValueKey::Tensor(t0),
            ValFootprint::static_bytes(4, 8 * 1024, ValueReplicationScope::Cta),
        );
        footprints.insert(
            ScratchValueKey::Tensor(t1),
            ValFootprint::static_bytes(4, 8 * 1024, ValueReplicationScope::Cta),
        );
        footprints.insert(
            ScratchValueKey::Ssa(v_chain),
            ValFootprint::static_bytes(4, 1, ValueReplicationScope::Lane),
        );
        footprints.insert(
            ScratchValueKey::Tensor(TensorId(99)),
            ValFootprint::static_bytes(4, 1, ValueReplicationScope::Cta),
        );
        let external_tensors = HashSet::from([t_out]);
        let target_48k = test_target(48 * 1024);

        let estimator =
            LaunchScratchEstimator::new(&dag, &plan, &footprints, &external_tensors, None);
        let peak_disjoint = estimator.plan_launch_scratch_for_geometry(0, 128, 0, &target_48k);
        assert_eq!(
            peak_disjoint,
            Some(32 * 1024),
            "mnye5s #4: two disjoint 32 KiB shared lifetimes must reuse SMEM to 32 KiB (not 64 KiB)"
        );

        // mv5e2s #5 witness (Part A): with 24 KiB staging SMEM on a 48 KiB target,
        // CTA-scoped 32 KiB scratches exceed `48 - 24 = 24 KiB` and spill to Global
        // identically in BOTH `LaunchScratchEstimator` and `plan_dag_scratch_with_program`.
        let peak_with_staging =
            estimator.plan_launch_scratch_for_geometry(0, 128, 24 * 1024, &target_48k);
        let final_with_staging = plan_dag_scratch_with_program(
            &dag,
            &plan,
            &footprints,
            &[24 * 1024],
            &target_48k,
            &external_tensors,
            None,
        )
        .expect("CTA-scoped scratch cleanly spills to Global");
        assert_eq!(
            peak_with_staging,
            Some(final_with_staging.launch_smem_bytes[0]),
            "mv5e2s #5: estimator must match final allocator peak SMEM with staging=24 KiB"
        );
        assert_eq!(peak_with_staging, Some(0));

        // Part B: Lane-scoped value overflowing max_regs_per_thread spills to Shared
        // and contributes `candidate_block_threads * lane_bytes` (never 0).
        let v_lane = ValId(30);
        let t_lane_out = TensorId(31);
        let mut l0 = make_stage(
            0,
            StagePattern::Pointwise,
            vec![],
            vec![],
            vec![],
            vec![v_lane],
            v_lane,
            TensorId(98),
            vec![],
            32,
        );
        l0.stage.node.outputs[0].residency = crate::ValueResidency::Register;
        let mut l1 = make_stage(
            1,
            StagePattern::Pointwise,
            vec![],
            vec![t_lane_out],
            vec![v_lane],
            vec![],
            ValId(31),
            t_lane_out,
            vec![(t_lane_out, 64)],
            32,
        );
        l1.stage.node.outputs.clear();

        let lane_dag = StageDag::from_stages(vec![l0.clone(), l1.clone()]).expect("lane dag");
        let lane_launches = vec![FusedLaunch {
            stage_indices: vec![0, 1],
            graph: crate::ScheduledGraph {
                nodes: vec![l0.stage.node.clone(), l1.stage.node.clone()],
            },
            applied_rules: vec![],
            output_residencies: vec![],
        }];
        let lane_boundaries = compute_launch_live_boundaries(&lane_dag, &lane_launches);
        let lane_plan = FusedLaunchPlan {
            launches: lane_launches,
            cuts: vec![],
            group_boundaries: lane_boundaries,
        };
        let mut lane_footprints = HashMap::new();
        // 1024 bytes per lane = 256 regs/thread > target.max_regs_per_thread (64) -> spills to Shared!
        lane_footprints.insert(
            ScratchValueKey::Ssa(v_lane),
            ValFootprint::static_bytes(4, 256, ValueReplicationScope::Lane),
        );
        let lane_ext = HashSet::from([t_lane_out]);
        let mut tight_reg_target = test_target(48 * 1024);
        tight_reg_target.max_regs_per_thread = 64;

        let lane_estimator = LaunchScratchEstimator::new(
            &lane_dag,
            &lane_plan,
            &lane_footprints,
            &lane_ext,
            None,
        );
        assert_eq!(
            lane_estimator.plan_launch_scratch_for_geometry(0, 32, 0, &tight_reg_target),
            Some(32 * 1024),
            "mnye5s #4: 1024 B lane spill at 32 threads must report Some(32 KiB) shared spill bytes"
        );
        assert_eq!(
            lane_estimator.plan_launch_scratch_for_geometry(0, 128, 0, &tight_reg_target),
            None,
            "mv5e2s #5: 128 KiB lane spill on 48 KiB target is infeasible (cannot spill Lane to Global)"
        );
        // mv5e2s #5 witness (Part B): with 24 KiB staging SMEM on a 48 KiB target,
        // even 32 threads (32 KiB lane spill > 24 KiB remaining) is infeasible in BOTH
        // `LaunchScratchEstimator` (`None`) and `plan_dag_scratch_with_program` (`Err`).
        assert_eq!(
            lane_estimator.plan_launch_scratch_for_geometry(0, 32, 24 * 1024, &tight_reg_target),
            None,
            "mv5e2s #5: estimator must reject lane spill exceeding (cap - staging)"
        );
        assert!(
            plan_dag_scratch_with_program(
                &lane_dag,
                &lane_plan,
                &lane_footprints,
                &[24 * 1024],
                &tight_reg_target,
                &lane_ext,
                None,
            )
            .is_err(),
            "mv5e2s #5: final allocator must also reject lane spill exceeding (cap - staging)"
        );
    }

    #[test]
    fn m4nppp_3_invocation_uniformity_tracks_extent_dependencies() {
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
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
            admit: AdmitContract::Standard,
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
            AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureExpr,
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
            admit: AdmitContract::Standard,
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

//! Generic Recurrence Independent-Axis Parallelization & State-Tensor Privatization.
//!
//! Zero kernel-name checks, zero hardcoded shapes, zero backend assumptions.
//!
//! 1. **Invariant Scratch-Producer Hoisting & State-Independent Side-Write Fission**:
//!    Inside a sequential loop `for s in 0..E_s` containing an inner time loop
//!    `for t in 0..E_t`, any local scratch tensor `P` (e.g. per-row normalized
//!    projections) computed solely from read-only inputs and `t` is expanded by
//!    `E_t` and hoisted before `for s in 0..E_s` as a parallel producer loop.
//!    When `for s in 0..E_s` owns a multi-dimensional state scratch tensor `S`,
//!    any `S`-independent writes to non-read external tensors inside `for t in 0..E_t`
//!    that would block interchanging `S`'s independent axes are fissioned into a
//!    trailing loop only when doing so unlocks the interchange.
//! 2. **Independent-Axis Loop Interchange & State-Tensor Privatization**:
//!    For any sequential loop `for s in 0..E_s` whose entire body can be projected
//!    onto `K` (`1` or `2`) loop-invariant independent axes `(a_0 in 0..E_0, ...)`
//!    such that:
//!    - Every local state scratch tensor `S[E_0, ..., E_{K-1}, rest...]` is read
//!      and written strictly at `[a_0, ..., a_{K-1}, rest...]`, and
//!    - Every written external tensor is strictly pointwise in `(a_0, ..., a_{K-1})`
//!      (with any non-matching reads provably disjoint from all writes),
//!    we interchange `(a_0, ..., a_{K-1})` OUTSIDE `for s in 0..E_s` as
//!    `WorkDomainKind::Parallel` loops and privatize `S` from `[E_0, ..., rest...]`
//!    to `[rest...]` owned by the innermost hoisted parallel scope.

use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;

use crate::bounds::{
    int_dtype_cap, pure_is_nonneg, pure_nonneg_upper_bound, pure_sym_strict_upper_bound,
    pure_to_sym_resolved, resolve_let, resolve_sym_extent, sym_eq, sym_eq_comm_mul,
};

use crate::analysis::{
    block_effect_mask, divrem_may_fail, shift_may_fail, stmt_effect_mask, sym_divisor_may_fail,
    EffectMask, IntRange, ProgramAnalysis, RangeEnv,
};
use crate::opt::{Cloner, IdGen};
use crate::{
    AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PureBinaryOp, PureExpr, RegionParam,
    RegionValue, ScopeTree, Stmt, StmtId, SymExpr, TensorDecl, TensorId, TensorRole, ValId,
    WorkDomainId, WorkDomainKind, WorkDomainRecord,
};

/// Effects that forbid recurrence hoisting, side-write fission, or loop
/// interchange/privatization: any atomic synchronization/operation, `MayFail`
/// (`Stmt::Check` or potentially trapping `Stmt::DivRem`), early `Return`,
/// `Repack`, or unbounded `While` loops.
/// Effects that unconditionally forbid loop interchange (atomic sync/ops,
/// early `Return`, `Repack`, or unbounded `While` loops).
///
/// `MAY_FAIL` (`Stmt::Check`, dynamic `DivRem`) is permitted under interchange
/// *only* when every hoisted extent is provably strictly positive (`>= 1`), so
/// the exact same set of fail-checked iterations executes (no trap suppression
/// on empty extents and no speculative traps).
const INTERCHANGE_HARD_FORBIDDEN_EFFECTS: EffectMask = EffectMask::ATOMIC
    .union(EffectMask::ATOMIC_ACQ)
    .union(EffectMask::ATOMIC_REL)
    .union(EffectMask::CONTROL_RETURN)
    .union(EffectMask::REPACK)
    .union(EffectMask::WHILE_LOOP);

/// Effects that forbid hoisting/fission (`A1`/`A2`): all hard-forbidden effects
/// plus `MAY_FAIL`.
const RECURRENCE_FORBIDDEN_EFFECTS: EffectMask =
    INTERCHANGE_HARD_FORBIDDEN_EFFECTS.union(EffectMask::MAY_FAIL);

#[cfg(test)]
pub(crate) fn distribute_independent_recurrence_axes(
    program: &mut LoopProgram,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    nonneg_vals: &HashSet<ValId>,
    id_gen: &mut IdGen,
) -> bool {
    distribute_independent_recurrence_axes_with_bounds(
        program,
        scratch_decl_scopes,
        nonneg_vals,
        &crate::analysis::SymBoundsMap::new(),
        id_gen,
    )
}

pub(crate) fn distribute_independent_recurrence_axes_with_bounds(
    program: &mut LoopProgram,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    nonneg_vals: &HashSet<ValId>,
    sym_bounds: &crate::analysis::SymBoundsMap,
    id_gen: &mut IdGen,
) -> bool {
    let mut changed = false;

    // Pass 1: Hoist invariant scratch producers (and fission S-independent side
    // writes when it unlocks 2D state-axis interchange), consuming whole-program
    // `ProgramAnalysis` at each stage so no stale analysis survives mutation.
    if hoist_and_fission_program(program, scratch_decl_scopes, sym_bounds, id_gen) {
        changed = true;
    }

    // Pass 2: Interchange independent inner axes outside sequential loops and
    // privatize local state scratch tensors.
    let outer_env = OuterValEnv::from_program(&program.params, &program.body, nonneg_vals);
    if interchange_program(program, scratch_decl_scopes, &outer_env, sym_bounds, id_gen) {
        changed = true;
    }

    if changed {
        prune_unused_work_domains(&program.body, &mut program.work_domains);
    }
    changed
}

#[derive(Default)]
struct OuterValEnv {
    val_defs: HashMap<ValId, PureExpr>,
    val_dtypes: HashMap<ValId, DType>,
    div_rem_defs: HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: HashMap<ValId, (PureExpr, PureExpr)>,
    nonneg_vals: HashSet<ValId>,
}

impl OuterValEnv {
    fn from_program(
        params: &[RegionParam],
        body: &Block,
        nonneg_vals: &HashSet<ValId>,
    ) -> Self {
        let mut env = Self {
            nonneg_vals: nonneg_vals.clone(),
            ..Self::default()
        };
        for p in params {
            if let RegionParam::Scalar(v, dt) = p {
                env.val_dtypes.insert(*v, *dt);
            }
        }
        let mut summary = AccessSummary {
            val_defs: HashMap::new(),
            val_dtypes: HashMap::new(),
            div_rem_defs: HashMap::new(),
            if_join_defs: HashMap::new(),
            axis_ends: HashMap::new(),
            non_let_defs: HashSet::new(),
            inner_axes: HashSet::new(),
            loads: HashMap::new(),
            stores: HashMap::new(),
        };
        collect_access_summary(body, &mut summary);
        env.val_defs = summary.val_defs;
        env.val_dtypes.extend(summary.val_dtypes);
        env.div_rem_defs = summary.div_rem_defs;
        env.if_join_defs = summary.if_join_defs;
        env
    }
}

// ============================================================================
// Common Structural Helpers
// ============================================================================

fn compute_row_major_strides(extents: &[SymExpr]) -> Vec<SymExpr> {
    let n = extents.len();
    if n == 0 {
        return Vec::new();
    }
    let mut strides = vec![SymExpr::Const(1); n];
    for i in (0..n - 1).rev() {
        strides[i] = SymExpr::Mul(
            Box::new(strides[i + 1].clone()),
            Box::new(extents[i + 1].clone()),
        )
        .simplify();
    }
    strides
}

fn is_zero_unit_step(start: &SymExpr, step: &SymExpr) -> bool {
    start.simplify() == SymExpr::Const(0) && step.simplify() == SymExpr::Const(1)
}

fn sym_mentions_axis_or_val(
    sym: &SymExpr,
    axes: &HashSet<AxisId>,
    vals: &HashSet<ValId>,
) -> bool {
    match sym {
        SymExpr::Const(_) | SymExpr::Extent { .. } => false,
        SymExpr::Axis(a) => axes.contains(a),
        SymExpr::Param(v) => vals.contains(v),
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            sym_mentions_axis_or_val(a, axes, vals) || sym_mentions_axis_or_val(b, axes, vals)
        }
    }
}

fn block_has_forbidden_effect(block: &Block) -> bool {
    block_effect_mask(block).intersects(RECURRENCE_FORBIDDEN_EFFECTS)
}

fn stmt_has_store(stmt: &Stmt) -> bool {
    stmt_effect_mask(stmt).contains(EffectMask::WRITE)
}

fn block_has_store(block: &Block) -> bool {
    block_effect_mask(block).contains(EffectMask::WRITE)
}

fn collect_pure_uses(expr: &PureExpr, vals: &mut HashSet<ValId>, axes: &mut HashSet<AxisId>) {
    match expr {
        PureExpr::Val(v) => {
            vals.insert(*v);
        }
        PureExpr::Axis(a) => {
            axes.insert(*a);
        }
        PureExpr::Const(_) | PureExpr::Extent { .. } => {}
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_pure_uses(arg, vals, axes),
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_uses(lhs, vals, axes);
            collect_pure_uses(rhs, vals, axes);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_uses(a, vals, axes);
            collect_pure_uses(b, vals, axes);
            collect_pure_uses(c, vals, axes);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_uses(a, vals, axes);
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_uses(cond, vals, axes);
            collect_pure_uses(then_val, vals, axes);
            collect_pure_uses(else_val, vals, axes);
        }
    }
}

fn collect_sym_uses(sym: &SymExpr, vals: &mut HashSet<ValId>, axes: &mut HashSet<AxisId>) {
    match sym {
        SymExpr::Const(_) | SymExpr::Extent { .. } => {}
        SymExpr::Param(v) => {
            vals.insert(*v);
        }
        SymExpr::Axis(a) => {
            axes.insert(*a);
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            collect_sym_uses(a, vals, axes);
            collect_sym_uses(b, vals, axes);
        }
    }
}

fn collect_stmt_uses_and_defs(
    stmt: &Stmt,
    uses_vals: &mut HashSet<ValId>,
    uses_axes: &mut HashSet<AxisId>,
    defs_vals: &mut HashSet<ValId>,
) {
    match stmt {
        Stmt::Let { dst, expr, .. } => {
            collect_pure_uses(expr, uses_vals, uses_axes);
            defs_vals.insert(*dst);
        }
        Stmt::DivRem { dst, lhs, rhs, .. } => {
            collect_pure_uses(lhs, uses_vals, uses_axes);
            collect_pure_uses(rhs, uses_vals, uses_axes);
            defs_vals.insert(*dst);
        }
        Stmt::Load { dst, indices, .. } => {
            for ix in indices {
                collect_pure_uses(ix, uses_vals, uses_axes);
            }
            defs_vals.insert(*dst);
        }
        Stmt::Store { indices, value, .. } => {
            for ix in indices {
                collect_pure_uses(ix, uses_vals, uses_axes);
            }
            collect_pure_uses(value, uses_vals, uses_axes);
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            collect_sym_uses(start, uses_vals, uses_axes);
            collect_sym_uses(end, uses_vals, uses_axes);
            collect_sym_uses(step, uses_vals, uses_axes);
            for (cv, _, init, step_val) in carries {
                defs_vals.insert(*cv);
                collect_pure_uses(init, uses_vals, uses_axes);
                collect_pure_uses(step_val, uses_vals, uses_axes);
            }
            for (_, s) in &body.stmts {
                collect_stmt_uses_and_defs(s, uses_vals, uses_axes, defs_vals);
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            collect_pure_uses(cond, uses_vals, uses_axes);
            for (_, s) in &then_block.stmts {
                collect_stmt_uses_and_defs(s, uses_vals, uses_axes, defs_vals);
            }
            for (_, s) in &else_block.stmts {
                collect_stmt_uses_and_defs(s, uses_vals, uses_axes, defs_vals);
            }
            for (rp, tv, ev) in joins {
                if let RegionParam::Scalar(v, _) = rp {
                    defs_vals.insert(*v);
                }
                if let crate::RegionValue::Scalar(e, _) = tv {
                    collect_pure_uses(e, uses_vals, uses_axes);
                }
                if let crate::RegionValue::Scalar(e, _) = ev {
                    collect_pure_uses(e, uses_vals, uses_axes);
                }
            }
        }
        Stmt::Check { cond, .. } => {
            collect_pure_uses(cond, uses_vals, uses_axes);
        }
        _ => {}
    }
}

fn sym_to_pure_i32(sym: &SymExpr) -> Option<PureExpr> {
    match sym {
        SymExpr::Const(c) => i32::try_from(*c)
            .ok()
            .map(|v| PureExpr::Const(ReferenceScalar::I32(v))),
        SymExpr::Param(v) => Some(PureExpr::Val(*v)),
        SymExpr::Axis(a) => Some(PureExpr::Axis(*a)),
        SymExpr::Extent { tensor, axis } => Some(PureExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        }),
        SymExpr::Add(a, b) => Some(PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(sym_to_pure_i32(a)?),
            rhs: Box::new(sym_to_pure_i32(b)?),
            dtype: DType::I32,
        }),
        SymExpr::Sub(a, b) => Some(PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(sym_to_pure_i32(a)?),
            rhs: Box::new(sym_to_pure_i32(b)?),
            dtype: DType::I32,
        }),
        SymExpr::Mul(a, b) => Some(PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(sym_to_pure_i32(a)?),
            rhs: Box::new(sym_to_pure_i32(b)?),
            dtype: DType::I32,
        }),
        _ => None,
    }
}

fn rewrite_tensor_extents_in_sym(
    sym: &mut SymExpr,
    target: TensorId,
    delta: isize,
    stripped: &[SymExpr],
) {
    match sym {
        SymExpr::Extent { tensor, axis } if *tensor == target => {
            if delta >= 0 {
                *axis += delta as usize;
            } else {
                let k = (-delta) as usize;
                if *axis >= k {
                    *axis -= k;
                } else {
                    *sym = stripped[*axis].clone();
                }
            }
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            rewrite_tensor_extents_in_sym(a, target, delta, stripped);
            rewrite_tensor_extents_in_sym(b, target, delta, stripped);
        }
        _ => {}
    }
}

fn rewrite_tensor_extents_in_pure(
    expr: &mut PureExpr,
    target: TensorId,
    delta: isize,
    stripped: &[SymExpr],
) {
    match expr {
        PureExpr::Extent { tensor, axis } if *tensor == target => {
            if delta >= 0 {
                *axis += delta as usize;
            } else {
                let k = (-delta) as usize;
                if *axis >= k {
                    *axis -= k;
                } else if let Some(rep) = sym_to_pure_i32(&stripped[*axis]) {
                    *expr = rep;
                }
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            rewrite_tensor_extents_in_pure(arg, target, delta, stripped);
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            rewrite_tensor_extents_in_pure(lhs, target, delta, stripped);
            rewrite_tensor_extents_in_pure(rhs, target, delta, stripped);
        }
        PureExpr::Fma { a, b, c, .. } => {
            rewrite_tensor_extents_in_pure(a, target, delta, stripped);
            rewrite_tensor_extents_in_pure(b, target, delta, stripped);
            rewrite_tensor_extents_in_pure(c, target, delta, stripped);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                rewrite_tensor_extents_in_pure(a, target, delta, stripped);
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            rewrite_tensor_extents_in_pure(cond, target, delta, stripped);
            rewrite_tensor_extents_in_pure(then_val, target, delta, stripped);
            rewrite_tensor_extents_in_pure(else_val, target, delta, stripped);
        }
        _ => {}
    }
}

fn rewrite_tensor_extents_in_block(
    block: &mut Block,
    target: TensorId,
    delta: isize,
    stripped: &[SymExpr],
) {
    for (_, s) in &mut block.stmts {
        rewrite_tensor_extents_in_stmt(s, target, delta, stripped);
    }
}

fn rewrite_tensor_extents_in_stmt(
    stmt: &mut Stmt,
    target: TensorId,
    delta: isize,
    stripped: &[SymExpr],
) {
    match stmt {
        Stmt::Let { expr, .. } => rewrite_tensor_extents_in_pure(expr, target, delta, stripped),
        Stmt::DivRem { lhs, rhs, .. } => {
            rewrite_tensor_extents_in_pure(lhs, target, delta, stripped);
            rewrite_tensor_extents_in_pure(rhs, target, delta, stripped);
        }
        Stmt::Load { indices, .. } => {
            for ix in indices {
                rewrite_tensor_extents_in_pure(ix, target, delta, stripped);
            }
        }
        Stmt::Store { indices, value, .. } => {
            for ix in indices {
                rewrite_tensor_extents_in_pure(ix, target, delta, stripped);
            }
            rewrite_tensor_extents_in_pure(value, target, delta, stripped);
        }
        Stmt::Check { cond, .. } => rewrite_tensor_extents_in_pure(cond, target, delta, stripped),
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            rewrite_tensor_extents_in_sym(start, target, delta, stripped);
            rewrite_tensor_extents_in_sym(end, target, delta, stripped);
            rewrite_tensor_extents_in_sym(step, target, delta, stripped);
            for (_, _, init, next) in carries {
                rewrite_tensor_extents_in_pure(init, target, delta, stripped);
                rewrite_tensor_extents_in_pure(next, target, delta, stripped);
            }
            rewrite_tensor_extents_in_block(body, target, delta, stripped);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            rewrite_tensor_extents_in_pure(cond, target, delta, stripped);
            rewrite_tensor_extents_in_block(then_block, target, delta, stripped);
            rewrite_tensor_extents_in_block(else_block, target, delta, stripped);
            for (_, tv, ev) in joins {
                if let crate::RegionValue::Scalar(e, _) = tv {
                    rewrite_tensor_extents_in_pure(e, target, delta, stripped);
                }
                if let crate::RegionValue::Scalar(e, _) = ev {
                    rewrite_tensor_extents_in_pure(e, target, delta, stripped);
                }
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            rewrite_tensor_extents_in_block(cond_block, target, delta, stripped);
            rewrite_tensor_extents_in_block(body, target, delta, stripped);
        }
        _ => {}
    }
}

fn prepend_index_for_tensor_in_block(block: &mut Block, target: TensorId, prefix: &PureExpr) {
    for (_, s) in &mut block.stmts {
        prepend_index_for_tensor_in_stmt(s, target, prefix);
    }
}

fn prepend_index_for_tensor_in_stmt(stmt: &mut Stmt, target: TensorId, prefix: &PureExpr) {
    match stmt {
        Stmt::Load {
            tensor, indices, ..
        }
        | Stmt::Store {
            tensor, indices, ..
        } if *tensor == target => {
            indices.insert(0, prefix.clone());
        }
        Stmt::For { body, .. } => prepend_index_for_tensor_in_block(body, target, prefix),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            prepend_index_for_tensor_in_block(then_block, target, prefix);
            prepend_index_for_tensor_in_block(else_block, target, prefix);
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            prepend_index_for_tensor_in_block(cond_block, target, prefix);
            prepend_index_for_tensor_in_block(body, target, prefix);
        }
        _ => {}
    }
}

fn strip_leading_indices_in_block(block: &mut Block, target: TensorId, count: usize) {
    for (_, s) in &mut block.stmts {
        strip_leading_indices_in_stmt(s, target, count);
    }
}

fn strip_leading_indices_in_stmt(stmt: &mut Stmt, target: TensorId, count: usize) {
    match stmt {
        Stmt::Load {
            tensor, indices, ..
        }
        | Stmt::Store {
            tensor, indices, ..
        } if *tensor == target => {
            assert!(
                indices.len() >= count,
                "privatized tensor {target:?} expected at least {count} indices"
            );
            indices.drain(0..count);
        }
        Stmt::For { body, .. } => strip_leading_indices_in_block(body, target, count),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            strip_leading_indices_in_block(then_block, target, count);
            strip_leading_indices_in_block(else_block, target, count);
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            strip_leading_indices_in_block(cond_block, target, count);
            strip_leading_indices_in_block(body, target, count);
        }
        _ => {}
    }
}

fn substitute_axis_in_pure(expr: &mut PureExpr, from: AxisId, to: AxisId) {
    match expr {
        PureExpr::Axis(a) if *a == from => *a = to,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => substitute_axis_in_pure(arg, from, to),
        PureExpr::Binary { lhs, rhs, .. } => {
            substitute_axis_in_pure(lhs, from, to);
            substitute_axis_in_pure(rhs, from, to);
        }
        PureExpr::Fma { a, b, c, .. } => {
            substitute_axis_in_pure(a, from, to);
            substitute_axis_in_pure(b, from, to);
            substitute_axis_in_pure(c, from, to);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                substitute_axis_in_pure(a, from, to);
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            substitute_axis_in_pure(cond, from, to);
            substitute_axis_in_pure(then_val, from, to);
            substitute_axis_in_pure(else_val, from, to);
        }
        _ => {}
    }
}

fn substitute_axis_in_sym(sym: &mut SymExpr, from: AxisId, to: AxisId) {
    match sym {
        SymExpr::Axis(a) if *a == from => *a = to,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            substitute_axis_in_sym(a, from, to);
            substitute_axis_in_sym(b, from, to);
        }
        _ => {}
    }
}

fn substitute_axis_in_block(block: &mut Block, from: AxisId, to: AxisId) {
    for (_, s) in &mut block.stmts {
        substitute_axis_in_stmt(s, from, to);
    }
}

fn substitute_axis_in_stmt(stmt: &mut Stmt, from: AxisId, to: AxisId) {
    match stmt {
        Stmt::Let { expr, .. } => substitute_axis_in_pure(expr, from, to),
        Stmt::DivRem { lhs, rhs, .. } => {
            substitute_axis_in_pure(lhs, from, to);
            substitute_axis_in_pure(rhs, from, to);
        }
        Stmt::Load { indices, .. } => {
            for ix in indices {
                substitute_axis_in_pure(ix, from, to);
            }
        }
        Stmt::Store { indices, value, .. } => {
            for ix in indices {
                substitute_axis_in_pure(ix, from, to);
            }
            substitute_axis_in_pure(value, from, to);
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            substitute_axis_in_sym(start, from, to);
            substitute_axis_in_sym(end, from, to);
            substitute_axis_in_sym(step, from, to);
            for (_, _, init, next) in carries {
                substitute_axis_in_pure(init, from, to);
                substitute_axis_in_pure(next, from, to);
            }
            substitute_axis_in_block(body, from, to);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            substitute_axis_in_pure(cond, from, to);
            substitute_axis_in_block(then_block, from, to);
            substitute_axis_in_block(else_block, from, to);
            for (_, tv, ev) in joins {
                if let crate::RegionValue::Scalar(e, _) = tv {
                    substitute_axis_in_pure(e, from, to);
                }
                if let crate::RegionValue::Scalar(e, _) = ev {
                    substitute_axis_in_pure(e, from, to);
                }
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            substitute_axis_in_block(cond_block, from, to);
            substitute_axis_in_block(body, from, to);
        }
        Stmt::Check { cond, .. } => {
            substitute_axis_in_pure(cond, from, to);
        }
        _ => {}
    }
}

fn rewrite_block_scopes(block: &mut Block, new_scope: ControlScopeId) {
    block.scope = new_scope;
    for (_, s) in &mut block.stmts {
        match s {
            Stmt::Load { scope, .. } | Stmt::Store { scope, .. } => {
                *scope = new_scope;
            }
            _ => {}
        }
    }
}

fn collect_used_domains(block: &Block, used: &mut HashSet<WorkDomainId>) {
    used.insert(block.domain);
    for (_, s) in &block.stmts {
        match s {
            Stmt::For { domain, body, .. } => {
                used.insert(*domain);
                collect_used_domains(body, used);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_used_domains(then_block, used);
                collect_used_domains(else_block, used);
            }
            Stmt::While {
                domain,
                cond_block,
                body,
                ..
            } => {
                used.insert(*domain);
                collect_used_domains(cond_block, used);
                collect_used_domains(body, used);
            }
            _ => {}
        }
    }
}

fn prune_unused_work_domains(root: &Block, work_domains: &mut Vec<WorkDomainRecord>) {
    let mut used = HashSet::new();
    collect_used_domains(root, &mut used);
    work_domains.retain(|d| used.contains(&d.id));
}

// ============================================================================
// Pass 1: Invariant Scratch-Producer Hoisting & State-Independent Side-Write Fission
// ============================================================================

fn unwrap_guard_in_time_body(
    t_body: &Block,
) -> (&Block, Vec<(StmtId, Stmt)>, Option<PureExpr>, Option<usize>) {
    let mut if_idx = None;
    for (idx, (_, s)) in t_body.stmts.iter().enumerate() {
        if let Stmt::If {
            else_block, joins, ..
        } = s
        {
            if else_block.stmts.is_empty() && joins.is_empty() && idx + 1 == t_body.stmts.len() {
                if_idx = Some(idx);
            }
            break;
        } else if stmt_has_store(s) {
            break;
        }
    }
    if let Some(idx) = if_idx {
        let guard_prefix_stmts = t_body.stmts[..idx].to_vec();
        if let Stmt::If {
            cond, then_block, ..
        } = &t_body.stmts[idx].1
        {
            (then_block, guard_prefix_stmts, Some(cond.clone()), Some(idx))
        } else {
            unreachable!()
        }
    } else {
        (t_body, Vec::new(), None, None)
    }
}

fn inner_block_mut(t_body: &mut Block, if_idx: Option<usize>) -> &mut Block {
    match if_idx {
        Some(idx) => match &mut t_body.stmts[idx].1 {
            Stmt::If { then_block, .. } => then_block,
            _ => unreachable!(),
        },
        None => t_body,
    }
}

fn remove_local_scratch_recursive(block: &mut Block, tid: TensorId) {
    block.local_scratches.retain(|&t| t != tid);
    for (_, stmt) in &mut block.stmts {
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                remove_local_scratch_recursive(then_block, tid);
                remove_local_scratch_recursive(else_block, tid);
            }
            Stmt::For { body, .. } => remove_local_scratch_recursive(body, tid),
            Stmt::While {
                cond_block, body, ..
            } => {
                remove_local_scratch_recursive(cond_block, tid);
                remove_local_scratch_recursive(body, tid);
            }
            _ => {}
        }
    }
}

fn add_local_scratch(block: &mut Block, tid: TensorId) {
    if !block.local_scratches.contains(&tid) {
        block.local_scratches.push(tid);
        block.local_scratches.sort_unstable();
    }
}

/// Returns `true` iff every `ValId` used in `slice` is either defined within
/// `slice` itself (before or at its use) or dominates the trailing fissioned
/// loop (`!all_outer_body_defs.contains(v)` or defined in `prologue`/`guard_prefix`).
fn slice_vals_are_available(
    slice: &[(StmtId, Stmt)],
    all_outer_body_defs: &HashSet<ValId>,
    available_outer_defs: &HashSet<ValId>,
) -> bool {
    let mut defined_so_far: HashSet<ValId> = HashSet::new();
    for (_, s) in slice {
        let mut uv = HashSet::new();
        let mut ua = HashSet::new();
        let mut dv = HashSet::new();
        collect_stmt_uses_and_defs(s, &mut uv, &mut ua, &mut dv);
        if !uv.iter().all(|v| {
            dv.contains(v)
                || defined_so_far.contains(v)
                || !all_outer_body_defs.contains(v)
                || available_outer_defs.contains(v)
        }) {
            return false;
        }
        defined_so_far.extend(dv);
    }
    true
}

struct HoistPlan {
    outer_stmt_idx: usize,
    if_idx: Option<usize>,
    t_ax: AxisId,
    t_end: SymExpr,
    p_tid: TensorId,
    prod_indices: Vec<usize>,
}

struct FissionPlan {
    outer_stmt_idx: usize,
    if_idx: Option<usize>,
    outer_ax: AxisId,
    outer_end: SymExpr,
    t_ax: AxisId,
    t_end: SymExpr,
    e0: SymExpr,
    prologue_stmts: Vec<(StmtId, Stmt)>,
    guard_prefix_stmts: Vec<(StmtId, Stmt)>,
    guard_cond: Option<PureExpr>,
    top_side_indices: HashSet<usize>,
    sub_side_indices: HashMap<usize, HashSet<usize>>,
    inner_pure_def_indices: HashSet<usize>,
    f_pure_def_indices: HashMap<usize, HashSet<usize>>,
}

fn plan_a1_hoists_for_outer_loop(
    analysis: &ProgramAnalysis<'_>,
    outer_idx: usize,
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
) -> Vec<HoistPlan> {
    let program = analysis.program();
    let Stmt::For {
        axis: outer_ax,
        start: ref outer_start,
        end: ref outer_end,
        step: ref outer_step,
        parallel: false,
        ref carries,
        body: ref outer_body,
        ..
    } = program.body.stmts[outer_idx].1
    else {
        return Vec::new();
    };
    if !carries.is_empty()
        || !is_zero_unit_step(outer_start, outer_step)
        || block_has_forbidden_effect(outer_body)
    {
        return Vec::new();
    }

    let outer_io = analysis.block_accesses(outer_body);
    let mut all_outer_body_defs: HashSet<ValId> = HashSet::new();
    for (_, s) in &outer_body.stmts {
        let mut uv = HashSet::new();
        let mut ua = HashSet::new();
        collect_stmt_uses_and_defs(s, &mut uv, &mut ua, &mut all_outer_body_defs);
    }

    let outer_provably_nonempty = matches!(outer_end.simplify(), SymExpr::Const(c) if c > 0);
    let mut plans = Vec::new();

    for (outer_stmt_idx, (_, stmt)) in outer_body.stmts.iter().enumerate() {
        let Stmt::For {
            axis: t_ax,
            start: ref t_start,
            end: ref t_end,
            step: ref t_step,
            parallel: false,
            carries: ref t_carries,
            body: ref t_body,
            ..
        } = *stmt
        else {
            continue;
        };
        if !t_carries.is_empty() || !is_zero_unit_step(t_start, t_step) {
            continue;
        }

        let (inner_block, _guard_prefix, guard_cond, if_idx) = unwrap_guard_in_time_body(t_body);
        let t_body_scope = t_body.scope;
        // Hoisting a scratch producer before `L_outer` executes it outside both
        // `L_outer` and any `guard_cond`. If `L_outer` may run 0 trips or a
        // guard is present, executing any fallible op OR any `Stmt::Load`
        // (which may OOB on an empty/unguarded domain) is speculative and unsound.
        let is_speculative = guard_cond.is_some() || !outer_provably_nonempty;

        let local_scratches: Vec<TensorId> = program
            .tensors
            .iter()
            .filter(|t| {
                t.role == TensorRole::Scratch
                    && scratch_decl_scopes
                        .get(&t.id)
                        .is_some_and(|&sc| analysis.scope_tree().is_inside(sc, t_body_scope))
            })
            .map(|t| t.id)
            .collect();

        for p_tid in local_scratches {
            if analysis.has_distinct_alias(p_tid) {
                continue;
            }
            let mut prod_indices: Vec<usize> = Vec::new();
            let mut prod_defs_so_far: HashSet<ValId> = HashSet::new();
            let mut seen_consumer_read = false;
            let mut ok = true;
            for (i, (sid, s)) in inner_block.stmts.iter().enumerate() {
                let io = analysis.stmt_accesses_in(*sid, s, inner_block.scope);
                if !io.write_tensors.contains(&p_tid) {
                    if io.touches_may_alias(p_tid, analysis) {
                        seen_consumer_read = true;
                    }
                    continue;
                }
                if seen_consumer_read {
                    ok = false;
                    break;
                }
                if io.write_tensors.iter().any(|&wt| wt != p_tid)
                    || io
                        .read_tensors
                        .iter()
                        .any(|&rt| rt != p_tid && outer_io.writes_may_alias(rt, analysis))
                    || io.has_any_effect(RECURRENCE_FORBIDDEN_EFFECTS)
                    || (is_speculative && io.has_read())
                {
                    ok = false;
                    break;
                }
                let mut uv = HashSet::new();
                let mut ua = HashSet::new();
                let mut dv = HashSet::new();
                collect_stmt_uses_and_defs(s, &mut uv, &mut ua, &mut dv);
                if ua.contains(&outer_ax)
                    || uv.iter().any(|v| {
                        all_outer_body_defs.contains(v)
                            && !dv.contains(v)
                            && !prod_defs_so_far.contains(v)
                    })
                {
                    ok = false;
                    break;
                }
                let mut later_uses = HashSet::new();
                let mut later_axes = HashSet::new();
                let mut later_defs = HashSet::new();
                for (_, ls) in &inner_block.stmts[i + 1..] {
                    collect_stmt_uses_and_defs(ls, &mut later_uses, &mut later_axes, &mut later_defs);
                }
                if dv.iter().any(|v| later_uses.contains(v)) {
                    ok = false;
                    break;
                }
                prod_defs_so_far.extend(dv.iter().copied());
                prod_indices.push(i);
            }

            if ok && !prod_indices.is_empty() {
                plans.push(HoistPlan {
                    outer_stmt_idx,
                    if_idx,
                    t_ax,
                    t_end: t_end.clone(),
                    p_tid,
                    prod_indices,
                });
            }
        }
    }

    plans
}

fn plan_a2_fissions_for_outer_loop(
    analysis: &ProgramAnalysis<'_>,
    outer_idx: usize,
    hoisted_scratch_tids: &HashSet<TensorId>,
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
) -> Vec<FissionPlan> {
    let program = analysis.program();
    if program.admit != AdmitContract::Standard {
        return Vec::new();
    }
    let Stmt::For {
        axis: outer_ax,
        start: ref outer_start,
        end: ref outer_end,
        step: ref outer_step,
        parallel: false,
        ref carries,
        body: ref outer_body,
        ..
    } = program.body.stmts[outer_idx].1
    else {
        return Vec::new();
    };
    if !carries.is_empty()
        || !is_zero_unit_step(outer_start, outer_step)
        || block_has_forbidden_effect(outer_body)
    {
        return Vec::new();
    }

    let owned_state_scratch: Option<(TensorId, SymExpr, SymExpr)> =
        program.tensors.iter().find_map(|t| {
            if t.role == TensorRole::Scratch
                && t.view.extents.len() >= 2
                && scratch_decl_scopes.get(&t.id).copied() == Some(outer_body.scope)
            {
                Some((
                    t.id,
                    t.view.extents[0].simplify(),
                    t.view.extents[1].simplify(),
                ))
            } else {
                None
            }
        });
    let Some((s_tid, e0, e1)) = owned_state_scratch else {
        return Vec::new();
    };

    let outer_io = analysis.block_accesses(outer_body);
    let mut all_outer_body_defs: HashSet<ValId> = HashSet::new();
    let mut outer_stmt_io = Vec::with_capacity(outer_body.stmts.len());
    for (sid, s) in &outer_body.stmts {
        let mut uv = HashSet::new();
        let mut ua = HashSet::new();
        collect_stmt_uses_and_defs(s, &mut uv, &mut ua, &mut all_outer_body_defs);
        outer_stmt_io.push(analysis.stmt_accesses_in(*sid, s, outer_body.scope));
    }

    let mut prologue_stmts: Vec<(StmtId, Stmt)> = Vec::new();
    let mut prologue_defs: HashSet<ValId> = HashSet::new();
    for (idx, (sid, s)) in outer_body.stmts.iter().enumerate() {
        let s_io = &outer_stmt_io[idx];
        if s_io.has_write() || s_io.has_any_effect(RECURRENCE_FORBIDDEN_EFFECTS) {
            break;
        }
        if s_io
            .read_tensors
            .iter()
            .all(|&t| !outer_io.writes_may_alias(t, analysis))
        {
            let mut uv = HashSet::new();
            let mut ua = HashSet::new();
            collect_stmt_uses_and_defs(s, &mut uv, &mut ua, &mut prologue_defs);
            prologue_stmts.push((*sid, s.clone()));
        } else {
            break;
        }
    }

    let is_single_trip_outer = matches!(outer_end.simplify(), SymExpr::Const(n) if n <= 1);
    let mut plans = Vec::new();

    for (outer_stmt_idx, (_, stmt)) in outer_body.stmts.iter().enumerate() {
        let Stmt::For {
            axis: t_ax,
            start: ref t_start,
            end: ref t_end,
            step: ref t_step,
            parallel: false,
            carries: ref t_carries,
            body: ref t_body,
            ..
        } = *stmt
        else {
            continue;
        };
        if !t_carries.is_empty() || !is_zero_unit_step(t_start, t_step) {
            continue;
        }

        let (inner_block, guard_prefix_stmts, guard_cond, if_idx) =
            unwrap_guard_in_time_body(t_body);

        // Guard-prefix replay soundness: every statement in `guard_prefix_stmts`
        // must be write-free, total, and must not read any storage aliased with
        // any write in `outer_body` (retained recurrence or outer siblings).
        let guard_prefix_safe = guard_prefix_stmts.iter().all(|(sid, s)| {
            let g_io = analysis.stmt_accesses_in(*sid, s, t_body.scope);
            !g_io.has_write()
                && !g_io.has_any_effect(RECURRENCE_FORBIDDEN_EFFECTS)
                && g_io
                    .read_tensors
                    .iter()
                    .all(|&rt| !outer_io.writes_may_alias(rt, analysis))
        });
        if !guard_prefix_safe {
            continue;
        }

        let mut available_outer_defs = prologue_defs.clone();
        for (_, s) in &guard_prefix_stmts {
            let mut uv = HashSet::new();
            let mut ua = HashSet::new();
            collect_stmt_uses_and_defs(s, &mut uv, &mut ua, &mut available_outer_defs);
        }

        let t_io = analysis.block_accesses(inner_block);
        let after_l_time_reads: HashSet<TensorId> = outer_stmt_io
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx > outer_stmt_idx)
            .flat_map(|(_, io)| io.read_tensors.iter().copied())
            .collect();
        let sibling_outer_writes: HashSet<TensorId> = outer_stmt_io
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != outer_stmt_idx)
            .flat_map(|(_, io)| io.write_tensors.iter().copied())
            .collect();

        let can_fission_target = |wt: TensorId| -> bool {
            let decl = &program.tensors[wt.0 as usize];
            if decl.role == TensorRole::Scratch
                || analysis.any_may_alias(wt, &sibling_outer_writes)
            {
                return false;
            }
            if is_single_trip_outer {
                !t_io.reads_may_alias(wt, analysis)
                    && !analysis.any_may_alias(wt, &after_l_time_reads)
            } else {
                !outer_io.reads_may_alias(wt, analysis)
            }
        };

        let inner_stmt_io: Vec<crate::analysis::AccessSummary> = inner_block
            .stmts
            .iter()
            .map(|(sid, s)| analysis.stmt_accesses_in(*sid, s, inner_block.scope))
            .collect();

        let mut inner_pure_defs: Vec<(StmtId, Stmt)> = Vec::new();
        let mut inner_pure_def_indices: HashSet<usize> = HashSet::new();
        let mut top_side_indices: HashSet<usize> = HashSet::new();
        let mut sub_side_indices: HashMap<usize, HashSet<usize>> = HashMap::new();
        let mut f_pure_def_indices: HashMap<usize, HashSet<usize>> = HashMap::new();
        let mut f_sub_stmt_io: HashMap<usize, Vec<crate::analysis::AccessSummary>> = HashMap::new();

        for (idx, (st_id, st)) in inner_block.stmts.iter().enumerate() {
            let io = &inner_stmt_io[idx];
            if matches!(st, Stmt::Let { .. } | Stmt::DivRem { .. })
                && !io.has_any_effect(RECURRENCE_FORBIDDEN_EFFECTS)
            {
                inner_pure_defs.push((*st_id, st.clone()));
                inner_pure_def_indices.insert(idx);
                continue;
            }

            let is_pure_side_write = !io.write_tensors.is_empty()
                && !io.has_any_effect(RECURRENCE_FORBIDDEN_EFFECTS)
                && !io.touches_may_alias(s_tid, analysis)
                && io.write_tensors.iter().all(|&wt| can_fission_target(wt))
                && io.read_tensors.iter().all(|&rt| {
                    hoisted_scratch_tids.contains(&rt)
                        || !outer_io.writes_may_alias(rt, analysis)
                });

            if is_pure_side_write && !stmt_matches_state_axes(st, &e0, &e1) {
                let candidate_slice =
                    prepend_needed_pure_defs(&inner_pure_defs, vec![(*st_id, st.clone())]);
                if slice_vals_are_available(
                    &candidate_slice,
                    &all_outer_body_defs,
                    &available_outer_defs,
                ) {
                    top_side_indices.insert(idx);
                    continue;
                }
            }

            if let Stmt::For {
                start: ref f_start,
                end: ref f_end,
                step: ref f_step,
                carries: ref f_carries,
                body: ref f_body,
                ..
            } = st
            {
                if f_carries.is_empty()
                    && is_zero_unit_step(f_start, f_step)
                    && sym_eq(f_end, &e0)
                    && f_body.stmts.iter().any(|(_, sub)| {
                        matches!(sub, Stmt::For { start, end, step, carries, .. }
                            if carries.is_empty() && is_zero_unit_step(start, step) && sym_eq(end, &e1))
                    })
                {
                    let sub_ios: Vec<crate::analysis::AccessSummary> = f_body
                        .stmts
                        .iter()
                        .map(|(sub_id, sub_st)| {
                            analysis.stmt_accesses_in(*sub_id, sub_st, f_body.scope)
                        })
                        .collect();
                    let mut f_pure_defs: Vec<(StmtId, Stmt)> = Vec::new();
                    let mut f_pure_idx: HashSet<usize> = HashSet::new();
                    let mut sub_cands: HashSet<usize> = HashSet::new();
                    for (sub_idx, (sub_id, sub_st)) in f_body.stmts.iter().enumerate() {
                        let sub_io = &sub_ios[sub_idx];
                        if matches!(sub_st, Stmt::Let { .. } | Stmt::DivRem { .. })
                            && !sub_io.has_any_effect(RECURRENCE_FORBIDDEN_EFFECTS)
                        {
                            f_pure_defs.push((*sub_id, sub_st.clone()));
                            f_pure_idx.insert(sub_idx);
                            continue;
                        }
                        let sub_is_side = !sub_io.write_tensors.is_empty()
                            && !sub_io.has_any_effect(RECURRENCE_FORBIDDEN_EFFECTS)
                            && !sub_io.touches_may_alias(s_tid, analysis)
                            && sub_io
                                .write_tensors
                                .iter()
                                .all(|&wt| can_fission_target(wt))
                            && sub_io.read_tensors.iter().all(|&rt| {
                                hoisted_scratch_tids.contains(&rt)
                                    || !outer_io.writes_may_alias(rt, analysis)
                            })
                            && !matches!(sub_st, Stmt::For { start, end, step, carries, .. }
                                if carries.is_empty() && is_zero_unit_step(start, step) && sym_eq(end, &e1));
                        if sub_is_side {
                            let f_slice = prepend_needed_pure_defs(
                                &f_pure_defs,
                                vec![(*sub_id, sub_st.clone())],
                            );
                            let full_slice = prepend_needed_pure_defs(&inner_pure_defs, f_slice);
                            if slice_vals_are_available(
                                &full_slice,
                                &all_outer_body_defs,
                                &available_outer_defs,
                            ) {
                                sub_cands.insert(sub_idx);
                            }
                        }
                    }
                    if !sub_cands.is_empty() {
                        sub_side_indices.insert(idx, sub_cands);
                        f_pure_def_indices.insert(idx, f_pure_idx);
                        f_sub_stmt_io.insert(idx, sub_ios);
                    }
                }
            }
        }

        // Fixpoint WAW / RAW check against ALL retained writes (including same-TensorId WAW!).
        let mut retained_writes: HashSet<TensorId> = HashSet::new();
        for (idx, io) in inner_stmt_io.iter().enumerate() {
            if top_side_indices.contains(&idx) {
                continue;
            }
            if let Some(sub_cands) = sub_side_indices.get(&idx) {
                let sub_ios = &f_sub_stmt_io[&idx];
                for (sub_idx, sub_io) in sub_ios.iter().enumerate() {
                    if !sub_cands.contains(&sub_idx) {
                        retained_writes.extend(sub_io.write_tensors.iter().copied());
                    }
                }
            } else {
                retained_writes.extend(io.write_tensors.iter().copied());
            }
        }

        loop {
            let mut demoted = false;
            let to_demote: Vec<usize> = top_side_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    let io = &inner_stmt_io[idx];
                    io.write_tensors
                        .iter()
                        .any(|&wt| analysis.any_may_alias(wt, &retained_writes))
                        || io.read_tensors.iter().any(|&rt| {
                            !hoisted_scratch_tids.contains(&rt)
                                && analysis.any_may_alias(rt, &retained_writes)
                        })
                })
                .collect();
            for idx in to_demote {
                top_side_indices.remove(&idx);
                retained_writes.extend(inner_stmt_io[idx].write_tensors.iter().copied());
                demoted = true;
            }
            for (&idx, sub_cands) in sub_side_indices.iter_mut() {
                let sub_ios = &f_sub_stmt_io[&idx];
                let sub_demote: Vec<usize> = sub_cands
                    .iter()
                    .copied()
                    .filter(|&sub_idx| {
                        let io = &sub_ios[sub_idx];
                        io.write_tensors
                            .iter()
                            .any(|&wt| analysis.any_may_alias(wt, &retained_writes))
                            || io.read_tensors.iter().any(|&rt| {
                                !hoisted_scratch_tids.contains(&rt)
                                    && analysis.any_may_alias(rt, &retained_writes)
                            })
                    })
                    .collect();
                for sub_idx in sub_demote {
                    sub_cands.remove(&sub_idx);
                    retained_writes.extend(sub_ios[sub_idx].write_tensors.iter().copied());
                    demoted = true;
                }
            }
            if !demoted {
                break;
            }
        }
        sub_side_indices.retain(|_, v| !v.is_empty());

        if !top_side_indices.is_empty() || !sub_side_indices.is_empty() {
            plans.push(FissionPlan {
                outer_stmt_idx,
                if_idx,
                outer_ax,
                outer_end: outer_end.clone(),
                t_ax,
                t_end: t_end.clone(),
                e0: e0.clone(),
                prologue_stmts: prologue_stmts.clone(),
                guard_prefix_stmts,
                guard_cond,
                top_side_indices,
                sub_side_indices,
                inner_pure_def_indices,
                f_pure_def_indices,
            });
        }
    }

    plans
}

fn hoist_and_fission_program(
    program: &mut LoopProgram,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    sym_bounds: &crate::analysis::SymBoundsMap,
    id_gen: &mut IdGen,
) -> bool {
    let mut changed = false;
    let enclosing_scope = program.body.scope;
    let mut outer_idx = 0;

    while outer_idx < program.body.stmts.len() {
        let is_seq_for = matches!(
            program.body.stmts[outer_idx].1,
            Stmt::For { parallel: false, .. }
        );
        if !is_seq_for {
            outer_idx += 1;
            continue;
        }

        // ------------------------------------------------------------------
        // A1: Plan scratch-producer hoists using whole-program ProgramAnalysis.
        // ------------------------------------------------------------------
        let hoist_plans = {
            let analysis = ProgramAnalysis::new_with_bounds(program, sym_bounds.clone());
            plan_a1_hoists_for_outer_loop(&analysis, outer_idx, scratch_decl_scopes)
        };

        let mut hoisted_scratch_tids: HashSet<TensorId> = HashSet::new();
        let mut pre_stmts: Vec<(StmtId, Stmt)> = Vec::new();

        for plan in hoist_plans {
            let t_end_s = plan.t_end.simplify();
            let decl = &mut program.tensors[plan.p_tid.0 as usize];
            decl.view.extents.insert(0, t_end_s.clone());
            decl.view.strides = compute_row_major_strides(&decl.view.extents);
            scratch_decl_scopes.insert(plan.p_tid, enclosing_scope);

            let Stmt::For {
                body: ref mut outer_body,
                ..
            } = program.body.stmts[outer_idx].1
            else {
                unreachable!()
            };
            remove_local_scratch_recursive(outer_body, plan.p_tid);
            let Stmt::For {
                body: ref mut t_body,
                ..
            } = outer_body.stmts[plan.outer_stmt_idx].1
            else {
                unreachable!()
            };
            let inner_block = inner_block_mut(t_body, plan.if_idx);

            let prod_set: HashSet<usize> = plan.prod_indices.iter().copied().collect();
            let mut extracted: Vec<(StmtId, Stmt)> = Vec::with_capacity(plan.prod_indices.len());
            let mut remaining: Vec<(StmtId, Stmt)> =
                Vec::with_capacity(inner_block.stmts.len() - plan.prod_indices.len());
            for (i, pair) in inner_block.stmts.drain(..).enumerate() {
                if prod_set.contains(&i) {
                    extracted.push(pair);
                } else {
                    remaining.push(pair);
                }
            }
            inner_block.stmts = remaining;

            let prefix = PureExpr::Axis(plan.t_ax);
            for (_, s) in &mut extracted {
                prepend_index_for_tensor_in_stmt(s, plan.p_tid, &prefix);
                rewrite_tensor_extents_in_stmt(s, plan.p_tid, 1, &[]);
            }
            prepend_index_for_tensor_in_block(inner_block, plan.p_tid, &prefix);
            rewrite_tensor_extents_in_block(inner_block, plan.p_tid, 1, &[]);

            let t_new = id_gen.fresh_axis();
            let hoist_scope = id_gen.fresh_scope();
            let hoist_domain =
                id_gen.fresh_domain(&mut program.work_domains, WorkDomainKind::ControlLoop, true);
            let mut cloner = Cloner::new(id_gen, &mut program.work_domains);
            cloner.axis_map.insert(plan.t_ax, t_new);
            let cloned_body_stmts = cloner.clone_stmts(&extracted, hoist_scope);
            let hoisted_for = Stmt::For {
                domain: hoist_domain,
                axis: t_new,
                start: SymExpr::Const(0),
                end: t_end_s,
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![],
                body: Block {
                    scope: hoist_scope,
                    domain: hoist_domain,
                    params: vec![],
                    stmts: cloned_body_stmts,
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            };
            pre_stmts.push((id_gen.fresh_stmt(), hoisted_for));
            hoisted_scratch_tids.insert(plan.p_tid);
            add_local_scratch(&mut program.body, plan.p_tid);
            changed = true;
        }

        if !pre_stmts.is_empty() {
            let n_pre = pre_stmts.len();
            program
                .body
                .stmts
                .splice(outer_idx..outer_idx, pre_stmts);
            outer_idx += n_pre;
        }

        // ------------------------------------------------------------------
        // A2: Plan side-write fission on the fresh post-A1 ProgramAnalysis.
        // ------------------------------------------------------------------
        let fission_plans = {
            let analysis = ProgramAnalysis::new_with_bounds(program, sym_bounds.clone());
            plan_a2_fissions_for_outer_loop(
                &analysis,
                outer_idx,
                &hoisted_scratch_tids,
                scratch_decl_scopes,
            )
        };

        let mut post_stmts: Vec<(StmtId, Stmt)> = Vec::new();
        for plan in fission_plans {
            let Stmt::For {
                body: ref mut outer_body,
                ..
            } = program.body.stmts[outer_idx].1
            else {
                unreachable!()
            };
            let Stmt::For {
                body: ref mut t_body,
                ..
            } = outer_body.stmts[plan.outer_stmt_idx].1
            else {
                unreachable!()
            };
            let inner_block = inner_block_mut(t_body, plan.if_idx);

            let mut side_stmts: Vec<(StmtId, Stmt)> = Vec::new();
            let mut keep_inner: Vec<(StmtId, Stmt)> = Vec::with_capacity(inner_block.stmts.len());
            let mut inner_pure_defs: Vec<(StmtId, Stmt)> = Vec::new();

            for (idx, (st_id, mut st)) in inner_block.stmts.drain(..).enumerate() {
                if plan.inner_pure_def_indices.contains(&idx) {
                    inner_pure_defs.push((st_id, st.clone()));
                    keep_inner.push((st_id, st));
                    continue;
                }
                if plan.top_side_indices.contains(&idx) {
                    side_stmts.push((st_id, st));
                    continue;
                }
                if let Some(sub_cands) = plan.sub_side_indices.get(&idx) {
                    let f_pure_idx = &plan.f_pure_def_indices[&idx];
                    if let Stmt::For {
                        axis: f_ax,
                        body: ref mut f_body,
                        ..
                    } = st
                    {
                        let mut sub_side: Vec<(StmtId, Stmt)> = Vec::new();
                        let mut sub_keep: Vec<(StmtId, Stmt)> =
                            Vec::with_capacity(f_body.stmts.len());
                        let mut f_pure_defs: Vec<(StmtId, Stmt)> = Vec::new();
                        for (sub_idx, (sub_id, sub_st)) in f_body.stmts.drain(..).enumerate() {
                            if f_pure_idx.contains(&sub_idx) {
                                f_pure_defs.push((sub_id, sub_st.clone()));
                                sub_keep.push((sub_id, sub_st));
                            } else if sub_cands.contains(&sub_idx) {
                                sub_side.push((sub_id, sub_st));
                            } else {
                                sub_keep.push((sub_id, sub_st));
                            }
                        }
                        f_body.stmts = sub_keep;
                        if !sub_side.is_empty() {
                            let sub_slice = prepend_needed_pure_defs(&f_pure_defs, sub_side);
                            let wrap_ax = id_gen.fresh_axis();
                            let wrap_scope = id_gen.fresh_scope();
                            let wrap_dom = id_gen.fresh_domain(
                                &mut program.work_domains,
                                WorkDomainKind::ControlLoop,
                                true,
                            );
                            let mut cloner = Cloner::new(id_gen, &mut program.work_domains);
                            cloner.axis_map.insert(f_ax, wrap_ax);
                            let cloned_sub = cloner.clone_stmts(&sub_slice, wrap_scope);
                            let wrapped_for = Stmt::For {
                                domain: wrap_dom,
                                axis: wrap_ax,
                                start: SymExpr::Const(0),
                                end: plan.e0.clone(),
                                step: SymExpr::Const(1),
                                parallel: false,
                                carries: vec![],
                                body: Block {
                                    scope: wrap_scope,
                                    domain: wrap_dom,
                                    params: vec![],
                                    stmts: cloned_sub,
                                    yields: vec![],
                                    local_scratches: Vec::new(),
                                },
                            };
                            side_stmts.push((id_gen.fresh_stmt(), wrapped_for));
                        }
                    }
                }
                keep_inner.push((st_id, st));
            }
            inner_block.stmts = keep_inner;

            if !side_stmts.is_empty() {
                let side_stmts = prepend_needed_pure_defs(&inner_pure_defs, side_stmts);
                let new_outer_ax = id_gen.fresh_axis();
                let new_outer_scope = id_gen.fresh_scope();
                let new_outer_dom = id_gen.fresh_domain(
                    &mut program.work_domains,
                    WorkDomainKind::ControlLoop,
                    true,
                );
                let new_t_ax = id_gen.fresh_axis();
                let new_t_scope = id_gen.fresh_scope();
                let new_t_dom = id_gen.fresh_domain(
                    &mut program.work_domains,
                    WorkDomainKind::ControlLoop,
                    true,
                );

                let mut cloner = Cloner::new(id_gen, &mut program.work_domains);
                cloner.axis_map.insert(plan.outer_ax, new_outer_ax);
                cloner.axis_map.insert(plan.t_ax, new_t_ax);

                let mut outer_body_stmts =
                    cloner.clone_stmts(&plan.prologue_stmts, new_outer_scope);

                let mut t_body_stmts =
                    cloner.clone_stmts(&plan.guard_prefix_stmts, new_t_scope);
                if let Some(ref cond) = plan.guard_cond {
                    let then_scope = cloner.id_gen.fresh_scope();
                    let then_dom = cloner.id_gen.fresh_domain(
                        cloner.work_domains,
                        WorkDomainKind::StraightLine,
                        true,
                    );
                    let else_scope = cloner.id_gen.fresh_scope();
                    let else_dom = cloner.id_gen.fresh_domain(
                        cloner.work_domains,
                        WorkDomainKind::StraightLine,
                        false,
                    );
                    let cloned_cond = cloner.clone_pure(cond);
                    let cloned_side = cloner.clone_stmts(&side_stmts, then_scope);
                    let if_stmt = Stmt::If {
                        cond: cloned_cond,
                        then_block: Block {
                            scope: then_scope,
                            domain: then_dom,
                            params: vec![],
                            stmts: cloned_side,
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                        else_block: Block {
                            scope: else_scope,
                            domain: else_dom,
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                        joins: vec![],
                    };
                    t_body_stmts.push((cloner.id_gen.fresh_stmt(), if_stmt));
                } else {
                    let cloned_side = cloner.clone_stmts(&side_stmts, new_t_scope);
                    t_body_stmts.extend(cloned_side);
                }

                let t_for = Stmt::For {
                    domain: new_t_dom,
                    axis: new_t_ax,
                    start: SymExpr::Const(0),
                    end: plan.t_end.simplify(),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![],
                    body: Block {
                        scope: new_t_scope,
                        domain: new_t_dom,
                        params: vec![],
                        stmts: t_body_stmts,
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                };
                outer_body_stmts.push((cloner.id_gen.fresh_stmt(), t_for));

                let outer_for = Stmt::For {
                    domain: new_outer_dom,
                    axis: new_outer_ax,
                    start: SymExpr::Const(0),
                    end: plan.outer_end.simplify(),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![],
                    body: Block {
                        scope: new_outer_scope,
                        domain: new_outer_dom,
                        params: vec![],
                        stmts: outer_body_stmts,
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                };
                post_stmts.push((id_gen.fresh_stmt(), outer_for));
                changed = true;
            }
        }

        if !post_stmts.is_empty() {
            let n_post = post_stmts.len();
            let insert_at = outer_idx + 1;
            program
                .body
                .stmts
                .splice(insert_at..insert_at, post_stmts);
            // Immediately interchange each fissioned side-write loop's independent
            // outer axis so it runs in parallel across CTAs.
            let empty_env = OuterValEnv::default();
            for offset in 0..n_post {
                let path = vec![StmtStep::Stmt(insert_at + offset)];
                let _ = try_interchange_at_path(
                    program,
                    &path,
                    scratch_decl_scopes,
                    &empty_env,
                    sym_bounds,
                    id_gen,
                    true,
                );
            }
            outer_idx += 1 + n_post;
        } else {
            outer_idx += 1;
        }
    }

    changed
}

fn prepend_needed_pure_defs(
    pure_defs: &[(StmtId, Stmt)],
    stmts: Vec<(StmtId, Stmt)>,
) -> Vec<(StmtId, Stmt)> {
    let mut needed = HashSet::new();
    let mut axes = HashSet::new();
    let mut defs = HashSet::new();
    for (_, s) in &stmts {
        collect_stmt_uses_and_defs(s, &mut needed, &mut axes, &mut defs);
    }
    let mut selected = vec![false; pure_defs.len()];
    for i in (0..pure_defs.len()).rev() {
        let dst = match pure_defs[i].1 {
            Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } => dst,
            _ => continue,
        };
        if needed.contains(&dst) {
            selected[i] = true;
            collect_stmt_uses_and_defs(&pure_defs[i].1, &mut needed, &mut axes, &mut defs);
        }
    }
    let mut out = Vec::with_capacity(stmts.len() + pure_defs.len());
    for (i, pair) in pure_defs.iter().enumerate() {
        if selected[i] {
            out.push(pair.clone());
        }
    }
    out.extend(stmts);
    out
}

fn stmt_matches_state_axes(stmt: &Stmt, e0: &SymExpr, e1: &SymExpr) -> bool {
    match stmt {
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } if carries.is_empty() && is_zero_unit_step(start, step) && sym_eq(end, e0) => {
            body.stmts.iter().any(|(_, s)| {
                matches!(
                    s,
                    Stmt::For { start, end, step, carries, .. }
                    if carries.is_empty() && is_zero_unit_step(start, step) && sym_eq(end, e1)
                )
            })
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_matches_state_axes(s, e0, e1))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_matches_state_axes(s, e0, e1))
        }
        _ => false,
    }
}

// ============================================================================
// Pass 2: Generic Independent-Axis Loop Interchange & State-Tensor Privatization
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum StmtStep {
    Stmt(usize),
    ForBody,
    IfThen,
    IfElse,
}

struct InterchangeCommit {
    target_extents: Vec<SymExpr>,
    hoisted_axes: Vec<AxisId>,
    projected_body: Block,
    privatizable_scratches: Vec<TensorId>,
}

fn stmt_at_path<'a>(block: &'a Block, path: &[StmtStep]) -> &'a Stmt {
    let mut cur_block = block;
    let mut i = 0;
    while i < path.len() {
        let StmtStep::Stmt(idx) = path[i] else {
            unreachable!("expected Stmt step");
        };
        let stmt = &cur_block.stmts[idx].1;
        if i + 1 == path.len() {
            return stmt;
        }
        cur_block = match (stmt, path[i + 1]) {
            (Stmt::For { body, .. }, StmtStep::ForBody) => body,
            (Stmt::If { then_block, .. }, StmtStep::IfThen) => then_block,
            (Stmt::If { else_block, .. }, StmtStep::IfElse) => else_block,
            _ => unreachable!("mismatched StmtStep path"),
        };
        i += 2;
    }
    unreachable!("empty StmtStep path")
}

fn stmt_at_path_mut<'a>(block: &'a mut Block, path: &[StmtStep]) -> &'a mut Stmt {
    let mut cur_block = block;
    let mut i = 0;
    while i < path.len() {
        let StmtStep::Stmt(idx) = path[i] else {
            unreachable!("expected Stmt step");
        };
        if i + 1 == path.len() {
            return &mut cur_block.stmts[idx].1;
        }
        cur_block = match (&mut cur_block.stmts[idx].1, path[i + 1]) {
            (Stmt::For { body, .. }, StmtStep::ForBody) => body,
            (Stmt::If { then_block, .. }, StmtStep::IfThen) => then_block,
            (Stmt::If { else_block, .. }, StmtStep::IfElse) => else_block,
            _ => unreachable!("mismatched StmtStep path"),
        };
        i += 2;
    }
    unreachable!("empty StmtStep path")
}

fn apply_interchange_commit(
    program: &mut LoopProgram,
    path: &[StmtStep],
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    id_gen: &mut IdGen,
    mut commit: InterchangeCommit,
) {
    let k = commit.target_extents.len();
    let inner_hoisted_scope = id_gen.fresh_scope();
    for tid in &commit.privatizable_scratches {
        let decl = &mut program.tensors[tid.0 as usize];
        let stripped: Vec<SymExpr> = decl.view.extents.drain(0..k).collect();
        decl.view.strides = compute_row_major_strides(&decl.view.extents);
        strip_leading_indices_in_block(&mut commit.projected_body, *tid, k);
        rewrite_tensor_extents_in_block(&mut commit.projected_body, *tid, -(k as isize), &stripped);
        remove_local_scratch_recursive(&mut commit.projected_body, *tid);
        scratch_decl_scopes.insert(*tid, inner_hoisted_scope);
    }

    let stmt = stmt_at_path_mut(&mut program.body, path);
    let mut inner_stmt = stmt.clone();
    if let Stmt::For { ref mut body, .. } = inner_stmt {
        *body = commit.projected_body;
    }

    let mut wrapped = inner_stmt;
    for depth in (0..k).rev() {
        let is_innermost = depth + 1 == k;
        let loop_scope = if is_innermost {
            inner_hoisted_scope
        } else {
            id_gen.fresh_scope()
        };
        let loop_domain =
            id_gen.fresh_domain(&mut program.work_domains, WorkDomainKind::Parallel, true);
        let inner_sid = id_gen.fresh_stmt();
        let mut local_scratches = if is_innermost {
            commit.privatizable_scratches.clone()
        } else {
            Vec::new()
        };
        local_scratches.sort_unstable();
        local_scratches.dedup();
        wrapped = Stmt::For {
            domain: loop_domain,
            axis: commit.hoisted_axes[depth],
            start: SymExpr::Const(0),
            end: commit.target_extents[depth].clone(),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: loop_scope,
                domain: loop_domain,
                params: vec![],
                stmts: vec![(inner_sid, wrapped)],
                yields: vec![],
                local_scratches,
            },
        };
    }

    *stmt = wrapped;
}

fn try_interchange_at_path(
    program: &mut LoopProgram,
    path: &[StmtStep],
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    outer_env: &OuterValEnv,
    sym_bounds: &crate::analysis::SymBoundsMap,
    id_gen: &mut IdGen,
    force_eligible: bool,
) -> bool {
    let commit = {
        let analysis = ProgramAnalysis::new_with_bounds(program, sym_bounds.clone());
        let stmt = stmt_at_path(&analysis.program().body, path);
        plan_interchange_for_stmt(
            stmt,
            &analysis,
            scratch_decl_scopes,
            outer_env,
            id_gen,
            force_eligible,
        )
    };
    if let Some(commit) = commit {
        apply_interchange_commit(program, path, scratch_decl_scopes, id_gen, commit);
        true
    } else {
        false
    }
}

fn find_next_interchange_in_block(
    block: &Block,
    analysis: &ProgramAnalysis<'_>,
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
    outer_env: &OuterValEnv,
    id_gen: &mut IdGen,
    prefix: &mut Vec<StmtStep>,
) -> Option<(Vec<StmtStep>, InterchangeCommit)> {
    for (idx, (_, stmt)) in block.stmts.iter().enumerate() {
        prefix.push(StmtStep::Stmt(idx));
        if let Stmt::For {
            parallel: false,
            ref carries,
            ..
        } = stmt
        {
            if carries.is_empty() {
                if let Some(commit) = plan_interchange_for_stmt(
                    stmt,
                    analysis,
                    scratch_decl_scopes,
                    outer_env,
                    id_gen,
                    false,
                ) {
                    return Some((prefix.clone(), commit));
                }
            }
        }
        match stmt {
            Stmt::For {
                parallel: false,
                body,
                ..
            } => {
                prefix.push(StmtStep::ForBody);
                if let Some(found) = find_next_interchange_in_block(
                    body,
                    analysis,
                    scratch_decl_scopes,
                    outer_env,
                    id_gen,
                    prefix,
                ) {
                    return Some(found);
                }
                prefix.pop();
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                prefix.push(StmtStep::IfThen);
                if let Some(found) = find_next_interchange_in_block(
                    then_block,
                    analysis,
                    scratch_decl_scopes,
                    outer_env,
                    id_gen,
                    prefix,
                ) {
                    return Some(found);
                }
                prefix.pop();
                prefix.push(StmtStep::IfElse);
                if let Some(found) = find_next_interchange_in_block(
                    else_block,
                    analysis,
                    scratch_decl_scopes,
                    outer_env,
                    id_gen,
                    prefix,
                ) {
                    return Some(found);
                }
                prefix.pop();
            }
            _ => {}
        }
        prefix.pop();
    }
    None
}

fn interchange_program(
    program: &mut LoopProgram,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    outer_env: &OuterValEnv,
    sym_bounds: &crate::analysis::SymBoundsMap,
    id_gen: &mut IdGen,
) -> bool {
    let mut changed = false;
    loop {
        let next = {
            let analysis = ProgramAnalysis::new_with_bounds(program, sym_bounds.clone());
            let mut prefix = Vec::new();
            find_next_interchange_in_block(
                &analysis.program().body,
                &analysis,
                scratch_decl_scopes,
                outer_env,
                id_gen,
                &mut prefix,
            )
        };
        let Some((path, commit)) = next else {
            break;
        };
        apply_interchange_commit(program, &path, scratch_decl_scopes, id_gen, commit);
        changed = true;
    }
    changed
}

fn collect_unit_loop_extents_in_stmt(
    stmt: &Stmt,
    forbidden_axes: &HashSet<AxisId>,
    forbidden_vals: &HashSet<ValId>,
    out: &mut Vec<SymExpr>,
) {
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
            if carries.is_empty() && is_zero_unit_step(start, step) {
                let e = end.simplify();
                if e != SymExpr::Const(1)
                    && !sym_mentions_axis_or_val(&e, forbidden_axes, forbidden_vals)
                    && !out.iter().any(|x| sym_eq(x, &e))
                {
                    out.push(e);
                }
            }
            let mut next_axes = forbidden_axes.clone();
            next_axes.insert(*axis);
            for (_, s) in &body.stmts {
                collect_unit_loop_extents_in_stmt(s, &next_axes, forbidden_vals, out);
            }
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (_, s) in &then_block.stmts {
                collect_unit_loop_extents_in_stmt(s, forbidden_axes, forbidden_vals, out);
            }
            for (_, s) in &else_block.stmts {
                collect_unit_loop_extents_in_stmt(s, forbidden_axes, forbidden_vals, out);
            }
        }
        _ => {}
    }
}

fn discover_candidate_extents(
    seq_axis: AxisId,
    seq_body: &Block,
    tensors: &[TensorDecl],
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
) -> Vec<Vec<SymExpr>> {
    let mut forbidden_axes = HashSet::new();
    forbidden_axes.insert(seq_axis);
    let mut forbidden_vals = HashSet::new();
    let mut uv = HashSet::new();
    let mut ua = HashSet::new();
    for (_, s) in &seq_body.stmts {
        collect_stmt_uses_and_defs(s, &mut uv, &mut ua, &mut forbidden_vals);
    }

    let mut candidates: Vec<Vec<SymExpr>> = Vec::new();

    // Priority 1: Leading extents of any multi-dim local state scratch owned by `seq_body.scope`.
    for decl in tensors {
        if decl.role == TensorRole::Scratch
            && decl.view.extents.len() >= 2
            && scratch_decl_scopes.get(&decl.id).copied() == Some(seq_body.scope)
        {
            let e0 = decl.view.extents[0].simplify();
            let e1 = decl.view.extents[1].simplify();
            if e0 != SymExpr::Const(1)
                && e1 != SymExpr::Const(1)
                && !sym_mentions_axis_or_val(&e0, &forbidden_axes, &forbidden_vals)
                && !sym_mentions_axis_or_val(&e1, &forbidden_axes, &forbidden_vals)
            {
                candidates.push(vec![e0.clone(), e1]);
                candidates.push(vec![e0]);
            }
        }
    }

    // Priority 2: Common unit-step loop extents present in EVERY store-bearing
    // top-level statement of `seq_body`.
    let store_stmts: Vec<&Stmt> = seq_body
        .stmts
        .iter()
        .map(|(_, s)| s)
        .filter(|s| stmt_has_store(s))
        .collect();
    if !store_stmts.is_empty() {
        let mut common: Vec<SymExpr> = Vec::new();
        collect_unit_loop_extents_in_stmt(
            store_stmts[0],
            &forbidden_axes,
            &forbidden_vals,
            &mut common,
        );
        for st in &store_stmts[1..] {
            let mut other = Vec::new();
            collect_unit_loop_extents_in_stmt(st, &forbidden_axes, &forbidden_vals, &mut other);
            common.retain(|e| other.iter().any(|o| sym_eq(e, o)));
        }
        if common.len() >= 2 {
            let pair = vec![common[0].clone(), common[1].clone()];
            if !candidates.contains(&pair) {
                candidates.push(pair);
            }
        }
        for e in common {
            let single = vec![e];
            if !candidates.contains(&single) {
                candidates.push(single);
            }
        }
    }

    candidates
}

fn block_has_inner_carry_for(block: &Block) -> bool {
    for (_, s) in &block.stmts {
        match s {
            Stmt::For { carries, body, .. } => {
                if !carries.is_empty() || block_has_inner_carry_for(body) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_inner_carry_for(then_block) || block_has_inner_carry_for(else_block) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn plan_interchange_for_stmt(
    stmt: &Stmt,
    analysis: &ProgramAnalysis<'_>,
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
    outer_env: &OuterValEnv,
    id_gen: &mut IdGen,
    force_eligible: bool,
) -> Option<InterchangeCommit> {
    let tensors = &analysis.program().tensors;
    let Stmt::For {
        axis: seq_axis,
        start: ref seq_start,
        step: ref seq_step,
        parallel: false,
        ref carries,
        body: ref seq_body,
        ..
    } = *stmt
    else {
        return None;
    };
    if !carries.is_empty()
        || !is_zero_unit_step(seq_start, seq_step)
        || !block_has_store(seq_body)
    {
        return None;
    }
    let body_effects = analysis.block_accesses(seq_body).effects;
    if body_effects.intersects(INTERCHANGE_HARD_FORBIDDEN_EFFECTS) {
        return None;
    }
    let body_may_fail = body_effects.contains(EffectMask::MAY_FAIL);
    // Only interchange genuine recurrences / multi-stage carry nests (loops that
    // own a multi-dim local state scratch tensor, multi-stage carry nests that
    // single-stage Inner1dCtaCoop cannot promote, or side-write loops fissioned
    // out of a recurrence).
    let owns_local_scratch = tensors.iter().any(|t| {
        t.role == TensorRole::Scratch
            && t.view.extents.len() >= 2
            && scratch_decl_scopes.get(&t.id).copied() == Some(seq_body.scope)
    });
    let store_stmt_count = seq_body
        .stmts
        .iter()
        .filter(|(_, s)| stmt_has_store(s))
        .count();
    if !force_eligible
        && !owns_local_scratch
        && !(store_stmt_count >= 2 && block_has_inner_carry_for(seq_body))
    {
        return None;
    }

    let candidates = discover_candidate_extents(seq_axis, seq_body, tensors, scratch_decl_scopes);
    if candidates.is_empty() {
        return None;
    }

    let scope_tree = analysis.scope_tree();

    for target_extents in candidates {
        if body_may_fail && !target_extents.iter().all(|e| analysis.sym_is_positive(e)) {
            continue;
        }
        let k = target_extents.len();
        let hoisted_axes: Vec<AxisId> = (0..k).map(|_| id_gen.fresh_axis()).collect();

        let mut projected_body = seq_body.clone();
        if !project_block_onto_axes(&mut projected_body, &target_extents, &hoisted_axes, 0) {
            continue;
        }
        if body_may_fail
            && !may_fail_ops_hoisted_invariant(
                &projected_body,
                &target_extents,
                &hoisted_axes,
                analysis,
                outer_env,
            )
        {
            continue;
        }

        let Some(privatizable_scratches) = verify_projected_pointwise(
            &projected_body,
            seq_axis,
            &target_extents,
            &hoisted_axes,
            seq_body.scope,
            scope_tree,
            analysis,
            scratch_decl_scopes,
            outer_env,
        ) else {
            continue;
        };

        return Some(InterchangeCommit {
            target_extents,
            hoisted_axes,
            projected_body,
            privatizable_scratches,
        });
    }

    None
}

/// Recursively peel `For` loops matching `target_extents[depth..]` from `block`,
/// substituting their `AxisId`s with `hoisted_axes[depth..]`.
///
/// Returns `true` iff every store-bearing statement in `block` lives inside
/// matched `target_extents[depth..]` loops (no unguarded stores outside them).
fn project_block_onto_axes(
    block: &mut Block,
    target_extents: &[SymExpr],
    hoisted_axes: &[AxisId],
    depth: usize,
) -> bool {
    if depth == target_extents.len() {
        return true;
    }
    let old_stmts = std::mem::take(&mut block.stmts);
    let mut new_stmts: Vec<(StmtId, Stmt)> = Vec::with_capacity(old_stmts.len());

    for (sid, mut stmt) in old_stmts {
        if !stmt_has_store(&stmt) {
            // Pure / read-only scalar computation stays in place.
            new_stmts.push((sid, stmt));
            continue;
        }
        match stmt {
            Stmt::For {
                axis,
                ref start,
                ref end,
                ref step,
                ref carries,
                ref mut body,
                ..
            } => {
                if !carries.is_empty() {
                    return false;
                }
                if is_zero_unit_step(start, step) && sym_eq(end, &target_extents[depth]) {
                    // Match! Peel this loop and substitute `axis` -> `hoisted_axes[depth]`.
                    substitute_axis_in_block(body, axis, hoisted_axes[depth]);
                    if !project_block_onto_axes(body, target_extents, hoisted_axes, depth + 1) {
                        return false;
                    }
                    // Splice peeled body statements into `block` (fixing direct Load/Store scopes).
                    rewrite_block_scopes(body, block.scope);
                    new_stmts.extend(body.stmts.drain(..));
                } else {
                    // Non-matching sequential loop (e.g. `for entry in 0..T`, `for row in 0..M`,
                    // `for tap in 0..C-1+T`): project its body at the SAME depth.
                    if !project_block_onto_axes(body, target_extents, hoisted_axes, depth) {
                        return false;
                    }
                    new_stmts.push((sid, stmt));
                }
            }
            Stmt::If {
                ref mut then_block,
                ref mut else_block,
                ref joins,
                ..
            } => {
                if !joins.is_empty() {
                    return false;
                }
                if block_has_store(then_block)
                    && !project_block_onto_axes(then_block, target_extents, hoisted_axes, depth)
                {
                    return false;
                }
                if block_has_store(else_block)
                    && !project_block_onto_axes(else_block, target_extents, hoisted_axes, depth)
                {
                    return false;
                }
                new_stmts.push((sid, stmt));
            }
            // Any Store/Repack/Atomic/While before reaching `depth == K` fails.
            _ => return false,
        }
    }

    block.stmts = new_stmts;
    true
}

/// Returns `true` iff every potentially-failing operation (`Stmt::Check`,
/// potentially-trapping `Stmt::DivRem`, potentially-trapping shift, or
/// potentially-trapping symbolic division) in `projected_body` — together with
/// every enclosing `Stmt::If`/`Stmt::For` controlling it — is 100% invariant
/// with respect to `hoisted_axes` and any tensor written in `projected_body`.
///
/// Combined with `target_extents >= 1`, this guarantees that `h = 0` executes
/// the exact same sequence of failure predicates along `t = 0, 1, ...` as
/// time-major order, reporting the exact same first failure.
fn may_fail_ops_hoisted_invariant(
    projected_body: &Block,
    target_extents: &[SymExpr],
    hoisted_axes: &[AxisId],
    analysis: &ProgramAnalysis<'_>,
    outer_env: &OuterValEnv,
) -> bool {
    let hoisted_set: HashSet<AxisId> = hoisted_axes.iter().copied().collect();
    let written_tensors = analysis.block_accesses(projected_body).write_tensors;
    let writes_may_alias = |t: TensorId| -> bool {
        written_tensors.iter().any(|&w| analysis.may_alias(t, w))
    };
    let tensors = &analysis.program().tensors;
    let mut access_summary = AccessSummary {
        val_defs: outer_env.val_defs.clone(),
        val_dtypes: outer_env.val_dtypes.clone(),
        div_rem_defs: outer_env.div_rem_defs.clone(),
        if_join_defs: outer_env.if_join_defs.clone(),
        axis_ends: hoisted_axes
            .iter()
            .zip(target_extents.iter())
            .map(|(&ax, ext)| (ax, ext.clone()))
            .collect(),
        non_let_defs: HashSet::new(),
        inner_axes: HashSet::new(),
        loads: HashMap::new(),
        stores: HashMap::new(),
    };
    collect_access_summary(projected_body, &mut access_summary);

    fn sym_uses_hoisted(sym: &SymExpr, hoisted: &HashSet<AxisId>) -> bool {
        match sym {
            SymExpr::Axis(a) => hoisted.contains(a),
            SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => false,
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => sym_uses_hoisted(a, hoisted) || sym_uses_hoisted(b, hoisted),
        }
    }

    fn pure_is_varying(
        expr: &PureExpr,
        hoisted: &HashSet<AxisId>,
        varying: &HashSet<ValId>,
    ) -> bool {
        match expr {
            PureExpr::Axis(a) => hoisted.contains(a),
            PureExpr::Val(v) => varying.contains(v),
            PureExpr::Const(_) | PureExpr::Extent { .. } => false,
            PureExpr::Unary { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. }
            | PureExpr::RoundTo { arg, .. } => pure_is_varying(arg, hoisted, varying),
            PureExpr::Binary { lhs, rhs, .. } => {
                pure_is_varying(lhs, hoisted, varying) || pure_is_varying(rhs, hoisted, varying)
            }
            PureExpr::Fma { a, b, c, .. } => {
                pure_is_varying(a, hoisted, varying)
                    || pure_is_varying(b, hoisted, varying)
                    || pure_is_varying(c, hoisted, varying)
            }
            PureExpr::Math { args, .. } => {
                args.iter().any(|a| pure_is_varying(a, hoisted, varying))
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                pure_is_varying(cond, hoisted, varying)
                    || pure_is_varying(then_val, hoisted, varying)
                    || pure_is_varying(else_val, hoisted, varying)
            }
        }
    }

    fn rv_is_varying(
        rv: &RegionValue,
        hoisted: &HashSet<AxisId>,
        varying: &HashSet<ValId>,
    ) -> bool {
        match rv {
            RegionValue::Scalar(e, _) => pure_is_varying(e, hoisted, varying),
            RegionValue::Tensor(_) => false,
            RegionValue::Tuple(items) => {
                items.iter().any(|it| rv_is_varying(it, hoisted, varying))
            }
        }
    }

    // 1. Fixed-point taint propagation: collect every `ValId` that transitively
    //    depends on `hoisted_axes`, any written tensor, or hoisted-varying control.
    fn collect_varying_block(
        block: &Block,
        in_varying_ctrl: bool,
        hoisted: &HashSet<AxisId>,
        writes_may_alias: &impl Fn(TensorId) -> bool,
        varying: &mut HashSet<ValId>,
    ) -> bool {
        let mut changed = false;
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    if in_varying_ctrl || pure_is_varying(expr, hoisted, varying) {
                        changed |= varying.insert(*dst);
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    if in_varying_ctrl
                        || pure_is_varying(lhs, hoisted, varying)
                        || pure_is_varying(rhs, hoisted, varying)
                    {
                        changed |= varying.insert(*dst);
                    }
                }
                Stmt::Load {
                    dst,
                    tensor,
                    indices,
                    ..
                } => {
                    if in_varying_ctrl
                        || writes_may_alias(*tensor)
                        || indices.iter().any(|e| pure_is_varying(e, hoisted, varying))
                    {
                        changed |= varying.insert(*dst);
                    }
                }
                Stmt::For {
                    start,
                    end,
                    step,
                    carries,
                    body,
                    ..
                } => {
                    let ctrl = in_varying_ctrl
                        || sym_uses_hoisted(start, hoisted)
                        || sym_uses_hoisted(end, hoisted)
                        || sym_uses_hoisted(step, hoisted);
                    for (v, _, init, _) in carries {
                        if ctrl || pure_is_varying(init, hoisted, varying) {
                            changed |= varying.insert(*v);
                        }
                    }
                    changed |= collect_varying_block(body, ctrl, hoisted, writes_may_alias, varying);
                    for ((v, _, _, _), y) in carries.iter().zip(body.yields.iter()) {
                        if rv_is_varying(y, hoisted, varying) {
                            changed |= varying.insert(*v);
                        }
                    }
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    let ctrl = in_varying_ctrl || pure_is_varying(cond, hoisted, varying);
                    changed |=
                        collect_varying_block(then_block, ctrl, hoisted, writes_may_alias, varying);
                    changed |=
                        collect_varying_block(else_block, ctrl, hoisted, writes_may_alias, varying);
                    for (rp, tv, ev) in joins {
                        if let RegionParam::Scalar(v, _) = rp {
                            if ctrl
                                || rv_is_varying(tv, hoisted, varying)
                                || rv_is_varying(ev, hoisted, varying)
                            {
                                changed |= varying.insert(*v);
                            }
                        }
                    }
                }
                Stmt::While {
                    carries,
                    cond_block,
                    body,
                    ..
                } => {
                    for (v, _, _, _) in carries {
                        changed |= varying.insert(*v);
                    }
                    changed |=
                        collect_varying_block(cond_block, true, hoisted, writes_may_alias, varying);
                    changed |= collect_varying_block(body, true, hoisted, writes_may_alias, varying);
                }
                _ => {}
            }
        }
        changed
    }

    let mut varying: HashSet<ValId> = HashSet::new();
    while collect_varying_block(
        projected_body,
        false,
        &hoisted_set,
        &writes_may_alias,
        &mut varying,
    ) {}

    // 2. Seed a local `RangeEnv` with the freshly-minted `hoisted_axes` ranges so
    //    `eval_pure_range` knows e.g. `channel >= 0` (never `i32::MIN`) in `causal_short_conv`.
    let mut range_env = analysis.range_env().clone();
    for (&ax, ext) in hoisted_axes.iter().zip(target_extents.iter()) {
        range_env.axis_unit_ends.insert(ax, ext.simplify());
        if let Some(re) = range_env.eval_sym_range(ext) {
            if let Some(hi) = re.hi.checked_sub(1) {
                if hi >= 0 {
                    range_env.axis_ranges.insert(ax, IntRange { lo: 0, hi });
                }
            }
        }
    }

    // 3. Check every potentially-failing op and its enclosing control.
    fn check_pure_shifts(
        expr: &PureExpr,
        in_varying_ctrl: bool,
        hoisted: &HashSet<AxisId>,
        varying: &HashSet<ValId>,
        range_env: &RangeEnv,
    ) -> bool {
        match expr {
            PureExpr::Binary {
                op: PureBinaryOp::Shl | PureBinaryOp::Shr,
                lhs,
                rhs,
                dtype,
            } => {
                let bw: Option<i128> = match dtype {
                    DType::I32 | DType::U32 => Some(32),
                    DType::U64 => Some(64),
                    _ => None,
                };
                let proven_safe = !shift_may_fail(rhs, *dtype)
                    || bw.is_some_and(|w| {
                        range_env
                            .eval_pure_range(rhs)
                            .is_some_and(|r| r.lo >= 0 && r.hi < w)
                    });
                if !proven_safe && (in_varying_ctrl || pure_is_varying(rhs, hoisted, varying)) {
                    return false;
                }
                check_pure_shifts(lhs, in_varying_ctrl, hoisted, varying, range_env)
                    && check_pure_shifts(rhs, in_varying_ctrl, hoisted, varying, range_env)
            }
            PureExpr::Unary { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. }
            | PureExpr::RoundTo { arg, .. } => {
                check_pure_shifts(arg, in_varying_ctrl, hoisted, varying, range_env)
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                check_pure_shifts(lhs, in_varying_ctrl, hoisted, varying, range_env)
                    && check_pure_shifts(rhs, in_varying_ctrl, hoisted, varying, range_env)
            }
            PureExpr::Fma { a, b, c, .. } => {
                check_pure_shifts(a, in_varying_ctrl, hoisted, varying, range_env)
                    && check_pure_shifts(b, in_varying_ctrl, hoisted, varying, range_env)
                    && check_pure_shifts(c, in_varying_ctrl, hoisted, varying, range_env)
            }
            PureExpr::Math { args, .. } => args
                .iter()
                .all(|a| check_pure_shifts(a, in_varying_ctrl, hoisted, varying, range_env)),
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                check_pure_shifts(cond, in_varying_ctrl, hoisted, varying, range_env)
                    && check_pure_shifts(then_val, in_varying_ctrl, hoisted, varying, range_env)
                    && check_pure_shifts(else_val, in_varying_ctrl, hoisted, varying, range_env)
            }
            PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {
                true
            }
        }
    }

    fn check_rv_shifts(
        rv: &RegionValue,
        in_varying_ctrl: bool,
        hoisted: &HashSet<AxisId>,
        varying: &HashSet<ValId>,
        range_env: &RangeEnv,
    ) -> bool {
        match rv {
            RegionValue::Scalar(e, _) => {
                check_pure_shifts(e, in_varying_ctrl, hoisted, varying, range_env)
            }
            RegionValue::Tensor(_) => true,
            RegionValue::Tuple(items) => items
                .iter()
                .all(|it| check_rv_shifts(it, in_varying_ctrl, hoisted, varying, range_env)),
        }
    }

    fn check_sym_divs(
        sym: &SymExpr,
        in_varying_ctrl: bool,
        hoisted: &HashSet<AxisId>,
        range_env: &RangeEnv,
    ) -> bool {
        match sym {
            SymExpr::FloorDiv(a, denom) | SymExpr::CeilDiv(a, denom) => {
                let proven_safe = !sym_divisor_may_fail(denom)
                    || range_env.eval_sym_range(denom).is_some_and(|r| r.lo >= 1);
                if !proven_safe && (in_varying_ctrl || sym_uses_hoisted(denom, hoisted)) {
                    return false;
                }
                check_sym_divs(a, in_varying_ctrl, hoisted, range_env)
                    && check_sym_divs(denom, in_varying_ctrl, hoisted, range_env)
            }
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                check_sym_divs(a, in_varying_ctrl, hoisted, range_env)
                    && check_sym_divs(b, in_varying_ctrl, hoisted, range_env)
            }
            SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {
                true
            }
        }
    }

    fn check_cond_symbolically_true(
        cond: &PureExpr,
        summary: &AccessSummary,
        outer_env: &OuterValEnv,
        tensors: &[TensorDecl],
        range_env: &RangeEnv,
    ) -> bool {
        let resolved = resolve_let(cond, &summary.val_defs);
        let PureExpr::Binary { op, lhs, rhs, .. } = resolved else {
            return false;
        };
        match op {
            PureBinaryOp::Ge if is_zero_int_const(rhs, &summary.val_defs) => {
                if pure_is_nonneg(
                    lhs,
                    &summary.val_defs,
                    &summary.div_rem_defs,
                    &summary.if_join_defs,
                    &summary.val_dtypes,
                    &outer_env.nonneg_vals,
                    &summary.axis_ends,
                    tensors,
                    Some(range_env),
                    0,
                ) {
                    return true;
                }
                // Dynamic `i32` index sums/products (e.g. `NV * W + key_head * W + column`)
                // cannot overflow signed `i32` when structurally proven `< dim_ext` for a
                // declared tensor extent `dim_ext` (every tensor extent fits in `i32`).
                let mut terms = Vec::new();
                let mut min_add_cap = None;
                let mut saw_non_int_add = false;
                flatten_add_terms_with_cap(
                    lhs,
                    &summary.val_defs,
                    &mut terms,
                    &mut min_add_cap,
                    &mut saw_non_int_add,
                    0,
                );
                if saw_non_int_add || terms.is_empty() {
                    return false;
                }
                let cap = min_add_cap.unwrap_or(i32::MAX as u128);
                tensors.iter().any(|decl| {
                    decl.view.extents.iter().any(|dim_ext| {
                        let resolved_ext = resolve_sym_extent(dim_ext, tensors, 0).simplify();
                        if let SymExpr::Const(c) = resolved_ext {
                            if c < 0 || (c as u128) > cap {
                                return false;
                            }
                        }
                        terms_bounded_by_dim_extent_impl(
                            &terms,
                            dim_ext,
                            &summary.val_defs,
                            &summary.div_rem_defs,
                            &summary.if_join_defs,
                            &summary.val_dtypes,
                            &outer_env.nonneg_vals,
                            &summary.axis_ends,
                            tensors,
                            true,
                        )
                    })
                })
            }
            PureBinaryOp::Lt => {
                let PureExpr::Extent { tensor, axis } = resolve_let(rhs, &summary.val_defs) else {
                    return false;
                };
                let Some(dim_ext) = tensors
                    .get(tensor.0 as usize)
                    .and_then(|d| d.view.extents.get(*axis))
                else {
                    return false;
                };
                let mut terms = Vec::new();
                let mut min_add_cap = None;
                let mut saw_non_int_add = false;
                flatten_add_terms_with_cap(
                    lhs,
                    &summary.val_defs,
                    &mut terms,
                    &mut min_add_cap,
                    &mut saw_non_int_add,
                    0,
                );
                if saw_non_int_add || terms.is_empty() {
                    return false;
                }
                if let (Some(cap), SymExpr::Const(ext_c)) =
                    (min_add_cap, resolve_sym_extent(dim_ext, tensors, 0).simplify())
                {
                    if ext_c < 0 || (ext_c as u128) > cap {
                        return false;
                    }
                }
                terms_bounded_by_dim_extent_impl(
                    &terms,
                    dim_ext,
                    &summary.val_defs,
                    &summary.div_rem_defs,
                    &summary.if_join_defs,
                    &summary.val_dtypes,
                    &outer_env.nonneg_vals,
                    &summary.axis_ends,
                    tensors,
                    true,
                )
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_block(
        block: &Block,
        in_varying_ctrl: bool,
        hoisted: &HashSet<AxisId>,
        varying: &HashSet<ValId>,
        range_env: &mut RangeEnv,
        summary: &AccessSummary,
        outer_env: &OuterValEnv,
        tensors: &[TensorDecl],
    ) -> bool {
        for (_, stmt) in &block.stmts {
            range_env.record_stmt_defs(stmt);
            match stmt {
                Stmt::Let { expr, .. } => {
                    if !check_pure_shifts(expr, in_varying_ctrl, hoisted, varying, range_env) {
                        return false;
                    }
                }
                Stmt::Check { cond, .. } => {
                    if !check_pure_shifts(cond, in_varying_ctrl, hoisted, varying, range_env) {
                        return false;
                    }
                    let proven_safe = range_env.eval_pure_bool(cond) == Some(true)
                        || check_cond_symbolically_true(cond, summary, outer_env, tensors, range_env);
                    if !proven_safe && (in_varying_ctrl || pure_is_varying(cond, hoisted, varying)) {
                        return false;
                    }
                }
                Stmt::DivRem {
                    lhs, rhs, dtype, ..
                } => {
                    if !check_pure_shifts(lhs, in_varying_ctrl, hoisted, varying, range_env)
                        || !check_pure_shifts(rhs, in_varying_ctrl, hoisted, varying, range_env)
                    {
                        return false;
                    }
                    let proven_safe = !divrem_may_fail(rhs, *dtype)
                        || range_env.eval_pure_range(rhs).is_some_and(|r| r.lo >= 1);
                    if !proven_safe {
                        if in_varying_ctrl || pure_is_varying(rhs, hoisted, varying) {
                            return false;
                        }
                        if *dtype == DType::I32 {
                            let rhs_not_neg1 = range_env
                                .eval_pure_range(rhs)
                                .is_some_and(|r| r.lo >= 0 || r.hi <= -2);
                            let lhs_not_min = range_env
                                .eval_pure_range(lhs)
                                .is_some_and(|r| r.lo > i128::from(i32::MIN));
                            if !rhs_not_neg1
                                && !lhs_not_min
                                && pure_is_varying(lhs, hoisted, varying)
                            {
                                return false;
                            }
                        }
                    }
                }
                Stmt::Load { indices, .. } => {
                    if !indices
                        .iter()
                        .all(|e| check_pure_shifts(e, in_varying_ctrl, hoisted, varying, range_env))
                    {
                        return false;
                    }
                }
                Stmt::Store { indices, value, .. } => {
                    if !indices
                        .iter()
                        .all(|e| check_pure_shifts(e, in_varying_ctrl, hoisted, varying, range_env))
                        || !check_pure_shifts(value, in_varying_ctrl, hoisted, varying, range_env)
                    {
                        return false;
                    }
                }
                Stmt::For {
                    start,
                    end,
                    step,
                    carries,
                    body,
                    ..
                } => {
                    if !check_sym_divs(start, in_varying_ctrl, hoisted, range_env)
                        || !check_sym_divs(end, in_varying_ctrl, hoisted, range_env)
                        || !check_sym_divs(step, in_varying_ctrl, hoisted, range_env)
                    {
                        return false;
                    }
                    for (_, _, init, _) in carries {
                        if !check_pure_shifts(init, in_varying_ctrl, hoisted, varying, range_env) {
                            return false;
                        }
                    }
                    let ctrl = in_varying_ctrl
                        || sym_uses_hoisted(start, hoisted)
                        || sym_uses_hoisted(end, hoisted)
                        || sym_uses_hoisted(step, hoisted);
                    if !check_block(
                        body,
                        ctrl,
                        hoisted,
                        varying,
                        range_env,
                        summary,
                        outer_env,
                        tensors,
                    ) {
                        return false;
                    }
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    if !check_pure_shifts(cond, in_varying_ctrl, hoisted, varying, range_env) {
                        return false;
                    }
                    let ctrl = in_varying_ctrl || pure_is_varying(cond, hoisted, varying);
                    if !check_block(
                        then_block,
                        ctrl,
                        hoisted,
                        varying,
                        range_env,
                        summary,
                        outer_env,
                        tensors,
                    ) || !check_block(
                        else_block,
                        ctrl,
                        hoisted,
                        varying,
                        range_env,
                        summary,
                        outer_env,
                        tensors,
                    ) {
                        return false;
                    }
                    for (_, tv, ev) in joins {
                        if !check_rv_shifts(tv, ctrl, hoisted, varying, range_env)
                            || !check_rv_shifts(ev, ctrl, hoisted, varying, range_env)
                        {
                            return false;
                        }
                    }
                    range_env.record_if_joins(joins);
                }
                Stmt::While { .. } => return false,
                Stmt::Return { value } => {
                    if !check_rv_shifts(value, in_varying_ctrl, hoisted, varying, range_env) {
                        return false;
                    }
                }
                Stmt::Repack { .. } | Stmt::Atomic { .. } => {}
            }
        }
        block
            .yields
            .iter()
            .all(|y| check_rv_shifts(y, in_varying_ctrl, hoisted, varying, range_env))
    }

    check_block(
        projected_body,
        false,
        &hoisted_set,
        &varying,
        &mut range_env,
        &access_summary,
        outer_env,
        tensors,
    )
}

// ============================================================================
// Pointwise Soundness Verification for Projected Body
// ============================================================================

struct AccessSummary {
    val_defs: HashMap<ValId, PureExpr>,
    val_dtypes: HashMap<ValId, DType>,
    div_rem_defs: HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: HashMap<ValId, (PureExpr, PureExpr)>,
    axis_ends: HashMap<AxisId, SymExpr>,
    non_let_defs: HashSet<ValId>,
    inner_axes: HashSet<AxisId>,
    loads: HashMap<TensorId, Vec<Vec<PureExpr>>>,
    stores: HashMap<TensorId, Vec<Vec<PureExpr>>>,
}

fn collect_access_summary(block: &Block, out: &mut AccessSummary) {
    for (_, s) in &block.stmts {
        match s {
            Stmt::Let { dst, dtype, expr } => {
                out.val_defs.insert(*dst, expr.clone());
                out.val_dtypes.insert(*dst, *dtype);
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
                ..
            } => {
                out.non_let_defs.insert(*dst);
                out.val_dtypes.insert(*dst, *dtype);
                out.div_rem_defs
                    .insert(*dst, (lhs.clone(), rhs.clone(), *is_rem));
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                dtype,
                ..
            } => {
                out.non_let_defs.insert(*dst);
                out.val_dtypes.insert(*dst, *dtype);
                out.loads.entry(*tensor).or_default().push(indices.clone());
            }
            Stmt::Store {
                tensor, indices, ..
            } => {
                out.stores.entry(*tensor).or_default().push(indices.clone());
            }
            Stmt::For {
                axis,
                end,
                carries,
                body,
                ..
            } => {
                out.inner_axes.insert(*axis);
                out.axis_ends.insert(*axis, end.clone());
                for (v, dt, _, _) in carries {
                    out.non_let_defs.insert(*v);
                    out.val_dtypes.insert(*v, *dt);
                }
                collect_access_summary(body, out);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (rp, then_rv, else_rv) in joins {
                    if let RegionParam::Scalar(v, dt) = rp {
                        out.non_let_defs.insert(*v);
                        out.val_dtypes.insert(*v, *dt);
                        if let (RegionValue::Scalar(t_e, _), RegionValue::Scalar(e_e, _)) =
                            (then_rv, else_rv)
                        {
                            out.if_join_defs.insert(*v, (t_e.clone(), e_e.clone()));
                        }
                    }
                }
                collect_access_summary(then_block, out);
                collect_access_summary(else_block, out);
            }
            Stmt::While {
                carries,
                cond_block,
                body,
                ..
            } => {
                for (v, dt, _, _) in carries {
                    out.non_let_defs.insert(*v);
                    out.val_dtypes.insert(*v, *dt);
                }
                collect_access_summary(cond_block, out);
                collect_access_summary(body, out);
            }
            _ => {}
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AxisShift {
    Zero,
    Add(PureExpr),
    Sub(PureExpr),
}

fn is_zero_int_const(expr: &PureExpr, defs: &HashMap<ValId, PureExpr>) -> bool {
    matches!(
        resolve_let(expr, defs),
        PureExpr::Const(ReferenceScalar::I32(0) | ReferenceScalar::U32(0) | ReferenceScalar::U64(0))
    )
}

fn expr_is_loop_invariant(
    expr: &PureExpr,
    varying_axes: &HashSet<AxisId>,
    non_let_defs: &HashSet<ValId>,
    defs: &HashMap<ValId, PureExpr>,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    match resolve_let(expr, defs) {
        PureExpr::Axis(a) => !varying_axes.contains(a),
        PureExpr::Val(v) => !non_let_defs.contains(v),
        PureExpr::Const(_) | PureExpr::Extent { .. } => true,
        PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Unary { arg, .. } => {
            expr_is_loop_invariant(arg, varying_axes, non_let_defs, defs, depth + 1)
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_is_loop_invariant(lhs, varying_axes, non_let_defs, defs, depth + 1)
                && expr_is_loop_invariant(rhs, varying_axes, non_let_defs, defs, depth + 1)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_is_loop_invariant(a, varying_axes, non_let_defs, defs, depth + 1)
                && expr_is_loop_invariant(b, varying_axes, non_let_defs, defs, depth + 1)
                && expr_is_loop_invariant(c, varying_axes, non_let_defs, defs, depth + 1)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .all(|a| expr_is_loop_invariant(a, varying_axes, non_let_defs, defs, depth + 1)),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_is_loop_invariant(cond, varying_axes, non_let_defs, defs, depth + 1)
                && expr_is_loop_invariant(then_val, varying_axes, non_let_defs, defs, depth + 1)
                && expr_is_loop_invariant(else_val, varying_axes, non_let_defs, defs, depth + 1)
        }
    }
}

/// Extract the exact shift of `expr` relative to `ax`:
/// `ax`, `ax - inv`, or `ax + inv` (e.g. `row - publish`).
/// When `require_seq_invariant` is `true` (mutated tensor with loads — RAW/WAR
/// possible across `seq_axis`), `inv` must be invariant across `seq_axis`,
/// `hoisted_axes`, all inner axes, and all `non_let_defs`.
/// When `require_seq_invariant` is `false` (write-only tensor, no loads), `inv`
/// only needs to be invariant across `hoisted_axes` so `ax -> ax +/- inv` is
/// bijective in `ax`.
fn extract_axis_shift(
    expr: &PureExpr,
    ax: AxisId,
    hoisted_axes: &[AxisId],
    varying_axes: &HashSet<AxisId>,
    non_let_defs: &HashSet<ValId>,
    require_seq_invariant: bool,
    defs: &HashMap<ValId, PureExpr>,
) -> Option<AxisShift> {
    let inv_ok = |e: &PureExpr| -> bool {
        if require_seq_invariant {
            expr_is_loop_invariant(e, varying_axes, non_let_defs, defs, 0)
        } else {
            let hoisted_set: HashSet<AxisId> = hoisted_axes.iter().copied().collect();
            let empty_defs = HashSet::new();
            expr_is_loop_invariant(e, &hoisted_set, &empty_defs, defs, 0)
        }
    };
    if is_direct_axis(expr, ax, defs) {
        return Some(AxisShift::Zero);
    }
    if let PureExpr::Binary { op, lhs, rhs, .. } = resolve_let(expr, defs) {
        match op {
            PureBinaryOp::Sub => {
                if is_direct_axis(lhs, ax, defs) && inv_ok(rhs) {
                    if is_zero_int_const(rhs, defs) {
                        Some(AxisShift::Zero)
                    } else {
                        Some(AxisShift::Sub(resolve_let(rhs, defs).clone()))
                    }
                } else {
                    None
                }
            }
            PureBinaryOp::Add => {
                if is_direct_axis(lhs, ax, defs) && inv_ok(rhs) {
                    if is_zero_int_const(rhs, defs) {
                        Some(AxisShift::Zero)
                    } else {
                        Some(AxisShift::Add(resolve_let(rhs, defs).clone()))
                    }
                } else if is_direct_axis(rhs, ax, defs) && inv_ok(lhs) {
                    if is_zero_int_const(lhs, defs) {
                        Some(AxisShift::Zero)
                    } else {
                        Some(AxisShift::Add(resolve_let(lhs, defs).clone()))
                    }
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        None
    }
}

fn is_direct_axis(expr: &PureExpr, ax: AxisId, defs: &HashMap<ValId, PureExpr>) -> bool {
    matches!(resolve_let(expr, defs), PureExpr::Axis(a) if *a == ax)
}

/// Flatten `a + b + c` through `val_defs` into additive terms.
fn flatten_add_terms<'a>(
    expr: &'a PureExpr,
    defs: &'a HashMap<ValId, PureExpr>,
    out: &mut Vec<&'a PureExpr>,
    depth: usize,
) {
    if depth > 16 {
        out.push(expr);
        return;
    }
    let e = resolve_let(expr, defs);
    if let PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs,
        rhs,
        ..
    } = e
    {
        flatten_add_terms(lhs, defs, out, depth + 1);
        flatten_add_terms(rhs, defs, out, depth + 1);
    } else {
        out.push(e);
    }
}

fn pure_matches_sym(
    expr: &PureExpr,
    sym: &SymExpr,
    defs: &HashMap<ValId, PureExpr>,
    tensors: &[TensorDecl],
) -> bool {
    let e = resolve_let(expr, defs);
    let rs = resolve_sym_extent(sym, tensors, 0).simplify();
    match (e, &rs) {
        (PureExpr::Extent { tensor: t1, axis: a1 }, s2) => {
            let s1 = resolve_sym_extent(
                &SymExpr::Extent {
                    tensor: *t1,
                    axis: *a1,
                },
                tensors,
                0,
            )
            .simplify();
            sym_eq(&s1, s2)
        }
        (PureExpr::Const(ReferenceScalar::I32(c1)), SymExpr::Const(c2)) => i64::from(*c1) == *c2,
        (PureExpr::Const(ReferenceScalar::U32(c1)), SymExpr::Const(c2)) => i64::from(*c1) == *c2,
        (PureExpr::Const(ReferenceScalar::U64(c1)), SymExpr::Const(c2)) => {
            *c2 >= 0 && *c1 == *c2 as u64
        }
        (
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs,
                rhs,
                ..
            },
            SymExpr::Mul(s1, s2),
        ) => {
            (pure_matches_sym(lhs, s1, defs, tensors) && pure_matches_sym(rhs, s2, defs, tensors))
                || (pure_matches_sym(lhs, s2, defs, tensors)
                    && pure_matches_sym(rhs, s1, defs, tensors))
        }
        _ => false,
    }
}

/// Check if `expr` is `ax0 * E1 + ax1` (packed 2D pointwise coordinate in `[0, E0 * E1)`).
fn is_packed_2d_coord(
    expr: &PureExpr,
    ax0: AxisId,
    ax1: AxisId,
    e1: &SymExpr,
    defs: &HashMap<ValId, PureExpr>,
    tensors: &[TensorDecl],
) -> bool {
    let mut terms = Vec::new();
    flatten_add_terms(expr, defs, &mut terms, 0);
    if terms.len() != 2 {
        return false;
    }
    let is_ax0_mul_e1 = |t: &PureExpr| -> bool {
        if let PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } = resolve_let(t, defs)
        {
            (is_direct_axis(lhs, ax0, defs) && pure_matches_sym(rhs, e1, defs, tensors))
                || (is_direct_axis(rhs, ax0, defs) && pure_matches_sym(lhs, e1, defs, tensors))
        } else {
            false
        }
    };
    (is_ax0_mul_e1(terms[0]) && is_direct_axis(terms[1], ax1, defs))
        || (is_ax0_mul_e1(terms[1]) && is_direct_axis(terms[0], ax1, defs))
}

/// Flatten `a + b + c` through `val_defs` into additive terms, also tracking
/// the narrowest integer upper bound (`i32::MAX`, `u32::MAX`, `u64::MAX`) among
/// all flattened `Add` nodes so constant sums cannot silently wrap modulo 2^32.
fn flatten_add_terms_with_cap<'a>(
    expr: &'a PureExpr,
    defs: &'a HashMap<ValId, PureExpr>,
    out: &mut Vec<&'a PureExpr>,
    min_add_cap: &mut Option<u128>,
    saw_non_int_add: &mut bool,
    depth: usize,
) {
    if depth > 16 {
        out.push(expr);
        return;
    }
    let e = resolve_let(expr, defs);
    if let PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs,
        rhs,
        dtype,
    } = e
    {
        if let Some(c) = int_dtype_cap(*dtype) {
            *min_add_cap = Some(match *min_add_cap {
                Some(prev) => prev.min(c),
                None => c,
            });
        } else {
            *saw_non_int_add = true;
        }
        flatten_add_terms_with_cap(lhs, defs, out, min_add_cap, saw_non_int_add, depth + 1);
        flatten_add_terms_with_cap(rhs, defs, out, min_add_cap, saw_non_int_add, depth + 1);
    } else {
        out.push(e);
    }
}

/// Check if `expr` is `E0 * E1 + nonneg_rest` (strictly `>= E0 * E1`, hence disjoint
/// from packed 2D coordinates in `[0, E0 * E1)`). Handles both symbolic `E0 * E1`
/// products and constant-folded offsets (e.g. `4096` or `6144` when `E0 = 32, E1 = 128`).
#[cfg(test)]
fn is_offset_past_packed_2d(
    expr: &PureExpr,
    e0: &SymExpr,
    e1: &SymExpr,
    defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: &HashMap<ValId, (PureExpr, PureExpr)>,
    val_dtypes: &HashMap<ValId, DType>,
    nonneg_vals: &HashSet<ValId>,
    tensors: &[TensorDecl],
) -> bool {
    is_offset_past_packed_2d_with_bounds(
        expr,
        e0,
        e1,
        defs,
        div_rem_defs,
        if_join_defs,
        val_dtypes,
        nonneg_vals,
        tensors,
        &HashMap::new(),
        None,
    )
}

fn flatten_sym_add_terms(expr: &SymExpr, tensors: &[TensorDecl], out: &mut Vec<SymExpr>, depth: usize) {
    if depth > 16 {
        out.push(expr.clone());
        return;
    }
    let resolved = resolve_sym_extent(expr, tensors, 0).simplify();
    match resolved {
        SymExpr::Add(a, b) => {
            flatten_sym_add_terms(&a, tensors, out, depth + 1);
            flatten_sym_add_terms(&b, tensors, out, depth + 1);
        }
        SymExpr::Mul(a, b) => match (a.as_ref(), b.as_ref()) {
            (SymExpr::Const(k), x) | (x, SymExpr::Const(k)) if (2..=8).contains(k) => {
                for _ in 0..*k {
                    flatten_sym_add_terms(x, tensors, out, depth + 1);
                }
            }
            _ => out.push(SymExpr::Mul(a, b)),
        },
        other => out.push(other),
    }
}

/// Prove that the sum of non-negative `terms` is symbolically bounded by
/// `dim_extent` (the physical extent of the indexed tensor dimension), which
/// rules out fixed-width integer wraparound even for dynamic symbolic extents.
#[allow(clippy::too_many_arguments)]
fn terms_bounded_by_dim_extent(
    terms: &[&PureExpr],
    dim_extent: &SymExpr,
    defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: &HashMap<ValId, (PureExpr, PureExpr)>,
    val_dtypes: &HashMap<ValId, DType>,
    nonneg_vals: &HashSet<ValId>,
    axis_ends: &HashMap<AxisId, SymExpr>,
    tensors: &[TensorDecl],
) -> bool {
    terms_bounded_by_dim_extent_impl(
        terms,
        dim_extent,
        defs,
        div_rem_defs,
        if_join_defs,
        val_dtypes,
        nonneg_vals,
        axis_ends,
        tensors,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn terms_bounded_by_dim_extent_impl(
    terms: &[&PureExpr],
    dim_extent: &SymExpr,
    defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: &HashMap<ValId, (PureExpr, PureExpr)>,
    val_dtypes: &HashMap<ValId, DType>,
    nonneg_vals: &HashSet<ValId>,
    axis_ends: &HashMap<AxisId, SymExpr>,
    tensors: &[TensorDecl],
    require_strict: bool,
) -> bool {
    let mut ext_terms = Vec::new();
    flatten_sym_add_terms(dim_extent, tensors, &mut ext_terms, 0);
    let mut ext_used = vec![false; ext_terms.len()];

    let mut term_used = vec![false; terms.len()];
    let mut needed: Vec<SymExpr> = Vec::new();
    let mut has_strict_bound = false;

    // First, pair `(a * S, b)` where `a < M` and `b < S` => `a * S + b < M * S`.
    for i in 0..terms.len() {
        if term_used[i] {
            continue;
        }
        let rt = resolve_let(terms[i], defs);
        if let PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } = rt
        {
            let pair_info = if let (Some(m_ub), Some(s_sym)) = (
                pure_sym_strict_upper_bound(
                    lhs,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    0,
                ),
                pure_to_sym_resolved(rhs, defs, div_rem_defs, tensors, 0),
            ) {
                Some((m_ub, s_sym))
            } else if let (Some(m_ub), Some(s_sym)) = (
                pure_sym_strict_upper_bound(
                    rhs,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    0,
                ),
                pure_to_sym_resolved(lhs, defs, div_rem_defs, tensors, 0),
            ) {
                Some((m_ub, s_sym))
            } else {
                None
            };
            if let Some((m_ub, s_sym)) = pair_info {
                if let Some(j) = (0..terms.len()).find(|&j| {
                    j != i
                        && !term_used[j]
                        && pure_sym_strict_upper_bound(
                            terms[j],
                            defs,
                            div_rem_defs,
                            if_join_defs,
                            val_dtypes,
                            nonneg_vals,
                            axis_ends,
                            tensors,
                            0,
                        )
                        .is_some_and(|b_ub| sym_eq_comm_mul(&b_ub, &s_sym, tensors))
                }) {
                    term_used[i] = true;
                    term_used[j] = true;
                    has_strict_bound = true;
                    needed.push(SymExpr::Mul(Box::new(m_ub), Box::new(s_sym)).simplify());
                }
            }
        }
    }

    // Classify remaining single terms.
    for (i, t) in terms.iter().enumerate() {
        if term_used[i] {
            continue;
        }
        let rt = resolve_let(t, defs);
        if matches!(
            rt,
            PureExpr::Const(
                ReferenceScalar::I32(0) | ReferenceScalar::U32(0) | ReferenceScalar::U64(0)
            )
        ) {
            continue;
        }
        if let Some(ub) = pure_sym_strict_upper_bound(
            rt,
            defs,
            div_rem_defs,
            if_join_defs,
            val_dtypes,
            nonneg_vals,
            axis_ends,
            tensors,
            0,
        ) {
            if matches!(ub, SymExpr::Const(1)) {
                // `0 <= expr < 1` => `expr == 0`.
                continue;
            }
            has_strict_bound = true;
            needed.push(ub);
            continue;
        }
        if let Some(s) = pure_to_sym_resolved(rt, defs, div_rem_defs, tensors, 0) {
            needed.push(s);
            continue;
        }
        return false;
    }

    if require_strict && !has_strict_bound {
        return false;
    }
    for n in &needed {
        let Some(pos) = ext_terms
            .iter()
            .enumerate()
            .position(|(k, e)| !ext_used[k] && sym_eq_comm_mul(n, e, tensors))
        else {
            return false;
        };
        ext_used[pos] = true;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn is_offset_past_packed_2d_with_bounds(
    expr: &PureExpr,
    e0: &SymExpr,
    e1: &SymExpr,
    defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: &HashMap<ValId, (PureExpr, PureExpr)>,
    val_dtypes: &HashMap<ValId, DType>,
    nonneg_vals: &HashSet<ValId>,
    tensors: &[TensorDecl],
    axis_ends: &HashMap<AxisId, SymExpr>,
    dim_extent: Option<&SymExpr>,
) -> bool {
    let e0_r = resolve_sym_extent(e0, tensors, 0).simplify();
    let e1_r = resolve_sym_extent(e1, tensors, 0).simplify();
    let const_prod: Option<u128> = match SymExpr::Mul(Box::new(e0_r), Box::new(e1_r)).simplify() {
        SymExpr::Const(p) if p >= 0 => Some(p as u128),
        _ => None,
    };

    let mut terms = Vec::new();
    let mut min_add_cap: Option<u128> = None;
    let mut saw_non_int_add = false;
    flatten_add_terms_with_cap(
        expr,
        defs,
        &mut terms,
        &mut min_add_cap,
        &mut saw_non_int_add,
        0,
    );
    if saw_non_int_add {
        return false;
    }
    let terms_dim_bounded = dim_extent.is_some_and(|ext| {
        if let (Some(cap), SymExpr::Const(ext_c)) =
            (min_add_cap, resolve_sym_extent(ext, tensors, 0).simplify())
        {
            if ext_c < 0 || (ext_c as u128) > cap {
                return false;
            }
        }
        terms_bounded_by_dim_extent(
            &terms,
            ext,
            defs,
            div_rem_defs,
            if_join_defs,
            val_dtypes,
            nonneg_vals,
            axis_ends,
            tensors,
        )
    });
    let mut e0_e1_count: u128 = 0;
    let mut const_sum: u128 = 0;
    let mut max_dynamic_sum: u128 = 0;
    for t in &terms {
        let rt = resolve_let(t, defs);
        if let PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            dtype,
        } = rt
        {
            if (pure_matches_sym(lhs, e0, defs, tensors)
                && pure_matches_sym(rhs, e1, defs, tensors))
                || (pure_matches_sym(lhs, e1, defs, tensors)
                    && pure_matches_sym(rhs, e0, defs, tensors))
            {
                // Verify the `Mul` op's own integer width cannot wrap `E0 * E1`
                // (e.g. bare `65536u32 * 65536u32 == 0u32` has no enclosing `Add`).
                let Some(mul_cap) = int_dtype_cap(*dtype) else {
                    return false;
                };
                match const_prod {
                    Some(p) if p <= mul_cap => {}
                    Some(_) => return false,
                    None if mul_cap <= u128::from(u32::MAX) => {
                        let dim_ok = dim_extent.is_some_and(|ext| {
                            terms_bounded_by_dim_extent(
                                &terms,
                                ext,
                                defs,
                                div_rem_defs,
                                if_join_defs,
                                val_dtypes,
                                nonneg_vals,
                                axis_ends,
                                tensors,
                            )
                        });
                        if !dim_ok {
                            return false;
                        }
                    }
                    None => {}
                }
                let Some(next) = e0_e1_count.checked_add(1) else {
                    return false;
                };
                e0_e1_count = next;
                continue;
            }
        }
        match rt {
            PureExpr::Const(ReferenceScalar::I32(c)) if *c >= 0 => {
                let Some(next) = const_sum.checked_add(*c as u128) else {
                    return false;
                };
                const_sum = next;
                continue;
            }
            PureExpr::Const(ReferenceScalar::U32(c)) => {
                let Some(next) = const_sum.checked_add(u128::from(*c)) else {
                    return false;
                };
                const_sum = next;
                continue;
            }
            PureExpr::Const(ReferenceScalar::U64(c)) => {
                let Some(next) = const_sum.checked_add(u128::from(*c)) else {
                    return false;
                };
                const_sum = next;
                continue;
            }
            _ => {}
        }
        // Remaining terms must be structurally proven non-negative (extents,
        // non-negative consts, axes, Nat CallDimension vals, unsigned vals, or
        // non-negative DivRem/If-join/Select/Add/Mul).
        // Unknown or signed `ValId`s are rejected so `4096 + signed(-1)` cannot alias `4095`.
        if !terms_dim_bounded
            && !pure_is_nonneg(
                rt,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                None,
                0,
            )
        {
            return false;
        }
        // When any enclosing `Add` has a finite integer width (`min_add_cap`), every
        // dynamic addend must ALSO have a proven upper bound so runtime values like
        // `4096u32 + p` (`p = 0xfffff000u32`) cannot wrap to `0` and alias packed indices.
        if min_add_cap.is_some() {
            if let Some(ub) = pure_nonneg_upper_bound(
                rt,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                0,
            ) {
                let Some(next) = max_dynamic_sum.checked_add(ub) else {
                    return false;
                };
                max_dynamic_sum = next;
            } else {
                let dim_ok = dim_extent.is_some_and(|ext| {
                    terms_bounded_by_dim_extent(
                        &terms,
                        ext,
                        defs,
                        div_rem_defs,
                        if_join_defs,
                        val_dtypes,
                        nonneg_vals,
                        axis_ends,
                        tensors,
                    )
                });
                if !dim_ok {
                    return false;
                }
            }
        }
    }
    // Reject constant + dynamic + repeated-product sums that can overflow/wrap the
    // integer width of any enclosing `Add` (e.g. `4096u32 + 0xfffff000u32 == 0u32`
    // or `(32768u32 * 65536u32) + (32768u32 * 65536u32) == 0u32`).
    if let Some(cap) = min_add_cap {
        let Some(total_addends) = const_sum.checked_add(max_dynamic_sum) else {
            return false;
        };
        if total_addends > cap {
            return false;
        }
        if e0_e1_count > 0 && (total_addends > 0 || e0_e1_count > 1) {
            if let Some(p) = const_prod {
                let Some(prod_total) = e0_e1_count.checked_mul(p) else {
                    return false;
                };
                if total_addends
                    .checked_add(prod_total)
                    .is_none_or(|tot| tot > cap)
                {
                    return false;
                }
            } else if e0_e1_count > 1 || cap <= u128::from(u32::MAX) {
                let dim_ok = dim_extent.is_some_and(|ext| {
                    terms_bounded_by_dim_extent(
                        &terms,
                        ext,
                        defs,
                        div_rem_defs,
                        if_join_defs,
                        val_dtypes,
                        nonneg_vals,
                        axis_ends,
                        tensors,
                    )
                });
                if !dim_ok {
                    return false;
                }
            }
        }
    }
    e0_e1_count > 0 || const_prod.is_some_and(|p| const_sum >= p)
}

fn verify_projected_pointwise(
    projected: &Block,
    seq_axis: AxisId,
    target_extents: &[SymExpr],
    hoisted_axes: &[AxisId],
    seq_body_scope: ControlScopeId,
    scope_tree: &ScopeTree,
    analysis: &ProgramAnalysis<'_>,
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
    outer_env: &OuterValEnv,
) -> Option<Vec<TensorId>> {
    let tensors = &analysis.program().tensors;
    let mut summary = AccessSummary {
        val_defs: outer_env.val_defs.clone(),
        val_dtypes: outer_env.val_dtypes.clone(),
        div_rem_defs: outer_env.div_rem_defs.clone(),
        if_join_defs: outer_env.if_join_defs.clone(),
        axis_ends: hoisted_axes
            .iter()
            .zip(target_extents.iter())
            .map(|(&ax, ext)| (ax, ext.clone()))
            .collect(),
        non_let_defs: HashSet::new(),
        inner_axes: HashSet::new(),
        loads: HashMap::new(),
        stores: HashMap::new(),
    };
    collect_access_summary(projected, &mut summary);

    let mut varying_axes: HashSet<AxisId> = summary.inner_axes.clone();
    varying_axes.insert(seq_axis);
    varying_axes.extend(hoisted_axes.iter().copied());

    let k = hoisted_axes.len();
    let mut privatizable = Vec::new();

    for (&tid, stores) in &summary.stores {
        let decl = tensors.get(tid.0 as usize)?;
        // Soundness: if any OTHER `TensorId` sharing `tid`'s `StorageId` is
        // also loaded or stored in `projected`, pointwise index verification on
        // `tid` alone cannot rule out cross-view RAW/WAR/WAW hazards (different
        // views can have different byte offsets, strides, or transposes).
        if summary
            .loads
            .keys()
            .chain(summary.stores.keys())
            .any(|&other| other != tid && analysis.may_alias(tid, other))
        {
            return None;
        }
        let loads = summary.loads.get(&tid).map(|v| v.as_slice()).unwrap_or(&[]);

        // Case 1: Local scratch owned by `seq_body_scope` (or inside it) whose
        // leading `K` dims match `target_extents[0..K]` and every load/store has
        // leading indices `[hoisted_axes[0], ..., hoisted_axes[K-1], ...]`.
        if decl.role == TensorRole::Scratch
            && !analysis.has_distinct_alias(tid)
            && scratch_decl_scopes
                .get(&tid)
                .is_some_and(|&sc| scope_tree.is_inside(sc, seq_body_scope))
        {
            if decl.view.extents.len() >= k
                && (0..k).all(|d| sym_eq(&decl.view.extents[d], &target_extents[d]))
                && stores.iter().chain(loads.iter()).all(|idxs| {
                    idxs.len() >= k
                        && (0..k).all(|d| is_direct_axis(&idxs[d], hoisted_axes[d], &summary.val_defs))
                })
            {
                privatizable.push(tid);
                continue;
            }
            // Otherwise a scratch owned strictly inside the innermost projected loop
            // (already iteration-private) doesn't need privatization, wait — if its
            // decl scope is `seq_body_scope` itself and it's NOT pointwise, reject!
            if scratch_decl_scopes.get(&tid).copied() == Some(seq_body_scope) {
                return None;
            }
            continue;
        }

        // Case 2: External tensor — check that all stores (and non-disjoint loads)
        // are strictly pointwise in `hoisted_axes`.
        let rank = stores.first()?.len();
        if rank == 0
            || stores.iter().any(|ix| ix.len() != rank)
            || loads.iter().any(|ix| ix.len() != rank)
        {
            return None;
        }

        // Option 2a: Separate dedicated dimensions `d_0, ..., d_{K-1}` for each hoisted axis.
        // Every load AND store of a mutated tensor along hoisted axis `ax` must share the
        // EXACT same shift (dependence distance == 0 along `ax`).
        let require_seq_invariant = !loads.is_empty();
        let mut separate_ok = true;
        let mut matched_dims: Vec<usize> = Vec::with_capacity(k);
        for &ax in hoisted_axes {
            let found_dim = (0..rank).find(|&d| {
                if matched_dims.contains(&d) {
                    return false;
                }
                let mut expected_shift: Option<AxisShift> = None;
                stores.iter().chain(loads.iter()).all(|ix| {
                    let Some(shift) = extract_axis_shift(
                        &ix[d],
                        ax,
                        hoisted_axes,
                        &varying_axes,
                        &summary.non_let_defs,
                        require_seq_invariant,
                        &summary.val_defs,
                    ) else {
                        return false;
                    };
                    match &expected_shift {
                        None => {
                            expected_shift = Some(shift);
                            true
                        }
                        Some(prev) => *prev == shift,
                    }
                })
            });
            if let Some(d) = found_dim {
                matched_dims.push(d);
            } else {
                separate_ok = false;
                break;
            }
        }
        if separate_ok {
            continue;
        }

        // Option 2b (for K == 2): Packed 2D coordinate `ax0 * E1 + ax1` on a single dim `d`,
        // where every load on dim `d` is either the exact same packed coordinate OR
        // provably offset past `E0 * E1` (disjoint read-only slice, e.g. `tape`).
        if k == 2 {
            let packed_ok = (0..rank).any(|d| {
                let stores_packed = stores.iter().all(|ix| {
                    is_packed_2d_coord(
                        &ix[d],
                        hoisted_axes[0],
                        hoisted_axes[1],
                        &target_extents[1],
                        &summary.val_defs,
                        tensors,
                    )
                });
                if !stores_packed {
                    return false;
                }
                loads.iter().all(|ix| {
                    is_packed_2d_coord(
                        &ix[d],
                        hoisted_axes[0],
                        hoisted_axes[1],
                        &target_extents[1],
                        &summary.val_defs,
                        tensors,
                    ) || is_offset_past_packed_2d_with_bounds(
                        &ix[d],
                        &target_extents[0],
                        &target_extents[1],
                        &summary.val_defs,
                        &summary.div_rem_defs,
                        &summary.if_join_defs,
                        &summary.val_dtypes,
                        &outer_env.nonneg_vals,
                        tensors,
                        &summary.axis_ends,
                        decl.view.extents.get(d),
                    )
                })
            });
            if packed_ok {
                continue;
            }
        }

        return None;
    }

    Some(privatizable)
}

#[cfg(test)]
mod as61_tests {
    use super::*;
    use crate::interp::{eval_program, InterpArg, InterpTensor};
    use crate::{
        LoopProgram, PhysicalView, RegionParam, RegionValue, SlabBacking, StorageAccess, StorageId,
        WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::registry;
    use seismic_lang::types::DType;

    #[test]
    fn as61_slab_tensor_read_before_l_time_rejects_fission_and_preserves_values() {
        // Outer loop `for o in 0..2`:
        //   1. `out[o] = slab[0]`  (reads slab BEFORE `L_time`!)
        //   2. `L_time`: `for t in 0..2`:
        //        - updates 2D scratch `S[e0, e1]` (`e0 in 0..2`, `e1 in 0..2`)
        //        - side-writes `slab[0] = 7.0`
        // Correct result: `out = [0.0, 7.0]`. If fission hoisted `slab[0] = 7.0`
        // out of `L_time` (or after `o`), `out` would be `[0.0, 0.0]` or `[7.0, 7.0]`.
        let f32_repr = registry::dense(DType::F32);
        let slab_tid = TensorId(0);
        let out_tid = TensorId(1);
        let s_tid = TensorId(2);

        let slab_view = PhysicalView {
            storage: StorageId(0),
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(1)],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: Some(SlabBacking {
                table_storage: StorageId(10),
                page_bytes: SymExpr::Const(4),
                writable: true,
            }),
        };

        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Tensor(slab_tid), RegionParam::Tensor(out_tid)],
            tensors: vec![
                TensorDecl {
                    id: slab_tid,
                    view: slab_view,
                    role: TensorRole::Output,
                },
                TensorDecl {
                    id: out_tid,
                    view: PhysicalView {
                        storage: StorageId(1),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(2)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                    role: TensorRole::Output,
                },
                TensorDecl {
                    id: s_tid,
                    view: PhysicalView {
                        storage: StorageId(2),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(2), SymExpr::Const(2)],
                        strides: vec![SymExpr::Const(2), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                    role: TensorRole::Scratch,
                },
            ],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(4),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: Vec::new(),
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: Vec::new(),
                            stmts: vec![
                                // Snapshot `slab[0]` BEFORE `L_time`
                                (
                                    StmtId(1),
                                    Stmt::Load {
                                        scope: ControlScopeId(1),
                                        dst: ValId(0),
                                        tensor: slab_tid,
                                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                        dtype: DType::F32,
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(2),
                                    Stmt::Store {
                                        scope: ControlScopeId(1),
                                        tensor: out_tid,
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        value: PureExpr::Val(ValId(0)),
                                    },
                                ),
                                // `L_time`
                                (
                                    StmtId(3),
                                    Stmt::For {
                                        domain: WorkDomainId(2),
                                        axis: AxisId(1),
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(2),
                                        step: SymExpr::Const(1),
                                        parallel: false,
                                        carries: Vec::new(),
                                        body: Block {
                                            scope: ControlScopeId(2),
                                            domain: WorkDomainId(2),
                                            params: Vec::new(),
                                            stmts: vec![
                                                (
                                                    StmtId(4),
                                                    Stmt::Store {
                                                        scope: ControlScopeId(2),
                                                        tensor: slab_tid,
                                                        indices: vec![PureExpr::Const(
                                                            ReferenceScalar::I32(0),
                                                        )],
                                                        value: PureExpr::Const(
                                                            ReferenceScalar::F32(7.0f32.to_bits()),
                                                        ),
                                                    },
                                                ),
                                                (
                                                    StmtId(5),
                                                    Stmt::For {
                                                        domain: WorkDomainId(3),
                                                        axis: AxisId(2),
                                                        start: SymExpr::Const(0),
                                                        end: SymExpr::Const(2),
                                                        step: SymExpr::Const(1),
                                                        parallel: true,
                                                        carries: Vec::new(),
                                                        body: Block {
                                                            scope: ControlScopeId(3),
                                                            domain: WorkDomainId(3),
                                                            params: Vec::new(),
                                                            stmts: vec![(
                                                                StmtId(6),
                                                                Stmt::For {
                                                                    domain: WorkDomainId(4),
                                                                    axis: AxisId(3),
                                                                    start: SymExpr::Const(0),
                                                                    end: SymExpr::Const(2),
                                                                    step: SymExpr::Const(1),
                                                                    parallel: true,
                                                                    carries: Vec::new(),
                                                                    body: Block {
                                                                        scope: ControlScopeId(4),
                                                                        domain: WorkDomainId(4),
                                                                        params: Vec::new(),
                                                                        stmts: vec![
                                                                            (
                                                                                StmtId(7),
                                                                                Stmt::Load {
                                                                                    scope: ControlScopeId(4),
                                                                                    dst: ValId(1),
                                                                                    tensor: s_tid,
                                                                                    indices: vec![
                                                                                        PureExpr::Axis(AxisId(2)),
                                                                                        PureExpr::Axis(AxisId(3)),
                                                                                    ],
                                                                                    dtype: DType::F32,
                                                                                    component: None,
                                                                                },
                                                                            ),
                                                                            (
                                                                                StmtId(8),
                                                                                Stmt::Store {
                                                                                    scope: ControlScopeId(4),
                                                                                    tensor: s_tid,
                                                                                    indices: vec![
                                                                                        PureExpr::Axis(AxisId(2)),
                                                                                        PureExpr::Axis(AxisId(3)),
                                                                                    ],
                                                                                    value: PureExpr::Val(ValId(1)),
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
                                                    },
                                                ),
                                            ],
                                            yields: Vec::new(),
                                                                        local_scratches: Vec::new(),
                                        },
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
            result: RegionValue::Tensor(out_tid),
            use_edges: Vec::new(),
            admit: AdmitContract::Standard,
        };

        let mut scratch_decl_scopes = HashMap::from([(s_tid, ControlScopeId(1))]);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "AS-61: slab tensor read before L_time must NOT be fissioned out of L_time"
        );

        let outcome = eval_program(
            &prog,
            &[
                InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
                InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
            ],
        );
        let out_vals: Vec<f32> = outcome.tensors[out_tid.0 as usize]
            .data
            .iter()
            .map(|s| match s {
                ReferenceScalar::F32(bits) => f32::from_bits(*bits),
                other => panic!("unexpected scalar {other:?}"),
            })
            .collect();
        assert_eq!(
            out_vals,
            vec![0.0, 7.0],
            "AS-61: outer iterations must observe [0.0, 7.0] from slab"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// AS-67 witness: `4096 + signed_val(-1)` must be rejected by `is_offset_past_packed_2d`,
    /// whereas `4096 + unsigned_val` and `4096 + (axis % 4)` remain accepted.
    #[test]
    fn as67_is_offset_past_packed_2d_rejects_signed_val() {
        let e0 = SymExpr::Const(32);
        let e1 = SymExpr::Const(128);
        let defs = HashMap::new();
        let mut div_rem_defs = HashMap::new();
        let if_join_defs = HashMap::new();
        let mut val_dtypes = HashMap::new();
        let nonneg_vals = HashSet::new();

        let v_signed = ValId(1);
        val_dtypes.insert(v_signed, DType::I32);

        let v_unknown = ValId(2);

        let v_unsigned = ValId(3);
        val_dtypes.insert(v_unsigned, DType::U32);

        let v_rem = ValId(4);
        val_dtypes.insert(v_rem, DType::I32);
        div_rem_defs.insert(
            v_rem,
            (
                PureExpr::Axis(AxisId(0)),
                PureExpr::Const(ReferenceScalar::I32(4)),
                true,
            ),
        );

        let make_sum = |v: ValId| PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::I32(4096))),
            rhs: Box::new(PureExpr::Val(v)),
            dtype: DType::I32,
        };

        assert!(
            !is_offset_past_packed_2d(
                &make_sum(v_signed),
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "AS-67: 4096 + signed I32 ValId must be rejected"
        );
        assert!(
            !is_offset_past_packed_2d(
                &make_sum(v_unknown),
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "AS-67: 4096 + unknown ValId must be rejected"
        );
        assert!(
            !is_offset_past_packed_2d(
                &make_sum(v_unsigned),
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "AS-67r: 4096 + unbounded u32 ValId in i32 can wrap and must be rejected"
        );
        let u32_dynamic_wrap = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(4096))),
            rhs: Box::new(PureExpr::Val(v_unsigned)),
            dtype: DType::U32,
        };
        assert!(
            !is_offset_past_packed_2d(
                &u32_dynamic_wrap,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "AS-67r: 4096u32 + dynamic u32 p (e.g. p = 0xfffff000u32) wraps to 0 and must be rejected"
        );
        let u64_widened_dynamic = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(4096))),
            rhs: Box::new(PureExpr::Cast {
                arg: Box::new(PureExpr::Val(v_unsigned)),
                from: DType::U32,
                to: DType::U64,
            }),
            dtype: DType::U64,
        };
        assert!(
            is_offset_past_packed_2d(
                &u64_widened_dynamic,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "AS-67r: 4096u64 + u64(p: u32) cannot wrap u64 and is accepted"
        );
        assert!(
            is_offset_past_packed_2d(
                &make_sum(v_rem),
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "4096 + (axis % 4) has proven upper bound 4099 <= i32::MAX and is accepted"
        );
    }

    /// AS-67r witness: integer wraparound (`4096u32 + 0xfffff000u32 == 0u32`,
    /// `4096i32 + 0x7ffff000i32`, `4096u64 + u64::MAX`) must be rejected by
    /// `is_offset_past_packed_2d`, while non-wrapping `4096u32 + 128u32` is accepted.
    #[test]
    fn as67r_is_offset_past_packed_2d_rejects_u32_i32_u64_wraparound() {
        let e0 = SymExpr::Const(32);
        let e1 = SymExpr::Const(128);
        let defs = HashMap::new();
        let div_rem_defs = HashMap::new();
        let if_join_defs = HashMap::new();
        let val_dtypes = HashMap::new();
        let nonneg_vals = HashSet::new();

        let u32_wrap = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(4096))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(0xffff_f000))),
            dtype: DType::U32,
        };
        assert!(
            !is_offset_past_packed_2d(
                &u32_wrap,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "AS-67r: 4096u32 + 0xfffff000u32 wraps to 0u32 and must be rejected"
        );

        let i32_wrap = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::I32(4096))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0x7fff_f000))),
            dtype: DType::I32,
        };
        assert!(
            !is_offset_past_packed_2d(
                &i32_wrap,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "AS-67r: 4096i32 + 0x7ffff000i32 overflows i32 and must be rejected"
        );

        let u64_wrap = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(4096))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(u64::MAX))),
            dtype: DType::U64,
        };
        assert!(
            !is_offset_past_packed_2d(
                &u64_wrap,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "AS-67r: 4096u64 + u64::MAX wraps u64 and must be rejected"
        );

        let u32_safe = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(4096))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(128))),
            dtype: DType::U32,
        };
        assert!(
            is_offset_past_packed_2d(
                &u32_safe,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "4096u32 + 128u32 does not wrap and is >= 4096"
        );
    }

    /// mk5fjk #4 witness: repeated `E0 * E1` product terms in a fixed-width `u32`
    /// sum (`p = 32768 * 65536 = 2^31; p + p == 0 (mod 2^32)`) must track exact
    /// multiplicity and reject wraparound, while non-wrapping sums remain accepted.
    #[test]
    fn mk5fjk_4_repeated_e0_e1_product_u32_wraparound_rejected() {
        let e0 = SymExpr::Const(32768);
        let e1 = SymExpr::Const(65536);
        let defs = HashMap::new();
        let div_rem_defs = HashMap::new();
        let if_join_defs = HashMap::new();
        let val_dtypes = HashMap::new();
        let nonneg_vals = HashSet::new();

        let prod = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(32768))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(65536))),
            dtype: DType::U32,
        };
        let wrapped_double = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(prod.clone()),
            rhs: Box::new(prod),
            dtype: DType::U32,
        };
        assert!(
            !is_offset_past_packed_2d(
                &wrapped_double,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "mk5fjk #4: (32768u32 * 65536u32) + (32768u32 * 65536u32) wraps to 0 and must be rejected"
        );

        let small_e0 = SymExpr::Const(64);
        let small_e1 = SymExpr::Const(64);
        let small_prod = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(64))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(64))),
            dtype: DType::U32,
        };
        let safe_double = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(small_prod.clone()),
            rhs: Box::new(small_prod),
            dtype: DType::U32,
        };
        assert!(
            is_offset_past_packed_2d(
                &safe_double,
                &small_e0,
                &small_e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "non-wrapping repeated product 4096u32 + 4096u32 <= u32::MAX must remain accepted"
        );
    }

    /// mxepya #5 witness: bare `E0 * E1` product (no enclosing `Add`) must still
    /// check the `Mul` op's own integer width so `65536u32 * 65536u32 == 0u32`
    /// is rejected, while `65536u64 * 65536u64` remains accepted.
    #[test]
    fn mxepya_5_bare_e0_e1_mul_width_wraparound_rejected() {
        let e0 = SymExpr::Const(65536);
        let e1 = SymExpr::Const(65536);
        let defs = HashMap::new();
        let div_rem_defs = HashMap::new();
        let if_join_defs = HashMap::new();
        let val_dtypes = HashMap::new();
        let nonneg_vals = HashSet::new();

        let bare_u32_overflow = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(65536))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(65536))),
            dtype: DType::U32,
        };
        assert!(
            !is_offset_past_packed_2d(
                &bare_u32_overflow,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "mxepya #5: bare 65536u32 * 65536u32 wraps to 0u32 and must be rejected"
        );

        let bare_u64_safe = PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(65536))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(65536))),
            dtype: DType::U64,
        };
        assert!(
            is_offset_past_packed_2d(
                &bare_u64_safe,
                &e0,
                &e1,
                &defs,
                &div_rem_defs,
                &if_join_defs,
                &val_dtypes,
                &nonneg_vals,
                &[],
            ),
            "mxepya #5: bare 65536u64 * 65536u64 fits in u64 and remains accepted"
        );
    }

    /// Helper that builds a 2-iteration sequential recurrence owning a 2x2
    /// state scratch `S` and an inner time loop `L_time` containing a
    /// side-write to `view_write` (plus an optional `extra_stmt` such as
    /// `Stmt::Check` or `Stmt::DivRem`).
    ///
    /// When `alias_read_and_write` is `true`, `view_read` and `view_write` are
    /// distinct `TensorId`s backed by the SAME `StorageId`.
    fn build_recurrence_witness(
        alias_read_and_write: bool,
        extra_stmt: Option<Stmt>,
    ) -> (crate::LoopProgram, HashMap<TensorId, ControlScopeId>) {
        use crate::{LoopProgram, PhysicalView, StorageAccess, StorageId};
        use seismic_lang::registry;

        let make_view = |storage: u32, extents: Vec<i64>| PhysicalView {
            storage: StorageId(storage),
            repr: registry::dense(DType::F32),
            decoded_dtype: DType::F32,
            extents: extents.iter().map(|&e| SymExpr::Const(e)).collect(),
            strides: compute_row_major_strides(
                &extents
                    .iter()
                    .map(|&e| SymExpr::Const(e))
                    .collect::<Vec<_>>(),
            ),
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        };

        let view_read = TensorId(0);
        let view_write = TensorId(1);
        let out_tid = TensorId(2);
        let s_tid = TensorId(3);
        let denom_val = ValId(0);

        let write_storage = if alias_read_and_write { 10 } else { 11 };
        let tensors = vec![
            TensorDecl {
                id: view_read,
                view: make_view(10, vec![1]),
                role: TensorRole::InOut,
            },
            TensorDecl {
                id: view_write,
                view: make_view(write_storage, vec![1]),
                role: TensorRole::InOut,
            },
            TensorDecl {
                id: out_tid,
                view: make_view(12, vec![2]),
                role: TensorRole::Output,
            },
            TensorDecl {
                id: s_tid,
                view: make_view(13, vec![2, 2]),
                role: TensorRole::Scratch,
            },
        ];

        let mut inner_stmts = vec![(
            StmtId(4),
            Stmt::Store {
                scope: ControlScopeId(2),
                tensor: view_write,
                indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                value: PureExpr::Const(ReferenceScalar::F32(7.0f32.to_bits())),
            },
        )];
        if let Some(extra) = extra_stmt {
            inner_stmts.push((StmtId(9), extra));
        }
        inner_stmts.push((
            StmtId(5),
            Stmt::For {
                domain: WorkDomainId(3),
                axis: AxisId(2),
                start: SymExpr::Const(0),
                end: SymExpr::Const(2),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    scope: ControlScopeId(3),
                    domain: WorkDomainId(3),
                    params: Vec::new(),
                    stmts: vec![(
                        StmtId(6),
                        Stmt::For {
                            domain: WorkDomainId(4),
                            axis: AxisId(3),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(2),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: Vec::new(),
                            body: Block {
                                scope: ControlScopeId(4),
                                domain: WorkDomainId(4),
                                params: Vec::new(),
                                stmts: vec![
                                    (
                                        StmtId(7),
                                        Stmt::Load {
                                            scope: ControlScopeId(4),
                                            dst: ValId(2),
                                            tensor: s_tid,
                                            indices: vec![
                                                PureExpr::Axis(AxisId(2)),
                                                PureExpr::Axis(AxisId(3)),
                                            ],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(8),
                                        Stmt::Store {
                                            scope: ControlScopeId(4),
                                            tensor: s_tid,
                                            indices: vec![
                                                PureExpr::Axis(AxisId(2)),
                                                PureExpr::Axis(AxisId(3)),
                                            ],
                                            value: PureExpr::Val(ValId(2)),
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
            },
        ));

        let prog = LoopProgram {
            source_hash: 0,
            params: vec![
                RegionParam::Scalar(denom_val, DType::I32),
                RegionParam::Tensor(view_read),
                RegionParam::Tensor(view_write),
                RegionParam::Tensor(out_tid),
            ],
            tensors,
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: crate::WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::ControlLoop,
                    has_observable_side_effect: true,
                    status: crate::WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::ControlLoop,
                    has_observable_side_effect: true,
                    status: crate::WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: crate::WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(4),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: crate::WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: Vec::new(),
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: Vec::new(),
                            stmts: vec![
                                (
                                    StmtId(1),
                                    Stmt::Load {
                                        scope: ControlScopeId(1),
                                        dst: ValId(1),
                                        tensor: view_read,
                                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                        dtype: DType::F32,
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(2),
                                    Stmt::Store {
                                        scope: ControlScopeId(1),
                                        tensor: out_tid,
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        value: PureExpr::Val(ValId(1)),
                                    },
                                ),
                                (
                                    StmtId(3),
                                    Stmt::For {
                                        domain: WorkDomainId(2),
                                        axis: AxisId(1),
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(1),
                                        step: SymExpr::Const(1),
                                        parallel: false,
                                        carries: Vec::new(),
                                        body: Block {
                                            scope: ControlScopeId(2),
                                            domain: WorkDomainId(2),
                                            params: Vec::new(),
                                            stmts: inner_stmts,
                                            yields: Vec::new(),
                                            local_scratches: Vec::new(),
                                        },
                                    },
                                ),
                            ],
                            yields: Vec::new(),
                            local_scratches: vec![s_tid],
                        },
                    },
                )],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(out_tid),
            use_edges: Vec::new(),
            admit: AdmitContract::Standard,
        };
        let scratch_decl_scopes = HashMap::from([(s_tid, ControlScopeId(1))]);
        (prog, scratch_decl_scopes)
    }

    #[test]
    fn fissions_when_views_are_disjoint_and_effects_are_total() {
        let (mut prog, mut scratch_decl_scopes) = build_recurrence_witness(false, None);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            changed,
            "control witness: disjoint views with total effects should trigger side-write fission"
        );
    }

    #[test]
    fn rejects_fission_across_aliased_views_sharing_storage() {
        let (mut prog, mut scratch_decl_scopes) = build_recurrence_witness(true, None);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "must reject fission when distinct TensorIds share a StorageId across read/write"
        );
    }

    #[test]
    fn rejects_reordering_check_across_observable_stores() {
        let check = Stmt::Check {
            cond: PureExpr::Const(ReferenceScalar::Bool(false)),
            code: 42,
        };
        let (mut prog, mut scratch_decl_scopes) = build_recurrence_witness(false, Some(check));
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "must reject hoisting/fission/interchange when Stmt::Check (MayFail) is present"
        );
    }

    #[test]
    fn rejects_reordering_trapping_divrem_across_observable_stores() {
        let dyn_div = Stmt::DivRem {
            dst: ValId(99),
            is_rem: false,
            lhs: PureExpr::Const(ReferenceScalar::I32(10)),
            rhs: PureExpr::Val(ValId(0)),
            dtype: DType::I32,
        };
        let (mut prog, mut scratch_decl_scopes) = build_recurrence_witness(false, Some(dyn_div));
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "must reject hoisting/fission/interchange when dynamic integer Stmt::DivRem (MayFail) is present"
        );
    }

    #[test]
    fn rejects_same_output_waw_fission_before_retained_state_write() {
        use crate::{
            eval_program, InterpArg, InterpTensor, PhysicalView, StorageAccess, StorageId,
            WorkDomainStatus,
        };
        use seismic_lang::registry;
        // `out[0] = 1.0` before a retained state loop that writes `out[0] = 2.0`:
        // fissioning `out[0] = 1.0` after `L_outer` would overwrite `2.0` with `1.0`.
        let f32_repr = registry::dense(DType::F32);
        let out_tid = TensorId(0);
        let s_tid = TensorId(1);
        let make_decl = |id: TensorId, storage: u32, extents: Vec<SymExpr>, role: TensorRole| {
            let strides = compute_row_major_strides(&extents);
            TensorDecl {
                id,
                view: PhysicalView {
                    storage: StorageId(storage),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents,
                    strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role,
            }
        };
        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Tensor(out_tid)],
            tensors: vec![
                make_decl(out_tid, 10, vec![SymExpr::Const(1)], TensorRole::Output),
                make_decl(
                    s_tid,
                    20,
                    vec![SymExpr::Const(2), SymExpr::Const(2)],
                    TensorRole::Scratch,
                ),
            ],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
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
                        end: SymExpr::Const(1),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::For {
                                    domain: WorkDomainId(2),
                                    axis: AxisId(1),
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(1),
                                    step: SymExpr::Const(1),
                                    parallel: false,
                                    carries: vec![],
                                    body: Block {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(2),
                                        params: vec![],
                                        stmts: vec![
                                            // Candidate side-write: out[0] = 1.0
                                            (
                                                StmtId(2),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: out_tid,
                                                    indices: vec![PureExpr::Const(
                                                        ReferenceScalar::I32(0),
                                                    )],
                                                    value: PureExpr::Const(ReferenceScalar::F32(
                                                        1.0f32.to_bits(),
                                                    )),
                                                },
                                            ),
                                            // Retained state touch + same-tensor WAW: S[0,0]=1; out[0]=2
                                            (
                                                StmtId(3),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: s_tid,
                                                    indices: vec![
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    value: PureExpr::Const(ReferenceScalar::F32(
                                                        1.0f32.to_bits(),
                                                    )),
                                                },
                                            ),
                                            (
                                                StmtId(4),
                                                Stmt::Load {
                                                    scope: ControlScopeId(2),
                                                    dst: ValId(10),
                                                    tensor: s_tid,
                                                    indices: vec![
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    dtype: DType::F32,
                                                    component: None,
                                                },
                                            ),
                                            (
                                                StmtId(5),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: out_tid,
                                                    indices: vec![PureExpr::Const(
                                                        ReferenceScalar::I32(0),
                                                    )],
                                                    value: PureExpr::Binary {
                                                        op: PureBinaryOp::Add,
                                                        lhs: Box::new(PureExpr::Val(ValId(10))),
                                                        rhs: Box::new(PureExpr::Const(
                                                            ReferenceScalar::F32(1.0f32.to_bits()),
                                                        )),
                                                        dtype: DType::F32,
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
                            local_scratches: vec![s_tid],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(out_tid),
            use_edges: vec![],
            admit: AdmitContract::Standard,
        };

        let mut scratch_decl_scopes = HashMap::from([(s_tid, ControlScopeId(1))]);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "mu669r #1a: must reject fission when retained statement writes the same output TensorId"
        );
        let outcome = eval_program(
            &prog,
            &[InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0]))],
        );
        let out_vals: Vec<f32> = outcome.tensors[out_tid.0 as usize]
            .data
            .iter()
            .map(|s| match s {
                ReferenceScalar::F32(bits) => f32::from_bits(*bits),
                other => panic!("unexpected scalar {other:?}"),
            })
            .collect();
        assert_eq!(out_vals, vec![2.0]);
    }

    #[test]
    fn rejects_fission_of_load_defined_store_leaving_unbound_val() {
        use crate::{
            eval_program, InterpArg, InterpTensor, PhysicalView, StorageAccess, StorageId,
            WorkDomainStatus,
        };
        use seismic_lang::registry;
        // `v = input[t]; out[t] = v` inside `inner_block`: `v` is defined by
        // `Stmt::Load` (not `Let`/`DivRem`), so extracting `out[t] = v` alone
        // would leave `v` undefined in the trailing loop.
        let f32_repr = registry::dense(DType::F32);
        let input_tid = TensorId(0);
        let out_tid = TensorId(1);
        let s_tid = TensorId(2);
        let make_decl = |id: TensorId, storage: u32, extents: Vec<SymExpr>, role: TensorRole| {
            let strides = compute_row_major_strides(&extents);
            TensorDecl {
                id,
                view: PhysicalView {
                    storage: StorageId(storage),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents,
                    strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role,
            }
        };
        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Tensor(input_tid), RegionParam::Tensor(out_tid)],
            tensors: vec![
                make_decl(input_tid, 10, vec![SymExpr::Const(2)], TensorRole::Input),
                make_decl(out_tid, 20, vec![SymExpr::Const(2)], TensorRole::Output),
                make_decl(
                    s_tid,
                    30,
                    vec![SymExpr::Const(2), SymExpr::Const(2)],
                    TensorRole::Scratch,
                ),
            ],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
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
                        end: SymExpr::Const(1),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::For {
                                    domain: WorkDomainId(2),
                                    axis: AxisId(1),
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(2),
                                    step: SymExpr::Const(1),
                                    parallel: false,
                                    carries: vec![],
                                    body: Block {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(2),
                                        params: vec![],
                                        stmts: vec![
                                            (
                                                StmtId(2),
                                                Stmt::Load {
                                                    scope: ControlScopeId(2),
                                                    dst: ValId(10),
                                                    tensor: input_tid,
                                                    indices: vec![PureExpr::Axis(AxisId(1))],
                                                    dtype: DType::F32,
                                                    component: None,
                                                },
                                            ),
                                            (
                                                StmtId(3),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: out_tid,
                                                    indices: vec![PureExpr::Axis(AxisId(1))],
                                                    value: PureExpr::Val(ValId(10)),
                                                },
                                            ),
                                            (
                                                StmtId(4),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: s_tid,
                                                    indices: vec![
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    value: PureExpr::Const(ReferenceScalar::F32(
                                                        1.0f32.to_bits(),
                                                    )),
                                                },
                                            ),
                                        ],
                                        yields: vec![],
                                        local_scratches: vec![],
                                    },
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![s_tid],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(out_tid),
            use_edges: vec![],
            admit: AdmitContract::Standard,
        };

        let mut scratch_decl_scopes = HashMap::from([(s_tid, ControlScopeId(1))]);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "mu669r #1b: must reject fissioning a store whose ValId is defined by a non-dominating Stmt::Load"
        );
        let outcome = eval_program(
            &prog,
            &[
                InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[3.0, 5.0])),
                InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
            ],
        );
        let out_vals: Vec<f32> = outcome.tensors[out_tid.0 as usize]
            .data
            .iter()
            .map(|s| match s {
                ReferenceScalar::F32(bits) => f32::from_bits(*bits),
                other => panic!("unexpected scalar {other:?}"),
            })
            .collect();
        assert_eq!(out_vals, vec![3.0, 5.0]);
    }

    #[test]
    fn rejects_fission_when_guard_prefix_load_is_mutated_before_replay() {
        use crate::{
            eval_program, InterpArg, InterpTensor, PhysicalView, StorageAccess, StorageId,
            WorkDomainStatus,
        };
        use seismic_lang::registry;
        // `flag = flags[0]; if flag != 0 { out[0] = 7.0; S[0,0] = 1.0; flags[0] = 0.0 }`
        // Replaying `flag = flags[0]` in a trailing loop after `flags[0]` was
        // cleared to `0.0` would skip `out[0] = 7.0`.
        let f32_repr = registry::dense(DType::F32);
        let flags_tid = TensorId(0);
        let out_tid = TensorId(1);
        let s_tid = TensorId(2);
        let make_decl = |id: TensorId, storage: u32, extents: Vec<SymExpr>, role: TensorRole| {
            let strides = compute_row_major_strides(&extents);
            TensorDecl {
                id,
                view: PhysicalView {
                    storage: StorageId(storage),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents,
                    strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role,
            }
        };
        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Tensor(flags_tid), RegionParam::Tensor(out_tid)],
            tensors: vec![
                make_decl(flags_tid, 10, vec![SymExpr::Const(1)], TensorRole::InOut),
                make_decl(out_tid, 20, vec![SymExpr::Const(1)], TensorRole::Output),
                make_decl(
                    s_tid,
                    30,
                    vec![SymExpr::Const(2), SymExpr::Const(2)],
                    TensorRole::Scratch,
                ),
            ],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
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
                        end: SymExpr::Const(1),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::For {
                                    domain: WorkDomainId(2),
                                    axis: AxisId(1),
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(1),
                                    step: SymExpr::Const(1),
                                    parallel: false,
                                    carries: vec![],
                                    body: Block {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(2),
                                        params: vec![],
                                        stmts: vec![
                                            (
                                                StmtId(2),
                                                Stmt::Load {
                                                    scope: ControlScopeId(2),
                                                    dst: ValId(10),
                                                    tensor: flags_tid,
                                                    indices: vec![PureExpr::Const(
                                                        ReferenceScalar::I32(0),
                                                    )],
                                                    dtype: DType::F32,
                                                    component: None,
                                                },
                                            ),
                                            (
                                                StmtId(3),
                                                Stmt::If {
                                                    cond: PureExpr::Binary {
                                                        op: PureBinaryOp::Ne,
                                                        lhs: Box::new(PureExpr::Val(ValId(10))),
                                                        rhs: Box::new(PureExpr::Const(
                                                            ReferenceScalar::F32(0.0f32.to_bits()),
                                                        )),
                                                        dtype: DType::Bool,
                                                    },
                                                    then_block: Block {
                                                        scope: ControlScopeId(3),
                                                        domain: WorkDomainId(3),
                                                        params: vec![],
                                                        stmts: vec![
                                                            (
                                                                StmtId(4),
                                                                Stmt::Store {
                                                                    scope: ControlScopeId(3),
                                                                    tensor: out_tid,
                                                                    indices: vec![PureExpr::Const(
                                                                        ReferenceScalar::I32(0),
                                                                    )],
                                                                    value: PureExpr::Const(
                                                                        ReferenceScalar::F32(
                                                                            7.0f32.to_bits(),
                                                                        ),
                                                                    ),
                                                                },
                                                            ),
                                                            (
                                                                StmtId(5),
                                                                Stmt::Store {
                                                                    scope: ControlScopeId(3),
                                                                    tensor: s_tid,
                                                                    indices: vec![
                                                                        PureExpr::Const(
                                                                            ReferenceScalar::I32(0),
                                                                        ),
                                                                        PureExpr::Const(
                                                                            ReferenceScalar::I32(0),
                                                                        ),
                                                                    ],
                                                                    value: PureExpr::Const(
                                                                        ReferenceScalar::F32(
                                                                            1.0f32.to_bits(),
                                                                        ),
                                                                    ),
                                                                },
                                                            ),
                                                            (
                                                                StmtId(6),
                                                                Stmt::Store {
                                                                    scope: ControlScopeId(3),
                                                                    tensor: flags_tid,
                                                                    indices: vec![PureExpr::Const(
                                                                        ReferenceScalar::I32(0),
                                                                    )],
                                                                    value: PureExpr::Const(
                                                                        ReferenceScalar::F32(
                                                                            0.0f32.to_bits(),
                                                                        ),
                                                                    ),
                                                                },
                                                            ),
                                                        ],
                                                        yields: vec![],
                                                        local_scratches: vec![],
                                                    },
                                                    else_block: Block {
                                                        scope: ControlScopeId(4),
                                                        domain: WorkDomainId(3),
                                                        params: vec![],
                                                        stmts: vec![],
                                                        yields: vec![],
                                                        local_scratches: vec![],
                                                    },
                                                    joins: vec![],
                                                },
                                            ),
                                        ],
                                        yields: vec![],
                                        local_scratches: vec![],
                                    },
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![s_tid],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(out_tid),
            use_edges: vec![],
            admit: AdmitContract::Standard,
        };

        let mut scratch_decl_scopes = HashMap::from([(s_tid, ControlScopeId(1))]);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "mu669r #1c: must reject fission when guard-prefix load is mutated before replay"
        );
        let outcome = eval_program(
            &prog,
            &[
                InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[1.0])),
                InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
            ],
        );
        let out_vals: Vec<f32> = outcome.tensors[out_tid.0 as usize]
            .data
            .iter()
            .map(|s| match s {
                ReferenceScalar::F32(bits) => f32::from_bits(*bits),
                other => panic!("unexpected scalar {other:?}"),
            })
            .collect();
        assert_eq!(out_vals, vec![7.0]);
    }

    #[test]
    fn rejects_speculative_a1_hoist_under_empty_outer_loop_or_false_guard() {
        use crate::{
            eval_program, InterpArg, InterpTensor, PhysicalView, StorageAccess, StorageId,
            WorkDomainStatus,
        };
        use seismic_lang::registry;
        // Producer reads `x[0]` inside a zero-trip outer loop (or false guard)
        // where `x` has extent 0; hoisting it before `L_outer` would speculatively
        // execute `x[0]` and trap OOB.
        let f32_repr = registry::dense(DType::F32);
        let x_tid = TensorId(0);
        let out_tid = TensorId(1);
        let p_tid = TensorId(2);
        let make_decl = |id: TensorId, storage: u32, extents: Vec<SymExpr>, role: TensorRole| {
            let strides = compute_row_major_strides(&extents);
            TensorDecl {
                id,
                view: PhysicalView {
                    storage: StorageId(storage),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents,
                    strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role,
            }
        };

        let build = |outer_end: i64, guarded_false: bool| -> LoopProgram {
            let prod_for = (
                StmtId(2),
                Stmt::For {
                    domain: WorkDomainId(3),
                    axis: AxisId(2),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(1),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(4),
                        domain: WorkDomainId(3),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(3),
                                Stmt::Load {
                                    scope: ControlScopeId(4),
                                    dst: ValId(10),
                                    tensor: x_tid,
                                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                    dtype: DType::F32,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(4),
                                Stmt::Store {
                                    scope: ControlScopeId(4),
                                    tensor: p_tid,
                                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                    value: PureExpr::Val(ValId(10)),
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            );
            let consumer = vec![
                (
                    StmtId(5),
                    Stmt::Load {
                        scope: ControlScopeId(3),
                        dst: ValId(11),
                        tensor: p_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                (
                    StmtId(6),
                    Stmt::Store {
                        scope: ControlScopeId(3),
                        tensor: out_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        value: PureExpr::Val(ValId(11)),
                    },
                ),
            ];
            let mut inner_stmts = vec![prod_for];
            inner_stmts.extend(consumer);
            let t_body_stmts = if guarded_false {
                vec![(
                    StmtId(7),
                    Stmt::If {
                        cond: PureExpr::Const(ReferenceScalar::Bool(false)),
                        then_block: Block {
                            scope: ControlScopeId(3),
                            domain: WorkDomainId(2),
                            params: vec![],
                            stmts: inner_stmts,
                            yields: vec![],
                            local_scratches: vec![],
                        },
                        else_block: Block {
                            scope: ControlScopeId(5),
                            domain: WorkDomainId(2),
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                        joins: vec![],
                    },
                )]
            } else {
                inner_stmts
            };
            LoopProgram {
                source_hash: 0,
                params: vec![RegionParam::Tensor(x_tid), RegionParam::Tensor(out_tid)],
                tensors: vec![
                    make_decl(x_tid, 10, vec![SymExpr::Const(0)], TensorRole::Input),
                    make_decl(out_tid, 20, vec![SymExpr::Const(1)], TensorRole::Output),
                    make_decl(p_tid, 30, vec![SymExpr::Const(1)], TensorRole::Scratch),
                ],
                work_domains: vec![
                    WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::SequentialCarry,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(1),
                        kind: WorkDomainKind::SequentialCarry,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(2),
                        kind: WorkDomainKind::SequentialCarry,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(3),
                        kind: WorkDomainKind::SequentialCarry,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                ],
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
                            end: SymExpr::Const(outer_end),
                            step: SymExpr::Const(1),
                            parallel: false,
                            carries: vec![],
                            body: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![(
                                    StmtId(1),
                                    Stmt::For {
                                        domain: WorkDomainId(2),
                                        axis: AxisId(1),
                                        start: SymExpr::Const(0),
                                        end: SymExpr::Const(2),
                                        step: SymExpr::Const(1),
                                        parallel: false,
                                        carries: vec![],
                                        body: Block {
                                            scope: ControlScopeId(2),
                                            domain: WorkDomainId(2),
                                            params: vec![],
                                            stmts: t_body_stmts,
                                            yields: vec![],
                                            local_scratches: vec![p_tid],
                                        },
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
                result: RegionValue::Tensor(out_tid),
                use_edges: vec![],
                admit: AdmitContract::Standard,
            }
        };

        for (outer_end, guarded_false, label) in [
            (0, false, "zero-trip outer loop"),
            (1, true, "false guard"),
        ] {
            let mut prog = build(outer_end, guarded_false);
            let mut scratch_decl_scopes = HashMap::from([(p_tid, ControlScopeId(2))]);
            let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
            let changed = distribute_independent_recurrence_axes(
                &mut prog,
                &mut scratch_decl_scopes,
                &HashSet::new(),
                &mut id_gen,
            );
            assert!(
                !changed,
                "mu669r #2: must NOT speculatively hoist load-bearing producer under {label}"
            );
            let outcome = eval_program(
                &prog,
                &[
                    InterpArg::Tensor(InterpTensor::from_f32(vec![0], &[])),
                    InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[42.0])),
                ],
            );
            let out_vals: Vec<f32> = outcome.tensors[out_tid.0 as usize]
                .data
                .iter()
                .map(|s| match s {
                    ReferenceScalar::F32(bits) => f32::from_bits(*bits),
                    other => panic!("unexpected scalar {other:?}"),
                })
                .collect();
            assert_eq!(out_vals, vec![42.0]);
        }
    }

    #[test]
    fn interchange_rejects_hoisted_axis_dependent_check() {
        // madhg2 #3: 2x2 recurrence (`for t in 0..2 { for h in 0..2 { ... } }`) with
        // positive extents and a local 2D scratch `state[2, 1]`, plus two `Stmt::Check`s
        // failing at `(t=0, h=1)` (code 1) and `(t=1, h=0)` (code 2).
        // Time-major order reports code 1; h-major order would report code 2.
        // Interchange MUST reject!
        use crate::{PhysicalView, StorageAccess, StorageId, WorkDomainStatus};
        use seismic_lang::registry;

        let out_tid = TensorId(0);
        let state_tid = TensorId(1);
        let make_decl = |id: TensorId, storage: u32, extents: Vec<SymExpr>, role: TensorRole| {
            let mut strides = vec![SymExpr::Const(1); extents.len()];
            for i in (0..extents.len().saturating_sub(1)).rev() {
                strides[i] = SymExpr::Mul(
                    Box::new(strides[i + 1].clone()),
                    Box::new(extents[i + 1].clone()),
                )
                .simplify();
            }
            TensorDecl {
                id,
                view: PhysicalView {
                    storage: StorageId(storage),
                    repr: registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents,
                    strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role,
            }
        };

        let t_ax = AxisId(0);
        let h_ax = AxisId(1);
        let not_t0_h1 = PureExpr::Binary {
            op: PureBinaryOp::LogicalOr,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Ne,
                lhs: Box::new(PureExpr::Axis(t_ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                dtype: DType::Bool,
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Ne,
                lhs: Box::new(PureExpr::Axis(h_ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                dtype: DType::Bool,
            }),
            dtype: DType::Bool,
        };
        let not_t1_h0 = PureExpr::Binary {
            op: PureBinaryOp::LogicalOr,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Ne,
                lhs: Box::new(PureExpr::Axis(t_ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                dtype: DType::Bool,
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Ne,
                lhs: Box::new(PureExpr::Axis(h_ax)),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                dtype: DType::Bool,
            }),
            dtype: DType::Bool,
        };

        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Tensor(out_tid)],
            tensors: vec![
                make_decl(
                    out_tid,
                    10,
                    vec![SymExpr::Const(2), SymExpr::Const(2)],
                    TensorRole::Output,
                ),
                make_decl(
                    state_tid,
                    20,
                    vec![SymExpr::Const(2), SymExpr::Const(1)],
                    TensorRole::Scratch,
                ),
            ],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: t_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::For {
                                    domain: WorkDomainId(2),
                                    axis: h_ax,
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(2),
                                    step: SymExpr::Const(1),
                                    parallel: false,
                                    carries: vec![],
                                    body: Block {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(2),
                                        params: vec![],
                                        stmts: vec![
                                            (
                                                StmtId(2),
                                                Stmt::Check {
                                                    cond: not_t0_h1,
                                                    code: 1,
                                                },
                                            ),
                                            (
                                                StmtId(3),
                                                Stmt::Check {
                                                    cond: not_t1_h0,
                                                    code: 2,
                                                },
                                            ),
                                            (
                                                StmtId(4),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: state_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(h_ax),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    value: PureExpr::Const(ReferenceScalar::F32(
                                                        1.0f32.to_bits(),
                                                    )),
                                                },
                                            ),
                                            (
                                                StmtId(5),
                                                Stmt::Load {
                                                    scope: ControlScopeId(2),
                                                    dst: ValId(0),
                                                    tensor: state_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(h_ax),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    dtype: DType::F32,
                                                    component: None,
                                                },
                                            ),
                                            (
                                                StmtId(6),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: out_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(t_ax),
                                                        PureExpr::Axis(h_ax),
                                                    ],
                                                    value: PureExpr::Val(ValId(0)),
                                                },
                                            ),
                                        ],
                                        yields: vec![],
                                        local_scratches: vec![],
                                    },
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![state_tid],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(out_tid),
            use_edges: vec![],
            admit: AdmitContract::Standard,
        };

        let mut scratch_decl_scopes = HashMap::from([(state_tid, ControlScopeId(1))]);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "madhg2 #3: must NOT interchange recurrence with hoisted-axis-dependent Stmt::Check"
        );
    }

    #[test]
    fn interchange_rejects_i32_overflow_nonneg_check() {
        // mrnxrn #1a: `i32::MAX + h >= 0` wraps negative at `h = 1` (signed i32 overflow).
        // `pure_is_nonneg` / `check_cond_symbolically_true` must NOT prove it safe!
        use crate::{PhysicalView, StorageAccess, StorageId, WorkDomainStatus};
        use seismic_lang::registry;

        let out_tid = TensorId(0);
        let state_tid = TensorId(1);
        let make_decl = |id: TensorId, storage: u32, extents: Vec<SymExpr>, role: TensorRole| {
            let mut strides = vec![SymExpr::Const(1); extents.len()];
            for i in (0..extents.len().saturating_sub(1)).rev() {
                strides[i] = SymExpr::Mul(
                    Box::new(strides[i + 1].clone()),
                    Box::new(extents[i + 1].clone()),
                )
                .simplify();
            }
            TensorDecl {
                id,
                view: PhysicalView {
                    storage: StorageId(storage),
                    repr: registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents,
                    strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role,
            }
        };

        let t_ax = AxisId(0);
        let h_ax = AxisId(1);
        let wrapping_nonneg = PureExpr::Binary {
            op: PureBinaryOp::Ge,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::I32(i32::MAX))),
                rhs: Box::new(PureExpr::Axis(h_ax)),
                dtype: DType::I32,
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
            dtype: DType::Bool,
        };

        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Tensor(out_tid)],
            tensors: vec![
                make_decl(
                    out_tid,
                    10,
                    vec![SymExpr::Const(2), SymExpr::Const(2)],
                    TensorRole::Output,
                ),
                make_decl(
                    state_tid,
                    20,
                    vec![SymExpr::Const(2), SymExpr::Const(1)],
                    TensorRole::Scratch,
                ),
            ],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: t_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::For {
                                    domain: WorkDomainId(2),
                                    axis: h_ax,
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(2),
                                    step: SymExpr::Const(1),
                                    parallel: false,
                                    carries: vec![],
                                    body: Block {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(2),
                                        params: vec![],
                                        stmts: vec![
                                            (
                                                StmtId(2),
                                                Stmt::Check {
                                                    cond: wrapping_nonneg,
                                                    code: 1,
                                                },
                                            ),
                                            (
                                                StmtId(3),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: state_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(h_ax),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    value: PureExpr::Const(ReferenceScalar::F32(
                                                        1.0f32.to_bits(),
                                                    )),
                                                },
                                            ),
                                            (
                                                StmtId(4),
                                                Stmt::Load {
                                                    scope: ControlScopeId(2),
                                                    dst: ValId(0),
                                                    tensor: state_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(h_ax),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    dtype: DType::F32,
                                                    component: None,
                                                },
                                            ),
                                            (
                                                StmtId(5),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: out_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(t_ax),
                                                        PureExpr::Axis(h_ax),
                                                    ],
                                                    value: PureExpr::Val(ValId(0)),
                                                },
                                            ),
                                        ],
                                        yields: vec![],
                                        local_scratches: vec![],
                                    },
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![state_tid],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(out_tid),
            use_edges: vec![],
            admit: AdmitContract::Standard,
        };

        let mut scratch_decl_scopes = HashMap::from([(state_tid, ControlScopeId(1))]);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "mrnxrn #1: must NOT interchange when Stmt::Check depends on signed i32 overflow (i32::MAX + h >= 0)"
        );
    }

    #[test]
    fn interchange_rejects_float_cast_rounding_lt_check() {
        // mrnxrn #1b: `h = 16777219` rounds to `16777220` through `f32`, so
        // `i32(f32(h)) < extent=16777220` fails even though `h < 16777220`.
        // Dropping float casts in `pure_sym_strict_upper_bound` / `pure_to_sym_resolved`
        // would falsely prove it safe!
        use crate::{PhysicalView, StorageAccess, StorageId, WorkDomainStatus};
        use seismic_lang::registry;

        let out_tid = TensorId(0);
        let state_tid = TensorId(1);
        let n_ext: i64 = 16_777_220;
        let make_decl = |id: TensorId, storage: u32, extents: Vec<SymExpr>, role: TensorRole| {
            let mut strides = vec![SymExpr::Const(1); extents.len()];
            for i in (0..extents.len().saturating_sub(1)).rev() {
                strides[i] = SymExpr::Mul(
                    Box::new(strides[i + 1].clone()),
                    Box::new(extents[i + 1].clone()),
                )
                .simplify();
            }
            TensorDecl {
                id,
                view: PhysicalView {
                    storage: StorageId(storage),
                    repr: registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents,
                    strides,
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role,
            }
        };

        let t_ax = AxisId(0);
        let h_ax = AxisId(1);
        let rounded_lt = PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Cast {
                arg: Box::new(PureExpr::Cast {
                    arg: Box::new(PureExpr::Axis(h_ax)),
                    from: DType::I32,
                    to: DType::F32,
                }),
                from: DType::F32,
                to: DType::I32,
            }),
            rhs: Box::new(PureExpr::Extent {
                tensor: out_tid,
                axis: 1,
            }),
            dtype: DType::Bool,
        };

        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Tensor(out_tid)],
            tensors: vec![
                make_decl(
                    out_tid,
                    10,
                    vec![SymExpr::Const(2), SymExpr::Const(n_ext)],
                    TensorRole::Output,
                ),
                make_decl(
                    state_tid,
                    20,
                    vec![SymExpr::Const(n_ext), SymExpr::Const(1)],
                    TensorRole::Scratch,
                ),
            ],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: t_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::For {
                                    domain: WorkDomainId(2),
                                    axis: h_ax,
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(n_ext),
                                    step: SymExpr::Const(1),
                                    parallel: false,
                                    carries: vec![],
                                    body: Block {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(2),
                                        params: vec![],
                                        stmts: vec![
                                            (
                                                StmtId(2),
                                                Stmt::Check {
                                                    cond: rounded_lt,
                                                    code: 1,
                                                },
                                            ),
                                            (
                                                StmtId(3),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: state_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(h_ax),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    value: PureExpr::Const(ReferenceScalar::F32(
                                                        1.0f32.to_bits(),
                                                    )),
                                                },
                                            ),
                                            (
                                                StmtId(4),
                                                Stmt::Load {
                                                    scope: ControlScopeId(2),
                                                    dst: ValId(0),
                                                    tensor: state_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(h_ax),
                                                        PureExpr::Const(ReferenceScalar::I32(0)),
                                                    ],
                                                    dtype: DType::F32,
                                                    component: None,
                                                },
                                            ),
                                            (
                                                StmtId(5),
                                                Stmt::Store {
                                                    scope: ControlScopeId(2),
                                                    tensor: out_tid,
                                                    indices: vec![
                                                        PureExpr::Axis(t_ax),
                                                        PureExpr::Axis(h_ax),
                                                    ],
                                                    value: PureExpr::Val(ValId(0)),
                                                },
                                            ),
                                        ],
                                        yields: vec![],
                                        local_scratches: vec![],
                                    },
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![state_tid],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(out_tid),
            use_edges: vec![],
            admit: AdmitContract::Standard,
        };

        let mut scratch_decl_scopes = HashMap::from([(state_tid, ControlScopeId(1))]);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = distribute_independent_recurrence_axes(
            &mut prog,
            &mut scratch_decl_scopes,
            &HashSet::new(),
            &mut id_gen,
        );
        assert!(
            !changed,
            "mrnxrn #1: must NOT interchange when Stmt::Check contains lossy float cast i32(f32(h)) < 16777220"
        );
    }
}

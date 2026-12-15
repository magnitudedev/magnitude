//! General bit-exact `k / G` group strip-mining and invariant load hoisting.
//!
//! Zero op-name tables, zero kernel-name checks, zero backend assumptions.
//!
//! When a sequential reduction loop `for k in 0..D` (step 1, pure read-only body)
//! indexes read-only tensors by `g = k / G` (for a power-of-two group size `G`
//! in `4..=64`), strip-mining into:
//!   1. `for g in 0..(D / G)`: hoists direct `g`-invariant loads (e.g. per-group
//!      scales and bit-planes) and up to 4 slots of nested-loop `g`-invariant
//!      loads (e.g. `top[row, g, b]` for `b in 0..B_end`) into registers, then
//!      runs `for within in 0..G` with `k = g * G + within`.
//!   2. `for k_tail in (D / G) * G .. D`: runs any remaining `< G` elements.
//!
//! Visits `k = 0, 1, ..., D - 1` in the EXACT same sequential order, so
//! floating-point accumulation is 100% bit-for-bit identical even under
//! `PrecisionContract::Exact`.

use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;

use super::Lowerer;
use crate::analysis::RangeEnv;
use crate::compute::symbolic::try_pure_lt;
use crate::{
    AxisId, Block, ControlScopeId, PureBinaryOp, PureExpr, RegionParam, RegionValue,
    Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainKind,
};

const MAX_INNER_PRELOAD_SLOTS: usize = 4;

/// Strip mine read-only reductions and strengthen short-circuit guards after
/// all source expressions have been resolved.
pub(super) fn apply(lowerer: &mut Lowerer, body: &mut Block) -> bool {
    lowerer.val_subst.clear();
    lowerer.axis_subst.clear();
    let changed = rewrite_block(body, lowerer);
    strengthen_short_circuit_if_guards(body, &HashSet::new()) || changed
}

/// Strengthen a pure `Stmt::If` join producer `x = if c { T } else { CONST }`
/// when `x` is ONLY used in a subsequent `Let { dst: s, expr: LogicalAnd(g, rhs) }`
/// (where `g` is already defined before the `If`, `rhs` uses `x`, `else_block` is
/// empty with a pure `Const` yield so executing the `else` arm when `!g && c` can
/// never fault or trap, and `x` is not referenced in any outer carry/yield):
/// rewrite `c` -> `LogicalAnd(g, c)` so the expensive `then_block` is skipped
/// whenever `g == false` (when `s` is guaranteed `false` regardless of `x`).
fn strengthen_short_circuit_if_guards(
    block: &mut Block,
    outer_used_vals: &HashSet<ValId>,
) -> bool {
    let mut changed = false;
    for (_, stmt) in &mut block.stmts {
        match stmt {
            Stmt::For { carries, body, .. } => {
                let mut child_used = outer_used_vals.clone();
                for (_, _, _, next) in carries {
                    crate::collect_used_vals_in_expr(next, &mut child_used);
                }
                if strengthen_short_circuit_if_guards(body, &child_used) {
                    changed = true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                let mut child_used = outer_used_vals.clone();
                for (_, ty, ey) in joins {
                    if let RegionValue::Scalar(e, _) = ty {
                        crate::collect_used_vals_in_expr(e, &mut child_used);
                    }
                    if let RegionValue::Scalar(e, _) = ey {
                        crate::collect_used_vals_in_expr(e, &mut child_used);
                    }
                }
                if strengthen_short_circuit_if_guards(then_block, &child_used) {
                    changed = true;
                }
                if strengthen_short_circuit_if_guards(else_block, &child_used) {
                    changed = true;
                }
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                let mut cond_used = outer_used_vals.clone();
                crate::collect_used_vals_in_expr(cond, &mut cond_used);
                if strengthen_short_circuit_if_guards(cond_block, &cond_used) {
                    changed = true;
                }
                let mut body_used = outer_used_vals.clone();
                for (_, _, _, next) in carries {
                    crate::collect_used_vals_in_expr(next, &mut body_used);
                }
                if strengthen_short_circuit_if_guards(body, &body_used) {
                    changed = true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }

    // Track `ValId`s defined before each statement in this block.
    let mut defined_before: Vec<HashSet<ValId>> = Vec::with_capacity(block.stmts.len());
    let mut cur_defs: HashSet<ValId> = HashSet::new();
    for (_, stmt) in &block.stmts {
        defined_before.push(cur_defs.clone());
        match stmt {
            Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } | Stmt::Load { dst, .. } => {
                cur_defs.insert(*dst);
            }
            Stmt::Atomic { dst_val, .. } => {
                cur_defs.insert(*dst_val);
            }
            Stmt::If { joins, .. } => {
                for (rp, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = rp {
                        cur_defs.insert(*v);
                    }
                }
            }
            Stmt::For { carries, .. } | Stmt::While { carries, .. } => {
                for (v, ..) in carries {
                    cur_defs.insert(*v);
                }
            }
            Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }

    let n = block.stmts.len();
    for idx in 0..n {
        let (join_val, is_pure_if) = match &block.stmts[idx].1 {
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } if joins.len() == 1
                && is_pure_read_only_block(then_block)
                && else_block.stmts.is_empty()
                && matches!(joins[0].2, RegionValue::Scalar(PureExpr::Const(_), _)) =>
            {
                if let RegionParam::Scalar(v, _) = joins[0].0 {
                    (v, true)
                } else {
                    continue;
                }
            }
            _ => continue,
        };
        if !is_pure_if || outer_used_vals.contains(&join_val) {
            continue;
        }
        let vset: HashSet<ValId> = [join_val].into_iter().collect();
        // Count all uses of `join_val` in subsequent statements of this block.
        let mut use_indices = Vec::new();
        for j in (idx + 1)..n {
            if stmt_uses_any_val(&block.stmts[j].1, &vset) {
                use_indices.push(j);
            }
        }
        if use_indices.len() != 1
            || block
                .yields
                .iter()
                .any(|y| matches!(y, RegionValue::Scalar(e, _) if expr_uses_any_val(e, &vset)))
        {
            continue;
        }
        let u_idx = use_indices[0];
        // Check if `block.stmts[u_idx]` is `Let { expr: LogicalAnd(g, rhs) }` where `g` is
        // defined before `idx` and does NOT mention `join_val`.
        let guard_expr = match &block.stmts[u_idx].1 {
            Stmt::Let {
                expr:
                    PureExpr::Binary {
                        op: PureBinaryOp::LogicalAnd,
                        lhs,
                        rhs,
                        dtype: DType::Bool,
                    },
                ..
            } => {
                if !expr_uses_any_val(lhs, &vset)
                    && expr_uses_any_val(rhs, &vset)
                    && expr_vals_all_in(lhs, &defined_before[idx])
                {
                    Some(lhs.as_ref().clone())
                } else if !expr_uses_any_val(rhs, &vset)
                    && expr_uses_any_val(lhs, &vset)
                    && expr_vals_all_in(rhs, &defined_before[idx])
                {
                    Some(rhs.as_ref().clone())
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(guard) = guard_expr {
            if let Stmt::If { cond, .. } = &mut block.stmts[idx].1 {
                let orig = cond.clone();
                *cond = PureExpr::Binary {
                    op: PureBinaryOp::LogicalAnd,
                    lhs: Box::new(guard),
                    rhs: Box::new(orig),
                    dtype: DType::Bool,
                };
                changed = true;
            }
        }
    }
    changed
}

fn expr_vals_all_in(expr: &PureExpr, allowed: &HashSet<ValId>) -> bool {
    match expr {
        PureExpr::Val(v) => allowed.contains(v),
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => true,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => expr_vals_all_in(arg, allowed),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_vals_all_in(lhs, allowed) && expr_vals_all_in(rhs, allowed)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_vals_all_in(a, allowed)
                && expr_vals_all_in(b, allowed)
                && expr_vals_all_in(c, allowed)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_vals_all_in(cond, allowed)
                && expr_vals_all_in(then_val, allowed)
                && expr_vals_all_in(else_val, allowed)
        }
        PureExpr::Math { args, .. } => args.iter().all(|a| expr_vals_all_in(a, allowed)),
    }
}

fn region_val_uses_any_val(rv: &RegionValue, vals: &HashSet<ValId>) -> bool {
    match rv {
        RegionValue::Scalar(e, _) => expr_uses_any_val(e, vals),
        RegionValue::Tensor(_) => false,
        RegionValue::Tuple(items) => items.iter().any(|item| region_val_uses_any_val(item, vals)),
    }
}

fn stmt_uses_any_val(stmt: &Stmt, vals: &HashSet<ValId>) -> bool {
    let no_axes = HashSet::new();
    match stmt {
        Stmt::Let { expr, .. } => expr_uses_any_val(expr, vals),
        Stmt::DivRem { lhs, rhs, .. } => {
            expr_uses_any_val(lhs, vals) || expr_uses_any_val(rhs, vals)
        }
        Stmt::Load { indices, .. } => indices.iter().any(|ix| expr_uses_any_val(ix, vals)),
        Stmt::Store { indices, value, .. } => {
            indices.iter().any(|ix| expr_uses_any_val(ix, vals)) || expr_uses_any_val(value, vals)
        }
        Stmt::Repack {
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            src_batch_indices.iter().any(|ix| expr_uses_any_val(ix, vals))
                || src_byte_offset
                    .as_ref()
                    .is_some_and(|e| expr_uses_any_val(e, vals))
                || dst_batch_indices
                    .iter()
                    .any(|ix| expr_uses_any_val(ix, vals))
                || row_unit
                    .as_ref()
                    .is_some_and(|e| expr_uses_any_val(e, vals))
                || expr_uses_any_val(k_unit, vals)
        }
        Stmt::Atomic { indices, args, .. } => {
            indices.iter().any(|ix| expr_uses_any_val(ix, vals))
                || args.iter().any(|a| expr_uses_any_val(a, vals))
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            expr_uses_any_val(cond, vals)
                || block_uses_any_val(then_block, vals)
                || block_uses_any_val(else_block, vals)
                || joins.iter().any(|(_, ty, ey)| {
                    region_val_uses_any_val(ty, vals) || region_val_uses_any_val(ey, vals)
                })
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            sym_expr_uses_any_axis_or_val(start, &no_axes, vals)
                || sym_expr_uses_any_axis_or_val(end, &no_axes, vals)
                || sym_expr_uses_any_axis_or_val(step, &no_axes, vals)
                || carries.iter().any(|(_, _, init, next)| {
                    expr_uses_any_val(init, vals) || expr_uses_any_val(next, vals)
                })
                || block_uses_any_val(body, vals)
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            block_uses_any_val(cond_block, vals)
                || expr_uses_any_val(cond, vals)
                || carries.iter().any(|(_, _, init, next)| {
                    expr_uses_any_val(init, vals) || expr_uses_any_val(next, vals)
                })
                || block_uses_any_val(body, vals)
        }
        Stmt::Check { cond, .. } => expr_uses_any_val(cond, vals),
        Stmt::Return { value } => region_val_uses_any_val(value, vals),
    }
}

fn block_uses_any_val(block: &Block, vals: &HashSet<ValId>) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_uses_any_val(s, vals))
        || block
            .yields
            .iter()
            .any(|y| region_val_uses_any_val(y, vals))
}

fn rewrite_block(
    block: &mut Block,
    lowerer: &mut Lowerer,
) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < block.stmts.len() {
        // First recurse into children.
        match &mut block.stmts[i].1 {
            Stmt::For { body, .. } => {
                if rewrite_block(body, lowerer) {
                    changed = true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if rewrite_block(then_block, lowerer) {
                    changed = true;
                }
                if rewrite_block(else_block, lowerer) {
                    changed = true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if rewrite_block(cond_block, lowerer) {
                    changed = true;
                }
                if rewrite_block(body, lowerer) {
                    changed = true;
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }

        if let Some(replacement) = try_strip_mine_group_for(&block.stmts[i], lowerer) {
            let added = replacement.len();
            block.stmts.splice(i..=i, replacement);
            changed = true;
            i += added;
        } else {
            i += 1;
        }
    }
    changed
}

fn is_pure_read_only_block(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } => {}
            Stmt::For { body, .. } => {
                if !is_pure_read_only_block(body) {
                    return false;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if !is_pure_read_only_block(then_block) || !is_pure_read_only_block(else_block) {
                    return false;
                }
            }
            Stmt::Store { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => return false,
        }
    }
    true
}

fn unwrap_axis_cast(expr: &PureExpr) -> Option<AxisId> {
    match expr {
        PureExpr::Axis(ax) => Some(*ax),
        PureExpr::Cast { arg, from, to }
            if matches!(
                (*from, *to),
                (DType::I32 | DType::U32, DType::I32 | DType::U32)
            ) =>
        {
            unwrap_axis_cast(arg)
        }
        _ => None,
    }
}

fn const_int_value(expr: &PureExpr) -> Option<i64> {
    match expr {
        PureExpr::Const(ReferenceScalar::I32(v)) => Some(i64::from(*v)),
        PureExpr::Const(ReferenceScalar::U32(v)) => Some(i64::from(*v)),
        _ => None,
    }
}

fn expr_uses_axis_or_vals(
    expr: &PureExpr,
    forbidden_axis: AxisId,
    forbidden_vals: &HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Axis(ax) => *ax == forbidden_axis,
        PureExpr::Val(v) => forbidden_vals.contains(v),
        PureExpr::Const(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            expr_uses_axis_or_vals(arg, forbidden_axis, forbidden_vals)
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_uses_axis_or_vals(lhs, forbidden_axis, forbidden_vals)
                || expr_uses_axis_or_vals(rhs, forbidden_axis, forbidden_vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_uses_axis_or_vals(a, forbidden_axis, forbidden_vals)
                || expr_uses_axis_or_vals(b, forbidden_axis, forbidden_vals)
                || expr_uses_axis_or_vals(c, forbidden_axis, forbidden_vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_uses_axis_or_vals(cond, forbidden_axis, forbidden_vals)
                || expr_uses_axis_or_vals(then_val, forbidden_axis, forbidden_vals)
                || expr_uses_axis_or_vals(else_val, forbidden_axis, forbidden_vals)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| expr_uses_axis_or_vals(a, forbidden_axis, forbidden_vals)),
    }
}

fn collect_block_defs(
    block: &Block,
    vals: &mut HashSet<ValId>,
    axes: &mut HashSet<AxisId>,
) {
    for p in &block.params {
        if let RegionParam::Scalar(v, _) = *p {
            vals.insert(v);
        }
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } | Stmt::Load { dst, .. } => {
                vals.insert(*dst);
            }
            Stmt::Atomic { dst_val, .. } => {
                vals.insert(*dst_val);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (rp, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = *rp {
                        vals.insert(v);
                    }
                }
                collect_block_defs(then_block, vals, axes);
                collect_block_defs(else_block, vals, axes);
            }
            Stmt::For {
                axis,
                carries,
                body,
                ..
            } => {
                axes.insert(*axis);
                for (cv, ..) in carries {
                    vals.insert(*cv);
                }
                collect_block_defs(body, vals, axes);
            }
            Stmt::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                for (cv, ..) in carries {
                    vals.insert(*cv);
                }
                collect_block_defs(cond_block, vals, axes);
                collect_block_defs(body, vals, axes);
            }
            Stmt::Store { .. } | Stmt::Repack { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {
            }
        }
    }
}

fn expr_uses_any_axis_or_val(
    expr: &PureExpr,
    forbidden_axes: &HashSet<AxisId>,
    allowed_axis: Option<AxisId>,
    forbidden_vals: &HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Axis(ax) => allowed_axis != Some(*ax) && forbidden_axes.contains(ax),
        PureExpr::Val(v) => forbidden_vals.contains(v),
        PureExpr::Const(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            expr_uses_any_axis_or_val(arg, forbidden_axes, allowed_axis, forbidden_vals)
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_uses_any_axis_or_val(lhs, forbidden_axes, allowed_axis, forbidden_vals)
                || expr_uses_any_axis_or_val(rhs, forbidden_axes, allowed_axis, forbidden_vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_uses_any_axis_or_val(a, forbidden_axes, allowed_axis, forbidden_vals)
                || expr_uses_any_axis_or_val(b, forbidden_axes, allowed_axis, forbidden_vals)
                || expr_uses_any_axis_or_val(c, forbidden_axes, allowed_axis, forbidden_vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_uses_any_axis_or_val(cond, forbidden_axes, allowed_axis, forbidden_vals)
                || expr_uses_any_axis_or_val(then_val, forbidden_axes, allowed_axis, forbidden_vals)
                || expr_uses_any_axis_or_val(else_val, forbidden_axes, allowed_axis, forbidden_vals)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| expr_uses_any_axis_or_val(a, forbidden_axes, allowed_axis, forbidden_vals)),
    }
}

fn sym_expr_uses_any_axis_or_val(
    expr: &SymExpr,
    forbidden_axes: &HashSet<AxisId>,
    forbidden_vals: &HashSet<ValId>,
) -> bool {
    match expr {
        SymExpr::Axis(ax) => forbidden_axes.contains(ax),
        SymExpr::Param(v) => forbidden_vals.contains(v),
        SymExpr::Const(_) | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            sym_expr_uses_any_axis_or_val(a, forbidden_axes, forbidden_vals)
                || sym_expr_uses_any_axis_or_val(b, forbidden_axes, forbidden_vals)
        }
    }
}

fn expr_uses_any_val(expr: &PureExpr, vals: &HashSet<ValId>) -> bool {
    match expr {
        PureExpr::Val(v) => vals.contains(v),
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => expr_uses_any_val(arg, vals),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_uses_any_val(lhs, vals) || expr_uses_any_val(rhs, vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_uses_any_val(a, vals) || expr_uses_any_val(b, vals) || expr_uses_any_val(c, vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_uses_any_val(cond, vals)
                || expr_uses_any_val(then_val, vals)
                || expr_uses_any_val(else_val, vals)
        }
        PureExpr::Math { args, .. } => args.iter().any(|a| expr_uses_any_val(a, vals)),
    }
}

fn expr_uses_axis(expr: &PureExpr, target: AxisId) -> bool {
    let empty = HashSet::new();
    expr_uses_axis_or_vals(expr, target, &empty)
}

fn zero_const_for_dtype(dtype: DType) -> Option<PureExpr> {
    match dtype {
        DType::U32 => Some(PureExpr::Const(ReferenceScalar::U32(0))),
        DType::I32 => Some(PureExpr::Const(ReferenceScalar::I32(0))),
        DType::F32 => Some(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))),
        DType::F16 => Some(PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))),
            from: DType::F32,
            to: DType::F16,
        }),
        DType::BF16 => Some(PureExpr::Cast {
            arg: Box::new(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))),
            from: DType::F32,
            to: DType::BF16,
        }),
        DType::U64 => Some(PureExpr::Const(ReferenceScalar::U64(0))),
        DType::Bool => Some(PureExpr::Const(ReferenceScalar::Bool(false))),
    }
}

fn cast_axis_to_dtype(ax: AxisId, dtype: DType) -> PureExpr {
    match dtype {
        DType::I32 => PureExpr::Axis(ax),
        other => PureExpr::Cast {
            arg: Box::new(PureExpr::Axis(ax)),
            from: DType::I32,
            to: other,
        },
    }
}

/// Remap a read-only group body in place. The full groups keep the original
/// definitions. The tail coexists with them and needs fresh definitions. Both
/// use the exact same expression substitution as the surrounding lowering.
impl Lowerer {
    fn rename_group_val(&mut self, value: &mut ValId) {
        let fresh = self.fresh_val();
        self.val_subst.insert(*value, PureExpr::Val(fresh));
        *value = fresh;
    }

    fn rename_group_axis(&mut self, axis: &mut AxisId) {
        let fresh = self.fresh_axis();
        self.axis_subst.insert(*axis, PureExpr::Axis(fresh));
        *axis = fresh;
    }

    fn remap_group_block<const TAIL: bool>(&mut self, block: &mut Block) {
        if TAIL {
            block.scope = self.fresh_scope();
            for param in &mut block.params {
                if let RegionParam::Scalar(v, _) = param {
                    self.rename_group_val(v);
                }
            }
        }
        for (sid, stmt) in &mut block.stmts {
            if TAIL {
                *sid = self.fresh_stmt();
            }
            self.remap_group_stmt::<TAIL>(block.scope, stmt);
        }
        for value in &mut block.yields {
            *value = self.subst_region_value(value);
        }
    }

    fn remap_group_stmt<const TAIL: bool>(&mut self, scope: ControlScopeId, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                *expr = self.subst_expr(expr);
                if TAIL {
                    self.rename_group_val(dst);
                }
            }
            Stmt::DivRem { dst, lhs, rhs, .. } => {
                *lhs = self.subst_expr(lhs);
                *rhs = self.subst_expr(rhs);
                if TAIL {
                    self.rename_group_val(dst);
                }
            }
            Stmt::Load { scope: load_scope, dst, indices, .. } => {
                *load_scope = scope;
                for index in indices {
                    *index = self.subst_expr(index);
                }
                if TAIL {
                    self.rename_group_val(dst);
                }
            }
            Stmt::If { cond, then_block, else_block, joins } => {
                *cond = self.subst_expr(cond);
                for branch in [then_block, else_block] {
                    if TAIL {
                        branch.domain = self.fresh_domain(WorkDomainKind::StraightLine, false);
                    }
                    self.remap_group_block::<TAIL>(branch);
                }
                for (param, yes, no) in joins {
                    *yes = self.subst_region_value(yes);
                    *no = self.subst_region_value(no);
                    if TAIL {
                        if let RegionParam::Scalar(v, _) = param {
                            self.rename_group_val(v);
                        }
                    }
                }
            }
            Stmt::For { domain, axis, start, end, step, carries, body, .. } => {
                *start = self.subst_sym_expr_vals(start);
                *end = self.subst_sym_expr_vals(end);
                *step = self.subst_sym_expr_vals(step);
                if TAIL {
                    let kind = self.work_domains.iter().find(|wd| wd.id == *domain)
                        .expect("nested group loop must have a work domain").kind;
                    *domain = self.fresh_domain(kind, false);
                    body.domain = *domain;
                    self.rename_group_axis(axis);
                }
                for (v, _, init, _) in carries.iter_mut() {
                    *init = self.subst_expr(init);
                    if TAIL {
                        self.rename_group_val(v);
                    }
                }
                self.remap_group_block::<TAIL>(body);
                for (_, _, _, next) in carries {
                    *next = self.subst_expr(next);
                }
            }
            Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. }
            | Stmt::While { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {
                unreachable!("group body admitted with effects")
            }
        }
    }
}

struct InnerLoopHoistLoad {
    inner_for_idx: usize,
    inner_load_stmt_id: StmtId,
    inner_axis: AxisId,
    slot_guards: Vec<PureExpr>,
    dst: ValId,
    tensor: TensorId,
    indices: Vec<PureExpr>,
    dtype: DType,
    component: Option<seismic_lang::registry::QuantizedComponent>,
    slot_vals: Vec<ValId>,
}

fn try_strip_mine_group_for(
    orig_entry: &(StmtId, Stmt),
    lowerer: &mut Lowerer,
) -> Option<Vec<(StmtId, Stmt)>> {
    let (
        orig_stmt_id,
        Stmt::For {
            domain,
            axis: k_axis,
            parallel: false,
            start,
            end,
            step,
            carries,
            body,
        },
    ) = orig_entry
    else {
        return None;
    };

    if carries.is_empty()
        || start.simplify() != SymExpr::Const(0)
        || step.simplify() != SymExpr::Const(1)
        || !is_pure_read_only_block(body)
    {
        return None;
    }

    // 1. Detect power-of-two group divisor `G` in `4..=64` from `g = k / G`.
    let mut group_size: Option<i64> = None;
    let mut g_vals: HashMap<ValId, DType> = HashMap::new();
    let mut rem_vals: HashMap<ValId, DType> = HashMap::new();

    for (_, s) in &body.stmts {
        match s {
            Stmt::DivRem {
                dst,
                is_rem: false,
                lhs,
                rhs,
                dtype,
            } => {
                if unwrap_axis_cast(lhs) == Some(*k_axis) {
                    if let Some(g) = const_int_value(rhs) {
                        if (4..=64).contains(&g) && (g as u64).is_power_of_two() {
                            if group_size.is_none() || group_size == Some(g) {
                                group_size = Some(g);
                                g_vals.insert(*dst, *dtype);
                            }
                        }
                    }
                }
            }
            Stmt::Let { dst, dtype, expr } => {
                if let PureExpr::Val(src) = expr {
                    if g_vals.contains_key(src) {
                        g_vals.insert(*dst, *dtype);
                    }
                }
            }
            Stmt::DivRem { is_rem: true, .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::If { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    let group_g = group_size?;
    if g_vals.is_empty() {
        return None;
    }
    let g_val_set: HashSet<ValId> = g_vals.keys().copied().collect();

    // Collect `rem_vals` (`k % G`) at top level of `body`.
    for (_, s) in &body.stmts {
        if let Stmt::DivRem {
            dst,
            is_rem: true,
            lhs,
            rhs,
            dtype,
        } = s
        {
            if unwrap_axis_cast(lhs) == Some(*k_axis) && const_int_value(rhs) == Some(group_g) {
                rem_vals.insert(*dst, *dtype);
            }
        }
    }

    // Strict SSA dominance sets: EVERY `ValId` and `AxisId` defined anywhere inside
    // `for k` (recursively across nested loops, `If` joins, carries, `Let`, `DivRem`,
    // `Load`, `Atomic`) is forbidden in hoisted loads/guards EXCEPT `g_vals` (which
    // are explicitly defined at the top of `for g` before any hoisted load).
    let mut body_defined_vals: HashSet<ValId> = carries.iter().map(|(v, ..)| *v).collect();
    let mut body_defined_axes: HashSet<AxisId> = [*k_axis].into_iter().collect();
    collect_block_defs(body, &mut body_defined_vals, &mut body_defined_axes);
    for gv in &g_val_set {
        body_defined_vals.remove(gv);
    }

    // 2. Find direct `g`-invariant loads at top level of `body` whose every operand
    //    strictly dominates `for g` entry (only `g_vals`, outer params/vals, outer axes).
    let mut direct_hoist_stmt_ids: HashSet<StmtId> = HashSet::new();
    let mut direct_hoist_loads: Vec<(
        ValId,
        TensorId,
        Vec<PureExpr>,
        DType,
        Option<seismic_lang::registry::QuantizedComponent>,
    )> = Vec::new();

    for (sid, s) in &body.stmts {
        if let Stmt::Load {
            dst,
            tensor,
            indices,
            dtype,
            component,
            ..
        } = s
        {
            let uses_g = indices.iter().any(|ix| expr_uses_any_val(ix, &g_val_set));
            let violates_dom = indices.iter().any(|ix| {
                expr_uses_any_axis_or_val(ix, &body_defined_axes, None, &body_defined_vals)
            });
            if uses_g && !violates_dom {
                direct_hoist_stmt_ids.insert(*sid);
                direct_hoist_loads.push((*dst, *tensor, indices.clone(), *dtype, *component));
            }
        }
    }

    // 3. Find inner-loop `g`-invariant loads inside top-level sequential `for b in 0..B_end`
    //    whose `B_end` and every index operand (other than `inner_axis` and `g_vals`)
    //    strictly dominate `for g` entry.
    let mut inner_hoists: Vec<InnerLoopHoistLoad> = Vec::new();
    for (idx, (_, s)) in body.stmts.iter().enumerate() {
        let Stmt::For {
            axis: inner_axis,
            parallel: false,
            start: inner_start,
            end: inner_end,
            step: inner_step,
            body: inner_body,
            ..
        } = s
        else {
            continue;
        };
        if inner_start.simplify() != SymExpr::Const(0)
            || inner_step.simplify() != SymExpr::Const(1)
            || sym_expr_uses_any_axis_or_val(inner_end, &body_defined_axes, &body_defined_vals)
        {
            continue;
        }
        // A negative signed end gives zero iterations. Never reinterpret it
        // as a large unsigned bound when speculating the preload.
        let Some(slot_guards) = (0..MAX_INNER_PRELOAD_SLOTS)
            .map(|slot| {
                try_pure_lt(&SymExpr::Const(slot as i64), inner_end, |v| {
                    lowerer.val_dtypes.get(&v).copied()
                })
            })
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        for (isid, is) in &inner_body.stmts {
            if let Stmt::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } = is
            {
                if zero_const_for_dtype(*dtype).is_none() {
                    continue;
                }
                let uses_g = indices.iter().any(|ix| expr_uses_any_val(ix, &g_val_set));
                let uses_b = indices.iter().any(|ix| expr_uses_axis(ix, *inner_axis));
                let violates_dom = indices.iter().any(|ix| {
                    expr_uses_any_axis_or_val(
                        ix,
                        &body_defined_axes,
                        Some(*inner_axis),
                        &body_defined_vals,
                    )
                });
                if uses_g && uses_b && !violates_dom {
                    inner_hoists.push(InnerLoopHoistLoad {
                        inner_for_idx: idx,
                        inner_load_stmt_id: *isid,
                        inner_axis: *inner_axis,
                        slot_guards: slot_guards.clone(),
                        dst: *dst,
                        tensor: *tensor,
                        indices: indices.clone(),
                        dtype: *dtype,
                        component: *component,
                        slot_vals: Vec::new(),
                    });
                }
            }
        }
    }

    if direct_hoist_loads.is_empty() && inner_hoists.is_empty() {
        return None;
    }

    // 4. Construct the strip-mined `for g in 0..(D / G)` + tail `for k_tail in (D / G)*G .. D`.
    let origin = lowerer.origins.stmt_origin(*orig_stmt_id)
        .expect("strip-mined loop must have a source origin");
    lowerer.origin_stack.push(origin);
    let g_axis = lowerer.fresh_axis();
    let within_axis = lowerer.fresh_axis();
    let g_scope = lowerer.fresh_scope();
    let within_scope = lowerer.fresh_scope();
    let within_domain =
        lowerer.fresh_domain(WorkDomainKind::SequentialCarry, false);

    // For D < 0, the source range 0..D is empty. Using D / G directly
    // would spuriously execute a tail starting at a negative multiple of G.
    let trip_count = if RangeEnv::default().eval_sym_range(end).is_some_and(|r| r.lo >= 0) {
        end.clone()
    } else {
        SymExpr::Max(Box::new(end.clone()), Box::new(SymExpr::Const(0)))
    };
    let num_groups_sym = SymExpr::FloorDiv(Box::new(trip_count), Box::new(SymExpr::Const(group_g)))
        .simplify();
    let full_end_sym =
        SymExpr::Mul(Box::new(num_groups_sym.clone()), Box::new(SymExpr::Const(group_g)))
            .simplify();

    // Outer `g` carries produce `mid_carries`; tail loop produces the original `carries`.
    let mid_carry_vals: Vec<ValId> = carries.iter().map(|_| lowerer.fresh_val()).collect();
    let inner_carry_vals: Vec<ValId> = carries.iter().map(|_| lowerer.fresh_val()).collect();

    let mut g_stmts: Vec<(StmtId, Stmt)> = Vec::new();

    // Define `g_val = Axis(g_axis)` (cast to original dtype) at top of `g` loop.
    let mut g_val_list: Vec<(ValId, DType)> = g_vals.iter().map(|(&v, &dt)| (v, dt)).collect();
    g_val_list.sort_by_key(|(v, _)| v.0);
    for (gv, dt) in &g_val_list {
        g_stmts.push((
            lowerer.fresh_stmt(),
            Stmt::Let {
                dst: *gv,
                dtype: *dt,
                expr: cast_axis_to_dtype(g_axis, *dt),
            },
        ));
    }

    // Emit hoisted direct `g`-invariant loads in `g` loop.
    for (dst, tensor, indices, dtype, component) in &direct_hoist_loads {
        g_stmts.push((
            lowerer.fresh_stmt(),
            Stmt::Load {
                scope: g_scope,
                dst: *dst,
                tensor: *tensor,
                indices: indices.clone(),
                dtype: *dtype,
                component: *component,
            },
        ));
    }

    // Emit guarded 4-slot preloads for inner-loop `g`-invariant loads in `g` loop.
    for ih in &mut inner_hoists {
        let zero_expr = zero_const_for_dtype(ih.dtype).expect("screened preload dtype");
        for (slot, cond) in ih.slot_guards.drain(..).enumerate() {
            let slot_const_i32 = PureExpr::Const(ReferenceScalar::I32(slot as i32));
            lowerer.axis_subst.insert(ih.inner_axis, slot_const_i32);
            let slot_indices = ih.indices.iter().map(|ix| lowerer.subst_expr(ix)).collect();
            lowerer.axis_subst.remove(&ih.inner_axis);
            let slot_dst = lowerer.fresh_val();
            if RangeEnv::default().eval_pure_bool(&cond) == Some(true) {
                g_stmts.push((
                    lowerer.fresh_stmt(),
                    Stmt::Load {
                        scope: g_scope,
                        dst: slot_dst,
                        tensor: ih.tensor,
                        indices: slot_indices,
                        dtype: ih.dtype,
                        component: ih.component,
                    },
                ));
            } else {
                let then_scope = lowerer.fresh_scope();
                let else_scope = lowerer.fresh_scope();
                let load_v = lowerer.fresh_val();
                g_stmts.push((
                    lowerer.fresh_stmt(),
                    Stmt::If {
                        cond,
                        then_block: Block {
                            scope: then_scope,
                            domain: *domain,
                            params: Vec::new(),
                            stmts: vec![(
                                lowerer.fresh_stmt(),
                                Stmt::Load {
                                    scope: then_scope,
                                    dst: load_v,
                                    tensor: ih.tensor,
                                    indices: slot_indices,
                                    dtype: ih.dtype,
                                    component: ih.component,
                                },
                            )],
                            yields: Vec::new(),
                            local_scratches: Vec::new(),
                        },
                        else_block: Block {
                            scope: else_scope,
                            domain: *domain,
                            params: Vec::new(),
                            stmts: Vec::new(),
                            yields: Vec::new(),
                            local_scratches: Vec::new(),
                        },
                        joins: vec![(
                            RegionParam::Scalar(slot_dst, ih.dtype),
                            RegionValue::Scalar(PureExpr::Val(load_v), ih.dtype),
                            RegionValue::Scalar(zero_expr.clone(), ih.dtype),
                        )],
                    },
                ));
            }
            ih.slot_vals.push(slot_dst);
        }
    }

    // Build `within in 0..G` body from `body`.
    let k_reconstructed_val = lowerer.fresh_val();
    let mut within_stmts: Vec<(StmtId, Stmt)> = Vec::new();
    within_stmts.push((
        lowerer.fresh_stmt(),
        Stmt::Let {
            dst: k_reconstructed_val,
            dtype: DType::I32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Axis(g_axis)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(group_g as i32))),
                    dtype: DType::I32,
                }),
                rhs: Box::new(PureExpr::Axis(within_axis)),
                dtype: DType::I32,
            },
        },
    ));

    for ((orig_v, _, _, _), &inner_v) in carries.iter().zip(inner_carry_vals.iter()) {
        lowerer.val_subst.insert(*orig_v, PureExpr::Val(inner_v));
    }

    let inner_hoist_by_for: HashMap<usize, Vec<&InnerLoopHoistLoad>> = {
        let mut m: HashMap<usize, Vec<&InnerLoopHoistLoad>> = HashMap::new();
        for ih in &inner_hoists {
            m.entry(ih.inner_for_idx).or_default().push(ih);
        }
        m
    };

    lowerer.axis_subst.insert(*k_axis, PureExpr::Val(k_reconstructed_val));

    for (idx, (sid, stmt)) in body.stmts.iter().enumerate() {
        // Drop hoisted `g = k / G` and hoisted direct `Stmt::Load`s.
        if direct_hoist_stmt_ids.contains(sid) {
            continue;
        }
        if let Stmt::Let { dst, .. } = stmt {
            if g_vals.contains_key(dst) {
                continue;
            }
        }
        if let Stmt::DivRem { dst, .. } = stmt {
            if g_vals.contains_key(dst) {
                continue;
            }
            if let Some(&rem_dt) = rem_vals.get(dst) {
                within_stmts.push((
                    *sid,
                    Stmt::Let {
                        dst: *dst,
                        dtype: rem_dt,
                        expr: cast_axis_to_dtype(within_axis, rem_dt),
                    },
                ));
                continue;
            }
        }

        let mut cloned_stmt = stmt.clone();
        // Rewrite hoisted loads inside matching inner `Stmt::For`.
        if let Some(hoists) = inner_hoist_by_for.get(&idx) {
            if let Stmt::For {
                body: inner_body, ..
            } = &mut cloned_stmt
            {
                let hoist_by_sid: HashMap<StmtId, &&InnerLoopHoistLoad> = hoists
                    .iter()
                    .map(|ih| (ih.inner_load_stmt_id, ih))
                    .collect();
                let mut new_inner_stmts = Vec::with_capacity(inner_body.stmts.len());
                for (isid, is) in inner_body.stmts.drain(..) {
                    if let Some(&&ih) = hoist_by_sid.get(&isid) {
                        let b_expr = PureExpr::Axis(ih.inner_axis);
                        let sel_expr = PureExpr::Select {
                            cond: Box::new(PureExpr::Binary {
                                op: PureBinaryOp::Eq,
                                lhs: Box::new(b_expr.clone()),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                                dtype: DType::Bool,
                            }),
                            then_val: Box::new(PureExpr::Val(ih.slot_vals[0])),
                            else_val: Box::new(PureExpr::Select {
                                cond: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Eq,
                                    lhs: Box::new(b_expr.clone()),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                    dtype: DType::Bool,
                                }),
                                then_val: Box::new(PureExpr::Val(ih.slot_vals[1])),
                                else_val: Box::new(PureExpr::Select {
                                    cond: Box::new(PureExpr::Binary {
                                        op: PureBinaryOp::Eq,
                                        lhs: Box::new(b_expr.clone()),
                                        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(2))),
                                        dtype: DType::Bool,
                                    }),
                                    then_val: Box::new(PureExpr::Val(ih.slot_vals[2])),
                                    else_val: Box::new(PureExpr::Val(ih.slot_vals[3])),
                                    dtype: ih.dtype,
                                }),
                                dtype: ih.dtype,
                            }),
                            dtype: ih.dtype,
                        };
                        let cond_fast = PureExpr::Binary {
                            op: PureBinaryOp::Lt,
                            lhs: Box::new(b_expr),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                                MAX_INNER_PRELOAD_SLOTS as i32,
                            ))),
                            dtype: DType::Bool,
                        };
                        let then_sc = lowerer.fresh_scope();
                        let else_sc = lowerer.fresh_scope();
                        let fallback_v = lowerer.fresh_val();
                        new_inner_stmts.push((
                            isid,
                            Stmt::If {
                                cond: cond_fast,
                                then_block: Block {
                                    scope: then_sc,
                                    domain: within_domain,
                                    params: Vec::new(),
                                    stmts: Vec::new(),
                                    yields: Vec::new(),
                                    local_scratches: Vec::new(),
                                },
                                else_block: Block {
                                    scope: else_sc,
                                    domain: within_domain,
                                    params: Vec::new(),
                                    stmts: vec![(
                                        lowerer.fresh_stmt(),
                                        Stmt::Load {
                                            scope: else_sc,
                                            dst: fallback_v,
                                            tensor: ih.tensor,
                                            indices: ih.indices.clone(),
                                            dtype: ih.dtype,
                                            component: ih.component,
                                        },
                                    )],
                                    yields: Vec::new(),
                                    local_scratches: Vec::new(),
                                },
                                joins: vec![(
                                    RegionParam::Scalar(ih.dst, ih.dtype),
                                    RegionValue::Scalar(sel_expr, ih.dtype),
                                    RegionValue::Scalar(PureExpr::Val(fallback_v), ih.dtype),
                                )],
                            },
                        ));
                    } else {
                        new_inner_stmts.push((isid, is));
                    }
                }
                inner_body.stmts = new_inner_stmts;
            }
        }

        // Substitute `Axis(k)` -> `Val(k_reconstructed_val)` and carry vals -> inner carry vals.
        lowerer.remap_group_stmt::<false>(within_scope, &mut cloned_stmt);
        within_stmts.push((*sid, cloned_stmt));
    }

    let inner_carries: Vec<(ValId, DType, PureExpr, PureExpr)> = carries
        .iter()
        .enumerate()
        .map(|(ci, (_, dt, _, next))| {
            let new_next = lowerer.subst_expr(next);
            (
                inner_carry_vals[ci],
                *dt,
                PureExpr::Val(mid_carry_vals[ci]),
                new_next,
            )
        })
        .collect();

    g_stmts.push((
        lowerer.fresh_stmt(),
        Stmt::For {
            domain: within_domain,
            axis: within_axis,
            parallel: false,
            start: SymExpr::Const(0),
            end: SymExpr::Const(group_g),
            step: SymExpr::Const(1),
            carries: inner_carries,
            body: Block {
                scope: within_scope,
                domain: within_domain,
                params: Vec::new(),
                stmts: within_stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
    ));

    let outer_g_carries: Vec<(ValId, DType, PureExpr, PureExpr)> = carries
        .iter()
        .enumerate()
        .map(|(ci, (_, dt, init, _))| {
            (
                mid_carry_vals[ci],
                *dt,
                init.clone(),
                PureExpr::Val(inner_carry_vals[ci]),
            )
        })
        .collect();

    let outer_g_for = (
        *orig_stmt_id,
        Stmt::For {
            domain: *domain,
            axis: g_axis,
            parallel: false,
            start: SymExpr::Const(0),
            end: num_groups_sym,
            step: SymExpr::Const(1),
            carries: outer_g_carries,
            body: Block {
                scope: g_scope,
                domain: *domain,
                params: Vec::new(),
                stmts: g_stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
    );

    // 5. Build the tail loop `for k_tail in (D / G) * G .. D` with fresh IDs inside its body,
    //    defining the original `carries` from `mid_carry_vals`.
    let tail_domain = lowerer.fresh_domain(WorkDomainKind::SequentialCarry, false);
    lowerer.val_subst.clear();
    let mut tail_axis = *k_axis;
    lowerer.rename_group_axis(&mut tail_axis);
    let mut tail_body = body.clone();
    tail_body.domain = tail_domain;
    lowerer.remap_group_block::<true>(&mut tail_body);
    let tail_carries: Vec<(ValId, DType, PureExpr, PureExpr)> = carries
        .iter()
        .enumerate()
        .map(|(ci, (orig_v, dt, _, next))| {
            let remapped_next = lowerer.subst_expr(next);
            (*orig_v, *dt, PureExpr::Val(mid_carry_vals[ci]), remapped_next)
        })
        .collect();
    let tail_stmt_id = lowerer.fresh_stmt();
    let tail_for = (
        tail_stmt_id,
        Stmt::For {
            domain: tail_domain,
            axis: tail_axis,
            parallel: false,
            start: full_end_sym,
            end: end.clone(),
            step: SymExpr::Const(1),
            carries: tail_carries,
            body: tail_body,
        },
    );

    lowerer.val_subst.clear();
    lowerer.axis_subst.clear();
    lowerer.origin_stack.pop();
    Some(vec![outer_g_for, tail_for])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::{eval_program, InterpArg, InterpTensor, InterpValue};
    use crate::compute::lift::ComputationBuilder;
    use crate::compute::{EntryInstanceId, LoweredStmtOrigin, OriginEffect, OriginRole, SourceOrigin};
    use crate::{
        PhysicalView, PrecisionContract, StorageAccess, StorageId, TensorDecl, TensorRole,
        LoopProgram, WorkDomainId, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_lang::registry::dense;

    fn run_on_fixture(program: &mut LoopProgram) -> bool {
        let mut builder = ComputationBuilder::new();
        let root = builder.add_work_domain(WorkDomainKind::StraightLine, false);
        let body = builder.new_block(root);
        let source = builder.build(body, RegionValue::Tuple(vec![]));
        let entry_instance = EntryInstanceId(1);
        let mut lowerer = Lowerer::new(&source, entry_instance, Default::default());
        // The handwritten input occupies the low IDs in every namespace.
        lowerer.next_axis_id = 100;
        lowerer.next_val_id = 100;
        lowerer.next_domain_id = 100;
        lowerer.next_scope_id = 100;
        lowerer.next_stmt_id = 100;
        lowerer.work_domains = std::mem::take(&mut program.work_domains);
        for &(stmt_id, _) in &program.body.stmts {
            lowerer.origins.record_stmt(stmt_id, LoweredStmtOrigin {
                origin: SourceOrigin { entry_instance, stmt_id },
                role: OriginRole::ScalarOrControl,
                effect: OriginEffect::ControlFlow,
            });
        }
        let changed = apply(&mut lowerer, &mut program.body);
        program.work_domains = lowerer.work_domains;
        changed
    }

    fn make_dense_decl(id: u32, dtype: DType, extents: Vec<SymExpr>, role: TensorRole) -> TensorDecl {
        let mut strides = vec![SymExpr::Const(1); extents.len()];
        for i in (0..extents.len().saturating_sub(1)).rev() {
            strides[i] = SymExpr::Mul(
                Box::new(strides[i + 1].clone()),
                Box::new(extents[i + 1].clone()),
            )
            .simplify();
        }
        TensorDecl {
            id: TensorId(id),
            view: PhysicalView {
                storage: StorageId(id),
                repr: dense(dtype),
                decoded_dtype: dtype,
                extents,
                strides,
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: if role == TensorRole::Output {
                    StorageAccess::DeviceReadWrite
                } else {
                    StorageAccess::DeviceRead
                },
                slab: None,
            },
            role,
        }
    }

    fn check_ssa_dominance(program: &LoopProgram) -> Result<(), String> {
        let mut init_vals: HashSet<ValId> = HashSet::new();
        for p in &program.params {
            if let RegionParam::Scalar(v, _) = *p {
                init_vals.insert(v);
            }
        }
        let init_axes: HashSet<AxisId> = HashSet::new();
        fn check_expr(
            e: &PureExpr,
            vals: &HashSet<ValId>,
            axes: &HashSet<AxisId>,
        ) -> Result<(), String> {
            match e {
                PureExpr::Val(v) if !vals.contains(v) => {
                    Err(format!("use of undefined ValId({:?})", v))
                }
                PureExpr::Axis(a) if !axes.contains(a) => {
                    Err(format!("use of undefined AxisId({:?})", a))
                }
                PureExpr::Unary { arg, .. }
                | PureExpr::Cast { arg, .. }
                | PureExpr::RoundTo { arg, .. }
                | PureExpr::Bitcast { arg, .. } => check_expr(arg, vals, axes),
                PureExpr::Binary { lhs, rhs, .. } => {
                    check_expr(lhs, vals, axes)?;
                    check_expr(rhs, vals, axes)
                }
                PureExpr::Fma { a, b, c, .. } => {
                    check_expr(a, vals, axes)?;
                    check_expr(b, vals, axes)?;
                    check_expr(c, vals, axes)
                }
                PureExpr::Select {
                    cond,
                    then_val,
                    else_val,
                    ..
                } => {
                    check_expr(cond, vals, axes)?;
                    check_expr(then_val, vals, axes)?;
                    check_expr(else_val, vals, axes)
                }
                PureExpr::Math { args, .. } => {
                    for a in args {
                        check_expr(a, vals, axes)?;
                    }
                    Ok(())
                }
                PureExpr::Val(_)
                | PureExpr::Axis(_)
                | PureExpr::Const(_)
                | PureExpr::Extent { .. } => Ok(()),
            }
        }
        fn check_block(
            b: &Block,
            vals: &mut HashSet<ValId>,
            axes: &mut HashSet<AxisId>,
        ) -> Result<(), String> {
            for (_, s) in &b.stmts {
                match s {
                    Stmt::Let { dst, expr, .. } => {
                        check_expr(expr, vals, axes)?;
                        vals.insert(*dst);
                    }
                    Stmt::DivRem { dst, lhs, rhs, .. } => {
                        check_expr(lhs, vals, axes)?;
                        check_expr(rhs, vals, axes)?;
                        vals.insert(*dst);
                    }
                    Stmt::Load { dst, indices, .. } => {
                        for ix in indices {
                            check_expr(ix, vals, axes)?;
                        }
                        vals.insert(*dst);
                    }
                    Stmt::Store { indices, value, .. } => {
                        for ix in indices {
                            check_expr(ix, vals, axes)?;
                        }
                        check_expr(value, vals, axes)?;
                    }
                    Stmt::If {
                        cond,
                        then_block,
                        else_block,
                        joins,
                    } => {
                        check_expr(cond, vals, axes)?;
                        let mut tv = vals.clone();
                        let mut ta = axes.clone();
                        check_block(then_block, &mut tv, &mut ta)?;
                        let mut ev = vals.clone();
                        let mut ea = axes.clone();
                        check_block(else_block, &mut ev, &mut ea)?;
                        for (rp, ty, ey) in joins {
                            if let RegionValue::Scalar(e, _) = ty {
                                check_expr(e, &tv, &ta)?;
                            }
                            if let RegionValue::Scalar(e, _) = ey {
                                check_expr(e, &ev, &ea)?;
                            }
                            if let RegionParam::Scalar(v, _) = *rp {
                                vals.insert(v);
                            }
                        }
                    }
                    Stmt::For {
                        axis,
                        carries,
                        body,
                        ..
                    } => {
                        for (_, _, init, _) in carries {
                            check_expr(init, vals, axes)?;
                        }
                        let mut bv = vals.clone();
                        let mut ba = axes.clone();
                        ba.insert(*axis);
                        for (cv, ..) in carries {
                            bv.insert(*cv);
                        }
                        check_block(body, &mut bv, &mut ba)?;
                        for (_, _, _, next) in carries {
                            check_expr(next, &bv, &ba)?;
                        }
                        for (cv, ..) in carries {
                            vals.insert(*cv);
                        }
                    }
                    Stmt::Repack {
                        src_batch_indices,
                        src_byte_offset,
                        dst_batch_indices,
                        row_unit,
                        k_unit,
                        ..
                    } => {
                        for ix in src_batch_indices {
                            check_expr(ix, vals, axes)?;
                        }
                        if let Some(off) = src_byte_offset {
                            check_expr(off, vals, axes)?;
                        }
                        for ix in dst_batch_indices {
                            check_expr(ix, vals, axes)?;
                        }
                        if let Some(ru) = row_unit {
                            check_expr(ru, vals, axes)?;
                        }
                        check_expr(k_unit, vals, axes)?;
                    }
                    Stmt::Atomic {
                        dst_val,
                        indices,
                        args,
                        ..
                    } => {
                        for ix in indices {
                            check_expr(ix, vals, axes)?;
                        }
                        for a in args {
                            check_expr(a, vals, axes)?;
                        }
                        vals.insert(*dst_val);
                    }
                    Stmt::While {
                        cond_block,
                        cond,
                        carries,
                        body,
                        ..
                    } => {
                        for (_, _, init, _) in carries {
                            check_expr(init, vals, axes)?;
                        }
                        let mut bv = vals.clone();
                        let mut ba = axes.clone();
                        for (cv, ..) in carries {
                            bv.insert(*cv);
                        }
                        check_block(cond_block, &mut bv, &mut ba)?;
                        check_expr(cond, &bv, &ba)?;
                        check_block(body, &mut bv, &mut ba)?;
                        for (_, _, _, next) in carries {
                            check_expr(next, &bv, &ba)?;
                        }
                        for (cv, ..) in carries {
                            vals.insert(*cv);
                        }
                    }
                    Stmt::Check { cond, .. } => {
                        check_expr(cond, vals, axes)?;
                    }
                    Stmt::Return { value } => {
                        if let RegionValue::Scalar(e, _) = value {
                            check_expr(e, vals, axes)?;
                        }
                    }
                }
            }
            Ok(())
        }
        let mut v = init_vals;
        let mut a = init_axes;
        check_block(&program.body, &mut v, &mut a)
    }

    #[test]
    fn negative_witness_direct_loop_local_def_is_not_hoisted() {
        // `for k in 0..64 { g = k / 32; t = map[0]; x = A[t, g]; acc += x }`
        // `t` is NOT `k`-dependent, yet defined inside `for k` — hoisting `A[t, g]`
        // before `for within` would violate SSA dominance!
        let mut prog = LoopProgram {
            source_hash: 1,
            params: vec![],
            tensors: vec![
                make_dense_decl(0, DType::I32, vec![SymExpr::Const(1)], TensorRole::Input),
                make_dense_decl(
                    1,
                    DType::F32,
                    vec![SymExpr::Const(4), SymExpr::Const(2)],
                    TensorRole::Input,
                ),
                make_dense_decl(2, DType::F32, vec![SymExpr::Const(1)], TensorRole::Output),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(10),
                        Stmt::For {
                            domain: WorkDomainId(1),
                            axis: AxisId(0),
                            parallel: false,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(64),
                            step: SymExpr::Const(1),
                            carries: vec![(
                                ValId(10),
                                DType::F32,
                                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                                PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Val(ValId(10))),
                                    rhs: Box::new(PureExpr::Val(ValId(3))),
                                    dtype: DType::F32,
                                },
                            )],
                            body: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(1),
                                        Stmt::DivRem {
                                            dst: ValId(1),
                                            is_rem: false,
                                            lhs: PureExpr::Axis(AxisId(0)),
                                            rhs: PureExpr::Const(ReferenceScalar::I32(32)),
                                            dtype: DType::I32,
                                        },
                                    ),
                                    (
                                        StmtId(2),
                                        Stmt::Load {
                                            scope: ControlScopeId(1),
                                            dst: ValId(2),
                                            tensor: TensorId(0),
                                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                            dtype: DType::I32,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(3),
                                        Stmt::Load {
                                            scope: ControlScopeId(1),
                                            dst: ValId(3),
                                            tensor: TensorId(1),
                                            indices: vec![
                                                PureExpr::Val(ValId(2)),
                                                PureExpr::Val(ValId(1)),
                                            ],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    ),
                    (
                        StmtId(11),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(2),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Val(ValId(10)),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            precision: PrecisionContract::Exact,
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
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };
        assert!(
            !run_on_fixture(&mut prog),
            "must NOT hoist load referencing loop-local `t = map[0]`"
        );
        check_ssa_dominance(&prog).expect("SSA dominance must hold");
    }

    #[test]
    fn negative_witness_nested_if_join_in_inner_loop_is_not_hoisted() {
        // `for k in 0..64 { g = k/32; for b in 0..4 { j = if (b == 0) { 0 } else { 1 }; x = A[g, j]; acc += x } }`
        let mut prog = LoopProgram {
            source_hash: 2,
            params: vec![],
            tensors: vec![
                make_dense_decl(
                    0,
                    DType::F32,
                    vec![SymExpr::Const(2), SymExpr::Const(4)],
                    TensorRole::Input,
                ),
                make_dense_decl(1, DType::F32, vec![SymExpr::Const(1)], TensorRole::Output),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(20),
                        Stmt::For {
                            domain: WorkDomainId(1),
                            axis: AxisId(0),
                            parallel: false,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(64),
                            step: SymExpr::Const(1),
                            carries: vec![(
                                ValId(10),
                                DType::F32,
                                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                                PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Val(ValId(10))),
                                    rhs: Box::new(PureExpr::Val(ValId(20))),
                                    dtype: DType::F32,
                                },
                            )],
                            body: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(1),
                                        Stmt::DivRem {
                                            dst: ValId(1),
                                            is_rem: false,
                                            lhs: PureExpr::Axis(AxisId(0)),
                                            rhs: PureExpr::Const(ReferenceScalar::I32(32)),
                                            dtype: DType::I32,
                                        },
                                    ),
                                    (
                                        StmtId(2),
                                        Stmt::For {
                                            domain: WorkDomainId(2),
                                            axis: AxisId(1),
                                            parallel: false,
                                            start: SymExpr::Const(0),
                                            end: SymExpr::Const(4),
                                            step: SymExpr::Const(1),
                                            carries: vec![(
                                                ValId(20),
                                                DType::F32,
                                                PureExpr::Const(ReferenceScalar::F32(
                                                    0.0f32.to_bits(),
                                                )),
                                                PureExpr::Binary {
                                                    op: PureBinaryOp::Add,
                                                    lhs: Box::new(PureExpr::Val(ValId(20))),
                                                    rhs: Box::new(PureExpr::Val(ValId(4))),
                                                    dtype: DType::F32,
                                                },
                                            )],
                                            body: Block {
                                                scope: ControlScopeId(2),
                                                domain: WorkDomainId(2),
                                                params: vec![],
                                                stmts: vec![
                                                    (
                                                        StmtId(3),
                                                        Stmt::If {
                                                            cond: PureExpr::Binary {
                                                                op: PureBinaryOp::Eq,
                                                                lhs: Box::new(PureExpr::Axis(
                                                                    AxisId(1),
                                                                )),
                                                                rhs: Box::new(PureExpr::Const(
                                                                    ReferenceScalar::I32(0),
                                                                )),
                                                                dtype: DType::Bool,
                                                            },
                                                            then_block: Block {
                                                                scope: ControlScopeId(3),
                                                                domain: WorkDomainId(2),
                                                                params: vec![],
                                                                stmts: vec![],
                                                                yields: vec![],
                                                                local_scratches: vec![],
                                                            },
                                                            else_block: Block {
                                                                scope: ControlScopeId(4),
                                                                domain: WorkDomainId(2),
                                                                params: vec![],
                                                                stmts: vec![],
                                                                yields: vec![],
                                                                local_scratches: vec![],
                                                            },
                                                            joins: vec![(
                                                                RegionParam::Scalar(
                                                                    ValId(3),
                                                                    DType::I32,
                                                                ),
                                                                RegionValue::Scalar(
                                                                    PureExpr::Const(
                                                                        ReferenceScalar::I32(0),
                                                                    ),
                                                                    DType::I32,
                                                                ),
                                                                RegionValue::Scalar(
                                                                    PureExpr::Const(
                                                                        ReferenceScalar::I32(1),
                                                                    ),
                                                                    DType::I32,
                                                                ),
                                                            )],
                                                        },
                                                    ),
                                                    (
                                                        StmtId(4),
                                                        Stmt::Load {
                                                            scope: ControlScopeId(2),
                                                            dst: ValId(4),
                                                            tensor: TensorId(0),
                                                            indices: vec![
                                                                PureExpr::Val(ValId(1)),
                                                                PureExpr::Binary {
                                                                    op: PureBinaryOp::Add,
                                                                    lhs: Box::new(PureExpr::Axis(
                                                                        AxisId(1),
                                                                    )),
                                                                    rhs: Box::new(PureExpr::Val(
                                                                        ValId(3),
                                                                    )),
                                                                    dtype: DType::I32,
                                                                },
                                                            ],
                                                            dtype: DType::F32,
                                                            component: None,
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
                        },
                    ),
                    (
                        StmtId(21),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(1),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Val(ValId(10)),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            precision: PrecisionContract::Exact,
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
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };
        assert!(
            !run_on_fixture(&mut prog),
            "must NOT hoist inner load referencing nested If join ValId(3)"
        );
        check_ssa_dominance(&prog).expect("SSA dominance must hold");
    }

    #[test]
    fn negative_witness_m9yzew_nonempty_else_load_is_not_strengthened() {
        // `i == N`, `g = i < N`, `c = i >= N`, `x = if c { 0 } else { A[i] }`, `s = g && x > 0`
        // Strengthening `c` -> `g && c` would newly execute `else { A[i] }` at `i == N` (OOB!).
        let mut prog = LoopProgram {
            source_hash: 3,
            params: vec![
                RegionParam::Scalar(ValId(0), DType::I32),
                RegionParam::Tensor(TensorId(0)),
                RegionParam::Tensor(TensorId(1)),
            ], // i, A, out
            tensors: vec![
                make_dense_decl(0, DType::I32, vec![SymExpr::Const(4)], TensorRole::Input),
                make_dense_decl(1, DType::I32, vec![SymExpr::Const(1)], TensorRole::Output),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(1),
                        Stmt::Let {
                            dst: ValId(1),
                            dtype: DType::Bool,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Lt,
                                lhs: Box::new(PureExpr::Val(ValId(0))),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(4))),
                                dtype: DType::Bool,
                            },
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::Let {
                            dst: ValId(2),
                            dtype: DType::Bool,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Ge,
                                lhs: Box::new(PureExpr::Val(ValId(0))),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(4))),
                                dtype: DType::Bool,
                            },
                        },
                    ),
                    (
                        StmtId(3),
                        Stmt::If {
                            cond: PureExpr::Val(ValId(2)),
                            then_block: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(0),
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            else_block: Block {
                                scope: ControlScopeId(2),
                                domain: WorkDomainId(0),
                                params: vec![],
                                stmts: vec![(
                                    StmtId(4),
                                    Stmt::Load {
                                        scope: ControlScopeId(2),
                                        dst: ValId(4),
                                        tensor: TensorId(0),
                                        indices: vec![PureExpr::Val(ValId(0))],
                                        dtype: DType::I32,
                                        component: None,
                                    },
                                )],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            joins: vec![(
                                RegionParam::Scalar(ValId(5), DType::I32),
                                RegionValue::Scalar(
                                    PureExpr::Const(ReferenceScalar::I32(0)),
                                    DType::I32,
                                ),
                                RegionValue::Scalar(PureExpr::Val(ValId(4)), DType::I32),
                            )],
                        },
                    ),
                    (
                        StmtId(5),
                        Stmt::Let {
                            dst: ValId(6),
                            dtype: DType::Bool,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::LogicalAnd,
                                lhs: Box::new(PureExpr::Val(ValId(1))),
                                rhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Gt,
                                    lhs: Box::new(PureExpr::Val(ValId(5))),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                                    dtype: DType::Bool,
                                }),
                                dtype: DType::Bool,
                            },
                        },
                    ),
                    (
                        StmtId(6),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(1),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Select {
                                cond: Box::new(PureExpr::Val(ValId(6))),
                                then_val: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                else_val: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                                dtype: DType::I32,
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            precision: PrecisionContract::Exact,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        assert!(
            !run_on_fixture(&mut prog),
            "must NOT strengthen Stmt::If whose else arm contains a Load (would OOB at i == N)"
        );
        // Verify safe execution at i == 4 (N):
        let outcome = eval_program(
            &prog,
            &[
                InterpArg::Scalar(ReferenceScalar::I32(4)),
                InterpArg::Tensor(InterpTensor::from_i32(vec![4], &[1, 2, 3, 4])),
                InterpArg::Tensor(InterpTensor::from_i32(vec![1], &[99])),
            ],
        );
        if let InterpValue::Tensor(t) = outcome.result {
            assert_eq!(t.data, vec![ReferenceScalar::I32(0)]);
        } else {
            panic!("expected Tensor output");
        }
    }

    #[test]
    fn positive_witness_d33_tail_and_b6_fallback_ssa_and_exact_parity() {
        // `for k in 0..33 { g = k/32; s = S[g]; inner = sum_{b in 0..6} T[g, b]; acc += s + inner }`
        // Exercises BOTH `D = 33` (1 full group of 32 + 1 tail element) AND `B_end = 6` (`b >= 4` fallback)!
        let orig = LoopProgram {
            source_hash: 4,
            params: vec![
                RegionParam::Tensor(TensorId(0)),
                RegionParam::Tensor(TensorId(1)),
                RegionParam::Tensor(TensorId(2)),
            ],
            tensors: vec![
                make_dense_decl(0, DType::F32, vec![SymExpr::Const(2)], TensorRole::Input),
                make_dense_decl(
                    1,
                    DType::F32,
                    vec![SymExpr::Const(2), SymExpr::Const(6)],
                    TensorRole::Input,
                ),
                make_dense_decl(2, DType::F32, vec![SymExpr::Const(1)], TensorRole::Output),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(20),
                        Stmt::For {
                            domain: WorkDomainId(1),
                            axis: AxisId(0),
                            parallel: false,
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(33),
                            step: SymExpr::Const(1),
                            carries: vec![(
                                ValId(10),
                                DType::F32,
                                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                                PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Val(ValId(10))),
                                    rhs: Box::new(PureExpr::Binary {
                                        op: PureBinaryOp::Add,
                                        lhs: Box::new(PureExpr::Val(ValId(2))),
                                        rhs: Box::new(PureExpr::Val(ValId(20))),
                                        dtype: DType::F32,
                                    }),
                                    dtype: DType::F32,
                                },
                            )],
                            body: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(1),
                                        Stmt::DivRem {
                                            dst: ValId(1),
                                            is_rem: false,
                                            lhs: PureExpr::Axis(AxisId(0)),
                                            rhs: PureExpr::Const(ReferenceScalar::I32(32)),
                                            dtype: DType::I32,
                                        },
                                    ),
                                    (
                                        StmtId(2),
                                        Stmt::Load {
                                            scope: ControlScopeId(1),
                                            dst: ValId(2),
                                            tensor: TensorId(0),
                                            indices: vec![PureExpr::Val(ValId(1))],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(3),
                                        Stmt::For {
                                            domain: WorkDomainId(2),
                                            axis: AxisId(1),
                                            parallel: false,
                                            start: SymExpr::Const(0),
                                            end: SymExpr::Const(6),
                                            step: SymExpr::Const(1),
                                            carries: vec![(
                                                ValId(20),
                                                DType::F32,
                                                PureExpr::Const(ReferenceScalar::F32(
                                                    0.0f32.to_bits(),
                                                )),
                                                PureExpr::Binary {
                                                    op: PureBinaryOp::Add,
                                                    lhs: Box::new(PureExpr::Val(ValId(20))),
                                                    rhs: Box::new(PureExpr::Val(ValId(3))),
                                                    dtype: DType::F32,
                                                },
                                            )],
                                            body: Block {
                                                scope: ControlScopeId(2),
                                                domain: WorkDomainId(2),
                                                params: vec![],
                                                stmts: vec![(
                                                    StmtId(4),
                                                    Stmt::Load {
                                                        scope: ControlScopeId(2),
                                                        dst: ValId(3),
                                                        tensor: TensorId(1),
                                                        indices: vec![
                                                            PureExpr::Val(ValId(1)),
                                                            PureExpr::Axis(AxisId(1)),
                                                        ],
                                                        dtype: DType::F32,
                                                        component: None,
                                                    },
                                                )],
                                                yields: vec![],
                                                local_scratches: vec![],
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
                        StmtId(21),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(2),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Val(ValId(10)),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            precision: PrecisionContract::Exact,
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
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };

        let mut opt = orig.clone();
        assert!(
            run_on_fixture(&mut opt),
            "must hoist direct S[g] and inner T[g, b]"
        );
        check_ssa_dominance(&opt).expect("transformed LoopProgram must satisfy strict SSA dominance");

        let s_data = [0.25f32, 1.5];
        let t_data = [
            0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, // g = 0 (b=0..6 exercises b>=4 fallback!)
            1.1, 1.2, 1.3, 1.4, 1.5, 1.6, // g = 1 (tail k=32!)
        ];
        let args = || {
            vec![
                InterpArg::Tensor(InterpTensor::from_f32(vec![2], &s_data)),
                InterpArg::Tensor(InterpTensor::from_f32(vec![2, 6], &t_data)),
                InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
            ]
        };
        let r_orig = eval_program(&orig, &args());
        let r_opt = eval_program(&opt, &args());
        if let (InterpValue::Tensor(to), InterpValue::Tensor(tn)) = (r_orig.result, r_opt.result) {
            assert_eq!(
                to.data, tn.data,
                "D=33 + B_end=6 must be bit-for-bit identical"
            );
        } else {
            panic!("expected Tensor output");
        }
    }
}

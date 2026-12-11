//! Pure symbolic and finite integer bound-proof helpers for `seismic-loop-ir`.
//!
//! Extracted from `opt_recurrence.rs` so `boundary_oracle.rs` and any other
//! range/bounds consumer have zero dependency on the legacy recurrence
//! distribution pass.

use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;

use crate::analysis::RangeEnv;
use crate::{AxisId, PureBinaryOp, PureExpr, SymExpr, TensorDecl, ValId};

pub(crate) fn sym_eq(a: &SymExpr, b: &SymExpr) -> bool {
    let a = a.simplify();
    let b = b.simplify();
    a == b || SymExpr::Sub(Box::new(a), Box::new(b)).simplify() == SymExpr::Const(0)
}

pub(crate) fn strip_cast(expr: &PureExpr) -> &PureExpr {
    match expr {
        PureExpr::Cast { arg, from, to }
            if from == to
                || matches!(
                    (from, to),
                    (DType::I32, DType::U32) | (DType::U32, DType::I32)
                ) =>
        {
            strip_cast(arg)
        }
        other => other,
    }
}

pub(crate) fn resolve_let<'a>(
    expr: &'a PureExpr,
    defs: &'a HashMap<ValId, PureExpr>,
) -> &'a PureExpr {
    let mut cur = strip_cast(expr);
    for _ in 0..16 {
        if let PureExpr::Val(v) = cur {
            if let Some(next) = defs.get(v) {
                cur = strip_cast(next);
                continue;
            }
        }
        break;
    }
    cur
}

pub(crate) fn resolve_sym_extent(sym: &SymExpr, tensors: &[TensorDecl], depth: usize) -> SymExpr {
    if depth > 6 {
        return sym.clone();
    }
    match sym {
        SymExpr::Extent { tensor, axis } => {
            if let Some(decl) = tensors.get(tensor.0 as usize) {
                if let Some(ext) = decl.view.extents.get(*axis) {
                    if ext != sym {
                        return resolve_sym_extent(ext, tensors, depth + 1);
                    }
                }
            }
            sym.clone()
        }
        SymExpr::Add(a, b) => SymExpr::Add(
            Box::new(resolve_sym_extent(a, tensors, depth + 1)),
            Box::new(resolve_sym_extent(b, tensors, depth + 1)),
        ),
        SymExpr::Sub(a, b) => SymExpr::Sub(
            Box::new(resolve_sym_extent(a, tensors, depth + 1)),
            Box::new(resolve_sym_extent(b, tensors, depth + 1)),
        ),
        SymExpr::Mul(a, b) => SymExpr::Mul(
            Box::new(resolve_sym_extent(a, tensors, depth + 1)),
            Box::new(resolve_sym_extent(b, tensors, depth + 1)),
        ),
        SymExpr::FloorDiv(a, b) => SymExpr::FloorDiv(
            Box::new(resolve_sym_extent(a, tensors, depth + 1)),
            Box::new(resolve_sym_extent(b, tensors, depth + 1)),
        ),
        SymExpr::CeilDiv(a, b) => SymExpr::CeilDiv(
            Box::new(resolve_sym_extent(a, tensors, depth + 1)),
            Box::new(resolve_sym_extent(b, tensors, depth + 1)),
        ),
        SymExpr::Max(a, b) => SymExpr::Max(
            Box::new(resolve_sym_extent(a, tensors, depth + 1)),
            Box::new(resolve_sym_extent(b, tensors, depth + 1)),
        ),
        SymExpr::Min(a, b) => SymExpr::Min(
            Box::new(resolve_sym_extent(a, tensors, depth + 1)),
            Box::new(resolve_sym_extent(b, tensors, depth + 1)),
        ),
        _ => sym.clone(),
    }
}

pub(crate) fn int_dtype_cap(dtype: DType) -> Option<u128> {
    match dtype {
        DType::I32 => Some(i32::MAX as u128),
        DType::U32 => Some(u32::MAX as u128),
        DType::U64 => Some(u64::MAX as u128),
        _ => None,
    }
}

pub(crate) fn sym_eq_comm_mul(a: &SymExpr, b: &SymExpr, tensors: &[TensorDecl]) -> bool {
    let a = resolve_sym_extent(a, tensors, 0).simplify();
    let b = resolve_sym_extent(b, tensors, 0).simplify();
    if sym_eq(&a, &b) {
        return true;
    }
    if let (SymExpr::Mul(al, ar), SymExpr::Mul(bl, br)) = (&a, &b) {
        (sym_eq_comm_mul(al, bl, tensors) && sym_eq_comm_mul(ar, br, tensors))
            || (sym_eq_comm_mul(al, br, tensors) && sym_eq_comm_mul(ar, bl, tensors))
    } else {
        false
    }
}

pub(crate) fn is_lossless_nonneg_int_cast(from: DType, to: DType) -> bool {
    matches!(
        (from, to),
        (DType::I32, DType::I32 | DType::U32 | DType::U64)
            | (DType::U32, DType::U32 | DType::U64)
            | (DType::U64, DType::U64)
    )
}

pub(crate) fn is_int_index_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::I32 | DType::U32 | DType::U64)
}

pub(crate) fn pure_to_sym_resolved(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (PureExpr, PureExpr, bool)>,
    tensors: &[TensorDecl],
    depth: usize,
) -> Option<SymExpr> {
    if depth > 12 {
        return None;
    }
    match resolve_let(expr, defs) {
        PureExpr::Const(ReferenceScalar::I32(c)) if *c >= 0 => Some(SymExpr::Const(i64::from(*c))),
        PureExpr::Const(ReferenceScalar::U32(c)) => Some(SymExpr::Const(i64::from(*c))),
        PureExpr::Const(ReferenceScalar::U64(c)) if *c <= i64::MAX as u64 => {
            Some(SymExpr::Const(*c as i64))
        }
        PureExpr::Extent { tensor, axis } => Some(
            resolve_sym_extent(
                &SymExpr::Extent {
                    tensor: *tensor,
                    axis: *axis,
                },
                tensors,
                0,
            )
            .simplify(),
        ),
        PureExpr::Val(v) => {
            let (lhs, rhs, is_rem) = div_rem_defs.get(v)?;
            if *is_rem {
                return None;
            }
            let l = pure_to_sym_resolved(lhs, defs, div_rem_defs, tensors, depth + 1)?;
            let r = pure_to_sym_resolved(rhs, defs, div_rem_defs, tensors, depth + 1)?;
            Some(SymExpr::FloorDiv(Box::new(l), Box::new(r)).simplify_u32_exact())
        }
        PureExpr::Cast { arg, from, to } => {
            if is_lossless_nonneg_int_cast(*from, *to) {
                pure_to_sym_resolved(arg, defs, div_rem_defs, tensors, depth + 1)
            } else {
                None
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            dtype,
        } if is_int_index_dtype(*dtype) => {
            let l = pure_to_sym_resolved(lhs, defs, div_rem_defs, tensors, depth + 1)?;
            let r = pure_to_sym_resolved(rhs, defs, div_rem_defs, tensors, depth + 1)?;
            Some(SymExpr::Mul(Box::new(l), Box::new(r)).simplify())
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            dtype,
        } if is_int_index_dtype(*dtype) => {
            let l = pure_to_sym_resolved(lhs, defs, div_rem_defs, tensors, depth + 1)?;
            let r = pure_to_sym_resolved(rhs, defs, div_rem_defs, tensors, depth + 1)?;
            Some(SymExpr::Add(Box::new(l), Box::new(r)).simplify())
        }
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs,
            rhs,
            dtype,
        } if is_int_index_dtype(*dtype) => {
            let l = pure_to_sym_resolved(lhs, defs, div_rem_defs, tensors, depth + 1)?;
            let r = pure_to_sym_resolved(rhs, defs, div_rem_defs, tensors, depth + 1)?;
            Some(SymExpr::Sub(Box::new(l), Box::new(r)).simplify())
        }
        _ => None,
    }
}

/// Structurally prove a symbolic strict upper bound `B` (`0 <= expr < B`) for
/// non-negative index expressions such as loop axes (`ax < end`), remainders
/// (`x % d < d`), scaled-axis quotients (`(ax * m) / end < m`), and `If`-joins.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pure_sym_strict_upper_bound(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: &HashMap<ValId, (PureExpr, PureExpr)>,
    val_dtypes: &HashMap<ValId, DType>,
    nonneg_vals: &HashSet<ValId>,
    axis_ends: &HashMap<AxisId, SymExpr>,
    tensors: &[TensorDecl],
    depth: usize,
) -> Option<SymExpr> {
    if depth > 12 {
        return None;
    }
    match resolve_let(expr, defs) {
        PureExpr::Axis(ax) => axis_ends
            .get(ax)
            .map(|end| resolve_sym_extent(end, tensors, 0).simplify()),
        PureExpr::Cast { arg, from, to } => {
            if is_lossless_nonneg_int_cast(*from, *to) {
                pure_sym_strict_upper_bound(
                    arg,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                )
            } else {
                None
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            dtype,
        } if is_int_index_dtype(*dtype) => {
            // `x * 1` or `1 * x` preserves strict upper bound of `x`.
            if matches!(
                resolve_let(rhs, defs),
                PureExpr::Const(
                    ReferenceScalar::I32(1)
                        | ReferenceScalar::U32(1)
                        | ReferenceScalar::U64(1)
                )
            ) {
                return pure_sym_strict_upper_bound(
                    lhs,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                );
            }
            if matches!(
                resolve_let(lhs, defs),
                PureExpr::Const(
                    ReferenceScalar::I32(1)
                        | ReferenceScalar::U32(1)
                        | ReferenceScalar::U64(1)
                )
            ) {
                return pure_sym_strict_upper_bound(
                    rhs,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                );
            }
            None
        }
        PureExpr::Val(v) => {
            if let Some((lhs, rhs, is_rem)) = div_rem_defs.get(v) {
                if *is_rem {
                    if pure_is_nonneg(
                        lhs,
                        defs,
                        div_rem_defs,
                        if_join_defs,
                        val_dtypes,
                        nonneg_vals,
                        axis_ends,
                        tensors,
                        None,
                        depth + 1,
                    ) {
                        return pure_to_sym_resolved(rhs, defs, div_rem_defs, tensors, depth + 1);
                    }
                } else if let Some(rhs_sym) =
                    pure_to_sym_resolved(rhs, defs, div_rem_defs, tensors, depth + 1)
                {
                    if let PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: ml,
                        rhs: mr,
                        ..
                    } = resolve_let(lhs, defs)
                    {
                        // Require a typed non-negativity + intermediate-width non-overflow proof
                        // for `ml * mr` before canceling `(ml * mr) / rhs`: signed `i32`
                        // `(h * 65536) / 65536` wraps to `-32768` at `h = 32768`, and unsigned
                        // `u32` `(h * 65536) / 65536` wraps to `0` at `h = 65536`.
                        let product_fits_nonneg = pure_nonneg_upper_bound(
                            lhs,
                            defs,
                            div_rem_defs,
                            if_join_defs,
                            val_dtypes,
                            nonneg_vals,
                            axis_ends,
                            tensors,
                            depth + 1,
                        )
                        .is_some();
                        if product_fits_nonneg {
                            if let Some(lb) = pure_sym_strict_upper_bound(
                                ml,
                                defs,
                                div_rem_defs,
                                if_join_defs,
                                val_dtypes,
                                nonneg_vals,
                                axis_ends,
                                tensors,
                                depth + 1,
                            ) {
                                if sym_eq_comm_mul(&lb, &rhs_sym, tensors) {
                                    return pure_to_sym_resolved(
                                        mr,
                                        defs,
                                        div_rem_defs,
                                        tensors,
                                        depth + 1,
                                    );
                                }
                            }
                            if let Some(rb) = pure_sym_strict_upper_bound(
                                mr,
                                defs,
                                div_rem_defs,
                                if_join_defs,
                                val_dtypes,
                                nonneg_vals,
                                axis_ends,
                                tensors,
                                depth + 1,
                            ) {
                                if sym_eq_comm_mul(&rb, &rhs_sym, tensors) {
                                    return pure_to_sym_resolved(
                                        ml,
                                        defs,
                                        div_rem_defs,
                                        tensors,
                                        depth + 1,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if let Some((t, e)) = if_join_defs.get(v) {
                let bt = pure_sym_strict_upper_bound(
                    t,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                )?;
                let be = pure_sym_strict_upper_bound(
                    e,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                )?;
                if sym_eq_comm_mul(&bt, &be, tensors) {
                    return Some(bt);
                }
            }
            None
        }
        _ => None,
    }
}

/// Structurally prove a sound finite upper bound for a non-negative `PureExpr`.
/// Returns `None` if no upper bound can be proved (causing callers to fail closed
/// against fixed-width integer wraparound).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pure_nonneg_upper_bound(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: &HashMap<ValId, (PureExpr, PureExpr)>,
    val_dtypes: &HashMap<ValId, DType>,
    nonneg_vals: &HashSet<ValId>,
    axis_ends: &HashMap<AxisId, SymExpr>,
    tensors: &[TensorDecl],
    depth: usize,
) -> Option<u128> {
    if depth > 12 {
        return None;
    }
    match resolve_let(expr, defs) {
        PureExpr::Const(ReferenceScalar::I32(c)) if *c >= 0 => Some(*c as u128),
        PureExpr::Const(ReferenceScalar::U32(c)) => Some(u128::from(*c)),
        PureExpr::Const(ReferenceScalar::U64(c)) => Some(u128::from(*c)),
        PureExpr::Axis(ax) => {
            let end = axis_ends.get(ax)?;
            match resolve_sym_extent(end, tensors, 0).simplify() {
                SymExpr::Const(n) if n > 0 => Some((n - 1) as u128),
                SymExpr::Const(0) => Some(0),
                _ => None,
            }
        }
        PureExpr::Extent { tensor, axis } => match resolve_sym_extent(
            &SymExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            },
            tensors,
            0,
        )
        .simplify()
        {
            SymExpr::Const(n) if n >= 0 => Some(n as u128),
            _ => None,
        },
        PureExpr::Cast { arg, from, to } => match (from, to) {
            (DType::U32, DType::U64) => pure_nonneg_upper_bound(
                arg,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                depth + 1,
            )
            .or(Some(u128::from(u32::MAX))),
            (DType::U32, DType::U32) | (DType::I32, DType::I32) | (DType::U64, DType::U64) => {
                pure_nonneg_upper_bound(
                    arg,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                )
            }
            _ => None,
        },
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            dtype,
        } => {
            let cap = int_dtype_cap(*dtype)?;
            let a = pure_nonneg_upper_bound(
                lhs,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                depth + 1,
            )?;
            let b = pure_nonneg_upper_bound(
                rhs,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                depth + 1,
            )?;
            a.checked_add(b).filter(|&sum| sum <= cap)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            dtype,
        } => {
            let cap = int_dtype_cap(*dtype)?;
            let a = pure_nonneg_upper_bound(
                lhs,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                depth + 1,
            )?;
            let b = pure_nonneg_upper_bound(
                rhs,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                depth + 1,
            )?;
            a.checked_mul(b).filter(|&prod| prod <= cap)
        }
        PureExpr::Select {
            then_val, else_val, ..
        } => {
            let a = pure_nonneg_upper_bound(
                then_val,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                depth + 1,
            )?;
            let b = pure_nonneg_upper_bound(
                else_val,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                depth + 1,
            )?;
            Some(a.max(b))
        }
        PureExpr::Val(v) => {
            if let Some((lhs, rhs, is_rem)) = div_rem_defs.get(v) {
                let rhs_const = match resolve_let(rhs, defs) {
                    PureExpr::Const(ReferenceScalar::I32(d)) if *d > 0 => Some(*d as u128),
                    PureExpr::Const(ReferenceScalar::U32(d)) if *d > 0 => Some(u128::from(*d)),
                    PureExpr::Const(ReferenceScalar::U64(d)) if *d > 0 => Some(u128::from(*d)),
                    _ => None,
                };
                if let Some(d) = rhs_const {
                    if *is_rem
                        && pure_is_nonneg(
                            lhs,
                            defs,
                            div_rem_defs,
                            if_join_defs,
                            val_dtypes,
                            nonneg_vals,
                            axis_ends,
                            tensors,
                            None,
                            depth + 1,
                        )
                    {
                        return Some(d - 1);
                    }
                    if !*is_rem {
                        let a = pure_nonneg_upper_bound(
                            lhs,
                            defs,
                            div_rem_defs,
                            if_join_defs,
                            val_dtypes,
                            nonneg_vals,
                            axis_ends,
                            tensors,
                            depth + 1,
                        )?;
                        return Some(a / d);
                    }
                }
            }
            if let Some((t, e)) = if_join_defs.get(v) {
                let a = pure_nonneg_upper_bound(
                    t,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                )?;
                let b = pure_nonneg_upper_bound(
                    e,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                )?;
                return Some(a.max(b));
            }
            match val_dtypes.get(v) {
                Some(DType::U32) => Some(u128::from(u32::MAX)),
                Some(DType::U64) => Some(u128::from(u64::MAX)),
                _ => None,
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pure_is_nonneg(
    expr: &PureExpr,
    defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (PureExpr, PureExpr, bool)>,
    if_join_defs: &HashMap<ValId, (PureExpr, PureExpr)>,
    val_dtypes: &HashMap<ValId, DType>,
    nonneg_vals: &HashSet<ValId>,
    axis_ends: &HashMap<AxisId, SymExpr>,
    tensors: &[TensorDecl],
    range_env: Option<&RangeEnv>,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    let resolved = resolve_let(expr, defs);
    match resolved {
        PureExpr::Extent { .. } | PureExpr::Axis(_) => true,
        PureExpr::Const(ReferenceScalar::I32(c)) => *c >= 0,
        PureExpr::Const(ReferenceScalar::U32(_)) | PureExpr::Const(ReferenceScalar::U64(_)) => true,
        PureExpr::Cast { arg, from, to } => {
            if !is_int_index_dtype(*from) || !is_int_index_dtype(*to) {
                return false;
            }
            match (from, to) {
                (DType::U32 | DType::U64, DType::U32 | DType::U64) => true,
                (DType::I32, DType::I32 | DType::U32 | DType::U64) => pure_is_nonneg(
                    arg,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    range_env,
                    depth + 1,
                ),
                (DType::U32 | DType::U64, DType::I32) => {
                    range_env
                        .and_then(|re| re.eval_pure_range(arg))
                        .is_some_and(|r| r.lo >= 0 && r.fits_dtype(DType::I32))
                        || pure_nonneg_upper_bound(
                            arg,
                            defs,
                            div_rem_defs,
                            if_join_defs,
                            val_dtypes,
                            nonneg_vals,
                            axis_ends,
                            tensors,
                            depth + 1,
                        )
                        .is_some_and(|ub| ub <= i32::MAX as u128)
                }
                _ => false,
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add | PureBinaryOp::Mul,
            lhs,
            rhs,
            dtype,
        } => match dtype {
            DType::U32 | DType::U64 => true,
            DType::I32 => {
                if range_env
                    .and_then(|re| re.eval_pure_range(resolved))
                    .is_some_and(|r| r.lo >= 0)
                {
                    return true;
                }
                pure_is_nonneg(
                    lhs,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    range_env,
                    depth + 1,
                ) && pure_is_nonneg(
                    rhs,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    range_env,
                    depth + 1,
                ) && pure_nonneg_upper_bound(
                    resolved,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    depth + 1,
                )
                .is_some_and(|ub| ub <= i32::MAX as u128)
            }
            _ => false,
        },
        PureExpr::Select {
            then_val, else_val, ..
        } => {
            pure_is_nonneg(
                then_val,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                range_env,
                depth + 1,
            ) && pure_is_nonneg(
                else_val,
                defs,
                div_rem_defs,
                if_join_defs,
                val_dtypes,
                nonneg_vals,
                axis_ends,
                tensors,
                range_env,
                depth + 1,
            )
        }
        PureExpr::Val(v) => {
            if matches!(val_dtypes.get(v), Some(DType::U32 | DType::U64))
                || (nonneg_vals.contains(v)
                    && val_dtypes.get(v).is_none_or(|dt| is_int_index_dtype(*dt)))
            {
                return true;
            }
            if let Some((lhs, rhs, _)) = div_rem_defs.get(v) {
                return pure_is_nonneg(
                    lhs,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    range_env,
                    depth + 1,
                ) && pure_is_nonneg(
                    rhs,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    range_env,
                    depth + 1,
                );
            }
            if let Some((then_e, else_e)) = if_join_defs.get(v) {
                return pure_is_nonneg(
                    then_e,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    range_env,
                    depth + 1,
                ) && pure_is_nonneg(
                    else_e,
                    defs,
                    div_rem_defs,
                    if_join_defs,
                    val_dtypes,
                    nonneg_vals,
                    axis_ends,
                    tensors,
                    range_env,
                    depth + 1,
                );
            }
            false
        }
        _ => false,
    }
}

//! Constructive algebraic factorization of sequential loops into linear
//! recurrences (`Diagonal` or `DiagonalPlusRank1`) and zero-decay-safe WY
//! block-transfer evaluation.
//!
//! Invariants enforced by construction:
//! - Any loop with `has_side_effect == true` (observable checkpoint / stop
//!   boundary) is rejected immediately.
//! - Multi-outer-product updates (`u1 * w1^T + u2 * w2^T`) and nonlinear
//!   updates (`S * S`, `p * q`, transcendental/select/cast on state) are
//!   rejected with zero silent approximation — they remain sequential.
//! - `eval_wy_chunk` uses pairwise decay products `Gamma[i][j]` and unit
//!   lower-triangular forward substitution `(I + M)^{-1}` with ZERO divisions
//!   by `alpha`, so `alpha_t = 0.0` (hard state reset) is exact and NaN-free.

use std::collections::HashMap;

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::syntax::ast::UnaryOp;
use seismic_lang::types::DType;
use seismic_loop_ir::{Block, PureBinaryOp, PureExpr, RegionValue, Stmt, ValId};

use crate::LinearRecurrenceFactorization;

/// Exact algebraic decomposition of an expression with respect to `state_val` (`S`):
///
///   `expr == diag * S + sum_i (left_i * (right_i * S)) + bias`
///
/// where `diag`, `left_i`, `right_i`, and `bias` are strictly independent of `S`.
/// Rank-1 outer-product terms `(left_i, right_i)` are never collapsed into `diag`
/// or merged across distinct `(left, right)` pairs so rank >= 2 updates are
/// faithfully preserved and rejected by the zero-residual check.
#[derive(Clone, Debug)]
struct AffineStateForm {
    dtype: DType,
    diag: Option<PureExpr>,
    rank1_terms: Vec<(PureExpr, PureExpr)>,
    bias: Option<PureExpr>,
}

impl AffineStateForm {
    fn pure_const(expr: PureExpr, dtype: DType) -> Self {
        let bias = if is_zero_expr(&expr) {
            None
        } else {
            Some(expr)
        };
        Self {
            dtype,
            diag: None,
            rank1_terms: Vec::new(),
            bias,
        }
    }

    fn state_identity(dtype: DType) -> Self {
        Self {
            dtype,
            diag: Some(one_expr(dtype)),
            rank1_terms: Vec::new(),
            bias: None,
        }
    }

    fn is_state_independent(&self) -> bool {
        self.diag.is_none() && self.rank1_terms.is_empty()
    }

    fn negate(self) -> Self {
        Self {
            dtype: self.dtype,
            diag: self.diag.map(|e| negate_expr(e, self.dtype)),
            rank1_terms: self
                .rank1_terms
                .into_iter()
                .map(|(l, r)| (negate_expr(l, self.dtype), r))
                .collect(),
            bias: self.bias.map(|e| negate_expr(e, self.dtype)),
        }
    }

    fn add(self, other: Self) -> Self {
        let dtype = self.dtype;
        let diag = add_opt_expr(self.diag, other.diag, dtype);
        let bias = add_opt_expr(self.bias, other.bias, dtype);
        let mut rank1_terms = self.rank1_terms;
        for (l, r) in other.rank1_terms {
            push_rank1_term(&mut rank1_terms, l, r, dtype);
        }
        Self {
            dtype,
            diag,
            rank1_terms,
            bias,
        }
    }

    /// Multiply a state-independent factor `c` by a state-dependent form `rhs`.
    fn scale_left(c: PureExpr, rhs: Self) -> Self {
        let dtype = rhs.dtype;
        if is_zero_expr(&c) {
            return Self {
                dtype,
                diag: None,
                rank1_terms: Vec::new(),
                bias: None,
            };
        }
        let bias = rhs.bias.map(|b| mul_expr(c.clone(), b, dtype));
        let mut rank1_terms = Vec::new();
        for (l, r) in rhs.rank1_terms {
            push_rank1_term(&mut rank1_terms, mul_expr(c.clone(), l, dtype), r, dtype);
        }
        // If `rhs.diag` is unit (`1`), then `c * S` is a diagonal scaling `diag = c`.
        // If `rhs.diag` is already a non-unit factor `w` (e.g. `w * S`), then
        // `c * (w * S)` forms an explicit rank-1 outer product `(c, w)`!
        let diag = match rhs.diag {
            None => None,
            Some(d) if is_one_expr(&d) => Some(c),
            Some(d) => {
                push_rank1_term(&mut rank1_terms, c, d, dtype);
                None
            }
        };
        Self {
            dtype,
            diag,
            rank1_terms,
            bias,
        }
    }
}

/// Constructively factorize a loop body into a `LinearRecurrenceFactorization`
/// (`Diagonal` or `DiagonalPlusRank1`) with explicit zero-residual verification.
///
/// Returns `None` if:
/// - `has_side_effect == true` (observable checkpoint / stop boundary),
/// - the body contains any effectful or non-affine statements,
/// - the update is nonlinear in `state_val` (`S * S`, `p * q`, math/select on `S`),
/// - the update has rank >= 2 (e.g. sum of two independent outer products
///   `u1 * w1^T + u2 * w2^T`), or
/// - the reconstructed canonical form has a non-zero residual.
pub fn factorize_linear_recurrence(
    body: &Block,
    state_val: ValId,
    has_side_effect: bool,
) -> Option<LinearRecurrenceFactorization> {
    if has_side_effect {
        return None;
    }

    let mut env: HashMap<ValId, AffineStateForm> = HashMap::new();
    for (_stmt_id, stmt) in &body.stmts {
        match stmt {
            Stmt::Let { dst, dtype, expr } => {
                let form = decompose_expr(expr, state_val, &env, *dtype)?;
                env.insert(*dst, form);
            }
            Stmt::Load {
                dst,
                indices,
                dtype,
                ..
            } => {
                // Loads are loop-body-local inputs only if their indices are
                // strictly independent of `state_val` (no state-dependent indexing).
                for idx in indices {
                    let idx_form = decompose_expr(idx, state_val, &env, DType::U32)?;
                    if !idx_form.is_state_independent() {
                        return None;
                    }
                }
                env.insert(*dst, AffineStateForm::pure_const(PureExpr::Val(*dst), *dtype));
            }
            // Any store, atomic, division/rem, check, return, or nested control flow
            // inside the recurrence body prevents pure algebraic WY factorization.
            Stmt::DivRem { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::If { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => return None,
        }
    }

    if body.yields.len() != 1 {
        return None;
    }
    let RegionValue::Scalar(yield_expr, yield_dtype) = &body.yields[0] else {
        return None;
    };

    let form = decompose_expr(yield_expr, state_val, &env, *yield_dtype)?;
    let dtype = form.dtype;

    if form.rank1_terms.is_empty() {
        let alpha = form.diag.unwrap_or_else(|| zero_expr(dtype));
        let b = form.bias.unwrap_or_else(|| zero_expr(dtype));
        return Some(LinearRecurrenceFactorization::Diagonal { alpha, b });
    }

    // More than one independent outer product (`u1 * w1^T + u2 * w2^T`) has
    // rank >= 2 and cannot be represented with zero residual.
    if form.rank1_terms.len() != 1 {
        return None;
    }

    // Canonical form:
    //   S_t = alpha * (I - u * w^T) * S_{t-1} + u * v^T
    //       = alpha * S_{t-1} + (-(alpha * u)) * (w^T S_{t-1}) + u * v^T
    let alpha = form.diag.clone().unwrap_or_else(|| zero_expr(dtype));
    if is_zero_expr(&alpha) {
        // When alpha == 0, `alpha * (I - u * w^T)` is identically 0 and cannot
        // match a non-zero rank-1 term.
        return None;
    }

    let (left, right) = &form.rank1_terms[0];
    let neg_left = negate_expr(left.clone(), dtype);
    let u = try_divide_factor(&neg_left, &alpha)?;
    let w = right.clone();

    let v = match &form.bias {
        None => zero_expr(dtype),
        Some(b) if is_zero_expr(b) => zero_expr(dtype),
        Some(b) => try_divide_factor(b, &u)?,
    };

    // Zero-residual verification: reconstruct canonical form and confirm
    // every component (diag, rank-1 term, bias) matches the original form.
    let reconstructed_left = negate_expr(mul_expr(alpha.clone(), u.clone(), dtype), dtype);
    let reconstructed_bias = if is_zero_expr(&v) {
        None
    } else {
        Some(mul_expr(u.clone(), v.clone(), dtype))
    };

    if !opt_expr_equiv(form.diag.as_ref(), Some(&alpha)) {
        return None;
    }
    if !expr_equiv(&reconstructed_left, left) || !expr_equiv(&w, right) {
        return None;
    }
    if !opt_expr_equiv(form.bias.as_ref(), reconstructed_bias.as_ref()) {
        return None;
    }

    Some(LinearRecurrenceFactorization::DiagonalPlusRank1 { alpha, u, w, v })
}

fn decompose_expr(
    expr: &PureExpr,
    state_val: ValId,
    env: &HashMap<ValId, AffineStateForm>,
    default_dtype: DType,
) -> Option<AffineStateForm> {
    match expr {
        PureExpr::Const(c) => Some(AffineStateForm::pure_const(expr.clone(), c.dtype())),
        PureExpr::Val(v) => {
            if *v == state_val {
                Some(AffineStateForm::state_identity(default_dtype))
            } else if let Some(bound) = env.get(v) {
                Some(bound.clone())
            } else {
                Some(AffineStateForm::pure_const(expr.clone(), default_dtype))
            }
        }
        PureExpr::Axis(_) | PureExpr::Extent { .. } => {
            Some(AffineStateForm::pure_const(expr.clone(), default_dtype))
        }
        PureExpr::Unary { op, arg, dtype } => {
            let inner = decompose_expr(arg, state_val, env, *dtype)?;
            if inner.is_state_independent() {
                Some(AffineStateForm::pure_const(
                    PureExpr::Unary {
                        op: *op,
                        arg: Box::new(inner.bias.unwrap_or_else(|| zero_expr(*dtype))),
                        dtype: *dtype,
                    },
                    *dtype,
                ))
            } else if *op == UnaryOp::Neg {
                Some(inner.negate())
            } else {
                // Any non-linear unary op on state (e.g. Not) is rejected.
                None
            }
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            let l = decompose_expr(lhs, state_val, env, *dtype)?;
            let r = decompose_expr(rhs, state_val, env, *dtype)?;
            match op {
                PureBinaryOp::Add => Some(l.add(r)),
                PureBinaryOp::Sub => Some(l.add(r.negate())),
                PureBinaryOp::Mul => mul_forms(l, r, *dtype),
                _ => {
                    if l.is_state_independent() && r.is_state_independent() {
                        Some(AffineStateForm::pure_const(
                            PureExpr::Binary {
                                op: *op,
                                lhs: Box::new(l.bias.unwrap_or_else(|| zero_expr(*dtype))),
                                rhs: Box::new(r.bias.unwrap_or_else(|| zero_expr(*dtype))),
                                dtype: *dtype,
                            },
                            *dtype,
                        ))
                    } else {
                        None
                    }
                }
            }
        }
        PureExpr::Fma { a, b, c, dtype } => {
            let fa = decompose_expr(a, state_val, env, *dtype)?;
            let fb = decompose_expr(b, state_val, env, *dtype)?;
            let fc = decompose_expr(c, state_val, env, *dtype)?;
            let prod = mul_forms(fa, fb, *dtype)?;
            Some(prod.add(fc))
        }
        PureExpr::Math { op, args, dtype } => {
            let mut pure_args = Vec::with_capacity(args.len());
            for a in args {
                let fa = decompose_expr(a, state_val, env, *dtype)?;
                if !fa.is_state_independent() {
                    return None;
                }
                pure_args.push(fa.bias.unwrap_or_else(|| zero_expr(*dtype)));
            }
            Some(AffineStateForm::pure_const(
                PureExpr::Math {
                    op: *op,
                    args: pure_args,
                    dtype: *dtype,
                },
                *dtype,
            ))
        }
        PureExpr::RoundTo { arg, repr, dtype } => {
            let inner = decompose_expr(arg, state_val, env, *dtype)?;
            if !inner.is_state_independent() {
                return None;
            }
            Some(AffineStateForm::pure_const(
                PureExpr::RoundTo {
                    arg: Box::new(inner.bias.unwrap_or_else(|| zero_expr(*dtype))),
                    repr: *repr,
                    dtype: *dtype,
                },
                *dtype,
            ))
        }
        PureExpr::Cast { arg, from, to } => {
            let inner = decompose_expr(arg, state_val, env, *from)?;
            if !inner.is_state_independent() {
                return None;
            }
            Some(AffineStateForm::pure_const(
                PureExpr::Cast {
                    arg: Box::new(inner.bias.unwrap_or_else(|| zero_expr(*from))),
                    from: *from,
                    to: *to,
                },
                *to,
            ))
        }
        PureExpr::Bitcast { arg, to } => {
            let inner = decompose_expr(arg, state_val, env, *to)?;
            if !inner.is_state_independent() {
                return None;
            }
            Some(AffineStateForm::pure_const(
                PureExpr::Bitcast {
                    arg: Box::new(inner.bias.unwrap_or_else(|| zero_expr(*to))),
                    to: *to,
                },
                *to,
            ))
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => {
            let fc = decompose_expr(cond, state_val, env, DType::Bool)?;
            let ft = decompose_expr(then_val, state_val, env, *dtype)?;
            let fe = decompose_expr(else_val, state_val, env, *dtype)?;
            if fc.is_state_independent() && ft.is_state_independent() && fe.is_state_independent() {
                Some(AffineStateForm::pure_const(
                    PureExpr::Select {
                        cond: Box::new(fc.bias.unwrap_or_else(|| zero_expr(DType::Bool))),
                        then_val: Box::new(ft.bias.unwrap_or_else(|| zero_expr(*dtype))),
                        else_val: Box::new(fe.bias.unwrap_or_else(|| zero_expr(*dtype))),
                        dtype: *dtype,
                    },
                    *dtype,
                ))
            } else {
                None
            }
        }
    }
}

fn mul_forms(l: AffineStateForm, r: AffineStateForm, dtype: DType) -> Option<AffineStateForm> {
    match (l.is_state_independent(), r.is_state_independent()) {
        (true, true) => {
            let lb = l.bias.unwrap_or_else(|| zero_expr(dtype));
            let rb = r.bias.unwrap_or_else(|| zero_expr(dtype));
            Some(AffineStateForm::pure_const(mul_expr(lb, rb, dtype), dtype))
        }
        (true, false) => {
            let c = l.bias.unwrap_or_else(|| zero_expr(dtype));
            Some(AffineStateForm::scale_left(c, r))
        }
        (false, true) => {
            let c = r.bias.unwrap_or_else(|| zero_expr(dtype));
            Some(AffineStateForm::scale_left(c, l))
        }
        // Both sides depend on `state_val` (`S * S` or `p * q`) -> nonlinear!
        (false, false) => None,
    }
}

fn push_rank1_term(terms: &mut Vec<(PureExpr, PureExpr)>, left: PureExpr, right: PureExpr, dtype: DType) {
    if is_zero_expr(&left) || is_zero_expr(&right) {
        return;
    }
    for (existing_l, existing_r) in terms.iter_mut() {
        if expr_equiv(existing_l, &left) {
            let combined_r = add_expr(existing_r.clone(), right, dtype);
            *existing_r = combined_r;
            terms.retain(|(l, r)| !is_zero_expr(l) && !is_zero_expr(r));
            return;
        }
        if expr_equiv(existing_r, &right) {
            let combined_l = add_expr(existing_l.clone(), left, dtype);
            *existing_l = combined_l;
            terms.retain(|(l, r)| !is_zero_expr(l) && !is_zero_expr(r));
            return;
        }
    }
    terms.push((left, right));
}

fn zero_expr(dtype: DType) -> PureExpr {
    PureExpr::Const(match dtype {
        DType::F32 => ReferenceScalar::F32(0.0f32.to_bits()),
        DType::F16 => ReferenceScalar::F16(0),
        DType::BF16 => ReferenceScalar::BF16(0),
        DType::I32 => ReferenceScalar::I32(0),
        DType::U32 => ReferenceScalar::U32(0),
        DType::U64 => ReferenceScalar::U64(0),
        DType::Bool => ReferenceScalar::Bool(false),
    })
}

fn one_expr(dtype: DType) -> PureExpr {
    PureExpr::Const(match dtype {
        DType::F32 => ReferenceScalar::F32(1.0f32.to_bits()),
        DType::F16 => ReferenceScalar::F16(0x3c00),
        DType::BF16 => ReferenceScalar::BF16(0x3f80),
        DType::I32 => ReferenceScalar::I32(1),
        DType::U32 => ReferenceScalar::U32(1),
        DType::U64 => ReferenceScalar::U64(1),
        DType::Bool => ReferenceScalar::Bool(true),
    })
}

fn is_zero_expr(e: &PureExpr) -> bool {
    match e {
        PureExpr::Const(ReferenceScalar::F32(b)) => f32::from_bits(*b) == 0.0,
        PureExpr::Const(ReferenceScalar::I32(v)) => *v == 0,
        PureExpr::Const(ReferenceScalar::U32(v)) => *v == 0,
        PureExpr::Const(ReferenceScalar::U64(v)) => *v == 0,
        PureExpr::Const(ReferenceScalar::F16(b)) => (*b & 0x7fff) == 0,
        PureExpr::Const(ReferenceScalar::BF16(b)) => (*b & 0x7fff) == 0,
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            ..
        } => is_zero_expr(arg),
        _ => false,
    }
}

fn is_one_expr(e: &PureExpr) -> bool {
    match e {
        PureExpr::Const(ReferenceScalar::F32(b)) => f32::from_bits(*b) == 1.0,
        PureExpr::Const(ReferenceScalar::I32(v)) => *v == 1,
        PureExpr::Const(ReferenceScalar::U32(v)) => *v == 1,
        PureExpr::Const(ReferenceScalar::U64(v)) => *v == 1,
        PureExpr::Const(ReferenceScalar::F16(b)) => *b == 0x3c00,
        PureExpr::Const(ReferenceScalar::BF16(b)) => *b == 0x3f80,
        _ => false,
    }
}

fn negate_expr(e: PureExpr, dtype: DType) -> PureExpr {
    if is_zero_expr(&e) {
        return zero_expr(dtype);
    }
    match e {
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            ..
        } => *arg,
        PureExpr::Const(ReferenceScalar::F32(b)) => {
            PureExpr::Const(ReferenceScalar::F32((-f32::from_bits(b)).to_bits()))
        }
        other => PureExpr::Unary {
            op: UnaryOp::Neg,
            arg: Box::new(other),
            dtype,
        },
    }
}

fn add_opt_expr(a: Option<PureExpr>, b: Option<PureExpr>, dtype: DType) -> Option<PureExpr> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => {
            let sum = add_expr(x, y, dtype);
            if is_zero_expr(&sum) {
                None
            } else {
                Some(sum)
            }
        }
    }
}

fn add_expr(a: PureExpr, b: PureExpr, dtype: DType) -> PureExpr {
    if is_zero_expr(&a) {
        return b;
    }
    if is_zero_expr(&b) {
        return a;
    }
    if expr_equiv(&a, &negate_expr(b.clone(), dtype)) {
        return zero_expr(dtype);
    }
    PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs: Box::new(a),
        rhs: Box::new(b),
        dtype,
    }
}

fn mul_expr(a: PureExpr, b: PureExpr, dtype: DType) -> PureExpr {
    if is_zero_expr(&a) || is_zero_expr(&b) {
        return zero_expr(dtype);
    }
    if is_one_expr(&a) {
        return b;
    }
    if is_one_expr(&b) {
        return a;
    }
    PureExpr::Binary {
        op: PureBinaryOp::Mul,
        lhs: Box::new(a),
        rhs: Box::new(b),
        dtype,
    }
}

/// Collect multiplicative factors (with overall sign) so `a * b` and `b * a`
/// and `-(a * b)` compare equal during constructive factorization & zero-residual checks.
fn collect_mul_factors(expr: &PureExpr, sign: &mut bool, factors: &mut Vec<PureExpr>) {
    match expr {
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            ..
        } => {
            *sign = !*sign;
            collect_mul_factors(arg, sign, factors);
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            collect_mul_factors(lhs, sign, factors);
            collect_mul_factors(rhs, sign, factors);
        }
        other if is_one_expr(other) => {}
        other => factors.push(other.clone()),
    }
}

fn try_divide_factor(expr: &PureExpr, factor: &PureExpr) -> Option<PureExpr> {
    if is_one_expr(factor) {
        return Some(expr.clone());
    }
    if expr_equiv(expr, factor) {
        return Some(one_expr(expr_dtype_or_f32(expr)));
    }
    let mut e_neg = false;
    let mut e_factors = Vec::new();
    collect_mul_factors(expr, &mut e_neg, &mut e_factors);

    let mut f_neg = false;
    let mut f_factors = Vec::new();
    collect_mul_factors(factor, &mut f_neg, &mut f_factors);

    let mut remaining = e_factors;
    for ff in &f_factors {
        let pos = remaining.iter().position(|rf| expr_equiv(rf, ff))?;
        remaining.remove(pos);
    }

    let dtype = expr_dtype_or_f32(expr);
    let mut acc = if remaining.is_empty() {
        one_expr(dtype)
    } else {
        let mut iter = remaining.into_iter();
        let first = iter.next().unwrap();
        iter.fold(first, |a, b| mul_expr(a, b, dtype))
    };
    if e_neg ^ f_neg {
        acc = negate_expr(acc, dtype);
    }
    Some(acc)
}

fn expr_dtype_or_f32(expr: &PureExpr) -> DType {
    match expr {
        PureExpr::Const(c) => c.dtype(),
        PureExpr::Unary { dtype, .. }
        | PureExpr::Binary { dtype, .. }
        | PureExpr::Fma { dtype, .. }
        | PureExpr::Math { dtype, .. }
        | PureExpr::RoundTo { dtype, .. }
        | PureExpr::Select { dtype, .. } => *dtype,
        PureExpr::Cast { to, .. } | PureExpr::Bitcast { to, .. } => *to,
        PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => DType::F32,
    }
}

fn opt_expr_equiv(a: Option<&PureExpr>, b: Option<&PureExpr>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), None) | (None, Some(x)) => is_zero_expr(x),
        (Some(x), Some(y)) => expr_equiv(x, y),
    }
}

/// Structural equivalence modulo multiplicative commutativity/associativity and
/// double negation (used strictly for constructive zero-residual checks).
fn expr_equiv(a: &PureExpr, b: &PureExpr) -> bool {
    if a == b {
        return true;
    }
    if is_zero_expr(a) && is_zero_expr(b) {
        return true;
    }
    let mut a_neg = false;
    let mut a_factors = Vec::new();
    collect_mul_factors(a, &mut a_neg, &mut a_factors);

    let mut b_neg = false;
    let mut b_factors = Vec::new();
    collect_mul_factors(b, &mut b_neg, &mut b_factors);

    if a_neg != b_neg || a_factors.len() != b_factors.len() {
        return false;
    }
    if a_factors.len() > 1 {
        let mut used = vec![false; b_factors.len()];
        for af in &a_factors {
            let Some(idx) = b_factors
                .iter()
                .enumerate()
                .position(|(i, bf)| !used[i] && expr_equiv(af, bf))
            else {
                return false;
            };
            used[idx] = true;
        }
        return true;
    }
    if a_factors.len() == 1 && b_factors.len() == 1 {
        let (x, y) = (&a_factors[0], &b_factors[0]);
        if x == y {
            return true;
        }
        if let (
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: al,
                rhs: ar,
                ..
            },
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: bl,
                rhs: br,
                ..
            },
        ) = (x, y)
        {
            return (expr_equiv(al, bl) && expr_equiv(ar, br))
                || (expr_equiv(al, br) && expr_equiv(ar, bl));
        }
    }
    false
}

// ---- Exact Zero-Decay-Safe WY Block Transfer Reference ----

/// One step of the diagonal+rank-1 linear recurrence:
/// `S_{t+1} = alpha_t * (I - u_t w_t^T) * S_t + u_t v_t^T`.
#[derive(Clone, Debug, PartialEq)]
pub struct WyStep {
    pub alpha: f64,
    pub u: Vec<f64>,
    pub w: Vec<f64>,
    pub v: Vec<f64>,
}

fn validate_wy_dims(s0: &[Vec<f64>], steps: &[WyStep]) -> Result<(usize, usize), String> {
    let d = s0.len();
    if d == 0 {
        return Err("WY state matrix must have at least 1 row".to_string());
    }
    let dv = s0[0].len();
    if dv == 0 || s0.iter().any(|row| row.len() != dv) {
        return Err("WY state matrix rows must be non-empty and uniform".to_string());
    }
    for (t, step) in steps.iter().enumerate() {
        if step.u.len() != d || step.w.len() != d || step.v.len() != dv {
            return Err(format!(
                "WY step {t} dimension mismatch: expected u[{d}], w[{d}], v[{dv}], got u[{}], w[{}], v[{}]",
                step.u.len(),
                step.w.len(),
                step.v.len()
            ));
        }
    }
    Ok((d, dv))
}

/// Exact sequential reference evaluation of `S_{t+1} = alpha_t (I - u_t w_t^T) S_t + u_t v_t^T`.
pub fn eval_serial_recurrence(s0: &[Vec<f64>], steps: &[WyStep]) -> Result<Vec<Vec<f64>>, String> {
    let (d, dv) = validate_wy_dims(s0, steps)?;
    let mut s = s0.to_vec();
    for step in steps {
        // proj = w^T S  (length dv)
        let mut proj = vec![0.0f64; dv];
        for i in 0..d {
            let wi = step.w[i];
            for j in 0..dv {
                proj[j] += wi * s[i][j];
            }
        }
        // S_next[i][j] = alpha * (S[i][j] - u[i] * proj[j]) + u[i] * v[j]
        let mut next = vec![vec![0.0f64; dv]; d];
        for i in 0..d {
            let ui = step.u[i];
            for j in 0..dv {
                next[i][j] = step.alpha * (s[i][j] - ui * proj[j]) + ui * step.v[j];
            }
        }
        s = next;
    }
    Ok(s)
}

/// Exact zero-decay-safe WY block transfer evaluation of a chunk of `C` steps.
///
/// Computes pairwise decay products `Gamma[i][j] = prod_{k=j}^{i-1} alpha_k`
/// purely by multiplication (ZERO divisions by `alpha`) and solves the unit
/// lower-triangular system `(I + M) P = V - W_tilde S_0` by exact forward
/// substitution, so `alpha_t = 0.0` produces exact results with zero NaNs.
pub fn eval_wy_chunk(s0: &[Vec<f64>], steps: &[WyStep]) -> Result<Vec<Vec<f64>>, String> {
    let (d, dv) = validate_wy_dims(s0, steps)?;
    let c = steps.len();
    if c == 0 {
        return Ok(s0.to_vec());
    }

    // 1. Pairwise decay products: gamma[i][j] = prod_{k=j}^{i-1} alpha_k for 0 <= j <= i <= c.
    let mut gamma = vec![vec![0.0f64; c + 1]; c + 1];
    for i in 0..=c {
        gamma[i][i] = 1.0;
    }
    for i in 0..c {
        let a = steps[i].alpha;
        for j in 0..=i {
            gamma[i + 1][j] = a * gamma[i][j];
        }
    }

    // 2. Strictly lower-triangular coupling matrix M:
    //    M[t][j] = alpha_t * gamma[t][j + 1] * (w_t^T u_j)  for t > j.
    let mut m = vec![vec![0.0f64; c]; c];
    for t in 1..c {
        let at = steps[t].alpha;
        for j in 0..t {
            let dot: f64 = steps[t]
                .w
                .iter()
                .zip(&steps[j].u)
                .map(|(wt, uj)| wt * uj)
                .sum();
            m[t][j] = at * gamma[t][j + 1] * dot;
        }
    }

    // 3. Right-hand side R[t] = v_t^T - (alpha_t * gamma[t][0]) * (w_t^T S_0).
    let mut rhs = vec![vec![0.0f64; dv]; c];
    for t in 0..c {
        let scale = steps[t].alpha * gamma[t][0];
        for col in 0..dv {
            let mut ws = 0.0f64;
            for row in 0..d {
                ws += steps[t].w[row] * s0[row][col];
            }
            rhs[t][col] = steps[t].v[col] - scale * ws;
        }
    }

    // 4. Forward substitution for unit lower-triangular (I + M) P = rhs (zero divisions!).
    let mut p = vec![vec![0.0f64; dv]; c];
    for t in 0..c {
        for col in 0..dv {
            let mut val = rhs[t][col];
            for j in 0..t {
                val -= m[t][j] * p[j][col];
            }
            p[t][col] = val;
        }
    }

    // 5. Final state: S_C = gamma[c][0] * S_0 + sum_{j=0}^{c-1} gamma[c][j + 1] * u_j * p_j^T.
    let mut out = vec![vec![0.0f64; dv]; d];
    let total_decay = gamma[c][0];
    for row in 0..d {
        for col in 0..dv {
            let mut acc = total_decay * s0[row][col];
            for j in 0..c {
                acc += gamma[c][j + 1] * steps[j].u[row] * p[j][col];
            }
            out[row][col] = acc;
        }
    }
    Ok(out)
}

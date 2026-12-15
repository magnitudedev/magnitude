//! Module constants are evaluated before any entry is specialized. Shape
//! expressions, host bindings and kernel bodies consume the same value.
use super::ast::{BinaryOp, ConstDecl, ConstTypeAst, Expr, ExprKind, TypeExpr, UnaryOp};
use super::check::CheckError;
use super::lexer::IntSuffix;
use super::types::ConstValue;
use crate::reference_math::{evaluate, scalar_recipe, ReferenceScalar as Scalar, ScalarOp};
use crate::span::Span;
use crate::syntax::ast::UnaryOp as ScalarUnary;
use crate::types::DType;
use std::collections::{BTreeMap, BTreeSet};

fn invalid(span: Span, detail: impl Into<String>) -> CheckError {
    CheckError::InvalidConstant {
        span,
        detail: detail.into(),
    }
}

/// The minimum i32 has no positive i32 magnitude. Its sign and literal
/// must be checked together before either can be converted to a word.
pub fn signed_minimum(inner: &Expr) -> bool {
    matches!(inner.kind, ExprKind::IntLit(n, IntSuffix::I32) if n == u64::from(i32::MIN.unsigned_abs()))
}

/// Resolve an integer literal in its declared type or contextual integer
/// type. Without either, preserve the signed default until it cannot fit.
pub fn integer_literal(
    magnitude: u64,
    suffix: &IntSuffix,
    context: Option<DType>,
    span: Span,
) -> Result<Scalar, CheckError> {
    let dtype = match suffix {
        IntSuffix::I32 => DType::I32,
        IntSuffix::U32 => DType::U32,
        IntSuffix::U64 => DType::U64,
        IntSuffix::None => context.filter(|ty| ty.is_int()).unwrap_or_else(|| {
            if i32::try_from(magnitude).is_ok() {
                DType::I32
            } else if u32::try_from(magnitude).is_ok() {
                DType::U32
            } else {
                DType::U64
            }
        }),
    };
    let overflow = |_| {
        invalid(
            span,
            format!(
                "integer literal {magnitude} does not fit in {}",
                dtype.name()
            ),
        )
    };
    Ok(match dtype {
        DType::U32 => Scalar::U32(u32::try_from(magnitude).map_err(overflow)?),
        DType::I32 => Scalar::I32(i32::try_from(magnitude).map_err(overflow)?),
        DType::U64 => Scalar::U64(magnitude),
        _ => unreachable!("integer literal requires integer context"),
    })
}

pub(super) fn resolve(
    declarations: &BTreeMap<String, ConstDecl>,
) -> Result<BTreeMap<String, ConstValue>, CheckError> {
    let mut resolver = Resolver {
        declarations,
        active: BTreeSet::new(),
        values: BTreeMap::new(),
    };
    for decl in declarations.values() {
        resolver.value(decl)?;
    }
    Ok(resolver
        .values
        .into_iter()
        .map(|(name, value)| (name, constant(value)))
        .collect())
}

fn constant(value: Scalar) -> ConstValue {
    match value {
        Scalar::U32(n) => ConstValue::U32(n),
        Scalar::I32(n) => ConstValue::I32(n),
        Scalar::U64(n) => ConstValue::U64(n),
        Scalar::Bool(v) => ConstValue::Bool(v),
        Scalar::F32(bits) => ConstValue::from_f32(f32::from_bits(bits)),
        Scalar::F16(_) | Scalar::BF16(_) => unreachable!("unsupported constant type"),
    }
}

fn coerce(value: Scalar, dtype: DType, span: Span) -> Result<Scalar, CheckError> {
    match (dtype, value) {
        (DType::U64, Scalar::U32(v)) => Ok(Scalar::U64(u64::from(v))),
        (DType::U32, Scalar::U64(v)) => integer_literal(v, &IntSuffix::U32, None, span),
        (expected, v) if expected == v.dtype() => Ok(v),
        _ => Err(invalid(
            span,
            format!(
                "cannot represent {} as {}",
                value.dtype().name(),
                dtype.name()
            ),
        )),
    }
}

impl ConstValue {
    /// Literal supplied for a staged integer parameter of an inlined callee.
    pub fn integer_argument(
        n: u64,
        suffix: &IntSuffix,
        ty: &ConstTypeAst,
        span: Span,
    ) -> Result<Self, CheckError> {
        let dtype = match ty {
            ConstTypeAst::I32 => DType::I32,
            ConstTypeAst::U32 => DType::U32,
            ConstTypeAst::U64 => DType::U64,
            _ => {
                return Err(invalid(
                    span,
                    "integer supplied for non-integer staged parameter",
                ))
            }
        };
        let literal = integer_literal(n, suffix, Some(dtype), span)?;
        coerce(literal, dtype, span).map(constant)
    }
}

struct Resolver<'a> {
    declarations: &'a BTreeMap<String, ConstDecl>,
    active: BTreeSet<&'a str>,
    values: BTreeMap<String, Scalar>,
}

impl<'a> Resolver<'a> {
    fn value(&mut self, decl: &'a ConstDecl) -> Result<Scalar, CheckError> {
        if let Some(value) = self.values.get(&decl.name) {
            return Ok(*value);
        }
        if !self.active.insert(&decl.name) {
            return Err(invalid(
                decl.span,
                format!("cyclic definition of `{}`", decl.name),
            ));
        }
        let TypeExpr::Scalar(dtype) = decl.ty else {
            return Err(invalid(decl.span, "a module constant must be a scalar"));
        };
        let value = self.expr(&decl.value, Some(dtype))?;
        let value = coerce(value, dtype, decl.span)?;
        self.active.remove(decl.name.as_str());
        self.values.insert(decl.name.clone(), value);
        Ok(value)
    }

    fn expr(&mut self, expr: &Expr, context: Option<DType>) -> Result<Scalar, CheckError> {
        let apply = |op, args: &[Scalar]| {
            let dtypes: Vec<_> = args.iter().map(|x| x.dtype()).collect();
            evaluate(&scalar_recipe(op, &dtypes), args)
                .map_err(|error| invalid(expr.span, error.message()))
        };
        match &expr.kind {
            ExprKind::BoolLit(value) => Ok(Scalar::Bool(*value)),
            ExprKind::IntLit(n, suffix) => integer_literal(*n, suffix, context, expr.span),
            ExprKind::FloatLit(text, _) => text
                .parse::<f32>()
                .map(|n| Scalar::F32(n.to_bits()))
                .map_err(|_| invalid(expr.span, "invalid floating literal")),
            ExprKind::Inf => Ok(Scalar::F32(f32::INFINITY.to_bits())),
            ExprKind::Ident(name) => {
                let decl = self.declarations.get(name).ok_or_else(|| {
                    invalid(
                        expr.span,
                        format!("expected a module constant, found `{name}`"),
                    )
                })?;
                self.value(decl)
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } if signed_minimum(inner)
                || (context == Some(DType::I32)
                    && matches!(inner.kind, ExprKind::IntLit(2147483648, IntSuffix::None))) =>
            {
                Ok(Scalar::I32(i32::MIN))
            }
            ExprKind::Unary { op, expr: inner } => {
                let operand = self.expr(inner, context)?;
                let op = match op {
                    UnaryOp::Neg => ScalarUnary::Neg,
                    UnaryOp::Not if operand.dtype() == DType::Bool => ScalarUnary::Not,
                    UnaryOp::Not => ScalarUnary::BitNot,
                    UnaryOp::RefMut => {
                        return Err(invalid(expr.span, "constant cannot borrow mutable storage"))
                    }
                };
                apply(ScalarOp::Unary(op), &[operand])
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let shift = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
                let (left, right) =
                    if !shift && matches!(lhs.kind, ExprKind::IntLit(_, IntSuffix::None)) {
                        let right = self.expr(rhs, context)?;
                        (self.expr(lhs, Some(right.dtype()))?, right)
                    } else {
                        let left = self.expr(lhs, context)?;
                        let right = self.expr(rhs, (!shift).then_some(left.dtype()))?;
                        (left, right)
                    };
                if left.dtype() != right.dtype() && !shift {
                    return Err(invalid(
                        expr.span,
                        "constant operands require the same scalar type",
                    ));
                }
                apply(ScalarOp::Binary(*op), &[left, right])
            }
            _ => Err(invalid(expr.span, "expected a constant scalar expression")),
        }
    }
}

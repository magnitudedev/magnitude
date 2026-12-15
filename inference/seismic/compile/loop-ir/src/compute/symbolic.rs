//! Lower shape arithmetic once, at the lexical use. Pure-only consumers may
//! decline a transformation. Required conversions must carry any residual
//! range proof through to dispatch and materialize trapping divisions in SSA.
use crate::{analysis::IntRange, PureBinaryOp as Op, PureExpr, SymExpr, ValId};
use seismic_lang::{reference_math::ReferenceScalar as Scalar, types::DType};

pub(super) trait Context {
    /// Only entry parameters can participate in a bind-time proof.
    fn parameter(&self, id: ValId) -> Option<(DType, bool)>;
    fn bound(&mut self, _expr: SymExpr, _cap: u64) -> Result<(), String> {
        Err("a static range proof is required".into())
    }
    fn divrem(
        &mut self,
        _lhs: PureExpr,
        _rhs: PureExpr,
        _dtype: DType,
        _is_rem: bool,
    ) -> Result<ValId, String> {
        Err("division requires a statement scope".into())
    }
}

struct Static<F>(F);
impl<F: Fn(ValId) -> Option<DType>> Context for Static<F> {
    fn parameter(&self, id: ValId) -> Option<(DType, bool)> {
        (self.0)(id).map(|dt| (dt, false))
    }
}

pub(super) fn try_pure(
    sym: &SymExpr,
    target: DType,
    dtype: impl Fn(ValId) -> Option<DType>,
) -> Option<PureExpr> {
    lower(sym, target, &mut Static(dtype)).ok()
}

pub(super) fn try_pure_lt(
    lhs: &SymExpr,
    rhs: &SymExpr,
    dtype: impl Fn(ValId) -> Option<DType>,
) -> Option<PureExpr> {
    // Shape evaluation uses i64. An arbitrary U64 parameter could be negative
    // there even when a comparison would succeed in unsigned device arithmetic.
    let dtype = |id| dtype(id).filter(|dt| *dt != DType::U64);
    [DType::I32, DType::U32].into_iter().find_map(|dt| {
        Some(binary(
            Op::Lt,
            try_pure(lhs, dt, dtype)?,
            try_pure(rhs, dt, dtype)?,
            DType::Bool,
        ))
    })
}

fn binary(op: Op, lhs: PureExpr, rhs: PureExpr, dtype: DType) -> PureExpr {
    PureExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        dtype,
    }
}

struct Value {
    expr: PureExpr,
    dtype: DType,
    range: IntRange,
    bindable: bool,
}

fn limits(dt: DType) -> Result<IntRange, String> {
    let (lo, hi) = match dt {
        DType::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
        DType::U32 => (0, i128::from(u32::MAX)),
        DType::U64 => (0, i128::from(u64::MAX)),
        _ => return Err(format!("invalid symbolic dtype {dt:?}")),
    };
    Ok(IntRange { lo, hi })
}

fn literal(n: i128, dt: DType) -> Result<PureExpr, String> {
    let scalar = match dt {
        DType::I32 => i32::try_from(n).ok().map(Scalar::I32),
        DType::U32 => u32::try_from(n).ok().map(Scalar::U32),
        DType::U64 => u64::try_from(n).ok().map(Scalar::U64),
        _ => None,
    };
    scalar
        .map(PureExpr::Const)
        .ok_or_else(|| format!("cannot represent {n} as {dt:?}"))
}

fn constant(n: i128) -> Result<Value, String> {
    let range = IntRange::exact(n);
    let dtype = [DType::I32, DType::U32, DType::U64]
        .into_iter()
        .find(|dt| range.fits_dtype(*dt))
        .ok_or_else(|| format!("unrepresentable symbolic constant {n}"))?;
    Ok(Value {
        expr: literal(n, dtype)?,
        dtype,
        range,
        bindable: true,
    })
}

fn require_range(
    ctx: &mut impl Context,
    sym: &SymExpr,
    range: IntRange,
    dtype: DType,
    bindable: bool,
) -> Result<IntRange, String> {
    if range.fits_dtype(dtype) {
        return Ok(range);
    }
    let limit = limits(dtype)?;
    let narrowed = IntRange::new(range.lo.max(limit.lo), range.hi.min(limit.hi))
        .filter(|_| bindable && dtype != DType::U64)
        .ok_or_else(|| format!("cannot prove {sym:?} in {range:?} fits {dtype:?}"))?;
    // ExtentAtMost proves both endpoints. Shift signed ranges to [0, 2^32-1].
    let (expr, cap) = if dtype == DType::I32 && range.lo < 0 {
        (
            SymExpr::Sub(
                Box::new(sym.clone()),
                Box::new(SymExpr::Const(i64::from(i32::MIN))),
            ),
            u64::from(u32::MAX),
        )
    } else {
        (sym.clone(), limit.hi as u64)
    };
    ctx.bound(expr, cap)?;
    Ok(narrowed)
}

impl Value {
    fn cast(self, dt: DType) -> Result<PureExpr, String> {
        if dt == self.dtype {
            return Ok(self.expr);
        }
        if let PureExpr::Const(_) = self.expr {
            return literal(self.range.lo, dt);
        }
        Ok(PureExpr::Cast {
            arg: Box::new(self.expr),
            from: self.dtype,
            to: dt,
        })
    }
}

pub(super) fn lower(
    sym: &SymExpr,
    target: DType,
    ctx: &mut impl Context,
) -> Result<PureExpr, String> {
    let val = emit(sym, target, ctx)?;
    require_range(ctx, sym, val.range, target, val.bindable)?;
    val.cast(target)
}

fn emit(sym: &SymExpr, target: DType, ctx: &mut impl Context) -> Result<Value, String> {
    use SymExpr::*;
    let (lhs, rhs, op) = match sym {
        Const(c) => return constant(i128::from(*c)),
        Param(v) => {
            let (dtype, bindable) = ctx
                .parameter(*v)
                .ok_or_else(|| format!("unknown symbolic parameter {v:?}"))?;
            return Ok(Value {
                expr: PureExpr::Val(*v),
                dtype,
                range: limits(dtype)?,
                bindable,
            });
        }
        Axis(a) => {
            return Ok(Value {
                expr: PureExpr::Axis(*a),
                dtype: DType::I32,
                range: limits(DType::I32)?,
                bindable: false,
            });
        }
        Extent { tensor, axis } => {
            // Extents enter the IR as i32. Their host bindings are wider,
            // so the leaf itself must be checked before any arithmetic.
            ctx.bound(sym.clone(), i32::MAX as u64)?;
            return Ok(Value {
                expr: PureExpr::Extent {
                    tensor: *tensor,
                    axis: *axis,
                },
                dtype: DType::I32,
                range: IntRange {
                    lo: 0,
                    hi: i128::from(i32::MAX),
                },
                bindable: true,
            });
        }
        Add(a, b) => (a, b, Some(Op::Add)),
        Sub(a, b) => (a, b, Some(Op::Sub)),
        Mul(a, b) => (a, b, Some(Op::Mul)),
        Min(a, b) => (a, b, Some(Op::Min)),
        Max(a, b) => (a, b, Some(Op::Max)),
        FloorDiv(a, b) | CeilDiv(a, b) => (a, b, None),
    };
    let a = emit(lhs, target, ctx)?;
    let mut b = emit(rhs, target, ctx)?;
    let bindable = a.bindable && b.bindable;
    // Euclidean division accepts either sign. For a denominator spanning
    // zero, prove abs(d) >= 1 and take the union of both nonzero intervals.
    let signed_divisor = matches!(sym, FloorDiv(..)) && b.range.lo < 0 && b.range.hi >= 0;
    let range = if signed_divisor {
        if !b.bindable {
            return Err(format!("unproved nonzero divisor {rhs:?}"));
        }
        let abs = Max(rhs.clone(), Sub(Const(0).into(), rhs.clone()).into());
        ctx.bound(Sub(abs.into(), Const(1).into()), i64::MAX as u64)?;
        let negative = a.range.combine_sym(
            sym,
            IntRange {
                lo: b.range.lo,
                hi: -1,
            },
        );
        if b.range.hi == 0 {
            negative
        } else {
            let positive = a.range.combine_sym(
                sym,
                IntRange {
                    lo: 1,
                    hi: b.range.hi,
                },
            );
            negative.zip(positive).map(|(x, y)| IntRange {
                lo: x.lo.min(y.lo),
                hi: x.hi.max(y.hi),
            })
        }
    } else {
        if op.is_none() && b.range.lo <= 0 && !(matches!(sym, FloorDiv(..)) && b.range.hi < 0) {
            if !b.bindable || b.range.hi < 1 {
                return Err(format!("unproved positive divisor {rhs:?}"));
            }
            ctx.bound(Sub(rhs.clone(), Const(1).into()), i64::MAX as u64)?;
            b.range.lo = 1;
        }
        a.range.combine_sym(sym, b.range)
    }
    .ok_or_else(|| format!("overflow in {sym:?}"))?;
    if range.lo == range.hi {
        return constant(range.lo);
    }
    // Never reinterpret a negative operand as unsigned to fit a wider peer.
    let types = [target, DType::I32, DType::U32, DType::U64];
    let fits = |dt: &DType| a.range.fits_dtype(*dt) && b.range.fits_dtype(*dt);
    let dtype = types
        .into_iter()
        .find(|dt| fits(dt) && range.fits_dtype(*dt))
        .or_else(|| types.into_iter().find(fits))
        .ok_or_else(|| format!("no common integer representation for {sym:?}"))?;
    let range = require_range(ctx, sym, range, dtype, bindable)?;
    let l = a.cast(dtype)?;
    let r = b.cast(dtype)?;
    let expr = match op {
        Some(op) => binary(op, l, r, dtype),
        None if matches!(sym, CeilDiv(..)) => {
            // Euclidean quotient + (remainder != 0). Avoid a + b - 1,
            // which overflows even with a representable quotient.
            let q = ctx.divrem(l.clone(), r.clone(), dtype, false)?;
            let rem = ctx.divrem(l, r, dtype, true)?;
            let bonus = binary(Op::Min, PureExpr::Val(rem), literal(1, dtype)?, dtype);
            binary(Op::Add, PureExpr::Val(q), bonus, dtype)
        }
        None => PureExpr::Val(ctx.divrem(l, r, dtype, false)?),
    };
    Ok(Value {
        expr,
        dtype,
        range,
        bindable,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{
        interp::eval_computation,
        lift::{ComputationBuilder, SymbolicLift},
        Computation,
    };
    use crate::interp::{InterpArg, InterpValue};
    use crate::{RegionValue, WorkDomainKind};
    use std::collections::BTreeMap;

    fn compile(
        dt: DType,
        target: DType,
        make: impl FnOnce(SymExpr) -> SymExpr,
    ) -> Result<Computation, String> {
        let mut builder = ComputationBuilder::new();
        let val = builder.add_scalar_param(dt);
        let wd = builder.add_work_domain(WorkDomainKind::StraightLine, false);
        let mut block = builder.new_block(wd);
        let expr = lower(
            &make(SymExpr::Param(val)),
            target,
            &mut SymbolicLift {
                builder: &mut builder,
                block: &mut block,
                locals: &BTreeMap::new(),
            },
        )?;
        Ok(builder.build(block, RegionValue::Scalar(expr, target)))
    }

    fn check(comp: &Computation, input: Scalar, expected: Scalar) {
        let got = eval_computation(comp, &[InterpArg::Scalar(input)]);
        assert_eq!(got.result, InterpValue::Scalar(expected));
    }

    #[test]
    fn euclidean_division_distinguishes_ceil_at_signed_and_unsigned_limits() {
        use SymExpr::*;
        let floor = compile(DType::I32, DType::I32, |x| {
            FloorDiv(x.into(), Const(2).into())
        })
        .unwrap();
        let ceil = compile(DType::I32, DType::I32, |x| {
            CeilDiv(x.into(), Const(2).into())
        })
        .unwrap();
        for (n, f, c) in [
            (i32::MIN, -1073741824, -1073741824),
            (-5, -3, -2),
            (-1, -1, 0),
            (0, 0, 0),
            (5, 2, 3),
            (i32::MAX, 1073741823, 1073741824),
        ] {
            check(&floor, Scalar::I32(n), Scalar::I32(f));
            check(&ceil, Scalar::I32(n), Scalar::I32(c));
        }
        let negative = compile(DType::I32, DType::I32, |x| {
            FloorDiv(x.into(), Const(-2).into())
        })
        .unwrap();
        check(&negative, Scalar::I32(-5), Scalar::I32(3));
        check(&negative, Scalar::I32(5), Scalar::I32(-2));
        let wide = compile(DType::U64, DType::U64, |x| {
            CeilDiv(x.into(), Const(2).into())
        })
        .unwrap();
        check(&wide, Scalar::U64(u64::MAX), Scalar::U64(1 << 63));
        assert_eq!(SymExpr::checked_ceil_div(i64::MAX, 2), Some(1 << 62));
        assert_eq!(SymExpr::checked_ceil_div(-5, 2), Some(-2));
        assert_eq!(SymExpr::checked_ceil_div(5, 0), None);
    }

    #[test]
    fn intermediate_width_and_final_range_are_independent() {
        use SymExpr::*;
        let expr = compile(DType::U32, DType::U32, |x| {
            Min(Mul(x.into(), Const(8).into()).into(), Const(99).into())
        })
        .unwrap();
        assert!(expr.extent_bounds.is_empty());
        check(&expr, Scalar::U32(1 << 31), Scalar::U32(99));
        let wide = compile(DType::U32, DType::U64, |x| Mul(x.into(), Const(8).into())).unwrap();
        check(&wide, Scalar::U32(1 << 31), Scalar::U64(1 << 34));
        let signed = compile(DType::I32, DType::I32, |x| Max(x.into(), Const(-7).into())).unwrap();
        check(&signed, Scalar::I32(-9), Scalar::I32(-7));
    }

    #[test]
    fn no_truncation_or_fabricated_values_when_no_proof_exists() {
        use SymExpr::*;
        let x = Param(ValId(0));
        let wide = Const(1 << 34);
        let no_dtype = |_| None;
        assert!(try_pure(&wide, DType::U32, no_dtype).is_none());
        assert!(try_pure(&Const(-1), DType::U32, no_dtype).is_none());
        assert!(try_pure(&Const(i64::MIN), DType::I32, no_dtype).is_none());
        assert!(try_pure(&x, DType::I32, no_dtype).is_none());
        let extent = Extent {
            tensor: crate::TensorId(2),
            axis: 0,
        };
        assert!(try_pure(&extent, DType::I32, no_dtype).is_none());
        assert!(try_pure(&x, DType::U32, |_| Some(DType::F32)).is_none());
        assert!(try_pure(&x, DType::U32, |_| Some(DType::I32)).is_none());
        assert!(try_pure(&x, DType::I32, |_| Some(DType::U32)).is_none());
        assert!(try_pure(&x, DType::U32, |_| Some(DType::U64)).is_none());
        assert!(try_pure(
            &CeilDiv(x.clone().into(), Const(3).into()),
            DType::I32,
            |_| Some(DType::I32)
        )
        .is_none());
        assert!(try_pure(
            &FloorDiv(Const(1).into(), Const(0).into()),
            DType::I32,
            no_dtype
        )
        .is_none());
        // A dominating literal needs no reinterpretation of the signed operand.
        assert_eq!(
            try_pure(
                &Max(x.clone().into(), wide.clone().into()),
                DType::U64,
                |_| Some(DType::I32)
            ),
            Some(PureExpr::Const(Scalar::U64(1 << 34))),
        );
        let mixed = Max(x.into(), Param(ValId(1)).into());
        assert!(try_pure(&mixed, DType::U64, |v| {
            Some(if v.0 == 0 { DType::I32 } else { DType::U64 })
        })
        .is_none());
        for (expr, n) in [
            (FloorDiv(Const(-5).into(), wide.clone().into()), -1),
            (CeilDiv(Const(-5).into(), wide.clone().into()), 0),
            (Min(Const(-5).into(), wide.into()), -5),
        ] {
            assert_eq!(
                try_pure(&expr, DType::I32, no_dtype),
                Some(PureExpr::Const(Scalar::I32(n)))
            );
        }
    }

    #[test]
    fn narrowing_and_divisor_proofs_are_carried_to_dispatch() {
        use SymExpr::*;
        let x = Param(ValId(0));
        let narrow = compile(DType::U64, DType::U32, |x| x).unwrap();
        assert_eq!(narrow.extent_bounds, vec![(x.clone(), u64::from(u32::MAX))]);
        check(&narrow, Scalar::U64(7), Scalar::U32(7));
        let step = compile(DType::U32, DType::U32, |x| Add(x.into(), Const(1).into())).unwrap();
        assert_eq!(
            step.extent_bounds,
            vec![(Add(x.clone().into(), Const(1).into()), u64::from(u32::MAX))]
        );
        check(&step, Scalar::U32(16), Scalar::U32(17));
        let div = compile(DType::I32, DType::I32, |x| {
            CeilDiv(Const(-7).into(), x.into())
        })
        .unwrap();
        assert_eq!(
            div.extent_bounds,
            vec![(Sub(x.into(), Const(1).into()), i64::MAX as u64)]
        );
        check(&div, Scalar::I32(3), Scalar::I32(-2));
        let floor = compile(DType::I32, DType::I32, |x| {
            FloorDiv(Const(-7).into(), x.into())
        })
        .unwrap();
        check(&floor, Scalar::I32(-3), Scalar::I32(3));
        check(&floor, Scalar::I32(3), Scalar::I32(-3));
    }
}

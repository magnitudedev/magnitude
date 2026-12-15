//! The producer and verifier share the exact binary32 noise expression.
//! A score has a gate only if every possible admitted yield has one base.
use std::collections::HashMap;

use super::{ComputationBlock, Statement};
use crate::{PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, ValId};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::syntax::ast::UnaryOp as LangUnaryOp;
use seismic_lang::types::DType;

pub(super) fn gumbel(u: PureExpr) -> PureExpr {
    // Clamp `u` into `[2^-24, 1 - 2^-24]` so `-log(-log(u))` is always finite and <= 16.64 < 16.75.
    let clamped = PureExpr::Math {
        op: PureMathOp::Min,
        args: vec![
            PureExpr::Math {
                op: PureMathOp::Max,
                args: vec![
                    u,
                    PureExpr::Const(ReferenceScalar::F32((1.0f32 / 16_777_216.0f32).to_bits())),
                ],
                dtype: DType::F32,
            },
            PureExpr::Const(ReferenceScalar::F32(
                (1.0f32 - 1.0f32 / 16_777_216.0f32).to_bits(),
            )),
        ],
        dtype: DType::F32,
    };
    let neg_log_u = PureExpr::Unary {
        op: LangUnaryOp::Neg,
        arg: Box::new(PureExpr::Math {
            op: PureMathOp::Log,
            args: vec![clamped],
            dtype: DType::F32,
        }),
        dtype: DType::F32,
    };
    PureExpr::Unary {
        op: LangUnaryOp::Neg,
        arg: Box::new(PureExpr::Math {
            op: PureMathOp::Log,
            args: vec![neg_log_u],
            dtype: DType::F32,
        }),
        dtype: DType::F32,
    }
}

pub(super) fn uniform(h: PureExpr) -> PureExpr {
    // Map 24 top bits of `h` to `u = f32((h >> 8) | 1) * 2^-24` in `(0, 1)`.
    let mant = PureExpr::Binary {
        op: PureBinaryOp::BitOr,
        lhs: Box::new(PureExpr::Binary {
            op: PureBinaryOp::Shr,
            lhs: Box::new(h),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(8))),
            dtype: DType::U32,
        }),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
        dtype: DType::U32,
    };
    PureExpr::Binary {
        op: PureBinaryOp::Mul,
        lhs: Box::new(PureExpr::Cast {
            arg: Box::new(mant),
            from: DType::U32,
            to: DType::F32,
        }),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
            (1.0f32 / 16_777_216.0f32).to_bits(),
        ))),
        dtype: DType::F32,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Origin {
    Exact(ValId),
    Bounded(ValId),
    Uniform,
    Absent,
    Unknown,
}

impl Origin {
    fn join(self, other: Self) -> Self {
        use Origin::*;
        match (self, other) {
            (a, b) if a == b => a,
            (Exact(a), Bounded(b)) | (Bounded(a), Exact(b)) if a == b => Bounded(a),
            (Absent, Exact(v) | Bounded(v)) | (Exact(v) | Bounded(v), Absent) => Bounded(v),
            _ => Unknown,
        }
    }
}

struct Proof<F> {
    available: F,
    origins: HashMap<ValId, Origin>,
}

impl<F: Fn(ValId) -> bool> Proof<F> {
    fn bounded_noise(&self, expr: &PureExpr) -> bool {
        let mut leaf = expr;
        loop {
            match leaf {
                PureExpr::Unary { arg, .. } => leaf = arg,
                PureExpr::Math { args, .. } if !args.is_empty() => leaf = &args[0],
                PureExpr::Val(v) if self.origins.get(v) == Some(&Origin::Uniform) => {
                    return *expr == gumbel(PureExpr::Val(*v))
                }
                _ => return false,
            }
        }
    }

    fn origin(&self, expr: &PureExpr) -> Origin {
        use Origin::*;
        match expr {
            PureExpr::Val(v) if (self.available)(*v) => Exact(*v),
            PureExpr::Val(v) => self.origins.get(v).copied().unwrap_or(Unknown),
            PureExpr::Const(ReferenceScalar::F32(bits)) if *bits == f32::NEG_INFINITY.to_bits() => {
                Absent
            }
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                dtype: DType::F32,
                ..
            } => {
                let mut leaf = expr;
                while let PureExpr::Binary { lhs, .. } | PureExpr::Cast { arg: lhs, .. } = leaf {
                    leaf = lhs;
                }
                if *expr == uniform(leaf.clone()) {
                    Uniform
                } else {
                    Unknown
                }
            }
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs,
                rhs,
                dtype: DType::F32,
            } if self.bounded_noise(rhs) => match self.origin(lhs) {
                Exact(v) => Bounded(v),
                _ => Unknown,
            },
            PureExpr::Select {
                then_val, else_val, ..
            } => self.origin(then_val).join(self.origin(else_val)),
            _ => Unknown,
        }
    }

    fn define(&mut self, dst: ValId, origin: Origin) -> Result<(), &'static str> {
        if (self.available)(dst) || self.origins.insert(dst, origin).is_some() {
            return Err("candidate redefines a live SSA value");
        }
        Ok(())
    }

    fn block(&mut self, block: &ComputationBlock) -> Result<(), &'static str> {
        for (_, stmt) in &block.stmts {
            match stmt {
                Statement::Let {
                    dst,
                    dtype: DType::F32,
                    expr,
                } => {
                    self.define(*dst, self.origin(expr))?;
                }
                Statement::Let { dst, .. } | Statement::Load { dst, .. } => {
                    self.define(*dst, Origin::Unknown)?;
                }
                Statement::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    self.block(then_block)?;
                    self.block(else_block)?;
                    for (dst, a, b) in joins {
                        if let (
                            RegionParam::Scalar(v, DType::F32),
                            RegionValue::Scalar(x, DType::F32),
                            RegionValue::Scalar(y, DType::F32),
                        ) = (dst, a, b)
                        {
                            self.define(*v, self.origin(x).join(self.origin(y)))?;
                        } else if let RegionParam::Scalar(v, _) = dst {
                            self.define(*v, Origin::Unknown)?;
                        }
                    }
                }
                _ => return Err("unproved operation in skippable candidate"),
            }
        }
        Ok(())
    }
}

pub(super) fn base_of(
    block: &ComputationBlock,
    available: impl Fn(ValId) -> bool,
) -> Result<ValId, &'static str> {
    let mut proof = Proof {
        available,
        origins: HashMap::new(),
    };
    proof.block(block)?;
    let Some(RegionValue::Scalar(score, DType::F32)) = block.yields.first() else {
        return Err("Gumbel candidate must yield a binary32 score");
    };
    match proof.origin(score) {
        Origin::Exact(v) | Origin::Bounded(v) => Ok(v),
        _ => Err("score must derive from one pre-gate base and certified Gumbel noise"),
    }
}

//! Lower the language's sign recipe and the eight ordered butterfly stages.
//! Each stage owns disjoint pairs and reads both inputs before either store.
use super::*;
use seismic_lang::rht::{self, Word};

fn binary(op: PureBinaryOp, lhs: PureExpr, rhs: PureExpr, dtype: DType) -> PureExpr {
    PureExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        dtype,
    }
}

fn word(x: u64) -> PureExpr {
    PureExpr::Const(ReferenceScalar::U64(x))
}

/// The ordered word recipe emitted into SSA. A pricing witness replays
/// this same construction against the checked definitions.
pub fn sign_expression(
    seed: PureExpr,
    layer: PureExpr,
    role: PureExpr,
    block: PureExpr,
    lane: PureExpr,
    mut bind: impl FnMut(PureExpr) -> PureExpr,
) -> PureExpr {
    let mut emit = |step| {
        use PureBinaryOp as Op;
        let (op, x, y) = match step {
            Word::Add(x, y) => (Op::Add, x, word(y)),
            Word::Mul(x, y) => (Op::Mul, x, word(y)),
            Word::Mask(x, y) => (Op::BitAnd, x, word(y)),
            Word::Xor(x, y) => (Op::BitXor, x, y),
            Word::Shl(x, y) => (Op::Shl, x, word(y.into())),
            Word::Shr(x, y) => (Op::Shr, x, word(y.into())),
        };
        bind(binary(op, x, y, DType::U64))
    };
    let prefix = rht::block_prefix(seed, layer, role, block, &mut emit);
    let bit = rht::sign_bit(prefix, lane, &mut emit);
    PureExpr::Select {
        cond: Box::new(binary(PureBinaryOp::Eq, bit, word(0), DType::Bool)),
        then_val: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
        else_val: Box::new(PureExpr::Const(ReferenceScalar::F32((-1.0f32).to_bits()))),
        dtype: DType::F32,
    }
}

/// Adjacent halves of one butterfly group in the in-place transform.
pub fn butterfly_indices(group: AxisId, lane: AxisId, stride: i32) -> (PureExpr, PureExpr) {
    let base = binary(
        PureBinaryOp::Mul,
        PureExpr::Axis(group),
        PureExpr::Const(ReferenceScalar::I32(2 * stride)),
        DType::I32,
    );
    let left = binary(PureBinaryOp::Add, base, PureExpr::Axis(lane), DType::I32);
    let right = binary(
        PureBinaryOp::Add,
        left.clone(),
        PureExpr::Const(ReferenceScalar::I32(stride)),
        DType::I32,
    );
    (left, right)
}

impl AstLifter<'_> {
    pub(super) fn lift_rht_sign(
        &mut self,
        args: &[Expr],
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        let [seed, layer, role, block, lane] = args else {
            return Err(LiftError::UnsupportedCall {
                callee: "rht_sign".into(),
            });
        };
        let (seed, DType::U64) = self.lift_expr(seed, out)? else {
            return Err(LiftError::UnsupportedExpr {
                context: "rht_sign".into(),
                kind: "expected a u64 seed".into(),
            });
        };
        let mut widen = |arg| {
            let (expr, DType::U32) = self.lift_expr(arg, out)? else {
                return Err(LiftError::UnsupportedExpr {
                    context: "rht_sign".into(),
                    kind: "expected a u32 coordinate".into(),
                });
            };
            Ok(PureExpr::Cast {
                arg: Box::new(expr),
                from: DType::U32,
                to: DType::U64,
            })
        };
        let layer = widen(layer)?;
        let role = widen(role)?;
        let block = widen(block)?;
        let lane = widen(lane)?;
        let sign = sign_expression(seed, layer, role, block, lane, |expr| {
            PureExpr::Val(self.emit_let(expr, DType::U64, out))
        });
        Ok((sign, DType::F32))
    }

    pub(super) fn lift_fwht(
        &mut self,
        arg: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<ResolvedVecSlice, LiftError> {
        let extent = SymExpr::Const(rht::BLOCK_SIZE as i64);
        let Some(mut src) = self.try_lift_vector_expr(arg, out)?.filter(|s| {
            self.tensor_extents[&s.tid].len() == s.prefix.len() + 1
                && s.extent.simplify() == extent
                && self.tensor_dtypes[&s.tid] == DType::F32
        }) else {
            return Err(LiftError::InvalidSlice {
                reason: "fwht_256 requires a [256] f32 vector".into(),
            });
        };
        let dst = self.alloc_local_scratch(vec![extent.clone()], DType::F32, out);
        for stride in rht::STRIDES {
            let domain = self.builder.add_work_domain(WorkDomainKind::Parallel, true);
            let mut body = self.builder.new_block(domain);
            let group = self.builder.fresh_axis();
            let lane = self.builder.fresh_axis();
            let axis = |axis, end| IterationDomain::Range {
                axis,
                start: SymExpr::Const(0),
                end: SymExpr::Const(end as i64),
                step: SymExpr::Const(1),
            };
            let stride = stride as i32;
            let (left, right) = butterfly_indices(group, lane, stride);
            let (a, _) = self.emit_vec_slice_load(&src, left.clone(), &mut body);
            let (b, _) = self.emit_vec_slice_load(&src, right.clone(), &mut body);
            let sum = binary(PureBinaryOp::Add, a.clone(), b.clone(), DType::F32);
            let diff = binary(PureBinaryOp::Sub, a, b, DType::F32);
            for (index, value) in [(left, sum), (right, diff)] {
                self.builder.push_scoped(&mut body, |scope| Statement::Store {
                    scope,
                    tensor: dst,
                    indices: vec![index],
                    value,
                });
            }
            self.builder.push_stmt(
                out,
                Statement::ParFor {
                    domain,
                    axes: vec![
                        axis(group, rht::BLOCK_SIZE as i32 / (2 * stride)),
                        axis(lane, stride),
                    ],
                    body,
                },
            );
            src = ResolvedVecSlice {
                tid: dst,
                prefix: Vec::new(),
                start_offset: None,
                extent: extent.clone(),
            };
        }
        Ok(src)
    }
}

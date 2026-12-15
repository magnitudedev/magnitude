//! Range values occupy a single unsigned word. The low and high halves
//! are the two endpoints, including when a range lives in a tensor.
use super::*;

fn pack(start: PureExpr, end: PureExpr) -> PureExpr {
    PureExpr::Binary {
        op: PureBinaryOp::BitOr,
        lhs: Box::new(PureExpr::Binary {
            op: PureBinaryOp::Shl,
            lhs: Box::new(cast_pure_if_needed(end, DType::U32, DType::U64)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(32))),
            dtype: DType::U64,
        }),
        rhs: Box::new(cast_pure_if_needed(start, DType::U32, DType::U64)),
        dtype: DType::U64,
    }
}

pub(super) fn bounds(packed: PureExpr) -> [PureExpr; 2] {
    let high = PureExpr::Binary {
        op: PureBinaryOp::Shr,
        lhs: Box::new(packed.clone()),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(32))),
        dtype: DType::U64,
    };
    [packed, high].map(|word| cast_pure_if_needed(word, DType::U64, DType::U32))
}

pub(super) fn length(packed: PureExpr) -> PureExpr {
    let [start, end] = bounds(packed);
    PureExpr::Binary {
        op: PureBinaryOp::Sub,
        lhs: Box::new(end),
        rhs: Box::new(start),
        dtype: DType::U32,
    }
}

// A reached unsigned min is bounded by each operand. Compare its bound
// against this exact range value or the same read-only element, never
// against another range of the same type.
fn bounded_by_length<'a>(
    mut value: &'a PureExpr,
    packed: &PureExpr,
    block: &'a ComputationBlock,
    builder: &ComputationBuilder,
) -> bool {
    // Stop at a control or effect boundary even if the producing view
    // is read-only. A write through an alias can change the second load.
    let source = |id: ValId| {
        block
            .stmts
            .iter()
            .rev()
            .take_while(|(_, stmt)| {
                matches!(
                    stmt,
                    Statement::Load { .. } | Statement::Let { .. } | Statement::DivRem { .. }
                )
            })
            .find_map(|(_, stmt)| match stmt {
                Statement::Load {
                    dst,
                    tensor,
                    indices,
                    dtype: DType::U64,
                    component: None,
                    ..
                } if *dst == id
                    && builder
                        .physical_view(*tensor)
                        .is_some_and(|v| v.access == StorageAccess::DeviceRead) =>
                {
                    Some((tensor, indices))
                }
                _ => None,
            })
    };
    for (_, statement) in block.stmts.iter().rev() {
        if let Statement::Let {
            dst,
            expr,
            dtype: DType::U32,
        } = statement
        {
            if value == &PureExpr::Val(*dst) {
                value = expr;
            }
        }
    }
    let is_length = |arg: &PureExpr| {
        if *arg == length(packed.clone()) {
            return true;
        }
        let PureExpr::Binary { rhs, .. } = arg else {
            return false;
        };
        let PureExpr::Cast { arg: base, .. } = rhs.as_ref() else {
            return false;
        };
        let (PureExpr::Val(a), PureExpr::Val(b)) = (packed, base.as_ref()) else {
            return false;
        };
        source(*a).is_some_and(|view| source(*b) == Some(view))
            && *arg == length(base.as_ref().clone())
    };
    match value {
        PureExpr::Math {
            op: PureMathOp::Min,
            args,
            dtype: DType::U32,
        } => args.iter().any(is_length),
        _ => is_length(value),
    }
}

impl AstLifter<'_> {
    pub(super) fn lift_range(
        &mut self,
        start: &Expr,
        end: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<(PureExpr, DType), LiftError> {
        let (start, lo) = self.lift_expr(start, out)?;
        let (end, hi) = self.lift_expr(end, out)?;
        let start = self.checked_word(start, lo, false, out)?;
        let end = self.checked_word(end, hi, false, out)?;
        self.check(
            refinement::predicate(PureBinaryOp::Le, start.clone(), end.clone()),
            CheckReason::Range,
            out,
        );
        let packed = pack(start, end);
        Ok((packed, DType::U64))
    }

    pub(super) fn split_range(
        &mut self,
        range: &Expr,
        offset: &Expr,
        out: &mut ComputationBlock,
    ) -> Result<RegionValue, LiftError> {
        let (range, dtype) = self.lift_expr(range, out)?;
        if dtype != DType::U64 {
            return Err(LiftError::UnsupportedExpr {
                context: "split_at".into(),
                kind: format!("expected a range, found {dtype:?}"),
            });
        }
        let range = match range {
            PureExpr::Val(id) => id,
            value => self.emit_let(value, dtype, out),
        };
        let [start, end] = bounds(PureExpr::Val(range));
        let (offset, dt) = self.lift_expr(offset, out)?;
        let offset = self.checked_word(offset, dt, false, out)?;
        let packed = PureExpr::Val(range);
        if !bounded_by_length(&offset, &packed, out, self.builder) {
            self.check(
                refinement::predicate(PureBinaryOp::Le, offset.clone(), length(packed)),
                CheckReason::Range,
                out,
            );
        }
        let mid = self.emit_let(
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(start.clone()),
                rhs: Box::new(offset),
                dtype: DType::U32,
            },
            DType::U32,
            out,
        );
        Ok(RegionValue::Tuple(vec![
            RegionValue::Scalar(pack(start, PureExpr::Val(mid)), DType::U64),
            RegionValue::Scalar(pack(PureExpr::Val(mid), end), DType::U64),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    #[test]
    fn checked_split_needs_the_same_range_length() {
        for (value, safe) in [
            ("min(stop, spans[0].len())", true),
            ("min(stop, spans[1].len())", false),
            ("max(stop, spans[0].len())", false),
            ("stop", false),
        ] {
            let source = format!(
                "fn cut(spans: &[2] Range<32>, stop: u32) -> u32 {{
                let offset = {value};
                let (head, tail) = spans[0].split_at(offset);
                head.len() + tail.len()
            }}"
            );
            let checked = check_module(&source, &parse_module(&source).unwrap()).unwrap();
            let mono = monomorphize_entry(
                &checked,
                "cut",
                StagedBindings::default(),
                PrecisionContract::Exact,
            )
            .unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            assert_eq!(
                lifted.check_sites.is_empty(),
                safe,
                "{source}: {:?}",
                lifted.program.body
            );
        }
    }
}

//! The wrapper owns control, not the scheduled operations inside it.
use super::OrderedRegionSemantics;
use crate::planner::{ArithmeticDemand, MissingServiceRates as Gap};
use seismic_lang::reference_math::ReferenceScalar::Bool;
use seismic_loop_ir::compute::Statement;
use seismic_loop_ir::PureExpr;

pub(super) fn checked_control_work(
    semantics: &OrderedRegionSemantics,
    statement: Option<&Statement>,
) -> Result<(f64, u64, ArithmeticDemand), Gap> {
    let empty = (0., 0, ArithmeticDemand::default());
    match (semantics, statement) {
        // A successful check writes nothing. Its atomic status update and
        // early exit belong exclusively to the failure path. A runtime
        // comparison still needs a measured predicate/exit service.
        (
            OrderedRegionSemantics::Check,
            Some(Statement::Check {
                cond: PureExpr::Const(Bool(true)),
                ..
            }),
        ) => Ok(empty),
        (OrderedRegionSemantics::Check, _) => Err(Gap::UNSUPPORTED),
        // A zero-trip loop still evaluates its initial carries and the
        // condition block once. Only trivial SSA inputs are free here.
        (
            OrderedRegionSemantics::DataDependentWhile { .. },
            Some(Statement::While {
                cond_block,
                cond: PureExpr::Const(Bool(false)),
                carries,
                ..
            }),
        ) => {
            if cond_block.stmts.is_empty()
                && carries.iter().all(|(_, _, init, _)| {
                    matches!(
                        init,
                        PureExpr::Val(_) | PureExpr::Const(_) | PureExpr::Axis(_)
                    )
                })
            {
                Ok(empty)
            } else {
                Err(Gap::MOVEMENT_BODY)
            }
        }
        // The condition block executes once more than the body. Neither
        // statement count nor the number of carries bounds repetitions.
        (OrderedRegionSemantics::DataDependentWhile { .. }, _) => Err(Gap::SYMBOLIC_DOMAIN),
        (OrderedRegionSemantics::SequentialFor { .. }, _) => unreachable!("counted loop provider"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_loop_ir::{
        compute::ComputationBlock, CheckReason, ControlScopeId, StmtId, ValId, WorkDomainId,
    };

    #[test]
    fn ordered_predicate_never_charges_a_successful_atomic() {
        let check = |cond| Statement::Check {
            cond,
            code: CheckReason::Index,
        };
        let quote = |stmt| checked_control_work(&OrderedRegionSemantics::Check, Some(&stmt));
        assert_eq!(
            quote(check(PureExpr::Const(Bool(true)))),
            Ok((0., 0, ArithmeticDemand::default()))
        );
        assert_eq!(
            quote(check(PureExpr::Val(ValId(1)))),
            Err(Gap::UNSUPPORTED)
        );
        assert_eq!(
            quote(check(PureExpr::Const(Bool(false)))),
            Err(Gap::UNSUPPORTED)
        );
    }

    #[test]
    fn ordered_while_counts_the_first_test_even_without_a_body_visit() {
        let block = ComputationBlock {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };
        let quote = |cond: PureExpr, stmts| {
            let semantics = OrderedRegionSemantics::DataDependentWhile {
                cond: cond.clone(),
                carry_count: 0,
            };
            checked_control_work(
                &semantics,
                Some(&Statement::While {
                    domain: block.domain,
                    cond_block: ComputationBlock {
                        stmts,
                        ..block.clone()
                    },
                    cond,
                    carries: vec![],
                    body: block.clone(),
                }),
            )
        };
        let stop = PureExpr::Const(Bool(false));
        assert_eq!(
            quote(stop.clone(), vec![]),
            Ok((0., 0, ArithmeticDemand::default()))
        );
        let test = Statement::Check {
            cond: PureExpr::Val(ValId(2)),
            code: CheckReason::Range,
        };
        assert_eq!(
            quote(stop, vec![(StmtId(1), test)]),
            Err(Gap::MOVEMENT_BODY)
        );
        assert_eq!(
            quote(PureExpr::Val(ValId(1)), vec![]),
            Err(Gap::SYMBOLIC_DOMAIN)
        );
    }
}

//! Project a row-uniform optional-index branch. A population counts
//! iterations only when the condition preserves that input's sentinel.
//! Each nested loop executes complete columns, including its own SIMD tail.
use super::{ElementServices, ElementWork, MovementWork, ScheduledMap};
use crate::planning::{
    partition::{find_physical_view, physical_view_participant_dims_injective},
    plan_graph::{ControlGuard, ScheduledOp, ScheduledOpKind},
};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    compute::{
        access::{
            analyze_access, match_sentinel_guard, AccessDomain, AccessEffect, AxisRole,
            CoordRelation, DomainAxis, LexicalScope, StaticOracle, SymFactOracle,
        },
        Computation, ComputationBlock, IterationDomain, Statement as St,
    },
    AxisId, StmtId, SymExpr, TensorId,
};

fn loop_axis<'a, O: SymFactOracle>(
    oracle: &O,
    axes: &'a [IterationDomain],
) -> Option<(AxisId, u64, &'a SymExpr)> {
    let [IterationDomain::Range {
        axis,
        start: SymExpr::Const(0),
        end,
        step: SymExpr::Const(1),
    }] = axes
    else {
        return None;
    };
    Some((*axis, oracle.eval_sym_u64(end)?, end))
}

fn stmt_is_zero_cost_alias(stmt: &St) -> bool {
    match stmt {
        St::Let { expr, .. } => {
            matches!(expr, seismic_loop_ir::PureExpr::Const(_))
                || seismic_loop_ir::compute::access::unwrap_int_val(expr).is_some()
        }
        St::If {
            then_block,
            else_block,
            ..
        } => {
            then_block.stmts.iter().all(|(_, s)| stmt_is_zero_cost_alias(s))
                && else_block.stmts.iter().all(|(_, s)| stmt_is_zero_cost_alias(s))
        }
        _ => false,
    }
}

fn dense<O: SymFactOracle>(
    program: &Computation,
    oracle: &O,
    tensor: TensorId,
    shape: &[u64],
) -> Option<u64> {
    let view = find_physical_view(program, tensor)?;
    (view.slab.is_none()
        && view.repr == seismic_lang::registry::dense(view.decoded_dtype)
        && view.extents.len() == shape.len()
        && view
            .extents
            .iter()
            .zip(shape)
            .all(|(e, n)| oracle.eval_sym_u64(e) == Some(*n))
        && physical_view_participant_dims_injective(view, &vec![true; shape.len()]))
    .then(|| u64::from(super::dtype_bytes(view.decoded_dtype)))
}

struct Row<'a, O: SymFactOracle> {
    services: ElementServices,
    program: &'a Computation,
    oracle: &'a O,
    scheduled: &'a [ScheduledOp],
    axis: AxisId,
    rows: u64,
    rows_sym: &'a SymExpr,
    selector_load_stmt_id: StmtId,
    outer_prefix: &'a [(StmtId, St)],
    native_width_required: bool,
}

impl<'a, O: SymFactOracle> Row<'a, O> {
    #[allow(clippy::too_many_arguments)]
    fn arm(
        &mut self,
        block: &'a ComputationBlock,
        allow_selector_gather: bool,
        iterations: u64,
        selector_bytes: &mut u64,
        target: StmtId,
        result: &mut Option<MovementWork>,
    ) -> Option<()> {
        for (stmt_pos, (_, stmt)) in block.stmts.iter().enumerate() {
            let St::ParFor { axes, body, .. } = stmt else {
                if !stmt_is_zero_cost_alias(stmt) {
                    return None;
                }
                continue;
            };
            let (col, width, col_sym) = loop_axis(self.oracle, axes)?;
            let mut bytes = 0u64;
            let mut extra_row_bytes = 0u64;
            let mut work = ElementWork::default();
            let row_domain_axis = DomainAxis {
                axis: self.axis,
                role: AxisRole::ParallelOuter,
                extent_sym: self.rows_sym.clone(),
                extent: Some(self.rows),
                upper: self.oracle.sym_upper_u64(self.rows_sym),
            };
            let col_domain_axis = DomainAxis {
                axis: col,
                role: AxisRole::ParallelInner,
                extent_sym: col_sym.clone(),
                extent: Some(width),
                upper: self.oracle.sym_upper_u64(col_sym),
            };
            // Walk issued SSA statements once. A shared load or conversion
            // belongs to the first following store, even with multiple uses.
            for (i, (id, s)) in body.stmts.iter().enumerate() {
                let prefix = &body.stmts[..i];
                let services = self.services;
                let expr = |e| super::element_work(services, prefix, e, &mut Default::default(), 0);
                let inner_domain = AccessDomain {
                    axes: vec![row_domain_axis.clone(), col_domain_axis.clone()],
                    scopes: vec![
                        LexicalScope {
                            stmts: self.outer_prefix,
                            active_axes: 1,
                        },
                        LexicalScope {
                            stmts: &block.stmts[..stmt_pos],
                            active_axes: 1,
                        },
                        LexicalScope {
                            stmts: prefix,
                            active_axes: 2,
                        },
                    ],
                    guarded: true,
                };
                match s {
                    St::Load {
                        tensor,
                        indices,
                        component: None,
                        dtype,
                        ..
                    } => {
                        if self.scheduled.iter().any(|op| {
                            op.stmt_id == *id
                                && matches!(
                                    &op.kind,
                                    ScheduledOpKind::IndexedAccess(a)
                                        if a.collision_law
                                            == crate::planning::plan_graph::IndexedAccessCollisionLaw::ReadOnlyGather
                                )
                        }) {
                            continue;
                        }
                        if self.scheduled.iter().any(|op| op.stmt_id == *id) {
                            return None;
                        }
                        let v = find_physical_view(self.program, *tensor)?;
                        if v.decoded_dtype != *dtype {
                            return None;
                        }
                        let rel = analyze_access(
                            self.program,
                            &inner_domain,
                            self.oracle,
                            *tensor,
                            indices,
                            AccessEffect::Read,
                        )?;
                        if rel.coords.len() == 1
                            && rel.full_surjection_over(&inner_domain, &[1]).is_some()
                            && block.local_scratches.contains(tensor)
                        {
                            let n = dense(self.program, self.oracle, *tensor, &[width])?;
                            bytes = bytes.checked_add(n)?;
                        } else if allow_selector_gather
                            && rel.coords.len() == 2
                            && rel.leading_indirect().is_some_and(|(_, sel, _)| {
                                sel.is_some_and(|w| w.load_stmt_id == self.selector_load_stmt_id)
                            })
                            && rel
                                .suffix_relation(1)
                                .full_surjection_over(&inner_domain, &[1])
                                .is_some()
                        {
                            let [rows, _] = v.extents.as_slice() else {
                                return None;
                            };
                            let count = self.oracle.eval_sym_u64(rows)?;
                            if let Some(n) =
                                dense(self.program, self.oracle, *tensor, &[count, width])
                            {
                                bytes = bytes.checked_add(n)?;
                            } else {
                                let fmt = super::repr_to_operand_format(v.repr).ok()?;
                                if v.slab.is_some()
                                    || self.oracle.eval_sym_u64(&v.extents[1]) != Some(width)
                                    || !physical_view_participant_dims_injective(v, &[true, true])
                                {
                                    return None;
                                }
                                let row_bytes = width
                                    .div_ceil(u64::from(fmt.elems_per_block()))
                                    .checked_mul(u64::from(fmt.bytes_per_block()))?;
                                extra_row_bytes = extra_row_bytes.checked_add(row_bytes)?;
                            }
                        } else {
                            return None;
                        }
                    }
                    St::Let { expr: e, .. } => work = work.checked_add(expr(e)?)?,
                    St::Store {
                        tensor,
                        indices,
                        value,
                        ..
                    } => {
                        if !self.scheduled.iter().any(|op| {
                            matches!(&op.kind,
                            ScheduledOpKind::Map(map) if map.stmt_ids.as_slice() == [*id])
                        }) {
                            return None;
                        }
                        let rel = analyze_access(
                            self.program,
                            &inner_domain,
                            self.oracle,
                            *tensor,
                            indices,
                            AccessEffect::Write,
                        )?;
                        let n = if rel.coords.len() == 1
                            && rel.full_surjection_over(&inner_domain, &[1]).is_some()
                            && block.local_scratches.contains(tensor)
                        {
                            dense(self.program, self.oracle, *tensor, &[width])?
                        } else if rel.coords.len() == 2
                            && rel.full_surjection_over(&inner_domain, &[0, 1]).is_some()
                        {
                            dense(self.program, self.oracle, *tensor, &[self.rows, width])?
                        } else {
                            return None;
                        };
                        let view = find_physical_view(self.program, *tensor)?;
                        let element = work
                            .checked_add(expr(value)?)?
                            .checked_add(super::checked_store_work(
                                services,
                                prefix,
                                value,
                                view,
                            )?)?;
                        // All these stores share the outer row launch. One
                        // native-only member fixes its block width, so no
                        // other member can independently elect one lane.
                        self.native_width_required |= iterations == 0
                            || !element.arithmetic.requires_scalar_scope();
                        let stream_bytes = bytes.checked_add(n)?;
                        let outer_bytes = std::mem::take(selector_bytes)
                            .checked_add(iterations.checked_mul(extra_row_bytes)?)?;
                        if *id == target {
                            *result = Some(MovementWork {
                                nested: true,
                                rows: Some(iterations),
                                delegated_extent: Some(width),
                                stream_bytes,
                                outer_bytes,
                                element,
                                ..Default::default()
                            });
                        }
                        bytes = 0;
                        extra_row_bytes = 0;
                        work = ElementWork::default();
                    }
                    _ => return None,
                }
            }
            if !matches!(body.stmts.last(), Some((_, St::Store { .. }))) {
                return None;
            }
        }
        Some(())
    }
}

struct Branch<'a> {
    tensor: TensorId,
    selector_load_stmt_id: StmtId,
    outer_prefix: &'a [(StmtId, St)],
    present_block: &'a ComputationBlock,
    absent_block: &'a ComputationBlock,
}

fn branch<'a, O: SymFactOracle>(
    program: &Computation,
    oracle: &O,
    body: &'a ComputationBlock,
    axis: AxisId,
    end: &SymExpr,
) -> Option<Branch<'a>> {
    let (
        prefix,
        (
            _,
            St::If {
                cond,
                then_block,
                else_block,
                joins,
            },
        ),
    ) = body.stmts.split_last().map(|(last, init)| (init, last))?
    else {
        return None;
    };
    if !joins.is_empty() {
        return None;
    }
    let domain = AccessDomain {
        axes: vec![DomainAxis {
            axis,
            role: AxisRole::ParallelOuter,
            extent_sym: end.clone(),
            extent: oracle.eval_sym_u64(end),
            upper: oracle.sym_upper_u64(end),
        }],
        scopes: vec![LexicalScope {
            stmts: prefix,
            active_axes: 1,
        }],
        guarded: false,
    };
    let witness = match_sentinel_guard(cond, &domain, program, oracle)?;
    if !matches!(witness.selector.dtype, DType::I32 | DType::U32) {
        return None;
    }
    let single_row_sel = match witness.selector.access.coords.as_slice() {
        [CoordRelation::Affine {
            terms,
            base: 0,
            injective: true,
            ..
        }] => terms.len() == 1 && terms[0].axis_index == 0 && terms[0].stride == Some(1),
        [CoordRelation::Const {
            value: 0,
            singleton_extent: true,
            ..
        }] => true,
        _ => false,
    };
    if !single_row_sel {
        return None;
    }
    // Ensure no unaccounted side-effecting statements live in the outer prefix
    // alongside the witnessed selector load.
    if !prefix.iter().all(|(sid, s)| {
        *sid == witness.selector.load_stmt_id || stmt_is_zero_cost_alias(s)
    }) {
        return None;
    }
    let (present_block, absent_block) = if witness.then_is_present {
        (then_block, else_block)
    } else {
        (else_block, then_block)
    };
    Some(Branch {
        tensor: witness.selector.tensor,
        selector_load_stmt_id: witness.selector.load_stmt_id,
        outer_prefix: prefix,
        present_block,
        absent_block,
    })
}

/// Optional-index inputs whose presence directly guards an independent row.
/// Discover them before specializing the entry so that unrelated vectors do
/// not acquire value-dependent cache keys or dispatch obligations.
pub fn guarded_selectors(program: &Computation) -> impl Iterator<Item = TensorId> + '_ {
    program.body.stmts.iter().filter_map(|(_, stmt)| {
        let St::ParFor { axes, body, .. } = stmt else {
            return None;
        };
        let [IterationDomain::Range {
            axis,
            start: SymExpr::Const(0),
            end,
            step: SymExpr::Const(1),
        }] = axes.as_slice()
        else {
            return None;
        };
        Some(branch(program, &StaticOracle, body, *axis, end)?.tensor)
    })
}

pub(super) fn checked<O: SymFactOracle>(
    services: ElementServices,
    program: &Computation,
    oracle: &O,
    op: &ScheduledMap,
    scheduled: &[ScheduledOp],
) -> Option<MovementWork> {
    let [target] = op.stmt_ids.as_slice() else {
        return None;
    };
    let [ControlGuard::ParFor { stmt_id, .. }, ControlGuard::IfThen { .. } | ControlGuard::IfElse { .. }, ControlGuard::ParFor { .. }] =
        op.guards.as_slice()
    else {
        return None;
    };
    let (_, St::ParFor { axes, body, .. }) =
        program.body.stmts.iter().find(|(id, _)| id == stmt_id)?
    else {
        return None;
    };
    let (axis, rows, rows_sym) = loop_axis(oracle, axes)?;
    let Branch {
        tensor,
        selector_load_stmt_id,
        outer_prefix,
        present_block,
        absent_block,
    } = branch(program, oracle, body, axis, rows_sym)?;
    let observed = program.dim_facts.present_indices.get(&tensor).copied();
    let mut selector = dense(program, oracle, tensor, &[rows])?.checked_mul(rows)?;
    let mut row = Row {
        services,
        native_width_required: false,
        program,
        oracle,
        scheduled,
        axis,
        rows,
        rows_sym,
        selector_load_stmt_id,
        outer_prefix,
    };
    let mut result = None;
    // Every arm executes whole rows with the same column packetization.
    // Without a population, each can execute at most rows times. Taking
    // both maxima is an outer bound, never a feasible population.
    let (hits, misses) = match observed {
        Some(k) => (k, rows.checked_sub(k)?),
        None => (rows, rows),
    };
    row.arm(present_block, true, hits, &mut selector, *target, &mut result)?;
    row.arm(absent_block, false, misses, &mut selector, *target, &mut result)?;
    let mut work = result?;
    work.native_width_required = row.native_width_required;
    work.guarded = observed.is_none() && rows > 0;
    Some(work)
}

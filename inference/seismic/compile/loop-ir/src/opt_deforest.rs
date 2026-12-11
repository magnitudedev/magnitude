//! Generic structural LoopIR producer-consumer deforestation & post-mask pushdown.
//!
//! Zero op-name tables, zero kernel-name checks, zero backend assumptions.
//!
//! 1. [`inline_pure_scratch_producers`]: Eliminates pure coordinate-indexed
//!    `TensorRole::Scratch` producers by inlining the producer body directly at
//!    each consumer `Stmt::Load` site (preserving the consumer's exact control
//!    scope and guards), then deleting the producer loop nest so
//!    `compact_unused_scratch_tensors` eliminates the scratch allocation.
//! 2. [`push_post_mask_into_producer`]: Fuses an adjacent parallel post-mask
//!    loop nest into its preceding coordinate-independent parallel producer nest
//!    when the mask condition is independent of the producer's output and one
//!    branch unconditionally overwrites the output without reading it, skipping
//!    producer work on masked-out coordinates.

use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;

use crate::analysis::{
    walk_block, walk_pure_expr, walk_stmt, AccessKind, AccessSummary, AliasTable, EffectMask,
    IrVisitor, ProgramAnalysis, RangeEnv, SymBoundsMap,
};
use crate::opt::{
    collect_work_domains_in_stmts, compact_unused_scratch_tensors, Cloner, IdGen,
};
use crate::{
    AxisId, Block, ControlScopeId, LoopProgram, PureBinaryOp, PureExpr, RegionParam, RegionValue,
    StorageId,
    Stmt, StmtId, SymExpr, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
};

/// Effects that forbid producer deforestation or post-mask pushdown.
const FORBIDDEN_EFFECTS: EffectMask = EffectMask::MAY_FAIL
    .union(EffectMask::ATOMIC)
    .union(EffectMask::CONTROL_RETURN)
    .union(EffectMask::REPACK)
    .union(EffectMask::WHILE_LOOP);

/// Maximum recursive statement count (in ANF `LoopIR` statements) of an
/// inlinable producer inner body (excluding its final `Stmt::Store`).
const MAX_PRODUCER_STMTS: usize = 160;

/// Maximum recursive statement count (in ANF `LoopIR` statements) of an inner
/// `Stmt::For` body inside an inlinable producer.
const MAX_INNER_FOR_STMTS: usize = 24;

/// Maximum constant trip count for an inner `Stmt::For` inside an inlinable
/// producer.
const MAX_INNER_FOR_CONST_TRIPS: i64 = 8;

/// Maximum number of consumer `Stmt::Load` sites for a single deforested
/// producer.
const MAX_CONSUMER_LOAD_SITES: usize = 4;

/// Run both generic deforestation passes (`inline_pure_scratch_producers` and
/// `push_post_mask_into_producer`) on `program`, compacting any eliminated
/// scratch tensors and work domains.
///
/// Returns `true` if the program was modified.
pub(crate) fn optimize_deforestation(
    program: &mut LoopProgram,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    sym_bounds: &SymBoundsMap,
) -> bool {
    let mut changed = false;

    if eliminate_dead_scratch_stores(program, sym_bounds) {
        changed = true;
    }

    if fold_conditional_overwrite_stores(program) {
        changed = true;
    }

    if inline_pure_scratch_producers_with_bounds(program, sym_bounds) {
        changed = true;
    }

    if push_post_mask_into_producer_with_bounds(program, sym_bounds) {
        changed = true;
    }

    if eliminate_dead_scratch_stores(program, sym_bounds) {
        changed = true;
    }

    if changed {
        compact_unused_scratch_tensors(
            &mut program.params,
            &mut program.tensors,
            &mut program.body,
            &mut program.result,
            scratch_decl_scopes,
        );
        program.work_domains.sort_by_key(|d| d.id.0);
    }

    changed
}

/// Conservative check for whether a `PureExpr` may trap at runtime (e.g., an
/// integer shift with a dynamic or out-of-range shift amount).
fn sym_expr_may_trap_deforest(expr: &SymExpr, range_env: &RangeEnv) -> bool {
    match expr {
        SymExpr::Const(_)
        | SymExpr::Param(_)
        | SymExpr::Axis(_)
        | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            sym_expr_may_trap_deforest(a, range_env) || sym_expr_may_trap_deforest(b, range_env)
        }
        SymExpr::FloorDiv(num, denom) | SymExpr::CeilDiv(num, denom) => {
            let denom_safe = !crate::analysis::sym_divisor_may_fail(denom)
                || range_env.eval_sym_range(denom).is_some_and(|r| r.lo >= 1);
            !denom_safe
                || sym_expr_may_trap_deforest(num, range_env)
                || sym_expr_may_trap_deforest(denom, range_env)
        }
    }
}

fn pure_expr_may_trap_deforest(expr: &PureExpr, range_env: &RangeEnv) -> bool {
    match expr {
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {
            false
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_may_trap_deforest(arg, range_env),
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| pure_expr_may_trap_deforest(a, range_env)),
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_may_trap_deforest(a, range_env)
                || pure_expr_may_trap_deforest(b, range_env)
                || pure_expr_may_trap_deforest(c, range_env)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_may_trap_deforest(cond, range_env)
                || pure_expr_may_trap_deforest(then_val, range_env)
                || pure_expr_may_trap_deforest(else_val, range_env)
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            if matches!(op, PureBinaryOp::Shl | PureBinaryOp::Shr) {
                let width: i128 = match dtype {
                    DType::U64 => 64,
                    DType::I32 | DType::U32 => 32,
                    _ => 0,
                };
                let in_range = width > 0
                    && range_env
                        .eval_pure_range(rhs)
                        .is_some_and(|r| r.lo >= 0 && r.hi < width);
                if !in_range {
                    return true;
                }
            }
            pure_expr_may_trap_deforest(lhs, range_env)
                || pure_expr_may_trap_deforest(rhs, range_env)
        }
    }
}

/// Conservative check for whether a `Stmt::DivRem` may trap at runtime.
/// A divisor proven strictly positive (`rhs >= 1`) can neither divide by zero
/// nor trigger signed `MIN / -1` overflow.
fn div_rem_may_trap_deforest(
    lhs: &PureExpr,
    rhs: &PureExpr,
    dtype: DType,
    range_env: &RangeEnv,
) -> bool {
    pure_expr_may_trap_deforest(lhs, range_env)
        || pure_expr_may_trap_deforest(rhs, range_env)
        || !matches!(dtype, DType::I32 | DType::U32 | DType::U64)
        || !range_env.eval_pure_range(rhs).is_some_and(|r| r.lo >= 1)
}

/// Conservative totality check: returns `true` if `stmt` has any observable side
/// effect or may trap at runtime (including unprovably-in-bounds `Stmt::Load`).
fn for_header_may_trap_deforest(
    start: &SymExpr,
    end: &SymExpr,
    step: &SymExpr,
    range_env: &RangeEnv,
) -> bool {
    let step_proven_positive = matches!(step, SymExpr::Const(c) if *c >= 1)
        || range_env.eval_sym_range(step).is_some_and(|r| r.lo >= 1);
    !step_proven_positive
        || sym_expr_may_trap_deforest(start, range_env)
        || sym_expr_may_trap_deforest(end, range_env)
        || sym_expr_may_trap_deforest(step, range_env)
}

fn stmt_has_observable_effect(
    stmt: &Stmt,
    tensor_extents: &HashMap<TensorId, Vec<SymExpr>>,
    range_env: &mut RangeEnv,
    let_defs: &mut HashMap<ValId, PureExpr>,
    div_rem_defs: &mut HashMap<ValId, (bool, PureExpr, PureExpr)>,
) -> bool {
    match stmt {
        Stmt::Let { dst, expr, .. } => {
            let traps = pure_expr_may_trap_deforest(expr, range_env);
            range_env.record_stmt_defs(stmt);
            let_defs.insert(*dst, expr.clone());
            traps
        }
        Stmt::DivRem {
            dst,
            is_rem,
            lhs,
            rhs,
            dtype,
            ..
        } => {
            let traps = div_rem_may_trap_deforest(lhs, rhs, *dtype, range_env);
            range_env.record_stmt_defs(stmt);
            div_rem_defs.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
            traps
        }
        Stmt::Load {
            tensor, indices, ..
        } => {
            let Some(exts) = tensor_extents.get(tensor) else {
                return true;
            };
            if exts.len() != indices.len()
                || indices
                    .iter()
                    .any(|ix| pure_expr_may_trap_deforest(ix, range_env))
            {
                return true;
            }
            !indices.iter().zip(exts.iter()).all(|(ix, ext)| {
                index_proven_in_bounds(ix, ext, range_env, let_defs, div_rem_defs)
            })
        }
        Stmt::Store { .. }
        | Stmt::Atomic { .. }
        | Stmt::Repack { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. }
        | Stmt::While { .. } => true,
        Stmt::If {
            cond,
            joins,
            then_block,
            else_block,
            ..
        } => {
            if pure_expr_may_trap_deforest(cond, range_env)
                || !joins.is_empty()
                || !then_block.yields.is_empty()
                || !else_block.yields.is_empty()
            {
                return true;
            }
            let saved_env = range_env.clone();
            refine_env_for_eq_cond(cond, let_defs, range_env);
            let then_eff = then_block.stmts.iter().any(|(_, s)| {
                stmt_has_observable_effect(s, tensor_extents, range_env, let_defs, div_rem_defs)
            });
            *range_env = saved_env;
            let else_eff = else_block.stmts.iter().any(|(_, s)| {
                stmt_has_observable_effect(s, tensor_extents, range_env, let_defs, div_rem_defs)
            });
            then_eff || else_eff
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            if for_header_may_trap_deforest(start, end, step, range_env)
                || !carries.is_empty()
                || !body.yields.is_empty()
            {
                return true;
            }
            let saved_env = range_env.clone();
            range_env.record_stmt_defs(stmt);
            let body_eff = body.stmts.iter().any(|(_, s)| {
                stmt_has_observable_effect(s, tensor_extents, range_env, let_defs, div_rem_defs)
            });
            *range_env = saved_env;
            body_eff
        }
    }
}

/// Conservative totality check for producer statements being deforested:
/// returns `true` if `stmt` may trap at runtime or has an observable side effect
/// (unlike [`stmt_has_observable_effect`], pure scalar-yielding `If`/`For` joins
/// are allowed as long as all conditions, yields, carries, and nested loads are
/// provably non-trapping / in-bounds).
fn stmt_may_trap_deforest(
    stmt: &Stmt,
    tensor_extents: &HashMap<TensorId, Vec<SymExpr>>,
    range_env: &mut RangeEnv,
    let_defs: &mut HashMap<ValId, PureExpr>,
    div_rem_defs: &mut HashMap<ValId, (bool, PureExpr, PureExpr)>,
) -> bool {
    match stmt {
        Stmt::Let { dst, expr, .. } => {
            let traps = pure_expr_may_trap_deforest(expr, range_env);
            range_env.record_stmt_defs(stmt);
            let_defs.insert(*dst, expr.clone());
            traps
        }
        Stmt::DivRem {
            dst,
            is_rem,
            lhs,
            rhs,
            dtype,
            ..
        } => {
            let traps = div_rem_may_trap_deforest(lhs, rhs, *dtype, range_env);
            range_env.record_stmt_defs(stmt);
            div_rem_defs.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
            traps
        }
        Stmt::Load {
            tensor, indices, ..
        } => {
            let Some(exts) = tensor_extents.get(tensor) else {
                return true;
            };
            if exts.len() != indices.len()
                || indices
                    .iter()
                    .any(|ix| pure_expr_may_trap_deforest(ix, range_env))
            {
                return true;
            }
            !indices.iter().zip(exts.iter()).all(|(ix, ext)| {
                index_proven_in_bounds(ix, ext, range_env, let_defs, div_rem_defs)
            })
        }
        Stmt::Store { .. }
        | Stmt::Atomic { .. }
        | Stmt::Repack { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. }
        | Stmt::While { .. } => true,
        Stmt::If {
            cond,
            joins,
            then_block,
            else_block,
            ..
        } => {
            if pure_expr_may_trap_deforest(cond, range_env) {
                return true;
            }
            let saved_env = range_env.clone();
            refine_env_for_eq_cond(cond, let_defs, range_env);
            let then_traps = then_block.stmts.iter().any(|(_, s)| {
                stmt_may_trap_deforest(s, tensor_extents, range_env, let_defs, div_rem_defs)
            }) || then_block.yields.iter().any(|y| {
                matches!(y, RegionValue::Scalar(e, _) if pure_expr_may_trap_deforest(e, range_env))
            });
            *range_env = saved_env;
            let else_traps = else_block.stmts.iter().any(|(_, s)| {
                stmt_may_trap_deforest(s, tensor_extents, range_env, let_defs, div_rem_defs)
            }) || else_block.yields.iter().any(|y| {
                matches!(y, RegionValue::Scalar(e, _) if pure_expr_may_trap_deforest(e, range_env))
            });
            range_env.record_if_joins(joins);
            then_traps || else_traps
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            if for_header_may_trap_deforest(start, end, step, range_env) {
                return true;
            }
            if carries.iter().any(|(_, _, init, _)| {
                pure_expr_may_trap_deforest(init, range_env)
            }) {
                return true;
            }
            let saved_env = range_env.clone();
            range_env.record_stmt_defs(stmt);
            let body_traps = body.stmts.iter().any(|(_, s)| {
                stmt_may_trap_deforest(s, tensor_extents, range_env, let_defs, div_rem_defs)
            }) || carries.iter().any(|(_, _, _, next)| {
                pure_expr_may_trap_deforest(next, range_env)
            }) || body.yields.iter().any(|y| {
                matches!(y, RegionValue::Scalar(e, _) if pure_expr_may_trap_deforest(e, range_env))
            });
            *range_env = saved_env;
            body_traps
        }
    }
}

/// Eliminate write-only `TensorRole::Scratch` stores and any enclosing
/// side-effect-free `Stmt::If` / `Stmt::For` blocks that become dead as a
/// result (e.g., unused scratch outputs written inside a `for token in 0..V`
/// loop). Runs to fixpoint so cascading dead scratch producers are also
/// eliminated.
fn eliminate_dead_scratch_stores(program: &mut LoopProgram, sym_bounds: &SymBoundsMap) -> bool {
    let tensor_extents: HashMap<TensorId, Vec<SymExpr>> = program
        .tensors
        .iter()
        .map(|t| (t.id, t.view.extents.clone()))
        .collect();

    fn prune_block(
        block: &mut Block,
        dead_scratches: &HashSet<TensorId>,
        removed_domains: &mut HashSet<WorkDomainId>,
        tensor_extents: &HashMap<TensorId, Vec<SymExpr>>,
        range_env: &mut RangeEnv,
        let_defs: &mut HashMap<ValId, PureExpr>,
        div_rem_defs: &mut HashMap<ValId, (bool, PureExpr, PureExpr)>,
    ) -> bool {
        let mut changed = false;
        let old_stmts = std::mem::take(&mut block.stmts);
        let mut new_stmts = Vec::with_capacity(old_stmts.len());
        for (sid, mut stmt) in old_stmts {
            if matches!(stmt, Stmt::Let { .. } | Stmt::DivRem { .. }) {
                range_env.record_stmt_defs(&stmt);
            }
            let saved_for_env = if matches!(stmt, Stmt::For { .. }) {
                let saved = range_env.clone();
                range_env.record_stmt_defs(&stmt);
                Some(saved)
            } else {
                None
            };
            match &mut stmt {
                Stmt::Let { dst, expr, .. } => {
                    let_defs.insert(*dst, expr.clone());
                }
                Stmt::DivRem {
                    dst,
                    is_rem,
                    lhs,
                    rhs,
                    ..
                } => {
                    div_rem_defs.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
                }
                Stmt::Store {
                    tensor,
                    indices,
                    value,
                    ..
                } if dead_scratches.contains(tensor) => {
                    // Only eliminate a dead scratch store when it is provably total
                    // (non-trapping value/indices and every index provably in-bounds,
                    // Astra mcsgv5 #5).
                    let store_is_total = !pure_expr_may_trap_deforest(value, range_env)
                        && !indices
                            .iter()
                            .any(|ix| pure_expr_may_trap_deforest(ix, range_env))
                        && tensor_extents.get(tensor).is_some_and(|exts| {
                            exts.len() == indices.len()
                                && indices.iter().zip(exts.iter()).all(|(ix, ext)| {
                                    index_proven_in_bounds(
                                        ix,
                                        ext,
                                        range_env,
                                        let_defs,
                                        div_rem_defs,
                                    )
                                })
                        });
                    if store_is_total {
                        changed = true;
                        continue;
                    }
                }
                Stmt::If {
                    cond,
                    joins,
                    then_block,
                    else_block,
                } => {
                    let saved_env = range_env.clone();
                    refine_env_for_eq_cond(cond, let_defs, range_env);
                    if prune_block(
                        then_block,
                        dead_scratches,
                        removed_domains,
                        tensor_extents,
                        range_env,
                        let_defs,
                        div_rem_defs,
                    ) {
                        changed = true;
                    }
                    let then_has_eff = then_block.stmts.iter().any(|(_, s)| {
                        stmt_has_observable_effect(
                            s,
                            tensor_extents,
                            range_env,
                            let_defs,
                            div_rem_defs,
                        )
                    });
                    *range_env = saved_env;
                    if prune_block(
                        else_block,
                        dead_scratches,
                        removed_domains,
                        tensor_extents,
                        range_env,
                        let_defs,
                        div_rem_defs,
                    ) {
                        changed = true;
                    }
                    let else_has_eff = else_block.stmts.iter().any(|(_, s)| {
                        stmt_has_observable_effect(
                            s,
                            tensor_extents,
                            range_env,
                            let_defs,
                            div_rem_defs,
                        )
                    });
                    range_env.record_if_joins(joins);
                    if !pure_expr_may_trap_deforest(cond, range_env)
                        && joins.is_empty()
                        && then_block.yields.is_empty()
                        && else_block.yields.is_empty()
                        && !then_has_eff
                        && !else_has_eff
                    {
                        collect_work_domains_in_stmts(
                            std::slice::from_ref(&(sid, stmt)),
                            removed_domains,
                        );
                        changed = true;
                        continue;
                    }
                }
                Stmt::For {
                    start,
                    end,
                    step,
                    carries,
                    body,
                    ..
                } => {
                    if prune_block(
                        body,
                        dead_scratches,
                        removed_domains,
                        tensor_extents,
                        range_env,
                        let_defs,
                        div_rem_defs,
                    ) {
                        changed = true;
                    }
                    let body_has_eff = body.stmts.iter().any(|(_, s)| {
                        stmt_has_observable_effect(
                            s,
                            tensor_extents,
                            range_env,
                            let_defs,
                            div_rem_defs,
                        )
                    });
                    if let Some(saved) = saved_for_env {
                        *range_env = saved;
                    }
                    let header_may_trap = for_header_may_trap_deforest(start, end, step, range_env);
                    if !header_may_trap
                        && carries.is_empty()
                        && body.yields.is_empty()
                        && !body_has_eff
                    {
                        collect_work_domains_in_stmts(
                            std::slice::from_ref(&(sid, stmt)),
                            removed_domains,
                        );
                        changed = true;
                        continue;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if prune_block(
                        cond_block,
                        dead_scratches,
                        removed_domains,
                        tensor_extents,
                        range_env,
                        let_defs,
                        div_rem_defs,
                    ) {
                        changed = true;
                    }
                    if prune_block(
                        body,
                        dead_scratches,
                        removed_domains,
                        tensor_extents,
                        range_env,
                        let_defs,
                        div_rem_defs,
                    ) {
                        changed = true;
                    }
                }
                _ => {}
            }
            new_stmts.push((sid, stmt));
        }
        block.stmts = new_stmts;
        changed
    }

    let mut any_changed = false;
    loop {
        let analysis = ProgramAnalysis::new_with_bounds(program, sym_bounds.clone());
        let escapes = EscapeCollector::collect(program);
        let alias = analysis.alias_table();

        let mut has_read_or_atomic: HashSet<TensorId> = HashSet::new();
        let mut has_write: HashSet<TensorId> = HashSet::new();
        for acc in &analysis.body_accesses().accesses {
            if acc.kind.is_read() || acc.kind.is_atomic() {
                has_read_or_atomic.insert(acc.tensor);
            }
            if acc.kind.is_write() {
                has_write.insert(acc.tensor);
            }
        }

        let mut dead_scratches: HashSet<TensorId> = HashSet::new();
        for decl in &program.tensors {
            if decl.role != TensorRole::Scratch {
                continue;
            }
            if !has_write.contains(&decl.id) {
                continue;
            }
            if has_read_or_atomic.contains(&decl.id)
                || alias.has_distinct_alias(decl.id)
                || escapes.escaped.contains(&decl.id)
                || escapes.pure_extent_refs.contains(&decl.id)
                || escapes.repack_tensors.contains(&decl.id)
            {
                continue;
            }
            dead_scratches.insert(decl.id);
        }

        if dead_scratches.is_empty() {
            break;
        }

        let mut removed_domains: HashSet<WorkDomainId> = HashSet::new();
        let mut range_env = analysis.range_env().clone();
        let mut let_defs: HashMap<ValId, PureExpr> = HashMap::new();
        let mut div_rem_defs: HashMap<ValId, (bool, PureExpr, PureExpr)> = HashMap::new();
        let iter_changed = prune_block(
            &mut program.body,
            &dead_scratches,
            &mut removed_domains,
            &tensor_extents,
            &mut range_env,
            &mut let_defs,
            &mut div_rem_defs,
        );
        if !iter_changed {
            break;
        }
        program
            .work_domains
            .retain(|wd| !removed_domains.contains(&wd.id));
        any_changed = true;
    }
    any_changed
}

/// Fold adjacent `T[idx] = default_val; if cond { ...; T[idx] = then_val }`
/// (with empty `else_block`, empty `joins`, and no read/other-write of `T` in
/// `then_block`) into a single conditional-join `Stmt::If` + `Stmt::Store`.
///
/// This eliminates redundant double stores and exposes single-store scratch
/// producers to [`inline_pure_scratch_producers_with_bounds`].
fn fold_conditional_overwrite_stores(program: &mut LoopProgram) -> bool {
    fn tensors_may_alias(
        a: TensorId,
        b: TensorId,
        tensor_storages: &HashMap<TensorId, StorageId>,
    ) -> bool {
        if a == b {
            return true;
        }
        match (tensor_storages.get(&a), tensor_storages.get(&b)) {
            (Some(sa), Some(sb)) => sa == sb,
            // Fail closed if either tensor lacks storage metadata.
            _ => true,
        }
    }

    fn block_reads_writes_or_exits_for_tensor(
        block: &Block,
        tid: TensorId,
        tensor_storages: &HashMap<TensorId, StorageId>,
        skip_last: bool,
    ) -> bool {
        let len = if skip_last && !block.stmts.is_empty() {
            block.stmts.len() - 1
        } else {
            block.stmts.len()
        };
        for (_, stmt) in &block.stmts[..len] {
            match stmt {
                Stmt::Return { .. } => return true,
                Stmt::Load { tensor, .. }
                | Stmt::Store { tensor, .. }
                | Stmt::Atomic { tensor, .. }
                    if tensors_may_alias(*tensor, tid, tensor_storages) =>
                {
                    return true;
                }
                Stmt::Repack { src, dst, .. }
                    if tensors_may_alias(*src, tid, tensor_storages)
                        || tensors_may_alias(*dst, tid, tensor_storages) =>
                {
                    return true;
                }
                Stmt::For { body, .. } => {
                    if block_reads_writes_or_exits_for_tensor(body, tid, tensor_storages, false) {
                        return true;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if block_reads_writes_or_exits_for_tensor(
                        cond_block,
                        tid,
                        tensor_storages,
                        false,
                    ) || block_reads_writes_or_exits_for_tensor(
                        body,
                        tid,
                        tensor_storages,
                        false,
                    ) {
                        return true;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if block_reads_writes_or_exits_for_tensor(
                        then_block,
                        tid,
                        tensor_storages,
                        false,
                    ) || block_reads_writes_or_exits_for_tensor(
                        else_block,
                        tid,
                        tensor_storages,
                        false,
                    ) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn fold_in_block(
        block: &mut Block,
        decl_dtypes: &HashMap<TensorId, DType>,
        tensor_storages: &HashMap<TensorId, StorageId>,
        id_gen: &mut IdGen,
    ) -> bool {
        let mut changed = false;
        // Recurse into child blocks first.
        for (_, stmt) in &mut block.stmts {
            match stmt {
                Stmt::For { body, .. } => {
                    if fold_in_block(body, decl_dtypes, tensor_storages, id_gen) {
                        changed = true;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if fold_in_block(cond_block, decl_dtypes, tensor_storages, id_gen) {
                        changed = true;
                    }
                    if fold_in_block(body, decl_dtypes, tensor_storages, id_gen) {
                        changed = true;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if fold_in_block(then_block, decl_dtypes, tensor_storages, id_gen) {
                        changed = true;
                    }
                    if fold_in_block(else_block, decl_dtypes, tensor_storages, id_gen) {
                        changed = true;
                    }
                }
                _ => {}
            }
        }

        if block.stmts.len() < 2 {
            return changed;
        }
        let old_stmts = std::mem::take(&mut block.stmts);
        let mut new_stmts = Vec::with_capacity(old_stmts.len());
        let mut i = 0;
        while i < old_stmts.len() {
            if let Stmt::Store {
                tensor: tid1,
                indices: idx1,
                ..
            } = &old_stmts[i].1
            {
                if decl_dtypes.contains_key(tid1) {
                    // Scan forward across pure / non-conflicting ANF setup statements
                    // (e.g. `let cmp = v > 0.0`) to find a matching conditional overwrite
                    // `if cond { ...; T[idx] = then_val }`.
                    let mut match_j = None;
                    let mut j = i + 1;
                    while j < old_stmts.len() {
                        match &old_stmts[j].1 {
                            Stmt::Let { .. } | Stmt::DivRem { .. } => {
                                j += 1;
                            }
                            Stmt::Load { tensor, .. }
                                if !tensors_may_alias(*tensor, *tid1, tensor_storages) =>
                            {
                                j += 1;
                            }
                            Stmt::If {
                                joins,
                                then_block,
                                else_block,
                                ..
                            } if joins.is_empty()
                                && else_block.stmts.is_empty()
                                && else_block.yields.is_empty()
                                && then_block.yields.is_empty() =>
                            {
                                if let Some((
                                    _,
                                    Stmt::Store {
                                        tensor: tid2,
                                        indices: idx2,
                                        ..
                                    },
                                )) = then_block.stmts.last()
                                {
                                    if tid1 == tid2
                                        && idx1 == idx2
                                        && !block_reads_writes_or_exits_for_tensor(
                                            then_block,
                                            *tid1,
                                            tensor_storages,
                                            true,
                                        )
                                    {
                                        match_j = Some(j);
                                    }
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                    if let Some(if_idx) = match_j {
                        let (store_sid, store_stmt) = old_stmts[i].clone();
                        let (if_sid, if_stmt) = old_stmts[if_idx].clone();
                        let Stmt::Store {
                            scope,
                            tensor,
                            indices,
                            value: default_val,
                        } = store_stmt
                        else {
                            unreachable!()
                        };
                        let Stmt::If {
                            cond,
                            mut then_block,
                            else_block,
                            ..
                        } = if_stmt
                        else {
                            unreachable!()
                        };
                        let (_, then_store) = then_block.stmts.pop().expect("checked last store");
                        let Stmt::Store {
                            value: then_val, ..
                        } = then_store
                        else {
                            unreachable!()
                        };
                        let dtype = decl_dtypes[&tensor];
                        let merged_val = id_gen.fresh_val();
                        for mid in &old_stmts[(i + 1)..if_idx] {
                            new_stmts.push(mid.clone());
                        }
                        new_stmts.push((
                            if_sid,
                            Stmt::If {
                                cond,
                                then_block,
                                else_block,
                                joins: vec![(
                                    RegionParam::Scalar(merged_val, dtype),
                                    RegionValue::Scalar(then_val, dtype),
                                    RegionValue::Scalar(default_val, dtype),
                                )],
                            },
                        ));
                        new_stmts.push((
                            store_sid,
                            Stmt::Store {
                                scope,
                                tensor,
                                indices,
                                value: PureExpr::Val(merged_val),
                            },
                        ));
                        changed = true;
                        i = if_idx + 1;
                        continue;
                    }
                }
            }
            new_stmts.push(old_stmts[i].clone());
            i += 1;
        }
        block.stmts = new_stmts;
        changed
    }

    let decl_dtypes: HashMap<TensorId, DType> = program
        .tensors
        .iter()
        .filter(|d| d.role == TensorRole::Scratch)
        .map(|d| (d.id, d.view.decoded_dtype))
        .collect();
    let tensor_storages: HashMap<TensorId, StorageId> = program
        .tensors
        .iter()
        .map(|d| (d.id, d.view.storage))
        .collect();
    let mut id_gen = IdGen::from_program(&program.body, &program.params, &program.work_domains);
    fold_in_block(&mut program.body, &decl_dtypes, &tensor_storages, &mut id_gen)
}

// ============================================================================
// Shared Structural Helpers
// ============================================================================

/// Peel a contiguous nest of unit-step, zero-start, carry-free `Stmt::For`
/// loops from `stmt`, returning `(axes, ends, innermost_body)`.
/// When `require_parallel` is `false`, non-parallel loops are also peeled
/// (used by deforestation, which independently verifies single bijective
/// write to a non-aliased scratch with zero reads and zero forbidden effects).
fn peel_for_nest(
    stmt: &Stmt,
    require_parallel: bool,
) -> Option<(Vec<AxisId>, Vec<SymExpr>, &Block)> {
    let mut axes = Vec::new();
    let mut ends = Vec::new();
    let mut cur = stmt;
    loop {
        let Stmt::For {
            axis,
            start,
            end,
            step,
            parallel,
            carries,
            body,
            ..
        } = cur
        else {
            break;
        };
        if (require_parallel && !*parallel)
            || !carries.is_empty()
            || start.simplify() != SymExpr::Const(0)
            || step.simplify() != SymExpr::Const(1)
        {
            return None;
        }
        if !body.yields.is_empty() || !body.local_scratches.is_empty() {
            return None;
        }
        axes.push(*axis);
        ends.push(end.simplify());

        // Continue peeling if the body consists solely of another matching `For`.
        if body.stmts.len() == 1
            && matches!(
                body.stmts[0].1,
                Stmt::For { parallel: p, .. } if !require_parallel || p
            )
        {
            let next = &body.stmts[0].1;
            if let Stmt::For {
                start: ns,
                step: nst,
                carries: nc,
                body: nb,
                ..
            } = next
            {
                if nc.is_empty()
                    && ns.simplify() == SymExpr::Const(0)
                    && nst.simplify() == SymExpr::Const(1)
                    && nb.yields.is_empty()
                    && nb.local_scratches.is_empty()
                {
                    cur = next;
                    continue;
                }
            }
        }
        return Some((axes, ends, body));
    }
    None
}

/// Peel a contiguous nest of unit-step, zero-start, carry-free `parallel`
/// `Stmt::For` loops from `stmt`, returning `(axes, ends, innermost_body)`.
fn peel_parallel_for_nest(stmt: &Stmt) -> Option<(Vec<AxisId>, Vec<SymExpr>, &Block)> {
    peel_for_nest(stmt, true)
}

/// Mutable counterpart: navigate to the innermost `Block` of a peeled `For` nest
/// of known `depth >= 1`.
fn innermost_for_body_mut(stmt: &mut Stmt, depth: usize) -> &mut Block {
    debug_assert!(depth >= 1);
    let mut cur = stmt;
    for d in 0..depth {
        match cur {
            Stmt::For { body, .. } => {
                if d + 1 == depth {
                    return body;
                }
                cur = &mut body.stmts[0].1;
            }
            _ => panic!("innermost_for_body_mut: expected Stmt::For at depth {d}"),
        }
    }
    unreachable!()
}

/// Update `scope` on all direct (non-nested) scoped statements in `stmts` when
/// moving them into a new immediately enclosing `Block`.
fn rescope_direct_stmts(stmts: &mut [(StmtId, Stmt)], new_scope: ControlScopeId) {
    for (_, stmt) in stmts {
        match stmt {
            Stmt::Load { scope, .. }
            | Stmt::Store { scope, .. }
            | Stmt::Repack { scope, .. } => {
                *scope = new_scope;
            }
            Stmt::Atomic { scope_id, .. } => {
                *scope_id = new_scope;
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::If { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

/// Collect all tensors that escape via `program.params`, `program.result`,
/// `Stmt::Return`, `Block::yields`, `Stmt::If::joins`, or `PureExpr::Extent`,
/// as well as any tensor read or written by `Stmt::Repack`.
struct EscapeCollector {
    escaped: HashSet<TensorId>,
    pure_extent_refs: HashSet<TensorId>,
    repack_tensors: HashSet<TensorId>,
}

impl EscapeCollector {
    fn collect(program: &LoopProgram) -> Self {
        let mut c = Self {
            escaped: HashSet::new(),
            pure_extent_refs: HashSet::new(),
            repack_tensors: HashSet::new(),
        };
        for p in &program.params {
            if let RegionParam::Tensor(tid) = p {
                c.escaped.insert(*tid);
            }
        }
        c.record_rv(&program.result);
        c.visit_block(&program.body);
        c
    }

    fn record_rv(&mut self, rv: &RegionValue) {
        match rv {
            RegionValue::Tensor(tid) => {
                self.escaped.insert(*tid);
            }
            RegionValue::Tuple(items) => {
                for item in items {
                    self.record_rv(item);
                }
            }
            RegionValue::Scalar(_, _) => {}
        }
    }
}

impl IrVisitor for EscapeCollector {
    fn visit_block(&mut self, block: &Block) {
        for p in &block.params {
            if let RegionParam::Tensor(tid) = p {
                self.escaped.insert(*tid);
            }
        }
        for rv in &block.yields {
            self.record_rv(rv);
        }
        walk_block(self, block);
    }

    fn visit_stmt(&mut self, id: StmtId, stmt: &Stmt) {
        match stmt {
            Stmt::Return { value } => self.record_rv(value),
            Stmt::If { joins, .. } => {
                for (rp, tv, ev) in joins {
                    if let RegionParam::Tensor(tid) = rp {
                        self.escaped.insert(*tid);
                    }
                    self.record_rv(tv);
                    self.record_rv(ev);
                }
            }
            Stmt::Repack { src, dst, .. } => {
                self.repack_tensors.insert(*src);
                self.repack_tensors.insert(*dst);
            }
            _ => {}
        }
        walk_stmt(self, id, stmt);
    }

    fn visit_pure_expr(&mut self, expr: &PureExpr) {
        if let PureExpr::Extent { tensor, .. } = expr {
            self.pure_extent_refs.insert(*tensor);
        }
        walk_pure_expr(self, expr);
    }
}

/// Check whether `SymExpr` contains any division by a non-proven-nonzero divisor
/// (conservative guard against zero-divisor symbolic loop bounds).
fn sym_has_unsafe_div(expr: &SymExpr) -> bool {
    match expr {
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => false,
        SymExpr::FloorDiv(a, b) | SymExpr::CeilDiv(a, b) => {
            let divisor_ok = matches!(b.simplify(), SymExpr::Const(c) if c > 0);
            !divisor_ok || sym_has_unsafe_div(a) || sym_has_unsafe_div(b)
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => sym_has_unsafe_div(a) || sym_has_unsafe_div(b),
    }
}

/// Check whether `SymExpr` references any axis in `axes`.
fn sym_uses_any_axis(expr: &SymExpr, axes: &HashSet<AxisId>) -> bool {
    match expr {
        SymExpr::Axis(a) => axes.contains(a),
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => sym_uses_any_axis(a, axes) || sym_uses_any_axis(b, axes),
    }
}

/// Inspect a producer inner body (excluding its final `Store`) for:
/// - recursive statement count
/// - maximum nested `For` depth
/// - boundedness of any nested `For`
/// - absence of producer axes inside `SymExpr` bounds
/// - absence of unsafe symbolic divisions in loop bounds
struct ProducerBodyCheck<'a> {
    prod_axes: &'a HashSet<AxisId>,
    domain_kinds: &'a HashMap<WorkDomainId, WorkDomainKind>,
    total_stmts: usize,
    cur_for_depth: usize,
    max_for_depth: usize,
    reject: bool,
}

impl<'a> ProducerBodyCheck<'a> {
    fn check(
        stmts: &[(StmtId, Stmt)],
        prod_axes: &'a HashSet<AxisId>,
        domain_kinds: &'a HashMap<WorkDomainId, WorkDomainKind>,
    ) -> bool {
        let mut c = Self {
            prod_axes,
            domain_kinds,
            total_stmts: 0,
            cur_for_depth: 0,
            max_for_depth: 0,
            reject: false,
        };
        for &(id, ref stmt) in stmts {
            c.visit_stmt(id, stmt);
            if c.reject {
                return false;
            }
        }
        !c.reject && c.total_stmts <= MAX_PRODUCER_STMTS && c.max_for_depth <= 1
    }

    fn count_block_stmts(block: &Block) -> usize {
        let mut n = 0;
        for (_, stmt) in &block.stmts {
            n += 1;
            match stmt {
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    n += Self::count_block_stmts(then_block) + Self::count_block_stmts(else_block);
                }
                Stmt::For { body, .. } => {
                    n += Self::count_block_stmts(body);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    n += Self::count_block_stmts(cond_block) + Self::count_block_stmts(body);
                }
                _ => {}
            }
        }
        n
    }
}

impl<'a> IrVisitor for ProducerBodyCheck<'a> {
    fn visit_stmt(&mut self, id: StmtId, stmt: &Stmt) {
        if self.reject {
            return;
        }
        self.total_stmts += 1;
        if self.total_stmts > MAX_PRODUCER_STMTS {
            self.reject = true;
            return;
        }
        match stmt {
            Stmt::For {
                domain,
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                // Never inline a producer that contains a contraction, associative reduction,
                // or floating-point accumulation loop (those are reductions, not cheap views).
                if matches!(
                    self.domain_kinds.get(domain),
                    Some(WorkDomainKind::Contraction | WorkDomainKind::AssociativeReduce)
                ) {
                    self.reject = true;
                    return;
                }
                if carries.iter().any(|(_, dt, _, _)| {
                    matches!(
                        dt,
                        seismic_lang::types::DType::F32
                            | seismic_lang::types::DType::F16
                            | seismic_lang::types::DType::BF16
                    )
                }) {
                    self.reject = true;
                    return;
                }
                if !body.yields.iter().all(|y| matches!(y, RegionValue::Scalar(..)))
                    || !body.local_scratches.is_empty()
                {
                    self.reject = true;
                    return;
                }
                if sym_has_unsafe_div(start)
                    || sym_has_unsafe_div(end)
                    || sym_has_unsafe_div(step)
                    || sym_uses_any_axis(start, self.prod_axes)
                    || sym_uses_any_axis(end, self.prod_axes)
                    || sym_uses_any_axis(step, self.prod_axes)
                {
                    self.reject = true;
                    return;
                }
                // Check constant trip count if known; reject heavy loops (e.g. 10-round Philox).
                if let (SymExpr::Const(s), SymExpr::Const(e), SymExpr::Const(st)) =
                    (start.simplify(), end.simplify(), step.simplify())
                {
                    if st <= 0 || (e > s && (e - s + st - 1) / st > MAX_INNER_FOR_CONST_TRIPS) {
                        self.reject = true;
                        return;
                    }
                }
                if Self::count_block_stmts(body) > MAX_INNER_FOR_STMTS {
                    self.reject = true;
                    return;
                }
                self.cur_for_depth += 1;
                self.max_for_depth = self.max_for_depth.max(self.cur_for_depth);
                if self.max_for_depth > 1 {
                    self.reject = true;
                    return;
                }
                walk_stmt(self, id, stmt);
                self.cur_for_depth -= 1;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if !then_block
                    .yields
                    .iter()
                    .all(|y| matches!(y, RegionValue::Scalar(..)))
                    || !else_block
                        .yields
                        .iter()
                        .all(|y| matches!(y, RegionValue::Scalar(..)))
                    || !then_block.local_scratches.is_empty()
                    || !else_block.local_scratches.is_empty()
                {
                    self.reject = true;
                    return;
                }
                walk_stmt(self, id, stmt);
            }
            Stmt::While { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {
                self.reject = true;
            }
            _ => walk_stmt(self, id, stmt),
        }
    }
}

/// Rewrite all `SymExpr::Extent { tensor: target, axis }` in `program` to
/// `replacement_extents[axis]`.
fn rewrite_sym_extents_in_program(
    program: &mut LoopProgram,
    target: TensorId,
    replacement_extents: &[SymExpr],
) {
    fn rw_sym(sym: &mut SymExpr, target: TensorId, repl: &[SymExpr]) {
        match sym {
            SymExpr::Extent { tensor, axis } if *tensor == target => {
                if let Some(r) = repl.get(*axis) {
                    *sym = r.clone();
                }
            }
            SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                rw_sym(a, target, repl);
                rw_sym(b, target, repl);
            }
        }
    }

    fn rw_block(block: &mut Block, target: TensorId, repl: &[SymExpr]) {
        for (_, stmt) in &mut block.stmts {
            match stmt {
                Stmt::For {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    rw_sym(start, target, repl);
                    rw_sym(end, target, repl);
                    rw_sym(step, target, repl);
                    rw_block(body, target, repl);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    rw_block(then_block, target, repl);
                    rw_block(else_block, target, repl);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    rw_block(cond_block, target, repl);
                    rw_block(body, target, repl);
                }
                _ => {}
            }
        }
    }

    for decl in &mut program.tensors {
        if decl.id == target {
            continue;
        }
        for ext in &mut decl.view.extents {
            rw_sym(ext, target, replacement_extents);
        }
        for st in &mut decl.view.strides {
            rw_sym(st, target, replacement_extents);
        }
    }
    rw_block(&mut program.body, target, replacement_extents);
}

fn sym_references_tensor(expr: &SymExpr, target: TensorId) -> bool {
    match expr {
        SymExpr::Extent { tensor, .. } => *tensor == target,
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Axis(_) => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            sym_references_tensor(a, target) || sym_references_tensor(b, target)
        }
    }
}

// ============================================================================
// Pass 1: Pure Coordinate-Indexed Producer Deforestation
// ============================================================================

/// A verified deforestation candidate located at a specific lexical `Block`
/// (identified by `block_scope`) and statement index `prod_idx`.
struct DeforestCandidate {
    block_scope: ControlScopeId,
    prod_idx: usize,
    last_consumer_idx: usize,
    tensor: TensorId,
    /// Producer loop axes in the order corresponding to `tensor`'s dimensions `0..rank`.
    dim_to_prod_axis: Vec<AxisId>,
    /// Producer inner statements (excluding the final `Store`).
    prod_prefix_stmts: Vec<(StmtId, Stmt)>,
    /// Value expression stored into `tensor[a_0, ..., a_{r-1}]`.
    prod_store_value: PureExpr,
    /// `tensor`'s extents (used to rewrite `SymExpr::Extent { tensor, .. }`).
    replacement_extents: Vec<SymExpr>,
    /// Exact number of consumer `Stmt::Load` sites matched for `tensor`.
    expected_reads: usize,
}

/// Find one valid deforestation candidate in `program` using an immutable
/// [`ProgramAnalysis`].
fn find_deforest_candidate(
    program: &LoopProgram,
    sym_bounds: &SymBoundsMap,
) -> Option<DeforestCandidate> {
    let analysis = ProgramAnalysis::new_with_bounds(program, sym_bounds.clone());
    let escapes = EscapeCollector::collect(program);
    let decl_map: HashMap<TensorId, &crate::TensorDecl> =
        program.tensors.iter().map(|d| (d.id, d)).collect();
    let domain_kinds: HashMap<WorkDomainId, WorkDomainKind> = program
        .work_domains
        .iter()
        .map(|wd| (wd.id, wd.kind))
        .collect();

    // Pre-index whole-program accesses per TensorId.
    let mut all_writes: HashMap<TensorId, usize> = HashMap::new();
    let mut all_reads: HashMap<TensorId, usize> = HashMap::new();
    let mut bad_access: HashSet<TensorId> = escapes.repack_tensors.clone();
    for acc in &analysis.body_accesses().accesses {
        if acc.kind.is_atomic() || acc.component.is_some() {
            bad_access.insert(acc.tensor);
        }
        if acc.kind.is_write() {
            *all_writes.entry(acc.tensor).or_default() += 1;
        }
        if acc.kind.is_read() {
            *all_reads.entry(acc.tensor).or_default() += 1;
        }
    }

    let tensor_extents: HashMap<TensorId, Vec<SymExpr>> = program
        .tensors
        .iter()
        .map(|t| (t.id, t.view.extents.clone()))
        .collect();
    let mut range_env = analysis.range_env().clone();
    let mut let_defs: HashMap<ValId, PureExpr> = HashMap::new();
    let mut div_rem_defs: HashMap<ValId, (bool, PureExpr, PureExpr)> = HashMap::new();

    find_deforest_in_block(
        &program.body,
        &analysis,
        &escapes,
        &decl_map,
        &tensor_extents,
        &domain_kinds,
        &all_writes,
        &all_reads,
        &bad_access,
        &mut range_env,
        &mut let_defs,
        &mut div_rem_defs,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_deforest_in_block(
    block: &Block,
    analysis: &ProgramAnalysis<'_>,
    escapes: &EscapeCollector,
    decl_map: &HashMap<TensorId, &crate::TensorDecl>,
    tensor_extents: &HashMap<TensorId, Vec<SymExpr>>,
    domain_kinds: &HashMap<WorkDomainId, WorkDomainKind>,
    all_writes: &HashMap<TensorId, usize>,
    all_reads: &HashMap<TensorId, usize>,
    bad_access: &HashSet<TensorId>,
    range_env: &mut RangeEnv,
    let_defs: &mut HashMap<ValId, PureExpr>,
    div_rem_defs: &mut HashMap<ValId, (bool, PureExpr, PureExpr)>,
) -> Option<DeforestCandidate> {
    let alias = analysis.alias_table();

    let mut scan_env = range_env.clone();
    let mut scan_let_defs = let_defs.clone();
    let mut scan_div_rem_defs = div_rem_defs.clone();
    for prod_idx in 0..block.stmts.len() {
        let (prod_sid, prod_stmt) = &block.stmts[prod_idx];
        if let Some(cand) = try_match_producer_at(
            block,
            prod_idx,
            *prod_sid,
            prod_stmt,
            analysis,
            alias,
            escapes,
            decl_map,
            tensor_extents,
            domain_kinds,
            all_writes,
            all_reads,
            bad_access,
            &scan_env,
            &scan_let_defs,
            &scan_div_rem_defs,
        ) {
            return Some(cand);
        }
        match prod_stmt {
            Stmt::Let { dst, expr, .. } => {
                scan_env.record_stmt_defs(prod_stmt);
                scan_let_defs.insert(*dst, expr.clone());
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                ..
            } => {
                scan_env.record_stmt_defs(prod_stmt);
                scan_div_rem_defs.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
            }
            Stmt::If { joins, .. } => {
                scan_env.record_if_joins(joins);
            }
            _ => {}
        }
    }

    // Recurse into child blocks.
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                range_env.record_stmt_defs(stmt);
                let_defs.insert(*dst, expr.clone());
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                ..
            } => {
                range_env.record_stmt_defs(stmt);
                div_rem_defs.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
            }
            Stmt::For { body, .. } => {
                let saved_env = range_env.clone();
                range_env.record_stmt_defs(stmt);
                let found = find_deforest_in_block(
                    body,
                    analysis,
                    escapes,
                    decl_map,
                    tensor_extents,
                    domain_kinds,
                    all_writes,
                    all_reads,
                    bad_access,
                    range_env,
                    let_defs,
                    div_rem_defs,
                );
                *range_env = saved_env;
                if let Some(c) = found {
                    return Some(c);
                }
            }
            Stmt::If {
                cond,
                joins,
                then_block,
                else_block,
                ..
            } => {
                let saved_env = range_env.clone();
                refine_env_for_eq_cond(cond, let_defs, range_env);
                if let Some(c) = find_deforest_in_block(
                    then_block,
                    analysis,
                    escapes,
                    decl_map,
                    tensor_extents,
                    domain_kinds,
                    all_writes,
                    all_reads,
                    bad_access,
                    range_env,
                    let_defs,
                    div_rem_defs,
                ) {
                    *range_env = saved_env;
                    return Some(c);
                }
                *range_env = saved_env;
                if let Some(c) = find_deforest_in_block(
                    else_block,
                    analysis,
                    escapes,
                    decl_map,
                    tensor_extents,
                    domain_kinds,
                    all_writes,
                    all_reads,
                    bad_access,
                    range_env,
                    let_defs,
                    div_rem_defs,
                ) {
                    return Some(c);
                }
                range_env.record_if_joins(joins);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if let Some(c) = find_deforest_in_block(
                    cond_block,
                    analysis,
                    escapes,
                    decl_map,
                    tensor_extents,
                    domain_kinds,
                    all_writes,
                    all_reads,
                    bad_access,
                    range_env,
                    let_defs,
                    div_rem_defs,
                ) {
                    return Some(c);
                }
                if let Some(c) = find_deforest_in_block(
                    body,
                    analysis,
                    escapes,
                    decl_map,
                    tensor_extents,
                    domain_kinds,
                    all_writes,
                    all_reads,
                    bad_access,
                    range_env,
                    let_defs,
                    div_rem_defs,
                ) {
                    return Some(c);
                }
            }
            _ => {}
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn try_match_producer_at(
    block: &Block,
    prod_idx: usize,
    prod_sid: StmtId,
    prod_stmt: &Stmt,
    analysis: &ProgramAnalysis<'_>,
    alias: &AliasTable,
    escapes: &EscapeCollector,
    decl_map: &HashMap<TensorId, &crate::TensorDecl>,
    tensor_extents: &HashMap<TensorId, Vec<SymExpr>>,
    domain_kinds: &HashMap<WorkDomainId, WorkDomainKind>,
    all_writes: &HashMap<TensorId, usize>,
    all_reads: &HashMap<TensorId, usize>,
    bad_access: &HashSet<TensorId>,
    range_env: &RangeEnv,
    let_defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr)>,
) -> Option<DeforestCandidate> {
    let (axes, ends, inner_body) = peel_for_nest(prod_stmt, false)?;
    let rank = axes.len();

    // Final statement must be an unconditional `Stmt::Store` to the candidate scratch `T`.
    let (_, Stmt::Store {
        tensor: tid,
        indices,
        value: store_val,
        ..
    }) = inner_body.stmts.last()?
    else {
        return None;
    };
    let tid = *tid;

    if indices.len() != rank {
        return None;
    }

    // 1. Tensor role, layout, non-aliasing, and non-escaping checks.
    let decl = *decl_map.get(&tid)?;
    if decl.role != TensorRole::Scratch {
        return None;
    }
    if decl.view.repr != registry::dense(decl.view.decoded_dtype) {
        return None;
    }
    if alias.has_distinct_alias(tid) {
        return None;
    }
    if escapes.escaped.contains(&tid) || escapes.pure_extent_refs.contains(&tid) {
        return None;
    }
    if bad_access.contains(&tid) {
        return None;
    }
    if decl.view.extents.len() != rank {
        return None;
    }
    if decl
        .view
        .extents
        .iter()
        .any(|e| sym_references_tensor(e, tid))
    {
        return None;
    }

    // Profitability: eliminate any pure single-producer scratch with at least 1
    // element (no arbitrary 1D `<= 64` cutoff; compile-time IR-growth bounds
    // remain enforced by `ProducerBodyCheck` and `MAX_CONSUMER_LOAD_SITES`).
    if rank == 1 {
        if let SymExpr::Const(n) = decl.view.extents[0].simplify() {
            if n <= 0 {
                return None;
            }
        }
    }

    // 2. Indices must be a bijection onto `axes`, covering `T`'s exact extents.
    let mut dim_to_prod_axis = Vec::with_capacity(rank);
    let mut used_axes: HashSet<AxisId> = HashSet::with_capacity(rank);
    for (dim, idx_expr) in indices.iter().enumerate() {
        let PureExpr::Axis(ax) = idx_expr else {
            return None;
        };
        let level = axes.iter().position(|a| a == ax)?;
        if !used_axes.insert(*ax) {
            return None;
        }
        if decl.view.extents[dim].simplify() != ends[level] {
            return None;
        }
        dim_to_prod_axis.push(*ax);
    }

    // 3. Producer effects & access purity.
    let prod_summary = analysis.stmt_accesses(prod_sid, prod_stmt);
    if prod_summary.has_any_effect(FORBIDDEN_EFFECTS) {
        return None;
    }
    if prod_summary.write_tensors.len() != 1 || !prod_summary.write_tensors.contains(&tid) {
        return None;
    }
    if prod_summary.read_tensors.contains(&tid) {
        return None;
    }
    let prod_write_count = prod_summary
        .accesses
        .iter()
        .filter(|a| a.kind.is_write())
        .count();
    if prod_write_count != 1 {
        return None;
    }
    // Every storage read by the producer must be known and device-local (not host-visible/awaited).
    for &rt in &prod_summary.read_tensors {
        let rdecl = *decl_map.get(&rt)?;
        if alias.storage_of(rt).is_none() || rdecl.view.access.is_host_visible() {
            return None;
        }
    }

    // 4. Producer body size, loop-boundedness, and totality gate (Astra mcsgv5 #5):
    //    every producer statement and the stored value must be provably non-trapping
    //    (in-bounds loads, non-trapping shifts/divrem) so eliminating the producer
    //    loop cannot drop a trap.
    let prefix_stmts = &inner_body.stmts[..inner_body.stmts.len() - 1];
    if !ProducerBodyCheck::check(prefix_stmts, &used_axes, domain_kinds) {
        return None;
    }
    let mut prod_range_env = range_env.clone();
    let mut prod_let_defs = let_defs.clone();
    let mut prod_div_rem_defs = div_rem_defs.clone();
    if prefix_stmts.iter().any(|(_, s)| {
        stmt_may_trap_deforest(
            s,
            tensor_extents,
            &mut prod_range_env,
            &mut prod_let_defs,
            &mut prod_div_rem_defs,
        )
    }) {
        return None;
    }
    if pure_expr_may_trap_deforest(store_val, &prod_range_env) {
        return None;
    }

    // 5. Whole-program write/read counts & dominance check.
    if all_writes.get(&tid).copied().unwrap_or(0) != 1 {
        return None;
    }
    let total_reads = all_reads.get(&tid).copied().unwrap_or(0);
    if total_reads == 0 || total_reads > MAX_CONSUMER_LOAD_SITES {
        return None;
    }

    // Verify ALL reads of `tid` occur in `block.stmts[prod_idx + 1 ..]` (dominated by producer)
    // and check no intervening statement writes any storage read by the producer.
    let mut dominated_reads = 0usize;
    let mut last_consumer_idx = None;
    let mut intervening_summaries: Vec<AccessSummary> = Vec::new();
    for j in (prod_idx + 1)..block.stmts.len() {
        let (sid, stmt) = &block.stmts[j];
        let s_acc = analysis.stmt_accesses(*sid, stmt);
        let reads_here = s_acc
            .accesses
            .iter()
            .filter(|a| a.tensor == tid && a.kind == AccessKind::Read)
            .count();
        if reads_here > 0 {
            dominated_reads += reads_here;
            last_consumer_idx = Some(j);
        }
        intervening_summaries.push(s_acc);
    }

    if dominated_reads != total_reads {
        return None;
    }
    let last_consumer_idx = last_consumer_idx?;

    // No tensor read by the producer may alias any write in `block.stmts[prod_idx + 1 ..= last_consumer_idx]`.
    for s_acc in &intervening_summaries[..=(last_consumer_idx - prod_idx - 1)] {
        if prod_summary
            .read_tensors
            .iter()
            .any(|&rt| s_acc.writes_may_alias(rt, analysis))
        {
            return None;
        }
    }

    // Verify all consumer `Stmt::Load`s of `tid` have matching rank and dtype,
    // are provably in-bounds of `tid`'s extents (Astra mcsgv5 #5), and do not
    // have a non-trivial broadcast loop nested *inside* any indexed axis
    // (which identifies reused activation-staging buffers like `A[row, k]` broadcast
    // across `col in 0..N`, as opposed to streaming views like `W[col, k]`).
    let mut enclosing_loops: Vec<(AxisId, Option<i64>)> = Vec::new();
    let mut cons_range_env = range_env.clone();
    let mut cons_let_defs = let_defs.clone();
    let mut cons_div_rem_defs = div_rem_defs.clone();
    if !all_loads_compatible(
        &block.stmts[(prod_idx + 1)..=last_consumer_idx],
        tid,
        rank,
        decl.view.decoded_dtype,
        &decl.view.extents,
        &mut enclosing_loops,
        &mut cons_range_env,
        &mut cons_let_defs,
        &mut cons_div_rem_defs,
    ) {
        return None;
    }

    Some(DeforestCandidate {
        block_scope: block.scope,
        prod_idx,
        last_consumer_idx,
        tensor: tid,
        dim_to_prod_axis,
        prod_prefix_stmts: prefix_stmts.to_vec(),
        prod_store_value: store_val.clone(),
        replacement_extents: decl.view.extents.clone(),
        expected_reads: dominated_reads,
    })
}

fn collect_axes_in_pure_expr(expr: &PureExpr, out: &mut HashSet<AxisId>) {
    struct AxisFinder<'a>(&'a mut HashSet<AxisId>);
    impl<'a> IrVisitor for AxisFinder<'a> {
        fn visit_pure_expr(&mut self, expr: &PureExpr) {
            if let PureExpr::Axis(a) = expr {
                self.0.insert(*a);
            }
            walk_pure_expr(self, expr);
        }
    }
    AxisFinder(out).visit_pure_expr(expr);
}

fn const_trip_count(start: &SymExpr, end: &SymExpr, step: &SymExpr) -> Option<i64> {
    if let (SymExpr::Const(s), SymExpr::Const(e), SymExpr::Const(st)) =
        (start.simplify(), end.simplify(), step.simplify())
    {
        if st > 0 {
            return Some(if e <= s { 0 } else { (e - s + st - 1) / st });
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn all_loads_compatible(
    stmts: &[(StmtId, Stmt)],
    tid: TensorId,
    rank: usize,
    dtype: seismic_lang::types::DType,
    tid_extents: &[SymExpr],
    enclosing_loops: &mut Vec<(AxisId, Option<i64>)>,
    range_env: &mut RangeEnv,
    let_defs: &mut HashMap<ValId, PureExpr>,
    div_rem_defs: &mut HashMap<ValId, (bool, PureExpr, PureExpr)>,
) -> bool {
    for (_, stmt) in stmts {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                range_env.record_stmt_defs(stmt);
                let_defs.insert(*dst, expr.clone());
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                ..
            } => {
                range_env.record_stmt_defs(stmt);
                div_rem_defs.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
            }
            Stmt::Load {
                tensor,
                indices,
                dtype: load_dt,
                component,
                ..
            } if *tensor == tid => {
                if indices.len() != rank || *load_dt != dtype || component.is_some() {
                    return false;
                }
                // Totality proof (Astra mcsgv5 #5): every eliminated consumer load
                // must be provably in-bounds of `tid_extents` and non-trapping so
                // an OOB load like `T[128]` on `T[128]` is NEVER replaced with `128`.
                if indices
                    .iter()
                    .any(|ix| pure_expr_may_trap_deforest(ix, range_env))
                    || !indices.iter().zip(tid_extents.iter()).all(|(ix, ext)| {
                        index_proven_in_bounds(ix, ext, range_env, let_defs, div_rem_defs)
                    })
                {
                    return false;
                }
                // Check for broadcast reuse:
                // 1. Never inline across a known-large (> 8) broadcast loop (at any depth),
                //    nor across ANY non-small broadcast loop for a 1D staging vector (e.g.
                //    `down_row[F]` staged in shared memory and broadcast across `col in 0..H`).
                // 2. For rank >= 2, never inline if a non-small broadcast loop sits *inside*
                //    an indexed axis (e.g. `rows[row, k]` broadcast across `col in 0..N`),
                //    while allowing outermost batch broadcast (e.g. `view[col, k]` broadcast
                //    across outer `row in 0..O`).
                let mut used_axes = HashSet::new();
                for ix in indices {
                    collect_axes_in_pure_expr(ix, &mut used_axes);
                }
                let mut seen_used_axis = false;
                for &(ax, trips) in enclosing_loops.iter() {
                    if used_axes.contains(&ax) {
                        seen_used_axis = true;
                    } else {
                        let is_known_large = trips.is_some_and(|t| t > 8);
                        let is_non_small = trips.map_or(true, |t| t > 8);
                        if is_known_large || (rank == 1 && is_non_small) || (seen_used_axis && is_non_small) {
                            return false;
                        }
                    }
                }
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                body,
                ..
            } => {
                let saved_env = range_env.clone();
                range_env.record_stmt_defs(stmt);
                enclosing_loops.push((*axis, const_trip_count(start, end, step)));
                let ok = all_loads_compatible(
                    &body.stmts,
                    tid,
                    rank,
                    dtype,
                    tid_extents,
                    enclosing_loops,
                    range_env,
                    let_defs,
                    div_rem_defs,
                );
                enclosing_loops.pop();
                *range_env = saved_env;
                if !ok {
                    return false;
                }
            }
            Stmt::If {
                cond,
                joins,
                then_block,
                else_block,
                ..
            } => {
                let saved_env = range_env.clone();
                refine_env_for_eq_cond(cond, let_defs, range_env);
                let then_ok = all_loads_compatible(
                    &then_block.stmts,
                    tid,
                    rank,
                    dtype,
                    tid_extents,
                    enclosing_loops,
                    range_env,
                    let_defs,
                    div_rem_defs,
                );
                *range_env = saved_env;
                let else_ok = then_ok
                    && all_loads_compatible(
                        &else_block.stmts,
                        tid,
                        rank,
                        dtype,
                        tid_extents,
                        enclosing_loops,
                        range_env,
                        let_defs,
                        div_rem_defs,
                    );
                range_env.record_if_joins(joins);
                if !else_ok {
                    return false;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if !all_loads_compatible(
                    &cond_block.stmts,
                    tid,
                    rank,
                    dtype,
                    tid_extents,
                    enclosing_loops,
                    range_env,
                    let_defs,
                    div_rem_defs,
                ) || !all_loads_compatible(
                    &body.stmts,
                    tid,
                    rank,
                    dtype,
                    tid_extents,
                    enclosing_loops,
                    range_env,
                    let_defs,
                    div_rem_defs,
                ) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Apply a verified [`DeforestCandidate`] to `program`.
fn apply_deforest_candidate(program: &mut LoopProgram, cand: DeforestCandidate) {
    let mut id_gen = IdGen::from_program(&program.body, &program.params, &program.work_domains);
    let mut removed_domains: HashSet<WorkDomainId> = HashSet::new();

    let applied = apply_deforest_in_block(
        &mut program.body,
        &cand,
        &mut id_gen,
        &mut program.work_domains,
        &mut removed_domains,
    );
    debug_assert!(applied, "DeforestCandidate target block must exist");

    program
        .work_domains
        .retain(|wd| !removed_domains.contains(&wd.id));
    rewrite_sym_extents_in_program(program, cand.tensor, &cand.replacement_extents);
}

fn apply_deforest_in_block(
    block: &mut Block,
    cand: &DeforestCandidate,
    id_gen: &mut IdGen,
    work_domains: &mut Vec<crate::WorkDomainRecord>,
    removed_domains: &mut HashSet<WorkDomainId>,
) -> bool {
    if block.scope == cand.block_scope {
        let mut old_stmts = std::mem::take(&mut block.stmts);
        let suffix = old_stmts.split_off(cand.last_consumer_idx + 1);
        let consumers = old_stmts.split_off(cand.prod_idx + 1);
        let prod_entry = old_stmts.pop().expect("verified producer statement");

        // Inline at every `Stmt::Load { tensor: cand.tensor, .. }` in
        // `prod_idx + 1 ..= last_consumer_idx`, including direct top-level `Stmt::Load`s.
        let mut replaced = 0usize;
        let inlined_consumers =
            inline_loads_in_stmts(consumers, cand, id_gen, work_domains, &mut replaced);
        assert_eq!(
            replaced, cand.expected_reads,
            "deforestation of {:?} replaced {} loads, expected {}",
            cand.tensor, replaced, cand.expected_reads
        );

        // Delete producer loop nest and collect its eliminated work domains.
        collect_work_domains_in_stmts(std::slice::from_ref(&prod_entry), removed_domains);

        let mut new_stmts =
            Vec::with_capacity(old_stmts.len() + inlined_consumers.len() + suffix.len());
        new_stmts.extend(old_stmts);
        new_stmts.extend(inlined_consumers);
        new_stmts.extend(suffix);
        block.stmts = new_stmts;
        return true;
    }

    for (_, stmt) in &mut block.stmts {
        match stmt {
            Stmt::For { body, .. } => {
                if apply_deforest_in_block(body, cand, id_gen, work_domains, removed_domains) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if apply_deforest_in_block(then_block, cand, id_gen, work_domains, removed_domains)
                    || apply_deforest_in_block(
                        else_block,
                        cand,
                        id_gen,
                        work_domains,
                        removed_domains,
                    )
                {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if apply_deforest_in_block(cond_block, cand, id_gen, work_domains, removed_domains)
                    || apply_deforest_in_block(body, cand, id_gen, work_domains, removed_domains)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn inline_loads_in_stmts(
    stmts: Vec<(StmtId, Stmt)>,
    cand: &DeforestCandidate,
    id_gen: &mut IdGen,
    work_domains: &mut Vec<crate::WorkDomainRecord>,
    replaced: &mut usize,
) -> Vec<(StmtId, Stmt)> {
    let mut new_stmts = Vec::with_capacity(stmts.len());
    for (sid, mut stmt) in stmts {
        match stmt {
            Stmt::Load {
                scope: load_scope,
                dst,
                tensor,
                indices,
                dtype,
                component: None,
            } if tensor == cand.tensor => {
                *replaced += 1;
                let mut cloner = Cloner::new(id_gen, work_domains);
                for (dim, &prod_ax) in cand.dim_to_prod_axis.iter().enumerate() {
                    cloner.axis_expr_map.insert(prod_ax, indices[dim].clone());
                }
                let cloned_prefix = cloner.clone_stmts(&cand.prod_prefix_stmts, load_scope);
                let cloned_val = cloner.clone_pure(&cand.prod_store_value);
                new_stmts.extend(cloned_prefix);
                let let_sid = id_gen.fresh_stmt();
                new_stmts.push((
                    let_sid,
                    Stmt::Let {
                        dst,
                        dtype,
                        expr: cloned_val,
                    },
                ));
            }
            _ => {
                inline_loads_in_stmt(&mut stmt, cand, id_gen, work_domains, replaced);
                new_stmts.push((sid, stmt));
            }
        }
    }
    new_stmts
}

fn inline_loads_in_block(
    block: &mut Block,
    cand: &DeforestCandidate,
    id_gen: &mut IdGen,
    work_domains: &mut Vec<crate::WorkDomainRecord>,
    replaced: &mut usize,
) {
    let old_stmts = std::mem::take(&mut block.stmts);
    block.stmts = inline_loads_in_stmts(old_stmts, cand, id_gen, work_domains, replaced);
}

fn inline_loads_in_stmt(
    stmt: &mut Stmt,
    cand: &DeforestCandidate,
    id_gen: &mut IdGen,
    work_domains: &mut Vec<crate::WorkDomainRecord>,
    replaced: &mut usize,
) {
    match stmt {
        Stmt::For { body, .. } => inline_loads_in_block(body, cand, id_gen, work_domains, replaced),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            inline_loads_in_block(then_block, cand, id_gen, work_domains, replaced);
            inline_loads_in_block(else_block, cand, id_gen, work_domains, replaced);
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            inline_loads_in_block(cond_block, cand, id_gen, work_domains, replaced);
            inline_loads_in_block(body, cand, id_gen, work_domains, replaced);
        }
        _ => {}
    }
}

pub(crate) fn inline_pure_scratch_producers_with_bounds(
    program: &mut LoopProgram,
    sym_bounds: &SymBoundsMap,
) -> bool {
    let mut changed = false;
    while let Some(cand) = find_deforest_candidate(program, sym_bounds) {
        apply_deforest_candidate(program, cand);
        changed = true;
    }
    changed
}

// ============================================================================
// Pass 2: Consumer-Output Mask Pushdown
// ============================================================================

/// A verified post-mask pushdown candidate: adjacent parallel nests
/// `(stmts[prod_idx], stmts[prod_idx + 1])` inside `block_scope`.
struct MaskPushdownCandidate {
    block_scope: ControlScopeId,
    prod_idx: usize,
    depth: usize,
    prod_axes: Vec<AxisId>,
    mask_axes: Vec<AxisId>,
    /// `true` if `then_block` is the skip arm (overwrites `Y` without reading `Y`);
    /// `false` if `else_block` is the skip arm.
    skip_is_then: bool,
}

fn indices_match_axes(indices: &[PureExpr], axes: &[AxisId]) -> bool {
    indices.len() == axes.len()
        && indices
            .iter()
            .zip(axes.iter())
            .all(|(e, &a)| matches!(e, PureExpr::Axis(ax) if *ax == a))
}

fn block_contains_for(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For { .. } => return true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_contains_for(then_block) || block_contains_for(else_block) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_contains_for(cond_block) || block_contains_for(body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_has_unconditional_store_to(block: &Block, tensor: TensorId, axes: &[AxisId]) -> bool {
    block.stmts.iter().any(|(_, stmt)| {
        matches!(
            stmt,
            Stmt::Store {
                tensor: t,
                indices,
                ..
            } if *t == tensor && indices_match_axes(indices, axes)
        )
    })
}

fn all_accesses_to_tensor_at_axes(
    summary: &AccessSummary,
    tensor: TensorId,
    axes: &[AxisId],
) -> bool {
    summary
        .accesses
        .iter()
        .filter(|a| a.tensor == tensor)
        .all(|a| !a.kind.is_atomic() && a.component.is_none() && indices_match_axes(&a.indices, axes))
}

fn resolve_pure_let<'a>(
    mut expr: &'a PureExpr,
    let_defs: &'a HashMap<ValId, PureExpr>,
    range_env: &RangeEnv,
) -> &'a PureExpr {
    for _ in 0..16 {
        match expr {
            PureExpr::Val(v) => {
                if let Some(next) = let_defs.get(v) {
                    expr = next;
                    continue;
                }
            }
            PureExpr::Cast { arg, to, .. }
                if matches!(to, DType::I32 | DType::U32 | DType::U64)
                    && range_env
                        .eval_pure_range(arg)
                        .is_some_and(|r| r.fits_dtype(*to)) =>
            {
                expr = arg;
                continue;
            }
            _ => {}
        }
        break;
    }
    expr
}

fn resolve_pos_i32_const(
    expr: &PureExpr,
    let_defs: &HashMap<ValId, PureExpr>,
    range_env: &RangeEnv,
) -> Option<i64> {
    match resolve_pure_let(expr, let_defs, range_env) {
        PureExpr::Const(ReferenceScalar::I32(c)) if *c > 0 => Some(i64::from(*c)),
        PureExpr::Const(ReferenceScalar::U32(c)) if *c > 0 && *c <= i32::MAX as u32 => {
            Some(i64::from(*c))
        }
        _ => None,
    }
}

fn refine_env_for_eq_cond(
    cond: &PureExpr,
    let_defs: &HashMap<ValId, PureExpr>,
    range_env: &mut RangeEnv,
) {
    let PureExpr::Binary {
        op: PureBinaryOp::Eq,
        lhs,
        rhs,
        ..
    } = resolve_pure_let(cond, let_defs, range_env)
    else {
        return;
    };
    let const_i64 = |e: &PureExpr| -> Option<i64> {
        match resolve_pure_let(e, let_defs, range_env) {
            PureExpr::Const(ReferenceScalar::I32(c)) => Some(i64::from(*c)),
            PureExpr::Const(ReferenceScalar::U32(c)) => Some(i64::from(*c)),
            _ => None,
        }
    };
    let (expr_side, c) = if let Some(c) = const_i64(rhs) {
        (lhs.as_ref(), c)
    } else if let Some(c) = const_i64(lhs) {
        (rhs.as_ref(), c)
    } else {
        return;
    };
    let Some(sym) = range_env.pure_to_sym(expr_side) else {
        return;
    };
    let s = sym.simplify();
    range_env.sym_bounds.insert(s.clone(), (Some(c), Some(c)));
    match &s {
        SymExpr::Add(a, b) => match (a.as_ref(), b.as_ref()) {
            (base, SymExpr::Const(k)) | (SymExpr::Const(k), base) => {
                if let Some(v) = c.checked_sub(*k) {
                    range_env
                        .sym_bounds
                        .insert(base.simplify(), (Some(v), Some(v)));
                }
            }
            _ => {}
        },
        SymExpr::Sub(base, rhs_sym) => {
            if let SymExpr::Const(k) = rhs_sym.as_ref() {
                if let Some(v) = c.checked_add(*k) {
                    range_env
                        .sym_bounds
                        .insert(base.simplify(), (Some(v), Some(v)));
                }
            }
        }
        _ => {}
    }
}

fn index_proven_in_bounds(
    idx: &PureExpr,
    ext: &SymExpr,
    range_env: &RangeEnv,
    let_defs: &HashMap<ValId, PureExpr>,
    div_rem_defs: &HashMap<ValId, (bool, PureExpr, PureExpr)>,
) -> bool {
    let resolved = resolve_pure_let(idx, let_defs, range_env);

    // 1. Exact unit-step zero-start loop-axis extent match (`0 <= ax < end == ext`).
    if let PureExpr::Axis(ax) = resolved {
        if let Some(end) = range_env.axis_unit_ends.get(ax) {
            if end.simplify() == ext.simplify()
                && range_env
                    .eval_sym_range(end)
                    .is_some_and(|r| r.fits_dtype(DType::I32))
            {
                return true;
            }
        }
    }

    // 2. Unit-step zero-start axis divided by positive constant `d` into
    //    `CeilDiv(end, d)` or `FloorDiv(end + d - 1, d)` (e.g. `k / 32` into `(D + 31) / 32`).
    if let PureExpr::Val(v) = resolved {
        if let Some((false, lhs, rhs)) = div_rem_defs.get(v) {
            if let PureExpr::Axis(ax) = resolve_pure_let(lhs, let_defs, range_env) {
                if let (Some(end), Some(d)) = (
                    range_env.axis_unit_ends.get(ax),
                    resolve_pos_i32_const(rhs, let_defs, range_env),
                ) {
                    if range_env
                        .eval_sym_range(end)
                        .is_some_and(|r| r.fits_dtype(DType::I32))
                    {
                        let ext_s = ext.simplify();
                        let ceil_s = SymExpr::CeilDiv(
                            Box::new(end.clone()),
                            Box::new(SymExpr::Const(d)),
                        )
                        .simplify();
                        let floor_s = SymExpr::FloorDiv(
                            Box::new(SymExpr::Add(
                                Box::new(end.clone()),
                                Box::new(SymExpr::Const(d - 1)),
                            )),
                            Box::new(SymExpr::Const(d)),
                        )
                        .simplify();
                        if ext_s == ceil_s || ext_s == floor_s {
                            return true;
                        }
                    }
                }
            }
        }
    }

    // 3. Static interval proof (`0 <= ir.lo && ir.hi < er.lo`).
    if let (Some(ir), Some(er)) = (
        range_env.eval_pure_range(idx),
        range_env.eval_sym_range(ext),
    ) {
        if ir.lo >= 0 && ir.hi < er.lo {
            return true;
        }
    }

    false
}

/// Returns `true` iff every `Stmt::Load` inside `p_stmt` is statically proven
/// in-bounds (`0 <= idx_d < decl.view.extents[d]` for every dimension `d`),
/// ensuring skipping `p_stmt` on masked-out coordinates cannot suppress an OOB failure.
fn producer_loads_proven_in_bounds(p_stmt: &Stmt, analysis: &ProgramAnalysis<'_>) -> bool {
    let decl_map: HashMap<TensorId, &crate::TensorDecl> = analysis
        .program()
        .tensors
        .iter()
        .map(|d| (d.id, d))
        .collect();
    let mut range_env = analysis.range_env().clone();
    let mut let_defs: HashMap<ValId, PureExpr> = HashMap::new();
    let mut div_rem_defs: HashMap<ValId, (bool, PureExpr, PureExpr)> = HashMap::new();

    fn check_stmt(
        stmt: &Stmt,
        decl_map: &HashMap<TensorId, &crate::TensorDecl>,
        range_env: &mut RangeEnv,
        let_defs: &mut HashMap<ValId, PureExpr>,
        div_rem_defs: &mut HashMap<ValId, (bool, PureExpr, PureExpr)>,
    ) -> bool {
        range_env.record_stmt_defs(stmt);
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                let_defs.insert(*dst, expr.clone());
                true
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                ..
            } => {
                div_rem_defs.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
                true
            }
            Stmt::Load {
                tensor, indices, ..
            } => {
                let Some(decl) = decl_map.get(tensor) else {
                    return false;
                };
                if indices.len() != decl.view.extents.len() {
                    return false;
                }
                indices
                    .iter()
                    .zip(decl.view.extents.iter())
                    .all(|(idx, ext)| {
                        index_proven_in_bounds(idx, ext, range_env, let_defs, div_rem_defs)
                    })
            }
            Stmt::For { body, .. } => body
                .stmts
                .iter()
                .all(|(_, s)| check_stmt(s, decl_map, range_env, let_defs, div_rem_defs)),
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                let saved_env = range_env.clone();
                refine_env_for_eq_cond(cond, let_defs, range_env);
                let then_ok = then_block
                    .stmts
                    .iter()
                    .all(|(_, s)| check_stmt(s, decl_map, range_env, let_defs, div_rem_defs));
                *range_env = saved_env;
                then_ok
                    && else_block
                        .stmts
                        .iter()
                        .all(|(_, s)| check_stmt(s, decl_map, range_env, let_defs, div_rem_defs))
            }
            Stmt::While { .. } => false,
            _ => true,
        }
    }

    check_stmt(
        p_stmt,
        &decl_map,
        &mut range_env,
        &mut let_defs,
        &mut div_rem_defs,
    )
}

fn find_mask_pushdown_candidate(
    program: &LoopProgram,
    sym_bounds: &SymBoundsMap,
) -> Option<MaskPushdownCandidate> {
    let analysis = ProgramAnalysis::new_with_bounds(program, sym_bounds.clone());
    find_mask_pushdown_in_block(&program.body, &analysis)
}

fn find_mask_pushdown_in_block(
    block: &Block,
    analysis: &ProgramAnalysis<'_>,
) -> Option<MaskPushdownCandidate> {
    let alias = analysis.alias_table();

    for i in 0..block.stmts.len().saturating_sub(1) {
        let (p_sid, p_stmt) = &block.stmts[i];
        let (m_sid, m_stmt) = &block.stmts[i + 1];
        if let Some(cand) = try_match_mask_pair(
            block.scope,
            i,
            *p_sid,
            p_stmt,
            *m_sid,
            m_stmt,
            analysis,
            alias,
        ) {
            return Some(cand);
        }
    }

    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For { body, .. } => {
                if let Some(c) = find_mask_pushdown_in_block(body, analysis) {
                    return Some(c);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(c) = find_mask_pushdown_in_block(then_block, analysis) {
                    return Some(c);
                }
                if let Some(c) = find_mask_pushdown_in_block(else_block, analysis) {
                    return Some(c);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if let Some(c) = find_mask_pushdown_in_block(cond_block, analysis) {
                    return Some(c);
                }
                if let Some(c) = find_mask_pushdown_in_block(body, analysis) {
                    return Some(c);
                }
            }
            _ => {}
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn try_match_mask_pair(
    block_scope: ControlScopeId,
    prod_idx: usize,
    p_sid: StmtId,
    p_stmt: &Stmt,
    m_sid: StmtId,
    m_stmt: &Stmt,
    analysis: &ProgramAnalysis<'_>,
    _alias: &AliasTable,
) -> Option<MaskPushdownCandidate> {
    let (p_axes, p_ends, p_body) = peel_parallel_for_nest(p_stmt)?;
    let (m_axes, m_ends, m_body) = peel_parallel_for_nest(m_stmt)?;
    if p_axes.len() != m_axes.len() || p_ends != m_ends {
        return None;
    }
    if p_body.stmts.is_empty() || m_body.stmts.is_empty() {
        return None;
    }

    // 1. Producer `P` must be pure, coordinate-independent, writing only a single
    //    non-aliased tensor `Y[p_0, ..., p_{r-1}]` and not reading `Y`, and must
    //    contain inner loop work (`Stmt::For`) worth skipping on masked-out coordinates.
    if !block_contains_for(p_body) {
        return None;
    }
    let p_summary = analysis.stmt_accesses(p_sid, p_stmt);
    if p_summary.has_any_effect(FORBIDDEN_EFFECTS) {
        return None;
    }
    if p_summary.write_tensors.len() != 1 {
        return None;
    }
    let y = *p_summary.write_tensors.iter().next()?;
    if analysis.has_distinct_alias(y) || p_summary.reads_may_alias(y, analysis) {
        return None;
    }
    if !p_summary
        .accesses
        .iter()
        .filter(|a| a.kind.is_write())
        .all(|a| a.tensor == y && indices_match_axes(&a.indices, &p_axes))
    {
        return None;
    }
    // Every `Stmt::Load` inside `P` must be statically proven in-bounds so skipping
    // `P` on masked-out coordinates cannot suppress an OOB failure.
    if !producer_loads_proven_in_bounds(p_stmt, analysis) {
        return None;
    }

    // 2. Mask `M` must be pure, writing only `Y`, with a prefix independent of `Y`
    //    followed by a single `Stmt::If` (no joins) whose one arm unconditionally
    //    overwrites `Y[m_0..m_{r-1}]` without reading `Y`.
    let m_summary = analysis.stmt_accesses(m_sid, m_stmt);
    if m_summary.has_any_effect(FORBIDDEN_EFFECTS) {
        return None;
    }
    if m_summary.write_tensors.len() != 1 || !m_summary.write_tensors.contains(&y) {
        return None;
    }

    let (_, Stmt::If {
        then_block,
        else_block,
        joins,
        ..
    }) = m_body.stmts.last()?
    else {
        return None;
    };
    if !joins.is_empty()
        || !then_block.yields.is_empty()
        || !else_block.yields.is_empty()
        || !then_block.local_scratches.is_empty()
        || !else_block.local_scratches.is_empty()
    {
        return None;
    }

    // Prefix before the `Stmt::If` must have no writes and must not read `Y`.
    for &(psid, ref pstmt) in &m_body.stmts[..m_body.stmts.len() - 1] {
        let pacc = analysis.stmt_accesses(psid, pstmt);
        if pacc.has_write() || pacc.reads_may_alias(y, analysis) {
            return None;
        }
    }

    let then_acc = analysis.block_accesses(then_block);
    let else_acc = analysis.block_accesses(else_block);

    let then_is_skip = !block_contains_for(then_block)
        && !then_acc.reads_may_alias(y, analysis)
        && then_acc.write_tensors.len() == 1
        && then_acc.write_tensors.contains(&y)
        && all_accesses_to_tensor_at_axes(&then_acc, y, &m_axes)
        && block_has_unconditional_store_to(then_block, y, &m_axes);

    let else_is_skip = !block_contains_for(else_block)
        && !else_acc.reads_may_alias(y, analysis)
        && else_acc.write_tensors.len() == 1
        && else_acc.write_tensors.contains(&y)
        && all_accesses_to_tensor_at_axes(&else_acc, y, &m_axes)
        && block_has_unconditional_store_to(else_block, y, &m_axes);

    let skip_is_then = if then_is_skip && all_accesses_to_tensor_at_axes(&else_acc, y, &m_axes) {
        true
    } else if else_is_skip && all_accesses_to_tensor_at_axes(&then_acc, y, &m_axes) {
        false
    } else {
        return None;
    };

    Some(MaskPushdownCandidate {
        block_scope,
        prod_idx,
        depth: p_axes.len(),
        prod_axes: p_axes,
        mask_axes: m_axes,
        skip_is_then,
    })
}

fn apply_mask_pushdown_candidate(program: &mut LoopProgram, cand: MaskPushdownCandidate) {
    let mut id_gen = IdGen::from_program(&program.body, &program.params, &program.work_domains);
    let mut removed_domains: HashSet<WorkDomainId> = HashSet::new();

    let applied = apply_mask_pushdown_in_block(
        &mut program.body,
        &cand,
        &mut id_gen,
        &mut program.work_domains,
        &mut removed_domains,
    );
    debug_assert!(applied, "MaskPushdownCandidate target block must exist");

    program
        .work_domains
        .retain(|wd| !removed_domains.contains(&wd.id));
}

fn apply_mask_pushdown_in_block(
    block: &mut Block,
    cand: &MaskPushdownCandidate,
    id_gen: &mut IdGen,
    work_domains: &mut Vec<crate::WorkDomainRecord>,
    removed_domains: &mut HashSet<WorkDomainId>,
) -> bool {
    if block.scope == cand.block_scope {
        // Remove mask nest `M` and collect its work domains.
        let mask_entry = block.stmts.remove(cand.prod_idx + 1);
        collect_work_domains_in_stmts(std::slice::from_ref(&mask_entry), removed_domains);

        // Extract `M`'s innermost body.
        let (_, _, m_body) =
            peel_parallel_for_nest(&mask_entry.1).expect("verified mask nest");
        let m_prefix = &m_body.stmts[..m_body.stmts.len() - 1];
        let (_, Stmt::If {
            cond: m_cond,
            then_block: m_then,
            else_block: m_else,
            ..
        }) = m_body.stmts.last().expect("verified mask If")
        else {
            unreachable!();
        };

        // Navigate into `P`'s innermost body.
        let p_body = innermost_for_body_mut(&mut block.stmts[cand.prod_idx].1, cand.depth);
        let p_scope = p_body.scope;
        let mut p_orig_stmts = std::mem::take(&mut p_body.stmts);

        // Clone `M`'s prefix and condition remapping `mask_axes -> prod_axes`.
        let mut cloner = Cloner::new(id_gen, work_domains);
        for (&m_ax, &p_ax) in cand.mask_axes.iter().zip(cand.prod_axes.iter()) {
            cloner.axis_map.insert(m_ax, p_ax);
        }
        let cloned_prefix = cloner.clone_stmts(m_prefix, p_scope);
        let cloned_cond = cloner.clone_pure(m_cond);

        let then_scope = cloner.id_gen.fresh_scope();
        let then_dom = cloner
            .id_gen
            .fresh_domain(cloner.work_domains, WorkDomainKind::StraightLine, true);
        let else_scope = cloner.id_gen.fresh_scope();
        let else_dom = cloner
            .id_gen
            .fresh_domain(cloner.work_domains, WorkDomainKind::StraightLine, true);

        let saved_vals = cloner.val_map.clone();
        let (then_stmts, else_stmts) = if cand.skip_is_then {
            let skip_stmts = cloner.clone_stmts(&m_then.stmts, then_scope);
            cloner.val_map = saved_vals;
            rescope_direct_stmts(&mut p_orig_stmts, else_scope);
            let keep_post = cloner.clone_stmts(&m_else.stmts, else_scope);
            p_orig_stmts.extend(keep_post);
            (skip_stmts, p_orig_stmts)
        } else {
            rescope_direct_stmts(&mut p_orig_stmts, then_scope);
            let keep_post = cloner.clone_stmts(&m_then.stmts, then_scope);
            p_orig_stmts.extend(keep_post);
            cloner.val_map = saved_vals;
            let skip_stmts = cloner.clone_stmts(&m_else.stmts, else_scope);
            (p_orig_stmts, skip_stmts)
        };

        let if_sid = cloner.id_gen.fresh_stmt();
        let new_if = Stmt::If {
            cond: cloned_cond,
            then_block: Block {
                scope: then_scope,
                domain: then_dom,
                params: Vec::new(),
                stmts: then_stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            else_block: Block {
                scope: else_scope,
                domain: else_dom,
                params: Vec::new(),
                stmts: else_stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            joins: Vec::new(),
        };

        let mut new_body_stmts = Vec::with_capacity(cloned_prefix.len() + 1);
        new_body_stmts.extend(cloned_prefix);
        new_body_stmts.push((if_sid, new_if));
        p_body.stmts = new_body_stmts;
        return true;
    }

    for (_, stmt) in &mut block.stmts {
        match stmt {
            Stmt::For { body, .. } => {
                if apply_mask_pushdown_in_block(body, cand, id_gen, work_domains, removed_domains)
                {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if apply_mask_pushdown_in_block(
                    then_block,
                    cand,
                    id_gen,
                    work_domains,
                    removed_domains,
                ) || apply_mask_pushdown_in_block(
                    else_block,
                    cand,
                    id_gen,
                    work_domains,
                    removed_domains,
                ) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if apply_mask_pushdown_in_block(
                    cond_block,
                    cand,
                    id_gen,
                    work_domains,
                    removed_domains,
                ) || apply_mask_pushdown_in_block(
                    body,
                    cand,
                    id_gen,
                    work_domains,
                    removed_domains,
                ) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Pass 2 entry point: repeatedly fuse adjacent post-mask parallel nests into
/// their coordinate-independent parallel producers until fixed point.
#[cfg(test)]
pub(crate) fn push_post_mask_into_producer(program: &mut LoopProgram) -> bool {
    push_post_mask_into_producer_with_bounds(program, &SymBoundsMap::new())
}

pub(crate) fn push_post_mask_into_producer_with_bounds(
    program: &mut LoopProgram,
    sym_bounds: &SymBoundsMap,
) -> bool {
    let mut changed = false;
    while let Some(cand) = find_mask_pushdown_candidate(program, sym_bounds) {
        apply_mask_pushdown_candidate(program, cand);
        changed = true;
    }
    changed
}

// ============================================================================
// Unit & Negative Soundness Witness Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AdmitContract, PhysicalView, PureBinaryOp, StorageAccess, StorageId, TensorDecl, ValId,
        WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;

    fn dense_decl(id: u32, storage: u32, role: TensorRole, extents: Vec<SymExpr>) -> TensorDecl {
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
                storage: StorageId(storage),
                repr: registry::dense(DType::F32),
                decoded_dtype: DType::F32,
                extents,
                strides,
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: if role == TensorRole::Input {
                    StorageAccess::DeviceRead
                } else {
                    StorageAccess::DeviceReadWrite
                },
                slab: None,
            },
            role,
        }
    }

    fn wd(id: u32, kind: WorkDomainKind, effect: bool) -> WorkDomainRecord {
        WorkDomainRecord {
            id: WorkDomainId(id),
            kind,
            has_observable_side_effect: effect,
            status: WorkDomainStatus::Unassigned,
        }
    }

    /// Build a minimal program:
    ///   parallel for i in 0..4: parallel for j in 0..4:
    ///       [optional extra_prod_stmt]
    ///       scratch[i, j] = input[i, j] + 1.0
    ///   [optional intervening_stmt]
    ///   parallel for i in 0..4: parallel for j in 0..4:
    ///       out[i, j] = scratch[i, j] * 2.0
    fn build_producer_consumer_program(
        extra_prod_stmt: Option<Stmt>,
        intervening_stmt: Option<Stmt>,
        alias_input_storage: Option<u32>,
    ) -> LoopProgram {
        let mut tensors = vec![
            dense_decl(0, 10, TensorRole::Input, vec![SymExpr::Const(4), SymExpr::Const(4)]),
            dense_decl(1, 20, TensorRole::Scratch, vec![SymExpr::Const(4), SymExpr::Const(4)]),
            dense_decl(2, 30, TensorRole::Output, vec![SymExpr::Const(4), SymExpr::Const(4)]),
        ];
        if let Some(st) = alias_input_storage {
            tensors.push(dense_decl(
                3,
                st,
                TensorRole::InOut,
                vec![SymExpr::Const(4), SymExpr::Const(4)],
            ));
        }

        let mut prod_inner_stmts = Vec::new();
        if let Some(extra) = extra_prod_stmt {
            prod_inner_stmts.push((StmtId(50), extra));
        }
        prod_inner_stmts.push((
            StmtId(10),
            Stmt::Load {
                scope: ControlScopeId(2),
                dst: ValId(10),
                tensor: TensorId(0),
                indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                dtype: DType::F32,
                component: None,
            },
        ));
        prod_inner_stmts.push((
            StmtId(11),
            Stmt::Store {
                scope: ControlScopeId(2),
                tensor: TensorId(1),
                indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                value: PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Val(ValId(10))),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                    dtype: DType::F32,
                },
            },
        ));

        let prod_nest = (
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(4),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![(
                        StmtId(2),
                        Stmt::For {
                            domain: WorkDomainId(2),
                            axis: AxisId(1),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(4),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                scope: ControlScopeId(2),
                                domain: WorkDomainId(2),
                                params: vec![],
                                stmts: prod_inner_stmts,
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );

        let cons_nest = (
            StmtId(3),
            Stmt::For {
                domain: WorkDomainId(3),
                axis: AxisId(2),
                start: SymExpr::Const(0),
                end: SymExpr::Const(4),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(3),
                    domain: WorkDomainId(3),
                    params: vec![],
                    stmts: vec![(
                        StmtId(4),
                        Stmt::For {
                            domain: WorkDomainId(4),
                            axis: AxisId(3),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(4),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                scope: ControlScopeId(4),
                                domain: WorkDomainId(4),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(20),
                                        Stmt::Load {
                                            scope: ControlScopeId(4),
                                            dst: ValId(20),
                                            tensor: TensorId(1),
                                            indices: vec![
                                                PureExpr::Axis(AxisId(2)),
                                                PureExpr::Axis(AxisId(3)),
                                            ],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(21),
                                        Stmt::Store {
                                            scope: ControlScopeId(4),
                                            tensor: TensorId(2),
                                            indices: vec![
                                                PureExpr::Axis(AxisId(2)),
                                                PureExpr::Axis(AxisId(3)),
                                            ],
                                            value: PureExpr::Binary {
                                                op: PureBinaryOp::Mul,
                                                lhs: Box::new(PureExpr::Val(ValId(20))),
                                                rhs: Box::new(PureExpr::Const(
                                                    ReferenceScalar::F32(2.0f32.to_bits()),
                                                )),
                                                dtype: DType::F32,
                                            },
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );

        let mut root_stmts = vec![prod_nest];
        if let Some(mid) = intervening_stmt {
            root_stmts.push((StmtId(60), mid));
        }
        root_stmts.push(cons_nest);

        LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors,
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: root_stmts,
                yields: vec![RegionValue::Tensor(TensorId(2))],
                local_scratches: vec![TensorId(1)],
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![
                wd(0, WorkDomainKind::StraightLine, true),
                wd(1, WorkDomainKind::Parallel, true),
                wd(2, WorkDomainKind::Parallel, true),
                wd(3, WorkDomainKind::Parallel, true),
                wd(4, WorkDomainKind::Parallel, true),
            ],
        }
    }

    #[test]
    fn deforests_pure_scratch_producer_and_eliminates_buffer() {
        let mut prog = build_producer_consumer_program(None, None, None);
        let mut scopes = HashMap::from([(TensorId(1), ControlScopeId(0))]);
        assert!(optimize_deforestation(&mut prog, &mut scopes, &SymBoundsMap::new()));
        assert!(
            prog.tensors.iter().all(|d| d.role != TensorRole::Scratch),
            "scratch tensor must be completely eliminated"
        );
        assert_eq!(prog.body.stmts.len(), 1, "producer nest must be deleted");
    }

    #[test]
    fn negative_witness_aliased_read_storage_mutated_between_producer_and_consumer() {
        // TensorId(3) aliases TensorId(0)'s storage (StorageId(10)) and is written
        // between producer and consumer -> MUST NOT deforest.
        let clobber = Stmt::Store {
            scope: ControlScopeId(0),
            tensor: TensorId(3),
            indices: vec![
                PureExpr::Const(ReferenceScalar::I32(0)),
                PureExpr::Const(ReferenceScalar::I32(0)),
            ],
            value: PureExpr::Const(ReferenceScalar::F32(99.0f32.to_bits())),
        };
        let mut prog = build_producer_consumer_program(None, Some(clobber), Some(10));
        let mut scopes = HashMap::from([(TensorId(1), ControlScopeId(0))]);
        assert!(
            !optimize_deforestation(&mut prog, &mut scopes, &SymBoundsMap::new()),
            "must NOT deforest when aliased read storage is mutated between producer and consumer"
        );
        assert!(prog.tensors.iter().any(|d| d.role == TensorRole::Scratch));
    }

    #[test]
    fn negative_witness_check_inside_producer_forbids_deforestation() {
        let check = Stmt::Check {
            cond: PureExpr::Const(ReferenceScalar::Bool(true)),
            code: 7,
        };
        let mut prog = build_producer_consumer_program(Some(check), None, None);
        let mut scopes = HashMap::from([(TensorId(1), ControlScopeId(0))]);
        assert!(
            !optimize_deforestation(&mut prog, &mut scopes, &SymBoundsMap::new()),
            "must NOT deforest producer containing Stmt::Check (MAY_FAIL)"
        );
    }

    #[test]
    fn negative_witness_mask_reading_output_forbids_pushdown() {
        // Producer writes Y[i] = X[i] + 1.0.
        // Post-pass reads Y[i] in its condition: `if Y[i] < 0.0 { Y[i] = -inf }`.
        // Because the condition depends on Y[i], pushdown MUST NOT fire.
        let prod = (
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(8),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![
                        (
                            StmtId(10),
                            Stmt::Load {
                                scope: ControlScopeId(1),
                                dst: ValId(10),
                                tensor: TensorId(0),
                                indices: vec![PureExpr::Axis(AxisId(0))],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            StmtId(11),
                            Stmt::Store {
                                scope: ControlScopeId(1),
                                tensor: TensorId(1),
                                indices: vec![PureExpr::Axis(AxisId(0))],
                                value: PureExpr::Val(ValId(10)),
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );
        let mask = (
            StmtId(2),
            Stmt::For {
                domain: WorkDomainId(2),
                axis: AxisId(1),
                start: SymExpr::Const(0),
                end: SymExpr::Const(8),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(2),
                    domain: WorkDomainId(2),
                    params: vec![],
                    stmts: vec![
                        (
                            StmtId(20),
                            Stmt::Load {
                                scope: ControlScopeId(2),
                                dst: ValId(20),
                                tensor: TensorId(1), // reads Y!
                                indices: vec![PureExpr::Axis(AxisId(1))],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            StmtId(21),
                            Stmt::If {
                                cond: PureExpr::Binary {
                                    op: PureBinaryOp::Lt,
                                    lhs: Box::new(PureExpr::Val(ValId(20))),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                                        0.0f32.to_bits(),
                                    ))),
                                    dtype: DType::Bool,
                                },
                                then_block: Block {
                                    scope: ControlScopeId(3),
                                    domain: WorkDomainId(3),
                                    params: vec![],
                                    stmts: vec![(
                                        StmtId(22),
                                        Stmt::Store {
                                            scope: ControlScopeId(3),
                                            tensor: TensorId(1),
                                            indices: vec![PureExpr::Axis(AxisId(1))],
                                            value: PureExpr::Const(ReferenceScalar::F32(
                                                f32::NEG_INFINITY.to_bits(),
                                            )),
                                        },
                                    )],
                                    yields: vec![],
                                    local_scratches: vec![],
                                },
                                else_block: Block {
                                    scope: ControlScopeId(4),
                                    domain: WorkDomainId(4),
                                    params: vec![],
                                    stmts: vec![],
                                    yields: vec![],
                                    local_scratches: vec![],
                                },
                                joins: vec![],
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );

        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                dense_decl(0, 10, TensorRole::Input, vec![SymExpr::Const(8)]),
                dense_decl(1, 20, TensorRole::Output, vec![SymExpr::Const(8)]),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![prod, mask],
                yields: vec![RegionValue::Tensor(TensorId(1))],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![
                wd(0, WorkDomainKind::StraightLine, true),
                wd(1, WorkDomainKind::Parallel, true),
                wd(2, WorkDomainKind::Parallel, true),
                wd(3, WorkDomainKind::StraightLine, true),
                wd(4, WorkDomainKind::StraightLine, false),
            ],
        };

        assert!(
            !push_post_mask_into_producer(&mut prog),
            "must NOT push down mask whose predicate reads producer output Y"
        );
        assert_eq!(prog.body.stmts.len(), 2);
    }

    #[test]
    fn deforest_inlines_direct_top_level_load_without_surviving_reads() {
        // madhg2 #1a: `parallel i in 0..65: tmp[i] = 7.0; v = tmp[0]; return v`
        // Must replace the direct top-level `Stmt::Load` with `Stmt::Let { expr: 7.0 }`
        // and leave ZERO remaining loads of `tmp` (matching interpreter oracle).
        let prod = (
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(65),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![(
                        StmtId(10),
                        Stmt::Store {
                            scope: ControlScopeId(1),
                            tensor: TensorId(0),
                            indices: vec![PureExpr::Axis(AxisId(0))],
                            value: PureExpr::Const(ReferenceScalar::F32(7.0f32.to_bits())),
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );
        let top_load = (
            StmtId(2),
            Stmt::Load {
                scope: ControlScopeId(0),
                dst: ValId(1),
                tensor: TensorId(0),
                indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                dtype: DType::F32,
                component: None,
            },
        );
        let ret = (
            StmtId(3),
            Stmt::Return {
                value: RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::F32),
            },
        );
        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![dense_decl(
                0,
                10,
                TensorRole::Scratch,
                vec![SymExpr::Const(65)],
            )],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![prod, top_load, ret],
                yields: vec![],
                local_scratches: vec![TensorId(0)],
            },
            result: RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::F32),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![
                wd(0, WorkDomainKind::StraightLine, true),
                wd(1, WorkDomainKind::Parallel, true),
            ],
        };
        let mut scopes: HashMap<TensorId, ControlScopeId> =
            [(TensorId(0), ControlScopeId(0))].into_iter().collect();

        let before = crate::interp::eval_program(&prog, &[]);
        assert!(optimize_deforestation(
            &mut prog,
            &mut scopes,
            &SymBoundsMap::new()
        ));
        let analysis = ProgramAnalysis::new(&prog);
        assert!(
            !analysis.body_accesses().read_tensors.contains(&TensorId(0)),
            "madhg2 #1a: direct top-level Load of tmp must be substituted before producer deletion"
        );
        assert!(
            prog.tensors.is_empty(),
            "dead scratch tmp must be compacted away after inlining its only top-level Load"
        );
        let after = crate::interp::eval_program(&prog, &[]);
        assert_eq!(before.result, after.result);
    }

    #[test]
    fn deforest_rejects_repack_consumer() {
        // madhg2 #1b: `Stmt::Repack { src: tmp, .. }` counts as an `AccessKind::Read`
        // in `ProgramAnalysis`, so deforestation MUST reject `tmp` and preserve the producer.
        let prod = (
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(65),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![(
                        StmtId(10),
                        Stmt::Store {
                            scope: ControlScopeId(1),
                            tensor: TensorId(0),
                            indices: vec![PureExpr::Axis(AxisId(0))],
                            value: PureExpr::Const(ReferenceScalar::F32(7.0f32.to_bits())),
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );
        let repack = (
            StmtId(2),
            Stmt::Repack {
                scope: ControlScopeId(0),
                op: crate::RepackOp::Identity(registry::dense(DType::F32)),
                src: TensorId(0),
                dst: TensorId(1),
                src_batch_indices: vec![],
                src_byte_offset: None,
                dst_batch_indices: vec![],
                row_unit: None,
                k_unit: PureExpr::Const(ReferenceScalar::I32(0)),
            },
        );
        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                dense_decl(0, 10, TensorRole::Scratch, vec![SymExpr::Const(65)]),
                dense_decl(1, 20, TensorRole::Output, vec![SymExpr::Const(65)]),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![prod, repack],
                yields: vec![RegionValue::Tensor(TensorId(1))],
                local_scratches: vec![TensorId(0)],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![
                wd(0, WorkDomainKind::StraightLine, true),
                wd(1, WorkDomainKind::Parallel, true),
            ],
        };
        let mut scopes: HashMap<TensorId, ControlScopeId> =
            [(TensorId(0), ControlScopeId(0))].into_iter().collect();

        assert!(
            !optimize_deforestation(&mut prog, &mut scopes, &SymBoundsMap::new()),
            "madhg2 #1b: deforestation must reject scratch tensor read by Stmt::Repack"
        );
        assert_eq!(prog.body.stmts.len(), 2);
    }

    #[test]
    fn mask_pushdown_rejects_oob_producer_load() {
        // madhg2 #2: `parallel for i in 0..2: for k in 0..1: y[i] = x[i]` where `x` has
        // extent 1, followed by mask overwriting `y[1]`. Pushing the producer into the
        // keep-arm would skip `x[1]` and suppress the OOB failure; MUST reject!
        let prod = (
            StmtId(1),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(2),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![(
                        StmtId(10),
                        Stmt::For {
                            domain: WorkDomainId(5),
                            axis: AxisId(2),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(1),
                            step: SymExpr::Const(1),
                            parallel: false,
                            carries: vec![],
                            body: Block {
                                scope: ControlScopeId(5),
                                domain: WorkDomainId(5),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(11),
                                        Stmt::Load {
                                            scope: ControlScopeId(5),
                                            dst: ValId(10),
                                            tensor: TensorId(0), // extent 1, indexed by i in 0..2!
                                            indices: vec![PureExpr::Axis(AxisId(0))],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    ),
                                    (
                                        StmtId(12),
                                        Stmt::Store {
                                            scope: ControlScopeId(5),
                                            tensor: TensorId(1),
                                            indices: vec![PureExpr::Axis(AxisId(0))],
                                            value: PureExpr::Val(ValId(10)),
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );
        let mask = (
            StmtId(2),
            Stmt::For {
                domain: WorkDomainId(2),
                axis: AxisId(1),
                start: SymExpr::Const(0),
                end: SymExpr::Const(2),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(2),
                    domain: WorkDomainId(2),
                    params: vec![],
                    stmts: vec![(
                        StmtId(21),
                        Stmt::If {
                            cond: PureExpr::Binary {
                                op: PureBinaryOp::Eq,
                                lhs: Box::new(PureExpr::Axis(AxisId(1))),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                dtype: DType::Bool,
                            },
                            then_block: Block {
                                scope: ControlScopeId(3),
                                domain: WorkDomainId(3),
                                params: vec![],
                                stmts: vec![(
                                    StmtId(22),
                                    Stmt::Store {
                                        scope: ControlScopeId(3),
                                        tensor: TensorId(1),
                                        indices: vec![PureExpr::Axis(AxisId(1))],
                                        value: PureExpr::Const(ReferenceScalar::F32(
                                            f32::NEG_INFINITY.to_bits(),
                                        )),
                                    },
                                )],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            else_block: Block {
                                scope: ControlScopeId(4),
                                domain: WorkDomainId(4),
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            joins: vec![],
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );
        let mut prog = LoopProgram {
            source_hash: 0,
            params: vec![],
            tensors: vec![
                dense_decl(0, 10, TensorRole::Input, vec![SymExpr::Const(1)]),
                dense_decl(1, 20, TensorRole::Output, vec![SymExpr::Const(2)]),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![prod, mask],
                yields: vec![RegionValue::Tensor(TensorId(1))],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![
                wd(0, WorkDomainKind::StraightLine, true),
                wd(1, WorkDomainKind::Parallel, true),
                wd(2, WorkDomainKind::Parallel, true),
                wd(3, WorkDomainKind::StraightLine, true),
                wd(4, WorkDomainKind::StraightLine, false),
                wd(5, WorkDomainKind::StraightLine, true),
            ],
        };

        assert!(
            !push_post_mask_into_producer(&mut prog),
            "madhg2 #2: mask pushdown must reject producer with OOB load x[i] (extent 1, i in 0..2)"
        );
        assert_eq!(prog.body.stmts.len(), 2);
    }

    #[test]
    fn dead_scratch_store_loop_eliminated_and_conditional_overwrite_deforested() {
        let src = r#"
fn certify_like(
    view: &tensor[1, 128] f32,
    floor: &tensor[1] f32,
    threshold: &mut tensor[1] f32,
):
    let mut kept = tensor[1, 128] f32
    for row in 0..1:
        let mut lowest = tensor[128] f32
        for token in 0..128:
            let v = view[row, token]
            lowest[token] = -1.0e30
            if v > 0.0:
                lowest[token] = v
        threshold[row] = max(floor[row], reduce(lowest, 0, max))
        for token in 0..128:
            let v = view[row, token]
            kept[row, token] = -1.0e30
            if v >= threshold[row]:
                kept[row, token] = v
"#;
        let checked = seismic_lang::checked::check_source(seismic_lang::checked::SourceSet::new(
            vec![seismic_lang::checked::SourceFile {
                path: "certify_like.seismic".into(),
                text: src.into(),
            }],
        ))
        .expect("check certify_like");
        let entry = checked
            .entry(
                checked.entry_named("certify_like").expect("entry"),
                &seismic_lang::entry::ElementBindings::new(),
            )
            .expect("instantiate certify_like");
        let prog = crate::lift_entry(&entry, crate::AdmitContract::Standard);
        let scratch_count = prog
            .tensors
            .iter()
            .filter(|t| t.role == TensorRole::Scratch)
            .count();
        assert_eq!(
            scratch_count, 0,
            "both dead write-only `kept` and deforested `lowest` scratches must be eliminated, got {:?}",
            prog.tensors
        );
    }

    #[test]
    fn fold_conditional_overwrite_rejects_aliasing_load_and_return_escape() {
        use crate::{PhysicalView, StorageAccess, TensorDecl};
        let f32_repr = registry::representation("f32").expect("f32 repr");
        let mk_decl = |id: u32, storage: u32, role: TensorRole| TensorDecl {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(storage),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                access: StorageAccess::DeviceReadWrite,
                generation: 0,
                slab: None,
            },
        };
        let idx0 = vec![PureExpr::Const(ReferenceScalar::I32(0))];

        // Case 1: intervening load from a distinct TensorId aliasing the SAME StorageId(0).
        let mut alias_prog = LoopProgram {
            source_hash: 0x1311,
            params: vec![RegionParam::Scalar(ValId(0), DType::Bool)],
            tensors: vec![
                mk_decl(0, 0, TensorRole::Scratch),
                mk_decl(1, 0, TensorRole::Input), // aliases StorageId(0)!
                mk_decl(2, 2, TensorRole::Output),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(0),
                            indices: idx0.clone(),
                            value: PureExpr::Const(ReferenceScalar::F32(1.0_f32.to_bits())),
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: ValId(1),
                            tensor: TensorId(1),
                            indices: idx0.clone(),
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::If {
                            cond: PureExpr::Val(ValId(0)),
                            then_block: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![(
                                    StmtId(3),
                                    Stmt::Store {
                                        scope: ControlScopeId(1),
                                        tensor: TensorId(0),
                                        indices: idx0.clone(),
                                        value: PureExpr::Const(ReferenceScalar::F32(2.0_f32.to_bits())),
                                    },
                                )],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            else_block: Block {
                                scope: ControlScopeId(2),
                                domain: WorkDomainId(2),
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            joins: vec![],
                        },
                    ),
                    (
                        StmtId(4),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(2),
                            indices: idx0.clone(),
                            value: PureExpr::Val(ValId(1)),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            work_domains: vec![],
            admit: crate::AdmitContract::Standard,
        };
        assert!(
            !fold_conditional_overwrite_stores(&mut alias_prog),
            "mgxxdf #4: must NOT sink default store across load from aliasing TensorId"
        );

        // Case 2: `then_block` contains an early `Stmt::Return`.
        let mut return_prog = LoopProgram {
            source_hash: 0x1312,
            params: vec![RegionParam::Scalar(ValId(0), DType::Bool)],
            tensors: vec![
                mk_decl(0, 0, TensorRole::Scratch),
                mk_decl(2, 2, TensorRole::Output),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(0),
                            indices: idx0.clone(),
                            value: PureExpr::Const(ReferenceScalar::F32(1.0_f32.to_bits())),
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::If {
                            cond: PureExpr::Val(ValId(0)),
                            then_block: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![
                                    (
                                        StmtId(2),
                                        Stmt::Return {
                                            value: RegionValue::Tensor(TensorId(2)),
                                        },
                                    ),
                                    (
                                        StmtId(3),
                                        Stmt::Store {
                                            scope: ControlScopeId(1),
                                            tensor: TensorId(0),
                                            indices: idx0.clone(),
                                            value: PureExpr::Const(ReferenceScalar::F32(2.0_f32.to_bits())),
                                        },
                                    ),
                                ],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            else_block: Block {
                                scope: ControlScopeId(2),
                                domain: WorkDomainId(2),
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                            joins: vec![],
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            work_domains: vec![],
            admit: crate::AdmitContract::Standard,
        };
        assert!(
            !fold_conditional_overwrite_stores(&mut return_prog),
            "mgxxdf #4: must NOT sink default store across Stmt::Return in then_block"
        );
    }

    #[test]
    fn eliminate_dead_scratch_stores_preserves_divrem_and_oob_load() {
        use crate::{PhysicalView, StorageAccess, TensorDecl};
        let f32_repr = registry::representation("f32").expect("f32 repr");
        let i32_repr = registry::representation("i32").expect("i32 repr");
        let mk_decl = |id: u32, role: TensorRole, repr, dt: DType, ext: i64| TensorDecl {
            id: TensorId(id),
            role,
            view: PhysicalView {
                storage: StorageId(id),
                repr,
                decoded_dtype: dt,
                extents: vec![SymExpr::Const(ext)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                access: StorageAccess::DeviceReadWrite,
                generation: 0,
                slab: None,
            },
        };

        // Case 1: Dead scratch store inside a loop with `Stmt::DivRem` (may trap on div-by-0).
        let mut div_prog = LoopProgram {
            source_hash: 0x1313,
            params: vec![RegionParam::Scalar(ValId(0), DType::I32)],
            tensors: vec![
                mk_decl(0, TensorRole::Scratch, i32_repr, DType::I32, 2),
                mk_decl(1, TensorRole::Output, f32_repr, DType::F32, 1),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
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
                                        lhs: PureExpr::Const(ReferenceScalar::I32(10)),
                                        rhs: PureExpr::Val(ValId(0)),
                                        dtype: DType::I32,
                                    },
                                ),
                                (
                                    StmtId(2),
                                    Stmt::Store {
                                        scope: ControlScopeId(1),
                                        tensor: TensorId(0),
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        value: PureExpr::Val(ValId(1)),
                                    },
                                ),
                            ],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            work_domains: vec![],
            admit: crate::AdmitContract::Standard,
        };
        let _ = eliminate_dead_scratch_stores(&mut div_prog, &SymBoundsMap::new());
        assert_eq!(
            div_prog.body.stmts.len(),
            1,
            "mgxxdf #4: loop containing potentially trapping DivRem must NOT be deleted"
        );

        // Case 2: Dead scratch store `dead[i] = x[i]` for `i in 0..2` when `x` has extent `1` (OOB!).
        let mut oob_prog = LoopProgram {
            source_hash: 0x1314,
            params: vec![],
            tensors: vec![
                mk_decl(0, TensorRole::Scratch, f32_repr, DType::F32, 2),
                mk_decl(1, TensorRole::Input, f32_repr, DType::F32, 1), // extent 1 < loop end 2!
                mk_decl(2, TensorRole::Output, f32_repr, DType::F32, 1),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![
                                (
                                    StmtId(1),
                                    Stmt::Load {
                                        scope: ControlScopeId(1),
                                        dst: ValId(1),
                                        tensor: TensorId(1),
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        dtype: DType::F32,
                                        component: None,
                                    },
                                ),
                                (
                                    StmtId(2),
                                    Stmt::Store {
                                        scope: ControlScopeId(1),
                                        tensor: TensorId(0),
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        value: PureExpr::Val(ValId(1)),
                                    },
                                ),
                            ],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            work_domains: vec![],
            admit: crate::AdmitContract::Standard,
        };
        let _ = eliminate_dead_scratch_stores(&mut oob_prog, &SymBoundsMap::new());
        assert_eq!(
            oob_prog.body.stmts.len(),
            1,
            "mgxxdf #4: loop containing OOB Stmt::Load x[i] (0..2 on extent 1) must NOT be deleted"
        );
    }

    #[test]
    fn mcsgv5_5_deforest_and_dead_store_preserve_oob_traps() {
        use seismic_lang::registry;

        let f32_repr = registry::dense(DType::F32);
        let i32_repr = registry::dense(DType::I32);
        let mk_decl = |id: u32, role: TensorRole, repr: seismic_lang::ids::RepresentationId, dt: DType, ext: i64| {
            TensorDecl {
                id: TensorId(id),
                role,
                view: PhysicalView {
                    storage: StorageId(id),
                    repr,
                    decoded_dtype: dt,
                    extents: vec![SymExpr::Const(ext)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    access: StorageAccess::DeviceReadWrite,
                    generation: 0,
                    slab: None,
                },
            }
        };

        // 1. Consumer OOB load: `T[128]` produced by `for i in 0..128 { T[i] = i }`,
        //    consumed by `out[0] = T[128]` -> MUST NOT deforest into `out[0] = 128`!
        let mut oob_load_prog = LoopProgram {
            source_hash: 0x5501,
            params: vec![],
            tensors: vec![
                mk_decl(0, TensorRole::Scratch, i32_repr, DType::I32, 128),
                mk_decl(1, TensorRole::Output, i32_repr, DType::I32, 1),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::For {
                            domain: WorkDomainId(1),
                            axis: AxisId(0),
                            start: SymExpr::Const(0),
                            end: SymExpr::Const(128),
                            step: SymExpr::Const(1),
                            parallel: true,
                            carries: vec![],
                            body: Block {
                                scope: ControlScopeId(1),
                                domain: WorkDomainId(1),
                                params: vec![],
                                stmts: vec![(
                                    StmtId(1),
                                    Stmt::Store {
                                        scope: ControlScopeId(1),
                                        tensor: TensorId(0),
                                        indices: vec![PureExpr::Axis(AxisId(0))],
                                        value: PureExpr::Axis(AxisId(0)),
                                    },
                                )],
                                yields: vec![],
                                local_scratches: vec![],
                            },
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: ValId(0),
                            tensor: TensorId(0),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(128))],
                            dtype: DType::I32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(3),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: TensorId(1),
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Val(ValId(0)),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            admit: crate::AdmitContract::Standard,
        };
        let cand = find_deforest_candidate(&oob_load_prog, &SymBoundsMap::new());
        assert!(
            cand.is_none(),
            "mcsgv5 (5): OOB consumer load T[128] on T[128] must NEVER be deforested into 128"
        );
        let _ = optimize_deforestation(&mut oob_load_prog, &mut HashMap::new(), &SymBoundsMap::new());
        assert!(
            matches!(oob_load_prog.body.stmts[1].1, Stmt::Load { tensor: TensorId(0), .. }),
            "mcsgv5 (5): OOB load T[128] must remain intact after deforest pass"
        );

        // 2. Dead scratch store with OOB index `T[128] = 1.0` on `T[128]` -> MUST NOT be eliminated!
        let mut oob_store_prog = LoopProgram {
            source_hash: 0x5502,
            params: vec![],
            tensors: vec![
                mk_decl(0, TensorRole::Scratch, f32_repr, DType::F32, 128),
                mk_decl(1, TensorRole::Output, f32_repr, DType::F32, 1),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(128))],
                        value: PureExpr::Const(ReferenceScalar::F32(1.0_f32.to_bits())),
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            work_domains: vec![],
            admit: crate::AdmitContract::Standard,
        };
        let eliminated = eliminate_dead_scratch_stores(&mut oob_store_prog, &SymBoundsMap::new());
        assert!(
            !eliminated && oob_store_prog.body.stmts.len() == 1,
            "mcsgv5 (5): dead scratch store T[128] = 1.0 (OOB on T[128]) must NOT be eliminated"
        );
    }

    #[test]
    fn mftd6b_4_empty_for_loop_with_trapping_symbolic_divisor_header_is_preserved() {
        let f32_repr = seismic_lang::registry::dense(DType::F32);
        let mk_for_prog = |end_expr: SymExpr| LoopProgram {
            source_hash: 0x5503,
            params: vec![
                RegionParam::Scalar(ValId(0), DType::I32),
                RegionParam::Scalar(ValId(1), DType::I32),
            ],
            tensors: vec![
                TensorDecl {
                    id: TensorId(0),
                    role: TensorRole::Scratch,
                    view: PhysicalView {
                        storage: StorageId(0),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        access: StorageAccess::DeviceReadWrite,
                        generation: 0,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: TensorId(1),
                    role: TensorRole::Output,
                    view: PhysicalView {
                        storage: StorageId(1),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        access: StorageAccess::DeviceReadWrite,
                        generation: 0,
                        slab: None,
                    },
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: end_expr,
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(0),
                                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                    value: PureExpr::Const(ReferenceScalar::F32(1.0_f32.to_bits())),
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            work_domains: vec![],
            admit: crate::AdmitContract::Standard,
        };

        // 1. Unbounded symbolic divisor `FloorDiv(N, D)` in loop header can trap on D == 0:
        //    the dead scratch store inside is removed, but the Stmt::For header itself
        //    MUST be preserved!
        let mut trapping_prog = mk_for_prog(SymExpr::FloorDiv(
            Box::new(SymExpr::Param(ValId(0))),
            Box::new(SymExpr::Param(ValId(1))),
        ));
        let _ = eliminate_dead_scratch_stores(&mut trapping_prog, &SymBoundsMap::new());
        assert_eq!(
            trapping_prog.body.stmts.len(),
            1,
            "empty Stmt::For with potentially trapping symbolic divisor header must NOT be removed"
        );

        // 2. Proven-positive constant divisor `FloorDiv(N, 4)` cannot trap:
        //    once the dead scratch store is removed, the empty loop IS cleanly eliminated.
        let mut safe_prog = mk_for_prog(SymExpr::FloorDiv(
            Box::new(SymExpr::Param(ValId(0))),
            Box::new(SymExpr::Const(4)),
        ));
        let removed_safe = eliminate_dead_scratch_stores(&mut safe_prog, &SymBoundsMap::new());
        assert!(
            removed_safe && safe_prog.body.stmts.is_empty(),
            "empty Stmt::For with proven-safe constant divisor header should be eliminated"
        );
    }

    #[test]
    fn dead_scratch_prune_preserves_empty_for_with_dynamic_nonpositive_step() {
        let f32_repr = seismic_lang::registry::dense(DType::F32);
        let mk_for_with_step = |step_expr: SymExpr| LoopProgram {
            source_hash: 0x5504,
            params: vec![
                RegionParam::Scalar(ValId(0), DType::I32),
                RegionParam::Scalar(ValId(1), DType::I32),
            ],
            tensors: vec![
                TensorDecl {
                    id: TensorId(0),
                    role: TensorRole::Scratch,
                    view: PhysicalView {
                        storage: StorageId(0),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        access: StorageAccess::DeviceReadWrite,
                        generation: 0,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: TensorId(1),
                    role: TensorRole::Output,
                    view: PhysicalView {
                        storage: StorageId(1),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        access: StorageAccess::DeviceReadWrite,
                        generation: 0,
                        slab: None,
                    },
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Param(ValId(0)),
                        step: step_expr,
                        parallel: false,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(0),
                                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                    value: PureExpr::Const(ReferenceScalar::F32(1.0_f32.to_bits())),
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(1)),
            use_edges: vec![],
            work_domains: vec![],
            admit: crate::AdmitContract::Standard,
        };

        // 1. Dynamic `STEP` without `>= 1` bound may be `<= 0` (which traps in `interp.rs:700`):
        //    the dead scratch store inside is removed, but the empty `Stmt::For` MUST remain.
        let mut dyn_step = mk_for_with_step(SymExpr::Param(ValId(1)));
        let _ = eliminate_dead_scratch_stores(&mut dyn_step, &SymBoundsMap::new());
        assert_eq!(
            dyn_step.body.stmts.len(),
            1,
            "empty Stmt::For with dynamic step not proven >= 1 must NOT be erased"
        );

        // 2. Dynamic `STEP` with proven `>= 1` bound in `SymBoundsMap`: safe to erase.
        let mut proven_bounds = SymBoundsMap::new();
        proven_bounds.insert(SymExpr::Param(ValId(1)), (Some(1), Some(64)));
        let mut proven_step = mk_for_with_step(SymExpr::Param(ValId(1)));
        let removed = eliminate_dead_scratch_stores(&mut proven_step, &proven_bounds);
        assert!(
            removed && proven_step.body.stmts.is_empty(),
            "empty Stmt::For with dynamic step proven >= 1 should be erased"
        );
    }
}

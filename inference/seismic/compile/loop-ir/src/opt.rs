//! Generic structural LoopIR optimization passes.
//!
//! Zero op-name tables, zero kernel-name checks, zero backend assumptions.
//!
//! 1. [`stream_online_softmax_spans`]: Under `AdmitContract::Standard`, rewrites
//!    any 2-pass dynamic-extent online-softmax span update that materializes a
//!    local `[M, K] f32` score tensor (where `K` is dynamic or `> 64`) into an
//!    algebraically equivalent single-pass streaming `for k in 0..K` online
//!    softmax loop, eliminating all `O(M * K)` score buffers and `[M]` staging
//!    temporaries.
//! 2. [`scalarize_unit_scratch_tensors`]: Under all contracts (100% bit-exact),
//!    replaces any dense single-element (`product(extents) == 1`) local
//!    `TensorRole::Scratch` tensor with SSA scalar values (`Stmt::Let`,
//!    `Stmt::For`/`Stmt::While` carries, `Stmt::If` joins).
//! 3. [`compact_unused_scratch_tensors`]: Removes all unreferenced
//!    `TensorRole::Scratch` declarations and compacts `TensorId`s so eliminated
//!    scratch tensors have no representation in the resulting [`LoopProgram`].

use std::collections::{HashMap, HashSet};

use seismic_lang::syntax::ast::UnaryOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;

use crate::{
    AdmitContract, AxisId, Block, ControlScopeId, PureBinaryOp, PureExpr, PureMathOp, RegionParam,
    RegionValue, Stmt, StmtId, SymExpr, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId,
    WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};

/// Monotonic ID allocator seeded past all existing IDs in a `LoopProgram`.
pub(crate) struct IdGen {
    next_val: u32,
    next_axis: u32,
    next_stmt: u32,
    next_scope: u32,
    next_domain: u32,
}

impl IdGen {
    pub(crate) fn from_program(
        body: &Block,
        params: &[RegionParam],
        work_domains: &[WorkDomainRecord],
    ) -> Self {
        let mut gen = Self {
            next_val: 0,
            next_axis: 0,
            next_stmt: 0,
            next_scope: 0,
            next_domain: 0,
        };
        for p in params {
            if let RegionParam::Scalar(v, _) = *p {
                gen.next_val = gen.next_val.max(v.0 + 1);
            }
        }
        for wd in work_domains {
            gen.next_domain = gen.next_domain.max(wd.id.0 + 1);
        }
        gen.scan_block(body);
        gen
    }

    fn scan_block(&mut self, block: &Block) {
        self.next_scope = self.next_scope.max(block.scope.0 + 1);
        self.next_domain = self.next_domain.max(block.domain.0 + 1);
        for p in &block.params {
            if let RegionParam::Scalar(v, _) = *p {
                self.next_val = self.next_val.max(v.0 + 1);
            }
        }
        for (sid, stmt) in &block.stmts {
            self.next_stmt = self.next_stmt.max(sid.0 + 1);
            match stmt {
                Stmt::Let { dst, .. }
                | Stmt::DivRem { dst, .. }
                | Stmt::Load { dst, .. } => {
                    self.next_val = self.next_val.max(dst.0 + 1);
                }
                Stmt::Atomic { dst_val, .. } => {
                    self.next_val = self.next_val.max(dst_val.0 + 1);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    for (rp, _, _) in joins {
                        if let RegionParam::Scalar(v, _) = *rp {
                            self.next_val = self.next_val.max(v.0 + 1);
                        }
                    }
                    self.scan_block(then_block);
                    self.scan_block(else_block);
                }
                Stmt::For {
                    domain,
                    axis,
                    carries,
                    body,
                    ..
                } => {
                    self.next_domain = self.next_domain.max(domain.0 + 1);
                    self.next_axis = self.next_axis.max(axis.0 + 1);
                    for (cv, _, _, _) in carries {
                        self.next_val = self.next_val.max(cv.0 + 1);
                    }
                    self.scan_block(body);
                }
                Stmt::While {
                    domain,
                    cond_block,
                    carries,
                    body,
                    ..
                } => {
                    self.next_domain = self.next_domain.max(domain.0 + 1);
                    for (cv, _, _, _) in carries {
                        self.next_val = self.next_val.max(cv.0 + 1);
                    }
                    self.scan_block(cond_block);
                    self.scan_block(body);
                }
                Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
    }

    pub(crate) fn fresh_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    pub(crate) fn fresh_axis(&mut self) -> AxisId {
        let id = AxisId(self.next_axis);
        self.next_axis += 1;
        id
    }

    pub(crate) fn fresh_stmt(&mut self) -> StmtId {
        let id = StmtId(self.next_stmt);
        self.next_stmt += 1;
        id
    }

    pub(crate) fn fresh_scope(&mut self) -> ControlScopeId {
        let id = ControlScopeId(self.next_scope);
        self.next_scope += 1;
        id
    }

    pub(crate) fn fresh_domain(
        &mut self,
        work_domains: &mut Vec<WorkDomainRecord>,
        kind: WorkDomainKind,
        has_observable_side_effect: bool,
    ) -> WorkDomainId {
        let id = WorkDomainId(self.next_domain);
        self.next_domain += 1;
        work_domains.push(WorkDomainRecord {
            id,
            kind,
            has_observable_side_effect,
            status: WorkDomainStatus::Unassigned,
        });
        id
    }
}

/// Run all post-lift structural optimization passes on `body`, `tensors`,
/// `work_domains`, and `scratch_decl_scopes`.
pub(crate) fn optimize_lifted_ir(
    admit: AdmitContract,
    params: &mut [RegionParam],
    tensors: &mut Vec<TensorDecl>,
    body: &mut Block,
    result: &mut RegionValue,
    work_domains: &mut Vec<WorkDomainRecord>,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    sym_bounds: &crate::analysis::SymBoundsMap,
) {
    let mut id_gen = IdGen::from_program(body, params, work_domains);
    let mut changed = false;

    if admit == AdmitContract::Standard {
        if stream_online_softmax_spans(params, tensors, body, result, work_domains, &mut id_gen) {
            changed = true;
        }
        if fuse_max_and_first_match_to_argmax(body, result, work_domains, &mut id_gen) {
            changed = true;
        }
    }

    if scalarize_unit_scratch_tensors(
        params,
        body,
        tensors,
        result,
        work_domains,
        scratch_decl_scopes,
        &mut id_gen,
    ) {
        changed = true;
    }

    if fold_constants_and_dead_control(
        tensors,
        body,
        result,
        work_domains,
        scratch_decl_scopes,
        &mut id_gen,
    ) {
        changed = true;
    }

    if invert_uniform_if_over_parallel_loops(
        tensors,
        body,
        result,
        work_domains,
        scratch_decl_scopes,
        &mut id_gen,
    ) {
        changed = true;
    }

    if coalesce_q_tiles_for_shared_kv_decode(
        tensors,
        body,
        result,
        work_domains,
        scratch_decl_scopes,
        sym_bounds,
        &mut id_gen,
    ) {
        changed = true;
    }

    if changed {
        compact_unused_scratch_tensors(
            params,
            tensors,
            body,
            result,
            scratch_decl_scopes,
        );
        work_domains.sort_by_key(|d| d.id.0);
    }
}

/// Run the generic recurrence independent-axis distribution & state-tensor
/// privatization pass after initial loop-independence analysis.
pub(crate) fn optimize_recurrences(
    program: &mut crate::LoopProgram,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    nonneg_vals: &HashSet<ValId>,
    sym_bounds: &crate::analysis::SymBoundsMap,
) -> bool {
    let mut id_gen = IdGen::from_program(&program.body, &program.params, &program.work_domains);
    if crate::opt_recurrence::distribute_independent_recurrence_axes_with_bounds(
        program,
        scratch_decl_scopes,
        nonneg_vals,
        sym_bounds,
        &mut id_gen,
    ) {
        compact_unused_scratch_tensors(
            &mut program.params,
            &mut program.tensors,
            &mut program.body,
            &mut program.result,
            scratch_decl_scopes,
        );
        program.work_domains.sort_by_key(|d| d.id.0);
        true
    } else {
        false
    }
}

// ============================================================================
// Pass 1: Generic Online-Softmax Span Streaming
// ============================================================================

fn is_non_empty_extent(ext: &SymExpr) -> bool {
    !matches!(ext, SymExpr::Const(c) if *c <= 0)
}

fn is_dense_f32_scratch(tensors: &[TensorDecl], tid: TensorId) -> bool {
    let Some(decl) = tensors.get(tid.0 as usize) else {
        return false;
    };
    decl.role == TensorRole::Scratch
        && decl.view.decoded_dtype == DType::F32
        && decl.view.repr == registry::dense(DType::F32)
}

fn is_zero_to_ext_unit_step(start: &SymExpr, step: &SymExpr) -> bool {
    matches!(start, SymExpr::Const(0)) && matches!(step, SymExpr::Const(1))
}

fn is_const_f32(expr: &PureExpr, expected: f32) -> bool {
    matches!(expr, PureExpr::Const(ReferenceScalar::F32(bits)) if f32::from_bits(*bits) == expected)
}

fn is_axis_expr(expr: &PureExpr, axis: AxisId) -> bool {
    matches!(expr, PureExpr::Axis(a) if *a == axis)
}

/// Resolve a `PureExpr` through local `Stmt::Let` / `Stmt::Load` bindings in a
/// flat block slice.
#[derive(Clone)]
enum LocalDef {
    Pure(PureExpr),
    Load { tensor: TensorId, indices: Vec<PureExpr> },
}

fn collect_local_defs(stmts: &[(StmtId, Stmt)]) -> HashMap<ValId, LocalDef> {
    let mut defs = HashMap::new();
    for (_, s) in stmts {
        match s {
            Stmt::Let { dst, expr, .. } => {
                defs.insert(*dst, LocalDef::Pure(expr.clone()));
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                component: None,
                ..
            } => {
                defs.insert(
                    *dst,
                    LocalDef::Load {
                        tensor: *tensor,
                        indices: indices.clone(),
                    },
                );
            }
            _ => {}
        }
    }
    defs
}

fn resolve_pure<'a>(expr: &'a PureExpr, defs: &'a HashMap<ValId, LocalDef>) -> &'a PureExpr {
    let mut cur = expr;
    let mut depth = 0;
    while let PureExpr::Val(v) = cur {
        if depth > 16 {
            break;
        }
        depth += 1;
        match defs.get(v) {
            Some(LocalDef::Pure(inner)) => cur = inner,
            _ => break,
        }
    }
    cur
}

fn resolve_load<'a>(
    expr: &'a PureExpr,
    defs: &'a HashMap<ValId, LocalDef>,
) -> Option<(TensorId, &'a [PureExpr])> {
    let cur = resolve_pure(expr, defs);
    if let PureExpr::Val(v) = cur {
        if let Some(LocalDef::Load { tensor, indices }) = defs.get(v) {
            return Some((*tensor, indices.as_slice()));
        }
    }
    None
}

fn matches_load_1d(
    expr: &PureExpr,
    defs: &HashMap<ValId, LocalDef>,
    expected_tid: Option<TensorId>,
    axis: AxisId,
) -> Option<TensorId> {
    let (tid, indices) = resolve_load(expr, defs)?;
    if let Some(exp) = expected_tid {
        if tid != exp {
            return None;
        }
    }
    if indices.len() == 1 && is_axis_expr(&indices[0], axis) {
        Some(tid)
    } else {
        None
    }
}

fn matches_load_2d(
    expr: &PureExpr,
    defs: &HashMap<ValId, LocalDef>,
    expected_tid: Option<TensorId>,
    a0: AxisId,
    a1: AxisId,
) -> Option<TensorId> {
    let (tid, indices) = resolve_load(expr, defs)?;
    if let Some(exp) = expected_tid {
        if tid != exp {
            return None;
        }
    }
    if indices.len() == 2 && is_axis_expr(&indices[0], a0) && is_axis_expr(&indices[1], a1) {
        Some(tid)
    } else {
        None
    }
}

/// Match `for i in 0..M: for j in 0..K: Store(tid, [i, j], 0.0)`.
fn match_zero_fill_2d(stmt: &Stmt, tensors: &[TensorDecl]) -> Option<(TensorId, SymExpr, SymExpr)> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty() || !is_zero_to_ext_unit_step(s_i, st_i) || b_i.stmts.len() != 1 {
        return None;
    }
    let Stmt::For {
        axis: a_j,
        start: s_j,
        end: e_j,
        step: st_j,
        carries: c_j,
        body: b_j,
        ..
    } = &b_i.stmts[0].1
    else {
        return None;
    };
    if !c_j.is_empty() || !is_zero_to_ext_unit_step(s_j, st_j) || b_j.stmts.len() != 1 {
        return None;
    }
    let Stmt::Store {
        tensor,
        indices,
        value,
        ..
    } = &b_j.stmts[0].1
    else {
        return None;
    };
    if is_dense_f32_scratch(tensors, *tensor)
        && indices.len() == 2
        && is_axis_expr(&indices[0], *a_i)
        && is_axis_expr(&indices[1], *a_j)
        && is_const_f32(value, 0.0)
    {
        Some((*tensor, e_i.clone(), e_j.clone()))
    } else {
        None
    }
}

/// Match `for i in 0..M: for j in 0..K: Store(dst, [i, j], Load(src, [i, j]))`.
fn match_copy_2d(
    stmt: &Stmt,
    tensors: &[TensorDecl],
    expected_src: TensorId,
    expected_m: &SymExpr,
    expected_k: &SymExpr,
) -> Option<TensorId> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty()
        || !is_zero_to_ext_unit_step(s_i, st_i)
        || e_i != expected_m
        || b_i.stmts.len() != 1
    {
        return None;
    }
    let Stmt::For {
        axis: a_j,
        start: s_j,
        end: e_j,
        step: st_j,
        carries: c_j,
        body: b_j,
        ..
    } = &b_i.stmts[0].1
    else {
        return None;
    };
    if !c_j.is_empty() || !is_zero_to_ext_unit_step(s_j, st_j) || e_j != expected_k || b_j.stmts.is_empty() {
        return None;
    }
    if !stmts_are_pure_loads_and_lets(&b_j.stmts[..b_j.stmts.len() - 1]) {
        return None;
    }
    let defs = collect_local_defs(&b_j.stmts);
    let (_, Stmt::Store {
        tensor: dst,
        indices,
        value,
        ..
    }) = b_j.stmts.last()?
    else {
        return None;
    };
    if !is_dense_f32_scratch(tensors, *dst)
        || *dst == expected_src
        || indices.len() != 2
        || !is_axis_expr(&indices[0], *a_i)
        || !is_axis_expr(&indices[1], *a_j)
    {
        return None;
    }
    matches_load_2d(value, &defs, Some(expected_src), *a_i, *a_j)?;
    Some(*dst)
}

struct MatchedScoreLoop {
    i_axis: AxisId,
    j_axis: AxisId,
    m_ext: SymExpr,
    k_ext: SymExpr,
    s_tid: TensorId,
    /// Statements inside the `(i, j)` body excluding the final `Store(S, [i, j], score_val)`.
    body_stmts: Vec<(StmtId, Stmt)>,
    score_val: PureExpr,
}

/// Match `for i in 0..M: for j in 0..K: <pure/load/reduction body>; Store(S, [i, j], score)`.
fn match_score_loop(
    stmt: &Stmt,
    tensors: &[TensorDecl],
    expected_s: Option<TensorId>,
) -> Option<MatchedScoreLoop> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty() || !is_zero_to_ext_unit_step(s_i, st_i) || b_i.stmts.len() != 1 {
        return None;
    }
    let Stmt::For {
        axis: a_j,
        start: s_j,
        end: e_j,
        step: st_j,
        carries: c_j,
        body: b_j,
        ..
    } = &b_i.stmts[0].1
    else {
        return None;
    };
    if !c_j.is_empty() || !is_zero_to_ext_unit_step(s_j, st_j) || b_j.stmts.is_empty() {
        return None;
    }
    let (_, Stmt::Store {
        tensor: s_tid,
        indices,
        value,
        ..
    }) = b_j.stmts.last()?
    else {
        return None;
    };
    if let Some(exp) = expected_s {
        if *s_tid != exp {
            return None;
        }
    }
    if !is_dense_f32_scratch(tensors, *s_tid)
        || indices.len() != 2
        || !is_axis_expr(&indices[0], *a_i)
        || !is_axis_expr(&indices[1], *a_j)
        || !is_non_empty_extent(e_j)
    {
        return None;
    }
    let prefix = &b_j.stmts[..b_j.stmts.len() - 1];
    // Score body must not store/atomic/repack/return any tensor.
    if stmts_have_any_write_or_effect(prefix) {
        return None;
    }
    Some(MatchedScoreLoop {
        i_axis: *a_i,
        j_axis: *a_j,
        m_ext: e_i.clone(),
        k_ext: e_j.clone(),
        s_tid: *s_tid,
        body_stmts: prefix.to_vec(),
        score_val: value.clone(),
    })
}

fn stmts_have_any_write_or_effect(stmts: &[(StmtId, Stmt)]) -> bool {
    for (_, s) in stmts {
        match s {
            Stmt::Store { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => return true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if stmts_have_any_write_or_effect(&then_block.stmts)
                    || stmts_have_any_write_or_effect(&else_block.stmts)
                {
                    return true;
                }
            }
            Stmt::For { body, .. } => {
                if stmts_have_any_write_or_effect(&body.stmts) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if stmts_have_any_write_or_effect(&cond_block.stmts)
                    || stmts_have_any_write_or_effect(&body.stmts)
                {
                    return true;
                }
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } => {}
        }
    }
    false
}

/// Returns `true` iff every statement in `stmts` is a side-effect-free,
/// non-trapping `Stmt::Let` or `Stmt::Load` (no stores, atomics, repacks,
/// checks, div/rem traps, returns, or nested control flow).
fn stmts_are_pure_loads_and_lets(stmts: &[(StmtId, Stmt)]) -> bool {
    stmts
        .iter()
        .all(|(_, s)| matches!(s, Stmt::Let { .. } | Stmt::Load { .. }))
}

/// Match `rowmax[i] = reduce(S, axis=1, max)` (either FirstElement `1..K` or `-inf` `0..K`).
fn match_rowmax_loop(
    stmt: &Stmt,
    tensors: &[TensorDecl],
    s_tid: TensorId,
    m_ext: &SymExpr,
    k_ext: &SymExpr,
) -> Option<TensorId> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty() || !is_zero_to_ext_unit_step(s_i, st_i) || e_i != m_ext || b_i.stmts.is_empty() {
        return None;
    }
    let defs = collect_local_defs(&b_i.stmts);
    let (_, Stmt::Store {
        tensor: rmax_tid,
        indices,
        value: store_val,
        ..
    }) = b_i.stmts.last()?
    else {
        return None;
    };
    if !is_dense_f32_scratch(tensors, *rmax_tid)
        || *rmax_tid == s_tid
        || indices.len() != 1
        || !is_axis_expr(&indices[0], *a_i)
    {
        return None;
    }
    // Verify `b_i.stmts` (excluding the final Store) contains ONLY pure Let/Load
    // statements and EXACTLY ONE inner reduction For loop over `j` (no extra
    // side-effecting stores, checks, traps, or control flow).
    let mut inner_for = None;
    for (_, s) in &b_i.stmts[..b_i.stmts.len() - 1] {
        match s {
            Stmt::Let { .. } | Stmt::Load { .. } => {}
            Stmt::For {
                axis: a_j,
                start: s_j,
                end: e_j,
                step: st_j,
                carries,
                body: b_j,
                ..
            } => {
                if inner_for.is_some() {
                    return None;
                }
                inner_for = Some((a_j, s_j, e_j, st_j, carries, b_j));
            }
            _ => return None,
        }
    }
    let (&a_j, s_j, e_j, st_j, carries, b_j) = inner_for?;
    if !stmts_are_pure_loads_and_lets(&b_j.stmts) {
        return None;
    }
    if e_j != k_ext || !matches!(st_j, SymExpr::Const(1)) || carries.len() != 1 {
        return None;
    }
    let (acc_val, acc_dtype, init_expr, next_expr) = &carries[0];
    if *acc_dtype != DType::F32 {
        return None;
    }
    // Verify store_val is acc_val.
    if !matches!(resolve_pure(store_val, &defs), PureExpr::Val(v) if *v == *acc_val) {
        return None;
    }
    // Verify start/init: either `start == 1` with `init == Load(S, [i, 0])` or `start == 0` with `init == -inf`.
    let init_ok = match s_j {
        SymExpr::Const(1) => {
            if let Some((tid, idxs)) = resolve_load(init_expr, &defs) {
                tid == s_tid
                    && idxs.len() == 2
                    && is_axis_expr(&idxs[0], *a_i)
                    && matches!(idxs[1], PureExpr::Const(ReferenceScalar::I32(0)))
            } else {
                false
            }
        }
        SymExpr::Const(0) => matches!(
            resolve_pure(init_expr, &defs),
            PureExpr::Const(ReferenceScalar::F32(bits)) if {
                let v = f32::from_bits(*bits);
                v.is_infinite() && v.is_sign_negative()
            }
        ),
        _ => false,
    };
    if !init_ok {
        return None;
    }
    // Verify body computes `max(acc_val, Load(S, [i, j]))`.
    let j_defs = collect_local_defs(&b_j.stmts);
    let next_resolved = resolve_pure(next_expr, &j_defs);
    let (lhs, rhs) = match next_resolved {
        PureExpr::Math {
            op: PureMathOp::Max,
            args,
            ..
        } if args.len() == 2 => (&args[0], &args[1]),
        PureExpr::Binary {
            op: PureBinaryOp::Max,
            lhs,
            rhs,
            ..
        } => (lhs.as_ref(), rhs.as_ref()),
        _ => return None,
    };
    let is_acc_and_load = |a: &PureExpr, b: &PureExpr| -> bool {
        matches!(resolve_pure(a, &j_defs), PureExpr::Val(v) if *v == *acc_val)
            && matches_load_2d(b, &j_defs, Some(s_tid), *a_i, a_j).is_some()
    };
    if is_acc_and_load(lhs, rhs) || is_acc_and_load(rhs, lhs) {
        Some(*rmax_tid)
    } else {
        None
    }
}

/// Match `expr` as `x * scale` or `scale * x` or bare `x` (returning `(x_expr, Option<scale>)`).
fn strip_optional_scale<'a>(
    expr: &'a PureExpr,
    defs: &'a HashMap<ValId, LocalDef>,
    is_target: impl Fn(&PureExpr) -> bool,
) -> Option<Option<PureExpr>> {
    let r = resolve_pure(expr, defs);
    if is_target(r) {
        return Some(None);
    }
    if let PureExpr::Binary {
        op: PureBinaryOp::Mul,
        lhs,
        rhs,
        ..
    } = r
    {
        if is_target(resolve_pure(lhs, defs)) {
            return Some(Some(resolve_pure(rhs, defs).clone()));
        }
        if is_target(resolve_pure(rhs, defs)) {
            return Some(Some(resolve_pure(lhs, defs).clone()));
        }
    }
    None
}

/// Match `for i in 0..M: Store(M2, [i], max(Load(m, [i]), Load(RMAX, [i]) * scale))`.
fn match_m2_loop(
    stmt: &Stmt,
    tensors: &[TensorDecl],
    rmax_tid: TensorId,
    m_ext: &SymExpr,
) -> Option<(TensorId, TensorId, Option<PureExpr>)> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty() || !is_zero_to_ext_unit_step(s_i, st_i) || e_i != m_ext || b_i.stmts.is_empty() {
        return None;
    }
    if !stmts_are_pure_loads_and_lets(&b_i.stmts[..b_i.stmts.len() - 1]) {
        return None;
    }
    let defs = collect_local_defs(&b_i.stmts);
    let (_, Stmt::Store {
        tensor: m2_tid,
        indices,
        value,
        ..
    }) = b_i.stmts.last()?
    else {
        return None;
    };
    if !is_dense_f32_scratch(tensors, *m2_tid)
        || *m2_tid == rmax_tid
        || indices.len() != 1
        || !is_axis_expr(&indices[0], *a_i)
    {
        return None;
    }
    let (lhs, rhs) = match resolve_pure(value, &defs) {
        PureExpr::Math {
            op: PureMathOp::Max,
            args,
            ..
        } if args.len() == 2 => (&args[0], &args[1]),
        PureExpr::Binary {
            op: PureBinaryOp::Max,
            lhs,
            rhs,
            ..
        } => (lhs.as_ref(), rhs.as_ref()),
        _ => return None,
    };
    let try_pair = |m_cand: &PureExpr, r_cand: &PureExpr| -> Option<(TensorId, Option<PureExpr>)> {
        let m_tid = matches_load_1d(m_cand, &defs, None, *a_i)?;
        if m_tid == rmax_tid || m_tid == *m2_tid {
            return None;
        }
        let scale = strip_optional_scale(r_cand, &defs, |e| {
            matches_load_1d(e, &defs, Some(rmax_tid), *a_i).is_some()
        })?;
        Some((m_tid, scale))
    };
    let (m_tid, scale) = try_pair(lhs, rhs).or_else(|| try_pair(rhs, lhs))?;
    Some((m_tid, *m2_tid, scale))
}

/// Match `for i in 0..M: for j in 0..K: Store(S, [i, j], exp(Load(S, [i, j]) * scale - Load(M2, [i])))`.
fn match_exp_scores_loop(
    stmt: &Stmt,
    s_tid: TensorId,
    m2_tid: TensorId,
    expected_scale: &Option<PureExpr>,
    m_ext: &SymExpr,
    k_ext: &SymExpr,
) -> bool {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return false;
    };
    if !c_i.is_empty()
        || !is_zero_to_ext_unit_step(s_i, st_i)
        || e_i != m_ext
        || b_i.stmts.len() != 1
    {
        return false;
    }
    let Stmt::For {
        axis: a_j,
        start: s_j,
        end: e_j,
        step: st_j,
        carries: c_j,
        body: b_j,
        ..
    } = &b_i.stmts[0].1
    else {
        return false;
    };
    if !c_j.is_empty() || !is_zero_to_ext_unit_step(s_j, st_j) || e_j != k_ext || b_j.stmts.is_empty() {
        return false;
    }
    if !stmts_are_pure_loads_and_lets(&b_j.stmts[..b_j.stmts.len() - 1]) {
        return false;
    }
    let defs = collect_local_defs(&b_j.stmts);
    let Some((_, Stmt::Store {
        tensor,
        indices,
        value,
        ..
    })) = b_j.stmts.last()
    else {
        return false;
    };
    if *tensor != s_tid
        || indices.len() != 2
        || !is_axis_expr(&indices[0], *a_i)
        || !is_axis_expr(&indices[1], *a_j)
    {
        return false;
    }
    let PureExpr::Math {
        op: PureMathOp::Exp,
        args,
        ..
    } = resolve_pure(value, &defs)
    else {
        return false;
    };
    if args.len() != 1 {
        return false;
    }
    let PureExpr::Binary {
        op: PureBinaryOp::Sub,
        lhs,
        rhs,
        ..
    } = resolve_pure(&args[0], &defs)
    else {
        return false;
    };
    if matches_load_1d(rhs, &defs, Some(m2_tid), *a_i).is_none() {
        return false;
    }
    let Some(found_scale) = strip_optional_scale(lhs, &defs, |e| {
        matches_load_2d(e, &defs, Some(s_tid), *a_i, *a_j).is_some()
    }) else {
        return false;
    };
    found_scale == *expected_scale
}

/// Match `for i in 0..M: Store(A, [i], exp(Load(m, [i]) - Load(M2, [i])))`.
fn match_carry_factor_loop(
    stmt: &Stmt,
    tensors: &[TensorDecl],
    m_tid: TensorId,
    m2_tid: TensorId,
    m_ext: &SymExpr,
) -> Option<TensorId> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty() || !is_zero_to_ext_unit_step(s_i, st_i) || e_i != m_ext || b_i.stmts.is_empty() {
        return None;
    }
    if !stmts_are_pure_loads_and_lets(&b_i.stmts[..b_i.stmts.len() - 1]) {
        return None;
    }
    let defs = collect_local_defs(&b_i.stmts);
    let (_, Stmt::Store {
        tensor: a_tid,
        indices,
        value,
        ..
    }) = b_i.stmts.last()?
    else {
        return None;
    };
    if !is_dense_f32_scratch(tensors, *a_tid)
        || indices.len() != 1
        || !is_axis_expr(&indices[0], *a_i)
    {
        return None;
    }
    let PureExpr::Math {
        op: PureMathOp::Exp,
        args,
        ..
    } = resolve_pure(value, &defs)
    else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let PureExpr::Binary {
        op: PureBinaryOp::Sub,
        lhs,
        rhs,
        ..
    } = resolve_pure(&args[0], &defs)
    else {
        return None;
    };
    matches_load_1d(lhs, &defs, Some(m_tid), *a_i)?;
    matches_load_1d(rhs, &defs, Some(m2_tid), *a_i)?;
    Some(*a_tid)
}

/// Match `rowsum[i] = reduce(S, axis=1, sum)`.
fn match_rowsum_loop(
    stmt: &Stmt,
    tensors: &[TensorDecl],
    s_tid: TensorId,
    m_ext: &SymExpr,
    k_ext: &SymExpr,
) -> Option<TensorId> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty() || !is_zero_to_ext_unit_step(s_i, st_i) || e_i != m_ext || b_i.stmts.is_empty() {
        return None;
    }
    let defs = collect_local_defs(&b_i.stmts);
    let (_, Stmt::Store {
        tensor: rsum_tid,
        indices,
        value: store_val,
        ..
    }) = b_i.stmts.last()?
    else {
        return None;
    };
    if !is_dense_f32_scratch(tensors, *rsum_tid)
        || *rsum_tid == s_tid
        || indices.len() != 1
        || !is_axis_expr(&indices[0], *a_i)
    {
        return None;
    }
    let mut inner_for = None;
    for (_, s) in &b_i.stmts[..b_i.stmts.len() - 1] {
        match s {
            Stmt::Let { .. } | Stmt::Load { .. } => {}
            Stmt::For {
                axis: a_j,
                start: s_j,
                end: e_j,
                step: st_j,
                carries,
                body: b_j,
                ..
            } => {
                if inner_for.is_some() {
                    return None;
                }
                inner_for = Some((a_j, s_j, e_j, st_j, carries, b_j));
            }
            _ => return None,
        }
    }
    let (&a_j, s_j, e_j, st_j, carries, b_j) = inner_for?;
    if !stmts_are_pure_loads_and_lets(&b_j.stmts) {
        return None;
    }
    if !is_zero_to_ext_unit_step(s_j, st_j) || e_j != k_ext || carries.len() != 1 {
        return None;
    }
    let (acc_val, acc_dtype, init_expr, next_expr) = &carries[0];
    if *acc_dtype != DType::F32
        || !is_const_f32(resolve_pure(init_expr, &defs), 0.0)
        || !matches!(resolve_pure(store_val, &defs), PureExpr::Val(v) if *v == *acc_val)
    {
        return None;
    }
    let j_defs = collect_local_defs(&b_j.stmts);
    let PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs,
        rhs,
        ..
    } = resolve_pure(next_expr, &j_defs)
    else {
        return None;
    };
    let is_acc_and_load = |a: &PureExpr, b: &PureExpr| -> bool {
        matches!(resolve_pure(a, &j_defs), PureExpr::Val(v) if *v == *acc_val)
            && matches_load_2d(b, &j_defs, Some(s_tid), *a_i, a_j).is_some()
    };
    if is_acc_and_load(lhs, rhs) || is_acc_and_load(rhs, lhs) {
        Some(*rsum_tid)
    } else {
        None
    }
}

/// Match `for i in 0..M: Store(l, [i], fma(Load(l, [i]), Load(A, [i]), Load(RSUM, [i])))`.
fn match_l_update_loop(
    stmt: &Stmt,
    a_tid: TensorId,
    rsum_tid: TensorId,
    m_ext: &SymExpr,
) -> Option<TensorId> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty() || !is_zero_to_ext_unit_step(s_i, st_i) || e_i != m_ext || b_i.stmts.is_empty() {
        return None;
    }
    if !stmts_are_pure_loads_and_lets(&b_i.stmts[..b_i.stmts.len() - 1]) {
        return None;
    }
    let defs = collect_local_defs(&b_i.stmts);
    let (_, Stmt::Store {
        tensor: l_tid,
        indices,
        value,
        ..
    }) = b_i.stmts.last()?
    else {
        return None;
    };
    if indices.len() != 1 || !is_axis_expr(&indices[0], *a_i) {
        return None;
    }
    match resolve_pure(value, &defs) {
        PureExpr::Fma { a, b, c, .. } => {
            let mul_ok = (matches_load_1d(a, &defs, Some(*l_tid), *a_i).is_some()
                && matches_load_1d(b, &defs, Some(a_tid), *a_i).is_some())
                || (matches_load_1d(b, &defs, Some(*l_tid), *a_i).is_some()
                    && matches_load_1d(a, &defs, Some(a_tid), *a_i).is_some());
            if mul_ok && matches_load_1d(c, &defs, Some(rsum_tid), *a_i).is_some() {
                Some(*l_tid)
            } else {
                None
            }
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            let check = |prod: &PureExpr, addend: &PureExpr| -> bool {
                if matches_load_1d(addend, &defs, Some(rsum_tid), *a_i).is_none() {
                    return false;
                }
                let PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: ml,
                    rhs: mr,
                    ..
                } = resolve_pure(prod, &defs)
                else {
                    return false;
                };
                (matches_load_1d(ml, &defs, Some(*l_tid), *a_i).is_some()
                    && matches_load_1d(mr, &defs, Some(a_tid), *a_i).is_some())
                    || (matches_load_1d(mr, &defs, Some(*l_tid), *a_i).is_some()
                        && matches_load_1d(ml, &defs, Some(a_tid), *a_i).is_some())
            };
            if check(lhs, rhs) || check(rhs, lhs) {
                Some(*l_tid)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Match `for i in 0..M: for w in 0..W: Store(acc, [i, w], Load(acc, [i, w]) * Load(A, [i]))`.
fn match_acc_rescale_loop(
    stmt: &Stmt,
    a_tid: TensorId,
    m_ext: &SymExpr,
) -> Option<(TensorId, SymExpr)> {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_i.is_empty()
        || !is_zero_to_ext_unit_step(s_i, st_i)
        || e_i != m_ext
        || b_i.stmts.len() != 1
    {
        return None;
    }
    let Stmt::For {
        axis: a_w,
        start: s_w,
        end: e_w,
        step: st_w,
        carries: c_w,
        body: b_w,
        ..
    } = &b_i.stmts[0].1
    else {
        return None;
    };
    if !c_w.is_empty() || !is_zero_to_ext_unit_step(s_w, st_w) || b_w.stmts.is_empty() {
        return None;
    }
    if !stmts_are_pure_loads_and_lets(&b_w.stmts[..b_w.stmts.len() - 1]) {
        return None;
    }
    let defs = collect_local_defs(&b_w.stmts);
    let (_, Stmt::Store {
        tensor: acc_tid,
        indices,
        value,
        ..
    }) = b_w.stmts.last()?
    else {
        return None;
    };
    if indices.len() != 2
        || !is_axis_expr(&indices[0], *a_i)
        || !is_axis_expr(&indices[1], *a_w)
    {
        return None;
    }
    let PureExpr::Binary {
        op: PureBinaryOp::Mul,
        lhs,
        rhs,
        ..
    } = resolve_pure(value, &defs)
    else {
        return None;
    };
    let ok = (matches_load_2d(lhs, &defs, Some(*acc_tid), *a_i, *a_w).is_some()
        && matches_load_1d(rhs, &defs, Some(a_tid), *a_i).is_some())
        || (matches_load_2d(rhs, &defs, Some(*acc_tid), *a_i, *a_w).is_some()
            && matches_load_1d(lhs, &defs, Some(a_tid), *a_i).is_some());
    if ok {
        Some((*acc_tid, e_w.clone()))
    } else {
        None
    }
}

struct MatchedValueAccumLoop {
    k_axis: AxisId,
    i_axis: AxisId,
    w_axis: AxisId,
    /// Statements in the innermost `(k, i, w)` body that compute `v_expr`
    /// (excluding loads of `S` and `acc` and the final `Store(acc, ...)`).
    v_stmts: Vec<(StmtId, Stmt)>,
    v_expr: PureExpr,
}

/// Match `for k in 0..K: for i in 0..M: for w in 0..W: Store(acc, [i, w], fma(Load(S, [i, k]), v_expr, Load(acc, [i, w])))`.
fn match_value_accum_loop(
    stmt: &Stmt,
    s_tid: TensorId,
    acc_tid: TensorId,
    m_ext: &SymExpr,
    k_ext: &SymExpr,
    w_ext: &SymExpr,
) -> Option<MatchedValueAccumLoop> {
    let Stmt::For {
        axis: a_k,
        start: s_k,
        end: e_k,
        step: st_k,
        carries: c_k,
        body: b_k,
        ..
    } = stmt
    else {
        return None;
    };
    if !c_k.is_empty()
        || !is_zero_to_ext_unit_step(s_k, st_k)
        || e_k != k_ext
        || b_k.stmts.len() != 1
    {
        return None;
    }
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = &b_k.stmts[0].1
    else {
        return None;
    };
    if !c_i.is_empty()
        || !is_zero_to_ext_unit_step(s_i, st_i)
        || e_i != m_ext
        || b_i.stmts.len() != 1
    {
        return None;
    }
    let Stmt::For {
        axis: a_w,
        start: s_w,
        end: e_w,
        step: st_w,
        carries: c_w,
        body: b_w,
        ..
    } = &b_i.stmts[0].1
    else {
        return None;
    };
    if !c_w.is_empty() || !is_zero_to_ext_unit_step(s_w, st_w) || e_w != w_ext || b_w.stmts.is_empty() {
        return None;
    }
    let prefix = &b_w.stmts[..b_w.stmts.len() - 1];
    if stmts_have_any_write_or_effect(prefix) {
        return None;
    }
    let defs = collect_local_defs(prefix);
    let (_, Stmt::Store {
        tensor,
        indices,
        value,
        ..
    }) = b_w.stmts.last()?
    else {
        return None;
    };
    if *tensor != acc_tid
        || indices.len() != 2
        || !is_axis_expr(&indices[0], *a_i)
        || !is_axis_expr(&indices[1], *a_w)
    {
        return None;
    }
    let v_expr = match resolve_pure(value, &defs) {
        PureExpr::Fma { a, b, c, .. } => {
            if matches_load_2d(c, &defs, Some(acc_tid), *a_i, *a_w).is_none() {
                return None;
            }
            if matches_load_2d(a, &defs, Some(s_tid), *a_i, *a_k).is_some() {
                b.as_ref().clone()
            } else if matches_load_2d(b, &defs, Some(s_tid), *a_i, *a_k).is_some() {
                a.as_ref().clone()
            } else {
                return None;
            }
        }
        _ => return None,
    };
    // Keep only prefix statements needed to compute `v_expr` (filter out loads of `S` and `acc` and the FMA `Let` itself).
    let mut needed_vals = HashSet::new();
    collect_vals_in_pure(&v_expr, &mut needed_vals);
    let mut v_stmts = Vec::new();
    for (sid, s) in prefix.iter().rev() {
        let defines_needed = match s {
            Stmt::Let { dst, expr, .. } if needed_vals.contains(dst) => {
                collect_vals_in_pure(expr, &mut needed_vals);
                true
            }
            Stmt::Load {
                dst,
                tensor: lt,
                indices,
                ..
            } if needed_vals.contains(dst) => {
                if *lt == s_tid || *lt == acc_tid {
                    return None;
                }
                for idx in indices {
                    collect_vals_in_pure(idx, &mut needed_vals);
                }
                true
            }
            Stmt::DivRem { dst, lhs, rhs, .. } if needed_vals.contains(dst) => {
                collect_vals_in_pure(lhs, &mut needed_vals);
                collect_vals_in_pure(rhs, &mut needed_vals);
                true
            }
            _ => false,
        };
        if defines_needed {
            v_stmts.push((*sid, s.clone()));
        }
    }
    v_stmts.reverse();
    Some(MatchedValueAccumLoop {
        k_axis: *a_k,
        i_axis: *a_i,
        w_axis: *a_w,
        v_stmts,
        v_expr,
    })
}

/// Match `for i in 0..M: Store(m, [i], Load(M2, [i]))`.
fn match_m_commit_loop(stmt: &Stmt, m_tid: TensorId, m2_tid: TensorId, m_ext: &SymExpr) -> bool {
    let Stmt::For {
        axis: a_i,
        start: s_i,
        end: e_i,
        step: st_i,
        carries: c_i,
        body: b_i,
        ..
    } = stmt
    else {
        return false;
    };
    if !c_i.is_empty() || !is_zero_to_ext_unit_step(s_i, st_i) || e_i != m_ext || b_i.stmts.is_empty() {
        return false;
    }
    if !stmts_are_pure_loads_and_lets(&b_i.stmts[..b_i.stmts.len() - 1]) {
        return false;
    }
    let defs = collect_local_defs(&b_i.stmts);
    let Some((_, Stmt::Store {
        tensor,
        indices,
        value,
        ..
    })) = b_i.stmts.last()
    else {
        return false;
    };
    *tensor == m_tid
        && indices.len() == 1
        && is_axis_expr(&indices[0], *a_i)
        && matches_load_1d(value, &defs, Some(m2_tid), *a_i).is_some()
}

fn collect_vals_in_pure(expr: &PureExpr, out: &mut HashSet<ValId>) {
    match expr {
        PureExpr::Val(v) => {
            out.insert(*v);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_vals_in_pure(arg, out),
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_vals_in_pure(lhs, out);
            collect_vals_in_pure(rhs, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_vals_in_pure(a, out);
            }
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_vals_in_pure(a, out);
            collect_vals_in_pure(b, out);
            collect_vals_in_pure(c, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_vals_in_pure(cond, out);
            collect_vals_in_pure(then_val, out);
            collect_vals_in_pure(else_val, out);
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
    }
}

fn count_region_param_refs(rp: &RegionParam, counts: &mut HashMap<TensorId, usize>) {
    if let RegionParam::Tensor(tid) = *rp {
        *counts.entry(tid).or_insert(0) += 1;
    }
}

fn count_region_value_refs(rv: &RegionValue, counts: &mut HashMap<TensorId, usize>) {
    match rv {
        RegionValue::Tensor(tid) => {
            *counts.entry(*tid).or_insert(0) += 1;
        }
        RegionValue::Tuple(items) => {
            for item in items {
                count_region_value_refs(item, counts);
            }
        }
        RegionValue::Scalar(_, _) => {}
    }
}

fn count_tensor_refs_in_block(block: &Block, counts: &mut HashMap<TensorId, usize>) {
    for p in &block.params {
        count_region_param_refs(p, counts);
    }
    for y in &block.yields {
        count_region_value_refs(y, counts);
    }
    for (_, s) in &block.stmts {
        count_tensor_refs_in_stmt(s, counts);
    }
}

fn count_tensor_refs_in_stmt(stmt: &Stmt, counts: &mut HashMap<TensorId, usize>) {
    match stmt {
        Stmt::Load { tensor, .. } | Stmt::Store { tensor, .. } | Stmt::Atomic { tensor, .. } => {
            *counts.entry(*tensor).or_insert(0) += 1;
        }
        Stmt::Repack { src, dst, .. } => {
            *counts.entry(*src).or_insert(0) += 1;
            *counts.entry(*dst).or_insert(0) += 1;
        }
        Stmt::If {
            then_block,
            else_block,
            joins,
            ..
        } => {
            for (rp, ty, ey) in joins {
                count_region_param_refs(rp, counts);
                count_region_value_refs(ty, counts);
                count_region_value_refs(ey, counts);
            }
            count_tensor_refs_in_block(then_block, counts);
            count_tensor_refs_in_block(else_block, counts);
        }
        Stmt::For { body, .. } => count_tensor_refs_in_block(body, counts),
        Stmt::While {
            cond_block, body, ..
        } => {
            count_tensor_refs_in_block(cond_block, counts);
            count_tensor_refs_in_block(body, counts);
        }
        Stmt::Return { value } => count_region_value_refs(value, counts),
        Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } => {}
    }
}

/// Complete single-owner tensor def/use/escape graph across all `RegionParam`s,
/// `Block.params`/`yields`, `Stmt::If.joins` (both destinations and inputs),
/// `Stmt::For`/`While` carries, `Stmt::Return`, program `result`, and tensor
/// `Extent` / `Load` / `Store` / `Atomic` / `Repack` sites.
///
/// Used identically by `stream_online_softmax_spans`,
/// `scalarize_unit_scratch_tensors`, and `compact_unused_scratch_tensors`.
struct TensorUseGraph {
    /// Total tensor references across params, result, blocks, joins, returns, and memory ops.
    ref_counts: HashMap<TensorId, usize>,
    /// Tensors referenced via `SymExpr::Extent` or `PureExpr::Extent` in `body` or `result`.
    extent_refs: HashSet<TensorId>,
    /// Tensors referenced via `SymExpr::Extent` in any `TensorDecl` extent/stride.
    decl_extent_refs: HashSet<TensorId>,
    /// Tensors participating in any tensor-valued phi/join/param/yield/return/result,
    /// or `Atomic`/`Repack`. Never scalarized and never compacted away.
    escaped: HashSet<TensorId>,
    /// Tensors with any `Load`/`Store` that uses `component: Some(_)` or an index
    /// expression not provably equal to `0` (preserving dynamic bounds checks).
    non_zero_or_component_access: HashSet<TensorId>,
}

fn is_provably_zero_index(
    expr: &PureExpr,
    unit_zero_axes: &HashSet<AxisId>,
    zero_vals: &HashSet<ValId>,
) -> bool {
    match expr {
        PureExpr::Const(
            ReferenceScalar::I32(0) | ReferenceScalar::U32(0) | ReferenceScalar::U64(0),
        ) => true,
        PureExpr::Axis(a) => unit_zero_axes.contains(a),
        PureExpr::Val(v) => zero_vals.contains(v),
        _ => false,
    }
}

impl TensorUseGraph {
    fn build(
        params: &[RegionParam],
        tensors: &[TensorDecl],
        body: &Block,
        result: &RegionValue,
    ) -> Self {
        let mut graph = Self {
            ref_counts: HashMap::new(),
            extent_refs: HashSet::new(),
            decl_extent_refs: HashSet::new(),
            escaped: HashSet::new(),
            non_zero_or_component_access: HashSet::new(),
        };
        for p in params {
            graph.visit_region_param(p);
        }
        graph.visit_region_value(result);
        for decl in tensors {
            for ext in &decl.view.extents {
                collect_extent_referenced_tensors_in_sym(ext, &mut graph.decl_extent_refs);
            }
            for st in &decl.view.strides {
                collect_extent_referenced_tensors_in_sym(st, &mut graph.decl_extent_refs);
            }
        }
        let mut unit_zero_axes = HashSet::new();
        let mut zero_vals = HashSet::new();
        graph.visit_block(body, &mut unit_zero_axes, &mut zero_vals);
        graph
    }

    fn record_ref(&mut self, tid: TensorId) {
        *self.ref_counts.entry(tid).or_insert(0) += 1;
    }

    fn visit_region_param(&mut self, rp: &RegionParam) {
        if let RegionParam::Tensor(tid) = *rp {
            self.record_ref(tid);
            self.escaped.insert(tid);
        }
    }

    fn visit_region_value(&mut self, rv: &RegionValue) {
        match rv {
            RegionValue::Tensor(tid) => {
                self.record_ref(*tid);
                self.escaped.insert(*tid);
            }
            RegionValue::Scalar(p, _) => {
                collect_extent_referenced_tensors_in_pure(p, &mut self.extent_refs);
            }
            RegionValue::Tuple(items) => {
                for item in items {
                    self.visit_region_value(item);
                }
            }
        }
    }

    fn visit_block(
        &mut self,
        block: &Block,
        unit_zero_axes: &mut HashSet<AxisId>,
        zero_vals: &mut HashSet<ValId>,
    ) {
        for p in &block.params {
            self.visit_region_param(p);
        }
        for y in &block.yields {
            self.visit_region_value(y);
        }
        for (_, s) in &block.stmts {
            match s {
                Stmt::Let { dst, expr, .. } => {
                    collect_extent_referenced_tensors_in_pure(expr, &mut self.extent_refs);
                    if is_provably_zero_index(expr, unit_zero_axes, zero_vals) {
                        zero_vals.insert(*dst);
                    }
                }
                Stmt::DivRem { lhs, rhs, .. } => {
                    collect_extent_referenced_tensors_in_pure(lhs, &mut self.extent_refs);
                    collect_extent_referenced_tensors_in_pure(rhs, &mut self.extent_refs);
                }
                Stmt::Load {
                    tensor,
                    indices,
                    component,
                    ..
                } => {
                    self.record_ref(*tensor);
                    if component.is_some()
                        || !indices
                            .iter()
                            .all(|idx| is_provably_zero_index(idx, unit_zero_axes, zero_vals))
                    {
                        self.non_zero_or_component_access.insert(*tensor);
                    }
                    for i in indices {
                        collect_extent_referenced_tensors_in_pure(i, &mut self.extent_refs);
                    }
                }
                Stmt::Store {
                    tensor,
                    indices,
                    value,
                    ..
                } => {
                    self.record_ref(*tensor);
                    if !indices
                        .iter()
                        .all(|idx| is_provably_zero_index(idx, unit_zero_axes, zero_vals))
                    {
                        self.non_zero_or_component_access.insert(*tensor);
                    }
                    for i in indices {
                        collect_extent_referenced_tensors_in_pure(i, &mut self.extent_refs);
                    }
                    collect_extent_referenced_tensors_in_pure(value, &mut self.extent_refs);
                }
                Stmt::Atomic {
                    tensor,
                    indices,
                    args,
                    slot_view,
                    ..
                } => {
                    self.record_ref(*tensor);
                    self.escaped.insert(*tensor);
                    for i in indices {
                        collect_extent_referenced_tensors_in_pure(i, &mut self.extent_refs);
                    }
                    for a in args {
                        collect_extent_referenced_tensors_in_pure(a, &mut self.extent_refs);
                    }
                    if let Some(crate::SlotViewBound::Contiguous {
                        last_extent,
                        last_index,
                        ..
                    }) = slot_view
                    {
                        collect_extent_referenced_tensors_in_sym(last_extent, &mut self.extent_refs);
                        collect_extent_referenced_tensors_in_pure(last_index, &mut self.extent_refs);
                    }
                }
                Stmt::Repack {
                    src,
                    dst,
                    src_batch_indices,
                    src_byte_offset,
                    dst_batch_indices,
                    row_unit,
                    k_unit,
                    ..
                } => {
                    self.record_ref(*src);
                    self.record_ref(*dst);
                    self.escaped.insert(*src);
                    self.escaped.insert(*dst);
                    for i in src_batch_indices {
                        collect_extent_referenced_tensors_in_pure(i, &mut self.extent_refs);
                    }
                    if let Some(off) = src_byte_offset {
                        collect_extent_referenced_tensors_in_pure(off, &mut self.extent_refs);
                    }
                    for i in dst_batch_indices {
                        collect_extent_referenced_tensors_in_pure(i, &mut self.extent_refs);
                    }
                    if let Some(r) = row_unit {
                        collect_extent_referenced_tensors_in_pure(r, &mut self.extent_refs);
                    }
                    collect_extent_referenced_tensors_in_pure(k_unit, &mut self.extent_refs);
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    collect_extent_referenced_tensors_in_pure(cond, &mut self.extent_refs);
                    for (rp, ty, ey) in joins {
                        self.visit_region_param(rp);
                        self.visit_region_value(ty);
                        self.visit_region_value(ey);
                    }
                    self.visit_block(then_block, unit_zero_axes, zero_vals);
                    self.visit_block(else_block, unit_zero_axes, zero_vals);
                }
                Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    carries,
                    body,
                    ..
                } => {
                    collect_extent_referenced_tensors_in_sym(start, &mut self.extent_refs);
                    collect_extent_referenced_tensors_in_sym(end, &mut self.extent_refs);
                    collect_extent_referenced_tensors_in_sym(step, &mut self.extent_refs);
                    for (_, _, init, next) in carries {
                        collect_extent_referenced_tensors_in_pure(init, &mut self.extent_refs);
                        collect_extent_referenced_tensors_in_pure(next, &mut self.extent_refs);
                    }
                    let inserted = is_unit_trip(start, end, step) && unit_zero_axes.insert(*axis);
                    self.visit_block(body, unit_zero_axes, zero_vals);
                    if inserted {
                        unit_zero_axes.remove(axis);
                    }
                }
                Stmt::While {
                    cond_block,
                    cond,
                    carries,
                    body,
                    ..
                } => {
                    self.visit_block(cond_block, unit_zero_axes, zero_vals);
                    collect_extent_referenced_tensors_in_pure(cond, &mut self.extent_refs);
                    for (_, _, init, next) in carries {
                        collect_extent_referenced_tensors_in_pure(init, &mut self.extent_refs);
                        collect_extent_referenced_tensors_in_pure(next, &mut self.extent_refs);
                    }
                    self.visit_block(body, unit_zero_axes, zero_vals);
                }
                Stmt::Check { cond, .. } => {
                    collect_extent_referenced_tensors_in_pure(cond, &mut self.extent_refs);
                }
                Stmt::Return { value } => {
                    self.visit_region_value(value);
                }
            }
        }
    }
}

/// Clone a sequence of statements with fresh `ValId`/`StmtId`/`AxisId`/`ControlScopeId`/`WorkDomainId`,
/// remapping axes via `axis_map` and replacing `Load(zero_load_tid, ..)` with `Const(0.0)`.
pub(crate) struct Cloner<'a> {
    pub(crate) id_gen: &'a mut IdGen,
    pub(crate) work_domains: &'a mut Vec<WorkDomainRecord>,
    pub(crate) val_map: HashMap<ValId, ValId>,
    pub(crate) axis_map: HashMap<AxisId, AxisId>,
    pub(crate) axis_expr_map: HashMap<AxisId, PureExpr>,
    pub(crate) zero_load_tid: Option<TensorId>,
}

impl<'a> Cloner<'a> {
    pub(crate) fn new(
        id_gen: &'a mut IdGen,
        work_domains: &'a mut Vec<WorkDomainRecord>,
    ) -> Self {
        Self {
            id_gen,
            work_domains,
            val_map: HashMap::new(),
            axis_map: HashMap::new(),
            axis_expr_map: HashMap::new(),
            zero_load_tid: None,
        }
    }

    pub(crate) fn clone_pure(&self, expr: &PureExpr) -> PureExpr {
        match expr {
            PureExpr::Val(v) => PureExpr::Val(*self.val_map.get(v).unwrap_or(v)),
            PureExpr::Axis(a) => {
                if let Some(replacement) = self.axis_expr_map.get(a) {
                    replacement.clone()
                } else {
                    PureExpr::Axis(*self.axis_map.get(a).unwrap_or(a))
                }
            }
            PureExpr::Const(c) => PureExpr::Const(*c),
            PureExpr::Extent { tensor, axis } => PureExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            },
            PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
                op: *op,
                arg: Box::new(self.clone_pure(arg)),
                dtype: *dtype,
            },
            PureExpr::Binary {
                op,
                lhs,
                rhs,
                dtype,
            } => PureExpr::Binary {
                op: *op,
                lhs: Box::new(self.clone_pure(lhs)),
                rhs: Box::new(self.clone_pure(rhs)),
                dtype: *dtype,
            },
            PureExpr::Math { op, args, dtype } => PureExpr::Math {
                op: *op,
                args: args.iter().map(|a| self.clone_pure(a)).collect(),
                dtype: *dtype,
            },
            PureExpr::Fma { a, b, c, dtype } => PureExpr::Fma {
                a: Box::new(self.clone_pure(a)),
                b: Box::new(self.clone_pure(b)),
                c: Box::new(self.clone_pure(c)),
                dtype: *dtype,
            },
            PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
                arg: Box::new(self.clone_pure(arg)),
                repr: *repr,
                dtype: *dtype,
            },
            PureExpr::Cast { arg, from, to } => PureExpr::Cast {
                arg: Box::new(self.clone_pure(arg)),
                from: *from,
                to: *to,
            },
            PureExpr::Bitcast { arg, to } => PureExpr::Bitcast {
                arg: Box::new(self.clone_pure(arg)),
                to: *to,
            },
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                dtype,
            } => PureExpr::Select {
                cond: Box::new(self.clone_pure(cond)),
                then_val: Box::new(self.clone_pure(then_val)),
                else_val: Box::new(self.clone_pure(else_val)),
                dtype: *dtype,
            },
        }
    }

    fn clone_sym(&self, sym: &SymExpr) -> SymExpr {
        match sym {
            SymExpr::Const(c) => SymExpr::Const(*c),
            SymExpr::Param(v) => SymExpr::Param(*self.val_map.get(v).unwrap_or(v)),
            SymExpr::Axis(a) => SymExpr::Axis(*self.axis_map.get(a).unwrap_or(a)),
            SymExpr::Extent { tensor, axis } => SymExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            },
            SymExpr::Add(a, b) => SymExpr::Add(Box::new(self.clone_sym(a)), Box::new(self.clone_sym(b))),
            SymExpr::Sub(a, b) => SymExpr::Sub(Box::new(self.clone_sym(a)), Box::new(self.clone_sym(b))),
            SymExpr::Mul(a, b) => SymExpr::Mul(Box::new(self.clone_sym(a)), Box::new(self.clone_sym(b))),
            SymExpr::FloorDiv(a, b) => {
                SymExpr::FloorDiv(Box::new(self.clone_sym(a)), Box::new(self.clone_sym(b)))
            }
            SymExpr::CeilDiv(a, b) => {
                SymExpr::CeilDiv(Box::new(self.clone_sym(a)), Box::new(self.clone_sym(b)))
            }
            SymExpr::Min(a, b) => SymExpr::Min(Box::new(self.clone_sym(a)), Box::new(self.clone_sym(b))),
            SymExpr::Max(a, b) => SymExpr::Max(Box::new(self.clone_sym(a)), Box::new(self.clone_sym(b))),
        }
    }

    pub(crate) fn clone_stmts(
        &mut self,
        stmts: &[(StmtId, Stmt)],
        scope: ControlScopeId,
    ) -> Vec<(StmtId, Stmt)> {
        let mut out = Vec::with_capacity(stmts.len());
        for (_, stmt) in stmts {
            let sid = self.id_gen.fresh_stmt();
            let cloned = match stmt {
                Stmt::Let { dst, dtype, expr } => {
                    let new_dst = self.id_gen.fresh_val();
                    let new_expr = self.clone_pure(expr);
                    self.val_map.insert(*dst, new_dst);
                    Stmt::Let {
                        dst: new_dst,
                        dtype: *dtype,
                        expr: new_expr,
                    }
                }
                Stmt::DivRem {
                    dst,
                    is_rem,
                    lhs,
                    rhs,
                    dtype,
                } => {
                    let new_dst = self.id_gen.fresh_val();
                    let new_lhs = self.clone_pure(lhs);
                    let new_rhs = self.clone_pure(rhs);
                    self.val_map.insert(*dst, new_dst);
                    Stmt::DivRem {
                        dst: new_dst,
                        is_rem: *is_rem,
                        lhs: new_lhs,
                        rhs: new_rhs,
                        dtype: *dtype,
                    }
                }
                Stmt::Load {
                    dst,
                    tensor,
                    indices,
                    dtype,
                    component,
                    ..
                } => {
                    let new_dst = self.id_gen.fresh_val();
                    self.val_map.insert(*dst, new_dst);
                    if self.zero_load_tid == Some(*tensor) {
                        Stmt::Let {
                            dst: new_dst,
                            dtype: *dtype,
                            expr: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                        }
                    } else {
                        Stmt::Load {
                            scope,
                            dst: new_dst,
                            tensor: *tensor,
                            indices: indices.iter().map(|i| self.clone_pure(i)).collect(),
                            dtype: *dtype,
                            component: *component,
                        }
                    }
                }
                Stmt::For {
                    domain,
                    axis,
                    start,
                    end,
                    step,
                    parallel,
                    carries,
                    body,
                } => {
                    let orig_kind = self
                        .work_domains
                        .iter()
                        .find(|wd| wd.id == *domain)
                        .map(|wd| (wd.kind, wd.has_observable_side_effect))
                        .unwrap_or((WorkDomainKind::AssociativeReduce, false));
                    let new_domain =
                        self.id_gen
                            .fresh_domain(self.work_domains, orig_kind.0, orig_kind.1);
                    let new_axis = self.id_gen.fresh_axis();
                    let new_scope = self.id_gen.fresh_scope();
                    let new_start = self.clone_sym(start);
                    let new_end = self.clone_sym(end);
                    let new_step = self.clone_sym(step);

                    // Pre-register carry ValIds so body can reference them.
                    let mut new_carries_init = Vec::with_capacity(carries.len());
                    for (cv, dt, init_e, next_e) in carries {
                        let new_cv = self.id_gen.fresh_val();
                        let cloned_init = self.clone_pure(init_e);
                        self.val_map.insert(*cv, new_cv);
                        new_carries_init.push((new_cv, *dt, cloned_init, next_e));
                    }
                    self.axis_map.insert(*axis, new_axis);
                    let new_body_stmts = self.clone_stmts(&body.stmts, new_scope);
                    let new_carries = new_carries_init
                        .into_iter()
                        .map(|(cv, dt, init_e, next_e)| (cv, dt, init_e, self.clone_pure(next_e)))
                        .collect();
                    Stmt::For {
                        domain: new_domain,
                        axis: new_axis,
                        start: new_start,
                        end: new_end,
                        step: new_step,
                        parallel: *parallel,
                        carries: new_carries,
                        body: Block {
                            scope: new_scope,
                            domain: new_domain,
                            params: Vec::new(),
                            stmts: new_body_stmts,
                            yields: Vec::new(),
                            local_scratches: Vec::new(),
                        },
                    }
                }
                Stmt::Store {
                    tensor,
                    indices,
                    value,
                    ..
                } => Stmt::Store {
                    scope,
                    tensor: *tensor,
                    indices: indices.iter().map(|i| self.clone_pure(i)).collect(),
                    value: self.clone_pure(value),
                },
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    let new_cond = self.clone_pure(cond);
                    let then_orig = self
                        .work_domains
                        .iter()
                        .find(|wd| wd.id == then_block.domain)
                        .map(|wd| (wd.kind, wd.has_observable_side_effect))
                        .unwrap_or((WorkDomainKind::StraightLine, false));
                    let else_orig = self
                        .work_domains
                        .iter()
                        .find(|wd| wd.id == else_block.domain)
                        .map(|wd| (wd.kind, wd.has_observable_side_effect))
                        .unwrap_or((WorkDomainKind::StraightLine, false));
                    let new_then_scope = self.id_gen.fresh_scope();
                    let new_then_dom =
                        self.id_gen
                            .fresh_domain(self.work_domains, then_orig.0, then_orig.1);
                    let new_else_scope = self.id_gen.fresh_scope();
                    let new_else_dom =
                        self.id_gen
                            .fresh_domain(self.work_domains, else_orig.0, else_orig.1);
                    let saved_vals = self.val_map.clone();
                    let new_then_stmts = self.clone_stmts(&then_block.stmts, new_then_scope);
                    let then_vals = self.val_map.clone();
                    self.val_map = saved_vals.clone();
                    let new_else_stmts = self.clone_stmts(&else_block.stmts, new_else_scope);
                    let else_vals = self.val_map.clone();
                    self.val_map = saved_vals;
                    let mut new_then_yields = Vec::with_capacity(then_block.yields.len());
                    let mut new_else_yields = Vec::with_capacity(else_block.yields.len());
                    let mut new_joins = Vec::with_capacity(joins.len());
                    for (rp, tv, ev) in joins {
                        let new_rp = match rp {
                            RegionParam::Scalar(v, dt) => {
                                let nv = self.id_gen.fresh_val();
                                self.val_map.insert(*v, nv);
                                RegionParam::Scalar(nv, *dt)
                            }
                            other => other.clone(),
                        };
                        let clone_rv = |rv: &RegionValue, vm: &HashMap<ValId, ValId>| -> RegionValue {
                            match rv {
                                RegionValue::Scalar(e, dt) => {
                                    let saved = self.val_map.clone();
                                    // Temporary lookup using branch val_map.
                                    let mut tmp_map = saved;
                                    for (&k, &v) in vm {
                                        tmp_map.insert(k, v);
                                    }
                                    fn remap_p(
                                        expr: &PureExpr,
                                        vm: &HashMap<ValId, ValId>,
                                        am: &HashMap<AxisId, AxisId>,
                                        aem: &HashMap<AxisId, PureExpr>,
                                    ) -> PureExpr {
                                        match expr {
                                            PureExpr::Val(v) => PureExpr::Val(*vm.get(v).unwrap_or(v)),
                                            PureExpr::Axis(a) => {
                                                if let Some(replacement) = aem.get(a) {
                                                    replacement.clone()
                                                } else {
                                                    PureExpr::Axis(*am.get(a).unwrap_or(a))
                                                }
                                            }
                                            PureExpr::Const(c) => PureExpr::Const(*c),
                                            PureExpr::Extent { tensor, axis } => PureExpr::Extent {
                                                tensor: *tensor,
                                                axis: *axis,
                                            },
                                            PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
                                                op: *op,
                                                arg: Box::new(remap_p(arg, vm, am, aem)),
                                                dtype: *dtype,
                                            },
                                            PureExpr::Binary { op, lhs, rhs, dtype } => PureExpr::Binary {
                                                op: *op,
                                                lhs: Box::new(remap_p(lhs, vm, am, aem)),
                                                rhs: Box::new(remap_p(rhs, vm, am, aem)),
                                                dtype: *dtype,
                                            },
                                            PureExpr::Math { op, args, dtype } => PureExpr::Math {
                                                op: *op,
                                                args: args.iter().map(|a| remap_p(a, vm, am, aem)).collect(),
                                                dtype: *dtype,
                                            },
                                            PureExpr::Fma { a, b, c, dtype } => PureExpr::Fma {
                                                a: Box::new(remap_p(a, vm, am, aem)),
                                                b: Box::new(remap_p(b, vm, am, aem)),
                                                c: Box::new(remap_p(c, vm, am, aem)),
                                                dtype: *dtype,
                                            },
                                            PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
                                                arg: Box::new(remap_p(arg, vm, am, aem)),
                                                repr: *repr,
                                                dtype: *dtype,
                                            },
                                            PureExpr::Cast { arg, from, to } => PureExpr::Cast {
                                                arg: Box::new(remap_p(arg, vm, am, aem)),
                                                from: *from,
                                                to: *to,
                                            },
                                            PureExpr::Bitcast { arg, to } => PureExpr::Bitcast {
                                                arg: Box::new(remap_p(arg, vm, am, aem)),
                                                to: *to,
                                            },
                                            PureExpr::Select { cond, then_val, else_val, dtype } => PureExpr::Select {
                                                cond: Box::new(remap_p(cond, vm, am, aem)),
                                                then_val: Box::new(remap_p(then_val, vm, am, aem)),
                                                else_val: Box::new(remap_p(else_val, vm, am, aem)),
                                                dtype: *dtype,
                                            },
                                        }
                                    }
                                    RegionValue::Scalar(remap_p(e, &tmp_map, &self.axis_map, &self.axis_expr_map), *dt)
                                }
                                other => other.clone(),
                            }
                        };
                        let new_tv = clone_rv(tv, &then_vals);
                        let new_ev = clone_rv(ev, &else_vals);
                        if !then_block.yields.is_empty() {
                            new_then_yields.push(new_tv.clone());
                        }
                        if !else_block.yields.is_empty() {
                            new_else_yields.push(new_ev.clone());
                        }
                        new_joins.push((new_rp, new_tv, new_ev));
                    }
                    Stmt::If {
                        cond: new_cond,
                        then_block: Block {
                            scope: new_then_scope,
                            domain: new_then_dom,
                            params: Vec::new(),
                            stmts: new_then_stmts,
                            yields: new_then_yields,
                            local_scratches: Vec::new(),
                        },
                        else_block: Block {
                            scope: new_else_scope,
                            domain: new_else_dom,
                            params: Vec::new(),
                            stmts: new_else_stmts,
                            yields: new_else_yields,
                            local_scratches: Vec::new(),
                        },
                        joins: new_joins,
                    }
                }
                Stmt::Check { cond, code } => Stmt::Check {
                    cond: self.clone_pure(cond),
                    code: *code,
                },
                other => other.clone(),
            };
            out.push((sid, cloned));
        }
        out
    }
}

fn pure_has_axis(expr: &PureExpr) -> bool {
    match expr {
        PureExpr::Axis(_) => true,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_has_axis(arg),
        PureExpr::Binary { lhs, rhs, .. } => pure_has_axis(lhs) || pure_has_axis(rhs),
        PureExpr::Math { args, .. } => args.iter().any(pure_has_axis),
        PureExpr::Fma { a, b, c, .. } => pure_has_axis(a) || pure_has_axis(b) || pure_has_axis(c),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => pure_has_axis(cond) || pure_has_axis(then_val) || pure_has_axis(else_val),
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
    }
}

fn collect_defined_vals_in_stmts(stmts: &[(StmtId, Stmt)], out: &mut HashSet<ValId>) {
    for (_, s) in stmts {
        match s {
            Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } | Stmt::Load { dst, .. } => {
                out.insert(*dst);
            }
            Stmt::Atomic { dst_val, .. } => {
                out.insert(*dst_val);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (rp, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = *rp {
                        out.insert(v);
                    }
                }
                collect_defined_vals_in_stmts(&then_block.stmts, out);
                collect_defined_vals_in_stmts(&else_block.stmts, out);
            }
            Stmt::For { carries, body, .. } => {
                for (v, _, _, _) in carries {
                    out.insert(*v);
                }
                collect_defined_vals_in_stmts(&body.stmts, out);
            }
            Stmt::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                for (v, _, _, _) in carries {
                    out.insert(*v);
                }
                collect_defined_vals_in_stmts(&cond_block.stmts, out);
                collect_defined_vals_in_stmts(&body.stmts, out);
            }
            Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

pub(crate) fn collect_work_domains_in_stmts(stmts: &[(StmtId, Stmt)], out: &mut HashSet<WorkDomainId>) {
    for (_, s) in stmts {
        match s {
            Stmt::For { domain, body, .. } => {
                out.insert(*domain);
                out.insert(body.domain);
                collect_work_domains_in_stmts(&body.stmts, out);
            }
            Stmt::While {
                domain,
                cond_block,
                body,
                ..
            } => {
                out.insert(*domain);
                out.insert(cond_block.domain);
                out.insert(body.domain);
                collect_work_domains_in_stmts(&cond_block.stmts, out);
                collect_work_domains_in_stmts(&body.stmts, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                out.insert(then_block.domain);
                out.insert(else_block.domain);
                collect_work_domains_in_stmts(&then_block.stmts, out);
                collect_work_domains_in_stmts(&else_block.stmts, out);
            }
            _ => {}
        }
    }
}

fn sym_expr_to_pure_i32(sym: &SymExpr) -> Option<PureExpr> {
    match sym {
        SymExpr::Const(c) => i32::try_from(*c)
            .ok()
            .map(|v| PureExpr::Const(ReferenceScalar::I32(v))),
        SymExpr::Param(v) => Some(PureExpr::Val(*v)),
        SymExpr::Axis(a) => Some(PureExpr::Axis(*a)),
        SymExpr::Extent { tensor, axis } => Some(PureExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        }),
        SymExpr::Add(a, b) => Some(PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(sym_expr_to_pure_i32(a)?),
            rhs: Box::new(sym_expr_to_pure_i32(b)?),
            dtype: DType::I32,
        }),
        SymExpr::Sub(a, b) => Some(PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs: Box::new(sym_expr_to_pure_i32(a)?),
            rhs: Box::new(sym_expr_to_pure_i32(b)?),
            dtype: DType::I32,
        }),
        SymExpr::Mul(a, b) => Some(PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(sym_expr_to_pure_i32(a)?),
            rhs: Box::new(sym_expr_to_pure_i32(b)?),
            dtype: DType::I32,
        }),
        SymExpr::Min(a, b) => Some(PureExpr::Binary {
            op: PureBinaryOp::Min,
            lhs: Box::new(sym_expr_to_pure_i32(a)?),
            rhs: Box::new(sym_expr_to_pure_i32(b)?),
            dtype: DType::I32,
        }),
        SymExpr::Max(a, b) => Some(PureExpr::Binary {
            op: PureBinaryOp::Max,
            lhs: Box::new(sym_expr_to_pure_i32(a)?),
            rhs: Box::new(sym_expr_to_pure_i32(b)?),
            dtype: DType::I32,
        }),
        SymExpr::FloorDiv(_, _) | SymExpr::CeilDiv(_, _) => None,
    }
}

/// Verify that `stmts` does not load any tensor in `forbidden`, with the single
/// optional exception of `Load(zero_init_s, [Axis(i_ax), Axis(j_ax)])` when `S`
/// is zero-initialized before the score loop.
fn loads_are_alias_free(
    stmts: &[(StmtId, Stmt)],
    forbidden: &HashSet<TensorId>,
    allowed_zero_s: Option<(TensorId, AxisId, AxisId)>,
) -> bool {
    for (_, s) in stmts {
        match s {
            Stmt::Load {
                tensor,
                indices,
                component,
                ..
            } => {
                if forbidden.contains(tensor) {
                    let is_allowed_zero_s = allowed_zero_s.is_some_and(|(s_tid, a_i, a_j)| {
                        *tensor == s_tid
                            && component.is_none()
                            && indices.len() == 2
                            && is_axis_expr(&indices[0], a_i)
                            && is_axis_expr(&indices[1], a_j)
                    });
                    if !is_allowed_zero_s {
                        return false;
                    }
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if !loads_are_alias_free(&then_block.stmts, forbidden, allowed_zero_s)
                    || !loads_are_alias_free(&else_block.stmts, forbidden, allowed_zero_s)
                {
                    return false;
                }
            }
            Stmt::For { body, .. } => {
                if !loads_are_alias_free(&body.stmts, forbidden, allowed_zero_s) {
                    return false;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if !loads_are_alias_free(&cond_block.stmts, forbidden, allowed_zero_s)
                    || !loads_are_alias_free(&body.stmts, forbidden, allowed_zero_s)
                {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Emit a NaN-safe `exp(lhs - rhs)` guarded against `-inf - (-inf) -> NaN`:
/// `rhs == -inf => 0.0`, and optionally `lhs == -inf => 0.0`.
fn emit_safe_exp_sub(
    out: &mut Vec<(StmtId, Stmt)>,
    id_gen: &mut IdGen,
    lhs: PureExpr,
    rhs: PureExpr,
    rhs_is_neg_inf: ValId,
    guard_lhs_neg_inf: bool,
) -> ValId {
    let sub_val = id_gen.fresh_val();
    out.push((
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: sub_val,
            dtype: DType::F32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Sub,
                lhs: Box::new(lhs.clone()),
                rhs: Box::new(rhs),
                dtype: DType::F32,
            },
        },
    ));
    let raw_exp = id_gen.fresh_val();
    out.push((
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: raw_exp,
            dtype: DType::F32,
            expr: PureExpr::Math {
                op: PureMathOp::Exp,
                args: vec![PureExpr::Val(sub_val)],
                dtype: DType::F32,
            },
        },
    ));
    let zero_f32 = PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()));
    let guarded_lhs = if guard_lhs_neg_inf {
        let lhs_is_neg_inf = id_gen.fresh_val();
        out.push((
            id_gen.fresh_stmt(),
            Stmt::Let {
                dst: lhs_is_neg_inf,
                dtype: DType::Bool,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(lhs),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                        f32::NEG_INFINITY.to_bits(),
                    ))),
                    dtype: DType::Bool,
                },
            },
        ));
        let sel = id_gen.fresh_val();
        out.push((
            id_gen.fresh_stmt(),
            Stmt::Let {
                dst: sel,
                dtype: DType::F32,
                expr: PureExpr::Select {
                    cond: Box::new(PureExpr::Val(lhs_is_neg_inf)),
                    then_val: Box::new(zero_f32.clone()),
                    else_val: Box::new(PureExpr::Val(raw_exp)),
                    dtype: DType::F32,
                },
            },
        ));
        sel
    } else {
        raw_exp
    };
    let final_val = id_gen.fresh_val();
    out.push((
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: final_val,
            dtype: DType::F32,
            expr: PureExpr::Select {
                cond: Box::new(PureExpr::Val(rhs_is_neg_inf)),
                then_val: Box::new(zero_f32),
                else_val: Box::new(PureExpr::Val(guarded_lhs)),
                dtype: DType::F32,
            },
        },
    ));
    final_val
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScaleSign {
    NonNegative,
    Runtime,
}

/// Try to match and stream an online-softmax span update starting at `stmts[start_idx]`.
/// Returns `Some((consumed_len, replacement_stmts))` on success.
fn try_match_online_softmax_span(
    stmts: &[(StmtId, Stmt)],
    start_idx: usize,
    tensors: &[TensorDecl],
    global_graph: &TensorUseGraph,
    work_domains: &mut Vec<WorkDomainRecord>,
    id_gen: &mut IdGen,
    parent_scope: ControlScopeId,
) -> Option<(usize, Vec<(StmtId, Stmt)>)> {
    let mut cursor = start_idx;
    let mut dead_tids: Vec<TensorId> = Vec::new();
    let mut expected_s: Option<TensorId> = None;
    let mut s_is_zero_init = false;

    // Optional: `for i, j: S0[i, j] = 0.0` followed by `for i, j: S[i, j] = S0[i, j]`,
    // OR direct `for i, j: S[i, j] = 0.0`.
    if let Some((t0, m0, k0)) = match_zero_fill_2d(&stmts[cursor].1, tensors) {
        if cursor + 1 < stmts.len() {
            if let Some(t1) = match_copy_2d(&stmts[cursor + 1].1, tensors, t0, &m0, &k0) {
                dead_tids.push(t0);
                expected_s = Some(t1);
                s_is_zero_init = true;
                cursor += 2;
            } else {
                expected_s = Some(t0);
                s_is_zero_init = true;
                cursor += 1;
            }
        } else {
            return None;
        }
    }

    // Need at least 9 remaining loops:
    // score, rowmax, m2, exp, a, rowsum, l_update, acc_rescale, value_accum, m_commit (10 loops).
    if cursor + 10 > stmts.len() {
        return None;
    }

    let score = match_score_loop(&stmts[cursor].1, tensors, expected_s)?;
    let s_tid = score.s_tid;
    dead_tids.push(s_tid);
    cursor += 1;

    // Optional non-empty check emitted by `lower_reduce` before `FirstElement` max reduction:
    // `Let { dst: v, expr: Extent(S, 1) > 0 }; Check { cond: Val(v), code }`
    // Always preserved before the streamed loop so dynamic `K == 0` keeps its trap!
    let mut preserved_check: Option<(u32, (StmtId, Stmt), (StmtId, Stmt))> = None;
    if cursor + 1 < stmts.len() {
        if let (
            Stmt::Let {
                dst: chk_val,
                expr:
                    PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs,
                        rhs,
                        ..
                    },
                ..
            },
            Stmt::Check {
                cond: PureExpr::Val(c),
                code,
            },
        ) = (&stmts[cursor].1, &stmts[cursor + 1].1)
        {
            if c == chk_val
                && matches!(lhs.as_ref(), PureExpr::Extent { tensor, axis: 1 } if *tensor == s_tid)
                && matches!(rhs.as_ref(), PureExpr::Const(ReferenceScalar::I32(0)))
            {
                preserved_check = Some((*code, stmts[cursor].clone(), stmts[cursor + 1].clone()));
                cursor += 2;
            }
        }
    }
    if cursor + 9 > stmts.len() {
        return None;
    }

    let rmax_tid = match_rowmax_loop(&stmts[cursor].1, tensors, s_tid, &score.m_ext, &score.k_ext)?;
    dead_tids.push(rmax_tid);
    cursor += 1;

    let (m_tid, m2_tid, scale) = match_m2_loop(&stmts[cursor].1, tensors, rmax_tid, &score.m_ext)?;
    dead_tids.push(m2_tid);
    cursor += 1;

    if !match_exp_scores_loop(&stmts[cursor].1, s_tid, m2_tid, &scale, &score.m_ext, &score.k_ext) {
        return None;
    }
    cursor += 1;

    let a_tid = match_carry_factor_loop(&stmts[cursor].1, tensors, m_tid, m2_tid, &score.m_ext)?;
    dead_tids.push(a_tid);
    cursor += 1;

    let rsum_tid = match_rowsum_loop(&stmts[cursor].1, tensors, s_tid, &score.m_ext, &score.k_ext)?;
    dead_tids.push(rsum_tid);
    cursor += 1;

    let l_tid = match_l_update_loop(&stmts[cursor].1, a_tid, rsum_tid, &score.m_ext)?;
    cursor += 1;

    let (acc_tid, w_ext) = match_acc_rescale_loop(&stmts[cursor].1, a_tid, &score.m_ext)?;
    cursor += 1;

    let val_accum = match_value_accum_loop(
        &stmts[cursor].1,
        s_tid,
        acc_tid,
        &score.m_ext,
        &score.k_ext,
        &w_ext,
    )?;
    cursor += 1;

    if !match_m_commit_loop(&stmts[cursor].1, m_tid, m2_tid, &score.m_ext) {
        return None;
    }
    cursor += 1;

    // Verify state tensors are pairwise distinct and distinct from dead temps.
    if m_tid == l_tid || m_tid == acc_tid || l_tid == acc_tid {
        return None;
    }
    if dead_tids.contains(&m_tid) || dead_tids.contains(&l_tid) || dead_tids.contains(&acc_tid) {
        return None;
    }

    // Verify score body and value body never read `m`, `l`, `acc`, or any dead temp
    // (which streaming mutates early or eliminates).
    let mut forbidden_reads: HashSet<TensorId> = dead_tids.iter().copied().collect();
    forbidden_reads.insert(m_tid);
    forbidden_reads.insert(l_tid);
    forbidden_reads.insert(acc_tid);
    let allowed_zero_s = s_is_zero_init.then_some((s_tid, score.i_axis, score.j_axis));
    if !loads_are_alias_free(&score.body_stmts, &forbidden_reads, allowed_zero_s) {
        return None;
    }
    if !loads_are_alias_free(&val_accum.v_stmts, &forbidden_reads, None) {
        return None;
    }

    // Verify scale is span-invariant and classify its sign.
    // `max_j(S[i, j] * scale) == max_j(S[i, j]) * scale` holds iff `scale >= 0`.
    // Reject constant negative/NaN scale; for runtime scalar `scale`, emit a
    // zero-scratch `if scale >= 0.0` dispatch with exact negative-scale fallback.
    let scale_sign = if let Some(ref sc) = scale {
        if pure_has_axis(sc) {
            return None;
        }
        let mut span_defined_vals = HashSet::new();
        collect_defined_vals_in_stmts(&stmts[start_idx..cursor], &mut span_defined_vals);
        let mut sc_vals = HashSet::new();
        collect_vals_in_pure(sc, &mut sc_vals);
        if sc_vals.iter().any(|v| span_defined_vals.contains(v)) {
            return None;
        }
        let mut sc_extents = HashSet::new();
        collect_extent_referenced_tensors_in_pure(sc, &mut sc_extents);
        if sc_extents.iter().any(|t| dead_tids.contains(t)) {
            return None;
        }
        if let PureExpr::Const(ReferenceScalar::F32(bits)) = sc {
            let v = f32::from_bits(*bits);
            if v >= 0.0 && !v.is_nan() {
                ScaleSign::NonNegative
            } else {
                return None;
            }
        } else {
            ScaleSign::Runtime
        }
    } else {
        ScaleSign::NonNegative
    };

    // Verify EVERY dead scratch tensor is non-escaped and referenced ONLY inside `stmts[start_idx..cursor]`.
    let mut local_refs = HashMap::new();
    for (_, s) in &stmts[start_idx..cursor] {
        count_tensor_refs_in_stmt(s, &mut local_refs);
    }
    for tid in &dead_tids {
        if global_graph.escaped.contains(tid) {
            return None;
        }
        let local_c = local_refs.get(tid).copied().unwrap_or(0);
        let global_c = global_graph.ref_counts.get(tid).copied().unwrap_or(0);
        if local_c != global_c {
            return None;
        }
    }

    // Pre-check k_ext convertibility for the post-loop all-`-inf` finalizer
    // before mutating `work_domains`.
    let k_nonempty_pure = if matches!(score.k_ext, SymExpr::Const(_)) {
        None
    } else {
        Some(sym_expr_to_pure_i32(&score.k_ext)?)
    };
    let final_m_ext = score.m_ext.clone();
    let final_k_ext = score.k_ext.clone();
    let final_w_ext = w_ext.clone();

    // Build preserved non-empty Check (if present) before mutating `work_domains`.
    let mut replacements: Vec<(StmtId, Stmt)> = Vec::new();
    if let Some((code, orig_let, orig_chk)) = preserved_check {
        let s_ext1_matches = tensors
            .get(s_tid.0 as usize)
            .and_then(|d| d.view.extents.get(1))
            .is_some_and(|e| e == &score.k_ext);
        if s_ext1_matches {
            let k_pure = sym_expr_to_pure_i32(&score.k_ext)?;
            let chk_v = id_gen.fresh_val();
            replacements.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: chk_v,
                    dtype: DType::Bool,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs: Box::new(k_pure),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                        dtype: DType::Bool,
                    },
                },
            ));
            replacements.push((
                id_gen.fresh_stmt(),
                Stmt::Check {
                    cond: PureExpr::Val(chk_v),
                    code,
                },
            ));
        } else {
            replacements.push(orig_let);
            replacements.push(orig_chk);
        }
    }

    // AS-48: Prune all replaced dead WorkDomainRecords directly inside `opt.rs`.
    let mut replaced_domains = HashSet::new();
    collect_work_domains_in_stmts(&stmts[start_idx..cursor], &mut replaced_domains);
    work_domains.retain(|wd| !replaced_domains.contains(&wd.id));

    // Helper: build the fast `for k in 0..K: for i in 0..M:` streaming loop (valid for `scale >= 0`).
    let build_fast_k_outer = |work_domains: &mut Vec<WorkDomainRecord>,
                              id_gen: &mut IdGen|
     -> (StmtId, Stmt) {
        let k_axis = id_gen.fresh_axis();
        let i_axis = id_gen.fresh_axis();
        let w_axis = id_gen.fresh_axis();

        let k_scope = id_gen.fresh_scope();
        let i_scope = id_gen.fresh_scope();
        let w_scope = id_gen.fresh_scope();

        let k_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);
        let i_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);
        let w_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);

        let mut i_stmts: Vec<(StmtId, Stmt)> = Vec::new();

        // 1. Clone score computation body with `i_score -> i_axis`, `j_score -> k_axis`,
        //    replacing `Load(S, [i, j])` with `0.0` when `s_is_zero_init`.
        let dot_expr = {
            let mut cloner = Cloner {
                id_gen,
                work_domains,
                val_map: HashMap::new(),
                axis_map: HashMap::from([(score.i_axis, i_axis), (score.j_axis, k_axis)]),
                axis_expr_map: HashMap::new(),
                zero_load_tid: s_is_zero_init.then_some(s_tid),
            };
            let cloned_score_stmts = cloner.clone_stmts(&score.body_stmts, i_scope);
            i_stmts.extend(cloned_score_stmts);
            cloner.clone_pure(&score.score_val)
        };

        // 2. scaled = dot * scale (if scale present)
        let scaled_expr = if let Some(ref sc) = scale {
            let v = id_gen.fresh_val();
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: v,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(dot_expr),
                        rhs: Box::new(sc.clone()),
                        dtype: DType::F32,
                    },
                },
            ));
            PureExpr::Val(v)
        } else {
            dot_expr
        };

        // 3. m_old = Load(m, [i])
        let m_old = id_gen.fresh_val();
        i_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Load {
                scope: i_scope,
                dst: m_old,
                tensor: m_tid,
                indices: vec![PureExpr::Axis(i_axis)],
                dtype: DType::F32,
                component: None,
            },
        ));

        // 4. m_new = max(m_old, scaled)
        let m_new = id_gen.fresh_val();
        i_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Let {
                dst: m_new,
                dtype: DType::F32,
                expr: PureExpr::Math {
                    op: PureMathOp::Max,
                    args: vec![PureExpr::Val(m_old), scaled_expr.clone()],
                    dtype: DType::F32,
                },
            },
        ));

        // 5. NaN-safe `-inf - (-inf)` guards for `p` and `carry`
        let m_new_is_neg_inf = id_gen.fresh_val();
        i_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Let {
                dst: m_new_is_neg_inf,
                dtype: DType::Bool,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(PureExpr::Val(m_new)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                        f32::NEG_INFINITY.to_bits(),
                    ))),
                    dtype: DType::Bool,
                },
            },
        ));
        let p_val = emit_safe_exp_sub(
            &mut i_stmts,
            id_gen,
            scaled_expr,
            PureExpr::Val(m_new),
            m_new_is_neg_inf,
            false,
        );
        let carry_val = emit_safe_exp_sub(
            &mut i_stmts,
            id_gen,
            PureExpr::Val(m_old),
            PureExpr::Val(m_new),
            m_new_is_neg_inf,
            true,
        );

        // 7. l[i] = fma(l[i], carry, p)
        let l_old = id_gen.fresh_val();
        i_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Load {
                scope: i_scope,
                dst: l_old,
                tensor: l_tid,
                indices: vec![PureExpr::Axis(i_axis)],
                dtype: DType::F32,
                component: None,
            },
        ));
        let l_new = id_gen.fresh_val();
        i_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Let {
                dst: l_new,
                dtype: DType::F32,
                expr: PureExpr::Fma {
                    a: Box::new(PureExpr::Val(l_old)),
                    b: Box::new(PureExpr::Val(carry_val)),
                    c: Box::new(PureExpr::Val(p_val)),
                    dtype: DType::F32,
                },
            },
        ));
        i_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Store {
                scope: i_scope,
                tensor: l_tid,
                indices: vec![PureExpr::Axis(i_axis)],
                value: PureExpr::Val(l_new),
            },
        ));

        // 8. for w in 0..W: acc[i, w] = fma(p, v_expr(k, w), acc[i, w] * carry)
        let mut w_stmts: Vec<(StmtId, Stmt)> = Vec::new();
        let v_val_expr = {
            let mut cloner = Cloner {
                id_gen,
                work_domains,
                val_map: HashMap::new(),
                axis_map: HashMap::from([
                    (val_accum.k_axis, k_axis),
                    (val_accum.i_axis, i_axis),
                    (val_accum.w_axis, w_axis),
                ]),
                axis_expr_map: HashMap::new(),
                zero_load_tid: None,
            };
            let cloned_v = cloner.clone_stmts(&val_accum.v_stmts, w_scope);
            w_stmts.extend(cloned_v);
            cloner.clone_pure(&val_accum.v_expr)
        };
        let acc_old = id_gen.fresh_val();
        w_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Load {
                scope: w_scope,
                dst: acc_old,
                tensor: acc_tid,
                indices: vec![PureExpr::Axis(i_axis), PureExpr::Axis(w_axis)],
                dtype: DType::F32,
                component: None,
            },
        ));
        let acc_scaled = id_gen.fresh_val();
        w_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Let {
                dst: acc_scaled,
                dtype: DType::F32,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Val(acc_old)),
                    rhs: Box::new(PureExpr::Val(carry_val)),
                    dtype: DType::F32,
                },
            },
        ));
        let acc_new = id_gen.fresh_val();
        w_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Let {
                dst: acc_new,
                dtype: DType::F32,
                expr: PureExpr::Fma {
                    a: Box::new(PureExpr::Val(p_val)),
                    b: Box::new(v_val_expr),
                    c: Box::new(PureExpr::Val(acc_scaled)),
                    dtype: DType::F32,
                },
            },
        ));
        w_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Store {
                scope: w_scope,
                tensor: acc_tid,
                indices: vec![PureExpr::Axis(i_axis), PureExpr::Axis(w_axis)],
                value: PureExpr::Val(acc_new),
            },
        ));
        i_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::For {
                domain: w_domain,
                axis: w_axis,
                start: SymExpr::Const(0),
                end: w_ext.clone(),
                step: SymExpr::Const(1),
                parallel: false,
                carries: Vec::new(),
                body: Block {
                    scope: w_scope,
                    domain: w_domain,
                    params: Vec::new(),
                    stmts: w_stmts,
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
            },
        ));

        // 9. Store(m, [i], m_new)
        i_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Store {
                scope: i_scope,
                tensor: m_tid,
                indices: vec![PureExpr::Axis(i_axis)],
                value: PureExpr::Val(m_new),
            },
        ));

        let i_for = (
            id_gen.fresh_stmt(),
            Stmt::For {
                domain: i_domain,
                axis: i_axis,
                start: SymExpr::Const(0),
                end: score.m_ext.clone(),
                step: SymExpr::Const(1),
                parallel: false,
                carries: Vec::new(),
                body: Block {
                    scope: i_scope,
                    domain: i_domain,
                    params: Vec::new(),
                    stmts: i_stmts,
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
            },
        );

        (
            id_gen.fresh_stmt(),
            Stmt::For {
                domain: k_domain,
                axis: k_axis,
                start: SymExpr::Const(0),
                end: score.k_ext.clone(),
                step: SymExpr::Const(1),
                parallel: false,
                carries: Vec::new(),
                body: Block {
                    scope: k_scope,
                    domain: k_domain,
                    params: Vec::new(),
                    stmts: vec![i_for],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
            },
        )
    };

    let _ = parent_scope;
    let fast_k_for = build_fast_k_outer(work_domains, id_gen);

    match scale_sign {
        ScaleSign::NonNegative => {
            replacements.push(fast_k_for);
        }
        ScaleSign::Runtime => {
            let sc = scale.as_ref().expect("Runtime scale sign implies Some(scale)");
            // Build zero-scratch 2-pass `for i in 0..M:` fallback for `scale < 0.0` (or NaN):
            //   Pass 1: `rowmax = max_k(dot)` -> `m2 = max(m_init, rowmax * scale)`
            //   Rescale `l[i]` and `acc[i, w]` once by `a = exp(m_init - m2)` and commit `m[i] = m2`.
            //   Pass 2: `for k in 0..K`: `p = exp(dot * scale - m2)`, `l[i] += p`, `acc[i, w] += p * V[k, w]`.
            // Computing `exp(dot * scale - m2)` directly matches source overflow/NaN
            // semantics bit-for-bit (avoiding `m_run` post-rescale overflow divergence).
            let i_axis = id_gen.fresh_axis();
            let k1_axis = id_gen.fresh_axis();
            let k2_axis = id_gen.fresh_axis();
            let w_rescale_axis = id_gen.fresh_axis();
            let w_accum_axis = id_gen.fresh_axis();

            let i_scope = id_gen.fresh_scope();
            let k1_scope = id_gen.fresh_scope();
            let k2_scope = id_gen.fresh_scope();
            let w_rescale_scope = id_gen.fresh_scope();
            let w_accum_scope = id_gen.fresh_scope();

            let i_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);
            let k1_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);
            let k2_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);
            let w_rescale_domain =
                id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);
            let w_accum_domain =
                id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);

            let mut i_stmts: Vec<(StmtId, Stmt)> = Vec::new();
            let m_init_i = id_gen.fresh_val();
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Load {
                    scope: i_scope,
                    dst: m_init_i,
                    tensor: m_tid,
                    indices: vec![PureExpr::Axis(i_axis)],
                    dtype: DType::F32,
                    component: None,
                },
            ));

            // Pass 1: `rowmax = max_k(dot(i, k))`
            let rowmax_carry = id_gen.fresh_val();
            let mut k1_stmts: Vec<(StmtId, Stmt)> = Vec::new();
            let dot1_expr = {
                let mut cloner = Cloner {
                    id_gen,
                    work_domains,
                    val_map: HashMap::new(),
                    axis_map: HashMap::from([(score.i_axis, i_axis), (score.j_axis, k1_axis)]),
                    axis_expr_map: HashMap::new(),
                    zero_load_tid: s_is_zero_init.then_some(s_tid),
                };
                let cloned_score_stmts = cloner.clone_stmts(&score.body_stmts, k1_scope);
                k1_stmts.extend(cloned_score_stmts);
                cloner.clone_pure(&score.score_val)
            };
            let rowmax_next = id_gen.fresh_val();
            k1_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: rowmax_next,
                    dtype: DType::F32,
                    expr: PureExpr::Math {
                        op: PureMathOp::Max,
                        args: vec![PureExpr::Val(rowmax_carry), dot1_expr],
                        dtype: DType::F32,
                    },
                },
            ));
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::For {
                    domain: k1_domain,
                    axis: k1_axis,
                    start: SymExpr::Const(0),
                    end: score.k_ext.clone(),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![(
                        rowmax_carry,
                        DType::F32,
                        PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())),
                        PureExpr::Val(rowmax_next),
                    )],
                    body: Block {
                        scope: k1_scope,
                        domain: k1_domain,
                        params: Vec::new(),
                        stmts: k1_stmts,
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                },
            ));

            // `m2 = max(m_init_i, rowmax * scale)`, `a = exp(m_init_i - m2)`
            let rowmax_scaled = id_gen.fresh_val();
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: rowmax_scaled,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Val(rowmax_carry)),
                        rhs: Box::new(sc.clone()),
                        dtype: DType::F32,
                    },
                },
            ));
            let m2_val = id_gen.fresh_val();
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: m2_val,
                    dtype: DType::F32,
                    expr: PureExpr::Math {
                        op: PureMathOp::Max,
                        args: vec![PureExpr::Val(m_init_i), PureExpr::Val(rowmax_scaled)],
                        dtype: DType::F32,
                    },
                },
            ));
            let a_diff = id_gen.fresh_val();
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: a_diff,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Sub,
                        lhs: Box::new(PureExpr::Val(m_init_i)),
                        rhs: Box::new(PureExpr::Val(m2_val)),
                        dtype: DType::F32,
                    },
                },
            ));
            let a_val = id_gen.fresh_val();
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: a_val,
                    dtype: DType::F32,
                    expr: PureExpr::Math {
                        op: PureMathOp::Exp,
                        args: vec![PureExpr::Val(a_diff)],
                        dtype: DType::F32,
                    },
                },
            ));
            let l_init_i = id_gen.fresh_val();
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Load {
                    scope: i_scope,
                    dst: l_init_i,
                    tensor: l_tid,
                    indices: vec![PureExpr::Axis(i_axis)],
                    dtype: DType::F32,
                    component: None,
                },
            ));
            let l_scaled = id_gen.fresh_val();
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: l_scaled,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Val(l_init_i)),
                        rhs: Box::new(PureExpr::Val(a_val)),
                        dtype: DType::F32,
                    },
                },
            ));
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Store {
                    scope: i_scope,
                    tensor: l_tid,
                    indices: vec![PureExpr::Axis(i_axis)],
                    value: PureExpr::Val(l_scaled),
                },
            ));
            let mut w_rescale_stmts: Vec<(StmtId, Stmt)> = Vec::new();
            let acc_init_w = id_gen.fresh_val();
            w_rescale_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Load {
                    scope: w_rescale_scope,
                    dst: acc_init_w,
                    tensor: acc_tid,
                    indices: vec![PureExpr::Axis(i_axis), PureExpr::Axis(w_rescale_axis)],
                    dtype: DType::F32,
                    component: None,
                },
            ));
            let acc_scaled_w = id_gen.fresh_val();
            w_rescale_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: acc_scaled_w,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Val(acc_init_w)),
                        rhs: Box::new(PureExpr::Val(a_val)),
                        dtype: DType::F32,
                    },
                },
            ));
            w_rescale_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Store {
                    scope: w_rescale_scope,
                    tensor: acc_tid,
                    indices: vec![PureExpr::Axis(i_axis), PureExpr::Axis(w_rescale_axis)],
                    value: PureExpr::Val(acc_scaled_w),
                },
            ));
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::For {
                    domain: w_rescale_domain,
                    axis: w_rescale_axis,
                    start: SymExpr::Const(0),
                    end: w_ext.clone(),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: Vec::new(),
                    body: Block {
                        scope: w_rescale_scope,
                        domain: w_rescale_domain,
                        params: Vec::new(),
                        stmts: w_rescale_stmts,
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                },
            ));
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Store {
                    scope: i_scope,
                    tensor: m_tid,
                    indices: vec![PureExpr::Axis(i_axis)],
                    value: PureExpr::Val(m2_val),
                },
            ));

            // Pass 2: `for k in 0..K`: `p = exp(dot * scale - m2)`, `l[i] += p`, `acc[i, w] += p * V[k, w]`
            let mut k2_stmts: Vec<(StmtId, Stmt)> = Vec::new();
            let dot2_expr = {
                let mut cloner = Cloner {
                    id_gen,
                    work_domains,
                    val_map: HashMap::new(),
                    axis_map: HashMap::from([(score.i_axis, i_axis), (score.j_axis, k2_axis)]),
                    axis_expr_map: HashMap::new(),
                    zero_load_tid: s_is_zero_init.then_some(s_tid),
                };
                let cloned_score_stmts = cloner.clone_stmts(&score.body_stmts, k2_scope);
                k2_stmts.extend(cloned_score_stmts);
                cloner.clone_pure(&score.score_val)
            };
            let scaled2_val = id_gen.fresh_val();
            k2_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: scaled2_val,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: Box::new(dot2_expr),
                        rhs: Box::new(sc.clone()),
                        dtype: DType::F32,
                    },
                },
            ));
            let p_diff = id_gen.fresh_val();
            k2_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: p_diff,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Sub,
                        lhs: Box::new(PureExpr::Val(scaled2_val)),
                        rhs: Box::new(PureExpr::Val(m2_val)),
                        dtype: DType::F32,
                    },
                },
            ));
            let p_val = id_gen.fresh_val();
            k2_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: p_val,
                    dtype: DType::F32,
                    expr: PureExpr::Math {
                        op: PureMathOp::Exp,
                        args: vec![PureExpr::Val(p_diff)],
                        dtype: DType::F32,
                    },
                },
            ));
            let l_cur = id_gen.fresh_val();
            k2_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Load {
                    scope: k2_scope,
                    dst: l_cur,
                    tensor: l_tid,
                    indices: vec![PureExpr::Axis(i_axis)],
                    dtype: DType::F32,
                    component: None,
                },
            ));
            let l_next = id_gen.fresh_val();
            k2_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: l_next,
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(l_cur)),
                        rhs: Box::new(PureExpr::Val(p_val)),
                        dtype: DType::F32,
                    },
                },
            ));
            k2_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Store {
                    scope: k2_scope,
                    tensor: l_tid,
                    indices: vec![PureExpr::Axis(i_axis)],
                    value: PureExpr::Val(l_next),
                },
            ));
            let mut w_accum_stmts: Vec<(StmtId, Stmt)> = Vec::new();
            let v_val_expr = {
                let mut cloner = Cloner {
                    id_gen,
                    work_domains,
                    val_map: HashMap::new(),
                    axis_map: HashMap::from([
                        (val_accum.k_axis, k2_axis),
                        (val_accum.i_axis, i_axis),
                        (val_accum.w_axis, w_accum_axis),
                    ]),
                    axis_expr_map: HashMap::new(),
                    zero_load_tid: None,
                };
                let cloned_v = cloner.clone_stmts(&val_accum.v_stmts, w_accum_scope);
                w_accum_stmts.extend(cloned_v);
                cloner.clone_pure(&val_accum.v_expr)
            };
            let acc_cur = id_gen.fresh_val();
            w_accum_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Load {
                    scope: w_accum_scope,
                    dst: acc_cur,
                    tensor: acc_tid,
                    indices: vec![PureExpr::Axis(i_axis), PureExpr::Axis(w_accum_axis)],
                    dtype: DType::F32,
                    component: None,
                },
            ));
            let acc_next = id_gen.fresh_val();
            w_accum_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: acc_next,
                    dtype: DType::F32,
                    expr: PureExpr::Fma {
                        a: Box::new(PureExpr::Val(p_val)),
                        b: Box::new(v_val_expr),
                        c: Box::new(PureExpr::Val(acc_cur)),
                        dtype: DType::F32,
                    },
                },
            ));
            w_accum_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::Store {
                    scope: w_accum_scope,
                    tensor: acc_tid,
                    indices: vec![PureExpr::Axis(i_axis), PureExpr::Axis(w_accum_axis)],
                    value: PureExpr::Val(acc_next),
                },
            ));
            k2_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::For {
                    domain: w_accum_domain,
                    axis: w_accum_axis,
                    start: SymExpr::Const(0),
                    end: w_ext,
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: Vec::new(),
                    body: Block {
                        scope: w_accum_scope,
                        domain: w_accum_domain,
                        params: Vec::new(),
                        stmts: w_accum_stmts,
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                },
            ));
            i_stmts.push((
                id_gen.fresh_stmt(),
                Stmt::For {
                    domain: k2_domain,
                    axis: k2_axis,
                    start: SymExpr::Const(0),
                    end: score.k_ext.clone(),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: Vec::new(),
                    body: Block {
                        scope: k2_scope,
                        domain: k2_domain,
                        params: Vec::new(),
                        stmts: k2_stmts,
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                },
            ));

            let neg_scale_i_for = (
                id_gen.fresh_stmt(),
                Stmt::For {
                    domain: i_domain,
                    axis: i_axis,
                    start: SymExpr::Const(0),
                    end: score.m_ext,
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: Vec::new(),
                    body: Block {
                        scope: i_scope,
                        domain: i_domain,
                        params: Vec::new(),
                        stmts: i_stmts,
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                },
            );

            let then_scope = id_gen.fresh_scope();
            let else_scope = id_gen.fresh_scope();
            let then_domain =
                id_gen.fresh_domain(work_domains, WorkDomainKind::StraightLine, true);
            let else_domain =
                id_gen.fresh_domain(work_domains, WorkDomainKind::StraightLine, true);
            let cond_val = id_gen.fresh_val();
            replacements.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: cond_val,
                    dtype: DType::Bool,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Ge,
                        lhs: Box::new(sc.clone()),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))),
                        dtype: DType::Bool,
                    },
                },
            ));
            replacements.push((
                id_gen.fresh_stmt(),
                Stmt::If {
                    cond: PureExpr::Val(cond_val),
                    then_block: Block {
                        scope: then_scope,
                        domain: then_domain,
                        params: Vec::new(),
                        stmts: vec![fast_k_for],
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: else_scope,
                        domain: else_domain,
                        params: Vec::new(),
                        stmts: vec![neg_scale_i_for],
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                    joins: Vec::new(),
                },
            ));
        }
    }

    // Preserve exact exceptional semantics when every score in a non-empty span
    // is `-inf` (with `m_old == -inf`): the source two-pass `attention_update`
    // computes `exp(-inf - (-inf)) = NaN`, yielding `l[i] = NaN` and
    // `acc[i, w] = NaN` while keeping `m[i] = -inf`. During the streaming loop,
    // `emit_safe_exp_sub` prevents a leading `-inf` from poisoning later finite
    // scores (`[-inf, 0] -> l = 1, acc = v1`), so after the loop `m[i] == -inf`
    // iff `m_old == -inf` and no score raised `m[i]` above `-inf`.
    if !matches!(final_k_ext, SymExpr::Const(k) if k <= 0) {
        let fin_i_axis = id_gen.fresh_axis();
        let fin_w_axis = id_gen.fresh_axis();
        let fin_i_scope = id_gen.fresh_scope();
        let fin_then_scope = id_gen.fresh_scope();
        let fin_else_scope = id_gen.fresh_scope();
        let fin_w_scope = id_gen.fresh_scope();
        let fin_i_domain =
            id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);
        let fin_then_domain =
            id_gen.fresh_domain(work_domains, WorkDomainKind::StraightLine, true);
        let fin_else_domain =
            id_gen.fresh_domain(work_domains, WorkDomainKind::StraightLine, true);
        let fin_w_domain =
            id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, true);

        let m_fin = id_gen.fresh_val();
        let m_fin_is_neg_inf = id_gen.fresh_val();
        let nan_expr = PureExpr::Const(ReferenceScalar::F32(f32::NAN.to_bits()));

        let fin_w_for = (
            id_gen.fresh_stmt(),
            Stmt::For {
                domain: fin_w_domain,
                axis: fin_w_axis,
                start: SymExpr::Const(0),
                end: final_w_ext,
                step: SymExpr::Const(1),
                parallel: false,
                carries: Vec::new(),
                body: Block {
                    scope: fin_w_scope,
                    domain: fin_w_domain,
                    params: Vec::new(),
                    stmts: vec![(
                        id_gen.fresh_stmt(),
                        Stmt::Store {
                            scope: fin_w_scope,
                            tensor: acc_tid,
                            indices: vec![
                                PureExpr::Axis(fin_i_axis),
                                PureExpr::Axis(fin_w_axis),
                            ],
                            value: nan_expr.clone(),
                        },
                    )],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
            },
        );

        let fin_i_for = (
            id_gen.fresh_stmt(),
            Stmt::For {
                domain: fin_i_domain,
                axis: fin_i_axis,
                start: SymExpr::Const(0),
                end: final_m_ext,
                step: SymExpr::Const(1),
                parallel: false,
                carries: Vec::new(),
                body: Block {
                    scope: fin_i_scope,
                    domain: fin_i_domain,
                    params: Vec::new(),
                    stmts: vec![
                        (
                            id_gen.fresh_stmt(),
                            Stmt::Load {
                                scope: fin_i_scope,
                                dst: m_fin,
                                tensor: m_tid,
                                indices: vec![PureExpr::Axis(fin_i_axis)],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            id_gen.fresh_stmt(),
                            Stmt::Let {
                                dst: m_fin_is_neg_inf,
                                dtype: DType::Bool,
                                expr: PureExpr::Binary {
                                    op: PureBinaryOp::Eq,
                                    lhs: Box::new(PureExpr::Val(m_fin)),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                                        f32::NEG_INFINITY.to_bits(),
                                    ))),
                                    dtype: DType::Bool,
                                },
                            },
                        ),
                        (
                            id_gen.fresh_stmt(),
                            Stmt::If {
                                cond: PureExpr::Val(m_fin_is_neg_inf),
                                then_block: Block {
                                    scope: fin_then_scope,
                                    domain: fin_then_domain,
                                    params: Vec::new(),
                                    stmts: vec![
                                        (
                                            id_gen.fresh_stmt(),
                                            Stmt::Store {
                                                scope: fin_then_scope,
                                                tensor: l_tid,
                                                indices: vec![PureExpr::Axis(fin_i_axis)],
                                                value: nan_expr,
                                            },
                                        ),
                                        fin_w_for,
                                    ],
                                    yields: Vec::new(),
                                    local_scratches: Vec::new(),
                                },
                                else_block: Block {
                                    scope: fin_else_scope,
                                    domain: fin_else_domain,
                                    params: Vec::new(),
                                    stmts: Vec::new(),
                                    yields: Vec::new(),
                                    local_scratches: Vec::new(),
                                },
                                joins: Vec::new(),
                            },
                        ),
                    ],
                    yields: Vec::new(),
                                    local_scratches: Vec::new(),
                },
            },
        );

        if let Some(k_pure) = k_nonempty_pure {
            let k_pos = id_gen.fresh_val();
            let k_then_scope = id_gen.fresh_scope();
            let k_else_scope = id_gen.fresh_scope();
            let k_then_domain =
                id_gen.fresh_domain(work_domains, WorkDomainKind::StraightLine, true);
            let k_else_domain =
                id_gen.fresh_domain(work_domains, WorkDomainKind::StraightLine, true);
            replacements.push((
                id_gen.fresh_stmt(),
                Stmt::Let {
                    dst: k_pos,
                    dtype: DType::Bool,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Gt,
                        lhs: Box::new(k_pure),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                        dtype: DType::Bool,
                    },
                },
            ));
            replacements.push((
                id_gen.fresh_stmt(),
                Stmt::If {
                    cond: PureExpr::Val(k_pos),
                    then_block: Block {
                        scope: k_then_scope,
                        domain: k_then_domain,
                        params: Vec::new(),
                        stmts: vec![fin_i_for],
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                    else_block: Block {
                        scope: k_else_scope,
                        domain: k_else_domain,
                        params: Vec::new(),
                        stmts: Vec::new(),
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                    joins: Vec::new(),
                },
            ));
        } else {
            replacements.push(fin_i_for);
        }
    }

    Some((cursor - start_idx, replacements))
}

fn stream_online_softmax_in_block(
    block: &mut Block,
    tensors: &[TensorDecl],
    global_graph: &TensorUseGraph,
    work_domains: &mut Vec<WorkDomainRecord>,
    id_gen: &mut IdGen,
) -> bool {
    let mut changed = false;
    // First recurse into nested blocks.
    for (_, stmt) in &mut block.stmts {
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                changed |= stream_online_softmax_in_block(
                    then_block,
                    tensors,
                    global_graph,
                    work_domains,
                    id_gen,
                );
                changed |= stream_online_softmax_in_block(
                    else_block,
                    tensors,
                    global_graph,
                    work_domains,
                    id_gen,
                );
            }
            Stmt::For { body, .. } => {
                changed |= stream_online_softmax_in_block(
                    body,
                    tensors,
                    global_graph,
                    work_domains,
                    id_gen,
                );
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                changed |= stream_online_softmax_in_block(
                    cond_block,
                    tensors,
                    global_graph,
                    work_domains,
                    id_gen,
                );
                changed |= stream_online_softmax_in_block(
                    body,
                    tensors,
                    global_graph,
                    work_domains,
                    id_gen,
                );
            }
            _ => {}
        }
    }

    // Now scan `block.stmts` for online-softmax span sequences.
    let mut new_stmts = Vec::with_capacity(block.stmts.len());
    let mut idx = 0;
    while idx < block.stmts.len() {
        if let Some((consumed, replacements)) = try_match_online_softmax_span(
            &block.stmts,
            idx,
            tensors,
            global_graph,
            work_domains,
            id_gen,
            block.scope,
        ) {
            new_stmts.extend(replacements);
            idx += consumed;
            changed = true;
        } else {
            new_stmts.push(block.stmts[idx].clone());
            idx += 1;
        }
    }
    if changed {
        block.stmts = new_stmts;
    }
    changed
}

fn stream_online_softmax_spans(
    params: &[RegionParam],
    tensors: &[TensorDecl],
    body: &mut Block,
    result: &RegionValue,
    work_domains: &mut Vec<WorkDomainRecord>,
    id_gen: &mut IdGen,
) -> bool {
    let global_graph = TensorUseGraph::build(params, tensors, body, result);
    stream_online_softmax_in_block(body, tensors, &global_graph, work_domains, id_gen)
}

// ============================================================================
// Pass 2: Generic Scalar Replacement of Single-Element Scratch Tensors (SROA)
// ============================================================================

fn zero_scalar_for_dtype(dtype: DType) -> ReferenceScalar {
    ReferenceScalar::from_bits(dtype, 0)
}

fn is_unit_trip(start: &SymExpr, end: &SymExpr, step: &SymExpr) -> bool {
    matches!(start, SymExpr::Const(0))
        && matches!(end, SymExpr::Const(1))
        && matches!(step, SymExpr::Const(1))
}

fn collect_result_tensors(rv: &RegionValue, out: &mut HashSet<TensorId>) {
    match rv {
        RegionValue::Tensor(tid) => {
            out.insert(*tid);
        }
        RegionValue::Tuple(items) => {
            for item in items {
                collect_result_tensors(item, out);
            }
        }
        RegionValue::Scalar(_, _) => {}
    }
}

fn tensor_has_disqualifying_use(block: &Block, tid: TensorId, inside_non_unit_parallel: bool) -> bool {
    for (_, s) in &block.stmts {
        match s {
            Stmt::Atomic { tensor, .. } if *tensor == tid => return true,
            Stmt::Repack { src, dst, .. } if *src == tid || *dst == tid => return true,
            Stmt::Load {
                tensor,
                component: Some(_),
                ..
            } if *tensor == tid => return true,
            Stmt::Store { tensor, .. } if *tensor == tid && inside_non_unit_parallel => {
                return true;
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (rp, ty, ey) in joins {
                    if matches!(rp, RegionParam::Tensor(t) if *t == tid) {
                        return true;
                    }
                    let mut set = HashSet::new();
                    collect_result_tensors(ty, &mut set);
                    collect_result_tensors(ey, &mut set);
                    if set.contains(&tid) {
                        return true;
                    }
                }
                if tensor_has_disqualifying_use(then_block, tid, inside_non_unit_parallel)
                    || tensor_has_disqualifying_use(else_block, tid, inside_non_unit_parallel)
                {
                    return true;
                }
            }
            Stmt::For {
                start,
                end,
                step,
                parallel,
                body,
                ..
            } => {
                // If `tid` is accessed ONLY inside this loop body (privatized per iteration),
                // then this loop is an enclosing parallel owner, NOT a race on `tid`.
                // We check disqualification relative to `tid`'s owner block separately below;
                // here we just check if `parallel && !is_unit_trip` is nested inside `tid`'s owner.
                let next_par = inside_non_unit_parallel || (*parallel && !is_unit_trip(start, end, step));
                if tensor_has_disqualifying_use(body, tid, next_par) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                // Disqualify if written inside `cond_block` to keep While carry threading simple.
                if block_stores_tensor(cond_block, tid)
                    || tensor_has_disqualifying_use(cond_block, tid, inside_non_unit_parallel)
                    || tensor_has_disqualifying_use(body, tid, inside_non_unit_parallel)
                {
                    return true;
                }
            }
            Stmt::Return { value } => {
                let mut set = HashSet::new();
                collect_result_tensors(value, &mut set);
                if set.contains(&tid) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_stores_tensor(block: &Block, tid: TensorId) -> bool {
    for (_, s) in &block.stmts {
        match s {
            Stmt::Store { tensor, .. } if *tensor == tid => return true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_stores_tensor(then_block, tid) || block_stores_tensor(else_block, tid) {
                    return true;
                }
            }
            Stmt::For { body, .. } => {
                if block_stores_tensor(body, tid) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_stores_tensor(cond_block, tid) || block_stores_tensor(body, tid) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_touches_tensor(block: &Block, tid: TensorId) -> bool {
    let mut counts = HashMap::new();
    count_tensor_refs_in_block(block, &mut counts);
    counts.get(&tid).copied().unwrap_or(0) > 0
}

/// Locate the exact lexical declaration [`Block`] with `block.scope == target_scope`,
/// verify no disqualifying uses inside that block, and scalarize `tid` starting there.
///
/// Using `scratch_decl_scopes[&tid]` (never descending past the lexical declaration
/// scope) guarantees that a 1-element scratch tensor declared outside a loop and only
/// accessed inside that loop is threaded as a loop carry rather than reset per iteration.
fn try_scalarize_in_decl_scope(
    block: &mut Block,
    target_scope: ControlScopeId,
    tid: TensorId,
    dtype: DType,
    work_domains: &mut Vec<WorkDomainRecord>,
    id_gen: &mut IdGen,
) -> bool {
    if block.scope == target_scope {
        if !block_touches_tensor(block, tid) {
            return false;
        }
        if tensor_has_disqualifying_use(block, tid, false) {
            return false;
        }
        let init = PureExpr::Const(zero_scalar_for_dtype(dtype));
        let _final_val =
            rewrite_scalar_tensor_in_block(block, tid, dtype, init, work_domains, id_gen);
        return true;
    }
    for (_, s) in &mut block.stmts {
        match s {
            Stmt::For { body, .. } => {
                if try_scalarize_in_decl_scope(
                    body,
                    target_scope,
                    tid,
                    dtype,
                    work_domains,
                    id_gen,
                ) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if try_scalarize_in_decl_scope(
                    then_block,
                    target_scope,
                    tid,
                    dtype,
                    work_domains,
                    id_gen,
                ) || try_scalarize_in_decl_scope(
                    else_block,
                    target_scope,
                    tid,
                    dtype,
                    work_domains,
                    id_gen,
                ) {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if try_scalarize_in_decl_scope(
                    cond_block,
                    target_scope,
                    tid,
                    dtype,
                    work_domains,
                    id_gen,
                ) || try_scalarize_in_decl_scope(
                    body,
                    target_scope,
                    tid,
                    dtype,
                    work_domains,
                    id_gen,
                ) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn rewrite_scalar_tensor_in_block(
    block: &mut Block,
    tid: TensorId,
    dtype: DType,
    mut cur: PureExpr,
    work_domains: &mut Vec<WorkDomainRecord>,
    id_gen: &mut IdGen,
) -> PureExpr {
    let old_stmts = std::mem::take(&mut block.stmts);
    let mut new_stmts = Vec::with_capacity(old_stmts.len());

    for (sid, stmt) in old_stmts {
        match stmt {
            Stmt::Store { tensor, value, .. } if tensor == tid => {
                let v = id_gen.fresh_val();
                new_stmts.push((
                    sid,
                    Stmt::Let {
                        dst: v,
                        dtype,
                        expr: value,
                    },
                ));
                cur = PureExpr::Val(v);
            }
            Stmt::Load {
                dst,
                tensor,
                dtype: load_dt,
                ..
            } if tensor == tid => {
                new_stmts.push((
                    sid,
                    Stmt::Let {
                        dst,
                        dtype: load_dt,
                        expr: cur.clone(),
                    },
                ));
            }
            Stmt::If {
                cond,
                mut then_block,
                mut else_block,
                mut joins,
            } => {
                let stores_then = block_stores_tensor(&then_block, tid);
                let stores_else = block_stores_tensor(&else_block, tid);
                if stores_then || stores_else {
                    let then_out = rewrite_scalar_tensor_in_block(
                        &mut then_block,
                        tid,
                        dtype,
                        cur.clone(),
                        work_domains,
                        id_gen,
                    );
                    let else_out = rewrite_scalar_tensor_in_block(
                        &mut else_block,
                        tid,
                        dtype,
                        cur.clone(),
                        work_domains,
                        id_gen,
                    );
                    let join_val = id_gen.fresh_val();
                    joins.push((
                        RegionParam::Scalar(join_val, dtype),
                        RegionValue::Scalar(then_out, dtype),
                        RegionValue::Scalar(else_out, dtype),
                    ));
                    cur = PureExpr::Val(join_val);
                } else if block_touches_tensor(&then_block, tid)
                    || block_touches_tensor(&else_block, tid)
                {
                    let _ = rewrite_scalar_tensor_in_block(
                        &mut then_block,
                        tid,
                        dtype,
                        cur.clone(),
                        work_domains,
                        id_gen,
                    );
                    let _ = rewrite_scalar_tensor_in_block(
                        &mut else_block,
                        tid,
                        dtype,
                        cur.clone(),
                        work_domains,
                        id_gen,
                    );
                }
                new_stmts.push((
                    sid,
                    Stmt::If {
                        cond,
                        then_block,
                        else_block,
                        joins,
                    },
                ));
            }
            Stmt::For {
                domain,
                axis,
                start,
                end,
                step,
                mut parallel,
                mut carries,
                mut body,
            } => {
                if block_stores_tensor(&body, tid) {
                    if parallel {
                        // Only unit-trip parallel loops can reach here; convert to sequential
                        // ControlLoop so carries are structurally valid.
                        parallel = false;
                        if let Some(wd) = work_domains.iter_mut().find(|w| w.id == domain) {
                            wd.kind = WorkDomainKind::ControlLoop;
                        }
                    }
                    let carry_val = id_gen.fresh_val();
                    let next_expr = rewrite_scalar_tensor_in_block(
                        &mut body,
                        tid,
                        dtype,
                        PureExpr::Val(carry_val),
                        work_domains,
                        id_gen,
                    );
                    carries.push((carry_val, dtype, cur.clone(), next_expr));
                    cur = PureExpr::Val(carry_val);
                } else if block_touches_tensor(&body, tid) {
                    let _ = rewrite_scalar_tensor_in_block(
                        &mut body,
                        tid,
                        dtype,
                        cur.clone(),
                        work_domains,
                        id_gen,
                    );
                }
                new_stmts.push((
                    sid,
                    Stmt::For {
                        domain,
                        axis,
                        start,
                        end,
                        step,
                        parallel,
                        carries,
                        body,
                    },
                ));
            }
            Stmt::While {
                domain,
                mut cond_block,
                cond,
                mut carries,
                mut body,
            } => {
                if block_stores_tensor(&body, tid) {
                    let carry_val = id_gen.fresh_val();
                    if block_touches_tensor(&cond_block, tid) {
                        let _ = rewrite_scalar_tensor_in_block(
                            &mut cond_block,
                            tid,
                            dtype,
                            PureExpr::Val(carry_val),
                            work_domains,
                            id_gen,
                        );
                    }
                    let next_expr = rewrite_scalar_tensor_in_block(
                        &mut body,
                        tid,
                        dtype,
                        PureExpr::Val(carry_val),
                        work_domains,
                        id_gen,
                    );
                    carries.push((carry_val, dtype, cur.clone(), next_expr));
                    cur = PureExpr::Val(carry_val);
                } else if block_touches_tensor(&cond_block, tid) || block_touches_tensor(&body, tid)
                {
                    let _ = rewrite_scalar_tensor_in_block(
                        &mut cond_block,
                        tid,
                        dtype,
                        cur.clone(),
                        work_domains,
                        id_gen,
                    );
                    let _ = rewrite_scalar_tensor_in_block(
                        &mut body,
                        tid,
                        dtype,
                        cur.clone(),
                        work_domains,
                        id_gen,
                    );
                }
                new_stmts.push((
                    sid,
                    Stmt::While {
                        domain,
                        cond_block,
                        cond,
                        carries,
                        body,
                    },
                ));
            }
            other => new_stmts.push((sid, other)),
        }
    }

    block.stmts = new_stmts;
    cur
}

fn scalarize_unit_scratch_tensors(
    params: &[RegionParam],
    body: &mut Block,
    tensors: &[TensorDecl],
    result: &RegionValue,
    work_domains: &mut Vec<WorkDomainRecord>,
    scratch_decl_scopes: &HashMap<TensorId, ControlScopeId>,
    id_gen: &mut IdGen,
) -> bool {
    let graph = TensorUseGraph::build(params, tensors, body, result);

    let mut changed = false;
    for decl in tensors {
        if decl.role != TensorRole::Scratch {
            continue;
        }
        if graph.escaped.contains(&decl.id)
            || graph.extent_refs.contains(&decl.id)
            || graph.decl_extent_refs.contains(&decl.id)
            || graph.non_zero_or_component_access.contains(&decl.id)
        {
            continue;
        }
        if decl.view.repr != registry::dense(decl.view.decoded_dtype) {
            continue;
        }
        if !decl.view.extents.iter().all(|e| matches!(e, SymExpr::Const(1))) {
            continue;
        }
        let Some(&decl_scope) = scratch_decl_scopes.get(&decl.id) else {
            continue;
        };
        if try_scalarize_in_decl_scope(
            body,
            decl_scope,
            decl.id,
            decl.view.decoded_dtype,
            work_domains,
            id_gen,
        ) {
            changed = true;
        }
    }
    changed
}

// ============================================================================
// Pass 3: Compact Unused Scratch Tensors
// ============================================================================

fn collect_extent_referenced_tensors_in_sym(sym: &SymExpr, out: &mut HashSet<TensorId>) {
    match sym {
        SymExpr::Extent { tensor, .. } => {
            out.insert(*tensor);
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            collect_extent_referenced_tensors_in_sym(a, out);
            collect_extent_referenced_tensors_in_sym(b, out);
        }
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Axis(_) => {}
    }
}

fn collect_extent_referenced_tensors_in_pure(expr: &PureExpr, out: &mut HashSet<TensorId>) {
    match expr {
        PureExpr::Extent { tensor, .. } => {
            out.insert(*tensor);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_extent_referenced_tensors_in_pure(arg, out),
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_extent_referenced_tensors_in_pure(lhs, out);
            collect_extent_referenced_tensors_in_pure(rhs, out);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_extent_referenced_tensors_in_pure(a, out);
            }
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_extent_referenced_tensors_in_pure(a, out);
            collect_extent_referenced_tensors_in_pure(b, out);
            collect_extent_referenced_tensors_in_pure(c, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_extent_referenced_tensors_in_pure(cond, out);
            collect_extent_referenced_tensors_in_pure(then_val, out);
            collect_extent_referenced_tensors_in_pure(else_val, out);
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) => {}
    }
}

fn remap_sym(sym: &mut SymExpr, map: &HashMap<TensorId, TensorId>) {
    match sym {
        SymExpr::Extent { tensor, .. } => {
            *tensor = *map.get(tensor).unwrap_or(tensor);
        }
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            remap_sym(a, map);
            remap_sym(b, map);
        }
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Axis(_) => {}
    }
}

fn remap_pure(expr: &mut PureExpr, map: &HashMap<TensorId, TensorId>) {
    match expr {
        PureExpr::Extent { tensor, .. } => {
            *tensor = *map.get(tensor).unwrap_or(tensor);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => remap_pure(arg, map),
        PureExpr::Binary { lhs, rhs, .. } => {
            remap_pure(lhs, map);
            remap_pure(rhs, map);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                remap_pure(a, map);
            }
        }
        PureExpr::Fma { a, b, c, .. } => {
            remap_pure(a, map);
            remap_pure(b, map);
            remap_pure(c, map);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            remap_pure(cond, map);
            remap_pure(then_val, map);
            remap_pure(else_val, map);
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) => {}
    }
}

fn remap_region_value(rv: &mut RegionValue, map: &HashMap<TensorId, TensorId>) {
    match rv {
        RegionValue::Tensor(tid) => {
            *tid = *map.get(tid).unwrap_or(tid);
        }
        RegionValue::Scalar(p, _) => remap_pure(p, map),
        RegionValue::Tuple(items) => {
            for item in items {
                remap_region_value(item, map);
            }
        }
    }
}

fn remap_region_param(rp: &mut RegionParam, map: &HashMap<TensorId, TensorId>) {
    if let RegionParam::Tensor(tid) = rp {
        *tid = *map.get(tid).unwrap_or(tid);
    }
}

fn remap_block(block: &mut Block, map: &HashMap<TensorId, TensorId>) {
    for p in &mut block.params {
        remap_region_param(p, map);
    }
    for y in &mut block.yields {
        remap_region_value(y, map);
    }
    if !block.local_scratches.is_empty() {
        block.local_scratches = block
            .local_scratches
            .iter()
            .filter_map(|tid| map.get(tid).copied())
            .collect();
        block.local_scratches.sort_unstable();
        block.local_scratches.dedup();
    }
    for (_, s) in &mut block.stmts {
        match s {
            Stmt::Let { expr, .. } => remap_pure(expr, map),
            Stmt::DivRem { lhs, rhs, .. } => {
                remap_pure(lhs, map);
                remap_pure(rhs, map);
            }
            Stmt::Load {
                tensor, indices, ..
            } => {
                *tensor = *map.get(tensor).unwrap_or(tensor);
                for i in indices {
                    remap_pure(i, map);
                }
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                *tensor = *map.get(tensor).unwrap_or(tensor);
                for i in indices {
                    remap_pure(i, map);
                }
                remap_pure(value, map);
            }
            Stmt::Repack {
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                *src = *map.get(src).unwrap_or(src);
                *dst = *map.get(dst).unwrap_or(dst);
                for i in src_batch_indices {
                    remap_pure(i, map);
                }
                if let Some(off) = src_byte_offset {
                    remap_pure(off, map);
                }
                for i in dst_batch_indices {
                    remap_pure(i, map);
                }
                if let Some(r) = row_unit {
                    remap_pure(r, map);
                }
                remap_pure(k_unit, map);
            }
            Stmt::Atomic {
                tensor,
                indices,
                args,
                slot_view,
                ..
            } => {
                *tensor = *map.get(tensor).unwrap_or(tensor);
                for i in indices {
                    remap_pure(i, map);
                }
                for a in args {
                    remap_pure(a, map);
                }
                if let Some(crate::SlotViewBound::Contiguous {
                    last_extent,
                    last_index,
                    ..
                }) = slot_view
                {
                    remap_sym(last_extent, map);
                    remap_pure(last_index, map);
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                remap_pure(cond, map);
                remap_block(then_block, map);
                remap_block(else_block, map);
                for (rp, ty, ey) in joins {
                    remap_region_param(rp, map);
                    remap_region_value(ty, map);
                    remap_region_value(ey, map);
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
                remap_sym(start, map);
                remap_sym(end, map);
                remap_sym(step, map);
                for (_, _, init, next) in carries {
                    remap_pure(init, map);
                    remap_pure(next, map);
                }
                remap_block(body, map);
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                remap_block(cond_block, map);
                remap_pure(cond, map);
                for (_, _, init, next) in carries {
                    remap_pure(init, map);
                    remap_pure(next, map);
                }
                remap_block(body, map);
            }
            Stmt::Check { cond, .. } => remap_pure(cond, map),
            Stmt::Return { value } => remap_region_value(value, map),
        }
    }
}

pub(crate) fn compact_unused_scratch_tensors(
    params: &mut [RegionParam],
    tensors: &mut Vec<TensorDecl>,
    body: &mut Block,
    result: &mut RegionValue,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
) {
    let graph = TensorUseGraph::build(params, tensors, body, result);
    let mut live: HashSet<TensorId> = HashSet::new();
    live.extend(graph.ref_counts.keys().copied());
    live.extend(graph.extent_refs.iter().copied());
    live.extend(graph.escaped.iter().copied());
    for decl in tensors.iter() {
        if decl.role != TensorRole::Scratch {
            live.insert(decl.id);
        }
    }
    // Keep any tensor referenced in extents/strides of a live tensor (fixed point).
    loop {
        let before = live.len();
        for decl in tensors.iter() {
            if live.contains(&decl.id) {
                for ext in &decl.view.extents {
                    collect_extent_referenced_tensors_in_sym(ext, &mut live);
                }
                for st in &decl.view.strides {
                    collect_extent_referenced_tensors_in_sym(st, &mut live);
                }
            }
        }
        if live.len() == before {
            break;
        }
    }

    if live.len() == tensors.len() {
        return;
    }

    let mut remap: HashMap<TensorId, TensorId> = HashMap::with_capacity(live.len());
    let mut new_tensors: Vec<TensorDecl> = Vec::with_capacity(live.len());
    for mut decl in std::mem::take(tensors) {
        if live.contains(&decl.id) {
            let new_id = TensorId(new_tensors.len() as u32);
            remap.insert(decl.id, new_id);
            decl.id = new_id;
            new_tensors.push(decl);
        }
    }
    for decl in &mut new_tensors {
        for ext in &mut decl.view.extents {
            remap_sym(ext, &remap);
        }
        for st in &mut decl.view.strides {
            remap_sym(st, &remap);
        }
    }
    *tensors = new_tensors;

    for p in params.iter_mut() {
        remap_region_param(p, &remap);
    }
    remap_block(body, &remap);
    remap_region_value(result, &remap);

    let old_scopes = std::mem::take(scratch_decl_scopes);
    for (old_tid, scope) in old_scopes {
        if let Some(&new_tid) = remap.get(&old_tid) {
            scratch_decl_scopes.insert(new_tid, scope);
        }
    }
}

// ============================================================================
// Pass 3: Generic Constant Folding, Dead-Branch / Empty-Loop / Unit-Loop
//         Simplification, and Dead `Let` Elimination (100% bit-exact)
// ============================================================================

/// Generic loop-bound and dominating-check range facts used to fold provably
/// true/false integer comparisons and dead bounds guards (e.g. `col < 0 || col >= V`
/// inside `for col in 0..S` when `S <= V`).
#[derive(Clone, Debug, Default)]
pub struct RangeFacts {
    axes: HashMap<AxisId, AxisRangeFact>,
    sym_le: Vec<(SymExpr, SymExpr)>,
    val_aliases: HashMap<ValId, PureExpr>,
}

#[derive(Clone, Debug)]
struct AxisRangeFact {
    lo: Option<i64>,
    hi_incl: Option<i64>,
    sym_hi_excl: Option<SymExpr>,
}

impl RangeFacts {
    /// Record an enclosing `For` loop's range `start <= axis < end` when `step > 0`.
    pub fn record_for_axis(
        &mut self,
        axis: AxisId,
        start: &SymExpr,
        end: &SymExpr,
        step: &SymExpr,
        tensors: &[TensorDecl],
    ) {
        if !Self::eval_sym_const(step, tensors).is_some_and(|s| s > 0) {
            return;
        }
        let lo = Self::eval_sym_const(start, tensors).or_else(|| {
            matches!(start, SymExpr::Extent { .. }).then_some(0)
        });
        let hi_incl = Self::eval_sym_const(end, tensors).and_then(|e| e.checked_sub(1));
        let sym_hi_excl = Self::eval_sym_const(end, tensors)
            .map(SymExpr::Const)
            .unwrap_or_else(|| end.simplify());
        self.axes.insert(
            axis,
            AxisRangeFact {
                lo,
                hi_incl,
                sym_hi_excl: Some(sym_hi_excl),
            },
        );
    }

    /// Record dominating relational facts from a `Stmt::Check` (e.g. `S <= V`).
    pub fn record_check(&mut self, cond: &PureExpr, tensors: &[TensorDecl]) {
        match cond {
            PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs,
                rhs,
                ..
            } => {
                self.record_check(lhs, tensors);
                self.record_check(rhs, tensors);
            }
            PureExpr::Binary { op, lhs, rhs, .. } => {
                let Some(l) = self.pure_to_sym(lhs, tensors, 0) else {
                    return;
                };
                let Some(r) = self.pure_to_sym(rhs, tensors, 0) else {
                    return;
                };
                match op {
                    PureBinaryOp::Le | PureBinaryOp::Lt => self.sym_le.push((l, r)),
                    PureBinaryOp::Ge | PureBinaryOp::Gt => self.sym_le.push((r, l)),
                    PureBinaryOp::Eq => {
                        self.sym_le.push((l.clone(), r.clone()));
                        self.sym_le.push((r, l));
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    /// Record a scalar `Stmt::Let` alias so `eval_bool` can look through local
    /// `let token = i32(col)` bindings even before constant/copy propagation.
    pub fn record_let(&mut self, dst: ValId, expr: &PureExpr) {
        self.val_aliases.insert(dst, expr.clone());
    }

    /// Remove a shadowed/redefined `ValId` (e.g. loop carry).
    pub fn remove_val(&mut self, val: ValId) {
        self.val_aliases.remove(&val);
    }

    /// Evaluate a boolean expression to `Some(true/false)` if provable from
    /// constants, enclosing loop axis bounds, tensor extents, and dominating checks.
    pub fn eval_bool(&self, expr: &PureExpr, tensors: &[TensorDecl]) -> Option<bool> {
        self.eval_bool_depth(expr, tensors, 0)
    }

    fn eval_bool_depth(&self, expr: &PureExpr, tensors: &[TensorDecl], depth: u8) -> Option<bool> {
        if depth > 8 {
            return None;
        }
        match expr {
            PureExpr::Const(ReferenceScalar::Bool(b)) => Some(*b),
            PureExpr::Val(v) => self
                .val_aliases
                .get(v)
                .and_then(|aliased| self.eval_bool_depth(aliased, tensors, depth + 1)),
            PureExpr::Unary {
                op: UnaryOp::Not,
                arg,
                ..
            } => self.eval_bool_depth(arg, tensors, depth + 1).map(|b| !b),
            PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs,
                rhs,
                ..
            } => {
                let l = self.eval_bool_depth(lhs, tensors, depth + 1);
                if l == Some(false) {
                    return Some(false);
                }
                let r = self.eval_bool_depth(rhs, tensors, depth + 1);
                if r == Some(false) {
                    return Some(false);
                }
                if l == Some(true) && r == Some(true) {
                    Some(true)
                } else {
                    None
                }
            }
            PureExpr::Binary {
                op: PureBinaryOp::LogicalOr,
                lhs,
                rhs,
                ..
            } => {
                let l = self.eval_bool_depth(lhs, tensors, depth + 1);
                if l == Some(true) {
                    return Some(true);
                }
                let r = self.eval_bool_depth(rhs, tensors, depth + 1);
                if r == Some(true) {
                    return Some(true);
                }
                if l == Some(false) && r == Some(false) {
                    Some(false)
                } else {
                    None
                }
            }
            PureExpr::Binary { op, lhs, rhs, .. }
                if matches!(
                    op,
                    PureBinaryOp::Eq
                        | PureBinaryOp::Ne
                        | PureBinaryOp::Lt
                        | PureBinaryOp::Le
                        | PureBinaryOp::Gt
                        | PureBinaryOp::Ge
                ) =>
            {
                if let (Some(lc), Some(rc)) = (
                    self.resolve_const(lhs, tensors, depth + 1),
                    self.resolve_const(rhs, tensors, depth + 1),
                ) {
                    if let Some(ReferenceScalar::Bool(b)) = eval_const_binary(*op, lc, rc) {
                        return Some(b);
                    }
                }
                if let Some(b) = self.eval_int_interval_cmp(*op, lhs, rhs, tensors, depth + 1) {
                    return Some(b);
                }
                self.eval_sym_axis_cmp(*op, lhs, rhs, tensors, depth + 1)
            }
            _ => None,
        }
    }

    fn eval_sym_const(sym: &SymExpr, tensors: &[TensorDecl]) -> Option<i64> {
        match sym.simplify() {
            SymExpr::Const(c) => Some(c),
            SymExpr::Extent { tensor, axis } => tensors
                .get(tensor.0 as usize)
                .and_then(|d| d.view.extents.get(axis))
                .and_then(|e| match e.simplify() {
                    SymExpr::Const(c) => Some(c),
                    _ => None,
                }),
            _ => None,
        }
    }

    fn resolve_const(&self, expr: &PureExpr, tensors: &[TensorDecl], depth: u8) -> Option<ReferenceScalar> {
        if depth > 8 {
            return None;
        }
        match expr {
            PureExpr::Const(c) => Some(*c),
            PureExpr::Val(v) => self
                .val_aliases
                .get(v)
                .and_then(|e| self.resolve_const(e, tensors, depth + 1)),
            PureExpr::Extent { tensor, axis } => tensors
                .get(tensor.0 as usize)
                .and_then(|d| d.view.extents.get(*axis))
                .and_then(|e| Self::eval_sym_const(e, tensors))
                .filter(|&k| k >= 0 && k <= i32::MAX as i64)
                .map(|k| ReferenceScalar::I32(k as i32)),
            PureExpr::Cast { arg, to, .. } => self
                .resolve_const(arg, tensors, depth + 1)
                .and_then(|c| eval_const_cast(c, *to)),
            _ => None,
        }
    }

    /// Extract inclusive `(Option<i64>, Option<i64>)` integer bounds for `expr`.
    fn int_interval(&self, expr: &PureExpr, tensors: &[TensorDecl], depth: u8) -> (Option<i64>, Option<i64>) {
        if depth > 8 {
            return (None, None);
        }
        match expr {
            PureExpr::Const(ReferenceScalar::I32(v)) => (Some(i64::from(*v)), Some(i64::from(*v))),
            PureExpr::Const(ReferenceScalar::U32(v)) => (Some(i64::from(*v)), Some(i64::from(*v))),
            PureExpr::Val(v) => self
                .val_aliases
                .get(v)
                .map_or((None, None), |e| self.int_interval(e, tensors, depth + 1)),
            PureExpr::Axis(ax) => self
                .axes
                .get(ax)
                .map_or((None, None), |f| (f.lo, f.hi_incl)),
            PureExpr::Extent { tensor, axis } => {
                if let Some(k) = tensors
                    .get(tensor.0 as usize)
                    .and_then(|d| d.view.extents.get(*axis))
                    .and_then(|e| Self::eval_sym_const(e, tensors))
                {
                    (Some(k), Some(k))
                } else {
                    (Some(0), None)
                }
            }
            PureExpr::Cast { arg, from, to } => {
                if self.cast_is_value_preserving(arg, *from, *to, tensors, depth + 1) {
                    self.tightened_int_interval(arg, *from, tensors, depth + 1)
                } else {
                    Self::int_dtype_bounds(*to)
                        .map_or((None, None), |(l, h)| (Some(l), Some(h)))
                }
            }
            _ => (None, None),
        }
    }

    fn eval_int_interval_cmp(
        &self,
        op: PureBinaryOp,
        lhs: &PureExpr,
        rhs: &PureExpr,
        tensors: &[TensorDecl],
        depth: u8,
    ) -> Option<bool> {
        let (lo_l, hi_l) = self.int_interval(lhs, tensors, depth);
        let (lo_r, hi_r) = self.int_interval(rhs, tensors, depth);
        match op {
            PureBinaryOp::Lt => {
                if let (Some(h), Some(l)) = (hi_l, lo_r) {
                    if h < l {
                        return Some(true);
                    }
                }
                if let (Some(l), Some(h)) = (lo_l, hi_r) {
                    if l >= h {
                        return Some(false);
                    }
                }
                None
            }
            PureBinaryOp::Le => {
                if let (Some(h), Some(l)) = (hi_l, lo_r) {
                    if h <= l {
                        return Some(true);
                    }
                }
                if let (Some(l), Some(h)) = (lo_l, hi_r) {
                    if l > h {
                        return Some(false);
                    }
                }
                None
            }
            PureBinaryOp::Gt => {
                if let (Some(l), Some(h)) = (lo_l, hi_r) {
                    if l > h {
                        return Some(true);
                    }
                }
                if let (Some(h), Some(l)) = (hi_l, lo_r) {
                    if h <= l {
                        return Some(false);
                    }
                }
                None
            }
            PureBinaryOp::Ge => {
                if let (Some(l), Some(h)) = (lo_l, hi_r) {
                    if l >= h {
                        return Some(true);
                    }
                }
                if let (Some(h), Some(l)) = (hi_l, lo_r) {
                    if h < l {
                        return Some(false);
                    }
                }
                None
            }
            PureBinaryOp::Eq => {
                if let (Some(h), Some(l)) = (hi_l, lo_r) {
                    if h < l {
                        return Some(false);
                    }
                }
                if let (Some(l), Some(h)) = (lo_l, hi_r) {
                    if l > h {
                        return Some(false);
                    }
                }
                if let (Some(ll), Some(hl), Some(lr), Some(hr)) = (lo_l, hi_l, lo_r, hi_r) {
                    if ll == hl && lr == hr && ll == lr {
                        return Some(true);
                    }
                }
                None
            }
            PureBinaryOp::Ne => self
                .eval_int_interval_cmp(PureBinaryOp::Eq, lhs, rhs, tensors, depth)
                .map(|b| !b),
            _ => None,
        }
    }

    fn int_dtype_bounds(dt: DType) -> Option<(i64, i64)> {
        match dt {
            DType::Bool => Some((0, 1)),
            DType::I32 => Some((i64::from(i32::MIN), i64::from(i32::MAX))),
            DType::U32 => Some((0, i64::from(u32::MAX))),
            _ => None,
        }
    }

    fn is_int_dtype(dt: DType) -> bool {
        matches!(dt, DType::Bool | DType::I32 | DType::U32 | DType::U64)
    }

    fn tightened_int_interval(
        &self,
        arg: &PureExpr,
        from: DType,
        tensors: &[TensorDecl],
        depth: u8,
    ) -> (Option<i64>, Option<i64>) {
        let (lo, hi) = self.int_interval(arg, tensors, depth);
        let Some((from_lo, from_hi)) = Self::int_dtype_bounds(from) else {
            return (lo, hi);
        };
        let lo = Some(lo.map_or(from_lo, |l| l.max(from_lo)));
        let hi = Some(hi.map_or(from_hi, |h| h.min(from_hi)));
        (lo, hi)
    }

    /// True iff `Cast { arg, from, to }` preserves the exact mathematical integer
    /// value of `arg` with no truncation, wrap-around, or signedness reinterpretation.
    fn cast_is_value_preserving(
        &self,
        arg: &PureExpr,
        from: DType,
        to: DType,
        tensors: &[TensorDecl],
        depth: u8,
    ) -> bool {
        if !Self::is_int_dtype(from) || !Self::is_int_dtype(to) {
            return false;
        }
        if from == to {
            return true;
        }
        if from == DType::Bool {
            return true;
        }
        if from == DType::U32 && to == DType::U64 {
            return true;
        }
        let (lo, hi) = self.tightened_int_interval(arg, from, tensors, depth);
        match to {
            DType::Bool => lo.is_some_and(|l| l >= 0) && hi.is_some_and(|h| h <= 1),
            DType::I32 => {
                lo.is_some_and(|l| l >= i64::from(i32::MIN))
                    && hi.is_some_and(|h| h <= i64::from(i32::MAX))
            }
            DType::U32 => {
                lo.is_some_and(|l| l >= 0) && hi.is_some_and(|h| h <= i64::from(u32::MAX))
            }
            DType::U64 => lo.is_some_and(|l| l >= 0),
            _ => false,
        }
    }

    fn unwrap_axis(&self, expr: &PureExpr, tensors: &[TensorDecl], depth: u8) -> Option<AxisId> {
        if depth > 8 {
            return None;
        }
        match expr {
            PureExpr::Axis(ax) => Some(*ax),
            PureExpr::Val(v) => self
                .val_aliases
                .get(v)
                .and_then(|e| self.unwrap_axis(e, tensors, depth + 1)),
            PureExpr::Cast { arg, from, to }
                if self.cast_is_value_preserving(arg, *from, *to, tensors, depth + 1) =>
            {
                self.unwrap_axis(arg, tensors, depth + 1)
            }
            _ => None,
        }
    }

    fn pure_to_sym(&self, expr: &PureExpr, tensors: &[TensorDecl], depth: u8) -> Option<SymExpr> {
        if depth > 8 {
            return None;
        }
        match expr {
            PureExpr::Const(ReferenceScalar::I32(v)) => Some(SymExpr::Const(i64::from(*v))),
            PureExpr::Const(ReferenceScalar::U32(v)) => Some(SymExpr::Const(i64::from(*v))),
            PureExpr::Extent { tensor, axis } => {
                if let Some(k) = tensors
                    .get(tensor.0 as usize)
                    .and_then(|d| d.view.extents.get(*axis))
                    .and_then(|e| Self::eval_sym_const(e, tensors))
                {
                    Some(SymExpr::Const(k))
                } else {
                    Some(SymExpr::Extent {
                        tensor: *tensor,
                        axis: *axis,
                    })
                }
            }
            PureExpr::Val(v) => {
                if let Some(aliased) = self.val_aliases.get(v) {
                    self.pure_to_sym(aliased, tensors, depth + 1)
                } else {
                    Some(SymExpr::Param(*v))
                }
            }
            PureExpr::Cast { arg, from, to }
                if self.cast_is_value_preserving(arg, *from, *to, tensors, depth + 1) =>
            {
                self.pure_to_sym(arg, tensors, depth + 1)
            }
            _ => None,
        }
    }

    fn sym_le_known(&self, a: &SymExpr, b: &SymExpr, tensors: &[TensorDecl]) -> bool {
        let a = a.simplify();
        let b = b.simplify();
        if a == b {
            return true;
        }
        if let (Some(ca), Some(cb)) = (
            Self::eval_sym_const(&a, tensors),
            Self::eval_sym_const(&b, tensors),
        ) {
            if ca <= cb {
                return true;
            }
        }
        self.sym_le.iter().any(|(l, r)| l == &a && r == &b)
    }

    fn eval_sym_axis_cmp(
        &self,
        op: PureBinaryOp,
        lhs: &PureExpr,
        rhs: &PureExpr,
        tensors: &[TensorDecl],
        depth: u8,
    ) -> Option<bool> {
        if let Some(ax) = self.unwrap_axis(lhs, tensors, depth) {
            if let Some(end_sym) = self.axes.get(&ax).and_then(|f| f.sym_hi_excl.as_ref()) {
                if let Some(rhs_sym) = self.pure_to_sym(rhs, tensors, depth) {
                    if self.sym_le_known(end_sym, &rhs_sym, tensors) {
                        return match op {
                            PureBinaryOp::Lt | PureBinaryOp::Le | PureBinaryOp::Ne => Some(true),
                            PureBinaryOp::Ge | PureBinaryOp::Gt | PureBinaryOp::Eq => Some(false),
                            _ => None,
                        };
                    }
                }
            }
        }
        if let Some(ax) = self.unwrap_axis(rhs, tensors, depth) {
            if let Some(end_sym) = self.axes.get(&ax).and_then(|f| f.sym_hi_excl.as_ref()) {
                if let Some(lhs_sym) = self.pure_to_sym(lhs, tensors, depth) {
                    if self.sym_le_known(end_sym, &lhs_sym, tensors) {
                        return match op {
                            PureBinaryOp::Gt | PureBinaryOp::Ge | PureBinaryOp::Ne => Some(true),
                            PureBinaryOp::Le | PureBinaryOp::Lt | PureBinaryOp::Eq => Some(false),
                            _ => None,
                        };
                    }
                }
            }
        }
        None
    }
}

fn fold_constants_and_dead_control(
    tensors: &[TensorDecl],
    body: &mut Block,
    result: &RegionValue,
    work_domains: &mut Vec<WorkDomainRecord>,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    id_gen: &mut IdGen,
) -> bool {
    let mut any_changed = false;
    for _ in 0..4 {
        let mut const_env = HashMap::new();
        let mut axis_env = HashMap::new();
        let mut range_facts = RangeFacts::default();
        let mut iter_changed = fold_block_constants(
            body,
            &mut const_env,
            &mut axis_env,
            &mut range_facts,
            tensors,
            scratch_decl_scopes,
            id_gen,
            false,
        );
        if eliminate_dead_lets(body, result, tensors) {
            iter_changed = true;
        }
        if !iter_changed {
            break;
        }
        any_changed = true;
    }
    if any_changed {
        let mut live_domains = HashSet::new();
        live_domains.insert(body.domain);
        collect_work_domains_in_stmts(&body.stmts, &mut live_domains);
        work_domains.retain(|d| live_domains.contains(&d.id));
    }
    any_changed
}

fn eval_const_binary(
    op: PureBinaryOp,
    lhs: ReferenceScalar,
    rhs: ReferenceScalar,
) -> Option<ReferenceScalar> {
    match (lhs, rhs) {
        (ReferenceScalar::I32(a), ReferenceScalar::I32(b)) => match op {
            PureBinaryOp::Add => a.checked_add(b).map(ReferenceScalar::I32),
            PureBinaryOp::Sub => a.checked_sub(b).map(ReferenceScalar::I32),
            PureBinaryOp::Mul => a.checked_mul(b).map(ReferenceScalar::I32),
            PureBinaryOp::Min => Some(ReferenceScalar::I32(a.min(b))),
            PureBinaryOp::Max => Some(ReferenceScalar::I32(a.max(b))),
            PureBinaryOp::BitAnd => Some(ReferenceScalar::I32(a & b)),
            PureBinaryOp::BitOr => Some(ReferenceScalar::I32(a | b)),
            PureBinaryOp::BitXor => Some(ReferenceScalar::I32(a ^ b)),
            PureBinaryOp::Shl => (0..32).contains(&b).then(|| ReferenceScalar::I32(a.wrapping_shl(b as u32))),
            PureBinaryOp::Shr => (0..32).contains(&b).then(|| ReferenceScalar::I32(a.wrapping_shr(b as u32))),
            PureBinaryOp::Eq => Some(ReferenceScalar::Bool(a == b)),
            PureBinaryOp::Ne => Some(ReferenceScalar::Bool(a != b)),
            PureBinaryOp::Lt => Some(ReferenceScalar::Bool(a < b)),
            PureBinaryOp::Le => Some(ReferenceScalar::Bool(a <= b)),
            PureBinaryOp::Gt => Some(ReferenceScalar::Bool(a > b)),
            PureBinaryOp::Ge => Some(ReferenceScalar::Bool(a >= b)),
            PureBinaryOp::LogicalAnd | PureBinaryOp::LogicalOr => None,
        },
        (ReferenceScalar::U32(a), ReferenceScalar::U32(b)) => match op {
            PureBinaryOp::Add => a.checked_add(b).map(ReferenceScalar::U32),
            PureBinaryOp::Sub => a.checked_sub(b).map(ReferenceScalar::U32),
            PureBinaryOp::Mul => a.checked_mul(b).map(ReferenceScalar::U32),
            PureBinaryOp::Min => Some(ReferenceScalar::U32(a.min(b))),
            PureBinaryOp::Max => Some(ReferenceScalar::U32(a.max(b))),
            PureBinaryOp::BitAnd => Some(ReferenceScalar::U32(a & b)),
            PureBinaryOp::BitOr => Some(ReferenceScalar::U32(a | b)),
            PureBinaryOp::BitXor => Some(ReferenceScalar::U32(a ^ b)),
            PureBinaryOp::Shl => (b < 32).then(|| ReferenceScalar::U32(a.wrapping_shl(b))),
            PureBinaryOp::Shr => (b < 32).then(|| ReferenceScalar::U32(a.wrapping_shr(b))),
            PureBinaryOp::Eq => Some(ReferenceScalar::Bool(a == b)),
            PureBinaryOp::Ne => Some(ReferenceScalar::Bool(a != b)),
            PureBinaryOp::Lt => Some(ReferenceScalar::Bool(a < b)),
            PureBinaryOp::Le => Some(ReferenceScalar::Bool(a <= b)),
            PureBinaryOp::Gt => Some(ReferenceScalar::Bool(a > b)),
            PureBinaryOp::Ge => Some(ReferenceScalar::Bool(a >= b)),
            PureBinaryOp::LogicalAnd | PureBinaryOp::LogicalOr => None,
        },
        (ReferenceScalar::Bool(a), ReferenceScalar::Bool(b)) => match op {
            PureBinaryOp::Eq => Some(ReferenceScalar::Bool(a == b)),
            PureBinaryOp::Ne => Some(ReferenceScalar::Bool(a != b)),
            PureBinaryOp::LogicalAnd => Some(ReferenceScalar::Bool(a && b)),
            PureBinaryOp::LogicalOr => Some(ReferenceScalar::Bool(a || b)),
            _ => None,
        },
        _ => None,
    }
}

fn eval_const_cast(val: ReferenceScalar, to: DType) -> Option<ReferenceScalar> {
    if val.dtype() == to {
        return Some(val);
    }
    match (val, to) {
        (ReferenceScalar::I32(a), DType::U32) => Some(ReferenceScalar::U32(a as u32)),
        (ReferenceScalar::I32(a), DType::U64) => Some(ReferenceScalar::U64(a as i64 as u64)),
        (ReferenceScalar::I32(a), DType::Bool) => Some(ReferenceScalar::Bool(a != 0)),
        (ReferenceScalar::U32(a), DType::I32) => Some(ReferenceScalar::I32(a as i32)),
        (ReferenceScalar::U32(a), DType::U64) => Some(ReferenceScalar::U64(a as u64)),
        (ReferenceScalar::U32(a), DType::Bool) => Some(ReferenceScalar::Bool(a != 0)),
        (ReferenceScalar::Bool(b), DType::I32) => Some(ReferenceScalar::I32(i32::from(b))),
        (ReferenceScalar::Bool(b), DType::U32) => Some(ReferenceScalar::U32(u32::from(b))),
        _ => None,
    }
}

fn fold_pure_expr(
    expr: &mut PureExpr,
    const_env: &HashMap<ValId, ReferenceScalar>,
    axis_env: &HashMap<ValId, AxisId>,
    range_facts: &RangeFacts,
    tensors: &[TensorDecl],
) -> bool {
    let mut changed = false;
    match expr {
        PureExpr::Val(v) => {
            if let Some(&c) = const_env.get(v) {
                *expr = PureExpr::Const(c);
                return true;
            }
            if let Some(&ax) = axis_env.get(v) {
                *expr = PureExpr::Axis(ax);
                return true;
            }
        }
        PureExpr::Extent { tensor, axis } => {
            if let Some(decl) = tensors.get(tensor.0 as usize) {
                if let Some(SymExpr::Const(k)) = decl.view.extents.get(*axis) {
                    if *k >= 0 && *k <= i32::MAX as i64 {
                        *expr = PureExpr::Const(ReferenceScalar::I32(*k as i32));
                        return true;
                    }
                }
            }
        }
        PureExpr::Unary { op, arg, .. } => {
            changed |= fold_pure_expr(arg, const_env, axis_env, range_facts, tensors);
            if let PureExpr::Const(c) = **arg {
                let folded = match (*op, c) {
                    (UnaryOp::Not, ReferenceScalar::Bool(b)) => Some(ReferenceScalar::Bool(!b)),
                    (UnaryOp::Neg, ReferenceScalar::I32(v)) => v.checked_neg().map(ReferenceScalar::I32),
                    _ => None,
                };
                if let Some(res) = folded {
                    *expr = PureExpr::Const(res);
                    return true;
                }
            }
        }
        PureExpr::Math { args, .. } => {
            for a in args.iter_mut() {
                changed |= fold_pure_expr(a, const_env, axis_env, range_facts, tensors);
            }
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            changed |= fold_pure_expr(lhs, const_env, axis_env, range_facts, tensors);
            changed |= fold_pure_expr(rhs, const_env, axis_env, range_facts, tensors);
            match *op {
                PureBinaryOp::LogicalAnd => {
                    if matches!(**lhs, PureExpr::Const(ReferenceScalar::Bool(false)))
                        || matches!(**rhs, PureExpr::Const(ReferenceScalar::Bool(false)))
                    {
                        *expr = PureExpr::Const(ReferenceScalar::Bool(false));
                        return true;
                    }
                    if matches!(**lhs, PureExpr::Const(ReferenceScalar::Bool(true))) {
                        let r = std::mem::replace(rhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = r;
                        return true;
                    }
                    if matches!(**rhs, PureExpr::Const(ReferenceScalar::Bool(true))) {
                        let l = std::mem::replace(lhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = l;
                        return true;
                    }
                }
                PureBinaryOp::LogicalOr => {
                    if matches!(**lhs, PureExpr::Const(ReferenceScalar::Bool(true)))
                        || matches!(**rhs, PureExpr::Const(ReferenceScalar::Bool(true)))
                    {
                        *expr = PureExpr::Const(ReferenceScalar::Bool(true));
                        return true;
                    }
                    if matches!(**lhs, PureExpr::Const(ReferenceScalar::Bool(false))) {
                        let r = std::mem::replace(rhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = r;
                        return true;
                    }
                    if matches!(**rhs, PureExpr::Const(ReferenceScalar::Bool(false))) {
                        let l = std::mem::replace(lhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = l;
                        return true;
                    }
                }
                PureBinaryOp::Add => {
                    if matches!(**lhs, PureExpr::Const(ReferenceScalar::I32(0) | ReferenceScalar::U32(0))) {
                        let r = std::mem::replace(rhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = r;
                        return true;
                    }
                    if matches!(**rhs, PureExpr::Const(ReferenceScalar::I32(0) | ReferenceScalar::U32(0))) {
                        let l = std::mem::replace(lhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = l;
                        return true;
                    }
                }
                PureBinaryOp::Sub => {
                    if matches!(**rhs, PureExpr::Const(ReferenceScalar::I32(0) | ReferenceScalar::U32(0))) {
                        let l = std::mem::replace(lhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = l;
                        return true;
                    }
                }
                PureBinaryOp::Mul => {
                    if matches!(**lhs, PureExpr::Const(ReferenceScalar::I32(1) | ReferenceScalar::U32(1))) {
                        let r = std::mem::replace(rhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = r;
                        return true;
                    }
                    if matches!(**rhs, PureExpr::Const(ReferenceScalar::I32(1) | ReferenceScalar::U32(1))) {
                        let l = std::mem::replace(lhs.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)));
                        *expr = l;
                        return true;
                    }
                    if let PureExpr::Const(c @ (ReferenceScalar::I32(0) | ReferenceScalar::U32(0))) = **lhs {
                        *expr = PureExpr::Const(c);
                        return true;
                    }
                    if let PureExpr::Const(c @ (ReferenceScalar::I32(0) | ReferenceScalar::U32(0))) = **rhs {
                        *expr = PureExpr::Const(c);
                        return true;
                    }
                }
                _ => {}
            }
            if let (PureExpr::Const(lc), PureExpr::Const(rc)) = (lhs.as_ref(), rhs.as_ref()) {
                if let Some(res) = eval_const_binary(*op, *lc, *rc) {
                    *expr = PureExpr::Const(res);
                    return true;
                }
            }
            if matches!(
                op,
                PureBinaryOp::Eq
                    | PureBinaryOp::Ne
                    | PureBinaryOp::Lt
                    | PureBinaryOp::Le
                    | PureBinaryOp::Gt
                    | PureBinaryOp::Ge
            ) {
                if let Some(b) = range_facts.eval_bool(expr, tensors) {
                    *expr = PureExpr::Const(ReferenceScalar::Bool(b));
                    return true;
                }
            }
        }
        PureExpr::Fma { a, b, c, .. } => {
            changed |= fold_pure_expr(a, const_env, axis_env, range_facts, tensors);
            changed |= fold_pure_expr(b, const_env, axis_env, range_facts, tensors);
            changed |= fold_pure_expr(c, const_env, axis_env, range_facts, tensors);
        }
        PureExpr::RoundTo { arg, .. } | PureExpr::Bitcast { arg, .. } => {
            changed |= fold_pure_expr(arg, const_env, axis_env, range_facts, tensors);
        }
        PureExpr::Cast { arg, to, .. } => {
            changed |= fold_pure_expr(arg, const_env, axis_env, range_facts, tensors);
            if let PureExpr::Const(c) = **arg {
                if let Some(res) = eval_const_cast(c, *to) {
                    *expr = PureExpr::Const(res);
                    return true;
                }
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            changed |= fold_pure_expr(cond, const_env, axis_env, range_facts, tensors);
            changed |= fold_pure_expr(then_val, const_env, axis_env, range_facts, tensors);
            changed |= fold_pure_expr(else_val, const_env, axis_env, range_facts, tensors);
            if let PureExpr::Const(ReferenceScalar::Bool(b)) = **cond {
                let chosen = if b {
                    std::mem::replace(then_val.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)))
                } else {
                    std::mem::replace(else_val.as_mut(), PureExpr::Const(ReferenceScalar::Bool(false)))
                };
                *expr = chosen;
                return true;
            }
        }
        PureExpr::Const(_) | PureExpr::Axis(_) => {}
    }
    changed
}

fn rewrite_scope_in_stmts(
    stmts: &mut [(StmtId, Stmt)],
    from: ControlScopeId,
    to: ControlScopeId,
) {
    for (_, stmt) in stmts.iter_mut() {
        match stmt {
            Stmt::Load { scope, .. }
            | Stmt::Store { scope, .. }
            | Stmt::Repack { scope, .. } => {
                if *scope == from {
                    *scope = to;
                }
            }
            Stmt::Atomic { scope_id, .. } => {
                if *scope_id == from {
                    *scope_id = to;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                rewrite_scope_in_stmts(&mut then_block.stmts, from, to);
                rewrite_scope_in_stmts(&mut else_block.stmts, from, to);
            }
            Stmt::For { body, .. } => {
                rewrite_scope_in_stmts(&mut body.stmts, from, to);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                rewrite_scope_in_stmts(&mut cond_block.stmts, from, to);
                rewrite_scope_in_stmts(&mut body.stmts, from, to);
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {}
        }
    }
}

fn subst_axis_in_sym(sym: &mut SymExpr, axis: AxisId, val: i64) {
    match sym {
        SymExpr::Axis(a) if *a == axis => *sym = SymExpr::Const(val),
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            subst_axis_in_sym(a, axis, val);
            subst_axis_in_sym(b, axis, val);
        }
        SymExpr::Const(_) | SymExpr::Extent { .. } | SymExpr::Axis(_) | SymExpr::Param(_) => {}
    }
}

fn subst_axis_in_pure(expr: &mut PureExpr, axis: AxisId, val: i32) {
    match expr {
        PureExpr::Axis(a) if *a == axis => *expr = PureExpr::Const(ReferenceScalar::I32(val)),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => subst_axis_in_pure(arg, axis, val),
        PureExpr::Math { args, .. } => {
            for a in args.iter_mut() {
                subst_axis_in_pure(a, axis, val);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            subst_axis_in_pure(lhs, axis, val);
            subst_axis_in_pure(rhs, axis, val);
        }
        PureExpr::Fma { a, b, c, .. } => {
            subst_axis_in_pure(a, axis, val);
            subst_axis_in_pure(b, axis, val);
            subst_axis_in_pure(c, axis, val);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            subst_axis_in_pure(cond, axis, val);
            subst_axis_in_pure(then_val, axis, val);
            subst_axis_in_pure(else_val, axis, val);
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
    }
}

fn subst_axis_in_stmts(stmts: &mut [(StmtId, Stmt)], axis: AxisId, val: i64) {
    let val_i32 = val as i32;
    for (_, stmt) in stmts.iter_mut() {
        match stmt {
            Stmt::Let { expr, .. } => subst_axis_in_pure(expr, axis, val_i32),
            Stmt::DivRem { lhs, rhs, .. } => {
                subst_axis_in_pure(lhs, axis, val_i32);
                subst_axis_in_pure(rhs, axis, val_i32);
            }
            Stmt::Load { indices, .. } => {
                for ix in indices.iter_mut() {
                    subst_axis_in_pure(ix, axis, val_i32);
                }
            }
            Stmt::Store { indices, value, .. } => {
                for ix in indices.iter_mut() {
                    subst_axis_in_pure(ix, axis, val_i32);
                }
                subst_axis_in_pure(value, axis, val_i32);
            }
            Stmt::Repack {
                src_batch_indices,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                for ix in src_batch_indices.iter_mut() {
                    subst_axis_in_pure(ix, axis, val_i32);
                }
                for ix in dst_batch_indices.iter_mut() {
                    subst_axis_in_pure(ix, axis, val_i32);
                }
                if let Some(r) = row_unit.as_mut() {
                    subst_axis_in_pure(r, axis, val_i32);
                }
                subst_axis_in_pure(k_unit, axis, val_i32);
            }
            Stmt::Atomic { indices, args, .. } => {
                for ix in indices.iter_mut() {
                    subst_axis_in_pure(ix, axis, val_i32);
                }
                for a in args.iter_mut() {
                    subst_axis_in_pure(a, axis, val_i32);
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                subst_axis_in_pure(cond, axis, val_i32);
                subst_axis_in_stmts(&mut then_block.stmts, axis, val);
                subst_axis_in_stmts(&mut else_block.stmts, axis, val);
            }
            Stmt::For {
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                subst_axis_in_sym(start, axis, val);
                subst_axis_in_sym(end, axis, val);
                subst_axis_in_sym(step, axis, val);
                for (_, _, init, next) in carries.iter_mut() {
                    subst_axis_in_pure(init, axis, val_i32);
                    subst_axis_in_pure(next, axis, val_i32);
                }
                subst_axis_in_stmts(&mut body.stmts, axis, val);
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                subst_axis_in_stmts(&mut cond_block.stmts, axis, val);
                subst_axis_in_pure(cond, axis, val_i32);
                for (_, _, init, next) in carries.iter_mut() {
                    subst_axis_in_pure(init, axis, val_i32);
                    subst_axis_in_pure(next, axis, val_i32);
                }
                subst_axis_in_stmts(&mut body.stmts, axis, val);
            }
            Stmt::Check { cond, .. } => subst_axis_in_pure(cond, axis, val_i32),
            Stmt::Return { .. } => {}
        }
    }
}

fn block_has_carry_for(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For { carries, body, .. } => {
                if !carries.is_empty() || block_has_carry_for(body) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_carry_for(then_block) || block_has_carry_for(else_block) {
                    return true;
                }
            }
            Stmt::While { body, .. } => {
                if block_has_carry_for(body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn fold_block_constants(
    block: &mut Block,
    const_env: &mut HashMap<ValId, ReferenceScalar>,
    axis_env: &mut HashMap<ValId, AxisId>,
    range_facts: &mut RangeFacts,
    tensors: &[TensorDecl],
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    id_gen: &mut IdGen,
    inside_for: bool,
) -> bool {
    let mut changed = false;
    let parent_scope = block.scope;
    let old_stmts = std::mem::take(&mut block.stmts);
    let mut new_stmts = Vec::with_capacity(old_stmts.len());

    for (sid, mut stmt) in old_stmts {
        match &mut stmt {
            Stmt::Let { dst, dtype, expr } => {
                changed |= fold_pure_expr(expr, const_env, axis_env, range_facts, tensors);
                if let PureExpr::Const(c) = *expr {
                    if c.dtype() == *dtype {
                        const_env.insert(*dst, c);
                    }
                } else if let PureExpr::Axis(ax) = *expr {
                    if *dtype == DType::I32 {
                        axis_env.insert(*dst, ax);
                    }
                } else if let PureExpr::Cast {
                    arg,
                    to: DType::I32,
                    ..
                } = expr
                {
                    if let PureExpr::Axis(ax) = **arg {
                        if *dtype == DType::I32 {
                            axis_env.insert(*dst, ax);
                        }
                    }
                }
                range_facts.record_let(*dst, expr);
                new_stmts.push((sid, stmt));
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
            } => {
                changed |= fold_pure_expr(lhs, const_env, axis_env, range_facts, tensors);
                changed |= fold_pure_expr(rhs, const_env, axis_env, range_facts, tensors);
                let folded = match (&*lhs, &*rhs) {
                    (
                        PureExpr::Const(ReferenceScalar::I32(a)),
                        PureExpr::Const(ReferenceScalar::I32(b)),
                    ) if *b != 0 && !(*a == i32::MIN && *b == -1) => {
                        let r = if *is_rem {
                            a.rem_euclid(*b)
                        } else {
                            a.div_euclid(*b)
                        };
                        Some(ReferenceScalar::I32(r))
                    }
                    (
                        PureExpr::Const(ReferenceScalar::U32(a)),
                        PureExpr::Const(ReferenceScalar::U32(b)),
                    ) if *b != 0 => {
                        let r = if *is_rem { a % b } else { a / b };
                        Some(ReferenceScalar::U32(r))
                    }
                    _ => None,
                };
                if let Some(c) = folded {
                    if c.dtype() == *dtype {
                        const_env.insert(*dst, c);
                    }
                    new_stmts.push((
                        sid,
                        Stmt::Let {
                            dst: *dst,
                            dtype: *dtype,
                            expr: PureExpr::Const(c),
                        },
                    ));
                    changed = true;
                } else {
                    new_stmts.push((sid, stmt));
                }
            }
            Stmt::Load { indices, .. } => {
                for ix in indices.iter_mut() {
                    changed |= fold_pure_expr(ix, const_env, axis_env, range_facts, tensors);
                }
                new_stmts.push((sid, stmt));
            }
            Stmt::Store { indices, value, .. } => {
                for ix in indices.iter_mut() {
                    changed |= fold_pure_expr(ix, const_env, axis_env, range_facts, tensors);
                }
                changed |= fold_pure_expr(value, const_env, axis_env, range_facts, tensors);
                new_stmts.push((sid, stmt));
            }
            Stmt::Repack {
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                for ix in src_batch_indices.iter_mut() {
                    changed |= fold_pure_expr(ix, const_env, axis_env, range_facts, tensors);
                }
                if let Some(off) = src_byte_offset.as_mut() {
                    changed |= fold_pure_expr(off, const_env, axis_env, range_facts, tensors);
                }
                for ix in dst_batch_indices.iter_mut() {
                    changed |= fold_pure_expr(ix, const_env, axis_env, range_facts, tensors);
                }
                if let Some(r) = row_unit.as_mut() {
                    changed |= fold_pure_expr(r, const_env, axis_env, range_facts, tensors);
                }
                changed |= fold_pure_expr(k_unit, const_env, axis_env, range_facts, tensors);
                new_stmts.push((sid, stmt));
            }
            Stmt::Atomic { indices, args, .. } => {
                for ix in indices.iter_mut() {
                    changed |= fold_pure_expr(ix, const_env, axis_env, range_facts, tensors);
                }
                for a in args.iter_mut() {
                    changed |= fold_pure_expr(a, const_env, axis_env, range_facts, tensors);
                }
                new_stmts.push((sid, stmt));
            }
            Stmt::Check { cond, .. } => {
                changed |= fold_pure_expr(cond, const_env, axis_env, range_facts, tensors);
                if matches!(cond, PureExpr::Const(ReferenceScalar::Bool(true))) {
                    changed = true;
                } else {
                    range_facts.record_check(cond, tensors);
                    new_stmts.push((sid, stmt));
                }
            }
            Stmt::Return { .. } => {
                new_stmts.push((sid, stmt));
            }
            Stmt::If { .. } => {
                let Stmt::If {
                    mut cond,
                    mut then_block,
                    mut else_block,
                    joins,
                } = stmt
                else {
                    unreachable!()
                };
                changed |= fold_pure_expr(&mut cond, const_env, axis_env, range_facts, tensors);
                let all_scalar_joins = joins.iter().all(|(p, t, e)| {
                    matches!(
                        (p, t, e),
                        (
                            RegionParam::Scalar(..),
                            RegionValue::Scalar(..),
                            RegionValue::Scalar(..)
                        )
                    )
                });
                if let PureExpr::Const(ReferenceScalar::Bool(branch)) = cond {
                    if all_scalar_joins {
                        let mut live = if branch { then_block } else { else_block };
                        let old_scope = live.scope;
                        live.scope = parent_scope;
                        rewrite_scope_in_stmts(&mut live.stmts, old_scope, parent_scope);
                        for sc in scratch_decl_scopes.values_mut() {
                            if *sc == old_scope {
                                *sc = parent_scope;
                            }
                        }
                        fold_block_constants(
                            &mut live,
                            const_env,
                            axis_env,
                            range_facts,
                            tensors,
                            scratch_decl_scopes,
                            id_gen,
                            inside_for,
                        );
                        if !live.local_scratches.is_empty() {
                            block.local_scratches.extend(live.local_scratches);
                            block.local_scratches.sort_unstable();
                            block.local_scratches.dedup();
                        }
                        new_stmts.extend(live.stmts);
                        for (param, tv, ev) in joins {
                            if let RegionParam::Scalar(dst, dtype) = param {
                                let mut expr = match if branch { tv } else { ev } {
                                    RegionValue::Scalar(e, _) => e,
                                    _ => unreachable!(),
                                };
                                fold_pure_expr(&mut expr, const_env, axis_env, range_facts, tensors);
                                if let PureExpr::Const(c) = expr {
                                    if c.dtype() == dtype {
                                        const_env.insert(dst, c);
                                    }
                                } else if let PureExpr::Axis(ax) = expr {
                                    if dtype == DType::I32 {
                                        axis_env.insert(dst, ax);
                                    }
                                } else if let PureExpr::Cast {
                                    ref arg,
                                    to: DType::I32,
                                    ..
                                } = expr
                                {
                                    if let PureExpr::Axis(ax) = **arg {
                                        if dtype == DType::I32 {
                                            axis_env.insert(dst, ax);
                                        }
                                    }
                                }
                                range_facts.record_let(dst, &expr);
                                new_stmts.push((
                                    id_gen.fresh_stmt(),
                                    Stmt::Let { dst, dtype, expr },
                                ));
                            }
                        }
                        changed = true;
                        continue;
                    }
                }
                let mut then_env = const_env.clone();
                let mut then_axis_env = axis_env.clone();
                let mut then_facts = range_facts.clone();
                changed |= fold_block_constants(
                    &mut then_block,
                    &mut then_env,
                    &mut then_axis_env,
                    &mut then_facts,
                    tensors,
                    scratch_decl_scopes,
                    id_gen,
                    inside_for,
                );
                let mut else_env = const_env.clone();
                let mut else_axis_env = axis_env.clone();
                let mut else_facts = range_facts.clone();
                changed |= fold_block_constants(
                    &mut else_block,
                    &mut else_env,
                    &mut else_axis_env,
                    &mut else_facts,
                    tensors,
                    scratch_decl_scopes,
                    id_gen,
                    inside_for,
                );
                if joins.is_empty()
                    && then_block.stmts.is_empty()
                    && else_block.stmts.is_empty()
                {
                    changed = true;
                    continue;
                }
                new_stmts.push((
                    sid,
                    Stmt::If {
                        cond,
                        then_block,
                        else_block,
                        joins,
                    },
                ));
            }
            Stmt::For { .. } => {
                let Stmt::For {
                    domain,
                    axis,
                    start,
                    end,
                    step,
                    parallel,
                    mut carries,
                    mut body,
                } = stmt
                else {
                    unreachable!()
                };
                for (_, _, init, _) in carries.iter_mut() {
                    changed |= fold_pure_expr(init, const_env, axis_env, range_facts, tensors);
                }
                let is_empty = matches!(
                    (&start, &end, &step),
                    (SymExpr::Const(a), SymExpr::Const(b), SymExpr::Const(s))
                        if *s > 0 && a >= b
                ) || matches!((&start, &end), (SymExpr::Const(0), SymExpr::Const(0)));
                if is_empty {
                    for (carry_val, dtype, init_expr, _) in carries {
                        if let PureExpr::Const(c) = init_expr {
                            if c.dtype() == dtype {
                                const_env.insert(carry_val, c);
                            }
                        }
                        new_stmts.push((
                            id_gen.fresh_stmt(),
                            Stmt::Let {
                                dst: carry_val,
                                dtype,
                                expr: init_expr,
                            },
                        ));
                    }
                    changed = true;
                    continue;
                }
                let unit_start = match (&start, &end, &step) {
                    (SymExpr::Const(a), SymExpr::Const(b), SymExpr::Const(s))
                        if *s > 0
                            && *a < *b
                            && a.saturating_add(*s) >= *b
                            && *a >= i32::MIN as i64
                            && *a <= i32::MAX as i64 =>
                    {
                        Some(*a)
                    }
                    _ => None,
                };
                if let Some(a) = unit_start {
                    if carries.is_empty()
                        && parallel
                        && inside_for
                        && !block_has_carry_for(&body)
                    {
                        subst_axis_in_stmts(&mut body.stmts, axis, a);
                        let old_scope = body.scope;
                        body.scope = parent_scope;
                        rewrite_scope_in_stmts(&mut body.stmts, old_scope, parent_scope);
                        for sc in scratch_decl_scopes.values_mut() {
                            if *sc == old_scope {
                                *sc = parent_scope;
                            }
                        }
                        fold_block_constants(
                            &mut body,
                            const_env,
                            axis_env,
                            range_facts,
                            tensors,
                            scratch_decl_scopes,
                            id_gen,
                            inside_for,
                        );
                        if !body.local_scratches.is_empty() {
                            block.local_scratches.extend(body.local_scratches);
                            block.local_scratches.sort_unstable();
                            block.local_scratches.dedup();
                        }
                        new_stmts.extend(body.stmts);
                        changed = true;
                        continue;
                    }
                }
                let mut body_env = const_env.clone();
                let mut body_axis_env = axis_env.clone();
                let mut body_facts = range_facts.clone();
                body_facts.record_for_axis(axis, &start, &end, &step, tensors);
                for (cv, _, _, _) in &carries {
                    body_env.remove(cv);
                    body_axis_env.remove(cv);
                    body_facts.remove_val(*cv);
                }
                changed |= fold_block_constants(
                    &mut body,
                    &mut body_env,
                    &mut body_axis_env,
                    &mut body_facts,
                    tensors,
                    scratch_decl_scopes,
                    id_gen,
                    true,
                );
                for (_, _, _, next) in carries.iter_mut() {
                    changed |= fold_pure_expr(next, &body_env, &body_axis_env, &body_facts, tensors);
                }
                if carries.is_empty() && body.stmts.is_empty() {
                    changed = true;
                    continue;
                }
                new_stmts.push((
                    sid,
                    Stmt::For {
                        domain,
                        axis,
                        start,
                        end,
                        step,
                        parallel,
                        carries,
                        body,
                    },
                ));
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                for (_, _, init, _) in carries.iter_mut() {
                    changed |= fold_pure_expr(init, const_env, axis_env, range_facts, tensors);
                }
                let mut cond_env = const_env.clone();
                let mut cond_axis_env = axis_env.clone();
                let mut cond_facts = range_facts.clone();
                for (cv, _, _, _) in carries.iter() {
                    cond_env.remove(cv);
                    cond_axis_env.remove(cv);
                    cond_facts.remove_val(*cv);
                }
                changed |= fold_block_constants(
                    cond_block,
                    &mut cond_env,
                    &mut cond_axis_env,
                    &mut cond_facts,
                    tensors,
                    scratch_decl_scopes,
                    id_gen,
                    true,
                );
                changed |= fold_pure_expr(cond, &cond_env, &cond_axis_env, &cond_facts, tensors);
                let mut body_env = cond_env.clone();
                let mut body_axis_env = cond_axis_env.clone();
                let mut body_facts = cond_facts.clone();
                changed |= fold_block_constants(
                    body,
                    &mut body_env,
                    &mut body_axis_env,
                    &mut body_facts,
                    tensors,
                    scratch_decl_scopes,
                    id_gen,
                    true,
                );
                for (_, _, _, next) in carries.iter_mut() {
                    changed |= fold_pure_expr(next, &body_env, &body_axis_env, &body_facts, tensors);
                }
                new_stmts.push((sid, stmt));
            }
        }
    }

    block.stmts = new_stmts;
    changed
}

fn collect_used_vals_in_region_value(rv: &RegionValue, out: &mut HashSet<ValId>) {
    match rv {
        RegionValue::Scalar(expr, _) => {
            collect_vals_in_pure(expr, out);
        }
        RegionValue::Tuple(items) => {
            for item in items {
                collect_used_vals_in_region_value(item, out);
            }
        }
        RegionValue::Tensor(_) => {}
    }
}

fn collect_vals_in_sym(sym: &SymExpr, out: &mut HashSet<ValId>) {
    match sym {
        SymExpr::Param(v) => {
            out.insert(*v);
        }
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            collect_vals_in_sym(a, out);
            collect_vals_in_sym(b, out);
        }
    }
}

fn collect_used_vals_in_block(block: &Block, out: &mut HashSet<ValId>) {
    for rv in &block.yields {
        collect_used_vals_in_region_value(rv, out);
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { expr, .. } => collect_vals_in_pure(expr, out),
            Stmt::DivRem { lhs, rhs, .. } => {
                collect_vals_in_pure(lhs, out);
                collect_vals_in_pure(rhs, out);
            }
            Stmt::Load { indices, .. } => {
                for ix in indices {
                    collect_vals_in_pure(ix, out);
                }
            }
            Stmt::Store { indices, value, .. } => {
                for ix in indices {
                    collect_vals_in_pure(ix, out);
                }
                collect_vals_in_pure(value, out);
            }
            Stmt::Repack {
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                for ix in src_batch_indices {
                    collect_vals_in_pure(ix, out);
                }
                if let Some(off) = src_byte_offset {
                    collect_vals_in_pure(off, out);
                }
                for ix in dst_batch_indices {
                    collect_vals_in_pure(ix, out);
                }
                if let Some(r) = row_unit {
                    collect_vals_in_pure(r, out);
                }
                collect_vals_in_pure(k_unit, out);
            }
            Stmt::Atomic { indices, args, .. } => {
                for ix in indices {
                    collect_vals_in_pure(ix, out);
                }
                for a in args {
                    collect_vals_in_pure(a, out);
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                collect_vals_in_pure(cond, out);
                collect_used_vals_in_block(then_block, out);
                collect_used_vals_in_block(else_block, out);
                for (_, tv, ev) in joins {
                    collect_used_vals_in_region_value(tv, out);
                    collect_used_vals_in_region_value(ev, out);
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
                collect_vals_in_sym(start, out);
                collect_vals_in_sym(end, out);
                collect_vals_in_sym(step, out);
                for (_, _, init, next) in carries {
                    collect_vals_in_pure(init, out);
                    collect_vals_in_pure(next, out);
                }
                collect_used_vals_in_block(body, out);
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                collect_used_vals_in_block(cond_block, out);
                collect_vals_in_pure(cond, out);
                for (_, _, init, next) in carries {
                    collect_vals_in_pure(init, out);
                    collect_vals_in_pure(next, out);
                }
                collect_used_vals_in_block(body, out);
            }
            Stmt::Check { cond, .. } => collect_vals_in_pure(cond, out),
            Stmt::Return { value } => collect_used_vals_in_region_value(value, out),
        }
    }
}

fn sweep_dead_lets_in_block(block: &mut Block, used: &HashSet<ValId>) -> bool {
    let mut changed = false;
    let before = block.stmts.len();
    block.stmts.retain(|(_, stmt)| match stmt {
        Stmt::Let { dst, .. } => used.contains(dst),
        _ => true,
    });
    if block.stmts.len() != before {
        changed = true;
    }
    for (_, stmt) in &mut block.stmts {
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                changed |= sweep_dead_lets_in_block(then_block, used);
                changed |= sweep_dead_lets_in_block(else_block, used);
            }
            Stmt::For { body, .. } => {
                changed |= sweep_dead_lets_in_block(body, used);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                changed |= sweep_dead_lets_in_block(cond_block, used);
                changed |= sweep_dead_lets_in_block(body, used);
            }
            _ => {}
        }
    }
    changed
}

fn collect_used_tensors_in_region_value(rv: &RegionValue, out: &mut HashSet<TensorId>) {
    match rv {
        RegionValue::Tensor(tid) => {
            out.insert(*tid);
        }
        RegionValue::Tuple(items) => {
            for item in items {
                collect_used_tensors_in_region_value(item, out);
            }
        }
        RegionValue::Scalar(_, _) => {}
    }
}

fn collect_used_tensors_in_block(block: &Block, out: &mut HashSet<TensorId>) {
    for rv in &block.yields {
        collect_used_tensors_in_region_value(rv, out);
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { tensor, .. }
            | Stmt::Store { tensor, .. }
            | Stmt::Atomic { tensor, .. } => {
                out.insert(*tensor);
            }
            Stmt::Repack { src, dst, .. } => {
                out.insert(*src);
                out.insert(*dst);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                collect_used_tensors_in_block(then_block, out);
                collect_used_tensors_in_block(else_block, out);
                for (_, tv, ev) in joins {
                    collect_used_tensors_in_region_value(tv, out);
                    collect_used_tensors_in_region_value(ev, out);
                }
            }
            Stmt::For { body, .. } => collect_used_tensors_in_block(body, out),
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_used_tensors_in_block(cond_block, out);
                collect_used_tensors_in_block(body, out);
            }
            Stmt::Return { value } => collect_used_tensors_in_region_value(value, out),
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } => {}
        }
    }
}

fn eliminate_dead_lets(body: &mut Block, result: &RegionValue, tensors: &[TensorDecl]) -> bool {
    let mut any = false;
    for _ in 0..8 {
        let mut used = HashSet::new();
        let mut live_tensors = HashSet::new();
        collect_used_tensors_in_region_value(result, &mut live_tensors);
        collect_used_tensors_in_block(body, &mut live_tensors);
        collect_used_vals_in_region_value(result, &mut used);
        for decl in tensors {
            if live_tensors.contains(&decl.id) {
                collect_vals_in_sym(&decl.view.byte_offset, &mut used);
                for sym in decl.view.extents.iter().chain(decl.view.strides.iter()) {
                    collect_vals_in_sym(sym, &mut used);
                }
            }
        }
        collect_used_vals_in_block(body, &mut used);
        if !sweep_dead_lets_in_block(body, &used) {
            break;
        }
        any = true;
    }
    any
}

// ===========================================================================
// Pass 5: Invert uniform `Stmt::If` over same-domain pointwise `parallel for`
// nests, with intra-branch pointwise scratch scalarization & store-load
// forwarding (100% bit-exact under all contracts).
// ===========================================================================

/// Collects all `TensorId`s referenced anywhere in `expr` (via `Extent`).
fn collect_tensors_in_pure_all(expr: &PureExpr, out: &mut HashSet<TensorId>) {
    collect_extent_referenced_tensors_in_pure(expr, out);
}

/// Collects all `TensorId`s referenced anywhere in `stmt` (loads, stores,
/// atomics, repacks, extents, nested blocks).
fn collect_tensors_in_stmt_all(stmt: &Stmt, out: &mut HashSet<TensorId>) {
    match stmt {
        Stmt::Let { expr, .. } => collect_tensors_in_pure_all(expr, out),
        Stmt::DivRem { lhs, rhs, .. } => {
            collect_tensors_in_pure_all(lhs, out);
            collect_tensors_in_pure_all(rhs, out);
        }
        Stmt::Load {
            tensor, indices, ..
        } => {
            out.insert(*tensor);
            for ix in indices {
                collect_tensors_in_pure_all(ix, out);
            }
        }
        Stmt::Store {
            tensor,
            indices,
            value,
            ..
        } => {
            out.insert(*tensor);
            for ix in indices {
                collect_tensors_in_pure_all(ix, out);
            }
            collect_tensors_in_pure_all(value, out);
        }
        Stmt::Atomic {
            tensor,
            indices,
            args,
            slot_view,
            ..
        } => {
            out.insert(*tensor);
            for ix in indices {
                collect_tensors_in_pure_all(ix, out);
            }
            for v in args {
                collect_tensors_in_pure_all(v, out);
            }
            if let Some(crate::SlotViewBound::Contiguous {
                last_extent,
                last_index,
                ..
            }) = slot_view
            {
                collect_extent_referenced_tensors_in_sym(last_extent, out);
                collect_tensors_in_pure_all(last_index, out);
            }
        }
        Stmt::Repack {
            src,
            dst,
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            out.insert(*src);
            out.insert(*dst);
            for ix in src_batch_indices {
                collect_tensors_in_pure_all(ix, out);
            }
            if let Some(off) = src_byte_offset {
                collect_tensors_in_pure_all(off, out);
            }
            for ix in dst_batch_indices {
                collect_tensors_in_pure_all(ix, out);
            }
            if let Some(ru) = row_unit {
                collect_tensors_in_pure_all(ru, out);
            }
            collect_tensors_in_pure_all(k_unit, out);
        }
        Stmt::Check { cond, .. } => collect_tensors_in_pure_all(cond, out),
        Stmt::Return { value } => collect_tensors_in_region_value_all(value, out),
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            collect_tensors_in_pure_all(cond, out);
            collect_tensors_in_block_all(then_block, out);
            collect_tensors_in_block_all(else_block, out);
            for (_, t, e) in joins {
                collect_tensors_in_region_value_all(t, out);
                collect_tensors_in_region_value_all(e, out);
            }
        }
        Stmt::For {
            carries, body, ..
        } => {
            for (_, _, init, next) in carries {
                collect_tensors_in_pure_all(init, out);
                collect_tensors_in_pure_all(next, out);
            }
            collect_tensors_in_block_all(body, out);
        }
        Stmt::While {
            cond_block,
            carries,
            body,
            ..
        } => {
            collect_tensors_in_block_all(cond_block, out);
            for (_, _, init, next) in carries {
                collect_tensors_in_pure_all(init, out);
                collect_tensors_in_pure_all(next, out);
            }
            collect_tensors_in_block_all(body, out);
        }
    }
}

fn collect_tensors_in_region_value_all(rv: &RegionValue, out: &mut HashSet<TensorId>) {
    match rv {
        RegionValue::Scalar(e, _) => collect_tensors_in_pure_all(e, out),
        RegionValue::Tensor(tid) => {
            out.insert(*tid);
        }
        RegionValue::Tuple(items) => {
            for it in items {
                collect_tensors_in_region_value_all(it, out);
            }
        }
    }
}

fn collect_tensors_in_block_all(block: &Block, out: &mut HashSet<TensorId>) {
    for (_, stmt) in &block.stmts {
        collect_tensors_in_stmt_all(stmt, out);
    }
    for y in &block.yields {
        collect_tensors_in_region_value_all(y, out);
    }
}

/// Resolves whether `expr` equals `Axis(target_ax)` through `Let` aliases and
/// lossless integer casts.
fn expr_matches_axis(
    expr: &PureExpr,
    target_ax: AxisId,
    let_defs: &HashMap<ValId, &PureExpr>,
) -> bool {
    let mut cur = expr;
    for _ in 0..8 {
        match cur {
            PureExpr::Axis(ax) => return *ax == target_ax,
            PureExpr::Val(v) => {
                if let Some(next) = let_defs.get(v) {
                    cur = next;
                } else {
                    return false;
                }
            }
            PureExpr::Cast { arg, from, to }
                if matches!(
                    (from, to),
                    (DType::I32, DType::I32)
                        | (DType::I32, DType::U32)
                        | (DType::I32, DType::U64)
                        | (DType::U32, DType::U32)
                        | (DType::U32, DType::I32)
                        | (DType::U32, DType::U64)
                ) =>
            {
                cur = arg;
            }
            _ => return false,
        }
    }
    false
}

fn indices_match_axes(
    indices: &[PureExpr],
    axes: &[AxisId],
    let_defs: &HashMap<ValId, &PureExpr>,
) -> bool {
    indices.len() == axes.len()
        && indices
            .iter()
            .zip(axes.iter())
            .all(|(ix, &ax)| expr_matches_axis(ix, ax, let_defs))
}

struct ExtractedParNest<'a> {
    axes: Vec<AxisId>,
    extents: Vec<SymExpr>,
    domains: Vec<WorkDomainId>,
    outer_scopes: Vec<ControlScopeId>,
    outer_local_scratches: Vec<TensorId>,
    inner_body: &'a Block,
}

/// Unwraps a pure parallel-for nest of depth `k >= 1` (`start == 0`, `step == 1`,
/// `carries.is_empty()`, `params.is_empty()`, `yields.is_empty()`).
fn unwrap_parallel_nest<'a>(
    stmt: &'a Stmt,
    domain_kind: &HashMap<WorkDomainId, WorkDomainKind>,
) -> Option<ExtractedParNest<'a>> {
    let mut axes = Vec::new();
    let mut extents = Vec::new();
    let mut domains = Vec::new();
    let mut outer_scopes = Vec::new();
    let mut outer_local_scratches = Vec::new();
    let mut cur_stmt = stmt;
    loop {
        let Stmt::For {
            domain,
            axis,
            start,
            end,
            step,
            carries,
            body,
            parallel,
        } = cur_stmt
        else {
            break;
        };
        if !*parallel
            || domain_kind.get(domain) != Some(&WorkDomainKind::Parallel)
            || start.simplify() != SymExpr::Const(0)
            || step.simplify() != SymExpr::Const(1)
            || !carries.is_empty()
            || !body.params.is_empty()
            || !body.yields.is_empty()
        {
            break;
        }
        axes.push(*axis);
        extents.push(end.simplify());
        domains.push(*domain);
        if body.stmts.len() == 1 {
            let (_, next) = &body.stmts[0];
            if let Stmt::For {
                domain: nd,
                start: ns,
                step: nstep,
                carries: nc,
                body: nb,
                ..
            } = next
            {
                if domain_kind.get(nd) == Some(&WorkDomainKind::Parallel)
                    && ns.simplify() == SymExpr::Const(0)
                    && nstep.simplify() == SymExpr::Const(1)
                    && nc.is_empty()
                    && nb.params.is_empty()
                    && nb.yields.is_empty()
                {
                    outer_scopes.push(body.scope);
                    outer_local_scratches.extend(body.local_scratches.iter().copied());
                    cur_stmt = next;
                    continue;
                }
            }
        }
        return Some(ExtractedParNest {
            axes,
            extents,
            domains,
            outer_scopes,
            outer_local_scratches,
            inner_body: body,
        });
    }
    None
}

enum BranchItem<'a> {
    Uniform(StmtId, &'a Stmt),
    ParNest(ExtractedParNest<'a>),
}

/// Validates that `block` consists solely of uniform pure/read-only scalar stmts
/// and same-extent pointwise `parallel for` nests.
fn analyze_uniform_if_branch<'a>(
    block: &'a Block,
    domain_kind: &HashMap<WorkDomainId, WorkDomainKind>,
    expected_extents: &mut Option<Vec<SymExpr>>,
) -> Option<(Vec<BranchItem<'a>>, HashSet<TensorId>, HashSet<TensorId>)> {
    if !block.params.is_empty() || !block.yields.is_empty() {
        return None;
    }
    let mut items = Vec::with_capacity(block.stmts.len());
    let mut uniform_read_tensors = HashSet::new();
    let mut written_tensors = HashSet::new();

    for (sid, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { .. } | Stmt::DivRem { .. } => {
                items.push(BranchItem::Uniform(*sid, stmt));
            }
            Stmt::Load { tensor, .. } => {
                uniform_read_tensors.insert(*tensor);
                items.push(BranchItem::Uniform(*sid, stmt));
            }
            Stmt::For { .. } => {
                let nest = unwrap_parallel_nest(stmt, domain_kind)?;
                if let Some(exp) = expected_extents.as_ref() {
                    if *exp != nest.extents {
                        return None;
                    }
                } else {
                    *expected_extents = Some(nest.extents.clone());
                }
                // Check nest body for forbidden ops and collect written tensors.
                fn scan_nest_body<'b>(
                    blk: &'b Block,
                    written: &mut HashSet<TensorId>,
                ) -> bool {
                    for (_, s) in &blk.stmts {
                        match s {
                            Stmt::Atomic { .. }
                            | Stmt::Repack { .. }
                            | Stmt::Return { .. }
                            | Stmt::While { .. }
                            | Stmt::For { .. } => return false,
                            Stmt::Store { tensor, .. } => {
                                written.insert(*tensor);
                            }
                            Stmt::If {
                                then_block,
                                else_block,
                                ..
                            } => {
                                if !scan_nest_body(then_block, written)
                                    || !scan_nest_body(else_block, written)
                                {
                                    return false;
                                }
                            }
                            _ => {}
                        }
                    }
                    true
                }
                if !scan_nest_body(nest.inner_body, &mut written_tensors) {
                    return None;
                }
                items.push(BranchItem::ParNest(nest));
            }
            _ => return None,
        }
    }

    // Verify pointwise independence: every load/store of any tensor in
    // `written_tensors` inside every parallel nest must index exactly `[ax_0..ax_{k-1}]`,
    // and no uniform load may read a tensor written in this branch.
    if uniform_read_tensors
        .iter()
        .any(|t| written_tensors.contains(t))
    {
        return None;
    }
    for item in &items {
        if let BranchItem::ParNest(nest) = item {
            let mut let_defs: HashMap<ValId, &PureExpr> = HashMap::new();
            fn check_pointwise<'b>(
                blk: &'b Block,
                axes: &[AxisId],
                written: &HashSet<TensorId>,
                let_defs: &mut HashMap<ValId, &'b PureExpr>,
            ) -> bool {
                for (_, s) in &blk.stmts {
                    match s {
                        Stmt::Let { dst, expr, .. } => {
                            let_defs.insert(*dst, expr);
                        }
                        Stmt::Load {
                            tensor, indices, ..
                        }
                        | Stmt::Store {
                            tensor, indices, ..
                        } => {
                            if written.contains(tensor)
                                && !indices_match_axes(indices, axes, let_defs)
                            {
                                return false;
                            }
                        }
                        Stmt::If {
                            then_block,
                            else_block,
                            ..
                        } => {
                            if !check_pointwise(then_block, axes, written, let_defs)
                                || !check_pointwise(else_block, axes, written, let_defs)
                            {
                                return false;
                            }
                        }
                        Stmt::For { body, .. } => {
                            if !check_pointwise(body, axes, written, let_defs) {
                                return false;
                            }
                        }
                        _ => {}
                    }
                }
                true
            }
            if !check_pointwise(nest.inner_body, &nest.axes, &written_tensors, &mut let_defs) {
                return None;
            }
        }
    }

    Some((items, written_tensors, uniform_read_tensors))
}

fn remap_axes_in_pure(expr: &mut PureExpr, ax_map: &HashMap<AxisId, AxisId>) {
    match expr {
        PureExpr::Axis(ax) => {
            if let Some(&new_ax) = ax_map.get(ax) {
                *ax = new_ax;
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => remap_axes_in_pure(arg, ax_map),
        PureExpr::Binary { lhs, rhs, .. } => {
            remap_axes_in_pure(lhs, ax_map);
            remap_axes_in_pure(rhs, ax_map);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                remap_axes_in_pure(a, ax_map);
            }
        }
        PureExpr::Fma { a, b, c, .. } => {
            remap_axes_in_pure(a, ax_map);
            remap_axes_in_pure(b, ax_map);
            remap_axes_in_pure(c, ax_map);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            remap_axes_in_pure(cond, ax_map);
            remap_axes_in_pure(then_val, ax_map);
            remap_axes_in_pure(else_val, ax_map);
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => {}
    }
}

fn remap_axes_in_region_value(rv: &mut RegionValue, ax_map: &HashMap<AxisId, AxisId>) {
    match rv {
        RegionValue::Scalar(e, _) => remap_axes_in_pure(e, ax_map),
        RegionValue::Tuple(items) => {
            for it in items {
                remap_axes_in_region_value(it, ax_map);
            }
        }
        RegionValue::Tensor(_) => {}
    }
}

fn remap_axes_and_scope_in_stmt(
    stmt: &mut Stmt,
    ax_map: &HashMap<AxisId, AxisId>,
    new_scope: ControlScopeId,
    new_domain: WorkDomainId,
    old_top_scope: Option<ControlScopeId>,
    old_top_domain: Option<WorkDomainId>,
) {
    let rewrite_scope = |s: &mut ControlScopeId| {
        if old_top_scope.map_or(true, |old| *s == old) {
            *s = new_scope;
        }
    };
    let rewrite_domain = |d: &mut WorkDomainId| {
        if old_top_domain.map_or(true, |old| *d == old) {
            *d = new_domain;
        }
    };
    match stmt {
        Stmt::Let { expr, .. } => remap_axes_in_pure(expr, ax_map),
        Stmt::DivRem { lhs, rhs, .. } => {
            remap_axes_in_pure(lhs, ax_map);
            remap_axes_in_pure(rhs, ax_map);
        }
        Stmt::Load { scope, indices, .. } => {
            rewrite_scope(scope);
            for ix in indices {
                remap_axes_in_pure(ix, ax_map);
            }
        }
        Stmt::Store {
            scope,
            indices,
            value,
            ..
        } => {
            rewrite_scope(scope);
            for ix in indices {
                remap_axes_in_pure(ix, ax_map);
            }
            remap_axes_in_pure(value, ax_map);
        }
        Stmt::Check { cond, .. } => {
            remap_axes_in_pure(cond, ax_map);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            remap_axes_in_pure(cond, ax_map);
            rewrite_domain(&mut then_block.domain);
            rewrite_domain(&mut else_block.domain);
            for (_, s) in &mut then_block.stmts {
                remap_axes_and_scope_in_stmt(
                    s,
                    ax_map,
                    then_block.scope,
                    then_block.domain,
                    old_top_scope,
                    old_top_domain,
                );
            }
            for y in &mut then_block.yields {
                remap_axes_in_region_value(y, ax_map);
            }
            for (_, s) in &mut else_block.stmts {
                remap_axes_and_scope_in_stmt(
                    s,
                    ax_map,
                    else_block.scope,
                    else_block.domain,
                    old_top_scope,
                    old_top_domain,
                );
            }
            for y in &mut else_block.yields {
                remap_axes_in_region_value(y, ax_map);
            }
            for (_, t, e) in joins {
                remap_axes_in_region_value(t, ax_map);
                remap_axes_in_region_value(e, ax_map);
            }
        }
        Stmt::For {
            carries, body, ..
        } => {
            for (_, _, init, next) in carries {
                remap_axes_in_pure(init, ax_map);
                remap_axes_in_pure(next, ax_map);
            }
            for (_, s) in &mut body.stmts {
                remap_axes_and_scope_in_stmt(
                    s,
                    ax_map,
                    body.scope,
                    body.domain,
                    old_top_scope,
                    old_top_domain,
                );
            }
            for y in &mut body.yields {
                remap_axes_in_region_value(y, ax_map);
            }
        }
        _ => {}
    }
}

/// Collect all `TensorId`s read (loaded, atomically accessed, or repacked as src)
/// anywhere in `stmt`, recursively across nested control flow.
fn collect_read_tensors_in_stmt(stmt: &Stmt, out: &mut HashSet<TensorId>) {
    match stmt {
        Stmt::Load { tensor, .. } | Stmt::Atomic { tensor, .. } => {
            out.insert(*tensor);
        }
        Stmt::Repack { src, .. } => {
            out.insert(*src);
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (_, s) in &then_block.stmts {
                collect_read_tensors_in_stmt(s, out);
            }
            for (_, s) in &else_block.stmts {
                collect_read_tensors_in_stmt(s, out);
            }
        }
        Stmt::For { body, .. } => {
            for (_, s) in &body.stmts {
                collect_read_tensors_in_stmt(s, out);
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            for (_, s) in &cond_block.stmts {
                collect_read_tensors_in_stmt(s, out);
            }
            for (_, s) in &body.stmts {
                collect_read_tensors_in_stmt(s, out);
            }
        }
        _ => {}
    }
}

/// Straight-line pointwise store-to-load forwarding and dead-store elimination
/// for dense tensors indexed at `[new_axes]`. Scratch tensors in `private_scratch`
/// (not referenced outside this `If`) have their stores elided ONLY when every
/// load of that tensor in the branch was replaced by forwarding (no remaining
/// reads anywhere in the branch, including nested `If`s).
fn forward_pointwise_branch_stmts(
    stmts: Vec<(StmtId, Stmt)>,
    new_axes: &[AxisId],
    tensors: &[TensorDecl],
    private_scratch: &HashSet<TensorId>,
    id_gen: &mut IdGen,
) -> Vec<(StmtId, Stmt)> {
    let mut out: Vec<Option<(StmtId, Stmt)>> = Vec::with_capacity(stmts.len() * 2);
    // Maps TensorId -> (stored ValId, decoded DType, optional index in `out` of the Store)
    let mut live: HashMap<TensorId, (ValId, DType, Option<usize>)> = HashMap::new();
    let mut let_defs: HashMap<ValId, PureExpr> = HashMap::new();

    for (sid, stmt) in stmts {
        let let_ref: HashMap<ValId, &PureExpr> = let_defs.iter().map(|(k, v)| (*k, v)).collect();
        match stmt {
            Stmt::Let { dst, dtype, expr } => {
                let_defs.insert(dst, expr.clone());
                out.push(Some((sid, Stmt::Let { dst, dtype, expr })));
            }
            Stmt::Load {
                scope,
                dst,
                tensor,
                indices,
                component,
                dtype,
            } => {
                if component.is_none() {
                    if let Some(&(v_stored, elem_dt, _)) = live.get(&tensor) {
                        if indices_match_axes(&indices, new_axes, &let_ref) {
                            let expr = if dtype == elem_dt {
                                PureExpr::Val(v_stored)
                            } else {
                                PureExpr::Cast {
                                    arg: Box::new(PureExpr::Val(v_stored)),
                                    from: elem_dt,
                                    to: dtype,
                                }
                            };
                            let_defs.insert(dst, expr.clone());
                            out.push(Some((sid, Stmt::Let { dst, dtype, expr })));
                            continue;
                        }
                    }
                }
                // An unforwarded load observes the previous store, so a later
                // store must not dead-store-eliminate it.
                if let Some(entry) = live.get_mut(&tensor) {
                    entry.2 = None;
                }
                out.push(Some((
                    sid,
                    Stmt::Load {
                        scope,
                        dst,
                        tensor,
                        indices,
                        component,
                        dtype,
                    },
                )));
            }
            Stmt::Store {
                scope,
                tensor,
                indices,
                value,
            } => {
                let tdecl = &tensors[tensor.0 as usize];
                let is_dense = matches!(
                    registry::representation_info(tdecl.view.repr).kind,
                    registry::RepresentationKind::Dense(_)
                );
                if is_dense && indices_match_axes(&indices, new_axes, &let_ref) {
                    let elem_dt = tdecl.view.decoded_dtype;
                    let elem_repr = tdecl.view.repr;
                    // If we already stored to this exact tensor element in this
                    // straight-line block with no intervening unforwarded load
                    // or control-flow observer, the earlier store is dead.
                    if let Some((_, _, Some(prev_store_idx))) = live.get(&tensor) {
                        out[*prev_store_idx] = None;
                    }
                    let rounded = match &value {
                        PureExpr::RoundTo { repr, dtype, .. }
                            if *repr == elem_repr && *dtype == elem_dt =>
                        {
                            value.clone()
                        }
                        _ if elem_dt == DType::F32
                            || !matches!(elem_dt, DType::F16 | DType::BF16) =>
                        {
                            value.clone()
                        }
                        _ => PureExpr::RoundTo {
                            arg: Box::new(value.clone()),
                            repr: elem_repr,
                            dtype: elem_dt,
                        },
                    };
                    let v_stored = id_gen.fresh_val();
                    let let_sid = id_gen.fresh_stmt();
                    let_defs.insert(v_stored, rounded.clone());
                    out.push(Some((
                        let_sid,
                        Stmt::Let {
                            dst: v_stored,
                            dtype: elem_dt,
                            expr: rounded,
                        },
                    )));
                    let idx = out.len();
                    out.push(Some((
                        sid,
                        Stmt::Store {
                            scope,
                            tensor,
                            indices,
                            value: PureExpr::Val(v_stored),
                        },
                    )));
                    live.insert(tensor, (v_stored, elem_dt, Some(idx)));
                } else {
                    live.remove(&tensor);
                    out.push(Some((
                        sid,
                        Stmt::Store {
                            scope,
                            tensor,
                            indices,
                            value,
                        },
                    )));
                }
            }
            other => {
                // Any compound statement that mentions a tracked tensor invalidates
                // its straight-line forwarding entry. Pure scalar `If`s (such as
                // `if g > limit` or `if function == 1`) mention no tensors and leave
                // `live` intact.
                let mut touched = HashSet::new();
                collect_tensors_in_stmt_all(&other, &mut touched);
                for tid in touched {
                    live.remove(&tid);
                }
                out.push(Some((sid, other)));
            }
        }
    }

    // Only elide stores to `private_scratch` tensors that have ZERO remaining
    // reads anywhere in the rewritten branch (including inside nested `If`s).
    if !private_scratch.is_empty() {
        let mut remaining_reads = HashSet::new();
        for (_, stmt) in out.iter().flatten() {
            collect_read_tensors_in_stmt(stmt, &mut remaining_reads);
        }
        for slot in &mut out {
            if let Some((_, Stmt::Store { tensor, .. })) = slot {
                if private_scratch.contains(tensor) && !remaining_reads.contains(tensor) {
                    *slot = None;
                }
            }
        }
    }

    out.into_iter().flatten().collect()
}

fn invert_uniform_if_over_parallel_loops(
    tensors: &[TensorDecl],
    body: &mut Block,
    result: &RegionValue,
    work_domains: &mut Vec<WorkDomainRecord>,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    id_gen: &mut IdGen,
) -> bool {
    let mut domain_kind: HashMap<WorkDomainId, WorkDomainKind> = work_domains
        .iter()
        .map(|d| (d.id, d.kind))
        .collect();
    let domain_effect: HashMap<WorkDomainId, bool> = work_domains
        .iter()
        .map(|d| (d.id, d.has_observable_side_effect))
        .collect();

    let mut changed = false;
    let mut removed_domains: HashSet<WorkDomainId> = HashSet::new();
    let parent_scope = body.scope;
    let parent_domain = body.domain;

    let stmt_count = body.stmts.len();
    for idx in 0..stmt_count {
        let should_invert = {
            let (_, stmt) = &body.stmts[idx];
            match stmt {
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } if joins.is_empty() => {
                    let mut expected_extents = None;
                    let then_ok =
                        analyze_uniform_if_branch(then_block, &domain_kind, &mut expected_extents);
                    let else_ok =
                        analyze_uniform_if_branch(else_block, &domain_kind, &mut expected_extents);
                    match (then_ok, else_ok, expected_extents) {
                        (
                            Some((_, _, then_uniform_reads)),
                            Some((_, _, else_uniform_reads)),
                            Some(extents),
                        ) if !extents.is_empty() => {
                            let has_prologue_load = !then_uniform_reads.is_empty()
                                || !else_uniform_reads.is_empty();
                            let all_extents_positive = extents
                                .iter()
                                .all(|e| matches!(e.simplify(), SymExpr::Const(c) if c > 0));
                            // Do not sink a branch-level prologue load into a
                            // potentially zero-trip parallel loop (in the source,
                            // the prologue load executes even when the loop runs 0 times).
                            !has_prologue_load || all_extents_positive
                        }
                        _ => false,
                    }
                }
                _ => false,
            }
        };
        if !should_invert {
            continue;
        }

        // Collect all tensors referenced anywhere OUTSIDE `body.stmts[idx]`.
        let mut external_tensors = HashSet::new();
        collect_tensors_in_region_value_all(result, &mut external_tensors);
        for (j, (_, s)) in body.stmts.iter().enumerate() {
            if j != idx {
                collect_tensors_in_stmt_all(s, &mut external_tensors);
            }
        }
        for y in &body.yields {
            collect_tensors_in_region_value_all(y, &mut external_tensors);
        }

        let (if_sid, if_stmt) = &body.stmts[idx];
        let if_sid = *if_sid;
        let Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } = if_stmt
        else {
            unreachable!()
        };

        let mut expected_extents = None;
        let (then_items, then_written, _) =
            analyze_uniform_if_branch(then_block, &domain_kind, &mut expected_extents).unwrap();
        let (else_items, else_written, _) =
            analyze_uniform_if_branch(else_block, &domain_kind, &mut expected_extents).unwrap();
        let extents = expected_extents.unwrap();
        let depth = extents.len();

        // Any dense Scratch tensor written inside this `If` and NOT referenced
        // outside it is private to this `If` and can be completely scalarized.
        let mut private_scratch = HashSet::new();
        for tid in then_written.iter().chain(else_written.iter()) {
            if !external_tensors.contains(tid)
                && tensors[tid.0 as usize].role == TensorRole::Scratch
                && matches!(
                    registry::representation_info(tensors[tid.0 as usize].view.repr).kind,
                    registry::RepresentationKind::Dense(_)
                )
            {
                private_scratch.insert(*tid);
            }
        }

        // Allocate `depth` fresh outer parallel axes, scopes, and work domains.
        let new_axes: Vec<AxisId> = (0..depth).map(|_| id_gen.fresh_axis()).collect();
        let new_scopes: Vec<ControlScopeId> = (0..depth).map(|_| id_gen.fresh_scope()).collect();
        let mut any_effect = false;
        for item in then_items.iter().chain(else_items.iter()) {
            if let BranchItem::ParNest(nest) = item {
                for &d in &nest.domains {
                    removed_domains.insert(d);
                    if domain_effect.get(&d).copied().unwrap_or(false) {
                        any_effect = true;
                    }
                }
            }
        }
        let new_domains: Vec<WorkDomainId> = (0..depth)
            .map(|_| {
                let d = id_gen.fresh_domain(work_domains, WorkDomainKind::Parallel, any_effect);
                domain_kind.insert(d, WorkDomainKind::Parallel);
                d
            })
            .collect();
        let inner_domain = *new_domains.last().unwrap();
        let new_then_scope = id_gen.fresh_scope();
        let new_else_scope = id_gen.fresh_scope();

        // Map eliminated scopes to their new lexical owners and transfer
        // `Block::local_scratches` so lexical scratch ownership never goes stale:
        // - Branch-level scratches (`then_block`, `else_block`, intermediate
        //   peeled loop scopes) span across the inverted parallel loops and
        //   re-parent to `parent_scope` (`body.local_scratches`).
        // - Per-iteration scratches declared inside a branch's `nest.inner_body`
        //   remain scoped to that inverted branch (`new_then_scope` / `new_else_scope`).
        let mut scope_remap: HashMap<ControlScopeId, ControlScopeId> = HashMap::new();
        scope_remap.insert(then_block.scope, parent_scope);
        scope_remap.insert(else_block.scope, parent_scope);
        let mut parent_transferred_scratches: Vec<TensorId> = Vec::new();
        parent_transferred_scratches.extend(then_block.local_scratches.iter().copied());
        parent_transferred_scratches.extend(else_block.local_scratches.iter().copied());

        let mut new_then_scratches: Vec<TensorId> = Vec::new();
        for item in &then_items {
            if let BranchItem::ParNest(nest) = item {
                for &sc in &nest.outer_scopes {
                    scope_remap.insert(sc, parent_scope);
                }
                parent_transferred_scratches.extend(nest.outer_local_scratches.iter().copied());
                scope_remap.insert(nest.inner_body.scope, new_then_scope);
                new_then_scratches.extend(nest.inner_body.local_scratches.iter().copied());
            }
        }
        new_then_scratches.sort_unstable();
        new_then_scratches.dedup();

        let mut new_else_scratches: Vec<TensorId> = Vec::new();
        for item in &else_items {
            if let BranchItem::ParNest(nest) = item {
                for &sc in &nest.outer_scopes {
                    scope_remap.insert(sc, parent_scope);
                }
                parent_transferred_scratches.extend(nest.outer_local_scratches.iter().copied());
                scope_remap.insert(nest.inner_body.scope, new_else_scope);
                new_else_scratches.extend(nest.inner_body.local_scratches.iter().copied());
            }
        }
        new_else_scratches.sort_unstable();
        new_else_scratches.dedup();

        let flatten_branch = |items: Vec<BranchItem<'_>>,
                              branch_scope: ControlScopeId,
                              old_branch_scope: ControlScopeId,
                              id_gen: &mut IdGen|
         -> Vec<(StmtId, Stmt)> {
            let mut flat = Vec::new();
            for item in items {
                match item {
                    BranchItem::Uniform(sid, s) => {
                        let mut cloned = s.clone();
                        let empty_map = HashMap::new();
                        remap_axes_and_scope_in_stmt(
                            &mut cloned,
                            &empty_map,
                            branch_scope,
                            inner_domain,
                            Some(old_branch_scope),
                            None,
                        );
                        flat.push((sid, cloned));
                    }
                    BranchItem::ParNest(nest) => {
                        let ax_map: HashMap<AxisId, AxisId> = nest
                            .axes
                            .iter()
                            .copied()
                            .zip(new_axes.iter().copied())
                            .collect();
                        let old_inner_scope = nest.inner_body.scope;
                        let old_inner_domain = nest.inner_body.domain;
                        for (sid, s) in &nest.inner_body.stmts {
                            let mut cloned = s.clone();
                            remap_axes_and_scope_in_stmt(
                                &mut cloned,
                                &ax_map,
                                branch_scope,
                                inner_domain,
                                Some(old_inner_scope),
                                Some(old_inner_domain),
                            );
                            flat.push((*sid, cloned));
                        }
                    }
                }
            }
            forward_pointwise_branch_stmts(flat, &new_axes, tensors, &private_scratch, id_gen)
        };

        let new_then_stmts =
            flatten_branch(then_items, new_then_scope, then_block.scope, id_gen);
        let new_else_stmts =
            flatten_branch(else_items, new_else_scope, else_block.scope, id_gen);

        let inner_if = Stmt::If {
            cond: cond.clone(),
            then_block: Block {
                scope: new_then_scope,
                domain: inner_domain,
                params: Vec::new(),
                stmts: new_then_stmts,
                yields: Vec::new(),
                local_scratches: new_then_scratches,
            },
            else_block: Block {
                scope: new_else_scope,
                domain: inner_domain,
                params: Vec::new(),
                stmts: new_else_stmts,
                yields: Vec::new(),
                local_scratches: new_else_scratches,
            },
            joins: Vec::new(),
        };

        // Wrap `inner_if` in the `depth` outer parallel loops (innermost -> outermost).
        let mut wrapped = (if_sid, inner_if);
        for d in (0..depth).rev() {
            let for_sid = id_gen.fresh_stmt();
            let for_stmt = Stmt::For {
                domain: new_domains[d],
                axis: new_axes[d],
                start: SymExpr::Const(0),
                end: extents[d].clone(),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    scope: new_scopes[d],
                    domain: new_domains[d],
                    params: Vec::new(),
                    stmts: vec![wrapped],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
            };
            wrapped = (for_sid, for_stmt);
        }

        body.stmts[idx] = wrapped;
        if !parent_transferred_scratches.is_empty() {
            body.local_scratches.extend(parent_transferred_scratches);
            body.local_scratches.sort_unstable();
            body.local_scratches.dedup();
        }

        // Re-parent any scratch declaration scopes that pointed into eliminated scopes.
        for sc in scratch_decl_scopes.values_mut() {
            if let Some(&new_sc) = scope_remap.get(sc) {
                *sc = new_sc;
            }
        }
        let _ = parent_domain;
        changed = true;
    }

    if changed {
        if !removed_domains.is_empty() {
            work_domains.retain(|d| !removed_domains.contains(&d.id));
        }
        eliminate_dead_lets(body, result, tensors);
    }
    changed
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CanonValExpr {
    LoopAxis,
    Axis(AxisId),
    Val(ValId),
    Const(ReferenceScalar),
    Extent(TensorId, usize),
    Load {
        tensor: TensorId,
        indices: Vec<CanonValExpr>,
        dtype: DType,
        component: Option<crate::QuantizedComponent>,
    },
    Unary {
        op: UnaryOp,
        arg: Box<CanonValExpr>,
        dtype: DType,
    },
    RoundTo {
        arg: Box<CanonValExpr>,
        repr: crate::RepresentationId,
        dtype: DType,
    },
    Cast {
        arg: Box<CanonValExpr>,
        from: DType,
        to: DType,
    },
    Bitcast {
        arg: Box<CanonValExpr>,
        to: DType,
    },
    Binary {
        op: PureBinaryOp,
        lhs: Box<CanonValExpr>,
        rhs: Box<CanonValExpr>,
        dtype: DType,
    },
    Math {
        op: PureMathOp,
        args: Vec<CanonValExpr>,
        dtype: DType,
    },
    Fma {
        a: Box<CanonValExpr>,
        b: Box<CanonValExpr>,
        c: Box<CanonValExpr>,
        dtype: DType,
    },
    Select {
        cond: Box<CanonValExpr>,
        then_val: Box<CanonValExpr>,
        else_val: Box<CanonValExpr>,
        dtype: DType,
    },
}

fn canonicalize_pure_with_loads(
    expr: &PureExpr,
    loop_axis: AxisId,
    lets: &HashMap<ValId, PureExpr>,
    loads: &HashMap<ValId, (TensorId, Vec<PureExpr>, DType, Option<crate::QuantizedComponent>)>,
    depth: usize,
) -> Option<CanonValExpr> {
    if depth > 24 {
        return None;
    }
    match expr {
        PureExpr::Axis(ax) => {
            if *ax == loop_axis {
                Some(CanonValExpr::LoopAxis)
            } else {
                Some(CanonValExpr::Axis(*ax))
            }
        }
        PureExpr::Val(v) => {
            if let Some(e) = lets.get(v) {
                canonicalize_pure_with_loads(e, loop_axis, lets, loads, depth + 1)
            } else if let Some((tid, idxs, dt, comp)) = loads.get(v) {
                let mut c_idxs = Vec::with_capacity(idxs.len());
                for ix in idxs {
                    c_idxs.push(canonicalize_pure_with_loads(
                        ix,
                        loop_axis,
                        lets,
                        loads,
                        depth + 1,
                    )?);
                }
                Some(CanonValExpr::Load {
                    tensor: *tid,
                    indices: c_idxs,
                    dtype: *dt,
                    component: *comp,
                })
            } else {
                Some(CanonValExpr::Val(*v))
            }
        }
        PureExpr::Const(c) => Some(CanonValExpr::Const(*c)),
        PureExpr::Extent { tensor, axis } => Some(CanonValExpr::Extent(*tensor, *axis)),
        PureExpr::Unary { op, arg, dtype } => Some(CanonValExpr::Unary {
            op: *op,
            arg: Box::new(canonicalize_pure_with_loads(
                arg,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            dtype: *dtype,
        }),
        PureExpr::RoundTo { arg, repr, dtype } => Some(CanonValExpr::RoundTo {
            arg: Box::new(canonicalize_pure_with_loads(
                arg,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            repr: *repr,
            dtype: *dtype,
        }),
        PureExpr::Cast { arg, from, to } => Some(CanonValExpr::Cast {
            arg: Box::new(canonicalize_pure_with_loads(
                arg,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            from: *from,
            to: *to,
        }),
        PureExpr::Bitcast { arg, to } => Some(CanonValExpr::Bitcast {
            arg: Box::new(canonicalize_pure_with_loads(
                arg,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            to: *to,
        }),
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => Some(CanonValExpr::Binary {
            op: *op,
            lhs: Box::new(canonicalize_pure_with_loads(
                lhs,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            rhs: Box::new(canonicalize_pure_with_loads(
                rhs,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            dtype: *dtype,
        }),
        PureExpr::Math { op, args, dtype } => {
            let mut c_args = Vec::with_capacity(args.len());
            for a in args {
                c_args.push(canonicalize_pure_with_loads(
                    a,
                    loop_axis,
                    lets,
                    loads,
                    depth + 1,
                )?);
            }
            Some(CanonValExpr::Math {
                op: *op,
                args: c_args,
                dtype: *dtype,
            })
        }
        PureExpr::Fma { a, b, c, dtype } => Some(CanonValExpr::Fma {
            a: Box::new(canonicalize_pure_with_loads(
                a,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            b: Box::new(canonicalize_pure_with_loads(
                b,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            c: Box::new(canonicalize_pure_with_loads(
                c,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            dtype: *dtype,
        }),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => Some(CanonValExpr::Select {
            cond: Box::new(canonicalize_pure_with_loads(
                cond,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            then_val: Box::new(canonicalize_pure_with_loads(
                then_val,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            else_val: Box::new(canonicalize_pure_with_loads(
                else_val,
                loop_axis,
                lets,
                loads,
                depth + 1,
            )?),
            dtype: *dtype,
        }),
    }
}

fn canon_subst_loop_axis(e: &CanonValExpr, replacement: ReferenceScalar) -> CanonValExpr {
    match e {
        CanonValExpr::LoopAxis => CanonValExpr::Const(replacement),
        CanonValExpr::Axis(a) => CanonValExpr::Axis(*a),
        CanonValExpr::Val(v) => CanonValExpr::Val(*v),
        CanonValExpr::Const(c) => CanonValExpr::Const(*c),
        CanonValExpr::Extent(t, a) => CanonValExpr::Extent(*t, *a),
        CanonValExpr::Load {
            tensor,
            indices,
            dtype,
            component,
        } => CanonValExpr::Load {
            tensor: *tensor,
            indices: indices
                .iter()
                .map(|ix| canon_subst_loop_axis(ix, replacement))
                .collect(),
            dtype: *dtype,
            component: *component,
        },
        CanonValExpr::Unary { op, arg, dtype } => CanonValExpr::Unary {
            op: *op,
            arg: Box::new(canon_subst_loop_axis(arg, replacement)),
            dtype: *dtype,
        },
        CanonValExpr::RoundTo { arg, repr, dtype } => CanonValExpr::RoundTo {
            arg: Box::new(canon_subst_loop_axis(arg, replacement)),
            repr: *repr,
            dtype: *dtype,
        },
        CanonValExpr::Cast { arg, from, to } => CanonValExpr::Cast {
            arg: Box::new(canon_subst_loop_axis(arg, replacement)),
            from: *from,
            to: *to,
        },
        CanonValExpr::Bitcast { arg, to } => CanonValExpr::Bitcast {
            arg: Box::new(canon_subst_loop_axis(arg, replacement)),
            to: *to,
        },
        CanonValExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => CanonValExpr::Binary {
            op: *op,
            lhs: Box::new(canon_subst_loop_axis(lhs, replacement)),
            rhs: Box::new(canon_subst_loop_axis(rhs, replacement)),
            dtype: *dtype,
        },
        CanonValExpr::Math { op, args, dtype } => CanonValExpr::Math {
            op: *op,
            args: args
                .iter()
                .map(|a| canon_subst_loop_axis(a, replacement))
                .collect(),
            dtype: *dtype,
        },
        CanonValExpr::Fma { a, b, c, dtype } => CanonValExpr::Fma {
            a: Box::new(canon_subst_loop_axis(a, replacement)),
            b: Box::new(canon_subst_loop_axis(b, replacement)),
            c: Box::new(canon_subst_loop_axis(c, replacement)),
            dtype: *dtype,
        },
        CanonValExpr::Select {
            cond,
            then_val,
            else_val,
            dtype,
        } => CanonValExpr::Select {
            cond: Box::new(canon_subst_loop_axis(cond, replacement)),
            then_val: Box::new(canon_subst_loop_axis(then_val, replacement)),
            else_val: Box::new(canon_subst_loop_axis(else_val, replacement)),
            dtype: *dtype,
        },
    }
}

fn canon_mentions_val(e: &CanonValExpr, target: ValId) -> bool {
    match e {
        CanonValExpr::Val(v) => *v == target,
        CanonValExpr::LoopAxis
        | CanonValExpr::Axis(_)
        | CanonValExpr::Const(_)
        | CanonValExpr::Extent(_, _) => false,
        CanonValExpr::Load { indices, .. } => indices.iter().any(|ix| canon_mentions_val(ix, target)),
        CanonValExpr::Unary { arg, .. }
        | CanonValExpr::RoundTo { arg, .. }
        | CanonValExpr::Cast { arg, .. }
        | CanonValExpr::Bitcast { arg, .. } => canon_mentions_val(arg, target),
        CanonValExpr::Binary { lhs, rhs, .. } => {
            canon_mentions_val(lhs, target) || canon_mentions_val(rhs, target)
        }
        CanonValExpr::Math { args, .. } => args.iter().any(|a| canon_mentions_val(a, target)),
        CanonValExpr::Fma { a, b, c, .. } => {
            canon_mentions_val(a, target)
                || canon_mentions_val(b, target)
                || canon_mentions_val(c, target)
        }
        CanonValExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            canon_mentions_val(cond, target)
                || canon_mentions_val(then_val, target)
                || canon_mentions_val(else_val, target)
        }
    }
}

fn pure_uses_val_id(expr: &PureExpr, target: ValId) -> bool {
    match expr {
        PureExpr::Val(v) => *v == target,
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_uses_val_id(arg, target),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_uses_val_id(lhs, target) || pure_uses_val_id(rhs, target)
        }
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_uses_val_id(a, target)),
        PureExpr::Fma { a, b, c, .. } => {
            pure_uses_val_id(a, target)
                || pure_uses_val_id(b, target)
                || pure_uses_val_id(c, target)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_uses_val_id(cond, target)
                || pure_uses_val_id(then_val, target)
                || pure_uses_val_id(else_val, target)
        }
    }
}

fn sym_uses_val_id(sym: &SymExpr, target: ValId) -> bool {
    match sym {
        SymExpr::Param(v) => *v == target,
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => sym_uses_val_id(a, target) || sym_uses_val_id(b, target),
    }
}

fn region_value_uses_val_id(rv: &RegionValue, target: ValId) -> bool {
    match rv {
        RegionValue::Scalar(e, _) => pure_uses_val_id(e, target),
        RegionValue::Tensor(_) => false,
        RegionValue::Tuple(items) => items.iter().any(|x| region_value_uses_val_id(x, target)),
    }
}

fn stmt_uses_val_id(stmt: &Stmt, target: ValId) -> bool {
    match stmt {
        Stmt::Let { expr, .. } => pure_uses_val_id(expr, target),
        Stmt::DivRem { lhs, rhs, .. } => {
            pure_uses_val_id(lhs, target) || pure_uses_val_id(rhs, target)
        }
        Stmt::Load { indices, .. } => indices.iter().any(|ix| pure_uses_val_id(ix, target)),
        Stmt::Store { indices, value, .. } => {
            indices.iter().any(|ix| pure_uses_val_id(ix, target))
                || pure_uses_val_id(value, target)
        }
        Stmt::Atomic {
            indices,
            args,
            slot_view,
            ..
        } => {
            indices.iter().any(|ix| pure_uses_val_id(ix, target))
                || args.iter().any(|a| pure_uses_val_id(a, target))
                || matches!(
                    slot_view,
                    Some(crate::SlotViewBound::Contiguous {
                        last_index,
                        ..
                    }) if pure_uses_val_id(last_index, target)
                )
        }
        Stmt::Check { cond, .. } => pure_uses_val_id(cond, target),
        Stmt::Repack {
            src_batch_indices,
            dst_batch_indices,
            src_byte_offset,
            row_unit,
            ..
        } => {
            src_batch_indices
                .iter()
                .chain(dst_batch_indices.iter())
                .any(|ix| pure_uses_val_id(ix, target))
                || src_byte_offset
                    .as_ref()
                    .is_some_and(|e| pure_uses_val_id(e, target))
                || row_unit.as_ref().is_some_and(|e| pure_uses_val_id(e, target))
        }
        Stmt::Return { value } => region_value_uses_val_id(value, target),
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            pure_uses_val_id(cond, target)
                || block_uses_val_id(then_block, target)
                || block_uses_val_id(else_block, target)
                || joins.iter().any(|(_, t, e)| {
                    region_value_uses_val_id(t, target) || region_value_uses_val_id(e, target)
                })
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            sym_uses_val_id(start, target)
                || sym_uses_val_id(end, target)
                || sym_uses_val_id(step, target)
                || carries.iter().any(|(_, _, init, next)| {
                    pure_uses_val_id(init, target) || pure_uses_val_id(next, target)
                })
                || block_uses_val_id(body, target)
        }
        Stmt::While {
            carries,
            cond_block,
            cond,
            body,
            ..
        } => {
            carries.iter().any(|(_, _, init, next)| {
                pure_uses_val_id(init, target) || pure_uses_val_id(next, target)
            }) || block_uses_val_id(cond_block, target)
                || pure_uses_val_id(cond, target)
                || block_uses_val_id(body, target)
        }
    }
}

fn block_uses_val_id(block: &Block, target: ValId) -> bool {
    block.stmts.iter().any(|(_, s)| stmt_uses_val_id(s, target))
        || block
            .yields
            .iter()
            .any(|rv| region_value_uses_val_id(rv, target))
}

fn resolve_let_pure<'a>(
    mut expr: &'a PureExpr,
    lets: &'a HashMap<ValId, PureExpr>,
) -> &'a PureExpr {
    for _ in 0..16 {
        if let PureExpr::Val(v) = expr {
            if let Some(next) = lets.get(v) {
                expr = next;
                continue;
            }
        }
        break;
    }
    expr
}

fn is_axis_i32_expr(expr: &PureExpr, axis: AxisId, lets: &HashMap<ValId, PureExpr>) -> bool {
    match resolve_let_pure(expr, lets) {
        PureExpr::Axis(ax) => *ax == axis,
        PureExpr::Cast { arg, to, .. } if *to == DType::I32 => {
            matches!(resolve_let_pure(arg, lets), PureExpr::Axis(ax) if *ax == axis)
        }
        _ => false,
    }
}

/// Generic LoopIR pass (`AdmitContract::Standard`): fuses adjacent 2-pass
/// `max` reduction + `first_match(x == best)` loops over the same unit-step
/// range into a single-pass `ArgMax` `(best, idx)` loop when `found` is dead
/// after the second loop and `idx` is initialized to `start`.
///
/// Cuts memory traffic and loop iterations in half across all backends and
/// enables single-pass CTA-cooperative `ArgMaxF32I32` lowering.
fn fuse_max_and_first_match_to_argmax(
    body: &mut Block,
    result: &RegionValue,
    work_domains: &mut Vec<WorkDomainRecord>,
    id_gen: &mut IdGen,
) -> bool {
    fn visit_block(
        block: &mut Block,
        result: &RegionValue,
        removed_domains: &mut HashSet<WorkDomainId>,
        id_gen: &mut IdGen,
    ) -> bool {
        let mut changed = false;

        // First recurse into nested blocks.
        for (_, stmt) in &mut block.stmts {
            match stmt {
                Stmt::For { body, .. } => {
                    if visit_block(body, result, removed_domains, id_gen) {
                        changed = true;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if visit_block(then_block, result, removed_domains, id_gen) {
                        changed = true;
                    }
                    if visit_block(else_block, result, removed_domains, id_gen) {
                        changed = true;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if visit_block(cond_block, result, removed_domains, id_gen) {
                        changed = true;
                    }
                    if visit_block(body, result, removed_domains, id_gen) {
                        changed = true;
                    }
                }
                _ => {}
            }
        }

        // Scan for `(For #1 [F32Max], pure Lets..., For #2 [FirstMatch(x == best)])`.
        fn stmt_may_mutate_memory(stmt: &Stmt) -> bool {
            match stmt {
                Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
                Stmt::For { body, .. } => body.stmts.iter().any(|(_, s)| stmt_may_mutate_memory(s)),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    then_block
                        .stmts
                        .iter()
                        .any(|(_, s)| stmt_may_mutate_memory(s))
                        || else_block
                            .stmts
                            .iter()
                            .any(|(_, s)| stmt_may_mutate_memory(s))
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    cond_block
                        .stmts
                        .iter()
                        .any(|(_, s)| stmt_may_mutate_memory(s))
                        || body.stmts.iter().any(|(_, s)| stmt_may_mutate_memory(s))
                }
                _ => false,
            }
        }

        let mut outer_lets: HashMap<ValId, PureExpr> = HashMap::new();
        let mut outer_loads: HashMap<
            ValId,
            (TensorId, Vec<PureExpr>, DType, Option<crate::QuantizedComponent>),
        > = HashMap::new();
        let mut i = 0usize;
        while i < block.stmts.len() {
            match &block.stmts[i].1 {
                Stmt::Let { dst, expr, .. } => {
                    outer_lets.insert(*dst, expr.clone());
                }
                Stmt::Load {
                    dst,
                    tensor,
                    indices,
                    dtype,
                    component,
                    ..
                } => {
                    outer_loads.insert(*dst, (*tensor, indices.clone(), *dtype, *component));
                }
                stmt if stmt_may_mutate_memory(stmt) => {
                    // Invalidate cached outer loads across any direct or nested memory write.
                    outer_loads.clear();
                }
                _ => {}
            }
            // Check if `stmts[i]` is a candidate F32Max reduction loop:
            // either `start == Const(0)` with `init == -inf`, OR `reduce(x, 0, max)`'s
            // FirstElement form `start == Const(1)` with `init == x[0]`.
            let cand1 = match &block.stmts[i].1 {
                Stmt::For {
                    domain,
                    axis,
                    start,
                    end,
                    step,
                    parallel: false,
                    carries,
                    body: f1_body,
                } if carries.len() == 1
                    && *step == SymExpr::Const(1)
                    && matches!(start, SymExpr::Const(0 | 1)) =>
                {
                    let (best_vid, best_dt, ref best_init, ref best_next) = carries[0];
                    if best_dt == DType::F32
                        && f1_body.stmts.iter().all(|(_, s)| {
                            matches!(s, Stmt::Let { .. } | Stmt::Load { .. })
                        })
                    {
                        let mut f1_lets = outer_lets.clone();
                        let mut f1_loads = outer_loads.clone();
                        for (_, s) in &f1_body.stmts {
                            match s {
                                Stmt::Let { dst, expr, .. } => {
                                    f1_lets.insert(*dst, expr.clone());
                                }
                                Stmt::Load {
                                    dst,
                                    tensor,
                                    indices,
                                    dtype,
                                    component,
                                    ..
                                } => {
                                    f1_loads.insert(
                                        *dst,
                                        (*tensor, indices.clone(), *dtype, *component),
                                    );
                                }
                                _ => {}
                            }
                        }
                        let val1_opt = match resolve_let_pure(best_next, &f1_lets) {
                            PureExpr::Binary {
                                op: PureBinaryOp::Max,
                                lhs,
                                rhs,
                                dtype: DType::F32,
                            } => {
                                if matches!(resolve_let_pure(lhs, &f1_lets), PureExpr::Val(v) if *v == best_vid) {
                                    Some(rhs.as_ref().clone())
                                } else if matches!(resolve_let_pure(rhs, &f1_lets), PureExpr::Val(v) if *v == best_vid) {
                                    Some(lhs.as_ref().clone())
                                } else {
                                    None
                                }
                            }
                            PureExpr::Math {
                                op: PureMathOp::Max,
                                args,
                                dtype: DType::F32,
                            } if args.len() == 2 => {
                                if matches!(resolve_let_pure(&args[0], &f1_lets), PureExpr::Val(v) if *v == best_vid) {
                                    Some(args[1].clone())
                                } else if matches!(resolve_let_pure(&args[1], &f1_lets), PureExpr::Val(v) if *v == best_vid) {
                                    Some(args[0].clone())
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        val1_opt.and_then(|val1| {
                            let c1 = canonicalize_pure_with_loads(
                                &val1, *axis, &f1_lets, &f1_loads, 0,
                            )?;
                            if canon_mentions_val(&c1, best_vid) {
                                return None;
                            }
                            let init_ok = match *start {
                                SymExpr::Const(0) => matches!(
                                    resolve_let_pure(best_init, &outer_lets),
                                    PureExpr::Const(ReferenceScalar::F32(bits))
                                        if f32::from_bits(*bits) == f32::NEG_INFINITY
                                ),
                                SymExpr::Const(1) => {
                                    // FirstElement reduction: `best_init` must be `val1` evaluated at `axis = 0`.
                                    let c_init = canonicalize_pure_with_loads(
                                        best_init,
                                        *axis,
                                        &outer_lets,
                                        &outer_loads,
                                        0,
                                    )?;
                                    canon_subst_loop_axis(&c1, ReferenceScalar::I32(0)) == c_init
                                        || canon_subst_loop_axis(&c1, ReferenceScalar::U32(0)) == c_init
                                }
                                _ => false,
                            };
                            if !init_ok {
                                return None;
                            }
                            let first_elem_end_i32 = if *start == SymExpr::Const(1) {
                                Some(sym_expr_to_pure_i32(end)?)
                            } else {
                                None
                            };
                            Some((
                                *domain,
                                *axis,
                                0i64,
                                end.clone(),
                                best_vid,
                                best_init.clone(),
                                first_elem_end_i32,
                                val1,
                                c1,
                            ))
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some((
                f1_domain,
                f1_axis,
                start_c,
                f1_end,
                best_vid,
                orig_best_init,
                first_elem_end_i32,
                val1_expr,
                canon1,
            )) = cand1
            else {
                i += 1;
                continue;
            };

            // Advance past any intervening pure `Stmt::Let`s to find `For #2`.
            let mut j = i + 1;
            let mut between_lets: HashMap<ValId, PureExpr> = HashMap::new();
            while j < block.stmts.len() {
                if let Stmt::Let { dst, expr, .. } = &block.stmts[j].1 {
                    between_lets.insert(*dst, expr.clone());
                    j += 1;
                } else {
                    break;
                }
            }
            if j >= block.stmts.len() {
                i += 1;
                continue;
            }

            // Check if `stmts[j]` is a matching `FirstMatch(val2 == best_vid)` loop.
            let cand2 = match &block.stmts[j].1 {
                Stmt::For {
                    domain: f2_domain,
                    axis: f2_axis,
                    start: f2_start,
                    end: f2_end,
                    step: f2_step,
                    parallel: false,
                    carries: f2_carries,
                    body: f2_body,
                } if f2_carries.len() == 2
                    && *f2_start == SymExpr::Const(start_c)
                    && *f2_end == f1_end
                    && *f2_step == SymExpr::Const(1)
                    && f2_carries[0].1 == DType::I32
                    && f2_carries[1].1 == DType::I32 =>
                {
                    // Collect pure lets/loads and the single `Stmt::If` in `f2_body`.
                    let mut f2_lets = between_lets.clone();
                    let mut f2_loads = HashMap::new();
                    let mut the_if: Option<(
                        &PureExpr,
                        &Block,
                        &Block,
                        &[(RegionParam, RegionValue, RegionValue)],
                    )> = None;
                    let mut body_ok = true;
                    for (_, s) in &f2_body.stmts {
                        match s {
                            Stmt::Let { dst, expr, .. } => {
                                f2_lets.insert(*dst, expr.clone());
                            }
                            Stmt::Load {
                                dst,
                                tensor,
                                indices,
                                dtype,
                                component,
                                ..
                            } => {
                                f2_loads.insert(
                                    *dst,
                                    (*tensor, indices.clone(), *dtype, *component),
                                );
                            }
                            Stmt::If {
                                cond,
                                then_block,
                                else_block,
                                joins,
                            } if the_if.is_none()
                                && then_block.stmts.iter().all(|(_, ts)| matches!(ts, Stmt::Let { .. }))
                                && else_block.stmts.iter().all(|(_, es)| matches!(es, Stmt::Let { .. })) =>
                            {
                                the_if = Some((cond, then_block, else_block, joins));
                            }
                            _ => {
                                body_ok = false;
                                break;
                            }
                        }
                    }

                    if !body_ok {
                        None
                    } else if let Some((if_cond, then_b, else_b, joins)) = the_if {
                        let mut then_lets = f2_lets.clone();
                        for (_, ts) in &then_b.stmts {
                            if let Stmt::Let { dst, expr, .. } = ts {
                                then_lets.insert(*dst, expr.clone());
                            }
                        }
                        let mut else_lets = f2_lets.clone();
                        for (_, es) in &else_b.stmts {
                            if let Stmt::Let { dst, expr, .. } = es {
                                else_lets.insert(*dst, expr.clone());
                            }
                        }

                        // Try both carry orderings: `(found, idx)` or `(idx, found)`.
                        let mut matched: Option<(ValId, ValId, PureExpr, WorkDomainId)> = None;
                        for (fi, ii) in [(0usize, 1usize), (1usize, 0usize)] {
                            let (found_vid, _, ref found_init, ref found_next) = f2_carries[fi];
                            let (idx_vid, _, ref idx_init, ref idx_next) = f2_carries[ii];
                            if !matches!(found_init, PureExpr::Const(ReferenceScalar::I32(0))) {
                                continue;
                            }
                            if !matches!(
                                idx_init,
                                PureExpr::Const(ReferenceScalar::I32(c)) if i64::from(*c) == start_c
                            ) {
                                continue;
                            }
                            // `found_vid` must be dead after `For #2`.
                            let found_used_after = block.stmts[j + 1..]
                                .iter()
                                .any(|(_, s)| stmt_uses_val_id(s, found_vid))
                                || block
                                    .yields
                                    .iter()
                                    .any(|rv| region_value_uses_val_id(rv, found_vid))
                                || region_value_uses_val_id(result, found_vid);
                            if found_used_after {
                                continue;
                            }

                            // Verify `if_cond` is `(found == 0) && (val2 == best_vid)`.
                            let PureExpr::Binary {
                                op: PureBinaryOp::LogicalAnd,
                                lhs: c_lhs,
                                rhs: c_rhs,
                                ..
                            } = resolve_let_pure(if_cond, &f2_lets)
                            else {
                                continue;
                            };
                            let is_found_zero = |e: &PureExpr| -> bool {
                                matches!(
                                    resolve_let_pure(e, &f2_lets),
                                    PureExpr::Binary {
                                        op: PureBinaryOp::Eq,
                                        lhs,
                                        rhs,
                                        ..
                                    } if (matches!(resolve_let_pure(lhs, &f2_lets), PureExpr::Val(v) if *v == found_vid)
                                        && matches!(resolve_let_pure(rhs, &f2_lets), PureExpr::Const(ReferenceScalar::I32(0))))
                                        || (matches!(resolve_let_pure(rhs, &f2_lets), PureExpr::Val(v) if *v == found_vid)
                                            && matches!(resolve_let_pure(lhs, &f2_lets), PureExpr::Const(ReferenceScalar::I32(0))))
                                )
                            };
                            let extract_eq_best = |e: &PureExpr| -> Option<PureExpr> {
                                let PureExpr::Binary {
                                    op: PureBinaryOp::Eq,
                                    lhs,
                                    rhs,
                                    ..
                                } = resolve_let_pure(e, &f2_lets)
                                else {
                                    return None;
                                };
                                if matches!(resolve_let_pure(lhs, &f2_lets), PureExpr::Val(v) if *v == best_vid) {
                                    Some(rhs.as_ref().clone())
                                } else if matches!(resolve_let_pure(rhs, &f2_lets), PureExpr::Val(v) if *v == best_vid) {
                                    Some(lhs.as_ref().clone())
                                } else {
                                    None
                                }
                            };
                            let val2_opt = if is_found_zero(c_lhs) {
                                extract_eq_best(c_rhs)
                            } else if is_found_zero(c_rhs) {
                                extract_eq_best(c_lhs)
                            } else {
                                None
                            };
                            let Some(val2_expr) = val2_opt else {
                                continue;
                            };
                            let Some(canon2) = canonicalize_pure_with_loads(
                                &val2_expr, *f2_axis, &f2_lets, &f2_loads, 0,
                            ) else {
                                continue;
                            };
                            if canon2 != canon1 {
                                continue;
                            }

                            // Verify joins update `found -> (1, found_vid)` and `idx -> (i32(f2_axis), idx_vid)`.
                            let PureExpr::Val(found_join_vid) = *resolve_let_pure(found_next, &f2_lets)
                            else {
                                continue;
                            };
                            let PureExpr::Val(idx_join_vid) = *resolve_let_pure(idx_next, &f2_lets)
                            else {
                                continue;
                            };
                            let found_join_ok = joins.iter().any(|(rp, tv, ev)| {
                                matches!(rp, RegionParam::Scalar(v, DType::I32) if *v == found_join_vid)
                                    && matches!(tv, RegionValue::Scalar(te, _) if matches!(resolve_let_pure(te, &then_lets), PureExpr::Const(ReferenceScalar::I32(1))))
                                    && matches!(ev, RegionValue::Scalar(ee, _) if matches!(resolve_let_pure(ee, &else_lets), PureExpr::Val(v) if *v == found_vid))
                            });
                            let idx_join_ok = joins.iter().any(|(rp, tv, ev)| {
                                matches!(rp, RegionParam::Scalar(v, DType::I32) if *v == idx_join_vid)
                                    && matches!(tv, RegionValue::Scalar(te, _) if is_axis_i32_expr(te, *f2_axis, &then_lets))
                                    && matches!(ev, RegionValue::Scalar(ee, _) if matches!(resolve_let_pure(ee, &else_lets), PureExpr::Val(v) if *v == idx_vid))
                            });
                            if found_join_ok && idx_join_ok {
                                matched = Some((found_vid, idx_vid, idx_init.clone(), *f2_domain));
                                break;
                            }
                        }
                        matched
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some((_found_vid, idx_vid, idx_init, f2_domain)) = cand2 else {
                i += 1;
                continue;
            };

            // Rewrite `stmts[i]` into a single-pass `ArgMax` `(best_vid, idx_vid)` loop
            // and remove `stmts[j]`.
            let val_vid = id_gen.fresh_val();
            let won_vid = id_gen.fresh_val();
            let next_best_vid = id_gen.fresh_val();
            let next_idx_vid = id_gen.fresh_val();
            let then_scope = id_gen.fresh_scope();
            let else_scope = id_gen.fresh_scope();
            let val_stmt_id = id_gen.fresh_stmt();
            let won_stmt_id = id_gen.fresh_stmt();
            let if_stmt_id = id_gen.fresh_stmt();

            let loop_best_vid = if first_elem_end_i32.is_some() {
                id_gen.fresh_val()
            } else {
                best_vid
            };

            if let Stmt::For {
                start,
                carries,
                body: f1_body,
                ..
            } = &mut block.stmts[i].1
            {
                // Always start the fused ArgMax loop at 0 with `-inf` so the
                // base address is naturally 16-byte aligned for vectorized loads.
                *start = SymExpr::Const(0);
                carries[0].0 = loop_best_vid;
                carries[0].2 =
                    PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits()));
                // Keep all `Load`s and pure `Let`s that don't mention `best_vid`.
                f1_body.stmts.retain(|(_, s)| match s {
                    Stmt::Let { expr, .. } => !pure_uses_val_id(expr, best_vid),
                    _ => true,
                });
                f1_body.stmts.push((
                    val_stmt_id,
                    Stmt::Let {
                        dst: val_vid,
                        dtype: DType::F32,
                        expr: val1_expr,
                    },
                ));
                f1_body.stmts.push((
                    won_stmt_id,
                    Stmt::Let {
                        dst: won_vid,
                        dtype: DType::Bool,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Gt,
                            lhs: Box::new(PureExpr::Val(val_vid)),
                            rhs: Box::new(PureExpr::Val(loop_best_vid)),
                            dtype: DType::Bool,
                        },
                    },
                ));
                f1_body.stmts.push((
                    if_stmt_id,
                    Stmt::If {
                        cond: PureExpr::Val(won_vid),
                        then_block: Block {
                            scope: then_scope,
                            domain: f1_domain,
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                        else_block: Block {
                            scope: else_scope,
                            domain: f1_domain,
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                        joins: vec![
                            (
                                RegionParam::Scalar(next_best_vid, DType::F32),
                                RegionValue::Scalar(PureExpr::Val(val_vid), DType::F32),
                                RegionValue::Scalar(PureExpr::Val(loop_best_vid), DType::F32),
                            ),
                            (
                                RegionParam::Scalar(next_idx_vid, DType::I32),
                                RegionValue::Scalar(
                                    PureExpr::Cast {
                                        arg: Box::new(PureExpr::Axis(f1_axis)),
                                        from: DType::U32,
                                        to: DType::I32,
                                    },
                                    DType::I32,
                                ),
                                RegionValue::Scalar(PureExpr::Val(idx_vid), DType::I32),
                            ),
                        ],
                    },
                ));
                carries[0].3 = PureExpr::Val(next_best_vid);
                carries.push((
                    idx_vid,
                    DType::I32,
                    idx_init,
                    PureExpr::Val(next_idx_vid),
                ));
            }

            block.stmts.remove(j);
            if let Some(end_i32) = first_elem_end_i32 {
                // Preserve FirstElement `N == 1` semantics (e.g. `x[0] == NaN` yields `NaN`,
                // not `-inf`) while keeping the fused loop 0-based for 16-byte alignment.
                let is_len1_vid = id_gen.fresh_val();
                let is_len1_sid = id_gen.fresh_stmt();
                let sel_best_sid = id_gen.fresh_stmt();
                block.stmts.insert(
                    i + 1,
                    (
                        is_len1_sid,
                        Stmt::Let {
                            dst: is_len1_vid,
                            dtype: DType::Bool,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Eq,
                                lhs: Box::new(end_i32),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                                dtype: DType::Bool,
                            },
                        },
                    ),
                );
                block.stmts.insert(
                    i + 2,
                    (
                        sel_best_sid,
                        Stmt::Let {
                            dst: best_vid,
                            dtype: DType::F32,
                            expr: PureExpr::Select {
                                cond: Box::new(PureExpr::Val(is_len1_vid)),
                                then_val: Box::new(orig_best_init),
                                else_val: Box::new(PureExpr::Val(loop_best_vid)),
                                dtype: DType::F32,
                            },
                        },
                    ),
                );
            }
            removed_domains.insert(f2_domain);
            changed = true;
            i += 1;
        }

        changed
    }

    let mut removed_domains = HashSet::new();
    let changed = visit_block(body, result, &mut removed_domains, id_gen);
    if changed && !removed_domains.is_empty() {
        work_domains.retain(|d| !removed_domains.contains(&d.id));
    }
    changed
}

#[cfg(test)]
mod as59_tests {
    use super::*;

    #[test]
    fn as59_euclidean_divrem_fold_and_dead_let_preserves_repack_lead_and_for_bounds() {
        let rem_dst = ValId(0);
        let div_dst = ValId(1);
        let dyn_lead = ValId(2);
        let dyn_end = ValId(3);
        let param_in = ValId(4);

        let mut body = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![RegionParam::Scalar(param_in, DType::I32)],
            stmts: vec![
                // Witness 1: `(-3) % 2` must fold to `+1` (Euclidean), `(-3) / 2` to `-2`.
                (
                    StmtId(0),
                    Stmt::DivRem {
                        dst: rem_dst,
                        is_rem: true,
                        lhs: PureExpr::Const(ReferenceScalar::I32(-3)),
                        rhs: PureExpr::Const(ReferenceScalar::I32(2)),
                        dtype: DType::I32,
                    },
                ),
                (
                    StmtId(1),
                    Stmt::DivRem {
                        dst: div_dst,
                        is_rem: false,
                        lhs: PureExpr::Const(ReferenceScalar::I32(-3)),
                        rhs: PureExpr::Const(ReferenceScalar::I32(2)),
                        dtype: DType::I32,
                    },
                ),
                // Witness 2: `dyn_lead` used ONLY by `Stmt::Repack.src_byte_offset`.
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: dyn_lead,
                        dtype: DType::I32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(param_in)),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                            dtype: DType::I32,
                        },
                    },
                ),
                (
                    StmtId(3),
                    Stmt::Repack {
                        scope: ControlScopeId(0),
                        op: crate::RepackOp::Identity(seismic_lang::registry::dense(DType::F32)),
                        src: TensorId(0),
                        dst: TensorId(1),
                        src_batch_indices: Vec::new(),
                        src_byte_offset: Some(PureExpr::Val(dyn_lead)),
                        dst_batch_indices: Vec::new(),
                        row_unit: None,
                        k_unit: PureExpr::Const(ReferenceScalar::I32(0)),
                    },
                ),
                // Witness 3: `dyn_end` used ONLY by `Stmt::For.end`.
                (
                    StmtId(4),
                    Stmt::Let {
                        dst: dyn_end,
                        dtype: DType::I32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Add,
                            lhs: Box::new(PureExpr::Val(param_in)),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(4))),
                            dtype: DType::I32,
                        },
                    },
                ),
                (
                    StmtId(5),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        end: SymExpr::Param(dyn_end),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: Vec::new(),
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: Vec::new(),
                            stmts: vec![(
                                StmtId(6),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: TensorId(1),
                                    indices: vec![PureExpr::Axis(AxisId(0))],
                                    value: PureExpr::Const(ReferenceScalar::F32(0)),
                                },
                            )],
                            yields: Vec::new(),
                            local_scratches: Vec::new(),
                        },
                    },
                ),
            ],
            yields: Vec::new(),
                            local_scratches: Vec::new(),
        };
        let result = RegionValue::Tuple(vec![
            RegionValue::Scalar(PureExpr::Val(rem_dst), DType::I32),
            RegionValue::Scalar(PureExpr::Val(div_dst), DType::I32),
        ]);
        let mut work_domains = vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            },
        ];
        let mut scratch_decl_scopes = HashMap::new();
        let mut id_gen = IdGen {
            next_val: 100,
            next_axis: 100,
            next_stmt: 100,
            next_scope: 100,
            next_domain: 100,
        };
        fold_constants_and_dead_control(
            &[],
            &mut body,
            &result,
            &mut work_domains,
            &mut scratch_decl_scopes,
            &mut id_gen,
        );

        let rem_const = body.stmts.iter().find_map(|(_, s)| match s {
            Stmt::Let {
                dst,
                expr: PureExpr::Const(ReferenceScalar::I32(v)),
                ..
            } if *dst == rem_dst => Some(*v),
            _ => None,
        });
        let div_const = body.stmts.iter().find_map(|(_, s)| match s {
            Stmt::Let {
                dst,
                expr: PureExpr::Const(ReferenceScalar::I32(v)),
                ..
            } if *dst == div_dst => Some(*v),
            _ => None,
        });
        assert_eq!(rem_const, Some(1), "AS-59: (-3) % 2 must fold to +1 (Euclidean)");
        assert_eq!(div_const, Some(-2), "AS-59: (-3) / 2 must fold to -2 (Euclidean)");

        let has_dyn_lead = body
            .stmts
            .iter()
            .any(|(_, s)| matches!(s, Stmt::Let { dst, .. } if *dst == dyn_lead));
        let has_dyn_end = body
            .stmts
            .iter()
            .any(|(_, s)| matches!(s, Stmt::Let { dst, .. } if *dst == dyn_end));
        assert!(
            has_dyn_lead,
            "AS-59: Stmt::Let used only by Stmt::Repack.src_byte_offset must be preserved"
        );
        assert!(
            has_dyn_end,
            "AS-59: Stmt::Let used only by Stmt::For.end must be preserved"
        );
    }
}

// ============================================================================
// Pass 7: Generic Q-Tile Coalescing for Shared KV-Decode Loops (FlashAttention)
// ============================================================================
//
// Structurally detects any 2D independent loop nest:
//   for row in 0..M:
//     for head in 0..KV:
//       [row-invariant prologue]
//       [row-dependent prologue -> writes row-private state scratch]
//       for span in 0..R:
//         let lo = ...; let hi = ...;
//         if span_cond:
//           for token in lo..hi:
//             [row-invariant decode prefix: loads global KV -> writes shared KV scratch]
//             [row-dependent absorb suffix: reads shared KV scratch, updates row-private state]
//       [row-dependent epilogue -> writes output]
//
// Strip-mines `row` into `row_tile in 0..ceil_div(M, B_r)` with `B_r in {8, 4, 2}`
// derived strictly from the exact static byte footprint of the promoted row-private
// scratch tensors (`<= 28 KiB` within the 32 KiB shared-memory floor). Each tile
// of `B_r` query rows decodes each K/V token ONCE over the union range
// `[min_q lo_q, max_q hi_q)` and reuses the decoded K/V scratch across all active
// rows in `0..B_r` (bit-for-bit identical per-row arithmetic and reduction order).

fn collect_written_tensors_in_stmt(stmt: &Stmt, out: &mut HashSet<TensorId>) {
    match stmt {
        Stmt::Store { tensor, .. } | Stmt::Atomic { tensor, .. } => {
            out.insert(*tensor);
        }
        Stmt::Repack { dst, .. } => {
            out.insert(*dst);
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (_, s) in &then_block.stmts {
                collect_written_tensors_in_stmt(s, out);
            }
            for (_, s) in &else_block.stmts {
                collect_written_tensors_in_stmt(s, out);
            }
        }
        Stmt::For { body, .. } => {
            for (_, s) in &body.stmts {
                collect_written_tensors_in_stmt(s, out);
            }
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            for (_, s) in &cond_block.stmts {
                collect_written_tensors_in_stmt(s, out);
            }
            for (_, s) in &body.stmts {
                collect_written_tensors_in_stmt(s, out);
            }
        }
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Load { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => {}
    }
}

fn stmt_has_forbidden_tile_effect(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Atomic { .. } | Stmt::Repack { .. } | Stmt::Return { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_has_forbidden_tile_effect(s))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_has_forbidden_tile_effect(s))
        }
        Stmt::For { body, .. } => body
            .stmts
            .iter()
            .any(|(_, s)| stmt_has_forbidden_tile_effect(s)),
        Stmt::While {
            cond_block, body, ..
        } => {
            cond_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_has_forbidden_tile_effect(s))
                || body
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_has_forbidden_tile_effect(s))
        }
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Load { .. }
        | Stmt::Store { .. }
        | Stmt::Check { .. } => false,
    }
}

fn sym_uses_axis(sym: &SymExpr, target: AxisId) -> bool {
    match sym {
        SymExpr::Axis(a) => *a == target,
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => false,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => sym_uses_axis(a, target) || sym_uses_axis(b, target),
    }
}

fn pure_uses_axis_or_vals(expr: &PureExpr, target: AxisId, dep_vals: &HashSet<ValId>) -> bool {
    match expr {
        PureExpr::Axis(a) => *a == target,
        PureExpr::Val(v) => dep_vals.contains(v),
        PureExpr::Const(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_uses_axis_or_vals(arg, target, dep_vals),
        PureExpr::Fma { a, b, c, .. } => {
            pure_uses_axis_or_vals(a, target, dep_vals)
                || pure_uses_axis_or_vals(b, target, dep_vals)
                || pure_uses_axis_or_vals(c, target, dep_vals)
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_uses_axis_or_vals(lhs, target, dep_vals)
                || pure_uses_axis_or_vals(rhs, target, dep_vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_uses_axis_or_vals(cond, target, dep_vals)
                || pure_uses_axis_or_vals(then_val, target, dep_vals)
                || pure_uses_axis_or_vals(else_val, target, dep_vals)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| pure_uses_axis_or_vals(a, target, dep_vals)),
    }
}

fn stmt_uses_axis_or_vals(stmt: &Stmt, target: AxisId, dep_vals: &HashSet<ValId>) -> bool {
    match stmt {
        Stmt::Let { expr, .. } => pure_uses_axis_or_vals(expr, target, dep_vals),
        Stmt::DivRem { lhs, rhs, .. } => {
            pure_uses_axis_or_vals(lhs, target, dep_vals)
                || pure_uses_axis_or_vals(rhs, target, dep_vals)
        }
        Stmt::Load { indices, .. } => indices
            .iter()
            .any(|ix| pure_uses_axis_or_vals(ix, target, dep_vals)),
        Stmt::Store { indices, value, .. } => {
            indices
                .iter()
                .any(|ix| pure_uses_axis_or_vals(ix, target, dep_vals))
                || pure_uses_axis_or_vals(value, target, dep_vals)
        }
        Stmt::Check { cond, .. } => pure_uses_axis_or_vals(cond, target, dep_vals),
        Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            pure_uses_axis_or_vals(cond, target, dep_vals)
                || then_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_uses_axis_or_vals(s, target, dep_vals))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_uses_axis_or_vals(s, target, dep_vals))
        }
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            sym_uses_axis(start, target)
                || sym_uses_axis(end, target)
                || sym_uses_axis(step, target)
                || carries.iter().any(|(_, _, init, next)| {
                    pure_uses_axis_or_vals(init, target, dep_vals)
                        || pure_uses_axis_or_vals(next, target, dep_vals)
                })
                || body
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_uses_axis_or_vals(s, target, dep_vals))
        }
        Stmt::While {
            cond_block,
            carries,
            body,
            ..
        } => {
            cond_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_uses_axis_or_vals(s, target, dep_vals))
                || carries.iter().any(|(_, _, init, next)| {
                    pure_uses_axis_or_vals(init, target, dep_vals)
                        || pure_uses_axis_or_vals(next, target, dep_vals)
                })
                || body
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_uses_axis_or_vals(s, target, dep_vals))
        }
        Stmt::Atomic { .. } | Stmt::Repack { .. } | Stmt::Return { .. } => true,
    }
}

fn stmt_loads_non_scratch(stmt: &Stmt, tensors: &[TensorDecl]) -> bool {
    match stmt {
        Stmt::Load { tensor, .. } => tensors
            .get(tensor.0 as usize)
            .is_some_and(|d| d.role != TensorRole::Scratch),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_loads_non_scratch(s, tensors))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_loads_non_scratch(s, tensors))
        }
        Stmt::For { body, .. } => body
            .stmts
            .iter()
            .any(|(_, s)| stmt_loads_non_scratch(s, tensors)),
        Stmt::While {
            cond_block, body, ..
        } => {
            cond_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_loads_non_scratch(s, tensors))
                || body
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_loads_non_scratch(s, tensors))
        }
        _ => false,
    }
}

fn rewrite_pure_for_q_tile(expr: &mut PureExpr, row_axis: AxisId, row_val: ValId) {
    match expr {
        PureExpr::Axis(a) if *a == row_axis => {
            *expr = PureExpr::Val(row_val);
        }
        PureExpr::Axis(_) | PureExpr::Val(_) | PureExpr::Const(_) | PureExpr::Extent { .. } => {}
        PureExpr::Unary { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            rewrite_pure_for_q_tile(arg, row_axis, row_val);
        }
        PureExpr::Fma { a, b, c, .. } => {
            rewrite_pure_for_q_tile(a, row_axis, row_val);
            rewrite_pure_for_q_tile(b, row_axis, row_val);
            rewrite_pure_for_q_tile(c, row_axis, row_val);
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            rewrite_pure_for_q_tile(lhs, row_axis, row_val);
            rewrite_pure_for_q_tile(rhs, row_axis, row_val);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            rewrite_pure_for_q_tile(cond, row_axis, row_val);
            rewrite_pure_for_q_tile(then_val, row_axis, row_val);
            rewrite_pure_for_q_tile(else_val, row_axis, row_val);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                rewrite_pure_for_q_tile(a, row_axis, row_val);
            }
        }
    }
}

fn rewrite_sym_for_q_tile(sym: &mut SymExpr, row_axis: AxisId, row_val: ValId) {
    match sym {
        SymExpr::Axis(a) if *a == row_axis => {
            *sym = SymExpr::Param(row_val);
        }
        SymExpr::Axis(_) | SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => {}
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Min(a, b)
        | SymExpr::Max(a, b) => {
            rewrite_sym_for_q_tile(a, row_axis, row_val);
            rewrite_sym_for_q_tile(b, row_axis, row_val);
        }
    }
}

fn rewrite_region_val_for_q_tile(rv: &mut RegionValue, row_axis: AxisId, row_val: ValId) {
    if let RegionValue::Scalar(e, _) = rv {
        rewrite_pure_for_q_tile(e, row_axis, row_val);
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_stmt_for_q_tile(
    stmt: &mut Stmt,
    row_axis: AxisId,
    row_val: Option<ValId>,
    q_axis: Option<AxisId>,
    promoted_tids: &HashSet<TensorId>,
    old_top_scope: ControlScopeId,
    new_top_scope: ControlScopeId,
    old_top_domain: WorkDomainId,
    new_top_domain: WorkDomainId,
) {
    let fix_scope = |s: &mut ControlScopeId| {
        if *s == old_top_scope {
            *s = new_top_scope;
        }
    };
    let fix_domain = |d: &mut WorkDomainId| {
        if *d == old_top_domain {
            *d = new_top_domain;
        }
    };
    match stmt {
        Stmt::Let { expr, .. } => {
            if let Some(rv) = row_val {
                rewrite_pure_for_q_tile(expr, row_axis, rv);
            }
        }
        Stmt::DivRem { lhs, rhs, .. } => {
            if let Some(rv) = row_val {
                rewrite_pure_for_q_tile(lhs, row_axis, rv);
                rewrite_pure_for_q_tile(rhs, row_axis, rv);
            }
        }
        Stmt::Load {
            scope,
            tensor,
            indices,
            ..
        } => {
            fix_scope(scope);
            if let Some(rv) = row_val {
                for ix in indices.iter_mut() {
                    rewrite_pure_for_q_tile(ix, row_axis, rv);
                }
            }
            if let Some(qa) = q_axis {
                if promoted_tids.contains(tensor) {
                    indices.insert(0, PureExpr::Axis(qa));
                }
            }
        }
        Stmt::Store {
            scope,
            tensor,
            indices,
            value,
        } => {
            fix_scope(scope);
            if let Some(rv) = row_val {
                for ix in indices.iter_mut() {
                    rewrite_pure_for_q_tile(ix, row_axis, rv);
                }
                rewrite_pure_for_q_tile(value, row_axis, rv);
            }
            if let Some(qa) = q_axis {
                if promoted_tids.contains(tensor) {
                    indices.insert(0, PureExpr::Axis(qa));
                }
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            if let Some(rv) = row_val {
                rewrite_pure_for_q_tile(cond, row_axis, rv);
            }
            fix_domain(&mut then_block.domain);
            fix_domain(&mut else_block.domain);
            for (_, s) in &mut then_block.stmts {
                rewrite_stmt_for_q_tile(
                    s,
                    row_axis,
                    row_val,
                    q_axis,
                    promoted_tids,
                    old_top_scope,
                    new_top_scope,
                    old_top_domain,
                    new_top_domain,
                );
            }
            for (_, s) in &mut else_block.stmts {
                rewrite_stmt_for_q_tile(
                    s,
                    row_axis,
                    row_val,
                    q_axis,
                    promoted_tids,
                    old_top_scope,
                    new_top_scope,
                    old_top_domain,
                    new_top_domain,
                );
            }
            if let Some(rv) = row_val {
                for y in &mut then_block.yields {
                    rewrite_region_val_for_q_tile(y, row_axis, rv);
                }
                for y in &mut else_block.yields {
                    rewrite_region_val_for_q_tile(y, row_axis, rv);
                }
                for (_, t, e) in joins {
                    rewrite_region_val_for_q_tile(t, row_axis, rv);
                    rewrite_region_val_for_q_tile(e, row_axis, rv);
                }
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
            if let Some(rv) = row_val {
                rewrite_sym_for_q_tile(start, row_axis, rv);
                rewrite_sym_for_q_tile(end, row_axis, rv);
                rewrite_sym_for_q_tile(step, row_axis, rv);
                for (_, _, init, next) in carries.iter_mut() {
                    rewrite_pure_for_q_tile(init, row_axis, rv);
                    rewrite_pure_for_q_tile(next, row_axis, rv);
                }
                for y in &mut body.yields {
                    rewrite_region_val_for_q_tile(y, row_axis, rv);
                }
            }
            for (_, s) in &mut body.stmts {
                rewrite_stmt_for_q_tile(
                    s,
                    row_axis,
                    row_val,
                    q_axis,
                    promoted_tids,
                    old_top_scope,
                    new_top_scope,
                    old_top_domain,
                    new_top_domain,
                );
            }
        }
        Stmt::While {
            cond_block,
            carries,
            body,
            ..
        } => {
            if let Some(rv) = row_val {
                for (_, _, init, next) in carries.iter_mut() {
                    rewrite_pure_for_q_tile(init, row_axis, rv);
                    rewrite_pure_for_q_tile(next, row_axis, rv);
                }
                for y in &mut cond_block.yields {
                    rewrite_region_val_for_q_tile(y, row_axis, rv);
                }
                for y in &mut body.yields {
                    rewrite_region_val_for_q_tile(y, row_axis, rv);
                }
            }
            for (_, s) in &mut cond_block.stmts {
                rewrite_stmt_for_q_tile(
                    s,
                    row_axis,
                    row_val,
                    q_axis,
                    promoted_tids,
                    old_top_scope,
                    new_top_scope,
                    old_top_domain,
                    new_top_domain,
                );
            }
            for (_, s) in &mut body.stmts {
                rewrite_stmt_for_q_tile(
                    s,
                    row_axis,
                    row_val,
                    q_axis,
                    promoted_tids,
                    old_top_scope,
                    new_top_scope,
                    old_top_domain,
                    new_top_domain,
                );
            }
        }
        Stmt::Check { cond, .. } => {
            if let Some(rv) = row_val {
                rewrite_pure_for_q_tile(cond, row_axis, rv);
            }
        }
        Stmt::Atomic { .. } | Stmt::Repack { .. } | Stmt::Return { .. } => {}
    }
}

fn static_tensor_bytes(decl: &TensorDecl) -> Option<usize> {
    let mut elems: usize = 1;
    for ext in &decl.view.extents {
        let SymExpr::Const(c) = ext.simplify() else {
            return None;
        };
        if c <= 0 {
            return None;
        }
        elems = elems.checked_mul(usize::try_from(c).ok()?)?;
    }
    let elem_bytes = decl.view.decoded_dtype.bytes() as usize;
    elems.checked_mul(elem_bytes)
}

#[allow(clippy::too_many_arguments)]
fn wrap_stmts_in_q_tile_loop(
    stmts: Vec<(StmtId, Stmt)>,
    row_axis: AxisId,
    tile_r: u32,
    m_pure: &PureExpr,
    promoted_tids: &HashSet<TensorId>,
    old_scope: ControlScopeId,
    old_domain: WorkDomainId,
    work_domains: &mut Vec<WorkDomainRecord>,
    id_gen: &mut IdGen,
) -> (StmtId, Stmt) {
    let q_axis = id_gen.fresh_axis();
    let q_scope = id_gen.fresh_scope();
    let q_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, false);
    let then_scope = id_gen.fresh_scope();
    let else_scope = id_gen.fresh_scope();
    let row_q_val = id_gen.fresh_val();
    let in_m_val = id_gen.fresh_val();

    let row_q_expr = PureExpr::Binary {
        op: PureBinaryOp::Add,
        lhs: Box::new(PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs: Box::new(PureExpr::Axis(row_axis)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(tile_r as i32))),
            dtype: DType::I32,
        }),
        rhs: Box::new(PureExpr::Axis(q_axis)),
        dtype: DType::I32,
    };
    let in_m_expr = PureExpr::Binary {
        op: PureBinaryOp::Lt,
        lhs: Box::new(PureExpr::Val(row_q_val)),
        rhs: Box::new(m_pure.clone()),
        dtype: DType::Bool,
    };

    let mut body_stmts = stmts;
    for (_, s) in &mut body_stmts {
        rewrite_stmt_for_q_tile(
            s,
            row_axis,
            Some(row_q_val),
            Some(q_axis),
            promoted_tids,
            old_scope,
            then_scope,
            old_domain,
            q_domain,
        );
    }

    let if_stmt = (
        id_gen.fresh_stmt(),
        Stmt::If {
            cond: PureExpr::Val(in_m_val),
            then_block: Block {
                scope: then_scope,
                domain: q_domain,
                params: Vec::new(),
                stmts: body_stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            else_block: Block {
                scope: else_scope,
                domain: q_domain,
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            joins: Vec::new(),
        },
    );

    (
        id_gen.fresh_stmt(),
        Stmt::For {
            domain: q_domain,
            axis: q_axis,
            start: SymExpr::Const(0),
            end: SymExpr::Const(i64::from(tile_r)),
            step: SymExpr::Const(1),
            parallel: false,
            carries: Vec::new(),
            body: Block {
                scope: q_scope,
                domain: q_domain,
                params: Vec::new(),
                stmts: vec![
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Let {
                            dst: row_q_val,
                            dtype: DType::I32,
                            expr: row_q_expr,
                        },
                    ),
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Let {
                            dst: in_m_val,
                            dtype: DType::Bool,
                            expr: in_m_expr,
                        },
                    ),
                    if_stmt,
                ],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
    )
}

fn try_coalesce_q_tile_nest(
    outer_stmt: &mut Stmt,
    tensors: &mut Vec<TensorDecl>,
    external_tensors: &HashSet<TensorId>,
    extent_ref_tensors: &HashSet<TensorId>,
    work_domains: &mut Vec<WorkDomainRecord>,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    sym_bounds: &crate::analysis::SymBoundsMap,
    id_gen: &mut IdGen,
) -> bool {
    // 1. Match `for row in 0..M` (no carries, unit step, M != Const(<=1))
    //    enclosing a single `for kv_head in 0..KV` (no carries, unit step).
    let Stmt::For {
        axis: row_axis,
        start: outer_start,
        end: outer_end,
        step: outer_step,
        carries: outer_carries,
        body: outer_body,
        ..
    } = outer_stmt
    else {
        return false;
    };
    if !outer_carries.is_empty()
        || !is_zero_to_ext_unit_step(outer_start, outer_step)
        || !outer_body.yields.is_empty()
        || outer_body.stmts.len() != 1
    {
        return false;
    }
    let m_expr = outer_end.simplify();
    let static_m: Option<i64> = match &m_expr {
        SymExpr::Const(c) if *c <= 1 => return false,
        SymExpr::Const(c) => Some(*c),
        _ => None,
    };
    // When `M` is symbolic (so it may be `1` at runtime, e.g. `attention_decode_k8v4`
    // with `where M <= VERIFY_ROWS`), a domain-proven small upper bound (`<= 16`)
    // identifies a decode/verify regime where `M = 1` requires un-tiled Split-KV
    // parallelism rather than `B_r = 4` Q-tiling (which gives zero KV reuse at
    // `M = 1` and prevents Split-KV online-softmax partitioning).
    if static_m.is_none() {
        let lookup_hi = |expr: &SymExpr| -> Option<i64> {
            if let Some(&(_, Some(hi))) = sym_bounds.get(expr) {
                return Some(hi);
            }
            if let SymExpr::Extent { tensor, axis } = expr {
                if let Some(decl) = tensors.iter().find(|t| t.id == *tensor) {
                    if let Some(ext) = decl.view.extents.get(*axis) {
                        if let Some(&(_, Some(hi))) = sym_bounds
                            .get(ext)
                            .or_else(|| sym_bounds.get(&ext.simplify()))
                        {
                            return Some(hi);
                        }
                    }
                }
            }
            None
        };
        if lookup_hi(&m_expr)
            .or_else(|| lookup_hi(outer_end))
            .is_some_and(|hi| hi <= 16)
        {
            return false;
        }
    }
    let Some(m_pure) = sym_expr_to_pure_i32(&m_expr) else {
        return false;
    };
    let row_axis = *row_axis;

    let Stmt::For {
        start: inner_start,
        end: _inner_end,
        step: inner_step,
        carries: inner_carries,
        body: kv_body,
        ..
    } = &mut outer_body.stmts[0].1
    else {
        return false;
    };
    if !inner_carries.is_empty()
        || !is_zero_to_ext_unit_step(inner_start, inner_step)
        || !kv_body.yields.is_empty()
    {
        return false;
    }
    if kv_body
        .stmts
        .iter()
        .any(|(_, s)| stmt_has_forbidden_tile_effect(s))
    {
        return false;
    }

    // 2. Find a unique coalescable `span` loop inside `kv_body.stmts`.
    struct SpanMatch {
        span_idx: usize,
        lo_val: ValId,
        hi_val: ValId,
        span_prefix_len: usize,
        token_idx: usize,
        decode_split_idx: usize,
        shared_kv_tids: HashSet<TensorId>,
    }

    let mut found: Option<SpanMatch> = None;
    for (idx, (_, stmt)) in kv_body.stmts.iter().enumerate() {
        let Stmt::For {
            start: sp_start,
            step: sp_step,
            carries: sp_carries,
            body: sp_body,
            ..
        } = stmt
        else {
            continue;
        };
        if !is_zero_to_ext_unit_step(sp_start, sp_step) || !sp_body.yields.is_empty() {
            continue;
        }
        // Collect tensors written by row-dependent prologue statements before `idx`
        // (e.g. `qt`, `maximum`, `denominator`, `accumulator`). These define the
        // dataflow boundary between row-invariant KV decode and row-dependent absorb.
        let mut pre_row_dep_vals: HashSet<ValId> = HashSet::new();
        let mut pre_row_dep_tids: HashSet<TensorId> = HashSet::new();
        for (_, pre_s) in &kv_body.stmts[..idx] {
            let mut r = HashSet::new();
            let mut w = HashSet::new();
            collect_read_tensors_in_stmt(pre_s, &mut r);
            collect_written_tensors_in_stmt(pre_s, &mut w);
            if stmt_uses_axis_or_vals(pre_s, row_axis, &pre_row_dep_vals)
                || !r.is_disjoint(&pre_row_dep_tids)
                || !w.is_disjoint(&pre_row_dep_tids)
            {
                pre_row_dep_tids.extend(w);
                collect_defined_vals_in_stmts(&[(StmtId(0), pre_s.clone())], &mut pre_row_dep_vals);
            }
        }
        if pre_row_dep_tids.is_empty() {
            continue;
        }

        // Any carries on `span_for` (e.g. `ordinal` when `B == 0`) must be dead
        // (never used outside their own next-value update or after `span_for`).
        let carry_vals: HashSet<ValId> = sp_carries.iter().map(|(cv, _, _, _)| *cv).collect();
        let carry_next_vals: HashSet<ValId> = sp_carries
            .iter()
            .filter_map(|(_, _, _, next)| match next {
                PureExpr::Val(v) => Some(*v),
                _ => None,
            })
            .collect();
        if !carry_vals.is_empty() {
            let mut after_used = HashSet::new();
            for (_, after_s) in &kv_body.stmts[(idx + 1)..] {
                let tmp_blk = Block {
                    scope: kv_body.scope,
                    domain: kv_body.domain,
                    params: Vec::new(),
                    stmts: vec![(StmtId(0), after_s.clone())],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                };
                collect_used_vals_in_block(&tmp_blk, &mut after_used);
            }
            if carry_vals.iter().any(|cv| after_used.contains(cv)) {
                continue;
            }
        }

        // Scan `sp_body.stmts`: pure/load prefix, then `Stmt::If`, then optional dead lets.
        let Some(if_idx) = sp_body
            .stmts
            .iter()
            .position(|(_, s)| matches!(s, Stmt::If { .. }))
        else {
            continue;
        };
        if !stmts_are_pure_loads_and_lets(&sp_body.stmts[..if_idx]) {
            continue;
        }
        if !sp_body.stmts[(if_idx + 1)..]
            .iter()
            .all(|(_, s)| matches!(s, Stmt::Let { .. }))
        {
            continue;
        }
        let Stmt::If {
            cond: _span_cond,
            then_block,
            else_block,
            joins,
        } = &sp_body.stmts[if_idx].1
        else {
            continue;
        };
        if !else_block.stmts.is_empty() {
            continue;
        }
        // Any `joins` on the span guard `If` must only feed dead carries of `span_for`.
        if !joins.iter().all(|(rp, _, _)| match rp {
            RegionParam::Scalar(v, _) => carry_next_vals.contains(v),
            _ => false,
        }) {
            continue;
        }
        // Inside `then_block`, find the `token` loop (`start = Param(lo), end = Param(hi)`).
        let Some(token_idx) = then_block
            .stmts
            .iter()
            .position(|(_, s)| matches!(s, Stmt::For { .. }))
        else {
            continue;
        };
        if !then_block.stmts[..token_idx]
            .iter()
            .all(|(_, s)| matches!(s, Stmt::Let { .. }))
            || !then_block.stmts[(token_idx + 1)..]
                .iter()
                .all(|(_, s)| matches!(s, Stmt::Let { .. }))
        {
            continue;
        }
        let Stmt::For {
            start: tok_start,
            end: tok_end,
            step: tok_step,
            carries: tok_carries,
            body: tok_body,
            ..
        } = &then_block.stmts[token_idx].1
        else {
            continue;
        };
        if !tok_carries.is_empty()
            || !matches!(tok_step.simplify(), SymExpr::Const(1))
            || !tok_body.yields.is_empty()
        {
            continue;
        }
        let (SymExpr::Param(lo_val), SymExpr::Param(hi_val)) = (tok_start, tok_end) else {
            continue;
        };
        let mut prefix_defs = HashSet::new();
        collect_defined_vals_in_stmts(&sp_body.stmts[..if_idx], &mut prefix_defs);
        if !prefix_defs.contains(lo_val) || !prefix_defs.contains(hi_val) {
            continue;
        }
        // Verify carry vals are never read inside `token_for`.
        if !carry_vals.is_empty() {
            let mut body_used = HashSet::new();
            collect_used_vals_in_block(tok_body, &mut body_used);
            if carry_vals.iter().any(|cv| body_used.contains(cv)) {
                continue;
            }
        }

        // Split `tok_body.stmts` into `kv_decode_stmts` (row-invariant prefix that
        // neither mentions `row_axis` nor touches `pre_row_dep_tids`) and
        // `absorb_stmts` (row-dependent state absorption suffix).
        let empty_vals: HashSet<ValId> = HashSet::new();
        let mut split_idx = 0usize;
        while split_idx < tok_body.stmts.len() {
            let (_, s) = &tok_body.stmts[split_idx];
            if stmt_uses_axis_or_vals(s, row_axis, &empty_vals) {
                break;
            }
            let mut r = HashSet::new();
            let mut w = HashSet::new();
            collect_read_tensors_in_stmt(s, &mut r);
            collect_written_tensors_in_stmt(s, &mut w);
            if !r.is_disjoint(&pre_row_dep_tids) || !w.is_disjoint(&pre_row_dep_tids) {
                break;
            }
            if w.iter()
                .any(|t| tensors.get(t.0 as usize).is_none_or(|d| d.role != TensorRole::Scratch))
            {
                break;
            }
            split_idx += 1;
        }
        if split_idx == 0 || split_idx >= tok_body.stmts.len() {
            continue;
        }
        let decode_slice = &tok_body.stmts[..split_idx];
        let absorb_slice = &tok_body.stmts[split_idx..];

        // Decode prefix must perform at least one non-scratch (global) load.
        if !decode_slice
            .iter()
            .any(|(_, s)| stmt_loads_non_scratch(s, tensors))
        {
            continue;
        }
        // Collect tensors written by decode prefix vs read/written by absorb suffix.
        let mut shared_kv_tids = HashSet::new();
        for (_, s) in decode_slice {
            collect_written_tensors_in_stmt(s, &mut shared_kv_tids);
        }
        if shared_kv_tids.is_empty() {
            continue;
        }
        let mut absorb_reads = HashSet::new();
        let mut absorb_writes = HashSet::new();
        for (_, s) in absorb_slice {
            collect_read_tensors_in_stmt(s, &mut absorb_reads);
            collect_written_tensors_in_stmt(s, &mut absorb_writes);
        }
        // Absorb must read at least one shared KV scratch, never write them, and only write scratch.
        if shared_kv_tids.is_disjoint(&absorb_reads)
            || !shared_kv_tids.is_disjoint(&absorb_writes)
            || absorb_writes
                .iter()
                .any(|t| tensors.get(t.0 as usize).is_none_or(|d| d.role != TensorRole::Scratch))
        {
            continue;
        }
        // Decode prefix must not read any tensor written by absorb, nor export ValIds to absorb.
        let mut decode_reads = HashSet::new();
        for (_, s) in decode_slice {
            collect_read_tensors_in_stmt(s, &mut decode_reads);
        }
        if !decode_reads.is_disjoint(&absorb_writes) {
            continue;
        }
        let mut decode_defs = HashSet::new();
        collect_defined_vals_in_stmts(decode_slice, &mut decode_defs);
        let absorb_blk_tmp = Block {
            scope: tok_body.scope,
            domain: tok_body.domain,
            params: Vec::new(),
            stmts: absorb_slice.to_vec(),
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };
        let mut absorb_used_vals = HashSet::new();
        collect_used_vals_in_block(&absorb_blk_tmp, &mut absorb_used_vals);
        if !decode_defs.is_disjoint(&absorb_used_vals) {
            continue;
        }

        if found.is_some() {
            // Multiple coalescable span loops: conservatively skip.
            return false;
        }
        found = Some(SpanMatch {
            span_idx: idx,
            lo_val: *lo_val,
            hi_val: *hi_val,
            span_prefix_len: if_idx,
            token_idx,
            decode_split_idx: split_idx,
            shared_kv_tids,
        });
    }

    let Some(sm) = found else {
        return false;
    };

    // 3. Partition `kv_body.stmts` into:
    //    [0..inv_pro_end): row-invariant prologue
    //    [inv_pro_end..sm.span_idx): row-dependent prologue
    //    [sm.span_idx]: coalesced span loop
    //    [sm.span_idx + 1..]: row-dependent epilogue (fresh loop + finalize)
    let mut kv_row_dep_vals = HashSet::new();
    let mut inv_pro_end = 0usize;
    while inv_pro_end < sm.span_idx {
        let (_, s) = &kv_body.stmts[inv_pro_end];
        if stmt_uses_axis_or_vals(s, row_axis, &kv_row_dep_vals) {
            break;
        }
        let mut w = HashSet::new();
        collect_written_tensors_in_stmt(s, &mut w);
        // Only keep statements in invariant prologue that write exclusively to `shared_kv_tids`
        // (or no tensors at all).
        if !w.is_subset(&sm.shared_kv_tids) {
            break;
        }
        inv_pro_end += 1;
    }
    kv_row_dep_vals.clear();

    // Ensure no ValId defined in `row_prologue` or `span_for` is used in later segments.
    let seg_used_vals = |slice: &[(StmtId, Stmt)]| -> HashSet<ValId> {
        let tmp = Block {
            scope: kv_body.scope,
            domain: kv_body.domain,
            params: Vec::new(),
            stmts: slice.to_vec(),
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };
        let mut out = HashSet::new();
        collect_used_vals_in_block(&tmp, &mut out);
        out
    };
    let mut row_pro_defs = HashSet::new();
    collect_defined_vals_in_stmts(&kv_body.stmts[inv_pro_end..sm.span_idx], &mut row_pro_defs);
    let after_pro_used = seg_used_vals(&kv_body.stmts[sm.span_idx..]);
    if !row_pro_defs.is_disjoint(&after_pro_used) {
        return false;
    }
    let mut span_defs = HashSet::new();
    collect_defined_vals_in_stmts(&kv_body.stmts[sm.span_idx..=sm.span_idx], &mut span_defs);
    let epi_used = seg_used_vals(&kv_body.stmts[(sm.span_idx + 1)..]);
    if !span_defs.is_disjoint(&epi_used) {
        return false;
    }

    // 4. Identify scratch tensors that are live across segments (must be promoted to `[B_r, ...]`).
    let seg_tensors = |slice: &[(StmtId, Stmt)]| -> (HashSet<TensorId>, HashSet<TensorId>) {
        let mut r = HashSet::new();
        let mut w = HashSet::new();
        for (_, s) in slice {
            collect_read_tensors_in_stmt(s, &mut r);
            collect_written_tensors_in_stmt(s, &mut w);
        }
        (r, w)
    };
    let (pro_r, pro_w) = seg_tensors(&kv_body.stmts[inv_pro_end..sm.span_idx]);
    let (span_r, span_w) = seg_tensors(&kv_body.stmts[sm.span_idx..=sm.span_idx]);
    let (epi_r, epi_w) = seg_tensors(&kv_body.stmts[(sm.span_idx + 1)..]);

    // Verify `shared_kv_tids` are never read in epilogue or written in row_prologue/epilogue.
    if !sm.shared_kv_tids.is_disjoint(&pro_w)
        || !sm.shared_kv_tids.is_disjoint(&epi_r)
        || !sm.shared_kv_tids.is_disjoint(&epi_w)
    {
        return false;
    }

    let mut all_kv_scratch: HashSet<TensorId> = HashSet::new();
    for tid in pro_r
        .iter()
        .chain(pro_w.iter())
        .chain(span_r.iter())
        .chain(span_w.iter())
        .chain(epi_r.iter())
        .chain(epi_w.iter())
    {
        if tensors
            .get(tid.0 as usize)
            .is_some_and(|d| d.role == TensorRole::Scratch)
        {
            all_kv_scratch.insert(*tid);
        }
    }

    let mut promoted_tids: HashSet<TensorId> = HashSet::new();
    for &tid in &all_kv_scratch {
        if sm.shared_kv_tids.contains(&tid) {
            continue;
        }
        let in_pro = pro_r.contains(&tid) || pro_w.contains(&tid);
        let in_span = span_r.contains(&tid) || span_w.contains(&tid);
        let in_epi = epi_r.contains(&tid) || epi_w.contains(&tid);
        let seg_count = usize::from(in_pro) + usize::from(in_span) + usize::from(in_epi);
        if seg_count >= 2 || in_span {
            // Live across segments (or updated in span loop): must be promoted to `[B_r, ...]`.
            if external_tensors.contains(&tid) || extent_ref_tensors.contains(&tid) {
                return false;
            }
            promoted_tids.insert(tid);
        }
    }
    if promoted_tids.is_empty() {
        return false;
    }

    // 5. Derive `B_r` strictly from exact physical static byte footprint (zero magic heuristics):
    //    fit `B_r * (per_row_bytes + 12) + shared_bytes <= 24 KiB` (8 KiB headroom inside 32 KiB SMEM
    //    for CTA-coop reduction scratch, alignment padding, and staging).
    const SMEM_TILE_BUDGET_BYTES: usize = 24 * 1024;
    let mut per_row_bytes: usize = 0;
    for &tid in &promoted_tids {
        let Some(b) = tensors.get(tid.0 as usize).and_then(static_tensor_bytes) else {
            return false;
        };
        per_row_bytes = per_row_bytes.saturating_add(b);
    }
    let mut shared_bytes: usize = 0;
    for &tid in &all_kv_scratch {
        if !promoted_tids.contains(&tid) {
            if let Some(b) = tensors.get(tid.0 as usize).and_then(static_tensor_bytes) {
                shared_bytes = shared_bytes.saturating_add(b);
            }
        }
    }

    let mut tile_r: u32 = 1;
    for cand in [8u32, 4u32, 2u32] {
        if let Some(m) = static_m {
            if i64::from(cand) > m {
                continue;
            }
        }
        let total = (cand as usize)
            .saturating_mul(per_row_bytes.saturating_add(12))
            .saturating_add(shared_bytes);
        if total <= SMEM_TILE_BUDGET_BYTES {
            tile_r = cand;
            break;
        }
    }
    if tile_r < 2 {
        return false;
    }

    // 6. Commit the transformation!
    // (a) Promote `promoted_tids` by prepending `tile_r` to `extents` and `ext0 * stride0` to `strides`.
    for &tid in &promoted_tids {
        let decl = &mut tensors[tid.0 as usize];
        let outer_stride = if let (Some(e0), Some(s0)) =
            (decl.view.extents.first(), decl.view.strides.first())
        {
            SymExpr::Mul(Box::new(e0.clone()), Box::new(s0.clone())).simplify()
        } else {
            SymExpr::Const(1)
        };
        decl.view.extents.insert(0, SymExpr::Const(i64::from(tile_r)));
        decl.view.strides.insert(0, outer_stride);
    }

    // (b) Allocate 3 tiny `[tile_r] i32` scratch arrays for per-row span bounds.
    let kv_scope = kv_body.scope;
    let kv_domain = kv_body.domain;
    let mut next_storage = tensors
        .iter()
        .map(|d| d.view.storage.0)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    let mut alloc_tile_i32_scratch = |tensors: &mut Vec<TensorDecl>| -> TensorId {
        let tid = TensorId(tensors.len() as u32);
        let sid = crate::StorageId(next_storage);
        next_storage += 1;
        tensors.push(TensorDecl {
            id: tid,
            role: TensorRole::Scratch,
            view: crate::PhysicalView {
                storage: sid,
                repr: registry::dense(DType::I32),
                decoded_dtype: DType::I32,
                extents: vec![SymExpr::Const(i64::from(tile_r))],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: crate::StorageAccess::DeviceReadWrite,
                slab: None,
            },
        });
        scratch_decl_scopes.insert(tid, kv_scope);
        tid
    };
    let tile_lo_tid = alloc_tile_i32_scratch(tensors);
    let tile_hi_tid = alloc_tile_i32_scratch(tensors);
    let tile_valid_tid = alloc_tile_i32_scratch(tensors);

    // (c) Strip-mine `outer_for.end` to `CeilDiv(M, tile_r)`.
    *outer_end = SymExpr::CeilDiv(Box::new(m_expr), Box::new(SymExpr::Const(i64::from(tile_r))))
        .simplify();

    // (d) Take original `kv_body.stmts` and build the 4 rewritten segments.
    let mut orig_stmts = std::mem::take(&mut kv_body.stmts);
    let row_epilogue = orig_stmts.split_off(sm.span_idx + 1);
    let (_, span_stmt) = orig_stmts.pop().expect("span_idx in bounds");
    let row_prologue = orig_stmts.split_off(inv_pro_end);
    let inv_prologue = orig_stmts;

    let mut new_kv_stmts: Vec<(StmtId, Stmt)> = inv_prologue;
    if !row_prologue.is_empty() {
        new_kv_stmts.push(wrap_stmts_in_q_tile_loop(
            row_prologue,
            row_axis,
            tile_r,
            &m_pure,
            &promoted_tids,
            kv_scope,
            kv_domain,
            work_domains,
            id_gen,
        ));
    }

    // (e) Build the coalesced `span` loop.
    let Stmt::For {
        domain: sp_domain,
        axis: sp_axis,
        start: sp_start,
        end: sp_end,
        step: sp_step,
        parallel: sp_parallel,
        body: mut sp_body,
        ..
    } = span_stmt
    else {
        unreachable!();
    };
    let sp_scope = sp_body.scope;
    let mut sp_prefix = sp_body.stmts.drain(..sm.span_prefix_len).collect::<Vec<_>>();
    let (_, if_stmt) = sp_body.stmts.remove(0);
    let Stmt::If {
        cond: mut span_cond,
        then_block: mut sp_then,
        ..
    } = if_stmt
    else {
        unreachable!();
    };
    let (_, tok_stmt) = sp_then.stmts.remove(sm.token_idx);
    let Stmt::For {
        domain: tok_domain,
        axis: tok_axis,
        step: tok_step,
        parallel: tok_parallel,
        body: mut tok_body,
        ..
    } = tok_stmt
    else {
        unreachable!();
    };
    let tok_scope = tok_body.scope;
    let absorb_stmts = tok_body.stmts.split_off(sm.decode_split_idx);
    let mut decode_stmts = tok_body.stmts;

    // -- Step A inside `for span in 0..R`: compute union `[tile_lo, tile_hi)` + `any_valid`.
    let q_init_axis = id_gen.fresh_axis();
    let q_init_scope = id_gen.fresh_scope();
    let q_init_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, false);
    let init_then_scope = id_gen.fresh_scope();
    let init_else_scope = id_gen.fresh_scope();
    let init_row_q = id_gen.fresh_val();
    let init_in_m = id_gen.fresh_val();
    let carry_lo = id_gen.fresh_val();
    let carry_hi = id_gen.fresh_val();
    let carry_any = id_gen.fresh_val();
    let v_bool_val = id_gen.fresh_val();
    let v_i32_val = id_gen.fresh_val();
    let next_lo_val = id_gen.fresh_val();
    let next_hi_val = id_gen.fresh_val();
    let next_any_val = id_gen.fresh_val();
    let join_lo = id_gen.fresh_val();
    let join_hi = id_gen.fresh_val();
    let join_any = id_gen.fresh_val();

    for (_, s) in &mut sp_prefix {
        rewrite_stmt_for_q_tile(
            s,
            row_axis,
            Some(init_row_q),
            Some(q_init_axis),
            &promoted_tids,
            sp_scope,
            init_then_scope,
            sp_domain,
            q_init_domain,
        );
    }
    rewrite_pure_for_q_tile(&mut span_cond, row_axis, init_row_q);

    let mut init_then_stmts = sp_prefix;
    init_then_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: v_bool_val,
            dtype: DType::Bool,
            expr: span_cond,
        },
    ));
    init_then_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: v_i32_val,
            dtype: DType::I32,
            expr: PureExpr::Select {
                cond: Box::new(PureExpr::Val(v_bool_val)),
                then_val: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                else_val: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                dtype: DType::I32,
            },
        },
    ));
    init_then_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::Store {
            scope: init_then_scope,
            tensor: tile_lo_tid,
            indices: vec![PureExpr::Axis(q_init_axis)],
            value: PureExpr::Val(sm.lo_val),
        },
    ));
    init_then_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::Store {
            scope: init_then_scope,
            tensor: tile_hi_tid,
            indices: vec![PureExpr::Axis(q_init_axis)],
            value: PureExpr::Val(sm.hi_val),
        },
    ));
    init_then_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::Store {
            scope: init_then_scope,
            tensor: tile_valid_tid,
            indices: vec![PureExpr::Axis(q_init_axis)],
            value: PureExpr::Val(v_i32_val),
        },
    ));
    init_then_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: next_lo_val,
            dtype: DType::I32,
            expr: PureExpr::Select {
                cond: Box::new(PureExpr::Val(v_bool_val)),
                then_val: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Min,
                    lhs: Box::new(PureExpr::Val(carry_lo)),
                    rhs: Box::new(PureExpr::Val(sm.lo_val)),
                    dtype: DType::I32,
                }),
                else_val: Box::new(PureExpr::Val(carry_lo)),
                dtype: DType::I32,
            },
        },
    ));
    init_then_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: next_hi_val,
            dtype: DType::I32,
            expr: PureExpr::Select {
                cond: Box::new(PureExpr::Val(v_bool_val)),
                then_val: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Max,
                    lhs: Box::new(PureExpr::Val(carry_hi)),
                    rhs: Box::new(PureExpr::Val(sm.hi_val)),
                    dtype: DType::I32,
                }),
                else_val: Box::new(PureExpr::Val(carry_hi)),
                dtype: DType::I32,
            },
        },
    ));
    init_then_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: next_any_val,
            dtype: DType::I32,
            expr: PureExpr::Select {
                cond: Box::new(PureExpr::Val(v_bool_val)),
                then_val: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
                else_val: Box::new(PureExpr::Val(carry_any)),
                dtype: DType::I32,
            },
        },
    ));

    let init_else_stmts = vec![
        (
            id_gen.fresh_stmt(),
            Stmt::Store {
                scope: init_else_scope,
                tensor: tile_lo_tid,
                indices: vec![PureExpr::Axis(q_init_axis)],
                value: PureExpr::Const(ReferenceScalar::I32(0)),
            },
        ),
        (
            id_gen.fresh_stmt(),
            Stmt::Store {
                scope: init_else_scope,
                tensor: tile_hi_tid,
                indices: vec![PureExpr::Axis(q_init_axis)],
                value: PureExpr::Const(ReferenceScalar::I32(0)),
            },
        ),
        (
            id_gen.fresh_stmt(),
            Stmt::Store {
                scope: init_else_scope,
                tensor: tile_valid_tid,
                indices: vec![PureExpr::Axis(q_init_axis)],
                value: PureExpr::Const(ReferenceScalar::I32(0)),
            },
        ),
    ];

    let q_init_loop = (
        id_gen.fresh_stmt(),
        Stmt::For {
            domain: q_init_domain,
            axis: q_init_axis,
            start: SymExpr::Const(0),
            end: SymExpr::Const(i64::from(tile_r)),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![
                (
                    carry_lo,
                    DType::I32,
                    PureExpr::Const(ReferenceScalar::I32(i32::MAX)),
                    PureExpr::Val(join_lo),
                ),
                (
                    carry_hi,
                    DType::I32,
                    PureExpr::Const(ReferenceScalar::I32(0)),
                    PureExpr::Val(join_hi),
                ),
                (
                    carry_any,
                    DType::I32,
                    PureExpr::Const(ReferenceScalar::I32(0)),
                    PureExpr::Val(join_any),
                ),
            ],
            body: Block {
                scope: q_init_scope,
                domain: q_init_domain,
                params: Vec::new(),
                stmts: vec![
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Let {
                            dst: init_row_q,
                            dtype: DType::I32,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    lhs: Box::new(PureExpr::Axis(row_axis)),
                                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(
                                        tile_r as i32,
                                    ))),
                                    dtype: DType::I32,
                                }),
                                rhs: Box::new(PureExpr::Axis(q_init_axis)),
                                dtype: DType::I32,
                            },
                        },
                    ),
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Let {
                            dst: init_in_m,
                            dtype: DType::Bool,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Lt,
                                lhs: Box::new(PureExpr::Val(init_row_q)),
                                rhs: Box::new(m_pure.clone()),
                                dtype: DType::Bool,
                            },
                        },
                    ),
                    (
                        id_gen.fresh_stmt(),
                        Stmt::If {
                            cond: PureExpr::Val(init_in_m),
                            then_block: Block {
                                scope: init_then_scope,
                                domain: q_init_domain,
                                params: Vec::new(),
                                stmts: init_then_stmts,
                                yields: Vec::new(),
                                local_scratches: Vec::new(),
                            },
                            else_block: Block {
                                scope: init_else_scope,
                                domain: q_init_domain,
                                params: Vec::new(),
                                stmts: init_else_stmts,
                                yields: Vec::new(),
                                local_scratches: Vec::new(),
                            },
                            joins: vec![
                                (
                                    RegionParam::Scalar(join_lo, DType::I32),
                                    RegionValue::Scalar(PureExpr::Val(next_lo_val), DType::I32),
                                    RegionValue::Scalar(PureExpr::Val(carry_lo), DType::I32),
                                ),
                                (
                                    RegionParam::Scalar(join_hi, DType::I32),
                                    RegionValue::Scalar(PureExpr::Val(next_hi_val), DType::I32),
                                    RegionValue::Scalar(PureExpr::Val(carry_hi), DType::I32),
                                ),
                                (
                                    RegionParam::Scalar(join_any, DType::I32),
                                    RegionValue::Scalar(PureExpr::Val(next_any_val), DType::I32),
                                    RegionValue::Scalar(PureExpr::Val(carry_any), DType::I32),
                                ),
                            ],
                        },
                    ),
                ],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
    );

    // -- Step B inside `for span in 0..R`: `if any_valid != 0 { for token in tile_lo..tile_hi { ... } }`.
    // Unroll the tiny `tile_r`-element per-token active check straight-line (zero loop,
    // zero carry, zero CTA-coop butterfly shuffle) so `any_act_bool` stays 100% uniform
    // across all lanes on CPU and all threads in a workgroup on GPU.
    let mut chk_stmts: Vec<(StmtId, Stmt)> = Vec::with_capacity((tile_r as usize) * 5);
    let mut running_any_act: Option<ValId> = None;
    for q_idx in 0..tile_r {
        let q_const = PureExpr::Const(ReferenceScalar::I32(q_idx as i32));
        let chk_v = id_gen.fresh_val();
        let chk_lo = id_gen.fresh_val();
        let chk_hi = id_gen.fresh_val();
        let chk_act = id_gen.fresh_val();
        chk_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Load {
                scope: tok_scope,
                dst: chk_v,
                tensor: tile_valid_tid,
                indices: vec![q_const.clone()],
                dtype: DType::I32,
                component: None,
            },
        ));
        chk_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Load {
                scope: tok_scope,
                dst: chk_lo,
                tensor: tile_lo_tid,
                indices: vec![q_const.clone()],
                dtype: DType::I32,
                component: None,
            },
        ));
        chk_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Load {
                scope: tok_scope,
                dst: chk_hi,
                tensor: tile_hi_tid,
                indices: vec![q_const],
                dtype: DType::I32,
                component: None,
            },
        ));
        chk_stmts.push((
            id_gen.fresh_stmt(),
            Stmt::Let {
                dst: chk_act,
                dtype: DType::Bool,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::LogicalAnd,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::LogicalAnd,
                        lhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Ne,
                            lhs: Box::new(PureExpr::Val(chk_v)),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                            dtype: DType::Bool,
                        }),
                        rhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Ge,
                            lhs: Box::new(PureExpr::Axis(tok_axis)),
                            rhs: Box::new(PureExpr::Val(chk_lo)),
                            dtype: DType::Bool,
                        }),
                        dtype: DType::Bool,
                    }),
                    rhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Lt,
                        lhs: Box::new(PureExpr::Axis(tok_axis)),
                        rhs: Box::new(PureExpr::Val(chk_hi)),
                        dtype: DType::Bool,
                    }),
                    dtype: DType::Bool,
                },
            },
        ));
        running_any_act = Some(match running_any_act {
            None => chk_act,
            Some(prev) => {
                let merged = id_gen.fresh_val();
                chk_stmts.push((
                    id_gen.fresh_stmt(),
                    Stmt::Let {
                        dst: merged,
                        dtype: DType::Bool,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::LogicalOr,
                            lhs: Box::new(PureExpr::Val(prev)),
                            rhs: Box::new(PureExpr::Val(chk_act)),
                            dtype: DType::Bool,
                        },
                    },
                ));
                merged
            }
        });
    }
    let any_act_bool = running_any_act.expect("tile_r >= 2");

    let act_then_scope = id_gen.fresh_scope();
    let act_else_scope = id_gen.fresh_scope();
    for (_, s) in &mut decode_stmts {
        rewrite_stmt_for_q_tile(
            s,
            row_axis,
            None,
            None,
            &promoted_tids,
            tok_scope,
            act_then_scope,
            tok_domain,
            tok_domain,
        );
    }

    let q_abs_axis = id_gen.fresh_axis();
    let q_abs_scope = id_gen.fresh_scope();
    let q_abs_domain = id_gen.fresh_domain(work_domains, WorkDomainKind::ControlLoop, false);
    let abs_then_scope = id_gen.fresh_scope();
    let abs_else_scope = id_gen.fresh_scope();
    let abs_v = id_gen.fresh_val();
    let abs_lo = id_gen.fresh_val();
    let abs_hi = id_gen.fresh_val();
    let abs_act = id_gen.fresh_val();
    let abs_row_q = id_gen.fresh_val();

    let mut abs_body_stmts = absorb_stmts;
    for (_, s) in &mut abs_body_stmts {
        rewrite_stmt_for_q_tile(
            s,
            row_axis,
            Some(abs_row_q),
            Some(q_abs_axis),
            &promoted_tids,
            tok_scope,
            abs_then_scope,
            tok_domain,
            q_abs_domain,
        );
    }
    let mut abs_then_full = vec![(
        id_gen.fresh_stmt(),
        Stmt::Let {
            dst: abs_row_q,
            dtype: DType::I32,
            expr: PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs: Box::new(PureExpr::Axis(row_axis)),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(tile_r as i32))),
                    dtype: DType::I32,
                }),
                rhs: Box::new(PureExpr::Axis(q_abs_axis)),
                dtype: DType::I32,
            },
        },
    )];
    abs_then_full.extend(abs_body_stmts);

    let q_abs_loop = (
        id_gen.fresh_stmt(),
        Stmt::For {
            domain: q_abs_domain,
            axis: q_abs_axis,
            start: SymExpr::Const(0),
            end: SymExpr::Const(i64::from(tile_r)),
            step: SymExpr::Const(1),
            parallel: false,
            carries: Vec::new(),
            body: Block {
                scope: q_abs_scope,
                domain: q_abs_domain,
                params: Vec::new(),
                stmts: vec![
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Load {
                            scope: q_abs_scope,
                            dst: abs_v,
                            tensor: tile_valid_tid,
                            indices: vec![PureExpr::Axis(q_abs_axis)],
                            dtype: DType::I32,
                            component: None,
                        },
                    ),
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Load {
                            scope: q_abs_scope,
                            dst: abs_lo,
                            tensor: tile_lo_tid,
                            indices: vec![PureExpr::Axis(q_abs_axis)],
                            dtype: DType::I32,
                            component: None,
                        },
                    ),
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Load {
                            scope: q_abs_scope,
                            dst: abs_hi,
                            tensor: tile_hi_tid,
                            indices: vec![PureExpr::Axis(q_abs_axis)],
                            dtype: DType::I32,
                            component: None,
                        },
                    ),
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Let {
                            dst: abs_act,
                            dtype: DType::Bool,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::LogicalAnd,
                                lhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::LogicalAnd,
                                    lhs: Box::new(PureExpr::Binary {
                                        op: PureBinaryOp::Ne,
                                        lhs: Box::new(PureExpr::Val(abs_v)),
                                        rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                                        dtype: DType::Bool,
                                    }),
                                    rhs: Box::new(PureExpr::Binary {
                                        op: PureBinaryOp::Ge,
                                        lhs: Box::new(PureExpr::Axis(tok_axis)),
                                        rhs: Box::new(PureExpr::Val(abs_lo)),
                                        dtype: DType::Bool,
                                    }),
                                    dtype: DType::Bool,
                                }),
                                rhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Lt,
                                    lhs: Box::new(PureExpr::Axis(tok_axis)),
                                    rhs: Box::new(PureExpr::Val(abs_hi)),
                                    dtype: DType::Bool,
                                }),
                                dtype: DType::Bool,
                            },
                        },
                    ),
                    (
                        id_gen.fresh_stmt(),
                        Stmt::If {
                            cond: PureExpr::Val(abs_act),
                            then_block: Block {
                                scope: abs_then_scope,
                                domain: q_abs_domain,
                                params: Vec::new(),
                                stmts: abs_then_full,
                                yields: Vec::new(),
                                local_scratches: Vec::new(),
                            },
                            else_block: Block {
                                scope: abs_else_scope,
                                domain: q_abs_domain,
                                params: Vec::new(),
                                stmts: Vec::new(),
                                yields: Vec::new(),
                                local_scratches: Vec::new(),
                            },
                            joins: Vec::new(),
                        },
                    ),
                ],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
    );

    let mut act_then_stmts = decode_stmts;
    act_then_stmts.push(q_abs_loop);

    let mut tok_body_stmts = chk_stmts;
    tok_body_stmts.push((
        id_gen.fresh_stmt(),
        Stmt::If {
            cond: PureExpr::Val(any_act_bool),
            then_block: Block {
                scope: act_then_scope,
                domain: tok_domain,
                params: Vec::new(),
                stmts: act_then_stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            else_block: Block {
                scope: act_else_scope,
                domain: tok_domain,
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            joins: Vec::new(),
        },
    ));

    let new_tok_for = (
        id_gen.fresh_stmt(),
        Stmt::For {
            domain: tok_domain,
            axis: tok_axis,
            start: SymExpr::Param(carry_lo),
            end: SymExpr::Param(carry_hi),
            step: tok_step,
            parallel: tok_parallel,
            carries: Vec::new(),
            body: Block {
                scope: tok_scope,
                domain: tok_domain,
                params: Vec::new(),
                stmts: tok_body_stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
    );

    let any_valid_bool = id_gen.fresh_val();
    let sp_then_scope = id_gen.fresh_scope();
    let sp_else_scope = id_gen.fresh_scope();
    let new_span_for = (
        id_gen.fresh_stmt(),
        Stmt::For {
            domain: sp_domain,
            axis: sp_axis,
            start: sp_start,
            end: sp_end,
            step: sp_step,
            parallel: sp_parallel,
            carries: Vec::new(),
            body: Block {
                scope: sp_scope,
                domain: sp_domain,
                params: Vec::new(),
                stmts: vec![
                    q_init_loop,
                    (
                        id_gen.fresh_stmt(),
                        Stmt::Let {
                            dst: any_valid_bool,
                            dtype: DType::Bool,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Ne,
                                lhs: Box::new(PureExpr::Val(carry_any)),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                                dtype: DType::Bool,
                            },
                        },
                    ),
                    (
                        id_gen.fresh_stmt(),
                        Stmt::If {
                            cond: PureExpr::Val(any_valid_bool),
                            then_block: Block {
                                scope: sp_then_scope,
                                domain: sp_domain,
                                params: Vec::new(),
                                stmts: vec![new_tok_for],
                                yields: Vec::new(),
                                local_scratches: Vec::new(),
                            },
                            else_block: Block {
                                scope: sp_else_scope,
                                domain: sp_domain,
                                params: Vec::new(),
                                stmts: Vec::new(),
                                yields: Vec::new(),
                                local_scratches: Vec::new(),
                            },
                            joins: Vec::new(),
                        },
                    ),
                ],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        },
    );
    new_kv_stmts.push(new_span_for);

    if !row_epilogue.is_empty() {
        new_kv_stmts.push(wrap_stmts_in_q_tile_loop(
            row_epilogue,
            row_axis,
            tile_r,
            &m_pure,
            &promoted_tids,
            kv_scope,
            kv_domain,
            work_domains,
            id_gen,
        ));
    }

    kv_body.stmts = new_kv_stmts;
    true
}

fn coalesce_q_tiles_for_shared_kv_decode(
    tensors: &mut Vec<TensorDecl>,
    body: &mut Block,
    result: &RegionValue,
    work_domains: &mut Vec<WorkDomainRecord>,
    scratch_decl_scopes: &mut HashMap<TensorId, ControlScopeId>,
    sym_bounds: &crate::analysis::SymBoundsMap,
    id_gen: &mut IdGen,
) -> bool {
    let mut extent_ref_tensors = HashSet::new();
    for decl in tensors.iter() {
        for e in &decl.view.extents {
            collect_extent_referenced_tensors_in_sym(e, &mut extent_ref_tensors);
        }
        for s in &decl.view.strides {
            collect_extent_referenced_tensors_in_sym(s, &mut extent_ref_tensors);
        }
    }
    let mut result_tensors = HashSet::new();
    collect_tensors_in_region_value_all(result, &mut result_tensors);

    let mut changed = false;
    for idx in 0..body.stmts.len() {
        // Collect all tensors referenced outside `body.stmts[idx]`.
        let mut external_tensors = result_tensors.clone();
        for (j, (_, other)) in body.stmts.iter().enumerate() {
            if j != idx {
                collect_tensors_in_stmt_all(other, &mut external_tensors);
            }
        }
        if try_coalesce_q_tile_nest(
            &mut body.stmts[idx].1,
            tensors,
            &external_tensors,
            &extent_ref_tensors,
            work_domains,
            scratch_decl_scopes,
            sym_bounds,
            id_gen,
        ) {
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::{eval_program, InterpArg, InterpTensor, InterpValue};
    use crate::{
        AdmitContract, LoopProgram, PhysicalView, StorageAccess, StorageId, WorkDomainStatus,
    };
    use seismic_lang::registry::dense;

    fn make_dense_i32_tensor(id: TensorId, role: TensorRole, ext: SymExpr) -> TensorDecl {
        TensorDecl {
            id,
            role,
            view: PhysicalView {
                storage: StorageId(id.0),
                repr: dense(DType::I32),
                decoded_dtype: DType::I32,
                extents: vec![ext],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        }
    }

    fn wd(id: WorkDomainId, kind: WorkDomainKind) -> WorkDomainRecord {
        WorkDomainRecord {
            id,
            kind,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }
    }

    /// AS-64 witness 1: `if cond { S[i] = 7; if flag[i] { out[i] = S[i]; } }`
    /// must preserve `S[i] = 7` (because `S[i]` is still read inside the nested `If`)
    /// and evaluate `out[i] == 7`.
    #[test]
    fn as64_uniform_if_inversion_preserves_scratch_store_read_in_nested_if() {
        let t_flag = TensorId(0);
        let t_scratch = TensorId(1);
        let t_out = TensorId(2);
        let d_root = WorkDomainId(0);
        let d_then_par = WorkDomainId(1);
        let d_else_par = WorkDomainId(2);
        let s_root = ControlScopeId(0);
        let s_then = ControlScopeId(1);
        let s_else = ControlScopeId(2);
        let s_then_par = ControlScopeId(3);
        let s_else_par = ControlScopeId(4);
        let s_nested_then = ControlScopeId(5);
        let s_nested_else = ControlScopeId(6);
        let ax_then = AxisId(0);
        let ax_else = AxisId(1);

        let mut prog = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            params: vec![
                RegionParam::Scalar(ValId(0), DType::Bool),
                RegionParam::Tensor(t_flag),
            ],
            tensors: vec![
                make_dense_i32_tensor(t_flag, TensorRole::Input, SymExpr::Const(4)),
                make_dense_i32_tensor(t_scratch, TensorRole::Scratch, SymExpr::Const(4)),
                make_dense_i32_tensor(t_out, TensorRole::Output, SymExpr::Const(4)),
            ],
            work_domains: vec![
                wd(d_root, WorkDomainKind::StraightLine),
                wd(d_then_par, WorkDomainKind::Parallel),
                wd(d_else_par, WorkDomainKind::Parallel),
            ],
            use_edges: Vec::new(),
            body: Block {
                scope: s_root,
                domain: d_root,
                params: Vec::new(),
                stmts: vec![(
                    StmtId(0),
                    Stmt::If {
                        cond: PureExpr::Val(ValId(0)),
                        then_block: Block {
                            scope: s_then,
                            domain: d_root,
                            params: Vec::new(),
                            stmts: vec![(
                                StmtId(1),
                                Stmt::For {
                                    domain: d_then_par,
                                    axis: ax_then,
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(4),
                                    step: SymExpr::Const(1),
                                    parallel: true,
                                    carries: Vec::new(),
                                    body: Block {
                                        scope: s_then_par,
                                        domain: d_then_par,
                                        params: Vec::new(),
                                        stmts: vec![
                                            (
                                                StmtId(2),
                                                Stmt::Store {
                                                    scope: s_then_par,
                                                    tensor: t_scratch,
                                                    indices: vec![PureExpr::Axis(ax_then)],
                                                    value: PureExpr::Const(ReferenceScalar::I32(7)),
                                                },
                                            ),
                                            (
                                                StmtId(3),
                                                Stmt::Load {
                                                    scope: s_then_par,
                                                    dst: ValId(1),
                                                    tensor: t_flag,
                                                    indices: vec![PureExpr::Axis(ax_then)],
                                                    component: None,
                                                    dtype: DType::I32,
                                                },
                                            ),
                                            (
                                                StmtId(4),
                                                Stmt::Let {
                                                    dst: ValId(2),
                                                    dtype: DType::Bool,
                                                    expr: PureExpr::Binary {
                                                        op: PureBinaryOp::Ne,
                                                        lhs: Box::new(PureExpr::Val(ValId(1))),
                                                        rhs: Box::new(PureExpr::Const(
                                                            ReferenceScalar::I32(0),
                                                        )),
                                                        dtype: DType::Bool,
                                                    },
                                                },
                                            ),
                                            (
                                                StmtId(5),
                                                Stmt::If {
                                                    cond: PureExpr::Val(ValId(2)),
                                                    then_block: Block {
                                                        scope: s_nested_then,
                                                        domain: d_then_par,
                                                        params: Vec::new(),
                                                        stmts: vec![
                                                            (
                                                                StmtId(6),
                                                                Stmt::Load {
                                                                    scope: s_nested_then,
                                                                    dst: ValId(3),
                                                                    tensor: t_scratch,
                                                                    indices: vec![PureExpr::Axis(
                                                                        ax_then,
                                                                    )],
                                                                    component: None,
                                                                    dtype: DType::I32,
                                                                },
                                                            ),
                                                            (
                                                                StmtId(7),
                                                                Stmt::Store {
                                                                    scope: s_nested_then,
                                                                    tensor: t_out,
                                                                    indices: vec![PureExpr::Axis(
                                                                        ax_then,
                                                                    )],
                                                                    value: PureExpr::Val(ValId(3)),
                                                                },
                                                            ),
                                                        ],
                                                        yields: Vec::new(),
                                                        local_scratches: Vec::new(),
                                                    },
                                                    else_block: Block {
                                                        scope: s_nested_else,
                                                        domain: d_then_par,
                                                        params: Vec::new(),
                                                        stmts: Vec::new(),
                                                        yields: Vec::new(),
                                                        local_scratches: Vec::new(),
                                                    },
                                                    joins: Vec::new(),
                                                },
                                            ),
                                        ],
                                        yields: Vec::new(),
                                                        local_scratches: Vec::new(),
                                    },
                                },
                            )],
                            yields: Vec::new(),
                                                        local_scratches: Vec::new(),
                        },
                        else_block: Block {
                            scope: s_else,
                            domain: d_root,
                            params: Vec::new(),
                            stmts: vec![(
                                StmtId(8),
                                Stmt::For {
                                    domain: d_else_par,
                                    axis: ax_else,
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(4),
                                    step: SymExpr::Const(1),
                                    parallel: true,
                                    carries: Vec::new(),
                                    body: Block {
                                        scope: s_else_par,
                                        domain: d_else_par,
                                        params: Vec::new(),
                                        stmts: vec![(
                                            StmtId(9),
                                            Stmt::Store {
                                                scope: s_else_par,
                                                tensor: t_out,
                                                indices: vec![PureExpr::Axis(ax_else)],
                                                value: PureExpr::Const(ReferenceScalar::I32(0)),
                                            },
                                        )],
                                        yields: Vec::new(),
                                        local_scratches: Vec::new(),
                                    },
                                },
                            )],
                            yields: Vec::new(),
                                        local_scratches: Vec::new(),
                        },
                        joins: Vec::new(),
                    },
                )],
                yields: Vec::new(),
                                                        local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(t_out),
        };

        let mut scratch_decl_scopes: HashMap<TensorId, ControlScopeId> =
            [(t_scratch, s_root)].into_iter().collect();
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let inverted = invert_uniform_if_over_parallel_loops(
            &prog.tensors,
            &mut prog.body,
            &prog.result,
            &mut prog.work_domains,
            &mut scratch_decl_scopes,
            &mut id_gen,
        );
        assert!(inverted, "expected uniform If inversion to run");

        let flag_tensor = InterpTensor::from_i32(vec![4], &[1, 1, 1, 1]);
        let outcome = eval_program(
            &prog,
            &[
                InterpArg::Scalar(ReferenceScalar::Bool(true)),
                InterpArg::Tensor(flag_tensor),
            ],
        );
        match outcome.result {
            InterpValue::Tensor(t) => assert_eq!(
                t.data,
                vec![
                    ReferenceScalar::I32(7),
                    ReferenceScalar::I32(7),
                    ReferenceScalar::I32(7),
                    ReferenceScalar::I32(7),
                ],
                "AS-64: S[i] = 7 must be preserved when read inside nested If"
            ),
            other => panic!("expected Tensor result, got {other:?}"),
        }
    }

    /// AS-64 witness 2: do NOT invert a uniform `If` over a potentially zero-trip
    /// parallel loop when a branch contains a prologue `Stmt::Load` outside the loop.
    #[test]
    fn as64_uniform_if_inversion_rejects_prologue_load_over_symbolic_loop() {
        let t_in = TensorId(0);
        let t_out = TensorId(1);
        let sym_n = SymExpr::Param(ValId(1));
        let d_root = WorkDomainId(0);
        let d_then_par = WorkDomainId(1);
        let d_else_par = WorkDomainId(2);
        let s_root = ControlScopeId(0);
        let s_then = ControlScopeId(1);
        let s_else = ControlScopeId(2);
        let s_then_par = ControlScopeId(3);
        let s_else_par = ControlScopeId(4);

        let mut prog = LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            params: vec![
                RegionParam::Scalar(ValId(0), DType::Bool),
                RegionParam::Scalar(ValId(1), DType::U32),
                RegionParam::Tensor(t_in),
            ],
            tensors: vec![
                make_dense_i32_tensor(t_in, TensorRole::Input, SymExpr::Const(1)),
                make_dense_i32_tensor(t_out, TensorRole::Output, sym_n.clone()),
            ],
            work_domains: vec![
                wd(d_root, WorkDomainKind::StraightLine),
                wd(d_then_par, WorkDomainKind::Parallel),
                wd(d_else_par, WorkDomainKind::Parallel),
            ],
            use_edges: Vec::new(),
            body: Block {
                scope: s_root,
                domain: d_root,
                params: Vec::new(),
                stmts: vec![(
                    StmtId(0),
                    Stmt::If {
                        cond: PureExpr::Val(ValId(0)),
                        then_block: Block {
                            scope: s_then,
                            domain: d_root,
                            params: Vec::new(),
                            stmts: vec![
                                (
                                    StmtId(1),
                                    Stmt::Load {
                                        scope: s_then,
                                        dst: ValId(2),
                                        tensor: t_in,
                                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                        component: None,
                                        dtype: DType::I32,
                                    },
                                ),
                                (
                                    StmtId(2),
                                    Stmt::For {
                                        domain: d_then_par,
                                        axis: AxisId(0),
                                        start: SymExpr::Const(0),
                                        end: sym_n.clone(),
                                        step: SymExpr::Const(1),
                                        parallel: true,
                                        carries: Vec::new(),
                                        body: Block {
                                            scope: s_then_par,
                                            domain: d_then_par,
                                            params: Vec::new(),
                                            stmts: vec![(
                                                StmtId(3),
                                                Stmt::Store {
                                                    scope: s_then_par,
                                                    tensor: t_out,
                                                    indices: vec![PureExpr::Axis(AxisId(0))],
                                                    value: PureExpr::Val(ValId(2)),
                                                },
                                            )],
                                            yields: Vec::new(),
                                            local_scratches: Vec::new(),
                                        },
                                    },
                                ),
                            ],
                            yields: Vec::new(),
                                            local_scratches: Vec::new(),
                        },
                        else_block: Block {
                            scope: s_else,
                            domain: d_root,
                            params: Vec::new(),
                            stmts: vec![(
                                StmtId(4),
                                Stmt::For {
                                    domain: d_else_par,
                                    axis: AxisId(1),
                                    start: SymExpr::Const(0),
                                    end: sym_n,
                                    step: SymExpr::Const(1),
                                    parallel: true,
                                    carries: Vec::new(),
                                    body: Block {
                                        scope: s_else_par,
                                        domain: d_else_par,
                                        params: Vec::new(),
                                        stmts: vec![(
                                            StmtId(5),
                                            Stmt::Store {
                                                scope: s_else_par,
                                                tensor: t_out,
                                                indices: vec![PureExpr::Axis(AxisId(1))],
                                                value: PureExpr::Const(ReferenceScalar::I32(0)),
                                            },
                                        )],
                                        yields: Vec::new(),
                                        local_scratches: Vec::new(),
                                    },
                                },
                            )],
                            yields: Vec::new(),
                                        local_scratches: Vec::new(),
                        },
                        joins: Vec::new(),
                    },
                )],
                yields: Vec::new(),
                                            local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(t_out),
        };

        let mut scratch_decl_scopes = HashMap::new();
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let inverted = invert_uniform_if_over_parallel_loops(
            &prog.tensors,
            &mut prog.body,
            &prog.result,
            &mut prog.work_domains,
            &mut scratch_decl_scopes,
            &mut id_gen,
        );
        assert!(
            !inverted,
            "AS-64: must NOT invert uniform If with prologue load over potentially zero-trip loop"
        );
    }

    #[test]
    fn mvpwnk_1_argmax_fusion_seed_component_and_nested_mutation() {
        use crate::QuantizedComponent;

        let make_argmax_body = |n: i64,
                                f1_comp: Option<QuantizedComponent>,
                                f2_comp: Option<QuantizedComponent>,
                                nested_mutation: bool| {
            let t_x = TensorId(0);
            let t_best = TensorId(1);
            let t_idx = TensorId(2);
            let s0 = ControlScopeId(0);
            let d0 = WorkDomainId(0);
            let d1 = WorkDomainId(1);
            let d2 = WorkDomainId(2);
            let ax1 = AxisId(0);
            let ax2 = AxisId(1);

            let v_x0 = ValId(0);
            let v_best = ValId(1);
            let v_ld1 = ValId(2);
            let v_max = ValId(3);
            let v_found = ValId(4);
            let v_idx = ValId(5);
            let v_ld2 = ValId(6);
            let v_cond = ValId(7);
            let v_nf = ValId(8);
            let v_ni = ValId(9);

            let mut stmts = vec![(
                StmtId(0),
                Stmt::Load {
                    scope: s0,
                    dst: v_x0,
                    tensor: t_x,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    dtype: DType::F32,
                    component: f1_comp,
                },
            )];
            if nested_mutation {
                stmts.push((
                    StmtId(100),
                    Stmt::If {
                        cond: PureExpr::Const(ReferenceScalar::Bool(true)),
                        then_block: Block {
                            scope: ControlScopeId(10),
                            domain: d0,
                            params: vec![],
                            stmts: vec![(
                                StmtId(101),
                                Stmt::Store {
                                    scope: ControlScopeId(10),
                                    tensor: t_x,
                                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                    value: PureExpr::Const(ReferenceScalar::F32(
                                        99.0f32.to_bits(),
                                    )),
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                        else_block: Block {
                            scope: ControlScopeId(11),
                            domain: d0,
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                        joins: vec![],
                    },
                ));
            }
            // For #1: FirstElement max reduction over 1..n seeded with x[0].
            stmts.push((
                StmtId(1),
                Stmt::For {
                    domain: d1,
                    axis: ax1,
                    start: SymExpr::Const(1),
                    end: SymExpr::Const(n),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![(
                        v_best,
                        DType::F32,
                        PureExpr::Val(v_x0),
                        PureExpr::Val(v_max),
                    )],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: d1,
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(2),
                                Stmt::Load {
                                    scope: ControlScopeId(1),
                                    dst: v_ld1,
                                    tensor: t_x,
                                    indices: vec![PureExpr::Axis(ax1)],
                                    dtype: DType::F32,
                                    component: f1_comp,
                                },
                            ),
                            (
                                StmtId(3),
                                Stmt::Let {
                                    dst: v_max,
                                    dtype: DType::F32,
                                    expr: PureExpr::Binary {
                                        op: PureBinaryOp::Max,
                                        lhs: Box::new(PureExpr::Val(v_best)),
                                        rhs: Box::new(PureExpr::Val(v_ld1)),
                                        dtype: DType::F32,
                                    },
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            ));
            // For #2: FirstMatch(x[k] == best) over 0..n.
            stmts.push((
                StmtId(4),
                Stmt::For {
                    domain: d2,
                    axis: ax2,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(n),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![
                        (
                            v_found,
                            DType::I32,
                            PureExpr::Const(ReferenceScalar::I32(0)),
                            PureExpr::Val(v_nf),
                        ),
                        (
                            v_idx,
                            DType::I32,
                            PureExpr::Const(ReferenceScalar::I32(0)),
                            PureExpr::Val(v_ni),
                        ),
                    ],
                    body: Block {
                        scope: ControlScopeId(2),
                        domain: d2,
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(5),
                                Stmt::Load {
                                    scope: ControlScopeId(2),
                                    dst: v_ld2,
                                    tensor: t_x,
                                    indices: vec![PureExpr::Axis(ax2)],
                                    dtype: DType::F32,
                                    component: f2_comp,
                                },
                            ),
                            (
                                StmtId(6),
                                Stmt::Let {
                                    dst: v_cond,
                                    dtype: DType::Bool,
                                    expr: PureExpr::Binary {
                                        op: PureBinaryOp::LogicalAnd,
                                        lhs: Box::new(PureExpr::Binary {
                                            op: PureBinaryOp::Eq,
                                            lhs: Box::new(PureExpr::Val(v_found)),
                                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                                            dtype: DType::Bool,
                                        }),
                                        rhs: Box::new(PureExpr::Binary {
                                            op: PureBinaryOp::Eq,
                                            lhs: Box::new(PureExpr::Val(v_ld2)),
                                            rhs: Box::new(PureExpr::Val(v_best)),
                                            dtype: DType::Bool,
                                        }),
                                        dtype: DType::Bool,
                                    },
                                },
                            ),
                            (
                                StmtId(7),
                                Stmt::If {
                                    cond: PureExpr::Val(v_cond),
                                    then_block: Block {
                                        scope: ControlScopeId(3),
                                        domain: d2,
                                        params: vec![],
                                        stmts: vec![],
                                        yields: vec![],
                                        local_scratches: vec![],
                                    },
                                    else_block: Block {
                                        scope: ControlScopeId(4),
                                        domain: d2,
                                        params: vec![],
                                        stmts: vec![],
                                        yields: vec![],
                                        local_scratches: vec![],
                                    },
                                    joins: vec![
                                        (
                                            RegionParam::Scalar(v_nf, DType::I32),
                                            RegionValue::Scalar(
                                                PureExpr::Const(ReferenceScalar::I32(1)),
                                                DType::I32,
                                            ),
                                            RegionValue::Scalar(PureExpr::Val(v_found), DType::I32),
                                        ),
                                        (
                                            RegionParam::Scalar(v_ni, DType::I32),
                                            RegionValue::Scalar(
                                                PureExpr::Cast {
                                                    arg: Box::new(PureExpr::Axis(ax2)),
                                                    from: DType::U32,
                                                    to: DType::I32,
                                                },
                                                DType::I32,
                                            ),
                                            RegionValue::Scalar(PureExpr::Val(v_idx), DType::I32),
                                        ),
                                    ],
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            ));
            stmts.push((
                StmtId(8),
                Stmt::Store {
                    scope: s0,
                    tensor: t_best,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    value: PureExpr::Val(v_best),
                },
            ));
            stmts.push((
                StmtId(9),
                Stmt::Store {
                    scope: s0,
                    tensor: t_idx,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                    value: PureExpr::Val(v_idx),
                },
            ));

            let body = Block {
                scope: s0,
                domain: d0,
                params: vec![],
                stmts,
                yields: vec![],
                local_scratches: vec![],
            };
            let work_domains = vec![
                wd(d0, WorkDomainKind::StraightLine),
                wd(d1, WorkDomainKind::StraightLine),
                wd(d2, WorkDomainKind::StraightLine),
            ];
            (body, RegionValue::Tensor(t_best), work_domains, v_best)
        };

        // 1. FirstElement with N == 1: must preserve `x[0]` (`NaN`) via Select(N == 1, x[0], loop_best).
        {
            let (mut body, result, mut wds, v_best) = make_argmax_body(1, None, None, false);
            let mut id_gen = IdGen::from_program(&body, &[], &wds);
            let fused = fuse_max_and_first_match_to_argmax(&mut body, &result, &mut wds, &mut id_gen);
            assert!(fused, "FirstElement argmax with N == 1 should fuse cleanly");
            let has_len1_select = body.stmts.iter().any(|(_, s)| {
                matches!(
                    s,
                    Stmt::Let {
                        dst,
                        expr: PureExpr::Select { .. },
                        ..
                    } if *dst == v_best
                )
            });
            assert!(
                has_len1_select,
                "mvpwnk #1: FirstElement fusion must preserve x[0] (NaN) when N == 1"
            );
        }

        // 2. Quantized component mismatch: must NOT fuse.
        {
            let (mut body, result, mut wds, _) =
                make_argmax_body(8, Some(QuantizedComponent::Scale), None, false);
            let mut id_gen = IdGen::from_program(&body, &[], &wds);
            let fused = fuse_max_and_first_match_to_argmax(&mut body, &result, &mut wds, &mut id_gen);
            assert!(
                !fused,
                "mvpwnk #1: argmax fusion must not drop Stmt::Load component"
            );
        }

        // 3. Nested mutation between x[0] load and For #1: must NOT fuse.
        {
            let (mut body, result, mut wds, _) = make_argmax_body(8, None, None, true);
            let mut id_gen = IdGen::from_program(&body, &[], &wds);
            let fused = fuse_max_and_first_match_to_argmax(&mut body, &result, &mut wds, &mut id_gen);
            assert!(
                !fused,
                "mvpwnk #1: argmax fusion must invalidate outer_loads across nested Stmt::If store"
            );
        }
    }

    #[test]
    fn branch_inversion_transfers_local_scratches_and_preserves_lexical_scope() {
        let f32_repr = registry::dense(DType::F32);
        let out_tid = TensorId(0);
        let branch_scratch = TensorId(1);
        let iter_scratch = TensorId(2);
        let make_decl = |id: TensorId, storage: u32, role: TensorRole| TensorDecl {
            id,
            view: PhysicalView {
                storage: StorageId(storage),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role,
        };
        let tensors = vec![
            make_decl(out_tid, 10, TensorRole::Output),
            make_decl(branch_scratch, 20, TensorRole::Scratch),
            make_decl(iter_scratch, 30, TensorRole::Scratch),
        ];

        let d0 = WorkDomainId(0);
        let d_then = WorkDomainId(1);
        let d_else = WorkDomainId(2);
        let work_domains = vec![
            WorkDomainRecord {
                id: d0,
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: d_then,
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: d_else,
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ];

        let body = Block {
            scope: ControlScopeId(0),
            domain: d0,
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::If {
                    cond: PureExpr::Val(ValId(0)),
                    then_block: Block {
                        scope: ControlScopeId(1),
                        domain: d0,
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::For {
                                domain: d_then,
                                axis: AxisId(0),
                                start: SymExpr::Const(0),
                                end: SymExpr::Const(4),
                                step: SymExpr::Const(1),
                                parallel: true,
                                carries: vec![],
                                body: Block {
                                    scope: ControlScopeId(2),
                                    domain: d_then,
                                    params: vec![],
                                    stmts: vec![(
                                        StmtId(2),
                                        Stmt::Store {
                                            scope: ControlScopeId(2),
                                            tensor: out_tid,
                                            indices: vec![PureExpr::Axis(AxisId(0))],
                                            value: PureExpr::Const(ReferenceScalar::F32(
                                                1.0f32.to_bits(),
                                            )),
                                        },
                                    )],
                                    yields: vec![],
                                    local_scratches: vec![iter_scratch],
                                },
                            },
                        )],
                        yields: vec![],
                        local_scratches: vec![branch_scratch],
                    },
                    else_block: Block {
                        scope: ControlScopeId(3),
                        domain: d0,
                        params: vec![],
                        stmts: vec![(
                            StmtId(3),
                            Stmt::For {
                                domain: d_else,
                                axis: AxisId(1),
                                start: SymExpr::Const(0),
                                end: SymExpr::Const(4),
                                step: SymExpr::Const(1),
                                parallel: true,
                                carries: vec![],
                                body: Block {
                                    scope: ControlScopeId(4),
                                    domain: d_else,
                                    params: vec![],
                                    stmts: vec![(
                                        StmtId(4),
                                        Stmt::Store {
                                            scope: ControlScopeId(4),
                                            tensor: out_tid,
                                            indices: vec![PureExpr::Axis(AxisId(1))],
                                            value: PureExpr::Const(ReferenceScalar::F32(
                                                2.0f32.to_bits(),
                                            )),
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
                    joins: vec![],
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };

        let mut prog = crate::LoopProgram {
            source_hash: 0,
            params: vec![
                RegionParam::Scalar(ValId(0), DType::Bool),
                RegionParam::Tensor(out_tid),
            ],
            tensors,
            body,
            result: RegionValue::Tensor(out_tid),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains,
        };
        let mut scratch_decl_scopes = HashMap::from([
            (branch_scratch, ControlScopeId(1)),
            (iter_scratch, ControlScopeId(2)),
        ]);
        let mut id_gen = IdGen::from_program(&prog.body, &prog.params, &prog.work_domains);
        let changed = invert_uniform_if_over_parallel_loops(
            &prog.tensors,
            &mut prog.body,
            &prog.result,
            &mut prog.work_domains,
            &mut scratch_decl_scopes,
            &mut id_gen,
        );
        assert!(changed, "uniform if over parallel loops should invert");

        let analysis = crate::ProgramAnalysis::new(&prog);
        assert_eq!(
            analysis.scratch_decl_scope(branch_scratch),
            Some(prog.body.scope),
            "branch-level scratch must transfer to enclosing parent Block::local_scratches"
        );
        assert_eq!(
            scratch_decl_scopes.get(&branch_scratch).copied(),
            Some(prog.body.scope)
        );

        let Stmt::For {
            body: ref outer_par_body,
            ..
        } = prog.body.stmts[0].1
        else {
            panic!("expected inverted outer parallel For");
        };
        let Stmt::If {
            then_block: ref new_then,
            ..
        } = outer_par_body.stmts[0].1
        else {
            panic!("expected inner If after inversion");
        };
        assert_eq!(
            analysis.scratch_decl_scope(iter_scratch),
            Some(new_then.scope),
            "per-iteration branch scratch must transfer to inverted inner then_block::local_scratches"
        );
        assert_eq!(
            scratch_decl_scopes.get(&iter_scratch).copied(),
            Some(new_then.scope)
        );
    }

    #[test]
    fn range_facts_does_not_strip_wrapping_u32_to_i32_cast() {
        // Counterexample: S = 2, V = u32::MAX, check(u32(S) <= V), i in 0..S.
        // At runtime i32(V) == -1 so `i < i32(V)` is FALSE on both iterations (0 < -1, 1 < -1).
        // `RangeFacts` must NOT strip the wrapping `u32 -> i32` cast and prove `i < i32(V)` true,
        // while the value-preserving unsigned comparison `u32(i) < V` IS provably true.
        let s_tid = TensorId(0);
        let v_val = ValId(0);
        let i_ax = AxisId(0);
        let tensors = vec![TensorDecl {
            id: s_tid,
            role: TensorRole::Input,
            view: PhysicalView {
                storage: StorageId(0),
                repr: registry::dense(DType::F32),
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(2)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        }];

        let mut facts = RangeFacts::default();
        let check_u32_s_le_v = PureExpr::Binary {
            op: PureBinaryOp::Le,
            lhs: Box::new(PureExpr::Cast {
                arg: Box::new(PureExpr::Extent {
                    tensor: s_tid,
                    axis: 0,
                }),
                from: DType::I32,
                to: DType::U32,
            }),
            rhs: Box::new(PureExpr::Val(v_val)),
            dtype: DType::Bool,
        };
        facts.record_check(&check_u32_s_le_v, &tensors);
        facts.record_for_axis(
            i_ax,
            &SymExpr::Const(0),
            &SymExpr::Extent {
                tensor: s_tid,
                axis: 0,
            },
            &SymExpr::Const(1),
            &tensors,
        );

        let wrapped_cmp = PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Axis(i_ax)),
            rhs: Box::new(PureExpr::Cast {
                arg: Box::new(PureExpr::Val(v_val)),
                from: DType::U32,
                to: DType::I32,
            }),
            dtype: DType::Bool,
        };
        assert_eq!(
            facts.eval_bool(&wrapped_cmp, &tensors),
            None,
            "wrapping u32->i32 cast must not be erased when proving i < i32(V)"
        );

        let unsigned_cmp = PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Cast {
                arg: Box::new(PureExpr::Axis(i_ax)),
                from: DType::I32,
                to: DType::U32,
            }),
            rhs: Box::new(PureExpr::Val(v_val)),
            dtype: DType::Bool,
        };
        assert_eq!(
            facts.eval_bool(&unsigned_cmp, &tensors),
            Some(true),
            "value-preserving non-negative i32->u32 cast should still prove u32(i) < V"
        );
    }
}

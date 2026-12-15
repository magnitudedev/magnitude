//! Inner-axis invariant reduction hoisting pass for `Statement::ParFor`.
//!
//! When a multi-axis parallel loop `par for (row, col) in (0..M, 0..H) { ... }`
//! computes a scalar `Statement::Reduce` (and any pure / read-only scalar expressions
//! or `Load`s / `If`s depending only on outer axes `row`, never on the innermost
//! axis `col`, with zero writes or side effects), hoisting that invariant slice
//! out of `col` transforms:
//!
//! ```text
//! par for (row, col) in (0..M, 0..H) {
//!     let r = residual[out_rows[row], col];       // col-dependent
//!     let sq = reduce(Sum) for k in 0..H { ... }; // col-invariant!
//!     let inv = rsqrt(sq / f32(H) + eps);         // col-invariant!
//!     x[row, col] = A(r * inv * f32(norm[col]));  // col-dependent store
//! }
//! ```
//!
//! into two sibling parallel nests communicating through a 1D `[M]` scratch
//! buffer (`inv_buf`):
//!
//! ```text
//! par for row in 0..M {
//!     let sq = reduce(Sum) for k in 0..H { ... };
//!     inv_buf[row] = rsqrt(sq / f32(H) + eps);
//! }
//! par for (row, col) in (0..M, 0..H) {
//!     let inv = inv_buf[row];
//!     let r = residual[out_rows[row], col];
//!     x[row, col] = A(r * inv * f32(norm[col]));
//! }
//! ```
//!
//! This reduces `O(M · H²)` redundant per-thread reductions to `O(M · H)` and
//! routes the hoisted 1D reduction directly into `ScheduledNodeKind::PartitionedReduce`
//! (under `Standard`) fused with the cooperative 2D `ParFor(row, col)` consumer
//! via `is_row_coop_pair` in `seismic-schedule`, or once-per-row ordered sum
//! (under `Exact`), with zero cross-stage `Lane` SSA escapes.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{TractableLayout, WriteGranularity};

use crate::analysis::{walk_pure_expr, IrVisitor, RangeEnv};
use crate::compute::symbolic::try_pure_lt;
use crate::compute::to_loop_ir::iter_domain_independent_of_axes_and_vals;
use crate::compute::{
    CertifiedLaw, Computation, ComputationBlock, IterationDomain, PruneCert, RecurrenceLaw,
    ReduceOutput, Statement, ViewDecl,
};
use crate::{
    AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue,
    StmtId, StorageAccess, StorageId, SymExpr, TensorId, TensorRole, ValId, WorkDomainId,
    WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};

/// Direct provenance recorded by [`hoist_invariant_par_for_program_with_provenance`]
/// for each hoisted `Statement::ParFor`.
#[derive(Debug, Clone)]
pub struct HoistedParForProvenance {
    /// Original `Statement::ParFor` statement ID.
    pub orig_par_sid: StmtId,
    /// All statement IDs belonging to Stage 0 (hoisted outer loop and optional guard).
    pub stage0_stmt_ids: HashSet<StmtId>,
    /// All statement IDs belonging to Stage 1 (remaining inner loop).
    pub stage1_stmt_ids: HashSet<StmtId>,
    /// Exact `ValId -> scratch TensorId` values materialized across the Stage 0 -> Stage 1
    /// boundary (including original pre-split `ValId`s when an `If` was split).
    pub materialized_vals: HashMap<ValId, TensorId>,
    /// `true` iff Stage 0 was wrapped in an `If(inner_start < inner_end)` zero-trip guard.
    pub guarded: bool,
}

/// Hoist inner-axis-invariant scalar reductions (and pure/read-only expressions
/// supporting or derived from them) out of multi-axis `Statement::ParFor` nests.
///
/// Returns `Cow::Borrowed(program)` when no `ParFor` in `program` qualifies.
pub fn hoist_invariant_par_for_program(program: &Computation) -> Cow<'_, Computation> {
    hoist_invariant_par_for_program_with_provenance(program).0
}

/// Hoist inner-axis-invariant scalar reductions out of multi-axis `Statement::ParFor`
/// nests and return exact per-hoist provenance (`ValId -> scratch TensorId`,
/// Stage 0 / Stage 1 statement IDs, and whether Stage 0 is zero-trip guarded).
pub fn hoist_invariant_par_for_program_with_provenance(
    program: &Computation,
) -> (Cow<'_, Computation>, Vec<HoistedParForProvenance>) {
    if !block_contains_multi_axis_par_for(&program.body) {
        return (Cow::Borrowed(program), Vec::new());
    }

    let storage_by_tensor: HashMap<TensorId, StorageId> = program
        .views
        .iter()
        .map(|v| match v {
            ViewDecl::Physical { id, view, .. } => (*id, view.storage),
        })
        .collect();
    let physical_views: HashMap<TensorId, &PhysicalView> = program
        .views
        .iter()
        .map(|v| match v {
            ViewDecl::Physical { id, view, .. } => (*id, view),
        })
        .collect();
    let mut domain_observable: HashMap<WorkDomainId, bool> = program
        .work_domains
        .iter()
        .map(|wd| (wd.id, wd.has_observable_side_effect))
        .collect();

    let mut cloned = program.clone();
    let mut alloc = IdAllocator::from_program(&cloned);
    let mut new_views: Vec<ViewDecl> = Vec::new();
    let mut new_domains: Vec<WorkDomainRecord> = Vec::new();
    let mut exact_inline_reduce_domains: HashSet<WorkDomainId> = HashSet::new();
    let mut provenance: Vec<HoistedParForProvenance> = Vec::new();
    let whole_exact = cloned.precision.is_exact() || cloned.exact_floors.whole_entry;

    let changed = hoist_block(
        &mut cloned.body,
        &storage_by_tensor,
        &physical_views,
        &mut domain_observable,
        whole_exact,
        &mut alloc,
        &mut new_views,
        &mut new_domains,
        &mut exact_inline_reduce_domains,
        &mut provenance,
    );
    if !changed {
        return (Cow::Borrowed(program), Vec::new());
    }
    cloned.views.extend(new_views);
    cloned.work_domains.extend(new_domains);
    if !exact_inline_reduce_domains.is_empty() {
        for wd in &mut cloned.work_domains {
            if exact_inline_reduce_domains.contains(&wd.id) {
                wd.kind = WorkDomainKind::ControlLoop;
            }
        }
    }
    (Cow::Owned(cloned), provenance)
}

// ---------------------------------------------------------------------------
// Fresh ID allocator (strictly above all existing IDs in `Computation`)
// ---------------------------------------------------------------------------

struct IdAllocator {
    next_stmt: u32,
    next_domain: u32,
    next_scope: u32,
    next_val: u32,
    next_tensor: u32,
    next_storage: u32,
    // Reuse the definition scan for the types of SSA values referenced by loop bounds.
    val_dtypes: HashMap<ValId, DType>,
}

impl IdAllocator {
    fn from_program(prog: &Computation) -> Self {
        let mut alloc = Self {
            next_stmt: 1,
            next_domain: 1,
            next_scope: 1,
            next_val: 1,
            next_tensor: 1,
            next_storage: 1,
            val_dtypes: HashMap::new(),
        };
        for v in &prog.views {
            let ViewDecl::Physical { id, view, .. } = v;
            alloc.bump_tensor(*id);
            alloc.bump_storage(view.storage);
        }
        for wd in &prog.work_domains {
            alloc.bump_domain(wd.id);
        }
        for p in &prog.params {
            match *p {
                RegionParam::Scalar(v, dt) => alloc.bump_val(v, dt),
                RegionParam::Tensor(t) => alloc.bump_tensor(t),
            }
        }
        alloc.scan_block(&prog.body);
        alloc
    }

    fn bump_stmt(&mut self, id: StmtId) {
        self.next_stmt = self.next_stmt.max(id.0.saturating_add(1));
    }

    fn bump_domain(&mut self, id: WorkDomainId) {
        self.next_domain = self.next_domain.max(id.0.saturating_add(1));
    }

    fn bump_scope(&mut self, id: ControlScopeId) {
        self.next_scope = self.next_scope.max(id.0.saturating_add(1));
    }

    fn bump_val(&mut self, id: ValId, dtype: DType) {
        self.val_dtypes.insert(id, dtype);
        self.next_val = self.next_val.max(id.0.saturating_add(1));
    }

    fn bump_tensor(&mut self, id: TensorId) {
        self.next_tensor = self.next_tensor.max(id.0.saturating_add(1));
    }

    fn bump_storage(&mut self, id: StorageId) {
        self.next_storage = self.next_storage.max(id.0.saturating_add(1));
    }

    fn fresh_stmt(&mut self) -> StmtId {
        let id = StmtId(self.next_stmt);
        self.next_stmt += 1;
        id
    }

    fn fresh_domain(&mut self) -> WorkDomainId {
        let id = WorkDomainId(self.next_domain);
        self.next_domain += 1;
        id
    }

    fn fresh_scope(&mut self) -> ControlScopeId {
        let id = ControlScopeId(self.next_scope);
        self.next_scope += 1;
        id
    }

    fn fresh_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    fn fresh_tensor(&mut self) -> TensorId {
        let id = TensorId(self.next_tensor);
        self.next_tensor += 1;
        id
    }

    fn fresh_storage(&mut self) -> StorageId {
        let id = StorageId(self.next_storage);
        self.next_storage += 1;
        id
    }

    fn scan_block(&mut self, block: &ComputationBlock) {
        self.bump_scope(block.scope);
        self.bump_domain(block.domain);
        for &t in &block.local_scratches {
            self.bump_tensor(t);
        }
        for p in &block.params {
            match *p {
                RegionParam::Scalar(v, dt) => self.bump_val(v, dt),
                RegionParam::Tensor(t) => self.bump_tensor(t),
            }
        }
        for (sid, stmt) in &block.stmts {
            self.bump_stmt(*sid);
            self.scan_stmt(stmt);
        }
    }

    fn scan_stmt(&mut self, stmt: &Statement) {
        match stmt {
            Statement::Let { dst, dtype, .. } | Statement::DivRem { dst, dtype, .. } => {
                self.bump_val(*dst, *dtype);
            }
            Statement::Load {
                scope, dst, dtype, ..
            } => {
                self.bump_scope(*scope);
                self.bump_val(*dst, *dtype);
            }
            Statement::Store { scope, .. } | Statement::Repack { scope, .. } => self.bump_scope(*scope),
            Statement::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                self.scan_block(then_block);
                self.scan_block(else_block);
                for (rp, _, _) in joins {
                    if let RegionParam::Scalar(v, dt) = *rp {
                        self.bump_val(v, dt);
                    }
                }
            }
            Statement::While {
                domain,
                cond_block,
                carries,
                body,
                ..
            } => {
                self.bump_domain(*domain);
                self.scan_block(cond_block);
                for (v, dt, ..) in carries {
                    self.bump_val(*v, *dt);
                }
                self.scan_block(body);
            }
            Statement::ParFor { domain, axes, body }
            | Statement::SeqFor { domain, axes, body } => {
                self.bump_domain(*domain);
                for a in axes {
                    self.scan_iter_domain(a);
                }
                self.scan_block(body);
            }
            Statement::ReduceByIndex {
                domain,
                iter_domain,
                body,
                ..
            } => {
                self.bump_domain(*domain);
                self.scan_iter_domain(iter_domain);
                self.scan_block(body);
            }
            Statement::Contract(spec) => {
                self.bump_domain(spec.domain);
                for (v, dt) in &spec.outputs {
                    self.bump_val(*v, *dt);
                }
                if let Some(ep) = &spec.epilogue {
                    self.bump_val(ep.accum_val, spec.accum_dtype);
                    self.scan_block(&ep.body);
                }
            }
            Statement::Reduce {
                domain,
                iter_domain,
                pre_prune_body,
                element_body,
                outputs,
                ..
            } => {
                self.bump_domain(*domain);
                self.scan_iter_domain(iter_domain);
                if let Some(pre) = pre_prune_body {
                    self.scan_block(pre);
                }
                self.scan_block(element_body);
                for o in outputs {
                    if let ReduceOutput::Scalar { dst, dtype } = *o {
                        self.bump_val(dst, dtype);
                    }
                }
            }
            Statement::Scan {
                domain,
                iter_domain,
                law,
                state_out,
                ..
            } => {
                self.bump_domain(*domain);
                self.scan_iter_domain(iter_domain);
                for rp in state_out {
                    if let RegionParam::Scalar(v, dt) = *rp {
                        self.bump_val(v, dt);
                    }
                }
                match law {
                    RecurrenceLaw::OrderedStep { step_body, .. } => {
                        self.scan_block(step_body);
                    }
                    RecurrenceLaw::Rank1Affine { .. } | RecurrenceLaw::DiagonalAffine { .. } => {}
                }
            }
            Statement::RingAwait {
                scope,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                self.bump_scope(*scope);
                self.scan_block(&ready_arm.body);
                self.scan_block(&timed_out_arm.body);
                self.scan_block(&cancelled_arm.body);
                for (rp, _, _, _) in joins {
                    if let RegionParam::Scalar(v, dt) = *rp {
                        self.bump_val(v, dt);
                    }
                }
            }
            Statement::RingStream {
                domain,
                scope,
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                self.bump_domain(*domain);
                self.bump_scope(*scope);
                self.scan_block(item_body);
                self.scan_block(&ready_arm.body);
                self.scan_block(&timed_out_arm.body);
                self.scan_block(&cancelled_arm.body);
                for (rp, _, _, _) in joins {
                    if let RegionParam::Scalar(v, dt) = *rp {
                        self.bump_val(v, dt);
                    }
                }
            }
            Statement::RingPeek {
                scope, status_out, ..
            } => {
                self.bump_scope(*scope);
                self.bump_val(*status_out, DType::U64);
            }
            Statement::Publish { scope, .. }
            | Statement::Collective { scope, .. }
            | Statement::RingSignal { scope, .. }
            | Statement::RingRetire { scope, .. }
            | Statement::RingDrain { scope, .. } => self.bump_scope(*scope),
            Statement::Check { .. } | Statement::Return { .. } => {}
        }
    }

    fn scan_iter_domain(&mut self, dom: &IterationDomain) {
        if let IterationDomain::Chained {
            source_tag_val,
            segments,
            ..
        } = dom
        {
            self.bump_val(*source_tag_val, IterationDomain::SOURCE_TAG_DTYPE);
            for s in segments {
                self.scan_iter_domain(s);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast structural check (only skips cloning when there is no multi-axis ParFor)
// ---------------------------------------------------------------------------

fn block_contains_multi_axis_par_for(block: &ComputationBlock) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::ParFor { axes, body, .. } => {
                if axes.len() >= 2 || block_contains_multi_axis_par_for(body) {
                    return true;
                }
            }
            Statement::SeqFor { body, .. } | Statement::ReduceByIndex { body, .. } => {
                if block_contains_multi_axis_par_for(body) {
                    return true;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if block_contains_multi_axis_par_for(then_block)
                    || block_contains_multi_axis_par_for(else_block)
                {
                    return true;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if block_contains_multi_axis_par_for(cond_block)
                    || block_contains_multi_axis_par_for(body)
                {
                    return true;
                }
            }
            Statement::RingAwait {
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                if block_contains_multi_axis_par_for(&ready_arm.body)
                    || block_contains_multi_axis_par_for(&timed_out_arm.body)
                    || block_contains_multi_axis_par_for(&cancelled_arm.body)
                {
                    return true;
                }
            }
            Statement::RingStream {
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                if block_contains_multi_axis_par_for(item_body)
                    || block_contains_multi_axis_par_for(&ready_arm.body)
                    || block_contains_multi_axis_par_for(&timed_out_arm.body)
                    || block_contains_multi_axis_par_for(&cancelled_arm.body)
                {
                    return true;
                }
            }
            Statement::Contract(spec) => {
                if spec
                    .epilogue
                    .as_ref()
                    .is_some_and(|ep| block_contains_multi_axis_par_for(&ep.body))
                {
                    return true;
                }
            }
            Statement::Reduce {
                pre_prune_body,
                element_body,
                ..
            } => {
                if pre_prune_body
                    .as_ref()
                    .is_some_and(block_contains_multi_axis_par_for)
                    || block_contains_multi_axis_par_for(element_body)
                {
                    return true;
                }
            }
            Statement::Scan { law, .. } => match law {
                RecurrenceLaw::OrderedStep { step_body, .. } => {
                    if block_contains_multi_axis_par_for(step_body) {
                        return true;
                    }
                }
                RecurrenceLaw::Rank1Affine { .. } | RecurrenceLaw::DiagonalAffine { .. } => {}
            },
            Statement::Let { .. }
            | Statement::DivRem { .. }
            | Statement::Load { .. }
            | Statement::Store { .. }
            | Statement::Repack { .. }
            | Statement::Check { .. }
            | Statement::Return { .. }
            | Statement::Publish { .. }
            | Statement::Collective { .. }
            | Statement::RingSignal { .. }
            | Statement::RingPeek { .. }
            | Statement::RingRetire { .. }
            | Statement::RingDrain { .. } => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Recursive block transformation (single unified eligibility + rewrite pass)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn hoist_block(
    block: &mut ComputationBlock,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
    physical_views: &HashMap<TensorId, &PhysicalView>,
    domain_observable: &mut HashMap<WorkDomainId, bool>,
    whole_exact: bool,
    alloc: &mut IdAllocator,
    new_views: &mut Vec<ViewDecl>,
    new_domains: &mut Vec<WorkDomainRecord>,
    exact_inline_reduce_domains: &mut HashSet<WorkDomainId>,
    provenance: &mut Vec<HoistedParForProvenance>,
) -> bool {
    let mut changed = false;
    let old_stmts = std::mem::take(&mut block.stmts);
    let mut out_stmts: Vec<(StmtId, Statement)> = Vec::with_capacity(old_stmts.len());

    for (sid, mut stmt) in old_stmts {
        // First recurse into child blocks.
        match &mut stmt {
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => {
                changed |= hoist_block(
                    body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                changed |= hoist_block(
                    then_block,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
                changed |= hoist_block(
                    else_block,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
            }
            Statement::While {
                cond_block, body, ..
            } => {
                changed |= hoist_block(
                    cond_block,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
                changed |= hoist_block(
                    body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
            }
            Statement::Contract(spec) => {
                if let Some(ep) = &mut spec.epilogue {
                    changed |= hoist_block(
                        &mut ep.body,
                        storage_by_tensor,
                        physical_views,
                        domain_observable,
                        whole_exact,
                        alloc,
                        new_views,
                        new_domains,
                        exact_inline_reduce_domains,
                        provenance,
                    );
                }
            }
            Statement::Reduce {
                pre_prune_body,
                element_body,
                ..
            } => {
                if let Some(pre) = pre_prune_body {
                    changed |= hoist_block(
                        pre,
                        storage_by_tensor,
                        physical_views,
                        domain_observable,
                        whole_exact,
                        alloc,
                        new_views,
                        new_domains,
                        exact_inline_reduce_domains,
                        provenance,
                    );
                }
                changed |= hoist_block(
                    element_body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
            }
            Statement::Scan { law, .. } => match law {
                RecurrenceLaw::OrderedStep { step_body, .. } => {
                    changed |= hoist_block(
                        step_body,
                        storage_by_tensor,
                        physical_views,
                        domain_observable,
                        whole_exact,
                        alloc,
                        new_views,
                        new_domains,
                        exact_inline_reduce_domains,
                        provenance,
                    );
                }
                RecurrenceLaw::Rank1Affine { .. } | RecurrenceLaw::DiagonalAffine { .. } => {}
            },
            Statement::RingAwait {
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                changed |= hoist_block(
                    &mut ready_arm.body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
                changed |= hoist_block(
                    &mut timed_out_arm.body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
                changed |= hoist_block(
                    &mut cancelled_arm.body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
            }
            Statement::RingStream {
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                changed |= hoist_block(
                    item_body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
                changed |= hoist_block(
                    &mut ready_arm.body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
                changed |= hoist_block(
                    &mut timed_out_arm.body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
                changed |= hoist_block(
                    &mut cancelled_arm.body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                    provenance,
                );
            }
            Statement::Let { .. }
            | Statement::DivRem { .. }
            | Statement::Load { .. }
            | Statement::Store { .. }
            | Statement::Repack { .. }
            | Statement::Check { .. }
            | Statement::Return { .. }
            | Statement::Publish { .. }
            | Statement::Collective { .. }
            | Statement::RingSignal { .. }
            | Statement::RingPeek { .. }
            | Statement::RingRetire { .. }
            | Statement::RingDrain { .. } => {}
        }

        // Now attempt inner-axis invariant reduction hoisting on `Statement::ParFor`.
        if let Statement::ParFor { domain, axes, body } = &stmt {
            if axes.len() >= 2 {
                if let Some((stage0, stage1, prov)) = try_hoist_par_for(
                    sid,
                    *domain,
                    axes,
                    body,
                    storage_by_tensor,
                    physical_views,
                    domain_observable,
                    whole_exact,
                    alloc,
                    new_views,
                    new_domains,
                    exact_inline_reduce_domains,
                ) {
                    changed = true;
                    provenance.push(prov);
                    out_stmts.push(stage0);
                    out_stmts.push(stage1);
                    continue;
                }
            }
        }

        out_stmts.push((sid, stmt));
    }

    block.stmts = out_stmts;
    changed
}

// ---------------------------------------------------------------------------
// Core `ParFor` inner-axis invariant reduction hoisting
// ---------------------------------------------------------------------------

struct PartitionResult {
    hoisted: Vec<(StmtId, Statement)>,
    inner: Vec<(StmtId, Statement)>,
    hoisted_has_reduce: bool,
}

#[allow(clippy::too_many_arguments)]
fn try_hoist_par_for(
    orig_sid: StmtId,
    outer_domain: WorkDomainId,
    axes: &[IterationDomain],
    body: &ComputationBlock,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
    physical_views: &HashMap<TensorId, &PhysicalView>,
    domain_observable: &mut HashMap<WorkDomainId, bool>,
    whole_exact: bool,
    alloc: &mut IdAllocator,
    new_views: &mut Vec<ViewDecl>,
    new_domains: &mut Vec<WorkDomainRecord>,
    exact_inline_reduce_domains: &mut HashSet<WorkDomainId>,
) -> Option<((StmtId, Statement), (StmtId, Statement), HoistedParForProvenance)> {
    if axes.len() < 2 {
        return None;
    }
    let (inner_dom, outer_axes) = axes.split_last()?;
    let IterationDomain::Range {
        start: inner_start,
        end: inner_end,
        step: inner_step,
        ..
    } = inner_dom
    else {
        return None;
    };
    if !body.params.is_empty() || !body.yields.is_empty() {
        return None;
    }
    if block_has_disqualifying_stmt(body) {
        return None;
    }

    // Every outer axis must be a canonical `0..E step 1` range so the hoisted
    // scratch tensor `[E0, ...]` can be indexed directly by `[outer_axis_0, ...]`.
    let mut outer_axis_ids: Vec<AxisId> = Vec::with_capacity(outer_axes.len());
    let mut outer_extents: Vec<SymExpr> = Vec::with_capacity(outer_axes.len());
    for ax_dom in outer_axes {
        match ax_dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } if start.simplify() == SymExpr::Const(0) && step.simplify() == SymExpr::Const(1) => {
                outer_axis_ids.push(*axis);
                outer_extents.push(end.simplify());
            }
            _ => return None,
        }
    }

    let inner_axes = iter_domain_bound_axes(inner_dom);
    let mut written_tensors = HashSet::new();
    let mut written_storages = HashSet::new();
    collect_written_tensors_and_storages(
        body,
        storage_by_tensor,
        &mut written_tensors,
        &mut written_storages,
    );

    let mut joined_to_orig: HashMap<ValId, ValId> = HashMap::new();
    let part = partition_block_stmts(
        &body.stmts,
        &inner_axes,
        &HashSet::new(),
        &written_tensors,
        &written_storages,
        storage_by_tensor,
        alloc,
        new_domains,
        &mut joined_to_orig,
    );

    if !part.hoisted_has_reduce || part.inner.is_empty() {
        return None;
    }

    // Zero-trip soundness check:
    // If `inner_dom` (`inner_start..inner_end by inner_step`) is NOT provably non-empty
    // AND the hoisted slice may execute an unguarded/potentially-OOB `Load` or trapping
    // integer `DivRem` when `inner_dom` has 0 iterations (e.g. a hoisted indirect load
    // or a `Reduce` whose bounds differ from `inner_dom`), we MUST guard Stage 0 with
    // `If(inner_start < inner_end)` (and refuse if `inner_start`/`inner_end` cannot be
    // represented as `PureExpr`).
    let outer_axis_bounds: Vec<(AxisId, SymExpr)> = outer_axis_ids
        .iter()
        .copied()
        .zip(outer_extents.iter().cloned())
        .collect();
    let guard_cond = if hoisted_slice_is_zero_trip_safe(
        &part.hoisted,
        inner_start,
        inner_end,
        inner_step,
        physical_views,
        &outer_axis_bounds,
    ) {
        None
    } else {
        // The guard encloses the outer loop, so none of its axes are in scope.
        if !iter_domain_independent_of_axes_and_vals(inner_dom, &outer_axis_ids, &HashSet::new()) {
            return None;
        }
        let cond = try_pure_lt(inner_start, inner_end, |v| alloc.val_dtypes.get(&v).copied())?;
        (RangeEnv::default().eval_pure_bool(&cond) != Some(true)).then_some(cond)
    };

    // Find all scalar values defined in `part.hoisted` that are live into `part.inner`.
    let mut hoisted_defs: Vec<(ValId, DType)> = Vec::new();
    for (_, s) in &part.hoisted {
        collect_scalar_defs_with_dtype(s, &mut hoisted_defs);
    }
    let mut inner_uses = HashSet::new();
    for (_, s) in &part.inner {
        collect_used_vals_in_stmt(s, &mut inner_uses);
    }

    let live_out: Vec<(ValId, DType)> = hoisted_defs
        .into_iter()
        .filter(|(v, _)| inner_uses.contains(v))
        .collect();
    if live_out.is_empty() {
        return None;
    }

    let outer_indices: Vec<PureExpr> = outer_axis_ids.iter().copied().map(PureExpr::Axis).collect();

    // Allocate one `[outer_extents...]` `TensorRole::Scratch` per live-out scalar.
    let stage1_par_domain = alloc.fresh_domain();
    let stage1_body_domain = alloc.fresh_domain();
    let stage1_scope = alloc.fresh_scope();
    let stage1_sid = alloc.fresh_stmt();

    // Under `Exact` (or per-statement `exact_floor`), keep order-sensitive
    // floating-point reductions inline (`WorkDomainKind::ControlLoop`) inside
    // Stage 0's `ParFor(outer)` so `extract.rs` emits one unified 1D
    // `ExactOrderedParallelOut` stage (ordered sum once per row + scratch store)
    // without stranding the reduction result across a split stage boundary.
    for (_, s) in &part.hoisted {
        collect_exact_order_sensitive_reduce_domains(s, whole_exact, exact_inline_reduce_domains);
    }

    let mut stage0_stmts = part.hoisted;
    let mut stage1_loads: Vec<(StmtId, Statement)> = Vec::with_capacity(live_out.len());
    let mut subst_map: HashMap<ValId, ValId> = HashMap::with_capacity(live_out.len());
    let mut materialized_vals: HashMap<ValId, TensorId> = HashMap::with_capacity(live_out.len());

    for (val_id, dtype) in live_out {
        let tid = alloc.fresh_tensor();
        let storage = alloc.fresh_storage();
        let repr = registry::dense(dtype);
        let elem_bytes = dtype.bytes();
        let strides = super::canonical_row_major_strides(&outer_extents);
        let view = PhysicalView {
            storage,
            repr,
            decoded_dtype: dtype,
            extents: outer_extents.clone(),
            strides,
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        };
        let layout = TractableLayout {
            modes: Vec::new(),
            is_canonical_contiguous: true,
            min_origin_align_bytes: elem_bytes.max(4),
        };
        let granularity = WriteGranularity {
            data_word_elems: 1,
            data_word_bytes: elem_bytes,
            scale_block_elems: None,
            scale_block_bytes: None,
            packed_axis: None,
        };
        new_views.push(ViewDecl::Physical {
            id: tid,
            view,
            layout,
            granularity,
            role: TensorRole::Scratch,
        });

        let store_sid = alloc.fresh_stmt();
        stage0_stmts.push((
            store_sid,
            Statement::Store {
                scope: body.scope,
                tensor: tid,
                indices: outer_indices.clone(),
                value: PureExpr::Val(val_id),
            },
        ));

        let load_val = alloc.fresh_val();
        let load_sid = alloc.fresh_stmt();
        stage1_loads.push((
            load_sid,
            Statement::Load {
                scope: stage1_scope,
                dst: load_val,
                tensor: tid,
                indices: outer_indices.clone(),
                dtype,
                component: None,
            },
        ));
        subst_map.insert(val_id, load_val);
        materialized_vals.insert(val_id, tid);
        let mut cur = val_id;
        while let Some(&orig_v) = joined_to_orig.get(&cur) {
            materialized_vals.insert(orig_v, tid);
            cur = orig_v;
        }
    }

    let stage0_body = ComputationBlock {
        scope: body.scope,
        domain: body.domain,
        params: vec![],
        stmts: stage0_stmts,
        yields: vec![],
        local_scratches: vec![],
    };

    let stage0_par = (
        orig_sid,
        Statement::ParFor {
            domain: outer_domain,
            axes: outer_axes.to_vec(),
            body: stage0_body,
        },
    );

    let guarded = guard_cond.is_some();
    let stage0 = if let Some(cond) = guard_cond {
        let guard_sid = alloc.fresh_stmt();
        let then_scope = alloc.fresh_scope();
        let then_dom = alloc.fresh_domain();
        let else_scope = alloc.fresh_scope();
        let else_dom = alloc.fresh_domain();
        new_domains.push(WorkDomainRecord {
            id: then_dom,
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        });
        new_domains.push(WorkDomainRecord {
            id: else_dom,
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        });
        (
            guard_sid,
            Statement::If {
                cond,
                then_block: ComputationBlock {
                    scope: then_scope,
                    domain: then_dom,
                    params: vec![],
                    stmts: vec![stage0_par],
                    yields: vec![],
                    local_scratches: vec![],
                },
                else_block: ComputationBlock {
                    scope: else_scope,
                    domain: else_dom,
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: vec![],
                },
                joins: vec![],
            },
        )
    } else {
        stage0_par
    };

    let mut stage1_stmts = stage1_loads;
    let mut inner_stmts = part.inner;
    remap_direct_scope(&mut inner_stmts, body.scope, stage1_scope);
    for (_, s) in &mut inner_stmts {
        subst_vals_in_stmt(s, &subst_map);
    }
    stage1_stmts.extend(inner_stmts);

    let stage1_body = ComputationBlock {
        scope: stage1_scope,
        domain: stage1_body_domain,
        params: vec![],
        stmts: stage1_stmts,
        yields: vec![],
        local_scratches: body.local_scratches.clone(),
    };

    let stage1_par_observable = domain_observable.get(&outer_domain).copied().unwrap_or(false);
    let stage1_body_observable = domain_observable.get(&body.domain).copied().unwrap_or(false);
    new_domains.push(WorkDomainRecord {
        id: stage1_par_domain,
        kind: WorkDomainKind::Parallel,
        has_observable_side_effect: stage1_par_observable,
        status: WorkDomainStatus::Unassigned,
    });
    new_domains.push(WorkDomainRecord {
        id: stage1_body_domain,
        kind: WorkDomainKind::StraightLine,
        has_observable_side_effect: stage1_body_observable,
        status: WorkDomainStatus::Unassigned,
    });
    domain_observable.insert(stage1_par_domain, stage1_par_observable);
    domain_observable.insert(stage1_body_domain, stage1_body_observable);

    let stage1 = (
        stage1_sid,
        Statement::ParFor {
            domain: stage1_par_domain,
            axes: axes.to_vec(),
            body: stage1_body,
        },
    );

    let mut stage0_stmt_ids = HashSet::new();
    collect_all_stmt_ids(stage0.0, &stage0.1, &mut stage0_stmt_ids);
    let mut stage1_stmt_ids = HashSet::new();
    collect_all_stmt_ids(stage1.0, &stage1.1, &mut stage1_stmt_ids);
    let prov = HoistedParForProvenance {
        orig_par_sid: orig_sid,
        stage0_stmt_ids,
        stage1_stmt_ids,
        materialized_vals,
        guarded,
    };

    Some((stage0, stage1, prov))
}

fn collect_all_stmt_ids(sid: StmtId, stmt: &Statement, out: &mut HashSet<StmtId>) {
    out.insert(sid);
    match stmt {
        Statement::ParFor { body, .. }
        | Statement::SeqFor { body, .. }
        | Statement::ReduceByIndex { body, .. } => {
            for (csid, cstmt) in &body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
        }
        Statement::If {
            then_block,
            else_block,
            ..
        } => {
            for (csid, cstmt) in &then_block.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
            for (csid, cstmt) in &else_block.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
        }
        Statement::While {
            cond_block, body, ..
        } => {
            for (csid, cstmt) in &cond_block.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
            for (csid, cstmt) in &body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
        }
        Statement::Contract(spec) => {
            if let Some(ep) = &spec.epilogue {
                for (csid, cstmt) in &ep.body.stmts {
                    collect_all_stmt_ids(*csid, cstmt, out);
                }
            }
        }
        Statement::Reduce {
            pre_prune_body,
            element_body,
            ..
        } => {
            if let Some(pre) = pre_prune_body {
                for (csid, cstmt) in &pre.stmts {
                    collect_all_stmt_ids(*csid, cstmt, out);
                }
            }
            for (csid, cstmt) in &element_body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
        }
        Statement::Scan { law, .. } => match law {
            RecurrenceLaw::OrderedStep { step_body, .. } => {
                for (csid, cstmt) in &step_body.stmts {
                    collect_all_stmt_ids(*csid, cstmt, out);
                }
            }
            RecurrenceLaw::Rank1Affine { .. } | RecurrenceLaw::DiagonalAffine { .. } => {}
        },
        Statement::RingAwait {
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            ..
        } => {
            for (csid, cstmt) in &ready_arm.body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
            for (csid, cstmt) in &timed_out_arm.body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
            for (csid, cstmt) in &cancelled_arm.body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
        }
        Statement::RingStream {
            item_body,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            ..
        } => {
            for (csid, cstmt) in &item_body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
            for (csid, cstmt) in &ready_arm.body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
            for (csid, cstmt) in &timed_out_arm.body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
            for (csid, cstmt) in &cancelled_arm.body.stmts {
                collect_all_stmt_ids(*csid, cstmt, out);
            }
        }
        Statement::Let { .. }
        | Statement::DivRem { .. }
        | Statement::Load { .. }
        | Statement::Store { .. }
        | Statement::Repack { .. }
        | Statement::Check { .. }
        | Statement::Return { .. }
        | Statement::Publish { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingPeek { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => {}
    }
}

fn collect_exact_order_sensitive_reduce_domains(
    stmt: &Statement,
    whole_exact: bool,
    out: &mut HashSet<WorkDomainId>,
) {
    match stmt {
        Statement::Reduce {
            domain,
            law,
            pre_prune_body,
            element_body,
            exact_floor,
            ..
        } => {
            if (whole_exact || *exact_floor) && law_is_order_sensitive_fp(law) {
                out.insert(*domain);
            }
            if let Some(pre) = pre_prune_body {
                for (_, s) in &pre.stmts {
                    collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
                }
            }
            for (_, s) in &element_body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
        }
        Statement::If {
            then_block,
            else_block,
            ..
        } => {
            for (_, s) in &then_block.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
            for (_, s) in &else_block.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
        }
        Statement::While {
            cond_block, body, ..
        } => {
            for (_, s) in &cond_block.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
            for (_, s) in &body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
        }
        Statement::ParFor { body, .. }
        | Statement::SeqFor { body, .. }
        | Statement::ReduceByIndex { body, .. } => {
            for (_, s) in &body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
        }
        Statement::Contract(spec) => {
            if let Some(ep) = &spec.epilogue {
                for (_, s) in &ep.body.stmts {
                    collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
                }
            }
        }
        Statement::Scan { law, .. } => match law {
            RecurrenceLaw::OrderedStep { step_body, .. } => {
                for (_, s) in &step_body.stmts {
                    collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
                }
            }
            RecurrenceLaw::Rank1Affine { .. } | RecurrenceLaw::DiagonalAffine { .. } => {}
        },
        Statement::RingAwait {
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            ..
        } => {
            for (_, s) in &ready_arm.body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
            for (_, s) in &timed_out_arm.body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
            for (_, s) in &cancelled_arm.body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
        }
        Statement::RingStream {
            item_body,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            ..
        } => {
            for (_, s) in &item_body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
            for (_, s) in &ready_arm.body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
            for (_, s) in &timed_out_arm.body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
            for (_, s) in &cancelled_arm.body.stmts {
                collect_exact_order_sensitive_reduce_domains(s, whole_exact, out);
            }
        }
        Statement::Let { .. }
        | Statement::DivRem { .. }
        | Statement::Load { .. }
        | Statement::Store { .. }
        | Statement::Repack { .. }
        | Statement::Check { .. }
        | Statement::Return { .. }
        | Statement::Publish { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingPeek { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => {}
    }
}

fn law_is_order_sensitive_fp(law: &CertifiedLaw) -> bool {
    match law {
        CertifiedLaw::Sum { dtype } | CertifiedLaw::Prod { dtype } => {
            matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        }
        CertifiedLaw::ProductMonoid { components } => {
            components.iter().any(law_is_order_sensitive_fp)
        }
        CertifiedLaw::Max { .. }
        | CertifiedLaw::Min { .. }
        | CertifiedLaw::BitAnd { .. }
        | CertifiedLaw::BitOr { .. }
        | CertifiedLaw::BitXor { .. }
        | CertifiedLaw::ArgMax { .. }
        | CertifiedLaw::ArgMin { .. }
        | CertifiedLaw::FirstMatch { .. }
        | CertifiedLaw::TopK { .. }
        | CertifiedLaw::OnlineSoftmaxMerge { .. }
        | CertifiedLaw::ScatterReduce { .. } => false,
    }
}

fn sym_expr_le(a: &SymExpr, b: &SymExpr) -> bool {
    let a = a.simplify();
    let b = b.simplify();
    if a == b {
        return true;
    }
    matches!((a, b), (SymExpr::Const(ca), SymExpr::Const(cb)) if ca <= cb)
}

fn load_index_provably_in_bounds(
    idx: &PureExpr,
    tensor: TensorId,
    dim_idx: usize,
    extent: &SymExpr,
    axis_bounds: &[(AxisId, SymExpr)],
) -> bool {
    match idx {
        PureExpr::Axis(ax) => axis_bounds.iter().any(|(bound_ax, bound_end)| {
            bound_ax == ax
                && (sym_expr_le(bound_end, extent)
                    || matches!(
                        bound_end.simplify(),
                        SymExpr::Extent { tensor: t, axis } if t == tensor && axis == dim_idx
                    ))
        }),
        PureExpr::Cast {
            arg,
            from: DType::I32 | DType::U32,
            to: DType::I32 | DType::U32,
        } => load_index_provably_in_bounds(arg, tensor, dim_idx, extent, axis_bounds),
        PureExpr::Const(ReferenceScalar::I32(v)) if *v >= 0 => {
            matches!(extent.simplify(), SymExpr::Const(e) if i64::from(*v) < e)
        }
        PureExpr::Const(ReferenceScalar::U32(v)) => {
            matches!(extent.simplify(), SymExpr::Const(e) if i64::from(*v) < e)
        }
        _ => false,
    }
}

fn load_is_provably_in_bounds(
    tensor: TensorId,
    indices: &[PureExpr],
    physical_views: &HashMap<TensorId, &PhysicalView>,
    axis_bounds: &[(AxisId, SymExpr)],
) -> bool {
    let Some(view) = physical_views.get(&tensor) else {
        return false;
    };
    if view.slab.is_some() || view.extents.len() != indices.len() {
        return false;
    }
    indices
        .iter()
        .enumerate()
        .zip(view.extents.iter())
        .all(|((dim_idx, idx), ext)| {
            load_index_provably_in_bounds(idx, tensor, dim_idx, ext, axis_bounds)
        })
}

/// Returns `true` iff every statement in `hoisted` performs ZERO potentially-OOB
/// memory loads and ZERO trapping integer `DivRem`s when `inner_start >= inner_end`
/// (zero-trip).
/// Specifically:
/// - `Statement::Let` is always pure & total.
/// - `Statement::DivRem` with floating-point dtype (`F32`/`F16`/`BF16`) is non-trapping.
/// - `Statement::Load` whose every index is provably in-bounds of its `PhysicalView`
///   under the enclosing `0..E step 1` outer axes (e.g. `out_rows[row]` for `row in 0..O`)
///   cannot trap regardless of whether `inner_dom` is empty.
/// - `Statement::Reduce` whose `iter_domain` is `Range { start, end, step }` matching
///   `inner_start..inner_end by inner_step` executes 0 iterations when `inner_start >= inner_end`.
fn hoisted_slice_is_zero_trip_safe(
    hoisted: &[(StmtId, Statement)],
    inner_start: &SymExpr,
    inner_end: &SymExpr,
    inner_step: &SymExpr,
    physical_views: &HashMap<TensorId, &PhysicalView>,
    outer_axis_bounds: &[(AxisId, SymExpr)],
) -> bool {
    hoisted.iter().all(|(_, stmt)| match stmt {
        Statement::Let { .. } => true,
        Statement::DivRem { dtype, .. } => matches!(dtype, DType::F32 | DType::F16 | DType::BF16),
        Statement::Load {
            tensor, indices, ..
        } => load_is_provably_in_bounds(*tensor, indices, physical_views, outer_axis_bounds),
        Statement::Reduce { iter_domain, .. } => match iter_domain {
            IterationDomain::Range {
                start, end, step, ..
            } => start == inner_start && end == inner_end && step == inner_step,
            IterationDomain::RaggedRange { .. }
            | IterationDomain::SpanList { .. }
            | IterationDomain::Chained { .. } => false,
        },
        Statement::If {
            then_block,
            else_block,
            ..
        } => {
            hoisted_slice_is_zero_trip_safe(
                &then_block.stmts,
                inner_start,
                inner_end,
                inner_step,
                physical_views,
                outer_axis_bounds,
            ) && hoisted_slice_is_zero_trip_safe(
                &else_block.stmts,
                inner_start,
                inner_end,
                inner_step,
                physical_views,
                outer_axis_bounds,
            )
        }
        Statement::Store { .. }
        | Statement::Repack { .. }
        | Statement::While { .. }
        | Statement::Check { .. }
        | Statement::Return { .. }
        | Statement::ParFor { .. }
        | Statement::SeqFor { .. }
        | Statement::ReduceByIndex { .. }
        | Statement::Contract(_)
        | Statement::Scan { .. }
        | Statement::Publish { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingAwait { .. }
        | Statement::RingStream { .. }
        | Statement::RingPeek { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => false,
    })
}

#[allow(clippy::too_many_arguments)]
fn partition_block_stmts(
    stmts: &[(StmtId, Statement)],
    inner_axes: &[AxisId],
    initial_inner_vals: &HashSet<ValId>,
    written_tensors: &HashSet<TensorId>,
    written_storages: &HashSet<StorageId>,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
    alloc: &mut IdAllocator,
    new_domains: &mut Vec<WorkDomainRecord>,
    joined_to_orig: &mut HashMap<ValId, ValId>,
) -> PartitionResult {
    enum Slot {
        Candidate(StmtId, Statement),
        SplitIf {
            hoisted: (StmtId, Statement),
            inner: (StmtId, Statement),
        },
        Inner(StmtId, Statement),
    }

    let mut slots: Vec<Slot> = Vec::with_capacity(stmts.len());
    let mut inner_vals = initial_inner_vals.clone();
    let mut has_any_reduce = false;

    for (sid, stmt) in stmts {
        if stmt_is_hoistable(
            stmt,
            inner_axes,
            &inner_vals,
            written_tensors,
            written_storages,
            storage_by_tensor,
        ) {
            if stmt_contains_scalar_reduce(stmt) {
                has_any_reduce = true;
            }
            slots.push(Slot::Candidate(*sid, stmt.clone()));
            continue;
        }

        // If a runtime `Statement::If` has an inner-axis-independent condition and
        // contains hoistable scalar reduction(s) inside its branches alongside
        // inner-axis-dependent statements, split out a guarded read-only `If`
        // that computes the hoisted scalar values once per outer iteration.
        if let Statement::If {
            cond,
            then_block,
            else_block,
            joins,
        } = stmt
        {
            if !pure_expr_uses_axes_or_vals(cond, inner_axes, &inner_vals)
                && then_block.params.is_empty()
                && else_block.params.is_empty()
            {
                if let Some((hoisted_if, remaining_if)) = try_split_if_for_hoist(
                    *sid,
                    cond,
                    then_block,
                    else_block,
                    joins,
                    inner_axes,
                    &inner_vals,
                    written_tensors,
                    written_storages,
                    storage_by_tensor,
                    alloc,
                    new_domains,
                    joined_to_orig,
                ) {
                    has_any_reduce = true;
                    collect_defined_vals_in_stmt(&remaining_if.1, &mut inner_vals);
                    slots.push(Slot::SplitIf {
                        hoisted: hoisted_if,
                        inner: remaining_if,
                    });
                    continue;
                }
            }
        }

        collect_defined_vals_in_stmt(stmt, &mut inner_vals);
        slots.push(Slot::Inner(*sid, stmt.clone()));
    }

    if !has_any_reduce {
        return PartitionResult {
            hoisted: Vec::new(),
            inner: stmts.to_vec(),
            hoisted_has_reduce: false,
        };
    }

    // Minimal-slice pruning: only hoist statements that are either
    // (a) a hoisted `Reduce` / split-`If` containing a `Reduce`,
    // (b) in the backward dependence slice of a kept hoisted statement, or
    // (c) in the forward pure-expression (`Let` / `DivRem`) slice of a kept
    //     hoisted statement (e.g. `inv = rsqrt(sq / f32(H) + eps)`).
    let mut def_to_slot: HashMap<ValId, usize> = HashMap::new();
    let mut slot_uses: Vec<HashSet<ValId>> = Vec::with_capacity(slots.len());
    let mut keep_hoisted = vec![false; slots.len()];

    for (idx, slot) in slots.iter().enumerate() {
        let mut uses = HashSet::new();
        match slot {
            Slot::Candidate(_, s) => {
                let mut defs = HashSet::new();
                collect_defined_vals_in_stmt(s, &mut defs);
                for v in defs {
                    def_to_slot.insert(v, idx);
                }
                collect_used_vals_in_stmt(s, &mut uses);
                if stmt_contains_scalar_reduce(s) {
                    keep_hoisted[idx] = true;
                }
            }
            Slot::SplitIf { hoisted: (_, s), .. } => {
                let mut defs = HashSet::new();
                collect_defined_vals_in_stmt(s, &mut defs);
                for v in defs {
                    def_to_slot.insert(v, idx);
                }
                collect_used_vals_in_stmt(s, &mut uses);
                keep_hoisted[idx] = true;
            }
            Slot::Inner(_, _) => {}
        }
        slot_uses.push(uses);
    }

    loop {
        let mut progressed = false;
        for idx in 0..slots.len() {
            if !keep_hoisted[idx] {
                continue;
            }
            for v in &slot_uses[idx] {
                if let Some(&def_idx) = def_to_slot.get(v) {
                    if !keep_hoisted[def_idx] {
                        keep_hoisted[def_idx] = true;
                        progressed = true;
                    }
                }
            }
        }
        for idx in 0..slots.len() {
            if keep_hoisted[idx] {
                continue;
            }
            if let Slot::Candidate(_, Statement::Let { .. } | Statement::DivRem { .. }) = &slots[idx] {
                let uses_kept = slot_uses[idx]
                    .iter()
                    .any(|v| def_to_slot.get(v).is_some_and(|&d| keep_hoisted[d]));
                if uses_kept {
                    keep_hoisted[idx] = true;
                    progressed = true;
                }
            }
        }
        if !progressed {
            break;
        }
    }

    let mut hoisted: Vec<(StmtId, Statement)> = Vec::new();
    let mut inner: Vec<(StmtId, Statement)> = Vec::new();
    for (idx, slot) in slots.into_iter().enumerate() {
        match slot {
            Slot::Candidate(sid, s) => {
                if keep_hoisted[idx] {
                    hoisted.push((sid, s));
                } else {
                    inner.push((sid, s));
                }
            }
            Slot::SplitIf {
                hoisted: h,
                inner: i,
            } => {
                hoisted.push(h);
                inner.push(i);
            }
            Slot::Inner(sid, s) => {
                inner.push((sid, s));
            }
        }
    }

    PartitionResult {
        hoisted,
        inner,
        hoisted_has_reduce: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn try_split_if_for_hoist(
    orig_sid: StmtId,
    cond: &PureExpr,
    then_block: &ComputationBlock,
    else_block: &ComputationBlock,
    joins: &[(RegionParam, RegionValue, RegionValue)],
    inner_axes: &[AxisId],
    inner_vals: &HashSet<ValId>,
    written_tensors: &HashSet<TensorId>,
    written_storages: &HashSet<StorageId>,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
    alloc: &mut IdAllocator,
    new_domains: &mut Vec<WorkDomainRecord>,
    joined_to_orig: &mut HashMap<ValId, ValId>,
) -> Option<((StmtId, Statement), (StmtId, Statement))> {
    let then_part = partition_block_stmts(
        &then_block.stmts,
        inner_axes,
        inner_vals,
        written_tensors,
        written_storages,
        storage_by_tensor,
        alloc,
        new_domains,
        joined_to_orig,
    );
    let else_part = partition_block_stmts(
        &else_block.stmts,
        inner_axes,
        inner_vals,
        written_tensors,
        written_storages,
        storage_by_tensor,
        alloc,
        new_domains,
        joined_to_orig,
    );
    if !then_part.hoisted_has_reduce && !else_part.hoisted_has_reduce {
        return None;
    }

    let mut then_defs: Vec<(ValId, DType)> = Vec::new();
    for (_, s) in &then_part.hoisted {
        collect_scalar_defs_with_dtype(s, &mut then_defs);
    }
    let mut else_defs: Vec<(ValId, DType)> = Vec::new();
    for (_, s) in &else_part.hoisted {
        collect_scalar_defs_with_dtype(s, &mut else_defs);
    }

    let mut then_inner_uses = HashSet::new();
    for (_, s) in &then_part.inner {
        collect_used_vals_in_stmt(s, &mut then_inner_uses);
    }
    for y in &then_block.yields {
        collect_used_vals_in_region_value(y, &mut then_inner_uses);
    }
    for (_, tv, _) in joins {
        collect_used_vals_in_region_value(tv, &mut then_inner_uses);
    }

    let mut else_inner_uses = HashSet::new();
    for (_, s) in &else_part.inner {
        collect_used_vals_in_stmt(s, &mut else_inner_uses);
    }
    for y in &else_block.yields {
        collect_used_vals_in_region_value(y, &mut else_inner_uses);
    }
    for (_, _, ev) in joins {
        collect_used_vals_in_region_value(ev, &mut else_inner_uses);
    }

    let mut hoisted_joins: Vec<(RegionParam, RegionValue, RegionValue)> = Vec::new();
    let mut then_subst: HashMap<ValId, ValId> = HashMap::new();
    let mut else_subst: HashMap<ValId, ValId> = HashMap::new();

    for (v, dt) in then_defs {
        if then_inner_uses.contains(&v) {
            let joined = alloc.fresh_val();
            let zero = ReferenceScalar::from_bits(dt, 0);
            hoisted_joins.push((
                RegionParam::Scalar(joined, dt),
                RegionValue::Scalar(PureExpr::Val(v), dt),
                RegionValue::Scalar(PureExpr::Const(zero), dt),
            ));
            then_subst.insert(v, joined);
            joined_to_orig.insert(joined, v);
        }
    }
    for (v, dt) in else_defs {
        if else_inner_uses.contains(&v) {
            let joined = alloc.fresh_val();
            let zero = ReferenceScalar::from_bits(dt, 0);
            hoisted_joins.push((
                RegionParam::Scalar(joined, dt),
                RegionValue::Scalar(PureExpr::Const(zero), dt),
                RegionValue::Scalar(PureExpr::Val(v), dt),
            ));
            else_subst.insert(v, joined);
            joined_to_orig.insert(joined, v);
        }
    }

    let hoisted_if_sid = alloc.fresh_stmt();
    let hoisted_then_scope = alloc.fresh_scope();
    let hoisted_then_dom = alloc.fresh_domain();
    let hoisted_else_scope = alloc.fresh_scope();
    let hoisted_else_dom = alloc.fresh_domain();
    new_domains.push(WorkDomainRecord {
        id: hoisted_then_dom,
        kind: WorkDomainKind::StraightLine,
        has_observable_side_effect: false,
        status: WorkDomainStatus::Unassigned,
    });
    new_domains.push(WorkDomainRecord {
        id: hoisted_else_dom,
        kind: WorkDomainKind::StraightLine,
        has_observable_side_effect: false,
        status: WorkDomainStatus::Unassigned,
    });

    let hoisted_then_block = ComputationBlock {
        scope: hoisted_then_scope,
        domain: hoisted_then_dom,
        params: vec![],
        stmts: then_part.hoisted,
        yields: vec![],
        local_scratches: vec![],
    };
    let hoisted_else_block = ComputationBlock {
        scope: hoisted_else_scope,
        domain: hoisted_else_dom,
        params: vec![],
        stmts: else_part.hoisted,
        yields: vec![],
        local_scratches: vec![],
    };

    let hoisted_if = (
        hoisted_if_sid,
        Statement::If {
            cond: cond.clone(),
            then_block: hoisted_then_block,
            else_block: hoisted_else_block,
            joins: hoisted_joins,
        },
    );

    let mut rem_then_block = ComputationBlock {
        scope: then_block.scope,
        domain: then_block.domain,
        params: vec![],
        stmts: then_part.inner,
        yields: then_block.yields.clone(),
        local_scratches: then_block.local_scratches.clone(),
    };
    let mut rem_else_block = ComputationBlock {
        scope: else_block.scope,
        domain: else_block.domain,
        params: vec![],
        stmts: else_part.inner,
        yields: else_block.yields.clone(),
        local_scratches: else_block.local_scratches.clone(),
    };
    let mut rem_joins = joins.to_vec();

    if !then_subst.is_empty() {
        subst_vals_in_block(&mut rem_then_block, &then_subst);
        for (_, tv, _) in &mut rem_joins {
            subst_vals_in_region_value(tv, &then_subst);
        }
    }
    if !else_subst.is_empty() {
        subst_vals_in_block(&mut rem_else_block, &else_subst);
        for (_, _, ev) in &mut rem_joins {
            subst_vals_in_region_value(ev, &else_subst);
        }
    }

    let remaining_if = (
        orig_sid,
        Statement::If {
            cond: cond.clone(),
            then_block: rem_then_block,
            else_block: rem_else_block,
            joins: rem_joins,
        },
    );

    Some((hoisted_if, remaining_if))
}

// ---------------------------------------------------------------------------
// Legality & dependence predicates
// ---------------------------------------------------------------------------

fn block_has_disqualifying_stmt(block: &ComputationBlock) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::Reduce { law, .. }
                if matches!(law, CertifiedLaw::OnlineSoftmaxMerge { .. }) =>
            {
                return true;
            }
            Statement::Check { .. }
            | Statement::Return { .. }
            | Statement::Publish { .. }
            | Statement::Collective { .. }
            | Statement::RingSignal { .. }
            | Statement::RingAwait { .. }
            | Statement::RingStream { .. }
            | Statement::RingPeek { .. }
            | Statement::RingRetire { .. }
            | Statement::RingDrain { .. } => return true,
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_disqualifying_stmt(then_block)
                    || block_has_disqualifying_stmt(else_block)
                {
                    return true;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if block_has_disqualifying_stmt(cond_block) || block_has_disqualifying_stmt(body) {
                    return true;
                }
            }
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => {
                if block_has_disqualifying_stmt(body) {
                    return true;
                }
            }
            Statement::Reduce {
                pre_prune_body,
                element_body,
                ..
            } => {
                if pre_prune_body
                    .as_ref()
                    .is_some_and(block_has_disqualifying_stmt)
                    || block_has_disqualifying_stmt(element_body)
                {
                    return true;
                }
            }
            Statement::Contract(spec) => {
                if spec
                    .epilogue
                    .as_ref()
                    .is_some_and(|ep| block_has_disqualifying_stmt(&ep.body))
                {
                    return true;
                }
            }
            Statement::Scan { law, .. } => match law {
                RecurrenceLaw::OrderedStep { step_body, .. } => {
                    if block_has_disqualifying_stmt(step_body) {
                        return true;
                    }
                }
                RecurrenceLaw::Rank1Affine { .. } | RecurrenceLaw::DiagonalAffine { .. } => {}
            },
            Statement::Let { .. }
            | Statement::DivRem { .. }
            | Statement::Load { .. }
            | Statement::Store { .. }
            | Statement::Repack { .. } => {}
        }
    }
    false
}

fn stmt_is_hoistable(
    stmt: &Statement,
    inner_axes: &[AxisId],
    inner_vals: &HashSet<ValId>,
    written_tensors: &HashSet<TensorId>,
    written_storages: &HashSet<StorageId>,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
) -> bool {
    match stmt {
        Statement::Let { expr, .. } => !pure_expr_uses_axes_or_vals(expr, inner_axes, inner_vals),
        Statement::DivRem { lhs, rhs, .. } => {
            !pure_expr_uses_axes_or_vals(lhs, inner_axes, inner_vals)
                && !pure_expr_uses_axes_or_vals(rhs, inner_axes, inner_vals)
        }
        Statement::Load {
            tensor, indices, ..
        } => {
            !tensor_is_written(*tensor, written_tensors, written_storages, storage_by_tensor)
                && indices
                    .iter()
                    .all(|ix| !pure_expr_uses_axes_or_vals(ix, inner_axes, inner_vals))
        }
        Statement::Reduce {
            iter_domain,
            law,
            pre_prune_body,
            prune,
            element_body,
            outputs,
            ..
        } => {
            if outputs.is_empty()
                || !outputs
                    .iter()
                    .all(|o| matches!(o, ReduceOutput::Scalar { .. }))
            {
                return false;
            }
            if !law_is_hoistable_scalar(law) {
                return false;
            }
            if !iter_domain_independent_of_axes_and_vals(iter_domain, inner_axes, inner_vals) {
                return false;
            }
            if let Some(p) = prune {
                if prune_rule_uses_vals(&p.rule, inner_vals) {
                    return false;
                }
            }
            let red_axes = iter_domain_bound_axes(iter_domain);
            let eff_inner_axes: Vec<AxisId> = inner_axes
                .iter()
                .copied()
                .filter(|a| !red_axes.contains(a))
                .collect();
            let pre_ok = pre_prune_body.as_ref().is_none_or(|b| {
                block_is_hoistable_read_only(
                    b,
                    &eff_inner_axes,
                    inner_vals,
                    written_tensors,
                    written_storages,
                    storage_by_tensor,
                )
            });
            let elem_ok = block_is_hoistable_read_only(
                element_body,
                &eff_inner_axes,
                inner_vals,
                written_tensors,
                written_storages,
                storage_by_tensor,
            );
            pre_ok && elem_ok
        }
        Statement::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            if pure_expr_uses_axes_or_vals(cond, inner_axes, inner_vals) {
                return false;
            }
            if !joins.iter().all(|(rp, tv, ev)| {
                matches!(rp, RegionParam::Scalar(..))
                    && !region_value_uses_axes_or_vals(tv, inner_axes, inner_vals)
                    && !region_value_uses_axes_or_vals(ev, inner_axes, inner_vals)
            }) {
                return false;
            }
            block_is_hoistable_read_only(
                then_block,
                inner_axes,
                inner_vals,
                written_tensors,
                written_storages,
                storage_by_tensor,
            ) && block_is_hoistable_read_only(
                else_block,
                inner_axes,
                inner_vals,
                written_tensors,
                written_storages,
                storage_by_tensor,
            )
        }
        Statement::Store { .. }
        | Statement::Repack { .. }
        | Statement::While { .. }
        | Statement::Check { .. }
        | Statement::Return { .. }
        | Statement::ParFor { .. }
        | Statement::SeqFor { .. }
        | Statement::ReduceByIndex { .. }
        | Statement::Contract(_)
        | Statement::Scan { .. }
        | Statement::Publish { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingAwait { .. }
        | Statement::RingStream { .. }
        | Statement::RingPeek { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => false,
    }
}

fn block_is_hoistable_read_only(
    block: &ComputationBlock,
    inner_axes: &[AxisId],
    inner_vals: &HashSet<ValId>,
    written_tensors: &HashSet<TensorId>,
    written_storages: &HashSet<StorageId>,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
) -> bool {
    if !block.local_scratches.is_empty() {
        return false;
    }
    let all_stmts_ok = block.stmts.iter().all(|(_, s)| {
        stmt_is_hoistable(
            s,
            inner_axes,
            inner_vals,
            written_tensors,
            written_storages,
            storage_by_tensor,
        )
    });
    let all_yields_ok = block
        .yields
        .iter()
        .all(|y| !region_value_uses_axes_or_vals(y, inner_axes, inner_vals));
    all_stmts_ok && all_yields_ok
}

fn law_is_hoistable_scalar(law: &CertifiedLaw) -> bool {
    match law {
        CertifiedLaw::Sum { .. }
        | CertifiedLaw::Prod { .. }
        | CertifiedLaw::Max { .. }
        | CertifiedLaw::Min { .. }
        | CertifiedLaw::BitAnd { .. }
        | CertifiedLaw::BitOr { .. }
        | CertifiedLaw::BitXor { .. }
        | CertifiedLaw::ArgMax { .. }
        | CertifiedLaw::ArgMin { .. }
        | CertifiedLaw::FirstMatch { .. } => true,
        CertifiedLaw::ProductMonoid { components } => {
            components.iter().all(law_is_hoistable_scalar)
        }
        CertifiedLaw::TopK { .. }
        | CertifiedLaw::OnlineSoftmaxMerge { .. }
        | CertifiedLaw::ScatterReduce { .. } => false,
    }
}

fn stmt_contains_scalar_reduce(stmt: &Statement) -> bool {
    match stmt {
        Statement::Reduce { outputs, .. } => {
            !outputs.is_empty()
                && outputs
                    .iter()
                    .all(|o| matches!(o, ReduceOutput::Scalar { .. }))
        }
        Statement::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_contains_scalar_reduce(s))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_contains_scalar_reduce(s))
        }
        Statement::Let { .. }
        | Statement::DivRem { .. }
        | Statement::Load { .. }
        | Statement::Store { .. }
        | Statement::Repack { .. }
        | Statement::While { .. }
        | Statement::Check { .. }
        | Statement::Return { .. }
        | Statement::ParFor { .. }
        | Statement::SeqFor { .. }
        | Statement::ReduceByIndex { .. }
        | Statement::Contract(_)
        | Statement::Scan { .. }
        | Statement::Publish { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingAwait { .. }
        | Statement::RingStream { .. }
        | Statement::RingPeek { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => false,
    }
}

fn tensor_is_written(
    tid: TensorId,
    written_tensors: &HashSet<TensorId>,
    written_storages: &HashSet<StorageId>,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
) -> bool {
    if written_tensors.contains(&tid) {
        return true;
    }
    storage_by_tensor
        .get(&tid)
        .is_some_and(|sid| written_storages.contains(sid))
}

fn record_written_tensor(
    tid: TensorId,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
    written_tensors: &mut HashSet<TensorId>,
    written_storages: &mut HashSet<StorageId>,
) {
    written_tensors.insert(tid);
    if let Some(&sid) = storage_by_tensor.get(&tid) {
        written_storages.insert(sid);
    }
}

fn collect_written_tensors_in_law(
    law: &CertifiedLaw,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
    written_tensors: &mut HashSet<TensorId>,
    written_storages: &mut HashSet<StorageId>,
) {
    match law {
        CertifiedLaw::ScatterReduce { dst, .. } => {
            record_written_tensor(*dst, storage_by_tensor, written_tensors, written_storages);
        }
        CertifiedLaw::ProductMonoid { components } => {
            for c in components {
                collect_written_tensors_in_law(
                    c,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
            }
        }
        CertifiedLaw::Sum { .. }
        | CertifiedLaw::Prod { .. }
        | CertifiedLaw::Max { .. }
        | CertifiedLaw::Min { .. }
        | CertifiedLaw::BitAnd { .. }
        | CertifiedLaw::BitOr { .. }
        | CertifiedLaw::BitXor { .. }
        | CertifiedLaw::ArgMax { .. }
        | CertifiedLaw::ArgMin { .. }
        | CertifiedLaw::FirstMatch { .. }
        | CertifiedLaw::TopK { .. }
        | CertifiedLaw::OnlineSoftmaxMerge { .. } => {}
    }
}

fn collect_written_tensors_and_storages(
    block: &ComputationBlock,
    storage_by_tensor: &HashMap<TensorId, StorageId>,
    written_tensors: &mut HashSet<TensorId>,
    written_storages: &mut HashSet<StorageId>,
) {
    for &tid in &block.local_scratches {
        record_written_tensor(tid, storage_by_tensor, written_tensors, written_storages);
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::Store { tensor, .. }
            | Statement::Repack { dst: tensor, .. }
            | Statement::Collective { dst: tensor, .. } => {
                record_written_tensor(*tensor, storage_by_tensor, written_tensors, written_storages);
            }
            Statement::ReduceByIndex { dst, body, .. } => {
                record_written_tensor(*dst, storage_by_tensor, written_tensors, written_storages);
                collect_written_tensors_and_storages(
                    body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
            }
            Statement::Publish { tensors, .. } => {
                for &tid in tensors {
                    record_written_tensor(tid, storage_by_tensor, written_tensors, written_storages);
                }
            }
            Statement::Reduce {
                law,
                pre_prune_body,
                element_body,
                outputs,
                ..
            } => {
                collect_written_tensors_in_law(
                    law,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
                for o in outputs {
                    if let ReduceOutput::Tensor { dst, .. } = o {
                        record_written_tensor(
                            *dst,
                            storage_by_tensor,
                            written_tensors,
                            written_storages,
                        );
                    }
                }
                if let Some(pre) = pre_prune_body {
                    collect_written_tensors_and_storages(
                        pre,
                        storage_by_tensor,
                        written_tensors,
                        written_storages,
                    );
                }
                collect_written_tensors_and_storages(
                    element_body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
            }
            Statement::Contract(spec) => {
                if let Some(ep) = &spec.epilogue {
                    if let Some(tid) = ep.output_tensor {
                        record_written_tensor(
                            tid,
                            storage_by_tensor,
                            written_tensors,
                            written_storages,
                        );
                    }
                    collect_written_tensors_and_storages(
                        &ep.body,
                        storage_by_tensor,
                        written_tensors,
                        written_storages,
                    );
                }
            }
            Statement::Scan {
                law,
                state_out,
                tape_outputs,
                checkpoints,
                ..
            } => {
                for rp in state_out {
                    if let RegionParam::Tensor(tid) = *rp {
                        record_written_tensor(
                            tid,
                            storage_by_tensor,
                            written_tensors,
                            written_storages,
                        );
                    }
                }
                for t in tape_outputs {
                    record_written_tensor(
                        t.tensor,
                        storage_by_tensor,
                        written_tensors,
                        written_storages,
                    );
                }
                for c in checkpoints {
                    record_written_tensor(
                        c.tensor,
                        storage_by_tensor,
                        written_tensors,
                        written_storages,
                    );
                }
                match law {
                    RecurrenceLaw::OrderedStep { step_body, .. } => {
                        collect_written_tensors_and_storages(
                            step_body,
                            storage_by_tensor,
                            written_tensors,
                            written_storages,
                        );
                    }
                    RecurrenceLaw::Rank1Affine { .. } | RecurrenceLaw::DiagonalAffine { .. } => {}
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                collect_written_tensors_and_storages(
                    then_block,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
                collect_written_tensors_and_storages(
                    else_block,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
            }
            Statement::While {
                cond_block, body, ..
            } => {
                collect_written_tensors_and_storages(
                    cond_block,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
                collect_written_tensors_and_storages(
                    body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
            }
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                collect_written_tensors_and_storages(
                    body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
            }
            Statement::RingAwait {
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                collect_written_tensors_and_storages(
                    &ready_arm.body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
                collect_written_tensors_and_storages(
                    &timed_out_arm.body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
                collect_written_tensors_and_storages(
                    &cancelled_arm.body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
            }
            Statement::RingStream {
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                collect_written_tensors_and_storages(
                    item_body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
                collect_written_tensors_and_storages(
                    &ready_arm.body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
                collect_written_tensors_and_storages(
                    &timed_out_arm.body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
                collect_written_tensors_and_storages(
                    &cancelled_arm.body,
                    storage_by_tensor,
                    written_tensors,
                    written_storages,
                );
            }
            Statement::Let { .. }
            | Statement::DivRem { .. }
            | Statement::Load { .. }
            | Statement::Check { .. }
            | Statement::Return { .. }
            | Statement::RingSignal { .. }
            | Statement::RingPeek { .. }
            | Statement::RingRetire { .. }
            | Statement::RingDrain { .. } => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Axis / Val traversal and substitution utilities
// ---------------------------------------------------------------------------

fn iter_domain_bound_axes(dom: &IterationDomain) -> Vec<AxisId> {
    match dom {
        IterationDomain::Range { axis, .. }
        | IterationDomain::RaggedRange { axis, .. }
        | IterationDomain::SpanList { axis, .. } => vec![*axis],
        IterationDomain::Chained {
            ordinal_axis,
            elem_axis,
            segments,
            ..
        } => {
            let mut axes = vec![*ordinal_axis, *elem_axis];
            for s in segments {
                axes.extend(iter_domain_bound_axes(s));
            }
            axes
        }
    }
}

fn pure_expr_uses_axes_or_vals(
    expr: &PureExpr,
    axes: &[AxisId],
    vals: &HashSet<ValId>,
) -> bool {
    struct Finder<'a> {
        axes: &'a [AxisId],
        vals: &'a HashSet<ValId>,
        found: bool,
    }
    impl IrVisitor for Finder<'_> {
        fn visit_pure_expr(&mut self, expr: &PureExpr) {
            if self.found {
                return;
            }
            match expr {
                PureExpr::Axis(a) if self.axes.contains(a) => {
                    self.found = true;
                    return;
                }
                PureExpr::Val(v) if self.vals.contains(v) => {
                    self.found = true;
                    return;
                }
                _ => {}
            }
            walk_pure_expr(self, expr);
        }
    }
    let mut finder = Finder {
        axes,
        vals,
        found: false,
    };
    finder.visit_pure_expr(expr);
    finder.found
}

fn region_value_uses_axes_or_vals(
    rv: &RegionValue,
    axes: &[AxisId],
    vals: &HashSet<ValId>,
) -> bool {
    match rv {
        RegionValue::Scalar(e, _) => pure_expr_uses_axes_or_vals(e, axes, vals),
        RegionValue::Tensor(_) => false,
        RegionValue::Tuple(items) => items
            .iter()
            .any(|item| region_value_uses_axes_or_vals(item, axes, vals)),
    }
}

fn prune_rule_uses_vals(rule: &crate::compute::PruneRule, vals: &HashSet<ValId>) -> bool {
    match rule {
        seismic_lang::program::contract::PruneRule::GumbelPhiloxUpperBound {
            base_value,
            bounded_score,
            ..
        } => vals.contains(base_value) || vals.contains(bounded_score),
    }
}

fn collect_defined_vals_in_iter_domain(dom: &IterationDomain, out: &mut HashSet<ValId>) {
    match dom {
        IterationDomain::Range { .. }
        | IterationDomain::RaggedRange { .. }
        | IterationDomain::SpanList { .. } => {}
        IterationDomain::Chained {
            source_tag_val,
            segments,
            ..
        } => {
            out.insert(*source_tag_val);
            for seg in segments {
                collect_defined_vals_in_iter_domain(seg, out);
            }
        }
    }
}

fn collect_defined_vals_in_block(block: &ComputationBlock, out: &mut HashSet<ValId>) {
    for rp in &block.params {
        if let RegionParam::Scalar(v, _) = *rp {
            out.insert(v);
        }
    }
    for (_, s) in &block.stmts {
        collect_defined_vals_in_stmt(s, out);
    }
}

fn collect_defined_vals_in_stmt(stmt: &Statement, out: &mut HashSet<ValId>) {
    match stmt {
        Statement::Let { dst, .. }
        | Statement::DivRem { dst, .. }
        | Statement::Load { dst, .. }
        | Statement::RingPeek {
            status_out: dst, ..
        } => {
            out.insert(*dst);
        }
        Statement::If {
            then_block,
            else_block,
            joins,
            ..
        } => {
            collect_defined_vals_in_block(then_block, out);
            collect_defined_vals_in_block(else_block, out);
            for (rp, _, _) in joins {
                if let RegionParam::Scalar(v, _) = *rp {
                    out.insert(v);
                }
            }
        }
        Statement::While {
            cond_block,
            carries,
            body,
            ..
        } => {
            collect_defined_vals_in_block(cond_block, out);
            for (v, ..) in carries {
                out.insert(*v);
            }
            collect_defined_vals_in_block(body, out);
        }
        Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
            for a in axes {
                collect_defined_vals_in_iter_domain(a, out);
            }
            collect_defined_vals_in_block(body, out);
        }
        Statement::ReduceByIndex {
            iter_domain, body, ..
        } => {
            collect_defined_vals_in_iter_domain(iter_domain, out);
            collect_defined_vals_in_block(body, out);
        }
        Statement::Contract(spec) => {
            for (v, _) in &spec.outputs {
                out.insert(*v);
            }
            if let Some(ep) = &spec.epilogue {
                out.insert(ep.accum_val);
                collect_defined_vals_in_block(&ep.body, out);
            }
        }
        Statement::Reduce {
            iter_domain,
            pre_prune_body,
            element_body,
            outputs,
            ..
        } => {
            collect_defined_vals_in_iter_domain(iter_domain, out);
            if let Some(pre) = pre_prune_body {
                collect_defined_vals_in_block(pre, out);
            }
            collect_defined_vals_in_block(element_body, out);
            for o in outputs {
                if let ReduceOutput::Scalar { dst, .. } = *o {
                    out.insert(dst);
                }
            }
        }
        Statement::Scan {
            iter_domain,
            law,
            state_out,
            ..
        } => {
            collect_defined_vals_in_iter_domain(iter_domain, out);
            match law {
                RecurrenceLaw::OrderedStep { step_body, .. } => {
                    collect_defined_vals_in_block(step_body, out);
                }
                RecurrenceLaw::Rank1Affine { .. } | RecurrenceLaw::DiagonalAffine { .. } => {}
            }
            for rp in state_out {
                if let RegionParam::Scalar(v, _) = *rp {
                    out.insert(v);
                }
            }
        }
        Statement::RingAwait {
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
            ..
        } => {
            collect_defined_vals_in_block(&ready_arm.body, out);
            collect_defined_vals_in_block(&timed_out_arm.body, out);
            collect_defined_vals_in_block(&cancelled_arm.body, out);
            for (rp, _, _, _) in joins {
                if let RegionParam::Scalar(v, _) = *rp {
                    out.insert(v);
                }
            }
        }
        Statement::RingStream {
            item_body,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
            ..
        } => {
            collect_defined_vals_in_block(item_body, out);
            collect_defined_vals_in_block(&ready_arm.body, out);
            collect_defined_vals_in_block(&timed_out_arm.body, out);
            collect_defined_vals_in_block(&cancelled_arm.body, out);
            for (rp, _, _, _) in joins {
                if let RegionParam::Scalar(v, _) = *rp {
                    out.insert(v);
                }
            }
        }
        Statement::Store { .. }
        | Statement::Repack { .. }
        | Statement::Check { .. }
        | Statement::Return { .. }
        | Statement::Publish { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => {}
    }
}

fn collect_scalar_defs_with_dtype(stmt: &Statement, out: &mut Vec<(ValId, DType)>) {
    match stmt {
        Statement::Let { dst, dtype, .. }
        | Statement::DivRem { dst, dtype, .. }
        | Statement::Load { dst, dtype, .. } => {
            out.push((*dst, *dtype));
        }
        Statement::Reduce { outputs, .. } => {
            for o in outputs {
                if let ReduceOutput::Scalar { dst, dtype } = *o {
                    out.push((dst, dtype));
                }
            }
        }
        Statement::If { joins, .. } => {
            for (rp, _, _) in joins {
                if let RegionParam::Scalar(v, dt) = *rp {
                    out.push((v, dt));
                }
            }
        }
        Statement::While { carries, .. } => {
            for (v, dt, _, _) in carries {
                out.push((*v, *dt));
            }
        }
        Statement::Contract(spec) => {
            for &(v, dt) in &spec.outputs {
                out.push((v, dt));
            }
        }
        Statement::Scan { state_out, .. } => {
            for rp in state_out {
                if let RegionParam::Scalar(v, dt) = *rp {
                    out.push((v, dt));
                }
            }
        }
        Statement::RingAwait { joins, .. } | Statement::RingStream { joins, .. } => {
            for (rp, _, _, _) in joins {
                if let RegionParam::Scalar(v, dt) = *rp {
                    out.push((v, dt));
                }
            }
        }
        Statement::RingPeek { status_out, .. } => {
            out.push((*status_out, DType::U64));
        }
        Statement::Store { .. }
        | Statement::Repack { .. }
        | Statement::Check { .. }
        | Statement::Return { .. }
        | Statement::ParFor { .. }
        | Statement::SeqFor { .. }
        | Statement::ReduceByIndex { .. }
        | Statement::Publish { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => {}
    }
}

fn collect_used_vals_in_sym_expr(expr: &SymExpr, out: &mut HashSet<ValId>) {
    match expr {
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
            collect_used_vals_in_sym_expr(a, out);
            collect_used_vals_in_sym_expr(b, out);
        }
    }
}

fn collect_used_vals_in_iter_domain(dom: &IterationDomain, out: &mut HashSet<ValId>) {
    match dom {
        IterationDomain::Range {
            start, end, step, ..
        } => {
            collect_used_vals_in_sym_expr(start, out);
            collect_used_vals_in_sym_expr(end, out);
            collect_used_vals_in_sym_expr(step, out);
        }
        IterationDomain::RaggedRange { start, end, .. } => {
            collect_used_vals_in_pure_expr(start, out);
            collect_used_vals_in_pure_expr(end, out);
        }
        IterationDomain::SpanList {
            outer_indices,
            span_count,
            ..
        } => {
            for ix in outer_indices {
                collect_used_vals_in_pure_expr(ix, out);
            }
            collect_used_vals_in_sym_expr(span_count, out);
        }
        IterationDomain::Chained { segments, .. } => {
            for seg in segments {
                collect_used_vals_in_iter_domain(seg, out);
            }
        }
    }
}

fn collect_used_vals_in_law(law: &CertifiedLaw, out: &mut HashSet<ValId>) {
    match law {
        CertifiedLaw::OnlineSoftmaxMerge {
            value_extents,
            pv_value_map,
            sink,
            ..
        } => {
            for ext in value_extents {
                collect_used_vals_in_sym_expr(ext, out);
            }
            if let Some(pv) = pv_value_map {
                for ix in &pv.value_access_map {
                    collect_used_vals_in_pure_expr(ix, out);
                }
                collect_used_vals_in_sym_expr(&pv.head_dim, out);
            }
            if let Some(s) = sink {
                collect_used_vals_in_pure_expr(s, out);
            }
        }
        CertifiedLaw::ScatterReduce { indices, .. } => {
            for ix in indices {
                collect_used_vals_in_pure_expr(ix, out);
            }
        }
        CertifiedLaw::ProductMonoid { components } => {
            for c in components {
                collect_used_vals_in_law(c, out);
            }
        }
        CertifiedLaw::Sum { .. }
        | CertifiedLaw::Prod { .. }
        | CertifiedLaw::Max { .. }
        | CertifiedLaw::Min { .. }
        | CertifiedLaw::BitAnd { .. }
        | CertifiedLaw::BitOr { .. }
        | CertifiedLaw::BitXor { .. }
        | CertifiedLaw::ArgMax { .. }
        | CertifiedLaw::ArgMin { .. }
        | CertifiedLaw::FirstMatch { .. }
        | CertifiedLaw::TopK { .. } => {}
    }
}

fn collect_used_vals_in_prune(prune: &PruneCert, out: &mut HashSet<ValId>) {
    match prune.rule {
        seismic_lang::program::contract::PruneRule::GumbelPhiloxUpperBound {
            base_value,
            bounded_score,
            ..
        } => {
            out.insert(base_value);
            out.insert(bounded_score);
        }
    }
}

fn collect_used_vals_in_block(block: &ComputationBlock, out: &mut HashSet<ValId>) {
    for (_, s) in &block.stmts {
        collect_used_vals_in_stmt(s, out);
    }
    for y in &block.yields {
        collect_used_vals_in_region_value(y, out);
    }
}

fn collect_used_vals_in_pure_expr(expr: &PureExpr, out: &mut HashSet<ValId>) {
    struct Collector<'a>(&'a mut HashSet<ValId>);
    impl IrVisitor for Collector<'_> {
        fn visit_pure_expr(&mut self, expr: &PureExpr) {
            if let PureExpr::Val(v) = *expr {
                self.0.insert(v);
            }
            walk_pure_expr(self, expr);
        }
    }
    Collector(out).visit_pure_expr(expr);
}

fn collect_used_vals_in_region_value(rv: &RegionValue, out: &mut HashSet<ValId>) {
    match rv {
        RegionValue::Scalar(e, _) => collect_used_vals_in_pure_expr(e, out),
        RegionValue::Tensor(_) => {}
        RegionValue::Tuple(items) => {
            for item in items {
                collect_used_vals_in_region_value(item, out);
            }
        }
    }
}

fn collect_used_vals_in_stmt(stmt: &Statement, out: &mut HashSet<ValId>) {
    match stmt {
        Statement::Let { expr, .. } => collect_used_vals_in_pure_expr(expr, out),
        Statement::DivRem { lhs, rhs, .. } => {
            collect_used_vals_in_pure_expr(lhs, out);
            collect_used_vals_in_pure_expr(rhs, out);
        }
        Statement::Load { indices, .. } => {
            for ix in indices {
                collect_used_vals_in_pure_expr(ix, out);
            }
        }
        Statement::Store { indices, value, .. } => {
            for ix in indices {
                collect_used_vals_in_pure_expr(ix, out);
            }
            collect_used_vals_in_pure_expr(value, out);
        }
        Statement::Repack {
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            for ix in src_batch_indices {
                collect_used_vals_in_pure_expr(ix, out);
            }
            if let Some(e) = src_byte_offset {
                collect_used_vals_in_pure_expr(e, out);
            }
            for ix in dst_batch_indices {
                collect_used_vals_in_pure_expr(ix, out);
            }
            if let Some(e) = row_unit {
                collect_used_vals_in_pure_expr(e, out);
            }
            collect_used_vals_in_pure_expr(k_unit, out);
        }
        Statement::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            collect_used_vals_in_pure_expr(cond, out);
            collect_used_vals_in_block(then_block, out);
            collect_used_vals_in_block(else_block, out);
            for (_, tv, ev) in joins {
                collect_used_vals_in_region_value(tv, out);
                collect_used_vals_in_region_value(ev, out);
            }
        }
        Statement::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            collect_used_vals_in_block(cond_block, out);
            collect_used_vals_in_pure_expr(cond, out);
            for (_, _, init, next) in carries {
                collect_used_vals_in_pure_expr(init, out);
                collect_used_vals_in_pure_expr(next, out);
            }
            collect_used_vals_in_block(body, out);
        }
        Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
            for a in axes {
                collect_used_vals_in_iter_domain(a, out);
            }
            collect_used_vals_in_block(body, out);
        }
        Statement::ReduceByIndex {
            iter_domain, body, ..
        } => {
            collect_used_vals_in_iter_domain(iter_domain, out);
            collect_used_vals_in_block(body, out);
        }
        Statement::Reduce {
            iter_domain,
            law,
            pre_prune_body,
            prune,
            element_body,
            ..
        } => {
            collect_used_vals_in_iter_domain(iter_domain, out);
            collect_used_vals_in_law(law, out);
            if let Some(pre) = pre_prune_body {
                collect_used_vals_in_block(pre, out);
            }
            if let Some(cert) = prune {
                collect_used_vals_in_prune(cert, out);
            }
            collect_used_vals_in_block(element_body, out);
        }
        Statement::Contract(spec) => {
            for ax in spec
                .batch_axes
                .iter()
                .chain(&spec.m_axes)
                .chain(&spec.n_axes)
                .chain(&spec.k_axes)
            {
                collect_used_vals_in_sym_expr(&ax.extent, out);
            }
            for ix in &spec.lhs.access_map {
                collect_used_vals_in_pure_expr(ix, out);
            }
            for ix in &spec.rhs.access_map {
                collect_used_vals_in_pure_expr(ix, out);
            }
            if let Some(ep) = &spec.epilogue {
                collect_used_vals_in_block(&ep.body, out);
            }
        }
        Statement::Scan {
            iter_domain,
            law,
            segment_reset,
            state_in,
            tape_outputs,
            checkpoints,
            ..
        } => {
            collect_used_vals_in_iter_domain(iter_domain, out);
            match law {
                RecurrenceLaw::Rank1Affine {
                    key_dim, value_dim, ..
                } => {
                    collect_used_vals_in_sym_expr(key_dim, out);
                    collect_used_vals_in_sym_expr(value_dim, out);
                }
                RecurrenceLaw::DiagonalAffine {
                    state_dim,
                    channel_dim,
                    ..
                } => {
                    collect_used_vals_in_sym_expr(state_dim, out);
                    collect_used_vals_in_sym_expr(channel_dim, out);
                }
                RecurrenceLaw::OrderedStep { step_body, .. } => {
                    collect_used_vals_in_block(step_body, out);
                }
            }
            if let Some(reset) = segment_reset {
                collect_used_vals_in_pure_expr(reset, out);
            }
            for s in state_in {
                collect_used_vals_in_region_value(s, out);
            }
            for tape in tape_outputs {
                for ix in &tape.indices {
                    collect_used_vals_in_pure_expr(ix, out);
                }
            }
            for cp in checkpoints {
                if let Some(stride) = &cp.stride_steps {
                    collect_used_vals_in_sym_expr(stride, out);
                }
            }
        }
        Statement::Check { cond, .. } => collect_used_vals_in_pure_expr(cond, out),
        Statement::Return { value } => collect_used_vals_in_region_value(value, out),
        Statement::Collective {
            elem_count,
            peer_rank,
            ..
        } => {
            collect_used_vals_in_sym_expr(elem_count, out);
            if let Some(pr) = peer_rank {
                collect_used_vals_in_pure_expr(pr, out);
            }
        }
        Statement::RingSignal {
            record,
            lane,
            epoch,
            ..
        }
        | Statement::RingPeek {
            record,
            lane,
            epoch,
            ..
        } => {
            collect_used_vals_in_pure_expr(record, out);
            collect_used_vals_in_pure_expr(lane, out);
            collect_used_vals_in_pure_expr(epoch, out);
        }
        Statement::RingAwait {
            timeout_cycles,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
            ..
        } => {
            if let Some(tc) = timeout_cycles {
                collect_used_vals_in_pure_expr(tc, out);
            }
            collect_used_vals_in_block(&ready_arm.body, out);
            collect_used_vals_in_block(&timed_out_arm.body, out);
            collect_used_vals_in_block(&cancelled_arm.body, out);
            for (_, rv, tv, cv) in joins {
                collect_used_vals_in_region_value(rv, out);
                collect_used_vals_in_region_value(tv, out);
                collect_used_vals_in_region_value(cv, out);
            }
        }
        Statement::RingStream {
            item_count,
            item_body,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
            ..
        } => {
            collect_used_vals_in_sym_expr(item_count, out);
            collect_used_vals_in_block(item_body, out);
            collect_used_vals_in_block(&ready_arm.body, out);
            collect_used_vals_in_block(&timed_out_arm.body, out);
            collect_used_vals_in_block(&cancelled_arm.body, out);
            for (_, rv, tv, cv) in joins {
                collect_used_vals_in_region_value(rv, out);
                collect_used_vals_in_region_value(tv, out);
                collect_used_vals_in_region_value(cv, out);
            }
        }
        Statement::Publish { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => {}
    }
}

fn subst_vals_in_sym_expr(expr: &mut SymExpr, map: &HashMap<ValId, ValId>) {
    match expr {
        SymExpr::Param(v) => {
            if let Some(&rep) = map.get(v) {
                *v = rep;
            }
        }
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            subst_vals_in_sym_expr(a, map);
            subst_vals_in_sym_expr(b, map);
        }
    }
}

fn subst_vals_in_iter_domain(dom: &mut IterationDomain, map: &HashMap<ValId, ValId>) {
    match dom {
        IterationDomain::Range {
            start, end, step, ..
        } => {
            subst_vals_in_sym_expr(start, map);
            subst_vals_in_sym_expr(end, map);
            subst_vals_in_sym_expr(step, map);
        }
        IterationDomain::RaggedRange { start, end, .. } => {
            subst_vals_in_pure_expr(start, map);
            subst_vals_in_pure_expr(end, map);
        }
        IterationDomain::SpanList {
            outer_indices,
            span_count,
            ..
        } => {
            for ix in outer_indices {
                subst_vals_in_pure_expr(ix, map);
            }
            subst_vals_in_sym_expr(span_count, map);
        }
        IterationDomain::Chained { segments, .. } => {
            for seg in segments {
                subst_vals_in_iter_domain(seg, map);
            }
        }
    }
}

fn subst_vals_in_law(law: &mut CertifiedLaw, map: &HashMap<ValId, ValId>) {
    match law {
        CertifiedLaw::OnlineSoftmaxMerge {
            value_extents,
            pv_value_map,
            sink,
            ..
        } => {
            for ext in value_extents {
                subst_vals_in_sym_expr(ext, map);
            }
            if let Some(pv) = pv_value_map {
                for ix in &mut pv.value_access_map {
                    subst_vals_in_pure_expr(ix, map);
                }
                subst_vals_in_sym_expr(&mut pv.head_dim, map);
            }
            if let Some(s) = sink {
                subst_vals_in_pure_expr(s, map);
            }
        }
        CertifiedLaw::ScatterReduce { indices, .. } => {
            for ix in indices {
                subst_vals_in_pure_expr(ix, map);
            }
        }
        CertifiedLaw::ProductMonoid { components } => {
            for c in components {
                subst_vals_in_law(c, map);
            }
        }
        CertifiedLaw::Sum { .. }
        | CertifiedLaw::Prod { .. }
        | CertifiedLaw::Max { .. }
        | CertifiedLaw::Min { .. }
        | CertifiedLaw::BitAnd { .. }
        | CertifiedLaw::BitOr { .. }
        | CertifiedLaw::BitXor { .. }
        | CertifiedLaw::ArgMax { .. }
        | CertifiedLaw::ArgMin { .. }
        | CertifiedLaw::FirstMatch { .. }
        | CertifiedLaw::TopK { .. } => {}
    }
}

fn subst_vals_in_prune(prune: &mut PruneCert, map: &HashMap<ValId, ValId>) {
    match &mut prune.rule {
        seismic_lang::program::contract::PruneRule::GumbelPhiloxUpperBound {
            base_value,
            bounded_score,
            ..
        } => {
            if let Some(&rep) = map.get(base_value) {
                *base_value = rep;
            }
            if let Some(&rep) = map.get(bounded_score) {
                *bounded_score = rep;
            }
        }
    }
}

fn subst_vals_in_pure_expr(expr: &mut PureExpr, map: &HashMap<ValId, ValId>) {
    match expr {
        PureExpr::Val(v) => {
            if let Some(&rep) = map.get(v) {
                *v = rep;
            }
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => subst_vals_in_pure_expr(arg, map),
        PureExpr::Binary { lhs, rhs, .. } => {
            subst_vals_in_pure_expr(lhs, map);
            subst_vals_in_pure_expr(rhs, map);
        }
        PureExpr::Fma { a, b, c, .. } => {
            subst_vals_in_pure_expr(a, map);
            subst_vals_in_pure_expr(b, map);
            subst_vals_in_pure_expr(c, map);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            subst_vals_in_pure_expr(cond, map);
            subst_vals_in_pure_expr(then_val, map);
            subst_vals_in_pure_expr(else_val, map);
        }
        PureExpr::Math { args, .. } => {
            for a in args {
                subst_vals_in_pure_expr(a, map);
            }
        }
    }
}

fn subst_vals_in_region_value(rv: &mut RegionValue, map: &HashMap<ValId, ValId>) {
    match rv {
        RegionValue::Scalar(e, _) => subst_vals_in_pure_expr(e, map),
        RegionValue::Tensor(_) => {}
        RegionValue::Tuple(items) => {
            for item in items {
                subst_vals_in_region_value(item, map);
            }
        }
    }
}

fn subst_vals_in_block(block: &mut ComputationBlock, map: &HashMap<ValId, ValId>) {
    for (_, stmt) in &mut block.stmts {
        subst_vals_in_stmt(stmt, map);
    }
    for y in &mut block.yields {
        subst_vals_in_region_value(y, map);
    }
}

fn subst_vals_in_stmt(stmt: &mut Statement, map: &HashMap<ValId, ValId>) {
    match stmt {
        Statement::Let { expr, .. } => subst_vals_in_pure_expr(expr, map),
        Statement::DivRem { lhs, rhs, .. } => {
            subst_vals_in_pure_expr(lhs, map);
            subst_vals_in_pure_expr(rhs, map);
        }
        Statement::Load { indices, .. } => {
            for ix in indices {
                subst_vals_in_pure_expr(ix, map);
            }
        }
        Statement::Store { indices, value, .. } => {
            for ix in indices {
                subst_vals_in_pure_expr(ix, map);
            }
            subst_vals_in_pure_expr(value, map);
        }
        Statement::Repack {
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            for ix in src_batch_indices {
                subst_vals_in_pure_expr(ix, map);
            }
            if let Some(e) = src_byte_offset {
                subst_vals_in_pure_expr(e, map);
            }
            for ix in dst_batch_indices {
                subst_vals_in_pure_expr(ix, map);
            }
            if let Some(e) = row_unit {
                subst_vals_in_pure_expr(e, map);
            }
            subst_vals_in_pure_expr(k_unit, map);
        }
        Statement::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            subst_vals_in_pure_expr(cond, map);
            subst_vals_in_block(then_block, map);
            subst_vals_in_block(else_block, map);
            for (_, tv, ev) in joins {
                subst_vals_in_region_value(tv, map);
                subst_vals_in_region_value(ev, map);
            }
        }
        Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
            for a in axes {
                subst_vals_in_iter_domain(a, map);
            }
            subst_vals_in_block(body, map);
        }
        Statement::ReduceByIndex {
            iter_domain, body, ..
        } => {
            subst_vals_in_iter_domain(iter_domain, map);
            subst_vals_in_block(body, map);
        }
        Statement::Contract(spec) => {
            for ax in spec
                .batch_axes
                .iter_mut()
                .chain(&mut spec.m_axes)
                .chain(&mut spec.n_axes)
                .chain(&mut spec.k_axes)
            {
                subst_vals_in_sym_expr(&mut ax.extent, map);
            }
            for ix in &mut spec.lhs.access_map {
                subst_vals_in_pure_expr(ix, map);
            }
            for ix in &mut spec.rhs.access_map {
                subst_vals_in_pure_expr(ix, map);
            }
            if let Some(ep) = &mut spec.epilogue {
                subst_vals_in_block(&mut ep.body, map);
            }
        }
        Statement::Reduce {
            iter_domain,
            law,
            pre_prune_body,
            prune,
            element_body,
            ..
        } => {
            subst_vals_in_iter_domain(iter_domain, map);
            subst_vals_in_law(law, map);
            if let Some(pre) = pre_prune_body {
                subst_vals_in_block(pre, map);
            }
            if let Some(cert) = prune {
                subst_vals_in_prune(cert, map);
            }
            subst_vals_in_block(element_body, map);
        }
        Statement::Scan {
            iter_domain,
            law,
            segment_reset,
            state_in,
            tape_outputs,
            checkpoints,
            ..
        } => {
            subst_vals_in_iter_domain(iter_domain, map);
            match law {
                RecurrenceLaw::Rank1Affine {
                    key_dim, value_dim, ..
                } => {
                    subst_vals_in_sym_expr(key_dim, map);
                    subst_vals_in_sym_expr(value_dim, map);
                }
                RecurrenceLaw::DiagonalAffine {
                    state_dim,
                    channel_dim,
                    ..
                } => {
                    subst_vals_in_sym_expr(state_dim, map);
                    subst_vals_in_sym_expr(channel_dim, map);
                }
                RecurrenceLaw::OrderedStep { step_body, .. } => {
                    subst_vals_in_block(step_body, map);
                }
            }
            if let Some(reset) = segment_reset {
                subst_vals_in_pure_expr(reset, map);
            }
            for s in state_in {
                subst_vals_in_region_value(s, map);
            }
            for tape in tape_outputs {
                for ix in &mut tape.indices {
                    subst_vals_in_pure_expr(ix, map);
                }
            }
            for cp in checkpoints {
                if let Some(stride) = &mut cp.stride_steps {
                    subst_vals_in_sym_expr(stride, map);
                }
            }
        }
        Statement::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            subst_vals_in_block(cond_block, map);
            subst_vals_in_pure_expr(cond, map);
            for (_, _, init, next) in carries {
                subst_vals_in_pure_expr(init, map);
                subst_vals_in_pure_expr(next, map);
            }
            subst_vals_in_block(body, map);
        }
        Statement::Check { cond, .. } => subst_vals_in_pure_expr(cond, map),
        Statement::Return { value } => subst_vals_in_region_value(value, map),
        Statement::Collective {
            elem_count,
            peer_rank,
            ..
        } => {
            subst_vals_in_sym_expr(elem_count, map);
            if let Some(pr) = peer_rank {
                subst_vals_in_pure_expr(pr, map);
            }
        }
        Statement::RingSignal {
            record,
            lane,
            epoch,
            ..
        }
        | Statement::RingPeek {
            record,
            lane,
            epoch,
            ..
        } => {
            subst_vals_in_pure_expr(record, map);
            subst_vals_in_pure_expr(lane, map);
            subst_vals_in_pure_expr(epoch, map);
        }
        Statement::RingAwait {
            timeout_cycles,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
            ..
        } => {
            if let Some(tc) = timeout_cycles {
                subst_vals_in_pure_expr(tc, map);
            }
            subst_vals_in_block(&mut ready_arm.body, map);
            subst_vals_in_block(&mut timed_out_arm.body, map);
            subst_vals_in_block(&mut cancelled_arm.body, map);
            for (_, rv, tv, cv) in joins {
                subst_vals_in_region_value(rv, map);
                subst_vals_in_region_value(tv, map);
                subst_vals_in_region_value(cv, map);
            }
        }
        Statement::RingStream {
            item_count,
            item_body,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
            ..
        } => {
            subst_vals_in_sym_expr(item_count, map);
            subst_vals_in_block(item_body, map);
            subst_vals_in_block(&mut ready_arm.body, map);
            subst_vals_in_block(&mut timed_out_arm.body, map);
            subst_vals_in_block(&mut cancelled_arm.body, map);
            for (_, rv, tv, cv) in joins {
                subst_vals_in_region_value(rv, map);
                subst_vals_in_region_value(tv, map);
                subst_vals_in_region_value(cv, map);
            }
        }
        Statement::Publish { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => {}
    }
}

fn remap_direct_scope(
    stmts: &mut [(StmtId, Statement)],
    old_scope: ControlScopeId,
    new_scope: ControlScopeId,
) {
    for (_, stmt) in stmts {
        match stmt {
            Statement::Load { scope, .. }
            | Statement::Store { scope, .. }
            | Statement::Repack { scope, .. }
            | Statement::Publish { scope, .. }
            | Statement::Collective { scope, .. }
            | Statement::RingSignal { scope, .. }
            | Statement::RingAwait { scope, .. }
            | Statement::RingStream { scope, .. }
            | Statement::RingPeek { scope, .. }
            | Statement::RingRetire { scope, .. }
            | Statement::RingDrain { scope, .. } => {
                if *scope == old_scope {
                    *scope = new_scope;
                }
            }
            Statement::Let { .. }
            | Statement::DivRem { .. }
            | Statement::If { .. }
            | Statement::While { .. }
            | Statement::Check { .. }
            | Statement::Return { .. }
            | Statement::ParFor { .. }
            | Statement::SeqFor { .. }
            | Statement::ReduceByIndex { .. }
            | Statement::Contract(_)
            | Statement::Reduce { .. }
            | Statement::Scan { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::{eval_program, InterpArg, InterpTensor};
    use crate::compute::interp::eval_computation;
    use crate::compute::lift::lift_monomorphized_entry;
    use crate::compute::to_loop_ir::lower_computation_to_loop_ir;
    use crate::compute::verify::verify_computation;
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};

    fn lift_src(src: &str, entry: &str, b: StagedBindings, p: PrecisionContract) -> Computation {
        let ast = parse_module(src).expect("parse");
        let checked = check_module(src, &ast).expect("check");
        let mono = monomorphize_entry(&checked, entry, b, p).expect("monomorphize");
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        verify_computation(&lifted.program).expect("verify");
        lifted.program
    }

    #[test]
    fn hoists_col_invariant_reduce_after_col_dependent_load_and_preserves_exact_parity() {
        let src = r#"
fn rms_gather<dim M, dim O, dim H>(
    residual: &[M, H] f32,
    norm:     &[H] f32,
    out_rows: &[O] Index<M>,
    eps:      f32,
    out:      &mut [O, H] f32,
) {
    par for (row, col) in (0..O, 0..H) {
        let r = residual[out_rows[row], col];
        let sq: f32 = reduce(Sum) for k in 0..H {
            let v = residual[out_rows[row], k];
            v * v
        };
        out[row, col] = r * rsqrt(sq / f32(H) + eps) * norm[col];
    }
}
"#;
        let (m, o, h) = (3usize, 5usize, 73usize);
        let prog = lift_src(
            src,
            "rms_gather",
            StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
        );
        let hoisted = hoist_invariant_par_for_program(&prog);
        assert!(
            matches!(hoisted, Cow::Owned(_)),
            "expected col-invariant reduce to hoist"
        );
        verify_computation(&hoisted).expect("hoisted program must verify");

        // Must emit sibling 1D `ParFor(row)` (containing `Reduce`) + 2D `ParFor(row, col)`.
        assert_eq!(hoisted.body.stmts.len(), 2);
        assert!(matches!(
            &hoisted.body.stmts[0].1,
            Statement::ParFor { axes, body, .. }
                if axes.len() == 1
                    && body.stmts.iter().any(|(_, s)| matches!(s, Statement::Reduce { .. }))
        ));
        assert!(matches!(
            &hoisted.body.stmts[1].1,
            Statement::ParFor { axes, .. } if axes.len() == 2
        ));

        let f32_repr = registry::dense(DType::F32);
        let u32_repr = registry::dense(DType::U32);
        let out_rows = vec![2u32, 0, 2, 1, 0];
        let residual: Vec<f32> = (0..m * h).map(|i| ((i as f32) * 0.19).sin()).collect();
        let norm_w: Vec<f32> = (0..h).map(|c| 0.5 + (c as f32) * 0.01).collect();
        let eps = 1e-5_f32;
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::F32(eps.to_bits())),
            InterpArg::Scalar(ReferenceScalar::I32(m as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(o as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(h as i32)),
            InterpArg::Tensor(InterpTensor::from_scalars(
                f32_repr,
                vec![m, h],
                residual
                    .iter()
                    .map(|v| ReferenceScalar::F32(v.to_bits()))
                    .collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                f32_repr,
                vec![h],
                norm_w
                    .iter()
                    .map(|v| ReferenceScalar::F32(v.to_bits()))
                    .collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                u32_repr,
                vec![o],
                out_rows.iter().map(|&v| ReferenceScalar::U32(v)).collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                f32_repr,
                vec![o, h],
                vec![ReferenceScalar::F32(0.0_f32.to_bits()); o * h],
            )),
        ];

        let out_tid = prog
            .params
            .iter()
            .rev()
            .find_map(|p| match *p {
                RegionParam::Tensor(tid) => Some(tid),
                _ => None,
            })
            .expect("out tensor param");

        let r_orig = eval_computation(&prog, &args);
        let r_hoist = eval_computation(&hoisted, &args);
        let lowered = lower_computation_to_loop_ir(&prog).expect("lower");
        let r_low = eval_program(&lowered, &args);

        let t_orig = &r_orig.tensors[&out_tid];
        let t_hoist = &r_hoist.tensors[&out_tid];
        let low_idx = lowered
            .tensors
            .iter()
            .position(|t| t.id == out_tid)
            .expect("out tensor in lowered");
        let t_low = &r_low.tensors[low_idx];

        for i in 0..o * h {
            assert_eq!(t_orig.data[i], t_hoist.data[i]);
            assert_eq!(t_orig.data[i], t_low.data[i]);
        }
    }

    #[test]
    fn zero_trip_inner_range_never_reads_invalid_gather() {
        // When `H == 0` (start == end) and `K > 0`, the original `par for (row, col) in (0..O, 0..0)`
        // executes 0 iterations and NEVER dereferences invalid `out_rows = [999]`.
        // The hoisted program must guard Stage 0 with `0 < H` and never trap!
        let src = r#"
fn zero_trip_gather<dim M, dim O, dim H, dim K>(
    src_buf:  &[M, K] f32,
    out_rows: &[O] Index<M>,
    out:      &mut [O, H] f32,
) {
    par for (row, col) in (0..O, 0..H) {
        let sq: f32 = reduce(Sum) for k in 0..K {
            src_buf[out_rows[row], k]
        };
        out[row, col] = sq;
    }
}
"#;
        let prog = lift_src(
            src,
            "zero_trip_gather",
            StagedBindings::default(),
            PrecisionContract::Exact,
        );
        let hoisted = hoist_invariant_par_for_program(&prog);
        assert!(matches!(hoisted, Cow::Owned(_)));
        verify_computation(&hoisted).expect("guarded hoisted program must verify");
        assert!(
            matches!(hoisted.body.stmts[0].1, Statement::If { .. }),
            "Stage 0 must be guarded by `If(0 < H)` when reduce range `0..K` differs from `0..H`"
        );

        let f32_repr = registry::dense(DType::F32);
        let u32_repr = registry::dense(DType::U32);
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::I32(2)), // M
            InterpArg::Scalar(ReferenceScalar::I32(2)), // O
            InterpArg::Scalar(ReferenceScalar::I32(0)), // H = 0 (zero-trip!)
            InterpArg::Scalar(ReferenceScalar::I32(4)), // K = 4 (non-empty!)
            InterpArg::Tensor(InterpTensor::from_scalars(
                f32_repr,
                vec![2, 4],
                vec![ReferenceScalar::F32(1.0_f32.to_bits()); 8],
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                u32_repr,
                vec![2],
                vec![ReferenceScalar::U32(999), ReferenceScalar::U32(999)], // invalid OOB gather!
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![2, 0], vec![])),
        ];

        // Must NOT panic on invalid gather when H == 0!
        let _ = eval_computation(&hoisted, &args);
        let lowered = lower_computation_to_loop_ir(&prog).expect("lower");
        let _ = eval_program(&lowered, &args);
    }

    #[test]
    fn refuses_hoist_when_load_aliases_written_storage_id() {
        let src = r#"
fn alias_test<dim M, dim H>(
    a: &[M, H] f32,
    b: &mut [M, H] f32,
) {
    par for (row, col) in (0..M, 0..H) {
        let s: f32 = reduce(Sum) for k in 0..H {
            a[row, k]
        };
        b[row, col] = s;
    }
}
"#;
        let mut prog = lift_src(
            src,
            "alias_test",
            StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
        );
        // Force `a` and `b` to share the same `StorageId`.
        let ViewDecl::Physical { view, .. } = prog.views.first().unwrap();
        let first_storage = view.storage;
        for ViewDecl::Physical { view, .. } in &mut prog.views {
            view.storage = first_storage;
        }
        let hoisted = hoist_invariant_par_for_program(&prog);
        assert!(
            matches!(hoisted, Cow::Borrowed(_)),
            "must refuse hoisting when read view shares StorageId with written view"
        );
    }

    #[test]
    fn refuses_hoist_when_reduce_depends_on_inner_axis() {
        let src = r#"
fn col_dependent<dim M, dim H, dim K>(
    x: &[M, H, K] f32,
    out: &mut [M, H] f32,
) {
    par for (row, col) in (0..M, 0..H) {
        let s: f32 = reduce(Sum) for k in 0..K {
            x[row, col, k]
        };
        out[row, col] = s;
    }
}
"#;
        let prog = lift_src(
            src,
            "col_dependent",
            StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
        );
        let hoisted = hoist_invariant_par_for_program(&prog);
        assert!(
            matches!(hoisted, Cow::Borrowed(_)),
            "col-dependent reduce must NOT be hoisted"
        );
    }

    #[test]
    fn hoisted_in_bounds_outer_load_with_matching_reduce_is_unguarded() {
        // Mirrors `dense_expand`'s RMSNorm where `out_rows[row]` is loaded outside
        // `reduce(Sum) for k in 0..H` with symbolic `H`. Because `out_rows[row]` is
        // provably in-bounds of `out_rows: &[O]` (`row in 0..O`) and `reduce` matches
        // `0..H` (0 trips when `H == 0`), Stage 0 is zero-trip safe and MUST NOT emit
        // a spurious `If(0 < H)` guarded-hoist split.
        let src = r#"
fn rms_outer_load<dim M, dim O, dim H>(
    residual: &[M, H] f32,
    norm:     &[H] f32,
    out_rows: &[O] Index<M>,
    eps:      f32,
    out:      &mut [O, H] f32,
) {
    par for (row, col) in (0..O, 0..H) {
        let src_row = out_rows[row];
        let r = residual[src_row, col];
        let sq: f32 = reduce(Sum) for k in 0..H {
            let v = residual[src_row, k];
            v * v
        };
        out[row, col] = r * rsqrt(sq / f32(H) + eps) * norm[col];
    }
}
"#;
        let prog = lift_src(
            src,
            "rms_outer_load",
            StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
        );
        let (hoisted, provenance) = hoist_invariant_par_for_program_with_provenance(&prog);
        assert!(matches!(hoisted, Cow::Owned(_)));
        assert_eq!(provenance.len(), 1);
        assert!(
            !provenance[0].guarded,
            "in-bounds outer load `out_rows[row]` + matching `0..H` reduce must NOT set `guarded = true`"
        );
        verify_computation(&hoisted).expect("unguarded hoisted program must verify");
        assert!(
            matches!(hoisted.body.stmts[0].1, Statement::ParFor { .. }),
            "Stage 0 must be an unguarded `ParFor`, not wrapped in `If(0 < H)`"
        );

        let f32_repr = registry::dense(DType::F32);
        let u32_repr = registry::dense(DType::U32);

        // Zero-trip soundness: even with H == 0 and invalid `out_rows = [999, 999]`,
        // `out_rows[row]` is in-bounds of `out_rows: &[2]` and `reduce(0..0)` never
        // dereferences `residual[999, k]`.
        let zero_trip_args = vec![
            InterpArg::Scalar(ReferenceScalar::F32(1e-5_f32.to_bits())), // eps
            InterpArg::Scalar(ReferenceScalar::I32(2)),                  // M
            InterpArg::Scalar(ReferenceScalar::I32(2)),                  // O
            InterpArg::Scalar(ReferenceScalar::I32(0)),                  // H = 0
            InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![2, 0], vec![])),
            InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![0], vec![])),
            InterpArg::Tensor(InterpTensor::from_scalars(
                u32_repr,
                vec![2],
                vec![ReferenceScalar::U32(999), ReferenceScalar::U32(999)],
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![2, 0], vec![])),
        ];
        let _ = eval_computation(&hoisted, &zero_trip_args);

        // Non-empty parity: matches unhoisted program bit-for-bit.
        let (m, o, h) = (3usize, 4usize, 16usize);
        let out_rows = vec![2u32, 0, 1, 2];
        let residual: Vec<f32> = (0..m * h).map(|i| ((i as f32) * 0.23).cos()).collect();
        let norm_w: Vec<f32> = (0..h).map(|c| 0.7 + (c as f32) * 0.02).collect();
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::F32(1e-5_f32.to_bits())),
            InterpArg::Scalar(ReferenceScalar::I32(m as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(o as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(h as i32)),
            InterpArg::Tensor(InterpTensor::from_scalars(
                f32_repr,
                vec![m, h],
                residual
                    .iter()
                    .map(|v| ReferenceScalar::F32(v.to_bits()))
                    .collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                f32_repr,
                vec![h],
                norm_w
                    .iter()
                    .map(|v| ReferenceScalar::F32(v.to_bits()))
                    .collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                u32_repr,
                vec![o],
                out_rows.iter().map(|&v| ReferenceScalar::U32(v)).collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                f32_repr,
                vec![o, h],
                vec![ReferenceScalar::F32(0.0_f32.to_bits()); o * h],
            )),
        ];
        let out_tid = prog
            .params
            .iter()
            .rev()
            .find_map(|p| match *p {
                RegionParam::Tensor(tid) => Some(tid),
                _ => None,
            })
            .expect("out tensor param");
        let orig_res = eval_computation(&prog, &args);
        let hoist_res = eval_computation(&hoisted, &args);
        assert_eq!(orig_res.tensors[&out_tid].data, hoist_res.tensors[&out_tid].data);
    }

    #[test]
    fn hoisted_indirect_load_outside_reduce_remains_guarded() {
        // Unlike `out_rows[row]` (provably in-bounds of `out_rows: &[O]`), an indirect
        // load `residual[out_rows[row], 0]` outside `reduce(Sum)` is NOT provably in-bounds
        // and MUST remain guarded by `If(0 < H)` so `H == 0` with `out_rows = [999]` never traps.
        let src = r#"
fn indirect_outer_load<dim M, dim O, dim H>(
    residual: &[M, H] f32,
    out_rows: &[O] Index<M>,
    out:      &mut [O, H] f32,
) {
    par for (row, col) in (0..O, 0..H) {
        let base = residual[out_rows[row], 0];
        let sq: f32 = reduce(Sum) for k in 0..H {
            residual[out_rows[row], k] + base
        };
        out[row, col] = sq;
    }
}
"#;
        let prog = lift_src(
            src,
            "indirect_outer_load",
            StagedBindings::default(),
            PrecisionContract::Exact,
        );
        let (hoisted, provenance) = hoist_invariant_par_for_program_with_provenance(&prog);
        assert!(matches!(hoisted, Cow::Owned(_)));
        assert_eq!(provenance.len(), 1);
        assert!(
            provenance[0].guarded,
            "indirect load `residual[out_rows[row], 0]` outside reduce MUST remain guarded"
        );
        verify_computation(&hoisted).expect("guarded hoisted program must verify");
        assert!(matches!(hoisted.body.stmts[0].1, Statement::If { .. }));

        let f32_repr = registry::dense(DType::F32);
        let u32_repr = registry::dense(DType::U32);
        let zero_trip_args = vec![
            InterpArg::Scalar(ReferenceScalar::I32(2)), // M
            InterpArg::Scalar(ReferenceScalar::I32(2)), // O
            InterpArg::Scalar(ReferenceScalar::I32(0)), // H = 0
            InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![2, 0], vec![])),
            InterpArg::Tensor(InterpTensor::from_scalars(
                u32_repr,
                vec![2],
                vec![ReferenceScalar::U32(999), ReferenceScalar::U32(999)],
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![2, 0], vec![])),
        ];
        let _ = eval_computation(&hoisted, &zero_trip_args);
    }
}

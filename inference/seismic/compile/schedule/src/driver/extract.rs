//! LoopIR structural stage extraction, contraction/reduction classification,
//! and pure structural IR walkers.

use std::collections::{HashMap, HashSet};

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::registry::RepresentationKind;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PureBinaryOp, PureExpr, RangeFacts,
    RegionValue, ScopeTree, Stmt, StmtId, SymExpr, TensorDecl, TensorId, TensorRole, ValId,
    WorkDomainId, WorkDomainKind, WorkDomainRecord,
};
use seismic_operand::{
    derive_recipes_for_precision, DecodePlacement, ExecutableOperandRecipe,
    LinearLayoutF2, MmaElem, OperandFormat, TargetCapabilities,
};

use crate::{
    derive_partial_merge_spec, extract_scratch_carriers, factorize_linear_recurrence,
    format_weight_bytes_per_elem, prove_reduction_algebra, split_k_sum_merge,
    target_has_matrix_unit, CarryCarrier, ContractionPlan, ContractionRoofline,
    ContractionStrategy, DispatchGrid, ExecutionMapping, FusionCostModel, FusionStage,
    ReductionAdmissionPolicy, ReductionProofResult, ScheduledNode, ScheduledNodeKind, StageAccess,
    StagePattern, TargetContext, TargetPhysics, ValueResidency,
};

use super::launch::{grid_from_parallel_axes, linearize_parallel_axes};
use super::{ScheduleError, ScheduleProgramOptions};

// ============================================================================
// Structural Stage Representation & Extraction
// ============================================================================

#[derive(Clone, Debug)]
pub(super) struct OuterParallelLoop {
    pub(super) axis: AxisId,
    pub(super) start: SymExpr,
    pub(super) step: SymExpr,
    pub(super) extent: SymExpr,
}

#[derive(Clone, Debug)]
pub(super) struct ExtractedStage {
    pub(super) fusion_stage: FusionStage,
    pub(super) grid: DispatchGrid,
    pub(super) outer_parallel: Vec<OuterParallelLoop>,
    pub(super) has_inner_loop: bool,
    pub(super) delegated_inner_parallel_axes: Vec<(AxisId, SymExpr)>,
    pub(super) writes_loop_local_scratch: bool,
    pub(super) contraction_selection: Option<ContractionPlan>,
    pub(super) reads_tensors: HashSet<TensorId>,
    pub(super) writes_tensors: HashSet<TensorId>,
    pub(super) reads_vals: HashSet<ValId>,
    pub(super) writes_vals: HashSet<ValId>,
    pub(super) has_observable_effect: bool,
    pub(super) primary_output_val: Option<ValId>,
    pub(super) primary_output_tensor: Option<TensorId>,
    pub(super) is_reduction: bool,
}

impl ExtractedStage {
    pub(super) fn enclosing_parallel_count(&self) -> usize {
        self.outer_parallel.len()
    }
}

pub(super) struct ExtractCtx<'a> {
    pub(super) program: &'a LoopProgram,
    pub(super) target: &'a TargetContext,
    pub(super) caps: TargetCapabilities,
    pub(super) options: &'a ScheduleProgramOptions,
    pub(super) mapping: ExecutionMapping,
    pub(super) domain_map: &'a HashMap<WorkDomainId, &'a WorkDomainRecord>,
    pub(super) tensor_map: &'a HashMap<TensorId, &'a TensorDecl>,
    pub(super) scratch_owners: &'a HashMap<TensorId, ControlScopeId>,
    pub(super) scope_tree: &'a ScopeTree,
    pub(super) claimed_domains: HashSet<WorkDomainId>,
    pub(super) eliminated_domains: Vec<(WorkDomainId, String)>,
    pub(super) stages: Vec<ExtractedStage>,
}

/// Collect SSA `ValId`s referenced by a `Stmt::For`'s bounds (`start`, `end`,
/// `step`), `carries` `next_expr`, and `body` — deliberately excluding carry
/// `init_expr`, which is evaluated once before the loop (and in `SplitReduceRole::Merge`
/// rather than `Partial`).
pub(super) fn collect_used_vals_in_for_partial(stmt: &Stmt, out: &mut HashSet<ValId>) {
    fn walk_sym(expr: &SymExpr, out: &mut HashSet<ValId>) {
        match expr {
            SymExpr::Param(v) => {
                out.insert(*v);
            }
            SymExpr::Const(_) | SymExpr::Extent { .. } | SymExpr::Axis(_) => {}
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Min(a, b)
            | SymExpr::Max(a, b) => {
                walk_sym(a, out);
                walk_sym(b, out);
            }
        }
    }
    if let Stmt::For {
        start,
        end,
        step,
        carries,
        body,
        ..
    } = stmt
    {
        walk_sym(start, out);
        walk_sym(end, out);
        walk_sym(step, out);
        for (_, _, _, next_expr) in carries {
            seismic_loop_ir::collect_used_vals_in_expr(next_expr, out);
        }
        for (_, inner) in &body.stmts {
            seismic_loop_ir::collect_used_vals_in_stmt(inner, out);
        }
        for y in &body.yields {
            if let seismic_loop_ir::RegionValue::Scalar(e, _) = y {
                seismic_loop_ir::collect_used_vals_in_expr(e, out);
            }
        }
    } else {
        seismic_loop_ir::collect_used_vals_in_stmt(stmt, out);
    }
}

impl<'a> ExtractCtx<'a> {
    fn domain_kind(&self, id: WorkDomainId) -> WorkDomainKind {
        self.domain_map
            .get(&id)
            .map(|r| r.kind)
            .unwrap_or(WorkDomainKind::StraightLine)
    }

    fn domain_has_side_effect(&self, id: WorkDomainId) -> bool {
        self.domain_map
            .get(&id)
            .is_some_and(|r| r.has_observable_side_effect)
    }

    fn claim_domain(&mut self, id: WorkDomainId, out: &mut Vec<WorkDomainId>) {
        if self.domain_map.contains_key(&id) && self.claimed_domains.insert(id) {
            out.push(id);
        }
    }

    /// Whether a `For` loop can execute in parallel across CTAs/threads without
    /// data races: its work domain is `Parallel` (or explicitly marked `parallel`)
    /// and either it is a flat leaf, contains an extractable contraction/reduce,
    /// or every store in its body either indexes by `axis` or targets a
    /// loop-local `TensorRole::Scratch` tensor (verified via
    /// `LoopProgram::scratch_owner_scopes`) that will be privatized per CTA.
    fn is_effective_parallel(
        &self,
        domain: WorkDomainId,
        axis: AxisId,
        start: &SymExpr,
        end: &SymExpr,
        step: &SymExpr,
        parallel: bool,
        carries_empty: bool,
        body: &Block,
        outer_parallel: &[OuterParallelLoop],
        incoming_facts: &RangeFacts,
    ) -> bool {
        let kind = self.domain_kind(domain);
        let mut facts = incoming_facts.clone();
        facts.record_for_axis(axis, start, end, step, &self.program.tensors);
        // A top-level carry-free static unit loop (`0..1`, e.g. `for layer in 0..F`
        // with `F == 1`) executes at most once and therefore has zero loop-carried
        // dependencies by construction; when it directly wraps a parallel loop,
        // peeling it exposes the inner parallel axis (e.g. `parallel for row in 0..M`).
        let is_unit_parallel_wrapper = outer_parallel.is_empty()
            && carries_empty
            && loop_extent(start, end, step) == SymExpr::Const(1)
            && body.stmts.iter().any(|(_, s)| {
                matches!(
                    s,
                    Stmt::For {
                        parallel: true,
                        ..
                    }
                )
            });
        if is_unit_parallel_wrapper {
            return true;
        }
        (parallel || kind == WorkDomainKind::Parallel)
            && (!block_has_loops(body)
                || block_has_extractable_contraction(
                    body,
                    self.domain_map,
                    self.tensor_map,
                    &self.program.tensors,
                    self.scratch_owners,
                    self.program.body.scope,
                    &facts,
                )
                || block_has_direct_reduce(body, self.domain_map, &self.program.tensors, &facts)
                || stores_reference_axis_or_local_scratch(
                    body,
                    axis,
                    self.tensor_map,
                    self.scratch_owners,
                    self.scope_tree,
                ))
    }

    /// Extract ordered stages from a `Block`, respecting `outer_parallel` axes.
    pub(super) fn extract_block_stages(
        &mut self,
        block: &Block,
        outer_parallel: &[OuterParallelLoop],
    ) -> Result<(), ScheduleError> {
        let mut facts = RangeFacts::default();
        for lp in outer_parallel {
            let end = SymExpr::Add(
                Box::new(lp.start.clone()),
                Box::new(SymExpr::Mul(
                    Box::new(lp.extent.clone()),
                    Box::new(lp.step.clone()),
                )),
            )
            .simplify();
            facts.record_for_axis(lp.axis, &lp.start, &end, &lp.step, &self.program.tensors);
        }
        let logical_deps = seismic_loop_ir::analysis::LogicalDepMap::from_program(self.program);
        self.extract_block_stages_with_facts(block, outer_parallel, &facts, &logical_deps)
    }

    fn extract_block_stages_with_facts(
        &mut self,
        block: &Block,
        outer_parallel: &[OuterParallelLoop],
        incoming_facts: &RangeFacts,
        logical_deps: &seismic_loop_ir::analysis::LogicalDepMap,
    ) -> Result<(), ScheduleError> {
        let mut pending_straight_stmts: Vec<(StmtId, Stmt)> = Vec::new();
        let mut pending_straight_domains: Vec<WorkDomainId> = Vec::new();
        let mut block_facts = incoming_facts.clone();

        // Claim the block's own domain only when it is not a hot Contraction/AssociativeReduce
        // domain (e.g. synthetic empty-body programs dispatch those via `claim_remaining_domains`).
        let block_domain_pending = self.domain_map.contains_key(&block.domain)
            && !self.claimed_domains.contains(&block.domain)
            && !(self.options.effective_admit(self.program.admit) == AdmitContract::Standard
                && matches!(
                    self.domain_kind(block.domain),
                    WorkDomainKind::Contraction | WorkDomainKind::AssociativeReduce
                ));

        let mut attached_block_domain = false;

        for (sid, stmt) in &block.stmts {
            match stmt {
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
                    // Keep top-level sequential `ControlLoop`/`StraightLine` loops
                    // with no hot inner domains inside the enclosing `ControlOrScalar`
                    // block instead of splitting them into separate `[1, 1, 1]` launches
                    // (which severs scalar `ValId`s across launches and wastes dispatches).
                    let kind = self.domain_kind(*domain);
                    let effective_parallel = self.is_effective_parallel(
                        *domain,
                        *axis,
                        start,
                        end,
                        step,
                        *parallel,
                        carries.is_empty(),
                        body,
                        outer_parallel,
                        &block_facts,
                    );
                    let stay_in_control = if !effective_parallel {
                        if outer_parallel.is_empty() {
                            if self.options.effective_admit(self.program.admit) == AdmitContract::Exact {
                                true
                            } else if matches!(
                                kind,
                                WorkDomainKind::ControlLoop | WorkDomainKind::StraightLine
                            ) {
                                let mut inner_domains = Vec::new();
                                collect_block_domains(body, &mut inner_domains);
                                !inner_domains.iter().any(|&d| {
                                    matches!(
                                        self.domain_kind(d),
                                        WorkDomainKind::Contraction
                                            | WorkDomainKind::AssociativeReduce
                                    )
                                })
                            } else {
                                false
                            }
                        } else {
                            // Inside an outer parallel loop:
                            // - A sequential `ControlLoop`/`StraightLine` loop would only be
                            //   extracted as a separate `ExactOrderedParallelOut` launch,
                            //   severing scalar SSA `ValId`s across launches.
                            // - An `AssociativeReduce` whose carries are non-F32 or whose body
                            //   contains nested loops cannot be lowered by `PartitionedReduce`
                            //   (which assumes flat F32 sum/online-softmax); splitting it away
                            //   from its enclosing parallel body severs scalar `If` joins and
                            //   `For` carries across launches (e.g. `packing_bound`).
                            let non_partitionable_reduce = kind == WorkDomainKind::AssociativeReduce
                                && (carries.iter().any(|(_, dt, _, _)| *dt != DType::F32)
                                    || body.stmts.iter().any(|(_, s)| {
                                        matches!(s, Stmt::For { .. } | Stmt::While { .. })
                                    }));
                            let non_wy_sequential_carry = kind == WorkDomainKind::SequentialCarry
                                && (self.domain_has_side_effect(*domain)
                                    || carries.len() != 1
                                    || carries[0].1 != DType::F32
                                    || body.stmts.iter().any(|(_, s)| {
                                        matches!(s, Stmt::For { .. } | Stmt::While { .. })
                                    }));
                            matches!(
                                kind,
                                WorkDomainKind::ControlLoop | WorkDomainKind::StraightLine
                            ) || non_partitionable_reduce
                                || non_wy_sequential_carry
                        }
                    } else if outer_parallel.is_empty()
                        && !pending_straight_stmts.is_empty()
                        && !matches!(
                            kind,
                            WorkDomainKind::Contraction
                                | WorkDomainKind::AssociativeReduce
                                | WorkDomainKind::SequentialCarry
                        )
                    {
                        let mut inner_domains = Vec::new();
                        collect_block_domains(body, &mut inner_domains);
                        let has_hot_inner = inner_domains.iter().any(|&d| {
                            matches!(
                                self.domain_kind(d),
                                WorkDomainKind::Contraction
                                    | WorkDomainKind::AssociativeReduce
                                    | WorkDomainKind::SequentialCarry
                            )
                        });
                        if has_hot_inner {
                            false
                        } else {
                            let mut pending_io = StageIo::default();
                            for (psid, pstmt) in &pending_straight_stmts {
                                pending_io.scan_stmt(*psid, pstmt);
                            }
                            if !pending_io.writes_vals.is_empty()
                                && (!pending_io.writes_tensors.is_empty()
                                    || pending_io.has_atomic
                                    || pending_io.has_check)
                            {
                                let mut for_io = StageIo::default();
                                for_io.scan_stmt(*sid, stmt);
                                let mut visited_extents = HashSet::new();
                                let deferred = std::mem::take(&mut for_io.deferred_syms);
                                for sym in deferred {
                                    for_io.scan_sym_expr(
                                        &sym,
                                        self.tensor_map,
                                        &mut visited_extents,
                                    );
                                }
                                for_io
                                    .reads_vals
                                    .iter()
                                    .any(|v| pending_io.writes_vals.contains(v))
                            } else {
                                false
                            }
                        }
                    } else {
                        false
                    };
                    if stay_in_control {
                        pending_straight_stmts.push((*sid, stmt.clone()));
                        self.claim_domain(*domain, &mut pending_straight_domains);
                        let mut sub = Vec::new();
                        collect_block_domains(body, &mut sub);
                        for d in sub {
                            self.claim_domain(d, &mut pending_straight_domains);
                        }
                        continue;
                    }
                    if !pending_straight_stmts.is_empty() {
                        if block_domain_pending && !attached_block_domain {
                            self.claim_domain(block.domain, &mut pending_straight_domains);
                            attached_block_domain = true;
                        }
                        self.flush_straight_line(
                            block.scope,
                            block.domain,
                            &pending_straight_stmts,
                            &mut pending_straight_domains,
                            outer_parallel,
                        )?;
                        pending_straight_stmts.clear();
                    }
                    let mut extra_domains = Vec::new();
                    if block_domain_pending && !attached_block_domain {
                        self.claim_domain(block.domain, &mut extra_domains);
                        attached_block_domain = true;
                    }
                    self.extract_for_stage(
                        *sid,
                        stmt,
                        outer_parallel,
                        extra_domains,
                        &block_facts,
                        logical_deps,
                    )?;
                }
                Stmt::While {
                    domain,
                    cond_block,
                    body,
                    ..
                } => {
                    if !pending_straight_stmts.is_empty() {
                        if block_domain_pending && !attached_block_domain {
                            self.claim_domain(block.domain, &mut pending_straight_domains);
                            attached_block_domain = true;
                        }
                        self.flush_straight_line(
                            block.scope,
                            block.domain,
                            &pending_straight_stmts,
                            &mut pending_straight_domains,
                            outer_parallel,
                        )?;
                        pending_straight_stmts.clear();
                    }
                    let mut extra = Vec::new();
                    if block_domain_pending && !attached_block_domain {
                        self.claim_domain(block.domain, &mut extra);
                        attached_block_domain = true;
                    }
                    self.extract_while_stage(*sid, stmt, *domain, cond_block, body, outer_parallel, extra)?;
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    // Fold compile-time constant and range-fact-provable boolean
                    // conditions (e.g. `0 == 1`, or `col < 0 || col >= V` when
                    // `0 <= col < S` and `S <= V`) so unreachable branches are
                    // cleanly eliminated instead of forcing fallback stages.
                    if joins.is_empty() {
                        if let Some(const_cond) =
                            block_facts.eval_bool(cond, &self.program.tensors)
                        {
                            let (live_block, dead_block) = if const_cond {
                                (then_block, else_block)
                            } else {
                                (else_block, then_block)
                            };
                            let mut dead_domains = Vec::new();
                            collect_block_domains(dead_block, &mut dead_domains);
                            for d in dead_domains {
                                if self.domain_map.contains_key(&d)
                                    && self.claimed_domains.insert(d)
                                {
                                    self.eliminated_domains.push((
                                        d,
                                        "unreachable constant-condition branch".to_string(),
                                    ));
                                }
                            }
                            if !pending_straight_stmts.is_empty() {
                                if block_domain_pending && !attached_block_domain {
                                    self.claim_domain(block.domain, &mut pending_straight_domains);
                                    attached_block_domain = true;
                                }
                                self.flush_straight_line(
                                    block.scope,
                                    block.domain,
                                    &pending_straight_stmts,
                                    &mut pending_straight_domains,
                                    outer_parallel,
                                )?;
                                pending_straight_stmts.clear();
                            }
                            self.extract_block_stages_with_facts(
                                live_block,
                                outer_parallel,
                                &block_facts,
                                logical_deps,
                            )?;
                            if block_domain_pending && !attached_block_domain {
                                self.claim_domain(block.domain, &mut pending_straight_domains);
                                attached_block_domain = true;
                            }
                            continue;
                        }
                    }
                    // Inside a parallel loop (`!outer_parallel.is_empty()`),
                    // `flush_straight_line` emits `ExactOrderedParallelOut`
                    // which preserves runtime `Stmt::If` intact. At top-level
                    // (`outer_parallel.is_empty()`), flatten `then_block` and
                    // `else_block` only when `joins` is empty and a branch
                    // contains a hot `Contraction`/`AssociativeReduce` domain
                    // (Standard mode forbids hiding those inside `ControlOrScalar`;
                    // `codegen::lower` guards every extracted node with its
                    // enclosing `stmt_if_guards` / `domain_if_guards`). If
                    // `joins` is non-empty on a hot top-level `Stmt::If`, keep
                    // the `Stmt::If` intact inside a `SequentialSingleRoot`
                    // `ExactOrderedParallelOut` stage so `joins` are never dropped.
                    let mut hot_in_if = false;
                    if self.options.effective_admit(self.program.admit) == AdmitContract::Standard
                        && outer_parallel.is_empty()
                    {
                        let mut branch_domains = Vec::new();
                        collect_block_domains(then_block, &mut branch_domains);
                        collect_block_domains(else_block, &mut branch_domains);
                        hot_in_if = branch_domains.iter().any(|&d| {
                            matches!(
                                self.domain_kind(d),
                                WorkDomainKind::Contraction | WorkDomainKind::AssociativeReduce
                            )
                        });
                    }
                    if hot_in_if && joins.is_empty() {
                        if !pending_straight_stmts.is_empty() {
                            if block_domain_pending && !attached_block_domain {
                                self.claim_domain(block.domain, &mut pending_straight_domains);
                                attached_block_domain = true;
                            }
                            self.flush_straight_line(
                                block.scope,
                                block.domain,
                                &pending_straight_stmts,
                                &mut pending_straight_domains,
                                outer_parallel,
                            )?;
                            pending_straight_stmts.clear();
                        }
                        let before_len = self.stages.len();
                        self.extract_block_stages_with_facts(
                            then_block,
                            outer_parallel,
                            &block_facts,
                            logical_deps,
                        )?;
                        self.extract_block_stages_with_facts(
                            else_block,
                            outer_parallel,
                            &block_facts,
                            logical_deps,
                        )?;
                        // Every stage extracted from `then_block` / `else_block` is
                        // guarded at lowering time by `cond` / `!cond` via
                        // `stmt_if_guards`, so propagate `cond`'s `ValId` reads to
                        // those stages so `StageDag` never severs condition producers.
                        let mut cond_io = StageIo::default();
                        cond_io.scan_expr(cond);
                        let mut visited_extents = HashSet::new();
                        let deferred = std::mem::take(&mut cond_io.deferred_syms);
                        for sym in deferred {
                            cond_io.scan_sym_expr(&sym, self.tensor_map, &mut visited_extents);
                        }
                        if !cond_io.reads_vals.is_empty() {
                            for st in &mut self.stages[before_len..] {
                                for &vid in &cond_io.reads_vals {
                                    if !st.writes_vals.contains(&vid) {
                                        st.reads_vals.insert(vid);
                                    }
                                }
                            }
                        }
                        if block_domain_pending && !attached_block_domain {
                            self.claim_domain(block.domain, &mut pending_straight_domains);
                            attached_block_domain = true;
                        }
                    } else if hot_in_if {
                        // Top-level runtime `Stmt::If` with non-empty `joins` and hot
                        // inner domains: keep the `Stmt::If` intact as a single
                        // `SequentialSingleRoot` `ExactOrderedParallelOut` stage so
                        // `joins` are never dropped and `PlanBuilder` admits it.
                        if !pending_straight_stmts.is_empty() {
                            if block_domain_pending && !attached_block_domain {
                                self.claim_domain(block.domain, &mut pending_straight_domains);
                                attached_block_domain = true;
                            }
                            self.flush_straight_line(
                                block.scope,
                                block.domain,
                                &pending_straight_stmts,
                                &mut pending_straight_domains,
                                outer_parallel,
                            )?;
                            pending_straight_stmts.clear();
                        }
                        let mut extra_domains = Vec::new();
                        if block_domain_pending && !attached_block_domain {
                            self.claim_domain(block.domain, &mut extra_domains);
                            attached_block_domain = true;
                        }
                        let mut sub = Vec::new();
                        collect_block_domains(then_block, &mut sub);
                        collect_block_domains(else_block, &mut sub);
                        for d in sub {
                            self.claim_domain(d, &mut extra_domains);
                        }
                        let mut io = StageIo::default();
                        io.scan_stmt(*sid, stmt);
                        let stmts = collect_stmt_ids_from_stmt(*sid, stmt);
                        let grid = grid_from_parallel_axes(outer_parallel, 1);
                        self.push_extracted_stage(
                            extra_domains,
                            ScheduledNodeKind::ExactOrderedParallelOut {
                                stmts,
                                parallel_output_axes: vec![],
                            },
                            grid,
                            outer_parallel,
                            true,
                            32,
                            1,
                            None,
                            io,
                            false,
                        );
                    } else {
                        pending_straight_stmts.push((*sid, stmt.clone()));
                        let mut sub = Vec::new();
                        collect_block_domains(then_block, &mut sub);
                        collect_block_domains(else_block, &mut sub);
                        for d in sub {
                            self.claim_domain(d, &mut pending_straight_domains);
                        }
                    }
                }
                _ => {
                    match stmt {
                        Stmt::Check { cond, .. } => {
                            block_facts.record_check(cond, &self.program.tensors);
                        }
                        Stmt::Let { dst, expr, .. } => {
                            block_facts.record_let(*dst, expr);
                        }
                        _ => {}
                    }
                    pending_straight_stmts.push((*sid, stmt.clone()));
                }
            }
        }

        if !pending_straight_stmts.is_empty() || (block_domain_pending && !attached_block_domain) {
            if block_domain_pending && !attached_block_domain {
                self.claim_domain(block.domain, &mut pending_straight_domains);
            }
            // Only flush if we have statements or unclaimed domains (and avoid creating
            // a redundant empty stage if an earlier stage already covers the block).
            if !pending_straight_stmts.is_empty() || !pending_straight_domains.is_empty() {
                self.flush_straight_line(
                    block.scope,
                    block.domain,
                    &pending_straight_stmts,
                    &mut pending_straight_domains,
                    outer_parallel,
                )?;
            }
        }

        Ok(())
    }

    fn flush_straight_line(
        &mut self,
        scope: ControlScopeId,
        block_domain: WorkDomainId,
        stmts: &[(StmtId, Stmt)],
        domains: &mut Vec<WorkDomainId>,
        outer_parallel: &[OuterParallelLoop],
    ) -> Result<(), ScheduleError> {
        if domains.is_empty() && stmts.is_empty() {
            return Ok(());
        }
        // If there are no new domains to claim and this is just trailing epilogue
        // statements (e.g. Store/Return) after a prior stage in the same parallel nest,
        // attach to a stage only if it has observable effects or writes tensors.
        let mut io = StageIo::default();
        for (sid, st) in stmts {
            io.scan_stmt(*sid, st);
        }
        if domains.is_empty() && io.writes_tensors.is_empty() && io.writes_vals.is_empty() {
            return Ok(());
        }

        let work_domains = std::mem::take(domains);
        let stmt_ids: Vec<StmtId> = stmts.iter().map(|(id, _)| *id).collect();
        if stmt_ids.is_empty() {
            self.record_empty_wrapper_domains(
                work_domains,
                scope,
                outer_parallel,
                "empty structural wrapper block with no statements",
            );
            return Ok(());
        }
        let kind = if !outer_parallel.is_empty() {
            ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: stmt_ids,
                parallel_output_axes: parallel_axis_ids(outer_parallel),
            }
        } else {
            ScheduledNodeKind::ControlOrScalar {
                block: Block {
                    scope,
                    domain: block_domain,
                    params: vec![],
                    stmts: stmts.to_vec(),
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            }
        };

        let grid = grid_from_parallel_axes(outer_parallel, 1);
        let tile_extent = 32u32;
        let has_inner_loop = stmts.iter().any(|(_, s)| match s {
            Stmt::For { .. } | Stmt::While { .. } => true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => block_has_loops(then_block) || block_has_loops(else_block),
            _ => false,
        });
        self.push_extracted_stage(
            work_domains,
            kind,
            grid,
            outer_parallel,
            has_inner_loop,
            tile_extent,
            1,
            None,
            io,
            false,
        );
        Ok(())
    }

    fn extract_for_stage(
        &mut self,
        stmt_id: StmtId,
        stmt: &Stmt,
        outer_parallel: &[OuterParallelLoop],
        mut extra_domains: Vec<WorkDomainId>,
        incoming_facts: &RangeFacts,
        logical_deps: &seismic_loop_ir::analysis::LogicalDepMap,
    ) -> Result<(), ScheduleError> {
        let Stmt::For {
            domain,
            axis,
            start,
            end,
            step,
            parallel,
            carries,
            body,
            ..
        } = stmt
        else {
            unreachable!()
        };

        let kind = self.domain_kind(*domain);
        let effective_parallel = self.is_effective_parallel(
            *domain,
            *axis,
            start,
            end,
            step,
            *parallel,
            carries.is_empty(),
            body,
            outer_parallel,
            incoming_facts,
        );
        let mut body_facts = incoming_facts.clone();
        body_facts.record_for_axis(*axis, start, end, step, &self.program.tensors);
        for (carry_val, _, _, _) in carries {
            body_facts.remove_val(*carry_val);
        }

        // Peel parallel outer loops so inner Contraction / AssociativeReduce /
        // SequentialCarry / multi-stage nests inherit their enclosing parallel axes.
        if effective_parallel {
            let extent = loop_extent(start, end, step);
            let mut next_outer = outer_parallel.to_vec();
            next_outer.push(OuterParallelLoop {
                axis: *axis,
                start: start.simplify(),
                step: step.simplify(),
                extent,
            });

            // Check whether the body contains any inner loops (For or While)
            // and whether it contains an extractable `Contraction` (reachable
            // through parallel loops / constant-folded `If`s, NOT buried inside
            // a sequential `ControlLoop`/`SequentialCarry` where peeling would
            // shatter the sequential body into fragments without emitting a
            // `Contract` node).
            let has_inner_loop = block_has_loops(body);
            let body_has_contraction = block_has_extractable_contraction(
                body,
                self.domain_map,
                self.tensor_map,
                &self.program.tensors,
                self.scratch_owners,
                self.program.body.scope,
                &body_facts,
            );
            let body_has_direct_assoc_reduce = body.stmts.iter().any(|(_, inner)| {
                matches!(
                    inner,
                    Stmt::For { domain: inner_dom, .. }
                        if self.domain_kind(*inner_dom) == WorkDomainKind::AssociativeReduce
                )
            });
            // Peeling a `parallel for` body across a loop-free runtime `Stmt::If`
            // is only sound when no lane-scoped SSA load defined before an
            // `AssociativeReduce` is consumed INSIDE that reduction (which would
            // split the `ValueReplicationScope::Lane` load into an earlier stage,
            // e.g. `token_confidence`'s `let line = rows[row]`).
            let pre_reduce_load_used_in_reduce = {
                let mut pre_loads = HashSet::new();
                let mut flows = false;
                for (_, s) in &body.stmts {
                    let is_reduce = matches!(
                        s,
                        Stmt::For { domain: inner_dom, .. }
                            if self.domain_kind(*inner_dom) == WorkDomainKind::AssociativeReduce
                    );
                    if is_reduce {
                        if !pre_loads.is_empty() {
                            let mut used = HashSet::new();
                            collect_used_vals_in_for_partial(s, &mut used);
                            if used.iter().any(|v| pre_loads.contains(v)) {
                                flows = true;
                                break;
                            }
                        }
                    } else if let Stmt::Load { dst, .. } = s {
                        pre_loads.insert(*dst);
                    } else if !pre_loads.is_empty() {
                        // Transitive SSA closure: any value defined from a
                        // pre-reduce load (e.g. `let y = f(x)` between the load
                        // and the reduction) carries the same lane-scoped taint.
                        let mut used = HashSet::new();
                        seismic_loop_ir::collect_used_vals_in_stmt(s, &mut used);
                        if used.iter().any(|v| pre_loads.contains(v)) {
                            match s {
                                Stmt::Let { dst, .. }
                                | Stmt::DivRem { dst, .. }
                                | Stmt::Atomic { dst_val: dst, .. } => {
                                    pre_loads.insert(*dst);
                                }
                                Stmt::If { joins, .. } => {
                                    for (rp, _, _) in joins {
                                        if let seismic_loop_ir::RegionParam::Scalar(v, _) = *rp {
                                            pre_loads.insert(v);
                                        }
                                    }
                                }
                                Stmt::For { carries, .. } | Stmt::While { carries, .. } => {
                                    for (v, _, _, _) in carries {
                                        pre_loads.insert(*v);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                flows
            };
            let body_has_runtime_if = {
                let mut scan_facts = body_facts.clone();
                body.stmts.iter().any(|(_, s)| match s {
                    Stmt::Check { cond, .. } => {
                        scan_facts.record_check(cond, &self.program.tensors);
                        false
                    }
                    Stmt::Let { dst, expr, .. } => {
                        scan_facts.record_let(*dst, expr);
                        false
                    }
                    Stmt::If {
                        cond,
                        joins,
                        then_block,
                        else_block,
                    } => {
                        (!joins.is_empty()
                            || scan_facts.eval_bool(cond, &self.program.tensors).is_none())
                            && (pre_reduce_load_used_in_reduce
                                || block_has_loops(then_block)
                                || block_has_loops(else_block)
                                || !body_has_direct_assoc_reduce)
                    }
                    _ => false,
                })
            };
            // Peeling a `parallel for` body across sibling stages when an earlier
            // statement defines a non-rematerializable per-iteration
            // (`ValueReplicationScope::Lane`) SSA value consumed by a subsequent
            // nested `parallel for` or `Contraction` loop would give producer and
            // consumer different parallel output axes (`[row]` vs `[row, stream]`).
            // If fusion cannot keep them in one launch, the Lane-scoped SSA value
            // cannot be placed in Global workspace. Cheap uniform/rematerializable
            // `Stmt::Let` bindings (independent of loop axes and non-rematerializable
            // values) are excluded so they do not spuriously veto peeling/fusion.
            let sibling_ssa_flows_into_nested_parallel = {
                let mut sibling_non_remat_vals: HashSet<ValId> = HashSet::new();
                let mut flows = false;
                for (_, s) in &body.stmts {
                    let is_nested_stage_loop = match s {
                        Stmt::For { parallel: true, .. } => true,
                        Stmt::For {
                            domain: inner_dom, ..
                        } => self.domain_kind(*inner_dom) == WorkDomainKind::Contraction,
                        _ => false,
                    };
                    if is_nested_stage_loop && !sibling_non_remat_vals.is_empty() {
                        let mut used = HashSet::new();
                        seismic_loop_ir::collect_used_vals_in_stmt(s, &mut used);
                        if used.iter().any(|v| sibling_non_remat_vals.contains(v)) {
                            flows = true;
                            break;
                        }
                    }
                    // Consume whole-program `LogicalDepMap` read-only (S3.1):
                    // any value defined in `body` whose physical scope is not
                    // `Invocation` (depends on any enclosing or inner parallel
                    // axis, divergent control, loop carry, or opaque/unseen
                    // value) would become an illegal `Lane`-scoped cross-cut
                    // SSA escape and blocks peeling.
                    let record_if_non_remat = |v: ValId, out: &mut HashSet<ValId>| {
                        let dep = logical_deps.val_dep_or_opaque(v);
                        let scope =
                            crate::scratch::derive_physical_scope(&dep, logical_deps, None);
                        if scope != crate::scratch::ValueReplicationScope::Invocation {
                            out.insert(v);
                        }
                    };
                    match s {
                        Stmt::Let { dst, .. }
                        | Stmt::Load { dst, .. }
                        | Stmt::DivRem { dst, .. }
                        | Stmt::Atomic { dst_val: dst, .. } => {
                            record_if_non_remat(*dst, &mut sibling_non_remat_vals);
                        }
                        Stmt::If { joins, .. } => {
                            for (rp, _, _) in joins {
                                if let seismic_loop_ir::RegionParam::Scalar(v, _) = *rp {
                                    record_if_non_remat(v, &mut sibling_non_remat_vals);
                                }
                            }
                        }
                        Stmt::For { carries, .. } | Stmt::While { carries, .. } => {
                            for (v, _, _, _) in carries {
                                record_if_non_remat(*v, &mut sibling_non_remat_vals);
                            }
                        }
                        _ => {}
                    }
                }
                flows
            };
            if has_inner_loop
                && !sibling_ssa_flows_into_nested_parallel
                && (body_has_contraction
                    || (outer_parallel.is_empty() && !body_has_runtime_if))
            {
                self.claim_domain(*domain, &mut extra_domains);
                // Extract inner stages; attach the outer parallel domain(s) to the first
                // stage emitted inside `body`.
                let before_len = self.stages.len();
                self.extract_block_stages_with_facts(body, &next_outer, &body_facts, logical_deps)?;
                if self.stages.len() > before_len && !extra_domains.is_empty() {
                    let first = &mut self.stages[before_len];
                    for wd in extra_domains {
                        if !first.fusion_stage.node.work_domains.contains(&wd) {
                            first.fusion_stage.node.work_domains.push(wd);
                        }
                    }
                } else if !extra_domains.is_empty() {
                    // Fallback if body produced no sub-stages.
                    let mut io = StageIo::default();
                    io.scan_stmt(stmt_id, stmt);
                    let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);
                    let node_kind = ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes: parallel_axis_ids(&next_outer),
                    };
                    let grid = grid_from_parallel_axes(&next_outer, 1);
                    self.push_extracted_stage(
                        extra_domains,
                        node_kind,
                        grid,
                        &next_outer,
                        has_inner_loop,
                        32,
                        1,
                        None,
                        io,
                        false,
                    );
                }
                return Ok(());
            }

            // Leaf parallel loop or outer parallel loop over inner sequential work:
            // emit ExactOrderedParallelOut preserving all enclosing parallel axes.
            self.claim_domain(*domain, &mut extra_domains);
            let mut sub_domains = Vec::new();
            collect_block_domains(body, &mut sub_domains);
            for d in sub_domains {
                self.claim_domain(d, &mut extra_domains);
            }
            let mut io = StageIo::default();
            io.scan_stmt(stmt_id, stmt);
            let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);
            let node_kind = ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes: parallel_axis_ids(&next_outer),
            };
            let delegated_2d_axes = if next_outer.len() == 2
                && self.target.max_threads_per_cta > 1
                && !matches!(next_outer[1].extent, SymExpr::Const(1))
                && *start == SymExpr::Const(0)
            {
                collect_delegatable_inner_parallel_axes(body)
            } else {
                Vec::new()
            };
            let grid = grid_from_parallel_axes(&next_outer, 1);
            self.push_extracted_stage(
                extra_domains,
                node_kind,
                grid,
                &next_outer,
                has_inner_loop,
                32,
                1,
                None,
                io,
                false,
            );
            if !delegated_2d_axes.is_empty() {
                if let Some(last) = self.stages.last_mut() {
                    last.delegated_inner_parallel_axes = delegated_2d_axes;
                }
            }
            return Ok(());
        }

        // Non-parallel loop: dispatch structurally by WorkDomainKind & AdmitContract.
        if self.options.effective_admit(self.program.admit) == AdmitContract::Exact {
            // Exact mode: NEVER reassociate (no Contract / PartitionedReduce / ChunkedWy).
            // Parallel outer axes stay parallel via ExactOrderedParallelOut!
            self.claim_domain(*domain, &mut extra_domains);
            let mut sub_domains = Vec::new();
            collect_block_domains(body, &mut sub_domains);
            for d in sub_domains {
                self.claim_domain(d, &mut extra_domains);
            }
            let mut io = StageIo::default();
            io.scan_stmt(stmt_id, stmt);
            let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);
            let (node_kind, grid) = if !outer_parallel.is_empty() {
                (
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes: parallel_axis_ids(outer_parallel),
                    },
                    grid_from_parallel_axes(outer_parallel, 1),
                )
            } else {
                (
                    ScheduledNodeKind::ControlOrScalar {
                        block: Block {
                            scope: body.scope,
                            domain: *domain,
                            params: vec![],
                            stmts: vec![(stmt_id, stmt.clone())],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                    },
                    DispatchGrid::Direct([
                        SymExpr::Const(1),
                        SymExpr::Const(1),
                        SymExpr::Const(1),
                    ]),
                )
            };
            self.push_extracted_stage(
                extra_domains,
                node_kind,
                grid,
                outer_parallel,
                true,
                32,
                1,
                None,
                io,
                false,
            );
            return Ok(());
        }

        // Standard mode:
        match kind {
            WorkDomainKind::Contraction => {
                // `ScheduledNodeKind::Contract` (both MMA and quantized recipes)
                // assumes a zero-based unit-step reduction domain (`k = 0..K step 1`).
                // Decline `ScheduledNodeKind::Contract` for ANY operand (dense or
                // quantized) when `k` has a non-zero start or non-unit step, routing
                // through `emit_associative_reduce_stage` which honors `start`/`step`.
                let nonstandard_k =
                    start.simplify() != SymExpr::Const(0) || step.simplify() != SymExpr::Const(1);
                if !nonstandard_k
                    && is_valid_contraction_for(carries, body)
                    && contraction_operands_are_2d(body, self.tensor_map)
                {
                    self.emit_contraction_stage(
                        stmt_id,
                        stmt,
                        *domain,
                        body,
                        outer_parallel,
                        extra_domains,
                    )
                } else {
                    // Non-standard reductions (e.g. `carries.len() != 1`, self-product
                    // `fma(x, x, acc)` / `x * x + acc` like RMS/variance sum-of-squares,
                    // or non-2D operand contractions) are NEVER misclassified as 2D
                    // `ScheduledNodeKind::Contract`.
                    self.emit_associative_reduce_stage(
                        stmt_id,
                        stmt,
                        *domain,
                        carries,
                        body,
                        outer_parallel,
                        extra_domains,
                    )
                }
            }
            WorkDomainKind::AssociativeReduce => {
                self.emit_associative_reduce_stage(
                    stmt_id,
                    stmt,
                    *domain,
                    carries,
                    body,
                    outer_parallel,
                    extra_domains,
                )
            }
            WorkDomainKind::SequentialCarry => {
                self.emit_sequential_carry_stage(
                    stmt_id,
                    stmt,
                    *domain,
                    carries,
                    body,
                    outer_parallel,
                    extra_domains,
                )
            }
            WorkDomainKind::ControlLoop | WorkDomainKind::StraightLine | WorkDomainKind::Parallel => {
                // Check whether an outer sequential `ControlLoop` with no carries,
                // no forbidden control/effects, a direct top-level `AssociativeReduce`,
                // and every store (and any read of a written tensor) strictly indexed
                // by `axis` (zero un-indexed loop-private scratch) can be dissolved
                // into independent inner stages inheriting `axis` as an outer parallel
                // axis. This separates inner wide reductions from trailing pointwise
                // loops so each gets full GPU parallelism.
                let has_direct_top_assoc_reduce = body.stmts.iter().any(|(_, s)| {
                    matches!(
                        s,
                        Stmt::For { domain: inner_dom, .. }
                            if self.domain_kind(*inner_dom) == WorkDomainKind::AssociativeReduce
                    )
                });
                let can_dissolve_outer_control_loop = outer_parallel.is_empty()
                    && carries.is_empty()
                    && *start == SymExpr::Const(0)
                    && *step == SymExpr::Const(1)
                    && body.yields.is_empty()
                    && body.local_scratches.is_empty()
                    && has_direct_top_assoc_reduce
                    && !block_has_forbidden_dissolve_stmts(body)
                    && (end.simplify() == SymExpr::Const(1)
                        || control_loop_iterations_are_independent(body, *axis));
                if can_dissolve_outer_control_loop {
                    let extent = loop_extent(start, end, step);
                    let next_outer = vec![OuterParallelLoop {
                        axis: *axis,
                        start: start.simplify(),
                        step: step.simplify(),
                        extent,
                    }];
                    self.claim_domain(*domain, &mut extra_domains);
                    let before_len = self.stages.len();
                    self.extract_block_stages_with_facts(body, &next_outer, &body_facts, logical_deps)?;
                    if self.stages.len() > before_len && !extra_domains.is_empty() {
                        let first = &mut self.stages[before_len];
                        for wd in extra_domains {
                            if !first.fusion_stage.node.work_domains.contains(&wd) {
                                first.fusion_stage.node.work_domains.push(wd);
                            }
                        }
                    }
                    return Ok(());
                }

                // Never dissolve other sequential `ControlLoop`s into separate extracted
                // launches: doing so drops the loop header, induction variable, and
                // loop-carried state (e.g. `for row in 0..M` / `for span in 0..R` in
                // `attention_rows`). Keep the loop intact; when it contains hot inner
                // domains (`Contraction` / `AssociativeReduce`) in Standard mode,
                // emit `ExactOrderedParallelOut` so `PlanBuilder` admits it without
                // severing enclosing sequential control flow.
                let mut inner_domains = Vec::new();
                collect_block_domains(body, &mut inner_domains);
                let has_inner_hot = inner_domains.iter().any(|&d| {
                    matches!(
                        self.domain_kind(d),
                        WorkDomainKind::Contraction | WorkDomainKind::AssociativeReduce
                    )
                });
                self.claim_domain(*domain, &mut extra_domains);
                for d in inner_domains {
                    self.claim_domain(d, &mut extra_domains);
                }
                let mut io = StageIo::default();
                io.scan_stmt(stmt_id, stmt);
                let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);

                // When inside an outer parallel nest (e.g. after dissolving an outer
                // `for row in 0..O`), a flat inner pointwise loop (`for token in 0..V`)
                // whose iterations are provably independent (no carries, no inner loops,
                // every store indexed by `axis`, no reads of any tensor it writes) can
                // be promoted to an additional parallel output axis so it schedules on
                // a full 2D grid instead of serializing V iterations per CTA.
                let can_promote_inner_pointwise = !outer_parallel.is_empty()
                    && carries.is_empty()
                    && *start == SymExpr::Const(0)
                    && *step == SymExpr::Const(1)
                    && !has_inner_hot
                    && !block_has_loops(body)
                    && body.yields.is_empty()
                    && body.local_scratches.is_empty()
                    && !block_has_forbidden_dissolve_stmts(body)
                    && inner_pointwise_loop_is_independent(body, *axis);
                if can_promote_inner_pointwise {
                    let extent = loop_extent(start, end, step);
                    let mut next_outer = outer_parallel.to_vec();
                    next_outer.push(OuterParallelLoop {
                        axis: *axis,
                        start: start.simplify(),
                        step: step.simplify(),
                        extent,
                    });
                    let node_kind = ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes: parallel_axis_ids(&next_outer),
                    };
                    let grid = grid_from_parallel_axes(&next_outer, 1);
                    self.push_extracted_stage(
                        extra_domains,
                        node_kind,
                        grid,
                        &next_outer,
                        false,
                        32,
                        1,
                        None,
                        io,
                        false,
                    );
                    return Ok(());
                }

                let promoted_outer_loop = outer_parallel.is_empty()
                    && has_inner_hot
                    && carries.is_empty()
                    && *start == SymExpr::Const(0)
                    && *step == SymExpr::Const(1)
                    && !matches!(end, SymExpr::Const(1))
                    && sequential_loop_is_independently_promotable(
                        body,
                        *axis,
                        self.tensor_map,
                        self.scratch_owners,
                        self.scope_tree,
                    );
                let node_kind = if !outer_parallel.is_empty() {
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes: parallel_axis_ids(outer_parallel),
                    }
                } else if promoted_outer_loop {
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes: vec![axis.0],
                    }
                } else if has_inner_hot {
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes: vec![],
                    }
                } else {
                    ScheduledNodeKind::ControlOrScalar {
                        block: Block {
                            scope: body.scope,
                            domain: *domain,
                            params: vec![],
                            stmts: vec![(stmt_id, stmt.clone())],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                    }
                };
                let grid = if promoted_outer_loop {
                    DispatchGrid::Direct([end.clone(), SymExpr::Const(1), SymExpr::Const(1)])
                } else {
                    grid_from_parallel_axes(outer_parallel, 1)
                };
                self.push_extracted_stage(
                    extra_domains,
                    node_kind,
                    grid,
                    outer_parallel,
                    true,
                    32,
                    1,
                    None,
                    io,
                    false,
                );
                Ok(())
            }
        }
    }

    fn extract_while_stage(
        &mut self,
        stmt_id: StmtId,
        stmt: &Stmt,
        domain: WorkDomainId,
        cond_block: &Block,
        body: &Block,
        outer_parallel: &[OuterParallelLoop],
        mut extra_domains: Vec<WorkDomainId>,
    ) -> Result<(), ScheduleError> {
        self.claim_domain(domain, &mut extra_domains);
        let mut sub_domains = Vec::new();
        collect_block_domains(cond_block, &mut sub_domains);
        collect_block_domains(body, &mut sub_domains);
        // Never flatten a `Stmt::While` into top-level linear stages (that destroys
        // the loop back-edge and condition!). Keep the entire `Stmt::While` intact;
        // when it contains hot inner domains in Standard mode or sits inside outer
        // parallel loops, emit `ExactOrderedParallelOut` so `PlanBuilder` admits it
        // without severing control flow.
        let has_inner_hot = self.options.effective_admit(self.program.admit)
            == AdmitContract::Standard
            && sub_domains.iter().any(|&d| {
                matches!(
                    self.domain_kind(d),
                    WorkDomainKind::Contraction | WorkDomainKind::AssociativeReduce
                )
            });
        for d in sub_domains {
            self.claim_domain(d, &mut extra_domains);
        }
        let mut io = StageIo::default();
        io.scan_stmt(stmt_id, stmt);
        let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);
        let node_kind = if !outer_parallel.is_empty() {
            ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes: parallel_axis_ids(outer_parallel),
            }
        } else if has_inner_hot {
            ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes: vec![],
            }
        } else {
            ScheduledNodeKind::ControlOrScalar {
                block: Block {
                    scope: body.scope,
                    domain,
                    params: vec![],
                    stmts: vec![(stmt_id, stmt.clone())],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            }
        };
        let grid = grid_from_parallel_axes(outer_parallel, 1);
        self.push_extracted_stage(
            extra_domains,
            node_kind,
            grid,
            outer_parallel,
            true,
            32,
            1,
            None,
            io,
            false,
        );
        Ok(())
    }

    fn emit_contraction_stage(
        &mut self,
        stmt_id: StmtId,
        stmt: &Stmt,
        domain: WorkDomainId,
        body: &Block,
        outer_parallel: &[OuterParallelLoop],
        mut work_domains: Vec<WorkDomainId>,
    ) -> Result<(), ScheduleError> {
        self.claim_domain(domain, &mut work_domains);
        let mut sub_domains = Vec::new();
        collect_block_domains(body, &mut sub_domains);
        for d in sub_domains {
            self.claim_domain(d, &mut work_domains);
        }

        let mut io = StageIo::default();
        io.scan_stmt(stmt_id, stmt);
        let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);

        // Identify operand tensors loaded inside this contraction (preserving deterministic order)
        // for recipe derivation, and classify `ContractionOperandKind` strictly from the two
        // multiplicative FMA/Mul-Add inputs (never from auxiliary loads or encounter order).
        let operand_tensors = resolve_contraction_operand_tensors(body, self.tensor_map);
        let operand_format = if let Some(pair) = collect_fma_multiplicand_pair(body, stmt) {
            self.infer_contraction_operand_format(&[pair.lhs, pair.rhs])?
        } else if body.stmts.is_empty() {
            // Synthetic empty-body LoopProgram with declared Input tensors only.
            self.infer_contraction_operand_format(&operand_tensors)?
        } else {
            // Unresolved FMA multiplicand provenance in a non-empty body:
            // never fall back to all `operand_tensors` (which may contain
            // auxiliary quantized/F16 loads); use conservative F32 fallback.
            OperandFormat::from_registry_name("f32")
                .map_err(|detail| ScheduleError::ContractionStrategy { detail })?
        };
        let roofline = ContractionRoofline::from_physics(&self.options.physics, &operand_format);
        // `MatrixUnit` MMA lowers over the operands' physical `K` dimension
        // (`extents.last()`); decline `MatrixUnit` if the source reduction loop's
        // `end` does not match every operand's physical `K`, routing through
        // `StreamingVector` / dense FMA which honors `k_end` directly.
        let k_matches_physical = match stmt {
            Stmt::For { end, .. } => {
                let check_tensors: Vec<TensorId> =
                    if let Some(pair) = collect_fma_multiplicand_pair(body, stmt) {
                        vec![pair.lhs, pair.rhs]
                    } else {
                        operand_tensors.clone()
                    };
                let phys_ks: Option<Vec<&SymExpr>> = check_tensors
                    .iter()
                    .map(|tid| self.tensor_map.get(tid).and_then(|d| d.view.extents.last()))
                    .collect();
                phys_ks
                    .is_some_and(|ks| contraction_k_matches_physical(end, ks))
            }
            _ => true,
        };
        let (selection, recipes) = self.plan_and_derive_contraction(
            &operand_tensors,
            &operand_format,
            roofline,
            k_matches_physical,
        )?;
        let (tile_m, tile_n, tile_k, stages, use_cp_async, streaming_loads, smem_swizzle) =
            contraction_tile_params(&selection, &operand_format, self.target, self.caps);

        let is_2d_mma_tile =
            recipes.iter().any(|(_, r)| r.mma().is_some()) && tile_m > 1 && tile_n > 1;
        let node_kind = ScheduledNodeKind::Contract {
            stmts,
            recipes,
            tile_m,
            tile_n,
            tile_k,
            stages,
            use_cp_async,
            streaming_loads,
            smem_swizzle,
        };
        let grid = if outer_parallel.len() >= 2 {
            let n = outer_parallel.len();
            let row_ext = outer_parallel[n - 2].extent.clone();
            let col_ext = outer_parallel[n - 1].extent.clone();
            let z_dim = linearize_parallel_axes(&outer_parallel[..n - 2]);
            if is_2d_mma_tile {
                DispatchGrid::Direct([
                    SymExpr::CeilDiv(
                        Box::new(col_ext),
                        Box::new(SymExpr::Const(i64::from(tile_n))),
                    ),
                    SymExpr::CeilDiv(
                        Box::new(row_ext),
                        Box::new(SymExpr::Const(i64::from(tile_m))),
                    ),
                    z_dim,
                ])
            } else {
                // 2D+ contraction grid: ctaid_x = output column (innermost axis `n - 1`),
                // ctaid_y = batch row (second-innermost axis `n - 2`),
                // ctaid_z = linearized outer batch/group axes (`..n - 2`).
                DispatchGrid::Direct([col_ext, row_ext, z_dim])
            }
        } else {
            grid_from_parallel_axes(outer_parallel, tile_n.max(1))
        };
        let carry_val = match stmt {
            Stmt::For { carries, .. } => carries.first().map(|(vid, ..)| *vid),
            _ => None,
        };
        self.push_extracted_stage(
            work_domains,
            node_kind,
            grid,
            outer_parallel,
            true,
            tile_n.max(1),
            self.options.split_k,
            Some(selection),
            io,
            false,
        );
        if let Some(vid) = carry_val {
            if let Some(last) = self.stages.last_mut() {
                last.primary_output_val = Some(vid);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_associative_reduce_stage(
        &mut self,
        stmt_id: StmtId,
        stmt: &Stmt,
        domain: WorkDomainId,
        carries: &[(ValId, DType, PureExpr, PureExpr)],
        body: &Block,
        outer_parallel: &[OuterParallelLoop],
        mut work_domains: Vec<WorkDomainId>,
    ) -> Result<(), ScheduleError> {
        self.claim_domain(domain, &mut work_domains);
        let mut sub_domains = Vec::new();
        collect_block_domains(body, &mut sub_domains);
        for d in sub_domains {
            self.claim_domain(d, &mut work_domains);
        }

        let mut io = StageIo::default();
        io.scan_stmt(stmt_id, stmt);
        let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);

        let mut carriers: Vec<CarryCarrier> = carries
            .iter()
            .map(|(val, dtype, init, next)| CarryCarrier::Ssa {
                val: *val,
                dtype: *dtype,
                init: init.clone(),
                next: next.clone(),
            })
            .collect();
        if carriers.is_empty() {
            if let Stmt::For { axis, .. } = stmt {
                carriers = extract_scratch_carriers(*axis, body, self.program, self.scratch_owners);
            }
        }

        // Constructive, admission-gated algebraic proof (replaces syntactic pattern matching).
        // Fails closed to exact ordered execution whenever no exact algebraic law is proven.
        // Gate `PartitionedReduce` on 1D (or 0D) outer parallel nests (`outer_parallel.len() <= 1`,
        // e.g. row-cooperative `rms_norm` / `softmax`): 2D+ per-element carry loops (e.g.
        // `vision_linear` multi-row bias sum inside `[M, N]`) remain `ExactOrderedParallelOut`
        // so they do not force an unnecessary launch cut after `Contract`.
        let admission =
            ReductionAdmissionPolicy::from(self.options.effective_admit(self.program.admit));
        let (node_kind, is_associative_reduce) = if outer_parallel.len() <= 1 {
            match prove_reduction_algebra(body, &carriers, admission) {
                ReductionProofResult::Proven(proof) => {
                    let merge = derive_partial_merge_spec(
                        &proof,
                        SymExpr::Const(1),
                        ValueResidency::Register,
                    );
                    (ScheduledNodeKind::PartitionedReduce { stmts, merge }, true)
                }
                ReductionProofResult::OrderedOnly { .. } => (
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes: parallel_axis_ids(outer_parallel),
                    },
                    false,
                ),
            }
        } else {
            (
                ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts,
                    parallel_output_axes: parallel_axis_ids(outer_parallel),
                },
                false,
            )
        };
        let grid = grid_from_parallel_axes(outer_parallel, 1);
        self.push_extracted_stage(
            work_domains,
            node_kind,
            grid,
            outer_parallel,
            true,
            32,
            1,
            None,
            io,
            is_associative_reduce,
        );
        if let Some((vid, ..)) = carries.first() {
            if let Some(last) = self.stages.last_mut() {
                last.primary_output_val = Some(*vid);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_sequential_carry_stage(
        &mut self,
        stmt_id: StmtId,
        stmt: &Stmt,
        domain: WorkDomainId,
        carries: &[(ValId, DType, PureExpr, PureExpr)],
        body: &Block,
        outer_parallel: &[OuterParallelLoop],
        mut work_domains: Vec<WorkDomainId>,
    ) -> Result<(), ScheduleError> {
        let has_side_effect = self.domain_has_side_effect(domain);

        // Attempt constructive algebraic linear-recurrence factorization (WY block transfer).
        // Only unit-step F32 single-carry loops are sound for `ChunkedWy`; non-unit steps
        // or non-F32 carries fall through to exact ordered execution below.
        let wy_step_ok = matches!(
            stmt,
            Stmt::For {
                step: SymExpr::Const(1),
                ..
            }
        );
        if !has_side_effect && wy_step_ok && carries.len() == 1 {
            let (state_val, dtype, _init, next_expr) = &carries[0];
            if *dtype == DType::F32 {
                let body_for_factor = if body.yields.is_empty() {
                    let mut cloned = body.clone();
                    cloned
                        .yields
                        .push(RegionValue::Scalar(next_expr.clone(), *dtype));
                    cloned
                } else {
                    body.clone()
                };
                if let Some(factorization) =
                    factorize_linear_recurrence(&body_for_factor, *state_val, has_side_effect)
                {
                    self.claim_domain(domain, &mut work_domains);
                    let mut sub_domains = Vec::new();
                    collect_block_domains(body, &mut sub_domains);
                    for d in sub_domains {
                        // ChunkedWy requires all claimed domains to be side-effect-free.
                        if !self.domain_has_side_effect(d) {
                            self.claim_domain(d, &mut work_domains);
                        }
                    }
                    let mut io = StageIo::default();
                    io.scan_stmt(stmt_id, stmt);
                    let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);
                    let node_kind = ScheduledNodeKind::ChunkedWy {
                        stmts,
                        chunk_size: self.options.wy_chunk_size,
                        factorization,
                    };
                    let grid = grid_from_parallel_axes(outer_parallel, 1);
                    self.push_extracted_stage(
                        work_domains,
                        node_kind,
                        grid,
                        outer_parallel,
                        true,
                        self.options.wy_chunk_size,
                        1,
                        None,
                        io,
                        false,
                    );
                    return Ok(());
                }
            }
        }

        // Not algebraically factorizable (side effect, nonlinear, rank >= 2, or multi-carry):
        // keep the entire sequential carry loop intact (never flatten the body into
        // top-level linear stages, which would destroy the loop back-edge!).
        let mut inner_domains = Vec::new();
        collect_block_domains(body, &mut inner_domains);
        let has_inner_hot = self.options.effective_admit(self.program.admit)
            == AdmitContract::Standard
            && inner_domains.iter().any(|&d| {
                matches!(
                    self.domain_kind(d),
                    WorkDomainKind::Contraction | WorkDomainKind::AssociativeReduce
                )
            });

        self.claim_domain(domain, &mut work_domains);
        for d in inner_domains {
            self.claim_domain(d, &mut work_domains);
        }
        let mut io = StageIo::default();
        io.scan_stmt(stmt_id, stmt);
        let stmts = collect_stmt_ids_from_stmt(stmt_id, stmt);
        let node_kind = if !outer_parallel.is_empty() {
            ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes: parallel_axis_ids(outer_parallel),
            }
        } else if has_inner_hot {
            ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes: vec![],
            }
        } else {
            ScheduledNodeKind::ControlOrScalar {
                block: Block {
                    scope: body.scope,
                    domain,
                    params: vec![],
                    stmts: vec![(stmt_id, stmt.clone())],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            }
        };
        let grid = grid_from_parallel_axes(outer_parallel, 1);
        self.push_extracted_stage(
            work_domains,
            node_kind,
            grid,
            outer_parallel,
            true,
            32,
            1,
            None,
            io,
            false,
        );
        Ok(())
    }

    /// Account for any `WorkDomainRecord` in `program.work_domains` not attached to an
    /// AST statement (e.g. synthetic test programs with empty blocks).
    pub(super) fn claim_remaining_domains(&mut self) -> Result<(), ScheduleError> {
        let unclaimed: Vec<WorkDomainRecord> = self
            .program
            .work_domains
            .iter()
            .filter(|d| !self.claimed_domains.contains(&d.id))
            .cloned()
            .collect();

        for rec in unclaimed {
            self.claimed_domains.insert(rec.id);
            // In a real (non-empty) program, any work domain not attached to a live AST
            // statement was pruned by Loop IR optimization or static dead-branch folding:
            // record it as an eliminated wrapper domain instead of spawning a dead GPU launch.
            if !self.program.body.stmts.is_empty() {
                self.record_empty_wrapper_domains(
                    vec![rec.id],
                    ControlScopeId(0),
                    &[],
                    "pruned or dead work domain with no statements in program body",
                );
                continue;
            }
            let grid = DispatchGrid::Direct([
                SymExpr::Const(1),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]);
            match (self.options.effective_admit(self.program.admit), rec.kind) {
                (AdmitContract::Standard, WorkDomainKind::Contraction) => {
                    let operand_tensors: Vec<TensorId> = self
                        .program
                        .tensors
                        .iter()
                        .filter(|t| matches!(t.role, TensorRole::Input | TensorRole::InOut))
                        .map(|t| t.id)
                        .collect();
                    if operand_tensors.is_empty() {
                        return Err(ScheduleError::PlanBuild {
                            detail: format!(
                                "Contraction domain {:?} has no operand tensors to derive recipes",
                                rec.id
                            ),
                        });
                    }
                    let all_2d = operand_tensors.iter().all(|tid| {
                        self.tensor_map
                            .get(tid)
                            .is_some_and(|d| d.view.extents.len() == 2)
                    });
                    if !all_2d {
                        let merge = split_k_sum_merge(
                            SymExpr::Const(1),
                            ValueResidency::Register,
                            DType::F32,
                        );
                        self.push_extracted_stage(
                            vec![rec.id],
                            ScheduledNodeKind::PartitionedReduce {
                                stmts: vec![],
                                merge,
                            },
                            grid,
                            &[],
                            true,
                            32,
                            1,
                            None,
                            StageIo::default(),
                            true,
                        );
                        continue;
                    }
                    let operand_format = self.infer_contraction_operand_format(&operand_tensors)?;
                    let roofline = ContractionRoofline::from_physics(&self.options.physics, &operand_format);
                    let (selection, recipes) = self.plan_and_derive_contraction(
                        &operand_tensors,
                        &operand_format,
                        roofline,
                        true,
                    )?;
                    let (tile_m, tile_n, tile_k, stages, use_cp_async, streaming_loads, smem_swizzle) =
                        contraction_tile_params(&selection, &operand_format, self.target, self.caps);
                    self.push_extracted_stage(
                        vec![rec.id],
                        ScheduledNodeKind::Contract {
                            stmts: vec![],
                            recipes,
                            tile_m,
                            tile_n,
                            tile_k,
                            stages,
                            use_cp_async,
                            streaming_loads,
                            smem_swizzle,
                        },
                        grid,
                        &[],
                        true,
                        tile_n.max(1),
                        self.options.split_k,
                        Some(selection),
                        StageIo::default(),
                        false,
                    );
                }
                (AdmitContract::Standard, WorkDomainKind::AssociativeReduce) => {
                    let merge =
                        split_k_sum_merge(SymExpr::Const(1), ValueResidency::Register, DType::F32);
                    self.push_extracted_stage(
                        vec![rec.id],
                        ScheduledNodeKind::PartitionedReduce {
                            stmts: vec![],
                            merge,
                        },
                        grid,
                        &[],
                        true,
                        32,
                        1,
                        None,
                        StageIo::default(),
                        true,
                    );
                }
                (_, WorkDomainKind::Parallel) => {
                    self.record_empty_wrapper_domains(
                        vec![rec.id],
                        ControlScopeId(0),
                        &[],
                        "empty parallel wrapper domain with no direct statements",
                    );
                }
                _ => {
                    self.push_extracted_stage(
                        vec![rec.id],
                        ScheduledNodeKind::ControlOrScalar {
                            block: Block {
                                scope: ControlScopeId(0),
                                domain: rec.id,
                                params: vec![],
                                stmts: vec![],
                                yields: vec![],
                                local_scratches: Vec::new(),
                            },
                        },
                        grid,
                        &[],
                        false,
                        32,
                        1,
                        None,
                        StageIo::default(),
                        false,
                    );
                }
            }
        }
        Ok(())
    }

    /// Account for structural wrapper domains that carry no direct AST statements:
    /// eliminate side-effect-free domains cleanly via `mark_domain_eliminated`, or
    /// attach/realize side-effectful domains without ever emitting an empty
    /// `ExactOrderedParallelOut { stmts: vec![] }`.
    fn record_empty_wrapper_domains(
        &mut self,
        domains: Vec<WorkDomainId>,
        scope: ControlScopeId,
        outer_parallel: &[OuterParallelLoop],
        reason: &str,
    ) {
        for wd in domains {
            if !self.domain_has_side_effect(wd) {
                self.eliminated_domains.push((wd, reason.to_string()));
            } else if let Some(last) = self.stages.last_mut() {
                if !last.fusion_stage.node.work_domains.contains(&wd) {
                    last.fusion_stage.node.work_domains.push(wd);
                }
            } else {
                self.push_extracted_stage(
                    vec![wd],
                    ScheduledNodeKind::ControlOrScalar {
                        block: Block {
                            scope,
                            domain: wd,
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                    },
                    grid_from_parallel_axes(outer_parallel, 1),
                    outer_parallel,
                    false,
                    32,
                    1,
                    None,
                    StageIo::default(),
                    false,
                );
            }
        }
    }

    fn infer_contraction_operand_format(
        &self,
        operand_tensors: &[TensorId],
    ) -> Result<OperandFormat, ScheduleError> {
        let mut best: Option<(f64, bool, OperandFormat)> = None;
        for &tid in operand_tensors {
            let Some(decl) = self.tensor_map.get(&tid) else {
                continue;
            };
            let info = seismic_lang::registry::representation_info(decl.view.repr);
            let (is_packed, fmt) = match &info.kind {
                RepresentationKind::Dense(dtype @ (DType::F16 | DType::BF16 | DType::F32)) => {
                    (false, OperandFormat::dense(decl.view.repr, *dtype))
                }
                RepresentationKind::Dense(_) => continue,
                RepresentationKind::Packed(_)
                | RepresentationKind::PackedRows(_)
                | RepresentationKind::External(_) => {
                    let fmt = OperandFormat::from_registry_name(info.name).map_err(|detail| {
                        ScheduleError::UnsupportedOperandFormat {
                            tensor: tid,
                            repr: info.name.to_string(),
                            detail,
                        }
                    })?;
                    (true, fmt)
                }
            };
            let bpe = format_weight_bytes_per_elem(&fmt);
            let is_better = match &best {
                None => true,
                Some((best_bpe, best_packed, _)) => {
                    bpe < *best_bpe || ((bpe - *best_bpe).abs() < 1e-12 && is_packed && !*best_packed)
                }
            };
            if is_better {
                best = Some((bpe, is_packed, fmt));
            }
        }
        best.map(|(_, _, fmt)| fmt)
            .ok_or_else(|| ScheduleError::ContractionStrategy {
                detail: "contraction has no floating-point or quantized operand tensors".to_string(),
            })
    }

    /// Plan a contraction and derive a complete, mutually compatible recipe set
    /// for all contraction operands atomically.
    ///
    /// If an initial `MatrixUnit` plan cannot produce an exact-MMA compatible
    /// recipe for every operand, atomically reselects the entire contraction
    /// plan to `StreamingVector` (with `StreamingVector` tile geometry and
    /// 0-SMEM budget) and derives its complete in-register recipe set, failing
    /// closed (`ScheduleError::NoSupportedOperandRecipe`) if neither strategy
    /// yields a complete compatible set.
    fn plan_and_derive_contraction(
        &self,
        operand_tensors: &[TensorId],
        operand_format: &OperandFormat,
        roofline: ContractionRoofline,
        allow_matrix_unit: bool,
    ) -> Result<(ContractionPlan, Vec<(TensorId, ExecutableOperandRecipe)>), ScheduleError> {
        let effective_precision = self.options.effective_precision(self.program.admit);
        let effective_admit = self.options.effective_admit(self.program.admit);
        let effective_admit_i8 = self.options.effective_admit_quantized_act_i8(self.program.admit);
        let (consumer_contractions, consumer_n_tiles, k_estimate) =
            estimate_contraction_prequant_geometry(
                self.program,
                self.domain_map,
                self.tensor_map,
                operand_tensors,
            );
        plan_and_derive_contraction_for_operands(
            self.tensor_map,
            self.target,
            self.caps,
            effective_admit,
            &effective_precision,
            effective_admit_i8,
            operand_tensors,
            operand_format,
            roofline,
            allow_matrix_unit,
            &self.options.physics,
            consumer_contractions,
            consumer_n_tiles,
            k_estimate,
        )
    }
}

/// Estimate `(consumer_contractions, total_consumer_n_tiles, k_estimate)` for a
/// contraction's dense activation operand by summing `ceil(N / 64)` across all
/// sibling contractions in `program` that load the same activation tensor.
pub(super) fn estimate_contraction_prequant_geometry(
    program: &LoopProgram,
    domain_map: &HashMap<WorkDomainId, &WorkDomainRecord>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    operand_tensors: &[TensorId],
) -> (u32, u64, u64) {
    let x_tid = operand_tensors.iter().copied().find(|tid| {
        tensor_map
            .get(tid)
            .and_then(|d| super::pipeline::dense_tensor_dtype(d))
            .is_some()
    });
    let w_tid = operand_tensors.iter().copied().find(|tid| {
        tensor_map.get(tid).is_some_and(|d| {
            !matches!(
                seismic_lang::registry::representation_info(d.view.repr).kind,
                RepresentationKind::Dense(_)
            )
        })
    });
    let k_estimate = w_tid
        .and_then(|tid| tensor_map.get(&tid))
        .and_then(|d| d.view.extents.get(1))
        .and_then(|e| match e.simplify() {
            SymExpr::Const(v) if v > 0 => Some(v as u64),
            _ => None,
        })
        .unwrap_or(2048);
    let single_n_tiles = w_tid
        .and_then(|tid| tensor_map.get(&tid))
        .and_then(|d| d.view.extents.first())
        .and_then(|e| match e.simplify() {
            SymExpr::Const(v) if v > 0 => Some((v as u64).div_ceil(64).max(1)),
            _ => None,
        })
        .unwrap_or(32);
    let Some(x_tid) = x_tid else {
        return (1, single_n_tiles, k_estimate);
    };
    fn collect_loads(block: &Block, out: &mut Vec<TensorId>) {
        for (_, st) in &block.stmts {
            match st {
                Stmt::Load { tensor, .. } => {
                    if !out.contains(tensor) {
                        out.push(*tensor);
                    }
                }
                Stmt::For { body, .. } => collect_loads(body, out),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_loads(then_block, out);
                    collect_loads(else_block, out);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_loads(cond_block, out);
                    collect_loads(body, out);
                }
                _ => {}
            }
        }
    }
    fn walk_contractions(
        block: &Block,
        x_tid: TensorId,
        domain_map: &HashMap<WorkDomainId, &WorkDomainRecord>,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        consumer_count: &mut u32,
        total_tiles: &mut u64,
    ) {
        for (_, st) in &block.stmts {
            match st {
                Stmt::For { domain, body, .. } => {
                    let is_contract = domain_map
                        .get(domain)
                        .is_some_and(|r| r.kind == WorkDomainKind::Contraction);
                    if is_contract {
                        let mut loads = Vec::new();
                        collect_loads(body, &mut loads);
                        if loads.contains(&x_tid) {
                            let w_tiles = loads
                                .iter()
                                .copied()
                                .find(|tid| {
                                    *tid != x_tid
                                        && tensor_map.get(tid).is_some_and(|d| {
                                            !matches!(
                                                seismic_lang::registry::representation_info(
                                                    d.view.repr
                                                )
                                                .kind,
                                                RepresentationKind::Dense(_)
                                            )
                                        })
                                })
                                .and_then(|tid| tensor_map.get(&tid))
                                .and_then(|d| d.view.extents.first())
                                .and_then(|e| match e.simplify() {
                                    SymExpr::Const(v) if v > 0 => {
                                        Some((v as u64).div_ceil(64).max(1))
                                    }
                                    _ => None,
                                })
                                .unwrap_or(32);
                            *consumer_count = consumer_count.saturating_add(1);
                            *total_tiles = total_tiles.saturating_add(w_tiles);
                        }
                    } else {
                        walk_contractions(
                            body,
                            x_tid,
                            domain_map,
                            tensor_map,
                            consumer_count,
                            total_tiles,
                        );
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk_contractions(
                        then_block,
                        x_tid,
                        domain_map,
                        tensor_map,
                        consumer_count,
                        total_tiles,
                    );
                    walk_contractions(
                        else_block,
                        x_tid,
                        domain_map,
                        tensor_map,
                        consumer_count,
                        total_tiles,
                    );
                }
                Stmt::While { body, .. } => {
                    walk_contractions(
                        body,
                        x_tid,
                        domain_map,
                        tensor_map,
                        consumer_count,
                        total_tiles,
                    );
                }
                _ => {}
            }
        }
    }
    let mut consumer_count = 0u32;
    let mut total_tiles = 0u64;
    walk_contractions(
        &program.body,
        x_tid,
        domain_map,
        tensor_map,
        &mut consumer_count,
        &mut total_tiles,
    );
    (consumer_count.max(1), total_tiles.max(single_n_tiles), k_estimate)
}

/// Single-owner contraction planner + recipe selector shared by extraction and
/// reshaped 2D contraction promotion (EP2: zero competing planning paths).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_and_derive_contraction_for_operands(
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    target: &TargetContext,
    caps: TargetCapabilities,
    admit: AdmitContract,
    precision: &seismic_lang::precision::PrecisionContract,
    admit_quantized_act_i8: bool,
    operand_tensors: &[TensorId],
    operand_format: &OperandFormat,
    roofline: ContractionRoofline,
    allow_matrix_unit: bool,
    physics: &crate::TargetPhysics,
    consumer_contractions: u32,
    consumer_n_tiles: u64,
    k_estimate: u64,
) -> Result<(ContractionPlan, Vec<(TensorId, ExecutableOperandRecipe)>), ScheduleError> {
    let effective_exact = admit == AdmitContract::Exact || precision.is_exact();
    let has_matrix_unit =
        !effective_exact && allow_matrix_unit && target_has_matrix_unit(target, caps.backend);
    let allow_s8_mma = admit_quantized_act_i8 && !effective_exact;
    let a_src_dtype = operand_tensors.iter().find_map(|tid| {
        let decl = tensor_map.get(tid)?;
        super::pipeline::dense_tensor_dtype(decl)
    });
    let prequant_a_hoisted = super::launch::should_hoist_gpu_prequant_for_contraction(
        u64::from(caps.batch_m),
        operand_format,
        a_src_dtype,
        consumer_contractions,
        consumer_n_tiles,
        k_estimate,
        admit_quantized_act_i8,
        effective_exact,
        target,
        caps,
        physics,
    );
    let initial_plan = match crate::planner::plan_contraction_typed(
        caps.batch_m,
        operand_format,
        roofline,
        has_matrix_unit,
        target,
        Some(caps.backend),
        a_src_dtype,
        prequant_a_hoisted,
        allow_s8_mma,
    ) {
        Ok(plan) => plan,
        Err(crate::planner::ContractionPlanError::NoCompatibleMma(_)) if has_matrix_unit => {
            crate::planner::plan_contraction_typed(
                caps.batch_m,
                operand_format,
                roofline,
                false,
                target,
                Some(caps.backend),
                a_src_dtype,
                false,
                allow_s8_mma,
            )
            .map_err(|err| ScheduleError::ContractionStrategy {
                detail: err.into_string(),
            })?
        }
        Err(err) => {
            return Err(ScheduleError::ContractionStrategy {
                detail: err.into_string(),
            });
        }
    };

    match derive_contraction_recipes_for_operands(
        tensor_map,
        target,
        caps,
        admit,
        precision,
        admit_quantized_act_i8,
        operand_tensors,
        &initial_plan,
    ) {
        Ok(recipes) => Ok((initial_plan, recipes)),
        Err(ScheduleError::NoSupportedOperandRecipe {
            tensor: mma_tensor,
            repr: mma_repr,
        }) if matches!(initial_plan.strategy, ContractionStrategy::MatrixUnit { .. }) => {
            let fallback_plan = crate::planner::plan_contraction_typed(
                caps.batch_m,
                operand_format,
                roofline,
                false,
                target,
                Some(caps.backend),
                a_src_dtype,
                false,
                allow_s8_mma,
            )
            .map_err(|err| ScheduleError::ContractionStrategy {
                detail: format!(
                    "{} (after MMA recipe failure on {mma_tensor:?} '{mma_repr}')",
                    err.into_string()
                ),
            })?;
            let recipes = derive_contraction_recipes_for_operands(
                tensor_map,
                target,
                caps,
                admit,
                precision,
                admit_quantized_act_i8,
                operand_tensors,
                &fallback_plan,
            )
            .map_err(|fb_err| match fb_err {
                ScheduleError::NoSupportedOperandRecipe { tensor, repr } => {
                    ScheduleError::NoSupportedOperandRecipe {
                        tensor,
                        repr: format!(
                            "{repr} (MMA plan also failed on {mma_tensor:?} '{mma_repr}')"
                        ),
                    }
                }
                other => other,
            })?;
            Ok((fallback_plan, recipes))
        }
        Err(err) => Err(err),
    }
}

#[allow(clippy::too_many_arguments)]
fn derive_contraction_recipes_for_operands(
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    target: &TargetContext,
    caps: TargetCapabilities,
    admit: AdmitContract,
    precision: &seismic_lang::precision::PrecisionContract,
    admit_quantized_act_i8: bool,
    operand_tensors: &[TensorId],
    selection: &ContractionPlan,
) -> Result<Vec<(TensorId, ExecutableOperandRecipe)>, ScheduleError> {
    let mut out = Vec::new();
    for &tid in operand_tensors {
        let Some(decl) = tensor_map.get(&tid) else {
            continue;
        };
        let info = seismic_lang::registry::representation_info(decl.view.repr);
        // Non-float dense tensors (e.g. integer index/mask tables) are not arithmetic
        // contraction operands; skip them rather than requiring an MMA recipe.
        if let RepresentationKind::Dense(dt) = info.kind {
            if !matches!(dt, DType::F16 | DType::BF16 | DType::F32) {
                continue;
            }
        }
        let fmt = OperandFormat::from_registry_name(info.name).map_err(|detail| {
            ScheduleError::UnsupportedOperandFormat {
                tensor: tid,
                repr: info.name.to_string(),
                detail,
            }
        })?;
        let effective_precision = if admit == AdmitContract::Exact {
            seismic_lang::precision::PrecisionContract::Exact
        } else {
            precision.clone()
        };
        let candidates = derive_recipes_for_precision(&fmt, caps, &effective_precision);
        let is_activation_slot = out.is_empty();
        let chosen = pick_best_recipe(
            &candidates,
            target,
            selection,
            is_activation_slot,
            admit,
            admit_quantized_act_i8,
        )
            .ok_or_else(|| ScheduleError::NoSupportedOperandRecipe {
                tensor: tid,
                repr: info.name.to_string(),
            })?;
        out.push((tid, chosen));
    }
    Ok(out)
}

impl<'a> ExtractCtx<'a> {

    #[allow(clippy::too_many_arguments)]
    fn push_extracted_stage(
        &mut self,
        work_domains: Vec<WorkDomainId>,
        kind: ScheduledNodeKind,
        grid: DispatchGrid,
        outer_parallel: &[OuterParallelLoop],
        has_inner_loop: bool,
        output_tile_extent: u32,
        split_k: u32,
        contraction_selection: Option<ContractionPlan>,
        mut io: StageIo,
        is_reduction: bool,
    ) {
        // Record any scalar `ValId`s referenced via `SymExpr::Param(vid)` inside
        // accessed tensor views (e.g. dynamic slice `byte_offset`/`extents`/`strides`)
        // or enclosing parallel loop bounds so `StageDag` never severs them across launches.
        let touched_tensors: Vec<TensorId> = io
            .reads_tensors
            .iter()
            .chain(io.writes_tensors.iter())
            .copied()
            .collect();
        let mut visited_extents = HashSet::new();
        for tid in touched_tensors {
            if let Some(decl) = self.tensor_map.get(&tid) {
                io.scan_sym_expr(&decl.view.byte_offset, self.tensor_map, &mut visited_extents);
                for sym in decl.view.extents.iter().chain(decl.view.strides.iter()) {
                    io.scan_sym_expr(sym, self.tensor_map, &mut visited_extents);
                }
            }
        }
        for lp in outer_parallel {
            io.scan_sym_expr(&lp.extent, self.tensor_map, &mut visited_extents);
        }
        let deferred_syms = std::mem::take(&mut io.deferred_syms);
        for sym in deferred_syms {
            io.scan_sym_expr(&sym, self.tensor_map, &mut visited_extents);
        }

        let has_observable_effect = io.has_atomic || io.has_check;
        let primary_output_val = io.writes_vals.iter().copied().min_by_key(|v| v.0);
        let primary_output_tensor = io.writes_tensors.iter().copied().min_by_key(|t| t.0);

        let node = ScheduledNode {
            work_domains,
            kind,
            mapping: self.mapping,
            outputs: Vec::new(),
        };

        let writes_loop_local_scratch = io.writes_tensors.iter().any(|tid| {
            self.tensor_map
                .get(tid)
                .is_some_and(|d| d.role == TensorRole::Scratch)
                && self
                    .scratch_owners
                    .get(tid)
                    .is_some_and(|&owner| owner != self.program.body.scope)
        });

        self.stages.push(ExtractedStage {
            fusion_stage: FusionStage {
                node,
                output_tile_extent: output_tile_extent.max(1),
                split_k: split_k.max(1),
                access: StageAccess::Root,
            },
            grid,
            outer_parallel: outer_parallel.to_vec(),
            has_inner_loop,
            delegated_inner_parallel_axes: Vec::new(),
            writes_loop_local_scratch,
            contraction_selection,
            reads_tensors: io.reads_tensors,
            writes_tensors: io.writes_tensors,
            reads_vals: io.reads_vals,
            writes_vals: io.writes_vals,
            has_observable_effect,
            primary_output_val,
            primary_output_tensor,
            is_reduction,
        });
    }
}

pub(super) fn pick_best_recipe(
    candidates: &[ExecutableOperandRecipe],
    target: &TargetContext,
    selection: &ContractionPlan,
    is_activation_slot: bool,
    admit: AdmitContract,
    admit_quantized_act_i8: bool,
) -> Option<ExecutableOperandRecipe> {
    let supported: Vec<&ExecutableOperandRecipe> = candidates
        .iter()
        .filter(|r| r.mma().is_none_or(|spec| target.supports_mma(spec)))
        .collect();

    match selection.strategy {
        ContractionStrategy::MatrixUnit { mma, .. } => supported
            .iter()
            .find(|r| r.mma() == Some(mma))
            .or_else(|| {
                // Online activation narrowing on operand A (`is_activation_slot == true`):
                // - Block-scaled MMAs (e.g. SM120 NVFP4) ONLY lower dense `F16`
                //   (`quantize_f16_frags_to_e2m1` in `contract_pipeline.rs`); BF16/F32
                //   must fall back cleanly at recipe selection instead of failing codegen.
                // - `MmaElem::S8` (`ExactSignedI8Scale2`) quantizes dense `F16/BF16/F32`
                //   activations to `i8` ONLY when `admit_quantized_act_i8` is explicitly
                //   granted under a non-`Exact` contract.
                // - `MmaElem::BF16 | MmaElem::F16` admits dense `F16/BF16/F32` under
                //   non-`Exact` contracts.
                if !is_activation_slot || admit == AdmitContract::Exact {
                    return None;
                }
                if mma.block_scaled {
                    supported.iter().find(|r| {
                        r.mma().is_none()
                            && matches!(r.format().kind(), RepresentationKind::Dense(DType::F16))
                    })
                } else if mma.a == MmaElem::S8 {
                    if !admit_quantized_act_i8 {
                        return None;
                    }
                    supported.iter().find(|r| {
                        r.mma().is_none()
                            && matches!(
                                r.format().kind(),
                                RepresentationKind::Dense(DType::F16 | DType::BF16 | DType::F32)
                            )
                    })
                } else if matches!(mma.a, MmaElem::BF16 | MmaElem::F16) {
                    supported.iter().find(|r| {
                        r.mma().is_none()
                            && matches!(
                                r.format().kind(),
                                RepresentationKind::Dense(DType::F16 | DType::BF16 | DType::F32)
                            )
                    })
                } else {
                    None
                }
            })
            .copied()
            .cloned(),
        ContractionStrategy::StreamingVector { .. } => supported
            .into_iter()
            .find(|r| {
                r.placement() == DecodePlacement::InRegister
                    && r.mma().is_none()
                    && !matches!(r.view(), seismic_operand::OperandView::ExactSignedI8 { .. })
            })
            .cloned(),
    }
}

pub(super) fn node_requires_smem(kind: &ScheduledNodeKind) -> bool {
    match kind {
        ScheduledNodeKind::ChunkedWy { chunk_size, .. } => *chunk_size > 0,
        ScheduledNodeKind::PreQuantizeActI8 { .. } => false,
        ScheduledNodeKind::PartitionedReduce { merge, .. } => {
            matches!(merge.partial_residency, ValueResidency::Shared { .. })
        }
        ScheduledNodeKind::Contract {
            recipes,
            use_cp_async,
            ..
        } => {
            *use_cp_async
                || recipes.iter().any(|(_, r)| {
                    matches!(
                        r.placement(),
                        DecodePlacement::SharedTile | DecodePlacement::ProducerWarp
                    )
                })
        }
        ScheduledNodeKind::ControlOrScalar { .. }
        | ScheduledNodeKind::ExactOrderedParallelOut { .. } => false,
    }
}

pub(super) fn selection_forbids_smem(selection: Option<&ContractionPlan>) -> bool {
    selection.is_some_and(|s| {
        matches!(s.strategy, ContractionStrategy::StreamingVector { .. })
            && s.required_smem_bytes == 0
    })
}

/// Single-owner MMA `K`-extent legality check: `MatrixUnit` MMA lowers over
/// every operand's physical `K` dimension, so `MatrixUnit` is admitted only
/// when the reduction loop's `end` matches every operand's physical `K`.
pub(super) fn contraction_k_matches_physical<'a>(
    k_end: &SymExpr,
    physical_ks: impl IntoIterator<Item = &'a SymExpr>,
) -> bool {
    let k_end = k_end.simplify();
    let mut saw_any = false;
    for k_ext in physical_ks {
        saw_any = true;
        if k_ext.simplify() != k_end {
            return false;
        }
    }
    saw_any
}

pub(super) fn contraction_tile_params(
    selection: &ContractionPlan,
    format: &OperandFormat,
    target: &TargetContext,
    caps: TargetCapabilities,
) -> (u32, u32, u32, u8, bool, bool, Option<LinearLayoutF2>) {
    let supports_cp_async = matches!(
        caps.backend,
        seismic_operand::BackendTarget::Cuda { sm_arch, .. } if sm_arch >= 80
    );
    match selection.strategy {
        ContractionStrategy::StreamingVector {
            streaming_x,
            row_tile,
        } => {
            let tile_n = selection
                .preferred_subgroup_size
                .unwrap_or(target.supported_subgroup_sizes[0])
                .max(1);
            let tile_k = format.elems_per_block().max(1);
            (
                row_tile.min(caps.batch_m).max(1),
                tile_n,
                tile_k,
                1,
                false,
                streaming_x,
                None,
            )
        }
        ContractionStrategy::MatrixUnit {
            mma,
            tile_m,
            tile_n,
            tile_k,
            stage_in_smem,
        } => {
            // Single-owner MMA tile invariant enforced BEFORE DispatchGrid and
            // CoordinateMap construction (EP2/EP3): `tile_{m,n,k} >= mma.{m,n,k}`
            // and `mma.k | tile_k` so downstream pipelines never silently clamp.
            let mma_m = mma.m.max(1);
            let mma_n = mma.n.max(1);
            let mma_k = mma.k.max(1);
            let eff_m = tile_m.max(mma_m);
            let eff_n = tile_n.max(mma_n);
            let eff_k = tile_k.max(mma_k).next_multiple_of(mma_k);
            (
                eff_m,
                eff_n,
                eff_k,
                if stage_in_smem { 2 } else { 1 },
                stage_in_smem && supports_cp_async,
                false,
                stage_in_smem.then(LinearLayoutF2::smem_xor_swizzle_32x4b),
            )
        }
    }
}

// ============================================================================
// Full-DAG Fusion, Lowering Legalization & Resource Budgeting
// ============================================================================

pub(super) fn fusion_cost_model(
    _caps: TargetCapabilities,
    physics: &TargetPhysics,
) -> FusionCostModel {
    FusionCostModel::from_physics(physics)
}

/// Collect strictly the [`TensorId`]s whose loaded values feed the two multiplicative
/// inputs `(a, b)` of a contraction's `Fma(a, b, c)` or `Mul(a, b) + c` accumulation.
///
/// Returns `true` iff a `Stmt::For` marked `WorkDomainKind::Contraction` is a
/// genuine single-accumulator bilinear contraction (not a multi-carry reduction
/// or self-product sum-of-squares such as RMSNorm / LayerNorm variance).
/// Single-owner operand tensor resolution for `ScheduledNodeKind::Contract`
/// (shared identically by `contraction_operands_are_2d` and `emit_contraction_stage`).
fn resolve_contraction_operand_tensors(
    body: &Block,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Vec<TensorId> {
    let loaded = collect_ordered_load_tensors(body);
    if !loaded.is_empty() {
        return loaded;
    }
    if body.stmts.is_empty() {
        // Synthetic LoopProgram with tensors declared but empty body: use Input/InOut tensors.
        let mut fallback: Vec<TensorId> = tensor_map
            .values()
            .filter(|t| matches!(t.role, TensorRole::Input | TensorRole::InOut))
            .map(|t| t.id)
            .collect();
        fallback.sort_by_key(|tid| tid.0);
        return fallback;
    }
    Vec::new()
}

/// Returns `true` iff every resolved operand tensor of a contraction body is 2D
/// (`extents.len() == 2`) and at least one operand tensor is present. Non-2D
/// contractions (1D, 3D, 4D) or bodies with no resolved tensor loads are routed
/// to `PartitionedReduce` / `ExactOrderedParallelOut` instead of 2D `Contract`.
fn contraction_operands_are_2d(
    body: &Block,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> bool {
    let operands = resolve_contraction_operand_tensors(body, tensor_map);
    !operands.is_empty()
        && operands.iter().all(|tid| {
            tensor_map
                .get(tid)
                .is_some_and(|decl| decl.view.extents.len() == 2)
        })
}

pub(super) fn is_valid_contraction_for(
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    body: &Block,
) -> bool {
    if carries.len() != 1 {
        return false;
    }
    if has_self_product_accumulation(carries, body) {
        return false;
    }
    true
}

/// Returns `true` when any FMA or Mul-Add accumulation term in `carries` / `body`
/// multiplies a value by itself (`Fma { a, b, .. } if a == b` or `Mul(a, b) if a == b`,
/// resolving through `Stmt::Let` aliases), such as RMS/variance sum-of-squares.
fn has_self_product_accumulation(
    carries: &[(ValId, DType, PureExpr, PureExpr)],
    body: &Block,
) -> bool {
    let mut val_defs: HashMap<ValId, &PureExpr> = HashMap::new();
    let mut accum_exprs: Vec<&PureExpr> = carries.iter().map(|(_, _, _, next)| next).collect();

    fn collect_defs<'a>(
        b: &'a Block,
        val_defs: &mut HashMap<ValId, &'a PureExpr>,
        accum_exprs: &mut Vec<&'a PureExpr>,
    ) {
        for (_, st) in &b.stmts {
            match st {
                Stmt::Let { dst, expr, .. } => {
                    val_defs.insert(*dst, expr);
                }
                Stmt::Store { value, .. } => {
                    accum_exprs.push(value);
                }
                Stmt::For { carries, body, .. } => {
                    for (_, _, _, next) in carries {
                        accum_exprs.push(next);
                    }
                    collect_defs(body, val_defs, accum_exprs);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_defs(then_block, val_defs, accum_exprs);
                    collect_defs(else_block, val_defs, accum_exprs);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_defs(cond_block, val_defs, accum_exprs);
                    collect_defs(body, val_defs, accum_exprs);
                }
                _ => {}
            }
        }
    }

    fn resolve_val<'a>(
        mut expr: &'a PureExpr,
        val_defs: &HashMap<ValId, &'a PureExpr>,
    ) -> &'a PureExpr {
        let mut hops = 0usize;
        while let PureExpr::Val(v) = expr {
            if hops >= 32 {
                break;
            }
            if let Some(def) = val_defs.get(v) {
                expr = def;
                hops += 1;
            } else {
                break;
            }
        }
        expr
    }

    fn expr_has_self_product<'a>(
        expr: &'a PureExpr,
        val_defs: &HashMap<ValId, &'a PureExpr>,
        visited: &mut HashSet<ValId>,
    ) -> bool {
        match expr {
            PureExpr::Val(v) => {
                if visited.insert(*v) {
                    if let Some(def) = val_defs.get(v) {
                        return expr_has_self_product(def, val_defs, visited);
                    }
                }
                false
            }
            PureExpr::Fma { a, b, c, .. } => {
                if a == b || resolve_val(a, val_defs) == resolve_val(b, val_defs) {
                    return true;
                }
                expr_has_self_product(c, val_defs, visited)
            }
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs,
                rhs,
                ..
            } => {
                for side in [lhs.as_ref(), rhs.as_ref()] {
                    if let PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: ma,
                        rhs: mb,
                        ..
                    } = resolve_val(side, val_defs)
                    {
                        if ma == mb || resolve_val(ma, val_defs) == resolve_val(mb, val_defs) {
                            return true;
                        }
                    } else if expr_has_self_product(side, val_defs, visited) {
                        return true;
                    }
                }
                false
            }
            PureExpr::Select {
                then_val, else_val, ..
            } => {
                expr_has_self_product(then_val, val_defs, visited)
                    || expr_has_self_product(else_val, val_defs, visited)
            }
            _ => false,
        }
    }

    collect_defs(body, &mut val_defs, &mut accum_exprs);
    for expr in accum_exprs {
        let mut visited = HashSet::new();
        if expr_has_self_product(expr, &val_defs, &mut visited) {
            return true;
        }
    }
    false
}

/// Typed `(lhs, rhs)` multiplicand pair traced from the contraction's FMA / Mul-Add
/// accumulator update. Only produced when BOTH multiplicand inputs resolve to
/// unambiguous tensor loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FmaMultiplicandPair {
    pub(super) lhs: TensorId,
    pub(super) rhs: TensorId,
}

/// Trace the typed `(lhs, rhs)` multiplicand pair from FMA / Mul-Add accumulator updates.
/// Auxiliary loads (routing indices, masks, additive biases/residuals, or unrelated
/// tensors in encounter order) are excluded by construction. Returns `None` when
/// provenance is unresolved or ambiguous (so callers fall back conservatively rather
/// than scanning all `operand_tensors`).
pub(super) fn collect_fma_multiplicand_pair(body: &Block, stmt: &Stmt) -> Option<FmaMultiplicandPair> {
    let mut val_defs: HashMap<ValId, &PureExpr> = HashMap::new();
    let mut load_tensors: HashMap<ValId, TensorId> = HashMap::new();
    let mut accum_exprs: Vec<&PureExpr> = Vec::new();

    if let Stmt::For { carries, .. } = stmt {
        for (_, _, _, next) in carries {
            accum_exprs.push(next);
        }
    }

    fn collect_defs<'a>(
        b: &'a Block,
        val_defs: &mut HashMap<ValId, &'a PureExpr>,
        load_tensors: &mut HashMap<ValId, TensorId>,
        accum_exprs: &mut Vec<&'a PureExpr>,
    ) {
        for (_, st) in &b.stmts {
            match st {
                Stmt::Let { dst, expr, .. } => {
                    val_defs.insert(*dst, expr);
                }
                Stmt::Load {
                    dst,
                    tensor,
                    component: None,
                    ..
                } => {
                    load_tensors.insert(*dst, *tensor);
                }
                Stmt::Store { value, .. } => {
                    accum_exprs.push(value);
                }
                Stmt::For { carries, body, .. } => {
                    for (_, _, _, next) in carries {
                        accum_exprs.push(next);
                    }
                    collect_defs(body, val_defs, load_tensors, accum_exprs);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_defs(then_block, val_defs, load_tensors, accum_exprs);
                    collect_defs(else_block, val_defs, load_tensors, accum_exprs);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_defs(cond_block, val_defs, load_tensors, accum_exprs);
                    collect_defs(body, val_defs, load_tensors, accum_exprs);
                }
                _ => {}
            }
        }
    }

    fn collect_expr_load_tensors<'a>(
        expr: &'a PureExpr,
        val_defs: &HashMap<ValId, &'a PureExpr>,
        load_tensors: &HashMap<ValId, TensorId>,
        visited: &mut HashSet<ValId>,
        out: &mut Vec<TensorId>,
    ) {
        match expr {
            PureExpr::Val(v) => {
                if let Some(&tid) = load_tensors.get(v) {
                    if !out.contains(&tid) {
                        out.push(tid);
                    }
                    return;
                }
                if visited.insert(*v) {
                    if let Some(def) = val_defs.get(v) {
                        collect_expr_load_tensors(def, val_defs, load_tensors, visited, out);
                    }
                }
            }
            PureExpr::Unary { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. }
            | PureExpr::RoundTo { arg, .. } => {
                collect_expr_load_tensors(arg, val_defs, load_tensors, visited, out);
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                collect_expr_load_tensors(lhs, val_defs, load_tensors, visited, out);
                collect_expr_load_tensors(rhs, val_defs, load_tensors, visited, out);
            }
            PureExpr::Math { args, .. } => {
                for a in args {
                    collect_expr_load_tensors(a, val_defs, load_tensors, visited, out);
                }
            }
            PureExpr::Fma { a, b, c, .. } => {
                collect_expr_load_tensors(a, val_defs, load_tensors, visited, out);
                collect_expr_load_tensors(b, val_defs, load_tensors, visited, out);
                collect_expr_load_tensors(c, val_defs, load_tensors, visited, out);
            }
            PureExpr::Select {
                then_val, else_val, ..
            } => {
                // Only value arms (not predicate condition) contribute operand dataflow.
                collect_expr_load_tensors(then_val, val_defs, load_tensors, visited, out);
                collect_expr_load_tensors(else_val, val_defs, load_tensors, visited, out);
            }
            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
        }
    }

    fn resolve_val<'a>(
        mut expr: &'a PureExpr,
        val_defs: &HashMap<ValId, &'a PureExpr>,
    ) -> &'a PureExpr {
        let mut hops = 0usize;
        while let PureExpr::Val(v) = expr {
            if hops >= 32 {
                break;
            }
            if let Some(def) = val_defs.get(v) {
                expr = def;
                hops += 1;
            } else {
                break;
            }
        }
        expr
    }

    fn record_pair(
        a: &PureExpr,
        b: &PureExpr,
        val_defs: &HashMap<ValId, &PureExpr>,
        load_tensors: &HashMap<ValId, TensorId>,
        pairs: &mut Vec<FmaMultiplicandPair>,
        unresolved: &mut bool,
    ) {
        let mut va = HashSet::new();
        let mut ta = Vec::new();
        collect_expr_load_tensors(a, val_defs, load_tensors, &mut va, &mut ta);
        let mut vb = HashSet::new();
        let mut tb = Vec::new();
        collect_expr_load_tensors(b, val_defs, load_tensors, &mut vb, &mut tb);
        if ta.len() == 1 && tb.len() == 1 {
            pairs.push(FmaMultiplicandPair {
                lhs: ta[0],
                rhs: tb[0],
            });
        } else {
            *unresolved = true;
        }
    }

    fn scan_fma_pairs<'a>(
        expr: &'a PureExpr,
        val_defs: &HashMap<ValId, &'a PureExpr>,
        load_tensors: &HashMap<ValId, TensorId>,
        visited: &mut HashSet<ValId>,
        pairs: &mut Vec<FmaMultiplicandPair>,
        unresolved: &mut bool,
    ) {
        match expr {
            PureExpr::Val(v) => {
                if visited.insert(*v) {
                    if let Some(def) = val_defs.get(v) {
                        scan_fma_pairs(def, val_defs, load_tensors, visited, pairs, unresolved);
                    }
                }
            }
            PureExpr::Fma { a, b, c, .. } => {
                record_pair(a, b, val_defs, load_tensors, pairs, unresolved);
                scan_fma_pairs(c, val_defs, load_tensors, visited, pairs, unresolved);
            }
            PureExpr::Binary {
                op: PureBinaryOp::Add,
                lhs,
                rhs,
                ..
            } => {
                for side in [lhs.as_ref(), rhs.as_ref()] {
                    if let PureExpr::Binary {
                        op: PureBinaryOp::Mul,
                        lhs: ma,
                        rhs: mb,
                        ..
                    } = resolve_val(side, val_defs)
                    {
                        record_pair(ma, mb, val_defs, load_tensors, pairs, unresolved);
                    } else {
                        scan_fma_pairs(side, val_defs, load_tensors, visited, pairs, unresolved);
                    }
                }
            }
            PureExpr::Select {
                then_val, else_val, ..
            } => {
                scan_fma_pairs(then_val, val_defs, load_tensors, visited, pairs, unresolved);
                scan_fma_pairs(else_val, val_defs, load_tensors, visited, pairs, unresolved);
            }
            _ => {}
        }
    }

    collect_defs(body, &mut val_defs, &mut load_tensors, &mut accum_exprs);
    let mut pairs = Vec::new();
    let mut unresolved = false;
    for expr in accum_exprs {
        let mut visited = HashSet::new();
        scan_fma_pairs(
            expr,
            &val_defs,
            &load_tensors,
            &mut visited,
            &mut pairs,
            &mut unresolved,
        );
    }
    if unresolved || pairs.is_empty() {
        return None;
    }
    let first = pairs[0];
    let same_pair = |p: FmaMultiplicandPair| {
        (p.lhs == first.lhs && p.rhs == first.rhs) || (p.lhs == first.rhs && p.rhs == first.lhs)
    };
    pairs.iter().copied().all(same_pair).then_some(first)
}

pub(super) fn classify_stage_pattern(stage: &ExtractedStage) -> StagePattern {
    if stage.fusion_stage.effective_split_k() > 1 {
        return StagePattern::GridBoundary;
    }
    match &stage.fusion_stage.node.kind {
        ScheduledNodeKind::Contract { .. } => StagePattern::Contraction,
        ScheduledNodeKind::PartitionedReduce { .. } => StagePattern::TileLocalReduce,
        ScheduledNodeKind::ChunkedWy { .. } => StagePattern::TileLocalSequential,
        ScheduledNodeKind::PreQuantizeActI8 { .. } => StagePattern::TileLocalSequential,
        ScheduledNodeKind::ExactOrderedParallelOut { .. } => {
            if stage.has_inner_loop {
                StagePattern::TileLocalSequential
            } else {
                StagePattern::Pointwise
            }
        }
        ScheduledNodeKind::ControlOrScalar { .. } => {
            if stage.writes_tensors.is_empty() && !stage.has_observable_effect {
                StagePattern::Pointwise
            } else {
                StagePattern::GridBoundary
            }
        }
    }
}

/// Conservative extent floor for unknown non-batch symbolic tensor axes (e.g.
/// sequence length `T` in `[1, T] f32` when `batch_m = 1`), preventing
/// non-batch symbolic dimensions from collapsing to `1`.
pub(super) const UNKNOWN_SYMBOLIC_EXTENT_FLOOR: u64 = 1024;

pub(super) fn estimate_tensor_bytes(
    decl: &TensorDecl,
    batch_m: u32,
    batch_sym: Option<&SymExpr>,
) -> u64 {
    let elem_bytes = u64::from(decl.view.decoded_dtype.bytes().max(1));
    if decl.view.extents.is_empty() {
        return elem_bytes;
    }
    let batch_extent = u64::from(batch_m.max(1));
    let known_batch_sym = batch_sym.filter(|s| !matches!(s, SymExpr::Const(_)));
    let mut elems = 1u64;
    for ext in &decl.view.extents {
        match ext {
            SymExpr::Const(c) if *c > 0 => {
                elems = elems.saturating_mul(*c as u64);
            }
            SymExpr::Const(_) => return 0,
            _ => {
                let is_batch_axis = known_batch_sym.is_some_and(|bs| ext == bs);
                let est = if is_batch_axis {
                    batch_extent
                } else {
                    UNKNOWN_SYMBOLIC_EXTENT_FLOOR
                };
                elems = elems.saturating_mul(est);
            }
        }
    }
    elems.saturating_mul(elem_bytes)
}

pub(super) fn parallel_extents_match(a: &ExtractedStage, b: &ExtractedStage) -> bool {
    fn trim(ops: &[OuterParallelLoop]) -> &[OuterParallelLoop] {
        let mut end = ops.len();
        while end > 0 && ops[end - 1].extent == SymExpr::Const(1) {
            end -= 1;
        }
        &ops[..end]
    }
    let ta = trim(&a.outer_parallel);
    let tb = trim(&b.outer_parallel);
    ta.len() == tb.len() && ta.iter().zip(tb.iter()).all(|(x, y)| x.extent == y.extent)
}

/// Single-owner structural [`LoweringCompatibility`] contract supplied by the
/// driver to [`partition_and_fuse_dag_with_compat`] so `fusion.rs` produces a
/// guaranteed-legal, guaranteed-acyclic [`FusedLaunchPlan`] in ONE pass.

// ============================================================================
// Pure Structural IR Walkers (Zero Op-Name / AST-Family Matching)
// ============================================================================

#[derive(Default)]
struct StageIo {
    reads_tensors: HashSet<TensorId>,
    writes_tensors: HashSet<TensorId>,
    reads_vals: HashSet<ValId>,
    writes_vals: HashSet<ValId>,
    deferred_syms: Vec<SymExpr>,
    has_atomic: bool,
    has_check: bool,
}

impl StageIo {
    fn scan_sym_expr(
        &mut self,
        sym: &SymExpr,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        visited_extents: &mut HashSet<(TensorId, usize)>,
    ) {
        match sym {
            SymExpr::Param(v) => {
                if !self.writes_vals.contains(v) {
                    self.reads_vals.insert(*v);
                }
            }
            SymExpr::Extent { tensor, axis } => {
                if visited_extents.insert((*tensor, *axis)) {
                    if let Some(ext) = tensor_map
                        .get(tensor)
                        .and_then(|d| d.view.extents.get(*axis))
                    {
                        self.scan_sym_expr(ext, tensor_map, visited_extents);
                    }
                }
            }
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                self.scan_sym_expr(a, tensor_map, visited_extents);
                self.scan_sym_expr(b, tensor_map, visited_extents);
            }
            SymExpr::Const(_) | SymExpr::Axis(_) => {}
        }
    }

    fn scan_expr(&mut self, expr: &PureExpr) {
        match expr {
            PureExpr::Val(v) => {
                if !self.writes_vals.contains(v) {
                    self.reads_vals.insert(*v);
                }
            }
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => self.scan_expr(arg),
            PureExpr::Math { args, .. } => {
                for a in args {
                    self.scan_expr(a);
                }
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                self.scan_expr(lhs);
                self.scan_expr(rhs);
            }
            PureExpr::Fma { a, b, c, .. } => {
                self.scan_expr(a);
                self.scan_expr(b);
                self.scan_expr(c);
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                self.scan_expr(cond);
                self.scan_expr(then_val);
                self.scan_expr(else_val);
            }
            PureExpr::Extent { tensor, axis } => {
                self.deferred_syms.push(SymExpr::Extent {
                    tensor: *tensor,
                    axis: *axis,
                });
            }
            PureExpr::Const(_) | PureExpr::Axis(_) => {}
        }
    }

    fn scan_region_value(&mut self, rv: &RegionValue) {
        match rv {
            RegionValue::Scalar(e, _) => self.scan_expr(e),
            RegionValue::Tensor(tid) => {
                self.reads_tensors.insert(*tid);
            }
            RegionValue::Tuple(vs) => {
                for v in vs {
                    self.scan_region_value(v);
                }
            }
        }
    }

    fn scan_block(&mut self, block: &Block) {
        for (sid, st) in &block.stmts {
            self.scan_stmt(*sid, st);
        }
        for y in &block.yields {
            self.scan_region_value(y);
        }
    }

    fn scan_stmt(&mut self, _sid: StmtId, stmt: &Stmt) {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                self.scan_expr(expr);
                self.writes_vals.insert(*dst);
            }
            Stmt::DivRem { dst, lhs, rhs, .. } => {
                self.scan_expr(lhs);
                self.scan_expr(rhs);
                self.writes_vals.insert(*dst);
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                ..
            } => {
                self.reads_tensors.insert(*tensor);
                for idx in indices {
                    self.scan_expr(idx);
                }
                self.writes_vals.insert(*dst);
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                self.writes_tensors.insert(*tensor);
                for idx in indices {
                    self.scan_expr(idx);
                }
                self.scan_expr(value);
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
                self.reads_tensors.insert(*src);
                self.writes_tensors.insert(*dst);
                for idx in src_batch_indices {
                    self.scan_expr(idx);
                }
                if let Some(off) = src_byte_offset {
                    self.scan_expr(off);
                }
                for idx in dst_batch_indices {
                    self.scan_expr(idx);
                }
                if let Some(ru) = row_unit {
                    self.scan_expr(ru);
                }
                self.scan_expr(k_unit);
            }
            Stmt::Atomic {
                dst_val,
                op,
                tensor,
                indices,
                args,
                ..
            } => {
                self.has_atomic = true;
                match op {
                    AtomicOp::LoadAcquireU64 => {
                        self.reads_tensors.insert(*tensor);
                    }
                    AtomicOp::StoreReleaseU64 => {
                        self.writes_tensors.insert(*tensor);
                    }
                    AtomicOp::AwaitSlot | AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                        self.reads_tensors.insert(*tensor);
                        self.writes_tensors.insert(*tensor);
                    }
                }
                for idx in indices {
                    self.scan_expr(idx);
                }
                for a in args {
                    self.scan_expr(a);
                }
                self.writes_vals.insert(*dst_val);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                self.scan_expr(cond);
                self.scan_block(then_block);
                self.scan_block(else_block);
                for (param, t_val, e_val) in joins {
                    self.scan_region_value(t_val);
                    self.scan_region_value(e_val);
                    if let seismic_loop_ir::RegionParam::Scalar(v, _) = param {
                        self.writes_vals.insert(*v);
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
                self.deferred_syms.push(start.clone());
                self.deferred_syms.push(end.clone());
                self.deferred_syms.push(step.clone());
                for (v, _, init, _) in carries {
                    self.scan_expr(init);
                    self.writes_vals.insert(*v);
                }
                self.scan_block(body);
                for (_, _, _, next) in carries {
                    self.scan_expr(next);
                }
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                for (v, _, init, _) in carries {
                    self.scan_expr(init);
                    self.writes_vals.insert(*v);
                }
                self.scan_block(cond_block);
                self.scan_expr(cond);
                self.scan_block(body);
                for (_, _, _, next) in carries {
                    self.scan_expr(next);
                }
            }
            Stmt::Check { cond, .. } => {
                self.has_check = true;
                self.scan_expr(cond);
            }
            Stmt::Return { value } => self.scan_region_value(value),
        }
    }
}

fn sym_expr_references_axis(expr: &SymExpr, target: AxisId) -> bool {
    match expr {
        SymExpr::Axis(a) => *a == target,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            sym_expr_references_axis(a, target) || sym_expr_references_axis(b, target)
        }
        SymExpr::Const(_) | SymExpr::Extent { .. } | SymExpr::Param(_) => false,
    }
}

fn pure_expr_references_axis(expr: &PureExpr, target: AxisId) -> bool {
    match expr {
        PureExpr::Axis(a) => *a == target,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_references_axis(arg, target),
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_expr_references_axis(a, target)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_references_axis(lhs, target) || pure_expr_references_axis(rhs, target)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_references_axis(a, target)
                || pure_expr_references_axis(b, target)
                || pure_expr_references_axis(c, target)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_references_axis(cond, target)
                || pure_expr_references_axis(then_val, target)
                || pure_expr_references_axis(else_val, target)
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
    }
}

/// Returns `true` iff every tensor write (`Store` / `Repack` / `Atomic`) inside
/// `block` either:
/// - indexes by `axis` (directly in its index expressions or via its target
///   tensor view's `byte_offset`), or
/// - targets a loop-local `TensorRole::Scratch` tensor whose `owner_scope`
///   (from [`LoopProgram::scratch_owner_scopes`]) lies inside `block.scope`
///   (and will therefore be privatized per CTA by `compile_bridge` + `lower`).
fn stores_reference_axis_or_local_scratch(
    block: &Block,
    axis: AxisId,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    scratch_owners: &HashMap<TensorId, ControlScopeId>,
    scope_tree: &ScopeTree,
) -> bool {
    stores_reference_axis_or_scratch_set(
        block,
        axis,
        tensor_map,
        scratch_owners,
        scope_tree,
        None,
    )
}

fn block_has_forbidden_dissolve_stmts(block: &Block) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::While { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => return true,
            Stmt::For { body, .. } => {
                if block_has_forbidden_dissolve_stmts(body) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_forbidden_dissolve_stmts(then_block)
                    || block_has_forbidden_dissolve_stmts(else_block)
                {
                    return true;
                }
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } | Stmt::Store { .. } => {}
        }
    }
    false
}

/// True when every iteration `axis` of a sequential `ControlLoop` is provably
/// independent: every store directly indexes some dimension by `PureExpr::Axis(axis)`
/// (forbidding un-indexed loop-private scratch races) and any load from a tensor
/// written in `body` indexes that same dimension by `PureExpr::Axis(axis)`.
fn control_loop_iterations_are_independent(body: &Block, axis: AxisId) -> bool {
    fn collect_writes(
        block: &Block,
        axis: AxisId,
        write_axis_dim: &mut HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    let Some(dim) = indices.iter().position(|e| *e == PureExpr::Axis(axis)) else {
                        return false;
                    };
                    if let Some(&prev_dim) = write_axis_dim.get(tensor) {
                        if prev_dim != dim {
                            return false;
                        }
                    } else {
                        write_axis_dim.insert(*tensor, dim);
                    }
                }
                Stmt::For { body, .. } => {
                    if !collect_writes(body, axis, write_axis_dim) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !collect_writes(then_block, axis, write_axis_dim)
                        || !collect_writes(else_block, axis, write_axis_dim)
                    {
                        return false;
                    }
                }
                Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } => {}
                _ => return false,
            }
        }
        true
    }

    fn verify_reads(
        block: &Block,
        axis: AxisId,
        write_axis_dim: &HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    if let Some(&dim) = write_axis_dim.get(tensor) {
                        if indices.get(dim) != Some(&PureExpr::Axis(axis)) {
                            return false;
                        }
                    }
                }
                Stmt::For { body, .. } => {
                    if !verify_reads(body, axis, write_axis_dim) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !verify_reads(then_block, axis, write_axis_dim)
                        || !verify_reads(else_block, axis, write_axis_dim)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    let mut write_axis_dim = HashMap::new();
    collect_writes(body, axis, &mut write_axis_dim)
        && !write_axis_dim.is_empty()
        && verify_reads(body, axis, &write_axis_dim)
}

/// True when a flat inner loop `for axis in 0..N` is provably parallel across
/// `axis`: every store directly indexes some dimension by `PureExpr::Axis(axis)`
/// and `body` never reads any tensor it writes.
fn inner_pointwise_loop_is_independent(body: &Block, axis: AxisId) -> bool {
    fn walk_writes(block: &Block, axis: AxisId, written: &mut HashSet<TensorId>) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    if !indices.iter().any(|e| *e == PureExpr::Axis(axis)) {
                        return false;
                    }
                    written.insert(*tensor);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !walk_writes(then_block, axis, written)
                        || !walk_writes(else_block, axis, written)
                    {
                        return false;
                    }
                }
                Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } => {}
                _ => return false,
            }
        }
        true
    }

    fn has_read_of_written(block: &Block, written: &HashSet<TensorId>) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Load { tensor, .. } if written.contains(tensor) => return true,
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if has_read_of_written(then_block, written)
                        || has_read_of_written(else_block, written)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    let mut written = HashSet::new();
    walk_writes(body, axis, &mut written)
        && !written.is_empty()
        && !has_read_of_written(body, &written)
}

/// Strict loop-independence proof for promoting a sequential (`parallel == false`,
/// `start == 0`, `step == 1`, `carries.is_empty()`) outer `ControlLoop` to a
/// parallel grid:
/// 1. Only lexically body-owned `TensorRole::Scratch` tensors are treated as
///    loop-private (outer-scoped scratches may carry cross-iteration recurrence
///    state and are NEVER treated as private).
/// 2. Every write (`Store`, `Repack`, non-`LoadAcquireU64` `Atomic`) to a
///    non-local-scratch tensor must be strictly injective in `axis` via a
///    direct `PureExpr::Axis(axis)` index (rejecting non-injective `t / 4`,
///    derived values, or `view.byte_offset`).
/// 3. For every written non-local-scratch storage, ALL writes AND ALL reads
///    (`Load`, `Repack`, `Atomic`) of any tensor aliasing that storage in
///    `body` must index `PureExpr::Axis(axis)` at the exact same index slot
///    (ruling out loop-carried RAW/WAR/WAW hazards like `out[t - 1]`).
fn sequential_loop_is_independently_promotable(
    body: &Block,
    axis: AxisId,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    scratch_owners: &HashMap<TensorId, ControlScopeId>,
    scope_tree: &ScopeTree,
) -> bool {
    let root_scope = body.scope;
    let is_local_scratch = |tensor: TensorId| -> bool {
        tensor_map
            .get(&tensor)
            .is_some_and(|d| d.role == TensorRole::Scratch)
            && scratch_owners
                .get(&tensor)
                .is_some_and(|&owner| scope_tree.is_inside(owner, root_scope))
    };
    let storage_of = |tensor: TensorId| -> Option<seismic_loop_ir::StorageId> {
        tensor_map.get(&tensor).map(|d| d.view.storage)
    };
    let exact_axis_slot = |indices: &[PureExpr]| -> Option<usize> {
        indices
            .iter()
            .position(|e| matches!(e, PureExpr::Axis(a) if *a == axis))
    };

    // Pass 1: validate every write and record the exact `PureExpr::Axis(axis)`
    // index position per written `StorageId` (and `TensorId` fallback).
    let mut written_storage_slot: HashMap<seismic_loop_ir::StorageId, usize> = HashMap::new();
    let mut written_tensor_slot: HashMap<TensorId, usize> = HashMap::new();

    fn record_write(
        tensor: TensorId,
        slot: usize,
        storage_of: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
        written_storage_slot: &mut HashMap<seismic_loop_ir::StorageId, usize>,
        written_tensor_slot: &mut HashMap<TensorId, usize>,
    ) -> bool {
        if let Some(&prev) = written_tensor_slot.get(&tensor) {
            if prev != slot {
                return false;
            }
        } else {
            written_tensor_slot.insert(tensor, slot);
        }
        if let Some(sid) = storage_of(tensor) {
            if let Some(&prev) = written_storage_slot.get(&sid) {
                if prev != slot {
                    return false;
                }
            } else {
                written_storage_slot.insert(sid, slot);
            }
        }
        true
    }

    fn collect_writes(
        b: &Block,
        axis: AxisId,
        is_local_scratch: &dyn Fn(TensorId) -> bool,
        storage_of: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
        exact_axis_slot: &dyn Fn(&[PureExpr]) -> Option<usize>,
        written_storage_slot: &mut HashMap<seismic_loop_ir::StorageId, usize>,
        written_tensor_slot: &mut HashMap<TensorId, usize>,
    ) -> bool {
        for (_sid, st) in &b.stmts {
            match st {
                Stmt::Return { .. } => return false,
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    if is_local_scratch(*tensor) {
                        continue;
                    }
                    let Some(slot) = exact_axis_slot(indices) else {
                        return false;
                    };
                    if !record_write(
                        *tensor,
                        slot,
                        storage_of,
                        written_storage_slot,
                        written_tensor_slot,
                    ) {
                        return false;
                    }
                }
                Stmt::Repack {
                    dst,
                    dst_batch_indices,
                    ..
                } => {
                    if is_local_scratch(*dst) {
                        continue;
                    }
                    let Some(slot) = exact_axis_slot(dst_batch_indices) else {
                        return false;
                    };
                    if !record_write(
                        *dst,
                        slot,
                        storage_of,
                        written_storage_slot,
                        written_tensor_slot,
                    ) {
                        return false;
                    }
                }
                Stmt::Atomic {
                    op,
                    tensor,
                    indices,
                    ..
                } => {
                    if matches!(op, seismic_lang::intrinsics::AtomicOp::LoadAcquireU64)
                        || is_local_scratch(*tensor)
                    {
                        continue;
                    }
                    let Some(slot) = exact_axis_slot(indices) else {
                        return false;
                    };
                    if !record_write(
                        *tensor,
                        slot,
                        storage_of,
                        written_storage_slot,
                        written_tensor_slot,
                    ) {
                        return false;
                    }
                }
                Stmt::For { body, .. } => {
                    if !collect_writes(
                        body,
                        axis,
                        is_local_scratch,
                        storage_of,
                        exact_axis_slot,
                        written_storage_slot,
                        written_tensor_slot,
                    ) {
                        return false;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if !collect_writes(
                        cond_block,
                        axis,
                        is_local_scratch,
                        storage_of,
                        exact_axis_slot,
                        written_storage_slot,
                        written_tensor_slot,
                    ) || !collect_writes(
                        body,
                        axis,
                        is_local_scratch,
                        storage_of,
                        exact_axis_slot,
                        written_storage_slot,
                        written_tensor_slot,
                    ) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !collect_writes(
                        then_block,
                        axis,
                        is_local_scratch,
                        storage_of,
                        exact_axis_slot,
                        written_storage_slot,
                        written_tensor_slot,
                    ) || !collect_writes(
                        else_block,
                        axis,
                        is_local_scratch,
                        storage_of,
                        exact_axis_slot,
                        written_storage_slot,
                        written_tensor_slot,
                    ) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    if !collect_writes(
        body,
        axis,
        &is_local_scratch,
        &storage_of,
        &exact_axis_slot,
        &mut written_storage_slot,
        &mut written_tensor_slot,
    ) {
        return false;
    }

    // Pass 2: verify every read of any written tensor (or aliased storage)
    // indexes `PureExpr::Axis(axis)` at the exact same index slot.
    let required_slot = |tensor: TensorId| -> Option<usize> {
        if let Some(&slot) = written_tensor_slot.get(&tensor) {
            return Some(slot);
        }
        storage_of(tensor).and_then(|sid| written_storage_slot.get(&sid).copied())
    };

    fn check_reads(
        b: &Block,
        axis: AxisId,
        required_slot: &dyn Fn(TensorId) -> Option<usize>,
    ) -> bool {
        for (_sid, st) in &b.stmts {
            match st {
                Stmt::Load {
                    tensor, indices, ..
                }
                | Stmt::Atomic {
                    tensor, indices, ..
                } => {
                    if let Some(slot) = required_slot(*tensor) {
                        if !matches!(indices.get(slot), Some(PureExpr::Axis(a)) if *a == axis) {
                            return false;
                        }
                    }
                }
                Stmt::Repack {
                    src,
                    src_batch_indices,
                    ..
                } => {
                    if let Some(slot) = required_slot(*src) {
                        if !matches!(src_batch_indices.get(slot), Some(PureExpr::Axis(a)) if *a == axis)
                        {
                            return false;
                        }
                    }
                }
                Stmt::For { body, .. } => {
                    if !check_reads(body, axis, required_slot) {
                        return false;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if !check_reads(cond_block, axis, required_slot)
                        || !check_reads(body, axis, required_slot)
                    {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_reads(then_block, axis, required_slot)
                        || !check_reads(else_block, axis, required_slot)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    check_reads(body, axis, &required_slot)
}

fn stores_reference_axis_or_scratch_set(
    block: &Block,
    axis: AxisId,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    scratch_owners: &HashMap<TensorId, ControlScopeId>,
    scope_tree: &ScopeTree,
    outside_tensors: Option<&HashSet<TensorId>>,
) -> bool {
    let root_scope = block.scope;
    let is_local_scratch = |tensor: TensorId| -> bool {
        tensor_map
            .get(&tensor)
            .is_some_and(|d| d.role == TensorRole::Scratch)
            && (scratch_owners
                .get(&tensor)
                .is_some_and(|&owner| scope_tree.is_inside(owner, root_scope))
                || outside_tensors.is_some_and(|out| !out.contains(&tensor)))
    };
    let mut derived_from_axis: HashSet<ValId> = HashSet::new();
    fn expr_uses_axis(expr: &PureExpr, axis: AxisId, derived: &HashSet<ValId>) -> bool {
        if pure_expr_references_axis(expr, axis) {
            return true;
        }
        match expr {
            PureExpr::Val(v) => derived.contains(v),
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => expr_uses_axis(arg, axis, derived),
            PureExpr::Math { args, .. } => args.iter().any(|a| expr_uses_axis(a, axis, derived)),
            PureExpr::Binary { lhs, rhs, .. } => {
                expr_uses_axis(lhs, axis, derived) || expr_uses_axis(rhs, axis, derived)
            }
            PureExpr::Fma { a, b, c, .. } => {
                expr_uses_axis(a, axis, derived)
                    || expr_uses_axis(b, axis, derived)
                    || expr_uses_axis(c, axis, derived)
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                expr_uses_axis(cond, axis, derived)
                    || expr_uses_axis(then_val, axis, derived)
                    || expr_uses_axis(else_val, axis, derived)
            }
            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
        }
    }
    fn walk_block(
        b: &Block,
        axis: AxisId,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        is_local_scratch: &dyn Fn(TensorId) -> bool,
        derived: &mut HashSet<ValId>,
    ) -> bool {
        for (_sid, st) in &b.stmts {
            match st {
                Stmt::Let { dst, expr, .. } => {
                    if expr_uses_axis(expr, axis, derived) {
                        derived.insert(*dst);
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    if expr_uses_axis(lhs, axis, derived) || expr_uses_axis(rhs, axis, derived) {
                        derived.insert(*dst);
                    }
                }
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    if is_local_scratch(*tensor) {
                        continue;
                    }
                    let in_indices = indices.iter().any(|e| expr_uses_axis(e, axis, derived));
                    let in_view = tensor_map
                        .get(tensor)
                        .is_some_and(|d| sym_expr_references_axis(&d.view.byte_offset, axis));
                    if !in_indices && !in_view {
                        return false;
                    }
                }
                Stmt::Repack {
                    dst,
                    dst_batch_indices,
                    row_unit,
                    k_unit,
                    ..
                } => {
                    if is_local_scratch(*dst) {
                        continue;
                    }
                    let in_indices = dst_batch_indices
                        .iter()
                        .any(|e| expr_uses_axis(e, axis, derived))
                        || row_unit
                            .as_ref()
                            .is_some_and(|e| expr_uses_axis(e, axis, derived))
                        || expr_uses_axis(k_unit, axis, derived);
                    let in_view = tensor_map
                        .get(dst)
                        .is_some_and(|d| sym_expr_references_axis(&d.view.byte_offset, axis));
                    if !in_indices && !in_view {
                        return false;
                    }
                }
                Stmt::Atomic {
                    op,
                    tensor,
                    indices,
                    ..
                } => {
                    if matches!(op, seismic_lang::intrinsics::AtomicOp::LoadAcquireU64)
                        || is_local_scratch(*tensor)
                    {
                        continue;
                    }
                    let in_indices = indices.iter().any(|e| expr_uses_axis(e, axis, derived));
                    let in_view = tensor_map
                        .get(tensor)
                        .is_some_and(|d| sym_expr_references_axis(&d.view.byte_offset, axis));
                    if !in_indices && !in_view {
                        return false;
                    }
                }
                Stmt::For { body, .. } => {
                    if !walk_block(body, axis, tensor_map, is_local_scratch, derived) {
                        return false;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if !walk_block(cond_block, axis, tensor_map, is_local_scratch, derived)
                        || !walk_block(body, axis, tensor_map, is_local_scratch, derived)
                    {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !walk_block(then_block, axis, tensor_map, is_local_scratch, derived)
                        || !walk_block(else_block, axis, tensor_map, is_local_scratch, derived)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
    walk_block(block, axis, tensor_map, &is_local_scratch, &mut derived_from_axis)
}

fn block_has_direct_reduce(
    block: &Block,
    domain_map: &HashMap<WorkDomainId, &WorkDomainRecord>,
    tensors: &[TensorDecl],
    facts: &RangeFacts,
) -> bool {
    let mut local_facts = facts.clone();
    for (_sid, st) in &block.stmts {
        match st {
            Stmt::Check { cond, .. } => local_facts.record_check(cond, tensors),
            Stmt::Let { dst, expr, .. } => local_facts.record_let(*dst, expr),
            Stmt::For { domain, .. } => {
                if domain_map
                    .get(domain)
                    .is_some_and(|r| r.kind == WorkDomainKind::AssociativeReduce)
                {
                    return true;
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                if joins.is_empty() {
                    if let Some(b) = local_facts.eval_bool(cond, tensors) {
                        let live = if b { then_block } else { else_block };
                        if block_has_direct_reduce(live, domain_map, tensors, &local_facts) {
                            return true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn block_has_extractable_contraction(
    block: &Block,
    domain_map: &HashMap<WorkDomainId, &WorkDomainRecord>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    tensors: &[TensorDecl],
    scratch_owners: &HashMap<TensorId, ControlScopeId>,
    program_root_scope: ControlScopeId,
    facts: &RangeFacts,
) -> bool {
    let mut local_facts = facts.clone();
    for (_sid, st) in &block.stmts {
        match st {
            Stmt::Check { cond, .. } => local_facts.record_check(cond, tensors),
            Stmt::Let { dst, expr, .. } => local_facts.record_let(*dst, expr),
            Stmt::For {
                domain,
                axis,
                start,
                end,
                step,
                parallel,
                carries,
                body,
                ..
            } => {
                let kind = domain_map
                    .get(domain)
                    .map(|r| r.kind)
                    .unwrap_or(WorkDomainKind::StraightLine);
                if kind == WorkDomainKind::Contraction
                    && is_valid_contraction_for(carries, body)
                    && contraction_operands_are_2d(body, tensor_map)
                {
                    // A contraction that reads loop-local `TensorRole::Scratch`
                    // (declared inside an enclosing parallel loop, without outer
                    // loop dimensions in its storage) cannot be cut into a
                    // separate `Contract` launch from its loop-local producers
                    // (e.g. `block_attn_res_mix`'s `coeff[S]`).
                    let reads_loop_local_scratch = collect_ordered_load_tensors(body)
                        .into_iter()
                        .any(|tid| {
                            tensor_map
                                .get(&tid)
                                .is_some_and(|d| d.role == TensorRole::Scratch)
                                && scratch_owners
                                    .get(&tid)
                                    .is_some_and(|&owner| owner != program_root_scope)
                        });
                    if !reads_loop_local_scratch {
                        return true;
                    }
                    continue;
                }
                if *parallel || kind == WorkDomainKind::Parallel {
                    let mut inner_facts = local_facts.clone();
                    inner_facts.record_for_axis(*axis, start, end, step, tensors);
                    if block_has_extractable_contraction(
                        body,
                        domain_map,
                        tensor_map,
                        tensors,
                        scratch_owners,
                        program_root_scope,
                        &inner_facts,
                    ) {
                        return true;
                    }
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                if joins.is_empty() {
                    if let Some(b) = local_facts.eval_bool(cond, tensors) {
                        let live = if b { then_block } else { else_block };
                        if block_has_extractable_contraction(
                            live,
                            domain_map,
                            tensor_map,
                            tensors,
                            scratch_owners,
                            program_root_scope,
                            &local_facts,
                        ) {
                            return true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn block_has_loops(block: &Block) -> bool {
    for (_sid, st) in &block.stmts {
        match st {
            Stmt::For { .. } | Stmt::While { .. } => return true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_loops(then_block) || block_has_loops(else_block) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn collect_block_domains(block: &Block, out: &mut Vec<WorkDomainId>) {
    if !out.contains(&block.domain) {
        out.push(block.domain);
    }
    for (_sid, st) in &block.stmts {
        match st {
            Stmt::For { domain, body, .. } => {
                if !out.contains(domain) {
                    out.push(*domain);
                }
                collect_block_domains(body, out);
            }
            Stmt::While {
                domain,
                cond_block,
                body,
                ..
            } => {
                if !out.contains(domain) {
                    out.push(*domain);
                }
                collect_block_domains(cond_block, out);
                collect_block_domains(body, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_block_domains(then_block, out);
                collect_block_domains(else_block, out);
            }
            _ => {}
        }
    }
}

fn collect_stmt_ids_from_block(block: &Block, out: &mut Vec<StmtId>) {
    for (sid, st) in &block.stmts {
        out.push(*sid);
        match st {
            Stmt::For { body, .. } => collect_stmt_ids_from_block(body, out),
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_stmt_ids_from_block(cond_block, out);
                collect_stmt_ids_from_block(body, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_stmt_ids_from_block(then_block, out);
                collect_stmt_ids_from_block(else_block, out);
            }
            _ => {}
        }
    }
}

fn collect_stmt_ids_from_stmt(sid: StmtId, st: &Stmt) -> Vec<StmtId> {
    let mut out = vec![sid];
    match st {
        Stmt::For { body, .. } => collect_stmt_ids_from_block(body, &mut out),
        Stmt::While {
            cond_block, body, ..
        } => {
            collect_stmt_ids_from_block(cond_block, &mut out);
            collect_stmt_ids_from_block(body, &mut out);
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            collect_stmt_ids_from_block(then_block, &mut out);
            collect_stmt_ids_from_block(else_block, &mut out);
        }
        _ => {}
    }
    out
}

fn collect_ordered_load_tensors(block: &Block) -> Vec<TensorId> {
    let mut out = Vec::new();
    fn walk(b: &Block, out: &mut Vec<TensorId>) {
        for (_sid, st) in &b.stmts {
            match st {
                Stmt::Load { tensor, .. } => {
                    if !out.contains(tensor) {
                        out.push(*tensor);
                    }
                }
                Stmt::Repack { src, .. } => {
                    if !out.contains(src) {
                        out.push(*src);
                    }
                }
                Stmt::For { body, .. } => walk(body, out),
                Stmt::While {
                    cond_block, body, ..
                } => {
                    walk(cond_block, out);
                    walk(body, out);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk(then_block, out);
                    walk(else_block, out);
                }
                _ => {}
            }
        }
    }
    walk(block, &mut out);
    out
}

pub(super) fn collect_atomic_tensors(block: &Block, target_op: AtomicOp, out: &mut Vec<TensorId>) {
    for (_sid, st) in &block.stmts {
        collect_atomic_tensors_in_stmt(st, target_op, out);
    }
}

pub(super) fn collect_atomic_tensors_in_stmt(st: &Stmt, target_op: AtomicOp, out: &mut Vec<TensorId>) {
    match st {
        Stmt::Atomic { op, tensor, .. } if *op == target_op => {
            if !out.contains(tensor) {
                out.push(*tensor);
            }
        }
        Stmt::For { body, .. } => collect_atomic_tensors(body, target_op, out),
        Stmt::While {
            cond_block, body, ..
        } => {
            collect_atomic_tensors(cond_block, target_op, out);
            collect_atomic_tensors(body, target_op, out);
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            collect_atomic_tensors(then_block, target_op, out);
            collect_atomic_tensors(else_block, target_op, out);
        }
        _ => {}
    }
}

fn loop_extent(start: &SymExpr, end: &SymExpr, step: &SymExpr) -> SymExpr {
    let norm_start = start.simplify();
    let norm_end = end.simplify();
    let norm_step = step.simplify();
    if let (SymExpr::Const(s), SymExpr::Const(e)) = (&norm_start, &norm_end) {
        if e <= s {
            return SymExpr::Const(0);
        }
        let span = e - s;
        if let SymExpr::Const(st) = norm_step {
            if st > 0 {
                return SymExpr::Const((span + st - 1) / st);
            }
        }
    }
    let span = if norm_start == SymExpr::Const(0) {
        norm_end
    } else {
        SymExpr::Sub(Box::new(norm_end), Box::new(norm_start)).simplify()
    };
    if norm_step == SymExpr::Const(1) {
        span
    } else {
        SymExpr::CeilDiv(Box::new(span), Box::new(norm_step)).simplify()
    }
}

fn parallel_axis_ids(outer_parallel: &[OuterParallelLoop]) -> Vec<u32> {
    outer_parallel.iter().map(|lp| lp.axis.0).collect()
}

/// Collect the delegated inner parallel `(AxisId, extent)` loops when a 2-axis
/// parallel loop's inner body delegates all side effects (`Store`/`Atomic`/`Repack`)
/// to deeper `parallel: true, carries: []` loops (e.g. `choice in 0..K` delegating
/// to `column in 0..H` or `feature in 0..F`), so the schedule promotes
/// `[M, 1, 1]` -> `[M, K, 1]` and binds the inner axes as `ThreadStrided`.
fn collect_delegatable_inner_parallel_axes(body: &Block) -> Vec<(AxisId, SymExpr)> {
    fn has_store(block: &Block) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store { .. } | Stmt::Repack { .. } => return true,
                Stmt::Atomic { op, .. } => {
                    if !matches!(op, seismic_lang::intrinsics::AtomicOp::LoadAcquireU64) {
                        return true;
                    }
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    if has_store(body) {
                        return true;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if has_store(then_block) || has_store(else_block) {
                        return true;
                    }
                }
                Stmt::Let { .. }
                | Stmt::DivRem { .. }
                | Stmt::Load { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
        false
    }

    fn collect_inner(block: &Block, out: &mut Vec<(AxisId, SymExpr)>, seq_depth: u8) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store { .. } | Stmt::Repack { .. } => {
                    return false;
                }
                Stmt::Atomic { op, .. } => {
                    if !matches!(op, seismic_lang::intrinsics::AtomicOp::LoadAcquireU64) {
                        return false;
                    }
                }
                Stmt::For {
                    axis,
                    end,
                    parallel,
                    carries,
                    body,
                    ..
                } => {
                    if *parallel && carries.is_empty() && !matches!(end, SymExpr::Const(1)) {
                        let mut nested = Vec::new();
                        if collect_inner(body, &mut nested, 0) && !nested.is_empty() {
                            out.extend(nested);
                        } else {
                            out.push((*axis, end.clone()));
                        }
                    } else if carries.is_empty() && matches!(end, SymExpr::Const(1)) {
                        if !collect_inner(body, out, seq_depth) {
                            return false;
                        }
                    } else if seq_depth > 0 && carries.is_empty() {
                        if !collect_inner(body, out, seq_depth - 1) {
                            return false;
                        }
                    } else if has_store(body) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !collect_inner(then_block, out, seq_depth)
                        || !collect_inner(else_block, out, seq_depth)
                    {
                        return false;
                    }
                }
                Stmt::While { body, .. } => {
                    if has_store(body) {
                        return false;
                    }
                }
                Stmt::Let { .. }
                | Stmt::DivRem { .. }
                | Stmt::Load { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }
        true
    }

    let mut inner = Vec::new();
    if collect_inner(body, &mut inner, 1) {
        inner
    } else {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::schedule_program;
    use crate::{StepNode, TargetContext};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        ControlScopeId, LoopProgram, PureBinaryOp, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_operand::{BackendTarget, TargetCapabilities};

    fn test_target_ctx() -> TargetContext {
        TargetContext {
            name: "sm120-cuda".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        }
    }

    fn test_cuda_caps() -> TargetCapabilities {
        TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        }
    }

    fn make_linear_recurrence_program(
        start: i64,
        end: i64,
        step: i64,
        carry_dtype: DType,
        init_scalar: ReferenceScalar,
    ) -> LoopProgram {
        let state_val = ValId(1);
        let next_expr = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits()))),
                rhs: Box::new(PureExpr::Val(state_val)),
                dtype: carry_dtype,
            }),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
            dtype: carry_dtype,
        };
        let loop_stmt = Stmt::For {
            domain: WorkDomainId(1),
            axis: AxisId(0),
            start: SymExpr::Const(start),
            end: SymExpr::Const(end),
            step: SymExpr::Const(step),
            parallel: false,
            carries: vec![(state_val, carry_dtype, PureExpr::Const(init_scalar), next_expr)],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        LoopProgram {
            source_hash: 0x1234_5678,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(StmtId(1), loop_stmt)],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Scalar(PureExpr::Val(state_val), carry_dtype),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::SequentialCarry,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        }
    }

    #[test]
    fn non_unit_step_recurrence_preserves_ordered_execution_not_chunked_wy() {
        // S0 = 3, S <- 2*S + 1 over 2..7 step 2 visits t in {2, 4, 6}:
        // 3 -> 7 -> 15 -> 31. Must NOT be rewritten into unit-step ChunkedWy.
        let prog = make_linear_recurrence_program(
            2,
            7,
            2,
            DType::F32,
            ReferenceScalar::F32(3.0f32.to_bits()),
        );
        let art = schedule_program(&prog, &test_target_ctx(), test_cuda_caps())
            .expect("non-unit step recurrence must schedule cleanly");
        let has_chunked_wy = art.step_graph().nodes().iter().any(|n| match n {
            StepNode::Kernel(k) => k
                .graph()
                .nodes
                .iter()
                .any(|sn| matches!(sn.kind, ScheduledNodeKind::ChunkedWy { .. })),
            _ => false,
        });
        assert!(
            !has_chunked_wy,
            "step != 1 recurrence must preserve ordered execution and never emit ChunkedWy"
        );
    }

    #[test]
    fn non_f32_carry_recurrence_never_emits_chunked_wy() {
        let prog = make_linear_recurrence_program(
            0,
            8,
            1,
            DType::U32,
            ReferenceScalar::U32(3),
        );
        let art = schedule_program(&prog, &test_target_ctx(), test_cuda_caps())
            .expect("non-F32 carry recurrence must schedule cleanly");
        let has_chunked_wy = art.step_graph().nodes().iter().any(|n| match n {
            StepNode::Kernel(k) => k
                .graph()
                .nodes
                .iter()
                .any(|sn| matches!(sn.kind, ScheduledNodeKind::ChunkedWy { .. })),
            _ => false,
        });
        assert!(
            !has_chunked_wy,
            "non-F32 carry must preserve ordered execution and never emit ChunkedWy"
        );
    }

    #[test]
    fn hot_if_propagates_cond_reads_and_preserves_nonempty_joins() {
        use seismic_loop_ir::{PhysicalView, RegionParam, StorageAccess, StorageId};

        let cond_val = ValId(1);
        let acc_val = ValId(2);
        let join_val = ValId(3);
        let out_tid = TensorId(0);
        let out_decl = TensorDecl {
            id: out_tid,
            role: TensorRole::Output,
            view: PhysicalView {
                storage: StorageId(0),
                repr: seismic_lang::registry::representation("f32").unwrap(),
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
        };

        let make_hot_if_program =
            |joins: Vec<(RegionParam, RegionValue, RegionValue)>| -> LoopProgram {
            let reduce_for = Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(4),
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![(
                    acc_val,
                    DType::F32,
                    PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                    PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(acc_val)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                        dtype: DType::F32,
                    },
                )],
                body: Block {
                    scope: ControlScopeId(2),
                    domain: WorkDomainId(1),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            };
            let else_store = Stmt::For {
                domain: WorkDomainId(2),
                axis: AxisId(1),
                start: SymExpr::Const(0),
                end: SymExpr::Const(4),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(3),
                    domain: WorkDomainId(2),
                    params: vec![],
                    stmts: vec![(
                        StmtId(3),
                        Stmt::Store {
                            tensor: out_tid,
                            indices: vec![PureExpr::Axis(AxisId(1))],
                            value: PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                            scope: ControlScopeId(3),
                        },
                    )],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            };
            let if_stmt = Stmt::If {
                cond: PureExpr::Val(cond_val),
                then_block: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(StmtId(2), reduce_for)],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                else_block: Block {
                    scope: ControlScopeId(4),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(StmtId(4), else_store)],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                joins,
            };
            LoopProgram {
                source_hash: 0x9999,
                params: vec![RegionParam::Scalar(cond_val, DType::Bool)],
                tensors: vec![out_decl.clone()],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(StmtId(1), if_stmt)],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                result: RegionValue::Tensor(out_tid),
                use_edges: vec![],
                admit: AdmitContract::Standard,
                work_domains: vec![
                    WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::StraightLine,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(1),
                        kind: WorkDomainKind::AssociativeReduce,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(2),
                        kind: WorkDomainKind::Parallel,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                ],
            }
        };

        let target = test_target_ctx();
        let caps = test_cuda_caps();
        let opts = ScheduleProgramOptions::for_tests();

        // Case 1: Empty joins -> flattens both branches and propagates `cond_val`
        // into `reads_vals` of every extracted stage.
        let prog_empty_joins = make_hot_if_program(vec![]);
        let domain_map: HashMap<WorkDomainId, &WorkDomainRecord> = prog_empty_joins
            .work_domains
            .iter()
            .map(|d| (d.id, d))
            .collect();
        let tensor_map: HashMap<TensorId, &TensorDecl> = prog_empty_joins
            .tensors
            .iter()
            .map(|t| (t.id, t))
            .collect();
        let scratch_owners = prog_empty_joins.scratch_owner_scopes();
        let scope_tree = ScopeTree::build(&prog_empty_joins.body);
        let mut ctx = ExtractCtx {
            program: &prog_empty_joins,
            target: &target,
            caps,
            options: &opts,
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            domain_map: &domain_map,
            tensor_map: &tensor_map,
            scratch_owners: &scratch_owners,
            scope_tree: &scope_tree,
            claimed_domains: HashSet::new(),
            eliminated_domains: Vec::new(),
            stages: Vec::new(),
        };
        ctx.extract_block_stages(&prog_empty_joins.body, &[])
            .expect("empty-joins hot if must extract cleanly");
        assert!(
            ctx.stages.len() >= 2,
            "empty-joins hot if should extract then and else branch stages"
        );
        for st in &ctx.stages {
            assert!(
                st.reads_vals.contains(&cond_val),
                "every stage extracted from hot Stmt::If must record cond ValId read"
            );
        }

        // Case 2: Non-empty joins -> must NOT flatten (keeps Stmt::If intact in a
        // single SequentialSingleRoot ExactOrderedParallelOut stage so joins survive).
        let prog_with_joins = make_hot_if_program(vec![(
            RegionParam::Scalar(join_val, DType::F32),
            RegionValue::Scalar(PureExpr::Val(acc_val), DType::F32),
            RegionValue::Scalar(
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                DType::F32,
            ),
        )]);
        let art = schedule_program(&prog_with_joins, &target, caps)
            .expect("hot if with non-empty joins must schedule cleanly");
        let kernel_nodes: Vec<&ScheduledNode> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k.graph().nodes.iter()),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(
            kernel_nodes.len(),
            1,
            "hot if with non-empty joins must stay a single intact stage"
        );
        assert!(
            matches!(
                &kernel_nodes[0].kind,
                ScheduledNodeKind::ExactOrderedParallelOut {
                    parallel_output_axes,
                    ..
                } if parallel_output_axes.is_empty()
            ),
            "hot if with non-empty joins must emit SequentialSingleRoot ExactOrderedParallelOut"
        );
    }

    #[test]
    fn dead_bounds_guard_in_2d_parallel_contraction_extracts_as_contract() {
        use seismic_loop_ir::{PhysicalView, StorageAccess, StorageId, TensorDecl, TensorRole};

        // Mirrors `readout_project_rows` with `I == 0`:
        //   parallel for row in 0..O:
        //     parallel for col in 0..S:
        //       let token = i32(col)
        //       if token < 0 || token >= i32(V):
        //         out[row, col] = -inf
        //       else:
        //         acc = sum_{k in 0..D} f32(rows[row, k]) * f32(weight[token, k])
        //         out[row, col] = acc
        // With `0 <= col < S` and `S <= V`, the bounds check is statically false
        // and the contraction must extract as `ScheduledNodeKind::Contract` rather
        // than falling back to `ExactOrderedParallelOut`.
        let o_dim = 1i64;
        let v_dim = 248_320i64;
        let s_dim = 248_320i64;
        let d_dim = 2560i64;

        let rows_t = TensorId(0);
        let weight_t = TensorId(1);
        let out_t = TensorId(2);

        let row_ax = AxisId(0);
        let col_ax = AxisId(1);
        let k_ax = AxisId(2);

        let a_val = ValId(2);
        let w_val = ValId(3);
        let acc_val = ValId(4);

        let f32_rep = seismic_lang::registry::representation("f32").unwrap();
        let make_tensor = |id: TensorId, role: TensorRole, d0: i64, d1: i64| TensorDecl {
            id,
            role,
            view: PhysicalView {
                storage: StorageId(id.0),
                repr: f32_rep,
                decoded_dtype: DType::F32,
                extents: vec![SymExpr::Const(d0), SymExpr::Const(d1)],
                strides: vec![SymExpr::Const(d1), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: match role {
                    TensorRole::Output => StorageAccess::DeviceReadWrite,
                    _ => StorageAccess::DeviceRead,
                },
                slab: None,
            },
        };

        let k_body = Block {
            scope: ControlScopeId(5),
            domain: WorkDomainId(3),
            params: vec![],
            stmts: vec![
                (
                    StmtId(10),
                    Stmt::Load {
                        dst: a_val,
                        tensor: rows_t,
                        indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(k_ax)],
                        dtype: DType::F32,
                        scope: ControlScopeId(5),
                        component: None,
                    },
                ),
                (
                    StmtId(11),
                    Stmt::Load {
                        dst: w_val,
                        tensor: weight_t,
                        indices: vec![PureExpr::Axis(col_ax), PureExpr::Axis(k_ax)],
                        dtype: DType::F32,
                        scope: ControlScopeId(5),
                        component: None,
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        let contract_for = Stmt::For {
            domain: WorkDomainId(3),
            axis: k_ax,
            start: SymExpr::Const(0),
            end: SymExpr::Const(d_dim),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                acc_val,
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Fma {
                    a: Box::new(PureExpr::Val(a_val)),
                    b: Box::new(PureExpr::Val(w_val)),
                    c: Box::new(PureExpr::Val(acc_val)),
                    dtype: DType::F32,
                },
            )],
            body: k_body,
        };

        let dead_then = Block {
            scope: ControlScopeId(3),
            domain: WorkDomainId(4),
            params: vec![],
            stmts: vec![(
                StmtId(8),
                Stmt::Store {
                    tensor: out_t,
                    indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
                    value: PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits())),
                    scope: ControlScopeId(3),
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        let live_else = Block {
            scope: ControlScopeId(4),
            domain: WorkDomainId(5),
            params: vec![],
            stmts: vec![
                (StmtId(9), contract_for),
                (
                    StmtId(12),
                    Stmt::Store {
                        tensor: out_t,
                        indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
                        value: PureExpr::Val(acc_val),
                        scope: ControlScopeId(4),
                    },
                ),
            ],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        let col_i32 = PureExpr::Cast {
            arg: Box::new(PureExpr::Axis(col_ax)),
            from: DType::I32,
            to: DType::I32,
        };
        let bounds_cond = PureExpr::Binary {
            op: PureBinaryOp::LogicalOr,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Lt,
                lhs: Box::new(col_i32.clone()),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                dtype: DType::Bool,
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Ge,
                lhs: Box::new(col_i32),
                rhs: Box::new(PureExpr::Extent {
                    tensor: weight_t,
                    axis: 0,
                }),
                dtype: DType::Bool,
            }),
            dtype: DType::Bool,
        };

        let col_body = Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(
                StmtId(7),
                Stmt::If {
                    cond: bounds_cond,
                    then_block: dead_then,
                    else_block: live_else,
                    joins: vec![],
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        let row_body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(
                StmtId(5),
                Stmt::For {
                    domain: WorkDomainId(2),
                    axis: col_ax,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(s_dim),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: col_body,
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        };

        let program = LoopProgram {
            source_hash: 0xdead_beef,
            params: vec![],
            tensors: vec![
                make_tensor(rows_t, TensorRole::Input, o_dim, d_dim),
                make_tensor(weight_t, TensorRole::Input, v_dim, d_dim),
                make_tensor(out_t, TensorRole::Output, o_dim, s_dim),
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: row_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(o_dim),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: row_body,
                    },
                )],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(out_t),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(4),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(5),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };

        let target = test_target_ctx();
        let caps = test_cuda_caps();
        let art = schedule_program(&program, &target, caps)
            .expect("2D contraction with provably-dead bounds guard must schedule cleanly");
        let kernel_nodes: Vec<&ScheduledNode> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k.graph().nodes.iter()),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(
            kernel_nodes
                .iter()
                .any(|n| matches!(&n.kind, ScheduledNodeKind::Contract { .. })),
            "2D contraction with provably-dead bounds guard must extract as ScheduledNodeKind::Contract, got {:?}",
            kernel_nodes.iter().map(|n| &n.kind).collect::<Vec<_>>()
        );
        assert!(
            !kernel_nodes
                .iter()
                .any(|n| n.work_domains.contains(&WorkDomainId(4))),
            "dead bounds-guard branch domain must be eliminated, not scheduled"
        );
    }

    #[test]
    fn post_loop_check_does_not_hoist_into_earlier_loop() {
        // Counterexample: a loop publishes when `i >= V` followed by `check(S <= V)`.
        // For S = 2, V = 1 the loop publishes on iteration i = 1 before the trap.
        // `extract_block_stages` must NOT import the post-loop `Stmt::Check` before
        // walking the loop, so the `if i >= V` branch must remain live (not eliminated).
        let out_tid = TensorId(0);
        let v_val = ValId(0);
        let i_ax = AxisId(0);

        let then_block = Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(
                StmtId(10),
                Stmt::Store {
                    tensor: out_tid,
                    indices: vec![PureExpr::Axis(i_ax)],
                    value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                    scope: ControlScopeId(2),
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let else_block = Block {
            scope: ControlScopeId(3),
            domain: WorkDomainId(3),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };
        let loop_body = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: PureBinaryOp::Ge,
                        lhs: Box::new(PureExpr::Axis(i_ax)),
                        rhs: Box::new(PureExpr::Val(v_val)),
                        dtype: DType::Bool,
                    },
                    then_block,
                    else_block,
                    joins: vec![],
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let root_body = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(0),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: i_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Extent {
                            tensor: out_tid,
                            axis: 0,
                        },
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: loop_body,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Check {
                        cond: PureExpr::Binary {
                            op: PureBinaryOp::Le,
                            lhs: Box::new(PureExpr::Extent {
                                tensor: out_tid,
                                axis: 0,
                            }),
                            rhs: Box::new(PureExpr::Val(v_val)),
                            dtype: DType::Bool,
                        },
                        code: 1,
                    },
                ),
            ],
            yields: vec![],
            local_scratches: vec![],
        };

        let program = LoopProgram {
            source_hash: 0xface_b00c,
            params: vec![
                seismic_loop_ir::RegionParam::Scalar(v_val, DType::I32),
                seismic_loop_ir::RegionParam::Tensor(out_tid),
            ],
            tensors: vec![TensorDecl {
                id: out_tid,
                role: TensorRole::Output,
                view: seismic_loop_ir::PhysicalView {
                    storage: seismic_loop_ir::StorageId(0),
                    repr: seismic_lang::registry::dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: seismic_loop_ir::StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            }],
            body: root_body,
            result: RegionValue::Tensor(out_tid),
            use_edges: vec![],
            admit: AdmitContract::Standard,
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };

        let target = test_target_ctx();
        let caps = test_cuda_caps();
        let art = schedule_program(&program, &target, caps)
            .expect("program with post-loop check must schedule cleanly");
        let kernel_nodes: Vec<&ScheduledNode> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k.graph().nodes.iter()),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(
            kernel_nodes
                .iter()
                .any(|n| n.work_domains.contains(&WorkDomainId(2))),
            "post-loop Stmt::Check must NOT eliminate earlier loop's `if i >= V` branch domain"
        );
    }

    #[test]
    fn estimate_tensor_bytes_only_binds_batch_m_on_explicit_batch_sym_match() {
        use seismic_loop_ir::{PhysicalView, StorageAccess, StorageId};
        let f32_repr = seismic_lang::registry::representation("f32").expect("f32 repr");
        let sym_t = SymExpr::Param(ValId(10));
        let sym_m = SymExpr::Param(ValId(20));
        let decl = TensorDecl {
            id: TensorId(0),
            role: TensorRole::Input,
            view: PhysicalView {
                storage: StorageId(0),
                repr: f32_repr,
                decoded_dtype: DType::F32,
                extents: vec![sym_t.clone(), SymExpr::Const(4)],
                strides: vec![SymExpr::Const(4), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                access: StorageAccess::DeviceRead,
                generation: 0,
                slab: None,
            },
        };
        // When `batch_sym` is `None` or `Const`, axis 0 (`sym_t`) must NOT silently bind to `batch_m = 1`!
        let est_none = estimate_tensor_bytes(&decl, 1, None);
        assert_eq!(
            est_none,
            UNKNOWN_SYMBOLIC_EXTENT_FLOOR * 4 * 4,
            "mgxxdf #5: batch_sym=None must not assume axis 0 is batch_m"
        );
        let est_const = estimate_tensor_bytes(&decl, 1, Some(&SymExpr::Const(1)));
        assert_eq!(
            est_const,
            UNKNOWN_SYMBOLIC_EXTENT_FLOOR * 4 * 4,
            "mgxxdf #5: constant batch_sym must not assume axis 0 is batch_m"
        );
        // When `batch_sym` explicitly matches `sym_t`, it binds `batch_m`.
        let est_match = estimate_tensor_bytes(&decl, 8, Some(&sym_t));
        assert_eq!(est_match, 8 * 4 * 4);
        // When `batch_sym` is a different symbolic dim `sym_m`, `sym_t` stays at the floor.
        let est_other = estimate_tensor_bytes(&decl, 8, Some(&sym_m));
        assert_eq!(est_other, UNKNOWN_SYMBOLIC_EXTENT_FLOOR * 4 * 4);
    }

    #[test]
    fn transitive_pre_reduce_let_blocks_peeling_across_runtime_if() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // `let x = rows[row]; let y = x + 1.0;` between load and `AssociativeReduce`,
        // followed by a runtime `if`. Transitive SSA closure must detect `x -> y -> reduce`
        // so the outer `for row` is NOT unsafely peeled across the runtime `if`.
        let src = r#"
fn transitive_pre_reduce(
    rows: tensor[8] f32,
    vals: tensor[8, 64] f32,
    flags: tensor[8] i32,
    out: &mut tensor[8] f32,
):
    for row in 0..8:
        let x = rows[row]
        let y = x + 1.0
        let mut s = 0.0
        for k in 0..64:
            s = s + vals[row, k] * y
        if flags[row] > i32(0):
            out[row] = s
        else:
            out[row] = 0.0
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "transitive_pre_reduce.seismic".into(),
            text: src.into(),
        }]))
        .expect("check");
        let entry = checked
            .entry(
                checked.entry_named("transitive_pre_reduce").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("instantiate");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);
        let art = schedule_program(&prog, &test_target_ctx(), test_cuda_caps())
            .expect("must schedule cleanly without splitting pre-reduce load into a separate stage");
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            kernels.len(),
            1,
            "mu6xww #2b: transitive `let y = x + 1.0` must keep the loop intact in 1 kernel"
        );
    }

    #[test]
    fn wave10b_mr8qk3_4_uniform_let_peels_and_lane_load_blocks_contraction_cut() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // 1. Cheap uniform/rematerializable `Stmt::Let` before a nested `parallel for`
        //    must NOT veto peeling and must schedule cleanly.
        let uniform_src = r#"
fn uniform_let_peel(
    x: tensor[8, 64] f32,
    out: &mut tensor[8, 64] f32,
):
    parallel for row in 0..8:
        let gain = f32(2.0) + f32(1.0)
        parallel for col in 0..64:
            out[row, col] = x[row, col] * gain
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "uniform_let_peel.seismic".into(),
            text: uniform_src.into(),
        }]))
        .expect("check uniform_let_peel");
        let entry = checked
            .entry(
                checked.entry_named("uniform_let_peel").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("instantiate");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);
        let art = schedule_program(&prog, &test_target_ctx(), test_cuda_caps())
            .expect("mr8qk3 #4: uniform Let before nested parallel must schedule cleanly");
        assert!(
            !art.step_graph().nodes().is_empty(),
            "uniform_let_peel must emit scheduled nodes"
        );

        // 2. Non-rematerializable `Lane`-scoped `Load` before a nested contraction
        //    (`body_has_contraction == true`) must NOT be bypassed into a cross-cut
        //    Lane SSA escape; it must schedule cleanly without Global Lane-SSA failure.
        let contraction_src = r#"
fn lane_load_before_contraction(
    rows: tensor[8] f32,
    a: tensor[8, 64] f32,
    b: tensor[64, 64] f32,
    out: &mut tensor[8, 64] f32,
):
    parallel for row in 0..8:
        let scale = rows[row]
        parallel for col in 0..64:
            let mut acc = f32(0.0)
            for k in 0..64:
                acc = fma(a[row, k], b[col, k], acc)
            out[row, col] = acc * scale
"#;
        let checked2 = check_source(SourceSet::new(vec![SourceFile {
            path: "lane_load_before_contraction.seismic".into(),
            text: contraction_src.into(),
        }]))
        .expect("check lane_load_before_contraction");
        let entry2 = checked2
            .entry(
                checked2
                    .entry_named("lane_load_before_contraction")
                    .expect("entry"),
                &ElementBindings::new(),
            )
            .expect("instantiate");
        let prog2 = seismic_loop_ir::lift_entry(&entry2, AdmitContract::Standard);
        let art2 = schedule_program(&prog2, &test_target_ctx(), test_cuda_caps()).expect(
            "mr8qk3 #4: Lane-scoped load flowing into contraction must not escape across a cut",
        );
        assert!(
            !art2.step_graph().nodes().is_empty(),
            "lane_load_before_contraction must emit scheduled nodes"
        );
    }

    #[test]
    fn wave2a_p03_promoted_outer_loop_rejects_loop_carried_raw_hazard() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // Sequential outer loop where iteration `t` reads `out[t - 1, j]` written by
        // iteration `t - 1`: MUST NOT be promoted to an `ExactOrderedParallelOut`
        // grid over `t` (`grid_x == 16`), because iterations are not independent.
        let src = r#"
fn seq_raw_hazard(
    x: tensor[16, 32] f32,
    out: &mut tensor[16, 32] f32,
):
    for t in 0..16:
        parallel for j in 0..32:
            if t == 0:
                out[t, j] = x[t, j]
            else:
                out[t, j] = out[t - 1, j] + x[t, j]
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "seq_raw_hazard.seismic".into(),
            text: src.into(),
        }]))
        .expect("check seq_raw_hazard");
        let entry = checked
            .entry(
                checked.entry_named("seq_raw_hazard").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("instantiate");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);
        let art = schedule_program(&prog, &test_target_ctx(), test_cuda_caps())
            .expect("schedule seq_raw_hazard");
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                assert!(
                    !matches!(k.grid(), DispatchGrid::Direct([SymExpr::Const(16), _, _])),
                    "P0-3: sequential loop reading out[t - 1, j] must not promote `t` to grid_x=16, got {:?}",
                    k.grid()
                );
            }
        }
    }
}


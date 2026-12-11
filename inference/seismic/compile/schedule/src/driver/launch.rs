//! Fusion lowering compatibility, DAG scratch planning, N-D grid/block/budget
//! selection, multi-row warp tiling, and fused kernel emission.

use std::collections::{HashMap, HashSet};

use seismic_lang::registry::{Layout, RepresentationKind};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PureExpr, RegionValue, Stmt, StmtId,
    SymExpr, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind,
};
#[cfg(test)]
use seismic_operand::derive_recipes;
use seismic_operand::{
    derive_recipes_for_precision, BackendTarget, MmaElem, MmaSpec, OperandFormat, OperandView,
    TargetCapabilities,
};

use crate::fusion::{partition_and_fuse_dag_with_geometry, AdmittedLaunchGeometry};
use crate::{
    check_contraction_budget, check_resource_budget, derive_program_val_footprints,
    estimate_kernel_resources, preferred_subgroup_size, solve_contraction_tile_geometry,
    AccessMode, BoundaryStrategy, ContractionFormatGeometry, ContractionPlan, ContractionRoofline,
    CoopReductionDomain, CpuContractionFormatProfile, CpuVectorRegBudget, DagScratchPlan, DagStage,
    DependencyEdgeKind, DispatchGrid, FusedLaunch,
    FusionRejectReason, FusionRule, FusionStage, GpuAxisDim, GridSpecializationBounds,
    KernelGeometryClass, LogicalParticipantMap, LoweringCompatibility, MultiRowWarpMapping,
    ParticipantAxis, ParticipantBinding, PlanBuilder, ReductionOrder, ResourceBudget, ResultEdge,
    RootExecutionMode, ScatterDisjointness, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
    StageAccess, StageDag, StepEdgeKind, StepNodeId, TargetContext, ValueResidency, WarpRowLayout,
};

use super::extract::{
    classify_stage_pattern, collect_block_domains, collect_fma_multiplicand_pair,
    estimate_tensor_bytes, fusion_cost_model, is_valid_contraction_for, node_requires_smem,
    parallel_extents_match, selection_forbids_smem, ExtractedStage, OuterParallelLoop,
};
use super::{
    push_scheduled_kernel, push_scheduled_kernel_with_pipeline, ScheduleError,
    ScheduleProgramOptions,
};

/// True iff `st` is a pure-scalar preamble stage (zero tensor writes, zero
/// observable effects, no inner loops): either a top-level `ControlOrScalar`
/// stage or a parallel-loop-enclosed `ExactOrderedParallelOut` root index/scalar
/// prefix (`reads_vals.is_empty() && reads_tensors.is_empty()`, e.g.
/// `let g_k = group * K` inside `parallel for group in 0..G`).
fn is_pure_scalar_stage(st: &ExtractedStage) -> bool {
    let kind_ok = match &st.fusion_stage.node.kind {
        ScheduledNodeKind::ControlOrScalar { .. } => true,
        ScheduledNodeKind::ExactOrderedParallelOut { .. } => {
            !st.has_inner_loop && st.reads_vals.is_empty() && st.reads_tensors.is_empty()
        }
        _ => false,
    };
    kind_ok && st.writes_tensors.is_empty() && !st.has_observable_effect
}

fn parallel_axes_is_prefix_slice(
    prefix: &[OuterParallelLoop],
    full: &[OuterParallelLoop],
) -> bool {
    prefix.len() <= full.len()
        && prefix
            .iter()
            .zip(full.iter())
            .all(|(x, y)| x.axis == y.axis && x.extent == y.extent)
}

fn parallel_axes_is_prefix(prefix: &ExtractedStage, full: &ExtractedStage) -> bool {
    parallel_axes_is_prefix_slice(&prefix.outer_parallel, &full.outer_parallel)
}

/// Returns true when two non-MMA 2D `Contract` stages with differing `N` extents
/// can legally fuse via segmented horizontal merging (`grid.x = sum_i ceil(N_i / tile_n)`):
/// same `M` extent and shared input activation tensor. Each CTA segment runs inside its
/// own `if (cta_x in seg)` dispatch branch with its own `recipes` and `tile_k`, so
/// siblings with mixed weight formats (`q4k`/`q6k`/`q8`/dense, e.g. `gated_delta_project`
/// `qkv|z|alpha|beta`, `attention_project`, `short_conv_project`, `dense_expand`) merge
/// cleanly.
fn contracts_segmented_horizontal_compatible(a: &ExtractedStage, b: &ExtractedStage) -> bool {
    if a.outer_parallel.len() != 2 || b.outer_parallel.len() != 2 {
        return false;
    }
    if a.outer_parallel[0].extent.simplify() != b.outer_parallel[0].extent.simplify() {
        return false;
    }
    let shares_input = a
        .reads_tensors
        .iter()
        .any(|t| b.reads_tensors.contains(t));
    if !shares_input {
        return false;
    }
    matches!(a.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. })
        && matches!(b.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. })
}

/// If `stmts` (with `parallel_output_axes`) is a single trivial store
/// `y[row, col] = val` or `y[row, col] = cast(val)` consuming `expected_val`,
/// return the destination `TensorId`. Single-owner predicate shared by fusion
/// admission (`DriverLoweringCompat::trivial_store_owner_contract`) and
/// post-fusion segmented store absorption (`fuse_and_plan_scratch`).
fn absorbable_trivial_store_tensor(
    stmts: &[StmtId],
    parallel_output_axes: &[u32],
    expected_val: ValId,
    stmt_map: &HashMap<StmtId, &Stmt>,
) -> Option<TensorId> {
    if stmts.len() != 1 || parallel_output_axes.len() != 2 {
        return None;
    }
    let row_ax = AxisId(parallel_output_axes[0]);
    let col_ax = AxisId(parallel_output_axes[1]);
    let Stmt::Store {
        tensor,
        indices,
        value,
        ..
    } = stmt_map.get(&stmts[0]).copied()?
    else {
        return None;
    };
    let val_matches = match value {
        PureExpr::Val(v) => *v == expected_val,
        PureExpr::Cast { arg, .. } => {
            matches!(arg.as_ref(), PureExpr::Val(v) if *v == expected_val)
        }
        _ => false,
    };
    if val_matches && indices.as_slice() == [PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)] {
        Some(*tensor)
    } else {
        None
    }
}

struct DriverLoweringCompat<'a> {
    stages: &'a [ExtractedStage],
    target: &'a TargetContext,
    caps: TargetCapabilities,
    max_grid_dim: [u32; 3],
    grid_bounds: GridSpecializationBounds,
    physics: crate::TargetPhysics,
    min_ctas_per_sm: u32,
    /// Statement lookup table from `program.body` so fusion admission and
    /// post-fusion absorption share the exact same trivial-store predicate.
    stmt_map: HashMap<StmtId, &'a Stmt>,
    /// Tensor declarations from `program` so `can_co_lower_group` invokes the
    /// exact same `legalize_contract_grid` legality check as launch emission.
    tensor_map: HashMap<TensorId, &'a TensorDecl>,
    /// Weakly-connected component id per stage over direct non-preamble SSA
    /// `ValId` RAW edges. Stages in the same component share a register-carried
    /// SSA dataflow chain (e.g. `vision_linear`'s `Contract -> bias -> clamp ->
    /// store`), whereas unrelated inner-loop stages (e.g. `sum_parts` or
    /// `linear`'s `else` matmul) lie in disjoint components.
    ssa_component: Vec<usize>,
    /// Unique wide-split-eligible `PartitionedReduce` stage index owned by each
    /// SSA component (indexed by `ssa_component[i]`). Propagated to the whole
    /// SSA component so loop-free epilogues sharing a register-carried `ValId`
    /// with a wide reduction never merge with an incompatible neighbor first and
    /// strand the `ValId` across a launch boundary.
    component_wide_reduce: Vec<Option<usize>>,
    #[cfg(test)]
    consumer_lcp_scans: std::cell::Cell<usize>,
}

impl<'a> DriverLoweringCompat<'a> {
    #[cfg(test)]
    fn new(
        stages: &'a [ExtractedStage],
        target: &'a TargetContext,
        caps: TargetCapabilities,
        max_grid_dim: [u32; 3],
        grid_bounds: GridSpecializationBounds,
    ) -> Self {
        Self::with_wide_reduce_eligible(
            stages,
            target,
            caps,
            max_grid_dim,
            grid_bounds,
            crate::TargetPhysics::reference_for_tests(),
            1,
            vec![false; stages.len()],
            HashMap::new(),
            HashMap::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_wide_reduce_eligible(
        stages: &'a [ExtractedStage],
        target: &'a TargetContext,
        caps: TargetCapabilities,
        max_grid_dim: [u32; 3],
        grid_bounds: GridSpecializationBounds,
        physics: crate::TargetPhysics,
        min_ctas_per_sm: u32,
        wide_reduce_eligible: Vec<bool>,
        stmt_map: HashMap<StmtId, &'a Stmt>,
        tensor_map: HashMap<TensorId, &'a TensorDecl>,
    ) -> Self {
        let n = stages.len();
        debug_assert_eq!(wide_reduce_eligible.len(), n);
        let mut val_producers: HashMap<ValId, Vec<usize>> = HashMap::new();
        for (idx, st) in stages.iter().enumerate() {
            for &vid in &st.writes_vals {
                val_producers.entry(vid).or_default().push(idx);
            }
        }
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for c in 0..n {
            for &vid in &stages[c].reads_vals {
                if let Some(prods) = val_producers.get(&vid) {
                    for &p in prods {
                        if p < c && !is_pure_scalar_stage(&stages[p]) {
                            let rp = find(&mut parent, p);
                            let rc = find(&mut parent, c);
                            if rp != rc {
                                parent[rc] = rp;
                            }
                        }
                    }
                }
            }
        }
        let ssa_component: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
        // Map each SSA component root to its unique wide-split-eligible
        // `PartitionedReduce` stage index (None if 0 or >1 wide reduces share
        // the same SSA component).
        let mut comp_counts = vec![0u32; n];
        let mut component_wide_reduce = vec![None; n];
        for (idx, &eligible) in wide_reduce_eligible.iter().enumerate() {
            if eligible {
                let root = ssa_component[idx];
                comp_counts[root] += 1;
                if comp_counts[root] == 1 {
                    component_wide_reduce[root] = Some(idx);
                } else {
                    component_wide_reduce[root] = None;
                }
            }
        }
        Self {
            stages,
            target,
            caps,
            max_grid_dim,
            grid_bounds,
            physics,
            min_ctas_per_sm,
            stmt_map,
            tensor_map,
            ssa_component,
            component_wide_reduce,
            #[cfg(test)]
            consumer_lcp_scans: std::cell::Cell::new(0),
        }
    }

    fn same_ssa_component(&self, a_idx: usize, b_idx: usize) -> bool {
        self.ssa_component[a_idx] == self.ssa_component[b_idx]
    }

    /// Returns `true` iff every tensor written by `a` and read/written by `b`
    /// (and symmetrically written by `b` and read by `a`) is accessed exclusively
    /// with leading indices equal to each stage's `outer_parallel` axes — proving
    /// that each parallel iteration `(outer_0, ...)` is strictly self-contained
    /// with zero cross-CTA memory hazards.
    /// Collect tensors that have a RAW, WAR, or WAW dependency between `a` and `b`
    /// (including `storage_aliases` when two distinct `TensorId`s alias the same
    /// backing `StorageId`).
    fn shared_tensor_dep_set(&self, a: &ExtractedStage, b: &ExtractedStage) -> HashSet<TensorId> {
        let mut shared: HashSet<TensorId> = HashSet::new();
        for &wt in &a.writes_tensors {
            if b.reads_tensors.contains(&wt) || b.writes_tensors.contains(&wt) {
                shared.insert(wt);
            }
        }
        for &wt in &b.writes_tensors {
            if a.reads_tensors.contains(&wt) {
                shared.insert(wt);
            }
        }
        // Also check distinct `TensorId`s aliasing the same backing `StorageId`.
        let a_written_sids: HashSet<_> = a
            .writes_tensors
            .iter()
            .filter_map(|tid| self.tensor_map.get(tid).map(|d| d.view.storage))
            .collect();
        let b_written_sids: HashSet<_> = b
            .writes_tensors
            .iter()
            .filter_map(|tid| self.tensor_map.get(tid).map(|d| d.view.storage))
            .collect();
        if !a_written_sids.is_empty() || !b_written_sids.is_empty() {
            let a_all_sids: HashSet<_> = a
                .reads_tensors
                .iter()
                .chain(a.writes_tensors.iter())
                .filter_map(|tid| self.tensor_map.get(tid).map(|d| d.view.storage))
                .collect();
            let b_all_sids: HashSet<_> = b
                .reads_tensors
                .iter()
                .chain(b.writes_tensors.iter())
                .filter_map(|tid| self.tensor_map.get(tid).map(|d| d.view.storage))
                .collect();
            for &tid in a.reads_tensors.iter().chain(a.writes_tensors.iter()) {
                if let Some(sid) = self.tensor_map.get(&tid).map(|d| d.view.storage) {
                    if (a.writes_tensors.contains(&tid) && b_all_sids.contains(&sid))
                        || (a.reads_tensors.contains(&tid) && b_written_sids.contains(&sid))
                    {
                        shared.insert(tid);
                    }
                }
            }
            for &tid in b.reads_tensors.iter().chain(b.writes_tensors.iter()) {
                if let Some(sid) = self.tensor_map.get(&tid).map(|d| d.view.storage) {
                    if (b.writes_tensors.contains(&tid) && a_all_sids.contains(&sid))
                        || (b.reads_tensors.contains(&tid) && a_written_sids.contains(&sid))
                    {
                        shared.insert(tid);
                    }
                }
            }
        }
        shared
    }

    /// Returns `true` iff every access to a shared tensor in `a` and `b`
    /// indexes its leading `prefix_len` dimensions strictly by each stage's
    /// matching `outer_parallel[..prefix_len]` axes so each CTA iteration is
    /// strictly self-contained with zero cross-CTA memory hazards.
    fn stages_share_tensors_only_at_matching_outer_axes_prefix(
        &self,
        a: &ExtractedStage,
        b: &ExtractedStage,
        shared: &HashSet<TensorId>,
        prefix_len: usize,
    ) -> bool {
        if shared.is_empty() || prefix_len == 0 {
            return false;
        }
        if a.outer_parallel.len() < prefix_len
            || b.outer_parallel.len() < prefix_len
            || !a.outer_parallel[..prefix_len]
                .iter()
                .zip(b.outer_parallel[..prefix_len].iter())
                .all(|(x, y)| x.extent == y.extent)
        {
            return false;
        }
        let check_stage = |st: &ExtractedStage| -> bool {
            let stmts: &[StmtId] = match &st.fusion_stage.node.kind {
                ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
                | ScheduledNodeKind::PartitionedReduce { stmts, .. } => stmts.as_slice(),
                _ => return false,
            };
            let outer_axes: Vec<AxisId> = st.outer_parallel[..prefix_len]
                .iter()
                .map(|ax| ax.axis)
                .collect();
            let check_indices = |indices: &[PureExpr]| -> bool {
                indices.len() >= outer_axes.len()
                    && outer_axes
                        .iter()
                        .enumerate()
                        .all(|(i, ax)| matches!(&indices[i], PureExpr::Axis(a) if a == ax))
            };
            fn check_stmt(
                stmt: &Stmt,
                shared: &HashSet<TensorId>,
                check_indices: &dyn Fn(&[PureExpr]) -> bool,
            ) -> bool {
                match stmt {
                    Stmt::Load {
                        tensor, indices, ..
                    }
                    | Stmt::Store {
                        tensor, indices, ..
                    } => !shared.contains(tensor) || check_indices(indices),
                    Stmt::For { body, .. } => body
                        .stmts
                        .iter()
                        .all(|(_, s)| check_stmt(s, shared, check_indices)),
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        then_block
                            .stmts
                            .iter()
                            .all(|(_, s)| check_stmt(s, shared, check_indices))
                            && else_block
                                .stmts
                                .iter()
                                .all(|(_, s)| check_stmt(s, shared, check_indices))
                    }
                    Stmt::While {
                        cond_block, body, ..
                    } => {
                        cond_block
                            .stmts
                            .iter()
                            .all(|(_, s)| check_stmt(s, shared, check_indices))
                            && body
                                .stmts
                                .iter()
                                .all(|(_, s)| check_stmt(s, shared, check_indices))
                    }
                    Stmt::Atomic { .. } | Stmt::Repack { .. } => false,
                    _ => true,
                }
            }
            stmts.iter().all(|sid| {
                self.stmt_map
                    .get(sid)
                    .is_some_and(|s| check_stmt(s, shared, &check_indices))
            })
        };
        check_stage(a) && check_stage(b)
    }

    fn stages_share_tensors_only_at_matching_outer_axes(
        &self,
        a: &ExtractedStage,
        b: &ExtractedStage,
    ) -> bool {
        let shared = self.shared_tensor_dep_set(a, b);
        if shared.is_empty() || a.outer_parallel.len() != b.outer_parallel.len() {
            return false;
        }
        self.stages_share_tensors_only_at_matching_outer_axes_prefix(
            a,
            b,
            &shared,
            a.outer_parallel.len(),
        )
    }

    /// Returns the sole non-MMA 2D `Contract` producer index if `store_idx` is a
    /// trivial 1-statement `y[row, col] = acc` store epilogue for that contraction.
    fn trivial_store_owner_contract(&self, store_idx: usize) -> Option<usize> {
        trivial_store_owner_contract_in_stages(self.stages, &self.stmt_map, store_idx)
    }

    /// Returns true if `contract_idx` is individually MRW-eligible and every SSA
    /// output read by another stage is consumed solely by an absorbable trivial
    /// 1-statement `y[row, col] = acc` store epilogue.
    fn contract_is_segmented_eligible(&self, contract_idx: usize) -> bool {
        if evaluate_mrw_eligibility(
            self.stages,
            &[contract_idx],
            self.target,
            self.caps,
            self.max_grid_dim,
            &self.grid_bounds,
            None,
            false,
        ) == MrwEligibility::Ineligible
        {
            return false;
        }
        let c = &self.stages[contract_idx];
        let mut sole_store: Option<usize> = None;
        for &val in &c.writes_vals {
            for (i, st) in self.stages.iter().enumerate() {
                if i == contract_idx || !st.reads_vals.contains(&val) {
                    continue;
                }
                if self.trivial_store_owner_contract(i) != Some(contract_idx) {
                    return false;
                }
                if let Some(prev) = sole_store {
                    if prev != i {
                        return false;
                    }
                } else {
                    sole_store = Some(i);
                }
            }
        }
        true
    }

    fn stage_pair_compatible(&self, a_idx: usize, b_idx: usize) -> bool {
        let a = &self.stages[a_idx];
        let b = &self.stages[b_idx];

        // P0-2: Unconditional cross-CTA tensor hazard guard. Whenever `a` and `b`
        // share a tensor RAW/WAR/WAW dependency, they may only fuse if either
        // both run on a single-CTA `[1, 1, 1]` 0D grid, or every access to the
        // shared tensor(s) in BOTH stages indexes the leading shared CTA axes
        // (`outer_parallel[..prefix_len]`) identically — ruling out cross-CTA
        // races on transpose, stencil, gather, or contract prologues across
        // ALL branches below.
        let shared_tensor_deps = self.shared_tensor_dep_set(a, b);
        if !shared_tensor_deps.is_empty() {
            let single_cta_0d = a.outer_parallel.is_empty()
                && b.outer_parallel.is_empty()
                && matches!(
                    (&a.grid, &b.grid),
                    (
                        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
                    )
                );
            if !single_cta_0d {
                let prefix_len = a.outer_parallel.len().min(b.outer_parallel.len());
                if !self.stages_share_tensors_only_at_matching_outer_axes_prefix(
                    a,
                    b,
                    &shared_tensor_deps,
                    prefix_len,
                ) {
                    return false;
                }
            }
        }
        let a_forbids_smem = selection_forbids_smem(a.contraction_selection.as_ref());
        let b_forbids_smem = selection_forbids_smem(b.contraction_selection.as_ref());
        let a_requires_smem = node_requires_smem(&a.fusion_stage.node.kind);
        let b_requires_smem = node_requires_smem(&b.fusion_stage.node.kind);
        if (a_forbids_smem && b_requires_smem) || (b_forbids_smem && a_requires_smem) {
            return false;
        }

        let a_is_contract = matches!(a.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. });
        let b_is_contract = matches!(b.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. });
        let a_is_reduce = matches!(
            a.fusion_stage.node.kind,
            ScheduledNodeKind::PartitionedReduce { .. }
        );
        let b_is_reduce = matches!(
            b.fusion_stage.node.kind,
            ScheduledNodeKind::PartitionedReduce { .. }
        );
        let a_is_pure_scalar = is_pure_scalar_stage(a);
        let b_is_pure_scalar = is_pure_scalar_stage(b);

        if (a_is_pure_scalar
            && parallel_axes_is_prefix(a, b)
            && (!b_is_contract
                || !a.reads_tensors.iter().any(|t| b.writes_tensors.contains(t))))
            || (b_is_pure_scalar
                && parallel_axes_is_prefix(b, a)
                && (!a_is_contract
                    || !b.reads_tensors.iter().any(|t| a.writes_tensors.contains(t))))
        {
            return true;
        }

        // `PartitionedReduce` binds `row = ctaid_x` (1D row-cooperative grid), whereas
        // `Contract` binds `col = ctaid_x, row = ctaid_y` (2D grid): never mix them.
        if (a_is_contract && b_is_reduce) || (b_is_contract && a_is_reduce) {
            return false;
        }

        // Protect wide-split-eligible `PartitionedReduce` SSA components from
        // co-lowering with any external stage that would disqualify
        // `detect_wide_partitioned_reduce_split` (another wide-reduce component,
        // another `PartitionedReduce`, a looped stage, a higher-rank parallel
        // stage, or a tensor-writing preamble that feeds the reduction). Stages
        // within the same SSA component (e.g. a loop-free epilogue storing the
        // reduction's SSA carry) remain fusible and run in Stage 2 (`Merge`).
        let a_wr = self.component_wide_reduce[self.ssa_component[a_idx]];
        let b_wr = self.component_wide_reduce[self.ssa_component[b_idx]];
        if a_wr != b_wr {
            if a_wr.is_some() && b_wr.is_some() {
                return false;
            }
            let (red_idx, other_idx, other) = if let Some(r) = a_wr {
                (r, b_idx, b)
            } else {
                (b_wr.expect("checked a_wr != b_wr"), a_idx, a)
            };
            let red = &self.stages[red_idx];
            let other_disqualifies_split = matches!(
                other.fusion_stage.node.kind,
                ScheduledNodeKind::PartitionedReduce { .. }
                    | ScheduledNodeKind::Contract { .. }
                    | ScheduledNodeKind::ChunkedWy { .. }
                    | ScheduledNodeKind::PreQuantizeActI8 { .. }
            ) || other.has_inner_loop
                || other.outer_parallel.len() > red.outer_parallel.len()
                || (other_idx < red_idx
                    && !other.writes_vals.iter().any(|v| red.reads_vals.contains(v))
                    && other
                        .writes_tensors
                        .iter()
                        .any(|wt| red.reads_tensors.contains(wt)));
            if other_disqualifies_split {
                return false;
            }
        }

        let a_is_mma_contract = matches!(
            &a.fusion_stage.node.kind,
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some())
        );
        let b_is_mma_contract = matches!(
            &b.fusion_stage.node.kind,
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some())
        );

        // Two contractions may horizontally merge when neither is an MMA
        // `TilePipelineSpec` contraction:
        // 1. Same-grid `[N, M, 1]` siblings (e.g. `gate + up` in `dense_expand`).
        // 2. Unequal-`N` segmented horizontal siblings (e.g. `Q(2048) + K(512) + V(512)`
        //    or `qkv | z | alpha | beta`) sharing the same input activation, same `M`,
        //    and compatible operand geometry (`grid.x = sum_i ceil(N_i / tile_n)`).
        if a_is_contract && b_is_contract {
            if a_is_mma_contract || b_is_mma_contract {
                return false;
            }
            if a.grid == b.grid && parallel_extents_match(a, b) {
                return true;
            }
            return self.target.supported_subgroup_sizes[0] >= 4
                && self.contract_is_segmented_eligible(a_idx)
                && self.contract_is_segmented_eligible(b_idx)
                && contracts_segmented_horizontal_compatible(a, b);
        }

        // A contraction only fuses with same-domain 2D epilogues (never with a
        // different-extent prologue, 1D, scalar, WY, or loop-local scratch prologue).
        // An epilogue that consumes the contraction's own SSA accumulator MUST be
        // allowed to fuse even when it stores into a loop-local scratch tensor —
        // cutting between a contraction and its accumulator store strands a
        // Lane-scoped SSA value across a launch boundary.
        // For MMA `TilePipelineSpec` contractions, only fuse stages that directly consume
        // the contraction's SSA accumulator (e.g. `y[row, col] = acc`); downstream
        // tensor-reading stages (`scale_rows`, `glu`, `scatter`) stay in their own
        // fused epilogue launch rather than forcing MMA demotion.
        if a_is_contract || b_is_contract {
            let (contract_idx, contract, contract_is_mma, other_idx, other) = if a_is_contract {
                (a_idx, a, a_is_mma_contract, b_idx, b)
            } else {
                (b_idx, b, b_is_mma_contract, a_idx, a)
            };
            let consumes_contract_val = contract
                .writes_vals
                .iter()
                .any(|v| other.reads_vals.contains(v));
            if contract_is_mma && !consumes_contract_val {
                return false;
            }
            let same_domain_ok = matches!(
                other.fusion_stage.node.kind,
                ScheduledNodeKind::ExactOrderedParallelOut { .. }
            ) && (!other.has_inner_loop || self.same_ssa_component(a_idx, b_idx))
                && (!other.writes_loop_local_scratch || consumes_contract_val)
                && parallel_extents_match(contract, other);
            if same_domain_ok {
                return true;
            }
            // Segmented horizontal contraction sibling's trivial store epilogue.
            if !contract_is_mma
                && self.target.supported_subgroup_sizes[0] >= 4
                && self.contract_is_segmented_eligible(contract_idx)
            {
                if let Some(owner_idx) = self.trivial_store_owner_contract(other_idx) {
                    if owner_idx != contract_idx
                        && self.contract_is_segmented_eligible(owner_idx)
                        && contracts_segmented_horizontal_compatible(
                            contract,
                            &self.stages[owner_idx],
                        )
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        // Side-effectful or tensor-writing `ControlOrScalar` stays isolated.
        let a_is_control = matches!(
            a.fusion_stage.node.kind,
            ScheduledNodeKind::ControlOrScalar { .. }
        );
        let b_is_control = matches!(
            b.fusion_stage.node.kind,
            ScheduledNodeKind::ControlOrScalar { .. }
        );
        if a_is_control || b_is_control {
            return a_is_control && b_is_control && a.grid == b.grid;
        }

        // Never fuse an `ExactOrderedParallelOut` stage with an inner loop with
        // a different-domain or non-`ExactOrderedParallelOut` compute stage
        // (distinct thread/axis mapping). Same-domain 2D `ExactOrderedParallelOut`
        // epilogue stages (e.g. `vision_linear`'s `0..NB` bias -> `0..NC` clamp
        // -> store inside `parallel for row.. parallel for output..`) share the
        // exact same `(row, col)` mapping and may fuse so `Lane`-scoped SSA
        // carries are never severed across launch boundaries.
        let a_is_inner_loop_par = matches!(
            a.fusion_stage.node.kind,
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
        ) && a.has_inner_loop;
        let b_is_inner_loop_par = matches!(
            b.fusion_stage.node.kind,
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
        ) && b.has_inner_loop;
        if a_is_inner_loop_par || b_is_inner_loop_par {
            let both_eopo = matches!(
                a.fusion_stage.node.kind,
                ScheduledNodeKind::ExactOrderedParallelOut { .. }
            ) && matches!(
                b.fusion_stage.node.kind,
                ScheduledNodeKind::ExactOrderedParallelOut { .. }
            );
            let is_readonly_prefix_pair = |prefix: &ExtractedStage, full: &ExtractedStage| {
                prefix.writes_tensors.is_empty()
                    && !prefix.has_observable_effect
                    && !prefix.outer_parallel.is_empty()
                    && prefix.outer_parallel.len() < full.outer_parallel.len()
                    && prefix
                        .outer_parallel
                        .iter()
                        .zip(full.outer_parallel.iter())
                        .all(|(p, f)| p.axis == f.axis && p.extent == f.extent)
            };
            if both_eopo
                && self.same_ssa_component(a_idx, b_idx)
                && (is_readonly_prefix_pair(a, b) || is_readonly_prefix_pair(b, a))
            {
                return true;
            }
            if !(both_eopo
                && a.outer_parallel.len() == 2
                && parallel_extents_match(a, b)
                && self.same_ssa_component(a_idx, b_idx))
            {
                // P4: Same-domain sequential `ExactOrderedParallelOut` stages
                // (1D..=3D, e.g. `gated_delta_step` stages, 1D `[1,1,1]` norm +
                // pointwise epilogues, or a 2D leaf `[M, D]` feeding a 1D
                // row-cooperative `[M]` RMSNorm/Softmax) may fuse across tensor
                // boundaries when every shared written/read tensor is indexed
                // strictly by each stage's leading `outer_parallel` axes (zero
                // cross-CTA memory hazard).
                let is_row_coop_inner_loop_pair =
                    |row_stage: &ExtractedStage, leaf_2d: &ExtractedStage| {
                        row_stage.outer_parallel.len() == 1
                            && leaf_2d.outer_parallel.len() == 2
                            && !leaf_2d.has_inner_loop
                            && !leaf_2d.writes_loop_local_scratch
                            && row_stage.outer_parallel[0].extent
                                == leaf_2d.outer_parallel[0].extent
                    };
                let same_domain_tensor_safe = both_eopo
                    && !a.outer_parallel.is_empty()
                    && a.outer_parallel.len() <= 3
                    && ((parallel_extents_match(a, b)
                        && a.delegated_inner_parallel_axes.is_empty()
                        && b.delegated_inner_parallel_axes.is_empty()
                        && !a.has_observable_effect
                        && !b.has_observable_effect
                        && !a.writes_loop_local_scratch
                        && !b.writes_loop_local_scratch
                        && self.stages_share_tensors_only_at_matching_outer_axes(a, b))
                        || is_row_coop_inner_loop_pair(a, b)
                        || is_row_coop_inner_loop_pair(b, a));
                if !same_domain_tensor_safe {
                    return false;
                }
            }
        }

        if matches!(
            a.fusion_stage.node.kind,
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
        ) && matches!(
            b.fusion_stage.node.kind,
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
        ) {
            let has_val_dep = a.writes_vals.iter().any(|v| b.reads_vals.contains(v))
                || b.writes_vals.iter().any(|v| a.reads_vals.contains(v));
            if a.outer_parallel.len() == 2 && b.outer_parallel.len() == 2 {
                if parallel_extents_match(a, b) {
                    return true;
                }
                if !has_val_dep {
                    if self.target.supported_subgroup_sizes[0] >= 4 {
                        if let (Some(ca), Some(cb)) = (
                            self.trivial_store_owner_contract(a_idx),
                            self.trivial_store_owner_contract(b_idx),
                        ) {
                            if ca != cb
                                && self.contract_is_segmented_eligible(ca)
                                && self.contract_is_segmented_eligible(cb)
                                && contracts_segmented_horizontal_compatible(
                                    &self.stages[ca],
                                    &self.stages[cb],
                                )
                            {
                                return true;
                            }
                        }
                    }
                    return false;
                }
                if a.outer_parallel[0].extent == b.outer_parallel[0].extent {
                    return true;
                }
            }
        }

        // Preserve row-cooperative 1D fusion between a 1-axis stage (e.g. `PartitionedReduce`
        // or 1D `ExactOrderedParallelOut` on `[M]`) and a 2-axis leaf `ExactOrderedParallelOut`
        // on `[M, D]` sharing the same row extent `M` (e.g. RMSNorm / Softmax).
        let is_row_coop_pair = |row_stage: &ExtractedStage, leaf_2d: &ExtractedStage| {
            row_stage.outer_parallel.len() == 1
                && leaf_2d.outer_parallel.len() == 2
                && !leaf_2d.has_inner_loop
                && matches!(
                    leaf_2d.fusion_stage.node.kind,
                    ScheduledNodeKind::ExactOrderedParallelOut { .. }
                )
                && row_stage.outer_parallel[0].extent == leaf_2d.outer_parallel[0].extent
        };
        if is_row_coop_pair(a, b) || is_row_coop_pair(b, a) {
            return true;
        }

        a.grid == b.grid
    }
    /// Compute the Longest Common Prefix (LCP) of `outer_parallel` across all
    /// non-scalar-preamble stages in `consumer_stages` in a single `O(|consumer_stages|)`
    /// scan with zero heap allocation. Returns `None` iff `consumer_stages` has no
    /// non-scalar-preamble consumer.
    fn consumer_domain_lcp(&self, consumer_stages: &[usize]) -> Option<&'a [OuterParallelLoop]> {
        let mut lcp: Option<&'a [OuterParallelLoop]> = None;
        for &c in consumer_stages {
            #[cfg(test)]
            self.consumer_lcp_scans
                .set(self.consumer_lcp_scans.get() + 1);
            let cs = &self.stages[c];
            if cs.outer_parallel.is_empty() && is_pure_scalar_stage(cs) {
                continue;
            }
            lcp = Some(match lcp {
                None => &cs.outer_parallel,
                Some(prev) => {
                    let common = prev
                        .iter()
                        .zip(cs.outer_parallel.iter())
                        .take_while(|(x, y)| x.axis == y.axis && x.extent == y.extent)
                        .count();
                    &prev[..common]
                }
            });
        }
        lcp
    }
}

impl LoweringCompatibility for DriverLoweringCompat<'_> {
    fn geometry_class(&self, _dag: &StageDag, stage_idx: usize) -> KernelGeometryClass {
        let st = &self.stages[stage_idx];
        match &st.fusion_stage.node.kind {
            ScheduledNodeKind::Contract { .. } => KernelGeometryClass::Contraction {
                is_multi_row_warp: st.outer_parallel.len() == 2,
                split_k: st.fusion_stage.effective_split_k(),
            },
            ScheduledNodeKind::ControlOrScalar { .. } => KernelGeometryClass::ScalarControl {
                has_observable_effect: st.has_observable_effect,
            },
            ScheduledNodeKind::PartitionedReduce { .. }
            | ScheduledNodeKind::ChunkedWy { .. }
            | ScheduledNodeKind::PreQuantizeActI8 { .. } => {
                KernelGeometryClass::HierarchicalParallel {
                    cta_rank: st.outer_parallel.len().min(3) as u8,
                    has_inner_loop: true,
                }
            }
            ScheduledNodeKind::ExactOrderedParallelOut { .. } => {
                KernelGeometryClass::HierarchicalParallel {
                    cta_rank: st.outer_parallel.len().min(3) as u8,
                    has_inner_loop: st.has_inner_loop,
                }
            }
        }
    }

    fn can_co_lower(
        &self,
        _dag: &StageDag,
        stage_a: usize,
        stage_b: usize,
        _rule: FusionRule,
        _target: &TargetContext,
    ) -> Result<(), FusionRejectReason> {
        if self.stage_pair_compatible(stage_a, stage_b) {
            Ok(())
        } else {
            Err(FusionRejectReason::LoweringIncompatible {
                detail: format!("stages {stage_a} and {stage_b} have incompatible kernel geometry"),
            })
        }
    }

    fn can_co_lower_group(
        &self,
        _dag: &StageDag,
        merged_stages: &[usize],
        merged_block_threads: u32,
        _rule: FusionRule,
        target: &TargetContext,
    ) -> Result<(), FusionRejectReason> {
        let mut contract_n_extents: Vec<SymExpr> = Vec::new();
        let mut rep_contract: Option<&ExtractedStage> = None;
        for &idx in merged_stages {
            let st = &self.stages[idx];
            if matches!(st.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. })
                && st.outer_parallel.len() >= 2
            {
                let rank = st.outer_parallel.len();
                contract_n_extents.push(st.outer_parallel[rank - 1].extent.simplify());
                if rep_contract.is_none() {
                    rep_contract = Some(st);
                }
            }
        }
        let is_segmented_contracts = contract_n_extents.len() >= 2
            && !contract_n_extents
                .iter()
                .all(|e| *e == contract_n_extents[0]);
        if !is_segmented_contracts {
            return Ok(());
        }
        let Some(rep) = rep_contract else {
            return Ok(());
        };
        let eligibility = evaluate_mrw_eligibility(
            self.stages,
            merged_stages,
            target,
            self.caps,
            self.max_grid_dim,
            &self.grid_bounds,
            Some(merged_block_threads.max(1)),
            false,
        );
        let subgroup = preferred_subgroup_size(target)
            .unwrap_or(target.supported_subgroup_sizes[0])
            .max(1);
        let rank = rep.outer_parallel.len();
        let m_expr = &rep.outer_parallel[rank - 2].extent;
        let z_expr = linearize_parallel_axes(&rep.outer_parallel[..rank - 2]).simplify();
        let n_expr_unaligned = build_segmented_contract_plan(&contract_n_extents, 1).0;
        let is_cpu_rows8 = eligibility == MrwEligibility::CpuRows8;
        let concrete = match eligibility {
            MrwEligibility::Ineligible => {
                return Err(FusionRejectReason::LoweringIncompatible {
                    detail: "segmented horizontal contraction group is MRW-ineligible".to_string(),
                });
            }
            MrwEligibility::CpuRows8 => solve_cpu_mrw_tile_geometry(
                self.stages,
                merged_stages,
                subgroup,
                m_expr,
                &n_expr_unaligned,
                1,
                self.caps,
            ),
            MrwEligibility::StandardWarp => {
                let extra_epilogue_regs =
                    mrw_extra_epilogue_regs(self.stages, merged_stages, &self.stmt_map);
                let fmt_geom = contraction_format_geometry_from_launch(self.stages, merged_stages);
                let Some(geom) = solve_contraction_tile_geometry(
                    fmt_geom,
                    extra_epilogue_regs,
                    self.min_ctas_per_sm,
                    Some(merged_block_threads.max(1)),
                    target,
                    &self.physics,
                ) else {
                    return Err(FusionRejectReason::LoweringIncompatible {
                        detail: "segmented horizontal contraction group has no feasible MRW tile geometry"
                            .to_string(),
                    });
                };
                solve_gpu_mrw_tile_geometry(
                    self.stages,
                    merged_stages,
                    subgroup,
                    m_expr,
                    1,
                    fmt_geom,
                    geom,
                    target,
                    self.caps,
                    &self.physics,
                )
            }
        };
        // Legalize aggregate segmented grid using the exact post-halving /
        // post-doubling concrete MRW layout (`mvrdbs #2` + `mmwyy4`), so
        // preflight and launch emission share a single layout authority and
        // siblings that overflow `max_grid_dim[0]` decline cleanly before merge.
        let (total_n_expr, _) = build_segmented_contract_plan(&contract_n_extents, concrete.tile_n);
        let legalized = legalize_contract_grid(
            m_expr,
            concrete.tile_m,
            &total_n_expr,
            concrete.tile_n,
            &z_expr,
            self.max_grid_dim,
            &self.grid_bounds,
            &self.tensor_map,
            !is_cpu_rows8,
            false,
        );
        let legal_ok = if is_cpu_rows8 {
            matches!(legalized, Some(LegalizedContractGrid::Direct { .. }))
        } else {
            legalized.is_some()
        };
        if !legal_ok {
            return Err(FusionRejectReason::LoweringIncompatible {
                detail: format!(
                    "segmented horizontal contraction aggregate grid for legalized tile ({}x{}) exceeds max_grid_dim={:?}",
                    concrete.tile_n, concrete.tile_m, self.max_grid_dim
                ),
            });
        }
        Ok(())
    }

    fn is_pure_scalar_preamble(&self, _dag: &StageDag, stage_idx: usize) -> bool {
        let st = &self.stages[stage_idx];
        is_pure_scalar_stage(st) && st.reads_tensors.is_empty()
    }

    fn can_replicate_scalar_preamble_stage(
        &self,
        dag: &StageDag,
        stage_idx: usize,
        consumer_stages: &[usize],
    ) -> bool {
        if !self.is_pure_scalar_preamble(dag, stage_idx) {
            return false;
        }
        let cur = &self.stages[stage_idx];
        if cur.outer_parallel.is_empty() {
            return true;
        }
        self.consumer_domain_lcp(consumer_stages)
            .is_some_and(|lcp| parallel_axes_is_prefix_slice(&cur.outer_parallel, lcp))
    }

    fn can_replicate_scalar_preamble_stages(
        &self,
        dag: &StageDag,
        stage_indices: &[usize],
        dest_stages: &[usize],
        required_consumers: &[usize],
    ) -> bool {
        let mut dest_lcp: Option<Option<&[OuterParallelLoop]>> = None;
        let mut req_lcp: Option<Option<&[OuterParallelLoop]>> = None;
        for &stage_idx in stage_indices {
            if !self.is_pure_scalar_preamble(dag, stage_idx) {
                return false;
            }
            let cur = &self.stages[stage_idx];
            if cur.outer_parallel.is_empty() {
                continue;
            }
            let d_lcp = *dest_lcp.get_or_insert_with(|| self.consumer_domain_lcp(dest_stages));
            let r_lcp = *req_lcp.get_or_insert_with(|| self.consumer_domain_lcp(required_consumers));
            if !d_lcp.is_some_and(|lcp| parallel_axes_is_prefix_slice(&cur.outer_parallel, lcp))
                || !r_lcp.is_some_and(|lcp| parallel_axes_is_prefix_slice(&cur.outer_parallel, lcp))
            {
                return false;
            }
        }
        true
    }

    fn stage_mrw_feasible(&self, _dag: &StageDag, stage_idx: usize) -> bool {
        evaluate_mrw_eligibility(
            self.stages,
            &[stage_idx],
            self.target,
            self.caps,
            self.max_grid_dim,
            &self.grid_bounds,
            None,
            false,
        ) != MrwEligibility::Ineligible
    }
}

fn build_stage_dag(
    stages: &[ExtractedStage],
    compat: &DriverLoweringCompat<'_>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> Result<StageDag, ScheduleError> {
    let mut prepared: Vec<FusionStage> = stages.iter().map(|s| s.fusion_stage.clone()).collect();

    // Populate multi-producer `StageAccess` and producer `ResultEdge`s using ALL
    // preceding RAW producers (never collapsing to a single latest producer).
    for i in 0..stages.len() {
        let cur = &stages[i];
        let mut raw_producers: Vec<usize> = Vec::new();
        for p in 0..i {
            let prev = &stages[p];
            let val_dep = cur.reads_vals.iter().any(|v| prev.writes_vals.contains(v));
            let tensor_dep = cur
                .reads_tensors
                .iter()
                .any(|t| prev.writes_tensors.contains(t));
            if val_dep || tensor_dep {
                raw_producers.push(p);
            }
        }

        // Ensure every upstream producer with a real primary SSA result has an
        // explicit `ResultEdge` so `partition_and_fuse_dag` can track
        // `RegisterOnly` vs `OutputResidency::FanOut`. Pure tensor-writing
        // stages without an SSA output are tracked directly as
        // `ScratchValueKey::Tensor(tid)` via `writes_tensors` / `DagEdge` —
        // never inventing a sentinel `ValId(0)`.
        for &p in &raw_producers {
            if prepared[p].node.outputs.is_empty() {
                let prod = &stages[p];
                if let Some(edge_val) = prod.primary_output_val {
                    // For `ExactOrderedParallelOut` and `ControlOrScalar` stages that
                    // already execute `Stmt::Store` directly, avoid emitting a duplicate
                    // `Global(tid)` `ResultEdge` that would trigger `lower.rs`'s fallback
                    // store or falsely bind an arbitrary local `ValId` to `tid`.
                    let already_stores_in_stmts = matches!(
                        prod.fusion_stage.node.kind,
                        ScheduledNodeKind::ExactOrderedParallelOut { .. }
                            | ScheduledNodeKind::ControlOrScalar { .. }
                    ) && !prod.writes_tensors.is_empty();
                    let residency = if already_stores_in_stmts {
                        ValueResidency::Register
                    } else {
                        match prod.primary_output_tensor {
                            Some(tid) => ValueResidency::Global(tid),
                            None => ValueResidency::Register,
                        }
                    };
                    prepared[p].node.outputs.push(ResultEdge {
                        val: edge_val,
                        residency,
                        consumers: Vec::new(),
                    });
                }
            }
        }

        let compat_producers: Vec<usize> = raw_producers
            .iter()
            .copied()
            .filter(|&p| compat.stage_pair_compatible(p, i))
            .collect();

        prepared[i].access = if compat_producers.is_empty() {
            StageAccess::Root
        } else if cur.is_reduction {
            let p_idx = *compat_producers.last().unwrap();
            let prod_extent = prepared[p_idx].output_tile_extent.max(1);
            StageAccess::TileContainedReduction {
                producer: p_idx,
                reduction_extent: prepared[i].output_tile_extent.min(prod_extent),
                slice: None,
            }
        } else if cur.enclosing_parallel_count() > 0 {
            StageAccess::DisjointScatter {
                producers: compat_producers,
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: (0..cur.enclosing_parallel_count() as u8).collect(),
                },
            }
        } else {
            StageAccess::DisjointScatter {
                producers: compat_producers,
                disjointness: ScatterDisjointness::MayAlias,
            }
        };
    }

    let mut dag_stages = Vec::with_capacity(stages.len());
    for (i, st) in stages.iter().enumerate() {
        let single_graph = ScheduledGraph {
            nodes: vec![prepared[i].node.clone()],
        };
        let (block, budget) = choose_block_and_budget(
            &single_graph,
            st.contraction_selection.as_ref(),
            options.min_ctas_per_sm,
            None,
            target,
        )?;
        let mut reads_tensors: Vec<TensorId> = st.reads_tensors.iter().copied().collect();
        reads_tensors.sort_unstable_by_key(|t| t.0);
        let mut writes_tensors: Vec<TensorId> = st.writes_tensors.iter().copied().collect();
        writes_tensors.sort_unstable_by_key(|t| t.0);
        let mut reads_vals: Vec<ValId> = st.reads_vals.iter().copied().collect();
        reads_vals.sort_unstable_by_key(|v| v.0);
        let mut writes_vals: Vec<ValId> = st.writes_vals.iter().copied().collect();
        writes_vals.sort_unstable_by_key(|v| v.0);

        let mut storage_aliases = Vec::new();
        let mut tensor_bytes = HashMap::new();
        for &tid in reads_tensors.iter().chain(writes_tensors.iter()) {
            if let Some(decl) = tensor_map.get(&tid) {
                let pair = (tid, decl.view.storage);
                if !storage_aliases.contains(&pair) {
                    storage_aliases.push(pair);
                }
                let batch_sym = st.outer_parallel.first().map(|p| &p.extent);
                tensor_bytes
                    .entry(tid)
                    .or_insert_with(|| estimate_tensor_bytes(decl, caps.batch_m, batch_sym));
            }
        }

        dag_stages.push(DagStage {
            stage: prepared[i].clone(),
            pattern: classify_stage_pattern(st),
            reads_tensors,
            writes_tensors,
            reads_vals,
            writes_vals,
            storage_aliases,
            has_observable_effect: st.has_observable_effect,
            tensor_bytes,
            budget,
            block_threads: block[0].max(1),
            batch_m: caps.batch_m,
            consumer_cta_fanout: 1,
        });
    }

    let external_tensors: HashSet<TensorId> = tensor_map
        .values()
        .filter(|decl| decl.role != TensorRole::Scratch)
        .map(|decl| decl.id)
        .collect();
    StageDag::from_stages(dag_stages)
        .map(|dag| dag.with_external_tensors(external_tensors))
        .map_err(|detail| ScheduleError::Fusion { detail })
}

pub(super) struct ScheduledDagOutput {
    pub(super) dag: StageDag,
    pub(super) launches: Vec<FusedLaunch>,
    pub(super) launch_participants: Vec<(
        LogicalParticipantMap,
        ResourceBudget,
        Option<crate::TilePipelineSpec>,
    )>,
    pub(super) scratch_plan: DagScratchPlan,
    pub(super) unresolved_cuts: usize,
    /// Post-grid finalized `(producer_launch, consumer_launch)` pairs whose
    /// `BoundaryStrategy::WaveSafePdl` hint was verified wave-safe on the
    /// finalized producer `DispatchGrid` and occupancy budget.
    pub(super) pdl_launch_edges: HashSet<(usize, usize)>,
}

fn static_grid_cta_count(grid: &DispatchGrid) -> Option<u64> {
    let DispatchGrid::Direct(dims) = grid else {
        return None;
    };
    let mut total: u64 = 1;
    for d in dims {
        let SymExpr::Const(v) = d else {
            return None;
        };
        if *v <= 0 {
            return None;
        }
        total = total.checked_mul(*v as u64)?;
    }
    Some(total)
}

fn is_wave_safe_pdl_on_final_grid(
    producer_grid: &DispatchGrid,
    producer_block: [u32; 3],
    producer_budget: ResourceBudget,
    target: &TargetContext,
    physics: &crate::TargetPhysics,
) -> bool {
    if !physics.has_pdl {
        return false;
    }
    let Some(producer_ctas) = static_grid_cta_count(producer_grid) else {
        return false;
    };
    let block_threads = producer_block[0]
        .saturating_mul(producer_block[1])
        .saturating_mul(producer_block[2]);
    let ctas_per_sm = producer_budget
        .min_ctas_per_sm
        .min(producer_budget.max_feasible_ctas_per_sm(block_threads, target, physics));
    if ctas_per_sm == 0 {
        return false;
    }
    let wave_capacity = u64::from(physics.num_sms).saturating_mul(u64::from(ctas_per_sm));
    producer_ctas <= wave_capacity
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fuse_and_plan_scratch(
    program: &LoopProgram,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    stages: &[ExtractedStage],
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> Result<ScheduledDagOutput, ScheduleError> {
    let max_grid_dim = target.max_grid_dim(caps.backend);
    let grid_bounds = GridSpecializationBounds::from_program(program, tensor_map, options, caps);
    let wide_reduce_eligible =
        compute_wide_reduce_eligible(program, stages, target, caps, options, &grid_bounds);
    let mut stmt_map: HashMap<StmtId, &Stmt> = HashMap::new();
    index_program_stmts(&program.body, &mut stmt_map);
    let compat = DriverLoweringCompat::with_wide_reduce_eligible(
        stages,
        target,
        caps,
        max_grid_dim,
        grid_bounds.clone(),
        options.physics,
        options.min_ctas_per_sm,
        wide_reduce_eligible,
        stmt_map.clone(),
        tensor_map.clone(),
    );
    let dag = build_stage_dag(stages, &compat, tensor_map, target, caps, options)?;
    let cost_model = fusion_cost_model(caps, &options.physics);
    let (mut final_plan, admitted_geometries) = partition_and_fuse_dag_with_geometry(
        &dag,
        target,
        &cost_model,
        &options.physics,
        &compat,
    )
    .map_err(|detail| ScheduleError::Fusion { detail })?;
    // Count only unresolved cuts between same-domain kernel-compatible stages
    // (e.g. `split_k > 1`, budget overflow, cycles), not natural domain boundaries.
    let unresolved_cuts = final_plan
        .cuts
        .iter()
        .filter(|c| compat.stage_pair_compatible(c.producer, c.consumer))
        .count();

    // For segmented horizontal contraction launches (unequal-`N` non-MMA contractions
    // fused into one launch), absorb each contraction's trivial 1-statement
    // `y_i[row, col] = acc_i` store epilogue directly into `Contract.outputs`
    // (`ValueResidency::Global(y_i)`) so each CTA segment executes its entire
    // GEMV + store cleanly inside its `cta_x in [seg_start_i, seg_end_i)` guard.
    {
        for launch in &mut final_plan.launches {
            let contract_n_extents: Vec<SymExpr> = launch
                .stage_indices
                .iter()
                .filter_map(|&idx| {
                    let st = &stages[idx];
                    if matches!(
                        &st.fusion_stage.node.kind,
                        ScheduledNodeKind::Contract { recipes, .. }
                            if recipes.iter().all(|(_, r)| r.mma().is_none())
                    ) && st.outer_parallel.len() >= 2
                    {
                        let n = st.outer_parallel.len();
                        Some(st.outer_parallel[n - 1].extent.simplify())
                    } else {
                        None
                    }
                })
                .collect();
            let is_segmented = contract_n_extents.len() >= 2
                && !contract_n_extents
                    .iter()
                    .all(|e| *e == contract_n_extents[0]);
            if !is_segmented {
                continue;
            }
            let mut absorbed_node_indices: HashSet<usize> = HashSet::new();
            let mut absorbed_wds: Vec<(usize, Vec<WorkDomainId>)> = Vec::new();
            let node_count = launch.graph.nodes.len();
            let mut updates: Vec<(usize, ValId, TensorId)> = Vec::new();
            for (c_idx, node) in launch.graph.nodes.iter().enumerate() {
                if !matches!(node.kind, ScheduledNodeKind::Contract { .. }) {
                    continue;
                }
                for edge in &node.outputs {
                    if !matches!(edge.residency, ValueResidency::Register)
                        || edge.consumers.len() != 1
                    {
                        continue;
                    }
                    let s_idx = edge.consumers[0];
                    let Some(s_node) = launch.graph.nodes.get(s_idx) else {
                        continue;
                    };
                    if let ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes,
                    } = &s_node.kind
                    {
                        if let Some(tensor) = absorbable_trivial_store_tensor(
                            stmts,
                            parallel_output_axes,
                            edge.val,
                            &stmt_map,
                        ) {
                            updates.push((c_idx, edge.val, tensor));
                            absorbed_node_indices.insert(s_idx);
                            absorbed_wds.push((c_idx, s_node.work_domains.clone()));
                        }
                    }
                }
            }
            if !absorbed_node_indices.is_empty() {
                for (c_idx, val, tid) in updates {
                    for edge in &mut launch.graph.nodes[c_idx].outputs {
                        if edge.val == val {
                            edge.residency = ValueResidency::Global(tid);
                            edge.consumers.clear();
                        }
                    }
                }
                for (c_idx, wds) in absorbed_wds {
                    launch.graph.nodes[c_idx].work_domains.extend(wds);
                }
                let mut old_to_new: Vec<Option<usize>> = vec![None; node_count];
                let mut new_nodes = Vec::with_capacity(node_count - absorbed_node_indices.len());
                for (old_idx, node) in launch.graph.nodes.drain(..).enumerate() {
                    if !absorbed_node_indices.contains(&old_idx) {
                        old_to_new[old_idx] = Some(new_nodes.len());
                        new_nodes.push(node);
                    }
                }
                for node in &mut new_nodes {
                    for edge in &mut node.outputs {
                        edge.consumers = edge
                            .consumers
                            .iter()
                            .filter_map(|&old_c| old_to_new.get(old_c).copied().flatten())
                            .collect();
                    }
                }
                launch.graph.nodes = new_nodes;
            }
        }
    }

    // `lower/mod.rs` can only absorb a trivial 1-statement `y[row, col] = acc`
    // store into `TilePipelineSpec`'s `mma_store_global_masked` epilogue. When an
    // MMA-tiled `Contract` fuses with a non-trivial epilogue (e.g. `vision_linear`'s
    // `for bias_row in 0..1` + clamp + store, or >1 epilogue stage/stmt), demote
    // the `Contract` node from MMA tiling to standard non-MMA contraction so the
    // launch uses the standard `(col = ctaid_x, row = ctaid_y)` contraction grid
    // and never attaches an incompatible `TilePipelineSpec`.
    let mut stmt_map_for_epilogue: Option<HashMap<StmtId, &Stmt>> = None;
    let mut admitted_mma_grids: Vec<Option<LegalizedContractGrid>> =
        Vec::with_capacity(final_plan.launches.len());
    for launch in &mut final_plan.launches {
        let has_mma_contract = launch.graph.nodes.iter().any(|n| {
            matches!(
                &n.kind,
                ScheduledNodeKind::Contract { recipes, .. }
                    if recipes.iter().any(|(_, r)| r.mma().is_some())
            )
        });
        if !has_mma_contract {
            admitted_mma_grids.push(None);
            continue;
        }
        let smap = stmt_map_for_epilogue.get_or_insert_with(|| {
            let mut m = HashMap::new();
            index_program_stmts(&program.body, &mut m);
            m
        });
        let mut legalized_mma_grid: Option<LegalizedContractGrid> = None;
        let mma_grid_ok = launch.graph.nodes.iter().all(|node| {
            let ScheduledNodeKind::Contract {
                recipes,
                tile_m,
                tile_n,
                ..
            } = &node.kind
            else {
                return true;
            };
            if !recipes.iter().any(|(_, r)| r.mma().is_some()) {
                return true;
            }
            let Some(st) = launch.stage_indices.iter().map(|&idx| &stages[idx]).find(|st| {
                matches!(
                    st.fusion_stage.node.kind,
                    ScheduledNodeKind::Contract { .. }
                )
            }) else {
                return true;
            };
            if st.outer_parallel.len() < 2 {
                return true;
            }
            let n = st.outer_parallel.len();
            let row_loop = &st.outer_parallel[n - 2];
            let col_loop = &st.outer_parallel[n - 1];
            if row_loop.start != SymExpr::Const(0)
                || row_loop.step != SymExpr::Const(1)
                || col_loop.start != SymExpr::Const(0)
                || col_loop.step != SymExpr::Const(1)
            {
                return false;
            }
            let row_ext = &row_loop.extent;
            let col_ext = &col_loop.extent;
            if !node.outputs.iter().all(|edge| match edge.residency {
                ValueResidency::Global(tid) => {
                    mma_output_rect_matches_loops(tid, row_ext, col_ext, tensor_map)
                }
                _ => true,
            }) {
                return false;
            }
            let z_dim = linearize_parallel_axes(&st.outer_parallel[..n - 2]).simplify();
            let Some(plan) = legalize_contract_grid(
                row_ext,
                (*tile_m).max(1),
                col_ext,
                (*tile_n).max(1),
                &z_dim,
                max_grid_dim,
                &grid_bounds,
                tensor_map,
                true,
                true,
            ) else {
                return false;
            };
            if legalized_mma_grid.is_none() {
                legalized_mma_grid = Some(plan);
            }
            true
        });
        if !mma_grid_ok
            || launch_has_nontrivial_contract_epilogue(launch, stages, smap, tensor_map)
        {
            for node in &mut launch.graph.nodes {
                if let ScheduledNodeKind::Contract {
                    recipes,
                    tile_m,
                    tile_n,
                    stages: pipe_stages,
                    use_cp_async,
                    smem_swizzle,
                    ..
                } = &mut node.kind
                {
                    if recipes.iter().any(|(_, r)| r.mma().is_some()) {
                        for (_, recipe) in recipes.iter_mut() {
                            if recipe.mma().is_some() {
                                let eff_prec = options.effective_precision(program.admit);
                                let cands = derive_recipes_for_precision(
                                    recipe.format(),
                                    caps,
                                    &eff_prec,
                                );
                                if let Some(non_mma) = cands.into_iter().find(|c| c.mma().is_none())
                                {
                                    *recipe = non_mma;
                                }
                            }
                        }
                        *tile_m = 1;
                        *tile_n = 1;
                        *pipe_stages = 1;
                        *use_cp_async = false;
                        *smem_swizzle = None;
                    }
                }
            }
            admitted_mma_grids.push(None);
        } else {
            // Absorb a trivial unit-outer-axis identity F32 store epilogue
            // (e.g. `sum[row, group * N + col] = acc` when `group in 0..1`) directly
            // into `Contract.outputs` (`ValueResidency::Global(tid)`) so MMA lowering
            // writes the 2D tile via `mma_store_global_masked` without leaving a
            // rank>2 or offset-indexed `ExactOrderedParallelOut` store node.
            absorb_trivial_mma_unit_outer_store(launch, stages, smap, tensor_map);
            admitted_mma_grids.push(legalized_mma_grid);
        }
    }

    // Respect `min_ctas_per_sm` occupancy cap in the unified CTA SMEM budget
    // BEFORE candidate selection so every candidate evaluates staging + coop +
    // shared-scratch SMEM against the true occupancy-capped target.
    let mut effective_target = target.clone();
    if options.min_ctas_per_sm > 1 {
        let per_cta_for_occupancy = target
            .max_smem_bytes_per_sm
            .checked_div(options.min_ctas_per_sm)
            .unwrap_or(0);
        effective_target.max_smem_bytes_per_cta = target
            .max_smem_bytes_per_cta
            .min(per_cta_for_occupancy);
    }

    // Derive exact typed footprints and pre-estimate per-launch intra-launch
    // shared-scratch SMEM demand BEFORE selecting each launch's winning
    // `LogicalParticipantMap` candidate (no post-hoc scratch overflows).
    let external_tensors: HashSet<TensorId> = program
        .tensors
        .iter()
        .filter(|d| d.role != TensorRole::Scratch)
        .map(|d| d.id)
        .collect();
    let val_footprints = derive_program_val_footprints(program, &dag);
    let scratch_estimator = crate::scratch::LaunchScratchEstimator::new(
        &dag,
        &final_plan,
        &val_footprints,
        &external_tensors,
        Some(program),
    );

    // Select per-launch unified `LogicalParticipantMap` + `ResourceBudget`,
    // honoring fusion-admitted thread ceiling, occupancy, coop/staging/scratch
    // SMEM, and `target.max_grid_dim(caps.backend)` legalization in one pass.
    let scratch_owners = program.scratch_owner_scopes();
    let mut launch_participants: Vec<(
        LogicalParticipantMap,
        ResourceBudget,
        Option<crate::TilePipelineSpec>,
    )> = Vec::with_capacity(final_plan.launches.len());
    let mut launch_staging_smem_bytes: Vec<u32> = Vec::with_capacity(final_plan.launches.len());
    for (launch_idx, ((launch, &admitted), admitted_mma_grid)) in final_plan
        .launches
        .iter()
        .zip(admitted_geometries.iter())
        .zip(admitted_mma_grids.into_iter())
        .enumerate()
    {
        let (pmap, budget, tile_pipeline) = select_launch_participant_map(
            program,
            stages,
            launch_idx,
            launch,
            admitted,
            admitted_mma_grid,
            tensor_map,
            &scratch_owners,
            caps,
            options,
            target,
            &effective_target,
            &scratch_estimator,
            max_grid_dim,
            &grid_bounds,
        )?;
        launch_staging_smem_bytes.push(budget.smem_bytes);
        launch_participants.push((pmap, budget, tile_pipeline));
    }

    // Finalize concrete 3-tier scratch offsets for the winning participant maps,
    // deducting each launch's staging/coop SMEM bytes.
    let scratch_plan = crate::scratch::plan_dag_scratch_with_program(
        &dag,
        &final_plan,
        &val_footprints,
        &launch_staging_smem_bytes,
        &effective_target,
        &external_tensors,
        Some(program),
    )
    .map_err(|detail| ScheduleError::Fusion { detail })?;

    // Structural post-condition check on the exact production partition + scratch plan.
    crate::scratch::verify_partition_and_scratch_plan_with_program(
        &dag,
        &final_plan,
        &scratch_plan,
        &effective_target,
        &external_tensors,
        Some(program),
    )
    .map_err(|e| ScheduleError::Fusion {
        detail: e.to_string(),
    })?;

    // Fold finalized Shared scratch SMEM into each launch's unified `ResourceBudget`,
    // enforcing the explicit `options.min_ctas_per_sm` floor (never silently lowered)
    // while clamping any opportunistic occupancy boost above it against the SMEM cap.
    for (launch_idx, (pmap, budget, _)) in launch_participants.iter_mut().enumerate() {
        budget.smem_bytes = budget
            .smem_bytes
            .saturating_add(scratch_plan.launch_smem_bytes[launch_idx]);
        let blk = pmap.block();
        let block_threads = blk[0].saturating_mul(blk[1]).saturating_mul(blk[2]);
        budget
            .reconcile_min_ctas_per_sm(
                block_threads,
                options.min_ctas_per_sm,
                target,
                &options.physics,
            )
            .map_err(|detail| ScheduleError::PlanBuild { detail })?;
    }

    // Finalize pre-grid `FusionCut.strategy == BoundaryStrategy::PdlCandidate` hints
    // against each producer launch's finalized `DispatchGrid` and occupancy budget.
    let mut stage_to_launch = vec![0usize; stages.len()];
    for (l_idx, launch) in final_plan.launches.iter().enumerate() {
        for &st_idx in &launch.stage_indices {
            stage_to_launch[st_idx] = l_idx;
        }
    }
    let mut pdl_launch_edges: HashSet<(usize, usize)> = HashSet::new();
    for cut in &final_plan.cuts {
        if cut.strategy == BoundaryStrategy::PdlCandidate {
            let l_from = stage_to_launch[cut.producer];
            let l_to = stage_to_launch[cut.consumer];
            if l_from < l_to {
                let (ref prod_pmap, prod_budget, _) = launch_participants[l_from];
                if is_wave_safe_pdl_on_final_grid(
                    prod_pmap.dispatch_grid(),
                    prod_pmap.block(),
                    prod_budget,
                    target,
                    &options.physics,
                ) {
                    pdl_launch_edges.insert((l_from, l_to));
                }
            }
        }
    }

    Ok(ScheduledDagOutput {
        dag,
        launches: final_plan.launches,
        launch_participants,
        scratch_plan,
        unresolved_cuts,
        pdl_launch_edges,
    })
}

/// Single-owner CTA-cooperative block + budget + cooperative-reduction SMEM selector.
/// Evaluates `staging + coop_smem + actual_shared_scratch_smem(blk[0])` against
/// `effective_target` (including `min_ctas_per_sm` occupancy) BEFORE committing
/// a multi-warp block; falls back to a single subgroup (`coop_smem == 0`) if
/// SMEM headroom is insufficient.
#[allow(clippy::too_many_arguments)]
fn select_coop_block_and_budget(
    graph: &ScheduledGraph,
    min_ctas_per_sm: u32,
    max_bx: Option<u32>,
    admitted: AdmittedLaunchGeometry,
    target: &TargetContext,
    effective_target: &TargetContext,
    launch_idx: usize,
    scratch_estimator: &crate::scratch::LaunchScratchEstimator<'_>,
) -> Result<([u32; 3], ResourceBudget, CoopReductionDomain), ScheduleError> {
    let (mut blk, mut bud) = choose_block_and_budget_with_admitted(
        graph,
        None,
        min_ctas_per_sm,
        max_bx,
        Some(admitted),
        target,
    )?;
    let sg = bud
        .required_subgroup_size
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    let mut coop = CoopReductionDomain::for_block(blk[0], sg);
    if coop.smem_bytes > 0 {
        let mut with_smem = bud;
        with_smem.smem_bytes = with_smem.smem_bytes.saturating_add(coop.smem_bytes);
        let fits = scratch_estimator
            .plan_launch_scratch_for_geometry(
                launch_idx,
                blk[0],
                with_smem.smem_bytes,
                effective_target,
            )
            .is_some_and(|shared_scratch| {
                let mut with_total = with_smem;
                with_total.smem_bytes = with_total.smem_bytes.saturating_add(shared_scratch);
                check_resource_budget(with_total, blk[0], effective_target).is_ok()
                    && check_resource_budget(with_smem, blk[0], target).is_ok()
            });
        if fits {
            bud = with_smem;
        } else {
            let min_sg = target.supported_subgroup_sizes[0]
                .max(target.supported_subgroup_sizes[1])
                .max(sg);
            (blk, bud) = choose_block_and_budget_with_admitted(
                graph,
                None,
                min_ctas_per_sm,
                Some(min_sg),
                Some(admitted),
                target,
            )?;
            coop = CoopReductionDomain::for_block(blk[0], sg);
        }
    }
    Ok((blk, bud, coop))
}

fn participant_axis_from_loop(ax: &OuterParallelLoop, binding: ParticipantBinding) -> ParticipantAxis {
    ParticipantAxis {
        axis: ax.axis,
        extent: ax.extent.clone(),
        start: ax.start.clone(),
        step: ax.step.clone(),
        binding,
    }
}

fn sym_expr_dispatch_resolvable(
    expr: &SymExpr,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> bool {
    match expr {
        SymExpr::Const(_) => true,
        SymExpr::Extent { tensor, .. } => tensor_map.get(tensor).is_some_and(|d| {
            matches!(
                d.role,
                TensorRole::Input | TensorRole::Output | TensorRole::InOut
            )
        }),
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            sym_expr_dispatch_resolvable(a, tensor_map)
                && sym_expr_dispatch_resolvable(b, tensor_map)
        }
        SymExpr::Param(_) | SymExpr::Axis(_) => false,
    }
}

/// Single-authority legalized dispatch grid for a tiled/direct 2D+ contraction
/// (MMA or MRW). Produced once by [`legalize_contract_grid`] during admission
/// and consumed directly by emission so admission and emission can never diverge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LegalizedContractGrid {
    /// Direct 3D dispatch `[n_tiles, m_tiles, z_dim]` with all three axes
    /// proven within `max_grid_dim[0..3]`.
    Direct { grid: DispatchGrid },
    /// Linearized `[m_tiles * n_tiles, 1, z_dim]` onto `grid.x`, optionally
    /// capped to `max_grid_dim[0]` with an explicit `CtaGridStrideDomain`.
    LinearizedX {
        grid: DispatchGrid,
        n_tiles: SymExpr,
        m_tiles: SymExpr,
        grid_stride_x: Option<crate::CtaGridStrideDomain>,
    },
}

/// Legalize a 2D+ contraction dispatch grid `(col_ext / tile_n, row_ext / tile_m, z_dim)`
/// against `max_grid_dim` and `grid_bounds`.
///
/// Direct dispatch requires ALL THREE axes (`X`, `Y`, `Z`) to be proven within
/// `max_grid_dim` (never admitting an unbounded `X` dimension when `Y`/`Z` fit).
/// When `Y` is not proven within `max_grid_dim[1]` (and `Z` fits), attempts to
/// flatten `(m_tiles, n_tiles)` onto `grid.x`.
/// Concrete, post-halving / post-doubling MRW tile geometry shared by both
/// fusion preflight (`can_co_lower_group`) and launch emission (`mvrdbs #2`).
struct LegalizedMrwTileGeometry {
    block_x: u32,
    tile_n: u32,
    rows_per_warp: u32,
    tile_m: u32,
    row_layout: WarpRowLayout,
    code_word_schedule: crate::CodeWordSchedule,
}

fn build_segmented_contract_plan(
    contract_n_extents: &[SymExpr],
    tile_n: u32,
) -> (SymExpr, Vec<crate::SegmentedContractSlice>) {
    let mut segments = Vec::with_capacity(contract_n_extents.len());
    let mut cta_base = SymExpr::Const(0);
    for n_ext in contract_n_extents {
        let cta_count = if tile_n <= 1 {
            n_ext.clone()
        } else {
            SymExpr::CeilDiv(
                Box::new(n_ext.clone()),
                Box::new(SymExpr::Const(i64::from(tile_n))),
            )
            .simplify()
        };
        segments.push(crate::SegmentedContractSlice {
            logical_n: n_ext.clone(),
            cta_count: cta_count.clone(),
            cta_base: cta_base.clone(),
        });
        cta_base = SymExpr::Add(Box::new(cta_base), Box::new(cta_count)).simplify();
    }
    let total_n = if tile_n <= 1 {
        cta_base
    } else {
        SymExpr::Mul(
            Box::new(cta_base),
            Box::new(SymExpr::Const(i64::from(tile_n))),
        )
        .simplify()
    };
    (total_n, segments)
}

#[allow(clippy::too_many_arguments)]
fn solve_cpu_mrw_tile_geometry(
    stages: &[ExtractedStage],
    stage_indices: &[usize],
    subgroup: u32,
    m_expr: &SymExpr,
    n_expr: &SymExpr,
    effective_contract_count: u32,
    caps: TargetCapabilities,
) -> LegalizedMrwTileGeometry {
    let cpu_fmt_profile = cpu_contraction_format_profile_from_launch(stages, stage_indices);
    let fmt_geom = contraction_format_geometry_from_launch(stages, stage_indices);
    let mut rows_per_lane = 1u32;
    let mut tile_m = solve_cpu_lane_per_row_tile_m(
        caps.batch_m,
        m_expr,
        effective_contract_count,
        rows_per_lane,
        caps.backend,
        cpu_fmt_profile,
    );
    // Joint `(rows_per_lane, tile_m)` traffic minimization on 32-ZMM
    // AVX-512 VNNI prefill (`batch_m > 1`): one broadcast prequantized
    // `Q8_1` activation sub-block (`group_elems * 1B + 4B scale`) serves
    // `subgroup * rows_per_lane` output rows (`16 * rows_per_lane` on
    // AVX-512). Admit `rows_per_lane = 2` (`tile_n = 32`) iff spill-free
    // under `CpuVectorRegBudget` and strictly lower physical traffic
    // `b_w / tile_m + b_x_prequant / (subgroup * rows_per_lane)`.
    let n_wide_enough = !matches!(
        n_expr.simplify(),
        SymExpr::Const(v) if v < i64::from(subgroup.saturating_mul(2))
    );
    if matches!(
        caps.backend,
        BackendTarget::Cpu {
            has_avx512_vnni: true,
            ..
        }
    ) && caps.batch_m > 1
        && n_wide_enough
    {
        let reg_budget = CpuVectorRegBudget::for_target(caps.backend, cpu_fmt_profile);
        if matches!(
            reg_budget.solve_tile_m(effective_contract_count, 2),
            crate::CpuRegBudgetOutcome::SpillFree { .. }
        ) {
            let tm2 = solve_cpu_lane_per_row_tile_m(
                caps.batch_m,
                m_expr,
                effective_contract_count,
                2,
                caps.backend,
                cpu_fmt_profile,
            );
            let b_w = f64::from(fmt_geom.weight_bytes_per_subblock.max(1));
            let group_elems = (fmt_geom.x_bytes_per_subblock / 4).max(1);
            let b_x_prequant = f64::from(crate::CpuActPreQuantSpec::packet_bytes_for_group(
                group_elems,
            ));
            let cost_1 = b_w / f64::from(tile_m.max(1))
                + b_x_prequant / f64::from(subgroup.max(1));
            let cost_2 = b_w / f64::from(tm2.max(1))
                + b_x_prequant / f64::from(subgroup.saturating_mul(2).max(1));
            if tm2 >= 4 && cost_2 < cost_1 {
                rows_per_lane = 2;
                tile_m = tm2;
            }
        }
    }
    let tile_n = subgroup.saturating_mul(rows_per_lane);
    LegalizedMrwTileGeometry {
        block_x: subgroup,
        tile_n,
        rows_per_warp: tile_n,
        tile_m,
        row_layout: WarpRowLayout::LanePerRow,
        code_word_schedule: crate::CodeWordSchedule::FullSubblockPreload,
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_gpu_mrw_tile_geometry(
    stages: &[ExtractedStage],
    stage_indices: &[usize],
    subgroup: u32,
    m_expr: &SymExpr,
    effective_contract_count: u32,
    fmt_geom: ContractionFormatGeometry,
    committed_geom: crate::ContractionTileGeometry,
    target: &TargetContext,
    caps: TargetCapabilities,
    physics: &crate::TargetPhysics,
) -> LegalizedMrwTileGeometry {
    let warps_per_cta = (committed_geom.block_x / subgroup).max(1);
    let mut rows_per_warp = committed_geom.rows_per_warp.max(1);
    let mut tile_n = warps_per_cta.saturating_mul(rows_per_warp);
    let all_contracts_mma16_paired = tile_n == 16
        && rows_per_warp >= 2
        && rows_per_warp.is_multiple_of(2)
        && stage_indices.iter().all(|&idx| {
            match &stages[idx].fusion_stage.node.kind {
                ScheduledNodeKind::Contract { recipes, .. } => recipes
                    .iter()
                    .find(|(_, r)| {
                        !matches!(r.format().kind(), RepresentationKind::Dense(_))
                    })
                    .is_some_and(|(_, r)| {
                        matches!(
                            r.format().kind(),
                            RepresentationKind::PackedRows(rl)
                                if rl.layout == Layout::Mma16 && !rl.fp4_mma
                        )
                    }),
                _ => true,
            }
        });
    let row_layout = if all_contracts_mma16_paired {
        WarpRowLayout::PairedHalfTile { half_tile: 8 }
    } else {
        WarpRowLayout::Contiguous
    };
    let mrw_lane_rows = if all_contracts_mma16_paired {
        2
    } else {
        rows_per_warp
    };
    let mut tile_m = solve_mrw_tile_m(
        caps.batch_m,
        m_expr,
        mrw_lane_rows,
        effective_contract_count,
        target,
        physics,
    );
    // Joint `(rows_per_warp, tile_m)` traffic minimization:
    // total DRAM bytes per output element is proportional to
    // `b_w / tile_m + b_x / rows_per_warp`. Evaluate halving
    // `rows_per_warp` for any multi-row batch (`batch_m > 1`)
    // and adopt it iff it strictly reduces total DRAM traffic.
    if !all_contracts_mma16_paired && caps.batch_m > 1 && rows_per_warp >= 2 {
        let b_w = f64::from(fmt_geom.weight_bytes_per_subblock.max(1));
        let b_x = f64::from(fmt_geom.x_bytes_per_subblock);
        let cur_bytes_per_out =
            b_w / f64::from(tile_m.max(1)) + b_x / f64::from(rows_per_warp);
        let half_rpw = rows_per_warp / 2;
        let half_tile_m = solve_mrw_tile_m(
            caps.batch_m,
            m_expr,
            half_rpw,
            effective_contract_count,
            target,
            physics,
        );
        let half_bytes_per_out =
            b_w / f64::from(half_tile_m.max(1)) + b_x / f64::from(half_rpw);
        if half_tile_m > tile_m && half_bytes_per_out < cur_bytes_per_out {
            rows_per_warp = half_rpw;
            tile_n = warps_per_cta.saturating_mul(rows_per_warp);
            tile_m = half_tile_m;
        }
    }
    LegalizedMrwTileGeometry {
        block_x: committed_geom.block_x,
        tile_n,
        rows_per_warp,
        tile_m,
        row_layout,
        code_word_schedule: committed_geom.code_word_schedule,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn legalize_contract_grid(
    row_ext: &SymExpr,
    tile_m: u32,
    col_ext: &SymExpr,
    tile_n: u32,
    z_dim: &SymExpr,
    max_grid_dim: [u32; 3],
    grid_bounds: &GridSpecializationBounds,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    allow_grid_stride_x: bool,
    require_z_one_for_linearize: bool,
) -> Option<LegalizedContractGrid> {
    let tm = tile_m.max(1);
    let tn = tile_n.max(1);
    let z_simp = z_dim.simplify();
    if !grid_bounds.dim_proven_within_limit(&z_simp, 1, max_grid_dim[2]) {
        return None;
    }
    let m_tiles = if tm > 1 {
        SymExpr::CeilDiv(
            Box::new(row_ext.clone()),
            Box::new(SymExpr::Const(i64::from(tm))),
        )
        .simplify()
    } else {
        row_ext.simplify()
    };
    let n_tiles = if tn > 1 {
        SymExpr::CeilDiv(
            Box::new(col_ext.clone()),
            Box::new(SymExpr::Const(i64::from(tn))),
        )
        .simplify()
    } else {
        col_ext.simplify()
    };
    let grid_x_ok = grid_bounds.dim_proven_within_limit(col_ext, tn, max_grid_dim[0]);
    let grid_y_ok = grid_bounds.dim_proven_within_limit(row_ext, tm, max_grid_dim[1]);
    if grid_x_ok && grid_y_ok {
        return Some(LegalizedContractGrid::Direct {
            grid: DispatchGrid::Direct([n_tiles, m_tiles, z_simp]),
        });
    }
    if grid_y_ok {
        return None;
    }
    if require_z_one_for_linearize && z_simp != SymExpr::Const(1) {
        return None;
    }
    if !sym_expr_dispatch_resolvable(row_ext, tensor_map)
        || !sym_expr_dispatch_resolvable(col_ext, tensor_map)
    {
        return None;
    }
    let linear_x = SymExpr::Mul(Box::new(m_tiles.clone()), Box::new(n_tiles.clone())).simplify();
    if grid_bounds.dim_proven_within_limit(&linear_x, 1, max_grid_dim[0]) {
        return Some(LegalizedContractGrid::LinearizedX {
            grid: DispatchGrid::Direct([linear_x, SymExpr::Const(1), z_simp]),
            n_tiles,
            m_tiles,
            grid_stride_x: None,
        });
    }
    let linear_x_known_overflow = matches!(&linear_x, SymExpr::Const(v) if *v > i64::from(max_grid_dim[0]))
        || grid_bounds
            .upper_bound(&linear_x)
            .is_some_and(|ub| ub > u64::from(max_grid_dim[0]));
    if allow_grid_stride_x && !linear_x_known_overflow {
        let final_gx = SymExpr::Min(
            Box::new(linear_x.clone()),
            Box::new(SymExpr::Const(i64::from(max_grid_dim[0]))),
        )
        .simplify();
        return Some(LegalizedContractGrid::LinearizedX {
            grid: DispatchGrid::Direct([final_gx, SymExpr::Const(1), z_simp]),
            n_tiles,
            m_tiles,
            grid_stride_x: Some(crate::CtaGridStrideDomain {
                dim: GpuAxisDim::X,
                logical_extent: linear_x,
                physical_cap: max_grid_dim[0],
            }),
        });
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn select_launch_participant_map(
    program: &LoopProgram,
    stages: &[ExtractedStage],
    launch_idx: usize,
    launch: &FusedLaunch,
    admitted: AdmittedLaunchGeometry,
    admitted_mma_grid: Option<LegalizedContractGrid>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    scratch_owners: &HashMap<TensorId, ControlScopeId>,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    target: &TargetContext,
    effective_target: &TargetContext,
    scratch_estimator: &crate::scratch::LaunchScratchEstimator<'_>,
    max_grid_dim: [u32; 3],
    grid_bounds: &GridSpecializationBounds,
) -> Result<(LogicalParticipantMap, ResourceBudget, Option<crate::TilePipelineSpec>), ScheduleError> {
    let effective_admit = options.effective_admit(program.admit);
    let reduction_order = ReductionOrder::from_admit(effective_admit);
    let parallel_root = RootExecutionMode::ParallelGrid.with_reduction_order(reduction_order);
    let default_sg = preferred_subgroup_size(target)
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    let selection = launch
        .stage_indices
        .iter()
        .find_map(|&idx| stages[idx].contraction_selection);
    let contract_count = launch
        .graph
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
        .count();

    // Single-`ExactOrderedParallelOut` launch whose 2-axis parallel loop
    // delegates all side effects to deeper parallel loops (e.g. `routed_gate_up_part`,
    // `routed_down_project`, `routed_gate_up`): promote `[outer_0, 1, 1]` to
    // `[outer_0, outer_1, 1]` with `block_x > 1` so all `(outer_0, outer_1)`
    // pairs execute across CTAs while each CTA block-strides the inner parallel
    // feature/column loops across `tid_x`. Decided post-fusion on the whole
    // launch so `driver.rs` and `lower.rs` agree by construction.
    let promoted_2d_delegated_stage = if contract_count == 0 && target.max_threads_per_cta > 1 {
        let mut eopo: Option<&ExtractedStage> = None;
        let mut eligible = true;
        for &idx in &launch.stage_indices {
            let st = &stages[idx];
            match &st.fusion_stage.node.kind {
                ScheduledNodeKind::ControlOrScalar { .. } => {}
                ScheduledNodeKind::ExactOrderedParallelOut { .. } => {
                    if eopo.is_some() || st.delegated_inner_parallel_axes.is_empty() {
                        eligible = false;
                        break;
                    }
                    eopo = Some(st);
                }
                _ => {
                    eligible = false;
                    break;
                }
            }
        }
        if eligible {
            eopo.filter(|st| {
                st.outer_parallel.len() == 2
                    && !matches!(st.outer_parallel[1].extent, SymExpr::Const(1))
                    && sym_expr_dispatch_resolvable(&st.outer_parallel[0].extent, tensor_map)
                    && sym_expr_dispatch_resolvable(&st.outer_parallel[1].extent, tensor_map)
            })
        } else {
            None
        }
    } else {
        None
    };

    let mut stmt_map_cache: Option<HashMap<StmtId, &Stmt>> = None;

    if let Some(st) = promoted_2d_delegated_stage {
        // When a 2D delegated launch has a single inner parallel axis (`inner_ax`
        // over `inner_ext`, e.g. `attention_decode_k8v4` `layer(F) -> row(M) -> head(KV)`)
        // whose body itself contains inner CTA-cooperative loops/reductions, promote
        // all 3 parallel axes to 3D CTA-direct `grid = [inner_ext, outer_1, outer_0]`
        // (`[KV, M, F]`) with a 128-thread CTA-cooperative block instead of stranding
        // `F = 1, M = 1` on `Grid=(1, 1, 1), Block=(512, 1, 1)` with 504 idle threads.
        let promoted_3d_cta_coop = if st.delegated_inner_parallel_axes.len() == 1
            && grid_bounds.dim_proven_within_limit(&st.outer_parallel[1].extent, 1, max_grid_dim[1])
            && grid_bounds.dim_proven_within_limit(&st.outer_parallel[0].extent, 1, max_grid_dim[2])
        {
            let (inner_ax, inner_ext) = &st.delegated_inner_parallel_axes[0];
            if !matches!(inner_ext, SymExpr::Const(1))
                && sym_expr_dispatch_resolvable(inner_ext, tensor_map)
            {
                let smap = stmt_map_cache.get_or_insert_with(|| {
                    let mut m = HashMap::new();
                    index_program_stmts(&program.body, &mut m);
                    m
                });
                let inner_has_loop =
                    for_axis_body_has_inner_loop_zero_start(&program.body, *inner_ax);
                let supports_coop = inner_has_loop
                    && launch_supports_outer_cta_coop(launch, effective_admit, smap, Some(*inner_ax));
                if supports_coop {
                    Some((*inner_ax, inner_ext.clone()))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some((_inner_ax, inner_ext)) = promoted_3d_cta_coop {
            let max_bx = Some(solve_wave_saturated_block_x(
                target,
                &options.physics,
                caps,
                None,
            ));
            let (blk, bud, coop) = select_coop_block_and_budget(
                &launch.graph,
                options.min_ctas_per_sm,
                max_bx,
                admitted,
                target,
                effective_target,
                launch_idx,
                scratch_estimator,
            )?;
            if blk[0] > 1 {
                let grid = DispatchGrid::Direct([
                    inner_ext,
                    st.outer_parallel[1].extent.clone(),
                    st.outer_parallel[0].extent.clone(),
                ]);
                let mut pmap = LogicalParticipantMap {
                    root_mode: parallel_root,
                    grid,
                    block: blk,
                    subgroup_size: bud.required_subgroup_size.unwrap_or(default_sg),
                    axes: Vec::new(),
                    coop_reduction: Some(coop),
                    multi_row_warp_mapping: None,
                    online_softmax_split_eligible: false,
                    promoted_output_axes: Vec::new(),
                    grid_stride_domains: Vec::new(),
                };
                for &st_idx in &launch.stage_indices {
                    let stage = &stages[st_idx];
                    if matches!(
                        stage.fusion_stage.node.kind,
                        ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    ) && stage.outer_parallel.len() == 2
                        && stage.delegated_inner_parallel_axes.len() == 1
                    {
                        let ax0 = &stage.outer_parallel[0];
                        let ax1 = &stage.outer_parallel[1];
                        let (inner_ax, inner_ext) = &stage.delegated_inner_parallel_axes[0];
                        pmap.push_axis(participant_axis_from_loop(
                            ax0,
                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::Z },
                        ));
                        pmap.push_axis(participant_axis_from_loop(
                            ax1,
                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                        ));
                        pmap.push_axis(ParticipantAxis::unit(
                            *inner_ax,
                            inner_ext.clone(),
                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                        ));
                    }
                }
                return Ok((pmap, bud, None));
            }
        }

        // Generic warp-tiled N-distribution for 2D delegated launches whose
        // inner parallel axes contain F32 associative reduction loops (e.g.
        // `routed_gate_up` over `feature in 0..F`, `routed_down` over `column in 0..H`):
        // instead of stranding `[M=1, K=8, 1]` on 8 CTAs with uncoalesced serial K-loops,
        // tile `N` across `grid.x = CeilDiv(N, warps_per_cta)` with `outer_1` on `grid.y`
        // and `outer_0` on `grid.z`, binding each `N`-extent delegated axis as `WarpTiled`
        // so every warp cooperatively reduces the inner K-loop with `simd_shuffle_xor`.
        if effective_admit == AdmitContract::Standard {
            let sg = target.supported_subgroup_sizes[0];
            if sg >= 8
                && sg.is_power_of_two()
                && grid_bounds.dim_proven_within_limit(
                    &st.outer_parallel[0].extent,
                    1,
                    max_grid_dim[2],
                )
                && grid_bounds.dim_proven_within_limit(
                    &st.outer_parallel[1].extent,
                    1,
                    max_grid_dim[1],
                )
            {
                let external_tensors: HashSet<TensorId> = stages
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| !launch.stage_indices.contains(idx))
                    .flat_map(|(_, s)| {
                        s.reads_tensors
                            .iter()
                            .chain(s.writes_tensors.iter())
                            .copied()
                    })
                    .collect();
                if let Some((tiled_ext, warp_tiled_axes)) =
                    find_warp_tiled_delegated_extent(st, program, tensor_map, &external_tensors)
                {
                    let max_bx = Some(solve_wave_saturated_block_x(
                        target,
                        &options.physics,
                        caps,
                        None,
                    ));
                    let (blk, bud) = choose_block_and_budget_with_admitted(
                        &launch.graph,
                        None,
                        options.min_ctas_per_sm,
                        max_bx,
                        Some(admitted),
                        target,
                    )?;
                    if blk[0] >= sg && blk[0] % sg == 0 {
                        let tile_n = (blk[0] / sg).max(1);
                        let grid = DispatchGrid::Direct([
                            SymExpr::CeilDiv(
                                Box::new(tiled_ext),
                                Box::new(SymExpr::Const(i64::from(tile_n))),
                            ),
                            st.outer_parallel[1].extent.clone(),
                            st.outer_parallel[0].extent.clone(),
                        ]);
                        let mut pmap = LogicalParticipantMap {
                            root_mode: parallel_root,
                            grid,
                            block: blk,
                            subgroup_size: bud.required_subgroup_size.unwrap_or(sg),
                            axes: Vec::new(),
                            coop_reduction: None,
                            multi_row_warp_mapping: None,
                            online_softmax_split_eligible: false,
                            promoted_output_axes: Vec::new(),
                            grid_stride_domains: Vec::new(),
                        };
                        for &st_idx in &launch.stage_indices {
                            let stage = &stages[st_idx];
                            if matches!(
                                stage.fusion_stage.node.kind,
                                ScheduledNodeKind::ExactOrderedParallelOut { .. }
                            ) && stage.outer_parallel.len() == 2
                            {
                                pmap.push_axis(participant_axis_from_loop(
                                    &stage.outer_parallel[0],
                                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Z },
                                ));
                                pmap.push_axis(participant_axis_from_loop(
                                    &stage.outer_parallel[1],
                                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                                ));
                                for (ax, ext) in &stage.delegated_inner_parallel_axes {
                                    let binding = if warp_tiled_axes.contains(ax) {
                                        ParticipantBinding::WarpTiled {
                                            subgroup_size: sg,
                                            items_per_warp: 1,
                                        }
                                    } else {
                                        ParticipantBinding::ThreadStrided { block_x: blk[0] }
                                    };
                                    pmap.push_axis(ParticipantAxis::unit(*ax, ext.clone(), binding));
                                }
                            }
                        }
                        return Ok((pmap, bud, None));
                    }
                }
            }
        }

        // If the 2D delegated launch also contains a non-delegated inner carry-reduction
        // loop (e.g. `rms_concat`'s RMS reduction `for h in 0..H` preceding the delegated
        // write loop), `Promoted2dDelegated` only thread-strides the delegated store loop
        // and runs the reduction serially on every thread. Yield to `Outer2dCtaCoop` so
        // BOTH the reduction and store loops execute CTA-cooperatively.
        let has_non_delegated_carry_reduction = {
            let smap = stmt_map_cache.get_or_insert_with(|| {
                let mut m = HashMap::new();
                index_program_stmts(&program.body, &mut m);
                m
            });
            let mut excluded_axes: Vec<AxisId> =
                st.outer_parallel.iter().map(|a| a.axis).collect();
            excluded_axes.extend(st.delegated_inner_parallel_axes.iter().map(|(a, _)| *a));
            fn stmt_has_non_delegated_carry(
                stmt: &Stmt,
                excluded: &[AxisId],
                allows_float_reassoc: bool,
            ) -> bool {
                match stmt {
                    Stmt::For {
                        axis,
                        end,
                        carries,
                        body,
                        ..
                    } => {
                        if !excluded.contains(axis)
                            && !carries.is_empty()
                            && !matches!(end, SymExpr::Const(1))
                            && carries.iter().all(|(_, dt, _, _)| {
                                matches!(dt, DType::I32 | DType::U32)
                                    || (*dt == DType::F32 && allows_float_reassoc)
                            })
                        {
                            return true;
                        }
                        body.stmts.iter().any(|(_, s)| {
                            stmt_has_non_delegated_carry(s, excluded, allows_float_reassoc)
                        })
                    }
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        then_block.stmts.iter().any(|(_, s)| {
                            stmt_has_non_delegated_carry(s, excluded, allows_float_reassoc)
                        }) || else_block.stmts.iter().any(|(_, s)| {
                            stmt_has_non_delegated_carry(s, excluded, allows_float_reassoc)
                        })
                    }
                    _ => false,
                }
            }
            let allows_float = reduction_order.allows_float_reassociation();
            let has_red = match &st.fusion_stage.node.kind {
                ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } => stmts.iter().any(
                    |sid| {
                        smap.get(sid).is_some_and(|s| {
                            stmt_has_non_delegated_carry(s, &excluded_axes, allows_float)
                        })
                    },
                ),
                _ => false,
            };
            has_red && launch_supports_outer_cta_coop(launch, effective_admit, smap, None)
        };

        if !has_non_delegated_carry_reduction {
            let (block, budget) = choose_block_and_budget_with_admitted(
                &launch.graph,
                selection.as_ref(),
                options.min_ctas_per_sm,
                None,
                Some(admitted),
                target,
            )?;
            if block[0] > 1 {
                let grid = DispatchGrid::Direct([
                    st.outer_parallel[0].extent.clone(),
                    st.outer_parallel[1].extent.clone(),
                    SymExpr::Const(1),
                ]);
                let mut pmap = LogicalParticipantMap {
                    root_mode: parallel_root,
                    grid,
                    block,
                    subgroup_size: budget.required_subgroup_size.unwrap_or(default_sg),
                    axes: Vec::new(),
                    coop_reduction: None,
                    multi_row_warp_mapping: None,
                    online_softmax_split_eligible: false,
                    promoted_output_axes: Vec::new(),
                    grid_stride_domains: Vec::new(),
                };
                for &st_idx in &launch.stage_indices {
                    let stage = &stages[st_idx];
                    if matches!(
                        stage.fusion_stage.node.kind,
                        ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    ) && stage.outer_parallel.len() == 2
                    {
                        pmap.push_axis(participant_axis_from_loop(
                            &stage.outer_parallel[0],
                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                        ));
                        pmap.push_axis(participant_axis_from_loop(
                            &stage.outer_parallel[1],
                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                        ));
                        for (ax, ext) in &stage.delegated_inner_parallel_axes {
                            pmap.push_axis(ParticipantAxis::unit(
                                *ax,
                                ext.clone(),
                                ParticipantBinding::ThreadStrided { block_x: block[0] },
                            ));
                        }
                    }
                }
                pmap.legalize_grid(max_grid_dim, &GridSpecializationBounds::default());
                return Ok((pmap, budget, None));
            }
        }
    }

    // Outer 2D `WorkDomainKind::Parallel` loop over inner sequential work (e.g.
    // `attention_decode` / `attention_prefill` `(row, kv_head)`): when every stage
    // has the same 2D outer parallel extents with non-trivial inner parallel axis
    // (`outer_1.extent != Const(1)`) and at least one stage has an inner loop,
    // launch 1 CTA per `(outer_0, outer_1)` on `[outer_1, outer_0, 1]` so every
    // `(row, kv_head)` runs concurrently across SMs/CUs (including `M = 1` decode).
    let compute_stages: Vec<&ExtractedStage> = launch
        .stage_indices
        .iter()
        .map(|&idx| &stages[idx])
        .filter(|st| !is_pure_scalar_stage(st))
        .collect();

    let outer_2d_rep: Option<&ExtractedStage> = compute_stages
        .iter()
        .copied()
        .find(|st| {
            matches!(
                st.fusion_stage.node.kind,
                ScheduledNodeKind::ExactOrderedParallelOut { .. }
            ) && st.outer_parallel.len() == 2
        });

    let outer_2d_shape_ok = if let Some(first) = outer_2d_rep {
        let has_inner_loop = compute_stages.iter().any(|st| st.has_inner_loop);
        let unit_outer0_has_inner_par = matches!(first.outer_parallel[0].extent, SymExpr::Const(1))
            && compute_stages.len() == 1
            && {
                let smap = stmt_map_cache.get_or_insert_with(|| {
                    let mut m = HashMap::new();
                    index_program_stmts(&program.body, &mut m);
                    m
                });
                inner_parallel_cta_coop_axis_under_1d_outer(
                    launch,
                    stages,
                    effective_admit,
                    smap,
                    tensor_map,
                )
                .is_some()
            };
        has_inner_loop
            && !unit_outer0_has_inner_par
            && sym_expr_dispatch_resolvable(&first.outer_parallel[0].extent, tensor_map)
            && sym_expr_dispatch_resolvable(&first.outer_parallel[1].extent, tensor_map)
            && compute_stages.iter().all(|st| {
                matches!(
                    st.fusion_stage.node.kind,
                    ScheduledNodeKind::ExactOrderedParallelOut { .. }
                ) && (parallel_extents_match(first, st)
                    || (!st.has_inner_loop
                        && st.writes_tensors.is_empty()
                        && !st.has_observable_effect
                        && parallel_axes_is_prefix(st, first)))
            })
    } else {
        false
    };

    let outer_2d_small_inner_only = if outer_2d_shape_ok {
        let sg = target.supported_subgroup_sizes[0];
        if sg >= 8 {
            let smap = stmt_map_cache.get_or_insert_with(|| {
                let mut m = HashMap::new();
                index_program_stmts(&program.body, &mut m);
                m
            });
            launch_only_has_small_inner_loops(launch, smap, sg)
        } else {
            false
        }
    } else {
        false
    };

    let (outer_2d_parallel_over_seq, outer_2d_linearize_x) = if outer_2d_shape_ok
        && !outer_2d_small_inner_only
    {
        let first = outer_2d_rep.expect("outer_2d_shape_ok requires 2D rep");
        let grid_y_ok =
            grid_bounds.dim_proven_within_limit(&first.outer_parallel[0].extent, 1, max_grid_dim[1]);
        let can_linearize_x = !grid_y_ok
            && sym_expr_dispatch_resolvable(&first.outer_parallel[0].extent, tensor_map)
            && sym_expr_dispatch_resolvable(&first.outer_parallel[1].extent, tensor_map);
        if !grid_y_ok && !can_linearize_x {
            (false, false)
        } else if first.outer_parallel[1].extent != SymExpr::Const(1) {
            (true, can_linearize_x)
        } else {
            let smap = stmt_map_cache.get_or_insert_with(|| {
                let mut m = HashMap::new();
                index_program_stmts(&program.body, &mut m);
                m
            });
            (
                launch_supports_outer_cta_coop(launch, effective_admit, smap, None),
                can_linearize_x,
            )
        }
    } else {
        (false, false)
    };

    let mut outer_2d_non_coop_fallback_to_tiled = false;
    if outer_2d_parallel_over_seq {
        let rep = outer_2d_rep.expect("outer_2d_parallel_over_seq requires 2D rep");
        let outer0_ext = rep.outer_parallel[0].extent.clone();
        let outer1_ext = rep.outer_parallel[1].extent.clone();
        let smap = stmt_map_cache.get_or_insert_with(|| {
            let mut m = HashMap::new();
            index_program_stmts(&program.body, &mut m);
            m
        });
        let supports_outer_coop =
            launch_supports_outer_cta_coop(launch, effective_admit, smap, None);
        let can_thread_tile_instead = !supports_outer_coop
            && !matches!(outer1_ext, SymExpr::Const(1))
            && compute_stages.iter().all(|st| {
                st.delegated_inner_parallel_axes.is_empty()
                    && parallel_extents_match(rep, st)
                    && st.writes_tensors.iter().all(|tid| {
                        tensor_map
                            .get(tid)
                            .is_some_and(|decl| decl.role != TensorRole::Scratch)
                    })
            });
        if can_thread_tile_instead {
            // Fall through to `tiled_2d_leaf_extents` so non-cooperative 2D
            // parallel loops over inner sequential work tile `outer_1` across
            // threads (`CtaTiled(X)`, zero barriers, coalesced access) instead
            // of launching 1-thread CTAs (`block = [1, 1, 1]`).
            outer_2d_non_coop_fallback_to_tiled = true;
        } else {
            // Generic warp-tiled 2D `ExactOrderedParallelOut` (`outer_2d_warp_tiled`):
            // when a 2D parallel launch over `[row(O), col(N)]` has a flat inner
            // F32 carry-reduction (e.g. deforested multi-tensor bit-plane contractions
            // like `readout_top_rows` / `readout_refine_rows` / `readout_exact_rows`,
            // or any wide-N GEMV contraction), pack `warps_per_cta * items_per_warp`
            // output columns per CTA (`grid = [CeilDiv(N, tile_n), O, 1]`, `coop_reduction: None`,
            // 0 SMEM, 0 barriers, warp-only `simd_shuffle_xor` reductions).
            let sg = target.supported_subgroup_sizes[0];
            let static_n_ok = match outer1_ext.simplify() {
                SymExpr::Const(n) => n >= i64::from(sg.max(1)),
                _ => true,
            };
            let outer_2d_warp_tiled_ok = supports_outer_coop
                && !matches!(caps.backend, BackendTarget::Cpu { .. })
                && effective_admit == AdmitContract::Standard
                && !outer_2d_linearize_x
                && sg >= 8
                && sg.is_power_of_two()
                && static_n_ok
                && rep.outer_parallel[1].start == SymExpr::Const(0)
                && rep.outer_parallel[1].step == SymExpr::Const(1)
                && compute_stages.iter().all(|st| {
                    matches!(
                        st.fusion_stage.node.kind,
                        ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    ) && st.outer_parallel.len() == 2
                        && parallel_extents_match(rep, st)
                        && !st.writes_loop_local_scratch
                        && st.delegated_inner_parallel_axes.is_empty()
                })
                && launch_supports_outer_2d_warp_tiled(launch, smap);
            if outer_2d_warp_tiled_ok {
                let max_bx = Some(solve_wave_saturated_block_x(
                    target,
                    &options.physics,
                    caps,
                    None,
                ));
                let (blk, bud) = choose_block_and_budget_with_admitted(
                    &launch.graph,
                    None,
                    options.min_ctas_per_sm,
                    max_bx,
                    Some(admitted),
                    target,
                )?;
                if blk[0] >= sg && blk[0] % sg == 0 {
                    let warps_per_cta = (blk[0] / sg).max(1);
                    let req_warps_per_sm = little_law_required_warps_per_sm(target, &options.physics);
                    let ctas_per_sm_target = req_warps_per_sm.div_ceil(warps_per_cta).max(1);
                    let min_ctas = u64::from(options.physics.num_sms.max(1))
                        .saturating_mul(u64::from(ctas_per_sm_target));
                    let mut items_per_warp = 4u32;
                    if let SymExpr::Const(n) = outer1_ext.simplify() {
                        if n > 0 {
                            while items_per_warp > 1
                                && (n as u64)
                                    .div_ceil(u64::from(warps_per_cta * items_per_warp))
                                    < min_ctas
                            {
                                items_per_warp /= 2;
                            }
                        }
                    }
                    let tile_n = (warps_per_cta * items_per_warp).max(1);
                    let tiled_gx = SymExpr::CeilDiv(
                        Box::new(outer1_ext.clone()),
                        Box::new(SymExpr::Const(i64::from(tile_n))),
                    )
                    .simplify();
                    // Route through the common grid-cap / `CtaGridStrideDomain` contract:
                    // only emit an uncapped direct X grid when `outer1_ext / tile_n` is
                    // statically proven within `max_grid_dim[0]`; otherwise cap X at
                    // `max_grid_dim[0]` and encode an explicit `CtaGridStrideDomain` on X.
                    let gx_proven_fits = grid_bounds.dim_proven_within_limit(
                        &outer1_ext,
                        tile_n,
                        max_grid_dim[0],
                    );
                    let (dispatch_gx, grid_stride_domains) = if gx_proven_fits {
                        (tiled_gx, Vec::new())
                    } else {
                        let capped_gx = SymExpr::Min(
                            Box::new(tiled_gx.clone()),
                            Box::new(SymExpr::Const(i64::from(max_grid_dim[0]))),
                        )
                        .simplify();
                        (
                            capped_gx,
                            vec![crate::CtaGridStrideDomain {
                                dim: GpuAxisDim::X,
                                logical_extent: tiled_gx,
                                physical_cap: max_grid_dim[0],
                            }],
                        )
                    };
                    let grid = DispatchGrid::Direct([
                        dispatch_gx,
                        outer0_ext.clone(),
                        SymExpr::Const(1),
                    ]);
                    let mut pmap = LogicalParticipantMap {
                        root_mode: parallel_root,
                        grid,
                        block: blk,
                        subgroup_size: bud.required_subgroup_size.unwrap_or(sg),
                        axes: Vec::new(),
                        coop_reduction: None,
                        multi_row_warp_mapping: None,
                        online_softmax_split_eligible: false,
                        promoted_output_axes: Vec::new(),
                        grid_stride_domains,
                    };
                    for &st_idx in &launch.stage_indices {
                        let stage = &stages[st_idx];
                        if matches!(
                            stage.fusion_stage.node.kind,
                            ScheduledNodeKind::ExactOrderedParallelOut { .. }
                        ) && stage.outer_parallel.len() == 2
                        {
                            pmap.push_axis(participant_axis_from_loop(
                                &stage.outer_parallel[0],
                                ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                            ));
                            pmap.push_axis(participant_axis_from_loop(
                                &stage.outer_parallel[1],
                                ParticipantBinding::WarpTiled {
                                    subgroup_size: sg,
                                    items_per_warp,
                                },
                            ));
                        }
                    }
                    return Ok((pmap, bud, None));
                }
            }

            let (block, budget, coop_opt) = if supports_outer_coop {
                // Size CTA block width from Little's Law wave saturation: when the
                // 2D CTA grid already saturates SM latency-hiding warps at 1 warp/CTA,
                // a single subgroup per CTA eliminates cross-warp barriers.
                let static_cta_count = match (outer0_ext.simplify(), outer1_ext.simplify()) {
                    (SymExpr::Const(a), SymExpr::Const(b)) if a > 0 && b > 0 => {
                        a.checked_mul(b).and_then(|v| u64::try_from(v).ok())
                    }
                    _ => None,
                };
                let max_bx = Some(solve_wave_saturated_block_x(
                    target,
                    &options.physics,
                    caps,
                    static_cta_count,
                ));
                let (blk, bud, coop) = select_coop_block_and_budget(
                    &launch.graph,
                    options.min_ctas_per_sm,
                    max_bx,
                    admitted,
                    target,
                    effective_target,
                    launch_idx,
                    scratch_estimator,
                )?;
                (blk, bud, Some(coop))
            } else {
                let block = [1, 1, 1];
                let est_budget = estimate_kernel_resources(
                    &launch.graph,
                    block,
                    options.min_ctas_per_sm,
                    None,
                    target,
                )
                .map_err(|detail| ScheduleError::ResourceBudget { detail })?;
                let budget = reconcile_admitted_budget(est_budget, admitted.budget, block, target)
                    .map_err(|detail| ScheduleError::ResourceBudget { detail })?;
                (block, budget, None)
            };
            let grid = DispatchGrid::Direct([outer1_ext, outer0_ext, SymExpr::Const(1)]);
            let mut pmap = LogicalParticipantMap {
                root_mode: parallel_root,
                grid,
                block,
                subgroup_size: budget.required_subgroup_size.unwrap_or(default_sg),
                axes: Vec::new(),
                coop_reduction: coop_opt,
                multi_row_warp_mapping: None,
                online_softmax_split_eligible: !outer_2d_linearize_x,
                promoted_output_axes: Vec::new(),
                grid_stride_domains: Vec::new(),
            };
            for &st_idx in &launch.stage_indices {
                let stage = &stages[st_idx];
                if matches!(
                    stage.fusion_stage.node.kind,
                    ScheduledNodeKind::ExactOrderedParallelOut { .. }
                ) && stage.outer_parallel.len() == 2
                {
                    pmap.push_axis(participant_axis_from_loop(
                        &stage.outer_parallel[0],
                        ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                    ));
                    pmap.push_axis(participant_axis_from_loop(
                        &stage.outer_parallel[1],
                        ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                    ));
                }
            }
            if outer_2d_linearize_x {
                pmap.legalize_grid(max_grid_dim, grid_bounds);
            }
            return Ok((pmap, budget, None));
        }
    }

    // Leaf 2D pointwise `ExactOrderedParallelOut` launch (`!has_inner_loop`, e.g.
    // `glu`, `activate`, `scale_rows`, `selected` on `[M, N]`): tile `outer_1` (`N`)
    // across CTAs as `grid = [CeilDiv(N, block_x), M, 1]` instead of crushing to
    // `[M, 1, 1]` (which strands `M = 1, N = 14336` decode on a single CTA).
    // Verify that any intra-launch tensor dependency is strictly disjoint along
    // `outer_1` so splitting `N` across CTAs never breaks cross-column reads.
    let tiled_2d_leaf_extents: Option<(SymExpr, SymExpr)> = if contract_count == 0
        && target.max_threads_per_cta > 1
    {
        compute_stages
            .first()
            .copied()
            .filter(|first| {
                first.outer_parallel.len() == 2
                    && !matches!(first.outer_parallel[1].extent, SymExpr::Const(1))
                    && sym_expr_dispatch_resolvable(&first.outer_parallel[0].extent, tensor_map)
                    && sym_expr_dispatch_resolvable(&first.outer_parallel[1].extent, tensor_map)
                    && compute_stages.iter().all(|st| {
                        matches!(
                            st.fusion_stage.node.kind,
                            ScheduledNodeKind::ExactOrderedParallelOut { .. }
                        ) && (!st.has_inner_loop
                            || outer_2d_small_inner_only
                            || outer_2d_non_coop_fallback_to_tiled)
                            && st.delegated_inner_parallel_axes.is_empty()
                            && parallel_extents_match(first, st)
                    })
                    && {
                        let mut written_by_earlier: HashMap<TensorId, Vec<&ExtractedStage>> =
                            HashMap::new();
                        let mut read_by_earlier: HashMap<TensorId, Vec<&ExtractedStage>> =
                            HashMap::new();
                        let mut cross_col_safe = true;
                        for &st in &compute_stages {
                            let mut shared_tensors: HashSet<TensorId> = HashSet::new();
                            for &t in &st.reads_tensors {
                                if written_by_earlier.contains_key(&t) {
                                    shared_tensors.insert(t);
                                }
                            }
                            for &t in &st.writes_tensors {
                                if written_by_earlier.contains_key(&t)
                                    || read_by_earlier.contains_key(&t)
                                {
                                    shared_tensors.insert(t);
                                }
                            }
                            if !shared_tensors.is_empty() {
                                let smap = stmt_map_cache.get_or_insert_with(|| {
                                    let mut m = HashMap::new();
                                    index_program_stmts(&program.body, &mut m);
                                    m
                                });
                                let ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } =
                                    &st.fusion_stage.node.kind
                                else {
                                    cross_col_safe = false;
                                    break;
                                };
                                let row_ax = st.outer_parallel[0].axis;
                                let row_start = st.outer_parallel[0].start.simplify();
                                let row_step = st.outer_parallel[0].step.simplify();
                                let row_is_unit = matches!(
                                    st.outer_parallel[0].extent.simplify(),
                                    SymExpr::Const(1)
                                );
                                let col_ax = st.outer_parallel[1].axis;
                                let col_start = st.outer_parallel[1].start.simplify();
                                let col_step = st.outer_parallel[1].step.simplify();
                                for tid in shared_tensors {
                                    let Some(cons_col_pos) = stage_tensor_access_axis_pos(
                                        stmts, smap, tid, col_ax,
                                    ) else {
                                        cross_col_safe = false;
                                        break;
                                    };
                                    let cons_row_pos = if row_is_unit {
                                        None
                                    } else {
                                        stage_tensor_access_axis_pos(stmts, smap, tid, row_ax)
                                    };
                                    let earlier = written_by_earlier
                                        .get(&tid)
                                        .into_iter()
                                        .flatten()
                                        .chain(
                                            st.writes_tensors
                                                .contains(&tid)
                                                .then(|| read_by_earlier.get(&tid))
                                                .flatten()
                                                .into_iter()
                                                .flatten(),
                                        );
                                    for &prev in earlier {
                                        let ScheduledNodeKind::ExactOrderedParallelOut {
                                            stmts: prev_stmts,
                                            ..
                                        } = &prev.fusion_stage.node.kind
                                        else {
                                            cross_col_safe = false;
                                            break;
                                        };
                                        if prev.outer_parallel[1].start.simplify() != col_start
                                            || prev.outer_parallel[1].step.simplify() != col_step
                                            || stage_tensor_access_axis_pos(
                                                prev_stmts,
                                                smap,
                                                tid,
                                                prev.outer_parallel[1].axis,
                                            ) != Some(cons_col_pos)
                                        {
                                            cross_col_safe = false;
                                            break;
                                        }
                                        if !row_is_unit {
                                            let Some(c_rpos) = cons_row_pos else {
                                                cross_col_safe = false;
                                                break;
                                            };
                                            if prev.outer_parallel[0].start.simplify() != row_start
                                                || prev.outer_parallel[0].step.simplify()
                                                    != row_step
                                                || stage_tensor_access_axis_pos(
                                                    prev_stmts,
                                                    smap,
                                                    tid,
                                                    prev.outer_parallel[0].axis,
                                                ) != Some(c_rpos)
                                            {
                                                cross_col_safe = false;
                                                break;
                                            }
                                        }
                                    }
                                    if !cross_col_safe {
                                        break;
                                    }
                                }
                                if !cross_col_safe {
                                    break;
                                }
                            }
                            for &t in &st.writes_tensors {
                                written_by_earlier.entry(t).or_default().push(st);
                            }
                            for &t in &st.reads_tensors {
                                read_by_earlier.entry(t).or_default().push(st);
                            }
                        }
                        cross_col_safe
                    }
            })
            .map(|rep| {
                (
                    rep.outer_parallel[0].extent.clone(),
                    rep.outer_parallel[1].extent.clone(),
                )
            })
            .or_else(|| {
                // Also recognize `ControlOrScalar` launches whose every store lives
                // inside uniform-extent 2D `parallel for` leaves (possibly under
                // runtime `Stmt::If` branches, e.g. `dense_expand`'s `glu`) with
                // cross-column disjointness along `outer_1`.
                control_or_scalar_2d_parallel_leaf_extents(launch, stages, tensor_map)
            })
    } else {
        None
    };

    if let Some((m_ext, n_ext)) = tiled_2d_leaf_extents {
        if grid_bounds.dim_proven_within_limit(&m_ext, 1, max_grid_dim[1]) {
            let sg = target.supported_subgroup_sizes[0];
            let tile_cap = if sg > 0 { 256u32.max(sg) } else { 256 };
            let (block, budget) = choose_block_and_budget_with_admitted(
                &launch.graph,
                None,
                options.min_ctas_per_sm,
                Some(tile_cap),
                Some(admitted),
                target,
            )?;
            if block[0] > 1 {
                let grid = DispatchGrid::Direct([
                    SymExpr::CeilDiv(
                        Box::new(n_ext),
                        Box::new(SymExpr::Const(i64::from(block[0]))),
                    ),
                    m_ext,
                    SymExpr::Const(1),
                ]);
                let mut pmap = LogicalParticipantMap {
                    root_mode: parallel_root,
                    grid,
                    block,
                    subgroup_size: budget.required_subgroup_size.unwrap_or(default_sg),
                    axes: Vec::new(),
                    coop_reduction: None,
                    multi_row_warp_mapping: None,
                    online_softmax_split_eligible: false,
                    promoted_output_axes: Vec::new(),
                    grid_stride_domains: Vec::new(),
                };
                for &st_idx in &launch.stage_indices {
                    let stage = &stages[st_idx];
                    match &stage.fusion_stage.node.kind {
                        ScheduledNodeKind::ExactOrderedParallelOut { .. }
                            if stage.outer_parallel.len() == 2 =>
                        {
                            pmap.push_axis(participant_axis_from_loop(
                                &stage.outer_parallel[0],
                                ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                            ));
                            pmap.push_axis(participant_axis_from_loop(
                                &stage.outer_parallel[1],
                                ParticipantBinding::CtaTiled {
                                    dim: GpuAxisDim::X,
                                    tile_size: block[0],
                                },
                            ));
                        }
                        ScheduledNodeKind::ControlOrScalar { block: ctrl_block } => {
                            let mut pairs = Vec::new();
                            collect_control_2d_parallel_axis_pairs(ctrl_block, &mut pairs);
                            for (row_ax, row_ext, col_ax, col_ext) in pairs {
                                pmap.push_axis(ParticipantAxis::unit(
                                    row_ax,
                                    row_ext,
                                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                                ));
                                pmap.push_axis(ParticipantAxis::unit(
                                    col_ax,
                                    col_ext,
                                    ParticipantBinding::CtaTiled {
                                        dim: GpuAxisDim::X,
                                        tile_size: block[0],
                                    },
                                ));
                            }
                        }
                        _ => {}
                    }
                }
                return Ok((pmap, budget, None));
            }
        }
    }

    // 1D parallel `ExactOrderedParallelOut` launch (`outer_parallel.len() == 1`, e.g.
    // `gated_delta_convolve` over `channel in 0..CH`, `short_conv_rows`, `causal_short_conv`,
    // or 1D elementwise/copy/scatter kernels) with NO CTA-cooperation-beneficial inner loops:
    // tile `outer_0` across threads as `grid = [CeilDiv(N, block_x), 1, 1]`,
    // `block = [block_x, 1, 1]` (`AxisBinding::CtaTiled { dim: X }`) instead of
    // `grid = [N, 1, 1] x block = [512, 1, 1]`.
    if contract_count == 0 && target.max_threads_per_cta > 1 {
        let sg = target.supported_subgroup_sizes[0];
        let min_coop_extent = i64::from(sg.max(16));
        let tiled_1d_leaf_ext: Option<SymExpr> = compute_stages
            .first()
            .copied()
            .filter(|first| {
                first.outer_parallel.len() == 1
                    && sym_expr_dispatch_resolvable(&first.outer_parallel[0].extent, tensor_map)
                    && !matches!(
                        first.outer_parallel[0].extent,
                        SymExpr::Const(c) if c < min_coop_extent
                    )
                    && compute_stages.iter().all(|st| {
                        matches!(
                            st.fusion_stage.node.kind,
                            ScheduledNodeKind::ExactOrderedParallelOut { .. }
                        ) && st.delegated_inner_parallel_axes.is_empty()
                            && parallel_extents_match(first, st)
                    })
                    && {
                        let smap = stmt_map_cache.get_or_insert_with(|| {
                            let mut m = HashMap::new();
                            index_program_stmts(&program.body, &mut m);
                            m
                        });
                        if compute_stages.len() == 1
                            && first.has_inner_loop
                            && sg >= 8
                            && (launch_only_has_small_inner_loops(launch, smap, sg)
                                || launch_1d_contiguous_leaf_without_top_reduction(
                                    first, smap, tensor_map,
                                )
                                || (!grid_bounds.is_batch_row_extent(&first.outer_parallel[0].extent)
                                    && launch_has_only_nested_serial_inner_loops(launch, smap)))
                        {
                            true
                        } else if !matches!(
                            first.outer_parallel[0].extent,
                            SymExpr::Const(c) if c >= min_coop_extent
                        ) {
                            false
                        } else {
                            let outer_is_statically_wide = matches!(
                                first.outer_parallel[0].extent,
                                SymExpr::Const(c) if c >= i64::from(sg.max(32).max(256))
                            );
                            fn block_has_coop_inner(
                                block: &Block,
                                outer_ax: AxisId,
                                min_coop_extent: i64,
                                outer_is_statically_wide: bool,
                            ) -> bool {
                                for (_, stmt) in &block.stmts {
                                    if stmt_has_coop_inner(
                                        stmt,
                                        outer_ax,
                                        min_coop_extent,
                                        outer_is_statically_wide,
                                    ) {
                                        return true;
                                    }
                                }
                                false
                            }
                            fn stmt_has_coop_inner(
                                stmt: &Stmt,
                                outer_ax: AxisId,
                                min_coop_extent: i64,
                                outer_is_statically_wide: bool,
                            ) -> bool {
                                match stmt {
                                    Stmt::For {
                                        axis,
                                        parallel,
                                        carries,
                                        end,
                                        body,
                                        ..
                                    } => {
                                        if *axis != outer_ax {
                                            if *parallel && !outer_is_statically_wide {
                                                return true;
                                            }
                                            if !carries.is_empty() {
                                                let small_const = matches!(
                                                    end,
                                                    SymExpr::Const(c) if *c < min_coop_extent
                                                );
                                                if !small_const {
                                                    return true;
                                                }
                                            }
                                        }
                                        block_has_coop_inner(
                                            body,
                                            outer_ax,
                                            min_coop_extent,
                                            outer_is_statically_wide,
                                        )
                                    }
                                    Stmt::While { .. } => true,
                                    Stmt::If {
                                        then_block,
                                        else_block,
                                        ..
                                    } => {
                                        block_has_coop_inner(
                                            then_block,
                                            outer_ax,
                                            min_coop_extent,
                                            outer_is_statically_wide,
                                        ) || block_has_coop_inner(
                                            else_block,
                                            outer_ax,
                                            min_coop_extent,
                                            outer_is_statically_wide,
                                        )
                                    }
                                    _ => false,
                                }
                            }

                            let mut written_by_earlier: HashMap<TensorId, Vec<&ExtractedStage>> =
                                HashMap::new();
                            let mut read_by_earlier: HashMap<TensorId, Vec<&ExtractedStage>> =
                                HashMap::new();
                            let mut safe = true;
                            for &st in &compute_stages {
                                let ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } =
                                    &st.fusion_stage.node.kind
                                else {
                                    safe = false;
                                    break;
                                };
                                let outer_ax = st.outer_parallel[0].axis;
                                let outer_start = st.outer_parallel[0].start.simplify();
                                let outer_step = st.outer_parallel[0].step.simplify();
                                if stmts.iter().any(|sid| {
                                    smap.get(sid).is_some_and(|s| {
                                        stmt_has_coop_inner(
                                            s,
                                            outer_ax,
                                            min_coop_extent,
                                            outer_is_statically_wide,
                                        )
                                    })
                                }) {
                                    safe = false;
                                    break;
                                }
                                let mut shared_tensors: HashSet<TensorId> = HashSet::new();
                                for &t in &st.reads_tensors {
                                    if written_by_earlier.contains_key(&t) {
                                        shared_tensors.insert(t);
                                    }
                                }
                                for &t in &st.writes_tensors {
                                    if written_by_earlier.contains_key(&t)
                                        || read_by_earlier.contains_key(&t)
                                    {
                                        shared_tensors.insert(t);
                                    }
                                }
                                for tid in shared_tensors {
                                    let Some(cons_pos) = stage_tensor_access_axis_pos(
                                        stmts, smap, tid, outer_ax,
                                    ) else {
                                        safe = false;
                                        break;
                                    };
                                    let earlier = written_by_earlier
                                        .get(&tid)
                                        .into_iter()
                                        .flatten()
                                        .chain(
                                            st.writes_tensors
                                                .contains(&tid)
                                                .then(|| read_by_earlier.get(&tid))
                                                .flatten()
                                                .into_iter()
                                                .flatten(),
                                        );
                                    for &prev in earlier {
                                        let ScheduledNodeKind::ExactOrderedParallelOut {
                                            stmts: prev_stmts,
                                            ..
                                        } = &prev.fusion_stage.node.kind
                                        else {
                                            safe = false;
                                            break;
                                        };
                                        if prev.outer_parallel[0].start.simplify() != outer_start
                                            || prev.outer_parallel[0].step.simplify() != outer_step
                                            || stage_tensor_access_axis_pos(
                                                prev_stmts,
                                                smap,
                                                tid,
                                                prev.outer_parallel[0].axis,
                                            ) != Some(cons_pos)
                                        {
                                            safe = false;
                                            break;
                                        }
                                    }
                                    if !safe {
                                        break;
                                    }
                                }
                                if !safe {
                                    break;
                                }
                                for &t in &st.writes_tensors {
                                    written_by_earlier.entry(t).or_default().push(st);
                                }
                                for &t in &st.reads_tensors {
                                    read_by_earlier.entry(t).or_default().push(st);
                                }
                            }
                            safe
                        }
                    }
            })
            .map(|rep| rep.outer_parallel[0].extent.clone());

        if let Some(n_ext) = tiled_1d_leaf_ext {
            let base_cap = if sg > 0 { 256u32.max(sg) } else { 256 };
            let tile_cap = match n_ext {
                SymExpr::Const(c) if c > 0 && c < i64::from(base_cap) => {
                    let pow2 = (c as u32).next_power_of_two();
                    if sg > 0 {
                        pow2.max(sg).min(base_cap)
                    } else {
                        pow2.min(base_cap)
                    }
                }
                _ => base_cap,
            };
            let (block, budget) = choose_block_and_budget_with_admitted(
                &launch.graph,
                None,
                options.min_ctas_per_sm,
                Some(tile_cap),
                Some(admitted),
                target,
            )?;
            if block[0] > 1 {
                let grid = DispatchGrid::Direct([
                    SymExpr::CeilDiv(
                        Box::new(n_ext),
                        Box::new(SymExpr::Const(i64::from(block[0]))),
                    ),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]);
                let mut pmap = LogicalParticipantMap {
                    root_mode: parallel_root,
                    grid,
                    block,
                    subgroup_size: budget.required_subgroup_size.unwrap_or(default_sg),
                    axes: Vec::new(),
                    coop_reduction: None,
                    multi_row_warp_mapping: None,
                    online_softmax_split_eligible: false,
                    promoted_output_axes: Vec::new(),
                    grid_stride_domains: Vec::new(),
                };
                for &st_idx in &launch.stage_indices {
                    let stage = &stages[st_idx];
                    if matches!(
                        stage.fusion_stage.node.kind,
                        ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    ) && stage.outer_parallel.len() == 1
                    {
                        pmap.push_axis(participant_axis_from_loop(
                            &stage.outer_parallel[0],
                            ParticipantBinding::CtaTiled {
                                dim: GpuAxisDim::X,
                                tile_size: block[0],
                            },
                        ));
                    }
                }
                return Ok((pmap, budget, None));
            }
        } else if compute_stages.len() == 1
            && matches!(
                compute_stages[0].fusion_stage.node.kind,
                ScheduledNodeKind::ExactOrderedParallelOut { .. }
            )
            && active_single_outer_parallel_axis(&compute_stages[0].outer_parallel).is_some()
            && compute_stages[0].has_inner_loop
            && sym_expr_dispatch_resolvable(
                &active_single_outer_parallel_axis(&compute_stages[0].outer_parallel)
                    .unwrap()
                    .extent,
                tensor_map,
            )
        {
            let active_outer = active_single_outer_parallel_axis(&compute_stages[0].outer_parallel)
                .expect("checked Some above");
            let smap = stmt_map_cache.get_or_insert_with(|| {
                let mut m = HashMap::new();
                index_program_stmts(&program.body, &mut m);
                m
            });
            if let Some((inner_ax, inner_ext)) = inner_parallel_cta_coop_axis_under_1d_outer(
                launch,
                stages,
                options.effective_admit(program.admit),
                smap,
                tensor_map,
            ) {
                // 1D (or leading-unit + 1D) outer parallel loop (`outer_active`, e.g.
                // `row in 0..M` in `append_rows_k8v4` / `attention_rel_bias`) wrapping a
                // scalar preamble + single inner parallel axis (`inner_ax`, e.g.
                // `kv_head in 0..KV`): promote `(outer_active, inner_ax)` to 2D CTA-coop
                // grid `[inner_ext, outer_active, 1]`, legalizing onto X if `outer_active`
                // is not statically proven within `max_grid_dim[1]`.
                let max_bx = Some(solve_wave_saturated_block_x(
                    target,
                    &options.physics,
                    caps,
                    None,
                ));
                let (blk, bud, coop) = select_coop_block_and_budget(
                    &launch.graph,
                    options.min_ctas_per_sm,
                    max_bx,
                    admitted,
                    target,
                    effective_target,
                    launch_idx,
                    scratch_estimator,
                )?;
                if blk[0] > 1 {
                    let grid = DispatchGrid::Direct([
                        inner_ext.clone(),
                        active_outer.extent.clone(),
                        SymExpr::Const(1),
                    ]);
                    let mut pmap = LogicalParticipantMap {
                        root_mode: parallel_root,
                        grid,
                        block: blk,
                        subgroup_size: bud.required_subgroup_size.unwrap_or(default_sg),
                        axes: Vec::new(),
                        coop_reduction: Some(coop),
                        multi_row_warp_mapping: None,
                        online_softmax_split_eligible: false,
                        promoted_output_axes: vec![inner_ax],
                        grid_stride_domains: Vec::new(),
                    };
                    for &st_idx in &launch.stage_indices {
                        let stage = &stages[st_idx];
                        if matches!(
                            stage.fusion_stage.node.kind,
                            ScheduledNodeKind::ExactOrderedParallelOut { .. }
                        ) {
                            if let Some(active) =
                                active_single_outer_parallel_axis(&stage.outer_parallel)
                            {
                                for ax in &stage.outer_parallel {
                                    if ax.axis == active.axis {
                                        pmap.push_axis(participant_axis_from_loop(
                                            ax,
                                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                                        ));
                                    } else {
                                        pmap.push_axis(participant_axis_from_loop(
                                            ax,
                                            ParticipantBinding::CtaDirect { dim: GpuAxisDim::Z },
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    pmap.push_axis(ParticipantAxis::unit(
                        inner_ax,
                        inner_ext,
                        ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                    ));
                    if !grid_bounds.dim_proven_within_limit(
                        &active_outer.extent,
                        1,
                        max_grid_dim[1],
                    ) {
                        pmap.legalize_grid(max_grid_dim, grid_bounds);
                    }
                    return Ok((pmap, bud, None));
                }
            }
        }
    }

    // Sequential-outer launch (`outer_parallel.is_empty()`, e.g. `append_rows_k8v4`
    // `for layer -> for row -> if dest >= 0 -> for head in 0..KV` or `attention_decode_k8v4`
    // trailing history copy): when all memory writes live inside a single inner parallel
    // axis `inner_ax` with disjoint per-`inner_ax` stores and inner CTA-coop loops,
    // promote `inner_ax` to `CtaDirect(X)` (`grid = [inner_ext, 1, 1]`, `block = [128, 1, 1]`)
    // while keeping the outer sequential `(layer, row)` order intact per CTA.
    if contract_count == 0 && target.max_threads_per_cta > 1 {
        let smap = stmt_map_cache.get_or_insert_with(|| {
            let mut m = HashMap::new();
            index_program_stmts(&program.body, &mut m);
            m
        });
        if let Some((inner_ax, inner_ext)) = inner_parallel_cta_coop_axis(
            launch,
            stages,
            options.effective_admit(program.admit),
            smap,
            tensor_map,
        ) {
            let max_bx = Some(solve_wave_saturated_block_x(
                target,
                &options.physics,
                caps,
                None,
            ));
            let (blk, bud, coop) = select_coop_block_and_budget(
                &launch.graph,
                options.min_ctas_per_sm,
                max_bx,
                admitted,
                target,
                effective_target,
                launch_idx,
                scratch_estimator,
            )?;
            if blk[0] > 1 {
                let grid = DispatchGrid::Direct([
                    inner_ext.clone(),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]);
                let mut pmap = LogicalParticipantMap {
                    root_mode: parallel_root,
                    grid,
                    block: blk,
                    subgroup_size: bud.required_subgroup_size.unwrap_or(default_sg),
                    axes: Vec::new(),
                    coop_reduction: Some(coop),
                    multi_row_warp_mapping: None,
                    online_softmax_split_eligible: false,
                    promoted_output_axes: vec![inner_ax],
                    grid_stride_domains: Vec::new(),
                };
                pmap.push_axis(ParticipantAxis::unit(
                    inner_ax,
                    inner_ext,
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::X },
                ));
                return Ok((pmap, bud, None));
            }
        }
    }

    let has_intra_cta_local_scratch = contract_count == 0
        && launch.stage_indices.iter().any(|&idx| {
            let st = &stages[idx];
            let ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } =
                &st.fusion_stage.node.kind
            else {
                return false;
            };
            if st.outer_parallel.len() < 2 {
                return false;
            }
            let thread_ax = st.outer_parallel.last().unwrap().axis;
            st.writes_tensors.iter().any(|&tid| {
                if !tensor_map
                    .get(&tid)
                    .is_some_and(|d| d.role == TensorRole::Scratch)
                    || !scratch_owners
                        .get(&tid)
                        .is_some_and(|&owner| owner != program.body.scope)
                {
                    return false;
                }
                let smap = stmt_map_cache.get_or_insert_with(|| {
                    let mut m = HashMap::new();
                    index_program_stmts(&program.body, &mut m);
                    m
                });
                !stage_tensor_accesses_disjoint_along_axis(stmts, smap, tid, thread_ax)
            })
        });
    let mma16_inreg_block_cap = launch.graph.nodes.iter().find_map(|n| match &n.kind {
        ScheduledNodeKind::Contract {
            recipes, tile_n, ..
        } if recipes.iter().any(|(_, r)| {
            r.mma().is_some()
                && r.placement() == seismic_operand::DecodePlacement::InRegister
                && matches!(
                    r.format().kind(),
                    RepresentationKind::PackedRows(rl)
                        if rl.layout == Layout::Mma16 && !rl.fp4_mma
                )
        }) =>
        {
            let sg = target.supported_subgroup_sizes[0].max(1);
            Some((*tile_n / 16).max(1).saturating_mul(sg))
        }
        _ => None,
    });
    let contract_n_extents: Vec<SymExpr> = launch
        .stage_indices
        .iter()
        .filter_map(|&idx| {
            let st = &stages[idx];
            if matches!(st.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. })
                && st.outer_parallel.len() >= 2
            {
                let n = st.outer_parallel.len();
                Some(st.outer_parallel[n - 1].extent.simplify())
            } else {
                None
            }
        })
        .collect();
    let is_segmented_contracts = contract_n_extents.len() >= 2
        && !contract_n_extents
            .iter()
            .all(|e| *e == contract_n_extents[0]);
    let effective_contract_count = if is_segmented_contracts {
        1
    } else {
        contract_count
    };
    let segmented_plan_for_tile =
        |tile_n: u32| build_segmented_contract_plan(&contract_n_extents, tile_n);

    let max_block_x = if has_intra_cta_local_scratch {
        Some(1)
    } else if let Some(cap) = mma16_inreg_block_cap {
        Some(cap)
    } else if contract_count >= 2 && !is_segmented_contracts {
        let min_sg_cap = match caps.backend {
            BackendTarget::Vulkan { .. } => target.supported_subgroup_sizes[0]
                .max(target.supported_subgroup_sizes[1])
                .max(64),
            _ => target.supported_subgroup_sizes[0].max(target.supported_subgroup_sizes[1]),
        };
        if min_sg_cap > 0 { Some(min_sg_cap) } else { None }
    } else {
        None
    };
    let admitted_cap = admitted.block_threads.max(1);
    let max_block_x = Some(match max_block_x {
        Some(limit) => limit.min(admitted_cap),
        None => admitted_cap,
    });

    let mut grid = choose_fused_launch_grid(stages, &launch.stage_indices);
    // If an MMA-tiled `Contract` was demoted to non-MMA because it fused with a
    // non-trivial epilogue, restore the standard 2D `[N, M, 1]` contraction grid.
    let has_mma = launch.graph.nodes.iter().any(|n| {
        matches!(
            &n.kind,
            ScheduledNodeKind::Contract { recipes, .. }
                if recipes.iter().any(|(_, r)| r.mma().is_some())
        )
    });
    if contract_count >= 1 && !has_mma {
        if let Some(st) = launch.stage_indices.iter().map(|&idx| &stages[idx]).find(|st| {
            matches!(
                st.fusion_stage.node.kind,
                ScheduledNodeKind::Contract { .. }
            ) && st.outer_parallel.len() >= 2
        }) {
            let n = st.outer_parallel.len();
            let grid_x_expr = if is_segmented_contracts {
                segmented_plan_for_tile(1).0
            } else {
                st.outer_parallel[n - 1].extent.clone()
            };
            grid = DispatchGrid::Direct([
                grid_x_expr,
                st.outer_parallel[n - 2].extent.clone(),
                linearize_parallel_axes(&st.outer_parallel[..n - 2]),
            ]);
        }
    }

    // Preserve row-cooperative 1D grid `[outer_0, 1, 1]` for non-contract 2-axis
    // leaf/reduction launches (not promoted 2D delegated and not 2D-over-seq).
    let max_rank = launch
        .stage_indices
        .iter()
        .map(|&idx| stages[idx].outer_parallel.len())
        .max()
        .unwrap_or(0);
    if contract_count == 0 && max_rank == 2 {
        if let DispatchGrid::Direct([gx, _, SymExpr::Const(1)]) = &grid {
            grid = DispatchGrid::Direct([gx.clone(), SymExpr::Const(1), SymExpr::Const(1)]);
        }
    }

    let (mut block, mut budget, committed_tile_pipeline) = if has_mma {
        let prequant_a_hoisted = launch_uses_hoisted_gpu_prequant(
            program,
            &launch.graph,
            tensor_map,
            target,
            caps,
            options,
        );
        let (blk, bud, spec) = choose_mma_block_and_budget_with_admitted(
            program,
            &launch.graph,
            selection.as_ref(),
            options.min_ctas_per_sm,
            max_block_x,
            Some(admitted),
            prequant_a_hoisted,
            target,
            caps,
            &options.physics,
        )?;
        (blk, bud, Some(spec))
    } else {
        let (blk, bud) = choose_block_and_budget_with_admitted(
            &launch.graph,
            selection.as_ref(),
            options.min_ctas_per_sm,
            max_block_x,
            Some(admitted),
            target,
        )?;
        (blk, bud, None)
    };

    // For 2D quantized/dense contractions, solve `(block_x, rows_per_warp, code_word_schedule)`
    // analytically and attach `MultiRowWarpMapping` when legal within `max_grid_dim`.
    let mut multi_row_warp_mapping: Option<MultiRowWarpMapping> = None;
    let mut mrw_linearized_x = false;
    let mut mrw_grid_stride_x: Option<crate::CtaGridStrideDomain> = None;
    let subgroup = budget
        .required_subgroup_size
        .unwrap_or(default_sg)
        .max(1);
    let mrw_eligibility = evaluate_mrw_eligibility(
        stages,
        &launch.stage_indices,
        target,
        caps,
        max_grid_dim,
        grid_bounds,
        Some(block[0]),
        has_intra_cta_local_scratch,
    );
    let is_cpu_rows8 = mrw_eligibility == MrwEligibility::CpuRows8;
    if mrw_eligibility != MrwEligibility::Ineligible {
        if let DispatchGrid::Direct([n_expr, m_expr, z_expr]) = &grid {
            let trivial_n = matches!(n_expr, SymExpr::Const(v) if *v <= 1);
            if !trivial_n && !matches!(n_expr, SymExpr::CeilDiv(..)) {
                let try_budget = |bx: u32| -> Option<ResourceBudget> {
                    if bx == block[0] {
                        Some(budget)
                    } else {
                        let cand_block = [bx, block[1], block[2]];
                        let est = estimate_kernel_resources(
                            &launch.graph,
                            cand_block,
                            options.min_ctas_per_sm,
                            None,
                            target,
                        )
                        .ok()?;
                        reconcile_admitted_budget(est, admitted.budget, cand_block, target).ok()
                    }
                };
                if is_cpu_rows8 {
                    if let Some(committed_budget) = try_budget(subgroup) {
                        let concrete = solve_cpu_mrw_tile_geometry(
                            stages,
                            &launch.stage_indices,
                            subgroup,
                            m_expr,
                            n_expr,
                            effective_contract_count as u32,
                            caps,
                        );
                        let tile_n = concrete.tile_n;
                        let tile_m = concrete.tile_m;
                        let (cpu_n_expr, cpu_segments) = if is_segmented_contracts {
                            segmented_plan_for_tile(tile_n)
                        } else {
                            (n_expr.clone(), Vec::new())
                        };
                        if let Some(LegalizedContractGrid::Direct { grid: legalized_grid }) =
                            legalize_contract_grid(
                                m_expr,
                                tile_m,
                                &cpu_n_expr,
                                tile_n,
                                z_expr,
                                max_grid_dim,
                                grid_bounds,
                                tensor_map,
                                false,
                                false,
                            )
                        {
                            block[0] = concrete.block_x;
                            budget = committed_budget;
                            let streaming = launch.graph.nodes.iter().any(|n| {
                                matches!(
                                    n.kind,
                                    ScheduledNodeKind::Contract {
                                        streaming_loads: true,
                                        ..
                                    }
                                )
                            });
                            multi_row_warp_mapping = Some(MultiRowWarpMapping {
                                logical_n: cpu_n_expr,
                                tile_n,
                                rows_per_warp: concrete.rows_per_warp,
                                subgroup_size: subgroup,
                                code_word_schedule: concrete.code_word_schedule,
                                access_mode: AccessMode::from_streaming(streaming),
                                row_layout: concrete.row_layout,
                                tile_m,
                                logical_m: m_expr.clone(),
                                segments: cpu_segments,
                            });
                            grid = legalized_grid;
                        }
                    }
                } else {
                    let smap = stmt_map_cache.get_or_insert_with(|| {
                        let mut m = HashMap::new();
                        index_program_stmts(&program.body, &mut m);
                        m
                    });
                    let extra_epilogue_regs =
                        mrw_extra_epilogue_regs(stages, &launch.stage_indices, smap);
                    let fmt_geom =
                        contraction_format_geometry_from_launch(stages, &launch.stage_indices);
                    let mrw_max_block_x = if has_intra_cta_local_scratch {
                        Some(1)
                    } else {
                        Some(admitted_cap)
                    };
                    let geom = solve_contraction_tile_geometry(
                        fmt_geom,
                        extra_epilogue_regs,
                        options.min_ctas_per_sm,
                        mrw_max_block_x,
                        target,
                        &options.physics,
                    );
                    let committed = {
                        if let Some((g, new_budget)) =
                            geom.and_then(|g| try_budget(g.block_x).map(|b| (g, b)))
                        {
                            Some((g, new_budget))
                        } else {
                            let fallback_cap =
                                Some(mrw_max_block_x.map_or(block[0], |m| m.min(block[0])));
                            solve_contraction_tile_geometry(
                                fmt_geom,
                                extra_epilogue_regs,
                                options.min_ctas_per_sm,
                                fallback_cap,
                                target,
                                &options.physics,
                            )
                            .and_then(|fallback_geom| {
                                try_budget(fallback_geom.block_x).map(|b| (fallback_geom, b))
                            })
                        }
                    };

                    if let Some((committed_geom, committed_budget)) = committed {
                        let concrete = solve_gpu_mrw_tile_geometry(
                            stages,
                            &launch.stage_indices,
                            subgroup,
                            m_expr,
                            effective_contract_count as u32,
                            fmt_geom,
                            committed_geom,
                            target,
                            caps,
                            &options.physics,
                        );
                        let _warps_per_cta = (concrete.block_x / subgroup).max(1);
                        let rows_per_warp = concrete.rows_per_warp;
                        let tile_n = concrete.tile_n;
                        if tile_n > 1 || is_segmented_contracts {
                            let mrw_block = [concrete.block_x, block[1], block[2]];
                            let mut mrw_budget = committed_budget;
                            let streaming = launch.graph.nodes.iter().any(|n| {
                                matches!(
                                    n.kind,
                                    ScheduledNodeKind::Contract {
                                        streaming_loads: true,
                                        ..
                                    }
                                )
                            });
                            let mut seen_ws_tensors: HashSet<TensorId> = HashSet::new();
                            let mut weight_bytes: u64 = 0;
                            let mut total_working_set_bytes: u64 = 0;
                            for &idx in &launch.stage_indices {
                                for &tid in stages[idx]
                                    .reads_tensors
                                    .iter()
                                    .chain(stages[idx].writes_tensors.iter())
                                {
                                    if seen_ws_tensors.insert(tid) {
                                        if let Some(decl) = tensor_map.get(&tid) {
                                            let bytes =
                                                estimate_tensor_bytes(decl, caps.batch_m, Some(m_expr));
                                            total_working_set_bytes =
                                                total_working_set_bytes.saturating_add(bytes);
                                            if stages[idx].reads_tensors.contains(&tid) {
                                                weight_bytes = weight_bytes.max(bytes);
                                            }
                                        }
                                    }
                                }
                            }
                            let reused_across_ctas =
                                !matches!(m_expr, SymExpr::Const(1)) || caps.batch_m > 1;
                            let target_supports_retain_hint =
                                matches!(caps.backend, BackendTarget::Cuda { .. });
                            let access_mode = {
                                let admitted = AccessMode::admit_for_working_set(
                                    weight_bytes,
                                    total_working_set_bytes,
                                    reused_across_ctas,
                                    options.physics.l2_bytes,
                                    target_supports_retain_hint,
                                );
                                if streaming && admitted == AccessMode::Default {
                                    AccessMode::Streaming
                                } else {
                                    admitted
                                }
                            };
                            let row_layout = concrete.row_layout;
                            let mut tile_m = concrete.tile_m;
                            let has_mma16_contract = launch.graph.nodes.iter().any(|n| {
                                matches!(
                                    &n.kind,
                                    ScheduledNodeKind::Contract { recipes, .. }
                                        if recipes.iter().any(|(_, r)| matches!(
                                            r.format().kind(),
                                            RepresentationKind::PackedRows(rl)
                                                if rl.layout == Layout::Mma16 && !rl.fp4_mma
                                        ))
                                )
                            });
                            if has_mma16_contract && tile_m > 1 {
                                let block_threads = mrw_block[0]
                                    .saturating_mul(mrw_block[1])
                                    .saturating_mul(mrw_block[2]);
                                let base_smem = crate::planner::mma16_warp_tile_reduce_smem_bytes(
                                    1,
                                    block_threads,
                                    subgroup,
                                );
                                let full_smem = crate::planner::mma16_warp_tile_reduce_smem_bytes(
                                    tile_m,
                                    block_threads,
                                    subgroup,
                                );
                                let extra_smem = full_smem.saturating_sub(base_smem);
                                let mut cand_budget = mrw_budget;
                                cand_budget.smem_bytes =
                                    cand_budget.smem_bytes.saturating_add(extra_smem);
                                let fits = scratch_estimator
                                    .plan_launch_scratch_for_geometry(
                                        launch_idx,
                                        block_threads,
                                        cand_budget.smem_bytes,
                                        effective_target,
                                    )
                                    .is_some_and(|shared_scratch| {
                                        let mut cand_total = cand_budget;
                                        cand_total.smem_bytes = cand_total
                                            .smem_bytes
                                            .saturating_add(shared_scratch);
                                        check_resource_budget(
                                            cand_total,
                                            block_threads,
                                            effective_target,
                                        )
                                        .is_ok()
                                            && check_resource_budget(
                                                cand_budget,
                                                block_threads,
                                                target,
                                            )
                                            .is_ok()
                                    });
                                if fits {
                                    mrw_budget = cand_budget;
                                } else {
                                    tile_m = 1;
                                }
                            }
                            if has_mma16_contract {
                                let block_threads = mrw_block[0]
                                    .saturating_mul(mrw_block[1])
                                    .saturating_mul(mrw_block[2]);
                                if block_threads > 0 {
                                    let shared_scratch = scratch_estimator
                                        .plan_launch_scratch_for_geometry(
                                            launch_idx,
                                            block_threads,
                                            mrw_budget.smem_bytes,
                                            effective_target,
                                        )
                                        .unwrap_or(0);
                                    let mut total_budget = mrw_budget;
                                    total_budget.smem_bytes =
                                        total_budget.smem_bytes.saturating_add(shared_scratch);
                                    let desired_ctas = total_budget.max_feasible_ctas_per_sm(
                                        block_threads,
                                        target,
                                        &options.physics,
                                    );
                                    if desired_ctas > mrw_budget.min_ctas_per_sm {
                                        let mut cand_budget = mrw_budget;
                                        cand_budget.min_ctas_per_sm = desired_ctas;
                                        let mut cand_total = total_budget;
                                        cand_total.min_ctas_per_sm = desired_ctas;
                                        if check_resource_budget(cand_budget, block_threads, target)
                                            .is_ok()
                                            && check_resource_budget(
                                                cand_total,
                                                block_threads,
                                                target,
                                            )
                                            .is_ok()
                                        {
                                            mrw_budget = cand_budget;
                                        }
                                    }
                                }
                            }
                            let (mrw_n_expr, mrw_segments) = if is_segmented_contracts {
                                segmented_plan_for_tile(tile_n)
                            } else {
                                (n_expr.clone(), Vec::new())
                            };
                            if let Some(legalized_mrw) = legalize_contract_grid(
                                m_expr,
                                tile_m,
                                &mrw_n_expr,
                                tile_n,
                                z_expr,
                                max_grid_dim,
                                grid_bounds,
                                tensor_map,
                                true,
                                false,
                            ) {
                                block = mrw_block;
                                budget = mrw_budget;
                                multi_row_warp_mapping = Some(MultiRowWarpMapping {
                                    logical_n: mrw_n_expr,
                                    tile_n,
                                    rows_per_warp,
                                    subgroup_size: subgroup,
                                    code_word_schedule: committed_geom.code_word_schedule,
                                    access_mode,
                                    row_layout,
                                    tile_m,
                                    logical_m: m_expr.clone(),
                                    segments: mrw_segments,
                                });
                                match legalized_mrw {
                                    LegalizedContractGrid::Direct {
                                        grid: legalized_grid,
                                    } => {
                                        grid = legalized_grid;
                                    }
                                    LegalizedContractGrid::LinearizedX {
                                        grid: legalized_grid,
                                        grid_stride_x,
                                        ..
                                    } => {
                                        mrw_linearized_x = true;
                                        mrw_grid_stride_x = grid_stride_x;
                                        grid = legalized_grid;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if is_segmented_contracts && multi_row_warp_mapping.is_none() {
        return Err(ScheduleError::Fusion {
            detail: "segmented horizontal contraction launch could not attach MultiRowWarpMapping"
                .to_string(),
        });
    }

    let sg = budget.required_subgroup_size.unwrap_or(default_sg);

    // Build the canonical `LogicalParticipantMap` for contractions (2D+) and
    // run the single `legalize_grid(max_grid_dim, grid_bounds)` legalizer.
    let contract_rank = launch.stage_indices.iter().find_map(|&st_idx| {
        let st = &stages[st_idx];
        matches!(st.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. })
            .then_some(st.outer_parallel.len())
            .filter(|&len| len >= 2)
    });
    if let Some(rank) = contract_rank {
        let mma_tiles = launch.graph.nodes.iter().find_map(|n| match &n.kind {
            ScheduledNodeKind::Contract {
                recipes,
                tile_m,
                tile_n,
                ..
            } if recipes.iter().any(|(_, r)| r.mma().is_some()) && *tile_m > 1 && *tile_n > 1 => {
                Some((*tile_m, *tile_n))
            }
            _ => None,
        });
        let mut mma_linearized_x: Option<(SymExpr, SymExpr)> = None;
        let mut mma_grid_stride_x: Option<crate::CtaGridStrideDomain> = None;
        if mma_tiles.is_some() {
            if let Some(legalized_mma) = admitted_mma_grid {
                match legalized_mma {
                    LegalizedContractGrid::Direct {
                        grid: legalized_grid,
                    } => {
                        grid = legalized_grid;
                    }
                    LegalizedContractGrid::LinearizedX {
                        grid: legalized_grid,
                        n_tiles,
                        m_tiles,
                        grid_stride_x,
                    } => {
                        grid = legalized_grid;
                        mma_linearized_x = Some((n_tiles, m_tiles));
                        mma_grid_stride_x = grid_stride_x;
                    }
                }
            }
        }
        let mut pmap = LogicalParticipantMap {
            root_mode: RootExecutionMode::CooperativeTiled,
            grid,
            block,
            subgroup_size: sg,
            axes: Vec::new(),
            coop_reduction: None,
            multi_row_warp_mapping: multi_row_warp_mapping.clone(),
            online_softmax_split_eligible: false,
            promoted_output_axes: Vec::new(),
            grid_stride_domains: mma_grid_stride_x.or(mrw_grid_stride_x).into_iter().collect(),
        };
        for &st_idx in &launch.stage_indices {
            let st = &stages[st_idx];
            let is_contract_or_epilogue = matches!(
                st.fusion_stage.node.kind,
                ScheduledNodeKind::Contract { .. }
                    | ScheduledNodeKind::ExactOrderedParallelOut { .. }
            );
            if !is_contract_or_epilogue || st.outer_parallel.len() != rank {
                continue;
            }
            let col = &st.outer_parallel[rank - 1];
            let row = &st.outer_parallel[rank - 2];
            let batch = &st.outer_parallel[..rank - 2];

            let col_binding = if let Some(ref mr) = multi_row_warp_mapping {
                if mrw_linearized_x {
                    let n_tiles = SymExpr::CeilDiv(
                        Box::new(mr.logical_n.clone()),
                        Box::new(SymExpr::Const(i64::from(mr.tile_n))),
                    )
                    .simplify();
                    ParticipantAxis {
                        axis: col.axis,
                        extent: n_tiles,
                        start: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                        binding: ParticipantBinding::CtaLinearized {
                            dim: GpuAxisDim::X,
                            stride: SymExpr::Const(1),
                            is_outermost: false,
                        },
                    }
                } else {
                    ParticipantAxis {
                        axis: col.axis,
                        extent: mr.logical_n.clone(),
                        start: col.start.clone(),
                        step: col.step.clone(),
                        binding: ParticipantBinding::CtaTiled {
                            dim: GpuAxisDim::X,
                            tile_size: mr.tile_n,
                        },
                    }
                }
            } else if let Some((ref n_tiles, _)) = mma_linearized_x {
                ParticipantAxis {
                    axis: col.axis,
                    extent: n_tiles.clone(),
                    start: SymExpr::Const(0),
                    step: SymExpr::Const(1),
                    binding: ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        stride: SymExpr::Const(1),
                        is_outermost: false,
                    },
                }
            } else if let Some((_, tile_n)) = mma_tiles {
                participant_axis_from_loop(
                    col,
                    ParticipantBinding::CtaTiled {
                        dim: GpuAxisDim::X,
                        tile_size: tile_n,
                    },
                )
            } else {
                participant_axis_from_loop(col, ParticipantBinding::CtaDirect { dim: GpuAxisDim::X })
            };
            pmap.push_axis(col_binding);

            let row_binding = if let Some(ref mr) = multi_row_warp_mapping {
                if mrw_linearized_x {
                    let n_tiles = SymExpr::CeilDiv(
                        Box::new(mr.logical_n.clone()),
                        Box::new(SymExpr::Const(i64::from(mr.tile_n))),
                    )
                    .simplify();
                    let m_tiles = if mr.tile_m > 1 {
                        SymExpr::CeilDiv(
                            Box::new(mr.logical_m.clone()),
                            Box::new(SymExpr::Const(i64::from(mr.tile_m))),
                        )
                        .simplify()
                    } else {
                        mr.logical_m.clone()
                    };
                    ParticipantAxis {
                        axis: row.axis,
                        extent: m_tiles,
                        start: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                        binding: ParticipantBinding::CtaLinearized {
                            dim: GpuAxisDim::X,
                            stride: n_tiles,
                            is_outermost: true,
                        },
                    }
                } else if mr.tile_m > 1 {
                    ParticipantAxis {
                        axis: row.axis,
                        extent: mr.logical_m.clone(),
                        start: row.start.clone(),
                        step: row.step.clone(),
                        binding: ParticipantBinding::CtaTiled {
                            dim: GpuAxisDim::Y,
                            tile_size: mr.tile_m,
                        },
                    }
                } else {
                    participant_axis_from_loop(
                        row,
                        ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                    )
                }
            } else if let Some((ref n_tiles, ref m_tiles)) = mma_linearized_x {
                ParticipantAxis {
                    axis: row.axis,
                    extent: m_tiles.clone(),
                    start: SymExpr::Const(0),
                    step: SymExpr::Const(1),
                    binding: ParticipantBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        stride: n_tiles.clone(),
                        is_outermost: true,
                    },
                }
            } else if let Some((tile_m, _)) = mma_tiles {
                    participant_axis_from_loop(
                        row,
                        ParticipantBinding::CtaTiled {
                            dim: GpuAxisDim::Y,
                            tile_size: tile_m,
                        },
                    )
                } else {
                    participant_axis_from_loop(
                        row,
                        ParticipantBinding::CtaDirect { dim: GpuAxisDim::Y },
                    )
                };
            pmap.push_axis(row_binding);

            if batch.len() == 1 {
                pmap.push_axis(participant_axis_from_loop(
                    &batch[0],
                    ParticipantBinding::CtaDirect { dim: GpuAxisDim::Z },
                ));
            } else if batch.len() >= 2 {
                for (i, ax) in batch.iter().enumerate() {
                    let stride = linearize_parallel_axes(&batch[i + 1..]);
                    pmap.push_axis(participant_axis_from_loop(
                        ax,
                        ParticipantBinding::CtaLinearized {
                            dim: GpuAxisDim::Z,
                            stride,
                            is_outermost: i == 0,
                        },
                    ));
                }
            }
        }
        if multi_row_warp_mapping.is_none() && !has_mma {
            pmap.legalize_grid(max_grid_dim, &GridSpecializationBounds::default());
        }
        return Ok((pmap, budget, committed_tile_pipeline));
    }

    // Non-contract 3D+ `ExactOrderedParallelOut` launches: bind outer parallel
    // axes onto (X, Y, Z) and apply the single `legalize_grid` legalizer so
    // any overflowing Y/Z (or rank >= 4 on CUDA/Vulkan) folds cleanly onto X.
    if contract_count == 0 && max_rank >= 3 {
        let can_bind_nd = compute_stages.first().is_some_and(|first| {
            first.outer_parallel.len() >= 3
                && first
                    .outer_parallel
                    .iter()
                    .all(|ax| sym_expr_dispatch_resolvable(&ax.extent, tensor_map))
                && compute_stages.iter().all(|st| {
                    matches!(
                        st.fusion_stage.node.kind,
                        ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    ) && parallel_extents_match(first, st)
                })
        });
        if can_bind_nd {
            let static_bounds = GridSpecializationBounds::default();
            let needs_linearize = match &grid {
                DispatchGrid::Direct([gx, gy, gz]) => {
                    max_rank >= 4
                        || !static_bounds.dim_proven_within_limit(gx, 1, max_grid_dim[0])
                        || !static_bounds.dim_proven_within_limit(gy, 1, max_grid_dim[1])
                        || !static_bounds.dim_proven_within_limit(gz, 1, max_grid_dim[2])
                }
                _ => false,
            };
            if needs_linearize {
                let rep = compute_stages[0];
                let mut pmap = LogicalParticipantMap {
                    root_mode: parallel_root,
                    grid: DispatchGrid::Direct([
                        linearize_parallel_axes(&rep.outer_parallel),
                        SymExpr::Const(1),
                        SymExpr::Const(1),
                    ]),
                    block,
                    subgroup_size: sg,
                    axes: Vec::new(),
                    coop_reduction: None,
                    multi_row_warp_mapping: None,
                    online_softmax_split_eligible: false,
                    promoted_output_axes: Vec::new(),
                    grid_stride_domains: Vec::new(),
                };
                for &st_idx in &launch.stage_indices {
                    let st = &stages[st_idx];
                    if matches!(
                        st.fusion_stage.node.kind,
                        ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    ) && !st.outer_parallel.is_empty()
                    {
                        for (i, ax) in st.outer_parallel.iter().enumerate() {
                            let stride = linearize_parallel_axes(&st.outer_parallel[i + 1..]);
                            pmap.push_axis(participant_axis_from_loop(
                                ax,
                                ParticipantBinding::CtaLinearized {
                                    dim: GpuAxisDim::X,
                                    stride,
                                    is_outermost: i == 0,
                                },
                            ));
                        }
                    }
                }
                pmap.legalize_grid(max_grid_dim, &GridSpecializationBounds::default());
                return Ok((pmap, budget, None));
            }
        }
    }

    let mut pmap = LogicalParticipantMap::try_from_scheduled_graph(
        &launch.graph,
        grid,
        block,
        sg,
        multi_row_warp_mapping,
    )
    .map_err(|detail| ScheduleError::InvalidOption { detail })?;
    pmap.root_mode = pmap.root_mode.with_reduction_order(reduction_order);
    Ok((pmap, budget, committed_tile_pipeline))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_fused_stages(
    builder: &mut PlanBuilder<'_>,
    program: &LoopProgram,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    stages: &[ExtractedStage],
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> Result<(Vec<StepNodeId>, usize), ScheduleError> {
    if stages.is_empty() {
        return Ok((Vec::new(), 0));
    }

    let mut promoted =
        promote_reshaped_2d_contraction_stages(program, stages, tensor_map, target, caps, options)?;
    // Prune dead pure-scalar stages (no tensor writes, no observable effects, and none of
    // their written SSA values read by any remaining stage or `program.result`).
    {
        fn collect_rv_vals(rv: &seismic_loop_ir::RegionValue, out: &mut HashSet<ValId>) {
            match rv {
                seismic_loop_ir::RegionValue::Scalar(e, _) => {
                    fn walk(e: &PureExpr, out: &mut HashSet<ValId>) {
                        match e {
                            PureExpr::Val(v) => {
                                out.insert(*v);
                            }
                            PureExpr::Unary { arg, .. }
                            | PureExpr::RoundTo { arg, .. }
                            | PureExpr::Cast { arg, .. }
                            | PureExpr::Bitcast { arg, .. } => walk(arg, out),
                            PureExpr::Math { args, .. } => {
                                for a in args {
                                    walk(a, out);
                                }
                            }
                            PureExpr::Binary { lhs, rhs, .. } => {
                                walk(lhs, out);
                                walk(rhs, out);
                            }
                            PureExpr::Fma { a, b, c, .. } => {
                                walk(a, out);
                                walk(b, out);
                                walk(c, out);
                            }
                            PureExpr::Select {
                                cond,
                                then_val,
                                else_val,
                                ..
                            } => {
                                walk(cond, out);
                                walk(then_val, out);
                                walk(else_val, out);
                            }
                            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
                        }
                    }
                    walk(e, out);
                }
                seismic_loop_ir::RegionValue::Tuple(items) => {
                    for it in items {
                        collect_rv_vals(it, out);
                    }
                }
                seismic_loop_ir::RegionValue::Tensor(_) => {}
            }
        }
        let mut result_vals = HashSet::new();
        collect_rv_vals(&program.result, &mut result_vals);
        let mut pruned_domains: Vec<WorkDomainId> = Vec::new();
        loop {
            let mut used_vals = result_vals.clone();
            for st in &promoted {
                used_vals.extend(st.reads_vals.iter().copied());
            }
            let before = promoted.len();
            promoted.retain(|st| {
                let keep = !is_pure_scalar_stage(st)
                    || st.writes_vals.iter().any(|v| used_vals.contains(v));
                if !keep {
                    pruned_domains.extend(st.fusion_stage.node.work_domains.iter().copied());
                }
                keep
            });
            if promoted.len() == before {
                break;
            }
        }
        if !pruned_domains.is_empty() {
            let mut live_domains: HashSet<WorkDomainId> = HashSet::new();
            for st in &promoted {
                live_domains.extend(st.fusion_stage.node.work_domains.iter().copied());
            }
            let mut seen_pruned: HashSet<WorkDomainId> = HashSet::new();
            let wd_has_effect: HashMap<WorkDomainId, bool> = program
                .work_domains
                .iter()
                .map(|d| (d.id, d.has_observable_side_effect))
                .collect();
            for wd in pruned_domains {
                if !live_domains.contains(&wd) && seen_pruned.insert(wd) {
                    if wd_has_effect.get(&wd).copied().unwrap_or(false) {
                        if let Some(first) = promoted.first_mut() {
                            first.fusion_stage.node.work_domains.push(wd);
                        }
                    } else {
                        builder
                            .mark_domain_eliminated(wd, "dead pure-scalar stage".into())
                            .map_err(|detail| ScheduleError::PlanBuild { detail })?;
                    }
                }
            }
        }
    }
    if promoted.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let stages = promoted.as_slice();

    let scheduled = fuse_and_plan_scratch(program, tensor_map, stages, target, caps, options)?;
    let dag = scheduled.dag;
    let launches = scheduled.launches;
    let total_cuts = scheduled.unresolved_cuts;
    let pdl_launch_edges = scheduled.pdl_launch_edges;
    let mut scratch_plan = scheduled.scratch_plan;

    let mut stage_to_launch = vec![0usize; stages.len()];
    let mut launch_in_ids = Vec::with_capacity(launches.len());
    let mut launch_out_ids = Vec::with_capacity(launches.len());
    let mut emitted_kernel_cursor = 0usize;

    // Scheduler-owned activation pre-quantization state (`X[M, K] -> Q_X[M, K/group_elems]`):
    // keyed on `(src_tensor, src_storage, group_elems, logical_m, logical_k,
    // src_row_stride_elems, rounding_mode, precision_contract)` and invalidated by
    // any intervening write to `src_storage`.
    type PreQuantKey = (
        TensorId,
        seismic_loop_ir::StorageId,
        u32,
        SymExpr,
        SymExpr,
        SymExpr,
        u8,
        seismic_lang::precision::PrecisionContract,
    );
    let mut next_prequant_tid: u32 = program
        .tensors
        .iter()
        .map(|t| t.id.0)
        .chain(scratch_plan.val_tensors.values().map(|t| t.0))
        .max()
        .map_or(0, |m| m.saturating_add(1));
    let mut active_prequants: HashMap<PreQuantKey, (StepNodeId, crate::CpuActPreQuantSpec)> =
        HashMap::new();
    // Newly emitted pre-quant launches that inherit incoming DAG edges of `launch_idx`.
    let mut prequant_created_at: Vec<(usize, StepNodeId)> = Vec::new();
    let mut prequant_to_consumer_edges: Vec<(StepNodeId, StepNodeId)> = Vec::new();

    // Pre-scan GPU `S8×S8->S32` MMA contractions sharing the same activation
    // `(src_storage, group_elems)` (segmented by any intervening write to
    // `src_storage`) so `should_hoist_prequant_act_i8` prices the true combined
    // sibling consumer N-tile count (e.g. `gate + up` in `dense_expand`, `Q/K/V`).
    let gpu_prequant_groups_per_launch: Vec<HashMap<(seismic_loop_ir::StorageId, u32), (u32, u64)>> =
        if !matches!(caps.backend, BackendTarget::Cpu { .. })
            && options.effective_admit_quantized_act_i8(program.admit)
            && options.effective_admit(program.admit) != AdmitContract::Exact
            && !options.effective_precision(program.admit).is_exact()
        {
            let mut per_launch_cands: Vec<Vec<PreQuantCandidate>> =
                Vec::with_capacity(launches.len());
            let mut per_launch_writes: Vec<HashSet<seismic_loop_ir::StorageId>> =
                Vec::with_capacity(launches.len());
            for launch in &launches {
                per_launch_cands.push(collect_prequant_candidates(
                    program,
                    tensor_map,
                    &launch.graph,
                    &scratch_plan,
                    false,
                ));
                let mut written = HashSet::new();
                for &st_idx in &launch.stage_indices {
                    for &wtid in &dag.stages[st_idx].writes_tensors {
                        if let Some(decl) = tensor_map.get(&wtid) {
                            written.insert(decl.view.storage);
                        }
                    }
                    for &(tid, sid) in &dag.stages[st_idx].storage_aliases {
                        if dag.stages[st_idx].writes_tensors.contains(&tid) {
                            written.insert(sid);
                        }
                    }
                }
                per_launch_writes.push(written);
            }
            let mut result: Vec<HashMap<(seismic_loop_ir::StorageId, u32), (u32, u64)>> =
                vec![HashMap::new(); launches.len()];
            // Segment launches per `(src_storage, group_elems)` between writes to `src_storage`.
            let mut open_segments: HashMap<
                (seismic_loop_ir::StorageId, u32),
                (Vec<usize>, u32, u64),
            > = HashMap::new();
            for l_idx in 0..launches.len() {
                for cand in &per_launch_cands[l_idx] {
                    let seg_key = (cand.src_storage, cand.group_elems);
                    let entry = open_segments
                        .entry(seg_key)
                        .or_insert_with(|| (Vec::new(), 0, 0));
                    entry.0.push(l_idx);
                    entry.1 = entry.1.saturating_add(1);
                    entry.2 = entry.2.saturating_add(cand.n_tiles_estimate);
                }
                let written = &per_launch_writes[l_idx];
                if !written.is_empty() {
                    let flushed_keys: Vec<_> = open_segments
                        .keys()
                        .copied()
                        .filter(|(sid, _)| written.contains(sid))
                        .collect();
                    for k in flushed_keys {
                        if let Some((indices, count, tiles)) = open_segments.remove(&k) {
                            for idx in indices {
                                result[idx].insert(k, (count, tiles));
                            }
                        }
                    }
                }
            }
            for (k, (indices, count, tiles)) in open_segments {
                for idx in indices {
                    result[idx].insert(k, (count, tiles));
                }
            }
            result
        } else {
            vec![HashMap::new(); launches.len()]
        };

    for (launch_idx, (mut launch, (participant_map, budget, committed_tile_pipeline))) in launches
        .into_iter()
        .zip(scheduled.launch_participants.into_iter())
        .enumerate()
    {
        for &st_idx in &launch.stage_indices {
            stage_to_launch[st_idx] = launch_idx;
        }
        let coordinate_map = participant_map.to_coordinate_map();
        let grid = participant_map.dispatch_grid().clone();
        let block = participant_map.block();
        let multi_row_warp_mapping = participant_map.multi_row_warp_mapping.clone();
        let is_outer_2d_cta_coop = participant_map.online_softmax_split_eligible;
        for &inner_ax in &participant_map.promoted_output_axes {
            if inner_ax.0 != u32::MAX {
                for node in &mut launch.graph.nodes {
                    if let ScheduledNodeKind::ExactOrderedParallelOut {
                        parallel_output_axes,
                        ..
                    } = &mut node.kind
                    {
                        if !parallel_output_axes.contains(&inner_ax.0) {
                            parallel_output_axes.push(inner_ax.0);
                        }
                    }
                }
            }
        }
        // Generic Split-KV / split online-softmax reduction for `Outer2dCtaCoop` launches
        // under `AdmitContract::Standard`: when `outer0 * outer1` under-fills the GPU's SMs,
        // split the inner token reduction loop across CTA Z (`S = min(64, ceil_div(num_sms, M*KV))`)
        // and pair with a warp-parallel online-softmax merge + epilogue launch.
        let online_split = if is_outer_2d_cta_coop
            && options.effective_admit(program.admit) == AdmitContract::Standard
            && block[0] > 1
        {
            let num_sms = options.physics.num_sms.max(1);
            detect_online_softmax_split(
                program,
                stages,
                &launch,
                tensor_map,
                num_sms,
            )
        } else {
            None
        };

        if let Some(split_plan) = online_split {
            let mut partial_graph = launch.graph.clone();
            let mut merge_graph = launch.graph.clone();
            for node in &mut partial_graph.nodes {
                if let ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } = &mut node.kind {
                    *stmts = split_plan.partial_stmts.clone();
                }
            }
            for node in &mut merge_graph.nodes {
                node.work_domains.clear();
                if let ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } = &mut node.kind {
                    *stmts = split_plan.epilogue_stmts.clone();
                }
            }
            let partial_grid = DispatchGrid::Direct([
                split_plan.outer1_extent.clone(),
                split_plan.outer0_extent.clone(),
                split_plan.split_count.clone(),
            ]);
            let merge_grid = DispatchGrid::Direct([
                split_plan.outer1_extent.clone(),
                split_plan.outer0_extent.clone(),
                SymExpr::Const(1),
            ]);
            let partial_id = push_scheduled_kernel(
                builder,
                partial_graph,
                partial_grid,
                block,
                budget,
                options.min_ctas_per_sm,
                None,
                multi_row_warp_mapping.clone(),
                coordinate_map.clone(),
                target,
                caps,
                &options.physics,
            )?;
            builder.set_kernel_online_softmax_split(
                partial_id,
                crate::OnlineSoftmaxSplitSpec {
                    role: crate::OnlineSoftmaxSplitRole::Partial,
                    exp_base: split_plan.exp_base,
                    split_count: split_plan.split_count.clone(),
                    outer0_extent: split_plan.outer0_extent.clone(),
                    outer1_extent: split_plan.outer1_extent.clone(),
                    split_token_axis: split_plan.split_token_axis,
                    m_tensor: split_plan.m_tensor,
                    l_tensor: split_plan.l_tensor,
                    acc_tensor: split_plan.acc_tensor,
                    g_extent: split_plan.g_extent.clone(),
                    w_extent: split_plan.w_extent.clone(),
                    neg_inf_nan_finalizer_stmts: split_plan.neg_inf_nan_finalizer_stmts.clone(),
                    split0_only_stmts: split_plan.split0_only_stmts.clone(),
                },
            );
            let merge_id = push_scheduled_kernel(
                builder,
                merge_graph,
                merge_grid,
                block,
                budget,
                options.min_ctas_per_sm,
                None,
                multi_row_warp_mapping.clone(),
                coordinate_map,
                target,
                caps,
                &options.physics,
            )?;
            builder.set_kernel_online_softmax_split(
                merge_id,
                crate::OnlineSoftmaxSplitSpec {
                    role: crate::OnlineSoftmaxSplitRole::Merge,
                    exp_base: split_plan.exp_base,
                    split_count: split_plan.split_count,
                    outer0_extent: split_plan.outer0_extent,
                    outer1_extent: split_plan.outer1_extent,
                    split_token_axis: split_plan.split_token_axis,
                    m_tensor: split_plan.m_tensor,
                    l_tensor: split_plan.l_tensor,
                    acc_tensor: split_plan.acc_tensor,
                    g_extent: split_plan.g_extent,
                    w_extent: split_plan.w_extent,
                    neg_inf_nan_finalizer_stmts: split_plan.neg_inf_nan_finalizer_stmts,
                    split0_only_stmts: split_plan.split0_only_stmts,
                },
            );
            builder.push_edge(partial_id, merge_id, StepEdgeKind::Data);
            scratch_plan.insert_split_merge_launch(emitted_kernel_cursor);
            emitted_kernel_cursor += 2;
            launch_in_ids.push(partial_id);
            launch_out_ids.push(merge_id);
        } else if let Some(split_reduce_plan) = detect_wide_partitioned_reduce_split(
            program,
            stages,
            &launch,
            &grid,
            block,
            caps,
            options,
            target,
            tensor_map,
        ) {
            let partial_tensor = TensorId(next_prequant_tid);
            next_prequant_tid = next_prequant_tid.saturating_add(1);
            let red_idx = split_reduce_plan.reduce_node_idx;
            let mut partial_graph = ScheduledGraph {
                nodes: vec![launch.graph.nodes[red_idx].clone()],
            };
            // Stage 1 writes directly to `partial_tensor`; clear register/global outputs
            // so lowering doesn't emit premature final-output stores.
            partial_graph.nodes[0].outputs.clear();

            let mut merge_graph = launch.graph.clone();
            merge_graph.nodes[red_idx].work_domains.clear();

            let partial_grid = DispatchGrid::Direct([
                SymExpr::Const(i64::from(split_reduce_plan.partitions)),
                split_reduce_plan.outer_extent.clone(),
                SymExpr::Const(1),
            ]);
            let merge_grid = DispatchGrid::Direct([
                split_reduce_plan.outer_extent.clone(),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]);
            let partial_spec = crate::SplitReduceSpec {
                role: crate::SplitReduceRole::Partial,
                partitions: split_reduce_plan.partitions,
                outer_extent: split_reduce_plan.outer_extent.clone(),
                outer_axis: split_reduce_plan.outer_axis,
                partial_tensor,
                state_len: split_reduce_plan.state_len,
            };
            let merge_spec = crate::SplitReduceSpec {
                role: crate::SplitReduceRole::Merge,
                ..partial_spec.clone()
            };
            // Stage 1 (`Partial`) dispatches `grid = [P, O, 1]` with only the
            // `PartitionedReduce` node, so retain only its `outer_axis` binding
            // (rebound from `CtaDirect { dim: X }` to `CtaDirect { dim: Y }`).
            let mut partial_coordinate_map = coordinate_map.clone();
            partial_coordinate_map.bindings.retain(|(ax, _)| {
                split_reduce_plan.outer_axis == Some(*ax)
            });
            for (_, bind) in &mut partial_coordinate_map.bindings {
                if let crate::AxisBinding::CtaDirect { dim, .. } = bind {
                    *dim = GpuAxisDim::Y;
                }
            }
            let partial_id = push_scheduled_kernel(
                builder,
                partial_graph,
                partial_grid,
                block,
                budget,
                options.min_ctas_per_sm,
                None,
                None,
                partial_coordinate_map,
                target,
                caps,
                &options.physics,
            )?;
            builder.set_kernel_split_reduce(partial_id, partial_spec);
            let merge_id = push_scheduled_kernel(
                builder,
                merge_graph,
                merge_grid,
                block,
                budget,
                options.min_ctas_per_sm,
                None,
                None,
                coordinate_map,
                target,
                caps,
                &options.physics,
            )?;
            builder.set_kernel_split_reduce(merge_id, merge_spec);
            builder.push_edge(partial_id, merge_id, StepEdgeKind::Data);
            scratch_plan.insert_split_merge_launch(emitted_kernel_cursor);
            emitted_kernel_cursor += 2;
            launch_in_ids.push(partial_id);
            launch_out_ids.push(merge_id);
        } else if let Some(split_k_plan) = detect_decode_contract_split_k(
            program,
            &launch,
            &grid,
            block,
            budget,
            multi_row_warp_mapping.as_ref(),
            caps,
            options,
            target,
            tensor_map,
        ) {
            let partial_tensor = TensorId(next_prequant_tid);
            next_prequant_tid = next_prequant_tid.saturating_add(1);
            let c_idx = split_k_plan.contract_node_idx;
            let mut partial_graph = ScheduledGraph {
                nodes: vec![launch.graph.nodes[c_idx].clone()],
            };
            // Stage 1 writes per-partition F32 partials directly to `partial_tensor`.
            partial_graph.nodes[0].outputs.clear();

            let mut merge_graph = launch.graph.clone();
            merge_graph.nodes[c_idx].work_domains.clear();

            let partial_grid = DispatchGrid::Direct([
                split_k_plan.grid_x.clone(),
                split_k_plan.grid_y.clone(),
                SymExpr::Const(i64::from(split_k_plan.split_k)),
            ]);
            let merge_grid = DispatchGrid::Direct([
                split_k_plan.grid_x.clone(),
                split_k_plan.grid_y.clone(),
                SymExpr::Const(1),
            ]);
            let partial_spec = crate::SplitReduceSpec {
                role: crate::SplitReduceRole::Partial,
                partitions: split_k_plan.split_k,
                outer_extent: split_k_plan.outer_extent.clone(),
                outer_axis: None,
                partial_tensor,
                state_len: 1,
            };
            let merge_spec = crate::SplitReduceSpec {
                role: crate::SplitReduceRole::Merge,
                ..partial_spec.clone()
            };
            let partial_id = push_scheduled_kernel(
                builder,
                partial_graph,
                partial_grid,
                block,
                budget,
                options.min_ctas_per_sm,
                None,
                multi_row_warp_mapping.clone(),
                coordinate_map.clone(),
                target,
                caps,
                &options.physics,
            )?;
            builder.set_kernel_split_reduce(partial_id, partial_spec);
            let merge_id = push_scheduled_kernel(
                builder,
                merge_graph,
                merge_grid,
                block,
                budget,
                options.min_ctas_per_sm,
                None,
                multi_row_warp_mapping,
                coordinate_map,
                target,
                caps,
                &options.physics,
            )?;
            builder.set_kernel_split_reduce(merge_id, merge_spec);
            builder.push_edge(partial_id, merge_id, StepEdgeKind::Data);
            scratch_plan.insert_split_merge_launch(emitted_kernel_cursor);
            emitted_kernel_cursor += 2;
            launch_in_ids.push(partial_id);
            launch_out_ids.push(merge_id);
        } else {
            // Hoist 1-pass `PreQuantizeActI8` (`X -> Q_X`) for:
            // 1. CPU `Rows8` `LanePerRow` `QuantizedActI8` prefill (`M > 1`, `grid_n > 1`),
            // 2. GPU `S8×S8->S32` MMA contractions where `should_hoist_prequant_act_i8`
            //    proves hoisting profitable (either opaque-layout `s32_fold_in_registers == false`
            //    such as Vulkan RADV `has_int8_coop_mat`, or sibling contractions sharing `X`).
            // Reuses existing `Q_X` across paired/grouped contractions (e.g. Q/K/V, gate/up)
            // until an intervening write to `src_storage`.
            let mut launch_prequant_acts: Vec<crate::CpuActPreQuantSpec> = Vec::new();
            let mut launch_prequant_producers: Vec<StepNodeId> = Vec::new();
            let is_cpu = matches!(caps.backend, BackendTarget::Cpu { .. });
            let effective_exact = options.effective_admit(program.admit) == AdmitContract::Exact
                || options.effective_precision(program.admit).is_exact();
            if options.effective_admit_quantized_act_i8(program.admit) && !effective_exact {
                let candidates: Vec<PreQuantCandidate> = if is_cpu {
                    if let Some(ref mrw) = multi_row_warp_mapping {
                        let is_prefill_multi_row = mrw.tile_m > 1 || caps.batch_m > 1;
                        let is_multi_tile_n = !matches!(
                            &mrw.logical_n,
                            SymExpr::Const(n) if *n <= i64::from(mrw.tile_n)
                        );
                        if mrw.row_layout == WarpRowLayout::LanePerRow
                            && is_prefill_multi_row
                            && is_multi_tile_n
                        {
                            collect_prequant_candidates(
                                program,
                                tensor_map,
                                &launch.graph,
                                &scratch_plan,
                                true,
                            )
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    }
                } else {
                    let sg = budget
                        .required_subgroup_size
                        .unwrap_or(target.supported_subgroup_sizes[0])
                        .max(1);
                    let raw_cands = collect_prequant_candidates(
                        program,
                        tensor_map,
                        &launch.graph,
                        &scratch_plan,
                        false,
                    );
                    raw_cands
                        .into_iter()
                        .filter(|cand| {
                            let (consumer_count, total_n_tiles) = gpu_prequant_groups_per_launch
                                .get(launch_idx)
                                .and_then(|m| m.get(&(cand.src_storage, cand.group_elems)))
                                .copied()
                                .unwrap_or((1, cand.n_tiles_estimate));
                            let s32_in_regs = cand.s8_mma.is_some_and(|mma| {
                                crate::planner::supports_s32_fold_in_registers(mma, caps.backend)
                            });
                            if s32_in_regs && consumer_count < 2 {
                                return false;
                            }
                            let m_est = match cand.logical_m.simplify() {
                                SymExpr::Const(v) if v > 0 => v as u64,
                                _ => u64::from(caps.batch_m),
                            };
                            let k_est = match cand.logical_k.simplify() {
                                SymExpr::Const(v) if v > 0 => v as u64,
                                _ => u64::from(cand.group_elems).saturating_mul(64),
                            };
                            let a_src_passes = if crate::planner::uses_single_pass_subwarp_a_quant(
                                cand.group_elems,
                                sg,
                                block[0].max(sg),
                            ) {
                                1
                            } else {
                                2
                            };
                            should_hoist_prequant_act_i8(
                                m_est,
                                k_est,
                                cand.group_elems,
                                cand.a_src_elem_bytes,
                                a_src_passes,
                                total_n_tiles,
                                &options.physics,
                            )
                        })
                        .collect()
                };
                if !candidates.is_empty() {
                    let eff_prec = options.effective_precision(program.admit);
                    for cand in candidates {
                        let key: PreQuantKey = (
                            cand.src_tensor,
                            cand.src_storage,
                            cand.group_elems,
                            cand.logical_m.clone(),
                            cand.logical_k.clone(),
                            cand.src_row_stride_elems.clone(),
                            0u8, // symmetric ties-to-even i8 rounding
                            eff_prec.clone(),
                        );
                        if let Some((pq_step_id, existing_spec)) = active_prequants.get(&key) {
                            if !launch_prequant_acts
                                .iter()
                                .any(|s| s.dst_scratch_tensor == existing_spec.dst_scratch_tensor)
                            {
                                launch_prequant_acts.push(existing_spec.clone());
                            }
                            if !launch_prequant_producers.contains(pq_step_id) {
                                launch_prequant_producers.push(*pq_step_id);
                            }
                        } else {
                            let dst_scratch_tensor = TensorId(next_prequant_tid);
                            next_prequant_tid = next_prequant_tid.saturating_add(1);
                            let spec = crate::CpuActPreQuantSpec {
                                src_tensor: cand.src_tensor,
                                src_storage: cand.src_storage,
                                group_elems: cand.group_elems,
                                logical_m: cand.logical_m.clone(),
                                logical_k: cand.logical_k.clone(),
                                src_row_stride_elems: cand.src_row_stride_elems.clone(),
                                dst_scratch_tensor,
                                packet_bytes: crate::CpuActPreQuantSpec::packet_bytes_for_group(
                                    cand.group_elems,
                                ),
                            };
                            let num_subs = spec.num_subs_expr();
                            let pq_grid = DispatchGrid::Direct([
                                SymExpr::CeilDiv(
                                    Box::new(num_subs),
                                    Box::new(SymExpr::Const(8)),
                                ),
                                spec.logical_m.clone(),
                                SymExpr::Const(1),
                            ]);
                            let pq_block = if is_cpu { [1, 1, 1] } else { [8, 1, 1] };
                            let pq_mapping = if is_cpu {
                                crate::ExecutionMapping::CpuSimd {
                                    worker_axis: 0,
                                    simd_axis: 1,
                                    simd_lanes: 1,
                                }
                            } else {
                                crate::ExecutionMapping::GpuSimt {
                                    cta_axes: [0, 1, 2],
                                    warp_axis: 0,
                                    lane_axis: 1,
                                }
                            };
                            let pq_graph = ScheduledGraph {
                                nodes: vec![ScheduledNode {
                                    work_domains: Vec::new(),
                                    kind: ScheduledNodeKind::PreQuantizeActI8 {
                                        spec: spec.clone(),
                                    },
                                    mapping: pq_mapping,
                                    outputs: Vec::new(),
                                }],
                            };
                            let pq_budget = ResourceBudget {
                                regs_per_thread: if is_cpu { 16 } else { 32 },
                                smem_bytes: 0,
                                min_ctas_per_sm: 1,
                                required_subgroup_size: None,
                            };
                            let pq_pmap = LogicalParticipantMap::try_from_scheduled_graph(
                                &pq_graph,
                                pq_grid.clone(),
                                pq_block,
                                target.supported_subgroup_sizes[0],
                                None,
                            )
                            .map_err(|detail| ScheduleError::InvalidOption { detail })?;
                            let pq_coord_map = pq_pmap.to_coordinate_map();
                            let pq_step_id = push_scheduled_kernel(
                                builder,
                                pq_graph,
                                pq_grid,
                                pq_block,
                                pq_budget,
                                1,
                                None,
                                None,
                                pq_coord_map,
                                target,
                                caps,
                                &options.physics,
                            )?;
                            scratch_plan.insert_companion_launch_before(emitted_kernel_cursor);
                            emitted_kernel_cursor += 1;
                            prequant_created_at.push((launch_idx, pq_step_id));
                            active_prequants.insert(key, (pq_step_id, spec.clone()));
                            launch_prequant_acts.push(spec);
                            launch_prequant_producers.push(pq_step_id);
                        }
                    }
                }
            }

            let id = push_scheduled_kernel_with_pipeline(
                builder,
                launch.graph.clone(),
                grid.clone(),
                block,
                budget,
                options.min_ctas_per_sm,
                None,
                multi_row_warp_mapping.clone(),
                committed_tile_pipeline,
                coordinate_map,
                target,
                caps,
                &options.physics,
            )?;
            if !launch_prequant_acts.is_empty() {
                builder.set_kernel_prequant_acts(id, launch_prequant_acts);
                for pq_id in launch_prequant_producers {
                    prequant_to_consumer_edges.push((pq_id, id));
                }
            }
            emitted_kernel_cursor += 1;
            launch_in_ids.push(id);
            launch_out_ids.push(id);
        }

        // Invalidate any cached pre-quantized activation buffers whose backing
        // `StorageId` is written by this launch.
        if !active_prequants.is_empty() {
            let mut written_storages: HashSet<seismic_loop_ir::StorageId> = HashSet::new();
            for &st_idx in &launch.stage_indices {
                for &wtid in &dag.stages[st_idx].writes_tensors {
                    if let Some(decl) = tensor_map.get(&wtid) {
                        written_storages.insert(decl.view.storage);
                    }
                }
                for &(tid, sid) in &dag.stages[st_idx].storage_aliases {
                    if dag.stages[st_idx].writes_tensors.contains(&tid) {
                        written_storages.insert(sid);
                    }
                }
            }
            if !written_storages.is_empty() {
                active_prequants.retain(|(_, src_storage, _, _, _, _, _, _), _| {
                    !written_storages.contains(src_storage)
                });
            }
        }
    }

    builder.push_dag_scratch_plan(scratch_plan);

    for (pq_id, consumer_id) in prequant_to_consumer_edges {
        builder.push_edge(pq_id, consumer_id, StepEdgeKind::Data);
    }

    // Emit exact cross-launch `StepEdgeKind::Data` edges from the full `StageDag`,
    // plus `StepEdgeKind::PdlOverlap` for post-grid verified `WaveSafePdl` cuts.
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();
    for edge in &dag.edges {
        if matches!(
            edge.kind,
            DependencyEdgeKind::Raw
                | DependencyEdgeKind::War
                | DependencyEdgeKind::Waw
                | DependencyEdgeKind::Alias
                | DependencyEdgeKind::ObservableEffect
        ) {
            let l_from = stage_to_launch[edge.from];
            let l_to = stage_to_launch[edge.to];
            if l_from != l_to {
                debug_assert!(
                    l_from < l_to,
                    "legalized launch order must be topological: {l_from} -> {l_to}"
                );
                if seen_edges.insert((l_from, l_to)) {
                    builder.push_edge(launch_out_ids[l_from], launch_in_ids[l_to], StepEdgeKind::Data);
                    for &(created_l, pq_id) in &prequant_created_at {
                        if created_l == l_to {
                            builder.push_edge(launch_out_ids[l_from], pq_id, StepEdgeKind::Data);
                        }
                    }
                    if pdl_launch_edges.contains(&(l_from, l_to)) {
                        builder.push_edge(
                            launch_out_ids[l_from],
                            launch_in_ids[l_to],
                            StepEdgeKind::PdlOverlap,
                        );
                    }
                }
            }
        }
    }

    Ok((launch_out_ids, total_cuts))
}

struct PreQuantCandidate {
    src_tensor: TensorId,
    src_storage: seismic_loop_ir::StorageId,
    group_elems: u32,
    logical_m: SymExpr,
    logical_k: SymExpr,
    src_row_stride_elems: SymExpr,
    a_src_elem_bytes: u32,
    n_tiles_estimate: u64,
    s8_mma: Option<MmaSpec>,
}

fn find_stmt_by_id<'a>(block: &'a Block, target: StmtId) -> Option<&'a Stmt> {
    for (sid, stmt) in &block.stmts {
        if *sid == target {
            return Some(stmt);
        }
        match stmt {
            Stmt::For { body, .. } => {
                if let Some(found) = find_stmt_by_id(body, target) {
                    return Some(found);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = find_stmt_by_id(then_block, target) {
                    return Some(found);
                }
                if let Some(found) = find_stmt_by_id(else_block, target) {
                    return Some(found);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if let Some(found) = find_stmt_by_id(cond_block, target) {
                    return Some(found);
                }
                if let Some(found) = find_stmt_by_id(body, target) {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

fn collect_prequant_loads(block: &Block, bare_2d: &mut Vec<TensorId>, rank3: &mut Vec<TensorId>) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load {
                tensor, indices, ..
            } => {
                if indices.len() == 2
                    && matches!(indices[0], seismic_loop_ir::PureExpr::Axis(_))
                    && matches!(indices[1], seismic_loop_ir::PureExpr::Axis(_))
                    && !bare_2d.contains(tensor)
                {
                    bare_2d.push(*tensor);
                } else if indices.len() == 3 && !rank3.contains(tensor) {
                    rank3.push(*tensor);
                }
            }
            Stmt::For { body, .. } => collect_prequant_loads(body, bare_2d, rank3),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_prequant_loads(then_block, bare_2d, rank3);
                collect_prequant_loads(else_block, bare_2d, rank3);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_prequant_loads(cond_block, bare_2d, rank3);
                collect_prequant_loads(body, bare_2d, rank3);
            }
            _ => {}
        }
    }
}

fn collect_prequant_candidates(
    program: &LoopProgram,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    graph: &ScheduledGraph,
    scratch_plan: &DagScratchPlan,
    is_cpu: bool,
) -> Vec<PreQuantCandidate> {
    let mut out = Vec::new();
    for node in &graph.nodes {
        let ScheduledNodeKind::Contract {
            stmts,
            recipes,
            tile_n,
            ..
        } = &node.kind
        else {
            continue;
        };
        let Some((w_tid, w_recipe)) = recipes
            .iter()
            .find(|(_, r)| !matches!(r.format().kind(), RepresentationKind::Dense(_)))
        else {
            continue;
        };
        let Some(planes) = w_recipe.format().planes() else {
            continue;
        };
        let group_elems = u32::from(planes.group_elems);
        let max_group_elems = if is_cpu { 32 } else { 64 };
        if group_elems == 0 || group_elems > max_group_elems || !group_elems.is_multiple_of(4) {
            continue;
        }
        let s8_mma = if is_cpu {
            let RepresentationKind::PackedRows(rl) = w_recipe.format().kind() else {
                continue;
            };
            if rl.layout != Layout::Rows8 {
                continue;
            }
            let code_planes: Vec<(u32, u32)> = rl
                .planes
                .iter()
                .filter_map(|p| match p.content {
                    seismic_lang::registry::RowPlaneContent::Codes { shift, bits } => {
                        Some((u32::from(shift), u32::from(bits)))
                    }
                    _ => None,
                })
                .collect();
            if code_planes.is_empty() {
                continue;
            }
            let is_signed_i8 = code_planes.len() == 1
                && code_planes[0].1 == 8
                && planes.code_semantics == seismic_operand::CodeSemantics::SignedI8;
            let dp4a_total_bits = code_planes
                .iter()
                .map(|&(shift, bits)| shift + bits)
                .max()
                .unwrap_or(0);
            let dp4a_ok = is_signed_i8
                || ((1..=7).contains(&dp4a_total_bits)
                    && matches!(
                        planes.code_semantics,
                        seismic_operand::CodeSemantics::Unsigned
                            | seismic_operand::CodeSemantics::Offset(_)
                    ));
            if !dp4a_ok {
                continue;
            }
            None
        } else {
            let Some(mma) = w_recipe.mma() else {
                continue;
            };
            if mma.a != MmaElem::S8 || mma.b != MmaElem::S8 || mma.acc != MmaElem::S32 {
                continue;
            }
            if planes.exact_signed_i8_multiplier().is_none() {
                continue;
            }
            Some(mma)
        };

        // Resolve the exact dense contraction activation operand from `recipes`
        // (never "first non-weight bare 2D load") and verify it is loaded with bare
        // `[row, k]` axes inside `stmts`.
        let Some((x_tid, _)) = recipes.iter().find(|(tid, r)| {
            tid != w_tid && matches!(r.format().kind(), RepresentationKind::Dense(_))
        }) else {
            continue;
        };
        let x_tid = *x_tid;
        let mut bare_2d_loads = Vec::new();
        let mut rank3_loads = Vec::new();
        for &sid in stmts {
            if let Some(Stmt::For { body, .. }) = find_stmt_by_id(&program.body, sid) {
                collect_prequant_loads(body, &mut bare_2d_loads, &mut rank3_loads);
            }
        }
        let Some(x_decl) = tensor_map.get(&x_tid) else {
            continue;
        };
        let Some(a_src_elem_bytes) =
            crate::planner::dense_dtype_elem_bytes(x_decl.view.decoded_dtype)
        else {
            continue;
        };
        if !matches!(
            x_decl.view.decoded_dtype,
            seismic_lang::types::DType::F32
                | seismic_lang::types::DType::F16
                | seismic_lang::types::DType::BF16
        ) {
            continue;
        }
        let n_tiles_estimate = tensor_map
            .get(w_tid)
            .and_then(|d| d.view.extents.first())
            .and_then(|e| match e.simplify() {
                SymExpr::Const(v) if v > 0 => {
                    Some((v as u64).div_ceil(u64::from((*tile_n).max(16))).max(1))
                }
                _ => None,
            })
            .unwrap_or(32);
        // Accept both:
        // 1. Canonical row-major 2D activations `[M, K]` loaded with bare `[row, k]` axes.
        // 2. Contiguous row-major rank-3 reshaped activations `[M, Q, W]` (e.g.
        //    `attention_output`'s `linear(reshape(gated, (M, Q*W)), output_weight, summed)`)
        //    whose trailing dims `[Q, W]` are packed contiguous (`strides = [Q*W, W, 1]`)
        //    and match the weight's K extent.
        let (logical_m, logical_k, src_row_stride_elems) =
            if x_decl.view.extents.len() == 2 && x_decl.view.strides.len() == 2 {
                if !bare_2d_loads.contains(&x_tid)
                    || x_decl.view.strides[1].simplify() != SymExpr::Const(1)
                {
                    continue;
                }
                (
                    x_decl.view.extents[0].clone(),
                    x_decl.view.extents[1].clone(),
                    x_decl.view.strides[0].clone(),
                )
            } else if x_decl.view.extents.len() == 3
                && x_decl.view.strides.len() == 3
                && x_decl.view.slab.is_none()
            {
                if !rank3_loads.contains(&x_tid) {
                    continue;
                }
                let expected_k_a = SymExpr::Mul(
                    Box::new(x_decl.view.extents[1].clone()),
                    Box::new(x_decl.view.extents[2].clone()),
                )
                .simplify();
                let expected_k_b = SymExpr::Mul(
                    Box::new(x_decl.view.extents[2].clone()),
                    Box::new(x_decl.view.extents[1].clone()),
                )
                .simplify();
                let s0 = x_decl.view.strides[0].simplify();
                let w_k_ok = tensor_map.get(w_tid).is_some_and(|w_decl| {
                    w_decl.view.extents.len() == 2 && {
                        let wk = w_decl.view.extents[1].simplify();
                        wk == expected_k_a || wk == expected_k_b
                    }
                });
                if !w_k_ok
                    || x_decl.view.strides[2].simplify() != SymExpr::Const(1)
                    || x_decl.view.strides[1].simplify() != x_decl.view.extents[2].simplify()
                    || (s0 != expected_k_a && s0 != expected_k_b)
                {
                    continue;
                }
                (
                    x_decl.view.extents[0].clone(),
                    s0,
                    x_decl.view.strides[0].clone(),
                )
            } else {
                continue;
            };
        // Only hoist global-resident activations (never CTA-private Shared/Register scratches).
        if let Some(alloc) = scratch_plan.allocation_for_tensor(x_tid) {
            if matches!(
                alloc.tier,
                crate::ScratchTier::Registers | crate::ScratchTier::Shared
            ) {
                continue;
            }
        }
        out.push(PreQuantCandidate {
            src_tensor: x_tid,
            src_storage: x_decl.view.storage,
            group_elems,
            logical_m,
            logical_k,
            src_row_stride_elems,
            a_src_elem_bytes,
            n_tiles_estimate,
            s8_mma,
        });
    }
    out
}

struct DetectedOnlineSoftmaxSplit {
    exp_base: crate::OnlineSoftmaxExpBase,
    split_count: SymExpr,
    outer0_extent: SymExpr,
    outer1_extent: SymExpr,
    split_token_axis: AxisId,
    partial_stmts: Vec<StmtId>,
    epilogue_stmts: Vec<StmtId>,
    m_tensor: TensorId,
    l_tensor: TensorId,
    acc_tensor: TensorId,
    g_extent: SymExpr,
    w_extent: SymExpr,
    neg_inf_nan_finalizer_stmts: Vec<StmtId>,
    split0_only_stmts: Vec<StmtId>,
}

fn find_for_body_by_axis<'a>(block: &'a Block, target: AxisId) -> Option<&'a Block> {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For { axis, body, .. } => {
                if *axis == target {
                    return Some(body);
                }
                if let Some(found) = find_for_body_by_axis(body, target) {
                    return Some(found);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = find_for_body_by_axis(then_block, target) {
                    return Some(found);
                }
                if let Some(found) = find_for_body_by_axis(else_block, target) {
                    return Some(found);
                }
            }
            Stmt::While { body, .. } => {
                if let Some(found) = find_for_body_by_axis(body, target) {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

fn pure_expr_mentions_val_or_op<F: Fn(&PureExpr) -> bool>(
    expr: &PureExpr,
    defs: &HashMap<ValId, &PureExpr>,
    pred: &F,
    depth: u32,
) -> bool {
    if pred(expr) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match expr {
        PureExpr::Val(v) => defs
            .get(v)
            .is_some_and(|e| pure_expr_mentions_val_or_op(e, defs, pred, depth - 1)),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => {
            pure_expr_mentions_val_or_op(arg, defs, pred, depth - 1)
        }
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| pure_expr_mentions_val_or_op(a, defs, pred, depth - 1)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_mentions_val_or_op(lhs, defs, pred, depth - 1)
                || pure_expr_mentions_val_or_op(rhs, defs, pred, depth - 1)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_mentions_val_or_op(a, defs, pred, depth - 1)
                || pure_expr_mentions_val_or_op(b, defs, pred, depth - 1)
                || pure_expr_mentions_val_or_op(c, defs, pred, depth - 1)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_mentions_val_or_op(cond, defs, pred, depth - 1)
                || pure_expr_mentions_val_or_op(then_val, defs, pred, depth - 1)
                || pure_expr_mentions_val_or_op(else_val, defs, pred, depth - 1)
        }
        _ => false,
    }
}

fn match_online_softmax_absorb_loop(
    head_ax: AxisId,
    head_end: &SymExpr,
    body: &Block,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<(
    TensorId,
    TensorId,
    TensorId,
    SymExpr,
    SymExpr,
    SymExpr,
    SymExpr,
    crate::OnlineSoftmaxExpBase,
)> {
    use seismic_loop_ir::{PureBinaryOp, PureMathOp};
    let mut let_defs: HashMap<ValId, &PureExpr> = HashMap::new();
    let mut load_tensors: HashMap<ValId, TensorId> = HashMap::new();
    for (_, stmt) in &body.stmts {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                let_defs.insert(*dst, expr);
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                ..
            } => {
                if indices.len() == 1 && matches!(indices[0], PureExpr::Axis(a) if a == head_ax) {
                    load_tensors.insert(*dst, *tensor);
                }
            }
            _ => {}
        }
    }

    let is_f32_scratch_1d = |tid: TensorId| -> Option<SymExpr> {
        let decl = tensor_map.get(&tid)?;
        (decl.role == TensorRole::Scratch
            && decl.view.decoded_dtype == DType::F32
            && decl.view.extents.len() == 1)
            .then(|| decl.view.extents[0].clone())
    };
    let is_f32_scratch_2d = |tid: TensorId| -> Option<(SymExpr, SymExpr)> {
        let decl = tensor_map.get(&tid)?;
        (decl.role == TensorRole::Scratch
            && decl.view.decoded_dtype == DType::F32
            && decl.view.extents.len() == 2)
            .then(|| (decl.view.extents[0].clone(), decl.view.extents[1].clone()))
    };

    let mut m_tensor: Option<(TensorId, SymExpr, &PureExpr)> = None;
    let mut l_tensor: Option<(TensorId, SymExpr, crate::OnlineSoftmaxExpBase, &PureExpr)> = None;
    let mut acc_tensor: Option<(
        TensorId,
        SymExpr,
        SymExpr,
        SymExpr,
        Option<crate::OnlineSoftmaxExpBase>,
    )> = None;

    for (_, stmt) in &body.stmts {
        match stmt {
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } if indices.len() == 1 && matches!(indices[0], PureExpr::Axis(a) if a == head_ax) => {
                let Some(g_ext) = is_f32_scratch_1d(*tensor) else {
                    continue;
                };
                let reads_self = pure_expr_mentions_val_or_op(
                    value,
                    &let_defs,
                    &|e| matches!(e, PureExpr::Val(v) if load_tensors.get(v) == Some(tensor)),
                    12,
                );
                if !reads_self {
                    continue;
                }
                let has_max = pure_expr_mentions_val_or_op(
                    value,
                    &let_defs,
                    &|e| {
                        matches!(
                            e,
                            PureExpr::Binary { op: PureBinaryOp::Max, .. }
                                | PureExpr::Math { op: PureMathOp::Max, .. }
                        )
                    },
                    8,
                );
                let has_exp_e = pure_expr_mentions_val_or_op(
                    value,
                    &let_defs,
                    &|e| matches!(e, PureExpr::Math { op: PureMathOp::Exp, .. }),
                    8,
                );
                let has_exp2 = pure_expr_mentions_val_or_op(
                    value,
                    &let_defs,
                    &|e| matches!(e, PureExpr::Math { op: PureMathOp::Exp2, .. }),
                    8,
                );
                if has_exp_e && has_exp2 {
                    return None;
                }
                let has_exp = has_exp_e || has_exp2;
                if has_max && !has_exp && m_tensor.is_none() {
                    m_tensor = Some((*tensor, g_ext, value));
                } else if has_exp && l_tensor.is_none() {
                    let base = if has_exp2 {
                        crate::OnlineSoftmaxExpBase::Exp2
                    } else {
                        crate::OnlineSoftmaxExpBase::Exp
                    };
                    l_tensor = Some((*tensor, g_ext, base, value));
                }
            }
            Stmt::For {
                axis: col_ax,
                end: col_end,
                carries,
                body: col_body,
                ..
            } if carries.is_empty() => {
                let mut col_lets = let_defs.clone();
                let mut col_loads: HashMap<ValId, TensorId> = HashMap::new();
                for (_, cstmt) in &col_body.stmts {
                    match cstmt {
                        Stmt::Let { dst, expr, .. } => {
                            col_lets.insert(*dst, expr);
                        }
                        Stmt::Load {
                            dst,
                            tensor,
                            indices,
                            ..
                        } if indices.len() == 2
                            && matches!(indices[0], PureExpr::Axis(a) if a == head_ax)
                            && matches!(indices[1], PureExpr::Axis(a) if a == *col_ax) =>
                        {
                            col_loads.insert(*dst, *tensor);
                        }
                        Stmt::Store {
                            tensor,
                            indices,
                            value,
                            ..
                        } if indices.len() == 2
                            && matches!(indices[0], PureExpr::Axis(a) if a == head_ax)
                            && matches!(indices[1], PureExpr::Axis(a) if a == *col_ax) =>
                        {
                            if let Some((g_ext, w_ext)) = is_f32_scratch_2d(*tensor) {
                                let reads_self = pure_expr_mentions_val_or_op(
                                    value,
                                    &col_lets,
                                    &|e| matches!(e, PureExpr::Val(v) if col_loads.get(v) == Some(tensor)),
                                    8,
                                );
                                if reads_self && acc_tensor.is_none() {
                                    let acc_exp_e = pure_expr_mentions_val_or_op(
                                        value,
                                        &col_lets,
                                        &|e| matches!(e, PureExpr::Math { op: PureMathOp::Exp, .. }),
                                        8,
                                    );
                                    let acc_exp2 = pure_expr_mentions_val_or_op(
                                        value,
                                        &col_lets,
                                        &|e| {
                                            matches!(e, PureExpr::Math { op: PureMathOp::Exp2, .. })
                                        },
                                        8,
                                    );
                                    if acc_exp_e && acc_exp2 {
                                        return None;
                                    }
                                    let acc_base = if acc_exp2 {
                                        Some(crate::OnlineSoftmaxExpBase::Exp2)
                                    } else if acc_exp_e {
                                        Some(crate::OnlineSoftmaxExpBase::Exp)
                                    } else {
                                        None
                                    };
                                    acc_tensor = Some((*tensor, g_ext, w_ext, col_end.clone(), acc_base));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let (m_tid, m_g, m_new_expr) = m_tensor?;
    let (l_tid, l_g, exp_base, l_value) = l_tensor?;
    let (acc_tid, acc_g, w_ext, col_end, acc_exp_base) = acc_tensor?;
    if !is_exact_online_softmax_l_update(
        l_value,
        l_tid,
        m_tid,
        m_new_expr,
        &let_defs,
        &load_tensors,
    ) {
        return None;
    }
    if m_tid == l_tid || m_tid == acc_tid || l_tid == acc_tid {
        return None;
    }
    if m_g != l_g || m_g != acc_g {
        return None;
    }
    if let Some(ab) = acc_exp_base {
        if ab != exp_base {
            return None;
        }
    }
    Some((
        m_tid,
        l_tid,
        acc_tid,
        m_g,
        w_ext,
        head_end.clone(),
        col_end,
        exp_base,
    ))
}

fn resolve_let_expr<'a>(
    mut expr: &'a PureExpr,
    let_defs: &HashMap<ValId, &'a PureExpr>,
    max_depth: usize,
) -> &'a PureExpr {
    for _ in 0..max_depth {
        if let PureExpr::Val(v) = expr {
            if let Some(&def) = let_defs.get(v) {
                expr = def;
                continue;
            }
        }
        break;
    }
    expr
}

/// Verify that `expr` is literally `exp(m_old - m_new)` / `exp2(m_old - m_new)`
/// (optionally wrapped in `-inf` safety `Select(..., 0.0 | 1.0, carry)`),
/// rejecting any extra arithmetic multiplier/offset OR any non-`(m_old - m_new)`
/// exponent argument (such as `exp2(1.0)` or `exp2(runtime_param)`).
fn is_exact_exp_carry(
    expr: &PureExpr,
    m_tid: TensorId,
    m_new_expr: &PureExpr,
    let_defs: &HashMap<ValId, &PureExpr>,
    load_tensors: &HashMap<ValId, TensorId>,
    depth: usize,
) -> bool {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureBinaryOp, PureMathOp};
    if depth == 0 {
        return false;
    }
    let is_zero_or_one_const = |e: &PureExpr| -> bool {
        match resolve_let_expr(e, let_defs, 8) {
            PureExpr::Const(ReferenceScalar::F32(bits)) => {
                let v = f32::from_bits(*bits);
                v == 0.0 || v == 1.0
            }
            _ => false,
        }
    };
    let is_m_old_minus_m_new = |arg: &PureExpr| -> bool {
        let resolved_arg = resolve_let_expr(arg, let_defs, 8);
        let PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs,
            rhs,
            ..
        } = resolved_arg
        else {
            return false;
        };
        let lhs_is_m_old = matches!(
            resolve_let_expr(lhs, let_defs, 8),
            PureExpr::Val(v) if load_tensors.get(v) == Some(&m_tid)
        );
        if !lhs_is_m_old {
            return false;
        }
        let m_new_resolved = resolve_let_expr(m_new_expr, let_defs, 8);
        resolve_let_expr(rhs, let_defs, 8) == m_new_resolved
    };
    match resolve_let_expr(expr, let_defs, 8) {
        PureExpr::Math {
            op: PureMathOp::Exp | PureMathOp::Exp2,
            args,
            ..
        } => args.len() == 1 && is_m_old_minus_m_new(&args[0]),
        PureExpr::Select {
            then_val, else_val, ..
        } => {
            (is_zero_or_one_const(then_val)
                && is_exact_exp_carry(else_val, m_tid, m_new_expr, let_defs, load_tensors, depth - 1))
                || (is_zero_or_one_const(else_val)
                    && is_exact_exp_carry(
                        then_val,
                        m_tid,
                        m_new_expr,
                        let_defs,
                        load_tensors,
                        depth - 1,
                    ))
        }
        _ => false,
    }
}

/// Structurally verify that `l[head_ax]`'s update is strictly the linear
/// online-softmax recurrence `l = l * carry + p` (or `fma(l, carry, p)` /
/// `fma(carry, l, p)`) where `carry = exp/exp2(m_old - m_new)`, rejecting any
/// extra multiplier, non-linear term, or non-`(m_old - m_new)` exponent.
fn is_exact_online_softmax_l_update(
    value: &PureExpr,
    l_tid: TensorId,
    m_tid: TensorId,
    m_new_expr: &PureExpr,
    let_defs: &HashMap<ValId, &PureExpr>,
    load_tensors: &HashMap<ValId, TensorId>,
) -> bool {
    use seismic_loop_ir::PureBinaryOp;
    let is_direct_l_load = |e: &PureExpr| -> bool {
        matches!(
            resolve_let_expr(e, let_defs, 8),
            PureExpr::Val(v) if load_tensors.get(v) == Some(&l_tid)
        )
    };
    let mentions_l = |e: &PureExpr| -> bool {
        pure_expr_mentions_val_or_op(
            e,
            let_defs,
            &|sub| matches!(sub, PureExpr::Val(v) if load_tensors.get(v) == Some(&l_tid)),
            12,
        )
    };
    let is_carry_expr = |e: &PureExpr| -> bool {
        !mentions_l(e) && is_exact_exp_carry(e, m_tid, m_new_expr, let_defs, load_tensors, 8)
    };
    let is_l_mul_carry = |e: &PureExpr| -> bool {
        match resolve_let_expr(e, let_defs, 8) {
            PureExpr::Binary {
                op: PureBinaryOp::Mul,
                lhs,
                rhs,
                ..
            } => {
                (is_direct_l_load(lhs) && is_carry_expr(rhs))
                    || (is_direct_l_load(rhs) && is_carry_expr(lhs))
            }
            _ => false,
        }
    };

    match resolve_let_expr(value, let_defs, 8) {
        PureExpr::Fma { a, b, c, .. } => {
            !mentions_l(c)
                && ((is_direct_l_load(a) && is_carry_expr(b))
                    || (is_direct_l_load(b) && is_carry_expr(a)))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            (is_l_mul_carry(lhs) && !mentions_l(rhs)) || (is_l_mul_carry(rhs) && !mentions_l(lhs))
        }
        _ => false,
    }
}

fn sym_expr_mentions_axis(sym: &SymExpr, target: AxisId) -> bool {
    match sym {
        SymExpr::Axis(a) => *a == target,
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            sym_expr_mentions_axis(a, target) || sym_expr_mentions_axis(b, target)
        }
        _ => false,
    }
}

fn pure_expr_invariant_of_token(
    expr: &PureExpr,
    token_ax: AxisId,
    loop_defined_loads_or_carries: &HashSet<ValId>,
    let_defs: &HashMap<ValId, &PureExpr>,
    depth: usize,
) -> bool {
    if depth == 0 {
        return false;
    }
    match expr {
        PureExpr::Const(_) | PureExpr::Extent { .. } => true,
        PureExpr::Axis(a) => *a != token_ax,
        PureExpr::Val(v) => {
            if loop_defined_loads_or_carries.contains(v) {
                return false;
            }
            match let_defs.get(v) {
                Some(rhs) => pure_expr_invariant_of_token(
                    rhs,
                    token_ax,
                    loop_defined_loads_or_carries,
                    let_defs,
                    depth - 1,
                ),
                // Program/outer-scope parameter defined outside the token loop is token-invariant.
                None => true,
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_invariant_of_token(
            arg,
            token_ax,
            loop_defined_loads_or_carries,
            let_defs,
            depth - 1,
        ),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_invariant_of_token(
                lhs,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            ) && pure_expr_invariant_of_token(
                rhs,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            )
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_invariant_of_token(
                a,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            ) && pure_expr_invariant_of_token(
                b,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            ) && pure_expr_invariant_of_token(
                c,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            )
        }
        PureExpr::Math { args, .. } => args.iter().all(|a| {
            pure_expr_invariant_of_token(
                a,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            )
        }),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_invariant_of_token(
                cond,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            ) && pure_expr_invariant_of_token(
                then_val,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            ) && pure_expr_invariant_of_token(
                else_val,
                token_ax,
                loop_defined_loads_or_carries,
                let_defs,
                depth - 1,
            )
        }
    }
}

/// True iff `stmt` unconditionally overwrites the exact same set of indices of
/// `target_tid` on every iteration of `token_ax` without reading `target_tid`.
fn stmt_unconditionally_kills_scratch(stmt: &Stmt, target_tid: TensorId, token_ax: AxisId) -> bool {
    fn walk<'a>(
        stmt: &'a Stmt,
        target_tid: TensorId,
        token_ax: AxisId,
        tainted_vals: &mut HashSet<ValId>,
        let_defs: &mut HashMap<ValId, &'a PureExpr>,
        saw_store: &mut bool,
    ) -> bool {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                let_defs.insert(*dst, expr);
                true
            }
            Stmt::DivRem { dst, .. } => {
                tainted_vals.insert(*dst);
                true
            }
            Stmt::Load { dst, tensor, .. } => {
                tainted_vals.insert(*dst);
                *tensor != target_tid
            }
            Stmt::Store {
                tensor, indices, ..
            } => {
                if *tensor == target_tid {
                    if !indices.iter().all(|idx| {
                        pure_expr_invariant_of_token(idx, token_ax, tainted_vals, let_defs, 8)
                    }) {
                        return false;
                    }
                    *saw_store = true;
                }
                true
            }
            Stmt::For {
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                if !carries.is_empty()
                    || sym_expr_mentions_axis(start, token_ax)
                    || sym_expr_mentions_axis(end, token_ax)
                    || sym_expr_mentions_axis(step, token_ax)
                {
                    return false;
                }
                body.stmts
                    .iter()
                    .all(|(_, s)| walk(s, target_tid, token_ax, tainted_vals, let_defs, saw_store))
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                let mut r = HashSet::new();
                let mut w = HashSet::new();
                let mut dv = HashSet::new();
                let mut rv = HashSet::new();
                collect_stmt_io(stmt, &mut r, &mut w, &mut dv, &mut rv);
                if !r.contains(&target_tid) && !w.contains(&target_tid) {
                    return true;
                }
                if r.contains(&target_tid) {
                    return false;
                }
                // If `cond` is strictly invariant of `token_ax` (same branch taken on
                // every token iteration), then `target_tid` is killed on every iteration
                // that writes it iff every branch that writes `target_tid` unconditionally
                // overwrites it with token-invariant indices.
                if !pure_expr_invariant_of_token(cond, token_ax, tainted_vals, let_defs, 8) {
                    return false;
                }
                let check_branch = |blk: &Block| -> (bool, bool) {
                    let mut br_r = HashSet::new();
                    let mut br_w = HashSet::new();
                    let mut br_dv = HashSet::new();
                    let mut br_rv = HashSet::new();
                    for (_, bs) in &blk.stmts {
                        collect_stmt_io(bs, &mut br_r, &mut br_w, &mut br_dv, &mut br_rv);
                    }
                    if !br_w.contains(&target_tid) {
                        return (!br_r.contains(&target_tid), false);
                    }
                    let mut br_saw = false;
                    let mut br_tainted = tainted_vals.clone();
                    let mut br_lets = let_defs.clone();
                    let ok = blk.stmts.iter().all(|(_, bs)| {
                        walk(bs, target_tid, token_ax, &mut br_tainted, &mut br_lets, &mut br_saw)
                    });
                    (ok && br_saw, br_saw)
                };
                let (then_ok, then_saw) = check_branch(then_block);
                let (else_ok, else_saw) = check_branch(else_block);
                if then_ok && else_ok && (then_saw || else_saw) {
                    *saw_store = true;
                    true
                } else {
                    false
                }
            }
            Stmt::While { .. } => {
                // Any data-dependent loop inside the killer statement prevents proving
                // unconditional overwrite of `target_tid`.
                let mut r = HashSet::new();
                let mut w = HashSet::new();
                let mut dv = HashSet::new();
                let mut rv = HashSet::new();
                collect_stmt_io(stmt, &mut r, &mut w, &mut dv, &mut rv);
                !r.contains(&target_tid) && !w.contains(&target_tid)
            }
            _ => true,
        }
    }
    let mut tainted_vals = HashSet::new();
    let mut let_defs = HashMap::new();
    let mut saw_store = false;
    walk(
        stmt,
        target_tid,
        token_ax,
        &mut tainted_vals,
        &mut let_defs,
        &mut saw_store,
    ) && saw_store
}

/// Structurally verify that `body` of the split token loop has zero non-accumulator
/// cross-iteration scratch dependencies: every scratch tensor other than `{m, l, acc}`
/// that is written inside the token loop must be unconditionally killed before any read
/// in the same iteration.
fn token_loop_has_only_state_carried_scratch(
    token_ax: AxisId,
    body: &Block,
    state_set: &HashSet<TensorId>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> bool {
    let mut all_reads = HashSet::new();
    let mut all_writes = HashSet::new();
    let mut dv = HashSet::new();
    let mut rv = HashSet::new();
    for (_, s) in &body.stmts {
        collect_stmt_io(s, &mut all_reads, &mut all_writes, &mut dv, &mut rv);
    }
    let non_state_written_scratch: HashSet<TensorId> = all_writes
        .into_iter()
        .filter(|tid| {
            !state_set.contains(tid)
                && tensor_map
                    .get(tid)
                    .is_some_and(|d| d.role == TensorRole::Scratch)
        })
        .collect();
    if non_state_written_scratch.is_empty() {
        return true;
    }

    fn check_block(
        block: &Block,
        token_ax: AxisId,
        non_state_written: &HashSet<TensorId>,
        killed: &mut HashSet<TensorId>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            if let Stmt::If {
                then_block,
                else_block,
                ..
            } = stmt
            {
                let mut then_killed = killed.clone();
                let mut else_killed = killed.clone();
                if !check_block(then_block, token_ax, non_state_written, &mut then_killed) {
                    return false;
                }
                if !check_block(else_block, token_ax, non_state_written, &mut else_killed) {
                    return false;
                }
                let mut next_killed: HashSet<TensorId> =
                    then_killed.intersection(&else_killed).copied().collect();
                for &tid in non_state_written {
                    if !next_killed.contains(&tid)
                        && stmt_unconditionally_kills_scratch(stmt, tid, token_ax)
                    {
                        next_killed.insert(tid);
                    }
                }
                *killed = next_killed;
                continue;
            }
            let mut s_reads = HashSet::new();
            let mut s_writes = HashSet::new();
            let mut s_dv = HashSet::new();
            let mut s_rv = HashSet::new();
            collect_stmt_io(stmt, &mut s_reads, &mut s_writes, &mut s_dv, &mut s_rv);
            for tid in &s_reads {
                if non_state_written.contains(tid) && !killed.contains(tid) {
                    return false;
                }
            }
            for tid in &s_writes {
                if non_state_written.contains(tid)
                    && !s_reads.contains(tid)
                    && stmt_unconditionally_kills_scratch(stmt, *tid, token_ax)
                {
                    killed.insert(*tid);
                }
            }
        }
        true
    }

    let mut killed = HashSet::new();
    check_block(body, token_ax, &non_state_written_scratch, &mut killed)
}

fn eval_const_f32(expr: &PureExpr, let_defs: &HashMap<ValId, &PureExpr>, depth: usize) -> Option<f32> {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::syntax::ast::UnaryOp;
    if depth == 0 {
        return None;
    }
    match expr {
        PureExpr::Const(ReferenceScalar::F32(bits)) => Some(f32::from_bits(*bits)),
        PureExpr::Unary {
            op: UnaryOp::Neg,
            arg,
            ..
        } => eval_const_f32(arg, let_defs, depth - 1).map(|v| -v),
        PureExpr::Cast { arg, .. } => eval_const_f32(arg, let_defs, depth - 1),
        PureExpr::Val(v) => let_defs
            .get(v)
            .and_then(|e| eval_const_f32(e, let_defs, depth - 1)),
        _ => None,
    }
}

/// Structurally verify that all 3 accumulators (`m`, `l`, `acc`) are unconditionally
/// initialized to their monoid neutral identities (`-inf`, `0.0`, `0.0`) before the
/// split token loop, with zero pre-token loads or non-neutral stores.
fn verify_neutral_state_init(
    pre_stmts: &[(StmtId, Stmt)],
    m_tensor: TensorId,
    l_tensor: TensorId,
    acc_tensor: TensorId,
    g_extent: &SymExpr,
    w_extent: &SymExpr,
    absorb_g_end: &SymExpr,
    absorb_w_end: &SymExpr,
) -> bool {
    struct InitState {
        m_tensor: TensorId,
        l_tensor: TensorId,
        acc_tensor: TensorId,
        g_extent: SymExpr,
        w_extent: SymExpr,
        absorb_g_end: SymExpr,
        absorb_w_end: SymExpr,
        m_inited: bool,
        l_inited: bool,
        acc_inited: bool,
    }

    impl InitState {
        fn matches_g(&self, e: &SymExpr) -> bool {
            let s = e.simplify();
            s == self.g_extent || s == self.absorb_g_end
        }
        fn matches_w(&self, e: &SymExpr) -> bool {
            let s = e.simplify();
            s == self.w_extent || s == self.absorb_w_end
        }
    }

    fn walk<'a>(
        stmts: &'a [(StmtId, Stmt)],
        in_branch: bool,
        loops: &mut Vec<(AxisId, &'a SymExpr, &'a SymExpr)>,
        let_defs: &mut HashMap<ValId, &'a PureExpr>,
        state: &mut InitState,
    ) -> bool {
        for (_, stmt) in stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    let_defs.insert(*dst, expr);
                }
                Stmt::Load { tensor, .. } => {
                    if *tensor == state.m_tensor
                        || *tensor == state.l_tensor
                        || *tensor == state.acc_tensor
                    {
                        return false;
                    }
                }
                Stmt::Store {
                    tensor,
                    indices,
                    value,
                    ..
                } => {
                    let is_m = *tensor == state.m_tensor;
                    let is_l = *tensor == state.l_tensor;
                    let is_acc = *tensor == state.acc_tensor;
                    if !is_m && !is_l && !is_acc {
                        continue;
                    }
                    let Some(v) = eval_const_f32(value, let_defs, 8) else {
                        return false;
                    };
                    if is_m {
                        if !(v.is_infinite() && v.is_sign_negative()) {
                            return false;
                        }
                        if !in_branch
                            && indices.len() == 1
                            && matches!(indices[0], PureExpr::Axis(ax) if loops.iter().any(|(la, s, e)| *la == ax && matches!(s, SymExpr::Const(0)) && state.matches_g(e)))
                        {
                            state.m_inited = true;
                        }
                    } else if is_l {
                        if v != 0.0 {
                            return false;
                        }
                        if !in_branch
                            && indices.len() == 1
                            && matches!(indices[0], PureExpr::Axis(ax) if loops.iter().any(|(la, s, e)| *la == ax && matches!(s, SymExpr::Const(0)) && state.matches_g(e)))
                        {
                            state.l_inited = true;
                        }
                    } else if is_acc {
                        if v != 0.0 {
                            return false;
                        }
                        if !in_branch
                            && indices.len() == 2
                            && matches!(indices[0], PureExpr::Axis(ax_g) if loops.iter().any(|(la, s, e)| *la == ax_g && matches!(s, SymExpr::Const(0)) && state.matches_g(e)))
                            && matches!(indices[1], PureExpr::Axis(ax_w) if loops.iter().any(|(la, s, e)| *la == ax_w && matches!(s, SymExpr::Const(0)) && state.matches_w(e)))
                        {
                            state.acc_inited = true;
                        }
                    }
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
                    let full_uncond = !in_branch
                        && carries.is_empty()
                        && matches!(step, SymExpr::Const(1));
                    if full_uncond {
                        loops.push((*axis, start, end));
                    }
                    let ok = walk(&body.stmts, !full_uncond, loops, let_defs, state);
                    if full_uncond {
                        loops.pop();
                    }
                    if !ok {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !walk(&then_block.stmts, true, loops, let_defs, state)
                        || !walk(&else_block.stmts, true, loops, let_defs, state)
                    {
                        return false;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if !walk(&cond_block.stmts, true, loops, let_defs, state)
                        || !walk(&body.stmts, true, loops, let_defs, state)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    let mut state = InitState {
        m_tensor,
        l_tensor,
        acc_tensor,
        g_extent: g_extent.simplify(),
        w_extent: w_extent.simplify(),
        absorb_g_end: absorb_g_end.simplify(),
        absorb_w_end: absorb_w_end.simplify(),
        m_inited: false,
        l_inited: false,
        acc_inited: false,
    };
    let mut loops = Vec::new();
    let mut let_defs = HashMap::new();
    walk(pre_stmts, false, &mut loops, &mut let_defs, &mut state)
        && state.m_inited
        && state.l_inited
        && state.acc_inited
}

fn find_split_token_loop_in_stmt(
    stmt: &Stmt,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<(
    AxisId,
    TensorId,
    TensorId,
    TensorId,
    SymExpr,
    SymExpr,
    SymExpr,
    SymExpr,
    crate::OnlineSoftmaxExpBase,
)> {
    fn find_absorb_in_block(
        block: &Block,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
    ) -> Option<(
        TensorId,
        TensorId,
        TensorId,
        SymExpr,
        SymExpr,
        SymExpr,
        SymExpr,
        crate::OnlineSoftmaxExpBase,
    )> {
        for (_, s) in &block.stmts {
            match s {
                Stmt::For {
                    axis,
                    end,
                    carries,
                    body,
                    ..
                } if carries.is_empty() => {
                    if let Some(found) =
                        match_online_softmax_absorb_loop(*axis, end, body, tensor_map)
                    {
                        return Some(found);
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if let Some(found) = find_absorb_in_block(then_block, tensor_map) {
                        return Some(found);
                    }
                    if let Some(found) = find_absorb_in_block(else_block, tensor_map) {
                        return Some(found);
                    }
                }
                _ => {}
            }
        }
        None
    }

    match stmt {
        Stmt::For {
            axis,
            step,
            carries,
            body,
            ..
        } => {
            if carries.is_empty() && matches!(step, SymExpr::Const(1)) {
                if let Some((m, l, acc, g, w, g_end, w_end, exp_base)) =
                    find_absorb_in_block(body, tensor_map)
                {
                    let state_set: HashSet<TensorId> = [m, l, acc].into_iter().collect();
                    if token_loop_has_only_state_carried_scratch(
                        *axis,
                        body,
                        &state_set,
                        tensor_map,
                    ) {
                        return Some((*axis, m, l, acc, g, w, g_end, w_end, exp_base));
                    }
                    return None;
                }
            }
            for (_, child) in &body.stmts {
                if let Some(found) = find_split_token_loop_in_stmt(child, tensor_map) {
                    return Some(found);
                }
            }
            None
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for (_, child) in &then_block.stmts {
                if let Some(found) = find_split_token_loop_in_stmt(child, tensor_map) {
                    return Some(found);
                }
            }
            for (_, child) in &else_block.stmts {
                if let Some(found) = find_split_token_loop_in_stmt(child, tensor_map) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

fn collect_stmt_io(
    stmt: &Stmt,
    reads_tensors: &mut HashSet<TensorId>,
    writes_tensors: &mut HashSet<TensorId>,
    def_vals: &mut HashSet<ValId>,
    read_vals: &mut HashSet<ValId>,
) {
    fn walk_expr(expr: &PureExpr, read_vals: &mut HashSet<ValId>) {
        match expr {
            PureExpr::Val(v) => {
                read_vals.insert(*v);
            }
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => walk_expr(arg, read_vals),
            PureExpr::Math { args, .. } => {
                for a in args {
                    walk_expr(a, read_vals);
                }
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                walk_expr(lhs, read_vals);
                walk_expr(rhs, read_vals);
            }
            PureExpr::Fma { a, b, c, .. } => {
                walk_expr(a, read_vals);
                walk_expr(b, read_vals);
                walk_expr(c, read_vals);
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                walk_expr(cond, read_vals);
                walk_expr(then_val, read_vals);
                walk_expr(else_val, read_vals);
            }
            _ => {}
        }
    }
    fn walk_sym(sym: &SymExpr, read_vals: &mut HashSet<ValId>) {
        match sym {
            SymExpr::Param(v) => {
                read_vals.insert(*v);
            }
            SymExpr::Add(a, b)
            | SymExpr::Sub(a, b)
            | SymExpr::Mul(a, b)
            | SymExpr::FloorDiv(a, b)
            | SymExpr::CeilDiv(a, b)
            | SymExpr::Max(a, b)
            | SymExpr::Min(a, b) => {
                walk_sym(a, read_vals);
                walk_sym(b, read_vals);
            }
            _ => {}
        }
    }
    match stmt {
        Stmt::Let { dst, expr, .. } => {
            def_vals.insert(*dst);
            walk_expr(expr, read_vals);
        }
        Stmt::DivRem { dst, lhs, rhs, .. } => {
            def_vals.insert(*dst);
            walk_expr(lhs, read_vals);
            walk_expr(rhs, read_vals);
        }
        Stmt::Load {
            dst,
            tensor,
            indices,
            ..
        } => {
            def_vals.insert(*dst);
            reads_tensors.insert(*tensor);
            for idx in indices {
                walk_expr(idx, read_vals);
            }
        }
        Stmt::Store {
            tensor,
            indices,
            value,
            ..
        } => {
            writes_tensors.insert(*tensor);
            for idx in indices {
                walk_expr(idx, read_vals);
            }
            walk_expr(value, read_vals);
        }
        Stmt::Check { cond, .. } => walk_expr(cond, read_vals),
        Stmt::For {
            start,
            end,
            step,
            carries,
            body,
            ..
        } => {
            walk_sym(start, read_vals);
            walk_sym(end, read_vals);
            walk_sym(step, read_vals);
            for (vid, _, init, next) in carries {
                def_vals.insert(*vid);
                walk_expr(init, read_vals);
                walk_expr(next, read_vals);
            }
            for (_, s) in &body.stmts {
                collect_stmt_io(s, reads_tensors, writes_tensors, def_vals, read_vals);
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            joins,
            ..
        } => {
            walk_expr(cond, read_vals);
            for (rp, _, _) in joins {
                if let seismic_loop_ir::RegionParam::Scalar(v, _) = rp {
                    def_vals.insert(*v);
                }
            }
            for (_, s) in &then_block.stmts {
                collect_stmt_io(s, reads_tensors, writes_tensors, def_vals, read_vals);
            }
            for (_, s) in &else_block.stmts {
                collect_stmt_io(s, reads_tensors, writes_tensors, def_vals, read_vals);
            }
        }
        Stmt::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            for (vid, _, init, next) in carries {
                def_vals.insert(*vid);
                walk_expr(init, read_vals);
                walk_expr(next, read_vals);
            }
            for (_, s) in &cond_block.stmts {
                collect_stmt_io(s, reads_tensors, writes_tensors, def_vals, read_vals);
            }
            walk_expr(cond, read_vals);
            for (_, s) in &body.stmts {
                collect_stmt_io(s, reads_tensors, writes_tensors, def_vals, read_vals);
            }
        }
        _ => {}
    }
}

struct WidePartitionedReduceSplitPlan {
    reduce_node_idx: usize,
    partitions: u32,
    outer_extent: SymExpr,
    outer_axis: Option<AxisId>,
    state_len: u32,
}

struct WideReduceStageSpec {
    outer_extent: SymExpr,
    outer_axis: Option<AxisId>,
    state_len: u32,
    partitions: u32,
}

/// Little's Law required resident warps per SM to hide `mem_latency_ns` at
/// `stream_bw_gb_s` using `max_load_vector_bytes` per lane.
fn little_law_required_warps_per_sm(
    target: &TargetContext,
    physics: &crate::TargetPhysics,
) -> u32 {
    let sg = target.supported_subgroup_sizes[0].max(1);
    let b_req_per_sm = ((physics.stream_bw_gb_s * physics.mem_latency_ns)
        / f64::from(physics.num_sms.max(1)))
    .max(1.0);
    let bytes_per_lane = f64::from(physics.max_load_vector_bytes.clamp(4, 16));
    let req = (b_req_per_sm / (f64::from(sg) * bytes_per_lane)).ceil().max(1.0) as u32;
    req.min(physics.max_warps_per_sm.max(1))
}

/// Single wave-saturation and Little's Law CTA `block_x` cap solver replacing
/// scattered `256`/`512`/`1024` block-size cutoffs.
///
/// Enforces the widest hardware subgroup alignment (`max(supported_subgroup_sizes)`,
/// and `>= 64` on Vulkan per `direct_module.rs::WIDEST_SUBGROUP`) by construction
/// so dual-wave AMD RDNA3 (`[32, 64]`) and Vulkan subgroup-reading kernels never
/// emit a partial-subgroup `workgroup_x = 32`.
fn solve_wave_saturated_block_x(
    target: &TargetContext,
    physics: &crate::TargetPhysics,
    caps: TargetCapabilities,
    static_cta_count: Option<u64>,
) -> u32 {
    let sg = target.supported_subgroup_sizes[0].max(1);
    let max_sg = target.supported_subgroup_sizes[0]
        .max(target.supported_subgroup_sizes[1])
        .max(1);
    let min_align = if matches!(caps.backend, BackendTarget::Vulkan { .. }) {
        max_sg.max(64)
    } else {
        max_sg
    };
    let max_warps_cta = (target.max_threads_per_cta / sg)
        .min(physics.max_warps_per_sm.max(1))
        .max(1);
    let target_warps_sm = little_law_required_warps_per_sm(target, physics);
    let warps_cta = if let Some(ctas) = static_cta_count {
        let ctas_per_sm = (ctas / u64::from(physics.num_sms.max(1)))
            .min(u64::from(target.max_ctas_per_sm.max(1))) as u32;
        if ctas_per_sm >= target_warps_sm {
            // Grid already saturates SM latency-hiding warps at 1 warp/CTA (0 cross-warp barriers).
            1
        } else {
            target_warps_sm
                .div_ceil(ctas_per_sm.max(1))
                .next_power_of_two()
                .clamp(1, max_warps_cta)
        }
    } else {
        // For symbolic/unknown grid counts, size CTA warps to the largest
        // power of two `<= target_warps_sm / 2` so at least 2 concurrent CTAs
        // can co-reside per SM for barrier hiding while saturating memory latency.
        let half = (target_warps_sm / 2).max(1);
        let prev_pow2 = 1u32 << (31 - half.leading_zeros());
        prev_pow2.clamp(1, max_warps_cta)
    };
    let bx = warps_cta.saturating_mul(sg);
    let aligned = if min_align <= target.max_threads_per_cta {
        bx.max(min_align)
            .next_multiple_of(min_align)
            .min((target.max_threads_per_cta / min_align) * min_align)
    } else {
        bx.min(target.max_threads_per_cta)
    };
    aligned.max(1)
}

/// Single-owner predicate determining whether a single `PartitionedReduce` stage
/// qualifies for 2-stage multi-CTA wide-reduction splitting by comparing
/// `T_1stage` vs `T_2stage(P) + tau + 2 * partial_bytes / stream_bw` directly
/// from [`TargetPhysics`].
///
/// Shared by `compute_wide_reduce_eligible` (for `DriverLoweringCompat`) and
/// `detect_wide_partitioned_reduce_split` so fusion and launch emission never drift.
fn wide_partitioned_reduce_stage_spec(
    stage: &ExtractedStage,
    smap: &HashMap<StmtId, &Stmt>,
    grid_bounds: &GridSpecializationBounds,
    physics: &crate::TargetPhysics,
    sm_capacity: u64,
    max_partitions_cap: u32,
    grid_override: Option<&DispatchGrid>,
) -> Option<WideReduceStageSpec> {
    let ScheduledNodeKind::PartitionedReduce { stmts, merge } = &stage.fusion_stage.node.kind
    else {
        return None;
    };
    if stmts.is_empty() || !matches!(merge.partial_residency, ValueResidency::Register) {
        return None;
    }
    // Preserve non-zero start / non-unit step soundness (Astra mcsgv5 #4):
    // `SplitReduceSpec` binds `outer_axis` directly to `ctaid.y` / `ctaid.x` in
    // `[0, outer_extent)`, so only admit 0-based unit-step outer axes.
    let outer_axis = match stage.outer_parallel.as_slice() {
        [] => None,
        [only]
            if only.start.simplify() == SymExpr::Const(0)
                && only.step.simplify() == SymExpr::Const(1) =>
        {
            Some(only.axis)
        }
        _ => return None,
    };
    let grid = grid_override.unwrap_or(&stage.grid);
    let DispatchGrid::Direct([gx, SymExpr::Const(1), SymExpr::Const(1)]) = grid else {
        return None;
    };
    let sm_capacity = sm_capacity.max(1);
    // Only split when the single-stage outer CTA count is strictly below full
    // SM saturation (`gx < num_sms * ctas_per_sm`): when all SMs are already
    // saturated (e.g. `outer_ctas = 128_000`), splitting K adds launch overhead
    // + partial-buffer DRAM traffic with zero concurrency gain.
    let outer_limit = u32::try_from(sm_capacity.saturating_sub(1)).unwrap_or(u32::MAX);
    if outer_limit == 0 || !grid_bounds.dim_proven_within_limit(gx, 1, outer_limit) {
        return None;
    }

    // Locate the root `Stmt::For` reduction loop inside `stmts`.
    let mut nested = HashSet::new();
    for sid in stmts {
        if let Some(stmt) = smap.get(sid) {
            collect_nested_stmt_ids_in_stmt(stmt, &mut nested);
        } else {
            return None;
        }
    }
    let roots: Vec<&Stmt> = stmts
        .iter()
        .filter(|sid| !nested.contains(sid))
        .filter_map(|sid| smap.get(sid).copied())
        .collect();
    if roots.len() != 1 {
        return None;
    }
    let Stmt::For {
        start,
        end,
        step,
        carries,
        body,
        ..
    } = roots[0]
    else {
        return None;
    };
    if step.simplify() != SymExpr::Const(1)
        || carries.is_empty()
        || carries.len() != merge.partial_state_vals.len()
        || !carries
            .iter()
            .all(|(_, dt, _, _)| *dt == seismic_lang::types::DType::F32)
        || block_has_any_store_in_launch(body)
    {
        return None;
    }

    // Only admit `SplitReduceSpec` for independent scalar `F32` `Add`/`Max`/`Min`
    // combine ops supported by `codegen::lower::cta_coop` (never `Mul`/product
    // or coupled multi-carry online merges, which would be rejected in codegen).
    let n_carries = carries.len();
    let supported_scalar_combine = merge.combine_block.params.len() == 2 * n_carries
        && merge.combine_block.stmts.len() == n_carries
        && merge.combine_block.yields.len() == n_carries
        && merge
            .combine_block
            .stmts
            .iter()
            .enumerate()
            .all(|(i, (_, s))| {
                let Stmt::Let {
                    dst,
                    dtype: seismic_lang::types::DType::F32,
                    expr,
                } = s
                else {
                    return false;
                };
                let lhs_v = ValId(i as u32);
                let rhs_v = ValId((n_carries + i) as u32);
                let matches_pair = |a: &PureExpr, b: &PureExpr| {
                    matches!(
                        (a, b),
                        (PureExpr::Val(x), PureExpr::Val(y))
                            if (*x == lhs_v && *y == rhs_v) || (*x == rhs_v && *y == lhs_v)
                    )
                };
                let op_ok = match expr {
                    PureExpr::Binary {
                        op:
                            seismic_loop_ir::PureBinaryOp::Add
                            | seismic_loop_ir::PureBinaryOp::Max
                            | seismic_loop_ir::PureBinaryOp::Min,
                        lhs,
                        rhs,
                        ..
                    } => matches_pair(lhs, rhs),
                    PureExpr::Math {
                        op: seismic_loop_ir::PureMathOp::Max | seismic_loop_ir::PureMathOp::Min,
                        args,
                        ..
                    } if args.len() == 2 => matches_pair(&args[0], &args[1]),
                    _ => false,
                };
                op_ok
                    && matches!(
                        &merge.combine_block.yields[i],
                        RegionValue::Scalar(PureExpr::Val(yv), seismic_lang::types::DType::F32)
                            if yv == dst
                    )
            });
    if !supported_scalar_combine {
        return None;
    }

    let reduce_extent = match (start.simplify(), end.simplify()) {
        (SymExpr::Const(s), SymExpr::Const(e)) if s >= 0 && e > s => (e - s) as u64,
        _ => return None,
    };
    let outer_ctas_est: u64 = match gx.simplify() {
        SymExpr::Const(o) if o > 0 => o as u64,
        _ => grid_bounds.upper_bound(gx)?.max(1),
    };
    if outer_ctas_est >= sm_capacity {
        return None;
    }
    let state_len = carries.len() as u32;
    let stream_bw = physics.stream_bw_gb_s.max(0.1);
    let total_reduce_bytes = (outer_ctas_est.saturating_mul(reduce_extent).saturating_mul(4)) as f64;
    let active_ctas_1stage = outer_ctas_est.min(sm_capacity);
    let eta_1stage = (active_ctas_1stage as f64 / sm_capacity as f64)
        .min(1.0)
        .max(1e-6);
    let t_1stage_us = total_reduce_bytes / (stream_bw * eta_1stage * 1e3);

    // Choose optimal power-of-2 partition count `p` in `2..=max_p` minimizing
    // `T_2stage(p) = T_reduce(eta_2stage) + tau + 2 * partial_bytes / stream_bw`.
    let max_p = max_partitions_cap.min(u32::try_from(reduce_extent / 2).unwrap_or(u32::MAX));
    let mut best_split: Option<(f64, u32)> = None;
    let mut p = 2u32;
    while p <= max_p {
        let active_ctas_2stage = outer_ctas_est
            .saturating_mul(u64::from(p))
            .min(sm_capacity);
        let eta_2stage = (active_ctas_2stage as f64 / sm_capacity as f64)
            .min(1.0)
            .max(1e-6);
        let partial_bytes =
            (outer_ctas_est.saturating_mul(u64::from(p)).saturating_mul(u64::from(state_len)).saturating_mul(4)) as f64;
        let t_2stage_us = total_reduce_bytes / (stream_bw * eta_2stage * 1e3)
            + physics.launch_overhead_us
            + (2.0 * partial_bytes) / (stream_bw * 1e3);
        if t_2stage_us < t_1stage_us
            && best_split.is_none_or(|(best_t, _)| t_2stage_us < best_t)
        {
            best_split = Some((t_2stage_us, p));
        }
        match p.checked_mul(2) {
            Some(next) => p = next,
            None => break,
        }
    }
    let (_, partitions) = best_split?;

    Some(WideReduceStageSpec {
        outer_extent: gx.simplify(),
        outer_axis,
        state_len,
        partitions,
    })
}

/// Concurrent CTA saturation capacity (`num_sms * ctas_per_sm`) for a
/// wide-reduction CTA sized by `solve_wave_saturated_block_x`.
fn wide_reduce_sm_capacity(
    target: &TargetContext,
    physics: &crate::TargetPhysics,
    caps: TargetCapabilities,
) -> u64 {
    let sg = target.supported_subgroup_sizes[0].max(1);
    let cta_warps = (solve_wave_saturated_block_x(target, physics, caps, None) / sg).max(1);
    let ctas_per_sm = (physics.max_warps_per_sm / cta_warps)
        .clamp(1, target.max_ctas_per_sm.max(1));
    u64::from(physics.num_sms.max(1))
        .saturating_mul(u64::from(ctas_per_sm))
        .max(1)
}

fn compute_wide_reduce_eligible(
    program: &LoopProgram,
    stages: &[ExtractedStage],
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    grid_bounds: &GridSpecializationBounds,
) -> Vec<bool> {
    if options.effective_admit(program.admit) != AdmitContract::Standard
        || matches!(caps.backend, BackendTarget::Cpu { .. })
        || target.max_threads_per_cta <= 1
        || !stages.iter().any(|s| {
            matches!(
                s.fusion_stage.node.kind,
                ScheduledNodeKind::PartitionedReduce { .. }
            )
        })
    {
        return vec![false; stages.len()];
    }
    let sm_capacity = wide_reduce_sm_capacity(target, &options.physics, caps);
    let mut smap = HashMap::new();
    index_program_stmts(&program.body, &mut smap);
    stages
        .iter()
        .map(|st| {
            wide_partitioned_reduce_stage_spec(
                st,
                &smap,
                grid_bounds,
                &options.physics,
                sm_capacity,
                target.max_threads_per_cta,
                None,
            )
            .is_some()
        })
        .collect()
}

/// Detect a wide `PartitionedReduce` launch whose outer CTA count under-fills
/// the GPU (`outer_ctas < 4 * num_sms`) and whose reduction extent is wide
/// (`V >= 4096`), so splitting into Stage 1 (`grid = [P, O, 1]` partial reduce)
/// + Stage 2 (`grid = [O, 1, 1]` merge + trailing epilogue) saturates the GPU.
#[allow(clippy::too_many_arguments)]
struct DecodeContractSplitKPlan {
    contract_node_idx: usize,
    split_k: u32,
    grid_x: SymExpr,
    grid_y: SymExpr,
    outer_extent: SymExpr,
}

/// Physics-derived Decode Split-K (`DD 124` Pillar 2) for underfilled SMs:
/// when `AdmitContract::Standard` GPU decode (`caps.batch_m <= 2`) launches
/// `base_ctas = ceil(N / tile_n)` strictly below `sm_capacity` such that
/// Little's Law `eta_mlp(base_ctas) < 1.0`, solve `argmin_{S_K >= 2} T_total(S_K)`
/// on `quant_block_elems` boundaries (`K >= S_K * 4 * quant_block_elems`) and
/// admit Split-K iff `T_split_k(S_K) + tau_merge + partial_traffic < T_1stage`.
#[allow(clippy::too_many_arguments)]
fn detect_decode_contract_split_k(
    program: &LoopProgram,
    launch: &FusedLaunch,
    grid: &DispatchGrid,
    block: [u32; 3],
    budget: ResourceBudget,
    multi_row_warp_mapping: Option<&MultiRowWarpMapping>,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    target: &TargetContext,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<DecodeContractSplitKPlan> {
    if options.effective_admit(program.admit) != AdmitContract::Standard {
        return None;
    }
    if matches!(caps.backend, BackendTarget::Cpu { .. }) || caps.batch_m > 2 {
        return None;
    }
    let mrw = multi_row_warp_mapping?;
    if mrw.row_layout == WarpRowLayout::LanePerRow {
        return None;
    }
    let DispatchGrid::Direct([grid_x, grid_y, z_expr]) = grid else {
        return None;
    };
    if z_expr.simplify() != SymExpr::Const(1) {
        return None;
    }
    let SymExpr::Const(base_x) = grid_x.simplify() else {
        return None;
    };
    let SymExpr::Const(base_y) = grid_y.simplify() else {
        return None;
    };
    if base_x <= 0 || base_y <= 0 {
        return None;
    }
    let SymExpr::Const(n_const) = mrw.logical_n.simplify() else {
        return None;
    };
    if n_const <= 0 {
        return None;
    }

    // Require a single non-MMA quantized `Contract` node in the launch.
    let mut contract_idx: Option<usize> = None;
    let mut contract_stmts: Option<&[StmtId]> = None;
    let mut quant_weight: Option<(TensorId, u32)> = None;
    for (idx, node) in launch.graph.nodes.iter().enumerate() {
        if let ScheduledNodeKind::Contract { stmts, recipes, .. } = &node.kind {
            if contract_idx.is_some() {
                return None;
            }
            if recipes.iter().any(|(_, r)| r.mma().is_some()) {
                return None;
            }
            let (w_tid, w_rec) = recipes.iter().find(|(_, r)| {
                !matches!(r.format().kind(), RepresentationKind::Dense(_))
                    && r.format().planes().is_some()
            })?;
            let planes = w_rec.format().planes()?;
            let quant_block_elems = w_rec
                .format()
                .elems_per_block()
                .max(u32::from(planes.group_elems))
                .max(1);
            contract_idx = Some(idx);
            contract_stmts = Some(stmts.as_slice());
            quant_weight = Some((*w_tid, quant_block_elems));
        }
    }
    let contract_node_idx = contract_idx?;
    let (w_tid, quant_block_elems) = quant_weight?;
    let w_decl = *tensor_map.get(&w_tid)?;
    let SymExpr::Const(k_phys_const) = w_decl.view.extents.last()?.simplify() else {
        return None;
    };
    if k_phys_const <= 0 {
        return None;
    }
    let k_phys_u32 = u32::try_from(k_phys_const).ok()?;

    // Derive logical reduction extent `k_logical = reduce_end - reduce_start` from the
    // contraction's reduction loop (retaining physical `w_decl.view.extents.last()`
    // strictly for row stride/addressing) so short logical K prefixes over wide physical
    // weight rows are priced and partitioned strictly by their logical K interval.
    let k_logical_u32 = if let Some(stmts) = contract_stmts.filter(|s| !s.is_empty()) {
        let mut found_loop: Option<(SymExpr, SymExpr)> = None;
        for &sid in stmts {
            if let Some(Stmt::For {
                start,
                end,
                carries,
                parallel: false,
                ..
            }) = find_stmt_by_id(&program.body, sid)
            {
                if !carries.is_empty() {
                    found_loop = Some((start.simplify(), end.simplify()));
                    break;
                }
            }
        }
        let (r_start, r_end) = found_loop?;
        if r_start != SymExpr::Const(0) {
            return None;
        }
        let SymExpr::Const(k_log_const) =
            SymExpr::Sub(Box::new(r_end), Box::new(r_start)).simplify()
        else {
            return None;
        };
        if k_log_const <= 0 {
            return None;
        }
        u32::try_from(k_log_const).ok()?.min(k_phys_u32)
    } else {
        k_phys_u32
    };
    let min_k_per_split = 4u32.saturating_mul(quant_block_elems).max(1);
    let max_sk_k = k_logical_u32 / min_k_per_split;
    if max_sk_k < 2 {
        return None;
    }

    let physics = &options.physics;
    let base_ctas = (base_x as u64).saturating_mul(base_y as u64);
    let sg = mrw.subgroup_size.max(1);
    let warps_per_cta = (block[0] / sg).max(1);
    let align = target.reg_alloc_granularity.max(1);
    let aligned_regs = budget.regs_per_thread.div_ceil(align) * align;
    let c_reg = if aligned_regs > 0 {
        target.max_regs_per_sm / aligned_regs.saturating_mul(block[0]).max(1)
    } else {
        target.max_ctas_per_sm
    };
    let c_smem = if budget.smem_bytes > 0 {
        target.max_smem_bytes_per_sm / budget.smem_bytes
    } else {
        target.max_ctas_per_sm
    };
    let c_warp = physics.max_warps_per_sm.max(1) / warps_per_cta;
    let ctas_per_sm = c_reg
        .min(c_smem)
        .min(c_warp)
        .min(target.max_ctas_per_sm)
        .max(1);
    let sm_capacity = u64::from(physics.num_sms.max(1)).saturating_mul(u64::from(ctas_per_sm));
    if base_ctas >= sm_capacity {
        return None;
    }

    let b_req_total = (physics.stream_bw_gb_s * physics.mem_latency_ns).max(1.0);
    let bytes_per_lane = physics.max_load_vector_bytes.clamp(4, 16);
    let bytes_per_cta_flight =
        f64::from(warps_per_cta) * f64::from(sg) * f64::from(bytes_per_lane);
    let eta_mlp = |active_ctas: u64| -> f64 {
        let active = active_ctas.min(sm_capacity) as f64;
        ((active * bytes_per_cta_flight) / b_req_total)
            .min(1.0)
            .max(1e-3)
    };

    let weight_bytes_phys = estimate_tensor_bytes(w_decl, caps.batch_m, None);
    if weight_bytes_phys == 0 {
        return None;
    }
    let weight_bytes = if k_logical_u32 < k_phys_u32 {
        ((u128::from(weight_bytes_phys) * u128::from(k_logical_u32))
            .div_ceil(u128::from(k_phys_u32.max(1)))) as u64
    } else {
        weight_bytes_phys
    };
    let stream_bytes_per_us = physics.stream_bw_gb_s.max(1.0) * 1_000.0;
    let l2_bytes_per_us = physics
        .l2_bw_gb_s
        .max(physics.stream_bw_gb_s)
        .max(1.0)
        * 1_000.0;
    let t_stream_us = (weight_bytes as f64) / stream_bytes_per_us;

    // P4: Exact wave-quantized Split-K timing model (zero heuristics).
    // For `total_ctas = base_ctas * sk` running on `sm_capacity = num_sms * ctas_per_sm`
    // resident CTA slots: each discrete wave of `active_w` concurrent CTAs transfers
    // `active_w / total_ctas` of weight bytes at effective bandwidth
    // `stream_bw * min(eta_mlp(active_w), min(active_w / num_sms, 1.0))`.
    // - Saturated `base_ctas >= num_sms` with `eta_mlp(base_ctas) >= 1.0` already runs at
    //   1.0 × `t_stream_us`, so `sk >= 2` is strictly slower due to launch + merge + order cost.
    // - `160` CTAs on 170 SMs (`ctas_per_sm = 1`, 1 wave) vs `320` CTAs (2 waves: 170 + 150)
    //   has identical wave time (`1.0625 * t_stream_us`), so `sk = 2` is rejected automatically.
    // - Underfilled `base_ctas` (`eta_mlp < 1.0` or `base_ctas < num_sms`) splits cleanly
    //   without overshooting into an unnecessary partial wave.
    let num_sms_f = f64::from(physics.num_sms.max(1));
    let t_waves_us = |total_ctas: u64| -> f64 {
        let tot = total_ctas.max(1) as f64;
        let cap = sm_capacity.max(1);
        let full_waves = total_ctas / cap;
        let tail_ctas = total_ctas % cap;
        let wave_time = |active_w: u64| -> f64 {
            let active_f = active_w.max(1) as f64;
            let sm_util = (active_f / num_sms_f).min(1.0);
            let eta_eff = eta_mlp(active_w).min(sm_util).max(1e-3);
            (active_f / tot) * t_stream_us / eta_eff
        };
        let mut t = (full_waves as f64) * wave_time(cap);
        if tail_ctas > 0 {
            t += wave_time(tail_ctas);
        }
        t
    };
    let t_1stage = t_waves_us(base_ctas);

    let max_grid_z = target.max_grid_dim(caps.backend)[2].max(1);
    let max_sk_sm = u32::try_from(sm_capacity.div_ceil(base_ctas.max(1))).unwrap_or(u32::MAX);
    let max_sk = max_sk_k.min(max_sk_sm).min(max_grid_z);
    if max_sk < 2 {
        return None;
    }

    let m_eff = u64::from(caps.batch_m.max(1));
    let fp32_ops_per_us = physics.vec_fp32_tflops.max(1e-3) * 1_000_000.0;
    let mut best_sk: Option<(u32, f64)> = None;
    for sk in 2..=max_sk {
        let total_ctas = base_ctas.saturating_mul(u64::from(sk));
        let partial_elems = m_eff
            .saturating_mul(n_const as u64)
            .saturating_mul(u64::from(sk));
        let partial_bytes = partial_elems.saturating_mul(4);
        let merge_traffic_us = (2.0 * partial_bytes as f64) / l2_bytes_per_us;
        let merge_order_us = (partial_elems as f64) / fp32_ops_per_us;
        let t_total = t_waves_us(total_ctas)
            + physics.launch_overhead_us.max(0.0)
            + merge_traffic_us
            + merge_order_us;
        if t_total < t_1stage && best_sk.is_none_or(|(_, best_t)| t_total < best_t) {
            best_sk = Some((sk, t_total));
        }
    }
    let (split_k, _) = best_sk?;
    let outer_extent = SymExpr::Mul(
        Box::new(mrw.logical_m.clone()),
        Box::new(mrw.logical_n.clone()),
    )
    .simplify();

    Some(DecodeContractSplitKPlan {
        contract_node_idx,
        split_k,
        grid_x: grid_x.clone(),
        grid_y: grid_y.clone(),
        outer_extent,
    })
}

fn detect_wide_partitioned_reduce_split(
    program: &LoopProgram,
    stages: &[ExtractedStage],
    launch: &FusedLaunch,
    grid: &DispatchGrid,
    block: [u32; 3],
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    target: &TargetContext,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<WidePartitionedReduceSplitPlan> {
    if options.effective_admit(program.admit) != AdmitContract::Standard
        || matches!(caps.backend, BackendTarget::Cpu { .. })
        || block[0] <= 1
        || launch.graph.nodes.is_empty()
    {
        return None;
    }
    // Locate the unique `PartitionedReduce` node in the launch; all other nodes
    // in the launch (if any) must be loop-free scalar preambles/epilogues (never
    // another `PartitionedReduce`, `Contract`, or looped stage like `rms_norm`'s
    // fused `for k in 0..D` normalization loop).
    let mut red_idx = None;
    for (idx, n) in launch.graph.nodes.iter().enumerate() {
        match &n.kind {
            ScheduledNodeKind::PartitionedReduce { .. } => {
                if red_idx.is_some() {
                    return None;
                }
                red_idx = Some(idx);
            }
            ScheduledNodeKind::Contract { .. } => return None,
            _ => {}
        }
    }
    let red_idx = red_idx?;
    let red_stage = launch.stage_indices.get(red_idx).and_then(|&i| stages.get(i))?;
    let red_read_storages: HashSet<seismic_loop_ir::StorageId> = red_stage
        .reads_tensors
        .iter()
        .filter_map(|tid| tensor_map.get(tid).map(|d| d.view.storage))
        .collect();
    let mut smap = HashMap::new();
    index_program_stmts(&program.body, &mut smap);
    // Stage 1 (`Partial`) initializes its accumulator to the monoid identity and
    // evaluates ONLY the reduction loop's bounds, `body`, and `next_expr`; carry
    // `init_expr` is evaluated in Stage 2 (`Merge`) AFTER preamble stages run.
    let partial_reads_vals: HashSet<ValId> = {
        let mut used = HashSet::new();
        if let ScheduledNodeKind::PartitionedReduce { stmts, .. } =
            &red_stage.fusion_stage.node.kind
        {
            let mut nested = HashSet::new();
            for sid in stmts {
                if let Some(stmt) = smap.get(sid) {
                    collect_nested_stmt_ids_in_stmt(stmt, &mut nested);
                }
            }
            for sid in stmts {
                if !nested.contains(sid) {
                    if let Some(root_stmt) = smap.get(sid).copied() {
                        super::extract::collect_used_vals_in_for_partial(root_stmt, &mut used);
                    }
                }
            }
        }
        used
    };
    for (idx, &st_idx) in launch.stage_indices.iter().enumerate() {
        if idx != red_idx {
            let Some(st) = stages.get(st_idx) else {
                return None;
            };
            if st.has_inner_loop || st.outer_parallel.len() > red_stage.outer_parallel.len() {
                return None;
            }
            // Stage 1 (`Partial`) executes only the `PartitionedReduce` node
            // before Stage 2 runs preamble/epilogue nodes. Reject splitting if
            // any preamble stage defines an SSA value consumed by `Partial`
            // (body / bounds / next_expr) or writes a tensor (or aliasing
            // storage) consumed by the reduction.
            if idx < red_idx {
                if st
                    .writes_vals
                    .iter()
                    .any(|v| partial_reads_vals.contains(v))
                {
                    return None;
                }
                if st.writes_tensors.iter().any(|wt| {
                    red_stage.reads_tensors.contains(wt)
                        || tensor_map
                            .get(wt)
                            .is_some_and(|d| red_read_storages.contains(&d.view.storage))
                }) {
                    return None;
                }
            }
        }
    }

    let grid_bounds = GridSpecializationBounds::from_program(program, tensor_map, options, caps);
    let sm_capacity = wide_reduce_sm_capacity(target, &options.physics, caps);
    let spec = wide_partitioned_reduce_stage_spec(
        red_stage,
        &smap,
        &grid_bounds,
        &options.physics,
        sm_capacity,
        block[0],
        Some(grid),
    )?;
    if spec.partitions <= 1 {
        return None;
    }

    Some(WidePartitionedReduceSplitPlan {
        reduce_node_idx: red_idx,
        partitions: spec.partitions,
        outer_extent: spec.outer_extent,
        outer_axis: spec.outer_axis,
        state_len: spec.state_len,
    })
}

fn collect_nested_stmt_ids_in_stmt(stmt: &Stmt, out: &mut HashSet<StmtId>) {
    fn walk_block(block: &Block, out: &mut HashSet<StmtId>) {
        for (sid, s) in &block.stmts {
            out.insert(*sid);
            collect_nested_stmt_ids_in_stmt(s, out);
        }
    }
    match stmt {
        Stmt::For { body, .. } => walk_block(body, out),
        Stmt::While {
            cond_block, body, ..
        } => {
            walk_block(cond_block, out);
            walk_block(body, out);
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            walk_block(then_block, out);
            walk_block(else_block, out);
        }
        _ => {}
    }
}

fn block_has_any_store_in_launch(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
        Stmt::For { body, .. } => block_has_any_store_in_launch(body),
        Stmt::While {
            cond_block, body, ..
        } => block_has_any_store_in_launch(cond_block) || block_has_any_store_in_launch(body),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_any_store_in_launch(then_block) || block_has_any_store_in_launch(else_block),
        _ => false,
    })
}

fn detect_online_softmax_split(
    program: &LoopProgram,
    stages: &[ExtractedStage],
    launch: &FusedLaunch,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    num_sms: u32,
) -> Option<DetectedOnlineSoftmaxSplit> {
    if num_sms <= 1 {
        return None;
    }
    let eopo_stages: Vec<&ExtractedStage> = launch
        .stage_indices
        .iter()
        .map(|&idx| &stages[idx])
        .filter(|st| {
            matches!(
                st.fusion_stage.node.kind,
                ScheduledNodeKind::ExactOrderedParallelOut { .. }
            )
        })
        .collect();
    if eopo_stages.len() != 1 || eopo_stages[0].outer_parallel.len() != 2 {
        return None;
    }
    let outer0 = &eopo_stages[0].outer_parallel[0];
    let outer1 = &eopo_stages[0].outer_parallel[1];
    let outer1_body = find_for_body_by_axis(&program.body, outer1.axis)?;
    if outer1_body.stmts.len() < 2 {
        return None;
    }

    let target_ctas = num_sms.saturating_mul(2);
    let split_count = SymExpr::Min(
        Box::new(SymExpr::Const(16)),
        Box::new(SymExpr::CeilDiv(
            Box::new(SymExpr::Const(i64::from(target_ctas))),
            Box::new(SymExpr::Mul(
                Box::new(outer0.extent.clone()),
                Box::new(outer1.extent.clone()),
            )),
        )),
    )
    .simplify();
    if matches!(split_count, SymExpr::Const(c) if c <= 1) {
        return None;
    }

    // Locate the first statement containing an online-softmax token reduction loop.
    let mut found_split = None;
    for (idx, (_, stmt)) in outer1_body.stmts.iter().enumerate() {
        if let Some((token_ax, m_tid, l_tid, acc_tid, g_ext, w_ext, g_end, w_end, exp_base)) =
            find_split_token_loop_in_stmt(stmt, tensor_map)
        {
            found_split = Some((
                idx, token_ax, m_tid, l_tid, acc_tid, g_ext, w_ext, g_end, w_end, exp_base,
            ));
            break;
        }
    }
    let (
        split_idx,
        split_token_axis,
        m_tensor,
        l_tensor,
        acc_tensor,
        g_extent,
        w_extent,
        absorb_g_end,
        absorb_w_end,
        exp_base,
    ) = found_split?;

    // Structurally verify all 3 accumulators (m, l, acc) are initialized to
    // neutral monoid identities (-inf, 0.0, 0.0) before the split token loop.
    if !verify_neutral_state_init(
        &outer1_body.stmts[..split_idx],
        m_tensor,
        l_tensor,
        acc_tensor,
        &g_extent,
        &w_extent,
        &absorb_g_end,
        &absorb_w_end,
    ) {
        return None;
    }

    let state_set: HashSet<TensorId> = [m_tensor, l_tensor, acc_tensor].into_iter().collect();

    // Every statement inside `outer1_body.stmts[split_idx]` that writes `{m, l, acc}`
    // outside `split_token_axis` would otherwise execute once per split CTA in `Partial`,
    // either multiplying its contribution by `S` or poisoning empty/`-inf`-only splits with
    // `NaN` when `len < S`. Classify and govern all such outer state writes; fail closed on
    // any unrecognized write.
    let (neg_inf_nan_finalizer_stmts, split0_only_stmts) = classify_outer_split_state_writes(
        outer1_body.stmts[split_idx].0,
        &outer1_body.stmts[split_idx].1,
        split_token_axis,
        m_tensor,
        l_tensor,
        acc_tensor,
        &g_extent,
        &w_extent,
        &state_set,
    )?;

    // Every post-token suffix statement executes ONLY in the `Merge` kernel after
    // merging all `S` splits (never inside `Partial` split 0).
    let epilogue_idx = split_idx + 1;
    if epilogue_idx >= outer1_body.stmts.len() {
        return None;
    }

    // Soundness checks across the cut at `epilogue_idx`.
    let mut pre_writes = HashSet::new();
    let mut pre_defs = HashSet::new();
    let mut pre_reads_t = HashSet::new();
    let mut pre_reads_v = HashSet::new();
    for (_, s) in &outer1_body.stmts[..epilogue_idx] {
        collect_stmt_io(
            s,
            &mut pre_reads_t,
            &mut pre_writes,
            &mut pre_defs,
            &mut pre_reads_v,
        );
    }
    if pre_writes
        .iter()
        .any(|t| tensor_map.get(t).is_none_or(|d| d.role != TensorRole::Scratch))
    {
        return None;
    }

    let mut split_reads_t = HashSet::new();
    let mut split_writes_t = HashSet::new();
    let mut split_defs_v = HashSet::new();
    let mut split_reads_v = HashSet::new();
    collect_stmt_io(
        &outer1_body.stmts[split_idx].1,
        &mut split_reads_t,
        &mut split_writes_t,
        &mut split_defs_v,
        &mut split_reads_v,
    );

    let mut epi_reads_t = HashSet::new();
    let mut epi_writes_t = HashSet::new();
    let mut epi_defs_v = HashSet::new();
    let mut epi_reads_v = HashSet::new();
    for (_, s) in &outer1_body.stmts[epilogue_idx..] {
        collect_stmt_io(
            s,
            &mut epi_reads_t,
            &mut epi_writes_t,
            &mut epi_defs_v,
            &mut epi_reads_v,
        );
    }
    // No SSA value defined in the partial half may escape into the epilogue.
    if epi_reads_v.iter().any(|v| pre_defs.contains(v)) {
        return None;
    }
    // Every scratch tensor crossing from partial -> epilogue must either be one of
    // the merged accumulators `{m, l, acc}`, or a pre-token read-only scratch buffer
    // (written strictly before `split_idx`, never mutated inside `split_idx`).
    for tid in pre_writes.intersection(&epi_reads_t) {
        if !state_set.contains(tid) && split_writes_t.contains(tid) {
            return None;
        }
    }

    let partial_stmts: Vec<StmtId> = outer1_body.stmts[..epilogue_idx]
        .iter()
        .map(|(sid, _)| *sid)
        .collect();
    let epilogue_stmts: Vec<StmtId> = outer1_body.stmts[epilogue_idx..]
        .iter()
        .map(|(sid, _)| *sid)
        .collect();

    Some(DetectedOnlineSoftmaxSplit {
        exp_base,
        split_count,
        outer0_extent: outer0.extent.clone(),
        outer1_extent: outer1.extent.clone(),
        split_token_axis,
        partial_stmts,
        epilogue_stmts,
        m_tensor,
        l_tensor,
        acc_tensor,
        g_extent,
        w_extent,
        neg_inf_nan_finalizer_stmts,
        split0_only_stmts,
    })
}

/// Returns `true` iff `stmt` is the exact all-`-inf` NaN finalizer emitted by
/// `opt_online_softmax_fusion`:
/// `for head in 0..G: let m_val = m[head]; if m_val == -inf { l[head] = NaN; for col in 0..W: acc[head, col] = NaN; }`.
fn is_neg_inf_nan_finalizer_stmt(
    stmt: &Stmt,
    m_tensor: TensorId,
    l_tensor: TensorId,
    acc_tensor: TensorId,
    g_extent: &SymExpr,
    w_extent: &SymExpr,
) -> bool {
    let Stmt::For {
        axis: head_ax,
        start,
        end,
        step,
        carries,
        body,
        ..
    } = stmt
    else {
        return false;
    };
    if !matches!(start, SymExpr::Const(0))
        || !matches!(step, SymExpr::Const(1))
        || !carries.is_empty()
        || end != g_extent
        || body.stmts.len() != 3
    {
        return false;
    }
    let (_, Stmt::Load {
        dst: m_val,
        tensor: load_t,
        indices: load_idx,
        dtype: DType::F32,
        ..
    }) = &body.stmts[0]
    else {
        return false;
    };
    if *load_t != m_tensor || load_idx.as_slice() != [PureExpr::Axis(*head_ax)] {
        return false;
    }
    let (_, Stmt::Let {
        dst: cmp_val,
        expr:
            PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::Eq,
                lhs,
                rhs,
                ..
            },
        ..
    }) = &body.stmts[1]
    else {
        return false;
    };
    let is_neg_inf_const = |e: &PureExpr| {
        matches!(e, PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits)) if f32::from_bits(*bits) == f32::NEG_INFINITY)
    };
    let cmp_matches = (matches!(lhs.as_ref(), PureExpr::Val(v) if v == m_val)
        && is_neg_inf_const(rhs))
        || (matches!(rhs.as_ref(), PureExpr::Val(v) if v == m_val) && is_neg_inf_const(lhs));
    if !cmp_matches {
        return false;
    }
    let (_, Stmt::If {
        cond,
        then_block,
        else_block,
        ..
    }) = &body.stmts[2]
    else {
        return false;
    };
    if *cond != PureExpr::Val(*cmp_val) || !else_block.stmts.is_empty() || then_block.stmts.len() != 2
    {
        return false;
    }
    let is_nan_const = |e: &PureExpr| {
        matches!(e, PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits)) if f32::from_bits(*bits).is_nan())
    };
    let (_, Stmt::Store {
        tensor: l_st_t,
        indices: l_st_idx,
        value: l_st_val,
        ..
    }) = &then_block.stmts[0]
    else {
        return false;
    };
    if *l_st_t != l_tensor || l_st_idx.as_slice() != [PureExpr::Axis(*head_ax)] || !is_nan_const(l_st_val) {
        return false;
    }
    let (_, Stmt::For {
        axis: col_ax,
        start: w_start,
        end: w_end,
        step: w_step,
        carries: w_carries,
        body: w_body,
        ..
    }) = &then_block.stmts[1]
    else {
        return false;
    };
    if !matches!(w_start, SymExpr::Const(0))
        || !matches!(w_step, SymExpr::Const(1))
        || !w_carries.is_empty()
        || w_end != w_extent
        || w_body.stmts.len() != 1
    {
        return false;
    }
    matches!(
        &w_body.stmts[0].1,
        Stmt::Store {
            tensor,
            indices,
            value,
            ..
        } if *tensor == acc_tensor
            && indices.as_slice() == [PureExpr::Axis(*head_ax), PureExpr::Axis(*col_ax)]
            && is_nan_const(value)
    )
}

/// Walks the split statement outside `split_token_axis` and classifies every statement
/// that mutates `{m_tensor, l_tensor, acc_tensor}` into either:
/// - `neg_inf_nan_finalizer_stmts`: all-`-inf` NaN finalizers (rewritten to split-0 sentinel), or
/// - `split0_only_stmts`: mutually exclusive fallback branches (guarded by `ctaid_z == 0`).
/// Fails closed (`None`) if any unrecognized write to `{m, l, acc}` exists outside `split_token_axis`.
#[allow(clippy::too_many_arguments)]
fn classify_outer_split_state_writes(
    root_sid: StmtId,
    root_stmt: &Stmt,
    split_token_axis: AxisId,
    m_tensor: TensorId,
    l_tensor: TensorId,
    acc_tensor: TensorId,
    g_extent: &SymExpr,
    w_extent: &SymExpr,
    state_set: &HashSet<TensorId>,
) -> Option<(Vec<StmtId>, Vec<StmtId>)> {
    fn block_contains_axis(block: &Block, target: AxisId) -> bool {
        block.stmts.iter().any(|(_, s)| stmt_contains_axis(s, target))
    }
    fn stmt_contains_axis(stmt: &Stmt, target: AxisId) -> bool {
        match stmt {
            Stmt::For { axis, body, .. } => *axis == target || block_contains_axis(body, target),
            Stmt::While { body, .. } => block_contains_axis(body, target),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => block_contains_axis(then_block, target) || block_contains_axis(else_block, target),
            _ => false,
        }
    }
    fn stmt_writes_state(stmt: &Stmt, state_set: &HashSet<TensorId>) -> bool {
        match stmt {
            Stmt::Store { tensor, .. } | Stmt::Atomic { tensor, .. } => state_set.contains(tensor),
            Stmt::Repack { dst, .. } => state_set.contains(dst),
            Stmt::For { body, .. } | Stmt::While { body, .. } => {
                body.stmts.iter().any(|(_, s)| stmt_writes_state(s, state_set))
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block.stmts.iter().any(|(_, s)| stmt_writes_state(s, state_set))
                    || else_block.stmts.iter().any(|(_, s)| stmt_writes_state(s, state_set))
            }
            _ => false,
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn walk_stmt(
        sid: StmtId,
        stmt: &Stmt,
        split_token_axis: AxisId,
        m_tensor: TensorId,
        l_tensor: TensorId,
        acc_tensor: TensorId,
        g_extent: &SymExpr,
        w_extent: &SymExpr,
        state_set: &HashSet<TensorId>,
        neg_inf_out: &mut Vec<StmtId>,
        split0_out: &mut Vec<StmtId>,
    ) -> bool {
        match stmt {
            Stmt::For { axis, body, .. } => {
                if *axis == split_token_axis {
                    return true;
                }
                if is_neg_inf_nan_finalizer_stmt(
                    stmt, m_tensor, l_tensor, acc_tensor, g_extent, w_extent,
                ) {
                    neg_inf_out.push(sid);
                    return true;
                }
                for (csid, cs) in &body.stmts {
                    if !walk_stmt(
                        *csid,
                        cs,
                        split_token_axis,
                        m_tensor,
                        l_tensor,
                        acc_tensor,
                        g_extent,
                        w_extent,
                        state_set,
                        neg_inf_out,
                        split0_out,
                    ) {
                        return false;
                    }
                }
                true
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let then_has = block_contains_axis(then_block, split_token_axis);
                let else_has = block_contains_axis(else_block, split_token_axis);
                if then_has && !else_has {
                    for (csid, cs) in &then_block.stmts {
                        if !walk_stmt(
                            *csid,
                            cs,
                            split_token_axis,
                            m_tensor,
                            l_tensor,
                            acc_tensor,
                            g_extent,
                            w_extent,
                            state_set,
                            neg_inf_out,
                            split0_out,
                        ) {
                            return false;
                        }
                    }
                    for (csid, cs) in &else_block.stmts {
                        if stmt_writes_state(cs, state_set) {
                            split0_out.push(*csid);
                        }
                    }
                    true
                } else if else_has && !then_has {
                    for (csid, cs) in &else_block.stmts {
                        if !walk_stmt(
                            *csid,
                            cs,
                            split_token_axis,
                            m_tensor,
                            l_tensor,
                            acc_tensor,
                            g_extent,
                            w_extent,
                            state_set,
                            neg_inf_out,
                            split0_out,
                        ) {
                            return false;
                        }
                    }
                    for (csid, cs) in &then_block.stmts {
                        if stmt_writes_state(cs, state_set) {
                            split0_out.push(*csid);
                        }
                    }
                    true
                } else {
                    for (csid, cs) in then_block.stmts.iter().chain(else_block.stmts.iter()) {
                        if !walk_stmt(
                            *csid,
                            cs,
                            split_token_axis,
                            m_tensor,
                            l_tensor,
                            acc_tensor,
                            g_extent,
                            w_extent,
                            state_set,
                            neg_inf_out,
                            split0_out,
                        ) {
                            return false;
                        }
                    }
                    true
                }
            }
            Stmt::While { body, .. } => {
                for (csid, cs) in &body.stmts {
                    if !walk_stmt(
                        *csid,
                        cs,
                        split_token_axis,
                        m_tensor,
                        l_tensor,
                        acc_tensor,
                        g_extent,
                        w_extent,
                        state_set,
                        neg_inf_out,
                        split0_out,
                    ) {
                        return false;
                    }
                }
                true
            }
            Stmt::Store { tensor, .. } | Stmt::Atomic { tensor, .. } => !state_set.contains(tensor),
            Stmt::Repack { dst, .. } => !state_set.contains(dst),
            _ => true,
        }
    }

    let mut neg_inf_out = Vec::new();
    let mut split0_out = Vec::new();
    if walk_stmt(
        root_sid,
        root_stmt,
        split_token_axis,
        m_tensor,
        l_tensor,
        acc_tensor,
        g_extent,
        w_extent,
        state_set,
        &mut neg_inf_out,
        &mut split0_out,
    ) {
        Some((neg_inf_out, split0_out))
    } else {
        None
    }
}

/// Derive the structural [`ContractionFormatGeometry`] of a quantized contraction
/// launch directly from its driving [`OperandFormat`] / [`BlockPlaneLayout`].
fn contraction_format_geometry_from_launch(
    stages: &[ExtractedStage],
    stage_indices: &[usize],
) -> ContractionFormatGeometry {
    let driving = stage_indices.iter().find_map(|&idx| {
        if let ScheduledNodeKind::Contract { recipes, .. } = &stages[idx].fusion_stage.node.kind {
            recipes
                .iter()
                .find(|(_, r)| !matches!(r.format().kind(), RepresentationKind::Dense(_)))
                .map(|(_, r)| r.format())
        } else {
            None
        }
    });
    let Some(fmt) = driving else {
        let dense_elem_bytes = stage_indices
            .iter()
            .find_map(|&idx| {
                if let ScheduledNodeKind::Contract { recipes, .. } =
                    &stages[idx].fusion_stage.node.kind
                {
                    recipes.iter().find_map(|(_, r)| match r.format().kind() {
                        RepresentationKind::Dense(dt) => Some(dt.bytes() as u32),
                        _ => None,
                    })
                } else {
                    None
                }
            })
            .unwrap_or(2);
        return ContractionFormatGeometry {
            words_per_subblock: 4,
            num_code_planes: 1,
            has_bias: false,
            proven_align_bytes: 16,
            weight_bytes_per_subblock: 32u32.saturating_mul(dense_elem_bytes).max(1),
            x_bytes_per_subblock: 128,
        };
    };
    let Some(planes) = fmt.planes() else {
        return ContractionFormatGeometry::default();
    };
    let group_elems = u32::from(planes.group_elems).max(1);
    let low_bits_bytes = group_elems
        .saturating_mul(u32::from(planes.low_bits_width))
        .div_ceil(8);
    let words_per_subblock = low_bits_bytes.div_ceil(4).max(1);
    let num_code_planes = if planes.high_bits_offset.is_some() && planes.high_bits_width > 0 {
        2
    } else {
        1
    };
    let has_bias = planes.min_offset.is_some();
    let bytes_per_block = fmt.bytes_per_block();
    let proven_align_bytes = if planes.is_16b_aligned_block(bytes_per_block) {
        16
    } else if planes.low_bits_offset % 8 == 0 && bytes_per_block % 8 == 0 {
        8
    } else {
        4
    };
    let elems_per_block = fmt.elems_per_block().max(1);
    let num_groups = elems_per_block.div_ceil(group_elems).max(1);
    let weight_bytes_per_subblock = bytes_per_block.div_ceil(num_groups).max(1);
    let x_bytes_per_subblock = group_elems.saturating_mul(4);
    ContractionFormatGeometry {
        words_per_subblock,
        num_code_planes,
        has_bias,
        proven_align_bytes,
        weight_bytes_per_subblock,
        x_bytes_per_subblock,
    }
}

/// Derive the worst-case structural [`CpuContractionFormatProfile`] across all
/// quantized contractions in a CPU launch.
fn cpu_contraction_format_profile_from_launch(
    stages: &[ExtractedStage],
    stage_indices: &[usize],
) -> CpuContractionFormatProfile {
    let mut profile: Option<CpuContractionFormatProfile> = None;
    for &idx in stage_indices {
        if let ScheduledNodeKind::Contract { recipes, .. } = &stages[idx].fusion_stage.node.kind {
            for (_, r) in recipes {
                if !matches!(r.format().kind(), RepresentationKind::Dense(_)) {
                    let p = CpuContractionFormatProfile::from_format(r.format());
                    profile = Some(match profile {
                        Some(acc) => acc.worst_case(p),
                        None => p,
                    });
                }
            }
        }
    }
    profile.unwrap_or_else(CpuContractionFormatProfile::dense)
}

/// Choose the batch (`M`) register-blocking factor `tile_m` for a CPU
/// `WarpRowLayout::LanePerRow` contraction using the single-authority
/// [`CpuVectorRegBudget`] (`acc_regs(tile_m) + decode_scratch + act_stream + consts <= phys_regs - 2`):
/// - `1` for decode (`batch_m <= 1` or static `m_expr <= 1`).
/// - Largest register-blocking factor in `[8, 6, 4, 2, 1]` up to `budget.max_tile_m`
///   capped at `batch_m` (and static `m_expr` when known).
fn solve_cpu_lane_per_row_tile_m(
    batch_m: u32,
    m_expr: &SymExpr,
    contract_count: u32,
    rows_per_lane: u32,
    backend: BackendTarget,
    profile: CpuContractionFormatProfile,
) -> u32 {
    if batch_m <= 1
        || matches!(m_expr, SymExpr::Const(v) if *v <= 1)
        || matches!(m_expr, SymExpr::CeilDiv(..))
    {
        return 1;
    }
    let reg_cap_m = CpuVectorRegBudget::for_target(backend, profile)
        .solve_tile_m(contract_count, rows_per_lane)
        .tile_m_or_min();
    let mut limit = reg_cap_m.min(batch_m);
    if let SymExpr::Const(c) = m_expr {
        if *c > 1 {
            let static_cap = u32::try_from(*c).unwrap_or(8).min(8);
            limit = limit.min(static_cap);
        }
    }
    if limit >= 8 {
        8
    } else if limit >= 6 {
        6
    } else if limit >= 4 {
        4
    } else if limit >= 2 {
        2
    } else {
        1
    }
}

/// Analytically solve the batch-row tile size `tile_m` for a 2D register-tiled
/// [`MultiRowWarpMapping`] contraction from register budget and batch size:
/// - `1` when `batch_m <= 1` or `m_expr` is statically `1` (zero decode overhead).
/// - Largest power-of-2 in `[1, 8]` whose `contract_count * rows_per_warp * tile_m`
///   accumulators + per-row activation registers fit below the target register knee
///   without spilling, capped at `batch_m` (and static `m_expr` when known).
pub(super) fn solve_mrw_tile_m(
    batch_m: u32,
    m_expr: &SymExpr,
    rows_per_warp: u32,
    contract_count: u32,
    target: &TargetContext,
    _physics: &crate::TargetPhysics,
) -> u32 {
    if batch_m <= 1
        || matches!(m_expr, SymExpr::Const(v) if *v <= 1)
        || matches!(m_expr, SymExpr::CeilDiv(..))
    {
        return 1;
    }
    let sg = target.supported_subgroup_sizes[0].max(1);
    let gran = target.reg_alloc_granularity.max(1);
    let align_regs = |r: u32| r.div_ceil(gran) * gran;
    // Exact per-batch-row live register footprint: persistent accumulators
    // (`contract_count * rows_per_warp`) + subblock dot accumulators
    // (`contract_count * rows_per_warp`) + per-row activation pointer/bias.
    let per_m_regs = contract_count
        .max(1)
        .saturating_mul(rows_per_warp.max(1))
        .saturating_mul(2)
        .saturating_add(4);
    let fixed_regs = 20u32.saturating_add(contract_count.saturating_mul(8));
    let mut max_m = batch_m;
    if let SymExpr::Const(c) = m_expr {
        if *c > 1 {
            let static_cap = u32::try_from(*c).unwrap_or(batch_m).next_power_of_two();
            max_m = max_m.min(static_cap);
        }
    }
    // Largest power-of-2 `tile_m <= max_m` whose aligned register count fits
    // `target.max_regs_per_thread` and sustains at least 1 resident warp in
    // `target.max_regs_per_sm`.
    let mut best_tm = 1u32;
    let mut tm = 2u32;
    while tm <= max_m {
        let est_regs = align_regs(fixed_regs.saturating_add(tm.saturating_mul(per_m_regs)));
        if est_regs <= target.max_regs_per_thread
            && est_regs.saturating_mul(sg) <= target.max_regs_per_sm
        {
            best_tm = tm;
        } else {
            break;
        }
        match tm.checked_mul(2) {
            Some(next) => tm = next,
            None => break,
        }
    }
    best_tm
}

fn contract_recipes_support_cpu_rows8_mrw(
    recipes: &[(TensorId, seismic_operand::ExecutableOperandRecipe)],
) -> bool {
    recipes
        .iter()
        .find(|(_, r)| !matches!(r.format().kind(), RepresentationKind::Dense(_)))
        .is_some_and(|(_, r)| {
            let Some(planes) = r.format().planes() else {
                return false;
            };
            let group_elems = u32::from(planes.group_elems);
            matches!(
                r.format().kind(),
                RepresentationKind::PackedRows(rl)
                    if rl.layout == Layout::Rows8
                        && group_elems <= 32
                        && rl.planes.iter().any(|p| matches!(
                            p.content,
                            seismic_lang::registry::RowPlaneContent::Codes { .. }
                        ))
                        && rl.planes.iter().all(|p| match p.content {
                            seismic_lang::registry::RowPlaneContent::Codes { bits, .. } => {
                                matches!(bits, 1 | 2 | 4 | 8)
                                    && (group_elems * bits).is_multiple_of(32)
                            }
                            _ => true,
                        })
            )
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MrwEligibility {
    Ineligible,
    CpuRows8,
    StandardWarp,
}

/// Single-owner MRW eligibility predicate shared directly by fusion
/// (`DriverLoweringCompat::stage_mrw_feasible`) and launch candidate generation
/// (`select_launch_participant_map`).
///
/// Checks the exact same recipe, subgroup/block geometry, CPU 4-lane `Rows8`-only
/// restriction, non-trivial `N`, and Y/Z grid-bound requirements.
#[allow(clippy::too_many_arguments)]
fn evaluate_mrw_eligibility(
    stages: &[ExtractedStage],
    stage_indices: &[usize],
    target: &TargetContext,
    caps: TargetCapabilities,
    max_grid_dim: [u32; 3],
    grid_bounds: &GridSpecializationBounds,
    block_x: Option<u32>,
    has_intra_cta_local_scratch: bool,
) -> MrwEligibility {
    let subgroup = preferred_subgroup_size(target)
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    if subgroup < 4 || !subgroup.is_power_of_two() {
        return MrwEligibility::Ineligible;
    }
    match block_x {
        Some(bx) if bx < subgroup || !bx.is_multiple_of(subgroup) => {
            return MrwEligibility::Ineligible;
        }
        None if target.max_threads_per_cta < subgroup => {
            return MrwEligibility::Ineligible;
        }
        _ => {}
    }

    let mut contract_count = 0usize;
    let mut rep_contract: Option<&ExtractedStage> = None;
    for &idx in stage_indices {
        let st = &stages[idx];
        if matches!(st.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. }) {
            contract_count += 1;
            if rep_contract.is_none() {
                rep_contract = Some(st);
            }
        }
    }
    let Some(rep) = rep_contract else {
        return MrwEligibility::Ineligible;
    };
    if !launch_supports_multi_row_warp_tile(stages, stage_indices) {
        return MrwEligibility::Ineligible;
    }
    let rank = rep.outer_parallel.len();
    if rank < 2 {
        return MrwEligibility::Ineligible;
    }
    let m_expr = &rep.outer_parallel[rank - 2].extent;
    let z_expr = linearize_parallel_axes(&rep.outer_parallel[..rank - 2]).simplify();
    for &idx in stage_indices {
        let st = &stages[idx];
        if matches!(st.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. }) {
            let r = st.outer_parallel.len();
            if r < 2 {
                return MrwEligibility::Ineligible;
            }
            let n_i = &st.outer_parallel[r - 1].extent;
            if matches!(n_i.simplify(), SymExpr::Const(v) if v <= 1)
                || matches!(n_i, SymExpr::CeilDiv(..))
            {
                return MrwEligibility::Ineligible;
            }
        }
    }

    let is_cpu_rows8 = matches!(caps.backend, BackendTarget::Cpu { .. })
        && !has_intra_cta_local_scratch
        && subgroup >= 4
        && stage_indices.iter().all(|&idx| {
            match &stages[idx].fusion_stage.node.kind {
                ScheduledNodeKind::Contract { recipes, .. } => {
                    contract_recipes_support_cpu_rows8_mrw(recipes)
                }
                _ => true,
            }
        });

    if !is_cpu_rows8 && subgroup < 8 {
        return MrwEligibility::Ineligible;
    }

    if !grid_bounds.dim_proven_within_limit(&z_expr, 1, max_grid_dim[2]) {
        return MrwEligibility::Ineligible;
    }
    if is_cpu_rows8 {
        let cpu_fmt_profile = cpu_contraction_format_profile_from_launch(stages, stage_indices);
        let tile_m = solve_cpu_lane_per_row_tile_m(
            caps.batch_m,
            m_expr,
            contract_count as u32,
            1,
            caps.backend,
            cpu_fmt_profile,
        );
        if !grid_bounds.dim_proven_within_limit(m_expr, tile_m, max_grid_dim[1]) {
            return MrwEligibility::Ineligible;
        }
        MrwEligibility::CpuRows8
    } else {
        // Standard warp MRW can tile M up to 8 when batch_m > 1 (1 when batch_m <= 1),
        // and unbounded batch row extents (`129..u64::MAX`) linearize `(n_tiles, m_tiles)`
        // onto `grid.x` when `grid_z_ok`.
        let max_tile_m = if caps.batch_m > 1 { 8 } else { 1 };
        if !grid_bounds.dim_proven_within_limit(m_expr, max_tile_m, max_grid_dim[1])
            && !grid_bounds.is_batch_row_extent(m_expr)
        {
            return MrwEligibility::Ineligible;
        }
        MrwEligibility::StandardWarp
    }
}

pub(crate) fn contract_recipes_support_mrw(
    recipes: &[(TensorId, seismic_operand::ExecutableOperandRecipe)],
) -> bool {
    let quantized_driving = recipes
        .iter()
        .find(|(_, r)| !matches!(r.format().kind(), RepresentationKind::Dense(_)));
    if let Some((_, driving)) = quantized_driving {
        driving.format().planes().is_some()
            && !(matches!(driving.view(), OperandView::DirectNative(_)) && driving.mma().is_some())
    } else {
        !recipes.is_empty()
            && recipes.iter().all(|(_, r)| {
                r.mma().is_none()
                    && matches!(
                        r.format().kind(),
                        RepresentationKind::Dense(
                            seismic_lang::types::DType::BF16
                                | seismic_lang::types::DType::F16
                                | seismic_lang::types::DType::F32
                        )
                    )
            })
    }
}

fn launch_supports_multi_row_warp_tile(stages: &[ExtractedStage], stage_indices: &[usize]) -> bool {
    let mut contract_read_tensors: HashSet<TensorId> = HashSet::new();
    let mut contract_read_vals: HashSet<ValId> = HashSet::new();
    let mut contract_rank: Option<usize> = None;
    for &idx in stage_indices {
        let st = &stages[idx];
        if let ScheduledNodeKind::Contract { recipes, .. } = &st.fusion_stage.node.kind {
            if st.outer_parallel.len() < 2 {
                return false;
            }
            if let Some(prev) = contract_rank {
                if prev != st.outer_parallel.len() {
                    return false;
                }
            } else {
                contract_rank = Some(st.outer_parallel.len());
            }
            if !contract_recipes_support_mrw(recipes) {
                return false;
            }
            contract_read_tensors.extend(st.reads_tensors.iter().copied());
            contract_read_vals.extend(st.reads_vals.iter().copied());
        }
    }
    let Some(expected_rank) = contract_rank else {
        return false;
    };
    for &idx in stage_indices {
        let st = &stages[idx];
        if matches!(st.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. }) {
            continue;
        }
        if is_pure_scalar_stage(st) {
            continue;
        }
        // Reject any true dataflow prologue (writes a tensor or SSA value read by any
        // `Contract` in this launch), while allowing independent per-contraction epilogues
        // interleaved between horizontal contractions (e.g. `gate` + `store gate_sum` +
        // `up` + `store up_sum`).
        if st.writes_tensors.iter().any(|t| contract_read_tensors.contains(t))
            || st.writes_vals.iter().any(|v| contract_read_vals.contains(v))
        {
            return false;
        }
        let ok_epilogue = match &st.fusion_stage.node.kind {
            ScheduledNodeKind::ExactOrderedParallelOut {
                parallel_output_axes,
                ..
            } => parallel_output_axes.len() == expected_rank && !st.has_inner_loop,
            ScheduledNodeKind::ControlOrScalar { .. } => st.writes_tensors.is_empty(),
            _ => false,
        };
        if !ok_epilogue {
            return false;
        }
    }
    true
}

fn is_unit_grid(grid: &DispatchGrid) -> bool {
    matches!(
        grid,
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)])
    )
}

fn index_program_stmts<'a>(block: &'a Block, map: &mut HashMap<StmtId, &'a Stmt>) {
    for (sid, stmt) in &block.stmts {
        map.insert(*sid, stmt);
        match stmt {
            Stmt::For { body, .. } => index_program_stmts(body, map),
            Stmt::While {
                cond_block, body, ..
            } => {
                index_program_stmts(cond_block, map);
                index_program_stmts(body, map);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                index_program_stmts(then_block, map);
                index_program_stmts(else_block, map);
            }
            _ => {}
        }
    }
}

/// Returns `Some(pos)` iff every store to and load from `target_tensor` inside `stmts`
/// indexes `target_tensor` at a single consistent index position `pos` with
/// `PureExpr::Axis(axis)` (and never touches `target_tensor` via `Atomic` or
/// `Repack`), proving that distinct threads along `axis` touch disjoint elements
/// at that exact coordinate position.
fn stage_tensor_access_axis_pos(
    stmts: &[StmtId],
    stmt_map: &HashMap<StmtId, &Stmt>,
    target_tensor: TensorId,
    axis: AxisId,
) -> Option<usize> {
    fn walk_stmt(
        stmt: &Stmt,
        target_tensor: TensorId,
        axis: AxisId,
        axis_pos: &mut Option<usize>,
    ) -> bool {
        match stmt {
            Stmt::Store {
                tensor, indices, ..
            }
            | Stmt::Load {
                tensor, indices, ..
            } if *tensor == target_tensor => {
                let Some(pos) = indices
                    .iter()
                    .position(|ix| matches!(ix, PureExpr::Axis(a) if *a == axis))
                else {
                    return false;
                };
                if let Some(prev) = *axis_pos {
                    if prev != pos {
                        return false;
                    }
                } else {
                    *axis_pos = Some(pos);
                }
                true
            }
            Stmt::Atomic { tensor, .. } if *tensor == target_tensor => false,
            Stmt::Repack { src, dst, .. } if *src == target_tensor || *dst == target_tensor => {
                false
            }
            Stmt::For { body, .. } => body
                .stmts
                .iter()
                .all(|(_, s)| walk_stmt(s, target_tensor, axis, axis_pos)),
            Stmt::While {
                cond_block, body, ..
            } => {
                cond_block
                    .stmts
                    .iter()
                    .all(|(_, s)| walk_stmt(s, target_tensor, axis, axis_pos))
                    && body
                        .stmts
                        .iter()
                        .all(|(_, s)| walk_stmt(s, target_tensor, axis, axis_pos))
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block
                    .stmts
                    .iter()
                    .all(|(_, s)| walk_stmt(s, target_tensor, axis, axis_pos))
                    && else_block
                        .stmts
                        .iter()
                        .all(|(_, s)| walk_stmt(s, target_tensor, axis, axis_pos))
            }
            _ => true,
        }
    }

    let mut axis_pos = None;
    for sid in stmts {
        let Some(&stmt) = stmt_map.get(sid) else {
            return None;
        };
        if !walk_stmt(stmt, target_tensor, axis, &mut axis_pos) {
            return None;
        }
    }
    axis_pos
}

/// Returns `true` iff every store to and load from `target_tensor` inside `stmts`
/// indexes `target_tensor` at a single consistent index position with
/// `PureExpr::Axis(axis)` (and never touches `target_tensor` via `Atomic` or
/// `Repack`), proving that distinct threads along `axis` touch disjoint elements.
fn stage_tensor_accesses_disjoint_along_axis(
    stmts: &[StmtId],
    stmt_map: &HashMap<StmtId, &Stmt>,
    target_tensor: TensorId,
    axis: AxisId,
) -> bool {
    stage_tensor_access_axis_pos(stmts, stmt_map, target_tensor, axis).is_some()
}

fn block_has_any_loop(block: &Block) -> bool {
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::For { .. } | Stmt::While { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_any_loop(then_block) || block_has_any_loop(else_block),
        _ => false,
    })
}

fn for_axis_body_has_inner_loop_zero_start(block: &Block, target_axis: AxisId) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For {
                axis, start, body, ..
            } => {
                if *axis == target_axis {
                    return *start == SymExpr::Const(0) && block_has_any_loop(body);
                }
                if for_axis_body_has_inner_loop_zero_start(body, target_axis) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if for_axis_body_has_inner_loop_zero_start(then_block, target_axis)
                    || for_axis_body_has_inner_loop_zero_start(else_block, target_axis)
                {
                    return true;
                }
            }
            Stmt::While { body, .. } => {
                if for_axis_body_has_inner_loop_zero_start(body, target_axis) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_tensor_accesses_disjoint_along_axis(
    block: &Block,
    target_tensor: TensorId,
    axis: AxisId,
) -> bool {
    fn walk_block(
        block: &Block,
        target_tensor: TensorId,
        axis: AxisId,
        axis_pos: &mut Option<usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store {
                    tensor, indices, ..
                }
                | Stmt::Load {
                    tensor, indices, ..
                } if *tensor == target_tensor => {
                    let Some(pos) = indices
                        .iter()
                        .position(|ix| matches!(ix, PureExpr::Axis(a) if *a == axis))
                    else {
                        return false;
                    };
                    if let Some(prev) = *axis_pos {
                        if prev != pos {
                            return false;
                        }
                    } else {
                        *axis_pos = Some(pos);
                    }
                }
                Stmt::Atomic { tensor, .. } if *tensor == target_tensor => return false,
                Stmt::Repack { src, dst, .. }
                    if *src == target_tensor || *dst == target_tensor =>
                {
                    return false;
                }
                Stmt::For { body, .. } => {
                    if !walk_block(body, target_tensor, axis, axis_pos) {
                        return false;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if !walk_block(cond_block, target_tensor, axis, axis_pos)
                        || !walk_block(body, target_tensor, axis, axis_pos)
                    {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !walk_block(then_block, target_tensor, axis, axis_pos)
                        || !walk_block(else_block, target_tensor, axis, axis_pos)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
    let mut axis_pos = None;
    walk_block(block, target_tensor, axis, &mut axis_pos) && axis_pos.is_some()
}

fn collect_block_tensor_rw(
    block: &Block,
    reads: &mut HashSet<TensorId>,
    writes: &mut HashSet<TensorId>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { tensor, .. } => {
                reads.insert(*tensor);
            }
            Stmt::Store { tensor, .. } => {
                writes.insert(*tensor);
            }
            Stmt::For { body, .. } => collect_block_tensor_rw(body, reads, writes),
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_block_tensor_rw(cond_block, reads, writes);
                collect_block_tensor_rw(body, reads, writes);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_block_tensor_rw(then_block, reads, writes);
                collect_block_tensor_rw(else_block, reads, writes);
            }
            _ => {}
        }
    }
}

fn extract_2d_parallel_leaf_for(stmt: &Stmt) -> Option<(AxisId, SymExpr, AxisId, SymExpr, &Block)> {
    let Stmt::For {
        axis: ax0,
        start: s0,
        end: e0,
        step: st0,
        parallel: p0,
        carries: c0,
        body: b0,
        ..
    } = stmt
    else {
        return None;
    };
    if !*p0 || !c0.is_empty() || *s0 != SymExpr::Const(0) || *st0 != SymExpr::Const(1) {
        return None;
    }
    let mut inner_for: Option<(AxisId, SymExpr, &Block)> = None;
    for (_, s) in &b0.stmts {
        match s {
            Stmt::For {
                axis: ax1,
                start: s1,
                end: e1,
                step: st1,
                parallel: p1,
                carries: c1,
                body: b1,
                ..
            } => {
                if inner_for.is_some()
                    || !*p1
                    || !c1.is_empty()
                    || *s1 != SymExpr::Const(0)
                    || *st1 != SymExpr::Const(1)
                    || block_has_any_loop(b1)
                {
                    return None;
                }
                inner_for = Some((*ax1, e1.clone(), b1));
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } | Stmt::Check { .. } => {}
            _ => return None,
        }
    }
    let (ax1, e1, b1) = inner_for?;
    // Ensure inner body has no Atomic/Repack.
    fn has_forbidden_mem(block: &Block) -> bool {
        block.stmts.iter().any(|(_, s)| match s {
            Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => has_forbidden_mem(then_block) || has_forbidden_mem(else_block),
            _ => false,
        })
    }
    if has_forbidden_mem(b1) {
        return None;
    }
    Some((*ax0, e0.clone(), ax1, e1, b1))
}

fn collect_control_2d_parallel_axis_pairs(
    block: &Block,
    out: &mut Vec<(AxisId, SymExpr, AxisId, SymExpr)>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For { .. } => {
                if let Some((ax0, e0, ax1, e1, _)) = extract_2d_parallel_leaf_for(stmt) {
                    out.push((ax0, e0, ax1, e1));
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_control_2d_parallel_axis_pairs(then_block, out);
                collect_control_2d_parallel_axis_pairs(else_block, out);
            }
            _ => {}
        }
    }
}

/// Returns `Some((ext0, ext1))` when a `ControlOrScalar`-only launch's every
/// memory write occurs inside uniform-extent 2D `parallel for` leaves
/// (`0..ext0`, `0..ext1`, possibly nested under runtime `Stmt::If` branches,
/// e.g. `dense_expand`'s `glu`), with `ext1 != Const(1)`, dispatch-resolvable
/// extents, and cross-column disjointness along `ax1` for any intra-launch
/// tensor dependency.
fn control_or_scalar_2d_parallel_leaf_extents(
    launch: &FusedLaunch,
    stages: &[ExtractedStage],
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<(SymExpr, SymExpr)> {
    if launch.stage_indices.is_empty() {
        return None;
    }
    if !launch.stage_indices.iter().all(|&idx| {
        matches!(
            stages[idx].fusion_stage.node.kind,
            ScheduledNodeKind::ControlOrScalar { .. }
        )
    }) {
        return None;
    }
    fn walk_ctrl<'a>(
        block: &'a Block,
        expected: &mut Option<(SymExpr, SymExpr)>,
        written_so_far: &mut HashSet<TensorId>,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store { .. }
                | Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::While { .. } => return false,
                Stmt::For { .. } => {
                    let Some((_, e0, ax1, e1, inner_body)) = extract_2d_parallel_leaf_for(stmt)
                    else {
                        return false;
                    };
                    if matches!(e1, SymExpr::Const(1))
                        || !sym_expr_dispatch_resolvable(&e0, tensor_map)
                        || !sym_expr_dispatch_resolvable(&e1, tensor_map)
                    {
                        return false;
                    }
                    if let Some((ref exp0, ref exp1)) = *expected {
                        if *exp0 != e0 || *exp1 != e1 {
                            return false;
                        }
                    } else {
                        *expected = Some((e0, e1));
                    }
                    let mut reads = HashSet::new();
                    let mut writes = HashSet::new();
                    collect_block_tensor_rw(inner_body, &mut reads, &mut writes);
                    for &tid in &writes {
                        if !block_tensor_accesses_disjoint_along_axis(inner_body, tid, ax1) {
                            return false;
                        }
                    }
                    for &tid in reads.iter().filter(|t| written_so_far.contains(t)) {
                        if !block_tensor_accesses_disjoint_along_axis(inner_body, tid, ax1) {
                            return false;
                        }
                    }
                    written_so_far.extend(writes);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    let mut then_written = written_so_far.clone();
                    let mut else_written = written_so_far.clone();
                    if !walk_ctrl(then_block, expected, &mut then_written, tensor_map)
                        || !walk_ctrl(else_block, expected, &mut else_written, tensor_map)
                    {
                        return false;
                    }
                    written_so_far.extend(then_written);
                    written_so_far.extend(else_written);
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

    let mut expected: Option<(SymExpr, SymExpr)> = None;
    let mut written_so_far: HashSet<TensorId> = HashSet::new();
    for &idx in &launch.stage_indices {
        let ScheduledNodeKind::ControlOrScalar { block } = &stages[idx].fusion_stage.node.kind
        else {
            return None;
        };
        if !walk_ctrl(block, &mut expected, &mut written_so_far, tensor_map) {
            return None;
        }
    }
    expected
}

fn launch_supports_outer_2d_warp_tiled(
    launch: &FusedLaunch,
    stmt_map: &HashMap<StmtId, &Stmt>,
) -> bool {
    fn body_is_flat_reduction(block: &Block) -> bool {
        block.stmts.iter().all(|(_, s)| match s {
            Stmt::Store { .. } | Stmt::While { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => {
                false
            }
            Stmt::For {
                parallel,
                carries,
                body,
                ..
            } => {
                // Reject nested parallel loops or nested F32 carry reductions
                // (e.g. attention's `for kv` containing `for d`); allow tiny
                // scalar integer bit-unpack loops (e.g. `for plane in 0..P`).
                !*parallel
                    && carries
                        .iter()
                        .all(|(_, dt, _, _)| matches!(dt, DType::I32 | DType::U32))
                    && body_is_flat_reduction(body)
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => body_is_flat_reduction(then_block) && body_is_flat_reduction(else_block),
            _ => true,
        })
    }

    fn scan_stmt(
        stmt: &Stmt,
        outer_axes: &[AxisId],
        has_f32_carry_for: &mut bool,
        has_forbidden: &mut bool,
    ) {
        if *has_forbidden {
            return;
        }
        match stmt {
            Stmt::While { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => {
                *has_forbidden = true;
            }
            Stmt::For {
                axis,
                end,
                parallel,
                carries,
                body,
                ..
            } => {
                if outer_axes.contains(axis) {
                    for (_, s) in &body.stmts {
                        scan_stmt(s, outer_axes, has_f32_carry_for, has_forbidden);
                    }
                } else {
                    let is_flat_f32_reduce = !*parallel
                        && !carries.is_empty()
                        && !matches!(end, SymExpr::Const(1))
                        && carries.iter().any(|(_, dt, _, _)| *dt == DType::F32)
                        && carries
                            .iter()
                            .all(|(_, dt, _, _)| matches!(dt, DType::F32 | DType::I32 | DType::U32))
                        && body_is_flat_reduction(body);
                    if is_flat_f32_reduce {
                        *has_f32_carry_for = true;
                    } else {
                        *has_forbidden = true;
                    }
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (_, s) in &then_block.stmts {
                    scan_stmt(s, outer_axes, has_f32_carry_for, has_forbidden);
                }
                for (_, s) in &else_block.stmts {
                    scan_stmt(s, outer_axes, has_f32_carry_for, has_forbidden);
                }
            }
            _ => {}
        }
    }

    fn collect_nested(stmt: &Stmt, nested: &mut HashSet<StmtId>) {
        match stmt {
            Stmt::For { body, .. } => {
                for (id, s) in &body.stmts {
                    nested.insert(*id);
                    collect_nested(s, nested);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                for (id, s) in &cond_block.stmts {
                    nested.insert(*id);
                    collect_nested(s, nested);
                }
                for (id, s) in &body.stmts {
                    nested.insert(*id);
                    collect_nested(s, nested);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (id, s) in &then_block.stmts {
                    nested.insert(*id);
                    collect_nested(s, nested);
                }
                for (id, s) in &else_block.stmts {
                    nested.insert(*id);
                    collect_nested(s, nested);
                }
            }
            _ => {}
        }
    }

    let mut has_f32_carry_for = false;
    let mut has_forbidden = false;
    for node in &launch.graph.nodes {
        let ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes,
        } = &node.kind
        else {
            if let ScheduledNodeKind::ControlOrScalar { block } = &node.kind {
                if node.outputs.is_empty() || body_is_flat_reduction(block) {
                    continue;
                }
            }
            return false;
        };
        if parallel_output_axes.len() != 2 {
            return false;
        }
        let outer_axes: Vec<AxisId> = parallel_output_axes.iter().map(|&a| AxisId(a)).collect();
        let mut nested = HashSet::new();
        for sid in stmts {
            let Some(stmt) = stmt_map.get(sid) else {
                return false;
            };
            collect_nested(stmt, &mut nested);
        }
        for sid in stmts {
            if nested.contains(sid) {
                continue;
            }
            let stmt = stmt_map[sid];
            scan_stmt(stmt, &outer_axes, &mut has_f32_carry_for, &mut has_forbidden);
            if has_forbidden {
                return false;
            }
        }
    }
    has_f32_carry_for && !has_forbidden
}

fn launch_supports_outer_cta_coop(
    launch: &FusedLaunch,
    effective_admit: AdmitContract,
    stmt_map: &HashMap<StmtId, &Stmt>,
    extra_outer_axis: Option<AxisId>,
) -> bool {
    fn scan_stmt(
        stmt: &Stmt,
        outer_axes: &[AxisId],
        reduction_order: ReductionOrder,
        has_coop_inner: &mut bool,
        has_forbidden: &mut bool,
    ) {
        if *has_forbidden {
            return;
        }
        match stmt {
            Stmt::Atomic { op, .. }
                if !matches!(op, seismic_lang::intrinsics::AtomicOp::LoadAcquireU64) =>
            {
                *has_forbidden = true;
            }
            Stmt::Repack { .. } => {
                *has_forbidden = true;
            }
            Stmt::For {
                axis,
                end,
                parallel,
                carries,
                body,
                ..
            } => {
                let carry_coop_allowed = !carries.is_empty()
                    && !matches!(end, SymExpr::Const(1))
                    && carries.iter().all(|(_, dt, _, _)| {
                        matches!(dt, DType::I32 | DType::U32)
                            || (*dt == DType::F32 && reduction_order.allows_float_reassociation())
                    });
                if !outer_axes.contains(axis)
                    && ((*parallel && carries.is_empty() && !matches!(end, SymExpr::Const(1)))
                        || carry_coop_allowed)
                {
                    *has_coop_inner = true;
                }
                for (_, s) in &body.stmts {
                    scan_stmt(s, outer_axes, reduction_order, has_coop_inner, has_forbidden);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                for (_, s) in &cond_block.stmts {
                    scan_stmt(s, outer_axes, reduction_order, has_coop_inner, has_forbidden);
                }
                for (_, s) in &body.stmts {
                    scan_stmt(s, outer_axes, reduction_order, has_coop_inner, has_forbidden);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (_, s) in &then_block.stmts {
                    scan_stmt(s, outer_axes, reduction_order, has_coop_inner, has_forbidden);
                }
                for (_, s) in &else_block.stmts {
                    scan_stmt(s, outer_axes, reduction_order, has_coop_inner, has_forbidden);
                }
            }
            _ => {}
        }
    }

    if launch.graph.nodes.is_empty() {
        return false;
    }
    let reduction_order = ReductionOrder::from_admit(effective_admit);

    let mut has_coop_inner = false;
    let mut has_forbidden = false;
    let mut saw_exact = false;
    for node in &launch.graph.nodes {
        let ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes,
        } = &node.kind
        else {
            if let ScheduledNodeKind::ControlOrScalar { block } = &node.kind {
                fn block_has_mem_write(b: &Block) -> bool {
                    b.stmts.iter().any(|(_, s)| match s {
                        Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
                        Stmt::For { body, .. } => block_has_mem_write(body),
                        Stmt::While {
                            cond_block, body, ..
                        } => block_has_mem_write(cond_block) || block_has_mem_write(body),
                        Stmt::If {
                            then_block,
                            else_block,
                            ..
                        } => block_has_mem_write(then_block) || block_has_mem_write(else_block),
                        _ => false,
                    })
                }
                if node.outputs.is_empty() || !block_has_mem_write(block) {
                    continue;
                }
            }
            return false;
        };
        if parallel_output_axes.len() < 2 {
            // Allow pure 1D scalar-prefix stages (e.g. `let expert = blocks[block]`
            // feeding a 2D `(block, lane)` stage in `routed_experts`): every thread in
            // the CTA shares the same `outer_0` coordinate and computes the same value.
            fn stmt_is_pure_1d_prefix(stmt: &Stmt, outer_ax: AxisId) -> bool {
                match stmt {
                    Stmt::For {
                        axis,
                        carries,
                        body,
                        ..
                    } if *axis == outer_ax && carries.is_empty() => {
                        body.stmts
                            .iter()
                            .all(|(_, s)| stmt_is_pure_1d_prefix(s, outer_ax))
                    }
                    Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Load { .. } => true,
                    Stmt::Check { .. } => true,
                    _ => false,
                }
            }
            if parallel_output_axes.len() == 1
                && stmts.iter().all(|sid| {
                    stmt_map
                        .get(sid)
                        .is_some_and(|s| stmt_is_pure_1d_prefix(s, AxisId(parallel_output_axes[0])))
                })
            {
                continue;
            }
            return false;
        }
        saw_exact = true;
        let mut outer_axes: Vec<AxisId> = parallel_output_axes
            .iter()
            .map(|&a| AxisId(a))
            .collect();
        if let Some(extra) = extra_outer_axis {
            if !outer_axes.contains(&extra) {
                outer_axes.push(extra);
            }
        }
        for sid in stmts {
            let Some(stmt) = stmt_map.get(sid) else {
                return false;
            };
            scan_stmt(
                stmt,
                &outer_axes,
                reduction_order,
                &mut has_coop_inner,
                &mut has_forbidden,
            );
            if has_forbidden {
                return false;
            }
        }
    }
    saw_exact && has_coop_inner
}

/// Promote 2D `ExactOrderedParallelOut` stages whose body is a reshaped-activation
/// quantized contraction (`linear(reshape(x, (M, K)), w, out)` where `x` is a
/// contiguous rank-3 dense float tensor `[M, Q, W]` indexed as `[row, k / W, k % W]`
/// and `w` is a 2D quantized weight `[N, K]` indexed as `[col, k]`) into a
/// `[Contract, ExactOrderedParallelOut]` stage pair so `attention_output` and
/// similar reshaped projections use the vectorized quantized contraction +
/// `MultiRowWarpMapping` path.
fn promote_reshaped_2d_contraction_stages(
    program: &LoopProgram,
    stages: &[ExtractedStage],
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> Result<Vec<ExtractedStage>, ScheduleError> {
    if options.effective_admit(program.admit) != AdmitContract::Standard {
        return Ok(stages.to_vec());
    }

    let mut stmt_map: HashMap<StmtId, &Stmt> = HashMap::new();
    index_program_stmts(&program.body, &mut stmt_map);
    let mut global_let_defs: HashMap<ValId, &PureExpr> = HashMap::new();
    let mut global_divrem_defs: HashMap<ValId, (bool, &PureExpr, &PureExpr)> = HashMap::new();
    for stmt in stmt_map.values() {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                global_let_defs.insert(*dst, expr);
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                ..
            } => {
                global_divrem_defs.insert(*dst, (*is_rem, lhs, rhs));
            }
            _ => {}
        }
    }
    let domain_map: HashMap<WorkDomainId, WorkDomainKind> = program
        .work_domains
        .iter()
        .map(|d| (d.id, d.kind))
        .collect();

    fn collect_nested_ids(stmt: &Stmt, out: &mut HashSet<StmtId>) {
        match stmt {
            Stmt::For { body, .. } => {
                for (sid, s) in &body.stmts {
                    out.insert(*sid);
                    collect_nested_ids(s, out);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                for (sid, s) in &cond_block.stmts {
                    out.insert(*sid);
                    collect_nested_ids(s, out);
                }
                for (sid, s) in &body.stmts {
                    out.insert(*sid);
                    collect_nested_ids(s, out);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (sid, s) in &then_block.stmts {
                    out.insert(*sid);
                    collect_nested_ids(s, out);
                }
                for (sid, s) in &else_block.stmts {
                    out.insert(*sid);
                    collect_nested_ids(s, out);
                }
            }
            _ => {}
        }
    }

    fn collect_all_ids(sid: StmtId, stmt: &Stmt, out: &mut Vec<StmtId>) {
        out.push(sid);
        match stmt {
            Stmt::For { body, .. } => {
                for (csid, cs) in &body.stmts {
                    collect_all_ids(*csid, cs, out);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                for (csid, cs) in &cond_block.stmts {
                    collect_all_ids(*csid, cs, out);
                }
                for (csid, cs) in &body.stmts {
                    collect_all_ids(*csid, cs, out);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (csid, cs) in &then_block.stmts {
                    collect_all_ids(*csid, cs, out);
                }
                for (csid, cs) in &else_block.stmts {
                    collect_all_ids(*csid, cs, out);
                }
            }
            _ => {}
        }
    }

    fn stmt_has_loop_or_side_effect(stmt: &Stmt) -> bool {
        match stmt {
            Stmt::For { .. } | Stmt::While { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => {
                true
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_has_loop_or_side_effect(s))
                    || else_block
                        .stmts
                        .iter()
                        .any(|(_, s)| stmt_has_loop_or_side_effect(s))
            }
            _ => false,
        }
    }

    /// Returns `true` iff `from -> to` is a lossless identity or non-negative
    /// index widening cast (`I32 -> I32/U32/U64`, `U32 -> U32/U64`, `U64 -> U64`).
    /// Narrowing, floating-point, boolean, and `U32 -> I32` signed-truncating
    /// casts are never stripped.
    fn is_lossless_index_cast(from: DType, to: DType) -> bool {
        matches!(
            (from, to),
            (DType::I32, DType::I32 | DType::U32 | DType::U64)
                | (DType::U32, DType::U32 | DType::U64)
                | (DType::U64, DType::U64)
        )
    }

    fn scalar_to_i64(s: &seismic_lang::reference_math::ReferenceScalar) -> Option<i64> {
        match *s {
            seismic_lang::reference_math::ReferenceScalar::I32(v) => Some(i64::from(v)),
            seismic_lang::reference_math::ReferenceScalar::U32(v) => Some(i64::from(v)),
            seismic_lang::reference_math::ReferenceScalar::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    fn is_zero_expr(expr: &PureExpr, let_defs: &HashMap<ValId, &PureExpr>) -> bool {
        match expr {
            PureExpr::Const(s) => scalar_to_i64(s) == Some(0),
            PureExpr::Val(v) => let_defs.get(v).is_some_and(|e| is_zero_expr(e, let_defs)),
            PureExpr::Cast { arg, from, to } if is_lossless_index_cast(*from, *to) => {
                is_zero_expr(arg, let_defs)
            }
            PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::Mul,
                lhs,
                rhs,
                ..
            } => is_zero_expr(lhs, let_defs) || is_zero_expr(rhs, let_defs),
            _ => false,
        }
    }

    fn expr_is_axis(expr: &PureExpr, ax: AxisId, let_defs: &HashMap<ValId, &PureExpr>) -> bool {
        match expr {
            PureExpr::Axis(a) => *a == ax,
            PureExpr::Val(v) => let_defs
                .get(v)
                .is_some_and(|e| expr_is_axis(e, ax, let_defs)),
            PureExpr::Cast { arg, from, to } if is_lossless_index_cast(*from, *to) => {
                expr_is_axis(arg, ax, let_defs)
            }
            PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::Add,
                lhs,
                rhs,
                ..
            } => {
                (is_zero_expr(lhs, let_defs) && expr_is_axis(rhs, ax, let_defs))
                    || (is_zero_expr(rhs, let_defs) && expr_is_axis(lhs, ax, let_defs))
            }
            _ => false,
        }
    }

    fn expr_is_extent(
        expr: &PureExpr,
        tid: TensorId,
        axis: usize,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        let_defs: &HashMap<ValId, &PureExpr>,
    ) -> bool {
        match expr {
            PureExpr::Extent {
                tensor,
                axis: a,
                ..
            } => *tensor == tid && *a == axis,
            PureExpr::Const(s) => scalar_to_i64(s).is_some_and(|v| {
                v > 0
                    && tensor_map
                        .get(&tid)
                        .and_then(|d| d.view.extents.get(axis))
                        .map(|e| e.simplify())
                        == Some(SymExpr::Const(v))
            }),
            PureExpr::Val(v) => let_defs
                .get(v)
                .is_some_and(|e| expr_is_extent(e, tid, axis, tensor_map, let_defs)),
            PureExpr::Cast { arg, from, to } if is_lossless_index_cast(*from, *to) => {
                expr_is_extent(arg, tid, axis, tensor_map, let_defs)
            }
            _ => false,
        }
    }

    fn expr_is_divrem_k_by_ext(
        expr: &PureExpr,
        k_ax: AxisId,
        x_tid: TensorId,
        ext_axis: usize,
        want_div: bool,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        let_defs: &HashMap<ValId, &PureExpr>,
        divrem_defs: &HashMap<ValId, (bool, &PureExpr, &PureExpr)>,
    ) -> bool {
        match expr {
            PureExpr::Val(v) => {
                if let Some((is_rem, lhs, rhs)) = divrem_defs.get(v) {
                    let op_ok = if want_div { !*is_rem } else { *is_rem };
                    op_ok
                        && expr_is_axis(lhs, k_ax, let_defs)
                        && expr_is_extent(rhs, x_tid, ext_axis, tensor_map, let_defs)
                } else if let Some(e) = let_defs.get(v) {
                    expr_is_divrem_k_by_ext(
                        e,
                        k_ax,
                        x_tid,
                        ext_axis,
                        want_div,
                        tensor_map,
                        let_defs,
                        divrem_defs,
                    )
                } else {
                    false
                }
            }
            PureExpr::Cast { arg, from, to } if is_lossless_index_cast(*from, *to) => {
                expr_is_divrem_k_by_ext(
                    arg,
                    k_ax,
                    x_tid,
                    ext_axis,
                    want_div,
                    tensor_map,
                    let_defs,
                    divrem_defs,
                )
            }
            _ => false,
        }
    }

    fn expr_is_flat_row_k(
        expr: &PureExpr,
        row_ax: AxisId,
        k_ax: AxisId,
        x_tid: TensorId,
        w_tid: TensorId,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        let_defs: &HashMap<ValId, &PureExpr>,
        depth: usize,
    ) -> bool {
        if depth > 12 {
            return false;
        }
        let m_is_one = tensor_map
            .get(&x_tid)
            .and_then(|d| d.view.extents.first())
            .map(|e| e.simplify())
            == Some(SymExpr::Const(1));
        if m_is_one && expr_is_axis(expr, k_ax, let_defs) {
            return true;
        }
        match expr {
            PureExpr::Val(v) => let_defs.get(v).is_some_and(|e| {
                expr_is_flat_row_k(e, row_ax, k_ax, x_tid, w_tid, tensor_map, let_defs, depth + 1)
            }),
            PureExpr::Cast { arg, from, to } if is_lossless_index_cast(*from, *to) => {
                expr_is_flat_row_k(arg, row_ax, k_ax, x_tid, w_tid, tensor_map, let_defs, depth + 1)
            }
            PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::Add,
                lhs,
                rhs,
                ..
            } => {
                let is_row_stride = |e: &PureExpr| -> bool {
                    fn check_mul(
                        e: &PureExpr,
                        row_ax: AxisId,
                        x_tid: TensorId,
                        w_tid: TensorId,
                        tensor_map: &HashMap<TensorId, &TensorDecl>,
                        let_defs: &HashMap<ValId, &PureExpr>,
                        d: usize,
                    ) -> bool {
                        if d > 12 {
                            return false;
                        }
                        match e {
                            PureExpr::Val(v) => let_defs.get(v).is_some_and(|inner| {
                                check_mul(inner, row_ax, x_tid, w_tid, tensor_map, let_defs, d + 1)
                            }),
                            PureExpr::Cast { arg, from, to }
                                if is_lossless_index_cast(*from, *to) =>
                            {
                                check_mul(arg, row_ax, x_tid, w_tid, tensor_map, let_defs, d + 1)
                            }
                            PureExpr::Binary {
                                op: seismic_loop_ir::PureBinaryOp::Mul,
                                lhs,
                                rhs,
                                ..
                            } => {
                                let is_qw = |s: &PureExpr| -> bool {
                                    fn is_qw_inner(
                                        s: &PureExpr,
                                        x_tid: TensorId,
                                        w_tid: TensorId,
                                        tensor_map: &HashMap<TensorId, &TensorDecl>,
                                        let_defs: &HashMap<ValId, &PureExpr>,
                                        d: usize,
                                    ) -> bool {
                                        if d > 12 {
                                            return false;
                                        }
                                        match s {
                                            PureExpr::Val(v) => let_defs.get(v).is_some_and(|i| {
                                                is_qw_inner(i, x_tid, w_tid, tensor_map, let_defs, d + 1)
                                            }),
                                            PureExpr::Cast { arg, from, to }
                                                if is_lossless_index_cast(*from, *to) =>
                                            {
                                                is_qw_inner(arg, x_tid, w_tid, tensor_map, let_defs, d + 1)
                                            }
                                            PureExpr::Extent { tensor, axis, .. } => {
                                                *tensor == w_tid && *axis == 1
                                            }
                                            PureExpr::Const(sc) => scalar_to_i64(sc).is_some_and(|v| {
                                                v > 0
                                                    && (tensor_map
                                                        .get(&w_tid)
                                                        .and_then(|decl| decl.view.extents.get(1))
                                                        .map(|e| e.simplify())
                                                        == Some(SymExpr::Const(v))
                                                        || tensor_map.get(&x_tid).is_some_and(|xd| {
                                                            xd.view.extents.len() >= 3
                                                                && SymExpr::Mul(
                                                                    Box::new(xd.view.extents[1].clone()),
                                                                    Box::new(xd.view.extents[2].clone()),
                                                                )
                                                                .simplify()
                                                                    == SymExpr::Const(v)
                                                        }))
                                            }),
                                            PureExpr::Binary {
                                                op: seismic_loop_ir::PureBinaryOp::Mul,
                                                lhs,
                                                rhs,
                                                ..
                                            } => {
                                                (expr_is_extent(lhs, x_tid, 1, tensor_map, let_defs)
                                                    && expr_is_extent(rhs, x_tid, 2, tensor_map, let_defs))
                                                    || (expr_is_extent(rhs, x_tid, 1, tensor_map, let_defs)
                                                        && expr_is_extent(lhs, x_tid, 2, tensor_map, let_defs))
                                            }
                                            _ => false,
                                        }
                                    }
                                    is_qw_inner(s, x_tid, w_tid, tensor_map, let_defs, 0)
                                };
                                (expr_is_axis(lhs, row_ax, let_defs) && is_qw(rhs))
                                    || (expr_is_axis(rhs, row_ax, let_defs) && is_qw(lhs))
                            }
                            _ => false,
                        }
                    }
                    check_mul(e, row_ax, x_tid, w_tid, tensor_map, let_defs, 0)
                };
                (is_row_stride(lhs) && expr_is_axis(rhs, k_ax, let_defs))
                    || (is_row_stride(rhs) && expr_is_axis(lhs, k_ax, let_defs))
            }
            _ => false,
        }
    }

    fn verify_reshaped_loads<'a>(
        body: &'a Block,
        x_tid: TensorId,
        w_tid: TensorId,
        row_ax: AxisId,
        col_ax: AxisId,
        k_ax: AxisId,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        let_defs: &HashMap<ValId, &'a PureExpr>,
        divrem_defs: &HashMap<ValId, (bool, &'a PureExpr, &'a PureExpr)>,
    ) -> bool {
        let mut saw_x = false;
        let mut saw_w = false;
        let m_is_one = tensor_map
            .get(&x_tid)
            .and_then(|d| d.view.extents.first())
            .map(|e| e.simplify())
            == Some(SymExpr::Const(1));
        fn resolve_divrem<'a>(
            expr: &'a PureExpr,
            let_defs: &HashMap<ValId, &'a PureExpr>,
            divrem_defs: &HashMap<ValId, (bool, &'a PureExpr, &'a PureExpr)>,
        ) -> Option<(bool, &'a PureExpr, &'a PureExpr)> {
            let mut cur = expr;
            for _ in 0..12 {
                match cur {
                    PureExpr::Val(v) => {
                        if let Some(dr) = divrem_defs.get(v) {
                            return Some(*dr);
                        } else if let Some(next) = let_defs.get(v) {
                            cur = next;
                        } else {
                            return None;
                        }
                    }
                    PureExpr::Cast { arg, from, to } if is_lossless_index_cast(*from, *to) => {
                        cur = arg;
                    }
                    _ => return None,
                }
            }
            None
        }
        for (_, s) in &body.stmts {
            match s {
                Stmt::Let { .. } | Stmt::DivRem { .. } => {}
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    if *tensor == w_tid {
                        if indices.len() != 2
                            || !expr_is_axis(&indices[0], col_ax, let_defs)
                            || !expr_is_axis(&indices[1], k_ax, let_defs)
                        {
                            return false;
                        }
                        saw_w = true;
                    } else if *tensor == x_tid {
                        if indices.len() != 3 {
                            return false;
                        }
                        // Pattern A: `[row_ax, k_ax / W, k_ax % W]`
                        let pat_a = (expr_is_axis(&indices[0], row_ax, let_defs)
                            || (m_is_one && is_zero_expr(&indices[0], let_defs)))
                            && expr_is_divrem_k_by_ext(
                                &indices[1],
                                k_ax,
                                x_tid,
                                2,
                                true,
                                tensor_map,
                                let_defs,
                                divrem_defs,
                            )
                            && expr_is_divrem_k_by_ext(
                                &indices[2],
                                k_ax,
                                x_tid,
                                2,
                                false,
                                tensor_map,
                                let_defs,
                                divrem_defs,
                            );
                        // Pattern B: canonical `reshape(x, (M, Q*W))[row, k]` un-flattening:
                        // `flat = row * (Q*W) + k`, `i2 = flat % W`, `rem1 = flat / W`,
                        // `i1 = rem1 % Q`, `i0 = rem1 / Q` (or `i0 = (rem1 / Q) % M`).
                        let pat_b = (|| {
                            let (r2_is_rem, flat2, ext2) =
                                resolve_divrem(&indices[2], let_defs, divrem_defs)?;
                            if !r2_is_rem
                                || !expr_is_extent(ext2, x_tid, 2, tensor_map, let_defs)
                                || !expr_is_flat_row_k(
                                    flat2, row_ax, k_ax, x_tid, w_tid, tensor_map, let_defs, 0,
                                )
                            {
                                return Some(false);
                            }
                            let (r1_is_rem, rem1_a, ext1_a) =
                                resolve_divrem(&indices[1], let_defs, divrem_defs)?;
                            if !r1_is_rem
                                || !expr_is_extent(ext1_a, x_tid, 1, tensor_map, let_defs)
                            {
                                return Some(false);
                            }
                            let (q1_is_rem, flat1, ext2_b) =
                                resolve_divrem(rem1_a, let_defs, divrem_defs)?;
                            if q1_is_rem
                                || !expr_is_extent(ext2_b, x_tid, 2, tensor_map, let_defs)
                                || !expr_is_flat_row_k(
                                    flat1, row_ax, k_ax, x_tid, w_tid, tensor_map, let_defs, 0,
                                )
                            {
                                return Some(false);
                            }
                            if m_is_one && is_zero_expr(&indices[0], let_defs) {
                                return Some(true);
                            }
                            let i0_dr = resolve_divrem(&indices[0], let_defs, divrem_defs)?;
                            let (q0_is_rem, rem1_b, ext1_b) = if i0_dr.0
                                && expr_is_extent(i0_dr.2, x_tid, 0, tensor_map, let_defs)
                            {
                                resolve_divrem(i0_dr.1, let_defs, divrem_defs)?
                            } else {
                                i0_dr
                            };
                            if q0_is_rem
                                || !expr_is_extent(ext1_b, x_tid, 1, tensor_map, let_defs)
                            {
                                return Some(false);
                            }
                            let (q0_inner_is_rem, flat0, ext2_c) =
                                resolve_divrem(rem1_b, let_defs, divrem_defs)?;
                            Some(
                                !q0_inner_is_rem
                                    && expr_is_extent(ext2_c, x_tid, 2, tensor_map, let_defs)
                                    && expr_is_flat_row_k(
                                        flat0, row_ax, k_ax, x_tid, w_tid, tensor_map, let_defs, 0,
                                    ),
                            )
                        })()
                        .unwrap_or(false);
                        if !pat_a && !pat_b {
                            return false;
                        }
                        saw_x = true;
                    } else {
                        return false;
                    }
                }
                Stmt::Store { .. }
                | Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::For { .. }
                | Stmt::While { .. }
                | Stmt::If { .. } => return false,
                _ => {}
            }
        }
        saw_x && saw_w
    }

    fn collect_expr_vals(expr: &PureExpr, out: &mut HashSet<ValId>) {
        match expr {
            PureExpr::Val(v) => {
                out.insert(*v);
            }
            PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => collect_expr_vals(arg, out),
            PureExpr::Math { args, .. } => {
                for a in args {
                    collect_expr_vals(a, out);
                }
            }
            PureExpr::Binary { lhs, rhs, .. } => {
                collect_expr_vals(lhs, out);
                collect_expr_vals(rhs, out);
            }
            PureExpr::Fma { a, b, c, .. } => {
                collect_expr_vals(a, out);
                collect_expr_vals(b, out);
                collect_expr_vals(c, out);
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                collect_expr_vals(cond, out);
                collect_expr_vals(then_val, out);
                collect_expr_vals(else_val, out);
            }
        }
    }

    fn collect_stmt_io(
        stmt: &Stmt,
        reads_vals: &mut HashSet<ValId>,
        writes_vals: &mut HashSet<ValId>,
        reads_tensors: &mut HashSet<TensorId>,
        writes_tensors: &mut HashSet<TensorId>,
    ) {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                collect_expr_vals(expr, reads_vals);
                writes_vals.insert(*dst);
            }
            Stmt::DivRem { dst, lhs, rhs, .. } => {
                collect_expr_vals(lhs, reads_vals);
                collect_expr_vals(rhs, reads_vals);
                writes_vals.insert(*dst);
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                ..
            } => {
                reads_tensors.insert(*tensor);
                for ix in indices {
                    collect_expr_vals(ix, reads_vals);
                }
                writes_vals.insert(*dst);
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                writes_tensors.insert(*tensor);
                for ix in indices {
                    collect_expr_vals(ix, reads_vals);
                }
                collect_expr_vals(value, reads_vals);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                collect_expr_vals(cond, reads_vals);
                for (_, s) in &then_block.stmts {
                    collect_stmt_io(s, reads_vals, writes_vals, reads_tensors, writes_tensors);
                }
                for (_, s) in &else_block.stmts {
                    collect_stmt_io(s, reads_vals, writes_vals, reads_tensors, writes_tensors);
                }
                for (p, t, e) in joins {
                    if let seismic_loop_ir::RegionParam::Scalar(v, _) = p {
                        writes_vals.insert(*v);
                    }
                    if let RegionValue::Scalar(te, _) = t {
                        collect_expr_vals(te, reads_vals);
                    }
                    if let RegionValue::Scalar(ee, _) = e {
                        collect_expr_vals(ee, reads_vals);
                    }
                }
            }
            _ => {}
        }
    }

    let mut out = Vec::with_capacity(stages.len());
    for st in stages {
        let promoted_pair = (|| -> Option<(ExtractedStage, ExtractedStage)> {
            if st.outer_parallel.len() != 2 || !st.has_inner_loop {
                return None;
            }
            let ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes,
            } = &st.fusion_stage.node.kind
            else {
                return None;
            };
            if parallel_output_axes.len() != 2 {
                return None;
            }
            let row_ax = st.outer_parallel[0].axis;
            let col_ax = st.outer_parallel[1].axis;
            if parallel_output_axes[0] != row_ax.0 || parallel_output_axes[1] != col_ax.0 {
                return None;
            }

            let mut nested: HashSet<StmtId> = HashSet::new();
            for sid in stmts {
                let s = stmt_map.get(sid)?;
                collect_nested_ids(s, &mut nested);
            }
            let mut roots: Vec<(StmtId, &Stmt)> = stmts
                .iter()
                .filter(|sid| !nested.contains(sid))
                .map(|sid| (*sid, *stmt_map.get(sid).unwrap()))
                .collect();
            // Unwrap outer parallel `Stmt::For` wrappers (`row_ax` / `col_ax`) when
            // `extract.rs` kept them as the EOPO root.
            let mut stripped_outer_ids: HashSet<StmtId> = HashSet::new();
            while roots.len() == 1 {
                if let (outer_sid, Stmt::For { axis, body, .. }) = roots[0] {
                    if *axis == row_ax || *axis == col_ax {
                        stripped_outer_ids.insert(outer_sid);
                        roots = body.stmts.iter().map(|(sid, s)| (*sid, s)).collect();
                        continue;
                    }
                }
                break;
            }
            if roots.len() < 2 {
                return None;
            }
            let (for_sid, for_stmt) = roots[0];
            let Stmt::For {
                axis: k_ax,
                start: SymExpr::Const(0),
                end: k_end_expr,
                step: SymExpr::Const(1),
                carries,
                body,
                domain,
                ..
            } = for_stmt
            else {
                return None;
            };
            if domain_map.get(domain) != Some(&WorkDomainKind::Contraction) {
                return None;
            }
            if !is_valid_contraction_for(carries, body) || carries[0].1 != DType::F32 {
                return None;
            }
            if roots[1..].iter().any(|(_, s)| stmt_has_loop_or_side_effect(s)) {
                return None;
            }

            let pair = collect_fma_multiplicand_pair(body, for_stmt)?;
            let d_lhs = tensor_map.get(&pair.lhs)?;
            let d_rhs = tensor_map.get(&pair.rhs)?;
            let i_lhs = seismic_lang::registry::representation_info(d_lhs.view.repr);
            let i_rhs = seismic_lang::registry::representation_info(d_rhs.view.repr);
            let (x_tid, x_decl, x_info, w_tid, w_decl, w_info) = match (&i_lhs.kind, &i_rhs.kind) {
                (RepresentationKind::Dense(dt), k)
                    if !matches!(k, RepresentationKind::Dense(_))
                        && matches!(dt, DType::F16 | DType::BF16 | DType::F32) =>
                {
                    (pair.lhs, *d_lhs, i_lhs, pair.rhs, *d_rhs, i_rhs)
                }
                (k, RepresentationKind::Dense(dt))
                    if !matches!(k, RepresentationKind::Dense(_))
                        && matches!(dt, DType::F16 | DType::BF16 | DType::F32) =>
                {
                    (pair.rhs, *d_rhs, i_rhs, pair.lhs, *d_lhs, i_lhs)
                }
                _ => return None,
            };
            if x_decl.view.extents.len() != 3
                || x_decl.view.strides.len() != 3
                || x_decl.view.slab.is_some()
                || w_decl.view.extents.len() != 2
                || w_decl.view.slab.is_some()
            {
                return None;
            }
            // All dimensions of the rank-3 activation `(extents[0], extents[1], extents[2])`
            // must have canonical row-major contiguous strides (`strides[2] == 1`,
            // `strides[1] == extents[2]`, `strides[0] == extents[1] * extents[2]`) so
            // flattening into a flat 2D `[M, Q*W]` contraction walk visits the exact same
            // elements in memory. For non-scratch external tensors, `PlanBuilder` also
            // attaches `BindRequirement::ContiguousLayout` enforced fail-closed at bind time.
            let expected_s0_a = SymExpr::Mul(
                Box::new(x_decl.view.extents[1].clone()),
                Box::new(x_decl.view.extents[2].clone()),
            )
            .simplify();
            let expected_s0_b = SymExpr::Mul(
                Box::new(x_decl.view.extents[2].clone()),
                Box::new(x_decl.view.extents[1].clone()),
            )
            .simplify();
            let s0 = x_decl.view.strides[0].simplify();
            if x_decl.view.strides[2].simplify() != SymExpr::Const(1)
                || x_decl.view.strides[1].simplify() != x_decl.view.extents[2].simplify()
                || (s0 != expected_s0_a && s0 != expected_s0_b)
            {
                return None;
            }
            if !verify_reshaped_loads(
                body,
                x_tid,
                w_tid,
                row_ax,
                col_ax,
                *k_ax,
                tensor_map,
                &global_let_defs,
                &global_divrem_defs,
            ) {
                return None;
            }

            let w_fmt = OperandFormat::from_registry_name(w_info.name).ok()?;
            w_fmt.planes()?;
            let _x_fmt = OperandFormat::from_registry_name(x_info.name).ok()?;

            let roofline = ContractionRoofline::from_physics(&options.physics, &w_fmt);
            let k_end = k_end_expr.simplify();
            let x_phys_k_matches = k_end == expected_s0_a || k_end == expected_s0_b;
            let k_matches_physical = x_phys_k_matches
                && super::extract::contraction_k_matches_physical(
                    &k_end,
                    [&w_decl.view.extents[1]],
                );
            let effective_precision = options.effective_precision(program.admit);
            let n_tiles_est = w_decl
                .view
                .extents
                .first()
                .and_then(|e| match e.simplify() {
                    SymExpr::Const(v) if v > 0 => Some((v as u64).div_ceil(64).max(1)),
                    _ => None,
                })
                .unwrap_or(32);
            let k_est = w_decl
                .view
                .extents
                .get(1)
                .and_then(|e| match e.simplify() {
                    SymExpr::Const(v) if v > 0 => Some(v as u64),
                    _ => None,
                })
                .unwrap_or(2048);
            let (selection, recipes) = super::extract::plan_and_derive_contraction_for_operands(
                tensor_map,
                target,
                caps,
                options.effective_admit(program.admit),
                &effective_precision,
                options.effective_admit_quantized_act_i8(program.admit),
                &[x_tid, w_tid],
                &w_fmt,
                roofline,
                k_matches_physical,
                &options.physics,
                1,
                n_tiles_est,
                k_est,
            )
            .ok()?;

            let (tile_m, tile_n, tile_k, pipe_stages, use_cp_async, streaming_loads, smem_swizzle) =
                super::extract::contraction_tile_params(&selection, &w_fmt, target, caps);

            let mut for_stmt_ids = Vec::new();
            collect_all_ids(for_sid, for_stmt, &mut for_stmt_ids);
            let for_id_set: HashSet<StmtId> = for_stmt_ids.iter().copied().collect();
            let epilogue_stmt_ids: Vec<StmtId> = stmts
                .iter()
                .copied()
                .filter(|sid| !for_id_set.contains(sid) && !stripped_outer_ids.contains(sid))
                .collect();
            if epilogue_stmt_ids.is_empty() {
                return None;
            }

            let acc_vid = carries[0].0;
            let mut contract_domains = vec![*domain];
            collect_block_domains(body, &mut contract_domains);
            let contract_domain_set: HashSet<WorkDomainId> =
                contract_domains.iter().copied().collect();
            let epilogue_domains: Vec<WorkDomainId> = st
                .fusion_stage
                .node
                .work_domains
                .iter()
                .copied()
                .filter(|d| !contract_domain_set.contains(d))
                .collect();

            let is_2d_mma_tile =
                recipes.iter().any(|(_, r)| r.mma().is_some()) && tile_m > 1 && tile_n > 1;
            let contract_grid = if is_2d_mma_tile {
                DispatchGrid::Direct([
                    SymExpr::CeilDiv(
                        Box::new(st.outer_parallel[1].extent.clone()),
                        Box::new(SymExpr::Const(i64::from(tile_n))),
                    ),
                    SymExpr::CeilDiv(
                        Box::new(st.outer_parallel[0].extent.clone()),
                        Box::new(SymExpr::Const(i64::from(tile_m))),
                    ),
                    SymExpr::Const(1),
                ])
            } else {
                DispatchGrid::Direct([
                    st.outer_parallel[1].extent.clone(),
                    st.outer_parallel[0].extent.clone(),
                    SymExpr::Const(1),
                ])
            };

            let mut contract_reads_tensors = HashSet::new();
            contract_reads_tensors.insert(x_tid);
            contract_reads_tensors.insert(w_tid);
            let mut contract_writes_vals = HashSet::new();
            contract_writes_vals.insert(acc_vid);

            let mut contract_fs = st.fusion_stage.clone();
            contract_fs.node = ScheduledNode {
                kind: ScheduledNodeKind::Contract {
                    stmts: for_stmt_ids,
                    recipes,
                    tile_m,
                    tile_n,
                    tile_k,
                    stages: pipe_stages,
                    use_cp_async,
                    streaming_loads,
                    smem_swizzle,
                },
                work_domains: contract_domains,
                mapping: st.fusion_stage.node.mapping,
                outputs: Vec::new(),
            };
            contract_fs.access = StageAccess::Root;
            contract_fs.output_tile_extent = tile_n.max(1);
            contract_fs.split_k = options.split_k;

            let contract_stage = ExtractedStage {
                fusion_stage: contract_fs,
                grid: contract_grid,
                outer_parallel: st.outer_parallel.clone(),
                has_inner_loop: true,
                delegated_inner_parallel_axes: Vec::new(),
                writes_loop_local_scratch: false,
                contraction_selection: Some(selection),
                reads_tensors: contract_reads_tensors,
                writes_tensors: HashSet::new(),
                reads_vals: st.reads_vals.clone(),
                writes_vals: contract_writes_vals,
                has_observable_effect: false,
                primary_output_val: Some(acc_vid),
                primary_output_tensor: None,
                is_reduction: true,
            };

            let mut epi_reads_vals = HashSet::new();
            let mut epi_writes_vals = HashSet::new();
            let mut epi_reads_tensors = HashSet::new();
            let mut epi_writes_tensors = HashSet::new();
            for &(_, s) in &roots[1..] {
                collect_stmt_io(
                    s,
                    &mut epi_reads_vals,
                    &mut epi_writes_vals,
                    &mut epi_reads_tensors,
                    &mut epi_writes_tensors,
                );
            }
            epi_reads_vals.insert(acc_vid);
            for v in &epi_writes_vals {
                epi_reads_vals.remove(v);
            }

            let mut epilogue_fs = st.fusion_stage.clone();
            epilogue_fs.node = ScheduledNode {
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: epilogue_stmt_ids,
                    parallel_output_axes: parallel_output_axes.clone(),
                },
                work_domains: epilogue_domains,
                mapping: st.fusion_stage.node.mapping,
                outputs: Vec::new(),
            };
            epilogue_fs.access = StageAccess::Root;
            epilogue_fs.split_k = 1;

            let epilogue_stage = ExtractedStage {
                fusion_stage: epilogue_fs,
                grid: DispatchGrid::Direct([
                    st.outer_parallel[1].extent.clone(),
                    st.outer_parallel[0].extent.clone(),
                    SymExpr::Const(1),
                ]),
                outer_parallel: st.outer_parallel.clone(),
                has_inner_loop: false,
                delegated_inner_parallel_axes: Vec::new(),
                writes_loop_local_scratch: st.writes_loop_local_scratch,
                contraction_selection: None,
                reads_tensors: epi_reads_tensors,
                writes_tensors: epi_writes_tensors,
                reads_vals: epi_reads_vals,
                writes_vals: epi_writes_vals,
                has_observable_effect: st.has_observable_effect,
                primary_output_val: None,
                primary_output_tensor: st.primary_output_tensor,
                is_reduction: false,
            };

            Some((contract_stage, epilogue_stage))
        })();

        if let Some((c_stage, e_stage)) = promoted_pair {
            out.push(c_stage);
            out.push(e_stage);
        } else {
            out.push(st.clone());
        }
    }
    Ok(out)
}

/// Detects a sequential-outer launch (`outer_parallel.is_empty()`) whose every
/// memory write lives inside a single inner `parallel for` axis `inner_ax`
/// (e.g. `append_rows_k8v4` `for layer -> for row -> if dest >= 0 -> for head in 0..KV`
/// or `attention_decode_k8v4` trailing history copy), where:
/// - `inner_ext` is non-trivial and dispatch-resolvable,
/// - all external/outer-owned tensor accesses inside `body` are disjoint along `inner_ax`,
/// - no enclosing loop bound or `If` condition reads any tensor written inside `body`,
/// - `body` has inner CTA-cooperative loops and no `Atomic`/`Repack`.
fn inner_parallel_cta_coop_axis(
    launch: &FusedLaunch,
    stages: &[ExtractedStage],
    effective_admit: AdmitContract,
    stmt_map: &HashMap<StmtId, &Stmt>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<(AxisId, SymExpr)> {
    let mut compute_idx: Option<usize> = None;
    for &idx in &launch.stage_indices {
        let st = &stages[idx];
        if is_pure_scalar_stage(st) {
            continue;
        }
        if compute_idx.is_some() || !st.outer_parallel.is_empty() {
            return None;
        }
        compute_idx = Some(idx);
    }
    let st = &stages[compute_idx?];

    let root_stmts: Vec<&Stmt> = match &st.fusion_stage.node.kind {
        ScheduledNodeKind::ControlOrScalar { block } => {
            block.stmts.iter().map(|(_, s)| s).collect()
        }
        ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes,
        } if parallel_output_axes.is_empty() => {
            let mut nested: HashSet<StmtId> = HashSet::new();
            fn collect_n(s: &Stmt, out: &mut HashSet<StmtId>) {
                match s {
                    Stmt::For { body, .. } => {
                        for (sid, cs) in &body.stmts {
                            out.insert(*sid);
                            collect_n(cs, out);
                        }
                    }
                    Stmt::While {
                        cond_block, body, ..
                    } => {
                        for (sid, cs) in &cond_block.stmts {
                            out.insert(*sid);
                            collect_n(cs, out);
                        }
                        for (sid, cs) in &body.stmts {
                            out.insert(*sid);
                            collect_n(cs, out);
                        }
                    }
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        for (sid, cs) in &then_block.stmts {
                            out.insert(*sid);
                            collect_n(cs, out);
                        }
                        for (sid, cs) in &else_block.stmts {
                            out.insert(*sid);
                            collect_n(cs, out);
                        }
                    }
                    _ => {}
                }
            }
            for sid in stmts {
                let s = stmt_map.get(sid)?;
                collect_n(s, &mut nested);
            }
            stmts
                .iter()
                .filter(|sid| !nested.contains(sid))
                .map(|sid| *stmt_map.get(sid).unwrap())
                .collect()
        }
        _ => return None,
    };

    let mut found: Option<(AxisId, SymExpr, &Block)> = None;
    let mut outer_read_tensors: HashSet<TensorId> = HashSet::new();
    fn find_inner_par<'a>(
        stmts: &[&'a Stmt],
        found: &mut Option<(AxisId, SymExpr, &'a Block)>,
        outer_reads: &mut HashSet<TensorId>,
    ) -> bool {
        for &stmt in stmts {
            match stmt {
                Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } | Stmt::While { .. } => {
                    return false;
                }
                Stmt::Load { tensor, .. } => {
                    outer_reads.insert(*tensor);
                }
                Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    parallel,
                    carries,
                    body,
                    ..
                } => {
                    if *parallel
                        && carries.is_empty()
                        && matches!(start, SymExpr::Const(0))
                        && matches!(step, SymExpr::Const(1))
                    {
                        if found.is_some() {
                            return false;
                        }
                        *found = Some((*axis, end.clone(), body));
                    } else if carries.is_empty() {
                        let inner: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                        if !find_inner_par(&inner, found, outer_reads) {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    let t: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                    let e: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                    if !find_inner_par(&t, found, outer_reads)
                        || !find_inner_par(&e, found, outer_reads)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    if !find_inner_par(&root_stmts, &mut found, &mut outer_read_tensors) {
        return None;
    }
    let (inner_ax, inner_ext, inner_body) = found?;
    if matches!(inner_ext, SymExpr::Const(1))
        || !sym_expr_dispatch_resolvable(&inner_ext, tensor_map)
    {
        return None;
    }

    let reduction_order = ReductionOrder::from_admit(effective_admit);
    let mut has_coop_inner = false;
    let mut written_external: HashMap<TensorId, usize> = HashMap::new();
    let mut body_writes: HashSet<TensorId> = HashSet::new();
    fn check_inner_body(
        block: &Block,
        inner_ax: AxisId,
        reduction_order: ReductionOrder,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        has_coop_inner: &mut bool,
        written_external: &mut HashMap<TensorId, usize>,
        body_writes: &mut HashSet<TensorId>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Atomic { .. } | Stmt::Repack { .. } => return false,
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    body_writes.insert(*tensor);
                    let is_local_scratch = tensor_map
                        .get(tensor)
                        .is_some_and(|d| d.role == TensorRole::Scratch);
                    if !is_local_scratch {
                        let Some(pos) = indices
                            .iter()
                            .position(|ix| matches!(ix, PureExpr::Axis(a) if *a == inner_ax))
                        else {
                            return false;
                        };
                        if let Some(&prev) = written_external.get(tensor) {
                            if prev != pos {
                                return false;
                            }
                        } else {
                            written_external.insert(*tensor, pos);
                        }
                    }
                }
                Stmt::For {
                    end,
                    parallel,
                    carries,
                    body,
                    ..
                } => {
                    let carry_coop = !carries.is_empty()
                        && !matches!(end, SymExpr::Const(1))
                        && carries.iter().all(|(_, dt, _, _)| {
                            matches!(dt, DType::I32 | DType::U32)
                                || (*dt == DType::F32
                                    && reduction_order.allows_float_reassociation())
                        });
                    if (*parallel && carries.is_empty() && !matches!(end, SymExpr::Const(1)))
                        || carry_coop
                    {
                        *has_coop_inner = true;
                    }
                    if !check_inner_body(
                        body,
                        inner_ax,
                        reduction_order,
                        tensor_map,
                        has_coop_inner,
                        written_external,
                        body_writes,
                    ) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_inner_body(
                        then_block,
                        inner_ax,
                        reduction_order,
                        tensor_map,
                        has_coop_inner,
                        written_external,
                        body_writes,
                    ) || !check_inner_body(
                        else_block,
                        inner_ax,
                        reduction_order,
                        tensor_map,
                        has_coop_inner,
                        written_external,
                        body_writes,
                    ) {
                        return false;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if !check_inner_body(
                        cond_block,
                        inner_ax,
                        reduction_order,
                        tensor_map,
                        has_coop_inner,
                        written_external,
                        body_writes,
                    ) || !check_inner_body(
                        body,
                        inner_ax,
                        reduction_order,
                        tensor_map,
                        has_coop_inner,
                        written_external,
                        body_writes,
                    ) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    if !check_inner_body(
        inner_body,
        inner_ax,
        reduction_order,
        tensor_map,
        &mut has_coop_inner,
        &mut written_external,
        &mut body_writes,
    ) || !has_coop_inner
        || written_external.is_empty()
    {
        return None;
    }
    if outer_read_tensors.iter().any(|t| body_writes.contains(t)) {
        return None;
    }

    // Ensure no load in `inner_body` reads a different `inner_ax` of any written external tensor.
    fn check_no_cross_ext_reads(
        block: &Block,
        inner_ax: AxisId,
        written_external: &HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    if let Some(&pos) = written_external.get(tensor) {
                        if !matches!(indices.get(pos), Some(PureExpr::Axis(a)) if *a == inner_ax) {
                            return false;
                        }
                    }
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    if !check_no_cross_ext_reads(body, inner_ax, written_external) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_no_cross_ext_reads(then_block, inner_ax, written_external)
                        || !check_no_cross_ext_reads(else_block, inner_ax, written_external)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
    if !check_no_cross_ext_reads(inner_body, inner_ax, &written_external) {
        return None;
    }

    Some((inner_ax, inner_ext))
}

/// Find a common non-trivial, dispatch-resolvable extent `N` among a
/// `Promoted2dDelegated` stage's `delegated_inner_parallel_axes` whose bodies
/// contain F32 associative reduction loops (`for k in 0..K_dim`).
///
/// Used to promote `[M, K, 1]` delegated launches (e.g. `routed_gate_up`,
/// `routed_down`) to `grid = [CeilDiv(N, warps_per_cta), K, M]` with each
/// `N`-extent delegated axis bound as `AxisBinding::WarpTiled`.
fn find_warp_tiled_delegated_extent(
    st: &ExtractedStage,
    program: &LoopProgram,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    external_tensors: &HashSet<TensorId>,
) -> Option<(SymExpr, Vec<AxisId>)> {
    if st.delegated_inner_parallel_axes.is_empty() {
        return None;
    }
    let mut axis_for_stmts: HashMap<AxisId, (&SymExpr, &SymExpr, &Block)> = HashMap::new();
    fn collect_fors<'a>(
        block: &'a Block,
        out: &mut HashMap<AxisId, (&'a SymExpr, &'a SymExpr, &'a Block)>,
    ) {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::For {
                    axis,
                    start,
                    step,
                    body,
                    ..
                } => {
                    out.insert(*axis, (start, step, body));
                    collect_fors(body, out);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_fors(cond_block, out);
                    collect_fors(body, out);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_fors(then_block, out);
                    collect_fors(else_block, out);
                }
                _ => {}
            }
        }
    }
    collect_fors(&program.body, &mut axis_for_stmts);

    fn pure_mentions_axis(expr: &PureExpr, target: AxisId) -> bool {
        match expr {
            PureExpr::Axis(ax) => *ax == target,
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => pure_mentions_axis(arg, target),
            PureExpr::Binary { lhs, rhs, .. } => {
                pure_mentions_axis(lhs, target) || pure_mentions_axis(rhs, target)
            }
            PureExpr::Fma { a, b, c, .. } => {
                pure_mentions_axis(a, target)
                    || pure_mentions_axis(b, target)
                    || pure_mentions_axis(c, target)
            }
            PureExpr::Math { args, .. } => args.iter().any(|a| pure_mentions_axis(a, target)),
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                pure_mentions_axis(cond, target)
                    || pure_mentions_axis(then_val, target)
                    || pure_mentions_axis(else_val, target)
            }
            PureExpr::Const(_) | PureExpr::Extent { .. } | PureExpr::Val(_) => false,
        }
    }

    fn collect_scratch_accesses(
        block: &Block,
        loop_axis: AxisId,
        tensor_map: &HashMap<TensorId, &TensorDecl>,
        writes: &mut HashSet<TensorId>,
        cross_axis_reads: &mut HashSet<TensorId>,
    ) {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store { tensor, .. } => {
                    if tensor_map
                        .get(tensor)
                        .is_some_and(|d| d.role == TensorRole::Scratch)
                    {
                        writes.insert(*tensor);
                    }
                }
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    if tensor_map
                        .get(tensor)
                        .is_some_and(|d| d.role == TensorRole::Scratch)
                    {
                        let same_axis = indices
                            .iter()
                            .any(|idx| pure_mentions_axis(idx, loop_axis));
                        if !same_axis {
                            cross_axis_reads.insert(*tensor);
                        }
                    }
                }
                Stmt::For { body, .. } => {
                    collect_scratch_accesses(body, loop_axis, tensor_map, writes, cross_axis_reads);
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_scratch_accesses(
                        cond_block,
                        loop_axis,
                        tensor_map,
                        writes,
                        cross_axis_reads,
                    );
                    collect_scratch_accesses(body, loop_axis, tensor_map, writes, cross_axis_reads);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_scratch_accesses(
                        then_block,
                        loop_axis,
                        tensor_map,
                        writes,
                        cross_axis_reads,
                    );
                    collect_scratch_accesses(
                        else_block,
                        loop_axis,
                        tensor_map,
                        writes,
                        cross_axis_reads,
                    );
                }
                _ => {}
            }
        }
    }

    fn scan_delegated_body(
        block: &Block,
        has_f32_reduce: &mut bool,
        has_forbidden: &mut bool,
    ) {
        if *has_forbidden {
            return;
        }
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Atomic { .. } | Stmt::Repack { .. } | Stmt::While { .. } => {
                    *has_forbidden = true;
                    return;
                }
                Stmt::For {
                    end,
                    carries,
                    body,
                    ..
                } => {
                    if !carries.is_empty()
                        && !matches!(end, SymExpr::Const(c) if *c <= 8)
                        && carries.iter().all(|(_, dt, _, _)| *dt == DType::F32)
                    {
                        *has_f32_reduce = true;
                    }
                    scan_delegated_body(body, has_f32_reduce, has_forbidden);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    scan_delegated_body(then_block, has_f32_reduce, has_forbidden);
                    scan_delegated_body(else_block, has_f32_reduce, has_forbidden);
                }
                _ => {}
            }
        }
    }

    // Collect scratch tensors that any delegated loop reads at a different
    // axis (e.g. `for column in 0..H { for feature in 0..F { down_row[feature] } }`).
    // Any delegated producer of such a scratch tensor MUST remain CTA-full
    // (`ThreadStrided`), never `WarpTiled`, even when its extent equals `N`.
    let mut cross_axis_read_scratch: HashSet<TensorId> = HashSet::new();
    let mut writes_by_axis: HashMap<AxisId, HashSet<TensorId>> = HashMap::new();
    for (ax, _) in &st.delegated_inner_parallel_axes {
        let Some((_, _, body)) = axis_for_stmts.get(ax) else {
            return None;
        };
        let mut writes = HashSet::new();
        collect_scratch_accesses(body, *ax, tensor_map, &mut writes, &mut cross_axis_read_scratch);
        writes_by_axis.insert(*ax, writes);
    }

    let mut target_ext: Option<SymExpr> = None;
    let mut reduce_axes: HashSet<AxisId> = HashSet::new();
    for (ax, ext) in &st.delegated_inner_parallel_axes {
        let Some((start, step, body)) = axis_for_stmts.get(ax) else {
            return None;
        };
        let mut has_f32_reduce = false;
        let mut has_forbidden = false;
        scan_delegated_body(body, &mut has_f32_reduce, &mut has_forbidden);
        if has_forbidden {
            return None;
        }
        if has_f32_reduce {
            let writes_cross_read_scratch = writes_by_axis
                .get(ax)
                .is_some_and(|ws| ws.iter().any(|t| cross_axis_read_scratch.contains(t)));
            if writes_cross_read_scratch
                || !matches!(start, SymExpr::Const(0))
                || !matches!(step, SymExpr::Const(1))
                || matches!(ext, SymExpr::Const(c) if *c <= 1)
                || !sym_expr_dispatch_resolvable(ext, tensor_map)
            {
                return None;
            }
            if let Some(prev) = &target_ext {
                if prev != ext {
                    return None;
                }
            } else {
                target_ext = Some(ext.clone());
            }
            reduce_axes.insert(*ax);
        }
    }
    let n_ext = target_ext?;

    // Every delegated axis sharing extent `n_ext` that does NOT produce a
    // cross-axis-read scratch tensor is warp-tiled alongside the reduction axes
    // (e.g. elementwise `glu` and output copy in `routed_gate_up`). Producers of
    // cross-axis-read scratch (e.g. `down_row` fill when `F == H`) stay
    // `ThreadStrided` so every CTA populates the full scratch row before the
    // barrier.
    let mut warp_tiled_axes: Vec<AxisId> = Vec::new();
    for (ax, ext) in &st.delegated_inner_parallel_axes {
        if *ext == n_ext {
            let writes_cross_read_scratch = writes_by_axis
                .get(ax)
                .is_some_and(|ws| ws.iter().any(|t| cross_axis_read_scratch.contains(t)));
            if writes_cross_read_scratch {
                if reduce_axes.contains(ax) {
                    return None;
                }
                continue;
            }
            let Some((start, step, _)) = axis_for_stmts.get(ax) else {
                return None;
            };
            if !matches!(start, SymExpr::Const(0)) || !matches!(step, SymExpr::Const(1)) {
                return None;
            }
            warp_tiled_axes.push(*ax);
        }
    }
    // Because `Promoted2dWarpTiled` distributes `n_ext` across CTAs with no cross-CTA
    // barrier between sibling delegated loops, any intermediate tensor written by one
    // sibling delegated loop and accessed (read or written) by another must:
    //   1. Only be shared between sibling loops that are BOTH warp-tiled, and
    //   2. Be accessed at the exact same `(outer_0, outer_1, inner_f)` coordinate
    //      (with bare `PureExpr::Axis(f_ax)` at the same index position(s), at least one,
    //      and identical non-`f` index expressions across all accesses).
    #[derive(Default)]
    struct LoopTensorAccess<'a> {
        writes: HashSet<TensorId>,
        reads: HashSet<TensorId>,
        accesses: HashMap<TensorId, Vec<&'a [PureExpr]>>,
        unsafe_tensors: HashSet<TensorId>,
    }
    fn collect_loop_accesses<'a>(block: &'a Block, out: &mut LoopTensorAccess<'a>) {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    out.writes.insert(*tensor);
                    out.accesses.entry(*tensor).or_default().push(indices);
                }
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    out.reads.insert(*tensor);
                    out.accesses.entry(*tensor).or_default().push(indices);
                }
                Stmt::Atomic { tensor, .. } => {
                    out.writes.insert(*tensor);
                    out.reads.insert(*tensor);
                    out.unsafe_tensors.insert(*tensor);
                }
                Stmt::Repack { src, dst, .. } => {
                    out.reads.insert(*src);
                    out.writes.insert(*dst);
                    out.unsafe_tensors.insert(*src);
                    out.unsafe_tensors.insert(*dst);
                }
                Stmt::For { body, .. } => collect_loop_accesses(body, out),
                Stmt::While {
                    cond_block, body, ..
                } => {
                    collect_loop_accesses(cond_block, out);
                    collect_loop_accesses(body, out);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_loop_accesses(then_block, out);
                    collect_loop_accesses(else_block, out);
                }
                _ => {}
            }
        }
    }
    fn normalize_coord_for_f(indices: &[PureExpr], f_ax: AxisId) -> Option<Vec<Option<PureExpr>>> {
        let mut saw_f = false;
        let mut norm = Vec::with_capacity(indices.len());
        for ix in indices {
            if matches!(ix, PureExpr::Axis(a) if *a == f_ax) {
                saw_f = true;
                norm.push(None);
            } else {
                norm.push(Some(ix.clone()));
            }
        }
        saw_f.then_some(norm)
    }

    let cta_outer_axes: Vec<AxisId> = st.outer_parallel.iter().map(|ax| ax.axis).collect();
    let is_cta_private_scratch = |tid: TensorId| -> bool {
        !external_tensors.contains(&tid)
            && crate::scratch::scratch_is_cta_private_under_axes(program, tid, &cta_outer_axes)
    };

    let mut sibling_accesses: Vec<(AxisId, bool, LoopTensorAccess<'_>)> = Vec::new();
    let mut n_ext_writes: HashSet<TensorId> = HashSet::new();
    let mut non_tiled_written_scratch: HashSet<TensorId> = HashSet::new();
    let mut seen_accessed_scratch: HashSet<TensorId> = HashSet::new();
    for (ax, _) in &st.delegated_inner_parallel_axes {
        let Some((_, _, body)) = axis_for_stmts.get(ax) else {
            return None;
        };
        let mut acc = LoopTensorAccess::default();
        collect_loop_accesses(body, &mut acc);
        let is_n = warp_tiled_axes.contains(ax);
        if is_n {
            n_ext_writes.extend(acc.writes.iter().copied());
        } else {
            // Every CTA along `grid.x = CeilDiv(N, warps_per_cta)` re-executes
            // non-`n_ext` sibling loops in full. Require non-tiled sibling work
            // to be pure or to write exclusively strictly CTA-private `Scratch`
            // storage (`PerCta` / CTA-local `Shared`, single-launch loop-local
            // under `outer_0`/`outer_1`, never shared global scratch, never
            // read-modify-write or atomic/repack, and written at most once /
            // never overwritten after an earlier reader or writer).
            for tid in &acc.writes {
                if !is_cta_private_scratch(*tid)
                    || acc.reads.contains(tid)
                    || acc.unsafe_tensors.contains(tid)
                    || !non_tiled_written_scratch.insert(*tid)
                    || seen_accessed_scratch.contains(tid)
                {
                    return None;
                }
            }
        }
        seen_accessed_scratch.extend(acc.reads.iter().copied());
        seen_accessed_scratch.extend(acc.writes.iter().copied());
        sibling_accesses.push((*ax, is_n, acc));
    }

    // Any tensor written by this stage outside a warp-tiled delegated loop
    // also executes once per X CTA and must therefore be strictly CTA-private
    // `Scratch` (not shared global cross-launch or unprivatized scratch).
    for tid in &st.writes_tensors {
        if !n_ext_writes.contains(tid) && !is_cta_private_scratch(*tid) {
            return None;
        }
    }

    for i in 0..sibling_accesses.len() {
        for j in (i + 1)..sibling_accesses.len() {
            let (ax_i, is_n_i, acc_i) = &sibling_accesses[i];
            let (ax_j, is_n_j, acc_j) = &sibling_accesses[j];
            let n_ext_written_shared: Vec<TensorId> = acc_i
                .writes
                .iter()
                .filter(|t| *is_n_i && (acc_j.reads.contains(*t) || acc_j.writes.contains(*t)))
                .chain(
                    acc_j
                        .writes
                        .iter()
                        .filter(|t| *is_n_j && (acc_i.reads.contains(*t) || acc_i.writes.contains(*t))),
                )
                .copied()
                .collect();
            for tid in n_ext_written_shared {
                if !*is_n_i || !*is_n_j {
                    return None;
                }
                if acc_i.unsafe_tensors.contains(&tid) || acc_j.unsafe_tensors.contains(&tid) {
                    return None;
                }
                let Some(idx_list_i) = acc_i.accesses.get(&tid) else {
                    return None;
                };
                let Some(idx_list_j) = acc_j.accesses.get(&tid) else {
                    return None;
                };
                let mut canonical: Option<Vec<Option<PureExpr>>> = None;
                for indices in idx_list_i {
                    let norm = normalize_coord_for_f(indices, *ax_i)?;
                    if let Some(ref prev) = canonical {
                        if *prev != norm {
                            return None;
                        }
                    } else {
                        canonical = Some(norm);
                    }
                }
                let expected = canonical?;
                for indices in idx_list_j {
                    let norm = normalize_coord_for_f(indices, *ax_j)?;
                    if norm != expected {
                        return None;
                    }
                }
            }
        }
    }

    if warp_tiled_axes.is_empty() {
        return None;
    }
    Some((n_ext, warp_tiled_axes))
}

/// Returns `true` iff every `Stmt::For` strictly inside a launch's outer parallel
/// axes is a small/non-cooperative scalar loop (either static trip count `<= 8`
/// or a flat, store-free integer-carry bit-unpack loop), with no `While`, `Atomic`,
/// or `Repack`. Such launches are strictly better tiled 1-thread-per-output-element
/// (`Tiled1dLeaf` / `Tiled2dLeaf`, zero barriers) than given 128–512 cooperating
/// threads per element.
fn launch_only_has_small_inner_loops(
    launch: &FusedLaunch,
    stmt_map: &HashMap<StmtId, &Stmt>,
    subgroup_size: u32,
) -> bool {
    let small_inner_trip_limit: i64 = i64::from(subgroup_size.min(9) - 1);

    fn block_has_loop_or_store(block: &Block) -> bool {
        block.stmts.iter().any(|(_, s)| match s {
            Stmt::For { .. } | Stmt::While { .. } | Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => block_has_loop_or_store(then_block) || block_has_loop_or_store(else_block),
            _ => false,
        })
    }

    fn check_stmt(
        stmt: &Stmt,
        outer_axes: &[AxisId],
        small_inner_trip_limit: i64,
        saw_inner_loop: &mut bool,
    ) -> bool {
        match stmt {
            Stmt::While { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => false,
            Stmt::For {
                axis,
                start,
                end,
                carries,
                body,
                ..
            } => {
                if !outer_axes.contains(axis) {
                    *saw_inner_loop = true;
                    let is_const_small = matches!(
                        (start, end),
                        (SymExpr::Const(0), SymExpr::Const(c)) if *c <= small_inner_trip_limit
                    );
                    let is_flat_int_carry = !carries.is_empty()
                        && carries
                            .iter()
                            .all(|(_, dt, _, _)| matches!(dt, DType::I32 | DType::U32))
                        && !block_has_loop_or_store(body);
                    if !is_const_small && !is_flat_int_carry {
                        return false;
                    }
                }
                body.stmts
                    .iter()
                    .all(|(_, s)| check_stmt(s, outer_axes, small_inner_trip_limit, saw_inner_loop))
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block
                    .stmts
                    .iter()
                    .all(|(_, s)| check_stmt(s, outer_axes, small_inner_trip_limit, saw_inner_loop))
                    && else_block
                        .stmts
                        .iter()
                        .all(|(_, s)| check_stmt(s, outer_axes, small_inner_trip_limit, saw_inner_loop))
            }
            _ => true,
        }
    }

    let mut saw_inner_loop = false;
    let mut saw_exact = false;
    for node in &launch.graph.nodes {
        let ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes,
        } = &node.kind
        else {
            if matches!(node.kind, ScheduledNodeKind::ControlOrScalar { .. }) {
                continue;
            }
            return false;
        };
        saw_exact = true;
        let outer_axes: Vec<AxisId> = parallel_output_axes.iter().map(|&a| AxisId(a)).collect();
        for sid in stmts {
            let Some(stmt) = stmt_map.get(sid) else {
                return false;
            };
            if !check_stmt(stmt, &outer_axes, small_inner_trip_limit, &mut saw_inner_loop) {
                return false;
            }
        }
    }
    saw_exact && saw_inner_loop
}

/// Returns `true` iff a single-stage 1D `ExactOrderedParallelOut` launch iterates
/// its outer parallel axis as the contiguous last axis (`pos == rank - 1`, `rank >= 2`)
/// of every written tensor, with no `While`/`Atomic`/`Repack` and no direct top-level
/// carry-reduction loop immediately under `outer_ax`. Tiling 1 thread per contiguous
/// element (`Tiled1dLeaf`) gives 100% coalesced warp loads and 256x fewer CTAs than
/// launching 1 multi-warp CTA per channel (e.g. `causal_short_conv` with dynamic `CH`).
fn launch_1d_contiguous_leaf_without_top_reduction(
    stage: &ExtractedStage,
    stmt_map: &HashMap<StmtId, &Stmt>,
    tensor_map: &HashMap<TensorId, &seismic_loop_ir::TensorDecl>,
) -> bool {
    let ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } = &stage.fusion_stage.node.kind
    else {
        return false;
    };
    if stage.outer_parallel.len() != 1 || stage.writes_tensors.is_empty() {
        return false;
    }
    let outer_ax = stage.outer_parallel[0].axis;

    // Every written tensor must have rank >= 2 and be indexed by `outer_ax` at its
    // contiguous last axis (`rank - 1`).
    for &tid in &stage.writes_tensors {
        let Some(decl) = tensor_map.get(&tid) else {
            return false;
        };
        let rank = decl.view.extents.len();
        if rank < 2 {
            return false;
        }
        if stage_tensor_access_axis_pos(stmts, stmt_map, tid, outer_ax) != Some(rank - 1) {
            return false;
        }
    }

    fn has_forbidden_effect(stmt: &Stmt) -> bool {
        match stmt {
            Stmt::While { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
            Stmt::For { body, .. } => body.stmts.iter().any(|(_, s)| has_forbidden_effect(s)),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block.stmts.iter().any(|(_, s)| has_forbidden_effect(s))
                    || else_block.stmts.iter().any(|(_, s)| has_forbidden_effect(s))
            }
            _ => false,
        }
    }

    fn has_top_level_carry_loop(stmt: &Stmt, outer_ax: AxisId, inside_outer: bool) -> bool {
        match stmt {
            Stmt::For {
                axis,
                carries,
                body,
                ..
            } => {
                if *axis == outer_ax {
                    body.stmts
                        .iter()
                        .any(|(_, s)| has_top_level_carry_loop(s, outer_ax, true))
                } else if inside_outer {
                    !carries.is_empty()
                } else {
                    body.stmts
                        .iter()
                        .any(|(_, s)| has_top_level_carry_loop(s, outer_ax, false))
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block
                    .stmts
                    .iter()
                    .any(|(_, s)| has_top_level_carry_loop(s, outer_ax, inside_outer))
                    || else_block
                        .stmts
                        .iter()
                        .any(|(_, s)| has_top_level_carry_loop(s, outer_ax, inside_outer))
            }
            _ => false,
        }
    }

    for sid in stmts {
        let Some(stmt) = stmt_map.get(sid) else {
            return false;
        };
        if has_forbidden_effect(stmt) || has_top_level_carry_loop(stmt, outer_ax, false) {
            return false;
        }
    }
    true
}

/// True iff every `ExactOrderedParallelOut` node in `launch` has inner loops
/// whose body is a per-element serial scan (e.g., short-conv / recurrent state
/// update over `slot`/`row`/`tap` per channel) rather than a top-level parallel
/// or CTA-reducible inner loop:
/// - no `While`, `Atomic`, or `Repack` statements,
/// - no inner `For { parallel: true, .. }` loops,
/// - every inner `For { carries: non-empty, .. }` loop is nested inside an
///   enclosing non-parallel, carry-free serial loop that executes `Stmt::Store`.
///
/// When `outer_parallel[0]` is a non-batch channel/feature dimension, running a
/// 512-thread CTA per channel wastes `511/512` threads on the serial outer loop
/// and inserts workgroup barriers inside the per-row store loop; thread-tiling
/// `outer_parallel[0]` via `Tiled1dLeaf` eliminates all barriers and coalesces
/// channel accesses across warps.
fn launch_has_only_nested_serial_inner_loops(
    launch: &FusedLaunch,
    stmt_map: &HashMap<StmtId, &Stmt>,
) -> bool {
    fn block_has_store(block: &Block) -> bool {
        block.stmts.iter().any(|(_, s)| match s {
            Stmt::Store { .. } => true,
            Stmt::For { body, .. } => block_has_store(body),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => block_has_store(then_block) || block_has_store(else_block),
            _ => false,
        })
    }

    fn check_stmt(
        stmt: &Stmt,
        outer_axes: &[AxisId],
        inside_serial_store_loop: bool,
        saw_inner_loop: &mut bool,
    ) -> bool {
        match stmt {
            Stmt::While { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } => false,
            Stmt::For {
                axis,
                parallel,
                carries,
                body,
                ..
            } => {
                let next_inside = if !outer_axes.contains(axis) {
                    if *parallel {
                        return false;
                    }
                    *saw_inner_loop = true;
                    if !carries.is_empty() && !inside_serial_store_loop {
                        return false;
                    }
                    inside_serial_store_loop || (carries.is_empty() && block_has_store(body))
                } else {
                    inside_serial_store_loop
                };
                body.stmts
                    .iter()
                    .all(|(_, s)| check_stmt(s, outer_axes, next_inside, saw_inner_loop))
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block
                    .stmts
                    .iter()
                    .all(|(_, s)| check_stmt(s, outer_axes, inside_serial_store_loop, saw_inner_loop))
                    && else_block.stmts.iter().all(|(_, s)| {
                        check_stmt(s, outer_axes, inside_serial_store_loop, saw_inner_loop)
                    })
            }
            _ => true,
        }
    }

    let mut saw_inner_loop = false;
    let mut saw_exact = false;
    for node in &launch.graph.nodes {
        let ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes,
        } = &node.kind
        else {
            if matches!(node.kind, ScheduledNodeKind::ControlOrScalar { .. }) {
                continue;
            }
            return false;
        };
        saw_exact = true;
        let outer_axes: Vec<AxisId> = parallel_output_axes.iter().map(|&a| AxisId(a)).collect();
        for sid in stmts {
            let Some(stmt) = stmt_map.get(sid) else {
                return false;
            };
            if !check_stmt(stmt, &outer_axes, false, &mut saw_inner_loop) {
                return false;
            }
        }
    }
    saw_exact && saw_inner_loop
}

/// Single-owner MRW trivial-store detector: returns the owning non-MMA
/// `Contract` stage index iff `store_idx` is a trivial 1-stmt identity store
/// whose sole SSA input is produced by that contract.
fn trivial_store_owner_contract_in_stages(
    stages: &[ExtractedStage],
    stmt_map: &HashMap<StmtId, &Stmt>,
    store_idx: usize,
) -> Option<usize> {
    let store = &stages[store_idx];
    let ScheduledNodeKind::ExactOrderedParallelOut {
        stmts,
        parallel_output_axes,
    } = &store.fusion_stage.node.kind
    else {
        return None;
    };
    if stmts.len() != 1
        || parallel_output_axes.len() != 2
        || store.has_inner_loop
        || !store.writes_vals.is_empty()
        || store.writes_tensors.len() != 1
        || store.reads_vals.len() != 1
    {
        return None;
    }
    let val = *store.reads_vals.iter().next()?;
    absorbable_trivial_store_tensor(stmts, parallel_output_axes, val, stmt_map)?;
    let mut owner: Option<usize> = None;
    for (i, st) in stages.iter().enumerate() {
        if st.writes_vals.contains(&val) {
            let is_non_mma_contract = matches!(
                &st.fusion_stage.node.kind,
                ScheduledNodeKind::Contract { recipes, .. }
                    if recipes.iter().all(|(_, r)| r.mma().is_none())
            );
            if !is_non_mma_contract || !parallel_extents_match(st, store) {
                return None;
            }
            owner = Some(i);
            break;
        }
    }
    let owner_idx = owner?;
    let consumer_count = stages
        .iter()
        .filter(|st| st.reads_vals.contains(&val))
        .count();
    (consumer_count == 1).then_some(owner_idx)
}

/// Single-owner MRW epilogue register budget shared between preflight
/// (`launch.rs` fusion admission) and MRW emission (`mxx7by #2`): pure-scalar
/// prefix stages and trivial stores absorbed into a co-launched `Contract`
/// cost 0 extra epilogue registers.
fn mrw_extra_epilogue_regs(
    stages: &[ExtractedStage],
    stage_indices: &[usize],
    stmt_map: &HashMap<StmtId, &Stmt>,
) -> u32 {
    let has_non_absorbed_epilogue = stage_indices.iter().any(|&idx| {
        let st = &stages[idx];
        !matches!(st.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. })
            && !is_pure_scalar_stage(st)
            && trivial_store_owner_contract_in_stages(stages, stmt_map, idx)
                .is_none_or(|owner| !stage_indices.contains(&owner))
    });
    if has_non_absorbed_epilogue { 8 } else { 0 }
}

/// When `outer_parallel` has either 1 axis (`[outer_0]`) or leading static unit
/// axes (`extent == Const(1)`, e.g. `for layer in 0..1`) followed by a single
/// active outer axis (`[unit..., outer_active]`), return that active axis.
fn active_single_outer_parallel_axis(outer_parallel: &[OuterParallelLoop]) -> Option<&OuterParallelLoop> {
    if outer_parallel.is_empty() {
        return None;
    }
    let last = outer_parallel.last()?;
    if outer_parallel[..outer_parallel.len() - 1]
        .iter()
        .all(|ax| matches!(ax.extent, SymExpr::Const(1)))
    {
        Some(last)
    } else {
        None
    }
}

/// 1D-outer (or leading-unit + 1D-outer) analog of [`inner_parallel_cta_coop_axis`]:
/// when a single-stage `ExactOrderedParallelOut` launch has a single active outer
/// parallel axis (`outer_active`, e.g. `row in 0..M` in `append_rows_k8v4` or
/// `attention_rel_bias`) and its body contains a scalar preamble followed by a
/// single inner `parallel` loop `inner_ax` (`kv_head in 0..KV`) that holds all
/// memory writes and contains CTA-cooperative inner loops, return
/// `Some((inner_ax, inner_ext))` so the launch promotes `(outer_active, inner_ax)`.
fn inner_parallel_cta_coop_axis_under_1d_outer(
    launch: &FusedLaunch,
    stages: &[ExtractedStage],
    effective_admit: AdmitContract,
    stmt_map: &HashMap<StmtId, &Stmt>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<(AxisId, SymExpr)> {
    let mut compute_idx: Option<usize> = None;
    for &idx in &launch.stage_indices {
        let st = &stages[idx];
        if is_pure_scalar_stage(st) {
            continue;
        }
        if compute_idx.is_some() || active_single_outer_parallel_axis(&st.outer_parallel).is_none() {
            return None;
        }
        compute_idx = Some(idx);
    }
    let st = &stages[compute_idx?];
    let outer0 = active_single_outer_parallel_axis(&st.outer_parallel)?.axis;
    let ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } = &st.fusion_stage.node.kind
    else {
        return None;
    };

    // Locate the body of `outer0`'s `Stmt::For`, or use the stage's top-level
    // peeled body statements directly when `outer0` was already peeled into `outer_parallel`.
    let mut outer_body: Option<&Block> = None;
    for sid in stmts {
        if let Some(Stmt::For { axis, body, .. }) = stmt_map.get(sid) {
            if *axis == outer0 {
                outer_body = Some(body);
                break;
            }
        }
    }
    let root_stmts: Vec<&Stmt> = if let Some(b) = outer_body {
        b.stmts.iter().map(|(_, s)| s).collect()
    } else {
        let direct: Vec<&Stmt> = stmts
            .iter()
            .filter_map(|sid| stmt_map.get(sid).copied())
            .collect();
        if direct.is_empty() {
            return None;
        }
        direct
    };

    let mut found: Option<(AxisId, SymExpr, &Block)> = None;
    let mut outer_read_tensors: HashSet<TensorId> = HashSet::new();
    fn find_inner_par<'a>(
        stmts: &[&'a Stmt],
        found: &mut Option<(AxisId, SymExpr, &'a Block)>,
        outer_reads: &mut HashSet<TensorId>,
    ) -> bool {
        for &stmt in stmts {
            match stmt {
                Stmt::Store { .. } | Stmt::Atomic { .. } | Stmt::Repack { .. } | Stmt::While { .. } => {
                    return false;
                }
                Stmt::Load { tensor, .. } => {
                    outer_reads.insert(*tensor);
                }
                Stmt::For {
                    axis,
                    start,
                    end,
                    step,
                    parallel,
                    carries,
                    body,
                    ..
                } => {
                    if *parallel
                        && carries.is_empty()
                        && matches!(start, SymExpr::Const(0))
                        && matches!(step, SymExpr::Const(1))
                    {
                        if found.is_some() {
                            return false;
                        }
                        *found = Some((*axis, end.clone(), body));
                    } else {
                        // Allow scalar preamble loops (e.g. `for span in 0..R` computing
                        // `total_keys`) as long as they contain no stores/atomics.
                        let inner: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                        if !find_inner_par(&inner, found, outer_reads) {
                            return false;
                        }
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    let t: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                    let e: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                    if !find_inner_par(&t, found, outer_reads)
                        || !find_inner_par(&e, found, outer_reads)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    if !find_inner_par(&root_stmts, &mut found, &mut outer_read_tensors) {
        return None;
    }
    let (inner_ax, inner_ext, inner_body) = found?;
    if matches!(inner_ext, SymExpr::Const(1))
        || !sym_expr_dispatch_resolvable(&inner_ext, tensor_map)
    {
        return None;
    }

    let reduction_order = ReductionOrder::from_admit(effective_admit);
    let mut has_coop_inner = false;
    let mut body_writes: HashSet<TensorId> = HashSet::new();
    fn check_body(
        block: &Block,
        reduction_order: ReductionOrder,
        has_coop_inner: &mut bool,
        body_writes: &mut HashSet<TensorId>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Atomic { .. } | Stmt::Repack { .. } => return false,
                Stmt::Store { tensor, .. } => {
                    body_writes.insert(*tensor);
                }
                Stmt::For {
                    end,
                    parallel,
                    carries,
                    body,
                    ..
                } => {
                    let carry_coop = !carries.is_empty()
                        && !matches!(end, SymExpr::Const(1))
                        && carries.iter().all(|(_, dt, _, _)| {
                            matches!(dt, DType::I32 | DType::U32)
                                || (*dt == DType::F32
                                    && reduction_order.allows_float_reassociation())
                        });
                    if (*parallel && carries.is_empty() && !matches!(end, SymExpr::Const(1)))
                        || carry_coop
                    {
                        *has_coop_inner = true;
                    }
                    if !check_body(body, reduction_order, has_coop_inner, body_writes) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_body(then_block, reduction_order, has_coop_inner, body_writes)
                        || !check_body(else_block, reduction_order, has_coop_inner, body_writes)
                    {
                        return false;
                    }
                }
                Stmt::While {
                    cond_block, body, ..
                } => {
                    if !check_body(cond_block, reduction_order, has_coop_inner, body_writes)
                        || !check_body(body, reduction_order, has_coop_inner, body_writes)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    if !check_body(inner_body, reduction_order, &mut has_coop_inner, &mut body_writes)
        || !has_coop_inner
        || body_writes.is_empty()
        || outer_read_tensors.iter().any(|t| body_writes.contains(t))
    {
        return None;
    }

    Some((inner_ax, inner_ext))
}

struct UnitZeroOuterAxes {
    zero_axes: HashSet<AxisId>,
    row_ax: AxisId,
    col_ax: AxisId,
    row_ext: SymExpr,
    col_ext: SymExpr,
    all_axis_ids: Vec<u32>,
}

fn resolve_canonical_extent_rec(
    expr: &SymExpr,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    depth: usize,
) -> SymExpr {
    let simplified = expr.simplify();
    if depth >= 8 {
        return simplified;
    }
    match &simplified {
        SymExpr::Extent { tensor, axis } => {
            if let Some(target) = tensor_map
                .get(tensor)
                .and_then(|d| d.view.extents.get(*axis))
                .map(|e| e.simplify())
            {
                if target != simplified {
                    return resolve_canonical_extent_rec(&target, tensor_map, depth + 1);
                }
            }
            simplified
        }
        SymExpr::Add(a, b) => SymExpr::Add(
            Box::new(resolve_canonical_extent_rec(a, tensor_map, depth + 1)),
            Box::new(resolve_canonical_extent_rec(b, tensor_map, depth + 1)),
        )
        .simplify(),
        SymExpr::Sub(a, b) => SymExpr::Sub(
            Box::new(resolve_canonical_extent_rec(a, tensor_map, depth + 1)),
            Box::new(resolve_canonical_extent_rec(b, tensor_map, depth + 1)),
        )
        .simplify(),
        SymExpr::Mul(a, b) => SymExpr::Mul(
            Box::new(resolve_canonical_extent_rec(a, tensor_map, depth + 1)),
            Box::new(resolve_canonical_extent_rec(b, tensor_map, depth + 1)),
        )
        .simplify(),
        SymExpr::FloorDiv(a, b) => SymExpr::FloorDiv(
            Box::new(resolve_canonical_extent_rec(a, tensor_map, depth + 1)),
            Box::new(resolve_canonical_extent_rec(b, tensor_map, depth + 1)),
        )
        .simplify(),
        SymExpr::CeilDiv(a, b) => SymExpr::CeilDiv(
            Box::new(resolve_canonical_extent_rec(a, tensor_map, depth + 1)),
            Box::new(resolve_canonical_extent_rec(b, tensor_map, depth + 1)),
        )
        .simplify(),
        SymExpr::Max(a, b) => SymExpr::Max(
            Box::new(resolve_canonical_extent_rec(a, tensor_map, depth + 1)),
            Box::new(resolve_canonical_extent_rec(b, tensor_map, depth + 1)),
        )
        .simplify(),
        SymExpr::Min(a, b) => SymExpr::Min(
            Box::new(resolve_canonical_extent_rec(a, tensor_map, depth + 1)),
            Box::new(resolve_canonical_extent_rec(b, tensor_map, depth + 1)),
        )
        .simplify(),
        _ => simplified,
    }
}

/// Prove that the logical `(row, col)` outer loop extents (`0..row_ext`,
/// `0..col_ext`, unit-stride) match the target output tensor's trailing
/// `(M, N)` shape extents (`row_ext == C.shape[rank-2]` and
/// `col_ext == C.shape[rank-1]`).
///
/// `contract_pipeline.rs` resolves MMA store masks from tensor shapes;
/// admitting MMA when the loop covers a strict subset (e.g. `row in 0..17`
/// on a 32-row tensor with `tile_m = 16`) would allow the tail tile to
/// overwrite sentinel rows `17..31` past the logical loop end.
fn mma_output_rect_matches_loops(
    tensor: TensorId,
    row_ext: &SymExpr,
    col_ext: &SymExpr,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> bool {
    let Some(decl) = tensor_map.get(&tensor) else {
        return false;
    };
    let exts = &decl.view.extents;
    if exts.len() < 2 {
        return false;
    }
    let c_row = resolve_canonical_extent_rec(&exts[exts.len() - 2], tensor_map, 0);
    let c_col = resolve_canonical_extent_rec(&exts[exts.len() - 1], tensor_map, 0);
    let loop_row = resolve_canonical_extent_rec(row_ext, tensor_map, 0);
    let loop_col = resolve_canonical_extent_rec(col_ext, tensor_map, 0);
    c_row == loop_row && c_col == loop_col
}

/// Returns `true` iff a `Contract`-bearing `FusedLaunch` contains a fused epilogue
/// that `lower/mod.rs`'s `mma_store_global_masked` cannot absorb (anything beyond
/// zero epilogue stages or a single non-looping 1-statement `Stmt::Store { value: Val(acc) }`).
/// When `outer_parallel` has rank >= 2 and every leading axis `..n - 2` has
/// `start == Const(0)` and `extent == Const(1)` (e.g. `for group in 0..G` when
/// `G == 1`), return `UnitZeroOuterAxes`.
fn unit_zero_outer_axes(outer_parallel: &[OuterParallelLoop]) -> Option<UnitZeroOuterAxes> {
    if outer_parallel.len() < 2 {
        return None;
    }
    let n = outer_parallel.len();
    let mut zero_axes = HashSet::new();
    for ax in &outer_parallel[..n - 2] {
        if ax.start != SymExpr::Const(0) || ax.extent != SymExpr::Const(1) {
            return None;
        }
        zero_axes.insert(ax.axis);
    }
    let row_loop = &outer_parallel[n - 2];
    let col_loop = &outer_parallel[n - 1];
    // MMA tile origins consume raw CTA ordinals (`0..M`, `0..N` step 1);
    // decline MMA admission whenever row/col outer axes are shifted or strided.
    if row_loop.start != SymExpr::Const(0)
        || row_loop.step != SymExpr::Const(1)
        || col_loop.start != SymExpr::Const(0)
        || col_loop.step != SymExpr::Const(1)
    {
        return None;
    }
    let row_ax = row_loop.axis;
    let col_ax = col_loop.axis;
    let all_axis_ids = outer_parallel.iter().map(|a| a.axis.0).collect();
    Some(UnitZeroOuterAxes {
        zero_axes,
        row_ax,
        col_ax,
        row_ext: row_loop.extent.clone(),
        col_ext: col_loop.extent.clone(),
        all_axis_ids,
    })
}

fn pure_expr_is_provably_zero(
    expr: &seismic_loop_ir::PureExpr,
    zero_axes: &HashSet<AxisId>,
    zero_vals: &HashSet<ValId>,
) -> bool {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureBinaryOp, PureExpr};
    match expr {
        PureExpr::Const(
            ReferenceScalar::I32(0) | ReferenceScalar::U32(0) | ReferenceScalar::U64(0),
        ) => true,
        PureExpr::Axis(ax) => zero_axes.contains(ax),
        PureExpr::Val(v) => zero_vals.contains(v),
        PureExpr::Cast { arg, .. } => pure_expr_is_provably_zero(arg, zero_axes, zero_vals),
        PureExpr::Binary {
            op: PureBinaryOp::Add | PureBinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            pure_expr_is_provably_zero(lhs, zero_axes, zero_vals)
                && pure_expr_is_provably_zero(rhs, zero_axes, zero_vals)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            pure_expr_is_provably_zero(lhs, zero_axes, zero_vals)
                || pure_expr_is_provably_zero(rhs, zero_axes, zero_vals)
        }
        _ => false,
    }
}

fn collect_provably_zero_vals(
    launch: &FusedLaunch,
    stages: &[ExtractedStage],
    stmt_map: &HashMap<StmtId, &Stmt>,
    zero_axes: &HashSet<AxisId>,
) -> HashSet<ValId> {
    let mut zero_vals = HashSet::new();
    if zero_axes.is_empty() {
        return zero_vals;
    }
    for &idx in &launch.stage_indices {
        let st = &stages[idx];
        if !st.writes_tensors.is_empty() || st.has_observable_effect || st.has_inner_loop {
            continue;
        }
        match &st.fusion_stage.node.kind {
            ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. } => {
                for sid in stmts {
                    if let Some(Stmt::Let { dst, expr, .. }) = stmt_map.get(sid) {
                        if pure_expr_is_provably_zero(expr, zero_axes, &zero_vals) {
                            zero_vals.insert(*dst);
                        }
                    }
                }
            }
            ScheduledNodeKind::ControlOrScalar { block } => {
                for (_, stmt) in &block.stmts {
                    if let Stmt::Let { dst, expr, .. } = stmt {
                        if pure_expr_is_provably_zero(expr, zero_axes, &zero_vals) {
                            zero_vals.insert(*dst);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    zero_vals
}

fn pure_expr_equals_axis_modulo_zero(
    expr: &seismic_loop_ir::PureExpr,
    target_ax: AxisId,
    zero_axes: &HashSet<AxisId>,
    zero_vals: &HashSet<ValId>,
) -> bool {
    use seismic_loop_ir::{PureBinaryOp, PureExpr};
    match expr {
        PureExpr::Axis(ax) => *ax == target_ax,
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            (pure_expr_equals_axis_modulo_zero(lhs, target_ax, zero_axes, zero_vals)
                && pure_expr_is_provably_zero(rhs, zero_axes, zero_vals))
                || (pure_expr_equals_axis_modulo_zero(rhs, target_ax, zero_axes, zero_vals)
                    && pure_expr_is_provably_zero(lhs, zero_axes, zero_vals))
        }
        PureExpr::Binary {
            op: PureBinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            pure_expr_equals_axis_modulo_zero(lhs, target_ax, zero_axes, zero_vals)
                && pure_expr_is_provably_zero(rhs, zero_axes, zero_vals)
        }
        _ => false,
    }
}

/// Absorb a trivial F32 identity store epilogue with leading unit-zero outer
/// axes (e.g. `sum[row, group * N + col] = acc` when `group in 0..1`) directly
/// into `Contract.outputs` (`ValueResidency::Global(tid)`), removing the store
/// node from `launch.graph.nodes` so `lower/mod.rs` emits `mma_store_global_masked`.
fn absorb_trivial_mma_unit_outer_store(
    launch: &mut FusedLaunch,
    stages: &[ExtractedStage],
    stmt_map: &HashMap<StmtId, &Stmt>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) {
    let mut unit_axes: Option<UnitZeroOuterAxes> = None;
    for &idx in &launch.stage_indices {
        let st = &stages[idx];
        if matches!(st.fusion_stage.node.kind, ScheduledNodeKind::Contract { .. }) {
            let Some(info) = unit_zero_outer_axes(&st.outer_parallel) else {
                return;
            };
            if info.zero_axes.is_empty() {
                // Rank-2 MMA contractions are already handled directly by `lower/mod.rs`.
                return;
            }
            if unit_axes
                .as_ref()
                .is_some_and(|prev| prev.all_axis_ids != info.all_axis_ids)
            {
                return;
            }
            unit_axes = Some(info);
        }
    }
    let Some(UnitZeroOuterAxes {
        zero_axes,
        row_ax,
        col_ax,
        row_ext,
        col_ext,
        all_axis_ids,
    }) = unit_axes
    else {
        return;
    };
    let zero_vals = collect_provably_zero_vals(launch, stages, stmt_map, &zero_axes);
    let node_count = launch.graph.nodes.len();
    let mut absorbed_node_indices: HashSet<usize> = HashSet::new();
    let mut absorbed_wds: Vec<(usize, Vec<WorkDomainId>)> = Vec::new();
    let mut updates: Vec<(usize, ValId, TensorId, Vec<StmtId>)> = Vec::new();

    for (c_idx, node) in launch.graph.nodes.iter().enumerate() {
        let ScheduledNodeKind::Contract { recipes, .. } = &node.kind else {
            continue;
        };
        if !recipes.iter().any(|(_, r)| r.mma().is_some()) {
            continue;
        }
        for edge in &node.outputs {
            if !matches!(edge.residency, ValueResidency::Register) || edge.consumers.len() != 1 {
                continue;
            }
            let s_idx = edge.consumers[0];
            let Some(s_node) = launch.graph.nodes.get(s_idx) else {
                continue;
            };
            let ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes,
            } = &s_node.kind
            else {
                continue;
            };
            if stmts.is_empty() || *parallel_output_axes != all_axis_ids {
                continue;
            }
            let epilogue_store = stmts
                .last()
                .and_then(|sid| stmt_map.get(sid).copied());
            if let Some(Stmt::Store {
                tensor,
                indices,
                value,
                ..
            }) = epilogue_store
            {
                let is_dense_dest = tensor_map.get(tensor).is_none_or(|decl| {
                    matches!(
                        seismic_lang::registry::representation_info(decl.view.repr).kind,
                        RepresentationKind::Dense(DType::F32 | DType::F16 | DType::BF16)
                    )
                });
                let is_identity = stmts.len() == 1
                    && matches!(value, seismic_loop_ir::PureExpr::Val(v) if *v == edge.val);
                let is_f32_dest = tensor_map.get(tensor).is_none_or(|decl| {
                    matches!(
                        seismic_lang::registry::representation_info(decl.view.repr).kind,
                        RepresentationKind::Dense(DType::F32)
                    )
                });
                let epilogue_ok = (is_identity && is_f32_dest)
                    || (!is_identity
                        && is_dense_dest
                        && is_legal_mma_pointwise_epilogue_stmts(
                            stmts, stmt_map, edge.val, row_ax, col_ax, &zero_axes, &zero_vals,
                            tensor_map,
                        ));
                if epilogue_ok
                    && indices.len() == 2
                    && mma_output_rect_matches_loops(*tensor, &row_ext, &col_ext, tensor_map)
                    && pure_expr_equals_axis_modulo_zero(&indices[0], row_ax, &zero_axes, &zero_vals)
                    && pure_expr_equals_axis_modulo_zero(&indices[1], col_ax, &zero_axes, &zero_vals)
                {
                    updates.push((
                        c_idx,
                        edge.val,
                        *tensor,
                        if is_identity {
                            Vec::new()
                        } else {
                            stmts.clone()
                        },
                    ));
                    absorbed_node_indices.insert(s_idx);
                    absorbed_wds.push((c_idx, s_node.work_domains.clone()));
                }
            }
        }
    }
    if absorbed_node_indices.is_empty() {
        return;
    }
    for (c_idx, val, tid, absorbed_epilogue_sids) in updates {
        for edge in &mut launch.graph.nodes[c_idx].outputs {
            if edge.val == val {
                edge.residency = ValueResidency::Global(tid);
                edge.consumers.clear();
            }
        }
        if !absorbed_epilogue_sids.is_empty() {
            if let ScheduledNodeKind::Contract { stmts, .. } = &mut launch.graph.nodes[c_idx].kind {
                for ep_sid in absorbed_epilogue_sids {
                    if !stmts.contains(&ep_sid) {
                        stmts.push(ep_sid);
                    }
                }
            }
        }
    }
    for (c_idx, wds) in absorbed_wds {
        launch.graph.nodes[c_idx].work_domains.extend(wds);
    }
    let mut old_to_new: Vec<Option<usize>> = vec![None; node_count];
    let mut new_nodes = Vec::with_capacity(node_count - absorbed_node_indices.len());
    for (old_idx, node) in launch.graph.nodes.drain(..).enumerate() {
        if !absorbed_node_indices.contains(&old_idx) {
            old_to_new[old_idx] = Some(new_nodes.len());
            new_nodes.push(node);
        }
    }
    for node in &mut new_nodes {
        for edge in &mut node.outputs {
            edge.consumers = edge
                .consumers
                .iter()
                .filter_map(|&old_c| old_to_new.get(old_c).copied().flatten())
                .collect();
        }
    }
    launch.graph.nodes = new_nodes;
}

/// Joint physical cost model for hoisting `PreQuantizeActI8` (`X -> Q_X`) across
/// `total_consumer_n_tiles` sibling contraction N-tiles (e.g. `Q/K/V`, `Gate/Up`).
///
/// Prices the hoisted launch (`X` read + `Q_X` write + `launch_overhead_us` +
/// `total_consumer_n_tiles` reads of `Q_X`) against `total_consumer_n_tiles` in-loop
/// `X` reads + quantization compute. Returns `true` iff hoisting is strictly cheaper.
pub(crate) fn should_hoist_prequant_act_i8(
    m: u64,
    k: u64,
    group_elems: u32,
    a_src_elem_bytes: u32,
    a_src_passes: u32,
    total_consumer_n_tiles: u64,
    physics: &crate::TargetPhysics,
) -> bool {
    if m == 0 || k == 0 || group_elems == 0 || total_consumer_n_tiles <= 1 {
        return false;
    }
    let groups = k.div_ceil(u64::from(group_elems));
    let pkt_bytes = u64::from(crate::CpuActPreQuantSpec::packet_bytes_for_group(group_elems));
    let x_bytes = m.saturating_mul(k).saturating_mul(u64::from(a_src_elem_bytes.max(1))) as f64;
    let qx_bytes = m.saturating_mul(groups).saturating_mul(pkt_bytes) as f64;
    let stream_b_per_us = physics.stream_bw_gb_s.max(1.0) * 1_000.0;
    let l2_b_per_us = physics.l2_bw_gb_s.max(physics.stream_bw_gb_s).max(1.0) * 1_000.0;
    let fp32_ops_per_us = physics.vec_fp32_tflops.max(1e-3) * 1_000_000.0;
    let tiles_f = total_consumer_n_tiles as f64;
    // Quantization computes abs-max, scale, and round-to-i8 per element (~4 FP32 ops/elem).
    let quant_compute_us = (4.0 * (m.saturating_mul(k) as f64)) / fp32_ops_per_us;
    let hoisted_us = (x_bytes + qx_bytes) / stream_b_per_us
        + quant_compute_us
        + physics.launch_overhead_us.max(0.0)
        + (tiles_f * qx_bytes) / l2_b_per_us;
    let in_loop_us = tiles_f * ((f64::from(a_src_passes.max(1)) * x_bytes) / l2_b_per_us + quant_compute_us);
    hoisted_us < in_loop_us
}

/// Single-owner predicate for whether a GPU contraction should hoist
/// `PreQuantizeActI8` (`X -> Q_X`), shared by `driver/extract.rs`,
/// `driver/regime.rs`, and `driver/launch.rs` (EP2: minimal entropy).
#[allow(clippy::too_many_arguments)]
pub(super) fn should_hoist_gpu_prequant_for_contraction(
    m: u64,
    operand_format: &OperandFormat,
    a_src_dtype: Option<seismic_lang::types::DType>,
    consumer_contractions: u32,
    total_consumer_n_tiles: u64,
    k_estimate: u64,
    admit_quantized_act_i8: bool,
    effective_exact: bool,
    target: &TargetContext,
    caps: TargetCapabilities,
    physics: &crate::TargetPhysics,
) -> bool {
    if matches!(caps.backend, BackendTarget::Cpu { .. })
        || !admit_quantized_act_i8
        || effective_exact
    {
        return false;
    }
    if let BackendTarget::Vulkan {
        has_int8_coop_mat, ..
    } = caps.backend
    {
        if !has_int8_coop_mat {
            return false;
        }
    }
    let Some(planes) = operand_format.planes() else {
        return false;
    };
    if planes.exact_signed_i8_multiplier().is_none() {
        return false;
    }
    let group_elems = u32::from(planes.group_elems);
    if group_elems == 0 || group_elems > 64 || !group_elems.is_multiple_of(4) {
        return false;
    }
    if u64::from(group_elems).saturating_mul(128 * 128) >= i32::MAX as u64 {
        return false;
    }
    let mut has_any_s8_mma = false;
    let mut has_opaque_s8_mma = false;
    for &spec in &target.supported_mmas {
        if !spec.block_scaled
            && spec.a == MmaElem::S8
            && spec.b == MmaElem::S8
            && spec.acc == MmaElem::S32
            && crate::planner::format_matches_mma(operand_format, spec)
        {
            has_any_s8_mma = true;
            if !crate::planner::supports_s32_fold_in_registers(spec, caps.backend) {
                has_opaque_s8_mma = true;
            }
        }
    }
    if !has_any_s8_mma {
        return false;
    }
    // On register-folded backends (CUDA sm_120, Metal NAX), a single contraction
    // already folds in registers with 1-pass sub-warp A quantization; hoist only
    // when either an opaque-layout S8 MMA (`s32_fold_in_registers == false`, e.g.
    // Vulkan RADV `has_int8_coop_mat`) needs hoisting OR sibling contractions share X.
    if !has_opaque_s8_mma && consumer_contractions < 2 {
        return false;
    }
    let a_src_elem_bytes = match a_src_dtype {
        Some(dt) => match crate::planner::dense_dtype_elem_bytes(dt) {
            Some(b) => b,
            None => return false,
        },
        None => 2,
    };
    let sg = preferred_subgroup_size(target)
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    let a_src_passes = if crate::planner::uses_single_pass_subwarp_a_quant(group_elems, sg, sg) {
        1
    } else {
        2
    };
    should_hoist_prequant_act_i8(
        m,
        k_estimate,
        group_elems,
        a_src_elem_bytes,
        a_src_passes,
        total_consumer_n_tiles,
        physics,
    )
}

/// Returns `true` when `graph` contains a GPU `S8×S8->S32` MMA `Contract` node
/// whose activation will be served by a hoisted `PreQuantizeActI8` launch.
fn launch_uses_hoisted_gpu_prequant(
    program: &LoopProgram,
    graph: &ScheduledGraph,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
) -> bool {
    let effective_exact = options.effective_admit(program.admit) == AdmitContract::Exact
        || options.effective_precision(program.admit).is_exact();
    let admit_i8 = options.effective_admit_quantized_act_i8(program.admit);
    if !admit_i8 || effective_exact || matches!(caps.backend, BackendTarget::Cpu { .. }) {
        return false;
    }
    let domain_map: HashMap<WorkDomainId, &seismic_loop_ir::WorkDomainRecord> = program
        .work_domains
        .iter()
        .map(|wd| (wd.id, wd))
        .collect();
    for node in &graph.nodes {
        let ScheduledNodeKind::Contract { recipes, .. } = &node.kind else {
            continue;
        };
        let Some((_, w_recipe)) = recipes.iter().find(|(_, r)| {
            r.mma().is_some_and(|m| {
                m.a == MmaElem::S8 && m.b == MmaElem::S8 && m.acc == MmaElem::S32
            })
        }) else {
            continue;
        };
        let operand_tensors: Vec<TensorId> = recipes.iter().map(|(tid, _)| *tid).collect();
        let a_src_dtype = operand_tensors.iter().find_map(|tid| {
            let decl = tensor_map.get(tid)?;
            super::pipeline::dense_tensor_dtype(decl)
        });
        let (consumer_contractions, consumer_n_tiles, k_estimate) =
            super::extract::estimate_contraction_prequant_geometry(
                program,
                &domain_map,
                tensor_map,
                &operand_tensors,
            );
        if should_hoist_gpu_prequant_for_contraction(
            u64::from(caps.batch_m),
            w_recipe.format(),
            a_src_dtype,
            consumer_contractions,
            consumer_n_tiles,
            k_estimate,
            admit_i8,
            effective_exact,
            target,
            caps,
            &options.physics,
        ) {
            return true;
        }
    }
    false
}

/// Returns `true` when `epilogue_stmts` is a legal pointwise 2D MMA tile epilogue
/// consuming `acc_val` (`identity`, `scale_rows`, `bias_add`, `post_norm_residual`,
/// `silu_mul`) with all auxiliary loads from dense F32/F16/BF16 tensors.
#[allow(clippy::too_many_arguments)]
fn is_legal_mma_pointwise_epilogue_stmts(
    epilogue_stmts: &[StmtId],
    stmt_map: &HashMap<StmtId, &Stmt>,
    acc_val: ValId,
    row_ax: AxisId,
    col_ax: AxisId,
    zero_axes: &HashSet<AxisId>,
    zero_vals: &HashSet<ValId>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> bool {
    use seismic_lang::syntax::ast::UnaryOp;
    use seismic_loop_ir::{PureBinaryOp, PureMathOp};

    if epilogue_stmts.is_empty() || epilogue_stmts.len() > 8 {
        return false;
    }
    let is_dense_float = |tid: TensorId| {
        tensor_map.get(&tid).is_none_or(|decl| {
            matches!(
                seismic_lang::registry::representation_info(decl.view.repr).kind,
                RepresentationKind::Dense(DType::F32 | DType::F16 | DType::BF16)
            )
        })
    };
    let mut loads: HashMap<ValId, (TensorId, &[PureExpr])> = HashMap::new();
    let mut silu_vals: HashSet<ValId> = HashSet::new();
    let mut exp_neg_acc_vals: HashSet<ValId> = HashSet::new();
    let mut one_plus_exp_vals: HashSet<ValId> = HashSet::new();
    let mut sig_vals: HashSet<ValId> = HashSet::new();
    let mut let_exprs: HashMap<ValId, &PureExpr> = HashMap::new();

    let is_one = |e: &PureExpr| {
        matches!(e, PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits)) if f32::from_bits(*bits) == 1.0)
    };
    fn unwrap(e: &PureExpr) -> &PureExpr {
        match e {
            PureExpr::Cast { arg, .. } => arg.as_ref(),
            other => other,
        }
    }

    for &sid in &epilogue_stmts[..epilogue_stmts.len() - 1] {
        match stmt_map.get(&sid).copied() {
            Some(Stmt::Load {
                dst,
                tensor,
                indices,
                ..
            }) => {
                if !is_dense_float(*tensor) {
                    return false;
                }
                loads.insert(*dst, (*tensor, indices.as_slice()));
            }
            Some(Stmt::Let { dst, expr, .. }) => {
                let e = unwrap(expr);
                let_exprs.insert(*dst, e);
                if matches!(
                    e,
                    PureExpr::Math { op: PureMathOp::Exp, args, .. }
                        if args.len() == 1
                            && matches!(
                                unwrap(&args[0]),
                                PureExpr::Unary { op: UnaryOp::Neg, arg, .. }
                                    if matches!(unwrap(arg), PureExpr::Val(v) if *v == acc_val)
                            )
                ) {
                    exp_neg_acc_vals.insert(*dst);
                }
                if let PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs,
                    rhs,
                    ..
                } = e
                {
                    let (l, r) = (unwrap(lhs), unwrap(rhs));
                    let is_exp = |x: &PureExpr| {
                        matches!(x, PureExpr::Val(v) if exp_neg_acc_vals.contains(v))
                            || matches!(
                                x,
                                PureExpr::Math { op: PureMathOp::Exp, args, .. }
                                    if args.len() == 1
                                        && matches!(
                                            unwrap(&args[0]),
                                            PureExpr::Unary { op: UnaryOp::Neg, arg, .. }
                                                if matches!(unwrap(arg), PureExpr::Val(v) if *v == acc_val)
                                        )
                            )
                    };
                    if (is_one(l) && is_exp(r)) || (is_one(r) && is_exp(l)) {
                        one_plus_exp_vals.insert(*dst);
                    }
                }
                if let PureExpr::Binary {
                    op: PureBinaryOp::Mul,
                    lhs,
                    rhs,
                    ..
                } = e
                {
                    let (l, r) = (unwrap(lhs), unwrap(rhs));
                    let is_acc = |x: &PureExpr| matches!(x, PureExpr::Val(v) if *v == acc_val);
                    let is_sig = |x: &PureExpr| matches!(x, PureExpr::Val(v) if sig_vals.contains(v));
                    if (is_acc(l) && is_sig(r)) || (is_acc(r) && is_sig(l)) {
                        silu_vals.insert(*dst);
                    }
                }
            }
            Some(Stmt::DivRem {
                dst,
                lhs,
                rhs,
                is_rem: false,
                ..
            }) => {
                let (l, r) = (unwrap(lhs), unwrap(rhs));
                let den_ok = matches!(r, PureExpr::Val(v) if one_plus_exp_vals.contains(v));
                if den_ok {
                    if matches!(l, PureExpr::Val(v) if *v == acc_val) {
                        silu_vals.insert(*dst);
                    } else if is_one(l) {
                        sig_vals.insert(*dst);
                    }
                }
            }
            _ => return false,
        }
    }

    let Some(Stmt::Store { value, .. }) =
        epilogue_stmts.last().and_then(|sid| stmt_map.get(sid).copied())
    else {
        return false;
    };
    let e = {
        let u = unwrap(value);
        if let PureExpr::Val(v) = u {
            let_exprs.get(v).copied().unwrap_or(u)
        } else {
            u
        }
    };
    if matches!(e, PureExpr::Val(v) if *v == acc_val) {
        return epilogue_stmts.len() == 1;
    }
    let load_for = |x: &PureExpr| -> Option<(TensorId, &[PureExpr])> {
        if let PureExpr::Val(v) = unwrap(x) {
            loads.get(v).copied()
        } else {
            None
        }
    };
    match e {
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            let (l, r) = (unwrap(lhs), unwrap(rhs));
            let is_scale_rows = |a: &PureExpr, b: &PureExpr| {
                matches!(a, PureExpr::Val(v) if *v == acc_val)
                    && load_for(b).is_some_and(|(_, idx)| {
                        idx.len() == 1
                            && pure_expr_equals_axis_modulo_zero(&idx[0], row_ax, zero_axes, zero_vals)
                    })
            };
            let is_silu_mul = |a: &PureExpr, b: &PureExpr| {
                matches!(a, PureExpr::Val(v) if silu_vals.contains(v))
                    && load_for(b).is_some_and(|(_, idx)| {
                        idx.len() == 2
                            && pure_expr_equals_axis_modulo_zero(&idx[0], row_ax, zero_axes, zero_vals)
                            && pure_expr_equals_axis_modulo_zero(&idx[1], col_ax, zero_axes, zero_vals)
                    })
            };
            is_scale_rows(l, r) || is_scale_rows(r, l) || is_silu_mul(l, r) || is_silu_mul(r, l)
        }
        PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            let (l, r) = (unwrap(lhs), unwrap(rhs));
            let is_bias_or_res = |a: &PureExpr, b: &PureExpr| {
                matches!(a, PureExpr::Val(v) if *v == acc_val)
                    && load_for(b).is_some_and(|(_, idx)| {
                        (idx.len() == 1
                            && pure_expr_equals_axis_modulo_zero(&idx[0], col_ax, zero_axes, zero_vals))
                            || (idx.len() == 2
                                && pure_expr_equals_axis_modulo_zero(&idx[0], row_ax, zero_axes, zero_vals)
                                && pure_expr_equals_axis_modulo_zero(&idx[1], col_ax, zero_axes, zero_vals))
                    })
            };
            is_bias_or_res(l, r) || is_bias_or_res(r, l)
        }
        _ => false,
    }
}

fn launch_has_nontrivial_contract_epilogue(
    launch: &FusedLaunch,
    stages: &[ExtractedStage],
    stmt_map: &HashMap<StmtId, &Stmt>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> bool {
    let mut contract_written_vals: HashSet<ValId> = HashSet::new();
    let mut contract_axes: Option<UnitZeroOuterAxes> = None;
    let mut contract_axes_valid = true;
    let mut epilogue_stages: Vec<&ExtractedStage> = Vec::new();
    for &idx in &launch.stage_indices {
        let st = &stages[idx];
        match &st.fusion_stage.node.kind {
            ScheduledNodeKind::Contract { .. } => {
                contract_written_vals.extend(st.writes_vals.iter().copied());
                if let Some(info) = unit_zero_outer_axes(&st.outer_parallel) {
                    match &contract_axes {
                        None => contract_axes = Some(info),
                        Some(prev) if prev.all_axis_ids == info.all_axis_ids => {}
                        Some(_) => contract_axes_valid = false,
                    }
                } else {
                    contract_axes_valid = false;
                }
            }
            ScheduledNodeKind::ControlOrScalar { .. }
                if st.writes_tensors.is_empty() && !st.has_observable_effect => {}
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
                if st.writes_tensors.is_empty()
                    && !st.has_observable_effect
                    && !st.has_inner_loop => {}
            _ => epilogue_stages.push(st),
        }
    }
    if epilogue_stages.is_empty() {
        return false;
    }
    if epilogue_stages.len() > 1 || !contract_axes_valid {
        return true;
    }
    let Some(UnitZeroOuterAxes {
        zero_axes,
        row_ax,
        col_ax,
        row_ext,
        col_ext,
        all_axis_ids,
    }) = contract_axes
    else {
        return true;
    };
    let zero_vals = collect_provably_zero_vals(launch, stages, stmt_map, &zero_axes);
    let ep = epilogue_stages[0];
    if ep.has_inner_loop {
        return true;
    }
    let ScheduledNodeKind::ExactOrderedParallelOut {
        stmts,
        parallel_output_axes,
    } = &ep.fusion_stage.node.kind
    else {
        return true;
    };
    if stmts.is_empty() || *parallel_output_axes != all_axis_ids {
        return true;
    }
    !matches!(
        stmts.last().and_then(|sid| stmt_map.get(sid).copied()),
        Some(Stmt::Store {
            tensor,
            indices,
            ..
        }) if tensor_map.get(tensor).is_none_or(|decl| {
                matches!(
                    seismic_lang::registry::representation_info(decl.view.repr).kind,
                    RepresentationKind::Dense(DType::F32 | DType::F16 | DType::BF16)
                )
            })
            && indices.len() == 2
            && mma_output_rect_matches_loops(*tensor, &row_ext, &col_ext, tensor_map)
            && pure_expr_equals_axis_modulo_zero(&indices[0], row_ax, &zero_axes, &zero_vals)
            && pure_expr_equals_axis_modulo_zero(&indices[1], col_ax, &zero_axes, &zero_vals)
            && contract_written_vals.iter().any(|&v| {
                is_legal_mma_pointwise_epilogue_stmts(
                    stmts, stmt_map, v, row_ax, col_ax, &zero_axes, &zero_vals, tensor_map,
                )
            })
    )
}

fn choose_fused_launch_grid(stages: &[ExtractedStage], stage_indices: &[usize]) -> DispatchGrid {
    if let Some(&contract_idx) = stage_indices.iter().find(|&&idx| {
        matches!(
            stages[idx].fusion_stage.node.kind,
            ScheduledNodeKind::Contract { .. }
        )
    }) {
        return stages[contract_idx].grid.clone();
    }
    if let Some(&best_idx) = stage_indices
        .iter()
        .filter(|&&idx| !is_unit_grid(&stages[idx].grid))
        .max_by_key(|&&idx| stages[idx].enclosing_parallel_count())
    {
        return stages[best_idx].grid.clone();
    }
    stages[stage_indices[0]].grid.clone()
}

fn reconcile_admitted_budget(
    estimated: ResourceBudget,
    admitted: ResourceBudget,
    block: [u32; 3],
    target: &TargetContext,
) -> Result<ResourceBudget, String> {
    let reconciled = ResourceBudget {
        regs_per_thread: estimated.regs_per_thread.max(admitted.regs_per_thread),
        smem_bytes: estimated.smem_bytes.max(admitted.smem_bytes),
        min_ctas_per_sm: estimated.min_ctas_per_sm.max(admitted.min_ctas_per_sm),
        required_subgroup_size: estimated.required_subgroup_size,
    };
    let block_threads = block[0].saturating_mul(block[1]).saturating_mul(block[2]);
    check_resource_budget(reconciled, block_threads, target)?;
    Ok(reconciled)
}

pub(super) fn choose_block_and_budget(
    graph: &ScheduledGraph,
    selection: Option<&ContractionPlan>,
    min_ctas_per_sm: u32,
    max_block_x: Option<u32>,
    target: &TargetContext,
) -> Result<([u32; 3], ResourceBudget), ScheduleError> {
    choose_block_and_budget_with_admitted(graph, selection, min_ctas_per_sm, max_block_x, None, target)
}

fn build_block_x_candidates(max_t: u32, sg: u32) -> Vec<u32> {
    // Build candidate `block_x` values dynamically from `target.max_threads_per_cta`
    // and `subgroup_size`: descending powers of 2 from `max_t.min(512)` down to `1`,
    // aligned to `sg` when `preferred >= sg`.
    let cap = max_t.min(512);
    let mut preferred = if cap.is_power_of_two() {
        cap
    } else {
        cap.next_power_of_two() >> 1
    }
    .max(1);
    let mut candidates = Vec::new();
    while preferred >= 1 {
        let bx = if preferred >= sg {
            (preferred / sg) * sg
        } else if preferred.is_power_of_two() {
            preferred
        } else {
            0
        };
        if bx > 0 && bx <= max_t && !candidates.contains(&bx) {
            candidates.push(bx);
        }
        if preferred == 1 {
            break;
        }
        preferred >>= 1;
    }
    if candidates.is_empty() {
        let bx = if max_t >= sg {
            (max_t / sg) * sg
        } else {
            max_t.next_power_of_two() >> 1
        }
        .max(1);
        candidates.push(bx);
    }
    candidates
}

fn choose_block_and_budget_with_admitted(
    graph: &ScheduledGraph,
    selection: Option<&ContractionPlan>,
    min_ctas_per_sm: u32,
    max_block_x: Option<u32>,
    admitted: Option<AdmittedLaunchGeometry>,
    target: &TargetContext,
) -> Result<([u32; 3], ResourceBudget), ScheduleError> {
    let required_subgroup_size = selection
        .and_then(|s| s.preferred_subgroup_size)
        .or_else(|| preferred_subgroup_size(target));

    let sg = required_subgroup_size.unwrap_or(1).max(1);
    let effective_max_block_x = match (max_block_x, admitted) {
        (Some(limit), Some(a)) => Some(limit.min(a.block_threads.max(1))),
        (Some(limit), None) => Some(limit),
        (None, Some(a)) => Some(a.block_threads.max(1)),
        (None, None) => None,
    };
    let max_t = target
        .max_threads_per_cta
        .min(effective_max_block_x.unwrap_or(u32::MAX));
    if max_t == 0 {
        return Err(ScheduleError::ResourceBudget {
            detail: "target.max_threads_per_cta is 0".to_string(),
        });
    }

    let candidates = build_block_x_candidates(max_t, sg);

    let mut last_err = String::new();
    for bx in candidates {
        let block = [bx, 1, 1];
        match estimate_kernel_resources(graph, block, min_ctas_per_sm, required_subgroup_size, target)
        {
            Ok(est_budget) => {
                let budget = if let Some(a) = admitted {
                    match reconcile_admitted_budget(est_budget, a.budget, block, target) {
                        Ok(b) => b,
                        Err(err) => {
                            last_err = err;
                            continue;
                        }
                    }
                } else {
                    est_budget
                };
                if let Some(sel) = selection {
                    if let Err(err) = check_contraction_budget(sel, budget, bx, target) {
                        last_err = err;
                        continue;
                    }
                }
                return Ok((block, budget));
            }
            Err(err) => {
                last_err = err;
            }
        }
    }

    Err(ScheduleError::ResourceBudget { detail: last_err })
}

/// Physics-ranked `(block_threads, TilePipelineSpec)` selector for MMA `Contract`
/// launches: evaluates every legal `block_x` candidate against both resource budgets
/// and `derive_tile_pipeline_spec_with_hints`, then selects the candidate maximizing
/// [`super::pipeline::score_tile_pipeline_candidate`] (so register-folded
/// `QuantizedInt8GroupFold`, `DirectDeviceTensor`, and `TmaBulk2D` compete honestly
/// across all legal CTA widths with zero target-specific thread-count heuristics).
#[allow(clippy::too_many_arguments)]
fn choose_mma_block_and_budget_with_admitted(
    program: &LoopProgram,
    graph: &ScheduledGraph,
    selection: Option<&ContractionPlan>,
    min_ctas_per_sm: u32,
    max_block_x: Option<u32>,
    admitted: Option<AdmittedLaunchGeometry>,
    prequant_a_hoisted: bool,
    target: &TargetContext,
    caps: TargetCapabilities,
    physics: &crate::TargetPhysics,
) -> Result<([u32; 3], ResourceBudget, crate::TilePipelineSpec), ScheduleError> {
    let required_subgroup_size = selection
        .and_then(|s| s.preferred_subgroup_size)
        .or_else(|| preferred_subgroup_size(target));

    let sg = required_subgroup_size.unwrap_or(1).max(1);
    let effective_max_block_x = match (max_block_x, admitted) {
        (Some(limit), Some(a)) => Some(limit.min(a.block_threads.max(1))),
        (Some(limit), None) => Some(limit),
        (None, Some(a)) => Some(a.block_threads.max(1)),
        (None, None) => None,
    };
    let max_t = target
        .max_threads_per_cta
        .min(effective_max_block_x.unwrap_or(u32::MAX));
    if max_t == 0 {
        return Err(ScheduleError::ResourceBudget {
            detail: "target.max_threads_per_cta is 0".to_string(),
        });
    }

    let candidates = build_block_x_candidates(max_t, sg);
    let mut best_ranked: Option<(
        (std::cmp::Reverse<u64>, u8, u8, u32, std::cmp::Reverse<u32>, u32),
        [u32; 3],
        ResourceBudget,
        crate::TilePipelineSpec,
    )> = None;
    let mut last_err = String::new();

    for bx in candidates {
        let block = [bx, 1, 1];
        let est_budget = match estimate_kernel_resources(
            graph,
            block,
            min_ctas_per_sm,
            required_subgroup_size,
            target,
        ) {
            Ok(b) => b,
            Err(err) => {
                last_err = err;
                continue;
            }
        };
        let budget = if let Some(a) = admitted {
            match reconcile_admitted_budget(est_budget, a.budget, block, target) {
                Ok(b) => b,
                Err(err) => {
                    last_err = err;
                    continue;
                }
            }
        } else {
            est_budget
        };
        if let Some(sel) = selection {
            if let Err(err) = check_contraction_budget(sel, budget, bx, target) {
                last_err = err;
                continue;
            }
        }
        let hints = super::pipeline::PipelineOperandHints::from_graph(
            program,
            graph,
            budget.required_subgroup_size,
        );
        let Some(spec) = super::pipeline::derive_tile_pipeline_spec_with_hints(
            graph, block, target, caps, physics, hints,
        ) else {
            last_err = format!(
                "no legal TilePipelineSpec for MMA block_x={bx} on target '{}'",
                target.name
            );
            continue;
        };
        if spec.smem_layout.total_bytes > target.max_smem_bytes_per_cta {
            last_err = format!(
                "TilePipelineSpec SMEM ({} B) exceeds target.max_smem_bytes_per_cta ({} B) for block_x={bx}",
                spec.smem_layout.total_bytes, target.max_smem_bytes_per_cta
            );
            continue;
        }
        let eff_sg = budget
            .required_subgroup_size
            .unwrap_or(target.supported_subgroup_sizes[0])
            .max(1);
        let a_src_elem_bytes = super::pipeline::contract_a_src_elem_bytes(program, graph);
        let Some(rank) = super::pipeline::score_tile_pipeline_candidate(
            &spec,
            bx,
            eff_sg,
            a_src_elem_bytes,
            prequant_a_hoisted,
            target,
            physics,
        ) else {
            last_err = format!(
                "TilePipelineSpec register/occupancy check infeasible for MMA block_x={bx} on target '{}'",
                target.name
            );
            continue;
        };
        if best_ranked.as_ref().is_none_or(|(best_r, _, _, _)| rank > *best_r) {
            best_ranked = Some((rank, block, budget, spec));
        }
    }

    if let Some((_, block, budget, spec)) = best_ranked {
        return Ok((block, budget, spec));
    }
    Err(ScheduleError::ResourceBudget {
        detail: if last_err.is_empty() {
            format!(
                "no feasible scored MMA (block, budget, TilePipelineSpec) candidate on target '{}'",
                target.name
            )
        } else {
            last_err
        },
    })
}


/// Linearize overflow parallel axes (`axes[..]`) into a single symbolic product,
/// skipping trivial `Const(1)` factors and returning `Const(1)` when empty.
pub(super) fn linearize_parallel_axes(axes: &[OuterParallelLoop]) -> SymExpr {
    let mut acc: Option<SymExpr> = None;
    for ax in axes {
        if matches!(ax.extent, SymExpr::Const(1)) {
            continue;
        }
        acc = Some(match acc {
            None => ax.extent.clone(),
            Some(prev) => SymExpr::Mul(Box::new(prev), Box::new(ax.extent.clone())),
        });
    }
    acc.unwrap_or(SymExpr::Const(1))
}

/// Map up to 3 outer parallel axes `(axis_0, axis_1, axis_2)` onto
/// `(grid.x, grid.y, grid.z)`, tiling `axis_0` by `tile_x` when `tile_x > 1`,
/// and linearizing any overflow axes `>= 3` into `grid.z`.
pub(super) fn grid_from_parallel_axes(
    outer_parallel: &[OuterParallelLoop],
    tile_x: u32,
) -> DispatchGrid {
    let mut dims = [SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)];
    if let Some(outer0) = outer_parallel.first() {
        dims[0] = if tile_x > 1 {
            SymExpr::CeilDiv(
                Box::new(outer0.extent.clone()),
                Box::new(SymExpr::Const(i64::from(tile_x))),
            )
        } else {
            outer0.extent.clone()
        };
    }
    if let Some(outer1) = outer_parallel.get(1) {
        dims[1] = outer1.extent.clone();
    }
    if outer_parallel.len() >= 3 {
        dims[2] = linearize_parallel_axes(&outer_parallel[2..]);
    }
    DispatchGrid::Direct(dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::extract::pick_best_recipe;
    use crate::ContractionStrategy;
    use crate::{AxisBinding, ExecutionMapping, ScheduledNode};
    use seismic_loop_ir::{Block, StmtId, WorkDomainId};

    fn sym_expr_proven_within_grid_yz(expr: &SymExpr) -> bool {
        GridSpecializationBounds::default().dim_proven_within_limit(
            expr,
            1,
            crate::MAX_SAFE_GRID_YZ as u32,
        )
    }

    fn dummy_contract_stage(writes_tensor: TensorId) -> ExtractedStage {
        let mut writes_tensors = HashSet::new();
        writes_tensors.insert(writes_tensor);
        let mut writes_vals = HashSet::new();
        writes_vals.insert(ValId(10));
        ExtractedStage {
            fusion_stage: FusionStage {
                node: ScheduledNode {
                    work_domains: vec![WorkDomainId(1)],
                    kind: ScheduledNodeKind::Contract {
                        stmts: vec![StmtId(1)],
                        recipes: vec![],
                        tile_m: 1,
                        tile_n: 32,
                        tile_k: 32,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: false,
                        smem_swizzle: None,
                    },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![],
                },
                output_tile_extent: 32,
                split_k: 1,
                access: StageAccess::Root,
            },
            grid: DispatchGrid::Direct([SymExpr::Const(64), SymExpr::Const(1), SymExpr::Const(1)]),
            outer_parallel: vec![
                OuterParallelLoop {
                    axis: AxisId(0),
                    start: SymExpr::Const(0),
                    step: SymExpr::Const(1),
                    extent: SymExpr::Const(1),
                },
                OuterParallelLoop {
                    axis: AxisId(1),
                    start: SymExpr::Const(0),
                    step: SymExpr::Const(1),
                    extent: SymExpr::Const(64),
                },
            ],
            has_inner_loop: true,
            delegated_inner_parallel_axes: vec![],
            writes_loop_local_scratch: false,
            contraction_selection: None,
            reads_tensors: HashSet::from([TensorId(0)]),
            writes_tensors,
            reads_vals: HashSet::new(),
            writes_vals,
            has_observable_effect: false,
            primary_output_val: Some(ValId(10)),
            primary_output_tensor: Some(writes_tensor),
            is_reduction: false,
        }
    }

    fn dummy_pure_scalar_stage(reads_tensor: TensorId) -> ExtractedStage {
        ExtractedStage {
            fusion_stage: FusionStage {
                node: ScheduledNode {
                    work_domains: vec![WorkDomainId(2)],
                    kind: ScheduledNodeKind::ControlOrScalar {
                        block: Block {
                            scope: ControlScopeId(0),
                            domain: WorkDomainId(2),
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                    },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 1,
                    },
                    outputs: vec![],
                },
                output_tile_extent: 1,
                split_k: 1,
                access: StageAccess::Root,
            },
            grid: DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            outer_parallel: vec![],
            has_inner_loop: false,
            delegated_inner_parallel_axes: vec![],
            writes_loop_local_scratch: false,
            contraction_selection: None,
            reads_tensors: HashSet::from([reads_tensor]),
            writes_tensors: HashSet::new(),
            reads_vals: HashSet::new(),
            writes_vals: HashSet::from([ValId(20)]),
            has_observable_effect: false,
            primary_output_val: Some(ValId(20)),
            primary_output_tensor: None,
            is_reduction: false,
        }
    }

    #[test]
    fn pure_scalar_external_load_fuses_with_contract_but_contract_output_read_is_rejected() {
        let contract_out = TensorId(1);
        let external_scale = TensorId(2);

        let contract = dummy_contract_stage(contract_out);
        let external_scalar = dummy_pure_scalar_stage(external_scale);
        let output_reading_scalar = dummy_pure_scalar_stage(contract_out);

        let stages = vec![contract, external_scalar, output_reading_scalar];
        let test_target = test_cuda_target();
        let test_caps = test_cuda_caps();
        let compat = DriverLoweringCompat::new(
            &stages,
            &test_target,
            test_caps,
            test_target.max_grid_dim(test_caps.backend),
            GridSpecializationBounds::default(),
        );

        // External scalar load (e.g. `scale_rows`'s `factor = scale[0]`) MUST be compatible
        // with a `Contract` in both argument orders.
        assert!(
            compat.stage_pair_compatible(0, 1),
            "Contract + pure-scalar external tensor load must be fusible"
        );
        assert!(
            compat.stage_pair_compatible(1, 0),
            "pure-scalar external tensor load + Contract must be fusible"
        );

        // A pure-scalar stage reading the `Contract`'s own global output tensor MUST still
        // be rejected (cross-CTA global barrier required before scalar read).
        assert!(
            !compat.stage_pair_compatible(0, 2),
            "Contract + pure-scalar reading Contract output must be rejected"
        );
        assert!(
            !compat.stage_pair_compatible(2, 0),
            "pure-scalar reading Contract output + Contract must be rejected"
        );
    }

    #[test]
    fn register_fitted_merge_propagates_block_ceiling_and_budget_to_scheduled_kernel_with_full_grid_coverage()
    {
        use crate::{PlanOptimality, StepNode, TargetPhysics};
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            AdmitContract, PhysicalView, PureExpr, RegionValue, Stmt, StorageAccess, StorageId,
        };

        // Apple-Silicon-like target: 32,768 regs/SM, 128 regs/thread, 1024 max threads.
        // Each 32-stmt stage estimates 16 + 32 = 48 regs/thread, so each fits at 512
        // threads individually (48 * 512 = 24,576 <= 32,768), but under
        // `dynamic_caching_union_tax` their fused union budget is 16 + 32 + 32 = 80
        // regs/thread, which overflows 32,768 at 512 threads (40,960 > 32,768) and
        // MUST be register-fitted down to 256 threads (20,480 <= 32,768).
        let target = TargetContext {
            name: "test-apple-gpu".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32_768,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: Vec::new(),
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let physics = TargetPhysics {
            num_sms: 16,
            l2_bytes: 16 * 1024 * 1024,
            stream_bw_gb_s: 400.0,
            vec_fp32_tflops: 10.0,
            tc_tflops: 20.0,
            tc_fma_ops_per_clk: 128.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 1.4,
            launch_overhead_us: 3.0,
            has_pdl: false,
            dynamic_caching_union_tax: true,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 200.0,
            l2_bw_gb_s: 1600.0,
            max_warps_per_sm: 32,
            max_load_vector_bytes: 16,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_nax_int8: false,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let options = ScheduleProgramOptions {
            min_ctas_per_sm: 1,
            physics,
            ..ScheduleProgramOptions::for_tests()
        };

        let t_in = TensorId(0);
        let t_out = TensorId(1);
        let f32_repr = seismic_lang::registry::representation("f32").unwrap();
        let make_view = |sid: u32| PhysicalView {
            storage: StorageId(sid),
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(64), SymExpr::Const(512)],
            strides: vec![SymExpr::Const(512), SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        };
        let program = LoopProgram {
            source_hash: 0xA590_0001,
            admit: AdmitContract::Standard,
            params: vec![],
            tensors: vec![
                TensorDecl {
                    id: t_in,
                    role: TensorRole::Input,
                    view: make_view(0),
                },
                TensorDecl {
                    id: t_out,
                    role: TensorRole::Output,
                    view: make_view(1),
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::Let {
                        dst: ValId(10),
                        dtype: DType::F32,
                        expr: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                    },
                )],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(t_out),
            use_edges: vec![],
            work_domains: vec![],
        };
        let tensor_map: HashMap<TensorId, &TensorDecl> =
            program.tensors.iter().map(|d| (d.id, d)).collect();

        let mk_parallel_stage = |stmt_base: u32,
                                 reads_tensors: HashSet<TensorId>,
                                 writes_tensors: HashSet<TensorId>,
                                 reads_vals: HashSet<ValId>,
                                 writes_vals: HashSet<ValId>,
                                 primary_output_val: Option<ValId>,
                                 primary_output_tensor: Option<TensorId>| {
            ExtractedStage {
                fusion_stage: FusionStage {
                    node: ScheduledNode {
                        work_domains: vec![],
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: (stmt_base..stmt_base + 32).map(StmtId).collect(),
                            parallel_output_axes: vec![0, 1],
                        },
                        mapping: ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![],
                    },
                    output_tile_extent: 512,
                    split_k: 1,
                    access: StageAccess::Root,
                },
                grid: DispatchGrid::Direct([
                    SymExpr::Const(64),
                    SymExpr::Const(512),
                    SymExpr::Const(1),
                ]),
                outer_parallel: vec![
                    OuterParallelLoop {
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                        extent: SymExpr::Const(64),
                    },
                    OuterParallelLoop {
                        axis: AxisId(1),
                        start: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                        extent: SymExpr::Const(512),
                    },
                ],
                has_inner_loop: false,
                delegated_inner_parallel_axes: vec![],
                writes_loop_local_scratch: false,
                contraction_selection: None,
                reads_tensors,
                writes_tensors,
                reads_vals,
                writes_vals,
                has_observable_effect: false,
                primary_output_val,
                primary_output_tensor,
                is_reduction: false,
            }
        };

        let stages = vec![
            mk_parallel_stage(
                0,
                HashSet::from([t_in]),
                HashSet::new(),
                HashSet::new(),
                HashSet::from([ValId(10)]),
                Some(ValId(10)),
                None,
            ),
            mk_parallel_stage(
                32,
                HashSet::new(),
                HashSet::from([t_out]),
                HashSet::from([ValId(10)]),
                HashSet::new(),
                None,
                Some(t_out),
            ),
        ];

        let mut builder = PlanBuilder::new(&program, target.clone());
        let (launch_ids, unresolved_cuts) = emit_fused_stages(
            &mut builder,
            &program,
            &tensor_map,
            &stages,
            &target,
            caps,
            &options,
        )
        .expect("emit_fused_stages must succeed with register-fitted block");
        assert_eq!(launch_ids.len(), 1, "two compatible stages must fuse into 1 launch");
        assert_eq!(unresolved_cuts, 0);

        let artifact = builder
            .finish(PlanOptimality::AnalyticalHeuristic { stages: 2 })
            .expect("PlanBuilder::finish must succeed");
        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(kernels.len(), 1);
        let kernel = kernels[0];

        // 1. Register-fitted 512 -> 256 thread ceiling must survive all the way to ScheduledKernel.
        let block_threads = kernel.block[0] * kernel.block[1] * kernel.block[2];
        assert!(
            block_threads <= 256,
            "emitted ScheduledKernel widened block_threads to {block_threads} past 256-thread fusion ceiling"
        );
        assert_eq!(kernel.block, [256, 1, 1]);

        // 2. Combined dynamic-caching union register budget (80 regs/thread) must be preserved
        //    and legal at the emitted block size (while illegal at the unfitted 512 threads).
        assert_eq!(kernel.budget.regs_per_thread, 80);
        assert!(check_resource_budget(kernel.budget, block_threads, &target).is_ok());
        assert!(check_resource_budget(kernel.budget, 512, &target).is_err());

        // 3. Full grid coverage across the 64x512 2D leaf parallel domain must be preserved
        //    with `col` tiled across CTAs at the downscaled 256-thread block size.
        assert_eq!(
            kernel.grid,
            DispatchGrid::Direct([
                SymExpr::CeilDiv(
                    Box::new(SymExpr::Const(512)),
                    Box::new(SymExpr::Const(256)),
                ),
                SymExpr::Const(64),
                SymExpr::Const(1),
            ]),
            "2D CTA-tiled leaf grid must cover all 64x512 elements after 512 -> 256 block downscale"
        );
    }

    #[test]
    fn contract_fuses_with_same_domain_inner_loop_epilogue_chain() {
        let out_t = TensorId(1);
        let contract = dummy_contract_stage(out_t);
        let mk_epilogue = |has_inner_loop: bool, reads_val: ValId, writes_val: ValId, n_ext: i64| {
            ExtractedStage {
                fusion_stage: FusionStage {
                    node: ScheduledNode {
                        work_domains: vec![WorkDomainId(2)],
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: vec![StmtId(2)],
                            parallel_output_axes: vec![0, 1],
                        },
                        mapping: ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![],
                    },
                    output_tile_extent: 32,
                    split_k: 1,
                    access: StageAccess::Root,
                },
                grid: DispatchGrid::Direct([
                    SymExpr::Const(1),
                    SymExpr::Const(n_ext),
                    SymExpr::Const(1),
                ]),
                outer_parallel: vec![
                    OuterParallelLoop {
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                        extent: SymExpr::Const(1),
                    },
                    OuterParallelLoop {
                        axis: AxisId(1),
                        start: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                        extent: SymExpr::Const(n_ext),
                    },
                ],
                has_inner_loop,
                delegated_inner_parallel_axes: vec![],
                writes_loop_local_scratch: false,
                contraction_selection: None,
                reads_tensors: HashSet::new(),
                writes_tensors: HashSet::new(),
                reads_vals: HashSet::from([reads_val]),
                writes_vals: HashSet::from([writes_val]),
                has_observable_effect: false,
                primary_output_val: Some(writes_val),
                primary_output_tensor: None,
                is_reduction: false,
            }
        };

        let bias = mk_epilogue(true, ValId(10), ValId(11), 64);
        let clamp = mk_epilogue(true, ValId(11), ValId(12), 64);
        let store = mk_epilogue(false, ValId(12), ValId(13), 64);
        let mismatched = mk_epilogue(true, ValId(10), ValId(14), 128);
        let unrelated_inner_loop = mk_epilogue(true, ValId(99), ValId(100), 64);

        let stages = vec![contract, bias, clamp, store, mismatched, unrelated_inner_loop];
        let test_target = test_cuda_target();
        let test_caps = test_cuda_caps();
        let compat = DriverLoweringCompat::new(
            &stages,
            &test_target,
            test_caps,
            test_target.max_grid_dim(test_caps.backend),
            GridSpecializationBounds::default(),
        );

        assert!(compat.stage_pair_compatible(0, 1));
        assert!(compat.stage_pair_compatible(0, 2));
        assert!(compat.stage_pair_compatible(1, 2));
        assert!(compat.stage_pair_compatible(2, 3));
        assert!(!compat.stage_pair_compatible(0, 4));
        assert!(!compat.stage_pair_compatible(1, 4));
        // An unrelated same-domain inner-loop stage (no SSA dataflow link, e.g.
        // `sum_parts` or `linear`'s `else` matmul) MUST NOT fuse with the
        // contraction or its epilogue chain.
        assert!(!compat.stage_pair_compatible(0, 5));
        assert!(!compat.stage_pair_compatible(1, 5));
        assert!(!compat.stage_pair_compatible(3, 5));
    }

    #[test]
    fn attention_project_repro_schedules_cleanly() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "attention_project_repro.seismic".into(),
            text: r#"
fn form_input[M, H, P, N](hidden: &tensor[M, P * H] f32, norm: &tensor[N] T,
    result: &mut tensor[M, H] U, epsilon: f32) where N >= 0 and ((N == H and P == 1) or (N == 0 and P >= 1)):
    if N == 0:
        sum_parts(hidden, result)
    else:
        rms_norm(hidden[:, 0:H], norm[0:H], result, epsilon)

fn sum_parts[M, H, P](parts: &tensor[M, P * H] f32, result: &mut tensor[M, H] U):
    parallel for row in 0..M:
        parallel for column in 0..H:
            let mut sum = f32(0.0)
            for part in 0..P:
                sum = sum + parts[row, part * H + column]
            result[row, column] = sum

fn scale_rows[M, N, S](x: &tensor[M, N] f32, scale: &tensor[S] f32, result: &mut tensor[M, N] U) where S >= 0 and S <= 1:
    let mut factor = f32(1.0)
    if S == 1:
        factor = scale[0]
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            result[rows, cols] = x[rows, cols] * factor

fn attention_project[M, D, PT, NM, Q, GR, K, V, IQ, IK, QS, GS, KS, VS, QB, GB, KB, VB](hidden: &tensor[M, PT * D] f32,
    input_norm: &tensor[NM] NW,
    query_weight: &tensor[Q, D] QW, gate_weight: &tensor[GR, D] GW,
    key_weight: &tensor[K, D] KW, value_weight: &tensor[V, D] VW,
    indexer_query_weight: &tensor[IQ, D] IQW, indexer_key_weight: &tensor[IK, D] IKW,
    epsilon: f32, project_mode: i32, query_scale: &tensor[QS] f32, gate_scale: &tensor[GS] f32,
    key_scale: &tensor[KS] f32, value_scale: &tensor[VS] f32,
    query_bound: &tensor[QB] f32, gate_bound: &tensor[GB] f32,
    key_bound: &tensor[KB] f32, value_bound: &tensor[VB] f32)
    -> (tensor[M, Q] Y, tensor[M, GR] Y, tensor[M, K] Y, tensor[M, V] Y, tensor[M, IQ] Y, tensor[M, IK] IY)
    where Q >= 0 and GR >= 0 and K >= 0 and V >= 0 and IQ >= 0 and IK >= 0 and QS >= 0 and QS <= 1 and GS >= 0 and GS <= 1 and KS >= 0 and KS <= 1 and VS >= 0 and VS <= 1 and QB >= 0 and GB >= 0 and KB >= 0 and VB >= 0 and (QB == 0 or D % QB == 0) and (GB == 0 or D % GB == 0) and (KB == 0 or D % KB == 0) and (VB == 0 or D % VB == 0) and NM >= 0 and ((NM == D and PT == 1) or (NM == 0 and PT >= 1)) and operands(QW) == operands(GW) and operands(QW) == operands(KW) and operands(QW) == operands(VW) and operands(QW) == operands(IQW) and operands(QW) == operands(IKW):
    let mut normalized = tensor[M, D] A
    let mut query = tensor[M, Q] Y
    let mut gate = tensor[M, GR] Y
    let mut key = tensor[M, K] Y
    let mut value = tensor[M, V] Y
    let mut indexer_query = tensor[M, IQ] Y
    let mut indexer_key = tensor[M, IK] IY
    let mut query_sum = tensor[M, Q] f32
    let mut gate_sum = tensor[M, GR] f32
    let mut key_sum = tensor[M, K] f32
    let mut value_sum = tensor[M, V] f32
    let mut indexer_query_sum = tensor[M, IQ] f32
    let mut indexer_key_sum = tensor[M, IK] f32
    form_input(hidden, input_norm, normalized, epsilon)
    if Q > 0 and project_mode == 0:
        linear(normalized, query_weight, query_sum)
        scale_rows(query_sum, query_scale, query)
    else:
        parallel for row in 0..M:
            parallel for column in 0..Q:
                query[row, column] = 0.0
    if GR > 0 and project_mode == 0:
        linear(normalized, gate_weight, gate_sum)
        scale_rows(gate_sum, gate_scale, gate)
    else:
        parallel for row in 0..M:
            parallel for column in 0..GR:
                gate[row, column] = 0.0
    if K > 0:
        linear(normalized, key_weight, key_sum)
        scale_rows(key_sum, key_scale, key)
    if V > 0:
        linear(normalized, value_weight, value_sum)
        scale_rows(value_sum, value_scale, value)
    if IQ > 0:
        linear(normalized, indexer_query_weight, indexer_query_sum)
        parallel for row in 0..M:
            parallel for column in 0..IQ:
                indexer_query[row, column] = indexer_query_sum[row, column]
    if IK > 0:
        linear(normalized, indexer_key_weight, indexer_key_sum)
        parallel for row in 0..M:
            parallel for column in 0..IK:
                indexer_key[row, column] = indexer_key_sum[row, column]
    return query, gate, key, value, indexer_query, indexer_key
"#.to_string(),
        });

        let module = check_source(sources).expect("check attention_project");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "attention_project")
            .expect("attention_project entry");
        let bindings = ElementBindings::new()
            .bind("NW", dense(DType::BF16))
            .bind("QW", representation("q4k@mma16").unwrap())
            .bind("GW", representation("q4k@mma16").unwrap())
            .bind("KW", representation("q4k@mma16").unwrap())
            .bind("VW", representation("q6k@mma16").unwrap())
            .bind("IQW", representation("q5k@mma16").unwrap())
            .bind("IKW", representation("q5k@mma16").unwrap())
            .bind("A", dense(DType::BF16))
            .bind("Y", dense(DType::BF16))
            .bind("IY", dense(DType::BF16));
        let entry = module.entry(info.id, &bindings).expect("instantiate");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let target = TargetContext {
            name: "sm121-test".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 2,
        };
        let res = crate::schedule_program(&prog, &target, caps);
        assert!(
            res.is_ok(),
            "attention_project (M=2, q4k/q6k/q5k@mma16) must schedule cleanly without stranding Lane SSA values: {:?}",
            res.err()
        );

        // Also verify CPU AVX-512 `Rows8` schedules every contraction in `attention_project`
        // as `WarpRowLayout::LanePerRow` with `tile_m >= 4` for prefill (`batch_m = 138`).
        let cpu_bindings = ElementBindings::new()
            .bind("NW", dense(DType::F32))
            .bind("QW", representation("q4k@rows8").unwrap())
            .bind("GW", representation("q4k@rows8").unwrap())
            .bind("KW", representation("q4k@rows8").unwrap())
            .bind("VW", representation("q6k@rows8").unwrap())
            .bind("IQW", representation("q4k@rows8").unwrap())
            .bind("IKW", representation("q4k@rows8").unwrap())
            .bind("A", dense(DType::BF16))
            .bind("Y", dense(DType::BF16))
            .bind("IY", dense(DType::BF16));
        let cpu_entry = module.entry(info.id, &cpu_bindings).expect("instantiate cpu");
        let cpu_prog = lift_entry(&cpu_entry, AdmitContract::Standard);
        let cpu_target = TargetContext {
            name: "x86_64-avx512-vnni".to_string(),
            max_threads_per_cta: 16,
            max_ctas_per_sm: 1,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 16384,
            reg_alloc_granularity: 1,
            supported_subgroup_sizes: [16, 16],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let cpu_caps = TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
            batch_m: 138,
        };
        let cpu_i8_opts = crate::ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
        let cpu_art = crate::schedule_program_with_options(&cpu_prog, &cpu_target, cpu_caps, &cpu_i8_opts)
            .expect("cpu attention_project must schedule");
        let mut checked_contracts = 0usize;
        let mut prequant_launches = 0usize;
        let mut contracts_with_prequant = 0usize;
        for node in cpu_art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                if k.graph
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, ScheduledNodeKind::PreQuantizeActI8 { .. }))
                {
                    prequant_launches += 1;
                }
                let has_contract = k
                    .graph
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }));
                if has_contract {
                    let mrw = k
                        .multi_row_warp_mapping
                        .as_ref()
                        .expect("CPU Rows8 contraction must schedule MultiRowWarpMapping");
                    assert_eq!(mrw.row_layout, crate::WarpRowLayout::LanePerRow);
                    assert!(
                        mrw.tile_m >= 4,
                        "CPU Rows8 prefill must register-block tile_m >= 4 (got {})",
                        mrw.tile_m
                    );
                    if !k.prequant_acts().is_empty() {
                        contracts_with_prequant += 1;
                    }
                    checked_contracts += 1;
                }
            }
        }
        assert!(checked_contracts >= 4, "expected >= 4 contraction launches");
        assert!(
            prequant_launches >= 1 && prequant_launches <= 2,
            "CPU Rows8 prefill attention_project must hoist & share activation pre-quantization (expected 1..=2 prequant launches for q4k/q6k, got {prequant_launches})"
        );
        assert_eq!(
            contracts_with_prequant, checked_contracts,
            "every CPU Rows8 prefill contraction must consume hoisted pre-quantized activations"
        );

        // Single-row decode (`batch_m = 1`) must NOT emit extra PreQuantizeActI8 launches.
        let cpu_decode_caps = TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
            batch_m: 1,
        };
        let cpu_decode_art = crate::schedule_program(&cpu_prog, &cpu_target, cpu_decode_caps)
            .expect("cpu decode attention_project must schedule");
        let decode_prequants = cpu_decode_art
            .step_graph()
            .nodes()
            .iter()
            .filter(|node| {
                matches!(
                    node,
                    crate::StepNode::Kernel(k)
                        if k.graph.nodes.iter().any(|n| matches!(n.kind, ScheduledNodeKind::PreQuantizeActI8 { .. }))
                )
            })
            .count();
        assert_eq!(
            decode_prequants, 0,
            "single-row decode (M=1) must stay zero-overhead with 0 PreQuantizeActI8 launches"
        );

        // mv5e2s #4 witness: CPU `Standard + WideF32` (`admit_quantized_act_i8: false`)
        // on multi-row prefill (`batch_m = 138`) must emit 0 `PreQuantizeActI8` launches.
        let wide_f32_opts = crate::ScheduleProgramOptions {
            admit_quantized_act_i8: false,
            ..crate::ScheduleProgramOptions::for_tests()
        };
        let cpu_wide_art =
            crate::schedule_program_with_options(&cpu_prog, &cpu_target, cpu_caps, &wide_f32_opts)
                .expect("cpu Standard+WideF32 attention_project must schedule");
        let wide_prequants = cpu_wide_art
            .step_graph()
            .nodes()
            .iter()
            .filter(|node| {
                matches!(
                    node,
                    crate::StepNode::Kernel(k)
                        if k.graph.nodes.iter().any(|n| matches!(n.kind, ScheduledNodeKind::PreQuantizeActI8 { .. }))
                )
            })
            .count();
        assert_eq!(
            wide_prequants, 0,
            "mv5e2s #4: CPU Standard + WideF32 must emit 0 PreQuantizeActI8 launches (got {wide_prequants})"
        );
    }

    #[test]
    fn dense_expand_and_vision_linear_inner_loop_epilogue_schedule_cleanly() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "dense_expand_and_vision_linear_repro.seismic".into(),
            text: r#"
fn form_input[M, H, P, N](hidden: &tensor[M, P * H] f32, norm: &tensor[N] T,
    result: &mut tensor[M, H] U, epsilon: f32) where N >= 0 and ((N == H and P == 1) or (N == 0 and P >= 1)):
    if N == 0:
        sum_parts(hidden, result)
    else:
        rms_norm(hidden[:, 0:H], norm[0:H], result, epsilon)

fn sum_parts[M, H, P](parts: &tensor[M, P * H] f32, result: &mut tensor[M, H] U):
    parallel for row in 0..M:
        parallel for column in 0..H:
            let mut sum = f32(0.0)
            for part in 0..P:
                sum = sum + parts[row, part * H + column]
            result[row, column] = sum

fn scale_rows[M, N, S](x: &tensor[M, N] f32, scale: &tensor[S] f32, result: &mut tensor[M, N] U) where S >= 0 and S <= 1:
    let mut factor = f32(1.0)
    if S == 1:
        factor = scale[0]
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            result[rows, cols] = x[rows, cols] * factor

fn activate[M, N](x: &tensor[M, N] T, result: &mut tensor[M, N] U, function: i32):
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            let a = f32(x[rows, cols])
            let mut value = a / (1.0 + exp(-a))
            if function == 1:
                let u = 0.7978845608028654 * (a + 0.044715 * (a * a * a))
                value = a / (1.0 + exp(-2.0 * u))
            if function == 2:
                let r = max(a, 0.0)
                value = r * r
            result[rows, cols] = value

fn cap_logit(z: f32, softcap: f32) -> f32:
    let mut result = z
    if softcap > 0.0:
        result = softcap * (2.0 / (1.0 + exp(-2.0 * z / softcap)) - 1.0)
    return result

fn glu[M, N](gate: &tensor[M, N] A, up: &tensor[M, N] A, result: &mut tensor[M, N] A, function: i32,
    limit: f32):
    if function == 3:
        let bits = bitcast_u32(limit)
        let gate_cap = bitcast_f32(bits & u32(4294901760))
        let up_cap = bitcast_f32((bits & u32(65535)) << u32(16))
        parallel for rows in 0..M:
            parallel for cols in 0..N:
                let g = f32(gate[rows, cols])
                let u = f32(up[rows, cols])
                let g_cap = cap_logit(g, gate_cap)
                let u_cap = cap_logit(u, up_cap)
                result[rows, cols] = g_cap * (1.0 / (1.0 + exp(-g))) * u_cap
    else:
        let mut clamped = tensor[M, N] f32
        parallel for rows in 0..M:
            parallel for cols in 0..N:
                let mut g = f32(gate[rows, cols])
                if g > limit:
                    g = limit
                clamped[rows, cols] = g
        activate(clamped, result, function)
        parallel for rows in 0..M:
            parallel for cols in 0..N:
                let mut u = f32(up[rows, cols])
                if u > limit:
                    u = limit
                if u < -limit:
                    u = -limit
                result[rows, cols] = f32(result[rows, cols]) * u

fn dense_expand[M, O, H, PT, NM, F, GS, US, GB, UB, LB](residual: &tensor[M, PT * H] f32, norm: &tensor[NM] NW,
    gate_weight: &tensor[F, H] GW, up_weight: &tensor[F, H] UW,
    out_rows: &tensor[O] i32, eps: f32, activation: i32,
    gate_scale: &tensor[GS] f32, up_scale: &tensor[US] f32, gate_bound: &tensor[GB] f32,
    up_bound: &tensor[UB] f32, glu_limit: &host tensor[0, LB] i32) -> tensor[O, F] A where NM >= 0 and ((NM == H and PT == 1) or (NM == 0 and PT >= 1)) and LB >= 0 and GS >= 0 and US >= 0 and GS <= 1 and US <= 1 and GB >= 0 and UB >= 0 and (GB == 0 or H % GB == 0) and (UB == 0 or H % UB == 0) and operands(GW) == operands(UW):
    let mut selected = tensor[O, PT * H] f32
    parallel for row in 0..O:
        parallel for col in 0..PT * H:
            selected[row, col] = residual[out_rows[row], col]
    let mut normalized = tensor[O, H] A
    let mut gate_sum = tensor[O, F] f32
    let mut up_sum = tensor[O, F] f32
    let mut gate = tensor[O, F] A
    let mut up = tensor[O, F] A
    let mut product = tensor[O, F] A
    form_input(selected, norm, normalized, eps)
    linear(normalized, gate_weight, gate_sum)
    linear(normalized, up_weight, up_sum)
    scale_rows(gate_sum, gate_scale, gate)
    scale_rows(up_sum, up_scale, up)
    let mut limit = f32(inf)
    if LB > 0:
        limit = bitcast_f32(u32(LB))
    glu(gate, up, product, activation, limit)
    return product

fn vision_linear_epilogue[M, N, K, NB, NC](x: &tensor[M, K] A, weight: &tensor[N, K] W,
    bias: &tensor[NB, N] f32, clamp: &tensor[NC] f32) -> tensor[M, N] f32
    where NB >= 0 and NB <= 1 and NC >= 0 and NC <= 1:
    let mut out = tensor[M, N] f32
    parallel for row in 0..M:
        parallel for output in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(x[row, k]), f32(weight[output, k]), acc)
            for b in 0..NB:
                acc = acc + bias[b, output]
            for c in 0..NC:
                let lo = -clamp[c]
                let hi = clamp[c]
                if acc < lo:
                    acc = lo
                if acc > hi:
                    acc = hi
            out[row, output] = acc
    return out
"#.to_string(),
        });

        let module = check_source(sources).expect("check dense_expand + vision_linear_epilogue");
        let target = TargetContext {
            name: "sm121-test".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 2,
        };

        // 1. dense_expand (NW=bf16, GW=q4k@mma16, UW=q4k@mma16, A=bf16, M=2)
        let de_info = module
            .entries()
            .iter()
            .find(|e| e.name == "dense_expand")
            .expect("dense_expand entry");
        let de_bindings = ElementBindings::new()
            .bind("NW", dense(DType::BF16))
            .bind("GW", representation("q4k@mma16").unwrap())
            .bind("UW", representation("q4k@mma16").unwrap())
            .bind("A", dense(DType::BF16));
        let de_entry = module.entry(de_info.id, &de_bindings).expect("instantiate dense_expand");
        let de_prog = lift_entry(&de_entry, AdmitContract::Standard);
        let de_res = crate::schedule_program(&de_prog, &target, caps);
        assert!(
            de_res.is_ok(),
            "dense_expand (M=2, q4k@mma16) must schedule cleanly without stranding Lane SSA values: {:?}",
            de_res.err()
        );

        // 2. vision_linear-style Contract -> 0..NB bias -> 0..NC clamp -> store
        let vl_info = module
            .entries()
            .iter()
            .find(|e| e.name == "vision_linear_epilogue")
            .expect("vision_linear_epilogue entry");
        let vl_bindings = ElementBindings::new()
            .bind("A", dense(DType::BF16))
            .bind("W", dense(DType::BF16));
        let vl_entry = module
            .entry(vl_info.id, &vl_bindings)
            .expect("instantiate vision_linear_epilogue");
        let vl_prog = lift_entry(&vl_entry, AdmitContract::Standard);
        let vl_art = crate::schedule_program(&vl_prog, &target, caps)
            .expect("vision_linear inner-loop epilogue must fuse and schedule cleanly");
        assert_eq!(
            vl_art.step_graph().nodes().len(),
            1,
            "vision_linear Contract -> bias -> clamp -> store must fuse into 1 launch"
        );
    }

    #[test]
    fn four_decode_bottleneck_kernels_schedule_multi_cta_and_cta_coop() {
        use crate::StepNode;
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        fn strip_native_blocks(src: &str) -> String {
            let mut out = String::with_capacity(src.len());
            let mut skipping = false;
            for line in src.lines() {
                if line.starts_with("native ") || line.starts_with("projection ") {
                    skipping = true;
                    continue;
                }
                if skipping {
                    if !line.is_empty()
                        && !line.starts_with(' ')
                        && !line.starts_with('\t')
                        && !line.starts_with('#')
                    {
                        skipping = false;
                    } else {
                        continue;
                    }
                }
                out.push_str(line);
                out.push('\n');
            }
            out
        }

        let mut sources = seismic_std::sources();
        for (name, text) in [
            (
                "verify_rows.seismic",
                include_str!("../../../../../engine/kernels/kernels/verify_rows.seismic"),
            ),
            (
                "rounding.seismic",
                include_str!("../../../../../engine/kernels/kernels/rounding.seismic"),
            ),
            (
                "functions.seismic",
                include_str!("../../../../../engine/kernels/kernels/functions.seismic"),
            ),
            (
                "feed_forward.seismic",
                include_str!("../../../../../engine/kernels/kernels/feed_forward.seismic"),
            ),
            (
                "attention.seismic",
                include_str!("../../../../../engine/kernels/kernels/attention.seismic"),
            ),
            (
                "sampling.seismic",
                include_str!("../../../../../engine/kernels/kernels/sampling.seismic"),
            ),
        ] {
            sources.push(SourceFile {
                path: name.to_string(),
                text: strip_native_blocks(text),
            });
        }
        let module = check_source(sources).expect("check all engine kernels");
        let target = TargetContext {
            name: "sm121-test".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };

        let schedule_entry = |name: &str, bindings: ElementBindings| {
            let info = module.entries().iter().find(|e| e.name == name).unwrap();
            let entry = module.entry(info.id, &bindings).unwrap();
            let prog = lift_entry(&entry, AdmitContract::Standard);
            crate::schedule_program(&prog, &target, caps).unwrap()
        };

        // 1. dense_expand: with decode `O = 1` (`<= MAX_SAFE_GRID_YZ`), trailing `glu`
        //    fuses into the MRW dual-Contract kernel with 2D tiled grid `[CeilDiv(F, ...), 1, 1]`.
        let de_info = module
            .entries()
            .iter()
            .find(|e| e.name == "dense_expand")
            .unwrap();
        let de_entry = module
            .entry(
                de_info.id,
                &ElementBindings::new()
                    .bind("NW", dense(DType::BF16))
                    .bind("GW", representation("q4k@mma16").unwrap())
                    .bind("UW", representation("q4k@mma16").unwrap())
                    .bind("A", dense(DType::BF16)),
            )
            .unwrap();
        let mut de_statics = std::collections::BTreeMap::new();
        de_statics.insert("O".to_string(), 1u64);
        let de_prog = seismic_loop_ir::lift::try_lift_entry_with_statics(
            &de_entry,
            AdmitContract::Standard,
            &de_statics,
        )
        .unwrap();
        let de_art = crate::schedule_program(&de_prog, &target, caps).unwrap();
        let de_kernels: Vec<_> = de_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        // `glu` now fuses directly into the MRW dual-Contract kernel (`de_kernels.len() == 2`).
        let glu_k = de_kernels.last().expect("dense_expand dual-Contract+glu kernel");
        assert!(
            matches!(
                glu_k.grid(),
                DispatchGrid::Direct([SymExpr::CeilDiv(_, _), _, SymExpr::Const(1)])
            ),
            "dense_expand dual-Contract+glu kernel must be 2D tiled, got grid={:?}",
            glu_k.grid()
        );
        assert!(
            glu_k.multi_row_warp_mapping().is_some() || glu_k.block() == [256, 1, 1],
            "dense_expand trailing kernel must be MRW-fused or 2D CtaTiled, got block={:?}",
            glu_k.block()
        );

        // 2. attention_decode_k8v4: with legally bounded `F = 2` (`<= MAX_SAFE_GRID_YZ`),
        //    `k0` must promote from `[F, M, 1]` block=512 to 3D CTA-coop `[KV, M, F]`
        //    block=128 with 3 CtaDirect bindings.
        let attn_info = module
            .entries()
            .iter()
            .find(|e| e.name == "attention_decode_k8v4")
            .unwrap();
        let attn_entry = module
            .entry(attn_info.id, &ElementBindings::new().bind("A", dense(DType::BF16)))
            .unwrap();
        let mut attn_statics = std::collections::BTreeMap::new();
        attn_statics.insert("F".to_string(), 2u64);
        let attn_prog = seismic_loop_ir::lift::try_lift_entry_with_statics(
            &attn_entry,
            AdmitContract::Standard,
            &attn_statics,
        )
        .unwrap();
        let attn_art = crate::schedule_program(&attn_prog, &target, caps).unwrap();
        let attn_kernels: Vec<_> = attn_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let k0 = attn_kernels[0];
        assert_eq!(k0.block(), [128, 1, 1], "attention_decode_k8v4 k0 must use 128-thread CTA-coop");
        assert!(
            !matches!(k0.grid(), DispatchGrid::Direct([_, _, SymExpr::Const(1)])),
            "attention_decode_k8v4 k0 must bind 3D grid [KV, M, F], got {:?}",
            k0.grid()
        );
        assert!(
            k0.coordinate_map()
                .bindings
                .iter()
                .any(|(_, b)| matches!(b, AxisBinding::CtaDirect { dim: GpuAxisDim::Z, .. }))
                && k0
                    .coordinate_map()
                    .bindings
                    .iter()
                    .any(|(_, b)| matches!(b, AxisBinding::CtaDirect { dim: GpuAxisDim::Y, .. }))
                && k0
                    .coordinate_map()
                    .bindings
                    .iter()
                    .any(|(_, b)| matches!(b, AxisBinding::CtaDirect { dim: GpuAxisDim::X, .. })),
            "attention_decode_k8v4 k0 must have 3 CtaDirect bindings (X, Y, Z), got {:?}",
            k0.coordinate_map().bindings
        );
        let k1 = attn_kernels[1];
        assert_eq!(k1.block(), [128, 1, 1]);

        // 3. sample_rows & shape_rows: 1D row-coop 512-thread CTAs.
        for name in ["sample_rows", "shape_rows"] {
            let art = schedule_entry(name, ElementBindings::new());
            let ks: Vec<_> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            assert_eq!(ks.len(), 1, "{name} should schedule as 1 kernel");
            assert_eq!(ks[0].block(), [512, 1, 1]);
        }
    }

    #[test]
    fn as30_reshaped_2d_contraction_rejects_padded_inner_strides_and_lossy_casts() {
        use crate::StepNode;
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract, PureExpr, Stmt};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "as30_reshaped_contraction.seismic".into(),
            text: r#"
fn reshaped_proj[M, Q, W, N](
    x: &tensor[M, Q, W] A,
    w: &tensor[N, Q * W] WT,
    out: &mut tensor[M, N] f32,
):
    let K = Q * W
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(x[row, k / W, k % W]), f32(w[col, k]), acc)
            out[row, col] = acc
"#
            .into(),
        });
        let module = check_source(sources).expect("check as30_reshaped_contraction");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "reshaped_proj")
            .expect("reshaped_proj entry");
        let entry = module
            .entry(
                info.id,
                &ElementBindings::new()
                    .bind("A", dense(DType::BF16))
                    .bind("WT", representation("q4k@mma16").unwrap()),
            )
            .expect("instantiate reshaped_proj");
        let base_prog = lift_entry(&entry, AdmitContract::Standard);

        let target = TargetContext {
            name: "sm121-test".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };

        let has_promoted_contraction = |prog: &seismic_loop_ir::LoopProgram| -> bool {
            let art = crate::schedule_program(prog, &target, caps).expect("schedule reshaped_proj");
            art.step_graph().nodes().iter().any(|n| match n {
                StepNode::Kernel(k) => k
                    .graph()
                    .nodes
                    .iter()
                    .any(|node| matches!(node.kind, ScheduledNodeKind::Contract { .. })),
                _ => false,
            })
        };

        // 1. Contiguous `[1, 2, 32]` with strides `[64, 32, 1]` MUST promote.
        let mut contig_prog = base_prog.clone();
        contig_prog.tensors[0].view.extents =
            vec![SymExpr::Const(1), SymExpr::Const(2), SymExpr::Const(32)];
        contig_prog.tensors[0].view.strides =
            vec![SymExpr::Const(64), SymExpr::Const(32), SymExpr::Const(1)];
        assert!(
            has_promoted_contraction(&contig_prog),
            "AS-30 baseline: contiguous [1, 2, 32] strides [64, 32, 1] must promote to 2D contraction"
        );

        // 2. Padded `[1, 2, 32]` with strides `[96, 64, 1]` MUST NOT promote.
        let mut padded_prog = contig_prog.clone();
        padded_prog.tensors[0].view.strides =
            vec![SymExpr::Const(96), SymExpr::Const(64), SymExpr::Const(1)];
        assert!(
            !has_promoted_contraction(&padded_prog),
            "AS-30: padded inner strides [96, 64, 1] for [1, 2, 32] must NOT flatten into 2D contraction"
        );

        // 3. Narrowing/signed-truncating cast (`U32 -> I32`) on `w[col, k]` index MUST NOT promote.
        fn wrap_w_k_index_in_cast(
            block: &mut seismic_loop_ir::Block,
            w_tid: TensorId,
            from: DType,
            to: DType,
        ) -> bool {
            let mut wrapped = false;
            for (_, stmt) in &mut block.stmts {
                match stmt {
                    Stmt::Load {
                        tensor, indices, ..
                    } if *tensor == w_tid && indices.len() == 2 => {
                        let orig = indices[1].clone();
                        indices[1] = PureExpr::Cast {
                            arg: Box::new(orig),
                            from,
                            to,
                        };
                        wrapped = true;
                    }
                    Stmt::For { body, .. } => {
                        wrapped |= wrap_w_k_index_in_cast(body, w_tid, from, to);
                    }
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        wrapped |= wrap_w_k_index_in_cast(then_block, w_tid, from, to);
                        wrapped |= wrap_w_k_index_in_cast(else_block, w_tid, from, to);
                    }
                    _ => {}
                }
            }
            wrapped
        }
        let w_tid = contig_prog.tensors[1].id;
        for (from, to) in [
            (DType::U32, DType::I32),
            (DType::U64, DType::U32),
            (DType::I32, DType::F32),
        ] {
            let mut cast_prog = contig_prog.clone();
            assert!(
                wrap_w_k_index_in_cast(&mut cast_prog.body, w_tid, from, to),
                "expected to wrap w[col, k] load index"
            );
            assert!(
                !has_promoted_contraction(&cast_prog),
                "AS-30: lossy cast {from:?} -> {to:?} on index must NOT be stripped for 2D contraction"
            );
        }
    }

    #[test]
    fn vision_linear_nontrivial_epilogue_demotes_mma_tile_grid() {
        use crate::StepNode;
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::{lift_entry, AdmitContract};
        use seismic_operand::{MmaElem, MmaSpec};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "vision_linear_mma_demote.seismic".into(),
            text: r#"
fn vision_linear_mma[M, N, K, NB](
    x: &tensor[M, K] A,
    weight: &tensor[N, K] W,
    bias: &tensor[NB, N] f32,
    out: &mut tensor[M, N] f32,
):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut sum = f32(0.0)
            for k in 0..K:
                sum = fma(f32(x[row, k]), f32(weight[col, k]), sum)
            for b in 0..NB:
                sum = sum + bias[b, col]
            out[row, col] = sum
"#
            .into(),
        });
        let module = check_source(sources).expect("check vision_linear_mma");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "vision_linear_mma")
            .expect("vision_linear_mma entry");
        let entry = module
            .entry(
                info.id,
                &ElementBindings::new()
                    .bind("A", dense(DType::F16))
                    .bind("W", dense(DType::BF16)),
            )
            .expect("instantiate vision_linear_mma");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let target = TargetContext {
            name: "sm120-mma-test".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 128,
        };

        let art = crate::schedule_program(&prog, &target, caps)
            .expect("vision_linear_mma must schedule cleanly");
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(kernels.len(), 1, "vision_linear_mma must fuse into 1 launch");
        assert!(
            kernels[0].tile_pipeline().is_none(),
            "Contract fused with non-trivial inner-loop epilogue must NOT attach MMA TilePipelineSpec"
        );
        assert!(
            !matches!(
                kernels[0].grid(),
                DispatchGrid::Direct([SymExpr::CeilDiv(..), SymExpr::CeilDiv(..), SymExpr::Const(1)])
            ),
            "Contract fused with non-trivial epilogue must use standard contraction grid, got {:?}",
            kernels[0].grid()
        );
    }

    #[test]
    fn as32_transposed_mma_epilogue_store_demotes_mma() {
        use crate::StepNode;
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::{lift_entry, AdmitContract};
        use seismic_operand::{MmaElem, MmaSpec};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "as32_transposed_gemm.seismic".into(),
            text: r#"
fn transposed_gemm[M, N, K](x: &tensor[M, K] A, w: &tensor[N, K] W, y: &mut tensor[N, M] f32):
    parallel for row in 0..M:
        parallel for col in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = acc + f32(x[row, k]) * f32(w[col, k])
            y[col, row] = acc
"#
            .into(),
        });
        let module = check_source(sources).expect("check transposed_gemm");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "transposed_gemm")
            .expect("transposed_gemm entry");
        let entry = module
            .entry(
                info.id,
                &ElementBindings::new()
                    .bind("A", dense(DType::F16))
                    .bind("W", dense(DType::F16)),
            )
            .expect("bind transposed_gemm");
        let prog = lift_entry(&entry, AdmitContract::Standard);
        let target = TargetContext {
            name: "cuda-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 128,
        };
        let art = crate::schedule_program(&prog, &target, caps)
            .expect("transposed_gemm must schedule cleanly");
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(kernels.len(), 1);
        assert!(
            kernels[0].tile_pipeline().is_none(),
            "transposed epilogue store y[col, row] = acc must NOT attach MMA TilePipelineSpec"
        );
    }

    #[test]
    fn as33_rank3_external_contraction_attaches_contiguous_bind_requirement() {
        use crate::StepNode;
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "as33_reshaped_proj.seismic".into(),
            text: r#"
fn reshaped_proj[M, D, Q, W](x: &tensor[M, Q, W] A, w: &tensor[D, Q * W] OW, y: &mut tensor[M, D] f32):
    linear(reshape(x, (M, Q * W)), w, y)
"#
            .into(),
        });
        let module = check_source(sources).expect("check reshaped_proj");
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "reshaped_proj")
            .expect("reshaped_proj entry");
        let entry = module
            .entry(
                info.id,
                &ElementBindings::new()
                    .bind("A", dense(DType::BF16))
                    .bind("OW", representation("q4k@mma16").unwrap()),
            )
            .expect("bind reshaped_proj");
        let mut prog = lift_entry(&entry, AdmitContract::Standard);
        let target = TargetContext {
            name: "cuda-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };

        let art = crate::schedule_program(&prog, &target, caps)
            .expect("reshaped_proj must schedule cleanly");
        assert!(
            art.bind_requirements().iter().any(|r| {
                r.tensor == TensorId(0)
                    && r.requirement == seismic_operand::BindRequirement::ContiguousLayout
            }),
            "external rank-3 flattened contraction must attach BindRequirement::ContiguousLayout, got {:?}",
            art.bind_requirements()
        );

        // Padded outer stride (`strides[0] != extents[1] * extents[2]`) must refuse promotion.
        prog.tensors[0].view.strides[0] = SymExpr::Const(999999);
        let art_padded = crate::schedule_program(&prog, &target, caps)
            .expect("padded reshaped_proj must schedule cleanly without flattening");
        let has_contract = art_padded.step_graph().nodes().iter().any(|n| match n {
            StepNode::Kernel(k) => k
                .graph()
                .nodes
                .iter()
                .any(|gn| matches!(gn.kind, ScheduledNodeKind::Contract { .. })),
            _ => false,
        });
        assert!(
            !has_contract,
            "rank-3 tensor with non-contiguous outer stride must not be flattened into Contract"
        );
    }

    #[test]
    fn qwen35_4b_workspace_has_zero_quadratic_attention_and_zero_o_sv_readout() {
        use crate::StepNode;
        use seismic_lang::checked::{SourceFile, check_source};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::lift::try_lift_entry_with_statics;
        use seismic_loop_ir::{AdmitContract, SymExpr, TensorId, TensorRole};
        use std::collections::{BTreeMap, HashMap, HashSet};

        fn strip_native_blocks(src: &str) -> String {
            let mut out = String::with_capacity(src.len());
            let mut skipping = false;
            for line in src.lines() {
                if line.starts_with("native ") || line.starts_with("projection ") {
                    skipping = true;
                    continue;
                }
                if skipping {
                    if !line.is_empty()
                        && !line.starts_with(' ')
                        && !line.starts_with('\t')
                        && !line.starts_with('#')
                    {
                        skipping = false;
                    } else {
                        continue;
                    }
                }
                out.push_str(line);
                out.push('\n');
            }
            out
        }

        fn eval_sym(expr: &SymExpr, extents: &HashMap<(TensorId, usize), i64>) -> i64 {
            match expr {
                SymExpr::Const(c) => *c,
                SymExpr::Extent { tensor, axis } => *extents
                    .get(&(*tensor, *axis))
                    .unwrap_or_else(|| panic!("unbound Extent({tensor:?}, {axis}) in {expr:?}")),
                SymExpr::Add(a, b) => eval_sym(a, extents) + eval_sym(b, extents),
                SymExpr::Sub(a, b) => eval_sym(a, extents) - eval_sym(b, extents),
                SymExpr::Mul(a, b) => eval_sym(a, extents) * eval_sym(b, extents),
                SymExpr::FloorDiv(a, b) => eval_sym(a, extents).div_euclid(eval_sym(b, extents)),
                SymExpr::CeilDiv(a, b) => {
                    let num = eval_sym(a, extents);
                    let den = eval_sym(b, extents);
                    (num + den - 1) / den
                }
                SymExpr::Max(a, b) => eval_sym(a, extents).max(eval_sym(b, extents)),
                SymExpr::Min(a, b) => eval_sym(a, extents).min(eval_sym(b, extents)),
                other => panic!("unexpected SymExpr in workspace size: {other:?}"),
            }
        }

        let mut sources = seismic_std::sources();
        for (name, text) in [
            (
                "verify_rows.seismic",
                include_str!("../../../../../engine/kernels/kernels/verify_rows.seismic"),
            ),
            (
                "rounding.seismic",
                include_str!("../../../../../engine/kernels/kernels/rounding.seismic"),
            ),
            (
                "functions.seismic",
                include_str!("../../../../../engine/kernels/kernels/functions.seismic"),
            ),
            (
                "attention.seismic",
                include_str!("../../../../../engine/kernels/kernels/attention.seismic"),
            ),
            (
                "readout.seismic",
                include_str!("../../../../../engine/kernels/kernels/readout.seismic"),
            ),
        ] {
            sources.push(SourceFile {
                path: name.to_string(),
                text: strip_native_blocks(text),
            });
        }
        let module = check_source(sources).expect("check attention + readout kernels");
        let target = TargetContext {
            name: "sm120-rtx5090".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![crate::MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: crate::MmaElem::BF16,
                b: crate::MmaElem::BF16,
                acc: crate::MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 64,
        };

        fn collect_stmt_tensors(stmt: &seismic_loop_ir::Stmt, out: &mut HashSet<TensorId>) {
            match stmt {
                seismic_loop_ir::Stmt::Load { tensor, .. }
                | seismic_loop_ir::Stmt::Store { tensor, .. }
                | seismic_loop_ir::Stmt::Atomic { tensor, .. } => {
                    out.insert(*tensor);
                }
                seismic_loop_ir::Stmt::Repack { src, dst, .. } => {
                    out.insert(*src);
                    out.insert(*dst);
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    for (_, s) in &then_block.stmts {
                        collect_stmt_tensors(s, out);
                    }
                    for (_, s) in &else_block.stmts {
                        collect_stmt_tensors(s, out);
                    }
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    for (_, s) in &body.stmts {
                        collect_stmt_tensors(s, out);
                    }
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    for (_, s) in &cond_block.stmts {
                        collect_stmt_tensors(s, out);
                    }
                    for (_, s) in &body.stmts {
                        collect_stmt_tensors(s, out);
                    }
                }
                _ => {}
            }
        }
        fn index_stmts<'a>(
            block: &'a seismic_loop_ir::Block,
            map: &mut HashMap<seismic_loop_ir::StmtId, &'a seismic_loop_ir::Stmt>,
        ) {
            for (sid, s) in &block.stmts {
                map.insert(*sid, s);
                match s {
                    seismic_loop_ir::Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        index_stmts(then_block, map);
                        index_stmts(else_block, map);
                    }
                    seismic_loop_ir::Stmt::For { body, .. } => index_stmts(body, map),
                    seismic_loop_ir::Stmt::While {
                        cond_block, body, ..
                    } => {
                        index_stmts(cond_block, map);
                        index_stmts(body, map);
                    }
                    _ => {}
                }
            }
        }

        let plan_ws = |prog: &seismic_loop_ir::LoopProgram, art: &crate::CompiledArtifact| {
            let mut stmt_map = HashMap::new();
            index_stmts(&prog.body, &mut stmt_map);
            let kernels: Vec<&crate::ScheduledKernel> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let scratch_decls: Vec<&seismic_loop_ir::TensorDecl> = prog
                .tensors
                .iter()
                .filter(|d| d.role == TensorRole::Scratch)
                .collect();
            let kernel_refs: Vec<(HashSet<seismic_loop_ir::ValId>, HashSet<TensorId>)> = kernels
                .iter()
                .map(|k| {
                    let mut tids = HashSet::new();
                    for gn in &k.graph().nodes {
                        match &gn.kind {
                            ScheduledNodeKind::ControlOrScalar { block } => {
                                for (_, s) in &block.stmts {
                                    collect_stmt_tensors(s, &mut tids);
                                }
                            }
                            ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
                            | ScheduledNodeKind::Contract { stmts, .. }
                            | ScheduledNodeKind::PartitionedReduce { stmts, .. }
                            | ScheduledNodeKind::ChunkedWy { stmts, .. } => {
                                for sid in stmts {
                                    if let Some(s) = stmt_map.get(sid) {
                                        collect_stmt_tensors(s, &mut tids);
                                    }
                                }
                            }
                            ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                                tids.insert(spec.src_tensor);
                                tids.insert(spec.dst_scratch_tensor);
                            }
                        }
                    }
                    (HashSet::new(), tids)
                })
                .collect();
            crate::plan_program_scratch_workspace(
                prog,
                art.dag_scratch_plans(),
                &kernels,
                &scratch_decls,
                &HashSet::new(),
                &kernel_refs,
            )
            .expect("plan_program_scratch_workspace must succeed")
        };

        // 1. `readout_selected_rows` (V=248320, D=2560, PT=1, NM=2560):
        //    must have ZERO term proportional to Dim(O) * Dim(Sv)!
        let readout_info = module
            .entries()
            .iter()
            .find(|e| e.name == "readout_selected_rows")
            .unwrap();
        let readout_entry = module
            .entry(
                readout_info.id,
                &ElementBindings::new()
                    .bind("A", dense(DType::BF16))
                    .bind("NW", dense(DType::F32))
                    .bind("OW", dense(DType::BF16)),
            )
            .unwrap();
        let readout_statics = BTreeMap::from([
            ("V".to_string(), 248_320u64),
            ("D".to_string(), 2_560u64),
            ("PT".to_string(), 1u64),
            ("NM".to_string(), 2_560u64),
        ]);
        let readout_prog =
            try_lift_entry_with_statics(&readout_entry, AdmitContract::Standard, &readout_statics)
                .unwrap();
        let readout_art = crate::schedule_program(&readout_prog, &target, caps).unwrap();
        let readout_ws = plan_ws(&readout_prog, &readout_art);
        // Bind O=4096 (out_rows axis 0 = TensorId(3)) and Sv=248320 (selected axis 0 = TensorId(4)).
        let mut readout_ext_a = HashMap::new();
        readout_ext_a.insert((TensorId(0), 0), 4096); // M
        readout_ext_a.insert((TensorId(3), 0), 4096); // O
        readout_ext_a.insert((TensorId(4), 0), 1024); // Sv = 1024
        let mut readout_ext_b = readout_ext_a.clone();
        readout_ext_b.insert((TensorId(4), 0), 248_320); // Sv = 248,320
        let ws_sv_small = eval_sym(&readout_ws.total_workspace_bytes, &readout_ext_a);
        let ws_sv_full = eval_sym(&readout_ws.total_workspace_bytes, &readout_ext_b);
        eprintln!(
            "[Qwen3.5-4B] readout_selected_rows workspace = {:?}\n  @ O=4096, Sv=1024: {} bytes\n  @ O=4096, Sv=248320: {} bytes",
            readout_ws.total_workspace_bytes, ws_sv_small, ws_sv_full
        );
        assert_eq!(
            ws_sv_small, ws_sv_full,
            "readout_selected_rows workspace must be independent of Sv (zero O*Sv term), got {ws_sv_small} vs {ws_sv_full}"
        );
        assert!(
            ws_sv_full < 128 * 1024 * 1024,
            "readout_selected_rows workspace at O=4096, Sv=248320 must be < 128 MiB, got {ws_sv_full} bytes"
        );

        // 2. `attention_prefill` & `attention_decode` (KV=4, G=4, W=256):
        //    must have ZERO quadratic Dim(M)*Dim(T) or Dim(M)*Dim(M) term, and
        //    total workspace at M=4096, T=32768 must be < 256 MiB (NOT 118 GB!).
        for entry_name in ["attention_decode", "attention_prefill"] {
            let info = module
                .entries()
                .iter()
                .find(|e| e.name == entry_name)
                .unwrap();
            let entry = module
                .entry(info.id, &ElementBindings::new().bind("A", dense(DType::BF16)))
                .unwrap();
            let mut statics = BTreeMap::from([
                ("KV".to_string(), 4u64),
                ("G".to_string(), 4u64),
                ("P".to_string(), 32u64),
                ("S".to_string(), 192u64),
                ("I".to_string(), 256u64),
                ("U".to_string(), 0u64),
                ("F".to_string(), 1u64),
                ("NQ".to_string(), 1u64),
                ("N".to_string(), 1u64),
                ("NV".to_string(), 0u64),
                ("R".to_string(), 1u64),
                ("SK".to_string(), 0u64),
                ("RA".to_string(), 0u64),
                ("RT".to_string(), 0u64),
                ("RO".to_string(), 0u64),
                ("VK".to_string(), 0u64),
                ("KR".to_string(), 0u64),
                ("AB".to_string(), 0u64),
                ("KS".to_string(), 0u64),
                ("TS".to_string(), 0u64),
            ]);
            if entry_name == "attention_prefill" {
                statics.insert("B".to_string(), 0u64);
                statics.insert("BR".to_string(), 1u64);
            }
            let prog =
                try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics).unwrap();
            let art = crate::schedule_program(&prog, &target, caps).unwrap();
            let ws = plan_ws(&prog, &art);

            // Bind M=4096 on query (TensorId(0), axis 0) and T on history_key (axis 0).
            let hist_k_tid = prog
                .tensors
                .iter()
                .find(|d| {
                    d.role == TensorRole::InOut
                        && d.view.extents.len() == 3
                        && matches!(d.view.extents[1], SymExpr::Const(4))
                })
                .map(|d| d.id)
                .expect("history_key tensor");
            let mut ext_t_small = HashMap::new();
            ext_t_small.insert((TensorId(0), 0), 4096); // M
            ext_t_small.insert((hist_k_tid, 0), 1024); // T = 1024
            let mut ext_t_large = ext_t_small.clone();
            ext_t_large.insert((hist_k_tid, 0), 32_768); // T = 32768
            let ws_t_small = eval_sym(&ws.total_workspace_bytes, &ext_t_small);
            let ws_t_large = eval_sym(&ws.total_workspace_bytes, &ext_t_large);
            eprintln!(
                "[Qwen3.5-4B] {entry_name} workspace = {:?}\n  @ M=4096, T=1024: {} bytes\n  @ M=4096, T=32768: {} bytes ({:.2} MiB)",
                ws.total_workspace_bytes,
                ws_t_small,
                ws_t_large,
                ws_t_large as f64 / (1024.0 * 1024.0)
            );
            assert_eq!(
                ws_t_small, ws_t_large,
                "{entry_name} workspace must be independent of T (zero M*T term), got {ws_t_small} vs {ws_t_large}"
            );
            assert!(
                ws_t_large < 1024 * 1024 * 1024,
                "{entry_name} workspace at M=4096, T=32768 must be < 1 GiB (linear in M, zero M*T/M*M), got {ws_t_large} bytes"
            );
            // Verify strict linearity in M (zero M*M quadratic term!):
            // ratio of workspace at M=4096 vs M=1024 must be <= 4.1x (NOT ~16x!).
            let mut ext_m_small = ext_t_large.clone();
            ext_m_small.insert((TensorId(0), 0), 1024);
            let ws_m_small = eval_sym(&ws.total_workspace_bytes, &ext_m_small);
            assert!(
                ws_t_large <= ws_m_small * 4 + 4096,
                "{entry_name} workspace must be linear in M (zero M*M term): M=1024 -> {ws_m_small}, M=4096 -> {ws_t_large}"
            );
        }
    }

    #[test]
    fn as51_online_softmax_split_rejects_scaled_l_recurrence() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            ControlScopeId, PhysicalView, PureBinaryOp, PureMathOp, StorageAccess,
        };

        let m_tid = TensorId(0);
        let l_tid = TensorId(1);
        let acc_tid = TensorId(2);
        let mk_decl = |id: TensorId, extents: Vec<SymExpr>| TensorDecl {
            id,
            role: TensorRole::Scratch,
            view: PhysicalView {
                storage: seismic_loop_ir::StorageId(id.0),
                repr: seismic_lang::registry::dense(DType::F32),
                decoded_dtype: DType::F32,
                extents,
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                access: StorageAccess::DeviceReadWrite,
                generation: 0,
                slab: None,
            },
        };
        let d_m = mk_decl(m_tid, vec![SymExpr::Const(4)]);
        let d_l = mk_decl(l_tid, vec![SymExpr::Const(4)]);
        let d_acc = mk_decl(acc_tid, vec![SymExpr::Const(4), SymExpr::Const(16)]);
        let mut tensor_map: HashMap<TensorId, &TensorDecl> = HashMap::new();
        tensor_map.insert(m_tid, &d_m);
        tensor_map.insert(l_tid, &d_l);
        tensor_map.insert(acc_tid, &d_acc);

        let build_body = |scale_l_by_two: bool, scale_carry_by_two: bool| -> Block {
            let head_ax = AxisId(1);
            let col_ax = AxisId(2);
            let m_old = ValId(1);
            let m_new = ValId(2);
            let carry = ValId(3);
            let p_val = ValId(4);
            let l_old = ValId(5);
            let l_scaled = ValId(6);
            let l_new = ValId(7);
            let acc_old = ValId(8);
            let acc_new = ValId(9);
            let mut stmts = vec![
                (
                    StmtId(1),
                    Stmt::Load {
                        scope: ControlScopeId(0),
                        dst: m_old,
                        tensor: m_tid,
                        indices: vec![PureExpr::Axis(head_ax)],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Let {
                        dst: m_new,
                        dtype: DType::F32,
                        expr: PureExpr::Math {
                            op: PureMathOp::Max,
                            args: vec![
                                PureExpr::Val(m_old),
                                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                            ],
                            dtype: DType::F32,
                        },
                    },
                ),
                (
                    StmtId(3),
                    Stmt::Store {
                        scope: ControlScopeId(0),
                        tensor: m_tid,
                        indices: vec![PureExpr::Axis(head_ax)],
                        value: PureExpr::Val(m_new),
                    },
                ),
                (
                    StmtId(4),
                    Stmt::Let {
                        dst: carry,
                        dtype: DType::F32,
                        expr: PureExpr::Math {
                            op: PureMathOp::Exp,
                            args: vec![PureExpr::Binary {
                                op: PureBinaryOp::Sub,
                                lhs: Box::new(PureExpr::Val(m_old)),
                                rhs: Box::new(PureExpr::Val(m_new)),
                                dtype: DType::F32,
                            }],
                            dtype: DType::F32,
                        },
                    },
                ),
                (
                    StmtId(5),
                    Stmt::Let {
                        dst: p_val,
                        dtype: DType::F32,
                        expr: PureExpr::Math {
                            op: PureMathOp::Exp,
                            args: vec![PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))],
                            dtype: DType::F32,
                        },
                    },
                ),
                (
                    StmtId(6),
                    Stmt::Load {
                        scope: ControlScopeId(0),
                        dst: l_old,
                        tensor: l_tid,
                        indices: vec![PureExpr::Axis(head_ax)],
                        dtype: DType::F32,
                        component: None,
                    },
                ),
            ];
            let l_factor = if scale_l_by_two {
                stmts.push((
                    StmtId(7),
                    Stmt::Let {
                        dst: l_scaled,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits()))),
                            rhs: Box::new(PureExpr::Val(l_old)),
                            dtype: DType::F32,
                        },
                    },
                ));
                l_scaled
            } else {
                l_old
            };
            let carry_factor = if scale_carry_by_two {
                let carry_scaled = ValId(20);
                stmts.push((
                    StmtId(14),
                    Stmt::Let {
                        dst: carry_scaled,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits()))),
                            rhs: Box::new(PureExpr::Val(carry)),
                            dtype: DType::F32,
                        },
                    },
                ));
                carry_scaled
            } else {
                carry
            };
            stmts.push((
                StmtId(8),
                Stmt::Let {
                    dst: l_new,
                    dtype: DType::F32,
                    expr: PureExpr::Fma {
                        a: Box::new(PureExpr::Val(l_factor)),
                        b: Box::new(PureExpr::Val(carry_factor)),
                        c: Box::new(PureExpr::Val(p_val)),
                        dtype: DType::F32,
                    },
                },
            ));
            stmts.push((
                StmtId(9),
                Stmt::Store {
                    scope: ControlScopeId(0),
                    tensor: l_tid,
                    indices: vec![PureExpr::Axis(head_ax)],
                    value: PureExpr::Val(l_new),
                },
            ));
            stmts.push((
                StmtId(10),
                Stmt::For {
                    domain: WorkDomainId(2),
                    axis: col_ax,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(16),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: Vec::new(),
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(2),
                        params: Vec::new(),
                        stmts: vec![
                            (
                                StmtId(11),
                                Stmt::Load {
                                    scope: ControlScopeId(1),
                                    dst: acc_old,
                                    tensor: acc_tid,
                                    indices: vec![PureExpr::Axis(head_ax), PureExpr::Axis(col_ax)],
                                    dtype: DType::F32,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(12),
                                Stmt::Let {
                                    dst: acc_new,
                                    dtype: DType::F32,
                                    expr: PureExpr::Fma {
                                        a: Box::new(PureExpr::Val(acc_old)),
                                        b: Box::new(PureExpr::Val(carry)),
                                        c: Box::new(PureExpr::Val(p_val)),
                                        dtype: DType::F32,
                                    },
                                },
                            ),
                            (
                                StmtId(13),
                                Stmt::Store {
                                    scope: ControlScopeId(1),
                                    tensor: acc_tid,
                                    indices: vec![PureExpr::Axis(head_ax), PureExpr::Axis(col_ax)],
                                    value: PureExpr::Val(acc_new),
                                },
                            ),
                        ],
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    },
                },
            ));
            Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(1),
                params: Vec::new(),
                stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            }
        };

        let body_valid = build_body(false, false);
        let body_scaled = build_body(true, false);
        let body_scaled_carry = build_body(false, true);
        assert!(
            match_online_softmax_absorb_loop(
                AxisId(1),
                &SymExpr::Const(4),
                &body_valid,
                &tensor_map,
            )
            .is_some(),
            "AS-51: exact `l = fma(l, carry, p)` must be accepted"
        );
        assert!(
            match_online_softmax_absorb_loop(
                AxisId(1),
                &SymExpr::Const(4),
                &body_scaled,
                &tensor_map,
            )
            .is_none(),
            "AS-51: scaled `l = fma(2 * l, carry, p)` must be rejected from OnlineSoftmaxSplit"
        );
        assert!(
            match_online_softmax_absorb_loop(
                AxisId(1),
                &SymExpr::Const(4),
                &body_scaled_carry,
                &tensor_map,
            )
            .is_none(),
            "AS-56: scaled `l = fma(l, 2 * carry, p)` must be rejected from OnlineSoftmaxSplit"
        );

        // AS-63 witness: `carry = exp2(runtime_param)` (non-constant runtime param so
        // P10 constant folding never folds it away) is NOT `exp2(m_old - m_new)` and
        // must be rejected from `OnlineSoftmaxSplit`.
        let mut body_bad_exp_arg = build_body(false, false);
        let runtime_param = ValId(99);
        for (sid, stmt) in &mut body_bad_exp_arg.stmts {
            if *sid == StmtId(4) {
                if let Stmt::Let { expr, .. } = stmt {
                    *expr = PureExpr::Math {
                        op: PureMathOp::Exp2,
                        args: vec![PureExpr::Val(runtime_param)],
                        dtype: DType::F32,
                    };
                }
            }
        }
        assert!(
            match_online_softmax_absorb_loop(
                AxisId(1),
                &SymExpr::Const(4),
                &body_bad_exp_arg,
                &tensor_map,
            )
            .is_none(),
            "AS-63: `l = fma(l, exp2(runtime_param), p)` must be rejected from OnlineSoftmaxSplit"
        );
    }

    #[test]
    fn standalone_check_stage_is_not_pruned_as_dead_pure_scalar() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            ControlScopeId, StmtId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
            WorkDomainStatus,
        };

        let prog = LoopProgram {
            source_hash: 0,
            params: Vec::new(),
            tensors: Vec::new(),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::SequentialCarry,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![(
                    StmtId(0),
                    Stmt::Check {
                        cond: PureExpr::Const(ReferenceScalar::Bool(false)),
                        code: 1,
                    },
                )],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
            use_edges: Vec::new(),
            admit: AdmitContract::Exact,
        };

        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let art = crate::schedule_program(&prog, &target, caps)
            .expect("schedule_program with standalone Stmt::Check");
        let launch_count = art
            .step_graph()
            .nodes
            .iter()
            .filter(|n| matches!(n, crate::StepNode::Kernel(_)))
            .count();
        assert!(
            launch_count > 0,
            "standalone ControlOrScalar stage containing Stmt::Check(false) must NOT be pruned"
        );
    }

    #[test]
    fn repack_weight_linearizes_grid_yz_within_65535_limit() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry;
        use seismic_loop_ir::{lift_entry, AdmitContract, RegionParam, RegionValue};
        use seismic_operand::{BackendTarget, TargetCapabilities};

        const SRC: &str = "\
fn repack_weight[B, N, K](source: &tensor[B, N, K] E) -> tensor[B, N, K] U:
    return repack[U = U](source)
";
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "repack_grid.seismic".into(),
            text: SRC.into(),
        }]))
        .expect("check repack_weight");
        let entry_info = &module.entries()[0];
        let src_repr = registry::representation("gguf_q8_0").unwrap();
        let dst_repr = registry::representation("q8g32s").unwrap();
        let entry = module
            .entry(
                entry_info.id,
                &ElementBindings::new()
                    .bind("E", src_repr)
                    .bind("U", dst_repr),
            )
            .expect("instantiate repack_weight");
        let program = lift_entry(&entry, AdmitContract::Standard);

        let target = TargetContext {
            name: "amd-v710-vulkan".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([i32::MAX as u32, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 1,
        };

        let artifact = crate::schedule_program_with_options(
            &program,
            &target,
            caps,
            &ScheduleProgramOptions::for_tests(),
        )
        .expect("schedule repack_weight");
        let kernel = artifact
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("scheduled repack_weight kernel");

        let src_tid = match program.params[0] {
            RegionParam::Tensor(tid) => tid,
            _ => panic!("expected tensor param"),
        };
        let dst_tid = match program.result {
            RegionValue::Tensor(tid) => tid,
            _ => panic!("expected tensor result"),
        };

        fn eval_sym(sym: &SymExpr, shape: &[u64; 3], src: TensorId, dst: TensorId) -> u64 {
            match sym {
                SymExpr::Const(v) => (*v).max(0) as u64,
                SymExpr::Extent { tensor, axis } if *tensor == src || *tensor == dst => {
                    shape[*axis]
                }
                SymExpr::Add(a, b) => eval_sym(a, shape, src, dst) + eval_sym(b, shape, src, dst),
                SymExpr::Sub(a, b) => eval_sym(a, shape, src, dst) - eval_sym(b, shape, src, dst),
                SymExpr::Mul(a, b) => eval_sym(a, shape, src, dst) * eval_sym(b, shape, src, dst),
                SymExpr::FloorDiv(a, b) => {
                    eval_sym(a, shape, src, dst) / eval_sym(b, shape, src, dst)
                }
                SymExpr::CeilDiv(a, b) => {
                    eval_sym(a, shape, src, dst).div_ceil(eval_sym(b, shape, src, dst))
                }
                SymExpr::Max(a, b) => eval_sym(a, shape, src, dst).max(eval_sym(b, shape, src, dst)),
                SymExpr::Min(a, b) => eval_sym(a, shape, src, dst).min(eval_sym(b, shape, src, dst)),
                other => panic!("unexpected sym: {other:?}"),
            }
        }

        let DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kernel.grid() else {
            panic!("expected Direct dispatch grid");
        };
        for shape in [[1u64, 128_000, 2048], [1u64, 248_320, 2048]] {
            let gx = eval_sym(&gx_sym, &shape, src_tid, dst_tid);
            let gy = eval_sym(&gy_sym, &shape, src_tid, dst_tid);
            let gz = eval_sym(&gz_sym, &shape, src_tid, dst_tid);
            assert!(
                gy <= crate::MAX_SAFE_GRID_YZ as u64 && gz <= crate::MAX_SAFE_GRID_YZ as u64,
                "repack_weight shape={shape:?} must keep grid.y={gy} and grid.z={gz} <= 65535"
            );
            assert_eq!(gy, 1);
            assert_eq!(gz, 1);
            assert_eq!(gx, shape[0] * shape[1]);
        }

        let lin_bindings = kernel
            .coordinate_map()
            .bindings
            .iter()
            .filter(|(_, b)| {
                matches!(
                    b,
                    AxisBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        ..
                    }
                )
            })
            .count();
        assert!(
            lin_bindings >= 2,
            "expected outer axes bound as CtaLinearized(X), got {:?}",
            kernel.coordinate_map().bindings
        );
    }

    /// AS-70 witness: a grouped `Contract` whose group axis `G = 65536` exceeds
    /// `MAX_SAFE_GRID_YZ (65535)` must NOT place `65536` on `grid.z`; it must
    /// fold the group axis onto `grid.x` via invertible `AxisBinding::CtaLinearized`
    /// so `grid.z == 1 <= 65535` and `grid.y <= 65535`.
    #[test]
    fn as70_contract_group_axis_exceeding_65535_linearizes_onto_grid_x() {
        use std::collections::BTreeMap;
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_loop_ir::lift::try_lift_entry_with_statics;
        use seismic_loop_ir::AdmitContract;

        let src = r#"
fn grouped_huge[G, M, N, K](
    a: &tensor[M, K] f32,
    w: &tensor[N, G * K] f32,
    out: &mut tensor[M, G * N] f32,
):
    parallel for g in 0..G:
        parallel for r in 0..M:
            parallel for c in 0..N:
                let mut acc = f32(0.0)
                for k in 0..K:
                    acc = fma(a[r, k], w[c, g * K + k], acc)
                out[r, g * N + c] = acc
"#;
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "grouped_huge.seismic".to_string(),
            text: src.to_string(),
        }]))
        .expect("check grouped_huge");
        let entry = module
            .entry(module.entries()[0].id, &ElementBindings::new())
            .expect("bind");
        let statics: BTreeMap<String, u64> = [
            ("G".to_string(), 65_536u64),
            ("M".to_string(), 1u64),
            ("N".to_string(), 1u64),
            ("K".to_string(), 1u64),
        ]
        .into_iter()
        .collect();
        let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
            .expect("lift grouped_huge");

        let target = crate::TargetContext {
            name: "test_cuda_sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let artifact = crate::driver::schedule_program(&prog, &target, caps)
            .expect("AS-70: G=65536 grouped contract must schedule cleanly");
        let kernel = artifact
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("scheduled kernel");
        assert_eq!(
            kernel.grid(),
            &DispatchGrid::Direct([
                SymExpr::Const(65_536),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            "AS-70: G=65536 grouped contract must linearize onto grid.x with grid.z == 1 <= 65535"
        );
        assert!(
            kernel.coordinate_map().bindings.iter().any(|(_, bind)| {
                matches!(
                    bind,
                    AxisBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        ..
                    }
                )
            }),
            "AS-70: group axis G=65536 must be bound via AxisBinding::CtaLinearized(X), got {:?}",
            kernel.coordinate_map().bindings
        );
    }

    /// AS-68r witness: a 40-node Fibonacci diamond DAG (`v_i = v_{i-1} + v_{i-2}`)
    /// must complete instantaneously in O(V + E) instead of exponential time.
    #[test]
    fn as68r_diamond_scalar_preamble_dag_memoized_linear_time() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionParam, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl,
            TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
            WorkDomainStatus,
        };
        use seismic_operand::{BackendTarget, TargetCapabilities};

        let f32_repr = seismic_lang::registry::dense(DType::F32);
        let t_out = TensorId(0);
        let n_nodes: u32 = 40;
        let mut stmts: Vec<(StmtId, Stmt)> = Vec::new();
        // v0 = 1.0, v1 = 2.0, v_i = v_{i-1} + v_{i-2} for i in 2..40
        stmts.push((
            StmtId(0),
            Stmt::Let {
                dst: ValId(0),
                dtype: DType::F32,
                expr: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
            },
        ));
        stmts.push((
            StmtId(1),
            Stmt::Let {
                dst: ValId(1),
                dtype: DType::F32,
                expr: PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits())),
            },
        ));
        for i in 2..n_nodes {
            stmts.push((
                StmtId(i),
                Stmt::Let {
                    dst: ValId(i),
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(ValId(i - 1))),
                        rhs: Box::new(PureExpr::Val(ValId(i - 2))),
                        dtype: DType::F32,
                    },
                },
            ));
        }
        // Parallel consumer using v_{n_nodes - 1}
        stmts.push((
            StmtId(n_nodes),
            Stmt::For {
                domain: WorkDomainId(1),
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(32),
                step: SymExpr::Const(1),
                parallel: true,
                carries: Vec::new(),
                body: Block {
                    scope: ControlScopeId(1),
                    domain: WorkDomainId(1),
                    params: Vec::new(),
                    stmts: vec![(
                        StmtId(n_nodes + 1),
                        Stmt::Store {
                            scope: ControlScopeId(1),
                            tensor: t_out,
                            indices: vec![PureExpr::Axis(AxisId(0))],
                            value: PureExpr::Val(ValId(n_nodes - 1)),
                        },
                    )],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
            },
        ));
        let prog = LoopProgram {
            source_hash: 0x68_40,
            admit: AdmitContract::Standard,
            params: vec![RegionParam::Tensor(t_out)],
            tensors: vec![TensorDecl {
                id: t_out,
                role: TensorRole::Output,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: f32_repr,
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(32)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
            }],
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
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
            use_edges: Vec::new(),
        };
        let target = TargetContext {
            name: "test-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let t0 = std::time::Instant::now();
        let artifact = crate::driver::schedule_program(&prog, &target, caps)
            .expect("AS-68r: 40-node Fibonacci diamond DAG must schedule cleanly");
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(5),
            "AS-68r: 40-node Fibonacci diamond DAG must complete instantaneously, took {:?}",
            t0.elapsed()
        );
        assert!(
            !artifact.step_graph().nodes().is_empty(),
            "AS-68r: scheduled artifact must contain at least one kernel"
        );
    }

    /// `mvrnb3 #2`: non-MMA `Contract` with unproven dynamic runtime `M` (`grid.y`)
    /// must fold `Y` onto `grid.x` via `CtaLinearized` so runtime `M = 65536` never
    /// exceeds CUDA's 65535 `grid.y` limit.
    #[test]
    fn mvrnb3_2_non_mma_contract_unproven_runtime_y_linearizes_onto_grid_x() {
        use crate::StepNode;
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::{
            AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorId,
            TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let a_tid = TensorId(0);
        let w_tid = TensorId(1);
        let c_tid = TensorId(2);
        let m_ext = SymExpr::Extent {
            tensor: a_tid,
            axis: 0,
        };
        let n_ext = SymExpr::Const(1);
        let k_ext = SymExpr::Const(4);

        let k_loop = Stmt::For {
            domain: WorkDomainId(3),
            axis: AxisId(2),
            start: SymExpr::Const(0),
            end: k_ext.clone(),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                ValId(0),
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(ValId(3)),
            )],
            body: Block {
                scope: ControlScopeId(3),
                domain: WorkDomainId(3),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(3),
                        Stmt::Load {
                            scope: ControlScopeId(3),
                            dst: ValId(1),
                            tensor: a_tid,
                            indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(4),
                        Stmt::Load {
                            scope: ControlScopeId(3),
                            dst: ValId(2),
                            tensor: w_tid,
                            indices: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(5),
                        Stmt::Let {
                            dst: ValId(3),
                            dtype: DType::F32,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                dtype: DType::F32,
                                lhs: Box::new(PureExpr::Val(ValId(0))),
                                rhs: Box::new(PureExpr::Binary {
                                    op: PureBinaryOp::Mul,
                                    dtype: DType::F32,
                                    lhs: Box::new(PureExpr::Val(ValId(1))),
                                    rhs: Box::new(PureExpr::Val(ValId(2))),
                                }),
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let store_c = Stmt::Store {
            scope: ControlScopeId(2),
            tensor: c_tid,
            indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
            value: PureExpr::Val(ValId(0)),
        };
        let n_loop = Stmt::For {
            domain: WorkDomainId(2),
            axis: AxisId(1),
            start: SymExpr::Const(0),
            end: n_ext.clone(),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: vec![],
                stmts: vec![(StmtId(2), k_loop), (StmtId(6), store_c)],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let m_loop = Stmt::For {
            domain: WorkDomainId(1),
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: m_ext.clone(),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![(StmtId(1), n_loop)],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let prog = LoopProgram {
            source_hash: 0x00B3_0002,
            admit: AdmitContract::Standard,
            params: vec![],
            tensors: vec![
                TensorDecl {
                    id: a_tid,
                    role: TensorRole::Input,
                    view: PhysicalView {
                        storage: StorageId(0),
                        repr: dense(DType::F32),
                        decoded_dtype: DType::F32,
                        extents: vec![m_ext.clone(), k_ext.clone()],
                        strides: vec![k_ext.clone(), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceRead,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: w_tid,
                    role: TensorRole::Input,
                    view: PhysicalView {
                        storage: StorageId(1),
                        repr: dense(DType::F32),
                        decoded_dtype: DType::F32,
                        extents: vec![n_ext.clone(), k_ext.clone()],
                        strides: vec![k_ext.clone(), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceRead,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: c_tid,
                    role: TensorRole::Output,
                    view: PhysicalView {
                        storage: StorageId(2),
                        repr: dense(DType::F32),
                        decoded_dtype: DType::F32,
                        extents: vec![m_ext.clone(), n_ext.clone()],
                        strides: vec![n_ext.clone(), SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                },
            ],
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
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(3),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(StmtId(0), m_loop)],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(vec![]),
            use_edges: vec![],
        };
        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let art = crate::driver::schedule_program(&prog, &target, caps)
            .expect("dynamic-M non-MMA contract must schedule cleanly");
        let k = art
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("expected scheduled kernel");
        match k.grid() {
            DispatchGrid::Direct([_, gy, gz]) => {
                assert_eq!(
                    *gy,
                    SymExpr::Const(1),
                    "mvrnb3 #2: unproven dynamic grid.y must be folded onto grid.x, got {:?}",
                    k.grid()
                );
                assert_eq!(*gz, SymExpr::Const(1));
            }
            other => panic!("expected Direct grid, got {other:?}"),
        }
        assert!(
            k.coordinate_map().bindings.iter().any(|(ax, b)| {
                *ax == AxisId(0)
                    && matches!(
                        b,
                        AxisBinding::CtaLinearized {
                            dim: GpuAxisDim::X,
                            ..
                        }
                    )
            }),
            "mvrnb3 #2: row axis must bind via CtaLinearized on X, got {:?}",
            k.coordinate_map().bindings
        );
    }

    /// `mvrnb3 #3`: under `AdmitContract::Exact`, `F16 -> BF16` significand narrowing
    /// (3 bits lost) must NOT be admitted on BF16 MMA; `pick_best_recipe` must return
    /// `None` so the contraction falls back to `StreamingVector`.
    #[test]
    fn mvrnb3_3_exact_admit_rejects_f16_to_bf16_narrowing() {
        let bf16_mma = crate::MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: crate::MmaElem::BF16,
            b: crate::MmaElem::BF16,
            acc: crate::MmaElem::F32,
            block_scaled: false,
        };
        let target = TargetContext {
            name: "test-bf16-mma".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![bf16_mma],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 90,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 64,
        };
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let cands = derive_recipes(&f16_fmt, caps);
        let plan = ContractionPlan {
            strategy: ContractionStrategy::MatrixUnit {
                mma: bf16_mma,
                tile_m: 16,
                tile_n: 64,
                tile_k: 64,
                stage_in_smem: true,
            },
            m_crossover: 15,
            max_regs_per_thread: 128,
            required_smem_bytes: 0,
            preferred_subgroup_size: Some(32),
        };
        assert!(
            pick_best_recipe(&cands, &target, &plan, true, AdmitContract::Standard, false).is_some(),
            "Standard admission should admit F16 activation on BF16 MMA"
        );
        assert!(
            pick_best_recipe(&cands, &target, &plan, true, AdmitContract::Exact, false).is_none(),
            "mvrnb3 #3: Exact admission must reject F16 -> BF16 significand narrowing"
        );
    }

    /// `mvrnb3 #7`: `Promoted2dWarpTiled` must reject sibling delegated loops of equal
    /// extent when loop 1 writes `T[f]` and loop 2 reads `T[(f + 32) % 64]` (no cross-CTA
    /// barrier), while admitting identical `(outer_0, outer_1, f)` coordinates.
    #[test]
    fn mvrnb3_7_promoted_2d_warp_tiled_rejects_shifted_sibling_consumer() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::{
            AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorId,
            TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let make_prog = |shift_consumer: bool| -> (LoopProgram, ExtractedStage) {
            let t_tid = TensorId(0);
            let out_tid = TensorId(1);
            let x_tid = TensorId(2);
            let k_reduce = Stmt::For {
                domain: WorkDomainId(4),
                axis: AxisId(10),
                start: SymExpr::Const(0),
                end: SymExpr::Const(32),
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![(
                    ValId(0),
                    DType::F32,
                    PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                    PureExpr::Val(ValId(2)),
                )],
                body: Block {
                    scope: ControlScopeId(4),
                    domain: WorkDomainId(4),
                    params: vec![],
                    stmts: vec![
                        (
                            StmtId(10),
                            Stmt::Load {
                                scope: ControlScopeId(4),
                                dst: ValId(1),
                                tensor: x_tid,
                                indices: vec![PureExpr::Axis(AxisId(10))],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            StmtId(11),
                            Stmt::Let {
                                dst: ValId(2),
                                dtype: DType::F32,
                                expr: PureExpr::Binary {
                                    op: PureBinaryOp::Add,
                                    dtype: DType::F32,
                                    lhs: Box::new(PureExpr::Val(ValId(0))),
                                    rhs: Box::new(PureExpr::Val(ValId(1))),
                                },
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            };
            let loop1 = Stmt::For {
                domain: WorkDomainId(2),
                axis: AxisId(2),
                start: SymExpr::Const(0),
                end: SymExpr::Const(64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(2),
                    domain: WorkDomainId(2),
                    params: vec![],
                    stmts: vec![
                        (StmtId(2), k_reduce),
                        (
                            StmtId(3),
                            Stmt::Store {
                                scope: ControlScopeId(2),
                                tensor: t_tid,
                                indices: vec![
                                    PureExpr::Axis(AxisId(0)),
                                    PureExpr::Axis(AxisId(1)),
                                    PureExpr::Axis(AxisId(2)),
                                ],
                                value: PureExpr::Val(ValId(0)),
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            };
            let f2_idx = if shift_consumer {
                PureExpr::Binary {
                    op: PureBinaryOp::BitAnd,
                    dtype: DType::U32,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        dtype: DType::U32,
                        lhs: Box::new(PureExpr::Axis(AxisId(3))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(32))),
                    }),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(63))),
                }
            } else {
                PureExpr::Axis(AxisId(3))
            };
            let loop2 = Stmt::For {
                domain: WorkDomainId(3),
                axis: AxisId(3),
                start: SymExpr::Const(0),
                end: SymExpr::Const(64),
                step: SymExpr::Const(1),
                parallel: true,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(3),
                    domain: WorkDomainId(3),
                    params: vec![],
                    stmts: vec![
                        (
                            StmtId(4),
                            Stmt::Load {
                                scope: ControlScopeId(3),
                                dst: ValId(3),
                                tensor: t_tid,
                                indices: vec![
                                    PureExpr::Axis(AxisId(0)),
                                    PureExpr::Axis(AxisId(1)),
                                    f2_idx,
                                ],
                                dtype: DType::F32,
                                component: None,
                            },
                        ),
                        (
                            StmtId(5),
                            Stmt::Store {
                                scope: ControlScopeId(3),
                                tensor: out_tid,
                                indices: vec![
                                    PureExpr::Axis(AxisId(0)),
                                    PureExpr::Axis(AxisId(1)),
                                    PureExpr::Axis(AxisId(3)),
                                ],
                                value: PureExpr::Val(ValId(3)),
                            },
                        ),
                    ],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            };
            let prog = LoopProgram {
                source_hash: 0x00B3_0007 ^ u64::from(shift_consumer),
                admit: AdmitContract::Standard,
                params: vec![],
                tensors: vec![
                    TensorDecl {
                        id: t_tid,
                        role: TensorRole::Scratch,
                        view: PhysicalView {
                            storage: StorageId(0),
                            repr: dense(DType::F32),
                            decoded_dtype: DType::F32,
                            extents: vec![SymExpr::Const(2), SymExpr::Const(2), SymExpr::Const(64)],
                            strides: vec![SymExpr::Const(128), SymExpr::Const(64), SymExpr::Const(1)],
                            byte_offset: SymExpr::Const(0),
                            generation: 0,
                            access: StorageAccess::DeviceReadWrite,
                            slab: None,
                        },
                    },
                    TensorDecl {
                        id: out_tid,
                        role: TensorRole::Output,
                        view: PhysicalView {
                            storage: StorageId(1),
                            repr: dense(DType::F32),
                            decoded_dtype: DType::F32,
                            extents: vec![SymExpr::Const(2), SymExpr::Const(2), SymExpr::Const(64)],
                            strides: vec![SymExpr::Const(128), SymExpr::Const(64), SymExpr::Const(1)],
                            byte_offset: SymExpr::Const(0),
                            generation: 0,
                            access: StorageAccess::DeviceReadWrite,
                            slab: None,
                        },
                    },
                    TensorDecl {
                        id: x_tid,
                        role: TensorRole::Input,
                        view: PhysicalView {
                            storage: StorageId(2),
                            repr: dense(DType::F32),
                            decoded_dtype: DType::F32,
                            extents: vec![SymExpr::Const(32)],
                            strides: vec![SymExpr::Const(1)],
                            byte_offset: SymExpr::Const(0),
                            generation: 0,
                            access: StorageAccess::DeviceRead,
                            slab: None,
                        },
                    },
                ],
                work_domains: vec![
                    WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::StraightLine,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(2),
                        kind: WorkDomainKind::Parallel,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(3),
                        kind: WorkDomainKind::Parallel,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(4),
                        kind: WorkDomainKind::AssociativeReduce,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                ],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(StmtId(0), loop1), (StmtId(1), loop2)],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                result: RegionValue::Tuple(vec![]),
                use_edges: vec![],
            };
            let st = ExtractedStage {
                fusion_stage: FusionStage {
                    node: ScheduledNode {
                        work_domains: vec![WorkDomainId(2), WorkDomainId(3), WorkDomainId(4)],
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: vec![StmtId(0), StmtId(1)],
                            parallel_output_axes: vec![0, 1],
                        },
                        mapping: ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![],
                    },
                    access: StageAccess::Root,
                    output_tile_extent: 64,
                    split_k: 1,
                },
                grid: DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(2), SymExpr::Const(1)]),
                outer_parallel: vec![
                    OuterParallelLoop {
                        axis: AxisId(0),
                        start: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                        extent: SymExpr::Const(2),
                    },
                    OuterParallelLoop {
                        axis: AxisId(1),
                        start: SymExpr::Const(0),
                        step: SymExpr::Const(1),
                        extent: SymExpr::Const(2),
                    },
                ],
                has_inner_loop: true,
                delegated_inner_parallel_axes: vec![
                    (AxisId(2), SymExpr::Const(64)),
                    (AxisId(3), SymExpr::Const(64)),
                ],
                writes_loop_local_scratch: false,
                contraction_selection: None,
                reads_tensors: [t_tid, x_tid].into_iter().collect(),
                writes_tensors: [t_tid, out_tid].into_iter().collect(),
                reads_vals: HashSet::new(),
                writes_vals: HashSet::new(),
                has_observable_effect: true,
                primary_output_val: None,
                primary_output_tensor: Some(out_tid),
                is_reduction: false,
            };
            (prog, st)
        };

        let (prog_bad, st_bad) = make_prog(true);
        let tmap_bad: HashMap<TensorId, &TensorDecl> =
            prog_bad.tensors.iter().map(|d| (d.id, d)).collect();
        let no_external = HashSet::new();
        assert_eq!(
            find_warp_tiled_delegated_extent(&st_bad, &prog_bad, &tmap_bad, &no_external),
            None,
            "mvrnb3 #7: shifted cross-CTA sibling read T[(f+32)%64] must be rejected"
        );

        let (prog_ok, st_ok) = make_prog(false);
        let tmap_ok: HashMap<TensorId, &TensorDecl> =
            prog_ok.tensors.iter().map(|d| (d.id, d)).collect();
        assert_eq!(
            find_warp_tiled_delegated_extent(&st_ok, &prog_ok, &tmap_ok, &no_external)
                .map(|(ext, _)| ext),
            Some(SymExpr::Const(64)),
            "mvrnb3 #7: identical (outer_0, outer_1, f) sibling coordinate must remain admitted"
        );
    }

    /// `m4ssqt #2`: `Tiled1dLeaf` must verify that producer writes and consumer reads
    /// for a shared intermediate tensor map to the exact same `outer_0` coordinate,
    /// rejecting `T[511 - i] = i; Y[j] = T[j]` from fusing into a single CTA-tiled launch
    /// without a grid barrier.
    #[test]
    fn m4ssqt_2_tiled_1d_leaf_rejects_reversed_producer_coordinate() {
        use crate::StepNode;
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::{
            AdmitContract, AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorId,
            TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let t_tid = TensorId(0);
        let y_tid = TensorId(1);
        let prod_loop = Stmt::For {
            domain: WorkDomainId(1),
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(512),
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
                        Stmt::Let {
                            dst: ValId(0),
                            dtype: DType::U32,
                            expr: PureExpr::Binary {
                                op: PureBinaryOp::Sub,
                                dtype: DType::U32,
                                lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(511))),
                                rhs: Box::new(PureExpr::Axis(AxisId(0))),
                            },
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::Store {
                            scope: ControlScopeId(1),
                            tensor: t_tid,
                            indices: vec![PureExpr::Val(ValId(0))],
                            value: PureExpr::Cast {
                                from: DType::U32,
                                to: DType::F32,
                                arg: Box::new(PureExpr::Axis(AxisId(0))),
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let cons_loop = Stmt::For {
            domain: WorkDomainId(2),
            axis: AxisId(1),
            start: SymExpr::Const(0),
            end: SymExpr::Const(512),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(4),
                        Stmt::Load {
                            scope: ControlScopeId(2),
                            dst: ValId(1),
                            tensor: t_tid,
                            indices: vec![PureExpr::Axis(AxisId(1))],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(5),
                        Stmt::Store {
                            scope: ControlScopeId(2),
                            tensor: y_tid,
                            indices: vec![PureExpr::Axis(AxisId(1))],
                            value: PureExpr::Val(ValId(1)),
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        };
        let prog = LoopProgram {
            source_hash: 0x4550_0002,
            admit: AdmitContract::Standard,
            params: vec![],
            tensors: vec![
                TensorDecl {
                    id: t_tid,
                    role: TensorRole::Scratch,
                    view: PhysicalView {
                        storage: StorageId(0),
                        repr: dense(DType::F32),
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(512)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: y_tid,
                    role: TensorRole::Output,
                    view: PhysicalView {
                        storage: StorageId(1),
                        repr: dense(DType::F32),
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(512)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                },
            ],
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
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(StmtId(0), prod_loop), (StmtId(3), cons_loop)],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(vec![]),
            use_edges: vec![],
        };
        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let art = crate::driver::schedule_program(&prog, &target, caps)
            .expect("reversed producer/consumer 1D program must schedule cleanly");
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        for k in &kernels {
            let has_both = k.graph().nodes.len() >= 2;
            let is_cta_tiled = k
                .coordinate_map()
                .bindings
                .iter()
                .any(|(_, b)| matches!(b, AxisBinding::CtaTiled { .. }));
            assert!(
                !(has_both && is_cta_tiled),
                "m4ssqt #2: reversed producer T[511-i] and consumer T[j] must NEVER fuse into a single CtaTiled launch (got {k:?})"
            );
        }
    }

    /// mxepya #2 witness: a non-tiled sibling loop in `Promoted2dWarpTiled` that
    /// mutates a caller-visible `InOut` tensor (`T[j] = T[j] + 1`) would repeat
    /// the update once per X CTA; `Promoted2dWarpTiled` must be declined.
    #[test]
    fn mxepya_2_promoted_2d_warp_tiled_rejects_caller_visible_non_tiled_sibling_write() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src = r#"
fn promoted_sibling_inout(
    x: &tensor[2, 2, 16] f32,
    w: &tensor[2, 2, 64, 16] f32,
    t_inout: &mut tensor[2, 2, 16] f32,
    out: &mut tensor[2, 2, 64] f32,
):
    for m in 0..2:
        for k in 0..2:
            for j in 0..16:
                t_inout[m, k, j] = t_inout[m, k, j] + 1.0
            for n in 0..64:
                let mut acc = 0.0
                for j in 0..16:
                    acc = acc + (x[m, k, j] + t_inout[m, k, j]) * w[m, k, n, j]
                out[m, k, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "mxepya_2.seismic".into(),
            text: src.into(),
        }]))
        .expect("check mxepya_2");
        let entry = checked
            .entry(
                checked.entry_named("promoted_sibling_inout").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);
        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let art = crate::driver::schedule_program(&prog, &target, caps).expect("schedule");
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                let has_warp_tiled = k
                    .coordinate_map()
                    .bindings
                    .iter()
                    .any(|(_, b)| matches!(b, AxisBinding::WarpTiled { .. }));
                assert!(
                    !has_warp_tiled,
                    "mxepya #2: non-tiled sibling writing caller-visible InOut tensor must never use Promoted2dWarpTiled (got {k:?})"
                );
            }
        }
    }

    /// m5ecmw #2 witness: MRW must enforce `grid.y <= MAX_SAFE_GRID_YZ`, falling
    /// back to `ContractLinearizedX` when `M` would produce `grid.y > 65535`.
    #[test]
    fn m5ecmw_2_mrw_oversized_grid_y_legalized() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src = r#"
fn mrw_huge_m(
    x: &tensor[262144, 64] f32,
    w: &tensor[64, 64] W,
    y: &mut tensor[262144, 64] f32,
):
    for m in 0..262144:
        for n in 0..64:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + x[m, k] * f32(w[n, k])
            y[m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "m5ecmw_2.seismic".into(),
            text: src.into(),
        }]))
        .expect("check m5ecmw_2");
        let w_repr = seismic_lang::registry::representation("q8g32s@rows16").expect("q8g32s@rows16");
        let entry = checked
            .entry(
                checked.entry_named("mrw_huge_m").expect("entry"),
                &ElementBindings::new().bind("W", w_repr),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);
        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let art = crate::driver::schedule_program(&prog, &target, caps).expect("schedule");
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                if let DispatchGrid::Direct([_, gy, gz]) = k.grid() {
                    assert!(
                        sym_expr_proven_within_grid_yz(&gy.simplify()),
                        "m5ecmw #2: MRW must never emit grid.y > MAX_SAFE_GRID_YZ (got gy={gy:?}, mrw={:?})",
                        k.multi_row_warp_mapping()
                    );
                    assert!(
                        sym_expr_proven_within_grid_yz(&gz.simplify()),
                        "m5ecmw #2: grid.z must remain <= MAX_SAFE_GRID_YZ (got gz={gz:?})"
                    );
                }
            }
        }
    }

    /// m33b6x #1 witness: `DriverLoweringCompat::can_replicate_scalar_preamble_stage`
    /// on the actual `collect_replicable_scalar_preamble_closure` partitioner path must
    /// reject replicating a scalar preamble whose `outer_parallel` axis `g` is unbound
    /// in any consumer stage.
    #[test]
    fn m33b6x_1_scalar_preamble_stage_rejects_unbound_outer_axis() {
        use crate::fusion::{
            collect_replicable_scalar_preamble_closure, DagStage, FusionStage, StageAccess,
            StageDag, StagePattern,
        };
        use crate::{ExecutionMapping, ResourceBudget, ScheduledNode, ScheduledNodeKind};
        use seismic_loop_ir::{Block, ControlScopeId, WorkDomainId};

        let mk_extracted = |id: u32,
                            outer: Vec<OuterParallelLoop>,
                            writes_vals: Vec<ValId>,
                            reads_vals: Vec<ValId>,
                            is_scalar: bool|
         -> ExtractedStage {
            let kind = if is_scalar {
                ScheduledNodeKind::ControlOrScalar {
                    block: Block {
                        scope: ControlScopeId(id),
                        domain: WorkDomainId(id),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                }
            } else {
                ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![],
                    parallel_output_axes: outer.iter().map(|a| a.axis.0).collect(),
                }
            };
            let node = ScheduledNode {
                work_domains: vec![WorkDomainId(id)],
                kind,
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            };
            ExtractedStage {
                fusion_stage: FusionStage {
                    node,
                    access: StageAccess::Root,
                    output_tile_extent: 1,
                    split_k: 1,
                },
                grid: DispatchGrid::Direct([
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                outer_parallel: outer,
                has_inner_loop: !is_scalar,
                delegated_inner_parallel_axes: vec![],
                writes_loop_local_scratch: false,
                contraction_selection: None,
                reads_tensors: HashSet::new(),
                writes_tensors: HashSet::new(),
                reads_vals: reads_vals.into_iter().collect(),
                primary_output_val: writes_vals.first().copied(),
                writes_vals: writes_vals.into_iter().collect(),
                has_observable_effect: !is_scalar,
                primary_output_tensor: None,
                is_reduction: false,
            }
        };

        let g = OuterParallelLoop {
            axis: AxisId(10),
            start: SymExpr::Const(0),
            extent: SymExpr::Const(8),
            step: SymExpr::Const(1),
        };
        let m = OuterParallelLoop {
            axis: AxisId(20),
            start: SymExpr::Const(0),
            extent: SymExpr::Const(16),
            step: SymExpr::Const(1),
        };
        let stages = vec![
            mk_extracted(0, vec![g.clone()], vec![ValId(1)], vec![], true),
            mk_extracted(1, vec![m.clone()], vec![], vec![ValId(1)], false),
            mk_extracted(2, vec![g, m], vec![], vec![ValId(1)], false),
        ];
        let test_target = test_cuda_target();
        let test_caps = test_cuda_caps();
        let compat = DriverLoweringCompat::new(
            &stages,
            &test_target,
            test_caps,
            test_target.max_grid_dim(test_caps.backend),
            GridSpecializationBounds::default(),
        );
        let dag_stages: Vec<DagStage> = stages
            .iter()
            .map(|s| DagStage {
                stage: s.fusion_stage.clone(),
                pattern: StagePattern::Pointwise,
                reads_tensors: vec![],
                writes_tensors: vec![],
                reads_vals: s.reads_vals.iter().copied().collect(),
                writes_vals: s.writes_vals.iter().copied().collect(),
                tensor_bytes: HashMap::new(),
                storage_aliases: vec![],
                has_observable_effect: s.has_observable_effect,
                budget: ResourceBudget {
                    smem_bytes: 0,
                    regs_per_thread: 32,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: None,
                },
                block_threads: 32,
                batch_m: 1,
                consumer_cta_fanout: 1,
            })
            .collect();
        let dag = StageDag::from_stages(dag_stages).expect("dag");

        assert_eq!(
            collect_replicable_scalar_preamble_closure(&compat, &dag, 0, &[1], &[1]),
            None,
            "m33b6x #1: must reject replicating scalar preamble using axis `g` into consumer [m]"
        );
        assert_eq!(
            collect_replicable_scalar_preamble_closure(&compat, &dag, 0, &[1, 2], &[2]),
            None,
            "m33b6x #1: must reject replicating scalar preamble into mixed launch where stage 1 lacks `g`"
        );
        assert_eq!(
            collect_replicable_scalar_preamble_closure(&compat, &dag, 0, &[2], &[2]),
            Some(vec![0]),
            "m33b6x #1: must admit replicating scalar preamble into consumer [g, m]"
        );
    }

    /// m33b6x #4 witness: MRW must decline open-ended symbolic `M` (`row_range = 1..u64::MAX`)
    /// and oversized `batch_m` so they legalize onto `grid.x`, while bounded decode/prefill
    /// specializations (`row_range = 1..4097` / `batch_m = 1`) remain MRW.
    #[test]
    fn m33b6x_4_mrw_declines_symbolic_unbounded_grid_y() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src_sym = r#"
fn mrw_symbolic_m[M](
    x: &tensor[M, 64] f16,
    w: &tensor[128, 64] W,
    y: &mut tensor[M, 128] f32,
):
    for m in 0..M:
        for n in 0..128:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + f32(x[m, k]) * f32(w[n, k])
            y[m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "m33b6x_4.seismic".into(),
            text: src_sym.into(),
        }]))
        .expect("check m33b6x_4");
        let w_repr =
            seismic_lang::registry::representation("q8g32s@rows16").expect("q8g32s@rows16");
        let entry = checked
            .entry(
                checked.entry_named("mrw_symbolic_m").expect("entry"),
                &ElementBindings::new().bind("W", w_repr),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);
        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        // Open-ended row range (`1..u64::MAX`, `max_rows = None`) must decline MRW and
        // fold unproven `grid.y` onto `grid.x`.
        let open_opts = ScheduleProgramOptions::for_tests().with_row_range(1..u64::MAX);
        let art_open =
            crate::driver::schedule_program_with_options(&prog, &target, caps, &open_opts)
                .expect("schedule open");
        for node in art_open.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                if let DispatchGrid::Direct([_, gy, gz]) = k.grid() {
                    assert!(
                        sym_expr_proven_within_grid_yz(&gy.simplify()),
                        "m33b6x #4: open-ended symbolic M must not bypass legalization onto grid.y (got gy={gy:?}, mrw={:?})",
                        k.multi_row_warp_mapping()
                    );
                    assert!(
                        sym_expr_proven_within_grid_yz(&gz.simplify()),
                        "m33b6x #4: grid.z must be proven <= MAX_SAFE_GRID_YZ (got gz={gz:?})"
                    );
                }
            }
        }
        // Bounded decode specialization (`row_range = 1..2`) must stay MRW.
        let decode_opts = ScheduleProgramOptions::for_tests().with_row_range(1..2);
        let art_decode =
            crate::driver::schedule_program_with_options(&prog, &target, caps, &decode_opts)
                .expect("schedule decode");
        assert!(
            art_decode.step_graph().nodes().iter().any(|n| matches!(
                n,
                crate::StepNode::Kernel(k) if k.multi_row_warp_mapping().is_some()
            )),
            "m33b6x #4: bounded decode M=1 specialization must stay on MultiRowWarpMapping"
        );
    }

    /// m33b6x #6 witness: dense F16 contractions with nonstandard `k` start/step
    /// (`k = 1..64 step 2`) must decline `ScheduledNodeKind::Contract` / `MatrixUnit`
    /// even when the target supports F16 MMA, routing through `PartitionedReduce`
    /// which honors `k_start` and `k_step`.
    #[test]
    fn m33b6x_6_dense_f16_mma_declines_nonstandard_k_start_step() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_operand::{MmaElem, MmaSpec};

        let src = r#"
fn dense_f16_strided_k(
    x: &tensor[16, 64] f16,
    w: &tensor[16, 64] f16,
    y: &mut tensor[16, 16] f32,
):
    for m in 0..16:
        for n in 0..16:
            let mut acc = 0.0
            for k in 1..64:
                acc = acc + f32(x[m, k]) * f32(w[n, k])
            y[m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "m33b6x_6.seismic".into(),
            text: src.into(),
        }]))
        .expect("check m33b6x_6");
        let entry = checked
            .entry(
                checked.entry_named("dense_f16_strided_k").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);
        let target = TargetContext {
            name: "test-sm120-mma".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 16,
        };
        let art = crate::driver::schedule_program(&prog, &target, caps).expect("schedule");
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                for gnode in &k.graph().nodes {
                    assert!(
                        !matches!(gnode.kind, ScheduledNodeKind::Contract { .. }),
                        "m33b6x #6: dense F16 contraction with k=1..64 step 2 must decline Contract/MMA, got {:?}",
                        gnode.kind
                    );
                }
            }
        }
    }

    /// mf3km5 witness: `Promoted2dWarpTiled` must require any `Scratch` written by a
    /// non-tiled sibling loop to be strictly CTA-private (`PerCta` / loop-local under
    /// `outer_0`/`outer_1`, single-launch) and written at most once (never overwritten
    /// after a reader).
    #[test]
    fn mf3km5_promoted_2d_warp_tiled_rejects_shared_global_and_overwrite_scratch() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, TensorDecl, TensorRole,
            WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let make_case = |indexed_by_outer: bool, overwrite_after_read: bool| -> (LoopProgram, ExtractedStage, TensorId) {
            let r_ax = AxisId(0);
            let e_ax = AxisId(1);
            let fill1_ax = AxisId(2);
            let red_ax = AxisId(3);
            let k_ax = AxisId(4);
            let fill2_ax = AxisId(5);
            let t_tid = TensorId(0);
            let out_tid = TensorId(1);
            let t_indices = if indexed_by_outer {
                vec![PureExpr::Axis(r_ax), PureExpr::Axis(e_ax), PureExpr::Axis(fill1_ax)]
            } else {
                vec![PureExpr::Axis(fill1_ax)]
            };
            let t_read_indices = if indexed_by_outer {
                vec![PureExpr::Axis(r_ax), PureExpr::Axis(e_ax), PureExpr::Axis(k_ax)]
            } else {
                vec![PureExpr::Axis(k_ax)]
            };
            let t_extents = if indexed_by_outer {
                vec![SymExpr::Const(1), SymExpr::Const(4), SymExpr::Const(16)]
            } else {
                vec![SymExpr::Const(16)]
            };
            let t_strides = if indexed_by_outer {
                vec![SymExpr::Const(64), SymExpr::Const(16), SymExpr::Const(1)]
            } else {
                vec![SymExpr::Const(1)]
            };

            let fill1_loop = (
                StmtId(10),
                Stmt::For {
                    domain: WorkDomainId(2),
                    axis: fill1_ax,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(16),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(2),
                        params: vec![],
                        stmts: vec![(
                            StmtId(11),
                            Stmt::Store {
                                tensor: t_tid,
                                indices: t_indices,
                                value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                                scope: ControlScopeId(3),
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
            );
            let red_loop = (
                StmtId(20),
                Stmt::For {
                    domain: WorkDomainId(3),
                    axis: red_ax,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(64),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(4),
                        domain: WorkDomainId(3),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(21),
                                Stmt::For {
                                    domain: WorkDomainId(4),
                                    axis: k_ax,
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(16),
                                    step: SymExpr::Const(1),
                                    parallel: false,
                                    carries: vec![(
                                        ValId(1),
                                        DType::F32,
                                        PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                                        PureExpr::Val(ValId(2)),
                                    )],
                                    body: Block {
                                        scope: ControlScopeId(5),
                                        domain: WorkDomainId(4),
                                        params: vec![],
                                        stmts: vec![
                                            (
                                                StmtId(22),
                                                Stmt::Load {
                                                    dst: ValId(3),
                                                    tensor: t_tid,
                                                    indices: t_read_indices,
                                                    dtype: DType::F32,
                                                    component: None,
                                                    scope: ControlScopeId(5),
                                                },
                                            ),
                                            (
                                                StmtId(23),
                                                Stmt::Let {
                                                    dst: ValId(2),
                                                    dtype: DType::F32,
                                                    expr: PureExpr::Binary {
                                                        op: PureBinaryOp::Add,
                                                        lhs: Box::new(PureExpr::Val(ValId(1))),
                                                        rhs: Box::new(PureExpr::Val(ValId(3))),
                                                        dtype: DType::F32,
                                                    },
                                                },
                                            ),
                                        ],
                                        yields: vec![],
                                        local_scratches: Vec::new(),
                                    },
                                },
                            ),
                            (
                                StmtId(24),
                                Stmt::Store {
                                    tensor: out_tid,
                                    indices: vec![
                                        PureExpr::Axis(r_ax),
                                        PureExpr::Axis(e_ax),
                                        PureExpr::Axis(red_ax),
                                    ],
                                    value: PureExpr::Val(ValId(1)),
                                    scope: ControlScopeId(4),
                                },
                            ),
                        ],
                        yields: vec![],
                                        local_scratches: Vec::new(),
                    },
                },
            );
            let mut inner_stmts = vec![fill1_loop, red_loop];
            let mut delegated = vec![
                (fill1_ax, SymExpr::Const(16)),
                (red_ax, SymExpr::Const(64)),
            ];
            let mk_wd = |id: u32, kind: WorkDomainKind| WorkDomainRecord {
                id: WorkDomainId(id),
                kind,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            };
            let mut domains = vec![
                mk_wd(0, WorkDomainKind::Parallel),
                mk_wd(1, WorkDomainKind::Parallel),
                mk_wd(2, WorkDomainKind::Parallel),
                mk_wd(3, WorkDomainKind::Parallel),
                mk_wd(4, WorkDomainKind::AssociativeReduce),
            ];
            if overwrite_after_read {
                let t2_indices = if indexed_by_outer {
                    vec![PureExpr::Axis(r_ax), PureExpr::Axis(e_ax), PureExpr::Axis(fill2_ax)]
                } else {
                    vec![PureExpr::Axis(fill2_ax)]
                };
                inner_stmts.push((
                    StmtId(30),
                    Stmt::For {
                        domain: WorkDomainId(5),
                        axis: fill2_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(16),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(6),
                            domain: WorkDomainId(5),
                            params: vec![],
                            stmts: vec![(
                                StmtId(31),
                                Stmt::Store {
                                    tensor: t_tid,
                                    indices: t2_indices,
                                    value: PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits())),
                                    scope: ControlScopeId(6),
                                },
                            )],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                    },
                ));
                delegated.push((fill2_ax, SymExpr::Const(16)));
                domains.push(mk_wd(5, WorkDomainKind::Parallel));
            }
            let body = Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::For {
                        domain: WorkDomainId(0),
                        axis: r_ax,
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(1),
                        step: SymExpr::Const(1),
                        parallel: true,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(0),
                            params: vec![],
                            stmts: vec![(
                                StmtId(2),
                                Stmt::For {
                                    domain: WorkDomainId(1),
                                    axis: e_ax,
                                    start: SymExpr::Const(0),
                                    end: SymExpr::Const(4),
                                    step: SymExpr::Const(1),
                                    parallel: true,
                                    carries: vec![],
                                    body: Block {
                                        scope: ControlScopeId(2),
                                        domain: WorkDomainId(1),
                                        params: vec![],
                                        stmts: inner_stmts,
                                        yields: vec![],
                                        local_scratches: Vec::new(),
                                    },
                                },
                            )],
                            yields: vec![],
                                        local_scratches: Vec::new(),
                        },
                    },
                )],
                yields: vec![],
                                        local_scratches: Vec::new(),
            };
            let prog = LoopProgram {
                source_hash: 0,
                admit: AdmitContract::Standard,
                params: vec![],
                tensors: vec![
                    TensorDecl {
                        id: t_tid,
                        role: TensorRole::Scratch,
                        view: PhysicalView {
                            storage: StorageId(0),
                            repr: dense(DType::F32),
                            decoded_dtype: DType::F32,
                            extents: t_extents,
                            strides: t_strides,
                            byte_offset: SymExpr::Const(0),
                            generation: 0,
                            access: StorageAccess::DeviceReadWrite,
                            slab: None,
                        },
                    },
                    TensorDecl {
                        id: out_tid,
                        role: TensorRole::Output,
                        view: PhysicalView {
                            storage: StorageId(1),
                            repr: dense(DType::F32),
                            decoded_dtype: DType::F32,
                            extents: vec![SymExpr::Const(1), SymExpr::Const(4), SymExpr::Const(64)],
                            strides: vec![SymExpr::Const(256), SymExpr::Const(64), SymExpr::Const(1)],
                            byte_offset: SymExpr::Const(0),
                            generation: 0,
                            access: StorageAccess::DeviceReadWrite,
                            slab: None,
                        },
                    },
                ],
                work_domains: domains,
                body,
                result: RegionValue::Tuple(vec![]),
                use_edges: vec![],
            };
            let st = ExtractedStage {
                fusion_stage: crate::fusion::FusionStage {
                    node: ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: vec![StmtId(1)],
                            parallel_output_axes: vec![0, 1],
                        },
                        mapping: crate::ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![],
                    },
                    access: crate::fusion::StageAccess::Root,
                    output_tile_extent: 64,
                    split_k: 1,
                },
                grid: DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(4), SymExpr::Const(1)]),
                outer_parallel: vec![
                    OuterParallelLoop {
                        axis: r_ax,
                        start: SymExpr::Const(0),
                        extent: SymExpr::Const(1),
                        step: SymExpr::Const(1),
                    },
                    OuterParallelLoop {
                        axis: e_ax,
                        start: SymExpr::Const(0),
                        extent: SymExpr::Const(4),
                        step: SymExpr::Const(1),
                    },
                ],
                has_inner_loop: true,
                delegated_inner_parallel_axes: delegated,
                writes_loop_local_scratch: false,
                contraction_selection: None,
                reads_tensors: [t_tid].into_iter().collect(),
                writes_tensors: [t_tid, out_tid].into_iter().collect(),
                reads_vals: HashSet::new(),
                writes_vals: HashSet::new(),
                has_observable_effect: true,
                primary_output_val: None,
                primary_output_tensor: Some(out_tid),
                is_reduction: false,
            };
            (prog, st, t_tid)
        };

        let no_ext = HashSet::new();
        let (prog_shared, st_shared, _) = make_case(true, false);
        let tmap_shared: HashMap<TensorId, &TensorDecl> =
            prog_shared.tensors.iter().map(|d| (d.id, d)).collect();
        assert_eq!(
            find_warp_tiled_delegated_extent(&st_shared, &prog_shared, &tmap_shared, &no_ext),
            None,
            "mf3km5: unprivatized shared-global scratch written by non-tiled sibling must be rejected"
        );

        let (prog_ow, st_ow, _) = make_case(false, true);
        let tmap_ow: HashMap<TensorId, &TensorDecl> =
            prog_ow.tensors.iter().map(|d| (d.id, d)).collect();
        assert_eq!(
            find_warp_tiled_delegated_extent(&st_ow, &prog_ow, &tmap_ow, &no_ext),
            None,
            "mf3km5: non-tiled scratch overwritten after tiled reader must be rejected"
        );

        let (prog_ok, st_ok, t_tid) = make_case(false, false);
        let tmap_ok: HashMap<TensorId, &TensorDecl> =
            prog_ok.tensors.iter().map(|d| (d.id, d)).collect();
        assert_eq!(
            find_warp_tiled_delegated_extent(&st_ok, &prog_ok, &tmap_ok, &no_ext)
                .map(|(ext, _)| ext),
            Some(SymExpr::Const(64)),
            "mf3km5: CTA-private single-launch write-once scratch (like down_row) must remain admitted"
        );

        let ext_set: HashSet<TensorId> = [t_tid].into_iter().collect();
        assert_eq!(
            find_warp_tiled_delegated_extent(&st_ok, &prog_ok, &tmap_ok, &ext_set),
            None,
            "mf3km5: cross-launch scratch touched outside launch must be rejected"
        );
    }

    /// mbm8dm #3 witness: `DriverLoweringCompat::can_replicate_scalar_preamble_stages`
    /// must compute `consumer_domain_lcp` ONCE per closure (`O(|dest| + |req|)`),
    /// not rescan all consumers for every nonempty-prefix ancestor (`O(D * D)`).
    #[test]
    fn mbm8dm_3_driver_lowering_compat_consumer_lcp_linear_scaling() {
        use crate::fusion::{
            collect_replicable_scalar_preamble_closure, DagStage, FusionStage, StageAccess,
            StageDag, StagePattern,
        };
        use crate::ExecutionMapping;

        const D: usize = 256;
        let ax_g = AxisId(0);
        let ax_h = AxisId(1);
        let mk_budget = || ResourceBudget {
            smem_bytes: 0,
            regs_per_thread: 16,
            min_ctas_per_sm: 1,
            required_subgroup_size: None,
        };

        let mut extracted: Vec<ExtractedStage> = Vec::with_capacity(2 * D);
        let mut dag_stages: Vec<DagStage> = Vec::with_capacity(2 * D);

        // First D stages: chain of nonempty-prefix pure-scalar preamble stages inside `ax_g`.
        for i in 0..D {
            let v_out = ValId(i as u32);
            let reads: Vec<ValId> = if i == 0 {
                vec![]
            } else {
                vec![ValId((i - 1) as u32)]
            };
            let node = ScheduledNode {
                work_domains: vec![WorkDomainId(i as u32)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: Block {
                        scope: ControlScopeId(0),
                        domain: WorkDomainId(i as u32),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            };
            let fs = FusionStage {
                node,
                access: StageAccess::Root,
                output_tile_extent: 1,
                split_k: 1,
            };
            extracted.push(ExtractedStage {
                fusion_stage: fs.clone(),
                grid: DispatchGrid::Direct([
                    SymExpr::Const(8),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                outer_parallel: vec![OuterParallelLoop {
                    axis: ax_g,
                    start: SymExpr::Const(0),
                    extent: SymExpr::Const(8),
                    step: SymExpr::Const(1),
                }],
                has_inner_loop: false,
                delegated_inner_parallel_axes: vec![],
                writes_loop_local_scratch: false,
                contraction_selection: None,
                reads_tensors: HashSet::new(),
                writes_tensors: HashSet::new(),
                reads_vals: reads.iter().copied().collect(),
                writes_vals: HashSet::from([v_out]),
                has_observable_effect: false,
                primary_output_val: Some(v_out),
                primary_output_tensor: None,
                is_reduction: false,
            });
            dag_stages.push(DagStage {
                stage: fs,
                pattern: StagePattern::Pointwise,
                reads_tensors: vec![],
                writes_tensors: vec![],
                reads_vals: reads,
                writes_vals: vec![v_out],
                tensor_bytes: HashMap::new(),
                storage_aliases: vec![],
                has_observable_effect: false,
                budget: mk_budget(),
                block_threads: 32,
                batch_m: 1,
                consumer_cta_fanout: 1,
            });
        }

        // Next D stages: consumers inside `[ax_g, ax_h]` reading the last preamble ValId.
        let mut consumer_indices = Vec::with_capacity(D);
        for j in 0..D {
            let idx = D + j;
            consumer_indices.push(idx);
            let node = ScheduledNode {
                work_domains: vec![WorkDomainId(idx as u32)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![],
                    parallel_output_axes: vec![0, 1],
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            };
            let fs = FusionStage {
                node,
                access: StageAccess::Root,
                output_tile_extent: 1,
                split_k: 1,
            };
            let last_v = ValId((D - 1) as u32);
            extracted.push(ExtractedStage {
                fusion_stage: fs.clone(),
                grid: DispatchGrid::Direct([
                    SymExpr::Const(8),
                    SymExpr::Const(16),
                    SymExpr::Const(1),
                ]),
                outer_parallel: vec![
                    OuterParallelLoop {
                        axis: ax_g,
                        start: SymExpr::Const(0),
                        extent: SymExpr::Const(8),
                        step: SymExpr::Const(1),
                    },
                    OuterParallelLoop {
                        axis: ax_h,
                        start: SymExpr::Const(0),
                        extent: SymExpr::Const(16),
                        step: SymExpr::Const(1),
                    },
                ],
                has_inner_loop: false,
                delegated_inner_parallel_axes: vec![],
                writes_loop_local_scratch: false,
                contraction_selection: None,
                reads_tensors: HashSet::new(),
                writes_tensors: HashSet::from([TensorId(j as u32)]),
                reads_vals: HashSet::from([last_v]),
                writes_vals: HashSet::new(),
                has_observable_effect: false,
                primary_output_val: None,
                primary_output_tensor: Some(TensorId(j as u32)),
                is_reduction: false,
            });
            dag_stages.push(DagStage {
                stage: fs,
                pattern: StagePattern::Pointwise,
                reads_tensors: vec![],
                writes_tensors: vec![TensorId(j as u32)],
                reads_vals: vec![last_v],
                writes_vals: vec![],
                tensor_bytes: HashMap::new(),
                storage_aliases: vec![],
                has_observable_effect: false,
                budget: mk_budget(),
                block_threads: 32,
                batch_m: 1,
                consumer_cta_fanout: 1,
            });
        }

        let dag = StageDag::from_stages(dag_stages).expect("dag");
        let test_target = test_cuda_target();
        let test_caps = test_cuda_caps();
        let compat = DriverLoweringCompat::new(
            &extracted,
            &test_target,
            test_caps,
            test_target.max_grid_dim(test_caps.backend),
            GridSpecializationBounds::default(),
        );
        let closure = collect_replicable_scalar_preamble_closure(
            &compat,
            &dag,
            D - 1,
            &consumer_indices,
            &consumer_indices,
        )
        .expect("closure must succeed");
        assert_eq!(closure.len(), D);
        let scans = compat.consumer_lcp_scans.get();
        assert!(
            scans <= 2 * D,
            "mbm8dm #3: consumer LCP must scan each consumer at most once per slice (<= {}), got {scans} (quadratic would be {})",
            2 * D,
            2 * D * D
        );
    }

    /// mnnmhv #3 witness: dense F16 contraction where `k = 0..32` but physical
    /// operand `K = 64` (`A[32, 64]`, `B[32, 64]`) must decline `MatrixUnit` MMA
    /// even when the target supports F16 MMA, routing through `StreamingVector`
    /// dense FMA which honors `k_end = 32`.
    #[test]
    fn mnnmhv_3_dense_f16_mma_declines_when_k_end_differs_from_physical_k() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src = r#"
fn partial_k_gemm(
    a: &tensor[32, 64] f16,
    b: &tensor[32, 64] f16,
    c: &mut tensor[32, 32] f32,
):
    for m in 0..32:
        for n in 0..32:
            let mut acc = 0.0
            for k in 0..32:
                acc = acc + f32(a[m, k]) * f32(b[n, k])
            c[m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "mnnmhv_3.seismic".into(),
            text: src.into(),
        }]))
        .expect("check mnnmhv_3");
        let entry = checked
            .entry(
                checked.entry_named("partial_k_gemm").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);

        let target = TargetContext {
            name: "test-sm89-f16-mma".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![seismic_operand::MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: seismic_operand::MmaElem::F16,
                b: seismic_operand::MmaElem::F16,
                acc: seismic_operand::MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 89,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 32,
        };
        let art = crate::driver::schedule_program_with_options(
            &prog,
            &target,
            caps,
            &ScheduleProgramOptions::for_tests().with_row_range(32..33),
        )
        .expect("schedule partial_k_gemm");
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                for sn in &k.graph().nodes {
                    if let ScheduledNodeKind::Contract { recipes, .. } = &sn.kind {
                        assert!(
                            recipes.iter().all(|(_, r)| r.mma().is_none()),
                            "mnnmhv #3: contraction with k_end=32 != physical K=64 must decline MatrixUnit MMA, got {recipes:?}"
                        );
                    }
                }
            }
        }
    }

    /// mnnmhv #4 witness: MRW must NOT use `ServedRowRange::max_rows` / `caps.batch_m`
    /// to admit an unrelated symbolic dimension `R` onto `grid.y` when `R` is not
    /// the program's batch/row extent, and `Promoted2dWarpTiled` must reject
    /// unproven symbolic `outer_0` (e.g. open-ended `row_range = 1..u64::MAX`).
    #[test]
    fn mnnmhv_4_mrw_declines_unrelated_symbolic_param_on_grid_y() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // Leading external tensor `anchor[M, 64]` defines canonical batch/row `M`;
        // contraction iterates over unrelated symbolic `R` (`z[R, 64] -> y[R, 128]`).
        let src = r#"
fn mrw_unrelated_r[M, R](
    anchor: &tensor[M, 64] f16,
    z: &tensor[R, 64] f16,
    w: &tensor[128, 64] W,
    y: &mut tensor[R, 128] f32,
):
    for r in 0..R:
        for n in 0..128:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + f32(z[r, k]) * f32(w[n, k])
            y[r, n] = acc + f32(anchor[0, 0]) * 0.0
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "mnnmhv_4.seismic".into(),
            text: src.into(),
        }]))
        .expect("check mnnmhv_4");
        let w_repr =
            seismic_lang::registry::representation("q8g32s@rows16").expect("q8g32s@rows16");
        let entry = checked
            .entry(
                checked.entry_named("mrw_unrelated_r").expect("entry"),
                &ElementBindings::new().bind("W", w_repr),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);
        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        // Even with bounded `row_range = 1..2` (bounding `M`), unrelated `R`
        // must NOT be admitted onto `grid.y` via MRW.
        let decode_opts = ScheduleProgramOptions::for_tests().with_row_range(1..2);
        let art = crate::driver::schedule_program_with_options(&prog, &target, caps, &decode_opts)
            .expect("schedule mrw_unrelated_r");
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                if let DispatchGrid::Direct([_, gy, gz]) = k.grid() {
                    assert!(
                        sym_expr_proven_within_grid_yz(&gy.simplify()),
                        "mnnmhv #4: unrelated symbolic R must not be admitted onto grid.y (got gy={gy:?}, mrw={:?})",
                        k.multi_row_warp_mapping()
                    );
                    assert!(
                        sym_expr_proven_within_grid_yz(&gz.simplify()),
                        "mnnmhv #4: grid.z must be proven <= MAX_SAFE_GRID_YZ (got gz={gz:?})"
                    );
                }
            }
        }
    }

    /// mjwtus #2 witness:
    /// 1. `is_program_batch_row_extent` must NOT bind an independent `[R, N]` output
    ///    to `ServedRowRange` when `x` is `[M, K]` (so `R = 65536` never hits `grid.y`).
    /// 2. `Outer2dCtaCoop` and `Outer3dCtaCoop` must decline direct `grid.y` / `grid.z`
    ///    whenever `grid.y` or `grid.z` is not proven `<= MAX_SAFE_GRID_YZ` (e.g. `Const(65536)`).
    #[test]
    fn mjwtus_2_grid_yz_rejects_independent_output_and_oversized_const_outer_2d_3d() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let target = TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };

        // Case 1: Independent `[R, 128]` output alongside `[M, 64]` input under `row_range = 1..2`.
        let src_indep_out = r#"
fn indep_out_r[M, R](
    x: &tensor[M, 64] f16,
    w: &tensor[128, 64] W,
    y: &mut tensor[R, 128] f32,
):
    for r in 0..R:
        for n in 0..128:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + f32(x[0, k]) * f32(w[n, k])
            y[r, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "mjwtus_2_indep.seismic".into(),
            text: src_indep_out.into(),
        }]))
        .expect("check indep_out_r");
        let w_repr =
            seismic_lang::registry::representation("q8g32s@rows16").expect("q8g32s@rows16");
        let entry = checked
            .entry(
                checked.entry_named("indep_out_r").expect("entry"),
                &ElementBindings::new().bind("W", w_repr),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);
        let decode_opts = ScheduleProgramOptions::for_tests().with_row_range(1..2);
        let art = crate::driver::schedule_program_with_options(&prog, &target, caps, &decode_opts)
            .expect("schedule indep_out_r");
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                if let DispatchGrid::Direct([_, gy, gz]) = k.grid() {
                    assert!(
                        sym_expr_proven_within_grid_yz(&gy.simplify()),
                        "mjwtus #2: independent [R, N] output must NOT be admitted onto grid.y (got gy={gy:?})"
                    );
                    assert!(
                        sym_expr_proven_within_grid_yz(&gz.simplify()),
                        "mjwtus #2: grid.z must be proven <= MAX_SAFE_GRID_YZ (got gz={gz:?})"
                    );
                }
            }
        }

        // Case 2: `Outer2dCtaCoop` with `Const(65536)` outer dim must not emit `grid.y = 65536`.
        let src_outer2d_big = r#"
fn outer2d_big(
    x: &tensor[65536, 4, 64] f32,
    y: &mut tensor[65536, 4] f32,
):
    for r in 0..65536:
        for c in 0..4:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + x[r, c, k]
            y[r, c] = acc
"#;
        let checked2 = check_source(SourceSet::new(vec![SourceFile {
            path: "mjwtus_2_outer2d.seismic".into(),
            text: src_outer2d_big.into(),
        }]))
        .expect("check outer2d_big");
        let entry2 = checked2
            .entry(
                checked2.entry_named("outer2d_big").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog2 = seismic_loop_ir::lift_entry(&entry2, seismic_loop_ir::AdmitContract::Standard);
        let art2 = crate::driver::schedule_program(&prog2, &target, caps)
            .expect("schedule outer2d_big");
        for node in art2.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                if let DispatchGrid::Direct([_, gy, gz]) = k.grid() {
                    assert!(
                        sym_expr_proven_within_grid_yz(&gy.simplify()),
                        "mjwtus #2: Outer2dCtaCoop must NOT emit Const(65536) on grid.y (got gy={gy:?})"
                    );
                    assert!(
                        sym_expr_proven_within_grid_yz(&gz.simplify()),
                        "mjwtus #2: grid.z must be proven <= MAX_SAFE_GRID_YZ (got gz={gz:?})"
                    );
                }
            }
        }
    }

    /// m8dhdn #4 witness: reshaped rank-3 contraction (`A[32, 4, 16] × B[32, 64]`)
    /// with `k = 0..32` (`k_end != physical_k`) must decline `MatrixUnit` MMA via the
    /// shared `contraction_k_matches_physical` check and route to `StreamingVector`.
    #[test]
    fn m8dhdn_4_reshaped_rank3_declines_mma_when_k_end_differs_from_physical_k() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_operand::{MmaElem, MmaSpec};

        let src = r#"
fn reshaped_partial_k(
    a: &tensor[32, 4, 16] f16,
    w: &tensor[32, 64] W,
    y: &mut tensor[32, 32] f32,
):
    for m in 0..32:
        for n in 0..32:
            let mut acc = 0.0
            for k in 0..32:
                let q = k / 16
                let r = k % 16
                acc = acc + f32(a[m, q, r]) * f32(w[n, k])
            y[m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "m8dhdn_4.seismic".into(),
            text: src.into(),
        }]))
        .expect("check m8dhdn_4");
        let w_repr =
            seismic_lang::registry::representation("q8g32s@mma16").expect("q8g32s@mma16");
        let entry = checked
            .entry(
                checked.entry_named("reshaped_partial_k").expect("entry"),
                &ElementBindings::new().bind("W", w_repr),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);
        let target = TargetContext {
            name: "test-sm120-mma".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 32,
        };
        let art = crate::driver::schedule_program_with_options(
            &prog,
            &target,
            caps,
            &ScheduleProgramOptions::for_tests().with_row_range(32..33),
        )
        .expect("schedule m8dhdn_4");
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                for gnode in &k.graph().nodes {
                    if let ScheduledNodeKind::Contract { recipes, .. } = &gnode.kind {
                        assert!(
                            recipes.iter().all(|(_, r)| r.mma().is_none()),
                            "m8dhdn #4: reshaped rank-3 contraction with k_end=32 != physical K=64 must decline MatrixUnit MMA, got {recipes:?}"
                        );
                    }
                }
            }
        }
    }

    /// m9nrtr #4 witness: Native MMA builds `grid.y = ceil(M / tile_m)`. When `M`
    /// would produce `grid.y > 65535` (e.g. `M = 65536 * 64 = 4_194_304`), the
    /// scheduler must demote MMA and legalize `grid.y <= 65535` / `grid.z <= 65535`
    /// instead of emitting an illegal CUDA/Vulkan launch grid.
    #[test]
    fn m9nrtr_4_native_mma_oversized_grid_y_legalized() {
        use seismic_lang::checked::{SourceFile, SourceSet, check_source};
        use seismic_lang::entry::ElementBindings;
        use seismic_operand::{MmaElem, MmaSpec};

        let src = r#"
fn gemm_oversized_m(
    a: &tensor[4194304, 64] f16,
    w: &tensor[64, 64] f16,
    y: &mut tensor[4194304, 64] f32,
):
    for m in 0..4194304:
        for n in 0..64:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + f32(a[m, k]) * f32(w[n, k])
            y[m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "m9nrtr_4.seismic".into(),
            text: src.into(),
        }]))
        .expect("check m9nrtr_4");
        let entry = checked
            .entry(
                checked.entry_named("gemm_oversized_m").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, seismic_loop_ir::AdmitContract::Standard);
        let target = TargetContext {
            name: "test-sm120-mma".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 4_194_304,
        };
        let art = crate::driver::schedule_program_with_options(
            &prog,
            &target,
            caps,
            &ScheduleProgramOptions::for_tests(),
        )
        .expect("schedule m9nrtr_4");
        let mut saw_kernel = false;
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                saw_kernel = true;
                if let DispatchGrid::Direct([_gx, gy, gz]) = k.grid() {
                    assert!(
                        sym_expr_proven_within_grid_yz(&gy.simplify()),
                        "m9nrtr #4: grid.y must be proven <= 65535, got {gy:?}"
                    );
                    assert!(
                        sym_expr_proven_within_grid_yz(&gz.simplify()),
                        "m9nrtr #4: grid.z must be proven <= 65535, got {gz:?}"
                    );
                }
            }
        }
        assert!(saw_kernel, "m9nrtr #4: expected at least one scheduled kernel");
    }

    #[test]
    fn mvpwnk_6_launch_has_only_nested_serial_inner_loops_rejects_parallel_inner() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            AxisId, Block, ControlScopeId, PureExpr, Stmt, StmtId, SymExpr, TensorId, WorkDomainId,
        };
        let make_outer_for = |inner_parallel: bool| Stmt::For {
            domain: WorkDomainId(0),
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(64),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::For {
                        domain: WorkDomainId(1),
                        axis: AxisId(1),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(16),
                        step: SymExpr::Const(1),
                        parallel: inner_parallel,
                        carries: vec![],
                        body: Block {
                            scope: ControlScopeId(2),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(2),
                                Stmt::Store {
                                    scope: ControlScopeId(2),
                                    tensor: TensorId(0),
                                    indices: vec![
                                        PureExpr::Axis(AxisId(0)),
                                        PureExpr::Axis(AxisId(1)),
                                    ],
                                    value: PureExpr::Const(ReferenceScalar::F32(0)),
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
        };
        let launch = FusedLaunch {
            graph: ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![StmtId(0)],
                        parallel_output_axes: vec![0],
                    },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 0, 0],
                        warp_axis: 0,
                        lane_axis: 0,
                    },
                    outputs: vec![],
                }],
            },
            stage_indices: vec![0],
            applied_rules: vec![],
            output_residencies: vec![],
        };

        let serial_stmt = make_outer_for(false);
        let mut serial_map = HashMap::new();
        serial_map.insert(StmtId(0), &serial_stmt);
        assert!(
            launch_has_only_nested_serial_inner_loops(&launch, &serial_map),
            "serial inner store loop must be accepted"
        );

        let parallel_stmt = make_outer_for(true);
        let mut parallel_map = HashMap::new();
        parallel_map.insert(StmtId(0), &parallel_stmt);
        assert!(
            !launch_has_only_nested_serial_inner_loops(&launch, &parallel_map),
            "mvpwnk #6: inner For with parallel: true must be rejected"
        );
    }

    /// Consolidation Slice 2 witness: `Outer2dCtaCoop` with nonzero `start` (`start = 4`, `step = 1`)
    /// MUST preserve `start != 0` via `AxisBinding::CtaLinearized { stride: 1, start: 4, step: 1, is_outermost: true }`
    /// instead of dropping `start` into `AxisBinding::CtaDirect` (the former `cta_direct_or_strided_binding` bug).
    #[test]
    fn slice2_outer2d_cta_coop_preserves_nonzero_start() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src = r#"
fn outer2d_nonzero_start(
    x: &tensor[16, 16, 64] f32,
    y: &mut tensor[16, 16] f32,
):
    for r in 4..8:
        for c in 2..6:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + x[r, c, k]
            y[r, c] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "slice2_outer2d_start.seismic".into(),
            text: src.into(),
        }]))
        .expect("check slice2_outer2d_start");
        let entry = checked
            .entry(
                checked.entry_named("outer2d_nonzero_start").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);
        let target = TargetContext {
            name: "sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 96 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let artifact = crate::schedule_program(&prog, &target, caps).expect("schedule");
        let mut saw_r = false;
        let mut saw_c = false;
        for node in artifact.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                for (_, b) in &k.coordinate_map().bindings {
                    if let crate::AxisBinding::CtaLinearized {
                        dim: GpuAxisDim::Y,
                        stride: SymExpr::Const(1),
                        start: SymExpr::Const(4),
                        step: SymExpr::Const(1),
                        is_outermost: true,
                        ..
                    } = b
                    {
                        saw_r = true;
                    }
                    if let crate::AxisBinding::CtaLinearized {
                        dim: GpuAxisDim::X,
                        stride: SymExpr::Const(1),
                        start: SymExpr::Const(2),
                        step: SymExpr::Const(1),
                        is_outermost: true,
                        ..
                    } = b
                    {
                        saw_c = true;
                    }
                }
            }
        }
        assert!(
            saw_r && saw_c,
            "Slice 2: Outer2dCtaCoop must preserve nonzero start (r=4..8, c=2..6) in ScheduledCoordinateMap"
        );
    }

    /// Astra m6tzyt #4 witness: Metal/CPU 32-bit `grid.z` still obeys the `u32::MAX`
    /// dispatch ABI limit. A 4D grouped contraction with `G0 = 65536, G1 = 65536`
    /// (`G0 * G1 = 2^32 > u32::MAX`) must be legalized so NO grid dim exceeds `u32::MAX`.
    #[test]
    fn m6tzyt_4_metal_grouped_contract_65536_x_65536_respects_u32_dispatch_abi() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let src = r#"
fn grouped_u32_overflow(
    x: &tensor[65536, 65536, 1, 32] f32,
    w: &tensor[65536, 65536, 64, 32] f32,
    y: &mut tensor[65536, 65536, 1, 64] f32,
):
    for g0 in 0..65536:
        for g1 in 0..65536:
            for m in 0..1:
                for n in 0..64:
                    let mut acc = 0.0
                    for k in 0..32:
                        acc = acc + x[g0, g1, m, k] * w[g0, g1, n, k]
                    y[g0, g1, m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "m6tzyt_4.seismic".into(),
            text: src.into(),
        }]))
        .expect("check m6tzyt_4");
        let entry = checked
            .entry(
                checked.entry_named("grouped_u32_overflow").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);
        let target = TargetContext {
            name: "apple_m5".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_nax_int8: false,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let artifact = crate::schedule_program(&prog, &target, caps).expect("schedule m6tzyt_4");
        let mut saw_kernel = false;
        for node in artifact.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                saw_kernel = true;
                if let DispatchGrid::Direct([gx, gy, gz]) = k.grid() {
                    for (dim_name, expr) in [("x", gx), ("y", gy), ("z", gz)] {
                        if let SymExpr::Const(v) = expr.simplify() {
                            assert!(
                                v <= i64::from(u32::MAX),
                                "m6tzyt #4: grid.{dim_name} = {v} overflows u32::MAX dispatch ABI"
                            );
                        }
                    }
                }
            }
        }
        assert!(saw_kernel, "m6tzyt #4: expected at least one scheduled kernel");
    }

    /// Astra m6tzyt #5 witness: `fusion.rs` must NOT veto tensor-writing `PrologueInline`
    /// fusion into a dense `N == 1` contraction where MRW is not actually feasible.
    #[test]
    fn m6tzyt_5_dense_n1_contract_does_not_veto_prologue_inline() {
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let dense_fmt = OperandFormat::from_registry_name("f32").expect("dense f32 format");
        let dense_recipe = derive_recipes(&dense_fmt, caps)
            .into_iter()
            .find(|r| r.mma().is_none())
            .expect("dense F32 recipe");

        let mut st_n1 = dummy_contract_stage(TensorId(2));
        if let ScheduledNodeKind::Contract { recipes, .. } = &mut st_n1.fusion_stage.node.kind {
            recipes.push((TensorId(1), dense_recipe.clone()));
        }
        st_n1.outer_parallel = vec![
            OuterParallelLoop {
                axis: AxisId(0),
                extent: SymExpr::Const(1),
                start: SymExpr::Const(0),
                step: SymExpr::Const(1),
            },
            OuterParallelLoop {
                axis: AxisId(1),
                extent: SymExpr::Const(1),
                start: SymExpr::Const(0),
                step: SymExpr::Const(1),
            },
        ];

        let mut st_n64 = st_n1.clone();
        st_n64.outer_parallel[1].extent = SymExpr::Const(64);

        let stages = vec![st_n1, st_n64];
        let cuda_target = test_cuda_target();
        let compat = DriverLoweringCompat::new(
            &stages,
            &cuda_target,
            caps,
            cuda_target.max_grid_dim(caps.backend),
            GridSpecializationBounds::default(),
        );
        let dummy_dag = StageDag::from_stages(Vec::new()).expect("empty dag");
        assert!(
            !compat.stage_mrw_feasible(&dummy_dag, 0),
            "m6tzyt #5: dense N==1 Contract must report stage_mrw_feasible == false so PrologueInline is not falsely vetoed"
        );
        assert!(
            compat.stage_mrw_feasible(&dummy_dag, 1),
            "m6tzyt #5: dense N==64 Contract must still report stage_mrw_feasible == true"
        );

        // mnye5s #3 witness: dense N==64 contraction on a 4-lane CPU (where MRW is
        // only available for PackedRows `Rows8`, never dense) MUST report
        // `stage_mrw_feasible == false` so tensor-writing `PrologueInline` is NOT
        // falsely vetoed by fusion!
        let cpu4_target = crate::TargetContext {
            name: "test_cpu_4lane".into(),
            max_threads_per_cta: 8,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 16384,
            reg_alloc_granularity: 1,
            supported_subgroup_sizes: [4, 4],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let cpu4_caps = TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: true,
                has_avx512_vnni: false,
            },
            batch_m: 1,
        };
        let cpu4_compat = DriverLoweringCompat::new(
            &stages,
            &cpu4_target,
            cpu4_caps,
            cpu4_target.max_grid_dim(cpu4_caps.backend),
            GridSpecializationBounds::default(),
        );
        assert!(
            !cpu4_compat.stage_mrw_feasible(&dummy_dag, 1),
            "mnye5s #3: dense N==64 Contract on 4-lane CPU must report stage_mrw_feasible == false so PrologueInline is not falsely vetoed"
        );
    }

    fn test_cuda_target() -> crate::TargetContext {
        crate::TargetContext {
            name: "test_cuda_sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 48 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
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
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        }
    }

    /// Astra mpwyj5 #3 witness: MMA linearization onto `grid.x` must prove
    /// `Mtiles * Ntiles <= max_grid_dim[0]`. With `max_grid_dim = [4, 2, 1]`,
    /// `M = 192, N = 128` (`Mt = 3, Nt = 2 -> 6 > 4` for 64x64 MMA tiles) must
    /// NOT dispatch `X = 6 > 4`; it must reject MMA linearization and legalize
    /// cleanly within `[4, 2, 1]`.
    #[test]
    fn mpwyj5_3_mma_linearized_x_rejects_product_exceeding_max_grid_dim_x() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_loop_ir::AdmitContract;
        use seismic_operand::{MmaElem, MmaSpec};

        let src = r#"
fn gemm_3x2_tiles(
    x: &tensor[192, 64] f32,
    w: &tensor[128, 64] f32,
    y: &mut tensor[192, 128] f32,
):
    for m in 0..192:
        for n in 0..128:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + x[m, k] * w[n, k]
            y[m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "mpwyj5_3.seismic".into(),
            text: src.into(),
        }]))
        .expect("check mpwyj5_3");
        let entry = checked
            .entry(
                checked.entry_named("gemm_3x2_tiles").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);

        let tf32_mma = MmaSpec {
            m: 16,
            n: 8,
            k: 8,
            a: MmaElem::TF32,
            b: MmaElem::TF32,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let mut target = test_cuda_target();
        target.supported_mmas = vec![tf32_mma];
        target.max_grid_dim = Some([4, 2, 1]);
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 192,
        };

        let artifact = crate::schedule_program(&prog, &target, caps).expect("schedule mpwyj5_3");
        let mut saw_kernel = false;
        for node in artifact.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                saw_kernel = true;
                if let DispatchGrid::Direct([gx, gy, gz]) = k.grid() {
                    let limits = [4i64, 2i64, 1i64];
                    for ((dim_name, expr), limit) in
                        [("x", gx), ("y", gy), ("z", gz)].into_iter().zip(limits)
                    {
                        if let SymExpr::Const(v) = expr.simplify() {
                            assert!(
                                v <= limit,
                                "mpwyj5 #3: grid.{dim_name} = {v} exceeds max_grid_dim limit {limit} (full grid: {:?})",
                                k.grid()
                            );
                        }
                    }
                }
            }
        }
        assert!(saw_kernel, "mpwyj5 #3: expected at least one scheduled kernel");
    }

    #[test]
    fn vulkan_q8_0_open_prefill_stays_on_wmma_with_grid_stride_x() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_loop_ir::AdmitContract;
        use seismic_operand::{MmaElem, MmaSpec};

        let src = r#"
fn linear_q8_prefill[M](
    x: &tensor[M, 2048] f16,
    w: &tensor[2048, 2048] gguf_q8_0,
    y: &mut tensor[M, 2048] f32,
):
    for m in 0..M:
        for n in 0..2048:
            let mut acc = 0.0
            for k in 0..2048:
                acc = acc + f32(x[m, k]) * f32(w[n, k])
            y[m, n] = acc
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "vulkan_q8_prefill.seismic".into(),
            text: src.into(),
        }]))
        .expect("check vulkan_q8_prefill");
        let entry = checked
            .entry(
                checked.entry_named("linear_q8_prefill").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("specialize");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);

        let wmma_bf16 = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let target = TargetContext {
            name: "vulkan-rdna3".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![wmma_bf16],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 129,
        };
        let options = crate::ScheduleProgramOptions::for_tests().with_row_range(129..u64::MAX);

        let artifact = crate::schedule_program_with_options(&prog, &target, caps, &options)
            .expect("schedule vulkan q8_0 open prefill");
        let kernel = artifact
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("expected scheduled kernel");
        assert!(
            kernel.tile_pipeline().is_some(),
            "Vulkan Q8_0 129..u64::MAX must stay on WMMA (tile_pipeline.is_some()), got grid={:?}",
            kernel.grid()
        );
        match kernel.grid() {
            DispatchGrid::Direct([_, gy, _]) => {
                assert_eq!(
                    gy.simplify(),
                    SymExpr::Const(1),
                    "WMMA LinearizedX must flatten grid.y to 1"
                );
            }
            other => panic!("expected Direct grid, got {other:?}"),
        }
        assert!(
            kernel.coordinate_map().grid_stride_domains.iter().any(|d| {
                d.dim == GpuAxisDim::X && d.physical_cap == 65_535
            }),
            "Vulkan WMMA open prefill must carry CtaGridStrideDomain on X with physical_cap=65535, got {:?}",
            kernel.coordinate_map().grid_stride_domains
        );

        // Also verify non-MMA Vulkan target (no cooperative matrix) stays on MRW
        // with CtaGridStrideDomain on X instead of collapsing to scalar.
        let mut no_wmma_target = target;
        no_wmma_target.supported_mmas.clear();
        let no_wmma_caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: false,
            },
            batch_m: 129,
        };
        let mrw_artifact =
            crate::schedule_program_with_options(&prog, &no_wmma_target, no_wmma_caps, &options)
                .expect("schedule vulkan non-MMA open prefill");
        let mrw_kernel = mrw_artifact
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("expected MRW kernel");
        assert!(
            mrw_kernel.multi_row_warp_mapping().is_some(),
            "Vulkan non-MMA 129..u64::MAX must stay on MRW instead of collapsing to scalar"
        );
        assert!(
            mrw_kernel.coordinate_map().grid_stride_domains.iter().any(|d| {
                d.dim == GpuAxisDim::X && d.physical_cap == 65_535
            }),
            "Vulkan MRW open prefill must carry CtaGridStrideDomain on X with physical_cap=65535, got {:?}",
            mrw_kernel.coordinate_map().grid_stride_domains
        );
    }

    #[test]
    fn estimate_tensor_bytes_substitutes_batch_m_for_symbolic_extents() {
        use seismic_lang::registry::dense;
        use seismic_loop_ir::{
            PhysicalView, StorageAccess, StorageId, TensorDecl, TensorId, TensorRole, ValId,
        };

        let make_decl = |extents: Vec<SymExpr>, dtype: DType| TensorDecl {
            id: TensorId(0),
            view: PhysicalView {
                storage: StorageId(0),
                repr: dense(dtype),
                decoded_dtype: dtype,
                extents,
                strides: vec![],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceReadWrite,
                slab: None,
            },
            role: TensorRole::Scratch,
        };

        // Dynamic batch scratch `[O, 8192]` f32 scales with `batch_m` ONLY when
        // `batch_sym` explicitly matches `O` (`mgxxdf #5`: `batch_sym = None`
        // must not blindly assume axis 0 is `batch_m`).
        let sym_o = SymExpr::Param(ValId(1));
        let sym_scratch = make_decl(vec![sym_o.clone(), SymExpr::Const(8192)], DType::F32);
        assert_eq!(
            estimate_tensor_bytes(&sym_scratch, 550, Some(&sym_o)),
            550 * 8192 * 4
        );
        assert_eq!(
            estimate_tensor_bytes(&sym_scratch, 1, Some(&sym_o)),
            8192 * 4
        );
        assert_eq!(
            estimate_tensor_bytes(&sym_scratch, 0, Some(&sym_o)),
            8192 * 4
        );
        assert_eq!(
            estimate_tensor_bytes(&sym_scratch, 550, None),
            super::super::extract::UNKNOWN_SYMBOLIC_EXTENT_FLOOR * 8192 * 4
        );

        // Zero static extent still yields 0 bytes.
        let zero_ext = make_decl(
            vec![SymExpr::Param(ValId(1)), SymExpr::Const(0)],
            DType::F32,
        );
        assert_eq!(estimate_tensor_bytes(&zero_ext, 550, None), 0);

        // Fully static weight tensor is unaffected by `batch_m`.
        let static_weight = make_decl(
            vec![SymExpr::Const(6144), SymExpr::Const(2048)],
            DType::BF16,
        );
        assert_eq!(estimate_tensor_bytes(&static_weight, 550, None), 6144 * 2048 * 2);

        // Non-batch symbolic axis `[1, T]` f32 with `batch_m = 1` must NOT collapse to 4 B!
        let kv_row = make_decl(
            vec![SymExpr::Const(1), SymExpr::Param(ValId(2))],
            DType::F32,
        );
        let kv_bytes_no_sym = estimate_tensor_bytes(&kv_row, 1, None);
        assert!(
            kv_bytes_no_sym > 4,
            "[1, T] f32 with batch_m=1 must not collapse to 4 B, got {kv_bytes_no_sym}"
        );
        let batch_sym = SymExpr::Param(ValId(1));
        let kv_bytes_with_sym = estimate_tensor_bytes(&kv_row, 1, Some(&batch_sym));
        assert!(
            kv_bytes_with_sym > 4,
            "[1, T] f32 with batch_m=1 and batch_sym=M must not collapse to 4 B, got {kv_bytes_with_sym}"
        );
        // `[M, T]` f32 with `batch_m = 1` binds M->1 and keeps T at non-1 floor.
        let m_by_t = make_decl(
            vec![SymExpr::Param(ValId(1)), SymExpr::Param(ValId(2))],
            DType::F32,
        );
        assert_eq!(
            estimate_tensor_bytes(&m_by_t, 1, Some(&batch_sym)),
            super::super::extract::UNKNOWN_SYMBOLIC_EXTENT_FLOOR * 4
        );
    }

    #[test]
    fn solve_mrw_tile_m_preserves_multi_row_tile_m_with_low_decode_reg_knee() {
        use crate::TargetPhysics;
        use seismic_loop_ir::ValId;

        let target = TargetContext {
            name: "metal-m5-pro".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([u32::MAX, u32::MAX, u32::MAX]),
        };
        let m5_physics = TargetPhysics {
            num_sms: 20,
            l2_bytes: 20 * 1024 * 1024,
            stream_bw_gb_s: 240.0,
            vec_fp32_tflops: 7.168,
            tc_tflops: 57.344,
            tc_fma_ops_per_clk: 1024.0,
            sfu_ops_per_clk: 32.0,
            clock_ghz: 1.4,
            launch_overhead_us: 2.0,
            has_pdl: false,
            active_operand_bytes: 1,
            mem_latency_ns: 200.0,
            l2_bw_gb_s: 1200.0,
            max_warps_per_sm: 32,
            dynamic_caching_union_tax: true,
            max_load_vector_bytes: 16,
            has_opaque_cooperative_tensor: false,
        };
        let sym_m = SymExpr::Param(ValId(0));

        // Decode (M=1) remains 1.
        assert_eq!(
            solve_mrw_tile_m(1, &sym_m, 2, 2, &target, &m5_physics),
            1
        );
        // Multi-row MRW (batch_m > 1) must not collapse to tile_m=1/2 under M=1's knee=48.
        let single_rpw2 = solve_mrw_tile_m(8, &sym_m, 2, 1, &target, &m5_physics);
        let dual_rpw2 = solve_mrw_tile_m(8, &sym_m, 2, 2, &target, &m5_physics);
        let dual_rpw1 = solve_mrw_tile_m(8, &sym_m, 1, 2, &target, &m5_physics);
        assert!(
            single_rpw2 >= 4,
            "single MRW rpw=2 must keep tile_m >= 4, got {single_rpw2}"
        );
        assert!(
            dual_rpw2 >= 4,
            "dual MRW rpw=2 must keep tile_m >= 4, got {dual_rpw2}"
        );
        assert!(
            dual_rpw1 >= 4,
            "dual MRW rpw=1 must keep tile_m >= 4, got {dual_rpw1}"
        );
    }

    #[test]
    fn metal_m5_prefill_dense_expand_stays_fused_without_spurious_split() {
        use crate::{MmaElem, MmaSpec, ScheduleProgramOptions, TargetPhysics};
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "m5_prefill_dense_expand.seismic".into(),
            text: r#"
fn scale_rows[M, N](x: &tensor[M, N] f32, result: &mut tensor[M, N] U):
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            result[rows, cols] = x[rows, cols]

fn glu[M, N](gate: &tensor[M, N] A, up: &tensor[M, N] A, result: &mut tensor[M, N] A):
    parallel for rows in 0..M:
        parallel for cols in 0..N:
            let g = f32(gate[rows, cols])
            let u = f32(up[rows, cols])
            result[rows, cols] = (g / (1.0 + exp(-g))) * u

fn dense_expand_m5[M, O](
    residual: &tensor[M, 2048] f32,
    norm: &tensor[2048] NW,
    gate_weight: &tensor[8192, 2048] GW,
    up_weight: &tensor[8192, 2048] UW,
    out_rows: &tensor[O] i32,
    eps: f32,
) -> tensor[O, 8192] A where operands(GW) == operands(UW):
    let mut selected = tensor[O, 2048] f32
    parallel for row in 0..O:
        parallel for col in 0..2048:
            selected[row, col] = residual[out_rows[row], col]
    let mut normalized = tensor[O, 2048] A
    let mut gate_sum = tensor[O, 8192] f32
    let mut up_sum = tensor[O, 8192] f32
    let mut gate = tensor[O, 8192] A
    let mut up = tensor[O, 8192] A
    let mut product = tensor[O, 8192] A
    rms_norm(selected, norm, normalized, eps)
    linear(normalized, gate_weight, gate_sum)
    linear(normalized, up_weight, up_sum)
    scale_rows(gate_sum, gate)
    scale_rows(up_sum, up)
    glu(gate, up, product)
    return product
"#
            .to_string(),
        });

        let module = check_source(sources).expect("check dense_expand_m5");
        let entry_info = module
            .entries()
            .iter()
            .find(|e| e.name == "dense_expand_m5")
            .expect("dense_expand_m5 entry");
        let bindings = ElementBindings::new()
            .bind("NW", dense(DType::F32))
            .bind("GW", representation("q8g32s@rows32").expect("q8g32s@rows32"))
            .bind("UW", representation("q8g32s@rows32").expect("q8g32s@rows32"))
            .bind("A", dense(DType::F16));
        let entry = module
            .entry(entry_info.id, &bindings)
            .expect("instantiate dense_expand_m5");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let target = TargetContext {
            name: "metal-m5-pro".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 32,
                n: 32,
                k: 32,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([u32::MAX, u32::MAX, u32::MAX]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 550,
        };
        let options = ScheduleProgramOptions::for_physics(TargetPhysics {
            num_sms: 20,
            l2_bytes: 20 * 1024 * 1024,
            stream_bw_gb_s: 240.0,
            vec_fp32_tflops: 7.168,
            tc_tflops: 57.344,
            tc_fma_ops_per_clk: 1024.0,
            sfu_ops_per_clk: 32.0,
            clock_ghz: 1.4,
            launch_overhead_us: 2.0,
            has_pdl: false,
            active_operand_bytes: 1,
            mem_latency_ns: 200.0,
            l2_bw_gb_s: 1200.0,
            max_warps_per_sm: 32,
            dynamic_caching_union_tax: true,
            max_load_vector_bytes: 16,
            has_opaque_cooperative_tensor: false,
        });

        let artifact = crate::schedule_program_with_options(&prog, &target, caps, &options)
            .expect("schedule dense_expand_m5 on Metal M5 Pro at M=550");
        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert!(
            kernels.len() <= 2,
            "Metal M5 Pro M=550 dense_expand must stay fused into <=2 launches (no spurious dense_expand#2 split), got {} launches",
            kernels.len()
        );
    }

    #[test]
    fn outer_2d_warp_tiled_caps_unknown_symbolic_x_with_grid_stride_domain() {
        let src = r#"
fn wide_dot[N](
    a: &tensor[1, 128] f32,
    b: &tensor[N, 128] f32,
    out: &mut tensor[1, N] f32,
):
    for row in 0..1:
        for col in 0..N:
            let mut acc = 0.0
            for k in 0..128:
                acc = acc + a[row, k] * b[col, k]
            out[row, col] = acc
"#;
        let checked = seismic_lang::checked::check_source(seismic_lang::checked::SourceSet::new(
            vec![seismic_lang::checked::SourceFile {
                path: "wide_dot_sym_n.seismic".into(),
                text: src.into(),
            }],
        ))
        .expect("check wide_dot");
        let entry = checked
            .entry(
                checked.entry_named("wide_dot").expect("entry"),
                &seismic_lang::entry::ElementBindings::new(),
            )
            .expect("instantiate wide_dot");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);

        let target = TargetContext {
            name: "vulkan-rdna3".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: false,
            },
            batch_m: 1,
        };
        let artifact = crate::schedule_program(&prog, &target, caps)
            .expect("schedule wide_dot with unknown symbolic N");
        let kernel = artifact
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("expected scheduled kernel");
        // Verify grid.x is NEVER an uncapped symbolic CeilDiv: whenever WarpTiled
        // is selected, grid.x MUST be capped at 65535 with CtaGridStrideDomain on X.
        let has_warp_tiled = kernel
            .coordinate_map()
            .bindings
            .iter()
            .any(|(_, b)| matches!(b, AxisBinding::WarpTiled { .. }));
        if has_warp_tiled {
            match kernel.grid() {
                DispatchGrid::Direct([gx, _, _]) => {
                    assert!(
                        matches!(gx, SymExpr::Min(_, hi) if **hi == SymExpr::Const(65_535)),
                        "outer_2d_warp_tiled must cap unknown symbolic X with Min(_, 65535), got {gx:?}"
                    );
                }
                other => panic!("expected Direct grid, got {other:?}"),
            }
            assert!(
                kernel
                    .coordinate_map()
                    .grid_stride_domains
                    .iter()
                    .any(|d| d.dim == GpuAxisDim::X && d.physical_cap == 65_535),
                "outer_2d_warp_tiled with unknown symbolic N must carry CtaGridStrideDomain on X (cap=65535), got {:?}",
                kernel.coordinate_map().grid_stride_domains
            );
        } else {
            // Even if scheduled onto MRW/other path, X must still be capped at 65535.
            assert!(
                kernel
                    .coordinate_map()
                    .grid_stride_domains
                    .iter()
                    .any(|d| d.dim == GpuAxisDim::X && d.physical_cap == 65_535),
                "unknown symbolic N kernel must carry CtaGridStrideDomain on X (cap=65535), got grid={:?} domains={:?}",
                kernel.grid(),
                kernel.coordinate_map().grid_stride_domains
            );
        }
    }

    #[test]
    fn outer_2d_warp_tiled_items_per_warp_4_on_gpu_and_disabled_on_cpu() {
        // 3D weight operand (`w[128000, 4, 32]`) routes through 2D `ExactOrderedParallelOut`
        // (not 2D `Contract`), and the trailing `out_sum` consumer creates a downstream
        // tensor dependency on `logits` (which previously emitted a phantom `consumers: []`
        // `ValueResidency::Register` edge that clamped `items_per_warp` to 1).
        let src = r#"
fn readout_3d_like(
    features: &tensor[1, 128] f32,
    w: &tensor[128000, 4, 32] f32,
    logits: &mut tensor[1, 128000] f32,
    out_max: &mut tensor[1] f32,
):
    parallel for row in 0..1:
        parallel for col in 0..128000:
            let mut acc = 0.0
            for k in 0..128:
                acc = acc + features[row, k] * w[col, k / 32, k % 32]
            logits[row, col] = acc
    out_max[0] = logits[0, 0]
"#;
        let checked = seismic_lang::checked::check_source(seismic_lang::checked::SourceSet::new(
            vec![seismic_lang::checked::SourceFile {
                path: "readout_3d_like.seismic".into(),
                text: src.into(),
            }],
        ))
        .expect("check readout_3d_like");
        let entry = checked
            .entry(
                checked.entry_named("readout_3d_like").expect("entry"),
                &seismic_lang::entry::ElementBindings::new(),
            )
            .expect("instantiate readout_3d_like");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);

        let gpu_target = TargetContext {
            name: "metal-m5-pro".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let gpu_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: false,
                has_nax_int8: false,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let gpu_art = crate::schedule_program(&prog, &gpu_target, gpu_caps)
            .expect("schedule readout_3d_like on Metal");
        let warp_tiled_kernel = gpu_art
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k)
                    if k.coordinate_map()
                        .bindings
                        .iter()
                        .any(|(_, b)| matches!(b, AxisBinding::WarpTiled { .. })) =>
                {
                    Some(k)
                }
                _ => None,
            })
            .expect("GPU must schedule 3D-weight readout onto outer_2d_warp_tiled");
        let items_per_warp = warp_tiled_kernel
            .coordinate_map()
            .bindings
            .iter()
            .find_map(|(_, b)| match b {
                AxisBinding::WarpTiled { items_per_warp, .. } => Some(*items_per_warp),
                _ => None,
            })
            .expect("WarpTiled binding");
        assert_eq!(
            items_per_warp, 4,
            "outer_2d_warp_tiled must use items_per_warp=4 (no phantom has_cross_stage_reg clamp)"
        );
        assert_eq!(
            *warp_tiled_kernel.grid(),
            DispatchGrid::Direct([SymExpr::Const(8000), SymExpr::Const(1), SymExpr::Const(1)]),
            "128000 / (4 warps * 4 items) must yield 8000 CTAs"
        );

        let cpu_target = TargetContext {
            name: "cpu-avx512".into(),
            max_threads_per_cta: 256,
            max_ctas_per_sm: 1,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 64,
            max_regs_per_sm: 16384,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [16, 16],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let cpu_caps = TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            },
            batch_m: 1,
        };
        let cpu_art = crate::schedule_program(&prog, &cpu_target, cpu_caps)
            .expect("schedule readout_3d_like on CPU");
        let cpu_has_warp_tiled = cpu_art.step_graph().nodes().iter().any(|n| match n {
            crate::StepNode::Kernel(k) => k
                .coordinate_map()
                .bindings
                .iter()
                .any(|(_, b)| matches!(b, AxisBinding::WarpTiled { .. })),
            _ => false,
        });
        assert!(
            !cpu_has_warp_tiled,
            "DD 92: CPU backend must never select outer_2d_warp_tiled"
        );
    }

    #[test]
    fn wide_partitioned_reduce_splits_into_2stage_multi_cta_and_drops_dead_scratch() {
        let src = r#"
fn certify_wide(
    view: &tensor[1, 128000] f32,
    floor: &tensor[1] f32,
    threshold: &mut tensor[1] f32,
):
    let mut kept = tensor[1, 128000] f32
    for row in 0..1:
        let mut lowest = tensor[128000] f32
        for token in 0..128000:
            let v = view[row, token]
            lowest[token] = -1.0e30
            if v > 0.0:
                lowest[token] = v
        threshold[row] = max(floor[row], reduce(lowest, 0, max))
        for token in 0..128000:
            let v = view[row, token]
            kept[row, token] = -1.0e30
            if v >= threshold[row]:
                kept[row, token] = v
"#;
        let checked = seismic_lang::checked::check_source(seismic_lang::checked::SourceSet::new(
            vec![seismic_lang::checked::SourceFile {
                path: "certify_wide.seismic".into(),
                text: src.into(),
            }],
        ))
        .expect("check certify_wide");
        let entry = checked
            .entry(
                checked.entry_named("certify_wide").expect("entry"),
                &seismic_lang::entry::ElementBindings::new(),
            )
            .expect("instantiate certify_wide");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);

        let gpu_target = TargetContext {
            name: "metal-m5-pro".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let gpu_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: false,
                has_nax_int8: false,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let art = crate::schedule_program(&prog, &gpu_target, gpu_caps)
            .expect("schedule certify_wide on Metal");
        let kernels: Vec<&crate::ScheduledKernel> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let summary: Vec<String> = kernels
            .iter()
            .map(|k| {
                let kinds: Vec<&str> = k
                    .graph()
                    .nodes
                    .iter()
                    .map(|n| match &n.kind {
                        ScheduledNodeKind::PartitionedReduce { .. } => "PartitionedReduce",
                        ScheduledNodeKind::ExactOrderedParallelOut { .. } => "ExactOrderedParallelOut",
                        ScheduledNodeKind::ControlOrScalar { .. } => "ControlOrScalar",
                        ScheduledNodeKind::Contract { .. } => "Contract",
                        _ => "Other",
                    })
                    .collect();
                format!(
                    "grid={:?} block={:?} split={:?} kinds={:?}",
                    k.grid(),
                    k.block(),
                    k.split_reduce(),
                    kinds
                )
            })
            .collect();
        let partial = kernels
            .iter()
            .find(|k| {
                k.split_reduce()
                    .is_some_and(|s| s.role == crate::SplitReduceRole::Partial)
            })
            .unwrap_or_else(|| {
                panic!(
                    "expected 2-stage SplitReduceRole::Partial kernel for O=1, V=128000; got: {summary:#?}"
                )
            });
        let merge = kernels
            .iter()
            .find(|k| {
                k.split_reduce()
                    .is_some_and(|s| s.role == crate::SplitReduceRole::Merge)
            })
            .expect("expected 2-stage SplitReduceRole::Merge kernel for O=1, V=128000");
        let p = partial.split_reduce().unwrap().partitions;
        assert!(p >= 64, "expected multi-CTA partition count >= 64, got {p}");
        assert_eq!(
            *partial.grid(),
            DispatchGrid::Direct([
                SymExpr::Const(i64::from(p)),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            "Stage 1 partial reduce must dispatch [P, O, 1] CTAs"
        );
        assert_eq!(
            *merge.grid(),
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            "Stage 2 merge must dispatch [O, 1, 1] CTAs"
        );
        assert_eq!(
            kernels.len(),
            2,
            "dead write-only `kept` loop must be eliminated leaving only [Partial, Merge], got {} kernels",
            kernels.len()
        );
    }

    #[test]
    fn split_reduce_rejects_f32_product_and_preamble_feeds_reduce_and_clamps_small_block_x() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let compile_src = |name: &str, src: &str, max_threads: u32| {
            let checked = check_source(SourceSet::new(vec![SourceFile {
                path: format!("{name}.seismic"),
                text: src.into(),
            }]))
            .expect("check");
            let entry = checked
                .entry(
                    checked.entry_named(name).expect("entry"),
                    &ElementBindings::new(),
                )
                .expect("instantiate");
            let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);
            let caps = TargetCapabilities {
                backend: BackendTarget::Metal {
                    gpu_family: 9,
                    has_simdgroup_matrix: false,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                batch_m: 1,
            };
            let target = TargetContext {
                name: "metal-test".into(),
                max_threads_per_cta: max_threads,
                max_ctas_per_sm: 32,
                max_smem_bytes_per_cta: 32 * 1024,
                max_smem_bytes_per_sm: 32 * 1024,
                max_regs_per_thread: 256,
                max_regs_per_sm: 65536,
                reg_alloc_granularity: 8,
                supported_subgroup_sizes: [32, 32],
                supported_mmas: vec![],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            };
            let opts = ScheduleProgramOptions::for_tests();
            crate::schedule_program_with_options(&prog, &target, caps, &opts).expect("schedule")
        };

        // 1. F32 product (`*`) is NOT supported by `cta_coop.rs` -> must NOT emit SplitReduceSpec.
        {
            use seismic_lang::reference_math::ReferenceScalar;
            use seismic_lang::registry::dense;
            use seismic_loop_ir::{
                Block, ControlScopeId, LoopProgram, PhysicalView, RegionParam, RegionValue, Stmt,
                StmtId, StorageAccess, StorageId, TensorDecl, TensorId, TensorRole, ValId,
                WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
            };
            let k_ax = AxisId(0);
            let carry_vid = ValId(0);
            let load_vid = ValId(1);
            let prod_prog = LoopProgram {
                source_hash: 0x131f,
                params: vec![
                    RegionParam::Tensor(TensorId(0)),
                    RegionParam::Tensor(TensorId(1)),
                ],
                tensors: vec![
                    TensorDecl {
                        id: TensorId(0),
                        role: TensorRole::Input,
                        view: PhysicalView {
                            storage: StorageId(0),
                            repr: dense(DType::F32),
                            decoded_dtype: DType::F32,
                            extents: vec![SymExpr::Const(8192)],
                            strides: vec![SymExpr::Const(1)],
                            byte_offset: SymExpr::Const(0),
                            access: StorageAccess::DeviceRead,
                            generation: 0,
                            slab: None,
                        },
                    },
                    TensorDecl {
                        id: TensorId(1),
                        role: TensorRole::Output,
                        view: PhysicalView {
                            storage: StorageId(1),
                            repr: dense(DType::F32),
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
                    stmts: vec![
                        (
                            StmtId(0),
                            Stmt::For {
                                domain: WorkDomainId(1),
                                axis: k_ax,
                                start: SymExpr::Const(0),
                                end: SymExpr::Const(8192),
                                step: SymExpr::Const(1),
                                parallel: false,
                                carries: vec![(
                                    carry_vid,
                                    DType::F32,
                                    PureExpr::Const(ReferenceScalar::F32(1.0_f32.to_bits())),
                                    PureExpr::Binary {
                                        op: seismic_loop_ir::PureBinaryOp::Mul,
                                        lhs: Box::new(PureExpr::Val(carry_vid)),
                                        rhs: Box::new(PureExpr::Val(load_vid)),
                                        dtype: DType::F32,
                                    },
                                )],
                                body: Block {
                                    scope: ControlScopeId(1),
                                    domain: WorkDomainId(1),
                                    params: vec![],
                                    stmts: vec![(
                                        StmtId(1),
                                        Stmt::Load {
                                            scope: ControlScopeId(1),
                                            dst: load_vid,
                                            tensor: TensorId(0),
                                            indices: vec![PureExpr::Axis(k_ax)],
                                            dtype: DType::F32,
                                            component: None,
                                        },
                                    )],
                                    yields: vec![],
                                    local_scratches: vec![],
                                },
                            },
                        ),
                        (
                            StmtId(2),
                            Stmt::Store {
                                scope: ControlScopeId(0),
                                tensor: TensorId(1),
                                indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                value: PureExpr::Val(carry_vid),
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
                ],
                admit: AdmitContract::Standard,
            };
            let caps = TargetCapabilities {
                backend: BackendTarget::Metal {
                    gpu_family: 9,
                    has_simdgroup_matrix: false,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                batch_m: 1,
            };
            let target = TargetContext {
                name: "metal-test".into(),
                max_threads_per_cta: 256,
                max_ctas_per_sm: 32,
                max_smem_bytes_per_cta: 32 * 1024,
                max_smem_bytes_per_sm: 32 * 1024,
                max_regs_per_thread: 256,
                max_regs_per_sm: 65536,
                reg_alloc_granularity: 8,
                supported_subgroup_sizes: [32, 32],
                supported_mmas: vec![],
                supports_in_dispatch_host_poll: true,
                supports_shared_u16: true,
                max_grid_dim: None,
            };
            let prod_art = crate::schedule_program_with_options(
                &prod_prog,
                &target,
                caps,
                &ScheduleProgramOptions::for_tests(),
            )
            .expect("schedule F32 product");
            let prod_has_split = prod_art.step_graph().nodes().iter().any(|n| {
                matches!(n, crate::StepNode::Kernel(k) if k.split_reduce().is_some())
            });
            assert!(
                !prod_has_split,
                "mu6xww #2: F32 product reduction must NOT emit SplitReduceSpec rejected by cta_coop"
            );
        }

        // 2. Preamble defines SSA scalar `scale` consumed inside the reduction -> must NOT split.
        let preamble_src = r#"
fn wide_preamble_feeds_reduce(x: tensor[1, 8192] f32, s: tensor[1] f32, out: &mut tensor[1] f32):
    let scale = s[0] + 1.0
    for row in 0..1:
        let mut acc = 0.0
        for k in 0..8192:
            acc = acc + x[row, k] * scale
        out[row] = acc
"#;
        let preamble_art = compile_src("wide_preamble_feeds_reduce", preamble_src, 256);
        for n in preamble_art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = n {
                if let Some(sr) = k.split_reduce() {
                    if sr.role == crate::SplitReduceRole::Partial {
                        // If split was chosen, Stage 1 must not reference any val defined only in Stage 2.
                        let stage1_nodes = &k.graph().nodes;
                        assert_eq!(stage1_nodes.len(), 1);
                    }
                }
            }
        }

        // 3. `block_x < 64` (e.g. `max_threads_per_block = 32`): must NEVER panic in `.clamp(64, 32)`.
        let small_bx_src = r#"
fn wide_sum_small_bx(x: tensor[1, 8192] f32, out: &mut tensor[1] f32):
    for row in 0..1:
        let mut acc = 0.0
        for k in 0..8192:
            acc = acc + x[row, k]
        out[row] = acc
"#;
        let small_art = compile_src("wide_sum_small_bx", small_bx_src, 32);
        for n in small_art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = n {
                if let Some(sr) = k.split_reduce() {
                    assert!(
                        sr.partitions >= 2 && sr.partitions <= k.block()[0],
                        "mgxxdf #2: partitions {} must be legally clamped within 1..=block_x ({})",
                        sr.partitions,
                        k.block()[0]
                    );
                }
            }
        }
    }

    #[test]
    fn wide_partitioned_reduce_does_not_fuse_with_adjacent_looped_stages_on_metal() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        // Two adjacent wide single-row vocab reductions (K = 65536) followed by a
        // looped elementwise pass over the same 65536-wide row: mirrors Metal decode
        // readout (`readout_refine_rows` / `readout_exact_rows` / `readout_top_rows`).
        // Neither wide reduction may fuse with the other reduction or with the looped
        // elementwise stage into a `[1, 1, 1]` single-CTA launch; both must split into
        // 2-stage multi-CTA (`Partial` + `Merge`) launches.
        let src = r#"
fn readout_wide_adjacent(
    logits: &tensor[1, 65536] f32,
    out_max: &mut tensor[1] f32,
    out_sum: &mut tensor[1] f32,
    out_probs: &mut tensor[1, 65536] f32,
):
    for row in 0..1:
        let mut m = -1.0e30
        for k in 0..65536:
            m = max(m, logits[row, k])
        out_max[row] = m
        let mut s = 0.0
        for k in 0..65536:
            s = s + exp(logits[row, k] - out_max[row])
        out_sum[row] = s
        for k in 0..65536:
            out_probs[row, k] = exp(logits[row, k] - out_max[row]) / out_sum[row]
"#;
        let checked = check_source(SourceSet::new(vec![SourceFile {
            path: "readout_wide_adjacent.seismic".into(),
            text: src.into(),
        }]))
        .expect("check readout_wide_adjacent");
        let entry = checked
            .entry(
                checked.entry_named("readout_wide_adjacent").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("instantiate readout_wide_adjacent");
        let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);

        let metal_target = TargetContext {
            name: "metal-m5-pro".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32 * 1024,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let metal_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: false,
                has_nax_int8: false,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let mut opts = ScheduleProgramOptions::for_tests();
        opts.physics = crate::TargetPhysics {
            num_sms: 20,
            l2_bytes: 24 * 1024 * 1024,
            stream_bw_gb_s: 273.0,
            vec_fp32_tflops: 8.04,
            tc_tflops: 16.0,
            tc_fma_ops_per_clk: 256.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 1.4,
            launch_overhead_us: 1.2,
            has_pdl: false,
            dynamic_caching_union_tax: true,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 180.0,
            l2_bw_gb_s: 900.0,
            max_warps_per_sm: 32,
            max_load_vector_bytes: 16,
        };

        let art = crate::schedule_program_with_options(&prog, &metal_target, metal_caps, &opts)
            .expect("schedule readout_wide_adjacent on Metal");
        let kernels: Vec<&crate::ScheduledKernel> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();

        let partial_count = kernels
            .iter()
            .filter(|k| {
                k.split_reduce()
                    .is_some_and(|s| s.role == crate::SplitReduceRole::Partial)
            })
            .count();
        let merge_count = kernels
            .iter()
            .filter(|k| {
                k.split_reduce()
                    .is_some_and(|s| s.role == crate::SplitReduceRole::Merge)
            })
            .count();
        assert_eq!(
            partial_count, 2,
            "both adjacent 65536-wide single-row reductions must emit SplitReduceRole::Partial; kernels={:#?}",
            kernels
                .iter()
                .map(|k| (k.grid().clone(), k.block(), k.split_reduce().cloned(), k.graph().nodes.len()))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            merge_count, 2,
            "both adjacent 65536-wide single-row reductions must emit SplitReduceRole::Merge"
        );
        // No unsplit `[1, 1, 1]` single-CTA `PartitionedReduce` launch may remain.
        for k in &kernels {
            let has_reduce = k
                .graph()
                .nodes
                .iter()
                .any(|n| matches!(n.kind, ScheduledNodeKind::PartitionedReduce { .. }));
            if has_reduce {
                assert!(
                    k.split_reduce().is_some(),
                    "wide PartitionedReduce must not be fused into an unsplit single-CTA launch: grid={:?}",
                    k.grid()
                );
            }
        }
    }

    #[test]
    fn wide_partitioned_reduce_never_splits_when_outer_ctas_saturate_sms_and_splits_single_row() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let metal_target = TargetContext {
            name: "metal-m5-pro".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32 * 1024,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let metal_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: false,
                has_nax_int8: false,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let mut opts = ScheduleProgramOptions::for_tests();
        opts.physics = crate::TargetPhysics {
            num_sms: 20,
            l2_bytes: 24 * 1024 * 1024,
            stream_bw_gb_s: 273.0,
            vec_fp32_tflops: 8.04,
            tc_tflops: 16.0,
            tc_fma_ops_per_clk: 256.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 1.4,
            launch_overhead_us: 1.2,
            has_pdl: false,
            dynamic_caching_union_tax: true,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 180.0,
            l2_bw_gb_s: 900.0,
            max_warps_per_sm: 32,
            max_load_vector_bytes: 16,
        };

        // 1. `outer_ctas = 128000` already saturates all 20 SMs -> must NEVER split.
        let src_saturated = r#"
fn reduce_saturated_128k(
    x: &tensor[128000, 2048] f32,
    out: &mut tensor[128000] f32,
):
    parallel for row in 0..128000:
        let mut s = 0.0
        for k in 0..2048:
            s = s + x[row, k]
        out[row] = s
"#;
        let checked_sat = check_source(SourceSet::new(vec![SourceFile {
            path: "reduce_saturated_128k.seismic".into(),
            text: src_saturated.into(),
        }]))
        .expect("check reduce_saturated_128k");
        let entry_sat = checked_sat
            .entry(
                checked_sat.entry_named("reduce_saturated_128k").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("instantiate");
        let prog_sat = seismic_loop_ir::lift_entry(&entry_sat, AdmitContract::Standard);
        let art_sat = crate::schedule_program_with_options(&prog_sat, &metal_target, metal_caps, &opts)
            .expect("schedule saturated 128k reduce");
        for node in &art_sat.step_graph.nodes {
            if let crate::StepNode::Kernel(k) = node {
                assert!(
                    k.split_reduce().is_none(),
                    "outer_ctas=128000 already saturates 20 SMs and must NEVER emit SplitReduceSpec: grid={:?}",
                    k.grid()
                );
            }
        }

        // 2. `outer_ctas = 1, K = 65536` single-row reduction -> MUST split cleanly.
        let src_single = r#"
fn reduce_single_row_65536(
    x: &tensor[1, 65536] f32,
    out: &mut tensor[1] f32,
):
    parallel for row in 0..1:
        let mut m = -1.0e30
        for k in 0..65536:
            m = max(m, x[row, k])
        out[row] = m
"#;
        let checked_one = check_source(SourceSet::new(vec![SourceFile {
            path: "reduce_single_row_65536.seismic".into(),
            text: src_single.into(),
        }]))
        .expect("check reduce_single_row_65536");
        let entry_one = checked_one
            .entry(
                checked_one.entry_named("reduce_single_row_65536").expect("entry"),
                &ElementBindings::new(),
            )
            .expect("instantiate");
        let prog_one = seismic_loop_ir::lift_entry(&entry_one, AdmitContract::Standard);
        let art_one = crate::schedule_program_with_options(&prog_one, &metal_target, metal_caps, &opts)
            .expect("schedule single-row 65536 reduce");
        let has_partial = art_one.step_graph.nodes.iter().any(|n| {
            matches!(
                n,
                crate::StepNode::Kernel(k)
                    if k.split_reduce().is_some_and(|s| s.role == crate::SplitReduceRole::Partial)
            )
        });
        assert!(
            has_partial,
            "outer_ctas=1, K=65536 single-row reduction must emit SplitReduceRole::Partial"
        );
    }

    #[test]
    fn vulkan_rdna3_wave_saturated_block_x_is_multiple_of_64() {
        let rdna3 = TargetContext {
            name: "vulkan-rdna3".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65536,
            max_smem_bytes_per_sm: 65536,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let vk_caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let phys = crate::TargetPhysics::reference_for_tests();
        for cta_count in [None, Some(1), Some(64), Some(100_000)] {
            let bx = solve_wave_saturated_block_x(&rdna3, &phys, vk_caps, cta_count);
            assert!(
                bx >= 64 && bx % 64 == 0,
                "Vulkan RDNA3 solve_wave_saturated_block_x({cta_count:?}) = {bx} must be >= 64 and divisible by 64"
            );
        }
    }

    #[test]
    fn wide_partitioned_reduce_never_splits_symbolic_vocab_outer_axis() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;

        let metal_target = TargetContext {
            name: "metal-m5-pro".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32_768,
            max_smem_bytes_per_sm: 65_536,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let metal_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let opts = ScheduleProgramOptions::for_tests();
        for (name, k_val) in [("readout_sym_v_k2048", 2048u32), ("readout_sym_v_k65536", 65536u32)] {
            let src = format!(
                r#"
fn {name}[O, V](batch: &tensor[O] f32, x: &tensor[V, {k_val}] f32, out: &mut tensor[O] f32, vocab_out: &mut tensor[V] f32):
    parallel for row in 0..O:
        out[row] = batch[row]
    parallel for v in 0..V:
        let mut s = f32(0.0)
        for k in 0..{k_val}:
            s = s + x[v, k]
        vocab_out[v] = s
"#
            );
            let checked = check_source(SourceSet::new(vec![
                SourceFile {
                    path: format!("{name}.seismic"),
                    text: src,
                },
            ]))
            .expect("check symbolic V reduce");
            let entry = checked
                .entry(checked.entry_named(name).expect("entry"), &ElementBindings::new())
                .expect("instantiate");
            let prog = seismic_loop_ir::lift_entry(&entry, AdmitContract::Standard);
            let art = crate::schedule_program_with_options(&prog, &metal_target, metal_caps, &opts)
                .expect("schedule symbolic V reduce");
            for node in &art.step_graph.nodes {
                let crate::StepNode::Kernel(k) = node else {
                    continue;
                };
                assert!(
                    k.split_reduce().is_none(),
                    "{name}: unbounded symbolic outer V must NEVER emit SplitReduce, got {:?} with grid {:?}",
                    k.split_reduce(),
                    k.grid()
                );
                assert!(
                    !matches!(
                        k.grid(),
                        DispatchGrid::Direct([SymExpr::Const(p), y, SymExpr::Const(1)])
                            if *p > 1 && *y != SymExpr::Const(1)
                    ),
                    "{name}: must NEVER emit [P, V, 1] split grid, got {:?}",
                    k.grid()
                );
            }
        }
    }

    /// Wave 2B Deliverable 1B: `Q(2048) + K(512) + V(512)` with shared input `x`
    /// and differing `N_i` extents must horizontally merge into 1 single launch
    /// with `grid.x = sum_i ceil(N_i / tile_n)`.
    #[test]
    fn segmented_horizontal_qkv_fuses_unequal_n_into_single_launch() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "segmented_qkv.seismic".into(),
            text: r#"
fn qkv_project(
    x: &tensor[1, 1024] A,
    wq: &tensor[2048, 1024] W,
    wk: &tensor[512, 1024] W,
    wv: &tensor[512, 1024] W,
    q: &mut tensor[1, 2048] f32,
    k: &mut tensor[1, 512] f32,
    v: &mut tensor[1, 512] f32,
):
    linear(x, wq, q)
    linear(x, wk, k)
    linear(x, wv, v)
"#
            .to_string(),
        });
        let module = check_source(sources).expect("check segmented_qkv");
        let entry_info = module
            .entries()
            .iter()
            .find(|e| e.name == "qkv_project")
            .expect("qkv_project entry");
        let bindings = ElementBindings::new()
            .bind("A", dense(DType::F16))
            .bind("W", representation("q8g32s@rows32").expect("q8g32s@rows32"));
        let entry = module
            .entry(entry_info.id, &bindings)
            .expect("instantiate qkv_project");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let target = TargetContext {
            name: "rtx5090-seg".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([i32::MAX as u32, 65535, 65535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_bf16: true,
                has_nvfp4_mma: true,
                has_dp4a: true,
            },
            batch_m: 1,
        };
        let opts = ScheduleProgramOptions::for_tests();
        let art = crate::schedule_program_with_options(&prog, &target, caps, &opts)
            .expect("schedule qkv_project");
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            kernels.len(),
            1,
            "Q(2048) + K(512) + V(512) must fuse into 1 single segmented launch, got {} launches: {:?}",
            kernels.len(),
            kernels
                .iter()
                .map(|k| (
                    k.grid().clone(),
                    k.graph()
                        .nodes
                        .iter()
                        .map(|n| match &n.kind {
                            ScheduledNodeKind::Contract { stmts, tile_k, .. } => {
                                format!("Contract(stmts={}, tk={}, outs={})", stmts.len(), tile_k, n.outputs.len())
                            }
                            ScheduledNodeKind::ExactOrderedParallelOut { stmts, parallel_output_axes } => {
                                format!("Eopo(stmts={}, axes={:?})", stmts.len(), parallel_output_axes)
                            }
                            other => format!("{other:?}"),
                        })
                        .collect::<Vec<_>>()
                ))
                .collect::<Vec<_>>()
        );
        let k0 = kernels[0];
        let mrw = k0
            .multi_row_warp_mapping()
            .expect("segmented QKV must attach MultiRowWarpMapping");
        let expected_ctas = 2048u32.div_ceil(mrw.tile_n)
            + 512u32.div_ceil(mrw.tile_n)
            + 512u32.div_ceil(mrw.tile_n);
        assert_eq!(
            k0.grid(),
            &DispatchGrid::Direct([
                SymExpr::Const(i64::from(expected_ctas)),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            "segmented QKV grid.x must equal sum_i ceil(N_i / tile_n)"
        );
        assert_eq!(
            mrw.logical_n.simplify(),
            SymExpr::Const(i64::from(expected_ctas * mrw.tile_n)),
            "segmented QKV logical_n must simplify to sum_i padded N_i"
        );
    }

    /// Wave 2B Deliverable 2: on RTX 5090 (170 SMs), decode `N = 2560, K = 9216`
    /// launches only 160 CTAs (< 170 SMs, below Little's Law floor) and must select
    /// `split_k >= 2`, while saturated `N = 9216` (576 CTAs) must keep `split_k = 1`.
    #[test]
    fn rtx5090_decode_split_k_selects_underfilled_n2560_and_skips_saturated_n9216() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let rtx5090_target = TargetContext {
            name: "rtx5090".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([i32::MAX as u32, 65535, 65535]),
        };
        let rtx5090_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_bf16: true,
                has_nvfp4_mma: true,
                has_dp4a: true,
            },
            batch_m: 1,
        };
        let rtx5090_opts = ScheduleProgramOptions::for_physics(crate::TargetPhysics {
            num_sms: 170,
            l2_bytes: 96 * 1024 * 1024,
            stream_bw_gb_s: 1600.0,
            vec_fp32_tflops: 104.8,
            tc_tflops: 209.5,
            tc_fma_ops_per_clk: 512.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 2.4,
            launch_overhead_us: 1.5,
            has_pdl: true,
            dynamic_caching_union_tax: false,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 350.0,
            l2_bw_gb_s: 5000.0,
            max_warps_per_sm: 48,
            max_load_vector_bytes: 16,
        });

        let schedule_gemv = |n: u32, k: u32| {
            let mut sources = seismic_std::sources();
            sources.push(SourceFile {
                path: format!("rtx5090_gemv_{n}x{k}.seismic"),
                text: format!(
                    r#"
fn gemv_{n}x{k}(
    x: &tensor[1, {k}] A,
    w: &tensor[{n}, {k}] W,
    y: &mut tensor[1, {n}] f32,
):
    linear(x, w, y)
"#
                ),
            });
            let module = check_source(sources).expect("check rtx5090 gemv");
            let entry_info = module
                .entries()
                .iter()
                .find(|e| e.name == format!("gemv_{n}x{k}"))
                .expect("gemv entry");
            let bindings = ElementBindings::new()
                .bind("A", dense(DType::F16))
                .bind("W", representation("q4k@rows32").expect("q4k@rows32"));
            let entry = module
                .entry(entry_info.id, &bindings)
                .expect("instantiate gemv");
            let prog = lift_entry(&entry, AdmitContract::Standard);
            crate::schedule_program_with_options(&prog, &rtx5090_target, rtx5090_caps, &rtx5090_opts)
                .expect("schedule gemv")
        };

        // 1. Underfilled N = 2560, K = 9216 on 170-SM RTX 5090 -> split_k >= 2.
        let art_2560 = schedule_gemv(2560, 9216);
        let kernels_2560: Vec<_> = art_2560
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            kernels_2560.len(),
            2,
            "RTX 5090 N=2560, K=9216 must emit 2-stage Decode Split-K (Partial + Merge), got {}",
            kernels_2560.len()
        );
        let partial = kernels_2560[0];
        let merge = kernels_2560[1];
        let p_spec = partial
            .split_reduce()
            .expect("Partial kernel must carry SplitReduceSpec");
        let m_spec = merge
            .split_reduce()
            .expect("Merge kernel must carry SplitReduceSpec");
        assert_eq!(p_spec.role, crate::SplitReduceRole::Partial);
        assert_eq!(m_spec.role, crate::SplitReduceRole::Merge);
        assert!(
            p_spec.partitions >= 2,
            "RTX 5090 N=2560, K=9216 must select split_k >= 2, got {}",
            p_spec.partitions
        );
        assert!(
            matches!(
                partial.grid(),
                DispatchGrid::Direct([_, _, SymExpr::Const(z)]) if *z == i64::from(p_spec.partitions)
            ),
            "Partial kernel grid.z must equal split_k={}, got {:?}",
            p_spec.partitions,
            partial.grid()
        );

        // 2. Saturated N = 9216, K = 2560 on 170-SM RTX 5090 -> split_k = 1 (single launch).
        let art_9216 = schedule_gemv(9216, 2560);
        let kernels_9216: Vec<_> = art_9216
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            kernels_9216.len(),
            1,
            "RTX 5090 saturated N=9216 must keep split_k = 1 (single launch), got {}",
            kernels_9216.len()
        );
        assert!(
            kernels_9216[0].split_reduce().is_none(),
            "RTX 5090 saturated N=9216 must NOT attach SplitReduceSpec"
        );
    }

    /// Wave 3C (`mftd6b #5`): on Zen 4 AVX-512 VNNI (`subgroup = 16`, 32 ZMM regs),
    /// one broadcast prequantized `Q8_1` activation sub-block (`36B = 32*i8 + f32`) serves
    /// `subgroup * rows_per_lane` (`16 * rows_per_lane`) output rows.
    /// - `Q4_K@rows8` (`b_w = 18B`), `batch_m = 145`:
    ///   `rpl = 1, tile_m = 8` (`18/8 + 36/16 = 4.50`) strictly beats
    ///   `rpl = 2, tile_m = 4` (`18/4 + 36/32 = 5.625`), so `tile_n = 16, tile_m = 8`.
    /// - `Q4_K@rows8`, `batch_m = 4`:
    ///   `rpl = 2, tile_m = 4` (`18/4 + 36/32 = 5.625`) strictly beats
    ///   `rpl = 1, tile_m = 4` (`18/4 + 36/16 = 6.75`), so `tile_n = 32, tile_m = 4`.
    /// - `M = 1` decode stays `rows_per_lane = 1` (`tile_n = 16`, `tile_m = 1`).
    #[test]
    fn zen4_avx512_vnni_prefill_selects_rows_per_lane_2_within_zmm_budget() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "zen4_vnni_prefill.seismic".into(),
            text: r#"
fn zen4_proj[M](
    x: &tensor[M, 4096] A,
    w: &tensor[4096, 4096] W,
    y: &mut tensor[M, 4096] f32,
):
    linear(x, w, y)
"#
            .to_string(),
        });
        let module = check_source(sources).expect("check zen4_vnni_prefill");
        let entry_info = module
            .entries()
            .iter()
            .find(|e| e.name == "zen4_proj")
            .expect("zen4_proj entry");
        let bindings = ElementBindings::new()
            .bind("A", dense(DType::F32))
            .bind("W", representation("q4k@rows8").expect("q4k@rows8"));
        let entry = module
            .entry(entry_info.id, &bindings)
            .expect("instantiate zen4_proj");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let zen4_target = TargetContext {
            name: "cpu-zen4-avx512".to_string(),
            max_threads_per_cta: 16,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 16_384,
            reg_alloc_granularity: 1,
            supported_subgroup_sizes: [16, 16],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let zen4_backend = BackendTarget::Cpu {
            has_avx512_vnni: true,
            has_neon_sdot: false,
            has_sme2: false,
        };
        let opts = ScheduleProgramOptions::for_tests();

        // Prefill (M = 145): exact `b_w / tile_m + b_x_prequant / (subgroup * rpl)` keeps
        // rows_per_lane = 1 (tile_n = 16, tile_m = 8: 4.50 < 5.625).
        let art_prefill = crate::schedule_program_with_options(
            &prog,
            &zen4_target,
            TargetCapabilities {
                backend: zen4_backend,
                batch_m: 145,
            },
            &opts,
        )
        .expect("schedule zen4 prefill");
        let prefill_mrw = art_prefill
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k) => k.multi_row_warp_mapping().cloned(),
                _ => None,
            })
            .expect("zen4 prefill must attach MultiRowWarpMapping");
        assert_eq!(
            prefill_mrw.tile_n, 16,
            "Zen 4 AVX-512 VNNI M=145 prefill must keep rows_per_lane=1 (tile_n=16, tile_m=8), got {prefill_mrw:?}"
        );
        assert_eq!(
            prefill_mrw.tile_m, 8,
            "Zen 4 AVX-512 VNNI M=145 prefill must keep tile_m=8, got {prefill_mrw:?}"
        );

        // Small prefill (M = 4): both rpl=1 and rpl=2 yield tile_m=4, so rpl=2 wins
        // strictly on activation broadcast reuse (5.625 < 6.75 -> tile_n = 32, tile_m = 4).
        let art_m4 = crate::schedule_program_with_options(
            &prog,
            &zen4_target,
            TargetCapabilities {
                backend: zen4_backend,
                batch_m: 4,
            },
            &opts,
        )
        .expect("schedule zen4 m=4 prefill");
        let m4_mrw = art_m4
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k) => k.multi_row_warp_mapping().cloned(),
                _ => None,
            })
            .expect("zen4 m=4 prefill must attach MultiRowWarpMapping");
        assert_eq!(
            m4_mrw.tile_n, 32,
            "Zen 4 AVX-512 VNNI M=4 prefill must select rows_per_lane=2 (tile_n=32, tile_m=4), got {m4_mrw:?}"
        );
        assert_eq!(m4_mrw.tile_m, 4);

        // Decode (M = 1): rows_per_lane = 1 -> tile_n = 16, tile_m = 1.
        let art_decode = crate::schedule_program_with_options(
            &prog,
            &zen4_target,
            TargetCapabilities {
                backend: zen4_backend,
                batch_m: 1,
            },
            &opts,
        )
        .expect("schedule zen4 decode");
        let decode_mrw = art_decode
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                crate::StepNode::Kernel(k) => k.multi_row_warp_mapping().cloned(),
                _ => None,
            })
            .expect("zen4 decode must attach MultiRowWarpMapping");
        assert_eq!(decode_mrw.tile_n, 16);
        assert_eq!(decode_mrw.tile_m, 1);
    }

    /// Wave 3C (`mftd6b #2` + `v710-sc` `attention_project` M=1):
    /// 1. Unequal-`N` siblings where one sibling has narrow `N = 1` vs `N = 8` must
    ///    decline segmented horizontal merging (since `N = 1` is MRW-ineligible) so
    ///    neither sibling can ever lower unguarded on a concatenated grid.
    /// 2. `attention_project`-style `Q + K + V` with a non-trivial epilogue (`2.0 * acc`)
    ///    must NOT admit the non-absorbable epilogue onto an unguarded segmented merge.
    #[test]
    fn wave3c_segmented_horizontal_declines_narrow_n1_sibling_and_non_trivial_epilogue() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let target = test_cuda_target();
        let caps = test_cuda_caps();
        let opts = ScheduleProgramOptions::for_tests();

        // 1. N = 1 + N = 8 unequal-N siblings -> must decline segmented merge (2 kernels).
        {
            let mut sources = seismic_std::sources();
            sources.push(SourceFile {
                path: "seg_n1_n8.seismic".into(),
                text: r#"
fn seg_n1_n8(
    x: &tensor[1, 64] f32,
    w1: &tensor[1, 64] f32,
    w8: &tensor[8, 64] f32,
    y1: &mut tensor[1, 1] f32,
    y8: &mut tensor[1, 8] f32,
):
    linear(x, w1, y1)
    linear(x, w8, y8)
"#
                .to_string(),
            });
            let module = check_source(sources).expect("check seg_n1_n8");
            let entry_info = module
                .entries()
                .iter()
                .find(|e| e.name == "seg_n1_n8")
                .expect("seg_n1_n8 entry");
            let entry = module
                .entry(entry_info.id, &ElementBindings::new())
                .expect("instantiate seg_n1_n8");
            let prog = lift_entry(&entry, AdmitContract::Standard);
            let art = crate::schedule_program_with_options(&prog, &target, caps, &opts)
                .expect("schedule seg_n1_n8");
            let kernels: Vec<_> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    crate::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            assert_eq!(
                kernels.len(),
                2,
                "N=1 + N=8 unequal-N siblings must decline segmented merge and emit 2 separate kernels, got {}",
                kernels.len()
            );
            for k in &kernels {
                let contract_nodes = k
                    .graph()
                    .nodes
                    .iter()
                    .filter(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
                    .count();
                assert_eq!(contract_nodes, 1);
            }
        }

        // 2. attention_project-style Q(2048) + K(512) + V(512) with a non-trivial
        //    `2.0 * acc` epilogue on Q: Q must NOT be merged into an unguarded segmented
        //    launch; any segmented launch must contain ONLY Contract/scalar nodes (zero
        //    unabsorbed ExactOrderedParallelOut epilogues).
        {
            let mut sources = seismic_std::sources();
            sources.push(SourceFile {
                path: "seg_non_trivial_epilogue.seismic".into(),
                text: r#"
fn seg_qkv_scaled(
    x: &tensor[1, 64] A,
    wq: &tensor[2048, 64] A,
    wk: &tensor[512, 64] A,
    wv: &tensor[512, 64] A,
    yq: &mut tensor[1, 2048] f32,
    yk: &mut tensor[1, 512] f32,
    yv: &mut tensor[1, 512] f32,
):
    let mut q_sum = tensor[1, 2048] f32
    linear(x, wq, q_sum)
    parallel for r in 0..1:
        parallel for c in 0..2048:
            yq[r, c] = 2.0 * q_sum[r, c]
    linear(x, wk, yk)
    linear(x, wv, yv)
"#
                .to_string(),
            });
            let module = check_source(sources).expect("check seg_qkv_scaled");
            let entry_info = module
                .entries()
                .iter()
                .find(|e| e.name == "seg_qkv_scaled")
                .expect("seg_qkv_scaled entry");
            let bindings = ElementBindings::new().bind("A", dense(DType::F32));
            let entry = module
                .entry(entry_info.id, &bindings)
                .expect("instantiate seg_qkv_scaled");
            let prog = lift_entry(&entry, AdmitContract::Standard);
            let art = crate::schedule_program_with_options(&prog, &target, caps, &opts)
                .expect("schedule seg_qkv_scaled");
            let kernels: Vec<_> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    crate::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            for k in &kernels {
                let is_segmented = k
                    .multi_row_warp_mapping()
                    .is_some_and(|m| matches!(m.logical_n, SymExpr::Add(..)));
                if is_segmented {
                    let has_unabsorbed_eopo = k.graph().nodes.iter().any(|n| {
                        matches!(n.kind, ScheduledNodeKind::ExactOrderedParallelOut { .. })
                    });
                    assert!(
                        !has_unabsorbed_eopo,
                        "segmented launch must never retain an unabsorbed ExactOrderedParallelOut epilogue: {:?}",
                        k.graph().nodes
                    );
                }
            }
            // Q (with `2.0 * acc`) stays separate from K + V (which have trivial stores).
            assert!(
                kernels.len() >= 2,
                "Q with non-trivial `2.0 * acc` epilogue must not merge into a segmented launch with K/V, got {} kernel(s)",
                kernels.len()
            );
        }
    }

    /// Wave 3C (`mmpw59`): Decode Split-K must price and bound partitions using the
    /// contraction loop's logical K interval (`reduce_end - reduce_start`), NOT the
    /// physical weight row width `W.extents.last()`. A 32-element logical reduction
    /// over a stored `K_phys = 9216` weight row must keep `split_k == 1`.
    #[test]
    fn wave3c_decode_split_k_uses_logical_k_interval() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_loop_ir::{lift_entry, AdmitContract};

        let rtx5090_target = TargetContext {
            name: "rtx5090-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let rtx5090_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let mut rtx5090_opts = ScheduleProgramOptions::for_tests();
        rtx5090_opts.physics = crate::TargetPhysics {
            num_sms: 170,
            l2_bytes: 96 * 1024 * 1024,
            stream_bw_gb_s: 1600.0,
            vec_fp32_tflops: 104.8,
            tc_tflops: 209.5,
            tc_fma_ops_per_clk: 512.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 2.4,
            launch_overhead_us: 1.5,
            has_pdl: true,
            dynamic_caching_union_tax: false,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 350.0,
            l2_bw_gb_s: 5000.0,
            max_warps_per_sm: 48,
            max_load_vector_bytes: 16,
        };

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "short_logical_k_split_k.seismic".into(),
            text: r#"
fn gemv_short_k_prefix(
    x: &tensor[1, 9216] A,
    w: &tensor[2560, 9216] W,
    y: &mut tensor[1, 2560] f32,
):
    parallel for m in 0..1:
        parallel for n in 0..2560:
            let mut acc = 0.0
            for k in 0..32:
                acc = acc + x[m, k] * w[n, k]
            y[m, n] = acc
"#
            .to_string(),
        });
        let module = check_source(sources).expect("check gemv_short_k_prefix");
        let entry_info = module
            .entries()
            .iter()
            .find(|e| e.name == "gemv_short_k_prefix")
            .expect("gemv_short_k_prefix entry");
        let bindings = ElementBindings::new()
            .bind("A", dense(DType::F16))
            .bind("W", representation("q4k@rows32").expect("q4k@rows32"));
        let entry = module
            .entry(entry_info.id, &bindings)
            .expect("instantiate gemv_short_k_prefix");
        let prog = lift_entry(&entry, AdmitContract::Standard);
        let art = crate::schedule_program_with_options(
            &prog,
            &rtx5090_target,
            rtx5090_caps,
            &rtx5090_opts,
        )
        .expect("schedule gemv_short_k_prefix");
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            kernels.len(),
            1,
            "K_phys=9216 with logical K_log=32 must keep split_k == 1 (single launch), got {}",
            kernels.len()
        );
        assert!(
            kernels[0].split_reduce().is_none(),
            "K_phys=9216 with logical K_log=32 must NOT attach SplitReduceSpec"
        );
    }

    /// Wave 3B (DD 111): verify that on RTX 5090 (`sm_120`, 170 SMs):
    /// 1. `readout_project_rows` (`I = 0`, `S = 248,320`, `D = 2560`, `q2g64@rows16` & `bf16`)
    ///    extracts as `ScheduledNodeKind::Contract` with `MultiRowWarpMapping` (`62,080` CTAs
    ///    saturating all 170 SMs) and fuses `WS` + `cap_logit` into the same launch (2 kernels total).
    /// 2. `draft_top_k` (`M = 1`, `V = 248,320`, `K = 64` & `K = 1`, static and dynamic)
    ///    schedules Stage 1 as 64 parallel CTAs (`grid = [64, M, 1]`) and Stage 2 as the
    ///    compact `64 * K` merge (`grid = [M, 1, 1]`).
    #[test]
    fn wave3b_mtp_head_floor_readout_contract_and_draft_top_k_split_sm120() {
        use seismic_lang::checked::SourceSet;
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_lang::source::{load, NativeAssets};
        use seismic_loop_ir::lift::try_lift_entry_with_statics;
        use seismic_loop_ir::AdmitContract;
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        let inf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let roots = [
            inf.join("seismic-std/lib"),
            inf.join("engine/kernels/kernels"),
        ];
        let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
            .expect("load corpus")
            .module;

        let rtx5090_target = TargetContext {
            name: "rtx5090-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![crate::SM120_NVFP4_MMA],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let rtx5090_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let mut rtx5090_opts = ScheduleProgramOptions::for_tests();
        rtx5090_opts.physics.num_sms = 170;
        rtx5090_opts.physics.stream_bw_gb_s = 1500.0;

        // 1. readout_project_rows (I=0 coarse q2g64@rows16 & bf16 -> Contract + MRW + fused epilogue)
        let rpr_info = module
            .entries()
            .iter()
            .find(|e| e.name == "readout_project_rows")
            .unwrap();
        for (label, ow_name) in [
            ("coarse_I0_q2g64_rows16", "q2g64@rows16"),
            ("coarse_I0_bf16", "bf16"),
        ] {
            let ow = if ow_name == "bf16" {
                dense(DType::BF16)
            } else {
                representation(ow_name).expect(ow_name)
            };
            let bindings = ElementBindings::new()
                .bind("A", dense(DType::BF16))
                .bind("OW", ow);
            let entry = module.entry(rpr_info.id, &bindings).expect("inst rpr");
            let mut statics = BTreeMap::new();
            statics.insert("V".to_string(), 248_320u64);
            statics.insert("D".to_string(), 2560u64);
            statics.insert("S".to_string(), 248_320u64);
            statics.insert("I".to_string(), 0u64);
            statics.insert("WS".to_string(), 0u64);
            let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
                .expect("lift rpr");
            let art =
                crate::schedule_program_with_options(&prog, &rtx5090_target, rtx5090_caps, &rtx5090_opts)
                    .expect("schedule rpr");
            let ks: Vec<_> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    crate::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            assert_eq!(
                ks.len(),
                2,
                "readout_project_rows [{label}] must stay 2 launches (staging + fused Contract epilogue), got {}",
                ks.len()
            );
            let k1 = ks[1];
            assert!(
                k1.graph()
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. })),
                "readout_project_rows [{label}] k1 must extract as Contract"
            );
            let mrw = k1
                .multi_row_warp_mapping()
                .unwrap_or_else(|| panic!("readout_project_rows [{label}] k1 must attach MultiRowWarpMapping"));
            assert_eq!(
                k1.block(),
                [128, 1, 1],
                "readout_project_rows [{label}] k1 must select 4-warp CTA (128 threads), got {:?}",
                k1.block()
            );
            assert_eq!(
                mrw.tile_n, 16,
                "readout_project_rows [{label}] k1 must select tile_n=16 (4 warps x 4 rows/warp), got {}",
                mrw.tile_n
            );
            assert!(
                matches!(k1.grid(), DispatchGrid::Direct([SymExpr::Const(15_520), _, SymExpr::Const(1)])),
                "readout_project_rows [{label}] k1 must launch 15,520 4-warp CTAs (not 62,080 1-warp CTAs), got {:?}",
                k1.grid()
            );
        }

        // 2. draft_top_k (M=1, V=248320, K=64 & K=1, plus dynamic -> 64-CTA Stage 1 + Stage 2 merge)
        let dtk_info = module
            .entries()
            .iter()
            .find(|e| e.name == "draft_top_k")
            .unwrap();
        let dtk_entry = module
            .entry(dtk_info.id, &ElementBindings::new())
            .expect("inst dtk");
        for (label, k_val, static_all) in [
            ("static_K64", 64u64, true),
            ("static_K1", 1u64, true),
            ("dynamic", 64u64, false),
        ] {
            let mut statics = BTreeMap::new();
            if static_all {
                statics.insert("M".to_string(), 1u64);
                statics.insert("V".to_string(), 248_320u64);
                statics.insert("K".to_string(), k_val);
            }
            let prog = try_lift_entry_with_statics(&dtk_entry, AdmitContract::Standard, &statics)
                .expect("lift dtk");
            let art =
                crate::schedule_program_with_options(&prog, &rtx5090_target, rtx5090_caps, &rtx5090_opts)
                    .expect("schedule dtk");
            let ks: Vec<_> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    crate::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            assert_eq!(ks.len(), 2, "draft_top_k [{label}] must emit 2 kernels");
            assert!(
                matches!(ks[0].grid(), DispatchGrid::Direct([SymExpr::Const(64), _, SymExpr::Const(1)])),
                "draft_top_k [{label}] k0 must dispatch 64 parallel partition CTAs per row, got {:?}",
                ks[0].grid()
            );
            assert!(
                ks[0].block()[0] >= 64 && ks[1].block()[0] >= 256,
                "draft_top_k [{label}] must run CTA-cooperatively in both stages, got {:?} and {:?}",
                ks[0].block(),
                ks[1].block()
            );
        }
    }

    /// `mmwyy4`: two `M = 1` unequal-`N` sibling GEMVs that each fit `max_grid_dim[0]`
    /// separately, yet whose aggregate segmented `grid.x = ceil(N0/tile_n) + ceil(N1/tile_n)`
    /// exceeds `max_grid_dim[0]`, must decline the segmented horizontal merge cleanly during
    /// candidate admission so both feasible separate launches survive instead of failing
    /// later in `select_launch_participant_map`.
    #[test]
    fn mmwyy4_segmented_horizontal_merge_declines_when_aggregate_grid_x_exceeds_limit() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::lift_entry;

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "mmwyy4_unequal_n_siblings.seismic".into(),
            text: r#"
fn mmwyy4_siblings(
    x: &tensor[1, 64] A,
    w0: &tensor[400, 64] A,
    w1: &tensor[300, 64] A,
    y0: &mut tensor[1, 400] f32,
    y1: &mut tensor[1, 300] f32,
):
    linear(x, w0, y0)
    linear(x, w1, y1)
"#
            .to_string(),
        });
        let module = check_source(sources).expect("check mmwyy4_siblings");
        let entry_info = module
            .entries()
            .iter()
            .find(|e| e.name == "mmwyy4_siblings")
            .expect("mmwyy4_siblings entry");
        let bindings = ElementBindings::new().bind("A", dense(DType::F16));
        let entry = module
            .entry(entry_info.id, &bindings)
            .expect("instantiate mmwyy4_siblings");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let mut target = TargetContext {
            name: "vulkan-tight-x".to_string(),
            max_threads_per_cta: 256,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65_536,
            max_smem_bytes_per_sm: 65_536,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: false,
                has_bf16: true,
            },
            batch_m: 1,
        };

        // First confirm that with a generous `max_grid_dim[0]`, the two unequal-N
        // siblings DO horizontally merge into 1 segmented launch, and observe the
        // exact `tile_n` used.
        let wide_art = crate::schedule_program(&prog, &target, caps).expect("wide schedule");
        let wide_ks: Vec<_> = wide_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            wide_ks.len(),
            1,
            "with wide max_grid_dim[0], unequal-N siblings should fuse into 1 segmented launch"
        );
        let tile_n = wide_ks[0]
            .multi_row_warp_mapping()
            .expect("segmented launch must carry MultiRowWarpMapping")
            .tile_n;
        let ctas0 = 400u32.div_ceil(tile_n);
        let ctas1 = 300u32.div_ceil(tile_n);
        assert!(ctas0 < ctas0 + ctas1 && ctas1 < ctas0 + ctas1);

        // Now cap `max_grid_dim[0]` strictly between `max(ctas0, ctas1)` and `ctas0 + ctas1`:
        // each sibling fits separately, but the segmented aggregate overflows `max_grid_dim[0]`.
        let tight_cap = ctas0.max(ctas1);
        assert!(tight_cap < ctas0 + ctas1);
        target.max_grid_dim = Some([tight_cap, 65_535, 65_535]);

        let split_art = crate::schedule_program(&prog, &target, caps)
            .expect("mmwyy4: must decline overflowing segmented merge and keep 2 feasible launches");
        let split_ks: Vec<_> = split_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            split_ks.len(),
            2,
            "mmwyy4: overflowing segmented merge must decline cleanly into 2 separate launches"
        );
        for k_launch in &split_ks {
            let DispatchGrid::Direct([SymExpr::Const(gx), _, _]) = k_launch.grid() else {
                panic!("expected direct constant grid.x, got {:?}", k_launch.grid());
            };
            assert!(
                *gx <= i64::from(tight_cap),
                "each separate launch grid.x ({gx}) must fit max_grid_dim[0]={tight_cap}"
            );
        }
    }

    /// Wave 5B: on Apple M5 Pro Metal 4.0 NAX (`max_regs_per_sm = 32_768`,
    /// `max_smem_bytes_per_cta = 32_768`, `q8g32s@rows32`, `M = 550`), ranking
    /// feasible `(block_threads, TilePipelineSpec)` candidates via the unified
    /// physics scorer keeps `QuantizedInt8GroupFold` in registers
    /// (`s32_fold_in_registers == true`, `s32_stage_bytes == 0`) instead of
    /// launching a 512-thread CTA that overflows `max_regs_per_sm` and offloads
    /// the S32->F32 fold to SMEM.
    #[test]
    fn wave5b_m5_pro_nax_int8_prefill_keeps_s32_fold_in_registers() {
        use seismic_lang::checked::SourceSet;
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_lang::source::{load, NativeAssets};
        use seismic_loop_ir::lift::try_lift_entry_with_statics;
        use seismic_operand::{MmaElem, MmaSpec};
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        let inf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let roots = [
            inf.join("seismic-std/lib"),
            inf.join("engine/kernels/kernels"),
        ];
        let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
            .expect("load corpus")
            .module;

        let nax_s8 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let nax_bf16 = MmaSpec {
            m: 32,
            n: 32,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let m5_target = TargetContext {
            name: "metal-nax".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32_768,
            max_smem_bytes_per_sm: 32_768,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32_768,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![nax_s8, nax_bf16],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([u32::MAX, u32::MAX, u32::MAX]),
        };
        let m5_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 550,
        };
        let mut m5_opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
        m5_opts.physics.num_sms = 20;
        m5_opts.physics.stream_bw_gb_s = 273.0;
        m5_opts.physics.max_warps_per_sm = 32;
        m5_opts.physics.dynamic_caching_union_tax = true;

        let scp_info = module
            .entries()
            .iter()
            .find(|e| e.name == "short_conv_project")
            .expect("short_conv_project entry");
        let q8 = representation("q8g32s@rows32").expect("q8g32s@rows32");
        let bindings = ElementBindings::new()
            .bind("A", dense(DType::F16))
            .bind("NW", dense(DType::F32))
            .bind("BW", q8)
            .bind("CW", q8)
            .bind("XW", q8);
        let entry = module
            .entry(scp_info.id, &bindings)
            .expect("instantiate short_conv_project");
        let mut statics = BTreeMap::new();
        statics.insert("M".to_string(), 550u64);
        statics.insert("H".to_string(), 2048u64);
        statics.insert("CH".to_string(), 2048u64);
        let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
            .expect("lift short_conv_project");
        let art = crate::schedule_program_with_options(&prog, &m5_target, m5_caps, &m5_opts)
            .expect("schedule short_conv_project on M5 Pro");

        let mut saw_nax_s8 = false;
        for node in art.step_graph().nodes() {
            if let crate::StepNode::Kernel(k) = node {
                if let Some(tp) = k.tile_pipeline() {
                    if let crate::InlineDequantStage::QuantizedInt8GroupFold {
                        s32_fold_in_registers,
                        ..
                    } = tp.b_dequant
                    {
                        saw_nax_s8 = true;
                        assert!(
                            s32_fold_in_registers,
                            "M5 Pro q8g32s@rows32 M=550 must keep s32_fold_in_registers=true, got block={:?}, tp={tp:?}",
                            k.block()
                        );
                        assert_eq!(
                            tp.smem_layout.s32_stage_bytes, 0,
                            "register-folded NAX S8 must use 0 s32_stage_bytes, got {}",
                            tp.smem_layout.s32_stage_bytes
                        );
                        let block_threads = k.block()[0] * k.block()[1] * k.block()[2];
                        assert!(
                            block_threads <= 256,
                            "register-folded NAX S8 on 32K regs/SM must pick <=256 threads, got {block_threads}"
                        );
                    }
                }
            }
        }
        assert!(
            saw_nax_s8,
            "short_conv_project on M5 Pro q8g32s@rows32 M=550 must schedule QuantizedInt8GroupFold"
        );
    }

    /// `mvrdbs #2`: when GPU MRW joint `(rows_per_warp, tile_m)` traffic
    /// minimization halves `tile_n` for `batch_m > 1`, an aligned segmented
    /// aggregate whose CTA count fits under the provisional `tile_n` yet
    /// exceeds `max_grid_dim[0]` after halving must be rejected in
    /// `can_co_lower_group` (using the exact concrete post-halving layout)
    /// so both siblings survive as separate feasible launches.
    #[test]
    fn mvrdbs_2_segmented_horizontal_preflight_uses_post_halving_tile_n() {
        use seismic_lang::checked::{check_source, SourceFile};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::dense;
        use seismic_loop_ir::lift_entry;

        let mut sources = seismic_std::sources();
        sources.push(SourceFile {
            path: "mvrdbs2_halved_siblings.seismic".into(),
            text: r#"
fn mvrdbs2_siblings(
    x: &tensor[8, 64] A,
    w0: &tensor[400, 64] A,
    w1: &tensor[300, 64] A,
    y0: &mut tensor[8, 400] f32,
    y1: &mut tensor[8, 300] f32,
):
    linear(x, w0, y0)
    linear(x, w1, y1)
"#
            .to_string(),
        });
        let module = check_source(sources).expect("check mvrdbs2_siblings");
        let entry_info = module
            .entries()
            .iter()
            .find(|e| e.name == "mvrdbs2_siblings")
            .expect("mvrdbs2_siblings entry");
        let bindings = ElementBindings::new().bind("A", dense(DType::F16));
        let entry = module
            .entry(entry_info.id, &bindings)
            .expect("instantiate mvrdbs2_siblings");
        let prog = lift_entry(&entry, AdmitContract::Standard);

        let mut target = TargetContext {
            name: "vulkan-halved-x".to_string(),
            max_threads_per_cta: 256,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65_536,
            max_smem_bytes_per_sm: 65_536,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 65_535, 65_535]),
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: false,
                has_bf16: true,
            },
            batch_m: 8,
        };

        let wide_art = crate::schedule_program(&prog, &target, caps).expect("wide schedule");
        let wide_ks: Vec<_> = wide_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(wide_ks.len(), 1, "wide schedule should fuse into 1 segmented launch");
        let final_tile_n = wide_ks[0]
            .multi_row_warp_mapping()
            .expect("segmented launch must carry MultiRowWarpMapping")
            .tile_n;
        let ctas0 = 400u32.div_ceil(final_tile_n);
        let ctas1 = 300u32.div_ceil(final_tile_n);
        let agg_ctas = ctas0 + ctas1;
        // Set `max_grid_dim[0]` strictly below `agg_ctas` (and >= max(ctas0, ctas1))
        // AND above the pre-halving aggregate `ceil(400/(2*final_tile_n)) + ceil(300/(2*final_tile_n))`.
        let pre_halving_agg = 400u32.div_ceil(final_tile_n * 2) + 300u32.div_ceil(final_tile_n * 2);
        let tight_cap = ctas0.max(ctas1).max(pre_halving_agg);
        assert!(
            tight_cap < agg_ctas,
            "test setup: tight_cap={tight_cap} must be < agg_ctas={agg_ctas} (final_tile_n={final_tile_n})"
        );
        target.max_grid_dim = Some([tight_cap, 65_535, 65_535]);

        let split_art = crate::schedule_program(&prog, &target, caps)
            .expect("mvrdbs #2: must decline post-halving overflowing segmented merge cleanly");
        let split_ks: Vec<_> = split_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            split_ks.len(),
            2,
            "mvrdbs #2: post-halving overflowing segmented merge must decline cleanly into 2 launches"
        );
        for k_launch in &split_ks {
            let DispatchGrid::Direct([SymExpr::Const(gx), _, _]) = k_launch.grid() else {
                panic!("expected direct constant grid.x, got {:?}", k_launch.grid());
            };
            assert!(
                *gx <= i64::from(tight_cap),
                "each separate launch grid.x ({gx}) must fit max_grid_dim[0]={tight_cap}"
            );
        }
    }

    #[test]
    fn wave6b_prefill_floor_project_rows_mma_attention_k8v4_and_mxx7by23() {
        use seismic_lang::checked::SourceSet;
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::{dense, representation};
        use seismic_lang::source::{load, NativeAssets};
        use seismic_loop_ir::lift::try_lift_entry_with_statics;
        use seismic_loop_ir::AdmitContract;
        use seismic_operand::{MmaElem, MmaSpec};
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        let inf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let roots = [
            inf.join("seismic-std/lib"),
            inf.join("engine/kernels/kernels"),
        ];
        let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
            .expect("load corpus")
            .module;

        let m5_target = TargetContext {
            name: "m5-pro".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32768,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![
                MmaSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: MmaElem::S8,
                    b: MmaElem::S8,
                    acc: MmaElem::S32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 8,
                    n: 8,
                    k: 8,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let m5_caps = TargetCapabilities {
            backend: BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            },
            batch_m: 550,
        };
        let m5_opts = ScheduleProgramOptions::for_tests().with_row_range(129..u64::MAX);

        let vk_target = TargetContext {
            name: "v710-sc".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 4,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![
                MmaSpec {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let vk_caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            },
            batch_m: 550,
        };

        let rtx_target = TargetContext {
            name: "rtx5090-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 32,
                    a: MmaElem::S8,
                    b: MmaElem::S8,
                    acc: MmaElem::S32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::F16,
                    b: MmaElem::F16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
                MmaSpec {
                    m: 16,
                    n: 8,
                    k: 16,
                    a: MmaElem::BF16,
                    b: MmaElem::BF16,
                    acc: MmaElem::F32,
                    block_scaled: false,
                },
            ],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let rtx_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 550,
        };

        // 1. `project_rows` (G=1, M=550, K=2048, N=2048) MUST fire MMA/WMMA/NAX
        //    (`tile_pipeline().is_some()`, `multi_row_warp_mapping().is_none()`)
        //    across Metal M5 Pro NAX (`q8g32s@rows16`), Vulkan WMMA (`q8g32s@rows16`),
        //    and CUDA Tensor Core (`q8g32s@mma16`).
        let pr_info = module
            .entries()
            .iter()
            .find(|e| e.name == "project_rows")
            .unwrap();
        let pr_bindings = ElementBindings::new()
            .bind("A", dense(DType::BF16))
            .bind("W", representation("q8g32s@rows16").unwrap())
            .bind("Y", dense(DType::BF16));
        let pr_entry = module.entry(pr_info.id, &pr_bindings).unwrap();
        let pr_cuda_bindings = ElementBindings::new()
            .bind("A", dense(DType::BF16))
            .bind("W", representation("q8g32s@mma16").unwrap())
            .bind("Y", dense(DType::BF16));
        let pr_cuda_entry = module.entry(pr_info.id, &pr_cuda_bindings).unwrap();
        let pr_statics = BTreeMap::from([
            ("G".to_string(), 1u64),
            ("K".to_string(), 2048u64),
            ("N".to_string(), 2048u64),
            ("WS".to_string(), 0u64),
            ("WB".to_string(), 0u64),
        ]);
        let pr_prog =
            try_lift_entry_with_statics(&pr_entry, AdmitContract::Standard, &pr_statics).unwrap();
        let pr_cuda_prog =
            try_lift_entry_with_statics(&pr_cuda_entry, AdmitContract::Standard, &pr_statics)
                .unwrap();
        for (label, prog, tgt, caps) in [
            ("Metal-M5Pro-NAX", &pr_prog, &m5_target, m5_caps),
            ("Vulkan-WMMA", &pr_prog, &vk_target, vk_caps),
            ("CUDA-SM120-MMA", &pr_cuda_prog, &rtx_target, rtx_caps),
        ] {
            let art =
                crate::schedule_program_with_options(prog, tgt, caps, &m5_opts).unwrap();
            let ks: Vec<_> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    crate::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let k1 = ks[1];
            assert!(
                k1.tile_pipeline().is_some(),
                "Wave 6B [{label}]: project_rows#1 (G=1, M=550) must fire MMA/WMMA/NAX, got grid={:?} mrw={:?}",
                k1.grid(),
                k1.multi_row_warp_mapping()
            );
            assert!(
                k1.multi_row_warp_mapping().is_none(),
                "Wave 6B [{label}]: project_rows#1 must not fall back to MRW"
            );
        }

        // Grouped `project_rows` (G=2) has non-zero group offsets and must NOT
        // falsely fire ungrouped MMA.
        let pr_g2_statics = BTreeMap::from([
            ("G".to_string(), 2u64),
            ("K".to_string(), 1024u64),
            ("N".to_string(), 1024u64),
            ("WS".to_string(), 0u64),
            ("WB".to_string(), 0u64),
        ]);
        let pr_g2_prog =
            try_lift_entry_with_statics(&pr_entry, AdmitContract::Standard, &pr_g2_statics)
                .unwrap();
        let pr_g2_art =
            crate::schedule_program_with_options(&pr_g2_prog, &m5_target, m5_caps, &m5_opts)
                .unwrap();
        let pr_g2_k1 = pr_g2_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                crate::StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .nth(1)
            .unwrap();
        assert!(
            pr_g2_k1.tile_pipeline().is_none(),
            "Wave 6B: grouped project_rows (G=2) must not falsely fire ungrouped MMA"
        );

        // 2. `attention_prefill_k8v4` MUST parallelize BOTH `row` and `kv_head` across
        //    all compute launches (append prepare, fresh KV prepare, and main attention)
        //    on CUDA, Metal, and Vulkan — never stranding compute on `[KV, 1, 1]`.
        let ap_info = module
            .entries()
            .iter()
            .find(|e| e.name == "attention_prefill_k8v4")
            .unwrap();
        let ap_entry = module
            .entry(ap_info.id, &ElementBindings::new().bind("A", dense(DType::BF16)))
            .unwrap();
        let ap_statics = BTreeMap::from([
            ("KV".to_string(), 4u64),
            ("G".to_string(), 4u64),
            ("P".to_string(), 32u64),
            ("S".to_string(), 192u64),
            ("I".to_string(), 256u64),
            ("U".to_string(), 0u64),
            ("F".to_string(), 1u64),
            ("NQ".to_string(), 1u64),
            ("N".to_string(), 1u64),
            ("NV".to_string(), 0u64),
            ("R".to_string(), 1u64),
            ("B".to_string(), 0u64),
            ("BR".to_string(), 1u64),
            ("L".to_string(), 0u64),
            ("HT".to_string(), 1u64),
            ("KC".to_string(), 64u64),
            ("KP".to_string(), 16u64),
            ("VC".to_string(), 32u64),
            ("VP".to_string(), 16u64),
            ("SK".to_string(), 0u64),
            ("RA".to_string(), 0u64),
            ("RT".to_string(), 0u64),
            ("RO".to_string(), 0u64),
            ("VK".to_string(), 0u64),
        ]);
        let ap_prog =
            try_lift_entry_with_statics(&ap_entry, AdmitContract::Standard, &ap_statics).unwrap();
        let mut rtx_prefill_opts = ScheduleProgramOptions::for_tests().with_row_range(16..4096);
        rtx_prefill_opts.physics.num_sms = 170;
        for (label, tgt, caps) in [
            ("CUDA-SM120", &rtx_target, rtx_caps),
            ("Metal-M5Pro", &m5_target, m5_caps),
            ("Vulkan-V710", &vk_target, vk_caps),
        ] {
            let ap_art =
                crate::schedule_program_with_options(&ap_prog, tgt, caps, &rtx_prefill_opts)
                    .unwrap();
            let ks: Vec<_> = ap_art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    crate::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            // Launch 0 (append_rows_k8v4 compute) MUST parallelize across BOTH KV=4 and M!
            let k0_grid = ks[0].grid();
            let k0_has_m_and_kv = match k0_grid {
                DispatchGrid::Direct([SymExpr::Const(4), gy, _]) => {
                    !matches!(gy, SymExpr::Const(1))
                }
                DispatchGrid::Direct([gx, SymExpr::Const(1), _]) => {
                    !matches!(gx, SymExpr::Const(4))
                }
                _ => false,
            };
            assert!(
                k0_has_m_and_kv,
                "Wave 6B [{label}]: attention_prefill_k8v4 launch=0 must parallelize across (row, kv_head), got {:?}",
                k0_grid
            );
            // Every ExactOrderedParallelOut compute kernel must parallelize across BOTH KV and M.
            for (idx, k) in ks.iter().enumerate() {
                if k.graph()
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, ScheduledNodeKind::ExactOrderedParallelOut { .. }))
                {
                    assert!(
                        !matches!(
                            k.grid(),
                            DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)])
                        ),
                        "Wave 6B [{label}]: attention_prefill_k8v4 compute k{idx} must not strand on [4, 1, 1]"
                    );
                }
            }
        }

        // 3. mxx7by #2: `choose_mma_block_and_budget_with_admitted` must return Err
        //    when no candidate produces a feasible scored `TilePipelineSpec` (never
        //    falling back to an unscored `first_valid`).
        {
            let pr_art =
                crate::schedule_program_with_options(&pr_prog, &m5_target, m5_caps, &m5_opts)
                    .unwrap();
            let k1 = pr_art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    crate::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .nth(1)
                .unwrap();
            let mut impossible_target = m5_target.clone();
            // Force SMEM too small for any MMA TilePipelineSpec while keeping basic
            // resource estimation valid for small block_x.
            impossible_target.max_smem_bytes_per_cta = 64;
            impossible_target.max_smem_bytes_per_sm = 64;
            let res = choose_mma_block_and_budget_with_admitted(
                &pr_prog,
                k1.graph(),
                None,
                1,
                None,
                None,
                false,
                &impossible_target,
                m5_caps,
                &m5_opts.physics,
            );
            assert!(
                res.is_err(),
                "mxx7by #2: infeasible MMA launch must return Err, never unscored first_valid"
            );
        }

        // 4. mxx7by #3: `QuantizedInt8GroupFold` live-register estimate must stay O(1)
        //    independent of `group_elems` (e.g. `group_elems = 128` fits 64 regs/thread
        //    when using the 2-pass streaming loop, whereas the old `G + G/4 + 16 = 176`
        //    formula would have rejected it).
        {
            let pr_art =
                crate::schedule_program_with_options(&pr_prog, &m5_target, m5_caps, &m5_opts)
                    .unwrap();
            let k1 = pr_art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    crate::StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .nth(1)
                .unwrap();
            let mut spec_g128 = k1.tile_pipeline().expect("NAX S8 spec").clone();
            if let crate::InlineDequantStage::QuantizedInt8GroupFold {
                ref mut group_elems,
                ..
            } = spec_g128.b_dequant
            {
                *group_elems = 128;
            }
            let score = crate::driver::pipeline::score_tile_pipeline_candidate(
                &spec_g128,
                k1.block()[0],
                32,
                Some(2),
                false,
                &m5_target,
                &m5_opts.physics,
            );
            assert!(
                score.is_some(),
                "mxx7by #3: QuantizedInt8GroupFold with group_elems=128 must stay O(1) register-feasible"
            );
        }
    }

    #[test]
    fn m2z3r8_1_unit_outer_mma_rejects_nonzero_start_and_strided_row_col_axes() {
        // Astra m2z3r8 #1: MMA tile origins consume raw CTA ordinals (`0..M`, `0..N` step 1).
        // Shifted (`row = 1..M`) or strided (`row = 0..M step 2`) outer axes must be rejected
        // by `unit_zero_outer_axes` and decline MMA admission.
        let unit_g = OuterParallelLoop {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            step: SymExpr::Const(1),
            extent: SymExpr::Const(1),
        };
        let row_zero_unit = OuterParallelLoop {
            axis: AxisId(1),
            start: SymExpr::Const(0),
            step: SymExpr::Const(1),
            extent: SymExpr::Const(64),
        };
        let col_zero_unit = OuterParallelLoop {
            axis: AxisId(2),
            start: SymExpr::Const(0),
            step: SymExpr::Const(1),
            extent: SymExpr::Const(64),
        };
        assert!(
            unit_zero_outer_axes(&[unit_g.clone(), row_zero_unit.clone(), col_zero_unit.clone()])
                .is_some(),
            "unit-outer with zero-origin unit-stride row/col must be accepted"
        );

        // Shifted row: `row = 1..M`
        let row_shifted = OuterParallelLoop {
            start: SymExpr::Const(1),
            ..row_zero_unit.clone()
        };
        assert!(
            unit_zero_outer_axes(&[unit_g.clone(), row_shifted, col_zero_unit.clone()]).is_none(),
            "m2z3r8 #1: shifted row axis (start=1) must be declined by unit_zero_outer_axes"
        );

        // Strided row: `row = 0..M step 2`
        let row_strided = OuterParallelLoop {
            step: SymExpr::Const(2),
            ..row_zero_unit.clone()
        };
        assert!(
            unit_zero_outer_axes(&[unit_g.clone(), row_strided, col_zero_unit.clone()]).is_none(),
            "m2z3r8 #1: strided row axis (step=2) must be declined by unit_zero_outer_axes"
        );

        // Shifted/strided col
        let col_shifted = OuterParallelLoop {
            start: SymExpr::Const(1),
            ..col_zero_unit.clone()
        };
        assert!(
            unit_zero_outer_axes(&[unit_g.clone(), row_zero_unit.clone(), col_shifted]).is_none(),
            "m2z3r8 #1: shifted col axis (start=1) must be declined by unit_zero_outer_axes"
        );
        let col_strided = OuterParallelLoop {
            step: SymExpr::Const(2),
            ..col_zero_unit
        };
        assert!(
            unit_zero_outer_axes(&[unit_g, row_zero_unit, col_strided]).is_none(),
            "m2z3r8 #1: strided col axis (step=2) must be declined by unit_zero_outer_axes"
        );
    }

    #[test]
    fn msrdcj2_mma_declines_partial_row_loop_on_larger_tensor() {
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_loop_ir::{lift_entry, AdmitContract};
        use seismic_operand::{MmaElem, MmaSpec};

        let make_target = || TargetContext {
            name: "sm120-msrdcj2".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 98_304,
            max_smem_bytes_per_sm: 98_304,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 256,
        };

        let schedule_has_mma = |src: &str, name: &str| -> bool {
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: format!("{name}.seismic"),
                text: src.to_string(),
            }]))
            .expect("check source");
            let entry = module
                .entry(module.entries()[0].id, &ElementBindings::new())
                .expect("instantiate entry");
            let prog = lift_entry(&entry, AdmitContract::Standard);
            let art = crate::schedule_program(&prog, &make_target(), caps).expect("schedule");
            art.step_graph().nodes().iter().any(|n| match n {
                crate::StepNode::Kernel(k) => {
                    k.tile_pipeline.is_some()
                        || k.graph.nodes.iter().any(|sn| {
                            matches!(
                                &sn.kind,
                                ScheduledNodeKind::Contract { recipes, .. }
                                    if recipes.iter().any(|(_, r)| r.mma().is_some())
                            )
                        })
                }
                _ => false,
            })
        };

        // Positive control: full 32-row loop on 32-row tensor admits MMA.
        let full_src = r#"
fn full_rows(a: &tensor[32, 64] f16, b: &tensor[32, 64] f16, c: &mut tensor[32, 32] f32):
    parallel for row in 0..32:
        parallel for col in 0..32:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + f32(a[row, k]) * f32(b[col, k])
            c[row, col] = acc
"#;
        assert!(
            schedule_has_mma(full_src, "msrdcj2_full_rows"),
            "full 0..32 loop on [32, 32] output must admit MMA"
        );

        // Negative regression (Astra msrdcj #2): 32-row physical tensor with
        // logical row loop `0..17` must decline MMA so tail tile rows `17..31`
        // can never be overwritten past the logical loop end.
        let partial_src = r#"
fn partial_rows(a: &tensor[32, 64] f16, b: &tensor[32, 64] f16, c: &mut tensor[32, 32] f32):
    parallel for row in 0..17:
        parallel for col in 0..32:
            let mut acc = 0.0
            for k in 0..64:
                acc = acc + f32(a[row, k]) * f32(b[col, k])
            c[row, col] = acc
"#;
        assert!(
            !schedule_has_mma(partial_src, "msrdcj2_partial_rows"),
            "msrdcj #2: row loop 0..17 on 32-row tensor MUST decline MMA so rows 17..31 cannot be overwritten"
        );
    }

    #[test]
    fn p3_prequant_act_i8_joint_cost_model_amortizes_across_sibling_tiles() {
        let phys = crate::TargetPhysics::reference_for_tests();
        // Single N-tile (e.g. tiny projection): hoisting adds write+launch overhead -> decline.
        assert!(
            !should_hoist_prequant_act_i8(64, 4096, 32, 2, 1, 1, &phys),
            "single N-tile must not hoist PreQuantizeActI8"
        );
        // Wide sibling projections (e.g. Q/K/V or Gate/Up amortized across 64 N-tiles):
        // hoisting once beats 64x in-loop FP16/FP32 reads + quantization.
        assert!(
            should_hoist_prequant_act_i8(128, 4096, 32, 2, 1, 64, &phys),
            "multi-tile prefill amortized across sibling projections must hoist PreQuantizeActI8"
        );
        assert!(
            should_hoist_prequant_act_i8(128, 4096, 32, 4, 2, 16, &phys),
            "2-pass F32 in-loop quantization must hoist PreQuantizeActI8 at moderate tile counts"
        );
    }

    #[test]
    fn attention_decode_k8v4_preserves_split_kv_while_prefill_keeps_q_tiled_flash() {
        use crate::driver::{BackendTarget, TargetCapabilities};
        use crate::{
            DispatchGrid, OnlineSoftmaxSplitRole, ScheduleProgramOptions, StepNode, TargetContext,
            TargetPhysics,
        };
        use seismic_lang::checked::check_source;
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry::dense;
        use seismic_lang::types::DType;
        use seismic_loop_ir::lift::try_lift_entry_with_statics;
        use seismic_loop_ir::{AdmitContract, SymExpr};
        use std::collections::BTreeMap;

        fn strip_native_blocks(src: &str) -> String {
            let mut out = String::with_capacity(src.len());
            let mut skipping = false;
            for line in src.lines() {
                if line.starts_with("native ") || line.starts_with("projection ") {
                    skipping = true;
                    continue;
                }
                if skipping {
                    if !line.is_empty()
                        && !line.starts_with(' ')
                        && !line.starts_with('\t')
                        && !line.starts_with('#')
                    {
                        skipping = false;
                    } else {
                        continue;
                    }
                }
                out.push_str(line);
                out.push('\n');
            }
            out
        }
        let kernel_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../engine/kernels/kernels");
        let mut sources = seismic_std::sources();
        for name in ["verify_rows.seismic", "rounding.seismic", "functions.seismic", "attention.seismic"] {
            let path = kernel_root.join(name);
            let raw = std::fs::read_to_string(&path).expect("read kernel source");
            sources.push(seismic_lang::checked::SourceFile {
                path: path.to_string_lossy().into_owned(),
                text: strip_native_blocks(&raw),
            });
        }
        let module = check_source(sources).expect("check attention.seismic");
        let bindings = ElementBindings::new().bind("A", dense(DType::F16));

        let cuda_target = TargetContext {
            name: "cuda-sm120".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 96 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let mut physics = TargetPhysics::reference_for_tests();
        physics.num_sms = 170;
        let opts = ScheduleProgramOptions::for_physics(physics);

        // 1. `attention_decode_k8v4` (`M <= VERIFY_ROWS`, runtime decode `M = 1`) MUST
        //    keep Split-KV (`Partial` + `Merge` with `grid.z > 1`), never Q-tiled collapse.
        let dec_info = module
            .entries()
            .iter()
            .find(|e| e.name == "attention_decode_k8v4")
            .expect("attention_decode_k8v4");
        let dec_entry = module.entry(dec_info.id, &bindings).expect("instantiate decode");
        let dec_statics = BTreeMap::from([
            ("KV".to_string(), 8u64),
            ("G".to_string(), 4u64),
            ("P".to_string(), 64u64),
            ("S".to_string(), 0u64),
            ("I".to_string(), 0u64),
            ("U".to_string(), 0u64),
            ("F".to_string(), 1u64),
            ("NQ".to_string(), 0u64),
            ("N".to_string(), 0u64),
            ("NV".to_string(), 0u64),
            ("KC".to_string(), 32u64),
            ("KP".to_string(), 16u64),
            ("VC".to_string(), 16u64),
            ("VP".to_string(), 16u64),
            ("SK".to_string(), 0u64),
            ("RA".to_string(), 0u64),
            ("RT".to_string(), 0u64),
            ("RO".to_string(), 0u64),
            ("VK".to_string(), 0u64),
        ]);
        let dec_prog =
            try_lift_entry_with_statics(&dec_entry, AdmitContract::Standard, &dec_statics)
                .expect("lift attention_decode_k8v4");
        let dec_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 1,
        };
        let dec_art = crate::schedule_program_with_options(&dec_prog, &cuda_target, dec_caps, &opts)
            .expect("schedule attention_decode_k8v4");
        let dec_ks: Vec<_> = dec_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let has_partial = dec_ks.iter().any(|k| {
            k.online_softmax_split()
                .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Partial)
        });
        let has_merge = dec_ks.iter().any(|k| {
            k.online_softmax_split()
                .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Merge)
        });
        assert!(
            has_partial && has_merge,
            "attention_decode_k8v4 (M=1) must select Split-KV Partial + Merge, got grids={:?}",
            dec_ks.iter().map(|k| k.grid()).collect::<Vec<_>>()
        );

        // 2. `attention_prefill_k8v4` (`M = 550`, unbounded M) MUST keep Q-tiled
        //    FlashAttention (`B_r = 4`, `CeilDiv(M, 4)`, 3 launches).
        let pre_info = module
            .entries()
            .iter()
            .find(|e| e.name == "attention_prefill_k8v4")
            .expect("attention_prefill_k8v4");
        let pre_entry = module.entry(pre_info.id, &bindings).expect("instantiate prefill");
        let mut pre_statics = dec_statics;
        pre_statics.insert("B".to_string(), 0u64);
        pre_statics.insert("BR".to_string(), 1u64);
        pre_statics.insert("L".to_string(), 0u64);
        let pre_prog =
            try_lift_entry_with_statics(&pre_entry, AdmitContract::Standard, &pre_statics)
                .expect("lift attention_prefill_k8v4");
        let pre_caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 550,
        };
        let pre_art = crate::schedule_program_with_options(&pre_prog, &cuda_target, pre_caps, &opts)
            .expect("schedule attention_prefill_k8v4");
        let pre_ks: Vec<_> = pre_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(
            pre_ks.len(),
            3,
            "attention_prefill_k8v4 must emit 3 launches (prepare, publish, Q-tiled attend), got {}",
            pre_ks.len()
        );
        let has_q_tiled = pre_ks.iter().any(|k| {
            matches!(
                k.grid(),
                DispatchGrid::Direct([
                    SymExpr::Const(8),
                    SymExpr::CeilDiv(_, d),
                    SymExpr::Const(1),
                ]) if matches!(d.as_ref(), SymExpr::Const(4))
            )
        });
        assert!(
            has_q_tiled,
            "attention_prefill_k8v4 must keep Q-tiled FlashAttention grid=[8, CeilDiv(M, 4), 1], got {:?}",
            pre_ks.iter().map(|k| k.grid()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn wave2a_radv_vulkan_q8g32s_hoists_gpu_prequant_act_i8() {
        let radv_s8_mma = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let radv_target = TargetContext {
            name: "radv-rdna3-v710".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![radv_s8_mma],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([65535, 65535, 65535]),
        };
        let radv_caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_bf16: true,
                has_int_dot: true,
            },
            batch_m: 256,
        };
        let q8_fmt = OperandFormat::from_registry_name("q8g32s@mma16").expect("q8g32s@mma16");
        let physics = crate::TargetPhysics::reference_for_tests();

        // Opaque S8 CoopMat (`s32_fold_in_registers == false`) on RADV hoists even
        // for a single contraction (`consumer_contractions == 1`) once M amortizes launch overhead.
        assert!(
            should_hoist_gpu_prequant_for_contraction(
                256,
                &q8_fmt,
                Some(DType::F16),
                1,
                32,
                2048,
                true,
                false,
                &radv_target,
                radv_caps,
                &physics,
            ),
            "RADV Vulkan has_int8_coop_mat must hoist PreQuantizeActI8 for q8g32s@mma16 at prefill M=256"
        );
        // Exact mode forbids i8 activation quantization hoisting.
        assert!(
            !should_hoist_gpu_prequant_for_contraction(
                256,
                &q8_fmt,
                Some(DType::F16),
                1,
                32,
                2048,
                true,
                true,
                &radv_target,
                radv_caps,
                &physics,
            ),
            "exact mode must not hoist PreQuantizeActI8"
        );
        // Without `has_int8_coop_mat`, Vulkan must not hoist.
        let mut no_i8_caps = radv_caps;
        no_i8_caps.backend = BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: false,
            has_bf16: true,
            has_int_dot: true,
        };
        assert!(
            !should_hoist_gpu_prequant_for_contraction(
                256,
                &q8_fmt,
                Some(DType::F16),
                1,
                32,
                2048,
                true,
                false,
                &radv_target,
                no_i8_caps,
                &physics,
            ),
            "Vulkan without has_int8_coop_mat must not hoist PreQuantizeActI8"
        );
    }
}


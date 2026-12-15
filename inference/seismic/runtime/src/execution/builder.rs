//! Option C Hybrid Cross-Operator Region Builder for Seismic step graphs.
//!
//! Enforces the strict Wave 2 compilation ordering:
//! 1. **Partition first** (`partition_step_dag`): locks in single-cut region boundaries
//!    and explicit cut reasons BEFORE scratch allocation or compile-cache lookup.
//! 2. **Logical scratch descriptors second**: derives logical [`LogicalScratchSlotDesc`]s
//!    ONLY for cross-region boundary buffers that survived partitioning; elided
//!    intra-region intermediates allocate ZERO scratch backing. Physical allocation IDs
//!    and geometries are assigned strictly at layout/binding time (never placeholder IDs).
//! 3. **Compose, cache-lookup & single-pass form third** (`compose_region` +
//!    [`FormedRegionCompileCache`] + `form_composed_region_for_device`):
//!    composes each partitioned region with canonical local instance numbering `0..N`,
//!    looks up by sound position-independent `(ComposedRegionCacheKey, options_digest)`,
//!    and on cache miss schedules ONCE, lowers ONCE, builds multi-entry `DispatchLayout`
//!    (with folded `DispatchRegionBindings`), and forms ONCE into `Arc<FormedCompiledKernel>`.

#[cfg(test)]
#[path = "worker_pricing.rs"]
mod worker_pricing;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Deref;
use std::sync::Arc;

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::types::DType;
use seismic_lang::program::{result_port_name, StagedBindings};
use seismic_loop_ir::compute::{ComputationBlock, IterationDomain, Computation, Statement, ViewDecl};
use seismic_loop_ir::{StmtId, SymExpr, TensorId, TensorRole};
use seismic_operand::device_spec::DeviceSpec;
use seismic_schedule::identity::{
    BoundaryContract, BoundExecutionKey, CodeFamilyKey, DomainGuard, GroupExecutionKey,
};
use seismic_schedule::physics::ResourceGraph;
use seismic_schedule::planner::{
    DagCriticalPathCost, PhysicalCandidateSpec, ServiceOrderProof,
};
use seismic_schedule::planning::partition::RegionPrice;

/// Planning target for region and entry search.
///
/// Separates calibrated pricing ([`Self::Calibrated`], carrying an opened
/// [`DevicePhysics`](seismic_operand::DevicePhysics)) from unpriced legality
/// inspection & numerical qualification ([`Self::Unpriced`], carrying only a
/// pure static [`DeviceSpec`]). Production paths NEVER fabricate synthetic
/// fixture pricing for [`Self::Unpriced`].
#[derive(Clone, Copy)]
pub enum PlanningTarget<'a> {
    /// Unpriced legality inspection & numerical qualification only (zero empirical rates).
    Unpriced(&'a DeviceSpec),
    /// Calibrated opened device physics for full analytical pricing & optimization.
    Calibrated(&'a seismic_operand::DevicePhysics),
}

impl<'a> PlanningTarget<'a> {
    pub fn spec(self) -> &'a DeviceSpec {
        match self {
            Self::Unpriced(spec) => spec,
            Self::Calibrated(physics) => physics.spec().as_ref(),
        }
    }

    pub fn physics(self) -> Option<&'a seismic_operand::DevicePhysics> {
        match self {
            Self::Unpriced(_) => None,
            Self::Calibrated(physics) => Some(physics),
        }
    }
}

impl<'a> From<&'a DeviceSpec> for PlanningTarget<'a> {
    fn from(spec: &'a DeviceSpec) -> Self {
        Self::Unpriced(spec)
    }
}

impl<'a> From<&'a Arc<DeviceSpec>> for PlanningTarget<'a> {
    fn from(spec: &'a Arc<DeviceSpec>) -> Self {
        Self::Unpriced(spec.as_ref())
    }
}

impl<'a> From<&'a seismic_operand::DevicePhysics> for PlanningTarget<'a> {
    fn from(physics: &'a seismic_operand::DevicePhysics) -> Self {
        Self::Calibrated(physics)
    }
}

impl<'a> From<&'a Arc<seismic_operand::DevicePhysics>> for PlanningTarget<'a> {
    fn from(physics: &'a Arc<seismic_operand::DevicePhysics>) -> Self {
        Self::Calibrated(physics.as_ref())
    }
}

#[cfg(test)]
type SearchTarget<'a> = PlanningTarget<'a>;
use seismic_schedule::scratch::{DerivedFence, LaunchLocalSmemLayout};
use seismic_schedule::planning::collective::{CollectiveRealization, PairwiseLinks};
use seismic_schedule::planning::family::{
    LegalParamDomain, ParamBinding, ParametricSplitKind, RealizationFamily,
};
use seismic_schedule::planning::partition::{
    prepare_bound_plan_graph_families, search_partition_stream, AdmittedRegion,
    Challenger, CombineFrontierError, ComposedLaunchUnit, DeferredPrice, FrontierCut,
    GlobalPartitionSearchResult, GlobalSearchConfig, OriginLaunchSubDag, PreparedSpanFamilies,
    RegionAlternative, RegionCandidateContext, RegionOffer, SearchObjective, SearchProgress,
    WinningRegionExecution,
};
use seismic_solve::{
    AxisFamily, BoundaryFrontOutcome, ChoiceCoord, ChoicePricer, CoupledRefusalKey,
    DriverObservation, EvidenceEnvironment, EvidenceStore, FactoredSpace, FactoredSpanSession,
    FormationGeometry, HardwareLaunchPricer, OccurrenceBindings, ProjectedCost,
    ProjectionQueryMode, QualifyOutcome, SpanTemplate,
};
use seismic_schedule::planning::plan_graph::{
    build_plan_graph_from_composed_for_device_spec, CollectiveLinkAuth,
    OutputObligation, PlanGraph, ScheduledOpKind,
};
use seismic_schedule::planning::protocol::{ProtocolNodeId, ProtocolOp};
use seismic_schedule::planning::providers::{
    AliasLifetimeContract, ContinuationSignature, ContractMapPayload,
    EffectBarrierContract, ExecutableAlternative, OrderedProtocolPayload,
    ReduceAttentionPayload, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::VerticalFusionDecisionKey;
use seismic_schedule::planning::{
    compose_region_for_device_spec, entry_scratch_bytes, ComposedRegionCacheKey,
    ComposedRegion, EntryPortBinding, EntryResourceEstimate, OpBarrierFlags,
    ParallelDomainSummary, PartitionError, PartitionPlan, ProtocolGraph, RegionComposeError,
    RegionDispatchRegime, RegionEntryInput, RegionPortTarget, RegionValueId, SourceOrigin,
    StepOpPortDesc, StepOperatorNode, WireGeometry,
};
use seismic_schedule::{CompiledArtifact, ScheduleError, ScheduleProgramOptions, StepNode};
use seismic_topology::Identity;
use sha2::{Digest, Sha256};

use crate::compile_bridge::{CompileBridgeError, DriverFormationError, FormationTarget, RejectedLaunch};
use crate::compile_cache::{
    SEISMIC_COMPILER_ABI_VERSION, SEISMIC_COMPILER_BUILD_ID,
    hash_device_spec_legality, hash_schedule_flags, hash_str,
};

use super::super::compile::{
    compile_region, form_prepared, CompiledRegion, EntrySource, RegionImplementation, lift_checked_entry, lift_computation_entry_for_region, region_scoped_name,
    verify_region_alternative_for_search, verify_region_alternative_for_search_with_launch_hint,
    SharedRegionRealization, SplitGeometryInput, SplitRangeProof, CompilationError,
    FormedCompiledKernel,
    LaunchRealizationError, LiftedRegionEntry, LoweringPlanCache, RowRegime,
    VerifiedRegionRealization, RegionSlotNames,
};
use super::super::layout::align_up_256;
use super::ComposedStepGraph;

// ---------------------------------------------------------------------------
// Logical Post-Partition Scratch Descriptor (No Placeholder Allocation IDs)
// ---------------------------------------------------------------------------

/// Logical post-partition scratch descriptor for a cross-region boundary wire.
///
/// Retains purely logical sizing, representation, and region producer/consumer
/// metadata until physical layout/binding assigns real buffer allocations and
/// `ViewGeometryKey`s. Never fabricates placeholder `allocation_id`s or flat
/// stride-1 shapes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicalScratchSlotDesc {
    pub value_id: RegionValueId,
    pub byte_len: u64,
    pub align_bytes: u64,
    pub dtype: DType,
    pub repr: RepresentationId,
    pub producer_region: usize,
    pub consumer_regions: Vec<usize>,
}

// ---------------------------------------------------------------------------
// Low-Level Computation RegionStepGraphBuilder (Single-Pass)
// ---------------------------------------------------------------------------

/// One operator entry submitted to [`RegionStepGraphBuilder`].
#[derive(Clone, Debug)]
pub struct RegionStepOpSpec {
    pub entry_name: String,
    pub bindings: StagedBindings,
    pub bindings_signature: String,
    pub program: Computation,
    pub port_bindings: Vec<EntryPortBinding>,
    pub inputs: Vec<StepOpPortDesc>,
    pub outputs: Vec<StepOpPortDesc>,
    pub regime: RegionDispatchRegime,
    pub parallel_domain: ParallelDomainSummary,
    pub barrier_flags: OpBarrierFlags,
    pub resource_estimate: EntryResourceEstimate,
    pub shared_input_key: Option<String>,
}

fn compiler_versioned_digest(tag: &[u8], key: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(tag);
    hash_str(&mut h, SEISMIC_COMPILER_BUILD_ID);
    h.update(SEISMIC_COMPILER_ABI_VERSION.to_le_bytes());
    h.update(key);
    h.finalize().into()
}

/// Derive the single-owner [`CodeFamilyKey`] from borrowed region execution parts
/// (works identically for [`RegionAlternative`] and [`WinningRegionExecution`]
/// without cloning). Delegates all exhaustive payload/spec/operand encoding to
/// `seismic_schedule::identity`.
fn region_code_family_key(
    alternative: &ExecutableAlternative,
    local_layout: &LaunchLocalSmemLayout,
    derived_fences: &[DerivedFence],
    origin_sub_dags: &[OriginLaunchSubDag],
    launch_units: &[ComposedLaunchUnit],
    vertical_fusion_decisions: &[VerticalFusionDecisionKey],
) -> CodeFamilyKey {
    let mut h = Sha256::new();
    h.update(b"seismic.identity.code-family.region-parts.v1\0");
    h.update(CodeFamilyKey::from_alternative(alternative, local_layout, derived_fences).as_bytes());
    h.update((origin_sub_dags.len() as u64).to_le_bytes());
    // Normalize entry_instance by first use to preserve cross-layer sharing.
    let mut entry_ordinals = HashMap::new();
    for member in origin_sub_dags {
        let next = entry_ordinals.len() as u64;
        let entry = *entry_ordinals.entry(member.origin.entry_instance).or_insert(next);
        h.update(entry.to_le_bytes());
        h.update(member.origin.stmt_id.0.to_le_bytes());
        h.update(
            CodeFamilyKey::from_alternative(
                &member.alternative,
                &member.local_layout,
                &member.derived_fences,
            )
            .as_bytes(),
        );
        h.update((member.launch_indices.len() as u64).to_le_bytes());
        for &launch in &member.launch_indices {
            h.update(launch.to_le_bytes());
        }
        h.update((member.phase_provenance.len() as u64).to_le_bytes());
        for phase in &member.phase_provenance {
            h.update(phase.local_launch_index.to_le_bytes());
            h.update(phase.local_phase_index.to_le_bytes());
            h.update(phase.physical_launch_index.to_le_bytes());
            h.update(phase.physical_phase_index.to_le_bytes());
        }
    }
    h.update(CodeFamilyKey::from_launch_units(launch_units).as_bytes());
    if !vertical_fusion_decisions.is_empty() {
        h.update(BoundExecutionKey::compose_groups(&[], &[], vertical_fusion_decisions).as_bytes());
    }
    CodeFamilyKey(h.finalize().into())
}

/// Derive the single-owner [`BoundExecutionKey`] from borrowed region execution
/// parts using `seismic_schedule::identity::GroupExecutionKey` and
/// `BoundExecutionKey::compose_groups`.
#[allow(clippy::too_many_arguments)]
fn region_bound_execution_key_parts(
    alternative: &ExecutableAlternative,
    local_layout: &LaunchLocalSmemLayout,
    derived_fences: &[DerivedFence],
    continuation: &ContinuationSignature,
    effects: &EffectBarrierContract,
    exchange: Option<CollectiveRealization>,
    origin_sub_dags: &[OriginLaunchSubDag],
    launch_units: &[ComposedLaunchUnit],
    launch_edges: &[seismic_schedule::planner::DagMaterializationEdge],
    vertical_fusion_decisions: &[VerticalFusionDecisionKey],
) -> BoundExecutionKey {
    let code_family = region_code_family_key(
        alternative,
        local_layout,
        derived_fences,
        origin_sub_dags,
        launch_units,
        vertical_fusion_decisions,
    );
    let boundary = BoundaryContract::from_parts(continuation, effects, exchange);
    let group = GroupExecutionKey::from_parts(
        code_family,
        ParamBinding::Unit,
        &boundary,
        alternative,
        local_layout,
        derived_fences,
        origin_sub_dags,
        launch_units,
        launch_edges,
    );
    let edges: Vec<(usize, usize)> = launch_edges.iter().map(|e| (e.from, e.to)).collect();
    BoundExecutionKey::compose_groups(&[group], &edges, vertical_fusion_decisions)
}

/// Canonical SHA-256 content digest of a resolved [`WinningRegionExecution`],
/// delegating all execution-relevant structural identity to single-owner
/// `seismic_schedule::identity` (`CodeFamilyKey`, `BoundaryContract`,
/// `DomainGuard`, `GroupExecutionKey`, `BoundExecutionKey`) and binding
/// `SEISMIC_COMPILER_BUILD_ID` / ABI version.
///
/// Explicitly separates emitted-code identity from diagnostic labels,
/// advisory cost hints, cost-model pricing inputs, and position-dependent
/// step-graph indices so identical repeated regions hit the cache while any
/// distinct legal execution winner produces a distinct cryptographic digest.
pub fn resolved_plan_digest(winning: &WinningRegionExecution) -> [u8; 32] {
    realization_resolved_digest_with_vfds(winning, &[])
}

fn realization_resolved_digest_with_vfds(
    winning: &WinningRegionExecution,
    vertical_fusion_decisions: &[VerticalFusionDecisionKey],
) -> [u8; 32] {
    let WinningRegionExecution {
        // The step graph owns exchange identity, including the group and
        // algorithm. The local kernel is reusable across communicator openings.
        exchange: _,
        region_idx: _,      // position-independent across repeated blocks
        node_indices: _,    // position-independent across repeated blocks
        launch_payloads: _, // projection of launch_units / alternative
        alternative,
        local_layout,
        derived_fences,
        continuation,
        effects,
        origin_sub_dags,
        launch_units,
        launch_edges,
    } = winning;
    let bound = region_bound_execution_key_parts(
        alternative,
        local_layout,
        derived_fences,
        continuation,
        effects,
        None,
        origin_sub_dags,
        launch_units,
        launch_edges,
        vertical_fusion_decisions,
    );
    compiler_versioned_digest(b"seismic.compiler.resolved-plan.v3\0", bound.as_bytes())
}

/// Same emission identity before arena insertion, borrowing the proposal
/// rather than cloning the entire origin and launch graph to look it up.
fn proposal_digest(proposal: &RegionAlternative) -> [u8; 32] {
    realization_proposal_digest_with_vfds(proposal, &[])
}

fn realization_proposal_digest_with_vfds(
    proposal: &RegionAlternative,
    vertical_fusion_decisions: &[VerticalFusionDecisionKey],
) -> [u8; 32] {
    let RegionAlternative {
        exchange: _,
        internal_global_bytes: _,
        alternative,
        local_layout,
        derived_fences,
        continuation,
        effects,
        internal_edges,
        origin_sub_dags,
        launch_units,
    } = proposal;
    assert!(!launch_units.is_empty(), "admitted live proposals own their launches");
    let bound = region_bound_execution_key_parts(
        alternative,
        local_layout,
        derived_fences,
        continuation,
        effects,
        None,
        origin_sub_dags,
        launch_units,
        internal_edges,
        vertical_fusion_decisions,
    );
    compiler_versioned_digest(b"seismic.compiler.resolved-plan.v3\0", bound.as_bytes())
}

/// Realization-bound proposal digest: identical to [`proposal_digest`] when the
/// composed region has no multi-realization vertical fusion choices, and binds
/// the exact canonical `vertical_fusion_decisions` otherwise so two realizations
/// of the same span never collide in formation lookup, rejection, or comparison.
fn realization_proposal_digest(composed: &ComposedRegion, proposal: &RegionAlternative) -> [u8; 32] {
    realization_proposal_digest_with_vfds(proposal, &composed.cache_key.vertical_fusion_decisions)
}

/// Realization-bound resolved-plan digest matching [`realization_proposal_digest`].
fn realization_resolved_digest(
    composed: &ComposedRegion,
    execution: &WinningRegionExecution,
) -> [u8; 32] {
    realization_resolved_digest_with_vfds(execution, &composed.cache_key.vertical_fusion_decisions)
}

fn has_split_kv_merge_payload(
    payload: &TypedOpExecutionPayload,
    origin_sub_dags: &[OriginLaunchSubDag],
    launch_units: &[ComposedLaunchUnit],
) -> bool {
    let is_split_merge = |p: &TypedOpExecutionPayload| {
        matches!(
            p,
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg))
                if cfg.uses_split_merge_launch()
        ) || matches!(
            p,
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp { realization, .. })
                if realization.split.as_ref().is_some_and(|s| s.partitions > 1)
        )
    };
    is_split_merge(payload)
        || origin_sub_dags.iter().any(|m| is_split_merge(&m.alternative.payload))
        || launch_units.iter().any(|u| is_split_merge(&u.payload))
}

#[allow(clippy::too_many_arguments)]
fn code_resource_digest_parts(
    alternative: &ExecutableAlternative,
    local_layout: &LaunchLocalSmemLayout,
    derived_fences: &[DerivedFence],
    origin_sub_dags: &[OriginLaunchSubDag],
    launch_units: &[ComposedLaunchUnit],
    launch_edges: &[seismic_schedule::planner::DagMaterializationEdge],
    vertical_fusion_decisions: &[VerticalFusionDecisionKey],
) -> Option<[u8; 32]> {
    if !has_split_kv_merge_payload(&alternative.payload, origin_sub_dags, launch_units) {
        return None;
    }
    let code_family = region_code_family_key(
        alternative,
        local_layout,
        derived_fences,
        origin_sub_dags,
        launch_units,
        vertical_fusion_decisions,
    );
    let mut h = Sha256::new();
    h.update(b"seismic.compiler.code-resource.v2\0");
    hash_str(&mut h, SEISMIC_COMPILER_BUILD_ID);
    h.update(SEISMIC_COMPILER_ABI_VERSION.to_le_bytes());
    h.update(code_family.as_bytes());
    h.update((launch_edges.len() as u64).to_le_bytes());
    for edge in launch_edges {
        h.update((edge.from as u64).to_le_bytes());
        h.update((edge.to as u64).to_le_bytes());
    }
    Some(h.finalize().into())
}

/// Code/Resource equivalence digest for runtime-parameterized split-merge
/// regions (`DecodeSplitKv` / `ContractMultiRowWarp` split-K): returns
/// `Some(digest)` when all `split_count >= 2` / `partitions >= 2` of the same
/// base tile emit bit-for-bit identical native code and share identical driver
/// `FormedKernelResources`.
fn code_resource_resolved_digest(winning: &WinningRegionExecution) -> Option<[u8; 32]> {
    code_resource_digest_parts(
        &winning.alternative,
        &winning.local_layout,
        &winning.derived_fences,
        &winning.origin_sub_dags,
        &winning.launch_units,
        &winning.launch_edges,
        &[],
    )
}

fn code_resource_proposal_digest(proposal: &RegionAlternative) -> Option<[u8; 32]> {
    code_resource_digest_parts(
        &proposal.alternative,
        &proposal.local_layout,
        &proposal.derived_fences,
        &proposal.origin_sub_dags,
        &proposal.launch_units,
        &proposal.internal_edges,
        &[],
    )
}

fn realization_code_resource_proposal_digest(
    composed: &ComposedRegion,
    proposal: &RegionAlternative,
) -> Option<[u8; 32]> {
    code_resource_digest_parts(
        &proposal.alternative,
        &proposal.local_layout,
        &proposal.derived_fences,
        &proposal.origin_sub_dags,
        &proposal.launch_units,
        &proposal.internal_edges,
        &composed.cache_key.vertical_fusion_decisions,
    )
}

fn realization_code_resource_resolved_digest(
    composed: &ComposedRegion,
    execution: &WinningRegionExecution,
) -> Option<[u8; 32]> {
    code_resource_digest_parts(
        &execution.alternative,
        &execution.local_layout,
        &execution.derived_fences,
        &execution.origin_sub_dags,
        &execution.launch_units,
        &execution.launch_edges,
        &composed.cache_key.vertical_fusion_decisions,
    )
}

/// Cryptographic SHA-256 region compile-cache digest covering:
/// - `SEISMIC_COMPILER_BUILD_ID` and `SEISMIC_COMPILER_ABI_VERSION`
/// - `hash_device_spec_legality(device_spec)` (canonical `capabilities` + `limits` + `dialect_floor`)
/// - `hash_schedule_flags(options)` (exhaustive `ScheduleProgramOptions`)
/// - per-entry `scoped_known_dims`
/// - canonical `resolved_plan_digest`
fn region_cache_digest(
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    scoped_known_dims: &[(usize, BTreeMap<String, u32>)],
    resolved_plan: [u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic.compiler.region-cache\0");
    hash_str(&mut h, SEISMIC_COMPILER_BUILD_ID);
    h.update(SEISMIC_COMPILER_ABI_VERSION.to_le_bytes());
    h.update(hash_device_spec_legality(device_spec));
    h.update(hash_schedule_flags(options));
    h.update(options.effective_batch_m(1).to_le_bytes());
    h.update((scoped_known_dims.len() as u64).to_le_bytes());
    for (local_idx, dims) in scoped_known_dims {
        h.update((*local_idx as u64).to_le_bytes());
        h.update((dims.len() as u64).to_le_bytes());
        for (name, val) in dims {
            hash_str(&mut h, name);
            h.update(val.to_le_bytes());
        }
    }
    h.update(resolved_plan);
    h.finalize().into()
}

/// Cache by local entry order, as in the composed valuation. Original node
/// numbers can shift across repeated layers. Absent evidence differs from zero.
fn scoped_history_digest(
    resolved: [u8; 32],
    nodes: &[usize],
    history: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
) -> [u8; 32] {
    let mut values = nodes.iter().enumerate()
        .filter_map(|(local, source)| history.get(source).map(|n| (local, n))).peekable();
    if values.peek().is_none() {
        return resolved;
    }
    let mut hash = Sha256::new().chain_update(b"seismic.region.history").chain_update(resolved);
    for (local, tokens) in values {
        hash.update((local as u64).to_le_bytes());
        hash.update(tokens.digest());
    }
    hash.finalize().into()
}

fn scoped_workload_digest(
    resolved: [u8; 32],
    nodes: &[usize],
    history: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: &BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
) -> [u8; 32] {
    let resolved = scoped_history_digest(resolved, nodes, history);
    let mut visits = nodes
        .iter()
        .enumerate()
        .filter_map(|(local, source)| scan_visits.get(source).map(|v| (local, v)))
        .peekable();
    if visits.peek().is_none() {
        return resolved;
    }
    let mut hash = Sha256::new()
        .chain_update(b"seismic.region.scan_visits")
        .chain_update(resolved);
    for (local, profile) in visits {
        hash.update((local as u64).to_le_bytes());
        hash.update(profile.digest());
    }
    hash.finalize().into()
}

fn formed_region_digest(region: [u8; 32], opened: u64, inspection: bool, step_only: bool) -> [u8; 32] {
    Sha256::new().chain_update(b"seismic.formed-region")
        .chain_update(region).chain_update(opened.to_le_bytes())
        .chain_update([u8::from(inspection), u8::from(step_only)]).finalize().into()
}

/// Compiled-only cache payload stored in [`RegionCompileCache`].
#[derive(Clone)]
pub struct CompiledRegionPayload {
    pub artifact: Arc<CompiledArtifact>,
    pub protocol_graph: ProtocolGraph,
}

trait RegionCacheKeyRef {
    fn cache_key(&self) -> &ComposedRegionCacheKey;
    fn digest(&self) -> &[u8; 32];
}

impl PartialEq for dyn RegionCacheKeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.digest() == other.digest() && self.cache_key() == other.cache_key()
    }
}

impl Eq for dyn RegionCacheKeyRef + '_ {}

impl std::hash::Hash for dyn RegionCacheKeyRef + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.digest().hash(state);
        self.cache_key().hash(state);
    }
}

struct OwnedRegionCacheKey(ComposedRegionCacheKey, [u8; 32]);

impl RegionCacheKeyRef for OwnedRegionCacheKey {
    fn cache_key(&self) -> &ComposedRegionCacheKey {
        &self.0
    }

    fn digest(&self) -> &[u8; 32] {
        &self.1
    }
}

impl PartialEq for OwnedRegionCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.1 == other.1 && self.0 == other.0
    }
}

impl Eq for OwnedRegionCacheKey {}

impl std::hash::Hash for OwnedRegionCacheKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.1.hash(state);
        self.0.hash(state);
    }
}

impl<'a> std::borrow::Borrow<dyn RegionCacheKeyRef + 'a> for OwnedRegionCacheKey {
    fn borrow(&self) -> &(dyn RegionCacheKeyRef + 'a) {
        self
    }
}

struct BorrowedRegionCacheKey<'a>(&'a ComposedRegionCacheKey, [u8; 32]);

impl RegionCacheKeyRef for BorrowedRegionCacheKey<'_> {
    fn cache_key(&self) -> &ComposedRegionCacheKey {
        self.0
    }

    fn digest(&self) -> &[u8; 32] {
        &self.1
    }
}

/// Position-independent structural compile cache keyed by
/// `(ComposedRegionCacheKey, [u8; 32])` (SHA-256 digest).
///
/// Lookups borrow `&ComposedRegionCacheKey` with zero cloning and short-circuit
/// on the 32-byte digest before comparing structural keys.
pub struct RegionCache<V> {
    entries: HashMap<OwnedRegionCacheKey, V>,
}

impl<V> Default for RegionCache<V> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<V> RegionCache<V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get(
        &self,
        key: &ComposedRegionCacheKey,
        digest: [u8; 32],
    ) -> Option<&V> {
        let lookup = BorrowedRegionCacheKey(key, digest);
        self.entries.get(&lookup as &dyn RegionCacheKeyRef)
    }

    fn contains(
        &self,
        key: &ComposedRegionCacheKey,
        digest: [u8; 32],
    ) -> bool {
        self.get(key, digest).is_some()
    }

    fn insert(
        &mut self,
        key: ComposedRegionCacheKey,
        digest: [u8; 32],
        val: V,
    ) {
        self.entries.insert(OwnedRegionCacheKey(key, digest), val);
    }

    fn into_pairs(self) -> impl Iterator<Item = ((ComposedRegionCacheKey, [u8; 32]), V)> {
        self.entries
            .into_iter()
            .map(|(OwnedRegionCacheKey(k, d), v)| ((k, d), v))
    }
}

pub type RegionCompileCache = RegionCache<CompiledRegionPayload>;
#[derive(Default)]
pub struct FormedRegionCompileCache {
    images: RegionCache<Arc<FormedCompiledKernel>>,
    admissions: Option<(u64, Admissions)>,
}

impl FormedRegionCompileCache {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.images.len() }
    pub fn is_empty(&self) -> bool { self.images.is_empty() }

    /// A dynamic caller can retain exactly the reusable images owned by
    /// selected generations or in-flight pins. Never evict during replay,
    /// when a rival's loaded report is still part of the pending search.
    ///
    /// Admissions hold immutable static `VerifiedDomain`s (both winning and
    /// competing non-winning candidate spans) and history-independent
    /// `RetainedPlanGraph`s for fast revaluation on subsequent decode steps.
    /// Drop admissions once no pinned generation images remain.
    pub fn retain_pinned(&mut self) {
        self.images.entries.retain(|OwnedRegionCacheKey(key, digest), image| {
            let keep = Arc::strong_count(image) > 1;
            if !keep {
                crate::host_trace::event("formed_region", "evict", || format!(
                    "no generation pin: key={:x} formation={digest:02x?}", key.structural_hash()));
            }
            keep
        });
        if self.images.is_empty() {
            self.admissions = None;
        }
    }
}

/// Compiled-only artifact payload carried by [`CompiledRegionNode`].
pub struct CompiledRegionArtifact {
    pub composed: ComposedRegion,
    pub artifact: Arc<CompiledArtifact>,
    pub protocol_graph: ProtocolGraph,
}

/// Device-formed artifact payload carried by [`FormedRegionNode`].
pub struct FormedRegionArtifact {
    pub formed: Arc<FormedCompiledKernel>,
    /// Checked source, staged bindings and precision, in the corresponding
    /// partition region's node order. Independent of fusion and capture.
    pub entry_identities: Vec<seismic_lang::ids::StableEntryId>,
}

/// One partitioned, composed region node parameterized by its compiled or
/// device-formed artifact payload `A`.
pub struct RegionNode<A> {
    pub region_idx: usize,
    pub entry_names: Vec<String>,
    pub cache_key: ComposedRegionCacheKey,
    pub cache_hit: bool,
    /// Stage-specific compiled or formed payload.
    pub payload: A,
}

impl<A> Deref for RegionNode<A> {
    type Target = A;

    fn deref(&self) -> &Self::Target {
        &self.payload
    }
}

pub type CompiledRegionNode = RegionNode<CompiledRegionArtifact>;
pub type FormedRegionNode = RegionNode<FormedRegionArtifact>;

/// Every kernel node produces one dispatch. Count repeated uses of the
/// same image independently and exclude host protocol nodes.
fn kernel_launch_count(artifact: &CompiledArtifact) -> usize {
    artifact.step_graph().nodes().iter()
        .filter(|node| matches!(node, StepNode::Kernel(_)))
        .count()
}

impl CompiledRegionNode {
    pub fn kernel_launch_count(&self) -> usize {
        kernel_launch_count(&self.artifact)
    }
}

impl FormedRegionNode {
    pub fn kernel_launch_count(&self) -> usize {
        kernel_launch_count(self.formed.prepared().artifact())
    }
}

/// Search owns the selected alternatives, layouts and fences. A region
/// carries only its binding to the corresponding stage artifact.
pub struct RegionStepPlan<A> {
    pub search_result: GlobalPartitionSearchResult,
    pub logical_scratch_slots: Vec<LogicalScratchSlotDesc>,
    pub regions: Vec<RegionNode<A>>,
}

pub type CompiledRegionStepPlan = RegionStepPlan<CompiledRegionArtifact>;
pub type FormedRegionStepPlan = RegionStepPlan<FormedRegionArtifact>;

impl<A> RegionStepPlan<A> {
    pub fn partition_plan(&self) -> &PartitionPlan {
        &self.search_result.plan
    }

    pub fn cache_hits(&self) -> usize {
        self.regions.iter().filter(|region| region.cache_hit).count()
    }

    pub fn cache_misses(&self) -> usize {
        self.regions.len() - self.cache_hits()
    }
}

impl FormedRegionStepPlan {
    pub fn kernel_launch_count(&self) -> usize {
        self.regions.iter().map(FormedRegionNode::kernel_launch_count).sum()
    }
}

#[derive(Debug)]
pub enum RegionBuildError {
    Compose(RegionComposeError),
    Schedule(ScheduleError),
    Partition(seismic_schedule::planning::PartitionError),
}

impl std::fmt::Display for RegionBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compose(e) => write!(f, "region compose error: {e}"),
            Self::Schedule(e) => write!(f, "region schedule error: {e:?}"),
            Self::Partition(e) => write!(f, "region partition error: {e}"),
        }
    }
}

impl std::error::Error for RegionBuildError {}

impl From<RegionComposeError> for RegionBuildError {
    fn from(e: RegionComposeError) -> Self {
        Self::Compose(e)
    }
}

impl From<ScheduleError> for RegionBuildError {
    fn from(e: ScheduleError) -> Self {
        Self::Schedule(e)
    }
}

impl From<seismic_schedule::planning::PartitionError> for RegionBuildError {
    fn from(e: seismic_schedule::planning::PartitionError) -> Self {
        Self::Partition(e)
    }
}

/// Step-graph builder that partitions adjacent entries into fusible regions,
/// derives logical scratch descriptors ONLY for post-partition materialized boundaries,
/// composes each region with canonical `0..N` local instance numbering, and caches
/// compiled regions structurally across repeated transformer blocks.
#[derive(Default)]
pub struct RegionStepGraphBuilder {
    ops: Vec<RegionStepOpSpec>,
}

impl RegionStepGraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_op(&mut self, op: RegionStepOpSpec) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        idx
    }

    /// Execute the single-pass Wave 2 pipeline:
    /// 1. Partition step-graph ops FIRST (`partition_step_dag`).
    /// 2. Derive logical scratch descriptors ONLY for post-partition boundary buffers.
    /// 3. Compose each partitioned region (`compose_region`), check `cache` by
    ///    sound `(ComposedRegionCacheKey, options_digest)`, and schedule ONCE on miss.
    pub fn build(
        &self,
        device_spec: &DeviceSpec,
        options: &ScheduleProgramOptions,
        cache: &mut RegionCompileCache,
    ) -> Result<CompiledRegionStepPlan, RegionBuildError> {
        self.build_with_context(
            device_spec,
            options,
            ComposedSearchContext::default(),
            cache,
        )
    }

    /// Execute the single-pass Wave 2 pipeline with explicit [`DeviceSpec`] and
    /// authorized [`PairwiseLinks`] propagated into the unified composed-span
    /// search.
    pub fn build_with_context(
        &self,
        device_spec: &DeviceSpec,
        options: &ScheduleProgramOptions,
        search_ctx: ComposedSearchContext<'_>,
        cache: &mut RegionCompileCache,
    ) -> Result<CompiledRegionStepPlan, RegionBuildError> {
        let dag_nodes = step_nodes(&self.ops);
        let Selection { search_result, winning_realizations, .. } = partition_via_composed_frontiers(
            SearchPurpose::default(),
            &dag_nodes,
            device_spec,
            options,
            search_ctx,
            None,
            |idx| &self.ops[idx].bindings,
            |node_indices, elided_values, _| {
                compose_op_specs_span(&self.ops, node_indices, elided_values, device_spec, &options.precision).map(Arc::new)
            },
        )?.complete();
        let logical_scratch_slots =
            logical_scratch_slots_from_plan(&search_result.plan);

        let mut regions = Vec::with_capacity(search_result.plan.regions.len());

        for (group, chosen) in search_result.plan.regions.iter().zip(winning_realizations) {
            let entry_names: Vec<String> = group
                .node_indices
                .iter()
                .map(|&node_idx| self.ops[node_idx].entry_name.clone())
                .collect();
            let composed = chosen.realization.to_arc();
            let cache_key = composed.cache_key.clone();
            let region_options = scoped_region_options(
                options, self.ops.len(), &group.node_indices, |idx| &self.ops[idx].bindings,
            );
            let options = &region_options;
            let winning = search_result.winning_execution(group.region_idx);
            let region_resolved_digest = scoped_workload_digest(
                resolved_plan_digest(&winning),
                &group.node_indices,
                search_ctx.history_tokens.unwrap_or(&BTreeMap::new()),
                search_ctx.scan_visits.unwrap_or(&BTreeMap::new()),
            );
            let region_digest = region_cache_digest(
                device_spec,
                options,
                &[],
                region_resolved_digest,
            );

            let (artifact, protocol_graph, hit) =
                if let Some(cached) = cache.get(&cache_key, region_digest) {
                    (Arc::clone(&cached.artifact), cached.protocol_graph.clone(), true)
                } else {
                    let (artifact, _lowered, protocol_graph) =
                        chosen.verified.build_artifact(&composed.program, &winning, device_spec)?;
                    let artifact = Arc::new(artifact);
                    cache.insert(
                        cache_key.clone(),
                        region_digest,
                        CompiledRegionPayload {
                            artifact: Arc::clone(&artifact),
                            protocol_graph: protocol_graph.clone(),
                        },
                    );
                    (artifact, protocol_graph, false)
                };
            regions.push(RegionNode {
                region_idx: group.region_idx,
                entry_names,
                cache_key,
                cache_hit: hit,
                payload: CompiledRegionArtifact {
                    composed: Arc::unwrap_or_clone(composed),
                    artifact,
                    protocol_graph,
                },
            });
        }

        Ok(CompiledRegionStepPlan {
            search_result,
            logical_scratch_slots,
            regions,
        })
    }
}

fn logical_scratch_slots_from_plan(
    partition_plan: &PartitionPlan,
) -> Vec<LogicalScratchSlotDesc> {
    let mut slots = Vec::with_capacity(partition_plan.scratch_backings.len());
    for backing in &partition_plan.scratch_backings {
        let aligned = align_up_256(backing.byte_size.max(1));
        slots.push(LogicalScratchSlotDesc {
            value_id: backing.value_id,
            byte_len: aligned,
            align_bytes: 256,
            dtype: backing.dtype,
            repr: backing.repr,
            producer_region: backing.producer_region,
            consumer_regions: backing.consumer_regions.clone(),
        });
    }
    slots
}

// ---------------------------------------------------------------------------
// High-Level Decoupled Region-Forming API (No `seismic-loop-ir` in Callers)
// ---------------------------------------------------------------------------

/// High-level wiring of one named tensor port on an entry submitted to
/// [`build_formed_regions_for_device`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionPortWire {
    /// Region-external buffer (model weight, persistent state, or step I/O).
    /// Two entries in the same region that specify the exact same `name` alias
    /// the same external tensor parameter.
    External {
        name: String,
        is_mut: bool,
        escaped_external: bool,
        has_external_state_effect: bool,
    },
    /// Logical intermediate scratch wire connecting a producer entry to one or
    /// more consumer entries in the step graph.
    Intermediate {
        value_id: RegionValueId,
        is_producer: bool,
        byte_size: u64,
        escaped_external: bool,
        has_implicit_or_inverse_consumer: bool,
        has_external_state_effect: bool,
    },
}

/// High-level source-based operator entry submitted to [`build_formed_regions_for_device`].
///
/// Keeps `magnitude-executor` completely decoupled from `seismic-loop-ir` and
/// `seismic-operand`: lifting happens inside `seismic-runtime`.
#[derive(Clone, Debug)]
pub struct RegionEntrySourceSpec<S = &'static str> {
    pub source: S,
    pub entry_name: String,
    pub bindings: StagedBindings,
    pub precision: PrecisionContract,
    /// Explicit port wirings (`(orig_port_name, wire)`). Any present tensor port
    /// omitted from this list is automatically wired as a disjoint canonical
    /// external port (`e{local_idx}_{port_name}` for multi-entry regions, or
    /// `{port_name}` for singletons). Returned leaves use [`result_port_name`]
    /// in schema order and escape as writable ports unless explicitly wired
    /// to an intermediate as its producer.
    pub port_wires: Vec<(String, RegionPortWire)>,
    pub barrier_flags: OpBarrierFlags,
    pub shared_input_key: Option<String>,
    pub parallel_domain: ParallelDomainSummary,
    pub resource_estimate: EntryResourceEstimate,
}

impl<S: AsRef<str>> RegionEntrySourceSpec<S> {
    /// Check the entry and its original wiring before any region has been
    /// chosen. The source lift is cached under its full specialization.
    /// Returns whether every dimension is already fixed. Even then, only
    /// the opened search can admit the resulting implementation.
    pub fn prepare_contract(&self, precision: &PrecisionContract) -> Result<bool, CompilationError> {
        let contract = super::super::compile::EntryContract::new(
            self.source.as_ref(), &self.entry_name, &self.bindings,
            &self.precision.intersect(precision),
        )?;
        source_ports(self, contract.lifted())?;
        Ok(contract.is_static())
    }
}

/// Select a single-device plan without opening or issuing its kernels.
/// Supply the unfused step graph in entry order for a declared step, or
/// `None` for standalone entries. Visible history is keyed by entry
/// position in that same order, independent of the step node IDs. A missing
/// entry means unknown history. This never specializes a symbolic extent.
/// Any conversion in the conditional quote belongs to an admitted region.
pub fn plan_region_entries<'a, S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    target: impl Into<PlanningTarget<'a>>,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    graph: Option<&ComposedStepGraph>,
) -> Result<GlobalPartitionSearchResult, CompilationError> {
    plan_region_entries_with_scan_visits(
        entries,
        regime,
        batch_m,
        target,
        precision,
        history_tokens,
        &BTreeMap::new(),
        graph,
    )
}

/// Select a single-device plan carrying both attention KV [`ObservedHistory`](seismic_measure::pricing::ObservedHistory)
/// and type-distinct ragged recurrent [`RecurrentScanVisits`](seismic_measure::pricing::RecurrentScanVisits).
/// Reusable static-span admission & `PlanGraph` cache for repeated
/// `quote_region_entries_cached` queries across varying KV histories at the
/// same row class.
#[derive(Default)]
pub(crate) struct QuoteAdmissions(Admissions);

#[allow(clippy::too_many_arguments)]
pub fn plan_region_entries_with_scan_visits<'a, S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    target: impl Into<PlanningTarget<'a>>,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: &BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
    graph: Option<&ComposedStepGraph>,
) -> Result<GlobalPartitionSearchResult, CompilationError> {
    let target = target.into();
    let objective = match target {
        PlanningTarget::Calibrated(_) => SearchObjective::Optimize,
        PlanningTarget::Unpriced(_) => SearchObjective::Qualify,
    };
    let (_, _, plan) = plan_for_regime_with_scan_visits(
        SearchPurpose { objective, ..SearchPurpose::default() },
        entries,
        regime,
        batch_m,
        target,
        precision,
        None,
        history_tokens,
        scan_visits,
        graph,
    )?;
    Ok(plan.selection.complete().search_result)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_region_entries_with_scan_visits_cached<'a, S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    target: impl Into<PlanningTarget<'a>>,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: &BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
    graph: Option<&ComposedStepGraph>,
    cache: &mut QuoteAdmissions,
) -> Result<GlobalPartitionSearchResult, CompilationError> {
    let target = target.into();
    let objective = match target {
        PlanningTarget::Calibrated(_) => SearchObjective::Optimize,
        PlanningTarget::Unpriced(_) => SearchObjective::Qualify,
    };
    let use_admissions = objective == SearchObjective::Optimize
        && graph.is_some()
        && (!history_tokens.is_empty() || !scan_visits.is_empty());
    let (_, _, plan) = plan_for_regime_with_scan_visits(
        SearchPurpose {
            objective,
            admissions: use_admissions.then_some(&mut cache.0),
            ..SearchPurpose::default()
        },
        entries,
        regime,
        batch_m,
        target,
        precision,
        None,
        history_tokens,
        scan_visits,
        graph,
    )?;
    let selected = plan.selection.complete();
    if use_admissions {
        let selected_keys: HashSet<&ComposedRegionCacheKey> = selected
            .winning_realizations
            .iter()
            .map(|r| &r.realization.as_composed().cache_key)
            .collect();
        retain_static_admissions(&mut cache.0, &selected_keys);
    }
    Ok(selected.search_result)
}

/// Compiled `#2` runner-up witness returned by coupled S5 joint search at the
/// runtime boundary.
pub struct CoupledRunnerUpPlan {
    pub plan: PartitionPlan,
    pub dag: seismic_schedule::planner::DagPlanCandidate,
    pub cost: seismic_schedule::planner::DagCriticalPathCost,
    pub executions: Vec<seismic_schedule::planning::partition::WinningRegionExecution>,
    pub regions: Vec<RegionNode<CompiledRegionArtifact>>,
}

/// Certified result of coupled collective / staging S5 joint search at the
/// `seismic-runtime` boundary, carrying the compiled winning executable,
/// independently verified [`JointFactoredProof`](seismic_schedule::planning::partition::JointFactoredProof),
/// and compiled `#2` runner-up witness.
pub struct CoupledRegionStepPlan {
    pub compiled: CompiledRegionStepPlan,
    pub runner_up: Option<CoupledRunnerUpPlan>,
}

impl CoupledRegionStepPlan {
    /// Return the verified S5 factored joint search proof attached by the
    /// production scheduler.
    pub fn joint_proof(&self) -> &seismic_schedule::planning::partition::JointFactoredProof {
        self.compiled
            .search_result
            .joint_proof
            .as_ref()
            .expect("invariant violation: CoupledRegionStepPlan must carry JointFactoredProof")
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_source_region_nodes<S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    device_spec: &DeviceSpec,
    options: &ScheduleProgramOptions,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: &BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
    groups: &[seismic_schedule::planning::FusedRegionGroup],
    executions: &[seismic_schedule::planning::partition::WinningRegionExecution],
    realizations: Vec<SelectedRegionRealization>,
    cache: &mut RegionCompileCache,
) -> Result<Vec<RegionNode<CompiledRegionArtifact>>, CompilationError> {
    assert_eq!(groups.len(), executions.len());
    assert_eq!(groups.len(), realizations.len());
    let mut regions = Vec::with_capacity(groups.len());
    for ((group, winning), chosen) in groups.iter().zip(executions).zip(realizations) {
        let entry_names: Vec<String> = group
            .node_indices
            .iter()
            .map(|&node_idx| entries[node_idx].entry_name.clone())
            .collect();
        let composed = chosen.realization.to_arc();
        let cache_key = composed.cache_key.clone();
        let region_options = scoped_region_options(
            options,
            entries.len(),
            &group.node_indices,
            |idx| &entries[idx].bindings,
        );
        let region_resolved_digest = scoped_workload_digest(
            resolved_plan_digest(winning),
            &group.node_indices,
            history_tokens,
            scan_visits,
        );
        let region_digest = region_cache_digest(
            device_spec,
            &region_options,
            &[],
            region_resolved_digest,
        );
        let (artifact, protocol_graph, hit) =
            if let Some(cached) = cache.get(&cache_key, region_digest) {
                (Arc::clone(&cached.artifact), cached.protocol_graph.clone(), true)
            } else {
                let (artifact, _lowered, protocol_graph) = chosen
                    .verified
                    .build_artifact(&composed.program, winning, device_spec)
                    .map_err(CompilationError::Schedule)?;
                let artifact = Arc::new(artifact);
                cache.insert(
                    cache_key.clone(),
                    region_digest,
                    CompiledRegionPayload {
                        artifact: Arc::clone(&artifact),
                        protocol_graph: protocol_graph.clone(),
                    },
                );
                (artifact, protocol_graph, false)
            };
        regions.push(RegionNode {
            region_idx: group.region_idx,
            entry_names,
            cache_key,
            cache_hit: hit,
            payload: CompiledRegionArtifact {
                composed: Arc::unwrap_or_clone(composed),
                artifact,
                protocol_graph,
            },
        });
    }
    Ok(regions)
}

/// Plan and compile a multi-entry step graph under coupled collective opening
/// and host-staging constraints via exact S5 factored joint search.
///
/// Asserts at the runtime boundary that the scheduler returned a verified
/// [`JointFactoredProof`](seismic_schedule::planning::JointFactoredProof),
/// compiles the winning executable regions, and compiles the `#2` runner-up
/// witness when a distinct runner-up exists.
#[allow(clippy::too_many_arguments)]
pub fn plan_coupled_region_entries<'a, S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    physics: &'a seismic_operand::DevicePhysics,
    precision: &PrecisionContract,
    collective_offers: &'a BTreeMap<usize, Vec<CollectiveRealization>>,
    coupling: &'a seismic_schedule::planning::partition::JointCouplingConfig,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: &BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
    graph: Option<&ComposedStepGraph>,
    cache: &mut RegionCompileCache,
) -> Result<CoupledRegionStepPlan, CompilationError> {
    let (_region_regime, options, plan) = plan_for_regime_with_scan_visits(
        SearchPurpose::default(),
        entries,
        regime,
        batch_m,
        PlanningTarget::Calibrated(physics),
        precision,
        Some(CollectivePlacement::Coupled {
            offers: collective_offers,
            coupling,
        }),
        history_tokens,
        scan_visits,
        graph,
    )?;
    let Selection {
        search_result,
        winning_realizations,
        challenger,
        ..
    } = plan.selection.complete();
    let proof = search_result
        .joint_proof
        .as_ref()
        .expect("invariant violation: coupled runtime search must attach JointFactoredProof");
    assert!(
        proof.verify_all_certificates(),
        "invariant violation: coupled runtime search returned unverified RayCoverCertificate"
    );
    let device_spec = physics.spec();
    let logical_scratch_slots = logical_scratch_slots_from_plan(&search_result.plan);
    let winning_executions: Vec<_> = search_result
        .plan
        .regions
        .iter()
        .map(|g| search_result.winning_execution(g.region_idx))
        .collect();
    let regions = compile_source_region_nodes(
        entries,
        device_spec,
        &options,
        history_tokens,
        scan_visits,
        &search_result.plan.regions,
        &winning_executions,
        winning_realizations,
        cache,
    )?;
    let runner_up = match challenger {
        Some(other) => {
            let (executions, realizations): (Vec<_>, Vec<_>) = other.regions.into_iter().unzip();
            let runner_regions = compile_source_region_nodes(
                entries,
                device_spec,
                &options,
                history_tokens,
                scan_visits,
                &other.plan.regions,
                &executions,
                realizations,
                cache,
            )?;
            Some(CoupledRunnerUpPlan {
                plan: other.plan,
                dag: other.dag,
                cost: other.cost,
                executions,
                regions: runner_regions,
            })
        }
        None => None,
    };
    Ok(CoupledRegionStepPlan {
        compiled: CompiledRegionStepPlan {
            search_result,
            logical_scratch_slots,
            regions,
        },
        runner_up,
    })
}

/// Exercise the numerical qualification selector on a declared step without
/// opening a device. No compiled body, loaded resource claim or issue authority
/// can escape this fixture.
#[cfg(feature = "fixtures")]
pub fn qualify_region_entries<S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    device_spec: &DeviceSpec,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    graph: Option<&ComposedStepGraph>,
) -> Result<(), CompilationError> {
    plan_for_regime(
        SearchPurpose { objective: SearchObjective::Qualify, ..Default::default() },
        entries, regime, batch_m, device_spec, precision, None, history_tokens, graph,
    ).map(|_| ())
}

/// Inspect emitted geometry and projected work for the exact cold witnesses.
/// Instruction counts refer to static source sites, never dynamic issue.
#[cfg(feature = "fixtures")]
pub fn inspect_qualification_census<S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    device_spec: &DeviceSpec,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    graph: Option<&ComposedStepGraph>,
) -> Result<String, CompilationError> {
    use std::fmt::Write as _;
    let (_region_regime, options, plan) = plan_for_regime(
        SearchPurpose { objective: SearchObjective::Qualify, ..Default::default() },
        entries, regime, batch_m, device_spec, precision, None, history_tokens, graph,
    )?;
    let Selection { search_result, winning_realizations, .. } = plan.selection.complete();
    let groups = &search_result.plan.regions;
    assert_eq!(groups.len(), winning_realizations.len());
    let mut shapes = BTreeMap::<String, usize>::new();
    for (group, chosen) in groups.iter().zip(winning_realizations) {
        let nodes = &group.node_indices;
        let winning = search_result.winning_execution(group.region_idx);
        let span = span_bindings_for_realization(
            &plan.sources, nodes, &group.elided_values, chosen.realization.to_arc(),
        );
        let scoped = scoped_region_options(
            &options, entries.len(), nodes, |idx| &entries[idx].bindings,
        ).with_precision(span.composed.program.precision.clone());
        let name = span.entry_names.join("__");
        // Auxiliary KV planes have ABI slots only in a fully bound region.
        let body = compile_region(
            &name, &span.composed, RegionImplementation::Scheduled(&winning, chosen.verified),
            &span.region_lifted_refs, &span.region_port_bindings,
            &ScopedRegionKnownDims::from_region_entries(entries, nodes).per_entry,
            device_spec, &scoped,
        )?;
        let prepared = body.prepare(
            &name, &span.region_lifted_refs[0].bindings, device_spec,
            Arc::new(super::super::ValidatedIndexCache::new()),
        );
        let artifact = prepared.artifact();
        let kernels = prepared.lowered_kernels();
        let mut scheduled = artifact.step_graph().nodes().iter().filter_map(|node| match node {
            StepNode::Kernel(kernel) => Some(kernel),
            _ => None,
        });
        assert_eq!(kernels.len(), winning.launch_units.len(), "{name}");
        for (unit, kernel) in winning.launch_units.iter().zip(kernels) {
            let dispatch = scheduled.next().expect("each witness emits a dispatch");
            let spec = &unit.launch_payload.physical_spec;
            let sites = ["ld.global", "st.global", "mma.sync", "fma.", "bar.sync", "shfl.sync", "bra "]
                .map(|op| kernel.source.text.matches(op).count());
            let row = format!(
                "{name}\t{}\t{}\t{}\t{:?}\t{:?}\t{}\t{}\t{:?}\t{}\t{}\t{}\t{:?}\t{:?}\t{sites:?}",
                unit.launch_index, unit.diagnostic_label, spec.id, dispatch.block(), dispatch.grid(),
                spec.subgroup_width, spec.is_symbolic(), spec.estimated_grid, spec.total_flops(),
                spec.global_bytes, spec.repeated_read_bytes,
                spec.instruction_demand.global_load_sector_bytes, spec.dynamic_barriers_per_cta,
            );
            *shapes.entry(row).or_default() += 1;
        }
        assert!(scheduled.next().is_none(), "{name}");
    }
    let mut report = String::from("CENSUS count entry launch label spec block grid subgroup symbolic estimated_grid flops global_bytes repeated_read_bytes load_sector_bytes barriers_per_cta static[ld,st,mma,fma,bar,shfl,bra]\n");
    for (row, count) in shapes {
        writeln!(report, "CENSUS\t{count}\t{row}").unwrap();
    }
    Ok(report)
}

/// True iff `missing` contains only work-envelope flags AND every flagged
/// workgroup barrier uncertainty carries a proven positive finite upper bound
/// (`EventDemand::Conditional(n)` with `n > 0`, never `Unresolved` or
/// `Conditional(0)`). Matches `DagPlanCandidate::has_sound_work_envelope`.
#[cfg(feature = "fixtures")]
fn dag_has_sound_work_envelope(
    dag: &seismic_schedule::planner::DagPlanCandidate,
    missing: seismic_measure::pricing::MissingServiceRates,
) -> bool {
    use seismic_measure::pricing::MissingServiceRates;
    use seismic_schedule::planner::EventDemand;
    if !missing.only_work_envelope() {
        return false;
    }
    if missing.contains(MissingServiceRates::BARRIER_COUNT)
        && dag.nodes.iter().any(|n| {
            !matches!(
                n.launch.dynamic_barriers_per_cta,
                EventDemand::Inapplicable | EventDemand::Exact(_)
            ) && !matches!(
                n.launch.dynamic_barriers_per_cta,
                EventDemand::Conditional(c) if c > 0
            )
        })
    {
        return false;
    }
    if missing.contains(MissingServiceRates::SUBGROUP_BARRIER_COUNT)
        && dag.nodes.iter().any(|n| {
            !matches!(
                n.launch.instruction_demand.subgroup_barriers,
                EventDemand::Inapplicable | EventDemand::Exact(_)
            ) && !matches!(
                n.launch.instruction_demand.subgroup_barriers,
                EventDemand::Conditional(c) if c > 0
            )
        })
    {
        return false;
    }
    true
}

/// Reconcile static codegen [`BarrierSites`] against every launch unit's
/// scheduled workgroup and subgroup barrier demand without requiring a live
/// GPU driver.
#[cfg(feature = "fixtures")]
fn verify_prepared_barrier_sites(
    device: &DeviceSpec,
    entry: &str,
    prepared: &crate::execution::PreparedCompiledKernel,
    units: &[ComposedLaunchUnit],
) -> Result<(), String> {
    use seismic_schedule::planner::EventDemand;
    if device.cpu_simd_lanes().is_some() || prepared.artifact().is_authored() {
        return Ok(());
    }
    let lowered = prepared.lowered_kernels();
    if lowered.len() != units.len() {
        return Err(format!(
            "{entry}: lowered kernel count ({}) != scheduled launch unit count ({})",
            lowered.len(),
            units.len(),
        ));
    }
    for (launch_idx, (kernel, unit)) in lowered.iter().zip(units.iter()).enumerate() {
        let Some(sites) = kernel.barrier_sites else {
            return Err(format!(
                "{entry} launch[{launch_idx}]: generated GPU kernel missing static BarrierSites"
            ));
        };
        let spec = &unit.launch_payload.physical_spec;
        if sites.workgroup_demand(spec.dynamic_barriers_per_cta) == EventDemand::Unresolved {
            return Err(format!(
                "{entry} launch[{launch_idx}]: BARRIER_COUNT reconciliation failed: sites={sites:?}, scheduled dynamic_barriers_per_cta={:?}",
                spec.dynamic_barriers_per_cta,
            ));
        }
        if sites.subgroup_demand(spec.instruction_demand.subgroup_barriers)
            == EventDemand::Unresolved
        {
            return Err(format!(
                "{entry} launch[{launch_idx}]: SUBGROUP_BARRIER_COUNT reconciliation failed: sites={sites:?}, scheduled subgroup_barriers={:?}",
                spec.instruction_demand.subgroup_barriers,
            ));
        }
    }
    Ok(())
}

/// Validate the actual ABI and launch limits on host-backed fixture tensors.
/// Inspection cannot issue kernels or contribute prices.
#[cfg(feature = "fixtures")]
#[allow(clippy::too_many_arguments)]
pub fn verify_qualification_bind(
    host: &Arc<crate::api::device::DeviceInner>,
    device: &DeviceSpec,
    source: &str,
    entry: &str,
    bindings: &StagedBindings,
    precision: &PrecisionContract,
    regime: RowRegime,
    args: &crate::execution::dispatch::DispatchArgs<'_>,
    history_tokens: Option<&seismic_measure::pricing::ObservedHistory>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
    fixed_exact: bool,
) -> Result<(), String> {
    let options = regime.entry_options(device, bindings, precision).map_err(|e| e.to_string())?;
    let mut request = EntryRequest::new(source, entry, bindings, precision, device, &options);
    request.history_tokens = history_tokens.cloned();
    request.scan_visits = scan_visits.cloned();
    let index_cache = crate::execution::dispatch::device_index_cache(host);

    // Audit the full calibrated menu across ALL targets (CUDA, Metal, Vulkan,
    // CPU) with a complete synthetic census, matching production formation
    // (`SearchObjective::Qualify` for `FixedExactUnranked` utilities like
    // `repack_weight`/`import_dense`, `SearchObjective::Optimize` for all
    // served decoder entries), verifying authorization, sound work envelopes,
    // static BarrierSites reconciliation, and offline bind/launch limits.
    let physics = device
        .calibrate_fixture(|svc| {
            use seismic_operand::PhysicalService;
            Ok(if device.cpu_simd_lanes().is_some() {
                1.0
            } else {
                match svc {
                    PhysicalService::Matrix(_) => 142_000.0,
                    PhysicalService::VectorF32 => 35_600.0,
                    PhysicalService::DramRead => 1_792.0,
                    PhysicalService::L2Read => 5_400.0,
                    PhysicalService::WorkgroupMemory => 12_000.0,
                    PhysicalService::LoadStore => 10_000.0,
                    PhysicalService::WorkgroupBarrier => 25.0,
                    PhysicalService::SubgroupBarrier => 8.0,
                    PhysicalService::Launch => 500.0,
                    PhysicalService::GpuGroup
                    | PhysicalService::GpuFmaStep
                    | PhysicalService::GpuFmaWave => 1e6,
                    _ => 10_000.0,
                }
            })
        })
        .map_err(|e| e.to_string())?;
    let reconcile = device.limits().residency.reported().is_some();
    let mut replay = FormationReplay::default();
    let mut formed: HashMap<[u8; 32], Arc<[seismic_schedule::planner::FormedKernelResources]>> =
        HashMap::new();
    let mut resource_reports: HashMap<
        [u8; 32],
        Arc<[seismic_schedule::planner::FormedKernelResources]>,
    > = HashMap::new();
    let mut rounds = 0usize;
    let mut last_formed_diag: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let (opt_sources, opt_selection) = loop {
        rounds += 1;
        if rounds > 512 {
            return Err(format!(
                "{bindings:?} calibrated offline formation loop did not converge in {rounds} rounds (formed={}, resource_reports={})",
                formed.len(),
                resource_reports.len(),
            ));
        }
        let lookup = |_: &[usize],
                      composed: &ComposedRegion,
                      _: &ScheduleProgramOptions,
                      proposal: &RegionAlternative| {
            let key = realization_proposal_digest(composed, proposal);
            formed.get(&key).map(Ok).or_else(|| {
                realization_code_resource_proposal_digest(composed, proposal)
                    .and_then(|ck| resource_reports.get(&ck).map(Ok))
            })
        };
        let purpose = SearchPurpose {
            objective: if fixed_exact {
                SearchObjective::Qualify
            } else {
                SearchObjective::Optimize
            },
            replay: reconcile.then_some(&mut replay),
            loaded: reconcile.then_some(
                if formed.is_empty() && resource_reports.is_empty() {
                    ReportSource::Cold
                } else {
                    ReportSource::Deferred(&lookup)
                },
            ),
            ..Default::default()
        };
        let optimized = request
            .plan_on(PlanningTarget::Calibrated(&physics), purpose)
            .map_err(|e| {
                if last_formed_diag.is_empty() {
                    format!("{bindings:?} {e}")
                } else {
                    let diag: Vec<&str> = last_formed_diag.iter().take(8).map(String::as_str).collect();
                    format!("{bindings:?} {e} | formed_diag: [{}]", diag.join("; "))
                }
            })?;
        match optimized.selection {
            SearchProgress::Complete(selection) => break (optimized.sources, selection),
            SearchProgress::FormationRequired(decision) => {
                replay.request_with_cold_seed(&decision, Some(&physics), 1);
                let pending_batch: Vec<_> = replay.pending().collect();
                if pending_batch.is_empty() {
                    return Err(format!(
                        "{bindings:?} calibrated offline search requested formation with empty pending batch: {decision:?}"
                    ));
                }
                let before_total = formed.len() + resource_reports.len();
                for (nodes, _elided, witness) in pending_batch {
                    let composed = witness.realization.to_arc();
                    let execution = witness.restore().into_execution(0, nodes.to_vec());
                    let verified = witness.verified;
                    let digest = realization_resolved_digest(&composed, &execution);
                    let code_key = realization_code_resource_resolved_digest(&composed, &execution);
                    let span = span_bindings_for_realization(
                        &optimized.sources,
                        &nodes,
                        &[],
                        Arc::clone(&composed),
                    );
                    let compiled = request
                        .compile(&span, RegionImplementation::Scheduled(&execution, verified.materialize()))
                        .map_err(|e| format!("{bindings:?} formation compile failed: {e}"))?;
                    let prepared = compiled.prepare(entry, bindings, device, Arc::clone(&index_cache));
                    let is_authored = prepared.artifact().is_authored();
                    let lowered = prepared.lowered_kernels();
                    let reports: Arc<[seismic_schedule::planner::FormedKernelResources]> =
                        execution
                            .launch_units
                            .iter()
                            .enumerate()
                            .map(|(li, u)| {
                                let emission = if is_authored {
                                    seismic_schedule::planner::BarrierEmission::Opaque
                                } else {
                                    let sites = lowered
                                        .get(li)
                                        .and_then(|k| k.barrier_sites)
                                        .unwrap_or_default();
                                    let spec = &u.launch_payload.physical_spec;
                                    let wg_ok = sites.workgroup_demand(spec.dynamic_barriers_per_cta)
                                        != seismic_schedule::planner::EventDemand::Unresolved;
                                    let sg_ok = sites.subgroup_demand(spec.instruction_demand.subgroup_barriers)
                                        != seismic_schedule::planner::EventDemand::Unresolved;
                                    if !wg_ok || !sg_ok || !spec.instruction_demand.unresolved.is_empty() {
                                        last_formed_diag.insert(format!(
                                            "u[{li}]={} sites={sites:?} wg={:?} sg={:?} unres={:?}",
                                            spec.id,
                                            spec.dynamic_barriers_per_cta,
                                            spec.instruction_demand.subgroup_barriers,
                                            spec.instruction_demand.unresolved,
                                        ));
                                    }
                                    seismic_schedule::planner::BarrierEmission::Generated(sites)
                                };
                                let (static_shared_bytes, dynamic_shared_bytes) = lowered
                                    .get(li)
                                    .map_or((u.launch_payload.physical_spec.smem_bytes, 0), |k| {
                                        (
                                            k.static_smem_bytes
                                                .max(u.launch_payload.physical_spec.smem_bytes),
                                            k.dynamic_smem_bytes,
                                        )
                                    });
                                let total_emitted_smem =
                                    static_shared_bytes.saturating_add(dynamic_shared_bytes);
                                if total_emitted_smem > 0
                                    && u.launch_payload.physical_spec.workgroup_traffic.is_none()
                                {
                                    let spec = &u.launch_payload.physical_spec;
                                    last_formed_diag.insert(format!(
                                        "u[{li}]={} smem_mismatch(emitted={total_emitted_smem} sched={} wt=None)",
                                        spec.id,
                                        spec.smem_bytes,
                                    ));
                                }
                                seismic_schedule::planner::FormedKernelResources {
                                    emission,
                                    block_threads: u.launch_payload.physical_spec.block_threads,
                                    max_blocks_per_sm: std::num::NonZeroU32::new(4).unwrap(),
                                    registers_per_thread: 64,
                                    static_shared_bytes,
                                    dynamic_shared_bytes,
                                    local_bytes_per_thread: 0,
                                }
                            })
                            .collect();
                    if let Some(ck) = code_key {
                        resource_reports.insert(ck, Arc::clone(&reports));
                    }
                    formed.insert(digest, reports);
                }
                if formed.len() + resource_reports.len() == before_total {
                    return Err(format!(
                        "{bindings:?} calibrated offline formation loop stalled at round {rounds} (formed={}, resource_reports={})",
                        formed.len(),
                        resource_reports.len(),
                    ));
                }
            }
        }
    };
    if fixed_exact {
        assert!(
            opt_selection.search_result.is_qualification(),
            "fixed exact qualification bind must run under SearchObjective::Qualify"
        );
    } else {
        authorize_selection(&opt_selection.search_result).map_err(|e| {
            if last_formed_diag.is_empty() {
                format!("{bindings:?} {e}")
            } else {
                let diag: Vec<&str> = last_formed_diag.iter().take(8).map(String::as_str).collect();
                format!(
                    "{bindings:?} {e} | formed_diag: [{}]",
                    diag.join("; ")
                )
            }
        })?;
        let opt_missing = opt_selection.search_result.winning_cost.service_load.missing;
        if !opt_missing.is_empty()
            && !dag_has_sound_work_envelope(&opt_selection.search_result.winning_dag, opt_missing)
        {
            let details: Vec<String> = opt_selection
                .search_result
                .winning_region_alternative(0)
                .launch_units
                .iter()
                .enumerate()
                .filter_map(|(i, u)| {
                    let s = &u.launch_payload.physical_spec;
                    let has_issue = !s.instruction_demand.unresolved.is_empty()
                        || !matches!(s.dynamic_barriers_per_cta, seismic_schedule::planner::EventDemand::Exact(_))
                        || !matches!(s.instruction_demand.subgroup_barriers, seismic_schedule::planner::EventDemand::Exact(_));
                    has_issue.then(|| {
                        format!(
                            "unit[{i}] id={} unresolved={:?} wg_bar={:?} sg_bar={:?}",
                            s.id,
                            s.instruction_demand.unresolved,
                            s.dynamic_barriers_per_cta,
                            s.instruction_demand.subgroup_barriers,
                        )
                    })
                })
                .collect();
            return Err(format!(
                "{bindings:?} calibrated selection has unsound missing service rates: {opt_missing:?} ({})",
                details.join("; ")
            ));
        }
    }
    let [opt_chosen]: [_; 1] = opt_selection.winning_realizations.try_into()
        .expect("one entry produces exactly one region");
    let opt_execution = opt_selection.search_result.winning_execution(0);
    let opt_span = span_bindings_for_realization(&opt_sources, &[0], &[], opt_chosen.realization.to_arc());
    let opt_compiled = request.compile(&opt_span, RegionImplementation::Scheduled(&opt_execution, opt_chosen.verified))
        .map_err(|e| format!("{bindings:?} {e}"))?;
    let opt_prepared = opt_compiled.prepare(entry, bindings, device, Arc::clone(&index_cache));
    if !fixed_exact {
        verify_prepared_barrier_sites(
            device,
            entry,
            &opt_prepared,
            &opt_selection.search_result.winning_region_alternative(0).launch_units,
        ).map_err(|e| format!("{bindings:?} {e}"))?;
    }
    let opt_inspected = form_prepared(FormationTarget::Inspection, opt_prepared)
        .map_err(|e| format!("{bindings:?} {e}"))?;
    crate::execution::dispatch::verify_bind_and_launch_limits_offline(host, device, &opt_inspected, args)
        .map_err(|e| format!("{bindings:?} {e}"))?;

    let selected = request.plan(SearchPurpose {
        objective: SearchObjective::Qualify,
        ..Default::default()
    }).map_err(|e| e.to_string())?;
    let [chosen]: [_; 1] = selected.selection.winning_realizations.try_into()
        .expect("one entry produces exactly one region");
    let execution = selected.selection.search_result.winning_execution(0);
    let span = span_bindings_for_realization(&selected.sources, &[0], &[], chosen.realization.to_arc());
    let compiled = request.compile(&span, RegionImplementation::Scheduled(&execution, chosen.verified))
        .map_err(|e| e.to_string())?;
    let prepared = compiled.prepare(
        // The host owns the fixture tensors and the generation of their
        // optional-index observations. A fresh cache cannot attest them.
        entry, bindings, device, index_cache,
    );
    if !fixed_exact {
        verify_prepared_barrier_sites(
            device,
            entry,
            &prepared,
            &selected.selection.search_result.winning_region_alternative(0).launch_units,
        )?;
    }
    let inspected = form_prepared(FormationTarget::Inspection, prepared).map_err(|e| e.to_string())?;
    crate::execution::dispatch::verify_bind_and_launch_limits_offline(host, device, &inspected, args)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Replay a single fully bound projection against a measured opening.
/// No history-consuming nodes participate in this standalone projection.
#[cfg(feature = "fixtures")]
pub fn measured_projection_report(
    entry: &RegionEntrySourceSpec,
    regime: RowRegime,
    rows: u32,
    physics: &seismic_operand::DevicePhysics,
) -> Result<String, CompilationError> {
    measured_step_report(std::slice::from_ref(entry), regime, rows, physics,
        &entry.precision, &BTreeMap::new(), None)
}

/// Measure only the calibrated optimizer, excluding header parsing, workload
/// reconstruction, formatting, code generation and device opening.
#[cfg(feature = "fixtures")]
pub fn measured_step_report(
    entries: &[RegionEntrySourceSpec],
    regime: RowRegime,
    capacity: u32,
    physics: &seismic_operand::DevicePhysics,
    precision: &PrecisionContract,
    history: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    graph: Option<&ComposedStepGraph>,
) -> Result<String, CompilationError> {
    use seismic_schedule::planner::{DecisionOutcome, PlanObligation};
    let started = std::time::Instant::now();
    let search = plan_region_entries(
        entries, regime, capacity, PlanningTarget::Calibrated(physics), precision, history, graph,
    )?;
    let elapsed = started.elapsed();
    assert!(!search.is_qualification() && !search.is_experiment());
    let mut report = format!("decision={:?} stats={:?} optimize={elapsed:?}",
        authorize_selection(&search), search.stats);
    if let DecisionOutcome::NeedsEvidence(gaps) = search.decision.outcome() {
        for gap in gaps {
            match gap {
                PlanObligation::Unpriced { plans, missing } => report.push_str(&format!(
                    "\nUNPRICED missing={missing:?} ranges={} first={:?}", plans.len(),
                    plans.first().and_then(|p| p.observations().next())
                )),
                other => report.push_str(&format!("\nOBLIGATION {other:?}")),
            }
        }
    }
    if graph.is_some() {
        return Ok(report);
    }
    for unit in search.winning_execution(0).launch_units {
        let work = unit.launch_payload.physical_spec;
        report.push_str(&format!("\n{} grid={:?} threads={}", work.id, work.estimated_grid, work.block_threads));
    }
    Ok(report)
}

/// Exercise the entire cold optimized search with fixture rates. Targets
/// requiring driver reports start with every body unformed, exactly as on
/// the first pass of a fresh opening. Neither a plan nor a price escapes.
#[cfg(feature = "fixtures")]
pub fn optimize_region_entries<S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    device_spec: &DeviceSpec,
    precision: &PrecisionContract,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    graph: Option<&ComposedStepGraph>,
) -> Result<String, CompilationError> {
    let physics = device_spec.calibrate_fixture(|_| Ok(1.0)).expect("controlled service fixture");
    let reconcile = device_spec.limits().residency.reported().is_some();
    let mut replay = FormationReplay::default();
    let purpose = SearchPurpose {
        objective: SearchObjective::Optimize,
        replay: reconcile.then_some(&mut replay),
        loaded: reconcile.then_some(ReportSource::Cold),
        ..Default::default()
    };
    let (_, _, plan) = plan_for_regime(
        purpose, entries, regime, batch_m, PlanningTarget::Calibrated(&physics),
        precision, None, history_tokens, graph,
    )?;
    let search = match &plan.selection {
        SearchProgress::Complete(selection) => &selection.search_result,
        SearchProgress::FormationRequired(decision) => {
            let pending: usize = replay.spans.values().map(|s| s.pending.len()).sum();
            let requests = decision.formation_requests().count();
            assert!(requests > 0 && requests <= pending);
            return Ok(format!(
                "controlled rates, unresolved=true, {} entries, {pending} pending formations, {requests} requested",
                entries.len(),
            ));
        }
    };
    assert!(!search.is_qualification());
    let pending: usize = replay.spans.values().map(|s| s.pending.len()).sum();
    let status = match search.decision.outcome() {
        seismic_schedule::planner::DecisionOutcome::NeedsEvidence(_) => {
            let reason = authorize_selection(search)
                .expect_err("incomplete service evidence must prevent issue");
            format!("unresolved=true, {reason:?}")
        }
        _ => {
            authorize_selection(search)?;
            "unresolved=false".to_owned()
        }
    };
    Ok(format!(
        "controlled rates, {status}, {} entries, {} regions, {} launches, {} pending formations, {:?}",
        entries.len(), search.region_count, search.total_launch_count, pending, search.stats,
    ))
}

fn dispatch_regime(regime: RowRegime, batch_m: u32) -> RegionDispatchRegime {
    match regime {
        RowRegime::Decode => RegionDispatchRegime::Decode { batch_m },
        RowRegime::Verify => RegionDispatchRegime::Verify { batch_m },
        RowRegime::Prefill => RegionDispatchRegime::Prefill { batch_m },
        RowRegime::General => RegionDispatchRegime::General,
    }
}

/// Return every admitted alternative paired with its exact composed realization
/// `Arc<ComposedRegion>` (preserving multi-realization provenance).
#[cfg(test)]
pub(crate) fn inspect_entry_realization_alternatives<S: AsRef<str>>(
    entry: &RegionEntrySourceSpec<S>,
    regime: RowRegime,
    batch_m: u32,
    device_spec: &DeviceSpec,
) -> Result<(ScheduleProgramOptions, Vec<(Arc<ComposedRegion>, RegionAlternative)>), CompilationError> {
    let mut replay = FormationReplay::default();
    let (_dispatch, options, _plan) = plan_for_regime(
        SearchPurpose { objective: SearchObjective::Qualify, replay: Some(&mut replay), ..Default::default() },
        std::slice::from_ref(entry), regime, batch_m, device_spec, &entry.precision,
        None, &BTreeMap::new(), None,
    )?;
    let alternatives = replay.spans.values().next().expect("one entry")
        .iter().map(|w| (w.realization.to_arc(), w.restore())).collect();
    Ok((options, alternatives))
}

/// The production arena can retain just one winner. Use its replay
/// observer for tests that inspect other admitted split counts as well.
/// Fails closed if the entry spans multiple composed realizations (call
/// [`inspect_entry_realization_alternatives`] instead).
#[cfg(test)]
pub(crate) fn inspect_entry_alternatives<S: AsRef<str>>(
    entry: &RegionEntrySourceSpec<S>,
    regime: RowRegime,
    batch_m: u32,
    device_spec: &DeviceSpec,
) -> Result<(ComposedRegion, ScheduleProgramOptions, Vec<RegionAlternative>), CompilationError> {
    let (options, paired) = inspect_entry_realization_alternatives(entry, regime, batch_m, device_spec)?;
    let first = paired.first().map(|(c, _)| Arc::clone(c)).ok_or_else(|| {
        CompilationError::Schedule(ScheduleError::PlanBuild {
            detail: "inspect_entry_alternatives: no admitted alternatives".into(),
        })
    })?;
    assert!(
        paired.iter().all(|(c, _)| same_composed_source(c, &first)),
        "inspect_entry_alternatives cannot erase multi-realization provenance; use inspect_entry_realization_alternatives"
    );
    let alternatives = paired.into_iter().map(|(_, ra)| ra).collect();
    Ok((Arc::unwrap_or_clone(first), options, alternatives))
}

fn plan_for_regime<'a, S: AsRef<str>>(
    purpose: SearchPurpose<'_>,
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    target: impl Into<PlanningTarget<'a>>,
    precision: &PrecisionContract,
    collective_links: Option<CollectivePlacement<'_>>,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    graph: Option<&ComposedStepGraph>,
) -> Result<(RegionDispatchRegime, ScheduleProgramOptions, SourcePlan<SearchProgress<Selection>>), CompilationError> {
    plan_for_regime_with_scan_visits(
        purpose,
        entries,
        regime,
        batch_m,
        target,
        precision,
        collective_links,
        history_tokens,
        &BTreeMap::new(),
        graph,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_for_regime_with_scan_visits<'a, S: AsRef<str>>(
    purpose: SearchPurpose<'_>,
    entries: &[RegionEntrySourceSpec<S>],
    regime: RowRegime,
    batch_m: u32,
    target: impl Into<PlanningTarget<'a>>,
    precision: &PrecisionContract,
    collective_links: Option<CollectivePlacement<'_>>,
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: &BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
    graph: Option<&ComposedStepGraph>,
) -> Result<(RegionDispatchRegime, ScheduleProgramOptions, SourcePlan<SearchProgress<Selection>>), CompilationError> {
    // This preparation supplies its own row capacity. Direct launches
    // may bind fewer active rows, so this is not a constant dimension.
    // A regime alone (e.g. Verify) does not specify that capacity.
    if batch_m == 0 {
        return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
            detail: "a prepared row class needs positive capacity".into(),
        }));
    }
    let target = target.into();
    let options = ScheduleProgramOptions::for_device(target.spec())
        .with_precision(precision.clone())
        .with_row_range(1..u64::from(batch_m) + 1);
    let region_regime = dispatch_regime(regime, batch_m);

    let context = ComposedSearchContext {
        history_tokens: Some(history_tokens),
        scan_visits: Some(scan_visits),
        inspection_target: None,
        collective_links,
    };
    let plan = plan_sources(
        purpose,
        entries,
        region_regime,
        target,
        &options,
        context,
        graph,
    )?;
    Ok((region_regime, options, plan))
}

/// Compile a graph from source-level [`RegionEntrySourceSpec`]s
/// directly to runnable [`FormedRegionNode`]s on `device`:
/// 1. Lift each entry (cached in-process).
/// 2. Partition FIRST (`partition_step_dag`) against the real opened [`DeviceSpec`].
/// 3. Derive logical scratch descriptors ONLY for post-partition materialized boundaries.
/// 4. Compose (`compose_region_for_device_spec`), check `cache` by
///    `(ComposedRegionCacheKey, options_digest)`, and on miss schedule ONCE, lower ONCE,
///    build multi-entry `DispatchLayout` (with folded `DispatchRegionBindings`), and
///    form ONCE into `Arc<FormedCompiledKernel>`.
pub fn build_formed_regions_for_device(
    device: &Arc<crate::api::device::DeviceInner>,
    entries: &[RegionEntrySourceSpec],
    regime: RowRegime,
    batch_m: u32,
    precision: &PrecisionContract,
    cache: &mut FormedRegionCompileCache,
) -> Result<FormedRegionStepPlan, CompilationError> {
    build_formed_regions_for_device_with_context(
        device,
        entries,
        regime,
        batch_m,
        precision,
        ComposedSearchContext::default(),
        cache,
        None,
    )
}

/// The candidate used for formation is also useful for inspection or a
/// paired experiment. Only the search that produced it can authorize issue.
fn authorize_selection(search: &GlobalPartitionSearchResult) -> Result<(), CompilationError> {
    search.decision.authorize(&search.winning_dag.id)
        .map_err(|detail| CompilationError::Schedule(ScheduleError::PlanBuild { detail }))
}

fn opening_objective(target: FormationTarget<'_>) -> SearchObjective {
    match target {
        FormationTarget::Opened(device) if device.is_qualification() => SearchObjective::Qualify,
        FormationTarget::Opened(device) if device.is_step_experiment() => SearchObjective::Experiment,
        _ => SearchObjective::Optimize,
    }
}

/// Explicit entry formation mode separating ordinary device-governed
/// formation from intentionally fixed, unranked exact-precision entries
/// (such as one-time weight-import `packing_bound`).
///
/// Private to `builder.rs` so `StepGraph`, `prepare_kernel`,
/// `prepare_measurement_kernel`, and `kernel_challenge` cannot construct
/// [`Self::FixedExactUnranked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryFormMode {
    /// Obey the opened device's own objective (`Optimize` / `Qualify` /
    /// `Experiment`) and authorization law.
    DeviceDefault,
    /// Unranked fixed-exact entry outside inference step graphs and floor
    /// claims: always runs `SearchObjective::Qualify`, never calls
    /// `authorize_selection`, never registers a ranked floor winner, and
    /// never writes qualification log entries on a non-qualification device.
    /// Constructible ONLY for [`PrecisionContract::Exact`].
    FixedExactUnranked,
}

impl EntryFormMode {
    fn fixed_exact(
        entry_name: &str,
        precision: &PrecisionContract,
    ) -> Result<Self, CompilationError> {
        if precision != &PrecisionContract::Exact {
            return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
                detail: format!(
                    "fixed exact entry `{entry_name}` requires PrecisionContract::Exact, got {precision:?}"
                ),
            }));
        }
        Ok(Self::FixedExactUnranked)
    }

    fn objective(self, target: FormationTarget<'_>) -> SearchObjective {
        match self {
            Self::DeviceDefault => opening_objective(target),
            Self::FixedExactUnranked => SearchObjective::Qualify,
        }
    }
}

fn authorize_opening(
    device: &crate::api::device::DeviceInner,
    search: &GlobalPartitionSearchResult,
) -> Result<(), CompilationError> {
    assert_eq!(device.is_step_experiment(), search.is_experiment(),
        "an experimental witness belongs only to an experimental opening");
    assert_eq!(device.is_qualification(), search.is_qualification(),
        "a search witness cannot cross opening objectives");
    if device.is_qualification() {
        return Ok(());
    }
    if device.is_step_experiment() {
        super::super::compile::validate_device_spec_floor(device.device_spec())?;
        return validate_measurement(device.device_spec(), search);
    }
    authorize_selection(search)
}

fn authorize_entry(
    device: &crate::api::device::DeviceInner,
    mode: EntryFormMode,
    search: &GlobalPartitionSearchResult,
) -> Result<(), CompilationError> {
    match mode {
        EntryFormMode::DeviceDefault => authorize_opening(device, search),
        EntryFormMode::FixedExactUnranked => {
            assert!(
                search.is_qualification(),
                "a fixed exact entry must run under SearchObjective::Qualify"
            );
            assert!(
                !search.is_experiment(),
                "a fixed exact entry cannot produce an experimental witness"
            );
            Ok(())
        }
    }
}

fn record_selection(
    device: &crate::api::device::DeviceInner,
    kernel: &FormedCompiledKernel,
    composed: &ComposedRegion,
    search: &GlobalPartitionSearchResult,
    region: usize,
    decision: Option<usize>,
) -> Result<Option<usize>, CompilationError> {
    let Some(log) = &device.qualification else { return Ok(None); };
    let choice = if let Some(decision) = decision {
        require_measurement_extents(kernel.prepared())?;
        let proposal = search.winning_region_alternative(region);
        Some(crate::execution::qualification::Choice {
            decision, region,
            witness: realization_proposal_digest(composed, proposal),
            loaded: format!("{:?}", proposal.launch_units.iter().map(|unit| &unit.loaded).collect::<Vec<_>>()),
        })
    } else { None };
    let id = log.register(device, kernel, search.winning_cost.service_load.missing.names(), choice);
    Ok(decision.map(|_| id))
}

/// Live formation always uses the opened device's calibrated snapshot.
/// An inspection target stops at emitted code and never receives live handles.
/// Both modes use the unfused graph in entry order when forming a declared step.
pub fn build_formed_regions_for_device_with_context(
    device: &Arc<crate::api::device::DeviceInner>,
    entries: &[RegionEntrySourceSpec],
    regime: RowRegime,
    batch_m: u32,
    precision: &PrecisionContract,
    search_ctx: ComposedSearchContext<'_>,
    cache: &mut FormedRegionCompileCache,
    graph: Option<&ComposedStepGraph>,
) -> Result<FormedRegionStepPlan, CompilationError> {
    if search_ctx.inspection_target.is_none()
        && matches!(search_ctx.collective_links, Some(CollectivePlacement::Inspection(..)))
    {
        return Err(CompilationError::Schedule(ScheduleError::PlanBuild {
            detail: "directed link estimates cannot authorize a live collective, supply an opened group".into(),
        }));
    }
    let (search_target, target, objective) = match search_ctx.inspection_target {
        Some(InspectionTarget::Optimize(physics)) => (
            PlanningTarget::Calibrated(physics),
            FormationTarget::Inspection,
            SearchObjective::Optimize,
        ),
        Some(InspectionTarget::Qualify(spec)) => (
            PlanningTarget::Unpriced(spec),
            FormationTarget::Inspection,
            SearchObjective::Qualify,
        ),
        None => {
            let opened = FormationTarget::Opened(device);
            (PlanningTarget::Calibrated(device.device_physics()), opened, opening_objective(opened))
        }
    };
    let device_spec = search_target.spec();
    let reconcile = matches!(target, FormationTarget::Opened(_))
        && device_spec.limits().residency.reported().is_some();
    let empty_history = BTreeMap::new();
    let empty_scan_visits = BTreeMap::new();
    let history_tokens = search_ctx.history_tokens.unwrap_or(&empty_history);
    let scan_visits = search_ctx.scan_visits.unwrap_or(&empty_scan_visits);
    if batch_m == 0 {
        return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
            detail: "a prepared row class needs positive capacity".into(),
        }));
    }
    let options = ScheduleProgramOptions::for_device(device_spec)
        .with_precision(precision.clone())
        .with_row_range(1..u64::from(batch_m) + 1);
    let region_regime = dispatch_regime(regime, batch_m);
    let effective_search_ctx = ComposedSearchContext {
        history_tokens: Some(history_tokens),
        scan_visits: Some(scan_visits),
        inspection_target: None,
        collective_links: search_ctx.collective_links,
    };
    // Prepare immutable lifted sources, StepOperatorNodes, and graph predecessors
    // ONCE before the formation/repricing loop so repeated rounds do zero
    // redundant lifting or source-port derivation.
    let prepared = {
        let _prep = crate::host_trace::device_phase(crate::host_trace::Phase::Plan,
            || device.device_id().to_string());
        prepare_sources_and_dag(entries, region_regime, &options.precision, false, graph)?
    };
    let mut first_misses = HashSet::new();
    let mut rejected = RegionCache::<RejectedLaunch>::new();
    let mut resource_reports = RegionCache::<
        Result<Arc<[seismic_schedule::planner::FormedKernelResources]>, RejectedLaunch>,
    >::new();
    let mut replay = FormationReplay::default();
    let mut denied = DeniedSelections::new();
    let mut threshold_repriced = RegionCache::<()>::new();
    let mut reprice_with_loaded = false;
    // A private feasibility search forms the selected body, retaining the
    // exact rejected assignment on retry. Only optimization prices rivals.
    let load_witness = reconcile && objective.canonical();
    // A history or recurrent scan-visit change requires a fresh global search.
    // Carry only immutable local admissions from the previous opened step. Even
    // on a hit the driver reports, pending ordinals and global ranks belong to this call.
    let previous = cache.admissions.take();
    let mut admissions = (objective == SearchObjective::Optimize
        && matches!(target, FormationTarget::Opened(_))
        && search_ctx.collective_links.is_none()
        && graph.is_some()
        && (!history_tokens.is_empty() || !scan_visits.is_empty()))
    .then(|| {
        previous
            .filter(|(id, _)| *id == device.device_id())
            .map(|(_, table)| table)
            .unwrap_or_default()
    });
    loop {
        let lookup = |indices: &[usize], composed: &ComposedRegion, scoped: &ScheduleProgramOptions, proposal: &RegionAlternative| {
            // History changes the valuation domain, never the bytes of an
            // already resolved launch. Reuse its driver reports during the
            // fresh search, keyed identically to formation below.
            let digest = proposal_digest(proposal);
            let scoped = scoped.clone().with_precision(composed.program.precision.clone());
            let dims = ScopedRegionKnownDims::from_region_entries(entries, indices);
            let key = region_cache_digest(device_spec, &scoped, &dims.per_entry, digest);
            let digest = formed_region_digest(key, device.device_id(), false, graph.is_some());
            rejected.get(&composed.cache_key, digest).map(Err)
                .or_else(|| {
                    cache.images.get(&composed.cache_key, digest).map(|kernel| {
                        Ok(kernel
                            .route()
                            .cuda_reports()
                            .expect("driver residency requires a reporting backend"))
                    })
                })
                .or_else(|| {
                    code_resource_proposal_digest(proposal).and_then(|cr| {
                        let cr_key = region_cache_digest(device_spec, &scoped, &dims.per_entry, cr);
                        let cr_digest = formed_region_digest(
                            cr_key,
                            device.device_id(),
                            false,
                            graph.is_some(),
                        );
                        resource_reports.get(&composed.cache_key, cr_digest).map(Result::as_ref)
                    })
                })
        };
        let purpose = SearchPurpose {
            objective,
            admissions: admissions.as_mut(),
            comparison: None,
            denied: load_witness.then_some(&denied),
            replay: (reconcile && !load_witness).then_some(&mut replay),
            loaded: if reconcile && !load_witness {
                Some(if cache.is_empty() && rejected.is_empty() && resource_reports.is_empty() {
                    ReportSource::Cold
                } else {
                    ReportSource::Deferred(&lookup)
                })
            } else if reprice_with_loaded {
                Some(ReportSource::Lookup(&lookup))
            } else {
                None
            },
        };
        let selection = {
            let _search = crate::host_trace::device_phase(crate::host_trace::Phase::Plan,
                || device.device_id().to_string());
            plan_prepared_sources(
                purpose,
                entries,
                &prepared,
                region_regime,
                search_target,
                &options,
                effective_search_ctx,
            )?
        };
        match form_selected_regions(
            device, target, device_spec, entries, &options, &prepared.sources, selection,
            &mut cache.images, graph.is_some(),
            &mut replay, &mut first_misses, &mut denied, &mut rejected, &mut resource_reports,
            &mut threshold_repriced,
        )? {
            RegionBatch::Reprice => continue,
            RegionBatch::ThresholdReprice => {
                reprice_with_loaded = true;
                continue;
            }
            RegionBatch::Complete(formed) => {
                if let Some(mut table) = admissions {
                    let selected: HashSet<_> = formed.regions.iter().map(|r| &r.cache_key).collect();
                    retain_static_admissions(&mut table, &selected);
                    cache.admissions = Some((device.device_id(), table));
                }
                return Ok(formed);
            }
        }
    }
}

enum RegionBatch {
    Reprice,
    /// F2 driver register / spill / occupancy threshold crossed on a selected
    /// loaded binary: the formed artifact has been cached so the next search
    /// pass reprices it with its exact loaded resources while keeping all
    /// rivals live (invalidating prior optimistic dominance cuts).
    ThresholdReprice,
    Complete(FormedRegionStepPlan),
}

#[allow(clippy::too_many_arguments)]
fn form_selected_regions(
    device: &Arc<crate::api::device::DeviceInner>,
    target: FormationTarget<'_>,
    device_spec: &DeviceSpec,
    entries: &[RegionEntrySourceSpec],
    options: &ScheduleProgramOptions,
    sources: &[SourceEntry],
    selection: SearchProgress<Selection>,
    cache: &mut RegionCache<Arc<FormedCompiledKernel>>,
    step_only: bool,
    replay: &mut FormationReplay,
    first_misses: &mut HashSet<*const FormedCompiledKernel>,
    denied: &mut DeniedSelections,
    rejected: &mut RegionCache<RejectedLaunch>,
    resource_reports: &mut RegionCache<
        Result<Arc<[seismic_schedule::planner::FormedKernelResources]>, RejectedLaunch>,
    >,
    threshold_repriced: &mut RegionCache<()>,
) -> Result<RegionBatch, CompilationError> {
    let (mut search, winning_realizations, witness_keys) = match selection {
        SearchProgress::FormationRequired(decision) => {
            let seed_phys = match target {
                FormationTarget::Opened(dev) => Some(dev.device_physics()),
                FormationTarget::Inspection => None,
            };
            replay.request_with_cold_seed(&decision, seed_phys.map(|v| v.as_ref()), options.min_ctas_per_sm.max(1));
            (None, Vec::new(), Vec::new())
        }
        SearchProgress::Complete(Selection {
            search_result, winning_realizations, witness_keys, ..
        }) => {
            if matches!(target, FormationTarget::Opened(_)) {
                if !search_result.is_experiment() {
                    authorize_opening(device, &search_result)?;
                }
                if witness_keys.is_empty() && device_spec.limits().residency.reported().is_some() {
                    for group in &search_result.plan.regions {
                        let proposal = search_result.winning_region_alternative(group.region_idx);
                        assert!(proposal.launch_units.iter().all(|u| u.loaded.is_some()),
                            "the selected CUDA region must have been priced from its cached handle");
                    }
                }
            }
            (Some(search_result), winning_realizations, witness_keys)
        }
    };
    let reprice = search.is_none();
    let load_selected = !witness_keys.is_empty();

    // 3. Compose, lookup in structural cache, deduplicate misses, and form
    //    unique missed regions in parallel across the process worker pool.
    enum RegionSource {
        Cached(Arc<FormedCompiledKernel>),
        PendingMiss { miss_idx: usize, is_first: bool },
    }
    struct StagedRegion {
        region_idx: usize,
        entry_names: Vec<String>,
        composed: Arc<ComposedRegion>,
        cache_key: ComposedRegionCacheKey,
        region_digest: [u8; 32],
        source: RegionSource,
    }
    enum Evidence {
        Selected(VerifiedRegionRealization),
        Pending(SharedRegionRealization),
    }
    struct PendingRegionMiss<'a> {
        region_name: String,
        span: Arc<ComposedSourceSpan<'a>>,
        winning: WinningRegionExecution,
        scoped_known_dims: ScopedRegionKnownDims,
        region_options: ScheduleProgramOptions,
        verified: Evidence,
    }

    // The shared worker pool lends each task once. Transfer the whole job
    // to its worker so no other owner can retain the admitted launch graphs.
    let form_miss =
        |slot: &std::sync::Mutex<Option<PendingRegionMiss<'_>>>| -> Result<_, CompilationError> {
            let _compile = crate::host_trace::device_phase(crate::host_trace::Phase::Compile,
                || device.device_id().to_string());
            let task = slot.lock().expect("formation queue poisoned")
                .take().expect("each formation job is claimed once");
            let verified = match task.verified {
                Evidence::Selected(verified) => verified,
                Evidence::Pending(shared) => shared.materialize(),
            };
            let body = compile_region(
                &task.region_name, &task.span.composed,
                RegionImplementation::Scheduled(&task.winning, verified), &task.span.region_lifted_refs,
                &task.span.region_port_bindings, &task.scoped_known_dims.per_entry,
                device_spec, &task.region_options,
            )?;
            let prepared = body.prepare(&task.region_name,
                &task.span.region_lifted_refs[0].bindings, device_spec,
                super::super::dispatch::device_index_cache(device));
            classify_formation(form_prepared(target, prepared).map(|mut formed| {
                formed.step_only = step_only;
                Arc::new(formed)
            }))
        };

    // A cover can describe many more assignments than workers. Retain
    // distinct results in digest order without queuing every launch graph.
    let window = seismic_threads::share().get();
    let mut formed_misses = Vec::new();
    let mut staged = Vec::with_capacity(winning_realizations.len());
    let mut pending_misses = Vec::new();
    let mut pending_index = RegionCache::<usize>::new();
    let mut pending_code_keys: Vec<Option<(ComposedRegionCacheKey, [u8; 32])>> = Vec::new();
    let mut pending_code_set = RegionCache::<()>::new();

    // Snapshot only on a traced miss. A cold formation may miss on every
    // region, so diagnostics must not scan the cache for each lookup.
    let traced_keys = std::cell::OnceCell::new();

    // Every new handle resolves at least one admitted alternative. Observe
    // them before publishing scratch, capture, or an execution decision.
    let pending = reprice.then_some(&*replay).into_iter().flat_map(FormationReplay::pending).map(|(nodes, elided, witness)| {
        let execution = witness.restore().into_execution(0, nodes.to_vec());
        (nodes, elided, witness.realization, execution, Evidence::Pending(witness.verified))
    });
    let selected = search.iter().flat_map(|result| {
        result.plan.regions.iter().map(move |group| (result, group))
    }).zip(winning_realizations).map(|((result, group), chosen)| {
        (group.node_indices.as_slice(), group.elided_values.as_slice(),
            chosen.realization, result.winning_execution(group.region_idx), Evidence::Selected(chosen.verified))
    });
    for (nodes, elided, realization, winning, verified) in pending.chain(selected) {
        let entry_count = nodes.len();
        let region_idx = winning.region_idx;
        let composed = realization.to_arc();
        let span = Arc::new(span_bindings_for_realization(&sources, nodes, elided, composed));
        let cache_key = span.composed.cache_key.clone();

        // Preserve per-entry-instance `known_dims` across multi-entry regions
        // without cross-entry leakage, keying them into both the region cache
        // digest and `ExecutableManifest::compile_equiv_digest`.
        // Region-wide scalar `known_head_dim_w` / `known_group_heads_g` still
        // apply strictly to singleton regions so a single scalar cannot leak
        // across unrelated entries.
        let region_options = scoped_region_options(
            options, entries.len(), nodes, |idx| &entries[idx].bindings,
        ).with_precision(span.composed.program.precision.clone());
        let scoped_known_dims =
            ScopedRegionKnownDims::from_region_entries(entries, nodes);
        let region_resolved_digest = resolved_plan_digest(&winning);
        let region_digest = region_cache_digest(
            device_spec,
            &region_options,
            &scoped_known_dims.per_entry,
            region_resolved_digest,
        );
        // Formed handles and their index certificates belong to one open
        // instance. Inspection cannot supply a runnable cache hit.
        let region_digest = formed_region_digest(
            region_digest, device.device_id(), matches!(target, FormationTarget::Inspection), step_only,
        );
        let code_res_digest = code_resource_resolved_digest(&winning).map(|cr| {
            let cr_key = region_cache_digest(
                device_spec,
                &region_options,
                &scoped_known_dims.per_entry,
                cr,
            );
            formed_region_digest(
                cr_key,
                device.device_id(),
                matches!(target, FormationTarget::Inspection),
                step_only,
            )
        });
        if reprice && rejected.get(&cache_key, region_digest).is_some() {
            crate::host_trace::event("formed_region", "rejected", || format!(
                "{} retained rejection during repricing", span.entry_names.join("+")));
            continue;
        }
        if reprice
            && code_res_digest.is_some_and(|cr| {
                resource_reports.get(&cache_key, cr).is_some()
                    || pending_code_set.contains(&cache_key, cr)
            })
        {
            continue;
        }
        let source = if let Some(cached) = cache.get(&cache_key, region_digest) {
            crate::host_trace::event("formed_region", "hit", || span.entry_names.join("+"));
            RegionSource::Cached(Arc::clone(cached))
        } else if let Some(&miss_idx) = pending_index.get(&cache_key, region_digest) {
            crate::host_trace::event("formed_region", "coalesced", || format!(
                "{} awaiting identical pending region {miss_idx}", span.entry_names.join("+")));
            RegionSource::PendingMiss {
                miss_idx,
                is_first: false,
            }
        } else {
            let region_name = if entry_count == 1 {
                span.entry_names[0].clone()
            } else {
                format!(
                    "region_{}_{:08x}",
                    span.entry_names.join("__"),
                    cache_key.structural_hash() & 0xffff_ffff
                )
            };
            crate::host_trace::event("formed_region", "miss", || {
                let keys = traced_keys.get_or_init(||
                    cache.entries.keys().map(|OwnedRegionCacheKey(key, _)| key).collect::<HashSet<_>>());
                let cause = if keys.contains(&cache_key) {
                    "same structural key, different formation digest"
                } else { "structural key absent" };
                format!("{region_name} {cause} key={:x} formation={region_digest:02x?} resolved={region_resolved_digest:02x?} reprice={reprice}",
                    cache_key.structural_hash())
            });
            let miss_idx = pending_index.len();
            pending_index.insert(cache_key.clone(), region_digest, miss_idx);
            let code_key = code_res_digest.map(|cr| {
                pending_code_set.insert(cache_key.clone(), cr, ());
                (cache_key.clone(), cr)
            });
            pending_code_keys.push(code_key);
            pending_misses.push(std::sync::Mutex::new(Some(PendingRegionMiss {
                region_name,
                span: Arc::clone(&span),
                winning,
                scoped_known_dims,
                region_options,
                verified,
            })));
            if pending_misses.len() == window {
                formed_misses.extend(seismic_threads::pool::par_for_results(&pending_misses, form_miss)?);
                pending_misses.clear();
            }
            RegionSource::PendingMiss {
                miss_idx,
                is_first: true,
            }
        };

        if !reprice {
            staged.push(StagedRegion {
                region_idx,
                entry_names: span.entry_names.clone(),
                composed: Arc::clone(&span.composed),
                cache_key,
                region_digest,
                source,
            });
        }
    }

    drop(traced_keys);

    if !pending_misses.is_empty() {
        formed_misses.extend(seismic_threads::pool::par_for_results(&pending_misses, form_miss)?);
    }

    if matches!(target, FormationTarget::Opened(_))
        && device_spec.limits().residency.reported().is_some()
    {
        for (code_key, result) in pending_code_keys.into_iter().zip(&formed_misses) {
            if let Some((ck, cr)) = code_key {
                let entry = match result {
                    Ok(kernel) => Ok(Arc::clone(
                        kernel
                            .route()
                            .cuda_reports()
                            .expect("driver residency requires a reporting backend"),
                    )),
                    Err(reason) => Err(reason.clone()),
                };
                resource_reports.insert(ck, cr, entry);
            }
        }
    }

    if load_selected {
        let search_result = search.as_mut().expect("a witness search always selects a plan");
        // Only the selected assignments require driver evidence. Retain a
        // rejected tuple in its exact span, never the product of all rivals.
        let mut reports = Vec::with_capacity(staged.len());
        for (stage, key) in staged.iter().zip(witness_keys) {
            let kernel = match &stage.source {
                RegionSource::Cached(kernel) => Ok(kernel),
                RegionSource::PendingMiss { miss_idx, .. } => formed_misses[*miss_idx].as_ref(),
            };
            let units = &search_result.winning_region_alternative(stage.region_idx).launch_units;
            match kernel.map_err(ToString::to_string)
                .and_then(|kernel| loaded_reports(units, kernel, options.min_ctas_per_sm))
            {
                Ok(report) => reports.push(report.as_ref()),
                Err(reason) => {
                    crate::host_trace::event("formed_region", "rejected",
                        || format!("{}: {reason}", stage.entry_names.join("+")));
                    let group = &search_result.plan.regions[stage.region_idx];
                    let rejected = denied.entry((group.node_indices.clone(), group.elided_values.clone())).or_default();
                    assert!(!rejected.contains(&key), "driver rejection must remove the assignment");
                    rejected.push(key);
                }
            }
        }
        if reports.len() != staged.len() {
            return Ok(RegionBatch::Reprice);
        }
        // F2 driver register / spill / occupancy threshold repricing check:
        // If any selected launch crossed an active-block occupancy cliff,
        // introduced local spill bytes (`local_bytes_per_thread > 0`), or
        // diverged in block thread geometry relative to its optimistic quote,
        // cache the formed kernels and trigger `RegionBatch::ThresholdReprice`
        // so the search re-evaluates with exact loaded resources and keeps
        // pruned rivals live.
        let mut threshold_crossed_any = false;
        for (stage, report) in staged.iter().zip(&reports) {
            if threshold_repriced.contains(&stage.cache_key, stage.region_digest) {
                continue;
            }
            let units = &search_result.winning_region_alternative(stage.region_idx).launch_units;
            let mut region_crossed = false;
            for (unit, charge) in units.iter().zip(report.iter()) {
                if unit.loaded.is_some() {
                    continue;
                }
                if let Some(crossing) = detect_loaded_threshold_crossing(
                    &unit.launch_payload.physical_spec,
                    charge,
                    device_spec,
                ) {
                    crate::host_trace::event("formed_region", "threshold_reprice", || {
                        format!("{}: {crossing:?}", stage.entry_names.join("+"))
                    });
                    region_crossed = true;
                }
            }
            if region_crossed {
                threshold_repriced.insert(stage.cache_key.clone(), stage.region_digest, ());
                threshold_crossed_any = true;
            }
        }
        if threshold_crossed_any {
            for ((key, digest), index) in pending_index.into_pairs() {
                if let Ok(kernel) = &formed_misses[index] {
                    first_misses.insert(Arc::as_ptr(kernel));
                    cache.insert(key, digest, Arc::clone(kernel));
                }
            }
            return Ok(RegionBatch::ThresholdReprice);
        }
        search_result.attach_selected_resources(device.device_physics(), options.min_ctas_per_sm, &reports)
            .map_err(|detail| CompilationError::Schedule(ScheduleError::PlanBuild { detail }))?;
    }
    // The experimental witness carries a deliberate search gap. Its
    // authorization still requires the selected driver reports, so check
    // it only after formation and before publishing any cache entries.
    if let Some(selected) = search.as_ref().filter(|s| s.is_experiment()) {
        authorize_opening(device, selected)?;
    }
    for ((key, digest), index) in pending_index.into_pairs() {
        match &formed_misses[index] {
            Ok(kernel) => cache.insert(key, digest, Arc::clone(kernel)),
            Err(reason) if reprice => rejected.insert(key, digest, reason.clone()),
            Err(reason) => return Err(CompilationError::Codegen(CompileBridgeError::Driver(
                DriverFormationError::Rejected(reason.clone()),
            ))),
        }
    }

    if reprice {
        first_misses.extend(formed_misses.iter().filter_map(|r| r.as_ref().ok()).map(Arc::as_ptr));
        return Ok(RegionBatch::Reprice);
    }

    let search_result = search.expect("only a completed search publishes a plan");
    let decision = if matches!(target, FormationTarget::Opened(_)) {
        device.qualification.as_ref().and_then(|log| log.selected(&search_result))
    } else { None };
    let logical_scratch_slots = logical_scratch_slots_from_plan(&search_result.plan);
    let mut regions = Vec::with_capacity(staged.len());
    for (stage, group) in staged.into_iter().zip(&search_result.plan.regions) {
        let (formed, hit) = match stage.source {
            RegionSource::Cached(formed) => {
                let hit = !first_misses.remove(&Arc::as_ptr(&formed));
                (formed, hit)
            }
            RegionSource::PendingMiss { miss_idx, is_first } => {
                (Arc::clone(formed_misses[miss_idx].as_ref().expect("rejections removed before publication")), !is_first)
            }
        };
        let formed = if matches!(target, FormationTarget::Opened(_)) {
            match record_selection(device, &formed, &stage.composed, &search_result, group.region_idx, decision)? {
                Some(id) => Arc::new(formed.for_experiment(id)),
                None => formed,
            }
        } else { formed };
        regions.push(RegionNode {
            region_idx: stage.region_idx,
            entry_names: stage.entry_names,
            cache_key: stage.cache_key,
            cache_hit: hit,
            payload: FormedRegionArtifact {
                formed,
                entry_identities: group.node_indices.iter()
                    .map(|&idx| sources[idx].lifted.mono_entry.identity)
                    .collect(),
            },
        });
    }

    Ok(RegionBatch::Complete(FormedRegionStepPlan {
        search_result,
        logical_scratch_slots,
        regions,
    }))
}

fn step_nodes(ops: &[RegionStepOpSpec]) -> Vec<StepOperatorNode> {
    ops
            .iter()
            .enumerate()
            .map(|(idx, op)| StepOperatorNode {
                node_idx: idx,
                entry_name: op.entry_name.clone(),
                bindings_signature: op.bindings_signature.clone(),
                regime: op.regime,
                parallel_domain: op.parallel_domain.clone(),
                barrier_flags: op.barrier_flags,
                resource_estimate: op.resource_estimate,
                shared_input_key: op.shared_input_key.clone(),
                inputs: op.inputs.clone(),
                outputs: op.outputs.clone(),
            })
            .collect()

}

/// A scoped port is named only once the candidate's entry order is known.
/// Explicit wires keep the caller's identity across candidate spans.
enum SourcePort {
    Scoped {
        local_tensor: TensorId,
        port_name: String,
        is_mut: bool,
    },
    Wired(EntryPortBinding),
}

impl SourcePort {
    fn binding(&self, scoped: impl FnOnce(&str) -> String) -> EntryPortBinding {
        match self {
            Self::Scoped {
                local_tensor,
                port_name,
                is_mut,
            } => EntryPortBinding {
                local_tensor: *local_tensor,
                port_name: port_name.clone(),
                target: RegionPortTarget::External {
                    name: scoped(port_name),
                    is_mut: *is_mut,
                },
            },
            Self::Wired(binding) => binding.clone(),
        }
    }
}

struct SourcePorts {
    bindings: Vec<SourcePort>,
    inputs: Vec<StepOpPortDesc>,
    outputs: Vec<StepOpPortDesc>,
}

/// Project both the partitioner's value edges and the composer's port map from
/// the checked leaves. A returned leaf is a writer even for a scalar result.
fn source_ports<S>(
    spec: &RegionEntrySourceSpec<S>,
    lifted: &LiftedRegionEntry,
) -> Result<SourcePorts, CompilationError> {
    let schema = &lifted.mono_entry.schema;
    let entry = &lifted.lifted;
    let params = schema
        .parameters
        .iter()
        .filter(|p| p.present)
        .filter_map(|p| {
            entry
                .param_tensors
                .get(&p.id)
                .map(|&tensor| (p.name.clone(), tensor, false))
        });
    let results = entry
        .result_tensors
        .iter()
        .enumerate()
        .map(|(i, &tensor)| (result_port_name(i), tensor, true));
    let invalid = |detail| {
        CompilationError::Schedule(ScheduleError::PlanBuild {
            detail: format!("{}: {detail}", spec.entry_name),
        })
    };
    let mut wires = HashMap::with_capacity(spec.port_wires.len());
    for (name, wire) in &spec.port_wires {
        if wires.insert(name.as_str(), wire).is_some() {
            return Err(invalid(format!("duplicate wiring for {name}")));
        }
    }

    let mut bindings = Vec::with_capacity(entry.param_tensors.len() + entry.result_tensors.len());
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (port_name, local_tensor, is_result) in params.chain(results) {
        let physical = entry.program.views.iter().find_map(|vd| match vd {
            ViewDecl::Physical { id, role, view, granularity, .. } if *id == local_tensor => Some((*role, view, *granularity)),
            _ => None,
        });
        let wire = wires.get(port_name.as_str()).copied();
        // Lazy tables have an identity for composition but no physical edge.
        let mut desc = physical.map(|(_, view, granularity)| StepOpPortDesc {
            port_name: port_name.clone(),
            value_id: None,
            dtype: view.decoded_dtype,
            repr: view.repr,
            geometry: WireGeometry::from_view(view, granularity),
            byte_size: 0,
            escaped_external: false,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        });
        let (write, target) = match wire {
            Some(RegionPortWire::Intermediate {
                value_id,
                is_producer,
                byte_size,
                escaped_external,
                has_implicit_or_inverse_consumer,
                has_external_state_effect,
            }) => {
                if let Some(d) = &mut desc {
                    d.value_id = Some(*value_id);
                    d.byte_size = *byte_size;
                    d.escaped_external = *escaped_external;
                    d.has_implicit_or_inverse_consumer = *has_implicit_or_inverse_consumer;
                    d.has_external_state_effect = *has_external_state_effect;
                }
                (
                    *is_producer,
                    Some(RegionPortTarget::Intermediate {
                        value_id: *value_id,
                        is_producer: *is_producer,
                        escaped_external: *escaped_external,
                        has_implicit_or_inverse_consumer: *has_implicit_or_inverse_consumer,
                        has_external_state_effect: *has_external_state_effect,
                    }),
                )
            }
            Some(RegionPortWire::External {
                name,
                is_mut,
                escaped_external,
                has_external_state_effect,
            }) => {
                if let Some(d) = &mut desc {
                    d.escaped_external = *escaped_external;
                    d.has_external_state_effect = *has_external_state_effect;
                }
                (
                    *is_mut,
                    Some(RegionPortTarget::External {
                        name: name.clone(),
                        is_mut: *is_mut,
                    }),
                )
            }
            None => {
                let write = physical.is_some_and(|(role, _, _)| role != TensorRole::Input);
                if let Some(d) = &mut desc {
                    d.escaped_external = write;
                }
                (write, None)
            }
        };
        if is_result && !write {
            return Err(invalid(format!(
                "return port {port_name} requires a writable destination"
            )));
        }
        if let Some(desc) = desc {
            if write {
                outputs.push(desc);
            } else {
                inputs.push(desc);
            }
        }
        bindings.push(match target {
            Some(target) => SourcePort::Wired(EntryPortBinding {
                local_tensor,
                port_name,
                target,
            }),
            None => SourcePort::Scoped {
                local_tensor,
                port_name,
                is_mut: write,
            },
        });
    }
    Ok(SourcePorts {
        bindings,
        inputs,
        outputs,
    })
}

struct SourceEntry {
    entry_name: String,
    bindings_signature: String,
    lifted: Arc<LiftedRegionEntry>,
    ports: Vec<SourcePort>,
    domain: ParallelDomainSummary,
    resources: EntryResourceEstimate,
}

struct SourcePlan<T = Selection> {
    sources: Vec<SourceEntry>,
    selection: T,
}

/// Keep deterministic denials local to the exact search. Query and
/// compiler failures must abort before any selection can be published.
fn classify_formation<T>(
    outcome: Result<T, CompilationError>,
) -> Result<Result<T, RejectedLaunch>, CompilationError> {
    match outcome {
        Ok(kernel) => Ok(Ok(kernel)),
        Err(CompilationError::Codegen(CompileBridgeError::Driver(
            DriverFormationError::Rejected(reason),
        ))) => Ok(Err(reason)),
        Err(error) => Err(error),
    }
}

/// A lookup is scoped to this request and open. Only the original emitted
/// body key may supply facts. Position in the last search arena is ephemeral.
type LoadedBody<'a> = dyn Fn(
    &[usize], &ComposedRegion, &ScheduleProgramOptions, &RegionAlternative,
) -> Option<Result<&'a Arc<[seismic_schedule::planner::FormedKernelResources]>, &'a RejectedLaunch>> + 'a;

/// Created inside one invocation of the formation loop, before it
/// observes any loaded resource facts. Nodes, elisions, options, history,
/// bindings, target and opening are immutable for its entire lifetime.
#[derive(Default)]
struct FormationReplay {
    spans: BTreeMap<(Vec<usize>, Vec<RegionValueId>), VerifiedSpan>,
}

impl FormationReplay {
    /// Keep the original ordinals across repricing. A cached result also
    /// resolves its ordinal, even if no new driver handle is needed.
    fn request(&mut self, decision: &seismic_schedule::planner::Decision) {
        self.request_with_cold_seed(decision, None, 1);
    }

    /// Like [`Self::request`], and when a cold span has zero resolved ordinals
    /// yet, also seeds the single minimum-`FormationFloor` ordinal among its
    /// deduplicated pending `FormationRequest`s so Pass 1 establishes a
    /// near-optimal `FormedCeiling` in parallel.
    fn request_with_cold_seed(
        &mut self,
        decision: &seismic_schedule::planner::Decision,
        seed_physics: Option<&seismic_operand::DevicePhysics>,
        required_ctas: u32,
    ) {
        for span in self.spans.values_mut() {
            span.pending.clear();
        }
        let mut requests = BTreeMap::new();
        for (nodes, elided, ordinal) in decision.formation_requests() {
            requests
                .entry((nodes.to_vec(), elided.to_vec()))
                .or_insert_with(std::collections::BTreeSet::new)
                .insert(ordinal);
        }
        assert!(!requests.is_empty(), "formation must identify an outstanding assignment");
        let seed_resources = seed_physics.map(seismic_schedule::physics::ResourceGraph::from_physics);
        for (scope, mut ordinals) in requests {
            let span = self.spans.get_mut(&scope).expect("admitted formation scope");
            if span.resolved.is_empty() && span.ordinal_entries.len() > 1 {
                if let (Some(phys), Some(res)) = (seed_physics, seed_resources.as_ref()) {
                    let bounds = seismic_schedule::planner::FormationBounds::new(
                        phys,
                        res,
                        required_ctas.max(1),
                    );
                    if let Some(best_ord) = span.lowest_floor_ordinal(bounds) {
                        ordinals.insert(best_ord);
                    }
                }
            }
            for ordinal in ordinals {
                assert!(
                    ordinal < span.ordinal_entries.len() && span.resolved.insert(ordinal),
                    "formation must resolve a new admitted ordinal"
                );
                span.pending.push(ordinal);
            }
        }
    }

    /// Yield the concrete witness for each pending formation request ordinal.
    fn pending(&self) -> impl Iterator<Item = (&[usize], &[RegionValueId], RegionWitness)> {
        self.spans.iter().flat_map(|((nodes, elided), span)| {
            span.pending_witnesses()
                .map(move |witness| (nodes.as_slice(), elided.as_slice(), witness))
        })
    }
}

/// Ordered deduplicated pending formation request ordinals for one span.
#[derive(Default, Clone)]
struct PendingOrdinals(Vec<std::ops::Range<usize>>);

impl PendingOrdinals {
    fn push(&mut self, i: usize) {
        self.extend(i..i + 1);
    }

    fn extend(&mut self, range: std::ops::Range<usize>) {
        if range.is_empty() {
            return;
        }
        if let Some(last) = self.0.last_mut() {
            assert!(last.end <= range.start);
            if last.end == range.start {
                last.end = range.end;
                return;
            }
        }
        self.0.push(range);
    }

    fn len(&self) -> usize {
        self.0.iter().map(|r| r.len()).sum()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

/// Cached unexcluded `Qualify` witness entry shared across identical layers via
/// `RealizationSpace::qualified` so repeated layers reuse the verified
/// `SharedRegionRealization` `Arc`s in O(1) without re-lowering.
type QualifiedWitnessCacheEntry = (
    ChoiceCoord,
    RegionPrice,
    SharedRegionRealization,
    Option<CollectiveRealization>,
);

/// Immutable per-realization factored template & space retained inside
/// [`VerifiedDomain`] and shared across identical layers in [`Admissions`]
/// for both `Qualify` and `Optimize`.
struct RealizationSpace {
    realization: RealizationRef,
    summary: DemandedCoverageSummary,
    raw_template: Arc<SpanTemplate>,
    raw_space: FactoredSpace,
    /// Lazily populated unexcluded `Qualify` witnesses + optional first
    /// infeasibility reason, shared across repeated layers in O(1) without
    /// running `Optimize`'s `O(sum_g |F_g|)` lowering projection.
    qualified: std::sync::OnceLock<
        Result<(Vec<QualifiedWitnessCacheEntry>, Option<String>), CombineFrontierError>,
    >,
    /// Lazily populated lowering-projected `(SpanTemplate, FactoredSpace, first_infeasible)`
    /// for `Optimize` pricing (`O(sum_g |F_g|)` verifications, ZERO Cartesian expansion).
    projected: std::sync::OnceLock<
        Result<(Arc<SpanTemplate>, FactoredSpace, Option<String>), CombineFrontierError>,
    >,
    /// Owned `PreparedSpanFamilies` retained only until `projected` initializes
    /// (and omitted under `SearchObjective::Qualify`, which never calls
    /// `projected_space`), then consumed and freed immediately.
    prepared: std::sync::Mutex<Option<PreparedSpanFamilies>>,
    exchange: Option<CollectiveRealization>,
}

impl RealizationSpace {
    fn projected_space(
        &self,
        device_spec: &DeviceSpec,
        region_options: &ScheduleProgramOptions,
        coupled_routes: Option<&[CollectiveRealization]>,
    ) -> Result<&(Arc<SpanTemplate>, FactoredSpace, Option<String>), CombineFrontierError> {
        let res = self.projected.get_or_init(|| {
            let prepared = self
                .prepared
                .lock()
                .expect("RealizationSpace::prepared lock poisoned")
                .take()
                .expect("RealizationSpace::prepared is populated for Optimize and consumed once");
            project_prepared_families_lowering(
                prepared,
                &self.raw_template,
                self.realization.as_composed(),
                &self.summary,
                device_spec,
                region_options,
                self.exchange.as_ref(),
                coupled_routes,
            )
        });
        res.as_ref().map_err(Clone::clone)
    }
}

#[derive(Default)]
struct VerifiedDomain {
    realizations: Vec<RealizationSpace>,
    cuts: Vec<FrontierCut>,
    first_rejection: Option<String>,
    #[cfg(test)]
    device: Option<Arc<DeviceSpec>>,
    #[cfg(test)]
    region_options: Option<ScheduleProgramOptions>,
}

impl VerifiedDomain {
    #[cfg(test)]
    fn iter_witnesses(&self) -> Vec<RegionWitness> {
        let Some(device) = self.device.as_deref() else {
            return Vec::new();
        };
        let Some(options) = self.region_options.as_ref() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for rspace in &self.realizations {
            let mut cache = LoweringPlanCache::default();
            let composed = rspace.realization.as_composed();
            let coords = enumerate_space_coords(&rspace.raw_space);
            for coord in coords {
                let mut ra = rspace.raw_template.materialize_coord(&coord);
                ra.exchange.clone_from(&rspace.exchange);
                if verify_region_alternative_coverage(&rspace.summary, &ra).is_err() {
                    continue;
                }
                let Ok((verified_ra, verified)) = verify_region_alternative_for_search(
                    &composed.program,
                    ra,
                    Some(&composed.stmt_origin_map),
                    Some(&composed.val_equiv),
                    device,
                    options,
                    &mut cache,
                ) else {
                    continue;
                };
                out.push(RegionWitness {
                    realization: rspace.realization.clone(),
                    template: Arc::clone(&rspace.raw_template),
                    coord,
                    verified,
                    exchange: verified_ra.exchange,
                    loaded: None,
                    comparison_digest: None,
                });
            }
        }
        out
    }
}

#[derive(Clone)]
struct SpanOrdinalEntry {
    realization_idx: usize,
    coord: ChoiceCoord,
    witness: RegionWitness,
    ra: RegionAlternative,
}

#[derive(Clone)]
struct VerifiedSpan {
    domain: Arc<VerifiedDomain>,
    pending: PendingOrdinals,
    originated_cold: bool,
    resolved: std::collections::BTreeSet<usize>,
    /// Ordinals already ingested into `realization_evidence` so repeated formation rounds
    /// never re-query settled ordinals.
    ingested_ordinals: HashSet<usize>,
    /// Stable deduplicated pending `FormationRequest` table (`ord -> entry`).
    ordinal_entries: Vec<SpanOrdinalEntry>,
    coord_to_ordinal: HashMap<(usize, ChoiceCoord), usize>,
    /// Per-realization monotone scoped evidence accumulated across Cold -> Deferred rounds
    /// (length `domain.realizations.len()`, matching `group_loaded_charges[(realization_idx, cf)]`).
    realization_evidence: Vec<EvidenceStore>,
    /// Full per-launch loaded resource reports keyed by `(realization_idx, CodeFamilyKey)`
    /// for sibling parametric split assembly.
    group_loaded_charges: HashMap<
        (usize, seismic_schedule::identity::CodeFamilyKey),
        Arc<[seismic_schedule::planner::FormedKernelResources]>,
    >,
    /// Exact per-launch loaded resource reports keyed by `(realization_idx, ChoiceCoord)`.
    exact_loaded_charges: HashMap<
        (usize, ChoiceCoord),
        Arc<[seismic_schedule::planner::FormedKernelResources]>,
    >,
    /// Memoized lowering-verified `(RegionAlternative, SharedRegionRealization)` per
    /// `(realization_idx, ChoiceCoord)` so repeated rounds never re-lower verified witnesses.
    verified_coords: HashMap<(usize, ChoiceCoord), (RegionAlternative, SharedRegionRealization)>,
}

impl VerifiedSpan {
    fn new(domain: Arc<VerifiedDomain>, cold: bool) -> Self {
        let realization_evidence = (0..domain.realizations.len())
            .map(|_| EvidenceStore::new())
            .collect();
        Self {
            domain,
            pending: PendingOrdinals::default(),
            originated_cold: cold,
            resolved: std::collections::BTreeSet::new(),
            ingested_ordinals: HashSet::new(),
            ordinal_entries: Vec::new(),
            coord_to_ordinal: HashMap::new(),
            realization_evidence,
            group_loaded_charges: HashMap::new(),
            exact_loaded_charges: HashMap::new(),
            verified_coords: HashMap::new(),
        }
    }

    fn intern_ordinal(
        &mut self,
        realization_idx: usize,
        coord: ChoiceCoord,
        ra: RegionAlternative,
        witness: RegionWitness,
    ) -> usize {
        let key = (realization_idx, coord.clone());
        if let Some(&ord) = self.coord_to_ordinal.get(&key) {
            return ord;
        }
        let ord = self.ordinal_entries.len();
        self.ordinal_entries.push(SpanOrdinalEntry {
            realization_idx,
            coord,
            witness,
            ra,
        });
        self.coord_to_ordinal.insert(key, ord);
        ord
    }

    fn lowest_floor_ordinal(
        &self,
        bounds: seismic_schedule::planner::FormationBounds<'_>,
    ) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (ord, entry) in self.ordinal_entries.iter().enumerate() {
            if self.resolved.contains(&ord) {
                continue;
            }
            let price = entry.ra.clone().into_price();
            let us = bounds.region(&price).lower_us();
            if us.is_finite() && best.is_none_or(|(_, prev)| us < prev) {
                best = Some((ord, us));
            }
        }
        best.map(|(ord, _)| ord)
    }

    fn pending_witnesses(&self) -> impl Iterator<Item = RegionWitness> + '_ {
        self.pending
            .0
            .iter()
            .cloned()
            .flatten()
            .map(move |idx| self.ordinal_entries[idx].witness.clone())
    }

    #[cfg(test)]
    fn iter(&self) -> impl Iterator<Item = RegionWitness> + '_ {
        self.domain.iter_witnesses().into_iter()
    }
}

/// Lightweight fallback [`ChoicePricer`] for `PlanningTarget::Unpriced` under
/// `SearchObjective::Optimize` (e.g. cold formation tests without calibrated
/// hardware physics), enforcing static device legality while preserving every
/// distinct unformed `CodeFamilyKey` for deduplicated formation requests.
struct UnpricedChoicePricer<'a> {
    device: &'a DeviceSpec,
    required_ctas: u32,
    law_hash: [u8; 32],
}

impl<'a> UnpricedChoicePricer<'a> {
    fn new(device: &'a DeviceSpec, required_ctas: u32) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.runtime.unpriced-pricer.v1\0");
        h.update(hash_device_spec_legality(device));
        h.update(required_ctas.to_le_bytes());
        Self {
            device,
            required_ctas,
            law_hash: h.finalize().into(),
        }
    }

    fn check_static_spec(&self, spec: &PhysicalCandidateSpec) -> Result<(), String> {
        let limits = self.device.limits();
        if spec.block_threads == 0 || spec.block_threads > limits.max_threads_per_cta {
            return Err(format!(
                "candidate '{}': block_threads ({}) outside 1..={}",
                spec.id, spec.block_threads, limits.max_threads_per_cta
            ));
        }
        if spec.grid_ctas() == 0 || spec.launch_count == 0 {
            return Err(format!(
                "candidate '{}': empty grid or zero launch_count",
                spec.id
            ));
        }
        let avail_smem = limits
            .max_smem_bytes_per_cta
            .saturating_sub(limits.reserved_smem_bytes_per_cta);
        if spec.smem_bytes > avail_smem {
            return Err(format!(
                "candidate '{}': smem_bytes ({}) exceeds per-CTA cap ({avail_smem})",
                spec.id, spec.smem_bytes
            ));
        }
        if limits.max_grid_dim[2] > 0 && spec.estimated_grid[2] > u64::from(limits.max_grid_dim[2])
        {
            return Err(format!(
                "candidate '{}': grid_z ({}) exceeds max_grid_dim[2] ({})",
                spec.id, spec.estimated_grid[2], limits.max_grid_dim[2]
            ));
        }
        let _ = self.required_ctas;
        Ok(())
    }
}

impl ChoicePricer for UnpricedChoicePricer<'_> {
    fn pricing_law_hash(&self) -> [u8; 32] {
        self.law_hash
    }

    fn stream_family(
        &self,
        _group: usize,
        _family_idx: u32,
        axis_family: &AxisFamily,
        domain: &LegalParamDomain,
        evidence: &EvidenceStore,
        env: &EvidenceEnvironment,
        emit: &mut dyn FnMut(
            ParamBinding,
            Option<seismic_schedule::planner::FormedKernelResources>,
            FormationGeometry,
            ProjectedCost,
        ),
        reject: &mut dyn FnMut(String),
    ) {
        match &axis_family.family {
            RealizationFamily::Singleton(coupled) => {
                let param = ParamBinding::Unit;
                if !domain.contains_binding(param) {
                    return;
                }
                if let Some(reason) = evidence.is_family_refused(env, axis_family.code_family, param)
                {
                    reject(reason.to_string());
                    return;
                }
                let formed = evidence.formed_resources(env, axis_family.code_family, param);
                let launches = coupled.merged.alternative.launch_payloads();
                let mut total_launches = 0u32;
                let mut geom = FormationGeometry {
                    block_threads: coupled.merged.alternative.physical_spec.block_threads,
                    smem_bytes: coupled.merged.alternative.physical_spec.smem_bytes,
                };
                for (li, lp) in launches.iter().enumerate() {
                    if let Err(e) = self.check_static_spec(&lp.physical_spec) {
                        reject(e);
                        return;
                    }
                    if li == 0 {
                        geom = FormationGeometry {
                            block_threads: lp.physical_spec.block_threads,
                            smem_bytes: lp.physical_spec.smem_bytes,
                        };
                    }
                    total_launches = total_launches.saturating_add(lp.physical_spec.launch_count.max(1));
                }
                emit(
                    param,
                    formed,
                    geom,
                    ProjectedCost::exact_scalar(
                        1.0,
                        coupled.merged.internal_global_bytes,
                        total_launches,
                    ),
                );
            }
            RealizationFamily::Parametric(fam) => {
                if domain.is_empty() {
                    return;
                }
                let (mut partial, mut merge) = fam.scratch_specs();
                let geom = FormationGeometry {
                    block_threads: partial.block_threads,
                    smem_bytes: partial.smem_bytes,
                };
                for s in domain.iter() {
                    let param = ParamBinding::Split(s);
                    if let Some(reason) =
                        evidence.is_family_refused(env, axis_family.code_family, param)
                    {
                        reject(reason.to_string());
                        continue;
                    }
                    let Some(bytes) = fam.eval_specs_into(s, &mut partial, &mut merge) else {
                        continue;
                    };
                    if let Err(e) = self
                        .check_static_spec(&partial)
                        .and_then(|()| self.check_static_spec(&merge))
                    {
                        reject(e);
                        continue;
                    }
                    let formed = evidence.formed_resources(env, axis_family.code_family, param);
                    let launches = partial
                        .launch_count
                        .max(1)
                        .saturating_add(merge.launch_count.max(1));
                    emit(
                        param,
                        formed,
                        geom,
                        ProjectedCost::exact_scalar(1.0, bytes, launches),
                    );
                }
            }
        }
    }
}

/// Deferred lookup observes an exact body only on request. An unseen
/// assignment may already be cached or rejected and cannot yet issue.
#[derive(Clone, Copy)]
enum ReportSource<'a> {
    Cold,
    Deferred(&'a LoadedBody<'a>),
    Lookup(&'a LoadedBody<'a>),
}

impl<'a> ReportSource<'a> {
    fn get(
        self, nodes: &[usize], composed: &ComposedRegion, scoped: &ScheduleProgramOptions,
        proposal: &RegionAlternative,
    ) -> Option<Result<&'a Arc<[seismic_schedule::planner::FormedKernelResources]>, &'a RejectedLaunch>> {
        match self {
            Self::Cold => None,
            Self::Lookup(lookup) | Self::Deferred(lookup) => lookup(nodes, composed, scoped, proposal),
        }
    }
}

type DeniedSelections = HashMap<(Vec<usize>, Vec<RegionValueId>), Vec<Vec<[u8; 32]>>>;

/// A verified provider stream, before any position-dependent driver
/// response. Products carry immutable evidence, never instantiated tuples.
/// A source lift is immutable and already keyed on its complete
/// specialization. Keep that allocation alive while addressing it by
/// identity. An independently lifted replacement safely misses.
struct LiftIdentity(Arc<LiftedRegionEntry>);

impl PartialEq for LiftIdentity {
    fn eq(&self, other: &Self) -> bool { Arc::ptr_eq(&self.0, &other.0) }
}
impl Eq for LiftIdentity {}
impl std::hash::Hash for LiftIdentity {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&Arc::as_ptr(&self.0), state)
    }
}

#[derive(PartialEq, Eq, Hash)]
struct CompositionInput {
    lift: LiftIdentity,
    name: String,
    signature: String,
    domain: ParallelDomainSummary,
    resources: EntryResourceEstimate,
    ports: Vec<EntryPortBinding>,
}

/// Local to a single device opening or search call. Unlike verification,
/// composition depends on normalized wiring and the source lifts, never on
/// history. Holds strong `Arc<ComposedRegion>` during search so both `Qualify`
/// (where `recording` is `None`) and `Optimize` get full cross-layer cache hits;
/// bounded via `Admissions::retain` across steps and dropped when local
/// `Admissions` exits.
type Compositions = HashMap<(RegionDispatchRegime, Vec<CompositionInput>), Arc<ComposedRegion>>;

#[derive(Default)]
struct Admissions {
    domains: HashMap<u64, Vec<Admission>>,
    /// History-independent `PlanGraph` templates retained for history-dependent
    /// spans so changed per-row `ObservedHistory` revalues the provider frontier
    /// directly without re-running composition, `build_plan_graph`, or coverage
    /// summary construction.
    plan_graphs: HashMap<u64, Vec<RetainedPlanGraph>>,
    composed: Compositions,
    #[cfg(test)]
    plan_graph_hits: usize,
    #[cfg(test)]
    plan_graph_builds: usize,
}

impl Admissions {
    fn retain(
        &mut self,
        mut keep_domain: impl FnMut(&mut Admission) -> bool,
        mut keep_plan_graph: impl FnMut(&mut RetainedPlanGraph) -> bool,
    ) {
        self.domains.retain(|_, bucket| {
            bucket.retain_mut(&mut keep_domain);
            !bucket.is_empty()
        });
        self.plan_graphs.retain(|_, bucket| {
            bucket.retain_mut(&mut keep_plan_graph);
            !bucket.is_empty()
        });
        let live: HashSet<_> = self
            .domains
            .values()
            .flatten()
            .map(|a| Arc::as_ptr(&a.source))
            .chain(
                self.plan_graphs
                    .values()
                    .flatten()
                    .flat_map(|g| [Arc::as_ptr(&g.root), Arc::as_ptr(&g.source)]),
            )
            .collect();
        self.composed.retain(|_, composed| live.contains(&Arc::as_ptr(composed)));
    }
}

struct Admission {
    source: Arc<ComposedRegion>,
    options: ScheduleProgramOptions,
    history: Vec<Option<seismic_measure::pricing::ObservedHistory>>,
    scan_visits: Vec<Option<seismic_measure::pricing::RecurrentScanVisits>>,
    domain: Arc<VerifiedDomain>,
    current: bool,
}

struct RetainedPlanGraph {
    root: Arc<ComposedRegion>,
    source: Arc<ComposedRegion>,
    options: ScheduleProgramOptions,
    batch_m: u32,
    plan_graph: PlanGraph,
    summary: DemandedCoverageSummary,
    outputs: BTreeMap<TensorId, Vec<String>>,
    current: bool,
}

fn same_composed_region(a: &ComposedRegion, b: &ComposedRegion) -> bool {
    std::ptr::eq(a, b)
        || (a.cache_key == b.cache_key
            && a.program == b.program
            && a.stmt_origin_map == b.stmt_origin_map
            && a.external_tensors == b.external_tensors
            && a.val_equiv == b.val_equiv
            && a.proof_obligations == b.proof_obligations)
}

fn same_composed_source(a: &Arc<ComposedRegion>, b: &Arc<ComposedRegion>) -> bool {
    Arc::ptr_eq(a, b) || same_composed_region(a.as_ref(), b.as_ref())
}

fn same_composed_realization_set(a: &Arc<ComposedRegion>, b: &Arc<ComposedRegion>) -> bool {
    Arc::ptr_eq(a, b)
        || (a.realization_count() == b.realization_count()
            && a.incomplete_fusion_cuts == b.incomplete_fusion_cuts
            && a.reachable_realizations()
                .zip(b.reachable_realizations())
                .all(|(lhs, rhs)| same_composed_region(lhs, rhs)))
}

fn realization_set_hash(root: &ComposedRegion) -> u64 {
    let mut digest = Sha256::new();
    digest.update((root.realization_count() as u64).to_le_bytes());
    for realization in root.reachable_realizations() {
        digest.update(realization.cache_key.structural_hash().to_le_bytes());
    }
    digest.update((root.incomplete_fusion_cuts.len() as u64).to_le_bytes());
    for cut in &root.incomplete_fusion_cuts {
        match cut {
            FrontierCut::Provider { detail } => {
                digest.update([0u8]);
                digest.update((detail.len() as u64).to_le_bytes());
                digest.update(detail.as_bytes());
            }
            FrontierCut::Formation { unformed } => {
                digest.update([1u8]);
                digest.update((*unformed as u64).to_le_bytes());
            }
        }
    }
    let bytes = digest.finalize();
    u64::from_le_bytes(bytes[..8].try_into().expect("sha256 has 32 bytes"))
}

/// Retain immutable admissions from the just-completed search while a live
/// selection exists (`!selected.is_empty()`):
/// - Static (history-free) spans — both winning AND competing non-winning
///   fusion cuts explored during the current step — keep their compact
///   `VerifiedDomain`s so subsequent decode tokens skip composition,
///   `build_plan_graph`, and provider frontier discovery completely.
/// - History-dependent spans keep their history-independent `RetainedPlanGraph`
///   and `Arc<ComposedRegion>` so subsequent decode tokens fast-revalue at the
///   exact observed per-row history without re-composing or rebuilding IR.
/// - `std::mem::take(&mut current)` strictly bounds retention to spans visited
///   in the active step; an empty `selected` set clears all retained state.
fn retain_static_admissions(table: &mut Admissions, selected: &HashSet<&ComposedRegionCacheKey>) {
    let active = !selected.is_empty();
    table.retain(
        |a| {
            let visited = std::mem::take(&mut a.current);
            active
                && visited
                && a.history.iter().all(Option::is_none)
                && a.scan_visits.iter().all(Option::is_none)
        },
        |g| {
            let visited = std::mem::take(&mut g.current);
            active && visited
        },
    );
}

#[derive(Default)]
struct SearchPurpose<'a> {
    admissions: Option<&'a mut Admissions>,
    denied: Option<&'a DeniedSelections>,
    objective: SearchObjective,
    replay: Option<&'a mut FormationReplay>,
    comparison: Option<&'a HashMap<[u8; 32], EntryBody>>,
    loaded: Option<ReportSource<'a>>,
}

impl SearchPurpose<'_> {
    fn deferred_reconciliation(&self) -> bool {
        self.objective == SearchObjective::Optimize && self.replay.is_some()
            && matches!(self.loaded, Some(ReportSource::Cold | ReportSource::Deferred(_)))
            && self.comparison.is_none() && self.denied.is_none()
    }
}

/// F2 driver feedback crossing detected when comparing an optimistic pre-emission
/// [`PhysicalCandidateSpec`] estimate against the actual loaded
/// [`seismic_schedule::planner::FormedKernelResources`] reported by the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadedThresholdCrossing {
    /// Loaded active blocks per SM dropped strictly below the pre-emission occupancy estimate.
    OccupancyDrop {
        estimated_blocks_per_sm: u32,
        loaded_blocks_per_sm: u32,
    },
    /// Loaded binary introduced register/stack local spill (`local_bytes_per_thread > 0`).
    LocalSpill {
        local_bytes_per_thread: u64,
        spill_traffic_bytes: u64,
    },
    /// Loaded block thread count disagreed with the quoted candidate.
    BlockThreadsMismatch {
        estimated_block_threads: u32,
        loaded_block_threads: u32,
    },
}

/// Pre-emission active blocks/SM estimate derived strictly from the device's
/// reported residency limits (`max_ctas_per_sm`, `max_warps_per_sm`,
/// `max_regs_per_sm`, `reg_alloc_granularity`) and workgroup SMEM capacity.
fn estimated_blocks_per_sm(
    estimated: &PhysicalCandidateSpec,
    device_spec: &DeviceSpec,
) -> Option<u32> {
    let reported = device_spec.limits().residency.reported()?;
    if estimated.block_threads == 0 {
        return None;
    }
    let sg_width = if estimated.subgroup_width > 1 {
        estimated.subgroup_width
    } else {
        device_spec
            .capabilities()
            .subgroup
            .effective_unpinned_fixed_width()?
    };
    let warps_per_cta = estimated.block_threads.div_ceil(sg_width);
    if warps_per_cta == 0 {
        return None;
    }
    let by_warp = reported.max_warps_per_sm / warps_per_cta;
    let max_smem_per_sm = seismic_schedule::physics::device_max_smem_per_sm_for_spec(device_spec);
    let by_smem = if estimated.smem_bytes > 0 {
        max_smem_per_sm / estimated.smem_bytes
    } else {
        reported.max_ctas_per_sm
    };
    let raw_regs = estimated.regs_per_thread;
    let gran = reported.reg_alloc_granularity;
    let aligned_regs = if raw_regs == 0 {
        0
    } else {
        raw_regs.checked_next_multiple_of(gran)?
    };
    let regs_per_cta = u64::from(aligned_regs).checked_mul(u64::from(estimated.block_threads))?;
    let by_reg = if regs_per_cta > 0 {
        (u64::from(reported.max_regs_per_sm) / regs_per_cta).min(u64::from(u32::MAX)) as u32
    } else {
        reported.max_ctas_per_sm
    };
    Some(reported.max_ctas_per_sm.min(by_warp).min(by_smem).min(by_reg))
}

/// Exact local-memory spill traffic demand (`local_bytes_per_thread * active_threads`)
/// added when a loaded kernel reports `local_bytes_per_thread > 0`.
fn local_spill_traffic_bytes(
    spec: &PhysicalCandidateSpec,
    loaded: &seismic_schedule::planner::FormedKernelResources,
) -> u64 {
    seismic_schedule::planner::DagLaunchNode::local_spill_traffic_bytes(spec, loaded)
}

/// Returns `Some(LoadedThresholdCrossing)` iff `loaded` crosses an occupancy,
/// local-spill, or block-geometry threshold relative to `estimated`.
fn detect_loaded_threshold_crossing(
    estimated: &PhysicalCandidateSpec,
    loaded: &seismic_schedule::planner::FormedKernelResources,
    device_spec: &DeviceSpec,
) -> Option<LoadedThresholdCrossing> {
    if loaded.block_threads != estimated.block_threads {
        return Some(LoadedThresholdCrossing::BlockThreadsMismatch {
            estimated_block_threads: estimated.block_threads,
            loaded_block_threads: loaded.block_threads,
        });
    }
    if loaded.local_bytes_per_thread > 0 {
        return Some(LoadedThresholdCrossing::LocalSpill {
            local_bytes_per_thread: loaded.local_bytes_per_thread,
            spill_traffic_bytes: local_spill_traffic_bytes(estimated, loaded),
        });
    }
    if let Some(est_blocks) = estimated_blocks_per_sm(estimated, device_spec) {
        let loaded_blocks = loaded.max_blocks_per_sm.get();
        if loaded_blocks < est_blocks {
            return Some(LoadedThresholdCrossing::OccupancyDrop {
                estimated_blocks_per_sm: est_blocks,
                loaded_blocks_per_sm: loaded_blocks,
            });
        }
    }
    None
}

fn apply_loaded_launch_charges(
    units: &mut [ComposedLaunchUnit],
    charges: &[seismic_schedule::planner::FormedKernelResources],
) {
    assert_eq!(units.len(), charges.len());
    for (unit, &charged) in units.iter_mut().zip(charges.iter()) {
        if unit.loaded.is_none() && charged.local_bytes_per_thread > 0 {
            let spill_bytes = local_spill_traffic_bytes(&unit.launch_payload.physical_spec, &charged);
            unit.launch_payload.physical_spec.global_bytes = unit
                .launch_payload
                .physical_spec
                .global_bytes
                .saturating_add(spill_bytes);
        }
        unit.loaded = Some(charged);
    }
}

fn reconcile_launches(
    units: &mut [ComposedLaunchUnit],
    charges: &Arc<[seismic_schedule::planner::FormedKernelResources]>,
) -> Result<Arc<[seismic_schedule::planner::FormedKernelResources]>, String> {
    validate_loaded_reports(units, charges, 1)?;
    apply_loaded_launch_charges(units, charges);
    Ok(Arc::clone(charges))
}

fn validate_loaded_reports<'a>(
    units: &[ComposedLaunchUnit],
    charges: &'a Arc<[seismic_schedule::planner::FormedKernelResources]>,
    required_ctas: u32,
) -> Result<&'a Arc<[seismic_schedule::planner::FormedKernelResources]>, String> {
    assert_eq!(charges.len(), units.len(), "one resource report per admitted launch");
    for (unit, charged) in units.iter().zip(charges.iter()) {
        assert_eq!(charged.block_threads, unit.launch_payload.physical_spec.block_threads,
            "the selected block must match the actual dispatch");
        if charged.max_blocks_per_sm.get() < required_ctas {
            return Err(format!("loaded block residency below required {required_ctas}"));
        }
    }
    Ok(charges)
}

fn loaded_reports<'a>(
    units: &[ComposedLaunchUnit],
    kernel: &'a FormedCompiledKernel,
    required_ctas: u32,
) -> Result<&'a Arc<[seismic_schedule::planner::FormedKernelResources]>, String> {
    let charges = kernel.route().cuda_reports()
        .expect("driver residency requires a reporting backend");
    validate_loaded_reports(units, charges, required_ctas)
}

/// Compact provenance pairing a composed-span root with the specific
/// realization index scoped to that root. Cross-root equality always checks
/// structural `ComposedRegion` equality, never raw index or hash alone.
#[derive(Clone)]
struct RealizationRef {
    root: Arc<ComposedRegion>,
    index: usize,
}

impl RealizationRef {
    fn new(root: Arc<ComposedRegion>, index: usize) -> Self {
        assert!(
            index < root.realization_count(),
            "realization index {index} out of bounds for span with {} realizations",
            root.realization_count(),
        );
        Self { root, index }
    }

    fn as_composed(&self) -> &ComposedRegion {
        self.root
            .realization(self.index)
            .expect("RealizationRef index verified at construction")
    }

    fn to_arc(&self) -> Arc<ComposedRegion> {
        self.root
            .realization_arc(self.index)
            .expect("RealizationRef index verified at construction")
    }

    fn same_structure(&self, other: &Self) -> bool {
        same_composed_region(self.as_composed(), other.as_composed())
    }
}

/// Replay the admitted physical proposal directly from its immutable
/// [`SpanTemplate`] and [`ChoiceCoord`] without retaining or rebuilding a
/// second lowered program or scheduled graph.
#[derive(Clone)]
struct RegionWitness {
    realization: RealizationRef,
    template: Arc<SpanTemplate>,
    coord: ChoiceCoord,
    verified: SharedRegionRealization,
    exchange: Option<CollectiveRealization>,
    loaded: Option<Arc<[seismic_schedule::planner::FormedKernelResources]>>,
    comparison_digest: Option<[u8; 32]>,
}

/// The verified, projected launch range, its realization identity, and its
/// contributing members are the entire component of the canonical order.
/// Delegates exhaustively to single-owner `seismic_schedule::identity`
/// (`BoundExecutionKey`, `GroupExecutionKey`, `CodeFamilyKey`, `DomainGuard`,
/// `BoundaryContract`) so `canonical_key` and `same_canonical_execution` share
/// one structural definition and cannot disagree on `MatrixChunkedWy`,
/// `eligibility`, `BoundaryContract`, or `effects`.
fn canonical_group_key(
    composed: &ComposedRegion,
    region: &RegionAlternative,
    range: std::ops::Range<usize>,
) -> [u8; 32] {
    let vfds = &composed.cache_key.vertical_fusion_decisions;
    if range.start == 0 && range.end == region.launch_units.len() {
        return *BoundExecutionKey::from_region_alternative(region, ParamBinding::Unit, vfds)
            .as_bytes();
    }
    let units = &region.launch_units[range.clone()];
    let group_edges: Vec<_> = region
        .internal_edges
        .iter()
        .filter(|e| range.contains(&e.from) && range.contains(&e.to))
        .cloned()
        .collect();
    let units_cf = CodeFamilyKey::from_launch_units(units);
    let mut digest = Sha256::new();
    digest.update(b"seismic.identity.canonical-group.v2\0");
    if !vfds.is_empty() {
        digest.update(BoundExecutionKey::compose_groups(&[], &[], vfds).as_bytes());
    }
    let mut group_members = region.origin_sub_dags.iter().filter(|member| {
        member
            .launch_indices
            .iter()
            .any(|&i| range.contains(&(i as usize)))
    });
    if let Some(first) = group_members.next() {
        let first_boundary = BoundaryContract {
            inputs: Vec::new(),
            escaping_outputs: Vec::new(),
            alias_lifetime: AliasLifetimeContract::default(),
            domain: DomainGuard::from(&first.alternative.eligibility),
            effects: EffectBarrierContract {
                max_fence_scope: None,
                preserves_exact_order: false,
                has_external_sync: false,
            },
            exchange: region.exchange.clone(),
        };
        let first_key = GroupExecutionKey::from_parts(
            units_cf,
            ParamBinding::Unit,
            &first_boundary,
            &first.alternative,
            &first.local_layout,
            &first.derived_fences,
            &[],
            units,
            &group_edges,
        );
        digest.update(first.origin.entry_instance.0.to_le_bytes());
        digest.update(first.origin.stmt_id.0.to_le_bytes());
        digest.update((first.launch_indices.len() as u64).to_le_bytes());
        for &li in &first.launch_indices {
            digest.update(li.to_le_bytes());
        }
        digest.update((first.phase_provenance.len() as u64).to_le_bytes());
        for phase in &first.phase_provenance {
            digest.update(phase.local_launch_index.to_le_bytes());
            digest.update(phase.local_phase_index.to_le_bytes());
            digest.update(phase.physical_launch_index.to_le_bytes());
            digest.update(phase.physical_phase_index.to_le_bytes());
        }
        digest.update(first_key.as_bytes());

        for member in group_members {
            digest.update(member.origin.entry_instance.0.to_le_bytes());
            digest.update(member.origin.stmt_id.0.to_le_bytes());
            digest.update((member.launch_indices.len() as u64).to_le_bytes());
            for &li in &member.launch_indices {
                digest.update(li.to_le_bytes());
            }
            digest.update((member.phase_provenance.len() as u64).to_le_bytes());
            for phase in &member.phase_provenance {
                digest.update(phase.local_launch_index.to_le_bytes());
                digest.update(phase.local_phase_index.to_le_bytes());
                digest.update(phase.physical_launch_index.to_le_bytes());
                digest.update(phase.physical_phase_index.to_le_bytes());
            }
            let member_cf = CodeFamilyKey::from_alternative(
                &member.alternative,
                &member.local_layout,
                &member.derived_fences,
            );
            let member_boundary = BoundaryContract {
                inputs: Vec::new(),
                escaping_outputs: Vec::new(),
                alias_lifetime: AliasLifetimeContract::default(),
                domain: DomainGuard::from(&member.alternative.eligibility),
                effects: EffectBarrierContract {
                    max_fence_scope: None,
                    preserves_exact_order: false,
                    has_external_sync: false,
                },
                exchange: None,
            };
            let member_key = GroupExecutionKey::from_parts(
                member_cf,
                ParamBinding::Unit,
                &member_boundary,
                &member.alternative,
                &member.local_layout,
                &member.derived_fences,
                &[],
                &[],
                &[],
            );
            digest.update(member_key.as_bytes());
        }
    } else if let Some(u0) = units.first() {
        let synthetic_alt = ExecutableAlternative {
            payload: u0.payload.clone(),
            diagnostic_label: u0.diagnostic_label,
            phases: u0.launch_payload.phases.clone(),
            selected_planes: u0.selected_planes.clone(),
            local_temps: u0.local_temps.clone(),
            eligibility: region.alternative.eligibility.clone(),
            proof_obligations: u0.proof_obligations.clone(),
            bind_requirements: u0.bind_requirements.clone(),
            physical_spec: u0.launch_payload.physical_spec.clone(),
        };
        let boundary = BoundaryContract {
            inputs: Vec::new(),
            escaping_outputs: Vec::new(),
            alias_lifetime: AliasLifetimeContract::default(),
            domain: DomainGuard::generic(),
            effects: EffectBarrierContract {
                max_fence_scope: None,
                preserves_exact_order: false,
                has_external_sync: false,
            },
            exchange: region.exchange.clone(),
        };
        let key = GroupExecutionKey::from_parts(
            units_cf,
            ParamBinding::Unit,
            &boundary,
            &synthetic_alt,
            &u0.local_layout,
            &u0.derived_fences,
            &[],
            units,
            &group_edges,
        );
        digest.update(key.as_bytes());
    }
    digest.finalize().into()
}

impl AdmittedRegion for RegionWitness {
    fn canonical_key(&self) -> Vec<[u8; 32]> {
        let region = self.restore();
        let composed = self.realization.as_composed();
        let topo = self
            .template
            .topology(self.coord.topology)
            .expect("RegionWitness coord references unknown topology");
        let mut cursor = 0usize;
        self.coord
            .choices
            .iter()
            .enumerate()
            .map(|(slot, &(fi, _))| {
                let g = topo.active_groups[slot];
                let len = family_launch_count(&self.template.groups[g].families[fi as usize].family);
                let range = cursor..cursor + len;
                cursor += len;
                canonical_group_key(composed, &region, range)
            })
            .collect()
    }

    fn same_canonical_execution(&self, other: &Self) -> bool {
        let lhs = self.restore();
        let rhs = other.restore();
        let lhs_composed = self.realization.as_composed();
        let rhs_composed = other.realization.as_composed();
        self.exchange == other.exchange
            && self.realization.same_structure(&other.realization)
            && BoundExecutionKey::from_region_alternative(
                &lhs,
                ParamBinding::Unit,
                &lhs_composed.cache_key.vertical_fusion_decisions,
            ) == BoundExecutionKey::from_region_alternative(
                &rhs,
                ParamBinding::Unit,
                &rhs_composed.cache_key.vertical_fusion_decisions,
            )
            && same_unformed_realization(&self.verified.materialize(), &other.verified.materialize())
    }

    fn restore(&self) -> RegionAlternative {
        let mut ra = self.template.materialize_coord(&self.coord);
        self.verified.project_into(&mut ra);
        ra.exchange.clone_from(&self.exchange);
        if let Some(charges) = &self.loaded {
            apply_loaded_launch_charges(&mut ra.launch_units, charges);
        }
        ra
    }
}

/// Selected verified realization together with the exact `ComposedRegion`
/// realization it was lowered and admitted against.
#[derive(Clone)]
struct SelectedRegionRealization {
    realization: RealizationRef,
    verified: VerifiedRegionRealization,
}

impl PartialEq for SelectedRegionRealization {
    fn eq(&self, other: &Self) -> bool {
        self.realization.same_structure(&other.realization) && self.verified == other.verified
    }
}

impl std::fmt::Debug for SelectedRegionRealization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectedRegionRealization")
            .field("realization_index", &self.realization.index)
            .field(
                "vertical_fusion_decisions",
                &self.realization.as_composed().cache_key.vertical_fusion_decisions,
            )
            .field("verified", &self.verified)
            .finish()
    }
}

impl std::ops::Deref for SelectedRegionRealization {
    type Target = VerifiedRegionRealization;
    fn deref(&self) -> &Self::Target {
        &self.verified
    }
}

struct Selection {
    witness_keys: Vec<Vec<[u8; 32]>>,
    search_result: GlobalPartitionSearchResult,
    winning_realizations: Vec<SelectedRegionRealization>,
    challenger: Option<Box<Challenger<SelectedRegionRealization>>>,
}

fn prepare_source<S>(
    spec: &RegionEntrySourceSpec<S>,
    lifted: Arc<LiftedRegionEntry>,
) -> Result<(SourceEntry, Vec<StepOpPortDesc>, Vec<StepOpPortDesc>), CompilationError> {
    let (derived_domain, derived_res) =
        derive_domain_and_resources_from_lifted(&lifted.lifted.program);
    let effective_domain =
        if spec.parallel_domain.row_extent.is_some() || spec.parallel_domain.col_extent.is_some() {
            spec.parallel_domain.clone()
        } else {
            derived_domain
        };
    let effective_res = EntryResourceEstimate {
        smem_bytes: spec
            .resource_estimate
            .smem_bytes
            .max(derived_res.smem_bytes),
        regs_per_thread: spec
            .resource_estimate
            .regs_per_thread
            .max(derived_res.regs_per_thread),
    };
    let SourcePorts {
        bindings,
        inputs,
        outputs,
    } = source_ports(spec, &lifted)?;
    let source = SourceEntry {
        entry_name: spec.entry_name.clone(),
        // A source-only change to a where clause can leave the emitted body
        // and all staged arguments identical while changing legal calls.
        bindings_signature: crate::telemetry::hex(lifted.mono_entry.identity.digest()),
        lifted,
        ports: bindings,
        domain: effective_domain,
        resources: effective_res,
    };
    Ok((source, inputs, outputs))
}

fn prepare_program_source<S: AsRef<str>>(
    spec: &RegionEntrySourceSpec<S>,
    precision: &PrecisionContract,
) -> Result<(SourceEntry, Vec<StepOpPortDesc>, Vec<StepOpPortDesc>), CompilationError> {
    let lifted = lift_computation_entry_for_region(
        spec.source.as_ref(),
        &spec.entry_name,
        &spec.bindings,
        &spec.precision.intersect(precision),
    )?;
    prepare_source(spec, lifted)
}

struct PreparedSources {
    sources: Vec<SourceEntry>,
    dag_nodes: Vec<StepOperatorNode>,
    predecessors: Option<Vec<Vec<usize>>>,
}

fn prepare_sources_and_dag<S: AsRef<str>>(
    entries: &[RegionEntrySourceSpec<S>],
    region_regime: RegionDispatchRegime,
    precision: &PrecisionContract,
    validate_known_dims: bool,
    graph: Option<&ComposedStepGraph>,
) -> Result<PreparedSources, CompilationError> {
    // Project each checked entry once. Candidate spans resolve local names
    // and materialization without reconstructing the port inventory.
    let mut sources = Vec::with_capacity(entries.len());
    let mut dag_nodes = Vec::with_capacity(entries.len());
    for (idx, spec) in entries.iter().enumerate() {
        let (source, inputs, outputs) = prepare_program_source(spec, precision)?;
        if validate_known_dims {
            // Every supplied extent must identify a dimension of this entry.
            // Otherwise an unrelated key could change pricing and problem
            // identity without ever binding an operand.
            let dimensions = &source.lifted.mono_entry.schema.dimensions;
            if let Some(name) = spec.bindings.known_dims.keys()
                .find(|name| !dimensions.iter().any(|dim| &dim.name == *name))
            {
                return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
                    detail: format!("unknown dimension {name} for {}", source.entry_name),
                }));
            }
        }
        dag_nodes.push(StepOperatorNode {
            node_idx: idx,
            entry_name: source.entry_name.clone(),
            bindings_signature: source.bindings_signature.clone(),
            regime: region_regime,
            parallel_domain: source.domain.clone(),
            barrier_flags: spec.barrier_flags,
            resource_estimate: source.resources,
            shared_input_key: spec.shared_input_key.clone(),
            inputs,
            outputs,
        });
        sources.push(source);
    }

    // Entry order is graph insertion order. Opaque IDs can be sparse and
    // independent branches can admit more than one topological ordering.
    // Resolve each edge through the sealed graph's index. The scheduler checks
    // cardinality and issue order once, together with the tensor dependencies.
    let predecessors = graph.map(|graph| {
        // The command read separates two launches. Neither its producing
        // port nor the conditional entry can become part of another ABI.
        // A skipped grid must never suppress an unconditional sibling.
        for (idx, node) in graph.nodes().iter().enumerate() {
            if let super::StepNodeKind::KernelLaunch { indirect_grid: Some(grid), .. } = &node.kind {
                for pos in std::iter::once(idx).chain(grid.producer.map(|id| graph.node_by_id[&id])) {
                    if let Some(entry) = dag_nodes.get_mut(pos) {
                        entry.barrier_flags.has_sync_or_event_barrier = true;
                    }
                }
            }
        }
        graph.nodes().iter()
            .map(|node| node.predecessors.iter().map(|id| graph.node_by_id[id]).collect())
            .collect::<Vec<Vec<usize>>>()
    });
    Ok(PreparedSources {
        sources,
        dag_nodes,
        predecessors,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_prepared_sources<S: AsRef<str>>(
    purpose: SearchPurpose<'_>,
    entries: &[RegionEntrySourceSpec<S>],
    prepared: &PreparedSources,
    region_regime: RegionDispatchRegime,
    target: PlanningTarget<'_>,
    options: &ScheduleProgramOptions,
    effective_search_ctx: ComposedSearchContext<'_>,
) -> Result<SearchProgress<Selection>, CompilationError> {
    let device_spec = target.spec();
    partition_via_composed_frontiers(
        purpose,
        &prepared.dag_nodes,
        target,
        options,
        effective_search_ctx,
        prepared.predecessors.as_deref(),
        |idx| &entries[idx].bindings,
        |node_indices, elided_values, cache| {
            source_span(
                &prepared.sources,
                region_regime,
                node_indices,
                elided_values,
                device_spec,
                Some(cache),
            )
            .map(|span| span.composed)
        },
    )
    .map_err(|err| {
        CompilationError::Codegen(crate::compile_bridge::CompileBridgeError::AbiMismatch {
            entry_name: "region_partition".to_owned(),
            detail: err.to_string(),
        })
    })
}

fn plan_sources<S: AsRef<str>>(
    purpose: SearchPurpose<'_>,
    entries: &[RegionEntrySourceSpec<S>],
    region_regime: RegionDispatchRegime,
    target: PlanningTarget<'_>,
    options: &ScheduleProgramOptions,
    effective_search_ctx: ComposedSearchContext<'_>,
    graph: Option<&ComposedStepGraph>,
) -> Result<SourcePlan<SearchProgress<Selection>>, CompilationError> {
    let prepared = prepare_sources_and_dag(
        entries,
        region_regime,
        &options.precision,
        purpose.comparison.is_some(),
        graph,
    )?;
    let selection = plan_prepared_sources(
        purpose,
        entries,
        &prepared,
        region_regime,
        target,
        options,
        effective_search_ctx,
    )?;
    Ok(SourcePlan {
        sources: prepared.sources,
        selection,
    })
}

#[cfg(feature = "fixtures")]
pub(crate) fn compile_selected_entry(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
    device: &DeviceSpec,
    options: &ScheduleProgramOptions,
    select: impl FnOnce(&ComposedRegion, &ScheduleProgramOptions) -> WinningRegionExecution,
) -> Result<CompiledRegion, CompilationError> {
    let request = EntryRequest::new(source, entry_name, spec, precision, device, options);
    let (source, _, _) = prepare_program_source(&request.entry, &options.precision)?;
    let sources = [source];
    let span = request.span(&sources)?;
    let composed = &span.composed;
    let scoped = scoped_region_options(options, 1, &[0], |_| spec);
    let selected = select(composed, &scoped);
    let verified = super::super::compile::realize_launches(
        &composed.program, &selected, Some(&composed.stmt_origin_map),
        Some(&composed.val_equiv), device, &scoped, None,
    ).map_err(|err| CompilationError::Schedule(err.into()))?;
    request.compile(&span, RegionImplementation::Scheduled(&selected, verified))
}

pub(crate) fn compile_entry(
    source: EntrySource<'_>,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
    device: &DeviceSpec,
    options: &ScheduleProgramOptions,
) -> Result<CompiledRegion, CompilationError> {
    let request = EntryRequest::new(source.source(), entry_name, spec, precision, device, options);
    let winning;
    let (sources, selected_composed, implementation) = match source {
        EntrySource::Program(_) => {
            let plan = request.plan(SearchPurpose {
                objective: SearchObjective::Qualify,
                ..SearchPurpose::default()
            })?;
            winning = plan.selection.search_result.winning_execution(0);
            let [chosen]: [_; 1] = plan.selection.winning_realizations.try_into()
                .expect("single entry selects one region");
            (
                plan.sources,
                Some(chosen.realization.to_arc()),
                RegionImplementation::Scheduled(&winning, chosen.verified),
            )
        }
        EntrySource::Authored(entry) => {
            let lifted = lift_checked_entry(
                entry.program, entry_name, spec, &precision.intersect(&options.precision),
            )?;
            let (source, _, _) = prepare_source(&request.entry, lifted)?;
            (vec![source], None, RegionImplementation::Authored(entry))
        }
    };
    let span = match selected_composed {
        Some(composed) => span_bindings_for_realization(&sources, &[0], &[], composed),
        None => request.span(&sources)?,
    };
    request.compile(&span, implementation)
}

/// The ordinary entry and a privately measured pair share composition,
/// specialization, admission and emission. Only the number of surviving
/// realizations retained from the scheduler differs.
struct EntryRequest<'a> {
    entry: RegionEntrySourceSpec<&'a str>,
    device: &'a DeviceSpec,
    options: &'a ScheduleProgramOptions,
    dispatch_regime: RegionDispatchRegime,
    history_tokens: Option<seismic_measure::pricing::ObservedHistory>,
    scan_visits: Option<seismic_measure::pricing::RecurrentScanVisits>,
}

impl<'a> EntryRequest<'a> {
    fn new(
        source: &'a str,
        name: &str,
        bindings: &StagedBindings,
        precision: &PrecisionContract,
        device: &'a DeviceSpec,
        options: &'a ScheduleProgramOptions,
    ) -> Self {
        Self {
            entry: RegionEntrySourceSpec {
                source,
                entry_name: name.to_owned(),
                bindings: bindings.clone(),
                precision: precision.clone(),
                port_wires: vec![],
                barrier_flags: Default::default(),
                shared_input_key: None,
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            },
            device,
            options,
            dispatch_regime: RegionDispatchRegime::General,
            history_tokens: None,
            scan_visits: None,
        }
    }

    fn plan(&self, purpose: SearchPurpose<'_>) -> Result<SourcePlan, CompilationError> {
        let SourcePlan { sources, selection } = self.plan_on(PlanningTarget::Unpriced(self.device), purpose)?;
        Ok(SourcePlan { sources, selection: selection.complete() })
    }

    fn prepare_sources(&self, validate_known_dims: bool) -> Result<PreparedSources, CompilationError> {
        prepare_sources_and_dag(
            std::slice::from_ref(&self.entry),
            self.dispatch_regime,
            &self.options.precision,
            validate_known_dims,
            None,
        )
    }

    fn plan_prepared_on(
        &self,
        prepared: &PreparedSources,
        target: PlanningTarget<'_>,
        purpose: SearchPurpose<'_>,
    ) -> Result<SearchProgress<Selection>, CompilationError> {
        let history_map = self
            .history_tokens
            .clone()
            .map(|h| BTreeMap::from([(0usize, h)]));
        let scan_visits_map = self
            .scan_visits
            .clone()
            .map(|v| BTreeMap::from([(0usize, v)]));
        plan_prepared_sources(
            purpose,
            std::slice::from_ref(&self.entry),
            prepared,
            self.dispatch_regime,
            target,
            self.options,
            ComposedSearchContext {
                history_tokens: history_map.as_ref(),
                scan_visits: scan_visits_map.as_ref(),
                ..ComposedSearchContext::default()
            },
        )
    }

    fn plan_on(&self, target: PlanningTarget<'_>, purpose: SearchPurpose<'_>) -> Result<SourcePlan<SearchProgress<Selection>>, CompilationError> {
        let prepared = self.prepare_sources(purpose.comparison.is_some())?;
        let selection = self.plan_prepared_on(&prepared, target, purpose)?;
        Ok(SourcePlan {
            sources: prepared.sources,
            selection,
        })
    }

    fn span<'s>(&self, sources: &'s [SourceEntry]) -> Result<ComposedSourceSpan<'s>, CompilationError> {
        compose_source_entries_span(sources, self.dispatch_regime, &[0], &[], self.device)
            .map_err(|err| CompilationError::Schedule(ScheduleError::PlanBuild { detail: err.to_string() }))
    }

    fn compile(
        &self,
        span: &ComposedSourceSpan<'_>,
        implementation: RegionImplementation<'_>,
    ) -> Result<CompiledRegion, CompilationError> {
        let dims = ScopedRegionKnownDims::from_region_entries(std::slice::from_ref(&self.entry), &[0]);
        compile_region(
            &self.entry.entry_name,
            &span.composed,
            implementation,
            &span.region_lifted_refs,
            &span.region_port_bindings,
            &dims.per_entry,
            self.device,
            self.options,
        )
    }
}

pub(crate) struct EntryBody {
    pub body: Arc<CompiledRegion>,
    pub kernel: FormedCompiledKernel,
}

/// Formation identifies the program and compiler flags. Its sealed dispatch
/// independently identifies ordered operations, binding ABI, scratch and
/// launch geometry. Neither incorporates proposal labels or predicted time.
fn dispatch_digest(kernel: &FormedCompiledKernel) -> [u8; 32] {
    kernel.prepared().dispatch_layout().manifest.as_ref()
        .expect("a compiled entry has a sealed dispatch manifest")
        .graph_compat_digest
}

fn same_formed_execution(a: &FormedCompiledKernel, b: &FormedCompiledKernel) -> bool {
    a.artifact_identity() == b.artifact_identity() && dispatch_digest(a) == dispatch_digest(b)
}

struct SelectedEntry {
    composed: Arc<ComposedRegion>,
    execution: WinningRegionExecution,
    digest: [u8; 32],
    formed: EntryBody,
}

struct EntryDecision {
    selected: SelectedEntry,
    other: Option<(SelectedEntry, DagCriticalPathCost)>,
    search: GlobalPartitionSearchResult,
    comparison_history: Vec<String>,
}

impl EntryRequest<'_> {
    /// The handles are private to one entry, specialization, and opening.
    /// Retain every newly observed alternative throughout the decision. A
    /// previously losing implementation may replace either member of a pair.
    fn form(
        &self,
        target: FormationTarget<'_>,
        compare: bool,
        mode: EntryFormMode,
        seed: Option<([u8; 32], EntryBody)>,
    ) -> Result<EntryDecision, CompilationError> {
        if mode == EntryFormMode::FixedExactUnranked {
            assert!(
                !compare,
                "fixed exact unranked entries cannot host a paired comparison"
            );
            assert_eq!(
                self.entry.precision,
                PrecisionContract::Exact,
                "fixed exact unranked formation requires PrecisionContract::Exact"
            );
        }
        let entry_name = &self.entry.entry_name;
        let unavailable = |reason: &str| CompilationError::Schedule(ScheduleError::PlanBuild {
            detail: format!("cannot compare {entry_name}: {reason}"),
        });
        let cache = match target {
            FormationTarget::Opened(device) => super::super::dispatch::device_index_cache(device),
            FormationTarget::Inspection => Arc::new(super::super::ValidatedIndexCache::new()),
        };
        let search_target = match target {
            FormationTarget::Opened(device) => PlanningTarget::Calibrated(device.device_physics()),
            FormationTarget::Inspection => PlanningTarget::Unpriced(self.device),
        };
        let reconcile = matches!(target, FormationTarget::Opened(_))
            && self.device.limits().residency.reported().is_some();
        let mut formed: HashMap<_, _> = seed.into_iter().collect();
        let mut rejected = HashMap::<[u8; 32], RejectedLaunch>::new();
        let mut resource_reports = HashMap::<
            [u8; 32],
            Result<Arc<[seismic_schedule::planner::FormedKernelResources]>, RejectedLaunch>,
        >::new();
        let mut baseline_known = false;
        let mut comparison_history = Vec::new();
        let mut replay = FormationReplay::default();
        let mut denied = DeniedSelections::new();
        let mut threshold_repriced = HashSet::<[u8; 32]>::new();
        let mut reprice_with_loaded = false;
        let objective = mode.objective(target);
        let load_witness = reconcile && objective.canonical();
        let prepared_sources = self.prepare_sources(compare)?;
        loop {
            let lookup = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
                let key = realization_proposal_digest(composed, proposal);
                rejected.get(&key).map(Err)
                    .or_else(|| {
                        formed.get(&key).map(|entry| {
                            Ok(entry
                                .kernel
                                .route()
                                .cuda_reports()
                                .expect("driver residency requires a reporting backend"))
                        })
                    })
                    .or_else(|| {
                        realization_code_resource_proposal_digest(composed, proposal)
                            .and_then(|ck| resource_reports.get(&ck).map(Result::as_ref))
                    })
            };
            let purpose = SearchPurpose {
                objective,
                admissions: None,
                comparison: compare.then_some(&formed),
                denied: load_witness.then_some(&denied),
                replay: (reconcile && !load_witness).then_some(&mut replay),
                loaded: if reconcile && !load_witness {
                    Some(if compare {
                        ReportSource::Lookup(&lookup)
                    } else if formed.is_empty() && rejected.is_empty() && resource_reports.is_empty() {
                        ReportSource::Cold
                    } else {
                        ReportSource::Deferred(&lookup)
                    })
                } else if reprice_with_loaded {
                    Some(ReportSource::Lookup(&lookup))
                } else {
                    None
                },
            };
            let selection = self.plan_prepared_on(&prepared_sources, search_target, purpose)?;
            let sources = &prepared_sources.sources;
            let before = formed.len();
            let form_body = |composed: Arc<ComposedRegion>, execution: &WinningRegionExecution, verified| {
                let span = span_bindings_for_realization(sources, &[0], &[], composed);
                let body = self.compile(&span, RegionImplementation::Scheduled(execution, verified))?;
                let prepared = body.prepare(entry_name, &self.entry.bindings, self.device, Arc::clone(&cache));
                if compare {
                    require_measurement_extents(&prepared)?;
                }
                let kernel = form_prepared(target, prepared)?;
                Ok(EntryBody { body: Arc::new(body), kernel })
            };
            let selection = match selection {
                SearchProgress::Complete(plan) => plan,
                SearchProgress::FormationRequired(decision) => {
                    let seed_phys = match target {
                        FormationTarget::Opened(dev) => Some(dev.device_physics()),
                        FormationTarget::Inspection => None,
                    };
                    replay.request_with_cold_seed(
                        &decision,
                        seed_phys.map(|v| v.as_ref()),
                        self.options.min_ctas_per_sm.max(1),
                    );
                    let mut pending = replay.pending().peekable();
                    while pending.peek().is_some() {
                        let mut seen = HashSet::new();
                        let tasks = pending.by_ref().take(seismic_threads::share().get())
                            .filter_map(|(nodes, elided, witness)| {
                                assert_eq!(nodes, [0]);
                                assert!(elided.is_empty());
                                let composed = witness.realization.to_arc();
                                let execution = witness.restore().into_execution(0, nodes.to_vec());
                                let digest = realization_resolved_digest(&composed, &execution);
                                let code_key = realization_code_resource_resolved_digest(&composed, &execution);
                                if formed.contains_key(&digest)
                                    || rejected.contains_key(&digest)
                                    || code_key.is_some_and(|ck| resource_reports.contains_key(&ck))
                                {
                                    return None;
                                }
                                seen.insert(code_key.unwrap_or(digest))
                                    .then_some((digest, code_key, composed, execution, witness.verified))
                            }).collect::<Vec<_>>();
                        let batch = seismic_threads::pool::par_for_results(&tasks, |(digest, code_key, composed, execution, verified)| {
                            classify_formation(form_body(Arc::clone(composed), execution, verified.materialize()))
                                .map(|body| (*digest, *code_key, body))
                        })?;
                        for (digest, code_key, result) in batch {
                            if reconcile {
                                if let Some(ck) = code_key {
                                    let report = match &result {
                                        Ok(body) => Ok(Arc::clone(
                                            body.kernel
                                                .route()
                                                .cuda_reports()
                                                .expect("driver residency requires a reporting backend"),
                                        )),
                                        Err(reason) => Err(reason.clone()),
                                    };
                                    resource_reports.entry(ck).or_insert(report);
                                }
                            }
                            match result {
                                Ok(body) => { assert!(formed.insert(digest, body).is_none()); }
                                Err(reason) => { assert!(rejected.insert(digest, reason).is_none()); }
                            }
                        }
                    }
                    continue;
                }
            };
            let Selection { mut search_result, winning_realizations, witness_keys, challenger } = selection;
            let [chosen]: [_; 1] = winning_realizations.try_into().expect("entry has one region");
            let mut admit = |execution: WinningRegionExecution, chosen: SelectedRegionRealization| {
                let composed = chosen.realization.to_arc();
                let digest = realization_resolved_digest(&composed, &execution);
                let code_key = realization_code_resource_resolved_digest(&composed, &execution);
                let fresh = if let std::collections::hash_map::Entry::Vacant(slot) = formed.entry(digest) {
                    match classify_formation(form_body(Arc::clone(&composed), &execution, chosen.verified))? {
                        Ok(body) => {
                            if reconcile {
                                if let Some(ck) = code_key {
                                    resource_reports.entry(ck).or_insert_with(|| {
                                        Ok(Arc::clone(
                                            body.kernel
                                                .route()
                                                .cuda_reports()
                                                .expect("driver residency requires a reporting backend"),
                                        ))
                                    });
                                }
                            }
                            slot.insert(body);
                        }
                        Err(reason) => {
                            if reconcile {
                                if let Some(ck) = code_key {
                                    resource_reports.entry(ck).or_insert_with(|| Err(reason.clone()));
                                }
                            }
                            if load_witness {
                                let group = &search_result.plan.regions[0];
                                let denied = denied.entry((group.node_indices.clone(), group.elided_values.clone())).or_default();
                                let [key] = witness_keys.as_slice() else { unreachable!("entry has one region") };
                                assert!(!denied.contains(key), "the rejected assignment must be removed");
                                denied.push(key.clone());
                            } else {
                                assert!(reconcile && rejected.insert(digest, reason).is_none());
                            }
                            return Ok(None);
                        }
                    }
                    true
                } else {
                    false
                };
                Ok::<_, CompilationError>(Some(((digest, composed, execution), fresh)))
            };
            let Some((selected, fresh)) = admit(search_result.winning_execution(0), chosen)? else {
                continue;
            };
            let other = if compare {
                // Record the provisional candidate before observing the rival.
                // A later change is attributable to additional evidence.
                let key = crate::telemetry::hex(&selected.0);
                if !baseline_known {
                    if reconcile && fresh {
                        comparison_history.push(format!("provisional={key}"));
                        continue;
                    }
                    comparison_history.push(format!("baseline={key}"));
                    baseline_known = true;
                }
                let other = *challenger.ok_or_else(|| unavailable("no second admitted implementation"))?;
                let [(execution, verified)]: [_; 1] = other.regions.try_into().expect("entry has one region");
                let Some((rival, _)) = admit(execution, verified)? else { continue };
                comparison_history.push(format!("selected={key} rival={}", crate::telemetry::hex(&rival.0)));
                if same_formed_execution(&formed[&selected.0].kernel, &formed[&rival.0].kernel) {
                    // Different proposals can converge only after emission.
                    // Replay with that equivalence even on targets with no
                    // loaded-resource repricing, so a third choice stays live.
                    if formed.len() == before {
                        return Err(unavailable("both plans formed identical executions"));
                    }
                    continue;
                }
                Some((rival, other.cost))
            } else {
                None
            };
            if load_witness {
                let kernel = &formed[&selected.0].kernel;
                let floor = self.options.min_ctas_per_sm;
                let reports = match loaded_reports(&selected.2.launch_units, kernel, floor) {
                    Ok(reports) => reports,
                    Err(_) => {
                        let group = &search_result.plan.regions[0];
                        let rejected = denied.entry((group.node_indices.clone(), group.elided_values.clone())).or_default();
                        let [key]: [_; 1] = witness_keys.try_into().expect("entry has one region");
                        assert!(!rejected.contains(&key), "driver rejection must remove the assignment");
                        rejected.push(key);
                        formed.remove(&selected.0);
                        continue;
                    }
                };
                if !threshold_repriced.contains(&selected.0) {
                    let crossed = selected
                        .2
                        .launch_units
                        .iter()
                        .zip(reports.iter())
                        .any(|(unit, charge)| {
                            unit.loaded.is_none()
                                && detect_loaded_threshold_crossing(
                                    &unit.launch_payload.physical_spec,
                                    charge,
                                    self.device,
                                )
                                .is_some()
                        });
                    if crossed {
                        threshold_repriced.insert(selected.0);
                        reprice_with_loaded = true;
                        continue;
                    }
                }
                if let PlanningTarget::Calibrated(physics) = search_target {
                    search_result.attach_selected_resources(physics, floor, &[reports.as_ref()])
                        .map_err(|detail| CompilationError::Schedule(ScheduleError::PlanBuild { detail }))?;
                }
            } else if reconcile && formed.len() != before {
                continue;
            }
            let selected = if load_witness {
                (selected.0, selected.1, search_result.winning_execution(0))
            } else {
                selected
            };
            let mut take = |(digest, composed, execution): ([u8; 32], Arc<ComposedRegion>, WinningRegionExecution)| {
                assert!(!reconcile || execution.launch_units.iter().all(|u| u.loaded.is_some()));
                SelectedEntry {
                    composed,
                    execution,
                    digest,
                    formed: formed.remove(&digest).expect("admitted body retained through selection"),
                }
            };
            return Ok(EntryDecision {
                selected: take(selected),
                other: other.map(|(entry, cost)| (take(entry), cost)),
                search: search_result,
                comparison_history,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn form_live_entry_with_workload(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
    options: &ScheduleProgramOptions,
    history_tokens: Option<&seismic_measure::pricing::ObservedHistory>,
    scan_visits: Option<&seismic_measure::pricing::RecurrentScanVisits>,
    seed: Option<([u8; 32], EntryBody)>,
) -> Result<([u8; 32], EntryBody), CompilationError> {
    let mut request = EntryRequest::new(source, entry_name, spec, precision, device.device_spec(), options);
    request.history_tokens = history_tokens.cloned();
    request.scan_visits = scan_visits.cloned();
    let mut decision = request.form(
        FormationTarget::Opened(device),
        false,
        EntryFormMode::DeviceDefault,
        seed,
    )?;
    authorize_opening(device, &decision.search)?;
    let selected = device.qualification.as_ref().and_then(|log| log.selected(&decision.search));
    decision.selected.formed.kernel.experiment_program = record_selection(
        device,
        &decision.selected.formed.kernel,
        &decision.selected.composed,
        &decision.search,
        0,
        selected,
    )?;
    Ok((decision.selected.digest, decision.selected.formed))
}

/// Validate that an entry is eligible for the fixed, unranked exact-precision
/// formation path. Structurally rejects any non-`Exact` precision contract.
pub fn require_fixed_exact_precision(
    entry_name: &str,
    precision: &PrecisionContract,
) -> Result<(), CompilationError> {
    EntryFormMode::fixed_exact(entry_name, precision).map(|_| ())
}

/// Form an intentionally fixed, unranked exact-precision entry (such as
/// one-time weight-import `packing_bound`) outside ranked inference step
/// graphs, floor claims, and `device.selections`.
///
/// Structurally rejects any non-`Exact` precision contract, always runs under
/// `SearchObjective::Qualify`, never calls `authorize_selection`, never
/// populates the ranked selection cache, and never writes qualification log
/// entries on a non-qualification device.
pub fn form_fixed_exact_entry(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    bindings: &StagedBindings,
    precision: &PrecisionContract,
) -> Result<FormedCompiledKernel, CompilationError> {
    let mode = EntryFormMode::fixed_exact(entry_name, precision)?;
    let target = device.device_spec();
    super::super::compile::validate_device_spec_floor(target)?;
    let options = RowRegime::General.entry_options(target, bindings, precision)?;
    let request = EntryRequest::new(source, entry_name, bindings, precision, target, &options);
    let mut decision = request.form(FormationTarget::Opened(device), false, mode, None)?;
    authorize_entry(device, mode, &decision.search)?;
    let selected = device.qualification.as_ref().and_then(|log| log.selected(&decision.search));
    decision.selected.formed.kernel.experiment_program = record_selection(
        device,
        &decision.selected.formed.kernel,
        &decision.selected.composed,
        &decision.search,
        0,
        selected,
    )?;
    Ok(decision.selected.formed.kernel)
}

/// Pairwise experiments, standing probes and measured steps must all
/// identify the submitted dimensions before timing.
fn require_measurement_extents(
    prepared: &crate::execution::PreparedCompiledKernel,
) -> Result<(), CompilationError> {
    let layout = prepared.dispatch_layout();
    if let Some(dim) = layout.inferred_dim_params.iter().chain(&layout.explicit_dim_params)
        .find(|dim| dim.specialized.is_none())
    {
        return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
            detail: format!("cannot measure {} without exact extent {}", prepared.entry_name(), dim.name),
        }));
    }
    Ok(())
}

/// A private executable to be timed. This handle cannot supply a kernel to
/// the issue path or populate the ordinary device selection cache.
pub struct MeasuredEntry {
    pub(in crate::execution) kernel: Arc<FormedCompiledKernel>,
    pub(in crate::execution) evidence: seismic_measure::MeasuredImplementation,
}

/// Timing values the concrete implementation, without claiming an order
/// over its rivals. The selection must have already completed reconciliation.
fn validate_measurement(
    target: &DeviceSpec,
    search: &GlobalPartitionSearchResult,
) -> Result<(), CompilationError> {
    use seismic_schedule::planner::{DecisionOutcome, PlanObligation};
    use seismic_schedule::planning::partition::{FrontierCut, SearchGap};
    if search.is_qualification() {
        return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
            detail: "a numerical qualification cannot be measured".into(),
        }));
    }
    let reconciled = target.limits().residency.reported().is_some();
    if reconciled && (search.winning_dag.nodes.iter().any(|node| node.residency.is_none())
        || search.plan.regions.iter().any(|region| {
            search.winning_region_alternative(region.region_idx)
                .launch_units.iter().any(|unit| unit.loaded.is_none())
        }))
    {
        return Err(CompilationError::Schedule(ScheduleError::PlanBuild {
            detail: "measurement requires the selected image's loaded resources".into(),
        }));
    }
    // The scheduler admits a complete implementation before attaching the
    // omissions of other spans, interfaces or provider families. A formation
    // request, an unknown coverage cause or a failed selected edge cannot
    // borrow that proof. The latter never yields a complete selection.
    let mut omitted = false;
    for gap in &search.plan.unresolved {
        match gap {
            SearchGap::MissingRates { .. } => {}
            SearchGap::Frontier { cut: FrontierCut::Provider { .. }, .. }
            | SearchGap::NoProviderCoverage { .. }
            | SearchGap::BoundaryConversion { .. }
            | SearchGap::SharedExchange { .. }
            | SearchGap::RegionWidth { .. } => omitted = true,
            // A complete selection with an actual driver report for every
            // selected launch leaves only rival formations in this cut.
            SearchGap::Frontier { cut: FrontierCut::Formation { .. }, .. }
                if reconciled && !search.winning_dag.nodes.is_empty() => omitted = true,
            SearchGap::Frontier { cut: FrontierCut::Formation { .. }, .. } => {
                return Err(CompilationError::Schedule(ScheduleError::PlanBuild {
                    detail: "a pending formation cannot supply a measured image".into(),
                }));
            }
        }
    }
    match search.decision.outcome() {
        DecisionOutcome::NeedsEvidence(gaps)
            if !gaps.is_empty() && gaps.iter().all(|gap| match gap {
                PlanObligation::Unpriced { .. } => true,
                PlanObligation::SearchCoverage => omitted,
                _ => false,
            }) => Ok(()),
        _ => authorize_selection(search),
    }
}

/// Only standing probes store this summary. A measured step has its own
/// per-search receipt and shares the validation without formatting it twice.
fn measurement_gap(
    target: &DeviceSpec,
    search: &GlobalPartitionSearchResult,
) -> Result<Option<String>, CompilationError> {
    validate_measurement(target, search)?;
    Ok(search.decision.authorize(&search.winning_dag.id).err().map(|unresolved| {
        format!(
            "selected {} missing {:?}, {} complete plans examined, outstanding {:?}, {unresolved}",
            search.winning_dag.id, search.winning_cost.service_load.missing,
            search.stats.complete_plans_evaluated, search.plan.unresolved,
        )
    }))
}

pub fn form_measurement_entry(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    bindings: &StagedBindings,
    precision: &PrecisionContract,
    regime: RowRegime,
    batch_m: Option<u32>,
    history_tokens: Option<&seismic_measure::pricing::ObservedHistory>,
) -> Result<MeasuredEntry, CompilationError> {
    let target = device.device_spec();
    if device.is_qualification() {
        return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
            detail: "numerical qualification cannot host a measurement".into(),
        }));
    }
    super::super::compile::validate_device_spec_floor(target)?;
    let options = regime.entry_options(target, bindings, precision)?;
    let mut request = EntryRequest::new(source, entry_name, bindings, precision, target, &options);
    request.dispatch_regime =
        batch_m.map_or(RegionDispatchRegime::General, |m| dispatch_regime(regime, m));
    request.history_tokens = history_tokens.cloned();
    let decision = request.form(
        FormationTarget::Opened(device),
        false,
        EntryFormMode::DeviceDefault,
        None,
    )?;
    let pricing_gap = measurement_gap(target, &decision.search)?;
    let selected = decision.selected;
    let kernel = selected.formed.kernel;
    require_measurement_extents(kernel.prepared())?;
    let evidence = seismic_measure::MeasuredImplementation {
        request: super::super::compile::compile_cache_key(
            source, entry_name, bindings, precision, target, &options,
        ),
        artifact: kernel.artifact_identity().0.clone(),
        dispatch: dispatch_digest(&kernel),
        pricing_gap,
    };
    Ok(MeasuredEntry { kernel: Arc::new(kernel), evidence })
}

/// One physical implementation of the shared problem. Only a fully priced
/// candidate carries a time prediction. Partial costs remain diagnostic.
pub struct KernelCandidate<K> {
    pub kernel: K,
    /// Sealed dispatch identity, separate from the native program artifact.
    pub dispatch_digest: [u8; 32],
    pub predicted_us: Result<f64, seismic_measure::pricing::PriceError>,
    pub missing_rates: Vec<&'static str>,
    pub plan: String,
}

/// Evidence from one search on one device profile. Keep the selected program
/// first and the challenger second, in the order used by the scheduler proof.
pub struct KernelChallenge<K> {
    problem_key: [u8; 32],
    candidates: [KernelCandidate<K>; 2],
    shared_rate_order: Option<ServiceOrderProof>,
}

impl<K> KernelChallenge<K> {
    pub fn problem_key(&self) -> &[u8; 32] {
        &self.problem_key
    }

    pub fn candidates(&self) -> &[KernelCandidate<K>; 2] {
        &self.candidates
    }

    /// A conditional order can hold even when neither time is known.
    /// Without this proof or two priced candidates the pair is unranked.
    pub fn order_for_shared_rates(&self) -> Option<&ServiceOrderProof> {
        self.shared_rate_order.as_ref()
    }
}

impl KernelChallenge<FormedCompiledKernel> {
    /// Attach the public call type to each formed kernel, preserving the
    /// problem identity, operand order and original compiler evidence.
    pub fn map_kernels<K>(
        self,
        mut wrap: impl FnMut(FormedCompiledKernel) -> K,
    ) -> KernelChallenge<K> {
        KernelChallenge {
            problem_key: self.problem_key,
            shared_rate_order: self.shared_rate_order,
            candidates: self.candidates.map(|candidate| KernelCandidate {
                kernel: wrap(candidate.kernel),
                dispatch_digest: candidate.dispatch_digest,
                predicted_us: candidate.predicted_us,
                missing_rates: candidate.missing_rates,
                plan: candidate.plan,
            }),
        }
    }
}

/// Reproduce the production selection and retain one other legal complete
/// plan from the same search. Neither program enters the production entry
/// cache. Formation uses the same open device, compiler and indexed storage.
pub fn form_kernel_challenge(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    bindings: &StagedBindings,
    precision: &PrecisionContract,
    regime: RowRegime,
) -> Result<KernelChallenge<FormedCompiledKernel>, CompilationError> {
    if device.is_qualification() || device.is_step_experiment() {
        return Err(CompilationError::Schedule(ScheduleError::InvalidOption {
            detail: "an isolated opening cannot host a paired benchmark".into(),
        }));
    }
    form_entry_pair(
        FormationTarget::Opened(device), device.device_spec(), source, entry_name,
        bindings, precision, regime,
    )
}

fn form_entry_pair(
    formation: FormationTarget<'_>,
    target: &DeviceSpec,
    source: &str,
    entry_name: &str,
    bindings: &StagedBindings,
    precision: &PrecisionContract,
    regime: RowRegime,
) -> Result<KernelChallenge<FormedCompiledKernel>, CompilationError> {
    super::super::compile::validate_device_spec_floor(target)?;
    let options = regime.entry_options(target, bindings, precision)?;
    let problem_key = super::super::compile::compile_cache_key(
        source, entry_name, bindings, precision, target, &options,
    );
    let request = EntryRequest::new(source, entry_name, bindings, precision, target, &options);
    let decision = request.form(formation, true, EntryFormMode::DeviceDefault, None)?;
    let (other, rival_cost) = decision.other.expect("comparison requires a distinct executable");
    let shared_rate_order = decision.search.winning_cost.order_for_shared_rates(&rival_cost);
    let candidate = |entry: SelectedEntry, cost: &DagCriticalPathCost| {
        let execution = entry.execution;
        let plan = format!(
            "digest={} launches={:?} loaded={:?} edges={:?} cost={cost:?} unresolved={:?} revisions={:?}",
            crate::telemetry::hex(&entry.digest), execution.launch_payloads,
            execution.launch_units.iter().map(|u| u.loaded).collect::<Vec<_>>(),
            execution.launch_edges, decision.search.plan.unresolved, decision.comparison_history,
        );
        KernelCandidate {
            dispatch_digest: dispatch_digest(&entry.formed.kernel),
            kernel: entry.formed.kernel,
            predicted_us: cost.predicted_us(),
            missing_rates: cost.service_load.missing.names().collect(),
            plan,
        }
    };
    let selected = candidate(decision.selected, &decision.search.winning_cost);
    let rival = candidate(other, &rival_cost);
    Ok(KernelChallenge {
        problem_key,
        candidates: [selected, rival],
        shared_rate_order,
    })
}

pub(crate) fn inspect_program(
    program: &Computation, device: &DeviceSpec, options: &ScheduleProgramOptions,
) -> Result<super::super::compile::InspectedRegion, CompilationError> {
    let (parallel_domain, resource_estimate) =
        derive_domain_and_resources_from_lifted(program);
    let ports = program.views.iter().filter_map(|view| match view {
        ViewDecl::Physical { id, role, .. } if *role != TensorRole::Scratch => {
            let name = format!("arg_{}", id.0);
            Some(EntryPortBinding { local_tensor: *id, port_name: name.clone(),
                target: RegionPortTarget::External { name, is_mut: *role != TensorRole::Input } })
        }
        _ => None,
    }).collect();
    let op = RegionStepOpSpec {
        entry_name: "inspect".into(), bindings: Default::default(),
        bindings_signature: String::new(), program: program.clone(), port_bindings: ports,
        inputs: vec![], outputs: vec![], regime: RegionDispatchRegime::General, parallel_domain,
        barrier_flags: Default::default(), resource_estimate, shared_input_key: None,
    };
    let ops = [op];
    let nodes = step_nodes(&ops);
    let Selection { search_result: search, winning_realizations: verified, .. } = partition_via_composed_frontiers(
        SearchPurpose {
            objective: SearchObjective::Qualify,
            ..SearchPurpose::default()
        },
        &nodes, device, options, ComposedSearchContext::default(),
        None,
        |idx| &ops[idx].bindings,
        |indices, elided, _| compose_op_specs_span(&ops, indices, elided, device, &options.precision).map(Arc::new),
    ).map_err(|e| CompilationError::Schedule(ScheduleError::PlanBuild { detail: e.to_string() }))?.complete();
    let winning = search.winning_execution(0);
    let [chosen]: [_; 1] = verified.try_into().expect("single computation selects one region");
    super::super::compile::inspect_region(
        "inspect",
        chosen.realization.as_composed(),
        &winning,
        device,
        options,
        chosen.verified,
    )
}

/// The composer treats equal ABI names as physical aliases. Reserve the
/// caller's entire namespace first, including wires encountered after the
/// first crossing. Only a repeated RegionValueId may reuse a boundary slot.
/// Elided intra-span wires are bijectively normalized to sequential span-local
/// `RegionValueId(0), RegionValueId(1), ...` in deterministic first-seen order
/// so identical repeated layers share `Compositions` cache keys.
/// Scoped ports each own a slot even when their preferred label is taken.
struct SpanBindings {
    elided: HashSet<RegionValueId>,
    elided_local: HashMap<RegionValueId, RegionValueId>,
    boundaries: HashMap<RegionValueId, String>,
    names: RegionSlotNames,
}

impl SpanBindings {
    fn new<'a>(
        elided: &[RegionValueId],
        wired: impl Iterator<Item = &'a EntryPortBinding>,
    ) -> Self {
        let occupied = wired
            .filter_map(|binding| match &binding.target {
                RegionPortTarget::External { name, .. } => Some(name.clone()),
                RegionPortTarget::Intermediate { .. } => None,
            })
            .collect();
        Self {
            elided: elided.iter().copied().collect(),
            elided_local: HashMap::new(),
            boundaries: HashMap::new(),
            names: RegionSlotNames::new(occupied),
        }
    }

    fn bind_source(&mut self, port: &SourcePort, count: usize, local: usize) -> EntryPortBinding {
        let binding = port.binding(|name| self.names.scoped(count, local, name));
        self.bind(binding)
    }

    fn bind(&mut self, mut binding: EntryPortBinding) -> EntryPortBinding {
        if let RegionPortTarget::Intermediate {
            ref mut value_id,
            is_producer,
            ..
        } = binding.target
        {
            if self.elided.contains(value_id) {
                let next = RegionValueId(
                    u32::try_from(self.elided_local.len())
                        .expect("span elided wire count exceeds u32::MAX"),
                );
                *value_id = *self.elided_local.entry(*value_id).or_insert(next);
            } else {
                let raw_id = *value_id;
                let name = match self.boundaries.get(&raw_id) {
                    Some(name) => name.clone(),
                    None => {
                        let name = self.names.fresh_slot();
                        self.boundaries.insert(raw_id, name.clone());
                        name
                    }
                };
                binding.target = RegionPortTarget::External {
                    name,
                    is_mut: is_producer,
                };
            }
        }
        binding
    }
}

fn compose_op_specs_span(
    ops: &[RegionStepOpSpec],
    node_indices: &[usize],
    elided_values: &[RegionValueId],
    device_spec: &DeviceSpec,
    caller_precision: &PrecisionContract,
) -> Result<ComposedRegion, RegionComposeError> {
    let wired = node_indices.iter().flat_map(|&i| &ops[i].port_bindings);
    let mut span = SpanBindings::new(elided_values, wired);
    let mut entry_inputs = Vec::with_capacity(node_indices.len());
    let mut region_regime = RegionDispatchRegime::General;

    for &node_idx in node_indices {
        let op = &ops[node_idx];
        region_regime = op.regime;
        let rewritten_bindings = op
            .port_bindings
            .iter()
            .cloned()
            .map(|b| span.bind(b))
            .collect();
        // Pre-lifted callers supply a policy just as source callers do.
        // Intersect before scoping observables and deriving the cache key, so
        // both admission and emission see the same effective entry contract.
        let mut program = op.program.clone();
        program.precision = program.precision.intersect(caller_precision);
        entry_inputs.push(RegionEntryInput {
            entry_name: op.entry_name.clone(),
            bindings_signature: op.bindings_signature.clone(),
            program,
            port_bindings: rewritten_bindings,
            parallel_domain: op.parallel_domain.clone(),
            resource_estimate: op.resource_estimate,
        });
    }

    compose_region_for_device_spec(&entry_inputs, region_regime, device_spec)
}

struct ComposedSourceSpan<'a> {
    composed: Arc<ComposedRegion>,
    entry_names: Vec<String>,
    region_lifted_refs: Vec<&'a LiftedRegionEntry>,
    region_port_bindings: Vec<Vec<EntryPortBinding>>,
}

fn compose_source_entries_span<'a>(
    sources: &'a [SourceEntry],
    region_regime: RegionDispatchRegime,
    node_indices: &[usize],
    elided_values: &[RegionValueId],
    device_spec: &DeviceSpec,
) -> Result<ComposedSourceSpan<'a>, RegionComposeError> {
    source_span(sources, region_regime, node_indices, elided_values, device_spec, None)
}

fn collect_source_span_inputs<'a>(
    sources: &'a [SourceEntry],
    node_indices: &[usize],
    elided_values: &[RegionValueId],
) -> (Vec<CompositionInput>, Vec<&'a LiftedRegionEntry>) {
    let wired = node_indices.iter().flat_map(|&i| &sources[i].ports).filter_map(|port| {
        match port {
            SourcePort::Wired(binding) => Some(binding),
            SourcePort::Scoped { .. } => None,
        }
    });
    let mut span = SpanBindings::new(elided_values, wired);
    let entry_count = node_indices.len();
    let mut entry_inputs = Vec::with_capacity(entry_count);
    let mut region_lifted_refs: Vec<&'a LiftedRegionEntry> = Vec::with_capacity(entry_count);

    for (local_idx, &node_idx) in node_indices.iter().enumerate() {
        let source = &sources[node_idx];
        let lifted = source.lifted.as_ref();
        region_lifted_refs.push(lifted);

        let port_bindings: Vec<_> = source
            .ports
            .iter()
            .map(|port| span.bind_source(port, entry_count, local_idx))
            .collect();
        entry_inputs.push(CompositionInput {
            lift: LiftIdentity(source.lifted.clone()),
            name: source.entry_name.clone(),
            signature: source.bindings_signature.clone(),
            ports: port_bindings,
            domain: source.domain.clone(),
            resources: source.resources,
        });
    }
    (entry_inputs, region_lifted_refs)
}

fn span_bindings_for_realization<'a>(
    sources: &'a [SourceEntry],
    node_indices: &[usize],
    elided_values: &[RegionValueId],
    composed: Arc<ComposedRegion>,
) -> ComposedSourceSpan<'a> {
    let (entry_inputs, region_lifted_refs) =
        collect_source_span_inputs(sources, node_indices, elided_values);
    let (entry_names, region_port_bindings) = entry_inputs
        .into_iter()
        .map(|e| (e.name, e.ports))
        .unzip();
    ComposedSourceSpan {
        composed,
        entry_names,
        region_lifted_refs,
        region_port_bindings,
    }
}

fn source_span<'a>(
    sources: &'a [SourceEntry],
    region_regime: RegionDispatchRegime,
    node_indices: &[usize],
    elided_values: &[RegionValueId],
    device_spec: &DeviceSpec,
    cache: Option<&mut Compositions>,
) -> Result<ComposedSourceSpan<'a>, RegionComposeError> {
    let (entry_inputs, region_lifted_refs) =
        collect_source_span_inputs(sources, node_indices, elided_values);

    let key = (region_regime, entry_inputs);
    let compose = |inputs: &[CompositionInput]| {
        let entries: Vec<_> = inputs.iter().map(|input| RegionEntryInput {
            entry_name: input.name.clone(),
            bindings_signature: input.signature.clone(),
            program: input.lift.0.lifted.program.clone(),
            port_bindings: input.ports.clone(),
            parallel_domain: input.domain.clone(),
            resource_estimate: input.resources,
        }).collect();
        compose_region_for_device_spec(&entries, region_regime, device_spec).map(Arc::new)
    };
    let composed = if let Some(cache) = cache {
        if let Some(hit) = cache.get(&key) {
            Arc::clone(hit)
        } else {
            let fresh = compose(&key.1)?;
            let (entry_names, region_port_bindings) = key.1.iter()
                .map(|e| (e.name.clone(), e.ports.clone())).unzip();
            cache.insert(key, Arc::clone(&fresh));
            return Ok(ComposedSourceSpan {
                composed: fresh,
                entry_names,
                region_lifted_refs,
                region_port_bindings,
            });
        }
    } else {
        compose(&key.1)?
    };
    let (entry_names, region_port_bindings) = key.1.into_iter()
        .map(|e| (e.name, e.ports)).unzip();
    Ok(ComposedSourceSpan {
        composed,
        entry_names,
        region_lifted_refs,
        region_port_bindings,
    })
}

/// An analytical topology can be used only for inspection. Live alternatives
/// are issued by the open group, indexed by the entry publishing each result.
#[derive(Clone, Copy)]
pub enum CollectivePlacement<'a> {
    Inspection(&'a PairwiseLinks, &'a [Identity]),
    Opened(&'a BTreeMap<usize, CollectiveRealization>),
    /// Coupled multi-opening / multi-route collective offers paired with shared
    /// opening and host-staging constraints solved jointly via exact S5 search.
    Coupled {
        offers: &'a BTreeMap<usize, Vec<CollectiveRealization>>,
        coupling: &'a seismic_schedule::planning::partition::JointCouplingConfig,
    },
}

/// An inspection chooses an emission objective but never opens a device.
///
/// [`Self::Optimize`] requires calibrated [`seismic_operand::DevicePhysics`] by
/// construction so an uncalibrated [`DeviceSpec`] can never masquerade as
/// calibrated optimization or silently downgrade to `Qualify`.
#[derive(Clone, Copy)]
pub enum InspectionTarget<'a> {
    Optimize(&'a seismic_operand::DevicePhysics),
    Qualify(&'a DeviceSpec),
}

/// Directed link permissions and the optional stop before driver submission.
#[derive(Clone, Copy, Default)]
pub struct ComposedSearchContext<'a> {
    /// Observed attention KV traversals by original step-node index, before composition.
    pub history_tokens: Option<&'a BTreeMap<usize, seismic_measure::pricing::ObservedHistory>>,
    /// Observed per-segment recurrent scan visits by original step-node index, before composition.
    /// Explicitly type-distinct from attention KV depths (`history_tokens`).
    pub scan_visits: Option<&'a BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>>,
    /// Only for inspecting emitted code on a described target. No device
    /// program can be created or submitted under this target.
    pub inspection_target: Option<InspectionTarget<'a>>,
    /// Physical alternatives supplied by placement before span selection.
    pub collective_links: Option<CollectivePlacement<'a>>,
}

/// Extract per-origin [`RecurrentScanVisits`](seismic_measure::pricing::RecurrentScanVisits)
/// from monotone `u64` prefix offset slices (e.g. `segment_offsets` / `cu_seqlens`),
/// preserving ordered zero-length rows and skew and failing closed on invalid inputs.
pub fn extract_scan_visits_from_offsets(
    offsets_by_node: &BTreeMap<usize, &[u64]>,
) -> Result<BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>, String> {
    offsets_by_node
        .iter()
        .map(|(&node, offsets)| {
            seismic_measure::pricing::RecurrentScanVisits::from_offsets(offsets)
                .map(|visits| (node, visits))
                .map_err(|err| format!("node {node}: {err}"))
        })
        .collect()
}

/// Extract per-origin [`RecurrentScanVisits`](seismic_measure::pricing::RecurrentScanVisits)
/// from monotone `u32` prefix offset slices (e.g. `cu_seqlens`).
pub fn extract_scan_visits_from_u32_offsets(
    offsets_by_node: &BTreeMap<usize, &[u32]>,
) -> Result<BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>, String> {
    offsets_by_node
        .iter()
        .map(|(&node, offsets)| {
            seismic_measure::pricing::RecurrentScanVisits::from_u32_offsets(offsets)
                .map(|visits| (node, visits))
                .map_err(|err| format!("node {node}: {err}"))
        })
        .collect()
}

/// Extract per-origin [`RecurrentScanVisits`](seismic_measure::pricing::RecurrentScanVisits)
/// from `[start, end]` half-open segment range slices (e.g. `gated_delta` `segments`).
pub fn extract_scan_visits_from_segments(
    segments_by_node: &BTreeMap<usize, &[[i32; 2]]>,
) -> Result<BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>, String> {
    segments_by_node
        .iter()
        .map(|(&node, segments)| {
            seismic_measure::pricing::RecurrentScanVisits::from_segment_ranges(segments)
                .map(|visits| (node, visits))
                .map_err(|err| format!("node {node}: {err}"))
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DemandedEffectKind {
    ExternalWrite,
    Publication,
    Wait,
    Collective { multi_rank: bool },
    CarryOrdered,
    Compute,
}

impl std::fmt::Display for DemandedEffectKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExternalWrite => write!(f, "external-write"),
            Self::Publication => write!(f, "publication"),
            Self::Wait => write!(f, "wait/protocol/sync"),
            Self::Collective { multi_rank: true } => write!(f, "multi-rank-collective"),
            Self::Collective { multi_rank: false } => write!(f, "local-collective"),
            Self::CarryOrdered => write!(f, "carry/ordered"),
            Self::Compute => write!(f, "compute"),
        }
    }
}

#[derive(Clone, Debug)]
struct DemandedOpSummary {
    origin: SourceOrigin,
    stmt_id: StmtId,
    effect_kind: DemandedEffectKind,
    protocol_node: Option<ProtocolNodeId>,
}

/// Lightweight per-span demanded-effect witness retained for post-search
/// winning-plan verification without cloning full [`Computation`] or
/// [`PlanGraph`] ASTs across candidate spans.
#[derive(Clone, Debug)]
struct DemandedCoverageSummary {
    ops: Vec<DemandedOpSummary>,
}

impl DemandedCoverageSummary {
    fn from_plan_graph(pg: &PlanGraph, program: &Computation) -> Self {
        let external_writable_tensors: HashSet<TensorId> = program
            .views
            .iter()
            .filter_map(|vd| match vd {
                ViewDecl::Physical {
                    id,
                    role: TensorRole::Output | TensorRole::InOut,
                    ..
                } => Some(*id),
                _ => None,
            })
            .collect();

        let mut ops = Vec::with_capacity(pg.ops.len());
        for op in &pg.ops {
            let is_external_write = op
                .effects
                .writes
                .iter()
                .any(|w| external_writable_tensors.contains(&w.tensor))
                || op.obligations.iter().any(|ob| match ob {
                    OutputObligation::BufferCert { tensor, .. } => {
                        external_writable_tensors.contains(tensor)
                    }
                    OutputObligation::ScalarOutput { .. } => true,
                    _ => false,
                });

            let (effect_kind, protocol_node) = match &op.kind {
                ScheduledOpKind::Protocol { node_id, op: pop } => {
                    let kind = match pop {
                        ProtocolOp::Publish { .. } | ProtocolOp::RingSignal { .. } => {
                            DemandedEffectKind::Publication
                        }
                        ProtocolOp::RingAwait { .. }
                        | ProtocolOp::RingStream { .. }
                        | ProtocolOp::RingPeek { .. }
                        | ProtocolOp::RingRetire { .. }
                        | ProtocolOp::RingDrain { .. } => DemandedEffectKind::Wait,
                        ProtocolOp::Collective { .. } => {
                            DemandedEffectKind::Collective { multi_rank: true }
                        }
                    };
                    (kind, Some(*node_id))
                }
                ScheduledOpKind::Collective {
                    requirement,
                    protocol_node,
                } => (
                    DemandedEffectKind::Collective {
                        multi_rank: requirement.world_size > 1,
                    },
                    Some(*protocol_node),
                ),
                ScheduledOpKind::Scan(_) | ScheduledOpKind::OrderedRegion(_) => {
                    (DemandedEffectKind::CarryOrdered, None)
                }
                _ if op.obligations.iter().any(|ob| {
                    matches!(
                        ob,
                        OutputObligation::LeaseProduce { .. }
                            | OutputObligation::LeaseConsume { .. }
                            | OutputObligation::Protocol { .. }
                    )
                }) =>
                {
                    (DemandedEffectKind::Wait, None)
                }
                _ if is_external_write => (DemandedEffectKind::ExternalWrite, None),
                _ => (DemandedEffectKind::Compute, None),
            };

            ops.push(DemandedOpSummary {
                origin: op.origin,
                stmt_id: op.stmt_id,
                effect_kind,
                protocol_node,
            });
        }

        Self { ops }
    }
}

/// Typed invariant violation detected while verifying exact 1:1 origin, launch,
/// phase, and effect multiplicity on a proposed or winning [`RegionAlternative`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum CoverageViolation {
    EmptyPlanGraph,
    EmptyLaunchUnits,
    LaunchUnitIndexMismatch {
        position: usize,
        launch_index: u32,
    },
    DuplicateOriginSubDag {
        origin: SourceOrigin,
        count: usize,
    },
    OriginSubDagMissingLaunches {
        origin: SourceOrigin,
    },
    DuplicateLaunchIndexInSubDag {
        origin: SourceOrigin,
        launch_index: u32,
    },
    OutOfBoundsLaunchIndex {
        origin: SourceOrigin,
        launch_index: u32,
        launch_count: usize,
    },
    LaunchUnitMissingOrigin {
        origin: SourceOrigin,
        launch_index: u32,
    },
    DuplicateOriginInLaunchUnit {
        origin: SourceOrigin,
        launch_index: u32,
    },
    UnaccountedLaunchUnitOrigin {
        origin: SourceOrigin,
        launch_index: u32,
    },
    MissingDemandedOrigin {
        origin: SourceOrigin,
        stmt_id: StmtId,
        effect_kind: DemandedEffectKind,
    },
    LaunchMultiplicityMismatch {
        origin: SourceOrigin,
        stmt_id: StmtId,
        effect_kind: DemandedEffectKind,
        expected: usize,
        actual: usize,
    },
    PhaseMultiplicityMismatch {
        origin: SourceOrigin,
        stmt_id: StmtId,
        effect_kind: DemandedEffectKind,
        expected: usize,
        actual: usize,
    },
    ProtocolNodeMultiplicityMismatch {
        origin: SourceOrigin,
        stmt_id: StmtId,
        effect_kind: DemandedEffectKind,
        node_id: ProtocolNodeId,
        actual: usize,
    },
    MissingExternalSyncContract {
        origin: SourceOrigin,
        stmt_id: StmtId,
        effect_kind: DemandedEffectKind,
    },
    ForeignOrigin {
        origin: SourceOrigin,
    },
    RealizationInvariant {
        detail: String,
    },
}

impl std::fmt::Display for CoverageViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyPlanGraph => write!(f, "composed PlanGraph has zero scheduled ops"),
            Self::EmptyLaunchUnits => write!(f, "region alternative has zero launch units"),
            Self::LaunchUnitIndexMismatch {
                position,
                launch_index,
            } => write!(
                f,
                "launch unit at position {position} has mismatched launch_index={launch_index}"
            ),
            Self::DuplicateOriginSubDag { origin, count } => write!(
                f,
                "duplicate origin_sub_dags entries for {origin:?} (count={count}, expected 1)"
            ),
            Self::OriginSubDagMissingLaunches { origin } => {
                write!(f, "origin sub-DAG {origin:?} has zero launch indices")
            }
            Self::DuplicateLaunchIndexInSubDag {
                origin,
                launch_index,
            } => write!(
                f,
                "origin sub-DAG {origin:?} references duplicate launch index {launch_index}"
            ),
            Self::OutOfBoundsLaunchIndex {
                origin,
                launch_index,
                launch_count,
            } => write!(
                f,
                "origin sub-DAG {origin:?} references out-of-bounds launch index {launch_index} (len={launch_count})"
            ),
            Self::LaunchUnitMissingOrigin {
                origin,
                launch_index,
            } => write!(
                f,
                "launch unit {launch_index} does not own origin {origin:?} referenced by origin_sub_dags"
            ),
            Self::DuplicateOriginInLaunchUnit {
                origin,
                launch_index,
            } => write!(
                f,
                "launch unit {launch_index} lists duplicate owned origin {origin:?}"
            ),
            Self::UnaccountedLaunchUnitOrigin {
                origin,
                launch_index,
            } => write!(
                f,
                "launch unit {launch_index} owns origin {origin:?} not accounted for in origin_sub_dags"
            ),
            Self::MissingDemandedOrigin {
                origin,
                stmt_id,
                effect_kind,
            } => write!(
                f,
                "missing demanded {effect_kind} origin {origin:?} (stmt {stmt_id:?}) in region alternative"
            ),
            Self::LaunchMultiplicityMismatch {
                origin,
                stmt_id,
                effect_kind,
                expected,
                actual,
            } => write!(
                f,
                "demanded {effect_kind} origin {origin:?} (stmt {stmt_id:?}) launch multiplicity mismatch: expected {expected}, got {actual}"
            ),
            Self::PhaseMultiplicityMismatch {
                origin,
                stmt_id,
                effect_kind,
                expected,
                actual,
            } => write!(
                f,
                "demanded {effect_kind} origin {origin:?} (stmt {stmt_id:?}) phase multiplicity mismatch: expected {expected}, got {actual}"
            ),
            Self::ProtocolNodeMultiplicityMismatch {
                origin,
                stmt_id,
                effect_kind,
                node_id,
                actual,
            } => write!(
                f,
                "demanded {effect_kind} origin {origin:?} (stmt {stmt_id:?}) protocol node {node_id:?} multiplicity mismatch: expected 1, got {actual}"
            ),
            Self::MissingExternalSyncContract {
                origin,
                stmt_id,
                effect_kind,
            } => write!(
                f,
                "region alternative dropped external sync/wait effect contract for {effect_kind} origin {origin:?} (stmt {stmt_id:?})"
            ),
            Self::ForeignOrigin { origin } => write!(
                f,
                "foreign origin {origin:?} not present in composed PlanGraph"
            ),
            Self::RealizationInvariant { detail } => write!(
                f,
                "pre-selection launch realization invariant violation: {detail}"
            ),
        }
    }
}

/// Verify exact 1:1 demanded origin, launch, phase, and effect multiplicity
/// (every external write, publication, wait, collective, and carry accounted
/// for exactly once — no drops, no duplicates, no foreign origins).
fn verify_region_alternative_coverage(
    summary: &DemandedCoverageSummary,
    ra: &RegionAlternative,
) -> Result<(), CoverageViolation> {
    if summary.ops.is_empty() {
        return Err(CoverageViolation::EmptyPlanGraph);
    }
    if ra.launch_units.is_empty() {
        return Err(CoverageViolation::EmptyLaunchUnits);
    }

    // 1. Verify launch-unit indices are canonical 0..K and contain no duplicate origins.
    let mut launch_owned_pairs: HashSet<(SourceOrigin, u32)> = HashSet::new();
    for (pos, unit) in ra.launch_units.iter().enumerate() {
        if unit.launch_index != pos as u32 {
            return Err(CoverageViolation::LaunchUnitIndexMismatch {
                position: pos,
                launch_index: unit.launch_index,
            });
        }
        let mut seen_in_unit: HashSet<SourceOrigin> = HashSet::with_capacity(unit.owned_origins.len());
        for &orig in &unit.owned_origins {
            if !seen_in_unit.insert(orig) {
                return Err(CoverageViolation::DuplicateOriginInLaunchUnit {
                    origin: orig,
                    launch_index: unit.launch_index,
                });
            }
            launch_owned_pairs.insert((orig, unit.launch_index));
        }
    }

    // 2. Verify exact 1:1 `origin_sub_dags` entries (no duplicates) and exact
    //    bidirectional consistency with `launch_units`.
    let mut sub_dag_map: HashMap<
        SourceOrigin,
        &seismic_schedule::planning::partition::OriginLaunchSubDag,
    > = HashMap::with_capacity(ra.origin_sub_dags.len());
    let mut sub_dag_pairs: HashSet<(SourceOrigin, u32)> = HashSet::new();
    for sub in &ra.origin_sub_dags {
        if sub_dag_map.insert(sub.origin, sub).is_some() {
            let count = ra
                .origin_sub_dags
                .iter()
                .filter(|s| s.origin == sub.origin)
                .count();
            return Err(CoverageViolation::DuplicateOriginSubDag {
                origin: sub.origin,
                count,
            });
        }
        if sub.launch_indices.is_empty() {
            return Err(CoverageViolation::OriginSubDagMissingLaunches { origin: sub.origin });
        }
        let mut seen_li: HashSet<u32> = HashSet::with_capacity(sub.launch_indices.len());
        for &li in &sub.launch_indices {
            if !seen_li.insert(li) {
                return Err(CoverageViolation::DuplicateLaunchIndexInSubDag {
                    origin: sub.origin,
                    launch_index: li,
                });
            }
            let Some(unit) = ra.launch_units.get(li as usize) else {
                return Err(CoverageViolation::OutOfBoundsLaunchIndex {
                    origin: sub.origin,
                    launch_index: li,
                    launch_count: ra.launch_units.len(),
                });
            };
            if !unit.owned_origins.contains(&sub.origin) {
                return Err(CoverageViolation::LaunchUnitMissingOrigin {
                    origin: sub.origin,
                    launch_index: li,
                });
            }
            sub_dag_pairs.insert((sub.origin, li));
        }
    }
    for &(orig, li) in &launch_owned_pairs {
        if !sub_dag_pairs.contains(&(orig, li)) {
            return Err(CoverageViolation::UnaccountedLaunchUnitOrigin {
                origin: orig,
                launch_index: li,
            });
        }
    }

    // 3. Verify every demanded op's exact 1:1 launch, phase, and effect multiplicity.
    let mut demanded_origins: HashSet<SourceOrigin> = HashSet::with_capacity(summary.ops.len());
    for demanded in &summary.ops {
        demanded_origins.insert(demanded.origin);
        let Some(sub) = sub_dag_map.get(&demanded.origin).copied() else {
            return Err(CoverageViolation::MissingDemandedOrigin {
                origin: demanded.origin,
                stmt_id: demanded.stmt_id,
                effect_kind: demanded.effect_kind,
            });
        };

        let expected_launches = match demanded.effect_kind {
            DemandedEffectKind::Publication | DemandedEffectKind::Wait => 1,
            _ => sub.alternative.launch_payloads().len().max(1),
        };
        if sub.launch_indices.len() != expected_launches {
            return Err(CoverageViolation::LaunchMultiplicityMismatch {
                origin: demanded.origin,
                stmt_id: demanded.stmt_id,
                effect_kind: demanded.effect_kind,
                expected: expected_launches,
                actual: sub.launch_indices.len(),
            });
        }

        let expected_phases = sub.alternative.phases.len();
        if expected_phases > 0 {
            let shared_launch = sub
                .launch_indices
                .iter()
                .any(|&li| ra.launch_units[li as usize].owned_origins.len() > 1);
            if !sub.phase_provenance.is_empty() || shared_launch {
                // Verify exact 1-to-1 phase provenance: every logical phase
                // `(local_launch_index, local_phase_index)` in `sub.alternative.phases`
                // must map to a valid physical `(launch_index, phase_index)` on an
                // owned launch unit EXACTLY ONCE (catching missing or duplicate
                // secondary provenance even when total physical phase count on the
                // shared launch is unchanged).
                if sub.phase_provenance.len() != expected_phases {
                    return Err(CoverageViolation::PhaseMultiplicityMismatch {
                        origin: demanded.origin,
                        stmt_id: demanded.stmt_id,
                        effect_kind: demanded.effect_kind,
                        expected: expected_phases,
                        actual: sub.phase_provenance.len(),
                    });
                }
                for ph in &sub.alternative.phases {
                    let mut matches_for_phase = 0usize;
                    for prov in &sub.phase_provenance {
                        if prov.local_launch_index == ph.launch_index
                            && prov.local_phase_index == ph.phase_index
                        {
                            let valid_target = sub.launch_indices.contains(&prov.physical_launch_index)
                                && ra
                                    .launch_units
                                    .get(prov.physical_launch_index as usize)
                                    .is_some_and(|u| {
                                        u.launch_payload
                                            .phases
                                            .iter()
                                            .any(|up| up.phase_index == prov.physical_phase_index)
                                    });
                            if valid_target {
                                matches_for_phase += 1;
                            }
                        }
                    }
                    if matches_for_phase != 1 {
                        return Err(CoverageViolation::PhaseMultiplicityMismatch {
                            origin: demanded.origin,
                            stmt_id: demanded.stmt_id,
                            effect_kind: demanded.effect_kind,
                            expected: 1,
                            actual: matches_for_phase,
                        });
                    }
                }
            } else {
                let actual_phases: usize = sub
                    .launch_indices
                    .iter()
                    .map(|&li| ra.launch_units[li as usize].launch_payload.phases.len())
                    .sum();
                if actual_phases != expected_phases {
                    return Err(CoverageViolation::PhaseMultiplicityMismatch {
                        origin: demanded.origin,
                        stmt_id: demanded.stmt_id,
                        effect_kind: demanded.effect_kind,
                        expected: expected_phases,
                        actual: actual_phases,
                    });
                }
            }
        }

        let requires_external_sync = matches!(
            demanded.effect_kind,
            DemandedEffectKind::Publication
                | DemandedEffectKind::Wait
                | DemandedEffectKind::Collective { multi_rank: true }
        );
        if requires_external_sync && !ra.effects.has_external_sync {
            return Err(CoverageViolation::MissingExternalSyncContract {
                origin: demanded.origin,
                stmt_id: demanded.stmt_id,
                effect_kind: demanded.effect_kind,
            });
        }

        if matches!(
            demanded.effect_kind,
            DemandedEffectKind::Publication | DemandedEffectKind::Wait
        ) {
            if let Some(node_id) = demanded.protocol_node {
                let unit = &ra.launch_units[sub.launch_indices[0] as usize];
                if let TypedOpExecutionPayload::OrderedProtocol(
                    OrderedProtocolPayload::Protocol { topo_order, .. },
                ) = &unit.payload
                {
                    if !topo_order.is_empty() {
                        let actual = topo_order.iter().filter(|&&id| id == node_id).count();
                        if actual != 1 {
                            return Err(CoverageViolation::ProtocolNodeMultiplicityMismatch {
                                origin: demanded.origin,
                                stmt_id: demanded.stmt_id,
                                effect_kind: demanded.effect_kind,
                                node_id,
                                actual,
                            });
                        }
                    }
                }
            }
        }
    }

    // 4. Reject any foreign origin not present in the composed PlanGraph.
    for &orig in sub_dag_map.keys() {
        if !demanded_origins.contains(&orig) {
            return Err(CoverageViolation::ForeignOrigin { origin: orig });
        }
    }

    Ok(())
}

/// A proposal digest omits price hints and diagnostics, and cannot see the
/// verified graph or symbolic grid. Require the same realized work as well.
/// The lowering is interned per span. Comparison only runs inside that span.
fn same_unformed_realization(
    x: &VerifiedRegionRealization,
    y: &VerifiedRegionRealization,
) -> bool {
    if !Arc::ptr_eq(&x.lowered, &y.lowered) || x.launches.len() != y.launches.len() {
        return false;
    }
    x.launches.iter().zip(&y.launches).all(|((a, g), (b, h))| {
        // A formed binary can have several schedules, but a different
        // dispatch of that binary is a genuinely different execution.
        if a.grid != b.grid || a.block != b.block {
            return false;
        }
        if g != h || a.alternative.payload != b.alternative.payload {
            return false;
        }
        // Remove the proposal metadata already compared by the key. Keep
        // all verified fields, including the private math and check flags.
        let mut realized = a.clone();
        realized.alternative.clone_from(&b.alternative);
        realized.launch_payload.clone_from(&b.launch_payload);
        &realized == b
    })
}

fn family_launch_count(fam: &RealizationFamily) -> usize {
    match fam {
        RealizationFamily::Singleton(group) => group.merged.alternative.launch_payloads().len().max(1),
        RealizationFamily::Parametric(pf) => pf.base.merged.alternative.launch_payloads().len().max(1),
    }
}

fn family_is_statically_legal(fam: &RealizationFamily, device: &DeviceSpec) -> bool {
    let limits = device.limits();
    let avail_smem = limits
        .max_smem_bytes_per_cta
        .saturating_sub(limits.reserved_smem_bytes_per_cta);
    let check_spec = |spec: &PhysicalCandidateSpec| {
        spec.block_threads > 0
            && spec.block_threads <= limits.max_threads_per_cta
            && spec.smem_bytes <= avail_smem
            && spec.launch_count > 0
    };
    match fam {
        RealizationFamily::Singleton(group) => group
            .merged
            .alternative
            .launch_payloads()
            .iter()
            .all(|lp| check_spec(&lp.physical_spec)),
        RealizationFamily::Parametric(pf) => {
            let (p, m) = pf.scratch_specs();
            check_spec(&p) && check_spec(&m)
        }
    }
}

fn copy_projected_spec_full(dst: &mut PhysicalCandidateSpec, src: &PhysicalCandidateSpec) {
    dst.compute = src.compute.clone();
    dst.instruction_demand.subgroup_barriers = src.instruction_demand.subgroup_barriers;
    dst.instruction_demand.gpu_fma = src.instruction_demand.gpu_fma;
    dst.estimated_grid = src.estimated_grid;
    dst.smem_bytes = src.smem_bytes;
    dst.workgroup_traffic = src.workgroup_traffic;
    if dst.instruction_demand.cta_folds != src.instruction_demand.cta_folds {
        dst.instruction_demand.cta_folds = src.instruction_demand.cta_folds;
        dst.instruction_demand.unresolved |= src.instruction_demand.unresolved;
    }
    dst.dynamic_barriers_per_cta = src.dynamic_barriers_per_cta;
    if dst.block_threads != src.block_threads {
        dst.block_threads = src.block_threads;
        dst.subgroup_width = src.subgroup_width;
    }
}

fn copy_projected_spec_parametric_partial(
    dst: &mut PhysicalCandidateSpec,
    src: &PhysicalCandidateSpec,
) {
    dst.instruction_demand.subgroup_barriers = src.instruction_demand.subgroup_barriers;
    dst.smem_bytes = src.smem_bytes;
    dst.workgroup_traffic = src.workgroup_traffic;
    if dst.instruction_demand.cta_folds != src.instruction_demand.cta_folds {
        dst.instruction_demand.cta_folds = src.instruction_demand.cta_folds;
        dst.instruction_demand.unresolved |= src.instruction_demand.unresolved;
    }
    dst.dynamic_barriers_per_cta = src.dynamic_barriers_per_cta;
    if dst.block_threads != src.block_threads {
        dst.block_threads = src.block_threads;
        dst.subgroup_width = src.subgroup_width;
    }
}

fn project_singleton_family(fam: &mut RealizationFamily, units: &[ComposedLaunchUnit]) {
    let RealizationFamily::Singleton(coupled) = fam else {
        return;
    };
    let mut owned = (**coupled).clone();
    let merged = Arc::make_mut(&mut owned.merged);
    if units.len() == 1 {
        let u0 = &units[0];
        let prev_threads = merged.alternative.physical_spec.block_threads;
        copy_projected_spec_full(&mut merged.alternative.physical_spec, &u0.launch_payload.physical_spec);
        if let Some(ls) = merged
            .alternative
            .phases
            .first_mut()
            .and_then(|p| p.launch_spec.as_mut())
        {
            copy_projected_spec_full(ls, &u0.launch_payload.physical_spec);
        }
        if prev_threads != u0.launch_payload.physical_spec.block_threads {
            merged.alternative.payload = u0.payload.clone();
        }
        if merged.local_layout.total_smem_bytes != u0.local_layout.total_smem_bytes {
            merged.local_layout = u0.local_layout.clone();
            merged.alternative.local_temps = u0.local_temps.clone();
            merged.derived_fences = u0.derived_fences.clone();
        }
    } else {
        let alt = &mut merged.alternative;
        for (li, u) in units.iter().enumerate() {
            let mut updated_phase = false;
            for phase in &mut alt.phases {
                if phase.launch_index as usize == li {
                    if let Some(ls) = phase.launch_spec.as_mut() {
                        copy_projected_spec_full(ls, &u.launch_payload.physical_spec);
                        updated_phase = true;
                    }
                }
            }
            if li == 0 && !updated_phase {
                copy_projected_spec_full(&mut alt.physical_spec, &u.launch_payload.physical_spec);
            }
        }
    }
    *coupled = Arc::new(owned);
}

#[allow(clippy::too_many_arguments)]
fn project_parametric_family(
    fam: &mut RealizationFamily,
    units: &[ComposedLaunchUnit],
    shared: &SharedRegionRealization,
    range: std::ops::Range<usize>,
    has_checks: bool,
    num_axes: usize,
    device: &DeviceSpec,
    facts: &seismic_schedule::planning::ValEquiv,
) -> Result<(), String> {
    let RealizationFamily::Parametric(pf) = fam else {
        return Ok(());
    };
    if units.len() < 2 {
        return Ok(());
    }
    let mut owned = (**pf).clone();
    let partial_u = &units[0];
    let merge_u = &units[1];
    {
        let mut base = (*owned.base).clone();
        let alt = &mut Arc::make_mut(&mut base.merged).alternative;
        if let Some(ls) = alt.phases.get_mut(0).and_then(|p| p.launch_spec.as_mut()) {
            copy_projected_spec_parametric_partial(ls, &partial_u.launch_payload.physical_spec);
        } else {
            copy_projected_spec_parametric_partial(
                &mut alt.physical_spec,
                &partial_u.launch_payload.physical_spec,
            );
        }
        if let Some(ls) = alt.phases.get_mut(1).and_then(|p| p.launch_spec.as_mut()) {
            copy_projected_spec_full(ls, &merge_u.launch_payload.physical_spec);
        }
        owned.base = Arc::new(base);
    }

    if let ParametricSplitKind::DecodeSplitKv(ref mut spec) = owned.kind {
        spec.base_partial_barriers = partial_u.launch_payload.physical_spec.dynamic_barriers_per_cta;
        spec.base_merge_barriers = merge_u.launch_payload.physical_spec.dynamic_barriers_per_cta;
        spec.base_merge_subgroup_barriers = merge_u
            .launch_payload
            .physical_spec
            .instruction_demand
            .subgroup_barriers;
        spec.base_merge_workgroup_traffic = merge_u.launch_payload.physical_spec.workgroup_traffic;
        if spec.fast_plan_w_cap.is_some() && spec.direct_kv_regs && spec.num_sg == 1 {
            spec.base_partial_prologue_subgroup_barriers =
                partial_u.launch_payload.physical_spec.instruction_demand.subgroup_barriers;
        }
    }

    if !has_checks || num_axes == 1 {
        if let Some(mut split_proj) = shared.group(range).split_projection() {
            let (partial_scratch, _) = owned.scratch_specs();
            let proved_domain = match &owned.kind {
                ParametricSplitKind::ContractSplit(spec) => {
                    let base_grid = match &owned.base.merged.alternative.payload {
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractMultiRowWarp { realization, .. },
                        ) => Some(realization.symbolic_grid.clone()),
                        _ => None,
                    };
                    let base_input = SplitGeometryInput {
                        block_threads: partial_scratch.block_threads,
                        estimated_grid: spec.base_estimated_grid,
                        dynamic_barriers_per_cta: partial_scratch.dynamic_barriers_per_cta,
                    };
                    match &owned.domain {
                        LegalParamDomain::Interval { lo, hi } => {
                            let rp = split_proj.prove_range(
                                *lo,
                                *hi,
                                base_input,
                                base_grid.as_ref(),
                                device,
                                facts,
                            );
                            split_range_proof_to_domain(rp)?
                        }
                        LegalParamDomain::Explicit(vals) => {
                            let dp = split_proj.prove_counts(
                                vals,
                                |s| {
                                    let input = SplitGeometryInput {
                                        estimated_grid: [
                                            base_input.estimated_grid[0],
                                            base_input.estimated_grid[1],
                                            base_input.estimated_grid[2]
                                                .saturating_mul(u64::from(s)),
                                        ],
                                        ..base_input
                                    };
                                    let grid = base_grid.as_ref().map(|g| {
                                        [
                                            g[0].clone(),
                                            g[1].clone(),
                                            SymExpr::Mul(
                                                Box::new(g[2].clone()),
                                                Box::new(SymExpr::Const(i64::from(s))),
                                            )
                                            .simplify(),
                                        ]
                                    });
                                    (input, grid)
                                },
                                device,
                                facts,
                            );
                            split_range_proof_to_domain(SplitRangeProof::Counts(dp))?
                        }
                        LegalParamDomain::Unit => LegalParamDomain::Unit,
                    }
                }
                ParametricSplitKind::DecodeSplitKv(_) => {
                    let base_input = SplitGeometryInput::from_spec(&partial_scratch);
                    match &owned.domain {
                        LegalParamDomain::Interval { lo, hi } => {
                            let rp = split_proj.prove_range(
                                *lo,
                                *hi,
                                base_input,
                                None,
                                device,
                                facts,
                            );
                            split_range_proof_to_domain(rp)?
                        }
                        LegalParamDomain::Explicit(vals) => {
                            let dp = split_proj.prove_counts(
                                vals,
                                |s| {
                                    (
                                        SplitGeometryInput {
                                            estimated_grid: [
                                                base_input.estimated_grid[0],
                                                base_input.estimated_grid[1],
                                                u64::from(s),
                                            ],
                                            ..base_input
                                        },
                                        None,
                                    )
                                },
                                device,
                                facts,
                            );
                            split_range_proof_to_domain(SplitRangeProof::Counts(dp))?
                        }
                        LegalParamDomain::Unit => LegalParamDomain::Unit,
                    }
                }
            };
            owned.domain = proved_domain;
        }
    }

    owned.boundary =
        BoundaryContract::from_frontier(&owned.base.merged, owned.boundary.exchange);
    owned.code_family = CodeFamilyKey::from_coupled_group(&owned.base);
    *pf = Arc::new(owned);
    Ok(())
}

fn split_range_proof_to_domain(rp: SplitRangeProof) -> Result<LegalParamDomain, String> {
    match rp {
        SplitRangeProof::Interval {
            proved: Some((lo, hi)),
            ..
        } => Ok(LegalParamDomain::interval(lo, hi)),
        SplitRangeProof::Interval {
            proved: None,
            unproved,
            ..
        } => Err(unproved
            .into_iter()
            .next()
            .map(|(_, _, r)| r)
            .unwrap_or_else(|| "parametric split range proved empty".into())),
        SplitRangeProof::Counts(proof) => {
            if proof.proved_ok.is_empty() {
                Err(proof
                    .unproved_or_failed
                    .into_iter()
                    .next()
                    .map(|(_, r)| r)
                    .unwrap_or_else(|| "parametric split domain proved empty".into()))
            } else {
                Ok(LegalParamDomain::Explicit(Arc::from(
                    proof.proved_ok.into_iter().map(|(s, _)| s).collect::<Vec<_>>(),
                )))
            }
        }
    }
}

/// Project per-family lowering geometry, SMEM, barriers, and `SplitProjection`
/// parametric domains onto `PreparedSpanFamilies` in `O(sum_g |F_g|)` calls
/// (ZERO Cartesian expansion) so `HardwareLaunchPricer` sees exact post-lowering
/// launch specs for `Optimize` pricing.
#[allow(clippy::too_many_arguments)]
fn project_prepared_families_lowering(
    mut proj_prepared: PreparedSpanFamilies,
    raw_template: &Arc<SpanTemplate>,
    composed: &ComposedRegion,
    summary: &DemandedCoverageSummary,
    device_spec: &DeviceSpec,
    region_options: &ScheduleProgramOptions,
    exchange: Option<&CollectiveRealization>,
    coupled_routes: Option<&[CollectiveRealization]>,
) -> Result<(Arc<SpanTemplate>, FactoredSpace, Option<String>), CombineFrontierError> {
    let base_len = proj_prepared.groups.len();
    if base_len == 0 || raw_template.topologies.is_empty() {
        let space = FactoredSpace::from_template(
            Arc::clone(raw_template),
            Vec::new(),
            proj_prepared.cuts,
        );
        return Ok((Arc::clone(raw_template), space, None));
    }

    let mut cache = LoweringPlanCache::default();
    let verify_coord = |template: &SpanTemplate,
                        coord: &ChoiceCoord,
                        cache: &mut LoweringPlanCache|
     -> Result<
        Result<(RegionAlternative, SharedRegionRealization), LaunchRealizationError>,
        CombineFrontierError,
    > {
        let mut ra = template.materialize_coord(coord);
        ra.exchange = exchange
            .cloned()
            .or_else(|| coupled_routes.map(|routes| routes[0].clone()));
        verify_region_alternative_coverage(summary, &ra)
            .map_err(|err| CombineFrontierError::InvariantViolation { detail: err.to_string() })?;
        Ok(verify_region_alternative_for_search(
            &composed.program,
            ra,
            Some(&composed.stmt_origin_map),
            Some(&composed.val_equiv),
            device_spec,
            region_options,
            cache,
        ))
    };

    let mut first_infeasible: Option<String> = None;

    // 1. Project base-cover groups `[0..base_len]` in `O(sum_g |F_g|)`.
    let base_topo = raw_template
        .topologies
        .iter()
        .find(|t| t.active_groups.len() == base_len && t.active_groups.iter().all(|&g| g < base_len));
    if let Some(topo) = base_topo {
        let num_axes = topo.num_axes();
        let mut seed_choices: Vec<(u32, ParamBinding)> = Vec::with_capacity(num_axes);
        let mut all_have_binding = true;
        for slot in 0..num_axes {
            let g = topo.active_groups[slot];
            let fams = &proj_prepared.groups[g].families;
            let chosen = fams
                .iter()
                .enumerate()
                .find_map(|(fi, f)| {
                    family_is_statically_legal(f, device_spec)
                        .then(|| f.domain().first_binding().map(|p| (fi as u32, p)))
                        .flatten()
                })
                .or_else(|| {
                    fams.iter()
                        .enumerate()
                        .find_map(|(fi, f)| f.domain().first_binding().map(|p| (fi as u32, p)))
                });
            match chosen {
                Some(ch) => seed_choices.push(ch),
                None => {
                    all_have_binding = false;
                    break;
                }
            }
        }

        if all_have_binding {
            let mut seed_coord = ChoiceCoord::new(topo.id, seed_choices);
            let base_verified = match verify_coord(raw_template.as_ref(), &seed_coord, &mut cache)? {
                Ok(ok) => Some(ok),
                Err(LaunchRealizationError::Invariant(inv)) => {
                    return Err(CombineFrontierError::InvariantViolation {
                        detail: CoverageViolation::RealizationInvariant { detail: inv }.to_string(),
                    });
                }
                Err(LaunchRealizationError::Infeasible(detail)) => {
                    first_infeasible.get_or_insert(detail);
                    let mut found = None;
                    'probe_seed: for slot in 0..num_axes {
                        let g = topo.active_groups[slot];
                        for (fi, fam) in proj_prepared.groups[g].families.iter().enumerate() {
                            let Some(param) = fam.domain().first_binding() else {
                                continue;
                            };
                            if seed_coord.choices[slot] == (fi as u32, param) {
                                continue;
                            }
                            let mut cand = seed_coord.clone();
                            cand.choices[slot] = (fi as u32, param);
                            match verify_coord(raw_template.as_ref(), &cand, &mut cache)? {
                                Ok(ok) => {
                                    seed_coord = cand;
                                    found = Some(ok);
                                    break 'probe_seed;
                                }
                                Err(LaunchRealizationError::Infeasible(d)) => {
                                    first_infeasible.get_or_insert(d);
                                }
                                Err(LaunchRealizationError::Invariant(inv)) => {
                                    return Err(CombineFrontierError::InvariantViolation {
                                        detail: CoverageViolation::RealizationInvariant {
                                            detail: inv,
                                        }
                                        .to_string(),
                                    });
                                }
                            }
                        }
                    }
                    found
                }
            };

            if let Some((base_ra, base_shared)) = base_verified {
                let has_checks = base_shared.has_checks();
                for slot in 0..num_axes {
                    let g = topo.active_groups[slot];
                    let fam_count = proj_prepared.groups[g].families.len();
                    let mut keep = vec![true; fam_count];
                    let launch_start: usize = (0..slot)
                        .map(|prev| {
                            let pg = topo.active_groups[prev];
                            let (pfi, _) = seed_coord.choices[prev];
                            family_launch_count(
                                &raw_template.groups[pg].families[pfi as usize].family,
                            )
                        })
                        .sum();
                    for fi in 0..fam_count {
                        let Some(first_param) =
                            proj_prepared.groups[g].families[fi].domain().first_binding()
                        else {
                            keep[fi] = false;
                            continue;
                        };
                        let mut cand = seed_coord.clone();
                        cand.choices[slot] = (fi as u32, first_param);
                        let owned_pair;
                        let (cand_ra, cand_shared) = if cand == seed_coord {
                            (&base_ra, &base_shared)
                        } else {
                            match verify_coord(raw_template.as_ref(), &cand, &mut cache)? {
                                Ok(pair) => {
                                    owned_pair = pair;
                                    (&owned_pair.0, &owned_pair.1)
                                }
                                Err(LaunchRealizationError::Invariant(inv)) => {
                                    return Err(CombineFrontierError::InvariantViolation {
                                        detail: CoverageViolation::RealizationInvariant {
                                            detail: inv,
                                        }
                                        .to_string(),
                                    });
                                }
                                Err(LaunchRealizationError::Infeasible(detail)) => {
                                    first_infeasible.get_or_insert(detail);
                                    if !has_checks || num_axes == 1 {
                                        // If parametric has a distinct last value, test it before
                                        // declaring the entire family infeasible.
                                        let alt_ok = match &proj_prepared.groups[g].families[fi] {
                                            RealizationFamily::Parametric(pf) => {
                                                let last_p = pf.domain.last().map(ParamBinding::Split);
                                                if let Some(lp) = last_p.filter(|&p| p != first_param) {
                                                    let mut cand2 = seed_coord.clone();
                                                    cand2.choices[slot] = (fi as u32, lp);
                                                    match verify_coord(raw_template.as_ref(), &cand2, &mut cache)? {
                                                        Ok(pair) => Some(pair),
                                                        Err(LaunchRealizationError::Infeasible(_)) => None,
                                                        Err(LaunchRealizationError::Invariant(inv)) => {
                                                            return Err(CombineFrontierError::InvariantViolation {
                                                                detail: CoverageViolation::RealizationInvariant {
                                                                    detail: inv,
                                                                }
                                                                .to_string(),
                                                            });
                                                        }
                                                    }
                                                } else {
                                                    None
                                                }
                                            }
                                            RealizationFamily::Singleton(_) => None,
                                        };
                                        if let Some(pair) = alt_ok {
                                            owned_pair = pair;
                                            (&owned_pair.0, &owned_pair.1)
                                        } else {
                                            keep[fi] = false;
                                            continue;
                                        }
                                    } else {
                                        continue;
                                    }
                                }
                            }
                        };
                        let len = family_launch_count(&proj_prepared.groups[g].families[fi]);
                        let range = launch_start..launch_start + len;
                        if range.end > cand_ra.launch_units.len() {
                            continue;
                        }
                        let is_parametric = matches!(
                            proj_prepared.groups[g].families[fi],
                            RealizationFamily::Parametric(_)
                        );
                        if !is_parametric {
                            project_singleton_family(
                                &mut proj_prepared.groups[g].families[fi],
                                &cand_ra.launch_units[range],
                            );
                        } else if let Err(detail) = project_parametric_family(
                            &mut proj_prepared.groups[g].families[fi],
                            &cand_ra.launch_units[range.clone()],
                            cand_shared,
                            range,
                            has_checks,
                            num_axes,
                            device_spec,
                            &composed.val_equiv,
                        ) {
                            first_infeasible.get_or_insert(detail);
                            if !has_checks || num_axes == 1 {
                                keep[fi] = false;
                            }
                        }
                    }
                    if keep.iter().any(|&k| !k) {
                        let mut idx = 0usize;
                        proj_prepared.groups[g].families.retain(|_| {
                            let k = keep[idx];
                            idx += 1;
                            k
                        });
                    }
                }
            } else if num_axes == 1 {
                // Single group where every family failed lowering.
                proj_prepared.groups[topo.active_groups[0]].families.clear();
            }
        }
    }

    // 2. Project any horizontal segmented-launch families (typically 0-4).
    if !proj_prepared.horizontal.is_empty() {
        let mut keep_h = vec![true; proj_prepared.horizontal.len()];
        // Match each horizontal `(range, fam)` to its group in `raw_template` via a topology
        // covering that horizontal group index `>= base_len`.
        let mut horiz_ranges: Vec<(usize, usize)> = proj_prepared
            .horizontal
            .iter()
            .map(|(r, _)| (r.start, r.end))
            .collect();
        horiz_ranges.sort_unstable();
        horiz_ranges.dedup();
        let range_to_group: HashMap<(usize, usize), usize> = horiz_ranges
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, base_len + i))
            .collect();
        let mut family_cursor_by_group: HashMap<usize, usize> = HashMap::new();
        for (hi, (range, fam)) in proj_prepared.horizontal.iter_mut().enumerate() {
            let Some(&hg) = range_to_group.get(&(range.start, range.end)) else {
                continue;
            };
            let fi = *family_cursor_by_group.entry(hg).or_insert(0);
            *family_cursor_by_group.get_mut(&hg).unwrap() += 1;
            let Some(htopo) = raw_template
                .topologies
                .iter()
                .find(|t| t.active_groups.contains(&hg))
            else {
                continue;
            };
            let Some(hslot) = htopo.active_groups.iter().position(|&g| g == hg) else {
                continue;
            };
            let mut choices = Vec::with_capacity(htopo.num_axes());
            let mut ok_seed = true;
            for (slot, &g) in htopo.active_groups.iter().enumerate() {
                if slot == hslot {
                    match fam.domain().first_binding() {
                        Some(p) => choices.push((fi as u32, p)),
                        None => {
                            ok_seed = false;
                            break;
                        }
                    }
                } else {
                    match raw_template.groups[g].families.iter().enumerate().find_map(
                        |(ofi, af)| af.domain().first_binding().map(|p| (ofi as u32, p)),
                    ) {
                        Some(ch) => choices.push(ch),
                        None => {
                            ok_seed = false;
                            break;
                        }
                    }
                }
            }
            if !ok_seed {
                keep_h[hi] = false;
                continue;
            }
            let coord = ChoiceCoord::new(htopo.id, choices);
            match verify_coord(raw_template.as_ref(), &coord, &mut cache)? {
                Ok((cand_ra, _)) => {
                    let launch_start: usize = (0..hslot)
                        .map(|prev| {
                            let pg = htopo.active_groups[prev];
                            let (pfi, _) = coord.choices[prev];
                            family_launch_count(
                                &raw_template.groups[pg].families[pfi as usize].family,
                            )
                        })
                        .sum();
                    let len = family_launch_count(fam);
                    if launch_start + len <= cand_ra.launch_units.len() {
                        project_singleton_family(
                            fam,
                            &cand_ra.launch_units[launch_start..launch_start + len],
                        );
                    }
                }
                Err(LaunchRealizationError::Infeasible(detail)) => {
                    first_infeasible.get_or_insert(detail);
                    if htopo.num_axes() == 1 {
                        keep_h[hi] = false;
                    }
                }
                Err(LaunchRealizationError::Invariant(inv)) => {
                    return Err(CombineFrontierError::InvariantViolation {
                        detail: CoverageViolation::RealizationInvariant { detail: inv }.to_string(),
                    });
                }
            }
        }
        if keep_h.iter().any(|&k| !k) {
            let mut idx = 0usize;
            proj_prepared.horizontal.retain(|_| {
                let k = keep_h[idx];
                idx += 1;
                k
            });
        }
    }

    let proj_template = SpanTemplate::from_prepared_families(&proj_prepared, exchange.cloned());
    let proj_space = FactoredSpace::from_template(
        Arc::clone(&proj_template),
        Vec::new(),
        proj_prepared.cuts,
    );
    Ok((proj_template, proj_space, first_infeasible))
}

fn build_occurrence_bindings(
    node_indices: &[usize],
    history_tokens: &BTreeMap<usize, seismic_measure::pricing::ObservedHistory>,
    scan_visits: &BTreeMap<usize, seismic_measure::pricing::RecurrentScanVisits>,
    region_options: &ScheduleProgramOptions,
    has_exchange: bool,
    has_coupled_routes: bool,
) -> (OccurrenceBindings, u64) {
    use std::hash::{Hash, Hasher};
    let mut hh = std::collections::hash_map::DefaultHasher::new();
    for node in node_indices {
        history_tokens.get(node).hash(&mut hh);
    }
    let history_key = hh.finish();

    let mut sh = std::collections::hash_map::DefaultHasher::new();
    for node in node_indices {
        scan_visits.get(node).hash(&mut sh);
    }
    let scan_visits_key = sh.finish();

    let mut oh = Sha256::new();
    oh.update(b"seismic.runtime.occ-bindings.v1\0");
    oh.update(hash_schedule_flags(region_options));
    oh.update([u8::from(has_exchange), u8::from(has_coupled_routes)]);
    let alias_weight_hash: [u8; 32] = oh.finalize().into();
    let visibility_hash = u64::from_le_bytes(alias_weight_hash[..8].try_into().unwrap());
    (
        OccurrenceBindings {
            history_key,
            scan_visits_key,
            alias_weight_hash,
        },
        visibility_hash,
    )
}

fn slice_group_charges(
    template: &SpanTemplate,
    coord: &ChoiceCoord,
    charges: &[seismic_schedule::planner::FormedKernelResources],
) -> Vec<(
    seismic_schedule::identity::CodeFamilyKey,
    LegalParamDomain,
    Arc<[seismic_schedule::planner::FormedKernelResources]>,
)> {
    let topo = template
        .topology(coord.topology)
        .expect("coord references unknown topology");
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(coord.choices.len());
    for (slot, &(fi, _)) in coord.choices.iter().enumerate() {
        let g = topo.active_groups[slot];
        let af = &template.groups[g].families[fi as usize];
        let len = family_launch_count(&af.family);
        let slice: Arc<[seismic_schedule::planner::FormedKernelResources]> =
            charges[cursor..cursor + len].into();
        cursor += len;
        out.push((af.code_family, af.domain(), slice));
    }
    assert_eq!(cursor, charges.len(), "group charge slice mismatch");
    out
}

fn assemble_group_charges(
    template: &SpanTemplate,
    coord: &ChoiceCoord,
    realization_idx: usize,
    exact: &HashMap<(usize, ChoiceCoord), Arc<[seismic_schedule::planner::FormedKernelResources]>>,
    per_group: &HashMap<
        (usize, seismic_schedule::identity::CodeFamilyKey),
        Arc<[seismic_schedule::planner::FormedKernelResources]>,
    >,
) -> Option<Arc<[seismic_schedule::planner::FormedKernelResources]>> {
    if let Some(c) = exact.get(&(realization_idx, coord.clone())) {
        return Some(Arc::clone(c));
    }
    let topo = template.topology(coord.topology)?;
    let mut flat = Vec::new();
    for (slot, &(fi, _)) in coord.choices.iter().enumerate() {
        let g = topo.active_groups[slot];
        let cf = template.groups[g].families[fi as usize].code_family;
        let grp = per_group.get(&(realization_idx, cf))?;
        flat.extend_from_slice(grp);
    }
    Some(flat.into())
}

fn record_coupled_coord_refusal(
    template: &SpanTemplate,
    coord: &ChoiceCoord,
    reason: String,
    env: &EvidenceEnvironment,
    evidence: &mut EvidenceStore,
) {
    let topo = template
        .topology(coord.topology)
        .expect("coord references unknown topology");
    let pairs: Vec<(usize, (u32, ParamBinding))> = coord
        .choices
        .iter()
        .enumerate()
        .map(|(slot, &ch)| (slot, ch))
        .collect();
    let refusal = CoupledRefusalKey::new(template.id, coord.topology, pairs);
    let g0 = topo.active_groups[0];
    let (fi0, p0) = coord.choices[0];
    let af0 = &template.groups[g0].families[fi0 as usize];
    let dom0 = match p0 {
        ParamBinding::Unit => LegalParamDomain::Unit,
        ParamBinding::Split(s) => LegalParamDomain::interval(s, s),
    };
    let scope = env.scope_for(af0.code_family, dom0);
    evidence.record_driver(
        scope.clone(),
        DriverObservation::Refused {
            scope,
            reason,
            coupled_tuple: Some(refusal),
        },
    );
}

fn record_driver_refusal(
    template: &SpanTemplate,
    coord: &ChoiceCoord,
    reason: String,
    env: &EvidenceEnvironment,
    evidence: &mut EvidenceStore,
) {
    let topo = template
        .topology(coord.topology)
        .expect("coord references unknown topology");
    if coord.choices.len() == 1 {
        let g = topo.active_groups[0];
        let (fi, _) = coord.choices[0];
        let af = &template.groups[g].families[fi as usize];
        let scope = env.scope_for(af.code_family, af.domain());
        evidence.record_driver(
            scope.clone(),
            DriverObservation::Refused {
                scope,
                reason,
                coupled_tuple: None,
            },
        );
        return;
    }
    record_coupled_coord_refusal(template, coord, reason, env, evidence);
}

/// Exclude an infeasible `Qualify` witness from `work_space` without spurious
/// `k`-way box splitting when a single independent launch caused the failure.
fn exclude_infeasible_qualify_coord(
    template: &SpanTemplate,
    work_space: &mut FactoredSpace,
    coord: &ChoiceCoord,
    failed_launch: Option<usize>,
) {
    if let Some(failed_li) = failed_launch {
        if let Some(topo) = template.topology(coord.topology) {
            let mut cursor = 0usize;
            for (slot, &(fi, param)) in coord.choices.iter().enumerate() {
                let g = topo.active_groups[slot];
                let af = &template.groups[g].families[fi as usize];
                let launch_count = match &af.family {
                    RealizationFamily::Singleton(grp) => {
                        grp.merged.alternative.launch_payloads().len().max(1)
                    }
                    RealizationFamily::Parametric(_) => 2,
                };
                if failed_li < cursor + launch_count {
                    let failed_dom = match param {
                        ParamBinding::Unit => LegalParamDomain::Unit,
                        ParamBinding::Split(s) => LegalParamDomain::interval(s, s),
                    };
                    work_space.apply_family_infeasible(g, fi, &failed_dom);
                    return;
                }
                cursor += launch_count;
            }
        }
    }
    work_space.exclude_tuple(coord);
}

#[cfg(test)]
fn enumerate_space_coords(space: &FactoredSpace) -> Vec<ChoiceCoord> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for res in &space.residuals {
        if res.is_empty() {
            continue;
        }
        let k = res.axes.len();
        let mut per_axis: Vec<Vec<(u32, ParamBinding)>> = Vec::with_capacity(k);
        for axis in res.axes.iter() {
            let mut choices = Vec::new();
            for (fi, dom) in &axis.entries {
                match dom {
                    LegalParamDomain::Unit => choices.push((*fi, ParamBinding::Unit)),
                    LegalParamDomain::Interval { lo, hi } => {
                        for s in *lo..=*hi {
                            choices.push((*fi, ParamBinding::Split(s)));
                        }
                    }
                    LegalParamDomain::Explicit(vals) => {
                        for &s in vals.iter() {
                            choices.push((*fi, ParamBinding::Split(s)));
                        }
                    }
                }
            }
            per_axis.push(choices);
        }
        fn dfs(
            slot: usize,
            topology: u32,
            per_axis: &[Vec<(u32, ParamBinding)>],
            cur: &mut Vec<(u32, ParamBinding)>,
            space: &FactoredSpace,
            seen: &mut HashSet<ChoiceCoord>,
            out: &mut Vec<ChoiceCoord>,
        ) {
            if slot == per_axis.len() {
                let coord = ChoiceCoord::new(topology, cur.clone());
                if space.is_coord_legal(&coord) && seen.insert(coord.clone()) {
                    out.push(coord);
                }
                return;
            }
            for &ch in &per_axis[slot] {
                cur.push(ch);
                dfs(slot + 1, topology, per_axis, cur, space, seen, out);
                cur.pop();
            }
        }
        let mut cur = Vec::with_capacity(k);
        dfs(0, res.topology, &per_axis, &mut cur, space, &mut seen, &mut out);
    }
    out
}

/// Single authoritative composed-span partition search shared by BOTH offline
/// build (`RegionStepGraphBuilder::build`) and device formation
/// (`build_formed_regions_for_device`).
///
/// Composes every candidate span through [`compose_region`] BEFORE selection
/// without pre-requiring unfused singletons to be feasible (so fused-only plans
/// remain reachable), uses explicit [`DeviceSpec`] and authorized
/// [`PairwiseLinks`] when supplied, preserves typed error distinctions
/// (coverage holes, exhausted budgets, impossible spans and broken proposals), and
/// verifies exact 1:1 demanded origin/launch/phase/effect multiplicity.
fn partition_via_composed_frontiers<'a, 'd, F>(
    mut purpose: SearchPurpose<'_>,
    dag_nodes: &[StepOperatorNode],
    target: impl Into<PlanningTarget<'d>>,
    options: &ScheduleProgramOptions,
    search_ctx: ComposedSearchContext<'_>,
    predecessors: Option<&[Vec<usize>]>,
    bindings_for: impl Fn(usize) -> &'a StagedBindings,
    compose_span: F,
) -> Result<SearchProgress<Selection>, PartitionError>
where
    F: Fn(&[usize], &[RegionValueId], &mut Compositions) -> Result<Arc<ComposedRegion>, RegionComposeError>,
{
    let target = target.into();
    let device_spec = target.spec();
    let empty_history = BTreeMap::new();
    let empty_scan_visits = BTreeMap::new();
    let history_tokens = search_ctx.history_tokens.unwrap_or(&empty_history);
    let scan_visits = search_ctx.scan_visits.unwrap_or(&empty_scan_visits);
    if let Some(&index) = history_tokens.keys().find(|&&i| i >= dag_nodes.len()) {
        return Err(PartitionError::InvalidProposal {
            detail: format!("history references absent source node {index}"),
        });
    }
    if let Some(&index) = scan_visits.keys().find(|&&i| i >= dag_nodes.len()) {
        return Err(PartitionError::InvalidProposal {
            detail: format!("scan_visits references absent source node {index}"),
        });
    }
    for (&node, visits) in scan_visits {
        if visits.as_slice().is_empty() {
            return Err(PartitionError::InvalidProposal {
                detail: format!("scan_visits at source node {node} must have at least one segment"),
            });
        }
    }
    let batch_m = options.effective_batch_m(1);
    for (&node, history) in history_tokens {
        for traversal in std::iter::once(&history.primary).chain(history.picked.iter()) {
            if !traversal.covers(batch_m as usize) {
                return Err(PartitionError::InvalidProposal {
                    detail: format!("history at source node {node} cannot cover {batch_m} queries"),
                });
            }
        }
    }
    let is_prefill = batch_m > 1;

    let (links, exchanges, coupled) = match search_ctx.collective_links {
        Some(CollectivePlacement::Inspection(links, ranks)) => (Some((links, ranks)), None, None),
        Some(CollectivePlacement::Opened(exchanges)) => {
            for &idx in exchanges.keys() {
                if !dag_nodes.get(idx).is_some_and(|n| n.node_idx == idx && n.barrier_flags.has_collective) {
                    return Err(PartitionError::InvalidProposal {
                        detail: format!("exchange at entry {idx} requires a collective boundary"),
                    });
                }
            }
            (None, Some(exchanges), None)
        }
        Some(CollectivePlacement::Coupled { offers, coupling }) => {
            if !matches!(target, PlanningTarget::Calibrated(_)) {
                return Err(PartitionError::InvalidProposal {
                    detail: "coupled collective joint search requires a calibrated PlanningTarget::Calibrated target".into(),
                });
            }
            if purpose.objective != SearchObjective::Optimize {
                return Err(PartitionError::InvalidProposal {
                    detail: "coupled collective joint search requires SearchObjective::Optimize".into(),
                });
            }
            for (&idx, routes) in offers {
                if !dag_nodes.get(idx).is_some_and(|n| n.node_idx == idx && n.barrier_flags.has_collective) {
                    return Err(PartitionError::InvalidProposal {
                        detail: format!("coupled exchange offers at entry {idx} require a collective boundary"),
                    });
                }
                if routes.is_empty() {
                    return Err(PartitionError::InvalidProposal {
                        detail: format!("coupled exchange offers at entry {idx} must be non-empty"),
                    });
                }
            }
            (None, None, Some((offers, coupling)))
        }
        None => (None, None, None),
    };
    if let Some(replay) = purpose.replay.as_deref_mut() {
        // A loaded rejection can make an entire span unreachable.
        for span in replay.spans.values_mut() {
            span.pending.clear();
        }
    }
    let required_ctas = if device_spec.limits().residency.reported().is_some() {
        options.min_ctas_per_sm.max(1)
    } else {
        1
    };
    let resources = match target {
        PlanningTarget::Calibrated(physics) => Some(ResourceGraph::from_physics(physics)),
        PlanningTarget::Unpriced(_) => None,
    };
    let precomputed = match (target, resources.as_ref()) {
        (PlanningTarget::Calibrated(physics), Some(res)) => Some(
            seismic_schedule::planner::PrecomputedLaunchContext::new(physics, res, required_ctas)
                .map_err(|detail| PartitionError::InvalidProfile { detail })?,
        ),
        _ => None,
    };
    let hw_pricer = precomputed.as_ref().map(HardwareLaunchPricer::new);
    let unpriced_pricer = UnpricedChoicePricer::new(device_spec, required_ctas);
    let pricer: &dyn ChoicePricer = match hw_pricer.as_ref() {
        Some(hw) => hw,
        None => &unpriced_pricer,
    };
    let env = EvidenceEnvironment {
        target_hash: hash_device_spec_legality(device_spec),
        options_hash: hash_schedule_flags(options),
        device_legality_hash: hash_device_spec_legality(device_spec),
        driver_epoch: 0,
    };
    let mut session = FactoredSpanSession::new(env);

    let deferred = purpose.deferred_reconciliation();
    let mut local = Admissions::default();
    let admissions = purpose.admissions.take().unwrap_or(&mut local);
    let mut propose_composed_span = |node_indices: &[usize],
                                 elided_values: &[RegionValueId],
                                 admit: &mut dyn FnMut(RegionOffer<RegionWitness>)|
     -> Result<Vec<FrontierCut>, CombineFrontierError> {
        let root = compose_span(node_indices, elided_values, &mut admissions.composed)
            .map_err(|e| CombineFrontierError::RejectedSpan { detail: format!("compose_region: {e}") })?;
        let region_options = scoped_region_options(
            options, dag_nodes.len(), node_indices, &bindings_for,
        );
        let exchange = exchanges.and_then(|placed| node_indices.iter().find_map(|i| placed.get(i)));
        let coupled_routes = coupled.and_then(|(offers, _)| {
            node_indices.iter().find_map(|i| offers.get(i)).map(Vec::as_slice)
        });
        if (exchange.is_some() || coupled_routes.is_some()) && node_indices.len() != 1 {
            return Err(CombineFrontierError::InvariantViolation {
                detail: format!("fused across collective placement boundary {node_indices:?}"),
            });
        }
        let finish = |mut cuts: Vec<FrontierCut>,
                      pending: PendingOrdinals,
                      span: Option<&mut VerifiedSpan>,
                      legal: bool,
                      failure: Option<String>| {
            if !pending.is_empty() {
                cuts.push(FrontierCut::Formation { unformed: pending.len() });
                if let Some(span) = span {
                    assert!(
                        pending.0.iter().all(|r| r.end <= span.ordinal_entries.len()),
                        "pending formation ordinal outside admitted span table"
                    );
                    span.pending = pending;
                }
            }
            if let (false, Some(detail)) = (legal, failure) {
                return Err(if cuts.is_empty() {
                    CombineFrontierError::RejectedSpan { detail }
                } else {
                    CombineFrontierError::BoundedSearchExhausted { cuts, detail }
                });
            }
            Ok(cuts)
        };
        let mut legal = false;
        let mut pending = PendingOrdinals::default();
        let mut first_limit_violation: Option<String> = None;
        let disallowed = purpose.denied
            .and_then(|map| map.get(&(node_indices.to_vec(), elided_values.to_vec())))
            .map(Vec::as_slice)
            .unwrap_or_default();
        let experiment = purpose.objective == SearchObjective::Experiment;
        let exchange_for_template = if coupled_routes.is_some() {
            None
        } else {
            exchange.cloned()
        };

        // Dedicated fast path for `SearchObjective::Experiment` (`direct = true`
        // deferring split-K, falling back to `direct = false` if exhausted).
        if experiment {
            let mut all_cuts = root.incomplete_fusion_cuts.clone();
            let mut any_realization_covered = false;
            let mut first_coverage_error: Option<CombineFrontierError> = None;
            let realization_total = root.realization_count();
            for (realization_idx, composed) in root.reachable_realization_arcs() {
                let realization_ref = RealizationRef::new(Arc::clone(&root), realization_idx);
                let mut pg = match build_plan_graph_from_composed_for_device_spec(
                    &composed,
                    device_spec,
                    Some(batch_m),
                    Some(&region_options),
                    None,
                    links.map(|(links, ordered_ranks)| CollectiveLinkAuth {
                        links,
                        ordered_ranks,
                    }),
                ) {
                    Ok(pg) => pg,
                    Err(e) => {
                        let detail = format!("realization {realization_idx} build_plan_graph: {e}");
                        all_cuts.push(FrontierCut::Provider { detail: detail.clone() });
                        first_coverage_error.get_or_insert(
                            CombineFrontierError::NoProviderCoverage { detail },
                        );
                        continue;
                    }
                };
                any_realization_covered = true;
                let summary = DemandedCoverageSummary::from_plan_graph(&pg, &composed.program);
                let mut outputs = BTreeMap::<TensorId, Vec<String>>::new();
                for port in &composed.cache_key.external_slot_incidence {
                    if port.is_mut {
                        let (name, _) = &composed.cache_key.external_port_order[port.external_slot_idx];
                        let local = region_scoped_name(
                            composed.entry_count(), port.local_instance as usize, &port.port_name,
                        );
                        outputs.entry(composed.external_tensors[name]).or_default().push(local);
                    }
                }
                for (local, source) in node_indices.iter().enumerate() {
                    let entry_id = seismic_schedule::planning::EntryInstanceId(local as u64);
                    if let Some(tokens) = history_tokens.get(source) {
                        pg.history_tokens.insert(entry_id, tokens.clone());
                    }
                    if let Some(visits) = scan_visits.get(source) {
                        pg.scan_visits.insert(entry_id, visits.clone());
                    }
                }
                let mut direct = true;
                let realization_cuts = loop {
                    let mut deferred_cuts = Vec::new();
                    let prepared = match prepare_bound_plan_graph_families(
                        &pg,
                        &composed.program,
                        is_prefill,
                        device_spec,
                        options.admit_quantized_act_i8,
                        links,
                        Some(&outputs),
                        direct.then_some(&mut deferred_cuts),
                    ) {
                        Ok(p) => p,
                        Err(err @ (CombineFrontierError::InvariantViolation { .. }
                            | CombineFrontierError::EmptyMandatoryOps)) => return Err(err),
                        Err(CombineFrontierError::BoundedSearchExhausted { mut cuts, detail }) => {
                            cuts.extend(deferred_cuts);
                            first_limit_violation.get_or_insert(detail);
                            if !cuts.is_empty() && direct {
                                direct = false;
                                continue;
                            }
                            break cuts;
                        }
                        Err(CombineFrontierError::RejectedSpan { detail }
                            | CombineFrontierError::ProvenInfeasible { detail, .. }) => {
                            first_limit_violation.get_or_insert(detail);
                            if !deferred_cuts.is_empty() && direct {
                                direct = false;
                                continue;
                            }
                            break deferred_cuts;
                        }
                        Err(CombineFrontierError::NoProviderCoverage { detail }) => {
                            if !deferred_cuts.is_empty() && direct {
                                direct = false;
                                continue;
                            }
                            let scoped = format!(
                                "realization {realization_idx} provider coverage: {detail}"
                            );
                            deferred_cuts.push(FrontierCut::Provider { detail: scoped.clone() });
                            first_coverage_error.get_or_insert(
                                CombineFrontierError::NoProviderCoverage { detail: scoped },
                            );
                            break deferred_cuts;
                        }
                    };
                    let mut cuts = prepared.cuts.clone();
                    let template =
                        SpanTemplate::from_prepared_families(&prepared, exchange_for_template.clone());
                    let mut work_space = FactoredSpace::from_template(
                        Arc::clone(&template),
                        Vec::new(),
                        prepared.cuts.clone(),
                    );
                    let mut local_evidence = EvidenceStore::new();
                    let mut lowering_cache = LoweringPlanCache::default();
                    let mut found_legal = false;
                    loop {
                        match session.qualify_span(&work_space, &local_evidence) {
                            QualifyOutcome::Infeasible(reasons) => {
                                if let Some(r) = reasons.into_iter().next() {
                                    first_limit_violation.get_or_insert(r);
                                }
                                break;
                            }
                            QualifyOutcome::Qualified(witnesses) => {
                                for qw in witnesses {
                                    let mut ra = template.materialize_coord(&qw.coord);
                                    ra.exchange = exchange
                                        .cloned()
                                        .or_else(|| coupled_routes.map(|r| r[0].clone()));
                                    verify_region_alternative_coverage(&summary, &ra).map_err(|err| {
                                        CombineFrontierError::InvariantViolation {
                                            detail: err.to_string(),
                                        }
                                    })?;
                                    let (mut ra, verified) = match verify_region_alternative_for_search(
                                        &composed.program,
                                        ra,
                                        Some(&composed.stmt_origin_map),
                                        Some(&composed.val_equiv),
                                        device_spec,
                                        &region_options,
                                        &mut lowering_cache,
                                    ) {
                                        Ok(pair) => pair,
                                        Err(LaunchRealizationError::Infeasible(detail)) => {
                                            first_limit_violation.get_or_insert(detail);
                                            work_space.exclude_tuple(&qw.coord);
                                            continue;
                                        }
                                        Err(LaunchRealizationError::Invariant(detail)) => {
                                            return Err(CombineFrontierError::InvariantViolation {
                                                detail: CoverageViolation::RealizationInvariant {
                                                    detail,
                                                }
                                                .to_string(),
                                            });
                                        }
                                    };
                                    let mut witness = RegionWitness {
                                        realization: realization_ref.clone(),
                                        template: Arc::clone(&template),
                                        coord: qw.coord.clone(),
                                        verified,
                                        exchange: ra.exchange.clone(),
                                        loaded: None,
                                        comparison_digest: purpose.comparison.map(|_| {
                                            realization_proposal_digest(&composed, &ra)
                                        }),
                                    };
                                    if !disallowed.is_empty()
                                        && disallowed.contains(&witness.canonical_key())
                                    {
                                        first_limit_violation.get_or_insert_with(|| {
                                            "driver rejected this selected realization".into()
                                        });
                                        work_space.exclude_tuple(&qw.coord);
                                        continue;
                                    }
                                    if let Some(lookup) = purpose.loaded {
                                        match lookup.get(
                                            node_indices,
                                            &composed,
                                            &region_options,
                                            &ra,
                                        ) {
                                            None => {}
                                            Some(Err(reason)) => {
                                                first_limit_violation
                                                    .get_or_insert_with(|| reason.to_string());
                                                record_driver_refusal(
                                                    &template,
                                                    &qw.coord,
                                                    reason.to_string(),
                                                    &env,
                                                    &mut local_evidence,
                                                );
                                                work_space.exclude_tuple(&qw.coord);
                                                continue;
                                            }
                                            Some(Ok(kernel)) => {
                                                match reconcile_launches(&mut ra.launch_units, kernel) {
                                                    Ok(reports) => witness.loaded = Some(reports),
                                                    Err(detail) => {
                                                        first_limit_violation.get_or_insert(detail);
                                                        work_space.exclude_tuple(&qw.coord);
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    admit(RegionOffer::Single(ra.into_price(), witness));
                                    legal = true;
                                    found_legal = true;
                                    break;
                                }
                                if found_legal {
                                    break;
                                }
                            }
                        }
                    }
                    if !deferred_cuts.is_empty() && !found_legal {
                        direct = false;
                        continue;
                    }
                    cuts.extend(deferred_cuts);
                    break cuts;
                };
                all_cuts.extend(realization_cuts);
                if legal {
                    if realization_idx + 1 < realization_total {
                        all_cuts.push(FrontierCut::Provider {
                            detail: format!(
                                "experiment stopped after realization {realization_idx}; {} sibling realizations deferred",
                                realization_total - realization_idx - 1
                            ),
                        });
                    }
                    break;
                }
            }
            if !any_realization_covered {
                if let Some(err) = first_coverage_error {
                    return Err(err);
                }
            }
            if !legal && first_limit_violation.is_none() {
                if let Some(err) = first_coverage_error {
                    return Err(err);
                }
            }
            return finish(all_cuts, pending, None, legal, first_limit_violation);
        }

        // Cross-layer `SpanTemplate` + `FactoredSpace` sharing in `Admissions`
        // for BOTH `SearchObjective::Qualify` AND `SearchObjective::Optimize`.
        let slot = purpose.replay.as_deref_mut().map(|replay| {
            replay.spans.entry((node_indices.to_vec(), elided_values.to_vec()))
        });
        let share = links.is_none()
            && exchanges.is_none()
            && coupled.is_none()
            && dag_nodes.len() > 1
            && matches!(purpose.objective, SearchObjective::Optimize | SearchObjective::Qualify);
        let root_hash = realization_set_hash(&root);
        let local_key = share.then(|| (
            root_hash,
            node_indices.iter().map(|node| history_tokens.get(node).cloned()).collect::<Vec<_>>(),
            node_indices.iter().map(|node| scan_visits.get(node).cloned()).collect::<Vec<_>>(),
        ));
        let previous = match &slot {
            Some(std::collections::btree_map::Entry::Occupied(entry)) => {
                Some(Arc::clone(&entry.get().domain))
            }
            _ => local_key.as_ref().and_then(|(hash, history, visits)| {
                admissions.domains.get_mut(hash)?.iter_mut().find(|a| {
                    same_composed_realization_set(&a.source, &root)
                        && a.options == region_options
                        && a.history == *history
                        && a.scan_visits == *visits
                }).map(|a| {
                    if !a.current {
                        crate::host_trace::event("verified_domain", "hit",
                            || format!("reused static region {hash:x}"));
                        a.current = true;
                    }
                    Arc::clone(&a.domain)
                })
            }),
        };
        let domain = if let Some(domain) = previous {
            domain
        } else {
            let mut all_cuts = root.incomplete_fusion_cuts.clone();
            let mut realizations = Vec::new();
            let mut any_realization_covered = false;
            let mut first_coverage_error: Option<CombineFrontierError> = None;
            let mut build_rejection: Option<String> = None;

            for (realization_idx, composed) in root.reachable_realization_arcs() {
                let realization_ref = RealizationRef::new(Arc::clone(&root), realization_idx);
                let pg_hash = composed.cache_key.structural_hash();
                let retained_pg = local_key.as_ref().filter(|_| links.is_none()).and_then(|_| {
                    admissions.plan_graphs.get_mut(&pg_hash)?.iter_mut().find(|g| {
                        same_composed_source(&g.source, &composed)
                            && g.options == region_options
                            && g.batch_m == batch_m
                    }).map(|g| {
                        if !g.current {
                            crate::host_trace::event("retained_plan_graph", "hit",
                                || format!("reused plan graph {pg_hash:x} for history revaluation"));
                            g.current = true;
                        }
                        (g.plan_graph.clone(), g.summary.clone(), g.outputs.clone())
                    })
                });
                let (mut pg, summary, outputs) = if let Some(hit) = retained_pg {
                    #[cfg(test)]
                    {
                        admissions.plan_graph_hits += 1;
                    }
                    any_realization_covered = true;
                    hit
                } else {
                    #[cfg(test)]
                    {
                        admissions.plan_graph_builds += 1;
                    }
                    let base_pg = match build_plan_graph_from_composed_for_device_spec(
                        &composed,
                        device_spec,
                        Some(batch_m),
                        Some(&region_options),
                        None,
                        links.map(|(links, ordered_ranks)| CollectiveLinkAuth {
                            links,
                            ordered_ranks,
                        }),
                    ) {
                        Ok(pg) => pg,
                        Err(e) => {
                            let detail = format!("realization {realization_idx} build_plan_graph: {e}");
                            all_cuts.push(FrontierCut::Provider { detail: detail.clone() });
                            first_coverage_error.get_or_insert(
                                CombineFrontierError::NoProviderCoverage { detail },
                            );
                            continue;
                        }
                    };
                    any_realization_covered = true;
                    let summary = DemandedCoverageSummary::from_plan_graph(&base_pg, &composed.program);
                    let mut outputs = BTreeMap::<TensorId, Vec<String>>::new();
                    for port in &composed.cache_key.external_slot_incidence {
                        if port.is_mut {
                            let (name, _) = &composed.cache_key.external_port_order[port.external_slot_idx];
                            let local = region_scoped_name(
                                composed.entry_count(), port.local_instance as usize, &port.port_name,
                            );
                            outputs.entry(composed.external_tensors[name]).or_default().push(local);
                        }
                    }
                    if let Some((_, history, visits)) = local_key.as_ref().filter(|_| links.is_none()) {
                        if history.iter().any(Option::is_some) || visits.iter().any(Option::is_some) {
                            admissions.plan_graphs.entry(pg_hash).or_default().push(RetainedPlanGraph {
                                root: Arc::clone(&root),
                                source: Arc::clone(&composed),
                                options: region_options.clone(),
                                batch_m,
                                plan_graph: base_pg.clone(),
                                summary: summary.clone(),
                                outputs: outputs.clone(),
                                current: true,
                            });
                        }
                    }
                    (base_pg, summary, outputs)
                };

                for (local, source) in node_indices.iter().enumerate() {
                    let entry_id = seismic_schedule::planning::EntryInstanceId(local as u64);
                    if let Some(tokens) = history_tokens.get(source) {
                        pg.history_tokens.insert(entry_id, tokens.clone());
                    }
                    if let Some(visits) = scan_visits.get(source) {
                        pg.scan_visits.insert(entry_id, visits.clone());
                    }
                }

                let prepared = match prepare_bound_plan_graph_families(
                    &pg,
                    &composed.program,
                    is_prefill,
                    device_spec,
                    options.admit_quantized_act_i8,
                    links,
                    Some(&outputs),
                    None,
                ) {
                    Ok(p) => p,
                    Err(err @ (CombineFrontierError::InvariantViolation { .. }
                        | CombineFrontierError::EmptyMandatoryOps)) => return Err(err),
                    Err(CombineFrontierError::BoundedSearchExhausted { cuts, detail }) => {
                        all_cuts.extend(cuts);
                        build_rejection.get_or_insert(detail);
                        continue;
                    }
                    Err(CombineFrontierError::RejectedSpan { detail }
                        | CombineFrontierError::ProvenInfeasible { detail, .. }) => {
                        build_rejection.get_or_insert(detail);
                        continue;
                    }
                    Err(CombineFrontierError::NoProviderCoverage { detail }) => {
                        let scoped = format!(
                            "realization {realization_idx} provider coverage: {detail}"
                        );
                        all_cuts.push(FrontierCut::Provider { detail: scoped.clone() });
                        first_coverage_error.get_or_insert(
                            CombineFrontierError::NoProviderCoverage { detail: scoped },
                        );
                        continue;
                    }
                };
                all_cuts.extend(prepared.cuts.iter().cloned());
                let raw_template = SpanTemplate::from_prepared_families(
                    &prepared,
                    exchange_for_template.clone(),
                );
                let raw_space = FactoredSpace::from_template(
                    Arc::clone(&raw_template),
                    Vec::new(),
                    prepared.cuts.clone(),
                );
                realizations.push(RealizationSpace {
                    realization: realization_ref,
                    summary,
                    raw_template,
                    raw_space,
                    qualified: std::sync::OnceLock::new(),
                    projected: std::sync::OnceLock::new(),
                    prepared: std::sync::Mutex::new(
                        (purpose.objective != SearchObjective::Qualify).then_some(prepared),
                    ),
                    exchange: exchange_for_template.clone(),
                });
            }

            if !any_realization_covered {
                if let Some(err) = first_coverage_error {
                    return Err(err);
                }
            }
            if realizations.is_empty() && build_rejection.is_none() {
                if let Some(err) = first_coverage_error {
                    return Err(err);
                }
            }
            let domain = Arc::new(VerifiedDomain {
                realizations,
                cuts: all_cuts,
                first_rejection: build_rejection,
                #[cfg(test)]
                device: Some(Arc::new(device_spec.clone())),
                #[cfg(test)]
                region_options: Some(region_options.clone()),
            });
            if let Some((hash, history, visits)) = local_key {
                admissions.domains.entry(hash).or_default().push(Admission {
                    source: Arc::clone(&root),
                    options: region_options.clone(),
                    history,
                    scan_visits: visits,
                    current: true,
                    domain: Arc::clone(&domain),
                });
            }
            domain
        };

        for rspace in &domain.realizations {
            let exchange_matches = match coupled_routes {
                Some(_) => rspace.exchange.is_none(),
                None => rspace.exchange.as_ref() == exchange,
            };
            if !exchange_matches {
                return Err(CombineFrontierError::InvariantViolation {
                    detail: format!("exchange changed during formation of {node_indices:?}"),
                });
            }
        }
        if let Some(detail) = &domain.first_rejection {
            first_limit_violation.get_or_insert_with(|| detail.clone());
        }

        let mut span = slot.map(|entry| {
            entry.or_insert_with(|| VerifiedSpan::new(Arc::clone(&domain), deferred))
        });

        match purpose.objective {
            SearchObjective::Qualify => {
                let can_use_cached_qualify = disallowed.is_empty()
                    && purpose.loaded.is_none()
                    && purpose.comparison.is_none()
                    && exchange.is_none()
                    && coupled_routes.is_none();
                for rspace in &domain.realizations {
                    if rspace.raw_space.is_empty() {
                        continue;
                    }
                    let raw_template = &rspace.raw_template;
                    let composed = rspace.realization.as_composed();
                    if can_use_cached_qualify {
                        let cached = rspace
                            .qualified
                            .get_or_init(|| {
                                let mut work_space = rspace.raw_space.clone();
                                let local_evidence = EvidenceStore::new();
                                let mut lowering_cache = LoweringPlanCache::default();
                                let mut verified_cache: HashMap<
                                    ChoiceCoord,
                                    (RegionPrice, SharedRegionRealization, Option<CollectiveRealization>),
                                > = HashMap::new();
                                let mut local_first_rej: Option<String> = None;
                                loop {
                                    match session.qualify_span(&work_space, &local_evidence) {
                                        QualifyOutcome::Infeasible(reasons) => {
                                            if let Some(r) = reasons.into_iter().next() {
                                                local_first_rej.get_or_insert(r);
                                            }
                                            return Ok((Vec::new(), local_first_rej));
                                        }
                                        QualifyOutcome::Qualified(witnesses) => {
                                            let mut any_excluded = false;
                                            let mut ready: Vec<QualifiedWitnessCacheEntry> =
                                                Vec::with_capacity(witnesses.len());
                                            for qw in witnesses {
                                                if let Some((price, verified, w_ex)) =
                                                    verified_cache.get(&qw.coord)
                                                {
                                                    ready.push((
                                                        qw.coord,
                                                        price.clone(),
                                                        verified.clone(),
                                                        w_ex.clone(),
                                                    ));
                                                    continue;
                                                }
                                                let ra = raw_template.materialize_coord(&qw.coord);
                                                verify_region_alternative_coverage(
                                                    &rspace.summary,
                                                    &ra,
                                                )
                                                .map_err(|err| {
                                                    CombineFrontierError::InvariantViolation {
                                                        detail: err.to_string(),
                                                    }
                                                })?;
                                                match verify_region_alternative_for_search_with_launch_hint(
                                                    &composed.program,
                                                    ra,
                                                    Some(&composed.stmt_origin_map),
                                                    Some(&composed.val_equiv),
                                                    device_spec,
                                                    &region_options,
                                                    &mut lowering_cache,
                                                ) {
                                                    Ok((verified_ra, verified)) => {
                                                        let w_ex = verified_ra.exchange.clone();
                                                        let price = verified_ra.into_price();
                                                        verified_cache.insert(
                                                            qw.coord.clone(),
                                                            (
                                                                price.clone(),
                                                                verified.clone(),
                                                                w_ex.clone(),
                                                            ),
                                                        );
                                                        ready.push((
                                                            qw.coord,
                                                            price,
                                                            verified,
                                                            w_ex,
                                                        ));
                                                    }
                                                    Err((
                                                        LaunchRealizationError::Infeasible(detail),
                                                        failed_li,
                                                    )) => {
                                                        local_first_rej.get_or_insert(detail);
                                                        exclude_infeasible_qualify_coord(
                                                            raw_template,
                                                            &mut work_space,
                                                            &qw.coord,
                                                            failed_li,
                                                        );
                                                        any_excluded = true;
                                                        continue;
                                                    }
                                                    Err((
                                                        LaunchRealizationError::Invariant(detail),
                                                        _,
                                                    )) => {
                                                        return Err(
                                                            CombineFrontierError::InvariantViolation {
                                                                detail: CoverageViolation::RealizationInvariant {
                                                                    detail,
                                                                }
                                                                .to_string(),
                                                            },
                                                        );
                                                    }
                                                }
                                            }
                                            if any_excluded {
                                                continue;
                                            }
                                            return Ok((ready, local_first_rej));
                                        }
                                    }
                                }
                            })
                            .as_ref()
                            .map_err(Clone::clone)?;
                        if let Some(detail) = &cached.1 {
                            first_limit_violation.get_or_insert_with(|| detail.clone());
                        }
                        for (coord, price, verified, w_ex) in &cached.0 {
                            legal = true;
                            let witness = RegionWitness {
                                realization: rspace.realization.clone(),
                                template: Arc::clone(raw_template),
                                coord: coord.clone(),
                                verified: verified.clone(),
                                exchange: w_ex.clone(),
                                loaded: None,
                                comparison_digest: None,
                            };
                            admit(RegionOffer::Single(price.clone(), witness));
                        }
                        continue;
                    }
                    let mut work_space = rspace.raw_space.clone();
                    let mut local_evidence = EvidenceStore::new();
                    let mut lowering_cache = LoweringPlanCache::default();
                    let mut verified_cache: HashMap<
                        ChoiceCoord,
                        (RegionAlternative, SharedRegionRealization),
                    > = HashMap::new();
                    loop {
                        match session.qualify_span(&work_space, &local_evidence) {
                            QualifyOutcome::Infeasible(reasons) => {
                                if let Some(r) = reasons.into_iter().next() {
                                    first_limit_violation.get_or_insert(r);
                                }
                                break;
                            }
                            QualifyOutcome::Qualified(witnesses) => {
                                let mut any_excluded = false;
                                let mut ready = Vec::with_capacity(witnesses.len());
                                for qw in witnesses {
                                    let (mut ra, verified) = if let Some(hit) =
                                        verified_cache.get(&qw.coord)
                                    {
                                        hit.clone()
                                    } else {
                                        let mut ra = raw_template.materialize_coord(&qw.coord);
                                        ra.exchange = exchange
                                            .cloned()
                                            .or_else(|| coupled_routes.map(|r| r[0].clone()));
                                        verify_region_alternative_coverage(&rspace.summary, &ra)
                                            .map_err(|err| CombineFrontierError::InvariantViolation {
                                                detail: err.to_string(),
                                            })?;
                                        match verify_region_alternative_for_search_with_launch_hint(
                                            &composed.program,
                                            ra,
                                            Some(&composed.stmt_origin_map),
                                            Some(&composed.val_equiv),
                                            device_spec,
                                            &region_options,
                                            &mut lowering_cache,
                                        ) {
                                            Ok(pair) => {
                                                verified_cache
                                                    .insert(qw.coord.clone(), pair.clone());
                                                pair
                                            }
                                            Err((
                                                LaunchRealizationError::Infeasible(detail),
                                                failed_li,
                                            )) => {
                                                first_limit_violation.get_or_insert(detail);
                                                exclude_infeasible_qualify_coord(
                                                    raw_template,
                                                    &mut work_space,
                                                    &qw.coord,
                                                    failed_li,
                                                );
                                                any_excluded = true;
                                                continue;
                                            }
                                            Err((LaunchRealizationError::Invariant(detail), _)) => {
                                                return Err(
                                                    CombineFrontierError::InvariantViolation {
                                                        detail: CoverageViolation::RealizationInvariant {
                                                            detail,
                                                        }
                                                        .to_string(),
                                                    },
                                                );
                                            }
                                        }
                                    };
                                    let mut witness = RegionWitness {
                                        realization: rspace.realization.clone(),
                                        template: Arc::clone(raw_template),
                                        coord: qw.coord.clone(),
                                        verified,
                                        exchange: ra.exchange.clone(),
                                        loaded: None,
                                        comparison_digest: purpose.comparison.map(|_| {
                                            realization_proposal_digest(composed, &ra)
                                        }),
                                    };
                                    if !disallowed.is_empty()
                                        && disallowed.contains(&witness.canonical_key())
                                    {
                                        first_limit_violation.get_or_insert_with(|| {
                                            "driver rejected this selected realization".into()
                                        });
                                        work_space.exclude_tuple(&qw.coord);
                                        any_excluded = true;
                                        continue;
                                    }
                                    if let Some(lookup) = purpose.loaded {
                                        match lookup.get(
                                            node_indices,
                                            composed,
                                            &region_options,
                                            &ra,
                                        ) {
                                            None => {}
                                            Some(Err(reason)) => {
                                                first_limit_violation
                                                    .get_or_insert_with(|| reason.to_string());
                                                record_driver_refusal(
                                                    raw_template,
                                                    &qw.coord,
                                                    reason.to_string(),
                                                    &env,
                                                    &mut local_evidence,
                                                );
                                                work_space.exclude_tuple(&qw.coord);
                                                any_excluded = true;
                                                continue;
                                            }
                                            Some(Ok(kernel)) => {
                                                match reconcile_launches(&mut ra.launch_units, kernel)
                                                {
                                                    Ok(reports) => witness.loaded = Some(reports),
                                                    Err(detail) => {
                                                        first_limit_violation.get_or_insert(detail);
                                                        work_space.exclude_tuple(&qw.coord);
                                                        any_excluded = true;
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    ready.push((ra, witness));
                                }
                                if any_excluded {
                                    continue;
                                }
                                for (ra, witness) in ready {
                                    legal = true;
                                    admit(RegionOffer::Single(ra.into_price(), witness));
                                }
                                break;
                            }
                        }
                    }
                }
            }
            SearchObjective::Optimize => {
                let (occ_bindings, visibility_hash) = build_occurrence_bindings(
                    node_indices,
                    history_tokens,
                    scan_visits,
                    &region_options,
                    exchange.is_some(),
                    coupled_routes.is_some(),
                );
                let is_sparse = span.as_deref().is_some_and(|s| s.originated_cold);
                if is_sparse {
                    let span_mut = span.as_deref_mut().expect("sparse span exists");
                    let new_ordinals: Vec<usize> = span_mut
                        .resolved
                        .iter()
                        .copied()
                        .filter(|ord| !span_mut.ingested_ordinals.contains(ord))
                        .collect();
                    if !new_ordinals.is_empty() {
                        let lookup = purpose.loaded.expect("sparse span has driver lookup");
                        for ord in new_ordinals {
                            span_mut.ingested_ordinals.insert(ord);
                            let entry = span_mut.ordinal_entries[ord].clone();
                            match lookup.get(
                                node_indices,
                                entry.witness.realization.as_composed(),
                                &region_options,
                                &entry.ra,
                            ) {
                                None => {
                                    panic!("resolved admission lost its exact driver response");
                                }
                                Some(Err(reason)) => {
                                    first_limit_violation
                                        .get_or_insert_with(|| reason.to_string());
                                    record_driver_refusal(
                                        &entry.witness.template,
                                        &entry.coord,
                                        reason.to_string(),
                                        &env,
                                        &mut span_mut.realization_evidence[entry.realization_idx],
                                    );
                                }
                                Some(Ok(charges)) => {
                                    if let Err(detail) =
                                        validate_loaded_reports(&entry.ra.launch_units, charges, 1)
                                    {
                                        first_limit_violation.get_or_insert_with(|| detail.clone());
                                        record_driver_refusal(
                                            &entry.witness.template,
                                            &entry.coord,
                                            detail,
                                            &env,
                                            &mut span_mut.realization_evidence
                                                [entry.realization_idx],
                                        );
                                    } else {
                                        let sliced = slice_group_charges(
                                            &entry.witness.template,
                                            &entry.coord,
                                            charges,
                                        );
                                        for (cf, dom, grp_charges) in sliced {
                                            if !grp_charges.is_empty() {
                                                let scope = env.scope_for(cf, dom);
                                                span_mut.realization_evidence
                                                    [entry.realization_idx]
                                                    .record_driver(
                                                        scope,
                                                        DriverObservation::formed_multi(Arc::clone(
                                                            &grp_charges,
                                                        )),
                                                    );
                                            }
                                            span_mut
                                                .group_loaded_charges
                                                .entry((entry.realization_idx, cf))
                                                .or_insert(grp_charges);
                                        }
                                        span_mut.exact_loaded_charges.insert(
                                            (entry.realization_idx, entry.coord.clone()),
                                            Arc::clone(charges),
                                        );
                                    }
                                }
                            }
                        }
                    }

                    let mut round_pending: BTreeMap<usize, RegionAlternative> = BTreeMap::new();
                    for (realization_idx, rspace) in domain.realizations.iter().enumerate() {
                        let (proj_template, proj_space, proj_infeasible) = rspace
                            .projected_space(device_spec, &region_options, coupled_routes)?;
                        if let Some(detail) = proj_infeasible {
                            first_limit_violation.get_or_insert_with(|| detail.clone());
                        }
                        if proj_space.is_empty() {
                            continue;
                        }
                        let composed = rspace.realization.as_composed();
                        let mut work_space = proj_space.clone();
                        let mut lowering_cache: Option<LoweringPlanCache> = None;

                        let verify_or_cached = |coord: &ChoiceCoord,
                                                span_mut: &mut VerifiedSpan,
                                                cache_slot: &mut Option<LoweringPlanCache>|
                         -> Result<
                            Result<(RegionAlternative, SharedRegionRealization), LaunchRealizationError>,
                            CombineFrontierError,
                        > {
                            let key = (realization_idx, coord.clone());
                            if let Some(hit) = span_mut.verified_coords.get(&key) {
                                return Ok(Ok(hit.clone()));
                            }
                            let mut ra = proj_template.materialize_coord(coord);
                            ra.exchange = exchange
                                .cloned()
                                .or_else(|| coupled_routes.map(|r| r[0].clone()));
                            verify_region_alternative_coverage(&rspace.summary, &ra).map_err(
                                |err| CombineFrontierError::InvariantViolation {
                                    detail: err.to_string(),
                                },
                            )?;
                            let cache = cache_slot.get_or_insert_with(LoweringPlanCache::default);
                            match verify_region_alternative_for_search(
                                &composed.program,
                                ra,
                                Some(&composed.stmt_origin_map),
                                Some(&composed.val_equiv),
                                device_spec,
                                &region_options,
                                cache,
                            ) {
                                Ok(pair) => {
                                    span_mut.verified_coords.insert(key, pair.clone());
                                    Ok(Ok(pair))
                                }
                                Err(e) => Ok(Err(e)),
                            }
                        };

                        loop {
                            match session.project_boundary_front(
                                &work_space,
                                &span_mut.realization_evidence[realization_idx],
                                &occ_bindings,
                                pricer,
                                visibility_hash,
                                ProjectionQueryMode::Standard,
                                true,
                                None,
                            ) {
                                BoundaryFrontOutcome::Infeasible(reasons) => {
                                    if let Some(r) = reasons.into_iter().next() {
                                        first_limit_violation.get_or_insert(r);
                                    }
                                    break;
                                }
                                BoundaryFrontOutcome::Witnesses(witnesses) => {
                                    let mut any_excluded = false;
                                    let mut ready = Vec::with_capacity(witnesses.len());
                                    for pw in witnesses {
                                        let (mut ra, verified) = match verify_or_cached(
                                            &pw.coord,
                                            span_mut,
                                            &mut lowering_cache,
                                        )? {
                                            Ok(pair) => pair,
                                            Err(LaunchRealizationError::Infeasible(detail)) => {
                                                first_limit_violation.get_or_insert(detail.clone());
                                                record_coupled_coord_refusal(
                                                    proj_template,
                                                    &pw.coord,
                                                    detail,
                                                    &env,
                                                    &mut span_mut.realization_evidence
                                                        [realization_idx],
                                                );
                                                work_space.exclude_tuple(&pw.coord);
                                                any_excluded = true;
                                                continue;
                                            }
                                            Err(LaunchRealizationError::Invariant(detail)) => {
                                                return Err(
                                                    CombineFrontierError::InvariantViolation {
                                                        detail: CoverageViolation::RealizationInvariant {
                                                            detail,
                                                        }
                                                        .to_string(),
                                                    },
                                                );
                                            }
                                        };
                                        let charges = assemble_group_charges(
                                            proj_template,
                                            &pw.coord,
                                            realization_idx,
                                            &span_mut.exact_loaded_charges,
                                            &span_mut.group_loaded_charges,
                                        )
                                        .expect("formed witness must have loaded group charges");
                                        let reports = match reconcile_launches(
                                            &mut ra.launch_units,
                                            &charges,
                                        ) {
                                            Ok(r) => r,
                                            Err(detail) => {
                                                first_limit_violation.get_or_insert(detail.clone());
                                                record_coupled_coord_refusal(
                                                    proj_template,
                                                    &pw.coord,
                                                    detail,
                                                    &env,
                                                    &mut span_mut.realization_evidence
                                                        [realization_idx],
                                                );
                                                work_space.exclude_tuple(&pw.coord);
                                                any_excluded = true;
                                                continue;
                                            }
                                        };
                                        let witness = RegionWitness {
                                            realization: rspace.realization.clone(),
                                            template: Arc::clone(proj_template),
                                            coord: pw.coord,
                                            verified,
                                            exchange: ra.exchange.clone(),
                                            loaded: Some(reports),
                                            comparison_digest: None,
                                        };
                                        ready.push((ra, witness));
                                    }
                                    if any_excluded {
                                        continue;
                                    }
                                    for (ra, witness) in ready {
                                        legal = true;
                                        admit(RegionOffer::Single(ra.into_price(), witness));
                                    }
                                    break;
                                }
                                BoundaryFrontOutcome::NeedsFormation {
                                    formed_witnesses,
                                    requests,
                                    ..
                                } => {
                                    let mut any_excluded = false;
                                    let mut ready_formed = Vec::with_capacity(formed_witnesses.len());
                                    for fw in formed_witnesses {
                                        let (mut ra, verified) = match verify_or_cached(
                                            &fw.coord,
                                            span_mut,
                                            &mut lowering_cache,
                                        )? {
                                            Ok(pair) => pair,
                                            Err(LaunchRealizationError::Infeasible(detail)) => {
                                                first_limit_violation.get_or_insert(detail.clone());
                                                record_coupled_coord_refusal(
                                                    proj_template,
                                                    &fw.coord,
                                                    detail,
                                                    &env,
                                                    &mut span_mut.realization_evidence
                                                        [realization_idx],
                                                );
                                                work_space.exclude_tuple(&fw.coord);
                                                any_excluded = true;
                                                continue;
                                            }
                                            Err(LaunchRealizationError::Invariant(detail)) => {
                                                return Err(
                                                    CombineFrontierError::InvariantViolation {
                                                        detail: CoverageViolation::RealizationInvariant {
                                                            detail,
                                                        }
                                                        .to_string(),
                                                    },
                                                );
                                            }
                                        };
                                        let charges = assemble_group_charges(
                                            proj_template,
                                            &fw.coord,
                                            realization_idx,
                                            &span_mut.exact_loaded_charges,
                                            &span_mut.group_loaded_charges,
                                        )
                                        .expect("formed witness must have loaded group charges");
                                        let reports = match reconcile_launches(
                                            &mut ra.launch_units,
                                            &charges,
                                        ) {
                                            Ok(r) => r,
                                            Err(detail) => {
                                                first_limit_violation.get_or_insert(detail.clone());
                                                record_coupled_coord_refusal(
                                                    proj_template,
                                                    &fw.coord,
                                                    detail,
                                                    &env,
                                                    &mut span_mut.realization_evidence
                                                        [realization_idx],
                                                );
                                                work_space.exclude_tuple(&fw.coord);
                                                any_excluded = true;
                                                continue;
                                            }
                                        };
                                        let witness = RegionWitness {
                                            realization: rspace.realization.clone(),
                                            template: Arc::clone(proj_template),
                                            coord: fw.coord,
                                            verified,
                                            exchange: ra.exchange.clone(),
                                            loaded: Some(reports),
                                            comparison_digest: None,
                                        };
                                        ready_formed.push((ra, witness));
                                    }
                                    let mut ready_reqs = Vec::with_capacity(requests.len());
                                    for req in requests {
                                        let (ra, verified) = match verify_or_cached(
                                            &req.seed_coord,
                                            span_mut,
                                            &mut lowering_cache,
                                        )? {
                                            Ok(pair) => pair,
                                            Err(LaunchRealizationError::Infeasible(detail)) => {
                                                first_limit_violation.get_or_insert(detail.clone());
                                                record_coupled_coord_refusal(
                                                    proj_template,
                                                    &req.seed_coord,
                                                    detail,
                                                    &env,
                                                    &mut span_mut.realization_evidence
                                                        [realization_idx],
                                                );
                                                work_space.exclude_tuple(&req.seed_coord);
                                                any_excluded = true;
                                                continue;
                                            }
                                            Err(LaunchRealizationError::Invariant(detail)) => {
                                                return Err(
                                                    CombineFrontierError::InvariantViolation {
                                                        detail: CoverageViolation::RealizationInvariant {
                                                            detail,
                                                        }
                                                        .to_string(),
                                                    },
                                                );
                                            }
                                        };
                                        let witness = RegionWitness {
                                            realization: rspace.realization.clone(),
                                            template: Arc::clone(proj_template),
                                            coord: req.seed_coord.clone(),
                                            verified,
                                            exchange: ra.exchange.clone(),
                                            loaded: None,
                                            comparison_digest: None,
                                        };
                                        ready_reqs.push((req.seed_coord, ra, witness));
                                    }
                                    if any_excluded {
                                        continue;
                                    }
                                    for (ra, witness) in ready_formed {
                                        legal = true;
                                        admit(RegionOffer::Single(ra.into_price(), witness));
                                    }
                                    for (coord, ra, witness) in ready_reqs {
                                        let ord = span_mut.intern_ordinal(
                                            realization_idx,
                                            coord,
                                            ra.clone(),
                                            witness,
                                        );
                                        round_pending.entry(ord).or_insert(ra);
                                    }
                                    break;
                                }
                            }
                        }
                    }

                    for (ord, ra) in round_pending {
                        pending.push(ord);
                        admit(RegionOffer::Pending {
                            alternatives: ord..ord + 1,
                            source: DeferredPrice::Single(ra.into_price()),
                        });
                        legal = true;
                    }
                } else {
                    // Non-deferred `Optimize`: offline pricing (`loaded == None`),
                    // `ReportSource::Lookup`, `comparison`, or `coupled_routes`.
                    let mut lookup_cache: HashMap<
                        (usize, ChoiceCoord),
                        Option<Result<Arc<[seismic_schedule::planner::FormedKernelResources]>, String>>,
                    > = HashMap::new();
                    let mut unformed_ords: BTreeMap<usize, ()> = BTreeMap::new();

                    for (realization_idx, rspace) in domain.realizations.iter().enumerate() {
                        let (proj_template, proj_space, proj_infeasible) = rspace
                            .projected_space(device_spec, &region_options, coupled_routes)?;
                        if let Some(detail) = proj_infeasible {
                            first_limit_violation.get_or_insert_with(|| detail.clone());
                        }
                        if proj_space.is_empty() {
                            continue;
                        }
                        let composed = rspace.realization.as_composed();
                        let mut work_space = proj_space.clone();
                        let mut local_evidence = EvidenceStore::new();
                        let mut lowering_cache = LoweringPlanCache::default();
                        let mut verified_cache: HashMap<
                            ChoiceCoord,
                            (RegionAlternative, SharedRegionRealization),
                        > = HashMap::new();

                        loop {
                            let ws = match session.project_boundary_front(
                                &work_space,
                                &local_evidence,
                                &occ_bindings,
                                pricer,
                                visibility_hash,
                                ProjectionQueryMode::Standard,
                                false,
                                None,
                            ) {
                                BoundaryFrontOutcome::Infeasible(reasons) => {
                                    if let Some(r) = reasons.into_iter().next() {
                                        first_limit_violation.get_or_insert(r);
                                    }
                                    break;
                                }
                                BoundaryFrontOutcome::Witnesses(ws) => ws,
                                BoundaryFrontOutcome::NeedsFormation { .. } => {
                                    unreachable!("reconcile=false cannot return NeedsFormation")
                                }
                            };
                            let mut coords: Vec<ChoiceCoord> =
                                ws.iter().map(|w| w.coord.clone()).collect();
                            if purpose.comparison.is_some() {
                                if let Some(first_w) = ws.first() {
                                    let incumbent = proj_template
                                        .bound_execution_key(&first_w.coord, &occ_bindings);
                                    let mut challenger_space = work_space.clone();
                                    challenger_space.exclude_tuple(&first_w.coord);
                                    if let BoundaryFrontOutcome::Witnesses(cws) =
                                        session.project_boundary_front(
                                            &challenger_space,
                                            &local_evidence,
                                            &occ_bindings,
                                            pricer,
                                            visibility_hash,
                                            ProjectionQueryMode::Challenger {
                                                incumbent,
                                                incumbent_group_key: None,
                                            },
                                            false,
                                            None,
                                        )
                                    {
                                        for cw in cws {
                                            if !coords.contains(&cw.coord) {
                                                coords.push(cw.coord);
                                            }
                                        }
                                    }
                                }
                            }

                            let mut changed = false;
                            let mut ready = Vec::with_capacity(coords.len());
                            for coord in coords {
                                let (ra, verified) = if let Some(hit) = verified_cache.get(&coord) {
                                    hit.clone()
                                } else {
                                    let mut ra = proj_template.materialize_coord(&coord);
                                    ra.exchange = exchange
                                        .cloned()
                                        .or_else(|| coupled_routes.map(|r| r[0].clone()));
                                    verify_region_alternative_coverage(&rspace.summary, &ra)
                                        .map_err(|err| CombineFrontierError::InvariantViolation {
                                            detail: err.to_string(),
                                        })?;
                                    match verify_region_alternative_for_search(
                                        &composed.program,
                                        ra,
                                        Some(&composed.stmt_origin_map),
                                        Some(&composed.val_equiv),
                                        device_spec,
                                        &region_options,
                                        &mut lowering_cache,
                                    ) {
                                        Ok(pair) => {
                                            verified_cache.insert(coord.clone(), pair.clone());
                                            pair
                                        }
                                        Err(LaunchRealizationError::Infeasible(detail)) => {
                                            first_limit_violation.get_or_insert(detail);
                                            work_space.exclude_tuple(&coord);
                                            changed = true;
                                            continue;
                                        }
                                        Err(LaunchRealizationError::Invariant(detail)) => {
                                            return Err(CombineFrontierError::InvariantViolation {
                                                detail: CoverageViolation::RealizationInvariant {
                                                    detail,
                                                }
                                                .to_string(),
                                            });
                                        }
                                    }
                                };

                                if let Some(routes) = coupled_routes {
                                    for route in routes {
                                        let mut route_ra = ra.clone();
                                        route_ra.exchange = Some(route.clone());
                                        verify_region_alternative_coverage(
                                            &rspace.summary,
                                            &route_ra,
                                        )
                                        .map_err(|err| {
                                            CombineFrontierError::InvariantViolation {
                                                detail: err.to_string(),
                                            }
                                        })?;
                                        let witness = RegionWitness {
                                            realization: rspace.realization.clone(),
                                            template: Arc::clone(proj_template),
                                            coord: coord.clone(),
                                            verified: verified.clone(),
                                            exchange: Some(route.clone()),
                                            loaded: None,
                                            comparison_digest: purpose.comparison.map(|_| {
                                                realization_proposal_digest(composed, &route_ra)
                                            }),
                                        };
                                        if !disallowed.is_empty()
                                            && disallowed.contains(&witness.canonical_key())
                                        {
                                            first_limit_violation.get_or_insert_with(|| {
                                                "driver rejected this selected realization".into()
                                            });
                                            continue;
                                        }
                                        ready.push((coord.clone(), route_ra, witness, false));
                                    }
                                    continue;
                                }

                                let mut ra = ra;
                                let mut witness = RegionWitness {
                                    realization: rspace.realization.clone(),
                                    template: Arc::clone(proj_template),
                                    coord: coord.clone(),
                                    verified,
                                    exchange: ra.exchange.clone(),
                                    loaded: None,
                                    comparison_digest: purpose.comparison.map(|_| {
                                        realization_proposal_digest(composed, &ra)
                                    }),
                                };
                                if !disallowed.is_empty()
                                    && disallowed.contains(&witness.canonical_key())
                                {
                                    first_limit_violation.get_or_insert_with(|| {
                                        "driver rejected this selected realization".into()
                                    });
                                    work_space.exclude_tuple(&coord);
                                    changed = true;
                                    continue;
                                }

                                let mut is_unformed = false;
                                if let Some(lookup) = purpose.loaded {
                                    let lkey = (realization_idx, coord.clone());
                                    let looked = lookup_cache
                                        .entry(lkey)
                                        .or_insert_with(|| {
                                            lookup
                                                .get(node_indices, composed, &region_options, &ra)
                                                .map(|res| {
                                                    res.map(Arc::clone)
                                                        .map_err(|e| e.to_string())
                                                })
                                        })
                                        .clone();
                                    match looked {
                                        None => {
                                            is_unformed = true;
                                        }
                                        Some(Err(reason)) => {
                                            first_limit_violation.get_or_insert(reason.clone());
                                            record_driver_refusal(
                                                proj_template,
                                                &coord,
                                                reason,
                                                &env,
                                                &mut local_evidence,
                                            );
                                            work_space.exclude_tuple(&coord);
                                            changed = true;
                                            continue;
                                        }
                                        Some(Ok(charges)) => {
                                            match reconcile_launches(&mut ra.launch_units, &charges)
                                            {
                                                Ok(reports) => {
                                                    let sliced = slice_group_charges(
                                                        proj_template,
                                                        &coord,
                                                        &reports,
                                                    );
                                                    let mut newly_settled = false;
                                                    for (cf, dom, grp_charges) in sliced {
                                                        if !grp_charges.is_empty() {
                                                            let scope = env.scope_for(cf, dom);
                                                            if local_evidence.record_driver(
                                                                scope,
                                                                DriverObservation::formed_multi(
                                                                    grp_charges,
                                                                ),
                                                            ) {
                                                                newly_settled = true;
                                                            }
                                                        }
                                                    }
                                                    witness.loaded = Some(reports);
                                                    if newly_settled {
                                                        changed = true;
                                                    }
                                                }
                                                Err(detail) => {
                                                    first_limit_violation
                                                        .get_or_insert(detail.clone());
                                                    record_coupled_coord_refusal(
                                                        proj_template,
                                                        &coord,
                                                        detail,
                                                        &env,
                                                        &mut local_evidence,
                                                    );
                                                    work_space.exclude_tuple(&coord);
                                                    changed = true;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                ready.push((coord, ra, witness, is_unformed));
                            }
                            if changed {
                                continue;
                            }
                            for (coord, ra, witness, is_unformed) in ready {
                                if is_unformed {
                                    if let Some(span_mut) = span.as_deref_mut() {
                                        let ord = span_mut.intern_ordinal(
                                            realization_idx,
                                            coord,
                                            ra.clone(),
                                            witness.clone(),
                                        );
                                        unformed_ords.insert(ord, ());
                                    }
                                }
                                legal = true;
                                admit(RegionOffer::Single(ra.into_price(), witness));
                            }
                            break;
                        }
                    }
                    for ord in unformed_ords.into_keys() {
                        pending.push(ord);
                    }
                }
            }
            SearchObjective::Experiment => unreachable!("handled above"),
        }

        finish(domain.cuts.clone(), pending, span, legal, first_limit_violation)
    };

    let config = GlobalSearchConfig {
        objective: purpose.objective,
        request: Some((options, history_tokens)),
        scan_visits: Some(scan_visits),
        predecessors,
        joint_coupling: coupled.map(|(_, coupling)| coupling),
        ..Default::default()
    };
    let propose = |ctx: &RegionCandidateContext<'_>, admit: &mut dyn FnMut(RegionOffer<RegionWitness>)| {
        let node_indices: Vec<usize> = ctx.node_positions.iter()
            .map(|&p| ctx.nodes[p].node_idx).collect();
        propose_composed_span(&node_indices, ctx.elided_values, admit)
    };
    let same = |x: &RegionWitness, y: &RegionWitness| {
        let bodies = purpose.comparison.expect("paired search");
        let left = x.comparison_digest.expect("comparison digest");
        let right = y.comparison_digest.expect("comparison digest");
        if let Some((l, r)) = bodies.get(&left).zip(bodies.get(&right)) {
            return same_formed_execution(&l.kernel, &r.kernel);
        }
        left == right
            && x.realization.same_structure(&y.realization)
            && same_unformed_realization(&x.verified.materialize(), &y.verified.materialize())
    };
    let same_coupled = |x: &RegionWitness, y: &RegionWitness| x.same_canonical_execution(y);
    let same_fn: Option<&dyn Fn(&RegionWitness, &RegionWitness) -> bool> =
        if purpose.comparison.is_some() {
            Some(&same as &dyn Fn(&RegionWitness, &RegionWitness) -> bool)
        } else if coupled.is_some() {
            Some(&same_coupled as &dyn Fn(&RegionWitness, &RegionWitness) -> bool)
        } else {
            None
        };
    let (search_result, winning, challenger) = match match target {
        PlanningTarget::Calibrated(physics) => {
            let resources = resources.as_ref().expect("calibrated target builds ResourceGraph");
            search_partition_stream(
                dag_nodes,
                physics,
                resources,
                &config,
                propose,
                same_fn,
            )
        }
        PlanningTarget::Unpriced(spec) => {
            seismic_schedule::planning::partition::inspect_legal_partition_stream(
                dag_nodes,
                spec,
                &config,
                propose,
            )
            .map(|progress| match progress {
                SearchProgress::Complete((result, winning)) => {
                    SearchProgress::Complete((result, winning, None))
                }
                SearchProgress::FormationRequired(decision) => {
                    SearchProgress::FormationRequired(decision)
                }
            })
        }
    }? {
        SearchProgress::Complete(result) => result,
        SearchProgress::FormationRequired(decision) => return Ok(SearchProgress::FormationRequired(decision)),
    };
    if coupled.is_some() {
        let proof = search_result.joint_proof.as_ref().expect(
            "invariant violation: coupled collective search must attach JointFactoredProof",
        );
        assert!(
            proof.verify_all_certificates(),
            "invariant violation: coupled collective search emitted an unverified RayCoverCertificate"
        );
        assert!(
            !winning.is_empty() || dag_nodes.is_empty(),
            "invariant violation: coupled collective search must return winning realizations"
        );
    }
    Ok(SearchProgress::Complete(Selection {
        witness_keys: if purpose.denied.is_some() {
            winning.iter().map(RegionWitness::canonical_key).collect()
        } else {
            Vec::new()
        },
        search_result,
        winning_realizations: winning
            .into_iter()
            .map(|w| SelectedRegionRealization {
                realization: w.realization,
                verified: w.verified.materialize(),
            })
            .collect(),
        challenger: challenger.map(|other| Box::new(Challenger {
            plan: other.plan,
            dag: other.dag,
            cost: other.cost,
            regions: other.regions.into_iter()
                .map(|(execution, w)| {
                    (
                        execution,
                        SelectedRegionRealization {
                            realization: w.realization,
                            verified: w.verified.materialize(),
                        },
                    )
                })
                .collect(),
        })),
    }))
}

fn format_sym_extent(expr: &SymExpr, program: &Computation) -> String {
    match expr {
        SymExpr::Const(c) => c.to_string(),
        SymExpr::Param(_) => "sym_dim".to_owned(),
        SymExpr::Extent { tensor, axis } => {
            if let Some(view_ext) = program.views.iter().find_map(|vd| match vd {
                ViewDecl::Physical { id, view, .. } if *id == *tensor => {
                    view.extents.get(*axis as usize)
                }
                _ => None,
            }) {
                if !matches!(view_ext, SymExpr::Extent { .. }) {
                    return format_sym_extent(view_ext, program);
                }
            }
            "sym_dim".to_owned()
        }
        other => format!("{:?}", seismic_schedule::planning::region_compose::canonical_extent(other)),
    }
}

fn format_iter_end(dom: &IterationDomain, program: &Computation) -> Option<String> {
    match dom {
        IterationDomain::Range { end, .. } => Some(format_sym_extent(end, program)),
        _ => None,
    }
}

fn count_block_ops(block: &ComputationBlock, contracts: &mut u32, reduces: &mut u32, seq_loops: &mut u32) {
    for (_, st) in &block.stmts {
        match st {
            Statement::Contract(c) => {
                *contracts = contracts.saturating_add(1);
                if let Some(ep) = &c.epilogue {
                    count_block_ops(&ep.body, contracts, reduces, seq_loops);
                }
            }
            Statement::Reduce { element_body, .. } => {
                *reduces = reduces.saturating_add(1);
                count_block_ops(element_body, contracts, reduces, seq_loops);
            }
            Statement::SeqFor { body, .. } => {
                *seq_loops = seq_loops.saturating_add(1);
                count_block_ops(body, contracts, reduces, seq_loops);
            }
            Statement::ParFor { body, .. } | Statement::ReduceByIndex { body, .. } => {
                count_block_ops(body, contracts, reduces, seq_loops);
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                count_block_ops(then_block, contracts, reduces, seq_loops);
                count_block_ops(else_block, contracts, reduces, seq_loops);
            }
            _ => {}
        }
    }
}

/// Project operation and known storage estimates from the lifted program.
/// An estimate cannot certify admission for a physical launch.
fn derive_domain_and_resources_from_lifted(
    program: &Computation,
) -> (ParallelDomainSummary, EntryResourceEstimate) {
    let mut row_extent: Option<String> = None;
    let mut col_extent: Option<String> = None;
    let mut has_row_parallel = false;

    for (_, st) in &program.body.stmts {
        match st {
            Statement::ParFor { axes, body, .. } if !axes.is_empty() => {
                has_row_parallel = true;
                if row_extent.is_none() {
                    row_extent = format_iter_end(&axes[0], program);
                }
                if col_extent.is_none() {
                    if axes.len() >= 2 {
                        col_extent = format_iter_end(&axes[1], program);
                    } else {
                        for (_, inner) in &body.stmts {
                            if let Statement::ParFor {
                                axes: inner_axes, ..
                            } = inner
                            {
                                if let Some(first_inner) = inner_axes.first() {
                                    col_extent = format_iter_end(first_inner, program);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            Statement::Contract(spec) => {
                has_row_parallel = true;
                if row_extent.is_none() {
                    if let Some(m_ax) = spec.m_axes.first() {
                        row_extent = Some(format_sym_extent(&m_ax.extent, program));
                    }
                }
                if col_extent.is_none() {
                    if let Some(n_ax) = spec.n_axes.first() {
                        col_extent = Some(format_sym_extent(&n_ax.extent, program));
                    }
                }
            }
            _ => {}
        }
    }

    // Metadata records only established bytes when scratch is unresolved.
    // Composition requires a concrete scratch footprint before elision.
    let known_scratch = entry_scratch_bytes(program);
    let mut contracts = 0u32;
    let mut reduces = 0u32;
    let mut seq_loops = 0u32;
    count_block_ops(&program.body, &mut contracts, &mut reduces, &mut seq_loops);

    // Per-entry SMEM + register footprint derived from lifted IR ops:
    // - Up to 2 concurrent tile staging footprints (2 KB/contract) + reduction scratch (256 B/reduce).
    // - Base 8 regs (loop indices/ptrs) + 16/contract (capped at 2 live) + 6/reduce + 4/seq_loop.
    let smem_bytes = known_scratch.unwrap_or_default()
        .saturating_add(u64::from(contracts.min(2)).saturating_mul(2048))
        .saturating_add(u64::from(reduces.min(2)).saturating_mul(256));
    let regs_per_thread = 8u32
        .saturating_add(contracts.min(2).saturating_mul(16))
        .saturating_add(reduces.min(2).saturating_mul(6))
        .saturating_add(seq_loops.min(2).saturating_mul(4))
        .min(128);

    (
        ParallelDomainSummary {
            row_extent,
            col_extent,
            row_owned_cta: has_row_parallel,
        },
        EntryResourceEstimate {
            smem_bytes,
            regs_per_thread,
        },
    )
}

/// Per-entry-instance `known_dims` preserved across a composed multi-entry
/// region without cross-entry leakage.
///
/// Keyed by canonical local instance index `0..N` inside the composed region
/// and hashed directly into `ExecutableManifest::compile_equiv_digest`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ScopedRegionKnownDims {
    pub per_entry: Vec<(usize, BTreeMap<String, u32>)>,
}

impl ScopedRegionKnownDims {
    /// Collect each entry's own `known_dims` (including explicit `0`, e.g. `"S": 0`
    /// for full-RoPE models) strictly scoped to its local instance index
    /// `0..node_indices.len()`.
    pub fn from_region_entries<S>(
        entries: &[RegionEntrySourceSpec<S>],
        node_indices: &[usize],
    ) -> Self {
        let mut per_entry = Vec::new();
        for (local_idx, &node_idx) in node_indices.iter().enumerate() {
            let scoped: BTreeMap<String, u32> = entries[node_idx]
                .bindings
                .known_dims
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect();
            if !scoped.is_empty() {
                per_entry.push((local_idx, scoped));
            }
        }
        Self { per_entry }
    }

    pub fn is_empty(&self) -> bool {
        self.per_entry.is_empty()
    }

    /// Look up a known dimension strictly for entry instance `local_idx`
    /// (never leaking facts from any neighboring entry instance).
    pub fn known_dim_for_entry(&self, local_idx: usize, dim_name: &str) -> Option<u32> {
        self.per_entry
            .iter()
            .find(|(idx, _)| *idx == local_idx)
            .and_then(|(_, dims)| dims.get(dim_name).copied())
    }
}

/// Resolve the same shape facts before candidate pricing and when emitting
/// the winner. Scalar options are scoped only when the whole DAG is one entry.
/// A singleton cut of a larger DAG may only use that entry's own bindings.
fn scoped_region_options<'a>(
    options: &ScheduleProgramOptions,
    node_count: usize,
    node_indices: &[usize],
    bindings_for: impl Fn(usize) -> &'a StagedBindings,
) -> ScheduleProgramOptions {
    let mut scoped = options.clone();
    if node_count != 1 || node_indices.len() != 1 {
        scoped.known_head_dim_w = None;
        scoped.known_group_heads_g = None;
    }
    if let &[idx] = node_indices {
        let dims = &bindings_for(idx).known_dims;
        scoped.known_head_dim_w = dims.get("W").copied().filter(|&v| v > 0)
            .or(scoped.known_head_dim_w);
        scoped.known_group_heads_g = dims.get("G").copied().filter(|&v| v > 0)
            .or(scoped.known_group_heads_g);
    }
    scoped
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_schedule::planner::CandidateEligibility;
    use seismic_schedule::planning::providers::ordered_protocol::ProtocolExecutionMode;
    use seismic_schedule::planning::providers::ExecutionPhaseSpec;
    use seismic_schedule::scratch::{
        DerivedFenceScope, LocalTempAllocation, LocalTempRequest, ParticipantKind,
        ValueReplicationScope,
    };

    fn dummy_entry(w: Option<u32>, g: Option<u32>) -> RegionEntrySourceSpec {
        let mut bindings = StagedBindings::default();
        if let Some(wv) = w {
            bindings.known_dims.insert("W".into(), wv);
        }
        if let Some(gv) = g {
            bindings.known_dims.insert("G".into(), gv);
        }
        RegionEntrySourceSpec {
            source: "",
            entry_name: "dummy".into(),
            bindings,
            precision: PrecisionContract::default_fidelity_margin(),
            port_wires: vec![],
            barrier_flags: OpBarrierFlags::default(),
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }
    }

    #[test]
    fn checked_launch_replay_preserves_the_admitted_exchange_opening() {
        use seismic_lang::program::{CollectiveOp, RankId, ReduceOp};
        use seismic_measure::links::{LinkCalibrationSource, ResolvedGroupLinkCurve};
        use seismic_schedule::planning::collective::{
            CollectiveBackend, CollectiveTarget, CollectiveTransport, LinkCurve, TransportCurve,
        };
        use seismic_topology::{BackendName, PhysicalIdentity};

        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let open = || {
            let members = [1, 2].map(|tag| Identity {
                physical: PhysicalIdentity::Uuid([tag; 16]),
                backend: BackendName::Cuda,
                driver: "test".into(),
            });
            let link = TransportCurve {
                mechanism: CollectiveTransport::DirectP2p,
                latency_us: 1.0,
                bandwidth_gb_s: 10.0,
                deterministic_order: true,
            };
            let group = CollectiveTarget::new(
                members.into(),
                CollectiveBackend::Cuda {
                    transport: link.mechanism, staged_capacity: 0, lossy_wire: false,
                },
                ResolvedGroupLinkCurve {
                    curve: LinkCurve::from_transports(vec![link], 2),
                    source: LinkCalibrationSource::MeasuredAuthorizedPairs,
                    shared_contention_domains: Vec::new(),
                },
            ).unwrap();
            let route = group.alternatives(
                CollectiveOp::AllReduce(ReduceOp::Sum), &[RankId(0), RankId(1)], 8, true,
            ).unwrap().select_for_group([42; 32], |_| Ok(())).unwrap();
            BTreeMap::from([(0, route)])
        };
        let mut producer = dummy_entry(None, None);
        producer.entry_name = "partial".into();
        producer.source = "fn partial(d: i32, dst: &mut [2] f32) {
            dst[0] = 7.0;
            let unused = 42 / d;
            dst[1] = 9.0;
        }";
        producer.precision = PrecisionContract::Exact;
        producer.barrier_flags.has_collective = true;
        let mut replay = FormationReplay::default();
        let mut form = |placed: &BTreeMap<usize, CollectiveRealization>| {
            plan_for_regime(
                SearchPurpose { replay: Some(&mut replay), ..Default::default() },
                std::slice::from_ref(&producer), RowRegime::General, 1, &device,
                &PrecisionContract::Exact, Some(CollectivePlacement::Opened(placed)),
                &BTreeMap::new(), None,
            )
        };
        let placed = open();
        for _ in 0..2 {
            let (_, _, plan) = form(&placed).unwrap();
            let selection = plan.selection.complete();
            let selected = selection.search_result.winning_execution(0);
            assert_eq!(selected.exchange.as_ref(), placed.get(&0));
            let verified = &selection.winning_realizations[0];
            assert!(verified.lowered.origins.has_checks());
            assert_eq!(verified.launches.len(), 1);
        }
        // Same members, payload and algorithm, but a different rendezvous.
        let error = form(&open()).err().expect("reused a foreign exchange");
        assert!(error.to_string().contains("exchange changed during formation"), "{error}");
    }

    // The flat reference retains every pair of launch graphs. Exactly
    // four Z positions recover the original S=1..4 exhaustive domain
    // without restricting the productive split family on real devices.
    fn four_partition_device() -> DeviceSpec {
        let (id, caps, mut limits, dialect, hierarchy) =
            crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6))).into_parts();
        limits.max_grid_dim[2] = 4;
        DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap()
    }

    #[test]
    fn independent_projection_products_keep_check_and_publication_order() {
        let source = r#"
fn project_checked_pair(x: &[1, 128] f32, a: &[32, 128] f32, b: &[64, 128] f32,
                        d: i32, y: &mut [1, 32] f32, z: &mut [1, 64] f32) {
    let unused = 42 / d;
    par for (m, n) in (0..1, 0..32) {
        let s: f32 = contract for k in 0..128 { (x[m, k], a[n, k]) };
        y[m, n] = s;
    }
    publish(y);
    par for (i, j) in (0..1, 0..64) {
        let t: f32 = contract for k in 0..128 { (x[i, k], b[j, k]) };
        z[i, j] = t;
    }
}
"#;
        let device = four_partition_device();
        let precision = PrecisionContract::default_fidelity_margin();
        let bindings = StagedBindings::default();
        let options = RowRegime::Decode.entry_options(&device, &bindings, &precision).unwrap();
        let request = EntryRequest::new(source, "project_checked_pair", &bindings, &precision, &device, &options);
        let mut replay = FormationReplay::default();
        let flat = request.plan(SearchPurpose { replay: Some(&mut replay), ..Default::default() }).unwrap();
        let composed = request.span(&flat.sources).unwrap().composed;
        let pg = build_plan_graph_from_composed_for_device_spec(
            &composed, &device, Some(1), Some(&options), None, None,
        ).unwrap();
        let summary = DemandedCoverageSummary::from_plan_graph(&pg, &composed.program);
        let choices: Vec<_> = replay.spans.values().next().unwrap().iter().collect();
        assert!(choices.len() >= 2, "checked pair must yield multiple legal alternatives");
        let prepared = prepare_bound_plan_graph_families(
            &pg,
            &composed.program,
            false,
            &device,
            options.admit_quantized_act_i8,
            None,
            None,
            None,
        )
        .unwrap();
        let raw_template = SpanTemplate::from_prepared_families(&prepared, None);
        let (proj_template, proj_space, _) = project_prepared_families_lowering(
            prepared,
            &raw_template,
            &composed,
            &summary,
            &device,
            &options,
            None,
            None,
        )
        .expect("a checked verdict and local release stay in order across independent projections");
        let QualifyOutcome::Qualified(qualified) =
            seismic_solve::SpanSolver::qualify_span(&proj_space, &EvidenceStore::new(), None)
        else {
            panic!("checked pair must qualify cleanly");
        };
        assert!(!qualified.is_empty());
        let first = choices.first().unwrap();
        let joint = choices.last().unwrap();
        assert!(first.verified.has_checks());
        assert_ne!(first.coord, joint.coord);
        let (_, verified_joint) = verify_region_alternative_for_search(
            &composed.program,
            proj_template.materialize_coord(&joint.coord),
            Some(&composed.stmt_origin_map),
            Some(&composed.val_equiv),
            &device,
            &options,
            &mut LoweringPlanCache::default(),
        )
        .expect("joint checked pair coordinate must verify independently");
        let materialized = verified_joint.materialize();
        let reference = joint.verified.materialize();
        assert_eq!(materialized.lowered.program, reference.lowered.program);
        assert_eq!(materialized.launches, reference.launches);
    }

    #[test]
    fn independent_projection_products_match_ordered_replay() {
        let source = r#"
fn project_pair(x: &[1, 128] f32, a: &[32, 128] f32, b: &[64, 128] f32,
                y: &mut [1, 32] f32, z: &mut [1, 64] f32) {
    par for (m, n) in (0..1, 0..32) {
        let s: f32 = contract for k in 0..128 { (x[m, k], a[n, k]) };
        y[m, n] = s;
    }
    par for (i, j) in (0..1, 0..64) {
        let t: f32 = contract for k in 0..128 { (x[i, k], b[j, k]) };
        z[i, j] = t;
    }
}
"#;
        let device = four_partition_device();
        let precision = PrecisionContract::default_fidelity_margin();
        let bindings = StagedBindings::default();
        let options = RowRegime::Decode.entry_options(&device, &bindings, &precision).unwrap();
        let request = EntryRequest::new(source, "project_pair", &bindings, &precision, &device, &options);
        let mut replay = FormationReplay::default();
        let plan = request.plan(SearchPurpose { replay: Some(&mut replay), ..Default::default() }).unwrap();
        let composed = request.span(&plan.sources).unwrap().composed;
        let full = plan.selection;
        let choices: Vec<_> = replay.spans.values().next().unwrap().iter().collect();
        let by_coord: HashMap<_, _> = choices.iter().map(|w| (w.coord.clone(), w)).collect();
        // Denying the entire unsplit domain must expose a split rather
        // than exhaust an experiment. Take denial identities from full
        // replay to exercise ordinal rebasing across the two visits.
        let direct: Vec<_> = choices.iter().filter(|w| w.verified.materialize()
            .lowered.contractions.iter().all(|c| c.split_partial.is_none()))
            .map(|w| w.canonical_key()).collect();
        let probe = |denied: &DeniedSelections| request.plan(SearchPurpose {
            objective: SearchObjective::Experiment, denied: Some(denied),
            ..Default::default()
        }).unwrap().selection;
        let first_probe = probe(&DeniedSelections::new());
        assert!(direct.contains(&first_probe.witness_keys[0]));
        assert!(first_probe.search_result.plan.unresolved.iter().any(|gap| matches!(gap,
            seismic_schedule::planning::partition::SearchGap::Frontier {
                cut: FrontierCut::Provider { detail }, ..
            } if detail.contains("deferred split-K")
        )));
        let span = &first_probe.search_result.plan.regions[0];
        let retry = probe(&DeniedSelections::from([(
            (span.node_indices.clone(), span.elided_values.clone()), direct,
        )]));
        assert!(retry.winning_realizations[0].lowered.contractions.iter()
            .any(|c| c.split_partial.is_some()));
        // Distinct non-seed partition counts. A wrong join can retain the
        // right local graph and still use a neighbour's accumulator stride.
        let joint = choices.iter().find(|w| {
            let v = w.verified.materialize();
            v.lowered.contractions.iter().filter_map(|contract| {
                let id = contract.split_partial?;
                Some(v.lowered.program.tensors.iter().find(|t| t.id == id)?.view.extents[3].clone())
            }).eq([SymExpr::Const(3), SymExpr::Const(4)])
        }).expect("two independent split contractions");
        // A split sibling's mapping is part of the emitted body even when
        // the surrounding proposal and every other member agree.
        let mut altered = joint.restore();
        let key_before = proposal_digest(&altered);
        let mapping = altered.origin_sub_dags.iter_mut().find_map(|member| {
            match &mut member.alternative.payload {
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                    realization, ..
                }) if realization.split.is_some() => Some(Arc::make_mut(&mut realization.mrw_mapping)),
                _ => None,
            }
        }).expect("joint split owns an MRW mapping");
        mapping.tile_m += 1;
        assert_ne!(key_before, proposal_digest(&altered));

        // The cold domain has no executable plan. Its ordinal space must
        // match eager admission exactly, even after a driver rejection.
        let mut cold = FormationReplay::default();
        let stage = request.plan_on(PlanningTarget::Unpriced(&device), SearchPurpose {
            objective: SearchObjective::Optimize,
            replay: Some(&mut cold), loaded: Some(ReportSource::Cold), ..Default::default()
        }).unwrap();
        let SearchProgress::FormationRequired(decision) = stage.selection else {
            panic!("a CUDA search cannot complete without reports")
        };
        let domain = cold.spans.values().next().unwrap();
        assert!(!domain.ordinal_entries.is_empty());
        assert_eq!(domain.pending.len(), domain.ordinal_entries.len());
        assert!(domain.ordinal_entries.len() <= choices.len());
        for entry in &domain.ordinal_entries {
            let flat = &by_coord[&entry.coord];
            assert_eq!(proposal_digest(&entry.witness.restore()), proposal_digest(&flat.restore()));
            assert_eq!(entry.witness.verified.materialize().launches, flat.verified.materialize().launches);
        }
        cold.request(&decision);
        let mut requests = cold.pending();
        let (_, _, first_request) = requests.next().unwrap();
        assert!(requests.next().is_none());
        drop(requests);
        let digest = proposal_digest(&first_request.restore());
        let rejected = RejectedLaunch { entry: "project_pair".into(), launch: 0, detail: "occupancy".into() };
        let lookup = |_: &[usize], _: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
            assert_eq!(proposal_digest(proposal), digest);
            Some(Err(&rejected))
        };
        let next = request.plan_on(PlanningTarget::Unpriced(&device), SearchPurpose {
            objective: SearchObjective::Optimize,
            replay: Some(&mut cold), loaded: Some(ReportSource::Deferred(&lookup)), ..Default::default()
        }).unwrap();
        let SearchProgress::FormationRequired(next) = next.selection else {
            panic!("rejecting a single ordinal cannot remove the rest of the cover")
        };
        cold.request(&next);
        assert_eq!(cold.spans.values().next().unwrap().resolved.len(), 2);

        let pg = build_plan_graph_from_composed_for_device_spec(
            &composed, &device, Some(1), Some(&options), None, None,
        ).unwrap();
        let summary = DemandedCoverageSummary::from_plan_graph(&pg, &composed.program);
        let prepared = prepare_bound_plan_graph_families(
            &pg, &composed.program, false, &device, options.admit_quantized_act_i8, None, None, None,
        ).expect("prepare_bound_plan_graph_families");
        let raw_template = SpanTemplate::from_prepared_families(&prepared, None);
        let (proj_template, proj_space, _) = project_prepared_families_lowering(
            prepared, &raw_template, &composed, &summary, &device, &options, None, None,
        ).expect("project_prepared_families_lowering");
        assert!(
            proj_template.groups.iter().any(|g| {
                g.families.iter().any(|af| matches!(af.family, RealizationFamily::Parametric(_)))
            }),
            "project_pair must preserve parametric split families"
        );
        let (re_ra, re_ver) = verify_region_alternative_for_search(
            &composed.program,
            proj_template.materialize_coord(&joint.coord),
            Some(&composed.stmt_origin_map),
            Some(&composed.val_equiv),
            &device,
            &options,
            &mut LoweringPlanCache::default(),
        ).expect("joint split coordinate must verify cleanly");
        assert_eq!(re_ra.into_price(), joint.restore().into_price());
        let reference = joint.verified.materialize();
        let materialized = re_ver.materialize();
        assert_eq!(materialized.lowered.program, reference.lowered.program);
        assert_eq!(materialized.launches, reference.launches);
        assert!(!proj_space.is_empty());
        let grouped = request.plan(SearchPurpose::default()).unwrap().selection;
        assert_eq!(grouped.search_result.winning_cost, full.search_result.winning_cost);
        assert_eq!(grouped.search_result.plan.unresolved, full.search_result.plan.unresolved);
        assert_eq!(grouped.search_result.stats, full.search_result.stats);
        assert_eq!(grouped.winning_realizations[0].launches, full.winning_realizations[0].launches);

        // Keep a second span live so enumeration has to carry a product's
        // factory through the prefix search and restore it after the visitor.
        let mut pair = request.entry;
        pair.barrier_flags.has_sync_or_event_barrier = true;
        let entries = [pair, RegionEntrySourceSpec {
            source: "fn plus(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 1.0; } }",
            entry_name: "plus".into(),
            ..dummy_entry(None, None)
        }];
        for objective in [SearchObjective::Optimize, SearchObjective::Qualify] {
            let select = |replay| plan_for_regime(
                SearchPurpose { objective, replay, ..Default::default() },
                &entries, RowRegime::Decode, 1, &device, &precision, None, &BTreeMap::new(), None,
            ).unwrap().2.selection.complete();
            let mut replay = FormationReplay::default();
            let exhaustive = select(Some(&mut replay));
            let product = select(None);
            assert_eq!(product.winning_realizations.len(), 2);
            assert_eq!(exhaustive.winning_realizations.len(), 2);
            if objective == SearchObjective::Optimize {
                assert_eq!(product.search_result.winning_cost, exhaustive.search_result.winning_cost);
                assert_eq!(product.search_result.plan.unresolved, exhaustive.search_result.plan.unresolved);
            } else {
                assert!(product.search_result.is_qualification());
                assert!(authorize_selection(&product.search_result).is_err());

                // A rejected driver body excludes exactly that joint assignment.
                // The next canonical execution must agree with a fresh exhaustive
                // pass, even when its siblings share one of the rejected launches.
                let first = product.search_result.plan.regions.iter()
                    .position(|r| r.node_indices == [0]).unwrap();
                let rejected = &product.winning_realizations[first].launches;
                let (scope, span) = replay.spans.iter().find(|((nodes, _), _)| nodes == &[0]).unwrap();
                let key = span.iter()
                    .find(|w| w.verified.materialize().launches == *rejected).unwrap().canonical_key();
                let denied = HashMap::from([(scope.clone(), vec![key])]);
                let retry = |replay| plan_for_regime(
                    SearchPurpose { objective, replay, denied: Some(&denied), ..Default::default() },
                    &entries, RowRegime::Decode, 1, &device, &precision, None, &BTreeMap::new(), None,
                ).unwrap().2.selection.complete();
                let mut fresh = FormationReplay::default();
                let reference = retry(Some(&mut fresh));
                let next = retry(None);
                assert_ne!(next.winning_realizations[first].launches, *rejected);
                assert_eq!(next.winning_realizations[first].launches, reference.winning_realizations[first].launches);
            }
            for (actual, expected) in product.winning_realizations.iter().zip(&exhaustive.winning_realizations) {
                assert_eq!(actual.lowered.program, expected.lowered.program);
                assert_eq!(actual.launches, expected.launches);
            }
        }
    }

    #[cfg(feature = "fixtures")]
    #[test]
    fn cuda_interleaved_attention_qualification_uses_real_head_width() {
        use seismic_lang::program::ConstValue;
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let source = include_str!("../../../../engine/kernels/computations/attention.seismic");
        let precision = PrecisionContract::default_fidelity_margin();
        let mut spec = StagedBindings::default();
        for (name, repr) in [("A", "bf16"), ("K", "AffineK8"), ("V", "AffineV4")] {
            spec.reprs.insert(name.into(), seismic_lang::registry::representation(repr).unwrap());
        }
        for (name, ty) in [("ROTARY_LAYOUT", "RotaryLayout"), ("ROTARY_PLACEMENT", "RotaryPlacement"), ("GATE_FN", "GateFunction")] {
            spec.consts.insert(name.into(), ConstValue::EnumVariant { enum_name: ty.into(), ordinal: 0 });
        }
        for name in ["OUTPUT_ROTARY", "STORED_KEY_VALUE", "KEY_ROUNDING", "INTERLEAVED_GATE"] {
            spec.consts.insert(name.into(), ConstValue::Bool(name == "INTERLEAVED_GATE"));
        }
        for name in ["fresh_k", "fresh_v", "query_norm", "key_norm", "history_v"] {
            spec.optional_ports.insert(name.into(), true);
        }
        for name in ["gate", "value_norm", "sinks", "selection", "selected_rows", "selected"] {
            spec.optional_ports.insert(name.into(), false);
        }
        for (name, value) in [("P", 32), ("S", 192), ("KV", 4), ("G", 4)] {
            spec.known_dims.insert(name.into(), value);
        }
        let options = RowRegime::Prefill.entry_options(&device, &spec, &precision).unwrap();
        let request = EntryRequest::new(source, "attention_kv", &spec, &precision, &device, &options);
        let mut plan = request.plan(SearchPurpose {
            objective: SearchObjective::Qualify, ..Default::default()
        }).unwrap();
        let chosen = plan.selection.winning_realizations.pop().unwrap();
        let span = span_bindings_for_realization(&plan.sources, &[0], &[], chosen.realization.to_arc());
        let winning = plan.selection.search_result.winning_execution(0);
        let body = request.compile(&span, RegionImplementation::Scheduled(&winning, chosen.verified)).unwrap();
        let prepared = body.prepare("attention_kv", &spec, &device,
            Arc::new(crate::execution::ValidatedIndexCache::new()));
        // Each K head is normalized and rotated in-place. A multi-lane CTA
        // must distinguish its participants before mutating that shared row.
        let key = &prepared.lowered_kernels()[0];
        assert!(key.source.text.contains("%tid.x"));
        // Q and its gate share a 512-wide physical row. The matrix
        // reduction runs over just the first 256 channels.
        let attention = prepared.artifact().step_graph().nodes().iter()
            .find_map(|node| match node {
                seismic_schedule::StepNode::Kernel(k) if k.flash_attention_mma().is_some() => Some(k),
                _ => None,
            }).expect("CUDA prefill must exercise the tiled attention product");
        assert_eq!(attention.known_head_dim_w().map(|(_, width)| *width), Some(256));
    }

    #[cfg(feature = "fixtures")]
    #[test]
    fn dense_output_verify_qualification_preserves_pitch_owners() {
        use seismic_operand::BindRequirement;
        use seismic_schedule::{BoundTensorView, InvocationId, planning::ProofObligation};
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let source = include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
        let precision = PrecisionContract::default_fidelity_margin();
        let mut spec = StagedBindings::default();
        for (name, repr) in [("A", "bf16"), ("DW", "q4k@rows16")] {
            spec.reprs.insert(name.into(), seismic_lang::registry::representation(repr).unwrap());
        }
        for name in ["inject", "down_scale", "down_bound"] {
            spec.optional_ports.insert(name.into(), false);
        }
        for (name, value) in [("M", 2), ("O", 1), ("H", 1), ("SN", 1), ("IN", 1), ("F", 256)] {
            spec.known_dims.insert(name.into(), value);
        }
        let options = RowRegime::Verify.entry_options(&device, &spec, &precision).unwrap();
        let request = EntryRequest::new(source, "dense_output", &spec, &precision, &device, &options);
        let mut plan = request.plan(SearchPurpose {
            objective: SearchObjective::Qualify, ..Default::default()
        }).unwrap();
        let chosen = plan.selection.winning_realizations.pop().unwrap();
        let span = span_bindings_for_realization(&plan.sources, &[0], &[], chosen.realization.to_arc());
        let execution = plan.selection.search_result.winning_execution(0);
        let body = request.compile(&span, RegionImplementation::Scheduled(&execution, chosen.verified)).unwrap();
        let prepared = body.prepare("dense_output", &spec, &device,
            Arc::new(crate::execution::ValidatedIndexCache::new()));
        let layout = prepared.dispatch_layout();
        let tensor = |name: &str| layout.tensor_params.iter()
            .find(|p| p.name == name).unwrap().tensor_id;
        let residual = tensor("residual");
        let weight = tensor("down_weight");
        // The packed weight is the only operand with a second plane. Its
        // codes and factors occupy one row unit. The selected source load
        // determines alignment independently of the destination SMEM tile.
        let width = execution.launch_units.iter().flat_map(|unit| &unit.selected_planes)
            .filter(|p| p.plane_index == 1)
            .map(|p| u32::from(p.selected_candidate.width_bytes))
            .max().expect("selected packed weight plane");
        assert!(width > 1);
        let mut altered = execution.clone();
        let key = resolved_plan_digest(&execution);
        let selected_plane = |plan: &mut WinningRegionExecution, change_width: bool| {
            let plane = plan.launch_units.iter_mut().flat_map(|u| &mut u.selected_planes)
                .find(|p| p.plane_index == 1).unwrap();
            if change_width {
                plane.selected_candidate.width_bytes ^= 1;
            } else {
                plane.selected_candidate.estimated_cost_ns += 1.;
            }
        };
        selected_plane(&mut altered, false);
        assert_eq!(key, resolved_plan_digest(&altered));
        selected_plane(&mut altered, true);
        assert_ne!(key, resolved_plan_digest(&altered));
        let output = tensor("out");
        let manifest = layout.manifest.as_ref().unwrap();
        // The oracle's [2,1,1] residual has a physical four-byte pitch.
        for ob in &manifest.proof_obligations {
            if let ProofObligation::AlignedStride { tensor, align_bytes, .. } = ob {
                if *tensor == residual || *tensor == output {
                    assert_eq!(4 % align_bytes, 0, "{ob:?}");
                }
            }
        }
        assert!(manifest.proof_obligations.iter().any(|ob| matches!(ob,
            ProofObligation::AlignedStride { tensor, axis: 0, align_bytes, .. }
                if *tensor == weight && *align_bytes >= width && *align_bytes % width == 0
        )), "{:?}", manifest.proof_obligations);
        let artifact = prepared.artifact();
        let mut views: Vec<BoundTensorView> = Vec::new();
        for req in artifact.bind_requirements() {
            if !views.iter().any(|v| v.tensor == req.tensor) {
                views.push(BoundTensorView {
                    tensor: req.tensor, generation: 1, live_extents: vec![], verified_proofs: vec![],
                });
            }
            views.iter_mut().find(|v| v.tensor == req.tensor).unwrap()
                .verified_proofs.push(req.requirement.clone());
        }
        artifact.bind(InvocationId(1), views.clone()).unwrap();
        // Even an aligned first argument cannot stand in for the selected
        // contraction operand. Withhold only that operand's pitch proof.
        let input = views.iter_mut().find(|v| v.tensor == weight).unwrap();
        let pitch = input.verified_proofs.iter().position(|r| *r == BindRequirement::AlignedStride {
            plane_index: 1, align_bytes: width,
        }).expect("the selected weight plane must retain its pitch requirement");
        let proof = input.verified_proofs.remove(pitch);
        if let Some(first) = views.iter_mut().find(|v| v.tensor == residual) {
            first.verified_proofs.push(proof);
        } else {
            views.push(BoundTensorView {
                tensor: residual, generation: 1, live_extents: vec![2, 1, 4], verified_proofs: vec![proof],
            });
        }
        assert!(artifact.bind(InvocationId(2), views).is_err());
    }

    #[cfg(feature = "fixtures")]
    #[test]
    fn gated_delta_exact_qualification_body() {
        use seismic_lang::program::ConstValue;
        let (_, device) = crate::api::host::fixtures::attention::qwen_audit_targets()
            .into_iter()
            .find(|(kind, _)| matches!(kind, seismic_lang::registry::BackendName::Metal))
            .unwrap();
        let source = include_str!("../../../../engine/kernels/computations/recurrent.seismic");
        let precision = PrecisionContract::default_fidelity_margin();
        let mut spec = StagedBindings::default();
        for name in ["A", "RN"] {
            spec.reprs.insert(
                name.into(),
                seismic_lang::registry::representation("bf16").unwrap(),
            );
        }
        spec.consts
            .insert("GROUPED".into(), ConstValue::Bool(false));
        spec.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        for (name, value) in [
            ("M", 1),
            ("B", 1),
            ("S", 2),
            ("NK", 1),
            ("NV", 1),
            ("W", 32),
            ("C", 2),
            ("T", 1),
        ] {
            spec.known_dims.insert(name.into(), value);
        }
        let options = RowRegime::Decode
            .entry_options(&device, &spec, &precision)
            .unwrap();
        let request =
            EntryRequest::new(source, "gated_delta", &spec, &precision, &device, &options);
        let mut plan = request
            .plan(SearchPurpose {
                objective: SearchObjective::Qualify,
                ..Default::default()
            })
            .unwrap();
        let chosen = plan.selection.winning_realizations.pop().unwrap();
        let winning = plan.selection.search_result.winning_execution(0);
        let (_, _, kernels, _) = crate::execution::compile::inspect_region(
            "gated_delta",
            chosen.realization.as_composed(),
            &winning,
            &device,
            &options,
            chosen.verified,
        )
        .unwrap();
        assert!(!kernels.is_empty());
        // A CTA-private row has to be consumed in this same kernel. The
        // broken tape unpack placed decay exclusively in threadgroup memory
        // in one branch, leaving the following scan to read stale workspace.
        for (launch, kernel) in kernels.iter().enumerate() {
            let msl = &kernel.source.text;
            assert!(
                !msl.contains("*reinterpret_cast<threadgroup float*>")
                    || msl.contains("*reinterpret_cast<threadgroup const float*>"),
                "gated_delta launch {launch} writes an unconsumed threadgroup row",
            );
        }
    }

    #[test]
    fn experiment_selects_one_verified_body_and_retries_driver_denial() {
        use seismic_schedule::planning::partition::SearchGap;
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let bindings = projection_bindings([128, 2, 512, 256]);
        let precision = PrecisionContract::default_fidelity_margin();
        let options = RowRegime::General.entry_options(&device, &bindings, &precision).unwrap();
        let request = EntryRequest::new(PROJECTION_SOURCE, "project_rows", &bindings,
            &precision, &device, &options);
        let physics = device.calibrate_fixture(|_| Ok(1.0)).unwrap();
        let target = PlanningTarget::Calibrated(&physics);
        let select = |denied: &DeniedSelections| request.plan_on(target, SearchPurpose {
            objective: SearchObjective::Experiment, denied: Some(denied),
            ..Default::default()
        }).unwrap().selection.complete();
        let mut denied = DeniedSelections::new();
        let first = select(&denied);
        assert_eq!(first.winning_realizations.len(), 1);
        let group = &first.search_result.plan.regions[0];
        denied.insert((group.node_indices.clone(), group.elided_values.clone()), first.witness_keys.clone());
        let next = select(&denied);
        assert_ne!(first.witness_keys, next.witness_keys);
        let mut search = next.search_result;
        assert!(search.is_experiment() && !search.is_qualification());
        assert_eq!(search.arena.len(), 1);
        assert!(search.plan.unresolved.iter().any(|gap| matches!(gap,
            SearchGap::Frontier { cut: FrontierCut::Provider { .. }, .. }
        )));
        assert!(authorize_selection(&search).is_err());
        assert!(validate_measurement(&device, &search).is_err());
        let reports: Vec<_> = search.winning_region_alternative(0).launch_units.iter().map(|unit| {
            let spec = &unit.launch_payload.physical_spec;
            seismic_schedule::planner::FormedKernelResources {
                emission: seismic_schedule::planner::BarrierEmission::Generated(Default::default()),
                block_threads: spec.block_threads,
                registers_per_thread: 32,
                static_shared_bytes: spec.smem_bytes,
                dynamic_shared_bytes: 0,
                max_blocks_per_sm: std::num::NonZeroU32::MIN,
                local_bytes_per_thread: 0,
            }
        }).collect();
        search.attach_selected_resources(&physics, 1, &[&reports]).unwrap();
        validate_measurement(&device, &search).unwrap();
        assert!(authorize_selection(&search).is_err());
    }

    #[test]
    fn qualification_uses_exact_admitted_witness_without_optimization_authority() {
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let bindings = projection_bindings([128, 2, 512, 256]);
        let precision = PrecisionContract::default_fidelity_margin();
        let options = RowRegime::General.entry_options(&device, &bindings, &precision).unwrap();
        let request = EntryRequest::new(PROJECTION_SOURCE, "project_rows", &bindings,
            &precision, &device, &options);
        let grouped = request.plan(SearchPurpose {
            objective: SearchObjective::Qualify,
            ..Default::default()
        }).unwrap();
        let grouped = grouped.selection.search_result;
        assert!(grouped.is_qualification());
        assert!(authorize_selection(&grouped).is_err());

        let mut replay = FormationReplay::default();
        let plan = |objective, replay: &mut FormationReplay| {
            let missing = |_: &[usize], _: &ComposedRegion, _: &ScheduleProgramOptions,
                           _: &RegionAlternative| None;
            request.plan(SearchPurpose {
                objective, loaded: Some(ReportSource::Lookup(&missing)), replay: Some(replay),
                ..Default::default()
            }).unwrap().selection.search_result
        };
        let optimized = plan(SearchObjective::Optimize, &mut FormationReplay::default());
        assert!(!optimized.is_qualification());
        assert!(authorize_selection(&optimized).is_err());
        assert!(measurement_gap(&device, &optimized).is_err(),
            "an inspection with no driver evidence cannot become a measured image");
        for _ in 0..2 {
            let qualified = plan(SearchObjective::Qualify, &mut replay);
            assert!(qualified.is_qualification());
            assert!(authorize_selection(&qualified).is_err());
            assert_eq!(resolved_plan_digest(&grouped.winning_execution(0)),
                resolved_plan_digest(&qualified.winning_execution(0)));
        }
        assert!(replay.pending().next().is_none(),
            "qualification forms the selected body, never the unpriced rivals");

        let mut observed = grouped;
        let execution = observed.winning_execution(0);
        let reports: Vec<_> = execution.launch_units.iter().map(|unit| {
            let spec = &unit.launch_payload.physical_spec;
            seismic_schedule::planner::FormedKernelResources {
                emission: seismic_schedule::planner::BarrierEmission::Generated(Default::default()),
                block_threads: spec.block_threads,
                registers_per_thread: 32,
                static_shared_bytes: spec.smem_bytes,
                dynamic_shared_bytes: 0,
                max_blocks_per_sm: std::num::NonZeroU32::MIN,
                local_bytes_per_thread: 0,
            }
        }).collect();
        let physics = device.calibrate_fixture(|_| Ok(1.0)).unwrap();
        observed.attach_selected_resources(&physics, 1, &[&reports]).unwrap();
        assert!(observed.winning_dag.nodes.iter().all(|n| n.residency.is_some()));
        assert_eq!(observed.plan.regions[0].estimated_regs_per_thread, 32);
        assert_eq!(resolved_plan_digest(&execution), resolved_plan_digest(&observed.winning_execution(0)));
        assert!(authorize_selection(&observed).is_err());
        assert!(measurement_gap(&device, &observed).is_err(),
            "even a fully loaded numerical witness cannot be used for timing");
    }

    #[test]
    fn loaded_launch_missing_rivals_keep_an_explicit_gap_and_stable_body_identity() {
        use seismic_schedule::planning::partition::{FrontierCut, SearchGap};
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let bindings = projection_bindings([128, 2, 512, 256]);
        let precision = PrecisionContract::default_fidelity_margin();
        let options = RowRegime::General.entry_options(&device, &bindings, &precision).unwrap();
        let request = EntryRequest::new(PROJECTION_SOURCE, "project_rows", &bindings,
            &precision, &device, &options);
        let seen = std::cell::RefCell::new(HashSet::new());
        let mut replay = FormationReplay::default();
        let mut plan = || {
            let bodies = HashMap::new();
            let missing = |_: &[usize], _: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
                seen.borrow_mut().insert(proposal_digest(proposal));
                None
            };
            request.plan(SearchPurpose {
                admissions: None, denied: None, objective: SearchObjective::Optimize, comparison: Some(&bodies), loaded: Some(ReportSource::Lookup(&missing)), replay: Some(&mut replay),
            }).unwrap()
        };
        let result = plan();
        let revisited = plan();
        assert_eq!(result.selection.search_result.plan.unresolved, revisited.selection.search_result.plan.unresolved);
        assert_eq!(result.selection.search_result.winning_cost, revisited.selection.search_result.winning_cost);
        assert_eq!(result.selection.winning_realizations, revisited.selection.winning_realizations);
        assert_eq!(result.selection.search_result.stats, revisited.selection.search_result.stats);
        assert_eq!(result.selection.search_result.arena.len(), 2);
        assert_eq!(replay.spans.len(), 1);
        let pending = replay.pending().map(|(nodes, _, witness)| {
            resolved_plan_digest(&witness.restore().into_execution(0, nodes.to_vec()))
        }).collect::<HashSet<_>>();
        assert_eq!(pending, *seen.borrow(), "all unformed alternatives survive replay");
        let search = result.selection.search_result;
        assert!(matches!(authorize_selection(&search),
            Err(CompilationError::Schedule(ScheduleError::PlanBuild { .. }))));
        assert!(search.plan.unresolved.iter().any(|gap| matches!(gap,
            SearchGap::Frontier { cut: FrontierCut::Formation { unformed, .. }, .. } if *unformed >= 2
        )));
        let mut selected = search.winning_execution(0);
        let original = resolved_plan_digest(&selected);
        assert!(seen.borrow().contains(&original));
        let verified = &result.selection.winning_realizations[0].verified;
        let mut duplicate = verified.clone();
        duplicate.launches[0].0.alternative.diagnostic_label = "same realization";
        assert!(same_unformed_realization(verified, &duplicate));
        duplicate.launches[0].0.block[0] += 1;
        assert!(!same_unformed_realization(verified, &duplicate));
        selected.launch_units[0].loaded = Some(seismic_schedule::planner::FormedKernelResources {
            emission: seismic_schedule::planner::BarrierEmission::Generated(Default::default()),
            block_threads: selected.launch_units[0].launch_payload.physical_spec.block_threads,
            registers_per_thread: 72,
            static_shared_bytes: 0,
            dynamic_shared_bytes: 0,
            max_blocks_per_sm: std::num::NonZeroU32::new(7).unwrap(),
            local_bytes_per_thread: 0,
        });
        assert_eq!(resolved_plan_digest(&selected), original);
        let rival = result.selection.challenger.unwrap();
        let rival_digest = resolved_plan_digest(&rival.regions[0].0);
        assert_ne!(rival_digest, original);
        assert!(seen.borrow().contains(&rival_digest));

        // Reject exactly the initial representative using a synthetic
        // driver response. No other proposal may lose its formation request.
        let rejected = RejectedLaunch { entry: "project_rows".into(), launch: 0, detail: "occupancy".into() };
        let known = |_: &[usize], _: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
            (proposal_digest(proposal) == original).then_some(Err(&rejected))
        };
        let next = request.plan(SearchPurpose {
            admissions: None, denied: None, objective: SearchObjective::Optimize, comparison: None, loaded: Some(ReportSource::Lookup(&known)), replay: Some(&mut replay),
        }).unwrap();
        assert_ne!(resolved_plan_digest(&next.selection.search_result.winning_execution(0)), original);
        let outstanding = replay.pending().map(|(nodes, _, witness)| {
            resolved_plan_digest(&witness.restore().into_execution(0, nodes.to_vec()))
        }).collect::<HashSet<_>>();
        let mut expected = pending;
        assert!(expected.remove(&original));
        assert_eq!(outstanding, expected);
    }

    #[test]
    fn loaded_launch_failed_driver_query_cannot_eliminate_a_rival() {
        let failure = |error| classify_formation::<()>(Err(CompilationError::Codegen(
            CompileBridgeError::Driver(error),
        )));
        let denied = RejectedLaunch {
            entry: "projection".into(), launch: 1, detail: "zero active blocks".into(),
        };
        assert_eq!(failure(DriverFormationError::Rejected(denied.clone())).unwrap(), Err(denied));
        let query = DriverFormationError::Query {
            entry: "projection".into(), launch: 1, detail: "device lost".into(),
        };
        assert!(matches!(failure(query.clone()),
            Err(CompilationError::Codegen(CompileBridgeError::Driver(error))) if error == query));
    }

    #[test]
    fn f2_loaded_threshold_crossing_triggers_on_occupancy_drop_and_local_spill_and_charges_spill_bytes() {
        use seismic_schedule::planner::{BarrierEmission, FormedKernelResources};
        let spec = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let base = PhysicalCandidateSpec {
            id: "rtx_candidate".to_owned(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [32, 1, 1],
            smem_bytes: 4096,
            regs_per_thread: 40,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::zero(),
            link_us: 0.0,
            global_bytes: 1_000_000,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
            launch_count: 1,
        };
        let est_blocks = estimated_blocks_per_sm(&base, &spec).expect("reported CUDA residency");
        assert!(est_blocks >= 2, "expected multi-CTA residency estimate, got {est_blocks}");

        // 1. Loaded binary matches estimated occupancy with 0 local spill -> no threshold crossing.
        let clean = FormedKernelResources {
            emission: BarrierEmission::Generated(Default::default()),
            block_threads: 128,
            registers_per_thread: 40,
            local_bytes_per_thread: 0,
            static_shared_bytes: 4096,
            dynamic_shared_bytes: 0,
            max_blocks_per_sm: std::num::NonZeroU32::new(est_blocks).unwrap(),
        };
        assert_eq!(detect_loaded_threshold_crossing(&base, &clean, &spec), None);

        // 2. Loaded binary crosses a register granule (e.g., 40 -> 86 regs/thread) dropping
        //    active blocks/SM strictly below estimate -> OccupancyDrop triggers repricing!
        let dropped = FormedKernelResources {
            registers_per_thread: 86,
            max_blocks_per_sm: std::num::NonZeroU32::new(est_blocks - 1).unwrap(),
            ..clean
        };
        assert_eq!(
            detect_loaded_threshold_crossing(&base, &dropped, &spec),
            Some(LoadedThresholdCrossing::OccupancyDrop {
                estimated_blocks_per_sm: est_blocks,
                loaded_blocks_per_sm: est_blocks - 1,
            })
        );

        // 3. Loaded binary introduces local spill (`local_bytes_per_thread = 32`) ->
        //    LocalSpill triggers repricing with exact spill traffic = 32 * 32 * 128 = 131_072 B.
        let spilled = FormedKernelResources {
            local_bytes_per_thread: 32,
            ..clean
        };
        assert_eq!(
            detect_loaded_threshold_crossing(&base, &spilled, &spec),
            Some(LoadedThresholdCrossing::LocalSpill {
                local_bytes_per_thread: 32,
                spill_traffic_bytes: 32 * 32 * 128,
            })
        );
        assert_eq!(local_spill_traffic_bytes(&base, &spilled), 32 * 32 * 128);
    }

    #[test]
    fn loaded_launch_charges_use_function_limits_and_both_shared_allocations() {
        let function = seismic_cuda::direct::FunctionResources {
            registers_per_thread: 72,
            local_bytes_per_thread: 16,
            static_shared_bytes: 1024,
            max_threads_per_block: 128,
        };
        let spec = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let charge = |threads, bytes, f| crate::compile_bridge::loaded_shared_bytes(
            &spec, [threads, 1, 1], bytes, f,
        );
        assert_eq!(charge(128, 3072, function).unwrap(), 4096);
        assert!(charge(129, 3072, function).is_err());
        assert!(charge(128, u32::MAX, function).is_err());
        assert!(charge(128, 0, seismic_cuda::direct::FunctionResources {
            registers_per_thread: 256, ..function
        }).is_err());
    }

    #[test]
    fn entry_domain_guards_schedule_facts_and_runtime_calls_together() {
        use crate::execution::compile::compile_for_device;
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        const SOURCE: &str = r#"
fn guarded<dim K>(x: &[K] f32, opt: Option<&[1] f32>, y: &mut [K] f32)
where opt.is_none() || K % 32 == 0 {
    par for i in 0..K {
        y[i] = if let Some(a) = opt { x[i] + a[0] } else { x[i] };
    }
}
"#;
        for present in [false, true] {
            let mut entry = RegionEntrySourceSpec {
                source: SOURCE,
                entry_name: "guarded".into(),
                ..dummy_entry(None, None)
            };
            entry.bindings.optional_ports.insert("opt".into(), present);
            let prepare = |entry: &RegionEntrySourceSpec| {
                prepare_program_source(entry, &entry.precision).map(|(source, _, _)| source)
            };
            let source = prepare(&entry).unwrap();
            let k = source.lifted.mono_entry.schema.dimensions[0].symbol;
            let SymExpr::Param(local) = source.lifted.lifted.symbols[&k] else { unreachable!() };
            let composed = compose_source_entries_span(
                std::slice::from_ref(&source), RegionDispatchRegime::General, &[0], &[], &device,
            ).unwrap();
            let id = composed.composed.instances[0].val_remap[&local];
            assert_eq!(composed.composed.val_equiv.divisibility_of(id), present.then_some(32));
            let divisors = &source.lifted.lifted.program.dim_facts.divisibility;
            if present {
                assert!(matches!(divisors.as_slice(), [(_, 32)]));
            } else {
                assert!(divisors.is_empty());
            }
            let compiled = compile_for_device(
                SOURCE, "guarded", &entry.bindings, entry.precision.clone(), &device,
            ).unwrap();
            let layout = compiled.dispatch_layout();
            let k = layout.inferred_dim_params.iter().find(|d| d.name == "K").unwrap().val_id;
            let accepts = |n| layout.check_domains(&HashMap::from([(k, n)])).is_ok();
            assert!(accepts(32));
            assert_eq!(accepts(33), !present);

            entry.bindings.known_dims.insert("K".into(), 33);
            if present {
                assert!(matches!(prepare(&entry), Err(CompilationError::Monomorph(_))));
            } else {
                assert!(prepare(&entry).unwrap().lifted.lifted.program.dim_facts.divisibility.is_empty());
            }
        }
    }

    #[test]
    fn entry_domain_keeps_predicate_only_dimensions_live_and_constants_staged() {
        use crate::execution::compile::compile_for_device;
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let mut bindings = StagedBindings::default();
        bindings.optional_ports.insert("unused".into(), false);
        bindings.consts.insert("TILE".into(), seismic_lang::program::ConstValue::U32(16));
        let compiled = compile_for_device(
            "fn guarded<dim K, dim D, const TILE: u32>(
                x: &[K] f32, unused: Option<&[D] f32>, y: &mut [K] f32)
             where D == 0 || K % D == 0, K % TILE == 0 {
                 par for i in 0..K { y[i] = x[i] + 1.0; }
             }",
            "guarded", &bindings, PrecisionContract::default_fidelity_margin(), &device,
        ).unwrap();
        let layout = compiled.dispatch_layout();
        let k = layout.inferred_dim_params.iter().find(|d| d.name == "K").unwrap().val_id;
        let d = layout.explicit_dim_params.iter().find(|d| d.name == "D").unwrap().val_id;
        assert_eq!(layout.explicit_dim_params.len(), 1);
        assert!(layout.check_domains(&HashMap::from([(k, 32)])).is_err());
        for (n, div, valid) in [(32, 0, true), (32, 8, true), (32, 3, false), (18, 3, false)] {
            let args = HashMap::from([(k, n), (d, div)]);
            assert_eq!(layout.check_domains(&args).is_ok(), valid, "{args:?}");
        }
    }

    #[test]
    fn entry_domain_cache_identity_and_residual_disjunction() {
        use crate::execution::compile::compile_for_device;
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let mut keys = Vec::new();
        for divisor in [16, 32] {
            let text = format!(
                "fn copy<dim K>(x: &[K] f32, y: &mut [K] f32)
                 where K == 1 || K % {divisor} == 0 {{
                     par for i in 0..K {{ y[i] = x[i]; }}
                 }}"
            );
            let entry = RegionEntrySourceSpec {
                source: text.as_str(),
                entry_name: "copy".into(),
                bindings: Default::default(),
                precision: PrecisionContract::default_fidelity_margin(),
                port_wires: vec![],
                barrier_flags: Default::default(),
                shared_input_key: None,
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            };
            let (source, _, _) = prepare_program_source(&entry, &entry.precision).unwrap();
            assert!(source.lifted.lifted.program.dim_facts.divisibility.is_empty());
            keys.push(source.bindings_signature);
            let compiled = compile_for_device(
                &text, "copy", &entry.bindings, entry.precision.clone(), &device,
            ).unwrap();
            let layout = compiled.dispatch_layout();
            let k = layout.inferred_dim_params.iter().find(|d| d.name == "K").unwrap().val_id;
            let accepts = |n| layout.check_domains(&HashMap::from([(k, n)])).is_ok();
            assert!(accepts(1));
            assert!(accepts(32));
            assert_eq!(accepts(16), divisor == 16);
            assert!(!accepts(33));
        }
        assert_ne!(keys[0], keys[1]);
    }

    #[test]
    fn challenge_distinguishes_dispatches_of_the_same_artifact() {
        use crate::execution::{PreparedCompiledKernel, dispatch::DispatchLayout};
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let prepared = crate::execution::compile::compile_for_device_with_regime(
            PROJECTION_SOURCE, "project_rows", &projection_bindings([64, 1, 256, 512]),
            PrecisionContract::default(), &device, RowRegime::Prefill,
        ).unwrap();
        let form = |prepared: PreparedCompiledKernel| {
            form_prepared(FormationTarget::Inspection, prepared).unwrap()
        };
        let original = form(prepared.clone());
        // Replay one program and seal each alternative layout with the
        // production graph digest. No synthetic dispatch reaches hardware.
        let variant = |change: fn(&mut DispatchLayout)| {
            let mut copy = prepared.clone();
            let d = Arc::make_mut(&mut copy.dispatch_layout);
            change(d);
            let digest = crate::compile_cache::compute_graph_compat_digest(
                &d.step_ops, prepared.artifact().step_graph().edges(), &d.tensor_params,
                &d.scalar_params, &d.explicit_dim_params, &d.elided_dim_vals, &d.all_tensor_extents,
                &d.slab_rows_words, &d.param_words, d.buffer_count, d.word_count,
                d.scratch_workspace.as_ref(), &d.dedicated_scratch_buffers, d.check_status_ordinal, &d.launches,
            ).unwrap();
            d.manifest.as_mut().unwrap().graph_compat_digest = digest;
            let kernel = form(copy);
            assert_eq!(original.artifact_identity(), kernel.artifact_identity());
            same_formed_execution(&original, &kernel)
        };
        assert!(variant(|d| {
            let m = d.manifest.as_mut().unwrap();
            m.fingerprint = [44; 32];
            m.origin_manifests[0].chosen_recipe = "different label".into();
            m.origin_manifests[0].critical_path_ns += 1;
        }));
        assert!(!variant(|d| {
            d.launches[0].grid = seismic_schedule::DispatchGrid::Direct([1, 1, 1].map(SymExpr::Const));
        }));
        assert!(!variant(|d| d.launches[0].block[0] /= 2));
        assert!(!variant(|d| d.launches[0].dynamic_smem_bytes += 16));
        assert!(!variant(|d| d.launches[0].checked ^= true));
        assert!(!variant(|d| d.launches[0].independent_simt_attention ^= true));
        assert!(!variant(|d| d.check_status_ordinal = Some(d.buffer_count)));
        assert!(!variant(|d| d.tensor_params[0].buffer_ordinal += 1));
    }

    #[test]
    fn kernel_challenge_preserves_production_selection_and_distinct_emission() {
        let first = inspect_projection_challenge([64, 1, 256, 512]);
        let grouped = inspect_projection_challenge([128, 2, 512, 256]);
        assert_ne!(first, grouped, "specialized problems must have distinct identities");
    }

    const PROJECTION_SOURCE: &str =
        include_str!("../../../../engine/kernels/computations/dense.seismic");

    fn projection_bindings([m, g, k, n]: [u32; 4]) -> StagedBindings {
        let mut bindings = StagedBindings::default();
        for (repr, dtype) in [("A", DType::F16), ("W", DType::F16), ("Y", DType::F32)] {
            bindings.reprs.insert(repr.into(), seismic_lang::registry::dense(dtype));
        }
        bindings.optional_ports.insert("weight_scale".into(), false);
        bindings.optional_ports.insert("weight_bound".into(), false);
        for (dim, value) in [("M", m), ("G", g), ("K", k), ("N", n)] {
            bindings.known_dims.insert(dim.into(), value);
        }
        bindings
    }

    #[test]
    fn shape_class_prices_the_prepared_capacity_without_specializing_rows() {
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let mut bindings = projection_bindings([1, 2, 512, 256]);
        bindings.known_dims.remove("M");
        let entry = RegionEntrySourceSpec {
            source: PROJECTION_SOURCE,
            entry_name: "project_rows".into(),
            bindings,
            precision: PrecisionContract::Exact,
            ..dummy_entry(None, None)
        };
        // Verification used to charge 16 rows regardless of capacity.
        // Prefill likewise inflated or truncated its row count to 2048.
        for (regime, rows) in [
            (RowRegime::Verify, 4),
            (RowRegime::Verify, 5),
            (RowRegime::Verify, 8),
            (RowRegime::Prefill, 1384),
            (RowRegime::Prefill, 4096),
        ] {
            let search = plan_region_entries(
                std::slice::from_ref(&entry), regime, rows, &device, &entry.precision,
                &BTreeMap::new(), None,
            ).unwrap();
            let [node] = search.winning_dag.nodes.as_slice() else {
                panic!("expected one exact projection");
            };
            assert_eq!(node.launch.total_flops(), f64::from(rows) * 2.0 * 2.0 * 512.0 * 256.0);
        }
    }

    #[test]
    fn lane_tiled_projection_needs_no_cta_partials() {
        use seismic_schedule::StepNode;
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        // Force the serial reduction independently of the performance ordering.
        let prepared = crate::execution::compile::compile_for_device_with_regime(
            PROJECTION_SOURCE,
            "project_rows",
            &projection_bindings([128, 2, 512, 256]),
            PrecisionContract::Exact,
            &device,
            RowRegime::Prefill,
        ).unwrap();
        let [StepNode::Kernel(kernel)] = prepared.artifact().step_graph().nodes() else {
            panic!("expected one grouped projection");
        };
        assert!(kernel.block()[0] > 32);
        assert!(kernel.coordinate_map().tiles_output_across_threads());
        assert_eq!(kernel.budget().smem_bytes, 0);
        assert_eq!(kernel.local_layout().unwrap().total_smem_bytes, 0);
        let ptx = &prepared.lowered_kernels()[0].source.text;
        assert!(ptx.contains("st.global"));
        assert!(!ptx.contains("bar.sync"), "{ptx}");
    }

    /// Replay the calibration and discovery facts from the grouped CUDA
    /// projection receipt. No device, driver or timing observations are made.
    #[test]
    fn inspect_interleaved_sm86_projection_challenges() {
        use crate::compile_bridge::{build_device_spec_from_discovery, OpenedDeviceBackendDiscovery};
        use seismic_lang::device::cuda;
        use seismic_operand::PhysicalIdentity;

        struct Sm86;
        impl cuda::Queries for Sm86 {
            fn multiprocessor_count(&self) -> Option<u64> { Some(82) }
            fn warp_size(&self) -> Option<u64> { Some(32) }
            fn max_threads_per_block(&self) -> Option<u64> { Some(1024) }
            fn max_threads_per_multiprocessor(&self) -> Option<u64> { Some(1536) }
            fn max_shared_memory_per_block_optin(&self) -> Option<u64> { Some(101_376) }
            fn max_shared_memory_per_multiprocessor(&self) -> Option<u64> { Some(102_400) }
            fn max_grid_dim_x(&self) -> Option<u64> { Some((1 << 31) - 1) }
            fn max_grid_dim_y(&self) -> Option<u64> { Some(65_535) }
            fn max_grid_dim_z(&self) -> Option<u64> { Some(65_535) }
            fn l2_cache_size(&self) -> Option<u64> { Some(6 * 1024 * 1024) }
            fn cooperative_launch(&self) -> Option<bool> { Some(true) }
            fn fp4_mma(&self) -> Option<bool> { Some(false) }
            fn max_registers_per_thread(&self) -> Option<u64> { Some(255) }
            fn max_registers_per_block(&self) -> Option<u64> { Some(65_536) }
        }
        let info = seismic_cuda::CudaDeviceInfo {
            device_ordinal: 0,
            compute_capability: seismic_cuda::ComputeCapability { major: 8, minor: 6 },
            driver_api: seismic_cuda::DriverApiVersion(13_040),
            driver_max_ptx: (9, 4),
            ptx: seismic_cuda::PtxTarget::BASELINE,
            tensor_memory: seismic_cuda::TensorMemory::Unavailable,
            properties: cuda::describe(&Sm86, &cuda::Probed::default()).unwrap(),
            codegen_registers_per_thread: 64,
            global_memory_bytes: 24 << 30,
            kernel_parameter_bytes: 32_764,
            max_blocks_per_multiprocessor: Some(16),
            max_registers_per_multiprocessor: 65_536,
            max_block_dim: [1024, 1024, 64],
            max_static_shared_memory_per_block: 49_152,
            reserved_shared_memory_per_block: 1024,
        };
        let profile = serde_json::from_value(serde_json::json!({
            "stream":null, "l2_bw_gb_s":2460.0, "vec_fp32_tflops":36.2,
            "matrix":[{"atom":{"m":16,"n":8,"k":16,"a":"F16","b":"F16","acc":"F32",
                "scope":"Subgroup","required_subgroup_size":32,"scale_support":"None",
                "layout":"ExplicitLaneMap","saturating_accumulation":false,"mode_edge_index":null},
                "subgroup_width":32,"threads_per_cta":32,"grid_ctas":656,"tops":65.3}],
            "exp2_ops_per_ns":59.9 * 0.439 * 82.0,"launch_overhead_us":1.69,
            "pointer_chase_ns":288.0,"l2_capacity":{"Reported":6291456},"l1d_bytes":0
        })).unwrap();
        let target = build_device_spec_from_discovery(
            PhysicalIdentity::Uuid([179,3,143,17,223,139,255,35,102,200,105,67,61,178,85,48]),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cuda { info: &info },
            Some(&profile),
        ).unwrap();
        for (shape, regime) in [
            ([128, 2, 512, 256], RowRegime::Prefill),
            ([127, 2, 512, 255], RowRegime::Prefill),
            ([256, 2, 256, 256], RowRegime::Prefill),
            ([4, 64, 512, 256], RowRegime::Verify),
        ] {
            assert!(regime.served_row_range().unwrap().contains(&u64::from(shape[0])));
            let bindings = projection_bindings(shape);
            let challenge = form_entry_pair(
                FormationTarget::Inspection, &target, PROJECTION_SOURCE, "project_rows",
                &bindings, &PrecisionContract::default(), regime,
            ).unwrap();
            let [selected, rival] = challenge.candidates();
            assert_ne!(selected.kernel.artifact_identity(), rival.kernel.artifact_identity());
            let ordinary = crate::execution::compile::compile_for_device_with_regime(
                PROJECTION_SOURCE, "project_rows", &bindings,
                PrecisionContract::default(), &target, regime,
            ).unwrap();
            let normal = form_prepared(FormationTarget::Inspection, ordinary).unwrap();
            assert_eq!(selected.kernel.artifact_identity(), normal.artifact_identity());
            for (role, candidate) in [("selected", selected), ("rival", rival)] {
                let programs = candidate.kernel.prepared().lowered_kernels();
                assert!(!programs.is_empty());
                let hashes: Vec<_> = programs.iter()
                    .map(|program| crate::telemetry::hex(&program.source_digest)).collect();
                let layout = candidate.kernel.prepared().dispatch_layout();
                let values = layout.inferred_dim_params.iter().chain(&layout.explicit_dim_params)
                    .map(|dim| (dim.val_id, i64::from(dim.specialized.unwrap()))).collect();
                for launch in &layout.launches {
                    let seismic_schedule::DispatchGrid::Direct(grid) = &launch.grid else {
                        panic!("an indirect dispatch requires a device witness");
                    };
                    let sizes = grid.each_ref().map(|e| {
                        crate::execution::eval_sym_expr(e, &values, &HashMap::new()).unwrap()
                    });
                    assert!(sizes.into_iter().all(|n| n > 0));
                    eprintln!("{shape:?} {role} grid {sizes:?} block {:?}", launch.block);
                }
                eprintln!("{shape:?} {role} {hashes:?} {} {:?}", candidate.plan, candidate.missing_rates);
            }
        }
    }

    fn inspect_projection_challenge(shape @ [m, g, _, _]: [u32; 4]) -> [u8; 32] {
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let source = PROJECTION_SOURCE;
        let name = "project_rows";
        let precision = PrecisionContract::default_fidelity_margin();
        let mut bindings = projection_bindings(shape);
        let regime = RowRegime::Prefill;
        let options = regime.entry_options(&device, &bindings, &precision).unwrap();
        assert_eq!(options.effective_batch_m(1), m);
        assert!(RowRegime::Decode.entry_options(&device, &bindings, &precision).is_err());
        let challenge = form_entry_pair(
            FormationTarget::Inspection, &device, source, name, &bindings, &precision, regime,
        ).unwrap();
        let [selected, rival] = challenge.candidates();
        assert!(challenge.order_for_shared_rates().is_none());
        assert_ne!(selected.kernel.artifact_identity(), rival.kernel.artifact_identity());
        // Offline targets have ISA permissions but no measured service rates.
        for candidate in challenge.candidates() {
            assert!(candidate.predicted_us.is_err());
            assert!(!candidate.missing_rates.is_empty());
            let layout = candidate.kernel.prepared().dispatch_layout();
            let dimensions = layout.inferred_dim_params.iter().chain(&layout.explicit_dim_params)
                .map(|dim| (dim.name.clone(), dim.specialized.unwrap()))
                .collect::<BTreeMap<_, _>>();
            assert_eq!(dimensions, bindings.known_dims);
        }
        let ordinary = crate::execution::compile::compile_for_device_with_regime(
            source, name, &bindings, precision, &device, regime,
        ).unwrap();
        let normal = form_prepared(FormationTarget::Inspection, ordinary).unwrap();
        assert_eq!(selected.kernel.artifact_identity(), normal.artifact_identity());
        bindings.known_dims.insert("groups".into(), g);
        assert!(matches!(
            form_entry_pair(
                FormationTarget::Inspection, &device, source, name, &bindings,
                &PrecisionContract::default(), regime,
            ),
            Err(CompilationError::Schedule(ScheduleError::InvalidOption { .. }))
        ));
        *challenge.problem_key()
    }

    #[test]
    fn known_dims_never_propagate_across_composed_multi_entry_region() {
        let entries = vec![dummy_entry(Some(128), Some(4)), dummy_entry(None, None)];
        let options = ScheduleProgramOptions::for_tests()
            .with_known_head_dim_w(256)
            .with_known_group_heads_g(8);
        let dims = |count, nodes: &[usize]| {
            let scoped = scoped_region_options(&options, count, nodes, |idx| &entries[idx].bindings);
            (scoped.known_head_dim_w, scoped.known_group_heads_g)
        };
        assert_eq!(dims(2, &[0]), (Some(128), Some(4)));
        assert_eq!(dims(2, &[1]), (None, None));
        assert_eq!(dims(2, &[0, 1]), (None, None));
    }

    #[test]
    fn scoped_known_dims_preserves_explicit_zero_and_distinguishes_rope_splits() {
        let make_rope_entry = |dims: &[(&str, u32)]| -> RegionEntrySourceSpec {
            let mut bindings = StagedBindings::default();
            for &(k, v) in dims {
                bindings.known_dims.insert(k.to_owned(), v);
            }
            RegionEntrySourceSpec {
                source: "",
                entry_name: "rope".into(),
                bindings,
                precision: PrecisionContract::default_fidelity_margin(),
                port_wires: vec![],
                barrier_flags: OpBarrierFlags::default(),
                shared_input_key: None,
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            }
        };

        // Full-RoPE: P=64, S=0 (W = 2*64 + 0 = 128)
        let full_rope = vec![make_rope_entry(&[("P", 64), ("S", 0)])];
        // Partial-RoPE: P=48, S=32 (W = 2*48 + 32 = 128 — same W, different split!)
        let partial_rope = vec![make_rope_entry(&[("P", 48), ("S", 32)])];
        // No-RoPE: P=0, S=128
        let no_rope = vec![make_rope_entry(&[("P", 0), ("S", 128)])];
        // Absent S (P=64 only)
        let absent_s = vec![make_rope_entry(&[("P", 64)])];

        let sc_full = ScopedRegionKnownDims::from_region_entries(&full_rope, &[0]);
        let sc_partial = ScopedRegionKnownDims::from_region_entries(&partial_rope, &[0]);
        let sc_none = ScopedRegionKnownDims::from_region_entries(&no_rope, &[0]);
        let sc_absent = ScopedRegionKnownDims::from_region_entries(&absent_s, &[0]);

        assert_eq!(sc_full.known_dim_for_entry(0, "P"), Some(64));
        assert_eq!(sc_full.known_dim_for_entry(0, "S"), Some(0));
        assert_eq!(sc_partial.known_dim_for_entry(0, "P"), Some(48));
        assert_eq!(sc_partial.known_dim_for_entry(0, "S"), Some(32));
        assert_eq!(sc_none.known_dim_for_entry(0, "P"), Some(0));
        assert_eq!(sc_none.known_dim_for_entry(0, "S"), Some(128));
        assert_eq!(sc_absent.known_dim_for_entry(0, "S"), None);

        let device = open_test_cpu_device();
        let device_spec = device.device_spec();
        let options = ScheduleProgramOptions::for_device(device_spec);
        let d_full = region_cache_digest(device_spec, &options, &sc_full.per_entry, [0u8; 32]);
        let d_partial =
            region_cache_digest(device_spec, &options, &sc_partial.per_entry, [0u8; 32]);
        let d_none = region_cache_digest(device_spec, &options, &sc_none.per_entry, [0u8; 32]);
        let d_absent = region_cache_digest(device_spec, &options, &sc_absent.per_entry, [0u8; 32]);

        assert_ne!(d_full, d_partial, "P=64,S=0 and P=48,S=32 must have distinct cache digests");
        assert_ne!(d_full, d_none, "P=64,S=0 and P=0,S=128 must have distinct cache digests");
        assert_ne!(d_full, d_absent, "explicit S=0 and absent S must have distinct cache digests");
    }

    #[test]
    fn resolved_plan_digest_separates_execution_identity_from_diagnostics_and_position() {
        let base_spec = PhysicalCandidateSpec {
            id: "cand_a".to_owned(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [64, 1, 1],
            smem_bytes: 4096,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::default_matrix(0, 1e9),
            link_us: 0.0,
            global_bytes: 1_000_000,
            l2_bytes: 500_000,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(2),
            launch_count: 1,
        };
        let alt = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: true,
                elems_per_thread: 4,
                block_threads: 128,
                grid_strided: false,
            }),
            diagnostic_label: "label_a",
            phases: vec![ExecutionPhaseSpec::single_launch(0, "phase_a")],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: CandidateEligibility::generic(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: base_spec.clone(),
        };
        let base = WinningRegionExecution {
            exchange: None,
            region_idx: 0,
            node_indices: vec![0, 1],
            launch_payloads: alt.launch_payloads(),
            alternative: alt,
            local_layout: LaunchLocalSmemLayout {
                total_smem_bytes: 4096,
                allocations: vec![LocalTempAllocation {
                    id: "tmp0".to_owned(),
                    byte_offset: 0,
                    byte_len: 4096,
                    align_bytes: 16,
                    participant: ParticipantKind::CrossLaneCollective,
                }],
            },
            derived_fences: vec![DerivedFence {
                after_phase: 0,
                before_phase: 1,
                scope: DerivedFenceScope::Threadgroup,
                reason: "reason_a".to_owned(),
            }],
            continuation: ContinuationSignature::global_row_major(
                None,
                16,
                &CandidateEligibility::generic(),
            ),
            effects: EffectBarrierContract {
                max_fence_scope: Some(DerivedFenceScope::Threadgroup),
                preserves_exact_order: false,
                has_external_sync: false,
            },
            origin_sub_dags: Vec::new(),
            launch_units: Vec::new(),
            launch_edges: Vec::new(),
        };

        let d_base = resolved_plan_digest(&base);

        // Position-dependent indices, diagnostic labels, fence reason, and cost-model
        // pricing inputs MUST NOT perturb the emitted-code identity digest.
        let mut diag_only = base.clone();
        diag_only.region_idx = 7;
        diag_only.node_indices = vec![14, 15];
        diag_only.alternative.diagnostic_label = "label_b";
        diag_only.alternative.phases[0].diagnostic_label = "phase_b";
        diag_only.alternative.physical_spec.id = "cand_b".to_owned();
        diag_only.alternative.physical_spec.compute =
            seismic_schedule::planner::ComputeDemand::default_matrix(0, 9e9);
        diag_only.alternative.physical_spec.global_bytes = 9_000_000;
        diag_only.launch_payloads[0].physical_spec.id = "cand_b".to_owned();
        diag_only.launch_payloads[0].physical_spec.l2_bytes = 9_000_000;
        diag_only.launch_payloads[0].physical_spec.link_us = 3.5;
        diag_only.launch_payloads[0].physical_spec.estimated_grid = [4, 16, 1];
        diag_only.derived_fences[0].reason = "reason_b".to_owned();
        assert_eq!(d_base, resolved_plan_digest(&diag_only));

        // Any execution-relevant mutation MUST change the digest.
        let mut local = base.clone();
        local.launch_units.push(ComposedLaunchUnit {
            launch_index: 0, loaded: None, owned_origins: vec![],
            payload: base.alternative.payload.clone(), diagnostic_label: "local",
            launch_payload: base.launch_payloads[0].clone(),
            local_layout: base.local_layout.clone(),
            derived_fences: base.derived_fences.clone(),
            selected_planes: vec![], proof_obligations: vec![], bind_requirements: vec![],
            collective_hop_plans: vec![],
            local_temps: vec![LocalTempRequest {
                id: "tmp0".into(), owner_origin: "source".into(),
                scope: ValueReplicationScope::Cta, elem_bytes: 4,
                extents: vec![SymExpr::Const(1024)], align_bytes: 16,
                live_interval: (0, 1), participant: ParticipantKind::CrossLaneCollective,
                phase_deps: vec![0],
            }],
        });
        let local_key = resolved_plan_digest(&local);
        local.launch_units[0].local_temps[0].phase_deps[0] = 1;
        assert_ne!(local_key, resolved_plan_digest(&local));
        local.launch_units[0].local_temps[0].phase_deps[0] = 0;
        local.launch_units[0].local_layout.allocations[0].participant = ParticipantKind::LaneSsa;
        assert_ne!(local_key, resolved_plan_digest(&local));

        let mut diff_threads = base.clone();
        diff_threads.alternative.physical_spec.block_threads = 256;
        assert_ne!(d_base, resolved_plan_digest(&diff_threads));

        let mut diff_fence = base.clone();
        diff_fence.derived_fences[0].scope = DerivedFenceScope::Device;
        assert_ne!(d_base, resolved_plan_digest(&diff_fence));

        // The launch-wide payload is unchanged. Only its second member changes.
        let mut siblings = base.clone();
        siblings.origin_sub_dags = [1, 2].into_iter().map(|id| {
            seismic_schedule::planning::partition::OriginLaunchSubDag {
                origin: SourceOrigin {
                    entry_instance: seismic_schedule::planning::EntryInstanceId(13),
                    stmt_id: StmtId(id),
                },
                alternative: base.alternative.clone(),
                launch_indices: vec![0],
                phase_provenance: Vec::new(),
                local_layout: base.local_layout.clone(),
                derived_fences: Vec::new(),
            }
        }).collect();
        let pair = resolved_plan_digest(&siblings);
        for member in &mut siblings.origin_sub_dags {
            member.origin.entry_instance = seismic_schedule::planning::EntryInstanceId(91);
            member.alternative.diagnostic_label = "renamed";
        }
        assert_eq!(pair, resolved_plan_digest(&siblings));
        let mut reassigned = siblings.clone();
        reassigned.origin_sub_dags[1].launch_indices = vec![1];
        assert_ne!(pair, resolved_plan_digest(&reassigned));
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
            elems_per_thread, ..
        }) = &mut siblings.origin_sub_dags[1].alternative.payload else {
            unreachable!()
        };
        *elems_per_thread = 2;
        assert_ne!(pair, resolved_plan_digest(&siblings));
    }

    const TWO_OP_PIPELINE_SOURCE: &str = r#"
fn add_one<dim N>(x: &[N] f32, y: &mut [N] f32) {
    par for i in 0..N {
        y[i] = x[i] + 1.0;
    }
}

fn scale_two<dim N>(y: &[N] f32, z: &mut [N] f32) {
    par for i in 0..N {
        z[i] = y[i] * 2.0;
    }
}
"#;

    const EMPTY_BODY_SOURCE: &str = r#"
fn noop<dim N>(x: &[N] f32, y: &mut [N] f32) {
}
"#;

    pub(super) fn open_test_cpu_device() -> Arc<crate::api::device::DeviceInner> {
        let devices = crate::devices::Devices::discover(&[]).expect("discover devices");
        let store = Arc::new(crate::artifacts::ProgramStore::new(Arc::new(
            crate::artifacts::MemoryStore::default(),
        )));
        devices
            .open_backend_with(
                seismic_lang::registry::BackendName::Cpu,
                crate::artifacts::DeviceOptions {
                    artifacts: Some(store),
                    graph_cost: None,
                },
            )
            .expect("open CPU backend")
    }

    fn build_op_spec_from_source_entry(
        spec: &RegionEntrySourceSpec,
        lifted: Arc<LiftedRegionEntry>,
        regime: RegionDispatchRegime,
    ) -> RegionStepOpSpec {
        let (source, inputs, outputs) =
            prepare_source(spec, lifted).expect("source ports");
        let port_bindings = source.ports.iter().map(|port| port.binding(str::to_owned)).collect();

        RegionStepOpSpec {
            entry_name: source.entry_name.clone(),
            bindings: spec.bindings.clone(),
            bindings_signature: source.bindings_signature.clone(),
            program: source.lifted.lifted.program.clone(),
            port_bindings,
            inputs,
            outputs,
            regime,
            parallel_domain: source.domain,
            barrier_flags: spec.barrier_flags,
            resource_estimate: source.resources,
            shared_input_key: spec.shared_input_key.clone(),
        }
    }

    #[test]
    fn declared_step_preserves_sparse_dependencies_in_entry_order() {
        use super::super::{ComposedStepGraphBuilder, StepLaunchNode, StepNodeId, StepNodeKind};
        use seismic_lang::program::DeviceId;

        let spec = RegionEntrySourceSpec {
            source: "fn pair(a: f32, b: i32) -> (i32, f32) { (b, a) }",
            entry_name: "pair".into(),
            // The graph alone must keep these otherwise fusible siblings separate.
            shared_input_key: Some("siblings".into()),
            ..dummy_entry(None, None)
        };
        let entries = vec![spec; 3];
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 0)));
        let select = |order: &[(u32, Option<u32>)]| {
            let mut builder = ComposedStepGraphBuilder::new();
            for &(id, predecessor) in order {
                builder.add_node(StepLaunchNode {
                    id: StepNodeId(id),
                    name: "pair".into(),
                    device: DeviceId(0),
                    predecessors: predecessor.into_iter().map(StepNodeId).collect(),
                    pdl_eligible: false,
                    kind: StepNodeKind::KernelLaunch {
                        scratch_reads: vec![],
                        scratch_writes: vec![],
                        external_writes: vec![],
                        cascade_groups: vec![],
                        cert_inputs: vec![],
                        lease_transitions: vec![],
                        indirect_grid: (id == 3 || id == 7).then(|| super::super::IndirectGridSpec {
                            command_slot: None,
                            command_param: Some("count".into()),
                            max_grid: [1, 1, 1],
                            producer: predecessor.map(StepNodeId),
                        }),
                    },
                    workload: Default::default(),
                }).unwrap();
            }
            let graph = builder.finalize().unwrap();
            plan_region_entries(
                &entries,
                RowRegime::General,
                1,
                &device,
                &entries[0].precision,
                &BTreeMap::new(),
                Some(&graph),
            )
        };
        let plan = select(&[(90, None), (3, None), (7, Some(90))]).unwrap().plan;
        assert_eq!(plan.regions.len(), 3);
        assert!(plan.cuts.iter().all(|cut| matches!(cut.reason,
            seismic_schedule::planning::partition::PartitionCutReason::SyncOrEventBarrier)));
        assert!(plan.regions[0].predecessors.is_empty());
        assert!(plan.regions[1].predecessors.is_empty());
        assert_eq!(plan.regions[2].predecessors, [0]);

        // This DAG is acyclic, but entry 2 cannot issue before entry 0.
        let err = select(&[(7, Some(90)), (3, None), (90, None)]).err().unwrap();
        assert!(err.to_string().contains("predecessor 2 must precede entry 0"), "{err}");
        let err = select(&[(90, None), (3, None)]).err().unwrap();
        assert!(err.to_string().contains("2 predecessor lists for 3 entries"), "{err}");
    }

    #[test]
    fn result_ports_preserve_checked_leaves_across_repeated_entries() {
        use seismic_lang::precision::ObservableTarget;

        let spec = RegionEntrySourceSpec {
            source: "fn pair(a: f32, b: i32) -> (i32, f32) { (b, a) }",
            entry_name: "pair".into(),
            ..dummy_entry(None, None)
        };
        let entries = [spec.clone(), spec];
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 0)));
        let (regime, _, plan) = plan_for_regime(
            SearchPurpose::default(),
            &entries,
            RowRegime::General,
            1,
            &device,
            &entries[0].precision,
            None,
            &BTreeMap::new(),
            None,
        )
        .expect("plan repeated entries without opening a device");
        let nodes = [0, 1];
        for indices in [&nodes[1..], &nodes[..]] {
            let span =
                compose_source_entries_span(&plan.sources, regime, indices, &[], &device).unwrap();
            assert_eq!(span.composed.external_tensors.len(), 2 * indices.len());
            for (local, &node) in indices.iter().enumerate() {
                let entry = &plan.sources[node].lifted;
                let bindings = &span.region_port_bindings[local];
                assert_eq!(bindings.len(), 2);
                for (i, binding) in bindings.iter().enumerate() {
                    assert_eq!(binding.port_name, result_port_name(i));
                    assert_eq!(binding.local_tensor, entry.lifted.result_tensors[i]);
                    let name = if indices.len() == 1 {
                        result_port_name(i)
                    } else {
                        format!("e{local}_{}", result_port_name(i))
                    };
                    let tensor = span.composed.external_tensors[&name];
                    assert_eq!(
                        binding.target,
                        RegionPortTarget::External { name, is_mut: true }
                    );
                    assert_eq!(
                        span.composed.instances[local].tensor_remap[&binding.local_tensor],
                        tensor
                    );
                    let leaf = ObservableTarget::ResultLeaf(
                        entry.mono_entry.schema.results[i].path.clone(),
                    );
                    let target = ObservableTarget::scoped(local as u64, Some(&leaf));
                    assert_eq!(
                        span.composed.program.provenance.tensor_writes[&tensor.0],
                        [target]
                    );
                }
            }
        }
    }

    const INCREMENT: &str =
        "fn increment(x: &[3] f32) -> [3] f32 { par for i in 0..3 { x[i] + 1.0 } }";

    #[test]
    fn result_ports_reach_the_dispatch_layout_with_caller_precision() {
        use crate::execution::compile::compile_for_device_with_options;
        use crate::execution::dispatch::DispatchTensorSource;
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 0)));
        let options =
            ScheduleProgramOptions::for_device(&device).with_precision(PrecisionContract::Exact);
        let prepared = compile_for_device_with_options(
            INCREMENT,
            "increment",
            &StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
            &device,
            &options,
        )
        .expect("compile a returned tensor without opening a device");
        assert!(prepared.precision().is_exact());
        let layout = prepared.dispatch_layout();
        assert_eq!(layout.tensor_params.len(), 2);
        let output = &layout.tensor_params[1];
        assert!(matches!(output.source, DispatchTensorSource::Result(_)));
        assert_eq!(output.name, result_port_name(0));
        assert_eq!(output.extents, [SymExpr::Const(3)]);
        assert_ne!(
            layout.tensor_params[0].buffer_ordinal,
            output.buffer_ordinal
        );
        let binding = &layout.region_bindings.external_ports[1];
        assert_eq!(binding.orig_port_name, output.name);
        assert_eq!(binding.external_name, output.name);
        assert!(binding.is_mut);
    }

    #[test]
    fn span_generated_slots_never_alias_explicit_wires() {
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 0)));
        let regime = RegionDispatchRegime::General;
        let mut spec = RegionEntrySourceSpec {
            source: INCREMENT,
            entry_name: "increment".into(),
            ..dummy_entry(None, None)
        };
        let lifted = lift_computation_entry_for_region(
            spec.source, &spec.entry_name, &spec.bindings, &spec.precision,
        ).unwrap();
        // Both a crossing and an implicit input precede their namesakes.
        spec.port_wires = vec![(result_port_name(0), RegionPortWire::Intermediate {
            value_id: RegionValueId(19),
            is_producer: true,
            byte_size: 12,
            escaped_external: true,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        })];
        let first = prepare_source(&spec, lifted.clone()).unwrap().0;
        let op0 = build_op_spec_from_source_entry(&spec, lifted.clone(), regime);
        let external = |name: &str, is_mut| RegionPortWire::External {
            name: name.into(),
            is_mut,
            escaped_external: true,
            has_external_state_effect: false,
        };
        spec.port_wires = vec![
            ("x".into(), external("__region_io_0", false)),
            (result_port_name(0), external("e0_x", true)),
        ];
        let second = prepare_source(&spec, lifted.clone()).unwrap().0;
        let op1 = build_op_spec_from_source_entry(&spec, lifted, regime);
        let source = compose_source_entries_span(
            &[first, second], regime, &[0, 1], &[], &device,
        ).unwrap().composed;
        let explicit = compose_op_specs_span(
            &[op0, op1], &[0, 1], &[], &device, &spec.precision,
        ).unwrap();
        for composed in [source.as_ref(), &explicit] {
            let slots = &composed.external_tensors;
            assert_eq!(slots.len(), 4);
            assert_eq!(composed.cache_key.external_slot_incidence.len(), 4);
            for tensor in composed.instances[0].tensor_remap.values() {
                assert_ne!(tensor, &slots["__region_io_0"]);
                assert_ne!(tensor, &slots["e0_x"]);
            }
        }
    }

    #[test]
    fn result_ports_are_writers_on_external_and_internal_wires() {
        let mut spec = RegionEntrySourceSpec {
            source: INCREMENT,
            entry_name: "increment".into(),
            ..dummy_entry(None, None)
        };
        let lifted = lift_computation_entry_for_region(
            spec.source,
            &spec.entry_name,
            &spec.bindings,
            &spec.precision,
        )
        .unwrap();
        let value_id = RegionValueId(9);
        let wire = |is_producer| RegionPortWire::Intermediate {
            value_id,
            is_producer,
            byte_size: 12,
            escaped_external: false,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        };
        spec.port_wires = vec![(result_port_name(0), wire(false))];
        assert!(source_ports(&spec, &lifted).is_err());
        assert!(spec.prepare_contract(&spec.precision).is_err());

        spec.port_wires = vec![(result_port_name(0), wire(true))];
        let (producer, _, writes) = prepare_source(&spec, lifted.clone()).unwrap();
        assert_eq!(writes[0].value_id, Some(value_id));
        assert!(!writes[0].escaped_external);
        spec.port_wires = vec![("x".into(), wire(false))];
        let (consumer, reads, outputs) = prepare_source(&spec, lifted).unwrap();
        assert_eq!(reads[0].value_id, Some(value_id));
        assert!(outputs[0].escaped_external);
        assert_eq!(outputs[0].dtype, DType::F32);

        let sources = [producer, consumer];
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 0)));
        for elided in [&[value_id][..], &[][..]] {
            let span = compose_source_entries_span(
                &sources,
                RegionDispatchRegime::General,
                &[0, 1],
                elided,
                &device,
            )
            .unwrap();
            let write = &span.region_port_bindings[0][1];
            let read = &span.region_port_bindings[1][0];
            let composed = &span.composed;
            let tensor = composed.instances[0].tensor_remap[&write.local_tensor];
            assert_eq!(
                tensor,
                composed.instances[1].tensor_remap[&read.local_tensor]
            );
            if elided.is_empty() {
                assert!(matches!(
                    write.target,
                    RegionPortTarget::External { is_mut: true, .. }
                ));
                assert!(matches!(
                    read.target,
                    RegionPortTarget::External { is_mut: false, .. }
                ));
                assert_eq!(composed.external_tensors.len(), 3);
            } else {
                // SpanBindings bijectively normalizes elided wires to span-local
                // sequential RegionValueId(0), RegionValueId(1), ... so identical
                // repeated layers share `Compositions` cache keys.
                let local_id = RegionValueId(0);
                assert!(matches!(
                    write.target,
                    RegionPortTarget::Intermediate {
                        value_id: id,
                        is_producer: true,
                        ..
                    } if id == local_id
                ));
                assert!(matches!(
                    read.target,
                    RegionPortTarget::Intermediate {
                        value_id: id,
                        is_producer: false,
                        ..
                    } if id == local_id
                ));
                assert_eq!(composed.intermediate_tensors[&local_id], tensor);
                assert_eq!(composed.external_tensors.len(), 2);
            }
        }
    }

    #[test]
    fn offline_build_and_device_formation_use_unified_composed_span_search() {
        let device = open_test_cpu_device();
        let device_spec = device.device_spec();
        let precision = PrecisionContract::default_fidelity_margin();
        let batch_m = 1u32;

        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".to_owned(), 64);

        let entries = vec![
            RegionEntrySourceSpec {
                source: TWO_OP_PIPELINE_SOURCE,
                entry_name: "add_one".to_owned(),
                bindings: bindings.clone(),
                precision: precision.clone(),
                port_wires: vec![
                    (
                        "x".to_owned(),
                        RegionPortWire::External {
                            name: "x_in".to_owned(),
                            is_mut: false,
                            escaped_external: false,
                            has_external_state_effect: false,
                        },
                    ),
                    (
                        "y".to_owned(),
                        RegionPortWire::Intermediate {
                            value_id: RegionValueId(0),
                            is_producer: true,
                            byte_size: 256,
                            escaped_external: false,
                            has_implicit_or_inverse_consumer: false,
                            has_external_state_effect: false,
                        },
                    ),
                ],
                barrier_flags: OpBarrierFlags::default(),
                shared_input_key: None,
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            },
            RegionEntrySourceSpec {
                source: TWO_OP_PIPELINE_SOURCE,
                entry_name: "scale_two".to_owned(),
                bindings: bindings.clone(),
                precision: precision.clone(),
                port_wires: vec![
                    (
                        "y".to_owned(),
                        RegionPortWire::Intermediate {
                            value_id: RegionValueId(0),
                            is_producer: false,
                            byte_size: 256,
                            escaped_external: false,
                            has_implicit_or_inverse_consumer: false,
                            has_external_state_effect: false,
                        },
                    ),
                    (
                        "z".to_owned(),
                        RegionPortWire::External {
                            name: "z_out".to_owned(),
                            is_mut: true,
                            escaped_external: true,
                            has_external_state_effect: false,
                        },
                    ),
                ],
                barrier_flags: OpBarrierFlags::default(),
                shared_input_key: None,
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            },
        ];

        // 1. Device formation route (`build_formed_regions_for_device`).
        let mut formed_cache = FormedRegionCompileCache::default();
        let formed_plan = build_formed_regions_for_device(
            &device,
            &entries,
            RowRegime::Decode,
            batch_m,
            &precision,
            &mut formed_cache,
        )
        .expect("device formation must succeed through unified composed-span search");

        // 2. Offline build route (`RegionStepGraphBuilder::build`).
        let options = RowRegime::Decode.apply_to_options(
            ScheduleProgramOptions::for_device(device_spec)
                .with_precision(precision.clone()),
        );
        let region_regime = RegionDispatchRegime::Decode { batch_m };
        let mut builder = RegionStepGraphBuilder::new();
        for spec in &entries {
            let lifted = lift_computation_entry_for_region(
                spec.source,
                &spec.entry_name,
                &spec.bindings,
                &spec.precision,
            )
            .expect("lift test entry");
            builder.push_op(build_op_spec_from_source_entry(
                spec,
                lifted,
                region_regime,
            ));
        }
        let mut offline_cache = RegionCompileCache::default();
        let offline_plan = builder
            .build(
                device_spec,
                &options,
                &mut offline_cache,
            )
            .expect("offline build must succeed through unified composed-span search");

        // Both routes invoke the exact same `partition_via_composed_frontiers`
        // search and MUST produce identical partition structure, scratch slots,
        // winning alternatives, and origin sub-DAG coverage.
        assert_eq!(offline_plan.regions.len(), formed_plan.regions.len());
        assert_eq!(
            offline_plan.logical_scratch_slots,
            formed_plan.logical_scratch_slots
        );
        for (off_r, dev_r) in offline_plan.regions.iter().zip(formed_plan.regions.iter()) {
            assert_eq!(
                offline_plan.partition_plan().regions[off_r.region_idx],
                formed_plan.partition_plan().regions[dev_r.region_idx],
            );
            assert_eq!(off_r.cache_key, dev_r.cache_key);
            let off_ra = offline_plan
                .search_result
                .winning_region_alternative(off_r.region_idx);
            let dev_ra = formed_plan
                .search_result
                .winning_region_alternative(dev_r.region_idx);
            assert_eq!(off_ra.alternative.physical_spec.id, dev_ra.alternative.physical_spec.id);
            assert_eq!(off_ra.launch_units.len(), off_r.kernel_launch_count());
            assert_eq!(dev_ra.launch_units.len(), dev_r.kernel_launch_count());
            let off_origins: Vec<SourceOrigin> =
                off_ra.origin_sub_dags.iter().map(|s| s.origin).collect();
            let dev_origins: Vec<SourceOrigin> =
                dev_ra.origin_sub_dags.iter().map(|s| s.origin).collect();
            assert_eq!(off_origins, dev_origins);
            assert!(!off_origins.is_empty());
        }
    }

    #[test]
    fn composed_span_search_fails_closed_when_required_op_frontier_fails() {
        let device = open_test_cpu_device();
        let device_spec = device.device_spec();
        let precision = PrecisionContract::default_fidelity_margin();
        let batch_m = 1u32;

        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".to_owned(), 64);

        let empty_entry = RegionEntrySourceSpec {
            source: EMPTY_BODY_SOURCE,
            entry_name: "noop".to_owned(),
            bindings,
            precision: precision.clone(),
            port_wires: vec![],
            barrier_flags: OpBarrierFlags::default(),
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        };

        // Device formation MUST fail closed (never swallow empty/failed frontier).
        let mut formed_cache = FormedRegionCompileCache::default();
        let dev_err = build_formed_regions_for_device(
            &device,
            std::slice::from_ref(&empty_entry),
            RowRegime::Decode,
            batch_m,
            &precision,
            &mut formed_cache,
        );
        assert!(
            dev_err.is_err(),
            "device formation must fail closed when a required op has no feasible frontier"
        );

        // Offline build MUST fail closed identically.
        let lifted = lift_computation_entry_for_region(
            empty_entry.source,
            &empty_entry.entry_name,
            &empty_entry.bindings,
            &empty_entry.precision,
        )
        .expect("lift empty entry");
        let options = RowRegime::Decode.apply_to_options(
            ScheduleProgramOptions::for_device(device_spec)
                .with_precision(precision),
        );
        let mut builder = RegionStepGraphBuilder::new();
        builder.push_op(build_op_spec_from_source_entry(
            &empty_entry,
            lifted,
            RegionDispatchRegime::Decode { batch_m },
        ));
        let mut offline_cache = RegionCompileCache::default();
        let off_err = builder.build(
            device_spec,
            &options,
            &mut offline_cache,
        );
        let off_err = off_err
            .err()
            .expect("offline build must fail closed with PartitionError::NoProviderCoverage");
        assert!(
            matches!(off_err, RegionBuildError::Partition(PartitionError::NoProviderCoverage { .. })),
            "offline build must fail closed with PartitionError::NoProviderCoverage, got: {off_err:?}"
        );
    }

    #[test]
    fn verify_region_alternative_coverage_enforces_external_writes_waits_and_carries() {
        use seismic_loop_ir::compute::{LeaseValId, MemoryEffect, RingId};
        use seismic_loop_ir::{StmtId, WorkDomainId};
        use seismic_schedule::planning::partition::OriginLaunchSubDag;
        use seismic_schedule::planning::plan_graph::{
            OrderedRegionSemantics, ScheduledMap, ScheduledOrderedRegion, OpEffects,
            RegionId, ScheduledOp, StorageAccess,
        };
        use seismic_schedule::planning::protocol::{ProtocolNodeId, ProtocolOp};
        use seismic_schedule::planning::{EntryInstanceId, ValEquiv};

        let precision = PrecisionContract::default_fidelity_margin();
        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".to_owned(), 64);
        let lifted = lift_computation_entry_for_region(
            TWO_OP_PIPELINE_SOURCE,
            "add_one",
            &bindings,
            &precision,
        )
        .expect("lift add_one");
        let program = &lifted.lifted.program;
        let out_tensor = program
            .views
            .iter()
            .find_map(|vd| match vd {
                ViewDecl::Physical {
                    id,
                    role: TensorRole::Output | TensorRole::InOut,
                    ..
                } => Some(*id),
                _ => None,
            })
            .expect("add_one has an external Output tensor");

        let entry = EntryInstanceId(1);
        let write_origin = SourceOrigin {
            entry_instance: entry,
            stmt_id: StmtId(1),
        };
        let wait_origin = SourceOrigin {
            entry_instance: entry,
            stmt_id: StmtId(2),
        };
        let carry_origin = SourceOrigin {
            entry_instance: entry,
            stmt_id: StmtId(3),
        };

        let pg = PlanGraph {
            contract_axes: Default::default(),
            history_tokens: Default::default(),
            scan_visits: Default::default(),
            entry_instance: entry,
            root_region: RegionId(0),
            regions: Vec::new(),
            ops: vec![
                ScheduledOp {
                    origin: write_origin,
                    stmt_id: StmtId(1),
                    region: RegionId(0),
                    domain: WorkDomainId(0),
                    guards: Vec::new(),
                    effects: OpEffects {
                        reads: Vec::new(),
                        writes: vec![StorageAccess {
                            tensor: out_tensor,
                            storage: None,
                            tensor_version: 1,
                            storage_version: 1,
                        }],
                        memory_effect: MemoryEffect::Pure,
                        barrier_epoch: 0,
                    },
                    obligations: vec![OutputObligation::BufferCert {
                        tensor: out_tensor,
                        storage: None,
                    }],
                    kind: ScheduledOpKind::Map(ScheduledMap {
                        origin: write_origin,
                        domain: WorkDomainId(0),
                        memory_effect: MemoryEffect::Pure,
                        exact_required: false,
                        region: RegionId(0),
                        stmt_ids: vec![StmtId(1)],
                        input_tensors: Vec::new(),
                        output_tensors: vec![out_tensor],
                        guards: Vec::new(),
                    }),
                },
                ScheduledOp {
                    origin: wait_origin,
                    stmt_id: StmtId(2),
                    region: RegionId(0),
                    domain: WorkDomainId(0),
                    guards: Vec::new(),
                    effects: OpEffects {
                        reads: Vec::new(),
                        writes: Vec::new(),
                        memory_effect: MemoryEffect::AcqRel,
                        barrier_epoch: 1,
                    },
                    obligations: vec![OutputObligation::LeaseConsume {
                        ring: RingId(0),
                        lease: LeaseValId(0),
                    }],
                    kind: ScheduledOpKind::Protocol {
                        node_id: ProtocolNodeId(0),
                        op: ProtocolOp::RingAwait {
                            ring: RingId(0),
                            lease_in: LeaseValId(0),
                            ready_lease_out: LeaseValId(1),
                            timed_out_lease_out: LeaseValId(2),
                            cancelled_lease_out: LeaseValId(3),
                        },
                    },
                },
                ScheduledOp {
                    origin: carry_origin,
                    stmt_id: StmtId(3),
                    region: RegionId(0),
                    domain: WorkDomainId(0),
                    guards: Vec::new(),
                    effects: OpEffects {
                        reads: Vec::new(),
                        writes: Vec::new(),
                        memory_effect: MemoryEffect::Pure,
                        barrier_epoch: 1,
                    },
                    obligations: Vec::new(),
                    kind: ScheduledOpKind::OrderedRegion(ScheduledOrderedRegion {
                        origin: carry_origin,
                        domain: WorkDomainId(0),
                        memory_effect: MemoryEffect::Pure,
                        exact_required: true,
                        body_region: RegionId(1),
                        stmt_ids: vec![StmtId(3)],
                        input_tensors: Vec::new(),
                        output_tensors: Vec::new(),
                        order_semantics: OrderedRegionSemantics::SequentialFor {
                            axes: Vec::new(),
                            has_ragged_or_dynamic_domain: false,
                        },
                        guards: Vec::new(),
                    }),
                },
            ],
            paired_contractions: Vec::new(),
            protocol_graph: ProtocolGraph {
                nodes: Vec::new(),
                edges: Vec::new(),
                topo_order: Vec::new(),
            },
            val_equiv: ValEquiv::default(),
            proof_obligations: Vec::new(),
        };

        let make_alt = || ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: true,
                elems_per_thread: 4,
                block_threads: 64,
                grid_strided: false,
            }),
            diagnostic_label: "test_alt",
            phases: vec![ExecutionPhaseSpec::single_launch(0, "p0")],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: CandidateEligibility::generic(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: PhysicalCandidateSpec {
                id: "test_cand".to_owned(),
                block_threads: 64,
                subgroup_width: 32,
                estimated_grid: [1, 1, 1],
                smem_bytes: 0,
                regs_per_thread: 16,
                union_tax_extra_regs: 0,
                compute: seismic_schedule::planner::ComputeDemand::vector_fp32(64.0),
                link_us: 0.0,
                global_bytes: 512,
                l2_bytes: 512,
                repeated_read_bytes: 0,
                instruction_demand: Default::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
                launch_count: 1,
            },
        };

        let alt = make_alt();
        let make_unit = |idx: u32, orig: SourceOrigin| ComposedLaunchUnit {
            loaded: None,
            launch_index: idx,
            owned_origins: vec![orig],
            payload: alt.payload.clone(),
            diagnostic_label: "test_alt",
            launch_payload: alt.launch_payloads()[0].clone(),
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            collective_hop_plans: Vec::new(),
        };
        let make_sub = |idx: u32, orig: SourceOrigin| OriginLaunchSubDag {
            origin: orig,
            alternative: alt.clone(),
            launch_indices: vec![idx],
            phase_provenance: Vec::new(),
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
        };

        let valid_ra = RegionAlternative {
            exchange: None,
            alternative: alt.clone(),
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            continuation: ContinuationSignature::global_row_major(
                None,
                16,
                &CandidateEligibility::generic(),
            ),
            effects: EffectBarrierContract {
                max_fence_scope: Some(DerivedFenceScope::Device),
                preserves_exact_order: true,
                has_external_sync: true,
            },
            internal_edges: Vec::new(),
            internal_global_bytes: 0,
            origin_sub_dags: vec![
                make_sub(0, write_origin),
                make_sub(1, wait_origin),
                make_sub(2, carry_origin),
            ],
            launch_units: vec![
                make_unit(0, write_origin),
                make_unit(1, wait_origin),
                make_unit(2, carry_origin),
            ],
        };

        let summary = DemandedCoverageSummary::from_plan_graph(&pg, program);
        assert!(verify_region_alternative_coverage(&summary, &valid_ra).is_ok());

        // Dropping external-write origin MUST fail with typed MissingDemandedOrigin.
        let mut missing_write = valid_ra.clone();
        missing_write.origin_sub_dags.retain(|s| s.origin != write_origin);
        missing_write.launch_units[0].owned_origins.clear();
        let err = verify_region_alternative_coverage(&summary, &missing_write).unwrap_err();
        assert_eq!(
            err,
            CoverageViolation::MissingDemandedOrigin {
                origin: write_origin,
                stmt_id: StmtId(1),
                effect_kind: DemandedEffectKind::ExternalWrite,
            }
        );

        // Dropping wait/protocol origin MUST fail with typed MissingDemandedOrigin.
        let mut missing_wait = valid_ra.clone();
        missing_wait.origin_sub_dags.retain(|s| s.origin != wait_origin);
        missing_wait.launch_units[1].owned_origins.clear();
        let err = verify_region_alternative_coverage(&summary, &missing_wait).unwrap_err();
        assert_eq!(
            err,
            CoverageViolation::MissingDemandedOrigin {
                origin: wait_origin,
                stmt_id: StmtId(2),
                effect_kind: DemandedEffectKind::Wait,
            }
        );

        // Duplicating a wait/publication across two launches under a retained origin MUST fail!
        let mut dup_wait = valid_ra.clone();
        dup_wait.launch_units.push(make_unit(3, wait_origin));
        dup_wait.origin_sub_dags[1].launch_indices.push(3);
        let err = verify_region_alternative_coverage(&summary, &dup_wait).unwrap_err();
        assert_eq!(
            err,
            CoverageViolation::LaunchMultiplicityMismatch {
                origin: wait_origin,
                stmt_id: StmtId(2),
                effect_kind: DemandedEffectKind::Wait,
                expected: 1,
                actual: 2,
            }
        );

        // Dropping a wait protocol node from Protocol topo_order under a retained origin MUST fail!
        let mut dropped_wait_node = valid_ra.clone();
        dropped_wait_node.launch_units[1].payload =
            TypedOpExecutionPayload::OrderedProtocol(OrderedProtocolPayload::Protocol {
                mode: ProtocolExecutionMode::InDispatchHostPoll,
                topo_order: vec![ProtocolNodeId(99)],
            });
        let err = verify_region_alternative_coverage(&summary, &dropped_wait_node).unwrap_err();
        assert_eq!(
            err,
            CoverageViolation::ProtocolNodeMultiplicityMismatch {
                origin: wait_origin,
                stmt_id: StmtId(2),
                effect_kind: DemandedEffectKind::Wait,
                node_id: ProtocolNodeId(0),
                actual: 0,
            }
        );

        // Dropping external sync contract when a wait/protocol op is present MUST fail.
        let mut dropped_sync = valid_ra.clone();
        dropped_sync.effects.has_external_sync = false;
        let err = verify_region_alternative_coverage(&summary, &dropped_sync).unwrap_err();
        assert_eq!(
            err,
            CoverageViolation::MissingExternalSyncContract {
                origin: wait_origin,
                stmt_id: StmtId(2),
                effect_kind: DemandedEffectKind::Wait,
            }
        );

        // Dropping carry/ordered origin MUST fail.
        let mut missing_carry = valid_ra.clone();
        missing_carry.origin_sub_dags.retain(|s| s.origin != carry_origin);
        missing_carry.launch_units[2].owned_origins.clear();
        let err = verify_region_alternative_coverage(&summary, &missing_carry).unwrap_err();
        assert_eq!(
            err,
            CoverageViolation::MissingDemandedOrigin {
                origin: carry_origin,
                stmt_id: StmtId(3),
                effect_kind: DemandedEffectKind::CarryOrdered,
            }
        );

        // Injecting a foreign origin MUST fail.
        let foreign_origin = SourceOrigin {
            entry_instance: entry,
            stmt_id: StmtId(99),
        };
        let mut foreign_ra = valid_ra.clone();
        foreign_ra.launch_units.push(make_unit(3, foreign_origin));
        foreign_ra.origin_sub_dags.push(make_sub(3, foreign_origin));
        let err = verify_region_alternative_coverage(&summary, &foreign_ra).unwrap_err();
        assert_eq!(err, CoverageViolation::ForeignOrigin { origin: foreign_origin });
    }

    const REPEATED_COLLECTIVE_SOURCE: &str = r#"
fn tp_allreduce<dim N>(partial: &[N] f32, out: &mut [N] f32) {
    collective all_reduce(sum, partial, out, scope = multi_gpu);
}
"#;

    #[test]
    fn device_formation_preserves_device_spec_composed_origins_and_mixed_hop_leases_and_rejects_missing_edge() {
        use seismic_schedule::planning::collective::{
            AuthorizedDirectedPath, CollectiveTransport, EndpointPeerOps, HostStagedRoute, HostStagedService,
            TransportCurve,
        };
        use seismic_topology::{
            BackendName as TopoBackendName, ConstraintId, ContentionDomainId, HostNode,
            PhysicalIdentity,
        };

        let dev = open_test_cpu_device();

        let id0 = Identity {
            physical: PhysicalIdentity::Uuid([0x11; 16]),
            backend: TopoBackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let id1 = Identity {
            physical: PhysicalIdentity::Uuid([0x22; 16]),
            backend: TopoBackendName::Cuda,
            driver: "cuda 12080".into(),
        };
        let ordered_ranks = vec![id0.clone(), id1.clone()];
        let root0 = ContentionDomainId::PcieRootComplex(HostNode::Node(0));

        let fit_tc = |alpha_us: f64,
                      bw_gb_s: f64,
                      mech: CollectiveTransport|
         -> TransportCurve {
            TransportCurve {
                mechanism: mech,
                latency_us: alpha_us,
                bandwidth_gb_s: bw_gb_s,
                deterministic_order: true,
            }
        };

        let p2p_tc = fit_tc(4.0, 24.0, CollectiveTransport::DirectP2p);
        let stage_leg_tc = fit_tc(6.0, 20.0, CollectiveTransport::HostStaged);
        let staged_64k = HostStagedRoute {
            service: HostStagedService::Legs { dtoh: stage_leg_tc, htod: stage_leg_tc },
            pinned_buffer_bytes: 64 * 1024,
            buffer_constraints: vec![
                ConstraintId::HostRam,
                ConstraintId::DiscreteHostAperture(id0.physical.clone()),
            ],
            contention_domains: vec![ContentionDomainId::HostMemoryBus, root0.clone()],
        };

        // Asymmetric mixed hops:
        //   id0 -> id1: DirectP2p (no staging lease)
        //   id1 -> id0: HostStaged (64 KiB pinned buffer lease)
        let mut mixed_links = PairwiseLinks::empty();
        mixed_links.insert_authorized_path(AuthorizedDirectedPath {
            from: id0.clone(),
            to: id1.clone(),
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: true,
                atomics: Vec::new(),
            },
            contention_domains: vec![root0.clone()],
            peer_transports: vec![p2p_tc.into()],
            host_staged: None,
        });
        mixed_links.insert_authorized_path(AuthorizedDirectedPath {
            from: id1.clone(),
            to: id0.clone(),
            ops: EndpointPeerOps::default(),
            contention_domains: vec![ContentionDomainId::HostMemoryBus, root0.clone()],
            peer_transports: Vec::new(),
            host_staged: Some(staged_64k),
        });

        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("N".to_owned(), 1024);

        // Two repeated instances of the SAME `tp_allreduce` entry wired in sequence.
        let v_mid = RegionValueId(1);
        let entries = vec![
            RegionEntrySourceSpec {
                source: REPEATED_COLLECTIVE_SOURCE,
                entry_name: "tp_allreduce".to_owned(),
                bindings: bindings.clone(),
                precision: PrecisionContract::default_fidelity_margin(),
                parallel_domain: ParallelDomainSummary::default(),
                barrier_flags: OpBarrierFlags::default(),
                resource_estimate: EntryResourceEstimate::default(),
                shared_input_key: None,
                port_wires: vec![(
                    "out".to_owned(),
                    RegionPortWire::Intermediate {
                        value_id: v_mid,
                        is_producer: true,
                        byte_size: 4096,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                )],
            },
            RegionEntrySourceSpec {
                source: REPEATED_COLLECTIVE_SOURCE,
                entry_name: "tp_allreduce".to_owned(),
                bindings,
                precision: PrecisionContract::default_fidelity_margin(),
                parallel_domain: ParallelDomainSummary::default(),
                barrier_flags: OpBarrierFlags::default(),
                resource_estimate: EntryResourceEstimate::default(),
                shared_input_key: None,
                port_wires: vec![(
                    "partial".to_owned(),
                    RegionPortWire::Intermediate {
                        value_id: v_mid,
                        is_producer: false,
                        byte_size: 4096,
                        escaped_external: false,
                        has_implicit_or_inverse_consumer: false,
                        has_external_state_effect: false,
                    },
                )],
            },
        ];

        // 1. Inspect the emitted code and directed hops without authorizing live execution.
        let mut cache = FormedRegionCompileCache::new();
        let formed = build_formed_regions_for_device_with_context(
            &dev,
            &entries,
            RowRegime::Decode,
            1,
            &PrecisionContract::default_fidelity_margin(),
            ComposedSearchContext {
                history_tokens: None,
                scan_visits: None,
                inspection_target: Some(InspectionTarget::Optimize(dev.device_physics())),
                collective_links: Some(CollectivePlacement::Inspection(&mixed_links, &ordered_ranks)),
            },
            &mut cache,
            None,
        )
        .expect("inspection with authorized mixed-hop links must succeed");

        // Verify both repeated collective instances are realized with exact per-hop plans
        // and staging leases preserved on the winning execution units.
        let winning_execs: Vec<WinningRegionExecution> = formed
            .search_result
            .plan
            .regions
            .iter()
            .map(|g| formed.search_result.winning_execution(g.region_idx))
            .collect();
        let all_collective_units: Vec<&ComposedLaunchUnit> = winning_execs
            .iter()
            .flat_map(|w| w.launch_units.iter())
            .filter(|u| {
                matches!(
                    u.payload,
                    TypedOpExecutionPayload::OrderedProtocol(
                        OrderedProtocolPayload::Collective { .. }
                    )
                )
            })
            .collect();
        assert_eq!(
            all_collective_units.len(),
            2,
            "expected 2 realized collective launch units for repeated-entry collective"
        );
        for unit in &all_collective_units {
            assert_eq!(
                unit.collective_hop_plans.len(),
                2,
                "each collective launch must retain both directed hop plans"
            );
            let hop01 = unit
                .collective_hop_plans
                .iter()
                .find(|h| h.src == id0 && h.dst == id1)
                .expect("must retain id0 -> id1 hop");
            assert_eq!(hop01.transport, CollectiveTransport::DirectP2p);
            assert_eq!(hop01.staging_buffer_bytes, None);

            let hop10 = unit
                .collective_hop_plans
                .iter()
                .find(|h| h.src == id1 && h.dst == id0)
                .expect("must retain id1 -> id0 hop");
            assert_eq!(hop10.transport, CollectiveTransport::HostStaged);
            assert_eq!(hop10.staging_buffer_bytes, Some(64 * 1024));
        }

        // If the two repeated entries fused into one region, their composed `SourceOrigin`s
        // MUST remain distinct (preserving `composed.stmt_origin_map`).
        for w in &winning_execs {
            if w.node_indices.len() == 2 {
                let distinct_entries: HashSet<_> = w
                    .origin_sub_dags
                    .iter()
                    .map(|s| s.origin.entry_instance)
                    .collect();
                assert_eq!(
                    distinct_entries.len(),
                    2,
                    "composed repeated-entry collective must preserve distinct EntryInstanceIds from stmt_origin_map"
                );
            }
        }

        // 2. Remove one directed edge (`id1 -> id0`) and assert fail-closed rejection!
        let mut missing_edge_links = PairwiseLinks::empty();
        missing_edge_links.insert_authorized_path(AuthorizedDirectedPath {
            from: id0.clone(),
            to: id1.clone(),
            ops: EndpointPeerOps {
                peer_copy: true,
                remote_load_store: true,
                atomics: Vec::new(),
            },
            contention_domains: vec![root0],
            peer_transports: vec![p2p_tc.into()],
            host_staged: None,
        });
        let mut cache_err = FormedRegionCompileCache::new();
        let err = build_formed_regions_for_device_with_context(
            &dev,
            &entries,
            RowRegime::Decode,
            1,
            &PrecisionContract::default_fidelity_margin(),
            ComposedSearchContext {
                history_tokens: None,
                scan_visits: None,
                inspection_target: Some(InspectionTarget::Optimize(dev.device_physics())),
                collective_links: Some(CollectivePlacement::Inspection(&missing_edge_links, &ordered_ranks)),
            },
            &mut cache_err,
            None,
        )
        .err()
        .expect("removing directed edge id1 -> id0 MUST fail closed");
        let err_msg = format!("{err}");
        assert!(
            err_msg.contains("NoAdmissibleTransport") || err_msg.contains("infeasible"),
            "expected fail-closed collective transport rejection, got: {err_msg}"
        );
    }

    #[test]
    fn avx2_only_x86_cpu_spec_classifies_x86_64_and_keeps_static_topology_only() {
        use seismic_operand::device_spec::{
            CpuArchKind, DeviceCapabilities, DialectVersionFloor, HardExecutionLimits,
            MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec,
        };
        use seismic_operand::recipe::SubgroupContract;
        use seismic_topology::{HostNode, PhysicalIdentity};

        let limits = HardExecutionLimits {
            max_threads_per_cta: 64,
            max_local_size: [64, 1, 1],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 1,
                max_warps_per_sm: 8,
                max_regs_per_thread: 32,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 0,
            max_static_smem_bytes_per_cta: 0,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        };
        let caps = DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            ..Default::default()
        };
        let hierarchy = OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L1,
                    level_name: "l1".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(32 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(1024 * 1024),
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: Vec::new(),
        };

        let spec = DeviceSpec::try_new(
            PhysicalIdentity::Host {
                machine: "x86_64-avx2-test".into(),
            },
            caps,
            limits,
            DialectVersionFloor::CpuIsa {
                simd_lanes: 8,
                arch: CpuArchKind::X86_64,
            },
            hierarchy,
        )
        .expect("AVX2-only x86_64 CPU must produce a valid DeviceSpec");

        assert_eq!(
            spec.dialect_floor(),
            DialectVersionFloor::CpuIsa {
                simd_lanes: 8,
                arch: CpuArchKind::X86_64
            },
            "AVX2-only x86_64 CPU must be classified as X86_64, never Aarch64"
        );
        assert_eq!(spec.capabilities().subgroup, SubgroupContract::NoSubgroup);
        assert_eq!(spec.cpu_simd_lanes(), Some(8));
        assert!(spec.capabilities().matrix_atoms.is_empty());
        assert!(spec.capabilities().packed_dots.is_empty());

        let l1 = spec
            .hierarchy()
            .memory_levels
            .iter()
            .find(|m| m.role == seismic_operand::MemoryLevelRole::L1)
            .expect("CPU hierarchy must contain l1 level");
        assert_eq!(l1.capacity_bytes, Some(32 * 1024));

        let l2 = spec
            .hierarchy()
            .memory_levels
            .iter()
            .find(|m| m.role == seismic_operand::MemoryLevelRole::L2)
            .expect("CPU hierarchy must contain l2 level");
        assert_eq!(l2.capacity_bytes, Some(1024 * 1024));

        // Opened device spec is cached once immutably per opened DeviceInner.
        let dev = open_test_cpu_device();
        let spec_a = dev.device_spec();
        let spec_b = dev.device_spec();
        assert_eq!(
            spec_a.device_id(),
            dev.topology().physical_device(dev.info().physical()).unwrap().identity()
        );
        assert!(
            Arc::ptr_eq(spec_a, spec_b),
            "device_spec must return the same immutable Arc<DeviceSpec> for an opened device"
        );
    }

    #[test]
    fn repeated_spans_share_only_equivalent_admission() {
        use seismic_measure::pricing::{HistoryTraversal, ObservedHistory};
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let mut entry = RegionEntrySourceSpec {
            source: "fn plus(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 1.0; } }",
            entry_name: "plus".into(),
            ..dummy_entry(None, None)
        };
        entry.barrier_flags.has_sync_or_event_barrier = true;
        let entries = [entry.clone(), entry.clone(), entry];
        let mut admissions = Admissions::default();
        let mut replay = FormationReplay::default();
        let history = BTreeMap::from([(2, ObservedHistory {
            primary: HistoryTraversal::Uniform(3), picked: None,
        })]);
        let _ = plan_for_regime(
            SearchPurpose {
                admissions: Some(&mut admissions),
                replay: Some(&mut replay), loaded: Some(ReportSource::Cold), ..Default::default()
            },
            &entries, RowRegime::Decode, 1, &device, &entries[0].precision, None, &history, None,
        ).unwrap();
        let domain = |i| &replay.spans[&(vec![i], Vec::new())].domain;
        assert!(Arc::ptr_eq(domain(0), domain(1)));
        assert!(!Arc::ptr_eq(domain(0), domain(2)));
        assert!(replay.spans.values().all(|s| !s.pending.is_empty() && s.pending.len() == s.ordinal_entries.len()));

        let selected = admissions.domains.values().flatten().next().unwrap().source.clone();
        retain_static_admissions(&mut admissions, &HashSet::from([&selected.cache_key]));
        assert_eq!(admissions.domains.values().flatten().count(), 1);
        assert_eq!(admissions.composed.len(), 1);
        let mut next = FormationReplay::default();
        let changed = BTreeMap::from([(2, ObservedHistory {
            primary: HistoryTraversal::Uniform(4), picked: None,
        })]);
        let _ = plan_for_regime(
            SearchPurpose {
                admissions: Some(&mut admissions),
                replay: Some(&mut next), loaded: Some(ReportSource::Cold), ..Default::default()
            },
            &entries, RowRegime::Decode, 1, &device, &entries[0].precision, None, &changed, None,
        ).unwrap();
        let new_domain = |i| &next.spans[&(vec![i], Vec::new())].domain;
        assert!(Arc::ptr_eq(domain(0), new_domain(0)));
        assert!(admissions.domains.values().flatten().all(|a| Arc::ptr_eq(&a.source, &selected)));
        assert!(!Arc::ptr_eq(domain(2), new_domain(2)));
        assert!(next.spans.values().all(|s| s.resolved.is_empty() && !s.pending.is_empty() && s.pending.len() == s.ordinal_entries.len()));
        retain_static_admissions(&mut admissions, &HashSet::new());
        assert!(admissions.domains.is_empty() && admissions.composed.is_empty());
        assert!(admissions.plan_graphs.is_empty());
    }

    #[test]
    fn retained_admissions_keep_competing_static_spans_and_revalue_history_plan_graphs() {
        use seismic_measure::pricing::{HistoryTraversal, ObservedHistory};
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let mut op_a = RegionEntrySourceSpec {
            source: "fn add_one(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 1.0; } }",
            entry_name: "add_one".into(),
            ..dummy_entry(None, None)
        };
        let mut op_b = RegionEntrySourceSpec {
            source: "fn add_two(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 2.0; } }",
            entry_name: "add_two".into(),
            ..dummy_entry(None, None)
        };
        let mut op_hist = RegionEntrySourceSpec {
            source: "fn hist_op(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 3.0; } }",
            entry_name: "hist_op".into(),
            ..dummy_entry(None, None)
        };
        // Nodes 0 and 1 are distinct static entries (barrier keeps them separate
        // so both have distinct cache keys; selecting only one simulates a
        // competing non-winning static span). Node 2 carries observed history.
        op_a.barrier_flags.has_sync_or_event_barrier = true;
        op_b.barrier_flags.has_sync_or_event_barrier = true;
        op_hist.barrier_flags.has_sync_or_event_barrier = true;
        let entries = [op_a, op_b, op_hist];

        let mut admissions = Admissions::default();
        let run_step = |admissions: &mut Admissions, kv_len: u32| {
            let mut replay = FormationReplay::default();
            let history = BTreeMap::from([(
                2,
                ObservedHistory {
                    primary: HistoryTraversal::Uniform(kv_len),
                    picked: None,
                },
            )]);
            let _ = plan_for_regime(
                SearchPurpose {
                    admissions: Some(admissions),
                    replay: Some(&mut replay),
                    loaded: Some(ReportSource::Cold),
                    ..Default::default()
                },
                &entries,
                RowRegime::Decode,
                1,
                &device,
                &entries[0].precision,
                None,
                &history,
                None,
            )
            .unwrap();
            replay
        };

        let r4096 = run_step(&mut admissions, 4096);
        let builds_after_4096 = admissions.plan_graph_builds;
        assert_eq!(admissions.plan_graph_hits, 0);
        assert_eq!(admissions.plan_graphs.values().flatten().count(), 1);

        // Retain with ONLY node 0's cache_key in `selected`: node 1 is a competing
        // non-winning static span and MUST still be retained (not evicted!).
        let only_node_0 = admissions
            .domains
            .values()
            .flatten()
            .find(|a| a.history.iter().all(Option::is_none))
            .unwrap()
            .source
            .clone();
        retain_static_admissions(&mut admissions, &HashSet::from([&only_node_0.cache_key]));
        assert_eq!(
            admissions.domains.values().flatten().count(),
            2,
            "both winning and competing non-winning static spans must remain retained"
        );
        assert_eq!(
            admissions.plan_graphs.values().flatten().count(),
            1,
            "history-dependent span must retain its history-independent PlanGraph"
        );

        // Consecutive decode steps 4097 and 4098:
        // - Zero new `build_plan_graph` calls!
        // - Static spans (nodes 0 & 1) hit their exact Arc<VerifiedDomain>.
        // - History-dependent span (node 2) hits RetainedPlanGraph & ComposedRegion
        //   while freshly revaluing its VerifiedDomain at 4097 and 4098.
        let r4097 = run_step(&mut admissions, 4097);
        assert_eq!(
            admissions.plan_graph_builds, builds_after_4096,
            "step 4097 must not rebuild any PlanGraph"
        );
        assert_eq!(
            admissions.plan_graph_hits, 1,
            "step 4097 must fast-revalue history span via RetainedPlanGraph hit"
        );
        assert!(Arc::ptr_eq(
            &r4096.spans[&(vec![0], Vec::new())].domain,
            &r4097.spans[&(vec![0], Vec::new())].domain
        ));
        assert!(Arc::ptr_eq(
            &r4096.spans[&(vec![1], Vec::new())].domain,
            &r4097.spans[&(vec![1], Vec::new())].domain
        ));
        assert!(
            !Arc::ptr_eq(
                &r4096.spans[&(vec![2], Vec::new())].domain,
                &r4097.spans[&(vec![2], Vec::new())].domain
            ),
            "history-dependent span must be freshly revalued at 4097"
        );

        retain_static_admissions(&mut admissions, &HashSet::from([&only_node_0.cache_key]));
        let r4098 = run_step(&mut admissions, 4098);
        assert_eq!(
            admissions.plan_graph_builds, builds_after_4096,
            "step 4098 must not rebuild any PlanGraph"
        );
        assert_eq!(admissions.plan_graph_hits, 2);
        assert!(Arc::ptr_eq(
            &r4096.spans[&(vec![1], Vec::new())].domain,
            &r4098.spans[&(vec![1], Vec::new())].domain
        ));
        assert!(!Arc::ptr_eq(
            &r4097.spans[&(vec![2], Vec::new())].domain,
            &r4098.spans[&(vec![2], Vec::new())].domain
        ));
    }

    #[test]
    fn fast_revaluation_intra_bucket_crossing_and_equal_summary_multi_row_negative_controls() {
        use seismic_lang::program::ConstValue;
        use seismic_lang::types::DType;
        use seismic_measure::pricing::{HistoryTraversal, ObservedHistory};
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let physics = device.calibrate_fixture(|_| Ok(1.0)).expect("calibrated fixture physics");
        let precision = PrecisionContract::default_fidelity_margin();

        let make_entries = |batch_m: u32| -> [RegionEntrySourceSpec<&'static str>; 2] {
            let mut static_op = RegionEntrySourceSpec {
                source: "fn plus_one(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 1.0; } }",
                entry_name: "plus_one".into(),
                precision: precision.clone(),
                ..dummy_entry(None, None)
            };
            static_op.barrier_flags.has_sync_or_event_barrier = true;

            let mut bindings = StagedBindings::default();
            for (name, val) in [
                ("M", batch_m),
                ("T", 1),
                ("P", 8),
                ("S", 16),
                ("I", 32),
                ("KV", 1),
                ("G", 1),
                ("R", 1),
            ] {
                bindings.known_dims.insert(name.into(), val);
            }
            for name in ["A", "K", "V"] {
                bindings.reprs.insert(name.into(), seismic_lang::registry::dense(DType::F16));
            }
            for (name, ty) in [
                ("ROTARY_LAYOUT", "RotaryLayout"),
                ("ROTARY_PLACEMENT", "RotaryPlacement"),
                ("GATE_FN", "GateFunction"),
            ] {
                bindings.consts.insert(
                    name.into(),
                    ConstValue::EnumVariant {
                        enum_name: ty.into(),
                        ordinal: 0,
                    },
                );
            }
            for name in [
                "OUTPUT_ROTARY",
                "STORED_KEY_VALUE",
                "KEY_ROUNDING",
                "INTERLEAVED_GATE",
            ] {
                bindings.consts.insert(name.into(), ConstValue::Bool(name == "INTERLEAVED_GATE"));
            }
            for name in ["fresh_k", "fresh_v", "query_norm", "key_norm", "history_v"] {
                bindings.optional_ports.insert(name.into(), true);
            }
            for name in ["gate", "value_norm", "sinks", "selection", "selected_rows", "selected"] {
                bindings.optional_ports.insert(name.into(), false);
            }
            let mut attn_op = RegionEntrySourceSpec {
                source: include_str!("../../../../engine/kernels/computations/attention.seismic"),
                entry_name: "attention_kv".into(),
                bindings,
                precision: precision.clone(),
                ..dummy_entry(None, None)
            };
            attn_op.barrier_flags.has_sync_or_event_barrier = true;
            [static_op, attn_op]
        };

        let snapshot = |result: &GlobalPartitionSearchResult| {
            let region_digests: Vec<[u8; 32]> = (0..result.region_count)
                .map(|r| proposal_digest(result.winning_region_alternative(r)))
                .collect();
            (
                result.winning_dag.clone(),
                result.winning_cost.clone(),
                result.decision.clone(),
                region_digests,
            )
        };

        let run_plan = |entries: &[RegionEntrySourceSpec<&'static str>; 2],
                        batch_m: u32,
                        traversal: HistoryTraversal,
                        admissions: Option<&mut Admissions>|
         -> GlobalPartitionSearchResult {
            let history = BTreeMap::from([(
                1,
                ObservedHistory {
                    primary: traversal,
                    picked: None,
                },
            )]);
            let (_, _, plan) = plan_for_regime(
                SearchPurpose {
                    admissions,
                    objective: SearchObjective::Optimize,
                    ..Default::default()
                },
                entries,
                RowRegime::Decode,
                batch_m,
                PlanningTarget::Calibrated(&physics),
                &precision,
                None,
                &history,
                None,
            )
            .expect("plan_for_regime on calibrated physics");
            plan.selection.complete().search_result
        };

        let retain_step = |admissions: &mut Admissions| {
            let selected: HashSet<ComposedRegionCacheKey> = admissions
                .domains
                .values()
                .flatten()
                .map(|a| a.source.cache_key.clone())
                .collect();
            let refs: HashSet<&ComposedRegionCacheKey> = selected.iter().collect();
            retain_static_admissions(admissions, &refs);
        };

        // 1. Single-row (dispatch_rows = 1) intra-bucket points 4096 -> 5999 -> 6000 -> 6001:
        // Retained-cache fast revaluation MUST match fresh-cold production selection
        // identically (winning DAG, winning cost, Decision [priced response,
        // unresolved reasons, tie set], and winning region proposal digests) while
        // hitting RetainedPlanGraph with zero new PlanGraph builds.
        let entries_m1 = make_entries(1);
        let mut admissions_m1 = Admissions::default();
        let cold_4096 = run_plan(
            &entries_m1,
            1,
            HistoryTraversal::Uniform(4096),
            Some(&mut admissions_m1),
        );
        retain_step(&mut admissions_m1);
        let builds_m1 = admissions_m1.plan_graph_builds;
        assert_eq!(admissions_m1.plan_graph_hits, 0);

        let fresh_4096_snap = snapshot(&run_plan(&entries_m1, 1, HistoryTraversal::Uniform(4096), None));
        assert_eq!(snapshot(&cold_4096), fresh_4096_snap);

        let mut prev_snap = fresh_4096_snap.clone();
        for (step, n) in [5999u32, 6000, 6001].into_iter().enumerate() {
            let retained = run_plan(
                &entries_m1,
                1,
                HistoryTraversal::Uniform(n),
                Some(&mut admissions_m1),
            );
            retain_step(&mut admissions_m1);
            assert_eq!(
                admissions_m1.plan_graph_builds, builds_m1,
                "step n={n} must reuse RetainedPlanGraph without rebuilding PlanGraph"
            );
            assert_eq!(admissions_m1.plan_graph_hits, step + 1);

            let fresh = run_plan(&entries_m1, 1, HistoryTraversal::Uniform(n), None);
            let retained_snap = snapshot(&retained);
            let fresh_snap = snapshot(&fresh);
            assert_eq!(
                retained_snap, fresh_snap,
                "retained fast revaluation at n={n} must match fresh cold selection bit-for-bit"
            );
            // Negative control: feeding a stale history MUST fail the retained-vs-fresh comparison.
            assert_ne!(
                retained_snap, fresh_4096_snap,
                "stale n=4096 valuation must not match live n={n} valuation"
            );
            assert_ne!(
                retained_snap, prev_snap,
                "adjacent intra-bucket points must revalue distinctly at n={n}"
            );
            prev_snap = retained_snap;
        }

        // 2. Actual 3-row (dispatch_rows = 3) equal-summary different-tail histories
        // [8, 8, 2] vs [8, 5, 5] (identical max=8, sum=18, rows=3):
        // Retained-cache fast revaluation MUST NOT collapse [8, 8, 2] and [8, 5, 5]
        // in admissions.domains (RetainedPlanGraph hit proves domains missed on exact
        // per-row history equality), MUST match fresh-cold selection identically on
        // both, and MUST reject stale [4, 4, 4] history.
        let entries_m3 = make_entries(3);
        let mut admissions_m3 = Admissions::default();
        let skewed = HistoryTraversal::PerRow(Arc::from([8u32, 8, 2]));
        let balanced = HistoryTraversal::PerRow(Arc::from([8u32, 5, 5]));
        let stale_444 = HistoryTraversal::PerRow(Arc::from([4u32, 4, 4]));

        let retained_skewed = run_plan(&entries_m3, 3, skewed.clone(), Some(&mut admissions_m3));
        retain_step(&mut admissions_m3);
        let builds_m3 = admissions_m3.plan_graph_builds;
        assert_eq!(admissions_m3.plan_graph_hits, 0);
        let fresh_skewed = run_plan(&entries_m3, 3, skewed, None);
        assert_eq!(
            snapshot(&retained_skewed),
            snapshot(&fresh_skewed),
            "retained 3-row [8, 8, 2] must match fresh cold selection"
        );

        let retained_balanced = run_plan(&entries_m3, 3, balanced.clone(), Some(&mut admissions_m3));
        retain_step(&mut admissions_m3);
        assert_eq!(
            admissions_m3.plan_graph_builds, builds_m3,
            "3-row [8, 5, 5] must reuse RetainedPlanGraph without rebuilding PlanGraph"
        );
        assert_eq!(
            admissions_m3.plan_graph_hits, 1,
            "[8, 5, 5] must miss admissions.domains (never collapsed with [8, 8, 2]) and fast-revalue via RetainedPlanGraph"
        );
        let fresh_balanced = run_plan(&entries_m3, 3, balanced, None);
        let retained_balanced_snap = snapshot(&retained_balanced);
        assert_eq!(
            retained_balanced_snap,
            snapshot(&fresh_balanced),
            "retained 3-row [8, 5, 5] must match fresh cold selection"
        );

        let fresh_stale_444_snap = snapshot(&run_plan(&entries_m3, 3, stale_444, None));
        assert_ne!(
            retained_balanced_snap, fresh_stale_444_snap,
            "stale 3-row [4, 4, 4] history must fail retained-vs-fresh comparison against [8, 5, 5]"
        );
    }

    #[test]
    fn retained_plan_graph_distinguishes_scan_visits_from_kv_history_and_revalues_ragged_profiles() {
        use seismic_measure::pricing::{HistoryTraversal, ObservedHistory, RecurrentScanVisits};
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let physics = device.calibrate_fixture(|_| Ok(1.0)).unwrap();

        let mut static_op = RegionEntrySourceSpec {
            source: "fn add_one(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 1.0; } }",
            entry_name: "add_one".into(),
            ..dummy_entry(None, None)
        };
        let mut hist_op = RegionEntrySourceSpec {
            source: "fn kv_op(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 2.0; } }",
            entry_name: "kv_op".into(),
            ..dummy_entry(None, None)
        };
        let mut scan_op = RegionEntrySourceSpec {
            source: "fn scan_op(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 3.0; } }",
            entry_name: "scan_op".into(),
            ..dummy_entry(None, None)
        };
        static_op.barrier_flags.has_sync_or_event_barrier = true;
        hist_op.barrier_flags.has_sync_or_event_barrier = true;
        scan_op.barrier_flags.has_sync_or_event_barrier = true;
        let entries = [static_op, hist_op, scan_op];

        let kv_64 = BTreeMap::from([(
            1,
            ObservedHistory {
                primary: HistoryTraversal::Uniform(64),
                picked: None,
            },
        )]);

        let skewed_offsets: &[u64] = &[0, 64, 64, 80];
        let reversed_offsets: &[u64] = &[0, 16, 16, 80];
        let balanced_offsets: &[u64] = &[0, 40, 80];
        let skewed =
            extract_scan_visits_from_offsets(&BTreeMap::from([(2, skewed_offsets)])).unwrap();
        let reversed =
            extract_scan_visits_from_offsets(&BTreeMap::from([(2, reversed_offsets)])).unwrap();
        let balanced =
            extract_scan_visits_from_offsets(&BTreeMap::from([(2, balanced_offsets)])).unwrap();
        assert_eq!(skewed[&2].as_slice(), &[64, 0, 16]);
        assert_eq!(reversed[&2].as_slice(), &[16, 0, 64]);
        assert_eq!(balanced[&2].as_slice(), &[40, 40]);

        // Digest separation: ObservedHistory vs RecurrentScanVisits at the same node index.
        let kv_same_nums = BTreeMap::from([(
            2,
            ObservedHistory {
                primary: HistoryTraversal::PerRow(Arc::from([64, 0, 16])),
                picked: None,
            },
        )]);
        assert_ne!(
            scoped_workload_digest([7; 32], &[2], &kv_same_nums, &BTreeMap::new()),
            scoped_workload_digest([7; 32], &[2], &BTreeMap::new(), &skewed),
            "RecurrentScanVisits and ObservedHistory must stay domain-separated"
        );
        assert_ne!(
            scoped_workload_digest([7; 32], &[2], &BTreeMap::new(), &skewed),
            scoped_workload_digest([7; 32], &[2], &BTreeMap::new(), &reversed),
            "reordered ragged segment profiles must produce distinct region digests"
        );
        assert_ne!(
            scoped_workload_digest([7; 32], &[2], &BTreeMap::new(), &skewed),
            scoped_workload_digest([7; 32], &[2], &BTreeMap::new(), &balanced),
            "zero-length + skewed profile must not collapse with equal-total balanced profile"
        );

        let mut admissions = Admissions::default();
        let run_step = |admissions: &mut Admissions,
                        history: &BTreeMap<usize, ObservedHistory>,
                        visits: &BTreeMap<usize, RecurrentScanVisits>| {
            let mut replay = FormationReplay::default();
            let _ = plan_for_regime_with_scan_visits(
                SearchPurpose {
                    admissions: Some(admissions),
                    replay: Some(&mut replay),
                    loaded: Some(ReportSource::Cold),
                    ..Default::default()
                },
                &entries,
                RowRegime::Decode,
                1,
                &physics,
                &entries[0].precision,
                None,
                history,
                visits,
                None,
            )
            .unwrap();
            replay
        };

        let r_skewed = run_step(&mut admissions, &kv_64, &skewed);
        let builds_after_first = admissions.plan_graph_builds;
        assert_eq!(admissions.plan_graph_hits, 0);
        assert_eq!(
            admissions.plan_graphs.values().flatten().count(),
            2,
            "both KV-history span and scan-visit span must retain PlanGraphs"
        );

        let static_key = admissions
            .domains
            .values()
            .flatten()
            .find(|a| {
                a.history.iter().all(Option::is_none) && a.scan_visits.iter().all(Option::is_none)
            })
            .unwrap()
            .source
            .clone();
        retain_static_admissions(&mut admissions, &HashSet::from([&static_key.cache_key]));
        assert_eq!(
            admissions.domains.values().flatten().count(),
            1,
            "only the static span (neither history nor scan_visits) remains in retained static domains"
        );
        assert_eq!(admissions.plan_graphs.values().flatten().count(), 2);

        // Step 2: Reordered scan visits `[16, 0, 64]` with identical KV history.
        // Static span reuses Arc<VerifiedDomain>; scan span hits RetainedPlanGraph
        // and freshly revalues (never collapses with `[64, 0, 16]`).
        let r_reversed = run_step(&mut admissions, &kv_64, &reversed);
        assert_eq!(admissions.plan_graph_builds, builds_after_first);
        assert!(admissions.plan_graph_hits >= 2);
        assert!(Arc::ptr_eq(
            &r_skewed.spans[&(vec![0], Vec::new())].domain,
            &r_reversed.spans[&(vec![0], Vec::new())].domain
        ));
        assert!(
            !Arc::ptr_eq(
                &r_skewed.spans[&(vec![2], Vec::new())].domain,
                &r_reversed.spans[&(vec![2], Vec::new())].domain
            ),
            "reordered scan_visits [16, 0, 64] must invalidate [64, 0, 16] domain"
        );

        // Step 3: Balanced `[40, 40]` (same total 80 steps, no zero-length segment).
        retain_static_admissions(&mut admissions, &HashSet::from([&static_key.cache_key]));
        let r_balanced = run_step(&mut admissions, &kv_64, &balanced);
        assert_eq!(admissions.plan_graph_builds, builds_after_first);
        assert!(
            !Arc::ptr_eq(
                &r_reversed.spans[&(vec![2], Vec::new())].domain,
                &r_balanced.spans[&(vec![2], Vec::new())].domain
            ),
            "balanced [40, 40] must not collapse with skewed [16, 0, 64]"
        );

        // Out-of-bounds node index in scan_visits must fail closed.
        let bad_node =
            extract_scan_visits_from_offsets(&BTreeMap::from([(99, skewed_offsets)])).unwrap();
        let err = plan_for_regime_with_scan_visits(
            SearchPurpose::default(),
            &entries,
            RowRegime::Decode,
            1,
            &physics,
            &entries[0].precision,
            None,
            &BTreeMap::new(),
            &bad_node,
            None,
        );
        assert!(err.is_err(), "absent scan_visits source node must fail closed");
    }

    #[test]
    fn history_is_scoped_to_each_composed_origin() {
        let key = |nodes: &[usize], history: &[(usize, u32)]| {
            use seismic_measure::pricing::{HistoryTraversal, ObservedHistory};
            scoped_history_digest([1; 32], nodes, &history.iter().map(|&(idx, n)| (
                idx, ObservedHistory { primary: HistoryTraversal::Uniform(n), picked: None },
            )).collect())
        };
        assert_ne!(key(&[1, 2], &[]), key(&[1, 2], &[(1, 0)]));
        assert_ne!(key(&[1, 2], &[(1, 2)]), key(&[1, 2], &[(2, 2)]));
        assert_ne!(key(&[1, 2], &[(1, 2)]), key(&[1, 2], &[(1, 3)]));
        assert_eq!(key(&[1, 2], &[(1, 2)]), key(&[3, 4], &[(3, 2), (8, 4)]));
    }

    #[test]
    fn formed_regions_are_local_to_one_open_instance_and_formation_mode() {
        let region = [7; 32];
        let live = formed_region_digest(region, 1, false, false);
        assert_ne!(live, formed_region_digest(region, 1, false, true));
        assert_ne!(live, formed_region_digest(region, 2, false, false));
        assert_ne!(live, formed_region_digest(region, 1, true, false));
        assert_ne!(live, formed_region_digest([8; 32], 1, false, false));
        assert_eq!(live, formed_region_digest(region, 1, false, false));
    }

    #[test]
    fn two_vulkan_contexts_differing_in_max_param_bytes_produce_distinct_legality_keys_and_enforce_limits() {
        use crate::compile_cache::hash_device_spec_legality;
        use seismic_operand::device_spec::{
            DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, LaunchLimitViolation,
            LaunchResourceRequest, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec,
            RegisterDemand,
        };
        use seismic_operand::recipe::SubgroupContract;
        use seismic_topology::{HostNode, PhysicalIdentity};

        let make_vk_spec = |max_param_bytes: u32| -> DeviceSpec {
            let caps = DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                ..Default::default()
            };
            let limits = HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 65536,
                max_static_smem_bytes_per_cta: 65536,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            };
            let hierarchy = OnChipHierarchySpec {
                memory_levels: vec![MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(65536),
                    shared_pool_id: None,
                }],
                shared_pools: Vec::new(),
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: Vec::new(),
            };
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0xAA; 16]),
                caps,
                limits,
                DialectVersionFloor::VulkanSpirv {
                    api_major: 1,
                    api_minor: 3,
                    spirv_major: 1,
                    spirv_minor: 6,
                },
                hierarchy,
            )
            .expect("Vulkan DeviceSpec must be valid")
        };

        let spec_128 = make_vk_spec(128);
        let spec_256 = make_vk_spec(256);

        assert_eq!(spec_128.limits().max_param_bytes, 128);
        assert_eq!(spec_256.limits().max_param_bytes, 256);
        assert_eq!(
            spec_128.dialect_floor(),
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            }
        );
        assert_ne!(
            spec_128.legality_key(),
            spec_256.legality_key(),
            "contexts differing in max_param_bytes must produce distinct DeviceLegalityKeys"
        );
        assert_ne!(
            hash_device_spec_legality(&spec_128),
            hash_device_spec_legality(&spec_256),
            "contexts differing in max_param_bytes must produce distinct legality digests"
        );

        let req_192 = LaunchResourceRequest {
            local_size: [64, 1, 1],
            grid_dim: [1, 1, 1],
            static_smem_bytes_per_cta: 0,
            dynamic_smem_bytes_per_cta: 0,
            param_bytes: 192,
            regs_per_thread: RegisterDemand::PreEmissionEstimate(32),
            buffer_alignment_bytes: Some(16),
            requires_in_dispatch_host_poll: false,
            pinned_subgroup_size: None,
            require_full_subgroups: false,
        };
        assert_eq!(
            spec_128.check_launch_limits(&req_192),
            Err(LaunchLimitViolation::ParamBytesExceeded {
                requested: 192,
                max: 128,
            }),
            "128B push-constant context must reject a 192B launch"
        );
        assert!(
            spec_256.check_launch_limits(&req_192).is_ok(),
            "256B push-constant context must admit a 192B launch"
        );

        let smem = spec_128
            .hierarchy()
            .memory_levels
            .iter()
            .find(|m| m.role == seismic_operand::MemoryLevelRole::Workgroup)
            .expect("Vulkan hierarchy must include smem");
        assert_eq!(smem.capacity_bytes, Some(65536));
    }

    #[test]
    fn shared_launch_per_origin_phase_provenance_passes_3_plus_1_and_rejects_missing_or_duplicate()
    {
        use seismic_loop_ir::compute::EntryInstanceId;
        use seismic_schedule::planner::{CandidateEligibility, PhysicalCandidateSpec};
        use seismic_schedule::scratch::LaunchLocalSmemLayout;
        use seismic_schedule::planning::partition::{
            ComposedLaunchUnit, OriginLaunchSubDag, OriginPhaseProvenance, RegionAlternative,
        };
        use seismic_schedule::planning::providers::contract_map::ContractForm;
        use seismic_schedule::planning::providers::{
            ContinuationSignature, ContractMapPayload, EffectBarrierContract,
            ExecutableAlternative, ExecutionPhaseSpec, LaunchPayloadSpec, TypedOpExecutionPayload,
        };

        let orig_primary = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(14),
        };
        let orig_secondary = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(15),
        };

        let spec = PhysicalCandidateSpec {
            id: "shared_3phase".to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [8, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32(1e6),
            link_us: 0.0,
            global_bytes: 4096,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
            launch_count: 1,
        };
        let elig = CandidateEligibility::generic();

        let primary_phases = vec![
            ExecutionPhaseSpec::single_launch(0, "stage"),
            ExecutionPhaseSpec::single_launch(1, "mma"),
            ExecutionPhaseSpec::single_launch(2, "epilogue"),
        ];
        let secondary_phases = vec![ExecutionPhaseSpec::single_launch(0, "map_store")];

        let primary_alt = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(
                ContractMapPayload::ContractExactSerial {
                    form: ContractForm::Dense2D,
                    block_threads: 128,
                },
            ),
            diagnostic_label: "primary_3phase",
            physical_spec: spec.clone(),
            phases: primary_phases.clone(),
            local_temps: Vec::new(),
            selected_planes: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            eligibility: elig.clone(),
        };
        let secondary_alt = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: true,
                elems_per_thread: 4,
                block_threads: 128,
                grid_strided: false,
            }),
            diagnostic_label: "secondary_1phase",
            physical_spec: spec.clone(),
            phases: secondary_phases,
            local_temps: Vec::new(),
            selected_planes: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            eligibility: elig.clone(),
        };

        let shared_unit = ComposedLaunchUnit {
            loaded: None,
            launch_index: 0,
            owned_origins: vec![orig_primary, orig_secondary],
            payload: primary_alt.payload.clone(),
            diagnostic_label: "primary_3phase",
            launch_payload: LaunchPayloadSpec {
                launch_index: 0,
                physical_spec: spec,
                phases: primary_phases,
            },
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            collective_hop_plans: Vec::new(),
        };

        let primary_sub = OriginLaunchSubDag {
            origin: orig_primary,
            alternative: primary_alt.clone(),
            launch_indices: vec![0],
            phase_provenance: vec![
                OriginPhaseProvenance {
                    local_launch_index: 0,
                    local_phase_index: 0,
                    physical_launch_index: 0,
                    physical_phase_index: 0,
                },
                OriginPhaseProvenance {
                    local_launch_index: 0,
                    local_phase_index: 1,
                    physical_launch_index: 0,
                    physical_phase_index: 1,
                },
                OriginPhaseProvenance {
                    local_launch_index: 0,
                    local_phase_index: 2,
                    physical_launch_index: 0,
                    physical_phase_index: 2,
                },
            ],
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
        };
        let secondary_sub_ok = OriginLaunchSubDag {
            origin: orig_secondary,
            alternative: secondary_alt.clone(),
            launch_indices: vec![0],
            phase_provenance: vec![OriginPhaseProvenance {
                local_launch_index: 0,
                local_phase_index: 0,
                physical_launch_index: 0,
                physical_phase_index: 2,
            }],
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
        };

        let summary = DemandedCoverageSummary {
            ops: vec![
                DemandedOpSummary {
                    origin: orig_primary,
                    stmt_id: StmtId(14),
                    effect_kind: DemandedEffectKind::ExternalWrite,
                    protocol_node: None,
                },
                DemandedOpSummary {
                    origin: orig_secondary,
                    stmt_id: StmtId(15),
                    effect_kind: DemandedEffectKind::ExternalWrite,
                    protocol_node: None,
                },
            ],
        };

        let make_ra = |sec_sub: OriginLaunchSubDag| RegionAlternative {
            exchange: None,
            alternative: primary_alt.clone(),
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            continuation: ContinuationSignature::global_row_major(None, 16, &elig),
            effects: EffectBarrierContract::from_fences(&[], false, false),
            internal_edges: Vec::new(),
            internal_global_bytes: 0,
            origin_sub_dags: vec![primary_sub.clone(), sec_sub],
            launch_units: vec![shared_unit.clone()],
        };

        // 1. Valid 3-phase primary + 1-phase secondary sharing a 3-phase launch -> PASS.
        verify_region_alternative_coverage(&summary, &make_ra(secondary_sub_ok.clone()))
            .expect("3-phase primary + 1-phase secondary with exact 1-to-1 provenance must pass");

        // 2. Missing secondary phase provenance (total physical phases still 3!) -> FAIL CLOSED.
        let mut sec_missing = secondary_sub_ok.clone();
        sec_missing.phase_provenance.clear();
        let err_missing = verify_region_alternative_coverage(&summary, &make_ra(sec_missing))
            .expect_err("missing secondary phase provenance must fail closed even with 3 total physical phases");
        assert!(
            matches!(
                err_missing,
                CoverageViolation::PhaseMultiplicityMismatch {
                    origin,
                    expected: 1,
                    actual: 0,
                    ..
                } if origin == orig_secondary
            ),
            "expected PhaseMultiplicityMismatch(1, 0), got: {err_missing:?}"
        );

        // 3. Duplicate secondary phase provenance (total physical phases still 3!) -> FAIL CLOSED.
        let mut sec_dup = secondary_sub_ok;
        sec_dup.phase_provenance.push(OriginPhaseProvenance {
            local_launch_index: 0,
            local_phase_index: 0,
            physical_launch_index: 0,
            physical_phase_index: 1,
        });
        let err_dup = verify_region_alternative_coverage(&summary, &make_ra(sec_dup))
            .expect_err("duplicate secondary phase provenance must fail closed even with 3 total physical phases");
        assert!(
            matches!(
                err_dup,
                CoverageViolation::PhaseMultiplicityMismatch {
                    origin,
                    expected: 1,
                    actual: 2,
                    ..
                } if origin == orig_secondary
            ),
            "expected PhaseMultiplicityMismatch(1, 2), got: {err_dup:?}"
        );
    }

    #[test]
    fn verify_coverage_rejects_duplicate_external_write_across_two_launch_split_kv_and_accepts_merge_launch_only() {
        use seismic_loop_ir::compute::EntryInstanceId;
        use seismic_schedule::planner::{CandidateEligibility, PhysicalCandidateSpec};
        use seismic_schedule::scratch::LaunchLocalSmemLayout;
        use seismic_schedule::planning::partition::{
            ComposedLaunchUnit, OriginLaunchSubDag, OriginPhaseProvenance, RegionAlternative,
        };
        use seismic_schedule::planning::providers::reduce_attention::DecodeAttentionConfig;
        use seismic_schedule::planning::providers::{
            ContinuationSignature, ContractMapPayload, EffectBarrierContract,
            ExecutableAlternative, ExecutionPhaseSpec, LaunchPayloadSpec, ReduceAttentionPayload,
            TypedOpExecutionPayload,
        };

        let orig_split_kv = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(102),
        };
        let orig_ext_write = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(104),
        };

        let summary = DemandedCoverageSummary {
            ops: vec![
                DemandedOpSummary {
                    origin: orig_split_kv,
                    stmt_id: StmtId(102),
                    effect_kind: DemandedEffectKind::Compute,
                    protocol_node: None,
                },
                DemandedOpSummary {
                    origin: orig_ext_write,
                    stmt_id: StmtId(102),
                    effect_kind: DemandedEffectKind::ExternalWrite,
                    protocol_node: None,
                },
            ],
        };

        let partial_spec = PhysicalCandidateSpec {
            id: "decode_split_kv_partial".to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [64, 1, 1],
            smem_bytes: 4096,
            regs_per_thread: 48,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32(16384.0),
            link_us: 0.0,
            global_bytes: 8192,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(1),
            launch_count: 1,
        };
        let merge_spec = PhysicalCandidateSpec {
            id: "decode_split_kv_merge".to_string(),
            block_threads: 32,
            subgroup_width: 32,
            estimated_grid: [16, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 24,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::vector_fp32(1024.0),
            link_us: 0.0,
            global_bytes: 2048,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: seismic_schedule::planner::EventDemand::Exact(0),
            launch_count: 1,
        };
        let split_kv_payload = TypedOpExecutionPayload::ReduceAttention(
            ReduceAttentionPayload::DecodeSplitKv(DecodeAttentionConfig {
                w_cap: Some(256),
                g_tile: 1,
                sg_width: 32,
                num_sg: 4,
                split_count: 4,
                execution: seismic_schedule::planning::providers::reduce_attention::DecodeExecution::RegisterSplit(
                    seismic_schedule::OnlineSoftmaxDecodePlan::derive(Some(256), Some(1), 128, 32, 4, true).unwrap(),
                ),
            }),
        );
        let split_kv_alt = ExecutableAlternative {
            payload: split_kv_payload.clone(),
            diagnostic_label: "reduce_attention_decode_split_kv",
            physical_spec: partial_spec.clone(),
            phases: vec![
                ExecutionPhaseSpec::launch(0, "decode_split_kv_partial", partial_spec.clone()),
                ExecutionPhaseSpec::launch(1, "decode_split_kv_merge", merge_spec.clone()),
            ],
            local_temps: Vec::new(),
            selected_planes: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            eligibility: CandidateEligibility::generic(),
        };
        let ext_write_alt = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                vectorized: false,
                elems_per_thread: 1,
                block_threads: 32,
                grid_strided: false,
            }),
            diagnostic_label: "movement_scalar_exec",
            physical_spec: merge_spec.clone(),
            phases: vec![ExecutionPhaseSpec::single_launch(0, "movement_scalar_exec")],
            local_temps: Vec::new(),
            selected_planes: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            eligibility: CandidateEligibility::generic(),
        };

        let make_unit = |launch_index: u32,
                         spec: PhysicalCandidateSpec,
                         label: &'static str,
                         owned_origins: Vec<SourceOrigin>| ComposedLaunchUnit {
            loaded: None,
            launch_index,
            owned_origins,
            payload: split_kv_payload.clone(),
            diagnostic_label: "reduce_attention_decode_split_kv",
            launch_payload: LaunchPayloadSpec {
                launch_index,
                physical_spec: spec.clone(),
                phases: vec![ExecutionPhaseSpec::launch(launch_index, label, spec)],
            },
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            collective_hop_plans: Vec::new(),
        };

        let split_kv_sub = OriginLaunchSubDag {
            origin: orig_split_kv,
            alternative: split_kv_alt.clone(),
            launch_indices: vec![0, 1],
            phase_provenance: vec![
                OriginPhaseProvenance {
                    local_launch_index: 0,
                    local_phase_index: 0,
                    physical_launch_index: 0,
                    physical_phase_index: 0,
                },
                OriginPhaseProvenance {
                    local_launch_index: 1,
                    local_phase_index: 0,
                    physical_launch_index: 1,
                    physical_phase_index: 0,
                },
            ],
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
        };

        // 1. Broken duplicate-write topology (external write broadcast to both launches 0 & 1) -> MUST FAIL.
        let broken_ra = RegionAlternative {
            exchange: None,
            alternative: split_kv_alt.clone(),
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            continuation: ContinuationSignature::global_row_major(
                None,
                16,
                &CandidateEligibility::generic(),
            ),
            effects: EffectBarrierContract::from_fences(&[], false, false),
            internal_edges: Vec::new(),
            internal_global_bytes: 0,
            origin_sub_dags: vec![
                split_kv_sub.clone(),
                OriginLaunchSubDag {
                    origin: orig_ext_write,
                    alternative: ext_write_alt.clone(),
                    launch_indices: vec![0, 1],
                    phase_provenance: vec![OriginPhaseProvenance {
                        local_launch_index: 0,
                        local_phase_index: 0,
                        physical_launch_index: 0,
                        physical_phase_index: 0,
                    }],
                    local_layout: LaunchLocalSmemLayout::default(),
                    derived_fences: Vec::new(),
                },
            ],
            launch_units: vec![
                make_unit(
                    0,
                    partial_spec.clone(),
                    "decode_split_kv_partial",
                    vec![orig_split_kv, orig_ext_write],
                ),
                make_unit(
                    1,
                    merge_spec.clone(),
                    "decode_split_kv_merge",
                    vec![orig_split_kv, orig_ext_write],
                ),
            ],
        };
        let err = verify_region_alternative_coverage(&summary, &broken_ra)
            .expect_err("duplicate external write across 2 launches must fail closed");
        assert_eq!(
            err,
            CoverageViolation::LaunchMultiplicityMismatch {
                origin: orig_ext_write,
                stmt_id: StmtId(102),
                effect_kind: DemandedEffectKind::ExternalWrite,
                expected: 1,
                actual: 2,
            }
        );

        // 2. Fixed topology (external write owned ONLY by merge launch 1) -> MUST PASS.
        let fixed_ra = RegionAlternative {
            exchange: None,
            alternative: split_kv_alt,
            local_layout: LaunchLocalSmemLayout::default(),
            derived_fences: Vec::new(),
            continuation: ContinuationSignature::global_row_major(
                None,
                16,
                &CandidateEligibility::generic(),
            ),
            effects: EffectBarrierContract::from_fences(&[], false, false),
            internal_edges: Vec::new(),
            internal_global_bytes: 0,
            origin_sub_dags: vec![
                split_kv_sub,
                OriginLaunchSubDag {
                    origin: orig_ext_write,
                    alternative: ext_write_alt,
                    launch_indices: vec![1],
                    phase_provenance: vec![OriginPhaseProvenance {
                        local_launch_index: 0,
                        local_phase_index: 0,
                        physical_launch_index: 1,
                        physical_phase_index: 0,
                    }],
                    local_layout: LaunchLocalSmemLayout::default(),
                    derived_fences: Vec::new(),
                },
            ],
            launch_units: vec![
                make_unit(
                    0,
                    partial_spec,
                    "decode_split_kv_partial",
                    vec![orig_split_kv],
                ),
                make_unit(
                    1,
                    merge_spec,
                    "decode_split_kv_merge",
                    vec![orig_split_kv, orig_ext_write],
                ),
            ],
        };
        verify_region_alternative_coverage(&summary, &fixed_ra)
            .expect("2-launch split-KV primary + 1-launch merge-only external write must pass");
    }

    #[test]
    fn routed_select_streamed_decode_sm120_passes_realization_legality() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry;
        use seismic_lang::program::{
            check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
        };
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
            OnChipHierarchySpec, PhysicalIdentity, StorageCapabilities, SubgroupContract,
            SubgroupOps,
        };
        use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
        use seismic_schedule::planning::partition::propose_plan_graph_alternatives_for_device_spec;
        use seismic_schedule::planning::region_compose::{
            compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
        };
        use seismic_schedule::ScheduleProgramOptions;

        use crate::execution::compile::{verify_region_alternative_realization_legality, RowRegime};

        let source = include_str!("../../../../engine/kernels/computations/routed.seismic");
        let ast = parse_module(source).expect("parse routed.seismic");
        let checked = check_module(source, &ast).expect("check routed.seismic");

        let f32_r = registry::representation("f32").expect("f32");
        let bf16_r = registry::representation("bf16").expect("bf16");
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), bf16_r);
        bindings.reprs.insert("NW".into(), f32_r);
        bindings.reprs.insert("RNW".into(), f32_r);
        bindings.reprs.insert("RW".into(), bf16_r);
        bindings.reprs.insert("SG".into(), bf16_r);
        bindings.reprs.insert("SU".into(), bf16_r);
        bindings.reprs.insert("SD".into(), bf16_r);
        bindings.consts.insert(
            "SCORE".into(),
            ConstValue::EnumVariant {
                enum_name: "RouterScore".into(),
                ordinal: 0,
            },
        );
        bindings.consts.insert(
            "NORM_KIND".into(),
            ConstValue::EnumVariant {
                enum_name: "WeightNorm".into(),
                ordinal: 1,
            },
        );
        bindings.optional_ports.insert("bias".into(), false);
        bindings.optional_ports.insert("norm".into(), true);
        bindings.optional_ports.insert("router_norm".into(), true);
        bindings.optional_ports.insert("expert_scale".into(), false);
        bindings.optional_ports.insert("forced_routes".into(), false);
        bindings.known_dims.insert("M".into(), 1);
        bindings.known_dims.insert("H".into(), 2048);
        bindings.known_dims.insert("EH".into(), 2048);
        bindings.known_dims.insert("E".into(), 256);
        bindings.known_dims.insert("K".into(), 8);

        let mono = monomorphize_entry(
            &checked,
            "routed_select_streamed",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize routed_select_streamed");
        let lifted = lift_monomorphized_entry(&mono).expect("lift routed_select_streamed");

        let sm120 = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x50; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots: Vec::new(),
                storage: StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 24,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 101_376,
                max_static_smem_bytes_per_cta: 49_152,
                reserved_smem_bytes_per_cta: 1024,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec::default(),
        )
        .expect("valid sm_120 DeviceSpec");

        let opts = RowRegime::Decode.apply_to_options(
            ScheduleProgramOptions::for_device(&sm120)
                .with_precision(lifted.program.precision.clone()),
        );
        let composed = compose_region_for_device_spec(
            &[RegionEntryInput {
                entry_name: "routed_select_streamed".to_string(),
                bindings_signature: "qwen36_decode".to_string(),
                program: lifted.program.clone(),
                port_bindings: Vec::new(),
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            RegionDispatchRegime::Decode { batch_m: 1 },
            &sm120,
        )
        .expect("compose routed_select_streamed");

        let plan_graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            &sm120,
            Some(1),
            None,
            None,
            None,
        )
        .expect("plan graph for routed_select_streamed");

        let alts = propose_plan_graph_alternatives_for_device_spec(
            &plan_graph,
            &composed.program,
            false,
            &sm120,
            false,
            None,
        )
        .expect("propose alternatives for routed_select_streamed").alternatives;
        assert!(!alts.is_empty(), "expected non-empty alternatives for routed_select_streamed");

        let mut verified = 0usize;
        let mut errors = Vec::new();
        for ra in &alts {
            match verify_region_alternative_realization_legality(
                &composed.program,
                ra,
                Some(&composed.stmt_origin_map),
                &sm120,
                &opts,
                None,
            ) {
                Ok(_) => verified += 1,
                Err(e) => errors.push(format!("{e}")),
            }
        }
        assert!(
            verified > 0,
            "routed_select_streamed on sm_120 Decode must have >= 1 legal realization (all {} failed: {errors:#?})",
            alts.len()
        );
    }

    fn make_20sm_32k_sm86_device_and_physics() -> (DeviceSpec, seismic_operand::DevicePhysics) {
        use seismic_operand::PhysicalService;
        use seismic_operand::MemoryLevelRole;
        let base = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let (id, caps, mut limits, dialect, mut hierarchy) = base.into_parts();
        limits.max_grid_dim[2] = 2;
        limits.max_smem_bytes_per_cta = 32 * 1024;
        limits.max_static_smem_bytes_per_cta = 32 * 1024;
        for level in &mut hierarchy.memory_levels {
            if matches!(level.role, MemoryLevelRole::Workgroup) {
                level.capacity_bytes = Some(32 * 1024);
            }
        }
        hierarchy.execution_domain_ids = (0..20).collect();
        let dev = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
            .expect("valid 20-SM 32 KiB SMEM SM86 DeviceSpec");
        let phys = dev
            .calibrate_fixture(|svc| {
                Ok(match svc {
                    PhysicalService::Matrix(_) => 142_000.0,
                    PhysicalService::VectorF32 => 35_600.0,
                    PhysicalService::DramRead => 3_350.0,
                    PhysicalService::L2Read => 5_400.0,
                    PhysicalService::WorkgroupMemory => 12_000.0,
                    PhysicalService::LoadStore => 10_000.0,
                    PhysicalService::WorkgroupBarrier => 25.0,
                    PhysicalService::SubgroupBarrier => 8.0,
                    PhysicalService::Launch => 2_000.0,
                    PhysicalService::GpuGroup
                    | PhysicalService::GpuFmaStep
                    | PhysicalService::GpuFmaWave => 1e6,
                    _ => 10_000.0,
                })
            })
            .expect("valid calibrated SM86 DevicePhysics");
        (dev, phys)
    }

    fn synth_loaded_reports_for_proposal(
        device: &DeviceSpec,
        proposal: &RegionAlternative,
        fused_extra_smem_for_unit: impl Fn(&ComposedLaunchUnit) -> u32,
        regs_for_unit: impl Fn(&ComposedLaunchUnit) -> u32,
    ) -> Result<Arc<[seismic_schedule::planner::FormedKernelResources]>, RejectedLaunch> {
        use seismic_schedule::planner::{BarrierEmission, BarrierSites, EventDemand, FormedKernelResources};
        let avail_smem = seismic_schedule::physics::device_avail_smem_per_cta(device);
        let max_smem_per_sm = seismic_schedule::physics::device_max_smem_per_sm_for_spec(device);
        let (max_warps_per_sm, max_ctas_per_sm, max_regs_per_sm) =
            match device.limits().residency.reported() {
                Some(reported) => (
                    reported.max_warps_per_sm,
                    reported.max_ctas_per_sm,
                    reported.max_regs_per_sm,
                ),
                None => (32, 8, 65_536),
            };
        let sg_width = device.capabilities().subgroup.fixed_width_or_scalar();
        let mut reports = Vec::with_capacity(proposal.launch_units.len());
        for (li, unit) in proposal.launch_units.iter().enumerate() {
            let spec = &unit.launch_payload.physical_spec;
            let extra = fused_extra_smem_for_unit(unit);
            let joint_smem = spec.smem_bytes.next_multiple_of(16).saturating_add(extra);
            if joint_smem > avail_smem {
                return Err(RejectedLaunch {
                    entry: "synth".into(),
                    launch: li,
                    detail: format!("joint smem {joint_smem} exceeds {avail_smem}"),
                });
            }
            let warps_per_cta = spec.block_threads.div_ceil(sg_width).max(1);
            let by_warp = (max_warps_per_sm / warps_per_cta).max(1);
            let by_smem = if joint_smem > 0 {
                max_smem_per_sm / joint_smem
            } else {
                max_ctas_per_sm
            };
            let regs = regs_for_unit(unit);
            let by_regs = if regs > 0 {
                (max_regs_per_sm / (regs * spec.block_threads).max(1)).max(1)
            } else {
                max_ctas_per_sm
            };
            let ctas = by_warp.min(by_smem).min(by_regs).min(max_ctas_per_sm);
            let Some(max_blocks_per_sm) = std::num::NonZeroU32::new(ctas) else {
                return Err(RejectedLaunch {
                    entry: "synth".into(),
                    launch: li,
                    detail: "zero loaded ctas per sm".into(),
                });
            };
            let wg_sites = match spec.dynamic_barriers_per_cta {
                EventDemand::Exact(n) | EventDemand::Conditional(n) if n > 0 => 1,
                _ => 0,
            };
            let sg_sites = match spec.instruction_demand.subgroup_barriers {
                EventDemand::Exact(n) | EventDemand::Conditional(n) if n > 0 => 1,
                _ => 0,
            };
            reports.push(FormedKernelResources {
                emission: BarrierEmission::Generated(BarrierSites {
                    workgroup: wg_sites,
                    subgroup: sg_sites,
                    async_wait: 0,
                }),
                block_threads: spec.block_threads,
                registers_per_thread: regs.max(32),
                static_shared_bytes: joint_smem,
                dynamic_shared_bytes: 0,
                max_blocks_per_sm,
                local_bytes_per_thread: 0,
            });
        }
        Ok(reports.into())
    }

    const DUAL_VERTICAL_PAIR_SOURCE: &str = r#"
fn dual_vertical_pair_entry<dim M, dim K1, dim K2, dim N1, dim N2>(
    x0: &[M, K1] f32,
    s0: &[K1] f32,
    w0: &[N1, K1] f32,
    out0: &mut [M, N1] f32,
    x1: &[M, K2] f32,
    s1: &[K2] f32,
    w1: &[N2, K2] f32,
    out1: &mut [M, N2] f32,
) {
    let sc0: [M, K1] f32 = par for (r, k) in (0..M, 0..K1) {
        x0[r, k] * s0[k]
    };
    par for (r, c) in (0..M, 0..N1) {
        let acc0: f32 = contract for k in 0..K1 { (sc0[r, k], w0[c, k]) };
        out0[r, c] = acc0;
    }
    let sc1: [M, K2] f32 = par for (r, k) in (0..M, 0..K2) {
        x1[r, k] * s1[k]
    };
    par for (r, c) in (0..M, 0..N2) {
        let acc1: f32 = contract for k in 0..K2 { (sc1[r, k], w1[c, k]) };
        out1[r, c] = acc1;
    }
}
"#;

    #[test]
    fn p5_builder_multi_realization_mixed_winner_loaded_challenger_and_body_provenance() {
        let (device, physics) = make_20sm_32k_sm86_device_and_physics();
        let precision = PrecisionContract::default_fidelity_margin();
        let mut bindings = StagedBindings::default();
        for (k, v) in [("M", 1), ("K1", 128), ("K2", 256), ("N1", 32), ("N2", 4096)] {
            bindings.known_dims.insert(k.into(), v);
        }
        let options = RowRegime::Decode.entry_options(&device, &bindings, &precision).unwrap();
        let request = EntryRequest::new(
            DUAL_VERTICAL_PAIR_SOURCE,
            "dual_vertical_pair_entry",
            &bindings,
            &precision,
            &device,
            &options,
        );

        let mut loaded_reports_map: HashMap<[u8; 32], Arc<[seismic_schedule::planner::FormedKernelResources]>> =
            HashMap::new();
        let mut rejected_map: HashMap<[u8; 32], RejectedLaunch> = HashMap::new();
        let mut replay = FormationReplay::default();

        // Fused Pair 1 carries extra static SMEM / register pressure that drops SM residency to 1 CTA/SM
        // across its 4096-wide output, making Pair 1 prefer Unfused while small Pair 0 prefers Fused.
        let scratch_extra = |unit: &ComposedLaunchUnit| -> u32 {
            if unit.owned_origins.len() > 1 && unit.owned_origins.iter().any(|o| o.stmt_id.0 == 2) {
                20 * 1024
            } else {
                0
            }
        };
        let regs_for = |unit: &ComposedLaunchUnit| -> u32 {
            if unit.owned_origins.len() > 1 && unit.owned_origins.iter().any(|o| o.stmt_id.0 == 2) {
                192
            } else {
                32
            }
        };

        // 1. Run full Cold -> Deferred FormationReplay loop under SearchObjective::Optimize.
        let plan = loop {
            let lookup = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
                let key = realization_proposal_digest(composed, proposal);
                rejected_map
                    .get(&key)
                    .map(Err)
                    .or_else(|| loaded_reports_map.get(&key).map(Ok))
            };
            let source = if loaded_reports_map.is_empty() && rejected_map.is_empty() {
                ReportSource::Cold
            } else {
                ReportSource::Deferred(&lookup)
            };
            let out = request
                .plan_on(
                    PlanningTarget::Calibrated(&physics),
                    SearchPurpose {
                        objective: SearchObjective::Optimize,
                        replay: Some(&mut replay),
                        loaded: Some(source),
                        ..Default::default()
                    },
                )
                .unwrap();
            match out.selection {
                SearchProgress::Complete(selection) => break SourcePlan { sources: out.sources, selection },
                SearchProgress::FormationRequired(decision) => {
                    replay.request(&decision);
                    for (_, _, witness) in replay.pending() {
                        let composed = witness.realization.as_composed();
                        let proposal = witness.restore();
                        let key = realization_proposal_digest(composed, &proposal);
                        if loaded_reports_map.contains_key(&key) || rejected_map.contains_key(&key) {
                            continue;
                        }
                        match synth_loaded_reports_for_proposal(
                            &device,
                            &proposal,
                            scratch_extra,
                            regs_for,
                        ) {
                            Ok(r) => {
                                loaded_reports_map.insert(key, r);
                            }
                            Err(rej) => {
                                rejected_map.insert(key, rej);
                            }
                        }
                    }
                }
            }
        };

        // Verify the span explored all 4 realizations `{UU, FU, UF, FF}` in ONE VerifiedSpan.
        assert_eq!(replay.spans.len(), 1);
        let chosen = &plan.selection.winning_realizations[0];
        let decisions = &chosen.realization.as_composed().cache_key.vertical_fusion_decisions;
        assert_eq!(decisions.len(), 2);
        assert!(
            decisions[0].fused && !decisions[1].fused,
            "production Optimize MUST select the non-primary mixed {{F, U}} realization, got {:?}",
            decisions.iter().map(|d| d.fused).collect::<Vec<_>>()
        );
        assert_ne!(
            chosen.realization.index, 0,
            "mixed {{F, U}} winner must be a non-primary realization"
        );

        // Compile the winning mixed `{F, U}` realization from its EXACT Arc<ComposedRegion>
        // (NOT primary!), verifying emitted launches & manifest provenance match `{F, U}`.
        let winner_exec = plan.selection.search_result.winning_execution(0);
        let winner_span = span_bindings_for_realization(&plan.sources, &[0], &[], chosen.realization.to_arc());
        let winner_body = request
            .compile(&winner_span, RegionImplementation::Scheduled(&winner_exec, chosen.verified.clone()))
            .expect("compile winning mixed {F, U} realization");
        let winner_prepared = winner_body.prepare(
            "dual_vertical_pair_entry",
            &bindings,
            &device,
            Arc::new(crate::execution::ValidatedIndexCache::new()),
        );
        assert_eq!(
            winner_prepared.dispatch_layout().launches.len(),
            winner_exec.launch_units.len(),
            "emitted dispatch layout must match exact mixed {{F, U}} launch count"
        );
        assert!(
            winner_exec.launch_units.len() >= 3,
            "mixed {{F, U}} emits >= 3 launches (fused pair0 + unfused map & contract pair1), got {}",
            winner_exec.launch_units.len()
        );

        // 2. Loaded non-primary winner + primary/distinct runner-up (`challenger`) via paired
        //    comparison search (`comparison: Some(&bodies)`), proving BOTH winner AND challenger
        //    preserve their distinct `RealizationRef` and emit distinct `CompiledRegion` bodies.
        let mut all_reports = loaded_reports_map.clone();
        let mut all_rejected = rejected_map.clone();
        let span_entry = replay.spans.values().next().unwrap();
        for witness in span_entry.iter() {
            let composed = witness.realization.as_composed();
            let proposal = witness.restore();
            let key = realization_proposal_digest(composed, &proposal);
            if all_reports.contains_key(&key) || all_rejected.contains_key(&key) {
                continue;
            }
            match synth_loaded_reports_for_proposal(
                &device,
                &proposal,
                scratch_extra,
                regs_for,
            ) {
                Ok(r) => {
                    all_reports.insert(key, r);
                }
                Err(rej) => {
                    all_rejected.insert(key, rej);
                }
            }
        }
        let bodies: HashMap<[u8; 32], EntryBody> = HashMap::new();
        let lookup_all = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
            let key = realization_proposal_digest(composed, proposal);
            all_rejected
                .get(&key)
                .map(Err)
                .or_else(|| all_reports.get(&key).map(Ok))
        };
        let paired = request
            .plan_on(
                PlanningTarget::Calibrated(&physics),
                SearchPurpose {
                    objective: SearchObjective::Optimize,
                    comparison: Some(&bodies),
                    loaded: Some(ReportSource::Lookup(&lookup_all)),
                    ..Default::default()
                },
            )
            .unwrap()
            .selection
            .complete();
        let paired_winner = &paired.winning_realizations[0];
        let paired_challenger = paired
            .challenger
            .as_ref()
            .expect("paired multi-realization search must produce a challenger");
        let (rival_exec, rival_chosen) = &paired_challenger.regions[0];
        assert!(
            paired_winner.realization.same_structure(&chosen.realization),
            "paired search winner must match Cold->Deferred mixed {{F, U}} winner"
        );
        // Compile the challenger from its own exact `Arc<ComposedRegion>` and verify distinct body.
        let rival_span = span_bindings_for_realization(
            &plan.sources,
            &[0],
            &[],
            rival_chosen.realization.to_arc(),
        );
        let rival_body = request
            .compile(
                &rival_span,
                RegionImplementation::Scheduled(rival_exec, rival_chosen.verified.clone()),
            )
            .expect("compile challenger realization");
        let rival_prepared = rival_body.prepare(
            "dual_vertical_pair_entry",
            &bindings,
            &device,
            Arc::new(crate::execution::ValidatedIndexCache::new()),
        );
        assert_ne!(
            winner_prepared.dispatch_layout().manifest.as_ref().unwrap().graph_compat_digest,
            rival_prepared.dispatch_layout().manifest.as_ref().unwrap().graph_compat_digest,
            "winner and challenger must emit distinct sealed dispatch manifests"
        );
    }

    #[cfg(feature = "fixtures")]
    #[test]
    fn p5_builder_multi_realization_history_ranking_reversal_and_retained_plan_graphs() {
        use seismic_measure::pricing::{HistoryTraversal, ObservedHistory};
        use seismic_operand::PhysicalService;

        let multi_real_hist_src = r#"
fn multi_real_with_history<dim M, dim K, dim N, dim H, dim KV, dim G, dim W>(
    x: &[M, K] f32,
    s: &[K] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
    q: &[M, KV, G, W] f32,
    k_hist: &[H, KV, W] f32,
    v_one: &[W] f32,
    visible: &[M, 1] Range<H>,
    attn_out: &mut [M, KV, G, W] f32,
    scale: f32,
) {
    let sc: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * s[k]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (sc[r, k], w[c, k]) };
        out[r, c] = acc;
    }
    par for (r, kv, g) in (0..M, 0..KV, 0..G) {
        let (_m, _l, a, _ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in visible[r, 0] {
            let dot: f32 = contract for c in 0..W { (q[r, kv, g, c], k_hist[t, kv, c]) };
            online_softmax_term(dot * scale, v_one)
        };
        attn_out[r, kv, g, ..] = a;
    }
}
"#;
        let [(_, base_device), _] = crate::api::host::fixtures::attention::qwen_audit_targets();
        let (id, caps, mut limits, dialect, hierarchy) = base_device.into_parts();
        limits.max_grid_dim[2] = 2;
        limits.residency = seismic_operand::ResidencyLimits::Reported(
            seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 32,
                max_regs_per_thread: 128,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 4,
            },
        );
        let device = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
            .expect("valid Apple9 32 KiB SMEM DeviceSpec");
        // Calibrate Apple9 Metal physics so `(ws_F - ws_U) < Launch < ws_U < ws_F` with ZERO missing rates:
        // - Under loaded kernel reports (`Cold -> Deferred`), FUSED's prologue SMEM staging (20 KiB)
        //   rejects the wide `32x64x32` MMA tile so FUSED falls back to the narrower `8x8x8` tile
        //   (`2x` repeated reads -> `ws_F > ws_U`) in exchange for 1 fewer launch, while UNFUSED
        //   retains the wide `32x64x32` MMA tile (`ws_U < ws_F`).
        // - At short history (H = 1): serial Launch overhead (15 us) dominates (`ws_F - ws_U < 15 us`),
        //   so 1-launch primary FUSED strictly beats 2-launch UNFUSED.
        // - At long history (H = 16384): GQA attention drives the Jackson aggregate working-set cut
        //   (`ws_attn + ws_branch > Launch + ws_attn` since `ws_U ~ 42.7 us > 15 us`), hiding UNFUSED's
        //   extra Launch so non-primary UNFUSED (`ws_attn + ws_U`) strictly reverses ranking!
        let physics = device
            .calibrate_fixture(|svc| {
                Ok(match svc {
                    PhysicalService::Matrix(_) => 142_000.0,
                    PhysicalService::VectorF32 => 35_600.0,
                    PhysicalService::DramRead => 100.0,
                    PhysicalService::L2Read => 5_400.0,
                    PhysicalService::WorkgroupMemory => 12_000.0,
                    PhysicalService::LoadStore => 10_000.0,
                    PhysicalService::WorkgroupBarrier => 25.0,
                    PhysicalService::SubgroupBarrier => 8.0,
                    PhysicalService::Launch => 15_000.0,
                    PhysicalService::GpuGroup
                    | PhysicalService::GpuFmaStep
                    | PhysicalService::GpuFmaWave => 1e6,
                    _ => 10_000.0,
                })
            })
            .expect("calibrated Apple9 history reversal physics");

        let precision = PrecisionContract::default_fidelity_margin();
        let mut static_op = RegionEntrySourceSpec {
            source: "fn plus_one(x: &[32] f32, y: &mut [32] f32) { par for i in 0..32 { y[i] = x[i] + 1.0; } }",
            entry_name: "plus_one".into(),
            precision: precision.clone(),
            ..dummy_entry(None, None)
        };
        static_op.barrier_flags.has_sync_or_event_barrier = true;

        let mut bindings = StagedBindings::default();
        for (k, v) in [("M", 1), ("K", 512), ("N", 4096), ("H", 16384), ("KV", 10), ("G", 4), ("W", 128)] {
            bindings.known_dims.insert(k.into(), v);
        }
        let mut hist_op = RegionEntrySourceSpec {
            source: multi_real_hist_src,
            entry_name: "multi_real_with_history".into(),
            bindings,
            precision: precision.clone(),
            ..dummy_entry(None, None)
        };
        hist_op.barrier_flags.has_sync_or_event_barrier = true;
        let entries = [static_op, hist_op];

        let scratch_extra = |unit: &ComposedLaunchUnit| -> u32 {
            if unit.owned_origins.len() > 1
                && unit.launch_payload.physical_spec.compute.uses_matrix_unit()
            {
                20 * 1024
            } else {
                0
            }
        };
        let regs_for = |unit: &ComposedLaunchUnit| -> u32 {
            if unit.owned_origins.len() > 1
                && unit.launch_payload.physical_spec.compute.uses_matrix_unit()
            {
                96
            } else {
                32
            }
        };

        let mut admissions = Admissions::default();
        let solve_at_history = |mut admissions: Option<&mut Admissions>, kv_len: u32| -> SourcePlan {
            let history = BTreeMap::from([(
                1usize,
                ObservedHistory {
                    primary: HistoryTraversal::Uniform(kv_len),
                    picked: None,
                },
            )]);
            let mut replay = FormationReplay::default();
            let mut loaded_reports: HashMap<[u8; 32], Arc<[seismic_schedule::planner::FormedKernelResources]>> =
                HashMap::new();
            let mut rejected_reports: HashMap<[u8; 32], RejectedLaunch> = HashMap::new();
            let mut round = 0usize;
            loop {
                let loaded = if round == 0 {
                    ReportSource::Cold
                } else {
                    ReportSource::Deferred(&|_nodes, composed, _opts, proposal| {
                        let key = realization_proposal_digest(composed, proposal);
                        if let Some(r) = loaded_reports.get(&key) {
                            Some(Ok(r))
                        } else if let Some(e) = rejected_reports.get(&key) {
                            Some(Err(e))
                        } else {
                            None
                        }
                    })
                };
                round += 1;
                let (_, _, plan) = plan_for_regime(
                    SearchPurpose {
                        objective: SearchObjective::Optimize,
                        admissions: admissions.as_deref_mut(),
                        replay: Some(&mut replay),
                        loaded: Some(loaded),
                        ..Default::default()
                    },
                    &entries,
                    RowRegime::Decode,
                    1,
                    PlanningTarget::Calibrated(&physics),
                    &precision,
                    None,
                    &history,
                    None,
                )
                .unwrap();
                match plan.selection {
                    SearchProgress::Complete(selection) => {
                        return SourcePlan { sources: plan.sources, selection };
                    }
                    SearchProgress::FormationRequired(decision) => {
                        replay.request(&decision);
                        for (_, _, witness) in replay.pending() {
                            let composed = witness.realization.as_composed();
                            let proposal = witness.restore();
                            let key = realization_proposal_digest(composed, &proposal);
                            if loaded_reports.contains_key(&key) || rejected_reports.contains_key(&key) {
                                continue;
                            }
                            match synth_loaded_reports_for_proposal(
                                &device,
                                &proposal,
                                scratch_extra,
                                regs_for,
                            ) {
                                Ok(r) => {
                                    loaded_reports.insert(key, r);
                                }
                                Err(rej) => {
                                    rejected_reports.insert(key, rej);
                                }
                            }
                        }
                    }
                }
            }
        };
        let retain_winners = |admissions: &mut Admissions, selection: &Selection| {
            let retained_keys: HashSet<&ComposedRegionCacheKey> = selection
                .winning_realizations
                .iter()
                .map(|w| &w.realization.as_composed().cache_key)
                .collect();
            retain_static_admissions(admissions, &retained_keys);
        };

        // Step 1: short history (H = 1) -> builds 2 distinct RetainedPlanGraphs for node 1
        // (Fused & Unfused), with ZERO missing service rates, and primary FUSED wins!
        let plan_short = solve_at_history(Some(&mut admissions), 1);
        retain_winners(&mut admissions, &plan_short.selection);
        let idx_short = plan_short
            .selection
            .search_result
            .plan
            .regions
            .iter()
            .position(|g| g.node_indices == [1])
            .unwrap();
        let win_short = &plan_short.selection.winning_realizations[idx_short];
        assert_eq!(win_short.realization.root.realization_count(), 2);
        assert!(
            plan_short.selection.search_result.winning_cost.service_load.missing.is_empty(),
            "short history must have zero missing service rates, got {:?}",
            plan_short.selection.search_result.winning_cost.service_load.missing,
        );
        assert!(
            win_short.realization.as_composed().cache_key.vertical_fusion_decisions[0].fused,
            "at short history (H=1), primary FUSED realization must win (got {:?}, eff={:.3} us, cp={:.3} us)",
            win_short.realization.as_composed().cache_key.vertical_fusion_decisions.iter().map(|d| d.fused).collect::<Vec<_>>(),
            plan_short.selection.search_result.winning_cost.effective_wall_us,
            plan_short.selection.search_result.winning_cost.critical_path_us,
        );
        let builds_after_short = admissions.plan_graph_builds;
        assert_eq!(
            admissions.plan_graphs.values().flatten().count(),
            2,
            "Admissions must retain one distinct RetainedPlanGraph per realization of the history span"
        );

        // Step 2: long history (H = 16384) -> hits BOTH RetainedPlanGraphs with ZERO new
        // PlanGraph builds, matches a fresh independent solve bit-for-bit, AND reverses winner!
        let plan_long = solve_at_history(Some(&mut admissions), 16384);
        let fresh_long = solve_at_history(None, 16384);
        let idx_long = plan_long
            .selection
            .search_result
            .plan
            .regions
            .iter()
            .position(|g| g.node_indices == [1])
            .unwrap();
        let win_long = &plan_long.selection.winning_realizations[idx_long];
        let fresh_win_long = &fresh_long.selection.winning_realizations[idx_long];
        assert!(
            plan_long.selection.search_result.winning_cost.service_load.missing.is_empty(),
            "long history must have zero missing service rates, got {:?}",
            plan_long.selection.search_result.winning_cost.service_load.missing,
        );
        assert_eq!(
            plan_long.selection.search_result.winning_cost,
            fresh_long.selection.search_result.winning_cost,
            "retained long-history revaluation must match fresh independent solve bit-for-bit"
        );
        assert!(
            win_long.realization.same_structure(&fresh_win_long.realization),
            "retained long-history winning realization must match fresh independent solve"
        );
        assert!(
            !win_long.realization.as_composed().cache_key.vertical_fusion_decisions[0].fused,
            "at long history (H=16384), ranking MUST reverse so non-primary UNFUSED realization wins (short={:?} {:.3} us nodes={:?} load={:?}, long={:?} {:.3} us nodes={:?} load={:?})",
            win_short.realization.as_composed().cache_key.vertical_fusion_decisions.iter().map(|d| d.fused).collect::<Vec<_>>(),
            plan_short.selection.search_result.winning_cost.effective_wall_us,
            plan_short.selection.search_result.winning_dag.nodes.iter().map(|n| (&n.id, n.launch.global_bytes, n.launch.repeated_read_bytes)).collect::<Vec<_>>(),
            plan_short.selection.search_result.winning_cost.service_load,
            win_long.realization.as_composed().cache_key.vertical_fusion_decisions.iter().map(|d| d.fused).collect::<Vec<_>>(),
            plan_long.selection.search_result.winning_cost.effective_wall_us,
            plan_long.selection.search_result.winning_dag.nodes.iter().map(|n| (&n.id, n.launch.global_bytes, n.launch.repeated_read_bytes)).collect::<Vec<_>>(),
            plan_long.selection.search_result.winning_cost.service_load,
        );
        assert!(
            !win_short.realization.same_structure(&win_long.realization),
            "short-history and long-history winners must be structurally distinct realizations"
        );
        assert_eq!(
            admissions.plan_graph_builds, builds_after_short,
            "revaluing multi-realization span at H=16384 must not rebuild any PlanGraph"
        );
        assert_eq!(
            admissions.plan_graph_hits, 2,
            "revaluing 2-realization span at H=16384 must hit BOTH RetainedPlanGraphs"
        );
    }

    #[test]
    fn p5_builder_multi_realization_cold_deferred_product_boundary_rejection_denial_and_oracle_parity() {
        let (device, physics) = make_20sm_32k_sm86_device_and_physics();
        let precision = PrecisionContract::default_fidelity_margin();
        let mut bindings = StagedBindings::default();
        for (k, v) in [("M", 1), ("K1", 128), ("K2", 256), ("N1", 32), ("N2", 4096)] {
            bindings.known_dims.insert(k.into(), v);
        }
        let options = RowRegime::Decode.entry_options(&device, &bindings, &precision).unwrap();
        let request = EntryRequest::new(
            DUAL_VERTICAL_PAIR_SOURCE,
            "dual_vertical_pair_entry",
            &bindings,
            &precision,
            &device,
            &options,
        );

        let scratch_extra = |unit: &ComposedLaunchUnit| -> u32 {
            if unit.owned_origins.len() > 1 && unit.owned_origins.iter().any(|o| o.stmt_id.0 == 2) {
                20 * 1024
            } else {
                0
            }
        };
        let regs_for = |unit: &ComposedLaunchUnit| -> u32 {
            if unit.owned_origins.len() > 1 && unit.owned_origins.iter().any(|o| o.stmt_id.0 == 2) {
                192
            } else {
                32
            }
        };

        // 1. Cold pass populates ONE VerifiedSpan whose VerifiedDomain spans ALL 4 realizations
        //    with deduplicated per-realization factored templates!
        let mut cold = FormationReplay::default();
        let stage = request
            .plan_on(
                PlanningTarget::Calibrated(&physics),
                SearchPurpose {
                    objective: SearchObjective::Optimize,
                    replay: Some(&mut cold),
                    loaded: Some(ReportSource::Cold),
                    ..Default::default()
                },
            )
            .unwrap();
        let SearchProgress::FormationRequired(first_decision) = stage.selection else {
            panic!("Cold CUDA optimize pass must request formation");
        };
        assert_eq!(cold.spans.len(), 1);
        let span = cold.spans.values().next().unwrap();
        assert_eq!(
            span.domain.realizations.len(),
            4,
            "2-pair multi-realization span must cover all 4 realizations {{UU, FU, UF, FF}}"
        );
        assert!(
            span.ordinal_entries.len() >= 4,
            "cold multi-realization span must emit pending requests across realizations, got {}",
            span.ordinal_entries.len()
        );
        // Find a boundary separating two DISTINCT realizations in the pending ordinal table!
        let boundary = (1..span.ordinal_entries.len())
            .find(|&b| {
                !span.ordinal_entries[b - 1]
                    .witness
                    .realization
                    .same_structure(&span.ordinal_entries[b].witness.realization)
            })
            .expect("must have a boundary between two distinct realizations");

        // 2. Sparse pending ordinals straddling the realization boundary `boundary`:
        //    resolve `boundary - 1` AND `boundary`, leaving remaining realizations/families
        //    unresolved, then replay Deferred!
        let mut boundary_reports: HashMap<[u8; 32], Arc<[seismic_schedule::planner::FormedKernelResources]>> =
            HashMap::new();
        let mut boundary_rejected: HashMap<[u8; 32], RejectedLaunch> = HashMap::new();
        let mut sparse_replay = FormationReplay::default();
        sparse_replay.spans.insert((vec![0], Vec::new()), span.clone());
        for &ord in &[boundary - 1, boundary] {
            let w = &span.ordinal_entries[ord].witness;
            let key = realization_proposal_digest(w.realization.as_composed(), &w.restore());
            match synth_loaded_reports_for_proposal(
                &device,
                &w.restore(),
                scratch_extra,
                regs_for,
            ) {
                Ok(r) => {
                    boundary_reports.insert(key, r);
                }
                Err(rej) => {
                    boundary_rejected.insert(key, rej);
                }
            }
            sparse_replay
                .spans
                .get_mut(&(vec![0], Vec::new()))
                .unwrap()
                .resolved
                .insert(ord);
        }
        let lookup_sparse = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
            let key = realization_proposal_digest(composed, proposal);
            boundary_rejected
                .get(&key)
                .map(Err)
                .or_else(|| boundary_reports.get(&key).map(Ok))
        };
        let sparse_stage = request
            .plan_on(
                PlanningTarget::Calibrated(&physics),
                SearchPurpose {
                    objective: SearchObjective::Optimize,
                    replay: Some(&mut sparse_replay),
                    loaded: Some(ReportSource::Deferred(&lookup_sparse)),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(
            matches!(sparse_stage.selection, SearchProgress::FormationRequired(_)),
            "sparse resolution straddling realization boundary must keep remaining gaps pending"
        );
        let sparse_pending = &sparse_replay.spans[&(vec![0], Vec::new())].pending;
        assert!(
            !sparse_pending.is_empty(),
            "unresolved realizations must remain pending"
        );
        assert!(
            !sparse_pending.0.iter().any(|r| r.contains(&(boundary - 1)) || r.contains(&boundary)),
            "resolved boundary ordinals must not reappear in PendingOrdinals"
        );

        // 3. Reject the FIRST requested loaded candidate (`RejectedLaunch`) and verify sibling
        //    realizations survive and Cold -> Deferred still converges cleanly!
        cold.request(&first_decision);
        let first_req_witness = cold.pending().next().expect("first pending formation request").2;
        let first_req_key = realization_proposal_digest(
            first_req_witness.realization.as_composed(),
            &first_req_witness.restore(),
        );
        let forced_rejection = RejectedLaunch {
            entry: "dual_vertical_pair_entry".into(),
            launch: 0,
            detail: "synthetic driver occupancy rejection on first candidate".into(),
        };
        let mut reports: HashMap<[u8; 32], Arc<[seismic_schedule::planner::FormedKernelResources]>> =
            HashMap::new();
        let mut rejected: HashMap<[u8; 32], RejectedLaunch> =
            HashMap::from([(first_req_key, forced_rejection.clone())]);

        let cold_deferred_plan = loop {
            let lookup = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
                let key = realization_proposal_digest(composed, proposal);
                rejected.get(&key).map(Err).or_else(|| reports.get(&key).map(Ok))
            };
            let out = request
                .plan_on(
                    PlanningTarget::Calibrated(&physics),
                    SearchPurpose {
                        objective: SearchObjective::Optimize,
                        replay: Some(&mut cold),
                        loaded: Some(ReportSource::Deferred(&lookup)),
                        ..Default::default()
                    },
                )
                .unwrap();
            match out.selection {
                SearchProgress::Complete(selection) => break SourcePlan { sources: out.sources, selection },
                SearchProgress::FormationRequired(decision) => {
                    cold.request(&decision);
                    for (_, _, witness) in cold.pending() {
                        let composed = witness.realization.as_composed();
                        let proposal = witness.restore();
                        let key = realization_proposal_digest(composed, &proposal);
                        if reports.contains_key(&key) || rejected.contains_key(&key) {
                            continue;
                        }
                        match synth_loaded_reports_for_proposal(
                            &device,
                            &proposal,
                            scratch_extra,
                            regs_for,
                        ) {
                            Ok(r) => {
                                reports.insert(key, r);
                            }
                            Err(rej) => {
                                rejected.insert(key, rej);
                            }
                        }
                    }
                }
            }
        };
        let cd_chosen = &cold_deferred_plan.selection.winning_realizations[0];
        let cd_exec = cold_deferred_plan.selection.search_result.winning_execution(0);
        let cd_key = realization_resolved_digest(cd_chosen.realization.as_composed(), &cd_exec);
        assert_ne!(
            cd_key, first_req_key,
            "rejected first candidate must not be selected; sibling realizations must remain live"
        );

        // 4. Compare Cold->Deferred selection & emitted body against:
        //    (a) Uncompressed oracle (Lookup with product_enabled == false, eager over all realizations),
        //    (b) Warm Admissions hit (2-entry graph reusing cached VerifiedDomain across steps).
        let mut oracle_reports = reports.clone();
        let mut oracle_rejected = rejected.clone();
        for witness in cold.spans.values().next().unwrap().iter() {
            let composed = witness.realization.as_composed();
            let proposal = witness.restore();
            let key = realization_proposal_digest(composed, &proposal);
            if oracle_reports.contains_key(&key) || oracle_rejected.contains_key(&key) {
                continue;
            }
            match synth_loaded_reports_for_proposal(
                &device,
                &proposal,
                scratch_extra,
                |u| u.launch_payload.physical_spec.regs_per_thread,
            ) {
                Ok(r) => {
                    oracle_reports.insert(key, r);
                }
                Err(rej) => {
                    oracle_rejected.insert(key, rej);
                }
            }
        }
        let lookup_oracle = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
            let key = realization_proposal_digest(composed, proposal);
            oracle_rejected.get(&key).map(Err).or_else(|| oracle_reports.get(&key).map(Ok))
        };
        let oracle_plan = request
            .plan_on(
                PlanningTarget::Calibrated(&physics),
                SearchPurpose {
                    objective: SearchObjective::Optimize,
                    loaded: Some(ReportSource::Lookup(&lookup_oracle)),
                    ..Default::default()
                },
            )
            .unwrap()
            .selection
            .complete();
        let oracle_chosen = &oracle_plan.winning_realizations[0];
        let oracle_exec = oracle_plan.search_result.winning_execution(0);
        assert_eq!(
            cold_deferred_plan.selection.search_result.winning_cost,
            oracle_plan.search_result.winning_cost,
            "Cold->Deferred compressed search must match uncompressed oracle winning cost"
        );
        assert!(
            cd_chosen.realization.same_structure(&oracle_chosen.realization),
            "Cold->Deferred compressed search must select structurally identical realization as oracle"
        );
        assert_eq!(
            realization_resolved_digest(cd_chosen.realization.as_composed(), &cd_exec),
            realization_resolved_digest(oracle_chosen.realization.as_composed(), &oracle_exec),
            "Cold->Deferred compressed search must select exact same execution as uncompressed oracle"
        );

        let compile_digest = |sources: &[SourceEntry], chosen: &SelectedRegionRealization, exec: &WinningRegionExecution| {
            let span = span_bindings_for_realization(sources, &[0], &[], chosen.realization.to_arc());
            let body = request
                .compile(&span, RegionImplementation::Scheduled(exec, chosen.verified.clone()))
                .unwrap();
            let prepared = body.prepare(
                "dual_vertical_pair_entry",
                &bindings,
                &device,
                Arc::new(crate::execution::ValidatedIndexCache::new()),
            );
            (
                prepared.dispatch_layout().manifest.as_ref().unwrap().graph_compat_digest,
                prepared.lowered_kernels().iter().map(|k| k.source.text.clone()).collect::<Vec<_>>(),
            )
        };
        let (cd_manifest, cd_sources) = compile_digest(&cold_deferred_plan.sources, cd_chosen, &cd_exec);
        let (oracle_manifest, oracle_sources) =
            compile_digest(&cold_deferred_plan.sources, oracle_chosen, &oracle_exec);
        assert_eq!(cd_manifest, oracle_manifest, "Cold->Deferred emitted manifest must match oracle");
        assert_eq!(cd_sources, oracle_sources, "Cold->Deferred emitted kernel source must match oracle");

        // Warm Admissions parity (2-entry graph so `share == true` retains VerifiedDomain):
        let mut dummy = RegionEntrySourceSpec {
            source: "fn plus_one(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 1.0; } }",
            entry_name: "plus_one".into(),
            precision: precision.clone(),
            ..dummy_entry(None, None)
        };
        dummy.barrier_flags.has_sync_or_event_barrier = true;
        let mut dual_entry = request.entry.clone();
        dual_entry.barrier_flags.has_sync_or_event_barrier = true;
        let two_entries = [dummy, dual_entry];
        let mut admissions = Admissions::default();
        let mut warm_reports = oracle_reports.clone();
        let mut warm_rejected = oracle_rejected.clone();
        let mut run_warm = |admissions: &mut Admissions| {
            let mut r = FormationReplay::default();
            loop {
                let lookup_warm = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
                    let key = realization_proposal_digest(composed, proposal);
                    warm_rejected.get(&key).map(Err).or_else(|| warm_reports.get(&key).map(Ok))
                };
                let (_, _, p) = plan_for_regime(
                    SearchPurpose {
                        objective: SearchObjective::Optimize,
                        admissions: Some(admissions),
                        replay: Some(&mut r),
                        loaded: Some(ReportSource::Deferred(&lookup_warm)),
                        ..Default::default()
                    },
                    &two_entries,
                    RowRegime::General,
                    1,
                    PlanningTarget::Calibrated(&physics),
                    &precision,
                    None,
                    &BTreeMap::new(),
                    None,
                )
                .unwrap();
                match p.selection {
                    SearchProgress::Complete(sel) => {
                        let retained: HashSet<&ComposedRegionCacheKey> = sel
                            .winning_realizations
                            .iter()
                            .map(|w| &w.realization.as_composed().cache_key)
                            .collect();
                        retain_static_admissions(admissions, &retained);
                        let dual_domain = Arc::clone(&r.spans[&(vec![1], Vec::new())].domain);
                        return (p.sources, sel, dual_domain);
                    }
                    SearchProgress::FormationRequired(decision) => {
                        r.request(&decision);
                        for (_, _, witness) in r.pending() {
                            let composed = witness.realization.as_composed();
                            let proposal = witness.restore();
                            let key = realization_proposal_digest(composed, &proposal);
                            if warm_reports.contains_key(&key) || warm_rejected.contains_key(&key) {
                                continue;
                            }
                            match synth_loaded_reports_for_proposal(
                                &device,
                                &proposal,
                                scratch_extra,
                                regs_for,
                            ) {
                                Ok(rep) => {
                                    warm_reports.insert(key, rep);
                                }
                                Err(rej) => {
                                    warm_rejected.insert(key, rej);
                                }
                            }
                        }
                    }
                }
            }
        };
        let (warm1_sources, warm1_sel, warm1_domain) = run_warm(&mut admissions);
        let (warm2_sources, warm2_sel, warm2_domain) = run_warm(&mut admissions);
        assert!(
            Arc::ptr_eq(&warm1_domain, &warm2_domain),
            "warm second pass must reuse the exact cached multi-realization VerifiedDomain"
        );
        let pos2 = warm2_sel.search_result.plan.regions.iter().position(|g| g.node_indices == [1]).unwrap();
        let warm2_chosen = &warm2_sel.winning_realizations[pos2];
        let warm2_exec = warm2_sel.search_result.winning_execution(pos2);
        assert!(
            warm2_chosen.realization.same_structure(&oracle_chosen.realization),
            "warm Admissions selection must match uncompressed oracle realization"
        );
        let _ = (&warm1_sources, &warm1_sel);
        let warm2_span = span_bindings_for_realization(&warm2_sources, &[1], &[], warm2_chosen.realization.to_arc());
        let warm2_body = request
            .compile(&warm2_span, RegionImplementation::Scheduled(&warm2_exec, warm2_chosen.verified.clone()))
            .unwrap();
        let warm2_prepared = warm2_body.prepare(
            "dual_vertical_pair_entry",
            &bindings,
            &device,
            Arc::new(crate::execution::ValidatedIndexCache::new()),
        );
        assert_eq!(
            warm2_prepared.dispatch_layout().manifest.as_ref().unwrap().graph_compat_digest,
            oracle_manifest,
            "warm Admissions emitted body must match uncompressed oracle bit-for-bit"
        );

        // 5. `DeniedSelections` (`exclude_tuple` & `canonical_key` agreement across realizations):
        //    Under `SearchObjective::Qualify` (where `SpanSolver::qualify_span` +
        //    `space.exclude_tuple` runs directly), denying the first qualified winner's exact
        //    `witness_keys[0]` MUST exclude ONLY that exact tuple and agree with a replay!
        let qual_first = request
            .plan(SearchPurpose {
                objective: SearchObjective::Qualify,
                denied: Some(&DeniedSelections::new()),
                ..Default::default()
            })
            .unwrap()
            .selection;
        let denied_key = qual_first.witness_keys[0].clone();
        let denied_map = DeniedSelections::from([((vec![0], Vec::new()), vec![denied_key.clone()])]);
        let qual_product_next = request
            .plan(SearchPurpose {
                objective: SearchObjective::Qualify,
                denied: Some(&denied_map),
                ..Default::default()
            })
            .unwrap()
            .selection;
        let mut flat_replay = FormationReplay::default();
        let qual_flat_next = request
            .plan(SearchPurpose {
                objective: SearchObjective::Qualify,
                denied: Some(&denied_map),
                replay: Some(&mut flat_replay),
                ..Default::default()
            })
            .unwrap()
            .selection;
        assert_ne!(
            qual_product_next.witness_keys[0], denied_key,
            "product.deny must exclude the exact denied realization tuple"
        );
        assert_eq!(
            qual_product_next.witness_keys[0], qual_flat_next.witness_keys[0],
            "product.deny and flat canonical_key denial must select the exact same successor across realizations"
        );
        assert!(
            qual_product_next.winning_realizations[0]
                .realization
                .same_structure(&qual_flat_next.winning_realizations[0].realization),
            "factored and flat Qualify denial must agree on exact winning RealizationRef"
        );
    }

    #[test]
    fn p5_builder_partial_realization_coverage_loss_preserves_frontier_cut_fresh_and_restored() {
        use seismic_schedule::planning::partition::SearchGap;
        use seismic_schedule::planning::providers::FrontierCut;

        let (device, physics) = make_20sm_32k_sm86_device_and_physics();
        let precision = PrecisionContract::default_fidelity_margin();
        let src = r#"
fn single_vertical_pair<dim M, dim K, dim N>(
    x: &[M, K] f32,
    s: &[K] f32,
    w: &[N, K] f32,
    out: &mut [M, N] f32,
) {
    let sc: [M, K] f32 = par for (r, k) in (0..M, 0..K) {
        x[r, k] * s[k]
    };
    par for (r, c) in (0..M, 0..N) {
        let acc: f32 = contract for k in 0..K { (sc[r, k], w[c, k]) };
        out[r, c] = acc;
    }
}
"#;
        let mut bindings = StagedBindings::default();
        for (k, v) in [("M", 1), ("K", 128), ("N", 32)] {
            bindings.known_dims.insert(k.into(), v);
        }
        let mut op = RegionEntrySourceSpec {
            source: src,
            entry_name: "single_vertical_pair".into(),
            bindings: bindings.clone(),
            precision: precision.clone(),
            ..dummy_entry(None, None)
        };
        op.barrier_flags.has_sync_or_event_barrier = true;
        let mut dummy = RegionEntrySourceSpec {
            source: "fn plus_one(x: &[1] f32, y: &mut [1] f32) { par for i in 0..1 { y[i] = x[i] + 1.0; } }",
            entry_name: "plus_one".into(),
            precision: precision.clone(),
            ..dummy_entry(None, None)
        };
        dummy.barrier_flags.has_sync_or_event_barrier = true;
        let entries = [dummy, op];
        let options = ScheduleProgramOptions::for_device(&device)
            .with_precision(precision.clone())
            .with_row_range(1..2);
        let region_regime = dispatch_regime(RowRegime::Decode, 1);

        let mut sources = Vec::with_capacity(entries.len());
        let mut dag_nodes = Vec::with_capacity(entries.len());
        for (idx, spec) in entries.iter().enumerate() {
            let (source, inputs, outputs) = prepare_program_source(spec, &options.precision).unwrap();
            dag_nodes.push(StepOperatorNode {
                node_idx: idx,
                entry_name: source.entry_name.clone(),
                bindings_signature: source.bindings_signature.clone(),
                regime: region_regime,
                parallel_domain: source.domain.clone(),
                barrier_flags: spec.barrier_flags,
                resource_estimate: source.resources,
                shared_input_key: spec.shared_input_key.clone(),
                inputs,
                outputs,
            });
            sources.push(source);
        }
        let mut comps = Compositions::default();
        let span_dummy = source_span(&sources, region_regime, &[0], &[], &device, Some(&mut comps))
            .unwrap()
            .composed;
        let real_root = source_span(&sources, region_regime, &[1], &[], &device, Some(&mut comps))
            .unwrap()
            .composed;
        assert_eq!(
            real_root.realization_count(),
            2,
            "single_vertical_pair must yield 2 reachable realizations (F and U)"
        );

        let mut good_f = (*real_root.realization_arc(0).unwrap()).clone();
        good_f.alternative_realizations.clear();
        let mut broken_u = (*real_root.realization_arc(1).unwrap()).clone();
        broken_u.alternative_realizations.clear();
        // Corrupt the sibling realization's tensor table so `build_plan_graph_from_composed_for_device_spec`
        // fails with a coverage error while its sibling remains fully legal.
        broken_u.program.views.clear();

        // Test BOTH orders: (legal F + broken U) and (broken U + legal F).
        for (order_label, primary_base, alt_base, expected_failed_idx) in [
            ("F_then_broken_U", good_f.clone(), broken_u.clone(), 1usize),
            ("broken_U_then_F", broken_u, good_f, 0usize),
        ] {
            let mut composed = primary_base;
            composed.alternative_realizations = vec![Arc::new(alt_base)];
            let custom_root = Arc::new(composed);

            let mut admissions = Admissions::default();
            let run_once = |admissions: &mut Admissions| -> Selection {
                let progress = partition_via_composed_frontiers(
                    SearchPurpose {
                        objective: SearchObjective::Optimize,
                        admissions: Some(admissions),
                        ..Default::default()
                    },
                    &dag_nodes,
                    PlanningTarget::Calibrated(&physics),
                    &options,
                    ComposedSearchContext {
                        collective_links: None,
                        history_tokens: None,
                        scan_visits: None,
                        inspection_target: None,
                    },
                    None,
                    |i| &entries[i].bindings,
                    |nodes, _elided, _comps| match nodes {
                        [0] => Ok(Arc::clone(&span_dummy)),
                        [1] => Ok(Arc::clone(&custom_root)),
                        _ => Err(RegionComposeError::EmptyRegion),
                    },
                )
                .unwrap();
                progress.complete()
            };

            let fresh_sel = run_once(&mut admissions);
            let builds_after_fresh = admissions.plan_graph_builds;
            assert_eq!(
                admissions.domains.values().flatten().count(),
                2,
                "{order_label}: fresh pass must cache VerifiedDomain for both spans"
            );
            let restored_sel = run_once(&mut admissions);
            assert_eq!(
                admissions.plan_graph_builds, builds_after_fresh,
                "{order_label}: second pass must restore cached VerifiedDomain without rebuilding PlanGraphs"
            );

            let expected_tag = format!("realization {expected_failed_idx}");
            for (phase, sel) in [("fresh", &fresh_sel), ("restored", &restored_sel)] {
                let has_cut = sel.search_result.plan.unresolved.iter().any(|gap| {
                    matches!(
                        gap,
                        SearchGap::Frontier {
                            positions,
                            cut: FrontierCut::Provider { detail },
                        } if positions == &[1] && detail.contains(&expected_tag)
                    )
                });
                assert!(
                    has_cut,
                    "{order_label} ({phase}): missing sibling realization must surface FrontierCut::Provider naming '{expected_tag}' (unresolved={:?})",
                    sel.search_result.plan.unresolved
                );
            }
        }
    }
}

/// Unit-rate fixtures isolate missing work from hardware calibration.
/// The count of rotating backing sets never multiplies the row count.
#[cfg(all(test, feature = "fixtures"))]
fn price_apple9_standing_decode(
    entry: &str,
    weight: RepresentationId,
) -> (DeviceSpec, GlobalPartitionSearchResult) {
    use crate::execution::compile::EntryContract;
    use seismic_lang::program::ConstValue;
    use seismic_lang::registry::dense;
    let [(_, spec), _] = crate::api::host::fixtures::attention::qwen_audit_targets();
    let physics = spec.calibrate_fixture(|_| Ok(1.0)).unwrap();
    let precision = PrecisionContract::default_fidelity_margin();
    let src = include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), dense(DType::BF16));
    let (shapes, dims): (&[(&str, &[u64])], &[(&str, u64)]) = match entry {
        "dense_expand" => {
            b.consts.insert(
                "ACT".into(),
                ConstValue::EnumVariant {
                    enum_name: "GluActivation".into(),
                    ordinal: 0,
                },
            );
            b.reprs.insert("NW".into(), dense(DType::F32));
            b.reprs.insert("GW".into(), weight);
            b.reprs.insert("UW".into(), weight);
            b.optional_ports.insert("norm".into(), true);
            for key in ["gate_scale", "up_scale", "gate_bound", "up_bound"] {
                b.optional_ports.insert(key.into(), false);
            }
            (
                &[
                    ("residual", &[1, 4096]),
                    ("norm", &[4096]),
                    ("gate_weight", &[16384, 4096]),
                    ("up_weight", &[16384, 4096]),
                    ("out_rows", &[1]),
                    ("out", &[1, 16384]),
                ],
                &[],
            )
        }
        "dense_output" => {
            b.reprs.insert("DW".into(), weight);
            for key in ["inject", "down_scale", "down_bound"] {
                b.optional_ports.insert(key.into(), false);
            }
            (
                &[
                    ("residual", &[1, 1, 4096]),
                    ("product", &[1, 16384]),
                    ("down_weight", &[4096, 16384]),
                    ("out_rows", &[1]),
                    ("out", &[1, 1, 4096]),
                ],
                &[("IN", 0)],
            )
        }
        _ => unreachable!(),
    };
    let contract = EntryContract::new(src, entry, &b, &precision).unwrap();
    let b = contract.resolve_shapes(shapes, dims).unwrap();
    for (dim, extent) in [("M", 1), ("O", 1), ("F", 16384), ("H", 4096)] {
        assert_eq!(b.known_dims[dim], extent);
    }
    if entry == "dense_output" {
        assert_eq!(b.known_dims["SN"], 1);
    }
    let options = RowRegime::Decode
        .entry_options(&spec, &b, &precision)
        .unwrap();
    let request = EntryRequest::new(src, entry, &b, &precision, &spec, &options);
    let result = request
        .plan_on(
            PlanningTarget::Calibrated(&physics),
            SearchPurpose {
                objective: SearchObjective::Optimize,
                ..Default::default()
            },
        )
        .unwrap()
        .selection
        .complete()
        .search_result;
    eprintln!(
        "{entry} {:?} weights={weight:?} regions={} launches={} stats={:?} decision={:?}",
        b.known_dims, result.region_count, result.total_launch_count, result.stats, result.decision
    );
    for gap in &result.plan.unresolved {
        eprintln!("standing decode coverage: {gap:?}");
    }
    for region in &result.plan.regions {
        for unit in result.winning_execution(region.region_idx).launch_units {
            let work = &unit.launch_payload.physical_spec;
            // A standalone SiLU map includes two F32 loads and one BF16
            // store per coordinate. Fused launches have different traffic.
            if entry == "dense_expand"
                && unit.owned_origins.len() == 1
                && matches!(
                    &unit.payload,
                    TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map { .. })
                )
                && work
                    .instruction_demand
                    .arithmetic
                    .iter()
                    .any(|(op, _, _)| op == seismic_operand::CpuScalarOp::Exp2F32)
            {
                use seismic_operand::CpuScalarOp::*;
                use seismic_schedule::planner::{ArithmeticDemand, EventDemand::Exact};
                let f = u64::from(b.known_dims["F"]);
                let mut expected = ArithmeticDemand::default();
                for (op, n) in [
                    (Bf16ToF32, 3 * f),
                    (F32ToBf16, 4 * f),
                    (StrictNegF32, f),
                    (DivF32, f),
                    (Exp2F32, f),
                ] {
                    expected.set(op, Exact(n));
                }
                assert_eq!(work.instruction_demand.arithmetic, expected);
                assert_eq!(work.total_flops(), (3 * f) as f64);
                assert_eq!(work.global_bytes, 10 * f);
            }
            eprintln!(
                "{} grid={:?} threads={} global_bytes={} repeated_read_bytes={} flops={} demand={:?}",
                work.id,
                work.estimated_grid,
                work.block_threads,
                work.global_bytes,
                work.repeated_read_bytes,
                work.total_flops(),
                work.instruction_demand
            );
        }
    }
    (spec, result)
}

#[cfg(all(test, feature = "fixtures"))]
#[test]
fn apple9_dense_expand_standing_decode() {
    let weight = seismic_lang::registry::dense(DType::BF16);
    let (units, width) = seismic_lang::registry::storage_units(weight, &[16384, 4096]).unwrap();
    let pair = 2 * seismic_lang::registry::units_bytes(&units, width).unwrap();
    const SETS: u64 = 4;
    assert_eq!(pair * SETS, 1 << 30);
    eprintln!("BF16 weight rotation sets={SETS} weight_bytes={pair}");
    let (spec, result) = price_apple9_standing_decode("dense_expand", weight);
    authorize_selection(&result).unwrap();
    assert!(measurement_gap(&spec, &result).unwrap().is_none());
}

#[cfg(all(test, feature = "fixtures"))]
#[test]
fn apple9_dense_expand_measurement_gap() {
    let (spec, result) =
        price_apple9_standing_decode("dense_expand", seismic_lang::registry::dense(DType::BF16));
    let gap = measurement_gap(&spec, &result).unwrap();
    match gap {
        Some(detail) => {
            assert!(detail.contains(&result.winning_dag.id));
            assert!(authorize_selection(&result).is_err());
        }
        None => authorize_selection(&result).unwrap(),
    }
}

#[cfg(all(test, feature = "fixtures"))]
fn metal_chain_weight() -> RepresentationId {
    seismic_lang::registry::storage(
        "q4k",
        seismic_lang::backend::BackendName::Metal.resident_layout(),
    )
    .unwrap()
}

#[cfg(all(test, feature = "fixtures"))]
#[test]
fn apple9_dense_expand_chain_decode() {
    let (_, result) = price_apple9_standing_decode("dense_expand", metal_chain_weight());
    authorize_selection(&result).unwrap();
}

#[cfg(all(test, feature = "fixtures"))]
#[test]
fn apple9_dense_output_standing_decode() {
    let (_, result) = price_apple9_standing_decode("dense_output", metal_chain_weight());
    authorize_selection(&result).unwrap();
}

#[cfg(all(test, feature = "fixtures"))]
#[test]
fn dense_output_experiment_rows() {
    let [(_, spec), _] = crate::api::host::fixtures::attention::qwen_audit_targets();
    let physics = spec.calibrate_fixture(|_| Ok(1.0)).unwrap();
    let precision = PrecisionContract::default_fidelity_margin();
    let src = include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
    for (rows, regime) in [(1, RowRegime::Decode), (512, RowRegime::Prefill)] {
        let mut b = StagedBindings::default();
        b.reprs.insert("A".into(), seismic_lang::registry::dense(DType::BF16));
        b.reprs.insert("DW".into(), metal_chain_weight());
        for key in ["inject", "down_scale", "down_bound"] {
            b.optional_ports.insert(key.into(), false);
        }
        for (name, extent) in [("M", rows), ("O", rows), ("SN", 1), ("H", 2560), ("F", 9216), ("IN", 0), ("DOWN_RUNS", 0)] {
            b.known_dims.insert(name.into(), extent);
        }
        let options = regime.entry_options(&spec, &b, &precision).unwrap();
        let request = EntryRequest::new(src, "dense_output", &b, &precision, &spec, &options);
        let result = request.plan_on(PlanningTarget::Calibrated(&physics), SearchPurpose {
            objective: SearchObjective::Experiment, ..Default::default()
        }).unwrap().selection.complete().search_result;
        let units = result.winning_execution(0).launch_units;
        let residual = &units.last().unwrap().launch_payload.physical_spec;
        assert_eq!(residual.estimated_grid, [
            2560u64.div_ceil(u64::from(residual.block_threads)), 1, u64::from(rows),
        ]);
        for unit in units {
            let work = &unit.launch_payload.physical_spec;
            eprintln!("{regime:?} {} grid={:?} threads={}", work.id, work.estimated_grid, work.block_threads);
        }
    }
}

#[cfg(all(test, feature = "fixtures"))]
#[test]
fn inspection_target_optimize_carries_calibrated_physics_without_silent_downgrade() {
    let dev = tests::open_test_cpu_device();
    // Calibrate a distinct GPU target physics (`other_physics.spec() != dev.device_spec()`).
    let [(_, other_spec), _] = crate::api::host::fixtures::attention::qwen_audit_targets();
    let other_physics = other_spec.calibrate_fixture(|_| Ok(2.0)).unwrap();
    assert_ne!(other_physics.spec().as_ref(), dev.device_spec().as_ref());

    // Build a simple elementwise region entry and inspect with `InspectionTarget::Optimize(&other_physics)`.
    let src = r#"
fn scale_out<dim M>(x: &[M] f32, out: &mut [M] f32) {
    par for i in 0..M {
        out[i] = x[i] + x[i];
    }
}
"#;
    let mut b = StagedBindings::default();
    b.known_dims.insert("M".into(), 64);
    let entries = vec![RegionEntrySourceSpec {
        source: src,
        entry_name: "scale_out".into(),
        bindings: b,
        precision: PrecisionContract::default_fidelity_margin(),
        parallel_domain: ParallelDomainSummary::default(),
        barrier_flags: OpBarrierFlags::default(),
        resource_estimate: EntryResourceEstimate::default(),
        shared_input_key: None,
        port_wires: Vec::new(),
    }];

    // 1. Optimize(&other_physics): MUST optimize against calibrated `other_physics`
    //    and NEVER silently downgrade to `Qualify` even though `other_spec != dev.device_spec()`!
    let mut cache_opt = FormedRegionCompileCache::new();
    let plan = build_formed_regions_for_device_with_context(
        &dev,
        &entries,
        RowRegime::Decode,
        1,
        &PrecisionContract::default_fidelity_margin(),
        ComposedSearchContext {
            history_tokens: None,
            scan_visits: None,
            inspection_target: Some(InspectionTarget::Optimize(&other_physics)),
            collective_links: None,
        },
        &mut cache_opt,
        None,
    )
    .expect("InspectionTarget::Optimize(&other_physics) must optimize against calibrated other_physics");

    let is_qual_only = matches!(
        plan.search_result.decision.outcome(),
        seismic_schedule::planner::DecisionOutcome::NeedsEvidence(gaps)
            if gaps.iter().any(|o| matches!(o, seismic_schedule::planner::PlanObligation::QualificationOnly))
    );
    assert!(
        !is_qual_only,
        "InspectionTarget::Optimize(&other_physics) must NEVER silently downgrade to Qualify: {:?}",
        plan.search_result.decision.outcome()
    );
    assert_eq!(plan.search_result.plan.regions.len(), 1);

    // 2. Explicit Qualify(&other_spec): explicitly yields QualificationOnly.
    let mut cache_qual = FormedRegionCompileCache::new();
    let qual_plan = build_formed_regions_for_device_with_context(
        &dev,
        &entries,
        RowRegime::Decode,
        1,
        &PrecisionContract::default_fidelity_margin(),
        ComposedSearchContext {
            history_tokens: None,
            scan_visits: None,
            inspection_target: Some(InspectionTarget::Qualify(&other_spec)),
            collective_links: None,
        },
        &mut cache_qual,
        None,
    )
    .expect("InspectionTarget::Qualify(&other_spec) must succeed as explicit qualification");
    assert!(
        matches!(
            qual_plan.search_result.decision.outcome(),
            seismic_schedule::planner::DecisionOutcome::NeedsEvidence(gaps)
                if gaps.iter().any(|o| matches!(o, seismic_schedule::planner::PlanObligation::QualificationOnly))
        ),
        "explicit Qualify must report QualificationOnly, got {:?}",
        qual_plan.search_result.decision.outcome()
    );
}

/// Differential oracle (M1 Section 5 / Astra `magzfw`): every parametrically
/// projected `DecodeSplitKv` coordinate (`split_count >= 2`) inside
/// `project_prepared_families_lowering` (`SplitProjection::prove_range`) must
/// match independent `verify_region_alternative_for_search` bit-for-bit on price,
/// legality, and obligations.
#[cfg(test)]
#[test]
fn decode_split_kv_parametric_split_projection_matches_independent_verification() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, ConstValue};
    use seismic_lang::registry::representation;
    use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
    use seismic_measure::pricing::ObservedHistory;
    use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
    use seismic_operand::{
        DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, HostNode, MatrixElem,
        MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
        ReportedResidency, ResidencyLimits,
    };
    use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
    use seismic_schedule::planning::region_compose::{
        compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
    };

    let device = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x50; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: seismic_operand::recipe::cuda_matrix_candidates(120, false, false)
                .into_iter()
                .filter(|atom| atom.acc != MatrixElem::F16)
                .collect(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 24,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 32_764,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(96 * 1024 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid sm_120 DeviceSpec");

    let precision = PrecisionContract::default();
    let src = include_str!("../../../../engine/kernels/computations/attention.seismic");
    let ast = parse_module(src).expect("parse attention.seismic");
    let checked = check_module(src, &ast).expect("check attention.seismic");

    let mut b = StagedBindings::default();
    b.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant { enum_name: "RotaryLayout".into(), ordinal: 0 },
    );
    b.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant { enum_name: "RotaryPlacement".into(), ordinal: 0 },
    );
    b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant { enum_name: "GateFunction".into(), ordinal: 0 },
    );
    b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    b.reprs.insert("A".into(), representation("bf16").unwrap());
    b.reprs.insert("K".into(), representation("bf16").unwrap());
    b.reprs.insert("V".into(), representation("bf16").unwrap());
    for (p, present) in [
        ("gate", false),
        ("fresh_k", true),
        ("fresh_v", true),
        ("query_norm", false),
        ("key_norm", false),
        ("value_norm", false),
        ("sinks", false),
        ("selection", false),
        ("selected_rows", false),
        ("selected", false),
        ("history_v", true),
    ] {
        b.optional_ports.insert(p.into(), present);
    }
    for (d, v) in [
        ("M", 1u32), ("KV", 4), ("G", 4), ("P", 32), ("S", 192),
        ("I", 0), ("U", 0), ("R", 1), ("B", 0), ("KS", 0), ("TS", 0), ("T", 8193),
    ] {
        b.known_dims.insert(d.into(), v);
    }

    let mono = monomorphize_entry(&checked, "attention_kv", b, precision.clone()).expect("mono");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    let composed = compose_region_for_device_spec(
        &[RegionEntryInput {
            entry_name: "attention_kv".into(),
            bindings_signature: "decode_split_kv_oracle".into(),
            program: lifted.program.clone(),
            port_bindings: Vec::new(),
            parallel_domain: Default::default(),
            resource_estimate: Default::default(),
        }],
        RegionDispatchRegime::Decode { batch_m: 1 },
        &device,
    )
    .expect("compose");
    let options = RowRegime::Decode
        .apply_to_options(ScheduleProgramOptions::for_device(&device).with_precision(precision));
    let mut pg = build_plan_graph_from_composed_for_device_spec(
        &composed, &device, Some(1), Some(&options), None, None,
    )
    .expect("pg");
    pg.history_tokens.insert(
        seismic_schedule::planning::EntryInstanceId(composed.program.source_hash),
        ObservedHistory::from(8192u32),
    );
    let summary = DemandedCoverageSummary::from_plan_graph(&pg, &composed.program);

    let prepared = prepare_bound_plan_graph_families(
        &pg, &composed.program, false, &device, false, None, None, None,
    )
    .expect("prepare_bound_plan_graph_families");
    let raw_template = SpanTemplate::from_prepared_families(&prepared, None);
    let (proj_template, proj_space, _) = project_prepared_families_lowering(
        prepared,
        &raw_template,
        &composed,
        &summary,
        &device,
        &options,
        None,
        None,
    )
    .expect("project_prepared_families_lowering");

    assert_eq!(proj_template.groups.len(), 1);
    let mut split_coords: Vec<ChoiceCoord> = Vec::new();
    let mut parametric_families = 0usize;
    for (fi, af) in proj_template.groups[0].families.iter().enumerate() {
        if let RealizationFamily::Parametric(pf) = &af.family {
            parametric_families += 1;
            for s in pf.domain.iter() {
                split_coords.push(ChoiceCoord::new(0, vec![(fi as u32, ParamBinding::Split(s))]));
            }
        }
    }
    assert!(
        parametric_families > 0 && parametric_families <= 120,
        "expected compact parametric DecodeSplitKv families, got {parametric_families}"
    );
    assert!(
        split_coords.len() > 5_000,
        "expected thousands of split-KV coordinates across parametric intervals, got {}",
        split_coords.len()
    );
    assert!(!proj_space.is_empty());

    // Differential oracle across 32 strided coordinates spanning distinct base shapes
    // and distinct split counts: projected materialization must equal independent
    // `verify_region_alternative_for_search` bit-for-bit on price.
    let stride = (split_coords.len() / 32).max(1);
    let mut checked_splits = 0usize;
    for coord in split_coords.iter().step_by(stride) {
        let materialized = proj_template.materialize_coord(coord);
        let (ind_ra, _) = verify_region_alternative_for_search(
            &composed.program,
            materialized.clone(),
            Some(&composed.stmt_origin_map),
            Some(&composed.val_equiv),
            &device,
            &options,
            &mut LoweringPlanCache::default(),
        )
        .expect("projected split coordinate must verify independently");
        assert_eq!(
            materialized.into_price(),
            ind_ra.into_price(),
            "projected price diverged from independent verification at {coord:?}"
        );
        checked_splits += 1;
    }
    assert!(checked_splits >= 16);
}

/// Three-equivalence-relation proof test (Code Identity, Resource Identity,
/// Decision Identity) for `DecodeSplitKv` on `sm_120`:
/// 1. Distinct `split_count >= 2` of the same base tile emit **bit-for-bit identical**
///    PTX source (`Code Identity`), while keeping distinct `proposal_digest`s and
///    distinct `FixedU32(split_count)` `DispatchLayout` / `graph_compat_digest`s
///    (`Decision Identity`).
/// 2. `code_resource_proposal_digest` and `code_resource_resolved_digest` match
///    across sibling `split_count`s of the same base tile (`Resource Identity`)
///    and differ across distinct base tiles.
#[cfg(test)]
#[test]
fn decode_split_kv_runtime_split_count_shares_bit_identical_ptx_and_resource_key() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, ConstValue};
    use seismic_lang::registry::representation;
    use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
    use seismic_measure::pricing::ObservedHistory;
    use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
    use seismic_operand::{
        DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, HostNode, MatrixElem,
        MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
        ReportedResidency, ResidencyLimits,
    };
    use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
    use seismic_schedule::planning::region_compose::{
        compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
    };

    let device = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x51; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: seismic_operand::recipe::cuda_matrix_candidates(120, false, false)
                .into_iter()
                .filter(|atom| atom.acc != MatrixElem::F16)
                .collect(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 24,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 32_764,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(96 * 1024 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid sm_120 DeviceSpec");

    let precision = PrecisionContract::default();
    let src = include_str!("../../../../engine/kernels/computations/attention.seismic");
    let ast = parse_module(src).expect("parse attention.seismic");
    let checked = check_module(src, &ast).expect("check attention.seismic");

    let mut b = StagedBindings::default();
    b.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant { enum_name: "RotaryLayout".into(), ordinal: 0 },
    );
    b.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant { enum_name: "RotaryPlacement".into(), ordinal: 0 },
    );
    b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant { enum_name: "GateFunction".into(), ordinal: 0 },
    );
    b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    b.reprs.insert("A".into(), representation("bf16").unwrap());
    b.reprs.insert("K".into(), representation("bf16").unwrap());
    b.reprs.insert("V".into(), representation("bf16").unwrap());
    for (p, present) in [
        ("gate", false),
        ("fresh_k", true),
        ("fresh_v", true),
        ("query_norm", false),
        ("key_norm", false),
        ("value_norm", false),
        ("sinks", false),
        ("selection", false),
        ("selected_rows", false),
        ("selected", false),
        ("history_v", true),
    ] {
        b.optional_ports.insert(p.into(), present);
    }
    for (d, v) in [
        ("M", 1u32), ("KV", 4), ("G", 4), ("P", 32), ("S", 192),
        ("I", 0), ("U", 0), ("R", 1), ("B", 0), ("KS", 0), ("TS", 0), ("T", 8193),
    ] {
        b.known_dims.insert(d.into(), v);
    }

    let mono = monomorphize_entry(&checked, "attention_kv", b, precision.clone()).expect("mono");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    let composed = compose_region_for_device_spec(
        &[RegionEntryInput {
            entry_name: "attention_kv".into(),
            bindings_signature: "decode_split_kv_code_identity".into(),
            program: lifted.program.clone(),
            port_bindings: Vec::new(),
            parallel_domain: Default::default(),
            resource_estimate: Default::default(),
        }],
        RegionDispatchRegime::Decode { batch_m: 1 },
        &device,
    )
    .expect("compose");
    let options = RowRegime::Decode
        .apply_to_options(ScheduleProgramOptions::for_device(&device).with_precision(precision));
    let mut pg = build_plan_graph_from_composed_for_device_spec(
        &composed, &device, Some(1), Some(&options), None, None,
    )
    .expect("pg");
    pg.history_tokens.insert(
        seismic_schedule::planning::EntryInstanceId(composed.program.source_hash),
        ObservedHistory::from(8192u32),
    );
    let summary = DemandedCoverageSummary::from_plan_graph(&pg, &composed.program);

    let prepared = prepare_bound_plan_graph_families(
        &pg, &composed.program, false, &device, false, None, None, None,
    )
    .expect("prepare_bound_plan_graph_families");
    let raw_template = SpanTemplate::from_prepared_families(&prepared, None);
    let (proj_template, _, _) = project_prepared_families_lowering(
        prepared,
        &raw_template,
        &composed,
        &summary,
        &device,
        &options,
        None,
        None,
    )
    .expect("project_prepared_families_lowering");

    // Pick 2 distinct parametric DecodeSplitKv families with >= 3 split_counts each!
    let mut split_families: Vec<(u32, Vec<u32>)> = Vec::new();
    for (fi, af) in proj_template.groups[0].families.iter().enumerate() {
        if let RealizationFamily::Parametric(pf) = &af.family {
            if matches!(pf.kind, ParametricSplitKind::DecodeSplitKv(_)) {
                let mut picked = Vec::new();
                for s in pf.domain.iter() {
                    if picked.len() < 2 || (picked.len() == 2 && s >= 32) {
                        picked.push(s);
                        if picked.len() == 3 {
                            break;
                        }
                    }
                }
                if picked.len() < 3 {
                    picked = pf.domain.iter().take(3).collect();
                }
                if picked.len() >= 3 {
                    split_families.push((fi as u32, picked));
                }
            }
        }
    }
    assert!(
        split_families.len() >= 2,
        "expected >= 2 DecodeSplitKv base tile families with >= 3 split_counts"
    );

    let (same_fi, same_splits) = &split_families[0];
    let (other_fi, other_splits) = &split_families[1];

    let emit_ptx = |fi: u32, split_count: u32| {
        let coord = ChoiceCoord::new(0, vec![(fi, ParamBinding::Split(split_count))]);
        let ra = proj_template.materialize_coord(&coord);
        let (ra, shared) = verify_region_alternative_for_search(
            &composed.program,
            ra,
            Some(&composed.stmt_origin_map),
            Some(&composed.val_equiv),
            &device,
            &options,
            &mut LoweringPlanCache::default(),
        )
        .expect("verify_region_alternative_for_search");
        let winning = ra.clone().into_execution(0, vec![0]);
        let verified = shared.materialize();
        let (_, _, kernels, _) = crate::execution::compile::inspect_region(
            "attention_kv", &composed, &winning, &device, &options, verified,
        )
        .expect("inspect_region");
        let ptx: Vec<String> = kernels
            .into_iter()
            .map(|k| match k.payload {
                crate::compile_bridge::ProgramPayload::Text(s) => s,
                other => panic!("expected CUDA PTX Text, got {other:?}"),
            })
            .collect();
        (
            proposal_digest(&ra),
            code_resource_proposal_digest(&ra).expect("DecodeSplitKv has code_resource_proposal_digest"),
            code_resource_resolved_digest(&winning).expect("DecodeSplitKv has code_resource_resolved_digest"),
            ptx,
        )
    };

    let (dec0, cr_prop0, cr_res0, ptx0) = emit_ptx(*same_fi, same_splits[0]);
    let (dec1, cr_prop1, cr_res1, ptx1) = emit_ptx(*same_fi, same_splits[1]);
    let (dec2, cr_prop2, cr_res2, ptx2) = emit_ptx(*same_fi, same_splits[2]);
    let (_, cr_prop_other, cr_res_other, _) = emit_ptx(*other_fi, other_splits[0]);

    assert_eq!(cr_prop0, cr_res0, "proposal and resolved code_resource digests must match");
    assert_eq!(cr_prop0, cr_res1, "resolved code_resource digest must match across split_counts");
    assert_eq!(cr_prop0, cr_res2, "resolved code_resource digest must match across split_counts");
    assert_eq!(cr_prop0, cr_prop1, "same base tile with different split_count must share code_resource_digest");
    assert_eq!(cr_prop0, cr_prop2, "same base tile with different split_count must share code_resource_digest");
    assert_ne!(dec0, dec1, "distinct split_counts must keep distinct decision digests");
    assert_ne!(dec0, dec2, "distinct split_counts must keep distinct decision digests");
    assert_ne!(cr_prop0, cr_prop_other, "distinct base tiles must NOT collide on code_resource_digest");
    assert_ne!(cr_res0, cr_res_other, "distinct base tiles must NOT collide on resolved code_resource_digest");
    assert!(ptx0.len() >= 2, "DecodeSplitKv must emit at least Partial + Merge kernels, got {}", ptx0.len());
    assert_eq!(ptx0, ptx1, "sibling split_counts ({} vs {}) must emit BIT-FOR-BIT identical PTX", same_splits[0], same_splits[1]);
    assert_eq!(ptx0, ptx2, "sibling split_counts ({} vs {}) must emit BIT-FOR-BIT identical PTX", same_splits[0], same_splits[2]);
}

/// Gate 2: Synthetic CUDA driver-report replay on `DecodeSplitKv` (`sm_120`, `T = 8193`).
/// Verifies end-to-end through `partition_via_composed_frontiers` + `FormationReplay`:
/// 1. Zero settled code-family facts are ever reopened across sibling `split_count`s.
/// 2. Code-level `RejectedLaunch` on a split family rejects only that family and never
///    re-requests any of its siblings.
/// 3. Selection converges in bounded rounds with loaded residency attached to every
///    winning launch unit, and a repeat search with the settled replay completes in
///    0 formations.
#[cfg(test)]
#[test]
fn decode_split_kv_code_family_reconciliation_zero_sibling_reopening() {
    use seismic_lang::program::ConstValue;
    use seismic_lang::registry::representation;
    use seismic_measure::pricing::ObservedHistory;
    use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
    use seismic_operand::{
        DeviceCapabilities, DevicePhysics, DialectVersionFloor, HardExecutionLimits, HostNode,
        MatrixElem, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
        ReportedResidency, ResidencyLimits,
    };
    use seismic_schedule::planner::FormedKernelResources;
    use std::num::NonZeroU32;

    let device = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x52; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: seismic_operand::recipe::cuda_matrix_candidates(120, false, false)
                .into_iter()
                .filter(|atom| atom.acc != MatrixElem::F16)
                .collect(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 24,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 32_764,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(96 * 1024 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid sm_120 DeviceSpec");
    let physics = DevicePhysics::test_fixture(&device, |_| Ok(1.0)).expect("sm_120 physics");

    let precision = PrecisionContract::default();
    let src = include_str!("../../../../engine/kernels/computations/attention.seismic");
    let mut b = StagedBindings::default();
    b.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant { enum_name: "RotaryLayout".into(), ordinal: 0 },
    );
    b.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant { enum_name: "RotaryPlacement".into(), ordinal: 0 },
    );
    b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant { enum_name: "GateFunction".into(), ordinal: 0 },
    );
    b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    b.reprs.insert("A".into(), representation("bf16").unwrap());
    b.reprs.insert("K".into(), representation("bf16").unwrap());
    b.reprs.insert("V".into(), representation("bf16").unwrap());
    for (p, present) in [
        ("gate", false),
        ("fresh_k", true),
        ("fresh_v", true),
        ("query_norm", false),
        ("key_norm", false),
        ("value_norm", false),
        ("sinks", false),
        ("selection", false),
        ("selected_rows", false),
        ("selected", false),
        ("history_v", true),
    ] {
        b.optional_ports.insert(p.into(), present);
    }
    for (d, v) in [
        ("M", 1u32), ("KV", 4), ("G", 4), ("P", 32), ("S", 192),
        ("I", 0), ("U", 0), ("R", 1), ("B", 0), ("KS", 0), ("TS", 0), ("T", 8193),
    ] {
        b.known_dims.insert(d.into(), v);
    }
    let options = RowRegime::Decode
        .apply_to_options(ScheduleProgramOptions::for_device(&device).with_precision(precision.clone()));
    let mut req = EntryRequest::new(src, "attention_kv", &b, &precision, &device, &options);
    req.dispatch_regime = RegionDispatchRegime::Decode { batch_m: 1 };
    req.history_tokens = Some(ObservedHistory::from(8192u32));

    let mut formed: HashMap<[u8; 32], Arc<[FormedKernelResources]>> = HashMap::new();
    let mut rejected: HashMap<[u8; 32], RejectedLaunch> = HashMap::new();
    let mut resource_reports: HashMap<
        [u8; 32],
        Result<Arc<[FormedKernelResources]>, RejectedLaunch>,
    > = HashMap::new();
    let mut replay = FormationReplay::default();
    let mut seen_code_keys = HashSet::<[u8; 32]>::new();
    let mut rejected_one_split_family = false;
    let mut total_formations = 0usize;
    let mut rounds = 0usize;

    let selected = loop {
        rounds += 1;
        assert!(rounds <= 20, "formation loop failed to converge in {rounds} rounds");
        let lookup = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
            let key = realization_proposal_digest(composed, proposal);
            rejected
                .get(&key)
                .map(Err)
                .or_else(|| formed.get(&key).map(Ok))
                .or_else(|| {
                    realization_code_resource_proposal_digest(composed, proposal)
                        .and_then(|ck| resource_reports.get(&ck).map(Result::as_ref))
                })
        };
        let purpose = SearchPurpose {
            objective: SearchObjective::Optimize,
            admissions: None,
            comparison: None,
            denied: None,
            replay: Some(&mut replay),
            loaded: Some(
                if formed.is_empty() && rejected.is_empty() && resource_reports.is_empty() {
                    ReportSource::Cold
                } else {
                    ReportSource::Deferred(&lookup)
                },
            ),
        };
        let plan = req
            .plan_on(PlanningTarget::Calibrated(&physics), purpose)
            .expect("plan_on must succeed");
        match plan.selection {
            SearchProgress::Complete(sel) => break sel,
            SearchProgress::FormationRequired(decision) => {
                replay.request_with_cold_seed(&decision, Some(&physics), 1);
                let pending_batch: Vec<_> = replay.pending().collect();
                assert!(!pending_batch.is_empty());
                for (nodes, _elided, witness) in pending_batch {
                    let composed = witness.realization.to_arc();
                    let execution = witness.restore().into_execution(0, nodes.to_vec());
                    let digest = realization_resolved_digest(&composed, &execution);
                    let code_key = realization_code_resource_resolved_digest(&composed, &execution);
                    let dedup_key = code_key.unwrap_or(digest);
                    assert!(
                        seen_code_keys.insert(dedup_key),
                        "settled code family was reopened on round {rounds} (code_key={code_key:?})"
                    );
                    total_formations += 1;
                    if code_key.is_some() && !rejected_one_split_family {
                        rejected_one_split_family = true;
                        let reason = RejectedLaunch {
                            entry: "attention_kv".into(),
                            launch: 0,
                            detail: "synthetic driver launch rejection for split family".into(),
                        };
                        resource_reports.insert(code_key.unwrap(), Err(reason.clone()));
                        rejected.insert(digest, reason);
                    } else {
                        let reports: Arc<[FormedKernelResources]> = execution
                            .launch_units
                            .iter()
                            .map(|u| FormedKernelResources {
                                emission: seismic_schedule::planner::BarrierEmission::Generated(
                                    Default::default(),
                                ),
                                block_threads: u.launch_payload.physical_spec.block_threads,
                                max_blocks_per_sm: NonZeroU32::new(4).unwrap(),
                                registers_per_thread: 64,
                                static_shared_bytes: u.launch_payload.physical_spec.smem_bytes,
                                dynamic_shared_bytes: 0,
                                local_bytes_per_thread: if total_formations == 2 { 16 } else { 0 },
                            })
                            .collect();
                        if let Some(ck) = code_key {
                            resource_reports.insert(ck, Ok(Arc::clone(&reports)));
                        }
                        formed.insert(digest, reports);
                    }
                }
            }
        }
    };

    assert!(rejected_one_split_family, "test must exercise code-family rejection");
    assert!(
        total_formations <= 80,
        "code-family reconciliation should form at most one representative per base tile, formed {total_formations}"
    );
    let winning = selected.search_result.winning_region_alternative(0);
    assert!(
        winning.launch_units.iter().all(|u| u.loaded.is_some()),
        "winning region must carry loaded resources on every launch unit"
    );

    // Repeat with the settled replay: must complete immediately with 0 formations.
    let lookup = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
        let key = realization_proposal_digest(composed, proposal);
        rejected
            .get(&key)
            .map(Err)
            .or_else(|| formed.get(&key).map(Ok))
            .or_else(|| {
                realization_code_resource_proposal_digest(composed, proposal)
                    .and_then(|ck| resource_reports.get(&ck).map(Result::as_ref))
            })
    };
    let repeat = req
        .plan_on(
            PlanningTarget::Calibrated(&physics),
            SearchPurpose {
                objective: SearchObjective::Optimize,
                admissions: None,
                comparison: None,
                denied: None,
                replay: Some(&mut replay),
                loaded: Some(ReportSource::Deferred(&lookup)),
            },
        )
        .expect("settled repeat must succeed");
    assert!(
        matches!(repeat.selection, SearchProgress::Complete(_)),
        "settled replay must converge in 0 formations"
    );
}

/// Gate A: `STALL_GEMV_PROBE` (`dense_output`, `8192×8192` bf16, `M = 1`) on sm_120.
/// Verifies that runtime-parameterized `ContractSplit` (`split_k >= 2`):
/// 1. Collapses sibling `partitions >= 2` of the same tile into ONE code-resource family
///    with zero sibling reopenings and bounded total formations (`<= 80`).
/// 2. Propagates a driver rejection across the entire code family.
/// 3. Converges in 0 formations on settled repeat.
/// 4. Warm-after-partition-switch parity: independent cold evaluation of a sibling
///    `partitions` value inside the winning code family yields identical PTX source
///    and distinct `FixedU32(partitions)` synthetic dispatch bindings.
#[cfg(test)]
#[test]
fn contract_split_stall_gemv_probe_code_family_reconciliation_zero_sibling_reopening() {
    use seismic_lang::registry::representation;
    use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
    use seismic_operand::{
        DeviceCapabilities, DevicePhysics, DialectVersionFloor, HardExecutionLimits, HostNode,
        MatrixElem, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
        ReportedResidency, ResidencyLimits,
    };
    use seismic_schedule::planner::FormedKernelResources;
    use std::num::NonZeroU32;

    let device = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x53; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: seismic_operand::recipe::cuda_matrix_candidates(120, false, false)
                .into_iter()
                .filter(|atom| atom.acc != MatrixElem::F16)
                .collect(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 24,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 32_764,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(96 * 1024 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid sm_120 DeviceSpec");
    let physics = DevicePhysics::test_fixture(&device, |_| Ok(1.0)).expect("sm_120 physics");

    let precision = PrecisionContract::default();
    let src = include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), representation("bf16").unwrap());
    b.reprs.insert("DW".into(), representation("bf16").unwrap());
    for key in ["inject", "down_scale", "down_bound"] {
        b.optional_ports.insert(key.into(), false);
    }
    let contract = crate::execution::compile::EntryContract::new(src, "dense_output", &b, &precision).unwrap();
    let shapes: &[(&str, &[u64])] = &[
        ("residual", &[1, 1, 8192]),
        ("product", &[1, 8192]),
        ("down_weight", &[8192, 8192]),
        ("out_rows", &[1]),
        ("out", &[1, 1, 8192]),
    ];
    let b = contract.resolve_shapes(shapes, &[("IN", 0)]).unwrap();
    let options = RowRegime::Decode
        .entry_options(&device, &b, &precision)
        .unwrap();
    let req = EntryRequest::new(src, "dense_output", &b, &precision, &device, &options);

    let mut formed: HashMap<[u8; 32], Arc<[FormedKernelResources]>> = HashMap::new();
    let mut rejected: HashMap<[u8; 32], RejectedLaunch> = HashMap::new();
    let mut resource_reports: HashMap<
        [u8; 32],
        Result<Arc<[FormedKernelResources]>, RejectedLaunch>,
    > = HashMap::new();
    let mut replay = FormationReplay::default();
    let mut seen_code_keys = HashMap::<[u8; 32], (usize, Vec<usize>, String)>::new();
    let mut rejected_one_split_family = false;
    let mut total_formations = 0usize;
    let mut rounds = 0usize;

    let selected = loop {
        rounds += 1;
        assert!(rounds <= 20, "STALL_GEMV_PROBE formation loop failed to converge in {rounds} rounds");
        let lookup = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
            let key = realization_proposal_digest(composed, proposal);
            rejected
                .get(&key)
                .map(Err)
                .or_else(|| formed.get(&key).map(Ok))
                .or_else(|| {
                    realization_code_resource_proposal_digest(composed, proposal)
                        .and_then(|ck| resource_reports.get(&ck).map(Result::as_ref))
                })
        };
        let purpose = SearchPurpose {
            objective: SearchObjective::Optimize,
            admissions: None,
            comparison: None,
            denied: None,
            replay: Some(&mut replay),
            loaded: Some(
                if formed.is_empty() && rejected.is_empty() && resource_reports.is_empty() {
                    ReportSource::Cold
                } else {
                    ReportSource::Deferred(&lookup)
                },
            ),
        };
        let plan = req
            .plan_on(PlanningTarget::Calibrated(&physics), purpose)
            .expect("STALL_GEMV_PROBE plan_on must succeed");
        match plan.selection {
            SearchProgress::Complete(sel) => break sel,
            SearchProgress::FormationRequired(decision) => {
                replay.request_with_cold_seed(&decision, Some(&physics), 1);
                let pending_batch: Vec<_> = replay.pending().collect();
                assert!(!pending_batch.is_empty());
                for (nodes, _elided, witness) in pending_batch {
                    let composed = witness.realization.to_arc();
                    let execution = witness.restore().into_execution(0, nodes.to_vec());
                    let digest = realization_resolved_digest(&composed, &execution);
                    let code_key = realization_code_resource_resolved_digest(&composed, &execution);
                    let dedup_key = code_key.unwrap_or(digest);
                    let desc = format!(
                        "nodes={nodes:?} label={} ids={:?} splits={:?}",
                        execution.alternative.diagnostic_label,
                        execution
                            .launch_units
                            .iter()
                            .map(|u| u.launch_payload.physical_spec.id.as_str())
                            .collect::<Vec<_>>(),
                        execution
                            .launch_units
                            .iter()
                            .map(|u| match &u.payload {
                                TypedOpExecutionPayload::ContractMap(
                                    ContractMapPayload::ContractMultiRowWarp { realization, .. },
                                ) => realization.split.as_ref().map(|s| s.partitions),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    );
                    if let Some((prev_round, prev_nodes, prev_desc)) =
                        seen_code_keys.insert(dedup_key, (rounds, nodes.to_vec(), desc.clone()))
                    {
                        let span_info: Vec<String> = replay
                            .spans
                            .iter()
                            .map(|((ns, _), sp)| {
                                let epochs: Vec<u64> = sp
                                    .realization_evidence
                                    .iter()
                                    .map(|e| e.epoch())
                                    .collect();
                                format!(
                                    "span={ns:?} realizations={} ordinals={} resolved={} evidence_epochs={epochs:?}",
                                    sp.domain.realizations.len(),
                                    sp.ordinal_entries.len(),
                                    sp.resolved.len(),
                                )
                            })
                            .collect();
                        panic!(
                            "settled ContractSplit code family was reopened on round {rounds} \
                             (prev round {prev_round} {prev_nodes:?}: {prev_desc}) vs (now: {desc}); spans={span_info:?}"
                        );
                    }
                    total_formations += 1;
                    if code_key.is_some() && !rejected_one_split_family {
                        rejected_one_split_family = true;
                        let reason = RejectedLaunch {
                            entry: "dense_output".into(),
                            launch: 0,
                            detail: "synthetic driver launch rejection for ContractSplit family".into(),
                        };
                        resource_reports.insert(code_key.unwrap(), Err(reason.clone()));
                        rejected.insert(digest, reason);
                    } else {
                        let reports: Arc<[FormedKernelResources]> = execution
                            .launch_units
                            .iter()
                            .map(|u| FormedKernelResources {
                                emission: seismic_schedule::planner::BarrierEmission::Generated(
                                    Default::default(),
                                ),
                                block_threads: u.launch_payload.physical_spec.block_threads,
                                max_blocks_per_sm: NonZeroU32::new(4).unwrap(),
                                registers_per_thread: 64,
                                static_shared_bytes: u.launch_payload.physical_spec.smem_bytes,
                                dynamic_shared_bytes: 0,
                                local_bytes_per_thread: 0,
                            })
                            .collect();
                        if let Some(ck) = code_key {
                            resource_reports.insert(ck, Ok(Arc::clone(&reports)));
                        }
                        formed.insert(digest, reports);
                    }
                }
            }
        }
    };

    assert!(
        rejected_one_split_family,
        "STALL_GEMV_PROBE test must exercise ContractSplit code-family rejection"
    );
    assert!(
        total_formations <= 80,
        "STALL_GEMV_PROBE should form at most one representative per base tile, formed {total_formations} in {rounds} rounds"
    );
    let winning = selected.search_result.winning_region_alternative(0);
    assert!(
        winning.launch_units.iter().all(|u| u.loaded.is_some()),
        "winning region must carry loaded resources on every launch unit"
    );

    // Repeat with the settled replay: must complete immediately with 0 formations.
    let lookup = |_: &[usize], composed: &ComposedRegion, _: &ScheduleProgramOptions, proposal: &RegionAlternative| {
        let key = realization_proposal_digest(composed, proposal);
        rejected
            .get(&key)
            .map(Err)
            .or_else(|| formed.get(&key).map(Ok))
            .or_else(|| {
                realization_code_resource_proposal_digest(composed, proposal)
                    .and_then(|ck| resource_reports.get(&ck).map(Result::as_ref))
            })
    };
    let repeat = req
        .plan_on(
            PlanningTarget::Calibrated(&physics),
            SearchPurpose {
                objective: SearchObjective::Optimize,
                admissions: None,
                comparison: None,
                denied: None,
                replay: Some(&mut replay),
                loaded: Some(ReportSource::Deferred(&lookup)),
            },
        )
        .expect("settled repeat must succeed");
    assert!(
        matches!(repeat.selection, SearchProgress::Complete(_)),
        "settled replay must converge in 0 formations"
    );
}

#[test]
fn dense_expand_cuda_sm120_mma16_all_alternatives_preserve_smem_and_workgroup_traffic_parity() {
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{ConstValue, StagedBindings};
    use seismic_lang::registry::representation;
    use seismic_operand::{
        DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, HostNode,
        MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
        SubgroupContract, SubgroupOps,
    };

    let rtx5090 = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x50; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: seismic_operand::recipe::cuda_matrix_candidates(120, false, false)
                .into_iter()
                .filter(|atom| atom.acc != seismic_operand::MatrixElem::F16)
                .collect(),
            packed_dots: Vec::new(),
            storage: seismic_operand::StorageCapabilities::default(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 24,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 4,
                },
            ),
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 32_764,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx { sm_arch: 120, ptx_major: 8, ptx_minor: 7 },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "smem".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(96 * 1024 * 1024),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid rtx5090");

    let precision = PrecisionContract::default();
    let ff_src = include_str!("../../../../engine/kernels/computations/feed_forward.seismic");
    let mut b = StagedBindings::default();
    b.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant { enum_name: "GluActivation".into(), ordinal: 0 },
    );
    b.optional_ports.insert("GLU_LIMIT".into(), false);
    b.optional_ports.insert("GATE_CAP".into(), false);
    b.optional_ports.insert("UP_CAP".into(), false);
    b.reprs.insert("A".into(), representation("bf16").unwrap());
    b.reprs.insert("NW".into(), representation("f32").unwrap());
    b.reprs.insert("GW".into(), representation("q4k@mma16").unwrap());
    b.reprs.insert("UW".into(), representation("q4k@mma16").unwrap());
    b.optional_ports.insert("norm".into(), true);
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("up_scale".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b.optional_ports.insert("up_bound".into(), false);
    b.known_dims.insert("M".into(), 1);
    b.known_dims.insert("O".into(), 1);
    b.known_dims.insert("H".into(), 256);
    b.known_dims.insert("F".into(), 4);

    let options = RowRegime::Decode.entry_options(&rtx5090, &b, &precision).unwrap();
    let request = EntryRequest::new(ff_src, "dense_expand", &b, &precision, &rtx5090, &options);
    let mut replay = FormationReplay::default();
    let planned = request
        .plan_on(
            PlanningTarget::Unpriced(&rtx5090),
            SearchPurpose {
                objective: SearchObjective::Qualify,
                replay: Some(&mut replay),
                ..Default::default()
            },
        )
        .unwrap();
    let index_cache = Arc::new(crate::execution::cert::ValidatedIndexCache::default());
    let span_replay = replay.spans.values().next().expect("one span");
    assert!(!span_replay.domain.realizations.is_empty());
    for (ai, witness) in span_replay.iter().enumerate() {
        let composed = witness.realization.to_arc();
        let alt = witness.restore();
        let execution = alt.clone().into_execution(0, vec![0]);
        let span = span_bindings_for_realization(&planned.sources, &[0], &[], Arc::clone(&composed));
        let compiled = request
            .compile(
                &span,
                RegionImplementation::Scheduled(&execution, witness.verified.materialize()),
            )
            .unwrap_or_else(|e| panic!("a{ai} compile failed: {e}"));
        let prepared = compiled.prepare("dense_expand", &b, &rtx5090, Arc::clone(&index_cache));
        let lowered = prepared.lowered_kernels();
        for (li, u) in execution.launch_units.iter().enumerate() {
            let s = &u.launch_payload.physical_spec;
            let k = &lowered[li];
            let emitted_smem = k.static_smem_bytes.saturating_add(k.dynamic_smem_bytes);
            if s.smem_bytes == 0 {
                assert_eq!(
                    emitted_smem, 0,
                    "a{ai}_k{li} ({}): zero-SMEM scheduled launch must emit 0 SMEM (got {emitted_smem} B)",
                    s.id,
                );
            }
            assert!(
                emitted_smem == 0 || s.workgroup_traffic.is_some(),
                "a{ai}_k{li} ({}): nonzero emitted SMEM ({emitted_smem} B) must carry priced workgroup_traffic",
                s.id,
            );
            let sites = k.barrier_sites.expect("generated PTX barrier sites");
            assert_ne!(
                sites.workgroup_demand(s.dynamic_barriers_per_cta),
                seismic_schedule::planner::EventDemand::Unresolved,
                "a{ai}_k{li} ({}): emitted barrier sites {sites:?} must reconcile with {:?}",
                s.id,
                s.dynamic_barriers_per_cta,
            );
        }
    }
}

#[cfg(test)]
#[test]
fn bijective_elided_wire_normalization_shares_compositions_across_layers() {
    let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 0)));
    let src = "fn increment(x: &[3] f32) -> [3] f32 { par for i in 0..3 { x[i] + 1.0 } }";
    let base_spec = RegionEntrySourceSpec {
        source: src,
        entry_name: "increment".into(),
        bindings: StagedBindings::default(),
        precision: PrecisionContract::default_fidelity_margin(),
        port_wires: vec![],
        barrier_flags: OpBarrierFlags::default(),
        shared_input_key: None,
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };
    let lifted = lift_computation_entry_for_region(
        base_spec.source,
        &base_spec.entry_name,
        &base_spec.bindings,
        &base_spec.precision,
    )
    .unwrap();

    let make_layer = |wire_id: RegionValueId| -> (SourceEntry, SourceEntry) {
        let wire = |is_producer| RegionPortWire::Intermediate {
            value_id: wire_id,
            is_producer,
            byte_size: 12,
            escaped_external: false,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        };
        let mut prod_spec = base_spec.clone();
        prod_spec.port_wires = vec![(result_port_name(0), wire(true))];
        let (prod, _, _) = prepare_source(&prod_spec, lifted.clone()).unwrap();

        let mut cons_spec = base_spec.clone();
        cons_spec.port_wires = vec![("x".into(), wire(false))];
        let (cons, _, _) = prepare_source(&cons_spec, lifted.clone()).unwrap();
        (prod, cons)
    };

    // Layer 0 uses global RegionValueId(7); Layer 1 uses global RegionValueId(42).
    let (l0_p, l0_c) = make_layer(RegionValueId(7));
    let (l1_p, l1_c) = make_layer(RegionValueId(42));
    let sources = [l0_p, l0_c, l1_p, l1_c];

    let mut comps = Compositions::default();
    let layer0_ptr = {
        let span0 = source_span(
            &sources,
            RegionDispatchRegime::General,
            &[0, 1],
            &[RegionValueId(7)],
            &device,
            Some(&mut comps),
        )
        .unwrap();
        assert_eq!(comps.len(), 1);
        Arc::as_ptr(&span0.composed)
        // Drop span0 before looking up layer 1: strong Arc in Compositions must
        // keep the cached ComposedRegion alive (crucial for SearchObjective::Qualify
        // where `recording` is `None`).
    };

    let span1 = source_span(
        &sources,
        RegionDispatchRegime::General,
        &[2, 3],
        &[RegionValueId(42)],
        &device,
        Some(&mut comps),
    )
    .unwrap();
    assert_eq!(comps.len(), 1, "layer 1 must hit layer 0's normalized Compositions entry");
    assert_eq!(
        Arc::as_ptr(&span1.composed),
        layer0_ptr,
        "strong Compositions cache must return the exact same Arc<ComposedRegion> across layers"
    );
    assert!(
        span1.composed.intermediate_tensors.contains_key(&RegionValueId(0)),
        "elided wire must normalize to span-local RegionValueId(0)"
    );
}

#[cfg(test)]
#[test]
fn single_owner_identity_distinguishes_matrix_wy_and_ignores_specialization_key() {
    use seismic_operand::{
        MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    };
    use seismic_schedule::planner::{CandidateEligibility, ComputeDemand, EventDemand, InstructionDemand};
    use seismic_schedule::planning::providers::scan_wy::{MatrixWyPhasePlan, MatrixWyTileConfig};
    use seismic_schedule::planning::providers::{
        ExecutionPhaseSpec, FrontierAlternative, ScanWyPayload,
    };
    use seismic_schedule::scratch::DerivedFenceScope;

    let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 0)));
    let src = "fn add_one(x: &[3] f32, y: &mut [3] f32) { par for i in 0..3 { y[i] = x[i] + 1.0; } }";
    let spec = RegionEntrySourceSpec {
        source: src,
        entry_name: "add_one".into(),
        bindings: StagedBindings::default(),
        precision: PrecisionContract::default_fidelity_margin(),
        port_wires: vec![],
        barrier_flags: OpBarrierFlags::default(),
        shared_input_key: None,
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };
    let (source, _, _) = prepare_program_source(&spec, &spec.precision).unwrap();
    let composed = compose_source_entries_span(
        &[source],
        RegionDispatchRegime::General,
        &[0],
        &[],
        &device,
    )
    .unwrap()
    .composed;

    let sample_atom = |elem: MatrixElem| MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 16,
        a: elem,
        b: elem,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    let make_wy_proposal = |mma_atom: Option<MatrixAtomSpec>,
                            stage_dtype: Option<DType>,
                            spec_key: &str,
                            min_extent: u64,
                            preserves_exact_order: bool|
     -> RegionAlternative {
        let plan = MatrixWyPhasePlan {
            tile: MatrixWyTileConfig {
                chunk_c: 64,
                bv: 32,
                w_cap: 128,
                block_threads: 128,
                subgroup_width: 32,
            },
            mma_atom,
            mma_atom_index: Some(0),
            stage_dtype,
            smem_bytes: 16384,
            p_stage_d: 0,
            p_phase1a_read_d: 1,
            p_stage_long: 2,
            p_long_read: 3,
            p_phase1bc_write: 4,
            p_phase2_read: 5,
            p_phase3ab_write: 6,
            p_end: 7,
            d_c_has_alias: false,
            reduce_phases: vec![(1, 2)],
        };
        let elig = CandidateEligibility {
            min_extent,
            max_extent: Some(256),
            divisibility: 1,
        };
        let phys = PhysicalCandidateSpec {
            id: format!("wy_{spec_key}"),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [4, 1, 1],
            smem_bytes: 16384,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(1024.0),
            link_us: 0.0,
            global_bytes: 4096,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: InstructionDemand::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(2),
            launch_count: 1,
        };
        let alt = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(Box::new(plan))),
            diagnostic_label: "scan_wy",
            phases: vec![ExecutionPhaseSpec::single_launch(0, "scan_wy")],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: elig.clone(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: phys,
        };
        let fa = FrontierAlternative::new(
            alt,
            LaunchLocalSmemLayout {
                total_smem_bytes: 16384,
                allocations: Vec::new(),
            },
            Vec::new(),
            ContinuationSignature::global_row_major(None, 16, &elig),
            EffectBarrierContract {
                max_fence_scope: Some(DerivedFenceScope::Threadgroup),
                preserves_exact_order,
                has_external_sync: false,
            },
            1.0,
        );
        RegionAlternative::from_frontier_alternative(fa)
    };

    let base = make_wy_proposal(Some(sample_atom(MatrixElem::F16)), Some(DType::F16), "spec_a", 1, false);
    let diag_only = make_wy_proposal(Some(sample_atom(MatrixElem::F16)), Some(DType::F16), "spec_totally_different", 1, false);
    let diff_atom = make_wy_proposal(Some(sample_atom(MatrixElem::BF16)), Some(DType::F16), "spec_a", 1, false);
    let diff_stage = make_wy_proposal(Some(sample_atom(MatrixElem::F16)), Some(DType::BF16), "spec_a", 1, false);
    let diff_simt = make_wy_proposal(None, None, "spec_a", 1, false);
    let diff_domain = make_wy_proposal(Some(sample_atom(MatrixElem::F16)), Some(DType::F16), "spec_a", 16, false);
    let diff_effects = make_wy_proposal(Some(sample_atom(MatrixElem::F16)), Some(DType::F16), "spec_a", 1, true);

    let key = |ra: &RegionAlternative| canonical_group_key(&composed, ra, 0..ra.launch_units.len());

    // Proposal & resolved digests must match identically.
    assert_eq!(
        proposal_digest(&base),
        resolved_plan_digest(&base.clone().into_execution(0, vec![0])),
    );

    // Diagnostic candidate id MUST NOT perturb any projection.
    assert_eq!(proposal_digest(&base), proposal_digest(&diag_only));
    assert_eq!(key(&base), key(&diag_only));

    // Every semantic difference (MatrixChunkedWy mma_atom/stage_dtype, DomainGuard,
    // EffectBarrierContract) MUST be distinguished by BOTH digests and canonical_group_key.
    for (label, other) in [
        ("diff_atom", &diff_atom),
        ("diff_stage", &diff_stage),
        ("diff_simt", &diff_simt),
        ("diff_domain", &diff_domain),
        ("diff_effects", &diff_effects),
    ] {
        assert_ne!(proposal_digest(&base), proposal_digest(other), "{label}: proposal_digest collision");
        assert_ne!(key(&base), key(other), "{label}: canonical_group_key collision");
    }

    // Zero-clone RegionCache lookup verifies hit/miss/digest separation.
    let mut cache = RegionCache::<u32>::new();
    let d1 = proposal_digest(&base);
    let d2 = proposal_digest(&diff_atom);
    cache.insert(composed.cache_key.clone(), d1, 11);
    assert_eq!(cache.get(&composed.cache_key, d1), Some(&11));
    assert_eq!(cache.get(&composed.cache_key, d2), None);
    assert!(cache.contains(&composed.cache_key, d1));
    assert!(!cache.contains(&composed.cache_key, d2));
}

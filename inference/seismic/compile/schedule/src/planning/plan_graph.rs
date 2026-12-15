//! Ordered, control- and effect-preserving schedule plan graph (`PlanGraph`).
//!
//! Replaces the old unordered `DirectScheduleSummary` bag-of-Vecs walk with a
//! single authoritative IR-order plan graph that preserves:
//! 1. Exact program order and stable `StmtId`s / `RegionId`s
//! 2. Exact enclosing control guards (`If`, `ParFor`, `SeqFor`, `While`, `RingAwait`, `RingStream`, ...)
//! 3. Live tensor + `StorageId` read/write effect versions (preventing `PreQuantizeActI8` or any
//!    paired-contraction transform from hoisting across an intervening write or control boundary)
//! 4. Explicit output obligations (`BufferCert`, `ScalarOutput`, `Lease*`, `Collective`, `Protocol`)

use std::collections::{HashMap, HashSet};

use seismic_lang::precision::{ObservableTarget, PrecisionContract};
use seismic_lang::types::DType;
use seismic_lang::program::{CollectiveOp, MemoryScope};
use seismic_loop_ir::compute::{EntryInstanceId, OriginEffect, OriginRole, SourceOrigin};
use seismic_loop_ir::compute::{
    ComputationBlock, CertifiedLaw, InputTransform, IterationDomain, LeaseValId, Computation,
    MemoryEffect, RecurrenceLaw, ReduceOutput, RingId, ScatterMonoidOp, Statement, ViewDecl,
};
use seismic_loop_ir::{
    AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, StmtId,
    StorageId, SymExpr, TensorId, TensorRole, ValId, WorkDomainId,
};
use seismic_operand::{DeviceSpec, DialectVersionFloor};
use seismic_topology::Identity;

use crate::planning::collective::PairwiseLinks;
use crate::planning::region_compose::{
    ComposedRegion, ConstFactScope, ProofObligation, ValEquiv,
};
use crate::planning::{
    build_protocol_graph, can_share_contract_input_transform,
    schedule_contract_for_device_spec,
    schedule_reduce_with_context_for_device_spec, schedule_scan_for_device_spec,
    LinkCurve, PairedContractionGroup, ProtocolGraph,
    ProtocolNodeId, ProtocolOp, ReduceScheduleContext, ReduceScheduleKind,
    CollectiveRequirement, ScheduledContract, ScheduledReduce,
    ScheduledScan, TileRegime,
};
use crate::{ScheduleError, StepNodeId};

/// Stable identifier of a lexical control region inside [`PlanGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionId(pub usize);

/// Which arm of a `RingAwait` / `RingStream` encloses a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RingArmKind {
    Ready,
    TimedOut,
    Cancelled,
}

/// Exact enclosing control guard preserved from `ComputationBlock` / `Statement`.
#[derive(Clone, Debug, PartialEq)]
pub enum ControlGuard {
    IfThen {
        stmt_id: StmtId,
        cond: PureExpr,
    },
    IfElse {
        stmt_id: StmtId,
        cond: PureExpr,
    },
    ParFor {
        stmt_id: StmtId,
        domain: WorkDomainId,
        axes: Vec<IterationDomain>,
    },
    SeqFor {
        stmt_id: StmtId,
        domain: WorkDomainId,
        axes: Vec<IterationDomain>,
    },
    While {
        stmt_id: StmtId,
        domain: WorkDomainId,
        cond: PureExpr,
    },
    ReduceByIndex {
        stmt_id: StmtId,
        domain: WorkDomainId,
        iter_domain: IterationDomain,
    },
    RingAwaitArm {
        stmt_id: StmtId,
        ring: RingId,
        arm: RingArmKind,
    },
    RingStreamItem {
        stmt_id: StmtId,
        ring: RingId,
        item_axis: AxisId,
    },
    RingStreamArm {
        stmt_id: StmtId,
        ring: RingId,
        arm: RingArmKind,
    },
    ContractEpilogue {
        stmt_id: StmtId,
    },
    ReducePrePrune {
        stmt_id: StmtId,
    },
    ReduceElement {
        stmt_id: StmtId,
    },
    ScanStep {
        stmt_id: StmtId,
    },
}

/// One lexical control region in [`PlanGraph`], forming an ordered tree.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionNode {
    pub id: RegionId,
    pub parent: Option<RegionId>,
    pub scope: ControlScopeId,
    pub domain: WorkDomainId,
    /// Guard entering this region from `parent` (`None` for the root body region).
    pub entry_guard: Option<ControlGuard>,
    /// Indices into `PlanGraph::ops` directly owned by this region, in exact program order.
    pub op_indices: Vec<usize>,
    /// Direct child regions in exact program order.
    pub children: Vec<RegionId>,
}

/// Observed tensor/storage access with its exact memory version at this program point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StorageAccess {
    pub tensor: TensorId,
    pub storage: Option<StorageId>,
    pub tensor_version: u64,
    pub storage_version: u64,
}

/// Read/write and synchronization effects observed at a [`ScheduledOp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpEffects {
    pub reads: Vec<StorageAccess>,
    pub writes: Vec<StorageAccess>,
    pub memory_effect: MemoryEffect,
    /// Monotonic epoch incremented across `Publish`, `Collective`, `Ring*`, and `While` boundaries.
    pub barrier_epoch: u64,
}

/// Explicit output/effect obligation attached to a [`ScheduledOp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputObligation {
    BufferCert {
        tensor: TensorId,
        storage: Option<StorageId>,
    },
    ScalarOutput {
        val: ValId,
        dtype: DType,
    },
    LeaseProduce {
        ring: RingId,
        lease: LeaseValId,
    },
    LeaseConsume {
        ring: RingId,
        lease: LeaseValId,
    },
    Collective {
        op: CollectiveOp,
        src: TensorId,
        dst: TensorId,
        memory_scope: MemoryScope,
    },
    Protocol {
        node_id: ProtocolNodeId,
        op: ProtocolOp,
    },
}

/// Scheduled elementwise / structured map operation in [`PlanGraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledMap {
    pub origin: SourceOrigin,
    pub domain: WorkDomainId,
    pub memory_effect: MemoryEffect,
    pub exact_required: bool,
    /// Durable reference to the enclosing region and normalized body statements.
    pub region: RegionId,
    pub stmt_ids: Vec<StmtId>,
    /// Explicit tensor access maps (inputs read, outputs written).
    pub input_tensors: Vec<TensorId>,
    pub output_tensors: Vec<TensorId>,
    /// Enclosing control guards from outermost to innermost.
    pub guards: Vec<ControlGuard>,
}

/// Collision / reduction law governing concurrent writes for an indexed access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexedAccessCollisionLaw {
    /// Read-only indirect gather or lazy table lookup (no write collisions).
    ReadOnlyGather,
    /// Indirect store without a uniqueness certificate (ordered / last-writer-wins).
    UncheckedScatterOverwrite,
    /// Indirect scatter-reduction with an explicit associative/commutative monoid and uniqueness flag.
    ScatterReduce {
        op: ScatterMonoidOp,
        index_certified_unique: bool,
    },
}

/// Scheduled indexed gather / scatter / table access in [`PlanGraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledIndexedAccess {
    pub origin: SourceOrigin,
    pub domain: WorkDomainId,
    pub memory_effect: MemoryEffect,
    pub exact_required: bool,
    pub is_scatter: bool,
    /// Durable reference to the enclosing/body region and normalized body statements.
    pub region: RegionId,
    pub stmt_ids: Vec<StmtId>,
    /// Explicit tensor access maps (inputs read, outputs written).
    pub input_tensors: Vec<TensorId>,
    pub output_tensors: Vec<TensorId>,
    /// Explicit collision / reduction law governing concurrent writes.
    pub collision_law: IndexedAccessCollisionLaw,
    /// Iteration domain (preserving ragged/span/range semantics for `ReduceByIndex`).
    pub iter_domain: Option<IterationDomain>,
    /// Enclosing control guards from outermost to innermost.
    pub guards: Vec<ControlGuard>,
}

/// Ordering and raggedness semantics for an explicitly ordered region.
#[derive(Clone, Debug, PartialEq)]
pub enum OrderedRegionSemantics {
    /// A reached failure suppresses every subsequent effect, even for a dead result.
    Check,
    /// Deterministic sequential loop over `axes` (may include `RaggedRange` / `SpanList` / `Chained`).
    SequentialFor {
        axes: Vec<IterationDomain>,
        has_ragged_or_dynamic_domain: bool,
    },
    /// Data-dependent `While` loop with condition expression and loop-carried state count.
    DataDependentWhile {
        cond: PureExpr,
        carry_count: usize,
    },
}

/// Scheduled explicitly ordered scalar / control region in [`PlanGraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledOrderedRegion {
    pub origin: SourceOrigin,
    pub domain: WorkDomainId,
    pub memory_effect: MemoryEffect,
    pub exact_required: bool,
    /// Durable reference to the body region and normalized statements executed inside it.
    pub body_region: RegionId,
    pub stmt_ids: Vec<StmtId>,
    /// Explicit tensor access maps observed within this ordered region.
    pub input_tensors: Vec<TensorId>,
    pub output_tensors: Vec<TensorId>,
    /// Exact ordering and raggedness semantics.
    pub order_semantics: OrderedRegionSemantics,
    /// Enclosing control guards from outermost to innermost.
    pub guards: Vec<ControlGuard>,
}

/// Scheduled decision payload for one [`ScheduledOp`].
#[derive(Clone, Debug, PartialEq)]
pub enum ScheduledOpKind {
    Contract {
        scheduled: ScheduledContract,
        /// Index into `PlanGraph::paired_contractions`.
        pair_group: usize,
    },
    Reduce(ScheduledReduce),
    Scan(ScheduledScan),
    Map(ScheduledMap),
    IndexedAccess(ScheduledIndexedAccess),
    OrderedRegion(ScheduledOrderedRegion),
    Collective {
        requirement: CollectiveRequirement,
        protocol_node: ProtocolNodeId,
    },
    Protocol {
        node_id: ProtocolNodeId,
        op: ProtocolOp,
    },
}

/// One ordered, control- and effect-preserving scheduled operation.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledOp {
    pub origin: SourceOrigin,
    pub stmt_id: StmtId,
    pub region: RegionId,
    pub domain: WorkDomainId,
    /// Enclosing control guards from outermost to innermost.
    pub guards: Vec<ControlGuard>,
    pub effects: OpEffects,
    pub obligations: Vec<OutputObligation>,
    pub kind: ScheduledOpKind,
}

impl ScheduledOpKind {
    pub(crate) fn is_check(&self) -> bool {
        matches!(self, Self::OrderedRegion(region)
            if matches!(region.order_semantics, OrderedRegionSemantics::Check))
    }
}

/// Symbolic axis roles shared by contraction and movement cost estimates.
/// A symbol used in several roles must be priced once, independently of op
/// order. Prefer the served row count, then a matrix width, to a unit group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ContractAxisRole {
    Group,
    Width,
    Rows,
}

/// Graph-wide roles of symbolic dimension leaves and the serving row count.
/// These are hints for costing, separate from execution constraints.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContractAxes {
    pub(super) batch_rows: Option<u32>,
    pub(super) roles: HashMap<SymExpr, ContractAxisRole>,
}

impl ContractAxes {
    fn record(&mut self, symbol: SymExpr, role: ContractAxisRole) {
        self.roles
            .entry(symbol)
            .and_modify(|r| *r = (*r).max(role))
            .or_insert(role);
    }

    // A later wire or repack can join dimensions recorded early in the walk.
    // Merge roles at the final representative before propagating to aliases.
    fn resolve_aliases(&mut self, equiv: &ValEquiv) {
        for (v, root) in equiv.parameter_aliases() {
            if let Some(&role) = self.roles.get(&SymExpr::Param(v)) {
                self.record(SymExpr::Param(root), role);
            }
        }
        for (v, root) in equiv.parameter_aliases() {
            if let Some(&role) = self.roles.get(&SymExpr::Param(root)) {
                self.roles.insert(SymExpr::Param(v), role);
            }
        }
    }

    fn observe(&mut self, spec: &seismic_loop_ir::compute::ContractSpec) {
        use ContractAxisRole::*;
        for (axes, role) in [
            (&spec.batch_axes, Group),
            (&spec.m_axes, Rows),
            (&spec.n_axes, Width),
            (&spec.k_axes, Width),
        ] {
            for axis in axes {
                let extent = axis.extent.simplify();
                // Composite dimensions are evaluated from their factors. A
                // role on a product does not apply to every factor in it.
                if matches!(
                    extent,
                    SymExpr::Param(_) | SymExpr::Axis(_) | SymExpr::Extent { .. }
                ) {
                    self.record(extent, role);
                }
            }
        }
    }
}

/// Ordered, control- and effect-preserving schedule plan graph.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanGraph {
    pub entry_instance: EntryInstanceId,
    pub root_region: RegionId,
    pub regions: Vec<RegionNode>,
    /// All scheduled operations in exact program order.
    pub ops: Vec<ScheduledOp>,
    /// Control- and effect-safe sibling contraction groups.
    pub paired_contractions: Vec<PairedContractionGroup>,
    /// Verified acyclic protocol dependency graph.
    pub protocol_graph: ProtocolGraph,
    /// Shared axis roles and served rows for ranking, separate from proven facts.
    pub contract_axes: ContractAxes,
    /// Observed or forecast visible history per local attention entry.
    /// A valuation input only, never a static length or launch guard.
    pub history_tokens: HashMap<EntryInstanceId, seismic_measure::pricing::ObservedHistory>,
    /// Observed or forecast per-segment recurrent scan visits per local entry,
    /// strictly distinct by type from attention KV depths (`history_tokens`).
    pub scan_visits: HashMap<EntryInstanceId, seismic_measure::pricing::RecurrentScanVisits>,
    /// Scoped symbolic equivalence and per-instance fact tables.
    pub val_equiv: ValEquiv,
    /// Generated proof obligations consumed during scheduling and runtime bind.
    pub proof_obligations: Vec<ProofObligation>,
}

impl PlanGraph {
    /// Look up a scheduled op by its exact [`SourceOrigin`].
    pub fn op_for_origin(&self, origin: SourceOrigin) -> Option<&ScheduledOp> {
        self.ops.iter().find(|op| op.origin == origin)
    }

    /// Look up a scheduled op by its original `Computation` [`StmtId`].
    pub fn op_for_stmt(&self, stmt_id: StmtId) -> Option<&ScheduledOp> {
        self.ops.iter().find(|op| op.stmt_id == stmt_id)
    }

    /// Resolve the authoritative [`SourceOrigin`] for a `StmtId` in this plan graph.
    pub fn origin_for(&self, stmt_id: StmtId) -> SourceOrigin {
        if let Some(op) = self.op_for_stmt(stmt_id) {
            return op.origin;
        }
        SourceOrigin {
            entry_instance: self.entry_instance,
            stmt_id,
        }
    }

    /// Iterate over all scheduled reductions in program order.
    pub fn reductions(&self) -> impl Iterator<Item = (StmtId, &ScheduledReduce)> {
        self.ops.iter().filter_map(|op| match &op.kind {
            ScheduledOpKind::Reduce(r) => Some((op.stmt_id, r)),
            _ => None,
        })
    }

    /// Iterate over all scheduled scans in program order.
    pub fn scans(&self) -> impl Iterator<Item = (StmtId, &ScheduledScan)> {
        self.ops.iter().filter_map(|op| match &op.kind {
            ScheduledOpKind::Scan(s) => Some((op.stmt_id, s)),
            _ => None,
        })
    }

    /// Iterate over all logical collective requirements in program order.
    pub fn collectives(&self) -> impl Iterator<Item = (StmtId, &CollectiveRequirement)> {
        self.ops.iter().filter_map(|op| match &op.kind {
            ScheduledOpKind::Collective { requirement, .. } => Some((op.stmt_id, requirement)),
            _ => None,
        })
    }

    /// Iterate over all scheduled contractions in program order.
    pub fn contracts(&self) -> impl Iterator<Item = (StmtId, &ScheduledContract, usize)> {
        self.ops.iter().filter_map(|op| match &op.kind {
            ScheduledOpKind::Contract {
                scheduled,
                pair_group,
            } => Some((op.stmt_id, scheduled, *pair_group)),
            _ => None,
        })
    }

    /// Iterate over all scheduled maps in program order.
    pub fn maps(&self) -> impl Iterator<Item = (StmtId, &ScheduledMap)> {
        self.ops.iter().filter_map(|op| match &op.kind {
            ScheduledOpKind::Map(m) => Some((op.stmt_id, m)),
            _ => None,
        })
    }

    /// Iterate over all scheduled indexed accesses (gathers / scatters) in program order.
    pub fn indexed_accesses(&self) -> impl Iterator<Item = (StmtId, &ScheduledIndexedAccess)> {
        self.ops.iter().filter_map(|op| match &op.kind {
            ScheduledOpKind::IndexedAccess(ia) => Some((op.stmt_id, ia)),
            _ => None,
        })
    }

    /// Iterate over all scheduled explicitly ordered regions in program order.
    pub fn ordered_regions(&self) -> impl Iterator<Item = (StmtId, &ScheduledOrderedRegion)> {
        self.ops.iter().filter_map(|op| match &op.kind {
            ScheduledOpKind::OrderedRegion(or) => Some((op.stmt_id, or)),
            _ => None,
        })
    }
}

/// Target in `CompiledArtifact::step_graph()` bound to one [`ScheduledOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScheduledTarget {
    /// Bound to a specific [`crate::ScheduledNode`] inside `StepNode::Kernel`.
    KernelNode {
        step_node: StepNodeId,
        node_index: usize,
    },
    /// Bound to a whole-step non-kernel [`StepNode`] (`HostWait`, `HostPublish`, `RequestPages`, `AwaitPages`).
    StepNode(StepNodeId),
    /// Legally eliminated during scheduling (backed by `WorkDomainStatus::ProvenEliminated`).
    Eliminated { domain: WorkDomainId },
}
/// Hazard edge derived strictly from the emitted [`StepGraph`] and its origin attributions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmittedHazardKind {
    ReadAfterWrite,
    WriteAfterRead,
    WriteAfterWrite,
    PublicationBarrier,
}

/// One concrete hazard derived from the emitted graph between two emitted targets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedHazard {
    pub from_target: ScheduledTarget,
    pub from_origin: SourceOrigin,
    pub to_target: ScheduledTarget,
    pub to_origin: SourceOrigin,
    pub tensor: TensorId,
    pub storage: Option<StorageId>,
    pub kind: EmittedHazardKind,
}

/// Live range of a tensor derived strictly from emitted step execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmittedLiveRange {
    pub tensor: TensorId,
    pub storage: Option<StorageId>,
    pub first_step: StepNodeId,
    pub last_step: StepNodeId,
}

/// Rounding / precision point derived strictly from an emitted realization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedRoundingPoint {
    pub origin: SourceOrigin,
    pub target: ScheduledTarget,
    pub role: OriginRole,
    pub accum_dtype: Option<DType>,
    pub exact_required: bool,
}

/// Per-launch verification that emitted SMEM and storage bindings match the sealed schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EmittedLaunchBijection {
    pub launch_index: usize,
    pub expected_smem_bytes: u32,
    pub emitted_smem_bytes: u32,
    pub storage_bijection_ok: bool,
}

/// How a single `PlanGraph` [`SourceOrigin`] is covered in the emitted [`StepGraph`],
/// distinguishing N:M fusion/fission, protocol step realization, and checked elimination
/// from 1:1 per-launch physical bijection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OriginCoverageKind {
    /// Realized in `M >= 1` emitted targets (`M > 1` = fission/split; shared targets
    /// across `N > 1` distinct origins = fusion; includes both `KernelNode` and protocol `StepNode`).
    Emitted {
        targets: Vec<ScheduledTarget>,
        roles: Vec<OriginRole>,
        effects: Vec<OriginEffect>,
    },
    /// Legally eliminated with a checked `WorkDomainStatus::ProvenEliminated` reason
    /// and zero uneliminated mandatory observable effects.
    CheckedEliminated {
        domain: WorkDomainId,
        reason: String,
    },
}

/// Per-origin N:M realization coverage entry in [`EmittedGraphAnalysis`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OriginCoverageEntry {
    pub origin: SourceOrigin,
    pub kind: OriginCoverageKind,
}

/// Hazards, liveness, and rounding points derived directly from the emitted graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedGraphAnalysis {
    pub hazards: Vec<EmittedHazard>,
    pub live_ranges: Vec<EmittedLiveRange>,
    pub rounding_points: Vec<EmittedRoundingPoint>,
    /// 1:1 per-emitted-launch physical SMEM and storage binding bijection checks.
    pub launch_bijection_checks: Vec<EmittedLaunchBijection>,
    /// N:M per-origin coverage across fusion, fission, protocol steps, and checked elimination.
    pub origin_coverage: Vec<OriginCoverageEntry>,
    pub unaccounted_origins: Vec<SourceOrigin>,
}

impl EmittedGraphAnalysis {
    /// Fail-closed verification that:
    /// 1. **N:M origin coverage:** every [`SourceOrigin`] in `plan_graph.ops` is accounted for
    ///    (zero `unaccounted_origins`, every op either realized in `>= 1` emitted target with a
    ///    matching role/effect — including fusion, fission, and protocol steps — or backed by a
    ///    checked elimination carrying no mandatory observable effect).
    /// 2. **1:1 per-launch physical bijection:** every emitted launch's SMEM bytes and storage
    ///    bindings match the sealed schedule.
    pub fn verify_realization_bijection(&self, plan_graph: &PlanGraph) -> Result<(), String> {
        if !self.unaccounted_origins.is_empty() {
            return Err(format!(
                "EmittedGraphAnalysis realization bijection failed: {} unaccounted source origin(s) out of {} planned ops: {:?}",
                self.unaccounted_origins.len(),
                plan_graph.ops.len(),
                self.unaccounted_origins
            ));
        }

        let coverage_by_origin: HashMap<SourceOrigin, &OriginCoverageEntry> = self
            .origin_coverage
            .iter()
            .map(|c| (c.origin, c))
            .collect();
        for op in &plan_graph.ops {
            let Some(cov) = coverage_by_origin.get(&op.origin) else {
                return Err(format!(
                    "EmittedGraphAnalysis realization bijection failed: planned op {:?} (origin {:?}) missing from origin_coverage",
                    op.kind, op.origin
                ));
            };
            match &cov.kind {
                OriginCoverageKind::Emitted { targets, roles, .. } => {
                    if targets.is_empty() {
                        return Err(format!(
                            "EmittedGraphAnalysis origin {:?} marked Emitted with zero targets",
                            op.origin
                        ));
                    }
                    if !roles.iter().any(|&r| realization_role_matches_op(op, r)) {
                        return Err(format!(
                            "EmittedGraphAnalysis origin {:?} has emitted roles {:?} incompatible with op {:?}",
                            op.origin, roles, op.kind
                        ));
                    }
                }
                OriginCoverageKind::CheckedEliminated { reason, .. } => {
                    if reason.trim().is_empty() {
                        return Err(format!(
                            "EmittedGraphAnalysis origin {:?} marked CheckedEliminated with empty reason",
                            op.origin
                        ));
                    }
                    if op_has_mandatory_observable_effect(op) {
                        return Err(format!(
                            "EmittedGraphAnalysis origin {:?} carries a mandatory observable effect and cannot be eliminated",
                            op.origin
                        ));
                    }
                }
            }
        }

        for check in &self.launch_bijection_checks {
            if check.emitted_smem_bytes != check.expected_smem_bytes {
                return Err(format!(
                    "EmittedGraphAnalysis launch {} SMEM mismatch: expected {} bytes, emitted {} bytes",
                    check.launch_index, check.expected_smem_bytes, check.emitted_smem_bytes
                ));
            }
            if !check.storage_bijection_ok {
                return Err(format!(
                    "EmittedGraphAnalysis launch {} storage bijection failed",
                    check.launch_index
                ));
            }
        }
        Ok(())
    }
}

/// Active contraction group candidate tracked per
/// `(region, barrier_epoch, source_tensor, source_view_version, m_extents, transform)`.
struct ActiveContractGroup {
    group_index: usize,
    region: RegionId,
    barrier_epoch: u64,
    source_tensor: TensorId,
    source_tensor_version: u64,
    source_storage_version: u64,
    m_extents: Vec<SymExpr>,
    transform: Option<InputTransform>,
}

/// Explicit directed link authorizations and resolved rank identities for
/// multi-rank collective lowering inside [`build_plan_graph_with_links_for_device_spec`].
#[derive(Clone, Copy, Debug)]
pub struct CollectiveLinkAuth<'a> {
    pub links: &'a PairwiseLinks,
    pub ordered_ranks: &'a [Identity],
}

struct PlanGraphBuilder<'a> {
    entry_instance: EntryInstanceId,
    stmt_origin_map: Option<&'a HashMap<StmtId, SourceOrigin>>,
    computation: &'a Computation,
    device: &'a DeviceSpec,
    precision: &'a PrecisionContract,
    contract_axes: ContractAxes,
    attention_options: Option<&'a crate::ScheduleProgramOptions>,
    link_curve: Option<&'a LinkCurve>,
    collective_links: Option<CollectiveLinkAuth<'a>>,
    tensor_to_storage: HashMap<TensorId, StorageId>,
    tensor_roles: HashMap<TensorId, TensorRole>,
    physical_views: HashMap<TensorId, &'a PhysicalView>,
    loaded_vals: HashMap<ValId, Vec<TensorId>>,
    tensor_versions: HashMap<TensorId, u64>,
    storage_versions: HashMap<StorageId, u64>,
    barrier_epoch: u64,
    regions: Vec<RegionNode>,
    ops: Vec<ScheduledOp>,
    paired_contractions: Vec<PairedContractionGroup>,
    active_contract_groups: Vec<ActiveContractGroup>,
    protocol_by_stmt: HashMap<StmtId, (ProtocolNodeId, ProtocolOp)>,
    guard_stack: Vec<ControlGuard>,
    val_equiv: ValEquiv,
    proof_obligations: Vec<ProofObligation>,
}

impl<'a> PlanGraphBuilder<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        entry_instance: EntryInstanceId,
        stmt_origin_map: Option<&'a HashMap<StmtId, SourceOrigin>>,
        computation: &'a Computation,
        device: &'a DeviceSpec,
        precision: &'a PrecisionContract,
        batch_rows: Option<u32>,
        attention_options: Option<&'a crate::ScheduleProgramOptions>,
        link_curve: Option<&'a LinkCurve>,
        collective_links: Option<CollectiveLinkAuth<'a>>,
        protocol_graph: &ProtocolGraph,
        mut val_equiv: ValEquiv,
        initial_obligations: Vec<ProofObligation>,
    ) -> Self {
        let mut tensor_to_storage = HashMap::new();
        let mut tensor_roles = HashMap::new();
        let mut physical_views = HashMap::new();

        for vd in &computation.views {
            let ViewDecl::Physical {
                id,
                view,
                layout,
                role,
                ..
            } = vd;
            tensor_to_storage.insert(*id, view.storage);
            tensor_roles.insert(*id, *role);
            physical_views.insert(*id, view);
            let fact = ValEquiv::derive_layout_fact(view, layout);
            if val_equiv.layout_of(*id).is_none() {
                val_equiv.record_layout_fact(*id, fact);
            } else {
                val_equiv.meet_layout_fact(*id, fact);
            }
        }
        // Only storages owned exclusively by `TensorRole::Scratch` views are separately
        // proven non-aliasing with all other distinct storages; external or mixed storages
        // remain unassumed.
        val_equiv.record_exclusive_scratch_no_alias(&computation.views);

        let mut protocol_by_stmt = HashMap::new();
        for node in &protocol_graph.nodes {
            if node.stmt_id != StmtId(u32::MAX) {
                protocol_by_stmt.insert(node.stmt_id, (node.id, node.op.clone()));
            }
        }
        Self {
            entry_instance,
            stmt_origin_map,
            computation,
            device,
            precision,
            contract_axes: ContractAxes {
                batch_rows,
                ..Default::default()
            },
            attention_options,
            link_curve,
            collective_links,
            tensor_to_storage,
            tensor_roles,
            physical_views,
            loaded_vals: HashMap::new(),
            tensor_versions: HashMap::new(),
            storage_versions: HashMap::new(),
            barrier_epoch: 0,
            regions: Vec::new(),
            ops: Vec::new(),
            paired_contractions: Vec::new(),
            active_contract_groups: Vec::new(),
            protocol_by_stmt,
            guard_stack: Vec::new(),
            val_equiv,
            proof_obligations: initial_obligations,
        }
    }

    fn is_exact_required(&self, stmt: StmtId, origin: SourceOrigin, outputs: &[TensorId]) -> bool {
        if self.computation.requires_exact_arithmetic(stmt) {
            return true;
        }
        let floors = &self.computation.exact_floors;
        let provenance = &self.computation.provenance;
        let exact = |t: &ObservableTarget| {
            floors.requires_exact(self.precision, false, Some(t), provenance)
        };
        let default = ObservableTarget::scoped(origin.entry_instance.0, None);
        if floors.whole_entry || floors.exact_targets.contains(&default) || self.precision.is_exact() {
            return true;
        }
        let mut targets = outputs.iter()
            .filter_map(|t| provenance.tensor_demands.get(&t.0))
            .flatten()
            .peekable();
        if targets.peek().is_some() {
            targets.any(exact)
        } else {
            exact(&default)
        }
    }

    fn push_obligation(&mut self, obl: ProofObligation) {
        if !self.proof_obligations.contains(&obl) {
            self.proof_obligations.push(obl);
        }
    }

    fn emit_no_alias_obligations(
        &mut self,
        origin_label: &str,
        reads: &[StorageAccess],
        writes: &[StorageAccess],
    ) {
        for r in reads {
            let Some(sr) = r.storage else { continue };
            for w in writes {
                let Some(sw) = w.storage else { continue };
                if sr == sw || self.val_equiv.proven_no_alias(sr, sw) {
                    continue;
                }
                let (a, b) = if sr.0 <= sw.0 { (sr, sw) } else { (sw, sr) };
                self.push_obligation(ProofObligation::NoAlias {
                    origin: origin_label.to_string(),
                    a,
                    b,
                });
            }
        }
    }

    fn emit_alignment_obligations(
        &mut self,
        origin_label: &str,
        tensor: TensorId,
        align_bytes: u32,
    ) {
        let fact = self.val_equiv.layout_of(tensor).unwrap_or_default();
        if fact.origin_align_bytes < align_bytes {
            self.push_obligation(ProofObligation::AlignedOrigin {
                origin: origin_label.to_string(),
                tensor,
                align_bytes,
            });
        }
        if let Some(view) = self.physical_views.get(&tensor) {
            if view.strides.len() >= 2 && fact.pitch_align_bytes < align_bytes {
                self.push_obligation(ProofObligation::AlignedStride {
                    origin: origin_label.to_string(),
                    tensor,
                    axis: view.strides.len() - 2,
                    align_bytes,
                });
            }
        }
    }

    fn push_region(
        &mut self,
        parent: Option<RegionId>,
        scope: ControlScopeId,
        domain: WorkDomainId,
        entry_guard: Option<ControlGuard>,
    ) -> RegionId {
        let id = RegionId(self.regions.len());
        self.regions.push(RegionNode {
            id,
            parent,
            scope,
            domain,
            entry_guard,
            op_indices: Vec::new(),
            children: Vec::new(),
        });
        if let Some(p) = parent {
            self.regions[p.0].children.push(id);
        }
        id
    }

    fn origin_for(&self, stmt_id: StmtId) -> SourceOrigin {
        if let Some(map) = self.stmt_origin_map {
            if let Some(&orig) = map.get(&stmt_id) {
                return orig;
            }
        }
        SourceOrigin {
            entry_instance: self.entry_instance,
            stmt_id,
        }
    }

    fn reduce_context_from_guards(
        &self,
        iter_domain: &IterationDomain,
        law: &CertifiedLaw,
        pre_prune_body: Option<&ComputationBlock>,
        element_body: &ComputationBlock,
        pre_stmts: &[(StmtId, Statement)],
    ) -> ReduceScheduleContext {
        let mut par_axes: Vec<(AxisId, Option<u32>)> = Vec::new();
        for g in &self.guard_stack {
            if let ControlGuard::ParFor { axes, .. } = g {
                for ax in axes {
                    let (aid, ext) = match ax {
                        IterationDomain::Range {
                            axis,
                            start,
                            end,
                            step,
                        } => {
                            let e = match (start.simplify(), end.simplify(), step.simplify()) {
                                (
                                    seismic_loop_ir::SymExpr::Const(s),
                                    seismic_loop_ir::SymExpr::Const(e),
                                    seismic_loop_ir::SymExpr::Const(st),
                                ) if e > s && st > 0 => u32::try_from((e - s + st - 1) / st).ok(),
                                _ => None,
                            };
                            (*axis, e)
                        }
                        IterationDomain::RaggedRange { axis, .. }
                        | IterationDomain::SpanList { axis, .. } => (*axis, None),
                        IterationDomain::Chained { elem_axis, .. } => (*elem_axis, None),
                    };
                    par_axes.push((aid, ext));
                }
            }
        }
        let batch_rows = self
            .contract_axes
            .batch_rows
            .or_else(|| par_axes.first().and_then(|(_, e)| *e));

        let group_heads = par_axes
            .get(2)
            .map(|(_, extent)| extent.or_else(|| self.attention_options?.known_group_heads_g))
            .unwrap_or(Some(1));

        // Prove whether `iter_domain` AND the K/V physical load addresses in `element_body`
        // + `pv_value_map` are statically invariant in the outermost query row axis (required
        // to admit cross-query `FlashAttentionTiled` KV tile sharing). Equal KV bounds alone
        // NEVER suffice (e.g. `page_table[row, t]` fails closed).
        let row_axis = par_axes.first().map(|(a, _)| *a);
        let has_proven_common_kv = match row_axis {
            Some(r_ax) => {
                let pv_value_map = match law {
                    CertifiedLaw::OnlineSoftmaxMerge { pv_value_map, .. } => pv_value_map.as_ref(),
                    _ => None,
                };
                let scratch_tids: HashSet<TensorId> = self
                    .computation
                    .views
                    .iter()
                    .filter_map(|v| match v {
                        ViewDecl::Physical {
                            id,
                            role: seismic_loop_ir::TensorRole::Scratch,
                            ..
                        } => Some(*id),
                        _ => None,
                    })
                    .collect();
                seismic_loop_ir::compute::to_loop_ir::prove_online_softmax_kv_reuse(
                    iter_domain,
                    pre_stmts,
                    pre_prune_body,
                    element_body,
                    pv_value_map,
                    &scratch_tids,
                    &[r_ax],
                )
            }
            None => matches!(iter_domain, IterationDomain::Range { .. }),
        };

        // Derive static KV work bound when the iteration domain has known bounds.
        let kv_work_bound = static_iter_domain_bound(iter_domain);

        ReduceScheduleContext {
            batch_rows,
            head_dim_w: self.attention_options.and_then(|opts| opts.known_head_dim_w),
            group_heads,
            kv_work_bound,
            is_cpu: matches!(self.device.dialect_floor(), DialectVersionFloor::CpuIsa { .. }),
            has_proven_common_kv,
        }
    }

    fn observe_read(&self, tensor: TensorId) -> StorageAccess {
        let storage = self.tensor_to_storage.get(&tensor).copied();
        let tensor_version = self.tensor_versions.get(&tensor).copied().unwrap_or(0);
        let storage_version = storage
            .and_then(|s| self.storage_versions.get(&s).copied())
            .unwrap_or(tensor_version);
        StorageAccess {
            tensor,
            storage,
            tensor_version,
            storage_version,
        }
    }

    fn record_write(&mut self, tensor: TensorId) -> StorageAccess {
        let storage = self.tensor_to_storage.get(&tensor).copied();
        let tv = self.tensor_versions.entry(tensor).or_insert(0);
        *tv += 1;
        let tensor_version = *tv;
        let storage_version = if let Some(sid) = storage {
            let sv = self.storage_versions.entry(sid).or_insert(0);
            *sv += 1;
            *sv
        } else {
            tensor_version
        };
        StorageAccess {
            tensor,
            storage,
            tensor_version,
            storage_version,
        }
    }

    fn record_op(&mut self, region: RegionId, op: ScheduledOp) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        self.regions[region.0].op_indices.push(idx);
        idx
    }

    fn walk_child_block(
        &mut self,
        parent_region: RegionId,
        guard: ControlGuard,
        block: &ComputationBlock,
    ) -> Result<RegionId, ScheduleError> {
        let child_region = self.push_region(
            Some(parent_region),
            block.scope,
            block.domain,
            Some(guard.clone()),
        );
        self.guard_stack.push(guard);
        let res = self.walk_block(child_region, block);
        self.guard_stack.pop();
        res.map(|()| child_region)
    }

    fn walk_block(&mut self, region: RegionId, block: &ComputationBlock) -> Result<(), ScheduleError> {
        for (stmt_idx, (stmt_id, stmt)) in block.stmts.iter().enumerate() {
            match stmt {
                Statement::Store {
                    tensor,
                    indices,
                    value,
                    ..
                } => {
                    let mut read_tensors = Vec::new();
                    for idx_expr in indices {
                        collect_loaded_tensors_in_expr(
                            idx_expr,
                            &self.loaded_vals,
                            &mut read_tensors,
                        );
                    }
                    collect_loaded_tensors_in_expr(value, &self.loaded_vals, &mut read_tensors);
                    let reads: Vec<StorageAccess> = read_tensors
                        .iter()
                        .map(|&t| self.observe_read(t))
                        .collect();
                    let w = self.record_write(*tensor);
                    let writes = vec![w];
                    let is_scatter = indices
                        .iter()
                        .any(|e| expr_uses_loaded_val(e, &self.loaded_vals));
                    let origin_label = format!("store:{stmt_id:?}");
                    self.emit_no_alias_obligations(&origin_label, &reads, &writes);
                    let mut obligations = Vec::new();
                    if self.tensor_roles.get(tensor) != Some(&TensorRole::Scratch) {
                        obligations.push(OutputObligation::BufferCert {
                            tensor: *tensor,
                            storage: w.storage,
                        });
                    }
                    let origin = self.origin_for(*stmt_id);
                    let exact_required = self.is_exact_required(*stmt_id, origin, &[*tensor]);
                    let guards = self.guard_stack.clone();
                    let kind = if is_scatter {
                        ScheduledOpKind::IndexedAccess(ScheduledIndexedAccess {
                            origin,
                            domain: block.domain,
                            memory_effect: stmt.side_effect(),
                            exact_required,
                            is_scatter: true,
                            region,
                            stmt_ids: vec![*stmt_id],
                            input_tensors: read_tensors,
                            output_tensors: vec![*tensor],
                            collision_law: IndexedAccessCollisionLaw::UncheckedScatterOverwrite,
                            iter_domain: None,
                            guards: guards.clone(),
                        })
                    } else {
                        ScheduledOpKind::Map(ScheduledMap {
                            origin,
                            domain: block.domain,
                            memory_effect: stmt.side_effect(),
                            exact_required,
                            region,
                            stmt_ids: vec![*stmt_id],
                            input_tensors: read_tensors,
                            output_tensors: vec![*tensor],
                            guards: guards.clone(),
                        })
                    };
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin,
                            stmt_id: *stmt_id,
                            region,
                            domain: block.domain,
                            guards,
                            effects: OpEffects {
                                reads,
                                writes,
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations,
                            kind,
                        },
                    );
                }
                Statement::Repack {
                    src,
                    dst,
                    src_batch_indices,
                    dst_batch_indices,
                    ..
                } => {
                    let reads = vec![self.observe_read(*src)];
                    let w = self.record_write(*dst);
                    let writes = vec![w];
                    if let (Some(sv), Some(dv)) = (
                        self.physical_views.get(src).copied(),
                        self.physical_views.get(dst).copied(),
                    ) {
                        // Only the unindexed trailing matrix axes of `src` and `dst` must
                        // match in extent; leading batch axes indexed by `src_batch_indices`
                        // / `dst_batch_indices` (e.g. `routed_land` staging `[V, F, H]` ->
                        // bank `[S, F, H]`) have independent capacities.
                        if let (Some(se), Some(de)) = (
                            sv.extents.get(src_batch_indices.len()..),
                            dv.extents.get(dst_batch_indices.len()..),
                        ) {
                            if se.len() == de.len() {
                                for (ax_idx, (e1, e2)) in se.iter().zip(de.iter()).enumerate() {
                                    self.val_equiv.unify_sym_wired(
                                        format!(
                                            "repack:{stmt_id:?}:axis{}",
                                            ax_idx + dst_batch_indices.len()
                                        ),
                                        e1,
                                        e2,
                                        &mut self.proof_obligations,
                                    );
                                }
                            }
                        }
                    }
                    let origin_label = format!("repack:{stmt_id:?}");
                    self.emit_no_alias_obligations(&origin_label, &reads, &writes);
                    let mut obligations = Vec::new();
                    if self.tensor_roles.get(dst) != Some(&TensorRole::Scratch) {
                        obligations.push(OutputObligation::BufferCert {
                            tensor: *dst,
                            storage: w.storage,
                        });
                    }
                    let origin = self.origin_for(*stmt_id);
                    let guards = self.guard_stack.clone();
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin,
                            stmt_id: *stmt_id,
                            region,
                            domain: block.domain,
                            guards: guards.clone(),
                            effects: OpEffects {
                                reads,
                                writes,
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations,
                            kind: ScheduledOpKind::Map(ScheduledMap {
                                origin,
                                domain: block.domain,
                                memory_effect: stmt.side_effect(),
                                exact_required: self.is_exact_required(*stmt_id, origin, &[*dst]),
                                region,
                                stmt_ids: vec![*stmt_id],
                                input_tensors: vec![*src],
                                output_tensors: vec![*dst],
                                guards,
                            }),
                        },
                    );
                }
                Statement::ReduceByIndex {
                    domain,
                    iter_domain,
                    op,
                    dst,
                    index_certified_unique,
                    body,
                    ..
                } => {
                    let mut body_stmt_ids = vec![*stmt_id];
                    let mut body_reads = Vec::new();
                    let mut body_writes = vec![*dst];
                    collect_block_summary(body, &mut body_stmt_ids, &mut body_reads, &mut body_writes);
                    let reads: Vec<StorageAccess> =
                        body_reads.iter().map(|&t| self.observe_read(t)).collect();
                    let w = self.record_write(*dst);
                    let writes = vec![w];
                    let origin_label = format!("reduce_by_index:{stmt_id:?}");
                    self.emit_no_alias_obligations(&origin_label, &reads, &writes);
                    let mut obligations = Vec::new();
                    if self.tensor_roles.get(dst) != Some(&TensorRole::Scratch) {
                        obligations.push(OutputObligation::BufferCert {
                            tensor: *dst,
                            storage: w.storage,
                        });
                    }
                    let origin = self.origin_for(*stmt_id);
                    let guards = self.guard_stack.clone();
                    let child_region_id = RegionId(self.regions.len());
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin,
                            stmt_id: *stmt_id,
                            region,
                            domain: *domain,
                            guards: guards.clone(),
                            effects: OpEffects {
                                reads,
                                writes,
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations,
                            kind: ScheduledOpKind::IndexedAccess(ScheduledIndexedAccess {
                                origin,
                                domain: *domain,
                                memory_effect: stmt.side_effect(),
                                exact_required: self.is_exact_required(*stmt_id, origin, &body_writes),
                                is_scatter: true,
                                region: child_region_id,
                                stmt_ids: body_stmt_ids,
                                input_tensors: body_reads,
                                output_tensors: body_writes,
                                collision_law: IndexedAccessCollisionLaw::ScatterReduce {
                                    op: *op,
                                    index_certified_unique: *index_certified_unique,
                                },
                                iter_domain: Some(iter_domain.clone()),
                                guards,
                            }),
                        },
                    );
                    self.walk_child_block(
                        region,
                        ControlGuard::ReduceByIndex {
                            stmt_id: *stmt_id,
                            domain: *domain,
                            iter_domain: iter_domain.clone(),
                        },
                        body,
                    )?;
                }
                Statement::Contract(spec) => {
                    self.contract_axes.observe(spec);
                    let mut reads = Vec::new();
                    reads.push(self.observe_read(spec.lhs.tensor));
                    for &aux in &spec.lhs.aux_planes {
                        reads.push(self.observe_read(aux));
                    }
                    reads.push(self.observe_read(spec.rhs.tensor));
                    for &aux in &spec.rhs.aux_planes {
                        reads.push(self.observe_read(aux));
                    }

                    let sched = schedule_contract_for_device_spec(
                        spec,
                        self.device,
                        self.contract_axes.batch_rows,
                        self.precision,
                        &self.computation.exact_floors,
                        &self.computation.provenance,
                    );
                    let candidate_transform = sched.lhs_transform.or(sched.rhs_transform);
                    let static_m = spec.m_axes.iter().try_fold(1u32, |acc, axis| {
                        match axis.extent.simplify() {
                            SymExpr::Const(v) if v > 0 => {
                                u32::try_from(v).ok().and_then(|u| acc.checked_mul(u))
                            }
                            _ => None,
                        }
                    });
                    let effective_m = static_m.or(self.contract_axes.batch_rows);
                    let allow_untransformed_pairing = matches!(effective_m, Some(m) if m <= 8)
                        && matches!(
                            sched.regime,
                            TileRegime::Mrw { .. }
                        );
                    let source_tensor =
                        candidate_transform.map_or(spec.lhs.tensor, |t| t.source_view);
                    let src_access = self.observe_read(source_tensor);
                    let m_extents: Vec<SymExpr> =
                        spec.m_axes.iter().map(|a| a.extent.simplify()).collect();

                    // Control- and effect-safe pairing:
                    // Only pair with an existing group in the SAME region and SAME barrier_epoch
                    // whose `source_tensor` has identical `(tensor_version, storage_version)`
                    // (proving ZERO intervening writes to the activation tensor or any alias!),
                    // identical row domain (`m_extents`), and matching input transform.
                    // Untransformed (`None == None`) sibling contractions pair ONLY in the
                    // memory-bound low-M regime (`Mrw`), where sharing the small
                    // activation read and eliminating launches is a win; compute-bound high-M
                    // (`Mma` / `Nax` / `CoopMat`) untransformed contractions stay separate so
                    // each keeps the fast full-tile MMA kernel (transformed siblings still pair
                    // in all regimes to share the hoisted activation transform).
                    let mut chosen_group: Option<usize> = None;
                    for active in &self.active_contract_groups {
                        let transform_matches = match (active.transform, candidate_transform) {
                            (Some(at), Some(ct)) => can_share_contract_input_transform(&at, &ct),
                            (None, None) => allow_untransformed_pairing,
                            _ => false,
                        };
                        if active.region == region
                            && active.barrier_epoch == self.barrier_epoch
                            && active.source_tensor == source_tensor
                            && active.source_tensor_version == src_access.tensor_version
                            && active.source_storage_version == src_access.storage_version
                            && active.m_extents == m_extents
                            && transform_matches
                        {
                            chosen_group = Some(active.group_index);
                            break;
                        }
                    }

                    let op_index = self.ops.len();
                    let pair_group = if let Some(gidx) = chosen_group {
                        let group = &mut self.paired_contractions[gidx];
                        group.member_indices.push(op_index);
                        group.stmt_ids.push(*stmt_id);
                        group.scheduled.push(sched.clone());
                        gidx
                    } else {
                        let gidx = self.paired_contractions.len();
                        self.paired_contractions.push(PairedContractionGroup {
                            shared_transform: candidate_transform,
                            member_indices: vec![op_index],
                            stmt_ids: vec![*stmt_id],
                            region_id: Some(region.0),
                            scheduled: vec![sched.clone()],
                        });
                        if candidate_transform.is_some() || allow_untransformed_pairing {
                            self.active_contract_groups.push(ActiveContractGroup {
                                group_index: gidx,
                                region,
                                barrier_epoch: self.barrier_epoch,
                                source_tensor,
                                source_tensor_version: src_access.tensor_version,
                                source_storage_version: src_access.storage_version,
                                m_extents,
                                transform: candidate_transform,
                            });
                        }
                        gidx
                    };

                    let mut writes = Vec::new();
                    let mut obligations = Vec::new();
                    for &(val, dtype) in &spec.outputs {
                        obligations.push(OutputObligation::ScalarOutput { val, dtype });
                    }
                    if let Some(ep) = &spec.epilogue {
                        if let Some(out_t) = ep.output_tensor {
                            let w = self.record_write(out_t);
                            obligations.push(OutputObligation::BufferCert {
                                tensor: out_t,
                                storage: w.storage,
                            });
                            writes.push(w);
                        }
                    }

                    // Emit `DimEqual` obligations for contracted K-axes when not already
                    // syntactically identical, plus 16-byte alignment and no-alias obligations.
                    if let (Some(lhs_v), Some(rhs_v)) = (
                        self.physical_views.get(&spec.lhs.tensor).copied(),
                        self.physical_views.get(&spec.rhs.tensor).copied(),
                    ) {
                        for (k_idx, c_axis) in spec.k_axes.iter().enumerate() {
                            let lhs_ax = spec
                                .lhs
                                .access_map
                                .iter()
                                .position(|e| matches!(e, PureExpr::Axis(a) if *a == c_axis.axis));
                            let rhs_ax = spec
                                .rhs
                                .access_map
                                .iter()
                                .position(|e| matches!(e, PureExpr::Axis(a) if *a == c_axis.axis));
                            if let (Some(la), Some(ra)) = (lhs_ax, rhs_ax) {
                                if let (Some(le), Some(re)) =
                                    (lhs_v.extents.get(la), rhs_v.extents.get(ra))
                                {
                                    self.val_equiv.unify_sym_wired(
                                        format!("contract:{stmt_id:?}:k{k_idx}"),
                                        le,
                                        re,
                                        &mut self.proof_obligations,
                                    );
                                }
                            }
                        }
                    }
                    let origin_label = format!("contract:{stmt_id:?}");
                    self.emit_alignment_obligations(&origin_label, spec.lhs.tensor, 16);
                    self.emit_alignment_obligations(&origin_label, spec.rhs.tensor, 16);
                    self.emit_no_alias_obligations(&origin_label, &reads, &writes);

                    let effects = OpEffects {
                        reads,
                        writes,
                        memory_effect: stmt.side_effect(),
                        barrier_epoch: self.barrier_epoch,
                    };
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: spec.domain,
                            guards: self.guard_stack.clone(),
                            effects,
                            obligations,
                            kind: ScheduledOpKind::Contract {
                                scheduled: sched,
                                pair_group,
                            },
                        },
                    );

                    if let Some(ep) = &spec.epilogue {
                        // A direct terminal store/cast epilogue (`out[m, (g,) n] = acc | Cast(acc)`)
                        // is already owned, written, and billed (`c_bytes` + `BufferCert`) by the
                        // `Contract` op above. Walking it as a separate `Map` op would double-bill
                        // its output traffic (and fabricate bogus unknown-axis traffic for rank-3
                        // batched contractions like `project_rows`) into coupled launch pricing.
                        if !ep.is_direct_terminal_store() {
                            self.walk_child_block(
                                region,
                                ControlGuard::ContractEpilogue { stmt_id: *stmt_id },
                                &ep.body,
                            )?;
                        }
                    }
                }
                Statement::Reduce {
                    domain,
                    iter_domain,
                    law,
                    pre_prune_body,
                    element_body,
                    outputs,
                    ..
                } => {
                    let reduce_ctx = self.reduce_context_from_guards(
                        iter_domain,
                        law,
                        pre_prune_body.as_ref(),
                        element_body,
                        &block.stmts[..stmt_idx],
                    );
                    let sched = schedule_reduce_with_context_for_device_spec(
                        stmt,
                        self.device,
                        self.precision,
                        &self.computation.exact_floors,
                        &self.computation.provenance,
                        &reduce_ctx,
                    )
                    .map_err(|e| ScheduleError::PlanBuild {
                        detail: format!("direct reduce scheduling failed: {e:?}"),
                    })?;

                    let mut reads = Vec::new();
                    if let CertifiedLaw::OnlineSoftmaxMerge {
                        pv_value_map: Some(pv),
                        ..
                    } = law
                    {
                        reads.push(self.observe_read(pv.value_tensor));
                        for &aux in &pv.aux_planes {
                            reads.push(self.observe_read(aux));
                        }
                    }
                    let mut writes = Vec::new();
                    let mut obligations = Vec::new();
                    if let CertifiedLaw::ScatterReduce { dst, .. } = law {
                        let w = self.record_write(*dst);
                        obligations.push(OutputObligation::BufferCert {
                            tensor: *dst,
                            storage: w.storage,
                        });
                        writes.push(w);
                    }
                    for out in outputs {
                        match out {
                            ReduceOutput::Scalar { dst, dtype } => {
                                obligations.push(OutputObligation::ScalarOutput {
                                    val: *dst,
                                    dtype: *dtype,
                                });
                            }
                            ReduceOutput::Tensor { dst, .. } => {
                                let w = self.record_write(*dst);
                                obligations.push(OutputObligation::BufferCert {
                                    tensor: *dst,
                                    storage: w.storage,
                                });
                                writes.push(w);
                            }
                        }
                    }

                    let origin_label = format!("reduce:{stmt_id:?}");
                    if let IterationDomain::Range { end, .. } = iter_domain {
                        if let ReduceScheduleKind::FlashAttentionTiled { kv_tile, .. } =
                            &sched.kind
                        {
                            let _ = self.val_equiv.emit_extent_bound_obligation(
                                format!("{origin_label}:kv_tile"),
                                end.clone(),
                                u64::from(*kv_tile).max(1) * 1024,
                                &mut self.proof_obligations,
                            );
                        } else if let ReduceScheduleKind::SplitKvReduce { .. } = &sched.kind {
                            let max_smem = self.device.limits().max_smem_bytes_per_cta;
                            if max_smem > 0 {
                                let _ = self.val_equiv.emit_extent_bound_obligation(
                                    format!("{origin_label}:split_kv_extent"),
                                    end.clone(),
                                    u64::from(max_smem),
                                    &mut self.proof_obligations,
                                );
                            }
                        }
                    }
                    self.emit_no_alias_obligations(&origin_label, &reads, &writes);

                    let effects = OpEffects {
                        reads,
                        writes,
                        memory_effect: stmt.side_effect(),
                        barrier_epoch: self.barrier_epoch,
                    };
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: *domain,
                            guards: self.guard_stack.clone(),
                            effects,
                            obligations,
                            kind: ScheduledOpKind::Reduce(sched),
                        },
                    );

                    if let Some(pre) = pre_prune_body {
                        self.walk_child_block(
                            region,
                            ControlGuard::ReducePrePrune { stmt_id: *stmt_id },
                            pre,
                        )?;
                    }
                    self.walk_child_block(
                        region,
                        ControlGuard::ReduceElement { stmt_id: *stmt_id },
                        element_body,
                    )?;
                }
                Statement::Scan {
                    domain,
                    law,
                    state_in,
                    state_out,
                    tape_outputs,
                    checkpoints,
                    ..
                } => {
                    let sched = schedule_scan_for_device_spec(
                        stmt,
                        self.device,
                        self.precision,
                        &self.computation.exact_floors,
                        &self.computation.provenance,
                    )
                    .map_err(|e| ScheduleError::PlanBuild {
                        detail: format!("direct scan scheduling failed: {e:?}"),
                    })?;

                    let mut reads = Vec::new();
                    for rv in state_in {
                        collect_region_value_reads(rv, self, &mut reads);
                    }
                    match law {
                        RecurrenceLaw::Rank1Affine {
                            q, k, v, decay, beta, ..
                        } => {
                            for &t in &[q, k, v, decay, beta] {
                                reads.push(self.observe_read(*t));
                            }
                        }
                        RecurrenceLaw::DiagonalAffine {
                            decay,
                            input_proj,
                            output_proj,
                            input,
                            ..
                        } => {
                            for &t in &[decay, input_proj, output_proj, input] {
                                reads.push(self.observe_read(*t));
                            }
                        }
                        RecurrenceLaw::OrderedStep { .. } => {}
                    }

                    let mut writes = Vec::new();
                    let mut obligations = Vec::new();
                    for param in state_out {
                        match *param {
                            RegionParam::Scalar(val, dtype) => {
                                obligations.push(OutputObligation::ScalarOutput { val, dtype });
                            }
                            RegionParam::Tensor(t) => {
                                let w = self.record_write(t);
                                obligations.push(OutputObligation::BufferCert {
                                    tensor: t,
                                    storage: w.storage,
                                });
                                writes.push(w);
                            }
                        }
                    }
                    for tape in tape_outputs {
                        let w = self.record_write(tape.tensor);
                        obligations.push(OutputObligation::BufferCert {
                            tensor: tape.tensor,
                            storage: w.storage,
                        });
                        writes.push(w);
                    }
                    for ckpt in checkpoints {
                        let w = self.record_write(ckpt.tensor);
                        obligations.push(OutputObligation::BufferCert {
                            tensor: ckpt.tensor,
                            storage: w.storage,
                        });
                        writes.push(w);
                    }

                    let origin_label = format!("scan:{stmt_id:?}");
                    self.emit_no_alias_obligations(&origin_label, &reads, &writes);

                    let effects = OpEffects {
                        reads,
                        writes,
                        memory_effect: stmt.side_effect(),
                        barrier_epoch: self.barrier_epoch,
                    };
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: *domain,
                            guards: self.guard_stack.clone(),
                            effects,
                            obligations,
                            kind: ScheduledOpKind::Scan(sched),
                        },
                    );

                    if let RecurrenceLaw::OrderedStep { step_body, .. } = law {
                        self.walk_child_block(
                            region,
                            ControlGuard::ScanStep { stmt_id: *stmt_id },
                            step_body,
                        )?;
                    }
                }
                Statement::Collective {
                    op,
                    src,
                    dst,
                    memory_scope,
                    ..
                } => {
                    let requirement = CollectiveRequirement::from_statement(
                        stmt,
                        self.collective_links.map(|auth| auth.ordered_ranks),
                        &self.val_equiv,
                        self.precision,
                        &self.computation.exact_floors,
                        &self.computation.provenance,
                    ).map_err(|e| ScheduleError::Protocol {
                        detail: format!("invalid collective {stmt_id:?}: {e:?}"),
                    })?;
                    if requirement.world_size > 1 {
                        // Check availability without selecting or storing a route.
                        // Directional authorization takes precedence over a group quote.
                        let available = if let Some(auth) = self.collective_links {
                            requirement.admits_directed_route(auth.links)
                        } else if let Some(curve) = self.link_curve {
                            requirement.admits_group_route(curve)
                        } else {
                            false
                        };
                        if !available {
                            return Err(ScheduleError::Protocol {
                                detail: format!(
                                    "NoAdmissibleTransport for collective {stmt_id:?} across {} ranks",
                                    requirement.world_size
                                ),
                            });
                        }
                    }

                    let read = self.observe_read(*src);
                    let write = self.record_write(*dst);
                    self.barrier_epoch += 1;

                    let (protocol_node, _) = self
                        .protocol_by_stmt
                        .get(stmt_id)
                        .cloned()
                        .ok_or_else(|| ScheduleError::Protocol {
                            detail: format!(
                                "Statement::Collective {stmt_id:?} missing from ProtocolGraph"
                            ),
                        })?;

                    let obligations = vec![
                        OutputObligation::BufferCert {
                            tensor: *dst,
                            storage: write.storage,
                        },
                        OutputObligation::Collective {
                            op: *op,
                            src: *src,
                            dst: *dst,
                            memory_scope: *memory_scope,
                        },
                    ];
                    let effects = OpEffects {
                        reads: vec![read],
                        writes: vec![write],
                        memory_effect: stmt.side_effect(),
                        barrier_epoch: self.barrier_epoch,
                    };
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: block.domain,
                            guards: self.guard_stack.clone(),
                            effects,
                            obligations,
                            kind: ScheduledOpKind::Collective {
                                requirement,
                                protocol_node,
                            },
                        },
                    );
                }
                Statement::Publish { tensors, .. } => {
                    let reads: Vec<_> = tensors.iter().map(|&t| self.observe_read(t)).collect();
                    self.barrier_epoch += 1;
                    let (node_id, proto_op) = self
                        .protocol_by_stmt
                        .get(stmt_id)
                        .cloned()
                        .ok_or_else(|| ScheduleError::Protocol {
                            detail: format!(
                                "Statement::Publish {stmt_id:?} missing from ProtocolGraph"
                            ),
                        })?;
                    let effects = OpEffects {
                        reads,
                        writes: Vec::new(),
                        memory_effect: stmt.side_effect(),
                        barrier_epoch: self.barrier_epoch,
                    };
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: block.domain,
                            guards: self.guard_stack.clone(),
                            effects,
                            obligations: vec![OutputObligation::Protocol {
                                node_id,
                                op: proto_op.clone(),
                            }],
                            kind: ScheduledOpKind::Protocol {
                                node_id,
                                op: proto_op,
                            },
                        },
                    );
                }
                Statement::RingSignal {
                    ring,
                    payload_tensors,
                    lease_out,
                    ..
                } => {
                    let reads: Vec<_> = payload_tensors
                        .iter()
                        .map(|&t| self.observe_read(t))
                        .collect();
                    self.barrier_epoch += 1;
                    let (node_id, proto_op) = self
                        .protocol_by_stmt
                        .get(stmt_id)
                        .cloned()
                        .ok_or_else(|| ScheduleError::Protocol {
                            detail: format!(
                                "Statement::RingSignal {stmt_id:?} missing from ProtocolGraph"
                            ),
                        })?;
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: block.domain,
                            guards: self.guard_stack.clone(),
                            effects: OpEffects {
                                reads,
                                writes: Vec::new(),
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations: vec![
                                OutputObligation::LeaseProduce {
                                    ring: *ring,
                                    lease: *lease_out,
                                },
                                OutputObligation::Protocol {
                                    node_id,
                                    op: proto_op.clone(),
                                },
                            ],
                            kind: ScheduledOpKind::Protocol {
                                node_id,
                                op: proto_op,
                            },
                        },
                    );
                }
                Statement::RingAwait {
                    ring,
                    lease_in,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    ..
                } => {
                    self.barrier_epoch += 1;
                    let (node_id, proto_op) = self
                        .protocol_by_stmt
                        .get(stmt_id)
                        .cloned()
                        .ok_or_else(|| ScheduleError::Protocol {
                            detail: format!(
                                "Statement::RingAwait {stmt_id:?} missing from ProtocolGraph"
                            ),
                        })?;
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: block.domain,
                            guards: self.guard_stack.clone(),
                            effects: OpEffects {
                                reads: Vec::new(),
                                writes: Vec::new(),
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations: vec![
                                OutputObligation::LeaseConsume {
                                    ring: *ring,
                                    lease: *lease_in,
                                },
                                OutputObligation::LeaseProduce {
                                    ring: *ring,
                                    lease: ready_arm.lease_out,
                                },
                                OutputObligation::LeaseProduce {
                                    ring: *ring,
                                    lease: timed_out_arm.lease_out,
                                },
                                OutputObligation::LeaseProduce {
                                    ring: *ring,
                                    lease: cancelled_arm.lease_out,
                                },
                                OutputObligation::Protocol {
                                    node_id,
                                    op: proto_op.clone(),
                                },
                            ],
                            kind: ScheduledOpKind::Protocol {
                                node_id,
                                op: proto_op,
                            },
                        },
                    );
                    self.walk_child_block(
                        region,
                        ControlGuard::RingAwaitArm {
                            stmt_id: *stmt_id,
                            ring: *ring,
                            arm: RingArmKind::Ready,
                        },
                        &ready_arm.body,
                    )?;
                    self.walk_child_block(
                        region,
                        ControlGuard::RingAwaitArm {
                            stmt_id: *stmt_id,
                            ring: *ring,
                            arm: RingArmKind::TimedOut,
                        },
                        &timed_out_arm.body,
                    )?;
                    self.walk_child_block(
                        region,
                        ControlGuard::RingAwaitArm {
                            stmt_id: *stmt_id,
                            ring: *ring,
                            arm: RingArmKind::Cancelled,
                        },
                        &cancelled_arm.body,
                    )?;
                }
                Statement::RingStream {
                    domain,
                    ring,
                    lease_in,
                    item_axis,
                    item_body,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    ..
                } => {
                    self.barrier_epoch += 1;
                    let (node_id, proto_op) = self
                        .protocol_by_stmt
                        .get(stmt_id)
                        .cloned()
                        .ok_or_else(|| ScheduleError::Protocol {
                            detail: format!(
                                "Statement::RingStream {stmt_id:?} missing from ProtocolGraph"
                            ),
                        })?;
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: *domain,
                            guards: self.guard_stack.clone(),
                            effects: OpEffects {
                                reads: Vec::new(),
                                writes: Vec::new(),
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations: vec![
                                OutputObligation::LeaseConsume {
                                    ring: *ring,
                                    lease: *lease_in,
                                },
                                OutputObligation::LeaseProduce {
                                    ring: *ring,
                                    lease: ready_arm.lease_out,
                                },
                                OutputObligation::LeaseProduce {
                                    ring: *ring,
                                    lease: timed_out_arm.lease_out,
                                },
                                OutputObligation::LeaseProduce {
                                    ring: *ring,
                                    lease: cancelled_arm.lease_out,
                                },
                                OutputObligation::Protocol {
                                    node_id,
                                    op: proto_op.clone(),
                                },
                            ],
                            kind: ScheduledOpKind::Protocol {
                                node_id,
                                op: proto_op,
                            },
                        },
                    );
                    self.walk_child_block(
                        region,
                        ControlGuard::RingStreamItem {
                            stmt_id: *stmt_id,
                            ring: *ring,
                            item_axis: *item_axis,
                        },
                        item_body,
                    )?;
                    self.walk_child_block(
                        region,
                        ControlGuard::RingStreamArm {
                            stmt_id: *stmt_id,
                            ring: *ring,
                            arm: RingArmKind::Ready,
                        },
                        &ready_arm.body,
                    )?;
                    self.walk_child_block(
                        region,
                        ControlGuard::RingStreamArm {
                            stmt_id: *stmt_id,
                            ring: *ring,
                            arm: RingArmKind::TimedOut,
                        },
                        &timed_out_arm.body,
                    )?;
                    self.walk_child_block(
                        region,
                        ControlGuard::RingStreamArm {
                            stmt_id: *stmt_id,
                            ring: *ring,
                            arm: RingArmKind::Cancelled,
                        },
                        &cancelled_arm.body,
                    )?;
                }
                Statement::RingPeek { .. } => {
                    self.barrier_epoch += 1;
                    let (node_id, proto_op) = self
                        .protocol_by_stmt
                        .get(stmt_id)
                        .cloned()
                        .ok_or_else(|| ScheduleError::Protocol {
                            detail: format!(
                                "Statement::RingPeek {stmt_id:?} missing from ProtocolGraph"
                            ),
                        })?;
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: block.domain,
                            guards: self.guard_stack.clone(),
                            effects: OpEffects {
                                reads: Vec::new(),
                                writes: Vec::new(),
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations: vec![OutputObligation::Protocol {
                                node_id,
                                op: proto_op.clone(),
                            }],
                            kind: ScheduledOpKind::Protocol {
                                node_id,
                                op: proto_op,
                            },
                        },
                    );
                }
                Statement::RingRetire { ring, lease_in, .. }
                | Statement::RingDrain { ring, lease_in, .. } => {
                    self.barrier_epoch += 1;
                    let (node_id, proto_op) = self
                        .protocol_by_stmt
                        .get(stmt_id)
                        .cloned()
                        .ok_or_else(|| ScheduleError::Protocol {
                            detail: format!(
                                "Statement::RingRetire/RingDrain {stmt_id:?} missing from ProtocolGraph"
                            ),
                        })?;
                    self.record_op(
                        region,
                        ScheduledOp {
                            origin: self.origin_for(*stmt_id),
                            stmt_id: *stmt_id,
                            region,
                            domain: block.domain,
                            guards: self.guard_stack.clone(),
                            effects: OpEffects {
                                reads: Vec::new(),
                                writes: Vec::new(),
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations: vec![
                                OutputObligation::LeaseConsume {
                                    ring: *ring,
                                    lease: *lease_in,
                                },
                                OutputObligation::Protocol {
                                    node_id,
                                    op: proto_op.clone(),
                                },
                            ],
                            kind: ScheduledOpKind::Protocol {
                                node_id,
                                op: proto_op,
                            },
                        },
                    );
                }
                Statement::ParFor { domain, axes, body } => {
                    self.walk_child_block(
                        region,
                        ControlGuard::ParFor {
                            stmt_id: *stmt_id,
                            domain: *domain,
                            axes: axes.clone(),
                        },
                        body,
                    )?;
                }
                Statement::SeqFor { domain, axes, body } => {
                    let origin = self.origin_for(*stmt_id);
                    let guards = self.guard_stack.clone();
                    let mut body_stmts = vec![*stmt_id];
                    let mut body_reads = Vec::new();
                    let mut body_writes = Vec::new();
                    collect_block_summary(body, &mut body_stmts, &mut body_reads, &mut body_writes);
                    let has_ragged_or_dynamic_domain = axes
                        .iter()
                        .any(|a| !matches!(a, IterationDomain::Range { .. }));
                    let op_idx = self.record_op(
                        region,
                        ScheduledOp {
                            origin,
                            stmt_id: *stmt_id,
                            region,
                            domain: *domain,
                            guards: guards.clone(),
                            effects: OpEffects {
                                reads: body_reads.iter().map(|&t| self.observe_read(t)).collect(),
                                writes: Vec::new(),
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations: Vec::new(),
                            kind: ScheduledOpKind::OrderedRegion(ScheduledOrderedRegion {
                                origin,
                                domain: *domain,
                                memory_effect: stmt.side_effect(),
                                exact_required: self.is_exact_required(*stmt_id, origin, &body_writes),
                                body_region: region,
                                stmt_ids: body_stmts,
                                input_tensors: body_reads,
                                output_tensors: body_writes,
                                order_semantics: OrderedRegionSemantics::SequentialFor {
                                    axes: axes.clone(),
                                    has_ragged_or_dynamic_domain,
                                },
                                guards,
                            }),
                        },
                    );
                    let body_region = self.walk_child_block(
                        region,
                        ControlGuard::SeqFor {
                            stmt_id: *stmt_id,
                            domain: *domain,
                            axes: axes.clone(),
                        },
                        body,
                    )?;
                    if let ScheduledOpKind::OrderedRegion(or) = &mut self.ops[op_idx].kind {
                        or.body_region = body_region;
                    }
                }
                Statement::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => {
                    self.walk_child_block(
                        region,
                        ControlGuard::IfThen {
                            stmt_id: *stmt_id,
                            cond: cond.clone(),
                        },
                        then_block,
                    )?;
                    self.walk_child_block(
                        region,
                        ControlGuard::IfElse {
                            stmt_id: *stmt_id,
                            cond: cond.clone(),
                        },
                        else_block,
                    )?;
                    for (param, tv, ev) in joins {
                        if let RegionParam::Scalar(dst, _) = param {
                            let mut tensors = Vec::new();
                            if let RegionValue::Scalar(e, _) = tv {
                                collect_loaded_tensors_in_expr(e, &self.loaded_vals, &mut tensors);
                            }
                            if let RegionValue::Scalar(e, _) = ev {
                                collect_loaded_tensors_in_expr(e, &self.loaded_vals, &mut tensors);
                            }
                            if !tensors.is_empty() {
                                self.loaded_vals.insert(*dst, tensors);
                            }
                        }
                    }
                }
                Statement::While {
                    domain,
                    cond_block,
                    cond,
                    carries,
                    body,
                    ..
                } => {
                    self.barrier_epoch += 1;
                    let origin = self.origin_for(*stmt_id);
                    let guards = self.guard_stack.clone();
                    let mut body_stmts = vec![*stmt_id];
                    let mut body_reads = Vec::new();
                    let mut body_writes = Vec::new();
                    collect_block_summary(
                        cond_block,
                        &mut body_stmts,
                        &mut body_reads,
                        &mut body_writes,
                    );
                    collect_block_summary(body, &mut body_stmts, &mut body_reads, &mut body_writes);
                    let op_idx = self.record_op(
                        region,
                        ScheduledOp {
                            origin,
                            stmt_id: *stmt_id,
                            region,
                            domain: *domain,
                            guards: guards.clone(),
                            effects: OpEffects {
                                reads: body_reads.iter().map(|&t| self.observe_read(t)).collect(),
                                writes: Vec::new(),
                                memory_effect: stmt.side_effect(),
                                barrier_epoch: self.barrier_epoch,
                            },
                            obligations: Vec::new(),
                            kind: ScheduledOpKind::OrderedRegion(ScheduledOrderedRegion {
                                origin,
                                domain: *domain,
                                memory_effect: stmt.side_effect(),
                                exact_required: self.is_exact_required(*stmt_id, origin, &body_writes),
                                body_region: region,
                                stmt_ids: body_stmts,
                                input_tensors: body_reads,
                                output_tensors: body_writes,
                                order_semantics: OrderedRegionSemantics::DataDependentWhile {
                                    cond: cond.clone(),
                                    carry_count: carries.len(),
                                },
                                guards,
                            }),
                        },
                    );
                    let _cond_region = self.walk_child_block(
                        region,
                        ControlGuard::While {
                            stmt_id: *stmt_id,
                            domain: *domain,
                            cond: cond.clone(),
                        },
                        cond_block,
                    )?;
                    let body_region = self.walk_child_block(
                        region,
                        ControlGuard::While {
                            stmt_id: *stmt_id,
                            domain: *domain,
                            cond: cond.clone(),
                        },
                        body,
                    )?;
                    if let ScheduledOpKind::OrderedRegion(or) = &mut self.ops[op_idx].kind {
                        or.body_region = body_region;
                    }
                    self.barrier_epoch += 1;
                }
                Statement::Let { dst, expr, .. } => {
                    self.val_equiv
                        .record_stmt_const_fact(stmt, ConstFactScope::Composed);
                    let mut tensors = Vec::new();
                    collect_loaded_tensors_in_expr(expr, &self.loaded_vals, &mut tensors);
                    if !tensors.is_empty() {
                        self.loaded_vals.insert(*dst, tensors);
                    }
                }
                Statement::Load {
                    dst,
                    tensor,
                    indices,
                    ..
                } => {
                    let is_indirect = indices
                        .iter()
                        .any(|e| expr_uses_loaded_val(e, &self.loaded_vals));
                    let mut idx_tensors = Vec::new();
                    for idx_expr in indices {
                        collect_loaded_tensors_in_expr(
                            idx_expr,
                            &self.loaded_vals,
                            &mut idx_tensors,
                        );
                    }
                    self.loaded_vals.insert(*dst, vec![*tensor]);
                    if is_indirect {
                        if !idx_tensors.contains(tensor) {
                            idx_tensors.push(*tensor);
                        }
                        let origin = self.origin_for(*stmt_id);
                        let guards = self.guard_stack.clone();
                        self.record_op(
                            region,
                            ScheduledOp {
                                origin,
                                stmt_id: *stmt_id,
                                region,
                                domain: block.domain,
                                guards: guards.clone(),
                                effects: OpEffects {
                                    reads: idx_tensors
                                        .iter()
                                        .map(|&t| self.observe_read(t))
                                        .collect(),
                                    writes: Vec::new(),
                                    memory_effect: stmt.side_effect(),
                                    barrier_epoch: self.barrier_epoch,
                                },
                                obligations: Vec::new(),
                                kind: ScheduledOpKind::IndexedAccess(
                                    ScheduledIndexedAccess {
                                        origin,
                                        domain: block.domain,
                                        memory_effect: stmt.side_effect(),
                                        exact_required: self.is_exact_required(*stmt_id, origin, &[]),
                                        is_scatter: false,
                                        region,
                                        stmt_ids: vec![*stmt_id],
                                        input_tensors: idx_tensors,
                                        output_tensors: Vec::new(),
                                        collision_law: IndexedAccessCollisionLaw::ReadOnlyGather,
                                        iter_domain: None,
                                        guards,
                                    },
                                ),
                            },
                        );
                    }
                }
                Statement::Check { cond, .. } => {
                    self.barrier_epoch += 1;
                    let mut inputs = Vec::new();
                    collect_loaded_tensors_in_expr(cond, &self.loaded_vals, &mut inputs);
                    let origin = self.origin_for(*stmt_id);
                    let guards = self.guard_stack.clone();
                    self.record_op(region, ScheduledOp {
                        origin,
                        stmt_id: *stmt_id,
                        region,
                        domain: block.domain,
                        guards: guards.clone(),
                        effects: OpEffects {
                            reads: inputs.iter().map(|&t| self.observe_read(t)).collect(),
                            writes: Vec::new(),
                            memory_effect: stmt.side_effect(),
                            barrier_epoch: self.barrier_epoch,
                        },
                        obligations: Vec::new(),
                        kind: ScheduledOpKind::OrderedRegion(ScheduledOrderedRegion {
                            origin,
                            domain: block.domain,
                            memory_effect: stmt.side_effect(),
                            exact_required: true,
                            body_region: region,
                            stmt_ids: vec![*stmt_id],
                            input_tensors: inputs,
                            output_tensors: Vec::new(),
                            order_semantics: OrderedRegionSemantics::Check,
                            guards,
                        }),
                    });
                }
                Statement::DivRem { dst, lhs, rhs, .. } => {
                    self.val_equiv
                        .record_stmt_const_fact(stmt, ConstFactScope::Composed);
                    let mut tensors = Vec::new();
                    collect_loaded_tensors_in_expr(lhs, &self.loaded_vals, &mut tensors);
                    collect_loaded_tensors_in_expr(rhs, &self.loaded_vals, &mut tensors);
                    if !tensors.is_empty() {
                        self.loaded_vals.insert(*dst, tensors);
                    }
                }
                Statement::Return { .. } => {}
            }
        }
        Ok(())
    }
}

fn expr_uses_loaded_val(expr: &PureExpr, loaded_vals: &HashMap<ValId, Vec<TensorId>>) -> bool {
    match expr {
        PureExpr::Val(v) => loaded_vals.contains_key(v),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => expr_uses_loaded_val(arg, loaded_vals),
        PureExpr::Math { args, .. } => args.iter().any(|a| expr_uses_loaded_val(a, loaded_vals)),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_uses_loaded_val(lhs, loaded_vals) || expr_uses_loaded_val(rhs, loaded_vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            expr_uses_loaded_val(a, loaded_vals)
                || expr_uses_loaded_val(b, loaded_vals)
                || expr_uses_loaded_val(c, loaded_vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_uses_loaded_val(cond, loaded_vals)
                || expr_uses_loaded_val(then_val, loaded_vals)
                || expr_uses_loaded_val(else_val, loaded_vals)
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
    }
}

fn collect_loaded_tensors_in_expr(
    expr: &PureExpr,
    loaded_vals: &HashMap<ValId, Vec<TensorId>>,
    out: &mut Vec<TensorId>,
) {
    match expr {
        PureExpr::Val(v) => {
            if let Some(tensors) = loaded_vals.get(v) {
                for &t in tensors {
                    if !out.contains(&t) {
                        out.push(t);
                    }
                }
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_loaded_tensors_in_expr(arg, loaded_vals, out),
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_loaded_tensors_in_expr(a, loaded_vals, out);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_loaded_tensors_in_expr(lhs, loaded_vals, out);
            collect_loaded_tensors_in_expr(rhs, loaded_vals, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_loaded_tensors_in_expr(a, loaded_vals, out);
            collect_loaded_tensors_in_expr(b, loaded_vals, out);
            collect_loaded_tensors_in_expr(c, loaded_vals, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_loaded_tensors_in_expr(cond, loaded_vals, out);
            collect_loaded_tensors_in_expr(then_val, loaded_vals, out);
            collect_loaded_tensors_in_expr(else_val, loaded_vals, out);
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
    }
}

fn push_unique_tensor(out: &mut Vec<TensorId>, tid: TensorId) {
    if !out.contains(&tid) {
        out.push(tid);
    }
}

fn collect_block_summary(
    block: &ComputationBlock,
    stmts_out: &mut Vec<StmtId>,
    reads_out: &mut Vec<TensorId>,
    writes_out: &mut Vec<TensorId>,
) {
    for (sid, stmt) in &block.stmts {
        if !stmts_out.contains(sid) {
            stmts_out.push(*sid);
        }
        match stmt {
            Statement::Load { tensor, .. } => push_unique_tensor(reads_out, *tensor),
            Statement::Store { tensor, .. } => push_unique_tensor(writes_out, *tensor),
            Statement::Repack { src, dst, .. } => {
                push_unique_tensor(reads_out, *src);
                push_unique_tensor(writes_out, *dst);
            }
            Statement::ReduceByIndex { dst, body, .. } => {
                push_unique_tensor(writes_out, *dst);
                collect_block_summary(body, stmts_out, reads_out, writes_out);
            }
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                collect_block_summary(body, stmts_out, reads_out, writes_out);
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                collect_block_summary(then_block, stmts_out, reads_out, writes_out);
                collect_block_summary(else_block, stmts_out, reads_out, writes_out);
            }
            Statement::While {
                cond_block, body, ..
            } => {
                collect_block_summary(cond_block, stmts_out, reads_out, writes_out);
                collect_block_summary(body, stmts_out, reads_out, writes_out);
            }
            Statement::Contract(spec) => {
                push_unique_tensor(reads_out, spec.lhs.tensor);
                push_unique_tensor(reads_out, spec.rhs.tensor);
                if let Some(ep) = &spec.epilogue {
                    if let Some(out_t) = ep.output_tensor {
                        push_unique_tensor(writes_out, out_t);
                    }
                    collect_block_summary(&ep.body, stmts_out, reads_out, writes_out);
                }
            }
            Statement::Reduce {
                pre_prune_body,
                element_body,
                outputs,
                ..
            } => {
                if let Some(pre) = pre_prune_body {
                    collect_block_summary(pre, stmts_out, reads_out, writes_out);
                }
                collect_block_summary(element_body, stmts_out, reads_out, writes_out);
                for o in outputs {
                    if let ReduceOutput::Tensor { dst, .. } = o {
                        push_unique_tensor(writes_out, *dst);
                    }
                }
            }
            Statement::Scan {
                law,
                tape_outputs,
                checkpoints,
                ..
            } => {
                for t in tape_outputs {
                    push_unique_tensor(writes_out, t.tensor);
                }
                for c in checkpoints {
                    push_unique_tensor(writes_out, c.tensor);
                }
                if let RecurrenceLaw::OrderedStep { step_body, .. } = law {
                    collect_block_summary(step_body, stmts_out, reads_out, writes_out);
                }
            }
            Statement::Collective { src, dst, .. } => {
                push_unique_tensor(reads_out, *src);
                push_unique_tensor(writes_out, *dst);
            }
            Statement::Publish { tensors, .. } => {
                for &t in tensors {
                    push_unique_tensor(reads_out, t);
                }
            }
            _ => {}
        }
    }
}

fn collect_region_value_reads(
    rv: &RegionValue,
    builder: &PlanGraphBuilder<'_>,
    out: &mut Vec<StorageAccess>,
) {
    match rv {
        RegionValue::Tensor(t) => out.push(builder.observe_read(*t)),
        RegionValue::Tuple(items) => {
            for item in items {
                collect_region_value_reads(item, builder, out);
            }
        }
        RegionValue::Scalar(_, _) => {}
    }
}

fn static_iter_domain_bound(iter_domain: &IterationDomain) -> Option<u32> {
    match iter_domain {
        IterationDomain::Range {
            start, end, step, ..
        } => match (start.simplify(), end.simplify(), step.simplify()) {
            (
                seismic_loop_ir::SymExpr::Const(s),
                seismic_loop_ir::SymExpr::Const(e),
                seismic_loop_ir::SymExpr::Const(st),
            ) if e > s && st > 0 => u32::try_from((e - s + st - 1) / st).ok(),
            (
                seismic_loop_ir::SymExpr::Const(s),
                seismic_loop_ir::SymExpr::Const(e),
                seismic_loop_ir::SymExpr::Const(st),
            ) if e <= s && st > 0 => Some(0),
            _ => None,
        },
        IterationDomain::Chained { segments, .. } if !segments.is_empty() => {
            let mut sum = 0u32;
            for seg in segments {
                sum = sum.checked_add(static_iter_domain_bound(seg)?)?;
            }
            Some(sum)
        }
        _ => None,
    }
}

/// DeviceSpec-native [`PlanGraph`] builder with explicit directed [`PairwiseLinks`]
/// authorizations and resolved rank identities (`ordered_ranks`) for multi-rank collectives.
pub fn build_plan_graph_with_links_for_device_spec(
    computation: &Computation,
    device: &DeviceSpec,
    precision: &PrecisionContract,
    batch_rows: Option<u32>,
    links: &PairwiseLinks,
    ordered_ranks: &[Identity],
) -> Result<PlanGraph, ScheduleError> {
    build_plan_graph_inner(
        computation,
        EntryInstanceId(computation.source_hash),
        device,
        precision,
        batch_rows,
        None,
        None,
        Some(CollectiveLinkAuth {
            links,
            ordered_ranks,
        }),
        None,
        None,
        Vec::new(),
    )
}

/// DeviceSpec-native [`PlanGraph`] builder using a validated [`DeviceSpec`] and
/// optional [`LinkCurve`].
pub fn build_plan_graph_for_device_spec(
    computation: &Computation,
    device: &DeviceSpec,
    precision: &PrecisionContract,
    batch_rows: Option<u32>,
    link_curve: Option<&LinkCurve>,
) -> Result<PlanGraph, ScheduleError> {
    build_plan_graph_inner(
        computation,
        EntryInstanceId(computation.source_hash),
        device,
        precision,
        batch_rows,
        None,
        link_curve,
        None,
        None,
        None,
        Vec::new(),
    )
}

/// DeviceSpec-native [`PlanGraph`] builder directly from a [`ComposedRegion`].
#[allow(clippy::too_many_arguments)]
pub fn build_plan_graph_from_composed_for_device_spec(
    composed: &ComposedRegion,
    device: &DeviceSpec,
    batch_rows: Option<u32>,
    attention_options: Option<&crate::ScheduleProgramOptions>,
    link_curve: Option<&LinkCurve>,
    collective_links: Option<CollectiveLinkAuth<'_>>,
) -> Result<PlanGraph, ScheduleError> {
    build_plan_graph_inner(
        &composed.program,
        EntryInstanceId(composed.program.source_hash),
        device,
        &composed.program.precision,
        batch_rows,
        attention_options.filter(|_| composed.entry_count() == 1),
        link_curve,
        collective_links,
        Some(&composed.stmt_origin_map),
        Some(composed.val_equiv.clone()),
        composed.proof_obligations.clone(),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_plan_graph_inner(
    computation: &Computation,
    entry_instance: EntryInstanceId,
    device: &DeviceSpec,
    precision: &PrecisionContract,
    batch_rows: Option<u32>,
    attention_options: Option<&crate::ScheduleProgramOptions>,
    link_curve: Option<&LinkCurve>,
    collective_links: Option<CollectiveLinkAuth<'_>>,
    stmt_origin_map: Option<&HashMap<StmtId, SourceOrigin>>,
    initial_val_equiv: Option<ValEquiv>,
    initial_obligations: Vec<ProofObligation>,
) -> Result<PlanGraph, ScheduleError> {
    let protocol_graph = build_protocol_graph(computation).map_err(|e| ScheduleError::Protocol {
        detail: format!("protocol graph invalid: {e:?}"),
    })?;

    // Composition already merged the facts through the entry remaps. An
    // uncomposed computation has one entry whose ABI map is the identity.
    let mut initial_obligations = initial_obligations;
    let initial_val_equiv = match initial_val_equiv {
        Some(equiv) => equiv,
        None => {
            let mut equiv = ValEquiv::default();
            let facts = &computation.dim_facts;
            for &v in facts.known_consts.keys().chain(facts.divisibility.iter().map(|(id, _)| id)) {
                equiv.register_entry_val(entry_instance, v, v);
            }
            equiv.merge_entry_facts_checked(entry_instance, facts, &mut initial_obligations)
                .map_err(|detail| ScheduleError::PlanBuild { detail })?;
            equiv
        }
    };
    let mut builder = PlanGraphBuilder::new(
        entry_instance,
        stmt_origin_map,
        computation,
        device,
        precision,
        batch_rows,
        attention_options,
        link_curve,
        collective_links,
        &protocol_graph,
        initial_val_equiv,
        initial_obligations,
    );
    let root_region = builder.push_region(
        None,
        computation.body.scope,
        computation.body.domain,
        None,
    );
    builder.walk_block(root_region, &computation.body)?;
    builder.contract_axes.resolve_aliases(&builder.val_equiv);

    Ok(PlanGraph {
        entry_instance,
        root_region,
        regions: builder.regions,
        ops: builder.ops,
        paired_contractions: builder.paired_contractions,
        protocol_graph,
        contract_axes: builder.contract_axes,
        history_tokens: HashMap::new(),
        scan_visits: HashMap::new(),
        val_equiv: builder.val_equiv,
        proof_obligations: builder.proof_obligations,
    })
}

fn realization_role_matches_op(op: &ScheduledOp, role: OriginRole) -> bool {
    match &op.kind {
        ScheduledOpKind::Contract { .. } => matches!(
            role,
            OriginRole::PrimaryCompute
                | OriginRole::SplitPartial
                | OriginRole::SplitMerge
                | OriginRole::Epilogue { .. }
        ),
        ScheduledOpKind::Reduce(_) | ScheduledOpKind::Scan(_) => matches!(
            role,
            OriginRole::PrimaryCompute | OriginRole::SplitPartial | OriginRole::SplitMerge
        ),
        ScheduledOpKind::Map(_) => matches!(
            role,
            OriginRole::PrimaryCompute
                | OriginRole::Epilogue { .. }
                | OriginRole::ConsumerLoad
                | OriginRole::RematerializedPrologue
        ),
        ScheduledOpKind::IndexedAccess(_) => matches!(
            role,
            OriginRole::PrimaryCompute
                | OriginRole::Epilogue { .. }
                | OriginRole::ConsumerLoad
                | OriginRole::RematerializedPrologue
                | OriginRole::ScalarOrControl
        ),
        ScheduledOpKind::OrderedRegion(_) => matches!(
            role,
            OriginRole::PrimaryCompute | OriginRole::ScalarOrControl
        ),
        ScheduledOpKind::Collective { .. } => role == OriginRole::Collective,
        ScheduledOpKind::Protocol { op: proto_op, .. } => match proto_op {
            ProtocolOp::Publish { .. } => role == OriginRole::Publication,
            ProtocolOp::Collective { .. } => role == OriginRole::Collective,
            ProtocolOp::RingSignal { .. } => role == OriginRole::ProtocolSignal,
            ProtocolOp::RingAwait { .. } | ProtocolOp::RingStream { .. } => {
                matches!(role, OriginRole::ProtocolWait | OriginRole::ProtocolBranch)
            }
            ProtocolOp::RingPeek { .. } => role == OriginRole::ProtocolPeek,
            ProtocolOp::RingRetire { .. } => role == OriginRole::ProtocolRetire,
            ProtocolOp::RingDrain { .. } => role == OriginRole::ProtocolDrain,
        },
    }
}

fn op_has_mandatory_observable_effect(op: &ScheduledOp) -> bool {
    if op.kind.is_check() || matches!(
        op.kind,
        ScheduledOpKind::Protocol {
            op: ProtocolOp::Publish { .. },
            ..
        } | ScheduledOpKind::Reduce(_)
            | ScheduledOpKind::Collective { .. }
    ) {
        return true;
    }
    op.obligations.iter().any(|o| {
        matches!(
            o,
            OutputObligation::BufferCert { .. }
                | OutputObligation::Collective { .. }
                | OutputObligation::Protocol { .. }
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::precision::DeclaredProvenance;
    use seismic_loop_ir::WorkDomainStatus;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::registry;
    use seismic_lang::program::{ExactFloorSet, TractableLayout, WriteGranularity};
    use seismic_loop_ir::compute::{
        ContractAxis, ContractOperand, ContractSpec, InputTransformProfile,
    };
    use seismic_loop_ir::{StorageAccess, WorkDomainKind, WorkDomainRecord};
    use crate::test_devices::{build_device_spec, TestDeviceParams};

    fn dense_view(storage: u32, extents: Vec<i64>, dtype: DType) -> PhysicalView {
        let mut strides = vec![SymExpr::Const(1); extents.len()];
        let mut running = 1i64;
        for i in (0..extents.len()).rev() {
            strides[i] = SymExpr::Const(running);
            running *= extents[i];
        }
        PhysicalView {
            storage: StorageId(storage),
            repr: registry::dense(dtype),
            decoded_dtype: dtype,
            extents: extents.into_iter().map(SymExpr::Const).collect(),
            strides,
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        }
    }

    fn view_decl(id: u32, storage: u32, extents: Vec<i64>, dtype: DType) -> ViewDecl {
        ViewDecl::Physical {
            id: TensorId(id),
            view: dense_view(storage, extents, dtype),
            layout: TractableLayout {
                modes: vec![],
                is_canonical_contiguous: true,
                min_origin_align_bytes: dtype.bytes().max(1) as u32,
            },
            granularity: WriteGranularity {
                data_word_elems: 1,
                data_word_bytes: dtype.bytes().max(1) as u32,
                scale_block_elems: None,
                scale_block_bytes: None,
                packed_axis: None,
            },
            role: TensorRole::Input,
        }
    }

    fn make_contract(
        lhs_tensor: TensorId,
        rhs_tensor: TensorId,
        m_extent: i64,
        n_extent: i64,
        k_extent: i64,
        out_val: ValId,
        lhs_transform: Option<InputTransform>,
    ) -> ContractSpec {
        let fp16 = registry::dense(DType::F16);
        ContractSpec {
            domain: WorkDomainId(0),
            batch_axes: vec![],
            m_axes: vec![ContractAxis {
                axis: AxisId(0),
                extent: SymExpr::Const(m_extent),
            }],
            n_axes: vec![ContractAxis {
                axis: AxisId(1),
                extent: SymExpr::Const(n_extent),
            }],
            k_axes: vec![ContractAxis {
                axis: AxisId(2),
                extent: SymExpr::Const(k_extent),
            }],
            lhs: ContractOperand {
                tensor: lhs_tensor,
                access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                use_repr: fp16,
                input_transform: lhs_transform,
                exact_floor: false,
                aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: rhs_tensor,
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                use_repr: fp16,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            accum_dtype: DType::F32,
            outputs: vec![(out_val, DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        }
    }

    fn make_prog(views: Vec<ViewDecl>, stmts: Vec<(StmtId, Statement)>) -> Computation {
        let params = views
            .iter()
            .map(|v| {
                let ViewDecl::Physical { id, .. } = v;
                RegionParam::Tensor(*id)
            })
            .collect();
        Computation {
            dim_facts: Default::default(),
            extent_bounds: Vec::new(),
            source_hash: 0,
            params,
            views,
            rings: vec![],
            lease_params: vec![],
            lease_returns: vec![],
            body: ComputationBlock {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts,
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Scalar(PureExpr::Const(ReferenceScalar::I32(0)), DType::I32),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            exact_floors: ExactFloorSet::default(),
            provenance: DeclaredProvenance::default(),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        }
    }

    #[test]
    fn cost_shape_survives_specialization_and_entry_rebinding() {
        use crate::planning::{compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput};
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
        use seismic_loop_ir::compute::lift::lift_monomorphized_entry;

        let source = "fn copy<dim K>(x: &[K] f32, y: &mut [K] f32) where K % 32 == 0 {
            par for i in 0..K { y[i] = x[i]; }
        }";
        let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
        let device = build_device_spec(TestDeviceParams::default());
        let precision = PrecisionContract::default_fidelity_margin();
        let shapes = [Some(8192), None, Some(0)];
        let mut entries = Vec::new();
        let mut params = Vec::new();
        for k in shapes {
            let mut bindings = StagedBindings::default();
            if let Some(n) = k {
                bindings.known_dims.insert("K".into(), n);
            }
            let mono = monomorphize_entry(&checked, "copy", bindings, precision.clone()).unwrap();
            let lifted = lift_monomorphized_entry(&mono).unwrap();
            let symbol = mono.entry.schema.dimensions[0].symbol;
            let SymExpr::Param(v) = lifted.symbols[&symbol] else { unreachable!() };
            let graph = build_plan_graph_for_device_spec(
                &lifted.program, &device, &precision, None, None,
            ).unwrap();
            assert_eq!(graph.val_equiv.known_const_of(v), k.map(u64::from));
            params.push(v);
            entries.push(RegionEntryInput {
                entry_name: "copy".into(),
                bindings_signature: format!("{k:?}"),
                program: lifted.program,
                port_bindings: Vec::new(),
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            });
        }
        let composed = compose_region_for_device_spec(
            &entries, RegionDispatchRegime::General, &device,
        ).unwrap();
        let graph = build_plan_graph_from_composed_for_device_spec(
            &composed, &device, None, None, None, None,
        ).unwrap();
        for ((entry, v), k) in composed.instances.iter().zip(params).zip(shapes) {
            let id = entry.val_remap[&v];
            assert_eq!(graph.val_equiv.known_const_of(id), k.map(u64::from));
            if let Some(n) = k {
                assert!(graph.proof_obligations.iter().any(|obligation| matches!(
                    obligation, ProofObligation::DimEqual {
                        lhs: SymExpr::Param(lhs), rhs: SymExpr::Const(rhs), ..
                    } if *lhs == id && *rhs == i64::from(n)
                )));
            } else {
                assert_eq!(graph.val_equiv.divisibility_of(id), Some(32));
            }
        }
    }

    #[test]
    fn cost_shape_survives_late_aliases_and_conflicting_role_order() {
        let mut contract = make_contract(TensorId(0), TensorId(1), 1, 16, 16, ValId(0), None);
        let rows = SymExpr::Param(ValId(8));
        let width = SymExpr::Param(ValId(5));
        let alias = SymExpr::Param(ValId(2));
        contract.m_axes[0].extent = rows.clone();
        contract.n_axes[0].extent = width.clone();

        let mut axes = ContractAxes::default();
        axes.observe(&contract);
        let mut equiv = ValEquiv::default();
        let mut obligations = Vec::new();
        equiv.unify_sym_wired("width", &width, &alias, &mut obligations);
        equiv.unify_sym_wired("rows", &rows, &width, &mut obligations);
        axes.resolve_aliases(&equiv);
        for symbol in [alias, width, rows] {
            assert_eq!(axes.roles[&symbol], ContractAxisRole::Rows);
        }
        assert_eq!(obligations.len(), 2);
    }

    #[test]
    fn untransformed_sibling_contractions_share_pair_group_for_same_input_and_m_extent() {
        let target = build_device_spec(TestDeviceParams::default());
        let prec = PrecisionContract::default_fidelity_margin();
        let views = vec![
            view_decl(0, 0, vec![1, 1024], DType::F16), // shared activation x[1, H]
            view_decl(1, 1, vec![1024, 1024], DType::F16), // b_weight
            view_decl(2, 2, vec![1024, 1024], DType::F16), // c_weight
            view_decl(3, 3, vec![1024, 1024], DType::F16), // x_weight
        ];
        let c_b = make_contract(TensorId(0), TensorId(1), 1, 1024, 1024, ValId(10), None);
        let c_c = make_contract(TensorId(0), TensorId(2), 1, 1024, 1024, ValId(11), None);
        let c_x = make_contract(TensorId(0), TensorId(3), 1, 1024, 1024, ValId(12), None);
        let prog = make_prog(
            views,
            vec![
                (StmtId(10), Statement::Contract(c_b)),
                (StmtId(11), Statement::Contract(c_c)),
                (StmtId(12), Statement::Contract(c_x)),
            ],
        );

        let plan = build_plan_graph_for_device_spec(&prog, &target, &prec, Some(1), None)
            .expect("plan graph");
        assert_eq!(plan.paired_contractions.len(), 1);
        assert_eq!(plan.paired_contractions[0].shared_transform, None);
        assert_eq!(
            plan.paired_contractions[0].stmt_ids,
            vec![StmtId(10), StmtId(11), StmtId(12)]
        );
        let groups: Vec<usize> = plan.contracts().map(|(_, _, pg)| pg).collect();
        assert_eq!(groups, vec![0, 0, 0]);

    }

    #[test]
    fn untransformed_contractions_do_not_pair_across_write_alias_tensor_m_or_transform() {
        let target = build_device_spec(TestDeviceParams::default());
        let prec = PrecisionContract::default_fidelity_margin();
        let base_views = vec![
            view_decl(0, 0, vec![1, 1024], DType::F16),    // x0 (Storage 0)
            view_decl(1, 1, vec![1024, 1024], DType::F16), // w1
            view_decl(2, 2, vec![1024, 1024], DType::F16), // w2
            view_decl(3, 3, vec![1, 1024], DType::F16),    // x1 (different tensor & storage)
            view_decl(4, 0, vec![1, 1024], DType::F16),    // alias of x0 (Storage 0)
        ];

        // 1. Different lhs tensor -> must NOT pair.
        let diff_tensor_prog = make_prog(
            base_views.clone(),
            vec![
                (
                    StmtId(10),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(1),
                        1,
                        1024,
                        1024,
                        ValId(10),
                        None,
                    )),
                ),
                (
                    StmtId(11),
                    Statement::Contract(make_contract(
                        TensorId(3),
                        TensorId(2),
                        1,
                        1024,
                        1024,
                        ValId(11),
                        None,
                    )),
                ),
            ],
        );
        let diff_tensor_plan =
            build_plan_graph_for_device_spec(&diff_tensor_prog, &target, &prec, Some(1), None)
                .expect("diff tensor plan");
        assert_eq!(diff_tensor_plan.paired_contractions.len(), 2);

        // 2. Different M extent on same tensor -> must NOT pair.
        let diff_m_prog = make_prog(
            base_views.clone(),
            vec![
                (
                    StmtId(10),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(1),
                        1,
                        1024,
                        1024,
                        ValId(10),
                        None,
                    )),
                ),
                (
                    StmtId(11),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(2),
                        4,
                        1024,
                        1024,
                        ValId(11),
                        None,
                    )),
                ),
            ],
        );
        let diff_m_plan =
            build_plan_graph_for_device_spec(&diff_m_prog, &target, &prec, Some(1), None)
                .expect("diff m plan");
        assert_eq!(diff_m_plan.paired_contractions.len(), 2);

        // 3. Intervening write to aliasing tensor -> must NOT pair.
        let alias_write_prog = make_prog(
            base_views.clone(),
            vec![
                (
                    StmtId(10),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(1),
                        1,
                        1024,
                        1024,
                        ValId(10),
                        None,
                    )),
                ),
                (
                    StmtId(15),
                    Statement::Store {
                        scope: ControlScopeId(0),
                        tensor: TensorId(4),
                        indices: vec![
                            PureExpr::Const(ReferenceScalar::U32(0)),
                            PureExpr::Const(ReferenceScalar::U32(0)),
                        ],
                        value: PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits())),
                    },
                ),
                (
                    StmtId(11),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(2),
                        1,
                        1024,
                        1024,
                        ValId(11),
                        None,
                    )),
                ),
            ],
        );
        let alias_write_plan =
            build_plan_graph_for_device_spec(&alias_write_prog, &target, &prec, Some(1), None)
                .expect("alias write plan");
        assert_eq!(alias_write_plan.paired_contractions.len(), 2);

        // 4. Mixed Some(transform) vs None -> must NOT pair.
        let xform = InputTransform {
            profile: InputTransformProfile::PackDenseFragment,
            source_view: TensorId(0),
            source_version: 0,
            group_size: 32,
        };
        let mixed_xform_prog = make_prog(
            base_views,
            vec![
                (
                    StmtId(10),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(1),
                        1,
                        1024,
                        1024,
                        ValId(10),
                        Some(xform),
                    )),
                ),
                (
                    StmtId(11),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(2),
                        1,
                        1024,
                        1024,
                        ValId(11),
                        None,
                    )),
                ),
            ],
        );
        let mixed_xform_plan =
            build_plan_graph_for_device_spec(&mixed_xform_prog, &target, &prec, Some(1), None)
                .expect("mixed xform plan");
        assert_eq!(mixed_xform_plan.paired_contractions.len(), 2);
    }

    #[test]
    fn untransformed_siblings_pair_in_mrw_decode_and_stay_separate_in_mma_prefill() {
        use seismic_operand::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport,
        };
        let target = build_device_spec(TestDeviceParams {
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            ..TestDeviceParams::default()
        });
        let prec = PrecisionContract::default_fidelity_margin();

        // 1. Static M=1384 prefill (Mma regime): untransformed Gate+Up stay separate.
        let prefill_views = vec![
            view_decl(0, 0, vec![1384, 2048], DType::F16),
            view_decl(1, 1, vec![6144, 2048], DType::F16),
            view_decl(2, 2, vec![6144, 2048], DType::F16),
        ];
        let prefill_prog = make_prog(
            prefill_views.clone(),
            vec![
                (
                    StmtId(10),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(1),
                        1384,
                        6144,
                        2048,
                        ValId(10),
                        None,
                    )),
                ),
                (
                    StmtId(11),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(2),
                        1384,
                        6144,
                        2048,
                        ValId(11),
                        None,
                    )),
                ),
            ],
        );
        let prefill_plan =
            build_plan_graph_for_device_spec(&prefill_prog, &target, &prec, Some(1384), None)
                .expect("prefill plan graph");
        assert_eq!(
            prefill_plan.paired_contractions.len(),
            2,
            "untransformed Mma prefill siblings must NOT share a pair_group"
        );
        let prefill_regimes: Vec<&TileRegime> = prefill_plan
            .contracts()
            .map(|(_, sched, _)| &sched.regime)
            .collect();
        assert!(
            prefill_regimes
                .iter()
                .all(|r| matches!(r, TileRegime::Mma { .. })),
            "expected Mma regime for M=1384 prefill, got {prefill_regimes:?}"
        );

        // 2. Transformed siblings in M=1384 Mma prefill STILL share one pair_group.
        let xform = InputTransform {
            profile: InputTransformProfile::PackDenseFragment,
            source_view: TensorId(0),
            source_version: 0,
            group_size: 32,
        };
        let xform_prefill_prog = make_prog(
            prefill_views,
            vec![
                (
                    StmtId(10),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(1),
                        1384,
                        6144,
                        2048,
                        ValId(10),
                        Some(xform),
                    )),
                ),
                (
                    StmtId(11),
                    Statement::Contract(make_contract(
                        TensorId(0),
                        TensorId(2),
                        1384,
                        6144,
                        2048,
                        ValId(11),
                        Some(xform),
                    )),
                ),
            ],
        );
        let xform_prefill_plan = build_plan_graph_for_device_spec(
            &xform_prefill_prog,
            &target,
            &prec,
            Some(1384),
            None,
        )
        .expect("transformed prefill plan graph");
        assert_eq!(
            xform_prefill_plan.paired_contractions.len(),
            1,
            "transformed Mma prefill siblings must still share a pair_group"
        );
        assert!(xform_prefill_plan.paired_contractions[0].is_paired());

        // 3. Symbolic M extent resolved via `batch_rows`:
        //    - `batch_rows = Some(1)` -> Mrw decode -> pairs untransformed siblings.
        //    - `batch_rows = Some(1384)` -> Mma prefill -> keeps untransformed siblings separate.
        let mut sym_c0 = make_contract(TensorId(0), TensorId(1), 1, 6144, 2048, ValId(10), None);
        let mut sym_c1 = make_contract(TensorId(0), TensorId(2), 1, 6144, 2048, ValId(11), None);
        let sym_m = SymExpr::Param(ValId(0));
        sym_c0.m_axes[0].extent = sym_m.clone();
        sym_c1.m_axes[0].extent = sym_m;
        let sym_views = vec![
            view_decl(0, 0, vec![1, 2048], DType::F16),
            view_decl(1, 1, vec![6144, 2048], DType::F16),
            view_decl(2, 2, vec![6144, 2048], DType::F16),
        ];
        let sym_prog = make_prog(
            sym_views,
            vec![
                (StmtId(10), Statement::Contract(sym_c0)),
                (StmtId(11), Statement::Contract(sym_c1)),
            ],
        );
        let sym_decode_plan =
            build_plan_graph_for_device_spec(&sym_prog, &target, &prec, Some(1), None)
                .expect("symbolic decode plan");
        assert_eq!(
            sym_decode_plan.paired_contractions.len(),
            1,
            "symbolic M with batch_rows=1 (Mrw) must pair untransformed siblings"
        );
        assert!(sym_decode_plan
            .contracts()
            .all(|(_, s, _)| matches!(s.regime, TileRegime::Mrw { .. })));

        let sym_prefill_plan =
            build_plan_graph_for_device_spec(&sym_prog, &target, &prec, Some(1384), None)
                .expect("symbolic prefill plan");
        assert_eq!(
            sym_prefill_plan.paired_contractions.len(),
            2,
            "symbolic M with batch_rows=1384 (Mma) must keep untransformed siblings separate"
        );
        assert!(sym_prefill_plan
            .contracts()
            .all(|(_, s, _)| matches!(s.regime, TileRegime::Mma { .. })));
    }
}

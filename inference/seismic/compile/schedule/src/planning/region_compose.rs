//! Option C Multi-Entry `Computation` Region Composition (`seismic_schedule::planning::region_compose`).
//!
//! Composes multiple adjacent operator entries into a single `Computation` region with:
//! 1. **Canonical local instance numbering (`0..N`)**: every entry in a composed region receives
//!    a position-independent local `EntryInstanceId(local_idx)` and deterministic alpha-renamed
//!    IDs (`TensorId`, `StorageId`, `ValId`, `AxisId`, `StmtId`, `ControlScopeId`, `WorkDomainId`,
//!    `RingId`, `LeaseValId`).
//! 2. **Structural cache key ([`ComposedRegionCacheKey`])**: keyed purely by canonical region
//!    structure (ordered entry names, staged bindings signature, port wiring, view dtype/repr/geometry,
//!    precision contract, dispatch regime, target arch), NEVER by global block/node IDs or pointers.
//! 3. **Repeated-entry rebinding safety (Astra `me69ua`)**: when the same entry appears multiple
//!    times inside one composed region with distinct tensor bindings, each instance receives a
//!    strictly disjoint alpha-renaming namespace so tensor/storage IDs never alias unless
//!    explicitly bound to the same external port or intermediate wire.
//! 4. **Correct-by-construction buffer elision**: an intermediate scratch buffer between producer
//!    and consumer is elided ONLY when ALL of:
//!    - single-consumer (`fan_out == 1`, no external/escaped read, no cross-step publish),
//!    - exact matching dtype, representation, layout, granularity, and domain geometry,
//!    - compatible parallel domain and target hardware SMEM + register budget.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_lang::program::{ExactFloorSet, TractableLayout};
use seismic_loop_ir::compute::{EntryInstanceId, EntryValFacts, SourceOrigin};
use seismic_loop_ir::compute::{
    ComputationBlock, CertifiedLaw, CheckpointDesc, ContractAxis, ContractEpilogue, ContractOperand,
    ContractSpec, InputTransform, IterationDomain, LeaseValId, Computation, PruneCert,
    PruneRule, PublishScope, PvContractDesc, RecurrenceLaw, ReduceOutput, RingDecl,
    RingDrainingArm, RingId, RingReadyArm, Statement, TapeOutputDesc, ViewDecl,
};
use seismic_loop_ir::{
    AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, SlabBacking, StmtId,
    StorageAccess, StorageId, SymExpr, TensorId, TensorRole, UseEdge, ValId, WorkDomainId,
    WorkDomainRecord,
};

use seismic_operand::DeviceSpec;

// ---------------------------------------------------------------------------
// Core Public Types
// ---------------------------------------------------------------------------

/// Logical intermediate value wire connecting a producer entry output port to
/// one or more consumer entry input ports inside a region or step-graph DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionValueId(pub u32);

/// Disjoint typed namespace for region boundary tensor slots.
///
/// Separates caller-named external inputs/weights/outputs (`External`) from
/// compiler-managed region I/O wires (`RegionIo`) so an explicit external port
/// literally named `"__region_io_0"` can never collide with an internal region
/// I/O wire.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegionSlotKey {
    /// Explicit external input, weight, or output port named by the caller.
    External(String),
    /// Non-elided intermediate wire exposed across a region boundary.
    RegionIo(RegionValueId),
}

impl RegionSlotKey {
    /// Injective canonical encoding into a flat string namespace.
    ///
    /// Uses disjoint prefix tags (`"ext:"` vs `"io:"`) so no explicit external
    /// port name (including `"__region_io_0"`, `"io:0"`, or `"ext:..."`) can
    /// collide with a `RegionIo` slot or another `External` slot.
    pub fn to_injective_name(&self) -> String {
        match self {
            Self::External(name) => format!("ext:{name}"),
            Self::RegionIo(RegionValueId(id)) => format!("io:{id}"),
        }
    }

    /// Inverse of [`Self::to_injective_name`].
    pub fn from_injective_name(encoded: &str) -> Option<Self> {
        if let Some(name) = encoded.strip_prefix("ext:") {
            Some(Self::External(name.to_owned()))
        } else if let Some(id_str) = encoded.strip_prefix("io:") {
            id_str
                .parse::<u32>()
                .ok()
                .map(|id| Self::RegionIo(RegionValueId(id)))
        } else {
            None
        }
    }
}

/// Dispatch regime for structural cache keying and fusion compatibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionDispatchRegime {
    Decode { batch_m: u32 },
    Verify { batch_m: u32 },
    Prefill { batch_m: u32 },
    General,
}

/// Target of a single tensor port on an entry being composed into a region.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RegionPortTarget {
    /// Region-external input, weight, or output buffer identified by canonical port name.
    /// Two entry instances share a `TensorId`/`StorageId` ONLY if they bind to the exact
    /// same `External.name`.
    External { name: String, is_mut: bool },
    /// Intermediate logical value produced by an earlier entry in the region.
    Intermediate {
        value_id: RegionValueId,
        /// `true` if this port is the producer (writer); `false` if consumer (reader).
        is_producer: bool,
        /// `true` if any consumer outside this region (or host readback) also observes `value_id`.
        escaped_external: bool,
        /// `true` if this buffer has an implicit/inverse consumer (e.g. `inverse` RMS scale or
        /// residual stream state read by a later stage outside the direct producer->consumer edge).
        has_implicit_or_inverse_consumer: bool,
        /// `true` if writing/reading this buffer carries an external/host/persistent-state effect.
        has_external_state_effect: bool,
    },
}

/// Binding of one parameter `TensorId` in an entry's `Computation` to a [`RegionPortTarget`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EntryPortBinding {
    pub local_tensor: TensorId,
    pub port_name: String,
    pub target: RegionPortTarget,
}

/// Parallel iteration domain summary for legality checks between producer and consumer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ParallelDomainSummary {
    /// Leading parallel row extent (e.g. `M`), if statically or symbolically known.
    pub row_extent: Option<String>,
    /// Leading parallel column/channel extent (e.g. `H` or `S*H`), if known.
    pub col_extent: Option<String>,
    /// Whether a single CTA owns a full row (enabling CTA-local norms/reductions).
    pub row_owned_cta: bool,
}

impl Default for ParallelDomainSummary {
    fn default() -> Self {
        Self {
            row_extent: None,
            col_extent: None,
            row_owned_cta: true,
        }
    }
}

/// Resource footprint estimate for one entry inside a composed region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EntryResourceEstimate {
    pub smem_bytes: u64,
    pub regs_per_thread: u32,
}

/// One entry to be composed into a multi-entry `Computation` region.
#[derive(Clone, Debug)]
pub struct RegionEntryInput {
    pub entry_name: String,
    /// Canonical staged bindings signature (dims/reprs/bools — never global node IDs).
    pub bindings_signature: String,
    pub program: Computation,
    pub port_bindings: Vec<EntryPortBinding>,
    pub parallel_domain: ParallelDomainSummary,
    pub resource_estimate: EntryResourceEstimate,
}

/// Explicit reason why an intermediate buffer CANNOT be elided.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BufferElisionRefusal {
    /// Fan-out != 1 (multiple consumers read this intermediate).
    MultiConsumerFanOut { consumer_count: usize },
    /// Zero consumers (dead or region-output buffer).
    NoInRegionConsumer,
    /// Intermediate escapes the region (external reader or host readback).
    EscapedExternalRead,
    /// Intermediate has an implicit or inverse consumer (hidden fan-out > 1).
    ImplicitOrInverseConsumer,
    /// Intermediate carries an external/host/persistent-state effect.
    ExternalStateEffect,
    /// Producer emits a `PublishScope::CrossStep` on this tensor.
    CrossStepPublish,
    /// Producer and consumer disagree on `DType` or `RepresentationId` (hidden cast/reinterpret).
    DtypeOrReprMismatch {
        producer_dtype: DType,
        consumer_dtype: DType,
        producer_repr: RepresentationId,
        consumer_repr: RepresentationId,
    },
    /// Producer and consumer disagree on domain extents, layout, or write granularity.
    GeometryOrLayoutMismatch {
        producer_extents: Vec<String>,
        consumer_extents: Vec<String>,
    },
    /// Producer or consumer view is not a `ViewDecl::Physical`.
    NonPhysicalView,
    /// Producer and consumer have incompatible parallel domains.
    IncompatibleParallelDomain {
        producer_domain: ParallelDomainSummary,
        consumer_domain: ParallelDomainSummary,
    },
    /// A symbolic or overflowing layout cannot justify removing a buffer.
    UnresolvedFootprint,
    /// Eliding into SMEM/registers would exceed target CTA shared memory limit.
    SmemBudgetExceeded { required_bytes: u64, limit_bytes: u64 },
    /// Combining producer + consumer would exceed target per-thread register limit.
    RegisterBudgetExceeded {
        required_regs: u32,
        limit_regs: u32,
    },
}

/// Result of the correct-by-construction buffer elision check for one [`RegionValueId`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BufferElisionDecision {
    Elided {
        value_id: RegionValueId,
        scratch_tensor: TensorId,
        saved_bytes: u64,
    },
    Materialized {
        value_id: RegionValueId,
        tensor: TensorId,
        reason: BufferElisionRefusal,
    },
}

impl BufferElisionDecision {
    pub fn is_elided(&self) -> bool {
        matches!(self, Self::Elided { .. })
    }

    pub fn value_id(&self) -> RegionValueId {
        match self {
            Self::Elided { value_id, .. } | Self::Materialized { value_id, .. } => *value_id,
        }
    }
}

// ---------------------------------------------------------------------------
// Structural Cache Key (Position-Independent, Canonical 0..N)
// ---------------------------------------------------------------------------

/// Original entry-local addressing, including aliases, pitch, offset and
/// page table. No composed or step IDs participate in the cache key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalViewSig {
    pub port_name: String,
    pub view: PhysicalView,
    pub layout: TractableLayout,
    pub granularity: seismic_lang::program::WriteGranularity,
    pub is_mut: bool,
}

/// Canonical entry signature inside [`ComposedRegionCacheKey`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalEntryKey {
    /// Canonical local instance index `0..N` inside this composed region.
    pub local_instance: u32,
    pub entry_name: String,
    pub bindings_signature: String,
    /// Deterministic digest of the entry's source hash, IR body, precision, and exact floors.
    /// Prevents cache collisions when two entries share name/ABI but have different math.
    pub source_body_digest: u64,
    pub ports: Vec<CanonicalViewSig>,
}

/// Canonical wiring edge between local instances `0..N`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalWiringEdge {
    pub producer_local_idx: u32,
    pub producer_port: String,
    pub consumer_local_idx: u32,
    pub consumer_port: String,
    pub elided: bool,
}

/// Canonical incidence mapping one entry's external port to its canonical external slot index.
///
/// Captures aliasing and rewiring between external slots (e.g. `[A, B]` where op2 reads `A`
/// vs op2 reads `B`), which `external_port_order` alone cannot distinguish.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalExternalIncidence {
    pub local_instance: u32,
    pub port_name: String,
    pub external_slot_idx: usize,
    pub is_mut: bool,
}

/// Maximum number of independent legal vertical prologue->contraction choice pairs
/// enumerated exhaustively (`2^k` realizations, at most 16) inside one composed span.
///
/// Whenever a composed span exceeds this exact bound, `compose_region_for_device_spec`
/// retains a bounded set of realizations AND records an explicit
/// [`crate::planning::providers::FrontierCut::Provider`] on
/// [`ComposedRegion::incomplete_fusion_cuts`] so downstream search never silently
/// drops mixed-winner realizations.
pub const MAX_EXACT_VERTICAL_CHOICE_PAIRS: usize = 4;

const MAX_BOUNDED_VERTICAL_REALIZATIONS: usize = 16;

/// Canonical per-pair vertical prologue-into-contraction fusion decision recorded
/// inside [`ComposedRegionCacheKey`].
///
/// Included in `PartialEq`, `Eq`, `Hash`, and [`ComposedRegionCacheKey::structural_hash`]
/// so distinct realizations of the exact same `(entries, edges, wiring, precision, regime,
/// target)` span NEVER collide in caches, denials, or manifests.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VerticalFusionDecisionKey {
    /// Original entry statement origin of the producer `ParFor` (when mapped).
    pub producer_origin: Option<SourceOrigin>,
    /// Original entry statement origin of the consumer contraction `ParFor` (when mapped).
    pub consumer_origin: Option<SourceOrigin>,
    /// Deterministic site ordinal among legal vertical choice pairs in top-level order.
    pub site_index: u32,
    /// `true` iff this pair is vertically fused in this realization; `false` if kept unfused.
    pub fused: bool,
}

/// Structural cache key for a composed multi-entry region.
///
/// Keyed purely by canonical region structure (ordered entry names + source body digest +
/// bindings + edge wiring + external slot incidence + dtype/repr + precision + exact floors +
/// regime + target fingerprint + vertical fusion choice decisions), NEVER by global block/node IDs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComposedRegionCacheKey {
    pub entries: Vec<CanonicalEntryKey>,
    pub edges: Vec<CanonicalWiringEdge>,
    pub external_port_order: Vec<(String, bool)>,
    pub external_slot_incidence: Vec<CanonicalExternalIncidence>,
    pub precision_key: String,
    pub exact_floors_key: String,
    pub regime: RegionDispatchRegime,
    pub target_name: String,
    pub target_fingerprint: u64,
    /// Canonical vertical prologue->contraction decisions for this exact realization.
    /// Empty when the region has no multi-realization vertical choice points.
    pub vertical_fusion_decisions: Vec<VerticalFusionDecisionKey>,
}

impl ComposedRegionCacheKey {
    /// Deterministic 64-bit FNV-1a structural fingerprint (independent of `RandomState`).
    pub fn structural_hash(&self) -> u64 {
        let mut h = Fnv64Hasher::new();
        self.hash(&mut h);
        h.finish()
    }
}

/// Deterministic FNV-1a 64-bit hasher for position-independent structural hashes.
struct Fnv64Hasher(u64);

impl Fnv64Hasher {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }
}

impl Hasher for Fnv64Hasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }
}

// ---------------------------------------------------------------------------
// Composed Region Output & Errors
// ---------------------------------------------------------------------------

/// Metadata for one entry instance `0..N` inside a [`ComposedRegion`].
#[derive(Clone, Debug)]
pub struct ComposedEntryInstance {
    pub local_idx: u32,
    pub entry_instance_id: EntryInstanceId,
    pub entry_name: String,
    pub bindings_signature: String,
    /// Mapping from original entry `TensorId` -> composed `TensorId`.
    pub tensor_remap: HashMap<TensorId, TensorId>,
    /// Mapping from original entry `StmtId` -> composed `StmtId`.
    pub stmt_remap: HashMap<StmtId, StmtId>,
    /// Mapping from original entry `ValId` -> composed `ValId`.
    pub val_remap: HashMap<ValId, ValId>,
    /// Original channels and lease values mapped by this entry's composition.
    pub ring_remap: HashMap<RingId, RingId>,
    pub lease_remap: HashMap<LeaseValId, LeaseValId>,
}

/// Result of composing `1..=N` entries into one canonical [`Computation`].
#[derive(Clone, Debug)]
pub struct ComposedRegion {
    pub program: Computation,
    pub cache_key: ComposedRegionCacheKey,
    pub instances: Vec<ComposedEntryInstance>,
    /// Inverse map: composed `StmtId` -> `(EntryInstanceId(local_idx), original_stmt_id)`.
    pub stmt_origin_map: HashMap<StmtId, SourceOrigin>,
    /// External port name -> composed `TensorId`.
    pub external_tensors: BTreeMap<String, TensorId>,
    /// Intermediate wire `RegionValueId` -> composed `TensorId`.
    pub intermediate_tensors: BTreeMap<RegionValueId, TensorId>,
    /// Buffer elision decision for every intermediate wire in this region.
    pub elision_decisions: Vec<BufferElisionDecision>,
    /// Absent until all retained scratch extents have a concrete size.
    pub estimated_smem_bytes: Option<u64>,
    /// Peak estimated registers per thread for the composed region.
    pub estimated_regs_per_thread: u32,
    /// Scoped per-instance equivalence classes and proven dimension/layout/no-alias facts.
    pub val_equiv: ValEquiv,
    /// Compiler-emitted proof obligations generated while wiring views across entries.
    pub proof_obligations: Vec<ProofObligation>,
    /// Independently reachable alternative composed realizations of this exact
    /// region (e.g. unfused vs fused / mixed multi-pair vertical prologue-into-contraction
    /// forms), each carrying a strictly distinct [`ComposedRegionCacheKey`].
    pub alternative_realizations: Vec<std::sync::Arc<ComposedRegion>>,
    /// Explicit search-incompleteness cuts recorded whenever the number of
    /// independent legal vertical-fusion choice pairs exceeded
    /// [`MAX_EXACT_VERTICAL_CHOICE_PAIRS`].
    pub incomplete_fusion_cuts: Vec<crate::planning::providers::FrontierCut>,
}

impl ComposedRegion {
    /// Total number of independently reachable realizations (`1 + alternative_realizations.len()`).
    pub fn realization_count(&self) -> usize {
        1 + self.alternative_realizations.len()
    }

    /// Resolve a realization index scoped to this root (`0` = primary `self`,
    /// `1..=alternative_realizations.len()` = `alternative_realizations[idx - 1]`).
    pub fn realization(&self, index: usize) -> Option<&ComposedRegion> {
        if index == 0 {
            Some(self)
        } else {
            self.alternative_realizations
                .get(index - 1)
                .map(std::sync::Arc::as_ref)
        }
    }

    /// Resolve a realization index as an `Arc<ComposedRegion>` without cloning the region.
    pub fn realization_arc(
        self: &std::sync::Arc<Self>,
        index: usize,
    ) -> Option<std::sync::Arc<Self>> {
        if index == 0 {
            Some(std::sync::Arc::clone(self))
        } else {
            self.alternative_realizations.get(index - 1).cloned()
        }
    }

    /// Iterate every independently reachable composed realization of this region
    /// (the primary `self` plus any preserved non-dominated [`Self::alternative_realizations`]).
    pub fn reachable_realizations(&self) -> impl Iterator<Item = &ComposedRegion> {
        std::iter::once(self).chain(
            self.alternative_realizations
                .iter()
                .map(std::sync::Arc::as_ref),
        )
    }

    /// Iterate every reachable realization as `(index, Arc<ComposedRegion>)` scoped to this root.
    pub fn reachable_realization_arcs(
        self: &std::sync::Arc<Self>,
    ) -> impl Iterator<Item = (usize, std::sync::Arc<Self>)> + '_ {
        std::iter::once((0, std::sync::Arc::clone(self))).chain(
            self.alternative_realizations
                .iter()
                .enumerate()
                .map(|(i, alt)| (i + 1, std::sync::Arc::clone(alt))),
        )
    }
    /// Number of original entries fused into this single composed region.
    pub fn entry_count(&self) -> usize {
        self.instances.len()
    }

    /// Number of intermediate buffers elided into region-local scratch.
    pub fn elided_buffer_count(&self) -> usize {
        self.elision_decisions
            .iter()
            .filter(|d| d.is_elided())
            .count()
    }

    /// Total intermediate bytes saved by buffer elision.
    pub fn elided_bytes(&self) -> u64 {
        self.elision_decisions
            .iter()
            .map(|d| match d {
                BufferElisionDecision::Elided { saved_bytes, .. } => *saved_bytes,
                BufferElisionDecision::Materialized { .. } => 0,
            })
            .sum()
    }

    /// Disjoint typed boundary slot table mapping every external port and every
    /// boundary-exposed (non-elided, parameter-visible) intermediate wire to its
    /// composed `TensorId`.
    ///
    /// Because `RegionSlotKey::External` and `RegionSlotKey::RegionIo` are
    /// distinct enum variants, an explicit external slot named `"__region_io_0"`
    /// never aliases an intermediate wire.
    pub fn boundary_slots(&self) -> BTreeMap<RegionSlotKey, TensorId> {
        let mut slots = BTreeMap::new();
        for (name, &tid) in &self.external_tensors {
            let prev = slots.insert(RegionSlotKey::External(name.clone()), tid);
            debug_assert!(prev.is_none());
        }
        let param_tensors: HashSet<TensorId> = self
            .program
            .params
            .iter()
            .filter_map(|p| match p {
                RegionParam::Tensor(tid) => Some(*tid),
                RegionParam::Scalar(_, _) => None,
            })
            .collect();
        for (&vid, &tid) in &self.intermediate_tensors {
            if param_tensors.contains(&tid) {
                let prev = slots.insert(RegionSlotKey::RegionIo(vid), tid);
                debug_assert!(prev.is_none());
            }
        }
        slots
    }

    /// Injective string-keyed projection of [`Self::boundary_slots`].
    pub fn injective_boundary_slots(&self) -> BTreeMap<String, TensorId> {
        self.boundary_slots()
            .into_iter()
            .map(|(k, tid)| (k.to_injective_name(), tid))
            .collect()
    }
}

/// Errors produced during multi-entry region composition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionComposeError {
    EmptyRegion,
    DuplicateProducer {
        value_id: RegionValueId,
    },
    MissingProducer {
        value_id: RegionValueId,
        consumer_entry: String,
    },
    ProducerAfterConsumer {
        value_id: RegionValueId,
        producer_idx: usize,
        consumer_idx: usize,
    },
    UnknownPortTensor {
        entry_name: String,
        tensor: TensorId,
    },
    IncompatibleExternalView {
        port_name: String,
        detail: String,
    },
    VerificationFailed {
        detail: String,
    },
}

impl std::fmt::Display for RegionComposeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RegionComposeError {}

// ---------------------------------------------------------------------------
// Buffer Elision Legality Checker
// ---------------------------------------------------------------------------

/// Evaluate in the declaring instance. Equal local scalar IDs in different
/// entries do not imply equal extents. No batch estimate is a shape fact.
fn instance_value(expr: &SymExpr, facts: &EntryValFacts) -> Option<u64> {
    eval_sym_with(expr, &|leaf| match leaf {
        SymExpr::Param(id) => facts.known_consts.get(id).copied().map(u64::from),
        _ => None,
    })
}

fn view_bytes(view: &PhysicalView, facts: &EntryValFacts) -> Option<u64> {
    let mut bytes = view.decoded_dtype.bytes() as u64;
    for extent in &view.extents {
        let n = instance_value(extent, facts)?;
        bytes = bytes.checked_mul(n)?;
    }
    Some(bytes)
}

/// Exact scratch storage in the instance's own scalar namespace.
pub fn entry_scratch_bytes(program: &Computation) -> Option<u64> {
    program.views.iter().try_fold(0u64, |bytes, declaration| {
        if let ViewDecl::Physical { role: TensorRole::Scratch, view, .. } = declaration {
            bytes.checked_add(view_bytes(view, &program.dim_facts)?)
        } else {
            Some(bytes)
        }
    })
}

/// Position-independent spelling of a standalone symbolic extent.
pub fn canonical_extent(expr: &SymExpr) -> SymExpr {
    canonicalize_sym_expr(expr, &mut HashMap::new(), &mut 0)
}

fn canonicalize_sym_expr(
    expr: &SymExpr,
    map: &mut HashMap<ValId, ValId>,
    next: &mut u32,
) -> SymExpr {
    match expr {
        SymExpr::Const(c) => SymExpr::Const(*c),
        SymExpr::Axis(a) => SymExpr::Axis(*a),
        SymExpr::Extent { tensor, axis } => SymExpr::Extent {
            tensor: *tensor,
            axis: *axis,
        },
        SymExpr::Param(v) => {
            let mapped = *map.entry(*v).or_insert_with(|| {
                let id = ValId(*next);
                *next += 1;
                id
            });
            SymExpr::Param(mapped)
        }
        SymExpr::Add(a, b) => SymExpr::Add(
            Box::new(canonicalize_sym_expr(a, map, next)),
            Box::new(canonicalize_sym_expr(b, map, next)),
        ),
        SymExpr::Sub(a, b) => SymExpr::Sub(
            Box::new(canonicalize_sym_expr(a, map, next)),
            Box::new(canonicalize_sym_expr(b, map, next)),
        ),
        SymExpr::Mul(a, b) => SymExpr::Mul(
            Box::new(canonicalize_sym_expr(a, map, next)),
            Box::new(canonicalize_sym_expr(b, map, next)),
        ),
        SymExpr::FloorDiv(a, b) => SymExpr::FloorDiv(
            Box::new(canonicalize_sym_expr(a, map, next)),
            Box::new(canonicalize_sym_expr(b, map, next)),
        ),
        SymExpr::CeilDiv(a, b) => SymExpr::CeilDiv(
            Box::new(canonicalize_sym_expr(a, map, next)),
            Box::new(canonicalize_sym_expr(b, map, next)),
        ),
        SymExpr::Max(a, b) => SymExpr::Max(
            Box::new(canonicalize_sym_expr(a, map, next)),
            Box::new(canonicalize_sym_expr(b, map, next)),
        ),
        SymExpr::Min(a, b) => SymExpr::Min(
            Box::new(canonicalize_sym_expr(a, map, next)),
            Box::new(canonicalize_sym_expr(b, map, next)),
        ),
    }
}

/// The addresses a logical wire exposes to both ends of a cut. Normalize
/// parameters across the whole view together so a pitch that refers to an
/// extent cannot be confused with an independent stride or offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireGeometry {
    pub extents: Vec<SymExpr>,
    strides: Vec<SymExpr>,
    byte_offset: SymExpr,
    granularity: seismic_lang::program::WriteGranularity,
    // A separate page table or free address parameter has no identity on
    // the value wire. It needs its own binding before direct reuse is legal.
    needs_binding: bool,
}

impl WireGeometry {
    pub fn from_view(view: &PhysicalView, granularity: seismic_lang::program::WriteGranularity) -> Self {
        let mut map = HashMap::new();
        let mut next = 0;
        let extents = view.extents.iter()
            .map(|e| canonicalize_sym_expr(e, &mut map, &mut next)).collect();
        let dimensions = next;
        let strides = view.strides.iter()
            .map(|s| canonicalize_sym_expr(s, &mut map, &mut next)).collect();
        let byte_offset = canonicalize_sym_expr(&view.byte_offset, &mut map, &mut next);
        Self {
            extents, strides, byte_offset, granularity,
            needs_binding: view.slab.is_some() || next != dimensions,
        }
    }

    /// A dense row supplied directly to the step planner.
    pub fn dense_row(cols: i64, dtype: DType) -> Self {
        Self {
            extents: vec![SymExpr::Const(1), SymExpr::Const(cols)],
            strides: vec![SymExpr::Const(cols), SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            granularity: seismic_lang::program::WriteGranularity {
                data_word_elems: 1,
                data_word_bytes: dtype.bytes(),
                scale_block_elems: None,
                scale_block_bytes: None,
                packed_axis: None,
            },
            needs_binding: false,
        }
    }

    pub(super) fn directly_matches(&self, other: &Self) -> bool {
        !self.needs_binding && self == other
    }
}

fn format_extents(extents: &[SymExpr]) -> Vec<String> {
    extents.iter().map(|e| format!("{e:?}")).collect()
}

fn has_cross_step_publish_on(block: &ComputationBlock, tensor: TensorId) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::Publish {
                tensors,
                publish_scope: PublishScope::CrossStep,
                ..
            } if tensors.contains(&tensor) => return true,
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => {
                if has_cross_step_publish_on(body, tensor) {
                    return true;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if has_cross_step_publish_on(then_block, tensor)
                    || has_cross_step_publish_on(else_block, tensor)
                {
                    return true;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if has_cross_step_publish_on(cond_block, tensor)
                    || has_cross_step_publish_on(body, tensor)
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
                if has_cross_step_publish_on(&ready_arm.body, tensor)
                    || has_cross_step_publish_on(&timed_out_arm.body, tensor)
                    || has_cross_step_publish_on(&cancelled_arm.body, tensor)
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
                if has_cross_step_publish_on(item_body, tensor)
                    || has_cross_step_publish_on(&ready_arm.body, tensor)
                    || has_cross_step_publish_on(&timed_out_arm.body, tensor)
                    || has_cross_step_publish_on(&cancelled_arm.body, tensor)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Evaluate the 3-part correct-by-construction buffer elision contract for one intermediate
/// directly against [`DeviceSpec`] hard limits.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_buffer_elision_for_device_spec(
    _value_id: RegionValueId,
    consumer_count: usize,
    escaped_external: bool,
    has_implicit_or_inverse_consumer: bool,
    has_external_state_effect: bool,
    cross_step_publish: bool,
    producer_view: &ViewDecl,
    consumer_view: Option<&ViewDecl>,
    producer_domain: &ParallelDomainSummary,
    consumer_domain: Option<&ParallelDomainSummary>,
    producer_facts: &EntryValFacts,
    consumer_facts: Option<&EntryValFacts>,
    accumulated_smem_bytes: Option<u64>,
    combined_regs_per_thread: u32,
    device: &DeviceSpec,
) -> Result<u64, BufferElisionRefusal> {
    // Condition (a): single-consumer (fan-out == 1, no external/escaped read,
    // no implicit/inverse consumer, no external state effect, no CrossStep publish).
    if escaped_external {
        return Err(BufferElisionRefusal::EscapedExternalRead);
    }
    if has_implicit_or_inverse_consumer {
        return Err(BufferElisionRefusal::ImplicitOrInverseConsumer);
    }
    if has_external_state_effect {
        return Err(BufferElisionRefusal::ExternalStateEffect);
    }
    if cross_step_publish {
        return Err(BufferElisionRefusal::CrossStepPublish);
    }
    if consumer_count == 0 {
        return Err(BufferElisionRefusal::NoInRegionConsumer);
    }
    if consumer_count != 1 {
        return Err(BufferElisionRefusal::MultiConsumerFanOut { consumer_count });
    }

    // Condition (b): exact matching dtype/repr & domain geometry (no hidden cast/reinterpret/reshape).
    let ViewDecl::Physical {
        view: p_view,
        layout: p_layout,
        granularity: p_gran,
        ..
    } = producer_view;
    let (c_view, c_layout, c_gran) = match consumer_view {
        Some(ViewDecl::Physical {
            view,
            layout,
            granularity,
            ..
        }) => (view, layout, granularity),
        None => return Err(BufferElisionRefusal::NonPhysicalView),
    };

    if p_view.decoded_dtype != c_view.decoded_dtype || p_view.repr != c_view.repr {
        return Err(BufferElisionRefusal::DtypeOrReprMismatch {
            producer_dtype: p_view.decoded_dtype,
            consumer_dtype: c_view.decoded_dtype,
            producer_repr: p_view.repr,
            consumer_repr: c_view.repr,
        });
    }
    if p_layout != c_layout
        || !WireGeometry::from_view(p_view, *p_gran).directly_matches(&WireGeometry::from_view(c_view, *c_gran))
    {
        return Err(BufferElisionRefusal::GeometryOrLayoutMismatch {
            producer_extents: format_extents(&p_view.extents),
            consumer_extents: format_extents(&c_view.extents),
        });
    }

    // Condition (c): compatible parallel domain & target SMEM/register budget.
    if let Some(c_dom) = consumer_domain {
        let rows_compatible = match (&producer_domain.row_extent, &c_dom.row_extent) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        if !rows_compatible || (!producer_domain.row_owned_cta && !c_dom.row_owned_cta) {
            return Err(BufferElisionRefusal::IncompatibleParallelDomain {
                producer_domain: producer_domain.clone(),
                consumer_domain: c_dom.clone(),
            });
        }
    }

    let limits = device.limits();
    let intermediate_bytes = view_bytes(p_view, producer_facts)
        .ok_or(BufferElisionRefusal::UnresolvedFootprint)?;
    let consumer_facts = consumer_facts.ok_or(BufferElisionRefusal::UnresolvedFootprint)?;
    // Equal element counts can hide a transposed or reshaped instance.
    fn coordinates(view: &PhysicalView) -> impl Iterator<Item = &SymExpr> {
        view.extents.iter().chain(&view.strides).chain(std::iter::once(&view.byte_offset))
    }
    for (p, c) in coordinates(p_view).zip(coordinates(c_view)) {
        let p = instance_value(p, producer_facts).ok_or(BufferElisionRefusal::UnresolvedFootprint)?;
        let c = instance_value(c, consumer_facts).ok_or(BufferElisionRefusal::UnresolvedFootprint)?;
        if p != c {
            return Err(BufferElisionRefusal::GeometryOrLayoutMismatch {
                producer_extents: format_extents(&p_view.extents),
                consumer_extents: format_extents(&c_view.extents),
            });
        }
    }
    let required_smem = accumulated_smem_bytes.and_then(|n| n.checked_add(intermediate_bytes))
        .ok_or(BufferElisionRefusal::UnresolvedFootprint)?;
    let smem_limit = limits
        .max_smem_bytes_per_cta
        .saturating_sub(limits.reserved_smem_bytes_per_cta) as u64;
    // Note: CPU targets may set `max_smem_bytes_per_cta == 0` (no GPU SMEM; use stack/L1 budget
    // only when explicitly non-zero, or fail closed if SMEM limit is exceeded on GPU targets).
    if smem_limit > 0 && required_smem > smem_limit {
        return Err(BufferElisionRefusal::SmemBudgetExceeded {
            required_bytes: required_smem,
            limit_bytes: smem_limit,
        });
    }
    if let Some(limits) = limits.residency.reported().filter(|r| {
        !crate::planner::RegisterSource::Projected.awaits_driver(device)
            && combined_regs_per_thread > r.max_regs_per_thread
    }) {
        return Err(BufferElisionRefusal::RegisterBudgetExceeded {
            required_regs: combined_regs_per_thread,
            limit_regs: limits.max_regs_per_thread,
        });
    }

    Ok(intermediate_bytes)
}

// ---------------------------------------------------------------------------
// Multi-Entry Region Composer
// ---------------------------------------------------------------------------

/// Compose `1..=N` adjacent entries into a single canonical [`Computation`] region
/// directly against [`DeviceSpec`] hard limits.
///
/// Guarantees:
/// - Canonical local instance numbering `0..N` (position-independent cache keys).
/// - Strict disjoint alpha-renaming across instances (repeated entries never alias).
/// - Correct-by-construction buffer elision (unsafe intermediates remain materialized).
/// - Output `Computation` passes `verify_computation`.
pub fn compose_region_for_device_spec(
    entries: &[RegionEntryInput],
    regime: RegionDispatchRegime,
    device: &DeviceSpec,
) -> Result<ComposedRegion, RegionComposeError> {
    if entries.is_empty() {
        return Err(RegionComposeError::EmptyRegion);
    }

    // 1. Index producers and consumers for every `RegionValueId`.
    struct WireInfo<'a> {
        producer: Option<(usize, TensorId, String, &'a ViewDecl)>,
        consumers: Vec<(usize, TensorId, String, &'a ViewDecl)>,
        escaped_external: bool,
        has_implicit_or_inverse_consumer: bool,
        has_external_state_effect: bool,
        cross_step_publish: bool,
    }

    let mut wires: BTreeMap<RegionValueId, WireInfo<'_>> = BTreeMap::new();
    for (entry_idx, entry) in entries.iter().enumerate() {
        let view_by_id: HashMap<TensorId, &ViewDecl> = entry
            .program
            .views
            .iter()
            .map(|v| (view_decl_id(v), v))
            .collect();
        for binding in &entry.port_bindings {
            let Some(&vdecl) = view_by_id.get(&binding.local_tensor) else {
                return Err(RegionComposeError::UnknownPortTensor {
                    entry_name: entry.entry_name.clone(),
                    tensor: binding.local_tensor,
                });
            };
            if let RegionPortTarget::Intermediate {
                value_id,
                is_producer,
                escaped_external,
                has_implicit_or_inverse_consumer,
                has_external_state_effect,
            } = binding.target
            {
                let info = wires.entry(value_id).or_insert_with(|| WireInfo {
                    producer: None,
                    consumers: Vec::new(),
                    escaped_external: false,
                    has_implicit_or_inverse_consumer: false,
                    has_external_state_effect: false,
                    cross_step_publish: false,
                });
                info.escaped_external |= escaped_external;
                info.has_implicit_or_inverse_consumer |= has_implicit_or_inverse_consumer;
                info.has_external_state_effect |= has_external_state_effect;
                if is_producer {
                    if info.producer.is_some() {
                        return Err(RegionComposeError::DuplicateProducer { value_id });
                    }
                    info.cross_step_publish |=
                        has_cross_step_publish_on(&entry.program.body, binding.local_tensor);
                    info.producer = Some((
                        entry_idx,
                        binding.local_tensor,
                        binding.port_name.clone(),
                        vdecl,
                    ));
                } else {
                    info.consumers.push((
                        entry_idx,
                        binding.local_tensor,
                        binding.port_name.clone(),
                        vdecl,
                    ));
                }
            }
        }
    }

    // Validate causal producer-before-consumer ordering for every wire.
    for (&value_id, info) in &wires {
        let Some((prod_idx, _, _, _)) = &info.producer else {
            let consumer_entry = info
                .consumers
                .first()
                .map(|(i, _, _, _)| entries[*i].entry_name.clone())
                .unwrap_or_default();
            return Err(RegionComposeError::MissingProducer {
                value_id,
                consumer_entry,
            });
        };
        for (cons_idx, _, _, _) in &info.consumers {
            if prod_idx >= cons_idx {
                return Err(RegionComposeError::ProducerAfterConsumer {
                    value_id,
                    producer_idx: *prod_idx,
                    consumer_idx: *cons_idx,
                });
            }
        }
    }

    // 2. Allocate canonical IDs across the composed region (`0..N`).
    let mut alloc = CanonicalIdAllocator::default();
    let root_scope = alloc.fresh_scope();
    let root_domain = alloc.fresh_domain();

    let mut composed_params: Vec<RegionParam> = Vec::new();
    let mut composed_views: Vec<ViewDecl> = Vec::new();
    let mut composed_rings: Vec<(RingId, RingDecl)> = Vec::new();
    let mut composed_lease_params = Vec::new();
    let mut composed_lease_returns = Vec::new();
    let mut composed_stmts: Vec<(StmtId, Statement)> = Vec::new();
    let mut composed_local_scratches: Vec<TensorId> = Vec::new();
    let mut composed_use_edges: Vec<UseEdge> = Vec::new();
    let mut extent_bounds = Vec::new();
    let mut composed_work_domains: Vec<WorkDomainRecord> = vec![WorkDomainRecord {
        id: root_domain,
        kind: seismic_loop_ir::WorkDomainKind::StraightLine,
        has_observable_side_effect: false,
        status: seismic_loop_ir::WorkDomainStatus::Unassigned,
    }];

    // Track boundary slots in a disjoint typed namespace (`RegionSlotKey::External`
    // vs `RegionSlotKey::RegionIo`) so explicit external names (including
    // `"__region_io_0"`) can never coalesce with internal region I/O wires.
    let mut slot_tensors: BTreeMap<RegionSlotKey, TensorId> = BTreeMap::new();
    let mut slot_storages: BTreeMap<RegionSlotKey, StorageId> = BTreeMap::new();
    let mut external_port_order: Vec<(String, bool)> = Vec::new();
    let mut external_mutability: BTreeMap<String, bool> = BTreeMap::new();

    // Track intermediate wire -> (composed TensorId, composed StorageId, elided).
    let mut intermediate_tensors: BTreeMap<RegionValueId, TensorId> = BTreeMap::new();
    let mut intermediate_storages: BTreeMap<RegionValueId, StorageId> = BTreeMap::new();
    let mut elision_decisions: Vec<BufferElisionDecision> = Vec::new();

    // Scratch and wire storage use the same size proof at the elision
    // boundary. Unknown scratch keeps the wire materialized.
    let base_smem = entries.iter().try_fold(0u64, |total, e| {
        let scratch = entry_scratch_bytes(&e.program)?;
        total.checked_add(e.resource_estimate.smem_bytes.max(scratch))
    });
    let peak_regs: u32 = entries
        .iter()
        .map(|e| e.resource_estimate.regs_per_thread)
        .fold(0u32, u32::saturating_add);
    let mut accumulated_smem = base_smem;

    // Decide elision for each intermediate wire BEFORE emitting views/params.
    let mut wire_elided: HashMap<RegionValueId, bool> = HashMap::new();
    for (&value_id, info) in &wires {
        let (prod_idx, _, _, prod_view) = info.producer.as_ref().unwrap();
        let cons_view = info.consumers.first().map(|(_, _, _, v)| *v);
        let cons_dom = info
            .consumers
            .first()
            .map(|(idx, _, _, _)| &entries[*idx].parallel_domain);

        let tid = alloc.fresh_tensor();
        let sid = alloc.fresh_storage();
        intermediate_tensors.insert(value_id, tid);
        intermediate_storages.insert(value_id, sid);
        if info.escaped_external {
            slot_tensors.insert(RegionSlotKey::RegionIo(value_id), tid);
            slot_storages.insert(RegionSlotKey::RegionIo(value_id), sid);
        }

        match evaluate_buffer_elision_for_device_spec(
            value_id,
            info.consumers.len(),
            info.escaped_external,
            info.has_implicit_or_inverse_consumer,
            info.has_external_state_effect,
            info.cross_step_publish,
            prod_view,
            cons_view,
            &entries[*prod_idx].parallel_domain,
            cons_dom,
            &entries[*prod_idx].program.dim_facts,
            info.consumers.first().map(|(idx, _, _, _)| &entries[*idx].program.dim_facts),
            accumulated_smem,
            peak_regs,
            device,
        ) {
            Ok(saved_bytes) => {
                accumulated_smem = accumulated_smem.and_then(|n| n.checked_add(saved_bytes));
                wire_elided.insert(value_id, true);
                elision_decisions.push(BufferElisionDecision::Elided {
                    value_id,
                    scratch_tensor: tid,
                    saved_bytes,
                });
            }
            Err(reason) => {
                wire_elided.insert(value_id, false);
                elision_decisions.push(BufferElisionDecision::Materialized {
                    value_id,
                    tensor: tid,
                    reason,
                });
            }
        }
    }

    // 3. Alpha-rename and compose each entry in canonical order `0..N`.
    let mut instances: Vec<ComposedEntryInstance> = Vec::with_capacity(entries.len());
    let mut stmt_origin_map: HashMap<StmtId, SourceOrigin> = HashMap::new();
    let mut canonical_entry_keys: Vec<CanonicalEntryKey> = Vec::with_capacity(entries.len());
    let mut emitted_views: HashSet<TensorId> = HashSet::new();
    let mut emitted_tensor_params: HashSet<TensorId> = HashSet::new();
    let mut val_equiv = ValEquiv::default();
    let mut proof_obligations: Vec<ProofObligation> = Vec::new();
    let mut exact_floors = ExactFloorSet {
        whole_entry: entries.iter().all(|e| e.program.exact_floors.whole_entry),
        exact_targets: Vec::new(),
    };
    let precision = PrecisionContract::compose(entries.iter().map(|e| &e.program.precision));
    let mut provenance = DeclaredProvenance::default();

    for (idx, entry) in entries.iter().enumerate() {
        let local_idx = idx as u32;
        let entry_instance_id = EntryInstanceId(idx as u64);
        let scope = |t: Option<&ObservableTarget>| ObservableTarget::scoped(entry_instance_id.0, t);
        let floors = &entry.program.exact_floors;
        if floors.whole_entry {
            exact_floors.exact_targets.push(scope(None));
        }
        exact_floors.exact_targets.extend(floors.exact_targets.iter().map(|t| scope(Some(t))));
        let local = &entry.program.provenance;
        for group in &local.aliased_groups {
            provenance.add_alias_group(group.iter().map(|t| scope(Some(t))).collect());
        }
        for (target, &noise) in &local.weight_noise_by_target {
            provenance.set_weight_noise(scope(Some(target)), noise);
        }

        let mut remap = InstanceRemapper::new(&mut alloc, entry_instance_id, floors.whole_entry);

        // Pre-bind every explicit port binding so external ports with identical names
        // share one TensorId/StorageId, distinct external names get strictly distinct
        // TensorId/StorageId (Astra me69ua repeated-entry rebinding), and intermediate
        // wires unify producer output with consumer input.
        let port_by_local_tensor: HashMap<TensorId, &EntryPortBinding> = entry
            .port_bindings
            .iter()
            .map(|b| (b.local_tensor, b))
            .collect();

        for binding in &entry.port_bindings {
            match &binding.target {
                RegionPortTarget::External { name, is_mut } => {
                    let key = RegionSlotKey::External(name.clone());
                    let (tid, sid) = if let Some(&existing_tid) = slot_tensors.get(&key) {
                        let existing_sid = slot_storages[&key];
                        if *is_mut {
                            external_mutability.insert(name.clone(), true);
                        }
                        (existing_tid, existing_sid)
                    } else {
                        let tid = remap.alloc.fresh_tensor();
                        let sid = remap.alloc.fresh_storage();
                        slot_tensors.insert(key.clone(), tid);
                        slot_storages.insert(key, sid);
                        external_mutability.insert(name.clone(), *is_mut);
                        external_port_order.push((name.clone(), *is_mut));
                        (tid, sid)
                    };
                    remap.tensors.insert(binding.local_tensor, tid);
                    if let Some(ViewDecl::Physical { view, .. }) = entry
                        .program
                        .views
                        .iter()
                        .find(|v| view_decl_id(v) == binding.local_tensor)
                    {
                        remap.storages.insert(view.storage, sid);
                    }
                }
                RegionPortTarget::Intermediate { value_id, .. } => {
                    let tid = intermediate_tensors[value_id];
                    let sid = intermediate_storages[value_id];
                    remap.tensors.insert(binding.local_tensor, tid);
                    if let Some(ViewDecl::Physical { view, .. }) = entry
                        .program
                        .views
                        .iter()
                        .find(|v| view_decl_id(v) == binding.local_tensor)
                    {
                        remap.storages.insert(view.storage, sid);
                    }
                }
            }
        }

        // Pre-allocate fresh IDs for all non-port local views, rings, work domains, and params.
        for v in &entry.program.views {
            let old_tid = view_decl_id(v);
            remap.map_tensor(old_tid);
            if let ViewDecl::Physical { view, .. } = v {
                remap.map_storage(view.storage);
            }
        }
        for (old_rid, _) in &entry.program.rings {
            remap.map_ring(*old_rid);
        }
        for wd in &entry.program.work_domains {
            remap.map_domain(wd.id);
        }
        for &(old_lid, _, _) in &entry.program.lease_params {
            remap.map_lease(old_lid);
        }

        // Emit remapped `params`.
        for param in &entry.program.params {
            match param {
                RegionParam::Scalar(old_val, dt) => {
                    let new_val = remap.map_val(*old_val);
                    composed_params.push(RegionParam::Scalar(new_val, *dt));
                }
                RegionParam::Tensor(old_tid) => {
                    let new_tid = remap.map_tensor(*old_tid);
                    let is_internal_wire = port_by_local_tensor.get(old_tid).is_some_and(|b| {
                        matches!(
                            b.target,
                            RegionPortTarget::Intermediate { value_id, .. }
                                if wire_elided.get(&value_id).copied().unwrap_or(false)
                                    || !wires.get(&value_id).is_some_and(|w| w.escaped_external)
                        )
                    });
                    if !is_internal_wire && emitted_tensor_params.insert(new_tid) {
                        composed_params.push(RegionParam::Tensor(new_tid));
                    }
                }
            }
        }

        // Emit remapped `views` and build canonical view signatures for cache key.
        let mut canonical_ports = Vec::new();
        for v in &entry.program.views {
            let old_tid = view_decl_id(v);
            let new_tid = remap.map_tensor(old_tid);
            let binding = port_by_local_tensor.get(&old_tid).copied();
            if let Some(b) = binding {
                if let ViewDecl::Physical {
                    view,
                    layout,
                    granularity,
                    ..
                } = v
                {
                    let is_mut = match &b.target {
                        RegionPortTarget::External { is_mut, .. } => *is_mut,
                        RegionPortTarget::Intermediate { is_producer, .. } => *is_producer,
                    };
                    canonical_ports.push(CanonicalViewSig {
                        port_name: b.port_name.clone(),
                        view: view.clone(),
                        layout: layout.clone(),
                        granularity: *granularity,
                        is_mut,
                    });
                }
            }

            if emitted_views.insert(new_tid) {
                let mut remapped_view = remap.remap_view_decl(v);
                if let ViewDecl::Physical { view, layout, .. } = &remapped_view {
                    let fact = ValEquiv::derive_layout_fact(view, layout);
                    val_equiv.record_layout_fact(new_tid, fact);
                }
                if let Some(b) = binding {
                    match &b.target {
                        RegionPortTarget::Intermediate { value_id, .. } => {
                            let is_elided = wire_elided.get(value_id).copied().unwrap_or(false);
                            let escaped_external =
                                wires.get(value_id).is_some_and(|w| w.escaped_external);
                            if let ViewDecl::Physical {
                                role, view, ..
                            } = &mut remapped_view
                            {
                                if is_elided || !escaped_external {
                                    *role = TensorRole::Scratch;
                                    view.access = StorageAccess::DeviceReadWrite;
                                    composed_local_scratches.push(new_tid);
                                } else {
                                    *role = TensorRole::InOut;
                                    view.access = StorageAccess::DeviceReadWrite;
                                }
                            }
                        }
                        RegionPortTarget::External { is_mut: true, .. } => {
                            if let ViewDecl::Physical { view, .. } = &mut remapped_view {
                                view.access = StorageAccess::DeviceReadWrite;
                            }
                        }
                        RegionPortTarget::External { is_mut: false, .. } => {}
                    }
                }
                composed_views.push(remapped_view);
            } else {
                // Unify symbolic extent parameters across entries bound to the same
                // composed tensor (shared external port or intermediate wire), emitting
                // explicit `ProofObligation::DimEqual` constraints whenever two distinct
                // symbolic dimensions are equated (Astra m8jfs8: equality via a wired
                // view is a constraint to validate, never silently assumed).
                let remapped_dup = remap.remap_view_decl(v);
                if let (
                    Some(ViewDecl::Physical {
                        view: existing_view,
                        ..
                    }),
                    ViewDecl::Physical {
                        view: dup_view,
                        layout: dup_layout,
                        ..
                    },
                ) = (
                    composed_views.iter().find(|vd| view_decl_id(vd) == new_tid),
                    &remapped_dup,
                ) {
                    let port_label = binding
                        .map(|b| b.port_name.as_str())
                        .unwrap_or("wired_view");
                    if existing_view.extents.len() == dup_view.extents.len() {
                        for (axis_idx, (e1, e2)) in
                            existing_view.extents.iter().zip(dup_view.extents.iter()).enumerate()
                        {
                            let origin = format!(
                                "wired_view:{}:entry{}:{port_label}:axis{axis_idx}",
                                entry.entry_name, local_idx
                            );
                            val_equiv.unify_sym_wired(origin, e1, e2, &mut proof_obligations);
                        }
                    }
                    let dup_fact = ValEquiv::derive_layout_fact(dup_view, dup_layout);
                    val_equiv.meet_layout_fact(new_tid, dup_fact);
                }
                if let Some(b) = binding {
                    // If an external view was first seen read-only and later mutated, upgrade access.
                    if matches!(b.target, RegionPortTarget::External { is_mut: true, .. }) {
                        if let Some(ViewDecl::Physical { view, role, .. }) = composed_views
                            .iter_mut()
                            .find(|vd| view_decl_id(vd) == new_tid)
                        {
                            view.access = StorageAccess::DeviceReadWrite;
                            if *role == TensorRole::Input {
                                *role = TensorRole::InOut;
                            }
                        }
                    }
                }
            }
        }

        // Declared outputs include internal wires and return leaves of nested
        // regions. Neither a physical slot nor a view role names a schema leaf.
        for &tensor in &local.lexical_exact_tensors {
            provenance.lexical_exact_tensors.insert(remap.map_tensor(TensorId(tensor)).0);
        }
        for (&tensor, targets) in &local.tensor_writes {
            let mapped = remap.map_tensor(TensorId(tensor));
            for target in targets {
                provenance.record_tensor_write(mapped.0, scope(Some(target)));
            }
        }
        for (target, values) in &local.scalar_results {
            let mapped = values.iter().map(|&v| remap.map_val(ValId(v)).0).collect();
            provenance.scalar_results.insert(scope(Some(target)), mapped);
        }
        Computation::record_result_observables(
            &remap.remap_region_value(&entry.program.result),
            Some(entry_instance_id),
            &mut provenance,
        );

        // Emit remapped rings, leases, and work domains.
        for (old_rid, rdecl) in &entry.program.rings {
            let new_rid = remap.map_ring(*old_rid);
            composed_rings.push((new_rid, remap.remap_ring_decl(rdecl)));
        }
        for &(old_lid, old_rid, state) in &entry.program.lease_params {
            composed_lease_params.push((remap.map_lease(old_lid), remap.map_ring(old_rid), state));
        }
        for &old_lid in &entry.program.lease_returns {
            composed_lease_returns.push(remap.map_lease(old_lid));
        }
        for wd in &entry.program.work_domains {
            let mut wd_new = wd.clone();
            wd_new.id = remap.map_domain(wd.id);
            composed_work_domains.push(wd_new);
        }

        // Remap body statements into the composed root block.
        for (expr, cap) in &entry.program.extent_bounds {
            extent_bounds.push((remap.remap_sym(expr), *cap));
        }
        let remapped_body = remap.remap_block(&entry.program.body, Some(root_scope));
        for &s in &remapped_body.local_scratches {
            if !composed_local_scratches.contains(&s) {
                composed_local_scratches.push(s);
            }
        }
        for (new_sid, stmt) in remapped_body.stmts {
            // Strip intermediate `Return` statements from non-final entries; a composed
            // region executes all entries in order and yields a unit/final result.
            if matches!(stmt, Statement::Return { .. }) {
                continue;
            }
            composed_stmts.push((new_sid, stmt));
        }
        for edge in &entry.program.use_edges {
            if let (Some(&new_consumer), Some(&new_val)) = (
                remap.stmts.get(&edge.consumer),
                remap.vals.get(&edge.val),
            ) {
                composed_use_edges.push(UseEdge {
                    consumer: new_consumer,
                    operand_idx: edge.operand_idx,
                    val: new_val,
                    rounded_repr: edge.rounded_repr,
                    exact_required: edge.exact_required,
                });
            }
        }

        // Record per-instance `ValId` remapping (constant folding from `Let`/`DivRem`
        // runs right after `merge_entry_facts_checked` below so entry `known_dims`
        // and wired dimension equalities are already visible in `val_equiv`).
        for (&orig_val, &new_val) in &remap.vals {
            val_equiv.register_entry_val(entry_instance_id, orig_val, new_val);
        }

        // Record injective `composed StmtId -> SourceOrigin(EntryInstanceId(local_idx), orig_sid)`.
        for (&orig_sid, &new_sid) in &remap.stmts {
            stmt_origin_map.insert(
                new_sid,
                SourceOrigin {
                    entry_instance: entry_instance_id,
                    stmt_id: orig_sid,
                },
            );
        }

        let mut body_hasher = Fnv64Hasher::new();
        entry.program.source_hash.hash(&mut body_hasher);
        entry.program.dim_facts.hash(&mut body_hasher);
        format!("{:?}", entry.program.body).hash(&mut body_hasher);
        entry.program.precision.hash(&mut body_hasher);
        entry.program.provenance.hash(&mut body_hasher);
        format!("{:?}", entry.program.exact_floors).hash(&mut body_hasher);
        let source_body_digest = body_hasher.finish();

        canonical_entry_keys.push(CanonicalEntryKey {
            local_instance: local_idx,
            entry_name: entry.entry_name.clone(),
            bindings_signature: entry.bindings_signature.clone(),
            source_body_digest,
            ports: canonical_ports,
        });

        instances.push(ComposedEntryInstance {
            local_idx,
            entry_instance_id,
            entry_name: entry.entry_name.clone(),
            bindings_signature: entry.bindings_signature.clone(),
            tensor_remap: remap.tensors,
            stmt_remap: remap.stmts,
            val_remap: remap.vals,
            ring_remap: remap.rings,
            lease_remap: remap.leases,
        });
    }

    // Storage aliases and transitive scope floors resolve once, after all
    // canonical tensor IDs are known, in Computation::resolve_observables.
    exact_floors.exact_targets.sort();
    exact_floors.exact_targets.dedup();

    // 3a0. Checked merge of per-entry-instance `known_dims` (including explicit `0`)
    //      and `where` divisibility witnesses after all entry `ValId` remaps and
    //      wired-view unifications have been recorded. Any contradictory wired facts
    //      (e.g. `H=64` vs `H=96`, `H=33` with `H % 32 == 0`, or empty bound interval)
    //      are rejected cleanly before scheduling/scoring, and every known dim constant
    //      emits an exact `ProofObligation::DimEqual` against its pre-union ABI witness.
    let mut dim_facts = EntryValFacts::default();
    for (entry, instance) in entries.iter().zip(&instances) {
        let facts = &entry.program.dim_facts;
        val_equiv
            .merge_entry_facts_checked(instance.entry_instance_id, facts, &mut proof_obligations)
            .map_err(|detail| RegionComposeError::VerificationFailed { detail })?;
        // Keep each ABI witness distinct even when a wire unifies its uses.
        // Only immutable external ports carry a dispatch certificate. An
        // internal wire or a value replaced by another entry cannot inherit it.
        for port in &entry.port_bindings {
            if let RegionPortTarget::External { name, .. } = &port.target {
                if external_mutability[name] { continue; }
                if let Some(&count) = facts.present_indices.get(&port.local_tensor) {
                    let id = instance.tensor_remap[&port.local_tensor];
                    if dim_facts.present_indices.insert(id, count).is_some_and(|old| old != count) {
                        return Err(RegionComposeError::VerificationFailed {
                            detail: format!("incompatible optional index counts for {name}"),
                        });
                    }
                }
                if facts.disjoint_segments.contains(&port.local_tensor) {
                    dim_facts.disjoint_segments.insert(instance.tensor_remap[&port.local_tensor]);
                }
                if facts.unique_indices.contains(&port.local_tensor) {
                    dim_facts.unique_indices.insert(instance.tensor_remap[&port.local_tensor]);
                }
            }
        }
        dim_facts.known_consts.extend(
            facts.known_consts.iter().map(|(v, &n)| (instance.val_remap[v], n)),
        );
        dim_facts.divisibility.extend(
            facts.divisibility.iter().map(|&(v, n)| (instance.val_remap[&v], n)),
        );
    }
    // Fold pure integer `Let`/`DivRem` bindings against merged `known_dims` and wired
    // constants, strictly scoped per entry instance so local facts never leak.
    for (entry, instance) in entries.iter().zip(&instances) {
        record_block_const_facts(
            &entry.program.body,
            instance.entry_instance_id,
            &instance.val_remap,
            &mut val_equiv,
        );
    }
    val_equiv
        .check_consistency()
        .map_err(|detail| RegionComposeError::VerificationFailed { detail })?;

    // 3a. Record separately proven `no_alias` facts for exclusively-scratch storages
    //     against all other distinct storages in the composed region.
    //     External storages — and any storage shared between scratch and non-scratch
    //     views — are NEVER assumed non-aliasing without separate proof.
    val_equiv.record_exclusive_scratch_no_alias(&composed_views);

    // 3b. Rewrite unified symbolic dimension `ValId`s in `composed_stmts` and
    //     `composed_views` to their canonical `val_equiv` representative so downstream
    //     schedulers (`driver/launch.rs`) prove extent equality across horizontally
    //     composed siblings (e.g. `Q/K/V`, `gate/up`, `down/inject`) while preserving
    //     `composed_params` in exact lockstep order for `RegionDispatchManifest`.
    canonicalize_val_equiv_in_region(&mut composed_stmts, &mut composed_views, &val_equiv);

    // 3c. Unroll static small `reduce(Sum) for s in 0..S { contract for k in 0..LR }`
    //     (S <= 8, e.g. Qwen4 `stream_mix_up`) so inner contractions are exposed directly
    //     inside the enclosing `ParFor` while preserving exact per-stream `inverse[row, s]`,
    //     narrowing casts, and left-to-right summation order.
    let _unrolled_reduces = unroll_small_reduce_over_contract_stmts(
        &mut composed_stmts,
        &composed_views,
        &mut alloc,
        8,
        Some(&mut stmt_origin_map),
    );

    // 4. General horizontal & vertical region-fusion passes (horizontal-before-vertical):
    //    4a. Absorb standalone single-`ParFor` contraction epilogues (including proven
    //        in-bounds constant-base column slices such as `gated_delta_project`'s
    //        `out[row, base + col] = A(sum)`), exposing direct terminal stores for
    //        horizontal segmented MRW fusion and eliminating redundant post-proj maps.
    //    4b. Eliminate pure scratch initializations that are unconditionally overwritten
    //        before any read, and normalize proven unit `0..1` axes on non-Contract
    //        pointwise `ParFor`s so `(0..1, 0..N)` and `(0..N)` share canonical domains.
    //    4c. Fuse `ParFor` loops (including hazard-free coalescing across independent
    //        statements and horizontal sibling contractions + shared pointwise epilogues
    //        like `dense_expand`'s `gate + up + SiLU(gate)*up`).
    //    4d. Vertical prologue fusion (strictly after horizontal fusion so multi-consumer
    //        norms collapse to single-consumer first): fold uniform scalar-scale prologues
    //        into contraction epilogues and fuse SMEM-resident row-local prologues (RMSNorm /
    //        per-column scale) under a shared outer `ParFor(row)`.
    //    4e. Coalesce and partition independent same-domain pointwise `ParFor`s so
    //        downstream launch coupling merges them into minimal launches.
    let elided_tensor_set: HashSet<TensorId> = elision_decisions
        .iter()
        .filter_map(|d| match d {
            BufferElisionDecision::Elided { scratch_tensor, .. } => Some(*scratch_tensor),
            BufferElisionDecision::Materialized { .. } => None,
        })
        .collect();
    absorb_standalone_contract_epilogues(
        &mut composed_stmts,
        &composed_views,
        &val_equiv,
        &mut alloc,
        &mut composed_work_domains,
    );
    eliminate_dead_scratch_init_par_fors(
        &mut composed_stmts,
        &composed_local_scratches,
        &composed_views,
        &val_equiv,
    );
    normalize_unit_par_for_axes(&mut composed_stmts, &composed_views, &val_equiv);
    fuse_elided_par_for_pairs(
        &mut composed_stmts,
        &elided_tensor_set,
        &mut composed_local_scratches,
        &mut composed_views,
        &mut composed_work_domains,
        &val_equiv,
        &mut alloc,
        &mut provenance,
    );
    absorb_standalone_contract_epilogues(
        &mut composed_stmts,
        &composed_views,
        &val_equiv,
        &mut alloc,
        &mut composed_work_domains,
    );
    let pre_scale_absorb_snapshot = (
        composed_stmts.clone(),
        composed_local_scratches.clone(),
        composed_views.clone(),
        composed_work_domains.clone(),
        provenance.clone(),
        stmt_origin_map.clone(),
    );
    let scale_absorb_outcome = absorb_uniform_scale_prologues(
        &mut composed_stmts,
        &mut composed_local_scratches,
        &mut composed_views,
        &mut composed_work_domains,
        &val_equiv,
        &mut alloc,
        &mut provenance,
        &precision,
        &exact_floors,
    );
    let vertical_ctx = VerticalFusionContext {
        entries,
        params: &composed_params,
        local_scratches: &composed_local_scratches,
        views: &composed_views,
        rings: &composed_rings,
        lease_params: &composed_lease_params,
        lease_returns: &composed_lease_returns,
        dim_facts: &dim_facts,
        extent_bounds: &extent_bounds,
        precision: &precision,
        exact_floors: &exact_floors,
        provenance: &provenance,
        root_scope,
        root_domain,
        val_equiv: &val_equiv,
        device,
        regime,
    };
    let vertical_result = fuse_row_local_prologues_into_contracts(
        &mut composed_stmts,
        &mut composed_work_domains,
        &mut alloc,
        &mut stmt_origin_map,
        &vertical_ctx,
    );
    coalesce_and_partition_independent_pointwise_par_fors(
        &mut composed_stmts,
        &composed_views,
        &mut composed_work_domains,
        &val_equiv,
        &mut alloc,
        &mut stmt_origin_map,
    );
    let mut alt_use_edges_base = composed_use_edges.clone();
    prune_dead_use_edges(&composed_params, &composed_stmts, &mut composed_use_edges);

    // 5. Build canonical wiring edges (`producer_local_idx -> consumer_local_idx`).
    let mut canonical_edges: Vec<CanonicalWiringEdge> = Vec::new();
    for (&value_id, info) in &wires {
        let (prod_idx, _, prod_port, _) = info.producer.as_ref().unwrap();
        let elided = wire_elided.get(&value_id).copied().unwrap_or(false);
        for (cons_idx, _, cons_port, _) in &info.consumers {
            canonical_edges.push(CanonicalWiringEdge {
                producer_local_idx: *prod_idx as u32,
                producer_port: prod_port.clone(),
                consumer_local_idx: *cons_idx as u32,
                consumer_port: cons_port.clone(),
                elided,
            });
        }
    }
    canonical_edges.sort_by(|a, b| {
        (
            a.producer_local_idx,
            &a.producer_port,
            a.consumer_local_idx,
            &a.consumer_port,
        )
            .cmp(&(
                b.producer_local_idx,
                &b.producer_port,
                b.consumer_local_idx,
                &b.consumer_port,
            ))
    });

    // Update external port order mutability flags and build canonical slot incidence
    // mapping every `(local_idx, port_name)` -> canonical external slot index `0..K`.
    let canonical_external_order: Vec<(String, bool)> = external_port_order
        .into_iter()
        .map(|(name, _)| {
            let is_mut = external_mutability.get(&name).copied().unwrap_or(false);
            (name, is_mut)
        })
        .collect();
    let external_slot_by_name: HashMap<&str, usize> = canonical_external_order
        .iter()
        .enumerate()
        .map(|(idx, (name, _))| (name.as_str(), idx))
        .collect();
    let mut external_slot_incidence: Vec<CanonicalExternalIncidence> = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        let local_idx = idx as u32;
        for b in &entry.port_bindings {
            if let RegionPortTarget::External { name, is_mut } = &b.target {
                if let Some(&slot_idx) = external_slot_by_name.get(name.as_str()) {
                    external_slot_incidence.push(CanonicalExternalIncidence {
                        local_instance: local_idx,
                        port_name: b.port_name.clone(),
                        external_slot_idx: slot_idx,
                        is_mut: *is_mut,
                    });
                }
            }
        }
    }
    external_slot_incidence.sort_by(|a, b| {
        (a.local_instance, &a.port_name, a.external_slot_idx)
            .cmp(&(b.local_instance, &b.port_name, b.external_slot_idx))
    });

    let mut target_hasher = Fnv64Hasher::new();
    device.legality_digest_bytes().hash(&mut target_hasher);
    let target_fingerprint = target_hasher.finish();

    let mut primary_decisions = vertical_result.primary_decisions;
    if scale_absorb_outcome.has_non_bit_identical_absorption {
        primary_decisions.push(VerticalFusionDecisionKey {
            producer_origin: None,
            consumer_origin: None,
            site_index: u32::MAX,
            fused: true,
        });
    }
    let cache_key = ComposedRegionCacheKey {
        entries: canonical_entry_keys,
        edges: canonical_edges,
        external_port_order: canonical_external_order,
        external_slot_incidence,
        precision_key: format!("{precision:?}"),
        exact_floors_key: format!("{exact_floors:?}"),
        regime,
        target_name: format!("{:?}", device.dialect_floor()),
        target_fingerprint,
        vertical_fusion_decisions: primary_decisions,
    };

    let mut program = Computation {
        dim_facts,
        extent_bounds,
        source_hash: cache_key.structural_hash(),
        params: composed_params,
        views: composed_views,
        rings: composed_rings,
        lease_params: composed_lease_params,
        lease_returns: composed_lease_returns,
        body: ComputationBlock {
            scope: root_scope,
            domain: root_domain,
            params: Vec::new(),
            stmts: composed_stmts,
            yields: Vec::new(),
            local_scratches: composed_local_scratches,
        },
        result: RegionValue::Tuple(Vec::new()),
        use_edges: composed_use_edges,
        precision,
        exact_floors,
        provenance,
        work_domains: composed_work_domains,
    };

    // Carry lexical exactness through alpha-renaming and unrolling. The
    // composed statement ID, not a colliding entry-local ID, owns the floor.
    for (&stmt, origin) in &stmt_origin_map {
        let source = &entries[origin.entry_instance.0 as usize].program;
        if source.exact_floors.whole_entry
            || source.provenance.lexical_exact.contains(&origin.stmt_id.0)
        {
            program.provenance.lexical_exact.insert(stmt.0);
        }
    }
    // Internal wires can make an earlier producer feed additional outputs.
    program.resolve_observables();

    // Fail-closed structural verification of the composed Computation.
    seismic_loop_ir::compute::verify::verify_computation(&program).map_err(|errs| {
        RegionComposeError::VerificationFailed {
            detail: format!("composed Computation failed verify_computation: {errs:?}"),
        }
    })?;

    let external_tensors: BTreeMap<String, TensorId> = slot_tensors
        .into_iter()
        .filter_map(|(key, tid)| match key {
            RegionSlotKey::External(name) => Some((name, tid)),
            RegionSlotKey::RegionIo(_) => None,
        })
        .collect();

    let alt_count = vertical_result.alternative_snapshots.len();
    let mut alternative_realizations = Vec::with_capacity(alt_count);
    for (alt_idx, mut snap) in vertical_result.alternative_snapshots.into_iter().enumerate() {
        coalesce_and_partition_independent_pointwise_par_fors(
            &mut snap.stmts,
            &program.views,
            &mut snap.work_domains,
            &val_equiv,
            &mut snap.alloc,
            &mut snap.stmt_origin_map,
        );
        let mut alt_edges = take_or_clone_alt_use_edges(
            &mut alt_use_edges_base,
            alt_idx,
            alt_count,
            scale_absorb_outcome.has_non_bit_identical_absorption,
        );
        prune_dead_use_edges(&program.params, &snap.stmts, &mut alt_edges);

        let alt_cache_key = ComposedRegionCacheKey {
            vertical_fusion_decisions: snap.decisions,
            ..cache_key.clone()
        };
        assert_ne!(
            alt_cache_key, cache_key,
            "every alternative composed realization must carry a distinct structural ComposedRegionCacheKey"
        );

        let mut alt_program = Computation {
            dim_facts: program.dim_facts.clone(),
            extent_bounds: program.extent_bounds.clone(),
            source_hash: alt_cache_key.structural_hash(),
            params: program.params.clone(),
            views: program.views.clone(),
            rings: program.rings.clone(),
            lease_params: program.lease_params.clone(),
            lease_returns: program.lease_returns.clone(),
            body: ComputationBlock {
                scope: root_scope,
                domain: root_domain,
                params: Vec::new(),
                stmts: snap.stmts,
                yields: Vec::new(),
                local_scratches: program.body.local_scratches.clone(),
            },
            result: RegionValue::Tuple(Vec::new()),
            use_edges: alt_edges,
            precision: program.precision.clone(),
            exact_floors: program.exact_floors.clone(),
            provenance: program.provenance.clone(),
            work_domains: snap.work_domains,
        };
        alt_program.provenance.lexical_exact.clear();
        for (&stmt, origin) in &snap.stmt_origin_map {
            let source = &entries[origin.entry_instance.0 as usize].program;
            if source.exact_floors.whole_entry
                || source.provenance.lexical_exact.contains(&origin.stmt_id.0)
            {
                alt_program.provenance.lexical_exact.insert(stmt.0);
            }
        }
        alt_program.resolve_observables();
        seismic_loop_ir::compute::verify::verify_computation(&alt_program).map_err(|errs| {
            RegionComposeError::VerificationFailed {
                detail: format!(
                    "composed alternative Computation failed verify_computation: {errs:?}"
                ),
            }
        })?;
        alternative_realizations.push(std::sync::Arc::new(ComposedRegion {
            program: alt_program,
            cache_key: alt_cache_key,
            instances: instances.clone(),
            stmt_origin_map: snap.stmt_origin_map,
            external_tensors: external_tensors.clone(),
            intermediate_tensors: intermediate_tensors.clone(),
            elision_decisions: elision_decisions.clone(),
            estimated_smem_bytes: accumulated_smem,
            estimated_regs_per_thread: peak_regs,
            val_equiv: val_equiv.clone(),
            proof_obligations: proof_obligations.clone(),
            alternative_realizations: Vec::new(),
            incomplete_fusion_cuts: Vec::new(),
        }));
    }

    // Frontier preservation: when `absorb_uniform_scale_prologues` absorbed a
    // non-bit-identical (`FidelityMargin` / `ResidualVerified`) scale prologue,
    // retain the unabsorbed realization in `alternative_realizations` so the
    // partition search can choose between them whenever precision or performance
    // diverges.
    if scale_absorb_outcome.has_non_bit_identical_absorption {
        let (
            mut unabs_stmts,
            unabs_scratches,
            unabs_views,
            mut unabs_work_domains,
            mut unabs_provenance,
            mut unabs_origin_map,
        ) = pre_scale_absorb_snapshot;
        let mut unabs_alloc = alloc.clone();
        coalesce_and_partition_independent_pointwise_par_fors(
            &mut unabs_stmts,
            &unabs_views,
            &mut unabs_work_domains,
            &val_equiv,
            &mut unabs_alloc,
            &mut unabs_origin_map,
        );
        let mut unabs_edges = std::mem::take(&mut alt_use_edges_base);
        prune_dead_use_edges(&program.params, &unabs_stmts, &mut unabs_edges);
        let mut unabs_decisions = cache_key.vertical_fusion_decisions.clone();
        if let Some(last) = unabs_decisions.iter_mut().find(|d| d.site_index == u32::MAX) {
            last.fused = false;
        } else {
            unabs_decisions.push(VerticalFusionDecisionKey {
                producer_origin: None,
                consumer_origin: None,
                site_index: u32::MAX,
                fused: false,
            });
        }
        let unabs_cache_key = ComposedRegionCacheKey {
            vertical_fusion_decisions: unabs_decisions,
            ..cache_key.clone()
        };
        assert_ne!(
            unabs_cache_key, cache_key,
            "unabsorbed uniform-scale alternative must carry a distinct ComposedRegionCacheKey"
        );
        unabs_provenance.lexical_exact.clear();
        for (&stmt, origin) in &unabs_origin_map {
            let source = &entries[origin.entry_instance.0 as usize].program;
            if source.exact_floors.whole_entry
                || source.provenance.lexical_exact.contains(&origin.stmt_id.0)
            {
                unabs_provenance.lexical_exact.insert(stmt.0);
            }
        }
        let mut unabs_program = Computation {
            dim_facts: program.dim_facts.clone(),
            extent_bounds: program.extent_bounds.clone(),
            source_hash: unabs_cache_key.structural_hash(),
            params: program.params.clone(),
            views: unabs_views,
            rings: program.rings.clone(),
            lease_params: program.lease_params.clone(),
            lease_returns: program.lease_returns.clone(),
            body: ComputationBlock {
                scope: root_scope,
                domain: root_domain,
                params: Vec::new(),
                stmts: unabs_stmts,
                yields: Vec::new(),
                local_scratches: unabs_scratches,
            },
            result: RegionValue::Tuple(Vec::new()),
            use_edges: unabs_edges,
            precision: program.precision.clone(),
            exact_floors: program.exact_floors.clone(),
            provenance: unabs_provenance,
            work_domains: unabs_work_domains,
        };
        unabs_program.resolve_observables();
        if seismic_loop_ir::compute::verify::verify_computation(&unabs_program).is_ok() {
            alternative_realizations.push(std::sync::Arc::new(ComposedRegion {
                program: unabs_program,
                cache_key: unabs_cache_key,
                instances: instances.clone(),
                stmt_origin_map: unabs_origin_map,
                external_tensors: external_tensors.clone(),
                intermediate_tensors: intermediate_tensors.clone(),
                elision_decisions: elision_decisions.clone(),
                estimated_smem_bytes: accumulated_smem,
                estimated_regs_per_thread: peak_regs,
                val_equiv: val_equiv.clone(),
                proof_obligations: proof_obligations.clone(),
                alternative_realizations: Vec::new(),
                incomplete_fusion_cuts: Vec::new(),
            }));
        }
    }

    Ok(ComposedRegion {
        program,
        cache_key,
        instances,
        stmt_origin_map,
        external_tensors,
        intermediate_tensors,
        elision_decisions,
        estimated_smem_bytes: accumulated_smem,
        estimated_regs_per_thread: peak_regs,
        val_equiv,
        proof_obligations,
        alternative_realizations,
        incomplete_fusion_cuts: vertical_result.incomplete_cuts,
    })
}

fn view_decl_id(v: &ViewDecl) -> TensorId {
    let ViewDecl::Physical { id, .. } = v;
    *id
}

// ---------------------------------------------------------------------------
// Symbolic Extent Equivalence (`ValEquiv`)
// ---------------------------------------------------------------------------

/// Proven layout and alignment facts for a tensor within a composed region or plan graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct LayoutProvenanceFact {
    pub contiguous: bool,
    pub origin_align_bytes: u32,
    pub pitch_align_bytes: u32,
}

/// Compiler-emitted proof obligation discharged at compile or bind time.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ProofObligation {
    ExtentAtMost {
        origin: String,
        expr: SymExpr,
        max_cap: u64,
    },
    DimEqual {
        origin: String,
        lhs: SymExpr,
        rhs: SymExpr,
    },
    AlignedOrigin {
        origin: String,
        tensor: TensorId,
        align_bytes: u32,
    },
    AlignedStride {
        origin: String,
        tensor: TensorId,
        axis: usize,
        align_bytes: u32,
    },
    DecodedWeightFitsF16 {
        origin: String,
        tensor: TensorId,
    },
    NoAlias {
        origin: String,
        a: StorageId,
        b: StorageId,
    },
}

/// Disjoint-set equivalence and scoped per-instance fact tables over composed
/// `ValId`s, tensors, and storages.
///
/// Invariants:
/// - Entry-local facts (`scoped_known_consts`, `scoped_bounds`, `scoped_divisibility`)
///   are strictly scoped to their `EntryInstanceId` and NEVER leak to unrelated
///   neighboring entries in a multi-entry composed region.
/// - Equating two symbolic dimensions across a wired view is a **constraint to validate**:
///   [`Self::unify_sym_wired`] always emits a [`ProofObligation::DimEqual`] whenever
///   non-identical symbolic dimensions are unified.
/// - `no_alias` holds ONLY separately proven non-aliasing storage pairs (never assumed
///   by default for external ports).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValEquiv {
    parent: HashMap<ValId, ValId>,
    pub known_consts: HashMap<ValId, u64>,
    pub bounds: HashMap<ValId, (Option<u64>, Option<u64>)>,
    pub divisibility: HashMap<ValId, u64>,
    pub layout_facts: HashMap<TensorId, LayoutProvenanceFact>,
    pub no_alias: Vec<(StorageId, StorageId)>,
    scoped_known_consts: BTreeMap<EntryInstanceId, HashMap<ValId, u64>>,
    scoped_bounds: BTreeMap<EntryInstanceId, HashMap<ValId, (Option<u64>, Option<u64>)>>,
    scoped_divisibility: BTreeMap<EntryInstanceId, HashMap<ValId, u64>>,
    entry_val_remap: BTreeMap<EntryInstanceId, HashMap<ValId, ValId>>,
    /// Inverse map: composed `ValId` -> original `(EntryInstanceId, local_val)` ABI witness,
    /// preserved across buffer elision and canonicalization so every pre-union `DimEqual`
    /// parameter resolves back to its exact independent ABI parameter.
    composed_val_origin: HashMap<ValId, (EntryInstanceId, ValId)>,
    /// Recorded contradiction diagnostics (e.g. conflicting wired constants,
    /// constant violating divisibility, or empty bound interval `lo > hi`),
    /// surfaced by [`Self::check_consistency`] so no conflict is silently overwritten.
    conflicts: Vec<String>,
}

/// Checked non-negative arithmetic shared by proof and pricing. The caller
/// determines how symbolic leaves resolve, without adding any guessed facts
/// to the equivalence classes used to validate launches.
pub(super) fn eval_sym_with(
    expr: &SymExpr,
    symbol: &impl Fn(&SymExpr) -> Option<u64>,
) -> Option<u64> {
    let eval = |e: &SymExpr| eval_sym_with(e, symbol);
    match expr {
        SymExpr::Const(c) => u64::try_from(*c).ok(),
        SymExpr::Param(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => symbol(expr),
        SymExpr::Add(a, b) => eval(a)?.checked_add(eval(b)?),
        SymExpr::Sub(a, b) => eval(a)?.checked_sub(eval(b)?),
        SymExpr::Mul(a, b) => eval(a)?.checked_mul(eval(b)?),
        SymExpr::FloorDiv(a, b) => eval(a)?.checked_div(eval(b)?),
        SymExpr::CeilDiv(a, b) => {
            let denom = std::num::NonZeroU64::new(eval(b)?)?;
            Some(eval(a)?.div_ceil(denom.get()))
        }
        SymExpr::Min(a, b) => Some(eval(a)?.min(eval(b)?)),
        SymExpr::Max(a, b) => Some(eval(a)?.max(eval(b)?)),
    }
}

/// Explicit namespace for constant-fact evaluation and recording so source-local
/// `ValId`s and already-remapped composed `ValId`s can never be conflated or
/// double-remapped.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ConstFactScope<'a> {
    /// Entry-local `ValId`s (e.g. `region_compose::record_block_const_facts`),
    /// mapped into canonical composed space at most once via `val_remap`.
    SourceEntry {
        entry: EntryInstanceId,
        val_remap: &'a HashMap<ValId, ValId>,
    },
    /// Already-remapped composed (or uncomposed identity) `ValId`s (e.g. `PlanGraphBuilder`).
    /// Reads and writes canonical composed equivalence classes directly; never consults
    /// any entry remap table.
    Composed,
}

impl ValEquiv {
    fn find(&self, mut v: ValId) -> ValId {
        while let Some(&p) = self.parent.get(&v) {
            if p == v {
                break;
            }
            v = p;
        }
        v
    }

    /// Return the canonical representative `ValId` for `v` in the equivalence graph.
    pub fn canonical_val(&self, v: ValId) -> ValId {
        self.find(v)
    }

    /// Every non-root symbolic parameter paired with its final representative.
    pub(super) fn parameter_aliases(&self) -> impl Iterator<Item = (ValId, ValId)> + '_ {
        self.parent.keys().map(|&v| (v, self.find(v)))
    }

    /// Return the proven constant value of `v`'s equivalence class, if any.
    pub fn known_const_of(&self, v: ValId) -> Option<u64> {
        let r = self.find(v);
        self.known_consts.get(&r).copied()
    }

    /// Evaluate a symbolic expression to an exact non-negative constant using
    /// proven equivalence-class constants (single owner shared by partition
    /// frontier formation and launch realization).
    pub fn eval_sym_u64(&self, expr: &SymExpr) -> Option<u64> {
        eval_sym_with(&expr.simplify(), &|leaf| match leaf {
            SymExpr::Param(vid) => self.known_const_of(*vid),
            _ => None,
        })
    }

    /// Evaluate a symbolic expression to a strictly positive `u32` constant.
    pub fn eval_sym_u32(&self, expr: &SymExpr) -> Option<u32> {
        self.eval_sym_u64(expr)
            .filter(|&c| c > 0)
            .and_then(|c| u32::try_from(c).ok())
    }

    /// Evaluate a pure non-negative integer expression against proven constants
    /// in the explicitly chosen [`ConstFactScope`].
    pub(crate) fn eval_pure_nonneg_int(
        &self,
        expr: &PureExpr,
        scope: ConstFactScope<'_>,
    ) -> Option<u64> {
        use seismic_loop_ir::PureBinaryOp;
        let eval = |e: &PureExpr| self.eval_pure_nonneg_int(e, scope);
        let fits_nonneg = |val: u64, dtype: DType| -> Option<u64> {
            match dtype {
                DType::I32 => i32::try_from(val).ok().map(|v| v as u64),
                DType::U32 => u32::try_from(val).ok().map(u64::from),
                DType::U64 => Some(val),
                _ => None,
            }
        };
        match expr {
            PureExpr::Const(c) => extract_nonneg_int_const(c),
            PureExpr::Val(v) => match scope {
                ConstFactScope::SourceEntry { entry, .. } => self.entry_known_const(entry, *v),
                ConstFactScope::Composed => self.known_const_of(*v),
            },
            PureExpr::Cast { arg, from, to }
                if matches!(from, DType::I32 | DType::U32 | DType::U64)
                    && matches!(to, DType::I32 | DType::U32 | DType::U64) =>
            {
                let v = fits_nonneg(eval(arg)?, *from)?;
                fits_nonneg(v, *to)
            }
            PureExpr::Binary { op, lhs, rhs, dtype }
                if matches!(dtype, DType::I32 | DType::U32 | DType::U64) =>
            {
                let l = eval(lhs)?;
                let r = eval(rhs)?;
                let res = match op {
                    PureBinaryOp::Add => l.checked_add(r)?,
                    PureBinaryOp::Sub => l.checked_sub(r)?,
                    PureBinaryOp::Mul => l.checked_mul(r)?,
                    PureBinaryOp::Min => l.min(r),
                    PureBinaryOp::Max => l.max(r),
                    _ => return None,
                };
                fits_nonneg(res, *dtype)
            }
            _ => None,
        }
    }

    /// Single-authority constant-folding hook for `Statement::Let` and
    /// `Statement::DivRem`, shared by `plan_graph` and `region_compose`.
    ///
    /// Integer division (`DivRem { is_rem: false, .. }`) folds ONLY exact
    /// quotients (`rhs > 0 && lhs % rhs == 0`), never dividing by zero or
    /// silently truncating an unverified remainder.
    ///
    /// [`ConstFactScope::Composed`] records directly on canonical composed
    /// `ValId`s without touching any entry remap table (forbidding double-remap
    /// collisions by construction). [`ConstFactScope::SourceEntry`] maps the
    /// local `ValId` into composed space at most once.
    pub(crate) fn record_stmt_const_fact(
        &mut self,
        stmt: &Statement,
        scope: ConstFactScope<'_>,
    ) {
        let fits_nonneg = |val: u64, dtype: DType| -> Option<u64> {
            match dtype {
                DType::I32 => i32::try_from(val).ok().map(|v| v as u64),
                DType::U32 => u32::try_from(val).ok().map(u64::from),
                DType::U64 => Some(val),
                _ => None,
            }
        };
        let evaluated = match stmt {
            Statement::Let { dst, expr, dtype } => self
                .eval_pure_nonneg_int(expr, scope)
                .and_then(|v| fits_nonneg(v, *dtype))
                .map(|v| (*dst, v)),
            Statement::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
            } if matches!(dtype, DType::I32 | DType::U32 | DType::U64) => {
                let l = self.eval_pure_nonneg_int(lhs, scope);
                let r = self.eval_pure_nonneg_int(rhs, scope);
                match (l, r) {
                    (Some(l), Some(r)) if r > 0 => {
                        let val = if *is_rem {
                            Some(l % r)
                        } else if l % r == 0 {
                            Some(l / r)
                        } else {
                            None
                        };
                        val.and_then(|v| fits_nonneg(v, *dtype)).map(|v| (*dst, v))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some((dst, val)) = evaluated {
            match scope {
                ConstFactScope::SourceEntry { entry, val_remap } => {
                    let already_remapped = self
                        .entry_val_remap
                        .get(&entry)
                        .and_then(|m| m.get(&dst))
                        .copied();
                    // `record_entry_const` forwards through `entry_val_remap` once if present.
                    self.record_entry_const(entry, dst, val);
                    if already_remapped.is_none() {
                        if let Some(&mapped) = val_remap.get(&dst) {
                            self.record_known_const(mapped, val);
                        }
                    }
                }
                ConstFactScope::Composed => {
                    // `dst` is already in canonical composed space; NEVER pass through
                    // `record_entry_const` / `entry_val_remap`.
                    self.record_known_const(dst, val);
                }
            }
        }
    }

    /// Return the proven `(min, max)` bounds of `v`'s equivalence class, tightened
    /// with any known constant on that class.
    pub fn bounds_of(&self, v: ValId) -> Option<(Option<u64>, Option<u64>)> {
        let r = self.find(v);
        let b = self.bounds.get(&r).copied();
        let c = self.known_consts.get(&r).copied();
        match (b, c) {
            (Some((lo, hi)), Some(cv)) => Some((
                Some(lo.map_or(cv, |l| l.max(cv))),
                Some(hi.map_or(cv, |h| h.min(cv))),
            )),
            (Some(bounds), None) => Some(bounds),
            (None, Some(cv)) => Some((Some(cv), Some(cv))),
            (None, None) => None,
        }
    }

    /// Return the proven divisor of `v`'s equivalence class, if any.
    pub fn divisibility_of(&self, v: ValId) -> Option<u64> {
        let r = self.find(v);
        if let Some(&d) = self.divisibility.get(&r) {
            if d > 0 {
                return Some(d);
            }
        }
        self.known_consts.get(&r).copied().filter(|&c| c > 0)
    }

    /// Return the proven layout and alignment facts for `tensor`, if recorded.
    pub fn layout_of(&self, tensor: TensorId) -> Option<LayoutProvenanceFact> {
        self.layout_facts.get(&tensor).copied()
    }

    /// Return `true` iff storages `a` and `b` are distinct and separately proven non-aliasing.
    pub fn proven_no_alias(&self, a: StorageId, b: StorageId) -> bool {
        if a == b {
            return false;
        }
        let pair = canonical_storage_pair(a, b);
        self.no_alias
            .iter()
            .any(|&(x, y)| canonical_storage_pair(x, y) == pair)
    }

    /// Register the alpha-remapping from an entry instance's local `ValId` to its
    /// composed `ValId`.
    pub fn register_entry_val(
        &mut self,
        entry: EntryInstanceId,
        local_val: ValId,
        composed_val: ValId,
    ) {
        self.entry_val_remap
            .entry(entry)
            .or_default()
            .insert(local_val, composed_val);
        self.composed_val_origin
            .entry(composed_val)
            .or_insert((entry, local_val));
        if let Some(&c) = self
            .scoped_known_consts
            .get(&entry)
            .and_then(|m| m.get(&local_val))
        {
            self.record_known_const(composed_val, c);
        }
        if let Some(&(lo, hi)) = self
            .scoped_bounds
            .get(&entry)
            .and_then(|m| m.get(&local_val))
        {
            self.record_bounds(composed_val, lo, hi);
        }
        if let Some(&d) = self
            .scoped_divisibility
            .get(&entry)
            .and_then(|m| m.get(&local_val))
        {
            self.record_divisibility(composed_val, d);
        }
    }

    /// Resolve a pre-union composed `ValId` (such as a witness in [`ProofObligation::DimEqual`])
    /// back to its independent `(EntryInstanceId, local_val)` ABI parameter, preserved across
    /// buffer elision and canonicalization.
    pub fn composed_val_abi_origin(&self, composed_val: ValId) -> Option<(EntryInstanceId, ValId)> {
        self.composed_val_origin.get(&composed_val).copied()
    }

    /// Record a proven constant on `v`'s equivalence class without silently
    /// overwriting conflicting constants or violating recorded bounds/divisibility.
    pub fn record_known_const(&mut self, v: ValId, value: u64) {
        let r = self.find(v);
        if let Some(&prev) = self.known_consts.get(&r) {
            if prev != value {
                self.conflicts.push(format!(
                    "contradictory known constant on {r:?}: {prev} vs {value}"
                ));
                return;
            }
        } else {
            self.known_consts.insert(r, value);
        }
        if let Some(&d) = self.divisibility.get(&r) {
            if d > 0 && value % d != 0 {
                self.conflicts.push(format!(
                    "known constant {value} on {r:?} violates proven divisibility % {d} == 0"
                ));
            }
        }
        self.record_bounds(r, Some(value), Some(value));
        if value > 0 {
            self.record_divisibility(r, value);
        }
    }

    /// Record / tighten `(min, max)` bounds on `v`'s equivalence class, recording
    /// a conflict if the intersected interval becomes empty (`min > max`).
    pub fn record_bounds(&mut self, v: ValId, min: Option<u64>, max: Option<u64>) {
        let r = self.find(v);
        let entry = self
            .bounds
            .entry(r)
            .and_modify(|(cur_lo, cur_hi)| {
                if let Some(lo) = min {
                    *cur_lo = Some(cur_lo.map_or(lo, |c| c.max(lo)));
                }
                if let Some(hi) = max {
                    *cur_hi = Some(cur_hi.map_or(hi, |c| c.min(hi)));
                }
            })
            .or_insert((min, max));
        if let (Some(lo), Some(hi)) = *entry {
            if lo > hi {
                self.conflicts.push(format!(
                    "empty bound interval [{lo}, {hi}] on {r:?}"
                ));
            }
        }
    }

    /// Record / strengthen divisibility (`v % divisor == 0`) on `v`'s equivalence class,
    /// recording a conflict if a known constant on `v` violates `divisor`.
    pub fn record_divisibility(&mut self, v: ValId, divisor: u64) {
        if divisor == 0 {
            return;
        }
        let r = self.find(v);
        if let Some(&c) = self.known_consts.get(&r) {
            if c % divisor != 0 {
                self.conflicts.push(format!(
                    "proven divisibility % {divisor} == 0 on {r:?} contradicts known constant {c}"
                ));
            }
        }
        let current = self.divisibility.entry(r).or_insert(divisor);
        if let Some(lcm) = checked_lcm(*current, divisor) {
            *current = lcm;
        } else {
            // The only representable multiple of both factors is zero.
            self.record_bounds(r, Some(0), Some(0));
        }
    }

    /// Validate that every equivalence class in `self` has consistent constants,
    /// non-empty bound intervals, and satisfiable divisibility constraints.
    pub fn check_consistency(&self) -> Result<(), String> {
        if !self.conflicts.is_empty() {
            return Err(self.conflicts.join("; "));
        }
        for (&r, &(lo, hi)) in &self.bounds {
            if let (Some(l), Some(h)) = (lo, hi) {
                if l > h {
                    return Err(format!("empty bound interval [{l}, {h}] on {r:?}"));
                }
            }
        }
        for (&r, &c) in &self.known_consts {
            if let Some(&(lo, hi)) = self.bounds.get(&r) {
                if lo.is_some_and(|l| c < l) || hi.is_some_and(|h| c > h) {
                    return Err(format!(
                        "known constant {c} on {r:?} outside bounds ({lo:?}, {hi:?})"
                    ));
                }
            }
            if let Some(&d) = self.divisibility.get(&r) {
                if d > 0 && c % d != 0 {
                    return Err(format!(
                        "known constant {c} on {r:?} violates proven divisibility % {d} == 0"
                    ));
                }
            }
        }
        for (&r, &d) in &self.divisibility {
            if d == 0 {
                continue;
            }
            if let Some(&(Some(lo), Some(hi))) = self.bounds.get(&r) {
                let first_mult = lo.div_ceil(d).checked_mul(d);
                if first_mult.is_none_or(|m| m > hi) {
                    return Err(format!(
                        "no multiple of {d} exists in bound interval [{lo}, {hi}] on {r:?}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Checked merge of per-entry-instance [`EntryValFacts`] (`known_dims` including
    /// explicit `0`, plus `where` divisibility witnesses) after entry `ValId` remap.
    ///
    /// Rejects contradictory constants, constant-vs-divisibility violations, and empty
    /// bound intervals cleanly, and emits exact [`ProofObligation::DimEqual`] constraints
    /// against each known dim's pre-union composed `ValId` ABI witness.
    pub fn merge_entry_facts_checked(
        &mut self,
        entry: EntryInstanceId,
        facts: &EntryValFacts,
        proof_obligations: &mut Vec<ProofObligation>,
    ) -> Result<(), String> {
        for (&local_val, &n) in &facts.known_consts {
            let value = u64::from(n);
            if let Some(&prev) = self
                .scoped_known_consts
                .get(&entry)
                .and_then(|m| m.get(&local_val))
            {
                if prev != value {
                    return Err(format!(
                        "contradictory known_dims constant on entry {} {local_val:?}: {prev} vs {value}",
                        entry.0
                    ));
                }
            }
            let composed_v = self
                .entry_val_remap
                .get(&entry)
                .and_then(|m| m.get(&local_val))
                .copied();
            if let Some(cv) = composed_v {
                if let Some(existing) = self.known_const_of(cv) {
                    if existing != value {
                        return Err(format!(
                            "contradictory wired known_dims constant on entry {} {local_val:?} ({cv:?}): {existing} vs {value}",
                            entry.0
                        ));
                    }
                }
                if let Some((lo, hi)) = self.bounds_of(cv) {
                    if lo.is_some_and(|l| value < l) || hi.is_some_and(|h| value > h) {
                        return Err(format!(
                            "known_dims constant {value} on entry {} {local_val:?} ({cv:?}) outside bounds ({lo:?}, {hi:?})",
                            entry.0
                        ));
                    }
                }
                if let Some(d) = self.divisibility_of(cv) {
                    if d > 0 && value % d != 0 {
                        return Err(format!(
                            "known_dims constant {value} on entry {} {local_val:?} ({cv:?}) violates proven divisibility % {d} == 0",
                            entry.0
                        ));
                    }
                }
                let obl = ProofObligation::DimEqual {
                    origin: format!("known_dim:entry{}:v{}", entry.0, local_val.0),
                    lhs: SymExpr::Param(cv),
                    rhs: SymExpr::Const(i64::from(n)),
                };
                if !proof_obligations.contains(&obl) {
                    proof_obligations.push(obl);
                }
            }
            self.record_entry_const(entry, local_val, value);
        }

        for &(local_val, divisor) in &facts.divisibility {
            if divisor == 0 {
                return Err(format!(
                    "zero divisor in divisibility obligation on entry {} {local_val:?}",
                    entry.0
                ));
            }
            if let Some(&c) = self
                .scoped_known_consts
                .get(&entry)
                .and_then(|m| m.get(&local_val))
            {
                if c % divisor != 0 {
                    return Err(format!(
                        "divisibility % {divisor} == 0 on entry {} {local_val:?} contradicts known constant {c}",
                        entry.0
                    ));
                }
            }
            if let Some(&cv) = self
                .entry_val_remap
                .get(&entry)
                .and_then(|m| m.get(&local_val))
            {
                if let Some(c) = self.known_const_of(cv) {
                    if c % divisor != 0 {
                        return Err(format!(
                            "divisibility % {divisor} == 0 on entry {} {local_val:?} ({cv:?}) contradicts wired known constant {c}",
                            entry.0
                        ));
                    }
                }
            }
            self.record_entry_divisibility(entry, local_val, divisor);
        }

        self.check_consistency()
    }

    /// Record an entry-scoped constant fact without leaking to unrelated entries.
    pub fn record_entry_const(&mut self, entry: EntryInstanceId, v: ValId, value: u64) {
        self.scoped_known_consts
            .entry(entry)
            .or_default()
            .insert(v, value);
        self.record_entry_bounds(entry, v, Some(value), Some(value));
        if value > 0 {
            self.record_entry_divisibility(entry, v, value);
        }
        if let Some(&composed_v) = self
            .entry_val_remap
            .get(&entry)
            .and_then(|m| m.get(&v))
        {
            self.record_known_const(composed_v, value);
        }
    }

    /// Record entry-scoped `(min, max)` bounds without leaking to unrelated entries.
    pub fn record_entry_bounds(
        &mut self,
        entry: EntryInstanceId,
        v: ValId,
        min: Option<u64>,
        max: Option<u64>,
    ) {
        self.scoped_bounds
            .entry(entry)
            .or_default()
            .entry(v)
            .and_modify(|(cur_lo, cur_hi)| {
                if let Some(lo) = min {
                    *cur_lo = Some(cur_lo.map_or(lo, |c| c.max(lo)));
                }
                if let Some(hi) = max {
                    *cur_hi = Some(cur_hi.map_or(hi, |c| c.min(hi)));
                }
            })
            .or_insert((min, max));
        if let Some(&composed_v) = self
            .entry_val_remap
            .get(&entry)
            .and_then(|m| m.get(&v))
        {
            self.record_bounds(composed_v, min, max);
        }
    }

    /// Record an entry-scoped divisibility fact without leaking to unrelated entries.
    pub fn record_entry_divisibility(&mut self, entry: EntryInstanceId, v: ValId, divisor: u64) {
        if divisor == 0 {
            return;
        }
        let current = self.scoped_divisibility.entry(entry).or_default().entry(v).or_insert(divisor);
        if let Some(lcm) = checked_lcm(*current, divisor) {
            *current = lcm;
        } else {
            self.record_entry_bounds(entry, v, Some(0), Some(0));
        }
        if let Some(&composed_v) = self
            .entry_val_remap
            .get(&entry)
            .and_then(|m| m.get(&v))
        {
            self.record_divisibility(composed_v, divisor);
        }
    }

    /// Query a known constant strictly scoped to `entry` (and any explicitly wired
    /// equivalence class mapped for `(entry, v)`). Never leaks facts from unrelated entries.
    pub fn entry_known_const(&self, entry: EntryInstanceId, v: ValId) -> Option<u64> {
        if let Some(&c) = self
            .scoped_known_consts
            .get(&entry)
            .and_then(|m| m.get(&v))
        {
            return Some(c);
        }
        self.entry_val_remap
            .get(&entry)
            .and_then(|m| m.get(&v))
            .and_then(|&composed_v| self.known_const_of(composed_v))
    }

    /// Query bounds strictly scoped to `entry` (and any explicitly wired equivalence
    /// class mapped for `(entry, v)`). Never leaks facts from unrelated entries.
    pub fn entry_bounds(
        &self,
        entry: EntryInstanceId,
        v: ValId,
    ) -> Option<(Option<u64>, Option<u64>)> {
        let local = self.scoped_bounds.get(&entry).and_then(|m| m.get(&v)).copied();
        let wired = self
            .entry_val_remap
            .get(&entry)
            .and_then(|m| m.get(&v))
            .and_then(|&composed_v| self.bounds_of(composed_v));
        match (local, wired) {
            (Some((l1, h1)), Some((l2, h2))) => Some((
                match (l1, l2) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                },
                match (h1, h2) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                },
            )),
            (Some(b), None) | (None, Some(b)) => Some(b),
            (None, None) => self
                .entry_known_const(entry, v)
                .map(|c| (Some(c), Some(c))),
        }
    }

    /// Query divisibility strictly scoped to `entry` (and any explicitly wired equivalence
    /// class mapped for `(entry, v)`). Never leaks facts from unrelated entries.
    pub fn entry_divisibility(&self, entry: EntryInstanceId, v: ValId) -> Option<u64> {
        let local = self
            .scoped_divisibility
            .get(&entry)
            .and_then(|m| m.get(&v))
            .copied();
        let wired = self
            .entry_val_remap
            .get(&entry)
            .and_then(|m| m.get(&v))
            .and_then(|&composed_v| self.divisibility_of(composed_v));
        match (local, wired) {
            (Some(a), Some(b)) => checked_lcm(a, b),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => self.entry_known_const(entry, v).filter(|&c| c > 0),
        }
    }

    /// Record layout provenance for `tensor`.
    pub fn record_layout_fact(&mut self, tensor: TensorId, fact: LayoutProvenanceFact) {
        self.layout_facts.insert(tensor, fact);
    }

    /// Meet (conservatively intersect) `fact` with any existing layout fact on `tensor`.
    pub fn meet_layout_fact(&mut self, tensor: TensorId, fact: LayoutProvenanceFact) {
        self.layout_facts
            .entry(tensor)
            .and_modify(|cur| {
                cur.contiguous &= fact.contiguous;
                cur.origin_align_bytes = gcd_u32(cur.origin_align_bytes, fact.origin_align_bytes);
                cur.pitch_align_bytes = gcd_u32(cur.pitch_align_bytes, fact.pitch_align_bytes);
            })
            .or_insert(fact);
    }

    /// Record a separately proven `NoAlias` fact between two distinct storages.
    pub fn record_no_alias(&mut self, a: StorageId, b: StorageId) {
        if a == b {
            return;
        }
        let pair = canonical_storage_pair(a, b);
        if !self
            .no_alias
            .iter()
            .any(|&(x, y)| canonical_storage_pair(x, y) == pair)
        {
            self.no_alias.push(pair);
        }
    }

    /// Derive exclusively-scratch storages across `views` (a `StorageId` is exclusively
    /// scratch iff it has at least one `TensorRole::Scratch` physical view and zero
    /// non-scratch physical views) and record `NoAlias` facts between each exclusively-
    /// scratch storage and every other distinct storage in `views`.
    ///
    /// Any storage shared between a `TensorRole::Scratch` view and a non-scratch
    /// (external/input/output/state/param) view is NOT exclusively scratch and must
    /// remain unassumed so downstream providers and runtime bind keep `NoAlias` checks.
    pub fn record_exclusive_scratch_no_alias(&mut self, views: &[ViewDecl]) {
        let mut scratch_storages: HashSet<StorageId> = HashSet::new();
        let mut non_scratch_storages: HashSet<StorageId> = HashSet::new();
        let mut all_storages: Vec<StorageId> = Vec::new();
        let mut seen_storages: HashSet<StorageId> = HashSet::new();

        for vd in views {
            if let ViewDecl::Physical { view, role, .. } = vd {
                let sid = view.storage;
                if seen_storages.insert(sid) {
                    all_storages.push(sid);
                }
                if *role == TensorRole::Scratch {
                    scratch_storages.insert(sid);
                } else {
                    non_scratch_storages.insert(sid);
                }
            }
        }

        for &s_scratch in &all_storages {
            if !scratch_storages.contains(&s_scratch) || non_scratch_storages.contains(&s_scratch) {
                continue;
            }
            for &s_other in &all_storages {
                if s_scratch != s_other {
                    self.record_no_alias(s_scratch, s_other);
                }
            }
        }
    }

    /// Derive sound layout and alignment facts from a `PhysicalView` and its `TractableLayout`.
    pub fn derive_layout_fact(
        view: &PhysicalView,
        layout: &TractableLayout,
    ) -> LayoutProvenanceFact {
        let elem_bytes = view.decoded_dtype.bytes().max(1) as u64;
        let base_origin_align = if layout.min_origin_align_bytes > 0 {
            layout.min_origin_align_bytes as u64
        } else {
            elem_bytes
        };
        let origin_align_bytes = match view.byte_offset.simplify() {
            SymExpr::Const(0) => base_origin_align.min(u32::MAX as u64) as u32,
            SymExpr::Const(off) if off > 0 => {
                gcd_u64(base_origin_align, pow2_align_u64(off as u64)).min(u32::MAX as u64) as u32
            }
            _ => 1,
        };
        let pitch_align_bytes = if view.strides.len() >= 2 {
            match view.strides[view.strides.len() - 2].simplify() {
                SymExpr::Const(s) if s > 0 => {
                    let row_bytes = (s as u64).saturating_mul(elem_bytes);
                    pow2_align_u64(row_bytes).min(64) as u32
                }
                _ => 0,
            }
        } else if view.strides.len() == 1 {
            elem_bytes.min(u32::MAX as u64) as u32
        } else {
            0
        };
        LayoutProvenanceFact {
            contiguous: layout.is_canonical_contiguous,
            origin_align_bytes,
            pitch_align_bytes,
        }
    }

    /// Compute a sound static upper bound for `expr` using known constants and bounds in `self`.
    pub fn sym_upper_bound(&self, expr: &SymExpr) -> Option<u64> {
        super::providers::Extent::from_sym_expr(expr, self).upper()
    }

    /// Emit a [`ProofObligation::ExtentAtMost`] into `obligations` unless `expr <= max_cap`
    /// is already statically proven by `self`.
    ///
    /// Returns `true` if an obligation was emitted, `false` if already statically discharged.
    pub fn emit_extent_bound_obligation(
        &self,
        origin: impl Into<String>,
        expr: SymExpr,
        max_cap: u64,
        obligations: &mut Vec<ProofObligation>,
    ) -> bool {
        if self
            .sym_upper_bound(&expr)
            .is_some_and(|ub| ub <= max_cap)
        {
            return false;
        }
        let mut canon = expr;
        canon_sym_val_equiv(&mut canon, self);
        let obl = ProofObligation::ExtentAtMost {
            origin: origin.into(),
            expr: canon,
            max_cap,
        };
        if !obligations.contains(&obl) {
            obligations.push(obl);
        }
        true
    }

    fn union(&mut self, a: ValId, b: ValId) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let (root, child) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.parent.insert(child, root);

        // Propagate facts from `child` into `root` and record any contradiction
        // rather than silently dropping `child_c`.
        if let Some(child_c) = self.known_consts.remove(&child) {
            if let Some(&root_c) = self.known_consts.get(&root) {
                if root_c != child_c {
                    self.conflicts.push(format!(
                        "contradictory unified constants on {root:?} (from {child:?}): {root_c} vs {child_c}"
                    ));
                }
            } else {
                self.known_consts.insert(root, child_c);
            }
        }
        if let Some((c_lo, c_hi)) = self.bounds.remove(&child) {
            self.record_bounds(root, c_lo, c_hi);
        }
        if let Some(child_d) = self.divisibility.remove(&child) {
            self.record_divisibility(root, child_d);
        }
    }

    /// Unify two symbolic dimension expressions across a wired view (shared external port
    /// or intermediate wire), emitting a [`ProofObligation::DimEqual`] carrying the two
    /// independent **pre-union** ABI expressions `(lhs, rhs)` BEFORE union/canonicalization
    /// whenever `lhs != rhs` (Astra `m8jfs8` / `marg6y`: never collapse `M = 7` vs `M' = 8`
    /// into a tautological `M == M`).
    pub fn unify_sym_wired(
        &mut self,
        origin: impl Into<String>,
        lhs: &SymExpr,
        rhs: &SymExpr,
        obligations: &mut Vec<ProofObligation>,
    ) {
        if lhs == rhs {
            return;
        }
        let obl = ProofObligation::DimEqual {
            origin: origin.into(),
            lhs: lhs.clone(),
            rhs: rhs.clone(),
        };
        if !obligations.contains(&obl) {
            obligations.push(obl);
        }
        self.unify_sym(lhs, rhs);
    }

    fn unify_sym(&mut self, a: &SymExpr, b: &SymExpr) {
        match (a, b) {
            (SymExpr::Param(x), SymExpr::Param(y)) => self.union(*x, *y),
            (SymExpr::Param(x), SymExpr::Const(c)) | (SymExpr::Const(c), SymExpr::Param(x))
                if *c >= 0 =>
            {
                self.record_known_const(*x, *c as u64);
            }
            (SymExpr::Mul(l1, r1), SymExpr::Mul(l2, r2)) => {
                if matches!(l1.as_ref(), SymExpr::Const(c) if *c != 0) && l1 == l2 {
                    self.unify_sym(r1, r2);
                } else if matches!(r1.as_ref(), SymExpr::Const(c) if *c != 0) && r1 == r2 {
                    self.unify_sym(l1, l2);
                }
            }
            (SymExpr::Add(l1, r1), SymExpr::Add(l2, r2)) => {
                if l1 == l2 {
                    self.unify_sym(r1, r2);
                } else if r1 == r2 {
                    self.unify_sym(l1, l2);
                }
            }
            _ => {}
        }
    }

    pub fn sym_equal(&self, a: &SymExpr, b: &SymExpr) -> bool {
        match (a, b) {
            (SymExpr::Const(x), SymExpr::Const(y)) => x == y,
            (SymExpr::Param(x), SymExpr::Param(y)) => self.find(*x) == self.find(*y),
            (SymExpr::Param(x), SymExpr::Const(c)) | (SymExpr::Const(c), SymExpr::Param(x))
                if *c >= 0 =>
            {
                self.known_const_of(*x) == Some(*c as u64)
            }
            (SymExpr::Axis(x), SymExpr::Axis(y)) => x == y,
            (
                SymExpr::Extent {
                    tensor: t1,
                    axis: a1,
                },
                SymExpr::Extent {
                    tensor: t2,
                    axis: a2,
                },
            ) => t1 == t2 && a1 == a2,
            (SymExpr::Add(l1, r1), SymExpr::Add(l2, r2))
            | (SymExpr::Sub(l1, r1), SymExpr::Sub(l2, r2))
            | (SymExpr::Mul(l1, r1), SymExpr::Mul(l2, r2))
            | (SymExpr::FloorDiv(l1, r1), SymExpr::FloorDiv(l2, r2))
            | (SymExpr::CeilDiv(l1, r1), SymExpr::CeilDiv(l2, r2))
            | (SymExpr::Max(l1, r1), SymExpr::Max(l2, r2))
            | (SymExpr::Min(l1, r1), SymExpr::Min(l2, r2)) => {
                self.sym_equal(l1, l2) && self.sym_equal(r1, r2)
            }
            _ => false,
        }
    }

    fn iter_domains_equal(&self, a: &IterationDomain, b: &IterationDomain) -> bool {
        match (a, b) {
            (
                IterationDomain::Range {
                    start: s1,
                    end: e1,
                    step: st1,
                    ..
                },
                IterationDomain::Range {
                    start: s2,
                    end: e2,
                    step: st2,
                    ..
                },
            ) => self.sym_equal(s1, s2) && self.sym_equal(e1, e2) && self.sym_equal(st1, st2),
            _ => false,
        }
    }
}

impl seismic_loop_ir::compute::access::SymFactOracle for ValEquiv {
    fn eval_sym_u64(&self, expr: &SymExpr) -> Option<u64> {
        ValEquiv::eval_sym_u64(self, expr)
    }

    fn known_val_u64(&self, val: ValId) -> Option<u64> {
        self.known_const_of(val)
    }

    fn sym_equal(&self, lhs: &SymExpr, rhs: &SymExpr) -> bool {
        ValEquiv::sym_equal(self, lhs, rhs)
            || ValEquiv::sym_equal(self, &lhs.simplify(), &rhs.simplify())
    }

    fn sym_upper_u64(&self, expr: &SymExpr) -> Option<u64> {
        super::providers::Extent::from_sym_expr(expr, self).upper()
    }

    fn sym_lower_u64(&self, expr: &SymExpr) -> u64 {
        super::providers::Extent::from_sym_expr(expr, self).lower()
    }
}

fn canonical_storage_pair(a: StorageId, b: StorageId) -> (StorageId, StorageId) {
    if a.0 <= b.0 {
        (a, b)
    } else {
        (b, a)
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn gcd_u32(a: u32, b: u32) -> u32 {
    gcd_u64(u64::from(a), u64::from(b)) as u32
}

pub(super) fn checked_lcm(a: u64, b: u64) -> Option<u64> {
    (a / gcd_u64(a, b).max(1)).checked_mul(b)
}

fn pow2_align_u64(x: u64) -> u64 {
    if x == 0 {
        return 0;
    }
    x & x.wrapping_neg()
}

pub(crate) fn extract_nonneg_int_const(scalar: &ReferenceScalar) -> Option<u64> {
    match *scalar {
        ReferenceScalar::U32(v) => Some(u64::from(v)),
        ReferenceScalar::U64(v) => Some(v),
        ReferenceScalar::I32(v) if v >= 0 => Some(v as u64),
        _ => None,
    }
}

fn record_block_const_facts(
    block: &ComputationBlock,
    entry: EntryInstanceId,
    val_remap: &HashMap<ValId, ValId>,
    val_equiv: &mut ValEquiv,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Statement::Let { .. } | Statement::DivRem { .. } => {
                val_equiv.record_stmt_const_fact(
                    stmt,
                    ConstFactScope::SourceEntry { entry, val_remap },
                );
            }
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => {
                record_block_const_facts(body, entry, val_remap, val_equiv);
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                record_block_const_facts(then_block, entry, val_remap, val_equiv);
                record_block_const_facts(else_block, entry, val_remap, val_equiv);
            }
            Statement::While {
                cond_block, body, ..
            } => {
                record_block_const_facts(cond_block, entry, val_remap, val_equiv);
                record_block_const_facts(body, entry, val_remap, val_equiv);
            }
            Statement::Contract(spec) => {
                if let Some(ep) = &spec.epilogue {
                    record_block_const_facts(&ep.body, entry, val_remap, val_equiv);
                }
            }
            Statement::Reduce {
                pre_prune_body,
                element_body,
                ..
            } => {
                if let Some(pre) = pre_prune_body {
                    record_block_const_facts(pre, entry, val_remap, val_equiv);
                }
                record_block_const_facts(element_body, entry, val_remap, val_equiv);
            }
            Statement::Scan {
                law: RecurrenceLaw::OrderedStep { step_body, .. },
                ..
            } => {
                record_block_const_facts(step_body, entry, val_remap, val_equiv);
            }
            Statement::RingAwait {
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                record_block_const_facts(&ready_arm.body, entry, val_remap, val_equiv);
                record_block_const_facts(&timed_out_arm.body, entry, val_remap, val_equiv);
                record_block_const_facts(&cancelled_arm.body, entry, val_remap, val_equiv);
            }
            Statement::RingStream {
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                record_block_const_facts(item_body, entry, val_remap, val_equiv);
                record_block_const_facts(&ready_arm.body, entry, val_remap, val_equiv);
                record_block_const_facts(&timed_out_arm.body, entry, val_remap, val_equiv);
                record_block_const_facts(&cancelled_arm.body, entry, val_remap, val_equiv);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Elided-Intermediate `ParFor` Loop Fusion & Pointwise Store-to-Load Forwarding
// ---------------------------------------------------------------------------

enum ParForFusePlan {
    /// Exact same parallel axes (`p_axes.len() == c_axes.len()`): merge `c_body` directly
    /// into `p_body`, scalar-forwarding any pointwise intermediates. Covers both:
    /// - 1D row-local `ParFor(row)` fusion across `Reduce`/`SeqFor`/`Contract`, and
    /// - multi-axis pointwise `ParFor(row, col, ...)` fusion.
    MergeFlat {
        forward_candidates: Vec<TensorId>,
    },
    /// Producer ends with an inner `ParFor` matching the consumer's extra axes: merge
    /// `c_body` into that inner `ParFor` and scalar-forward pointwise intermediates.
    MergeIntoTailInner {
        matched_c_indices: Vec<usize>,
        extra_c_indices: Vec<usize>,
        forward_candidates: Vec<TensorId>,
    },
    /// Producer's axes map to an in-order subset of consumer's axes (`p_axes.len() < c_axes.len()`):
    /// - Either `p_axes.len() == 1` (row-parallel outer `ParFor(row)`) and all RAW dependencies
    ///   are strictly row-local, OR
    /// - Every RAW dependency is pointwise-read and invariant in `extra_c_indices` (broadcast).
    /// Substitutes matched axes, scalar-forwards any pointwise intermediates directly into
    /// `c_body`, and nests `ParFor(extra...)` at the end of `p_body`.
    NestExtra {
        matched_c_indices: Vec<usize>,
        extra_c_indices: Vec<usize>,
        forward_candidates: Vec<TensorId>,
    },
    /// Producer's axes map to a subset of consumer's axes and every extra consumer axis
    /// has constant unit extent `0..1`: substitute extra axes with `0`, inline `c_body`
    /// directly into `p_body`, and scalar-forward pointwise intermediates.
    InlineUnitExtra {
        matched_c_indices: Vec<usize>,
        extra_c_indices: Vec<usize>,
        forward_candidates: Vec<TensorId>,
    },
    /// Adjacent `ParFor`s with provably identical axes and zero data hazards (disjoint
    /// writes/reads): merge into one `ParFor` launch.
    MergeIndependentSameDomain,
}

fn is_unit_range_domain(dom: &IterationDomain, val_equiv: &ValEquiv) -> bool {
    matches!(
        dom,
        IterationDomain::Range {
            start,
            end,
            step,
            ..
        } if val_equiv.eval_sym_u64(start) == Some(0)
            && val_equiv.eval_sym_u64(end) == Some(1)
            && val_equiv.eval_sym_u64(step) == Some(1)
    )
}

fn physical_view_with_role(views: &[ViewDecl], tensor: TensorId) -> Option<(&PhysicalView, TensorRole)> {
    views.iter().find_map(|decl| match decl {
        ViewDecl::Physical { id, view, role, .. } if *id == tensor => Some((view, *role)),
        _ => None,
    })
}

fn storage_is_shared_by_distinct_tensor(
    views: &[ViewDecl],
    tensor: TensorId,
    storage: StorageId,
) -> bool {
    views.iter().any(|decl| match decl {
        ViewDecl::Physical { id, view, .. } => *id != tensor && view.storage == storage,
        _ => false,
    })
}

fn storages_may_overlap(
    views: &[ViewDecl],
    lhs: &HashSet<TensorId>,
    rhs: &HashSet<TensorId>,
) -> bool {
    if lhs.is_empty() || rhs.is_empty() {
        return false;
    }
    let mut lhs_storages = HashSet::new();
    for &t in lhs {
        if let Some((view, _)) = physical_view_with_role(views, t) {
            lhs_storages.insert(view.storage);
        }
    }
    for &t in rhs {
        match physical_view_with_role(views, t) {
            Some((view, _)) => {
                if lhs_storages.contains(&view.storage) {
                    return true;
                }
            }
            None => return true,
        }
    }
    false
}

fn is_pure_hoistable_scalar(stmt: &Statement) -> bool {
    matches!(stmt, Statement::Let { .. } | Statement::DivRem { .. })
}

/// Fuse adjacent top-level `Statement::ParFor` statements connected by elided or
/// region-local single-consumer intermediates, collapsing multiple launches into
/// fewer `ParFor`s and scalar-forwarding pointwise `Store(T, idx, v) -> Load(T, idx)`
/// (including direct-terminal-store `Statement::Contract` epilogues followed by a
/// provably absorbable pointwise epilogue) directly in registers so `T` needs zero
/// scratch storage.
#[allow(clippy::too_many_arguments)]
fn fuse_elided_par_for_pairs(
    stmts: &mut Vec<(StmtId, Statement)>,
    elided_tensors: &HashSet<TensorId>,
    local_scratches: &mut Vec<TensorId>,
    views: &mut Vec<ViewDecl>,
    work_domains: &mut Vec<WorkDomainRecord>,
    val_equiv: &ValEquiv,
    alloc: &mut CanonicalIdAllocator,
    provenance: &mut DeclaredProvenance,
) {
    let mut forwarded_tensors = HashSet::new();
    if stmts.len() < 2 {
        return;
    }

    let dense_unaliased_scratch_dtype = |views: &[ViewDecl], tensor: TensorId| -> Option<DType> {
        let (view, role) = physical_view_with_role(views, tensor)?;
        if role != TensorRole::Scratch
            || view.repr != seismic_lang::registry::dense(view.decoded_dtype)
            || storage_is_shared_by_distinct_tensor(views, tensor, view.storage)
        {
            return None;
        }
        Some(view.decoded_dtype)
    };

    // The old store remains the producer after storage elision. Its ID keeps
    // lexical floors, while the new SSA value retains the scoped wire demands.
    let record_forward_provenance = |provenance: &mut DeclaredProvenance,
                                     tensor: TensorId,
                                     sid: StmtId,
                                     val: ValId| {
        if provenance.lexical_exact_tensors.contains(&tensor.0) {
            provenance.lexical_exact.insert(sid.0);
        }
        if let Some(targets) = provenance.tensor_writes.get(&tensor.0) {
            for target in targets {
                provenance
                    .scalar_results
                    .entry(target.clone())
                    .or_default()
                    .push(val.0);
            }
        }
    };

    let local_scratch_set: HashSet<TensorId> = local_scratches.iter().copied().collect();

    let mut i = 0;
    while i + 1 < stmts.len() {
        // Hoist pure scalar `Let`/`DivRem` statements (e.g. `let reach = dilation * (K - 1)`)
        // past a preceding `ParFor` so adjacent `ParFor`s from consecutive entries can fuse.
        // Values defined inside a `ParFor` body cannot escape its scope in `Computation`.
        if matches!(stmts[i].1, Statement::ParFor { .. }) && is_pure_hoistable_scalar(&stmts[i + 1].1)
        {
            stmts.swap(i, i + 1);
            i += 1;
            continue;
        }

        let root_let_env = collect_let_env(&stmts[..i]);

        // Try immediate neighbor `i + 1` first; if it cannot fuse, scan ahead for a
        // later `ParFor` `j > i + 1` that can legally reorder past every intervening
        // statement `i+1..j` with zero RAW/WAR/WAW/StorageId/SSA hazards and fuse with `i`.
        let mut plan = match (&stmts[i].1, &stmts[i + 1].1) {
            (
                Statement::ParFor {
                    axes: p_axes,
                    body: p_body,
                    ..
                },
                Statement::ParFor {
                    axes: c_axes,
                    body: c_body,
                    ..
                },
            ) => plan_par_for_fusion(
                stmts,
                i,
                i + 1,
                p_axes,
                p_body,
                c_axes,
                c_body,
                elided_tensors,
                &local_scratch_set,
                views,
                val_equiv,
            ),
            _ => None,
        };

        if plan.is_none() && matches!(stmts[i].1, Statement::ParFor { .. }) {
            let mut found: Option<(usize, ParForFusePlan)> = None;
            for j in (i + 2)..stmts.len() {
                if !matches!(stmts[j].1, Statement::ParFor { .. }) {
                    continue;
                }
                let can_move_past_all = ((i + 1)..j).all(|k| {
                    stmts_hazard_free_for_reorder(&stmts[k].1, &stmts[j].1, views)
                });
                if !can_move_past_all {
                    continue;
                }
                if let (
                    Statement::ParFor {
                        axes: p_axes,
                        body: p_body,
                        ..
                    },
                    Statement::ParFor {
                        axes: c_axes,
                        body: c_body,
                        ..
                    },
                ) = (&stmts[i].1, &stmts[j].1)
                {
                    if let Some(candidate_plan) = plan_par_for_fusion(
                        stmts,
                        i,
                        j,
                        p_axes,
                        p_body,
                        c_axes,
                        c_body,
                        elided_tensors,
                        &local_scratch_set,
                        views,
                        val_equiv,
                    ) {
                        found = Some((j, candidate_plan));
                        break;
                    }
                }
            }
            if let Some((j, candidate_plan)) = found {
                let moved = stmts.remove(j);
                stmts.insert(i + 1, moved);
                plan = Some(candidate_plan);
            }
        }

        let Some(plan) = plan else {
            i += 1;
            continue;
        };

        // Remove consumer statement and merge into producer statement.
        let (c_sid, consumer_stmt) = stmts.remove(i + 1);
        let Statement::ParFor {
            domain: c_domain,
            axes: c_axes,
            body: mut c_body,
        } = consumer_stmt
        else {
            unreachable!()
        };

        let Statement::ParFor {
            axes: ref p_axes,
            body: ref mut p_body,
            ..
        } = stmts[i].1
        else {
            unreachable!()
        };

        // Merge `c_body` into a same-domain `target_body` (`p_body` for `MergeFlat`/
        // `InlineUnitExtra`, or `inner_body` for `MergeIntoTailInner`):
        // 1. Forward plain top-level `Statement::Store` scratch wires directly.
        // 2. If 1 or more remaining candidates are written by direct-terminal-store
        //    `Statement::Contract` epilogues (single contraction OR horizontal sibling
        //    contractions sharing an input activation + matched output domain, such as
        //    `dense_expand`'s `gate + up + SiLU(gate) * up`), atomically trial-forward
        //    all of them AND absorb the merged trailing pointwise epilogue into the
        //    final contraction's `ContractSpec.epilogue`. If ANY check fails closed
        //    (aliasing `StorageId`, cross-column index, non-elementwise consumer,
        //    mismatched input/domain, or unused sibling accumulator), roll back cleanly
        //    so nothing is falsely elided or absorbed.
        let mut merge_and_forward_flat =
            |target_axes: &[IterationDomain],
             target_body: &mut ComputationBlock,
             mut cons_body: ComputationBlock,
             forward_candidates: &[TensorId]| {
                let mut contract_candidates = Vec::new();
                for &tid in forward_candidates {
                    let Some(dtype) = dense_unaliased_scratch_dtype(views, tid) else {
                        continue;
                    };
                    if let Some((sid, val)) = forward_pointwise_store_to_loads(
                        target_body,
                        &mut cons_body,
                        tid,
                        dtype,
                        alloc,
                        false,
                    ) {
                        record_forward_provenance(provenance, tid, sid, val);
                        forwarded_tensors.insert(tid);
                    } else if block_has_direct_contract_store_writer(target_body, tid) {
                        contract_candidates.push((tid, dtype));
                    }
                }

                if !contract_candidates.is_empty() {
                    if let Some(forwarded) = try_forward_and_absorb_contracts(
                        target_axes,
                        target_body,
                        &cons_body,
                        &contract_candidates,
                        &root_let_env,
                        views,
                        val_equiv,
                        alloc,
                        work_domains,
                    ) {
                        for (tid, sid, val) in forwarded {
                            record_forward_provenance(provenance, tid, sid, val);
                            forwarded_tensors.insert(tid);
                        }
                        for s in cons_body.local_scratches {
                            if !target_body.local_scratches.contains(&s)
                                && !forwarded_tensors.contains(&s)
                            {
                                target_body.local_scratches.push(s);
                            }
                        }
                        return;
                    }
                }

                target_body.stmts.extend(cons_body.stmts);
                for s in cons_body.local_scratches {
                    if !target_body.local_scratches.contains(&s) && !forwarded_tensors.contains(&s)
                    {
                        target_body.local_scratches.push(s);
                    }
                }
                let _ = try_absorb_trailing_contract_epilogue(
                    target_axes,
                    target_body,
                    &root_let_env,
                    views,
                    val_equiv,
                    alloc,
                    work_domains,
                );
            };

        match plan {
            ParForFusePlan::MergeFlat { forward_candidates } => {
                let mut axis_subst: HashMap<AxisId, AxisSubst> = HashMap::new();
                for (pa, ca) in p_axes.iter().zip(c_axes.iter()) {
                    if let (Some(p_id), Some(c_id)) = (iter_domain_axis(pa), iter_domain_axis(ca)) {
                        axis_subst.insert(c_id, AxisSubst::Axis(p_id));
                    }
                }
                subst_axes_in_block(&mut c_body, &axis_subst);
                merge_and_forward_flat(p_axes, p_body, c_body, &forward_candidates);
            }
            ParForFusePlan::MergeIntoTailInner {
                matched_c_indices,
                extra_c_indices,
                forward_candidates,
            } => {
                let mut axis_subst: HashMap<AxisId, AxisSubst> = HashMap::new();
                for (pa, &c_idx) in p_axes.iter().zip(matched_c_indices.iter()) {
                    if let (Some(p_id), Some(c_id)) =
                        (iter_domain_axis(pa), iter_domain_axis(&c_axes[c_idx]))
                    {
                        axis_subst.insert(c_id, AxisSubst::Axis(p_id));
                    }
                }
                let Some((
                    _,
                    Statement::ParFor {
                        axes: ref inner_axes,
                        body: ref mut inner_body,
                        ..
                    },
                )) = p_body.stmts.last_mut()
                else {
                    unreachable!()
                };
                for (ia, &c_idx) in inner_axes.iter().zip(extra_c_indices.iter()) {
                    if let (Some(i_id), Some(c_id)) =
                        (iter_domain_axis(ia), iter_domain_axis(&c_axes[c_idx]))
                    {
                        axis_subst.insert(c_id, AxisSubst::Axis(i_id));
                    }
                }
                subst_axes_in_block(&mut c_body, &axis_subst);
                let combined_axes: Vec<IterationDomain> =
                    p_axes.iter().chain(inner_axes.iter()).cloned().collect();
                merge_and_forward_flat(&combined_axes, inner_body, c_body, &forward_candidates);
            }
            ParForFusePlan::NestExtra {
                matched_c_indices,
                extra_c_indices,
                forward_candidates,
            } => {
                let mut axis_subst: HashMap<AxisId, AxisSubst> = HashMap::new();
                for (pa, &c_idx) in p_axes.iter().zip(matched_c_indices.iter()) {
                    if let (Some(p_id), Some(c_id)) =
                        (iter_domain_axis(pa), iter_domain_axis(&c_axes[c_idx]))
                    {
                        axis_subst.insert(c_id, AxisSubst::Axis(p_id));
                    }
                }
                subst_axes_in_block(&mut c_body, &axis_subst);
                for tid in &forward_candidates {
                    let Some(dtype) = dense_unaliased_scratch_dtype(views, *tid) else {
                        continue;
                    };
                    if let Some((sid, val)) = forward_pointwise_store_to_loads(
                        p_body,
                        &mut c_body,
                        *tid,
                        dtype,
                        alloc,
                        false,
                    ) {
                        record_forward_provenance(provenance, *tid, sid, val);
                        forwarded_tensors.insert(*tid);
                    }
                }
                let extra_axes: Vec<IterationDomain> = extra_c_indices
                    .into_iter()
                    .map(|idx| c_axes[idx].clone())
                    .collect();
                let nested = Statement::ParFor {
                    domain: c_domain,
                    axes: extra_axes,
                    body: c_body,
                };
                p_body.stmts.push((c_sid, nested));
            }
            ParForFusePlan::InlineUnitExtra {
                matched_c_indices,
                extra_c_indices,
                forward_candidates,
            } => {
                let mut axis_subst: HashMap<AxisId, AxisSubst> = HashMap::new();
                for (pa, &c_idx) in p_axes.iter().zip(matched_c_indices.iter()) {
                    if let (Some(p_id), Some(c_id)) =
                        (iter_domain_axis(pa), iter_domain_axis(&c_axes[c_idx]))
                    {
                        axis_subst.insert(c_id, AxisSubst::Axis(p_id));
                    }
                }
                for &c_idx in &extra_c_indices {
                    if let Some(c_id) = iter_domain_axis(&c_axes[c_idx]) {
                        axis_subst.insert(c_id, AxisSubst::Zero);
                    }
                }
                subst_axes_in_block(&mut c_body, &axis_subst);
                merge_and_forward_flat(p_axes, p_body, c_body, &forward_candidates);
            }
            ParForFusePlan::MergeIndependentSameDomain => {
                let mut axis_subst: HashMap<AxisId, AxisSubst> = HashMap::new();
                for (pa, ca) in p_axes.iter().zip(c_axes.iter()) {
                    if let (Some(p_id), Some(c_id)) = (iter_domain_axis(pa), iter_domain_axis(ca)) {
                        axis_subst.insert(c_id, AxisSubst::Axis(p_id));
                    }
                }
                subst_axes_in_block(&mut c_body, &axis_subst);
                p_body.stmts.extend(c_body.stmts);
                for s in c_body.local_scratches {
                    if !p_body.local_scratches.contains(&s) {
                        p_body.local_scratches.push(s);
                    }
                }
            }
        }
        // Stay at index `i` so chains of 3+ fusible ParFors collapse iteratively!
    }

    // Remove completely scalar-forwarded tensors from `local_scratches` and `views`
    // only if no remaining statement references them anywhere.
    let mut still_referenced = HashSet::new();
    for (_, st) in stmts.iter() {
        collect_all_referenced_tensors_stmt(st, &mut still_referenced);
    }
    forwarded_tensors.retain(|t| !still_referenced.contains(t));
    if !forwarded_tensors.is_empty() {
        local_scratches.retain(|t| !forwarded_tensors.contains(t));
        views.retain(|v| !forwarded_tensors.contains(&view_decl_id(v)));
        provenance.tensor_writes.retain(|&id, _| !forwarded_tensors.contains(&TensorId(id)));
        provenance.lexical_exact_tensors.retain(|&id| !forwarded_tensors.contains(&TensorId(id)));
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_par_for_fusion(
    stmts: &[(StmtId, Statement)],
    i: usize,
    j: usize,
    p_axes: &[IterationDomain],
    p_body: &ComputationBlock,
    c_axes: &[IterationDomain],
    c_body: &ComputationBlock,
    elided_tensors: &HashSet<TensorId>,
    local_scratch_set: &HashSet<TensorId>,
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
) -> Option<ParForFusePlan> {
    if p_axes.is_empty() || c_axes.is_empty() {
        return None;
    }
    if block_has_sync_or_protocol_stmt(p_body) || block_has_sync_or_protocol_stmt(c_body) {
        return None;
    }

    let p_written = collect_written_tensors(p_body);
    let p_read = collect_read_tensors(p_body);
    let c_written = collect_written_tensors(c_body);
    let c_read = collect_read_tensors(c_body);

    // Every tensor with a RAW dependency from producer to consumer.
    let raw_deps: Vec<TensorId> = p_written.intersection(&c_read).copied().collect();

    if raw_deps.is_empty() {
        // Independent adjacent `ParFor`s with provably identical axes and zero
        // WAR/WAW/storage-aliased RAW hazards: merge sibling contraction `ParFor`s
        // (e.g. equal-N `gate` + `up` in `dense_expand`) into one `ParFor` so they
        // share a `RegionId` and can absorb a shared pointwise epilogue. Independent
        // non-Contract pointwise `ParFor`s stay as adjacent same-domain top-level
        // `ParFor`s (coalesced by `coalesce_and_partition_independent_pointwise_par_fors`)
        // so `partition.rs::couple_adjacent_same_domain_top_par_fors` couples them
        // into one launch.
        let has_hazard = !p_read.is_disjoint(&c_written)
            || !p_written.is_disjoint(&c_written)
            || storages_may_overlap(views, &p_read, &c_written)
            || storages_may_overlap(views, &p_written, &c_written)
            || storages_may_overlap(views, &p_written, &c_read);
        if !has_hazard
            && block_contains_contract(p_body)
            && block_contains_contract(c_body)
            && p_axes.len() == c_axes.len()
            && p_axes
                .iter()
                .zip(c_axes.iter())
                .all(|(a, b)| val_equiv.iter_domains_equal(a, b))
            && !block_has_complex_control_for_indep_merge(p_body)
            && !block_has_complex_control_for_indep_merge(c_body)
        {
            return Some(ParForFusePlan::MergeIndependentSameDomain);
        }
        return None;
    }

    // Require at least one elided intermediate or single-consumer region-local scratch
    // (with unaliased scratch StorageId) among the RAW dependencies.
    let mut referenced_elsewhere = HashSet::new();
    for (idx, (_, st)) in stmts.iter().enumerate() {
        if idx != i && idx != j {
            collect_all_referenced_tensors_stmt(st, &mut referenced_elsewhere);
        }
    }
    let forward_candidates: Vec<TensorId> = raw_deps
        .iter()
        .copied()
        .filter(|t| {
            let is_elidable_scratch = elided_tensors.contains(t)
                || (local_scratch_set.contains(t) && !referenced_elsewhere.contains(t));
            is_elidable_scratch
                && physical_view_with_role(views, *t).is_some_and(|(pv, role)| {
                    role == TensorRole::Scratch
                        && !storage_is_shared_by_distinct_tensor(views, *t, pv.storage)
                })
        })
        .collect();
    if forward_candidates.is_empty() {
        return None;
    }

    // Never fuse if consumer also mutates a tensor (or any distinct view sharing its
    // StorageId) read or written by producer in a way that could alias across iterations.
    if !p_read.is_disjoint(&c_written)
        || !p_written.is_disjoint(&c_written)
        || storages_may_overlap(views, &p_read, &c_written)
        || storages_may_overlap(views, &p_written, &c_written)
    {
        return None;
    }

    let p_row_axis = iter_domain_axis(&p_axes[0])?;
    let c_row_axis = iter_domain_axis(&c_axes[0])?;

    // Check strict row-locality of every RAW dependency: every write in producer
    // indexes `p_row_axis` at its first non-unit dim and every read in consumer
    // indexes `c_row_axis` at its first non-unit dim (ZERO cross-row reads!).
    let all_deps_strictly_row_local = raw_deps.iter().all(|&t| {
        let extents = physical_view_with_role(views, t).map(|(pv, _)| pv.extents.as_slice());
        block_accesses_strictly_row_local_with_unit_prefix(
            p_body, t, p_row_axis, extents, Some(val_equiv),
        ) && block_accesses_strictly_row_local_with_unit_prefix(
            c_body, t, c_row_axis, extents, Some(val_equiv),
        )
    });

    // Case 1: Exact same axis count & provably equal domains.
    if p_axes.len() == c_axes.len()
        && p_axes
            .iter()
            .zip(c_axes.iter())
            .all(|(a, b)| val_equiv.iter_domains_equal(a, b))
    {
        if p_axes.len() == 1 {
            // Pattern 1: 1D outer `ParFor(row)` fusion across `Reduce`/`SeqFor`/`Contract`.
            // Safe iff every RAW dependency is strictly row-local (zero cross-row reads).
            if all_deps_strictly_row_local {
                return Some(ParForFusePlan::MergeFlat { forward_candidates });
            }
            return None;
        }
        // Multi-axis exact match: safe when consumer reads every RAW dependency pointwise
        // (no Reduce/Contract/SeqFor reading across the parallel axes).
        if !raw_deps
            .iter()
            .any(|&t| block_has_non_pointwise_read(c_body, t))
        {
            return Some(ParForFusePlan::MergeFlat { forward_candidates });
        }
        return None;
    }

    // Case 2: Producer axes match an in-order subset of consumer axes (`p_axes.len() < c_axes.len()`).
    if p_axes.len() < c_axes.len() {
        let matched = match_axes_subset_in_order(p_axes, c_axes, val_equiv)?;
        // Outermost axis (`row`) must match `c_axes[0]`.
        if matched[0] != 0 {
            return None;
        }
        let extra: Vec<usize> = (0..c_axes.len())
            .filter(|idx| !matched.contains(idx))
            .collect();

        // Subcase 2a: All extra consumer axes are proven unit ranges `0..1`
        // (e.g. `dense_output` `lane in 0..SN` when `SN == 1` is proven in `val_equiv`).
        if extra
            .iter()
            .all(|&idx| is_unit_range_domain(&c_axes[idx], val_equiv))
            && !raw_deps
                .iter()
                .any(|&t| block_has_non_pointwise_read(c_body, t))
        {
            return Some(ParForFusePlan::InlineUnitExtra {
                matched_c_indices: matched,
                extra_c_indices: extra,
                forward_candidates,
            });
        }

        // Subcase 2b: Producer body ends with an inner `ParFor` matching `extra` axes
        // (e.g. `rms_norm_stage` + `scale_residual_stage`).
        let tail_matches = matches!(
            p_body.stmts.last(),
            Some((_, Statement::ParFor { axes: inner_axes, .. }))
                if inner_axes.len() == extra.len()
                    && inner_axes
                        .iter()
                        .zip(extra.iter())
                        .all(|(a, &c_idx)| val_equiv.iter_domains_equal(a, &c_axes[c_idx]))
        );
        if tail_matches
            && !raw_deps
                .iter()
                .any(|&t| block_has_non_pointwise_read(c_body, t))
        {
            return Some(ParForFusePlan::MergeIntoTailInner {
                matched_c_indices: matched,
                extra_c_indices: extra,
                forward_candidates,
            });
        }

        // Subcase 2c (Pattern 2): Outer 1D `ParFor(row)` producer + multi-axis
        // `ParFor(row, extra...)` consumer where every RAW dependency is strictly row-local
        // (`idx[0] == row`, zero cross-row reads — even if consumer contains `Reduce`/`SeqFor`),
        // OR multi-axis producer + broadcast consumer where every RAW dependency is pointwise-read
        // and completely invariant in `extra` axes (e.g. `projected[row, col]` -> `out[row, lane, col]`).
        let extra_axis_set: HashSet<AxisId> = extra
            .iter()
            .filter_map(|&idx| iter_domain_axis(&c_axes[idx]))
            .collect();
        let all_deps_broadcast_invariant = !raw_deps
            .iter()
            .any(|&t| block_has_non_pointwise_read(c_body, t))
            && raw_deps
                .iter()
                .all(|&t| block_reads_invariant_in_axes(c_body, t, &extra_axis_set));
        if !block_contains_contract(c_body)
            && ((p_axes.len() == 1 && all_deps_strictly_row_local) || all_deps_broadcast_invariant)
        {
            return Some(ParForFusePlan::NestExtra {
                matched_c_indices: matched,
                extra_c_indices: extra,
                forward_candidates,
            });
        }
    }

    None
}

/// Find an in-order injective mapping from `p_axes` into `c_axes` where each paired
/// domain is provably equal under `val_equiv`.
fn match_axes_subset_in_order(
    p_axes: &[IterationDomain],
    c_axes: &[IterationDomain],
    val_equiv: &ValEquiv,
) -> Option<Vec<usize>> {
    let mut matched = Vec::with_capacity(p_axes.len());
    let mut c_cursor = 0usize;
    for pa in p_axes {
        let mut found = None;
        while c_cursor < c_axes.len() {
            if val_equiv.iter_domains_equal(pa, &c_axes[c_cursor]) {
                found = Some(c_cursor);
                c_cursor += 1;
                break;
            }
            c_cursor += 1;
        }
        matched.push(found?);
    }
    Some(matched)
}

fn iter_domain_axis(dom: &IterationDomain) -> Option<AxisId> {
    match dom {
        IterationDomain::Range { axis, .. }
        | IterationDomain::RaggedRange { axis, .. }
        | IterationDomain::SpanList { axis, .. } => Some(*axis),
        IterationDomain::Chained { .. } => None,
    }
}

fn block_has_sync_or_protocol_stmt(block: &ComputationBlock) -> bool {
    for (_, st) in &block.stmts {
        match st {
            Statement::Publish { .. }
            | Statement::Collective { .. }
            | Statement::RingSignal { .. }
            | Statement::RingAwait { .. }
            | Statement::RingStream { .. }
            | Statement::RingPeek { .. }
            | Statement::RingRetire { .. }
            | Statement::RingDrain { .. }
            | Statement::Return { .. } => return true,
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => {
                if block_has_sync_or_protocol_stmt(body) {
                    return true;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_sync_or_protocol_stmt(then_block)
                    || block_has_sync_or_protocol_stmt(else_block)
                {
                    return true;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if block_has_sync_or_protocol_stmt(cond_block)
                    || block_has_sync_or_protocol_stmt(body)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_has_complex_control_for_indep_merge(block: &ComputationBlock) -> bool {
    for (_, st) in &block.stmts {
        match st {
            Statement::Scan { .. }
            | Statement::ReduceByIndex { .. }
            | Statement::While { .. }
            | Statement::Check { .. } => return true,
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                if block_has_complex_control_for_indep_merge(body) {
                    return true;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_complex_control_for_indep_merge(then_block)
                    || block_has_complex_control_for_indep_merge(else_block)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` iff every access to `target` inside `block` (recursively across
/// `Load`, `Store`, `Contract`, `Reduce`, `ParFor`, `SeqFor`, `If`, `While`) has
/// `indices[0] == PureExpr::Axis(row_axis)` and `target` is never touched by an
/// opaque/cross-row construct (`Scan`, `Repack`, `ReduceByIndex`, `SpanList`, etc.).
fn indices_match_row_axis(
    indices: &[PureExpr],
    row_axis: AxisId,
    target_extents: Option<&[SymExpr]>,
    val_equiv: Option<&ValEquiv>,
) -> bool {
    let mut d = 0usize;
    if let (Some(extents), Some(ve)) = (target_extents, val_equiv) {
        if indices.len() == extents.len() {
            while d < indices.len()
                && is_zero_int_const(&indices[d])
                && ve.eval_sym_u64(&extents[d]) == Some(1)
            {
                d += 1;
            }
        }
    }
    indices.get(d) == Some(&PureExpr::Axis(row_axis))
}

fn block_accesses_strictly_row_local(
    block: &ComputationBlock,
    target: TensorId,
    row_axis: AxisId,
) -> bool {
    block_accesses_strictly_row_local_with_unit_prefix(block, target, row_axis, None, None)
}

fn block_accesses_strictly_row_local_with_unit_prefix(
    block: &ComputationBlock,
    target: TensorId,
    row_axis: AxisId,
    target_extents: Option<&[SymExpr]>,
    val_equiv: Option<&ValEquiv>,
) -> bool {
    for (_, st) in &block.stmts {
        match st {
            Statement::Load {
                tensor, indices, ..
            }
            | Statement::Store {
                tensor, indices, ..
            } => {
                if *tensor == target
                    && !indices_match_row_axis(indices, row_axis, target_extents, val_equiv)
                {
                    return false;
                }
            }
            Statement::Contract(c) => {
                if c.lhs.tensor == target
                    && c.lhs.access_map.first() != Some(&PureExpr::Axis(row_axis))
                {
                    return false;
                }
                if c.rhs.tensor == target
                    && c.rhs.access_map.first() != Some(&PureExpr::Axis(row_axis))
                {
                    return false;
                }
                if c.lhs.aux_planes.contains(&target)
                    || c.rhs.aux_planes.contains(&target)
                    || c.lhs
                        .input_transform
                        .is_some_and(|t| t.source_view == target)
                    || c.rhs
                        .input_transform
                        .is_some_and(|t| t.source_view == target)
                {
                    return false;
                }
                if let Some(ep) = &c.epilogue {
                    if ep.output_tensor == Some(target) {
                        return false;
                    }
                    if !block_accesses_strictly_row_local_with_unit_prefix(
                        &ep.body,
                        target,
                        row_axis,
                        target_extents,
                        val_equiv,
                    ) {
                        return false;
                    }
                }
            }
            Statement::Reduce {
                iter_domain,
                law,
                pre_prune_body,
                element_body,
                outputs,
                ..
            } => {
                if iter_domain_mentions_tensor(iter_domain, target) {
                    return false;
                }
                if certified_law_mentions_tensor(law, target) {
                    return false;
                }
                if outputs
                    .iter()
                    .any(|o| matches!(o, ReduceOutput::Tensor { dst, .. } if *dst == target))
                {
                    return false;
                }
                if let Some(b) = pre_prune_body {
                    if !block_accesses_strictly_row_local_with_unit_prefix(
                        b,
                        target,
                        row_axis,
                        target_extents,
                        val_equiv,
                    ) {
                        return false;
                    }
                }
                if !block_accesses_strictly_row_local_with_unit_prefix(
                    element_body,
                    target,
                    row_axis,
                    target_extents,
                    val_equiv,
                ) {
                    return false;
                }
            }
            Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
                if axes.iter().any(|a| iter_domain_mentions_tensor(a, target)) {
                    return false;
                }
                if !block_accesses_strictly_row_local_with_unit_prefix(
                    body,
                    target,
                    row_axis,
                    target_extents,
                    val_equiv,
                ) {
                    return false;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if !block_accesses_strictly_row_local_with_unit_prefix(
                    then_block,
                    target,
                    row_axis,
                    target_extents,
                    val_equiv,
                ) || !block_accesses_strictly_row_local_with_unit_prefix(
                    else_block,
                    target,
                    row_axis,
                    target_extents,
                    val_equiv,
                ) {
                    return false;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if !block_accesses_strictly_row_local_with_unit_prefix(
                    cond_block,
                    target,
                    row_axis,
                    target_extents,
                    val_equiv,
                ) || !block_accesses_strictly_row_local_with_unit_prefix(
                    body,
                    target,
                    row_axis,
                    target_extents,
                    val_equiv,
                ) {
                    return false;
                }
            }
            Statement::Repack { src, dst, .. } => {
                if *src == target || *dst == target {
                    return false;
                }
            }
            Statement::ReduceByIndex {
                iter_domain,
                dst,
                body,
                ..
            } => {
                if *dst == target || iter_domain_mentions_tensor(iter_domain, target) {
                    return false;
                }
                if !block_accesses_strictly_row_local_with_unit_prefix(
                    body,
                    target,
                    row_axis,
                    target_extents,
                    val_equiv,
                ) {
                    return false;
                }
            }
            Statement::Scan { .. }
            | Statement::Publish { .. }
            | Statement::Collective { .. }
            | Statement::RingSignal { .. }
            | Statement::RingAwait { .. }
            | Statement::RingStream { .. } => {
                let mut refs = HashSet::new();
                collect_all_referenced_tensors_stmt(st, &mut refs);
                if refs.contains(&target) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn pure_expr_mentions_any_axis(expr: &PureExpr, axes: &HashSet<AxisId>) -> bool {
    match expr {
        PureExpr::Axis(a) => axes.contains(a),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_mentions_any_axis(arg, axes),
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_expr_mentions_any_axis(a, axes)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_mentions_any_axis(lhs, axes) || pure_expr_mentions_any_axis(rhs, axes)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_mentions_any_axis(a, axes)
                || pure_expr_mentions_any_axis(b, axes)
                || pure_expr_mentions_any_axis(c, axes)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_mentions_any_axis(cond, axes)
                || pure_expr_mentions_any_axis(then_val, axes)
                || pure_expr_mentions_any_axis(else_val, axes)
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
    }
}

fn sym_mentions_any_axis(expr: &SymExpr, axes: &HashSet<AxisId>) -> bool {
    match expr {
        SymExpr::Axis(a) => axes.contains(a),
        SymExpr::Add(l, r)
        | SymExpr::Sub(l, r)
        | SymExpr::Mul(l, r)
        | SymExpr::FloorDiv(l, r)
        | SymExpr::CeilDiv(l, r)
        | SymExpr::Max(l, r)
        | SymExpr::Min(l, r) => sym_mentions_any_axis(l, axes) || sym_mentions_any_axis(r, axes),
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => false,
    }
}

fn block_mentions_any_axis(block: &ComputationBlock, axes: &HashSet<AxisId>) -> bool {
    for (_, st) in &block.stmts {
        let hit = match st {
            Statement::Let { expr, .. } => pure_expr_mentions_any_axis(expr, axes),
            Statement::DivRem { lhs, rhs, .. } => {
                pure_expr_mentions_any_axis(lhs, axes) || pure_expr_mentions_any_axis(rhs, axes)
            }
            Statement::Load { indices, .. } => {
                indices.iter().any(|ix| pure_expr_mentions_any_axis(ix, axes))
            }
            Statement::Store { indices, value, .. } => {
                indices.iter().any(|ix| pure_expr_mentions_any_axis(ix, axes))
                    || pure_expr_mentions_any_axis(value, axes)
            }
            Statement::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                pure_expr_mentions_any_axis(cond, axes)
                    || block_mentions_any_axis(then_block, axes)
                    || block_mentions_any_axis(else_block, axes)
            }
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                block_mentions_any_axis(body, axes)
            }
            _ => true,
        };
        if hit {
            return true;
        }
    }
    block.yields.iter().any(|y| match y {
        RegionValue::Scalar(e, _) => pure_expr_mentions_any_axis(e, axes),
        _ => true,
    })
}

/// Returns `true` iff every `Load` of `target` inside `block` has index expressions
/// that do not mention any axis in `extra_axes` (and `target` is never accessed by
/// non-Load constructs).
fn block_reads_invariant_in_axes(
    block: &ComputationBlock,
    target: TensorId,
    extra_axes: &HashSet<AxisId>,
) -> bool {
    for (_, st) in &block.stmts {
        match st {
            Statement::Load {
                tensor, indices, ..
            } if *tensor == target => {
                if indices
                    .iter()
                    .any(|idx| pure_expr_mentions_any_axis(idx, extra_axes))
                {
                    return false;
                }
            }
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                if !block_reads_invariant_in_axes(body, target, extra_axes) {
                    return false;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if !block_reads_invariant_in_axes(then_block, target, extra_axes)
                    || !block_reads_invariant_in_axes(else_block, target, extra_axes)
                {
                    return false;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if !block_reads_invariant_in_axes(cond_block, target, extra_axes)
                    || !block_reads_invariant_in_axes(body, target, extra_axes)
                {
                    return false;
                }
            }
            other => {
                let mut refs = HashSet::new();
                collect_all_referenced_tensors_stmt(other, &mut refs);
                if refs.contains(&target) {
                    return false;
                }
            }
        }
    }
    true
}

fn iter_domain_mentions_tensor(dom: &IterationDomain, target: TensorId) -> bool {
    match dom {
        IterationDomain::SpanList { ranges_tensor, .. } => *ranges_tensor == target,
        IterationDomain::Chained { segments, .. } => segments
            .iter()
            .any(|s| iter_domain_mentions_tensor(s, target)),
        _ => false,
    }
}

fn certified_law_mentions_tensor(law: &CertifiedLaw, target: TensorId) -> bool {
    match law {
        CertifiedLaw::OnlineSoftmaxMerge { pv_value_map, .. } => pv_value_map
            .as_ref()
            .is_some_and(|pv| pv.value_tensor == target || pv.aux_planes.contains(&target)),
        CertifiedLaw::ProductMonoid { components } => components
            .iter()
            .any(|c| certified_law_mentions_tensor(c, target)),
        _ => false,
    }
}

fn block_has_non_pointwise_read(block: &ComputationBlock, target: TensorId) -> bool {
    for (_, st) in &block.stmts {
        match st {
            Statement::Contract(c) => {
                if c.lhs.tensor == target
                    || c.rhs.tensor == target
                    || c.lhs.aux_planes.contains(&target)
                    || c.rhs.aux_planes.contains(&target)
                    || c.lhs
                        .input_transform
                        .is_some_and(|t| t.source_view == target)
                    || c.rhs
                        .input_transform
                        .is_some_and(|t| t.source_view == target)
                    || c.epilogue
                        .as_ref()
                        .is_some_and(|ep| collect_read_tensors(&ep.body).contains(&target))
                {
                    return true;
                }
            }
            Statement::Reduce {
                iter_domain,
                law,
                pre_prune_body,
                element_body,
                ..
            } => {
                if iter_domain_mentions_tensor(iter_domain, target)
                    || certified_law_mentions_tensor(law, target)
                    || pre_prune_body
                        .as_ref()
                        .is_some_and(|b| collect_read_tensors(b).contains(&target))
                    || collect_read_tensors(element_body).contains(&target)
                {
                    return true;
                }
            }
            Statement::SeqFor { axes, body, .. } => {
                if axes
                    .iter()
                    .any(|a| iter_domain_mentions_tensor(a, target))
                    || collect_read_tensors(body).contains(&target)
                {
                    return true;
                }
            }
            Statement::ReduceByIndex {
                iter_domain, body, ..
            } => {
                if iter_domain_mentions_tensor(iter_domain, target)
                    || collect_read_tensors(body).contains(&target)
                {
                    return true;
                }
            }
            Statement::ParFor { axes, body, .. } => {
                if axes
                    .iter()
                    .any(|a| iter_domain_mentions_tensor(a, target))
                    || block_has_non_pointwise_read(body, target)
                {
                    return true;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_non_pointwise_read(then_block, target)
                    || block_has_non_pointwise_read(else_block, target)
                {
                    return true;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if collect_read_tensors(cond_block).contains(&target)
                    || collect_read_tensors(body).contains(&target)
                {
                    return true;
                }
            }
            Statement::Scan { .. } | Statement::Repack { .. } => {
                let mut refs = HashSet::new();
                collect_all_referenced_tensors_stmt(st, &mut refs);
                if refs.contains(&target) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn collect_written_tensors(block: &ComputationBlock) -> HashSet<TensorId> {
    let mut out = HashSet::new();
    for (_, st) in &block.stmts {
        match st {
            Statement::Store { tensor, .. } => {
                out.insert(*tensor);
            }
            Statement::Repack { dst, .. } => {
                out.insert(*dst);
            }
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                out.extend(collect_written_tensors(body));
            }
            Statement::ReduceByIndex { dst, body, .. } => {
                out.insert(*dst);
                out.extend(collect_written_tensors(body));
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                out.extend(collect_written_tensors(then_block));
                out.extend(collect_written_tensors(else_block));
            }
            Statement::While {
                cond_block, body, ..
            } => {
                out.extend(collect_written_tensors(cond_block));
                out.extend(collect_written_tensors(body));
            }
            Statement::Contract(c) => {
                if let Some(ep) = &c.epilogue {
                    if let Some(t) = ep.output_tensor {
                        out.insert(t);
                    }
                    out.extend(collect_written_tensors(&ep.body));
                }
            }
            Statement::Reduce { outputs, .. } => {
                for o in outputs {
                    if let ReduceOutput::Tensor { dst, .. } = o {
                        out.insert(*dst);
                    }
                }
            }
            Statement::Scan {
                state_out,
                tape_outputs,
                checkpoints,
                ..
            } => {
                for p in state_out {
                    if let RegionParam::Tensor(t) = p {
                        out.insert(*t);
                    }
                }
                for tp in tape_outputs {
                    out.insert(tp.tensor);
                }
                for cp in checkpoints {
                    out.insert(cp.tensor);
                }
            }
            _ => {}
        }
    }
    out
}

fn collect_read_tensors(block: &ComputationBlock) -> HashSet<TensorId> {
    let mut out = HashSet::new();
    for (_, st) in &block.stmts {
        match st {
            Statement::Load { tensor, .. } => {
                out.insert(*tensor);
            }
            Statement::Repack { src, .. } => {
                out.insert(*src);
            }
            Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
                for a in axes {
                    collect_iter_domain_tensors(a, &mut out);
                }
                out.extend(collect_read_tensors(body));
            }
            Statement::ReduceByIndex {
                iter_domain, body, ..
            } => {
                collect_iter_domain_tensors(iter_domain, &mut out);
                out.extend(collect_read_tensors(body));
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                out.extend(collect_read_tensors(then_block));
                out.extend(collect_read_tensors(else_block));
            }
            Statement::While {
                cond_block, body, ..
            } => {
                out.extend(collect_read_tensors(cond_block));
                out.extend(collect_read_tensors(body));
            }
            Statement::Contract(c) => {
                out.insert(c.lhs.tensor);
                out.insert(c.rhs.tensor);
                out.extend(c.lhs.aux_planes.iter().copied());
                out.extend(c.rhs.aux_planes.iter().copied());
                if let Some(t) = c.lhs.input_transform {
                    out.insert(t.source_view);
                }
                if let Some(t) = c.rhs.input_transform {
                    out.insert(t.source_view);
                }
                if let Some(ep) = &c.epilogue {
                    out.extend(collect_read_tensors(&ep.body));
                }
            }
            Statement::Reduce {
                iter_domain,
                law,
                pre_prune_body,
                element_body,
                ..
            } => {
                collect_iter_domain_tensors(iter_domain, &mut out);
                collect_certified_law_read_tensors(law, &mut out);
                if let Some(b) = pre_prune_body {
                    out.extend(collect_read_tensors(b));
                }
                out.extend(collect_read_tensors(element_body));
            }
            Statement::Scan {
                iter_domain,
                law,
                state_in,
                ..
            } => {
                collect_iter_domain_tensors(iter_domain, &mut out);
                for v in state_in {
                    collect_region_value_tensors(v, &mut out);
                }
                match law {
                    RecurrenceLaw::Rank1Affine {
                        q,
                        k,
                        v,
                        decay,
                        beta,
                        ..
                    } => {
                        out.extend([*q, *k, *v, *decay, *beta]);
                    }
                    RecurrenceLaw::DiagonalAffine {
                        decay,
                        input_proj,
                        output_proj,
                        input,
                        ..
                    } => {
                        out.extend([*decay, *input_proj, *output_proj, *input]);
                    }
                    RecurrenceLaw::OrderedStep { step_body, .. } => {
                        out.extend(collect_read_tensors(step_body));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn collect_certified_law_read_tensors(law: &CertifiedLaw, out: &mut HashSet<TensorId>) {
    match law {
        CertifiedLaw::OnlineSoftmaxMerge {
            pv_value_map: Some(pv),
            ..
        } => {
            out.insert(pv.value_tensor);
            out.extend(pv.aux_planes.iter().copied());
        }
        CertifiedLaw::ProductMonoid { components } => {
            for c in components {
                collect_certified_law_read_tensors(c, out);
            }
        }
        _ => {}
    }
}

fn collect_certified_law_all_tensors(law: &CertifiedLaw, out: &mut HashSet<TensorId>) {
    match law {
        CertifiedLaw::OnlineSoftmaxMerge {
            pv_value_map: Some(pv),
            ..
        } => {
            out.insert(pv.value_tensor);
            out.extend(pv.aux_planes.iter().copied());
        }
        CertifiedLaw::ScatterReduce { dst, .. } => {
            out.insert(*dst);
        }
        CertifiedLaw::ProductMonoid { components } => {
            for c in components {
                collect_certified_law_all_tensors(c, out);
            }
        }
        _ => {}
    }
}

fn collect_iter_domain_tensors(dom: &IterationDomain, out: &mut HashSet<TensorId>) {
    match dom {
        IterationDomain::SpanList { ranges_tensor, .. } => {
            out.insert(*ranges_tensor);
        }
        IterationDomain::Chained { segments, .. } => {
            for s in segments {
                collect_iter_domain_tensors(s, out);
            }
        }
        _ => {}
    }
}

fn collect_region_value_tensors(rv: &RegionValue, out: &mut HashSet<TensorId>) {
    match rv {
        RegionValue::Tensor(t) => {
            out.insert(*t);
        }
        RegionValue::Tuple(vs) => {
            for v in vs {
                collect_region_value_tensors(v, out);
            }
        }
        RegionValue::Scalar(_, _) => {}
    }
}

fn collect_all_referenced_tensors_stmt(st: &Statement, out: &mut HashSet<TensorId>) {
    match st {
        Statement::Load { tensor, .. } | Statement::Store { tensor, .. } => {
            out.insert(*tensor);
        }
        Statement::Repack { src, dst, .. } => {
            out.insert(*src);
            out.insert(*dst);
        }
        Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
            for a in axes {
                collect_iter_domain_tensors(a, out);
            }
            for (_, s) in &body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
        }
        Statement::ReduceByIndex {
            iter_domain,
            dst,
            body,
            ..
        } => {
            collect_iter_domain_tensors(iter_domain, out);
            out.insert(*dst);
            for (_, s) in &body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
        }
        Statement::If {
            then_block,
            else_block,
            ..
        } => {
            for (_, s) in &then_block.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
            for (_, s) in &else_block.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
        }
        Statement::While {
            cond_block, body, ..
        } => {
            for (_, s) in &cond_block.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
            for (_, s) in &body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
        }
        Statement::Contract(c) => {
            out.insert(c.lhs.tensor);
            out.insert(c.rhs.tensor);
            out.extend(c.lhs.aux_planes.iter().copied());
            out.extend(c.rhs.aux_planes.iter().copied());
            if let Some(t) = c.lhs.input_transform {
                out.insert(t.source_view);
            }
            if let Some(t) = c.rhs.input_transform {
                out.insert(t.source_view);
            }
            if let Some(ep) = &c.epilogue {
                if let Some(t) = ep.output_tensor {
                    out.insert(t);
                }
                for (_, s) in &ep.body.stmts {
                    collect_all_referenced_tensors_stmt(s, out);
                }
            }
        }
        Statement::Reduce {
            iter_domain,
            law,
            pre_prune_body,
            element_body,
            outputs,
            ..
        } => {
            collect_iter_domain_tensors(iter_domain, out);
            collect_certified_law_all_tensors(law, out);
            for o in outputs {
                if let ReduceOutput::Tensor { dst, .. } = o {
                    out.insert(*dst);
                }
            }
            if let Some(b) = pre_prune_body {
                for (_, s) in &b.stmts {
                    collect_all_referenced_tensors_stmt(s, out);
                }
            }
            for (_, s) in &element_body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
        }
        Statement::Scan {
            iter_domain,
            law,
            state_in,
            state_out,
            tape_outputs,
            checkpoints,
            ..
        } => {
            collect_iter_domain_tensors(iter_domain, out);
            for v in state_in {
                collect_region_value_tensors(v, out);
            }
            for p in state_out {
                if let RegionParam::Tensor(t) = p {
                    out.insert(*t);
                }
            }
            for tp in tape_outputs {
                out.insert(tp.tensor);
            }
            for cp in checkpoints {
                out.insert(cp.tensor);
            }
            match law {
                RecurrenceLaw::Rank1Affine {
                    q,
                    k,
                    v,
                    decay,
                    beta,
                    ..
                } => {
                    out.extend([*q, *k, *v, *decay, *beta]);
                }
                RecurrenceLaw::DiagonalAffine {
                    decay,
                    input_proj,
                    output_proj,
                    input,
                    ..
                } => {
                    out.extend([*decay, *input_proj, *output_proj, *input]);
                }
                RecurrenceLaw::OrderedStep { step_body, .. } => {
                    for (_, s) in &step_body.stmts {
                        collect_all_referenced_tensors_stmt(s, out);
                    }
                }
            }
        }
        Statement::Publish { tensors, .. } => {
            out.extend(tensors.iter().copied());
        }
        Statement::Collective { src, dst, .. } => {
            out.insert(*src);
            out.insert(*dst);
        }
        Statement::RingSignal {
            payload_tensors, ..
        } => {
            out.extend(payload_tensors.iter().copied());
        }
        Statement::RingAwait {
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            ..
        } => {
            out.extend(ready_arm.ready_views.iter().copied());
            for (_, s) in &ready_arm.body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
            for (_, s) in &timed_out_arm.body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
            for (_, s) in &cancelled_arm.body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
        }
        Statement::RingStream {
            item_views,
            item_body,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            ..
        } => {
            out.extend(item_views.iter().copied());
            out.extend(ready_arm.ready_views.iter().copied());
            for (_, s) in &item_body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
            for (_, s) in &ready_arm.body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
            for (_, s) in &timed_out_arm.body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
            for (_, s) in &cancelled_arm.body.stmts {
                collect_all_referenced_tensors_stmt(s, out);
            }
        }
        _ => {}
    }
}

/// Check recursively that every reference to `target` in `block` is a `Statement::Load`
/// with `indices == expected_indices`, counting the total matching loads.
fn verify_all_refs_are_matching_loads(
    block: &ComputationBlock,
    target: TensorId,
    expected_indices: &[PureExpr],
    load_count: &mut usize,
) -> bool {
    for (_, st) in &block.stmts {
        match st {
            Statement::Load {
                tensor, indices, ..
            } if *tensor == target => {
                if indices.as_slice() != expected_indices {
                    return false;
                }
                *load_count += 1;
            }
            Statement::Store { tensor, .. } if *tensor == target => return false,
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                if !verify_all_refs_are_matching_loads(body, target, expected_indices, load_count) {
                    return false;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if !verify_all_refs_are_matching_loads(
                    then_block,
                    target,
                    expected_indices,
                    load_count,
                ) || !verify_all_refs_are_matching_loads(
                    else_block,
                    target,
                    expected_indices,
                    load_count,
                ) {
                    return false;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if !verify_all_refs_are_matching_loads(
                    cond_block,
                    target,
                    expected_indices,
                    load_count,
                ) || !verify_all_refs_are_matching_loads(
                    body,
                    target,
                    expected_indices,
                    load_count,
                ) {
                    return false;
                }
            }
            other => {
                let mut refs = HashSet::new();
                collect_all_referenced_tensors_stmt(other, &mut refs);
                if refs.contains(&target) {
                    return false;
                }
            }
        }
    }
    true
}

fn replace_loads_with_let_in_block(block: &mut ComputationBlock, target: TensorId, value: &PureExpr) {
    for (_, st) in &mut block.stmts {
        match st {
            Statement::Load {
                tensor, dst, dtype, ..
            } if *tensor == target => {
                let d = *dst;
                let dt = *dtype;
                *st = Statement::Let {
                    dst: d,
                    dtype: dt,
                    expr: value.clone(),
                };
            }
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                replace_loads_with_let_in_block(body, target, value);
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                replace_loads_with_let_in_block(then_block, target, value);
                replace_loads_with_let_in_block(else_block, target, value);
            }
            Statement::While {
                cond_block, body, ..
            } => {
                replace_loads_with_let_in_block(cond_block, target, value);
                replace_loads_with_let_in_block(body, target, value);
            }
            _ => {}
        }
    }
}

fn block_has_direct_contract_store_writer(block: &ComputationBlock, target: TensorId) -> bool {
    block.stmts.iter().any(|(_, st)| match st {
        Statement::Contract(spec) => spec
            .epilogue
            .as_ref()
            .is_some_and(|ep| ep.is_direct_terminal_store() && ep.output_tensor == Some(target)),
        _ => false,
    })
}

fn replace_val_in_pure_expr(expr: &mut PureExpr, from: ValId, to: ValId) {
    match expr {
        PureExpr::Val(v) if *v == from => *v = to,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => replace_val_in_pure_expr(arg, from, to),
        PureExpr::Math { args, .. } => {
            for a in args {
                replace_val_in_pure_expr(a, from, to);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            replace_val_in_pure_expr(lhs, from, to);
            replace_val_in_pure_expr(rhs, from, to);
        }
        PureExpr::Fma { a, b, c, .. } => {
            replace_val_in_pure_expr(a, from, to);
            replace_val_in_pure_expr(b, from, to);
            replace_val_in_pure_expr(c, from, to);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            replace_val_in_pure_expr(cond, from, to);
            replace_val_in_pure_expr(then_val, from, to);
            replace_val_in_pure_expr(else_val, from, to);
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
    }
}

/// Scalarize a pointwise wire once, retaining the producer and its storage
/// rounding. Supports both top-level `Statement::Store` producers and (when
/// `allow_contract_direct_store` is enabled) `Statement::Contract` producers
/// whose `spec.epilogue` is a direct terminal store (`is_direct_terminal_store`)
/// to an elided single-consumer scratch tensor. Every reader consumes the same
/// SSA definition, including readers in nested control flow.
fn forward_pointwise_store_to_loads(
    prod_body: &mut ComputationBlock,
    cons_body: &mut ComputationBlock,
    target: TensorId,
    dtype: DType,
    alloc: &mut CanonicalIdAllocator,
    allow_contract_direct_store: bool,
) -> Option<(StmtId, ValId)> {
    let writer_positions: Vec<usize> = prod_body
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, st))| match st {
            Statement::Store { tensor, .. } if *tensor == target => Some(idx),
            Statement::Contract(spec)
                if allow_contract_direct_store
                    && spec.epilogue.as_ref().is_some_and(|ep| {
                        ep.is_direct_terminal_store() && ep.output_tensor == Some(target)
                    }) =>
            {
                Some(idx)
            }
            _ => None,
        })
        .collect();
    if writer_positions.len() != 1 {
        return None;
    }
    let writer_idx = writer_positions[0];
    // Ensure no other statement in `prod_body` references `target`.
    for (idx, (_, st)) in prod_body.stmts.iter().enumerate() {
        if idx == writer_idx {
            continue;
        }
        let mut refs = HashSet::new();
        collect_all_referenced_tensors_stmt(st, &mut refs);
        if refs.contains(&target) {
            return None;
        }
    }

    match &prod_body.stmts[writer_idx].1 {
        Statement::Store { indices, value, .. } => {
            let store_indices = indices.clone();
            let store_value = value.clone();
            let mut load_count = 0usize;
            if !verify_all_refs_are_matching_loads(
                cons_body,
                target,
                &store_indices,
                &mut load_count,
            ) || load_count == 0
            {
                return None;
            }
            let dst = alloc.fresh_val();
            let expr = match dtype {
                DType::F16 | DType::BF16 => PureExpr::RoundTo {
                    arg: Box::new(store_value),
                    repr: seismic_lang::registry::dense(dtype),
                    dtype,
                },
                _ => store_value,
            };
            prod_body.stmts[writer_idx].1 = Statement::Let { dst, dtype, expr };
            replace_loads_with_let_in_block(cons_body, target, &PureExpr::Val(dst));
            Some((prod_body.stmts[writer_idx].0, dst))
        }
        Statement::Contract(spec) => {
            if !allow_contract_direct_store {
                return None;
            }
            // Contraction operands must not also reference `target`.
            if spec.lhs.tensor == target
                || spec.rhs.tensor == target
                || spec.lhs.aux_planes.contains(&target)
                || spec.rhs.aux_planes.contains(&target)
                || spec
                    .lhs
                    .input_transform
                    .is_some_and(|t| t.source_view == target)
                || spec
                    .rhs
                    .input_transform
                    .is_some_and(|t| t.source_view == target)
            {
                return None;
            }
            let ep = spec.epilogue.as_ref()?;
            if !ep.is_direct_terminal_store() || ep.output_tensor != Some(target) {
                return None;
            }
            let (store_sid, Statement::Store { indices, value, .. }) = ep.body.stmts.first()?
            else {
                return None;
            };
            let store_sid = *store_sid;
            let store_indices = indices.clone();
            let mut store_value = value.clone();
            if !spec.outputs.iter().any(|(v, _)| *v == ep.accum_val) {
                if spec.outputs.len() == 1 {
                    replace_val_in_pure_expr(&mut store_value, ep.accum_val, spec.outputs[0].0);
                } else {
                    return None;
                }
            }

            let mut load_count = 0usize;
            if !verify_all_refs_are_matching_loads(
                cons_body,
                target,
                &store_indices,
                &mut load_count,
            ) || load_count == 0
            {
                return None;
            }

            let dst = alloc.fresh_val();
            let expr = match dtype {
                DType::F16 | DType::BF16 => PureExpr::RoundTo {
                    arg: Box::new(store_value),
                    repr: seismic_lang::registry::dense(dtype),
                    dtype,
                },
                _ => store_value,
            };
            if let Statement::Contract(spec_mut) = &mut prod_body.stmts[writer_idx].1 {
                spec_mut.epilogue = None;
            }
            prod_body
                .stmts
                .insert(writer_idx + 1, (store_sid, Statement::Let { dst, dtype, expr }));
            replace_loads_with_let_in_block(cons_body, target, &PureExpr::Val(dst));
            Some((store_sid, dst))
        }
        _ => None,
    }
}

fn is_zero_int_const(expr: &PureExpr) -> bool {
    matches!(
        expr,
        PureExpr::Const(ReferenceScalar::I32(0) | ReferenceScalar::U32(0) | ReferenceScalar::U64(0))
    )
}

fn pure_expr_mentions_any_val(expr: &PureExpr, vals: &HashSet<ValId>) -> bool {
    match expr {
        PureExpr::Val(v) => vals.contains(v),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_mentions_any_val(arg, vals),
        PureExpr::Math { args, .. } => args.iter().any(|a| pure_expr_mentions_any_val(a, vals)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_mentions_any_val(lhs, vals) || pure_expr_mentions_any_val(rhs, vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_mentions_any_val(a, vals)
                || pure_expr_mentions_any_val(b, vals)
                || pure_expr_mentions_any_val(c, vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_mentions_any_val(cond, vals)
                || pure_expr_mentions_any_val(then_val, vals)
                || pure_expr_mentions_any_val(else_val, vals)
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => false,
    }
}

fn check_pointwise_coordinate_indices(
    indices: &[PureExpr],
    extents: &[SymExpr],
    contract_axes: &[(AxisId, SymExpr)],
    forbidden_axis: Option<AxisId>,
    require_all_contract_axes: bool,
    val_equiv: &ValEquiv,
) -> Option<usize> {
    if indices.len() != extents.len() {
        return None;
    }
    let mut matched_axes = HashSet::new();
    for (ix, ext) in indices.iter().zip(extents.iter()) {
        if let PureExpr::Axis(a) = ix {
            if forbidden_axis == Some(*a) {
                return None;
            }
            let Some((_, dom_ext)) = contract_axes.iter().find(|(ca, _)| ca == a) else {
                return None;
            };
            if !val_equiv.sym_equal(dom_ext, ext) || !matched_axes.insert(*a) {
                return None;
            }
        } else if is_zero_int_const(ix) {
            // Strictly proven unit extent — fails closed on SN > 1 or unproven symbolic SN.
            if val_equiv.eval_sym_u64(ext) != Some(1) {
                return None;
            }
        } else {
            // Rejects shifted/cross-column indices (e.g. col + 1), non-zero constants,
            // and unverified indirect expressions.
            return None;
        }
    }
    if require_all_contract_axes && matched_axes.len() != contract_axes.len() {
        return None;
    }
    Some(matched_axes.len())
}

fn collect_let_env(stmts: &[(StmtId, Statement)]) -> HashMap<ValId, PureExpr> {
    let mut env = HashMap::new();
    for (_, st) in stmts {
        if let Statement::Let { dst, expr, .. } = st {
            env.insert(*dst, expr.clone());
        }
    }
    env
}

fn eval_pure_u64_const(
    expr: &PureExpr,
    let_env: &HashMap<ValId, PureExpr>,
    val_equiv: &ValEquiv,
    visited: &mut HashSet<ValId>,
) -> Option<u64> {
    match expr {
        PureExpr::Const(c) => extract_nonneg_int_const(c),
        PureExpr::Val(v) => {
            if let Some(c) = val_equiv.known_const_of(*v) {
                return Some(c);
            }
            if !visited.insert(*v) {
                return None;
            }
            let rhs = let_env.get(v)?;
            let out = eval_pure_u64_const(rhs, let_env, val_equiv, visited);
            visited.remove(v);
            out
        }
        PureExpr::Cast {
            arg,
            from: DType::I32 | DType::U32 | DType::U64,
            to: DType::I32 | DType::U32 | DType::U64,
        } => eval_pure_u64_const(arg, let_env, val_equiv, visited),
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let l = eval_pure_u64_const(lhs, let_env, val_equiv, visited)?;
            let r = eval_pure_u64_const(rhs, let_env, val_equiv, visited)?;
            match op {
                seismic_loop_ir::PureBinaryOp::Add => l.checked_add(r),
                seismic_loop_ir::PureBinaryOp::Sub => l.checked_sub(r),
                seismic_loop_ir::PureBinaryOp::Mul => l.checked_mul(r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn extract_translated_axis_index(
    expr: &PureExpr,
    col_axis: AxisId,
    let_env: &HashMap<ValId, PureExpr>,
    val_equiv: &ValEquiv,
    visited: &mut HashSet<ValId>,
) -> Option<(u64, DType)> {
    match expr {
        PureExpr::Axis(a) if *a == col_axis => Some((0, DType::U32)),
        PureExpr::Val(v) => {
            if !visited.insert(*v) {
                return None;
            }
            let rhs = let_env.get(v)?;
            let out = extract_translated_axis_index(rhs, col_axis, let_env, val_equiv, visited);
            visited.remove(v);
            out
        }
        PureExpr::Cast {
            arg,
            from: DType::I32 | DType::U32 | DType::U64,
            to: DType::I32 | DType::U32 | DType::U64,
        } => extract_translated_axis_index(arg, col_axis, let_env, val_equiv, visited),
        PureExpr::Binary {
            op: seismic_loop_ir::PureBinaryOp::Add,
            lhs,
            rhs,
            dtype: dt @ (DType::U32 | DType::I32),
        } => {
            if let (Some((b1, _)), Some(c)) = (
                extract_translated_axis_index(lhs, col_axis, let_env, val_equiv, visited),
                eval_pure_u64_const(rhs, let_env, val_equiv, visited),
            ) {
                return Some((b1.checked_add(c)?, *dt));
            }
            if let (Some(c), Some((b1, _))) = (
                eval_pure_u64_const(lhs, let_env, val_equiv, visited),
                extract_translated_axis_index(rhs, col_axis, let_env, val_equiv, visited),
            ) {
                return Some((c.checked_add(b1)?, *dt));
            }
            None
        }
        _ => None,
    }
}

fn inline_pure_accum_chain(
    expr: &PureExpr,
    let_env: &HashMap<ValId, PureExpr>,
    accum_val: ValId,
    visited: &mut HashSet<ValId>,
) -> Option<PureExpr> {
    match expr {
        PureExpr::Val(v) if *v == accum_val => Some(PureExpr::Val(accum_val)),
        PureExpr::Val(v) => {
            if !visited.insert(*v) {
                return None;
            }
            let rhs = let_env.get(v)?;
            let out = inline_pure_accum_chain(rhs, let_env, accum_val, visited);
            visited.remove(v);
            out
        }
        PureExpr::Cast { arg, from, to } => {
            let inner = inline_pure_accum_chain(arg, let_env, accum_val, visited)?;
            Some(PureExpr::Cast {
                arg: Box::new(inner),
                from: *from,
                to: *to,
            })
        }
        PureExpr::RoundTo { arg, repr, dtype } => {
            let inner = inline_pure_accum_chain(arg, let_env, accum_val, visited)?;
            Some(PureExpr::RoundTo {
                arg: Box::new(inner),
                repr: *repr,
                dtype: *dtype,
            })
        }
        _ => None,
    }
}

fn resolve_axis_through_lets(
    expr: &PureExpr,
    let_env: &HashMap<ValId, PureExpr>,
    visited: &mut HashSet<ValId>,
) -> Option<AxisId> {
    match expr {
        PureExpr::Axis(a) => Some(*a),
        PureExpr::Val(v) => {
            if !visited.insert(*v) {
                return None;
            }
            let rhs = let_env.get(v)?;
            let out = resolve_axis_through_lets(rhs, let_env, visited);
            visited.remove(v);
            out
        }
        PureExpr::Cast {
            arg,
            from: DType::I32 | DType::U32 | DType::U64,
            to: DType::I32 | DType::U32 | DType::U64,
        } => resolve_axis_through_lets(arg, let_env, visited),
        _ => None,
    }
}

/// Try to fold a single-contraction suffix consisting purely of `Let` bindings
/// (casts/rounds/offset arithmetic) + a terminal `Store` into a single-statement
/// `ContractEpilogue` satisfying `is_direct_terminal_store()` (including proven
/// in-bounds constant-base column translation `base + col` for segmented projections).
#[allow(clippy::too_many_arguments)]
fn try_fold_direct_terminal_store_epilogue(
    spec: &ContractSpec,
    suffix: &[(StmtId, Statement)],
    let_env: &HashMap<ValId, PureExpr>,
    out_tid: TensorId,
    out_view: &PhysicalView,
    contract_axes: &[(AxisId, SymExpr)],
    val_equiv: &ValEquiv,
) -> Option<(StmtId, Vec<PureExpr>, PureExpr)> {
    if suffix
        .iter()
        .take(suffix.len().saturating_sub(1))
        .any(|(_, st)| !matches!(st, Statement::Let { .. }))
    {
        return None;
    }
    let (
        store_sid,
        Statement::Store {
            tensor,
            indices,
            value,
            ..
        },
    ) = suffix.last()?
    else {
        return None;
    };
    if *tensor != out_tid || indices.len() != out_view.extents.len() || indices.len() < 2 {
        return None;
    }
    let accum_val = spec.outputs.first()?.0;
    let mut visited = HashSet::new();
    let inlined_value = inline_pure_accum_chain(value, let_env, accum_val, &mut visited)?;

    let col_axis = spec.n_axes.first()?.axis;
    let col_extent = &spec.n_axes.first()?.extent;
    let (last_idx, prefix_indices) = indices.split_last()?;

    // Verify prefix indices are an exact bijection with the non-column contract axes.
    let mut matched_axes = HashSet::new();
    let mut folded_indices = Vec::with_capacity(indices.len());
    for (ix, ext) in prefix_indices.iter().zip(out_view.extents.iter()) {
        visited.clear();
        let ax = resolve_axis_through_lets(ix, let_env, &mut visited)?;
        if ax == col_axis {
            return None;
        }
        let (_, dom_ext) = contract_axes.iter().find(|(ca, _)| *ca == ax)?;
        if !val_equiv.sym_equal(dom_ext, ext) || !matched_axes.insert(ax) {
            return None;
        }
        folded_indices.push(PureExpr::Axis(ax));
    }

    visited.clear();
    let (base, add_dtype) =
        extract_translated_axis_index(last_idx, col_axis, let_env, val_equiv, &mut visited)?;
    if !matched_axes.insert(col_axis) || matched_axes.len() != contract_axes.len() {
        return None;
    }
    if base == 0 && val_equiv.sym_equal(col_extent, out_view.extents.last()?) {
        folded_indices.push(PureExpr::Axis(col_axis));
    } else {
        // Strict in-bounds constant-base column slice (`out[row, col]` or
        // `out[row, base + col]`), mirroring `ContractColumn::base_in` and failing
        // closed on out-of-bounds or unproven symbolic dimensions.
        if indices.len() != 2
            || out_view.extents.len() != 2
            || out_view.strides[1].simplify() != SymExpr::Const(1)
        {
            return None;
        }
        let width = val_equiv.eval_sym_u64(col_extent)?;
        let pitch = val_equiv.eval_sym_u64(&out_view.extents[1])?;
        let end = base.checked_add(width)?;
        let index_limit = match add_dtype {
            DType::I32 => i32::MAX as u64,
            DType::U32 => u32::MAX as u64,
            _ => return None,
        };
        if width == 0 || end > pitch || end - 1 > index_limit {
            return None;
        }
        if base == 0 {
            folded_indices.push(PureExpr::Axis(col_axis));
        } else {
            let base_const = match add_dtype {
                DType::I32 => PureExpr::Const(ReferenceScalar::I32(i32::try_from(base).ok()?)),
                DType::U32 => PureExpr::Const(ReferenceScalar::U32(u32::try_from(base).ok()?)),
                _ => return None,
            };
            folded_indices.push(PureExpr::Binary {
                op: seismic_loop_ir::PureBinaryOp::Add,
                lhs: Box::new(base_const),
                rhs: Box::new(PureExpr::Axis(col_axis)),
                dtype: add_dtype,
            });
        }
    }

    Some((*store_sid, folded_indices, inlined_value))
}

fn try_absorb_trailing_contract_epilogue(
    par_axes: &[IterationDomain],
    par_body: &mut ComputationBlock,
    root_let_env: &HashMap<ValId, PureExpr>,
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
    alloc: &mut CanonicalIdAllocator,
    work_domains: &mut Vec<WorkDomainRecord>,
) -> bool {
    try_absorb_trailing_contract_epilogue_inner(
        par_axes,
        par_body,
        None,
        root_let_env,
        views,
        val_equiv,
        alloc,
        work_domains,
    )
}

/// Absorb flat, provably compatible trailing pointwise epilogue statements (residual
/// add, bias, scaling, activation, row-gathered residual, direct/translated terminal
/// store, or shared binary/n-ary GLU activation over horizontal sibling contractions)
/// inside a `ParFor` directly into the final preceding `Statement::Contract`'s
/// `ContractSpec.epilogue`.
///
/// When `required_sibling_accums` is `None`, requires a single `Statement::Contract`;
/// when `Some(accums)` (`accums.len() >= 2`), validates all sibling contractions share
/// the exact same input activation and output domain, checks every sibling's operands
/// against `out_storage`, and requires the terminal store to genuinely consume EVERY
/// sibling accumulator.
///
/// Fails closed (returns `false` without mutating `par_body` or `work_domains`) on:
/// - already-attached epilogue or unmatched contraction count,
/// - non-matching parallel vs contraction output axes or mismatched sibling LHS/domain,
/// - unproven or non-unit constant-zero indices (`SN > 1` or unproven symbolic `SN`),
/// - cross-column / shifted / non-injective indexing (e.g. `residual[r, 0, col + 1]`),
/// - any `StorageId` alias between `out` and any contraction input, prologue tensor,
///   or distinct epilogue-read `TensorId` (or non-identical in-place read index),
/// - any non-elementwise control flow or unverified side effects.
#[allow(clippy::too_many_arguments)]
fn try_absorb_trailing_contract_epilogue_inner(
    par_axes: &[IterationDomain],
    par_body: &mut ComputationBlock,
    required_sibling_accums: Option<&[ValId]>,
    root_let_env: &HashMap<ValId, PureExpr>,
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
    alloc: &mut CanonicalIdAllocator,
    work_domains: &mut Vec<WorkDomainRecord>,
) -> bool {
    if !par_body.yields.is_empty() {
        return false;
    }

    let contract_positions: Vec<usize> = par_body
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, st))| matches!(st, Statement::Contract(_)).then_some(idx))
        .collect();
    let expected_contracts = required_sibling_accums.map_or(1, |a| a.len());
    if expected_contracts == 0 || contract_positions.len() != expected_contracts {
        return false;
    }
    let c_idx = *contract_positions.last().unwrap();
    if c_idx + 1 >= par_body.stmts.len() {
        return false;
    }

    let first_spec = match &par_body.stmts[contract_positions[0]].1 {
        Statement::Contract(s) => s,
        _ => unreachable!(),
    };
    let Statement::Contract(spec) = &par_body.stmts[c_idx].1 else {
        unreachable!()
    };

    // Validate every participating contraction's axes & outputs, and for sibling groups
    // verify shared input activation (`lhs`) and exact matching output domain.
    let contract_axes: Vec<(AxisId, SymExpr)> = spec
        .materialized_axes()
        .map(|ca| (ca.axis, ca.extent.clone()))
        .collect();
    for &pos in &contract_positions {
        let Statement::Contract(s) = &par_body.stmts[pos].1 else {
            unreachable!()
        };
        if s.epilogue.is_some()
            || s.outputs.len() != 1
            || s.m_axes.len() != 1
            || s.n_axes.len() != 1
            || s.batch_axes.len() > 1
        {
            return false;
        }
        if contract_positions.len() > 1 {
            if s.lhs.tensor != first_spec.lhs.tensor
                || s.lhs.use_repr != first_spec.lhs.use_repr
                || s.lhs.input_transform != first_spec.lhs.input_transform
                || s.lhs.aux_planes != first_spec.lhs.aux_planes
                || s.k_axes.len() != first_spec.k_axes.len()
                || !s
                    .k_axes
                    .iter()
                    .zip(&first_spec.k_axes)
                    .all(|(k1, k2)| val_equiv.sym_equal(&k1.extent, &k2.extent))
            {
                return false;
            }
            let k_subst: HashMap<AxisId, AxisSubst> = s
                .k_axes
                .iter()
                .zip(&first_spec.k_axes)
                .map(|(k1, k2)| (k1.axis, AxisSubst::Axis(k2.axis)))
                .collect();
            let mut norm_lhs_map = s.lhs.access_map.clone();
            for expr in &mut norm_lhs_map {
                subst_axes_in_pure(expr, &k_subst);
            }
            if norm_lhs_map != first_spec.lhs.access_map {
                return false;
            }
            let s_axes: Vec<(AxisId, SymExpr)> = s
                .materialized_axes()
                .map(|ca| (ca.axis, ca.extent.clone()))
                .collect();
            if s_axes.len() != contract_axes.len()
                || !s_axes.iter().zip(&contract_axes).all(|((a1, e1), (a2, e2))| {
                    a1 == a2 && val_equiv.sym_equal(e1, e2)
                })
            {
                return false;
            }
        }
    }

    let accum_val = spec.outputs[0].0;
    let contract_domain = spec.domain;
    let m_axis = spec.m_axes[0].axis;
    let m_extent = spec.m_axes[0].extent.clone();

    // Verify `par_axes` is an exact canonical 0..end:1 bijection with `spec.materialized_axes()`.
    if par_axes.len() != contract_axes.len() {
        return false;
    }
    let mut matched_par_axes = HashSet::new();
    for dom in par_axes {
        let IterationDomain::Range {
            axis,
            start,
            end,
            step,
        } = dom
        else {
            return false;
        };
        if val_equiv.eval_sym_u64(start) != Some(0) || val_equiv.eval_sym_u64(step) != Some(1) {
            return false;
        }
        let Some((_, c_ext)) = contract_axes.iter().find(|(ca, _)| ca == axis) else {
            return false;
        };
        if !val_equiv.sym_equal(end, c_ext) || !matched_par_axes.insert(*axis) {
            return false;
        }
    }

    let suffix = &par_body.stmts[c_idx + 1..];
    let Some((_, Statement::Store {
        tensor: out_tid,
        indices: store_indices,
        value: store_value,
        ..
    })) = suffix.last()
    else {
        return false;
    };
    let out_tid = *out_tid;

    let Some((out_view, _)) = physical_view_with_role(views, out_tid) else {
        return false;
    };
    if out_view.slab.is_some()
        || !out_view.access.is_mutable()
        || !matches!(
            seismic_lang::registry::representation_info(out_view.repr).kind,
            seismic_lang::registry::RepresentationKind::Dense(
                DType::F32 | DType::F16 | DType::BF16
            )
        )
    {
        return false;
    }
    let out_storage = out_view.storage;

    // Fail closed if `out_storage` aliases ANY participating contraction operand or prologue tensor.
    let tensor_may_alias_out = |tid: TensorId| -> bool {
        match physical_view_with_role(views, tid) {
            Some((v, _)) => v.storage == out_storage,
            None => true,
        }
    };
    for &pos in &contract_positions {
        let Statement::Contract(s) = &par_body.stmts[pos].1 else {
            unreachable!()
        };
        if tensor_may_alias_out(s.lhs.tensor)
            || tensor_may_alias_out(s.rhs.tensor)
            || s.lhs
                .aux_planes
                .iter()
                .chain(s.rhs.aux_planes.iter())
                .any(|&t| tensor_may_alias_out(t))
            || s.lhs
                .input_transform
                .is_some_and(|x| tensor_may_alias_out(x.source_view))
            || s.rhs
                .input_transform
                .is_some_and(|x| tensor_may_alias_out(x.source_view))
        {
            return false;
        }
    }
    let mut prologue_tensors = HashSet::new();
    for (idx, (_, st)) in par_body.stmts[..c_idx].iter().enumerate() {
        if contract_positions.contains(&idx) {
            continue;
        }
        collect_all_referenced_tensors_stmt(st, &mut prologue_tensors);
    }
    if prologue_tensors.iter().any(|&t| tensor_may_alias_out(t)) {
        return false;
    }

    // Fast path for single-contraction pure direct terminal store (including proven
    // in-bounds constant-base column translation like `out[row, base + col] = A(sum)`):
    // produces a single-statement `ContractEpilogue` with `is_direct_terminal_store() == true`.
    if contract_positions.len() == 1 {
        let mut let_env = root_let_env.clone();
        for (_, st) in &par_body.stmts[..c_idx] {
            if let Statement::Let { dst, expr, .. } = st {
                let_env.insert(*dst, expr.clone());
            }
        }
        for (_, st) in &suffix[..suffix.len() - 1] {
            if let Statement::Let { dst, expr, .. } = st {
                let_env.insert(*dst, expr.clone());
            }
        }
        if let Some((store_sid, folded_indices, inlined_value)) =
            try_fold_direct_terminal_store_epilogue(
                spec,
                suffix,
                &let_env,
                out_tid,
                out_view,
                &contract_axes,
                val_equiv,
            )
        {
            let ep_scope = alloc.fresh_scope();
            let ep_domain = alloc.fresh_domain();
            work_domains.push(WorkDomainRecord {
                id: ep_domain,
                kind: seismic_loop_ir::WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: seismic_loop_ir::WorkDomainStatus::Unassigned,
            });
            for wd in work_domains.iter_mut() {
                if wd.id == contract_domain {
                    wd.has_observable_side_effect = true;
                }
            }
            par_body.stmts.truncate(c_idx + 1);
            let Statement::Contract(spec_mut) = &mut par_body.stmts[c_idx].1 else {
                unreachable!()
            };
            spec_mut.epilogue = Some(ContractEpilogue {
                accum_val,
                body: ComputationBlock {
                    scope: ep_scope,
                    domain: ep_domain,
                    params: Vec::new(),
                    stmts: vec![(
                        store_sid,
                        Statement::Store {
                            scope: ep_scope,
                            tensor: out_tid,
                            indices: folded_indices,
                            value: inlined_value,
                        },
                    )],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
                output_tensor: Some(out_tid),
            });
            return true;
        }
    }

    // Prove exact bijective output projection onto `out_view.extents`.
    if check_pointwise_coordinate_indices(
        store_indices,
        &out_view.extents,
        &contract_axes,
        None,
        true,
        val_equiv,
    )
    .is_none()
    {
        return false;
    }

    // Collect proved 1D row-selector loads from prologue statements (`out_rows[row]`).
    let mut row_index_vals = HashSet::new();
    for (_, st) in &par_body.stmts[..c_idx] {
        match st {
            Statement::Load {
                dst,
                tensor,
                indices,
                dtype: DType::U32 | DType::I32 | DType::U64,
                component: None,
                ..
            } if indices.as_slice() == [PureExpr::Axis(m_axis)] => {
                if let Some((v, _)) = physical_view_with_role(views, *tensor) {
                    if v.slab.is_none()
                        && v.extents.len() == 1
                        && val_equiv.sym_equal(&v.extents[0], &m_extent)
                    {
                        row_index_vals.insert(*dst);
                    }
                }
            }
            Statement::Let { dst, expr, .. } => {
                if seismic_loop_ir::compute::access::unwrap_int_val(expr)
                    .is_some_and(|v| row_index_vals.contains(&v))
                {
                    row_index_vals.insert(*dst);
                }
            }
            _ => {}
        }
    }

    // Track transitive dependency on EVERY required contraction accumulator (including
    // forwarded `Let`s between sibling contractions `c_0..c_{N-2}` and `c_{N-1}`).
    let required_seeds: Vec<ValId> = match required_sibling_accums {
        Some(accums) => accums.to_vec(),
        None => vec![accum_val],
    };
    let mut depends_per_accum: Vec<HashSet<ValId>> = required_seeds
        .iter()
        .map(|&v| HashSet::from([v]))
        .collect();
    for (_, st) in &par_body.stmts[..c_idx] {
        match st {
            Statement::Let { dst, expr, .. } => {
                for dep in &mut depends_per_accum {
                    if pure_expr_mentions_any_val(expr, dep) {
                        dep.insert(*dst);
                    }
                }
            }
            Statement::DivRem { dst, lhs, rhs, .. } => {
                for dep in &mut depends_per_accum {
                    if pure_expr_mentions_any_val(lhs, dep) || pure_expr_mentions_any_val(rhs, dep)
                    {
                        dep.insert(*dst);
                    }
                }
            }
            _ => {}
        }
    }

    // Validate every non-terminal statement in `suffix`: strictly flat, pure pointwise
    // arithmetic and proved direct/broadcast/row-gathered dense loads with zero aliasing
    // against `out_storage` and zero side effects.
    for (_, st) in &suffix[..suffix.len() - 1] {
        match st {
            Statement::Let { dst, expr, .. } => {
                if seismic_loop_ir::compute::access::unwrap_int_val(expr)
                    .is_some_and(|v| row_index_vals.contains(&v))
                {
                    row_index_vals.insert(*dst);
                }
                for dep in &mut depends_per_accum {
                    if pure_expr_mentions_any_val(expr, dep) {
                        dep.insert(*dst);
                    }
                }
            }
            Statement::DivRem { dst, lhs, rhs, .. } => {
                for dep in &mut depends_per_accum {
                    if pure_expr_mentions_any_val(lhs, dep) || pure_expr_mentions_any_val(rhs, dep)
                    {
                        dep.insert(*dst);
                    }
                }
            }
            Statement::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                if component.is_some() {
                    return false;
                }
                let Some((src_view, _)) = physical_view_with_role(views, *tensor) else {
                    return false;
                };
                if src_view.slab.is_some()
                    || src_view.decoded_dtype != *dtype
                    || !matches!(
                        seismic_lang::registry::representation_info(src_view.repr).kind,
                        seismic_lang::registry::RepresentationKind::Dense(_)
                    )
                {
                    return false;
                }
                // Distinct TensorId aliasing `out`'s StorageId MUST fail closed;
                // true in-place read of `out` is legal ONLY at the exact store index.
                if *tensor != out_tid && src_view.storage == out_storage {
                    return false;
                }
                if *tensor == out_tid && indices.as_slice() != store_indices.as_slice() {
                    return false;
                }

                // Pattern A: direct / broadcast / proven unit-zero coordinates.
                if check_pointwise_coordinate_indices(
                    indices,
                    &src_view.extents,
                    &contract_axes,
                    None,
                    false,
                    val_equiv,
                )
                .is_some()
                {
                    if matches!(dtype, DType::U32 | DType::I32 | DType::U64)
                        && indices.as_slice() == [PureExpr::Axis(m_axis)]
                    {
                        row_index_vals.insert(*dst);
                    }
                    continue;
                }

                // Pattern B: row-gathered direct trailing coordinates (e.g. `residual[out_rows[row], 0, col]`).
                let row_gather_ok = indices.len() == src_view.extents.len()
                    && indices.len() >= 2
                    && seismic_loop_ir::compute::access::unwrap_int_val(&indices[0])
                        .is_some_and(|v| row_index_vals.contains(&v))
                    && check_pointwise_coordinate_indices(
                        &indices[1..],
                        &src_view.extents[1..],
                        &contract_axes,
                        Some(m_axis),
                        false,
                        val_equiv,
                    )
                    .is_some_and(|matched| matched >= 1);
                if !row_gather_ok {
                    return false;
                }
            }
            _ => return false,
        }
    }

    // Require the terminal store to genuinely consume EVERY required contraction accumulator.
    if !depends_per_accum
        .iter()
        .all(|dep| pure_expr_mentions_any_val(store_value, dep))
    {
        return false;
    }

    // Commit absorption into `ContractSpec.epilogue`.
    let ep_scope = alloc.fresh_scope();
    let ep_domain = alloc.fresh_domain();
    work_domains.push(WorkDomainRecord {
        id: ep_domain,
        kind: seismic_loop_ir::WorkDomainKind::StraightLine,
        has_observable_side_effect: true,
        status: seismic_loop_ir::WorkDomainStatus::Unassigned,
    });
    for wd in work_domains.iter_mut() {
        if wd.id == contract_domain {
            wd.has_observable_side_effect = true;
        }
    }

    let mut ep_stmts = par_body.stmts.split_off(c_idx + 1);
    for (_, st) in &mut ep_stmts {
        match st {
            Statement::Load { scope, .. } | Statement::Store { scope, .. } => *scope = ep_scope,
            _ => {}
        }
    }

    let Statement::Contract(spec_mut) = &mut par_body.stmts[c_idx].1 else {
        unreachable!()
    };
    spec_mut.epilogue = Some(ContractEpilogue {
        accum_val,
        body: ComputationBlock {
            scope: ep_scope,
            domain: ep_domain,
            params: Vec::new(),
            stmts: ep_stmts,
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        output_tensor: Some(out_tid),
    });
    true
}

/// Atomically forward 1 or more direct-terminal-store `Statement::Contract` scratch
/// outputs (single contraction OR horizontal sibling contractions sharing an input
/// activation + matched output domain) into `cons_body` and absorb the merged
/// trailing pointwise epilogue. Rolls back completely on any failure.
#[allow(clippy::too_many_arguments)]
fn try_forward_and_absorb_contracts(
    target_axes: &[IterationDomain],
    target_body: &mut ComputationBlock,
    cons_body: &ComputationBlock,
    contract_candidates: &[(TensorId, DType)],
    root_let_env: &HashMap<ValId, PureExpr>,
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
    alloc: &mut CanonicalIdAllocator,
    work_domains: &mut Vec<WorkDomainRecord>,
) -> Option<Vec<(TensorId, StmtId, ValId)>> {
    let mut trial_prod = target_body.clone();
    let mut trial_cons = cons_body.clone();
    let mut trial_alloc = alloc.clone();
    let mut trial_domains = work_domains.clone();

    let mut forwarded = Vec::with_capacity(contract_candidates.len());
    let mut sibling_accums = Vec::with_capacity(contract_candidates.len());
    for &(tid, dtype) in contract_candidates {
        let accum_val = trial_prod.stmts.iter().find_map(|(_, st)| match st {
            Statement::Contract(spec)
                if spec.epilogue.as_ref().is_some_and(|ep| {
                    ep.is_direct_terminal_store() && ep.output_tensor == Some(tid)
                }) =>
            {
                spec.outputs.first().map(|(v, _)| *v)
            }
            _ => None,
        })?;
        let (sid, val) = forward_pointwise_store_to_loads(
            &mut trial_prod,
            &mut trial_cons,
            tid,
            dtype,
            &mut trial_alloc,
            true,
        )?;
        forwarded.push((tid, sid, val));
        sibling_accums.push(accum_val);
    }

    trial_prod.stmts.extend(trial_cons.stmts);
    let required_opt = (sibling_accums.len() > 1).then_some(sibling_accums.as_slice());
    if !try_absorb_trailing_contract_epilogue_inner(
        target_axes,
        &mut trial_prod,
        required_opt,
        root_let_env,
        views,
        val_equiv,
        &mut trial_alloc,
        &mut trial_domains,
    ) {
        return None;
    }

    *target_body = trial_prod;
    *alloc = trial_alloc;
    *work_domains = trial_domains;
    Some(forwarded)
}

/// Typed multi-accumulator epilogue descriptor for 1 or more horizontal sibling
/// `Statement::Contract`s sharing an enclosing `ParFor` (e.g. `dense_expand`'s
/// `gate + up -> SiLU(gate) * up`).
///
/// Single-accumulator epilogues (`accum_vals.len() == 1`) are the base case of
/// this exact same type — zero parallel paths.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledContractEpilogue {
    /// Statement indices of the coupled `Statement::Contract` siblings inside
    /// the enclosing `ParFor` body (in execution order; the last owns `epilogue`).
    pub contract_stmt_indices: Vec<usize>,
    /// Ordered live accumulator `ValId`s (`accum_vals.len() == contract_stmt_indices.len()`),
    /// with `*accum_vals.last().unwrap() == epilogue.accum_val`.
    pub accum_vals: Vec<ValId>,
    /// Destination tensor written by the coupled epilogue, if materialized directly.
    pub output_tensor: Option<TensorId>,
}

impl CoupledContractEpilogue {
    /// Returns `true` when 2 or more horizontal sibling contractions feed one
    /// shared multi-accumulator epilogue (e.g. SwiGLU / GeGLU `dense_expand`).
    pub fn is_multi_accum(&self) -> bool {
        self.accum_vals.len() > 1
    }
}

/// Extract a validated [`CoupledContractEpilogue`] from a `ParFor` body whose
/// final `Statement::Contract` owns an absorbed `ContractEpilogue` consuming
/// all preceding sibling contraction accumulators in the same `ParFor`.
///
/// Returns `None` if there is no absorbed epilogue or if any sibling
/// contraction violates shared-activation / matched-domain coupling.
pub fn extract_coupled_contract_epilogue(
    par_body: &ComputationBlock,
    val_equiv: &ValEquiv,
) -> Option<CoupledContractEpilogue> {
    let contract_positions: Vec<usize> = par_body
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, st))| matches!(st, Statement::Contract(_)).then_some(idx))
        .collect();
    let &last_idx = contract_positions.last()?;
    let Statement::Contract(last_spec) = &par_body.stmts[last_idx].1 else {
        return None;
    };
    let ep = last_spec.epilogue.as_ref()?;
    let first_spec = match &par_body.stmts[contract_positions[0]].1 {
        Statement::Contract(s) => s,
        _ => return None,
    };
    let mut accum_vals = Vec::with_capacity(contract_positions.len());
    for (ord, &pos) in contract_positions.iter().enumerate() {
        let Statement::Contract(s) = &par_body.stmts[pos].1 else {
            return None;
        };
        if s.outputs.len() != 1 {
            return None;
        }
        let is_last = ord + 1 == contract_positions.len();
        if !is_last && s.epilogue.is_some() {
            return None;
        }
        if contract_positions.len() > 1 {
            if s.lhs.tensor != first_spec.lhs.tensor
                || s.lhs.use_repr != first_spec.lhs.use_repr
                || s.lhs.input_transform != first_spec.lhs.input_transform
                || s.lhs.aux_planes != first_spec.lhs.aux_planes
                || s.k_axes.len() != first_spec.k_axes.len()
                || !s
                    .k_axes
                    .iter()
                    .zip(&first_spec.k_axes)
                    .all(|(k1, k2)| val_equiv.sym_equal(&k1.extent, &k2.extent))
            {
                return None;
            }
            let s_axes: Vec<(AxisId, &SymExpr)> = s
                .materialized_axes()
                .map(|ca| (ca.axis, &ca.extent))
                .collect();
            let first_axes: Vec<(AxisId, &SymExpr)> = first_spec
                .materialized_axes()
                .map(|ca| (ca.axis, &ca.extent))
                .collect();
            if s_axes.len() != first_axes.len()
                || !s_axes
                    .iter()
                    .zip(&first_axes)
                    .all(|((a1, e1), (a2, e2))| a1 == a2 && val_equiv.sym_equal(e1, e2))
            {
                return None;
            }
        }
        accum_vals.push(s.outputs[0].0);
    }
    if *accum_vals.last()? != ep.accum_val {
        return None;
    }
    // Verify every sibling accumulator is genuinely referenced inside `ep.body`
    // (either directly or transitively via `Let`/`DivRem` in `par_body` / `ep.body`).
    let mut deps: Vec<HashSet<ValId>> = accum_vals.iter().map(|&v| HashSet::from([v])).collect();
    for (_, st) in par_body.stmts[..last_idx].iter().chain(ep.body.stmts.iter()) {
        match st {
            Statement::Let { dst, expr, .. } => {
                for dep in &mut deps {
                    if pure_expr_mentions_any_val(expr, dep) {
                        dep.insert(*dst);
                    }
                }
            }
            Statement::DivRem { dst, lhs, rhs, .. } => {
                for dep in &mut deps {
                    if pure_expr_mentions_any_val(lhs, dep) || pure_expr_mentions_any_val(rhs, dep)
                    {
                        dep.insert(*dst);
                    }
                }
            }
            _ => {}
        }
    }
    let Some((_, Statement::Store { value: store_val, .. })) = ep.body.stmts.last() else {
        return None;
    };
    if !deps.iter().all(|dep| pure_expr_mentions_any_val(store_val, dep)) {
        return None;
    }
    Some(CoupledContractEpilogue {
        contract_stmt_indices: contract_positions,
        accum_vals,
        output_tensor: ep.output_tensor,
    })
}

/// Absorb trailing epilogues (including proven in-bounds constant-base column slices
/// like `gated_delta_project`'s `out[row, base + col] = A(sum)`) on standalone
/// top-level `Statement::ParFor` contractions.
fn absorb_standalone_contract_epilogues(
    stmts: &mut [(StmtId, Statement)],
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
    alloc: &mut CanonicalIdAllocator,
    work_domains: &mut Vec<WorkDomainRecord>,
) {
    let mut root_let_env = HashMap::new();
    for (_, st) in stmts.iter_mut() {
        match st {
            Statement::Let { dst, expr, .. } => {
                root_let_env.insert(*dst, expr.clone());
            }
            Statement::ParFor { axes, body, .. } => {
                let _ = try_absorb_trailing_contract_epilogue(
                    axes,
                    body,
                    &root_let_env,
                    views,
                    val_equiv,
                    alloc,
                    work_domains,
                );
            }
            _ => {}
        }
    }
}

fn stmt_has_reorder_barrier(stmt: &Statement) -> bool {
    match stmt {
        Statement::Publish { .. }
        | Statement::Collective { .. }
        | Statement::RingSignal { .. }
        | Statement::RingAwait { .. }
        | Statement::RingStream { .. }
        | Statement::RingPeek { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. }
        | Statement::Return { .. }
        | Statement::Check { .. }
        | Statement::Scan { .. }
        | Statement::While { .. }
        | Statement::ReduceByIndex { .. }
        | Statement::Repack { .. }
        | Statement::Reduce { .. } => true,
        Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
            body.stmts.iter().any(|(_, s)| stmt_has_reorder_barrier(s))
        }
        Statement::If {
            then_block,
            else_block,
            ..
        } => {
            then_block.stmts.iter().any(|(_, s)| stmt_has_reorder_barrier(s))
                || else_block.stmts.iter().any(|(_, s)| stmt_has_reorder_barrier(s))
        }
        Statement::Contract(spec) => spec
            .epilogue
            .as_ref()
            .is_some_and(|ep| ep.body.stmts.iter().any(|(_, s)| stmt_has_reorder_barrier(s))),
        Statement::Let { .. }
        | Statement::DivRem { .. }
        | Statement::Load { .. }
        | Statement::Store { .. } => false,
    }
}

fn collect_stmt_rw_tensors(
    stmt: &Statement,
    reads: &mut HashSet<TensorId>,
    writes: &mut HashSet<TensorId>,
) {
    let tmp_block = ComputationBlock {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts: vec![(StmtId(0), stmt.clone())],
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    reads.extend(collect_read_tensors(&tmp_block));
    writes.extend(collect_written_tensors(&tmp_block));
}

fn collect_pure_vals_in_expr(expr: &PureExpr, out: &mut HashSet<ValId>) {
    match expr {
        PureExpr::Val(v) => {
            out.insert(*v);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_pure_vals_in_expr(arg, out),
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_vals_in_expr(a, out);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_vals_in_expr(lhs, out);
            collect_pure_vals_in_expr(rhs, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_vals_in_expr(a, out);
            collect_pure_vals_in_expr(b, out);
            collect_pure_vals_in_expr(c, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_vals_in_expr(cond, out);
            collect_pure_vals_in_expr(then_val, out);
            collect_pure_vals_in_expr(else_val, out);
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
    }
}

fn collect_sym_vals(expr: &SymExpr, out: &mut HashSet<ValId>) {
    match expr {
        SymExpr::Param(v) => {
            out.insert(*v);
        }
        SymExpr::Add(l, r)
        | SymExpr::Sub(l, r)
        | SymExpr::Mul(l, r)
        | SymExpr::FloorDiv(l, r)
        | SymExpr::CeilDiv(l, r)
        | SymExpr::Max(l, r)
        | SymExpr::Min(l, r) => {
            collect_sym_vals(l, out);
            collect_sym_vals(r, out);
        }
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
    }
}

fn collect_iter_domain_vals(dom: &IterationDomain, out: &mut HashSet<ValId>) {
    match dom {
        IterationDomain::Range {
            start, end, step, ..
        } => {
            collect_sym_vals(start, out);
            collect_sym_vals(end, out);
            collect_sym_vals(step, out);
        }
        IterationDomain::RaggedRange { start, end, .. } => {
            collect_pure_vals_in_expr(start, out);
            collect_pure_vals_in_expr(end, out);
        }
        IterationDomain::SpanList {
            outer_indices,
            span_count,
            ..
        } => {
            for e in outer_indices {
                collect_pure_vals_in_expr(e, out);
            }
            collect_sym_vals(span_count, out);
        }
        IterationDomain::Chained { segments, .. } => {
            for s in segments {
                collect_iter_domain_vals(s, out);
            }
        }
    }
}

fn collect_region_value_vals(val: &RegionValue, out: &mut HashSet<ValId>) {
    match val {
        RegionValue::Scalar(e, _) => collect_pure_vals_in_expr(e, out),
        RegionValue::Tensor(_) => {}
        RegionValue::Tuple(items) => {
            for item in items {
                collect_region_value_vals(item, out);
            }
        }
    }
}

fn collect_block_used_vals(block: &ComputationBlock, out: &mut HashSet<ValId>) {
    for (_, s) in &block.stmts {
        collect_stmt_used_vals(s, out);
    }
    for y in &block.yields {
        collect_region_value_vals(y, out);
    }
}

fn collect_stmt_used_vals(stmt: &Statement, out: &mut HashSet<ValId>) {
    match stmt {
        Statement::Let { expr, .. } => collect_pure_vals_in_expr(expr, out),
        Statement::DivRem { lhs, rhs, .. } => {
            collect_pure_vals_in_expr(lhs, out);
            collect_pure_vals_in_expr(rhs, out);
        }
        Statement::Load { indices, .. } => {
            for ix in indices {
                collect_pure_vals_in_expr(ix, out);
            }
        }
        Statement::Store { indices, value, .. } => {
            for ix in indices {
                collect_pure_vals_in_expr(ix, out);
            }
            collect_pure_vals_in_expr(value, out);
        }
        Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
            for a in axes {
                collect_iter_domain_vals(a, out);
            }
            collect_block_used_vals(body, out);
        }
        Statement::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            collect_pure_vals_in_expr(cond, out);
            collect_block_used_vals(then_block, out);
            collect_block_used_vals(else_block, out);
            for (_, t, e) in joins {
                collect_region_value_vals(t, out);
                collect_region_value_vals(e, out);
            }
        }
        Statement::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            collect_block_used_vals(cond_block, out);
            collect_pure_vals_in_expr(cond, out);
            for (_, _, init, next) in carries {
                collect_pure_vals_in_expr(init, out);
                collect_pure_vals_in_expr(next, out);
            }
            collect_block_used_vals(body, out);
        }
        Statement::Check { cond, .. } => collect_pure_vals_in_expr(cond, out),
        Statement::Return { value } => collect_region_value_vals(value, out),
        Statement::ReduceByIndex {
            iter_domain, body, ..
        } => {
            collect_iter_domain_vals(iter_domain, out);
            collect_block_used_vals(body, out);
        }
        Statement::Contract(spec) => {
            for ax in spec.materialized_axes().chain(&spec.k_axes) {
                collect_sym_vals(&ax.extent, out);
            }
            for e in spec.lhs.access_map.iter().chain(&spec.rhs.access_map) {
                collect_pure_vals_in_expr(e, out);
            }
            if let Some(ep) = &spec.epilogue {
                collect_block_used_vals(&ep.body, out);
            }
        }
        Statement::Reduce {
            iter_domain,
            pre_prune_body,
            element_body,
            ..
        } => {
            collect_iter_domain_vals(iter_domain, out);
            if let Some(b) = pre_prune_body {
                collect_block_used_vals(b, out);
            }
            collect_block_used_vals(element_body, out);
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
            collect_iter_domain_vals(iter_domain, out);
            match law {
                seismic_loop_ir::compute::RecurrenceLaw::Rank1Affine {
                    key_dim, value_dim, ..
                } => {
                    collect_sym_vals(key_dim, out);
                    collect_sym_vals(value_dim, out);
                }
                seismic_loop_ir::compute::RecurrenceLaw::DiagonalAffine {
                    state_dim,
                    channel_dim,
                    ..
                } => {
                    collect_sym_vals(state_dim, out);
                    collect_sym_vals(channel_dim, out);
                }
                seismic_loop_ir::compute::RecurrenceLaw::OrderedStep { step_body, .. } => {
                    collect_block_used_vals(step_body, out);
                }
            }
            if let Some(reset) = segment_reset {
                collect_pure_vals_in_expr(reset, out);
            }
            for v in state_in {
                collect_region_value_vals(v, out);
            }
            for tape in tape_outputs {
                for ix in &tape.indices {
                    collect_pure_vals_in_expr(ix, out);
                }
            }
            for cp in checkpoints {
                if let Some(stride) = &cp.stride_steps {
                    collect_sym_vals(stride, out);
                }
            }
        }
        Statement::Repack {
            src_batch_indices,
            src_byte_offset,
            dst_batch_indices,
            row_unit,
            k_unit,
            ..
        } => {
            for e in src_batch_indices.iter().chain(dst_batch_indices) {
                collect_pure_vals_in_expr(e, out);
            }
            if let Some(e) = src_byte_offset {
                collect_pure_vals_in_expr(e, out);
            }
            if let Some(e) = row_unit {
                collect_pure_vals_in_expr(e, out);
            }
            collect_pure_vals_in_expr(k_unit, out);
        }
        Statement::Publish { .. }
        | Statement::RingRetire { .. }
        | Statement::RingDrain { .. } => {}
        Statement::Collective {
            elem_count,
            peer_rank,
            ..
        } => {
            collect_sym_vals(elem_count, out);
            if let Some(peer) = peer_rank {
                collect_pure_vals_in_expr(peer, out);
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
            collect_pure_vals_in_expr(record, out);
            collect_pure_vals_in_expr(lane, out);
            collect_pure_vals_in_expr(epoch, out);
        }
        Statement::RingAwait {
            timeout_cycles,
            ready_arm,
            timed_out_arm,
            cancelled_arm,
            joins,
            ..
        } => {
            if let Some(t) = timeout_cycles {
                collect_pure_vals_in_expr(t, out);
            }
            collect_block_used_vals(&ready_arm.body, out);
            collect_block_used_vals(&timed_out_arm.body, out);
            collect_block_used_vals(&cancelled_arm.body, out);
            for (_, r, to, c) in joins {
                collect_region_value_vals(r, out);
                collect_region_value_vals(to, out);
                collect_region_value_vals(c, out);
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
            collect_sym_vals(item_count, out);
            collect_block_used_vals(item_body, out);
            collect_block_used_vals(&ready_arm.body, out);
            collect_block_used_vals(&timed_out_arm.body, out);
            collect_block_used_vals(&cancelled_arm.body, out);
            for (_, r, to, c) in joins {
                collect_region_value_vals(r, out);
                collect_region_value_vals(to, out);
                collect_region_value_vals(c, out);
            }
        }
    }
}

fn stmt_defined_top_val(stmt: &Statement) -> Option<ValId> {
    match stmt {
        Statement::Let { dst, .. }
        | Statement::DivRem { dst, .. }
        | Statement::Load { dst, .. } => Some(*dst),
        _ => None,
    }
}

/// Strictly fail-closed check that `earlier` and `later` have zero RAW/WAR/WAW
/// tensor or `StorageId` hazards, zero SSA dependencies, and zero ordering/sync
/// barriers, so `later` can safely move ahead of `earlier`.
fn stmts_hazard_free_for_reorder(earlier: &Statement, later: &Statement, views: &[ViewDecl]) -> bool {
    if stmt_has_reorder_barrier(earlier) || stmt_has_reorder_barrier(later) {
        return false;
    }
    if let Some(def_v) = stmt_defined_top_val(earlier) {
        let mut later_uses = HashSet::new();
        collect_stmt_used_vals(later, &mut later_uses);
        if later_uses.contains(&def_v) {
            return false;
        }
    }
    let mut e_reads = HashSet::new();
    let mut e_writes = HashSet::new();
    collect_stmt_rw_tensors(earlier, &mut e_reads, &mut e_writes);
    let mut l_reads = HashSet::new();
    let mut l_writes = HashSet::new();
    collect_stmt_rw_tensors(later, &mut l_reads, &mut l_writes);

    let has_hazard = !e_writes.is_disjoint(&l_reads)
        || !e_reads.is_disjoint(&l_writes)
        || !e_writes.is_disjoint(&l_writes)
        || storages_may_overlap(views, &e_writes, &l_reads)
        || storages_may_overlap(views, &e_reads, &l_writes)
        || storages_may_overlap(views, &e_writes, &l_writes);
    !has_hazard
}

/// Check whether `stmt` is a `ParFor` that unconditionally overwrites every element
/// of `target` (direct full-domain projection with zero enclosing `If`/`While`/`SeqFor`
/// guards around the store).
fn par_for_unconditionally_overwrites_full_tensor(
    stmt: &Statement,
    target: TensorId,
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
) -> bool {
    let Some((target_view, _)) = physical_view_with_role(views, target) else {
        return false;
    };
    fn walk(
        st: &Statement,
        target: TensorId,
        target_extents: &[SymExpr],
        active_axes: &mut Vec<(AxisId, SymExpr)>,
        val_equiv: &ValEquiv,
    ) -> bool {
        let Statement::ParFor { axes, body, .. } = st else {
            return false;
        };
        let saved = active_axes.len();
        for dom in axes {
            let IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } = dom
            else {
                active_axes.truncate(saved);
                return false;
            };
            if val_equiv.eval_sym_u64(start) != Some(0) || val_equiv.eval_sym_u64(step) != Some(1) {
                active_axes.truncate(saved);
                return false;
            }
            active_axes.push((*axis, end.clone()));
        }
        let mut covered = false;
        for (_, inner) in &body.stmts {
            match inner {
                Statement::Store {
                    tensor, indices, ..
                } if *tensor == target => {
                    if check_pointwise_coordinate_indices(
                        indices,
                        target_extents,
                        active_axes,
                        None,
                        true,
                        val_equiv,
                    )
                    .is_some()
                    {
                        covered = true;
                        break;
                    }
                }
                Statement::ParFor { .. } => {
                    if walk(inner, target, target_extents, active_axes, val_equiv) {
                        covered = true;
                        break;
                    }
                }
                _ => {}
            }
        }
        active_axes.truncate(saved);
        covered
    }
    let mut axes = Vec::new();
    walk(stmt, target, &target_view.extents, &mut axes, val_equiv)
}

/// Eliminate pure top-level `ParFor` scratch initializations (e.g. `par for ... { 0.0 }`)
/// whose ONLY writes target unaliased region-local `TensorRole::Scratch` tensors that
/// are unconditionally overwritten in full before ANY read or sync/protocol barrier.
fn eliminate_dead_scratch_init_par_fors(
    stmts: &mut Vec<(StmtId, Statement)>,
    local_scratches: &[TensorId],
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
) {
    let local_set: HashSet<TensorId> = local_scratches.iter().copied().collect();
    let mut i = 0;
    while i < stmts.len() {
        let is_pure_scratch_init = match &stmts[i].1 {
            Statement::ParFor { body, .. }
                if !block_has_sync_or_protocol_stmt(body)
                    && !block_contains_contract(body)
                    && !block_has_complex_control_for_indep_merge(body) =>
            {
                let written = collect_written_tensors(body);
                if written.is_empty() {
                    None
                } else if written.iter().all(|t| {
                    local_set.contains(t)
                        && physical_view_with_role(views, *t).is_some_and(|(pv, role)| {
                            role == TensorRole::Scratch
                                && !storage_is_shared_by_distinct_tensor(views, *t, pv.storage)
                        })
                }) {
                    Some(written)
                } else {
                    None
                }
            }
            _ => None,
        };
        let Some(mut pending) = is_pure_scratch_init else {
            i += 1;
            continue;
        };

        let mut dead = false;
        for (_, later) in &stmts[i + 1..] {
            // Pure scalar `Check` reads/writes no tensors and cannot observe an unaliased
            // region-local `TensorRole::Scratch` before its unconditional full overwrite.
            if !matches!(later, Statement::Check { .. }) && stmt_has_reorder_barrier(later) {
                break;
            }
            let mut l_reads = HashSet::new();
            let mut l_writes = HashSet::new();
            collect_stmt_rw_tensors(later, &mut l_reads, &mut l_writes);
            if !pending.is_disjoint(&l_reads) || storages_may_overlap(views, &pending, &l_reads) {
                break;
            }
            pending.retain(|&t| {
                !par_for_unconditionally_overwrites_full_tensor(later, t, views, val_equiv)
            });
            if pending.is_empty() {
                dead = true;
                break;
            }
        }
        if dead {
            stmts.remove(i);
        } else {
            i += 1;
        }
    }
}

/// Normalize proven unit `0..1` axes on non-Contract `ParFor`s whose written scratches
/// do not feed a downstream `Statement::Contract` (preserving outer `ParFor(row: 0..1)`
/// row axes for vertical prologue-to-contraction fusion and `ContractSpec` axis invariants).
///
/// - When `>= 1` non-unit axis exists alongside proven unit `0..1` axes: inline every
///   unit axis -> `0` and drop it from `axes` (e.g. `(0..1, 0..NV)` -> `(0..NV)`).
/// - When ALL axes are proven unit `0..1` and `axes.len() >= 2`: inline `axes[0..len-1]`
///   -> `0` and keep `axes[len-1]` as the single canonical `0..1` axis.
fn normalize_unit_par_for_axes(
    stmts: &mut [(StmtId, Statement)],
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
) {
    // Identify all tensors read or written by any `Statement::Contract`-bearing `ParFor`
    // in the region so we never strip a `row: 0..1` axis from either a contraction
    // prologue producer (feeding a contraction) or a contraction epilogue consumer
    // (reading contraction scratch outputs like `dense_expand`'s `gate`/`up_values`).
    let mut contract_read_tensors = HashSet::new();
    let mut contract_written_tensors = HashSet::new();
    fn collect_contract_io(
        block: &ComputationBlock,
        reads: &mut HashSet<TensorId>,
        writes: &mut HashSet<TensorId>,
    ) {
        for (_, st) in &block.stmts {
            match st {
                Statement::Contract(c) => {
                    reads.insert(c.lhs.tensor);
                    reads.insert(c.rhs.tensor);
                    reads.extend(c.lhs.aux_planes.iter().copied());
                    reads.extend(c.rhs.aux_planes.iter().copied());
                    if let Some(t) = c.lhs.input_transform {
                        reads.insert(t.source_view);
                    }
                    if let Some(t) = c.rhs.input_transform {
                        reads.insert(t.source_view);
                    }
                    if let Some(ep) = &c.epilogue {
                        if let Some(out) = ep.output_tensor {
                            writes.insert(out);
                        }
                        writes.extend(collect_written_tensors(&ep.body));
                    }
                }
                Statement::ParFor { body, .. } => {
                    if block_contains_contract(body) {
                        writes.extend(collect_written_tensors(body));
                    }
                    collect_contract_io(body, reads, writes);
                }
                Statement::SeqFor { body, .. } | Statement::ReduceByIndex { body, .. } => {
                    collect_contract_io(body, reads, writes);
                }
                Statement::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_contract_io(then_block, reads, writes);
                    collect_contract_io(else_block, reads, writes);
                }
                Statement::While {
                    cond_block, body, ..
                } => {
                    collect_contract_io(cond_block, reads, writes);
                    collect_contract_io(body, reads, writes);
                }
                _ => {}
            }
        }
    }
    let root_view_block = ComputationBlock {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts: stmts.to_vec(),
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    collect_contract_io(
        &root_view_block,
        &mut contract_read_tensors,
        &mut contract_written_tensors,
    );

    for (_, st) in stmts.iter_mut() {
        let Statement::ParFor { axes, body, .. } = st else {
            continue;
        };
        if axes.len() < 2
            || block_contains_contract(body)
            || block_has_sync_or_protocol_stmt(body)
        {
            continue;
        }
        let written = collect_written_tensors(body);
        let read = collect_read_tensors(body);
        if !written.is_disjoint(&contract_read_tensors)
            || storages_may_overlap(views, &written, &contract_read_tensors)
            || !read.is_disjoint(&contract_written_tensors)
            || storages_may_overlap(views, &read, &contract_written_tensors)
        {
            continue;
        }
        let unit_flags: Vec<bool> = axes
            .iter()
            .map(|d| is_unit_range_domain(d, val_equiv))
            .collect();
        if !unit_flags.iter().any(|&u| u) {
            continue;
        }
        let all_unit = unit_flags.iter().all(|&u| u);
        let mut subst = HashMap::new();
        let mut kept_axes = Vec::with_capacity(axes.len());
        for (idx, (dom, is_unit)) in axes.iter().zip(unit_flags.iter()).enumerate() {
            let drop_this = if all_unit {
                idx + 1 < axes.len()
            } else {
                *is_unit
            };
            if drop_this {
                if let Some(ax) = iter_domain_axis(dom) {
                    subst.insert(ax, AxisSubst::Zero);
                }
            } else {
                kept_axes.push(dom.clone());
            }
        }
        if !subst.is_empty() && !kept_axes.is_empty() {
            subst_axes_in_block(body, &subst);
            *axes = kept_axes;
        }
    }
}

/// Replace all uses of `from` with `to` in a `ComputationBlock` (for SSA scale injection).
fn replace_val_in_block(block: &mut ComputationBlock, from: ValId, to: ValId) {
    for (_, st) in &mut block.stmts {
        match st {
            Statement::Let { expr, .. } => replace_val_in_pure_expr(expr, from, to),
            Statement::DivRem { lhs, rhs, .. } => {
                replace_val_in_pure_expr(lhs, from, to);
                replace_val_in_pure_expr(rhs, from, to);
            }
            Statement::Load { indices, .. } => {
                for ix in indices {
                    replace_val_in_pure_expr(ix, from, to);
                }
            }
            Statement::Store { indices, value, .. } => {
                for ix in indices {
                    replace_val_in_pure_expr(ix, from, to);
                }
                replace_val_in_pure_expr(value, from, to);
            }
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => {
                replace_val_in_block(body, from, to);
            }
            Statement::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                replace_val_in_pure_expr(cond, from, to);
                replace_val_in_block(then_block, from, to);
                replace_val_in_block(else_block, from, to);
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
struct UniformScalePrologue {
    scaled_tid: TensorId,
    src_tid: TensorId,
    src_repr: RepresentationId,
    src_storage: StorageId,
    row_axis: AxisId,
    row_extent: SymExpr,
    k_extent: SymExpr,
    /// Optional load statement producing the scale factor (`s[0]` or `s[row]`).
    scale_load: Option<(TensorId, StorageId, Vec<PureExpr>, DType)>,
    /// Scale expression (if `scale_load` is `Some`, uses `PureExpr::Val(placeholder)`).
    scale_expr: PureExpr,
    /// `true` iff `scaled_tid` carries a lexical `exact` floor in `provenance`.
    lexical_exact: bool,
}

fn match_uniform_scale_prologue(
    stmt: &Statement,
    local_scratch_set: &HashSet<TensorId>,
    referenced_elsewhere: &HashSet<TensorId>,
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
    provenance: &DeclaredProvenance,
) -> Option<UniformScalePrologue> {
    let Statement::ParFor { axes, body, .. } = stmt else {
        return None;
    };
    if axes.len() != 2
        || !body.yields.is_empty()
        || !body.local_scratches.is_empty()
        || block_has_sync_or_protocol_stmt(body)
        || block_contains_contract(body)
        || block_has_complex_control_for_indep_merge(body)
    {
        return None;
    }
    let (
        IterationDomain::Range {
            axis: row_axis,
            start: rs,
            end: row_extent,
            step: rst,
        },
        IterationDomain::Range {
            axis: k_axis,
            start: ks,
            end: k_extent,
            step: kst,
        },
    ) = (&axes[0], &axes[1])
    else {
        return None;
    };
    if val_equiv.eval_sym_u64(rs) != Some(0)
        || val_equiv.eval_sym_u64(rst) != Some(1)
        || val_equiv.eval_sym_u64(ks) != Some(0)
        || val_equiv.eval_sym_u64(kst) != Some(1)
    {
        return None;
    }

    // Must be flat pure Let/Load ending in a single Store.
    let mut store_count = 0usize;
    let mut let_map: HashMap<ValId, PureExpr> = HashMap::new();
    let mut load_map: HashMap<ValId, (TensorId, Vec<PureExpr>, DType)> = HashMap::new();
    for (_, st) in &body.stmts {
        match st {
            Statement::Let { dst, expr, .. } => {
                let_map.insert(*dst, expr.clone());
            }
            Statement::Load {
                dst,
                tensor,
                indices,
                dtype,
                component: None,
                ..
            } => {
                load_map.insert(*dst, (*tensor, indices.clone(), *dtype));
            }
            Statement::Store { .. } => store_count += 1,
            _ => return None,
        }
    }
    if store_count != 1 {
        return None;
    }
    let (_, Statement::Store {
        tensor: scaled_tid,
        indices: store_indices,
        value: store_value,
        ..
    }) = body.stmts.last()?
    else {
        return None;
    };
    if store_indices.as_slice() != [PureExpr::Axis(*row_axis), PureExpr::Axis(*k_axis)] {
        return None;
    }
    if !local_scratch_set.contains(scaled_tid) || referenced_elsewhere.contains(scaled_tid) {
        return None;
    }
    let lexical_exact = provenance.lexical_exact_tensors.contains(&scaled_tid.0);
    let (scaled_view, scaled_role) = physical_view_with_role(views, *scaled_tid)?;
    if scaled_role != TensorRole::Scratch
        || scaled_view.slab.is_some()
        || scaled_view.decoded_dtype != DType::F32
        || scaled_view.repr != seismic_lang::registry::dense(DType::F32)
        || storage_is_shared_by_distinct_tensor(views, *scaled_tid, scaled_view.storage)
    {
        return None;
    }

    // Unwrap store_value through local Lets to find `Binary(Mul, x_side, scale_side, F32)`.
    fn unwrap_lets<'a>(
        mut e: &'a PureExpr,
        lets: &'a HashMap<ValId, PureExpr>,
    ) -> &'a PureExpr {
        let mut seen = HashSet::new();
        while let PureExpr::Val(v) = e {
            if !seen.insert(*v) {
                break;
            }
            if let Some(next) = lets.get(v) {
                e = next;
            } else {
                break;
            }
        }
        e
    }
    let PureExpr::Binary {
        op: seismic_loop_ir::PureBinaryOp::Mul,
        lhs,
        rhs,
        dtype: DType::F32,
    } = unwrap_lets(store_value, &let_map)
    else {
        return None;
    };

    let check_src_load = |side: &PureExpr| -> Option<(TensorId, RepresentationId, StorageId)> {
        let PureExpr::Val(v) = unwrap_lets(side, &let_map) else {
            return None;
        };
        let (tid, indices, dtype) = load_map.get(v)?;
        if *tid == *scaled_tid
            || *dtype != DType::F32
            || indices.as_slice() != [PureExpr::Axis(*row_axis), PureExpr::Axis(*k_axis)]
        {
            return None;
        }
        let (sv, _) = physical_view_with_role(views, *tid)?;
        if sv.slab.is_some()
            || sv.decoded_dtype != DType::F32
            || sv.repr != seismic_lang::registry::dense(DType::F32)
            || sv.extents.len() != 2
            || !val_equiv.sym_equal(&sv.extents[0], row_extent)
            || !val_equiv.sym_equal(&sv.extents[1], k_extent)
        {
            return None;
        }
        Some((*tid, sv.repr, sv.storage))
    };

    let check_scale_side = |side: &PureExpr| -> Option<(Option<(TensorId, StorageId, Vec<PureExpr>, DType)>, PureExpr)> {
        let unwrapped = unwrap_lets(side, &let_map);
        let k_set = HashSet::from([*k_axis]);
        if pure_expr_mentions_any_axis(unwrapped, &k_set) {
            return None;
        }
        match unwrapped {
            PureExpr::Const(_) => Some((None, unwrapped.clone())),
            PureExpr::Val(v) => {
                if let Some((stid, indices, dtype)) = load_map.get(v) {
                    if *dtype != DType::F32 || *stid == *scaled_tid {
                        return None;
                    }
                    let (sv, _) = physical_view_with_role(views, *stid)?;
                    if sv.slab.is_some()
                        || sv.decoded_dtype != DType::F32
                        || sv.repr != seismic_lang::registry::dense(DType::F32)
                        || sv.extents.len() != 1
                    {
                        return None;
                    }
                    // Strictly `k`-invariant broadcast `[1]` (`s[0]`) or row-indexed `[M]` (`s[row]`).
                    let valid_idx = (indices.len() == 1
                        && is_zero_int_const(&indices[0])
                        && val_equiv.eval_sym_u64(&sv.extents[0]) == Some(1))
                        || (indices.as_slice() == [PureExpr::Axis(*row_axis)]
                            && val_equiv.sym_equal(&sv.extents[0], row_extent));
                    if !valid_idx {
                        return None;
                    }
                    Some((
                        Some((*stid, sv.storage, indices.clone(), *dtype)),
                        PureExpr::Val(*v),
                    ))
                } else {
                    // External scalar param (not a local Let or Load).
                    Some((None, PureExpr::Val(*v)))
                }
            }
            _ => None,
        }
    };

    let ((src_tid, src_repr, src_storage), (scale_load, scale_expr)) =
        if let (Some(src), Some(sc)) = (check_src_load(lhs), check_scale_side(rhs)) {
            (src, sc)
        } else if let (Some(src), Some(sc)) = (check_src_load(rhs), check_scale_side(lhs)) {
            (src, sc)
        } else {
            return None;
        };

    Some(UniformScalePrologue {
        scaled_tid: *scaled_tid,
        src_tid,
        src_repr,
        src_storage,
        row_axis: *row_axis,
        row_extent: row_extent.clone(),
        k_extent: k_extent.clone(),
        scale_load,
        scale_expr,
        lexical_exact,
    })
}

/// Proven finite input magnitude interval for IEEE-754 power-of-two exactness proofs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleInputInterval {
    /// Strict lower bound on non-zero normal magnitudes across operands, products,
    /// and partial sums (used to prove zero underflow / subnormal flush).
    pub min_normal_abs: f64,
    /// Upper bound on magnitudes across operands, products, and partial sums
    /// (used to prove zero overflow).
    pub max_abs: f64,
}

/// Optional domain proof for M2 uniform-scale absorption carrying a finite
/// intermediate magnitude interval and an optional proven dot-product condition
/// bound `kappa >= S / |x . w| = (Σ |x_i w_i|) / |Σ x_i w_i| >= 1.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleDomainBound {
    pub interval: ScaleInputInterval,
    pub max_condition_number: Option<f64>,
}

/// Machine-checked proof authorizing absorption of a uniform scalar-scale prologue
/// `(x[row, k] * s) @ W -> (x @ W) * s`.
#[derive(Clone, Debug, PartialEq)]
pub enum UniformScaleAbsorptionProof {
    /// Exact operation-graph equivariance under a **positive** binary power of
    /// two (`s = +2^exponent`) across an unchanged bilinear F32 reduction with
    /// proven zero overflow, underflow, and subnormal flush — bit-identical
    /// IEEE-754 mantissa and signed-zero preservation (legal even under
    /// `PrecisionContract::Exact` and `ExactFloorSet`).
    BitIdenticalPowerOfTwo { exponent: i32 },
    /// Sound M2 approximate bound `|A - B| <= |s| * S * [2u + (1+u)(beta_A + beta_B)]`
    /// paired with an explicit proven condition bound `kappa >= S / |x . w|`
    /// verified against every downstream observable's `PrecisionContract`.
    ConditionBoundVerified {
        abs_error_factor: f64,
        condition_number: f64,
        max_relative_error: f64,
    },
    /// Unbounded relative condition (`kappa` not statically proven): admitted
    /// ONLY as a speculative frontier candidate paired with the unabsorbed
    /// baseline under a `FidelityMargin` contract (zero exact floors, zero
    /// discrete epilogue boundaries) for mandatory runtime empirical challenge.
    RequiresEmpiricalQualification { abs_error_factor: f64 },
}

struct ScaleAbsorbOutcome {
    has_non_bit_identical_absorption: bool,
}

/// Preserve `alt_use_edges_base` whenever a subsequent unabsorbed uniform-scale
/// alternative will consume it after the vertical-fusion alternative loop.
fn take_or_clone_alt_use_edges(
    base: &mut Vec<seismic_loop_ir::UseEdge>,
    alt_idx: usize,
    alt_count: usize,
    preserve_for_unabsorbed: bool,
) -> Vec<seismic_loop_ir::UseEdge> {
    if alt_idx + 1 < alt_count || preserve_for_unabsorbed {
        base.clone()
    } else {
        std::mem::take(base)
    }
}

/// Sound M2 approximate absolute error bound for uniform-scale absorption:
/// `|A - B| <= |s| * S * [2u + (1 + u) * (beta_A + beta_B)]`
/// where `S = Σ |x_i w_i|`, `u` is scalar rounding unit roundoff, and `beta_A`,
/// `beta_B` bound the absolute errors of the two dot implementations relative to `S`.
pub fn m2_uniform_scale_abs_error_bound(
    scale_abs: f64,
    s_l1_prod: f64,
    beta_a: f64,
    beta_b: f64,
    u: f64,
) -> f64 {
    let factor = (2.0 * u + (1.0 + u) * (beta_a + beta_b)).next_up();
    (scale_abs * s_l1_prod * factor).next_up()
}

/// Verify operation-graph equivariance preconditions for an unchanged bilinear
/// F32 reduction (one scaled F32 operand, zero-initialized F32 accumulator,
/// matching F32 output precision, no input transform or unscaled bias).
fn contract_is_unchanged_bilinear_f32(spec: &seismic_loop_ir::compute::ContractSpec) -> bool {
    let f32_repr = seismic_lang::registry::dense(DType::F32);
    spec.accum_dtype == DType::F32
        && spec.outputs.len() == 1
        && spec.outputs[0].1 == DType::F32
        && spec.lhs.use_repr == f32_repr
        && spec.lhs.input_transform.is_none()
        && spec.rhs.input_transform.is_none()
        && spec.lhs.aux_planes.is_empty()
}

/// Prove whether `scale_expr` (with optional `scale_load`) is a **positive**
/// exact finite normal IEEE-754 binary power of two (`+2^k`, sign bit == 0)
/// with proven zero overflow, underflow, and subnormal flush across the entire
/// reduction domain. Negative powers of two (`-2^k`) are rejected because they
/// flip signed zeros (`(-1.0) * (+0.0) = -0.0`) and break exact equivariance.
fn prove_bit_identical_scale_factor(
    scale_load_present: bool,
    scale_expr: &PureExpr,
    input_interval: Option<ScaleInputInterval>,
) -> Option<i32> {
    if scale_load_present {
        return None;
    }
    let PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::F32(bits)) = scale_expr else {
        return None;
    };
    let sign_bit = (*bits >> 31) != 0;
    if sign_bit {
        return None;
    }
    let v = f32::from_bits(*bits);
    if !v.is_finite() || v <= 0.0 {
        return None;
    }
    let exp_bits = (*bits >> 23) & 0xff;
    let mantissa = *bits & 0x007f_ffff;
    // Must be a positive normal IEEE-754 binary32 power of two (mantissa == 0, non-subnormal).
    if exp_bits == 0 || exp_bits == 0xff || mantissa != 0 {
        return None;
    }
    let exponent = (exp_bits as i32) - 127;
    if exponent == 0 {
        // `+1.0`: exponent delta is 0 and sign bit is 0 -> exact equivariance
        // with zero overflow, underflow, subnormal flush, or signed-zero flip.
        return Some(0);
    }
    // Non-zero exponent shift requires an explicit domain interval covering all
    // operands, products, and partial sums, proving zero overflow and zero
    // underflow / subnormal flush after scaling by `2^exponent`.
    let interval = input_interval?;
    if !interval.min_normal_abs.is_finite()
        || !interval.max_abs.is_finite()
        || interval.min_normal_abs <= 0.0
        || interval.max_abs < interval.min_normal_abs
    {
        return None;
    }
    let factor = 2.0_f64.powi(exponent);
    let scaled_max = interval.max_abs * factor;
    let scaled_min = interval.min_normal_abs * factor;
    if scaled_max <= f64::from(f32::MAX) && scaled_min >= f64::from(f32::MIN_POSITIVE) {
        Some(exponent)
    } else {
        None
    }
}

/// Returns `true` if a block contains discrete routing / comparison / discontinuous
/// operations that break continuous affine residual propagation.
fn block_crosses_discrete_boundary(block: &ComputationBlock) -> bool {
    fn expr_is_discrete(expr: &PureExpr) -> bool {
        match expr {
            PureExpr::Select { .. } => true,
            PureExpr::Cast { to, .. } => matches!(
                to,
                DType::I32 | DType::U32 | DType::U64 | DType::Bool
            ),
            PureExpr::Binary { op, lhs, rhs, .. } => {
                matches!(
                    op,
                    seismic_loop_ir::PureBinaryOp::Eq
                        | seismic_loop_ir::PureBinaryOp::Ne
                        | seismic_loop_ir::PureBinaryOp::Lt
                        | seismic_loop_ir::PureBinaryOp::Le
                        | seismic_loop_ir::PureBinaryOp::Gt
                        | seismic_loop_ir::PureBinaryOp::Ge
                ) || expr_is_discrete(lhs)
                    || expr_is_discrete(rhs)
            }
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Bitcast { arg, .. } => expr_is_discrete(arg),
            PureExpr::Math { args, .. } => args.iter().any(expr_is_discrete),
            PureExpr::Fma { a, b, c, .. } => {
                expr_is_discrete(a) || expr_is_discrete(b) || expr_is_discrete(c)
            }
            PureExpr::Const(_)
            | PureExpr::Axis(_)
            | PureExpr::Val(_)
            | PureExpr::Extent { .. } => false,
        }
    }
    block.stmts.iter().any(|(_, st)| match st {
        Statement::If { .. } | Statement::While { .. } | Statement::Check { .. } => true,
        Statement::Let { expr, .. } => expr_is_discrete(expr),
        Statement::Store { value, .. } => expr_is_discrete(value),
        _ => false,
    })
}

/// Per-prologue M2 soundness proof for factoring a uniform scalar-scale
/// prologue across one or more downstream contractions:
///
/// 1. **Bit-identical / exact absorption:** admitted **iff** operation-graph
///    equivariance holds under a positive binary power of two `s = +2^k`
///    across unchanged bilinear F32 reductions with proven zero overflow,
///    underflow, and subnormal flush.
/// 2. **Approximate absorption:** computes the sound M2 absolute error factor
///    `c_abs = 2u + (1+u)(beta_A + beta_B)` from
///    `|A - B| <= |s| * S * [2u + (1+u)(beta_A + beta_B)]` (`S = Σ |x_i w_i|`).
///    - With an explicit proven condition bound `kappa >= S / |x . w|`,
///      verifies `kappa * c_abs` against every downstream observable's effective
///      `PrecisionBound` (`ConditionBoundVerified`).
///    - Without a proven condition bound, relative error is unbounded; never
///      fabricates a unit-condition witness — admitted ONLY under non-exact
///      `FidelityMargin` (with zero exact floors/aliases and zero discrete
///      epilogue boundaries) as `RequiresEmpiricalQualification` so the
///      unabsorbed baseline stays on the frontier for runtime qualification.
#[allow(clippy::too_many_arguments)]
pub fn prove_uniform_scale_absorption(
    scale_load_present: bool,
    scale_expr: &PureExpr,
    k_extent: &SymExpr,
    contracts: &[&seismic_loop_ir::compute::ContractSpec],
    val_equiv: &ValEquiv,
    provenance: &DeclaredProvenance,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    prologue_lexical_exact: bool,
    domain_bound: Option<ScaleDomainBound>,
) -> Result<UniformScaleAbsorptionProof, String> {
    if contracts.is_empty() {
        return Err("no participating contractions for uniform scale absorption".into());
    }
    let input_interval = domain_bound.map(|d| d.interval);
    let bit_identical_exp =
        prove_bit_identical_scale_factor(scale_load_present, scale_expr, input_interval);
    let graph_equivariant = contracts
        .iter()
        .all(|spec| contract_is_unchanged_bilinear_f32(spec));

    // 1. Exact / bit-identical path: positive power-of-two s = +2^k AND unchanged bilinear F32 graph.
    if let (Some(exponent), true) = (bit_identical_exp, graph_equivariant) {
        return Ok(UniformScaleAbsorptionProof::BitIdenticalPowerOfTwo { exponent });
    }

    // Check whether ANY participating consumer or aliased observable demands exactness.
    let any_exact_consumer = prologue_lexical_exact
        || exact_floors.whole_entry
        || precision.is_exact()
        || contracts.iter().any(|spec| {
            spec.exact_floor
                || spec.lhs.exact_floor
                || spec.rhs.exact_floor
                || exact_floors.requires_exact(
                    precision,
                    spec.exact_floor,
                    spec.precision_target.as_ref(),
                    provenance,
                )
        });
    if any_exact_consumer {
        return Err(
            "uniform scale absorption rejected under Exact / ExactFloorSet: requires positive power-of-two s = +2^k with unchanged bilinear F32 graph and overflow/underflow-free interval"
                .into(),
        );
    }

    // 2. Approximate absorption: compute sound M2 factor `2u + (1+u)(beta_A + beta_B)`.
    let k_upper = val_equiv
        .eval_sym_u64(k_extent)
        .ok_or_else(|| "uniform scale absorption rejected: symbolic K extent cannot bound M2 dot error".to_string())?;
    if k_upper == 0 || k_upper >= (1u64 << 22) {
        return Err(format!(
            "uniform scale absorption rejected: K={k_upper} outside provable binary32 M2 bound domain"
        ));
    }
    let u_f32: f64 = f64::from(f32::EPSILON) * 0.5; // 2^-24
    let ku = (k_upper as f64) * u_f32;
    let denom = 1.0 - ku;
    if denom <= 0.0 {
        return Err("uniform scale absorption rejected: M2 dot error denominator non-positive".into());
    }
    let beta_k = (ku / denom).next_up();
    let abs_error_factor = (2.0 * u_f32 + (1.0 + u_f32) * (beta_k + beta_k)).next_up();

    // Reject any discrete boundary in epilogues and check all downstream observables / aliases.
    let mut all_fidelity_margin_only = true;
    let mut checked_any = false;
    let condition_number = domain_bound.and_then(|d| d.max_condition_number);
    if let Some(kappa) = condition_number {
        if !kappa.is_finite() || kappa < 1.0 {
            return Err(format!(
                "uniform scale absorption rejected: invalid dot condition number {kappa} (must be finite and >= 1.0)"
            ));
        }
    }
    let rel_bound_to_check = match condition_number {
        Some(kappa) => (kappa * abs_error_factor).next_up(),
        None => abs_error_factor,
    };

    for spec in contracts {
        if let Some(ep) = &spec.epilogue {
            if block_crosses_discrete_boundary(&ep.body) {
                return Err(
                    "uniform scale absorption rejected: epilogue crosses discrete comparison/select/integer cast boundary"
                        .into(),
                );
            }
        }
        let root_target = spec
            .precision_target
            .clone()
            .unwrap_or_else(|| seismic_lang::precision::ObservableTarget::result(0));
        let aliased = provenance.aliased_targets(&root_target);
        for target in aliased {
            let bounds = precision.effective_bounds_for(&target, provenance);
            if bounds.iter().any(|b| b.is_exact()) {
                return Err(format!(
                    "uniform scale absorption rejected: aliased target {target:?} carries Exact bound"
                ));
            }
            if !bounds.iter().all(|b| {
                matches!(b, seismic_lang::precision::PrecisionBound::FidelityMargin { .. })
            }) {
                all_fidelity_margin_only = false;
            }
            if !precision.allows_narrowing_floor(rel_bound_to_check, Some(&target), provenance) {
                return Err(format!(
                    "uniform scale absorption rejected: M2 error bound {rel_bound_to_check:.3e} exceeds target {target:?} contract allowance"
                ));
            }
            checked_any = true;
        }
    }
    if !checked_any {
        return Err("uniform scale absorption rejected: no concrete downstream observable".into());
    }

    if let Some(kappa) = condition_number {
        return Ok(UniformScaleAbsorptionProof::ConditionBoundVerified {
            abs_error_factor,
            condition_number: kappa,
            max_relative_error: rel_bound_to_check,
        });
    }

    // Without a proven condition bound, relative error is unbounded — never
    // admit under analytical RelativeRms; permit ONLY as a frontier candidate
    // under FidelityMargin paired with the unabsorbed baseline for empirical qualification.
    if !all_fidelity_margin_only {
        return Err(
            "uniform scale absorption rejected: non-power-of-two absorption without a proven condition bound kappa >= S/|x.w| cannot satisfy analytical RelativeRms (relative error is unbounded)"
                .into(),
        );
    }

    Ok(UniformScaleAbsorptionProof::RequiresEmpiricalQualification { abs_error_factor })
}

/// Absorb pure uniform scalar-scale prologues (`scaled[row, k] = x[row, k] * s`, where `s`
/// is `k`-invariant, `F32 -> F32`, unaliased single-consumer scratch) directly into the
/// downstream contraction's epilogue, governed by per-prologue Exact-Flow &
/// `CheckpointLedger` residual proofs:
/// - Under `Exact` or `ExactFloorSet`, permitted ONLY for proven bit-identical
///   exact powers of two (`±2^k` with zero overflow/underflow/subnormal flush).
/// - Under `FidelityMargin` / `RelativeRms`, permitted ONLY when zero exact-floor
///   coordinates are touched and `CheckpointLedger::verify_affine_closure` verifies
///   the composed affine residual across every downstream checkpoint.
///
/// Fails closed on multi-consumer scratches, `StorageId` aliasing, `k`-dependent scales
/// (`scale[k]`), cross-lane indexing (`x[row, k+1]`), unverified residual, or mismatched extents.
#[allow(clippy::too_many_arguments)]
fn absorb_uniform_scale_prologues(
    stmts: &mut Vec<(StmtId, Statement)>,
    local_scratches: &mut Vec<TensorId>,
    views: &mut Vec<ViewDecl>,
    work_domains: &mut Vec<WorkDomainRecord>,
    val_equiv: &ValEquiv,
    alloc: &mut CanonicalIdAllocator,
    provenance: &mut DeclaredProvenance,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
) -> ScaleAbsorbOutcome {
    let mut outcome = ScaleAbsorbOutcome {
        has_non_bit_identical_absorption: false,
    };
    if stmts.len() < 2 {
        return outcome;
    }
    let local_scratch_set: HashSet<TensorId> = local_scratches.iter().copied().collect();
    let mut eliminated_tensors = HashSet::new();
    let mut i = 0;
    while i + 1 < stmts.len() {
        let mut referenced_elsewhere = HashSet::new();
        for (idx, (_, st)) in stmts.iter().enumerate() {
            if idx != i && idx != i + 1 {
                collect_all_referenced_tensors_stmt(st, &mut referenced_elsewhere);
            }
        }
        let Some(prologue) = match_uniform_scale_prologue(
            &stmts[i].1,
            &local_scratch_set,
            &referenced_elsewhere,
            views,
            val_equiv,
            provenance,
        ) else {
            i += 1;
            continue;
        };

        let Statement::ParFor {
            axes: ref c_axes,
            body: ref c_body,
            ..
        } = stmts[i + 1].1
        else {
            i += 1;
            continue;
        };
        if block_has_sync_or_protocol_stmt(c_body) {
            i += 1;
            continue;
        }
        // Fail closed if consumer writes alias `src_storage` or `scale_load`'s storage.
        let c_written = collect_written_tensors(c_body);
        let mut prologue_read_set = HashSet::from([prologue.src_tid]);
        if let Some((stid, _, _, _)) = &prologue.scale_load {
            prologue_read_set.insert(*stid);
        }
        if !prologue_read_set.is_disjoint(&c_written)
            || storages_may_overlap(views, &prologue_read_set, &c_written)
        {
            i += 1;
            continue;
        }

        // Verify EVERY reference to `scaled_tid` inside `c_body` is a valid `Contract.lhs`
        // (never `rhs`, never `Load`, never `epilogue`).
        let mut contract_indices = Vec::new();
        let mut valid_consumer = true;
        for (stmt_idx, (_, st)) in c_body.stmts.iter().enumerate() {
            match st {
                Statement::Contract(spec) => {
                    let touches_rhs = spec.rhs.tensor == prologue.scaled_tid
                        || spec.rhs.aux_planes.contains(&prologue.scaled_tid)
                        || spec
                            .rhs
                            .input_transform
                            .is_some_and(|t| t.source_view == prologue.scaled_tid);
                    let touches_ep = spec.epilogue.as_ref().is_some_and(|ep| {
                        ep.output_tensor == Some(prologue.scaled_tid)
                            || collect_read_tensors(&ep.body).contains(&prologue.scaled_tid)
                    });
                    if touches_rhs || touches_ep {
                        valid_consumer = false;
                        break;
                    }
                    if spec.lhs.tensor == prologue.scaled_tid {
                        if spec.outputs.len() != 1
                            || spec.m_axes.len() != 1
                            || spec.k_axes.len() != 1
                            || spec.lhs.input_transform.is_some()
                            || !spec.lhs.aux_planes.is_empty()
                            || !val_equiv.sym_equal(&spec.m_axes[0].extent, &prologue.row_extent)
                            || !val_equiv.sym_equal(&spec.k_axes[0].extent, &prologue.k_extent)
                            || spec.lhs.access_map.as_slice()
                                != [
                                    PureExpr::Axis(spec.m_axes[0].axis),
                                    PureExpr::Axis(spec.k_axes[0].axis),
                                ]
                        {
                            valid_consumer = false;
                            break;
                        }
                        contract_indices.push(stmt_idx);
                    }
                }
                other => {
                    let mut refs = HashSet::new();
                    collect_all_referenced_tensors_stmt(other, &mut refs);
                    if refs.contains(&prologue.scaled_tid) {
                        valid_consumer = false;
                        break;
                    }
                }
            }
        }
        if !valid_consumer || contract_indices.is_empty() {
            i += 1;
            continue;
        }
        // Per-prologue Exact-Flow & CheckpointLedger residual proof.
        let participating_specs: Vec<&seismic_loop_ir::compute::ContractSpec> = contract_indices
            .iter()
            .map(|&ci| match &c_body.stmts[ci].1 {
                Statement::Contract(spec) => spec,
                _ => unreachable!(),
            })
            .collect();
        let Ok(proof) = prove_uniform_scale_absorption(
            prologue.scale_load.is_some(),
            &prologue.scale_expr,
            &prologue.k_extent,
            &participating_specs,
            val_equiv,
            provenance,
            precision,
            exact_floors,
            prologue.lexical_exact,
            None,
        ) else {
            i += 1;
            continue;
        };
        if matches!(
            proof,
            UniformScaleAbsorptionProof::ConditionBoundVerified { .. }
                | UniformScaleAbsorptionProof::RequiresEmpiricalQualification { .. }
        ) {
            outcome.has_non_bit_identical_absorption = true;
        }
        let _ = (c_axes, prologue.src_storage);

        // Apply rewrite onto `stmts[i + 1]` in reverse contract order so indices stay valid.
        let Statement::ParFor {
            body: ref mut c_body_mut,
            ..
        } = stmts[i + 1].1
        else {
            unreachable!()
        };
        for &ci in contract_indices.iter().rev() {
            let Statement::Contract(spec) = &mut c_body_mut.stmts[ci].1 else {
                unreachable!()
            };
            let c_row_axis = spec.m_axes[0].axis;
            let out_val = spec.outputs[0].0;
            spec.lhs.tensor = prologue.src_tid;
            spec.lhs.use_repr = prologue.src_repr;

            let build_scale_stmts = |target_scope: ControlScopeId,
                                     base_val: ValId,
                                     alloc: &mut CanonicalIdAllocator|
             -> (Vec<(StmtId, Statement)>, ValId) {
                let mut prep = Vec::new();
                let sc_expr = if let Some((stid, _, ref orig_indices, dt)) = prologue.scale_load {
                    let load_dst = alloc.fresh_val();
                    let mut remapped_ix = orig_indices.clone();
                    let subst = HashMap::from([(prologue.row_axis, AxisSubst::Axis(c_row_axis))]);
                    for ix in &mut remapped_ix {
                        subst_axes_in_pure(ix, &subst);
                    }
                    prep.push((
                        alloc.fresh_stmt(),
                        Statement::Load {
                            scope: target_scope,
                            dst: load_dst,
                            tensor: stid,
                            indices: remapped_ix,
                            dtype: dt,
                            component: None,
                        },
                    ));
                    PureExpr::Val(load_dst)
                } else {
                    prologue.scale_expr.clone()
                };
                let scaled_dst = alloc.fresh_val();
                prep.push((
                    alloc.fresh_stmt(),
                    Statement::Let {
                        dst: scaled_dst,
                        dtype: DType::F32,
                        expr: PureExpr::Binary {
                            op: seismic_loop_ir::PureBinaryOp::Mul,
                            lhs: Box::new(PureExpr::Val(base_val)),
                            rhs: Box::new(sc_expr),
                            dtype: DType::F32,
                        },
                    },
                ));
                (prep, scaled_dst)
            };

            if let Some(ep) = &mut spec.epilogue {
                let ep_scope = ep.body.scope;
                let ep_acc = ep.accum_val;
                let (prep, scaled_dst) = build_scale_stmts(ep_scope, ep_acc, alloc);
                replace_val_in_block(&mut ep.body, ep_acc, scaled_dst);
                ep.body.stmts.splice(0..0, prep);
            } else {
                let body_scope = c_body_mut.scope;
                let (prep, scaled_dst) = build_scale_stmts(body_scope, out_val, alloc);
                // Replace downstream uses of `out_val` in `c_body_mut` after `ci`.
                for (_, tail_st) in &mut c_body_mut.stmts[ci + 1..] {
                    let mut wrapper = ComputationBlock {
                        scope: body_scope,
                        domain: c_body_mut.domain,
                        params: Vec::new(),
                        stmts: vec![(StmtId(0), tail_st.clone())],
                        yields: Vec::new(),
                        local_scratches: Vec::new(),
                    };
                    replace_val_in_block(&mut wrapper, out_val, scaled_dst);
                    *tail_st = wrapper.stmts.pop().unwrap().1;
                }
                c_body_mut.stmts.splice(ci + 1..ci + 1, prep);
            }
        }
        let _ = work_domains;

        // Remove the eliminated scale producer `ParFor` and mark `scaled_tid` for cleanup.
        stmts.remove(i);
        eliminated_tensors.insert(prologue.scaled_tid);
    }

    if !eliminated_tensors.is_empty() {
        let mut still_referenced = HashSet::new();
        for (_, st) in stmts.iter() {
            collect_all_referenced_tensors_stmt(st, &mut still_referenced);
        }
        eliminated_tensors.retain(|t| !still_referenced.contains(t));
        if !eliminated_tensors.is_empty() {
            local_scratches.retain(|t| !eliminated_tensors.contains(t));
            views.retain(|v| !eliminated_tensors.contains(&view_decl_id(v)));
            provenance
                .tensor_writes
                .retain(|&id, _| !eliminated_tensors.contains(&TensorId(id)));
            provenance
                .lexical_exact_tensors
                .retain(|&id| !eliminated_tensors.contains(&TensorId(id)));
        }
    }
    outcome
}

struct VerticalFusionContext<'a> {
    entries: &'a [RegionEntryInput],
    params: &'a [RegionParam],
    local_scratches: &'a [TensorId],
    views: &'a [ViewDecl],
    rings: &'a [(RingId, RingDecl)],
    lease_params: &'a [(LeaseValId, RingId, seismic_lang::program::LeaseState)],
    lease_returns: &'a [LeaseValId],
    dim_facts: &'a EntryValFacts,
    extent_bounds: &'a [(SymExpr, u64)],
    precision: &'a PrecisionContract,
    exact_floors: &'a seismic_lang::program::ExactFloorSet,
    provenance: &'a seismic_lang::precision::DeclaredProvenance,
    root_scope: ControlScopeId,
    root_domain: WorkDomainId,
    val_equiv: &'a ValEquiv,
    device: &'a DeviceSpec,
    regime: RegionDispatchRegime,
}

fn align_up_shared_scratch_bytes(bytes: u64) -> Option<u64> {
    let align = u64::from(crate::scratch::SHARED_SCRATCH_ALIGN);
    bytes
        .checked_add(align - 1)?
        .checked_div(align)?
        .checked_mul(align)
}

use crate::planning::partition::SingleLaunchMmaKey as MmaTileKey;

fn smem_ctas_per_sm(device: &DeviceSpec, smem_bytes: u64) -> u32 {
    let max_ctas = match device.limits().residency {
        seismic_operand::ResidencyLimits::Reported(r) => r.max_ctas_per_sm.max(1),
        seismic_operand::ResidencyLimits::Cpu | seismic_operand::ResidencyLimits::CompilerManaged => {
            1
        }
    };
    let max_smem_per_sm = u64::from(crate::physics::device_max_smem_per_sm_for_spec(device));
    if smem_bytes == 0 || max_smem_per_sm == 0 {
        return max_ctas;
    }
    u32::try_from(max_smem_per_sm / smem_bytes)
        .unwrap_or(max_ctas)
        .min(max_ctas)
}

fn device_has_shared_pool_union_tax(device: &DeviceSpec) -> bool {
    device
        .hierarchy()
        .shared_pools
        .iter()
        .any(|pool| pool.register_union_tax > 0.0)
}

#[derive(Clone, Debug, Default)]
struct JointSmemProbeSummary {
    has_clean_fit: bool,
    /// Clean MMA schedules admitted within `avail_smem`, mapped to their peak
    /// SMEM-limited CTA residency (`ctas_per_sm`).
    mma_tiles: HashMap<MmaTileKey, u32>,
}

struct VerticalFusionSnapshot {
    stmts: Vec<(StmtId, Statement)>,
    work_domains: Vec<WorkDomainRecord>,
    stmt_origin_map: HashMap<StmtId, SourceOrigin>,
    alloc: CanonicalIdAllocator,
    decisions: Vec<VerticalFusionDecisionKey>,
}

struct VerticalFusionResult {
    primary_decisions: Vec<VerticalFusionDecisionKey>,
    alternative_snapshots: Vec<VerticalFusionSnapshot>,
    incomplete_cuts: Vec<crate::planning::providers::FrontierCut>,
}

struct LegalVerticalChoice {
    p_sid: StmtId,
    producer_origin: Option<SourceOrigin>,
    consumer_origin: Option<SourceOrigin>,
    site_index: u32,
    primary_fused: bool,
}

/// Probe exact downstream `PlanGraph` + frontier admission on a single candidate
/// top-level statement without mutating the region's statements.
///
/// Returns `Some(JointSmemProbeSummary)` collecting clean, non-serial-fallback
/// (checked via typed [`ProductionProviderId`], never string matching), zero-unresolved
/// single-launch candidates whose joint CTA SMEM
/// (`align_up_16(launch_smem_bytes) + extra_scratch_smem_bytes`) fits within `avail_smem`.
/// Multi-group covers are skipped in `O(1)` via `RecipeVisit::CertifiedProduct` to avoid
/// nested Cartesian-product enumeration cost.
/// Returns `None` if `PlanGraph` or frontier construction fails (fail closed).
fn probe_joint_smem_admission(
    candidate_stmts: Vec<(StmtId, Statement)>,
    work_domains: &[WorkDomainRecord],
    extra_work_domain: Option<WorkDomainRecord>,
    stmt_origin_map: &HashMap<StmtId, SourceOrigin>,
    extra_origin: Option<(StmtId, SourceOrigin)>,
    extra_scratch_smem_bytes: u64,
    avail_smem: u64,
    m_val: u64,
    collect_mma_tiles: bool,
    ctx: &VerticalFusionContext<'_>,
) -> Option<JointSmemProbeSummary> {
    let mut trial_work_domains = work_domains.to_vec();
    if let Some(wd) = extra_work_domain {
        trial_work_domains.push(wd);
    }
    let mut trial_origins = stmt_origin_map.clone();
    if let Some((sid, orig)) = extra_origin {
        trial_origins.insert(sid, orig);
    }
    let mut trial_provenance = ctx.provenance.clone();
    for (&stmt, origin) in &trial_origins {
        if let Some(entry) = ctx.entries.get(origin.entry_instance.0 as usize) {
            if entry.program.exact_floors.whole_entry
                || entry
                    .program
                    .provenance
                    .lexical_exact
                    .contains(&origin.stmt_id.0)
            {
                trial_provenance.lexical_exact.insert(stmt.0);
            }
        }
    }

    let mut program = Computation {
        dim_facts: ctx.dim_facts.clone(),
        extent_bounds: ctx.extent_bounds.to_vec(),
        source_hash: 0,
        params: ctx.params.to_vec(),
        views: ctx.views.to_vec(),
        rings: ctx.rings.to_vec(),
        lease_params: ctx.lease_params.to_vec(),
        lease_returns: ctx.lease_returns.to_vec(),
        body: ComputationBlock {
            scope: ctx.root_scope,
            domain: ctx.root_domain,
            params: Vec::new(),
            stmts: candidate_stmts,
            yields: Vec::new(),
            local_scratches: ctx.local_scratches.to_vec(),
        },
        result: RegionValue::Tuple(Vec::new()),
        use_edges: Vec::new(),
        precision: ctx.precision.clone(),
        exact_floors: ctx.exact_floors.clone(),
        provenance: trial_provenance,
        work_domains: trial_work_domains,
    };
    program.resolve_observables();

    let probe_region = ComposedRegion {
        program,
        cache_key: ComposedRegionCacheKey {
            entries: Vec::new(),
            edges: Vec::new(),
            external_port_order: Vec::new(),
            external_slot_incidence: Vec::new(),
            precision_key: String::new(),
            exact_floors_key: String::new(),
            regime: ctx.regime,
            target_name: String::new(),
            target_fingerprint: 0,
            vertical_fusion_decisions: Vec::new(),
        },
        instances: Vec::new(),
        stmt_origin_map: trial_origins,
        external_tensors: BTreeMap::new(),
        intermediate_tensors: BTreeMap::new(),
        elision_decisions: Vec::new(),
        estimated_smem_bytes: None,
        estimated_regs_per_thread: 0,
        val_equiv: ctx.val_equiv.clone(),
        proof_obligations: Vec::new(),
        alternative_realizations: Vec::new(),
        incomplete_fusion_cuts: Vec::new(),
    };

    let graph = crate::planning::plan_graph::build_plan_graph_from_composed_for_device_spec(
        &probe_region,
        ctx.device,
        u32::try_from(m_val).ok(),
        None,
        None,
        None,
    )
    .ok()?;

    let is_prefill = matches!(ctx.regime, RegionDispatchRegime::Prefill { .. });
    let outcomes = crate::planning::partition::probe_single_launch_admission(
        &graph,
        &probe_region.program,
        is_prefill,
        ctx.device,
        collect_mma_tiles,
    )
    .ok()?;
    let mut summary = JointSmemProbeSummary::default();
    for (smem_bytes, mma_key) in outcomes {
        let Some(aligned_kernel_smem) = align_up_shared_scratch_bytes(u64::from(smem_bytes)) else {
            continue;
        };
        let Some(joint_smem) = aligned_kernel_smem.checked_add(extra_scratch_smem_bytes) else {
            continue;
        };
        if joint_smem > avail_smem {
            continue;
        }
        summary.has_clean_fit = true;
        if let Some(key) = mma_key {
            let ctas = smem_ctas_per_sm(ctx.device, joint_smem);
            summary
                .mma_tiles
                .entry(key)
                .and_modify(|prev| *prev = (*prev).max(ctas))
                .or_insert(ctas);
        }
    }

    Some(summary)
}

#[allow(clippy::type_complexity)]
fn build_fused_prologue_contract_stmt(
    p_sid: StmtId,
    p_stmt: Statement,
    c_sid: StmtId,
    c_stmt: Statement,
    p_orig: Option<SourceOrigin>,
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
    alloc: &mut CanonicalIdAllocator,
) -> (
    StmtId,
    Statement,
    Option<WorkDomainRecord>,
    Option<(StmtId, SourceOrigin)>,
) {
    let Statement::ParFor {
        domain: p_domain,
        mut axes,
        body: mut p_body,
    } = p_stmt
    else {
        unreachable!()
    };
    let Statement::ParFor {
        domain: c_domain,
        axes: mut c_axes,
        body: mut c_body,
    } = c_stmt
    else {
        unreachable!()
    };

    let outer_row_dom = axes.remove(0);
    let p_row_axis = iter_domain_axis(&outer_row_dom).unwrap();
    let c_row_dom = c_axes.remove(0);
    let c_row_axis = iter_domain_axis(&c_row_dom).unwrap();
    let row_subst = HashMap::from([(c_row_axis, AxisSubst::Axis(p_row_axis))]);
    for ax in &mut c_axes {
        subst_axes_in_iter_domain(ax, &row_subst);
    }
    subst_axes_in_block(&mut c_body, &row_subst);

    if axes.is_empty() {
        let mut fused_body = p_body;
        fused_body.stmts.push((
            c_sid,
            Statement::ParFor {
                domain: c_domain,
                axes: c_axes,
                body: c_body,
            },
        ));
        let fused = Statement::ParFor {
            domain: p_domain,
            axes: vec![outer_row_dom],
            body: fused_body,
        };
        (p_sid, fused, None, None)
    } else {
        let outer_sid = alloc.fresh_stmt();
        let outer_scope = alloc.fresh_scope();
        let outer_domain = alloc.fresh_domain();
        let wd = WorkDomainRecord {
            id: outer_domain,
            kind: seismic_loop_ir::WorkDomainKind::Parallel,
            has_observable_side_effect: true,
            status: seismic_loop_ir::WorkDomainStatus::Unassigned,
        };
        let orig_entry = p_orig.map(|orig| (outer_sid, orig));

        let mut hoisted_reduces: Vec<(StmtId, Statement)> = Vec::new();
        let inner_non_empty = axes.iter().all(|d| match d {
            IterationDomain::Range {
                start, end, step, ..
            } => {
                val_equiv.eval_sym_u64(start) == Some(0)
                    && val_equiv.eval_sym_u64(step) == Some(1)
                    && val_equiv.eval_sym_u64(end).is_some_and(|e| e > 0)
            }
            _ => false,
        });
        if inner_non_empty {
            let inner_axis_set: HashSet<AxisId> = axes.iter().filter_map(iter_domain_axis).collect();
            let mut local_defs: HashSet<ValId> = HashSet::new();
            let mut prior_writes: HashSet<TensorId> = HashSet::new();
            let mut keep_stmts = Vec::with_capacity(p_body.stmts.len());
            for (sid, st) in p_body.stmts {
                let can_hoist_reduce = match &st {
                    Statement::Reduce {
                        iter_domain,
                        pre_prune_body: None,
                        prune: None,
                        element_body,
                        outputs,
                        ..
                    } if outputs
                        .iter()
                        .all(|o| matches!(o, ReduceOutput::Scalar { .. })) =>
                    {
                        let mut used_vals = HashSet::new();
                        collect_stmt_used_vals(&st, &mut used_vals);
                        let mut r_reads = HashSet::new();
                        let mut r_writes = HashSet::new();
                        collect_stmt_rw_tensors(&st, &mut r_reads, &mut r_writes);
                        let dom_clean = match iter_domain {
                            IterationDomain::Range {
                                start, end, step, ..
                            } => {
                                !sym_mentions_any_axis(start, &inner_axis_set)
                                    && !sym_mentions_any_axis(end, &inner_axis_set)
                                    && !sym_mentions_any_axis(step, &inner_axis_set)
                            }
                            _ => false,
                        };
                        dom_clean
                            && r_writes.is_empty()
                            && used_vals.is_disjoint(&local_defs)
                            && r_reads.is_disjoint(&prior_writes)
                            && !storages_may_overlap(views, &r_reads, &prior_writes)
                            && !block_mentions_any_axis(element_body, &inner_axis_set)
                    }
                    _ => false,
                };
                if can_hoist_reduce {
                    hoisted_reduces.push((sid, st));
                } else {
                    if let Some(v) = stmt_defined_top_val(&st) {
                        local_defs.insert(v);
                    }
                    let mut dummy_r = HashSet::new();
                    collect_stmt_rw_tensors(&st, &mut dummy_r, &mut prior_writes);
                    keep_stmts.push((sid, st));
                }
            }
            p_body.stmts = keep_stmts;
        }

        let mut outer_stmts = hoisted_reduces;
        outer_stmts.push((
            p_sid,
            Statement::ParFor {
                domain: p_domain,
                axes,
                body: p_body,
            },
        ));
        outer_stmts.push((
            c_sid,
            Statement::ParFor {
                domain: c_domain,
                axes: c_axes,
                body: c_body,
            },
        ));

        let fused = Statement::ParFor {
            domain: outer_domain,
            axes: vec![outer_row_dom],
            body: ComputationBlock {
                scope: outer_scope,
                domain: outer_domain,
                params: Vec::new(),
                stmts: outer_stmts,
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        };
        (outer_sid, fused, Some(wd), orig_entry)
    }
}

fn apply_vertical_fusion_bits(
    base_stmts: &[(StmtId, Statement)],
    base_work_domains: &[WorkDomainRecord],
    base_stmt_origin_map: &HashMap<StmtId, SourceOrigin>,
    base_alloc: &CanonicalIdAllocator,
    choices: &[LegalVerticalChoice],
    bits: &[bool],
    views: &[ViewDecl],
    val_equiv: &ValEquiv,
) -> VerticalFusionSnapshot {
    let mut stmts = base_stmts.to_vec();
    let mut work_domains = base_work_domains.to_vec();
    let mut stmt_origin_map = base_stmt_origin_map.clone();
    let mut alloc = base_alloc.clone();
    let fuse_set: HashSet<StmtId> = choices
        .iter()
        .zip(bits.iter())
        .filter_map(|(ch, &fuse)| fuse.then_some(ch.p_sid))
        .collect();

    let mut j = 0;
    while j + 1 < stmts.len() {
        if fuse_set.contains(&stmts[j].0) {
            let (p_sid, p_stmt) = stmts[j].clone();
            let (c_sid, c_stmt) = stmts[j + 1].clone();
            let p_orig = stmt_origin_map.get(&p_sid).copied();
            let (fused_sid, fused_stmt, new_wd, new_orig) = build_fused_prologue_contract_stmt(
                p_sid,
                p_stmt,
                c_sid,
                c_stmt,
                p_orig,
                views,
                val_equiv,
                &mut alloc,
            );
            if let Some(wd) = new_wd {
                work_domains.push(wd);
            }
            if let Some((sid, orig)) = new_orig {
                stmt_origin_map.insert(sid, orig);
            }
            stmts.remove(j + 1);
            stmts[j] = (fused_sid, fused_stmt);
        }
        j += 1;
    }

    let decisions = choices
        .iter()
        .zip(bits.iter())
        .map(|(ch, &fused)| VerticalFusionDecisionKey {
            producer_origin: ch.producer_origin,
            consumer_origin: ch.consumer_origin,
            site_index: ch.site_index,
            fused,
        })
        .collect();

    VerticalFusionSnapshot {
        stmts,
        work_domains,
        stmt_origin_map,
        alloc,
        decisions,
    }
}

/// Discover every independent legal vertical prologue->contraction fusion pair in
/// `stmts`, commit the primary realization, and enumerate all independently reachable
/// subset realizations (`2^k` exact combinations for `k <= MAX_EXACT_VERTICAL_CHOICE_PAIRS`,
/// or a bounded set plus an explicit [`crate::planning::providers::FrontierCut::Provider`]
/// residual when `k > MAX_EXACT_VERTICAL_CHOICE_PAIRS`).
///
/// Exact dominance & reachability contract:
/// - **Fail-closed on unknown**: if EITHER the fused probe OR the unfused probe fails (`None`),
///   that pair is NOT admitted as a legal fusion choice.
/// - **Never evict all MMA**: if unfused has clean MMA tiles (`ComputeDemand::uses_matrix_unit()`)
///   and fused has zero clean MMA fits, that pair is NOT admitted.
/// - **Strict MMA tile & residency preservation**: if unfused has clean MMA tiles and fused
///   evicts ANY unfused MMA tile, reduces SMEM-limited CTA residency (`ctas_per_sm`) on ANY
///   unfused MMA tile, or adds scratch SMEM on a shared-pool register-union-tax device, primary
///   keeps that pair unfused (`primary_fused = false`) while still including both `false` and
///   `true` in the enumerated multi-pair subset realizations.
/// - **Complete multi-pair mixed-winner coverage**: for `k` independent legal pairs within
///   `MAX_EXACT_VERTICAL_CHOICE_PAIRS`, ALL `2^k` combinations (including mixed `{F, U}` and
///   `{U, F}`) are emitted with strictly distinct [`ComposedRegionCacheKey`]s.
///
/// Runs strictly AFTER horizontal sibling fusion so multi-consumer norms (e.g. `dense_expand`'s
/// `x` shared by `gate` and `up`) collapse to single-consumer before vertical fusion.
fn fuse_row_local_prologues_into_contracts(
    stmts: &mut Vec<(StmtId, Statement)>,
    work_domains: &mut Vec<WorkDomainRecord>,
    alloc: &mut CanonicalIdAllocator,
    stmt_origin_map: &mut HashMap<StmtId, SourceOrigin>,
    ctx: &VerticalFusionContext<'_>,
) -> VerticalFusionResult {
    let empty = VerticalFusionResult {
        primary_decisions: Vec::new(),
        alternative_snapshots: Vec::new(),
        incomplete_cuts: Vec::new(),
    };
    let avail_smem = u64::from(
        crate::physics::device_avail_smem_per_cta(ctx.device)
            .min(crate::physics::device_max_smem_per_sm_for_spec(ctx.device)),
    );
    if avail_smem == 0 || stmts.len() < 2 {
        return empty;
    }
    let supports_shared_u16 = ctx.device.capabilities().storage.workgroup_16bit;
    let local_scratch_set: HashSet<TensorId> = ctx.local_scratches.iter().copied().collect();
    let views = ctx.views;
    let val_equiv = ctx.val_equiv;
    let has_matrix_atoms = !ctx.device.capabilities().matrix_atoms.is_empty();
    let has_shared_pool_tax = device_has_shared_pool_union_tax(ctx.device);

    // Phase 1: Discover every disjoint independent legal vertical-fusion choice site
    // without mutating `stmts`. Because producers never contain a `Contract` and
    // consumers always contain a `Contract`, adjacent eligible pairs are disjoint.
    let mut choices: Vec<LegalVerticalChoice> = Vec::new();
    let mut i = 0;
    while i + 1 < stmts.len() {
        let candidate_info: Option<(u64, u64)> = match (&stmts[i].1, &stmts[i + 1].1) {
            (
                Statement::ParFor {
                    axes: p_axes,
                    body: p_body,
                    ..
                },
                Statement::ParFor {
                    axes: c_axes,
                    body: c_body,
                    ..
                },
            ) if !p_axes.is_empty()
                && c_axes.len() >= 2
                && p_body.yields.is_empty()
                && c_body.yields.is_empty()
                && !block_contains_contract(p_body)
                && block_contains_contract(c_body)
                && !block_has_sync_or_protocol_stmt(p_body)
                && !block_has_sync_or_protocol_stmt(c_body)
                && !block_has_complex_control_for_indep_merge(p_body)
                && !block_has_complex_control_for_indep_merge(c_body)
                && val_equiv.iter_domains_equal(&p_axes[0], &c_axes[0]) =>
            {
                (|| -> Option<(u64, u64)> {
                    let IterationDomain::Range {
                        axis: p_row,
                        start: ps,
                        end: p_end,
                        step: pst,
                    } = &p_axes[0]
                    else {
                        return None;
                    };
                    let c_row = iter_domain_axis(&c_axes[0])?;
                    if val_equiv.eval_sym_u64(ps) != Some(0)
                        || val_equiv.eval_sym_u64(pst) != Some(1)
                    {
                        return None;
                    }
                    let m_val = val_equiv.eval_sym_u64(p_end)?;
                    if m_val == 0 {
                        return None;
                    }

                    let p_written = collect_written_tensors(p_body);
                    let p_read = collect_read_tensors(p_body);
                    let c_written = collect_written_tensors(c_body);
                    let c_read = collect_read_tensors(c_body);
                    let raw_deps: Vec<TensorId> = p_written.intersection(&c_read).copied().collect();
                    if raw_deps.is_empty() {
                        return None;
                    }
                    if !p_read.is_disjoint(&c_written)
                        || !p_written.is_disjoint(&c_written)
                        || storages_may_overlap(views, &p_read, &c_written)
                        || storages_may_overlap(views, &p_written, &c_written)
                    {
                        return None;
                    }

                    let mut referenced_elsewhere = HashSet::new();
                    for (idx, (_, st)) in stmts.iter().enumerate() {
                        if idx != i && idx != i + 1 {
                            collect_all_referenced_tensors_stmt(st, &mut referenced_elsewhere);
                        }
                    }
                    let mut total_dep_bytes = 0u64;
                    for &t in &raw_deps {
                        if !local_scratch_set.contains(&t) || referenced_elsewhere.contains(&t) {
                            return None;
                        }
                        let (pv, role) = physical_view_with_role(views, t)?;
                        if role != TensorRole::Scratch
                            || pv.slab.is_some()
                            || storage_is_shared_by_distinct_tensor(views, t, pv.storage)
                        {
                            return None;
                        }
                        let dtype_smem_ok = !matches!(
                            pv.decoded_dtype,
                            seismic_lang::types::DType::F16 | seismic_lang::types::DType::BF16
                        ) || supports_shared_u16;
                        if !dtype_smem_ok {
                            return None;
                        }
                        if !block_accesses_strictly_row_local(p_body, t, *p_row)
                            || !block_accesses_strictly_row_local(c_body, t, c_row)
                        {
                            return None;
                        }
                        let mut bytes =
                            u64::from(crate::scratch::shared_scratch_elem_bytes(pv.decoded_dtype));
                        for ext in &pv.extents {
                            let n = val_equiv.eval_sym_u64(ext)?;
                            bytes = bytes.checked_mul(n)?;
                        }
                        if bytes == 0 {
                            return None;
                        }
                        let aligned_bytes = align_up_shared_scratch_bytes(bytes)?;
                        total_dep_bytes = total_dep_bytes.checked_add(aligned_bytes)?;
                    }
                    (total_dep_bytes <= avail_smem).then_some((m_val, total_dep_bytes))
                })()
            }
            _ => None,
        };

        let Some((m_val, total_dep_bytes)) = candidate_info else {
            i += 1;
            continue;
        };

        let mut trial_alloc = alloc.clone();
        let (p_sid, p_stmt) = stmts[i].clone();
        let (c_sid, c_stmt) = stmts[i + 1].clone();
        let p_orig = stmt_origin_map.get(&p_sid).copied();
        let c_orig = stmt_origin_map.get(&c_sid).copied();
        let (fused_sid, fused_stmt, new_work_domain, new_origin) =
            build_fused_prologue_contract_stmt(
                p_sid,
                p_stmt,
                c_sid,
                c_stmt,
                p_orig,
                views,
                val_equiv,
                &mut trial_alloc,
            );

        let Some(fused_probe) = probe_joint_smem_admission(
            vec![(fused_sid, fused_stmt)],
            work_domains,
            new_work_domain,
            stmt_origin_map,
            new_origin,
            total_dep_bytes,
            avail_smem,
            m_val,
            has_matrix_atoms,
            ctx,
        ) else {
            i += 1;
            continue;
        };
        if !fused_probe.has_clean_fit {
            i += 1;
            continue;
        }

        let strict_mma_preserved = if has_matrix_atoms {
            let Some(unfused_probe) = probe_joint_smem_admission(
                vec![stmts[i + 1].clone()],
                work_domains,
                None,
                stmt_origin_map,
                None,
                0,
                avail_smem,
                m_val,
                true,
                ctx,
            ) else {
                // Unknown unfused probe MUST fail closed.
                i += 1;
                continue;
            };
            if !unfused_probe.mma_tiles.is_empty() {
                if fused_probe.mma_tiles.is_empty() {
                    // Evicts every MMA tile: refuse fusion.
                    i += 1;
                    continue;
                }
                let every_tile_and_residency_kept =
                    unfused_probe
                        .mma_tiles
                        .iter()
                        .all(|(tile_key, &unfused_ctas)| {
                            fused_probe
                                .mma_tiles
                                .get(tile_key)
                                .is_some_and(|&fused_ctas| fused_ctas >= unfused_ctas)
                        });
                every_tile_and_residency_kept && !(total_dep_bytes > 0 && has_shared_pool_tax)
            } else {
                true
            }
        } else {
            true
        };

        let site_index = choices.len() as u32;
        choices.push(LegalVerticalChoice {
            p_sid,
            producer_origin: p_orig,
            consumer_origin: c_orig,
            site_index,
            primary_fused: strict_mma_preserved,
        });
        i += 2;
    }

    if choices.is_empty() {
        return empty;
    }

    // Phase 2: Build primary + all subset alternative realizations (exact 2^k when
    // k <= MAX_EXACT_VERTICAL_CHOICE_PAIRS; bounded + explicit FrontierCut::Provider
    // residual when k > MAX_EXACT_VERTICAL_CHOICE_PAIRS).
    let k = choices.len();
    let primary_bits: Vec<bool> = choices.iter().map(|c| c.primary_fused).collect();
    let mut alt_bitvecs: Vec<Vec<bool>> = Vec::new();
    let mut incomplete_cuts: Vec<crate::planning::providers::FrontierCut> = Vec::new();

    if k <= MAX_EXACT_VERTICAL_CHOICE_PAIRS {
        let total = 1usize << k;
        for mask in 0..total {
            let bits: Vec<bool> = (0..k).map(|bit| (mask & (1usize << bit)) != 0).collect();
            if bits != primary_bits {
                alt_bitvecs.push(bits);
            }
        }
    } else {
        let mut seen: HashSet<Vec<bool>> = HashSet::new();
        seen.insert(primary_bits.clone());
        let mut push_unique = |bits: Vec<bool>| {
            if alt_bitvecs.len() + 1 < MAX_BOUNDED_VERTICAL_REALIZATIONS && seen.insert(bits.clone())
            {
                alt_bitvecs.push(bits);
            }
        };
        push_unique(vec![false; k]);
        push_unique(vec![true; k]);
        for flip in 0..k {
            let mut neighbor = primary_bits.clone();
            neighbor[flip] = !neighbor[flip];
            push_unique(neighbor);
        }
        let retained_count = 1 + alt_bitvecs.len();
        incomplete_cuts.push(crate::planning::providers::FrontierCut::Provider {
            detail: format!(
                "vertical prologue-contraction fusion has {k} independent legal pairs (2^{k} realizations > exact bound 2^{MAX_EXACT_VERTICAL_CHOICE_PAIRS}); retained {retained_count} realizations"
            ),
        });
    }

    let base_stmts = stmts.clone();
    let base_work_domains = work_domains.clone();
    let base_stmt_origin_map = stmt_origin_map.clone();
    let base_alloc = alloc.clone();

    let primary_snap = apply_vertical_fusion_bits(
        &base_stmts,
        &base_work_domains,
        &base_stmt_origin_map,
        &base_alloc,
        &choices,
        &primary_bits,
        views,
        val_equiv,
    );
    *stmts = primary_snap.stmts;
    *work_domains = primary_snap.work_domains;
    *stmt_origin_map = primary_snap.stmt_origin_map;
    *alloc = primary_snap.alloc;

    let alternative_snapshots: Vec<VerticalFusionSnapshot> = alt_bitvecs
        .into_iter()
        .map(|bits| {
            apply_vertical_fusion_bits(
                &base_stmts,
                &base_work_domains,
                &base_stmt_origin_map,
                &base_alloc,
                &choices,
                &bits,
                views,
                val_equiv,
            )
        })
        .collect();

    VerticalFusionResult {
        primary_decisions: primary_snap.decisions,
        alternative_snapshots,
        incomplete_cuts,
    }
}

fn is_pure_flat_pointwise_par_for(stmt: &Statement) -> bool {
    let Statement::ParFor { axes, body, .. } = stmt else {
        return false;
    };
    !axes.is_empty()
        && body.yields.is_empty()
        && body.local_scratches.is_empty()
        && !block_contains_contract(body)
        && !block_has_sync_or_protocol_stmt(body)
        && !block_has_complex_control_for_indep_merge(body)
        && body.stmts.iter().all(|(_, st)| {
            matches!(
                st,
                Statement::Let { .. }
                    | Statement::DivRem { .. }
                    | Statement::Load { .. }
                    | Statement::Store { .. }
            )
        })
}

/// Partition pure flat multi-store independent pointwise `ParFor`s into adjacent
/// same-domain `ParFor`s and coalesce hazard-free independent same-domain pointwise
/// `ParFor`s next to each other so `partition.rs::couple_adjacent_same_domain_top_par_fors`
/// couples every compatible group into a single kernel launch.
fn coalesce_and_partition_independent_pointwise_par_fors(
    stmts: &mut Vec<(StmtId, Statement)>,
    views: &[ViewDecl],
    work_domains: &mut Vec<WorkDomainRecord>,
    val_equiv: &ValEquiv,
    alloc: &mut CanonicalIdAllocator,
    stmt_origin_map: &mut HashMap<StmtId, SourceOrigin>,
) {
    // Part A: Split pure flat multi-store independent pointwise `ParFor`s into K
    // adjacent same-domain `ParFor`s (preserving exact storage non-aliasing and SSA).
    let mut idx = 0;
    while idx < stmts.len() {
        let should_split = if is_pure_flat_pointwise_par_for(&stmts[idx].1) {
            let Statement::ParFor { body, .. } = &stmts[idx].1 else {
                unreachable!()
            };
            let store_indices: Vec<usize> = body
                .stmts
                .iter()
                .enumerate()
                .filter_map(|(si, (_, st))| matches!(st, Statement::Store { .. }).then_some(si))
                .collect();
            if store_indices.len() >= 2 {
                // Verify all stores write to strictly distinct storages that do not
                // overlap any load inside the same ParFor (zero intra-body RAW/WAR/WAW).
                let reads = collect_read_tensors(body);
                let mut store_storages = HashSet::new();
                let mut disjoint = true;
                for &si in &store_indices {
                    if let Statement::Store { tensor, .. } = &body.stmts[si].1 {
                        if let Some((pv, _)) = physical_view_with_role(views, *tensor) {
                            let wset = HashSet::from([*tensor]);
                            if !store_storages.insert(pv.storage)
                                || storages_may_overlap(views, &reads, &wset)
                            {
                                disjoint = false;
                                break;
                            }
                        } else {
                            disjoint = false;
                            break;
                        }
                    }
                }
                disjoint.then_some(store_indices)
            } else {
                None
            }
        } else {
            None
        };

        let Some(store_indices) = should_split else {
            idx += 1;
            continue;
        };

        let (orig_sid, orig_stmt) = stmts.remove(idx);
        let orig_origin = stmt_origin_map.get(&orig_sid).copied();
        let Statement::ParFor { axes, body, .. } = orig_stmt else {
            unreachable!()
        };

        // Map each local SSA def -> statement index inside `body.stmts`.
        let mut def_pos: HashMap<ValId, usize> = HashMap::new();
        for (si, (_, st)) in body.stmts.iter().enumerate() {
            if let Some(v) = stmt_defined_top_val(st) {
                def_pos.insert(v, si);
            }
        }

        let mut replacement = Vec::with_capacity(store_indices.len());
        for &store_si in &store_indices {
            let mut needed_idx: HashSet<usize> = HashSet::from([store_si]);
            let mut stack = vec![store_si];
            while let Some(cur) = stack.pop() {
                let mut used = HashSet::new();
                collect_stmt_used_vals(&body.stmts[cur].1, &mut used);
                for v in used {
                    if let Some(&di) = def_pos.get(&v) {
                        if di < cur && needed_idx.insert(di) {
                            stack.push(di);
                        }
                    }
                }
            }
            let mut slice_indices: Vec<usize> = needed_idx.into_iter().collect();
            slice_indices.sort_unstable();
            let sub_block = ComputationBlock {
                scope: body.scope,
                domain: body.domain,
                params: Vec::new(),
                stmts: slice_indices
                    .into_iter()
                    .map(|si| body.stmts[si].clone())
                    .collect(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            };
            let mut cloned_body =
                clone_block_with_local_alpha_rename(&sub_block, alloc, Some(stmt_origin_map));
            let mut new_axes = Vec::with_capacity(axes.len());
            let mut axis_subst = HashMap::new();
            for ax_dom in &axes {
                let mut cloned_dom = ax_dom.clone();
                if let Some(old_ax) = iter_domain_axis(ax_dom) {
                    let fresh_ax = alloc.fresh_axis();
                    axis_subst.insert(old_ax, AxisSubst::Axis(fresh_ax));
                    match &mut cloned_dom {
                        IterationDomain::Range { axis, .. }
                        | IterationDomain::RaggedRange { axis, .. }
                        | IterationDomain::SpanList { axis, .. } => *axis = fresh_ax,
                        IterationDomain::Chained { .. } => {}
                    }
                }
                new_axes.push(cloned_dom);
            }
            subst_axes_in_block(&mut cloned_body, &axis_subst);
            let new_domain = alloc.fresh_domain();
            cloned_body.domain = new_domain;
            work_domains.push(WorkDomainRecord {
                id: new_domain,
                kind: seismic_loop_ir::WorkDomainKind::Parallel,
                has_observable_side_effect: true,
                status: seismic_loop_ir::WorkDomainStatus::Unassigned,
            });
            let new_sid = alloc.fresh_stmt();
            if let Some(orig) = orig_origin {
                stmt_origin_map.insert(new_sid, orig);
            }
            replacement.push((
                new_sid,
                Statement::ParFor {
                    domain: new_domain,
                    axes: new_axes,
                    body: cloned_body,
                },
            ));
        }
        let added = replacement.len();
        stmts.splice(idx..idx, replacement);
        idx += added;
    }

    // Part B: Coalesce hazard-free independent same-domain pointwise `ParFor`s so
    // they become adjacent for `couple_adjacent_same_domain_top_par_fors`.
    let mut i = 0;
    while i + 2 < stmts.len() {
        if !is_pure_flat_pointwise_par_for(&stmts[i].1) {
            i += 1;
            continue;
        }
        let Statement::ParFor { axes: ref a_axes, .. } = stmts[i].1 else {
            unreachable!()
        };
        let mut found_j = None;
        for j in (i + 2)..stmts.len() {
            if !is_pure_flat_pointwise_par_for(&stmts[j].1) {
                continue;
            }
            let Statement::ParFor { axes: ref b_axes, .. } = stmts[j].1 else {
                unreachable!()
            };
            if a_axes.len() != b_axes.len()
                || !a_axes
                    .iter()
                    .zip(b_axes.iter())
                    .all(|(x, y)| val_equiv.iter_domains_equal(x, y))
            {
                continue;
            }
            if !stmts_hazard_free_for_reorder(&stmts[i].1, &stmts[j].1, views) {
                continue;
            }
            let can_move = ((i + 1)..j)
                .all(|k| stmts_hazard_free_for_reorder(&stmts[k].1, &stmts[j].1, views));
            if can_move {
                found_j = Some(j);
                break;
            }
        }
        if let Some(j) = found_j {
            let moved = stmts.remove(j);
            stmts.insert(i + 1, moved);
        }
        i += 1;
    }
}

/// Prune `UseEdge`s referencing statements or values removed by dead-init elimination
/// or direct-terminal-store `Let` inlining so `verify_computation` stays clean.
fn prune_dead_use_edges(
    params: &[RegionParam],
    stmts: &[(StmtId, Statement)],
    use_edges: &mut Vec<UseEdge>,
) {
    if use_edges.is_empty() {
        return;
    }
    let mut live_stmts = HashSet::new();
    let mut live_vals = HashSet::new();
    for p in params {
        if let RegionParam::Scalar(v, _) = p {
            live_vals.insert(*v);
        }
    }
    fn scan(block: &ComputationBlock, live_stmts: &mut HashSet<StmtId>, live_vals: &mut HashSet<ValId>) {
        for p in &block.params {
            if let RegionParam::Scalar(v, _) = p {
                live_vals.insert(*v);
            }
        }
        for (sid, st) in &block.stmts {
            live_stmts.insert(*sid);
            match st {
                Statement::Let { dst, .. }
                | Statement::DivRem { dst, .. }
                | Statement::Load { dst, .. } => {
                    live_vals.insert(*dst);
                }
                Statement::ParFor { body, .. }
                | Statement::SeqFor { body, .. }
                | Statement::ReduceByIndex { body, .. } => scan(body, live_stmts, live_vals),
                Statement::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    scan(then_block, live_stmts, live_vals);
                    scan(else_block, live_stmts, live_vals);
                    for (p, _, _) in joins {
                        if let RegionParam::Scalar(v, _) = p {
                            live_vals.insert(*v);
                        }
                    }
                }
                Statement::While {
                    cond_block,
                    carries,
                    body,
                    ..
                } => {
                    scan(cond_block, live_stmts, live_vals);
                    for (v, _, _, _) in carries {
                        live_vals.insert(*v);
                    }
                    scan(body, live_stmts, live_vals);
                }
                Statement::Contract(spec) => {
                    for &(v, _) in &spec.outputs {
                        live_vals.insert(v);
                    }
                    if let Some(ep) = &spec.epilogue {
                        live_vals.insert(ep.accum_val);
                        scan(&ep.body, live_stmts, live_vals);
                    }
                }
                Statement::Reduce {
                    pre_prune_body,
                    element_body,
                    outputs,
                    ..
                } => {
                    if let Some(b) = pre_prune_body {
                        scan(b, live_stmts, live_vals);
                    }
                    scan(element_body, live_stmts, live_vals);
                    for o in outputs {
                        if let ReduceOutput::Scalar { dst, .. } = o {
                            live_vals.insert(*dst);
                        }
                    }
                }
                Statement::Scan { law, state_out, .. } => {
                    if let RecurrenceLaw::OrderedStep { step_body, .. } = law {
                        scan(step_body, live_stmts, live_vals);
                    }
                    for p in state_out {
                        if let RegionParam::Scalar(v, _) = p {
                            live_vals.insert(*v);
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
                    scan(&ready_arm.body, live_stmts, live_vals);
                    scan(&timed_out_arm.body, live_stmts, live_vals);
                    scan(&cancelled_arm.body, live_stmts, live_vals);
                    for (p, _, _, _) in joins {
                        if let RegionParam::Scalar(v, _) = p {
                            live_vals.insert(*v);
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
                    scan(item_body, live_stmts, live_vals);
                    scan(&ready_arm.body, live_stmts, live_vals);
                    scan(&timed_out_arm.body, live_stmts, live_vals);
                    scan(&cancelled_arm.body, live_stmts, live_vals);
                    for (p, _, _, _) in joins {
                        if let RegionParam::Scalar(v, _) = p {
                            live_vals.insert(*v);
                        }
                    }
                }
                Statement::RingPeek { status_out, .. } => {
                    live_vals.insert(*status_out);
                }
                _ => {}
            }
        }
    }
    let root = ComputationBlock {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts: stmts.to_vec(),
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    scan(&root, &mut live_stmts, &mut live_vals);
    use_edges.retain(|e| live_stmts.contains(&e.consumer) && live_vals.contains(&e.val));
}

#[derive(Clone, Copy)]
enum AxisSubst {
    Axis(AxisId),
    Zero,
    Const(i64),
}

fn subst_axes_in_sym(expr: &mut SymExpr, subst: &HashMap<AxisId, AxisSubst>) {
    match expr {
        SymExpr::Axis(a) => {
            if let Some(&rep) = subst.get(a) {
                match rep {
                    AxisSubst::Axis(new_a) => *a = new_a,
                    AxisSubst::Zero => *expr = SymExpr::Const(0),
                    AxisSubst::Const(c) => *expr = SymExpr::Const(c),
                }
            }
        }
        SymExpr::Add(l, r)
        | SymExpr::Sub(l, r)
        | SymExpr::Mul(l, r)
        | SymExpr::FloorDiv(l, r)
        | SymExpr::CeilDiv(l, r)
        | SymExpr::Max(l, r)
        | SymExpr::Min(l, r) => {
            subst_axes_in_sym(l, subst);
            subst_axes_in_sym(r, subst);
        }
        SymExpr::Const(_) | SymExpr::Param(_) | SymExpr::Extent { .. } => {}
    }
}

fn subst_axes_in_pure(expr: &mut PureExpr, subst: &HashMap<AxisId, AxisSubst>) {
    match expr {
        PureExpr::Axis(a) => {
            if let Some(&rep) = subst.get(a) {
                match rep {
                    AxisSubst::Axis(new_a) => *a = new_a,
                    AxisSubst::Zero => *expr = PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::I32(0)),
                    AxisSubst::Const(c) => *expr = PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::I32(c as i32)),
                }
            }
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => subst_axes_in_pure(arg, subst),
        PureExpr::Math { args, .. } => {
            for a in args {
                subst_axes_in_pure(a, subst);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            subst_axes_in_pure(lhs, subst);
            subst_axes_in_pure(rhs, subst);
        }
        PureExpr::Fma { a, b, c, .. } => {
            subst_axes_in_pure(a, subst);
            subst_axes_in_pure(b, subst);
            subst_axes_in_pure(c, subst);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            subst_axes_in_pure(cond, subst);
            subst_axes_in_pure(then_val, subst);
            subst_axes_in_pure(else_val, subst);
        }
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => {}
    }
}

fn subst_axes_in_region_value(rv: &mut RegionValue, subst: &HashMap<AxisId, AxisSubst>) {
    match rv {
        RegionValue::Scalar(e, _) => subst_axes_in_pure(e, subst),
        RegionValue::Tuple(vs) => {
            for v in vs {
                subst_axes_in_region_value(v, subst);
            }
        }
        RegionValue::Tensor(_) => {}
    }
}

fn subst_axes_in_iter_domain(dom: &mut IterationDomain, subst: &HashMap<AxisId, AxisSubst>) {
    match dom {
        IterationDomain::Range {
            start, end, step, ..
        } => {
            subst_axes_in_sym(start, subst);
            subst_axes_in_sym(end, subst);
            subst_axes_in_sym(step, subst);
        }
        IterationDomain::RaggedRange { start, end, .. } => {
            subst_axes_in_pure(start, subst);
            subst_axes_in_pure(end, subst);
        }
        IterationDomain::SpanList {
            outer_indices,
            span_count,
            ..
        } => {
            for e in outer_indices {
                subst_axes_in_pure(e, subst);
            }
            subst_axes_in_sym(span_count, subst);
        }
        IterationDomain::Chained { segments, .. } => {
            for s in segments {
                subst_axes_in_iter_domain(s, subst);
            }
        }
    }
}

fn subst_axes_in_block(block: &mut ComputationBlock, subst: &HashMap<AxisId, AxisSubst>) {
    for (_, st) in &mut block.stmts {
        match st {
            Statement::Let { expr, .. } => subst_axes_in_pure(expr, subst),
            Statement::DivRem { lhs, rhs, .. } => {
                subst_axes_in_pure(lhs, subst);
                subst_axes_in_pure(rhs, subst);
            }
            Statement::Load { indices, .. } => {
                for e in indices {
                    subst_axes_in_pure(e, subst);
                }
            }
            Statement::Store { indices, value, .. } => {
                for e in indices {
                    subst_axes_in_pure(e, subst);
                }
                subst_axes_in_pure(value, subst);
            }
            Statement::Repack {
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                for e in src_batch_indices {
                    subst_axes_in_pure(e, subst);
                }
                if let Some(off) = src_byte_offset {
                    subst_axes_in_pure(off, subst);
                }
                for e in dst_batch_indices {
                    subst_axes_in_pure(e, subst);
                }
                if let Some(ru) = row_unit {
                    subst_axes_in_pure(ru, subst);
                }
                subst_axes_in_pure(k_unit, subst);
            }
            Statement::Check { cond, .. } => subst_axes_in_pure(cond, subst),
            Statement::Return { value } => subst_axes_in_region_value(value, subst),
            Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
                for a in axes {
                    subst_axes_in_iter_domain(a, subst);
                }
                subst_axes_in_block(body, subst);
            }
            Statement::ReduceByIndex {
                iter_domain, body, ..
            } => {
                subst_axes_in_iter_domain(iter_domain, subst);
                subst_axes_in_block(body, subst);
            }
            Statement::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                subst_axes_in_pure(cond, subst);
                subst_axes_in_block(then_block, subst);
                subst_axes_in_block(else_block, subst);
                for (_, t, e) in joins {
                    subst_axes_in_region_value(t, subst);
                    subst_axes_in_region_value(e, subst);
                }
            }
            Statement::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                subst_axes_in_block(cond_block, subst);
                subst_axes_in_pure(cond, subst);
                for (_, _, init, next) in carries {
                    subst_axes_in_pure(init, subst);
                    subst_axes_in_pure(next, subst);
                }
                subst_axes_in_block(body, subst);
            }
            Statement::Contract(c) => {
                for axes in [
                    &mut c.batch_axes,
                    &mut c.m_axes,
                    &mut c.n_axes,
                    &mut c.k_axes,
                ] {
                    axes.retain_mut(|ca| {
                        subst_axes_in_sym(&mut ca.extent, subst);
                        match subst.get(&ca.axis) {
                            Some(&AxisSubst::Axis(new_a)) => {
                                ca.axis = new_a;
                                true
                            }
                            Some(AxisSubst::Zero | AxisSubst::Const(_)) => false,
                            None => true,
                        }
                    });
                }
                for e in &mut c.lhs.access_map {
                    subst_axes_in_pure(e, subst);
                }
                for e in &mut c.rhs.access_map {
                    subst_axes_in_pure(e, subst);
                }
                if let Some(ep) = &mut c.epilogue {
                    subst_axes_in_block(&mut ep.body, subst);
                }
            }
            Statement::Reduce {
                iter_domain,
                law,
                pre_prune_body,
                element_body,
                ..
            } => {
                subst_axes_in_iter_domain(iter_domain, subst);
                subst_axes_in_certified_law(law, subst);
                if let Some(b) = pre_prune_body {
                    subst_axes_in_block(b, subst);
                }
                subst_axes_in_block(element_body, subst);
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
                subst_axes_in_iter_domain(iter_domain, subst);
                match law {
                    RecurrenceLaw::Rank1Affine {
                        key_dim, value_dim, ..
                    } => {
                        subst_axes_in_sym(key_dim, subst);
                        subst_axes_in_sym(value_dim, subst);
                    }
                    RecurrenceLaw::DiagonalAffine {
                        state_dim,
                        channel_dim,
                        ..
                    } => {
                        subst_axes_in_sym(state_dim, subst);
                        subst_axes_in_sym(channel_dim, subst);
                    }
                    RecurrenceLaw::OrderedStep { step_body, .. } => {
                        subst_axes_in_block(step_body, subst);
                    }
                }
                if let Some(reset) = segment_reset {
                    subst_axes_in_pure(reset, subst);
                }
                for v in state_in {
                    subst_axes_in_region_value(v, subst);
                }
                for tape in tape_outputs {
                    for e in &mut tape.indices {
                        subst_axes_in_pure(e, subst);
                    }
                }
                for cp in checkpoints {
                    if let Some(stride) = &mut cp.stride_steps {
                        subst_axes_in_sym(stride, subst);
                    }
                }
            }
            Statement::Collective {
                elem_count,
                peer_rank,
                ..
            } => {
                subst_axes_in_sym(elem_count, subst);
                if let Some(peer) = peer_rank {
                    subst_axes_in_pure(peer, subst);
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
                subst_axes_in_pure(record, subst);
                subst_axes_in_pure(lane, subst);
                subst_axes_in_pure(epoch, subst);
            }
            Statement::RingAwait {
                timeout_cycles,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                if let Some(t) = timeout_cycles {
                    subst_axes_in_pure(t, subst);
                }
                subst_axes_in_block(&mut ready_arm.body, subst);
                subst_axes_in_block(&mut timed_out_arm.body, subst);
                subst_axes_in_block(&mut cancelled_arm.body, subst);
                for (_, r, t, c) in joins {
                    subst_axes_in_region_value(r, subst);
                    subst_axes_in_region_value(t, subst);
                    subst_axes_in_region_value(c, subst);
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
                subst_axes_in_sym(item_count, subst);
                subst_axes_in_block(item_body, subst);
                subst_axes_in_block(&mut ready_arm.body, subst);
                subst_axes_in_block(&mut timed_out_arm.body, subst);
                subst_axes_in_block(&mut cancelled_arm.body, subst);
                for (_, r, t, c) in joins {
                    subst_axes_in_region_value(r, subst);
                    subst_axes_in_region_value(t, subst);
                    subst_axes_in_region_value(c, subst);
                }
            }
            Statement::Publish { .. }
            | Statement::RingRetire { .. }
            | Statement::RingDrain { .. } => {}
        }
    }
    for y in &mut block.yields {
        subst_axes_in_region_value(y, subst);
    }
}

fn subst_axes_in_certified_law(law: &mut CertifiedLaw, subst: &HashMap<AxisId, AxisSubst>) {
    match law {
        CertifiedLaw::OnlineSoftmaxMerge {
            value_extents,
            pv_value_map,
            sink,
            ..
        } => {
            for e in value_extents {
                subst_axes_in_sym(e, subst);
            }
            if let Some(pv) = pv_value_map {
                for e in &mut pv.value_access_map {
                    subst_axes_in_pure(e, subst);
                }
                subst_axes_in_sym(&mut pv.head_dim, subst);
            }
            if let Some(s) = sink {
                subst_axes_in_pure(s, subst);
            }
        }
        CertifiedLaw::ScatterReduce { indices, .. } => {
            for e in indices {
                subst_axes_in_pure(e, subst);
            }
        }
        CertifiedLaw::ProductMonoid { components } => {
            for c in components {
                subst_axes_in_certified_law(c, subst);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Exhaustive Alpha-Renamer (`CanonicalIdAllocator` + `InstanceRemapper`)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct CanonicalIdAllocator {
    next_tensor: u32,
    next_storage: u32,
    next_val: u32,
    next_axis: u32,
    next_stmt: u32,
    next_scope: u32,
    next_domain: u32,
    next_ring: u32,
    next_lease: u32,
}

impl CanonicalIdAllocator {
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
    fn fresh_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }
    fn fresh_axis(&mut self) -> AxisId {
        let id = AxisId(self.next_axis);
        self.next_axis += 1;
        id
    }
    fn fresh_stmt(&mut self) -> StmtId {
        let id = StmtId(self.next_stmt);
        self.next_stmt += 1;
        id
    }
    fn fresh_scope(&mut self) -> ControlScopeId {
        let id = ControlScopeId(self.next_scope);
        self.next_scope += 1;
        id
    }
    fn fresh_domain(&mut self) -> WorkDomainId {
        let id = WorkDomainId(self.next_domain);
        self.next_domain += 1;
        id
    }
    fn fresh_ring(&mut self) -> RingId {
        let id = RingId(self.next_ring);
        self.next_ring += 1;
        id
    }
    fn fresh_lease(&mut self) -> LeaseValId {
        let id = LeaseValId(self.next_lease);
        self.next_lease += 1;
        id
    }
}

struct InstanceRemapper<'a> {
    instance: EntryInstanceId,
    whole_entry_exact: bool,
    alloc: &'a mut CanonicalIdAllocator,
    tensors: HashMap<TensorId, TensorId>,
    storages: HashMap<StorageId, StorageId>,
    vals: HashMap<ValId, ValId>,
    axes: HashMap<AxisId, AxisId>,
    stmts: HashMap<StmtId, StmtId>,
    scopes: HashMap<ControlScopeId, ControlScopeId>,
    domains: HashMap<WorkDomainId, WorkDomainId>,
    rings: HashMap<RingId, RingId>,
    leases: HashMap<LeaseValId, LeaseValId>,
}

impl<'a> InstanceRemapper<'a> {
    fn new(alloc: &'a mut CanonicalIdAllocator, instance: EntryInstanceId, whole_entry_exact: bool) -> Self {
        Self {
            instance,
            whole_entry_exact,
            alloc,
            tensors: HashMap::new(),
            storages: HashMap::new(),
            vals: HashMap::new(),
            axes: HashMap::new(),
            stmts: HashMap::new(),
            scopes: HashMap::new(),
            domains: HashMap::new(),
            rings: HashMap::new(),
            leases: HashMap::new(),
        }
    }

    fn target(&self, local: &ObservableTarget) -> ObservableTarget {
        ObservableTarget::scoped(self.instance.0, Some(local))
    }

    fn map_tensor(&mut self, id: TensorId) -> TensorId {
        if let Some(&mapped) = self.tensors.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_tensor();
            self.tensors.insert(id, fresh);
            fresh
        }
    }

    fn map_storage(&mut self, id: StorageId) -> StorageId {
        if let Some(&mapped) = self.storages.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_storage();
            self.storages.insert(id, fresh);
            fresh
        }
    }

    fn map_val(&mut self, id: ValId) -> ValId {
        if let Some(&mapped) = self.vals.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_val();
            self.vals.insert(id, fresh);
            fresh
        }
    }

    fn map_axis(&mut self, id: AxisId) -> AxisId {
        if let Some(&mapped) = self.axes.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_axis();
            self.axes.insert(id, fresh);
            fresh
        }
    }

    fn map_stmt(&mut self, id: StmtId) -> StmtId {
        if let Some(&mapped) = self.stmts.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_stmt();
            self.stmts.insert(id, fresh);
            fresh
        }
    }

    fn map_scope(&mut self, id: ControlScopeId) -> ControlScopeId {
        if let Some(&mapped) = self.scopes.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_scope();
            self.scopes.insert(id, fresh);
            fresh
        }
    }

    fn map_domain(&mut self, id: WorkDomainId) -> WorkDomainId {
        if let Some(&mapped) = self.domains.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_domain();
            self.domains.insert(id, fresh);
            fresh
        }
    }

    fn map_ring(&mut self, id: RingId) -> RingId {
        if let Some(&mapped) = self.rings.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_ring();
            self.rings.insert(id, fresh);
            fresh
        }
    }

    fn map_lease(&mut self, id: LeaseValId) -> LeaseValId {
        if let Some(&mapped) = self.leases.get(&id) {
            mapped
        } else {
            let fresh = self.alloc.fresh_lease();
            self.leases.insert(id, fresh);
            fresh
        }
    }

    fn remap_sym(&mut self, expr: &SymExpr) -> SymExpr {
        match expr {
            SymExpr::Const(c) => SymExpr::Const(*c),
            SymExpr::Param(v) => SymExpr::Param(self.map_val(*v)),
            SymExpr::Axis(a) => SymExpr::Axis(self.map_axis(*a)),
            SymExpr::Extent { tensor, axis } => SymExpr::Extent {
                tensor: self.map_tensor(*tensor),
                axis: *axis,
            },
            SymExpr::Add(l, r) => SymExpr::Add(Box::new(self.remap_sym(l)), Box::new(self.remap_sym(r))),
            SymExpr::Sub(l, r) => SymExpr::Sub(Box::new(self.remap_sym(l)), Box::new(self.remap_sym(r))),
            SymExpr::Mul(l, r) => SymExpr::Mul(Box::new(self.remap_sym(l)), Box::new(self.remap_sym(r))),
            SymExpr::FloorDiv(l, r) => {
                SymExpr::FloorDiv(Box::new(self.remap_sym(l)), Box::new(self.remap_sym(r)))
            }
            SymExpr::CeilDiv(l, r) => {
                SymExpr::CeilDiv(Box::new(self.remap_sym(l)), Box::new(self.remap_sym(r)))
            }
            SymExpr::Max(l, r) => SymExpr::Max(Box::new(self.remap_sym(l)), Box::new(self.remap_sym(r))),
            SymExpr::Min(l, r) => SymExpr::Min(Box::new(self.remap_sym(l)), Box::new(self.remap_sym(r))),
        }
    }

    fn remap_pure(&mut self, expr: &PureExpr) -> PureExpr {
        match expr {
            PureExpr::Const(c) => PureExpr::Const(*c),
            PureExpr::Val(v) => PureExpr::Val(self.map_val(*v)),
            PureExpr::Axis(a) => PureExpr::Axis(self.map_axis(*a)),
            PureExpr::Extent { tensor, axis } => PureExpr::Extent {
                tensor: self.map_tensor(*tensor),
                axis: *axis,
            },
            PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
                op: *op,
                arg: Box::new(self.remap_pure(arg)),
                dtype: *dtype,
            },
            PureExpr::Math { op, args, dtype } => PureExpr::Math {
                op: *op,
                args: args.iter().map(|a| self.remap_pure(a)).collect(),
                dtype: *dtype,
            },
            PureExpr::Binary { op, lhs, rhs, dtype } => PureExpr::Binary {
                op: *op,
                lhs: Box::new(self.remap_pure(lhs)),
                rhs: Box::new(self.remap_pure(rhs)),
                dtype: *dtype,
            },
            PureExpr::Fma { a, b, c, dtype } => PureExpr::Fma {
                a: Box::new(self.remap_pure(a)),
                b: Box::new(self.remap_pure(b)),
                c: Box::new(self.remap_pure(c)),
                dtype: *dtype,
            },
            PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
                arg: Box::new(self.remap_pure(arg)),
                repr: *repr,
                dtype: *dtype,
            },
            PureExpr::Cast { arg, from, to } => PureExpr::Cast {
                arg: Box::new(self.remap_pure(arg)),
                from: *from,
                to: *to,
            },
            PureExpr::Bitcast { arg, to } => PureExpr::Bitcast {
                arg: Box::new(self.remap_pure(arg)),
                to: *to,
            },
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                dtype,
            } => PureExpr::Select {
                cond: Box::new(self.remap_pure(cond)),
                then_val: Box::new(self.remap_pure(then_val)),
                else_val: Box::new(self.remap_pure(else_val)),
                dtype: *dtype,
            },
        }
    }

    fn remap_region_param(&mut self, p: &RegionParam) -> RegionParam {
        match p {
            RegionParam::Scalar(v, dt) => RegionParam::Scalar(self.map_val(*v), *dt),
            RegionParam::Tensor(t) => RegionParam::Tensor(self.map_tensor(*t)),
        }
    }

    fn remap_region_value(&mut self, rv: &RegionValue) -> RegionValue {
        match rv {
            RegionValue::Scalar(e, dt) => RegionValue::Scalar(self.remap_pure(e), *dt),
            RegionValue::Tensor(t) => RegionValue::Tensor(self.map_tensor(*t)),
            RegionValue::Tuple(vs) => {
                RegionValue::Tuple(vs.iter().map(|v| self.remap_region_value(v)).collect())
            }
        }
    }

    fn remap_view_decl(&mut self, v: &ViewDecl) -> ViewDecl {
        match v {
            ViewDecl::Physical {
                id,
                view,
                layout,
                granularity,
                role,
            } => ViewDecl::Physical {
                id: self.map_tensor(*id),
                view: PhysicalView {
                    storage: self.map_storage(view.storage),
                    repr: view.repr,
                    decoded_dtype: view.decoded_dtype,
                    extents: view.extents.iter().map(|e| self.remap_sym(e)).collect(),
                    strides: view.strides.iter().map(|e| self.remap_sym(e)).collect(),
                    byte_offset: self.remap_sym(&view.byte_offset),
                    generation: view.generation,
                    access: view.access,
                    slab: view.slab.as_ref().map(|s| SlabBacking {
                        table_storage: self.map_storage(s.table_storage),
                        page_bytes: self.remap_sym(&s.page_bytes),
                        writable: s.writable,
                    }),
                },
                layout: layout.clone(),
                granularity: *granularity,
                role: *role,
            },
        }
    }

    fn remap_ring_decl(&mut self, r: &RingDecl) -> RingDecl {
        RingDecl {
            record_count: self.remap_sym(&r.record_count),
            payload_bundle: r.payload_bundle.clone(),
            abi: r.abi.clone(),
        }
    }

    fn remap_iter_domain(&mut self, dom: &IterationDomain) -> IterationDomain {
        match dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } => IterationDomain::Range {
                axis: self.map_axis(*axis),
                start: self.remap_sym(start),
                end: self.remap_sym(end),
                step: self.remap_sym(step),
            },
            IterationDomain::RaggedRange { axis, start, end } => IterationDomain::RaggedRange {
                axis: self.map_axis(*axis),
                start: self.remap_pure(start),
                end: self.remap_pure(end),
            },
            IterationDomain::SpanList {
                axis,
                ranges_tensor,
                outer_indices,
                span_count,
            } => IterationDomain::SpanList {
                axis: self.map_axis(*axis),
                ranges_tensor: self.map_tensor(*ranges_tensor),
                outer_indices: outer_indices.iter().map(|e| self.remap_pure(e)).collect(),
                span_count: self.remap_sym(span_count),
            },
            IterationDomain::Chained {
                ordinal_axis,
                elem_axis,
                source_tag_val,
                segments,
            } => IterationDomain::Chained {
                ordinal_axis: self.map_axis(*ordinal_axis),
                elem_axis: self.map_axis(*elem_axis),
                source_tag_val: self.map_val(*source_tag_val),
                segments: segments.iter().map(|s| self.remap_iter_domain(s)).collect(),
            },
        }
    }

    fn remap_contract_operand(&mut self, op: &ContractOperand) -> ContractOperand {
        ContractOperand {
            tensor: self.map_tensor(op.tensor),
            access_map: op.access_map.iter().map(|e| self.remap_pure(e)).collect(),
            use_repr: op.use_repr,
            input_transform: op.input_transform.map(|t| InputTransform {
                profile: t.profile,
                source_view: self.map_tensor(t.source_view),
                source_version: t.source_version,
                group_size: t.group_size,
            }),
            exact_floor: op.exact_floor,
            aux_planes: op.aux_planes.iter().map(|t| self.map_tensor(*t)).collect(),
        }
    }

    fn remap_contract_spec(&mut self, spec: &ContractSpec) -> ContractSpec {
        ContractSpec {
            domain: self.map_domain(spec.domain),
            batch_axes: spec
                .batch_axes
                .iter()
                .map(|a| ContractAxis {
                    axis: self.map_axis(a.axis),
                    extent: self.remap_sym(&a.extent),
                })
                .collect(),
            m_axes: spec
                .m_axes
                .iter()
                .map(|a| ContractAxis {
                    axis: self.map_axis(a.axis),
                    extent: self.remap_sym(&a.extent),
                })
                .collect(),
            n_axes: spec
                .n_axes
                .iter()
                .map(|a| ContractAxis {
                    axis: self.map_axis(a.axis),
                    extent: self.remap_sym(&a.extent),
                })
                .collect(),
            k_axes: spec
                .k_axes
                .iter()
                .map(|a| ContractAxis {
                    axis: self.map_axis(a.axis),
                    extent: self.remap_sym(&a.extent),
                })
                .collect(),
            lhs: self.remap_contract_operand(&spec.lhs),
            rhs: self.remap_contract_operand(&spec.rhs),
            accum_dtype: spec.accum_dtype,
            outputs: spec
                .outputs
                .iter()
                .map(|(v, dt)| (self.map_val(*v), *dt))
                .collect(),
            epilogue: spec.epilogue.as_ref().map(|ep| ContractEpilogue {
                accum_val: self.map_val(ep.accum_val),
                body: self.remap_block(&ep.body, None),
                output_tensor: ep.output_tensor.map(|t| self.map_tensor(t)),
            }),
            exact_floor: self.whole_entry_exact || spec.exact_floor,
            precision_target: spec.precision_target.as_ref().map(|t| self.target(t)),
        }
    }

    fn remap_certified_law(&mut self, law: &CertifiedLaw) -> CertifiedLaw {
        match law {
            CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype,
                accum_dtype,
                homomorphism,
                value_extents,
                pv_value_map,
                summary_maps,
                sink,
                nan,
            } => CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype: *pivot_dtype,
                accum_dtype: *accum_dtype,
                homomorphism: *homomorphism,
                value_extents: value_extents.iter().map(|e| self.remap_sym(e)).collect(),
                pv_value_map: pv_value_map.as_ref().map(|pv| PvContractDesc {
                    history_kv: pv.history_kv.map(|sources| sources.map(|mut source| {
                        source.tensor = self.map_tensor(source.tensor);
                        source
                    })),
                    value_tensor: self.map_tensor(pv.value_tensor),
                    aux_planes: pv.aux_planes.iter().map(|t| self.map_tensor(*t)).collect(),
                    value_access_map: pv
                        .value_access_map
                        .iter()
                        .map(|e| self.remap_pure(e))
                        .collect(),
                    head_dim: self.remap_sym(&pv.head_dim),
                }),
                summary_maps: summary_maps.clone(),
                sink: sink.as_ref().map(|e| self.remap_pure(e)),
                nan: *nan,
            },
            CertifiedLaw::ScatterReduce {
                op,
                dst,
                indices,
                dtype,
                index_certified_unique,
            } => CertifiedLaw::ScatterReduce {
                op: *op,
                dst: self.map_tensor(*dst),
                indices: indices.iter().map(|e| self.remap_pure(e)).collect(),
                dtype: *dtype,
                index_certified_unique: *index_certified_unique,
            },
            CertifiedLaw::ProductMonoid { components } => CertifiedLaw::ProductMonoid {
                components: components
                    .iter()
                    .map(|c| self.remap_certified_law(c))
                    .collect(),
            },
            other => other.clone(),
        }
    }

    fn remap_prune_cert(&mut self, p: &PruneCert) -> PruneCert {
        let rule = match &p.rule {
            PruneRule::GumbelPhiloxUpperBound {
                max_noise_bits,
                incumbent_component,
                base_value,
                bounded_score,
            } => PruneRule::GumbelPhiloxUpperBound {
                max_noise_bits: *max_noise_bits,
                incumbent_component: *incumbent_component,
                base_value: self.map_val(*base_value),
                bounded_score: self.map_val(*bounded_score),
            },
        };
        PruneCert {
            rule,
            profile: p.profile,
            pre_prune_components: p.pre_prune_components.clone(),
            identity_pruned_components: p.identity_pruned_components.clone(),
        }
    }

    fn remap_recurrence_law(&mut self, law: &RecurrenceLaw) -> RecurrenceLaw {
        match law {
            RecurrenceLaw::Rank1Affine {
                key_dim,
                value_dim,
                state_dtype,
                per_channel_decay,
                q,
                k,
                v,
                decay,
                beta,
            } => RecurrenceLaw::Rank1Affine {
                key_dim: self.remap_sym(key_dim),
                value_dim: self.remap_sym(value_dim),
                state_dtype: *state_dtype,
                per_channel_decay: *per_channel_decay,
                q: self.map_tensor(*q),
                k: self.map_tensor(*k),
                v: self.map_tensor(*v),
                decay: self.map_tensor(*decay),
                beta: self.map_tensor(*beta),
            },
            RecurrenceLaw::DiagonalAffine {
                state_dim,
                channel_dim,
                state_dtype,
                decay,
                input_proj,
                output_proj,
                input,
            } => RecurrenceLaw::DiagonalAffine {
                state_dim: self.remap_sym(state_dim),
                channel_dim: self.remap_sym(channel_dim),
                state_dtype: *state_dtype,
                decay: self.map_tensor(*decay),
                input_proj: self.map_tensor(*input_proj),
                output_proj: self.map_tensor(*output_proj),
                input: self.map_tensor(*input),
            },
            RecurrenceLaw::OrderedStep {
                state_dtypes,
                step_body,
            } => RecurrenceLaw::OrderedStep {
                state_dtypes: state_dtypes.clone(),
                step_body: self.remap_block(step_body, None),
            },
        }
    }

    fn remap_ring_ready_arm(&mut self, arm: &RingReadyArm) -> RingReadyArm {
        RingReadyArm {
            lease_out: self.map_lease(arm.lease_out),
            ready_views: arm.ready_views.iter().map(|t| self.map_tensor(*t)).collect(),
            body: self.remap_block(&arm.body, None),
        }
    }

    fn remap_ring_draining_arm(&mut self, arm: &RingDrainingArm) -> RingDrainingArm {
        RingDrainingArm {
            lease_out: self.map_lease(arm.lease_out),
            body: self.remap_block(&arm.body, None),
        }
    }

    fn remap_block(&mut self, block: &ComputationBlock, override_scope: Option<ControlScopeId>) -> ComputationBlock {
        let scope = if let Some(s) = override_scope {
            self.scopes.insert(block.scope, s);
            s
        } else {
            self.map_scope(block.scope)
        };
        let domain = self.map_domain(block.domain);
        let params = block
            .params
            .iter()
            .map(|p| self.remap_region_param(p))
            .collect();
        let stmts = block
            .stmts
            .iter()
            .map(|(sid, st)| (self.map_stmt(*sid), self.remap_stmt(st)))
            .collect();
        let yields = block
            .yields
            .iter()
            .map(|y| self.remap_region_value(y))
            .collect();
        let local_scratches = block
            .local_scratches
            .iter()
            .map(|t| self.map_tensor(*t))
            .collect();
        ComputationBlock {
            scope,
            domain,
            params,
            stmts,
            yields,
            local_scratches,
        }
    }

    fn remap_stmt(&mut self, stmt: &Statement) -> Statement {
        match stmt {
            Statement::Let { dst, dtype, expr } => Statement::Let {
                dst: self.map_val(*dst),
                dtype: *dtype,
                expr: self.remap_pure(expr),
            },
            Statement::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
            } => Statement::DivRem {
                dst: self.map_val(*dst),
                is_rem: *is_rem,
                lhs: self.remap_pure(lhs),
                rhs: self.remap_pure(rhs),
                dtype: *dtype,
            },
            Statement::Load {
                scope,
                dst,
                tensor,
                indices,
                dtype,
                component,
            } => Statement::Load {
                scope: self.map_scope(*scope),
                dst: self.map_val(*dst),
                tensor: self.map_tensor(*tensor),
                indices: indices.iter().map(|e| self.remap_pure(e)).collect(),
                dtype: *dtype,
                component: *component,
            },
            Statement::Store {
                scope,
                tensor,
                indices,
                value,
            } => Statement::Store {
                scope: self.map_scope(*scope),
                tensor: self.map_tensor(*tensor),
                indices: indices.iter().map(|e| self.remap_pure(e)).collect(),
                value: self.remap_pure(value),
            },
            Statement::Repack {
                scope,
                op,
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
            } => Statement::Repack {
                scope: self.map_scope(*scope),
                op: *op,
                src: self.map_tensor(*src),
                dst: self.map_tensor(*dst),
                src_batch_indices: src_batch_indices.iter().map(|e| self.remap_pure(e)).collect(),
                src_byte_offset: src_byte_offset.as_ref().map(|e| self.remap_pure(e)),
                dst_batch_indices: dst_batch_indices.iter().map(|e| self.remap_pure(e)).collect(),
                row_unit: row_unit.as_ref().map(|e| self.remap_pure(e)),
                k_unit: self.remap_pure(k_unit),
            },
            Statement::If {
                cond,
                then_block,
                else_block,
                joins,
            } => Statement::If {
                cond: self.remap_pure(cond),
                then_block: self.remap_block(then_block, None),
                else_block: self.remap_block(else_block, None),
                joins: joins
                    .iter()
                    .map(|(p, t, e)| {
                        (
                            self.remap_region_param(p),
                            self.remap_region_value(t),
                            self.remap_region_value(e),
                        )
                    })
                    .collect(),
            },
            Statement::While {
                domain,
                cond_block,
                cond,
                carries,
                body,
            } => Statement::While {
                domain: self.map_domain(*domain),
                cond_block: self.remap_block(cond_block, None),
                cond: self.remap_pure(cond),
                carries: carries
                    .iter()
                    .map(|(v, dt, init, next)| {
                        (
                            self.map_val(*v),
                            *dt,
                            self.remap_pure(init),
                            self.remap_pure(next),
                        )
                    })
                    .collect(),
                body: self.remap_block(body, None),
            },
            Statement::Check { cond, code } => Statement::Check {
                cond: self.remap_pure(cond),
                code: *code,
            },
            Statement::Return { value } => Statement::Return {
                value: self.remap_region_value(value),
            },
            Statement::ParFor { domain, axes, body } => Statement::ParFor {
                domain: self.map_domain(*domain),
                axes: axes.iter().map(|a| self.remap_iter_domain(a)).collect(),
                body: self.remap_block(body, None),
            },
            Statement::SeqFor { domain, axes, body } => Statement::SeqFor {
                domain: self.map_domain(*domain),
                axes: axes.iter().map(|a| self.remap_iter_domain(a)).collect(),
                body: self.remap_block(body, None),
            },
            Statement::ReduceByIndex {
                domain,
                iter_domain,
                op,
                dst,
                dtype,
                index_certified_unique,
                body,
            } => Statement::ReduceByIndex {
                domain: self.map_domain(*domain),
                iter_domain: self.remap_iter_domain(iter_domain),
                op: *op,
                dst: self.map_tensor(*dst),
                dtype: *dtype,
                index_certified_unique: *index_certified_unique,
                body: self.remap_block(body, None),
            },
            Statement::Contract(spec) => Statement::Contract(self.remap_contract_spec(spec)),
            Statement::Reduce {
                domain,
                iter_domain,
                law,
                pre_prune_body,
                prune,
                element_body,
                outputs,
                exact_floor,
                precision_target,
            } => Statement::Reduce {
                domain: self.map_domain(*domain),
                iter_domain: self.remap_iter_domain(iter_domain),
                law: self.remap_certified_law(law),
                pre_prune_body: pre_prune_body.as_ref().map(|b| self.remap_block(b, None)),
                prune: prune.as_ref().map(|p| self.remap_prune_cert(p)),
                element_body: self.remap_block(element_body, None),
                outputs: outputs
                    .iter()
                    .map(|o| match o {
                        ReduceOutput::Scalar { dst, dtype } => ReduceOutput::Scalar {
                            dst: self.map_val(*dst),
                            dtype: *dtype,
                        },
                        ReduceOutput::Tensor { dst, view } => ReduceOutput::Tensor {
                            dst: self.map_tensor(*dst),
                            view: view.clone(),
                        },
                    })
                    .collect(),
                exact_floor: self.whole_entry_exact || *exact_floor,
                precision_target: precision_target.as_ref().map(|target| self.target(target)),
            },
            Statement::Scan {
                domain,
                iter_domain,
                law,
                segment_reset,
                state_in,
                state_out,
                tape_outputs,
                checkpoints,
                exact_floor,
                state_precision_target,
            } => Statement::Scan {
                domain: self.map_domain(*domain),
                iter_domain: self.remap_iter_domain(iter_domain),
                law: self.remap_recurrence_law(law),
                segment_reset: segment_reset.as_ref().map(|e| self.remap_pure(e)),
                state_in: state_in.iter().map(|v| self.remap_region_value(v)).collect(),
                state_out: state_out
                    .iter()
                    .map(|p| self.remap_region_param(p))
                    .collect(),
                tape_outputs: tape_outputs
                    .iter()
                    .map(|t| TapeOutputDesc {
                        tensor: self.map_tensor(t.tensor),
                        indices: t.indices.iter().map(|e| self.remap_pure(e)).collect(),
                        dtype: t.dtype,
                        precision_target: t.precision_target.as_ref().map(|target| self.target(target)),
                    })
                    .collect(),
                checkpoints: checkpoints
                    .iter()
                    .map(|c| CheckpointDesc {
                        tensor: self.map_tensor(c.tensor),
                        stride_steps: c.stride_steps.as_ref().map(|s| self.remap_sym(s)),
                        target: self.target(&c.target),
                    })
                    .collect(),
                exact_floor: self.whole_entry_exact || *exact_floor,
                state_precision_target: state_precision_target.as_ref().map(|target| self.target(target)),
            },
            Statement::Publish {
                scope,
                tensors,
                publish_scope,
            } => Statement::Publish {
                scope: self.map_scope(*scope),
                tensors: tensors.iter().map(|t| self.map_tensor(*t)).collect(),
                publish_scope: *publish_scope,
            },
            Statement::Collective {
                scope,
                op,
                src,
                dst,
                elem_count,
                dtype,
                ranks,
                peer_rank,
                memory_scope,
                exact_floor,
                precision_target,
            } => Statement::Collective {
                scope: self.map_scope(*scope),
                op: *op,
                src: self.map_tensor(*src),
                dst: self.map_tensor(*dst),
                elem_count: self.remap_sym(elem_count),
                dtype: *dtype,
                ranks: ranks.clone(),
                peer_rank: peer_rank.as_ref().map(|e| self.remap_pure(e)),
                memory_scope: *memory_scope,
                exact_floor: self.whole_entry_exact || *exact_floor,
                precision_target: precision_target.as_ref().map(|target| self.target(target)),
            },
            Statement::RingSignal {
                scope,
                ring,
                record,
                lane,
                epoch,
                payload_tensors,
                lease_out,
            } => Statement::RingSignal {
                scope: self.map_scope(*scope),
                ring: self.map_ring(*ring),
                record: self.remap_pure(record),
                lane: self.remap_pure(lane),
                epoch: self.remap_pure(epoch),
                payload_tensors: payload_tensors
                    .iter()
                    .map(|t| self.map_tensor(*t))
                    .collect(),
                lease_out: self.map_lease(*lease_out),
            },
            Statement::RingAwait {
                scope,
                ring,
                lease_in,
                timeout_cycles,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
            } => Statement::RingAwait {
                scope: self.map_scope(*scope),
                ring: self.map_ring(*ring),
                lease_in: self.map_lease(*lease_in),
                timeout_cycles: timeout_cycles.as_ref().map(|e| self.remap_pure(e)),
                ready_arm: self.remap_ring_ready_arm(ready_arm),
                timed_out_arm: self.remap_ring_draining_arm(timed_out_arm),
                cancelled_arm: self.remap_ring_draining_arm(cancelled_arm),
                joins: joins
                    .iter()
                    .map(|(p, r, t, c)| {
                        (
                            self.remap_region_param(p),
                            self.remap_region_value(r),
                            self.remap_region_value(t),
                            self.remap_region_value(c),
                        )
                    })
                    .collect(),
            },
            Statement::RingStream {
                domain,
                scope,
                ring,
                lease_in,
                item_axis,
                item_count,
                item_views,
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
            } => Statement::RingStream {
                domain: self.map_domain(*domain),
                scope: self.map_scope(*scope),
                ring: self.map_ring(*ring),
                lease_in: self.map_lease(*lease_in),
                item_axis: self.map_axis(*item_axis),
                item_count: self.remap_sym(item_count),
                item_views: item_views.iter().map(|t| self.map_tensor(*t)).collect(),
                item_body: self.remap_block(item_body, None),
                ready_arm: self.remap_ring_ready_arm(ready_arm),
                timed_out_arm: self.remap_ring_draining_arm(timed_out_arm),
                cancelled_arm: self.remap_ring_draining_arm(cancelled_arm),
                joins: joins
                    .iter()
                    .map(|(p, r, t, c)| {
                        (
                            self.remap_region_param(p),
                            self.remap_region_value(r),
                            self.remap_region_value(t),
                            self.remap_region_value(c),
                        )
                    })
                    .collect(),
            },
            Statement::RingPeek {
                scope,
                ring,
                record,
                lane,
                epoch,
                status_out,
            } => Statement::RingPeek {
                scope: self.map_scope(*scope),
                ring: self.map_ring(*ring),
                record: self.remap_pure(record),
                lane: self.remap_pure(lane),
                epoch: self.remap_pure(epoch),
                status_out: self.map_val(*status_out),
            },
            Statement::RingRetire {
                scope,
                ring,
                lease_in,
            } => Statement::RingRetire {
                scope: self.map_scope(*scope),
                ring: self.map_ring(*ring),
                lease_in: self.map_lease(*lease_in),
            },
            Statement::RingDrain {
                scope,
                ring,
                lease_in,
            } => Statement::RingDrain {
                scope: self.map_scope(*scope),
                ring: self.map_ring(*ring),
                lease_in: self.map_lease(*lease_in),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Canonical `ValEquiv` Rewriting for Horizontally Composed Siblings
// ---------------------------------------------------------------------------

fn canonicalize_val_equiv_in_region(
    stmts: &mut [(StmtId, Statement)],
    views: &mut [ViewDecl],
    val_equiv: &ValEquiv,
) {
    if val_equiv.parent.is_empty() && val_equiv.known_consts.is_empty() {
        return;
    }
    for vd in views.iter_mut() {
        if let ViewDecl::Physical { view, .. } = vd {
            for e in &mut view.extents {
                canon_sym_val_equiv(e, val_equiv);
            }
            for s in &mut view.strides {
                canon_sym_val_equiv(s, val_equiv);
            }
            canon_sym_val_equiv(&mut view.byte_offset, val_equiv);
            if let Some(slab) = &mut view.slab {
                canon_sym_val_equiv(&mut slab.page_bytes, val_equiv);
            }
        }
    }
    for (_, st) in stmts.iter_mut() {
        canon_stmt_val_equiv(st, val_equiv);
    }
}

fn canon_sym_val_equiv(expr: &mut SymExpr, val_equiv: &ValEquiv) {
    match expr {
        SymExpr::Param(v) => {
            let root = val_equiv.find(*v);
            if let Some(c) = val_equiv.known_const_of(root).and_then(|u| i64::try_from(u).ok()) {
                *expr = SymExpr::Const(c);
            } else {
                *v = root;
            }
        }
        SymExpr::Add(l, r)
        | SymExpr::Sub(l, r)
        | SymExpr::Mul(l, r)
        | SymExpr::FloorDiv(l, r)
        | SymExpr::CeilDiv(l, r)
        | SymExpr::Max(l, r)
        | SymExpr::Min(l, r) => {
            canon_sym_val_equiv(l, val_equiv);
            canon_sym_val_equiv(r, val_equiv);
            *expr = expr.simplify();
        }
        SymExpr::Const(_) | SymExpr::Axis(_) | SymExpr::Extent { .. } => {}
    }
}

fn canon_pure_val_equiv(expr: &mut PureExpr, val_equiv: &ValEquiv) {
    match expr {
        PureExpr::Val(v) => *v = val_equiv.find(*v),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => canon_pure_val_equiv(arg, val_equiv),
        PureExpr::Math { args, .. } => {
            for a in args {
                canon_pure_val_equiv(a, val_equiv);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            canon_pure_val_equiv(lhs, val_equiv);
            canon_pure_val_equiv(rhs, val_equiv);
        }
        PureExpr::Fma { a, b, c, .. } => {
            canon_pure_val_equiv(a, val_equiv);
            canon_pure_val_equiv(b, val_equiv);
            canon_pure_val_equiv(c, val_equiv);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            canon_pure_val_equiv(cond, val_equiv);
            canon_pure_val_equiv(then_val, val_equiv);
            canon_pure_val_equiv(else_val, val_equiv);
        }
        PureExpr::Const(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {}
    }
}

fn canon_region_value_val_equiv(rv: &mut RegionValue, val_equiv: &ValEquiv) {
    match rv {
        RegionValue::Scalar(e, _) => canon_pure_val_equiv(e, val_equiv),
        RegionValue::Tuple(vs) => {
            for v in vs {
                canon_region_value_val_equiv(v, val_equiv);
            }
        }
        RegionValue::Tensor(_) => {}
    }
}

fn canon_iter_domain_val_equiv(dom: &mut IterationDomain, val_equiv: &ValEquiv) {
    match dom {
        IterationDomain::Range {
            start, end, step, ..
        } => {
            canon_sym_val_equiv(start, val_equiv);
            canon_sym_val_equiv(end, val_equiv);
            canon_sym_val_equiv(step, val_equiv);
        }
        IterationDomain::RaggedRange { start, end, .. } => {
            canon_pure_val_equiv(start, val_equiv);
            canon_pure_val_equiv(end, val_equiv);
        }
        IterationDomain::SpanList {
            outer_indices,
            span_count,
            ..
        } => {
            for e in outer_indices {
                canon_pure_val_equiv(e, val_equiv);
            }
            canon_sym_val_equiv(span_count, val_equiv);
        }
        IterationDomain::Chained { segments, .. } => {
            for s in segments {
                canon_iter_domain_val_equiv(s, val_equiv);
            }
        }
    }
}

fn canon_block_val_equiv(block: &mut ComputationBlock, val_equiv: &ValEquiv) {
    for (_, st) in &mut block.stmts {
        canon_stmt_val_equiv(st, val_equiv);
    }
    for y in &mut block.yields {
        canon_region_value_val_equiv(y, val_equiv);
    }
}

fn canon_stmt_val_equiv(stmt: &mut Statement, val_equiv: &ValEquiv) {
    match stmt {
        Statement::Let { expr, .. } => canon_pure_val_equiv(expr, val_equiv),
        Statement::DivRem { lhs, rhs, .. } => {
            canon_pure_val_equiv(lhs, val_equiv);
            canon_pure_val_equiv(rhs, val_equiv);
        }
        Statement::Load { indices, .. } => {
            for e in indices {
                canon_pure_val_equiv(e, val_equiv);
            }
        }
        Statement::Store { indices, value, .. } => {
            for e in indices {
                canon_pure_val_equiv(e, val_equiv);
            }
            canon_pure_val_equiv(value, val_equiv);
        }
        Statement::Check { cond, .. } => canon_pure_val_equiv(cond, val_equiv),
        Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
            for a in axes {
                canon_iter_domain_val_equiv(a, val_equiv);
            }
            canon_block_val_equiv(body, val_equiv);
        }
        Statement::ReduceByIndex {
            iter_domain, body, ..
        } => {
            canon_iter_domain_val_equiv(iter_domain, val_equiv);
            canon_block_val_equiv(body, val_equiv);
        }
        Statement::If {
            cond,
            then_block,
            else_block,
            joins,
        } => {
            canon_pure_val_equiv(cond, val_equiv);
            canon_block_val_equiv(then_block, val_equiv);
            canon_block_val_equiv(else_block, val_equiv);
            for (_, t, e) in joins {
                canon_region_value_val_equiv(t, val_equiv);
                canon_region_value_val_equiv(e, val_equiv);
            }
        }
        Statement::While {
            cond_block,
            cond,
            carries,
            body,
            ..
        } => {
            canon_block_val_equiv(cond_block, val_equiv);
            canon_pure_val_equiv(cond, val_equiv);
            for (_, _, init, next) in carries {
                canon_pure_val_equiv(init, val_equiv);
                canon_pure_val_equiv(next, val_equiv);
            }
            canon_block_val_equiv(body, val_equiv);
        }
        Statement::Contract(c) => {
            for ax in c
                .batch_axes
                .iter_mut()
                .chain(c.m_axes.iter_mut())
                .chain(c.n_axes.iter_mut())
                .chain(c.k_axes.iter_mut())
            {
                canon_sym_val_equiv(&mut ax.extent, val_equiv);
            }
            for e in &mut c.lhs.access_map {
                canon_pure_val_equiv(e, val_equiv);
            }
            for e in &mut c.rhs.access_map {
                canon_pure_val_equiv(e, val_equiv);
            }
            if let Some(ep) = &mut c.epilogue {
                canon_block_val_equiv(&mut ep.body, val_equiv);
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
            canon_iter_domain_val_equiv(iter_domain, val_equiv);
            canon_certified_law_val_equiv(law, val_equiv);
            if let Some(b) = pre_prune_body {
                canon_block_val_equiv(b, val_equiv);
            }
            if let Some(p) = prune {
                canon_prune_cert_val_equiv(p, val_equiv);
            }
            canon_block_val_equiv(element_body, val_equiv);
        }
        Statement::Scan {
            iter_domain,
            state_in,
            segment_reset,
            ..
        } => {
            canon_iter_domain_val_equiv(iter_domain, val_equiv);
            for rv in state_in {
                canon_region_value_val_equiv(rv, val_equiv);
            }
            if let Some(sr) = segment_reset {
                canon_pure_val_equiv(sr, val_equiv);
            }
        }
        Statement::Return { value } => canon_region_value_val_equiv(value, val_equiv),
        _ => {}
    }
}

fn canon_certified_law_val_equiv(law: &mut CertifiedLaw, val_equiv: &ValEquiv) {
    match law {
        CertifiedLaw::OnlineSoftmaxMerge {
            value_extents,
            pv_value_map,
            sink,
            ..
        } => {
            for e in value_extents {
                canon_sym_val_equiv(e, val_equiv);
            }
            if let Some(pv) = pv_value_map {
                for e in &mut pv.value_access_map {
                    canon_pure_val_equiv(e, val_equiv);
                }
                canon_sym_val_equiv(&mut pv.head_dim, val_equiv);
            }
            if let Some(s) = sink {
                canon_pure_val_equiv(s, val_equiv);
            }
        }
        CertifiedLaw::ScatterReduce { indices, .. } => {
            for e in indices {
                canon_pure_val_equiv(e, val_equiv);
            }
        }
        CertifiedLaw::ProductMonoid { components } => {
            for c in components {
                canon_certified_law_val_equiv(c, val_equiv);
            }
        }
        _ => {}
    }
}

fn canon_prune_cert_val_equiv(p: &mut PruneCert, val_equiv: &ValEquiv) {
    match &mut p.rule {
        PruneRule::GumbelPhiloxUpperBound {
            base_value,
            bounded_score,
            ..
        } => {
            *base_value = val_equiv.find(*base_value);
            *bounded_score = val_equiv.find(*bounded_score);
        }
    }
}

// ---------------------------------------------------------------------------
// Compiler-Owned `reduce(Sum) for s in 0..S { contract for k in 0..LR }` Unroll
// ---------------------------------------------------------------------------

/// Unroll static small `reduce(Sum)` loops (`1 <= S <= max_s`) whose body contains
/// an inner `Statement::Contract` (e.g. Qwen4 `stream_mix_up`), exposing every inner
/// `Contract` directly inside the enclosing `ParFor` while preserving exact per-stream
/// `inverse[row, s]`, narrowing casts, and left-to-right summation order.
///
/// Returns the number of `Statement::Reduce` nodes unrolled.
pub fn unroll_small_reduce_over_contract(program: &mut Computation, max_s: i64) -> usize {
    let mut alloc = allocator_after_program(program);
    unroll_small_reduce_over_contract_stmts(
        &mut program.body.stmts,
        &program.views,
        &mut alloc,
        max_s,
        None,
    )
}

fn allocator_after_program(program: &Computation) -> CanonicalIdAllocator {
    let mut alloc = CanonicalIdAllocator::default();
    for p in &program.params {
        match p {
            RegionParam::Scalar(v, _) => alloc.next_val = alloc.next_val.max(v.0 + 1),
            RegionParam::Tensor(t) => alloc.next_tensor = alloc.next_tensor.max(t.0 + 1),
        }
    }
    for v in &program.views {
        let tid = view_decl_id(v);
        alloc.next_tensor = alloc.next_tensor.max(tid.0 + 1);
        if let ViewDecl::Physical { view, .. } = v {
            alloc.next_storage = alloc.next_storage.max(view.storage.0 + 1);
        }
    }
    for wd in &program.work_domains {
        alloc.next_domain = alloc.next_domain.max(wd.id.0 + 1);
    }
    scan_block_max_ids(&program.body, &mut alloc);
    alloc
}

fn scan_block_max_ids(block: &ComputationBlock, alloc: &mut CanonicalIdAllocator) {
    alloc.next_scope = alloc.next_scope.max(block.scope.0 + 1);
    alloc.next_domain = alloc.next_domain.max(block.domain.0 + 1);
    for p in &block.params {
        if let RegionParam::Scalar(v, _) = p {
            alloc.next_val = alloc.next_val.max(v.0 + 1);
        }
    }
    for (sid, st) in &block.stmts {
        alloc.next_stmt = alloc.next_stmt.max(sid.0 + 1);
        match st {
            Statement::Let { dst, .. }
            | Statement::DivRem { dst, .. }
            | Statement::Load { dst, .. } => {
                alloc.next_val = alloc.next_val.max(dst.0 + 1);
            }
            Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
                for a in axes {
                    if let Some(ax) = iter_domain_axis(a) {
                        alloc.next_axis = alloc.next_axis.max(ax.0 + 1);
                    }
                }
                scan_block_max_ids(body, alloc);
            }
            Statement::ReduceByIndex {
                iter_domain, body, ..
            } => {
                if let Some(ax) = iter_domain_axis(iter_domain) {
                    alloc.next_axis = alloc.next_axis.max(ax.0 + 1);
                }
                scan_block_max_ids(body, alloc);
            }
            Statement::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                scan_block_max_ids(then_block, alloc);
                scan_block_max_ids(else_block, alloc);
                for (p, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = p {
                        alloc.next_val = alloc.next_val.max(v.0 + 1);
                    }
                }
            }
            Statement::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                scan_block_max_ids(cond_block, alloc);
                for (v, _, _, _) in carries {
                    alloc.next_val = alloc.next_val.max(v.0 + 1);
                }
                scan_block_max_ids(body, alloc);
            }
            Statement::Contract(c) => {
                for ax in c
                    .batch_axes
                    .iter()
                    .chain(c.m_axes.iter())
                    .chain(c.n_axes.iter())
                    .chain(c.k_axes.iter())
                {
                    alloc.next_axis = alloc.next_axis.max(ax.axis.0 + 1);
                }
                for (v, _) in &c.outputs {
                    alloc.next_val = alloc.next_val.max(v.0 + 1);
                }
                if let Some(ep) = &c.epilogue {
                    scan_block_max_ids(&ep.body, alloc);
                }
            }
            Statement::Reduce {
                iter_domain,
                pre_prune_body,
                element_body,
                outputs,
                ..
            } => {
                if let Some(ax) = iter_domain_axis(iter_domain) {
                    alloc.next_axis = alloc.next_axis.max(ax.0 + 1);
                }
                if let Some(b) = pre_prune_body {
                    scan_block_max_ids(b, alloc);
                }
                scan_block_max_ids(element_body, alloc);
                for o in outputs {
                    if let ReduceOutput::Scalar { dst, .. } = o {
                        alloc.next_val = alloc.next_val.max(dst.0 + 1);
                    }
                }
            }
            Statement::Scan {
                iter_domain,
                state_out,
                ..
            } => {
                if let Some(ax) = iter_domain_axis(iter_domain) {
                    alloc.next_axis = alloc.next_axis.max(ax.0 + 1);
                }
                for p in state_out {
                    if let RegionParam::Scalar(v, _) = p {
                        alloc.next_val = alloc.next_val.max(v.0 + 1);
                    }
                }
            }
            _ => {}
        }
    }
}

fn resolve_static_const_extent(expr: &SymExpr, views: &[ViewDecl]) -> Option<i64> {
    match expr {
        SymExpr::Const(c) => Some(*c),
        SymExpr::Extent { tensor, axis } => views.iter().find_map(|vd| match vd {
            ViewDecl::Physical { id, view, .. } if *id == *tensor => {
                match view.extents.get(*axis as usize)? {
                    SymExpr::Const(c) => Some(*c),
                    _ => None,
                }
            }
            _ => None,
        }),
        _ => None,
    }
}

fn block_contains_contract(block: &ComputationBlock) -> bool {
    for (_, st) in &block.stmts {
        match st {
            Statement::Contract(_) => return true,
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => {
                if block_contains_contract(body) {
                    return true;
                }
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                if block_contains_contract(then_block) || block_contains_contract(else_block) {
                    return true;
                }
            }
            Statement::While {
                cond_block, body, ..
            } => {
                if block_contains_contract(cond_block) || block_contains_contract(body) {
                    return true;
                }
            }
            Statement::Reduce { element_body, .. } => {
                if block_contains_contract(element_body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn collect_iter_domain_local_defs(
    dom: &IterationDomain,
    local_vals: &mut HashSet<ValId>,
    local_axes: &mut HashSet<AxisId>,
) {
    match dom {
        IterationDomain::Range { axis, .. }
        | IterationDomain::RaggedRange { axis, .. }
        | IterationDomain::SpanList { axis, .. } => {
            local_axes.insert(*axis);
        }
        IterationDomain::Chained {
            ordinal_axis,
            elem_axis,
            source_tag_val,
            segments,
        } => {
            local_axes.insert(*ordinal_axis);
            local_axes.insert(*elem_axis);
            local_vals.insert(*source_tag_val);
            for s in segments {
                collect_iter_domain_local_defs(s, local_vals, local_axes);
            }
        }
    }
}

/// Collect IDs defined locally inside `block` so cloning one unrolled iteration
/// alpha-renames ONLY local definitions and leaves outer-scope bindings untouched.
fn collect_local_defs_in_block(
    block: &ComputationBlock,
    local_vals: &mut HashSet<ValId>,
    local_axes: &mut HashSet<AxisId>,
    local_scopes: &mut HashSet<ControlScopeId>,
) {
    local_scopes.insert(block.scope);
    for p in &block.params {
        if let RegionParam::Scalar(v, _) = p {
            local_vals.insert(*v);
        }
    }
    for (_, st) in &block.stmts {
        match st {
            Statement::Let { dst, .. }
            | Statement::DivRem { dst, .. }
            | Statement::Load { dst, .. } => {
                local_vals.insert(*dst);
            }
            Statement::ParFor { axes, body, .. } | Statement::SeqFor { axes, body, .. } => {
                for a in axes {
                    collect_iter_domain_local_defs(a, local_vals, local_axes);
                }
                collect_local_defs_in_block(body, local_vals, local_axes, local_scopes);
            }
            Statement::ReduceByIndex {
                iter_domain, body, ..
            } => {
                collect_iter_domain_local_defs(iter_domain, local_vals, local_axes);
                collect_local_defs_in_block(body, local_vals, local_axes, local_scopes);
            }
            Statement::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                collect_local_defs_in_block(then_block, local_vals, local_axes, local_scopes);
                collect_local_defs_in_block(else_block, local_vals, local_axes, local_scopes);
                for (p, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = p {
                        local_vals.insert(*v);
                    }
                }
            }
            Statement::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                collect_local_defs_in_block(cond_block, local_vals, local_axes, local_scopes);
                for (v, _, _, _) in carries {
                    local_vals.insert(*v);
                }
                collect_local_defs_in_block(body, local_vals, local_axes, local_scopes);
            }
            Statement::Contract(c) => {
                // Only `k_axes` are newly bound by `Contract`; `batch_axes`, `m_axes`,
                // and `n_axes` reference enclosing `ParFor` axes and MUST NOT be renamed!
                for ax in &c.k_axes {
                    local_axes.insert(ax.axis);
                }
                for (v, _) in &c.outputs {
                    local_vals.insert(*v);
                }
                if let Some(ep) = &c.epilogue {
                    local_vals.insert(ep.accum_val);
                    collect_local_defs_in_block(&ep.body, local_vals, local_axes, local_scopes);
                }
            }
            Statement::Reduce {
                iter_domain,
                pre_prune_body,
                element_body,
                outputs,
                ..
            } => {
                collect_iter_domain_local_defs(iter_domain, local_vals, local_axes);
                if let Some(b) = pre_prune_body {
                    collect_local_defs_in_block(b, local_vals, local_axes, local_scopes);
                }
                collect_local_defs_in_block(element_body, local_vals, local_axes, local_scopes);
                for o in outputs {
                    if let ReduceOutput::Scalar { dst, .. } = o {
                        local_vals.insert(*dst);
                    }
                }
            }
            Statement::Scan {
                iter_domain,
                law,
                state_out,
                ..
            } => {
                collect_iter_domain_local_defs(iter_domain, local_vals, local_axes);
                for p in state_out {
                    if let RegionParam::Scalar(v, _) = p {
                        local_vals.insert(*v);
                    }
                }
                if let RecurrenceLaw::OrderedStep { step_body, .. } = law {
                    collect_local_defs_in_block(step_body, local_vals, local_axes, local_scopes);
                }
            }
            Statement::RingAwait {
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                collect_local_defs_in_block(&ready_arm.body, local_vals, local_axes, local_scopes);
                collect_local_defs_in_block(
                    &timed_out_arm.body,
                    local_vals,
                    local_axes,
                    local_scopes,
                );
                collect_local_defs_in_block(
                    &cancelled_arm.body,
                    local_vals,
                    local_axes,
                    local_scopes,
                );
                for (p, _, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = p {
                        local_vals.insert(*v);
                    }
                }
            }
            Statement::RingStream {
                item_axis,
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                joins,
                ..
            } => {
                local_axes.insert(*item_axis);
                collect_local_defs_in_block(item_body, local_vals, local_axes, local_scopes);
                collect_local_defs_in_block(&ready_arm.body, local_vals, local_axes, local_scopes);
                collect_local_defs_in_block(
                    &timed_out_arm.body,
                    local_vals,
                    local_axes,
                    local_scopes,
                );
                collect_local_defs_in_block(
                    &cancelled_arm.body,
                    local_vals,
                    local_axes,
                    local_scopes,
                );
                for (p, _, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = p {
                        local_vals.insert(*v);
                    }
                }
            }
            Statement::RingPeek { status_out, .. } => {
                local_vals.insert(*status_out);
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
}

fn clone_block_with_local_alpha_rename(
    block: &ComputationBlock,
    alloc: &mut CanonicalIdAllocator,
    stmt_origin_map: Option<&mut HashMap<StmtId, SourceOrigin>>,
) -> ComputationBlock {
    let mut local_vals = HashSet::new();
    let mut local_axes = HashSet::new();
    let mut local_scopes = HashSet::new();
    collect_local_defs_in_block(block, &mut local_vals, &mut local_axes, &mut local_scopes);

    let mut val_map: HashMap<ValId, ValId> = HashMap::with_capacity(local_vals.len());
    for v in local_vals {
        val_map.insert(v, alloc.fresh_val());
    }
    let mut axis_map: HashMap<AxisId, AxisId> = HashMap::with_capacity(local_axes.len());
    for a in local_axes {
        axis_map.insert(a, alloc.fresh_axis());
    }
    let mut scope_map: HashMap<ControlScopeId, ControlScopeId> =
        HashMap::with_capacity(local_scopes.len());
    for s in local_scopes {
        scope_map.insert(s, alloc.fresh_scope());
    }

    fn rw_sym(e: &SymExpr, vm: &HashMap<ValId, ValId>, am: &HashMap<AxisId, AxisId>) -> SymExpr {
        match e {
            SymExpr::Const(c) => SymExpr::Const(*c),
            SymExpr::Param(v) => SymExpr::Param(vm.get(v).copied().unwrap_or(*v)),
            SymExpr::Axis(a) => SymExpr::Axis(am.get(a).copied().unwrap_or(*a)),
            SymExpr::Extent { tensor, axis } => SymExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            },
            SymExpr::Add(l, r) => SymExpr::Add(Box::new(rw_sym(l, vm, am)), Box::new(rw_sym(r, vm, am))),
            SymExpr::Sub(l, r) => SymExpr::Sub(Box::new(rw_sym(l, vm, am)), Box::new(rw_sym(r, vm, am))),
            SymExpr::Mul(l, r) => SymExpr::Mul(Box::new(rw_sym(l, vm, am)), Box::new(rw_sym(r, vm, am))),
            SymExpr::FloorDiv(l, r) => {
                SymExpr::FloorDiv(Box::new(rw_sym(l, vm, am)), Box::new(rw_sym(r, vm, am)))
            }
            SymExpr::CeilDiv(l, r) => {
                SymExpr::CeilDiv(Box::new(rw_sym(l, vm, am)), Box::new(rw_sym(r, vm, am)))
            }
            SymExpr::Max(l, r) => SymExpr::Max(Box::new(rw_sym(l, vm, am)), Box::new(rw_sym(r, vm, am))),
            SymExpr::Min(l, r) => SymExpr::Min(Box::new(rw_sym(l, vm, am)), Box::new(rw_sym(r, vm, am))),
        }
    }

    fn rw_pure(e: &PureExpr, vm: &HashMap<ValId, ValId>, am: &HashMap<AxisId, AxisId>) -> PureExpr {
        match e {
            PureExpr::Const(c) => PureExpr::Const(*c),
            PureExpr::Val(v) => PureExpr::Val(vm.get(v).copied().unwrap_or(*v)),
            PureExpr::Axis(a) => PureExpr::Axis(am.get(a).copied().unwrap_or(*a)),
            PureExpr::Extent { tensor, axis } => PureExpr::Extent {
                tensor: *tensor,
                axis: *axis,
            },
            PureExpr::Unary { op, arg, dtype } => PureExpr::Unary {
                op: *op,
                arg: Box::new(rw_pure(arg, vm, am)),
                dtype: *dtype,
            },
            PureExpr::Math { op, args, dtype } => PureExpr::Math {
                op: *op,
                args: args.iter().map(|a| rw_pure(a, vm, am)).collect(),
                dtype: *dtype,
            },
            PureExpr::Binary { op, lhs, rhs, dtype } => PureExpr::Binary {
                op: *op,
                lhs: Box::new(rw_pure(lhs, vm, am)),
                rhs: Box::new(rw_pure(rhs, vm, am)),
                dtype: *dtype,
            },
            PureExpr::Fma { a, b, c, dtype } => PureExpr::Fma {
                a: Box::new(rw_pure(a, vm, am)),
                b: Box::new(rw_pure(b, vm, am)),
                c: Box::new(rw_pure(c, vm, am)),
                dtype: *dtype,
            },
            PureExpr::RoundTo { arg, repr, dtype } => PureExpr::RoundTo {
                arg: Box::new(rw_pure(arg, vm, am)),
                repr: *repr,
                dtype: *dtype,
            },
            PureExpr::Cast { arg, from, to } => PureExpr::Cast {
                arg: Box::new(rw_pure(arg, vm, am)),
                from: *from,
                to: *to,
            },
            PureExpr::Bitcast { arg, to } => PureExpr::Bitcast {
                arg: Box::new(rw_pure(arg, vm, am)),
                to: *to,
            },
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                dtype,
            } => PureExpr::Select {
                cond: Box::new(rw_pure(cond, vm, am)),
                then_val: Box::new(rw_pure(then_val, vm, am)),
                else_val: Box::new(rw_pure(else_val, vm, am)),
                dtype: *dtype,
            },
        }
    }

    fn rw_rv(rv: &RegionValue, vm: &HashMap<ValId, ValId>, am: &HashMap<AxisId, AxisId>) -> RegionValue {
        match rv {
            RegionValue::Scalar(e, dt) => RegionValue::Scalar(rw_pure(e, vm, am), *dt),
            RegionValue::Tensor(t) => RegionValue::Tensor(*t),
            RegionValue::Tuple(vs) => {
                RegionValue::Tuple(vs.iter().map(|v| rw_rv(v, vm, am)).collect())
            }
        }
    }

    fn rw_dom(
        dom: &IterationDomain,
        vm: &HashMap<ValId, ValId>,
        am: &HashMap<AxisId, AxisId>,
    ) -> IterationDomain {
        match dom {
            IterationDomain::Range {
                axis,
                start,
                end,
                step,
            } => IterationDomain::Range {
                axis: am.get(axis).copied().unwrap_or(*axis),
                start: rw_sym(start, vm, am),
                end: rw_sym(end, vm, am),
                step: rw_sym(step, vm, am),
            },
            IterationDomain::RaggedRange { axis, start, end } => IterationDomain::RaggedRange {
                axis: am.get(axis).copied().unwrap_or(*axis),
                start: rw_pure(start, vm, am),
                end: rw_pure(end, vm, am),
            },
            IterationDomain::SpanList {
                axis,
                ranges_tensor,
                outer_indices,
                span_count,
            } => IterationDomain::SpanList {
                axis: am.get(axis).copied().unwrap_or(*axis),
                ranges_tensor: *ranges_tensor,
                outer_indices: outer_indices.iter().map(|e| rw_pure(e, vm, am)).collect(),
                span_count: rw_sym(span_count, vm, am),
            },
            IterationDomain::Chained {
                ordinal_axis,
                elem_axis,
                source_tag_val,
                segments,
            } => IterationDomain::Chained {
                ordinal_axis: am.get(ordinal_axis).copied().unwrap_or(*ordinal_axis),
                elem_axis: am.get(elem_axis).copied().unwrap_or(*elem_axis),
                source_tag_val: vm.get(source_tag_val).copied().unwrap_or(*source_tag_val),
                segments: segments.iter().map(|s| rw_dom(s, vm, am)).collect(),
            },
        }
    }

    fn rw_law(
        law: &CertifiedLaw,
        vm: &HashMap<ValId, ValId>,
        am: &HashMap<AxisId, AxisId>,
    ) -> CertifiedLaw {
        match law {
            CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype,
                accum_dtype,
                homomorphism,
                value_extents,
                pv_value_map,
                summary_maps,
                sink,
                nan,
            } => CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype: *pivot_dtype,
                accum_dtype: *accum_dtype,
                homomorphism: *homomorphism,
                value_extents: value_extents.iter().map(|e| rw_sym(e, vm, am)).collect(),
                pv_value_map: pv_value_map.as_ref().map(|pv| PvContractDesc {
                    history_kv: pv.history_kv,
                    value_tensor: pv.value_tensor,
                    aux_planes: pv.aux_planes.clone(),
                    value_access_map: pv
                        .value_access_map
                        .iter()
                        .map(|e| rw_pure(e, vm, am))
                        .collect(),
                    head_dim: rw_sym(&pv.head_dim, vm, am),
                }),
                summary_maps: summary_maps.clone(),
                sink: sink.as_ref().map(|e| rw_pure(e, vm, am)),
                nan: *nan,
            },
            CertifiedLaw::ScatterReduce {
                op,
                dst,
                indices,
                dtype,
                index_certified_unique,
            } => CertifiedLaw::ScatterReduce {
                op: *op,
                dst: *dst,
                indices: indices.iter().map(|e| rw_pure(e, vm, am)).collect(),
                dtype: *dtype,
                index_certified_unique: *index_certified_unique,
            },
            CertifiedLaw::ProductMonoid { components } => CertifiedLaw::ProductMonoid {
                components: components.iter().map(|c| rw_law(c, vm, am)).collect(),
            },
            other => other.clone(),
        }
    }

    fn rw_prune(p: &PruneCert, vm: &HashMap<ValId, ValId>) -> PruneCert {
        let rule = match &p.rule {
            PruneRule::GumbelPhiloxUpperBound {
                max_noise_bits,
                incumbent_component,
                base_value,
                bounded_score,
            } => PruneRule::GumbelPhiloxUpperBound {
                max_noise_bits: *max_noise_bits,
                incumbent_component: *incumbent_component,
                base_value: vm.get(base_value).copied().unwrap_or(*base_value),
                bounded_score: vm.get(bounded_score).copied().unwrap_or(*bounded_score),
            },
        };
        PruneCert {
            rule,
            profile: p.profile,
            pre_prune_components: p.pre_prune_components.clone(),
            identity_pruned_components: p.identity_pruned_components.clone(),
        }
    }

    fn rw_param(p: &RegionParam, vm: &HashMap<ValId, ValId>) -> RegionParam {
        match p {
            RegionParam::Scalar(v, dt) => RegionParam::Scalar(vm.get(v).copied().unwrap_or(*v), *dt),
            RegionParam::Tensor(t) => RegionParam::Tensor(*t),
        }
    }

    fn rw_block(
        b: &ComputationBlock,
        alloc: &mut CanonicalIdAllocator,
        vm: &HashMap<ValId, ValId>,
        am: &HashMap<AxisId, AxisId>,
        sm: &HashMap<ControlScopeId, ControlScopeId>,
        mut origin_map: Option<&mut HashMap<StmtId, SourceOrigin>>,
    ) -> ComputationBlock {
        let mut stmts = Vec::with_capacity(b.stmts.len());
        for (old_sid, st) in &b.stmts {
            let new_sid = alloc.fresh_stmt();
            if let Some(map) = origin_map.as_deref_mut() {
                if let Some(&orig) = map.get(old_sid) {
                    map.insert(new_sid, orig);
                }
            }
            let new_st = match st {
                Statement::Let { dst, expr, dtype } => Statement::Let {
                    dst: vm.get(dst).copied().unwrap_or(*dst),
                    expr: rw_pure(expr, vm, am),
                    dtype: *dtype,
                },
                Statement::DivRem {
                    dst,
                    lhs,
                    rhs,
                    dtype,
                    is_rem,
                } => Statement::DivRem {
                    dst: vm.get(dst).copied().unwrap_or(*dst),
                    lhs: rw_pure(lhs, vm, am),
                    rhs: rw_pure(rhs, vm, am),
                    dtype: *dtype,
                    is_rem: *is_rem,
                },
                Statement::Load {
                    scope,
                    dst,
                    tensor,
                    indices,
                    dtype,
                    component,
                } => Statement::Load {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    dst: vm.get(dst).copied().unwrap_or(*dst),
                    tensor: *tensor,
                    indices: indices.iter().map(|e| rw_pure(e, vm, am)).collect(),
                    dtype: *dtype,
                    component: *component,
                },
                Statement::Store {
                    scope,
                    tensor,
                    indices,
                    value,
                } => Statement::Store {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    tensor: *tensor,
                    indices: indices.iter().map(|e| rw_pure(e, vm, am)).collect(),
                    value: rw_pure(value, vm, am),
                },
                Statement::Repack {
                    scope,
                    op,
                    src,
                    dst,
                    src_batch_indices,
                    src_byte_offset,
                    dst_batch_indices,
                    row_unit,
                    k_unit,
                } => Statement::Repack {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    op: *op,
                    src: *src,
                    dst: *dst,
                    src_batch_indices: src_batch_indices.iter().map(|e| rw_pure(e, vm, am)).collect(),
                    src_byte_offset: src_byte_offset.as_ref().map(|e| rw_pure(e, vm, am)),
                    dst_batch_indices: dst_batch_indices.iter().map(|e| rw_pure(e, vm, am)).collect(),
                    row_unit: row_unit.as_ref().map(|e| rw_pure(e, vm, am)),
                    k_unit: rw_pure(k_unit, vm, am),
                },
                Statement::Check { cond, code } => Statement::Check {
                    cond: rw_pure(cond, vm, am),
                    code: *code,
                },
                Statement::Return { value } => Statement::Return {
                    value: rw_rv(value, vm, am),
                },
                Statement::ParFor { domain, axes, body } => Statement::ParFor {
                    domain: *domain,
                    axes: axes.iter().map(|a| rw_dom(a, vm, am)).collect(),
                    body: rw_block(body, alloc, vm, am, sm, origin_map.as_deref_mut()),
                },
                Statement::SeqFor { domain, axes, body } => Statement::SeqFor {
                    domain: *domain,
                    axes: axes.iter().map(|a| rw_dom(a, vm, am)).collect(),
                    body: rw_block(body, alloc, vm, am, sm, origin_map.as_deref_mut()),
                },
                Statement::ReduceByIndex {
                    domain,
                    iter_domain,
                    op,
                    dst,
                    dtype,
                    index_certified_unique,
                    body,
                } => Statement::ReduceByIndex {
                    domain: *domain,
                    iter_domain: rw_dom(iter_domain, vm, am),
                    op: *op,
                    dst: *dst,
                    dtype: *dtype,
                    index_certified_unique: *index_certified_unique,
                    body: rw_block(body, alloc, vm, am, sm, origin_map.as_deref_mut()),
                },
                Statement::If {
                    cond,
                    then_block,
                    else_block,
                    joins,
                } => Statement::If {
                    cond: rw_pure(cond, vm, am),
                    then_block: rw_block(then_block, alloc, vm, am, sm, origin_map.as_deref_mut()),
                    else_block: rw_block(else_block, alloc, vm, am, sm, origin_map.as_deref_mut()),
                    joins: joins
                        .iter()
                        .map(|(p, t, e)| (rw_param(p, vm), rw_rv(t, vm, am), rw_rv(e, vm, am)))
                        .collect(),
                },
                Statement::While {
                    domain,
                    cond_block,
                    cond,
                    carries,
                    body,
                } => Statement::While {
                    domain: *domain,
                    cond_block: rw_block(cond_block, alloc, vm, am, sm, origin_map.as_deref_mut()),
                    cond: rw_pure(cond, vm, am),
                    carries: carries
                        .iter()
                        .map(|(v, dt, init, next)| {
                            (
                                vm.get(v).copied().unwrap_or(*v),
                                *dt,
                                rw_pure(init, vm, am),
                                rw_pure(next, vm, am),
                            )
                        })
                        .collect(),
                    body: rw_block(body, alloc, vm, am, sm, origin_map.as_deref_mut()),
                },
                Statement::Contract(c) => {
                    let rw_axes = |xs: &[ContractAxis]| -> Vec<ContractAxis> {
                        xs.iter()
                            .map(|a| ContractAxis {
                                axis: am.get(&a.axis).copied().unwrap_or(a.axis),
                                extent: rw_sym(&a.extent, vm, am),
                            })
                            .collect()
                    };
                    Statement::Contract(ContractSpec {
                        domain: c.domain,
                        batch_axes: rw_axes(&c.batch_axes),
                        m_axes: rw_axes(&c.m_axes),
                        n_axes: rw_axes(&c.n_axes),
                        k_axes: rw_axes(&c.k_axes),
                        lhs: ContractOperand {
                            tensor: c.lhs.tensor,
                            access_map: c.lhs.access_map.iter().map(|e| rw_pure(e, vm, am)).collect(),
                            use_repr: c.lhs.use_repr,
                            input_transform: c.lhs.input_transform,
                            exact_floor: c.lhs.exact_floor,
                            aux_planes: c.lhs.aux_planes.clone(),
                        },
                        rhs: ContractOperand {
                            tensor: c.rhs.tensor,
                            access_map: c.rhs.access_map.iter().map(|e| rw_pure(e, vm, am)).collect(),
                            use_repr: c.rhs.use_repr,
                            input_transform: c.rhs.input_transform,
                            exact_floor: c.rhs.exact_floor,
                            aux_planes: c.rhs.aux_planes.clone(),
                        },
                        accum_dtype: c.accum_dtype,
                        outputs: c
                            .outputs
                            .iter()
                            .map(|(v, dt)| (vm.get(v).copied().unwrap_or(*v), *dt))
                            .collect(),
                        epilogue: c.epilogue.as_ref().map(|ep| ContractEpilogue {
                            accum_val: vm.get(&ep.accum_val).copied().unwrap_or(ep.accum_val),
                            body: rw_block(
                                &ep.body,
                                alloc,
                                vm,
                                am,
                                sm,
                                origin_map.as_deref_mut(),
                            ),
                            output_tensor: ep.output_tensor,
                        }),
                        exact_floor: c.exact_floor,
                        precision_target: c.precision_target.clone(),
                    })
                }
                Statement::Reduce {
                    domain,
                    iter_domain,
                    law,
                    pre_prune_body,
                    prune,
                    element_body,
                    outputs,
                    exact_floor,
                    precision_target,
                } => Statement::Reduce {
                    domain: *domain,
                    iter_domain: rw_dom(iter_domain, vm, am),
                    law: rw_law(law, vm, am),
                    pre_prune_body: pre_prune_body
                        .as_ref()
                        .map(|pb| rw_block(pb, alloc, vm, am, sm, origin_map.as_deref_mut())),
                    prune: prune.as_ref().map(|p| rw_prune(p, vm)),
                    element_body: rw_block(
                        element_body,
                        alloc,
                        vm,
                        am,
                        sm,
                        origin_map.as_deref_mut(),
                    ),
                    outputs: outputs
                        .iter()
                        .map(|o| match o {
                            ReduceOutput::Scalar { dst, dtype } => ReduceOutput::Scalar {
                                dst: vm.get(dst).copied().unwrap_or(*dst),
                                dtype: *dtype,
                            },
                            ReduceOutput::Tensor { dst, view } => ReduceOutput::Tensor {
                                dst: *dst,
                                view: view.clone(),
                            },
                        })
                        .collect(),
                    exact_floor: *exact_floor,
                    precision_target: precision_target.clone(),
                },
                Statement::Scan {
                    domain,
                    iter_domain,
                    law,
                    segment_reset,
                    state_in,
                    state_out,
                    tape_outputs,
                    checkpoints,
                    exact_floor,
                    state_precision_target,
                } => Statement::Scan {
                    domain: *domain,
                    iter_domain: rw_dom(iter_domain, vm, am),
                    law: match law {
                        RecurrenceLaw::Rank1Affine {
                            key_dim,
                            value_dim,
                            state_dtype,
                            per_channel_decay,
                            q,
                            k,
                            v,
                            decay,
                            beta,
                        } => RecurrenceLaw::Rank1Affine {
                            key_dim: rw_sym(key_dim, vm, am),
                            value_dim: rw_sym(value_dim, vm, am),
                            state_dtype: *state_dtype,
                            per_channel_decay: *per_channel_decay,
                            q: *q,
                            k: *k,
                            v: *v,
                            decay: *decay,
                            beta: *beta,
                        },
                        RecurrenceLaw::DiagonalAffine {
                            state_dim,
                            channel_dim,
                            state_dtype,
                            decay,
                            input_proj,
                            output_proj,
                            input,
                        } => RecurrenceLaw::DiagonalAffine {
                            state_dim: rw_sym(state_dim, vm, am),
                            channel_dim: rw_sym(channel_dim, vm, am),
                            state_dtype: *state_dtype,
                            decay: *decay,
                            input_proj: *input_proj,
                            output_proj: *output_proj,
                            input: *input,
                        },
                        RecurrenceLaw::OrderedStep {
                            state_dtypes,
                            step_body,
                        } => RecurrenceLaw::OrderedStep {
                            state_dtypes: state_dtypes.clone(),
                            step_body: rw_block(
                                step_body,
                                alloc,
                                vm,
                                am,
                                sm,
                                origin_map.as_deref_mut(),
                            ),
                        },
                    },
                    segment_reset: segment_reset.as_ref().map(|e| rw_pure(e, vm, am)),
                    state_in: state_in.iter().map(|v| rw_rv(v, vm, am)).collect(),
                    state_out: state_out.iter().map(|p| rw_param(p, vm)).collect(),
                    tape_outputs: tape_outputs
                        .iter()
                        .map(|t| TapeOutputDesc {
                            tensor: t.tensor,
                            indices: t.indices.iter().map(|e| rw_pure(e, vm, am)).collect(),
                            dtype: t.dtype,
                            precision_target: t.precision_target.clone(),
                        })
                        .collect(),
                    checkpoints: checkpoints
                        .iter()
                        .map(|c| CheckpointDesc {
                            tensor: c.tensor,
                            stride_steps: c.stride_steps.as_ref().map(|s| rw_sym(s, vm, am)),
                            target: c.target.clone(),
                        })
                        .collect(),
                    exact_floor: *exact_floor,
                    state_precision_target: state_precision_target.clone(),
                },
                Statement::Publish {
                    scope,
                    tensors,
                    publish_scope,
                } => Statement::Publish {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    tensors: tensors.clone(),
                    publish_scope: *publish_scope,
                },
                Statement::Collective {
                    scope,
                    op,
                    src,
                    dst,
                    elem_count,
                    dtype,
                    ranks,
                    peer_rank,
                    memory_scope,
                    exact_floor,
                    precision_target,
                } => Statement::Collective {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    op: *op,
                    src: *src,
                    dst: *dst,
                    elem_count: rw_sym(elem_count, vm, am),
                    dtype: *dtype,
                    ranks: ranks.clone(),
                    peer_rank: peer_rank.as_ref().map(|e| rw_pure(e, vm, am)),
                    memory_scope: *memory_scope,
                    exact_floor: *exact_floor,
                    precision_target: precision_target.clone(),
                },
                Statement::RingSignal {
                    scope,
                    ring,
                    record,
                    lane,
                    epoch,
                    payload_tensors,
                    lease_out,
                } => Statement::RingSignal {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    ring: *ring,
                    record: rw_pure(record, vm, am),
                    lane: rw_pure(lane, vm, am),
                    epoch: rw_pure(epoch, vm, am),
                    payload_tensors: payload_tensors.clone(),
                    lease_out: *lease_out,
                },
                Statement::RingAwait {
                    scope,
                    ring,
                    lease_in,
                    timeout_cycles,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    joins,
                } => Statement::RingAwait {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    ring: *ring,
                    lease_in: *lease_in,
                    timeout_cycles: timeout_cycles.as_ref().map(|e| rw_pure(e, vm, am)),
                    ready_arm: RingReadyArm {
                        lease_out: ready_arm.lease_out,
                        ready_views: ready_arm.ready_views.clone(),
                        body: rw_block(
                            &ready_arm.body,
                            alloc,
                            vm,
                            am,
                            sm,
                            origin_map.as_deref_mut(),
                        ),
                    },
                    timed_out_arm: RingDrainingArm {
                        lease_out: timed_out_arm.lease_out,
                        body: rw_block(
                            &timed_out_arm.body,
                            alloc,
                            vm,
                            am,
                            sm,
                            origin_map.as_deref_mut(),
                        ),
                    },
                    cancelled_arm: RingDrainingArm {
                        lease_out: cancelled_arm.lease_out,
                        body: rw_block(
                            &cancelled_arm.body,
                            alloc,
                            vm,
                            am,
                            sm,
                            origin_map.as_deref_mut(),
                        ),
                    },
                    joins: joins
                        .iter()
                        .map(|(p, a, b, c)| {
                            (
                                rw_param(p, vm),
                                rw_rv(a, vm, am),
                                rw_rv(b, vm, am),
                                rw_rv(c, vm, am),
                            )
                        })
                        .collect(),
                },
                Statement::RingStream {
                    domain,
                    scope,
                    ring,
                    lease_in,
                    item_axis,
                    item_count,
                    item_views,
                    item_body,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    joins,
                } => Statement::RingStream {
                    domain: *domain,
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    ring: *ring,
                    lease_in: *lease_in,
                    item_axis: am.get(item_axis).copied().unwrap_or(*item_axis),
                    item_count: rw_sym(item_count, vm, am),
                    item_views: item_views.clone(),
                    item_body: rw_block(item_body, alloc, vm, am, sm, origin_map.as_deref_mut()),
                    ready_arm: RingReadyArm {
                        lease_out: ready_arm.lease_out,
                        ready_views: ready_arm.ready_views.clone(),
                        body: rw_block(
                            &ready_arm.body,
                            alloc,
                            vm,
                            am,
                            sm,
                            origin_map.as_deref_mut(),
                        ),
                    },
                    timed_out_arm: RingDrainingArm {
                        lease_out: timed_out_arm.lease_out,
                        body: rw_block(
                            &timed_out_arm.body,
                            alloc,
                            vm,
                            am,
                            sm,
                            origin_map.as_deref_mut(),
                        ),
                    },
                    cancelled_arm: RingDrainingArm {
                        lease_out: cancelled_arm.lease_out,
                        body: rw_block(
                            &cancelled_arm.body,
                            alloc,
                            vm,
                            am,
                            sm,
                            origin_map.as_deref_mut(),
                        ),
                    },
                    joins: joins
                        .iter()
                        .map(|(p, a, b, c)| {
                            (
                                rw_param(p, vm),
                                rw_rv(a, vm, am),
                                rw_rv(b, vm, am),
                                rw_rv(c, vm, am),
                            )
                        })
                        .collect(),
                },
                Statement::RingPeek {
                    scope,
                    ring,
                    record,
                    lane,
                    epoch,
                    status_out,
                } => Statement::RingPeek {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    ring: *ring,
                    record: rw_pure(record, vm, am),
                    lane: rw_pure(lane, vm, am),
                    epoch: rw_pure(epoch, vm, am),
                    status_out: vm.get(status_out).copied().unwrap_or(*status_out),
                },
                Statement::RingRetire {
                    scope,
                    ring,
                    lease_in,
                } => Statement::RingRetire {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    ring: *ring,
                    lease_in: *lease_in,
                },
                Statement::RingDrain {
                    scope,
                    ring,
                    lease_in,
                } => Statement::RingDrain {
                    scope: sm.get(scope).copied().unwrap_or(*scope),
                    ring: *ring,
                    lease_in: *lease_in,
                },
            };
            stmts.push((new_sid, new_st));
        }
        ComputationBlock {
            scope: sm.get(&b.scope).copied().unwrap_or(b.scope),
            domain: b.domain,
            params: b.params.iter().map(|p| rw_param(p, vm)).collect(),
            stmts,
            yields: b.yields.iter().map(|y| rw_rv(y, vm, am)).collect(),
            local_scratches: b.local_scratches.clone(),
        }
    }

    rw_block(block, alloc, &val_map, &axis_map, &scope_map, stmt_origin_map)
}

fn unroll_small_reduce_over_contract_stmts(
    stmts: &mut Vec<(StmtId, Statement)>,
    views: &[ViewDecl],
    alloc: &mut CanonicalIdAllocator,
    max_s: i64,
    mut stmt_origin_map: Option<&mut HashMap<StmtId, SourceOrigin>>,
) -> usize {
    let mut unrolled_count = 0usize;
    let mut i = 0usize;
    while i < stmts.len() {
        let can_unroll = match &stmts[i].1 {
            Statement::Reduce {
                iter_domain:
                    IterationDomain::Range {
                        axis,
                        start: SymExpr::Const(start_c),
                        end,
                        step: SymExpr::Const(1),
                    },
                law: CertifiedLaw::Sum { .. },
                pre_prune_body: None,
                prune: None,
                element_body,
                outputs,
                ..
            } if outputs.len() == 1
                && element_body.yields.len() == 1
                && matches!(element_body.yields[0], RegionValue::Scalar(_, _))
                && block_contains_contract(element_body)
                && !block_has_sync_or_protocol_stmt(element_body) =>
            {
                if let (
                    Some(end_c),
                    ReduceOutput::Scalar {
                        dst: out_val,
                        dtype: out_dtype,
                    },
                ) = (resolve_static_const_extent(end, views), &outputs[0])
                {
                    let count = end_c - *start_c;
                    if count >= 1 && count <= max_s {
                        Some((*axis, *start_c, end_c, *out_val, *out_dtype))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((reduce_axis, start_c, end_c, out_val, out_dtype)) = can_unroll {
            let (reduce_sid, removed) = stmts.remove(i);
            let reduce_origin = stmt_origin_map
                .as_deref()
                .and_then(|m| m.get(&reduce_sid).copied());
            let Statement::Reduce { element_body, .. } = removed else {
                unreachable!()
            };
            let mut replacement: Vec<(StmtId, Statement)> = Vec::new();
            let mut prev_acc: Option<ValId> = None;
            let count = end_c - start_c;
            for iter_idx in 0..count {
                let s_val = start_c + iter_idx;
                let mut cloned = clone_block_with_local_alpha_rename(
                    &element_body,
                    alloc,
                    stmt_origin_map.as_deref_mut(),
                );
                let mut subst = HashMap::new();
                subst.insert(reduce_axis, AxisSubst::Const(s_val));
                subst_axes_in_block(&mut cloned, &subst);
                replacement.extend(cloned.stmts);
                let RegionValue::Scalar(term_expr, _) = cloned.yields.remove(0) else {
                    unreachable!()
                };
                let is_last = iter_idx + 1 == count;
                let acc_sid = alloc.fresh_stmt();
                if let (Some(map), Some(orig)) = (stmt_origin_map.as_deref_mut(), reduce_origin) {
                    map.insert(acc_sid, orig);
                }
                match prev_acc {
                    None => {
                        let dst = if is_last { out_val } else { alloc.fresh_val() };
                        replacement.push((
                            acc_sid,
                            Statement::Let {
                                dst,
                                expr: term_expr,
                                dtype: out_dtype,
                            },
                        ));
                        prev_acc = Some(dst);
                    }
                    Some(acc) => {
                        let dst = if is_last { out_val } else { alloc.fresh_val() };
                        replacement.push((
                            acc_sid,
                            Statement::Let {
                                dst,
                                expr: PureExpr::Binary {
                                    op: seismic_loop_ir::PureBinaryOp::Add,
                                    lhs: Box::new(PureExpr::Val(acc)),
                                    rhs: Box::new(term_expr),
                                    dtype: out_dtype,
                                },
                                dtype: out_dtype,
                            },
                        ));
                        prev_acc = Some(dst);
                    }
                }
            }
            let added = replacement.len();
            stmts.splice(i..i, replacement);
            unrolled_count += 1;
            i += added;
            continue;
        }

        // Recurse into nested blocks.
        match &mut stmts[i].1 {
            Statement::ParFor { body, .. }
            | Statement::SeqFor { body, .. }
            | Statement::ReduceByIndex { body, .. } => {
                unrolled_count += unroll_small_reduce_over_contract_stmts(
                    &mut body.stmts,
                    views,
                    alloc,
                    max_s,
                    stmt_origin_map.as_deref_mut(),
                );
            }
            Statement::If {
                then_block,
                else_block,
                ..
            } => {
                unrolled_count += unroll_small_reduce_over_contract_stmts(
                    &mut then_block.stmts,
                    views,
                    alloc,
                    max_s,
                    stmt_origin_map.as_deref_mut(),
                );
                unrolled_count += unroll_small_reduce_over_contract_stmts(
                    &mut else_block.stmts,
                    views,
                    alloc,
                    max_s,
                    stmt_origin_map.as_deref_mut(),
                );
            }
            Statement::While {
                cond_block, body, ..
            } => {
                unrolled_count += unroll_small_reduce_over_contract_stmts(
                    &mut cond_block.stmts,
                    views,
                    alloc,
                    max_s,
                    stmt_origin_map.as_deref_mut(),
                );
                unrolled_count += unroll_small_reduce_over_contract_stmts(
                    &mut body.stmts,
                    views,
                    alloc,
                    max_s,
                    stmt_origin_map.as_deref_mut(),
                );
            }
            Statement::Contract(c) => {
                if let Some(ep) = &mut c.epilogue {
                    unrolled_count += unroll_small_reduce_over_contract_stmts(
                        &mut ep.body.stmts,
                        views,
                        alloc,
                        max_s,
                        stmt_origin_map.as_deref_mut(),
                    );
                }
            }
            _ => {}
        }
        i += 1;
    }
    unrolled_count
}

#[cfg(test)]
mod checked_val_equiv_tests {
    use super::*;

    #[test]
    fn checked_merge_rejects_contradictory_constants_divisibility_and_empty_bounds() {
        // 1. Contradictory wired known_dims constants (H=64 vs H=96) are rejected cleanly.
        {
            let mut ve = ValEquiv::default();
            let e0 = EntryInstanceId(0);
            let e1 = EntryInstanceId(1);
            ve.register_entry_val(e0, ValId(1), ValId(10));
            ve.register_entry_val(e1, ValId(1), ValId(20));
            let mut obls = Vec::new();
            ve.unify_sym_wired("wired", &SymExpr::Param(ValId(10)), &SymExpr::Param(ValId(20)), &mut obls);

            let f0 = EntryValFacts {
                present_indices: Default::default(),
                disjoint_segments: Default::default(),
                unique_indices: Default::default(),
                known_consts: BTreeMap::from([(ValId(1), 64)]),
                divisibility: vec![(ValId(1), 32)],
            };
            let f1 = EntryValFacts {
                present_indices: Default::default(),
                disjoint_segments: Default::default(),
                unique_indices: Default::default(),
                known_consts: BTreeMap::from([(ValId(1), 96)]),
                divisibility: vec![],
            };
            ve.merge_entry_facts_checked(e0, &f0, &mut obls)
                .expect("entry 0 consistent");
            assert!(
                obls.iter().any(|o| matches!(
                    o,
                    ProofObligation::DimEqual {
                        lhs: SymExpr::Param(ValId(10)),
                        rhs: SymExpr::Const(64),
                        ..
                    }
                )),
                "known_dim must emit exact DimEqual on original pre-union ValId: {obls:?}"
            );
            let err = ve
                .merge_entry_facts_checked(e1, &f1, &mut obls)
                .expect_err("wired H=64 vs H=96 must fail checked merge");
            assert!(err.contains("64") && err.contains("96"), "unexpected error: {err}");
        }

        // 2. Constant violating divisibility (H=33 with H % 32 == 0) is rejected cleanly.
        {
            let mut ve = ValEquiv::default();
            let e0 = EntryInstanceId(0);
            ve.register_entry_val(e0, ValId(2), ValId(12));
            let mut obls = Vec::new();
            let f0 = EntryValFacts {
                present_indices: Default::default(),
                disjoint_segments: Default::default(),
                unique_indices: Default::default(),
                known_consts: BTreeMap::from([(ValId(2), 33)]),
                divisibility: vec![(ValId(2), 32)],
            };
            let err = ve
                .merge_entry_facts_checked(e0, &f0, &mut obls)
                .expect_err("H=33 with H % 32 == 0 must fail checked merge");
            assert!(err.contains("32") && err.contains("33"), "unexpected error: {err}");
        }

        // 3. Empty bound interval ([64, 32]) is rejected by check_consistency.
        {
            let mut ve = ValEquiv::default();
            ve.record_bounds(ValId(5), Some(64), None);
            ve.record_bounds(ValId(5), None, Some(32));
            let err = ve
                .check_consistency()
                .expect_err("empty bound interval [64, 32] must fail consistency check");
            assert!(err.contains("empty bound interval"), "unexpected error: {err}");
        }

        // 4. Explicit S=0 (full-RoPE) folds 2*P + S = 2*64 + 0 = 128 and emits DimEqual(S, 0).
        {
            let mut ve = ValEquiv::default();
            let e0 = EntryInstanceId(0);
            ve.register_entry_val(e0, ValId(1), ValId(10)); // P
            ve.register_entry_val(e0, ValId(2), ValId(11)); // S
            let mut obls = Vec::new();
            let f0 = EntryValFacts {
                present_indices: Default::default(),
                disjoint_segments: Default::default(),
                unique_indices: Default::default(),
                known_consts: BTreeMap::from([(ValId(1), 64), (ValId(2), 0)]),
                divisibility: vec![],
            };
            ve.merge_entry_facts_checked(e0, &f0, &mut obls)
                .expect("P=64, S=0 consistent");
            assert_eq!(ve.known_const_of(ValId(10)), Some(64));
            assert_eq!(ve.known_const_of(ValId(11)), Some(0));
            let w_expr = SymExpr::Add(
                Box::new(SymExpr::Mul(
                    Box::new(SymExpr::Const(2)),
                    Box::new(SymExpr::Param(ValId(10))),
                )),
                Box::new(SymExpr::Param(ValId(11))),
            );
            assert_eq!(ve.sym_upper_bound(&w_expr), Some(128));
            assert!(
                obls.iter().any(|o| matches!(
                    o,
                    ProofObligation::DimEqual {
                        lhs: SymExpr::Param(ValId(11)),
                        rhs: SymExpr::Const(0),
                        ..
                    }
                )),
                "explicit S=0 must emit exact DimEqual(S, 0): {obls:?}"
            );
        }
    }

    #[test]
    fn record_stmt_const_fact_composed_scope_never_double_remaps_colliding_ids() {
        let mut ve = ValEquiv::default();
        let e0 = EntryInstanceId(0);
        // Non-identity remap collision:
        //   local ValId(0)  -> composed ValId(10)
        //   local ValId(10) -> composed ValId(20)  (dynamic, must stay unknown!)
        ve.register_entry_val(e0, ValId(0), ValId(10));
        ve.register_entry_val(e0, ValId(10), ValId(20));

        // Recording composed `Let 10 = 7` MUST record 10 == 7 and MUST NOT leak 7 into 20.
        let composed_let = Statement::Let {
            dst: ValId(10),
            expr: PureExpr::Const(ReferenceScalar::U32(7)),
            dtype: DType::U32,
        };
        ve.record_stmt_const_fact(&composed_let, ConstFactScope::Composed);
        assert_eq!(ve.known_const_of(ValId(10)), Some(7));
        assert_eq!(
            ve.known_const_of(ValId(20)),
            None,
            "composed Let 10 = 7 must NEVER double-remap into unrelated dynamic ValId(20)"
        );
        assert_eq!(ve.entry_known_const(e0, ValId(10)), None);
        assert!(ve.check_consistency().is_ok());

        // Contrast: source-scoped `Let local 0 = 7` maps ONCE to composed 10 (still never 20).
        let mut ve_src = ValEquiv::default();
        ve_src.register_entry_val(e0, ValId(0), ValId(10));
        ve_src.register_entry_val(e0, ValId(10), ValId(20));
        let remap = HashMap::from([(ValId(0), ValId(10)), (ValId(10), ValId(20))]);
        let local_let = Statement::Let {
            dst: ValId(0),
            expr: PureExpr::Const(ReferenceScalar::U32(7)),
            dtype: DType::U32,
        };
        ve_src.record_stmt_const_fact(
            &local_let,
            ConstFactScope::SourceEntry {
                entry: e0,
                val_remap: &remap,
            },
        );
        assert_eq!(ve_src.known_const_of(ValId(10)), Some(7));
        assert_eq!(ve_src.entry_known_const(e0, ValId(0)), Some(7));
        assert_eq!(ve_src.known_const_of(ValId(20)), None);
        assert!(ve_src.check_consistency().is_ok());
    }

    #[test]
    fn phase2b_uniform_scale_exact_flow_and_checkpoint_ledger_proof() {
        use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
        use seismic_lang::program::ExactFloorSet;
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::compute::{
            ContractAxis, ContractEpilogue, ContractOperand, ContractSpec,
        };

        let f32_repr = seismic_lang::registry::dense(DType::F32);
        let spec = ContractSpec {
            domain: WorkDomainId(1),
            batch_axes: vec![],
            m_axes: vec![ContractAxis { axis: AxisId(0), extent: SymExpr::Const(16) }],
            n_axes: vec![ContractAxis { axis: AxisId(1), extent: SymExpr::Const(64) }],
            k_axes: vec![ContractAxis { axis: AxisId(2), extent: SymExpr::Const(256) }],
            lhs: ContractOperand {
                tensor: TensorId(1),
                access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                use_repr: f32_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            rhs: ContractOperand {
                tensor: TensorId(2),
                access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                use_repr: f32_repr,
                input_transform: None,
                exact_floor: false,
                aux_planes: vec![],
            },
            accum_dtype: DType::F32,
            outputs: vec![(ValId(10), DType::F32)],
            epilogue: None,
            exact_floor: false,
            precision_target: Some(ObservableTarget::result(0)),
        };
        let ve = ValEquiv::default();
        let prov = DeclaredProvenance::default();
        let floors = ExactFloorSet::default();
        let k_ext = SymExpr::Const(256);

        // 1. Exact contract: +1.0 (s = +2^0) is bit-identical -> ADMITTED;
        //    -1.0 / -2.0 (negative sign flips ±0.0) and 3/2 / 3.0 are NOT -> REJECTED!
        let one = PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()));
        let neg_one = PureExpr::Const(ReferenceScalar::F32((-1.0f32).to_bits()));
        let two = PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits()));
        let neg_two = PureExpr::Const(ReferenceScalar::F32((-2.0f32).to_bits()));
        let three_halves = PureExpr::Const(ReferenceScalar::F32(1.5f32.to_bits()));
        let three = PureExpr::Const(ReferenceScalar::F32(3.0f32.to_bits()));
        assert_eq!(
            prove_uniform_scale_absorption(
                false, &one, &k_ext, &[&spec], &ve, &prov, &PrecisionContract::Exact, &floors, false, None,
            ),
            Ok(UniformScaleAbsorptionProof::BitIdenticalPowerOfTwo { exponent: 0 })
        );
        assert!(
            prove_uniform_scale_absorption(
                false, &neg_one, &k_ext, &[&spec], &ve, &prov, &PrecisionContract::Exact, &floors, false, None,
            ).is_err(),
            "negative -1.0 flips signed zero and must be rejected as exact equivariance"
        );
        assert!(
            prove_uniform_scale_absorption(
                false, &three_halves, &k_ext, &[&spec], &ve, &prov, &PrecisionContract::Exact, &floors, false, None,
            ).is_err(),
            "s=3/2 is not a power of two and must be rejected under Exact"
        );
        // +2^1 = +2.0 with proven overflow/underflow-free interval across unchanged bilinear F32 graph -> ADMITTED!
        let safe_domain = ScaleDomainBound {
            interval: ScaleInputInterval {
                min_normal_abs: 1.0e-10,
                max_abs: 1.0e10,
            },
            max_condition_number: None,
        };
        assert_eq!(
            prove_uniform_scale_absorption(
                false, &two, &k_ext, &[&spec], &ve, &prov, &PrecisionContract::Exact, &floors, false, Some(safe_domain),
            ),
            Ok(UniformScaleAbsorptionProof::BitIdenticalPowerOfTwo { exponent: 1 })
        );
        assert!(
            prove_uniform_scale_absorption(
                false, &neg_two, &k_ext, &[&spec], &ve, &prov, &PrecisionContract::Exact, &floors, false, Some(safe_domain),
            ).is_err(),
            "negative -2.0 must be rejected as exact equivariance"
        );
        // Non-unchanged bilinear graph (e.g. BF16 accum) rejects even +2^0 under Exact!
        let mut non_f32_spec = spec.clone();
        non_f32_spec.accum_dtype = DType::BF16;
        assert!(
            prove_uniform_scale_absorption(
                false, &one, &k_ext, &[&non_f32_spec], &ve, &prov, &PrecisionContract::Exact, &floors, false, None,
            ).is_err(),
            "non-F32 accumulator breaks operation-graph equivariance"
        );

        // 2. Decisive M2 binary32 RNE 33⅓% counterexample:
        //    h = 2^-23, x = (1 + h, -1), w = (1, 1), s = 3/2.
        let h: f32 = 2.0_f32.powi(-23);
        let x0: f32 = 1.0_f32 + h;
        let x1: f32 = -1.0_f32;
        let w0: f32 = 1.0_f32;
        let w1: f32 = 1.0_f32;
        let s: f32 = 1.5_f32;
        let postscaled: f32 = s * (x0 * w0 + x1 * w1); // 1.5 * h
        let prescaled: f32 = (s * x0) * w0 + (s * x1) * w1; // (1.5 + 2h) - 1.5 = 2h
        let rel_err = (f64::from(prescaled) - f64::from(postscaled)).abs() / f64::from(postscaled).abs();
        assert!(
            (rel_err - (1.0 / 3.0)).abs() < 1e-12,
            "M2 binary32 RNE counterexample must reproduce exact 33⅓% relative error, got {rel_err}"
        );
        // Sound M2 absolute error bound |A - B| <= |s| * S * [2u + (1+u)(beta_A + beta_B)]:
        let u_f32 = f64::from(f32::EPSILON) * 0.5;
        let s_l1 = f64::from(x0.abs() * w0.abs()) + f64::from(x1.abs() * w1.abs());
        let beta_2 = (2.0 * u_f32) / (1.0 - 2.0 * u_f32);
        let abs_bound = m2_uniform_scale_abs_error_bound(f64::from(s), s_l1, beta_2, beta_2, u_f32);
        assert!(
            (f64::from(prescaled) - f64::from(postscaled)).abs() <= abs_bound,
            "M2 absolute error bound must soundly upper-bound the 33⅓% counterexample"
        );
        // Under the counterexample's real condition number kappa = S / |x.w| = (2 + h) / h,
        // prove_uniform_scale_absorption MUST REJECT even under FidelityMargin!
        let kappa_counterexample = s_l1 / f64::from(x0 * w0 + x1 * w1).abs();
        let counterexample_domain = ScaleDomainBound {
            interval: ScaleInputInterval {
                min_normal_abs: f64::from(h),
                max_abs: 4.0,
            },
            max_condition_number: Some(kappa_counterexample),
        };
        let k2 = SymExpr::Const(2);
        let std_prec = PrecisionContract::default_fidelity_margin();
        assert!(
            prove_uniform_scale_absorption(
                false, &three_halves, &k2, &[&spec], &ve, &prov, &std_prec, &floors, false, Some(counterexample_domain),
            ).is_err(),
            "M2 33⅓% counterexample condition number must be rejected under FidelityMargin"
        );

        // 3. Analytical RelativeRms without a proven condition bound MUST BE REJECTED (never fabricated unit-condition witness).
        let loose_rms = PrecisionContract::relative_rms(0.05).unwrap();
        assert!(
            prove_uniform_scale_absorption(
                false, &three, &k_ext, &[&spec], &ve, &prov, &loose_rms, &floors, false, None,
            ).is_err(),
            "analytical RelativeRms without proven condition number must fail closed"
        );
        // With an explicit proven well-conditioned domain (e.g. nonnegative operands, kappa = 1.0),
        // loose RelativeRms(0.05) passes ConditionBoundVerified while strict RelativeRms(1e-8) rejects!
        let unit_cond_domain = ScaleDomainBound {
            interval: safe_domain.interval,
            max_condition_number: Some(1.0),
        };
        assert!(matches!(
            prove_uniform_scale_absorption(
                false, &three, &k_ext, &[&spec], &ve, &prov, &loose_rms, &floors, false, Some(unit_cond_domain),
            ),
            Ok(UniformScaleAbsorptionProof::ConditionBoundVerified { condition_number, .. })
                if condition_number == 1.0
        ));
        let strict = PrecisionContract::relative_rms(1.0e-8).unwrap();
        assert!(
            prove_uniform_scale_absorption(
                false, &three, &k_ext, &[&spec], &ve, &prov, &strict, &floors, false, Some(unit_cond_domain),
            ).is_err(),
            "strict RelativeRms(1e-8) must reject M2 bound for K=256"
        );

        // 4. Default FidelityMargin without a static condition bound NEVER fabricates a proof;
        //    it returns RequiresEmpiricalQualification so the unabsorbed baseline stays on the frontier.
        let res = prove_uniform_scale_absorption(
            false, &three, &k_ext, &[&spec], &ve, &prov, &std_prec, &floors, false, None,
        );
        assert!(
            matches!(res, Ok(UniformScaleAbsorptionProof::RequiresEmpiricalQualification { .. })),
            "expected RequiresEmpiricalQualification under unconditioned FidelityMargin, got {res:?}"
        );

        // 5. Discrete boundary (Select in epilogue) fails closed even under FidelityMargin.
        let mut discrete_spec = spec.clone();
        discrete_spec.epilogue = Some(ContractEpilogue {
            accum_val: ValId(10),
            body: ComputationBlock {
                scope: ControlScopeId(2),
                domain: WorkDomainId(2),
                params: vec![],
                stmts: vec![(
                    StmtId(99),
                    Statement::Let {
                        dst: ValId(11),
                        dtype: DType::F32,
                        expr: PureExpr::Select {
                            cond: Box::new(PureExpr::Const(ReferenceScalar::Bool(true))),
                            then_val: Box::new(PureExpr::Val(ValId(10))),
                            else_val: Box::new(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits()))),
                            dtype: DType::F32,
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            output_tensor: None,
        });
        assert!(
            prove_uniform_scale_absorption(
                false, &three, &k_ext, &[&discrete_spec], &ve, &prov, &std_prec, &floors, false, None,
            ).is_err(),
            "discrete boundary in epilogue must fail closed"
        );
    }

    #[test]
    fn alt_use_edges_base_preserved_across_vertical_fusion_and_unabsorbed_scale_alternative() {
        let edge_a = seismic_loop_ir::UseEdge {
            consumer: StmtId(1),
            operand_idx: 0,
            val: ValId(10),
            rounded_repr: Some(seismic_lang::registry::dense(DType::F32)),
            exact_required: false,
        };
        let edge_b = seismic_loop_ir::UseEdge {
            consumer: StmtId(2),
            operand_idx: 1,
            val: ValId(11),
            rounded_repr: Some(seismic_lang::registry::dense(DType::F32)),
            exact_required: false,
        };

        // Combined vertical fusion (alt_count = 2) + non-bit-identical scale absorption:
        // taking on the last vertical-fusion alternative previously emptied alt_use_edges_base!
        let mut base = vec![edge_a, edge_b];
        let alt0 = take_or_clone_alt_use_edges(&mut base, 0, 2, true);
        let alt1 = take_or_clone_alt_use_edges(&mut base, 1, 2, true);
        assert_eq!(alt0.len(), 2);
        assert_eq!(alt1.len(), 2);
        let unabs = std::mem::take(&mut base);
        assert_eq!(
            unabs,
            vec![edge_a, edge_b],
            "unabsorbed uniform-scale alternative must retain full non-empty use_edges after vertical-fusion alternatives"
        );
        assert!(base.is_empty());

        // Without non-bit-identical scale absorption, the final vertical-fusion alternative moves without cloning.
        let mut base_no_unabs = vec![edge_a, edge_b];
        let only_alt = take_or_clone_alt_use_edges(&mut base_no_unabs, 0, 1, false);
        assert_eq!(only_alt, vec![edge_a, edge_b]);
        assert!(base_no_unabs.is_empty());
    }

    #[test]
    fn phase2b_coupled_contract_epilogue_extracts_dense_expand_multi_accum() {
        use seismic_loop_ir::compute::{ContractAxis, ContractEpilogue, ContractOperand, ContractSpec};

        let f32_repr = seismic_lang::registry::dense(DType::F32);
        let mk_spec = |rhs_tid: TensorId, out_val: ValId, epilogue: Option<ContractEpilogue>| {
            ContractSpec {
                domain: WorkDomainId(1),
                batch_axes: vec![],
                m_axes: vec![ContractAxis { axis: AxisId(0), extent: SymExpr::Const(16) }],
                n_axes: vec![ContractAxis { axis: AxisId(1), extent: SymExpr::Const(64) }],
                k_axes: vec![ContractAxis { axis: AxisId(2), extent: SymExpr::Const(128) }],
                lhs: ContractOperand {
                    tensor: TensorId(0),
                    access_map: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(2))],
                    use_repr: f32_repr,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                rhs: ContractOperand {
                    tensor: rhs_tid,
                    access_map: vec![PureExpr::Axis(AxisId(1)), PureExpr::Axis(AxisId(2))],
                    use_repr: f32_repr,
                    input_transform: None,
                    exact_floor: false,
                    aux_planes: vec![],
                },
                accum_dtype: DType::F32,
                outputs: vec![(out_val, DType::F32)],
                epilogue,
                exact_floor: false,
                precision_target: None,
            }
        };
        let glu_body = ComputationBlock {
            scope: ControlScopeId(2),
            domain: WorkDomainId(2),
            params: vec![],
            stmts: vec![(
                StmtId(3),
                Statement::Store {
                    scope: ControlScopeId(2),
                    tensor: TensorId(3),
                    indices: vec![PureExpr::Axis(AxisId(0)), PureExpr::Axis(AxisId(1))],
                    value: PureExpr::Binary {
                        op: seismic_loop_ir::PureBinaryOp::Mul,
                        lhs: Box::new(PureExpr::Val(ValId(1))),
                        rhs: Box::new(PureExpr::Val(ValId(2))),
                        dtype: DType::F32,
                    },
                },
            )],
            yields: vec![],
            local_scratches: vec![],
        };
        let par_body = ComputationBlock {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (StmtId(1), Statement::Contract(mk_spec(TensorId(1), ValId(1), None))),
                (
                    StmtId(2),
                    Statement::Contract(mk_spec(
                        TensorId(2),
                        ValId(2),
                        Some(ContractEpilogue {
                            accum_val: ValId(2),
                            body: glu_body,
                            output_tensor: Some(TensorId(3)),
                        }),
                    )),
                ),
            ],
            yields: vec![],
            local_scratches: vec![],
        };
        let coupled = extract_coupled_contract_epilogue(&par_body, &ValEquiv::default())
            .expect("coupled gate+up epilogue must extract cleanly");
        assert!(coupled.is_multi_accum());
        assert_eq!(coupled.contract_stmt_indices, vec![0, 1]);
        assert_eq!(coupled.accum_vals, vec![ValId(1), ValId(2)]);
        assert_eq!(coupled.output_tensor, Some(TensorId(3)));
    }
}

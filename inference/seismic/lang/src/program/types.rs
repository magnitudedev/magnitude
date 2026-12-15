//! Seismic Contract 1 types: staged generics, refined index/niche types,
//! tractable CuTe layouts, physical write granularity, multi-lane linear async
//! rings/leases, unified precision floors, and `LogicalKernelEntry`.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::entry::{AliasRule, Dimension, EntryDomain, TensorAccess};
use crate::expr::{ExprArena, NatExpr, SymbolId};
use crate::ids::{
    DimensionId, EntryContent, ModuleHash, ParameterId, RepresentationId, SchemaId,
    SemanticValueId, StableEntryId,
};
pub use crate::intrinsics::ReduceOp;
use crate::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use crate::types::DType;

use super::channel::ChannelAbi;
use super::contract::BindObligation;

/// Read-only signature structure projected from checked source types.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignatureType {
    Unit,
    Tuple(Vec<SignatureType>),
    Tensor {
        access: TensorAccess,
        rank: u32,
        element: ElementSummary,
    },
    Scalar(DType),
    Index,
    Range,
    OptIndex,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ElementSummary {
    /// A fixed dtype or packed representation, by registry name.
    Fixed(String),
    /// Bound at preparation time by an element parameter name.
    Parameter(String),
}

// ---------------------------------------------------------------------------
// 1.1 Staged Generics (`<dim, const, repr>`) & Bindings
// ---------------------------------------------------------------------------

/// Canonical IEEE-754 `f32` bit wrapper providing total `Eq`, `Ord`, and `Hash`
/// for `const` staged parameters and `KernelEntry::Spec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct F32Bits(pub u32);

impl F32Bits {
    /// Canonical quiet NaN bit pattern.
    pub const CANONICAL_QNAN_BITS: u32 = 0x7FC0_0000;

    #[inline]
    pub fn from_f32(v: f32) -> Self {
        if v.is_nan() {
            Self(Self::CANONICAL_QNAN_BITS)
        } else {
            Self(v.to_bits())
        }
    }

    #[inline]
    pub const fn to_f32(self) -> f32 {
        f32::from_bits(self.0)
    }
}

/// Per-use input transform profile governing hoisted activation quantization / packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputTransformProfile {
    PreQuantizeActI8Symmetric,
    PreQuantizeActI8Affine,
    PreQuantizeActFp4E2M1,
    PackDenseFragment,
}

/// Compile/prepare-time staged parameter declared on a entry `<...>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StagedParam {
    /// Dynamic or static symbolic extent (`dim N`, `dim M`).
    Dim {
        id: DimensionId,
        name: String,
        symbol: SymbolId,
        admits_zero: bool,
    },
    /// Compile/prepare-time constant (`const BLOCK_SIZE: u32`, `const CAUSAL: bool`, `const ACT: ActKind`).
    Const {
        name: String,
        ty: ConstTy,
        /// An integer constant may also occur in a tensor shape or a bind
        /// obligation. This checked symbol takes its value from the same
        /// staged binding as the body, never from an invocation parameter.
        dimension_symbol: Option<SymbolId>,
        /// An omitted optional constant specializes to None.
        optional: bool,
        default: Option<ConstValue>,
    },
    /// Element/storage representation parameter (`repr W: QuantWeights`, `repr T: DenseFloat`).
    Repr {
        name: String,
        bound: ReprBound,
    },
}

/// Closed set of types permitted for `const` staged parameters.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ConstTy {
    Bool,
    U32,
    U64,
    I32,
    /// Canonical IEEE-754 f32 bit pattern (total `Eq`/`Ord`/`Hash` by construction).
    F32Bits,
    /// Source-declared finite `enum` (e.g. `Activation { Silu, Gelu, Relu2 }`).
    Enum {
        name: String,
        variants: Vec<String>,
    },
}

/// Concrete value bound to a `StagedParam::Const` at monomorphization / `prepare(device, spec)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ConstValue {
    Bool(bool),
    U32(u32),
    U64(u64),
    I32(i32),
    /// Stored as canonical `f32::to_bits()` (quiet NaN canonicalized) so hashing is deterministic.
    F32Bits(u32),
    EnumVariant {
        enum_name: String,
        ordinal: u32,
    },
}

impl ConstValue {
    /// Nonnegative integer constants are the shapes visible to both generated
    /// Rust callers and the source dimension solver.
    pub fn natural(&self) -> Option<u64> {
        match self {
            Self::U32(n) => Some(u64::from(*n)),
            Self::U64(n) => Some(*n),
            Self::I32(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }

    #[inline]
    pub fn from_f32(v: f32) -> Self {
        Self::F32Bits(F32Bits::from_f32(v).0)
    }
}

/// Admissibility bound on a `StagedParam::Repr` parameter.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReprBound {
    Any,
    DenseOnly,
    QuantizedOnly,
    /// Must have a registered exact conversion to/from another named `repr` parameter.
    ConvertibleTo { target_param: String },
    /// Pinned to one concrete representation.
    Exact(RepresentationId),
}

/// Complete prepare-time binding set.
/// Directly hashed into `seismic_runtime::compile_cache::CompileCacheKey`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StagedBindings {
    pub consts: BTreeMap<String, ConstValue>,
    pub reprs: BTreeMap<String, RepresentationId>,
    /// Presence flags for `Option<&View>` / `Option<&mut View>` / `Option<Lease>` ports,
    /// enabling dead-code elimination at monomorphization (kills `empty_f32` dummies).
    pub optional_ports: BTreeMap<String, bool>,
    /// Optional proven model dimension specializations (e.g. `"W"` = `2*P + S`, `"G"` = group heads)
    /// carried from the caller into scheduling/codegen for register-budgeted specialization.
    #[serde(default)]
    pub known_dims: BTreeMap<String, u32>,
    /// Number of present words in an immutable optional-index vector.
    /// The dispatch obligation checks this against the pinned generation.
    #[serde(default)]
    pub present_indices: BTreeMap<String, u64>,
}

impl StagedBindings {
    /// Unspecified optional ports remain present. An explicit false removes the port.
    pub fn port_present(&self, name: &str) -> bool {
        self.optional_ports.get(name).copied().unwrap_or(true)
    }

    /// Deterministic SHA-256 digest for `CompileCacheKey::repr_signature_digest` + `statics_digest`.
    pub fn stable_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"seismic.staged_bindings.v1");

        hasher.update((self.consts.len() as u64).to_le_bytes());
        for (name, val) in &self.consts {
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            match val {
                ConstValue::Bool(b) => {
                    hasher.update([0u8, u8::from(*b)]);
                }
                ConstValue::U32(v) => {
                    hasher.update([1u8]);
                    hasher.update(v.to_le_bytes());
                }
                ConstValue::U64(v) => {
                    hasher.update([2u8]);
                    hasher.update(v.to_le_bytes());
                }
                ConstValue::I32(v) => {
                    hasher.update([3u8]);
                    hasher.update(v.to_le_bytes());
                }
                ConstValue::F32Bits(bits) => {
                    hasher.update([4u8]);
                    hasher.update(bits.to_le_bytes());
                }
                ConstValue::EnumVariant { enum_name, ordinal } => {
                    hasher.update([5u8]);
                    hasher.update((enum_name.len() as u64).to_le_bytes());
                    hasher.update(enum_name.as_bytes());
                    hasher.update(ordinal.to_le_bytes());
                }
            }
        }

        hasher.update((self.reprs.len() as u64).to_le_bytes());
        for (name, repr) in &self.reprs {
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update(repr.key().to_le_bytes());
        }

        hasher.update((self.optional_ports.len() as u64).to_le_bytes());
        for (name, present) in &self.optional_ports {
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update([u8::from(*present)]);
        }

        if !self.present_indices.is_empty() {
            hasher.update(b"present_indices.v1");
            hasher.update((self.present_indices.len() as u64).to_le_bytes());
            for (name, count) in &self.present_indices {
                hasher.update((name.len() as u64).to_le_bytes());
                hasher.update(name.as_bytes());
                hasher.update(count.to_le_bytes());
            }
        }
        if !self.known_dims.is_empty() {
            hasher.update(b"known_dims.v1");
            hasher.update((self.known_dims.len() as u64).to_le_bytes());
            for (name, val) in &self.known_dims {
                hasher.update((name.len() as u64).to_le_bytes());
                hasher.update(name.as_bytes());
                hasher.update(val.to_le_bytes());
            }
        }

        hasher.finalize().into()
    }
}

// ---------------------------------------------------------------------------
// 1.2 Refined Index Types & Niche-Packed Enums
// ---------------------------------------------------------------------------

/// Scalar and tensor `Option<Index>` share one reserved 32-bit code.
/// A present payload must survive packing without becoming absence.
pub const ABSENT_INDEX: u32 = u32::MAX;

pub fn encode_optional_index(index: Option<u64>) -> Option<u32> {
    match index {
        None => Some(ABSENT_INDEX),
        Some(value) => u32::try_from(value).ok().filter(|&word| word != ABSENT_INDEX),
    }
}

pub fn decode_optional_index(word: u32) -> Option<u64> {
    (word != ABSENT_INDEX).then_some(u64::from(word))
}

/// Exact symbolic dimension bound expression inside the entry's `ExprArena`.
pub type DimExpr = NatExpr;

/// Refined index, range, optional-index, and multi-way niche-packed enum types.
/// Bounds are discharged ONCE at the bind boundary (host) or by construction (GPU producer),
/// so GPU kernels execute with zero runtime OOB checks.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RefinedIndexTy {
    /// `index[N]`: guaranteed `0 <= value < bound`.
    Index {
        bound: DimExpr,
        storage: DType,
    },
    /// `range[N]`: guaranteed `0 <= start <= end <= bound`.
    Range {
        bound: DimExpr,
        storage: DType,
    },
    /// `index[N]?`: 2-way niche-packed optional index (e.g. `-1i32` or `u32::MAX` sentinel).
    OptIndex {
        bound: DimExpr,
        storage: DType,
        absent_sentinel: u64,
    },
    /// Multi-way niche-packed enum (e.g. `Bank(index[S]) | Tier(index[TR]) | Absent`,
    /// or `Empty | Tombstone | Key(index[V])`).
    /// Variant encoded intervals are statically proven disjoint by `seismic-lang`.
    NicheEnum(NicheEnumTy),
}

impl RefinedIndexTy {
    /// Physical word type. A range packs two 32-bit endpoints in a single word.
    pub fn storage_dtype(&self) -> DType {
        match self {
            Self::Index { storage, .. }
            | Self::Range { storage, .. }
            | Self::OptIndex { storage, .. } => *storage,
            Self::NicheEnum(ty) => ty.storage,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NicheEnumTy {
    pub name: String,
    pub storage: DType,
    pub variants: Vec<NicheVariant>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NicheVariant {
    pub name: String,
    pub payload: NichePayload,
    /// Disjoint encoding offset in `storage` bit space:
    /// - `Unit`: encoded value == `base_code`
    /// - `BoundedIndex { bound }`: encoded value in `base_code .. base_code + bound`
    pub base_code: NicheOffset,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NichePayload {
    Unit,
    BoundedIndex { bound: DimExpr },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NicheOffset {
    /// Fixed constant sentinel or base (e.g. `0`, `1`, `u32::MAX as u64`, `(-1i32) as u32 as u64`).
    Const(u64),
    /// Symbolic offset derived from preceding variant bounds.
    Expr(DimExpr),
}

// ---------------------------------------------------------------------------
// 1.3 `ViewType`, Tractable CuTe Layout & Physical Write Granularity
// ---------------------------------------------------------------------------

/// Complete semantic + physical type of a `View<D, T>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ViewType {
    pub domain: ViewDomain,
    /// Tractable CuTe-style `(shape, stride)` layout tree.
    pub layout: Option<TractableLayout>,
    pub elem: ViewElem,
    /// Physical data-word and scale-block write granularity for ownership/disjointness
    /// and `seismic-operand` vectorization.
    pub granularity: WriteGranularity,
    /// Storage backing and access rights for this view.
    pub backing: ViewBacking,
}

/// Iteration / coordinate domain of a `View`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ViewDomain {
    /// Dense rectangular product `0..d0 x 0..d1 x ...`.
    Rectangular(Vec<DimExpr>),
    /// Ragged / segmented domain indexed by a `range[N]` table (e.g. variable KV lengths).
    Segmented {
        outer: Vec<DimExpr>,
        ranges_param: ParameterId,
        inner_bound: DimExpr,
    },
    /// Chained segments (`chain(visible[row], fresh[row]).enumerate()` in `attention.seismic`).
    Chained {
        segments: Vec<ViewDomain>,
    },
}

/// Hierarchical CuTe-style tractable layout `(shape, stride)` over `ExprArena` `NatExpr`s.
/// Composes directly into `seismic_operand::{AffineOuterMap, LinearLayoutF2}` without reverse-engineering.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TractableLayout {
    pub modes: Vec<LayoutMode>,
    pub is_canonical_contiguous: bool,
    pub min_origin_align_bytes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LayoutMode {
    /// Leaf mode `(extent, element_stride)`.
    Leaf {
        extent: DimExpr,
        stride: DimExpr,
    },
    /// Nested tuple mode for hierarchical tiling / swizzled planes.
    Tuple(Vec<LayoutMode>),
}

/// Logical element carried by a `View`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ViewElem {
    Scalar(DType),
    Refined(RefinedIndexTy),
    /// Single-buffer packed/quantized representation (e.g. `gguf_q4_k`, `nvfp4`, `rows32`).
    Packed(RepresentationId),
    /// Multi-plane SoA quantized view (e.g. `AffineK8` / `AffineV4` codes + coeffs in separate slabs).
    MultiPlane(MultiPlaneQuant),
}

/// Multi-plane Structure-of-Arrays quantized representation descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MultiPlaneQuant {
    pub name: String,
    pub decoded_dtype: DType,
    pub planes: Vec<QuantPlaneDesc>,
    /// True when contraction can factor scale/bias across the block before decoding (`AffineK8`/`V4`).
    pub factored_accum: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QuantPlaneDesc {
    pub role: QuantPlaneRole,
    pub repr: RepresentationId,
    /// Logical elements along the quantized axis covered by one unit of this plane.
    pub elems_per_unit: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantPlaneRole {
    CodeLow,
    CodeHigh,
    Scale,
    Bias,
}

/// Physical write-atomicity footprint of a `View`.
/// `seismic-lang`'s disjointness checker proves parallel writes do not collide
/// at EITHER data-word OR scale-block granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WriteGranularity {
    /// Logical elements sharing one physical data word (e.g. `1` for f32, `2` for 4-bit nibbles, `8` for packed u32).
    pub data_word_elems: u32,
    pub data_word_bytes: u32,
    /// Logical elements sharing one scale/bias granule (e.g. `Some(32)` for Q4_0 / AffineK8 / NVFP4).
    pub scale_block_elems: Option<u32>,
    pub scale_block_bytes: Option<u32>,
    /// Axis along which packets/scale blocks run (`None` for scalar/unpacked views).
    pub packed_axis: Option<usize>,
}

/// Storage backing for a memory-backed `View`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ViewBacking {
    Storage(StorageBacking),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StorageBacking {
    pub access: TensorAccess,
    /// Non-contiguous slab-addressed rows (`&slab` / `&slab(rows_param)`).
    pub slab: Option<SlabSpec>,
    /// Record-addressed port (`records (...)` for MoE bank/tier/conveyor tables).
    pub record_addressed: bool,
    /// For `ViewElem::MultiPlane`: extra backing parameter ordinals for auxiliary planes (scales/biases).
    pub aux_plane_params: Vec<ParameterId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlabSpec {
    pub rows_per_slab: Option<ParameterId>,
}

// ---------------------------------------------------------------------------
// 1.4 Unified Precision Floor & Discrete Tie/NaN Policies
// ---------------------------------------------------------------------------

/// Source-declared non-relaxable `exact` floors (`exact fn`, `exact` binding/block/output).
/// Kept strictly separate from caller `Spec.precision: PrecisionContract`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExactFloorSet {
    /// True when the entire entry is declared `exact fn`.
    pub whole_entry: bool,
    /// Specific output/state targets or lexical scopes marked `exact` in source.
    pub exact_targets: Vec<ObservableTarget>,
}

impl ExactFloorSet {
    /// A source floor follows the bytes and every consumer of a shared producer.
    /// Without an identified output, any affected output could require exactness.
    pub fn applies_to(
        &self,
        target: Option<&ObservableTarget>,
        provenance: &DeclaredProvenance,
    ) -> bool {
        self.whole_entry || (!self.exact_targets.is_empty() && target.is_none_or(|target| {
            provenance.aliased_targets(target).iter().any(|alias| {
                self.exact_targets.contains(alias)
                    || alias.enclosing_defaults().any(|scope| self.exact_targets.contains(&scope))
            })
        }))
    }

    /// Resolve the non-negotiable source floor together with the effective caller
    /// contract before considering arithmetic that changes rounding or order.
    pub fn requires_exact(
        &self,
        precision: &PrecisionContract,
        site_exact: bool,
        target: Option<&ObservableTarget>,
        provenance: &DeclaredProvenance,
    ) -> bool {
        site_exact || self.applies_to(target, provenance)
            || target.map_or_else(|| precision.has_any_exact_observable(),
                |target| precision.exact_for(target, provenance))
    }
}

/// Explicit tie-breaking and discrete-equivalence contract for non-continuous reductions
/// (`argmax`, `argmin`, `top_k`). Precision bounds (RMS) NEVER relax discrete tie laws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TieBreakLaw {
    /// Deterministic lowest logical index wins ties.
    LowestIndex,
    /// Deterministic highest logical index wins ties.
    HighestIndex,
    /// Caller explicitly permits any tying index (requires `precision != Exact` and no `exact` floor).
    AnyTyingIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NanPolicy {
    /// IEEE-754 / NaN-propagating (NaN wins or poisons reduction).
    Propagate,
    /// NaN elements are ignored (treated as identity); empty/all-NaN returns identity.
    Ignore,
}

// ---------------------------------------------------------------------------
// 1.5 Multi-Lane Linear Async Protocol (`RingType` & `LeaseState`)
// ---------------------------------------------------------------------------

/// Shared multi-lane async ring handle (`&Ring<PayloadBundle>`).
/// Keyed by `(physical_record, epoch)` so independent lanes never serialize on `&mut Channel`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RingType {
    pub lanes: DimExpr,
    pub record_count: DimExpr,
    /// Bundle of separately bound region slices/permissions projected on `Ready` / `Stream`
    /// (e.g., `landing` + `conveyor` in `routed_round`).
    pub payload_bundle: Vec<RingPayloadSlice>,
    /// Single versioned wire/memory ABI shared with `seismic-codegen` and `seismic-runtime`.
    pub abi: ChannelAbi,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RingPayloadSlice {
    pub name: String,
    pub view: ViewType,
    pub access: TensorAccess,
}

/// Linear typestate of a physical slot reuse token (`Lease<R, State>`).
/// Strictly linear in `seismic-lang`: must be retired or drained (or returned across a
/// kernel launch boundary) before the physical record can be reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LeaseState {
    /// Producer signalled; transfer/DMA is in flight. Can cross kernel launch boundaries.
    InFlight,
    /// Incremental streaming active (`for item in ring.stream(ticket)`): yields per-item
    /// ready views while remaining items stay in flight.
    Streaming,
    /// Whole record is ready; projects shareable read borrows of `RingType::payload_bundle`
    /// exclusively inside the `Ready` SSA arm.
    Ready,
    /// Watchdog timeout or cancellation observed; must be consumed by `RingDrain` on this
    /// single `(record, epoch)` lease before physical slot reuse.
    Draining,
    /// Terminal consumed state after `retire` or `drain_and_retire`.
    Retired,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LeaseType {
    /// The `&Ring` parameter this lease belongs to.
    pub ring_param: ParameterId,
    pub state: LeaseState,
    /// True for `Option<Lease<R, State>>` (e.g. conditional awaits in `routed_output_sited`).
    pub optional: bool,
}

// ---------------------------------------------------------------------------
// 1.5b Multi-GPU Identity, Collectives & Memory Visibility Scopes
// ---------------------------------------------------------------------------

/// Typed physical device identifier within a node or heterogeneous multi-GPU fleet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DeviceId(pub u32);

/// Typed rank identifier (`0..world_size`) within a multi-GPU collective communicator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RankId(pub u32);

/// First-class multi-GPU / multi-rank collective communication operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollectiveOp {
    /// Elementwise reduction across all ranks, writing the reduced result to every rank.
    AllReduce(ReduceOp),
    /// Gather equal-sized shards from all ranks into the concatenated destination on every rank.
    AllGather,
    /// Elementwise reduction across all ranks, scattering disjoint shards to each rank.
    ReduceScatter(ReduceOp),
    /// Point-to-point send/receive with a specific `peer_rank`.
    SendRecv,
}

impl CollectiveOp {
    /// Returns the reduction operator for reducing collectives (`AllReduce`, `ReduceScatter`).
    #[inline]
    pub const fn reduce_op(self) -> Option<ReduceOp> {
        match self {
            Self::AllReduce(op) | Self::ReduceScatter(op) => Some(op),
            Self::AllGather | Self::SendRecv => None,
        }
    }

    /// True when the collective requires an explicit `peer_rank` operand.
    #[inline]
    pub const fn requires_peer_rank(self) -> bool {
        matches!(self, Self::SendRecv)
    }
}

/// Memory visibility & synchronization scope for fences, rings, and collectives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MemoryScope {
    /// Workgroup / CTA / threadgroup scope.
    Cta,
    /// Single device scope.
    Device,
    /// Multi-GPU peer mesh / communicator scope (`P >= 2`).
    MultiGpu,
    /// Whole system scope (host CPU + all devices, e.g. `coherent(system)`).
    System,
}

// ---------------------------------------------------------------------------
// 1.6 `LogicalKernelEntry` & `CallSchema`
// ---------------------------------------------------------------------------

/// The source value tree projects onto the declaration's depth-first leaf
/// array. Absent optional inputs retain their leaf so subsequent IDs are stable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueTreeShape {
    Unit,
    Leaf(usize),
    Tuple(Vec<ValueTreeShape>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParameterGroup {
    pub name: String,
    pub tree: ValueTreeShape,
}

/// The same logical result before and after resolving the element type.
/// A lease is a protocol effect and never occupies a scalar result buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResultKind<R = RepresentationId> {
    Scalar(DType),
    Index { bound: NatExpr },
    OptIndex { bound: NatExpr },
    Range { bound: NatExpr },
    Tensor { representation: R, axes: Vec<NatExpr> },
    RefinedTensor { element: RefinedIndexTy, axes: Vec<NatExpr> },
    Lease { state: LeaseState, optional: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultLeaf<R = RepresentationId> {
    pub path: Vec<u32>,
    pub kind: ResultKind<R>,
    pub value: SemanticValueId,
}

pub type CheckedResultKind = ResultKind<super::ast::TypeExpr>;
pub type CheckedResultSpec = ResultLeaf<super::ast::TypeExpr>;

/// Synthetic result names cannot collide with identifiers from source.
pub fn result_port_name(index: usize) -> String {
    format!("$result{index}")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parameter {
    pub id: ParameterId,
    /// Parameter position before tuple expansion.
    pub source_ordinal: u32,
    /// Tuple components traversed within the source parameter.
    pub tuple_path: Vec<u32>,
    /// Canonical leaf name, for example `pair.1.0`.
    pub name: String,
    pub kind: ParameterKind,
    pub value: SemanticValueId,
    /// True when the source parameter is `Option<&View>` / `Option<&mut View>` / `Option<Lease>`.
    /// After monomorphization, absent optionals are dead-code-eliminated (`present == false`).
    pub optional: bool,
    pub present: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParameterKind {
    View(ViewType),
    Scalar { dtype: DType, symbol: SymbolId },
    Refined(RefinedIndexTy),
    Ring(RingType),
    Lease(LeaseType),
}

#[derive(Debug)]
pub struct CallSchema {
    #[allow(dead_code)]
    pub(crate) id: SchemaId,
    pub staged_params: Vec<StagedParam>,
    pub dimensions: Vec<Dimension>,
    pub parameter_groups: Vec<ParameterGroup>,
    pub parameters: Vec<Parameter>,
    pub result_tree: ValueTreeShape,
    pub results: Vec<ResultLeaf>,
    pub aliases: Vec<AliasRule>,
    /// Bind-time validation obligations emitted by `seismic-lang` and enforced by `seismic-runtime`.
    pub bind_obligations: Vec<BindObligation>,
}

impl CallSchema {
    #[allow(dead_code)]
    pub(crate) fn fresh_id() -> SchemaId {
        SchemaId::fresh()
    }

    #[allow(dead_code)]
    pub(crate) const fn id(&self) -> SchemaId {
        self.id
    }
}

/// Zero-semantic-effect proof/hint metadata (e.g. `witness packing_bound` in `dense.seismic`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WitnessMeta {
    pub name: String,
    pub kind: WitnessKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum WitnessKind {
    /// Upper bound on packed element count / working-set size.
    PackingBound { param: ParameterId, max_value: u64 },
    /// Guaranteed divisor on a symbolic dimension.
    Divisor { dim: String, divisor: u64 },
}

/// Monomorphized entry handed from `seismic-lang` to `seismic-loop-ir` and `seismic-build`.
#[derive(Debug)]
pub struct LogicalKernelEntry {
    pub identity: StableEntryId,
    pub content: EntryContent,
    pub module: ModuleHash,
    pub bindings: StagedBindings,
    pub schema: Arc<CallSchema>,
    pub domain: EntryDomain,
    /// Caller/compile-time precision request (from `Spec.precision`).
    pub precision: PrecisionContract,
    /// Non-relaxable source `exact` floors (strictly separate from caller `precision`).
    pub exact_floors: ExactFloorSet,
    pub provenance: DeclaredProvenance,
    pub witnesses: Vec<WitnessMeta>,
    pub arena: Arc<ExprArena>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_bits_canonicalizes_nan_and_is_total_ord() {
        let a = F32Bits::from_f32(f32::NAN);
        let b = F32Bits::from_f32(f32::from_bits(0x7FFF_FFFF));
        assert_eq!(a, b);
        assert_eq!(a.0, F32Bits::CANONICAL_QNAN_BITS);

        let neg_zero = F32Bits::from_f32(-0.0);
        let pos_zero = F32Bits::from_f32(0.0);
        assert_ne!(neg_zero, pos_zero);
        assert_eq!(F32Bits::from_f32(16.75).to_f32(), 16.75);
    }

    #[test]
    fn staged_bindings_digest_is_deterministic_and_sensitive() {
        let mut a = StagedBindings::default();
        a.consts.insert("TOP_K".into(), ConstValue::U32(8));
        a.consts.insert("LIMIT".into(), ConstValue::from_f32(7.0));
        a.optional_ports.insert("bias".into(), true);

        let mut b = StagedBindings::default();
        b.optional_ports.insert("bias".into(), true);
        b.consts.insert("LIMIT".into(), ConstValue::from_f32(7.0));
        b.consts.insert("TOP_K".into(), ConstValue::U32(8));

        assert_eq!(a.stable_digest(), b.stable_digest());

        b.optional_ports.insert("bias".into(), false);
        assert_ne!(a.stable_digest(), b.stable_digest());
    }
}

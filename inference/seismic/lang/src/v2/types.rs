//! Seismic v2 Contract 1 types: staged generics, refined index/niche types,
//! tractable CuTe layouts, physical write granularity, multi-lane linear async
//! rings/leases, unified precision floors, and `LogicalEntryV2`.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::checked::ElementUses;
use crate::entry::{AliasRule, Dimension, EntryDomain, ResultLeaf, SemanticProgram, TensorAccess};
use crate::expr::{ExprArena, NatExpr, SymbolId};
use crate::ids::{
    DimensionId, EntryContent, ModuleHash, ParameterId, RepresentationId, SchemaId,
    SemanticValueId, StableEntryId,
};
pub use crate::intrinsics::ReduceOp;
use crate::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use crate::types::DType;

use super::channel::ChannelAbiV2;
use super::contract::BindObligation;

// ---------------------------------------------------------------------------
// 1.1 Staged Generics (`<dim, const, repr>`) & Bindings
// ---------------------------------------------------------------------------

/// Canonical IEEE-754 `f32` bit wrapper providing total `Eq`, `Ord`, and `Hash`
/// for `const` staged parameters and `EntryV2::Spec`.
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

/// Compile/prepare-time staged parameter declared on a v2 entry `<...>`.
/// Replaces v1's separate `dimensions`, `element_parameters`, and 0-byte `form` tensors.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    /// Reuses existing checker use-set admission (`seismic_lang::checked::ElementUses`).
    Uses(ElementUses),
    /// Must have a registered exact conversion to/from another named `repr` parameter.
    ConvertibleTo { target_param: String },
    /// Pinned to one concrete representation.
    Exact(RepresentationId),
}

/// Complete prepare-time binding set replacing v1 `ElementBindings`.
/// Directly hashed into `seismic_runtime::compile_cache::FourLayerCacheKey`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StagedBindings {
    pub consts: BTreeMap<String, ConstValue>,
    pub reprs: BTreeMap<String, RepresentationId>,
    /// Presence flags for `Option<&View>` / `Option<&mut View>` / `Option<Lease>` ports,
    /// enabling dead-code elimination at monomorphization (kills `empty_f32` dummies).
    pub optional_ports: BTreeMap<String, bool>,
}

impl StagedBindings {
    /// Deterministic SHA-256 digest for `FourLayerCacheKey::repr_signature_digest` + `statics_digest`.
    pub fn stable_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"seismic.v2.staged_bindings.v1");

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

        hasher.finalize().into()
    }
}

// ---------------------------------------------------------------------------
// 1.2 Refined Index Types & Niche-Packed Enums
// ---------------------------------------------------------------------------

/// Exact symbolic dimension bound expression inside the entry's `ExprArena`.
pub type DimExpr = NatExpr;

/// Refined index, range, optional-index, and multi-way niche-packed enum types.
/// Bounds are discharged ONCE at the bind boundary (host) or by construction (GPU producer),
/// so GPU kernels execute with zero runtime OOB checks.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NicheEnumTy {
    pub name: String,
    pub storage: DType,
    pub variants: Vec<NicheVariant>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NicheVariant {
    pub name: String,
    pub payload: NichePayload,
    /// Disjoint encoding offset in `storage` bit space:
    /// - `Unit`: encoded value == `base_code`
    /// - `BoundedIndex { bound }`: encoded value in `base_code .. base_code + bound`
    pub base_code: NicheOffset,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NichePayload {
    Unit,
    BoundedIndex { bound: DimExpr },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NicheOffset {
    /// Fixed constant sentinel or base (e.g. `0`, `1`, `u32::MAX as u64`, `(-1i32) as u32 as u64`).
    Const(u64),
    /// Symbolic offset derived from preceding variant bounds.
    Expr(DimExpr),
}

// ---------------------------------------------------------------------------
// 1.3 `ViewType`, Tractable CuTe Layout, Physical Write Granularity & `LazyTable`
// ---------------------------------------------------------------------------

/// Complete semantic + physical type of a v2 `View<D, T>` or `LazyTable<D, T>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ViewType {
    pub domain: ViewDomain,
    /// Tractable CuTe-style `(shape, stride)` layout tree (always `None` for `LazyTable`).
    pub layout: Option<TractableLayout>,
    pub elem: ViewElem,
    /// Physical data-word and scale-block write granularity for ownership/disjointness
    /// and `seismic-operand` vectorization.
    pub granularity: WriteGranularity,
    /// Distinguishes storage-backed memory views from pure computed `LazyTable`s by construction.
    pub backing: ViewBacking,
}

/// Iteration / coordinate domain of a `View`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TractableLayout {
    pub modes: Vec<LayoutMode>,
    pub is_canonical_contiguous: bool,
    pub min_origin_align_bytes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

/// Fundamental distinction between memory-backed `View`s and computed `LazyTable`s.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ViewBacking {
    Storage(StorageBacking),
    LazyTable(LazyTableDesc),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StorageBacking {
    pub access: TensorAccess,
    /// Non-contiguous slab-addressed rows (`&slab` / `&slab(rows_param)`).
    pub slab: Option<SlabSpec>,
    /// Record-addressed port (`records (...)` for MoE bank/tier/conveyor tables).
    pub record_addressed: bool,
    /// For `ViewElem::MultiPlane`: extra backing parameter ordinals for auxiliary planes (scales/biases).
    pub aux_plane_params: Vec<ParameterId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlabSpec {
    pub rows_per_slab: Option<ParameterId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LazyTableDesc {
    /// Unique ID of the pure coordinate-to-value table definition in the module.
    pub table_id: u32,
    pub name: String,
    pub kind: LazyTableKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LazyTableKind {
    /// Pure closed-form formula of coordinates (e.g. RoPE cos/sin, ALiBi slopes, causal mask).
    PureFormula,
    /// Compile-time constant lookup table (e.g. IQ4_NL / NF4 16-entry decode grid).
    StaticLut,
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
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RingType {
    pub record_count: DimExpr,
    /// Bundle of separately bound region slices/permissions projected on `Ready` / `Stream`
    /// (e.g., `landing` + `conveyor` in `routed_round`).
    pub payload_bundle: Vec<RingPayloadSlice>,
    /// Single versioned wire/memory ABI shared with `seismic-codegen` and `seismic-runtime`.
    pub abi: ChannelAbiV2,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
// 1.6 `LogicalEntryV2` & `CallSchemaV2`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterV2 {
    pub id: ParameterId,
    pub name: String,
    pub kind: ParameterKindV2,
    pub value: SemanticValueId,
    /// True when the source parameter is `Option<&View>` / `Option<&mut View>` / `Option<Lease>`.
    /// After monomorphization, absent optionals are dead-code-eliminated (`present == false`).
    pub optional: bool,
    pub present: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParameterKindV2 {
    View(ViewType),
    Scalar { dtype: DType, symbol: SymbolId },
    Refined(RefinedIndexTy),
    Ring(RingType),
    Lease(LeaseType),
}

#[derive(Debug)]
pub struct CallSchemaV2 {
    #[allow(dead_code)]
    pub(crate) id: SchemaId,
    pub staged_params: Vec<StagedParam>,
    pub dimensions: Vec<Dimension>,
    pub parameters: Vec<ParameterV2>,
    pub results: Vec<ResultLeaf>,
    pub aliases: Vec<AliasRule>,
    /// Bind-time validation obligations emitted by `seismic-lang` and enforced by `seismic-runtime`.
    pub bind_obligations: Vec<BindObligation>,
}

impl CallSchemaV2 {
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
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WitnessMeta {
    pub name: String,
    pub kind: WitnessKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WitnessKind {
    /// Upper bound on packed element count / working-set size.
    PackingBound { param: ParameterId, max_value: u64 },
    /// Guaranteed divisor on a symbolic dimension.
    Divisor { dim: String, divisor: u64 },
}

/// Monomorphized v2 entry handed from `seismic-lang` to `seismic-loop-ir` and `seismic-build`.
#[derive(Debug)]
pub struct LogicalEntryV2 {
    pub identity: StableEntryId,
    pub content: EntryContent,
    pub module: ModuleHash,
    pub bindings: StagedBindings,
    pub schema: Arc<CallSchemaV2>,
    pub domain: EntryDomain,
    /// Caller/compile-time precision request (from `Spec.precision`).
    pub precision: PrecisionContract,
    /// Non-relaxable source `exact` floors (strictly separate from caller `precision`).
    pub exact_floors: ExactFloorSet,
    pub provenance: DeclaredProvenance,
    pub witnesses: Vec<WitnessMeta>,
    pub arena: Arc<ExprArena>,
    /// Opaque checked semantic body lifted by `seismic_loop_ir::v2::lift::lift_entry_v2`.
    pub body: SemanticProgram,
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

//! Seismic Computation IR (`seismic_loop_ir::compute`) — Contract 2.
//!
//! Zero hardware or backend dependencies by construction (depends only on
//! `seismic-lang` and `serde`). Eliminates downstream AST matchers by making
//! contractions, certified reductions, scans, publications, and multi-lane
//! linear async ring operations first-class IR statements.

pub mod access;
pub mod hoist_par_for;
pub mod interp;
pub mod lift;
pub mod lift_ast;
mod observables;
mod origin;
mod prune;
mod symbolic;
pub mod to_loop_ir;
pub use origin::{
    EntryInstanceId, LoweredOriginTable, LoweredStmtOrigin, OriginEffect, OriginRole, SourceOrigin,
};
pub mod verify;

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::registry::QuantizedComponent;
use seismic_lang::types::DType;
use seismic_lang::program::{
    ChannelAbi, ExactFloorSet, NanPolicy, RingPayloadSlice, TieBreakLaw, TractableLayout,
    ViewType, WriteGranularity,
};

use crate::{
    AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, RepackOp, StmtId,
    SymExpr, TensorId, TensorRole, UseEdge, ValId, WorkDomainId, WorkDomainRecord,
};

pub use seismic_lang::program::contract::PrunePrecisionProfile;

/// A leading tensor followed by its bound outer indices. All operands
/// participate in normal region remapping and read dependency analysis.
#[derive(Clone, Copy)]
struct MatrixSeed<'a> {
    tensor: TensorId,
    prefix: &'a [RegionValue],
}

impl<'a> MatrixSeed<'a> {
    fn from_operands(values: &'a [RegionValue]) -> Option<Self> {
        let [RegionValue::Tensor(tensor), prefix @ ..] = values else {
            return None;
        };
        Some(Self { tensor: *tensor, prefix })
    }

    fn indices(self) -> impl Iterator<Item = &'a PureExpr> {
        self.prefix.iter().map(|arg| match arg {
            RegionValue::Scalar(expr, _) => expr,
            _ => panic!("matrix seed indices must be scalars"),
        })
    }
}
pub use seismic_lang::program::{CollectiveOp, DeviceId, MemoryScope, RankId, ReduceOp};

/// Negative infinity denotes the identity contribution. NaN is an
/// active score under propagation and must reach the merge arithmetic.
fn softmax_score_active(score: PureExpr, nan: NanPolicy) -> PureExpr {
    use seismic_lang::reference_math::ReferenceScalar;
    PureExpr::Binary {
        op: match nan {
            NanPolicy::Ignore => crate::PureBinaryOp::Gt,
            NanPolicy::Propagate => crate::PureBinaryOp::Ne,
        },
        lhs: Box::new(score),
        rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(f32::NEG_INFINITY.to_bits()))),
        dtype: DType::Bool,
    }
}

/// Closed typed pruning rule instantiated with `seismic_loop_ir::ValId` operands.
pub type PruneRule = seismic_lang::program::contract::PruneRule<ValId>;

// ---------------------------------------------------------------------------
// 2.1 First-Class `Statement` Variants & `ComputationBlock`
// ---------------------------------------------------------------------------

/// Structured block with explicit work domain and lexical control-scope token.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputationBlock {
    pub scope: ControlScopeId,
    pub domain: WorkDomainId,
    pub params: Vec<RegionParam>,
    pub stmts: Vec<(StmtId, Statement)>,
    pub yields: Vec<RegionValue>,
    pub local_scratches: Vec<TensorId>,
}

/// Iteration space for `ParFor`, `SeqFor`, `Reduce`, `ReduceByIndex`, and `Scan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum IterationDomain {
    /// Counted interval `start..end` by `step`.
    Range {
        axis: AxisId,
        start: SymExpr,
        end: SymExpr,
        step: SymExpr,
    },
    /// Segmented / ragged range loaded from a certified `range[N]` tensor (`start..end`).
    RaggedRange {
        axis: AxisId,
        start: PureExpr,
        end: PureExpr,
    },
    /// Dynamic list of `span_count` certified `Range<N>` spans (e.g. `visible[row, 0..R]` in `attention_k8v4`).
    SpanList {
        axis: AxisId,
        ranges_tensor: TensorId,
        outer_indices: Vec<PureExpr>,
        span_count: SymExpr,
    },
    /// Chained segments (`chain(visible[row, ..], fresh[row]).enumerate()`), keeping:
    /// - `ordinal_axis`: monotonic logical ordinal across all spans (used for block-sparse bitmap)
    /// - `elem_axis`: physical token index within the active segment
    /// - `source_tag_val`: unsigned segment ordinal (`0 = visible`, `1 = fresh`, ...)
    Chained {
        ordinal_axis: AxisId,
        elem_axis: AxisId,
        source_tag_val: ValId,
        segments: Vec<IterationDomain>,
    },
}

impl IterationDomain {
    // Chain tags select the source segment independently of its element index.
    // The interpreter and generated control flow must compare the same type.
    const SOURCE_TAG_DTYPE: DType = DType::U32;

    fn source_tag(index: usize) -> seismic_lang::reference_math::ReferenceScalar {
        let ordinal = u32::try_from(index).expect("chain source index exceeds u32");
        seismic_lang::reference_math::ReferenceScalar::from_bits(
            Self::SOURCE_TAG_DTYPE, u64::from(ordinal),
        )
    }
}

/// Output binding of `Statement::Reduce`: supports BOTH scalar accumulators (e.g. `m`, `l`, `ok`, `bad`)
/// AND vector/tensor accumulators (e.g. `acc: View<W, f32>` in `attention_k8v4`, `top: View<K, ...>`).
#[derive(Clone, Debug, PartialEq)]
pub enum ReduceOutput {
    Scalar { dst: ValId, dtype: DType },
    Tensor { dst: TensorId, view: ViewType },
}

/// Ready SSA arm for `RingAwait` / `RingStream`: `ready_views` are lexically scoped
/// EXCLUSIVELY inside `body` and cannot be referenced on `TimedOut` or `Cancelled` paths.
#[derive(Clone, Debug, PartialEq)]
pub struct RingReadyArm {
    pub lease_out: LeaseValId,
    pub ready_views: Vec<TensorId>,
    pub body: ComputationBlock,
}

/// Timeout / cancellation SSA arm for `RingAwait` / `RingStream`: receives a `Draining`
/// lease token with ZERO payload view bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct RingDrainingArm {
    pub lease_out: LeaseValId,
    pub body: ComputationBlock,
}

/// Logical handle to a linear ring lease inside `Computation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LeaseValId(pub u32);

/// Logical handle to a `&Ring` parameter inside `Computation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RingId(pub u32);

/// Scope of a `Statement::Publish` producer-consumer dependency.
/// Declares a read-after-write semantic boundary WITHOUT prescribing launch splits or barriers;
/// `seismic-schedule` chooses whether to fuse in SMEM/registers or split launches from physics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PublishScope {
    /// Visibility required within the current entry's downstream consumers.
    BatchLocal,
    /// Visibility required across subsequent host/device steps (e.g. KV-cache append -> read).
    CrossStep,
}

/// Memory side-effect classification for `Statement` CSE / LICM legality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryEffect {
    Pure,
    /// Fresh acquire memory observation (e.g. `Statement::RingPeek`): NEVER CSE'd or loop-invariant hoisted.
    AcquireRead,
    ReleaseWrite,
    AcqRel,
}

/// First-class Seismic IR statement.
/// Exposes the algebra and effects of each operation to scheduling.
#[derive(Clone, Debug, PartialEq)]
pub enum Statement {
    // --- Core pure, memory, and structured control statements ---
    Let {
        dst: ValId,
        dtype: DType,
        expr: PureExpr,
    },
    DivRem {
        dst: ValId,
        is_rem: bool,
        lhs: PureExpr,
        rhs: PureExpr,
        dtype: DType,
    },
    Load {
        scope: ControlScopeId,
        dst: ValId,
        tensor: TensorId,
        indices: Vec<PureExpr>,
        dtype: DType,
        component: Option<QuantizedComponent>,
    },
    Store {
        scope: ControlScopeId,
        tensor: TensorId,
        indices: Vec<PureExpr>,
        value: PureExpr,
    },
    Repack {
        scope: ControlScopeId,
        op: RepackOp,
        src: TensorId,
        dst: TensorId,
        src_batch_indices: Vec<PureExpr>,
        src_byte_offset: Option<PureExpr>,
        dst_batch_indices: Vec<PureExpr>,
        row_unit: Option<PureExpr>,
        k_unit: PureExpr,
    },
    If {
        cond: PureExpr,
        then_block: ComputationBlock,
        else_block: ComputationBlock,
        joins: Vec<(RegionParam, RegionValue, RegionValue)>,
    },
    While {
        domain: WorkDomainId,
        cond_block: ComputationBlock,
        cond: PureExpr,
        carries: Vec<(ValId, DType, PureExpr, PureExpr)>,
        body: ComputationBlock,
    },
    Check {
        cond: PureExpr,
        code: crate::CheckReason,
    },
    Return {
        value: RegionValue,
    },

    // --- First-class parallel, algebraic, and dataflow statements ---

    /// Disjoint parallel map over `axes` (outermost to innermost).
    /// Disjointness at physical data+scale granularity is already proven by `seismic-lang`.
    ParFor {
        domain: WorkDomainId,
        axes: Vec<IterationDomain>,
        body: ComputationBlock,
    },

    /// Ordered sequential loop (`for row in 0..M { ... }`), required for non-unique indirect
    /// writes with last-writer-wins semantics (e.g. `pool_rows` window append) and exact serial walks.
    SeqFor {
        domain: WorkDomainId,
        axes: Vec<IterationDomain>,
        body: ComputationBlock,
    },

    /// First-class scatter-reduction by indirect index (`reduce_by_index(sum) for ... { ... 1u32 into flags[e]; }`).
    /// Lowers to atomics (or plain stores when `index_certified_unique` is true).
    ReduceByIndex {
        domain: WorkDomainId,
        iter_domain: IterationDomain,
        op: ScatterMonoidOp,
        dst: TensorId,
        dtype: DType,
        index_certified_unique: bool,
        /// Body computing optional guard, destination index, and contribution value.
        body: ComputationBlock,
    },

    /// First-class tensor contraction (NEVER collapsed into scalar `Reduce`).
    /// Drives weight packing, hoisted `PreQuantizeActI8`, MMA/NAX/CoopMat tiling,
    /// and absorbed epilogues directly in `seismic-schedule`.
    Contract(ContractSpec),

    /// First-class certified reduction over `iter_domain`.
    /// Drives FlashAttention-2 Q/KV tiling, Split-KV, and `codegen/src/lower/reduce.rs`.
    Reduce {
        domain: WorkDomainId,
        iter_domain: IterationDomain,
        law: CertifiedLaw,
        /// Optional pre-prune candidate setup executed unconditionally BEFORE `prune`
        /// (e.g. loading `value` and evaluating `bad: Or` before skipping Gumbel RNG).
        pre_prune_body: Option<ComputationBlock>,
        /// Optional closed-enum monotone pruning certificate (e.g. Gumbel `+16.75f` on `ProductMonoid`).
        prune: Option<PruneCert>,
        /// Computes the per-element contribution(s) to feed into `law`.
        element_body: ComputationBlock,
        /// Output scalar or vector/tensor bindings receiving the finalized reduced value(s).
        outputs: Vec<ReduceOutput>,
        /// Source `exact` floor (strictly separate from caller `Spec.precision`).
        exact_floor: bool,
        /// Observable target for caller `PrecisionContract` lookup.
        precision_target: Option<ObservableTarget>,
    },

    /// First-class ordered recurrence / prefix scan.
    /// Preserves ordered intervals, segment resets, intermediate tape writes, and checkpoints
    /// so `seismic-schedule` chooses serial execution vs chunked parallel factorization without conflating effects.
    Scan {
        domain: WorkDomainId,
        iter_domain: IterationDomain,
        law: RecurrenceLaw,
        /// Optional per-step boolean expression resetting state to initial identity (packed batches).
        segment_reset: Option<PureExpr>,
        /// Initial recurrent state values/tensors entering the scan.
        state_in: Vec<RegionValue>,
        /// Final recurrent state outputs exiting the scan.
        state_out: Vec<RegionParam>,
        /// Intermediate per-step tape outputs written during the scan.
        tape_outputs: Vec<TapeOutputDesc>,
        /// Periodic or boundary state checkpoint publications.
        checkpoints: Vec<CheckpointDesc>,
        /// Source `exact` floor (false for WY-chunkable `f32` prefix; true forbids WY reassociation).
        exact_floor: bool,
        /// Observable target for caller `PrecisionContract` lookup.
        state_precision_target: Option<ObservableTarget>,
    },

    /// Declares a read-after-write publication boundary on `tensors` without prescribing
    /// launch splits or barriers (e.g. `attention_prefill_k8v4` append -> read, `pool_rows`).
    Publish {
        scope: ControlScopeId,
        tensors: Vec<TensorId>,
        publish_scope: PublishScope,
    },

    /// First-class multi-GPU / multi-rank collective communication operation.
    /// Scheduled via `LinkCurve` in `seismic-schedule::planning::collective` and governed by
    /// `PrecisionContract` + `exact_floor` (never hardcoded `decode`/`prefill` or `128 KiB`).
    Collective {
        scope: ControlScopeId,
        op: CollectiveOp,
        src: TensorId,
        dst: TensorId,
        /// Number of logical elements per rank transferred or reduced.
        elem_count: SymExpr,
        /// Element data type.
        dtype: DType,
        /// Participating rank set (empty means full communicator world `0..world_size`).
        ranks: Vec<RankId>,
        /// Peer rank for `CollectiveOp::SendRecv` (`None` for group collectives).
        peer_rank: Option<PureExpr>,
        /// Memory visibility scope for synchronization and coherence.
        memory_scope: MemoryScope,
        /// Source `exact` floor (forbids non-deterministic cross-rank reduction tree reordering).
        exact_floor: bool,
        /// Observable target for caller `PrecisionContract` lookup.
        precision_target: Option<ObservableTarget>,
    },

    // --- First-class multi-lane linear async Ring protocol statements ---

    /// Signal producer completion / initiate async transfer on `(ring, record, lane, epoch)`.
    /// Produces a linear `InFlight` lease token.
    RingSignal {
        scope: ControlScopeId,
        ring: RingId,
        record: PureExpr,
        lane: PureExpr,
        epoch: PureExpr,
        payload_tensors: Vec<TensorId>,
        lease_out: LeaseValId,
    },

    /// Exhaustive await on `(ring, lease_in)`.
    /// `ready_arm.ready_views` are scoped EXCLUSIVELY inside `ready_arm.body` (never accessible
    /// on `TimedOut` or `Cancelled`, which receive a `Draining` lease with zero payload views).
    RingAwait {
        scope: ControlScopeId,
        ring: RingId,
        lease_in: LeaseValId,
        timeout_cycles: Option<PureExpr>,
        ready_arm: RingReadyArm,
        timed_out_arm: RingDrainingArm,
        cancelled_arm: RingDrainingArm,
        joins: Vec<(RegionParam, RegionValue, RegionValue, RegionValue)>,
    },

    /// Incremental streaming over `(ring, lease_in)` (`for item in ring.stream(ticket)`):
    /// yields per-item ready views inside `item_body` while remaining items stay in flight,
    /// then exhaustively branches into `ready_arm` / `timed_out_arm` / `cancelled_arm`.
    RingStream {
        domain: WorkDomainId,
        scope: ControlScopeId,
        ring: RingId,
        lease_in: LeaseValId,
        item_axis: AxisId,
        item_count: SymExpr,
        /// Per-item ready view(s) projected exclusively inside `item_body`.
        item_views: Vec<TensorId>,
        item_body: ComputationBlock,
        ready_arm: RingReadyArm,
        timed_out_arm: RingDrainingArm,
        cancelled_arm: RingDrainingArm,
        joins: Vec<(RegionParam, RegionValue, RegionValue, RegionValue)>,
    },

    /// Nonblocking status observation on `(ring, record, lane, epoch)`.
    /// Grants ZERO payload read/write rights; returns `PeekStatus` (`Pending | Answered { staged, followed } | Failed`).
    /// **Memory effect:** `side_effect = MemoryEffect::AcquireRead` — always a fresh acquire memory
    /// observation; NEVER CSE'd or loop-invariant hoisted by any IR or schedule pass.
    RingPeek {
        scope: ControlScopeId,
        ring: RingId,
        record: PureExpr,
        lane: PureExpr,
        epoch: PureExpr,
        status_out: ValId,
    },

    /// Linearly retire a `Ready` lease on `(ring, record, epoch)`, releasing the physical record for reuse.
    RingRetire {
        scope: ControlScopeId,
        ring: RingId,
        lease_in: LeaseValId,
    },

    /// Linearly drain and retire ONE `(record, epoch)` `Lease<P, Draining>` (NEVER the entire ring).
    RingDrain {
        scope: ControlScopeId,
        ring: RingId,
        lease_in: LeaseValId,
    },
}

impl Statement {
    /// Authoritative side-effect classification for CSE / LICM legality.
    /// `Statement::RingPeek` always returns `MemoryEffect::AcquireRead`.
    pub fn side_effect(&self) -> MemoryEffect {
        match self {
            Self::Let { .. } | Self::DivRem { .. } => MemoryEffect::Pure,
            Self::Load { .. } | Self::RingPeek { .. } => MemoryEffect::AcquireRead,
            Self::Store { .. }
            | Self::Repack { .. }
            | Self::Publish { .. }
            | Self::RingSignal { .. }
            | Self::RingRetire { .. }
            | Self::RingDrain { .. } => MemoryEffect::ReleaseWrite,
            Self::If { .. }
            | Self::While { .. }
            | Self::Check { .. }
            | Self::Return { .. }
            | Self::ParFor { .. }
            | Self::SeqFor { .. }
            | Self::ReduceByIndex { .. }
            | Self::Contract(_)
            | Self::Reduce { .. }
            | Self::Scan { .. }
            | Self::Collective { .. }
            | Self::RingAwait { .. }
            | Self::RingStream { .. } => MemoryEffect::AcqRel,
        }
    }
}

// ---------------------------------------------------------------------------
// 2.2 `CertifiedLaw` & `PruneCert`
// ---------------------------------------------------------------------------

/// Closed library of certified algebraic reduction laws.
/// Directly maps to `seismic_schedule::PartialMergeSpec` and
/// `seismic_codegen::lower::reduce`, replacing `algebra.rs` and `cta_coop.rs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CertifiedLaw {
    Sum { dtype: DType },
    Prod { dtype: DType },
    Max { dtype: DType, nan: NanPolicy },
    Min { dtype: DType, nan: NanPolicy },
    BitAnd { dtype: DType },
    BitOr { dtype: DType },
    BitXor { dtype: DType },
    ArgMax {
        val_dtype: DType,
        idx_dtype: DType,
        tie: TieBreakLaw,
        nan: NanPolicy,
    },
    ArgMin {
        val_dtype: DType,
        idx_dtype: DType,
        tie: TieBreakLaw,
        nan: NanPolicy,
    },
    FirstMatch { idx_dtype: DType },
    /// Const-generic top-K reduction (replaces hardcoded 64-partition hacks in `draft_top_k`).
    TopK {
        k: u32,
        val_dtype: DType,
        idx_dtype: DType,
        tie: TieBreakLaw,
        nan: NanPolicy,
    },
    /// Exact zero-residual online softmax merge with explicit `valid: bool` empty-partition bit,
    /// optional attention sink (`softmax_sink(s)`), and explicit second contraction `P * V` /
    /// summary maps so FlashAttention-2 tiling never reverse-engineers `V` loads.
    OnlineSoftmaxMerge {
        pivot_dtype: DType,
        accum_dtype: DType,
        homomorphism: SoftmaxHomomorphism,
        /// Per-element value vector extents (e.g. `[W]`).
        value_extents: Vec<SymExpr>,
        /// Explicit `P * V` contraction operand & access map for tiled FlashAttention.
        pv_value_map: Option<PvContractDesc>,
        /// Summary maps `(m, l, valid)` emitted alongside the vector accumulator `acc`.
        summary_maps: Vec<SoftmaxSummaryKind>,
        /// Optional log-space sink term folded into the denominator (`attention.seismic`).
        sink: Option<PureExpr>,
        nan: NanPolicy,
    },
    /// Associative scatter-accumulation into `dst[indices]`.
    /// When `index_certified_unique` is true, lowers to plain non-atomic stores.
    ScatterReduce {
        op: ScatterMonoidOp,
        dst: TensorId,
        indices: Vec<PureExpr>,
        dtype: DType,
        index_certified_unique: bool,
    },
    /// Cartesian product of independent certified laws fused over one pass
    /// (e.g. `(bad: Or, best: ArgMaxTieLowest)` in `sample_rows`).
    ProductMonoid {
        components: Vec<CertifiedLaw>,
    },
}

/// The bound primary plane and its logical representation before vector
/// decoding. The physical primary view alone can be a dense word array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheSource {
    pub tensor: TensorId,
    pub repr: RepresentationId,
}

/// Explicit second-contraction (`P * V`) descriptor for tiled FlashAttention.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PvContractDesc {
    /// Physical history K and V, in tuple order, for a chained reduction.
    /// The value tensor below remains the decoded value used by the fold.
    #[serde(default)]
    pub history_kv: Option<[KvCacheSource; 2]>,
    pub value_tensor: TensorId,
    pub aux_planes: Vec<TensorId>,
    pub value_access_map: Vec<PureExpr>,
    pub head_dim: SymExpr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SoftmaxSummaryKind {
    MaxScore,
    SumExp,
    ValidBit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SoftmaxHomomorphism {
    Exp,
    Exp2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScatterMonoidOp {
    Add,
    Max,
    Min,
    BitOr,
    BitAnd,
    BitXor,
}

/// Closed typed pruning certificate for `Statement::Reduce` (never an arbitrary serializable
/// expression or string). Bound to a concrete numerical precision profile and proves
/// identity for every skipped component of a `ProductMonoid`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PruneCert {
    pub rule: PruneRule,
    pub profile: PrunePrecisionProfile,
    /// Product-monoid component indices evaluated unconditionally in `pre_prune_body`
    /// (e.g. `[0]` for `bad: Or` in `sample_rows` — never skipped).
    pub pre_prune_components: Vec<usize>,
    /// Product-monoid component indices proven to receive their monoid identity when pruned
    /// (e.g. `[1]` for `best: ArgMaxTieLowest` -> `None`).
    pub identity_pruned_components: Vec<usize>,
}

// ---------------------------------------------------------------------------
// 2.3 `RecurrenceLaw`, Tape & Checkpoint Descriptors
// ---------------------------------------------------------------------------

/// First-class linear/nonlinear sequence recurrence laws for `Statement::Scan`.
/// Maps directly to `seismic_schedule::physics::RecurrenceAlgebra` + `factorize::factorize_linear_recurrence`.
#[derive(Clone, Debug, PartialEq)]
pub enum RecurrenceLaw {
    /// Rank-1 affine matrix recurrence (scalar or per-key-channel diagonal decay + rank-1 update):
    /// `S_t = D_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`, `y_t = S_t q_t`.
    /// When `per_channel_decay` is `false`, `decay` is `[T]`; when `true`, `decay` is `[T, key_dim]`.
    Rank1Affine {
        key_dim: SymExpr,
        value_dim: SymExpr,
        state_dtype: DType,
        per_channel_decay: bool,
        q: TensorId,
        k: TensorId,
        v: TensorId,
        decay: TensorId,
        beta: TensorId,
    },
    /// Diagonal affine recurrence: `S_t = decay_t * S_{t-1} + input_proj_t * x_t`, `y_t = output_proj_t * S_t`.
    DiagonalAffine {
        state_dim: SymExpr,
        channel_dim: SymExpr,
        state_dtype: DType,
        decay: TensorId,
        input_proj: TensorId,
        output_proj: TensorId,
        input: TensorId,
    },
    /// General ordered recurrence that cannot be chunk-factorized; always lowered serially.
    OrderedStep {
        state_dtypes: Vec<DType>,
        step_body: ComputationBlock,
    },
}

/// Intermediate per-step output written during `Statement::Scan` (e.g. per-token output `y[t]`
/// or pre-update state tape). Kept distinct from final recurrent state so WY chunking
/// preserves exact tape semantics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TapeOutputDesc {
    pub tensor: TensorId,
    /// Step-indexed destination coordinates (must depend strictly on the scan axis).
    pub indices: Vec<PureExpr>,
    pub dtype: DType,
    pub precision_target: Option<ObservableTarget>,
}

/// Periodic or end-of-segment recurrent state checkpoint published during `Statement::Scan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointDesc {
    pub tensor: TensorId,
    /// Stride in scan steps between checkpoints (`None` = checkpoint at segment boundaries only).
    pub stride_steps: Option<SymExpr>,
    /// `ObservableTarget::Checkpoint(ordinal)`
    pub target: ObservableTarget,
}

// ---------------------------------------------------------------------------
// 2.4 `ContractSpec` (First-Class Contraction)
// ---------------------------------------------------------------------------

fn canonical_row_major_strides(extents: &[SymExpr]) -> Vec<SymExpr> {
    let mut strides = vec![SymExpr::Const(1); extents.len()];
    for i in (0..extents.len().saturating_sub(1)).rev() {
        strides[i] = SymExpr::Mul(
            Box::new(strides[i + 1].clone()),
            Box::new(extents[i + 1].clone()),
        )
        .simplify();
    }
    strides
}

/// First-class tensor contraction `(%out0, ...) = contract(sum_k A[map_a] * B[map_b])`.
/// Produces first-class SSA result(s) `outputs` INDEPENDENT of any optional `epilogue`,
/// so paired contractions (`g`, `u` in `dense_expand`) cleanly feed one shared GLU epilogue.
#[derive(Clone, Debug, PartialEq)]
pub struct ContractSpec {
    pub domain: WorkDomainId,
    /// Batch / head axes parallel across independent GEMMs.
    pub batch_axes: Vec<ContractAxis>,
    /// Output row axes (`M`).
    pub m_axes: Vec<ContractAxis>,
    /// Output column axes (`N`).
    pub n_axes: Vec<ContractAxis>,
    /// Contracting reduction axes (`K`).
    pub k_axes: Vec<ContractAxis>,
    pub lhs: ContractOperand,
    pub rhs: ContractOperand,
    /// Written accumulator dtype (from the binding's normal written type, e.g. `F32` or `I32`).
    pub accum_dtype: DType,
    /// First-class SSA result value(s) produced by this contraction (independent of `epilogue`).
    pub outputs: Vec<(ValId, DType)>,
    /// Optional absorbed epilogue + semantic cast/store boundary.
    pub epilogue: Option<ContractEpilogue>,
    /// Source `exact` floor (strictly separate from caller `Spec.precision`).
    pub exact_floor: bool,
    /// Output demand inferred by `resolve_observables`. Without a known consumer,
    /// admission must satisfy every bound and source floor.
    pub precision_target: Option<ObservableTarget>,
}

impl ContractSpec {
    /// Dense accumulator coordinates for an intermediate result. Every row,
    /// independent batch and column contributes one coordinate. Reduction
    /// axes never escape. The order is independent of operand layouts and
    /// the nesting order of the enclosing parallel loops.
    pub fn materialized_axes(&self) -> impl Iterator<Item = &ContractAxis> {
        self.m_axes.iter().chain(&self.batch_axes).chain(&self.n_axes)
    }

    /// Split-K partials are indexed only by row, group, column and
    /// partition. A broadcast parallel instance needs another coordinate.
    pub fn materializes_axis(&self, axis: AxisId) -> bool {
        self.materialized_axes().any(|a| a.axis == axis)
    }

    /// Physical destination of a free axis. An explicit terminal write owns
    /// its index map. Only an intermediate uses the accumulator's layout.
    pub fn output_axis(&self, axis: AxisId) -> Option<usize> {
        match &self.epilogue {
            Some(ep) => {
                let (prefix, column) = ep.direct_terminal_store()?;
                prefix.iter().position(|e| *e == PureExpr::Axis(axis))
                    .or_else(|| (column.axis == axis).then_some(prefix.len()))
            }
            None => self.materialized_axes().position(|a| a.axis == axis),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractAxis {
    pub axis: AxisId,
    pub extent: SymExpr,
}

/// Typed per-use input transform attached to a `ContractOperand`.
/// Hoisting / sharing a quantized activation buffer (`PreQuantizeActI8` / FP4) across paired
/// contractions (`gate_weight` & `up_weight`) is legal ONLY when `(profile, source_view, source_version, group_size)` match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InputTransform {
    pub profile: InputTransformProfile,
    pub source_view: TensorId,
    /// SSA / memory version of `source_view` at this use site (prevents aliasing across writes).
    pub source_version: u64,
    pub group_size: u32,
}

pub use seismic_lang::program::InputTransformProfile;

/// One contraction operand (`A` or `B`) with explicit access map and per-use representation rights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContractOperand {
    pub tensor: TensorId,
    /// One index expression per axis of `tensor`, expressed over `(batch_axes, m_axes, n_axes, k_axes)`.
    pub access_map: Vec<PureExpr>,
    /// Per-use representation (e.g. `gguf_q4_k`, `nvfp4`, `bf16`, `f16`).
    pub use_repr: RepresentationId,
    /// Optional typed per-use input transform (governs legal hoisted quantization sharing).
    pub input_transform: Option<InputTransform>,
    /// Source `exact` floor on this operand site (forbids lossy narrowing even in `Standard` mode).
    pub exact_floor: bool,
    /// Optional secondary plane tensor IDs for multi-plane SoA quantized operands (`AffineK8`/`V4`).
    pub aux_planes: Vec<TensorId>,
}

/// Absorbed epilogue executed on the unrounded accumulator before storing/yielding.
#[derive(Clone, Debug, PartialEq)]
pub struct ContractEpilogue {
    /// SSA value inside `body` receiving the unrounded contraction accumulator.
    pub accum_val: ValId,
    /// Structured elementwise epilogue (bias add, activation, residual, SwiGLU, semantic casts, store).
    pub body: ComputationBlock,
    /// Destination tensor written by the epilogue, if materialized directly.
    pub output_tensor: Option<TensorId>,
}

/// The only address translation a direct column store can perform.
/// An unshifted axis may span a whole symbolic dimension. A narrower
/// interval needs a proof of containment and of non-wrapping arithmetic.
struct ContractColumn {
    axis: AxisId,
    base: u32,
    index_limit: u32,
}

impl ContractColumn {
    fn parse(expr: &PureExpr) -> Option<Self> {
        use seismic_lang::reference_math::ReferenceScalar;
        if let PureExpr::Axis(axis) = expr {
            return Some(Self { axis: *axis, base: 0, index_limit: u32::MAX });
        }
        let PureExpr::Binary { op: crate::PureBinaryOp::Add, lhs, rhs, dtype } = expr else {
            return None;
        };
        let (axis, literal) = match (lhs.as_ref(), rhs.as_ref()) {
            (PureExpr::Axis(axis), PureExpr::Const(value))
            | (PureExpr::Const(value), PureExpr::Axis(axis)) => (*axis, value),
            _ => return None,
        };
        let (base, index_limit) = match (dtype, literal) {
            (DType::I32, ReferenceScalar::I32(v)) => (u32::try_from(*v).ok()?, i32::MAX as u32),
            (DType::U32, ReferenceScalar::U32(v)) => (*v, u32::MAX),
            _ => return None,
        };
        Some(Self { axis, base, index_limit })
    }

    fn base_in(&self, col: &ContractAxis, view: &PhysicalView) -> Option<u32> {
        if self.axis != col.axis {
            return None;
        }
        let width = col.extent.simplify();
        let pitch = view.extents.last()?.simplify();
        if self.base == 0 && width == pitch {
            return Some(0);
        }
        if view.extents.len() != 2 || view.strides.last()?.simplify() != SymExpr::Const(1) {
            return None;
        }
        let (SymExpr::Const(width), SymExpr::Const(pitch)) = (width, pitch) else {
            return None;
        };
        let end = i64::from(self.base).checked_add(width)?;
        (width > 0 && end <= pitch && end - 1 <= i64::from(self.index_limit)).then_some(self.base)
    }
}

impl ContractEpilogue {
    /// Returns `true` when this epilogue is purely a direct terminal store of
    /// `self.accum_val` (optionally wrapped in `Cast` / `RoundTo` to the
    /// destination dtype) to `self.output_tensor` with axis indices and
    /// at most a constant column translation, and no other effects.
    ///
    /// Such an epilogue is already owned and billed by the enclosing
    /// contraction's output write (`c_bytes` + `BufferCert`), so it incurs
    /// neither extra register-union tax nor a separate `PlanGraph` map op.
    pub fn is_direct_terminal_store(&self) -> bool {
        self.direct_terminal_store().is_some()
    }

    /// The translated write interval starts here, provided the complete
    /// column domain fits the destination and its index arithmetic. Shared
    /// by scheduling disjoint writes and emitting their physical addresses.
    pub fn direct_column_base(&self, col: &ContractAxis, view: &PhysicalView) -> Option<u32> {
        self.direct_terminal_store()?.1.base_in(col, view)
    }

    fn direct_terminal_store(&self) -> Option<(&[PureExpr], ContractColumn)> {
        let out_tid = self.output_tensor?;
        if !self.body.yields.is_empty()
            || !self.body.local_scratches.is_empty()
            || self.body.stmts.len() != 1
        {
            return None;
        }
        let Statement::Store {
            tensor,
            indices,
            value,
            ..
        } = &self.body.stmts[0].1
        else {
            return None;
        };
        let (last, prefix) = indices.split_last()?;
        let column = ContractColumn::parse(last)?;
        (*tensor == out_tid
            && (indices.len() == 2 || matches!(last, PureExpr::Axis(_)))
            && prefix.iter().all(|ix| matches!(ix, PureExpr::Axis(_)))
            && self.is_accumulator_value(value))
        .then_some((prefix, column))
    }

    /// Only explicit representation changes stand between this value and
    /// the accumulator. They remain in the emitted output body.
    pub fn is_accumulator_value(&self, expr: &PureExpr) -> bool {
        match expr {
            PureExpr::Val(v) => *v == self.accum_val,
            PureExpr::Cast { arg, .. } | PureExpr::RoundTo { arg, .. } => {
                self.is_accumulator_value(arg)
            }
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// 2.5 `Computation`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum ViewDecl {
    Physical {
        id: TensorId,
        view: PhysicalView,
        layout: TractableLayout,
        granularity: WriteGranularity,
        role: TensorRole,
    },
}

/// Self-contained ring declaration inside [`Computation`] with lowered `SymExpr`
/// `record_count` (never holds an `ExprArena`-bound `NatExpr`).
#[derive(Clone, Debug, PartialEq)]
pub struct RingDecl {
    pub record_count: SymExpr,
    pub payload_bundle: Vec<RingPayloadSlice>,
    pub abi: ChannelAbi,
}

/// Per-entry-instance proven scalar/dimension facts supplied from
/// `StagedBindings::known_dims` (including explicit `0`, e.g. `"S": 0` for
/// full-RoPE models) and `where D % k == 0` divisibility witnesses.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EntryValFacts {
    /// Host-observed counts of non-sentinel words in immutable index vectors.
    pub present_indices: std::collections::BTreeMap<TensorId, u64>,
    /// Public Range tables certified to contain pairwise disjoint row intervals.
    pub disjoint_segments: std::collections::BTreeSet<TensorId>,
    /// Public Index / OptIndex tables certified to contain pairwise distinct present elements.
    pub unique_indices: std::collections::BTreeSet<TensorId>,
    /// Known dimension constants `(local_val, value)` (including explicit `0`).
    pub known_consts: std::collections::BTreeMap<ValId, u32>,
    /// Proven divisibility obligations `(local_val, divisor)` (`val % divisor == 0`, `divisor > 0`).
    pub divisibility: Vec<(ValId, u64)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Computation {
    /// Specialization and unconditional domain facts keyed by this computation’s scalar ABI.
    pub dim_facts: EntryValFacts,
    /// Entry-bound shape expressions requiring 0 <= value <= cap before dispatch.
    pub extent_bounds: Vec<(SymExpr, u64)>,
    pub source_hash: u64,
    pub params: Vec<RegionParam>,
    pub views: Vec<ViewDecl>,
    pub rings: Vec<(RingId, RingDecl)>,
    /// Incoming cross-launch lease parameters `(lease_id, ring_id, initial_state)`.
    pub lease_params: Vec<(LeaseValId, RingId, seismic_lang::program::LeaseState)>,
    /// Outgoing cross-launch `InFlight` leases handed off to the caller (e.g. `ring.signal(...)` return).
    pub lease_returns: Vec<LeaseValId>,
    pub body: ComputationBlock,
    pub result: RegionValue,
    pub use_edges: Vec<UseEdge>,
    /// Caller precision contract (from `Spec.precision`; replaces `AdmitContract`).
    pub precision: PrecisionContract,
    /// Source-declared non-relaxable `exact` floors (strictly separate from caller `precision`).
    pub exact_floors: ExactFloorSet,
    pub provenance: DeclaredProvenance,
    pub work_domains: Vec<WorkDomainRecord>,
}

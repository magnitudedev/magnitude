//! Seismic v2 Computation IR (`seismic_loop_ir::v2`) — Contract 2.
//!
//! Zero hardware or backend dependencies by construction (depends only on
//! `seismic-lang` and `serde`). Eliminates downstream AST matchers by making
//! contractions, certified reductions, scans, publications, and multi-lane
//! linear async ring operations first-class IR statements.

pub mod interp;
pub mod lift;
pub mod lift_ast;
pub mod to_loop_ir;
pub mod verify;

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::registry::QuantizedComponent;
use seismic_lang::types::DType;
use seismic_lang::v2::{
    ChannelAbiV2, ExactFloorSet, LazyTableDesc, NanPolicy, RingPayloadSlice, TieBreakLaw,
    TractableLayout, ViewType, WriteGranularity,
};

use crate::{
    AxisId, ControlScopeId, PhysicalView, PureExpr, RegionParam, RegionValue, RepackOp, StmtId,
    SymExpr, TensorId, TensorRole, UseEdge, ValId, WorkDomainId, WorkDomainRecord,
};

pub use seismic_lang::v2::contract::PrunePrecisionProfile;
pub use seismic_lang::v2::{CollectiveOp, DeviceId, MemoryScope, RankId, ReduceOp};

/// Closed typed pruning rule instantiated with `seismic_loop_ir::ValId` operands.
pub type PruneRule = seismic_lang::v2::contract::PruneRule<ValId>;

// ---------------------------------------------------------------------------
// 2.1 First-Class `StmtV2` Variants & `BlockV2`
// ---------------------------------------------------------------------------

/// Structured v2 block with explicit work domain and lexical control-scope token.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockV2 {
    pub scope: ControlScopeId,
    pub domain: WorkDomainId,
    pub params: Vec<RegionParam>,
    pub stmts: Vec<(StmtId, StmtV2)>,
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
    /// - `source_tag_val`: segment source tag (`0 = visible`, `1 = fresh`, ...)
    Chained {
        ordinal_axis: AxisId,
        elem_axis: AxisId,
        source_tag_val: ValId,
        segments: Vec<IterationDomain>,
    },
}

/// Output binding of `StmtV2::Reduce`: supports BOTH scalar accumulators (e.g. `m`, `l`, `ok`, `bad`)
/// AND vector/tensor accumulators (e.g. `acc: View<W, f32>` in `attention_k8v4`, `top: View<K, ...>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ReduceOutput {
    Scalar { dst: ValId, dtype: DType },
    Tensor { dst: TensorId, view: ViewType },
}

/// Ready SSA arm for `RingAwait` / `RingStream`: `ready_views` are lexically scoped
/// EXCLUSIVELY inside `body` and cannot be referenced on `TimedOut` or `Cancelled` paths.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RingReadyArm {
    pub lease_out: LeaseValId,
    pub ready_views: Vec<TensorId>,
    pub body: BlockV2,
}

/// Timeout / cancellation SSA arm for `RingAwait` / `RingStream`: receives a `Draining`
/// lease token with ZERO payload view bindings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RingDrainingArm {
    pub lease_out: LeaseValId,
    pub body: BlockV2,
}

/// Logical handle to a linear ring lease inside `LoopProgramV2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LeaseValId(pub u32);

/// Logical handle to a `&Ring` parameter inside `LoopProgramV2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RingId(pub u32);

/// Scope of a `StmtV2::Publish` producer-consumer dependency.
/// Declares a read-after-write semantic boundary WITHOUT prescribing launch splits or barriers;
/// `seismic-schedule` chooses whether to fuse in SMEM/registers or split launches from physics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PublishScope {
    /// Visibility required within the current entry's downstream consumers.
    BatchLocal,
    /// Visibility required across subsequent host/device steps (e.g. KV-cache append -> read).
    CrossStep,
}

/// Memory side-effect classification for `StmtV2` CSE / LICM legality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryEffect {
    Pure,
    /// Fresh acquire memory observation (e.g. `StmtV2::RingPeek`): NEVER CSE'd or loop-invariant hoisted.
    AcquireRead,
    ReleaseWrite,
    AcqRel,
}

/// First-class Seismic v2 IR statement.
/// Eliminates all downstream AST matchers (`cta_coop.rs`, `algebra.rs`, `protocol.rs`, `opt.rs`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum StmtV2 {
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
        then_block: BlockV2,
        else_block: BlockV2,
        joins: Vec<(RegionParam, RegionValue, RegionValue)>,
    },
    While {
        domain: WorkDomainId,
        cond_block: BlockV2,
        cond: PureExpr,
        carries: Vec<(ValId, DType, PureExpr, PureExpr)>,
        body: BlockV2,
    },
    Check {
        cond: PureExpr,
        code: u32,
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
        body: BlockV2,
    },

    /// Ordered sequential loop (`for row in 0..M { ... }`), required for non-unique indirect
    /// writes with last-writer-wins semantics (e.g. `pool_rows` window append) and exact serial walks.
    SeqFor {
        domain: WorkDomainId,
        axes: Vec<IterationDomain>,
        body: BlockV2,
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
        body: BlockV2,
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
        pre_prune_body: Option<BlockV2>,
        /// Optional closed-enum monotone pruning certificate (e.g. Gumbel `+16.75f` on `ProductMonoid`).
        prune: Option<PruneCert>,
        /// Computes the per-element contribution(s) to feed into `law`.
        element_body: BlockV2,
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
    /// Scheduled via `LinkCurve` in `seismic-schedule::v2::collective` and governed by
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
        item_body: BlockV2,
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

impl StmtV2 {
    /// Authoritative side-effect classification for CSE / LICM legality.
    /// `StmtV2::RingPeek` always returns `MemoryEffect::AcquireRead`.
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

/// Explicit second-contraction (`P * V`) descriptor for tiled FlashAttention.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PvContractDesc {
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

/// Closed typed pruning certificate for `StmtV2::Reduce` (never an arbitrary serializable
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

/// First-class linear/nonlinear sequence recurrence laws for `StmtV2::Scan`.
/// Maps directly to `seismic_schedule::physics::RecurrenceAlgebra` + `factorize::factorize_linear_recurrence`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
        step_body: BlockV2,
    },
}

/// Intermediate per-step output written during `StmtV2::Scan` (e.g. per-token output `y[t]`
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

/// Periodic or end-of-segment recurrent state checkpoint published during `StmtV2::Scan`.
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

/// First-class tensor contraction `(%out0, ...) = contract(sum_k A[map_a] * B[map_b])`.
/// Produces first-class SSA result(s) `outputs` INDEPENDENT of any optional `epilogue`,
/// so paired contractions (`g`, `u` in `dense_expand`) cleanly feed one shared GLU epilogue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    /// Caller precision target governing lossy operand narrowing (`PreQuantizeActI8`, TF32, etc.).
    pub precision_target: ObservableTarget,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputTransformProfile {
    PreQuantizeActI8Symmetric,
    PreQuantizeActI8Affine,
    PreQuantizeActFp4E2M1,
    PackDenseFragment,
}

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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContractEpilogue {
    /// SSA value inside `body` receiving the unrounded contraction accumulator.
    pub accum_val: ValId,
    /// Structured elementwise epilogue (bias add, activation, residual, SwiGLU, semantic casts, store).
    pub body: BlockV2,
    /// Destination tensor written by the epilogue, if materialized directly.
    pub output_tensor: Option<TensorId>,
}

// ---------------------------------------------------------------------------
// 2.5 `LoopProgramV2`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum ViewDeclV2 {
    Physical {
        id: TensorId,
        view: PhysicalView,
        layout: TractableLayout,
        granularity: WriteGranularity,
        role: TensorRole,
    },
    LazyTable {
        id: TensorId,
        desc: LazyTableDesc,
    },
}

/// Self-contained ring declaration inside [`LoopProgramV2`] with lowered `SymExpr`
/// `record_count` (never holds an `ExprArena`-bound `NatExpr`).
#[derive(Clone, Debug, PartialEq)]
pub struct RingDeclV2 {
    pub record_count: SymExpr,
    pub payload_bundle: Vec<RingPayloadSlice>,
    pub abi: ChannelAbiV2,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoopProgramV2 {
    pub source_hash: u64,
    pub params: Vec<RegionParam>,
    pub views: Vec<ViewDeclV2>,
    pub rings: Vec<(RingId, RingDeclV2)>,
    /// Incoming cross-launch lease parameters `(lease_id, ring_id, initial_state)`.
    pub lease_params: Vec<(LeaseValId, RingId, seismic_lang::v2::LeaseState)>,
    /// Outgoing cross-launch `InFlight` leases handed off to the caller (e.g. `ring.signal(...)` return).
    pub lease_returns: Vec<LeaseValId>,
    pub body: BlockV2,
    pub result: RegionValue,
    pub use_edges: Vec<UseEdge>,
    /// Caller precision contract (from `Spec.precision`; replaces `AdmitContract`).
    pub precision: PrecisionContract,
    /// Source-declared non-relaxable `exact` floors (strictly separate from caller `precision`).
    pub exact_floors: ExactFloorSet,
    pub provenance: DeclaredProvenance,
    pub work_domains: Vec<WorkDomainRecord>,
}

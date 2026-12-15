//! Single-owner, `< 1 ms`, zero-SMT-bloat compile-time structural verifier for
//! [`StepGraph`], [`ScheduledGraph`], and [`CompiledArtifact`] (EP2 / EP3).
//!
//! Enforces four linear/near-linear compile-time safety & deadlock-freedom gates:
//! 1. **PDL (`StepEdgeKind::PdlOverlap`) strict DAG & serial-equivalence check**:
//!    forbids cycles, ensures no primary kernel waits on its own secondary,
//!    verifies `producer_waves == 1` (single/final wave `launch_dependents`) when
//!    wave-gated, and verifies `MemoryEffect` hazard ordering (`DeviceBarrier`
//!    clobbers, no stores sunk past `launch_dependents`, no loads hoisted above `wait`).
//! 2. **Warp-specialization `setmaxnreg` conservation check**:
//!    verifies $\sum (\text{wg\_threads}_w \cdot R_w) \le R_{\text{sm}}$ (e.g.
//!    $\sum 128 R_w \le 65{,}536$), $R_w \in [24, 256]$, $8 \mid R_w$, and
//!    acyclic `dec -> inc` ordering with no barrier between `dec` and `inc`.
//! 3. **`mbarrier` / multi-stage pipeline conservation DFA**:
//!    verifies `init` dominance before `wait`, `init` uniformity (`<= CtaUniform`),
//!    `fence.proxy.async` before TMA writes, static `expect_tx` conservation against
//!    TMA payload bytes, lockstep `(stage, phase)` ring-parity conservation,
//!    consumer SMEM read dominance after `wait`, and `inval` lifetime safety.
//! 4. **Barrier-interval SMEM/Global race & uniformity structural check**:
//!    enforces the backend-agnostic uniformity lattice
//!    (`GridUniform ⊑ CtaUniform ⊑ WarpGroupUniform ⊑ SubgroupUniform ⊑ LaneDivergent`)
//!    for CTA barriers (B1), subgroup collectives (B2), and warp-group named barriers
//!    (B3), forbids inter-CTA spin-waits (A1), and checks Faial-style barrier-interval
//!    SMEM/Global read-write disjointness within every [`ScheduledGraph`].

use std::collections::{HashMap, HashSet};
use std::fmt;

use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, PureExpr, RegionParam, RegionValue, Stmt, SymExpr, TensorId,
    ValId,
};

use seismic_operand::DeviceSpec;

use crate::{
    CompiledArtifact, ExecutionMapping, ScheduledGraph, ScheduledKernel, ScheduledNodeKind,
    StepEdge, StepEdgeKind, StepGraph, StepNode, StepNodeId, ValueResidency,
};

/// Minimum legal `setmaxnreg` per-thread register count on Hopper/Blackwell (SM90/SM120).
pub const SETMAXNREG_MIN: u32 = 24;
/// Maximum legal `setmaxnreg` per-thread register count on Hopper/Blackwell (SM90/SM120).
pub const SETMAXNREG_MAX: u32 = 256;
/// Required `setmaxnreg` register allocation granularity on Hopper/Blackwell (SM90/SM120).
pub const SETMAXNREG_ALIGNMENT: u32 = 8;

/// Backend-agnostic uniformity lattice generalizing GPUVerify across CUDA,
/// Metal, Vulkan, and CPU:
/// `GridUniform ⊑ CtaUniform ⊑ WarpGroupUniform ⊑ SubgroupUniform ⊑ LaneDivergent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Uniformity {
    GridUniform = 0,
    CtaUniform = 1,
    WarpGroupUniform = 2,
    SubgroupUniform = 3,
    LaneDivergent = 4,
}

impl Uniformity {
    /// Least upper bound (join) in the uniformity lattice.
    #[inline]
    pub const fn join(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }

    /// Returns `true` iff `self` satisfies a requirement of `required`
    /// (`self ⊑ required`).
    #[inline]
    pub const fn satisfies(self, required: Self) -> bool {
        (self as u8) <= (required as u8)
    }
}

/// Memory buffer identity used for PDL serial-equivalence and `MemoryEffect`
/// hazard ordering checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum BufferRef {
    Global(TensorId),
    Shared(u32),
}

/// Explicit IR memory/synchronization effect carried by a scheduled kernel for
/// compile-time hazard ordering verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MemoryEffect {
    Read(BufferRef),
    Write(BufferRef),
    Reduce(BufferRef),
    DeviceBarrier,
    AsyncProxyFence,
    /// `griddepcontrol.launch_dependents` (must carry `has_device_barrier == true`).
    PdlLaunchDependents { has_device_barrier: bool },
    /// `griddepcontrol.wait` (must carry `has_device_barrier == true`).
    PdlWait { has_device_barrier: bool },
}

/// Role of a kernel participating in a `StepEdgeKind::PdlOverlap` chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PdlRole {
    Primary,
    Secondary,
    PrimaryAndSecondary,
}

impl PdlRole {
    pub const fn allows_primary(self) -> bool {
        matches!(self, Self::Primary | Self::PrimaryAndSecondary)
    }

    pub const fn allows_secondary(self) -> bool {
        matches!(self, Self::Secondary | Self::PrimaryAndSecondary)
    }
}

/// Compile-time Programmatic Dependent Launch (`griddepcontrol`) contract
/// attached to a [`ScheduledKernel`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PdlKernelContract {
    pub role: PdlRole,
    /// When wave-gated (`Some(w)`), MUST equal `1` (single/final wave
    /// `launch_dependents`) so secondary kernels never race earlier waves.
    pub producer_waves: Option<u32>,
    /// Primary kernel `launch_dependents` must be post-dominated by kernel exit
    /// (no unbounded loop after launch).
    pub launch_post_dominated_by_exit: bool,
    /// Secondary kernel `griddepcontrol.wait` must strictly dominate every load
    /// from any buffer produced by the primary kernel.
    pub wait_dominates_primary_reads: bool,
    /// Ordered sequence of IR memory and PDL synchronization effects.
    pub effects: Vec<MemoryEffect>,
}

impl PdlKernelContract {
    /// Whether this contract is wave-safe (`producer_waves` is absent or `== 1`).
    pub const fn is_wave_safe(&self) -> bool {
        match self.producer_waves {
            Some(waves) => waves == 1,
            None => true,
        }
    }

    /// Whether this kernel must emit `griddepcontrol.wait` before its first
    /// dependent global read.
    pub const fn waits_for_predecessor(&self) -> bool {
        self.is_wave_safe() && self.role.allows_secondary()
    }

    /// Whether this kernel must emit `griddepcontrol.launch_dependents` after
    /// its final global write (before epilogue exit).
    pub const fn signals_dependents(&self) -> bool {
        self.is_wave_safe() && self.role.allows_primary()
    }
}

/// Logical role of a warp group in a warp-specialized kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarpRole {
    Producer,
    Consumer,
    Epilogue,
    Custom(u16),
}

/// Ordered action executed by a warp group during register rebalancing / sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarpGroupAction {
    SetMaxNRegDec { regs: u32 },
    SetMaxNRegInc { regs: u32 },
    BarrierSync { barrier_id: u32 },
    Work,
}

/// Register-file allocation and rebalancing schedule for one warp group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarpGroupRegSpec {
    pub id: u16,
    pub role: WarpRole,
    /// Number of warps in this warp group (typically 4 warps = 128 threads on SM90/SM120).
    pub warps: u32,
    pub initial_regs_per_thread: u32,
    pub target_regs_per_thread: u32,
    pub actions: Vec<WarpGroupAction>,
}

/// Warp-specialization `setmaxnreg` specification for a CTA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarpSpecializationSpec {
    pub subgroup_size: u32,
    pub warp_groups: Vec<WarpGroupRegSpec>,
}

/// Producer or consumer role in an `mbarrier` multi-stage async ring pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipelineRole {
    Producer,
    Consumer,
}

/// Structured event in an `mbarrier` multi-stage TMA/async pipeline protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MbarrierOp {
    /// `mbarrier.init` (`stage: None` initializes all stages `0..num_stages`).
    Init {
        stage: Option<u8>,
        arrive_count: u32,
        uniformity: Uniformity,
    },
    /// `fence.proxy.async.shared::cta` separating `mbarrier.init` from TMA writes.
    ProxyFenceAsync,
    /// `mbarrier.arrive.expect_tx` declaring expected TMA payload bytes on `bar[stage]`.
    ExpectTx { stage: u8, expect_bytes: u32 },
    /// `cp.async.bulk.tensor` writing `payload_bytes` tracked by `bar[stage]`.
    TmaLoad { stage: u8, payload_bytes: u32 },
    /// Consumer `mbarrier.try_wait.parity` on `full_bar[stage]` with expected `phase`.
    ConsumerWaitFull { stage: u8, phase: u8 },
    /// Consumer read from SMEM stage `stage` (must be post-dominated by `ConsumerWaitFull`).
    ConsumerReadSmem { stage: u8 },
    /// Consumer arrival on `empty_bar[stage]` releasing SMEM stage `stage`.
    ConsumerArriveEmpty { stage: u8 },
    /// Producer `mbarrier.try_wait.parity` on `empty_bar[stage]` with expected `phase`.
    ProducerWaitEmpty { stage: u8, phase: u8 },
    /// Lockstep ring advance `(stage, phase) -> ((stage + 1) % N, phase ^ (next_stage == 0))`.
    AdvanceStage {
        role: PipelineRole,
        next_stage: u8,
        next_phase: u8,
    },
    /// `mbarrier.inval` (`stage: None` invalidates all stages `0..num_stages`).
    Invalidate { stage: Option<u8> },
}

/// Multi-stage `mbarrier` async ring pipeline specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MbarrierPipelineSpec {
    pub id: u32,
    pub num_stages: u8,
    pub expected_arrive_count: u32,
    /// Initial consumer `full_bar` wait parity (must be `0`).
    pub initial_consumer_full_phase: u8,
    /// Initial producer `empty_bar` wait parity (must be `1`, pre-empty invariant).
    pub initial_producer_empty_phase: u8,
    pub ops: Vec<MbarrierOp>,
}

/// Synchronization barrier class checked against the uniformity lattice (Rules B1–B3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierKind {
    /// CTA/workgroup barrier (`bar.sync`, `threadgroup_barrier`, `OpControlBarrier(Workgroup)`).
    /// Requires `<= CtaUniform` (Rule B1).
    CtaSync,
    /// Subgroup/warp collective (`shfl.sync`, `vote.sync`, `mma.sync`, `OpGroupNonUniform*`).
    /// Requires `<= SubgroupUniform` (Rule B2).
    SubgroupCollective,
    /// Named warp-group barrier (`bar.sync id, cnt` / `mbarrier`).
    /// Requires `<= WarpGroupUniform` and `expected_threads == participant_warps * subgroup_size` (Rule B3).
    WarpGroupNamed {
        participant_warps: u32,
        expected_threads: u32,
    },
}

/// Address space tracked by the Faial-style barrier-interval MAP race checker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MemorySpace {
    Shared(u32),
    Global(u32),
}

impl MemorySpace {
    pub const fn global(tensor: TensorId) -> Self {
        Self::Global(tensor.0)
    }

    pub const fn shared(buffer_id: u32) -> Self {
        Self::Shared(buffer_id)
    }
}

/// Access kind for barrier-interval race checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessKind {
    Read,
    Write,
    AtomicReadWrite,
}

/// Half-open byte interval `[offset, offset + len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteInterval {
    pub offset: u64,
    pub len: u64,
}

impl ByteInterval {
    pub const fn new(offset: u64, len: u64) -> Self {
        Self { offset, len }
    }

    pub const fn end(&self) -> u64 {
        self.offset.saturating_add(self.len)
    }

    pub const fn overlaps(&self, other: &Self) -> bool {
        if self.len == 0 || other.len == 0 {
            return false;
        }
        self.offset < other.end() && other.offset < self.end()
    }

    pub const fn overlap_region(&self, other: &Self) -> Option<(u64, u64)> {
        if !self.overlaps(other) {
            return None;
        }
        let start = if self.offset > other.offset {
            self.offset
        } else {
            other.offset
        };
        let end = if self.end() < other.end() {
            self.end()
        } else {
            other.end()
        };
        Some((start, end.saturating_sub(start)))
    }
}

/// Thread/warp-group ownership class for a memory access within a barrier interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessOwner {
    /// Provably injective per-thread slice (e.g. bijective `LinearLayoutF2`).
    ThreadDisjoint,
    /// Owned by a specific warp group `id`.
    WarpGroup(u16),
    /// Shared across the CTA without per-thread disjointness proof.
    CtaShared,
}

/// One memory access event inside a barrier interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryAccess {
    pub node_idx: usize,
    pub space: MemorySpace,
    pub kind: AccessKind,
    pub byte_range: ByteInterval,
    pub stage: Option<u8>,
    pub owner: AccessOwner,
}

/// Structured control-flow, barrier, and memory-access event in a kernel's
/// barrier-interval protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntervalOp {
    EnterRegion { predicate_uniformity: Uniformity },
    /// Enter a structured control-flow region whose uniformity is derived
    /// directly from the kernel's `LoopIR` `Block` (`ControlScopeId`) via
    /// effect-aware SSA uniformity analysis. Fails closed to `LaneDivergent`
    /// if the scope is not found.
    EnterScope { scope: ControlScopeId },
    /// Enter a guarded region whose predicate uniformity is derived directly
    /// from an SSA [`ValId`] in the kernel's `LoopIR` `Block`. Fails closed
    /// to `LaneDivergent` if the value is not found.
    EnterValGuard { val: ValId },
    ExitRegion,
    Barrier { id: u32, kind: BarrierKind },
    Access(MemoryAccess),
    /// Forbidden inter-CTA global spin-wait (Rule A1).
    AtomicSpinWait { tensor: TensorId },
}

/// Structured barrier-interval protocol attached to a kernel for uniformity
/// and MAP data-race verification.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BarrierIntervalPlan {
    pub ops: Vec<IntervalOp>,
}

/// Optional synchronization & async-pipeline protocol metadata attached to a
/// [`ScheduledKernel`] and unconditionally verified by [`verify_artifact`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelSyncProtocol {
    pub pdl: Option<PdlKernelContract>,
    pub warp_spec: Option<WarpSpecializationSpec>,
    pub mbarrier_pipelines: Vec<MbarrierPipelineSpec>,
    pub barrier_plan: Option<BarrierIntervalPlan>,
}

/// Summary counts returned when [`verify_artifact`] succeeds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerificationSummary {
    pub step_nodes_checked: usize,
    pub pdl_edges_checked: usize,
    pub kernels_checked: usize,
    pub warp_groups_checked: usize,
    pub mbarrier_pipelines_checked: usize,
    pub barrier_intervals_checked: usize,
}

/// Exact, fail-closed compile-time verification diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    // ---- Pillar 1: StepGraph & PDL ----
    EdgeOutOfRange {
        edge: StepEdge,
        node_count: usize,
    },
    StepGraphCycle {
        detail: String,
    },
    PdlSelfLoop {
        node: StepNodeId,
    },
    PdlNonKernelEndpoint {
        edge: StepEdge,
        endpoint: StepNodeId,
    },
    PdlPrimaryWaitsOnSecondary {
        primary: StepNodeId,
        secondary: StepNodeId,
    },
    PdlSerialEquivalenceViolation {
        primary: StepNodeId,
        secondary: StepNodeId,
        buffer: BufferRef,
    },
    PdlMultiWaveLaunch {
        primary: StepNodeId,
        producer_waves: u32,
    },
    PdlRoleMismatch {
        node: StepNodeId,
        role: PdlRole,
        expected: &'static str,
    },
    PdlLaunchNotPostDominated {
        primary: StepNodeId,
    },
    PdlWaitDoesNotDominateReads {
        secondary: StepNodeId,
    },
    PdlMissingDeviceBarrier {
        node: StepNodeId,
        op: &'static str,
    },
    PdlMissingSyncEffect {
        node: StepNodeId,
        op: &'static str,
    },
    PdlStoreSunkPastLaunch {
        primary: StepNodeId,
        secondary: StepNodeId,
        buffer: BufferRef,
    },
    PdlLoadHoistedAboveWait {
        primary: StepNodeId,
        secondary: StepNodeId,
        buffer: BufferRef,
    },

    // ---- Pillar 2: Warp-Specialization setmaxnreg ----
    WarpSpecEmpty {
        kernel: StepNodeId,
    },
    WarpSpecOpaqueResources {
        kernel: StepNodeId,
    },
    DuplicateWarpGroupId {
        kernel: StepNodeId,
        wg_id: u16,
    },
    InvalidWarpGroupGeometry {
        kernel: StepNodeId,
        wg_id: u16,
        warps: u32,
        subgroup_size: u32,
    },
    SetMaxNRegOutOfRange {
        kernel: StepNodeId,
        wg_id: u16,
        regs: u32,
        min: u32,
        max: u32,
    },
    SetMaxNRegUnaligned {
        kernel: StepNodeId,
        wg_id: u16,
        regs: u32,
        alignment: u32,
    },
    SetMaxNRegActionDirectionMismatch {
        kernel: StepNodeId,
        wg_id: u16,
        initial: u32,
        target: u32,
        action_regs: u32,
        is_inc: bool,
    },
    SetMaxNRegPoolOverflow {
        kernel: StepNodeId,
        required_regs: u64,
        sm_regs: u32,
    },
    SetMaxNRegBarrierBetweenDecAndInc {
        kernel: StepNodeId,
        wg_id: u16,
        barrier_id: u32,
        detail: String,
    },
    SetMaxNRegOrderingCycle {
        kernel: StepNodeId,
        detail: String,
    },

    // ---- Pillar 3: mbarrier Multi-Stage Pipeline ----
    MbarrierInvalidConfig {
        kernel: StepNodeId,
        pipeline_id: u32,
        detail: String,
    },
    MbarrierStageOutOfRange {
        kernel: StepNodeId,
        pipeline_id: u32,
        stage: u8,
        num_stages: u8,
    },
    MbarrierNonUniformInit {
        kernel: StepNodeId,
        pipeline_id: u32,
        observed: Uniformity,
        required: Uniformity,
    },
    MbarrierArriveCountMismatch {
        kernel: StepNodeId,
        pipeline_id: u32,
        observed: u32,
        expected: u32,
    },
    MbarrierWaitBeforeInit {
        kernel: StepNodeId,
        pipeline_id: u32,
        stage: u8,
        op: &'static str,
    },
    MbarrierUseAfterInvalidate {
        kernel: StepNodeId,
        pipeline_id: u32,
        stage: u8,
        op: &'static str,
    },
    MbarrierMissingProxyFence {
        kernel: StepNodeId,
        pipeline_id: u32,
        stage: u8,
    },
    MbarrierExpectTxMismatch {
        kernel: StepNodeId,
        pipeline_id: u32,
        stage: u8,
        expected_bytes: u32,
        actual_bytes: u32,
    },
    MbarrierPhaseParityViolation {
        kernel: StepNodeId,
        pipeline_id: u32,
        role: PipelineRole,
        expected_stage: u8,
        expected_phase: u8,
        observed_stage: u8,
        observed_phase: u8,
    },
    MbarrierReadBeforeWait {
        kernel: StepNodeId,
        pipeline_id: u32,
        stage: u8,
    },

    // ---- Pillar 4: Barrier-Interval Race & Uniformity ----
    UnbalancedControlRegion {
        kernel: StepNodeId,
        detail: String,
    },
    DivergentBarrier {
        kernel: StepNodeId,
        barrier_id: u32,
        kind: BarrierKind,
        observed: Uniformity,
        required: Uniformity,
    },
    BarrierParticipantCountMismatch {
        kernel: StepNodeId,
        barrier_id: u32,
        expected_threads: u32,
        computed_threads: u32,
        block_threads: u32,
    },
    InterCtaSpinWaitForbidden {
        kernel: StepNodeId,
        tensor: TensorId,
    },
    BarrierIntervalRace {
        kernel: StepNodeId,
        interval_idx: usize,
        space: MemorySpace,
        first_node: usize,
        second_node: usize,
        first_kind: AccessKind,
        second_kind: AccessKind,
        overlap_offset: u64,
        overlap_len: u64,
    },
    ScheduledGraphInvalidConsumer {
        kernel: StepNodeId,
        producer_node: usize,
        consumer_node: usize,
        node_count: usize,
    },
    ScheduledGraphCycle {
        kernel: StepNodeId,
    },
    InvalidCoordinateMap {
        kernel: StepNodeId,
        detail: String,
    },
    /// TilePipelineSpec uses TMA bulk transfers (`TmaBulk2D`) but `sync_protocol.mbarrier_pipelines` is empty.
    MissingMbarrierProtocol {
        kernel: StepNodeId,
    },
    /// TilePipelineSpec uses `WarpRoleSplit::ProducerConsumer` but `sync_protocol.warp_spec` is missing.
    MissingWarpSpecProtocol {
        kernel: StepNodeId,
    },
    /// GPU kernel uses shared memory (`budget.smem_bytes > 0`) with a `TilePipelineSpec`,
    /// but `sync_protocol.barrier_plan` is missing.
    MissingBarrierIntervalPlan {
        kernel: StepNodeId,
    },
    /// `TilePipelineSpec` tile geometry disagrees with its `ScheduledNodeKind::Contract`
    /// node or violates `tile_m >= mma.m`, `tile_n >= mma.n`, `tile_k >= mma.k`, `mma.k | tile_k`,
    /// or combines `CtaSwizzlePolicy::SerpentineM` with `SharedStageFusedConsumer`.
    TilePipelineGeometryMismatch {
        kernel: StepNodeId,
        detail: String,
    },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EdgeOutOfRange { edge, node_count } => write!(
                f,
                "StepGraph edge {:?} -> {:?} ({:?}) out of range ({node_count} nodes)",
                edge.from, edge.to, edge.kind
            ),
            Self::StepGraphCycle { detail } => {
                write!(f, "StepGraph contains a dependency cycle: {detail}")
            }
            Self::PdlSelfLoop { node } => {
                write!(f, "PDL self-loop forbidden on kernel {node:?}")
            }
            Self::PdlNonKernelEndpoint { edge, endpoint } => write!(
                f,
                "PdlOverlap edge {:?} -> {:?} requires kernel endpoints, but {:?} is not a kernel",
                edge.from, edge.to, endpoint
            ),
            Self::PdlPrimaryWaitsOnSecondary { primary, secondary } => write!(
                f,
                "PDL deadlock: primary kernel {primary:?} waits on its own secondary kernel {secondary:?}"
            ),
            Self::PdlSerialEquivalenceViolation {
                primary,
                secondary,
                buffer,
            } => write!(
                f,
                "PDL serial-equivalence violation: primary {primary:?} reads buffer {buffer:?} written by secondary {secondary:?}"
            ),
            Self::PdlMultiWaveLaunch {
                primary,
                producer_waves,
            } => write!(
                f,
                "PDL multi-wave launch_dependents forbidden on primary {primary:?}: producer_waves={producer_waves} (must be 1)"
            ),
            Self::PdlRoleMismatch {
                node,
                role,
                expected,
            } => write!(
                f,
                "PDL role mismatch on {node:?}: has {role:?}, expected {expected}"
            ),
            Self::PdlLaunchNotPostDominated { primary } => write!(
                f,
                "PDL primary {primary:?}: griddepcontrol.launch_dependents is not post-dominated by kernel exit"
            ),
            Self::PdlWaitDoesNotDominateReads { secondary } => write!(
                f,
                "PDL secondary {secondary:?}: griddepcontrol.wait does not dominate primary-produced buffer reads"
            ),
            Self::PdlMissingDeviceBarrier { node, op } => write!(
                f,
                "PDL hazard on {node:?}: {op} is missing MemoryEffect::DeviceBarrier clobber"
            ),
            Self::PdlMissingSyncEffect { node, op } => write!(
                f,
                "PDL hazard on {node:?}: effects list is missing required {op}"
            ),
            Self::PdlStoreSunkPastLaunch {
                primary,
                secondary,
                buffer,
            } => write!(
                f,
                "PDL hazard: primary {primary:?} writes buffer {buffer:?} after griddepcontrol.launch_dependents (consumed by {secondary:?})"
            ),
            Self::PdlLoadHoistedAboveWait {
                primary,
                secondary,
                buffer,
            } => write!(
                f,
                "PDL hazard: secondary {secondary:?} accesses primary {primary:?} buffer {buffer:?} before griddepcontrol.wait"
            ),
            Self::WarpSpecOpaqueResources { kernel } => {
                write!(f, "warp specialization on {kernel:?} requires explicit register budgets")
            }
            Self::WarpSpecEmpty { kernel } => {
                write!(f, "warp specialization on {kernel:?} has zero warp groups")
            }
            Self::DuplicateWarpGroupId { kernel, wg_id } => {
                write!(f, "duplicate warp-group id {wg_id} on {kernel:?}")
            }
            Self::InvalidWarpGroupGeometry {
                kernel,
                wg_id,
                warps,
                subgroup_size,
            } => write!(
                f,
                "invalid warp-group geometry on {kernel:?} wg {wg_id}: warps={warps}, subgroup_size={subgroup_size}"
            ),
            Self::SetMaxNRegOutOfRange {
                kernel,
                wg_id,
                regs,
                min,
                max,
            } => write!(
                f,
                "setmaxnreg out of range on {kernel:?} wg {wg_id}: R_w={regs} not in [{min}, {max}]"
            ),
            Self::SetMaxNRegUnaligned {
                kernel,
                wg_id,
                regs,
                alignment,
            } => write!(
                f,
                "setmaxnreg unaligned on {kernel:?} wg {wg_id}: R_w={regs} not divisible by {alignment}"
            ),
            Self::SetMaxNRegActionDirectionMismatch {
                kernel,
                wg_id,
                initial,
                target,
                action_regs,
                is_inc,
            } => write!(
                f,
                "setmaxnreg.{} mismatch on {kernel:?} wg {wg_id}: initial={initial}, target={target}, action_regs={action_regs}",
                if *is_inc { "inc" } else { "dec" }
            ),
            Self::SetMaxNRegPoolOverflow {
                kernel,
                required_regs,
                sm_regs,
            } => write!(
                f,
                "setmaxnreg conservation violated on {kernel:?}: sum(wg_threads * R_w)={required_regs} > R_sm={sm_regs}"
            ),
            Self::SetMaxNRegBarrierBetweenDecAndInc {
                kernel,
                wg_id,
                barrier_id,
                detail,
            } => write!(
                f,
                "setmaxnreg barrier deadlock hazard on {kernel:?} wg {wg_id} at barrier {barrier_id}: {detail}"
            ),
            Self::SetMaxNRegOrderingCycle { kernel, detail } => write!(
                f,
                "setmaxnreg dec->inc ordering cycle on {kernel:?}: {detail}"
            ),
            Self::MbarrierInvalidConfig {
                kernel,
                pipeline_id,
                detail,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?} invalid config: {detail}"
            ),
            Self::MbarrierStageOutOfRange {
                kernel,
                pipeline_id,
                stage,
                num_stages,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?}: stage {stage} >= num_stages {num_stages}"
            ),
            Self::MbarrierNonUniformInit {
                kernel,
                pipeline_id,
                observed,
                required,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?}: non-uniform init {observed:?} (requires <= {required:?})"
            ),
            Self::MbarrierArriveCountMismatch {
                kernel,
                pipeline_id,
                observed,
                expected,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?}: init arrive_count {observed} != expected {expected}"
            ),
            Self::MbarrierWaitBeforeInit {
                kernel,
                pipeline_id,
                stage,
                op,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?}: {op} on stage {stage} not dominated by mbarrier.init"
            ),
            Self::MbarrierUseAfterInvalidate {
                kernel,
                pipeline_id,
                stage,
                op,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?}: {op} on stage {stage} after mbarrier.inval"
            ),
            Self::MbarrierMissingProxyFence {
                kernel,
                pipeline_id,
                stage,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?}: TMA load on stage {stage} missing fence.proxy.async.shared::cta after init"
            ),
            Self::MbarrierExpectTxMismatch {
                kernel,
                pipeline_id,
                stage,
                expected_bytes,
                actual_bytes,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?} stage {stage}: expect_tx={expected_bytes} B != sum(TMA payload)={actual_bytes} B"
            ),
            Self::MbarrierPhaseParityViolation {
                kernel,
                pipeline_id,
                role,
                expected_stage,
                expected_phase,
                observed_stage,
                observed_phase,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?} ({role:?}): ring-parity mismatch expected (stage={expected_stage}, phase={expected_phase}), got (stage={observed_stage}, phase={observed_phase})"
            ),
            Self::MbarrierReadBeforeWait {
                kernel,
                pipeline_id,
                stage,
            } => write!(
                f,
                "mbarrier pipeline {pipeline_id} on {kernel:?}: consumer SMEM read on stage {stage} not post-dominated by try_wait.parity"
            ),
            Self::UnbalancedControlRegion { kernel, detail } => {
                write!(f, "unbalanced control region on {kernel:?}: {detail}")
            }
            Self::DivergentBarrier {
                kernel,
                barrier_id,
                kind,
                observed,
                required,
            } => write!(
                f,
                "divergent barrier {barrier_id} ({kind:?}) on {kernel:?}: reached under {observed:?} (requires <= {required:?})"
            ),
            Self::BarrierParticipantCountMismatch {
                kernel,
                barrier_id,
                expected_threads,
                computed_threads,
                block_threads,
            } => write!(
                f,
                "named barrier {barrier_id} on {kernel:?}: expected_threads={expected_threads} != participant_warps*subgroup_size={computed_threads} (block_threads={block_threads})"
            ),
            Self::InterCtaSpinWaitForbidden { kernel, tensor } => write!(
                f,
                "forbidden inter-CTA spin-wait on {kernel:?} polling tensor {tensor:?}"
            ),
            Self::BarrierIntervalRace {
                kernel,
                interval_idx,
                space,
                first_node,
                second_node,
                first_kind,
                second_kind,
                overlap_offset,
                overlap_len,
            } => write!(
                f,
                "barrier-interval data race on {kernel:?} interval {interval_idx} in {space:?}: node {first_node} ({first_kind:?}) vs node {second_node} ({second_kind:?}) overlap [{overlap_offset}..{})",
                overlap_offset.saturating_add(*overlap_len)
            ),
            Self::ScheduledGraphInvalidConsumer {
                kernel,
                producer_node,
                consumer_node,
                node_count,
            } => write!(
                f,
                "ScheduledGraph on {kernel:?}: node {producer_node} references invalid consumer {consumer_node} ({node_count} nodes)"
            ),
            Self::ScheduledGraphCycle { kernel } => {
                write!(f, "ScheduledGraph on {kernel:?} contains a ResultEdge cycle")
            }
            Self::InvalidCoordinateMap { kernel, detail } => {
                write!(f, "invalid ScheduledCoordinateMap on {kernel:?}: {detail}")
            }
            Self::MissingMbarrierProtocol { kernel } => write!(
                f,
                "kernel {kernel:?} has TmaBulk2D TilePipelineSpec but missing mbarrier_pipelines in KernelSyncProtocol"
            ),
            Self::MissingWarpSpecProtocol { kernel } => write!(
                f,
                "kernel {kernel:?} has ProducerConsumer WarpRoleSplit but missing warp_spec in KernelSyncProtocol"
            ),
            Self::MissingBarrierIntervalPlan { kernel } => write!(
                f,
                "kernel {kernel:?} uses GPU SMEM (smem_bytes > 0) with TilePipelineSpec but missing barrier_plan in KernelSyncProtocol"
            ),
            Self::TilePipelineGeometryMismatch { kernel, detail } => write!(
                f,
                "kernel {kernel:?} TilePipelineSpec geometry mismatch: {detail}"
            ),
        }
    }
}

impl std::error::Error for VerifyError {}

// ============================================================================
// Top-level entry point: verify_artifact
// ============================================================================

/// Run all four `< 1 ms` zero-SMT-bloat structural verifiers across a
/// [`CompiledArtifact`] (`StepGraph` + every [`ScheduledKernel`] / [`ScheduledGraph`]).
pub fn verify_artifact(artifact: &CompiledArtifact) -> Result<VerificationSummary, VerifyError> {
    verify_step_graph(artifact.step_graph(), artifact.target())
}

/// Run all four structural verifiers on a [`StepGraph`] against `target`.
pub fn verify_step_graph(
    step_graph: &StepGraph,
    target: &DeviceSpec,
) -> Result<VerificationSummary, VerifyError> {
    let mut summary = VerificationSummary {
        step_nodes_checked: step_graph.nodes().len(),
        ..VerificationSummary::default()
    };

    // Pillar 1: StepGraph acyclicity + PDL strict DAG, serial-equivalence, wave-gating & hazard order.
    summary.pdl_edges_checked = verify_step_graph_pdl(step_graph)?;

    // Pillars 2, 3, 4 per ScheduledKernel.
    for (idx, node) in step_graph.nodes().iter().enumerate() {
        let StepNode::Kernel(kernel) = node else {
            continue;
        };
        let kid = StepNodeId(idx);
        summary.kernels_checked += 1;

        kernel
            .coordinate_map()
            .validate(kernel.grid(), kernel.block())
            .map_err(|detail| VerifyError::InvalidCoordinateMap {
                kernel: kid,
                detail,
            })?;

        // Verify committed `CoordinateMap` bindings strictly by their actual bindings,
        // logical-vs-physical extent coverage, and per-node injectivity — never by
        // `parallel_output_axes` slot ordinal:
        // 1. On `DispatchGrid::Direct`, every `CtaDirect { dim, extent }` binding must
        //    provably cover its logical extent (`phys >= log`, rejecting e.g.
        //    `phys = 2 < log = 3`, `phys = Param(P)` vs `log = Const(1)`, and symbolic
        //    `Param(O)` on constant `grid[dim]`).
        //    On `DispatchGrid::Indirect`, `max_grid` is only an upper bound (never a
        //    lower bound on the device-written workgroup count), so `CtaDirect` cannot
        //    certify coverage of a non-empty logical extent.
        // 2. Within each `ExactOrderedParallelOut` node, distinct axes must map
        //    injectively onto CTA dimensions (no two distinct axes bound to the same
        //    `CtaDirect`/`CtaTiled` dim).
        {
            fn cta_direct_phys_covers_logical(phys: &SymExpr, log: &SymExpr) -> bool {
                let p = phys.simplify();
                let l = log.simplify();
                if matches!(l, SymExpr::Const(v) if v <= 0) {
                    return true;
                }
                if p == l {
                    return true;
                }
                match (&p, &l) {
                    (SymExpr::Const(pv), SymExpr::Const(lv)) => *pv >= *lv,
                    (SymExpr::Max(a, b), _) => {
                        cta_direct_phys_covers_logical(a, &l)
                            || cta_direct_phys_covers_logical(b, &l)
                    }
                    (_, SymExpr::Min(a, b)) => {
                        cta_direct_phys_covers_logical(&p, a)
                            || cta_direct_phys_covers_logical(&p, b)
                    }
                    (SymExpr::Add(a, b), _) => {
                        let non_neg = |e: &SymExpr| matches!(e, SymExpr::Const(v) if *v >= 0);
                        (non_neg(b) && cta_direct_phys_covers_logical(a, &l))
                            || (non_neg(a) && cta_direct_phys_covers_logical(b, &l))
                    }
                    (SymExpr::Mul(a, b), _) => {
                        let pos = |e: &SymExpr| matches!(e, SymExpr::Const(v) if *v >= 1);
                        (pos(a) && cta_direct_phys_covers_logical(b, &l))
                            || (pos(b) && cta_direct_phys_covers_logical(a, &l))
                    }
                    (SymExpr::CeilDiv(a, d), SymExpr::Const(1)) => {
                        matches!(d.as_ref(), SymExpr::Const(dv) if *dv >= 1)
                            && cta_direct_phys_covers_logical(a, &SymExpr::Const(1))
                    }
                    _ => false,
                }
            }

            for (axis, binding) in &kernel.coordinate_map().bindings {
                if let crate::AxisBinding::CtaDirect { dim, extent } = binding {
                    match kernel.grid() {
                        crate::DispatchGrid::Direct(grid_extents) => {
                            let phys_extent = match dim {
                                crate::GpuAxisDim::X => &grid_extents[0],
                                crate::GpuAxisDim::Y => &grid_extents[1],
                                crate::GpuAxisDim::Z => &grid_extents[2],
                            };
                            if !cta_direct_phys_covers_logical(phys_extent, extent) {
                                return Err(VerifyError::InvalidCoordinateMap {
                                    kernel: kid,
                                    detail: format!(
                                        "{axis:?} with logical extent {extent:?} is not provably covered by CtaDirect physical grid dim {dim:?} ({phys_extent:?})"
                                    ),
                                });
                            }
                        }
                        crate::DispatchGrid::Indirect { max_grid, .. } => {
                            if !matches!(extent.simplify(), SymExpr::Const(v) if v <= 0) {
                                let max_extent = match dim {
                                    crate::GpuAxisDim::X => &max_grid[0],
                                    crate::GpuAxisDim::Y => &max_grid[1],
                                    crate::GpuAxisDim::Z => &max_grid[2],
                                };
                                return Err(VerifyError::InvalidCoordinateMap {
                                    kernel: kid,
                                    detail: format!(
                                        "{axis:?} with non-empty logical extent {extent:?} cannot be certified by DispatchGrid::Indirect max_grid dim {dim:?} ({max_extent:?} is only an upper bound, not a lower bound)"
                                    ),
                                });
                            }
                        }
                    }
                }
            }

            for (gnode_idx, gnode) in kernel.graph().nodes.iter().enumerate() {
                let ScheduledNodeKind::ExactOrderedParallelOut {
                    parallel_output_axes,
                    ..
                } = &gnode.kind
                else {
                    continue;
                };
                let mut node_cta_dims: std::collections::HashMap<crate::GpuAxisDim, u32> =
                    std::collections::HashMap::new();
                for &ax in parallel_output_axes {
                    if ax == u32::MAX {
                        continue;
                    }
                    if let Some((_, binding)) = kernel
                        .coordinate_map()
                        .bindings
                        .iter()
                        .find(|(a, _)| a.0 == ax)
                    {
                        if let crate::AxisBinding::CtaDirect { dim, .. }
                        | crate::AxisBinding::CtaTiled { dim, .. } = binding
                        {
                            if let Some(&other_ax) = node_cta_dims.get(dim) {
                                if other_ax != ax {
                                    return Err(VerifyError::InvalidCoordinateMap {
                                        kernel: kid,
                                        detail: format!(
                                            "ExactOrderedParallelOut node {gnode_idx} binds distinct axes AxisId({other_ax}) and AxisId({ax}) to the same CTA dim {dim:?}"
                                        ),
                                    });
                                }
                            } else {
                                node_cta_dims.insert(*dim, ax);
                            }
                        }
                    }
                }
            }

            // Correct-by-Construction: on any GPU kernel without a specialized
            // lowering plan (`flash_attention_mma`, `online_softmax_split`,
            // `split_reduce`, `tile_pipeline`, `multi_row_warp_mapping`), a
            // `ControlOrScalar`-only kernel MUST NOT carry a non-unit grid
            // without CTA axis bindings (otherwise every CTA redundantly runs
            // the entire sequential block on lane 0), and EVERY non-unit
            // `Direct` grid dimension on a pure `ControlOrScalar` /
            // `ExactOrderedParallelOut` launch MUST have a CTA axis binding on
            // that dimension.
            let is_gpu_target = !matches!(
                target.dialect_floor(),
                seismic_operand::DialectVersionFloor::CpuIsa { .. }
            );
            let has_specialized_lowering = kernel.flash_attention_mma().is_some()
                || kernel.online_softmax_split().is_some()
                || kernel.split_reduce().is_some()
                || kernel.tile_pipeline().is_some()
                || kernel.multi_row_warp_mapping().is_some();
            let only_control_or_scalar = !kernel.graph().nodes.is_empty()
                && kernel
                    .graph()
                    .nodes
                    .iter()
                    .all(|n| matches!(n.kind, ScheduledNodeKind::ControlOrScalar { .. }));
            let only_control_or_eopo = !kernel.graph().nodes.is_empty()
                && kernel.graph().nodes.iter().all(|n| {
                    matches!(
                        n.kind,
                        ScheduledNodeKind::ControlOrScalar { .. }
                            | ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    )
                });
            let dim_has_cta_binding = |target_dim: crate::GpuAxisDim| -> bool {
                kernel.coordinate_map().bindings.iter().any(|(_, b)| {
                    matches!(
                        b,
                        crate::AxisBinding::CtaDirect { dim, .. }
                            | crate::AxisBinding::CtaTiled { dim, .. }
                            | crate::AxisBinding::CtaLinearized { dim, .. }
                            | crate::AxisBinding::CtaGridStrided { dim, .. }
                            | crate::AxisBinding::SplitPartition { dim, .. }
                            if *dim == target_dim
                    ) || (target_dim == crate::GpuAxisDim::X
                        && matches!(b, crate::AxisBinding::WarpTiled { .. }))
                })
            };
            if is_gpu_target && !has_specialized_lowering {
                match kernel.grid() {
                    crate::DispatchGrid::Direct(dims) => {
                        let gpu_dims = [
                            crate::GpuAxisDim::X,
                            crate::GpuAxisDim::Y,
                            crate::GpuAxisDim::Z,
                        ];
                        if only_control_or_eopo {
                            for (i, d_ext) in dims.iter().enumerate() {
                                if d_ext.simplify() != SymExpr::Const(1)
                                    && !dim_has_cta_binding(gpu_dims[i])
                                {
                                    return Err(VerifyError::InvalidCoordinateMap {
                                        kernel: kid,
                                        detail: format!(
                                            "GPU kernel has non-unit grid dim {:?} ({d_ext:?}) in grid {:?} with no CTA axis binding on {:?} in ScheduledCoordinateMap",
                                            gpu_dims[i],
                                            kernel.grid(),
                                            gpu_dims[i],
                                        ),
                                    });
                                }
                            }
                        }
                    }
                    crate::DispatchGrid::Indirect { .. } => {
                        let has_any_cta = [
                            crate::GpuAxisDim::X,
                            crate::GpuAxisDim::Y,
                            crate::GpuAxisDim::Z,
                        ]
                        .into_iter()
                        .any(dim_has_cta_binding);
                        if only_control_or_scalar && !has_any_cta {
                            return Err(VerifyError::InvalidCoordinateMap {
                                kernel: kid,
                                detail: format!(
                                    "GPU ControlOrScalar-only kernel has Indirect grid {:?} with no CTA axis bindings in ScheduledCoordinateMap",
                                    kernel.grid(),
                                ),
                            });
                        }
                    }
                }
            }
        }

        let block = kernel.block();
        let block_threads = block[0].saturating_mul(block[1]).saturating_mul(block[2]);
        let subgroup_size = kernel
            .budget()
            .required_subgroup_size
            .unwrap_or_else(|| target.capabilities().subgroup.fixed_width_or_scalar())
            .max(1);

        // Standalone PDL contract sanity even if no outgoing/incoming PdlOverlap edge was attached.
        if let Some(pdl) = &kernel.sync_protocol().pdl {
            verify_standalone_pdl_contract(kid, pdl)?;
        }

        // Fail-closed completeness & single-authority tile geometry gates:
        // when TilePipelineSpec is attached, verify tile geometry matches the
        // Contract node and hardware MMA shape (`tile >= mma`, `mma.k | tile_k`),
        // forbid swizzled CTAs with fused shared-stage epilogues, and require
        // corresponding KernelSyncProtocol metadata (non-vacuous).
        let has_mma_contract = kernel.graph().nodes.iter().any(|n| {
            matches!(
                &n.kind,
                ScheduledNodeKind::Contract { recipes, .. }
                    if recipes.iter().any(|(_, r)| r.mma().is_some())
            )
        });
        if has_mma_contract && kernel.tile_pipeline().is_none() {
            return Err(VerifyError::TilePipelineGeometryMismatch {
                kernel: kid,
                detail: "committed MMA Contract node requires a priced TilePipelineSpec"
                    .to_string(),
            });
        }
        if let Some(tp) = kernel.tile_pipeline() {
            let mma_m = tp.mma.m.max(1);
            let mma_n = tp.mma.n.max(1);
            let mma_k = tp.mma.k.max(1);
            if tp.tile_m < mma_m
                || tp.tile_n < mma_n
                || tp.tile_k < mma_k
                || !tp.tile_k.is_multiple_of(mma_k)
            {
                return Err(VerifyError::TilePipelineGeometryMismatch {
                    kernel: kid,
                    detail: format!(
                        "TilePipelineSpec tiles ({}x{}x{}) violate MMA shape ({}x{}x{})",
                        tp.tile_m, tp.tile_n, tp.tile_k, mma_m, mma_n, mma_k
                    ),
                });
            }
            if matches!(tp.cta_swizzle, crate::CtaSwizzlePolicy::SerpentineM { .. })
                && tp.epilogue == crate::EpilogueFusionPolicy::SharedStageFusedConsumer
            {
                return Err(VerifyError::TilePipelineGeometryMismatch {
                    kernel: kid,
                    detail: "CtaSwizzlePolicy::SerpentineM is forbidden with EpilogueFusionPolicy::SharedStageFusedConsumer".to_string(),
                });
            }
            for node in &kernel.graph().nodes {
                if let ScheduledNodeKind::Contract {
                    recipes,
                    tile_m,
                    tile_n,
                    tile_k,
                    ..
                } = &node.kind
                {
                    if let Some(contract_mma) = recipes.iter().find_map(|(_, r)| r.mma()) {
                        let c_mma_m = contract_mma.m.max(1);
                        let c_mma_n = contract_mma.n.max(1);
                        let c_mma_k = contract_mma.k.max(1);
                        if *tile_m != tp.tile_m
                            || *tile_n != tp.tile_n
                            || *tile_k != tp.tile_k
                            || *tile_m < c_mma_m
                            || *tile_n < c_mma_n
                            || *tile_k < c_mma_k
                            || !tile_k.is_multiple_of(c_mma_k)
                        {
                            return Err(VerifyError::TilePipelineGeometryMismatch {
                                kernel: kid,
                                detail: format!(
                                    "Contract tiles ({}x{}x{}) disagree with TilePipelineSpec ({}x{}x{}) or MMA ({}x{}x{})",
                                    tile_m, tile_n, tile_k, tp.tile_m, tp.tile_n, tp.tile_k, c_mma_m, c_mma_n, c_mma_k
                                ),
                            });
                        }
                    }
                }
            }
            if tp.uses_tma() && kernel.sync_protocol().mbarrier_pipelines.is_empty() {
                return Err(VerifyError::MissingMbarrierProtocol { kernel: kid });
            }
            if matches!(tp.warp_split, crate::WarpRoleSplit::ProducerConsumer { .. })
                && kernel.sync_protocol().warp_spec.is_none()
            {
                return Err(VerifyError::MissingWarpSpecProtocol { kernel: kid });
            }
            if kernel.budget().smem_bytes > 0
                && block_threads > 1
                && kernel.sync_protocol().barrier_plan.is_none()
            {
                return Err(VerifyError::MissingBarrierIntervalPlan { kernel: kid });
            }
        }

        // Pillar 2: Warp-specialization setmaxnreg conservation & acyclic dec->inc ordering.
        if let Some(ws) = &kernel.sync_protocol().warp_spec {
            summary.warp_groups_checked +=
                verify_warp_specialization(kid, ws, kernel.budget().min_ctas_per_sm, target)?;
        }

        // Pillar 3: mbarrier / multi-stage pipeline conservation DFA.
        for pipe in &kernel.sync_protocol().mbarrier_pipelines {
            verify_mbarrier_pipeline(kid, pipe, block_threads)?;
            summary.mbarrier_pipelines_checked += 1;
        }

        // Pillar 4a: ScheduledGraph structural DAG & SMEM output overlap check.
        summary.barrier_intervals_checked += verify_scheduled_graph(kid, kernel.graph())?;

        // Pillar 4b: Explicit barrier-interval MAP race & effect-aware SSA uniformity check.
        if let Some(plan) = &kernel.sync_protocol().barrier_plan {
            let uniformity_ctx = analyze_kernel_uniformity(kernel);
            summary.barrier_intervals_checked += verify_barrier_intervals_with_uniformity(
                kid,
                plan,
                subgroup_size,
                block_threads,
                Some(&uniformity_ctx),
            )?;
        }
    }

    Ok(summary)
}

// ============================================================================
// Pillar 1: PDL Strict DAG, Serial-Equivalence & MemoryEffect Hazard Ordering
// ============================================================================

fn verify_standalone_pdl_contract(
    node: StepNodeId,
    pdl: &PdlKernelContract,
) -> Result<(), VerifyError> {
    if let Some(waves) = pdl.producer_waves {
        if waves != 1 {
            return Err(VerifyError::PdlMultiWaveLaunch {
                primary: node,
                producer_waves: waves,
            });
        }
    }
    for eff in &pdl.effects {
        match *eff {
            MemoryEffect::PdlLaunchDependents {
                has_device_barrier: false,
            } => {
                return Err(VerifyError::PdlMissingDeviceBarrier {
                    node,
                    op: "griddepcontrol.launch_dependents",
                });
            }
            MemoryEffect::PdlWait {
                has_device_barrier: false,
            } => {
                return Err(VerifyError::PdlMissingDeviceBarrier {
                    node,
                    op: "griddepcontrol.wait",
                });
            }
            _ => {}
        }
    }
    Ok(())
}

/// Return executable order, breaking ties by source ordinal. Graphs already
/// laid out in dependency order need no auxiliary storage. An acyclic graph
/// with a backward edge must execute in dependency order as well.
pub fn step_graph_execution_order(
    step_graph: &StepGraph,
) -> Result<impl ExactSizeIterator<Item = StepNodeId>, VerifyError> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let n = step_graph.nodes().len();
    let mut ordered = true;
    for &edge in step_graph.edges() {
        if edge.from.0 >= n || edge.to.0 >= n {
            return Err(VerifyError::EdgeOutOfRange { edge, node_count: n });
        }
        ordered &= edge.from.0 < edge.to.0;
    }
    let permutation = if ordered {
        None
    } else {
        let mut adj = vec![Vec::new(); n];
        let mut indeg = vec![0usize; n];
        for edge in step_graph.edges() {
            adj[edge.from.0].push(edge.to.0);
            indeg[edge.to.0] += 1;
        }
        let mut ready: BinaryHeap<_> = (0..n)
            .filter(|&i| indeg[i] == 0)
            .map(Reverse)
            .collect();
        let mut order = Vec::with_capacity(n);
        while let Some(Reverse(u)) = ready.pop() {
            order.push(u);
            for &v in &adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    ready.push(Reverse(v));
                }
            }
        }
        if order.len() != n {
            return Err(VerifyError::StepGraphCycle {
                detail: "StepGraph contains a dependency cycle (deadlock — split-at-publication required)"
                    .to_string(),
            });
        }
        Some(order)
    };
    Ok((0..n).map(move |i| StepNodeId(permutation.as_ref().map_or(i, |order| order[i]))))
}

pub fn check_step_graph_acyclic(step_graph: &StepGraph) -> Result<(), VerifyError> {
    step_graph_execution_order(step_graph).map(|_| ())
}

/// Verifies `StepGraph` acyclicity and all `StepEdgeKind::PdlOverlap` invariants
/// in $O(V + E + |E_{\text{pdl}}| \cdot (V + E))$ linear/near-linear time.
pub fn verify_step_graph_pdl(step_graph: &StepGraph) -> Result<usize, VerifyError> {
    let nodes = step_graph.nodes();
    let edges = step_graph.edges();
    let n = nodes.len();

    let mut adj = vec![Vec::<usize>::new(); n];
    let mut pdl_edges = Vec::new();

    for &e in edges {
        if e.from.0 >= n || e.to.0 >= n {
            return Err(VerifyError::EdgeOutOfRange {
                edge: e,
                node_count: n,
            });
        }
        adj[e.from.0].push(e.to.0);
        if e.kind == StepEdgeKind::PdlOverlap {
            pdl_edges.push(e);
        }
    }

    // Check PDL-specific deadlock & structural invariants before generic cycle check
    // so PDL primary-waits-on-secondary gets the exact diagnostic.
    for &e in &pdl_edges {
        if e.from == e.to {
            return Err(VerifyError::PdlSelfLoop { node: e.from });
        }
        let primary_k = match &nodes[e.from.0] {
            StepNode::Kernel(k) => k,
            _ => {
                return Err(VerifyError::PdlNonKernelEndpoint {
                    edge: e,
                    endpoint: e.from,
                });
            }
        };
        let secondary_k = match &nodes[e.to.0] {
            StepNode::Kernel(k) => k,
            _ => {
                return Err(VerifyError::PdlNonKernelEndpoint {
                    edge: e,
                    endpoint: e.to,
                });
            }
        };

        // Ensure primary NEVER waits on its own secondary (no reverse path secondary ->* primary).
        if is_reachable(&adj, e.to.0, e.from.0) {
            return Err(VerifyError::PdlPrimaryWaitsOnSecondary {
                primary: e.from,
                secondary: e.to,
            });
        }

        verify_pdl_edge_pair(e.from, primary_k, e.to, secondary_k)?;
    }

    check_step_graph_acyclic(step_graph)?;
    Ok(pdl_edges.len())
}

fn is_reachable(adj: &[Vec<usize>], start: usize, target: usize) -> bool {
    let mut visited = vec![false; adj.len()];
    let mut stack = vec![start];
    visited[start] = true;
    while let Some(u) = stack.pop() {
        if u == target {
            return true;
        }
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    false
}

fn verify_pdl_edge_pair(
    primary_id: StepNodeId,
    primary: &ScheduledKernel,
    secondary_id: StepNodeId,
    secondary: &ScheduledKernel,
) -> Result<(), VerifyError> {
    let p_pdl = primary.sync_protocol().pdl.as_ref();
    let s_pdl = secondary.sync_protocol().pdl.as_ref();

    if let Some(p) = p_pdl {
        if !p.role.allows_primary() {
            return Err(VerifyError::PdlRoleMismatch {
                node: primary_id,
                role: p.role,
                expected: "Primary or PrimaryAndSecondary",
            });
        }
        if let Some(waves) = p.producer_waves {
            if waves != 1 {
                return Err(VerifyError::PdlMultiWaveLaunch {
                    primary: primary_id,
                    producer_waves: waves,
                });
            }
        }
        if !p.launch_post_dominated_by_exit {
            return Err(VerifyError::PdlLaunchNotPostDominated {
                primary: primary_id,
            });
        }
    }

    if let Some(s) = s_pdl {
        if !s.role.allows_secondary() {
            return Err(VerifyError::PdlRoleMismatch {
                node: secondary_id,
                role: s.role,
                expected: "Secondary or PrimaryAndSecondary",
            });
        }
        if !s.wait_dominates_primary_reads {
            return Err(VerifyError::PdlWaitDoesNotDominateReads {
                secondary: secondary_id,
            });
        }
    }

    // Collect read/write buffer sets from BOTH explicit MemoryEffects and ScheduledGraph IR.
    let (p_reads, p_writes) = collect_kernel_buffers(primary);
    let (s_reads, s_writes) = collect_kernel_buffers(secondary);

    // Serial-equivalence invariant: primary MUST NOT read any buffer written by secondary.
    for &buf in &p_reads {
        if s_writes.contains(&buf) {
            return Err(VerifyError::PdlSerialEquivalenceViolation {
                primary: primary_id,
                secondary: secondary_id,
                buffer: buf,
            });
        }
    }

    // MemoryEffect hazard ordering on primary:
    // - Must emit PdlLaunchDependents { has_device_barrier: true }
    // - No Write/Reduce to any buffer consumed by secondary may appear AFTER PdlLaunchDependents.
    if let Some(p) = p_pdl {
        if !p.effects.is_empty() {
            let mut launch_pos: Option<usize> = None;
            for (i, eff) in p.effects.iter().enumerate() {
                if let MemoryEffect::PdlLaunchDependents { has_device_barrier } = *eff {
                    if !has_device_barrier {
                        return Err(VerifyError::PdlMissingDeviceBarrier {
                            node: primary_id,
                            op: "griddepcontrol.launch_dependents",
                        });
                    }
                    launch_pos = Some(i);
                }
            }
            let Some(lpos) = launch_pos else {
                return Err(VerifyError::PdlMissingSyncEffect {
                    node: primary_id,
                    op: "griddepcontrol.launch_dependents",
                });
            };
            for eff in &p.effects[lpos + 1..] {
                if let MemoryEffect::Write(buf) | MemoryEffect::Reduce(buf) = *eff {
                    if s_reads.contains(&buf) || s_writes.contains(&buf) {
                        return Err(VerifyError::PdlStoreSunkPastLaunch {
                            primary: primary_id,
                            secondary: secondary_id,
                            buffer: buf,
                        });
                    }
                }
            }
        }
    }

    // MemoryEffect hazard ordering on secondary:
    // - Must emit PdlWait { has_device_barrier: true }
    // - No Read/Write/Reduce to any buffer written by primary may appear BEFORE PdlWait.
    if let Some(s) = s_pdl {
        if !s.effects.is_empty() {
            let mut wait_pos: Option<usize> = None;
            for (i, eff) in s.effects.iter().enumerate() {
                if let MemoryEffect::PdlWait { has_device_barrier } = *eff {
                    if !has_device_barrier {
                        return Err(VerifyError::PdlMissingDeviceBarrier {
                            node: secondary_id,
                            op: "griddepcontrol.wait",
                        });
                    }
                    if wait_pos.is_none() {
                        wait_pos = Some(i);
                    }
                }
            }
            let Some(wpos) = wait_pos else {
                return Err(VerifyError::PdlMissingSyncEffect {
                    node: secondary_id,
                    op: "griddepcontrol.wait",
                });
            };
            for eff in &s.effects[..wpos] {
                if let MemoryEffect::Read(buf) | MemoryEffect::Write(buf) | MemoryEffect::Reduce(buf) =
                    *eff
                {
                    if p_writes.contains(&buf) {
                        return Err(VerifyError::PdlLoadHoistedAboveWait {
                            primary: primary_id,
                            secondary: secondary_id,
                            buffer: buf,
                        });
                    }
                }
            }
        }
    }

    Ok(())
}

fn collect_kernel_buffers(kernel: &ScheduledKernel) -> (HashSet<BufferRef>, HashSet<BufferRef>) {
    let mut reads = HashSet::new();
    let mut writes = HashSet::new();

    if let Some(pdl) = &kernel.sync_protocol().pdl {
        for eff in &pdl.effects {
            match *eff {
                MemoryEffect::Read(b) => {
                    reads.insert(b);
                }
                MemoryEffect::Write(b) => {
                    writes.insert(b);
                }
                MemoryEffect::Reduce(b) => {
                    reads.insert(b);
                    writes.insert(b);
                }
                MemoryEffect::DeviceBarrier
                | MemoryEffect::AsyncProxyFence
                | MemoryEffect::PdlLaunchDependents { .. }
                | MemoryEffect::PdlWait { .. } => {}
            }
        }
    }

    for node in &kernel.graph().nodes {
        for out in &node.outputs {
            if let ValueResidency::Global(tid) = out.residency {
                writes.insert(BufferRef::Global(tid));
            }
        }
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { block } => {
                collect_block_buffers(block, &mut reads, &mut writes);
            }
            ScheduledNodeKind::PartitionedReduce { merge, .. } => {
                collect_block_buffers(&merge.combine_block, &mut reads, &mut writes);
                if let ValueResidency::Global(tid) = merge.partial_residency {
                    reads.insert(BufferRef::Global(tid));
                    writes.insert(BufferRef::Global(tid));
                }
            }
            ScheduledNodeKind::Contract {
                recipes,
                contract_map,
                ..
            } => {
                // A merge carries the same operand recipes for the selected
                // mapping, but reads only partials and its output body.
                let merge = kernel.multi_row_warp_mapping().is_some()
                    && kernel
                        .split_reduce()
                        .is_some_and(|s| s.role == crate::SplitReduceRole::Merge);
                if !merge {
                    reads.extend(recipes.iter().map(|(tid, _)| BufferRef::Global(*tid)));
                }
                if let Some(body) = contract_map
                    .as_ref()
                    .and_then(|map| map.output_body.as_ref())
                {
                    reads.extend(body.reads().iter().copied().map(BufferRef::Global));
                    writes.extend(body.writes().iter().copied().map(BufferRef::Global));
                }
            }
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
            | ScheduledNodeKind::ChunkedWy { .. } => {}
            ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                reads.insert(BufferRef::Global(spec.src_tensor));
                writes.insert(BufferRef::Global(spec.dst_scratch_tensor));
            }
            ScheduledNodeKind::MatrixChunkedWy { spec } => {
                let spec = &spec.scan;
                for stmt in &spec.prologue_stmts {
                    if let Stmt::Load { tensor, .. } = stmt {
                        reads.insert(BufferRef::Global(*tensor));
                    }
                }
                reads.insert(BufferRef::Global(spec.q_tensor));
                reads.insert(BufferRef::Global(spec.k_tensor));
                reads.insert(BufferRef::Global(spec.v_tensor));
                reads.insert(BufferRef::Global(spec.d_tensor));
                reads.insert(BufferRef::Global(spec.b_tensor));
                reads.insert(BufferRef::Global(spec.s0_tensor));
                writes.insert(BufferRef::Global(spec.dst_state_tensor));
                writes.insert(BufferRef::Global(spec.out_tensor));
            }
        }
    }

    if let Some(spec) = kernel.split_reduce() {
        match spec.role {
            crate::SplitReduceRole::Partial => {
                writes.insert(BufferRef::Global(spec.partial_tensor));
            }
            crate::SplitReduceRole::Merge => {
                reads.insert(BufferRef::Global(spec.partial_tensor));
            }
        }
    }

    (reads, writes)
}

fn collect_block_buffers(
    block: &Block,
    reads: &mut HashSet<BufferRef>,
    writes: &mut HashSet<BufferRef>,
) {
    let (inputs, outputs) = seismic_loop_ir::analysis::block_tensor_accesses(block);
    reads.extend(inputs.into_iter().map(BufferRef::Global));
    writes.extend(outputs.into_iter().map(BufferRef::Global));
}

// ============================================================================
// Pillar 2: Warp-Specialization setmaxnreg Conservation & Acyclic dec -> inc
// ============================================================================

/// Verifies `setmaxnreg` register-pool conservation ($\sum \text{wg\_threads}_w R_w \le R_{\text{sm}}$),
/// per-WG bounds ($R_w \in [24, 256]$, $8 \mid R_w$), and acyclic `dec -> inc`
/// ordering with no barrier between `dec` and `inc`.
pub fn verify_warp_specialization(
    kernel: StepNodeId,
    spec: &WarpSpecializationSpec,
    min_ctas_per_sm: u32,
    target: &DeviceSpec,
) -> Result<usize, VerifyError> {
    if spec.warp_groups.is_empty() {
        return Err(VerifyError::WarpSpecEmpty { kernel });
    }

    let limits = target.limits();
    let limits = limits.residency.reported().ok_or(VerifyError::WarpSpecOpaqueResources { kernel })?;
    let max_regs_per_sm = crate::physics::device_max_regs_per_sm_for_spec(target)
        .explicit()
        .ok_or(VerifyError::WarpSpecOpaqueResources { kernel })?;
    let max_reg = SETMAXNREG_MAX.min(limits.max_regs_per_thread);
    let align = SETMAXNREG_ALIGNMENT.max(limits.reg_alloc_granularity.max(1));
    let ctas = u64::from(min_ctas_per_sm.max(1));

    let mut seen_ids = HashSet::with_capacity(spec.warp_groups.len());
    let mut total_initial_regs: u64 = 0;
    let mut total_target_regs: u64 = 0;
    let mut any_dec = false;
    let mut any_inc = false;

    for wg in &spec.warp_groups {
        if !seen_ids.insert(wg.id) {
            return Err(VerifyError::DuplicateWarpGroupId {
                kernel,
                wg_id: wg.id,
            });
        }
        if wg.warps == 0 || spec.subgroup_size == 0 {
            return Err(VerifyError::InvalidWarpGroupGeometry {
                kernel,
                wg_id: wg.id,
                warps: wg.warps,
                subgroup_size: spec.subgroup_size,
            });
        }

        check_setmaxnreg_value(kernel, wg.id, wg.initial_regs_per_thread, max_reg, align)?;
        check_setmaxnreg_value(kernel, wg.id, wg.target_regs_per_thread, max_reg, align)?;

        let wg_threads = u64::from(wg.warps) * u64::from(spec.subgroup_size);
        total_initial_regs =
            total_initial_regs.saturating_add(wg_threads * u64::from(wg.initial_regs_per_thread));
        total_target_regs =
            total_target_regs.saturating_add(wg_threads * u64::from(wg.target_regs_per_thread));

        for action in &wg.actions {
            match *action {
                WarpGroupAction::SetMaxNRegDec { regs } => {
                    any_dec = true;
                    check_setmaxnreg_value(kernel, wg.id, regs, max_reg, align)?;
                    if regs >= wg.initial_regs_per_thread || regs != wg.target_regs_per_thread {
                        return Err(VerifyError::SetMaxNRegActionDirectionMismatch {
                            kernel,
                            wg_id: wg.id,
                            initial: wg.initial_regs_per_thread,
                            target: wg.target_regs_per_thread,
                            action_regs: regs,
                            is_inc: false,
                        });
                    }
                }
                WarpGroupAction::SetMaxNRegInc { regs } => {
                    any_inc = true;
                    check_setmaxnreg_value(kernel, wg.id, regs, max_reg, align)?;
                    if regs <= wg.initial_regs_per_thread || regs != wg.target_regs_per_thread {
                        return Err(VerifyError::SetMaxNRegActionDirectionMismatch {
                            kernel,
                            wg_id: wg.id,
                            initial: wg.initial_regs_per_thread,
                            target: wg.target_regs_per_thread,
                            action_regs: regs,
                            is_inc: true,
                        });
                    }
                }
                WarpGroupAction::BarrierSync { .. } | WarpGroupAction::Work => {}
            }
        }
    }

    // SM register-file conservation: sum(wg_threads * R_w) * min_ctas_per_sm <= R_sm.
    let sm_regs = u64::from(max_regs_per_sm);
    let init_required = total_initial_regs.saturating_mul(ctas);
    if init_required > sm_regs {
        return Err(VerifyError::SetMaxNRegPoolOverflow {
            kernel,
            required_regs: init_required,
            sm_regs: max_regs_per_sm,
        });
    }
    let target_required = total_target_regs.saturating_mul(ctas);
    if target_required > sm_regs {
        return Err(VerifyError::SetMaxNRegPoolOverflow {
            kernel,
            required_regs: target_required,
            sm_regs: max_regs_per_sm,
        });
    }

    // Acyclic dec -> inc ordering (no barrier before dec, no barrier between dec and inc).
    if any_dec || any_inc {
        verify_setmaxnreg_ordering(kernel, &spec.warp_groups)?;
    }

    Ok(spec.warp_groups.len())
}

fn check_setmaxnreg_value(
    kernel: StepNodeId,
    wg_id: u16,
    regs: u32,
    max_reg: u32,
    align: u32,
) -> Result<(), VerifyError> {
    if regs < SETMAXNREG_MIN || regs > max_reg {
        return Err(VerifyError::SetMaxNRegOutOfRange {
            kernel,
            wg_id,
            regs,
            min: SETMAXNREG_MIN,
            max: max_reg,
        });
    }
    if regs % align != 0 {
        return Err(VerifyError::SetMaxNRegUnaligned {
            kernel,
            wg_id,
            regs,
            alignment: align,
        });
    }
    Ok(())
}

fn verify_setmaxnreg_ordering(
    kernel: StepNodeId,
    warp_groups: &[WarpGroupRegSpec],
) -> Result<(), VerifyError> {
    // 1. Direct structural rule:
    //    - A `setmaxnreg.dec` MUST execute at kernel entry without waiting on any
    //      preceding barrier.
    //    - A `setmaxnreg.inc` MUST NOT be separated from `setmaxnreg.dec` by a
    //      barrier (no barrier before `inc` when `dec` exists in the CTA).
    let has_dec = warp_groups.iter().any(|wg| {
        wg.actions
            .iter()
            .any(|a| matches!(a, WarpGroupAction::SetMaxNRegDec { .. }))
    });

    for wg in warp_groups {
        let mut seen_barrier: Option<u32> = None;
        for action in &wg.actions {
            match *action {
                WarpGroupAction::BarrierSync { barrier_id } => {
                    if seen_barrier.is_none() {
                        seen_barrier = Some(barrier_id);
                    }
                }
                WarpGroupAction::SetMaxNRegDec { .. } => {
                    if let Some(bid) = seen_barrier {
                        return Err(VerifyError::SetMaxNRegBarrierBetweenDecAndInc {
                            kernel,
                            wg_id: wg.id,
                            barrier_id: bid,
                            detail: "barrier executes before setmaxnreg.dec (producer must deallocate registers at kernel entry before syncing)"
                                .to_string(),
                        });
                    }
                }
                WarpGroupAction::SetMaxNRegInc { .. } => {
                    if has_dec {
                        if let Some(bid) = seen_barrier {
                            return Err(VerifyError::SetMaxNRegBarrierBetweenDecAndInc {
                                kernel,
                                wg_id: wg.id,
                                barrier_id: bid,
                                detail: "barrier sits between setmaxnreg.dec and setmaxnreg.inc"
                                    .to_string(),
                            });
                        }
                    }
                }
                WarpGroupAction::Work => {}
            }
        }
    }

    // 2. Full O(V + E) cycle check over the combined (wg, action) + shared-barrier + (dec -> inc) DAG.
    // Assign each action a node ID; unify shared BarrierSync(barrier_id) across WGs via a
    // single barrier rendezvous node so any cyclic barrier/reg dependency is detected.
    let mut node_count = 0usize;
    let mut action_nodes: Vec<Vec<usize>> = Vec::with_capacity(warp_groups.len());
    let mut dec_nodes = Vec::new();
    let mut inc_nodes = Vec::new();
    let mut barrier_nodes: HashMap<u32, usize> = HashMap::new();

    for wg in warp_groups {
        let mut ids = Vec::with_capacity(wg.actions.len());
        for action in &wg.actions {
            match *action {
                WarpGroupAction::BarrierSync { barrier_id } => {
                    let bid = *barrier_nodes.entry(barrier_id).or_insert_with(|| {
                        let id = node_count;
                        node_count += 1;
                        id
                    });
                    ids.push(bid);
                }
                WarpGroupAction::SetMaxNRegDec { .. } => {
                    let id = node_count;
                    node_count += 1;
                    dec_nodes.push(id);
                    ids.push(id);
                }
                WarpGroupAction::SetMaxNRegInc { .. } => {
                    let id = node_count;
                    node_count += 1;
                    inc_nodes.push(id);
                    ids.push(id);
                }
                WarpGroupAction::Work => {
                    let id = node_count;
                    node_count += 1;
                    ids.push(id);
                }
            }
        }
        action_nodes.push(ids);
    }

    let mut adj = vec![Vec::<usize>::new(); node_count];
    let mut indeg = vec![0usize; node_count];

    // Program order within each warp group.
    for ids in &action_nodes {
        for pair in ids.windows(2) {
            if pair[0] != pair[1] {
                adj[pair[0]].push(pair[1]);
                indeg[pair[1]] += 1;
            }
        }
    }
    // Hardware register-pool ordering: every dec happens-before every inc.
    for &d in &dec_nodes {
        for &i in &inc_nodes {
            adj[d].push(i);
            indeg[i] += 1;
        }
    }

    let mut q: Vec<usize> = (0..node_count).filter(|&i| indeg[i] == 0).collect();
    let mut visited = 0usize;
    while let Some(u) = q.pop() {
        visited += 1;
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push(v);
            }
        }
    }
    if visited != node_count {
        return Err(VerifyError::SetMaxNRegOrderingCycle {
            kernel,
            detail: "circular dependency between setmaxnreg.dec, setmaxnreg.inc, and warp-group barriers"
                .to_string(),
        });
    }

    Ok(())
}

// ============================================================================
// Pillar 3: mbarrier / Multi-Stage Pipeline Conservation DFA
// ============================================================================

/// Linear $O(|ops|)$ finite-state protocol DFA verifying an `mbarrier` async
/// ring pipeline (`init` dominance, `init` uniformity, `fence.proxy.async`,
/// static `expect_tx` byte conservation, lockstep `(stage, phase)` ring parity,
/// consumer SMEM read dominance, and `inval` lifetime).
pub fn verify_mbarrier_pipeline(
    kernel: StepNodeId,
    spec: &MbarrierPipelineSpec,
    block_threads: u32,
) -> Result<usize, VerifyError> {
    if spec.num_stages == 0 {
        return Err(VerifyError::MbarrierInvalidConfig {
            kernel,
            pipeline_id: spec.id,
            detail: "num_stages must be >= 1".to_string(),
        });
    }
    if spec.expected_arrive_count == 0 || spec.expected_arrive_count > block_threads {
        return Err(VerifyError::MbarrierInvalidConfig {
            kernel,
            pipeline_id: spec.id,
            detail: format!(
                "expected_arrive_count {} outside 1..={block_threads}",
                spec.expected_arrive_count
            ),
        });
    }
    if spec.initial_consumer_full_phase != 0 {
        return Err(VerifyError::MbarrierPhaseParityViolation {
            kernel,
            pipeline_id: spec.id,
            role: PipelineRole::Consumer,
            expected_stage: 0,
            expected_phase: 0,
            observed_stage: 0,
            observed_phase: spec.initial_consumer_full_phase,
        });
    }
    if spec.initial_producer_empty_phase != 1 {
        return Err(VerifyError::MbarrierPhaseParityViolation {
            kernel,
            pipeline_id: spec.id,
            role: PipelineRole::Producer,
            expected_stage: 0,
            expected_phase: 1,
            observed_stage: 0,
            observed_phase: spec.initial_producer_empty_phase,
        });
    }

    let n = spec.num_stages as usize;
    let mut initialized = vec![false; n];
    let mut invalidated = vec![false; n];
    let mut proxy_fenced = false;
    let mut expected_tx: Vec<Option<u32>> = vec![None; n];
    let mut tma_accum = vec![0u32; n];
    let mut consumer_waited_full = vec![false; n];

    let mut prod_stage: u8 = 0;
    let mut prod_phase: u8 = spec.initial_producer_empty_phase;
    let mut cons_stage: u8 = 0;
    let mut cons_phase: u8 = spec.initial_consumer_full_phase;

    let check_stage = |stage: u8| -> Result<usize, VerifyError> {
        if stage >= spec.num_stages {
            return Err(VerifyError::MbarrierStageOutOfRange {
                kernel,
                pipeline_id: spec.id,
                stage,
                num_stages: spec.num_stages,
            });
        }
        Ok(stage as usize)
    };

    for op in &spec.ops {
        match *op {
            MbarrierOp::Init {
                stage,
                arrive_count,
                uniformity,
            } => {
                if !uniformity.satisfies(Uniformity::CtaUniform) {
                    return Err(VerifyError::MbarrierNonUniformInit {
                        kernel,
                        pipeline_id: spec.id,
                        observed: uniformity,
                        required: Uniformity::CtaUniform,
                    });
                }
                if arrive_count != spec.expected_arrive_count {
                    return Err(VerifyError::MbarrierArriveCountMismatch {
                        kernel,
                        pipeline_id: spec.id,
                        observed: arrive_count,
                        expected: spec.expected_arrive_count,
                    });
                }
                match stage {
                    Some(s) => {
                        let idx = check_stage(s)?;
                        initialized[idx] = true;
                        invalidated[idx] = false;
                    }
                    None => {
                        initialized.fill(true);
                        invalidated.fill(false);
                    }
                }
                proxy_fenced = false;
            }
            MbarrierOp::ProxyFenceAsync => {
                proxy_fenced = true;
            }
            MbarrierOp::ExpectTx {
                stage,
                expect_bytes,
            } => {
                let idx = check_stage(stage)?;
                check_stage_live(
                    kernel,
                    spec.id,
                    stage,
                    initialized[idx],
                    invalidated[idx],
                    "expect_tx",
                )?;
                if let Some(prev_exp) = expected_tx[idx] {
                    if tma_accum[idx] != prev_exp {
                        return Err(VerifyError::MbarrierExpectTxMismatch {
                            kernel,
                            pipeline_id: spec.id,
                            stage,
                            expected_bytes: prev_exp,
                            actual_bytes: tma_accum[idx],
                        });
                    }
                }
                expected_tx[idx] = Some(expect_bytes);
                tma_accum[idx] = 0;
            }
            MbarrierOp::TmaLoad {
                stage,
                payload_bytes,
            } => {
                let idx = check_stage(stage)?;
                check_stage_live(
                    kernel,
                    spec.id,
                    stage,
                    initialized[idx],
                    invalidated[idx],
                    "tma_load",
                )?;
                if !proxy_fenced {
                    return Err(VerifyError::MbarrierMissingProxyFence {
                        kernel,
                        pipeline_id: spec.id,
                        stage,
                    });
                }
                if expected_tx[idx].is_none() {
                    return Err(VerifyError::MbarrierExpectTxMismatch {
                        kernel,
                        pipeline_id: spec.id,
                        stage,
                        expected_bytes: 0,
                        actual_bytes: payload_bytes,
                    });
                }
                tma_accum[idx] = tma_accum[idx].saturating_add(payload_bytes);
            }
            MbarrierOp::ConsumerWaitFull { stage, phase } => {
                let idx = check_stage(stage)?;
                check_stage_live(
                    kernel,
                    spec.id,
                    stage,
                    initialized[idx],
                    invalidated[idx],
                    "consumer_wait_full",
                )?;
                if stage != cons_stage || phase != cons_phase {
                    return Err(VerifyError::MbarrierPhaseParityViolation {
                        kernel,
                        pipeline_id: spec.id,
                        role: PipelineRole::Consumer,
                        expected_stage: cons_stage,
                        expected_phase: cons_phase,
                        observed_stage: stage,
                        observed_phase: phase,
                    });
                }
                if let Some(exp) = expected_tx[idx] {
                    if tma_accum[idx] != exp {
                        return Err(VerifyError::MbarrierExpectTxMismatch {
                            kernel,
                            pipeline_id: spec.id,
                            stage,
                            expected_bytes: exp,
                            actual_bytes: tma_accum[idx],
                        });
                    }
                    expected_tx[idx] = None;
                    tma_accum[idx] = 0;
                }
                consumer_waited_full[idx] = true;
            }
            MbarrierOp::ConsumerReadSmem { stage } => {
                let idx = check_stage(stage)?;
                check_stage_live(
                    kernel,
                    spec.id,
                    stage,
                    initialized[idx],
                    invalidated[idx],
                    "consumer_read_smem",
                )?;
                if !consumer_waited_full[idx] {
                    return Err(VerifyError::MbarrierReadBeforeWait {
                        kernel,
                        pipeline_id: spec.id,
                        stage,
                    });
                }
            }
            MbarrierOp::ConsumerArriveEmpty { stage } => {
                let idx = check_stage(stage)?;
                check_stage_live(
                    kernel,
                    spec.id,
                    stage,
                    initialized[idx],
                    invalidated[idx],
                    "consumer_arrive_empty",
                )?;
                consumer_waited_full[idx] = false;
            }
            MbarrierOp::ProducerWaitEmpty { stage, phase } => {
                let idx = check_stage(stage)?;
                check_stage_live(
                    kernel,
                    spec.id,
                    stage,
                    initialized[idx],
                    invalidated[idx],
                    "producer_wait_empty",
                )?;
                if stage != prod_stage || phase != prod_phase {
                    return Err(VerifyError::MbarrierPhaseParityViolation {
                        kernel,
                        pipeline_id: spec.id,
                        role: PipelineRole::Producer,
                        expected_stage: prod_stage,
                        expected_phase: prod_phase,
                        observed_stage: stage,
                        observed_phase: phase,
                    });
                }
            }
            MbarrierOp::AdvanceStage {
                role,
                next_stage,
                next_phase,
            } => {
                let (cur_stage, cur_phase) = match role {
                    PipelineRole::Producer => {
                        let idx = prod_stage as usize;
                        if let Some(exp) = expected_tx[idx] {
                            if tma_accum[idx] != exp {
                                return Err(VerifyError::MbarrierExpectTxMismatch {
                                    kernel,
                                    pipeline_id: spec.id,
                                    stage: prod_stage,
                                    expected_bytes: exp,
                                    actual_bytes: tma_accum[idx],
                                });
                            }
                            expected_tx[idx] = None;
                            tma_accum[idx] = 0;
                        }
                        (&mut prod_stage, &mut prod_phase)
                    }
                    PipelineRole::Consumer => (&mut cons_stage, &mut cons_phase),
                };
                let exp_stage = (*cur_stage + 1) % spec.num_stages;
                let exp_phase = *cur_phase ^ u8::from(exp_stage == 0);
                if next_stage != exp_stage || next_phase != exp_phase {
                    return Err(VerifyError::MbarrierPhaseParityViolation {
                        kernel,
                        pipeline_id: spec.id,
                        role,
                        expected_stage: exp_stage,
                        expected_phase: exp_phase,
                        observed_stage: next_stage,
                        observed_phase: next_phase,
                    });
                }
                *cur_stage = next_stage;
                *cur_phase = next_phase;
            }
            MbarrierOp::Invalidate { stage } => match stage {
                Some(s) => {
                    let idx = check_stage(s)?;
                    check_stage_live(
                        kernel,
                        spec.id,
                        s,
                        initialized[idx],
                        invalidated[idx],
                        "invalidate",
                    )?;
                    initialized[idx] = false;
                    invalidated[idx] = true;
                }
                None => {
                    for s in 0..spec.num_stages {
                        let idx = s as usize;
                        check_stage_live(
                            kernel,
                            spec.id,
                            s,
                            initialized[idx],
                            invalidated[idx],
                            "invalidate",
                        )?;
                    }
                    initialized.fill(false);
                    invalidated.fill(true);
                }
            },
        }
    }

    // Final tx-byte conservation check for any unconsumed stage.
    for s in 0..spec.num_stages {
        let idx = s as usize;
        if let Some(exp) = expected_tx[idx] {
            if tma_accum[idx] != exp {
                return Err(VerifyError::MbarrierExpectTxMismatch {
                    kernel,
                    pipeline_id: spec.id,
                    stage: s,
                    expected_bytes: exp,
                    actual_bytes: tma_accum[idx],
                });
            }
        }
    }

    Ok(spec.ops.len())
}

fn check_stage_live(
    kernel: StepNodeId,
    pipeline_id: u32,
    stage: u8,
    initialized: bool,
    invalidated: bool,
    op: &'static str,
) -> Result<(), VerifyError> {
    if invalidated {
        return Err(VerifyError::MbarrierUseAfterInvalidate {
            kernel,
            pipeline_id,
            stage,
            op,
        });
    }
    if !initialized {
        return Err(VerifyError::MbarrierWaitBeforeInit {
            kernel,
            pipeline_id,
            stage,
            op,
        });
    }
    Ok(())
}

// ============================================================================
// Pillar 4: Barrier-Interval SMEM/Global Race & Uniformity Structural Check
// ============================================================================

/// Effect-aware SSA and control-scope uniformities derived from a kernel's
/// `LoopIR` blocks.
#[derive(Clone, Debug, Default)]
pub struct KernelUniformityContext {
    pub val_u: HashMap<ValId, Uniformity>,
    pub scope_u: HashMap<ControlScopeId, Uniformity>,
}

/// Verifies a [`BarrierIntervalPlan`] for Rules B1–B3 (barrier uniformity and
/// participant counts), Rule A1 (zero inter-CTA spin-waits), and Faial-style
/// barrier-interval SMEM/Global data-race freedom.
pub fn verify_barrier_intervals(
    kernel: StepNodeId,
    plan: &BarrierIntervalPlan,
    subgroup_size: u32,
    block_threads: u32,
) -> Result<usize, VerifyError> {
    verify_barrier_intervals_with_uniformity(kernel, plan, subgroup_size, block_threads, None)
}

/// Verifies a [`BarrierIntervalPlan`] using effect-aware SSA and control-scope
/// uniformities derived from the kernel's `LoopIR` blocks.
pub fn verify_barrier_intervals_with_uniformity(
    kernel: StepNodeId,
    plan: &BarrierIntervalPlan,
    subgroup_size: u32,
    block_threads: u32,
    uniformity: Option<&KernelUniformityContext>,
) -> Result<usize, VerifyError> {
    let mut region_stack: Vec<Uniformity> = Vec::new();
    let mut current_interval: Vec<MemoryAccess> = Vec::new();
    let mut intervals_checked = 0usize;

    for op in &plan.ops {
        let current_u = region_stack
            .iter()
            .copied()
            .fold(Uniformity::GridUniform, Uniformity::join);

        match *op {
            IntervalOp::EnterRegion {
                predicate_uniformity,
            } => {
                region_stack.push(predicate_uniformity);
            }
            IntervalOp::EnterScope { scope } => {
                let u = uniformity
                    .and_then(|ctx| ctx.scope_u.get(&scope).copied())
                    .unwrap_or(Uniformity::LaneDivergent);
                region_stack.push(u);
            }
            IntervalOp::EnterValGuard { val } => {
                let u = uniformity
                    .and_then(|ctx| ctx.val_u.get(&val).copied())
                    .unwrap_or(Uniformity::LaneDivergent);
                region_stack.push(u);
            }
            IntervalOp::ExitRegion => {
                if region_stack.pop().is_none() {
                    return Err(VerifyError::UnbalancedControlRegion {
                        kernel,
                        detail: "ExitRegion without matching EnterRegion".to_string(),
                    });
                }
            }
            IntervalOp::AtomicSpinWait { tensor } => {
                return Err(VerifyError::InterCtaSpinWaitForbidden { kernel, tensor });
            }
            IntervalOp::Barrier { id, kind } => {
                let required = match kind {
                    BarrierKind::CtaSync => Uniformity::CtaUniform,
                    BarrierKind::SubgroupCollective => Uniformity::SubgroupUniform,
                    BarrierKind::WarpGroupNamed {
                        participant_warps,
                        expected_threads,
                    } => {
                        let computed = participant_warps.saturating_mul(subgroup_size);
                        if participant_warps == 0
                            || expected_threads != computed
                            || expected_threads > block_threads
                        {
                            return Err(VerifyError::BarrierParticipantCountMismatch {
                                kernel,
                                barrier_id: id,
                                expected_threads,
                                computed_threads: computed,
                                block_threads,
                            });
                        }
                        Uniformity::WarpGroupUniform
                    }
                };
                if !current_u.satisfies(required) {
                    return Err(VerifyError::DivergentBarrier {
                        kernel,
                        barrier_id: id,
                        kind,
                        observed: current_u,
                        required,
                    });
                }
                // CTA barrier closes the current interval cleanly.
                // WarpGroupNamed / SubgroupCollective only synchronize a subset of threads,
                // so CTA-wide unsynchronized accesses remain live across them!
                if matches!(kind, BarrierKind::CtaSync) {
                    check_interval_races(kernel, intervals_checked, &current_interval)?;
                    intervals_checked += 1;
                    current_interval.clear();
                }
            }
            IntervalOp::Access(access) => {
                current_interval.push(access);
            }
        }
    }

    if !region_stack.is_empty() {
        return Err(VerifyError::UnbalancedControlRegion {
            kernel,
            detail: format!("{} unclosed EnterRegion(s) at end of plan", region_stack.len()),
        });
    }

    check_interval_races(kernel, intervals_checked, &current_interval)?;
    intervals_checked += 1;

    Ok(intervals_checked)
}

fn is_conflicting_access_kind(a: AccessKind, b: AccessKind) -> bool {
    match (a, b) {
        (AccessKind::Read, AccessKind::Read) => false,
        (AccessKind::AtomicReadWrite, AccessKind::AtomicReadWrite) => false,
        _ => true,
    }
}

fn check_interval_races(
    kernel: StepNodeId,
    interval_idx: usize,
    accesses: &[MemoryAccess],
) -> Result<(), VerifyError> {
    if accesses.len() < 2 {
        return Ok(());
    }

    // Group by MemorySpace and sweep-line by byte_range.offset: O(k log k).
    let mut by_space: HashMap<MemorySpace, Vec<MemoryAccess>> = HashMap::new();
    for &acc in accesses {
        by_space.entry(acc.space).or_default().push(acc);
    }

    for (space, mut list) in by_space {
        if list.len() < 2 {
            continue;
        }
        list.sort_by_key(|a| (a.byte_range.offset, a.byte_range.end()));

        for i in 0..list.len() {
            let a = list[i];
            let a_end = a.byte_range.end();
            for &b in &list[i + 1..] {
                if b.byte_range.offset >= a_end {
                    break;
                }
                if !is_conflicting_access_kind(a.kind, b.kind) {
                    continue;
                }
                // Distinct pipeline stages (stage_p != stage_c) are provably disjoint.
                if let (Some(sa), Some(sb)) = (a.stage, b.stage) {
                    if sa != sb {
                        continue;
                    }
                }
                // Same-node provably thread-disjoint accesses do not race across threads.
                if a.owner == AccessOwner::ThreadDisjoint
                    && b.owner == AccessOwner::ThreadDisjoint
                    && a.node_idx == b.node_idx
                {
                    continue;
                }
                if let Some((overlap_offset, overlap_len)) =
                    a.byte_range.overlap_region(&b.byte_range)
                {
                    return Err(VerifyError::BarrierIntervalRace {
                        kernel,
                        interval_idx,
                        space,
                        first_node: a.node_idx,
                        second_node: b.node_idx,
                        first_kind: a.kind,
                        second_kind: b.kind,
                        overlap_offset,
                        overlap_len,
                    });
                }
            }
        }
    }

    Ok(())
}

/// Structural verification of a [`ScheduledGraph`]:
/// - `ResultEdge.consumers` bounds & acyclicity
/// - Unsynchronized SMEM output-interval overlap check across causally independent nodes
pub fn verify_scheduled_graph(
    kernel: StepNodeId,
    graph: &ScheduledGraph,
) -> Result<usize, VerifyError> {
    let n = graph.nodes.len();
    let mut adj = vec![Vec::<usize>::new(); n];
    let mut indeg = vec![0usize; n];
    let mut smem_outputs: Vec<MemoryAccess> = Vec::new();

    for (idx, node) in graph.nodes.iter().enumerate() {
        for edge in &node.outputs {
            for &c in &edge.consumers {
                if c >= n || c == idx {
                    return Err(VerifyError::ScheduledGraphInvalidConsumer {
                        kernel,
                        producer_node: idx,
                        consumer_node: c,
                        node_count: n,
                    });
                }
                adj[idx].push(c);
                indeg[c] += 1;
            }
            if let ValueResidency::Shared {
                smem_offset,
                layout,
            } = &edge.residency
            {
                let span = 1u64
                    .checked_shl(layout.out_bits() as u32)
                    .unwrap_or(u64::MAX)
                    .saturating_mul(4);
                smem_outputs.push(MemoryAccess {
                    node_idx: idx,
                    space: MemorySpace::shared(0),
                    kind: AccessKind::Write,
                    byte_range: ByteInterval::new(u64::from(*smem_offset), span),
                    stage: None,
                    owner: AccessOwner::CtaShared,
                });
            }
        }
    }

    // Kahn's DAG check over intra-kernel ResultEdges.
    let mut q: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut visited = 0usize;
    while let Some(u) = q.pop() {
        visited += 1;
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push(v);
            }
        }
    }
    if visited != n {
        return Err(VerifyError::ScheduledGraphCycle { kernel });
    }

    // Check overlapping SMEM writes strictly between causally unordered node pairs.
    for i in 0..smem_outputs.len() {
        for j in (i + 1)..smem_outputs.len() {
            let a = smem_outputs[i];
            let b = smem_outputs[j];
            if a.node_idx == b.node_idx {
                continue;
            }
            if !is_reachable(&adj, a.node_idx, b.node_idx)
                && !is_reachable(&adj, b.node_idx, a.node_idx)
            {
                if let Some((overlap_offset, overlap_len)) =
                    a.byte_range.overlap_region(&b.byte_range)
                {
                    return Err(VerifyError::BarrierIntervalRace {
                        kernel,
                        interval_idx: 0,
                        space: a.space,
                        first_node: a.node_idx,
                        second_node: b.node_idx,
                        first_kind: a.kind,
                        second_kind: b.kind,
                        overlap_offset,
                        overlap_len,
                    });
                }
            }
        }
    }

    Ok(1)
}

/// Resolve each scheduled `LoopIR` [`seismic_loop_ir::AxisId`] at positional index
/// `pos` into its [`Uniformity`] under `mapping`.
///
/// Positional indices in [`ExecutionMapping`] (`cta_axes`, `warp_axis`, `lane_axis`,
/// `worker_axis`, `simd_axis`) index into `parallel_axes`, never raw `AxisId(u32)`
/// numeric IDs.
pub fn resolve_axis_uniformities(
    parallel_axes: &[seismic_loop_ir::AxisId],
    mapping: ExecutionMapping,
) -> HashMap<seismic_loop_ir::AxisId, Uniformity> {
    let mut axis_u = HashMap::with_capacity(parallel_axes.len());
    for (pos, &axis_id) in parallel_axes.iter().enumerate() {
        let pos_u8 = u8::try_from(pos).ok();
        let u = match mapping {
            ExecutionMapping::GpuSimt {
                cta_axes,
                warp_axis,
                lane_axis,
            } => {
                if pos_u8 == Some(lane_axis) {
                    Uniformity::LaneDivergent
                } else if pos_u8 == Some(warp_axis) {
                    Uniformity::SubgroupUniform
                } else if pos_u8.is_some_and(|p| cta_axes.contains(&p)) {
                    Uniformity::CtaUniform
                } else {
                    // Fail closed on unmatched axes: an axis not bound to CTA/warp
                    // coordinates may vary per lane.
                    Uniformity::LaneDivergent
                }
            }
            ExecutionMapping::CpuSimd {
                worker_axis,
                simd_axis,
                ..
            } => {
                if pos_u8 == Some(simd_axis) {
                    Uniformity::LaneDivergent
                } else if pos_u8 == Some(worker_axis) {
                    Uniformity::CtaUniform
                } else {
                    // Fail closed on unmatched axes.
                    Uniformity::LaneDivergent
                }
            }
        };
        axis_u.insert(axis_id, u);
    }
    axis_u
}

/// Compute the uniformity of every SSA [`ValId`] defined in a [`Block`] under
/// an [`ExecutionMapping`] and its scheduled parallel [`seismic_loop_ir::AxisId`]
/// bindings.
pub fn block_value_uniformities(
    block: &Block,
    parallel_axes: &[seismic_loop_ir::AxisId],
    mapping: ExecutionMapping,
) -> HashMap<ValId, Uniformity> {
    let mut axis_u = resolve_axis_uniformities(parallel_axes, mapping);
    let mut val_u = HashMap::new();
    let mut scope_u = HashMap::new();
    for param in &block.params {
        if let RegionParam::Scalar(vid, _) = param {
            val_u.insert(*vid, Uniformity::GridUniform);
        }
    }
    analyze_block_uniformity(
        block,
        &mut axis_u,
        Uniformity::GridUniform,
        &mut val_u,
        &mut scope_u,
    );
    val_u
}

/// Derive effect-aware SSA value and control-scope uniformities across every
/// structured `LoopIR` block inside a [`ScheduledKernel`].
pub fn analyze_kernel_uniformity(kernel: &ScheduledKernel) -> KernelUniformityContext {
    let mut ctx = KernelUniformityContext::default();
    for node in &kernel.graph().nodes {
        let block = match &node.kind {
            ScheduledNodeKind::ControlOrScalar { block } => block,
            ScheduledNodeKind::PartitionedReduce { merge, .. } => &merge.combine_block,
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
            | ScheduledNodeKind::Contract { .. }
            | ScheduledNodeKind::ChunkedWy { .. }
            | ScheduledNodeKind::MatrixChunkedWy { .. }
            | ScheduledNodeKind::PreQuantizeActI8 { .. } => continue,
        };
        let mut parallel_axes = Vec::new();
        collect_parallel_axes(block, &mut parallel_axes);
        let mut axis_u = resolve_axis_uniformities(&parallel_axes, node.mapping);
        for (axis, binding) in &kernel.coordinate_map().bindings {
            let u = match binding {
                crate::AxisBinding::CtaDirect { .. }
                | crate::AxisBinding::CtaLinearized { .. }
                | crate::AxisBinding::CtaGridStrided { .. }
                | crate::AxisBinding::SplitPartition { .. }
                | crate::AxisBinding::SequentialTiled { .. }
                | crate::AxisBinding::SequentialExact { .. } => Uniformity::CtaUniform,
                crate::AxisBinding::WarpTiled { .. } => Uniformity::SubgroupUniform,
                crate::AxisBinding::CtaTiled { .. }
                | crate::AxisBinding::LaneStrided { .. }
                | crate::AxisBinding::ThreadStrided { .. } => Uniformity::LaneDivergent,
            };
            axis_u
                .entry(*axis)
                .and_modify(|prev| *prev = prev.join(u))
                .or_insert(u);
        }
        let mut val_u = HashMap::new();
        let mut scope_u = HashMap::new();
        for param in &block.params {
            if let RegionParam::Scalar(vid, _) = param {
                val_u.insert(*vid, Uniformity::GridUniform);
            }
        }
        analyze_block_uniformity(
            block,
            &mut axis_u,
            Uniformity::GridUniform,
            &mut val_u,
            &mut scope_u,
        );
        for (k, v) in val_u {
            ctx.val_u
                .entry(k)
                .and_modify(|u| *u = u.join(v))
                .or_insert(v);
        }
        for (k, v) in scope_u {
            ctx.scope_u
                .entry(k)
                .and_modify(|u| *u = u.join(v))
                .or_insert(v);
        }
    }
    ctx
}

fn collect_parallel_axes(block: &Block, out: &mut Vec<AxisId>) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For {
                axis,
                parallel,
                body,
                ..
            } => {
                if *parallel && !out.contains(axis) {
                    out.push(*axis);
                }
                collect_parallel_axes(body, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_parallel_axes(then_block, out);
                collect_parallel_axes(else_block, out);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_parallel_axes(cond_block, out);
                collect_parallel_axes(body, out);
            }
            _ => {}
        }
    }
}

/// Evaluate the uniformity of a [`PureExpr`] under resolved axis uniformities
/// and known SSA value uniformities.
///
/// Unknown `ValId`s and unbound `AxisId`s fail closed to
/// [`Uniformity::LaneDivergent`] so missing bindings can never be mistaken for
/// grid-uniform values.
pub fn expr_uniformity(
    expr: &PureExpr,
    axis_u: &HashMap<seismic_loop_ir::AxisId, Uniformity>,
    val_u: &HashMap<ValId, Uniformity>,
) -> Uniformity {
    match expr {
        PureExpr::Const(_) | PureExpr::Extent { .. } => Uniformity::GridUniform,
        PureExpr::Val(v) => val_u.get(v).copied().unwrap_or(Uniformity::LaneDivergent),
        PureExpr::Axis(ax) => axis_uniformity(*ax, axis_u),
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => expr_uniformity(arg, axis_u, val_u),
        PureExpr::Binary { lhs, rhs, .. } => {
            expr_uniformity(lhs, axis_u, val_u).join(expr_uniformity(rhs, axis_u, val_u))
        }
        PureExpr::Fma { a, b, c, .. } => expr_uniformity(a, axis_u, val_u)
            .join(expr_uniformity(b, axis_u, val_u))
            .join(expr_uniformity(c, axis_u, val_u)),
        PureExpr::Math { args, .. } => args.iter().fold(Uniformity::GridUniform, |acc, a| {
            acc.join(expr_uniformity(a, axis_u, val_u))
        }),
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => expr_uniformity(cond, axis_u, val_u)
            .join(expr_uniformity(then_val, axis_u, val_u))
            .join(expr_uniformity(else_val, axis_u, val_u)),
    }
}

fn axis_uniformity(
    axis_id: seismic_loop_ir::AxisId,
    axis_u: &HashMap<seismic_loop_ir::AxisId, Uniformity>,
) -> Uniformity {
    axis_u
        .get(&axis_id)
        .copied()
        .unwrap_or(Uniformity::LaneDivergent)
}

fn sym_uniformity(
    sym: &SymExpr,
    axis_u: &HashMap<seismic_loop_ir::AxisId, Uniformity>,
    val_u: &HashMap<ValId, Uniformity>,
) -> Uniformity {
    match sym {
        SymExpr::Const(_) | SymExpr::Extent { .. } => Uniformity::GridUniform,
        SymExpr::Param(v) => val_u.get(v).copied().unwrap_or(Uniformity::LaneDivergent),
        SymExpr::Axis(ax) => axis_uniformity(*ax, axis_u),
        SymExpr::Add(a, b)
        | SymExpr::Sub(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::FloorDiv(a, b)
        | SymExpr::CeilDiv(a, b)
        | SymExpr::Max(a, b)
        | SymExpr::Min(a, b) => {
            sym_uniformity(a, axis_u, val_u).join(sym_uniformity(b, axis_u, val_u))
        }
    }
}

fn region_value_uniformity(
    rv: &RegionValue,
    axis_u: &HashMap<AxisId, Uniformity>,
    val_u: &HashMap<ValId, Uniformity>,
) -> Uniformity {
    match rv {
        RegionValue::Scalar(expr, _) => expr_uniformity(expr, axis_u, val_u),
        RegionValue::Tensor(_) => Uniformity::GridUniform,
        RegionValue::Tuple(items) => items.iter().fold(Uniformity::GridUniform, |acc, item| {
            acc.join(region_value_uniformity(item, axis_u, val_u))
        }),
    }
}

fn analyze_block_uniformity(
    block: &Block,
    axis_u: &mut HashMap<AxisId, Uniformity>,
    enclosing: Uniformity,
    val_u: &mut HashMap<ValId, Uniformity>,
    scope_u: &mut HashMap<ControlScopeId, Uniformity>,
) {
    scope_u
        .entry(block.scope)
        .and_modify(|u| *u = u.join(enclosing))
        .or_insert(enclosing);

    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                let u = enclosing.join(expr_uniformity(expr, axis_u, val_u));
                val_u.insert(*dst, u);
            }
            Stmt::DivRem { dst, lhs, rhs, .. } => {
                let u = enclosing
                    .join(expr_uniformity(lhs, axis_u, val_u))
                    .join(expr_uniformity(rhs, axis_u, val_u));
                val_u.insert(*dst, u);
            }
            Stmt::Load { dst, indices, .. } => {
                let idx_u = indices.iter().fold(enclosing, |acc, idx| {
                    acc.join(expr_uniformity(idx, axis_u, val_u))
                });
                val_u.insert(*dst, idx_u);
            }
            Stmt::Atomic { dst_val, .. } => {
                // Effect-aware uniformity: atomic RMW / concurrent atomic operations
                // yield lane-distinct old values even when address and arguments are
                // grid-uniform (e.g. `atomicAdd(counter, 1)`).
                val_u.insert(*dst_val, Uniformity::LaneDivergent);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let branch_u = enclosing.join(expr_uniformity(cond, axis_u, val_u));
                analyze_block_uniformity(then_block, axis_u, branch_u, val_u, scope_u);
                analyze_block_uniformity(else_block, axis_u, branch_u, val_u, scope_u);
                for (param, then_val, else_val) in joins {
                    if let RegionParam::Scalar(dst, _) = param {
                        let u = branch_u
                            .join(region_value_uniformity(then_val, axis_u, val_u))
                            .join(region_value_uniformity(else_val, axis_u, val_u));
                        val_u.insert(*dst, u);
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
                let loop_u = enclosing
                    .join(sym_uniformity(start, axis_u, val_u))
                    .join(sym_uniformity(end, axis_u, val_u))
                    .join(sym_uniformity(step, axis_u, val_u));
                let inserted_sequential_axis = if !axis_u.contains_key(axis) {
                    axis_u.insert(*axis, loop_u);
                    true
                } else {
                    false
                };
                for (cv, _, init, _) in carries {
                    let cu = loop_u.join(expr_uniformity(init, axis_u, val_u));
                    val_u.insert(*cv, cu);
                }
                // Iterate loop-carry uniformities to a fixed point so divergent
                // back-edges propagate back into the carry and loop body.
                loop {
                    analyze_block_uniformity(body, axis_u, loop_u, val_u, scope_u);
                    let mut changed = false;
                    for (cv, _, _, next) in carries {
                        let prev = val_u.get(cv).copied().unwrap_or(Uniformity::LaneDivergent);
                        let next_u = prev.join(loop_u).join(expr_uniformity(next, axis_u, val_u));
                        if next_u != prev {
                            val_u.insert(*cv, next_u);
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                if inserted_sequential_axis {
                    axis_u.remove(axis);
                }
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                for (cv, _, init, _) in carries {
                    let cu = enclosing.join(expr_uniformity(init, axis_u, val_u));
                    val_u.insert(*cv, cu);
                }
                let mut cond_enclosing = enclosing;
                let mut prev_loop_u = enclosing;
                loop {
                    analyze_block_uniformity(cond_block, axis_u, cond_enclosing, val_u, scope_u);
                    let loop_u = prev_loop_u
                        .join(cond_enclosing)
                        .join(expr_uniformity(cond, axis_u, val_u));
                    analyze_block_uniformity(body, axis_u, loop_u, val_u, scope_u);
                    let mut changed = loop_u != prev_loop_u;
                    prev_loop_u = loop_u;
                    if cond_enclosing != loop_u {
                        cond_enclosing = cond_enclosing.join(loop_u);
                        changed = true;
                    }
                    for (cv, _, _, next) in carries {
                        let prev = val_u.get(cv).copied().unwrap_or(Uniformity::LaneDivergent);
                        let next_u = prev.join(loop_u).join(expr_uniformity(next, axis_u, val_u));
                        if next_u != prev {
                            val_u.insert(*cv, next_u);
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
            Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
}

/// One CTA-local SMEM allocation actually emitted by backend codegen for a
/// sealed kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EmittedSmemAlloc {
    pub id: String,
    pub byte_offset: u32,
    pub byte_len: u32,
}

/// One synchronization barrier/fence actually emitted by backend codegen.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EmittedSyncEvent {
    /// Phase ordinal at which this barrier/fence executes.
    pub phase: u32,
    /// Hardware scope of the emitted barrier/fence.
    pub scope: crate::scratch::DerivedFenceScope,
    /// True iff the barrier executes under uniform control flow for its scope.
    pub uniform: bool,
}

/// Structured emitted storage and synchronization facts extracted from backend
/// codegen for independent bijection verification against [`SealedKernelRecipe`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmittedKernelFacts {
    pub total_emitted_smem_bytes: u32,
    pub emitted_allocs: Vec<EmittedSmemAlloc>,
    pub emitted_syncs: Vec<EmittedSyncEvent>,
}

const fn emitted_scope_rank(scope: crate::scratch::DerivedFenceScope) -> u8 {
    match scope {
        crate::scratch::DerivedFenceScope::Subgroup => 0,
        crate::scratch::DerivedFenceScope::Threadgroup => 1,
        crate::scratch::DerivedFenceScope::Device => 2,
    }
}

/// Independent emitted bijection verifier for a resolved [`ScheduledKernel`].
///
/// Fails closed if:
/// - `kernel.resolved_alternative()` or `kernel.local_layout()` is missing,
/// - `emitted.total_emitted_smem_bytes` does not match `local_layout.total_smem_bytes`
///   or exceeds `kernel.budget().smem_bytes`,
/// - emitted SMEM allocations do not form an exact `(id, byte_offset, byte_len)`
///   bijection with the planned non-zero SMEM allocations in `local_layout`,
/// - any planned allocation violates alignment, bounds, or carries `CrossCtaGlobal`, or
/// - any required [`DerivedFence`] `(after_phase, before_phase, scope)` is not
///   discharged by at least one **uniform** [`EmittedSyncEvent`] in the required
///   phase interval with `emitted.scope >= required.scope` (one valid barrier may
///   discharge multiple edges).
pub fn verify_sealed_kernel_bijection(
    kernel: &ScheduledKernel,
    emitted: &EmittedKernelFacts,
) -> Result<(), String> {
    let alt = kernel.resolved_alternative().ok_or_else(|| {
        "ScheduledKernel has no resolved_alternative; cannot verify sealed bijection".to_string()
    })?;
    let local_layout = kernel.local_layout().ok_or_else(|| {
        "ScheduledKernel has no local_layout; cannot verify sealed bijection".to_string()
    })?;
    let label = alt.diagnostic_label;

    let planned_smem = local_layout.total_smem_bytes;
    let budget_smem = kernel.budget().smem_bytes;
    if planned_smem > budget_smem {
        return Err(format!(
            "sealed kernel '{label}' local_layout.total_smem_bytes ({planned_smem} B) exceeds kernel budget.smem_bytes ({budget_smem} B)"
        ));
    }
    if emitted.total_emitted_smem_bytes != planned_smem {
        return Err(format!(
            "sealed kernel '{label}' total_emitted_smem_bytes ({} B) does not match sealed local_layout.total_smem_bytes ({planned_smem} B)",
            emitted.total_emitted_smem_bytes
        ));
    }

    // Build planned SMEM map (non-zero allocations only; LaneSsa has byte_len == 0).
    let mut planned_map: HashMap<&str, (u32, u32)> = HashMap::new();
    for alloc in &local_layout.allocations {
        if alloc.participant == crate::scratch::ParticipantKind::CrossCtaGlobal {
            return Err(format!(
                "sealed kernel '{label}' local_layout contains forbidden CrossCtaGlobal allocation '{}'",
                alloc.id
            ));
        }
        if alloc.byte_len > 0 {
            if alloc.align_bytes == 0 || !alloc.align_bytes.is_power_of_two() {
                return Err(format!(
                    "sealed kernel '{label}' allocation '{}' has invalid align_bytes ({})",
                    alloc.id, alloc.align_bytes
                ));
            }
            if alloc.byte_offset % alloc.align_bytes != 0 {
                return Err(format!(
                    "sealed kernel '{label}' allocation '{}' byte_offset ({}) is not aligned to {} B",
                    alloc.id, alloc.byte_offset, alloc.align_bytes
                ));
            }
            let end = alloc.byte_offset.checked_add(alloc.byte_len).ok_or_else(|| {
                format!(
                    "sealed kernel '{label}' allocation '{}' byte range overflows u32",
                    alloc.id
                )
            })?;
            if end > planned_smem {
                return Err(format!(
                    "sealed kernel '{label}' allocation '{}' end ({end} B) exceeds total_smem_bytes ({planned_smem} B)",
                    alloc.id
                ));
            }
            if planned_map
                .insert(alloc.id.as_str(), (alloc.byte_offset, alloc.byte_len))
                .is_some()
            {
                return Err(format!(
                    "sealed kernel '{label}' has duplicate planned allocation id '{}'",
                    alloc.id
                ));
            }
        }
    }

    // Verify exact (id, byte_offset, byte_len) bijection against emitted_allocs.
    let mut emitted_map: HashMap<&str, (u32, u32)> = HashMap::new();
    for ea in &emitted.emitted_allocs {
        if emitted_map
            .insert(ea.id.as_str(), (ea.byte_offset, ea.byte_len))
            .is_some()
        {
            return Err(format!(
                "sealed kernel '{label}' has duplicate emitted allocation id '{}'",
                ea.id
            ));
        }
        match planned_map.get(ea.id.as_str()) {
            None => {
                if ea.byte_len > 0 {
                    return Err(format!(
                        "sealed kernel '{label}' emitted unbudgeted SMEM allocation '{}' ([{}..+{})) not in sealed local_layout",
                        ea.id, ea.byte_offset, ea.byte_len
                    ));
                }
            }
            Some(&(p_off, p_len)) => {
                if ea.byte_offset != p_off || ea.byte_len != p_len {
                    return Err(format!(
                        "sealed kernel '{label}' SMEM bijection mismatch for '{}': emitted [{}..+{}) != planned [{}..+{})",
                        ea.id, ea.byte_offset, ea.byte_len, p_off, p_len
                    ));
                }
            }
        }
    }
    for (&pid, &(p_off, p_len)) in &planned_map {
        if !emitted_map.contains_key(pid) {
            return Err(format!(
                "sealed kernel '{label}' missing emitted SMEM allocation '{}' (planned [{}..+{}))",
                pid, p_off, p_len
            ));
        }
    }

    // Verify every required DerivedFence is discharged by at least one uniform
    // EmittedSyncEvent in the required phase interval with sufficient scope.
    for fence in kernel.derived_fences() {
        let discharged = emitted.emitted_syncs.iter().any(|sync| {
            if !sync.uniform {
                return false;
            }
            if emitted_scope_rank(sync.scope) < emitted_scope_rank(fence.scope) {
                return false;
            }
            if fence.after_phase <= fence.before_phase {
                sync.phase >= fence.after_phase && sync.phase <= fence.before_phase
            } else {
                // Backedge fence: latch after `after_phase` or header before `before_phase`.
                sync.phase >= fence.after_phase || sync.phase <= fence.before_phase
            }
        });
        if !discharged {
            return Err(format!(
                "sealed kernel '{label}' missing uniform {:?} barrier discharging DerivedFence({} -> {}): {}",
                fence.scope, fence.after_phase, fence.before_phase, fence.reason
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{AxisId, ControlScopeId, StmtId, WorkDomainId};

    #[test]
    fn axis_uniformity_resolves_parallel_binding_and_loop_scope_not_raw_id() {
        // Positional warp_axis=0, lane_axis=1, cta_axes=[2, 3, 4].
        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [2, 3, 4],
            warp_axis: 0,
            lane_axis: 1,
        };
        // Global AxisId(0) is bound to CTA position 2, NOT warp_axis=0!
        // Global AxisId(10) is warp_axis=0; AxisId(11) is lane_axis=1.
        let parallel_axes = [AxisId(10), AxisId(11), AxisId(0)];
        let axis_u = resolve_axis_uniformities(&parallel_axes, mapping);
        let val_u = HashMap::new();

        assert_eq!(
            expr_uniformity(&PureExpr::Axis(AxisId(0)), &axis_u, &val_u),
            Uniformity::CtaUniform,
            "AxisId(0) bound to CTA position 2 must not be misclassified as warp_axis=0"
        );
        assert_eq!(
            expr_uniformity(&PureExpr::Axis(AxisId(10)), &axis_u, &val_u),
            Uniformity::SubgroupUniform
        );
        assert_eq!(
            expr_uniformity(&PureExpr::Axis(AxisId(11)), &axis_u, &val_u),
            Uniformity::LaneDivergent
        );
        // Unbound AxisId(99) fails closed to LaneDivergent.
        assert_eq!(
            expr_uniformity(&PureExpr::Axis(AxisId(99)), &axis_u, &val_u),
            Uniformity::LaneDivergent
        );

        // Sequential loop whose AxisId is AxisId(1) (collides with positional lane_axis=1):
        // inside the loop body, its uniformity must come from the loop bounds (GridUniform),
        // not positional lane_axis=1.
        let block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                Stmt::For {
                    axis: AxisId(1),
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(64),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::Let {
                                dst: ValId(7),
                                expr: PureExpr::Axis(AxisId(1)),
                                dtype: DType::I32,
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    domain: WorkDomainId(0),
                },
            )],
            yields: vec![],
                        local_scratches: Vec::new(),
        };
        let computed = block_value_uniformities(&block, &parallel_axes, mapping);
        assert_eq!(
            computed.get(&ValId(7)).copied(),
            Some(Uniformity::GridUniform),
            "sequential For axis AxisId(1) must not be misclassified as positional lane_axis=1"
        );
    }

    #[test]
    fn unknown_val_id_fails_closed_to_lane_divergent() {
        let axis_u = HashMap::new();
        let val_u = HashMap::new();
        assert_eq!(
            expr_uniformity(&PureExpr::Val(ValId(42)), &axis_u, &val_u),
            Uniformity::LaneDivergent,
            "unknown ValId must never default to GridUniform"
        );
        assert_eq!(
            sym_uniformity(&SymExpr::Param(ValId(42)), &axis_u, &val_u),
            Uniformity::LaneDivergent,
            "unknown SymExpr::Param must never default to GridUniform"
        );
    }

    fn make_test_device_spec(max_smem_bytes_per_cta: u32) -> DeviceSpec {
        use seismic_operand::recipe::{StorageCapabilities, SubgroupContract, SubgroupOps};
        use seismic_operand::{
            DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, HostNode,
            OnChipHierarchySpec, PhysicalIdentity,
        };
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x33; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots: Vec::new(),
                storage: StorageCapabilities {
                    workgroup_16bit: true,
                    native_shared_load_width_bytes: 16,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta,
                max_static_smem_bytes_per_cta: max_smem_bytes_per_cta.min(48 * 1024),
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [i32::MAX as u32, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec {
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..64).collect(),
                ..OnChipHierarchySpec::default()
            },
        )
        .unwrap()
    }

    fn make_step_graph_with_block(
        block: Block,
        mapping: ExecutionMapping,
        barrier_plan: BarrierIntervalPlan,
    ) -> (StepGraph, DeviceSpec) {
        use crate::{DispatchGrid, ResourceBudget, ScheduledNode};
        let target = make_test_device_spec(99 * 1024);
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ControlOrScalar { block },
                mapping,
                outputs: vec![],
            }],
        };
        let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
        let block = [32, 1, 1];
        let coordinate_map = crate::LogicalParticipantMap::from_scheduled_graph(
            &graph,
            grid.clone(),
            block,
            32,
            None,
        )
        .to_coordinate_map();
        let kernel = ScheduledKernel {
            graph,
            grid,
            block,
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol {
                barrier_plan: Some(barrier_plan),
                ..KernelSyncProtocol::default()
            },
            multi_row_warp_mapping: None,
            coordinate_map,
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        let step_graph = StepGraph {
            nodes: vec![StepNode::Kernel(kernel)],
            edges: vec![],
        };
        (step_graph, target)
    }

    #[test]
    fn atomic_add_guarded_barrier_is_rejected_as_divergent() {
        use seismic_lang::intrinsics::AtomicOp;
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{MemoryOrdering, PureBinaryOp, SyncScope};

        let old_val = ValId(1);
        let then_scope = ControlScopeId(10);
        let else_scope = ControlScopeId(11);
        let block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(0),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(0),
                        dst_val: old_val,
                        op: AtomicOp::Add,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        args: vec![PureExpr::Const(ReferenceScalar::I32(1))],
                        ordering: MemoryOrdering::Relaxed,
                        scope: SyncScope::Device,
                        dtype: DType::I32,
                        slot_view: None,
                    },
                ),
                (
                    StmtId(1),
                    Stmt::If {
                        cond: PureExpr::Binary {
                            op: PureBinaryOp::Eq,
                            lhs: Box::new(PureExpr::Val(old_val)),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(0))),
                            dtype: DType::Bool,
                        },
                        then_block: Block {
                            scope: then_scope,
                            domain: WorkDomainId(0),
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                        else_block: Block {
                            scope: else_scope,
                            domain: WorkDomainId(0),
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: Vec::new(),
                        },
                        joins: vec![],
                    },
                ),
            ],
            yields: vec![],
                            local_scratches: Vec::new(),
        };

        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 3,
            lane_axis: 4,
        };
        let plan = BarrierIntervalPlan {
            ops: vec![
                IntervalOp::EnterScope { scope: then_scope },
                IntervalOp::Barrier {
                    id: 1,
                    kind: BarrierKind::CtaSync,
                },
                IntervalOp::ExitRegion,
            ],
        };
        let (sg, target) = make_step_graph_with_block(block, mapping, plan);
        let err = verify_step_graph(&sg, &target)
            .expect_err("barrier guarded by atomicAdd old == 0 must be rejected as divergent");
        assert!(
            matches!(
                err,
                VerifyError::DivergentBarrier {
                    barrier_id: 1,
                    kind: BarrierKind::CtaSync,
                    observed: Uniformity::LaneDivergent,
                    required: Uniformity::CtaUniform,
                    ..
                }
            ),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn divergent_carry_backedge_guarded_barrier_is_rejected_as_divergent() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::PureBinaryOp;

        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 3,
            lane_axis: 4,
        };
        let lane_axis = AxisId(14);
        let carry_val = ValId(5);
        let guarded_scope = ControlScopeId(20);

        let build_loop_block = |carry_next: PureExpr| Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(0),
                // Parallel outer axes 10..=14 so positional index 4 (`lane_axis`) maps to lane_axis=4.
                Stmt::For {
                    domain: WorkDomainId(0),
                    axis: AxisId(10),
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
                            StmtId(1),
                            Stmt::For {
                                domain: WorkDomainId(0),
                                axis: AxisId(11),
                                start: SymExpr::Const(0),
                                end: SymExpr::Const(1),
                                step: SymExpr::Const(1),
                                parallel: true,
                                carries: vec![],
                                body: Block {
                                    scope: ControlScopeId(2),
                                    domain: WorkDomainId(0),
                                    params: vec![],
                                    stmts: vec![(
                                        StmtId(2),
                                        Stmt::For {
                                            domain: WorkDomainId(0),
                                            axis: AxisId(12),
                                            start: SymExpr::Const(0),
                                            end: SymExpr::Const(1),
                                            step: SymExpr::Const(1),
                                            parallel: true,
                                            carries: vec![],
                                            body: Block {
                                                scope: ControlScopeId(3),
                                                domain: WorkDomainId(0),
                                                params: vec![],
                                                stmts: vec![(
                                                    StmtId(3),
                                                    Stmt::For {
                                                        domain: WorkDomainId(0),
                                                        axis: AxisId(13),
                                                        start: SymExpr::Const(0),
                                                        end: SymExpr::Const(1),
                                                        step: SymExpr::Const(1),
                                                        parallel: true,
                                                        carries: vec![],
                                                        body: Block {
                                                            scope: ControlScopeId(4),
                                                            domain: WorkDomainId(0),
                                                            params: vec![],
                                                            stmts: vec![(
                                                                StmtId(4),
                                                                Stmt::For {
                                                                    domain: WorkDomainId(0),
                                                                    axis: lane_axis,
                                                                    start: SymExpr::Const(0),
                                                                    end: SymExpr::Const(32),
                                                                    step: SymExpr::Const(1),
                                                                    parallel: true,
                                                                    carries: vec![],
                                                                    body: Block {
                                                                        scope: ControlScopeId(5),
                                                                        domain: WorkDomainId(0),
                                                                        params: vec![],
                                                                        stmts: vec![(
                                                                            StmtId(5),
                                                                            Stmt::For {
                                                                                domain: WorkDomainId(0),
                                                                                axis: AxisId(99),
                                                                                start: SymExpr::Const(0),
                                                                                end: SymExpr::Const(4),
                                                                                step: SymExpr::Const(1),
                                                                                parallel: false,
                                                                                carries: vec![(
                                                                                    carry_val,
                                                                                    DType::I32,
                                                                                    PureExpr::Const(
                                                                                        ReferenceScalar::I32(0),
                                                                                    ),
                                                                                    carry_next,
                                                                                )],
                                                                                body: Block {
                                                                                    scope: ControlScopeId(6),
                                                                                    domain: WorkDomainId(0),
                                                                                    params: vec![],
                                                                                    stmts: vec![(
                                                                                        StmtId(6),
                                                                                        Stmt::If {
                                                                                            cond: PureExpr::Binary {
                                                                                                op: PureBinaryOp::Eq,
                                                                                                lhs: Box::new(PureExpr::Val(carry_val)),
                                                                                                rhs: Box::new(PureExpr::Const(
                                                                                                    ReferenceScalar::I32(0),
                                                                                                )),
                                                                                                dtype: DType::Bool,
                                                                                            },
                                                                                            then_block: Block {
                                                                                                scope: guarded_scope,
                                                                                                domain: WorkDomainId(0),
                                                                                                params: vec![],
                                                                                                stmts: vec![],
                                                                                                yields: vec![],
                                                                                                local_scratches: Vec::new(),
                                                                                            },
                                                                                            else_block: Block {
                                                                                                scope: ControlScopeId(21),
                                                                                                domain: WorkDomainId(0),
                                                                                                params: vec![],
                                                                                                stmts: vec![],
                                                                                                yields: vec![],
                                                                                                local_scratches: Vec::new(),
                                                                                            },
                                                                                            joins: vec![],
                                                                                        },
                                                                                    )],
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

        let plan = BarrierIntervalPlan {
            ops: vec![
                IntervalOp::EnterScope {
                    scope: guarded_scope,
                },
                IntervalOp::Barrier {
                    id: 2,
                    kind: BarrierKind::CtaSync,
                },
                IntervalOp::ExitRegion,
            ],
        };

        // 1. Divergent back-edge (`carry_next = Axis(lane_axis)`): carry starts uniform (0),
        //    becomes LaneDivergent via fixed-point iteration -> barrier MUST be rejected!
        let (sg_div, target) =
            make_step_graph_with_block(build_loop_block(PureExpr::Axis(lane_axis)), mapping, plan.clone());
        let err = verify_step_graph(&sg_div, &target).expect_err(
            "barrier guarded by carry with uniform init and lane-divergent back-edge must be rejected",
        );
        assert!(
            matches!(
                err,
                VerifyError::DivergentBarrier {
                    barrier_id: 2,
                    kind: BarrierKind::CtaSync,
                    observed: Uniformity::LaneDivergent,
                    required: Uniformity::CtaUniform,
                    ..
                }
            ),
            "unexpected error: {err:?}"
        );

        // 2. Uniform back-edge (`carry_next = carry + 1`): fixed-point stabilizes at GridUniform
        //    -> barrier is accepted!
        let uniform_next = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(PureExpr::Val(carry_val)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::I32(1))),
            dtype: DType::I32,
        };
        let (sg_uni, target) =
            make_step_graph_with_block(build_loop_block(uniform_next), mapping, plan);
        verify_step_graph(&sg_uni, &target)
            .expect("barrier guarded by purely uniform carry must pass");
    }

    #[test]
    fn verify_step_graph_rejects_contradictory_eopo_slots_across_fused_nodes() {
        use crate::{
            AxisBinding, DispatchGrid, ExecutionMapping, GpuAxisDim, KernelSyncProtocol,
            ResourceBudget, RootExecutionMode, ScheduledCoordinateMap, ScheduledGraph,
            ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepGraph, StepNode,
        };
        use seismic_loop_ir::{AxisId, SymExpr, WorkDomainId};

        let target = make_test_device_spec(64 * 1024);
        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        };
        // Node 0: [a=0, b=1], Node 1: [b=1, c=2] on a 4x4 grid.
        let graph = ScheduledGraph {
            nodes: vec![
                ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![0, 1],
                    },
                    mapping,
                    outputs: vec![],
                },
                ScheduledNode {
                    work_domains: vec![WorkDomainId(1)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![1, 2],
                    },
                    mapping,
                    outputs: vec![],
                },
            ],
        };
        let grid = DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(4), SymExpr::Const(1)]);
        // Even with a coordinate map that silently kept the first binding for b (Y) and bound c to Y:
        let coordinate_map = ScheduledCoordinateMap {
            root_mode: RootExecutionMode::ParallelGrid,
            subgroup_size: 32,
            bindings: vec![
                (
                    AxisId(0),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(4),
                    },
                ),
                (
                    AxisId(1),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::Y,
                        extent: SymExpr::Const(4),
                    },
                ),
                (
                    AxisId(2),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::Y,
                        extent: SymExpr::Const(4),
                    },
                ),
            ],
            grid_stride_domains: vec![],
        };
        let kernel = ScheduledKernel {
            graph,
            grid,
            block: [1, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map,
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        let sg = StepGraph {
            nodes: vec![StepNode::Kernel(kernel)],
            edges: vec![],
        };
        let err = verify_step_graph(&sg, &target)
            .expect_err("verify_step_graph must reject contradictory [a, b] / [b, c] slots");
        assert!(
            matches!(err, VerifyError::InvalidCoordinateMap { .. }),
            "expected InvalidCoordinateMap, got {err:?}"
        );
    }

    #[test]
    fn verify_step_graph_accepts_reordered_eopo_axes_under_injective_committed_map() {
        use crate::{
            AxisBinding, DispatchGrid, ExecutionMapping, GpuAxisDim, KernelSyncProtocol,
            ResourceBudget, RootExecutionMode, ScheduledCoordinateMap, ScheduledGraph,
            ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepGraph, StepNode,
        };
        use seismic_loop_ir::{AxisId, SymExpr, WorkDomainId};

        let target = make_test_device_spec(64 * 1024);
        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        };
        // Two independent stages on a 4x4 grid listing [a=0, b=1] then [b=1, a=0]
        // under an explicit committed map a->X, b->Y: complete, injective coverage.
        let graph = ScheduledGraph {
            nodes: vec![
                ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![0, 1],
                    },
                    mapping,
                    outputs: vec![],
                },
                ScheduledNode {
                    work_domains: vec![WorkDomainId(1)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![1, 0],
                    },
                    mapping,
                    outputs: vec![],
                },
            ],
        };
        let grid = DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(4), SymExpr::Const(1)]);
        let coordinate_map = ScheduledCoordinateMap {
            root_mode: RootExecutionMode::ParallelGrid,
            subgroup_size: 32,
            bindings: vec![
                (
                    AxisId(0),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(4),
                    },
                ),
                (
                    AxisId(1),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::Y,
                        extent: SymExpr::Const(4),
                    },
                ),
            ],
            grid_stride_domains: vec![],
        };
        let kernel = ScheduledKernel {
            graph,
            grid,
            block: [1, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map,
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        let sg = StepGraph {
            nodes: vec![StepNode::Kernel(kernel)],
            edges: vec![],
        };
        verify_step_graph(&sg, &target)
            .expect("reordered [a, b] / [b, a] under explicit injective a->X, b->Y on 4x4 grid must pass");
    }

    #[test]
    fn verify_step_graph_checks_cta_direct_logical_vs_physical_extent_not_slot_ordinal() {
        use crate::{
            AxisBinding, DispatchGrid, ExecutionMapping, GpuAxisDim, KernelSyncProtocol,
            ResourceBudget, RootExecutionMode, ScheduledCoordinateMap, ScheduledGraph,
            ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepGraph, StepNode,
        };
        use seismic_loop_ir::{AxisId, SymExpr, ValId, WorkDomainId};

        let target = make_test_device_spec(64 * 1024);
        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        };

        // 1. Valid committed map: grid [4, 1, 1], extent(a) = 4 -> X, extent(b) = 1 -> Y,
        //    with stages [a, b] then [b, a]. Because extent(b) == 1 matches grid.y == 1,
        //    this covers all 4 cells once and MUST PASS regardless of slot ordinal.
        let valid_graph = ScheduledGraph {
            nodes: vec![
                ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![0, 1],
                    },
                    mapping,
                    outputs: vec![],
                },
                ScheduledNode {
                    work_domains: vec![WorkDomainId(1)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![1, 0],
                    },
                    mapping,
                    outputs: vec![],
                },
            ],
        };
        let valid_kernel = ScheduledKernel {
            graph: valid_graph,
            grid: DispatchGrid::Direct([SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)]),
            block: [1, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map: ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![
                    (
                        AxisId(0),
                        AxisBinding::CtaDirect {
                            dim: GpuAxisDim::X,
                            extent: SymExpr::Const(4),
                        },
                    ),
                    (
                        AxisId(1),
                        AxisBinding::CtaDirect {
                            dim: GpuAxisDim::Y,
                            extent: SymExpr::Const(1),
                        },
                    ),
                ],
                grid_stride_domains: vec![],
            },
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(valid_kernel)],
                edges: vec![],
            },
            &target,
        )
        .expect("singleton b (extent 1) bound to unit grid.y at slot 0 must pass");

        // 2. Invalid committed map: symbolic Param(O) extent bound to unit grid.z == 1
        //    (e.g. dense_expand row axis on degenerate tgid.z) MUST FAIL.
        let invalid_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![],
                    parallel_output_axes: vec![2],
                },
                mapping,
                outputs: vec![],
            }],
        };
        let invalid_kernel = ScheduledKernel {
            graph: invalid_graph,
            grid: DispatchGrid::Direct([
                SymExpr::Param(ValId(0)),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            block: [32, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map: ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![(
                    AxisId(2),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::Z,
                        extent: SymExpr::Param(ValId(0)),
                    },
                )],
                grid_stride_domains: vec![],
            },
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        let err = verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(invalid_kernel)],
                edges: vec![],
            },
            &target,
        )
        .expect_err("non-unit symbolic Param(O) bound via CtaDirect to unit grid.z == 1 must fail");
        assert!(
            matches!(err, VerifyError::InvalidCoordinateMap { .. }),
            "expected InvalidCoordinateMap, got {err:?}"
        );

        // 3. General constant extent coverage: Direct grid [2, 1, 1] with CtaDirect(X, 3)
        //    leaves row 2 unexecuted and MUST FAIL, while Direct grid [3, 1, 1] MUST PASS.
        let make_1d_kernel = |phys_x: i64, log_x: i64| ScheduledKernel {
            graph: ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![0],
                    },
                    mapping,
                    outputs: vec![],
                }],
            },
            grid: DispatchGrid::Direct([
                SymExpr::Const(phys_x),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            block: [1, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map: ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![(
                    AxisId(0),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(log_x),
                    },
                )],
                grid_stride_domains: vec![],
            },
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        let err_under = verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(make_1d_kernel(2, 3))],
                edges: vec![],
            },
            &target,
        )
        .expect_err("Direct [2, 1, 1] with CtaDirect(X, extent=3) must fail");
        assert!(
            matches!(err_under, VerifyError::InvalidCoordinateMap { .. }),
            "expected InvalidCoordinateMap, got {err_under:?}"
        );
        verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(make_1d_kernel(3, 3))],
                edges: vec![],
            },
            &target,
        )
        .expect("Direct [3, 1, 1] with CtaDirect(X, extent=3) must pass");

        // 4. Unconstrained symbolic physical extent `Param(P)` has no proof of `P >= 1`,
        //    so it MUST NOT certify `logical = Const(1)` (P = 0 skips the singleton output!).
        let sym_phys_singleton = ScheduledKernel {
            graph: ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![0],
                    },
                    mapping,
                    outputs: vec![],
                }],
            },
            grid: DispatchGrid::Direct([
                SymExpr::Param(ValId(0)),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            block: [1, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map: ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![(
                    AxisId(0),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(1),
                    },
                )],
                grid_stride_domains: vec![],
            },
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        let err_sym_phys = verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(sym_phys_singleton)],
                edges: vec![],
            },
            &target,
        )
        .expect_err("unconstrained Param(P) physical grid must NOT certify logical Const(1)");
        assert!(
            matches!(err_sym_phys, VerifyError::InvalidCoordinateMap { .. }),
            "expected InvalidCoordinateMap, got {err_sym_phys:?}"
        );

        // 5. `DispatchGrid::Indirect { max_grid: [4, 1, 1] }` is only an upper bound,
        //    NOT a lower bound, so it MUST NOT certify fixed `CtaDirect(X, Const(3))`.
        let indirect_unproven = ScheduledKernel {
            graph: ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![],
                        parallel_output_axes: vec![0],
                    },
                    mapping,
                    outputs: vec![],
                }],
            },
            grid: DispatchGrid::Indirect {
                command_tensor: seismic_loop_ir::TensorId(0),
                producer_step: crate::StepNodeId(0),
                max_grid: [SymExpr::Const(4), SymExpr::Const(1), SymExpr::Const(1)],
            },
            block: [1, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map: ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings: vec![(
                    AxisId(0),
                    AxisBinding::CtaDirect {
                        dim: GpuAxisDim::X,
                        extent: SymExpr::Const(3),
                    },
                )],
                grid_stride_domains: vec![],
            },
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };
        let err_indirect = verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(indirect_unproven)],
                edges: vec![],
            },
            &target,
        )
        .expect_err("Indirect max_grid [4, 1, 1] must NOT certify fixed CtaDirect(X, Const(3))");
        assert!(
            matches!(err_indirect, VerifyError::InvalidCoordinateMap { .. }),
            "expected InvalidCoordinateMap, got {err_indirect:?}"
        );
    }

    #[test]
    fn verify_step_graph_rejects_non_unit_grid_without_cta_bindings_on_gpu() {
        use crate::{
            AxisBinding, DispatchGrid, ExecutionMapping, GpuAxisDim, KernelSyncProtocol,
            ResourceBudget, RootExecutionMode, ScheduledCoordinateMap, ScheduledGraph,
            ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepGraph, StepNode,
        };
        use seismic_loop_ir::{AxisId, Block, ControlScopeId, SymExpr, WorkDomainId};

        let target = make_test_device_spec(64 * 1024);
        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 0,
        };
        let empty_block = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };
        let make_kernel = |kind: ScheduledNodeKind,
                           grid: DispatchGrid,
                           bindings: Vec<(AxisId, AxisBinding)>| ScheduledKernel {
            graph: ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind,
                    mapping,
                    outputs: vec![],
                }],
            },
            grid,
            block: [256, 1, 1],
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            required_min_ctas_per_sm: 1,
            bind_requirements: vec![],
            in_dispatch_wait: None,
            sync_protocol: KernelSyncProtocol::default(),
            multi_row_warp_mapping: None,
            coordinate_map: ScheduledCoordinateMap {
                root_mode: RootExecutionMode::ParallelGrid,
                subgroup_size: 32,
                bindings,
                grid_stride_domains: vec![],
            },
            tile_pipeline: None,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: false,
            has_checks: false,
            resolved_alternative: None,
            local_layout: None,
            derived_fences: Vec::new(),
            resolved_phases: Vec::new(),
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        };

        // 1. ControlOrScalar with non-unit grid [1384, 2048, 1] and empty bindings MUST fail.
        let bad_ctrl = make_kernel(
            ScheduledNodeKind::ControlOrScalar {
                block: empty_block.clone(),
            },
            DispatchGrid::Direct([SymExpr::Const(1384), SymExpr::Const(2048), SymExpr::Const(1)]),
            vec![],
        );
        let err_ctrl = verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(bad_ctrl)],
                edges: vec![],
            },
            &target,
        )
        .expect_err("ControlOrScalar with non-unit grid and empty bindings must fail closed");
        assert!(
            matches!(err_ctrl, VerifyError::InvalidCoordinateMap { .. }),
            "expected InvalidCoordinateMap, got {err_ctrl:?}"
        );

        // 2. ExactOrderedParallelOut with 2D grid [1384, 2048, 1] but only X bound (unbound Y) MUST fail.
        let bad_eopo = make_kernel(
            ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![],
                parallel_output_axes: vec![0],
            },
            DispatchGrid::Direct([SymExpr::Const(1384), SymExpr::Const(2048), SymExpr::Const(1)]),
            vec![(
                AxisId(0),
                AxisBinding::CtaDirect {
                    dim: GpuAxisDim::X,
                    extent: SymExpr::Const(1384),
                },
            )],
        );
        let err_eopo = verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(bad_eopo)],
                edges: vec![],
            },
            &target,
        )
        .expect_err("ExactOrderedParallelOut with unbound non-unit Y grid dim must fail closed");
        assert!(
            matches!(err_eopo, VerifyError::InvalidCoordinateMap { .. }),
            "expected InvalidCoordinateMap, got {err_eopo:?}"
        );

        // 3. ControlOrScalar with unit grid [1, 1, 1] and empty bindings MUST pass.
        let ok_ctrl = make_kernel(
            ScheduledNodeKind::ControlOrScalar { block: empty_block },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            vec![],
        );
        verify_step_graph(
            &StepGraph {
                nodes: vec![StepNode::Kernel(ok_ctrl)],
                edges: vec![],
            },
            &target,
        )
        .expect("ControlOrScalar on unit [1, 1, 1] grid must be accepted");
    }
}

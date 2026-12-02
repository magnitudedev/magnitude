//! Native multi-device [`CollectiveGroup`] (no NCCL).
//!
//! - `CollectiveGroup::Local` (`P == 1`): zero allocations, zero pinned
//!   buffers, zero waits, zero host threads, zero graph nodes.
//! - `CollectiveGroup::Cuda` (`P >= 2`):
//!   - Low-latency decode (`payload <= 128 KB`): vectorized mapped staging +
//!     64B-aligned pinned epoch words + `cuStreamBatchMemOp` /
//!     `cuGraphAddBatchMemOpNode` (`WRITE_VALUE_32` / `WAIT_VALUE_32` GEQ),
//!     with `CUevent` cross-stream fallback if `BatchMemOp` fails.
//!   - High-bandwidth prefill (`payload > 128 KB`): async `cuMemcpyDtoHAsync` +
//!     `cuEventRecord`/`cuStreamWaitEvent` + `cuMemcpyHtoDAsync` (or
//!     `cuMemcpyPeerAsync` for `DirectP2p`) + deterministic FP32 rank-order
//!     `0..P-1` reduction.
//!   - **Invariant:** No GPU kernel ever spins on a host or DMA flag.

use crate::dtype::CollectiveDType;
use crate::kernels::{grid_for, CollectiveKernels, BLOCK_THREADS};
use crate::ring::{CollectiveRing, CommittedFlight, RingError, StagedFlight, DEFAULT_RING_SLOTS};
use crate::vulkan::{
    validate_participants, HostStagedCollectiveGraph, HostStagedCollectiveGroup, HostStagedConfig,
    HostStagedEndpoint,
};
use seismic_cuda::direct::DirectExternalOp;
use seismic_cuda::peer::{
    BatchOpKind, DriverError, PeerContext, PeerDeviceBuffer, PeerEvent, PeerGraph, PeerGraphExec,
    PeerGraphNode, PeerStream, PeerStreamRef, PortableMapped,
};
use seismic_topology::BackendName;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use thiserror::Error;

/// Payload threshold separating low-latency mapped/graph decode collectives
/// from high-bandwidth async DMA prefill collectives.
pub const LOW_LATENCY_THRESHOLD_BYTES: usize = 128 * 1024;

/// Cache-line stride (bytes) for per-rank epoch words (prevents false sharing).
const EPOCH_WORD_STRIDE: usize = 64;

/// Ping-pong sub-buffers per ring slot so multi-step graphs (`steps_per_graph > 1`)
/// are race-free by construction without an extra barrier.
const PING_PONG_SUBSLOTS: usize = 2;

/// Cross-stream synchronization primitive used by `HostStaged` decode collectives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HostSyncMode {
    /// Primary: `cuStreamBatchMemOp` / `cuGraphAddBatchMemOpNode`
    /// (`WRITE_VALUE_32` + `WAIT_VALUE_32` GEQ).
    BatchMemOp,
    /// Fallback when `BatchMemOp` is unavailable or fails at runtime.
    CudaEvent,
    /// Host-visible coherent staging + `VK_KHR_timeline_semaphore` / cross-backend
    /// barrier (used for `P >= 2` Vulkan and mixed `CUDA + Vulkan` collectives).
    TimelineSemaphore,
}

/// Wire precision for `AllReduce` cross-device staging payloads.
///
/// - [`ExactF32`]: exact FP32 staging and reduction (default, zero compression
///   loss).
/// - [`LossyBf16`]: explicitly admitted lossy BF16 wire compression — packs
///   FP32 partials to BF16 (round-to-nearest-even) on staging write, halving
///   PCIe/host-RAM wire traffic, and upcasts back to FP32 before accumulating
///   into the FP32 residual.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CollectiveWirePrecision {
    #[default]
    ExactF32,
    LossyBf16,
}

impl CollectiveWirePrecision {
    /// Wire bytes per element for an FP32 logical `AllReduce`.
    #[inline]
    pub const fn wire_bytes_per_elem(self) -> usize {
        match self {
            Self::ExactF32 => 4,
            Self::LossyBf16 => 2,
        }
    }
}

/// Active transport selected for a `P >= 2` CUDA collective group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CollectiveTransport {
    /// Direct peer-to-peer memory access (`cuDeviceCanAccessPeer == 1` +
    /// `cuCtxEnablePeerAccess`).
    ///
    /// **Unverified on hardware:** Wave 0 only measured `HostStaged` on
    /// P2P-disabled hardware (`2x-rtx5090-128g-gen5`). `verified` is `false`
    /// until validated on P2P-capable hardware.
    DirectP2p { verified: bool },
    /// Portable device-mapped host staging (`CU_MEMHOSTALLOC_PORTABLE |
    /// CU_MEMHOSTALLOC_DEVICEMAP`) with 64B-aligned pinned epoch words.
    HostStaged { sync: HostSyncMode },
}

/// Errors returned by [`CollectiveGroup`] operations.
#[derive(Debug, Error)]
pub enum CollectiveError {
    #[error("CUDA driver error: {0}")]
    Driver(#[from] DriverError),
    #[error("collective ring error: {0}")]
    Ring(#[from] RingError),
    #[error("rank count mismatch: expected {expected}, got {actual}")]
    RankCountMismatch { expected: usize, actual: usize },
    #[error("payload size {bytes} bytes exceeds decode graph limit ({max} bytes)")]
    DecodePayloadTooLarge { bytes: usize, max: usize },
    #[error("element count {count} exceeds u32 kernel limit")]
    CountOverflow { count: usize },
    #[error("collective flight requires at least 1 step")]
    ZeroSteps,
    #[error("graph belongs to a different collective group configuration")]
    GraphMismatch,
    #[error("duplicate collective participant {backend:?} ({device_id})")]
    DuplicateParticipant {
        backend: BackendName,
        device_id: String,
    },
    #[error("invalid collective participant: {0}")]
    InvalidParticipant(String),
    #[error("collective backend error: {0}")]
    Backend(String),
    #[error("ring slot {slot} is permanently quarantined after a drain failure; staging cannot be reused")]
    SlotQuarantined { slot: usize },
    #[error("stream collective partial enqueue on sub-slot {sub} failed ({enqueue_error}) and stream drain also failed ({drain_error}); sub-slot permanently quarantined")]
    PartialEnqueueDrainFailed {
        sub: usize,
        enqueue_error: String,
        drain_error: String,
    },
    #[error("whole-step gate token does not match an active flight on this collective group")]
    InvalidFlight,
    #[error("invalid collective layout or shape: {0}")]
    InvalidShape(String),
}

/// Configuration for creating a `P >= 2` CUDA [`CollectiveGroup`].
#[derive(Clone, Debug)]
pub struct CudaCollectiveConfig {
    /// Ordered CUDA device ordinals (`0..P-1`), defining deterministic FP32
    /// reduction order.
    pub ordinals: Vec<u32>,
    /// Maximum low-latency decode payload per collective in bytes (default 128 KB).
    pub max_decode_bytes: usize,
    /// Number of pipelined ring slots (default 4).
    pub ring_slots: usize,
    /// Initial epoch word value (default 0; set near `u32::MAX` to test rollover).
    pub initial_epoch: u32,
    /// Optional override for `HostStaged` sync mode (`None` = auto `BatchMemOp`
    /// with `CudaEvent` fallback).
    pub force_sync_mode: Option<HostSyncMode>,
    /// Whether to probe and enable `DirectP2p` when `cuDeviceCanAccessPeer == 1`
    /// across all pairs (default `true`).
    pub allow_direct_p2p: bool,
    /// Wire precision for whole-step `AllReduce` staging payloads (default
    /// [`CollectiveWirePrecision::ExactF32`]).
    pub wire_precision: CollectiveWirePrecision,
}

impl CudaCollectiveConfig {
    /// Default configuration for `ordinals`.
    pub fn new(ordinals: Vec<u32>) -> Self {
        Self {
            ordinals,
            max_decode_bytes: LOW_LATENCY_THRESHOLD_BYTES,
            ring_slots: DEFAULT_RING_SLOTS,
            initial_epoch: 0,
            force_sync_mode: None,
            allow_direct_p2p: true,
            wire_precision: CollectiveWirePrecision::ExactF32,
        }
    }
}

/// Handle to a submitted collective flight. For `Local`, this is a zero-size
/// no-op token. For `Cuda` and `HostStaged`, draining waits for all `P` ranks
/// before releasing the ring slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlightTicket {
    Local,
    Cuda(CommittedFlight),
    HostStaged(CommittedFlight),
}

/// Disposition of a rank whose submission failed during a whole-step launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailedRankDisposition {
    /// Rank definitely did NOT submit any GPU work (e.g. pre-launch refusal or
    /// uncommitted error before `cuGraphLaunch`). Safe to impersonate ranks
    /// `first_failed_rank..P` so already-launched ranks unblock and drain.
    NotSubmitted,
    /// Rank may have partially or completely submitted GPU work (e.g. post-launch
    /// fencing failure or device loss). NEVER impersonate it; permanently
    /// quarantine the whole-step slot and retain pinned backings across `Drop`.
    Uncertain,
}

static NEXT_WHOLE_STEP_GROUP_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Token representing one prepared whole-step multi-GPU graph flight.
///
/// Stamped with the owning group's unique `group_id` and monotonically
/// increasing `flight_id`; every whole-step operation validates `(group_id,
/// flight_id)` against the group's active flight before touching mapped memory.
#[derive(Debug)]
pub struct WholeStepGate {
    group_id: u64,
    flight_id: u64,
    num_barriers: usize,
}

impl WholeStepGate {
    /// Number of collective barriers prepared for this whole-step flight.
    pub const fn num_barriers(&self) -> usize {
        self.num_barriers
    }
}

/// Pure host-testable state machine for the abortable whole-step start/commit
/// gate, flight/group identity validation, and permanent quarantine tracking.
struct WholeStepGateController {
    group_id: u64,
    next_flight_id: u64,
    quarantined: bool,
    /// `(flight_id, owner_num_barriers)` for the currently active flight.
    active_flight: Option<(u64, usize)>,
}

impl WholeStepGateController {
    fn new() -> Self {
        Self {
            group_id: NEXT_WHOLE_STEP_GROUP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            next_flight_id: 1,
            quarantined: false,
            active_flight: None,
        }
    }

    const fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    fn begin(&mut self, num_barriers: usize) -> Result<WholeStepGate, CollectiveError> {
        if self.quarantined {
            return Err(CollectiveError::SlotQuarantined { slot: 0 });
        }
        if self.active_flight.is_some() {
            return Err(CollectiveError::InvalidFlight);
        }
        let flight_id = self.next_flight_id;
        self.next_flight_id = self
            .next_flight_id
            .checked_add(1)
            .expect("whole-step flight_id overflow");
        self.active_flight = Some((flight_id, num_barriers));
        Ok(WholeStepGate {
            group_id: self.group_id,
            flight_id,
            num_barriers,
        })
    }

    /// Roll back a `begin` reservation if allocation/setup inside
    /// `prepare_whole_step` fails before any GPU work is issued.
    fn cancel_begin(&mut self, gate: WholeStepGate) {
        if self.validate(&gate).is_ok() {
            self.active_flight = None;
        }
    }

    /// Validate that `gate` matches this controller's currently active flight,
    /// returning the owner-stored `num_barriers` (never trusting caller state
    /// without matching `group_id` and `flight_id`).
    fn validate(&self, gate: &WholeStepGate) -> Result<usize, CollectiveError> {
        match self.active_flight {
            Some((active_id, owner_barriers))
                if gate.group_id == self.group_id
                    && gate.flight_id == active_id
                    && gate.num_barriers == owner_barriers =>
            {
                Ok(owner_barriers)
            }
            _ => Err(CollectiveError::InvalidFlight),
        }
    }

    /// Validate `gate` and mark this controller permanently quarantined while
    /// keeping `active_flight` intact until [`Self::finish`] consumes `gate`.
    fn mark_quarantined(&mut self, gate: &WholeStepGate) -> Result<(), CollectiveError> {
        let _ = self.validate(gate)?;
        self.quarantined = true;
        Ok(())
    }

    /// Validate and consume `gate`, returning `(owner_num_barriers, clean_reset)`.
    fn finish(
        &mut self,
        gate: WholeStepGate,
        all_drained_ok: bool,
    ) -> Result<(usize, bool), CollectiveError> {
        let owner_barriers = self.validate(&gate)?;
        let clean = all_drained_ok && !self.quarantined;
        if !clean {
            self.quarantined = true;
        }
        self.active_flight = None;
        Ok((owner_barriers, clean))
    }
}

/// Lazily allocated portable mapped state for whole-step `DirectGraph`
/// execution with embedded collectives and an abortable start/commit gate.
struct WholeStepState {
    controller: WholeStepGateController,
    /// Monotonic generation bumped BEFORE invalidating, dropping, or growing
    /// any captured whole-step backing (`start_gate`, `flags`, `staging`,
    /// `p2p_staging`, `ptr_tables`), including on failed growth, so cached
    /// graphs can never hit on stale stride/peer/table layout even if a grow
    /// reuses the exact same base address.
    layout_generation: u64,
    /// Single 64B-aligned `u32` start gate word (`0` = parked, `1` = go).
    start_gate: Option<PortableMapped>,
    start_gate_dev_ptrs: Vec<u64>,
    /// Per-barrier, per-rank 64B-aligned `u32` flags (`flags_capacity_barriers * P`).
    flags: Option<PortableMapped>,
    flags_dev_ptrs: Vec<u64>,
    flags_capacity_barriers: usize,
    /// 2-way ping-pong per-rank staging (`2 * P * stage_stride_bytes`) so
    /// consecutive barriers in a single whole-step graph are 100% race-free.
    staging: Option<PortableMapped>,
    staging_dev_ptrs: Vec<u64>,
    /// Per-rank VRAM ping-pong staging (`2 * stage_stride_bytes` per rank) used
    /// when `CollectiveTransport::DirectP2p` is active on the unified
    /// `DirectExternalOp` whole-step seam (zero host-RAM bounce).
    p2p_staging: Vec<PeerDeviceBuffer>,
    stage_stride_bytes: usize,
    /// Pointer tables for `P > 2` deterministic rank-order reductions
    /// (`[rank][sub][peer]`).
    ptr_tables: Option<PortableMapped>,
    ptr_table_dev_ptrs: Vec<u64>,
    /// Per-rank pinned host staging for asynchronous `cuMemcpyHtoDAsync`
    /// control-tensor uploads (`coords`, `dests`, `visible`, recurrent controls).
    control_stage: Option<PortableMapped>,
    control_stage_stride: usize,
    /// Per-rank stream handle for every rank that has had at least one
    /// `cuMemcpyHtoDAsync` issued in the current active flight (tracked
    /// independently of graph launches so partial upload/compile/launch
    /// failures always drain or quarantine in-flight control DMAs).
    issued_control_uploads: Vec<Option<*mut c_void>>,
    /// Number of per-rank control upload streams explicitly synchronized by
    /// `drain_issued_control_uploads` (observable for testing).
    drained_control_upload_count: u64,
    /// Optional fault injection: fail `upload_controls_async` on `(rank, write_idx)`.
    inject_fail_control_upload: Option<(usize, usize)>,
    /// Optional fault injection: fail the next `drain_issued_control_uploads` call.
    inject_fail_control_drain: bool,
}

impl WholeStepState {
    fn new() -> Self {
        Self {
            controller: WholeStepGateController::new(),
            layout_generation: 0,
            start_gate: None,
            start_gate_dev_ptrs: Vec::new(),
            flags: None,
            flags_dev_ptrs: Vec::new(),
            flags_capacity_barriers: 0,
            staging: None,
            staging_dev_ptrs: Vec::new(),
            p2p_staging: Vec::new(),
            stage_stride_bytes: 0,
            ptr_tables: None,
            ptr_table_dev_ptrs: Vec::new(),
            control_stage: None,
            control_stage_stride: 0,
            issued_control_uploads: Vec::new(),
            drained_control_upload_count: 0,
            inject_fail_control_upload: None,
            inject_fail_control_drain: false,
        }
    }

    fn bump_layout_generation(&mut self) {
        self.layout_generation = self
            .layout_generation
            .checked_add(1)
            .expect("whole-step layout_generation overflow");
    }

    fn retain_on_quarantine(&mut self) {
        if let Some(m) = self.start_gate.take() {
            std::mem::forget(m);
        }
        if let Some(m) = self.flags.take() {
            std::mem::forget(m);
        }
        if let Some(m) = self.staging.take() {
            std::mem::forget(m);
        }
        for buf in self.p2p_staging.drain(..) {
            std::mem::forget(buf);
        }
        if let Some(m) = self.ptr_tables.take() {
            std::mem::forget(m);
        }
        if let Some(m) = self.control_stage.take() {
            std::mem::forget(m);
        }
    }
}

/// Completion handle returned by [`CollectiveGroup::all_reduce_add_residual_on_streams`].
///
/// Guarantees lease retention: callers keep their `partial` and `residual`
/// device allocations alive until [`CollectiveGroup::wait_stream_collective`]
/// (or a subsequent stream sync on every rank's compute stream) completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamCollectiveTicket {
    Local,
    Cuda { epoch: u32, sub: usize },
}

/// Captured graph / replay descriptor for repeated low-latency decode
/// `AllReduce(SUM)` replay.
pub enum CollectiveGraph {
    /// `P == 1` no-op graph: zero nodes, zero allocations.
    Local,
    /// `P >= 2` CUDA graph with one pre-instantiated [`PeerGraphExec`] per
    /// ring slot and per rank.
    Cuda(Box<CudaCollectiveGraph>),
    /// `P >= 2` Vulkan or cross-backend (`CUDA + Vulkan`) host-staged replay
    /// descriptor.
    HostStaged(Box<HostStagedCollectiveGraph>),
}

impl CollectiveGraph {
    /// Number of collective graph nodes per rank per slot (`0` for `Local`).
    pub fn nodes_per_rank(&self) -> usize {
        match self {
            Self::Local => 0,
            Self::Cuda(graph) => graph.nodes_per_rank,
            Self::HostStaged(graph) => graph.nodes_per_rank(),
        }
    }

    /// Number of `AllReduce(SUM)` steps captured inside each graph launch.
    pub fn steps_per_graph(&self) -> u32 {
        match self {
            Self::Local => 0,
            Self::Cuda(graph) => graph.steps_per_graph,
            Self::HostStaged(graph) => graph.steps_per_graph(),
        }
    }
}

/// Pre-instantiated per-slot, per-rank CUDA graph executables and their
/// updatable `BatchMemOp` node handles.
pub struct CudaCollectiveGraph {
    ranks: usize,
    dtype: CollectiveDType,
    count: usize,
    steps_per_graph: u32,
    nodes_per_rank: usize,
    /// Kept alive for `PeerGraphExec::set_batch_mem_op_node` node handles.
    _graphs: Vec<Vec<PeerGraph>>,
    /// `[slot][rank]` instantiated executables.
    execs: Vec<Vec<PeerGraphExec>>,
    /// `[slot][rank][step]` batch mem-op node handles (empty if `CudaEvent` mode).
    mem_op_nodes: Vec<Vec<Vec<PeerGraphNode>>>,
}

/// Unified collective group for `P >= 1` devices.
pub enum CollectiveGroup {
    /// `P == 1` degenerate case: zero allocations, zero waits, zero graph nodes.
    Local,
    /// `P >= 2` CUDA collective group.
    Cuda(Box<CudaCollectiveGroup>),
    /// `P >= 2` Vulkan or mixed-backend (`CUDA + Vulkan`) `HostStaged`
    /// collective group over one shared host-visible coherent staging ring.
    HostStagedCrossBackend(Box<HostStagedCollectiveGroup>),
}

impl CollectiveGroup {
    /// Construct the zero-overhead `P == 1` local collective group.
    pub const fn local() -> Self {
        Self::Local
    }

    /// Construct a `P >= 2` CUDA collective group (or `Local` if `ordinals.len() == 1`).
    pub fn cuda(config: CudaCollectiveConfig) -> Result<Self, CollectiveError> {
        if config.ordinals.len() <= 1 {
            return Ok(Self::Local);
        }
        Ok(Self::Cuda(Box::new(CudaCollectiveGroup::new(config)?)))
    }

    /// Construct a `P >= 1` Vulkan or mixed-backend (`CUDA + Vulkan`)
    /// `HostStaged` collective group.
    ///
    /// When `endpoints.len() == 1`, validates the participant and collapses to
    /// [`Self::Local`] with zero staging buffers, zero waits, zero host
    /// threads, and zero graph nodes.
    pub fn host_staged_cross_backend(
        config: HostStagedConfig,
        endpoints: Vec<Box<dyn HostStagedEndpoint>>,
    ) -> Result<Self, CollectiveError> {
        if endpoints.is_empty() {
            return Err(CollectiveError::RankCountMismatch {
                expected: 1,
                actual: 0,
            });
        }
        validate_participants(&endpoints, false)?;
        if endpoints.len() == 1 {
            return Ok(Self::Local);
        }
        Ok(Self::HostStagedCrossBackend(Box::new(
            HostStagedCollectiveGroup::new(config, endpoints)?,
        )))
    }

    /// Construct a `P >= 1` Vulkan-only `HostStaged` collective group.
    ///
    /// Rejects non-Vulkan participants; when `endpoints.len() == 1`, collapses
    /// to [`Self::Local`] (100% free of pinned buffers, waits, host threads,
    /// and graph nodes).
    pub fn vulkan_host_staged(
        config: HostStagedConfig,
        endpoints: Vec<Box<dyn HostStagedEndpoint>>,
    ) -> Result<Self, CollectiveError> {
        if endpoints.is_empty() {
            return Err(CollectiveError::RankCountMismatch {
                expected: 1,
                actual: 0,
            });
        }
        validate_participants(&endpoints, true)?;
        if endpoints.len() == 1 {
            return Ok(Self::Local);
        }
        Ok(Self::HostStagedCrossBackend(Box::new(
            HostStagedCollectiveGroup::vulkan_only(config, endpoints)?,
        )))
    }

    /// Number of participating ranks (`1` for `Local`, `P >= 2` otherwise).
    pub fn rank_count(&self) -> usize {
        match self {
            Self::Local => 1,
            Self::Cuda(g) => g.ranks(),
            Self::HostStagedCrossBackend(g) => g.ranks(),
        }
    }

    /// True iff this is the zero-overhead `P == 1` local group.
    pub fn is_local(&self) -> bool {
        matches!(self, Self::Local)
    }

    /// Active transport (`None` for `Local`).
    pub fn transport(&self) -> Option<CollectiveTransport> {
        match self {
            Self::Local => None,
            Self::Cuda(g) => Some(g.transport()),
            Self::HostStagedCrossBackend(g) => Some(g.transport()),
        }
    }

    /// Access the underlying CUDA collective group (when `P >= 2` CUDA).
    pub fn as_cuda(&self) -> Option<&CudaCollectiveGroup> {
        match self {
            Self::Cuda(g) => Some(g),
            Self::Local | Self::HostStagedCrossBackend(_) => None,
        }
    }

    /// Mutable access to the underlying CUDA collective group (when `P >= 2` CUDA).
    pub fn as_cuda_mut(&mut self) -> Option<&mut CudaCollectiveGroup> {
        match self {
            Self::Cuda(g) => Some(g),
            Self::Local | Self::HostStagedCrossBackend(_) => None,
        }
    }

    /// Access the underlying Vulkan / cross-backend `HostStaged` collective group.
    pub fn as_host_staged(&self) -> Option<&HostStagedCollectiveGroup> {
        match self {
            Self::HostStagedCrossBackend(g) => Some(g),
            Self::Local | Self::Cuda(_) => None,
        }
    }

    /// Mutable access to the underlying Vulkan / cross-backend `HostStaged`
    /// collective group.
    pub fn as_host_staged_mut(&mut self) -> Option<&mut HostStagedCollectiveGroup> {
        match self {
            Self::HostStagedCrossBackend(g) => Some(g),
            Self::Local | Self::Cuda(_) => None,
        }
    }

    /// Execute one in-place `AllReduce(SUM)` across `device_ptrs` (`len == P`).
    /// For `Local`, this is a zero-cost no-op.
    pub fn all_reduce_sum(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        device_ptrs: &[u64],
    ) -> Result<FlightTicket, CollectiveError> {
        match self {
            Self::Local => {
                if device_ptrs.len() != 1 {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: 1,
                        actual: device_ptrs.len(),
                    });
                }
                Ok(FlightTicket::Local)
            }
            Self::Cuda(g) => g
                .all_reduce_sum(dtype, count, device_ptrs)
                .map(FlightTicket::Cuda),
            Self::HostStagedCrossBackend(g) => g
                .all_reduce_sum(dtype, count, device_ptrs)
                .map(FlightTicket::HostStaged),
        }
    }

    /// Drain a submitted flight across ALL participants, releasing its ring slot.
    pub fn drain(&mut self, ticket: FlightTicket) -> Result<(), CollectiveError> {
        match (self, ticket) {
            (Self::Local, FlightTicket::Local) => Ok(()),
            (Self::Cuda(g), FlightTicket::Cuda(flight)) => g.drain(flight),
            (Self::HostStagedCrossBackend(g), FlightTicket::HostStaged(flight)) => g.drain(flight),
            _ => Err(CollectiveError::GraphMismatch),
        }
    }

    /// Build a reusable low-latency decode graph capturing `steps_per_graph`
    /// `AllReduce(SUM)` steps per launch. For `Local`, emits zero graph nodes.
    pub fn build_decode_graph(
        &self,
        dtype: CollectiveDType,
        count: usize,
        device_ptrs: &[u64],
        steps_per_graph: u32,
    ) -> Result<CollectiveGraph, CollectiveError> {
        match self {
            Self::Local => {
                if device_ptrs.len() != 1 {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: 1,
                        actual: device_ptrs.len(),
                    });
                }
                Ok(CollectiveGraph::Local)
            }
            Self::Cuda(g) => g
                .build_decode_graph(dtype, count, device_ptrs, steps_per_graph)
                .map(|graph| CollectiveGraph::Cuda(Box::new(graph))),
            Self::HostStagedCrossBackend(g) => g
                .build_decode_graph(dtype, count, device_ptrs, steps_per_graph)
                .map(|graph| CollectiveGraph::HostStaged(Box::new(graph))),
        }
    }

    /// Launch one replay of `graph` on the next ring slot.
    pub fn launch_decode_graph(
        &mut self,
        graph: &CollectiveGraph,
    ) -> Result<FlightTicket, CollectiveError> {
        match (self, graph) {
            (Self::Local, CollectiveGraph::Local) => Ok(FlightTicket::Local),
            (Self::Cuda(g), CollectiveGraph::Cuda(cg)) => {
                g.launch_decode_graph(cg).map(FlightTicket::Cuda)
            }
            (Self::HostStagedCrossBackend(g), CollectiveGraph::HostStaged(hg)) => {
                g.launch_decode_graph(hg).map(FlightTicket::HostStaged)
            }
            _ => Err(CollectiveError::GraphMismatch),
        }
    }

    /// Enqueue fused `residual[r] += sum_{k=0..P-1} partial[k]` directly onto
    /// each rank's CUDA compute stream with ZERO host synchronization.
    ///
    /// Returns a [`StreamCollectiveTicket`] representing the enqueued work on
    /// all `P` compute streams so callers can pin allocation leases until
    /// [`Self::wait_stream_collective`] (or a later compute-stream sync) completes.
    /// For `Local` (`P == 1`), this is a zero-cost no-op.
    ///
    /// # Safety
    /// Every stream in `streams` must be a valid non-null `CUstream` belonging
    /// to rank `r`'s CUDA context, and all device pointers must remain valid
    /// until the streams complete.
    pub unsafe fn all_reduce_add_residual_on_streams(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        residual_ptrs: &[u64],
        streams: &[*mut c_void],
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        match self {
            Self::Local => {
                if partial_ptrs.len() != 1 || residual_ptrs.len() != 1 {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: 1,
                        actual: partial_ptrs.len(),
                    });
                }
                Ok(StreamCollectiveTicket::Local)
            }
            Self::Cuda(g) => unsafe {
                g.all_reduce_add_residual_on_streams(
                    dtype,
                    count,
                    partial_ptrs,
                    residual_ptrs,
                    streams,
                )
            },
            Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "all_reduce_add_residual_on_streams is only supported on CUDA groups".into(),
            )),
        }
    }

    /// Wait on the host until every rank's compute stream has completed the
    /// work represented by `ticket` (used at step end or during error unwind
    /// to guarantee allocation leases are released only after last device use).
    pub fn wait_stream_collective(
        &self,
        ticket: StreamCollectiveTicket,
    ) -> Result<(), CollectiveError> {
        match (self, ticket) {
            (Self::Local, StreamCollectiveTicket::Local) => Ok(()),
            (Self::Cuda(g), StreamCollectiveTicket::Cuda { sub, .. }) => {
                g.wait_stream_collective(sub)
            }
            _ => Err(CollectiveError::GraphMismatch),
        }
    }

    /// Enqueue device-side deterministic `argmax_f32` on each participating
    /// rank's CUDA compute stream, writing `(max_val: f32, local_idx: u32)`
    /// into pinned host-mapped memory (8 bytes/rank, zero full-logit DtoH).
    ///
    /// # Safety
    /// Every non-`None` `logit_ptrs[r]` must be a valid device pointer to
    /// `counts[r]` `f32` values on rank `r`, and `streams[r]` must be a valid
    /// `CUstream` belonging to rank `r`'s CUDA context.
    pub unsafe fn enqueue_argmax_f32_on_streams(
        &self,
        logit_ptrs: &[Option<u64>],
        counts: &[usize],
        streams: &[*mut c_void],
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Local => Ok(()),
            Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "enqueue_argmax_f32_on_streams is only supported on CUDA groups".into(),
            )),
            Self::Cuda(g) => unsafe {
                g.enqueue_argmax_f32_on_streams(logit_ptrs, counts, streams)
            },
        }
    }

    /// Synchronize the per-rank completion events recorded by
    /// [`Self::enqueue_argmax_f32_on_streams`].
    pub fn wait_argmax_f32(&self, participated: &[bool]) -> Result<(), CollectiveError> {
        match self {
            Self::Local => Ok(()),
            Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "wait_argmax_f32 is only supported on CUDA groups".into(),
            )),
            Self::Cuda(g) => g.wait_argmax_f32(participated),
        }
    }

    /// Read the `(max_val, local_idx)` pair written by rank `rank`'s
    /// device-side `argmax_f32` after [`Self::wait_argmax_f32`] completes.
    pub fn read_argmax_f32(&self, rank: usize) -> Result<(f32, u32), CollectiveError> {
        match self {
            Self::Local => Err(CollectiveError::Backend(
                "read_argmax_f32 not applicable to Local group".into(),
            )),
            Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "read_argmax_f32 is only supported on CUDA groups".into(),
            )),
            Self::Cuda(g) => g.read_argmax_f32(rank),
        }
    }

    /// True iff this group supports whole-step `DirectGraph` embedded
    /// collectives (`P >= 2` CUDA `HostStaged` + `BatchMemOp`).
    pub fn supports_whole_step_graph(&self) -> bool {
        match self {
            Self::Cuda(g) => g.supports_whole_step_graph(),
            Self::Local | Self::HostStagedCrossBackend(_) => false,
        }
    }

    /// Prepare the whole-step start/commit gate and barrier flags/staging for
    /// `num_barriers` barriers of up to `max_elem_bytes` payload each.
    pub fn prepare_whole_step(
        &mut self,
        num_barriers: usize,
        max_elem_bytes: usize,
    ) -> Result<WholeStepGate, CollectiveError> {
        match self {
            Self::Cuda(g) => g.prepare_whole_step(num_barriers, max_elem_bytes),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "whole-step graph collectives require CUDA HostStaged + BatchMemOp".into(),
            )),
        }
    }

    /// Build the leading `start_gate == 1` wait op for `rank`.
    pub fn start_gate_wait_op(&self, rank: usize) -> Result<DirectExternalOp, CollectiveError> {
        match self {
            Self::Cuda(g) => g.start_gate_wait_op(rank),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "whole-step graph collectives require CUDA HostStaged + BatchMemOp".into(),
            )),
        }
    }

    /// Active wire precision for whole-step `AllReduce` staging payloads.
    pub fn wire_precision(&self) -> CollectiveWirePrecision {
        match self {
            Self::Cuda(g) => g.wire_precision(),
            Self::Local | Self::HostStagedCrossBackend(_) => CollectiveWirePrecision::ExactF32,
        }
    }

    /// Explicitly select the wire precision for whole-step `AllReduce` staging
    /// payloads (`ExactF32` exact route or explicitly admitted `LossyBf16`).
    pub fn set_wire_precision(&mut self, precision: CollectiveWirePrecision) {
        if let Self::Cuda(g) = self {
            g.set_wire_precision(precision);
        }
    }

    /// Build the 3 embedded ops (`copy -> BatchMemOp -> reduce_add_residual_f32`)
    /// for `rank` at `barrier_idx`.
    pub fn barrier_all_reduce_add_residual_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        partial_ptr: u64,
        residual_ptr: u64,
    ) -> Result<Vec<DirectExternalOp>, CollectiveError> {
        match self {
            Self::Cuda(g) => g.barrier_all_reduce_add_residual_ops(
                rank,
                barrier_idx,
                elem_count,
                partial_ptr,
                residual_ptr,
            ),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "whole-step graph collectives require CUDA HostStaged + BatchMemOp".into(),
            )),
        }
    }

    /// Build the embedded `seismic_argmax_f32` op for `rank`.
    pub fn argmax_op(
        &self,
        rank: usize,
        logits_ptr: u64,
        vocab_len: usize,
    ) -> Result<DirectExternalOp, CollectiveError> {
        match self {
            Self::Cuda(g) => g.argmax_op(rank, logits_ptr, vocab_len),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "whole-step graph collectives require CUDA HostStaged + BatchMemOp".into(),
            )),
        }
    }

    /// Release all `P` launched ranks by writing `start_gate = 1`.
    pub fn commit_all_launched(&self, gate: &WholeStepGate) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => g.commit_all_launched(gate),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::InvalidFlight),
        }
    }

    /// Abort a partial launch after rank `first_failed_rank` failed with
    /// `disposition`.
    pub fn abort_partial_launch(
        &mut self,
        gate: &WholeStepGate,
        first_failed_rank: usize,
        disposition: FailedRankDisposition,
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => g.abort_partial_launch(gate, first_failed_rank, disposition),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::InvalidFlight),
        }
    }

    /// Abort a partial launch for an explicit subset of `not_submitted_ranks`
    /// (which may be any non-contiguous subset, e.g. rank 0 refused while rank 1
    /// launched on a parallel worker thread).
    pub fn abort_partial_launch_ranks(
        &mut self,
        gate: &WholeStepGate,
        not_submitted_ranks: &[usize],
        disposition: FailedRankDisposition,
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => {
                g.abort_partial_launch_ranks(gate, not_submitted_ranks, disposition)
            }
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::InvalidFlight),
        }
    }

    /// Finish a whole-step flight after draining all launched ranks: resets
    /// `start_gate` and `flags` if `all_drained_ok`, or permanently quarantines
    /// the slot otherwise.
    pub fn finish_whole_step(
        &mut self,
        gate: WholeStepGate,
        all_drained_ok: bool,
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => g.finish_whole_step(gate, all_drained_ok),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::InvalidFlight),
        }
    }

    /// Whether this group supports 2-microbatch Copy-Engine pipelined prefill
    /// (`P == 2` CUDA and not quarantined).
    pub fn supports_pipelined_prefill(&self) -> bool {
        match self {
            Self::Cuda(g) => g.ranks() == 2 && !g.pipelined_prefill_lifecycle.is_quarantined(),
            Self::Local | Self::HostStagedCrossBackend(_) => false,
        }
    }

    /// Permanently quarantine pipelined-prefill staging so in-flight DMA or
    /// compute kernels can never touch reused or freed staging buffers.
    pub fn quarantine_pipelined_prefill(&mut self) {
        if let Self::Cuda(g) = self {
            g.pipelined_prefill_lifecycle.quarantine();
        }
    }

    /// Whether pipelined-prefill staging is permanently quarantined.
    pub fn is_pipelined_prefill_quarantined(&self) -> bool {
        match self {
            Self::Cuda(g) => g.pipelined_prefill_lifecycle.is_quarantined(),
            Self::Local | Self::HostStagedCrossBackend(_) => false,
        }
    }

    /// Start an asynchronous Copy-Engine `AllReduce` for microbatch `sub`
    /// (`0` or `1`) on the collective DMA stream (`streams[r]`), overlapping
    /// PCIe `DtoH` + cross-GPU `CUevent` + `HtoD` with compute on the other
    /// microbatch.
    ///
    /// # Safety
    /// `partial_ptrs[r]` and `compute_streams[r]` must belong to rank `r`'s
    /// CUDA context and remain valid until [`Self::pipelined_all_reduce_drain`].
    pub unsafe fn pipelined_all_reduce_start(
        &mut self,
        sub: usize,
        elem_count: usize,
        partial_ptrs: &[u64],
        compute_streams: &[*mut c_void],
        allow_chunking: bool,
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => unsafe {
                g.pipelined_all_reduce_start(
                    sub,
                    elem_count,
                    partial_ptrs,
                    compute_streams,
                    allow_chunking,
                )
            },
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "pipelined prefill requires P == 2 CUDA collective group".into(),
            )),
        }
    }

    /// Finish microbatch `sub`'s Copy-Engine `AllReduce` on `compute_streams[r]`
    /// by waiting on `ev_htod_done` and running the local-HBM `reduce_add`
    /// kernel into `residual_ptrs[r]`.
    ///
    /// # Safety
    /// `partial_ptrs[r]`, `residual_ptrs[r]`, and `compute_streams[r]` must
    /// belong to rank `r`'s CUDA context.
    pub unsafe fn pipelined_all_reduce_finish(
        &mut self,
        sub: usize,
        elem_count: usize,
        partial_ptrs: &[u64],
        residual_ptrs: &[u64],
        compute_streams: &[*mut c_void],
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => unsafe {
                g.pipelined_all_reduce_finish(
                    sub,
                    elem_count,
                    partial_ptrs,
                    residual_ptrs,
                    compute_streams,
                )
            },
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "pipelined prefill requires P == 2 CUDA collective group".into(),
            )),
        }
    }

    /// Synchronize both compute streams and collective DMA streams, resetting
    /// per-step ping-pong reuse state ONLY if every stream synchronizes cleanly.
    /// On any synchronization error, leaves `sub_in_use` intact and permanently
    /// quarantines pipelined-prefill staging.
    ///
    /// # Safety
    /// Every handle in `compute_streams` must belong to the corresponding rank's
    /// CUDA context.
    pub unsafe fn pipelined_all_reduce_drain(
        &mut self,
        compute_streams: &[*mut c_void],
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => unsafe { g.pipelined_all_reduce_drain(compute_streams) },
            Self::Local | Self::HostStagedCrossBackend(_) => Ok(()),
        }
    }

    /// Current `(layout_generation, start_gate_addr, flags_base, staging_base)`
    /// for `rank`, used as part of a cached whole-step replay key so any
    /// staging/flag/pointer-table reallocation invalidates cached graphs even
    /// if the allocator reuses the exact same base address.
    pub fn whole_step_addrs(&self, rank: usize) -> Option<(u64, u64, u64, u64)> {
        match self {
            Self::Cuda(g) => g.whole_step_addrs(rank),
            Self::Local | Self::HostStagedCrossBackend(_) => None,
        }
    }

    /// Compute the per-rank aligned pinned staging bytes needed for `writes`.
    pub fn control_stage_required_bytes(writes: &[(u64, &[u8])]) -> Result<usize, CollectiveError> {
        control_stage_required_bytes(writes)
    }

    /// Ensure the shared pinned `control_stage` buffer has at least
    /// `max_rank_bytes` per rank upfront BEFORE issuing ANY rank's
    /// [`Self::upload_controls_async`], so no later rank can ever reallocate
    /// `control_stage` while an earlier rank's H2D DMA is in flight.
    pub fn ensure_control_stage_capacity(
        &mut self,
        gate: &WholeStepGate,
        max_rank_bytes: usize,
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => g.ensure_control_stage_capacity(gate, max_rank_bytes),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "ensure_control_stage_capacity is only supported on CUDA groups".into(),
            )),
        }
    }

    /// Asynchronously upload one or more control buffers to VRAM on `rank`'s
    /// compute stream via pinned host staging + `cuMemcpyHtoDAsync` (zero host
    /// sync, VRAM residency preserved for kernels).
    ///
    /// Tracks every rank that had at least one `cuMemcpyHtoDAsync` submitted in
    /// `gate`'s active flight so error paths can drain or quarantine them.
    ///
    /// # Safety
    /// `stream` must be a valid `CUstream` on `rank`'s context, each `dst_dev`
    /// must be a valid VRAM address of at least `bytes.len()` bytes, and the
    /// caller must synchronize `stream` (or call [`Self::drain_issued_control_uploads`])
    /// before calling again on the next step or dropping destination buffers.
    pub unsafe fn upload_controls_async(
        &mut self,
        gate: &WholeStepGate,
        rank: usize,
        stream: *mut c_void,
        writes: &[(u64, &[u8])],
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => unsafe { g.upload_controls_async(gate, rank, stream, writes) },
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "upload_controls_async is only supported on CUDA groups".into(),
            )),
        }
    }

    /// Explicitly synchronize every rank stream that had an async control upload
    /// submitted in `gate`'s active flight and is not marked `true` in
    /// `already_drained_ranks`.
    pub fn drain_issued_control_uploads(
        &mut self,
        gate: &WholeStepGate,
        already_drained_ranks: &[bool],
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => g.drain_issued_control_uploads(gate, already_drained_ranks),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::InvalidFlight),
        }
    }

    /// Inject a failure on `upload_controls_async` for `(rank, write_idx)` on
    /// the next step (for testing post-H2D-submission drain and quarantine).
    pub fn inject_fail_next_control_upload(&mut self, rank: usize, write_idx: usize) {
        if let Self::Cuda(g) = self {
            g.whole_step.inject_fail_control_upload = Some((rank, write_idx));
        }
    }

    /// Inject a stream drain failure on the next `drain_issued_control_uploads`
    /// call (for testing permanent quarantine on control-upload drain failure).
    pub fn inject_fail_next_control_drain(&mut self) {
        if let Self::Cuda(g) = self {
            g.whole_step.inject_fail_control_drain = true;
        }
    }

    /// Number of per-rank control upload streams explicitly synchronized by
    /// `drain_issued_control_uploads`.
    pub fn drained_control_upload_count(&self) -> u64 {
        match self {
            Self::Cuda(g) => g.whole_step.drained_control_upload_count,
            Self::Local | Self::HostStagedCrossBackend(_) => 0,
        }
    }
}

/// Lazily allocated high-bandwidth staging for `payload > 128 KB` prefill.
struct PrefillStaging {
    capacity_bytes: usize,
    /// Portable pinned host staging (`P * capacity_bytes`, 64B-aligned per rank).
    host_stage: PortableMapped,
    /// Per-rank device receive buffers for peers (`[rank][peer_idx]`).
    dev_recv: Vec<Vec<PeerDeviceBuffer>>,
    /// Per-rank DtoH / peer-ready events.
    ready_events: Vec<PeerEvent>,
    /// Per-rank pointer table in portable mapped memory (`P * P * 8` bytes)
    /// for `P > 2` deterministic rank-order reduction.
    ptr_tables: PortableMapped,
    /// Device pointers of `ptr_tables` per rank.
    ptr_table_dev_ptrs: Vec<u64>,
    /// Last prefill flight that used these shared buffers (must drain before reuse).
    active_flight: Option<CommittedFlight>,
}

/// Per-sub-slot quarantine controller for zero-host-sync stream collectives.
///
/// Guarantees that whenever a partial enqueue fails and any rank's stream drain
/// fails, the affected ping-pong sub-slot is permanently quarantined:
/// - Future enqueue or staging reallocation on that sub-slot fails with
///   [`CollectiveError::SlotQuarantined`].
/// - Both the enqueue failure and the drain failure are surfaced via
///   [`CollectiveError::PartialEnqueueDrainFailed`].
/// - On [`Drop`], callers retain (`std::mem::forget`) any staging backing
///   associated with a quarantined sub-slot rather than freeing memory while
///   GPU DMA may still be active.
struct StreamSubSlotController {
    next_sub: usize,
    quarantined: [bool; PING_PONG_SUBSLOTS],
}

impl StreamSubSlotController {
    const fn new() -> Self {
        Self {
            next_sub: 0,
            quarantined: [false; PING_PONG_SUBSLOTS],
        }
    }

    const fn next_sub(&self) -> usize {
        self.next_sub
    }

    const fn is_quarantined(&self, sub: usize) -> bool {
        sub < PING_PONG_SUBSLOTS && self.quarantined[sub]
    }

    fn has_any_quarantined(&self) -> bool {
        self.quarantined.iter().any(|&q| q)
    }

    fn check_usable(&self, sub: usize) -> Result<(), CollectiveError> {
        if self.is_quarantined(sub) {
            return Err(CollectiveError::SlotQuarantined { slot: sub });
        }
        Ok(())
    }

    fn quarantine(&mut self, sub: usize) {
        if sub < PING_PONG_SUBSLOTS {
            self.quarantined[sub] = true;
        }
    }

    fn advance(&mut self) {
        self.next_sub = 1 - self.next_sub;
    }

    /// Record the outcome of an enqueue attempt on `sub`. On `Ok`, advances
    /// the ping-pong sub-slot. On `Err(enqueue_err)`, drains every rank
    /// `0..ranks` via `drain_rank` without discarding drain errors; if any
    /// rank fails to drain, permanently quarantines `sub` and returns
    /// [`CollectiveError::PartialEnqueueDrainFailed`].
    fn finish_or_drain<T, FDrain, EDrain>(
        &mut self,
        sub: usize,
        ranks: usize,
        outcome: Result<T, CollectiveError>,
        mut drain_rank: FDrain,
    ) -> Result<T, CollectiveError>
    where
        FDrain: FnMut(usize) -> Result<(), EDrain>,
        EDrain: std::fmt::Display,
    {
        match outcome {
            Ok(val) => {
                self.advance();
                Ok(val)
            }
            Err(enqueue_err) => {
                // Drain every rank's stream on partial enqueue failure so caller
                // leases are not dropped while a GPU may still read them. Never
                // discard drain errors; drain all ranks before reporting failure.
                let mut first_drain_err: Option<String> = None;
                for rank in 0..ranks {
                    if let Err(drain_err) = drain_rank(rank) {
                        if first_drain_err.is_none() {
                            first_drain_err = Some(format!("rank {rank}: {drain_err}"));
                        }
                    }
                }
                if let Some(drain_error) = first_drain_err {
                    self.quarantine(sub);
                    Err(CollectiveError::PartialEnqueueDrainFailed {
                        sub,
                        enqueue_error: enqueue_err.to_string(),
                        drain_error,
                    })
                } else {
                    Err(enqueue_err)
                }
            }
        }
    }
}

/// Native `P >= 2` CUDA collective group.
pub struct CudaCollectiveGroup {
    contexts: Vec<PeerContext>,
    streams: Vec<PeerStream>,
    kernels: Vec<CollectiveKernels>,
    transport: CollectiveTransport,
    batch_mem_op_supported: bool,
    wire_precision: CollectiveWirePrecision,
    ring: CollectiveRing,
    slot_stride_bytes: usize,
    max_decode_bytes: usize,
    /// Portable mapped decode staging (retained on Drop if any stream sub-slot
    /// is quarantined):
    /// `[slot][sub][rank]` -> offset `(slot * 2 + sub) * P * slot_stride_bytes + rank * slot_stride_bytes`.
    decode_stage: Option<PortableMapped>,
    decode_stage_dev_ptrs: Vec<u64>,
    /// Portable mapped 64B-aligned epoch words (retained on Drop if any stream
    /// sub-slot is quarantined):
    /// `[slot][sub][rank]` -> offset `((slot * 2 + sub) * P + rank) * 64`.
    epoch_flags: Option<PortableMapped>,
    epoch_flags_dev_ptrs: Vec<u64>,
    /// Portable mapped pointer tables for `P > 2` decode reductions (retained
    /// on Drop if any stream sub-slot is quarantined):
    /// `[rank][slot][sub][peer]` -> 8 bytes each.
    decode_ptr_tables: Option<PortableMapped>,
    decode_ptr_table_dev_ptrs: Vec<u64>,
    /// Per-slot, per-rank ping-pong cross-stream events (used in `CudaEvent` mode).
    sync_events: Vec<Vec<[PeerEvent; PING_PONG_SUBSLOTS]>>,
    /// Per-slot, per-rank completion events for draining flights.
    done_events: Vec<Vec<PeerEvent>>,
    /// Active in-flight ticket per slot (for automatic drain when ring wraps).
    slot_flights: Vec<Option<CommittedFlight>>,
    /// Lazily allocated high-bandwidth prefill staging.
    prefill: Option<PrefillStaging>,
    /// Total allocated staging slots (`ring_slots + 1`; last slot is dedicated
    /// to zero-host-sync stream-enqueued `all_reduce_add_residual_on_streams`).
    total_slots: usize,
    stream_slot: usize,
    stream_epoch: u32,
    /// Ping-pong sub-slot & permanent quarantine tracker for stream collectives.
    stream_slots: StreamSubSlotController,
    /// Two-way ping-pong prefill staging for zero-host-sync multi-layer
    /// `all_reduce_add_residual_on_streams` when `payload > 128 KB`.
    stream_prefill: [Option<PrefillStaging>; PING_PONG_SUBSLOTS],
    stream_prefill_done: Vec<[PeerEvent; PING_PONG_SUBSLOTS]>,
    stream_prefill_used: [bool; PING_PONG_SUBSLOTS],
    /// Portable mapped 64B-aligned `(max_val: f32, local_idx: u32)` per-rank
    /// staging for zero-DtoH device-side greedy readout.
    argmax_stage: Option<PortableMapped>,
    argmax_stage_dev_ptrs: Vec<u64>,
    argmax_done_events: Vec<PeerEvent>,
    /// Whole-step `DirectGraph` embedded collective state and abortable start gate.
    whole_step: WholeStepState,
    /// Copy-Engine DMA state for 2-microbatch pipelined prefill (`P == 2`).
    pipelined_prefill: Option<PipelinedPrefillState>,
    pipelined_prefill_lifecycle: PipelinedPrefillLifecycle,
}

/// Per-sub-slot phase for 2-microbatch pipelined prefill.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
enum PipelinedSubPhase {
    #[default]
    Idle,
    /// A start or finish operation began issuing work on rank 0 but has not yet
    /// completed all event records on both ranks. Rejects any further start or
    /// finish reuse on this sub-slot until `complete_drain(Ok(()))` succeeds.
    DrainOnly,
    /// Both ranks recorded `ev_compute_done`, `ev_dtoh_done`, and `ev_htod_done`
    /// using the snapshotted `wire_precision`.
    Started {
        elem_count: usize,
        wire_precision: CollectiveWirePrecision,
    },
    /// Both ranks recorded `ev_reduce_done` for the completed flight.
    Finished,
}

/// Pure-Rust lifecycle & quarantine state machine for 2-microbatch pipelined
/// prefill staging. Enforces that:
/// - `prepare_start` owns the compute stream identities and transitions the
///   sub-slot into `DrainOnly` before any rank issues work, rejecting double-
///   start, drain-only slots, or mismatched streams; `commit_start` publishes
///   `Started { elem_count, wire_precision }` ONLY after both ranks record
///   their start events;
/// - `prepare_finish` rejects unstarted or `DrainOnly` sub-slots, mismatched
///   `count`, or mismatched compute streams, transitions into `DrainOnly`, and
///   returns the snapshotted `wire_precision` from `commit_start`;
///   `commit_finish` publishes `Finished` ONLY after both ranks record
///   `ev_reduce_done`;
/// - grow refuses in-use sub-slots and quarantines (never drops/replaces
///   staging) if stream synchronization fails;
/// - drain synchronizes the owned compute streams (never silently skipping them
///   even if caller passes `&[]`), NEVER clears `sub_in_use` on failed sync,
///   and permanently quarantines staging on failure.
#[derive(Default, Debug, Clone)]
struct PipelinedPrefillLifecycle {
    sub_in_use: [bool; PING_PONG_SUBSLOTS],
    sub_phase: [PipelinedSubPhase; PING_PONG_SUBSLOTS],
    active_compute_streams: Option<[usize; 2]>,
    quarantined: bool,
}

impl PipelinedPrefillLifecycle {
    fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    #[cfg(test)]
    fn sub_in_use(&self) -> [bool; PING_PONG_SUBSLOTS] {
        self.sub_in_use
    }

    fn owned_compute_streams(&self) -> Option<[usize; 2]> {
        self.active_compute_streams
    }

    fn quarantine(&mut self) {
        self.quarantined = true;
    }

    fn check_grow<F>(&mut self, need_grow: bool, sync_streams: F) -> Result<bool, CollectiveError>
    where
        F: FnOnce() -> Result<(), CollectiveError>,
    {
        if self.quarantined {
            return Err(CollectiveError::SlotQuarantined { slot: 0 });
        }
        if !need_grow {
            return Ok(false);
        }
        if self.sub_in_use.iter().any(|&in_use| in_use) {
            return Err(CollectiveError::Backend(
                "cannot grow pipelined prefill staging while sub-slots are in use".into(),
            ));
        }
        if let Err(e) = sync_streams() {
            self.quarantined = true;
            return Err(e);
        }
        Ok(true)
    }

    /// Validate and arm `sub` for starting a flight, entering `DrainOnly` before
    /// any rank issues work. Caller MUST call `commit_start` ONLY after both
    /// ranks succeed in recording all start events.
    fn prepare_start(
        &mut self,
        sub: usize,
        compute_streams: [usize; 2],
    ) -> Result<bool, CollectiveError> {
        if self.quarantined {
            return Err(CollectiveError::SlotQuarantined { slot: sub });
        }
        if sub >= PING_PONG_SUBSLOTS {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill sub-slot {sub} out of range"
            )));
        }
        match self.sub_phase[sub] {
            PipelinedSubPhase::Idle | PipelinedSubPhase::Finished => {}
            PipelinedSubPhase::Started { .. } => {
                return Err(CollectiveError::Backend(format!(
                    "pipelined prefill sub-slot {sub} started twice without finish"
                )));
            }
            PipelinedSubPhase::DrainOnly => {
                return Err(CollectiveError::Backend(format!(
                    "pipelined prefill sub-slot {sub} is in drain-only state after partial issue"
                )));
            }
        }
        if let Some(prev) = self.active_compute_streams {
            if prev != compute_streams {
                return Err(CollectiveError::Backend(
                    "pipelined prefill compute stream identities changed mid-step".into(),
                ));
            }
        } else {
            self.active_compute_streams = Some(compute_streams);
        }
        let reusing = self.sub_in_use[sub];
        self.sub_in_use[sub] = true;
        self.sub_phase[sub] = PipelinedSubPhase::DrainOnly;
        Ok(reusing)
    }

    /// Publish `Started { elem_count, wire_precision }` ONLY after both ranks
    /// have recorded their start events.
    fn commit_start(
        &mut self,
        sub: usize,
        elem_count: usize,
        wire_precision: CollectiveWirePrecision,
    ) {
        debug_assert_eq!(self.sub_phase[sub], PipelinedSubPhase::DrainOnly);
        self.sub_phase[sub] = PipelinedSubPhase::Started {
            elem_count,
            wire_precision,
        };
    }

    /// Validate `sub` for finishing a flight, returning the snapshotted
    /// `wire_precision` and transitioning into `DrainOnly` before any rank
    /// launches kernels or records `ev_reduce_done`. Caller MUST call
    /// `commit_finish` ONLY after both ranks succeed in recording
    /// `ev_reduce_done`.
    fn prepare_finish(
        &mut self,
        sub: usize,
        elem_count: usize,
        compute_streams: [usize; 2],
    ) -> Result<CollectiveWirePrecision, CollectiveError> {
        if self.quarantined {
            return Err(CollectiveError::SlotQuarantined { slot: sub });
        }
        if sub >= PING_PONG_SUBSLOTS {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill sub-slot {sub} out of range"
            )));
        }
        if self.active_compute_streams != Some(compute_streams) {
            return Err(CollectiveError::Backend(
                "pipelined prefill finish compute stream identities do not match start".into(),
            ));
        }
        match self.sub_phase[sub] {
            PipelinedSubPhase::Started {
                elem_count: started,
                wire_precision,
            } if started == elem_count => {
                self.sub_phase[sub] = PipelinedSubPhase::DrainOnly;
                Ok(wire_precision)
            }
            PipelinedSubPhase::Started {
                elem_count: started,
                ..
            } => Err(CollectiveError::Backend(format!(
                "pipelined prefill finish elem_count mismatch on sub {sub}: started={started}, finish={elem_count}"
            ))),
            PipelinedSubPhase::DrainOnly => Err(CollectiveError::Backend(format!(
                "pipelined prefill sub-slot {sub} is in drain-only state after partial issue"
            ))),
            PipelinedSubPhase::Idle | PipelinedSubPhase::Finished => Err(CollectiveError::Backend(
                format!("pipelined prefill finish called on unstarted sub {sub}"),
            )),
        }
    }

    /// Publish `Finished` ONLY after both ranks have recorded `ev_reduce_done`.
    fn commit_finish(&mut self, sub: usize) {
        debug_assert_eq!(self.sub_phase[sub], PipelinedSubPhase::DrainOnly);
        self.sub_phase[sub] = PipelinedSubPhase::Finished;
    }

    fn complete_drain(
        &mut self,
        sync_result: Result<(), CollectiveError>,
    ) -> Result<(), CollectiveError> {
        if self.quarantined {
            return Err(CollectiveError::SlotQuarantined { slot: 0 });
        }
        match sync_result {
            Ok(()) => {
                self.sub_in_use = [false, false];
                self.sub_phase = [PipelinedSubPhase::Idle; PING_PONG_SUBSLOTS];
                self.active_compute_streams = None;
                Ok(())
            }
            Err(e) => {
                self.quarantined = true;
                Err(e)
            }
        }
    }
}

/// Number of full-duplex pipeline chunks per exposed (`Unsplit`) Copy-Engine
/// `AllReduce` barrier when `wire_bytes >= PREFILL_PIPE_CHUNK_THRESHOLD_BYTES`.
/// Pipelining `DtoH(k)` on `tx[r]` concurrently with `HtoD(k - 1)` on `rx[peer]`
/// reduces isolated barrier wire time from half-duplex `2 * B / BW` to
/// `((C + 1) / C) * B / BW` (~44% reduction at `C = 8`).
const PREFILL_PIPE_CHUNKS: usize = 8;
/// Below 3 MiB (or under `TwoMicrobatch`, where `DtoH/HtoD` already overlaps
/// with the other microbatch's compute), keep `C = 1` so extra per-chunk
/// `cuMemcpyAsync`/`cuEvent` host calls never outweigh duplex pipelining.
const PREFILL_PIPE_CHUNK_THRESHOLD_BYTES: usize = 3 * 1024 * 1024;

/// Partition `wire_bytes` into `1..=PREFILL_PIPE_CHUNKS` contiguous 64-byte-aligned
/// `(offset, len)` chunks covering `0..wire_bytes` exactly (including odd tails).
fn prefill_pipe_chunks(wire_bytes: usize, allow_chunking: bool) -> Vec<(usize, usize)> {
    if wire_bytes == 0 {
        return Vec::new();
    }
    if !allow_chunking || wire_bytes < PREFILL_PIPE_CHUNK_THRESHOLD_BYTES {
        return vec![(0, wire_bytes)];
    }
    let chunk_bytes = align_up(wire_bytes.div_ceil(PREFILL_PIPE_CHUNKS), 64);
    let mut chunks = Vec::with_capacity(PREFILL_PIPE_CHUNKS);
    let mut off = 0usize;
    while off < wire_bytes {
        let len = (wire_bytes - off).min(chunk_bytes);
        chunks.push((off, len));
        off += len;
    }
    chunks
}

/// If `writes` contains `>= 2` non-empty entries arranged strictly in ascending
/// device-address order with inter-write alignment padding `<= 64` bytes (a
/// single contiguous control slab), returns `Some((base_dev, total_span))`.
fn contiguous_control_span(writes: &[(u64, &[u8])]) -> Option<(u64, usize)> {
    let mut non_empty = 0usize;
    let mut base = 0u64;
    let mut prev_end = 0u64;
    for &(dst_dev, bytes) in writes {
        if bytes.is_empty() {
            continue;
        }
        let end = dst_dev.checked_add(bytes.len() as u64)?;
        if non_empty == 0 {
            base = dst_dev;
            prev_end = end;
        } else {
            if dst_dev < prev_end || dst_dev - prev_end > 64 {
                return None;
            }
            prev_end = end;
        }
        non_empty += 1;
    }
    if non_empty < 2 {
        return None;
    }
    usize::try_from(prev_end - base).ok().map(|span| (base, span))
}

struct PipelinedPrefillState {
    stride_bytes: usize,
    host_stage: PortableMapped,
    /// Dedicated per-rank Copy-Engine TX (`DtoH`) and RX (`HtoD`) streams for
    /// full-duplex PCIe Gen5 overlap (79–97 GB/s bidir/GPU vs 37–55 GB/s on a
    /// single shared comm stream).
    tx_streams: Vec<PeerStream>,
    rx_streams: Vec<PeerStream>,
    local_bf16: Vec<[PeerDeviceBuffer; PING_PONG_SUBSLOTS]>,
    peer_vram: Vec<[PeerDeviceBuffer; PING_PONG_SUBSLOTS]>,
    ev_compute_done: Vec<[PeerEvent; PING_PONG_SUBSLOTS]>,
    ev_dtoh_chunk: Vec<[[PeerEvent; PREFILL_PIPE_CHUNKS]; PING_PONG_SUBSLOTS]>,
    ev_dtoh_done: Vec<[PeerEvent; PING_PONG_SUBSLOTS]>,
    ev_htod_done: Vec<[PeerEvent; PING_PONG_SUBSLOTS]>,
    ev_reduce_done: Vec<[PeerEvent; PING_PONG_SUBSLOTS]>,
}

impl CudaCollectiveGroup {
    /// Initialize a `P >= 2` CUDA collective group.
    pub fn new(config: CudaCollectiveConfig) -> Result<Self, CollectiveError> {
        let ranks = config.ordinals.len();
        let ring = CollectiveRing::with_initial_epoch(
            ranks,
            config.ring_slots,
            config.initial_epoch,
        )?;
        let slot_stride_bytes = align_up(config.max_decode_bytes.max(64), 64);

        let mut contexts = Vec::with_capacity(ranks);
        let mut streams = Vec::with_capacity(ranks);
        let mut kernels = Vec::with_capacity(ranks);
        for &ordinal in &config.ordinals {
            let ctx = PeerContext::retain(ordinal)?;
            let stream = ctx.create_stream()?;
            let k = CollectiveKernels::load(&ctx)?;
            contexts.push(ctx);
            streams.push(stream);
            kernels.push(k);
        }

        // Probe pairwise P2P across all ordered pairs.
        let mut all_p2p = config.allow_direct_p2p;
        if all_p2p {
            'probe: for a in 0..ranks {
                for b in 0..ranks {
                    if a == b {
                        continue;
                    }
                    if !contexts[a].can_access_peer(&contexts[b]).unwrap_or(false) {
                        all_p2p = false;
                        break 'probe;
                    }
                }
            }
        }
        if all_p2p {
            for a in 0..ranks {
                for b in 0..ranks {
                    if a != b && contexts[a].enable_peer_access(&contexts[b]).is_err() {
                        all_p2p = false;
                        break;
                    }
                }
            }
        }

        // Allocate portable mapped decode staging + 64B-aligned epoch words
        // (ring_slots + 1 dedicated slot for zero-sync stream-enqueued collectives).
        let total_slots = config.ring_slots + 1;
        let stream_slot = config.ring_slots;
        let total_stage_bytes = total_slots * PING_PONG_SUBSLOTS * ranks * slot_stride_bytes;
        let decode_stage = contexts[0].alloc_portable_mapped(total_stage_bytes)?;
        let mut decode_stage_dev_ptrs = Vec::with_capacity(ranks);
        for ctx in &contexts {
            decode_stage_dev_ptrs.push(decode_stage.device_pointer_for(ctx)?);
        }

        let total_flag_bytes = total_slots * PING_PONG_SUBSLOTS * ranks * EPOCH_WORD_STRIDE;
        let epoch_flags = contexts[0].alloc_portable_mapped(total_flag_bytes)?;
        // Initialize every 64B-aligned epoch word to `config.initial_epoch`.
        let flag_word_count = total_slots * PING_PONG_SUBSLOTS * ranks;
        for idx in 0..flag_word_count {
            unsafe {
                let ptr = epoch_flags
                    .host_ptr()
                    .add(idx * EPOCH_WORD_STRIDE)
                    .cast::<u32>();
                std::ptr::write(ptr, config.initial_epoch);
            }
        }
        let mut epoch_flags_dev_ptrs = Vec::with_capacity(ranks);
        for ctx in &contexts {
            epoch_flags_dev_ptrs.push(epoch_flags.device_pointer_for(ctx)?);
        }

        // Allocate and populate decode pointer tables for P > 2 reductions.
        let total_table_entries = ranks * total_slots * PING_PONG_SUBSLOTS * ranks;
        let decode_ptr_tables = contexts[0].alloc_portable_mapped(total_table_entries * 8)?;
        let mut decode_ptr_table_dev_ptrs = Vec::with_capacity(ranks);
        for ctx in &contexts {
            decode_ptr_table_dev_ptrs.push(decode_ptr_tables.device_pointer_for(ctx)?);
        }
        for (rank, &stage_base) in decode_stage_dev_ptrs.iter().enumerate() {
            for slot in 0..total_slots {
                for sub in 0..PING_PONG_SUBSLOTS {
                    for peer in 0..ranks {
                        let entry_idx =
                            ((rank * total_slots + slot) * PING_PONG_SUBSLOTS + sub) * ranks
                                + peer;
                        let peer_stage_offset =
                            ((slot * PING_PONG_SUBSLOTS + sub) * ranks + peer) * slot_stride_bytes;
                        let dev_addr = stage_base + peer_stage_offset as u64;
                        unsafe {
                            let ptr = decode_ptr_tables
                                .host_ptr()
                                .add(entry_idx * 8)
                                .cast::<u64>();
                            std::ptr::write(ptr, dev_addr);
                        }
                    }
                }
            }
        }

        // Probe BatchMemOp live (NEVER gate on deprecated _V1 attribute).
        let sync_mode = match config.force_sync_mode {
            Some(mode) => mode,
            None => {
                if contexts[0].supports_graph_batch_mem_op()
                    && contexts[0].supports_stream_mem_op()
                {
                    let flag0 = epoch_flags_dev_ptrs[0];
                    let probe = contexts[0]
                        .stream_batch_mem_op(
                            &streams[0],
                            &[
                                (BatchOpKind::Write, flag0, config.initial_epoch),
                                (BatchOpKind::WaitGeq, flag0, config.initial_epoch),
                            ],
                        )
                        .and_then(|()| contexts[0].stream_synchronize(&streams[0]));
                    if probe.is_ok() {
                        HostSyncMode::BatchMemOp
                    } else {
                        HostSyncMode::CudaEvent
                    }
                } else {
                    HostSyncMode::CudaEvent
                }
            }
        };

        let batch_mem_op_supported = sync_mode == HostSyncMode::BatchMemOp;
        let transport = if all_p2p {
            CollectiveTransport::DirectP2p { verified: false }
        } else {
            CollectiveTransport::HostStaged { sync: sync_mode }
        };

        let mut sync_events = Vec::with_capacity(total_slots);
        let mut done_events = Vec::with_capacity(config.ring_slots);
        for slot in 0..total_slots {
            let mut slot_sync = Vec::with_capacity(ranks);
            for ctx in &contexts {
                slot_sync.push([ctx.create_event(false)?, ctx.create_event(false)?]);
            }
            sync_events.push(slot_sync);
            if slot < config.ring_slots {
                let mut slot_done = Vec::with_capacity(ranks);
                for ctx in &contexts {
                    slot_done.push(ctx.create_event(false)?);
                }
                done_events.push(slot_done);
            }
        }
        let mut stream_prefill_done = Vec::with_capacity(ranks);
        let mut argmax_done_events = Vec::with_capacity(ranks);
        for ctx in &contexts {
            stream_prefill_done.push([ctx.create_event(false)?, ctx.create_event(false)?]);
            argmax_done_events.push(ctx.create_event(false)?);
        }
        let argmax_stage = contexts[0].alloc_portable_mapped(ranks * EPOCH_WORD_STRIDE)?;
        let mut argmax_stage_dev_ptrs = Vec::with_capacity(ranks);
        for ctx in &contexts {
            argmax_stage_dev_ptrs.push(argmax_stage.device_pointer_for(ctx)?);
        }

        Ok(Self {
            contexts,
            streams,
            kernels,
            transport,
            batch_mem_op_supported,
            wire_precision: config.wire_precision,
            ring,
            slot_stride_bytes,
            max_decode_bytes: config.max_decode_bytes,
            decode_stage: Some(decode_stage),
            decode_stage_dev_ptrs,
            epoch_flags: Some(epoch_flags),
            epoch_flags_dev_ptrs,
            decode_ptr_tables: Some(decode_ptr_tables),
            decode_ptr_table_dev_ptrs,
            sync_events,
            done_events,
            slot_flights: vec![None; config.ring_slots],
            prefill: None,
            total_slots,
            stream_slot,
            stream_epoch: config.initial_epoch,
            stream_slots: StreamSubSlotController::new(),
            stream_prefill: [None, None],
            stream_prefill_done,
            stream_prefill_used: [false, false],
            argmax_stage: Some(argmax_stage),
            argmax_stage_dev_ptrs,
            argmax_done_events,
            whole_step: WholeStepState::new(),
            pipelined_prefill: None,
            pipelined_prefill_lifecycle: PipelinedPrefillLifecycle::default(),
        })
    }

    /// Number of participating CUDA ranks.
    pub fn ranks(&self) -> usize {
        self.contexts.len()
    }

    /// Active transport.
    pub fn transport(&self) -> CollectiveTransport {
        self.transport
    }

    /// Active wire precision for whole-step `AllReduce` staging payloads.
    pub fn wire_precision(&self) -> CollectiveWirePrecision {
        self.wire_precision
    }

    /// Explicitly select the wire precision for whole-step `AllReduce` staging
    /// payloads.
    pub fn set_wire_precision(&mut self, precision: CollectiveWirePrecision) {
        self.wire_precision = precision;
    }

    /// Context for `rank`.
    pub fn context(&self, rank: usize) -> &PeerContext {
        &self.contexts[rank]
    }

    /// Stream for `rank`.
    pub fn stream(&self, rank: usize) -> &PeerStream {
        &self.streams[rank]
    }

    /// Last committed epoch value.
    pub fn last_committed_epoch(&self) -> u32 {
        self.ring.last_committed_epoch()
    }

    /// Begin a two-phase staged submission (exposing cancel safety before GPU
    /// work is enqueued).
    pub fn begin_staged(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        steps: u32,
    ) -> Result<StagedFlight, CollectiveError> {
        if steps == 0 {
            return Err(CollectiveError::ZeroSteps);
        }
        self.drain_next_slot_if_busy()?;
        Ok(self.ring.begin_staged(dtype, count, steps)?)
    }

    /// Cancel an uncommitted staged submission without advancing hardware epochs.
    pub fn cancel_staged(&mut self, staged: StagedFlight) {
        self.ring.cancel_staged(staged);
    }

    fn stage_dev_ptr(&self, rank: usize, slot: usize, sub: usize, owner_rank: usize) -> u64 {
        let off =
            ((slot * PING_PONG_SUBSLOTS + sub) * self.ranks() + owner_rank) * self.slot_stride_bytes;
        self.decode_stage_dev_ptrs[rank] + off as u64
    }

    fn flag_dev_ptr(&self, rank: usize, slot: usize, sub: usize, owner_rank: usize) -> u64 {
        let off = ((slot * PING_PONG_SUBSLOTS + sub) * self.ranks() + owner_rank) * EPOCH_WORD_STRIDE;
        self.epoch_flags_dev_ptrs[rank] + off as u64
    }

    fn ptr_table_dev_ptr(&self, rank: usize, slot: usize, sub: usize) -> u64 {
        let entry_idx =
            ((rank * self.total_slots + slot) * PING_PONG_SUBSLOTS + sub) * self.ranks();
        self.decode_ptr_table_dev_ptrs[rank] + (entry_idx * 8) as u64
    }

    fn uses_batch_mem_op(&self) -> bool {
        matches!(
            self.transport,
            CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp
            } | CollectiveTransport::DirectP2p { .. }
        ) && self.contexts[0].supports_graph_batch_mem_op()
            && self.contexts[0].supports_stream_mem_op()
    }

    fn drain_next_slot_if_busy(&mut self) -> Result<(), CollectiveError> {
        if self.ring.next_slot_free() {
            return Ok(());
        }
        let slot = self.ring.next_slot();
        if let Some(flight) = self.slot_flights[slot] {
            self.drain(flight)?;
        }
        Ok(())
    }

    /// Synchronize ALL `P` ranks for `flight` and release its ring slot.
    pub fn drain(&mut self, flight: CommittedFlight) -> Result<(), CollectiveError> {
        let slot = flight.slot;
        for rank in 0..self.ranks() {
            self.contexts[rank].event_synchronize(&self.done_events[slot][rank])?;
        }
        self.ring.mark_all_drained(flight)?;
        if self.slot_flights[slot] == Some(flight) {
            self.slot_flights[slot] = None;
        }
        if let Some(prefill) = &mut self.prefill {
            if prefill.active_flight == Some(flight) {
                prefill.active_flight = None;
            }
        }
        Ok(())
    }

    /// Drain every currently in-flight collective across all slots and ranks.
    pub fn drain_all(&mut self) -> Result<(), CollectiveError> {
        let active: Vec<CommittedFlight> = self
            .slot_flights
            .iter()
            .filter_map(|opt| *opt)
            .collect();
        for flight in active {
            self.drain(flight)?;
        }
        Ok(())
    }

    /// Execute one in-place `AllReduce(SUM)` across `device_ptrs` (`len == P`).
    /// Dispatches to low-latency mapped staging when `payload <= 128 KB` and
    /// to high-bandwidth async DMA when `payload > 128 KB`.
    pub fn all_reduce_sum(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        device_ptrs: &[u64],
    ) -> Result<CommittedFlight, CollectiveError> {
        let ranks = self.ranks();
        if device_ptrs.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: device_ptrs.len(),
            });
        }
        let count_u32 = u32::try_from(count).map_err(|_| CollectiveError::CountOverflow { count })?;
        let payload_bytes = dtype
            .payload_bytes(count)
            .ok_or(CollectiveError::CountOverflow { count })?;

        // Drain next slot if ring is full, then seal & commit all P ranks together.
        self.drain_next_slot_if_busy()?;
        let mut staged = self.ring.begin_staged(dtype, count, 1)?;
        let layout = staged.layout();
        for rank in 0..ranks {
            staged.bind_rank(rank, layout)?;
        }
        let flight = self.ring.commit_staged(staged)?;
        self.slot_flights[flight.slot] = Some(flight);

        if payload_bytes == 0 {
            for rank in 0..ranks {
                self.contexts[rank].event_record(&self.done_events[flight.slot][rank], &self.streams[rank])?;
            }
            return Ok(flight);
        }

        if payload_bytes <= self.max_decode_bytes {
            self.submit_decode_direct(flight, dtype, count_u32, payload_bytes, device_ptrs)?;
        } else {
            self.submit_prefill_dma(flight, dtype, count_u32, payload_bytes, device_ptrs)?;
        }
        Ok(flight)
    }

    fn submit_decode_direct(
        &self,
        flight: CommittedFlight,
        dtype: CollectiveDType,
        count_u32: u32,
        payload_bytes: usize,
        device_ptrs: &[u64],
    ) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        let slot = flight.slot;
        let sub = 0usize;
        let epoch = flight.start_epoch;

        // Phase 1: each rank copies its local buffer into its mapped staging slice.
        for (rank, &src) in device_ptrs.iter().enumerate() {
            let dst = self.stage_dev_ptr(rank, slot, sub, rank);
            self.launch_copy_on_stream(rank, dst, src, payload_bytes)?;
        }

        // Phase 2: cross-rank synchronization (BatchMemOp primary, CUevent fallback).
        if self.uses_batch_mem_op() {
            for rank in 0..ranks {
                let ops = self.build_barrier_ops(rank, slot, sub, epoch);
                self.contexts[rank].stream_batch_mem_op(&self.streams[rank], &ops)?;
            }
        } else {
            for rank in 0..ranks {
                self.contexts[rank]
                    .event_record(&self.sync_events[slot][rank][sub], &self.streams[rank])?;
            }
            for rank in 0..ranks {
                for peer in 0..ranks {
                    if peer != rank {
                        self.contexts[rank].stream_wait_event(
                            &self.streams[rank],
                            &self.sync_events[slot][peer][sub],
                        )?;
                    }
                }
            }
        }

        // Phase 3: deterministic FP32 rank-order 0..P-1 reduction into device_ptrs[rank].
        for (rank, &dst) in device_ptrs.iter().enumerate() {
            if ranks == 2 {
                let s0 = self.stage_dev_ptr(rank, slot, sub, 0);
                let s1 = self.stage_dev_ptr(rank, slot, sub, 1);
                let mut p_dst = dst;
                let mut p_s0 = s0;
                let mut p_s1 = s1;
                let mut p_count = count_u32;
                let mut params: [*mut c_void; 4] = [
                    (&mut p_dst as *mut u64).cast(),
                    (&mut p_s0 as *mut u64).cast(),
                    (&mut p_s1 as *mut u64).cast(),
                    (&mut p_count as *mut u32).cast(),
                ];
                let func = self.kernels[rank].reduce_2(dtype);
                unsafe {
                    self.contexts[rank].launch_kernel(
                        &func,
                        grid_for(count_u32),
                        [BLOCK_THREADS, 1, 1],
                        0,
                        &self.streams[rank],
                        &mut params,
                    )?;
                }
            } else {
                let table = self.ptr_table_dev_ptr(rank, slot, sub);
                let mut p_dst = dst;
                let mut p_table = table;
                let mut p_ranks = ranks as u32;
                let mut p_count = count_u32;
                let mut params: [*mut c_void; 4] = [
                    (&mut p_dst as *mut u64).cast(),
                    (&mut p_table as *mut u64).cast(),
                    (&mut p_ranks as *mut u32).cast(),
                    (&mut p_count as *mut u32).cast(),
                ];
                let func = self.kernels[rank].reduce_n(dtype);
                unsafe {
                    self.contexts[rank].launch_kernel(
                        &func,
                        grid_for(count_u32),
                        [BLOCK_THREADS, 1, 1],
                        0,
                        &self.streams[rank],
                        &mut params,
                    )?;
                }
            }
            self.contexts[rank].event_record(&self.done_events[slot][rank], &self.streams[rank])?;
        }
        Ok(())
    }

    fn ensure_prefill_staging(&mut self, bytes: usize) -> Result<(), CollectiveError> {
        let need_alloc = match &self.prefill {
            Some(p) => p.capacity_bytes < bytes,
            None => true,
        };
        if let Some(active) = self.prefill.as_ref().and_then(|p| p.active_flight) {
            self.drain(active)?;
        }
        if !need_alloc {
            return Ok(());
        }
        let ranks = self.ranks();
        let cap = align_up(bytes.max(LOW_LATENCY_THRESHOLD_BYTES * 2), 4096);
        let host_stage = self.contexts[0].alloc_portable_mapped(ranks * cap)?;
        let mut dev_recv = Vec::with_capacity(ranks);
        let mut ready_events = Vec::with_capacity(ranks);
        for ctx in &self.contexts {
            let mut per_peer = Vec::with_capacity(ranks);
            for _ in 0..ranks {
                per_peer.push(ctx.alloc_device(cap)?);
            }
            dev_recv.push(per_peer);
            ready_events.push(ctx.create_event(false)?);
        }
        let ptr_tables = self.contexts[0].alloc_portable_mapped(ranks * ranks * 8)?;
        let mut ptr_table_dev_ptrs = Vec::with_capacity(ranks);
        for ctx in &self.contexts {
            ptr_table_dev_ptrs.push(ptr_tables.device_pointer_for(ctx)?);
        }
        self.prefill = Some(PrefillStaging {
            capacity_bytes: cap,
            host_stage,
            dev_recv,
            ready_events,
            ptr_tables,
            ptr_table_dev_ptrs,
            active_flight: None,
        });
        Ok(())
    }

    fn submit_prefill_dma(
        &mut self,
        flight: CommittedFlight,
        dtype: CollectiveDType,
        count_u32: u32,
        payload_bytes: usize,
        device_ptrs: &[u64],
    ) -> Result<(), CollectiveError> {
        self.ensure_prefill_staging(payload_bytes)?;
        let ranks = self.ranks();
        let slot = flight.slot;
        let is_p2p = matches!(self.transport, CollectiveTransport::DirectP2p { .. });
        let prefill = self.prefill.as_mut().expect("prefill staging allocated");
        prefill.active_flight = Some(flight);

        if is_p2p {
            for rank in 0..ranks {
                self.contexts[rank]
                    .event_record(&prefill.ready_events[rank], &self.streams[rank])?;
            }
            for rank in 0..ranks {
                for (peer, &peer_ptr) in device_ptrs.iter().enumerate() {
                    if peer == rank {
                        continue;
                    }
                    self.contexts[rank]
                        .stream_wait_event(&self.streams[rank], &prefill.ready_events[peer])?;
                    self.contexts[rank].memcpy_peer_async(
                        prefill.dev_recv[rank][peer].device_ptr(),
                        &self.contexts[rank],
                        peer_ptr,
                        &self.contexts[peer],
                        payload_bytes,
                        &self.streams[rank],
                    )?;
                }
            }
        } else {
            // HostStaged async DMA: DtoH -> EventRecord -> StreamWaitEvent -> HtoD.
            for (rank, &src_ptr) in device_ptrs.iter().enumerate() {
                let host_dst = unsafe {
                    prefill
                        .host_stage
                        .host_ptr()
                        .add(rank * prefill.capacity_bytes)
                };
                unsafe {
                    self.contexts[rank].memcpy_dtoh_async(
                        host_dst,
                        src_ptr,
                        payload_bytes,
                        &self.streams[rank],
                    )?;
                }
                self.contexts[rank]
                    .event_record(&prefill.ready_events[rank], &self.streams[rank])?;
            }
            for rank in 0..ranks {
                for peer in 0..ranks {
                    if peer == rank {
                        continue;
                    }
                    self.contexts[rank]
                        .stream_wait_event(&self.streams[rank], &prefill.ready_events[peer])?;
                    let host_src = unsafe {
                        prefill
                            .host_stage
                            .host_ptr()
                            .add(peer * prefill.capacity_bytes)
                    };
                    unsafe {
                        self.contexts[rank].memcpy_htod_async(
                            prefill.dev_recv[rank][peer].device_ptr(),
                            host_src,
                            payload_bytes,
                            &self.streams[rank],
                        )?;
                    }
                }
            }
        }

        // Local deterministic FP32 rank-order 0..P-1 reduction.
        for rank in 0..ranks {
            let dst = device_ptrs[rank];
            if ranks == 2 {
                let s0 = if rank == 0 {
                    device_ptrs[0]
                } else {
                    prefill.dev_recv[1][0].device_ptr()
                };
                let s1 = if rank == 1 {
                    device_ptrs[1]
                } else {
                    prefill.dev_recv[0][1].device_ptr()
                };
                let mut p_dst = dst;
                let mut p_s0 = s0;
                let mut p_s1 = s1;
                let mut p_count = count_u32;
                let mut params: [*mut c_void; 4] = [
                    (&mut p_dst as *mut u64).cast(),
                    (&mut p_s0 as *mut u64).cast(),
                    (&mut p_s1 as *mut u64).cast(),
                    (&mut p_count as *mut u32).cast(),
                ];
                let func = self.kernels[rank].reduce_2(dtype);
                unsafe {
                    self.contexts[rank].launch_kernel(
                        &func,
                        grid_for(count_u32),
                        [BLOCK_THREADS, 1, 1],
                        0,
                        &self.streams[rank],
                        &mut params,
                    )?;
                }
            } else {
                for peer in 0..ranks {
                    let src_ptr = if peer == rank {
                        device_ptrs[rank]
                    } else {
                        prefill.dev_recv[rank][peer].device_ptr()
                    };
                    let idx = rank * ranks + peer;
                    unsafe {
                        let ptr = prefill.ptr_tables.host_ptr().add(idx * 8).cast::<u64>();
                        std::ptr::write(ptr, src_ptr);
                    }
                }
                let table = prefill.ptr_table_dev_ptrs[rank] + (rank * ranks * 8) as u64;
                let mut p_dst = dst;
                let mut p_table = table;
                let mut p_ranks = ranks as u32;
                let mut p_count = count_u32;
                let mut params: [*mut c_void; 4] = [
                    (&mut p_dst as *mut u64).cast(),
                    (&mut p_table as *mut u64).cast(),
                    (&mut p_ranks as *mut u32).cast(),
                    (&mut p_count as *mut u32).cast(),
                ];
                let func = self.kernels[rank].reduce_n(dtype);
                unsafe {
                    self.contexts[rank].launch_kernel(
                        &func,
                        grid_for(count_u32),
                        [BLOCK_THREADS, 1, 1],
                        0,
                        &self.streams[rank],
                        &mut params,
                    )?;
                }
            }
            self.contexts[rank].event_record(&self.done_events[slot][rank], &self.streams[rank])?;
        }
        Ok(())
    }

    fn build_barrier_ops(
        &self,
        rank: usize,
        slot: usize,
        sub: usize,
        epoch: u32,
    ) -> Vec<(BatchOpKind, u64, u32)> {
        let ranks = self.ranks();
        let mut ops = Vec::with_capacity(ranks);
        ops.push((
            BatchOpKind::Write,
            self.flag_dev_ptr(rank, slot, sub, rank),
            epoch,
        ));
        for peer in 0..ranks {
            if peer != rank {
                ops.push((
                    BatchOpKind::WaitGeq,
                    self.flag_dev_ptr(rank, slot, sub, peer),
                    epoch,
                ));
            }
        }
        ops
    }

    fn launch_copy_on_stream(
        &self,
        rank: usize,
        dst: u64,
        src: u64,
        payload_bytes: usize,
    ) -> Result<(), CollectiveError> {
        self.launch_copy_on_stream_ref(rank, dst, src, payload_bytes, (&self.streams[rank]).into())
    }

    fn launch_copy_on_stream_ref(
        &self,
        rank: usize,
        dst: u64,
        src: u64,
        payload_bytes: usize,
        stream: PeerStreamRef,
    ) -> Result<(), CollectiveError> {
        let mut p_dst = dst;
        let mut p_src = src;
        if payload_bytes.is_multiple_of(16) && dst.is_multiple_of(16) && src.is_multiple_of(16) {
            let mut p_count = (payload_bytes / 16) as u32;
            let mut params: [*mut c_void; 3] = [
                (&mut p_dst as *mut u64).cast(),
                (&mut p_src as *mut u64).cast(),
                (&mut p_count as *mut u32).cast(),
            ];
            unsafe {
                self.contexts[rank].launch_kernel(
                    &self.kernels[rank].copy_v4_u32,
                    grid_for(p_count),
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )?;
            }
        } else {
            let mut p_count = (payload_bytes / 2) as u32;
            let mut params: [*mut c_void; 3] = [
                (&mut p_dst as *mut u64).cast(),
                (&mut p_src as *mut u64).cast(),
                (&mut p_count as *mut u32).cast(),
            ];
            unsafe {
                self.contexts[rank].launch_kernel(
                    &self.kernels[rank].copy_u16,
                    grid_for(p_count),
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        Ok(())
    }

    /// Whether stream collective ping-pong sub-slot `sub` is permanently quarantined.
    pub fn is_stream_sub_quarantined(&self, sub: usize) -> bool {
        self.stream_slots.is_quarantined(sub)
    }

    fn ensure_stream_prefill_staging(
        &mut self,
        sub: usize,
        bytes: usize,
    ) -> Result<(), CollectiveError> {
        self.stream_slots.check_usable(sub)?;
        let need_alloc = match &self.stream_prefill[sub] {
            Some(p) => p.capacity_bytes < bytes,
            None => true,
        };
        if !need_alloc {
            return Ok(());
        }
        // Only runs when growing prefill staging to a larger payload size:
        // drain prior uses of this ping-pong slot before reallocating. If any
        // rank's drain fails, permanently quarantine `sub` so its backing is
        // never reallocated or freed while DMA may still be active.
        if self.stream_prefill_used[sub] {
            for rank in 0..self.ranks() {
                if let Err(err) =
                    self.contexts[rank].event_synchronize(&self.stream_prefill_done[rank][sub])
                {
                    self.stream_slots.quarantine(sub);
                    return Err(err.into());
                }
            }
            self.stream_prefill_used[sub] = false;
        }
        let ranks = self.ranks();
        let cap = align_up(bytes.max(LOW_LATENCY_THRESHOLD_BYTES * 2), 4096);
        let host_stage = self.contexts[0].alloc_portable_mapped(ranks * cap)?;
        let mut dev_recv = Vec::with_capacity(ranks);
        let mut ready_events = Vec::with_capacity(ranks);
        for ctx in &self.contexts {
            let mut per_peer = Vec::with_capacity(ranks);
            for _ in 0..ranks {
                per_peer.push(ctx.alloc_device(cap)?);
            }
            dev_recv.push(per_peer);
            ready_events.push(ctx.create_event(false)?);
        }
        let ptr_tables = self.contexts[0].alloc_portable_mapped(ranks * ranks * 8)?;
        let mut ptr_table_dev_ptrs = Vec::with_capacity(ranks);
        for ctx in &self.contexts {
            ptr_table_dev_ptrs.push(ptr_tables.device_pointer_for(ctx)?);
        }
        self.stream_prefill[sub] = Some(PrefillStaging {
            capacity_bytes: cap,
            host_stage,
            dev_recv,
            ready_events,
            ptr_tables,
            ptr_table_dev_ptrs,
            active_flight: None,
        });
        Ok(())
    }

    /// Enqueue fused `residual[r] += sum_{k=0..P-1} partial[k]` directly onto
    /// caller-supplied per-rank CUDA compute streams with ZERO host sync.
    ///
    /// - `payload <= 128 KB` (decode): vectorized mapped staging + ping-pong
    ///   sub-buffer + `cuStreamBatchMemOp(WRITE_VALUE_32, WAIT_VALUE_32_GEQ)` +
    ///   fused `reduce_add_residual`.
    /// - `payload > 128 KB` (prefill): 2-way ping-pong async DMA
    ///   (`cuMemcpyDtoHAsync` + `cuEventRecord`/`cuStreamWaitEvent` +
    ///   `cuMemcpyHtoDAsync`, or `cuMemcpyPeerAsync` for `DirectP2p`) +
    ///   fused `reduce_add_residual`.
    ///
    /// On partial enqueue failure, synchronizes every rank's stream that
    /// already received work before returning the error so caller allocation
    /// leases are never freed while still in use by any GPU.
    ///
    /// # Safety
    /// Every pointer in `streams` must be a valid non-null `CUstream` belonging
    /// to rank `r`'s CUDA context, and `partial_ptrs[r]` / `residual_ptrs[r]`
    /// must remain valid until `streams[r]` completes.
    pub unsafe fn all_reduce_add_residual_on_streams(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        residual_ptrs: &[u64],
        streams: &[*mut c_void],
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        let ranks = self.ranks();
        if streams.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: streams.len(),
            });
        }
        let stream_refs: Vec<PeerStreamRef> = streams
            .iter()
            .map(|&raw| unsafe { PeerStreamRef::from_raw(raw) })
            .collect();
        let sub = self.stream_slots.next_sub();
        self.stream_slots.check_usable(sub)?;
        let outcome = self.enqueue_reduce_add_residual(
            sub,
            dtype,
            count,
            partial_ptrs,
            residual_ptrs,
            &stream_refs,
        );
        let contexts = &self.contexts;
        self.stream_slots.finish_or_drain(sub, ranks, outcome, |rank| {
            contexts[rank].stream_synchronize(stream_refs[rank])
        })
    }

    /// Wait on the host until every rank's compute stream has completed the
    /// stream collective recorded on ping-pong sub-slot `sub`.
    pub fn wait_stream_collective(&self, sub: usize) -> Result<(), CollectiveError> {
        for rank in 0..self.ranks() {
            self.contexts[rank].event_synchronize(&self.stream_prefill_done[rank][sub])?;
        }
        Ok(())
    }

    /// Enqueue 1-block device-side `argmax_f32` directly onto each participating
    /// rank's compute stream, writing `(max_val: f32, local_idx: u32)` into
    /// pinned host-mapped memory and recording `argmax_done_events[rank]`.
    ///
    /// # Safety
    /// Each non-`None` device pointer in `logit_ptrs[r]` must point to at least
    /// `counts[r]` valid `f32` elements on rank `r`, and each `streams[r]` must
    /// be a valid CUDA stream handle belonging to rank `r`'s context.
    pub unsafe fn enqueue_argmax_f32_on_streams(
        &self,
        logit_ptrs: &[Option<u64>],
        counts: &[usize],
        streams: &[*mut c_void],
    ) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        if logit_ptrs.len() != ranks || counts.len() != ranks || streams.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: logit_ptrs.len().min(counts.len()).min(streams.len()),
            });
        }
        for rank in 0..ranks {
            let Some(logit_ptr) = logit_ptrs[rank] else {
                continue;
            };
            let count_u32 = u32::try_from(counts[rank]).map_err(|_| {
                CollectiveError::CountOverflow {
                    count: counts[rank],
                }
            })?;
            let stream = unsafe { PeerStreamRef::from_raw(streams[rank]) };
            let mut p_out =
                self.argmax_stage_dev_ptrs[rank] + (rank * EPOCH_WORD_STRIDE) as u64;
            let mut p_logits = logit_ptr;
            let mut p_count = count_u32;
            let mut params: [*mut c_void; 3] = [
                (&mut p_out as *mut u64).cast(),
                (&mut p_logits as *mut u64).cast(),
                (&mut p_count as *mut u32).cast(),
            ];
            unsafe {
                self.contexts[rank].launch_kernel(
                    &self.kernels[rank].argmax_f32,
                    [1, 1, 1],
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )?;
            }
            self.contexts[rank].event_record(&self.argmax_done_events[rank], stream)?;
        }
        Ok(())
    }

    /// Synchronize the per-rank events recorded by [`Self::enqueue_argmax_f32_on_streams`].
    pub fn wait_argmax_f32(&self, participated: &[bool]) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        if participated.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: participated.len(),
            });
        }
        for (rank, &active) in participated.iter().enumerate() {
            if active {
                self.contexts[rank].event_synchronize(&self.argmax_done_events[rank])?;
            }
        }
        Ok(())
    }

    /// Read `(max_val, local_idx)` from pinned host-mapped memory for `rank`.
    pub fn read_argmax_f32(&self, rank: usize) -> Result<(f32, u32), CollectiveError> {
        if rank >= self.ranks() {
            return Err(CollectiveError::RankCountMismatch {
                expected: self.ranks(),
                actual: rank + 1,
            });
        }
        let stage = self
            .argmax_stage
            .as_ref()
            .ok_or_else(|| CollectiveError::Backend("argmax staging unavailable".into()))?;
        unsafe {
            let base = stage.host_ptr().add(rank * EPOCH_WORD_STRIDE);
            let val = std::ptr::read_volatile(base.cast::<f32>());
            let idx = std::ptr::read_volatile(base.add(4).cast::<u32>());
            Ok((val, idx))
        }
    }

    fn enqueue_reduce_add_residual(
        &mut self,
        sub: usize,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        residual_ptrs: &[u64],
        streams: &[PeerStreamRef],
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        let ranks = self.ranks();
        if partial_ptrs.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: partial_ptrs.len(),
            });
        }
        if residual_ptrs.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: residual_ptrs.len(),
            });
        }
        if streams.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: streams.len(),
            });
        }
        let count_u32 = u32::try_from(count).map_err(|_| CollectiveError::CountOverflow { count })?;
        let payload_bytes = dtype
            .payload_bytes(count)
            .ok_or(CollectiveError::CountOverflow { count })?;
        self.stream_epoch = self.stream_epoch.wrapping_add(1);
        let epoch = self.stream_epoch;

        if payload_bytes == 0 {
            for (rank, &stream) in streams.iter().enumerate() {
                self.contexts[rank]
                    .event_record(&self.stream_prefill_done[rank][sub], stream)?;
            }
            return Ok(StreamCollectiveTicket::Cuda { epoch, sub });
        }

        if payload_bytes <= self.max_decode_bytes {
            let slot = self.stream_slot;

            if self.uses_batch_mem_op() {
                // Fuse copy + BatchMemOp + reduce_add into ONE loop per rank so
                // each rank touches its CUDA context once per AllReduce (3x fewer
                // context switches) while remaining strictly lockstep-interleaved
                // per barrier across ranks.
                for rank in 0..ranks {
                    let dst = self.stage_dev_ptr(rank, slot, sub, rank);
                    self.launch_copy_on_stream_ref(
                        rank,
                        dst,
                        partial_ptrs[rank],
                        payload_bytes,
                        streams[rank],
                    )?;
                    let ops = self.build_barrier_ops(rank, slot, sub, epoch);
                    self.contexts[rank].stream_batch_mem_op(streams[rank], &ops)?;
                    let res_ptr = residual_ptrs[rank];
                    if ranks == 2 {
                        let s0 = self.stage_dev_ptr(rank, slot, sub, 0);
                        let s1 = self.stage_dev_ptr(rank, slot, sub, 1);
                        let mut p_res = res_ptr;
                        let mut p_s0 = s0;
                        let mut p_s1 = s1;
                        let mut p_count = count_u32;
                        let mut params: [*mut c_void; 4] = [
                            (&mut p_res as *mut u64).cast(),
                            (&mut p_s0 as *mut u64).cast(),
                            (&mut p_s1 as *mut u64).cast(),
                            (&mut p_count as *mut u32).cast(),
                        ];
                        let func = self.kernels[rank].reduce_add_2(dtype);
                        unsafe {
                            self.contexts[rank].launch_kernel(
                                &func,
                                grid_for(count_u32),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                streams[rank],
                                &mut params,
                            )?;
                        }
                    } else {
                        let table = self.ptr_table_dev_ptr(rank, slot, sub);
                        let mut p_res = res_ptr;
                        let mut p_table = table;
                        let mut p_ranks = ranks as u32;
                        let mut p_count = count_u32;
                        let mut params: [*mut c_void; 4] = [
                            (&mut p_res as *mut u64).cast(),
                            (&mut p_table as *mut u64).cast(),
                            (&mut p_ranks as *mut u32).cast(),
                            (&mut p_count as *mut u32).cast(),
                        ];
                        let func = self.kernels[rank].reduce_add_n(dtype);
                        unsafe {
                            self.contexts[rank].launch_kernel(
                                &func,
                                grid_for(count_u32),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                streams[rank],
                                &mut params,
                            )?;
                        }
                    }
                    self.contexts[rank]
                        .event_record(&self.stream_prefill_done[rank][sub], streams[rank])?;
                }
                return Ok(StreamCollectiveTicket::Cuda { epoch, sub });
            }

            // CUevent fallback path:
            // Phase 1: write each rank's partial buffer into its mapped staging slice.
            for (rank, &src) in partial_ptrs.iter().enumerate() {
                let dst = self.stage_dev_ptr(rank, slot, sub, rank);
                self.launch_copy_on_stream_ref(rank, dst, src, payload_bytes, streams[rank])?;
            }

            // Phase 2: cross-rank GPU-side CUevent barrier.
            for (rank, &stream) in streams.iter().enumerate() {
                self.contexts[rank].event_record(&self.sync_events[slot][rank][sub], stream)?;
            }
            for (rank, &stream) in streams.iter().enumerate() {
                for peer in 0..ranks {
                    if peer != rank {
                        self.contexts[rank].stream_wait_event(
                            stream,
                            &self.sync_events[slot][peer][sub],
                        )?;
                    }
                }
            }

            // Phase 3: fused deterministic FP32 rank-order 0..P-1 reduce + add residual.
            for (rank, &res_ptr) in residual_ptrs.iter().enumerate() {
                if ranks == 2 {
                    let s0 = self.stage_dev_ptr(rank, slot, sub, 0);
                    let s1 = self.stage_dev_ptr(rank, slot, sub, 1);
                    let mut p_res = res_ptr;
                    let mut p_s0 = s0;
                    let mut p_s1 = s1;
                    let mut p_count = count_u32;
                    let mut params: [*mut c_void; 4] = [
                        (&mut p_res as *mut u64).cast(),
                        (&mut p_s0 as *mut u64).cast(),
                        (&mut p_s1 as *mut u64).cast(),
                        (&mut p_count as *mut u32).cast(),
                    ];
                    let func = self.kernels[rank].reduce_add_2(dtype);
                    unsafe {
                        self.contexts[rank].launch_kernel(
                            &func,
                            grid_for(count_u32),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            streams[rank],
                            &mut params,
                        )?;
                    }
                } else {
                    let table = self.ptr_table_dev_ptr(rank, slot, sub);
                    let mut p_res = res_ptr;
                    let mut p_table = table;
                    let mut p_ranks = ranks as u32;
                    let mut p_count = count_u32;
                    let mut params: [*mut c_void; 4] = [
                        (&mut p_res as *mut u64).cast(),
                        (&mut p_table as *mut u64).cast(),
                        (&mut p_ranks as *mut u32).cast(),
                        (&mut p_count as *mut u32).cast(),
                    ];
                    let func = self.kernels[rank].reduce_add_n(dtype);
                    unsafe {
                        self.contexts[rank].launch_kernel(
                            &func,
                            grid_for(count_u32),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            streams[rank],
                            &mut params,
                        )?;
                    }
                }
                self.contexts[rank]
                    .event_record(&self.stream_prefill_done[rank][sub], streams[rank])?;
            }
            return Ok(StreamCollectiveTicket::Cuda { epoch, sub });
        }

        // High-bandwidth prefill path (> 128 KB): 2-way ping-pong async DMA
        // with GPU-side event waits (ZERO host sync per layer).
        self.ensure_stream_prefill_staging(sub, payload_bytes)?;
        let is_p2p = matches!(self.transport, CollectiveTransport::DirectP2p { .. });

        if self.stream_prefill_used[sub] {
            for (rank, &stream) in streams.iter().enumerate() {
                for peer in 0..ranks {
                    if peer != rank {
                        self.contexts[rank].stream_wait_event(
                            stream,
                            &self.stream_prefill_done[peer][sub],
                        )?;
                    }
                }
            }
        }

        let prefill = self.stream_prefill[sub]
            .as_mut()
            .expect("stream prefill staging allocated");

        if is_p2p {
            for (rank, &stream) in streams.iter().enumerate() {
                self.contexts[rank].event_record(&prefill.ready_events[rank], stream)?;
            }
            for (rank, &stream) in streams.iter().enumerate() {
                for (peer, &peer_ptr) in partial_ptrs.iter().enumerate() {
                    if peer == rank {
                        continue;
                    }
                    self.contexts[rank]
                        .stream_wait_event(stream, &prefill.ready_events[peer])?;
                    self.contexts[rank].memcpy_peer_async(
                        prefill.dev_recv[rank][peer].device_ptr(),
                        &self.contexts[rank],
                        peer_ptr,
                        &self.contexts[peer],
                        payload_bytes,
                        stream,
                    )?;
                }
            }
        } else {
            for (rank, &src_ptr) in partial_ptrs.iter().enumerate() {
                let host_dst = unsafe {
                    prefill
                        .host_stage
                        .host_ptr()
                        .add(rank * prefill.capacity_bytes)
                };
                unsafe {
                    self.contexts[rank].memcpy_dtoh_async(
                        host_dst,
                        src_ptr,
                        payload_bytes,
                        streams[rank],
                    )?;
                }
                self.contexts[rank].event_record(&prefill.ready_events[rank], streams[rank])?;
            }
            for (rank, &stream) in streams.iter().enumerate() {
                for peer in 0..ranks {
                    if peer == rank {
                        continue;
                    }
                    self.contexts[rank]
                        .stream_wait_event(stream, &prefill.ready_events[peer])?;
                    let host_src = unsafe {
                        prefill
                            .host_stage
                            .host_ptr()
                            .add(peer * prefill.capacity_bytes)
                    };
                    unsafe {
                        self.contexts[rank].memcpy_htod_async(
                            prefill.dev_recv[rank][peer].device_ptr(),
                            host_src,
                            payload_bytes,
                            stream,
                        )?;
                    }
                }
            }
        }

        for (rank, &res_ptr) in residual_ptrs.iter().enumerate() {
            if ranks == 2 {
                let s0 = if rank == 0 {
                    partial_ptrs[0]
                } else {
                    prefill.dev_recv[1][0].device_ptr()
                };
                let s1 = if rank == 1 {
                    partial_ptrs[1]
                } else {
                    prefill.dev_recv[0][1].device_ptr()
                };
                let mut p_res = res_ptr;
                let mut p_s0 = s0;
                let mut p_s1 = s1;
                let mut p_count = count_u32;
                let mut params: [*mut c_void; 4] = [
                    (&mut p_res as *mut u64).cast(),
                    (&mut p_s0 as *mut u64).cast(),
                    (&mut p_s1 as *mut u64).cast(),
                    (&mut p_count as *mut u32).cast(),
                ];
                let func = self.kernels[rank].reduce_add_2(dtype);
                unsafe {
                    self.contexts[rank].launch_kernel(
                        &func,
                        grid_for(count_u32),
                        [BLOCK_THREADS, 1, 1],
                        0,
                        streams[rank],
                        &mut params,
                    )?;
                }
            } else {
                for peer in 0..ranks {
                    let src_ptr = if peer == rank {
                        partial_ptrs[rank]
                    } else {
                        prefill.dev_recv[rank][peer].device_ptr()
                    };
                    let idx = rank * ranks + peer;
                    unsafe {
                        let ptr = prefill.ptr_tables.host_ptr().add(idx * 8).cast::<u64>();
                        std::ptr::write(ptr, src_ptr);
                    }
                }
                let table = prefill.ptr_table_dev_ptrs[rank] + (rank * ranks * 8) as u64;
                let mut p_res = res_ptr;
                let mut p_table = table;
                let mut p_ranks = ranks as u32;
                let mut p_count = count_u32;
                let mut params: [*mut c_void; 4] = [
                    (&mut p_res as *mut u64).cast(),
                    (&mut p_table as *mut u64).cast(),
                    (&mut p_ranks as *mut u32).cast(),
                    (&mut p_count as *mut u32).cast(),
                ];
                let func = self.kernels[rank].reduce_add_n(dtype);
                unsafe {
                    self.contexts[rank].launch_kernel(
                        &func,
                        grid_for(count_u32),
                        [BLOCK_THREADS, 1, 1],
                        0,
                        streams[rank],
                        &mut params,
                    )?;
                }
            }
            self.contexts[rank]
                .event_record(&self.stream_prefill_done[rank][sub], streams[rank])?;
        }
        self.stream_prefill_used[sub] = true;
        Ok(StreamCollectiveTicket::Cuda { epoch, sub })
    }

    /// Build a reusable CUDA Graph capturing `steps_per_graph` low-latency
    /// `AllReduce(SUM)` steps across all `P` ranks and all ring slots.
    pub fn build_decode_graph(
        &self,
        dtype: CollectiveDType,
        count: usize,
        device_ptrs: &[u64],
        steps_per_graph: u32,
    ) -> Result<CudaCollectiveGraph, CollectiveError> {
        let ranks = self.ranks();
        if device_ptrs.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: device_ptrs.len(),
            });
        }
        if steps_per_graph == 0 {
            return Err(CollectiveError::ZeroSteps);
        }
        let count_u32 = u32::try_from(count).map_err(|_| CollectiveError::CountOverflow { count })?;
        let payload_bytes = dtype
            .payload_bytes(count)
            .ok_or(CollectiveError::CountOverflow { count })?;
        if payload_bytes > self.max_decode_bytes {
            return Err(CollectiveError::DecodePayloadTooLarge {
                bytes: payload_bytes,
                max: self.max_decode_bytes,
            });
        }

        let slots = self.ring.slot_count();
        let use_batch = self.uses_batch_mem_op();
        let mut all_graphs = Vec::with_capacity(slots);
        let mut all_execs = Vec::with_capacity(slots);
        let mut all_mem_op_nodes = Vec::with_capacity(slots);
        let mut nodes_per_rank = 0usize;

        for slot in 0..slots {
            let mut slot_graphs = Vec::with_capacity(ranks);
            let mut slot_execs = Vec::with_capacity(ranks);
            let mut slot_mem_nodes = Vec::with_capacity(ranks);

            for (rank, &local_buf) in device_ptrs.iter().enumerate() {
                let mut graph = PeerGraph::new(&self.contexts[rank])?;
                let mut rank_mem_nodes = Vec::with_capacity(steps_per_graph as usize);
                let mut node_count = 0usize;

                for step in 0..steps_per_graph {
                    let sub = (step as usize) % PING_PONG_SUBSLOTS;
                    let stage_dst = self.stage_dev_ptr(rank, slot, sub, rank);

                    // 1. Copy local buffer to mapped staging slice.
                    let mut p_dst = stage_dst;
                    let mut p_src = local_buf;
                    if payload_bytes.is_multiple_of(16)
                        && stage_dst.is_multiple_of(16)
                        && local_buf.is_multiple_of(16)
                    {
                        let mut p_cnt = (payload_bytes / 16) as u32;
                        let mut params: [*mut c_void; 3] = [
                            (&mut p_dst as *mut u64).cast(),
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        unsafe {
                            graph.add_kernel_node(
                                &self.kernels[rank].copy_v4_u32,
                                grid_for(p_cnt),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                &mut params,
                            )?;
                        }
                    } else {
                        let mut p_cnt = (payload_bytes / 2) as u32;
                        let mut params: [*mut c_void; 3] = [
                            (&mut p_dst as *mut u64).cast(),
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        unsafe {
                            graph.add_kernel_node(
                                &self.kernels[rank].copy_u16,
                                grid_for(p_cnt),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                &mut params,
                            )?;
                        }
                    }
                    node_count += 1;

                    // 2. Barrier node (BatchMemOp primary, CUevent fallback).
                    if use_batch {
                        let ops = self.build_barrier_ops(rank, slot, sub, 0);
                        let node = graph.add_batch_mem_op_node(&ops)?;
                        rank_mem_nodes.push(node);
                        node_count += 1;
                    } else {
                        graph.add_event_record_node(&self.sync_events[slot][rank][sub])?;
                        node_count += 1;
                        for peer in 0..ranks {
                            if peer != rank {
                                graph.add_event_wait_node(&self.sync_events[slot][peer][sub])?;
                                node_count += 1;
                            }
                        }
                    }

                    // 3. Deterministic FP32 rank-order 0..P-1 reduction kernel.
                    if ranks == 2 {
                        let s0 = self.stage_dev_ptr(rank, slot, sub, 0);
                        let s1 = self.stage_dev_ptr(rank, slot, sub, 1);
                        let mut p_dst = local_buf;
                        let mut p_s0 = s0;
                        let mut p_s1 = s1;
                        let mut p_cnt = count_u32;
                        let mut params: [*mut c_void; 4] = [
                            (&mut p_dst as *mut u64).cast(),
                            (&mut p_s0 as *mut u64).cast(),
                            (&mut p_s1 as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        let func = self.kernels[rank].reduce_2(dtype);
                        unsafe {
                            graph.add_kernel_node(
                                &func,
                                grid_for(count_u32),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                &mut params,
                            )?;
                        }
                    } else {
                        let table = self.ptr_table_dev_ptr(rank, slot, sub);
                        let mut p_dst = local_buf;
                        let mut p_table = table;
                        let mut p_ranks = ranks as u32;
                        let mut p_cnt = count_u32;
                        let mut params: [*mut c_void; 4] = [
                            (&mut p_dst as *mut u64).cast(),
                            (&mut p_table as *mut u64).cast(),
                            (&mut p_ranks as *mut u32).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        let func = self.kernels[rank].reduce_n(dtype);
                        unsafe {
                            graph.add_kernel_node(
                                &func,
                                grid_for(count_u32),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                &mut params,
                            )?;
                        }
                    }
                    node_count += 1;
                }

                let exec = graph.instantiate()?;
                exec.upload(&self.streams[rank])?;
                nodes_per_rank = node_count;
                slot_graphs.push(graph);
                slot_execs.push(exec);
                slot_mem_nodes.push(rank_mem_nodes);
            }

            all_graphs.push(slot_graphs);
            all_execs.push(slot_execs);
            all_mem_op_nodes.push(slot_mem_nodes);
        }

        for rank in 0..ranks {
            self.contexts[rank].stream_synchronize(&self.streams[rank])?;
        }

        Ok(CudaCollectiveGraph {
            ranks,
            dtype,
            count,
            steps_per_graph,
            nodes_per_rank,
            _graphs: all_graphs,
            execs: all_execs,
            mem_op_nodes: all_mem_op_nodes,
        })
    }

    /// Launch one replay of `graph` on the next ring slot, updating `BatchMemOp`
    /// epoch parameters in place via `cuGraphExecBatchMemOpNodeSetParams`.
    pub fn launch_decode_graph(
        &mut self,
        graph: &CudaCollectiveGraph,
    ) -> Result<CommittedFlight, CollectiveError> {
        let ranks = self.ranks();
        if graph.ranks != ranks {
            return Err(CollectiveError::GraphMismatch);
        }

        // Drain oldest slot if ring is full (lookahead pipelining safety).
        self.drain_next_slot_if_busy()?;
        let mut staged =
            self.ring
                .begin_staged(graph.dtype, graph.count, graph.steps_per_graph)?;
        let layout = staged.layout();
        for rank in 0..ranks {
            staged.bind_rank(rank, layout)?;
        }
        let flight = self.ring.commit_staged(staged)?;
        self.slot_flights[flight.slot] = Some(flight);

        let slot = flight.slot;
        for rank in 0..ranks {
            let mem_nodes = &graph.mem_op_nodes[slot][rank];
            for (step_idx, &node) in mem_nodes.iter().enumerate() {
                let sub = step_idx % PING_PONG_SUBSLOTS;
                let epoch = flight.start_epoch.wrapping_add(step_idx as u32);
                let ops = self.build_barrier_ops(rank, slot, sub, epoch);
                graph.execs[slot][rank].set_batch_mem_op_node(node, &ops)?;
            }
        }
        for rank in 0..ranks {
            graph.execs[slot][rank].launch(&self.streams[rank])?;
            self.contexts[rank].event_record(&self.done_events[slot][rank], &self.streams[rank])?;
        }
        Ok(flight)
    }
    /// True iff this CUDA group supports whole-step `DirectGraph` embedded
    /// collectives (`HostStaged` + `BatchMemOp` OR `DirectP2p` + `BatchMemOp`).
    pub fn supports_whole_step_graph(&self) -> bool {
        match self.transport {
            CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            } => true,
            CollectiveTransport::DirectP2p { .. } => self.batch_mem_op_supported,
            CollectiveTransport::HostStaged { .. } => false,
        }
    }

    fn whole_step_uses_p2p(&self) -> bool {
        matches!(self.transport, CollectiveTransport::DirectP2p { .. })
            && self.whole_step.staging.is_none()
    }

    /// Prepare the abortable start/commit gate, per-barrier flags, and 2-way
    /// ping-pong staging for a whole-step graph with `num_barriers` collective
    /// barriers and payloads up to `max_elem_bytes` bytes each.
    pub fn prepare_whole_step(
        &mut self,
        num_barriers: usize,
        max_elem_bytes: usize,
    ) -> Result<WholeStepGate, CollectiveError> {
        // Validate ALL layout sizes with checked arithmetic BEFORE reserving a
        // flight on `controller` or mutating/allocating any backing.
        let ranks = self.ranks();
        let layout_plan = WholeStepLayoutPlan::plan(
            ranks,
            num_barriers,
            max_elem_bytes,
            self.whole_step.flags_capacity_barriers,
            self.whole_step.stage_stride_bytes,
        )?;

        // Reserve idle flight state FIRST before growing, replacing, or
        // zeroing any mapped/device buffers so a refused `prepare_whole_step`
        // while a flight is active preserves all live addresses and flags.
        let gate = self.whole_step.controller.begin(num_barriers)?;

        let setup_res = (|| -> Result<(), CollectiveError> {
            // 1. Lazily allocate the 64B-aligned `start_gate` word.
            if self.whole_step.start_gate.is_none() {
                self.whole_step.bump_layout_generation();
                let mapped = self.contexts[0].alloc_portable_mapped(EPOCH_WORD_STRIDE)?;
                let mut dev_ptrs = Vec::with_capacity(ranks);
                for ctx in &self.contexts {
                    dev_ptrs.push(mapped.device_pointer_for(ctx)?);
                }
                self.whole_step.start_gate = Some(mapped);
                self.whole_step.start_gate_dev_ptrs = dev_ptrs;
            }

            // 2. Dynamically grow per-barrier `flags` (`B * P` 64B-aligned u32 words).
            if let Some((cap, total_bytes)) = layout_plan.grow_flags {
                self.whole_step.bump_layout_generation();
                let mapped = self.contexts[0].alloc_portable_mapped(total_bytes)?;
                let mut dev_ptrs = Vec::with_capacity(ranks);
                for ctx in &self.contexts {
                    dev_ptrs.push(mapped.device_pointer_for(ctx)?);
                }
                self.whole_step.flags = Some(mapped);
                self.whole_step.flags_dev_ptrs = dev_ptrs;
                self.whole_step.flags_capacity_barriers = cap;
            }

            // 3. Dynamically grow 2-way ping-pong `staging` (`2 * P * stride` host-mapped
            //    for `HostStaged`, or per-rank VRAM `2 * stride` for `DirectP2p`) + `P > 2` ptr tables.
            if let Some((needed_stride, ptr_table_bytes)) = layout_plan.grow_staging {
                let ptr_tables = self.contexts[0].alloc_portable_mapped(ptr_table_bytes)?;
                let mut table_dev_ptrs = Vec::with_capacity(ranks);
                for ctx in &self.contexts {
                    table_dev_ptrs.push(ptr_tables.device_pointer_for(ctx)?);
                }

                let try_p2p = matches!(self.transport, CollectiveTransport::DirectP2p { .. });
                let grow_res = grow_whole_step_staging_buffers(
                    ranks,
                    needed_stride,
                    try_p2p,
                    &mut self.whole_step.layout_generation,
                    &mut self.whole_step.p2p_staging,
                    &mut self.whole_step.staging,
                    &mut self.whole_step.staging_dev_ptrs,
                    &mut self.whole_step.stage_stride_bytes,
                    |rank, per_rank_bytes| {
                        self.contexts[rank]
                            .free_memory_bytes()
                            .map(|free| free >= per_rank_bytes)
                            .unwrap_or(false)
                    },
                    |rank, per_rank_bytes| {
                        let buf = self.contexts[rank].alloc_device(per_rank_bytes)?;
                        let ptr = buf.device_ptr();
                        Ok::<_, CollectiveError>((buf, ptr))
                    },
                    |total_bytes| {
                        let mapped = self.contexts[0].alloc_portable_mapped(total_bytes)?;
                        let mut dev_ptrs = Vec::with_capacity(ranks);
                        for ctx in &self.contexts {
                            dev_ptrs.push(mapped.device_pointer_for(ctx)?);
                        }
                        Ok::<_, CollectiveError>((mapped, dev_ptrs))
                    },
                );
                let used_p2p = match grow_res {
                    Ok(v) => v,
                    Err(e) => {
                        self.whole_step.ptr_tables = None;
                        self.whole_step.ptr_table_dev_ptrs.clear();
                        return Err(e);
                    }
                };
                if used_p2p {
                    for rank in 0..ranks {
                        for sub in 0..PING_PONG_SUBSLOTS {
                            for peer in 0..ranks {
                                let idx = (rank * PING_PONG_SUBSLOTS + sub) * ranks + peer;
                                let addr = self.whole_step.staging_dev_ptrs[peer]
                                    + (sub * needed_stride) as u64;
                                unsafe {
                                    let ptr = ptr_tables.host_ptr().add(idx * 8).cast::<u64>();
                                    std::ptr::write(ptr, addr);
                                }
                            }
                        }
                    }
                } else {
                    for (rank, &stage_base) in
                        self.whole_step.staging_dev_ptrs.iter().enumerate()
                    {
                        for sub in 0..PING_PONG_SUBSLOTS {
                            for peer in 0..ranks {
                                let idx = (rank * PING_PONG_SUBSLOTS + sub) * ranks + peer;
                                let off = (sub * ranks + peer) * needed_stride;
                                let addr = stage_base + off as u64;
                                unsafe {
                                    let ptr = ptr_tables.host_ptr().add(idx * 8).cast::<u64>();
                                    std::ptr::write(ptr, addr);
                                }
                            }
                        }
                    }
                }
                self.whole_step.ptr_tables = Some(ptr_tables);
                self.whole_step.ptr_table_dev_ptrs = table_dev_ptrs;
            }

            // 4. Verify `start_gate == 0` and zero `flags[0..num_barriers * P]`.
            let gate_word = unsafe {
                &*(self
                    .whole_step
                    .start_gate
                    .as_ref()
                    .expect("start_gate allocated")
                    .host_ptr()
                    .cast::<std::sync::atomic::AtomicU32>())
            };
            assert_eq!(
                gate_word.load(std::sync::atomic::Ordering::Acquire),
                0,
                "whole-step start_gate must be 0 before prepare_whole_step"
            );
            if let Some(flags) = &self.whole_step.flags {
                let total_words = num_barriers * ranks;
                for idx in 0..total_words {
                    let word = unsafe {
                        &*(flags
                            .host_ptr()
                            .add(idx * EPOCH_WORD_STRIDE)
                            .cast::<std::sync::atomic::AtomicU32>())
                    };
                    word.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
            Ok(())
        })();

        if let Err(e) = setup_res {
            self.whole_step.controller.cancel_begin(gate);
            return Err(e);
        }

        self.whole_step.issued_control_uploads.clear();
        self.whole_step.issued_control_uploads.resize(ranks, None);
        Ok(gate)
    }

    /// Leading `start_gate == 1` wait op for `rank`.
    ///
    /// Uses a 1-thread PTX kernel (`seismic_wait_u32_eq`) rather than
    /// `cuGraphAddBatchMemOpNode` so the compiled whole-step `CUgraphExec`
    /// contains zero `BatchMemOp` nodes and stays on the CUDA hardware
    /// indirect-graph-launch fast path (`~30-80 us` vs `~1.1 ms`).
    pub fn start_gate_wait_op(&self, rank: usize) -> Result<DirectExternalOp, CollectiveError> {
        let addr = *self
            .whole_step
            .start_gate_dev_ptrs
            .get(rank)
            .ok_or(CollectiveError::RankCountMismatch {
                expected: self.ranks(),
                actual: rank,
            })?;
        let module = self.kernels[rank].module();
        let mut param_bytes = Vec::with_capacity(12);
        param_bytes.extend_from_slice(&addr.to_le_bytes());
        param_bytes.extend_from_slice(&1u32.to_le_bytes());
        // SAFETY: `wait_u32_eq` belongs to `module` (retained via `Arc`), ABI
        // is `(u64 addr, u32 val)`, and `start_gate` is a valid 64B-aligned
        // portable mapped allocation retained across Drop on quarantine.
        Ok(unsafe {
            DirectExternalOp::kernel(
                self.kernels[rank].wait_u32_eq,
                module,
                [1, 1, 1],
                [1, 1, 1],
                0,
                param_bytes,
                vec![0, 8],
            )
        })
    }

    fn whole_step_flag_dev_ptr(&self, rank: usize, barrier_idx: usize, owner_rank: usize) -> u64 {
        let ranks = self.ranks();
        let word_idx = barrier_idx * ranks + owner_rank;
        self.whole_step.flags_dev_ptrs[rank] + (word_idx * EPOCH_WORD_STRIDE) as u64
    }

    fn whole_step_stage_dev_ptr(&self, rank: usize, sub: usize, owner_rank: usize) -> u64 {
        if self.whole_step_uses_p2p() {
            return self.whole_step.staging_dev_ptrs[owner_rank]
                + (sub * self.whole_step.stage_stride_bytes) as u64;
        }
        let ranks = self.ranks();
        let off = (sub * ranks + owner_rank) * self.whole_step.stage_stride_bytes;
        self.whole_step.staging_dev_ptrs[rank] + off as u64
    }

    fn whole_step_ptr_table_dev_ptr(&self, rank: usize, sub: usize) -> u64 {
        let ranks = self.ranks();
        let idx = (rank * PING_PONG_SUBSLOTS + sub) * ranks;
        self.whole_step.ptr_table_dev_ptrs[rank] + (idx * 8) as u64
    }

    /// Build the 3 embedded ops (`copy -> BatchMemOp -> reduce_add_residual_f32`)
    /// for `rank` at `barrier_idx`, honoring `self.wire_precision` (`ExactF32`
    /// exact route or explicitly admitted `LossyBf16` wire compression) and
    /// `self.transport` (`HostStaged` or `DirectP2p` peer VRAM staging).
    pub fn barrier_all_reduce_add_residual_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        partial_ptr: u64,
        residual_ptr: u64,
    ) -> Result<Vec<DirectExternalOp>, CollectiveError> {
        let ranks = self.ranks();
        if rank >= ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: rank,
            });
        }
        let count_u32 =
            u32::try_from(elem_count).map_err(|_| CollectiveError::CountOverflow { count: elem_count })?;
        let payload_bytes = CollectiveDType::F32
            .payload_bytes(elem_count)
            .ok_or(CollectiveError::CountOverflow { count: elem_count })?;
        let sub = barrier_idx % PING_PONG_SUBSLOTS;
        let stage_dst = self.whole_step_stage_dev_ptr(rank, sub, rank);
        let module = self.kernels[rank].module();

        // Fast path for `P == 2` small/decode payloads (`<= 16384` F32 elems =
        // 64 KiB, aligned): single 1-CTA fused kernel doing
        // `copy -> bar.sync -> sys-release flag / sys-acquire spin -> bar.sync -> reduce+add`.
        // Collapses 3 graph nodes (including `BatchMemOp`) into 1 pure kernel
        // node, unlocking CUDA hardware graph launch and eliminating inter-kernel gaps.
        if ranks == 2
            && elem_count <= 16384
            && elem_count.is_multiple_of(4)
            && partial_ptr.is_multiple_of(16)
            && residual_ptr.is_multiple_of(16)
        {
            let peer = 1 - rank;
            let peer_stage = self.whole_step_stage_dev_ptr(rank, sub, peer);
            let stage_align = match self.wire_precision {
                CollectiveWirePrecision::ExactF32 => 16,
                CollectiveWirePrecision::LossyBf16 => 8,
            };
            if stage_dst.is_multiple_of(stage_align) && peer_stage.is_multiple_of(stage_align) {
                let own_flag = self.whole_step_flag_dev_ptr(rank, barrier_idx, rank);
                let peer_flag = self.whole_step_flag_dev_ptr(rank, barrier_idx, peer);
                let count_v4 = count_u32 / 4;
                let mut param_bytes = Vec::with_capacity(52);
                param_bytes.extend_from_slice(&residual_ptr.to_le_bytes());
                param_bytes.extend_from_slice(&partial_ptr.to_le_bytes());
                param_bytes.extend_from_slice(&stage_dst.to_le_bytes());
                param_bytes.extend_from_slice(&peer_stage.to_le_bytes());
                param_bytes.extend_from_slice(&own_flag.to_le_bytes());
                param_bytes.extend_from_slice(&peer_flag.to_le_bytes());
                param_bytes.extend_from_slice(&count_v4.to_le_bytes());
                let func = match self.wire_precision {
                    CollectiveWirePrecision::ExactF32 => {
                        self.kernels[rank].all_reduce_add_fused_1cta_f32_2
                    }
                    CollectiveWirePrecision::LossyBf16 => {
                        self.kernels[rank].all_reduce_add_fused_1cta_bf16_2
                    }
                };
                // SAFETY: `func` belongs to `module` (retained via `Arc`), ABI
                // matches `(res, partial, own_stage, peer_stage, own_flag, peer_flag, count_v4)`,
                // single CTA (`[1, 1, 1] x [256, 1, 1]`) guarantees grid-wide copy
                // completion before flag publication via `bar.sync 0` + `fence.sc.sys`.
                let fused_op = unsafe {
                    DirectExternalOp::kernel(
                        func,
                        module,
                        [1, 1, 1],
                        [BLOCK_THREADS, 1, 1],
                        0,
                        param_bytes,
                        vec![0, 8, 16, 24, 32, 40, 48],
                    )
                };
                return Ok(vec![fused_op]);
            }
        }

        // 1. Copy `partial_ptr` -> `staging[sub][rank]` (packing FP32 -> BF16
        //    when `LossyBf16` is explicitly admitted, halving wire traffic).
        let copy_op = match self.wire_precision {
            CollectiveWirePrecision::ExactF32 => {
                if payload_bytes.is_multiple_of(16)
                    && stage_dst.is_multiple_of(16)
                    && partial_ptr.is_multiple_of(16)
                {
                    let cnt = (payload_bytes / 16) as u32;
                    let mut param_bytes = Vec::with_capacity(20);
                    param_bytes.extend_from_slice(&stage_dst.to_le_bytes());
                    param_bytes.extend_from_slice(&partial_ptr.to_le_bytes());
                    param_bytes.extend_from_slice(&cnt.to_le_bytes());
                    // SAFETY: `copy_v4_u32` belongs to `module` (retained via `Arc`),
                    // parameter layout `(u64 dst, u64 src, u32 cnt)` matches PTX ABI,
                    // and staging/partial buffers outlive GPU completion.
                    unsafe {
                        DirectExternalOp::kernel(
                            self.kernels[rank].copy_v4_u32,
                            module.clone(),
                            grid_for(cnt),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            param_bytes,
                            vec![0, 8, 16],
                        )
                    }
                } else {
                    let cnt = (payload_bytes / 2) as u32;
                    let mut param_bytes = Vec::with_capacity(20);
                    param_bytes.extend_from_slice(&stage_dst.to_le_bytes());
                    param_bytes.extend_from_slice(&partial_ptr.to_le_bytes());
                    param_bytes.extend_from_slice(&cnt.to_le_bytes());
                    // SAFETY: `copy_u16` belongs to `module` (retained via `Arc`),
                    // parameter layout `(u64 dst, u64 src, u32 cnt)` matches PTX ABI.
                    unsafe {
                        DirectExternalOp::kernel(
                            self.kernels[rank].copy_u16,
                            module.clone(),
                            grid_for(cnt),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            param_bytes,
                            vec![0, 8, 16],
                        )
                    }
                }
            }
            CollectiveWirePrecision::LossyBf16 => {
                if elem_count.is_multiple_of(4)
                    && stage_dst.is_multiple_of(8)
                    && partial_ptr.is_multiple_of(16)
                {
                    let count_v4 = count_u32 / 4;
                    let mut param_bytes = Vec::with_capacity(20);
                    param_bytes.extend_from_slice(&stage_dst.to_le_bytes());
                    param_bytes.extend_from_slice(&partial_ptr.to_le_bytes());
                    param_bytes.extend_from_slice(&count_v4.to_le_bytes());
                    // SAFETY: `copy_f32_to_bf16_v4` belongs to `module`, ABI is
                    // `(u64 dst_bf16, u64 src_f32, u32 count_v4)`.
                    unsafe {
                        DirectExternalOp::kernel(
                            self.kernels[rank].copy_f32_to_bf16_v4,
                            module.clone(),
                            grid_for(count_v4),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            param_bytes,
                            vec![0, 8, 16],
                        )
                    }
                } else {
                    let mut param_bytes = Vec::with_capacity(20);
                    param_bytes.extend_from_slice(&stage_dst.to_le_bytes());
                    param_bytes.extend_from_slice(&partial_ptr.to_le_bytes());
                    param_bytes.extend_from_slice(&count_u32.to_le_bytes());
                    // SAFETY: `copy_f32_to_bf16` belongs to `module`, ABI is
                    // `(u64 dst_bf16, u64 src_f32, u32 count)`.
                    unsafe {
                        DirectExternalOp::kernel(
                            self.kernels[rank].copy_f32_to_bf16,
                            module.clone(),
                            grid_for(count_u32),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            param_bytes,
                            vec![0, 8, 16],
                        )
                    }
                }
            }
        };

        // 2. Cross-rank barrier for large payloads (`elem_count > 16384` or
        //    `P > 2`): use hardware `BatchMemOp` so large PCIe transfers never
        //    experience tight SM spin-polling read contention over PCIe.
        let barrier_op = {
            let mut mem_ops = Vec::with_capacity(ranks);
            mem_ops.push((
                BatchOpKind::Write,
                self.whole_step_flag_dev_ptr(rank, barrier_idx, rank),
                1,
            ));
            for peer in 0..ranks {
                if peer != rank {
                    mem_ops.push((
                        BatchOpKind::WaitEq,
                        self.whole_step_flag_dev_ptr(rank, barrier_idx, peer),
                        1,
                    ));
                }
            }
            // SAFETY: all flag addresses lie in `whole_step.flags` (portable mapped,
            // 64B-aligned, retained across Drop on quarantine).
            unsafe { DirectExternalOp::batch_mem_op(mem_ops) }
        };

        // 3. Deterministic FP32 rank-order `0..P-1` reduce + add residual.
        //    For `P == 2`, read own rank's partial directly from local VRAM
        //    (cutting PCIe read traffic by 50%) and use 16-byte vectorized
        //    loads/stores when aligned.
        let reduce_op = match self.wire_precision {
            CollectiveWirePrecision::ExactF32 => {
                if ranks == 2 {
                    let s0 = if rank == 0 {
                        partial_ptr
                    } else {
                        self.whole_step_stage_dev_ptr(rank, sub, 0)
                    };
                    let s1 = if rank == 1 {
                        partial_ptr
                    } else {
                        self.whole_step_stage_dev_ptr(rank, sub, 1)
                    };
                    if elem_count.is_multiple_of(4)
                        && residual_ptr.is_multiple_of(16)
                        && s0.is_multiple_of(16)
                        && s1.is_multiple_of(16)
                    {
                        let count_v4 = count_u32 / 4;
                        let mut param_bytes = Vec::with_capacity(28);
                        param_bytes.extend_from_slice(&residual_ptr.to_le_bytes());
                        param_bytes.extend_from_slice(&s0.to_le_bytes());
                        param_bytes.extend_from_slice(&s1.to_le_bytes());
                        param_bytes.extend_from_slice(&count_v4.to_le_bytes());
                        // SAFETY: `reduce_add_v4_f32_2` belongs to `module`, ABI is
                        // `(u64 residual, u64 s0, u64 s1, u32 count_v4)`.
                        unsafe {
                            DirectExternalOp::kernel(
                                self.kernels[rank].reduce_add_v4_f32_2,
                                module,
                                grid_for(count_v4),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                param_bytes,
                                vec![0, 8, 16, 24],
                            )
                        }
                    } else {
                        let mut param_bytes = Vec::with_capacity(28);
                        param_bytes.extend_from_slice(&residual_ptr.to_le_bytes());
                        param_bytes.extend_from_slice(&s0.to_le_bytes());
                        param_bytes.extend_from_slice(&s1.to_le_bytes());
                        param_bytes.extend_from_slice(&count_u32.to_le_bytes());
                        // SAFETY: `reduce_add_2` belongs to `module`, ABI is
                        // `(u64 residual, u64 s0, u64 s1, u32 count)`.
                        unsafe {
                            DirectExternalOp::kernel(
                                self.kernels[rank].reduce_add_2(CollectiveDType::F32),
                                module,
                                grid_for(count_u32),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                param_bytes,
                                vec![0, 8, 16, 24],
                            )
                        }
                    }
                } else {
                    let table = self.whole_step_ptr_table_dev_ptr(rank, sub);
                    let ranks_u32 = ranks as u32;
                    let mut param_bytes = Vec::with_capacity(24);
                    param_bytes.extend_from_slice(&residual_ptr.to_le_bytes());
                    param_bytes.extend_from_slice(&table.to_le_bytes());
                    param_bytes.extend_from_slice(&ranks_u32.to_le_bytes());
                    param_bytes.extend_from_slice(&count_u32.to_le_bytes());
                    // SAFETY: `reduce_add_n` belongs to `module`, ABI is
                    // `(u64 residual, u64 ptr_table, u32 ranks, u32 count)`.
                    unsafe {
                        DirectExternalOp::kernel(
                            self.kernels[rank].reduce_add_n(CollectiveDType::F32),
                            module,
                            grid_for(count_u32),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            param_bytes,
                            vec![0, 8, 16, 20],
                        )
                    }
                }
            }
            CollectiveWirePrecision::LossyBf16 => {
                if ranks == 2 {
                    let peer = 1 - rank;
                    let peer_bf16 = self.whole_step_stage_dev_ptr(rank, sub, peer);
                    if elem_count.is_multiple_of(4)
                        && residual_ptr.is_multiple_of(16)
                        && partial_ptr.is_multiple_of(16)
                        && peer_bf16.is_multiple_of(8)
                    {
                        let count_v4 = count_u32 / 4;
                        let mut param_bytes = Vec::with_capacity(28);
                        param_bytes.extend_from_slice(&residual_ptr.to_le_bytes());
                        param_bytes.extend_from_slice(&partial_ptr.to_le_bytes());
                        param_bytes.extend_from_slice(&peer_bf16.to_le_bytes());
                        param_bytes.extend_from_slice(&count_v4.to_le_bytes());
                        // SAFETY: `reduce_add_bf16_v4_2` belongs to `module`, ABI is
                        // `(u64 residual_f32, u64 local_f32, u64 peer_bf16, u32 count_v4)`.
                        unsafe {
                            DirectExternalOp::kernel(
                                self.kernels[rank].reduce_add_bf16_v4_2,
                                module,
                                grid_for(count_v4),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                param_bytes,
                                vec![0, 8, 16, 24],
                            )
                        }
                    } else {
                        let mut param_bytes = Vec::with_capacity(28);
                        param_bytes.extend_from_slice(&residual_ptr.to_le_bytes());
                        param_bytes.extend_from_slice(&partial_ptr.to_le_bytes());
                        param_bytes.extend_from_slice(&peer_bf16.to_le_bytes());
                        param_bytes.extend_from_slice(&count_u32.to_le_bytes());
                        // SAFETY: `reduce_add_f32_from_bf16_2` belongs to `module`, ABI is
                        // `(u64 residual_f32, u64 local_f32, u64 peer_bf16, u32 count)`.
                        unsafe {
                            DirectExternalOp::kernel(
                                self.kernels[rank].reduce_add_f32_from_bf16_2,
                                module,
                                grid_for(count_u32),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                param_bytes,
                                vec![0, 8, 16, 24],
                            )
                        }
                    }
                } else {
                    let table = self.whole_step_ptr_table_dev_ptr(rank, sub);
                    let ranks_u32 = ranks as u32;
                    let mut param_bytes = Vec::with_capacity(24);
                    param_bytes.extend_from_slice(&residual_ptr.to_le_bytes());
                    param_bytes.extend_from_slice(&table.to_le_bytes());
                    param_bytes.extend_from_slice(&ranks_u32.to_le_bytes());
                    param_bytes.extend_from_slice(&count_u32.to_le_bytes());
                    // SAFETY: `reduce_add_f32_from_bf16_n` belongs to `module`, ABI is
                    // `(u64 residual_f32, u64 ptr_table, u32 ranks, u32 count)`.
                    unsafe {
                        DirectExternalOp::kernel(
                            self.kernels[rank].reduce_add_f32_from_bf16_n,
                            module,
                            grid_for(count_u32),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            param_bytes,
                            vec![0, 8, 16, 20],
                        )
                    }
                }
            }
        };

        Ok(vec![copy_op, barrier_op, reduce_op])
    }

    /// Build the embedded `seismic_argmax_f32` op for `rank`, writing 8 bytes
    /// `(max_val: f32, local_idx: u32)` to `argmax_stage[rank]`.
    pub fn argmax_op(
        &self,
        rank: usize,
        logits_ptr: u64,
        vocab_len: usize,
    ) -> Result<DirectExternalOp, CollectiveError> {
        let ranks = self.ranks();
        if rank >= ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: rank,
            });
        }
        let count_u32 = u32::try_from(vocab_len)
            .map_err(|_| CollectiveError::CountOverflow { count: vocab_len })?;
        let out_ptr = self.argmax_stage_dev_ptrs[rank] + (rank * EPOCH_WORD_STRIDE) as u64;
        let mut param_bytes = Vec::with_capacity(20);
        param_bytes.extend_from_slice(&out_ptr.to_le_bytes());
        param_bytes.extend_from_slice(&logits_ptr.to_le_bytes());
        param_bytes.extend_from_slice(&count_u32.to_le_bytes());
        // SAFETY: `argmax_f32` belongs to `self.kernels[rank].module()`, ABI is
        // `(u64 out_ptr, u64 logits_ptr, u32 vocab_len)`, and `argmax_stage` is
        // retained across Drop on quarantine.
        Ok(unsafe {
            DirectExternalOp::kernel(
                self.kernels[rank].argmax_f32,
                self.kernels[rank].module(),
                [1, 1, 1],
                [BLOCK_THREADS, 1, 1],
                0,
                param_bytes,
                vec![0, 8, 16],
            )
        })
    }

    /// Release all `P` launched ranks from `start_gate` by writing `1` (`Release`).
    pub fn commit_all_launched(&self, gate: &WholeStepGate) -> Result<(), CollectiveError> {
        let _ = self.whole_step.controller.validate(gate)?;
        let gate_word = unsafe {
            &*(self
                .whole_step
                .start_gate
                .as_ref()
                .expect("start_gate allocated")
                .host_ptr()
                .cast::<std::sync::atomic::AtomicU32>())
        };
        gate_word.store(1, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Abort a partial launch after rank `first_failed_rank` failed.
    ///
    /// Delegates to [`Self::abort_partial_launch_ranks`] for `first_failed_rank..P`.
    pub fn abort_partial_launch(
        &mut self,
        gate: &WholeStepGate,
        first_failed_rank: usize,
        disposition: FailedRankDisposition,
    ) -> Result<(), CollectiveError> {
        let not_submitted: Vec<usize> = (first_failed_rank..self.ranks()).collect();
        self.abort_partial_launch_ranks(gate, &not_submitted, disposition)
    }

    /// Abort a partial launch for an explicit subset of `not_submitted_ranks`.
    ///
    /// Validates `gate`'s `(group_id, flight_id)` against this group's active
    /// flight BEFORE touching any mapped memory.
    /// - `FailedRankDisposition::NotSubmitted`: safely impersonates ONLY the
    ///   ranks in `not_submitted_ranks` (`flags[b * P + r] = 1`, then
    ///   `start_gate = 1`) using the owner-stored `num_barriers` so all
    ///   launched ranks unblock and drain cleanly.
    /// - `FailedRankDisposition::Uncertain`: NEVER impersonates any rank;
    ///   immediately permanently quarantines the whole-step slot and retains
    ///   pinned backings across `Drop`.
    pub fn abort_partial_launch_ranks(
        &mut self,
        gate: &WholeStepGate,
        not_submitted_ranks: &[usize],
        disposition: FailedRankDisposition,
    ) -> Result<(), CollectiveError> {
        let owner_barriers = self.whole_step.controller.validate(gate)?;
        let ranks = self.ranks();
        for &r in not_submitted_ranks {
            if r >= ranks {
                return Err(CollectiveError::RankCountMismatch {
                    expected: ranks,
                    actual: r,
                });
            }
        }
        match disposition {
            FailedRankDisposition::NotSubmitted => {
                if let Some(flags) = &self.whole_step.flags {
                    for b in 0..owner_barriers {
                        for &r in not_submitted_ranks {
                            let idx = b * ranks + r;
                            let word = unsafe {
                                &*(flags
                                    .host_ptr()
                                    .add(idx * EPOCH_WORD_STRIDE)
                                    .cast::<std::sync::atomic::AtomicU32>())
                            };
                            word.store(1, std::sync::atomic::Ordering::Release);
                        }
                    }
                }
                if let Some(sg) = &self.whole_step.start_gate {
                    let gate_word = unsafe {
                        &*(sg.host_ptr().cast::<std::sync::atomic::AtomicU32>())
                    };
                    gate_word.store(1, std::sync::atomic::Ordering::Release);
                }
            }
            FailedRankDisposition::Uncertain => {
                // Never impersonate an uncertain rank; permanently quarantine
                // so pinned backings are retained across Drop.
                self.whole_step.controller.mark_quarantined(gate)?;
            }
        }
        Ok(())
    }

    /// Complete a whole-step flight after draining all launched ranks and
    /// issued control uploads.
    ///
    /// Validates `gate`'s `(group_id, flight_id)` BEFORE touching any mapped
    /// memory. If `all_drained_ok` and not quarantined, resets `start_gate = 0`
    /// and zeroes `flags` (using owner-stored `num_barriers`) so the slot is
    /// cleanly reusable; otherwise permanently quarantines the slot and retains
    /// pinned backings across `Drop`.
    pub fn finish_whole_step(
        &mut self,
        gate: WholeStepGate,
        all_drained_ok: bool,
    ) -> Result<(), CollectiveError> {
        let (owner_barriers, clean) = self.whole_step.controller.finish(gate, all_drained_ok)?;
        let ranks = self.ranks();
        self.whole_step.issued_control_uploads.clear();
        if clean {
            if let Some(sg) = &self.whole_step.start_gate {
                let gate_word = unsafe {
                    &*(sg.host_ptr().cast::<std::sync::atomic::AtomicU32>())
                };
                gate_word.store(0, std::sync::atomic::Ordering::Release);
            }
            if let Some(flags) = &self.whole_step.flags {
                for idx in 0..(owner_barriers * ranks) {
                    let word = unsafe {
                        &*(flags
                            .host_ptr()
                            .add(idx * EPOCH_WORD_STRIDE)
                            .cast::<std::sync::atomic::AtomicU32>())
                    };
                    word.store(0, std::sync::atomic::Ordering::Release);
                }
            }
        }
        Ok(())
    }

    fn ensure_pipelined_prefill(&mut self, required_bytes: usize) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        if ranks != 2 {
            return Err(CollectiveError::Backend(
                "pipelined prefill requires P == 2".into(),
            ));
        }
        let need_stride = align_up(required_bytes.max(64), 64);
        let need_grow = self
            .pipelined_prefill
            .as_ref()
            .is_none_or(|st| st.stride_bytes < need_stride);
        let should_alloc = self.pipelined_prefill_lifecycle.check_grow(need_grow, || {
            if let Some(existing) = self.pipelined_prefill.as_ref() {
                let mut first_err: Option<CollectiveError> = None;
                for r in 0..ranks {
                    if let Err(e) = self.contexts[r].stream_synchronize(&existing.tx_streams[r]) {
                        if first_err.is_none() {
                            first_err = Some(e.into());
                        }
                    }
                    if let Err(e) = self.contexts[r].stream_synchronize(&existing.rx_streams[r]) {
                        if first_err.is_none() {
                            first_err = Some(e.into());
                        }
                    }
                }
                if let Some(e) = first_err {
                    return Err(e);
                }
            }
            Ok(())
        })?;
        if !should_alloc {
            return Ok(());
        }
        let total_host_bytes = PING_PONG_SUBSLOTS * ranks * need_stride;
        let host_stage = self.contexts[0].alloc_portable_mapped(total_host_bytes)?;
        let mut tx_streams = Vec::with_capacity(ranks);
        let mut rx_streams = Vec::with_capacity(ranks);
        let mut local_bf16 = Vec::with_capacity(ranks);
        let mut peer_vram = Vec::with_capacity(ranks);
        let mut ev_compute_done = Vec::with_capacity(ranks);
        let mut ev_dtoh_chunk = Vec::with_capacity(ranks);
        let mut ev_dtoh_done = Vec::with_capacity(ranks);
        let mut ev_htod_done = Vec::with_capacity(ranks);
        let mut ev_reduce_done = Vec::with_capacity(ranks);
        for r in 0..ranks {
            let ctx = &self.contexts[r];
            tx_streams.push(ctx.create_stream()?);
            rx_streams.push(ctx.create_stream()?);
            local_bf16.push([
                ctx.alloc_device(need_stride)?,
                ctx.alloc_device(need_stride)?,
            ]);
            peer_vram.push([
                ctx.alloc_device(need_stride)?,
                ctx.alloc_device(need_stride)?,
            ]);
            ev_compute_done.push([ctx.create_event(false)?, ctx.create_event(false)?]);
            let make_chunk_events = || -> Result<[PeerEvent; PREFILL_PIPE_CHUNKS], CollectiveError> {
                let mut v = Vec::with_capacity(PREFILL_PIPE_CHUNKS);
                for _ in 0..PREFILL_PIPE_CHUNKS {
                    v.push(ctx.create_event(false)?);
                }
                v.try_into()
                    .map_err(|_| CollectiveError::Backend("chunk event array init".into()))
            };
            ev_dtoh_chunk.push([make_chunk_events()?, make_chunk_events()?]);
            ev_dtoh_done.push([ctx.create_event(false)?, ctx.create_event(false)?]);
            ev_htod_done.push([ctx.create_event(false)?, ctx.create_event(false)?]);
            ev_reduce_done.push([ctx.create_event(false)?, ctx.create_event(false)?]);
        }
        self.pipelined_prefill = Some(PipelinedPrefillState {
            stride_bytes: need_stride,
            host_stage,
            tx_streams,
            rx_streams,
            local_bf16,
            peer_vram,
            ev_compute_done,
            ev_dtoh_chunk,
            ev_dtoh_done,
            ev_htod_done,
            ev_reduce_done,
        });
        Ok(())
    }

    /// Start an asynchronous full-duplex Copy-Engine `AllReduce` for microbatch
    /// `sub` (`0` or `1`) using dedicated per-rank `tx_streams[r]` (`DtoH`) and
    /// `rx_streams[r]` (`HtoD`) so `DtoH(sub)` overlaps concurrently with
    /// `HtoD(1 - sub)` across PCIe Gen5.
    ///
    /// # Safety
    /// `partial_ptrs[r]` must be valid device buffers of at least `elem_count`
    /// `f32` elements on rank `r`, and `compute_streams[r]` must be valid CUDA
    /// stream handles belonging to rank `r`'s context.
    pub unsafe fn pipelined_all_reduce_start(
        &mut self,
        sub: usize,
        elem_count: usize,
        partial_ptrs: &[u64],
        compute_streams: &[*mut c_void],
        allow_chunking: bool,
    ) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        if ranks != 2 || sub >= PING_PONG_SUBSLOTS || partial_ptrs.len() != 2 || compute_streams.len() != 2 {
            return Err(CollectiveError::Backend(
                "pipelined_all_reduce_start requires P == 2 and sub in 0..2".into(),
            ));
        }
        let stream_ids = [compute_streams[0] as usize, compute_streams[1] as usize];
        let wire_precision = self.wire_precision;
        let wire_bytes = match wire_precision {
            CollectiveWirePrecision::ExactF32 => elem_count * 4,
            CollectiveWirePrecision::LossyBf16 => elem_count * 2,
        };
        let count_u32 = u32::try_from(elem_count)
            .map_err(|_| CollectiveError::CountOverflow { count: elem_count })?;
        self.ensure_pipelined_prefill(wire_bytes)?;
        let reusing = self
            .pipelined_prefill_lifecycle
            .prepare_start(sub, stream_ids)?;
        let st = self.pipelined_prefill.as_ref().expect("ensured");
        let chunks = prefill_pipe_chunks(wire_bytes, allow_chunking);

        // Phase 1: optional local-HBM F32->BF16 pack on compute stream, record
        // `ev_compute_done`, then chunked Copy-Engine `DtoH` on `tx_streams[r]`.
        for r in 0..ranks {
            let _ctx = self.contexts[r].enter()?;
            let compute = unsafe { PeerStreamRef::from_raw(compute_streams[r]) };
            let src_vram = match wire_precision {
                CollectiveWirePrecision::ExactF32 => partial_ptrs[r],
                CollectiveWirePrecision::LossyBf16 => {
                    if reusing {
                        // Ensure our prior `DtoH` on `tx_streams[r]` finished
                        // reading `local_bf16[r][sub]` before overwriting it.
                        self.contexts[r].stream_wait_event(compute, &st.ev_dtoh_done[r][sub])?;
                    }
                    let dst_bf16 = st.local_bf16[r][sub].device_ptr();
                    if elem_count.is_multiple_of(4) && partial_ptrs[r].is_multiple_of(16) {
                        let mut p_dst = dst_bf16;
                        let mut p_src = partial_ptrs[r];
                        let mut p_cnt = count_u32 / 4;
                        let mut params: [*mut c_void; 3] = [
                            (&mut p_dst as *mut u64).cast(),
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        unsafe {
                            self.contexts[r].launch_kernel(
                                &self.kernels[r].copy_f32_to_bf16_v4,
                                grid_for(p_cnt),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                compute,
                                &mut params,
                            )?;
                        }
                    } else {
                        let mut p_dst = dst_bf16;
                        let mut p_src = partial_ptrs[r];
                        let mut p_cnt = count_u32;
                        let mut params: [*mut c_void; 3] = [
                            (&mut p_dst as *mut u64).cast(),
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        unsafe {
                            self.contexts[r].launch_kernel(
                                &self.kernels[r].copy_f32_to_bf16,
                                grid_for(p_cnt),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                compute,
                                &mut params,
                            )?;
                        }
                    }
                    dst_bf16
                }
            };
            self.contexts[r].event_record(&st.ev_compute_done[r][sub], compute)?;
            let tx = &st.tx_streams[r];
            self.contexts[r].stream_wait_event(tx, &st.ev_compute_done[r][sub])?;
            if reusing {
                // Ensure peer finished reading all chunks of `host_stage[sub][r]`
                // from the previous barrier that used `sub` before overwriting it.
                let peer = 1 - r;
                self.contexts[r].stream_wait_event(tx, &st.ev_htod_done[peer][sub])?;
            }
            let host_dst = unsafe {
                st.host_stage
                    .host_ptr()
                    .add((sub * ranks + r) * st.stride_bytes)
            };
            for (c, &(off, len)) in chunks.iter().enumerate() {
                unsafe {
                    self.contexts[r].memcpy_dtoh_async(
                        host_dst.add(off),
                        src_vram + off as u64,
                        len,
                        tx,
                    )?;
                }
                self.contexts[r].event_record(&st.ev_dtoh_chunk[r][sub][c], tx)?;
            }
            self.contexts[r].event_record(&st.ev_dtoh_done[r][sub], tx)?;
        }

        // Phase 2: per-chunk cross-GPU `CUevent` wait + full-duplex Copy-Engine
        // `HtoD` of peer's staging slices into `peer_vram[r][sub]` on `rx_streams[r]`.
        for r in 0..ranks {
            let _ctx = self.contexts[r].enter()?;
            let peer = 1 - r;
            let rx = &st.rx_streams[r];
            if reusing {
                // Ensure local `reduce_add` on `compute_streams[r]` finished
                // reading all chunks of `peer_vram[r][sub]` from the previous
                // barrier before overwriting it.
                self.contexts[r].stream_wait_event(rx, &st.ev_reduce_done[r][sub])?;
            }
            let host_src = unsafe {
                st.host_stage
                    .host_ptr()
                    .add((sub * ranks + peer) * st.stride_bytes)
            };
            let dst_vram = st.peer_vram[r][sub].device_ptr();
            for (c, &(off, len)) in chunks.iter().enumerate() {
                self.contexts[r].stream_wait_event(rx, &st.ev_dtoh_chunk[peer][sub][c])?;
                unsafe {
                    self.contexts[r].memcpy_htod_async(
                        dst_vram + off as u64,
                        host_src.add(off),
                        len,
                        rx,
                    )?;
                }
            }
            self.contexts[r].event_record(&st.ev_htod_done[r][sub], rx)?;
        }
        self.pipelined_prefill_lifecycle
            .commit_start(sub, elem_count, wire_precision);
        Ok(())
    }

    /// Finish microbatch `sub`'s Copy-Engine `AllReduce` on `compute_streams[r]`
    /// by waiting on `ev_htod_done` and launching local-HBM `reduce_add`.
    ///
    /// # Safety
    /// `partial_ptrs[r]` and `residual_ptrs[r]` must be valid device buffers of
    /// at least `elem_count` `f32` elements on rank `r`, and `compute_streams[r]`
    /// must be valid CUDA stream handles belonging to rank `r`'s context.
    pub unsafe fn pipelined_all_reduce_finish(
        &mut self,
        sub: usize,
        elem_count: usize,
        partial_ptrs: &[u64],
        residual_ptrs: &[u64],
        compute_streams: &[*mut c_void],
    ) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        if ranks != 2 || partial_ptrs.len() != 2 || residual_ptrs.len() != 2 || compute_streams.len() != 2 {
            return Err(CollectiveError::Backend(
                "pipelined_all_reduce_finish requires P == 2".into(),
            ));
        }
        let stream_ids = [compute_streams[0] as usize, compute_streams[1] as usize];
        let wire_precision = self
            .pipelined_prefill_lifecycle
            .prepare_finish(sub, elem_count, stream_ids)?;
        let st = self.pipelined_prefill.as_ref().ok_or_else(|| {
            CollectiveError::Backend("pipelined_all_reduce_finish called before start".into())
        })?;
        let count_u32 = u32::try_from(elem_count)
            .map_err(|_| CollectiveError::CountOverflow { count: elem_count })?;
        for r in 0..ranks {
            let _ctx = self.contexts[r].enter()?;
            let compute = unsafe { PeerStreamRef::from_raw(compute_streams[r]) };
            self.contexts[r].stream_wait_event(compute, &st.ev_htod_done[r][sub])?;
            let peer_ptr = st.peer_vram[r][sub].device_ptr();
            match wire_precision {
                CollectiveWirePrecision::ExactF32 => {
                    if elem_count.is_multiple_of(4)
                        && partial_ptrs[r].is_multiple_of(16)
                        && residual_ptrs[r].is_multiple_of(16)
                    {
                        let mut p_res = residual_ptrs[r];
                        let mut p_s0 = if r == 0 { partial_ptrs[r] } else { peer_ptr };
                        let mut p_s1 = if r == 1 { partial_ptrs[r] } else { peer_ptr };
                        let mut p_cnt = count_u32 / 4;
                        let mut params: [*mut c_void; 4] = [
                            (&mut p_res as *mut u64).cast(),
                            (&mut p_s0 as *mut u64).cast(),
                            (&mut p_s1 as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        unsafe {
                            self.contexts[r].launch_kernel(
                                &self.kernels[r].reduce_add_v4_f32_2,
                                grid_for(p_cnt),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                compute,
                                &mut params,
                            )?;
                        }
                    } else {
                        let mut p_res = residual_ptrs[r];
                        let mut p_s0 = if r == 0 { partial_ptrs[r] } else { peer_ptr };
                        let mut p_s1 = if r == 1 { partial_ptrs[r] } else { peer_ptr };
                        let mut p_cnt = count_u32;
                        let mut params: [*mut c_void; 4] = [
                            (&mut p_res as *mut u64).cast(),
                            (&mut p_s0 as *mut u64).cast(),
                            (&mut p_s1 as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        unsafe {
                            self.contexts[r].launch_kernel(
                                &self.kernels[r].reduce_add_f32_2,
                                grid_for(p_cnt),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                compute,
                                &mut params,
                            )?;
                        }
                    }
                }
                CollectiveWirePrecision::LossyBf16 => {
                    if elem_count.is_multiple_of(4)
                        && partial_ptrs[r].is_multiple_of(16)
                        && residual_ptrs[r].is_multiple_of(16)
                    {
                        let mut p_res = residual_ptrs[r];
                        let mut p_local = partial_ptrs[r];
                        let mut p_peer = peer_ptr;
                        let mut p_cnt = count_u32 / 4;
                        let mut params: [*mut c_void; 4] = [
                            (&mut p_res as *mut u64).cast(),
                            (&mut p_local as *mut u64).cast(),
                            (&mut p_peer as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        unsafe {
                            self.contexts[r].launch_kernel(
                                &self.kernels[r].reduce_add_bf16_v4_2,
                                grid_for(p_cnt),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                compute,
                                &mut params,
                            )?;
                        }
                    } else {
                        let mut p_res = residual_ptrs[r];
                        let mut p_local = partial_ptrs[r];
                        let mut p_peer = peer_ptr;
                        let mut p_cnt = count_u32;
                        let mut params: [*mut c_void; 4] = [
                            (&mut p_res as *mut u64).cast(),
                            (&mut p_local as *mut u64).cast(),
                            (&mut p_peer as *mut u64).cast(),
                            (&mut p_cnt as *mut u32).cast(),
                        ];
                        unsafe {
                            self.contexts[r].launch_kernel(
                                &self.kernels[r].reduce_add_f32_from_bf16_2,
                                grid_for(p_cnt),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                compute,
                                &mut params,
                            )?;
                        }
                    }
                }
            }
            self.contexts[r].event_record(&st.ev_reduce_done[r][sub], compute)?;
        }
        self.pipelined_prefill_lifecycle.commit_finish(sub);
        Ok(())
    }

    /// Synchronize both owned compute streams (fencing raw packing/reduction
    /// kernels) and dedicated TX/RX Copy-Engine streams, resetting per-step
    /// ping-pong reuse state ONLY if every stream synchronizes cleanly. On any
    /// error, preserves `sub_in_use` and permanently quarantines pipelined
    /// prefill staging.
    ///
    /// # Safety
    /// Any stream handle in `compute_streams` must be a valid CUDA stream handle
    /// belonging to the corresponding rank's context.
    pub unsafe fn pipelined_all_reduce_drain(
        &mut self,
        compute_streams: &[*mut c_void],
    ) -> Result<(), CollectiveError> {
        let mut first_err: Option<CollectiveError> = None;
        let owned_compute = self.pipelined_prefill_lifecycle.owned_compute_streams();
        for r in 0..self.ranks() {
            // Always synchronize the compute stream identity owned by `start`
            // so passing `&[]` can never silently skip compute-stream fencing.
            let raw_compute = owned_compute
                .and_then(|s| s.get(r).copied().map(|addr| addr as *mut c_void))
                .or_else(|| compute_streams.get(r).copied());
            if let Some(raw_compute) = raw_compute {
                let compute = unsafe { PeerStreamRef::from_raw(raw_compute) };
                if let Err(e) = self.contexts[r].stream_synchronize(compute) {
                    if first_err.is_none() {
                        first_err = Some(e.into());
                    }
                }
            }
            if let Some(st) = self.pipelined_prefill.as_ref() {
                if let Err(e) = self.contexts[r].stream_synchronize(&st.tx_streams[r]) {
                    if first_err.is_none() {
                        first_err = Some(e.into());
                    }
                }
                if let Err(e) = self.contexts[r].stream_synchronize(&st.rx_streams[r]) {
                    if first_err.is_none() {
                        first_err = Some(e.into());
                    }
                }
            }
        }
        let sync_res = match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        };
        self.pipelined_prefill_lifecycle.complete_drain(sync_res)
    }

    /// Current `(layout_generation, start_gate_addr, flags_base, staging_base)`
    /// for `rank`.
    pub fn whole_step_addrs(&self, rank: usize) -> Option<(u64, u64, u64, u64)> {
        Some((
            self.whole_step.layout_generation,
            *self.whole_step.start_gate_dev_ptrs.get(rank)?,
            *self.whole_step.flags_dev_ptrs.get(rank)?,
            *self.whole_step.staging_dev_ptrs.get(rank)?,
        ))
    }

    /// Ensure the shared pinned `control_stage` has capacity for at least
    /// `max_rank_bytes` per rank upfront BEFORE any rank's `cuMemcpyHtoDAsync`
    /// is issued. Refuses to reallocate if any rank already has an in-flight
    /// async control upload in `gate`'s active flight.
    pub fn ensure_control_stage_capacity(
        &mut self,
        gate: &WholeStepGate,
        max_rank_bytes: usize,
    ) -> Result<(), CollectiveError> {
        let _ = self.whole_step.controller.validate(gate)?;
        let ranks = self.ranks();
        let has_in_flight = self
            .whole_step
            .issued_control_uploads
            .iter()
            .any(Option::is_some);
        if let Some((stride, total_bytes)) = plan_control_stage_stride(
            ranks,
            self.whole_step.control_stage_stride,
            max_rank_bytes,
            has_in_flight,
        )? {
            let mapped = self.contexts[0].alloc_portable_mapped(total_bytes)?;
            self.whole_step.control_stage = Some(mapped);
            self.whole_step.control_stage_stride = stride;
        }
        Ok(())
    }

    /// Copy each `(dst_dev, bytes)` into per-rank pinned host staging and
    /// enqueue `cuMemcpyHtoDAsync` on `stream` without reallocating mid-batch.
    ///
    /// Tracks every rank that had at least one `cuMemcpyHtoDAsync` submitted in
    /// `gate`'s active flight so error paths can explicitly drain or quarantine
    /// in-flight control DMAs.
    ///
    /// # Safety
    /// `stream` must be a valid `CUstream` on `rank`'s context, each `dst_dev`
    /// must be a valid VRAM address of at least `bytes.len()` bytes, and
    /// `stream` must drain (via completion wait or
    /// [`Self::drain_issued_control_uploads`]) before the next step overwrites
    /// `control_stage` or drops destination device buffers.
    pub unsafe fn upload_controls_async(
        &mut self,
        gate: &WholeStepGate,
        rank: usize,
        stream: *mut c_void,
        writes: &[(u64, &[u8])],
    ) -> Result<(), CollectiveError> {
        let _ = self.whole_step.controller.validate(gate)?;
        let ranks = self.ranks();
        if rank >= ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: rank,
            });
        }
        let total_needed = control_stage_required_bytes(writes)?;
        if total_needed == 0 {
            return Ok(());
        }
        let has_in_flight = self
            .whole_step
            .issued_control_uploads
            .iter()
            .any(Option::is_some);
        if let Some((stride, total_bytes)) = plan_control_stage_stride(
            ranks,
            self.whole_step.control_stage_stride,
            total_needed,
            has_in_flight,
        )? {
            let mapped = self.contexts[0].alloc_portable_mapped(total_bytes)?;
            self.whole_step.control_stage = Some(mapped);
            self.whole_step.control_stage_stride = stride;
        }
        if self.whole_step.issued_control_uploads.len() < ranks {
            self.whole_step.issued_control_uploads.resize(ranks, None);
        }
        let stage = self
            .whole_step
            .control_stage
            .as_ref()
            .expect("control_stage allocated");
        let base_ptr = unsafe {
            stage
                .host_ptr()
                .add(rank * self.whole_step.control_stage_stride)
        };
        let stream_ref = unsafe { PeerStreamRef::from_raw(stream) };
        let _ctx = self.contexts[rank].enter()?;
        // Fast path: when all non-empty writes lie contiguously inside one
        // 64-byte-aligned control slab (inter-write gap <= 64 B) and no
        // per-write fault injection is active, coalesce into ONE
        // `cuMemcpyHtoDAsync` per rank.
        if self.whole_step.inject_fail_control_upload.is_none() {
            if let Some((base_dev, span_bytes)) = contiguous_control_span(writes) {
                if span_bytes <= self.whole_step.control_stage_stride {
                    unsafe {
                        std::ptr::write_bytes(base_ptr, 0, span_bytes);
                        for &(dst_dev, bytes) in writes {
                            if bytes.is_empty() {
                                continue;
                            }
                            let rel = (dst_dev - base_dev) as usize;
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                base_ptr.add(rel),
                                bytes.len(),
                            );
                        }
                        self.contexts[rank].memcpy_htod_async(
                            base_dev,
                            base_ptr.cast_const(),
                            span_bytes,
                            stream_ref,
                        )?;
                    }
                    self.whole_step.issued_control_uploads[rank] = Some(stream);
                    return Ok(());
                }
            }
        }
        let mut offset = 0usize;
        for (write_idx, &(dst_dev, bytes)) in writes.iter().enumerate() {
            if bytes.is_empty() {
                continue;
            }
            if self.whole_step.inject_fail_control_upload == Some((rank, write_idx)) {
                self.whole_step.inject_fail_control_upload = None;
                return Err(CollectiveError::Backend(format!(
                    "injected async control upload failure on rank {rank} write {write_idx}"
                )));
            }
            let host_ptr = unsafe { base_ptr.add(offset) };
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), host_ptr, bytes.len());
                self.contexts[rank].memcpy_htod_async(
                    dst_dev,
                    host_ptr.cast_const(),
                    bytes.len(),
                    stream_ref,
                )?;
            }
            // Record immediately once the first H2D copy on `rank` is submitted,
            // so even if a subsequent write in this batch fails, `rank`'s stream
            // is tracked for drain/quarantine.
            self.whole_step.issued_control_uploads[rank] = Some(stream);
            offset += align_up(bytes.len(), 64);
        }
        Ok(())
    }

    /// Explicitly synchronize every rank stream that had an async control upload
    /// submitted in `gate`'s active flight and is not marked `true` in
    /// `already_drained_ranks`.
    pub fn drain_issued_control_uploads(
        &mut self,
        gate: &WholeStepGate,
        already_drained_ranks: &[bool],
    ) -> Result<(), CollectiveError> {
        let _ = self.whole_step.controller.validate(gate)?;
        let mut first_err: Option<CollectiveError> = None;
        for (rank, slot) in self.whole_step.issued_control_uploads.iter_mut().enumerate() {
            let Some(stream) = slot.take() else {
                continue;
            };
            if already_drained_ranks.get(rank).copied().unwrap_or(false) {
                continue;
            }
            if self.whole_step.inject_fail_control_drain {
                self.whole_step.inject_fail_control_drain = false;
                if first_err.is_none() {
                    first_err = Some(CollectiveError::Backend(format!(
                        "injected control upload stream drain failure on rank {rank}"
                    )));
                }
                continue;
            }
            let stream_ref = unsafe { PeerStreamRef::from_raw(stream) };
            match self.contexts[rank].stream_synchronize(stream_ref) {
                Ok(()) => {
                    self.whole_step.drained_control_upload_count += 1;
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(CollectiveError::Driver(e));
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for CudaCollectiveGroup {
    /// Retain staging backings for any permanently quarantined stream sub-slot
    /// or whole-step gate rather than freeing host-mapped or device staging
    /// memory while GPU DMA may still be active.
    fn drop(&mut self) {
        if self.pipelined_prefill_lifecycle.is_quarantined() {
            if let Some(pp) = self.pipelined_prefill.take() {
                std::mem::forget(pp);
            }
        }
        if self.whole_step.controller.is_quarantined() {
            self.whole_step.retain_on_quarantine();
            if let Some(argmax) = self.argmax_stage.take() {
                std::mem::forget(argmax);
            }
        }
        if !self.stream_slots.has_any_quarantined() {
            return;
        }
        for sub in 0..PING_PONG_SUBSLOTS {
            if self.stream_slots.is_quarantined(sub) {
                if let Some(prefill) = self.stream_prefill[sub].take() {
                    std::mem::forget(prefill);
                }
            }
        }
        if let Some(stage) = self.decode_stage.take() {
            std::mem::forget(stage);
        }
        if let Some(flags) = self.epoch_flags.take() {
            std::mem::forget(flags);
        }
        if let Some(tables) = self.decode_ptr_tables.take() {
            std::mem::forget(tables);
        }
        if let Some(argmax) = self.argmax_stage.take() {
            std::mem::forget(argmax);
        }
    }
}

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[inline]
const fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    if align == 0 {
        return None;
    }
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

/// Checked whole-step backing growth plan validated BEFORE reserving a flight
/// on `WholeStepGateController` or allocating/mutating any buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WholeStepLayoutPlan {
    /// `Some((flags_cap_barriers, flags_total_bytes))` when `flags` must grow.
    grow_flags: Option<(usize, usize)>,
    /// `Some((needed_stride_bytes, ptr_table_bytes))` when `staging` + `ptr_tables` must grow.
    grow_staging: Option<(usize, usize)>,
}

impl WholeStepLayoutPlan {
    fn plan(
        ranks: usize,
        num_barriers: usize,
        max_elem_bytes: usize,
        current_flags_capacity_barriers: usize,
        current_stage_stride_bytes: usize,
    ) -> Result<Self, CollectiveError> {
        let needed_barriers = num_barriers.max(1);
        // Always validate `num_barriers * ranks * EPOCH_WORD_STRIDE` for flag zeroing.
        let _ = num_barriers
            .checked_mul(ranks)
            .and_then(|words| words.checked_mul(EPOCH_WORD_STRIDE))
            .ok_or_else(|| {
                CollectiveError::InvalidShape(format!(
                    "whole-step barrier count {num_barriers} with {ranks} ranks overflows flag buffer size"
                ))
            })?;

        let grow_flags = if needed_barriers > current_flags_capacity_barriers {
            let cap = needed_barriers
                .checked_next_power_of_two()
                .ok_or_else(|| {
                    CollectiveError::InvalidShape(format!(
                        "whole-step barrier count {num_barriers} overflows next_power_of_two"
                    ))
                })?
                .max(64);
            let total_bytes = cap
                .checked_mul(ranks)
                .and_then(|words| words.checked_mul(EPOCH_WORD_STRIDE))
                .ok_or_else(|| {
                    CollectiveError::InvalidShape(format!(
                        "whole-step flags capacity {cap} * {ranks} ranks overflows byte size"
                    ))
                })?;
            Some((cap, total_bytes))
        } else {
            None
        };

        let needed_stride = checked_align_up(max_elem_bytes.max(64), 64).ok_or_else(|| {
            CollectiveError::InvalidShape(format!(
                "whole-step max_elem_bytes {max_elem_bytes} overflows 64-byte alignment"
            ))
        })?;
        // Validate both P2P per-rank staging (`2 * stride`) and host-mapped
        // staging (`2 * P * stride`) + `P > 2` pointer table (`P * 2 * P * 8`).
        let _ = PING_PONG_SUBSLOTS.checked_mul(needed_stride).ok_or_else(|| {
            CollectiveError::InvalidShape(format!(
                "whole-step P2P staging size overflows for stride {needed_stride}"
            ))
        })?;
        let _ = PING_PONG_SUBSLOTS
            .checked_mul(ranks)
            .and_then(|n| n.checked_mul(needed_stride))
            .ok_or_else(|| {
                CollectiveError::InvalidShape(format!(
                    "whole-step host staging size overflows for {ranks} ranks and stride {needed_stride}"
                ))
            })?;
        let ptr_table_bytes = ranks
            .checked_mul(PING_PONG_SUBSLOTS)
            .and_then(|n| n.checked_mul(ranks))
            .and_then(|entries| entries.checked_mul(8))
            .ok_or_else(|| {
                CollectiveError::InvalidShape(format!(
                    "whole-step pointer table size overflows for {ranks} ranks"
                ))
            })?;

        let grow_staging = if needed_stride > current_stage_stride_bytes {
            Some((needed_stride, ptr_table_bytes))
        } else {
            None
        };

        Ok(Self {
            grow_flags,
            grow_staging,
        })
    }
}

/// Compute total 64-byte-aligned pinned staging bytes required for a sequence
/// of write lengths with checked arithmetic.
fn control_stage_required_bytes_from_lens(
    lens: impl IntoIterator<Item = usize>,
) -> Result<usize, CollectiveError> {
    let mut total = 0usize;
    for len in lens {
        if len != 0 {
            let aligned = checked_align_up(len, 64).ok_or_else(|| {
                CollectiveError::InvalidShape(format!(
                    "control stage write length {len} overflows 64-byte alignment"
                ))
            })?;
            total = total.checked_add(aligned).ok_or_else(|| {
                CollectiveError::InvalidShape(format!(
                    "control stage total bytes overflow adding {aligned} to {total}"
                ))
            })?;
        }
    }
    Ok(total)
}

/// Compute total 64-byte-aligned pinned staging bytes required for one rank's
/// `writes`.
pub fn control_stage_required_bytes(writes: &[(u64, &[u8])]) -> Result<usize, CollectiveError> {
    control_stage_required_bytes_from_lens(writes.iter().map(|&(_, bytes)| bytes.len()))
}

/// Decide whether `control_stage` must grow to accommodate `required_bytes`
/// per rank, returning `Ok(Some((stride, ranks * stride)))` on growth. Refuses
/// any reallocation once an earlier rank's async H2D copy is already in flight
/// (`has_in_flight_uploads == true`) so pinned staging is never freed mid-DMA.
fn plan_control_stage_stride(
    ranks: usize,
    current_stride: usize,
    required_bytes: usize,
    has_in_flight_uploads: bool,
) -> Result<Option<(usize, usize)>, CollectiveError> {
    if required_bytes == 0 {
        return Ok(None);
    }
    let needed = required_bytes.max(4096);
    if needed <= current_stride {
        return Ok(None);
    }
    let stride = needed.checked_next_power_of_two().ok_or_else(|| {
        CollectiveError::InvalidShape(format!(
            "control stage required bytes {needed} overflows next_power_of_two"
        ))
    })?;
    let total_bytes = ranks.checked_mul(stride).ok_or_else(|| {
        CollectiveError::InvalidShape(format!(
            "control stage total bytes overflow for {ranks} ranks * {stride} stride"
        ))
    })?;
    if has_in_flight_uploads {
        return Err(CollectiveError::Backend(format!(
            "refusing to reallocate control_stage from {current_stride} to {needed} bytes while an earlier rank's async control upload is in flight; size upfront via ensure_control_stage_capacity"
        )));
    }
    Ok(Some((stride, total_bytes)))
}

/// Drop old whole-step staging before allocating larger buffers, attempting
/// `DirectP2p` device staging when `try_p2p` is set and rolling back any
/// partial per-rank allocation cleanly into admitted host-mapped staging on
/// refusal (never overlapping old+new VRAM and never leaving stale pointers).
///
/// Validates all byte-size products with checked arithmetic BEFORE mutating any
/// state, and increments `layout_generation` BEFORE dropping old staging
/// (including on failed growth) so cached graphs never hit on stale stride or
/// peer layout even if the allocator reuses the exact same base address.
#[allow(clippy::too_many_arguments)]
fn grow_whole_step_staging_buffers<P2pBuf, HostBuf>(
    ranks: usize,
    needed_stride: usize,
    try_p2p: bool,
    layout_generation: &mut u64,
    p2p_staging: &mut Vec<P2pBuf>,
    host_staging: &mut Option<HostBuf>,
    staging_dev_ptrs: &mut Vec<u64>,
    stage_stride_bytes: &mut usize,
    mut check_free_vram: impl FnMut(usize, usize) -> bool,
    mut alloc_p2p: impl FnMut(usize, usize) -> Result<(P2pBuf, u64), CollectiveError>,
    mut alloc_host: impl FnMut(usize) -> Result<(HostBuf, Vec<u64>), CollectiveError>,
) -> Result<bool, CollectiveError> {
    let per_rank_bytes = PING_PONG_SUBSLOTS.checked_mul(needed_stride).ok_or_else(|| {
        CollectiveError::InvalidShape(format!(
            "whole-step P2P staging size overflows for stride {needed_stride}"
        ))
    })?;
    let total_bytes = PING_PONG_SUBSLOTS
        .checked_mul(ranks)
        .and_then(|n| n.checked_mul(needed_stride))
        .ok_or_else(|| {
            CollectiveError::InvalidShape(format!(
                "whole-step host staging size overflows for {ranks} ranks and stride {needed_stride}"
            ))
        })?;

    // Bump `layout_generation` and drop old staging BEFORE checking free memory
    // or allocating new buffers so old and new VRAM never overlap, a failed
    // growth leaves zero stale `staging_dev_ptrs`, and equal-address reuse
    // always invalidates older cached graphs.
    *layout_generation = layout_generation
        .checked_add(1)
        .expect("whole-step layout_generation overflow");
    p2p_staging.clear();
    *host_staging = None;
    staging_dev_ptrs.clear();
    *stage_stride_bytes = 0;

    if try_p2p && (0..ranks).all(|r| check_free_vram(r, per_rank_bytes)) {
        let mut p2p_bufs = Vec::with_capacity(ranks);
        let mut dev_ptrs = Vec::with_capacity(ranks);
        let mut alloc_ok = true;
        for r in 0..ranks {
            match alloc_p2p(r, per_rank_bytes) {
                Ok((buf, ptr)) => {
                    dev_ptrs.push(ptr);
                    p2p_bufs.push(buf);
                }
                Err(_) => {
                    alloc_ok = false;
                    break;
                }
            }
        }
        if alloc_ok {
            *p2p_staging = p2p_bufs;
            *staging_dev_ptrs = dev_ptrs;
            *stage_stride_bytes = needed_stride;
            return Ok(true);
        }
        // Partial `p2p_bufs` (e.g. rank 0 allocated, rank 1 refused) drops
        // here before falling back to admitted host-mapped staging.
    }

    let (mapped, dev_ptrs) = alloc_host(total_bytes)?;
    *host_staging = Some(mapped);
    *staging_dev_ptrs = dev_ptrs;
    *stage_stride_bytes = needed_stride;
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_collective_group_is_zero_overhead_noop() {
        let mut group = CollectiveGroup::local();
        assert!(group.is_local());
        assert_eq!(group.rank_count(), 1);
        assert_eq!(group.transport(), None);

        let ticket = group.all_reduce_sum(CollectiveDType::Bf16, 5120, &[0x1000]).unwrap();
        assert_eq!(ticket, FlightTicket::Local);
        group.drain(ticket).unwrap();

        let graph = group
            .build_decode_graph(CollectiveDType::Bf16, 5120, &[0x1000], 64)
            .unwrap();
        assert_eq!(graph.nodes_per_rank(), 0);
        assert_eq!(graph.steps_per_graph(), 0);
        let g_ticket = group.launch_decode_graph(&graph).unwrap();
        assert_eq!(g_ticket, FlightTicket::Local);
        group.drain(g_ticket).unwrap();

        let s_ticket = unsafe {
            group
                .all_reduce_add_residual_on_streams(
                    CollectiveDType::F32,
                    4096,
                    &[0x1000],
                    &[0x2000],
                    &[std::ptr::null_mut()],
                )
                .unwrap()
        };
        assert_eq!(s_ticket, StreamCollectiveTicket::Local);
        group.wait_stream_collective(s_ticket).unwrap();
    }

    #[test]
    fn partial_enqueue_drain_failure_quarantines_sub_slot_and_surfaces_error() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };

        struct BackingWitness {
            dropped: Arc<AtomicBool>,
        }
        impl Drop for BackingWitness {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        struct FakeStreamGroup {
            slots: StreamSubSlotController,
            backings: [Option<BackingWitness>; PING_PONG_SUBSLOTS],
        }
        impl Drop for FakeStreamGroup {
            fn drop(&mut self) {
                for sub in 0..PING_PONG_SUBSLOTS {
                    if self.slots.is_quarantined(sub) {
                        if let Some(b) = self.backings[sub].take() {
                            std::mem::forget(b);
                        }
                    }
                }
            }
        }

        // Case 1: Mid-enqueue failure where rank 0 accepted work and rank 1
        // failed, and ALL ranks drain cleanly -> original error surfaced, NOT quarantined.
        let mut ctrl = StreamSubSlotController::new();
        let sub = ctrl.next_sub();
        let mut drained = Vec::new();
        let err = ctrl
            .finish_or_drain::<(), _, &str>(
                sub,
                2,
                Err(CollectiveError::Backend("rank 1 launch failed".into())),
                |rank| {
                    drained.push(rank);
                    Ok(())
                },
            )
            .unwrap_err();
        assert!(matches!(err, CollectiveError::Backend(_)));
        assert_eq!(drained, vec![0, 1]);
        assert!(!ctrl.is_quarantined(0));
        assert!(ctrl.check_usable(0).is_ok());

        // Case 2: Mid-enqueue failure where rank 0 accepted work, rank 1 failed,
        // AND rank 0's stream drain fails -> sub-slot 0 is permanently quarantined,
        // drain error is surfaced (never discarded), rank 1 is still drained,
        // reuse/reallocation of sub-slot 0 is refused with SlotQuarantined, and
        // sub-slot 0's staging backing is retained across Drop while sub-slot 1's
        // healthy backing is dropped normally.
        let dropped0 = Arc::new(AtomicBool::new(false));
        let dropped1 = Arc::new(AtomicBool::new(false));
        {
            let mut fake = FakeStreamGroup {
                slots: StreamSubSlotController::new(),
                backings: [
                    Some(BackingWitness {
                        dropped: Arc::clone(&dropped0),
                    }),
                    Some(BackingWitness {
                        dropped: Arc::clone(&dropped1),
                    }),
                ],
            };
            let sub0 = fake.slots.next_sub();
            assert_eq!(sub0, 0);
            let mut drained_ranks = Vec::new();
            let err = fake
                .slots
                .finish_or_drain::<(), _, &str>(
                    sub0,
                    2,
                    Err(CollectiveError::Backend("rank 1 mid-enqueue launch failed".into())),
                    |rank| {
                        drained_ranks.push(rank);
                        if rank == 0 {
                            Err("CUDA_ERROR_ILLEGAL_ADDRESS on rank 0 stream_synchronize")
                        } else {
                            Ok(())
                        }
                    },
                )
                .unwrap_err();

            assert_eq!(drained_ranks, vec![0, 1], "all ranks must be attempted on drain");
            match err {
                CollectiveError::PartialEnqueueDrainFailed {
                    sub,
                    enqueue_error,
                    drain_error,
                } => {
                    assert_eq!(sub, 0);
                    assert!(enqueue_error.contains("rank 1 mid-enqueue launch failed"));
                    assert!(drain_error.contains("rank 0"));
                    assert!(drain_error.contains("CUDA_ERROR_ILLEGAL_ADDRESS"));
                }
                other => panic!("expected PartialEnqueueDrainFailed, got {other:?}"),
            }
            assert!(fake.slots.is_quarantined(0));
            assert!(!fake.slots.is_quarantined(1));
            assert!(fake.slots.has_any_quarantined());

            // Reuse / reallocation of sub-slot 0 must be permanently refused.
            assert!(matches!(
                fake.slots.check_usable(0),
                Err(CollectiveError::SlotQuarantined { slot: 0 })
            ));
            assert!(fake.slots.check_usable(1).is_ok());
        }
        assert!(
            !dropped0.load(Ordering::SeqCst),
            "quarantined sub-slot 0 backing MUST be retained across Drop"
        );
        assert!(
            dropped1.load(Ordering::SeqCst),
            "healthy sub-slot 1 backing should drop normally"
        );
    }

    #[test]
    fn whole_step_gate_controller_handles_clean_reuse_and_uncertain_quarantine() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };

        struct BackingWitness(Arc<AtomicBool>);
        impl Drop for BackingWitness {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        // Case 1: Clean NotSubmitted abort + successful drain -> slot is reusable.
        let mut ctrl = WholeStepGateController::new();
        let gate = ctrl.begin(8).unwrap();
        assert_eq!(gate.num_barriers(), 8);
        assert_eq!(ctrl.validate(&gate).unwrap(), 8);
        let (barriers, clean) = ctrl.finish(gate, true).unwrap();
        assert_eq!(barriers, 8);
        assert!(clean);
        assert!(!ctrl.is_quarantined());
        let gate2 = ctrl.begin(4).unwrap();
        let (barriers2, clean2) = ctrl.finish(gate2, true).unwrap();
        assert_eq!(barriers2, 4);
        assert!(clean2);
        assert!(!ctrl.is_quarantined());

        // Case 2: Drain failure -> permanently quarantined, future begin fails
        // with SlotQuarantined, and backing is retained across Drop.
        let dropped_drain_fail = Arc::new(AtomicBool::new(false));
        {
            let mut ctrl = WholeStepGateController::new();
            let mut backing = Some(BackingWitness(Arc::clone(&dropped_drain_fail)));
            let gate = ctrl.begin(4).unwrap();
            let (_, clean) = ctrl.finish(gate, false).unwrap();
            assert!(!clean);
            assert!(ctrl.is_quarantined());
            assert!(matches!(
                ctrl.begin(4),
                Err(CollectiveError::SlotQuarantined { slot: 0 })
            ));
            if ctrl.is_quarantined() {
                if let Some(b) = backing.take() {
                    std::mem::forget(b);
                }
            }
        }
        assert!(
            !dropped_drain_fail.load(Ordering::SeqCst),
            "quarantined whole-step backing must be retained across Drop"
        );

        // Case 3: Uncertain launch failure -> immediately permanently quarantined
        // without impersonating peers, future begin fails with SlotQuarantined.
        let dropped_uncertain = Arc::new(AtomicBool::new(false));
        {
            let mut ctrl = WholeStepGateController::new();
            let mut backing = Some(BackingWitness(Arc::clone(&dropped_uncertain)));
            let gate = ctrl.begin(4).unwrap();
            ctrl.mark_quarantined(&gate).unwrap();
            let (_, clean) = ctrl.finish(gate, true).unwrap();
            assert!(!clean);
            assert!(ctrl.is_quarantined());
            assert!(matches!(
                ctrl.begin(4),
                Err(CollectiveError::SlotQuarantined { slot: 0 })
            ));
            if ctrl.is_quarantined() {
                if let Some(b) = backing.take() {
                    std::mem::forget(b);
                }
            }
        }
        assert!(
            !dropped_uncertain.load(Ordering::SeqCst),
            "uncertain-launch quarantined backing must be retained across Drop"
        );
    }

    #[test]
    fn whole_step_gate_rejects_cross_group_and_stale_tokens() {
        let mut ctrl_a = WholeStepGateController::new();
        let mut ctrl_b = WholeStepGateController::new();

        let gate_a = ctrl_a.begin(4).unwrap();
        let gate_b = ctrl_b.begin(8).unwrap();

        // Cross-group token must be rejected BEFORE any state or memory touch.
        assert!(matches!(
            ctrl_a.validate(&gate_b),
            Err(CollectiveError::InvalidFlight)
        ));
        assert!(matches!(
            ctrl_a.mark_quarantined(&gate_b),
            Err(CollectiveError::InvalidFlight)
        ));
        assert!(
            !ctrl_a.is_quarantined(),
            "rejected cross-group token must not mutate receiver quarantine state"
        );
        assert!(matches!(
            ctrl_a.finish(gate_b, true),
            Err(CollectiveError::InvalidFlight)
        ));
        // `ctrl_a`'s own active flight must remain intact and valid.
        assert_eq!(ctrl_a.validate(&gate_a).unwrap(), 4);
        let stale_group = gate_a.group_id;
        let stale_flight = gate_a.flight_id;
        let (barriers, clean) = ctrl_a.finish(gate_a, true).unwrap();
        assert_eq!(barriers, 4);
        assert!(clean);

        // Stale flight_id or mismatched num_barriers on the SAME group must
        // also be rejected before any memory access.
        let gate_a2 = ctrl_a.begin(6).unwrap();
        let stale_token = WholeStepGate {
            group_id: stale_group,
            flight_id: stale_flight,
            num_barriers: 6,
        };
        let wrong_barriers_token = WholeStepGate {
            group_id: gate_a2.group_id,
            flight_id: gate_a2.flight_id,
            num_barriers: 99,
        };
        assert!(matches!(
            ctrl_a.validate(&stale_token),
            Err(CollectiveError::InvalidFlight)
        ));
        assert!(matches!(
            ctrl_a.validate(&wrong_barriers_token),
            Err(CollectiveError::InvalidFlight)
        ));
        assert!(matches!(
            ctrl_a.finish(stale_token, false),
            Err(CollectiveError::InvalidFlight)
        ));
        assert!(!ctrl_a.is_quarantined());
        // Active flight `gate_a2` still finishes cleanly.
        assert_eq!(ctrl_a.finish(gate_a2, true).unwrap(), (6, true));
    }

    #[test]
    fn control_stage_sizes_upfront_and_refuses_mid_flight_reallocation() {
        let rank0_buf = vec![0u8; 1024];
        let rank1_buf = vec![0u8; 6000];
        let rank0_bytes = control_stage_required_bytes(&[(0x1000, &rank0_buf)]).unwrap();
        let rank1_bytes = control_stage_required_bytes(&[(0x2000, &rank1_buf)]).unwrap();
        assert!(rank1_bytes > 4096 && rank0_bytes < 4096);

        // If rank 0 sized only for itself (4096) and issued an H2D copy, a later
        // rank needing 6000 bytes MUST be refused instead of replacing the
        // in-flight pinned buffer.
        let (initial, initial_total) = plan_control_stage_stride(2, 0, rank0_bytes, false)
            .unwrap()
            .expect("initial alloc");
        assert_eq!(initial, 4096);
        assert_eq!(initial_total, 8192);
        let mid_flight_err = plan_control_stage_stride(2, initial, rank1_bytes, true);
        assert!(
            mid_flight_err.is_err(),
            "mid-flight control_stage reallocation must be refused"
        );

        // Computing the max across ALL ranks upfront allocates 8192 once BEFORE
        // any copy is issued, so neither rank reallocates during submission.
        let max_bytes = rank0_bytes.max(rank1_bytes);
        let (upfront, upfront_total) = plan_control_stage_stride(2, 0, max_bytes, false)
            .unwrap()
            .expect("upfront alloc");
        assert_eq!(upfront, 8192);
        assert_eq!(upfront_total, 16384);
        assert_eq!(
            plan_control_stage_stride(2, upfront, rank0_bytes, false).unwrap(),
            None
        );
        assert_eq!(
            plan_control_stage_stride(2, upfront, rank1_bytes, true).unwrap(),
            None
        );
    }

    /// Required fidelity test (`maf5wu`): opposite-sign large FP32 partials
    /// cancelling near zero plus a small residual, covering both aligned
    /// vectorized (`count = 16`) and non-multiple-of-4 scalar-tail (`count = 17`)
    /// paths.
    ///
    /// - `ExactF32` MUST recover the exact FP32 sum `(p0 + p1) + res`.
    /// - `LossyBf16` is explicitly admitted with bounded BF16 rounding error
    ///   matching `bf16_bits_to_f32(f32_to_bf16_bits_rn(p0)) + bf16_bits_to_f32(f32_to_bf16_bits_rn(p1)) + res`,
    ///   and both ranks MUST agree bit-for-bit on the resulting FP32 residual.
    #[test]
    fn wire_precision_opposite_sign_cancellation_fidelity() {
        use crate::dtype::{bf16_bits_to_f32, f32_to_bf16_bits_rn};

        let require_multi_gpu =
            std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");

        // Host reference sanity for both vectorized (16) and scalar-tail (17) counts.
        let make_vectors = |count: usize| {
            let p0: Vec<f32> = (0..count)
                .map(|i| 100.12345_f32 + (i as f32) * 0.37123)
                .collect();
            let p1: Vec<f32> = (0..count)
                .map(|i| -(100.12345_f32 + (i as f32) * 0.37123) + 0.00390625_f32)
                .collect();
            let res_init: Vec<f32> = (0..count)
                .map(|i| 0.015625_f32 + (i as f32) * 0.001)
                .collect();
            let expected_exact: Vec<f32> = (0..count)
                .map(|i| res_init[i] + (p0[i] + p1[i]))
                .collect();
            let expected_bf16: Vec<f32> = (0..count)
                .map(|i| {
                    let q0 = bf16_bits_to_f32(f32_to_bf16_bits_rn(p0[i]));
                    let q1 = bf16_bits_to_f32(f32_to_bf16_bits_rn(p1[i]));
                    res_init[i] + (q0 + q1)
                })
                .collect();
            let max_bf16_err = expected_exact
                .iter()
                .zip(&expected_bf16)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_bf16_err > 0.0 && max_bf16_err <= 1.0,
                "expected observable bounded BF16 cancellation error for count={count}, got {max_bf16_err}"
            );
            (p0, p1, res_init, expected_exact, expected_bf16)
        };

        let cases = [(16usize, make_vectors(16)), (17usize, make_vectors(17))];

        // Hardware verification when >= 2 CUDA GPUs are available; fail hard on
        // designated multi-GPU rigs so init errors are never silently masked.
        let mut group = match CudaCollectiveGroup::new(CudaCollectiveConfig::new(vec![0, 1])) {
            Ok(g) => g,
            Err(e) => {
                if require_multi_gpu {
                    panic!(
                        "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but CudaCollectiveGroup::new failed: {e}"
                    );
                }
                return;
            }
        };
        if !group.supports_whole_step_graph() {
            if require_multi_gpu {
                panic!(
                    "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but CudaCollectiveGroup does not support whole-step graph"
                );
            }
            return;
        }

        let to_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let from_bytes = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        for (count, (p0, p1, res_init, expected_exact, expected_bf16)) in &cases {
            let count = *count;
            for &(precision, expected) in &[
                (CollectiveWirePrecision::ExactF32, expected_exact),
                (CollectiveWirePrecision::LossyBf16, expected_bf16),
            ] {
                group.set_wire_precision(precision);
                let elem_bytes = count * 4;
                let gate = group.prepare_whole_step(1, elem_bytes).unwrap();

                let p0_dev = group.contexts[0].alloc_device(elem_bytes).unwrap();
                let p1_dev = group.contexts[1].alloc_device(elem_bytes).unwrap();
                let r0_dev = group.contexts[0].alloc_device(elem_bytes).unwrap();
                let r1_dev = group.contexts[1].alloc_device(elem_bytes).unwrap();
                group.contexts[0]
                    .upload_sync(p0_dev.device_ptr(), &to_bytes(p0))
                    .unwrap();
                group.contexts[1]
                    .upload_sync(p1_dev.device_ptr(), &to_bytes(p1))
                    .unwrap();
                group.contexts[0]
                    .upload_sync(r0_dev.device_ptr(), &to_bytes(res_init))
                    .unwrap();
                group.contexts[1]
                    .upload_sync(r1_dev.device_ptr(), &to_bytes(res_init))
                    .unwrap();

                let mut ops_by_rank = Vec::new();
                for rank in 0..2 {
                    let mut rank_ops = vec![group.start_gate_wait_op(rank).unwrap()];
                    let (p_ptr, r_ptr) = if rank == 0 {
                        (p0_dev.device_ptr(), r0_dev.device_ptr())
                    } else {
                        (p1_dev.device_ptr(), r1_dev.device_ptr())
                    };
                    rank_ops.extend(
                        group
                            .barrier_all_reduce_add_residual_ops(rank, 0, count, p_ptr, r_ptr)
                            .unwrap(),
                    );
                    ops_by_rank.push(rank_ops);
                }

                // Execute each rank's ops directly on its stream via `PeerContext`.
                for (rank, ops) in ops_by_rank.iter().enumerate() {
                    for op in ops {
                        // SAFETY: `op` was constructed for `group.contexts[rank]`
                        // and all device/mapped buffers outlive `stream_synchronize` below.
                        unsafe {
                            op.launch_on_peer_stream(&group.contexts[rank], &group.streams[rank])
                                .unwrap();
                        }
                    }
                }
                group.commit_all_launched(&gate).unwrap();
                for rank in 0..2 {
                    group.contexts[rank]
                        .stream_synchronize(&group.streams[rank])
                        .unwrap();
                }
                group.finish_whole_step(gate, true).unwrap();

                let mut out0_bytes = vec![0u8; elem_bytes];
                let mut out1_bytes = vec![0u8; elem_bytes];
                group.contexts[0]
                    .download_sync(r0_dev.device_ptr(), &mut out0_bytes)
                    .unwrap();
                group.contexts[1]
                    .download_sync(r1_dev.device_ptr(), &mut out1_bytes)
                    .unwrap();
                let out0 = from_bytes(&out0_bytes);
                let out1 = from_bytes(&out1_bytes);

                // Both ranks must agree bit-for-bit AND match the exact model for `precision`.
                assert_eq!(
                    out0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    out1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "ranks 0 and 1 diverged under {precision:?} (count={count})"
                );
                assert_eq!(
                    out0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "unexpected reduction result under {precision:?} (count={count})"
                );
            }
        }
    }

    #[test]
    fn whole_step_controller_refuses_active_flight_and_rolls_back_cancel_begin() {
        let mut ctrl = WholeStepGateController::new();
        let gate1 = ctrl.begin(4).unwrap();
        // A second `begin` while `gate1` is active MUST fail cleanly without
        // panicking, without quarantining, and without altering `gate1`.
        assert!(matches!(ctrl.begin(8), Err(CollectiveError::InvalidFlight)));
        assert!(!ctrl.is_quarantined());
        assert_eq!(ctrl.validate(&gate1).unwrap(), 4);
        assert_eq!(ctrl.finish(gate1, true).unwrap(), (4, true));

        // `cancel_begin` rolls back an aborted setup reservation to idle without
        // quarantining, so a subsequent `begin` succeeds cleanly.
        let gate2 = ctrl.begin(6).unwrap();
        ctrl.cancel_begin(gate2);
        assert!(!ctrl.is_quarantined());
        let gate3 = ctrl.begin(6).unwrap();
        assert_eq!(ctrl.finish(gate3, true).unwrap(), (6, true));
    }

    #[test]
    fn prepare_whole_step_active_flight_preserves_addresses_and_flags() {
        let require_multi_gpu =
            std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
        let mut group = match CudaCollectiveGroup::new(CudaCollectiveConfig::new(vec![0, 1])) {
            Ok(g) => g,
            Err(e) => {
                if require_multi_gpu {
                    panic!(
                        "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but CudaCollectiveGroup::new failed: {e}"
                    );
                }
                return;
            }
        };
        if !group.supports_whole_step_graph() {
            if require_multi_gpu {
                panic!(
                    "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but whole-step graph unsupported"
                );
            }
            return;
        }

        let gate = group.prepare_whole_step(2, 256).unwrap();
        let addrs_before = group.whole_step_addrs(0).unwrap();
        // Write a live sentinel into flag[0] to prove a refused second
        // `prepare_whole_step` does not zero or replace live flags.
        let flag0 = unsafe {
            &*(group
                .whole_step
                .flags
                .as_ref()
                .unwrap()
                .host_ptr()
                .cast::<std::sync::atomic::AtomicU32>())
        };
        flag0.store(1, std::sync::atomic::Ordering::Release);

        // Requesting a much larger buffer and more barriers while `gate` is
        // active MUST be refused BEFORE touching any allocations or flags.
        let err = group.prepare_whole_step(256, 1024 * 1024);
        assert!(matches!(err, Err(CollectiveError::InvalidFlight)));
        assert_eq!(group.whole_step_addrs(0).unwrap(), addrs_before);
        assert_eq!(flag0.load(std::sync::atomic::Ordering::Acquire), 1);

        // Active flight finishes cleanly and resets flags.
        group.finish_whole_step(gate, true).unwrap();
        assert_eq!(flag0.load(std::sync::atomic::Ordering::Acquire), 0);
    }

    #[test]
    fn direct_p2p_staging_growth_rolls_back_rank0_on_rank1_refusal() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct TrackedP2pBuf {
            bytes: usize,
            live_bytes: Rc<RefCell<usize>>,
        }
        impl Drop for TrackedP2pBuf {
            fn drop(&mut self) {
                *self.live_bytes.borrow_mut() -= self.bytes;
            }
        }

        let live_p2p_bytes = Rc::new(RefCell::new(0usize));
        let mut layout_generation = 0u64;
        let mut p2p_staging: Vec<TrackedP2pBuf> = Vec::new();
        let mut host_staging: Option<usize> = None;
        let mut staging_dev_ptrs: Vec<u64> = Vec::new();
        let mut stage_stride_bytes = 0usize;

        // 1. Initial DirectP2p allocation succeeds for both ranks (stride = 256).
        let used_p2p = grow_whole_step_staging_buffers(
            2,
            256,
            true,
            &mut layout_generation,
            &mut p2p_staging,
            &mut host_staging,
            &mut staging_dev_ptrs,
            &mut stage_stride_bytes,
            |_, _| true,
            |rank, bytes| {
                *live_p2p_bytes.borrow_mut() += bytes;
                Ok((
                    TrackedP2pBuf {
                        bytes,
                        live_bytes: Rc::clone(&live_p2p_bytes),
                    },
                    0x1000 + (rank as u64) * 0x100,
                ))
            },
            |_| unreachable!("P2P succeeded"),
        )
        .unwrap();
        assert!(used_p2p);
        assert_eq!(layout_generation, 1);
        assert_eq!(*live_p2p_bytes.borrow(), 2 * PING_PONG_SUBSLOTS * 256);
        let old_p2p_ptrs = staging_dev_ptrs.clone();

        // 2. Grow to stride = 1024: old P2P buffers MUST be dropped BEFORE new
        //    allocation (live_p2p_bytes == 0 on rank 0 alloc), rank 0 succeeds,
        //    rank 1 refuses -> rank 0's new buffer MUST be rolled back
        //    (live_p2p_bytes == 0), and fallback to admitted host staging
        //    installs fresh addresses distinct from `old_p2p_ptrs`.
        let mut rank0_saw_zero_live = false;
        let used_p2p = grow_whole_step_staging_buffers(
            2,
            1024,
            true,
            &mut layout_generation,
            &mut p2p_staging,
            &mut host_staging,
            &mut staging_dev_ptrs,
            &mut stage_stride_bytes,
            |_, _| true,
            |rank, bytes| {
                if rank == 0 {
                    rank0_saw_zero_live = *live_p2p_bytes.borrow() == 0;
                    *live_p2p_bytes.borrow_mut() += bytes;
                    Ok((
                        TrackedP2pBuf {
                            bytes,
                            live_bytes: Rc::clone(&live_p2p_bytes),
                        },
                        0x2000,
                    ))
                } else {
                    Err(CollectiveError::Backend("rank 1 OOM".into()))
                }
            },
            |total_bytes| Ok((total_bytes, vec![0x9000, 0x9000])),
        )
        .unwrap();
        assert!(
            rank0_saw_zero_live,
            "old DirectP2p buffers must be dropped before allocating larger ones"
        );
        assert!(!used_p2p, "must fall back to admitted host staging");
        assert_eq!(layout_generation, 2);
        assert_eq!(
            *live_p2p_bytes.borrow(),
            0,
            "rank 0's newly allocated P2P buffer must be rolled back on rank 1 refusal"
        );
        assert!(p2p_staging.is_empty());
        assert_eq!(host_staging, Some(2 * PING_PONG_SUBSLOTS * 1024));
        assert_ne!(
            staging_dev_ptrs, old_p2p_ptrs,
            "fallback staging addresses must differ from freed P2P addresses"
        );

        // 3. If both P2P (rank 1 refusal) and host staging fail, `staging_dev_ptrs`
        //    is empty, `stage_stride_bytes == 0`, AND `layout_generation` still
        //    incremented before dropping old staging.
        let err = grow_whole_step_staging_buffers(
            2,
            4096,
            true,
            &mut layout_generation,
            &mut p2p_staging,
            &mut host_staging,
            &mut staging_dev_ptrs,
            &mut stage_stride_bytes,
            |_, _| true,
            |rank, bytes| {
                if rank == 0 {
                    *live_p2p_bytes.borrow_mut() += bytes;
                    Ok((
                        TrackedP2pBuf {
                            bytes,
                            live_bytes: Rc::clone(&live_p2p_bytes),
                        },
                        0x3000,
                    ))
                } else {
                    Err(CollectiveError::Backend("rank 1 OOM".into()))
                }
            },
            |_| Err(CollectiveError::Backend("host OOM".into())),
        );
        assert!(err.is_err());
        assert_eq!(layout_generation, 3);
        assert_eq!(*live_p2p_bytes.borrow(), 0);
        assert!(staging_dev_ptrs.is_empty());
        assert_eq!(stage_stride_bytes, 0);
    }

    #[test]
    fn whole_step_staging_grow_equal_address_reuse_bumps_layout_generation() {
        let mut layout_generation = 0u64;
        let mut p2p_staging: Vec<usize> = Vec::new();
        let mut host_staging: Option<usize> = None;
        let mut staging_dev_ptrs: Vec<u64> = Vec::new();
        let mut stage_stride_bytes = 0usize;

        // Initial grow: stride 256 at base address 0x4000.
        grow_whole_step_staging_buffers(
            2,
            256,
            false,
            &mut layout_generation,
            &mut p2p_staging,
            &mut host_staging,
            &mut staging_dev_ptrs,
            &mut stage_stride_bytes,
            |_, _| false,
            |_, _| unreachable!(),
            |total| Ok((total, vec![0x4000, 0x4000])),
        )
        .unwrap();
        let key_before = (layout_generation, 0x1000u64, 0x2000u64, staging_dev_ptrs[0]);

        // Second grow to larger stride 1024 where the allocator reuses the EXACT
        // same base address 0x4000: `layout_generation` MUST differ so cached
        // graphs for an older row class never hit with stale stride/table.
        grow_whole_step_staging_buffers(
            2,
            1024,
            false,
            &mut layout_generation,
            &mut p2p_staging,
            &mut host_staging,
            &mut staging_dev_ptrs,
            &mut stage_stride_bytes,
            |_, _| false,
            |_, _| unreachable!(),
            |total| Ok((total, vec![0x4000, 0x4000])),
        )
        .unwrap();
        let key_after = (layout_generation, 0x1000u64, 0x2000u64, staging_dev_ptrs[0]);
        assert_eq!(key_before.3, key_after.3, "base address reused identically");
        assert_ne!(
            key_before, key_after,
            "layout_generation must distinguish equal-address reuse across grow"
        );
        assert_eq!(layout_generation, 2);
    }

    #[test]
    fn whole_step_layout_overflow_returns_invalid_shape_without_reserving_flight() {
        let mut ctrl = WholeStepGateController::new();

        // Overflowing `num_barriers` (next_power_of_two and byte product).
        let err_barriers = WholeStepLayoutPlan::plan(2, usize::MAX, 256, 0, 0);
        assert!(matches!(err_barriers, Err(CollectiveError::InvalidShape(_))));
        let err_barriers_mul =
            WholeStepLayoutPlan::plan(2, (usize::MAX / EPOCH_WORD_STRIDE) + 1, 256, 0, 0);
        assert!(matches!(
            err_barriers_mul,
            Err(CollectiveError::InvalidShape(_))
        ));

        // Overflowing `max_elem_bytes` (align_up and 2 * P * stride).
        let err_align = WholeStepLayoutPlan::plan(2, 4, usize::MAX, 0, 0);
        assert!(matches!(err_align, Err(CollectiveError::InvalidShape(_))));
        let err_stage = WholeStepLayoutPlan::plan(2, 4, usize::MAX / 2, 0, 0);
        assert!(matches!(err_stage, Err(CollectiveError::InvalidShape(_))));

        // Overflowing `control_stage_required_bytes` & `plan_control_stage_stride`.
        assert!(matches!(
            control_stage_required_bytes_from_lens([usize::MAX]),
            Err(CollectiveError::InvalidShape(_))
        ));
        assert!(matches!(
            control_stage_required_bytes_from_lens([usize::MAX - 127, 256]),
            Err(CollectiveError::InvalidShape(_))
        ));
        assert!(matches!(
            plan_control_stage_stride(2, 0, (isize::MAX as usize) + 1, false),
            Err(CollectiveError::InvalidShape(_))
        ));
        assert!(matches!(
            plan_control_stage_stride(4, 0, (usize::MAX / 4) + 1, false),
            Err(CollectiveError::InvalidShape(_))
        ));

        // Overflowing `grow_whole_step_staging_buffers` leaves generation and
        // live staging completely untouched.
        let mut gen = 7u64;
        let mut p2p: Vec<usize> = Vec::new();
        let mut host = Some(128usize);
        let mut ptrs = vec![0x5000u64, 0x5000u64];
        let mut stride = 256usize;
        let grow_err = grow_whole_step_staging_buffers(
            2,
            usize::MAX / 2,
            true,
            &mut gen,
            &mut p2p,
            &mut host,
            &mut ptrs,
            &mut stride,
            |_, _| true,
            |_, _| unreachable!("must reject overflow before allocating"),
            |_| unreachable!("must reject overflow before allocating"),
        );
        assert!(matches!(grow_err, Err(CollectiveError::InvalidShape(_))));
        assert_eq!(gen, 7);
        assert_eq!(host, Some(128));
        assert_eq!(ptrs, vec![0x5000, 0x5000]);
        assert_eq!(stride, 256);

        // Because layout validation runs BEFORE `controller.begin`, controller
        // remains idle and unquarantined so a valid flight still succeeds.
        assert!(!ctrl.is_quarantined());
        let gate = ctrl.begin(4).unwrap();
        assert_eq!(ctrl.finish(gate, true).unwrap(), (4, true));
    }

    #[test]
    fn seismic_argmax_f32_preserves_nan_and_neg_inf() {
        let require_multi_gpu =
            std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
        let group = match CudaCollectiveGroup::new(CudaCollectiveConfig::new(vec![0, 1])) {
            Ok(g) => g,
            Err(e) => {
                if require_multi_gpu {
                    panic!(
                        "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but CudaCollectiveGroup::new failed: {e}"
                    );
                }
                return;
            }
        };
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };

        let cases: &[(&str, Vec<f32>, bool)] = &[
            ("all_nan", vec![f32::NAN; 17], true),
            ("partial_nan", vec![1.0, 5.0, f32::NAN, 9.0, 2.0], true),
            ("all_neg_inf", vec![f32::NEG_INFINITY; 17], false),
        ];
        for (label, logits, expect_nan) in cases {
            let dev = group.contexts[0].alloc_device(logits.len() * 4).unwrap();
            group.contexts[0]
                .upload_sync(dev.device_ptr(), &to_bytes(logits))
                .unwrap();
            let op = group.argmax_op(0, dev.device_ptr(), logits.len()).unwrap();
            // SAFETY: `op` targets `group.contexts[0]` and `dev` + `argmax_stage`
            // outlive `stream_synchronize` below.
            unsafe {
                op.launch_on_peer_stream(&group.contexts[0], &group.streams[0])
                    .unwrap();
            }
            group.contexts[0]
                .stream_synchronize(&group.streams[0])
                .unwrap();
            let (val, idx) = group.read_argmax_f32(0).unwrap();
            if *expect_nan {
                assert!(
                    val.is_nan() && idx == u32::MAX,
                    "{label}: expected (NaN, u32::MAX), got ({val}, {idx})"
                );
            } else {
                assert!(
                    val == f32::NEG_INFINITY,
                    "{label}: expected -inf, got ({val}, {idx})"
                );
            }
        }
    }

    /// Astra (`m8xhev`) proof for the fused 1-CTA AllReduce kernel:
    /// exercises actual CUDA graph replay with one rank delayed, 3 consecutive
    /// fused collectives with distinct payloads (forcing ping-pong subslot 0
    /// reuse on barrier 2), and a second flight with changed data, verifying
    /// every element against the exact reference for both `ExactF32` and
    /// `LossyBf16`.
    #[test]
    fn fused_1cta_all_reduce_delayed_rank_subslot_reuse_and_second_flight() {
        let require_multi_gpu =
            std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
        let mut group = match CudaCollectiveGroup::new(CudaCollectiveConfig::new(vec![0, 1])) {
            Ok(g) => g,
            Err(e) => {
                if require_multi_gpu {
                    panic!(
                        "MAGNITUDE_REQUIRE_MULTI_GPU=1 set, but CudaCollectiveGroup::new failed: {e}"
                    );
                }
                return;
            }
        };
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let from_bytes = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let round_bf16 = |x: f32| -> f32 {
            let bits = x.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
            f32::from_bits(rounded)
        };

        const ELEMS: usize = 5120; // matches 18.45B decode D=5120 (<= 16384 -> fused 1-CTA)
        const BARRIERS: usize = 3; // barrier 2 reuses ping-pong subslot 0!

        for precision in [
            CollectiveWirePrecision::ExactF32,
            CollectiveWirePrecision::LossyBf16,
        ] {
            group.set_wire_precision(precision);

            // Allocate 3 distinct partial buffers and 3 distinct residual buffers per rank.
            let mut partials: Vec<Vec<PeerDeviceBuffer>> = Vec::with_capacity(2);
            let mut residuals: Vec<Vec<PeerDeviceBuffer>> = Vec::with_capacity(2);
            for r in 0..2 {
                let mut ps = Vec::with_capacity(BARRIERS);
                let mut rs = Vec::with_capacity(BARRIERS);
                for _ in 0..BARRIERS {
                    ps.push(group.contexts[r].alloc_device(ELEMS * 4).unwrap());
                    rs.push(group.contexts[r].alloc_device(ELEMS * 4).unwrap());
                }
                partials.push(ps);
                residuals.push(rs);
            }

            // Prepare whole-step once; build 3-barrier replay graphs for rank 0 and rank 1.
            let gate0 = group.prepare_whole_step(BARRIERS, ELEMS * 4).unwrap();
            let mut execs = Vec::with_capacity(2);
            for r in 0..2 {
                let mut g = PeerGraph::new(&group.contexts[r]).unwrap();
                let start_op = group.start_gate_wait_op(r).unwrap();
                unsafe {
                    start_op.add_to_peer_graph(&mut g).unwrap();
                }
                for b in 0..BARRIERS {
                    let ops = group
                        .barrier_all_reduce_add_residual_ops(
                            r,
                            b,
                            ELEMS,
                            partials[r][b].device_ptr(),
                            residuals[r][b].device_ptr(),
                        )
                        .unwrap();
                    assert_eq!(
                        ops.len(),
                        1,
                        "expected fused 1-CTA single-op for ELEMS={ELEMS} precision={precision:?}"
                    );
                    for op in &ops {
                        unsafe {
                            op.add_to_peer_graph(&mut g).unwrap();
                        }
                    }
                }
                let exec = g.instantiate().unwrap();
                exec.upload(&group.streams[r]).unwrap();
                group.contexts[r].stream_synchronize(&group.streams[r]).unwrap();
                execs.push(exec);
            }
            // Finish gate0 cleanly before flight 1.
            group.commit_all_launched(&gate0).unwrap();
            group.finish_whole_step(gate0, true).unwrap();

            // Run 2 full flights with completely distinct data on every barrier & flight,
            // delaying rank 1's launch by 2 ms behind rank 0!
            for flight in 0..2u32 {
                let mut host_p = vec![vec![vec![0.0f32; ELEMS]; BARRIERS]; 2];
                let mut host_r = vec![vec![vec![0.0f32; ELEMS]; BARRIERS]; 2];
                for b in 0..BARRIERS {
                    for i in 0..ELEMS {
                        let base = (flight as f32 + 1.0) * 10.0 + (b as f32 + 1.0) * 3.0;
                        let p0 = base + ((i as f32) * 0.0137).sin() * 2.5;
                        let p1 = -base * 0.5 + ((i as f32) * 0.0291).cos() * 1.75;
                        let res = ((i % 37) as f32 - 18.0) * 0.25 + (flight as f32) * 0.5;
                        host_p[0][b][i] = p0;
                        host_p[1][b][i] = p1;
                        host_r[0][b][i] = res;
                        host_r[1][b][i] = res;
                    }
                    for r in 0..2 {
                        group.contexts[r]
                            .upload_sync(partials[r][b].device_ptr(), &to_bytes(&host_p[r][b]))
                            .unwrap();
                        group.contexts[r]
                            .upload_sync(residuals[r][b].device_ptr(), &to_bytes(&host_r[r][b]))
                            .unwrap();
                    }
                }

                let gate = group.prepare_whole_step(BARRIERS, ELEMS * 4).unwrap();
                // Launch rank 0 immediately and release start_gate BEFORE rank 1
                // even launches (2ms delay on rank 1!) to stress spin-wait &
                // subslot 0 reuse under strong rank skew.
                execs[0].launch(&group.streams[0]).unwrap();
                group.commit_all_launched(&gate).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(2));
                execs[1].launch(&group.streams[1]).unwrap();

                for r in 0..2 {
                    group.contexts[r].stream_synchronize(&group.streams[r]).unwrap();
                }
                group.finish_whole_step(gate, true).unwrap();

                // Verify EVERY element of EVERY barrier on BOTH ranks against exact reference.
                for b in 0..BARRIERS {
                    let mut out_bytes0 = vec![0u8; ELEMS * 4];
                    let mut out_bytes1 = vec![0u8; ELEMS * 4];
                    group.contexts[0]
                        .download_sync(residuals[0][b].device_ptr(), &mut out_bytes0)
                        .unwrap();
                    group.contexts[1]
                        .download_sync(residuals[1][b].device_ptr(), &mut out_bytes1)
                        .unwrap();
                    let out0 = from_bytes(&out_bytes0);
                    let out1 = from_bytes(&out_bytes1);
                    for i in 0..ELEMS {
                        let expected = match precision {
                            CollectiveWirePrecision::ExactF32 => {
                                host_r[0][b][i] + (host_p[0][b][i] + host_p[1][b][i])
                            }
                            CollectiveWirePrecision::LossyBf16 => {
                                host_r[0][b][i]
                                    + (round_bf16(host_p[0][b][i]) + round_bf16(host_p[1][b][i]))
                            }
                        };
                        assert_eq!(
                            out0[i].to_bits(),
                            expected.to_bits(),
                            "precision={precision:?} flight={flight} barrier={b} idx={i}: rank0 {} != expected {}",
                            out0[i],
                            expected
                        );
                        assert_eq!(
                            out1[i].to_bits(),
                            expected.to_bits(),
                            "precision={precision:?} flight={flight} barrier={b} idx={i}: rank1 {} != expected {}",
                            out1[i],
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pipelined_prefill_lifecycle_grow_sync_failure_quarantines_without_replacing() {
        let mut lc = PipelinedPrefillLifecycle::default();
        assert!(lc.check_grow(true, || Ok(())).unwrap());
        assert!(!lc.is_quarantined());

        // Subsequent grow whose stream_synchronize fails MUST propagate the
        // error and permanently quarantine without allowing buffer replacement.
        let err = lc
            .check_grow(true, || {
                Err(CollectiveError::Backend("simulated stream sync failure on grow".into()))
            })
            .expect_err("grow must propagate stream sync failure");
        assert!(matches!(err, CollectiveError::Backend(_)));
        assert!(lc.is_quarantined());

        // All subsequent operations are refused with SlotQuarantined.
        assert!(matches!(
            lc.prepare_start(0, [0x100, 0x200]),
            Err(CollectiveError::SlotQuarantined { slot: 0 })
        ));
        assert!(matches!(
            lc.prepare_finish(1, 128, [0x100, 0x200]),
            Err(CollectiveError::SlotQuarantined { slot: 1 })
        ));
        assert!(matches!(
            lc.complete_drain(Ok(())),
            Err(CollectiveError::SlotQuarantined { slot: 0 })
        ));
        assert!(matches!(
            lc.check_grow(false, || Ok(())),
            Err(CollectiveError::SlotQuarantined { slot: 0 })
        ));
    }

    #[test]
    fn pipelined_prefill_lifecycle_drain_failure_preserves_sub_in_use_and_quarantines() {
        let mut lc = PipelinedPrefillLifecycle::default();
        let streams = [0x100usize, 0x200usize];
        let wrong_streams = [0x100usize, 0x300usize];

        // Finishing an unstarted sub-slot MUST be rejected.
        assert!(lc.prepare_finish(0, 256, streams).is_err());

        // First start on sub 0 marks sub_in_use[0] = true and owns stream IDs.
        assert!(!lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, CollectiveWirePrecision::ExactF32);
        assert_eq!(lc.sub_in_use(), [true, false]);
        assert_eq!(lc.owned_compute_streams(), Some(streams));

        // Starting sub 0 twice without finish MUST be rejected.
        assert!(lc.prepare_start(0, streams).is_err());
        // Finishing with mismatched count or mismatched streams MUST be rejected.
        assert!(lc.prepare_finish(0, 512, streams).is_err());
        assert!(lc.prepare_finish(0, 256, wrong_streams).is_err());
        // Starting sub 1 with mismatched streams MUST be rejected.
        assert!(lc.prepare_start(1, wrong_streams).is_err());

        // Growing while a sub-slot is in use MUST be refused.
        assert!(lc.check_grow(true, || Ok(())).is_err());

        // Second start on sub 1 marks sub_in_use[1] = true.
        assert!(!lc.prepare_start(1, streams).unwrap());
        lc.commit_start(1, 256, CollectiveWirePrecision::ExactF32);
        assert_eq!(lc.sub_in_use(), [true, true]);

        // Finishing sub 0 with matching count and streams succeeds; reusing sub 0
        // then reports reusing = true.
        assert_eq!(
            lc.prepare_finish(0, 256, streams).unwrap(),
            CollectiveWirePrecision::ExactF32
        );
        lc.commit_finish(0);
        assert!(lc.prepare_finish(0, 256, streams).is_err());
        assert!(lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, CollectiveWirePrecision::ExactF32);

        // Failed drain MUST NOT clear sub_in_use or owned streams and MUST quarantine.
        let err = lc
            .complete_drain(Err(CollectiveError::Backend(
                "simulated CE/compute drain sync failure".into(),
            )))
            .expect_err("drain failure must return Err");
        assert!(matches!(err, CollectiveError::Backend(_)));
        assert_eq!(
            lc.sub_in_use(),
            [true, true],
            "failed drain must NEVER clear sub_in_use"
        );
        assert_eq!(lc.owned_compute_streams(), Some(streams));
        assert!(lc.is_quarantined());
        assert!(matches!(
            lc.prepare_start(0, streams),
            Err(CollectiveError::SlotQuarantined { slot: 0 })
        ));
    }

    #[test]
    fn pipelined_prefill_lifecycle_snapshots_wire_precision_per_flight() {
        let mut lc = PipelinedPrefillLifecycle::default();
        let streams = [0x100usize, 0x200usize];
        let mut group_precision = CollectiveWirePrecision::LossyBf16;

        // Start flight on sub 0 with LossyBf16.
        assert!(!lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, group_precision);

        // Mid-flight wire_precision change on the group MUST NOT alter the
        // snapshotted precision returned by prepare_finish for sub 0.
        group_precision = CollectiveWirePrecision::ExactF32;
        assert_eq!(group_precision, CollectiveWirePrecision::ExactF32);
        let finish_precision = lc.prepare_finish(0, 256, streams).unwrap();
        assert_eq!(
            finish_precision,
            CollectiveWirePrecision::LossyBf16,
            "finish must use the snapshotted wire_precision from start, not live self.wire_precision"
        );
        lc.commit_finish(0);

        // Subsequent flight on sub 0 snapshots the new ExactF32 precision.
        assert!(lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, group_precision);
        assert_eq!(
            lc.prepare_finish(0, 256, streams).unwrap(),
            CollectiveWirePrecision::ExactF32
        );
        lc.commit_finish(0);
        lc.complete_drain(Ok(())).unwrap();
    }

    #[test]
    fn pipelined_prefill_lifecycle_partial_issue_enters_drain_only_until_drained() {
        let mut lc = PipelinedPrefillLifecycle::default();
        let streams = [0x100usize, 0x200usize];

        // Case 1: partial start (rank 0 issued, rank 1 failed -> commit_start NOT called).
        assert!(!lc.prepare_start(0, streams).unwrap());
        assert_eq!(lc.sub_in_use(), [true, false]);
        // Neither start nor finish nor grow may proceed on a drain-only slot.
        assert!(lc.prepare_start(0, streams).is_err());
        assert!(lc.prepare_finish(0, 256, streams).is_err());
        assert!(lc.check_grow(true, || Ok(())).is_err());

        // Clean drain resets the pipeline back to idle and allows reuse.
        lc.complete_drain(Ok(())).unwrap();
        assert_eq!(lc.sub_in_use(), [false, false]);

        // Case 2: start succeeds, then finish fails mid-way (e.g. rank 1 fails
        // to record ev_reduce_done -> commit_finish NOT called).
        assert!(!lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, CollectiveWirePrecision::LossyBf16);
        assert_eq!(
            lc.prepare_finish(0, 256, streams).unwrap(),
            CollectiveWirePrecision::LossyBf16
        );
        // Without commit_finish, sub 0 MUST stay drain-only and reject reuse!
        assert!(lc.prepare_start(0, streams).is_err());
        assert!(lc.prepare_finish(0, 256, streams).is_err());
        assert!(lc.check_grow(true, || Ok(())).is_err());

        // Failed drain quarantines permanently; clean drain recovers.
        let mut lc_fail = lc.clone();
        assert!(lc_fail
            .complete_drain(Err(CollectiveError::Backend("sync failed".into())))
            .is_err());
        assert!(lc_fail.is_quarantined());

        lc.complete_drain(Ok(())).unwrap();
        assert!(!lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, CollectiveWirePrecision::ExactF32);
    }

    #[test]
    fn prefill_pipe_chunks_covers_small_aligned_and_odd_tail_payloads() {
        assert!(prefill_pipe_chunks(0, true).is_empty());
        assert_eq!(prefill_pipe_chunks(4096, true), vec![(0, 4096)]);
        assert_eq!(
            prefill_pipe_chunks(4 * 1024 * 1024, false),
            vec![(0, 4 * 1024 * 1024)]
        );
        assert_eq!(
            prefill_pipe_chunks(PREFILL_PIPE_CHUNK_THRESHOLD_BYTES - 4, true),
            vec![(0, PREFILL_PIPE_CHUNK_THRESHOLD_BYTES - 4)]
        );
        let c4m = prefill_pipe_chunks(4 * 1024 * 1024, true);
        assert_eq!(c4m.len(), PREFILL_PIPE_CHUNKS);
        for &(off, len) in &c4m {
            assert_eq!(off % 64, 0);
            assert_eq!(len, 512 * 1024);
        }
        for total in [
            PREFILL_PIPE_CHUNK_THRESHOLD_BYTES,
            PREFILL_PIPE_CHUNK_THRESHOLD_BYTES + 3,
            4 * 1024 * 1024 + 13,
        ] {
            let chunks = prefill_pipe_chunks(total, true);
            assert!(!chunks.is_empty() && chunks.len() <= PREFILL_PIPE_CHUNKS);
            let mut pos = 0usize;
            for &(off, len) in &chunks {
                assert_eq!(off, pos);
                assert_eq!(off % 64, 0);
                assert!(len > 0);
                pos += len;
            }
            assert_eq!(pos, total);
        }
    }

    #[test]
    fn contiguous_control_span_coalesces_slab_and_rejects_disjoint_buffers() {
        let a = [1u8; 4];
        let b = [2u8; 16];
        let c = [3u8; 8];
        assert_eq!(
            contiguous_control_span(&[(0x1000, &a), (0x1040, &b), (0x1080, &c)]),
            Some((0x1000, 0x88))
        );
        assert_eq!(contiguous_control_span(&[(0x1000, &a)]), None);
        assert_eq!(
            contiguous_control_span(&[(0x1000, &a), (0x2000, &b)]),
            None
        );
        assert_eq!(
            contiguous_control_span(&[(0x1040, &b), (0x1000, &a)]),
            None
        );
    }
}

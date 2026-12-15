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

use crate::dtype::{apply_reduce_write_mode, reduce_allreduce_sum_into, CollectiveDType};
use seismic_codegen::cpu::ordered::OrderedFold;
use crate::kernels::{grid_for, CollectiveKernels, ReduceKernelKind, BLOCK_THREADS};
use seismic_measure::links::CudaExchange;
use crate::ring::{CollectiveRing, CommittedFlight, RingError, StagedFlight, DEFAULT_RING_SLOTS};
use crate::vulkan::{
    validate_participants, HostStagedCollectiveGraph,
    HostStagedCollectiveGroup, HostStagedConfig, HostStagedEndpoint,
};
use seismic_cuda::direct::DirectExternalOp;
use seismic_cuda::peer::{
    BatchOpKind, DriverError, PeerContext, PeerContextGuard, PeerDeviceBuffer, PeerEntries,
    PeerEvent, PeerFunction, PeerGraph, PeerGraphExec, PeerGraphNode, PeerModule, PeerStream,
    PeerStreamRef, PortableMapped,
};
use seismic_lang::intrinsics::ReduceOp;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{CollectiveOp, RankId};
use seismic_topology::BackendName;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::sync::Arc;
use thiserror::Error;

pub use seismic_measure::links::DEFAULT_LOW_LATENCY_THRESHOLD_BYTES;

/// Cache-line stride (bytes) for per-rank epoch words (prevents false sharing).
const EPOCH_WORD_STRIDE: usize = 64;

/// Ping-pong sub-buffers per ring slot so multi-step graphs (`steps_per_graph > 1`)
/// are race-free by construction without an extra barrier.
const PING_PONG_SUBSLOTS: usize = 2;

/// Bounded wall-time spin-poll window shared across all ranks when waiting on
/// a small staged stream collective (`CudaExchange::Staged`) before falling
/// back to OS-blocking `cuEventSynchronize`.
const STAGED_EVENT_POLL_BUDGET: std::time::Duration = std::time::Duration::from_micros(250);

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

/// Precision and reduction-ordering policy for collective operations.
///
/// - [`DeterministicF32`]: mandatory whenever `exact_floor` or
///   [`PrecisionContract::Exact`] is active — strict rank-order (`0..P-1`) FP32
///   accumulation with zero wire narrowing and zero reassociation.
/// - [`F32`]: full FP32 wire precision without requiring strict rank order.
/// - [`LossyBf16`]: explicitly admitted lossy BF16 wire compression (never
///   admitted under `Exact` / `exact_floor`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CollectivePrecisionPolicy {
    #[default]
    DeterministicF32,
    F32,
    LossyBf16,
}

impl CollectivePrecisionPolicy {
    /// Resolve and validate `requested` against the full [`PrecisionContract`]
    /// and `exact_floor` flag, failing closed whenever `Exact`, `exact_floor`,
    /// a `PerObservable` exact observable, or a tight RMS ceiling forbids
    /// non-deterministic or lossy wire precision.
    pub fn resolve_for_contract(
        contract: &PrecisionContract,
        exact_floor: bool,
        requested: Self,
    ) -> Result<Self, CollectiveError> {
        let require_exact =
            exact_floor || contract.is_exact() || contract.has_any_exact_observable();
        requested.validate_for_exact_floor(require_exact)?;
        if requested == Self::LossyBf16
            && !contract.allows_narrowing_floor(
                seismic_lang::precision::BF16_ROUNDING_RMS_F64,
                None,
                &seismic_lang::precision::DeclaredProvenance::default(),
            )
        {
            return Err(CollectiveError::PrecisionContractViolation(format!(
                "PrecisionContract {contract:?} forbids CollectivePrecisionPolicy::LossyBf16 (BF16 rounding RMS exceeds contract allowance)"
            )));
        }
        Ok(requested)
    }

    /// Validate that this policy satisfies `exact_floor` (fails closed unless
    /// [`Self::DeterministicF32`] when `exact_floor == true`).
    pub fn validate_for_exact_floor(self, exact_floor: bool) -> Result<(), CollectiveError> {
        if exact_floor && self != Self::DeterministicF32 {
            return Err(CollectiveError::PrecisionContractViolation(format!(
                "exact_floor / Exact contract requires CollectivePrecisionPolicy::DeterministicF32, got {self:?}"
            )));
        }
        Ok(())
    }

    /// Map this policy to the wire precision used on cross-device links.
    #[inline]
    pub const fn wire_precision(self) -> CollectiveWirePrecision {
        match self {
            Self::DeterministicF32 | Self::F32 => CollectiveWirePrecision::ExactF32,
            Self::LossyBf16 => CollectiveWirePrecision::LossyBf16,
        }
    }

    /// True iff this policy mandates deterministic rank-order reduction.
    #[inline]
    pub const fn requires_deterministic_order(self) -> bool {
        matches!(self, Self::DeterministicF32)
    }
}

/// Directed collective operation request executed on a single-owner
/// [`CollectiveGroup`] over rank-ordered host/device-staged slices.
pub struct DirectedCollectiveSlicesRequest<'a> {
    pub op: CollectiveOp,
    pub ranks: &'a [RankId],
    pub dtype: CollectiveDType,
    pub payload_bytes: usize,
    pub exact_floor: bool,
    pub precision: CollectivePrecisionPolicy,
    pub write_mode: ReduceWriteMode,
    pub src_slices: &'a [&'a [u8]],
    pub dst_slices: &'a mut [&'a mut [u8]],
}

/// Optional IEEE round-to-nearest-even activation rounding applied to the
/// reduced F32 sum `sum_r partial_r[i]` before writing (or adding to `dst[i]`).
///
/// Used when sharded `attention_output` emits unrounded F32 partials so `P >= 2`
/// applies ONE `round_A` after summing all ranks' partials and BEFORE adding
/// `residual` — matching `P = 1`'s `residual + round_A(p0 + p1 + ...)` bit-for-bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ReduceRounding {
    Bf16,
    F16,
}

impl ReduceRounding {
    /// IEEE round-to-nearest-even from `f32` to the activation format and back to `f32`.
    #[inline]
    pub fn round_f32(self, value: f32) -> f32 {
        match self {
            Self::Bf16 => crate::dtype::bf16_bits_to_f32(crate::dtype::f32_to_bf16_bits_rn(value)),
            Self::F16 => crate::dtype::f16_bits_to_f32(crate::dtype::f32_to_f16_bits_rn(value)),
        }
    }
}

/// How an `AllReduce` reduction writes its reduced sum into the destination buffer.
///
/// - [`AddResidual`]: `dst[i] = dst[i] + sum_r partial_r[i]` (fused residual add).
/// - [`OverwriteDst`]: `dst[i] = sum_r partial_r[i]` (pure overwrite; never reads
///   old `dst[i]`, so stale values or `NaN` in `dst` are completely replaced).
/// - [`AddResidualRounded`]: `dst[i] = dst[i] + round_A(sum_r partial_r[i])`.
/// - [`OverwriteDstRounded`]: `dst[i] = round_A(sum_r partial_r[i])`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ReduceWriteMode {
    #[default]
    AddResidual,
    OverwriteDst,
    AddResidualRounded(ReduceRounding),
    OverwriteDstRounded(ReduceRounding),
}

impl ReduceWriteMode {
    /// Whether this mode overwrites `dst` instead of adding to `dst`.
    #[inline]
    pub const fn is_overwrite(self) -> bool {
        matches!(self, Self::OverwriteDst | Self::OverwriteDstRounded(_))
    }

    /// Optional activation rounding applied to the reduced F32 sum before write/add.
    #[inline]
    pub const fn rounding(self) -> Option<ReduceRounding> {
        match self {
            Self::AddResidual | Self::OverwriteDst => None,
            Self::AddResidualRounded(r) | Self::OverwriteDstRounded(r) => Some(r),
        }
    }

    /// Compact PTX mode code for F32 and `LossyBf16` reduction kernels:
    /// bit 0 = overwrite (0 add residual, 1 overwrite dst),
    /// bits 1..2 = rounding (0 none, 1 bf16, 2 f16).
    #[inline]
    pub const fn ptx_code(self) -> u32 {
        let overwrite = self.is_overwrite() as u32;
        let round = match self.rounding() {
            None => 0u32,
            Some(ReduceRounding::Bf16) => 1u32,
            Some(ReduceRounding::F16) => 2u32,
        };
        overwrite | (round << 1)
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
    #[error("token does not match an active flight on this collective group")]
    InvalidFlight,
    #[error("invalid collective layout or shape: {0}")]
    InvalidShape(String),
    #[error("collective precision contract violation: {0}")]
    PrecisionContractViolation(String),
}

/// Configuration for creating a `P >= 2` CUDA [`CollectiveGroup`].
#[derive(Clone, Debug)]
pub struct CudaCollectiveConfig {
    /// Ordered CUDA device ordinals (`0..P-1`), defining deterministic FP32
    /// reduction order.
    pub ordinals: Vec<u32>,
    /// Maximum low-latency decode payload per collective in bytes (default 128 KB).
    pub max_low_latency_bytes: usize,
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
            max_low_latency_bytes: DEFAULT_LOW_LATENCY_THRESHOLD_BYTES,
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

    const fn active_num_barriers(&self) -> Option<usize> {
        match self.active_flight {
            Some((_, num_barriers)) => Some(num_barriers),
            None => None,
        }
    }

    /// Decide on [`Drop`] whether whole-step staging and `start_gate` must be
    /// permanently retained (and controller marked quarantined): true if already
    /// quarantined, or if `active_flight` is still active (whole-step graphs run
    /// on caller-owned external compute streams whose quiescence cannot be proven
    /// by synchronizing internal group streams).
    fn should_retain_on_drop(&mut self) -> bool {
        if self.quarantined {
            return true;
        }
        if self.active_flight.is_some() {
            self.quarantined = true;
            return true;
        }
        false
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

/// Active pipelined-prefill flight parameters recorded on [`WholeStepState`]
/// so `abort_partial_launch_ranks` and `finish_whole_step` operate on the
/// exact flag slab and barrier count bound by `prepare_whole_step_pipelined`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PipelinedFlightFlags {
    num_barriers: usize,
    num_chunks: usize,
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
    /// (`[rank][sub][peer_slot]`, storing ONLY the `P - 1` immutable peer
    /// staging pointers; `local_src` is passed per launch via kernel params).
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
    #[cfg(any(test, feature = "fixtures"))]
    drained_control_upload_count: u64,
    /// Optional fault injection: fail `upload_controls_async` on `(rank, write_idx)`.
    #[cfg(any(test, feature = "fixtures"))]
    inject_fail_control_upload: Option<(usize, usize)>,
    /// Optional fault injection: fail the next `drain_issued_control_uploads` call.
    #[cfg(any(test, feature = "fixtures"))]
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
            #[cfg(any(test, feature = "fixtures"))]
            drained_control_upload_count: 0,
            #[cfg(any(test, feature = "fixtures"))]
            inject_fail_control_upload: None,
            #[cfg(any(test, feature = "fixtures"))]
            inject_fail_control_drain: false,
        }
    }

    fn bump_layout_generation(&mut self) {
        self.layout_generation = self
            .layout_generation
            .checked_add(1)
            .expect("whole-step layout_generation overflow");
    }

    fn validate_barrier_all_reduce(
        &self,
        ranks: usize,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        wire_precision: CollectiveWirePrecision,
    ) -> Result<(), CollectiveError> {
        if rank >= ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: rank,
            });
        }
        if self.controller.is_quarantined() {
            return Err(CollectiveError::SlotQuarantined { slot: 0 });
        }
        let num_barriers = self
            .controller
            .active_num_barriers()
            .ok_or(CollectiveError::InvalidFlight)?;
        if self.flags_dev_ptrs.is_empty()
            || self.flags_dev_ptrs.len() != ranks
            || self.staging_dev_ptrs.is_empty()
            || self.staging_dev_ptrs.len() != ranks
            || (ranks > 2 && self.ptr_table_dev_ptrs.len() != ranks)
        {
            return Err(CollectiveError::Backend(
                "whole-step staging or flag buffers are not prepared".into(),
            ));
        }
        if barrier_idx >= num_barriers || barrier_idx >= self.flags_capacity_barriers {
            return Err(CollectiveError::InvalidShape(format!(
                "whole-step barrier_idx {barrier_idx} out of range (prepared={num_barriers}, capacity={})",
                self.flags_capacity_barriers
            )));
        }
        let wire_bytes = elem_count
            .checked_mul(wire_precision.wire_bytes_per_elem())
            .ok_or(CollectiveError::CountOverflow { count: elem_count })?;
        if wire_bytes > self.stage_stride_bytes {
            return Err(CollectiveError::InvalidShape(format!(
                "whole-step wire payload {wire_bytes} bytes exceeds prepared stage_stride_bytes {}",
                self.stage_stride_bytes
            )));
        }
        Ok(())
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

/// Keep input and destination leases until the matching wait succeeds
/// or all participating streams drain. After slot reuse, only the newer
/// ticket covers the chained readers of the previous issue.
#[must_use = "retain this ticket until completion or drain all streams"]
#[derive(Debug)]
pub struct StreamCollectiveTicket(Option<StreamIssue>);

#[derive(Debug)]
struct StreamIssue {
    group_id: u64,
    epoch: u64,
    sub: usize,
    exchange: CudaExchange,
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
static NEXT_CUDA_GROUP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct CudaCollectiveGraph {
    group_id: u64,
    ranks: usize,
    dtype: CollectiveDType,
    count: usize,
    steps_per_graph: u32,
    nodes_per_rank: usize,
    /// Actual barrier synchronization mode captured into this graph.
    sync_mode: HostSyncMode,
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
    pub fn cuda(config: CudaCollectiveConfig, entries: Vec<PeerEntries>) -> Result<Self, CollectiveError> {
        if config.ordinals.len() <= 1 {
            return Ok(Self::Local);
        }
        Ok(Self::Cuda(Box::new(CudaCollectiveGroup::new(config, entries)?)))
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
    pub fn build_low_latency_graph(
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
                .build_low_latency_graph(dtype, count, device_ptrs, steps_per_graph)
                .map(|graph| CollectiveGraph::Cuda(Box::new(graph))),
            Self::HostStagedCrossBackend(g) => g
                .build_low_latency_graph(dtype, count, device_ptrs, steps_per_graph)
                .map(|graph| CollectiveGraph::HostStaged(Box::new(graph))),
        }
    }

    /// Launch one replay of `graph` on the next ring slot.
    pub fn launch_low_latency_graph(
        &mut self,
        graph: &CollectiveGraph,
    ) -> Result<FlightTicket, CollectiveError> {
        match (self, graph) {
            (Self::Local, CollectiveGraph::Local) => Ok(FlightTicket::Local),
            (Self::Cuda(g), CollectiveGraph::Cuda(cg)) => {
                g.launch_low_latency_graph(cg).map(FlightTicket::Cuda)
            }
            (Self::HostStagedCrossBackend(g), CollectiveGraph::HostStaged(hg)) => {
                g.launch_low_latency_graph(hg).map(FlightTicket::HostStaged)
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
    /// until the streams complete. Reuse chains the old sub-slot's readers
    /// into the new ticket. A superseded ticket or failed wait provides no
    /// permission to release those pointers.
    pub unsafe fn all_reduce_add_residual_on_streams(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        residual_ptrs: &[u64],
        streams: &[*mut c_void],
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        unsafe {
            self.all_reduce_on_streams_with_mode(
                dtype,
                count,
                partial_ptrs,
                residual_ptrs,
                streams,
                ReduceWriteMode::AddResidual,
            )
        }
    }

    /// Like [`Self::all_reduce_add_residual_on_streams`] with [`ReduceWriteMode::OverwriteDst`]
    /// (`dst = sum_r(partial_r)` without reading old `dst`).
    ///
    /// # Safety
    /// Same safety contract as [`Self::all_reduce_add_residual_on_streams`].
    pub unsafe fn all_reduce_store_on_streams(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        dst_ptrs: &[u64],
        streams: &[*mut c_void],
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        unsafe {
            self.all_reduce_on_streams_with_mode(
                dtype,
                count,
                partial_ptrs,
                dst_ptrs,
                streams,
                ReduceWriteMode::OverwriteDst,
            )
        }
    }

    /// Stream-ordered AllReduce writing to `dst_ptrs` according to `mode`.
    ///
    /// # Safety
    /// Same safety contract as [`Self::all_reduce_add_residual_on_streams`].
    pub unsafe fn all_reduce_on_streams_with_mode(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        dst_ptrs: &[u64],
        streams: &[*mut c_void],
        mode: ReduceWriteMode,
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        match self {
            Self::Local => {
                if partial_ptrs.len() != 1 || dst_ptrs.len() != 1 || streams.len() != 1 {
                    let actual = if partial_ptrs.len() != 1 {
                        partial_ptrs.len()
                    } else if dst_ptrs.len() != 1 {
                        dst_ptrs.len()
                    } else {
                        streams.len()
                    };
                    return Err(CollectiveError::RankCountMismatch {
                        expected: 1,
                        actual,
                    });
                }
                if count > 0
                    && (mode != ReduceWriteMode::OverwriteDst || partial_ptrs[0] != dst_ptrs[0])
                {
                    return Err(CollectiveError::Backend(
                        "Local stream collective is only a no-op for OverwriteDst with partial_ptrs[0] == dst_ptrs[0] (or count == 0); cannot write distinct dst or non-OverwriteDst mode on device pointers without a GPU backend".into(),
                    ));
                }
                Ok(StreamCollectiveTicket(None))
            }
            Self::Cuda(g) => unsafe {
                g.all_reduce_on_streams_with_mode(
                    dtype,
                    count,
                    partial_ptrs,
                    dst_ptrs,
                    streams,
                    mode,
                )
            },
            Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "all_reduce_on_streams_with_mode is only supported on CUDA groups".into(),
            )),
        }
    }

    /// Execute one deterministic FP32 rank-order `AllReduce(SUM)` over host
    /// byte slices, writing into `dsts` according to `mode` (`OverwriteDst` or
    /// `AddResidual`).
    ///
    /// Works across all backends (`Local`, `HostStagedCrossBackend`, and
    /// `Cuda`), reusing the group's host staging ring for
    /// `HostStagedCrossBackend` with zero per-call heap allocations once sized.
    pub fn all_reduce_host_slices_with_mode(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partials: &[&[u8]],
        dsts: &mut [&mut [u8]],
        mode: ReduceWriteMode,
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Local => {
                if partials.len() != 1 || dsts.len() != 1 {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: 1,
                        actual: partials.len().max(dsts.len()),
                    });
                }
                let payload_bytes = dtype
                    .payload_bytes(count)
                    .ok_or(CollectiveError::CountOverflow { count })?;
                if partials[0].len() != payload_bytes || dsts[0].len() != payload_bytes {
                    return Err(CollectiveError::InvalidShape(format!(
                        "local slice byte length mismatch (partial={}, dst={}, expected={payload_bytes})",
                        partials[0].len(),
                        dsts[0].len()
                    )));
                }
                apply_reduce_write_mode(dtype, partials[0], dsts[0], mode);
                Ok(())
            }
            Self::HostStagedCrossBackend(g) => {
                g.all_reduce_slices_with_mode(dtype, count, partials, dsts, mode)
            }
            Self::Cuda(g) => {
                let ranks = g.ranks();
                if partials.len() != ranks || dsts.len() != ranks {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: ranks,
                        actual: if partials.len() != ranks {
                            partials.len()
                        } else {
                            dsts.len()
                        },
                    });
                }
                let payload_bytes = dtype
                    .payload_bytes(count)
                    .ok_or(CollectiveError::CountOverflow { count })?;
                for (rank, slice) in partials.iter().enumerate() {
                    if slice.len() != payload_bytes {
                        return Err(CollectiveError::InvalidShape(format!(
                            "rank {rank} partial byte length {} != expected {payload_bytes}",
                            slice.len()
                        )));
                    }
                }
                for (rank, slice) in dsts.iter().enumerate() {
                    if slice.len() != payload_bytes {
                        return Err(CollectiveError::InvalidShape(format!(
                            "rank {rank} dst byte length {} != expected {payload_bytes}",
                            slice.len()
                        )));
                    }
                }
                if payload_bytes == 0 {
                    return Ok(());
                }
                let mut reduced = vec![0u8; payload_bytes];
                reduce_allreduce_sum_into(dtype, partials, &mut reduced);
                for dst in dsts.iter_mut() {
                    apply_reduce_write_mode(dtype, &reduced, dst, mode);
                }
                Ok(())
            }
        }
    }

    /// Execute one directed `CollectiveOp` (`AllReduce`, `AllGather`,
    /// `ReduceScatter`, or `SendRecv`) on this single-owner [`CollectiveGroup`],
    /// strictly enforcing rank count, rank uniqueness/order, precision policy
    /// (`DeterministicF32` for `exact_floor`), and exact payload byte bounds.
    pub fn execute_directed_collective_slices(
        &mut self,
        req: &mut DirectedCollectiveSlicesRequest<'_>,
    ) -> Result<(), CollectiveError> {
        req.precision.validate_for_exact_floor(req.exact_floor)?;
        if req.ranks.is_empty() {
            return Err(CollectiveError::RankCountMismatch {
                expected: self.rank_count(),
                actual: 0,
            });
        }
        let elem_bytes = req.dtype.element_bytes();
        let group_ranks = self.rank_count();

        // Reject duplicate ranks in `req.ranks` for every op.
        for (i, &r) in req.ranks.iter().enumerate() {
            if req.ranks[i + 1..].contains(&r) {
                return Err(CollectiveError::InvalidShape(format!(
                    "duplicate rank {r:?} in directed collective ranks"
                )));
            }
        }
        let check_rank_bounds = |ranks: &[RankId]| -> Result<(), CollectiveError> {
            for &r in ranks {
                if (r.0 as usize) >= group_ranks {
                    return Err(CollectiveError::InvalidShape(format!(
                        "directed collective rank {} out of bounds for collective group of {} ranks",
                        r.0, group_ranks
                    )));
                }
            }
            Ok(())
        };

        match req.op {
            CollectiveOp::SendRecv => {
                if req.ranks.len() != 2 {
                    return Err(CollectiveError::InvalidShape(format!(
                        "SendRecv requires exactly 2 distinct ranks [src, dst], got {}",
                        req.ranks.len()
                    )));
                }
                if group_ranks < 2 {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: 2,
                        actual: group_ranks,
                    });
                }
                check_rank_bounds(req.ranks)?;
                if req.src_slices.len() != 1 || req.dst_slices.len() != 1 {
                    return Err(CollectiveError::InvalidShape(format!(
                        "SendRecv requires 1 src and 1 dst slice, got src={}, dst={}",
                        req.src_slices.len(),
                        req.dst_slices.len()
                    )));
                }
                let src = req.src_slices[0];
                let dst = &mut req.dst_slices[0];
                if src.len() != req.payload_bytes || dst.len() != req.payload_bytes {
                    return Err(CollectiveError::InvalidShape(format!(
                        "SendRecv slice length mismatch (src={}, dst={}, expected={})",
                        src.len(),
                        dst.len(),
                        req.payload_bytes
                    )));
                }
                if req.precision == CollectivePrecisionPolicy::LossyBf16
                    && req.dtype == CollectiveDType::F32
                {
                    if req.payload_bytes % 4 != 0 {
                        return Err(CollectiveError::InvalidShape(format!(
                            "F32 SendRecv payload {} not divisible by 4",
                            req.payload_bytes
                        )));
                    }
                    let quant = round_f32_slice_via_bf16(src);
                    dst.copy_from_slice(&quant);
                } else {
                    dst.copy_from_slice(src);
                }
                Ok(())
            }
            CollectiveOp::AllReduce(reduce_op) => {
                if req.ranks.len() != group_ranks {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: group_ranks,
                        actual: req.ranks.len(),
                    });
                }
                check_rank_bounds(req.ranks)?;
                if req.src_slices.len() != group_ranks || req.dst_slices.len() != group_ranks {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: group_ranks,
                        actual: if req.src_slices.len() != group_ranks {
                            req.src_slices.len()
                        } else {
                            req.dst_slices.len()
                        },
                    });
                }
                if req.payload_bytes % elem_bytes != 0 {
                    return Err(CollectiveError::InvalidShape(format!(
                        "AllReduce payload {} not aligned to {:?} ({elem_bytes}B)",
                        req.payload_bytes, req.dtype
                    )));
                }
                let count = req.payload_bytes / elem_bytes;
                for (i, s) in req.src_slices.iter().enumerate() {
                    if s.len() != req.payload_bytes {
                        return Err(CollectiveError::InvalidShape(format!(
                            "AllReduce rank {i} src len {} != expected {}",
                            s.len(),
                            req.payload_bytes
                        )));
                    }
                }
                for (i, d) in req.dst_slices.iter().enumerate() {
                    if d.len() != req.payload_bytes {
                        return Err(CollectiveError::InvalidShape(format!(
                            "AllReduce rank {i} dst len {} != expected {}",
                            d.len(),
                            req.payload_bytes
                        )));
                    }
                }
                if req.payload_bytes == 0 {
                    return Ok(());
                }
                let quantized_storage: Vec<Vec<u8>> = if req.precision
                    == CollectivePrecisionPolicy::LossyBf16
                    && req.dtype == CollectiveDType::F32
                {
                    req.src_slices
                        .iter()
                        .map(|s| round_f32_slice_via_bf16(s))
                        .collect()
                } else {
                    Vec::new()
                };
                let effective_srcs: Vec<&[u8]> = if quantized_storage.is_empty() {
                    req.src_slices.to_vec()
                } else {
                    quantized_storage.iter().map(Vec::as_slice).collect()
                };
                match reduce_op {
                    ReduceOp::Sum => self.all_reduce_host_slices_with_mode(
                        req.dtype,
                        count,
                        &effective_srcs,
                        req.dst_slices,
                        req.write_mode,
                    ),
                    ReduceOp::Max | ReduceOp::Min => {
                        let mut reduced = vec![0u8; req.payload_bytes];
                        reduce_extrema_rank_order(
                            req.dtype,
                            reduce_op,
                            &effective_srcs,
                            &mut reduced,
                        );
                        for dst in req.dst_slices.iter_mut() {
                            apply_reduce_write_mode(req.dtype, &reduced, dst, req.write_mode);
                        }
                        Ok(())
                    }
                    ReduceOp::Argmax => Err(CollectiveError::InvalidShape(
                        "AllReduce(Argmax) is unsupported on raw slice collectives; use enqueue_argmax_f32_on_streams".into(),
                    )),
                }
            }
            CollectiveOp::AllGather => {
                if req.ranks.len() != group_ranks {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: group_ranks,
                        actual: req.ranks.len(),
                    });
                }
                check_rank_bounds(req.ranks)?;
                if req.src_slices.len() != group_ranks || req.dst_slices.len() != group_ranks {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: group_ranks,
                        actual: if req.src_slices.len() != group_ranks {
                            req.src_slices.len()
                        } else {
                            req.dst_slices.len()
                        },
                    });
                }
                let total_bytes = req
                    .payload_bytes
                    .checked_mul(group_ranks)
                    .ok_or(CollectiveError::CountOverflow {
                        count: req.payload_bytes,
                    })?;
                for (i, s) in req.src_slices.iter().enumerate() {
                    if s.len() != req.payload_bytes {
                        return Err(CollectiveError::InvalidShape(format!(
                            "AllGather rank {i} src len {} != shard {}",
                            s.len(),
                            req.payload_bytes
                        )));
                    }
                }
                for (i, d) in req.dst_slices.iter().enumerate() {
                    if d.len() != total_bytes {
                        return Err(CollectiveError::InvalidShape(format!(
                            "AllGather rank {i} dst len {} != expected total {total_bytes}",
                            d.len()
                        )));
                    }
                }
                if req.payload_bytes == 0 {
                    return Ok(());
                }
                let mut gathered = vec![0u8; total_bytes];
                for (r, s) in req.src_slices.iter().enumerate() {
                    let start = r * req.payload_bytes;
                    let end = start + req.payload_bytes;
                    if req.precision == CollectivePrecisionPolicy::LossyBf16
                        && req.dtype == CollectiveDType::F32
                    {
                        if req.payload_bytes % 4 != 0 {
                            return Err(CollectiveError::InvalidShape(format!(
                                "F32 AllGather shard {} not divisible by 4",
                                req.payload_bytes
                            )));
                        }
                        gathered[start..end].copy_from_slice(&round_f32_slice_via_bf16(s));
                    } else {
                        gathered[start..end].copy_from_slice(s);
                    }
                }
                for dst in req.dst_slices.iter_mut() {
                    dst.copy_from_slice(&gathered);
                }
                Ok(())
            }
            CollectiveOp::ReduceScatter(reduce_op) => {
                if req.ranks.len() != group_ranks {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: group_ranks,
                        actual: req.ranks.len(),
                    });
                }
                check_rank_bounds(req.ranks)?;
                if req.src_slices.len() != group_ranks || req.dst_slices.len() != group_ranks {
                    return Err(CollectiveError::RankCountMismatch {
                        expected: group_ranks,
                        actual: if req.src_slices.len() != group_ranks {
                            req.src_slices.len()
                        } else {
                            req.dst_slices.len()
                        },
                    });
                }
                let chunk_align = elem_bytes.checked_mul(group_ranks).ok_or(
                    CollectiveError::CountOverflow {
                        count: group_ranks,
                    },
                )?;
                if req.payload_bytes % chunk_align != 0 {
                    return Err(CollectiveError::InvalidShape(format!(
                        "ReduceScatter payload {} must be divisible by ranks * elem_bytes ({chunk_align})",
                        req.payload_bytes
                    )));
                }
                let shard_bytes = req.payload_bytes / group_ranks;
                for (i, s) in req.src_slices.iter().enumerate() {
                    if s.len() != req.payload_bytes {
                        return Err(CollectiveError::InvalidShape(format!(
                            "ReduceScatter rank {i} src len {} != expected {}",
                            s.len(),
                            req.payload_bytes
                        )));
                    }
                }
                for (i, d) in req.dst_slices.iter().enumerate() {
                    if d.len() != shard_bytes {
                        return Err(CollectiveError::InvalidShape(format!(
                            "ReduceScatter rank {i} dst len {} != shard {shard_bytes}",
                            d.len()
                        )));
                    }
                }
                if req.payload_bytes == 0 {
                    return Ok(());
                }
                let quantized_storage: Vec<Vec<u8>> = if req.precision
                    == CollectivePrecisionPolicy::LossyBf16
                    && req.dtype == CollectiveDType::F32
                {
                    req.src_slices
                        .iter()
                        .map(|s| round_f32_slice_via_bf16(s))
                        .collect()
                } else {
                    Vec::new()
                };
                let effective_srcs: Vec<&[u8]> = if quantized_storage.is_empty() {
                    req.src_slices.to_vec()
                } else {
                    quantized_storage.iter().map(Vec::as_slice).collect()
                };
                let mut reduced = vec![0u8; req.payload_bytes];
                match reduce_op {
                    ReduceOp::Sum => reduce_allreduce_sum_into(req.dtype, &effective_srcs, &mut reduced),
                    ReduceOp::Max | ReduceOp::Min => {
                        reduce_extrema_rank_order(req.dtype, reduce_op, &effective_srcs, &mut reduced);
                    }
                    ReduceOp::Argmax => {
                        return Err(CollectiveError::InvalidShape(
                            "ReduceScatter(Argmax) is unsupported on raw slice collectives".into(),
                        ));
                    }
                }
                for (r, dst) in req.dst_slices.iter_mut().enumerate() {
                    let start = r * shard_bytes;
                    let end = start + shard_bytes;
                    apply_reduce_write_mode(req.dtype, &reduced[start..end], dst, req.write_mode);
                }
                Ok(())
            }
        }
    }

    /// Wait on the host until every rank's compute stream has completed the
    /// work represented by `ticket` (used at step end or during error unwind
    /// to guarantee allocation leases are released only after last device use).
    pub fn wait_stream_collective(
        &mut self,
        ticket: StreamCollectiveTicket,
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Local if ticket.0.is_none() => Ok(()),
            Self::Cuda(group) => group.wait_stream_collective(ticket),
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

    /// Build the embedded collective ops for `rank` at `barrier_idx` with
    /// explicit [`ReduceWriteMode`] (`AddResidual` or `OverwriteDst`).
    pub fn barrier_all_reduce_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        partial_ptr: u64,
        dst_ptr: u64,
        mode: ReduceWriteMode,
    ) -> Result<Vec<DirectExternalOp>, CollectiveError> {
        match self {
            Self::Cuda(g) => {
                g.barrier_all_reduce_ops(rank, barrier_idx, elem_count, partial_ptr, dst_ptr, mode)
            }
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "whole-step graph collectives require CUDA HostStaged + BatchMemOp".into(),
            )),
        }
    }

    /// Build the embedded collective ops (`dst += sum_r partial_r`) for `rank`
    /// at `barrier_idx`.
    pub fn barrier_all_reduce_add_residual_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        partial_ptr: u64,
        residual_ptr: u64,
    ) -> Result<Vec<DirectExternalOp>, CollectiveError> {
        self.barrier_all_reduce_ops(
            rank,
            barrier_idx,
            elem_count,
            partial_ptr,
            residual_ptr,
            ReduceWriteMode::AddResidual,
        )
    }

    /// Build the embedded collective ops (`dst = sum_r partial_r`, pure
    /// overwrite without reading old `dst`) for `rank` at `barrier_idx`.
    pub fn barrier_all_reduce_store_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        partial_ptr: u64,
        dst_ptr: u64,
    ) -> Result<Vec<DirectExternalOp>, CollectiveError> {
        self.barrier_all_reduce_ops(
            rank,
            barrier_idx,
            elem_count,
            partial_ptr,
            dst_ptr,
            ReduceWriteMode::OverwriteDst,
        )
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
            Self::Cuda(g) => g.ranks() == 2 && !g.pipelined_prefill.is_quarantined(),
            Self::Local | Self::HostStagedCrossBackend(_) => false,
        }
    }

    /// Permanently quarantine pipelined-prefill staging so in-flight DMA or
    /// compute kernels can never touch reused or freed staging buffers.
    pub fn quarantine_pipelined_prefill(&mut self) {
        if let Self::Cuda(g) = self {
            g.pipelined_prefill.quarantine();
        }
    }

    /// Whether pipelined-prefill staging is permanently quarantined.
    pub fn is_pipelined_prefill_quarantined(&self) -> bool {
        match self {
            Self::Cuda(g) => g.pipelined_prefill.is_quarantined(),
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
    /// by waiting on `ev_htod_done` and running the local-HBM reduction kernel
    /// into `dst_ptrs[r]` with explicit [`ReduceWriteMode`].
    ///
    /// # Safety
    /// `partial_ptrs[r]`, `dst_ptrs[r]`, and `compute_streams[r]` must belong
    /// to rank `r`'s CUDA context.
    pub unsafe fn pipelined_all_reduce_finish_with_mode(
        &mut self,
        sub: usize,
        elem_count: usize,
        partial_ptrs: &[u64],
        dst_ptrs: &[u64],
        compute_streams: &[*mut c_void],
        mode: ReduceWriteMode,
    ) -> Result<(), CollectiveError> {
        match self {
            Self::Cuda(g) => unsafe {
                g.pipelined_all_reduce_finish_with_mode(
                    sub,
                    elem_count,
                    partial_ptrs,
                    dst_ptrs,
                    compute_streams,
                    mode,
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
        unsafe {
            self.pipelined_all_reduce_finish_with_mode(
                sub,
                elem_count,
                partial_ptrs,
                residual_ptrs,
                compute_streams,
                ReduceWriteMode::AddResidual,
            )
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

    /// True iff this group supports CUDA-graphed Copy-Engine pipelined prefill
    /// (`P == 2` CUDA with `BatchMemOp` support and not quarantined).
    pub fn supports_pipelined_prefill_whole_step(&self) -> bool {
        match self {
            Self::Cuda(g) => g.supports_pipelined_prefill_whole_step(),
            Self::Local | Self::HostStagedCrossBackend(_) => false,
        }
    }

    /// Recommended chunk count (`1..=PREFILL_PIPE_MAX_CHUNKS`) for a pipelined
    /// Copy-Engine `AllReduce` barrier with `wire_bytes` wire payload.
    /// When `two_microbatch` is `true` (`2×M/2`), uses
    /// `PREFILL_PIPE_TWO_MICROBATCH_CHUNKS` (`2`) so `DtoH`/`HtoD` still
    /// pipeline full-duplex while keeping graph node count low; otherwise caps
    /// `Unsplit` (`1×M`) at `PREFILL_PIPE_MAX_CHUNKS` (`4`) to halve
    /// `cuGraphAddMemcpyNode` launch overhead while keeping duplex pipelining.
    pub fn pipelined_prefill_chunk_count(wire_bytes: usize, two_microbatch: bool) -> usize {
        CudaCollectiveGroup::pipelined_prefill_chunk_count(wire_bytes, two_microbatch)
    }

    /// Prepare `start_gate`, `pipelined_dag_flags`, and ping-pong DMA staging
    /// (`host_stage`, `local_bf16`, `peer_vram`) for a CUDA-graphed Copy-Engine
    /// prefill step with `num_barriers` collective barriers.
    pub fn prepare_whole_step_pipelined(
        &mut self,
        num_barriers: usize,
        wire_bytes: usize,
        num_chunks: usize,
    ) -> Result<WholeStepGate, CollectiveError> {
        match self {
            Self::Cuda(g) => g.prepare_whole_step_pipelined(num_barriers, wire_bytes, num_chunks),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "CUDA-graphed pipelined prefill requires a P == 2 CUDA group".into(),
            )),
        }
    }

    /// Current `(generation, stride_bytes, flags_ptr, start_gate_ptr)` tuple
    /// for `rank`, invalidating cached `CompiledWholePrefill` graphs whenever
    /// staging or flag allocations grow or move.
    pub fn pipelined_prefill_whole_step_addrs(&self, rank: usize) -> Option<(u64, u64, u64, u64)> {
        match self {
            Self::Cuda(g) => g.pipelined_prefill_whole_step_addrs(rank),
            Self::Local | Self::HostStagedCrossBackend(_) => None,
        }
    }

    /// Build the structured Copy-Engine TX/RX + compute reduction DAG
    /// operations for one pipelined prefill barrier `barrier_idx` on `rank`.
    #[allow(clippy::too_many_arguments)]
    pub fn pipelined_all_reduce_dag_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        sub: usize,
        prev_barrier_on_sub: Option<usize>,
        elem_count: usize,
        partial_ptr: u64,
        dst_ptr: u64,
        num_chunks: usize,
        mode: ReduceWriteMode,
    ) -> Result<PipelinedAllReduceDagOps, CollectiveError> {
        match self {
            Self::Cuda(g) => g.pipelined_all_reduce_dag_ops(
                rank,
                barrier_idx,
                sub,
                prev_barrier_on_sub,
                elem_count,
                partial_ptr,
                dst_ptr,
                num_chunks,
                mode,
            ),
            Self::Local | Self::HostStagedCrossBackend(_) => Err(CollectiveError::Backend(
                "CUDA-graphed pipelined prefill requires a P == 2 CUDA group".into(),
            )),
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
    #[cfg(any(test, feature = "fixtures"))]
    pub fn inject_fail_next_control_upload(&mut self, rank: usize, write_idx: usize) {
        if let Self::Cuda(g) = self {
            g.whole_step.inject_fail_control_upload = Some((rank, write_idx));
        }
    }

    /// Inject a stream drain failure on the next `drain_issued_control_uploads`
    /// call (for testing permanent quarantine on control-upload drain failure).
    #[cfg(any(test, feature = "fixtures"))]
    pub fn inject_fail_next_control_drain(&mut self) {
        if let Self::Cuda(g) = self {
            g.whole_step.inject_fail_control_drain = true;
        }
    }

    /// Number of per-rank control upload streams explicitly synchronized by
    /// `drain_issued_control_uploads`.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn drained_control_upload_count(&self) -> u64 {
        match self {
            Self::Cuda(g) => g.whole_step.drained_control_upload_count,
            Self::Local | Self::HostStagedCrossBackend(_) => 0,
        }
    }
}

/// Build a complete pair privately. If the second allocation fails, the
/// first guard drops before the caller can publish either slot.
fn opening_slots<T, E>(
    mut allocate: impl FnMut() -> Result<T, E>,
) -> Result<[Option<T>; PING_PONG_SUBSLOTS], E> {
    Ok([Some(allocate()?), Some(allocate()?)])
}

/// Lazily allocated high-bandwidth staging for `payload > 128 KB` prefill.
struct PrefillStaging {
    capacity_bytes: usize,
    /// Per-rank NUMA-local portable pinned host staging (`capacity_bytes` per
    /// rank, allocated on `contexts[r]` so each rank's `DtoH` writes to its
    /// local NUMA node instead of crossing UPI to rank 0).
    host_stage: Vec<PortableMapped>,
    /// Per-rank device receive buffers for peers (`[rank][peer_idx]`).
    dev_recv: Vec<Vec<PeerDeviceBuffer>>,
    /// Per-rank DtoH / peer-ready events.
    ready_events: Vec<PeerEvent>,
    /// Per-(reader, owner) completion events recorded after `reader` finishes
    /// its outbound `cuMemcpyPeerAsync(..., src: owner_buf)` so `owner` waits
    /// before overwriting `owner_buf` in place (WAR hazard protection).
    p2p_read_done_events: Vec<Vec<PeerEvent>>,
    /// Per-rank immutable peer pointer table in portable mapped memory
    /// (`P * (P - 1) * 8` bytes, holding ONLY the `P - 1` peer `dev_recv`
    /// pointers; local `src_ptrs[rank]` is passed directly via `p_local_src`).
    _ptr_tables: PortableMapped,
    /// Device pointers of `ptr_tables` per rank.
    ptr_table_dev_ptrs: Vec<u64>,
    /// Last prefill flight that used these shared buffers (must drain before reuse).
    active_flight: Option<CommittedFlight>,
}

/// Populate the `ranks - 1` immutable peer device pointers for `rank` into
/// `dst_slice` (in ascending rank order, skipping `peer == rank`).
fn write_peer_table_row(
    dst_slice: &mut [u64],
    rank: usize,
    ranks: usize,
    mut peer_addr: impl FnMut(usize) -> u64,
) -> Result<(), CollectiveError> {
    if rank >= ranks {
        return Err(CollectiveError::RankCountMismatch {
            expected: ranks,
            actual: rank,
        });
    }
    let expected = ranks.saturating_sub(1);
    if dst_slice.len() != expected {
        return Err(CollectiveError::InvalidShape(format!(
            "peer pointer table row length {} != expected {} for {ranks} ranks",
            dst_slice.len(),
            expected
        )));
    }
    let mut slot = 0usize;
    for peer in 0..ranks {
        if peer == rank {
            continue;
        }
        dst_slice[slot] = peer_addr(peer);
        slot += 1;
    }
    Ok(())
}

/// Map a distinct peer rank (`peer != rank`) into its compact `0..(P - 1)` slot.
#[inline]
fn peer_slot(rank: usize, peer: usize) -> usize {
    debug_assert_ne!(rank, peer, "peer_slot requires distinct rank and peer");
    if peer < rank {
        peer
    } else {
        peer - 1
    }
}

impl PrefillStaging {
    fn allocate(
        contexts: &[PeerContext],
        bytes: usize,
        allocate_host_stage: bool,
    ) -> Result<Self, CollectiveError> {
        let ranks = contexts.len();
        if ranks < 2 {
            return Err(CollectiveError::InvalidShape(format!(
                "PrefillStaging requires at least 2 ranks, got {ranks}"
            )));
        }
        let peer_count = ranks - 1;
        let min_bytes = bytes.max(DEFAULT_LOW_LATENCY_THRESHOLD_BYTES * 2);
        let cap = checked_align_up(min_bytes, 4096).ok_or_else(|| {
            CollectiveError::InvalidShape(format!(
                "PrefillStaging capacity {min_bytes} overflows 4096-byte alignment"
            ))
        })?;
        let mut host_stage = Vec::with_capacity(if allocate_host_stage { ranks } else { 0 });
        let mut dev_recv = Vec::with_capacity(ranks);
        let mut ready_events = Vec::with_capacity(ranks);
        let mut p2p_read_done_events = Vec::with_capacity(ranks);
        for ctx in contexts {
            if allocate_host_stage {
                host_stage.push(ctx.alloc_portable_mapped(cap)?);
            }
            let mut per_peer = Vec::with_capacity(peer_count);
            let mut per_owner_read_done = Vec::with_capacity(peer_count);
            for _ in 0..peer_count {
                per_peer.push(ctx.alloc_device(cap)?);
                per_owner_read_done.push(ctx.create_stream_event()?);
            }
            dev_recv.push(per_peer);
            ready_events.push(ctx.create_stream_event()?);
            p2p_read_done_events.push(per_owner_read_done);
        }
        let table_entries = ranks.checked_mul(peer_count).ok_or_else(|| {
            CollectiveError::InvalidShape(format!(
                "PrefillStaging peer table entries overflow for {ranks} ranks"
            ))
        })?;
        let table_bytes = table_entries.checked_mul(8).ok_or_else(|| {
            CollectiveError::InvalidShape(format!(
                "PrefillStaging peer table bytes overflow for {ranks} ranks"
            ))
        })?;
        let ptr_tables = contexts[0].alloc_portable_mapped(table_bytes)?;
        let mut ptr_table_dev_ptrs = Vec::with_capacity(ranks);
        for ctx in contexts {
            ptr_table_dev_ptrs.push(ptr_tables.device_pointer_for(ctx)?);
        }
        // Populate the immutable P - 1 peer staging pointers ONCE at allocation
        // time; CPU never mutates `ptr_tables` on launch.
        let table_slice = unsafe {
            std::slice::from_raw_parts_mut(
                ptr_tables.host_ptr().cast::<u64>(),
                table_entries,
            )
        };
        for (rank, row) in table_slice.chunks_exact_mut(peer_count).enumerate() {
            write_peer_table_row(row, rank, ranks, |peer| {
                dev_recv[rank][peer_slot(rank, peer)].device_ptr()
            })?;
        }
        Ok(Self {
            capacity_bytes: cap,
            host_stage,
            dev_recv,
            ready_events,
            p2p_read_done_events,
            _ptr_tables: ptr_tables,
            ptr_table_dev_ptrs,
            active_flight: None,
        })
    }

    #[inline]
    fn peer_recv_ptr(&self, rank: usize, peer: usize) -> u64 {
        self.dev_recv[rank][peer_slot(rank, peer)].device_ptr()
    }

    #[inline]
    fn p2p_read_done_event(&self, reader: usize, owner: usize) -> &PeerEvent {
        &self.p2p_read_done_events[reader][peer_slot(reader, owner)]
    }

    /// Device pointer to `rank`'s immutable `P - 1` peer staging table.
    #[inline]
    fn ptr_table_dev_ptr(&self, rank: usize, ranks: usize) -> u64 {
        let peer_count = ranks - 1;
        self.ptr_table_dev_ptrs[rank] + (rank * peer_count * 8) as u64
    }

    /// Pointer to rank `src_rank`'s TX staging buffer.
    #[inline]
    fn host_slice_ptr(&self, src_rank: usize) -> Result<*mut u8, CollectiveError> {
        self.host_stage
            .get(src_rank)
            .map(PortableMapped::host_ptr)
            .ok_or(CollectiveError::RankCountMismatch {
                expected: self.host_stage.len(),
                actual: src_rank,
            })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PrefillEventId {
    Ready(usize),
    P2pReadDone { reader: usize, owner: usize },
}

trait PrefillExchangeDriver {
    fn record_event(&mut self, rank: usize, event: PrefillEventId) -> Result<(), CollectiveError>;
    fn wait_event(&mut self, rank: usize, event: PrefillEventId) -> Result<(), CollectiveError>;
    fn copy_peer(
        &mut self,
        reader: usize,
        owner: usize,
        payload_bytes: usize,
    ) -> Result<(), CollectiveError>;
    fn copy_dtoh(&mut self, rank: usize, payload_bytes: usize) -> Result<(), CollectiveError>;
    fn copy_htod(
        &mut self,
        rank: usize,
        peer: usize,
        payload_bytes: usize,
    ) -> Result<(), CollectiveError>;
}

/// Reduction launch & peer staging lookup abstraction over [`PrefillExchangeDriver`].
trait PrefillReduceDriver: PrefillExchangeDriver {
    fn peer_recv_ptr(&self, rank: usize, peer: usize) -> u64;
    fn peer_table_ptr(&self, rank: usize) -> u64;
    fn launch_reduce_2(
        &mut self,
        rank: usize,
        dtype: CollectiveDType,
        addrs: [u64; 3],
        count_u32: u32,
        mode: ReduceWriteMode,
    ) -> Result<(), CollectiveError>;
    fn launch_reduce_n(
        &mut self,
        rank: usize,
        dtype: CollectiveDType,
        launch: ReduceNLaunch,
        mode: ReduceWriteMode,
    ) -> Result<(), CollectiveError>;
}

/// Async stream-ordered prefill collective driver including per-subslot GPU
/// completion event waits/records (zero host sync per launch).
trait StreamPrefillDriver: PrefillReduceDriver {
    fn wait_sub_done(&mut self, rank: usize, peer: usize, sub: usize) -> Result<(), CollectiveError>;
    fn record_sub_done(&mut self, rank: usize, sub: usize) -> Result<(), CollectiveError>;
}

/// Dispatch the deterministic FP32 rank-order `0..P-1` prefill reduction across
/// all ranks through `driver`, passing each rank's own `src_ptrs[rank]` as an
/// immutable per-launch kernel parameter (`local_src`) alongside the immutable
/// `P - 1` peer staging table.
fn launch_prefill_reduce_with_driver<D: PrefillReduceDriver>(
    driver: &mut D,
    ranks: usize,
    dtype: CollectiveDType,
    count_u32: u32,
    src_ptrs: &[u64],
    dst_ptrs: &[u64],
    mode: ReduceWriteMode,
) -> Result<(), CollectiveError> {
    for (rank, &dst_ptr) in dst_ptrs.iter().enumerate() {
        if ranks == 2 {
            let s0 = if rank == 0 {
                src_ptrs[0]
            } else {
                driver.peer_recv_ptr(1, 0)
            };
            let s1 = if rank == 1 {
                src_ptrs[1]
            } else {
                driver.peer_recv_ptr(0, 1)
            };
            driver.launch_reduce_2(rank, dtype, [dst_ptr, s0, s1], count_u32, mode)?;
        } else {
            let table = driver.peer_table_ptr(rank);
            driver.launch_reduce_n(
                rank,
                dtype,
                ReduceNLaunch {
                    dst: dst_ptr,
                    local_src: src_ptrs[rank],
                    table,
                    local_rank: rank as u32,
                    ranks: ranks as u32,
                    count: count_u32,
                },
                mode,
            )?;
        }
    }
    Ok(())
}

fn wait_for_stream_readers(
    ranks: usize,
    mut wait: impl FnMut(usize, usize) -> Result<(), CollectiveError>,
) -> Result<(), CollectiveError> {
    for rank in 0..ranks {
        for peer in 0..ranks {
            wait(rank, peer)?;
        }
    }
    Ok(())
}

/// Execute one zero-host-sync async high-bandwidth prefill AllReduce enqueue on
/// ping-pong sub-slot `sub` through `driver`.
#[allow(clippy::too_many_arguments)]
fn execute_stream_prefill_collective<D: StreamPrefillDriver>(
    driver: &mut D,
    ranks: usize,
    sub: usize,
    reusing_sub: bool,
    is_p2p: bool,
    dtype: CollectiveDType,
    count_u32: u32,
    payload_bytes: usize,
    partial_ptrs: &[u64],
    dst_ptrs: &[u64],
    mode: ReduceWriteMode,
) -> Result<(), CollectiveError> {
    if reusing_sub {
        wait_for_stream_readers(ranks, |rank, peer| driver.wait_sub_done(rank, peer, sub))?;
    }
    execute_prefill_exchange(driver, ranks, is_p2p, payload_bytes)?;
    launch_prefill_reduce_with_driver(
        driver,
        ranks,
        dtype,
        count_u32,
        partial_ptrs,
        dst_ptrs,
        mode,
    )?;
    for rank in 0..ranks {
        driver.record_sub_done(rank, sub)?;
    }
    Ok(())
}

/// Execute the cross-rank prefill staging exchange (`DirectP2p` peer reads or
/// `HostStaged` DtoH/HtoD) through one single owner.
///
/// In `DirectP2p`, every reader records `P2pReadDone { reader, owner }` after
/// its `cuMemcpyPeerAsync(..., src: src_ptrs[owner])`, and every `owner` waits
/// on all `reader != owner` completion events before returning so in-place
/// reduction (or subsequent buffer reuse on `owner`'s stream) can never
/// overwrite `src_ptrs[owner]` while a slower peer is still reading it.
fn execute_prefill_exchange<D: PrefillExchangeDriver>(
    driver: &mut D,
    ranks: usize,
    is_p2p: bool,
    payload_bytes: usize,
) -> Result<(), CollectiveError> {
    if is_p2p {
        for rank in 0..ranks {
            driver.record_event(rank, PrefillEventId::Ready(rank))?;
        }
        for reader in 0..ranks {
            for owner in 0..ranks {
                if owner == reader {
                    continue;
                }
                driver.wait_event(reader, PrefillEventId::Ready(owner))?;
                driver.copy_peer(reader, owner, payload_bytes)?;
                driver.record_event(reader, PrefillEventId::P2pReadDone { reader, owner })?;
            }
        }
        for owner in 0..ranks {
            for reader in 0..ranks {
                if reader == owner {
                    continue;
                }
                driver.wait_event(owner, PrefillEventId::P2pReadDone { reader, owner })?;
            }
        }
    } else {
        // HostStaged async DMA: DtoH -> EventRecord -> StreamWaitEvent -> HtoD.
        for rank in 0..ranks {
            driver.copy_dtoh(rank, payload_bytes)?;
            driver.record_event(rank, PrefillEventId::Ready(rank))?;
        }
        for rank in 0..ranks {
            for peer in 0..ranks {
                if peer == rank {
                    continue;
                }
                driver.wait_event(rank, PrefillEventId::Ready(peer))?;
                driver.copy_htod(rank, peer, payload_bytes)?;
            }
        }
    }
    Ok(())
}

struct CudaPrefillExchangeDriver<'a> {
    contexts: &'a [PeerContext],
    kernels: &'a [CollectiveKernels],
    prefill: &'a PrefillStaging,
    src_ptrs: &'a [u64],
    streams: &'a [PeerStreamRef],
    stream_prefill_done: Option<&'a [[PeerEvent; PING_PONG_SUBSLOTS]]>,
}

impl CudaPrefillExchangeDriver<'_> {
    fn event_ref(&self, event: PrefillEventId) -> &PeerEvent {
        match event {
            PrefillEventId::Ready(rank) => &self.prefill.ready_events[rank],
            PrefillEventId::P2pReadDone { reader, owner } => {
                self.prefill.p2p_read_done_event(reader, owner)
            }
        }
    }
}

impl PrefillExchangeDriver for CudaPrefillExchangeDriver<'_> {
    fn record_event(&mut self, rank: usize, event: PrefillEventId) -> Result<(), CollectiveError> {
        self.contexts[rank].event_record(self.event_ref(event), self.streams[rank])?;
        Ok(())
    }

    fn wait_event(&mut self, rank: usize, event: PrefillEventId) -> Result<(), CollectiveError> {
        self.contexts[rank].stream_wait_event(self.streams[rank], self.event_ref(event))?;
        Ok(())
    }

    fn copy_peer(
        &mut self,
        reader: usize,
        owner: usize,
        payload_bytes: usize,
    ) -> Result<(), CollectiveError> {
        self.contexts[reader].memcpy_peer_async(
            self.prefill.peer_recv_ptr(reader, owner),
            &self.contexts[reader],
            self.src_ptrs[owner],
            &self.contexts[owner],
            payload_bytes,
            self.streams[reader],
        )?;
        Ok(())
    }

    fn copy_dtoh(&mut self, rank: usize, payload_bytes: usize) -> Result<(), CollectiveError> {
        let dst_host = self.prefill.host_slice_ptr(rank)?;
        unsafe {
            self.contexts[rank].memcpy_dtoh_async(
                dst_host,
                self.src_ptrs[rank],
                payload_bytes,
                self.streams[rank],
            )?;
        }
        Ok(())
    }

    fn copy_htod(
        &mut self,
        rank: usize,
        peer: usize,
        payload_bytes: usize,
    ) -> Result<(), CollectiveError> {
        let src_host = self.prefill.host_slice_ptr(peer)?;
        unsafe {
            self.contexts[rank].memcpy_htod_async(
                self.prefill.peer_recv_ptr(rank, peer),
                src_host,
                payload_bytes,
                self.streams[rank],
            )?;
        }
        Ok(())
    }
}

impl PrefillReduceDriver for CudaPrefillExchangeDriver<'_> {
    fn peer_recv_ptr(&self, rank: usize, peer: usize) -> u64 {
        self.prefill.peer_recv_ptr(rank, peer)
    }

    fn peer_table_ptr(&self, rank: usize) -> u64 {
        self.prefill.ptr_table_dev_ptr(rank, self.contexts.len())
    }

    fn launch_reduce_2(
        &mut self,
        rank: usize,
        dtype: CollectiveDType,
        addrs: [u64; 3],
        count_u32: u32,
        mode: ReduceWriteMode,
    ) -> Result<(), CollectiveError> {
        let ctx_guard = self.contexts[rank].enter()?;
        unsafe {
            CudaCollectiveGroup::launch_reduce_2_on_stream(
                &ctx_guard,
                &self.kernels[rank],
                dtype,
                addrs[0],
                addrs[1],
                addrs[2],
                count_u32,
                mode,
                self.streams[rank],
            )
        }
    }

    fn launch_reduce_n(
        &mut self,
        rank: usize,
        dtype: CollectiveDType,
        launch: ReduceNLaunch,
        mode: ReduceWriteMode,
    ) -> Result<(), CollectiveError> {
        let ctx_guard = self.contexts[rank].enter()?;
        unsafe {
            CudaCollectiveGroup::launch_reduce_n_on_stream(
                &ctx_guard,
                &self.kernels[rank],
                dtype,
                launch,
                mode,
                self.streams[rank],
            )
        }
    }
}

impl StreamPrefillDriver for CudaPrefillExchangeDriver<'_> {
    fn wait_sub_done(&mut self, rank: usize, peer: usize, sub: usize) -> Result<(), CollectiveError> {
        let done = self
            .stream_prefill_done
            .expect("stream_prefill_done events provided for stream prefill");
        self.contexts[rank].stream_wait_event(self.streams[rank], &done[peer][sub])?;
        Ok(())
    }

    fn record_sub_done(&mut self, rank: usize, sub: usize) -> Result<(), CollectiveError> {
        let done = self
            .stream_prefill_done
            .expect("stream_prefill_done events provided for stream prefill");
        self.contexts[rank].event_record(&done[rank][sub], self.streams[rank])?;
        Ok(())
    }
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
    slots: [StreamSlot; PING_PONG_SUBSLOTS],
}

#[derive(Clone, Copy)]
enum StreamSlot {
    Idle,
    Issued(u64),
    Quarantined,
}

impl StreamSubSlotController {
    const fn new() -> Self {
        Self {
            next_sub: 0,
            slots: [StreamSlot::Idle; PING_PONG_SUBSLOTS],
        }
    }

    const fn next_sub(&self) -> usize {
        self.next_sub
    }

    const fn is_quarantined(&self, sub: usize) -> bool {
        sub < PING_PONG_SUBSLOTS && matches!(self.slots[sub], StreamSlot::Quarantined)
    }

    fn pending(&self, sub: usize) -> bool {
        matches!(self.slots[sub], StreamSlot::Issued(_))
    }

    fn has_any_quarantined(&self) -> bool {
        self.slots.iter().any(|s| matches!(s, StreamSlot::Quarantined))
    }

    fn check_usable(&self, sub: usize) -> Result<(), CollectiveError> {
        if self.is_quarantined(sub) {
            return Err(CollectiveError::SlotQuarantined { slot: sub });
        }
        Ok(())
    }

    fn quarantine(&mut self, sub: usize) {
        self.slots[sub] = StreamSlot::Quarantined;
    }

    fn issued(&mut self, group_id: u64, epoch: u64, exchange: CudaExchange) -> StreamCollectiveTicket {
        let sub = self.next_sub;
        self.slots[sub] = StreamSlot::Issued(epoch);
        self.next_sub = 1 - sub;
        StreamCollectiveTicket(Some(StreamIssue {
            group_id,
            epoch,
            sub,
            exchange,
        }))
    }

    fn wait(
        &mut self,
        group_id: u64,
        ticket: StreamCollectiveTicket,
        synchronize: impl FnOnce(usize, CudaExchange) -> Result<(), CollectiveError>,
    ) -> Result<(), CollectiveError> {
        let Some(issue) = ticket.0 else {
            return Err(CollectiveError::GraphMismatch);
        };
        let sub = issue.sub;
        if group_id != issue.group_id
            || !matches!(self.slots[sub], StreamSlot::Issued(epoch) if epoch == issue.epoch)
        {
            return Err(CollectiveError::InvalidFlight);
        }
        let exchange = issue.exchange;
        self.retire(sub, |sub| synchronize(sub, exchange))
    }

    fn retire(
        &mut self,
        sub: usize,
        synchronize: impl FnOnce(usize) -> Result<(), CollectiveError>,
    ) -> Result<(), CollectiveError> {
        self.check_usable(sub)?;
        if self.pending(sub) {
            // A lost ticket or uncertain wait never frees live backing.
            self.quarantine(sub);
            synchronize(sub)?;
            self.slots[sub] = StreamSlot::Idle;
        }
        Ok(())
    }

    /// Record the outcome of an enqueue attempt on `sub`. On `Ok`, advances
    /// the ping-pong sub-slot. On `Err(enqueue_err)`, drains every rank
    /// `0..ranks` via `drain_rank` without discarding drain errors; if any
    /// rank fails to drain, permanently quarantines `sub` and returns
    /// [`CollectiveError::PartialEnqueueDrainFailed`].
    fn finish_or_drain<FDrain, EDrain>(
        &mut self,
        group_id: u64,
        sub: usize,
        ranks: usize,
        exchange: CudaExchange,
        outcome: Result<u64, CollectiveError>,
        mut drain_rank: FDrain,
    ) -> Result<StreamCollectiveTicket, CollectiveError>
    where
        FDrain: FnMut(usize) -> Result<(), EDrain>,
        EDrain: std::fmt::Display,
    {
        match outcome {
            Ok(epoch) => {
                debug_assert_eq!(sub, self.next_sub);
                Ok(self.issued(group_id, epoch, exchange))
            }
            Err(enqueue_err) => {
                // Drain every rank's stream on partial enqueue failure so caller
                // leases are not dropped while a GPU may still read them. Never
                // discard drain errors; drain all ranks before reporting failure.
                let mut failures = Vec::new();
                for rank in 0..ranks {
                    if let Err(drain_err) = drain_rank(rank) {
                        failures.push(format!("rank {rank}: {drain_err}"));
                    }
                }
                if !failures.is_empty() {
                    let drain_error = failures.join(", ");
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
    group_id: u64,
    poisoned: bool,
    contexts: Vec<PeerContext>,
    issue_order: seismic_cuda::peer::CollectiveIssueOrder,
    streams: Vec<PeerStream>,
    kernels: Vec<CollectiveKernels>,
    transport: CollectiveTransport,
    batch_mem_op_supported: bool,
    /// Cross-stream synchronization mode selected for CUDA Graph capture
    /// (`build_low_latency_graph`, `supports_whole_step_graph`).
    graph_sync_mode: HostSyncMode,
    /// Cross-stream synchronization mode executed by non-graphed staged
    /// collectives (`enqueue_staged_sum`), distinct from graph capability.
    stream_sync_mode: HostSyncMode,
    wire_precision: CollectiveWirePrecision,
    ring: CollectiveRing,
    slot_stride_bytes: usize,
    max_low_latency_bytes: usize,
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
    /// Portable mapped immutable peer pointer tables for `P > 2` decode
    /// reductions (retained on Drop if any stream sub-slot is quarantined):
    /// `[rank][slot][sub][peer_slot]` -> 8 bytes each (`ranks - 1` peer staging
    /// pointers per `(rank, slot, sub)`).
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
    // Full issue identity. Only the low word goes to device barriers.
    stream_epoch: u64,
    /// Ping-pong sub-slot & permanent quarantine tracker for stream collectives.
    stream_slots: StreamSubSlotController,
    /// Two-way ping-pong prefill staging for zero-host-sync multi-layer
    /// `all_reduce_add_residual_on_streams` when `payload > 128 KB`.
    stream_prefill: [Option<PrefillStaging>; PING_PONG_SUBSLOTS],
    stream_prefill_done: Vec<[PeerEvent; PING_PONG_SUBSLOTS]>,
    /// Portable mapped 64B-aligned `(max_val: f32, local_idx: u32)` per-rank
    /// staging for zero-DtoH device-side greedy readout.
    argmax_stage: Option<PortableMapped>,
    argmax_stage_dev_ptrs: Vec<u64>,
    argmax_done_events: Vec<PeerEvent>,
    /// Per-rank flag tracking whether `enqueue_argmax_f32_on_streams` launched
    /// an argmax kernel whose `argmax_done_events[rank]` has not yet been
    /// synchronized by `wait_argmax_f32`.
    argmax_pending: Vec<std::sync::atomic::AtomicBool>,
    /// Whole-step `DirectGraph` embedded collective state and abortable start gate.
    whole_step: WholeStepState,
    /// Monotonic generation bumped whenever `pipelined_prefill` buffers
    /// (`host_stage`, `local_bf16`, `peer_vram`), `pipelined_dag_flags`, or
    /// `start_gate` are allocated or grown.
    pipelined_prefill_generation: u64,
    /// Preallocated pinned `PortableMapped` flag slab for CUDA-graphed
    /// Copy-Engine pipelined prefill (`num_barriers * (PREFILL_PIPE_CHUNKS + 1) * ranks`
    /// `64B`-aligned u32 words: `C` TX chunk flags + `1` `rx_done` flag per `(b, r)`).
    pipelined_dag_flags: Option<PipelinedDagFlags>,
    /// Exclusive lifecycle + staging owner for 2-microbatch pipelined prefill
    /// (`Idle | Stream(...) | WholeStep(...) | Quarantined`).
    pipelined_prefill: PipelinedPrefillLifecycle<PipelinedPrefillState>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PipelinedStreamState {
    sub_in_use: [bool; PING_PONG_SUBSLOTS],
    sub_phase: [PipelinedSubPhase; PING_PONG_SUBSLOTS],
    active_compute_streams: [usize; 2],
}

/// Exclusive mode for pipelined prefill staging: stream-mode microbatches and
/// whole-step CUDA-graphed prefill cannot coexist by construction.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
enum PipelinedPrefillMode {
    #[default]
    Idle,
    Stream(PipelinedStreamState),
    WholeStep(PipelinedFlightFlags),
    Quarantined {
        prior_stream: Option<PipelinedStreamState>,
    },
}

/// Pure-Rust exclusive lifecycle & staging owner for 2-microbatch pipelined
/// prefill (`Idle | Stream | WholeStep | Quarantined`).
#[derive(Debug, Clone)]
struct PipelinedPrefillLifecycle<S = ()> {
    mode: PipelinedPrefillMode,
    staging: Option<S>,
}

impl<S> Default for PipelinedPrefillLifecycle<S> {
    fn default() -> Self {
        Self {
            mode: PipelinedPrefillMode::Idle,
            staging: None,
        }
    }
}

impl<S> PipelinedPrefillLifecycle<S> {
    fn is_idle(&self) -> bool {
        matches!(self.mode, PipelinedPrefillMode::Idle)
    }

    fn is_quarantined(&self) -> bool {
        matches!(self.mode, PipelinedPrefillMode::Quarantined { .. })
    }

    fn has_active_sub(&self) -> bool {
        match self.mode {
            PipelinedPrefillMode::Stream(s)
            | PipelinedPrefillMode::Quarantined {
                prior_stream: Some(s),
            } => s.sub_in_use.iter().any(|&in_use| in_use),
            _ => false,
        }
    }

    fn active_whole_step(&self) -> Option<PipelinedFlightFlags> {
        match self.mode {
            PipelinedPrefillMode::WholeStep(flags) => Some(flags),
            _ => None,
        }
    }

    fn staging(&self) -> Option<&S> {
        self.staging.as_ref()
    }

    fn staging_mut(&mut self) -> Option<&mut S> {
        self.staging.as_mut()
    }

    fn retain_staging_if(&mut self, retain: bool) {
        retain_staging_if(retain, &mut self.staging);
    }

    #[cfg(test)]
    fn sub_in_use(&self) -> [bool; PING_PONG_SUBSLOTS] {
        match self.mode {
            PipelinedPrefillMode::Stream(s)
            | PipelinedPrefillMode::Quarantined {
                prior_stream: Some(s),
            } => s.sub_in_use,
            _ => [false; PING_PONG_SUBSLOTS],
        }
    }

    fn owned_compute_streams(&self) -> Option<[usize; 2]> {
        match self.mode {
            PipelinedPrefillMode::Stream(s)
            | PipelinedPrefillMode::Quarantined {
                prior_stream: Some(s),
            } => Some(s.active_compute_streams),
            _ => None,
        }
    }

    fn quarantine(&mut self) {
        let prior_stream = match self.mode {
            PipelinedPrefillMode::Stream(s) => Some(s),
            PipelinedPrefillMode::Quarantined { prior_stream } => prior_stream,
            PipelinedPrefillMode::Idle | PipelinedPrefillMode::WholeStep(_) => None,
        };
        self.mode = PipelinedPrefillMode::Quarantined { prior_stream };
    }

    fn begin_whole_step(&mut self, flags: PipelinedFlightFlags) -> Result<(), CollectiveError> {
        match self.mode {
            PipelinedPrefillMode::Idle => {
                self.mode = PipelinedPrefillMode::WholeStep(flags);
                Ok(())
            }
            PipelinedPrefillMode::Stream(_) => Err(CollectiveError::Backend(
                "cannot prepare pipelined whole-step prefill while stream sub-slots are in use"
                    .into(),
            )),
            PipelinedPrefillMode::WholeStep(_) => Err(CollectiveError::InvalidFlight),
            PipelinedPrefillMode::Quarantined { .. } => {
                Err(CollectiveError::SlotQuarantined { slot: 0 })
            }
        }
    }

    fn cancel_whole_step(&mut self) {
        if matches!(self.mode, PipelinedPrefillMode::WholeStep(_)) {
            self.mode = PipelinedPrefillMode::Idle;
        }
    }

    /// Finish an active whole-step pipelined flight, returning `true` if a
    /// whole-step pipelined flight was active.
    fn finish_whole_step(&mut self, clean: bool) -> bool {
        if matches!(self.mode, PipelinedPrefillMode::WholeStep(_)) {
            self.mode = if clean {
                PipelinedPrefillMode::Idle
            } else {
                PipelinedPrefillMode::Quarantined { prior_stream: None }
            };
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    fn check_grow<F>(&mut self, need_grow: bool, sync_streams: F) -> Result<bool, CollectiveError>
    where
        F: FnOnce() -> Result<(), CollectiveError>,
    {
        self.check_grow_staging(need_grow, |_| sync_streams())
    }

    fn check_grow_staging<F>(
        &mut self,
        need_grow: bool,
        sync_existing: F,
    ) -> Result<bool, CollectiveError>
    where
        F: FnOnce(Option<&S>) -> Result<(), CollectiveError>,
    {
        match self.mode {
            PipelinedPrefillMode::Quarantined { .. } => {
                return Err(CollectiveError::SlotQuarantined { slot: 0 });
            }
            PipelinedPrefillMode::WholeStep(_) => {
                return Err(CollectiveError::Backend(
                    "cannot grow or use stream pipelined prefill while whole-step pipelined prefill is active".into(),
                ));
            }
            PipelinedPrefillMode::Stream(_) => {
                if !need_grow {
                    return Ok(false);
                }
                return Err(CollectiveError::Backend(
                    "cannot grow pipelined prefill staging while sub-slots are in use".into(),
                ));
            }
            PipelinedPrefillMode::Idle => {}
        }
        if !need_grow {
            return Ok(false);
        }
        if let Err(e) = sync_existing(self.staging.as_ref()) {
            self.quarantine();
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
        if sub >= PING_PONG_SUBSLOTS {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill sub-slot {sub} out of range"
            )));
        }
        let mut s = match self.mode {
            PipelinedPrefillMode::Quarantined { .. } => {
                return Err(CollectiveError::SlotQuarantined { slot: sub });
            }
            PipelinedPrefillMode::WholeStep(_) => {
                return Err(CollectiveError::Backend(
                    "cannot start stream pipelined prefill while whole-step pipelined prefill is active".into(),
                ));
            }
            PipelinedPrefillMode::Idle => PipelinedStreamState {
                sub_in_use: [false; PING_PONG_SUBSLOTS],
                sub_phase: [PipelinedSubPhase::Idle; PING_PONG_SUBSLOTS],
                active_compute_streams: compute_streams,
            },
            PipelinedPrefillMode::Stream(existing) => {
                if existing.active_compute_streams != compute_streams {
                    return Err(CollectiveError::Backend(
                        "pipelined prefill compute stream identities changed mid-step".into(),
                    ));
                }
                existing
            }
        };
        match s.sub_phase[sub] {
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
        let reusing = s.sub_in_use[sub];
        s.sub_in_use[sub] = true;
        s.sub_phase[sub] = PipelinedSubPhase::DrainOnly;
        self.mode = PipelinedPrefillMode::Stream(s);
        Ok(reusing)
    }

    /// Publish `Started { elem_count, wire_precision }` ONLY after both ranks
    /// have recorded their start events.
    fn commit_start(
        &mut self,
        sub: usize,
        elem_count: usize,
        wire_precision: CollectiveWirePrecision,
    ) -> Result<(), CollectiveError> {
        if sub >= PING_PONG_SUBSLOTS {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill sub-slot {sub} out of range"
            )));
        }
        let PipelinedPrefillMode::Stream(s) = &mut self.mode else {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill commit_start on sub-slot {sub} requires Stream mode"
            )));
        };
        if s.sub_phase[sub] != PipelinedSubPhase::DrainOnly {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill commit_start on sub-slot {sub} requires DrainOnly phase, got {:?}",
                s.sub_phase[sub]
            )));
        }
        s.sub_phase[sub] = PipelinedSubPhase::Started {
            elem_count,
            wire_precision,
        };
        Ok(())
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
        if sub >= PING_PONG_SUBSLOTS {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill sub-slot {sub} out of range"
            )));
        }
        let s = match &mut self.mode {
            PipelinedPrefillMode::Quarantined { .. } => {
                return Err(CollectiveError::SlotQuarantined { slot: sub });
            }
            PipelinedPrefillMode::WholeStep(_) => {
                return Err(CollectiveError::Backend(
                    "cannot finish stream pipelined prefill while whole-step pipelined prefill is active".into(),
                ));
            }
            PipelinedPrefillMode::Idle => {
                return Err(CollectiveError::Backend(format!(
                    "pipelined prefill finish called on unstarted sub {sub}"
                )));
            }
            PipelinedPrefillMode::Stream(s) => s,
        };
        if s.active_compute_streams != compute_streams {
            return Err(CollectiveError::Backend(
                "pipelined prefill finish compute stream identities do not match start".into(),
            ));
        }
        match s.sub_phase[sub] {
            PipelinedSubPhase::Started {
                elem_count: started,
                wire_precision,
            } if started == elem_count => {
                s.sub_phase[sub] = PipelinedSubPhase::DrainOnly;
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
    fn commit_finish(&mut self, sub: usize) -> Result<(), CollectiveError> {
        if sub >= PING_PONG_SUBSLOTS {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill sub-slot {sub} out of range"
            )));
        }
        let PipelinedPrefillMode::Stream(s) = &mut self.mode else {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill commit_finish on sub-slot {sub} requires Stream mode"
            )));
        };
        if s.sub_phase[sub] != PipelinedSubPhase::DrainOnly {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill commit_finish on sub-slot {sub} requires DrainOnly phase, got {:?}",
                s.sub_phase[sub]
            )));
        }
        s.sub_phase[sub] = PipelinedSubPhase::Finished;
        Ok(())
    }

    fn complete_drain(
        &mut self,
        sync_result: Result<(), CollectiveError>,
    ) -> Result<(), CollectiveError> {
        match self.mode {
            PipelinedPrefillMode::Quarantined { .. } => {
                return Err(CollectiveError::SlotQuarantined { slot: 0 });
            }
            PipelinedPrefillMode::WholeStep(_) => {
                return Err(CollectiveError::Backend(
                    "cannot drain stream pipelined prefill while whole-step pipelined prefill is active".into(),
                ));
            }
            PipelinedPrefillMode::Idle | PipelinedPrefillMode::Stream(_) => {}
        }
        match sync_result {
            Ok(()) => {
                self.mode = PipelinedPrefillMode::Idle;
                Ok(())
            }
            Err(e) => {
                self.quarantine();
                Err(e)
            }
        }
    }
}

/// Number of full-duplex pipeline chunks per exposed (`Unsplit`) Copy-Engine
/// `AllReduce` barrier when `wire_bytes >= PREFILL_PIPE_CHUNK_THRESHOLD_BYTES`.
/// Pipelining `DtoH(k)` on `tx[r]` concurrently with `HtoD(k - 1)` on `rx[peer]`
/// reduces isolated barrier wire time from half-duplex `2 * B / BW` to
/// `((C + 1) / C) * B / BW` (~43.75% reduction at `C = 8`, leaving only a
/// `1/8` pipeline bubble).
pub const PREFILL_PIPE_CHUNKS: usize = 8;
/// Maximum full-duplex pipeline chunks per exposed (`Unsplit`, `1×M`) CUDA
/// Graph Copy-Engine `AllReduce` barrier when
/// `wire_bytes >= PREFILL_PIPE_CHUNK_THRESHOLD_BYTES`.
/// `C = 4` halves `cuGraphAddMemcpyNode` launch cost vs `C = 8` while keeping
/// a `1/4` duplex pipeline bubble.
pub const PREFILL_PIPE_MAX_CHUNKS: usize = 4;
/// Number of pipeline chunks per `AllReduce` barrier in `TwoMicrobatch` mode
/// when `wire_bytes >= PREFILL_PIPE_CHUNK_THRESHOLD_BYTES`.
/// `C = 2` keeps full-duplex `DtoH`/`HtoD` overlap while minimizing
/// `cuGraphAddMemcpyNode` launch cost alongside `Bank A` / `Bank B` overlap.
pub const PREFILL_PIPE_TWO_MICROBATCH_CHUNKS: usize = 2;
/// Flag words allocated per `(barrier, rank)` in `pipelined_dag_flags`:
/// `PREFILL_PIPE_CHUNKS` TX chunk flags + `1` `rx_done` flag.
const PIPELINED_FLAG_WORDS_PER_BARRIER_RANK: usize = PREFILL_PIPE_CHUNKS + 1;
/// Below 1 MiB, keep `C = 1` so extra per-chunk synchronization never
/// outweighs duplex pipelining.
const PREFILL_PIPE_CHUNK_THRESHOLD_BYTES: usize = 1024 * 1024;

/// Partition `wire_bytes` into `1..=max_chunks` contiguous 64-byte-aligned
/// `(offset, len)` chunks covering `0..wire_bytes` exactly (including odd tails).
fn prefill_pipe_chunks_n(wire_bytes: usize, max_chunks: usize) -> Vec<(usize, usize)> {
    if wire_bytes == 0 || max_chunks == 0 {
        return Vec::new();
    }
    let cap = max_chunks.min(PREFILL_PIPE_CHUNKS);
    if cap == 1 {
        return vec![(0, wire_bytes)];
    }
    let chunk_bytes = align_up(wire_bytes.div_ceil(cap), 64);
    let mut chunks = Vec::with_capacity(cap);
    let mut off = 0usize;
    while off < wire_bytes {
        let len = (wire_bytes - off).min(chunk_bytes);
        chunks.push((off, len));
        off += len;
    }
    chunks
}

/// Partition `wire_bytes` into `1..=cap_if_large` chunks when at or above
/// [`PREFILL_PIPE_CHUNK_THRESHOLD_BYTES`], or 1 unchunked slice below it.
fn prefill_pipe_chunks_with_cap(wire_bytes: usize, cap_if_large: usize) -> Vec<(usize, usize)> {
    let max_chunks = if wire_bytes >= PREFILL_PIPE_CHUNK_THRESHOLD_BYTES {
        cap_if_large
    } else {
        1
    };
    prefill_pipe_chunks_n(wire_bytes, max_chunks)
}

/// Partition `wire_bytes` into `1..=PREFILL_PIPE_CHUNKS` contiguous 64-byte-aligned
/// `(offset, len)` chunks covering `0..wire_bytes` exactly (including odd tails).
fn prefill_pipe_chunks(wire_bytes: usize, allow_chunking: bool) -> Vec<(usize, usize)> {
    prefill_pipe_chunks_with_cap(
        wire_bytes,
        if allow_chunking { PREFILL_PIPE_CHUNKS } else { 1 },
    )
}

#[inline]
const fn pipelined_flag_words_per_barrier(ranks: usize) -> usize {
    PIPELINED_FLAG_WORDS_PER_BARRIER_RANK * ranks
}

#[inline]
const fn pipelined_tx_flag_word_index(
    barrier_idx: usize,
    chunk_idx: usize,
    owner_rank: usize,
    ranks: usize,
) -> usize {
    barrier_idx * pipelined_flag_words_per_barrier(ranks) + chunk_idx * ranks + owner_rank
}

#[inline]
const fn pipelined_rx_done_flag_word_index(
    barrier_idx: usize,
    owner_rank: usize,
    ranks: usize,
) -> usize {
    barrier_idx * pipelined_flag_words_per_barrier(ranks)
        + PREFILL_PIPE_CHUNKS * ranks
        + owner_rank
}

#[inline]
unsafe fn read_atomic_u32(host_ptr: *mut u8, word_idx: usize) -> u32 {
    let word = unsafe {
        &*(host_ptr
            .add(word_idx * EPOCH_WORD_STRIDE)
            .cast::<std::sync::atomic::AtomicU32>())
    };
    word.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
unsafe fn write_atomic_u32(
    host_ptr: *mut u8,
    word_idx: usize,
    value: u32,
    ordering: std::sync::atomic::Ordering,
) {
    let word = unsafe {
        &*(host_ptr
            .add(word_idx * EPOCH_WORD_STRIDE)
            .cast::<std::sync::atomic::AtomicU32>())
    };
    word.store(value, ordering);
}

/// Preserve rank order and exclude the issuer without materializing a peer list.
fn other_ranks(ranks: usize, rank: usize) -> impl ExactSizeIterator<Item = usize> {
    (0..ranks - 1).map(move |index| index + usize::from(index >= rank))
}

#[inline]
fn epoch_flag_word_index(slot: usize, sub: usize, owner_rank: usize, ranks: usize) -> usize {
    (slot * PING_PONG_SUBSLOTS + sub) * ranks + owner_rank
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BarrierVisit {
    Publish,
    PublishAndConsume,
    Consume,
}

impl BarrierVisit {
    fn publishes(self) -> bool { self != Self::Consume }
    fn consumes(self) -> bool { self != Self::Publish }

    fn commands(self, ranks: usize, rank: usize) -> impl Iterator<Item = (BatchOpKind, usize)> {
        let signal = self.publishes().then_some((BatchOpKind::Write, rank));
        let waits = other_ranks(ranks, rank)
            .take(if self.consumes() { ranks - 1 } else { 0 })
            .map(|peer| (BatchOpKind::WaitGeq, peer));
        signal.into_iter().chain(waits)
    }
}

/// Only the last publisher may submit its signal and waits together.
/// Every peer it can wait on has already signalled. Even a driver that
/// accepts a prefix of that batch can leave no unfulfillable wait. Other
/// ranks start waiting only after the complete batch succeeds.
fn enqueue_two_phase_barrier(
    ranks: usize,
    mut visit: impl FnMut(usize, BarrierVisit) -> Result<(), CollectiveError>,
) -> Result<(), CollectiveError> {
    let last = ranks.checked_sub(1).expect("nonempty communicator");
    for rank in 0..last {
        visit(rank, BarrierVisit::Publish)?;
    }
    visit(last, BarrierVisit::PublishAndConsume)?;
    for rank in 0..last {
        visit(rank, BarrierVisit::Consume)?;
    }
    Ok(())
}

/// Release `epoch_flags` barrier words for ONLY the unlaunched ranks
/// `launched_ranks..ranks` across all ping-pong sub-slots used by a freshly
/// drained ring `slot` (`steps_per_graph` steps starting at `start_epoch`).
///
/// Safe by construction for `launch_low_latency_graph`:
/// - `launch_low_latency_graph` drains `slot` via `drain_next_slot_if_busy()` before
///   launching, so no prior flight is using `slot`.
/// - Only ranks `launched_ranks..ranks` (which were never launched) have their
///   flag words written from host memory, so there is zero race with any GPU
///   stream writing those words.
/// - For each used ping-pong `sub`, writing the final step's `epoch` for that
///   `sub` satisfies every `WaitGeq` in `0..steps_per_graph` on already-launched
///   ranks `0..launched_ranks` (including across `u32::MAX -> 0` wraparound).
unsafe fn release_unlaunched_graph_epoch_flags(
    host_ptr: *mut u8,
    slot: usize,
    ranks: usize,
    launched_ranks: usize,
    start_epoch: u32,
    steps_per_graph: u32,
) {
    if launched_ranks == 0 || launched_ranks >= ranks || steps_per_graph == 0 {
        return;
    }
    let steps = steps_per_graph as usize;
    let first_tail_step = steps.saturating_sub(PING_PONG_SUBSLOTS);
    for step_idx in first_tail_step..steps {
        let sub = step_idx % PING_PONG_SUBSLOTS;
        let epoch = start_epoch.wrapping_add(step_idx as u32);
        for unlaunched_rank in launched_ranks..ranks {
            let idx = epoch_flag_word_index(slot, sub, unlaunched_rank, ranks);
            unsafe {
                write_atomic_u32(host_ptr, idx, epoch, std::sync::atomic::Ordering::Release);
            }
        }
    }
}

/// Launch captured decode graphs across `0..ranks`, then record completion
/// events across `0..ranks`. If a partial launch occurs (`0 < launched < ranks`),
/// invoke `release_unlaunched(launched)` BEFORE draining `0..launched` so
/// already-launched graphs unblock and finish cleanly before returning `Err`.
fn launch_low_latency_graph_ranks_with_cleanup<FLaunch, FRecord, FRelease, FDrain>(
    ranks: usize,
    mut launch_rank: FLaunch,
    mut record_done: FRecord,
    release_unlaunched: FRelease,
    mut drain_rank: FDrain,
) -> Result<(), CollectiveError>
where
    FLaunch: FnMut(usize) -> Result<(), CollectiveError>,
    FRecord: FnMut(usize) -> Result<(), CollectiveError>,
    FRelease: FnOnce(usize),
    FDrain: FnMut(usize),
{
    let mut launched_ranks = 0usize;
    let launch_res: Result<(), CollectiveError> = (|| {
        for rank in 0..ranks {
            launch_rank(rank)?;
            launched_ranks += 1;
        }
        for rank in 0..ranks {
            record_done(rank)?;
        }
        Ok(())
    })();
    if let Err(err) = launch_res {
        if launched_ranks > 0 && launched_ranks < ranks {
            release_unlaunched(launched_ranks);
        }
        for rank in 0..launched_ranks {
            drain_rank(rank);
        }
        return Err(err);
    }
    Ok(())
}

/// Write `[0 .. num_barriers * (PREFILL_PIPE_CHUNKS + 1) * ranks]` to `0` (`Release`).
unsafe fn zero_pipelined_used_flags(host_ptr: *mut u8, num_barriers: usize, ranks: usize) {
    let used_words = num_barriers * pipelined_flag_words_per_barrier(ranks);
    for idx in 0..used_words {
        unsafe { write_atomic_u32(host_ptr, idx, 0, std::sync::atomic::Ordering::Relaxed) };
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
}

/// Set every `tx_chunk` (`0..PREFILL_PIPE_CHUNKS`) and `rx_done` flag across
/// `0..num_barriers` for each rank in `target_ranks` to `value` (`Release`).
unsafe fn set_pipelined_flags_for_ranks(
    host_ptr: *mut u8,
    num_barriers: usize,
    ranks: usize,
    target_ranks: &[usize],
    value: u32,
) {
    for b in 0..num_barriers {
        for &r in target_ranks {
            for c in 0..PREFILL_PIPE_CHUNKS {
                let tx_idx = pipelined_tx_flag_word_index(b, c, r, ranks);
                unsafe {
                    write_atomic_u32(host_ptr, tx_idx, value, std::sync::atomic::Ordering::Release)
                };
            }
            let rx_idx = pipelined_rx_done_flag_word_index(b, r, ranks);
            unsafe {
                write_atomic_u32(host_ptr, rx_idx, value, std::sync::atomic::Ordering::Release)
            };
        }
    }
}

/// Checked sizing plan for the pinned `PortableMapped` pipelined flag slab.
struct PipelinedDagFlagLayout;

impl PipelinedDagFlagLayout {
    fn plan(
        ranks: usize,
        num_barriers: usize,
        current_cap_barriers: usize,
    ) -> Result<Option<(usize, usize)>, CollectiveError> {
        let needed_barriers = num_barriers.max(1);
        let words_per_barrier = pipelined_flag_words_per_barrier(ranks);
        let _ = needed_barriers
            .checked_mul(words_per_barrier)
            .and_then(|w| w.checked_mul(EPOCH_WORD_STRIDE))
            .ok_or_else(|| {
                CollectiveError::InvalidShape(format!(
                    "pipelined prefill barrier count {num_barriers} with {ranks} ranks overflows flag slab size"
                ))
            })?;
        if needed_barriers <= current_cap_barriers {
            return Ok(None);
        }
        let cap = needed_barriers
            .checked_next_power_of_two()
            .ok_or_else(|| {
                CollectiveError::InvalidShape(format!(
                    "pipelined prefill barrier count {num_barriers} overflows next_power_of_two"
                ))
            })?
            .max(128);
        let total_bytes = cap
            .checked_mul(words_per_barrier)
            .and_then(|w| w.checked_mul(EPOCH_WORD_STRIDE))
            .ok_or_else(|| {
                CollectiveError::InvalidShape(format!(
                    "pipelined prefill flag slab capacity {cap} * {ranks} ranks overflows byte size"
                ))
            })?;
        Ok(Some((cap, total_bytes)))
    }
}

struct PipelinedDagFlags {
    mapped: PortableMapped,
    dev_ptrs: Vec<u64>,
    capacity_barriers: usize,
}

/// One Copy-Engine `MemcpyDtoH` + `Write(tx_flag[b][c][rank], 1)` TX chunk
/// inside [`PipelinedAllReduceDagOps`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelinedTxChunkOp {
    /// Pinned host destination pointer (`host_stage[rank][sub] + off`).
    pub dst_host: usize,
    /// Source VRAM pointer (`partial_ptr + off` or `local_bf16[rank][sub] + off`).
    pub src_dev: u64,
    /// Non-zero byte count of this chunk.
    pub bytes: usize,
    /// Device-mapped address of `tx_flag[b][c][rank]` written to `1` on TX chunk finish.
    pub tx_flag_dev_addr: u64,
}

/// One Copy-Engine `WaitEq(tx_flag[b][c][peer], 1)` + `MemcpyHtoD` RX chunk
/// inside [`PipelinedAllReduceDagOps`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelinedRxChunkOp {
    /// Device-mapped address of `tx_flag[b][c][peer]` polled (`WaitEq == 1`) before RX copy.
    pub wait_tx_flag_dev_addr: u64,
    /// Destination VRAM pointer (`peer_vram[rank][sub] + off`).
    pub dst_dev: u64,
    /// Pinned host source pointer (`host_stage[peer][sub] + off`).
    pub src_host: usize,
    /// Non-zero byte count of this chunk.
    pub bytes: usize,
}

/// Structured CUDA Graph DAG description for ONE Copy-Engine pipelined
/// `AllReduce` barrier on one rank inside a `CompiledWholeStep` graph.
#[derive(Clone, Debug)]
pub struct PipelinedAllReduceDagOps {
    /// Optional `F32 -> BF16` local packing kernel (`LossyBf16`).
    /// Caller emits with dependencies `[compute_ready]` + (`[prev_tx_done]` if `Some`).
    pub pack_op: Option<DirectExternalOp>,
    /// Optional `BatchMemOp(WaitEq(rx_done_flag[prev_b][peer], 1))` preventing TX
    /// overwrite of `host_stage[rank][sub]` while peer RX still reads `prev_b`.
    pub tx_reuse_wait_op: Option<DirectExternalOp>,
    /// Ordered TX chunks (`MemcpyDtoH` followed by `Write(tx_flag[b][c][rank], 1)`).
    pub tx_chunks: Vec<PipelinedTxChunkOp>,
    /// Ordered RX chunks (`WaitEq(tx_flag[b][c][peer], 1)` followed by `MemcpyHtoD`).
    pub rx_chunks: Vec<PipelinedRxChunkOp>,
    /// `BatchMemOp(Write(rx_done_flag[b][rank], 1))` emitted behind final RX chunk.
    pub rx_done_write_op: DirectExternalOp,
    /// Local reduction kernel (`reduce2_{f32|bf16}` honoring exact [`ReduceWriteMode`])
    /// emitted behind `[compute_ready, rx_copy[C - 1]]`.
    pub reduce_op: DirectExternalOp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackF32ToBf16Plan {
    use_v4: bool,
    dst_bf16: u64,
    src_f32: u64,
    launch_count: u32,
}

fn plan_pack_f32_to_bf16(
    dst_bf16: u64,
    src_f32: u64,
    elem_count: usize,
) -> Result<PackF32ToBf16Plan, CollectiveError> {
    let count_u32 =
        u32::try_from(elem_count).map_err(|_| CollectiveError::CountOverflow { count: elem_count })?;
    let use_v4 = elem_count.is_multiple_of(4) && dst_bf16.is_multiple_of(8) && src_f32.is_multiple_of(16);
    Ok(PackF32ToBf16Plan {
        use_v4,
        dst_bf16,
        src_f32,
        launch_count: if use_v4 { count_u32 / 4 } else { count_u32 },
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct P2Reduce2Plan {
    dispatch: ReduceDispatchPlan,
    addrs: [u64; 3],
    launch_count: u32,
}

fn plan_p2_reduce2(
    wire_precision: CollectiveWirePrecision,
    rank: usize,
    partial_ptr: u64,
    peer_ptr: u64,
    dst_ptr: u64,
    elem_count: usize,
    mode: ReduceWriteMode,
) -> Result<P2Reduce2Plan, CollectiveError> {
    let count_u32 =
        u32::try_from(elem_count).map_err(|_| CollectiveError::CountOverflow { count: elem_count })?;
    let (s0, s1, aligned_v4) = match wire_precision {
        CollectiveWirePrecision::ExactF32 => {
            let s0 = if rank == 0 { partial_ptr } else { peer_ptr };
            let s1 = if rank == 1 { partial_ptr } else { peer_ptr };
            let aligned = elem_count.is_multiple_of(4)
                && dst_ptr.is_multiple_of(16)
                && s0.is_multiple_of(16)
                && s1.is_multiple_of(16);
            (s0, s1, aligned)
        }
        CollectiveWirePrecision::LossyBf16 => {
            let aligned = elem_count.is_multiple_of(4)
                && dst_ptr.is_multiple_of(16)
                && partial_ptr.is_multiple_of(16)
                && peer_ptr.is_multiple_of(8);
            (partial_ptr, peer_ptr, aligned)
        }
    };
    let dispatch = plan_reduce_dispatch(wire_precision, 2, aligned_v4, mode);
    Ok(P2Reduce2Plan {
        dispatch,
        addrs: [dst_ptr, s0, s1],
        launch_count: if aligned_v4 { count_u32 / 4 } else { count_u32 },
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PipelinedAllReduceDagPlan {
    pack: Option<PackF32ToBf16Plan>,
    tx_reuse_wait_flag_dev_addr: Option<u64>,
    tx_chunks: Vec<PipelinedTxChunkOp>,
    rx_chunks: Vec<PipelinedRxChunkOp>,
    rx_done_flag_dev_addr: u64,
    reduce: P2Reduce2Plan,
}

#[allow(clippy::too_many_arguments)]
fn plan_pipelined_all_reduce_dag(
    rank: usize,
    ranks: usize,
    barrier_idx: usize,
    sub: usize,
    prev_barrier_on_sub: Option<usize>,
    elem_count: usize,
    wire_precision: CollectiveWirePrecision,
    mode: ReduceWriteMode,
    partial_ptr: u64,
    dst_ptr: u64,
    host_stage_ptrs: [usize; 2],
    stage_stride_bytes: usize,
    local_bf16_dev_ptr: u64,
    peer_vram_dev_ptr: u64,
    flags_dev_ptr: u64,
    num_chunks: usize,
) -> Result<PipelinedAllReduceDagPlan, CollectiveError> {
    if ranks != 2 || rank >= ranks {
        return Err(CollectiveError::RankCountMismatch {
            expected: 2,
            actual: if ranks != 2 { ranks } else { rank },
        });
    }
    if sub >= PING_PONG_SUBSLOTS {
        return Err(CollectiveError::InvalidShape(format!(
            "pipelined prefill sub-slot {sub} out of range (0..{PING_PONG_SUBSLOTS})"
        )));
    }
    if let Some(prev_b) = prev_barrier_on_sub {
        if prev_b >= barrier_idx {
            return Err(CollectiveError::InvalidShape(format!(
                "pipelined prefill prev_barrier_on_sub {prev_b} must be < barrier_idx {barrier_idx}"
            )));
        }
    }
    if elem_count == 0 {
        return Err(CollectiveError::InvalidShape(
            "pipelined_all_reduce_dag_ops requires elem_count > 0".into(),
        ));
    }
    if num_chunks == 0 || num_chunks > PREFILL_PIPE_CHUNKS {
        return Err(CollectiveError::InvalidShape(format!(
            "pipelined_all_reduce_dag_ops num_chunks {num_chunks} must be in 1..={PREFILL_PIPE_CHUNKS}"
        )));
    }
    let wire_bytes = elem_count
        .checked_mul(wire_precision.wire_bytes_per_elem())
        .ok_or(CollectiveError::CountOverflow { count: elem_count })?;
    if wire_bytes > stage_stride_bytes {
        return Err(CollectiveError::InvalidShape(format!(
            "pipelined wire payload {wire_bytes} bytes exceeds prepared stride {stage_stride_bytes}"
        )));
    }

    let peer = 1 - rank;
    let (pack, tx_src_dev) = match wire_precision {
        CollectiveWirePrecision::ExactF32 => (None, partial_ptr),
        CollectiveWirePrecision::LossyBf16 => (
            Some(plan_pack_f32_to_bf16(local_bf16_dev_ptr, partial_ptr, elem_count)?),
            local_bf16_dev_ptr,
        ),
    };

    let tx_reuse_wait_flag_dev_addr = prev_barrier_on_sub.map(|prev_b| {
        flags_dev_ptr + (pipelined_rx_done_flag_word_index(prev_b, peer, ranks) * EPOCH_WORD_STRIDE) as u64
    });

    let chunks = prefill_pipe_chunks_n(wire_bytes, num_chunks);
    let own_host_base = host_stage_ptrs[rank] + sub * stage_stride_bytes;
    let peer_host_base = host_stage_ptrs[peer] + sub * stage_stride_bytes;

    let mut tx_chunks = Vec::with_capacity(chunks.len());
    let mut rx_chunks = Vec::with_capacity(chunks.len());
    for (c, &(off, len)) in chunks.iter().enumerate() {
        let tx_flag_dev_addr = flags_dev_ptr
            + (pipelined_tx_flag_word_index(barrier_idx, c, rank, ranks) * EPOCH_WORD_STRIDE) as u64;
        let wait_tx_flag_dev_addr = flags_dev_ptr
            + (pipelined_tx_flag_word_index(barrier_idx, c, peer, ranks) * EPOCH_WORD_STRIDE) as u64;
        tx_chunks.push(PipelinedTxChunkOp {
            dst_host: own_host_base + off,
            src_dev: tx_src_dev + off as u64,
            bytes: len,
            tx_flag_dev_addr,
        });
        rx_chunks.push(PipelinedRxChunkOp {
            wait_tx_flag_dev_addr,
            dst_dev: peer_vram_dev_ptr + off as u64,
            src_host: peer_host_base + off,
            bytes: len,
        });
    }

    let rx_done_flag_dev_addr = flags_dev_ptr
        + (pipelined_rx_done_flag_word_index(barrier_idx, rank, ranks) * EPOCH_WORD_STRIDE) as u64;
    let reduce = plan_p2_reduce2(
        wire_precision,
        rank,
        partial_ptr,
        peer_vram_dev_ptr,
        dst_ptr,
        elem_count,
        mode,
    )?;

    Ok(PipelinedAllReduceDagPlan {
        pack,
        tx_reuse_wait_flag_dev_addr,
        tx_chunks,
        rx_chunks,
        rx_done_flag_dev_addr,
        reduce,
    })
}

/// Pure-Rust allocation/reallocation helper for pipelined prefill staging so
/// monotonic `generation` bumping on reallocation and quarantine-on-sync-failure
/// are testable without CUDA hardware.
fn grow_pipelined_prefill_state<S>(
    current_stride: Option<usize>,
    required_bytes: usize,
    generation: &mut u64,
    lifecycle: &mut PipelinedPrefillLifecycle<S>,
    sync_existing: impl FnOnce(&S) -> Result<(), CollectiveError>,
    allocate_new: impl FnOnce(usize, u64) -> Result<S, CollectiveError>,
) -> Result<bool, CollectiveError> {
    let need_stride = align_up(required_bytes.max(64), 64);
    let need_grow = current_stride.is_none_or(|stride| stride < need_stride);
    let should_alloc = lifecycle.check_grow_staging(need_grow, |existing| match existing {
        Some(st) => sync_existing(st),
        None => Ok(()),
    })?;
    if !should_alloc {
        return Ok(false);
    }
    *generation = generation
        .checked_add(1)
        .expect("pipelined prefill generation overflow");
    // Drop old staging BEFORE allocating new buffers so VRAM/host slabs do
    // not double-spike and failed allocations never retain stale pointers.
    lifecycle.staging = None;
    let next = allocate_new(need_stride, *generation)?;
    lifecycle.staging = Some(next);
    Ok(true)
}

/// If `writes` contains `>= 2` non-empty entries arranged strictly adjacently
/// (`gap == 0`) in ascending device-address order, returns
/// `Some((base_dev, total_span))`.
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
            if dst_dev != prev_end {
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
    generation: u64,
    stride_bytes: usize,
    /// Per-rank NUMA-local portable pinned host staging (`PING_PONG_SUBSLOTS *
    /// stride_bytes` per rank, allocated on `contexts[r]` so each rank's `DtoH`
    /// writes to its local NUMA node instead of crossing UPI to rank 0).
    host_stage: Vec<PortableMapped>,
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

impl PipelinedPrefillState {
    /// Pointer to rank `src_rank`'s TX staging slice for ping-pong subslot `sub`.
    #[inline]
    fn host_slice_ptr(&self, src_rank: usize, sub: usize) -> Result<*mut u8, CollectiveError> {
        if sub >= PING_PONG_SUBSLOTS {
            return Err(CollectiveError::Backend(format!(
                "pipelined prefill sub-slot {sub} out of range"
            )));
        }
        let stage = self.host_stage.get(src_rank).ok_or(
            CollectiveError::RankCountMismatch {
                expected: self.host_stage.len(),
                actual: src_rank,
            },
        )?;
        // SAFETY: `host_stage[src_rank]` is allocated with
        // `PING_PONG_SUBSLOTS * stride_bytes` bytes.
        Ok(unsafe { stage.host_ptr().add(sub * self.stride_bytes) })
    }
}

impl CudaCollectiveGroup {
    /// Initialize a `P >= 2` CUDA collective group.
    pub fn new(config: CudaCollectiveConfig, entries: Vec<PeerEntries>) -> Result<Self, CollectiveError> {
        let ranks = config.ordinals.len();
        // Two participants on one primary context can hold queue order
        // while awaiting the other participant's launch decision.
        let mut physical = std::collections::BTreeSet::new();
        for &ordinal in &config.ordinals {
            let ordinal = i32::try_from(ordinal).map_err(|_| {
                CollectiveError::InvalidParticipant(format!("CUDA ordinal {ordinal} exceeds driver ABI"))
            })?;
            if !physical.insert(ordinal) {
                return Err(CollectiveError::DuplicateParticipant {
                    backend: BackendName::Cuda,
                    device_id: ordinal.to_string(),
                });
            }
        }
        let ring = CollectiveRing::with_initial_epoch(
            ranks,
            config.ring_slots,
            config.initial_epoch,
        )?;
        let slot_stride_bytes = align_up(config.max_low_latency_bytes.max(64), 64);

        if entries.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: entries.len(),
            });
        }
        let mut contexts = Vec::with_capacity(ranks);
        let mut streams = Vec::with_capacity(ranks);
        let mut kernels = Vec::with_capacity(ranks);
        for (&ordinal, entries) in config.ordinals.iter().zip(entries) {
            let ctx = PeerContext::retain(ordinal, entries)?;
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
                    if !contexts[a].can_access_peer(&contexts[b])? {
                        all_p2p = false;
                        break 'probe;
                    }
                }
            }
        }
        if all_p2p {
            'enable: for a in 0..ranks {
                for b in 0..ranks {
                    if a != b && contexts[a].enable_peer_access(&contexts[b]).is_err() {
                        all_p2p = false;
                        break 'enable;
                    }
                }
            }
        }

        // Allocate write-combined portable mapped decode staging (pure GPU-to-GPU
        // payload buffer; host CPU never reads `decode_stage`, eliminating CPU
        // cache-snoop overhead across PCIe / multi-socket host RAM) + cacheable
        // 64B-aligned epoch words (required for `BatchMemOp` & host access).
        let total_slots = config.ring_slots + 1;
        let stream_slot = config.ring_slots;
        let total_stage_bytes = total_slots * PING_PONG_SUBSLOTS * ranks * slot_stride_bytes;
        let decode_stage = contexts[0].alloc_portable_mapped_write_combined(total_stage_bytes)?;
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

        // Allocate and populate immutable P - 1 peer pointer tables for P > 2 reductions.
        let peer_count = ranks - 1;
        let total_table_entries = ranks * total_slots * PING_PONG_SUBSLOTS * peer_count;
        let decode_ptr_tables = contexts[0].alloc_portable_mapped(total_table_entries * 8)?;
        let mut decode_ptr_table_dev_ptrs = Vec::with_capacity(ranks);
        for ctx in &contexts {
            decode_ptr_table_dev_ptrs.push(decode_ptr_tables.device_pointer_for(ctx)?);
        }
        let decode_table_slice = unsafe {
            std::slice::from_raw_parts_mut(
                decode_ptr_tables.host_ptr().cast::<u64>(),
                total_table_entries,
            )
        };
        for (rank, &stage_base) in decode_stage_dev_ptrs.iter().enumerate() {
            for slot in 0..total_slots {
                for sub in 0..PING_PONG_SUBSLOTS {
                    let row_start =
                        ((rank * total_slots + slot) * PING_PONG_SUBSLOTS + sub) * peer_count;
                    let row = &mut decode_table_slice[row_start..row_start + peer_count];
                    write_peer_table_row(row, rank, ranks, |peer| {
                        let peer_stage_offset =
                            ((slot * PING_PONG_SUBSLOTS + sub) * ranks + peer) * slot_stride_bytes;
                        stage_base + peer_stage_offset as u64
                    })?;
                }
            }
        }

        // Derive true `BatchMemOp` hardware capability independently first
        // (NEVER gate on deprecated _V1 attribute and NEVER derive capability
        // from `config.force_sync_mode`). Require context-local peer mappings
        // so peer ranks never run cross-context `BatchMemOp` against another
        // context's host registration (which corrupts primary-context teardown
        // on NVIDIA 595.x drivers).
        let batch_mem_op_capable = epoch_flags.has_local_peer_mapping()
            && (0..ranks).all(|rank| {
                let flag = epoch_flags_dev_ptrs[rank];
                contexts[rank].supports_graph_batch_mem_op()
                    && contexts[rank].supports_stream_mem_op()
                    && contexts[rank]
                        .stream_batch_mem_op(
                            &streams[rank],
                            &[
                                (BatchOpKind::Write, flag, config.initial_epoch),
                                (BatchOpKind::WaitGeq, flag, config.initial_epoch),
                            ],
                        )
                        .and_then(|()| contexts[rank].stream_synchronize(&streams[rank]))
                        .is_ok()
            });
        let (graph_sync_mode, stream_sync_mode) =
            resolve_cuda_sync_modes(config.force_sync_mode, batch_mem_op_capable)?;

        let batch_mem_op_supported = batch_mem_op_capable;
        let transport = if all_p2p {
            CollectiveTransport::DirectP2p { verified: false }
        } else {
            CollectiveTransport::HostStaged {
                sync: graph_sync_mode,
            }
        };

        let mut sync_events = Vec::with_capacity(total_slots);
        let mut done_events = Vec::with_capacity(config.ring_slots);
        for slot in 0..total_slots {
            let mut slot_sync = Vec::with_capacity(ranks);
            for ctx in &contexts {
                slot_sync.push([ctx.create_stream_event()?, ctx.create_stream_event()?]);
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
            group_id: NEXT_CUDA_GROUP_ID
                .fetch_update(
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                    |id| id.checked_add(1),
                )
                .expect("CUDA group identity exhausted"),
            poisoned: false,
            issue_order: seismic_cuda::peer::CollectiveIssueOrder::new(physical),
            contexts,
            streams,
            kernels,
            transport,
            batch_mem_op_supported,
            graph_sync_mode,
            stream_sync_mode,
            wire_precision: config.wire_precision,
            ring,
            slot_stride_bytes,
            max_low_latency_bytes: config.max_low_latency_bytes,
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
            stream_epoch: u64::from(config.initial_epoch),
            stream_slots: StreamSubSlotController::new(),
            stream_prefill: [None, None],
            stream_prefill_done,
            argmax_stage: Some(argmax_stage),
            argmax_stage_dev_ptrs,
            argmax_done_events,
            argmax_pending: (0..ranks)
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect(),
            whole_step: WholeStepState::new(),
            pipelined_prefill_generation: 0,
            pipelined_dag_flags: None,
            pipelined_prefill: PipelinedPrefillLifecycle::default(),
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

    /// Active transport and synchronization mode executed by non-graphed
    /// staged stream collectives (`enqueue_staged_sum`).
    pub fn staged_transport(&self) -> CollectiveTransport {
        CollectiveTransport::HostStaged {
            sync: if self.uses_stream_batch_mem_op() {
                HostSyncMode::BatchMemOp
            } else {
                HostSyncMode::CudaEvent
            },
        }
    }

    /// Active transport and synchronization mode executed by bulk DMA stream
    /// collectives (`CudaExchange::Bulk`): preserves `DirectP2p` for peer DMA,
    /// and reports `HostStaged { sync: HostSyncMode::CudaEvent }` for
    /// host-staged bulk exchanges (which coordinate via GPU stream events,
    /// never graph `BatchMemOp`).
    pub fn bulk_transport(&self) -> CollectiveTransport {
        bulk_transport_for(self.transport)
    }

    /// Capacity of each preallocated rank-local exchange slot.
    pub fn staged_capacity(&self) -> usize {
        self.max_low_latency_bytes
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

    /// Cloning the order lets a cohort release or abort its own start gate
    /// while holding the cross-communicator launch reservation.
    pub fn issue_order(&self) -> seismic_cuda::peer::CollectiveIssueOrder {
        self.issue_order.clone()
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
        let off = epoch_flag_word_index(slot, sub, owner_rank, self.ranks()) * EPOCH_WORD_STRIDE;
        self.epoch_flags_dev_ptrs[rank] + off as u64
    }

    fn ptr_table_dev_ptr(&self, rank: usize, slot: usize, sub: usize) -> u64 {
        let peer_count = self.ranks() - 1;
        let entry_idx =
            ((rank * self.total_slots + slot) * PING_PONG_SUBSLOTS + sub) * peer_count;
        self.decode_ptr_table_dev_ptrs[rank] + (entry_idx * 8) as u64
    }

    /// Whether CUDA Graph capture (`build_low_latency_graph`) uses `BatchMemOp`.
    fn uses_graph_batch_mem_op(&self) -> bool {
        should_use_batch_mem_op(
            self.transport,
            self.batch_mem_op_supported && self.graph_sync_mode == HostSyncMode::BatchMemOp,
            self.contexts.iter().all(|c| c.supports_graph_batch_mem_op()),
            self.contexts.iter().all(|c| c.supports_stream_mem_op()),
        )
    }

    /// Whether non-graphed staged stream collectives (`enqueue_staged_sum`) use
    /// `BatchMemOp` instead of `CudaEvent`.
    fn uses_stream_batch_mem_op(&self) -> bool {
        should_use_stream_batch_mem_op(
            self.stream_sync_mode,
            self.batch_mem_op_supported,
            self.contexts.iter().all(|c| c.supports_stream_mem_op()),
        )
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
        self.ring.validate_active_flight(flight)?;
        let slot = flight.slot;
        if self.slot_flights.get(slot).copied().flatten() != Some(flight) {
            return Err(CollectiveError::InvalidFlight);
        }
        let mut ctx_guard: Option<PeerContextGuard<'_>> = None;
        if let Err(err) = settle_rank_events(
            &mut ctx_guard,
            self.ranks(),
            None,
            |guard, rank| match guard {
                Some(active) => active.switch_to(&self.contexts[rank]),
                None => {
                    *guard = Some(self.contexts[rank].enter()?);
                    Ok(())
                }
            },
            |_, _| unreachable!("blocking drain never polls"),
            |guard, rank| {
                guard
                    .as_ref()
                    .expect("rank context activated before blocking drain")
                    .event_synchronize(&self.done_events[slot][rank])
            },
        ) {
            self.poisoned = true;
            return Err(err.into());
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

        if self.poisoned {
            return Err(CollectiveError::Backend(
                "collective group is poisoned after a partial multi-rank submit failure".into(),
            ));
        }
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
                if let Err(e) = self.contexts[rank]
                    .event_record(&self.done_events[flight.slot][rank], &self.streams[rank])
                {
                    self.poisoned = true;
                    let mut drain_err = None;
                    for r in 0..ranks {
                        if let Err(sync_err) = self.contexts[r].stream_synchronize(&self.streams[r]) {
                            drain_err.get_or_insert((r, sync_err));
                        }
                    }
                    if let Some((r, sync_err)) = drain_err {
                        return Err(CollectiveError::Backend(format!(
                            "{e}; partial all_reduce_sum drain failed on rank {r}: {sync_err}"
                        )));
                    }
                    return Err(e.into());
                }
            }
            return Ok(flight);
        }

        let res = if payload_bytes <= self.max_low_latency_bytes {
            self.enqueue_staged_sum(
                flight.slot, 0, flight.start_epoch, dtype, count_u32, payload_bytes,
                device_ptrs, device_ptrs, ReduceWriteMode::OverwriteDst,
                |rank| ((&self.streams[rank]).into(), &self.done_events[flight.slot][rank]),
            )
        } else {
            self.submit_prefill_dma(flight, dtype, count_u32, payload_bytes, device_ptrs)
        };
        if let Err(e) = res {
            self.poisoned = true;
            let mut drain_err = None;
            for rank in 0..ranks {
                if let Err(sync_err) = self.contexts[rank].stream_synchronize(&self.streams[rank]) {
                    drain_err.get_or_insert((rank, sync_err));
                }
            }
            if let Some((rank, sync_err)) = drain_err {
                return Err(CollectiveError::Backend(format!(
                    "{e}; partial all_reduce_sum drain failed on rank {rank}: {sync_err}"
                )));
            }
            return Err(e);
        }
        Ok(flight)
    }

    /// Mapped sum for both committed ring flights and externally supplied
    /// streams. Keep one current-context guard across all rank visits, switching
    /// directly per rank without redundant `cuCtxGetCurrent` / restore churn.
    /// Individual CUDA calls still check their memory gate, and the guard
    /// restores the caller's context on every exit (including errors) before
    /// the owner drains or poisons the flight.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_staged_sum<'a>(
        &self,
        slot: usize,
        sub: usize,
        epoch: u32,
        dtype: CollectiveDType,
        count: u32,
        bytes: usize,
        partials: &[u64],
        destinations: &[u64],
        mode: ReduceWriteMode,
        endpoint: impl Fn(usize) -> (PeerStreamRef, &'a PeerEvent),
    ) -> Result<(), CollectiveError> {
        let batch = self.uses_stream_batch_mem_op();
        let ranks = self.ranks();
        let mut ctx_guard = self.contexts[0].enter()?;
        enqueue_two_phase_barrier(ranks, |rank, visit| {
            let (stream, done) = endpoint(rank);
            ctx_guard.switch_to(&self.contexts[rank])?;
            if visit.publishes() {
                let stage = self.stage_dev_ptr(rank, slot, sub, rank);
                self.launch_copy_on_stream_ref(&ctx_guard, rank, stage, partials[rank], bytes, stream)?;
            }
            if batch {
                ctx_guard.stream_batch_mem_op(stream, self.barrier_ops(visit, rank, slot, sub, epoch))?;
            } else {
                if visit.publishes() {
                    ctx_guard.event_record(&self.sync_events[slot][rank][sub], stream)?;
                }
                if visit.consumes() {
                    for peer in other_ranks(ranks, rank) {
                        ctx_guard.stream_wait_event(stream, &self.sync_events[slot][peer][sub])?;
                    }
                }
            }
            if visit.consumes() {
                // Every copy and release has been submitted. Storage stays
                // pinned until completion or the caller's failure drain.
                unsafe {
                    self.launch_decode_reduce_on_stream(
                        &ctx_guard,
                        rank, slot, sub, dtype, count, partials[rank],
                        destinations[rank], mode, stream,
                    )?;
                }
                ctx_guard.event_record(done, stream)?;
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_decode_reduce_on_stream(
        &self,
        ctx_guard: &PeerContextGuard<'_>,
        rank: usize,
        slot: usize,
        sub: usize,
        dtype: CollectiveDType,
        count_u32: u32,
        partial_ptr: u64,
        dst_ptr: u64,
        mode: ReduceWriteMode,
        stream: PeerStreamRef,
    ) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        if ranks == 2 {
            // Read own partial directly from local VRAM (cutting PCIe host-RAM
            // read traffic by 50%) and read the peer's partial from mapped
            // staging, preserving strict rank order `0..1` and using 16-byte
            // vectorized F32 loads/stores whenever aligned.
            let peer_ptr = self.stage_dev_ptr(rank, slot, sub, 1 - rank);
            if dtype == CollectiveDType::F32 {
                let plan = plan_p2_reduce2(
                    CollectiveWirePrecision::ExactF32,
                    rank,
                    partial_ptr,
                    peer_ptr,
                    dst_ptr,
                    count_u32 as usize,
                    mode,
                )?;
                unsafe {
                    Self::launch_reduce_2_plan_on_stream(
                        ctx_guard,
                        &self.kernels[rank],
                        plan.dispatch,
                        plan.addrs,
                        plan.launch_count,
                        stream,
                    )
                }
            } else {
                let (s0, s1) = if rank == 0 {
                    (partial_ptr, peer_ptr)
                } else {
                    (peer_ptr, partial_ptr)
                };
                unsafe {
                    Self::launch_reduce_2_on_stream(
                        ctx_guard,
                        &self.kernels[rank],
                        dtype,
                        dst_ptr,
                        s0,
                        s1,
                        count_u32,
                        mode,
                        stream,
                    )
                }
            }
        } else {
            let table = self.ptr_table_dev_ptr(rank, slot, sub);
            unsafe {
                Self::launch_reduce_n_on_stream(
                    ctx_guard,
                    &self.kernels[rank],
                    dtype,
                    ReduceNLaunch {
                        dst: dst_ptr,
                        local_src: partial_ptr,
                        table,
                        local_rank: rank as u32,
                        ranks: ranks as u32,
                        count: count_u32,
                    },
                    mode,
                    stream,
                )
            }
        }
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
        // Drop old staging after drain before allocating replacement to avoid 2x peak memory.
        self.prefill = None;
        let allocate_host_stage = !matches!(self.transport, CollectiveTransport::DirectP2p { .. });
        self.prefill = Some(PrefillStaging::allocate(
            &self.contexts,
            bytes,
            allocate_host_stage,
        )?);
        Ok(())
    }

    unsafe fn launch_prefill_reduce_on_streams(
        &self,
        prefill: &PrefillStaging,
        dtype: CollectiveDType,
        count_u32: u32,
        ptrs: (&[u64], &[u64]),
        mode: ReduceWriteMode,
        streams: &[PeerStreamRef],
    ) -> Result<(), CollectiveError> {
        let (src_ptrs, dst_ptrs) = ptrs;
        let ranks = self.contexts.len();
        let mut driver = CudaPrefillExchangeDriver {
            contexts: &self.contexts,
            kernels: &self.kernels,
            prefill,
            src_ptrs,
            streams,
            stream_prefill_done: None,
        };
        launch_prefill_reduce_with_driver(
            &mut driver,
            ranks,
            dtype,
            count_u32,
            src_ptrs,
            dst_ptrs,
            mode,
        )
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
        let stream_refs: Vec<PeerStreamRef> = self.streams.iter().map(PeerStreamRef::from).collect();
        self.prefill.as_mut().expect("prefill staging allocated").active_flight = Some(flight);
        let prefill = self.prefill.as_ref().expect("prefill staging allocated");

        let mut driver = CudaPrefillExchangeDriver {
            contexts: &self.contexts,
            kernels: &self.kernels,
            prefill,
            src_ptrs: device_ptrs,
            streams: &stream_refs,
            stream_prefill_done: None,
        };
        execute_prefill_exchange(&mut driver, ranks, is_p2p, payload_bytes)?;

        // Local deterministic FP32 rank-order 0..P-1 reduction.
        unsafe {
            self.launch_prefill_reduce_on_streams(
                prefill,
                dtype,
                count_u32,
                (device_ptrs, device_ptrs),
                ReduceWriteMode::OverwriteDst,
                &stream_refs,
            )?;
        }
        for (rank, &stream) in stream_refs.iter().enumerate() {
            self.contexts[rank].event_record(&self.done_events[slot][rank], stream)?;
        }
        Ok(())
    }

    fn barrier_ops(
        &self,
        visit: BarrierVisit,
        rank: usize,
        slot: usize,
        sub: usize,
        epoch: u32,
    ) -> impl Iterator<Item = (BatchOpKind, u64, u32)> + '_ {
        visit.commands(self.ranks(), rank).map(move |(op, owner)| {
            (op, self.flag_dev_ptr(rank, slot, sub, owner), epoch)
        })
    }

    fn build_barrier_ops(
        &self,
        rank: usize,
        slot: usize,
        sub: usize,
        epoch: u32,
    ) -> Vec<(BatchOpKind, u64, u32)> {
        self.barrier_ops(BarrierVisit::PublishAndConsume, rank, slot, sub, epoch).collect()
    }

    fn launch_copy_on_stream_ref(
        &self,
        ctx_guard: &PeerContextGuard<'_>,
        rank: usize,
        dst: u64,
        src: u64,
        payload_bytes: usize,
        stream: PeerStreamRef,
    ) -> Result<(), CollectiveError> {
        let mut p_dst = dst;
        let mut p_src = src;
        if payload_bytes.is_multiple_of(16) && dst.is_multiple_of(16) && src.is_multiple_of(16) {
            let mut p_count = u32::try_from(payload_bytes / 16)
                .map_err(|_| CollectiveError::CountOverflow { count: payload_bytes / 16 })?;
            let mut params: [*mut c_void; 3] = [
                (&mut p_dst as *mut u64).cast(),
                (&mut p_src as *mut u64).cast(),
                (&mut p_count as *mut u32).cast(),
            ];
            unsafe {
                ctx_guard.launch_kernel(
                    &self.kernels[rank].copy_v4_u32,
                    grid_for(p_count),
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )?;
            }
        } else {
            let mut p_count = u32::try_from(payload_bytes / 2)
                .map_err(|_| CollectiveError::CountOverflow { count: payload_bytes / 2 })?;
            let mut params: [*mut c_void; 3] = [
                (&mut p_dst as *mut u64).cast(),
                (&mut p_src as *mut u64).cast(),
                (&mut p_count as *mut u32).cast(),
            ];
            unsafe {
                ctx_guard.launch_kernel(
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
        self.retire_stream_slot(sub)?;
        // Drop old staging after drain before allocating replacement to avoid 2x peak memory.
        self.stream_prefill[sub] = None;
        let allocate_host_stage = !matches!(self.transport, CollectiveTransport::DirectP2p { .. });
        self.stream_prefill[sub] = Some(PrefillStaging::allocate(
            &self.contexts,
            bytes,
            allocate_host_stage,
        )?);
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
    unsafe fn launch_reduce_2_func_on_stream(
        ctx_guard: &PeerContextGuard<'_>,
        func: &PeerFunction,
        addrs: [u64; 3],
        launch_count: u32,
        mode_code: Option<u32>,
        stream: PeerStreamRef,
    ) -> Result<(), CollectiveError> {
        let [mut p_dst, mut p_s0, mut p_s1] = addrs;
        let mut p_count = launch_count;
        if let Some(mut p_mode) = mode_code {
            let mut params: [*mut c_void; 5] = [
                (&mut p_dst as *mut u64).cast(),
                (&mut p_s0 as *mut u64).cast(),
                (&mut p_s1 as *mut u64).cast(),
                (&mut p_count as *mut u32).cast(),
                (&mut p_mode as *mut u32).cast(),
            ];
            ctx_guard.launch_kernel(
                func,
                grid_for(launch_count),
                [BLOCK_THREADS, 1, 1],
                0,
                stream,
                &mut params,
            )?;
        } else {
            let mut params: [*mut c_void; 4] = [
                (&mut p_dst as *mut u64).cast(),
                (&mut p_s0 as *mut u64).cast(),
                (&mut p_s1 as *mut u64).cast(),
                (&mut p_count as *mut u32).cast(),
            ];
            ctx_guard.launch_kernel(
                func,
                grid_for(launch_count),
                [BLOCK_THREADS, 1, 1],
                0,
                stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    unsafe fn launch_reduce_2_plan_on_stream(
        ctx_guard: &PeerContextGuard<'_>,
        kernels: &CollectiveKernels,
        plan: ReduceDispatchPlan,
        addrs: [u64; 3],
        launch_count: u32,
        stream: PeerStreamRef,
    ) -> Result<(), CollectiveError> {
        let func = kernels.function(plan.kernel);
        unsafe {
            Self::launch_reduce_2_func_on_stream(
                ctx_guard,
                &func,
                addrs,
                launch_count,
                plan.mode_code,
                stream,
            )
        }
    }

    fn make_pack_f32_to_bf16_op(
        module: Arc<PeerModule>,
        kernels: &CollectiveKernels,
        plan: PackF32ToBf16Plan,
    ) -> DirectExternalOp {
        let func = if plan.use_v4 {
            kernels.copy_f32_to_bf16_v4
        } else {
            kernels.copy_f32_to_bf16
        };
        let mut param_bytes = Vec::with_capacity(20);
        param_bytes.extend_from_slice(&plan.dst_bf16.to_le_bytes());
        param_bytes.extend_from_slice(&plan.src_f32.to_le_bytes());
        param_bytes.extend_from_slice(&plan.launch_count.to_le_bytes());
        // SAFETY: `func` belongs to `module` (retained via `Arc`), ABI is
        // `(u64 dst_bf16, u64 src_f32, u32 count)`, and buffers outlive replay.
        unsafe {
            DirectExternalOp::kernel(
                func,
                module,
                grid_for(plan.launch_count),
                [BLOCK_THREADS, 1, 1],
                0,
                param_bytes,
                vec![0, 8, 16],
            )
        }
    }

    fn make_reduce_2_op(
        module: Arc<PeerModule>,
        kernels: &CollectiveKernels,
        plan: ReduceDispatchPlan,
        dst: u64,
        s0: u64,
        s1: u64,
        launch_count: u32,
    ) -> DirectExternalOp {
        let func = kernels.function(plan.kernel);
        let (param_bytes, offsets) = if let Some(mode_code) = plan.mode_code {
            let mut pb = Vec::with_capacity(32);
            pb.extend_from_slice(&dst.to_le_bytes());
            pb.extend_from_slice(&s0.to_le_bytes());
            pb.extend_from_slice(&s1.to_le_bytes());
            pb.extend_from_slice(&launch_count.to_le_bytes());
            pb.extend_from_slice(&mode_code.to_le_bytes());
            (pb, vec![0, 8, 16, 24, 28])
        } else {
            let mut pb = Vec::with_capacity(28);
            pb.extend_from_slice(&dst.to_le_bytes());
            pb.extend_from_slice(&s0.to_le_bytes());
            pb.extend_from_slice(&s1.to_le_bytes());
            pb.extend_from_slice(&launch_count.to_le_bytes());
            (pb, vec![0, 8, 16, 24])
        };
        // SAFETY: `func` belongs to `module` (retained via `Arc`), ABI matches
        // `(u64 dst, u64 s0, u64 s1, u32 count[, u32 mode])`.
        unsafe {
            DirectExternalOp::kernel(
                func,
                module,
                grid_for(launch_count),
                [BLOCK_THREADS, 1, 1],
                0,
                param_bytes,
                offsets,
            )
        }
    }

    fn make_reduce_n_op(
        module: Arc<PeerModule>,
        kernels: &CollectiveKernels,
        plan: ReduceDispatchPlan,
        launch: ReduceNLaunch,
    ) -> DirectExternalOp {
        let func = kernels.function(plan.kernel);
        let (param_bytes, offsets) = launch.encode_kernel_params(plan.mode_code);
        // SAFETY: `func` belongs to `module` (retained via `Arc`), ABI matches
        // `(u64 dst, u64 local_src, u64 peer_table, u32 local_rank, u32 ranks, u32 count[, u32 mode])`.
        unsafe {
            DirectExternalOp::kernel(
                func,
                module,
                grid_for(launch.count),
                [BLOCK_THREADS, 1, 1],
                0,
                param_bytes,
                offsets,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_reduce_2_on_stream(
        ctx_guard: &PeerContextGuard<'_>,
        kernels: &CollectiveKernels,
        dtype: CollectiveDType,
        res_ptr: u64,
        s0: u64,
        s1: u64,
        count_u32: u32,
        mode: ReduceWriteMode,
        stream: PeerStreamRef,
    ) -> Result<(), CollectiveError> {
        let (func, mode_code) = if dtype == CollectiveDType::F32 {
            let plan = plan_reduce_dispatch(CollectiveWirePrecision::ExactF32, 2, false, mode);
            (kernels.function(plan.kernel), plan.mode_code)
        } else {
            let func = if mode.is_overwrite() {
                kernels.reduce_2(dtype)
            } else {
                kernels.reduce_add_2(dtype)
            };
            (func, None)
        };
        unsafe {
            Self::launch_reduce_2_func_on_stream(
                ctx_guard,
                &func,
                [res_ptr, s0, s1],
                count_u32,
                mode_code,
                stream,
            )
        }
    }

    unsafe fn launch_reduce_n_on_stream(
        ctx_guard: &PeerContextGuard<'_>,
        kernels: &CollectiveKernels,
        dtype: CollectiveDType,
        launch: ReduceNLaunch,
        mode: ReduceWriteMode,
        stream: PeerStreamRef,
    ) -> Result<(), CollectiveError> {
        let ranks = launch.ranks as usize;
        let (func, mode_code) = if dtype == CollectiveDType::F32 {
            let plan = plan_reduce_dispatch(CollectiveWirePrecision::ExactF32, ranks, false, mode);
            (kernels.function(plan.kernel), plan.mode_code)
        } else {
            let func = if mode.is_overwrite() {
                kernels.reduce_n(dtype)
            } else {
                kernels.reduce_add_n(dtype)
            };
            (func, None)
        };
        launch.with_kernel_params(mode_code, |params| {
            ctx_guard.launch_kernel(
                &func,
                grid_for(launch.count),
                [BLOCK_THREADS, 1, 1],
                0,
                stream,
                params,
            )
        })?;
        Ok(())
    }

    pub unsafe fn all_reduce_add_residual_on_streams(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        residual_ptrs: &[u64],
        streams: &[*mut c_void],
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        unsafe {
            self.all_reduce_on_streams_with_mode(
                dtype,
                count,
                partial_ptrs,
                residual_ptrs,
                streams,
                ReduceWriteMode::AddResidual,
            )
        }
    }

    /// Stream-ordered AllReduce writing to `dst_ptrs` according to `mode`.
    ///
    /// # Safety
    /// Same safety contract as [`Self::all_reduce_add_residual_on_streams`].
    pub unsafe fn all_reduce_on_streams_with_mode(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        dst_ptrs: &[u64],
        streams: &[*mut c_void],
        mode: ReduceWriteMode,
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        let bytes = dtype.payload_bytes(count).ok_or(CollectiveError::CountOverflow { count })?;
        let exchange = CudaExchange::for_capacity(bytes as u64, self.max_low_latency_bytes as u64);
        self.reserve_stream_exchange(exchange, bytes, 0)?;
        unsafe {
            self.issue_stream_exchange(exchange, dtype, count, partial_ptrs, dst_ptrs, streams, mode)
        }
    }

    pub fn stream_quarantined(&self) -> bool {
        self.stream_slots.has_any_quarantined()
    }

    /// Commit the maximum simultaneously live DMA staging for an unopened
    /// stream. Decoder steps may start in either phase, and the two widths
    /// share storage. Never retire or replace slots already in use here.
    /// Return the usable capacity shared by both slots after rounding.
    pub fn reserve_opening_bulk(&mut self, bytes: usize) -> Result<usize, CollectiveError> {
        self.require_unreserved_opening()?;
        let allocate_host_stage = !matches!(self.transport, CollectiveTransport::DirectP2p { .. });
        self.stream_prefill = opening_slots(|| {
            PrefillStaging::allocate(&self.contexts, bytes, allocate_host_stage)
        })?;
        let [Some(first), Some(second)] = &self.stream_prefill else {
            unreachable!("opening_slots installs the whole pair")
        };
        Ok(first.capacity_bytes.min(second.capacity_bytes))
    }

    fn require_idle_streams(&self) -> Result<(), CollectiveError> {
        if self.stream_slots.slots.iter().all(|slot| matches!(slot, StreamSlot::Idle)) {
            Ok(())
        } else {
            Err(CollectiveError::InvalidFlight)
        }
    }

    pub(crate) fn require_unreserved_opening(&self) -> Result<(), CollectiveError> {
        if self.stream_prefill.iter().any(Option::is_some) {
            return Err(CollectiveError::InvalidFlight);
        }
        self.require_idle_streams()
    }

    /// Every measured ticket has retired. Probe payloads are not a reservation
    /// for serving, whose maximum payload and admission budget are still unknown.
    pub(crate) fn release_probe_backing(&mut self) -> Result<(), CollectiveError> {
        self.require_idle_streams()?;
        self.stream_prefill = std::array::from_fn(|_| None);
        Ok(())
    }

    /// Back one selected exchange at its future position without advancing
    /// the stream or enqueueing work. The coordinator retains exclusive
    /// access until all admitted exchanges are issued in the same order.
    pub fn reserve_stream_exchange(
        &mut self,
        exchange: CudaExchange,
        bytes: usize,
        offset: usize,
    ) -> Result<(), CollectiveError> {
        let sub = (self.stream_slots.next_sub() + offset % PING_PONG_SUBSLOTS) % PING_PONG_SUBSLOTS;
        self.stream_slots.check_usable(sub)?;
        match exchange {
            CudaExchange::Staged if bytes > self.max_low_latency_bytes => {
                Err(CollectiveError::DecodePayloadTooLarge {
                    bytes,
                    max: self.max_low_latency_bytes,
                })
            }
            CudaExchange::Staged => Ok(()),
            CudaExchange::Bulk => self.ensure_stream_prefill_staging(sub, bytes),
        }
    }

    /// Issue the selected exchange. A missing staging slot is an error.
    ///
    /// # Safety
    /// Same safety contract as [`Self::all_reduce_add_residual_on_streams`].
    pub unsafe fn issue_stream_exchange(
        &mut self,
        exchange: CudaExchange,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        dst_ptrs: &[u64],
        streams: &[*mut c_void],
        mode: ReduceWriteMode,
    ) -> Result<StreamCollectiveTicket, CollectiveError> {
        if exchange == CudaExchange::Staged {
            let bytes = dtype.payload_bytes(count).ok_or(CollectiveError::CountOverflow { count })?;
            if bytes > self.max_low_latency_bytes {
                return Err(CollectiveError::DecodePayloadTooLarge { bytes, max: self.max_low_latency_bytes });
            }
        }
        let ranks = self.ranks();
        if streams.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: streams.len(),
            });
        }
        // SAFETY: this operation requires valid native streams in rank order.
        let stream_refs = unsafe { PeerStreamRef::from_raw_slice(streams) };
        let sub = self.stream_slots.next_sub();
        self.stream_slots.check_usable(sub)?;
        let outcome = self.enqueue_reduce_add_residual(
            exchange,
            sub,
            dtype,
            count,
            partial_ptrs,
            dst_ptrs,
            stream_refs,
            mode,
        );
        let contexts = &self.contexts;
        self.stream_slots.finish_or_drain(
            self.group_id,
            sub,
            ranks,
            exchange,
            outcome,
            |rank| contexts[rank].stream_synchronize(stream_refs[rank]),
        )
    }

    /// Only the issue that last recorded this slot's events may wait.
    pub fn wait_stream_collective(
        &mut self,
        ticket: StreamCollectiveTicket,
    ) -> Result<(), CollectiveError> {
        let (contexts, done) = (&self.contexts, &self.stream_prefill_done);
        self.stream_slots.wait(self.group_id, ticket, |sub, exchange| {
            let poll_budget = (exchange == CudaExchange::Staged).then_some(STAGED_EVENT_POLL_BUDGET);
            Self::wait_stream_events(contexts, done, sub, poll_budget)
        })
    }

    fn retire_stream_slot(&mut self, sub: usize) -> Result<(), CollectiveError> {
        let (contexts, done) = (&self.contexts, &self.stream_prefill_done);
        self.stream_slots.retire(sub, |sub| {
            Self::wait_stream_events(contexts, done, sub, None)
        })
    }

    fn wait_stream_events(
        contexts: &[PeerContext],
        done: &[[PeerEvent; PING_PONG_SUBSLOTS]],
        sub: usize,
        poll_budget: Option<std::time::Duration>,
    ) -> Result<(), CollectiveError> {
        let mut ctx_guard: Option<PeerContextGuard<'_>> = None;
        settle_rank_events(
            &mut ctx_guard,
            contexts.len(),
            poll_budget,
            |guard, rank| match guard {
                Some(active) => active.switch_to(&contexts[rank]),
                None => {
                    *guard = Some(contexts[rank].enter()?);
                    Ok(())
                }
            },
            |guard, rank| {
                guard
                    .as_ref()
                    .expect("rank context activated before event query")
                    .event_query(&done[rank][sub])
            },
            |guard, rank| {
                guard
                    .as_ref()
                    .expect("rank context activated before blocking event wait")
                    .event_synchronize(&done[rank][sub])
            },
        )
        .map_err(CollectiveError::from)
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
            self.argmax_pending[rank].store(true, std::sync::atomic::Ordering::Release);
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
                self.argmax_pending[rank].store(false, std::sync::atomic::Ordering::Release);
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
        exchange: CudaExchange,
        sub: usize,
        dtype: CollectiveDType,
        count: usize,
        partial_ptrs: &[u64],
        residual_ptrs: &[u64],
        streams: &[PeerStreamRef],
        mode: ReduceWriteMode,
    ) -> Result<u64, CollectiveError> {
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
        self.stream_epoch = self.stream_epoch.checked_add(1).expect("stream issue epoch exhausted");
        let epoch = self.stream_epoch as u32;

        // Mapped and empty commands record the same events as bulk DMA.
        // Order every old reader before any replacement event or write.
        if self.stream_slots.pending(sub) && (payload_bytes == 0 || exchange == CudaExchange::Staged) {
            let mut ctx_guard = self.contexts[0].enter()?;
            wait_for_stream_readers(ranks, |rank, peer| {
                ctx_guard.switch_to(&self.contexts[rank])?;
                ctx_guard.stream_wait_event(
                    streams[rank],
                    &self.stream_prefill_done[peer][sub],
                )?;
                Ok(())
            })?;
        }

        if payload_bytes == 0 {
            let mut ctx_guard = self.contexts[0].enter()?;
            for (rank, &stream) in streams.iter().enumerate() {
                ctx_guard.switch_to(&self.contexts[rank])?;
                ctx_guard.event_record(&self.stream_prefill_done[rank][sub], stream)?;
            }
            return Ok(self.stream_epoch);
        }

        if exchange == CudaExchange::Staged {
            self.enqueue_staged_sum(
                self.stream_slot, sub, epoch, dtype, count_u32, payload_bytes,
                partial_ptrs, residual_ptrs, mode,
                |rank| (streams[rank], &self.stream_prefill_done[rank][sub]),
            )?;
            return Ok(self.stream_epoch);
        }

        // High-bandwidth prefill path (> 128 KB): 2-way ping-pong async DMA
        // with GPU-side event waits (ZERO host sync per layer).
        if self.stream_prefill[sub].as_ref().is_none_or(|slot| slot.capacity_bytes < payload_bytes) {
            return Err(CollectiveError::InvalidShape(format!(
                "unreserved stream DMA slot {sub} for {payload_bytes} bytes"
            )));
        }
        let is_p2p = matches!(self.transport, CollectiveTransport::DirectP2p { .. });
        let reusing_sub = self.stream_slots.pending(sub);
        let prefill = self.stream_prefill[sub]
            .as_ref()
            .expect("stream prefill staging allocated");

        let mut driver = CudaPrefillExchangeDriver {
            contexts: &self.contexts,
            kernels: &self.kernels,
            prefill,
            src_ptrs: partial_ptrs,
            streams,
            stream_prefill_done: Some(&self.stream_prefill_done),
        };
        execute_stream_prefill_collective(
            &mut driver,
            ranks,
            sub,
            reusing_sub,
            is_p2p,
            dtype,
            count_u32,
            payload_bytes,
            partial_ptrs,
            residual_ptrs,
            mode,
        )?;
        Ok(self.stream_epoch)
    }

    /// Build a reusable CUDA Graph capturing `steps_per_graph` low-latency
    /// `AllReduce(SUM)` steps across all `P` ranks and all ring slots.
    pub fn build_low_latency_graph(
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
        if payload_bytes > self.max_low_latency_bytes {
            return Err(CollectiveError::DecodePayloadTooLarge {
                bytes: payload_bytes,
                max: self.max_low_latency_bytes,
            });
        }

        let slots = self.ring.slot_count();
        if !self.uses_graph_batch_mem_op() {
            return Err(CollectiveError::Backend(
                "build_low_latency_graph requires CUDA BatchMemOp support; HostSyncMode::CudaEvent graph capture is forbidden because partial rank launch failure cannot unblock waited peer events".into(),
            ));
        }
        let sync_mode = HostSyncMode::BatchMemOp;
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
                        let mut p_cnt = u32::try_from(payload_bytes / 16)
                            .map_err(|_| CollectiveError::CountOverflow { count: payload_bytes / 16 })?;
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
                        let mut p_cnt = u32::try_from(payload_bytes / 2)
                            .map_err(|_| CollectiveError::CountOverflow { count: payload_bytes / 2 })?;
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

                    // 2. Barrier node (`BatchMemOp` required by construction).
                    let ops = self.build_barrier_ops(rank, slot, sub, 0);
                    let node = graph.add_batch_mem_op_node(&ops)?;
                    rank_mem_nodes.push(node);
                    node_count += 1;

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
                        let func = self.kernels[rank].reduce_n(dtype);
                        let launch = ReduceNLaunch {
                            dst: local_buf,
                            local_src: local_buf,
                            table,
                            local_rank: rank as u32,
                            ranks: ranks as u32,
                            count: count_u32,
                        };
                        launch.with_kernel_params(None, |params| unsafe {
                            graph.add_kernel_node(
                                &func,
                                grid_for(count_u32),
                                [BLOCK_THREADS, 1, 1],
                                0,
                                params,
                            )
                        })?;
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
            group_id: self.group_id,
            ranks,
            dtype,
            count,
            steps_per_graph,
            nodes_per_rank,
            sync_mode,
            _graphs: all_graphs,
            execs: all_execs,
            mem_op_nodes: all_mem_op_nodes,
        })
    }

    /// Launch one replay of `graph` on the next ring slot, updating `BatchMemOp`
    /// epoch parameters in place via `cuGraphExecBatchMemOpNodeSetParams`.
    pub fn launch_low_latency_graph(
        &mut self,
        graph: &CudaCollectiveGraph,
    ) -> Result<CommittedFlight, CollectiveError> {
        if self.poisoned {
            return Err(CollectiveError::Backend(
                "collective group is poisoned after a partial multi-rank submit failure".into(),
            ));
        }
        let ranks = self.ranks();
        if graph.group_id != self.group_id || graph.ranks != ranks {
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
        let launch_res: Result<(), CollectiveError> = (|| {
            for rank in 0..ranks {
                let mem_nodes = &graph.mem_op_nodes[slot][rank];
                for (step_idx, &node) in mem_nodes.iter().enumerate() {
                    let sub = step_idx % PING_PONG_SUBSLOTS;
                    let epoch = flight.start_epoch.wrapping_add(step_idx as u32);
                    let ops = self.build_barrier_ops(rank, slot, sub, epoch);
                    graph.execs[slot][rank].set_batch_mem_op_node(node, &ops)?;
                }
            }
            launch_low_latency_graph_ranks_with_cleanup(
                ranks,
                |rank| {
                    graph.execs[slot][rank].launch(&self.streams[rank])?;
                    Ok(())
                },
                |rank| {
                    self.contexts[rank]
                        .event_record(&self.done_events[slot][rank], &self.streams[rank])?;
                    Ok(())
                },
                |launched_ranks| {
                    if graph.sync_mode == HostSyncMode::BatchMemOp {
                        if let Some(flags) = self.epoch_flags.as_ref() {
                            unsafe {
                                release_unlaunched_graph_epoch_flags(
                                    flags.host_ptr(),
                                    slot,
                                    ranks,
                                    launched_ranks,
                                    flight.start_epoch,
                                    graph.steps_per_graph,
                                );
                            }
                        }
                    }
                },
                |rank| {
                    let _ = self.contexts[rank].stream_synchronize(&self.streams[rank]);
                },
            )
        })();
        if let Err(e) = launch_res {
            self.poisoned = true;
            return Err(e);
        }
        Ok(flight)
    }
    /// True iff this CUDA group supports whole-step `DirectGraph` embedded
    /// collectives (`HostStaged` + `BatchMemOp` OR `DirectP2p` + `BatchMemOp`).
    pub fn supports_whole_step_graph(&self) -> bool {
        self.batch_mem_op_supported
            && self.graph_sync_mode == HostSyncMode::BatchMemOp
            && matches!(
                self.transport,
                CollectiveTransport::HostStaged {
                    sync: HostSyncMode::BatchMemOp,
                } | CollectiveTransport::DirectP2p { .. }
            )
    }

    /// Whether the prepared flight reads remote peer memory directly.
    pub fn whole_step_quarantined(&self) -> bool {
        self.whole_step.controller.is_quarantined()
    }

    pub fn whole_step_uses_p2p(&self) -> bool {
        matches!(self.transport, CollectiveTransport::DirectP2p { .. })
            && self.whole_step.staging.is_none()
    }

    fn bump_pipelined_prefill_generation(&mut self) {
        self.pipelined_prefill_generation = self
            .pipelined_prefill_generation
            .checked_add(1)
            .expect("pipelined prefill generation overflow");
        if let Some(st) = self.pipelined_prefill.staging_mut() {
            st.generation = self.pipelined_prefill_generation;
        }
    }

    fn ensure_whole_step_start_gate(&mut self) -> Result<(), CollectiveError> {
        if self.whole_step.start_gate.is_none() {
            self.whole_step.bump_layout_generation();
            self.bump_pipelined_prefill_generation();
            let ranks = self.ranks();
            let mapped = self.contexts[0].alloc_portable_mapped(EPOCH_WORD_STRIDE)?;
            let mut dev_ptrs = Vec::with_capacity(ranks);
            for ctx in &self.contexts {
                dev_ptrs.push(mapped.device_pointer_for(ctx)?);
            }
            self.whole_step.start_gate = Some(mapped);
            self.whole_step.start_gate_dev_ptrs = dev_ptrs;
        }
        Ok(())
    }

    fn verify_whole_step_start_gate_zero(&self) -> Result<(), CollectiveError> {
        let start_gate = self.whole_step.start_gate.as_ref().ok_or_else(|| {
            CollectiveError::Backend(
                "whole-step start_gate missing during prepare_whole_step".into(),
            )
        })?;
        let start_gate_val = unsafe { read_atomic_u32(start_gate.host_ptr(), 0) };
        if start_gate_val != 0 {
            return Err(CollectiveError::Backend(format!(
                "whole-step start_gate must be 0 before prepare_whole_step (got {start_gate_val})"
            )));
        }
        Ok(())
    }

    /// True iff this CUDA group supports CUDA-graphed Copy-Engine pipelined
    /// prefill (`P == 2`, `BatchMemOp` supported, and not quarantined).
    pub fn supports_pipelined_prefill_whole_step(&self) -> bool {
        self.ranks() == 2
            && self.batch_mem_op_supported
            && !self.whole_step.controller.is_quarantined()
            && !self.pipelined_prefill.is_quarantined()
    }

    /// Recommended chunk count (`1..=PREFILL_PIPE_MAX_CHUNKS`) for `wire_bytes`.
    pub fn pipelined_prefill_chunk_count(wire_bytes: usize, two_microbatch: bool) -> usize {
        let cap = if two_microbatch {
            PREFILL_PIPE_TWO_MICROBATCH_CHUNKS
        } else {
            PREFILL_PIPE_MAX_CHUNKS
        };
        prefill_pipe_chunks_with_cap(wire_bytes, cap).len()
    }

    /// Prepare the abortable start/commit gate, per-barrier
    /// `pipelined_dag_flags`, and ping-pong DMA buffers for CUDA-graphed
    /// Copy-Engine pipelined prefill.
    pub fn prepare_whole_step_pipelined(
        &mut self,
        num_barriers: usize,
        wire_bytes: usize,
        num_chunks: usize,
    ) -> Result<WholeStepGate, CollectiveError> {
        let ranks = self.ranks();
        if ranks != 2 {
            return Err(CollectiveError::Backend(
                "prepare_whole_step_pipelined requires P == 2".into(),
            ));
        }
        if !self.batch_mem_op_supported {
            return Err(CollectiveError::Backend(
                "prepare_whole_step_pipelined requires CUDA BatchMemOp support".into(),
            ));
        }
        if self.pipelined_prefill.is_quarantined()
            || self.whole_step.controller.is_quarantined()
        {
            return Err(CollectiveError::SlotQuarantined { slot: 0 });
        }
        if self.pipelined_prefill.has_active_sub() {
            return Err(CollectiveError::Backend(
                "cannot prepare pipelined whole-step prefill while stream sub-slots are in use"
                    .into(),
            ));
        }
        if num_chunks == 0 || num_chunks > PREFILL_PIPE_CHUNKS {
            return Err(CollectiveError::InvalidShape(format!(
                "prepare_whole_step_pipelined num_chunks {num_chunks} must be in 1..={PREFILL_PIPE_CHUNKS}"
            )));
        }
        let current_cap = self
            .pipelined_dag_flags
            .as_ref()
            .map_or(0, |f| f.capacity_barriers);
        let grow_flags = PipelinedDagFlagLayout::plan(ranks, num_barriers, current_cap)?;
        let _ = checked_align_up(wire_bytes.max(64), 64).ok_or_else(|| {
            CollectiveError::InvalidShape(format!(
                "prepare_whole_step_pipelined wire_bytes {wire_bytes} overflows alignment"
            ))
        })?;

        let gate = self.whole_step.controller.begin(num_barriers)?;
        let setup_res = (|| -> Result<(), CollectiveError> {
            self.ensure_whole_step_start_gate()?;
            if let Some((cap, total_bytes)) = grow_flags {
                self.bump_pipelined_prefill_generation();
                self.pipelined_dag_flags = None;
                let mapped = self.contexts[0].alloc_portable_mapped(total_bytes)?;
                let mut dev_ptrs = Vec::with_capacity(ranks);
                for ctx in &self.contexts {
                    dev_ptrs.push(mapped.device_pointer_for(ctx)?);
                }
                self.pipelined_dag_flags = Some(PipelinedDagFlags {
                    mapped,
                    dev_ptrs,
                    capacity_barriers: cap,
                });
            }
            self.ensure_pipelined_prefill(wire_bytes)?;
            self.verify_whole_step_start_gate_zero()?;
            if let Some(pflags) = &self.pipelined_dag_flags {
                unsafe { zero_pipelined_used_flags(pflags.mapped.host_ptr(), num_barriers, ranks) };
            }
            self.pipelined_prefill.begin_whole_step(PipelinedFlightFlags {
                num_barriers,
                num_chunks,
            })?;
            Ok(())
        })();

        if let Err(e) = setup_res {
            self.pipelined_prefill.cancel_whole_step();
            self.whole_step.controller.cancel_begin(gate);
            return Err(e);
        }

        self.whole_step.issued_control_uploads.clear();
        self.whole_step.issued_control_uploads.resize(ranks, None);
        Ok(gate)
    }

    /// Current `(generation, stride_bytes, flags_ptr, start_gate_ptr)` tuple
    /// for `rank`, invalidating cached `CompiledWholePrefill` graphs whenever
    /// staging or flag backings are reallocated.
    pub fn pipelined_prefill_whole_step_addrs(&self, rank: usize) -> Option<(u64, u64, u64, u64)> {
        let st = self.pipelined_prefill.staging()?;
        let pflags = self.pipelined_dag_flags.as_ref()?;
        Some((
            st.generation,
            st.stride_bytes as u64,
            *pflags.dev_ptrs.get(rank)?,
            *self.whole_step.start_gate_dev_ptrs.get(rank)?,
        ))
    }

    /// Build the structured Copy-Engine TX/RX + compute reduction DAG
    /// operations for barrier `barrier_idx` on `rank`.
    #[allow(clippy::too_many_arguments)]
    pub fn pipelined_all_reduce_dag_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        sub: usize,
        prev_barrier_on_sub: Option<usize>,
        elem_count: usize,
        partial_ptr: u64,
        dst_ptr: u64,
        num_chunks: usize,
        mode: ReduceWriteMode,
    ) -> Result<PipelinedAllReduceDagOps, CollectiveError> {
        let ranks = self.ranks();
        if self.whole_step.controller.is_quarantined()
            || self.pipelined_prefill.is_quarantined()
        {
            return Err(CollectiveError::SlotQuarantined { slot: 0 });
        }
        let active_barriers = self
            .whole_step
            .controller
            .active_num_barriers()
            .ok_or(CollectiveError::InvalidFlight)?;
        let active_flags = self
            .pipelined_prefill
            .active_whole_step()
            .ok_or(CollectiveError::InvalidFlight)?;
        if barrier_idx >= active_barriers || barrier_idx >= active_flags.num_barriers {
            return Err(CollectiveError::InvalidShape(format!(
                "pipelined barrier_idx {barrier_idx} out of range (prepared={active_barriers})"
            )));
        }
        if num_chunks != active_flags.num_chunks {
            return Err(CollectiveError::InvalidShape(format!(
                "pipelined num_chunks {num_chunks} != prepared {}",
                active_flags.num_chunks
            )));
        }
        let st = self.pipelined_prefill.staging().ok_or_else(|| {
            CollectiveError::Backend("pipelined_prefill staging not prepared".into())
        })?;
        let pflags = self.pipelined_dag_flags.as_ref().ok_or_else(|| {
            CollectiveError::Backend("pipelined_dag_flags not prepared".into())
        })?;
        if barrier_idx >= pflags.capacity_barriers {
            return Err(CollectiveError::InvalidShape(format!(
                "pipelined barrier_idx {barrier_idx} exceeds flag capacity {}",
                pflags.capacity_barriers
            )));
        }
        let host_stage_ptrs = [
            st.host_stage[0].host_ptr() as usize,
            st.host_stage[1].host_ptr() as usize,
        ];
        let plan = plan_pipelined_all_reduce_dag(
            rank,
            ranks,
            barrier_idx,
            sub,
            prev_barrier_on_sub,
            elem_count,
            self.wire_precision,
            mode,
            partial_ptr,
            dst_ptr,
            host_stage_ptrs,
            st.stride_bytes,
            st.local_bf16[rank][sub].device_ptr(),
            st.peer_vram[rank][sub].device_ptr(),
            pflags.dev_ptrs[rank],
            num_chunks,
        )?;

        let module = self.kernels[rank].module();
        let pack_op = plan
            .pack
            .map(|p| Self::make_pack_f32_to_bf16_op(module.clone(), &self.kernels[rank], p));
        let tx_reuse_wait_op = plan.tx_reuse_wait_flag_dev_addr.map(|addr| unsafe {
            DirectExternalOp::batch_mem_op(vec![(BatchOpKind::WaitEq, addr, 1)])
        });
        let rx_done_write_op = unsafe {
            DirectExternalOp::batch_mem_op(vec![(BatchOpKind::Write, plan.rx_done_flag_dev_addr, 1)])
        };
        let reduce_op = Self::make_reduce_2_op(
            module,
            &self.kernels[rank],
            plan.reduce.dispatch,
            plan.reduce.addrs[0],
            plan.reduce.addrs[1],
            plan.reduce.addrs[2],
            plan.reduce.launch_count,
        );

        Ok(PipelinedAllReduceDagOps {
            pack_op,
            tx_reuse_wait_op,
            tx_chunks: plan.tx_chunks,
            rx_chunks: plan.rx_chunks,
            rx_done_write_op,
            reduce_op,
        })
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
            self.ensure_whole_step_start_gate()?;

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
                        let mapped = self.contexts[0].alloc_portable_mapped_write_combined(total_bytes)?;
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
                let peer_count = ranks - 1;
                let total_entries = ranks * PING_PONG_SUBSLOTS * peer_count;
                let table_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        ptr_tables.host_ptr().cast::<u64>(),
                        total_entries,
                    )
                };
                for rank in 0..ranks {
                    for sub in 0..PING_PONG_SUBSLOTS {
                        let row_start = (rank * PING_PONG_SUBSLOTS + sub) * peer_count;
                        let row = &mut table_slice[row_start..row_start + peer_count];
                        write_peer_table_row(row, rank, ranks, |peer| {
                            if used_p2p {
                                self.whole_step.staging_dev_ptrs[peer]
                                    + (sub * needed_stride) as u64
                            } else {
                                let off = (sub * ranks + peer) * needed_stride;
                                self.whole_step.staging_dev_ptrs[rank] + off as u64
                            }
                        })?;
                    }
                }
                self.whole_step.ptr_tables = Some(ptr_tables);
                self.whole_step.ptr_table_dev_ptrs = table_dev_ptrs;
            }

            // 4. Verify `start_gate == 0` and zero `flags[0..flags_capacity_barriers * P]`.
            self.verify_whole_step_start_gate_zero()?;
            if let Some(flags) = &self.whole_step.flags {
                let total_words = self
                    .whole_step
                    .flags_capacity_barriers
                    .checked_mul(ranks)
                    .ok_or_else(|| {
                        CollectiveError::InvalidShape(format!(
                            "whole-step flags capacity {} * {ranks} ranks overflows",
                            self.whole_step.flags_capacity_barriers
                        ))
                    })?;
                for idx in 0..total_words {
                    unsafe {
                        write_atomic_u32(
                            flags.host_ptr(),
                            idx,
                            0,
                            std::sync::atomic::Ordering::Relaxed,
                        )
                    };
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
        let ranks = self.ranks();
        if rank >= ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: rank,
            });
        }
        let addr = *self
            .whole_step
            .start_gate_dev_ptrs
            .get(rank)
            .ok_or_else(|| {
                CollectiveError::Backend("whole-step start_gate is not prepared".into())
            })?;
        let module = self.kernels[rank].module();
        let mut param_bytes = Vec::with_capacity(12);
        param_bytes.extend_from_slice(&addr.to_le_bytes());
        param_bytes.extend_from_slice(&1u32.to_le_bytes());
        // SAFETY: `wait_u32_eq` belongs to `module` (retained via `Arc`), ABI
        // is `(u64 addr, u32 val)`, and `start_gate` is a valid 64B-aligned
        // portable mapped allocation retained across Drop on quarantine.
        Ok(unsafe {
            DirectExternalOp::host_gated_kernel(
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
        let peer_count = ranks - 1;
        let idx = (rank * PING_PONG_SUBSLOTS + sub) * peer_count;
        self.whole_step.ptr_table_dev_ptrs[rank] + (idx * 8) as u64
    }

    /// Build the embedded collective ops (`dst += sum_r partial_r`) for `rank`
    /// at `barrier_idx`.
    pub fn barrier_all_reduce_add_residual_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        partial_ptr: u64,
        residual_ptr: u64,
    ) -> Result<Vec<DirectExternalOp>, CollectiveError> {
        self.barrier_all_reduce_ops(
            rank,
            barrier_idx,
            elem_count,
            partial_ptr,
            residual_ptr,
            ReduceWriteMode::AddResidual,
        )
    }

    /// Build the embedded collective ops (`dst = sum_r partial_r`, pure
    /// overwrite without reading old `dst`) for `rank` at `barrier_idx`.
    pub fn barrier_all_reduce_store_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        partial_ptr: u64,
        dst_ptr: u64,
    ) -> Result<Vec<DirectExternalOp>, CollectiveError> {
        self.barrier_all_reduce_ops(
            rank,
            barrier_idx,
            elem_count,
            partial_ptr,
            dst_ptr,
            ReduceWriteMode::OverwriteDst,
        )
    }

    /// Build the embedded collective ops for `rank` at `barrier_idx`, honoring
    /// `self.wire_precision` (`ExactF32` exact route or explicitly admitted
    /// `LossyBf16` wire compression), `self.transport` (`HostStaged` or
    /// `DirectP2p` peer VRAM staging), and `mode` (`AddResidual`,
    /// `OverwriteDst`, `AddResidualRounded`, or `OverwriteDstRounded`).
    pub fn barrier_all_reduce_ops(
        &self,
        rank: usize,
        barrier_idx: usize,
        elem_count: usize,
        partial_ptr: u64,
        dst_ptr: u64,
        mode: ReduceWriteMode,
    ) -> Result<Vec<DirectExternalOp>, CollectiveError> {
        let ranks = self.ranks();
        self.whole_step.validate_barrier_all_reduce(
            ranks,
            rank,
            barrier_idx,
            elem_count,
            self.wire_precision,
        )?;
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
        // `copy -> bar.sync -> sys-release flag / sys-acquire spin -> bar.sync -> reduce(+add|store)`.
        // Collapses 3 graph nodes (including `BatchMemOp`) into 1 pure kernel
        // node, unlocking CUDA hardware graph launch and eliminating inter-kernel gaps.
        if ranks == 2
            && elem_count <= 16384
            && elem_count.is_multiple_of(4)
            && partial_ptr.is_multiple_of(16)
            && dst_ptr.is_multiple_of(16)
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
                let plan = plan_fused_1cta_dispatch(self.wire_precision, mode);
                let mode_u32 = plan.mode_code.ok_or_else(|| {
                    CollectiveError::Backend("fused 1-CTA dispatch missing p_mode".into())
                })?;
                let mut param_bytes = Vec::with_capacity(56);
                param_bytes.extend_from_slice(&dst_ptr.to_le_bytes());
                param_bytes.extend_from_slice(&partial_ptr.to_le_bytes());
                param_bytes.extend_from_slice(&stage_dst.to_le_bytes());
                param_bytes.extend_from_slice(&peer_stage.to_le_bytes());
                param_bytes.extend_from_slice(&own_flag.to_le_bytes());
                param_bytes.extend_from_slice(&peer_flag.to_le_bytes());
                param_bytes.extend_from_slice(&count_v4.to_le_bytes());
                param_bytes.extend_from_slice(&mode_u32.to_le_bytes());
                let func = self.kernels[rank].function(plan.kernel);
                // SAFETY: `func` belongs to `module` (retained via `Arc`), ABI
                // matches `(dst, partial, own_stage, peer_stage, own_flag, peer_flag, count_v4, mode)`,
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
                        vec![0, 8, 16, 24, 32, 40, 48, 52],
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
                    let cnt = u32::try_from(payload_bytes / 16)
                        .map_err(|_| CollectiveError::CountOverflow { count: payload_bytes / 16 })?;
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
                    let cnt = u32::try_from(payload_bytes / 2)
                        .map_err(|_| CollectiveError::CountOverflow { count: payload_bytes / 2 })?;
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
                let pack = plan_pack_f32_to_bf16(stage_dst, partial_ptr, elem_count)?;
                Self::make_pack_f32_to_bf16_op(module.clone(), &self.kernels[rank], pack)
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

        // 3. Deterministic FP32 rank-order `0..P-1` reduce (add-residual or
        //    pure overwrite, with optional activation rounding). For `P == 2`,
        //    read own rank's partial directly from local VRAM (cutting PCIe
        //    read traffic by 50%) and use 16-byte vectorized loads/stores when aligned.
        let reduce_op = if ranks == 2 {
            let peer_ptr = self.whole_step_stage_dev_ptr(rank, sub, 1 - rank);
            let plan = plan_p2_reduce2(
                self.wire_precision,
                rank,
                partial_ptr,
                peer_ptr,
                dst_ptr,
                elem_count,
                mode,
            )?;
            Self::make_reduce_2_op(
                module,
                &self.kernels[rank],
                plan.dispatch,
                plan.addrs[0],
                plan.addrs[1],
                plan.addrs[2],
                plan.launch_count,
            )
        } else {
            let table = self.whole_step_ptr_table_dev_ptr(rank, sub);
            let plan = plan_reduce_dispatch(self.wire_precision, ranks, false, mode);
            Self::make_reduce_n_op(
                module,
                &self.kernels[rank],
                plan,
                ReduceNLaunch {
                    dst: dst_ptr,
                    local_src: partial_ptr,
                    table,
                    local_rank: rank as u32,
                    ranks: ranks as u32,
                    count: count_u32,
                },
            )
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
                if self.pipelined_prefill.active_whole_step().is_some() {
                    if let Some(pflags) = &self.pipelined_dag_flags {
                        unsafe {
                            set_pipelined_flags_for_ranks(
                                pflags.mapped.host_ptr(),
                                owner_barriers,
                                ranks,
                                not_submitted_ranks,
                                1,
                            );
                        }
                    }
                } else if let Some(flags) = &self.whole_step.flags {
                    for b in 0..owner_barriers {
                        for &r in not_submitted_ranks {
                            let idx = b * ranks + r;
                            unsafe {
                                write_atomic_u32(
                                    flags.host_ptr(),
                                    idx,
                                    1,
                                    std::sync::atomic::Ordering::Release,
                                )
                            };
                        }
                    }
                }
                if let Some(sg) = &self.whole_step.start_gate {
                    unsafe {
                        write_atomic_u32(
                            sg.host_ptr(),
                            0,
                            1,
                            std::sync::atomic::Ordering::Release,
                        )
                    };
                }
            }
            FailedRankDisposition::Uncertain => {
                // Never impersonate an uncertain rank; permanently quarantine
                // so pinned backings are retained across Drop.
                self.whole_step.controller.mark_quarantined(gate)?;
                if self.pipelined_prefill.active_whole_step().is_some() {
                    self.pipelined_prefill.quarantine();
                }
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
        let was_pipelined = self.pipelined_prefill.finish_whole_step(clean);
        let ranks = self.ranks();
        self.whole_step.issued_control_uploads.clear();
        if clean {
            if let Some(sg) = &self.whole_step.start_gate {
                unsafe {
                    write_atomic_u32(sg.host_ptr(), 0, 0, std::sync::atomic::Ordering::Release)
                };
            }
            if was_pipelined {
                if let Some(pflags) = &self.pipelined_dag_flags {
                    unsafe {
                        zero_pipelined_used_flags(
                            pflags.mapped.host_ptr(),
                            owner_barriers,
                            ranks,
                        )
                    };
                }
            } else if let Some(flags) = &self.whole_step.flags {
                for idx in 0..(owner_barriers * ranks) {
                    unsafe {
                        write_atomic_u32(
                            flags.host_ptr(),
                            idx,
                            0,
                            std::sync::atomic::Ordering::Release,
                        )
                    };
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
        let current_stride = self.pipelined_prefill.staging().map(|st| st.stride_bytes);
        let contexts = &self.contexts;
        let mut generation = self.pipelined_prefill_generation;
        let allocated = grow_pipelined_prefill_state(
            current_stride,
            required_bytes,
            &mut generation,
            &mut self.pipelined_prefill,
            |existing| {
                let mut first_err: Option<CollectiveError> = None;
                for r in 0..ranks {
                    if let Err(e) = contexts[r].stream_synchronize(&existing.tx_streams[r]) {
                        if first_err.is_none() {
                            first_err = Some(e.into());
                        }
                    }
                    if let Err(e) = contexts[r].stream_synchronize(&existing.rx_streams[r]) {
                        if first_err.is_none() {
                            first_err = Some(e.into());
                        }
                    }
                }
                match first_err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            },
            |need_stride, next_gen| {
                let per_rank_host_bytes = PING_PONG_SUBSLOTS * need_stride;
                let mut host_stage = Vec::with_capacity(ranks);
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
                    let ctx = &contexts[r];
                    host_stage.push(ctx.alloc_portable_mapped(per_rank_host_bytes)?);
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
                    ev_compute_done.push([ctx.create_stream_event()?, ctx.create_stream_event()?]);
                    let make_chunk_events =
                        || -> Result<[PeerEvent; PREFILL_PIPE_CHUNKS], CollectiveError> {
                            let mut v = Vec::with_capacity(PREFILL_PIPE_CHUNKS);
                            for _ in 0..PREFILL_PIPE_CHUNKS {
                                v.push(ctx.create_stream_event()?);
                            }
                            v.try_into()
                                .map_err(|_| CollectiveError::Backend("chunk event array init".into()))
                        };
                    ev_dtoh_chunk.push([make_chunk_events()?, make_chunk_events()?]);
                    ev_dtoh_done.push([ctx.create_stream_event()?, ctx.create_stream_event()?]);
                    ev_htod_done.push([ctx.create_stream_event()?, ctx.create_stream_event()?]);
                    ev_reduce_done.push([ctx.create_stream_event()?, ctx.create_stream_event()?]);
                }
                Ok(PipelinedPrefillState {
                    generation: next_gen,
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
                })
            },
        );
        self.pipelined_prefill_generation = generation;
        allocated.map(|_| ())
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
        let wire_bytes = elem_count
            .checked_mul(wire_precision.wire_bytes_per_elem())
            .ok_or(CollectiveError::CountOverflow { count: elem_count })?;
        let count_u32 = u32::try_from(elem_count)
            .map_err(|_| CollectiveError::CountOverflow { count: elem_count })?;
        self.ensure_pipelined_prefill(wire_bytes)?;
        let reusing = self.pipelined_prefill.prepare_start(sub, stream_ids)?;
        let st = self.pipelined_prefill.staging().expect("ensured");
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
                // Ensure peer finished reading all chunks of `host_stage[r][sub]`
                // from the previous barrier that used `sub` before overwriting it.
                let peer = 1 - r;
                self.contexts[r].stream_wait_event(tx, &st.ev_htod_done[peer][sub])?;
            }
            let host_dst = st.host_slice_ptr(r, sub)?;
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
            let host_src = st.host_slice_ptr(peer, sub)?;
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
        self.pipelined_prefill
            .commit_start(sub, elem_count, wire_precision)?;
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
        unsafe {
            self.pipelined_all_reduce_finish_with_mode(
                sub,
                elem_count,
                partial_ptrs,
                residual_ptrs,
                compute_streams,
                ReduceWriteMode::AddResidual,
            )
        }
    }

    /// Finish microbatch `sub`'s Copy-Engine `AllReduce` on `compute_streams[r]`
    /// by waiting on `ev_htod_done` and launching the local-HBM reduction
    /// kernel into `dst_ptrs[r]` with explicit [`ReduceWriteMode`].
    ///
    /// # Safety
    /// `partial_ptrs[r]` and `dst_ptrs[r]` must be valid device buffers of at
    /// least `elem_count` `f32` elements on rank `r`, and `compute_streams[r]`
    /// must be valid CUDA stream handles belonging to rank `r`'s context.
    pub unsafe fn pipelined_all_reduce_finish_with_mode(
        &mut self,
        sub: usize,
        elem_count: usize,
        partial_ptrs: &[u64],
        dst_ptrs: &[u64],
        compute_streams: &[*mut c_void],
        mode: ReduceWriteMode,
    ) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        if ranks != 2 || partial_ptrs.len() != 2 || dst_ptrs.len() != 2 || compute_streams.len() != 2 {
            return Err(CollectiveError::Backend(
                "pipelined_all_reduce_finish requires P == 2".into(),
            ));
        }
        let stream_ids = [compute_streams[0] as usize, compute_streams[1] as usize];
        let wire_precision = self
            .pipelined_prefill
            .prepare_finish(sub, elem_count, stream_ids)?;
        let st = self.pipelined_prefill.staging().ok_or_else(|| {
            CollectiveError::Backend("pipelined_all_reduce_finish called before start".into())
        })?;
        for r in 0..ranks {
            let ctx_guard = self.contexts[r].enter()?;
            let compute = unsafe { PeerStreamRef::from_raw(compute_streams[r]) };
            ctx_guard.stream_wait_event(compute, &st.ev_htod_done[r][sub])?;
            let peer_ptr = st.peer_vram[r][sub].device_ptr();
            let plan = plan_p2_reduce2(
                wire_precision,
                r,
                partial_ptrs[r],
                peer_ptr,
                dst_ptrs[r],
                elem_count,
                mode,
            )?;
            unsafe {
                Self::launch_reduce_2_plan_on_stream(
                    &ctx_guard,
                    &self.kernels[r],
                    plan.dispatch,
                    plan.addrs,
                    plan.launch_count,
                    compute,
                )?;
            }
            ctx_guard.event_record(&st.ev_reduce_done[r][sub], compute)?;
        }
        self.pipelined_prefill.commit_finish(sub)?;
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
        let owned_compute = self.pipelined_prefill.owned_compute_streams();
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
            if let Some(st) = self.pipelined_prefill.staging() {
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
        self.pipelined_prefill.complete_drain(sync_res)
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
        // Fast path: when all non-empty writes form one strictly adjacent
        // (`gap == 0`) contiguous device range, coalesce into ONE
        // `cuMemcpyHtoDAsync` per rank.
        #[cfg(any(test, feature = "fixtures"))]
        let allow_coalesce = self.whole_step.inject_fail_control_upload.is_none();
        #[cfg(not(any(test, feature = "fixtures")))]
        let allow_coalesce = true;
        if allow_coalesce {
            if let Some((base_dev, span_bytes)) = contiguous_control_span(writes) {
                if span_bytes <= self.whole_step.control_stage_stride {
                    unsafe {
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
            #[cfg(any(test, feature = "fixtures"))]
            if self.whole_step.inject_fail_control_upload == Some((rank, write_idx)) {
                self.whole_step.inject_fail_control_upload = None;
                return Err(CollectiveError::Backend(format!(
                    "injected async control upload failure on rank {rank} write {write_idx}"
                )));
            }
            #[cfg(not(any(test, feature = "fixtures")))]
            let _ = write_idx;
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
            #[cfg(any(test, feature = "fixtures"))]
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
                    #[cfg(any(test, feature = "fixtures"))]
                    {
                        self.whole_step.drained_control_upload_count += 1;
                    }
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

/// Immutable per-launch kernel parameters for `reduce_*_n` kernels, ensuring
/// per-launch `local_src` is captured directly by value in kernel arguments and
/// never written into a shared mapped pointer table from the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReduceNLaunch {
    dst: u64,
    local_src: u64,
    table: u64,
    local_rank: u32,
    ranks: u32,
    count: u32,
}

impl ReduceNLaunch {
    fn encode_kernel_params(&self, mode_code: Option<u32>) -> (Vec<u8>, Vec<usize>) {
        if let Some(code) = mode_code {
            let mut pb = Vec::with_capacity(40);
            pb.extend_from_slice(&self.dst.to_le_bytes());
            pb.extend_from_slice(&self.local_src.to_le_bytes());
            pb.extend_from_slice(&self.table.to_le_bytes());
            pb.extend_from_slice(&self.local_rank.to_le_bytes());
            pb.extend_from_slice(&self.ranks.to_le_bytes());
            pb.extend_from_slice(&self.count.to_le_bytes());
            pb.extend_from_slice(&code.to_le_bytes());
            (pb, vec![0, 8, 16, 24, 28, 32, 36])
        } else {
            let mut pb = Vec::with_capacity(36);
            pb.extend_from_slice(&self.dst.to_le_bytes());
            pb.extend_from_slice(&self.local_src.to_le_bytes());
            pb.extend_from_slice(&self.table.to_le_bytes());
            pb.extend_from_slice(&self.local_rank.to_le_bytes());
            pb.extend_from_slice(&self.ranks.to_le_bytes());
            pb.extend_from_slice(&self.count.to_le_bytes());
            (pb, vec![0, 8, 16, 24, 28, 32])
        }
    }

    fn with_kernel_params<R>(
        mut self,
        mut mode_code: Option<u32>,
        f: impl FnOnce(&mut [*mut c_void]) -> R,
    ) -> R {
        if let Some(ref mut p_mode) = mode_code {
            let mut params: [*mut c_void; 7] = [
                (&mut self.dst as *mut u64).cast(),
                (&mut self.local_src as *mut u64).cast(),
                (&mut self.table as *mut u64).cast(),
                (&mut self.local_rank as *mut u32).cast(),
                (&mut self.ranks as *mut u32).cast(),
                (&mut self.count as *mut u32).cast(),
                (p_mode as *mut u32).cast(),
            ];
            f(&mut params)
        } else {
            let mut params: [*mut c_void; 6] = [
                (&mut self.dst as *mut u64).cast(),
                (&mut self.local_src as *mut u64).cast(),
                (&mut self.table as *mut u64).cast(),
                (&mut self.local_rank as *mut u32).cast(),
                (&mut self.ranks as *mut u32).cast(),
                (&mut self.count as *mut u32).cast(),
            ];
            f(&mut params)
        }
    }
}

/// Pure-Rust dispatch decision for a CUDA reduction step: which PTX kernel
/// entry to run and whether to pass the 5th `p_mode` parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReduceDispatchPlan {
    kernel: ReduceKernelKind,
    mode_code: Option<u32>,
}

const fn select_mode_dispatch(
    mode: ReduceWriteMode,
    add_kernel: ReduceKernelKind,
    store_kernel: ReduceKernelKind,
    mode_kernel: ReduceKernelKind,
) -> ReduceDispatchPlan {
    if mode.rounding().is_some() {
        ReduceDispatchPlan {
            kernel: mode_kernel,
            mode_code: Some(mode.ptx_code()),
        }
    } else if mode.is_overwrite() {
        ReduceDispatchPlan {
            kernel: store_kernel,
            mode_code: None,
        }
    } else {
        ReduceDispatchPlan {
            kernel: add_kernel,
            mode_code: None,
        }
    }
}

/// Select the 1-CTA fused kernel and full `p_mode` encoding (never truncating
/// rounding bits for `LossyBf16`).
const fn plan_fused_1cta_dispatch(
    wire_precision: CollectiveWirePrecision,
    mode: ReduceWriteMode,
) -> ReduceDispatchPlan {
    let kernel = match wire_precision {
        CollectiveWirePrecision::ExactF32 => ReduceKernelKind::Fused1CtaF32_2,
        CollectiveWirePrecision::LossyBf16 => ReduceKernelKind::Fused1CtaBf16_2,
    };
    ReduceDispatchPlan {
        kernel,
        mode_code: Some(mode.ptx_code()),
    }
}

/// Select the non-fused reduction kernel and optional `p_mode` parameter across
/// `ExactF32` / `LossyBf16`, `P == 2` / `P > 2`, and `v4` / scalar paths.
const fn plan_reduce_dispatch(
    wire_precision: CollectiveWirePrecision,
    ranks: usize,
    aligned_v4: bool,
    mode: ReduceWriteMode,
) -> ReduceDispatchPlan {
    match (wire_precision, ranks, aligned_v4) {
        (CollectiveWirePrecision::ExactF32, 2, true) => select_mode_dispatch(
            mode,
            ReduceKernelKind::ReduceAddV4F32_2,
            ReduceKernelKind::ReduceStoreV4F32_2,
            ReduceKernelKind::ReduceModeV4F32_2,
        ),
        (CollectiveWirePrecision::ExactF32, 2, false) => select_mode_dispatch(
            mode,
            ReduceKernelKind::ReduceAddF32_2,
            ReduceKernelKind::ReduceF32_2,
            ReduceKernelKind::ReduceModeF32_2,
        ),
        (CollectiveWirePrecision::ExactF32, _, _) => select_mode_dispatch(
            mode,
            ReduceKernelKind::ReduceAddF32N,
            ReduceKernelKind::ReduceF32N,
            ReduceKernelKind::ReduceModeF32N,
        ),
        (CollectiveWirePrecision::LossyBf16, 2, true) => select_mode_dispatch(
            mode,
            ReduceKernelKind::ReduceAddBf16V4_2,
            ReduceKernelKind::ReduceStoreBf16V4_2,
            ReduceKernelKind::ReduceModeBf16V4_2,
        ),
        (CollectiveWirePrecision::LossyBf16, 2, false) => select_mode_dispatch(
            mode,
            ReduceKernelKind::ReduceAddF32FromBf16_2,
            ReduceKernelKind::ReduceStoreF32FromBf16_2,
            ReduceKernelKind::ReduceModeF32FromBf16_2,
        ),
        (CollectiveWirePrecision::LossyBf16, _, _) => select_mode_dispatch(
            mode,
            ReduceKernelKind::ReduceAddF32FromBf16N,
            ReduceKernelKind::ReduceStoreF32FromBf16N,
            ReduceKernelKind::ReduceModeF32FromBf16N,
        ),
    }
}

/// Resolve `(graph_sync_mode, stream_sync_mode)` for a CUDA collective group
/// from the caller's optional override and the independently probed hardware
/// capability (`batch_mem_op_capable`).
///
/// - Fails closed when `force_sync_mode` requests `BatchMemOp` without live
///   hardware/local-mapping support, or requests non-CUDA `TimelineSemaphore`.
/// - `force_sync_mode == Some(CudaEvent)` selects `(CudaEvent, CudaEvent)`
///   regardless of `BatchMemOp` capability.
/// - `force_sync_mode == None` retains `BatchMemOp` for CUDA graphs when
///   capable while using `CudaEvent` for non-graphed staged streams to avoid
///   PBDMA sysmem flag polling latency.
fn resolve_cuda_sync_modes(
    force_sync_mode: Option<HostSyncMode>,
    batch_mem_op_capable: bool,
) -> Result<(HostSyncMode, HostSyncMode), CollectiveError> {
    match force_sync_mode {
        Some(HostSyncMode::BatchMemOp) => {
            if batch_mem_op_capable {
                Ok((HostSyncMode::BatchMemOp, HostSyncMode::BatchMemOp))
            } else {
                Err(CollectiveError::Backend(
                    "forced HostSyncMode::BatchMemOp requires driver stream/graph BatchMemOp support, context-local peer mappings, and a passing live probe".into(),
                ))
            }
        }
        Some(HostSyncMode::CudaEvent) => Ok((HostSyncMode::CudaEvent, HostSyncMode::CudaEvent)),
        Some(HostSyncMode::TimelineSemaphore) => Err(CollectiveError::Backend(
            "HostSyncMode::TimelineSemaphore is not supported for CUDA-only collective groups".into(),
        )),
        None => {
            let graph_mode = if batch_mem_op_capable {
                HostSyncMode::BatchMemOp
            } else {
                HostSyncMode::CudaEvent
            };
            Ok((graph_mode, HostSyncMode::CudaEvent))
        }
    }
}

/// Pure decision for whether a CUDA collective group uses `BatchMemOp` instead
/// of `CUevent` cross-stream synchronization for CUDA Graph capture.
const fn should_use_batch_mem_op(
    transport: CollectiveTransport,
    batch_mem_op_supported: bool,
    graph_supported: bool,
    stream_supported: bool,
) -> bool {
    batch_mem_op_supported
        && matches!(
            transport,
            CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp
            } | CollectiveTransport::DirectP2p { .. }
        )
        && graph_supported
        && stream_supported
}

/// Pure decision for whether non-graphed staged stream collectives use
/// `BatchMemOp` instead of `CUevent` cross-stream synchronization.
const fn should_use_stream_batch_mem_op(
    stream_sync_mode: HostSyncMode,
    batch_mem_op_supported: bool,
    stream_supported: bool,
) -> bool {
    batch_mem_op_supported
        && matches!(stream_sync_mode, HostSyncMode::BatchMemOp)
        && stream_supported
}

/// Actual executed transport for `CudaExchange::Bulk`: peer DMA preserves
/// `DirectP2p`, while host-staged bulk DMA executes GPU stream-event handoffs
/// (`HostSyncMode::CudaEvent`), never graph `BatchMemOp`.
const fn bulk_transport_for(transport: CollectiveTransport) -> CollectiveTransport {
    match transport {
        CollectiveTransport::DirectP2p { verified } => CollectiveTransport::DirectP2p { verified },
        CollectiveTransport::HostStaged { .. } => CollectiveTransport::HostStaged {
            sync: HostSyncMode::CudaEvent,
        },
    }
}

/// Settle completion events across all `ranks` with at most ONE shared
/// wall-time polling deadline (`poll_budget`) across the entire ticket before
/// falling back to OS-blocking synchronization.
///
/// - `poll_budget == None` (bulk transfers, teardown) blocks directly with
///   zero polling.
/// - Retries ONLY when `query_rank` reports `Ok(false)` (`CUDA_ERROR_NOT_READY`);
///   any error is surfaced immediately as a real async error.
/// - Always settles every remaining rank even after an error, returning the
///   first error observed.
fn settle_rank_events<S, E>(
    state: &mut S,
    ranks: usize,
    poll_budget: Option<std::time::Duration>,
    mut activate_rank: impl FnMut(&mut S, usize) -> Result<(), E>,
    mut query_rank: impl FnMut(&mut S, usize) -> Result<bool, E>,
    mut block_rank: impl FnMut(&mut S, usize) -> Result<(), E>,
) -> Result<(), E> {
    let mut first_error: Option<E> = None;
    let mut shared_deadline: Option<std::time::Instant> = None;
    for rank in 0..ranks {
        if let Err(error) = activate_rank(state, rank) {
            first_error.get_or_insert(error);
            continue;
        }
        let outcome = match poll_budget {
            None => block_rank(state, rank),
            Some(budget) => loop {
                match query_rank(state, rank) {
                    Ok(true) => break Ok(()),
                    Ok(false) => {
                        let now = std::time::Instant::now();
                        let deadline = *shared_deadline.get_or_insert(now + budget);
                        if now >= deadline {
                            break block_rank(state, rank);
                        }
                        std::hint::spin_loop();
                    }
                    Err(error) => break Err(error),
                }
            },
        };
        if let Err(error) = outcome {
            first_error.get_or_insert(error);
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// Retain an optional staging backing across `Drop` when `retain` is true so
/// in-flight GPU DMA can never touch freed host-mapped or device memory.
#[inline]
fn retain_staging_if<T>(retain: bool, slot: &mut Option<T>) {
    if retain {
        if let Some(val) = slot.take() {
            std::mem::forget(val);
        }
    }
}

impl Drop for CudaCollectiveGroup {
    /// Retain staging backings for any permanently quarantined stream sub-slot
    /// or whole-step gate (or active flight whose streams cannot be cleanly
    /// quiesced) rather than freeing host-mapped or device staging memory while
    /// GPU DMA may still be active.
    fn drop(&mut self) {
        let retain_whole_step = self.whole_step.controller.should_retain_on_drop();
        let retain_pipelined = !self.pipelined_prefill.is_idle()
            || retain_whole_step
            || self.whole_step.controller.is_quarantined();
        self.pipelined_prefill.retain_staging_if(retain_pipelined);
        retain_staging_if(retain_pipelined, &mut self.pipelined_dag_flags);
        let mut retain_argmax = retain_whole_step || self.poisoned;
        if retain_whole_step {
            self.whole_step.retain_on_quarantine();
        }
        // Synchronize any pending argmax events on external compute streams;
        // retain `argmax_stage` if synchronization fails or whole-step/group is
        // already quarantined/poisoned.
        for (rank, pending) in self.argmax_pending.iter().enumerate() {
            if pending.load(std::sync::atomic::Ordering::Acquire) {
                if retain_argmax
                    || self.contexts[rank]
                        .event_synchronize(&self.argmax_done_events[rank])
                        .is_err()
                {
                    retain_argmax = true;
                } else {
                    pending.store(false, std::sync::atomic::Ordering::Release);
                }
            }
        }
        retain_staging_if(retain_argmax, &mut self.argmax_stage);
        if !self.poisoned {
            for flight in self.slot_flights.iter().flatten() {
                for rank in 0..self.contexts.len() {
                    if self.contexts[rank]
                        .event_synchronize(&self.done_events[flight.slot][rank])
                        .is_err()
                    {
                        self.poisoned = true;
                        break;
                    }
                }
                if self.poisoned {
                    break;
                }
            }
        }
        for sub in 0..PING_PONG_SUBSLOTS {
            if self.stream_slots.pending(sub) {
                // An unresolved external gate can prevent progress.
                if retain_whole_step || self.poisoned {
                    self.stream_slots.quarantine(sub);
                } else if self.retire_stream_slot(sub).is_err() {
                    debug_assert!(self.stream_slots.is_quarantined(sub));
                }
            }
        }
        if !self.poisoned && !self.stream_slots.has_any_quarantined() {
            return;
        }
        retain_staging_if(self.poisoned, &mut self.prefill);
        for sub in 0..PING_PONG_SUBSLOTS {
            retain_staging_if(
                self.poisoned || self.stream_slots.is_quarantined(sub),
                &mut self.stream_prefill[sub],
            );
        }
        retain_staging_if(true, &mut self.decode_stage);
        retain_staging_if(true, &mut self.epoch_flags);
        retain_staging_if(true, &mut self.decode_ptr_tables);
        retain_staging_if(true, &mut self.argmax_stage);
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
        // staging (`2 * P * stride`) + `P > 2` peer table (`P * 2 * (P - 1) * 8`).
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
        let peer_count = ranks.saturating_sub(1);
        let ptr_table_bytes = ranks
            .checked_mul(PING_PONG_SUBSLOTS)
            .and_then(|n| n.checked_mul(peer_count))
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

/// Opt-in per-rank CUDA-event phase profiler for multi-device prefill
/// attribution (`MAGNITUDE_MESH_PROFILE=1`). Pairs same-device timed
/// `PeerEvent`s around each phase (`0 = mixer`, `1 = ffn`, `2 = ar_exposed`)
/// and queries `event_elapsed_seconds` only after existing stream completion.
pub struct StreamPhaseProfiler {
    per_rank: Vec<Vec<(u8, PeerEvent, PeerEvent)>>,
    active: Option<(u8, Vec<PeerEvent>)>,
    expected_phases: usize,
    error: Option<String>,
}

impl StreamPhaseProfiler {
    pub fn new(ranks: usize) -> Self {
        Self {
            per_rank: (0..ranks).map(|_| Vec::new()).collect(),
            active: None,
            expected_phases: 0,
            error: None,
        }
    }

    /// Record phase-start events on every rank's `streams[r]`.
    ///
    /// # Safety
    /// Every `streams[r]` must be a valid CUDA stream belonging to rank `r`'s context.
    pub unsafe fn begin(
        &mut self,
        group: &CollectiveGroup,
        phase: u8,
        streams: &[*mut c_void],
    ) {
        self.expected_phases += 1;
        if self.error.is_some() {
            return;
        }
        let Some(cuda) = group.as_cuda() else {
            self.error = Some(format!("phase {phase}: non-CUDA collective group"));
            return;
        };
        let mut starts = Vec::with_capacity(streams.len());
        for (r, &raw) in streams.iter().enumerate() {
            let ctx = cuda.context(r);
            let ev = match ctx.create_event(true) {
                Ok(ev) => ev,
                Err(e) => {
                    self.error = Some(format!("rank {r} phase {phase} begin create_event: {e}"));
                    return;
                }
            };
            let s = unsafe { PeerStreamRef::from_raw(raw) };
            if let Err(e) = ctx.event_record(&ev, s) {
                self.error = Some(format!("rank {r} phase {phase} begin event_record: {e}"));
                return;
            }
            starts.push(ev);
        }
        self.active = Some((phase, starts));
    }

    /// Record matching phase-end events on every rank's `streams[r]`.
    ///
    /// # Safety
    /// Every `streams[r]` must be a valid CUDA stream belonging to rank `r`'s context.
    pub unsafe fn end(&mut self, group: &CollectiveGroup, streams: &[*mut c_void]) {
        let Some((phase, starts)) = self.active.take() else {
            if self.error.is_none() {
                self.error = Some("end called without active phase".into());
            }
            return;
        };
        if self.error.is_some() {
            return;
        }
        let Some(cuda) = group.as_cuda() else {
            self.error = Some(format!("phase {phase}: non-CUDA collective group"));
            return;
        };
        let mut ends = Vec::with_capacity(streams.len());
        for (r, &raw) in streams.iter().enumerate() {
            let ctx = cuda.context(r);
            let end = match ctx.create_event(true) {
                Ok(ev) => ev,
                Err(e) => {
                    self.error = Some(format!("rank {r} phase {phase} end create_event: {e}"));
                    return;
                }
            };
            let s = unsafe { PeerStreamRef::from_raw(raw) };
            if let Err(e) = ctx.event_record(&end, s) {
                self.error = Some(format!("rank {r} phase {phase} end event_record: {e}"));
                return;
            }
            ends.push(end);
        }
        for (r, (start, end)) in starts.into_iter().zip(ends).enumerate() {
            self.per_rank[r].push((phase, start, end));
        }
    }

    /// Collect per-rank `([mixer_ms, ffn_ms, ar_exposed_ms], completed, expected)`
    /// AFTER all streams have completed. Invalidates the sample with an explicit
    /// error if any event creation, recording, or elapsed-time query failed.
    pub fn summarize_ms(
        &self,
        group: &CollectiveGroup,
    ) -> Result<Vec<([f64; 3], usize, usize)>, String> {
        if let Some(ref err) = self.error {
            return Err(err.clone());
        }
        let Some(cuda) = group.as_cuda() else {
            return Err("non-CUDA collective group".into());
        };
        let mut out = Vec::with_capacity(self.per_rank.len());
        for (r, pairs) in self.per_rank.iter().enumerate() {
            let ctx = cuda.context(r);
            let mut sums = [0.0f64; 3];
            for &(phase, ref start, ref end) in pairs {
                let sec = ctx.event_elapsed_seconds(start, end).map_err(|e| {
                    format!("rank {r} phase {phase} event_elapsed_seconds: {e}")
                })?;
                if (phase as usize) < 3 {
                    sums[phase as usize] += sec * 1e3;
                }
            }
            out.push((sums, pairs.len(), self.expected_phases));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peers::{cuda_pair, open_pair};

    fn gate_wait(group: &CudaCollectiveGroup, rank: usize) -> DirectExternalOp {
        let op = group.start_gate_wait_op(rank).unwrap();
        assert!(op.is_host_gated() && op.as_batch_mem_ops().is_none());
        op
    }

    #[test]
    fn duplicate_cuda_ordinal_is_rejected_before_open() {
        let result = CudaCollectiveGroup::new(CudaCollectiveConfig::new(vec![2, 1, 2]), Vec::new());
        assert!(matches!(result, Err(CollectiveError::DuplicateParticipant {
            backend: BackendName::Cuda, device_id,
        }) if device_id == "2"));
    }

    #[test]
    fn opening_slots_roll_back_on_last_rank_failure() {
        let pool = std::rc::Rc::new(());
        let mut calls = 0;
        let result = opening_slots(|| {
            let ranks = [pool.clone(), pool.clone()];
            calls += 1;
            if calls == PING_PONG_SUBSLOTS {
                return Err("final event unavailable");
            }
            Ok(ranks)
        });
        assert_eq!(result.unwrap_err(), "final event unavailable");
        assert_eq!(std::rc::Rc::strong_count(&pool), 1);
        let granted = opening_slots(|| Ok::<_, ()>(pool.clone())).unwrap();
        assert_eq!(std::rc::Rc::strong_count(&pool), 1 + PING_PONG_SUBSLOTS);
        drop(granted);
        assert_eq!(std::rc::Rc::strong_count(&pool), 1);
    }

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
            .build_low_latency_graph(CollectiveDType::Bf16, 5120, &[0x1000], 64)
            .unwrap();
        assert_eq!(graph.nodes_per_rank(), 0);
        assert_eq!(graph.steps_per_graph(), 0);
        let g_ticket = group.launch_low_latency_graph(&graph).unwrap();
        assert_eq!(g_ticket, FlightTicket::Local);
        group.drain(g_ticket).unwrap();

        // Local stream collective is a true no-op ONLY for in-place OverwriteDst
        // (partial == dst) or count == 0.
        let s_ticket = unsafe {
            group
                .all_reduce_store_on_streams(
                    CollectiveDType::F32,
                    4096,
                    &[0x1000],
                    &[0x1000],
                    &[std::ptr::null_mut()],
                )
                .unwrap()
        };
        assert!(s_ticket.0.is_none());
        group.wait_stream_collective(s_ticket).unwrap();

        let zero_ticket = unsafe {
            group
                .all_reduce_add_residual_on_streams(
                    CollectiveDType::F32,
                    0,
                    &[0x1000],
                    &[0x2000],
                    &[std::ptr::null_mut()],
                )
                .unwrap()
        };
        group.wait_stream_collective(zero_ticket).unwrap();
    }

    #[test]
    fn local_stream_collective_rejects_distinct_dst_and_add_residual() {
        let mut group = CollectiveGroup::local();

        // Distinct partial != dst with OverwriteDst and count > 0 must be rejected.
        let err = unsafe {
            group.all_reduce_store_on_streams(
                CollectiveDType::F32,
                16,
                &[0x1000],
                &[0x2000],
                &[std::ptr::null_mut()],
            )
        }
        .unwrap_err();
        assert!(
            matches!(err, CollectiveError::Backend(_)),
            "expected Backend error for distinct dst on Local, got {err:?}"
        );

        // AddResidual with count > 0 must be rejected even when partial == dst.
        let err_same = unsafe {
            group.all_reduce_add_residual_on_streams(
                CollectiveDType::F32,
                16,
                &[0x1000],
                &[0x1000],
                &[std::ptr::null_mut()],
            )
        }
        .unwrap_err();
        assert!(
            matches!(err_same, CollectiveError::Backend(_)),
            "expected Backend error for AddResidual (same ptr) on Local, got {err_same:?}"
        );

        let err_diff = unsafe {
            group.all_reduce_add_residual_on_streams(
                CollectiveDType::F32,
                16,
                &[0x1000],
                &[0x2000],
                &[std::ptr::null_mut()],
            )
        }
        .unwrap_err();
        assert!(
            matches!(err_diff, CollectiveError::Backend(_)),
            "expected Backend error for AddResidual (distinct ptr) on Local, got {err_diff:?}"
        );

        // Wrong stream count must return RankCountMismatch.
        let err_streams = unsafe {
            group.all_reduce_store_on_streams(
                CollectiveDType::F32,
                16,
                &[0x1000],
                &[0x1000],
                &[],
            )
        }
        .unwrap_err();
        assert!(matches!(
            err_streams,
            CollectiveError::RankCountMismatch {
                expected: 1,
                actual: 0,
            }
        ));
    }

    #[test]
    fn staged_barrier_visits_all_other_ranks_in_order() {
        for ranks in [2, 3, 8] {
            for rank in 0..ranks {
                let peers = other_ranks(ranks, rank);
                assert_eq!(peers.len(), ranks - 1);
                assert!(peers.eq((0..ranks).filter(|&other| other != rank)));
            }
        }
    }

    #[test]
    fn staged_barrier_every_partial_batch_wait_has_a_prior_peer_signal() {
        for ranks in 2..=8 {
            // A batch can be refused as a whole, or a sequential driver
            // can fail at any command. Check every accepted prefix.
            for cut in 0..=ranks * ranks {
                let mut signals = vec![false; ranks];
                let mut waits = vec![Vec::new(); ranks];
                let mut commands = 0;
                let mut visits = 0;
                let result = enqueue_two_phase_barrier(ranks, |rank, visit| {
                    visits += 1;
                    for (kind, owner) in visit.commands(ranks, rank) {
                        if commands == cut {
                            return Err(CollectiveError::InvalidFlight);
                        }
                        commands += 1;
                        match kind {
                            BatchOpKind::Write => {
                                assert_eq!(rank, owner);
                                assert!(!signals[owner]);
                                signals[owner] = true;
                            }
                            BatchOpKind::WaitGeq => {
                                assert!(signals.iter().all(|sent| *sent));
                                assert_ne!(rank, owner);
                                waits[rank].push(owner);
                            }
                            BatchOpKind::WaitEq => panic!("cyclic epochs require WaitGeq"),
                        }
                    }
                    Ok(())
                });
                assert_eq!(commands, cut);
                assert_eq!(result.is_ok(), cut == ranks * ranks);
                if result.is_ok() {
                    assert_eq!(visits, 2 * ranks - 1);
                    for (rank, peers) in waits.into_iter().enumerate() {
                        assert!(peers.into_iter().eq((0..ranks).filter(|p| *p != rank)));
                    }
                }
            }
        }
    }

    #[test]
    fn two_phase_barrier_enqueues_all_writes_before_any_wait_without_host_flag_overwrite() {
        // Hold 1 regression test:
        // Queue epochs 1, 2, 3 on PING_PONG_SUBSLOTS = 2 (epoch 1 and epoch 3
        // share sub = 0). When epoch 3 fails on rank 1 during Phase 1, ZERO
        // WaitGeq ops are enqueued for epoch 3 and host never overwrites
        // epoch_flags[slot][sub=0], so in-flight epoch 1 completes and drains
        // cleanly without premature satisfaction or overwrite deadlock.
        let ranks = 2usize;
        let total_slots = 3usize;
        let slot = 2usize;
        let total_words = total_slots * PING_PONG_SUBSLOTS * ranks;
        let mut backing = vec![0u64; (total_words * EPOCH_WORD_STRIDE) / 8];
        let host_ptr = backing.as_mut_ptr().cast::<u8>();

        // Simulate FIFO GPU stream queues for each rank.
        #[derive(Debug, Clone, PartialEq, Eq)]
        enum StreamOp {
            Write { sub: usize, epoch: u32 },
            WaitGeq { peer: usize, sub: usize, epoch: u32 },
        }
        let mut queues = vec![Vec::new(); ranks];
        let mut issue = |epoch: u32| {
            let sub = ((epoch - 1) as usize) % PING_PONG_SUBSLOTS;
            enqueue_two_phase_barrier(ranks, |rank, visit| {
                if visit.publishes() {
                    if rank == 1 && epoch == 3 {
                        return Err(CollectiveError::Backend(
                            "rank 1 Phase 1 write failed on epoch 3".into(),
                        ));
                    }
                    queues[rank].push(StreamOp::Write { sub, epoch });
                }
                if visit.consumes() {
                    for peer in other_ranks(ranks, rank) {
                        queues[rank].push(StreamOp::WaitGeq { peer, sub, epoch });
                    }
                }
                Ok(())
            })
        };
        issue(1).unwrap();
        issue(2).unwrap();
        let mut ctrl = StreamSubSlotController::new();
        let epoch3 = 3u32;
        let sub0 = 0usize;
        let outcome = issue(epoch3);
        assert!(outcome.is_err());

        // ZERO WaitGeq ops for epoch 3 may exist on ANY rank.
        for (rank, q) in queues.iter().enumerate() {
            assert!(
                !q.iter()
                    .any(|op| matches!(op, StreamOp::WaitGeq { epoch: 3, .. })),
                "rank {rank} must NOT have enqueued WaitGeq(3) when Phase 1 failed"
            );
        }
        // Host epoch_flags slab must remain completely untouched (0).
        for idx in 0..total_words {
            assert_eq!(unsafe { read_atomic_u32(host_ptr, idx) }, 0);
        }

        // Simulate FIFO GPU stream drain across both ranks — must terminate
        // cleanly without deadlock!
        let mut pc = vec![0usize; ranks];
        let mut steps = 0usize;
        while pc.iter().enumerate().any(|(r, &p)| p < queues[r].len()) {
            let mut progressed = false;
            for r in 0..ranks {
                if pc[r] < queues[r].len() {
                    match queues[r][pc[r]] {
                        StreamOp::Write { sub, epoch } => {
                            let idx = epoch_flag_word_index(slot, sub, r, ranks);
                            unsafe {
                                write_atomic_u32(
                                    host_ptr,
                                    idx,
                                    epoch,
                                    std::sync::atomic::Ordering::Release,
                                );
                            }
                            pc[r] += 1;
                            progressed = true;
                        }
                        StreamOp::WaitGeq { peer, sub, epoch } => {
                            let idx = epoch_flag_word_index(slot, sub, peer, ranks);
                            let val = unsafe { read_atomic_u32(host_ptr, idx) };
                            if (val.wrapping_sub(epoch) as i32) >= 0 {
                                pc[r] += 1;
                                progressed = true;
                            }
                        }
                    }
                }
            }
            assert!(progressed, "GPU stream drain deadlocked!");
            steps += 1;
            assert!(steps < 100);
        }
        let mut drained = Vec::new();
        let err = ctrl
            .finish_or_drain::<_, &str>(
                1,
                sub0,
                ranks,
                CudaExchange::Staged,
                outcome.map(|()| u64::from(epoch3)),
                |rank| {
                    drained.push(rank);
                    Ok(())
                },
            )
            .unwrap_err();
        assert!(matches!(err, CollectiveError::Backend(_)));
        assert_eq!(drained, vec![0, 1]);
        assert!(!ctrl.is_quarantined(sub0));
    }

    #[test]
    fn three_rank_fallback_records_all_signals_before_any_wait_on_mid_phase2_failure() {
        // Hold 2 regression test:
        // On 3-rank sequential fallback (WaitGeq or CUevent), all 3 ranks'
        // signals (Write / event_record) MUST be enqueued in Phase 1 before
        // ANY peer wait is enqueued in Phase 2. Even if rank 0 fails midway
        // through its 2 peer waits (after waiting on peer 1, before peer 2),
        // peer 1's signal is ALREADY enqueued so draining cannot deadlock.
        let ranks = 3usize;
        let mut trace = Vec::new();
        let mut signals_enqueued = vec![false; ranks];
        let mut waits_enqueued = Vec::new();
        let err = enqueue_two_phase_barrier(ranks, |rank, visit| {
            if visit.publishes() {
                assert!(waits_enqueued.is_empty());
                signals_enqueued[rank] = true;
                trace.push(("signal", rank, rank));
            }
            if visit.consumes() {
                assert!(signals_enqueued.iter().all(|&s| s));
                for peer in other_ranks(ranks, rank) {
                    if rank == 0 && peer == 2 {
                        return Err(CollectiveError::Backend(
                            "3-rank fallback failed on second wait op".into(),
                        ));
                    }
                    waits_enqueued.push((rank, peer));
                    trace.push(("wait", rank, peer));
                }
            }
            Ok(())
        }).unwrap_err();
        assert!(matches!(err, CollectiveError::Backend(_)));
        assert_eq!(trace, [
            ("signal", 0, 0),
            ("signal", 1, 1),
            ("signal", 2, 2),
            ("wait", 2, 0),
            ("wait", 2, 1),
            ("wait", 0, 1),
        ]);
        // Every enqueued wait's target peer already has its signal enqueued.
        for &(waiter, peer) in &waits_enqueued {
            assert!(
                signals_enqueued[peer],
                "waiter rank {waiter} waits on peer {peer} whose signal must already be enqueued"
            );
        }
    }

    #[test]
    fn captured_decode_partial_launch_releases_only_unlaunched_rank_waits_before_drain() {
        // Hold 3 regression test:
        // When launch_low_latency_graph launches rank 0 (and optionally rank 1) and
        // fails on the next rank, it MUST release ONLY the unlaunched ranks'
        // epoch_flags across every used ping-pong sub-slot BEFORE draining the
        // already-launched ranks.
        let total_slots = 2usize;
        let slot = 1usize;
        let ranks = 3usize;
        let total_words = total_slots * PING_PONG_SUBSLOTS * ranks;
        let mut backing = vec![0u64; (total_words * EPOCH_WORD_STRIDE) / 8];
        let host_ptr = backing.as_mut_ptr().cast::<u8>();
        let reset_slab = |ptr: *mut u8, val: u32| {
            for idx in 0..total_words {
                unsafe { write_atomic_u32(ptr, idx, val, std::sync::atomic::Ordering::SeqCst) };
            }
        };

        // Case A: 3-rank multi-step graph (steps_per_graph = 5, rollover across
        // u32::MAX -> 0): rank 0 launches, rank 1 fails to launch.
        // Final steps: step 3 -> sub 1, epoch = 2; step 4 -> sub 0, epoch = 3.
        let start_epoch = u32::MAX;
        let steps_per_graph = 5u32;
        reset_slab(host_ptr, 0xDEAD);
        let mut drained = Vec::new();
        let err = launch_low_latency_graph_ranks_with_cleanup(
            ranks,
            |rank| {
                if rank == 1 {
                    return Err(CollectiveError::Backend(
                        "rank 1 cuGraphLaunch failed".into(),
                    ));
                }
                Ok(())
            },
            |_rank| Ok(()),
            |launched_ranks| {
                assert_eq!(launched_ranks, 1);
                unsafe {
                    release_unlaunched_graph_epoch_flags(
                        host_ptr,
                        slot,
                        ranks,
                        launched_ranks,
                        start_epoch,
                        steps_per_graph,
                    );
                }
            },
            |rank| {
                // Before draining rank 0, unlaunched ranks 1 and 2 MUST already
                // be released to the final epoch for each sub-slot (sub 0 -> 3,
                // sub 1 -> 2), while launched rank 0's own words remain untouched.
                for unlaunched in 1..ranks {
                    let sub0_idx = epoch_flag_word_index(slot, 0, unlaunched, ranks);
                    let sub1_idx = epoch_flag_word_index(slot, 1, unlaunched, ranks);
                    assert_eq!(unsafe { read_atomic_u32(host_ptr, sub0_idx) }, 3);
                    assert_eq!(unsafe { read_atomic_u32(host_ptr, sub1_idx) }, 2);
                }
                for sub in 0..PING_PONG_SUBSLOTS {
                    let launched_idx = epoch_flag_word_index(slot, sub, 0, ranks);
                    assert_eq!(
                        unsafe { read_atomic_u32(host_ptr, launched_idx) },
                        0xDEAD,
                        "launched rank 0's own epoch_flags word must not be overwritten by host"
                    );
                }
                drained.push(rank);
            },
        )
        .unwrap_err();
        assert!(matches!(err, CollectiveError::Backend(_)));
        assert_eq!(drained, vec![0]);
        // Unrelated slot 0 must remain untouched.
        for sub in 0..PING_PONG_SUBSLOTS {
            for r in 0..ranks {
                let idx = epoch_flag_word_index(0, sub, r, ranks);
                assert_eq!(unsafe { read_atomic_u32(host_ptr, idx) }, 0xDEAD);
            }
        }

        // Case B: rank 0 itself fails to launch -> 0 ranks launched, neither
        // release nor drain runs.
        reset_slab(host_ptr, 0xCAFE);
        let mut release_called = false;
        let mut drain_called = false;
        let err = launch_low_latency_graph_ranks_with_cleanup(
            ranks,
            |_rank| Err(CollectiveError::Backend("rank 0 launch failed".into())),
            |_rank| Ok(()),
            |_| release_called = true,
            |_| drain_called = true,
        )
        .unwrap_err();
        assert!(matches!(err, CollectiveError::Backend(_)));
        assert!(!release_called);
        assert!(!drain_called);

        // Case C: all ranks launch, then event_record fails on rank 2 ->
        // release MUST NOT run (all ranks signal on GPU), all 3 ranks drain.
        let mut release_called = false;
        let mut drained = Vec::new();
        let err = launch_low_latency_graph_ranks_with_cleanup(
            ranks,
            |_rank| Ok(()),
            |rank| {
                if rank == 2 {
                    return Err(CollectiveError::Backend("rank 2 event_record failed".into()));
                }
                Ok(())
            },
            |_| release_called = true,
            |rank| drained.push(rank),
        )
        .unwrap_err();
        assert!(matches!(err, CollectiveError::Backend(_)));
        assert!(!release_called);
        assert_eq!(drained, vec![0, 1, 2]);
    }

    #[test]
    fn split_issue_releases_shared_stage_only_after_all_possible_users_retire() {
        // Project the two destination FIFOs onto an uncertain enqueue return.
        // Each can accept zero, one or both contributions. An observer can
        // lose its marker even after the whole accepted prefix has ended.
        let histories = (0..=2).flat_map(|accepted| {
            (0..=accepted).flat_map(move |ended| {
                [false, true]
                    .into_iter()
                    .filter(move |&observed| !observed || ended == accepted)
                    .map(move |observed| (accepted, ended, observed))
            })
        });
        for a in histories.clone() {
            for b in histories.clone() {
                let queues = [a, b];
                let mut slots = StreamSubSlotController::new();
                let mut drained = Vec::new();
                let failure = slots.finish_or_drain(
                    1, 0, 2, CudaExchange::Staged, Err(CollectiveError::Backend("split issue".into())),
                    |rank| {
                        drained.push(rank);
                        queues[rank].2.then_some(()).ok_or("lost marker")
                    },
                ).unwrap_err();
                assert_eq!(drained, [0, 1]);
                let reusable = slots.check_usable(0).is_ok() && !slots.pending(0);
                println!("R2 split {a:?} {b:?} {drained:?} reusable={reusable}");
                // Staging aliases every command. Never release live work,
                // including histories indistinguishable from an empty FIFO.
                if reusable {
                    assert!(queues.iter().all(|&(accepted, ended, _)| accepted == ended));
                }
                assert_eq!(reusable, a.2 && b.2);
                match failure {
                    CollectiveError::Backend(reason) => {
                        assert!(reusable);
                        assert_eq!(reason, "split issue");
                    }
                    CollectiveError::PartialEnqueueDrainFailed { enqueue_error, drain_error, sub } => {
                        assert!(!reusable);
                        assert_eq!(sub, 0);
                        assert!(enqueue_error.contains("split issue"));
                        for (rank, &(_, _, observed)) in queues.iter().enumerate() {
                            assert_eq!(drain_error.contains(&format!("rank {rank}: lost marker")), !observed);
                        }
                    }
                    other => panic!("unexpected split failure {other:?}"),
                }
            }
        }
    }

    #[test]
    fn stream_ticket_rejects_other_openings_and_stale_issues_before_waiting() {
        let mut slots = StreamSubSlotController::new();
        let mut reopened = StreamSubSlotController::new();
        let foreign = reopened.issued(2, 1, CudaExchange::Staged);
        let stale = slots.issued(1, 1, CudaExchange::Staged);
        assert!(matches!(
            slots.wait(1, foreign, |_, _| panic!("waited on unrelated events")),
            Err(CollectiveError::InvalidFlight)
        ));
        assert!(slots.pending(0) && reopened.pending(0));
        // A replacement can have exactly the same low 32 barrier bits.
        let other = slots.issued(1, 2, CudaExchange::Bulk);
        let latest = slots.issued(1, (1u64 << 32) + 1, CudaExchange::Staged);
        assert!(matches!(
            slots.wait(1, stale, |_, _| panic!("waited on replacement events")),
            Err(CollectiveError::InvalidFlight)
        ));
        assert!(slots.pending(0) && slots.pending(1));
        slots.wait(1, other, |sub, exchange| {
            assert_eq!((sub, exchange), (1, CudaExchange::Bulk));
            Ok(())
        }).unwrap();
        assert!(slots.pending(0) && !slots.pending(1));
        slots.wait(1, latest, |sub, exchange| {
            assert_eq!((sub, exchange), (0, CudaExchange::Staged));
            Ok(())
        }).unwrap();
        assert!(!slots.pending(0));
    }

    #[test]
    fn stream_ticket_failed_wait_and_lost_receipt_retain_backing_until_drained() {
        let mut slots = StreamSubSlotController::new();
        let ticket = slots.issued(1, 1, CudaExchange::Staged);
        assert!(slots.wait(1, ticket, |_, _| Err(CollectiveError::Backend("rank 1 failed".into()))).is_err());
        assert!(matches!(
            slots.retire(0, |_| panic!("retried an uncertain slot")),
            Err(CollectiveError::SlotQuarantined { slot: 0 })
        ));
        let _ = slots.issued(1, 2, CudaExchange::Bulk);
        assert!(slots.pending(1));
        slots.retire(1, |_| Ok(())).unwrap();
        assert!(!slots.pending(1));
        assert!(slots.check_usable(0).is_err());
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
            .finish_or_drain::<_, &str>(
                1,
                sub,
                2,
                CudaExchange::Staged,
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
                .finish_or_drain::<_, &str>(
                    1,
                    sub0,
                    2,
                    CudaExchange::Staged,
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

        let Some(_guard) = cuda_pair() else { return };
        let (mut group, activity) = open_pair(CudaCollectiveConfig::new(vec![0, 1]));
        assert!(group.supports_whole_step_graph());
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
                    let mut rank_ops = vec![gate_wait(&group, rank)];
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
                    activity.rank_completed(
                        rank,
                        group.contexts[rank].stream_synchronize(&group.streams[rank]),
                    );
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
        let Some(_guard) = cuda_pair() else { return };
        let (mut group, activity) = open_pair(CudaCollectiveConfig::new(vec![0, 1]));
        assert!(group.supports_whole_step_graph());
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

        // Dispatch both waits against the preserved mapping. Release even a
        // partial submission before propagating an enqueue error.
        let waits = [0, 1].map(|rank| gate_wait(&group, rank));
        let launches = [0, 1].map(|rank| unsafe {
            // SAFETY: the active gate and its kernel module outlive the waits.
            waits[rank].launch_on_peer_stream(&group.contexts[rank], &group.streams[rank])
        });
        group.commit_all_launched(&gate).unwrap();
        let completions = [0, 1].map(|rank| group.contexts[rank].stream_synchronize(&group.streams[rank]));
        for launch in launches {
            launch.unwrap();
        }
        activity.group_completed(completions.into_iter().collect::<Result<(), _>>());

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
        let Some(_guard) = cuda_pair() else { return };
        let (group, activity) = open_pair(CudaCollectiveConfig::new(vec![0, 1]));
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };

        let width = BLOCK_THREADS as usize;
        let mut signed_zero = vec![-1.0; width + 1];
        signed_zero[width - 1] = -0.0;
        signed_zero[width] = 0.0;
        // Lane one replaces its first NaN with its second. In the final
        // tree merge that lane wins over the NaN from the upper half.
        let winner = f32::from_bits(0xffc0_1234);
        let mut nan_tree = vec![f32::INFINITY; width * 2 + 2];
        nan_tree[1] = f32::from_bits(0x7fc0_1111);
        nan_tree[width / 2] = f32::from_bits(0x7fc0_2222);
        nan_tree[width + 1] = winner;

        let cases = [
            ("empty", Vec::new(), f32::NEG_INFINITY, u32::MAX),
            ("all_nan", vec![f32::NAN; 17], f32::NAN, u32::MAX),
            ("partial_nan", vec![1.0, 5.0, f32::NAN, 9.0, 2.0], f32::NAN, u32::MAX),
            ("nan_tree", nan_tree, winner, u32::MAX),
            ("all_neg_inf", vec![f32::NEG_INFINITY; 17], f32::NEG_INFINITY, 0),
            ("tied_max", vec![1.0, 7.0, 3.0, 7.0], 7.0, 1),
            ("signed_zero", signed_zero, -0.0, BLOCK_THREADS - 1),
        ];
        for (label, logits, expected, expected_index) in cases {
            // Keep a valid pointer even when the kernel must issue no reads.
            let dev = group.contexts[0].alloc_device(logits.len().max(1) * 4).unwrap();
            if !logits.is_empty() {
                group.contexts[0]
                    .upload_sync(dev.device_ptr(), &to_bytes(&logits))
                    .unwrap();
            }
            let op = group.argmax_op(0, dev.device_ptr(), logits.len()).unwrap();
            // SAFETY: `op` targets `group.contexts[0]` and `dev` + `argmax_stage`
            // outlive `stream_synchronize` below.
            unsafe {
                op.launch_on_peer_stream(&group.contexts[0], &group.streams[0])
                    .unwrap();
            }
            activity.rank_completed(0, group.contexts[0].stream_synchronize(&group.streams[0]));
            let (val, idx) = group.read_argmax_f32(0).unwrap();
            assert_eq!(
                (val.to_bits(), idx),
                (expected.to_bits(), expected_index),
                "{label}: got ({val}, {idx})",
            );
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
        let Some(_guard) = cuda_pair() else { return };
        let (mut group, activity) = open_pair(CudaCollectiveConfig::new(vec![0, 1]));
        assert!(group.supports_whole_step_graph());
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
                let start_op = gate_wait(&group, r);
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
                    activity.rank_completed(r, group.contexts[r].stream_synchronize(&group.streams[r]));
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
        let mut lc = PipelinedPrefillLifecycle::<()>::default();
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
        let mut lc = PipelinedPrefillLifecycle::<()>::default();
        let streams = [0x100usize, 0x200usize];
        let wrong_streams = [0x100usize, 0x300usize];

        // Finishing an unstarted sub-slot MUST be rejected.
        assert!(lc.prepare_finish(0, 256, streams).is_err());

        // First start on sub 0 marks sub_in_use[0] = true and owns stream IDs.
        assert!(!lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, CollectiveWirePrecision::ExactF32).unwrap();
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
        lc.commit_start(1, 256, CollectiveWirePrecision::ExactF32).unwrap();
        assert_eq!(lc.sub_in_use(), [true, true]);

        // Finishing sub 0 with matching count and streams succeeds; reusing sub 0
        // then reports reusing = true.
        assert_eq!(
            lc.prepare_finish(0, 256, streams).unwrap(),
            CollectiveWirePrecision::ExactF32
        );
        lc.commit_finish(0).unwrap();
        assert!(lc.prepare_finish(0, 256, streams).is_err());
        assert!(lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, CollectiveWirePrecision::ExactF32).unwrap();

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
        let mut lc = PipelinedPrefillLifecycle::<()>::default();
        let streams = [0x100usize, 0x200usize];
        let mut group_precision = CollectiveWirePrecision::LossyBf16;

        // Start flight on sub 0 with LossyBf16.
        assert!(!lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, group_precision).unwrap();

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
        lc.commit_finish(0).unwrap();

        // Subsequent flight on sub 0 snapshots the new ExactF32 precision.
        assert!(lc.prepare_start(0, streams).unwrap());
        lc.commit_start(0, 256, group_precision).unwrap();
        assert_eq!(
            lc.prepare_finish(0, 256, streams).unwrap(),
            CollectiveWirePrecision::ExactF32
        );
        lc.commit_finish(0).unwrap();
        lc.complete_drain(Ok(())).unwrap();
    }

    #[test]
    fn pipelined_prefill_lifecycle_partial_issue_enters_drain_only_until_drained() {
        let mut lc = PipelinedPrefillLifecycle::<()>::default();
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
        lc.commit_start(0, 256, CollectiveWirePrecision::LossyBf16).unwrap();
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
        lc.commit_start(0, 256, CollectiveWirePrecision::ExactF32).unwrap();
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
            assert_eq!(len, (4 * 1024 * 1024) / PREFILL_PIPE_CHUNKS);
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
    fn pipelined_prefill_chunk_count_uses_two_chunks_for_two_microbatch_and_four_for_unsplit() {
        assert_eq!(CudaCollectiveGroup::pipelined_prefill_chunk_count(0, false), 0);
        assert_eq!(
            CudaCollectiveGroup::pipelined_prefill_chunk_count(
                PREFILL_PIPE_CHUNK_THRESHOLD_BYTES - 4,
                false,
            ),
            1
        );
        assert_eq!(
            CudaCollectiveGroup::pipelined_prefill_chunk_count(
                PREFILL_PIPE_CHUNK_THRESHOLD_BYTES - 4,
                true,
            ),
            1
        );
        assert_eq!(
            CudaCollectiveGroup::pipelined_prefill_chunk_count(4 * 1024 * 1024, false),
            4
        );
        assert_eq!(
            CudaCollectiveGroup::pipelined_prefill_chunk_count(4 * 1024 * 1024, false),
            PREFILL_PIPE_MAX_CHUNKS
        );
        assert_eq!(
            CudaCollectiveGroup::pipelined_prefill_chunk_count(4 * 1024 * 1024, true),
            2
        );
        assert_eq!(
            CudaCollectiveGroup::pipelined_prefill_chunk_count(4 * 1024 * 1024, true),
            PREFILL_PIPE_TWO_MICROBATCH_CHUNKS
        );
        assert_eq!(
            CollectiveGroup::pipelined_prefill_chunk_count(2_621_440, true),
            2
        );
    }

    #[test]
    fn contiguous_control_span_coalesces_adjacent_and_rejects_gaps() {
        let a = [1u8; 4];
        let b = [2u8; 16];
        let c = [3u8; 8];
        // Strictly adjacent (gap == 0): 0x1000..0x1004, 0x1004..0x1014, 0x1014..0x101c -> len 28.
        assert_eq!(
            contiguous_control_span(&[(0x1000, &a), (0x1004, &b), (0x1014, &c)]),
            Some((0x1000, 28))
        );
        // Any non-zero gap (even <= 64 bytes) MUST be rejected so gap bytes are never overwritten.
        assert_eq!(
            contiguous_control_span(&[(0x1000, &a), (0x1005, &b)]),
            None
        );
        assert_eq!(
            contiguous_control_span(&[(0x1000, &a), (0x1040, &b), (0x1080, &c)]),
            None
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

    #[test]
    fn poisoned_group_drop_retains_prefill_staging_while_clean_drop_releases() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };

        struct PrefillWitness(Arc<AtomicBool>);
        impl Drop for PrefillWitness {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        // Exact-tip drop policy model mirroring `CudaCollectiveGroup::drop`:
        // `self.prefill` MUST be retained via `retain_staging_if(self.poisoned, ...)`
        // when `poisoned == true` (e.g. partial multi-rank `submit_prefill_dma`
        // failure leaves in-flight GPU DMA referencing `self.prefill`), whereas
        // clean drop (or non-poisoned stream-slot quarantine) releases `self.prefill`.
        struct DropModel {
            poisoned: bool,
            stream_slots: StreamSubSlotController,
            prefill: Option<PrefillWitness>,
            stream_prefill: [Option<PrefillWitness>; PING_PONG_SUBSLOTS],
        }
        impl Drop for DropModel {
            fn drop(&mut self) {
                if !self.poisoned && !self.stream_slots.has_any_quarantined() {
                    return;
                }
                retain_staging_if(self.poisoned, &mut self.prefill);
                for sub in 0..PING_PONG_SUBSLOTS {
                    retain_staging_if(
                        self.poisoned || self.stream_slots.is_quarantined(sub),
                        &mut self.stream_prefill[sub],
                    );
                }
            }
        }

        // Case 1: Clean group -> `prefill` and both `stream_prefill` backings drop normally.
        let clean_prefill = Arc::new(AtomicBool::new(false));
        let clean_sp0 = Arc::new(AtomicBool::new(false));
        let clean_sp1 = Arc::new(AtomicBool::new(false));
        {
            let _g = DropModel {
                poisoned: false,
                stream_slots: StreamSubSlotController::new(),
                prefill: Some(PrefillWitness(Arc::clone(&clean_prefill))),
                stream_prefill: [
                    Some(PrefillWitness(Arc::clone(&clean_sp0))),
                    Some(PrefillWitness(Arc::clone(&clean_sp1))),
                ],
            };
        }
        assert!(clean_prefill.load(Ordering::SeqCst), "clean drop must release prefill staging");
        assert!(clean_sp0.load(Ordering::SeqCst), "clean drop must release stream_prefill[0]");
        assert!(clean_sp1.load(Ordering::SeqCst), "clean drop must release stream_prefill[1]");

        // Case 2: Poisoned group (`self.poisoned = true`) -> `prefill` AND both
        // `stream_prefill` backings MUST be retained across Drop.
        let poisoned_prefill = Arc::new(AtomicBool::new(false));
        let poisoned_sp0 = Arc::new(AtomicBool::new(false));
        let poisoned_sp1 = Arc::new(AtomicBool::new(false));
        {
            let _g = DropModel {
                poisoned: true,
                stream_slots: StreamSubSlotController::new(),
                prefill: Some(PrefillWitness(Arc::clone(&poisoned_prefill))),
                stream_prefill: [
                    Some(PrefillWitness(Arc::clone(&poisoned_sp0))),
                    Some(PrefillWitness(Arc::clone(&poisoned_sp1))),
                ],
            };
        }
        assert!(
            !poisoned_prefill.load(Ordering::SeqCst),
            "poisoned Drop MUST retain self.prefill staging (in-flight DMA safety)"
        );
        assert!(
            !poisoned_sp0.load(Ordering::SeqCst),
            "poisoned Drop MUST retain stream_prefill[0]"
        );
        assert!(
            !poisoned_sp1.load(Ordering::SeqCst),
            "poisoned Drop MUST retain stream_prefill[1]"
        );

        // Case 3: Non-poisoned group with only stream sub-slot 0 quarantined ->
        // `prefill` and healthy `stream_prefill[1]` drop normally while
        // quarantined `stream_prefill[0]` is retained.
        let q_prefill = Arc::new(AtomicBool::new(false));
        let q_sp0 = Arc::new(AtomicBool::new(false));
        let q_sp1 = Arc::new(AtomicBool::new(false));
        {
            let mut slots = StreamSubSlotController::new();
            let sub0 = slots.next_sub();
            let _ = slots.finish_or_drain::<_, &str>(
                1,
                sub0,
                2,
                CudaExchange::Bulk,
                Err(CollectiveError::Backend("partial enqueue".into())),
                |rank| if rank == 0 { Err("drain fail") } else { Ok(()) },
            );
            assert!(slots.is_quarantined(0));
            let _g = DropModel {
                poisoned: false,
                stream_slots: slots,
                prefill: Some(PrefillWitness(Arc::clone(&q_prefill))),
                stream_prefill: [
                    Some(PrefillWitness(Arc::clone(&q_sp0))),
                    Some(PrefillWitness(Arc::clone(&q_sp1))),
                ],
            };
        }
        assert!(q_prefill.load(Ordering::SeqCst), "non-poisoned drop should release prefill");
        assert!(!q_sp0.load(Ordering::SeqCst), "quarantined stream_prefill[0] must be retained");
        assert!(q_sp1.load(Ordering::SeqCst), "healthy stream_prefill[1] should drop normally");
    }

    #[test]
    fn lossy_bf16_preserves_rounded_epilogue_across_all_dispatch_paths() {
        use crate::dtype::{
            bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits_rn, f32_to_f16_bits_rn,
        };

        // Evaluates the exact arithmetic contract of the PTX kernel selected by
        // `ReduceDispatchPlan` so any dropped `p_mode` bits or non-mode kernel
        // selection on `LossyBf16` immediately fails on the witness.
        let eval_plan = |plan: ReduceDispatchPlan, partials: &[f32], dst_init: f32| -> f32 {
            let bf16_round = |x: f32| bf16_bits_to_f32(f32_to_bf16_bits_rn(x));
            let f16_round = |x: f32| f16_bits_to_f32(f32_to_f16_bits_rn(x));
            let (is_lossy_bf16, has_mode_param, fixed_overwrite) = match plan.kernel {
                ReduceKernelKind::Fused1CtaF32_2 => (false, true, false),
                ReduceKernelKind::Fused1CtaBf16_2 => (true, true, false),
                ReduceKernelKind::ReduceAddV4F32_2
                | ReduceKernelKind::ReduceAddF32_2
                | ReduceKernelKind::ReduceAddF32N => (false, false, false),
                ReduceKernelKind::ReduceStoreV4F32_2
                | ReduceKernelKind::ReduceF32_2
                | ReduceKernelKind::ReduceF32N => (false, false, true),
                ReduceKernelKind::ReduceModeV4F32_2
                | ReduceKernelKind::ReduceModeF32_2
                | ReduceKernelKind::ReduceModeF32N => (false, true, false),
                ReduceKernelKind::ReduceAddBf16V4_2
                | ReduceKernelKind::ReduceAddF32FromBf16_2
                | ReduceKernelKind::ReduceAddF32FromBf16N => (true, false, false),
                ReduceKernelKind::ReduceStoreBf16V4_2
                | ReduceKernelKind::ReduceStoreF32FromBf16_2
                | ReduceKernelKind::ReduceStoreF32FromBf16N => (true, false, true),
                ReduceKernelKind::ReduceModeBf16V4_2
                | ReduceKernelKind::ReduceModeF32FromBf16_2
                | ReduceKernelKind::ReduceModeF32FromBf16N => (true, true, false),
            };
            let mut sum = 0.0f32;
            for &p in partials {
                let wire_p = if is_lossy_bf16 { bf16_round(p) } else { p };
                sum += wire_p;
            }
            let (overwrite, rounding_bits) = if has_mode_param {
                let code = plan
                    .mode_code
                    .expect("mode kernel dispatch must supply mode_code");
                ((code & 1) != 0, code >> 1)
            } else {
                assert!(
                    plan.mode_code.is_none(),
                    "non-mode kernel must not supply mode_code"
                );
                (fixed_overwrite, 0)
            };
            let post_round = match rounding_bits {
                0 => sum,
                1 => bf16_round(sum),
                2 => f16_round(sum),
                other => panic!("unexpected p_mode rounding bits {other}"),
            };
            if overwrite {
                post_round
            } else {
                dst_init + post_round
            }
        };

        // Astra m4gett #1 exact witness:
        // p0 = 1.0, p1 = 2^-8 (both BF16-exact), residual = 0.0.
        // 1.0 + 2^-8 = 1.00390625 is the exact midpoint between 1.0 (even) and
        // 1.0 + 2^-7 (odd), so BF16-RNE MUST produce 1.0 (0x3f800000), NOT 1.00390625.
        let p0 = 1.0_f32;
        let p1_bf16_mid = 2.0_f32.powi(-8); // 0.00390625
        let p1_f16_mid = 2.0_f32.powi(-11); // 0.00048828125 (both BF16-exact and F16-exact)
        let res_non_zero = 2.0_f32.powi(-9); // distinguishes pre-residual vs post-residual rounding

        assert_eq!(bf16_bits_to_f32(f32_to_bf16_bits_rn(p0)).to_bits(), p0.to_bits());
        assert_eq!(
            bf16_bits_to_f32(f32_to_bf16_bits_rn(p1_bf16_mid)).to_bits(),
            p1_bf16_mid.to_bits()
        );
        assert_eq!(
            bf16_bits_to_f32(f32_to_bf16_bits_rn(p1_f16_mid)).to_bits(),
            p1_f16_mid.to_bits()
        );
        assert_eq!((p0 + p1_bf16_mid).to_bits(), 0x3f80_8000);
        assert_eq!(p0.to_bits(), 0x3f80_0000);

        let all_plans = |precision: CollectiveWirePrecision, mode: ReduceWriteMode| {
            [
                ("fused_1cta_p2", plan_fused_1cta_dispatch(precision, mode), vec![p0, p1_bf16_mid]),
                (
                    "reduce_v4_p2",
                    plan_reduce_dispatch(precision, 2, true, mode),
                    vec![p0, p1_bf16_mid],
                ),
                (
                    "reduce_scalar_p2",
                    plan_reduce_dispatch(precision, 2, false, mode),
                    vec![p0, p1_bf16_mid],
                ),
                (
                    "reduce_scalar_p4",
                    plan_reduce_dispatch(precision, 4, false, mode),
                    vec![p0, p1_bf16_mid, 0.0, 0.0],
                ),
            ]
        };

        for precision in [
            CollectiveWirePrecision::ExactF32,
            CollectiveWirePrecision::LossyBf16,
        ] {
            // 1. AddResidualRounded(Bf16): residual=0.0 -> 1.0 (0x3f800000), NOT 1.00390625.
            let add_bf16 = ReduceWriteMode::AddResidualRounded(ReduceRounding::Bf16);
            for (path, plan, partials) in all_plans(precision, add_bf16) {
                assert_eq!(
                    plan.mode_code,
                    Some(add_bf16.ptx_code()),
                    "{precision:?} {path}: AddResidualRounded(Bf16) must preserve full p_mode"
                );
                let out_zero = eval_plan(plan, &partials, 0.0);
                assert_eq!(
                    out_zero.to_bits(),
                    0x3f80_0000,
                    "{precision:?} {path}: expected 1.0 (0x3f800000), got {out_zero} ({:#010x})",
                    out_zero.to_bits()
                );
                let out_nz = eval_plan(plan, &partials, res_non_zero);
                assert_eq!(
                    out_nz.to_bits(),
                    (1.0_f32 + res_non_zero).to_bits(),
                    "{precision:?} {path}: rounding must happen BEFORE residual add"
                );
            }

            // 2. OverwriteDstRounded(Bf16): NaN dst overwritten with 1.0 (0x3f800000).
            let ow_bf16 = ReduceWriteMode::OverwriteDstRounded(ReduceRounding::Bf16);
            for (path, plan, partials) in all_plans(precision, ow_bf16) {
                assert_eq!(
                    plan.mode_code,
                    Some(ow_bf16.ptx_code()),
                    "{precision:?} {path}: OverwriteDstRounded(Bf16) must preserve full p_mode"
                );
                let out = eval_plan(plan, &partials, f32::NAN);
                assert_eq!(
                    out.to_bits(),
                    0x3f80_0000,
                    "{precision:?} {path}: expected 1.0 (0x3f800000), got {out} ({:#010x})",
                    out.to_bits()
                );
            }

            // 3. F16 rounding modes under both ExactF32 and LossyBf16.
            for mode in [
                ReduceWriteMode::AddResidualRounded(ReduceRounding::F16),
                ReduceWriteMode::OverwriteDstRounded(ReduceRounding::F16),
            ] {
                for (path, plan, mut partials) in all_plans(precision, mode) {
                    partials[1] = p1_f16_mid;
                    assert_eq!(
                        plan.mode_code,
                        Some(mode.ptx_code()),
                        "{precision:?} {path}: {mode:?} must preserve full p_mode"
                    );
                    let dst_init = if mode.is_overwrite() { f32::NAN } else { 0.0 };
                    let out = eval_plan(plan, &partials, dst_init);
                    assert_eq!(
                        out.to_bits(),
                        0x3f80_0000,
                        "{precision:?} {path} {mode:?}: expected F16-RNE 1.0 (0x3f800000), got {out}",
                    );
                }
            }

            // 4. Unrounded modes still produce unrounded FP32 sum 1.00390625.
            for mode in [ReduceWriteMode::AddResidual, ReduceWriteMode::OverwriteDst] {
                for (path, plan, partials) in all_plans(precision, mode) {
                    let dst_init = if mode.is_overwrite() { f32::NAN } else { 0.0 };
                    let out = eval_plan(plan, &partials, dst_init);
                    assert_eq!(
                        out.to_bits(),
                        (p0 + p1_bf16_mid).to_bits(),
                        "{precision:?} {path} {mode:?}: unrounded sum must remain 1.00390625",
                    );
                }
            }
        }
    }

    #[test]
    fn direct_p2p_prefill_war_hazard_blocks_fast_rank_until_slow_peer_finishes_read() {
        use std::collections::{HashMap, HashSet, VecDeque};

        #[derive(Clone, Debug)]
        enum StreamOp {
            Record(PrefillEventId),
            Wait(PrefillEventId),
            CopyPeer { reader: usize, owner: usize },
            ReduceInPlace { rank: usize },
        }

        struct SimExchange {
            queues: Vec<VecDeque<StreamOp>>,
            recorded: HashSet<PrefillEventId>,
            device_buf: Vec<f32>,
            dev_recv: Vec<Vec<f32>>,
            reduced: Vec<bool>,
        }

        impl SimExchange {
            fn new(initial: Vec<f32>) -> Self {
                let ranks = initial.len();
                Self {
                    queues: vec![VecDeque::new(); ranks],
                    recorded: HashSet::new(),
                    device_buf: initial,
                    dev_recv: vec![vec![f32::NAN; ranks]; ranks],
                    reduced: vec![false; ranks],
                }
            }

            /// Advance `rank`'s stream until it finishes, blocks on an unrecorded
            /// event, or (optionally) hits `stop_before_copy_from_owner` to
            /// simulate a slow peer stalled right before reading `owner`.
            fn step_rank(
                &mut self,
                rank: usize,
                stop_before_copy_from_owner: Option<usize>,
            ) -> bool {
                let mut progressed = false;
                while let Some(front) = self.queues[rank].front().cloned() {
                    match front {
                        StreamOp::Record(ev) => {
                            self.queues[rank].pop_front();
                            self.recorded.insert(ev);
                            progressed = true;
                        }
                        StreamOp::Wait(ev) => {
                            if !self.recorded.contains(&ev) {
                                break;
                            }
                            self.queues[rank].pop_front();
                            progressed = true;
                        }
                        StreamOp::CopyPeer { reader, owner } => {
                            if stop_before_copy_from_owner == Some(owner) {
                                break;
                            }
                            self.queues[rank].pop_front();
                            self.dev_recv[reader][owner] = self.device_buf[owner];
                            progressed = true;
                        }
                        StreamOp::ReduceInPlace { rank: r } => {
                            self.queues[rank].pop_front();
                            let mut sum = 0.0f32;
                            for p in 0..self.device_buf.len() {
                                let v = if p == r {
                                    self.device_buf[r]
                                } else {
                                    self.dev_recv[r][p]
                                };
                                sum += v;
                            }
                            self.device_buf[r] = sum;
                            self.reduced[r] = true;
                            progressed = true;
                        }
                    }
                }
                progressed
            }
        }

        struct SimDriver<'a> {
            queues: &'a mut [VecDeque<StreamOp>],
            events_seen: HashMap<PrefillEventId, usize>,
        }

        impl PrefillExchangeDriver for SimDriver<'_> {
            fn record_event(
                &mut self,
                rank: usize,
                event: PrefillEventId,
            ) -> Result<(), CollectiveError> {
                self.events_seen.insert(event, rank);
                self.queues[rank].push_back(StreamOp::Record(event));
                Ok(())
            }

            fn wait_event(
                &mut self,
                rank: usize,
                event: PrefillEventId,
            ) -> Result<(), CollectiveError> {
                self.queues[rank].push_back(StreamOp::Wait(event));
                Ok(())
            }

            fn copy_peer(
                &mut self,
                reader: usize,
                owner: usize,
                _payload_bytes: usize,
            ) -> Result<(), CollectiveError> {
                self.queues[reader].push_back(StreamOp::CopyPeer { reader, owner });
                Ok(())
            }

            fn copy_dtoh(&mut self, _rank: usize, _payload_bytes: usize) -> Result<(), CollectiveError> {
                unreachable!("DirectP2p test")
            }

            fn copy_htod(
                &mut self,
                _rank: usize,
                _peer: usize,
                _payload_bytes: usize,
            ) -> Result<(), CollectiveError> {
                unreachable!("DirectP2p test")
            }
        }

        // Case 1 (P = 2): rank 1 stalls right before copying rank 0's source
        // buffer. Fast rank 0 MUST be blocked before its in-place reduction so
        // device_buf[0] remains 10.0 until rank 1 finishes its peer read.
        let mut sim = SimExchange::new(vec![10.0, 25.0]);
        {
            let mut driver = SimDriver {
                queues: &mut sim.queues,
                events_seen: HashMap::new(),
            };
            execute_prefill_exchange(&mut driver, 2, true, 256 * 1024).unwrap();
        }
        for rank in 0..2 {
            sim.queues[rank].push_back(StreamOp::ReduceInPlace { rank });
        }

        // Rank 1 publishes Ready(1), waits Ready(0) (not yet recorded), stalls.
        sim.step_rank(1, Some(0));
        // Fast rank 0 runs Ready(0), Wait(Ready(1)), CopyPeer(0 <- 1), Record(P2pReadDone(0, 1)),
        // then MUST block on Wait(P2pReadDone(1, 0)) before ReduceInPlace(0).
        sim.step_rank(0, None);
        assert!(
            !sim.reduced[0],
            "fast rank 0 must not execute in-place reduction before slow peer 1 finishes reading"
        );
        assert_eq!(
            sim.device_buf[0], 10.0,
            "fast rank 0 must preserve source partial 10.0 while peer 1 has not read it"
        );

        // Advance rank 1 up to (but not executing) CopyPeer(1 <- 0); rank 0 is still blocked.
        sim.step_rank(1, Some(0));
        sim.step_rank(0, None);
        assert!(!sim.reduced[0]);
        assert_eq!(sim.device_buf[0], 10.0);

        // Unstall rank 1 and drain all queues.
        while sim.step_rank(1, None) || sim.step_rank(0, None) {}
        assert_eq!(sim.reduced, vec![true, true]);
        assert_eq!(sim.device_buf, vec![35.0, 35.0]);

        // Case 2 (P = 4): ranks 0, 1, 2 race ahead while rank 3 is stalled
        // before reading rank 0's buffer. None of ranks 0..3 may overwrite rank 0's
        // partial until rank 3 reads it, and all 4 ranks must converge to exact sum.
        let initials = vec![1.0, 2.0, 4.0, 8.0];
        let mut sim4 = SimExchange::new(initials.clone());
        {
            let mut driver = SimDriver {
                queues: &mut sim4.queues,
                events_seen: HashMap::new(),
            };
            execute_prefill_exchange(&mut driver, 4, true, 256 * 1024).unwrap();
        }
        for rank in 0..4 {
            sim4.queues[rank].push_back(StreamOp::ReduceInPlace { rank });
        }

        // Advance rank 3 just up to Ready(3) (stalled before CopyPeer(3 <- 0)).
        sim4.step_rank(3, Some(0));
        // Advance fast ranks 0, 1, 2 repeatedly until quiescent.
        while sim4.step_rank(0, None) || sim4.step_rank(1, None) || sim4.step_rank(2, None) {}
        for (r, &init) in initials.iter().enumerate().take(3) {
            assert!(
                !sim4.reduced[r],
                "fast rank {r} must stay blocked before in-place overwrite while rank 3 is stalled"
            );
            assert_eq!(sim4.device_buf[r], init);
        }

        // Unstall rank 3 and drain all 4 ranks.
        loop {
            let mut any = false;
            for r in 0..4 {
                any |= sim4.step_rank(r, None);
            }
            if !any {
                break;
            }
        }
        assert_eq!(sim4.reduced, vec![true, true, true, true]);
        assert_eq!(sim4.device_buf, vec![15.0, 15.0, 15.0, 15.0]);
    }

    #[test]
    fn prefill_reduce_n_three_outstanding_async_enqueues_preserve_distinct_local_src() {
        use std::collections::{HashMap, HashSet, VecDeque};

        #[derive(Clone, Debug)]
        enum SimOp {
            WaitSubDone { rank: usize, peer: usize, sub: usize, gen: usize },
            RecordSubDone { rank: usize, sub: usize, gen: usize },
            RecordExch { ev: PrefillEventId, gen: usize },
            WaitExch { ev: PrefillEventId, gen: usize },
            CopyPeer { reader: usize, owner: usize, sub: usize, src_ptr: u64 },
            CopyDtoH { rank: usize, sub: usize, src_ptr: u64 },
            CopyHtoD { rank: usize, peer: usize, sub: usize },
            ReduceN {
                launch_idx: usize,
                sub: usize,
                rank: usize,
                mode: ReduceWriteMode,
                launch: ReduceNLaunch,
                param_bytes: Vec<u8>,
                param_offsets: Vec<usize>,
            },
        }

        struct SimState {
            ranks: usize,
            sub_ptr_tables: [Vec<u64>; PING_PONG_SUBSLOTS],
            sub_table_base: [u64; PING_PONG_SUBSLOTS],
            sub_dev_recv_addrs: [Vec<Vec<u64>>; PING_PONG_SUBSLOTS],
            queues: Vec<VecDeque<SimOp>>,
            sub_done_recorded: HashSet<(usize, usize, usize)>,
            exch_recorded: HashSet<(PrefillEventId, usize)>,
            mem_f32: HashMap<u64, Vec<f32>>,
            sub_host_stage: [Vec<Vec<f32>>; PING_PONG_SUBSLOTS],
            sub_dev_recv_data: [Vec<Vec<Vec<f32>>>; PING_PONG_SUBSLOTS],
            captured_reduces: Vec<Vec<(usize, usize, ReduceNLaunch, Vec<u8>, Vec<usize>)>>,
        }

        impl SimState {
            fn new(ranks: usize, elems: usize) -> Self {
                let peer_count = ranks - 1;
                let mut sub_ptr_tables = [Vec::new(), Vec::new()];
                let sub_table_base = [0x8000_0000u64, 0x9000_0000u64];
                let mut sub_dev_recv_addrs = [Vec::new(), Vec::new()];
                let mut sub_host_stage = [Vec::new(), Vec::new()];
                let mut sub_dev_recv_data = [Vec::new(), Vec::new()];
                for sub in 0..PING_PONG_SUBSLOTS {
                    let mut addrs = Vec::with_capacity(ranks);
                    for rank in 0..ranks {
                        let mut row = Vec::with_capacity(ranks);
                        for peer in 0..ranks {
                            let ptr = 0x1000_0000u64
                                + ((sub as u64) << 20)
                                + ((rank as u64) << 12)
                                + ((peer as u64) << 8);
                            row.push(ptr);
                        }
                        addrs.push(row);
                    }
                    let mut table = vec![0u64; ranks * peer_count];
                    for (rank, row) in table.chunks_exact_mut(peer_count).enumerate() {
                        write_peer_table_row(row, rank, ranks, |peer| addrs[rank][peer]).unwrap();
                    }
                    sub_ptr_tables[sub] = table;
                    sub_dev_recv_addrs[sub] = addrs;
                    sub_host_stage[sub] = vec![vec![f32::NAN; elems]; ranks];
                    sub_dev_recv_data[sub] = vec![vec![vec![f32::NAN; elems]; ranks]; ranks];
                }
                Self {
                    ranks,
                    sub_ptr_tables,
                    sub_table_base,
                    sub_dev_recv_addrs,
                    queues: vec![VecDeque::new(); ranks],
                    sub_done_recorded: HashSet::new(),
                    exch_recorded: HashSet::new(),
                    mem_f32: HashMap::new(),
                    sub_host_stage,
                    sub_dev_recv_data,
                    captured_reduces: vec![Vec::new(); 3],
                }
            }

            fn lookup_peer_from_table(&self, sub: usize, table_ptr: u64, peer_idx: usize) -> u64 {
                let off_bytes = (table_ptr - self.sub_table_base[sub]) as usize;
                let idx = off_bytes / 8 + peer_idx;
                self.sub_ptr_tables[sub][idx]
            }

            fn addr_to_dev_recv(&self, sub: usize, ptr: u64) -> (usize, usize) {
                for r in 0..self.ranks {
                    for p in 0..self.ranks {
                        if self.sub_dev_recv_addrs[sub][r][p] == ptr {
                            return (r, p);
                        }
                    }
                }
                panic!("address {ptr:#x} not found in immutable subslot {sub} dev_recv");
            }

            fn step_rank(&mut self, rank: usize) -> bool {
                let Some(front) = self.queues[rank].front().cloned() else {
                    return false;
                };
                match front {
                    SimOp::WaitSubDone { rank: w_rank, peer, sub, gen } => {
                        assert_eq!(w_rank, rank);
                        if !self.sub_done_recorded.contains(&(peer, sub, gen)) {
                            return false;
                        }
                        self.queues[rank].pop_front();
                    }
                    SimOp::RecordSubDone { rank: r, sub, gen } => {
                        self.queues[rank].pop_front();
                        self.sub_done_recorded.insert((r, sub, gen));
                    }
                    SimOp::RecordExch { ev, gen } => {
                        self.queues[rank].pop_front();
                        self.exch_recorded.insert((ev, gen));
                    }
                    SimOp::WaitExch { ev, gen } => {
                        if !self.exch_recorded.contains(&(ev, gen)) {
                            return false;
                        }
                        self.queues[rank].pop_front();
                    }
                    SimOp::CopyPeer { reader, owner, sub, src_ptr } => {
                        self.queues[rank].pop_front();
                        let data = self.mem_f32.get(&src_ptr).expect("valid p2p owner partial").clone();
                        self.sub_dev_recv_data[sub][reader][owner] = data;
                    }
                    SimOp::CopyDtoH { rank: r, sub, src_ptr } => {
                        self.queues[rank].pop_front();
                        let src = self.mem_f32.get(&src_ptr).expect("valid partial buffer").clone();
                        self.sub_host_stage[sub][r] = src;
                    }
                    SimOp::CopyHtoD { rank: r, peer, sub } => {
                        self.queues[rank].pop_front();
                        let data = self.sub_host_stage[sub][peer].clone();
                        self.sub_dev_recv_data[sub][r][peer] = data;
                    }
                    SimOp::ReduceN {
                        launch_idx,
                        sub,
                        rank: r,
                        mode,
                        launch,
                        param_bytes,
                        param_offsets,
                    } => {
                        self.queues[rank].pop_front();
                        // Decode directly from the captured PTX parameter buffer!
                        assert_eq!(param_offsets[..6], [0, 8, 16, 24, 28, 32]);
                        let read_u64 = |off: usize| -> u64 {
                            u64::from_le_bytes(param_bytes[off..off + 8].try_into().unwrap())
                        };
                        let read_u32 = |off: usize| -> u32 {
                            u32::from_le_bytes(param_bytes[off..off + 4].try_into().unwrap())
                        };
                        let dst_ptr = read_u64(param_offsets[0]);
                        let local_src_ptr = read_u64(param_offsets[1]);
                        let table_ptr = read_u64(param_offsets[2]);
                        let local_rank = read_u32(param_offsets[3]) as usize;
                        let p_ranks = read_u32(param_offsets[4]) as usize;
                        let count = read_u32(param_offsets[5]) as usize;
                        assert_eq!(local_rank, r);
                        assert_eq!(p_ranks, self.ranks);
                        assert_eq!(dst_ptr, launch.dst);
                        assert_eq!(local_src_ptr, launch.local_src);
                        assert_eq!(table_ptr, launch.table);
                        assert_eq!(count, launch.count as usize);
                        assert!(launch_idx < 3);
                        if let Some(&mode_off) = param_offsets.get(6) {
                            assert_eq!(read_u32(mode_off), mode.ptx_code());
                        }

                        let local_vals = self.mem_f32.get(&local_src_ptr).expect("local_src valid").clone();
                        let mut dst_vals = self.mem_f32.get(&dst_ptr).expect("dst valid").clone();
                        for i in 0..count {
                            let mut sum = 0.0f32;
                            let mut peer_cursor = 0usize;
                            for iter_rank in 0..p_ranks {
                                let v = if iter_rank == local_rank {
                                    local_vals[i]
                                } else {
                                    let peer_ptr =
                                        self.lookup_peer_from_table(sub, table_ptr, peer_cursor);
                                    peer_cursor += 1;
                                    let (rr, pp) = self.addr_to_dev_recv(sub, peer_ptr);
                                    assert_eq!(rr, r);
                                    assert_eq!(pp, iter_rank);
                                    self.sub_dev_recv_data[sub][rr][pp][i]
                                };
                                sum += v;
                            }
                            let rounded = match mode.rounding() {
                                None => sum,
                                Some(r) => r.round_f32(sum),
                            };
                            dst_vals[i] = if mode.is_overwrite() {
                                rounded
                            } else {
                                dst_vals[i] + rounded
                            };
                        }
                        self.mem_f32.insert(dst_ptr, dst_vals);
                    }
                }
                true
            }
        }

        struct EnqueueDriver<'a> {
            state: &'a mut SimState,
            launch_idx: usize,
            sub: usize,
            sub_gen: usize,
            exch_gen: usize,
            src_ptrs: &'a [u64],
            is_p2p: bool,
        }

        impl PrefillExchangeDriver for EnqueueDriver<'_> {
            fn record_event(
                &mut self,
                rank: usize,
                event: PrefillEventId,
            ) -> Result<(), CollectiveError> {
                self.state.queues[rank].push_back(SimOp::RecordExch {
                    ev: event,
                    gen: self.exch_gen,
                });
                Ok(())
            }

            fn wait_event(
                &mut self,
                rank: usize,
                event: PrefillEventId,
            ) -> Result<(), CollectiveError> {
                self.state.queues[rank].push_back(SimOp::WaitExch {
                    ev: event,
                    gen: self.exch_gen,
                });
                Ok(())
            }

            fn copy_peer(
                &mut self,
                reader: usize,
                owner: usize,
                _payload_bytes: usize,
            ) -> Result<(), CollectiveError> {
                assert!(self.is_p2p);
                self.state.queues[reader].push_back(SimOp::CopyPeer {
                    reader,
                    owner,
                    sub: self.sub,
                    src_ptr: self.src_ptrs[owner],
                });
                Ok(())
            }

            fn copy_dtoh(&mut self, rank: usize, _payload_bytes: usize) -> Result<(), CollectiveError> {
                self.state.queues[rank].push_back(SimOp::CopyDtoH {
                    rank,
                    sub: self.sub,
                    src_ptr: self.src_ptrs[rank],
                });
                Ok(())
            }

            fn copy_htod(
                &mut self,
                rank: usize,
                peer: usize,
                _payload_bytes: usize,
            ) -> Result<(), CollectiveError> {
                self.state.queues[rank].push_back(SimOp::CopyHtoD {
                    rank,
                    peer,
                    sub: self.sub,
                });
                Ok(())
            }
        }

        impl PrefillReduceDriver for EnqueueDriver<'_> {
            fn peer_recv_ptr(&self, rank: usize, peer: usize) -> u64 {
                self.state.sub_dev_recv_addrs[self.sub][rank][peer]
            }

            fn peer_table_ptr(&self, rank: usize) -> u64 {
                let peer_count = self.state.ranks - 1;
                self.state.sub_table_base[self.sub] + (rank * peer_count * 8) as u64
            }

            fn launch_reduce_2(
                &mut self,
                _rank: usize,
                _dtype: CollectiveDType,
                _addrs: [u64; 3],
                _count_u32: u32,
                _mode: ReduceWriteMode,
            ) -> Result<(), CollectiveError> {
                unreachable!("test exercises P >= 3 reduce_n path")
            }

            fn launch_reduce_n(
                &mut self,
                rank: usize,
                dtype: CollectiveDType,
                launch: ReduceNLaunch,
                mode: ReduceWriteMode,
            ) -> Result<(), CollectiveError> {
                let mode_code = if dtype == CollectiveDType::F32 {
                    plan_reduce_dispatch(
                        CollectiveWirePrecision::ExactF32,
                        launch.ranks as usize,
                        false,
                        mode,
                    )
                    .mode_code
                } else {
                    None
                };
                let (param_bytes, param_offsets) = launch.encode_kernel_params(mode_code);
                self.state.captured_reduces[self.launch_idx].push((
                    self.sub,
                    rank,
                    launch,
                    param_bytes.clone(),
                    param_offsets.clone(),
                ));
                self.state.queues[rank].push_back(SimOp::ReduceN {
                    launch_idx: self.launch_idx,
                    sub: self.sub,
                    rank,
                    mode,
                    launch,
                    param_bytes,
                    param_offsets,
                });
                Ok(())
            }
        }

        impl StreamPrefillDriver for EnqueueDriver<'_> {
            fn wait_sub_done(
                &mut self,
                rank: usize,
                peer: usize,
                sub: usize,
            ) -> Result<(), CollectiveError> {
                self.state.queues[rank].push_back(SimOp::WaitSubDone {
                    rank,
                    peer,
                    sub,
                    gen: self.sub_gen - 1,
                });
                Ok(())
            }

            fn record_sub_done(&mut self, rank: usize, sub: usize) -> Result<(), CollectiveError> {
                self.state.queues[rank].push_back(SimOp::RecordSubDone {
                    rank,
                    sub,
                    gen: self.sub_gen,
                });
                Ok(())
            }
        }

        for is_p2p in [false, true] {
            for ranks in [3usize, 4usize] {
            let elems = 4usize;
            let payload_bytes = 256 * 1024; // > DEFAULT_LOW_LATENCY_THRESHOLD_BYTES (prefill path)
            let mut sim = SimState::new(ranks, elems);
            let initial_tables = sim.sub_ptr_tables.clone();

            // Three distinct local partial & dst buffers per rank (one set per async enqueue).
            let mut partial_ptrs = vec![Vec::with_capacity(ranks); 3];
            let mut dst_ptrs = vec![Vec::with_capacity(ranks); 3];
            let mut host_partials = vec![vec![vec![0.0f32; elems]; ranks]; 3];
            let mut host_dst_init = vec![vec![0.0f32; elems]; 3];
            let modes = [
                ReduceWriteMode::AddResidual,
                ReduceWriteMode::OverwriteDst,
                ReduceWriteMode::AddResidualRounded(ReduceRounding::Bf16),
            ];

            let tiny = 2.0_f32.powi(-24);
            for launch_idx in 0..3 {
                let dst_init_val = match launch_idx {
                    0 => 0.125,
                    1 => f32::NAN,
                    _ => 0.25,
                };
                host_dst_init[launch_idx] = vec![dst_init_val; elems];
                for rank in 0..ranks {
                    let p_ptr = 0x5000_0000u64 + ((launch_idx as u64) << 20) + ((rank as u64) << 12);
                    let d_ptr = 0x6000_0000u64 + ((launch_idx as u64) << 20) + ((rank as u64) << 12);
                    partial_ptrs[launch_idx].push(p_ptr);
                    dst_ptrs[launch_idx].push(d_ptr);

                    // Include order-sensitive FP32 values: (tiny + tiny) + 1.0 != (1.0 + tiny) + tiny.
                    let vals = vec![
                        if rank < ranks - 1 { tiny } else { 1.0 } + (launch_idx as f32) * 0.5,
                        if rank == 0 { 1.0 } else { tiny } - (launch_idx as f32) * 0.25,
                        1.0 + if rank == 1 { 2.0_f32.powi(-8) } else { 0.0 },
                        ((rank + 1) as f32) * 1.5 + (launch_idx as f32) * 0.125,
                    ];
                    host_partials[launch_idx][rank] = vals.clone();
                    sim.mem_f32.insert(p_ptr, vals);
                    sim.mem_f32.insert(d_ptr, host_dst_init[launch_idx].clone());
                }
            }

            // Enqueue ALL 3 async prefill collectives BEFORE running ANY GPU work!
            // Ping-pong subslots: launch 0 -> sub 0, launch 1 -> sub 1, launch 2 -> sub 0.
            let mut ctrl = StreamSubSlotController::new();
            let mut sub_gen = [0usize; PING_PONG_SUBSLOTS];
            for launch_idx in 0..3 {
                let sub = ctrl.next_sub();
                let expected_sub = launch_idx % PING_PONG_SUBSLOTS;
                assert_eq!(sub, expected_sub);
                let reusing = ctrl.pending(sub);
                if reusing {
                    sub_gen[sub] += 1;
                }
                let mut driver = EnqueueDriver {
                    state: &mut sim,
                    launch_idx,
                    sub,
                    sub_gen: sub_gen[sub],
                    exch_gen: launch_idx,
                    src_ptrs: &partial_ptrs[launch_idx],
                    is_p2p,
                };
                execute_stream_prefill_collective(
                    &mut driver,
                    ranks,
                    sub,
                    reusing,
                    is_p2p,
                    CollectiveDType::F32,
                    elems as u32,
                    payload_bytes,
                    &partial_ptrs[launch_idx],
                    &dst_ptrs[launch_idx],
                    modes[launch_idx],
                )
                .unwrap();
                let _ticket = ctrl.issued(1, launch_idx as u64 + 1, CudaExchange::Staged);
            }

            // While ALL 3 launches are still queued and unexecuted on GPU:
            // 1) Shared peer pointer tables MUST NOT be mutated on CPU.
            assert_eq!(
                sim.sub_ptr_tables, initial_tables,
                "P={ranks}: mapped peer pointer tables must remain immutable across 3 async enqueues"
            );
            for sub in 0..PING_PONG_SUBSLOTS {
                assert_eq!(sim.sub_ptr_tables[sub].len(), ranks * (ranks - 1));
                for &entry in &sim.sub_ptr_tables[sub] {
                    for p_set in &partial_ptrs {
                        assert!(
                            !p_set.contains(&entry),
                            "peer pointer table must NEVER contain any per-launch local partial pointer"
                        );
                    }
                }
            }

            // 2) Launch 0 (sub 0), Launch 1 (sub 1), and Launch 2 (sub 0) MUST each
            //    retain their own distinct `p_local_src` in captured kernel parameters!
            for launch_idx in 0..3 {
                let expected_sub = launch_idx % PING_PONG_SUBSLOTS;
                let captures = &sim.captured_reduces[launch_idx];
                assert_eq!(captures.len(), ranks);
                for (rank, (sub, cap_rank, launch, param_bytes, param_offsets)) in
                    captures.iter().enumerate()
                {
                    assert_eq!(*sub, expected_sub);
                    assert_eq!(*cap_rank, rank);
                    assert_eq!(launch.local_src, partial_ptrs[launch_idx][rank]);
                    assert_eq!(launch.dst, dst_ptrs[launch_idx][rank]);
                    assert_eq!(launch.local_rank, rank as u32);
                    assert_eq!(launch.ranks, ranks as u32);
                    let decoded_local_src = u64::from_le_bytes(
                        param_bytes[param_offsets[1]..param_offsets[1] + 8]
                            .try_into()
                            .unwrap(),
                    );
                    assert_eq!(
                        decoded_local_src, partial_ptrs[launch_idx][rank],
                        "P={ranks} launch={launch_idx} rank={rank}: captured p_local_src overwritten!"
                    );
                }
            }

            // 3) Drain all 3 queued launches on simulated GPU streams (staggering rank 0
            //    initially behind peers so launch 0 is genuinely live when launch 2 enters),
            //    and assert bit-for-bit exactness across all P ranks for every launch!
            for _ in 0..4 {
                for r in 1..ranks {
                    sim.step_rank(r);
                }
            }
            loop {
                let mut progressed = false;
                for r in 0..ranks {
                    progressed |= sim.step_rank(r);
                }
                if !progressed {
                    break;
                }
            }
            assert!(
                sim.queues.iter().all(VecDeque::is_empty),
                "all GPU queues must drain cleanly without deadlock"
            );

            for launch_idx in 0..3 {
                let mode = modes[launch_idx];
                for i in 0..elems {
                    let mut sum = 0.0f32;
                    for rank in 0..ranks {
                        sum += host_partials[launch_idx][rank][i];
                    }
                    let rounded = match mode.rounding() {
                        None => sum,
                        Some(r) => r.round_f32(sum),
                    };
                    let expected = if mode.is_overwrite() {
                        rounded
                    } else {
                        host_dst_init[launch_idx][i] + rounded
                    };
                    for rank in 0..ranks {
                        let got = sim.mem_f32[&dst_ptrs[launch_idx][rank]][i];
                        assert_eq!(
                            got.to_bits(),
                            expected.to_bits(),
                            "P={ranks} launch={launch_idx} rank={rank} idx={i}: got {got} ({:#010x}) != expected {expected} ({:#010x})",
                            got.to_bits(),
                            expected.to_bits()
                        );
                    }
                }
            }
        }
        }
    }

    #[test]
    fn reduce_n_params_layout_and_lossy_bf16_local_f32_contract() {
        use crate::dtype::{bf16_bits_to_f32, f32_to_bf16_bits_rn};

        let launch = ReduceNLaunch {
            dst: 0x1111_2222_3333_4444,
            local_src: 0x5555_6666_7777_8888,
            table: 0x9999_aaaa_bbbb_cccc,
            local_rank: 2,
            ranks: 4,
            count: 17,
        };
        let (pb_no_mode, off_no_mode) = launch.encode_kernel_params(None);
        assert_eq!(pb_no_mode.len(), 36);
        assert_eq!(off_no_mode, vec![0, 8, 16, 24, 28, 32]);
        assert_eq!(u64::from_le_bytes(pb_no_mode[0..8].try_into().unwrap()), launch.dst);
        assert_eq!(u64::from_le_bytes(pb_no_mode[8..16].try_into().unwrap()), launch.local_src);
        assert_eq!(u64::from_le_bytes(pb_no_mode[16..24].try_into().unwrap()), launch.table);
        assert_eq!(u32::from_le_bytes(pb_no_mode[24..28].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(pb_no_mode[28..32].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(pb_no_mode[32..36].try_into().unwrap()), 17);

        let mode_code = ReduceWriteMode::AddResidualRounded(ReduceRounding::Bf16).ptx_code();
        let (pb_mode, off_mode) = launch.encode_kernel_params(Some(mode_code));
        assert_eq!(pb_mode.len(), 40);
        assert_eq!(off_mode, vec![0, 8, 16, 24, 28, 32, 36]);
        assert_eq!(u32::from_le_bytes(pb_mode[36..40].try_into().unwrap()), mode_code);

        for ranks in [3usize, 4, 8] {
            let plan = WholeStepLayoutPlan::plan(ranks, 4, 256, 0, 0).unwrap();
            let (_, ptr_table_bytes) = plan.grow_staging.unwrap();
            assert_eq!(ptr_table_bytes, ranks * PING_PONG_SUBSLOTS * (ranks - 1) * 8);

            for rank in 0..ranks {
                let mut row = vec![0u64; ranks - 1];
                write_peer_table_row(&mut row, rank, ranks, |peer| 0x1000 + peer as u64).unwrap();
                let expected: Vec<u64> = (0..ranks)
                    .filter(|&p| p != rank)
                    .map(|p| 0x1000 + p as u64)
                    .collect();
                assert_eq!(row, expected);
            }
        }

        // Verify `LossyBf16` P=4 rank-order `0..P-1` equivalence across all 4 ranks
        // when `p_local_src` is local FP32 (rounded in registers) and the `P-1`
        // immutable peer table holds BF16 wire entries.
        let ranks = 4usize;
        let tiny_bf16 = 2.0_f32.powi(-8);
        let partials_f32 = [tiny_bf16, tiny_bf16, 1.0_f32, 2.0_f32.powi(-7)];
        let wire_bf16: Vec<u16> = partials_f32
            .iter()
            .map(|&v| f32_to_bf16_bits_rn(v))
            .collect();
        let mut results = Vec::new();
        for rank in 0..ranks {
            let mut peer_table = vec![0u64; ranks - 1];
            write_peer_table_row(&mut peer_table, rank, ranks, |peer| peer as u64).unwrap();
            let mut sum = 0.0f32;
            let mut peer_cursor = 0usize;
            for iter in 0..ranks {
                let v = if iter == rank {
                    bf16_bits_to_f32(f32_to_bf16_bits_rn(partials_f32[rank]))
                } else {
                    let peer = peer_table[peer_cursor] as usize;
                    peer_cursor += 1;
                    bf16_bits_to_f32(wire_bf16[peer])
                };
                sum += v;
            }
            results.push(sum.to_bits());
        }
        assert!(results.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn whole_step_barrier_validation_rejects_unprepared_oob_and_stride_overflow() {
        let mut ws = WholeStepState::new();
        // 1. Unprepared (no active flight) -> InvalidFlight.
        assert!(matches!(
            ws.validate_barrier_all_reduce(2, 0, 0, 64, CollectiveWirePrecision::ExactF32),
            Err(CollectiveError::InvalidFlight)
        ));

        // 2. Active flight without allocated buffers -> Backend error.
        let gate = ws.controller.begin(4).unwrap();
        assert!(matches!(
            ws.validate_barrier_all_reduce(2, 0, 0, 64, CollectiveWirePrecision::ExactF32),
            Err(CollectiveError::Backend(_))
        ));

        // 3. Populate buffers for 4 barriers, capacity 64, stride 256 bytes.
        ws.flags_dev_ptrs = vec![0x1000, 0x2000];
        ws.staging_dev_ptrs = vec![0x3000, 0x4000];
        ws.flags_capacity_barriers = 64;
        ws.stage_stride_bytes = 256;

        // Rank out of bounds.
        assert!(matches!(
            ws.validate_barrier_all_reduce(2, 2, 0, 64, CollectiveWirePrecision::ExactF32),
            Err(CollectiveError::RankCountMismatch {
                expected: 2,
                actual: 2
            })
        ));
        // Valid boundary: barrier 3 (of 4), 64 F32 elems * 4 = 256 bytes == stride.
        assert!(ws
            .validate_barrier_all_reduce(2, 1, 3, 64, CollectiveWirePrecision::ExactF32)
            .is_ok());
        // barrier_idx == num_barriers (even though < flags_capacity_barriers) -> InvalidShape.
        assert!(matches!(
            ws.validate_barrier_all_reduce(2, 0, 4, 64, CollectiveWirePrecision::ExactF32),
            Err(CollectiveError::InvalidShape(_))
        ));
        // ExactF32 65 elems = 260 > 256 -> InvalidShape; LossyBf16 128 elems = 256 -> Ok; 129 -> Err.
        assert!(matches!(
            ws.validate_barrier_all_reduce(2, 0, 0, 65, CollectiveWirePrecision::ExactF32),
            Err(CollectiveError::InvalidShape(_))
        ));
        assert!(ws
            .validate_barrier_all_reduce(2, 0, 0, 128, CollectiveWirePrecision::LossyBf16)
            .is_ok());
        assert!(matches!(
            ws.validate_barrier_all_reduce(2, 0, 0, 129, CollectiveWirePrecision::LossyBf16),
            Err(CollectiveError::InvalidShape(_))
        ));
        // P > 2 missing ptr_table_dev_ptrs -> Backend error.
        ws.flags_dev_ptrs.push(0x5000);
        ws.staging_dev_ptrs.push(0x6000);
        assert!(matches!(
            ws.validate_barrier_all_reduce(3, 0, 0, 16, CollectiveWirePrecision::ExactF32),
            Err(CollectiveError::Backend(_))
        ));
        ws.ptr_table_dev_ptrs = vec![0x7000, 0x8000, 0x9000];
        assert!(ws
            .validate_barrier_all_reduce(3, 2, 3, 16, CollectiveWirePrecision::ExactF32)
            .is_ok());

        let _ = ws.controller.finish(gate, true).unwrap();
    }

    #[test]
    fn uses_batch_mem_op_honors_batch_mem_op_supported_on_direct_p2p_and_host_staged() {
        let p2p = CollectiveTransport::DirectP2p { verified: false };
        let hs_batch = CollectiveTransport::HostStaged {
            sync: HostSyncMode::BatchMemOp,
        };
        let hs_event = CollectiveTransport::HostStaged {
            sync: HostSyncMode::CudaEvent,
        };

        assert!(!should_use_batch_mem_op(p2p, false, true, true));
        assert!(should_use_batch_mem_op(p2p, true, true, true));
        assert!(!should_use_batch_mem_op(p2p, true, false, true));
        assert!(!should_use_batch_mem_op(p2p, true, true, false));
        assert!(should_use_batch_mem_op(hs_batch, true, true, true));
        assert!(!should_use_batch_mem_op(hs_batch, false, true, true));
        assert!(!should_use_batch_mem_op(hs_event, true, true, true));
    }

    #[test]
    fn resolve_cuda_sync_modes_separates_graph_and_stream_modes_and_fails_closed_on_incapable_force() {
        // Default with hardware BatchMemOp: graphs keep BatchMemOp while
        // non-graphed staged streams use CudaEvent.
        assert_eq!(
            resolve_cuda_sync_modes(None, true).unwrap(),
            (HostSyncMode::BatchMemOp, HostSyncMode::CudaEvent)
        );
        // Default without BatchMemOp capability: both fall back to CudaEvent.
        assert_eq!(
            resolve_cuda_sync_modes(None, false).unwrap(),
            (HostSyncMode::CudaEvent, HostSyncMode::CudaEvent)
        );
        // Forced CudaEvent succeeds regardless of BatchMemOp capability.
        assert_eq!(
            resolve_cuda_sync_modes(Some(HostSyncMode::CudaEvent), true).unwrap(),
            (HostSyncMode::CudaEvent, HostSyncMode::CudaEvent)
        );
        assert_eq!(
            resolve_cuda_sync_modes(Some(HostSyncMode::CudaEvent), false).unwrap(),
            (HostSyncMode::CudaEvent, HostSyncMode::CudaEvent)
        );
        // Forced BatchMemOp succeeds ONLY when hardware/local-mapping probe passed,
        // and fails closed when incapable.
        assert_eq!(
            resolve_cuda_sync_modes(Some(HostSyncMode::BatchMemOp), true).unwrap(),
            (HostSyncMode::BatchMemOp, HostSyncMode::BatchMemOp)
        );
        assert!(matches!(
            resolve_cuda_sync_modes(Some(HostSyncMode::BatchMemOp), false),
            Err(CollectiveError::Backend(_))
        ));
        // Non-CUDA TimelineSemaphore is rejected for CUDA-only groups.
        assert!(matches!(
            resolve_cuda_sync_modes(Some(HostSyncMode::TimelineSemaphore), true),
            Err(CollectiveError::Backend(_))
        ));

        assert!(should_use_stream_batch_mem_op(HostSyncMode::BatchMemOp, true, true));
        assert!(!should_use_stream_batch_mem_op(HostSyncMode::CudaEvent, true, true));
        assert!(!should_use_stream_batch_mem_op(HostSyncMode::BatchMemOp, false, true));
        assert!(!should_use_stream_batch_mem_op(HostSyncMode::BatchMemOp, true, false));

        assert_eq!(
            bulk_transport_for(CollectiveTransport::DirectP2p { verified: false }),
            CollectiveTransport::DirectP2p { verified: false }
        );
        assert_eq!(
            bulk_transport_for(CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            }),
            CollectiveTransport::HostStaged {
                sync: HostSyncMode::CudaEvent,
            }
        );
    }

    #[test]
    fn settle_rank_events_shares_one_deadline_and_settles_all_ranks_on_error() {
        // 1. Blocking mode (`None`): zero polls, settles all ranks even after rank 0 error.
        let mut blocked = Vec::new();
        let mut state = ();
        let err = settle_rank_events::<(), &str>(
            &mut state,
            3,
            None,
            |_, _| Ok(()),
            |_, _| panic!("blocking wait must never poll"),
            |_, rank| {
                blocked.push(rank);
                match rank {
                    0 => Err("rank 0 async error"),
                    2 => Err("rank 2 secondary error"),
                    _ => Ok(()),
                }
            },
        )
        .unwrap_err();
        assert_eq!(err, "rank 0 async error");
        assert_eq!(blocked, vec![0, 1, 2]);

        // 2. Staged polling completes without blocking when queries return Ready.
        let mut queries = [0usize; 2];
        let mut blocked = Vec::new();
        let res = settle_rank_events::<(), &str>(
            &mut state,
            2,
            Some(std::time::Duration::from_millis(10)),
            |_, _| Ok(()),
            |_, rank| {
                queries[rank] += 1;
                Ok(queries[rank] >= 2)
            },
            |_, rank| {
                blocked.push(rank);
                Ok(())
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(queries, [2, 2]);
        assert!(blocked.is_empty());

        // 3. One shared deadline across all ranks: once rank 0 expires the
        //    shared budget and blocks, rank 1 falls back immediately after a
        //    single NOT_READY query instead of spinning a second budget.
        let mut queries = [0usize; 2];
        let mut blocked = Vec::new();
        let res = settle_rank_events::<(), &str>(
            &mut state,
            2,
            Some(std::time::Duration::ZERO),
            |_, _| Ok(()),
            |_, rank| {
                queries[rank] += 1;
                Ok(false)
            },
            |_, rank| {
                blocked.push(rank);
                Ok(())
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(queries, [1, 1]);
        assert_eq!(blocked, vec![0, 1]);

        // 4. Real async query error surfaces immediately without retrying or
        //    blocking rank 0, while still settling remaining ranks.
        let mut queries = [0usize; 3];
        let mut blocked = Vec::new();
        let err = settle_rank_events::<(), &str>(
            &mut state,
            3,
            Some(std::time::Duration::from_millis(10)),
            |_, rank| {
                if rank == 1 {
                    Err("rank 1 activate failed")
                } else {
                    Ok(())
                }
            },
            |_, rank| {
                queries[rank] += 1;
                if rank == 0 {
                    Err("rank 0 illegal address")
                } else {
                    Ok(true)
                }
            },
            |_, rank| {
                blocked.push(rank);
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(err, "rank 0 illegal address");
        assert_eq!(queries, [1, 0, 1]);
        assert!(blocked.is_empty());
    }

    #[test]
    fn whole_step_drop_policy_always_retains_when_active_flight_exists() {
        // 1. Idle & unquarantined -> does not retain.
        let mut ctrl = WholeStepGateController::new();
        assert!(!ctrl.should_retain_on_drop());
        assert!(!ctrl.is_quarantined());

        // 2. Any active flight runs on caller-owned external compute streams, so
        //    Drop MUST always retain backings and quarantine without pretending
        //    internal streams prove external stream quiescence.
        let _gate = ctrl.begin(2).unwrap();
        assert!(ctrl.should_retain_on_drop());
        assert!(ctrl.is_quarantined());

        // 3. Cleanly finished flight -> does not retain.
        let mut ctrl2 = WholeStepGateController::new();
        let gate2 = ctrl2.begin(2).unwrap();
        assert_eq!(ctrl2.finish(gate2, true).unwrap(), (2, true));
        assert!(!ctrl2.should_retain_on_drop());
        assert!(!ctrl2.is_quarantined());

        // 4. Failed/quarantined finish -> retains even after active_flight clears.
        let mut ctrl3 = WholeStepGateController::new();
        let gate3 = ctrl3.begin(2).unwrap();
        assert_eq!(ctrl3.finish(gate3, false).unwrap(), (2, false));
        assert!(ctrl3.should_retain_on_drop());
        assert!(ctrl3.is_quarantined());
    }

    #[test]
    fn lifecycle_helpers_return_errors_instead_of_panicking() {
        let mut row = [0u64; 2];
        assert!(matches!(
            write_peer_table_row(&mut row, 3, 3, |p| p as u64),
            Err(CollectiveError::RankCountMismatch {
                expected: 3,
                actual: 3
            })
        ));
        assert!(matches!(
            write_peer_table_row(&mut row[..1], 0, 3, |p| p as u64),
            Err(CollectiveError::InvalidShape(_))
        ));

        let mut lc = PipelinedPrefillLifecycle::<()>::default();
        assert!(lc
            .commit_start(0, 128, CollectiveWirePrecision::ExactF32)
            .is_err());
        assert!(lc.commit_finish(0).is_err());
    }

    #[test]
    fn pipelined_all_reduce_dag_ops_structure_concurrency_rounding_and_anti_overwrite() {
        // 1. Flag slab sizing: 128 barriers * 8 chunks * 2 ranks + 128 * 2 rx_done
        //    at 64B stride == 147,456 B == 144 KiB exact.
        let (cap128, bytes128) = PipelinedDagFlagLayout::plan(2, 128, 0)
            .unwrap()
            .expect("initial flag slab allocation");
        assert_eq!(cap128, 128);
        assert_eq!(bytes128, 144 * 1024);
        assert_eq!(PipelinedDagFlagLayout::plan(2, 64, cap128).unwrap(), None);
        let (cap256, bytes256) = PipelinedDagFlagLayout::plan(2, 129, cap128)
            .unwrap()
            .expect("growth above 128 barriers");
        assert_eq!(cap256, 256);
        assert_eq!(bytes256, 288 * 1024);

        let host_stage = [0x1_0000_0000usize, 0x2_0000_0000usize];
        let stride = 8 * 1024 * 1024usize;
        let local_bf16 = 0x3_0000_0000u64;
        let peer_vram = 0x4_0000_0000u64;
        let flags_dev = 0x5_0000_0000u64;
        let partial_r0 = 0x6_0000_0000u64;
        let dst_r0 = 0x7_0000_0000u64;
        let partial_r1 = 0x8_0000_0000u64;
        let dst_r1 = 0x9_0000_0000u64;

        // 2. ExactF32, barrier 0 (prev = None), C = 8 chunks, 2 MiB payload.
        let elem_count = 512 * 1024;
        let p0_r0 = plan_pipelined_all_reduce_dag(
            0,
            2,
            0,
            0,
            None,
            elem_count,
            CollectiveWirePrecision::ExactF32,
            ReduceWriteMode::AddResidual,
            partial_r0,
            dst_r0,
            host_stage,
            stride,
            local_bf16,
            peer_vram,
            flags_dev,
            8,
        )
        .unwrap();
        let p0_r1 = plan_pipelined_all_reduce_dag(
            1,
            2,
            0,
            0,
            None,
            elem_count,
            CollectiveWirePrecision::ExactF32,
            ReduceWriteMode::AddResidual,
            partial_r1,
            dst_r1,
            host_stage,
            stride,
            local_bf16,
            peer_vram,
            flags_dev,
            8,
        )
        .unwrap();

        assert!(p0_r0.pack.is_none());
        assert!(p0_r0.tx_reuse_wait_flag_dev_addr.is_none());
        assert_eq!(p0_r0.tx_chunks.len(), 8);
        assert_eq!(p0_r0.rx_chunks.len(), 8);
        // Symmetric TX->RX flag pairing across ranks.
        for c in 0..8 {
            assert_eq!(p0_r0.tx_chunks[c].tx_flag_dev_addr, p0_r1.rx_chunks[c].wait_tx_flag_dev_addr);
            assert_eq!(p0_r1.tx_chunks[c].tx_flag_dev_addr, p0_r0.rx_chunks[c].wait_tx_flag_dev_addr);
            assert_eq!(p0_r0.tx_chunks[c].src_dev, partial_r0 + (c * 256 * 1024) as u64);
            assert_eq!(p0_r0.tx_chunks[c].dst_host, host_stage[0] + c * 256 * 1024);
            assert_eq!(p0_r0.rx_chunks[c].src_host, host_stage[1] + c * 256 * 1024);
            assert_eq!(p0_r0.rx_chunks[c].dst_dev, peer_vram + (c * 256 * 1024) as u64);
        }
        // Rank-order addition on ExactF32: rank 0 adds (partial_r0, peer_vram); rank 1 adds (peer_vram, partial_r1).
        assert_eq!(p0_r0.reduce.addrs, [dst_r0, partial_r0, peer_vram]);
        assert_eq!(p0_r1.reduce.addrs, [dst_r1, peer_vram, partial_r1]);
        assert_eq!(p0_r0.reduce.dispatch.kernel, ReduceKernelKind::ReduceAddV4F32_2);

        // 3. LossyBf16 + rounded ReduceWriteModes + sub reuse (`prev_b = Some(0)` at `b = 2`).
        for mode in [
            ReduceWriteMode::AddResidual,
            ReduceWriteMode::OverwriteDst,
            ReduceWriteMode::AddResidualRounded(ReduceRounding::Bf16),
            ReduceWriteMode::OverwriteDstRounded(ReduceRounding::Bf16),
            ReduceWriteMode::AddResidualRounded(ReduceRounding::F16),
            ReduceWriteMode::OverwriteDstRounded(ReduceRounding::F16),
        ] {
            let p2_r0 = plan_pipelined_all_reduce_dag(
                0,
                2,
                2,
                0,
                Some(0),
                elem_count,
                CollectiveWirePrecision::LossyBf16,
                mode,
                partial_r0,
                dst_r0,
                host_stage,
                stride,
                local_bf16,
                peer_vram,
                flags_dev,
                4,
            )
            .unwrap();
            let pack = p2_r0.pack.expect("LossyBf16 requires pack kernel");
            assert_eq!(pack.dst_bf16, local_bf16);
            assert_eq!(pack.src_f32, partial_r0);
            assert!(pack.use_v4);
            assert_eq!(p2_r0.tx_chunks[0].src_dev, local_bf16);
            // Must wait on peer's rx_done_flag[0][1] before overwriting host_stage[0][0].
            assert_eq!(
                p2_r0.tx_reuse_wait_flag_dev_addr,
                Some(p0_r1.rx_done_flag_dev_addr)
            );
            assert_eq!(p2_r0.tx_chunks.len(), 4);
            assert_eq!(p2_r0.rx_chunks.len(), 4);
            assert_eq!(p2_r0.reduce.dispatch, plan_reduce_dispatch(CollectiveWirePrecision::LossyBf16, 2, true, mode));
            if mode.rounding().is_some() {
                assert_eq!(p2_r0.reduce.dispatch.kernel, ReduceKernelKind::ReduceModeBf16V4_2);
                assert_eq!(p2_r0.reduce.dispatch.mode_code, Some(mode.ptx_code()));
            }
        }

        // 4. Construct explicit DAG dependency edges mirroring `push_pipelined_all_reduce_dag`
        //    across `b0` (`prev = None`) and `b2` (`prev = Some(b0)`) and verify reachability:
        //    - RX(b0) is NOT blocked behind TX(b0) (TX/RX run concurrently behind graph_entry/compute).
        //    - `pack(b2)` is strictly after `tx_done(b0)` (`local_bf16` anti-overwrite).
        //    - `tx_copy(b2, 0)` is strictly after `tx_reuse_wait(b2)` (`rx_done_flag[0][peer]` anti-overwrite on `host_stage`).
        //    - `rx_wait(b2, 0)` is strictly after `reduce(b0)` (`peer_vram` anti-overwrite).
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum Kind {
            Entry,
            Compute(usize),
            Pack(usize),
            TxReuseWait(usize),
            TxCopy(usize, usize),
            TxFlag(usize, usize),
            RxWait(usize, usize),
            RxCopy(usize, usize),
            RxDone(usize),
            Reduce(usize),
        }
        let mut nodes: Vec<(Kind, Vec<usize>)> = Vec::new();
        let mut add = |kind: Kind, deps: Vec<usize>| -> usize {
            let id = nodes.len();
            nodes.push((kind, deps));
            id
        };
        let entry = add(Kind::Entry, vec![]);
        let emit_barrier = |add: &mut dyn FnMut(Kind, Vec<usize>) -> usize,
                            b: usize,
                            plan: &PipelinedAllReduceDagPlan,
                            compute: usize,
                            prev_tx: Option<usize>,
                            prev_reduce: Option<usize>|
         -> (usize, usize, usize) {
            let tx_src = if plan.pack.is_some() {
                let mut d = vec![compute];
                if let Some(pt) = prev_tx {
                    d.push(pt);
                }
                add(Kind::Pack(b), d)
            } else {
                compute
            };
            let reuse_wait = plan.tx_reuse_wait_flag_dev_addr.map(|_| {
                add(Kind::TxReuseWait(b), vec![prev_tx.unwrap_or(entry)])
            });
            let mut prev_tx_c = None;
            for c in 0..plan.tx_chunks.len() {
                let deps = if c == 0 {
                    let mut d = vec![tx_src];
                    if let Some(rw) = reuse_wait {
                        d.push(rw);
                    }
                    d
                } else {
                    vec![prev_tx_c.unwrap()]
                };
                let tc = add(Kind::TxCopy(b, c), deps);
                let _tf = add(Kind::TxFlag(b, c), vec![tc]);
                prev_tx_c = Some(tc);
            }
            let tx_done = prev_tx_c.unwrap();

            let mut prev_rx_w = None;
            let mut prev_rx_c = None;
            for c in 0..plan.rx_chunks.len() {
                let wd = if c == 0 {
                    prev_reduce.unwrap_or(entry)
                } else {
                    prev_rx_w.unwrap()
                };
                let rw = add(Kind::RxWait(b, c), vec![wd]);
                let mut cd = vec![rw];
                if let Some(rc) = prev_rx_c {
                    cd.push(rc);
                }
                let rc = add(Kind::RxCopy(b, c), cd);
                prev_rx_w = Some(rw);
                prev_rx_c = Some(rc);
            }
            let last_rx_c = prev_rx_c.unwrap();
            let rx_done = add(Kind::RxDone(b), vec![last_rx_c]);
            let reduce = add(Kind::Reduce(b), vec![compute, last_rx_c]);
            (tx_done, rx_done, reduce)
        };

        let p2_plan = plan_pipelined_all_reduce_dag(
            0,
            2,
            2,
            0,
            Some(0),
            elem_count,
            CollectiveWirePrecision::LossyBf16,
            ReduceWriteMode::AddResidualRounded(ReduceRounding::Bf16),
            partial_r0,
            dst_r0,
            host_stage,
            stride,
            local_bf16,
            peer_vram,
            flags_dev,
            4,
        )
        .unwrap();

        let comp0 = add(Kind::Compute(0), vec![entry]);
        let (tx0, _rx0, red0) = emit_barrier(&mut add, 0, &p0_r0, comp0, None, None);
        let comp2 = add(Kind::Compute(2), vec![red0]);
        let (_tx2, _rx2, _red2) = emit_barrier(&mut add, 2, &p2_plan, comp2, Some(tx0), Some(red0));

        let reachable = |from: usize, to: usize| -> bool {
            let mut stack = vec![to];
            let mut seen = vec![false; nodes.len()];
            while let Some(cur) = stack.pop() {
                if cur == from {
                    return true;
                }
                if !seen[cur] {
                    seen[cur] = true;
                    stack.extend_from_slice(&nodes[cur].1);
                }
            }
            false
        };
        let find = |k: Kind| nodes.iter().position(|(kind, _)| *kind == k).unwrap();

        // Within b0: RX[0] does NOT depend on TX[0] (full-duplex concurrent Copy Engines).
        assert!(!reachable(find(Kind::TxCopy(0, 0)), find(Kind::RxCopy(0, 0))));
        assert!(!reachable(find(Kind::RxCopy(0, 0)), find(Kind::TxCopy(0, 0))));
        // Within b0: reduce(0) depends on BOTH comp0 and final RxCopy(0, 7).
        assert!(reachable(comp0, red0));
        assert!(reachable(find(Kind::RxCopy(0, 7)), red0));
        // Anti-overwrite invariants on subslot 0 reuse (b0 -> b2):
        let pack2 = find(Kind::Pack(2));
        let tx_reuse2 = find(Kind::TxReuseWait(2));
        let tx2_0 = find(Kind::TxCopy(2, 0));
        let rx2_0 = find(Kind::RxWait(2, 0));
        assert!(reachable(tx0, pack2), "pack(b2) must follow tx_done(b0) before writing local_bf16");
        assert!(reachable(tx_reuse2, tx2_0), "tx_copy(b2, 0) must follow rx_done_flag[b0][peer] wait");
        assert!(reachable(red0, rx2_0), "rx_wait(b2, 0) must follow reduce(b0) before writing peer_vram");

        // Invalid edge cases return explicit Err, never panic.
        assert!(matches!(
            plan_pipelined_all_reduce_dag(
                0, 2, 1, 0, Some(1), 64, CollectiveWirePrecision::ExactF32,
                ReduceWriteMode::AddResidual, partial_r0, dst_r0, host_stage,
                stride, local_bf16, peer_vram, flags_dev, 1,
            ),
            Err(CollectiveError::InvalidShape(_))
        ));
        assert!(matches!(
            plan_pipelined_all_reduce_dag(
                0, 2, 0, 0, None, 0, CollectiveWirePrecision::ExactF32,
                ReduceWriteMode::AddResidual, partial_r0, dst_r0, host_stage,
                stride, local_bf16, peer_vram, flags_dev, 1,
            ),
            Err(CollectiveError::InvalidShape(_))
        ));
    }

    #[test]
    fn pipelined_prefill_generation_bumps_strictly_on_reallocation() {
        #[derive(Debug)]
        struct FakeStaging {
            gen: u64,
            stride: usize,
            addr: u64,
        }

        let mut generation = 0u64;
        let mut lifecycle: PipelinedPrefillLifecycle<FakeStaging> =
            PipelinedPrefillLifecycle::default();
        let mut sync_calls = 0usize;

        // 1. First allocation bumps generation 0 -> 1.
        let alloc1 = grow_pipelined_prefill_state(
            lifecycle.staging().map(|s| s.stride),
            1024,
            &mut generation,
            &mut lifecycle,
            |_| {
                sync_calls += 1;
                Ok(())
            },
            |stride, gen| Ok(FakeStaging { gen, stride, addr: 0xDEAD_0000 }),
        )
        .unwrap();
        assert!(alloc1);
        assert_eq!(generation, 1);
        assert_eq!(lifecycle.staging().unwrap().gen, 1);
        assert_eq!(sync_calls, 0);

        // 2. Request <= existing stride does NOT reallocate and MUST NOT bump generation.
        let alloc2 = grow_pipelined_prefill_state(
            lifecycle.staging().map(|s| s.stride),
            512,
            &mut generation,
            &mut lifecycle,
            |_| {
                sync_calls += 1;
                Ok(())
            },
            |_, _| unreachable!("should not allocate when stride already fits"),
        )
        .unwrap();
        assert!(!alloc2);
        assert_eq!(generation, 1);
        assert_eq!(lifecycle.staging().unwrap().gen, 1);
        assert_eq!(sync_calls, 0);

        // 3. Reallocation bumps generation 1 -> 2, invalidating cache key tuple
        //    `(generation, stride_bytes, flags_ptr, start_gate_ptr)` even if the
        //    allocator returns identical base addresses.
        let key_before = (
            lifecycle.staging().unwrap().gen,
            lifecycle.staging().unwrap().stride as u64,
            0xF000u64,
            0xA000u64,
        );
        let alloc3 = grow_pipelined_prefill_state(
            lifecycle.staging().map(|s| s.stride),
            4096,
            &mut generation,
            &mut lifecycle,
            |_| {
                sync_calls += 1;
                Ok(())
            },
            |stride, gen| Ok(FakeStaging { gen, stride, addr: 0xDEAD_0000 }),
        )
        .unwrap();
        assert!(alloc3);
        assert_eq!(sync_calls, 1);
        assert_eq!(generation, 2);
        let st = lifecycle.staging().unwrap();
        assert_eq!(st.gen, 2);
        assert_eq!(st.addr, 0xDEAD_0000);
        let key_after = (st.gen, st.stride as u64, 0xF000u64, 0xA000u64);
        assert_ne!(key_before, key_after);

        // 4. Sync failure on next growth quarantines lifecycle without dropping old staging or bumping generation.
        let err = grow_pipelined_prefill_state(
            lifecycle.staging().map(|s| s.stride),
            8192,
            &mut generation,
            &mut lifecycle,
            |_| Err(CollectiveError::Backend("stream sync failed".into())),
            |_, _| unreachable!("failed sync must abort before allocate"),
        );
        assert!(err.is_err());
        assert!(lifecycle.is_quarantined());
        assert!(lifecycle.staging().is_some());
        assert_eq!(generation, 2);
    }

    #[test]
    fn abort_partial_launch_ranks_unblocks_all_pipelined_tx_and_rx_done_flags() {
        let num_barriers = 4usize;
        let ranks = 2usize;
        let total_words = (num_barriers + 2) * pipelined_flag_words_per_barrier(ranks);
        // 64B-aligned backing buffer simulating `PortableMapped` `pipelined_dag_flags`.
        #[repr(C, align(64))]
        #[derive(Clone, Copy)]
        struct AlignedWord([u8; EPOCH_WORD_STRIDE]);
        let mut backing = vec![AlignedWord([0x5Au8; EPOCH_WORD_STRIDE]); total_words];
        let base_ptr = backing.as_mut_ptr().cast::<u8>();

        // 1. Prepare zeroes ONLY `[0 .. num_barriers * 18]`.
        unsafe { zero_pipelined_used_flags(base_ptr, num_barriers, ranks) };
        let used_words = num_barriers * pipelined_flag_words_per_barrier(ranks);
        for idx in 0..used_words {
            assert_eq!(unsafe { read_atomic_u32(base_ptr, idx) }, 0);
        }
        assert_ne!(unsafe { read_atomic_u32(base_ptr, used_words) }, 0);

        // 2. Partial launch: rank 0 submitted, rank 1 failed (`NotSubmitted`).
        //    `set_pipelined_flags_for_ranks(..., &[1], 1)` must set ALL `tx_chunk`
        //    (`0..PREFILL_PIPE_CHUNKS`) and `rx_done` flags for rank 1 to `1` across
        //    every barrier while keeping rank 0's flags at `0`.
        unsafe { set_pipelined_flags_for_ranks(base_ptr, num_barriers, ranks, &[1], 1) };
        for b in 0..num_barriers {
            for c in 0..PREFILL_PIPE_CHUNKS {
                let r0_tx = pipelined_tx_flag_word_index(b, c, 0, ranks);
                let r1_tx = pipelined_tx_flag_word_index(b, c, 1, ranks);
                assert_eq!(unsafe { read_atomic_u32(base_ptr, r0_tx) }, 0);
                assert_eq!(unsafe { read_atomic_u32(base_ptr, r1_tx) }, 1);
            }
            let r0_rx = pipelined_rx_done_flag_word_index(b, 0, ranks);
            let r1_rx = pipelined_rx_done_flag_word_index(b, 1, ranks);
            assert_eq!(unsafe { read_atomic_u32(base_ptr, r0_rx) }, 0);
            assert_eq!(unsafe { read_atomic_u32(base_ptr, r1_rx) }, 1);
        }

        // 3. Clean finish zeroes `[0 .. used_flags]`.
        unsafe { zero_pipelined_used_flags(base_ptr, num_barriers, ranks) };
        for idx in 0..used_words {
            assert_eq!(unsafe { read_atomic_u32(base_ptr, idx) }, 0);
        }
    }

    struct StubSliceEndpoint {
        info: crate::vulkan::HostStagedParticipantInfo,
    }

    impl crate::vulkan::HostStagedEndpoint for StubSliceEndpoint {
        fn info(&self) -> &crate::vulkan::HostStagedParticipantInfo {
            &self.info
        }

        fn gather_to_host(
            &mut self,
            _slot: usize,
            _sub: usize,
            _epoch: u32,
            _device_buffer: u64,
            _host_dst: &mut [u8],
        ) -> Result<(), CollectiveError> {
            Ok(())
        }

        fn scatter_from_host(
            &mut self,
            _slot: usize,
            _sub: usize,
            _epoch: u32,
            _host_src: &[u8],
            _device_buffer: u64,
        ) -> Result<(), CollectiveError> {
            Ok(())
        }

        fn drain_slot(&mut self, _slot: usize, _epoch: u32) -> Result<(), CollectiveError> {
            Ok(())
        }
    }

    fn make_2rank_host_staged_group() -> CollectiveGroup {
        let eps: Vec<Box<dyn crate::vulkan::HostStagedEndpoint>> = (0..2)
            .map(|r| {
                Box::new(StubSliceEndpoint {
                    info: crate::vulkan::HostStagedParticipantInfo {
                        backend: BackendName::Vulkan,
                        device_id: format!("vk-sim-{r}"),
                        uses_timeline_semaphore: true,
                    },
                }) as Box<dyn crate::vulkan::HostStagedEndpoint>
            })
            .collect();
        CollectiveGroup::host_staged_cross_backend(HostStagedConfig::new(), eps)
            .expect("create 2-rank host-staged CollectiveGroup")
    }

    #[test]
    fn directed_collective_precision_contract_enforces_deterministic_f32_for_exact() {
        assert_eq!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &PrecisionContract::Exact,
                false,
                CollectivePrecisionPolicy::DeterministicF32,
            )
            .unwrap(),
            CollectivePrecisionPolicy::DeterministicF32
        );
        assert!(matches!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &PrecisionContract::Exact,
                false,
                CollectivePrecisionPolicy::LossyBf16,
            ),
            Err(CollectiveError::PrecisionContractViolation(_))
        ));
        assert!(matches!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &PrecisionContract::default_fidelity_margin(),
                true,
                CollectivePrecisionPolicy::F32,
            ),
            Err(CollectiveError::PrecisionContractViolation(_))
        ));
        assert_eq!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &PrecisionContract::default_fidelity_margin(),
                false,
                CollectivePrecisionPolicy::LossyBf16,
            )
            .unwrap()
            .wire_precision(),
            CollectiveWirePrecision::LossyBf16
        );

        // PerObservable containing an Exact observable must enforce DeterministicF32 (never allow F32 / LossyBf16).
        let mixed_exact = PrecisionContract::try_per_observable(
            seismic_lang::precision::PrecisionBound::fidelity_margin_default(),
            [(
                seismic_lang::precision::ObservableTarget::MutableParam(0),
                vec![seismic_lang::precision::PrecisionBound::Exact],
            )],
        )
        .unwrap();
        assert_eq!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &mixed_exact,
                false,
                CollectivePrecisionPolicy::DeterministicF32,
            )
            .unwrap(),
            CollectivePrecisionPolicy::DeterministicF32
        );
        assert!(matches!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &mixed_exact,
                false,
                CollectivePrecisionPolicy::F32,
            ),
            Err(CollectiveError::PrecisionContractViolation(_))
        ));
        assert!(matches!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &mixed_exact,
                false,
                CollectivePrecisionPolicy::LossyBf16,
            ),
            Err(CollectiveError::PrecisionContractViolation(_))
        ));

        // RelativeRms(0.0) is exact -> enforces DeterministicF32.
        let zero_rms = PrecisionContract::relative_rms(0.0).unwrap();
        assert!(matches!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &zero_rms,
                false,
                CollectivePrecisionPolicy::F32,
            ),
            Err(CollectiveError::PrecisionContractViolation(_))
        ));

        // Tight RelativeRms(1e-4) (< BF16_ROUNDING_RMS_F64) forbids LossyBf16 while admitting F32.
        let tight_rms = PrecisionContract::relative_rms(1.0e-4).unwrap();
        assert!(matches!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &tight_rms,
                false,
                CollectivePrecisionPolicy::LossyBf16,
            ),
            Err(CollectiveError::PrecisionContractViolation(_))
        ));
        assert_eq!(
            CollectivePrecisionPolicy::resolve_for_contract(
                &tight_rms,
                false,
                CollectivePrecisionPolicy::F32,
            )
            .unwrap(),
            CollectivePrecisionPolicy::F32
        );
    }

    #[test]
    fn directed_collective_slices_allreduce_allgather_reducescatter_and_sendrecv() {
        let mut group = make_2rank_host_staged_group();

        // 1. AllReduce(Sum) with DeterministicF32 under exact_floor=true preserves exact rank order.
        let r0: Vec<u8> = [1.0f32, 2.5, -3.25, 0.125]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let r1: Vec<u8> = [0.5f32, -1.5, 4.0, 0.875]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut d0 = vec![0u8; 16];
        let mut d1 = vec![0u8; 16];
        {
            let srcs = [r0.as_slice(), r1.as_slice()];
            let mut dsts = [d0.as_mut_slice(), d1.as_mut_slice()];
            let mut req = DirectedCollectiveSlicesRequest {
                op: CollectiveOp::AllReduce(ReduceOp::Sum),
                ranks: &[RankId(0), RankId(1)],
                dtype: CollectiveDType::F32,
                payload_bytes: 16,
                exact_floor: true,
                precision: CollectivePrecisionPolicy::DeterministicF32,
                write_mode: ReduceWriteMode::OverwriteDst,
                src_slices: &srcs,
                dst_slices: &mut dsts,
            };
            group
                .execute_directed_collective_slices(&mut req)
                .expect("exact DeterministicF32 AllReduce must succeed");
        }
        let expected_sum: Vec<f32> = vec![1.5, 1.0, 0.75, 1.0];
        for dst in [&d0, &d1] {
            let got: Vec<f32> = dst
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(got, expected_sum);
        }

        // 2. Reject LossyBf16 under exact_floor=true fail-closed.
        {
            let srcs = [r0.as_slice(), r1.as_slice()];
            let mut dsts = [d0.as_mut_slice(), d1.as_mut_slice()];
            let mut req = DirectedCollectiveSlicesRequest {
                op: CollectiveOp::AllReduce(ReduceOp::Sum),
                ranks: &[RankId(0), RankId(1)],
                dtype: CollectiveDType::F32,
                payload_bytes: 16,
                exact_floor: true,
                precision: CollectivePrecisionPolicy::LossyBf16,
                write_mode: ReduceWriteMode::OverwriteDst,
                src_slices: &srcs,
                dst_slices: &mut dsts,
            };
            assert!(matches!(
                group.execute_directed_collective_slices(&mut req),
                Err(CollectiveError::PrecisionContractViolation(_))
            ));
        }

        // 3. AllGather concatenates rank shards in exact rank order.
        let mut g0 = vec![0u8; 32];
        let mut g1 = vec![0u8; 32];
        {
            let srcs = [r0.as_slice(), r1.as_slice()];
            let mut dsts = [g0.as_mut_slice(), g1.as_mut_slice()];
            let mut req = DirectedCollectiveSlicesRequest {
                op: CollectiveOp::AllGather,
                ranks: &[RankId(0), RankId(1)],
                dtype: CollectiveDType::F32,
                payload_bytes: 16,
                exact_floor: true,
                precision: CollectivePrecisionPolicy::DeterministicF32,
                write_mode: ReduceWriteMode::OverwriteDst,
                src_slices: &srcs,
                dst_slices: &mut dsts,
            };
            group
                .execute_directed_collective_slices(&mut req)
                .expect("AllGather must succeed");
        }
        assert_eq!(&g0[..16], r0.as_slice());
        assert_eq!(&g0[16..], r1.as_slice());
        assert_eq!(g0, g1);

        // 4. ReduceScatter(Sum) scatters reduced halves to ranks 0 and 1.
        let mut rs0 = vec![0u8; 8];
        let mut rs1 = vec![0u8; 8];
        {
            let srcs = [r0.as_slice(), r1.as_slice()];
            let mut dsts = [rs0.as_mut_slice(), rs1.as_mut_slice()];
            let mut req = DirectedCollectiveSlicesRequest {
                op: CollectiveOp::ReduceScatter(ReduceOp::Sum),
                ranks: &[RankId(0), RankId(1)],
                dtype: CollectiveDType::F32,
                payload_bytes: 16,
                exact_floor: true,
                precision: CollectivePrecisionPolicy::DeterministicF32,
                write_mode: ReduceWriteMode::OverwriteDst,
                src_slices: &srcs,
                dst_slices: &mut dsts,
            };
            group
                .execute_directed_collective_slices(&mut req)
                .expect("ReduceScatter must succeed");
        }
        let rs0_vals: Vec<f32> = rs0
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let rs1_vals: Vec<f32> = rs1
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(rs0_vals, vec![1.5, 1.0]);
        assert_eq!(rs1_vals, vec![0.75, 1.0]);

        // 5. Directed SendRecv copies rank 1 -> rank 0 without fallback; single-rank fails closed.
        let mut sr_dst = vec![0u8; 16];
        {
            let srcs = [r1.as_slice()];
            let mut dsts = [sr_dst.as_mut_slice()];
            let mut req = DirectedCollectiveSlicesRequest {
                op: CollectiveOp::SendRecv,
                ranks: &[RankId(1), RankId(0)],
                dtype: CollectiveDType::F32,
                payload_bytes: 16,
                exact_floor: true,
                precision: CollectivePrecisionPolicy::DeterministicF32,
                write_mode: ReduceWriteMode::OverwriteDst,
                src_slices: &srcs,
                dst_slices: &mut dsts,
            };
            group
                .execute_directed_collective_slices(&mut req)
                .expect("SendRecv must succeed");
        }
        assert_eq!(sr_dst, r1);

        let mut local = CollectiveGroup::local();
        let srcs = [r0.as_slice()];
        {
            let mut dsts = [sr_dst.as_mut_slice()];
            let mut bad_sr = DirectedCollectiveSlicesRequest {
                op: CollectiveOp::SendRecv,
                ranks: &[RankId(0), RankId(1)],
                dtype: CollectiveDType::F32,
                payload_bytes: 16,
                exact_floor: true,
                precision: CollectivePrecisionPolicy::DeterministicF32,
                write_mode: ReduceWriteMode::OverwriteDst,
                src_slices: &srcs,
                dst_slices: &mut dsts,
            };
            assert!(matches!(
                local.execute_directed_collective_slices(&mut bad_sr),
                Err(CollectiveError::RankCountMismatch {
                    expected: 2,
                    actual: 1
                })
            ));
        }

        // Out-of-bounds rank in AllReduce must be rejected.
        {
            let mut dsts = [sr_dst.as_mut_slice()];
            let mut out_of_bounds_ar = DirectedCollectiveSlicesRequest {
                op: CollectiveOp::AllReduce(ReduceOp::Sum),
                ranks: &[RankId(7)],
                dtype: CollectiveDType::F32,
                payload_bytes: 16,
                exact_floor: true,
                precision: CollectivePrecisionPolicy::DeterministicF32,
                write_mode: ReduceWriteMode::OverwriteDst,
                src_slices: &srcs,
                dst_slices: &mut dsts,
            };
            assert!(matches!(
                local.execute_directed_collective_slices(&mut out_of_bounds_ar),
                Err(CollectiveError::InvalidShape(_))
            ));
        }

        // P == 1 Local stream collectives must reject rounded write modes.
        let stream = std::ptr::null_mut();
        for mode in [
            ReduceWriteMode::AddResidual,
            ReduceWriteMode::AddResidualRounded(ReduceRounding::Bf16),
            ReduceWriteMode::OverwriteDstRounded(ReduceRounding::Bf16),
        ] {
            let err = unsafe {
                local.all_reduce_on_streams_with_mode(
                    CollectiveDType::F32,
                    16,
                    &[0x1000],
                    &[0x1000],
                    &[stream],
                    mode,
                )
            };
            assert!(err.is_err(), "Local stream collective must reject {mode:?}");
        }
    }

    #[test]
    fn pipelined_prefill_mode_enforces_stream_vs_whole_step_exclusivity() {
        let mut lc = PipelinedPrefillLifecycle::<()>::default();
        let streams = [0x100usize, 0x200usize];
        let flags = PipelinedFlightFlags {
            num_barriers: 4,
            num_chunks: 2,
        };

        // WholeStep mode forbids stream start, stream drain, grow, and nested WholeStep.
        lc.begin_whole_step(flags).unwrap();
        assert_eq!(lc.active_whole_step(), Some(flags));
        assert!(lc.prepare_start(0, streams).is_err());
        assert!(lc.check_grow(true, || Ok(())).is_err());
        assert!(lc.complete_drain(Ok(())).is_err());
        assert!(lc.begin_whole_step(flags).is_err());

        // Clean finish returns to Idle so Stream mode can start.
        assert!(lc.finish_whole_step(true));
        assert!(lc.is_idle());
        assert!(!lc.prepare_start(0, streams).unwrap());
        // Stream mode forbids WholeStep.
        assert!(lc.begin_whole_step(flags).is_err());
        lc.commit_start(0, 128, CollectiveWirePrecision::ExactF32)
            .unwrap();
        lc.complete_drain(Ok(())).unwrap();
        assert!(lc.is_idle());

        // Unclean WholeStep finish permanently quarantines.
        lc.begin_whole_step(flags).unwrap();
        assert!(lc.finish_whole_step(false));
        assert!(lc.is_quarantined());
        assert!(matches!(
            lc.begin_whole_step(flags),
            Err(CollectiveError::SlotQuarantined { .. })
        ));
    }
}

fn round_f32_slice_via_bf16(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    apply_reduce_write_mode(
        CollectiveDType::F32,
        src,
        &mut out,
        ReduceWriteMode::OverwriteDstRounded(ReduceRounding::Bf16),
    );
    out
}

fn reduce_extrema_rank_order(
    dtype: CollectiveDType,
    op: ReduceOp,
    inputs: &[&[u8]],
    out: &mut [u8],
) {
    let fold = match op {
        ReduceOp::Max => OrderedFold::Maximum,
        ReduceOp::Min => OrderedFold::Minimum,
        _ => unreachable!("extrema require Max or Min"),
    };
    dtype.reduce(fold, inputs, out);
}

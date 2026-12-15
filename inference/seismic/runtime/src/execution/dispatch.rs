//! Seismic runtime bind-boundary dispatch and execution across all backends
//! (CPU, Metal, CUDA, Vulkan).
//!
//! Discharges every post-monomorphization [`BindObligation`] through the
//! device-scoped [`ValidatedIndexCache`] (zero-host-sync [`BufferCert`] path or
//! O(1) cached host validation), packs the exact `DirectLaunchAbi` buffer and
//! 64-bit word tables sealed at compile time in [`DispatchLayout`], allocates
//! any required scratch workspace, and executes or enqueues all scheduled
//! launches on the opened device.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use seismic_lang::entry::{EntryDomain, TensorAccess};
use seismic_lang::expr::{Assignment, EvalError, ExprArena, SymbolId, SymbolValue};
use seismic_lang::ids::{ParameterId, RepresentationId};
use seismic_lang::registry::representation_info;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::RingId;
use seismic_loop_ir::{SymExpr, TensorId, ValId};
use seismic_native_target::errors::ExecutionError;
use seismic_schedule::DispatchGrid;
use seismic_topology::Contract;

use crate::api::device::DeviceInner;
use crate::api::tensor::TensorInner;
use crate::backends::OpenedKind;
use crate::compile_bridge::FormedCompiledRoute;
use crate::completion::{Committed, DeviceCompletion, RouteSubmission};
use crate::native::trace::{
    host_seconds, IssueCounts, TraceDetail, TraceSequence, TraceSink, TracedLaunch, TracedLaunchGeometry, TracedWork,
};
use crate::native::transfer::TransferSync;
use crate::native::{NativeQueue, QueueIssue};
use crate::storage::Allocation;

use super::cert::{
    validate_buffer_byte_disjoint, validate_scalar_positive, BufferCert, CertError,
    CertValidationError, ExecutionHazardPin, HostObligationData, InputGenSnapshot, ObligationKey,
    ProducerEventStatus, QueueSeq, ResolvedObligation, SlabLeaseId, ValidatedIndexCache,
    ViewGeometryKey,
};
use super::channel::{ChannelAbi, ChannelRecordKey, LeasePayload, RingHandle};
use super::compile::FormedCompiledKernel;

pub(super) mod shape;
pub mod cpu_worker;
use super::layout::{
    align_up_256, align_up_pow2, GraphScratchBacking, WorkspacePlacement, ARENA_ALIGN_BYTES,
};
use super::reaper::LeaseHandle;
use super::step_graph::ScratchSlotId;

/// Process-wide device-scoped [`ValidatedIndexCache`] registry keyed by
/// `DeviceInner::device_id()`, ensuring every kernel prepared on the same
/// opened device shares one authoritative certificate and write-generation table.
static DEVICE_INDEX_CACHES: LazyLock<RwLock<HashMap<u64, Arc<ValidatedIndexCache>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Bind once through a live lease. A bare record key confers no authority
/// to attach, replace or release planes.
pub fn bind_lease_payload_planes(
    lease: &LeaseHandle,
    ring: &RingHandle,
    device: &Arc<DeviceInner>,
    planes: impl IntoIterator<Item = (String, Arc<TensorInner>)>,
) -> Result<(), String> {
    let key = lease.key();
    if key.ring_instance_id != ring.instance_id() {
        return Err(format!("invalid lease {key:?} for ring {}", ring.instance_id()));
    }
    ring.instance().device_header_tensor(device)?;
    let planes = planes.into_iter();
    let mut payload_planes = HashMap::with_capacity(planes.size_hint().0);
    for (name, tensor) in planes {
        if !Arc::ptr_eq(tensor.device(), device) {
            return Err(format!(
                "lease {key:?} plane `{name}` belongs to another device"
            ));
        }
        if payload_planes.insert(name, tensor).is_some() {
            return Err(format!("duplicate plane for lease {key:?}"));
        }
    }
    lease.producer(ring.instance_id()).bind_payload(LeasePayload {
        header: Arc::clone(ring.instance().bound_headers()),
        planes: payload_planes,
    })
}

/// Equal buffer sizes do not imply equal addressing. Two 64-byte records
/// and one 128-byte record would otherwise share the same header extent.
fn check_header_layout(
    param: &str,
    expected: &ChannelAbi,
    stride: u32,
    align: u32,
) -> Result<(), DispatchError> {
    if expected.header_stride_bytes != stride || align < expected.origin_align_bytes {
        return Err(DispatchError::SymEval(format!(
            "ring `{param}` requires header stride {} and alignment {}, got {stride} and {align}",
            expected.header_stride_bytes, expected.origin_align_bytes
        )));
    }
    Ok(())
}

fn lease_plane(
    binding: Option<Arc<LeasePayload>>,
    key: ChannelRecordKey,
    plane_name: &str,
    param_name: &str,
) -> Result<Arc<TensorInner>, DispatchError> {
    binding
        .and_then(|b| b.planes.get(plane_name).map(Arc::clone))
        .ok_or_else(|| DispatchError::SymEval(format!(
            "lease `{param_name}` ({key:?}) missing bound payload plane `{plane_name}`"
        )))
}

/// Monotonic count of synchronous GPU->host `tensor.read_to_host()` downloads
/// triggered during `prepare_launch` bind-obligation discharge.
///
/// Steady-state execution with host-validated `BufferCert`s / host shadows
/// performs ZERO readbacks (0 GPU->CPU stalls).
static HOST_READBACK_COUNT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD_HOST_READBACK_COUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Return the cumulative number of synchronous `tensor.read_to_host()` downloads
/// executed by `prepare_launch` obligation discharge in this process.
pub fn host_readback_count() -> u64 {
    HOST_READBACK_COUNT.load(Ordering::Relaxed)
}

/// Return the cumulative number of synchronous `tensor.read_to_host()` downloads
/// executed by `prepare_launch` obligation discharge on the current thread
/// (deterministic under parallel test execution).
pub fn thread_host_readback_count() -> u64 {
    THREAD_HOST_READBACK_COUNT.with(|c| c.get())
}

/// Reset [`host_readback_count`] and [`thread_host_readback_count`] to `0`.
pub fn reset_host_readback_count() {
    HOST_READBACK_COUNT.store(0, Ordering::Relaxed);
    THREAD_HOST_READBACK_COUNT.with(|c| c.set(0));
}

/// Return (or initialize) the single device-scoped [`ValidatedIndexCache`] for
/// an opened [`DeviceInner`].
pub fn device_index_cache(device: &DeviceInner) -> Arc<ValidatedIndexCache> {
    let id = device.device_id();
    if let Ok(guard) = DEVICE_INDEX_CACHES.read() {
        if let Some(cache) = guard.get(&id) {
            return Arc::clone(cache);
        }
    }
    let mut guard = DEVICE_INDEX_CACHES
        .write()
        .expect("device index cache lock");
    Arc::clone(
        guard
            .entry(id)
            .or_insert_with(|| Arc::new(ValidatedIndexCache::new())),
    )
}

/// Evict all cached certificates and host shadows tied to a retired
/// [`SlabLeaseId`] from `device_id`'s [`ValidatedIndexCache`] (if opened),
/// without touching the physical `PoolBlock`'s `write_gen`, `active_pins`, or
/// sibling granules.
pub(crate) fn evict_device_slab_lease(device_id: u64, slab_lease: SlabLeaseId) {
    let cache = DEVICE_INDEX_CACHES
        .read()
        .ok()
        .and_then(|guard| guard.get(&device_id).cloned());
    if let Some(cache) = cache {
        cache.evict_slab_lease(slab_lease);
    }
}

/// RAII host-write authority guard on a device's [`ValidatedIndexCache`].
///
/// Acquired BEFORE acquiring host permits or mutating host bytes in
/// `TensorInner::write_whole` / `TensorInner::write_chunks`, preserving the
/// canonical lock order (`ValidatedIndexCache` -> `Allocation::acquire`) and
/// failing closed if any foreign reader/cert/F16 proof or competing writer
/// currently pins the allocation.
pub(crate) struct HostWriteCacheGuard {
    cache: Arc<ValidatedIndexCache>,
    allocation: Arc<Allocation>,
    allocation_id: u64,
    reservation: Option<super::cert::WriteReservationGuard>,
    armed: bool,
}

impl HostWriteCacheGuard {
    /// Mark that host-byte mutation is about to begin; if this guard is
    /// subsequently dropped without an explicit [`commit`](Self::commit) or
    /// [`invalidate_uncertain`](Self::invalidate_uncertain) (e.g. during a
    /// panic unwind inside a `write_chunks` closure), [`Drop`] will fail
    /// closed by bumping the storage write generation and invalidating all
    /// cached certificates and host shadows under the write reservation.
    pub(crate) fn arm_dirty(&mut self) {
        self.armed = true;
    }

    pub(crate) fn is_armed(&self) -> bool {
        self.armed
    }

    /// Commit a completed host write, atomically advancing `write_gen`,
    /// evicting cached certificates and host shadows, and releasing the write
    /// reservation under the cache lock.
    pub(crate) fn commit(mut self) {
        self.armed = false;
        if let Some(reservation) = self.reservation.take() {
            if self
                .cache
                .commit_writes_with_reservation(&[self.allocation_id], &[], reservation)
                .is_err()
            {
                self.cache
                    .invalidate_after_uncertain_submit(&[self.allocation_id]);
            }
        }
    }

    /// Invalidate after a partially/uncertainly mutated host write, atomically
    /// advancing `write_gen`, evicting cached certificates and host shadows,
    /// and releasing the write reservation under the cache lock.
    pub(crate) fn invalidate_uncertain(mut self) {
        self.armed = false;
        if let Some(reservation) = self.reservation.take() {
            self.cache
                .invalidate_after_uncertain_submit_with_reservation(
                    &[self.allocation_id],
                    reservation,
                );
        }
    }
}

impl Drop for HostWriteCacheGuard {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            self.allocation.bump_write_generation();
            if let Some(reservation) = self.reservation.take() {
                self.cache
                    .invalidate_after_uncertain_submit_with_reservation(
                        &[self.allocation_id],
                        reservation,
                    );
            }
        }
    }
}

/// Acquire exclusive write authority in `device`'s [`ValidatedIndexCache`] for
/// `allocation` BEFORE mutating host bytes. Rejects fail-closed if any
/// foreign pin (`ExecutionHazardPin` / `PinnedCertGuard`) or competing
/// [`WriteReservationGuard`] is currently held on `allocation`.
pub(crate) fn reserve_device_index_cache_host_write(
    device: &DeviceInner,
    allocation: &Arc<Allocation>,
) -> Result<HostWriteCacheGuard, ExecutionError> {
    let allocation_id = allocation.identity();
    let cache = device_index_cache(device);
    let reservation = cache
        .reserve_pre_issue_write_exclusion(&[allocation_id], &[], std::iter::empty())
        .map_err(|err| {
            ExecutionError::SubmissionFailed(format!(
                "host write to allocation {allocation_id} rejected while pinned in ValidatedIndexCache: {err}"
            ))
        })?;
    Ok(HostWriteCacheGuard {
        cache,
        allocation: Arc::clone(allocation),
        allocation_id,
        reservation: Some(reservation),
        armed: false,
    })
}

/// Record exact host bytes for a freshly host-uploaded metadata/index tensor
/// in its device's [`ValidatedIndexCache`] at the current `(geometry, write_gen)`,
/// enabling zero-sync CPU-side obligation discharge in `prepare_launch`.
pub fn record_host_tensor_shadow(tensor: &TensorInner, bytes: &[u8]) {
    let cache = device_index_cache(tensor.device());
    let geom = tensor_geometry(tensor);
    let snapshot = InputGenSnapshot {
        write_gen: cache.current_write_gen(geom.allocation_id),
        geometry: geom,
    };
    cache.record_host_shadow(snapshot, Arc::from(bytes));
}

/// Validate a host-owned `u32` index slice in CPU RAM, stamp its `write_gen`
/// into a sealed [`BufferCert`] in the device's [`ValidatedIndexCache`], and
/// return the certificate for zero-sync consumer binding.
pub fn certify_host_indices_u32(
    tensor: &TensorInner,
    values: &[u32],
    bound: u64,
    absent_sentinel: Option<u64>,
) -> Result<BufferCert, DispatchError> {
    let cache = device_index_cache(tensor.device());
    let geom = tensor_geometry(tensor);
    let snapshot = InputGenSnapshot {
        write_gen: cache.current_write_gen(geom.allocation_id),
        geometry: geom,
    };
    let u64_vals: Vec<u64> = values.iter().map(|&v| u64::from(v)).collect();
    let resolved = ResolvedObligation::IndexBounds {
        bound,
        absent_sentinel,
    };
    let (cert, _guard, _) = cache.validate_or_lookup_host(
        &[snapshot],
        resolved,
        HostObligationData::Indices(&u64_vals),
    )?;
    Ok(cert)
}

/// Validate a host-owned packed `u64` `(start | (end << 32))` range slice in
/// CPU RAM, stamp its `write_gen` into a sealed [`BufferCert`] in the device's
/// [`ValidatedIndexCache`], and return the certificate.
pub fn certify_host_ranges_u64(
    tensor: &TensorInner,
    packed: &[u64],
    bound: u64,
) -> Result<BufferCert, DispatchError> {
    let cache = device_index_cache(tensor.device());
    let geom = tensor_geometry(tensor);
    let snapshot = InputGenSnapshot {
        write_gen: cache.current_write_gen(geom.allocation_id),
        geometry: geom,
    };
    let pairs: Vec<(u64, u64)> = packed
        .iter()
        .map(|&w| (w & 0xffff_ffff, w >> 32))
        .collect();
    let resolved = ResolvedObligation::RangeBounds { bound };
    let (cert, _guard, _) = cache.validate_or_lookup_host(
        &[snapshot],
        resolved,
        HostObligationData::Ranges(&pairs),
    )?;
    Ok(cert)
}

/// Validate a host-owned packed `u64` `(start | (end << 32))` disjoint segment
/// slice in CPU RAM, stamp its `write_gen` into a sealed [`BufferCert`] in the
/// device's [`ValidatedIndexCache`], and return the certificate.
pub fn certify_host_segments_u64(
    tensor: &TensorInner,
    packed: &[u64],
    bound: u64,
) -> Result<BufferCert, DispatchError> {
    let cache = device_index_cache(tensor.device());
    let geom = tensor_geometry(tensor);
    let snapshot = InputGenSnapshot {
        write_gen: cache.current_write_gen(geom.allocation_id),
        geometry: geom,
    };
    let pairs: Vec<(u64, u64)> = packed
        .iter()
        .map(|&w| (w & 0xffff_ffff, w >> 32))
        .collect();
    let resolved = ResolvedObligation::SegmentDisjoint { bound };
    let (cert, _guard, _) = cache.validate_or_lookup_host(
        &[snapshot],
        resolved,
        HostObligationData::Ranges(&pairs),
    )?;
    Ok(cert)
}

/// Structural multi-plane KV packing geometry derived once at compile time
/// from a declarative multi-plane representation (`AffineK8` / `AffineV4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchMultiPlaneSpec {
    /// Logical elements packed into each `u32` word of the primary `codes` plane
    /// (`4` for `AffineK8`, `8` for `AffineV4`).
    pub codes_elems_per_u32: u32,
    /// Logical elements per quantization group (`32` for `AffineK8` / `AffineV4`).
    pub group: u32,
    /// Scalar coefficient entries per group in the `coeffs` plane (`2`: scale + zero).
    pub coeffs_per_group: u32,
}

/// Sealed auxiliary plane ABI & IR identity slot for a multi-plane SoA tensor
/// parameter (`AffineK8` / `AffineV4` `coeffs` plane, or `ViewElem::MultiPlane`
/// auxiliary planes). Derived once at compile time so bind-time manifest
/// validation binds exact `TensorId` / `StorageId` without heuristic offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchAuxPlane {
    /// Physical storage of this plane, independent of the logical tensor dtype.
    pub repr: RepresentationId,
    /// Exact IR `TensorId` for this auxiliary plane (`None` for ABI-only
    /// `kv_aux_ordinals` where IR lifting emitted a single view).
    pub tensor_id: Option<TensorId>,
    /// Exact IR `StorageId` for this auxiliary plane (`None` for ABI-only
    /// `kv_aux_ordinals`).
    pub storage_id: Option<seismic_loop_ir::StorageId>,
    /// Sealed `DirectLaunchAbi` buffer ordinal for this auxiliary plane.
    pub buffer_ordinal: usize,
}

/// Sealed dense row-major layout and backing-placement metadata for an
/// exclusively-internal `TensorRole::Scratch` tensor, enabling single-owner
/// manifest `AlignedOrigin`, `AlignedStride`, and `NoAlias` validation without
/// requiring external caller arguments.
#[derive(Clone, Debug)]
pub struct DispatchScratchTensorLayout {
    pub tensor_id: TensorId,
    pub storage_id: seismic_loop_ir::StorageId,
    /// Sealed `DirectLaunchAbi` buffer ordinal backing this scratch tensor
    /// (workspace ordinal or dedicated scratch ordinal).
    pub buffer_ordinal: Option<usize>,
    pub elem_bytes: u64,
    /// Exact effective byte offset within its 256-byte-aligned backing
    /// (`workspace_slot_offset + view.byte_offset`).
    pub effective_byte_offset: SymExpr,
    /// Total logical byte length of this scratch tensor view.
    pub byte_len: SymExpr,
    pub strides: Vec<SymExpr>,
}

/// Origin of a physical ABI slot. Returned leaves are destinations with a
/// concrete representation, never synthetic input parameters.
#[derive(Clone, Debug, serde::Serialize)]
pub enum DispatchTensorSource {
    Parameter(TensorAccess, RepresentationId),
    /// Checked Option<Index> uses a 32-bit word, with all bits set for None.
    /// A producer of unsigned token IDs can supply those same encoded words.
    OptionalIndex32(TensorAccess),
    Ring {
        ring: RingId,
        /// Index of the owning ring or lease in the region's external ports.
        port: usize,
        repr: RepresentationId,
        projection: RingProjection,
    },
    Result(DispatchResult),
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct DispatchResult {
    pub repr: RepresentationId,
    pub refinement: Option<(ScalarRefinement, SymExpr)>,
}

/// Refined scalar leaves are stored as one or two unsigned result cells.
/// The caller observes their checked value, never an unchecked integer cast.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub enum ScalarRefinement {
    Index,
    OptionalIndex,
    Range,
}

impl ScalarRefinement {
    fn validate(self, bytes: &[u8], bound: u64) -> Result<(), DispatchError> {
        let malformed = || DispatchError::HostRead(format!(
            "invalid {self:?} result size of {} bytes", bytes.len()
        ));
        let word = match self {
            Self::Index | Self::OptionalIndex =>
                u64::from(u32::from_le_bytes(bytes.try_into().map_err(|_| malformed())?)),
            Self::Range => u64::from_le_bytes(bytes.try_into().map_err(|_| malformed())?),
        };
        self.check_word(word, bound)
            .map_err(|e| DispatchError::HostRead(format!("invalid {self:?} result: {e}")))
    }

    fn check_word(self, word: u64, bound: u64) -> Result<(), CertValidationError> {
        match self {
            Self::Index | Self::OptionalIndex => {
                let absent = matches!(self, Self::OptionalIndex)
                    .then_some(u64::from(seismic_lang::program::ABSENT_INDEX));
                super::cert::validate_index_bounds(&[word], bound, absent)
            }
            Self::Range => {
                let endpoints = (word & u64::from(u32::MAX), word >> 32);
                super::cert::validate_range_bounds(&[endpoints], bound)
            }
        }
    }
}

/// The physical view follows from the typed protocol. Its diagnostic
/// name never determines whether to read a header or a payload.
#[derive(Clone, Debug, serde::Serialize)]
pub enum RingProjection {
    Header,
    LeaseHeader,
    LeasePlane(String),
    /// This invocation signals the record before projecting its payload.
    SignalPlane {
        plane: String,
        address: Box<(SymExpr, SymExpr)>,
    },
}

impl DispatchTensorSource {
    fn exclusive(&self, standalone: bool) -> bool {
        match self {
            Self::Parameter(access, _) | Self::OptionalIndex32(access) => {
                *access == TensorAccess::Owned || standalone && access.writer().is_some()
            }
            Self::Ring { .. } => false,
            Self::Result(_) => true,
        }
    }
}

/// Sealed tensor parameter ABI slot derived once at compile time.
#[derive(Clone, Debug)]
pub struct DispatchTensorParam {
    pub source: DispatchTensorSource,
    pub name: String,
    pub tensor_id: TensorId,
    pub storage_id: seismic_loop_ir::StorageId,
    pub buffer_ordinal: usize,
    /// Additional `DirectLaunchAbi` auxiliary plane bindings (`coeffs`, etc.)
    /// of a multi-plane SoA tensor (`AffineK8` / `AffineV4` / `MultiPlane`),
    /// empty for single-plane dense or packed tensors.
    pub aux_planes: Vec<DispatchAuxPlane>,
    /// Structural multi-plane KV geometry when this parameter binds separate
    /// `codes` + `coeffs` planes (`AffineK8` / `AffineV4`).
    pub multi_plane: Option<DispatchMultiPlaneSpec>,
    pub extents: Vec<SymExpr>,
    pub is_slab: bool,
}

/// Cross-launch lease words are supplied by the same external port as
/// their header and planes. They are never explicit scalar arguments.
#[derive(Clone, Debug, serde::Serialize)]
pub enum DispatchScalarSource {
    Parameter,
    Refined(ScalarRefinement, SymExpr),
    LeaseRecord(usize),
    LeaseEpoch(usize),
    /// Schedule-committed runtime `u32` constant (e.g. `DecodeSplitKv` `split_count`).
    /// Supplied via the scalar parameter word ABI so all values share bit-for-bit
    /// identical compiled code while dispatching with their own grid and scratch size.
    FixedU32(u32),
}

/// Sealed scalar parameter ABI slot derived once at compile time.
#[derive(Clone, Debug)]
pub struct DispatchScalarParam {
    pub source: DispatchScalarSource,
    pub param_id: Option<ParameterId>,
    pub name: String,
    pub val_id: ValId,
    pub dtype: DType,
}

/// Sealed symbolic tensor extent word slot derived once at compile time.
#[derive(Clone, Debug)]
pub struct DispatchTensorExtent {
    pub tensor_id: TensorId,
    pub axis: usize,
    pub expr: SymExpr,
    pub word_offset: usize,
}

pub use seismic_loop_ir::compute::to_loop_ir::RingActionKind;

/// Exact physical ring coordinates for a host submission boundary.
#[derive(Clone, Debug)]
pub struct RingAction {
    pub buffer_ordinal: usize,
    pub record: SymExpr,
    pub epoch: SymExpr,
    pub kind: RingActionKind,
}

/// Sealed per-launch dispatch descriptor aligned 1:1 with `lowered_kernels`.
#[derive(Clone, Debug)]
pub struct DispatchLaunch {
    /// Query tiles and heads use absolute IDs with no inter-CTA protocol.
    pub(crate) independent_simt_attention: bool,
    /// Whether this kernel launch contains a host-polled `in_dispatch_wait`
    /// protocol or inline `await_slot` park.
    pub has_in_dispatch_wait: bool,
    pub ring_actions: Vec<RingAction>,
    pub checked: bool,
    pub grid: DispatchGrid,
    pub block: [u32; 3],
    pub dynamic_smem_bytes: u32,
    /// When `grid` is [`DispatchGrid::Indirect`], the ABI buffer ordinal holding
    /// the device-written `[u32; 3]` (or 1D `used[0]`) command buffer.
    pub indirect_command_ordinal: Option<usize>,
}

/// Dedicated non-workspace scratch buffer (such as an indirect-dispatch command
/// tensor) assigned an explicit ABI buffer ordinal at compile time.
#[derive(Clone, Debug)]
pub struct DedicatedScratchBuffer {
    pub tensor_id: TensorId,
    pub buffer_ordinal: usize,
    pub byte_size: SymExpr,
    pub is_indirect_command: bool,
}

/// One ordered operation in a compiled artifact's scheduled `StepGraph`,
/// preserving both kernel launches and non-kernel protocol operations.
#[derive(Clone, Debug)]
pub enum DispatchStepOp {
    Kernel {
        step_node: seismic_schedule::StepNodeId,
        launch_index: usize,
    },
    HostWait {
        step_node: seismic_schedule::StepNodeId,
        protocol: seismic_schedule::ProtocolNode,
    },
    HostPublish {
        step_node: seismic_schedule::StepNodeId,
        protocol: seismic_schedule::ProtocolNode,
    },
    RequestPages {
        step_node: seismic_schedule::StepNodeId,
        page: seismic_schedule::PageProtocolNode,
    },
    AwaitPages {
        step_node: seismic_schedule::StepNodeId,
        page: seismic_schedule::PageProtocolNode,
    },
}

/// Post-monomorphization bind obligation with `NatExpr` bounds lowered to
/// `SymExpr` once at compile time.
#[derive(Clone, Debug)]
pub enum ObligationTemplate {
    IndexBounds {
        present_indices: Option<u64>,
        param_name: String,
        bound: SymExpr,
        absent_sentinel: Option<u64>,
    },
    RangeBounds {
        param_name: String,
        bound: SymExpr,
    },
    SegmentDisjoint {
        param_name: String,
        bound: SymExpr,
    },
    UniqueIndex {
        param_name: String,
        bound: SymExpr,
        ignore_absent_sentinel: Option<u64>,
    },
    IndexValueDisjoint {
        lhs_name: String,
        rhs_name: String,
        allow_same_index: bool,
    },
    BufferByteDisjoint {
        lhs_name: String,
        rhs_name: String,
        granule_bytes: u32,
    },
    ScalarPositive {
        param_name: String,
    },
    SelectionCapacity {
        span_names: Vec<String>,
        block_rows_name: String,
        bitmap_bits: SymExpr,
    },
    NicheEnumValid {
        param_name: String,
        valid_ranges: Vec<(SymExpr, SymExpr)>,
    },
}

/// Sealed slab rows-per-slab divisor word slot derived once at compile time.
#[derive(Clone, Debug)]
pub struct DispatchSlabWord {
    pub tensor_id: TensorId,
    pub word_offset: usize,
    /// Explicit scalar parameter `ValId` from `@ Slab(param)`, if specified.
    pub rows_param_val: Option<ValId>,
}

/// Binding between a declared logical dimension name and its region value.
#[derive(Clone, Debug)]
pub struct DispatchDimParam {
    pub name: String,
    pub val_id: ValId,
    /// Exact value used when scheduling this entry, including an explicit zero.
    pub specialized: Option<u32>,
}

/// How an explicit logical dimension parameter of a composed region is resolved
/// at bind time (canonical ABI view replacing `RegionDimSource` in Wave 4B).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DispatchDimSource {
    /// Derived from an original entry's present tensor port shape along `axis` (divided by `divisor`).
    FromTensorExtent {
        local_idx: usize,
        orig_port_name: String,
        axis: usize,
        divisor: u64,
        /// Primary-plane shape projection when the original view used a packed codec.
        packed: Option<DispatchMultiPlaneSpec>,
    },
    /// Supplied directly as an explicit `BoundArg::Dim` on the original entry.
    ExplicitArg {
        local_idx: usize,
        orig_dim_name: String,
    },
}

impl DispatchDimSource {
    /// Recover an elided dimension with the same plane-width arithmetic as
    /// executable dispatch. A fractional solution cannot satisfy the source view.
    pub fn project_extent(&self, shape: &[u64]) -> Result<u64, DispatchError> {
        let Self::FromTensorExtent { orig_port_name, axis, packed, divisor, .. } = self else {
            return Err(DispatchError::SymEval("an explicit argument has no source extent".into()));
        };
        let raw = shape.get(*axis).ok_or_else(|| DispatchError::SymEval(format!(
            "missing axis {axis} on original port {orig_port_name}"
        )))?;
        let logical = shape::extent(orig_port_name, *axis, shape.len(), *raw, *packed)?;
        let n = u64::try_from(logical).expect("a resolved extent is non-negative");
        n.checked_div(*divisor).filter(|value| value * divisor == n)
            .ok_or_else(|| DispatchError::SymEval(format!(
                "{orig_port_name}[{axis}] has logical extent {n}, expected an exact multiple of {divisor}"
            )))
    }
}

/// External tensor port binding view on [`DispatchLayout`] (canonical ABI view
/// replacing `RegionExternalPortBinding` in Wave 4B).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchExternalPortBinding {
    pub external_name: String,
    pub local_idx: usize,
    pub orig_port_name: String,
    pub is_mut: bool,
}

/// Scalar parameter binding view on [`DispatchLayout`] (canonical ABI view
/// replacing `RegionScalarParamBinding` in Wave 4B).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchRegionScalarBinding {
    pub region_param_name: String,
    pub local_idx: usize,
    pub orig_param_name: String,
}

/// Explicit logical dimension binding view on [`DispatchLayout`] (canonical
/// ABI view replacing `RegionExplicitDimBinding` in Wave 4B).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchRegionDimBinding {
    pub region_dim_name: String,
    pub source: DispatchDimSource,
}

/// Immutable region port/scalar/dimension dispatch bindings folded into the
/// [`DispatchLayout`] ABI surface (replacing standalone `RegionDispatchManifest`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DispatchRegionBindings {
    pub external_ports: Vec<DispatchExternalPortBinding>,
    pub scalar_params: Vec<DispatchRegionScalarBinding>,
    pub explicit_dims: Vec<DispatchRegionDimBinding>,
}

impl DispatchRegionBindings {
    pub fn new(
        external_ports: Vec<DispatchExternalPortBinding>,
        scalar_params: Vec<DispatchRegionScalarBinding>,
        explicit_dims: Vec<DispatchRegionDimBinding>,
    ) -> Self {
        Self {
            external_ports,
            scalar_params,
            explicit_dims,
        }
    }
}

pub use seismic_schedule::planning::partition::{OriginLaunchManifest, TierByteSummary};

/// Sealed executable manifest under one artifact fingerprint, explicitly
/// separating:
/// - `compile_equiv_digest`: source + canonical wiring + per-entry `known_dims`
///   + consumed `ProofObligation`s + `BindRequirement`s + precision contract +
///   target profile + compiler ABI.
/// - `graph_compat_digest`: static `DispatchLayout` topology, ABI layout, and
///   legal patch slots feeding the final physical topology/layout/patch key
///   (strictly excluding live allocation IDs, pointers, and write generations).
/// - `fingerprint`: single deterministic artifact fingerprint combining both +
///   realized `origin_manifests`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExecutableManifest {
    pub fingerprint: [u8; 32],
    pub compile_equiv_digest: [u8; 32],
    pub graph_compat_digest: [u8; 32],
    pub proof_obligations: Vec<seismic_schedule::planning::region_compose::ProofObligation>,
    pub bind_requirements: Vec<seismic_schedule::TensorBindRequirement>,
    pub origin_manifests: Vec<OriginLaunchManifest>,
}

/// Checked predicates stay in their original entry's arena. Only the
/// arguments are translated to the composed region's value namespace.
#[derive(Clone, Debug)]
pub(crate) struct DispatchDomain {
    pub entry: String,
    pub arena: Arc<ExprArena>,
    pub predicate: EntryDomain,
    pub arguments: Vec<(SymbolId, ValId)>,
}

/// Complete sealed ABI and dispatch layout derived ONCE inside
/// `compile_for_device_with_options` and cached in `COMPILE_CACHE`.
#[derive(Clone, Debug)]
pub struct DispatchLayout {
    pub tensor_params: Vec<DispatchTensorParam>,
    pub scalar_params: Vec<DispatchScalarParam>,
    /// Dimensions solved from the arguments. A supplied value is an assertion
    /// about the solution and cannot replace it.
    pub inferred_dim_params: Vec<DispatchDimParam>,
    pub(crate) domains: Vec<DispatchDomain>,
    /// Live symbolic dimensions that do not appear on any present tensor extent
    /// or explicit scalar parameter and MUST be explicitly provided by the
    /// caller via [`BoundArg::Dim`] (fail-closed if omitted).
    pub explicit_dim_params: Vec<DispatchDimParam>,
    /// Strictly dead symbolic dimension `ValId`s that appear ONLY on elided
    /// (`None`) optional tensor ports and never on any present tensor extent,
    /// scalar parameter, or live bind obligation. Resolved deterministically to `0`.
    pub elided_dim_vals: Vec<ValId>,
    pub all_tensor_extents: Vec<DispatchTensorExtent>,
    pub slab_rows_words: Vec<DispatchSlabWord>,
    pub param_words: Vec<(ValId, DType, usize)>,
    pub buffer_count: usize,
    pub word_count: usize,
    pub scratch_workspace: Option<(usize, SymExpr)>,
    pub dedicated_scratch_buffers: Vec<DedicatedScratchBuffer>,
    pub(crate) checks: seismic_loop_ir::CheckLayout,
    pub(crate) check_sites: HashMap<u32, (seismic_loop_ir::compute::SourceOrigin, Option<seismic_lang::Span>)>,
    /// A checked invocation owns this private status word until retirement.
    pub check_status_ordinal: Option<usize>,
    /// Dense row-major layout descriptors for internal `TensorRole::Scratch`
    /// tensors, used to validate manifest alignment obligations fail-closed
    /// without requiring external caller arguments.
    pub scratch_tensor_layouts: Vec<DispatchScratchTensorLayout>,
    pub launches: Vec<DispatchLaunch>,
    pub step_ops: Vec<DispatchStepOp>,
    pub obligations: Vec<ObligationTemplate>,
    /// Output refined index/range obligations typecheck-proven by this entry
    /// on its mutable output views, stamped as GPU-producer certificates in
    /// `ValidatedIndexCache` so downstream consumers in the same step bind
    /// with zero synchronous `read_to_host()` stalls.
    pub produced_obligations: Vec<ObligationTemplate>,
    /// External ABI buffer ordinals requiring
    /// [`seismic_operand::BindRequirement::DecodedWeightFitsF16`].
    /// Verified fail-closed before device issue on cold and cached paths.
    pub decoded_weight_fits_f16_buffers: Vec<usize>,
    /// Compile-time specialized extent upper bounds `(expr, max_cap)` whose runtime
    /// `W > max_cap` fallback was elided during codegen. Verified fail-closed in
    /// `bind_launch_env` across cold, cached, and replay paths.
    pub specialized_extent_bounds: Vec<(SymExpr, u32)>,
    /// Sealed executable manifest for unified cold/cache/replay bind validation.
    pub manifest: Option<ExecutableManifest>,
    /// Canonical region port/scalar/dimension dispatch bindings folded directly
    /// onto the single immutable ABI surface (replacing standalone `RegionDispatchManifest`).
    pub region_bindings: DispatchRegionBindings,
}

impl DispatchLayout {
    pub(super) fn has_ring_actions(&self) -> bool {
        self.launches.iter().any(|launch| !launch.ring_actions.is_empty())
    }

    /// Whether any scheduled launch or ABI parameter can park waiting on the
    /// host: kernel-internal `InDispatchWait` / inline `await_slot` OR a ring
    /// projection with `LeaseHeader` (`.await()` / `stream for`) or
    /// `SignalPlane` (`ring.signal(...)` followed by payload streaming).
    /// Signal-only and peek-only kernels bind only `RingProjection::Header`
    /// with `has_in_dispatch_wait == false` and never park waiting on the host.
    pub(super) fn has_in_kernel_host_wait(&self) -> bool {
        self.launches.iter().any(|launch| launch.has_in_dispatch_wait)
            || self.tensor_params.iter().any(|tp| {
                matches!(
                    tp.source,
                    DispatchTensorSource::Ring {
                        projection: RingProjection::LeaseHeader | RingProjection::SignalPlane { .. },
                        ..
                    }
                )
            })
    }

    pub(crate) fn check_domains(&self, values: &HashMap<ValId, i64>) -> Result<(), DispatchError> {
        shape::check_domains(&self.domains, values)
    }

    /// Padded global scratch bytes for one invocation at the given resolved
    /// shape. Includes the shared workspace and all dedicated scratch buffers.
    /// Caller tensors, results and CTA-local shared memory are separate.
    /// Uses the same layout evaluation as dispatch, without allocating buffers.
    pub fn scratch_padded_bytes(
        &self,
        vals: &HashMap<ValId, i64>,
        extents: &HashMap<(TensorId, usize), i64>,
    ) -> Result<u64, DispatchError> {
        let (_, _, bytes) = eval_scratch_requirements(self, vals, extents)?;
        Ok(bytes)
    }

    fn result_ports(&self) -> impl Iterator<Item = (&DispatchTensorParam, &DispatchResult)> {
        self.tensor_params.iter().filter_map(|tp| match &tp.source {
            DispatchTensorSource::Result(result) => Some((tp, result)),
            _ => None,
        })
    }
}

/// Scalar argument value passed at dispatch time.
#[derive(Clone, Copy, Debug)]
pub enum ScalarArg {
    F32(f32),
    U16(u16),
    I32(i32),
    U32(u32),
    U64(u64),
    Bool(bool),
    Range(u64, u64),
    OptIndex(Option<u64>),
}

/// Single bound argument in [`DispatchArgs`].
pub enum BoundArg<'a> {
    Tensor {
        tensor: &'a Arc<TensorInner>,
        cert: Option<&'a BufferCert>,
        mutable: bool,
    },
    /// Multi-plane Structure-of-Arrays tensor argument (e.g. `AffineK8` / `AffineV4`
    /// KV cache planes `[codes, coeffs]`). Plane 0 is the primary (`codes`) plane;
    /// planes `1..` are auxiliary planes (`coeffs`, etc.) in ABI ordinal order.
    MultiPlaneTensor {
        planes: Vec<&'a Arc<TensorInner>>,
        mutable: bool,
    },
    Scalar(ScalarArg),
    /// Explicit logical dimension binding for a live index-only dimension
    /// (`V`, `TB`, `U`, ...) not determined by any present tensor extent.
    Dim(u64),
    Ring(&'a RingHandle),
    Lease(&'a LeaseHandle),
    Absent,
}

/// Runtime argument bag produced by generated `KernelEntry::bind_args`.
#[derive(Default)]
pub struct DispatchArgs<'a> {
    pub params: Vec<(&'a str, BoundArg<'a>)>,
    /// Optional preallocated return destinations by region port name.
    /// A writable input is bound only in `params`, never repeated here.
    pub outputs: Vec<(&'a str, &'a Arc<TensorInner>)>,
}

impl<'a> DispatchArgs<'a> {
    pub fn with_capacity(param_cap: usize, output_cap: usize) -> Self {
        Self {
            params: Vec::with_capacity(param_cap),
            outputs: Vec::with_capacity(output_cap),
        }
    }
}

/// Fail-closed error returned by kernel dispatch / enqueue.
#[derive(Debug)]
pub enum DispatchError {
    Cancelled,
    Compilation(Box<super::compile::CompilationError>),
    CheckFailed {
        entry: String,
        launch: usize,
        status: u32,
        coordinates: Vec<u32>,
        origin: Option<seismic_loop_ir::compute::SourceOrigin>,
        span: Option<seismic_lang::Span>,
    },
    NotFormed,
    OptionalPortMismatch {
        port: &'static str,
        spec_present: bool,
        arg_present: bool,
    },
    DeviceMismatch {
        param: String,
    },
    MissingArg {
        param: String,
    },
    MissingDim {
        entry: String,
        dim: String,
    },
    UnexpectedArgKind {
        param: String,
        expected: &'static str,
    },
    RankMismatch {
        param: String,
        expected: usize,
        actual: usize,
    },
    PlaneCountMismatch {
        param: String,
        expected: usize,
        actual: usize,
    },
    DimensionMismatch {
        val_id: ValId,
        expected: i64,
        actual: i64,
    },
    UnboundSymbol(ValId),
    SymEval(String),
    InvalidIndirectGrid(String),
    Cert(CertError),
    CertValidation {
        entry: String,
        param: String,
        error: CertValidationError,
    },
    HostRead(String),
    ResultAllocation { param: String, error: crate::api::TensorError },
    Execution(ExecutionError),
}

impl fmt::Display for DispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CheckFailed { entry, launch, status, coordinates, origin, span } => {
                write!(f, "entry `{entry}` launch {launch} failed {} at lowered statement {}",
                    seismic_loop_ir::check_failure_message(*status),
                    seismic_loop_ir::check_failure_site(*status).0)?;
                if !coordinates.is_empty() {
                    write!(f, " in parallel iteration {coordinates:?}")?;
                }
                if let Some(origin) = origin {
                    write!(f, " (instance {}, statement {})", origin.entry_instance.0, origin.stmt_id.0)?;
                }
                if let Some(span) = span {
                    write!(f, " at bytes {}..{}", span.start, span.end)?;
                }
                Ok(())
            }
            Self::Compilation(error) => error.fmt(f),
            Self::Cancelled => write!(f, "dispatch cancelled during a host handoff"),
            Self::NotFormed => write!(f, "kernel was not formed on an opened device"),
            Self::OptionalPortMismatch {
                port,
                spec_present,
                arg_present,
            } => write!(
                f,
                "optional port `{port}` presence mismatch: Spec has present={spec_present}, Args has present={arg_present}"
            ),
            Self::DeviceMismatch { param } => {
                write!(f, "tensor argument `{param}` belongs to a different device")
            }
            Self::MissingArg { param } => write!(f, "missing required argument `{param}`"),
            Self::MissingDim { entry, dim } => write!(
                f,
                "missing explicit logical dimension `{dim}` for entry `{entry}`"
            ),
            Self::UnexpectedArgKind { param, expected } => {
                write!(f, "argument `{param}` has unexpected kind (expected {expected})")
            }
            Self::RankMismatch {
                param,
                expected,
                actual,
            } => write!(
                f,
                "tensor argument `{param}` rank mismatch: expected {expected}, got {actual}"
            ),
            Self::PlaneCountMismatch {
                param,
                expected,
                actual,
            } => write!(
                f,
                "multi-plane tensor argument `{param}` plane count mismatch: expected {expected}, got {actual}"
            ),
            Self::DimensionMismatch {
                val_id,
                expected,
                actual,
            } => write!(
                f,
                "symbolic dimension {val_id:?} mismatch: expected {expected}, got {actual}"
            ),
            Self::UnboundSymbol(vid) => write!(f, "unbound symbolic scalar parameter {vid:?}"),
            Self::SymEval(msg) => write!(f, "symbolic expression evaluation failed: {msg}"),
            Self::InvalidIndirectGrid(msg) => {
                write!(f, "invalid indirect dispatch grid: {msg}")
            }
            Self::Cert(e) => write!(f, "certificate error: {e}"),
            Self::CertValidation {
                entry,
                param,
                error,
            } => write!(
                f,
                "bind obligation validation failed for ({entry}, {param}): {error}"
            ),
            Self::ResultAllocation { param, error } => {
                write!(f, "cannot allocate result `{param}`: {error}")
            }
            Self::HostRead(msg) => write!(f, "host read failed during obligation check: {msg}"),
            Self::Execution(e) => write!(f, "execution failed: {e}"),
        }
    }
}

impl std::error::Error for DispatchError {}

impl From<super::compile::CompilationError> for DispatchError {
    fn from(error: super::compile::CompilationError) -> Self {
        Self::Compilation(Box::new(error))
    }
}

impl From<CertError> for DispatchError {
    fn from(e: CertError) -> Self {
        Self::Cert(e)
    }
}

impl From<CertValidationError> for DispatchError {
    fn from(error: CertValidationError) -> Self {
        Self::CertValidation {
            entry: "<unknown>".to_owned(),
            param: "<unknown>".to_owned(),
            error,
        }
    }
}

fn map_cert_err(entry: &str, param: &str, err: CertError) -> DispatchError {
    match err {
        CertError::Validation(error) => DispatchError::CertValidation {
            entry: entry.to_owned(),
            param: param.to_owned(),
            error,
        },
        other => DispatchError::Cert(other),
    }
}

impl From<ExecutionError> for DispatchError {
    fn from(e: ExecutionError) -> Self {
        Self::Execution(e)
    }
}

/// A dimension has one value across specialization, explicit arguments and
/// all tensor views, including dimensions recovered from composite extents.
pub(super) fn bind_dimension(
    env: &mut HashMap<ValId, i64>,
    val_id: ValId,
    actual: i64,
) -> Result<bool, DispatchError> {
    match env.entry(val_id) {
        std::collections::hash_map::Entry::Vacant(slot) => {
            // Extent inversion can produce a signed intermediate, but a
            // newly solved dimension is a natural even without a where clause.
            if actual < 0 {
                return Err(DispatchError::SymEval(format!(
                    "negative inferred dimension {val_id:?} = {actual}"
                )));
            }
            slot.insert(actual);
            Ok(true)
        }
        std::collections::hash_map::Entry::Occupied(slot) if *slot.get() == actual => Ok(false),
        std::collections::hash_map::Entry::Occupied(slot) => Err(DispatchError::DimensionMismatch {
            val_id,
            expected: *slot.get(),
            actual,
        }),
    }
}

/// Solve a symbolic extent equation `expr == target` for a single unbound
/// [`ValId`] when all other symbols in `expr` are already known in `val_env`.
/// Returns `Ok(true)` if a new symbol was bound, `Ok(false)` if already known
/// or still waiting on another symbol, or `Err` on inconsistency.
fn try_solve_sym_extent(
    expr: &SymExpr,
    target: i64,
    val_env: &mut HashMap<ValId, i64>,
    extents: &HashMap<(TensorId, usize), i64>,
) -> Result<bool, DispatchError> {
    let overflow = || DispatchError::SymEval(format!(
        "integer overflow solving symbolic extent {expr:?} == {target}"
    ));
    match expr {
        SymExpr::Param(vid) => bind_dimension(val_env, *vid, target),
        SymExpr::Add(a, b) => {
            if let Ok(av) = eval_sym_expr(a, val_env, extents) {
                try_solve_sym_extent(b, target.checked_sub(av).ok_or_else(overflow)?, val_env, extents)
            } else if let Ok(bv) = eval_sym_expr(b, val_env, extents) {
                try_solve_sym_extent(a, target.checked_sub(bv).ok_or_else(overflow)?, val_env, extents)
            } else {
                Ok(false)
            }
        }
        SymExpr::Sub(a, b) => {
            if let Ok(bv) = eval_sym_expr(b, val_env, extents) {
                try_solve_sym_extent(a, target.checked_add(bv).ok_or_else(overflow)?, val_env, extents)
            } else if let Ok(av) = eval_sym_expr(a, val_env, extents) {
                try_solve_sym_extent(b, av.checked_sub(target).ok_or_else(overflow)?, val_env, extents)
            } else {
                Ok(false)
            }
        }
        SymExpr::Mul(a, b) => {
            if let Ok(av) = eval_sym_expr(a, val_env, extents) {
                if av != 0 && target.checked_rem(av).ok_or_else(overflow)? == 0 {
                    return try_solve_sym_extent(b, target / av, val_env, extents);
                }
            } else if let Ok(bv) = eval_sym_expr(b, val_env, extents) {
                if bv != 0 && target.checked_rem(bv).ok_or_else(overflow)? == 0 {
                    return try_solve_sym_extent(a, target / bv, val_env, extents);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

/// Evaluate a [`SymExpr`] against concrete runtime `ValId` and `(TensorId, axis)` bindings.
pub fn eval_sym_expr(
    expr: &SymExpr,
    vals: &HashMap<ValId, i64>,
    extents: &HashMap<(TensorId, usize), i64>,
) -> Result<i64, DispatchError> {
    match expr {
        SymExpr::Const(c) => Ok(*c),
        SymExpr::Param(vid) => vals
            .get(vid)
            .copied()
            .ok_or(DispatchError::UnboundSymbol(*vid)),
        SymExpr::Axis(aid) => Err(DispatchError::SymEval(format!(
            "cannot evaluate loop axis {aid:?} outside kernel"
        ))),
        SymExpr::Extent { tensor, axis } => extents.get(&(*tensor, *axis)).copied().ok_or_else(
            || DispatchError::SymEval(format!("missing extent for ({tensor:?}, axis={axis})")),
        ),
        SymExpr::Add(a, b) => eval_sym_expr(a, vals, extents)?
            .checked_add(eval_sym_expr(b, vals, extents)?)
            .ok_or_else(|| DispatchError::SymEval("integer overflow in Add".to_owned())),
        SymExpr::Sub(a, b) => eval_sym_expr(a, vals, extents)?
            .checked_sub(eval_sym_expr(b, vals, extents)?)
            .ok_or_else(|| DispatchError::SymEval("integer overflow in Sub".to_owned())),
        SymExpr::Mul(a, b) => eval_sym_expr(a, vals, extents)?
            .checked_mul(eval_sym_expr(b, vals, extents)?)
            .ok_or_else(|| DispatchError::SymEval("integer overflow in Mul".to_owned())),
        SymExpr::FloorDiv(a, b) => {
            let lhs = eval_sym_expr(a, vals, extents)?;
            let rhs = eval_sym_expr(b, vals, extents)?;
            if rhs == 0 {
                return Err(DispatchError::SymEval("division by zero in FloorDiv".to_owned()));
            }
            lhs.checked_div_euclid(rhs)
                .ok_or_else(|| DispatchError::SymEval("integer overflow in FloorDiv".to_owned()))
        }
        SymExpr::CeilDiv(a, b) => {
            let lhs = eval_sym_expr(a, vals, extents)?;
            let rhs = eval_sym_expr(b, vals, extents)?;
            SymExpr::checked_ceil_div(lhs, rhs).ok_or_else(|| {
                DispatchError::SymEval(format!("non-positive divisor {rhs} in CeilDiv"))
            })
        }
        SymExpr::Max(a, b) => Ok(eval_sym_expr(a, vals, extents)?.max(eval_sym_expr(b, vals, extents)?)),
        SymExpr::Min(a, b) => Ok(eval_sym_expr(a, vals, extents)?.min(eval_sym_expr(b, vals, extents)?)),
    }
}

pub(crate) enum BackendSubmission {
    Completed,
    #[cfg(test)]
    Delayed(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>),
    /// Traced submission shared with [`TraceSink`] so completion waiting and
    /// trace collection observe the same underlying backend submission.
    Traced(Arc<RouteSubmission>),
    #[cfg(target_os = "macos")]
    Metal(seismic_metal::DirectSubmission),
    Cuda(seismic_cuda::direct::DirectSubmission),
    #[cfg(not(target_os = "macos"))]
    Vulkan(vulkan::Submission),
}

impl BackendSubmission {
    pub(crate) fn queue_submission_count(&self) -> usize {
        match self {
            Self::Completed => 0,
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(sub) => sub.count(),
            _ => 1,
        }
    }

    pub(crate) fn is_completed(&self) -> Result<bool, DispatchError> {
        self.completed().map_err(DispatchError::Execution)
    }

    pub(crate) fn finish(self) -> Result<(), DispatchError> {
        self.ended().map_err(DispatchError::Execution)
    }

    /// Publish one shared fence for the caller and every touched allocation.
    /// A CUDA fill batch follows the compute stream's event through `native()`.
    pub(super) fn into_fence(
        self,
        signal_device: Option<&DeviceInner>,
    ) -> (Arc<dyn DeviceCompletion>, Option<TransferSync>) {
        let route = match self {
            Self::Traced(route) => route,
            Self::Cuda(sub) => Arc::new(RouteSubmission::Committed(Committed::Cuda(sub))),
            #[cfg(target_os = "macos")]
            Self::Metal(sub) => Arc::new(RouteSubmission::Committed(Committed::Metal(sub))),
            other => return (Arc::new(other), None),
        };
        // Use the batch's own completion event, including for traced launches.
        // Every consumer retains the same event until its wait has retired.
        let sync = signal_device.map(|device| TransferSync::from_cuda_fill(device, &route));
        (route, sync)
    }
}

impl DeviceCompletion for BackendSubmission {
    #[cfg(not(target_os = "macos"))]
    fn ready_vulkan_wait(&self) -> Option<crate::completion::VulkanWait> {
        match self {
            Self::Vulkan(sub) => sub.ready_timeline_wait(),
            Self::Traced(route) => route.ready_vulkan_wait(),
            _ => None,
        }
    }

    fn completed(&self) -> Result<bool, ExecutionError> {
        match self {
            Self::Completed => Ok(true),
            #[cfg(test)]
            Self::Delayed(pair) => Ok(*pair.0.lock().expect("delayed submission lock")),
            Self::Traced(route) => route.completed(),
            #[cfg(target_os = "macos")]
            Self::Metal(sub) => sub.completed(),
            Self::Cuda(sub) => sub.completed(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(sub) => sub.completed(),
        }
    }

    fn ended(&self) -> Result<(), ExecutionError> {
        match self {
            Self::Completed => Ok(()),
            #[cfg(test)]
            Self::Delayed(pair) => {
                let (lock, cvar) = pair.as_ref();
                let mut done = lock.lock().expect("delayed submission lock");
                while !*done {
                    done = cvar.wait(done).expect("delayed submission condvar");
                }
                Ok(())
            }
            Self::Traced(route) => route.ended(),
            #[cfg(target_os = "macos")]
            Self::Metal(sub) => sub.finish(),
            Self::Cuda(sub) => sub.finish(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(sub) => sub.finish(),
        }
    }
}

/// A result tied to the bound evaluated for the exact call that produced it.
pub struct ReturnedLeaf {
    tensor: Arc<TensorInner>,
    refinement: Option<(ScalarRefinement, u64)>,
}

impl ReturnedLeaf {
    pub fn into_tensor(self) -> Arc<TensorInner> {
        assert!(self.refinement.is_none(), "refined scalar decoded as a tensor");
        self.tensor
    }

    pub fn read_word(&self) -> Result<Vec<u8>, DispatchError> {
        let bytes = self.tensor.read_to_host().map_err(|e| DispatchError::HostRead(e.to_string()))?;
        if let Some((kind, bound)) = self.refinement {
            kind.validate(&bytes, bound)?;
        }
        Ok(bytes)
    }
}

/// Handle to an enqueued kernel dispatch, retaining certificate execution
/// hazard pins and any temporary scratch allocations until completion.
pub struct PendingDispatch {
    // Declared FIRST and drained in Drop so GPU work always completes before
    // hazard pins or temporary scratch allocations are released.
    submission: Option<Arc<dyn DeviceCompletion>>,
    hazard_pins: Vec<ExecutionHazardPin>,
    storage: Arc<DispatchStorage>,
    results: Vec<ReturnedLeaf>,
    cache: Arc<ValidatedIndexCache>,
}

impl PendingDispatch {
    /// Owning selections in issue order. Borrowed legacy calls retain their
    /// own program externally and do not contribute to this list.
    pub fn selections(&self) -> &[Arc<FormedCompiledKernel>] {
        &self.storage.selections
    }

    /// Non-blocking poll of whether the enqueued kernel has finished on the device.
    pub fn is_completed(&self) -> Result<bool, DispatchError> {
        match &self.submission {
            Some(sub) => sub.completed().map_err(DispatchError::Execution),
            None => Ok(true),
        }
    }

    /// Block until the enqueued kernel completes on the device, then release
    /// execution hazard pins and temporary scratch storage.
    pub fn wait(mut self) -> Result<(), DispatchError> {
        self.finish()
    }

    /// Complete the dispatch and transfer the physical result tensors in
    /// schema leaf order. No device-to-host copy is needed for tensor leaves.
    pub fn wait_results(self) -> Result<Vec<Arc<TensorInner>>, DispatchError> {
        self.wait_leaves()?.into_iter().map(|leaf| {
            if leaf.refinement.is_some() {
                leaf.read_word()?;
            }
            Ok(leaf.tensor)
        }).collect()
    }

    /// Decoders consume a refined word through the same read that checks it.
    pub fn wait_leaves(mut self) -> Result<Vec<ReturnedLeaf>, DispatchError> {
        self.finish()?;
        Ok(std::mem::take(&mut self.results))
    }

    fn finish(&mut self) -> Result<(), DispatchError> {
        if let Some(sub) = self.submission.take() {
            if let Err(err) = sub.ended() {
                if err.is_unfenced() {
                    self.storage.quarantine(&err, std::mem::take(&mut self.hazard_pins));
                }
                self.hazard_pins.clear();
                self.cache.invalidate_after_uncertain_submit(&self.storage.written_alloc_ids);
                return Err(DispatchError::Execution(err));
            }
        }
        Ok(())
    }
}

impl Drop for PendingDispatch {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// Physical view identity for a runtime argument or an externally written tensor.
pub fn tensor_geometry(tensor: &TensorInner) -> ViewGeometryKey {
    ViewGeometryKey {
        allocation_id: tensor.allocation().identity(),
        slab_lease: tensor.slab_lease(),
        byte_offset: tensor.byte_offset(),
        byte_len: tensor.byte_len(),
        repr: tensor.representation(),
        shape: tensor.extents().iter().map(|&e| e as usize).collect(),
        strides: tensor.strides().iter().map(|&s| s as isize).collect(),
    }
}

/// A price may depend on the count of present optional indices only if
/// the same observation is still available at the pinned input generation.
pub(super) fn present_indices(cache: &ValidatedIndexCache, tensor: &TensorInner) -> Option<u64> {
    if !tensor.is_contiguous() { return None; }
    let geometry = tensor_geometry(tensor);
    cache.present_indices(&InputGenSnapshot {
        write_gen: cache.current_write_gen(geometry.allocation_id),
        geometry,
    })
}

fn read_tensor_bytes_for_obligation(
    cache: &ValidatedIndexCache,
    tensor: &TensorInner,
    snapshot: &InputGenSnapshot,
) -> Result<Vec<u8>, DispatchError> {
    if let Some(shadow) = cache.host_shadow(snapshot) {
        return Ok(shadow.to_vec());
    }
    HOST_READBACK_COUNT.fetch_add(1, Ordering::Relaxed);
    THREAD_HOST_READBACK_COUNT.with(|c| c.set(c.get().saturating_add(1)));
    tensor
        .read_to_host()
        .map_err(|e| DispatchError::HostRead(e.to_string()))
}

fn decode_index_u64s(
    cache: &ValidatedIndexCache,
    tensor: &TensorInner,
    snapshot: &InputGenSnapshot,
    entry: &str,
    param: &str,
) -> Result<Vec<u64>, DispatchError> {
    let bytes = read_tensor_bytes_for_obligation(cache, tensor, snapshot)?;
    let repr_name = representation_info(tensor.representation()).name;
    match repr_name {
        "u32" => {
            if bytes.len() % 4 != 0 {
                return Err(DispatchError::HostRead(format!(
                    "u32 index buffer byte length {} is not a multiple of 4",
                    bytes.len()
                )));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect())
        }
        "i32" => {
            if bytes.len() % 4 != 0 {
                return Err(DispatchError::HostRead(format!(
                    "i32 index buffer byte length {} is not a multiple of 4",
                    bytes.len()
                )));
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for (idx, c) in bytes.chunks_exact(4).enumerate() {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v == -1 {
                    // `-1i32` (`0xffff_ffff`) is the niche sentinel for `Option<Index<N>>::None`;
                    // pass `u32::MAX` through so `validate_index_bounds` accepts it iff
                    // `absent_sentinel == Some(u32::MAX as u64)` and rejects it otherwise.
                    out.push(u64::from(u32::MAX));
                } else if v < 0 {
                    return Err(DispatchError::CertValidation {
                        entry: entry.to_owned(),
                        param: param.to_owned(),
                        error: CertValidationError::IndexOutOfBounds {
                            index: idx,
                            value: v as u64,
                            bound: 0,
                        },
                    });
                } else {
                    out.push(v as u64);
                }
            }
            Ok(out)
        }
        "u64" => {
            if bytes.len() % 8 != 0 {
                return Err(DispatchError::HostRead(format!(
                    "u64 index buffer byte length {} is not a multiple of 8",
                    bytes.len()
                )));
            }
            Ok(bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect())
        }
        other => Err(DispatchError::HostRead(format!(
            "unsupported index buffer representation `{other}` for bind obligation validation"
        ))),
    }
}

fn decode_niche_enum_u64s(
    cache: &ValidatedIndexCache,
    tensor: &TensorInner,
    snapshot: &InputGenSnapshot,
) -> Result<Vec<u64>, DispatchError> {
    let bytes = read_tensor_bytes_for_obligation(cache, tensor, snapshot)?;
    let info = seismic_lang::registry::representation_info(tensor.representation());
    match info.name {
        "u32" | "i32" => {
            if bytes.len() % 4 != 0 {
                return Err(DispatchError::HostRead(format!(
                    "{} niche enum buffer byte length {} is not a multiple of 4",
                    info.name,
                    bytes.len()
                )));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect())
        }
        "u64" => {
            if bytes.len() % 8 != 0 {
                return Err(DispatchError::HostRead(format!(
                    "u64 niche enum buffer byte length {} is not a multiple of 8",
                    bytes.len()
                )));
            }
            Ok(bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect())
        }
        other => Err(DispatchError::HostRead(format!(
            "unsupported niche enum buffer representation `{other}` for bind obligation validation"
        ))),
    }
}

fn decode_range_pairs(
    cache: &ValidatedIndexCache,
    tensor: &TensorInner,
    snapshot: &InputGenSnapshot,
    entry: &str,
    param: &str,
) -> Result<Vec<(u64, u64)>, DispatchError> {
    let flat = decode_index_u64s(cache, tensor, snapshot, entry, param)?;
    if representation_info(tensor.representation()).name == "u64" {
        return Ok(flat
            .into_iter()
            .map(|w| (w & 0xffff_ffff, w >> 32))
            .collect());
    }
    if flat.len() % 2 != 0 {
        return Err(DispatchError::HostRead(format!(
            "range buffer element count {} is not even",
            flat.len()
        )));
    }
    Ok(flat.chunks_exact(2).map(|p| (p[0], p[1])).collect())
}

fn pack_words_le_into(words: &[u64], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(words.len() * 8);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

fn allocate_device_scratch_buffer(
    device: &Arc<DeviceInner>,
    charges: &crate::memory::Charges,
    bytes: u64,
) -> Result<Arc<Allocation>, DispatchError> {
    let size = bytes.max(16);
    charges.of_device(device);
    Ok(charges.allocate_contract(Contract::DeviceOnly, size, ARENA_ALIGN_BYTES, None)?)
}

/// Shared owner of one scratch arena backing [`Allocation`] and its optional
/// admitted ledger [`seismic_memory::ledger::Claim`].
///
/// `alloc` is declared FIRST so the native device allocation (whose
/// `Carved`/`Charge` already retains its ledger `Arc<Record>`) drops and frees
/// bytes BEFORE `_claim` releases the ledger `Holder` — regardless of whether
/// the arena, a standby slot, `overflow`, or an in-flight [`StepScratchLease`]
/// drops the last reference.
pub(crate) struct ScratchBackingOwner {
    alloc: Arc<Allocation>,
    _claim: Option<seismic_memory::ledger::Claim>,
}

impl ScratchBackingOwner {
    fn new(alloc: Arc<Allocation>, claim: Option<seismic_memory::ledger::Claim>) -> Self {
        Self {
            alloc,
            _claim: claim,
        }
    }

    #[inline]
    fn alloc(&self) -> &Arc<Allocation> {
        &self.alloc
    }
}

/// RAII lease held by [`super::step_graph::StepCompletion`] keeping a step's
/// scratch backing AND overflow [`ScratchBackingOwner`] / [`Allocation`]s alive
/// and marking that backing as in-flight until device completion or drop.
pub(crate) struct StepScratchLease {
    _flight_token: Option<Arc<()>>,
    retained_backings: Vec<Arc<ScratchBackingOwner>>,
    retained_allocs: Vec<Arc<Allocation>>,
}

impl StepScratchLease {
    pub(crate) fn empty() -> Self {
        Self {
            _flight_token: None,
            retained_backings: Vec::new(),
            retained_allocs: Vec::new(),
        }
    }

    pub(crate) fn extend_allocs(&mut self, allocs: Vec<Arc<Allocation>>) {
        self.retained_allocs.extend(allocs);
    }

    pub(crate) fn len(&self) -> usize {
        self.retained_backings.len() + self.retained_allocs.len()
    }

    pub(crate) fn identities(&self) -> Vec<u64> {
        self.retained_backings
            .iter()
            .map(|b| b.alloc().identity())
            .chain(self.retained_allocs.iter().map(|a| a.identity()))
            .collect()
    }

    pub(crate) fn release(&mut self) {
        self.retained_allocs.clear();
        self.retained_backings.clear();
        self._flight_token = None;
    }
}

struct BackingSlot {
    owner: Arc<ScratchBackingOwner>,
    flight_token: Arc<()>,
}

impl BackingSlot {
    fn new(alloc: Arc<Allocation>, claim: Option<seismic_memory::ledger::Claim>) -> Self {
        Self {
            owner: Arc::new(ScratchBackingOwner::new(alloc, claim)),
            flight_token: Arc::new(()),
        }
    }

    #[inline]
    fn alloc(&self) -> &Arc<Allocation> {
        self.owner.alloc()
    }

    #[inline]
    fn is_in_flight(&self) -> bool {
        Arc::strong_count(&self.flight_token) > 1
    }
}

/// Whether `device` supports Hopper+ Programmatic Dependent Launch (PDL,
/// CUDA `compute_capability >= 9.0`). Always `false` on Ampere (`sm_86`),
/// Metal, Vulkan, and CPU.
pub(crate) fn device_supports_pdl(device: &DeviceInner) -> bool {
    match &device.kind {
        OpenedKind::Cuda(opened) => opened.info().compute_capability.major >= 9,
        _ => false,
    }
}

/// Persistent step-level device scratch arena owned by [`super::step_graph::CompiledStepPlan`].
///
/// Pre-assigns [`ScratchSlotId`] offsets from [`WorkspacePlacement`]
/// and bump-suballocates per-launch kernel scratch workspaces and dedicated
/// scratch buffers from ONE persistent device allocation, eliminating per-launch
/// `allocate_device_scratch` calls in steady state.
///
/// When a prior asynchronous [`super::step_graph::StepCompletion`] is still
/// in flight (holding a [`StepScratchLease`] with a cloned flight token),
/// [`Self::reset_for_step`] leases a separate backing buffer (reusing a free
/// standby buffer if available) so concurrent flights never race on the same
/// mutable cursor or drop in-flight backing/overflow allocations.
static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

pub struct StepScratchArena {
    arena_id: u64,
    charges: crate::memory::Charges,
    backing: Option<BackingSlot>,
    standby_backings: Vec<BackingSlot>,
    overflow: Vec<Arc<ScratchBackingOwner>>,
    slot_offsets: BTreeMap<ScratchSlotId, u64>,
    plan_reserved_bytes: u64,
    cursor_bytes: u64,
    high_water_bytes: u64,
    allocation_count: u64,
}

impl fmt::Debug for StepScratchArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepScratchArena")
            .field("capacity_bytes", &self.capacity_bytes())
            .field("standby_count", &self.standby_backings.len())
            .field("overflow_count", &self.overflow.len())
            .field("backing_in_flight", &self.is_backing_in_flight())
            .field("plan_reserved_bytes", &self.plan_reserved_bytes)
            .field("cursor_bytes", &self.cursor_bytes)
            .field("high_water_bytes", &self.high_water_bytes)
            .field("allocation_count", &self.allocation_count)
            .finish()
    }
}

impl StepScratchArena {
    const MAX_STANDBY_BACKINGS: usize = 4;

    /// Construct a step scratch arena directly from a unified [`WorkspacePlacement`]
    /// and [`GraphScratchBacking`] policy, charging all primary, standby, and
    /// overflow allocations strictly through caller `charges`.
    pub fn from_workspace_placement(
        placement: &WorkspacePlacement,
        graph_backing: GraphScratchBacking,
        charges: crate::memory::Charges,
    ) -> Self {
        let plan_total_bytes = match graph_backing {
            GraphScratchBacking::CallerBacked => 0,
            GraphScratchBacking::ArenaBacked => placement.total_bytes,
        };
        Self::new(&placement.slot_offsets, plan_total_bytes, charges)
    }

    /// Construct a step scratch arena seeded with planned [`ScratchSlotId`] offsets,
    /// charging all primary, standby, and overflow allocations strictly through
    /// caller `charges` (non-optional by construction).
    pub fn new(
        slot_offsets: &BTreeMap<ScratchSlotId, u64>,
        plan_total_bytes: u64,
        charges: crate::memory::Charges,
    ) -> Self {
        let reserved = align_up_256(plan_total_bytes);
        Self {
            arena_id: super::reserve_ids(&NEXT_ARENA_ID, 1),
            charges,
            backing: None,
            standby_backings: Vec::new(),
            overflow: Vec::new(),
            slot_offsets: slot_offsets.clone(),
            plan_reserved_bytes: reserved,
            cursor_bytes: reserved,
            high_water_bytes: reserved,
            allocation_count: 0,
        }
    }

    /// Unique monotonic identifier distinguishing this arena from any other
    /// simultaneous arena on the same physical store (`BackingId::ArenaWorkspace`).
    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.arena_id
    }

    /// Alias for [`Self::new`], charging all primary, standby, and overflow
    /// allocations strictly through caller `charges`.
    pub fn with_charges(
        slot_offsets: &BTreeMap<ScratchSlotId, u64>,
        plan_total_bytes: u64,
        charges: crate::memory::Charges,
    ) -> Self {
        Self::new(slot_offsets, plan_total_bytes, charges)
    }

    /// Current capacity of the primary persistent backing allocation in bytes.
    pub fn capacity_bytes(&self) -> u64 {
        self.backing.as_ref().map_or(0, |b| b.alloc().bytes())
    }

    /// Peak scratch bytes observed across all steps executed with this arena.
    pub fn high_water_bytes(&self) -> u64 {
        self.high_water_bytes
    }

    /// Total number of underlying device allocations performed by this arena.
    /// In steady state across repeated steps, this remains constant (zero per-step allocations).
    pub fn allocation_count(&self) -> u64 {
        self.allocation_count
    }

    /// Number of overflow allocations created during the most recently prepared step.
    pub fn overflow_count(&self) -> usize {
        self.overflow.len()
    }

    /// Whether the current primary backing allocation is still retained by an
    /// in-flight [`super::step_graph::StepCompletion`].
    pub fn is_backing_in_flight(&self) -> bool {
        self.backing.as_ref().is_some_and(BackingSlot::is_in_flight)
    }

    /// Acquire an RAII [`StepScratchLease`] retaining the current step's
    /// backing AND all overflow [`ScratchBackingOwner`] handles (preserving
    /// both `Allocation` and admitted `Claim` drop order) plus its in-flight
    /// token until [`super::step_graph::StepCompletion`] finishes or drops.
    pub(crate) fn lease_current_step(&self) -> StepScratchLease {
        let mut retained_backings =
            Vec::with_capacity(usize::from(self.backing.is_some()) + self.overflow.len());
        let flight_token = self.backing.as_ref().map(|b| {
            retained_backings.push(Arc::clone(&b.owner));
            Arc::clone(&b.flight_token)
        });
        for owner in &self.overflow {
            retained_backings.push(Arc::clone(owner));
        }
        StepScratchLease {
            _flight_token: flight_token,
            retained_backings,
            retained_allocs: Vec::new(),
        }
    }

    /// Reset bump cursor for a new step.
    ///
    /// - Prior in-flight steps already hold their own `Arc<ScratchBackingOwner>`
    ///   clones inside `StepCompletion`, so clearing `self.overflow` never frees
    ///   in-flight overflow buffers or their admitted claims early.
    /// - If `self.backing` is still retained by an in-flight `StepCompletion`,
    ///   leases a free standby backing of sufficient size (or allocates a fresh
    ///   per-flight backing) instead of racing on the in-flight backing's cursor.
    /// - Otherwise, if the previous step exceeded `capacity_bytes()`, grows the
    ///   primary backing once to cover `high_water_bytes` so subsequent steps
    ///   require zero allocations.
    pub fn reset_for_step(&mut self, device: &Arc<DeviceInner>) -> Result<(), DispatchError> {
        self.overflow.clear();
        let needed = self.high_water_bytes.max(self.plan_reserved_bytes);

        // Drop idle standby backings that are now undersized.
        self.standby_backings
            .retain(|b| b.is_in_flight() || b.alloc().bytes() >= needed);

        let backing_in_flight = self.backing.as_ref().is_some_and(BackingSlot::is_in_flight);

        if backing_in_flight {
            if let Some(pos) = self
                .standby_backings
                .iter()
                .position(|b| !b.is_in_flight() && b.alloc().bytes() >= needed)
            {
                let promoted = self.standby_backings.swap_remove(pos);
                if let Some(in_flight_backing) = self.backing.replace(promoted) {
                    if self.standby_backings.len() < Self::MAX_STANDBY_BACKINGS {
                        self.standby_backings.push(in_flight_backing);
                    }
                }
            } else {
                let target = super::layout::arena_backing_bytes_for_device(device, needed);
                let alloc = allocate_device_scratch_buffer(device, &self.charges, target)?;
                if let Some(in_flight_backing) = self.backing.take() {
                    if self.standby_backings.len() < Self::MAX_STANDBY_BACKINGS {
                        self.standby_backings.push(in_flight_backing);
                    }
                }
                self.backing = Some(BackingSlot::new(alloc, None));
                self.allocation_count += 1;
            }
        } else if needed > self.capacity_bytes() {
            // Drop the idle undersized backing FIRST so its bytes are freed back
            // to `self.charges` before allocating the grown backing (never paying
            // both peaks simultaneously).
            self.backing = None;
            let target = super::layout::arena_backing_bytes_for_device(device, needed);
            let alloc = allocate_device_scratch_buffer(device, &self.charges, target)?;
            self.backing = Some(BackingSlot::new(alloc, None));
            self.allocation_count += 1;
        }
        self.cursor_bytes = self.plan_reserved_bytes;
        Ok(())
    }

    /// Monotonic identity of the primary persistent backing allocation, if allocated.
    pub fn backing_identity(&self) -> Option<u64> {
        self.backing.as_ref().map(|b| b.alloc().identity())
    }

    /// Pre-planned byte offset for `slot`, if registered in this arena.
    pub fn slot_offset(&self, slot: ScratchSlotId) -> Option<u64> {
        self.slot_offsets.get(&slot).copied()
    }

    /// Return the persistent `(Allocation, byte_offset)` backing a planned [`ScratchSlotId`].
    pub(crate) fn slot_binding(&self, slot: ScratchSlotId) -> Option<(Arc<Allocation>, u64)> {
        let &offset = self.slot_offsets.get(&slot)?;
        self.backing.as_ref().map(|b| (Arc::clone(b.alloc()), offset))
    }

    /// Bytes reserved at the start of the backing allocation for planned scratch slots.
    #[inline]
    pub(crate) fn plan_reserved_bytes(&self) -> u64 {
        self.plan_reserved_bytes
    }

    /// Reset the per-kernel workspace bump cursor back to `plan_reserved_bytes`
    /// once all previously-prepared kernels in the current step have
    /// happened-before the next kernel (serial stream/command buffer).
    #[inline]
    pub(crate) fn reset_kernel_cursor(&mut self) {
        self.cursor_bytes = self.plan_reserved_bytes;
    }

    /// Position the per-kernel workspace bump cursor at a precomputed
    /// `CompiledDagPlacement` byte offset relative to `plan_reserved_bytes`.
    #[inline]
    pub(crate) fn set_kernel_cursor(&mut self, offset_from_plan_reserved: u64) {
        self.cursor_bytes = self
            .plan_reserved_bytes
            .saturating_add(offset_from_plan_reserved);
    }

    /// Pure planning pass for a step requiring `kernel_workspace_bytes`: selects
    /// and pins the exact primary/standby/replacement backing decision by
    /// backing identity WITHOUT allocating any device memory.
    ///
    /// - Warm reuse (`Empty`, `ReusePrimary`, `ReuseStandby`) reports 0 residual
    ///   bytes and skips ledger admission entirely.
    /// - Idle growth (`ReplaceIdle`) retires the idle undersized backing
    ///   synchronously before admitting and allocating `target_bytes`, so
    ///   physical peak is `target_bytes` (never `old + target`).
    /// - In-flight growth/contention (`AllocateAlongsideInFlight`) keeps the
    ///   in-flight backing alive, reporting peak `in_flight + target_bytes`,
    ///   largest single allocation `max(in_flight, target_bytes)`, and residual
    ///   `target_bytes`.
    pub fn plan_step(&self, kernel_workspace_bytes: u64) -> super::layout::ArenaReusePlan {
        use super::layout::{arena_backing_bytes_for_device, ArenaReusePlan};

        let logical_needed = self
            .plan_reserved_bytes
            .saturating_add(kernel_workspace_bytes);
        let target_bytes = arena_backing_bytes_for_device(self.charges.device(), logical_needed);
        if target_bytes == 0 {
            return ArenaReusePlan::Empty;
        }

        match self.backing.as_ref() {
            None => {
                if let Some(slot) = self
                    .standby_backings
                    .iter()
                    .find(|b| !b.is_in_flight() && b.alloc().bytes() >= target_bytes)
                {
                    ArenaReusePlan::ReuseStandby {
                        allocation_id: slot.alloc().identity(),
                        capacity: slot.alloc().bytes(),
                    }
                } else {
                    ArenaReusePlan::ColdAllocate { target_bytes }
                }
            }
            Some(primary) if !primary.is_in_flight() => {
                let cap = primary.alloc().bytes();
                if cap >= target_bytes {
                    ArenaReusePlan::ReusePrimary {
                        allocation_id: primary.alloc().identity(),
                        capacity: cap,
                    }
                } else {
                    ArenaReusePlan::ReplaceIdle {
                        old_capacity: cap,
                        target_bytes,
                    }
                }
            }
            Some(primary) => {
                if let Some(slot) = self
                    .standby_backings
                    .iter()
                    .find(|b| !b.is_in_flight() && b.alloc().bytes() >= target_bytes)
                {
                    ArenaReusePlan::ReuseStandby {
                        allocation_id: slot.alloc().identity(),
                        capacity: slot.alloc().bytes(),
                    }
                } else {
                    ArenaReusePlan::AllocateAlongsideInFlight {
                        in_flight_allocation_id: primary.alloc().identity(),
                        in_flight_capacity: primary.alloc().bytes(),
                        target_bytes,
                    }
                }
            }
        }
    }

    /// Return `(allocation_id, bytes)` for all retained standby/in-flight
    /// backings that remain live beside `plan`'s active slot (so `MemoryLayout`
    /// accounts for every retained backing without double-counting).
    pub(crate) fn retained_standbys_for(&self, plan: super::layout::ArenaReusePlan) -> Vec<(u64, u64)> {
        use super::layout::ArenaReusePlan;
        let mut out = Vec::new();
        let active_standby_id = match plan {
            ArenaReusePlan::ReuseStandby { allocation_id, .. } => Some(allocation_id),
            _ => None,
        };
        // When reusing a standby while primary is in-flight, primary stays retained too.
        if matches!(plan, ArenaReusePlan::ReuseStandby { .. }) {
            if let Some(ref primary) = self.backing {
                if primary.is_in_flight() {
                    out.push((primary.alloc().identity(), primary.alloc().bytes()));
                }
            }
        }
        for slot in &self.standby_backings {
            let id = slot.alloc().identity();
            if Some(id) == active_standby_id {
                continue;
            }
            out.push((id, slot.alloc().bytes()));
        }
        out
    }

    /// Synchronously retire an idle primary backing (and any idle standbys) so
    /// their bytes and admitted [`seismic_memory::ledger::Claim`]s are freed
    /// back to the ledger BEFORE admitting a replacement backing.
    pub(crate) fn retire_idle_backing(&mut self) {
        self.overflow.clear();
        if self.backing.as_ref().is_some_and(|b| !b.is_in_flight()) {
            self.backing = None;
        }
        self.standby_backings.retain(|b| b.is_in_flight());
    }

    /// Zero-allocation step reset: clears temporary overflow without allocating
    /// before the step's exact size is known.
    pub(crate) fn prepare_reset(&mut self) {
        self.overflow.clear();
        self.cursor_bytes = self.plan_reserved_bytes;
    }

    /// Execute the exact [`super::layout::ArenaReusePlan`] pinned during
    /// `prepare()`, allocating AT MOST ONCE strictly under `admitted_binding`'s
    /// confined `Charges` (when admitted via `AdmittedStep`, retaining its
    /// `Claim` inside `BackingSlot` through idle until eviction/drop) or
    /// `self.charges` (only on the legacy `execute_revalidated_async` wrapper).
    pub(crate) fn bind_planned(
        &mut self,
        device: &Arc<DeviceInner>,
        plan: super::layout::ArenaReusePlan,
        admitted_binding: Option<(crate::memory::Charges, seismic_memory::ledger::Claim)>,
    ) -> Result<(), DispatchError> {
        use super::layout::ArenaReusePlan;

        self.overflow.clear();
        let (admitted_charges, admitted_claim) = match admitted_binding {
            Some((c, cl)) => (Some(c), Some(cl)),
            None => (None, None),
        };
        let active_charges = admitted_charges.as_ref().unwrap_or(&self.charges);

        match plan {
            ArenaReusePlan::Empty => {}
            ArenaReusePlan::ReusePrimary {
                allocation_id,
                capacity,
            } => {
                debug_assert!(
                    self.backing.as_ref().is_some_and(|b| {
                        !b.is_in_flight()
                            && b.alloc().identity() == allocation_id
                            && b.alloc().bytes() >= capacity
                    }),
                    "invariant violated: ReusePrimary pinned backing no longer idle/matching"
                );
                self.high_water_bytes = self.high_water_bytes.max(capacity);
            }
            ArenaReusePlan::ReuseStandby {
                allocation_id,
                capacity,
            } => {
                let pos = self
                    .standby_backings
                    .iter()
                    .position(|b| !b.is_in_flight() && b.alloc().identity() == allocation_id)
                    .expect("invariant violated: ReuseStandby pinned backing no longer idle/present");
                let promoted = self.standby_backings.swap_remove(pos);
                debug_assert!(promoted.alloc().bytes() >= capacity);
                if let Some(prev) = self.backing.replace(promoted) {
                    if prev.is_in_flight()
                        && self.standby_backings.len() < Self::MAX_STANDBY_BACKINGS
                    {
                        self.standby_backings.push(prev);
                    }
                }
                self.high_water_bytes = self.high_water_bytes.max(capacity);
            }
            ArenaReusePlan::ReplaceIdle { target_bytes, .. } => {
                // Drop idle undersized backing FIRST so its bytes and claim are
                // freed before allocating `target_bytes` (never paying dual peak).
                if self.backing.as_ref().is_some_and(|b| !b.is_in_flight()) {
                    self.backing = None;
                }
                self.standby_backings
                    .retain(|b| b.is_in_flight() || b.alloc().bytes() >= target_bytes);
                let alloc = allocate_device_scratch_buffer(device, active_charges, target_bytes)?;
                self.backing = Some(BackingSlot::new(alloc, admitted_claim));
                self.allocation_count += 1;
                self.high_water_bytes = self.high_water_bytes.max(target_bytes);
            }
            ArenaReusePlan::AllocateAlongsideInFlight { target_bytes, .. } => {
                // Allocate BEFORE swapping out `self.backing` so an allocation
                // failure leaves the in-flight primary backing intact.
                let alloc = allocate_device_scratch_buffer(device, active_charges, target_bytes)?;
                if let Some(in_flight) = self.backing.take() {
                    if self.standby_backings.len() < Self::MAX_STANDBY_BACKINGS {
                        self.standby_backings.push(in_flight);
                    }
                }
                self.standby_backings
                    .retain(|b| b.is_in_flight() || b.alloc().bytes() >= target_bytes);
                self.backing = Some(BackingSlot::new(alloc, admitted_claim));
                self.allocation_count += 1;
                self.high_water_bytes = self.high_water_bytes.max(target_bytes);
            }
            ArenaReusePlan::ColdAllocate { target_bytes } => {
                let alloc = allocate_device_scratch_buffer(device, active_charges, target_bytes)?;
                self.backing = Some(BackingSlot::new(alloc, admitted_claim));
                self.allocation_count += 1;
                self.high_water_bytes = self.high_water_bytes.max(target_bytes);
            }
        }
        self.cursor_bytes = self.plan_reserved_bytes;
        Ok(())
    }

    /// Ensure the primary persistent backing allocation has at least
    /// `plan_reserved_bytes + kernel_workspace_bytes` bytes available before
    /// binding precomputed per-kernel workspace offsets.
    pub(crate) fn ensure_step_capacity(
        &mut self,
        device: &Arc<DeviceInner>,
        kernel_workspace_bytes: u64,
    ) -> Result<(), DispatchError> {
        let plan = self.plan_step(kernel_workspace_bytes);
        self.bind_planned(device, plan, None)
    }

    /// Clone the primary persistent backing allocation, if allocated.
    #[inline]
    pub(crate) fn backing_allocation(&self) -> Option<Arc<Allocation>> {
        self.backing.as_ref().map(|b| Arc::clone(b.alloc()))
    }

    /// Drop any temporary overflow chunks accumulated during a cold/mismatched
    /// prepare pass after every launch has been rebound onto the primary backing.
    #[inline]
    pub(crate) fn clear_overflow(&mut self) {
        self.overflow.clear();
    }

    /// Suballocate a 256-byte-aligned scratch slice from the persistent backing
    /// buffer with zero device allocations in steady state.
    pub(crate) fn suballocate(
        &mut self,
        device: &Arc<DeviceInner>,
        bytes: u64,
        align: u64,
    ) -> Result<(Arc<Allocation>, u64), DispatchError> {
        if !Arc::ptr_eq(device, self.charges.device()) {
            return Err(DispatchError::DeviceMismatch { param: "scratch arena".into() });
        }
        let align = align.max(ARENA_ALIGN_BYTES);
        debug_assert!(align.is_power_of_two());
        let aligned_off = align_up_pow2(self.cursor_bytes, align);
        let size = bytes.max(16);
        let end = aligned_off.saturating_add(size);

        if self.backing.is_none() {
            let initial_cap = super::layout::arena_backing_bytes_for_device(device, end);
            let alloc = allocate_device_scratch_buffer(device, &self.charges, initial_cap)?;
            self.allocation_count += 1;
            let result = (Arc::clone(&alloc), aligned_off);
            self.backing = Some(BackingSlot::new(alloc, None));
            self.cursor_bytes = end;
            self.high_water_bytes = self.high_water_bytes.max(end);
            return Ok(result);
        }

        if let Some(ref backing) = self.backing {
            if end <= backing.alloc().bytes() {
                self.cursor_bytes = end;
                self.high_water_bytes = self.high_water_bytes.max(end);
                return Ok((Arc::clone(backing.alloc()), aligned_off));
            }
        }

        // When no planned scratch slots live in `self.backing` and the kernel
        // workspace cursor is at 0 (no concurrent kernel in the current frontier
        // shares `self.backing`) and `self.backing` is not pinned by a prior
        // in-flight step, promote the larger allocation directly to `self.backing`
        // and retain the previous backing owner (allocation + admitted claim) in
        // `self.overflow` for earlier launches in this step. Subsequent sequential
        // kernels in the SAME step then reuse the promoted backing with zero
        // further allocations.
        if self.plan_reserved_bytes == 0
            && self.cursor_bytes == 0
            && !self.is_backing_in_flight()
        {
            let target_cap = super::layout::arena_backing_bytes_for_device(device, end);
            let alloc = allocate_device_scratch_buffer(device, &self.charges, target_cap)?;
            self.allocation_count += 1;
            let result = (Arc::clone(&alloc), aligned_off);
            if let Some(old) = self.backing.replace(BackingSlot::new(alloc, None)) {
                self.overflow.push(old.owner);
            }
            self.cursor_bytes = end;
            self.high_water_bytes = self.high_water_bytes.max(end);
            return Ok(result);
        }

        // Single-step overflow: allocate a temporary chunk and raise `high_water_bytes`
        // so the next `reset_for_step` consolidates everything into one persistent buffer.
        let alloc =
            allocate_device_scratch_buffer(device, &self.charges, align_up_256(size))?;
        self.allocation_count += 1;
        let result = (Arc::clone(&alloc), 0);
        self.overflow
            .push(Arc::new(ScratchBackingOwner::new(alloc, None)));
        self.cursor_bytes = end;
        self.high_water_bytes = self.high_water_bytes.max(end);
        Ok(result)
    }
}

/// Steps borrow the selection through issue. A standalone batch can outlive
/// its caller and retains the same selection across submissions.
#[derive(Clone)]
pub(super) enum KernelPin<'a> {
    Step(&'a FormedCompiledKernel),
    Batch(Arc<FormedCompiledKernel>),
}

impl KernelPin<'_> {
    fn formed(&self) -> &FormedCompiledKernel {
        match self {
            Self::Step(kernel) => kernel,
            Self::Batch(kernel) => kernel,
        }
    }
}

/// One resolved kernel launch within a [`PreparedLaunch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedKernelLaunch {
    /// Absolute Vulkan workgroup origin. Zero on unsliced launches.
    pub(crate) dispatch_base: [u32; 3],
    /// The private status binding is live only on launches that can fail.
    pub check_status_ordinal: Option<usize>,
    pub launch_index: usize,
    pub grid: ResolvedGrid,
    pub block: [u32; 3],
    pub dynamic_smem_bytes: u32,
}

impl PreparedKernelLaunch {
    fn record_identity(&self, sequence: &mut TraceSequence, formed: &FormedCompiledKernel, grid: [u64; 3]) {
        let Some(manifest) = formed.prepared().dispatch_layout().manifest.as_ref() else { return };
        let key = formed.launch_keys()[self.launch_index].as_str();
        sequence.push(crate::native::trace::Dispatch {
            artifact: key.as_bytes().try_into().expect("hex SHA256 native artifact key"),
            manifest: manifest.fingerprint,
            index: self.launch_index, grid, block: self.block, base: self.dispatch_base,
            shared: self.dynamic_smem_bytes,
            indirect: matches!(self.grid, ResolvedGrid::Indirect { .. }),
        });
    }

    fn traced(
        &self,
        entry: &str,
        workgroups: [u64; 3],
        counts: &mut HashMap<(String, usize), usize>,
    ) -> TracedLaunch {
        let counter = counts.entry((entry.to_owned(), self.launch_index)).or_default();
        let occurrence = *counter;
        *counter += 1;
        TracedLaunch {
            entry: entry.to_owned(),
            artifact: None,
            program: None,
            algorithm: None,
            indirect_envelope: matches!(self.grid, ResolvedGrid::Indirect { .. }),
            work: TracedWork::default(),
            launch: self.launch_index,
            occurrence,
            geometry: Some(TracedLaunchGeometry {
                workgroups,
                dispatch_base: self.dispatch_base,
                threads_per_workgroup: self.block.map(|size| u64::from(size.max(1))),
                shared_bytes: u64::from(self.dynamic_smem_bytes),
            }),
            device: None,
        }
    }


    pub(super) fn checked_grid(&self, entry_name: &str, idx: usize, device_spec: &seismic_operand::DeviceSpec) -> Result<[u64;3], DispatchError> {
        let limits = device_spec.limits();
        let launch = self;
        let block_threads = launch.block[0]
            .saturating_mul(launch.block[1])
            .saturating_mul(launch.block[2]);
        if block_threads == 0 || block_threads > limits.max_threads_per_cta {
            return Err(DispatchError::SymEval(format!(
                "{entry_name}: launch[{idx}] block {:?} ({block_threads} threads) violates max_threads_per_cta {}",
                launch.block, limits.max_threads_per_cta
            )));
        }
        for axis in 0..3 {
            if launch.block[axis] == 0 || launch.block[axis] > limits.max_local_size[axis] {
                return Err(DispatchError::SymEval(format!(
                    "{entry_name}: launch[{idx}] block[{axis}]={} violates max_local_size {}",
                    launch.block[axis], limits.max_local_size[axis]
                )));
            }
        }
        let total_smem = launch
            .dynamic_smem_bytes
            .saturating_add(limits.reserved_smem_bytes_per_cta);
        if total_smem > limits.max_smem_bytes_per_cta {
            return Err(DispatchError::SymEval(format!(
                "{entry_name}: launch[{idx}] smem (dynamic={} + reserved={}) = {total_smem} exceeds max_smem_bytes_per_cta {}",
                launch.dynamic_smem_bytes,
                limits.reserved_smem_bytes_per_cta,
                limits.max_smem_bytes_per_cta
            )));
        }
        use seismic_lang::registry::BackendName;
        if matches!(launch.grid, ResolvedGrid::Indirect { command: IndirectCommand::Count(_), .. })
            && matches!(crate::compile_bridge::backend_name_from_device_spec(device_spec),
                BackendName::Metal | BackendName::Vulkan)
        {
            return Err(DispatchError::InvalidIndirectGrid(format!(
                "{entry_name}: launch[{idx}] native indirect dispatch requires three u32 words"
            )));
        }
        launch.grid.checked_dimensions(entry_name, idx, limits.max_grid_dim)
    }
}

/// A GPU-producer certificate computed during launch binding. It enters
/// the global [`ValidatedIndexCache`] only when the step submits to the device.
#[derive(Clone, Debug)]
pub struct PlannedProducerCert {
    pub producer_entry: seismic_lang::ids::StableEntryId,
    pub coverage: super::cert::WriteCoverageProof,
    pub geometry: ViewGeometryKey,
    pub obligation: ResolvedObligation,
}

/// Byte range written by a mutable output binding during an in-progress step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WrittenByteRange {
    pub allocation_id: u64,
    pub byte_offset: u64,
    pub byte_len: u64,
}

impl WrittenByteRange {
    fn from_geometry(g: &ViewGeometryKey) -> Self {
        Self {
            allocation_id: g.allocation_id,
            byte_offset: g.byte_offset,
            byte_len: g.byte_len,
        }
    }

    fn overlaps(&self, other: &Self) -> bool {
        if self.allocation_id != other.allocation_id || self.byte_len == 0 || other.byte_len == 0 {
            return false;
        }
        let self_end = self.byte_offset.saturating_add(self.byte_len);
        let other_end = other.byte_offset.saturating_add(other.byte_len);
        self.byte_offset < other_end && other.byte_offset < self_end
    }
}

/// Step-private overlay of GPU-written byte ranges and planned producer certs
/// accumulated strictly in topological execution order inside
/// [`super::step_graph::CompiledStepPlan`].
///
/// Indexed by `allocation_id` so ancestor-filtered queries (`for_ancestors`)
/// borrow in O(1) with zero cloning and scan only writes to the queried
/// allocation (`O(writes to same alloc)` instead of `O(N^2)`).
///
/// Never visible to other steps or published to the global
/// [`ValidatedIndexCache`] until actual device submission succeeds; if a step
/// fails to prepare/admit or is cancelled before submit, dropping this overlay
/// leaves zero global cache mutations and zero `ExecutionStatusRegistry` events.
#[derive(Default, Debug)]
pub(crate) struct StepProducerOverlay {
    written_by_alloc:
        HashMap<u64, Vec<(Option<super::step_graph::StepNodeId>, WrittenByteRange)>>,
    /// Currently-live planned producer certs indexed by `allocation_id`
    /// (invalidated whenever a later node in the same step writes an
    /// overlapping byte range on that allocation).
    planned_by_alloc:
        HashMap<u64, Vec<(Option<super::step_graph::StepNodeId>, PlannedProducerCert)>>,
}

/// Borrowed, zero-allocation ancestor-filtered view over a [`StepProducerOverlay`].
///
/// Queries touch only the target `geometry.allocation_id` bucket in O(1) and
/// filter entries against `ancestors` in `O(writes to same alloc)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepProducerOverlayView<'a> {
    overlay: &'a StepProducerOverlay,
    ancestors: Option<&'a HashSet<super::step_graph::StepNodeId>>,
}

#[cfg(test)]
static OVERLAY_ENTRY_PROBES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn overlay_entry_probes() -> u64 {
    OVERLAY_ENTRY_PROBES.load(std::sync::atomic::Ordering::Relaxed)
}

impl<'a> StepProducerOverlayView<'a> {
    #[inline]
    fn producer_visible(&self, producer: Option<super::step_graph::StepNodeId>) -> bool {
        match self.ancestors {
            Some(ancs) => producer.is_some_and(|id| ancs.contains(&id)),
            None => true,
        }
    }

    pub(crate) fn overlaps_written(&self, geometry: &ViewGeometryKey) -> bool {
        let Some(entries) = self.overlay.written_by_alloc.get(&geometry.allocation_id) else {
            return false;
        };
        let target = WrittenByteRange::from_geometry(geometry);
        for &(producer, w) in entries {
            #[cfg(test)]
            OVERLAY_ENTRY_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.producer_visible(producer) && w.overlaps(&target) {
                return true;
            }
        }
        false
    }

    pub(crate) fn satisfies(
        &self,
        geometry: &ViewGeometryKey,
        required: &ResolvedObligation,
    ) -> bool {
        let Some(entries) = self.overlay.planned_by_alloc.get(&geometry.allocation_id) else {
            return false;
        };
        for (producer, c) in entries {
            #[cfg(test)]
            OVERLAY_ENTRY_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !self.producer_visible(*producer) {
                continue;
            }
            if super::cert::proof_covers(&c.geometry, &c.obligation, geometry, required) {
                return true;
            }
        }
        false
    }
}

impl StepProducerOverlay {
    pub(crate) fn record_node_for(
        &mut self,
        producer: super::step_graph::StepNodeId,
        written: &[WrittenByteRange],
        certs: &[PlannedProducerCert],
    ) {
        if !written.is_empty() {
            // Any later write overlapping an earlier planned cert on the same
            // allocation supersedes it.
            for &w in written {
                if let Some(planned_bucket) = self.planned_by_alloc.get_mut(&w.allocation_id) {
                    planned_bucket.retain(|(_, c)| {
                        let cr = WrittenByteRange::from_geometry(&c.geometry);
                        !w.overlaps(&cr)
                    });
                    if planned_bucket.is_empty() {
                        self.planned_by_alloc.remove(&w.allocation_id);
                    }
                }
                self.written_by_alloc
                    .entry(w.allocation_id)
                    .or_default()
                    .push((Some(producer), w));
            }
        }
        for cert in certs {
            let cr = WrittenByteRange::from_geometry(&cert.geometry);
            let w_bucket = self.written_by_alloc.entry(cr.allocation_id).or_default();
            if !w_bucket
                .iter()
                .any(|(p, w)| *p == Some(producer) && *w == cr)
            {
                w_bucket.push((Some(producer), cr));
            }
            self.planned_by_alloc
                .entry(cr.allocation_id)
                .or_default()
                .push((Some(producer), cert.clone()));
        }
    }

    /// Return a borrowed, zero-allocation filtered view containing ONLY writes
    /// and planned certs whose producer is a strict DAG ancestor in `ancestors`,
    /// so incomparable DAG branches never see each other's planned certs.
    #[inline]
    pub(crate) fn for_ancestors<'a>(
        &'a self,
        ancestors: &'a HashSet<super::step_graph::StepNodeId>,
    ) -> StepProducerOverlayView<'a> {
        StepProducerOverlayView {
            overlay: self,
            ancestors: Some(ancestors),
        }
    }

    #[inline]
    pub(crate) fn as_view(&self) -> StepProducerOverlayView<'_> {
        StepProducerOverlayView {
            overlay: self,
            ancestors: None,
        }
    }

    pub(crate) fn final_written_allocs(&self) -> Vec<u64> {
        let mut allocs: Vec<u64> =
            Vec::with_capacity(self.written_by_alloc.len() + self.planned_by_alloc.len());
        allocs.extend(self.written_by_alloc.keys().copied());
        allocs.extend(self.planned_by_alloc.keys().copied());
        allocs.sort_unstable();
        allocs.dedup();
        allocs
    }

    pub(crate) fn final_planned_tuples(
        &self,
    ) -> Vec<(
        seismic_lang::ids::StableEntryId,
        super::cert::WriteCoverageProof,
        ViewGeometryKey,
        ResolvedObligation,
    )> {
        self.planned_by_alloc
            .values()
            .flat_map(|bucket| bucket.iter())
            .map(|(_, c)| {
                (
                    c.producer_entry,
                    c.coverage,
                    c.geometry.clone(),
                    c.obligation.clone(),
                )
            })
            .collect()
    }
}

/// Weak-referenced, already-resolved obligation check recorded once per kernel
/// launch and replayed directly against [`ValidatedIndexCache`] on warm step
/// replays without re-running symbolic expression evaluation or string-keyed
/// argument binding.
///
/// Holds ONLY [`std::sync::Weak`] tensor references so cached step snapshots
/// never retain dropped caller/scratch/output buffers.
pub(crate) enum WarmObligationCheck {
    IndexBounds {
        entry_name: String,
        param_name: String,
        tensor: std::sync::Weak<TensorInner>,
        resolved: ResolvedObligation,
        expected_present: Option<u64>,
        overwritten_in_step: bool,
    },
    RangeBounds {
        entry_name: String,
        param_name: String,
        tensor: std::sync::Weak<TensorInner>,
        resolved: ResolvedObligation,
        overwritten_in_step: bool,
    },
    SegmentDisjoint {
        entry_name: String,
        param_name: String,
        tensor: std::sync::Weak<TensorInner>,
        resolved: ResolvedObligation,
    },
    UniqueIndex {
        entry_name: String,
        param_name: String,
        tensor: std::sync::Weak<TensorInner>,
        resolved: ResolvedObligation,
    },
    IndexValueDisjoint {
        entry_name: String,
        lhs_name: String,
        rhs_name: String,
        lhs: std::sync::Weak<TensorInner>,
        rhs: std::sync::Weak<TensorInner>,
        resolved: ResolvedObligation,
    },
    SelectionCapacity {
        entry_name: String,
        block_rows_name: String,
        span_names: Vec<String>,
        span_tensors: Vec<std::sync::Weak<TensorInner>>,
        resolved: ResolvedObligation,
    },
    NicheEnumValid {
        entry_name: String,
        param_name: String,
        tensor: std::sync::Weak<TensorInner>,
        resolved: ResolvedObligation,
        overwritten_in_step: bool,
    },
    Weight {
        entry_name: String,
        allocation_id: u64,
        tensor: std::sync::Weak<TensorInner>,
        requirement: crate::storage::WeightRequirement,
    },
}

impl WarmObligationCheck {
    /// Returns `true` iff every tensor referenced by this check is still alive.
    #[inline]
    pub(crate) fn is_alive(&self) -> bool {
        match self {
            Self::IndexBounds { tensor, .. }
            | Self::RangeBounds { tensor, .. }
            | Self::SegmentDisjoint { tensor, .. }
            | Self::UniqueIndex { tensor, .. }
            | Self::NicheEnumValid { tensor, .. }
            | Self::Weight { tensor, .. } => tensor.strong_count() > 0,
            Self::IndexValueDisjoint { lhs, rhs, .. } => {
                lhs.strong_count() > 0 && rhs.strong_count() > 0
            }
            Self::SelectionCapacity { span_tensors, .. } => {
                span_tensors.iter().all(|w| w.strong_count() > 0)
            }
        }
    }

    /// Deduplication equality for collapsing identical obligation checks across
    /// kernels in one step (e.g. 128 identical `identity_rows` checks -> 1).
    pub(crate) fn same_check(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::IndexBounds {
                    tensor: a,
                    resolved: ra,
                    expected_present: ea,
                    overwritten_in_step: oa,
                    ..
                },
                Self::IndexBounds {
                    tensor: b,
                    resolved: rb,
                    expected_present: eb,
                    overwritten_in_step: ob,
                    ..
                },
            ) => a.ptr_eq(b) && ra == rb && ea == eb && oa == ob,
            (
                Self::RangeBounds {
                    tensor: a,
                    resolved: ra,
                    overwritten_in_step: oa,
                    ..
                },
                Self::RangeBounds {
                    tensor: b,
                    resolved: rb,
                    overwritten_in_step: ob,
                    ..
                },
            ) => a.ptr_eq(b) && ra == rb && oa == ob,
            (
                Self::SegmentDisjoint {
                    tensor: a,
                    resolved: ra,
                    ..
                },
                Self::SegmentDisjoint {
                    tensor: b,
                    resolved: rb,
                    ..
                },
            )
            | (
                Self::UniqueIndex {
                    tensor: a,
                    resolved: ra,
                    ..
                },
                Self::UniqueIndex {
                    tensor: b,
                    resolved: rb,
                    ..
                },
            ) => a.ptr_eq(b) && ra == rb,
            (
                Self::IndexValueDisjoint {
                    lhs: la,
                    rhs: ra,
                    resolved: resa,
                    ..
                },
                Self::IndexValueDisjoint {
                    lhs: lb,
                    rhs: rb,
                    resolved: resb,
                    ..
                },
            ) => la.ptr_eq(lb) && ra.ptr_eq(rb) && resa == resb,
            (
                Self::SelectionCapacity {
                    span_tensors: sa,
                    resolved: ra,
                    ..
                },
                Self::SelectionCapacity {
                    span_tensors: sb,
                    resolved: rb,
                    ..
                },
            ) => {
                ra == rb
                    && sa.len() == sb.len()
                    && sa.iter().zip(sb.iter()).all(|(a, b)| a.ptr_eq(b))
            }
            (
                Self::NicheEnumValid {
                    tensor: a,
                    resolved: ra,
                    overwritten_in_step: oa,
                    ..
                },
                Self::NicheEnumValid {
                    tensor: b,
                    resolved: rb,
                    overwritten_in_step: ob,
                    ..
                },
            ) => a.ptr_eq(b) && ra == rb && oa == ob,
            (
                Self::Weight {
                    tensor: a,
                    requirement: ra,
                    ..
                },
                Self::Weight {
                    tensor: b,
                    requirement: rb,
                    ..
                },
            ) => a.ptr_eq(b) && ra == rb,
            _ => false,
        }
    }

    /// Sort key placing weight checks last in canonical ascending `allocation_id`
    /// order so lock/pin ordering matches `validate_manifest_obligations_inner`.
    pub(crate) fn weight_sort_key(&self) -> (u8, u64) {
        match self {
            Self::Weight { allocation_id, .. } => (1, *allocation_id),
            _ => (0, 0),
        }
    }

    /// Discharge this recorded obligation against the live `ValidatedIndexCache`
    /// at current buffer write generations.
    ///
    /// Returns `Ok(false)` if any weak tensor reference was dropped (signaling
    /// the caller to retire the snapshot and fall back cleanly).
    pub(crate) fn discharge(
        &self,
        cache: &ValidatedIndexCache,
        hazard_pins: &mut Vec<ExecutionHazardPin>,
        weight_proofs: &mut Vec<crate::storage::WeightProof>,
    ) -> Result<bool, DispatchError> {
        match self {
            Self::IndexBounds {
                entry_name,
                param_name,
                tensor,
                resolved,
                expected_present,
                overwritten_in_step,
            } => {
                let Some(tensor) = tensor.upgrade() else {
                    return Ok(false);
                };
                let geom = tensor_geometry(&tensor);
                let snapshot = InputGenSnapshot {
                    write_gen: cache.current_write_gen(geom.allocation_id),
                    geometry: geom,
                };
                let guard = if !*overwritten_in_step {
                    if let Some((_, guard)) = cache
                        .pin_and_lookup_resolved(&snapshot, resolved, |completion| {
                            cache.status_registry().is_dependency_healthy(completion)
                        })
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?
                    {
                        guard
                    } else {
                        let indices =
                            decode_index_u64s(cache, &tensor, &snapshot, entry_name, param_name)?;
                        let (_, guard, _) = cache
                            .validate_or_lookup_host(
                                &[snapshot],
                                resolved.clone(),
                                HostObligationData::Indices(&indices),
                            )
                            .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                        guard
                    }
                } else {
                    let indices =
                        decode_index_u64s(cache, &tensor, &snapshot, entry_name, param_name)?;
                    let (_, guard, _) = cache
                        .validate_or_lookup_host(
                            &[snapshot],
                            resolved.clone(),
                            HostObligationData::Indices(&indices),
                        )
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    guard
                };
                if let Some(n) = expected_present {
                    if *overwritten_in_step || present_indices(cache, &tensor) != Some(*n) {
                        return Err(DispatchError::SymEval(format!(
                            "{entry_name}.{param_name} requires {n} present indices"
                        )));
                    }
                }
                hazard_pins.push(guard.handoff_to_execution_hazard());
                Ok(true)
            }
            Self::RangeBounds {
                entry_name,
                param_name,
                tensor,
                resolved,
                overwritten_in_step,
            } => {
                let Some(tensor) = tensor.upgrade() else {
                    return Ok(false);
                };
                let geom = tensor_geometry(&tensor);
                let snapshot = InputGenSnapshot {
                    write_gen: cache.current_write_gen(geom.allocation_id),
                    geometry: geom,
                };
                let guard = if !*overwritten_in_step {
                    if let Some((_, guard)) = cache
                        .pin_and_lookup_resolved(&snapshot, resolved, |completion| {
                            cache.status_registry().is_dependency_healthy(completion)
                        })
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?
                    {
                        guard
                    } else {
                        let ranges =
                            decode_range_pairs(cache, &tensor, &snapshot, entry_name, param_name)?;
                        let (_, guard, _) = cache
                            .validate_or_lookup_host(
                                &[snapshot],
                                resolved.clone(),
                                HostObligationData::Ranges(&ranges),
                            )
                            .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                        guard
                    }
                } else {
                    let ranges =
                        decode_range_pairs(cache, &tensor, &snapshot, entry_name, param_name)?;
                    let (_, guard, _) = cache
                        .validate_or_lookup_host(
                            &[snapshot],
                            resolved.clone(),
                            HostObligationData::Ranges(&ranges),
                        )
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    guard
                };
                hazard_pins.push(guard.handoff_to_execution_hazard());
                Ok(true)
            }
            Self::SegmentDisjoint {
                entry_name,
                param_name,
                tensor,
                resolved,
            } => {
                let Some(tensor) = tensor.upgrade() else {
                    return Ok(false);
                };
                let geom = tensor_geometry(&tensor);
                let snapshot = InputGenSnapshot {
                    write_gen: cache.current_write_gen(geom.allocation_id),
                    geometry: geom,
                };
                let key = ObligationKey::from_resolved(resolved);
                let guard = if let Some((_, guard)) = cache
                    .pin_and_lookup(std::slice::from_ref(&snapshot), key, |completion| {
                        matches!(
                            cache.status_registry().status(completion),
                            Some(ProducerEventStatus::Completed)
                        )
                    })
                    .map_err(|e| map_cert_err(entry_name, param_name, e))?
                {
                    guard
                } else {
                    let ranges =
                        decode_range_pairs(cache, &tensor, &snapshot, entry_name, param_name)?;
                    let (_, guard, _) = cache
                        .validate_or_lookup_host(
                            &[snapshot],
                            resolved.clone(),
                            HostObligationData::Ranges(&ranges),
                        )
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    guard
                };
                hazard_pins.push(guard.handoff_to_execution_hazard());
                Ok(true)
            }
            Self::UniqueIndex {
                entry_name,
                param_name,
                tensor,
                resolved,
            } => {
                let Some(tensor) = tensor.upgrade() else {
                    return Ok(false);
                };
                let geom = tensor_geometry(&tensor);
                let snapshot = InputGenSnapshot {
                    write_gen: cache.current_write_gen(geom.allocation_id),
                    geometry: geom,
                };
                let key = ObligationKey::from_resolved(resolved);
                let guard = if let Some((_, guard)) = cache
                    .pin_and_lookup(std::slice::from_ref(&snapshot), key, |completion| {
                        matches!(
                            cache.status_registry().status(completion),
                            Some(ProducerEventStatus::Completed)
                        )
                    })
                    .map_err(|e| map_cert_err(entry_name, param_name, e))?
                {
                    guard
                } else {
                    let indices =
                        decode_index_u64s(cache, &tensor, &snapshot, entry_name, param_name)?;
                    let (_, guard, _) = cache
                        .validate_or_lookup_host(
                            &[snapshot],
                            resolved.clone(),
                            HostObligationData::Indices(&indices),
                        )
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    guard
                };
                hazard_pins.push(guard.handoff_to_execution_hazard());
                Ok(true)
            }
            Self::IndexValueDisjoint {
                entry_name,
                lhs_name,
                rhs_name,
                lhs,
                rhs,
                resolved,
            } => {
                let (Some(lhs), Some(rhs)) = (lhs.upgrade(), rhs.upgrade()) else {
                    return Ok(false);
                };
                let pair_name = format!("{lhs_name},{rhs_name}");
                let lhs_geom = tensor_geometry(&lhs);
                let rhs_geom = tensor_geometry(&rhs);
                let snapshots = [
                    InputGenSnapshot {
                        write_gen: cache.current_write_gen(lhs_geom.allocation_id),
                        geometry: lhs_geom,
                    },
                    InputGenSnapshot {
                        write_gen: cache.current_write_gen(rhs_geom.allocation_id),
                        geometry: rhs_geom,
                    },
                ];
                let key = ObligationKey::from_resolved(resolved);
                let guard = if let Some((_, guard)) = cache
                    .pin_and_lookup(&snapshots, key, |completion| {
                        matches!(
                            cache.status_registry().status(completion),
                            Some(ProducerEventStatus::Completed)
                        )
                    })
                    .map_err(|e| map_cert_err(entry_name, &pair_name, e))?
                {
                    guard
                } else {
                    let lhs_vals =
                        decode_index_u64s(cache, &lhs, &snapshots[0], entry_name, lhs_name)?;
                    let rhs_vals =
                        decode_index_u64s(cache, &rhs, &snapshots[1], entry_name, rhs_name)?;
                    let (_, guard, _) = cache
                        .validate_or_lookup_host(
                            &snapshots,
                            resolved.clone(),
                            HostObligationData::IndexPair {
                                lhs: &lhs_vals,
                                rhs: &rhs_vals,
                            },
                        )
                        .map_err(|e| map_cert_err(entry_name, &pair_name, e))?;
                    guard
                };
                hazard_pins.push(guard.handoff_to_execution_hazard());
                Ok(true)
            }
            Self::SelectionCapacity {
                entry_name,
                block_rows_name,
                span_names,
                span_tensors,
                resolved,
            } => {
                let mut strong_tensors = Vec::with_capacity(span_tensors.len());
                let mut snapshots = Vec::with_capacity(span_tensors.len());
                for w in span_tensors {
                    let Some(t) = w.upgrade() else {
                        return Ok(false);
                    };
                    let geom = tensor_geometry(&t);
                    snapshots.push(InputGenSnapshot {
                        write_gen: cache.current_write_gen(geom.allocation_id),
                        geometry: geom,
                    });
                    strong_tensors.push(t);
                }
                let key = ObligationKey::from_resolved(resolved);
                let guard = if let Some((_, guard)) = cache
                    .pin_and_lookup(&snapshots, key, |completion| {
                        matches!(
                            cache.status_registry().status(completion),
                            Some(ProducerEventStatus::Completed)
                        )
                    })
                    .map_err(|e| map_cert_err(entry_name, block_rows_name, e))?
                {
                    guard
                } else {
                    let mut span_data = Vec::with_capacity(strong_tensors.len());
                    for ((tensor, snap), name) in strong_tensors
                        .iter()
                        .zip(snapshots.iter())
                        .zip(span_names.iter())
                    {
                        span_data.push(decode_range_pairs(cache, tensor, snap, entry_name, name)?);
                    }
                    let row_count = span_data.iter().map(Vec::len).max().unwrap_or(0);
                    let mut row_totals = vec![0u64; row_count];
                    for spans in &span_data {
                        for (row, &(start, end)) in spans.iter().enumerate() {
                            row_totals[row] =
                                row_totals[row].saturating_add(end.saturating_sub(start));
                        }
                    }
                    let (_, guard, _) = cache
                        .validate_or_lookup_host(
                            &snapshots,
                            resolved.clone(),
                            HostObligationData::SelectionRowTotals(&row_totals),
                        )
                        .map_err(|e| map_cert_err(entry_name, block_rows_name, e))?;
                    guard
                };
                hazard_pins.push(guard.handoff_to_execution_hazard());
                Ok(true)
            }
            Self::NicheEnumValid {
                entry_name,
                param_name,
                tensor,
                resolved,
                overwritten_in_step,
            } => {
                let Some(tensor) = tensor.upgrade() else {
                    return Ok(false);
                };
                let geom = tensor_geometry(&tensor);
                let snapshot = InputGenSnapshot {
                    write_gen: cache.current_write_gen(geom.allocation_id),
                    geometry: geom,
                };
                let guard = if !*overwritten_in_step {
                    if let Some((_, guard)) = cache
                        .pin_and_lookup_resolved(&snapshot, resolved, |completion| {
                            cache.status_registry().is_dependency_healthy(completion)
                        })
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?
                    {
                        guard
                    } else {
                        let indices = decode_niche_enum_u64s(cache, &tensor, &snapshot)?;
                        let (_, guard, _) = cache
                            .validate_or_lookup_host(
                                &[snapshot],
                                resolved.clone(),
                                HostObligationData::Indices(&indices),
                            )
                            .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                        guard
                    }
                } else {
                    let indices = decode_niche_enum_u64s(cache, &tensor, &snapshot)?;
                    let (_, guard, _) = cache
                        .validate_or_lookup_host(
                            &[snapshot],
                            resolved.clone(),
                            HostObligationData::Indices(&indices),
                        )
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    guard
                };
                hazard_pins.push(guard.handoff_to_execution_hazard());
                Ok(true)
            }
            Self::Weight {
                entry_name,
                allocation_id,
                tensor,
                requirement,
            } => {
                let Some(tensor) = tensor.upgrade() else {
                    return Ok(false);
                };
                let pin_guard = cache
                    .pin_allocation(*allocation_id)
                    .map_err(DispatchError::Cert)?;
                let proof = tensor.verify_weight(*requirement).map_err(|err| {
                    DispatchError::Execution(ExecutionError::SubmissionFailed(format!(
                        "warm replay obligation {requirement:?} failed for `{entry_name}`: {err}"
                    )))
                })?;
                hazard_pins.push(pin_guard.handoff_to_execution_hazard());
                weight_proofs.push(proof);
                Ok(true)
            }
        }
    }
}

/// Host-prepared launch descriptors, buffer bindings, 64-bit parameter words,
/// and discharged [`ExecutionHazardPin`]s for one [`FormedCompiledKernel`] invocation.
///
/// Produced by [`prepare_launch`] and consumed by [`encode_into_step_batch`]
/// or CUDA Graph capture/rebind without re-validating obligations or reallocating
/// device scratch.
pub struct PreparedLaunch<'a> {
    #[cfg(not(target_os = "macos"))]
    pub(super) vulkan_rings: VulkanRings,
    pub(super) selection: KernelPin<'a>,
    pub(super) launches: Vec<PreparedKernelLaunch>,
    pub(crate) buffer_bindings: Vec<(Arc<Allocation>, u64)>,
    /// Deduplicated caller `TensorInner` owners (retaining `SlabHold` /
    /// `SlabView` / `Records` / `host_mirror` in addition to `Allocation`) so
    /// pooled/sliced backings cannot be reissued before async completion finishes.
    pub(crate) retained_tensors: Vec<Arc<TensorInner>>,
    pub(super) words: Vec<u64>,
    pub(super) hazard_pins: Vec<ExecutionHazardPin>,
    pub(crate) temp_scratch_allocs: Vec<Arc<Allocation>>,
    /// Total 256-byte-padded internal scratch bytes (workspace + dedicated
    /// scratch buffers) required by this launch (`0` when scratch-free).
    pub(crate) scratch_padded_bytes: u64,
    /// `(buffer_ordinal, relative_byte_offset)` for each internal scratch
    /// binding inside `buffer_bindings`, enabling O(1) in-place rebinding onto
    /// a `CompiledDagPlacement` offset on cold or dynamic-resize steps.
    pub(crate) scratch_slots: Vec<(usize, u64)>,
    /// Mutable output byte ranges written by this launch (published to the
    /// global [`ValidatedIndexCache`] only on actual step submission).
    pub(crate) written_ranges: Vec<WrittenByteRange>,
    /// Typechecked GPU-producer certificate facts for mutable refined outputs
    /// (published to the global [`ValidatedIndexCache`] only on actual step
    /// submission).
    pub(crate) planned_producer_certs: Vec<PlannedProducerCert>,
    /// Verified weight proof tokens for mutable weight views,
    /// re-checked via `assert_pinned` immediately before device issue.
    pub(crate) weight_proofs: Vec<crate::storage::WeightProof>,
    /// Distinct mutable output allocations written by this launch (used to
    /// bump `Allocation::write_generation` on submission so cached F16 weight
    /// proofs re-verify after GPU writes).
    pub(crate) written_allocations: Vec<Arc<Allocation>>,
    /// Weak-referenced resolved obligations for warm step replay (`None` if
    /// any obligation consumed an explicit caller `BufferCert`).
    pub(crate) warm_obligations: Option<Vec<WarmObligationCheck>>,
}

impl PreparedLaunch<'_> {
    /// The exact executable whose ABI and obligations were bound.
    pub fn formed(&self) -> &FormedCompiledKernel {
        self.selection.formed()
    }

    pub fn launches(&self) -> &[PreparedKernelLaunch] {
        &self.launches
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Rebind all internal scratch buffer ordinals in-place to
    /// `(backing, base_offset + relative_offset)`.
    pub(crate) fn rebind_scratch(&mut self, backing: &Arc<Allocation>, base_offset: u64) {
        for &(ord, rel_off) in &self.scratch_slots {
            self.buffer_bindings[ord] = (Arc::clone(backing), base_offset.saturating_add(rel_off));
        }
    }
}

/// Pure requirements-pass output of [`prepare_launch_unbound`]:
/// every scalar/tensor argument bound, every bind obligation discharged into
/// `hazard_pins`, every grid/word resolved, and every internal scratch ordinal
/// and 256-byte-padded size evaluated — with **ZERO** device scratch allocation.
///
/// Consumed by [`Self::bind_scratch`] after `PhysicalDagWorkspacePlan`
/// placement and residual ledger admission so cold or growing shapes never
/// allocate temporary scratch buffers before final placement (preventing dual-peak OOM).
pub(crate) struct UnboundPreparedLaunch<'a> {
    #[cfg(not(target_os = "macos"))]
    pub(super) vulkan_rings: VulkanRings,
    selection: KernelPin<'a>,
    pub launches: Vec<PreparedKernelLaunch>,
    buffer_bindings: Vec<Option<(Arc<Allocation>, u64)>>,
    pub(crate) retained_tensors: Vec<Arc<TensorInner>>,
    pub(super) words: Vec<u64>,
    pub(super) hazard_pins: Vec<ExecutionHazardPin>,
    /// Total 256-byte-padded internal scratch bytes (workspace + dedicated
    /// scratch buffers) required by this launch (`0` when scratch-free).
    pub scratch_padded_bytes: u64,
    /// `(buffer_ordinal, relative_byte_offset)` for each internal scratch
    /// binding inside `buffer_bindings`.
    pub scratch_slots: Vec<(usize, u64)>,
    pub written_ranges: Vec<WrittenByteRange>,
    pub planned_producer_certs: Vec<PlannedProducerCert>,
    pub(crate) weight_proofs: Vec<crate::storage::WeightProof>,
    pub(crate) written_allocations: Vec<Arc<Allocation>>,
    pub(crate) warm_obligations: Option<Vec<WarmObligationCheck>>,
}

impl<'a> UnboundPreparedLaunch<'a> {
    pub(super) fn formed(&self) -> &FormedCompiledKernel {
        self.selection.formed()
    }

    /// Bind all internal scratch buffer ordinals ONCE onto `(backing, base_offset)`
    /// (with zero device allocations) and produce a ready-to-encode [`PreparedLaunch`].
    pub(crate) fn bind_scratch(
        mut self,
        backing: Option<(&Arc<Allocation>, u64)>,
        temp_scratch_allocs: Vec<Arc<Allocation>>,
    ) -> Result<PreparedLaunch<'a>, DispatchError> {
        if !self.scratch_slots.is_empty() {
            let (alloc, base_offset) = backing.ok_or_else(|| {
                DispatchError::SymEval(format!(
                    "internal scratch binding missing backing for {} bytes",
                    self.scratch_padded_bytes
                ))
            })?;
            for &(ord, rel_off) in &self.scratch_slots {
                self.buffer_bindings[ord] =
                    Some((Arc::clone(alloc), base_offset.saturating_add(rel_off)));
            }
        }
        let mut resolved = Vec::with_capacity(self.buffer_bindings.len());
        for (ord, slot) in self.buffer_bindings.into_iter().enumerate() {
            let binding = slot.ok_or_else(|| {
                DispatchError::SymEval(format!(
                    "unbound buffer ordinal {ord} in DirectLaunchAbi"
                ))
            })?;
            resolved.push(binding);
        }
        Ok(PreparedLaunch {
            #[cfg(not(target_os = "macos"))]
            vulkan_rings: self.vulkan_rings,
            selection: self.selection,
            launches: self.launches,
            buffer_bindings: resolved,
            retained_tensors: self.retained_tensors,
            words: self.words,
            hazard_pins: self.hazard_pins,
            temp_scratch_allocs,
            scratch_padded_bytes: self.scratch_padded_bytes,
            scratch_slots: self.scratch_slots,
            written_ranges: self.written_ranges,
            planned_producer_certs: self.planned_producer_certs,
            weight_proofs: self.weight_proofs,
            written_allocations: self.written_allocations,
            warm_obligations: self.warm_obligations,
        })
    }
}

/// ABI ordinal and logical command shape. Allocation padding and adjacent
/// tensor views never supply additional dispatch dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum IndirectCommand {
    Count(usize),
    Xyz(usize),
}

impl IndirectCommand {
    pub(super) fn bind(ordinal: usize, tensor: &TensorInner) -> Option<Self> {
        if tensor.is_slab_view()
            || tensor.representation() != seismic_lang::registry::representation("u32").expect("builtin u32")
        {
            return None;
        }
        match tensor.extents() {
            [] | [1] => Some(Self::Count(ordinal)),
            [3] if tensor.strides() == [1] => Some(Self::Xyz(ordinal)),
            _ => None,
        }
    }

    pub(super) fn ordinal(self) -> usize {
        match self {
            Self::Count(ord) | Self::Xyz(ord) => ord,
        }
    }

    pub(super) fn bytes(self) -> u64 {
        match self {
            Self::Count(_) => 4,
            Self::Xyz(_) => 12,
        }
    }
}

/// Resolved dispatch grid for one launch: either host-evaluated direct 3D
/// workgroup counts or a device-written indirect command buffer ordinal plus
/// its static upper-bound envelope `max_grid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedGrid {
    Direct([u64; 3]),
    Indirect {
        command: IndirectCommand,
        max_grid: [u64; 3],
    },
}

impl ResolvedGrid {
    fn checked_dimensions(
        self,
        entry_name: &str,
        idx: usize,
        max_grid_dim: [u32; 3],
    ) -> Result<[u64; 3], DispatchError> {
        let grid = match self {
            ResolvedGrid::Direct(g) => g,
            ResolvedGrid::Indirect { max_grid, .. } => max_grid,
        };
        for axis in 0..3 {
            if grid[axis] > u64::from(max_grid_dim[axis]) {
                return Err(DispatchError::SymEval(format!(
                    "{entry_name}: launch[{idx}] grid[{axis}]={} violates max_grid_dim {}",
                    grid[axis], max_grid_dim[axis]
                )));
            }
        }
        Ok(grid)
    }
}

fn resolve_launch_grid(
    launch: &DispatchLaunch,
    vals: &HashMap<ValId, i64>,
    extents: &HashMap<(TensorId, usize), i64>,
    tensors: &[Option<&Arc<TensorInner>>],
    scratch: &[DedicatedScratchBuffer],
) -> Result<ResolvedGrid, DispatchError> {
    match &launch.grid {
        DispatchGrid::Direct([gx, gy, gz]) => {
            let x = eval_sym_expr(gx, vals, extents)?;
            let y = eval_sym_expr(gy, vals, extents)?;
            let z = eval_sym_expr(gz, vals, extents)?;
            if x < 0 || y < 0 || z < 0 {
                return Err(DispatchError::SymEval(format!(
                    "negative dispatch grid [{x}, {y}, {z}]"
                )));
            }
            Ok(ResolvedGrid::Direct([x as u64, y as u64, z as u64]))
        }
        DispatchGrid::Indirect {
            command_tensor,
            max_grid: [mx, my, mz],
            ..
        } => {
            let ord = launch.indirect_command_ordinal.ok_or_else(|| {
                DispatchError::InvalidIndirectGrid(format!(
                    "indirect command tensor {command_tensor:?} has no ABI buffer ordinal"
                ))
            })?;
            let command = match tensors.get(ord) {
                Some(Some(tensor)) => IndirectCommand::bind(ord, tensor),
                Some(None) => {
                    let ded = scratch.iter().find(|d| d.buffer_ordinal == ord
                        && d.tensor_id == *command_tensor && d.is_indirect_command);
                    match ded.map(|d| eval_sym_expr(&d.byte_size, vals, extents)).transpose()? {
                        Some(4) => Some(IndirectCommand::Count(ord)),
                        Some(12) => Some(IndirectCommand::Xyz(ord)),
                        _ => None,
                    }
                }
                None => None,
            }.ok_or_else(|| DispatchError::InvalidIndirectGrid(format!(
                "command {command_tensor:?} at ordinal {ord} must bind one or three u32 words"
            )))?;
            let x = eval_sym_expr(mx, vals, extents)?;
            let y = eval_sym_expr(my, vals, extents)?;
            let z = eval_sym_expr(mz, vals, extents)?;
            if x < 0 || y < 0 || z < 0 {
                return Err(DispatchError::InvalidIndirectGrid(format!(
                    "negative indirect max_grid [{x}, {y}, {z}]"
                )));
            }
            Ok(ResolvedGrid::Indirect {
                command,
                max_grid: [x as u64, y as u64, z as u64],
            })
        }
    }
}

/// Read an indirect dispatch `[gx, gy, gz]` (or 1D `used[0]`) CTA count from a
/// CPU-accessible buffer allocation at `byte_offset`.
fn read_cpu_indirect_grid(
    command: IndirectCommand,
    device: &DeviceInner,
    alloc: &Arc<Allocation>,
    byte_offset: u64,
    max_grid: [u64; 3],
) -> Result<[u32; 3], DispatchError> {
    let total_bytes = alloc.bytes();
    let avail = total_bytes.saturating_sub(byte_offset);
    if avail < command.bytes() {
        return Err(DispatchError::InvalidIndirectGrid(format!(
            "indirect command buffer too small: {avail} bytes available at offset {byte_offset}"
        )));
    }
    let addr = device.kind.allocation_address(alloc, byte_offset);
    if addr == 0 {
        return Err(DispatchError::InvalidIndirectGrid(
            "indirect command buffer has null CPU address".to_owned(),
        ));
    }
    let ptr = addr as *const u32;
    // SAFETY: CPU allocations are host-mapped for `alloc.byte_len()` bytes and
    // prior CPU launches execute synchronously before reading the indirect grid.
    let (gx, gy, gz) = unsafe {
        if matches!(command, IndirectCommand::Xyz(_)) {
            (
                std::ptr::read_unaligned(ptr),
                std::ptr::read_unaligned(ptr.add(1)),
                std::ptr::read_unaligned(ptr.add(2)),
            )
        } else {
            (std::ptr::read_unaligned(ptr), 1u32, 1u32)
        }
    };
    let dims = [gx, gy, gz];
    for (axis, (&dim, &limit)) in dims.iter().zip(max_grid.iter()).enumerate() {
        if limit > 0 && u64::from(dim) > limit {
            return Err(DispatchError::InvalidIndirectGrid(format!(
                "indirect CPU grid axis {axis} ({dim}) exceeds max_grid[{axis}] ({limit})"
            )));
        }
    }
    Ok(dims)
}

/// A binding inspection can measure storage and validate the launch ABI,
/// but has no driver handle and cannot create a submission.
fn require_executable(
    device: &DeviceInner,
    formed: &FormedCompiledKernel,
) -> Result<(), DispatchError> {
    if formed.step_only {
        return Err(DispatchError::NotFormed);
    }
    require_opening(device, formed)
}

pub(super) fn require_opening(
    device: &DeviceInner,
    formed: &FormedCompiledKernel,
) -> Result<(), DispatchError> {
    // Two opens of the same physical device may have different services,
    // queues, allocation scopes and certification state.
    let same_opening = match (formed.route(), &device.kind) {
        (FormedCompiledRoute::Inspection, _) => return Err(DispatchError::NotFormed),
        (FormedCompiledRoute::Cpu { opened, .. }, OpenedKind::Cpu(actual)) => Arc::ptr_eq(opened, actual),
        (FormedCompiledRoute::Cuda { opened, .. }, OpenedKind::Cuda(actual)) => Arc::ptr_eq(opened, actual),
        #[cfg(target_os = "macos")]
        (FormedCompiledRoute::Metal { opened, .. }, OpenedKind::Metal(actual)) => Arc::ptr_eq(opened, actual),
        #[cfg(not(target_os = "macos"))]
        (FormedCompiledRoute::Vulkan { opened, .. }, OpenedKind::Vulkan(actual)) => Arc::ptr_eq(opened, actual),
        _ => false,
    };
    if !same_opening {
        return Err(DispatchError::DeviceMismatch { param: "formed kernel".into() });
    }
    Ok(())
}

/// Prepare a formed Seismic kernel invocation on `device`:
/// 1. Binds scalar and tensor arguments and verifies device/rank/dimension consistency.
/// 2. Discharges all post-monomorphization [`BindObligation`]s via
///    `formed.prepared().index_cache()` into [`ExecutionHazardPin`]s.
/// 3. Packs the compiled `DirectLaunchAbi` 64-bit parameter word table.
/// 4. Suballocates any required scratch workspace or dedicated scratch buffers
///    from `scratch_arena` (zero per-launch device allocation in steady state),
///    falling back to temporary device scratch only when `scratch_arena` is `None`.
/// 5. Resolves every scheduled launch's grid/block/smem descriptor.
pub fn prepare_launch<'a>(
    device: &Arc<DeviceInner>,
    formed: &'a FormedCompiledKernel,
    args: &DispatchArgs<'_>,
    scratch_arena: Option<&mut StepScratchArena>,
) -> Result<PreparedLaunch<'a>, DispatchError> {
    require_executable(device, formed)?;
    let unbound = prepare_launch_unbound(device, formed, args, None)?;
    bind_launch_scratch(device, unbound, scratch_arena, None)
}

fn bind_launch_scratch<'a>(
    device: &Arc<DeviceInner>,
    unbound: UnboundPreparedLaunch<'a>,
    scratch_arena: Option<&mut StepScratchArena>,
    charges: Option<&crate::memory::Charges>,
) -> Result<PreparedLaunch<'a>, DispatchError> {
    if unbound.scratch_padded_bytes == 0 {
        return unbound.bind_scratch(None, Vec::new());
    }
    if let Some(arena) = scratch_arena {
        let (alloc, base_off) = arena.suballocate(device, unbound.scratch_padded_bytes, 256)?;
        unbound.bind_scratch(Some((&alloc, base_off)), Vec::new())
    } else {
        let tally;
        let charges = match charges {
            Some(charges) => charges,
            None => {
                tally = crate::memory::Charges::tally(device);
                &tally
            }
        };
        let alloc = allocate_device_scratch_buffer(device, charges, unbound.scratch_padded_bytes)?;
        let binding_alloc = Arc::clone(&alloc);
        unbound.bind_scratch(Some((&binding_alloc, 0)), vec![alloc])
    }
}

struct BoundLaunchEnv<'a> {
    val_env: HashMap<ValId, i64>,
    raw_param_words: HashMap<ValId, u64>,
    scalar_u64_by_name: HashMap<&'a str, u64>,
    bound_tensors: Vec<Option<&'a Arc<TensorInner>>>,
    tensor_by_name: HashMap<&'a str, (&'a Arc<TensorInner>, Option<&'a BufferCert>)>,
    tensor_extents_env: HashMap<(TensorId, usize), i64>,
    manifest_hazard_pins: Vec<ExecutionHazardPin>,
    manifest_weight_proofs: Vec<crate::storage::WeightProof>,
    manifest_verified_f16_ordinals: HashSet<usize>,
    manifest_warm_obligations: Vec<WarmObligationCheck>,
}

/// Bound runtime tensors indexed by `TensorId`, `StorageId`, ABI buffer
/// ordinal, and per-tensor plane list for unified manifest bind validation.
pub struct BoundManifestTensors<'a> {
    pub by_tensor_id: HashMap<TensorId, &'a Arc<TensorInner>>,
    pub by_storage_id: HashMap<seismic_loop_ir::StorageId, Vec<&'a Arc<TensorInner>>>,
    pub planes_by_tensor_id: HashMap<TensorId, Vec<&'a Arc<TensorInner>>>,
    pub ordinal_by_tensor_id: HashMap<TensorId, usize>,
}

/// Bound runtime symbolic values and tensor extents for unified
/// manifest bind validation.
pub struct BoundManifestScalars<'a> {
    pub val_env: &'a HashMap<ValId, i64>,
    pub tensor_extents_env: &'a HashMap<(TensorId, usize), i64>,
}

fn tensor_unit_width_bytes(tensor: &TensorInner) -> Option<u64> {
    if let Some((_, width)) =
        seismic_lang::registry::storage_units(tensor.representation(), tensor.extents())
    {
        return Some(width);
    }
    match representation_info(tensor.representation()).kind {
        seismic_lang::registry::RepresentationKind::Dense(dt) => Some(u64::from(dt.bytes())),
        _ => None,
    }
}

fn is_tensor_mutated_in_args(tensor: &TensorInner, args: &DispatchArgs<'_>) -> bool {
    tensor.bound_allocations().any(|a| {
        args.params.iter().any(|(_, val)| match val {
            BoundArg::Tensor {
                tensor: other,
                mutable: true,
                ..
            } => other
                .bound_allocations()
                .any(|oa| a.shares_access_with(&oa)),
            BoundArg::MultiPlaneTensor {
                planes,
                mutable: true,
            } => planes
                .iter()
                .any(|other| other.bound_allocations().any(|oa| a.shares_access_with(&oa))),
            _ => false,
        }) || args.outputs.iter().any(|(_, other)| {
            other
                .bound_allocations()
                .any(|oa| a.shares_access_with(&oa))
        })
    })
}

/// Unified fail-closed bind validator enforcing EVERY [`ProofObligation`]
/// (`ExtentAtMost`, `DimEqual`, `AlignedOrigin`, `AlignedStride`,
/// `DecodedWeightFitsF16`, `NoAlias`) and [`BindRequirement`] (
/// `AlignedStride`, `DecodedWeightFitsF16`, `ContiguousLayout`,
/// `AlignedPageBytes`, `RingSlotLayout`, etc.) identically on cold compile,
/// cache hit, and graph replay paths.
pub fn validate_manifest_obligations(
    manifest: &ExecutableManifest,
    bound_tensors: &BoundManifestTensors<'_>,
    bound_scalars: &BoundManifestScalars<'_>,
    cache: &ValidatedIndexCache,
) -> Result<(), DispatchError> {
    validate_manifest_obligations_with_scratch(
        manifest,
        bound_tensors,
        bound_scalars,
        &[],
        cache,
    )
}

/// Variant of [`validate_manifest_obligations`] that also supplies sealed
/// exclusively-internal [`DispatchScratchTensorLayout`] descriptors so
/// `AlignedOrigin`, `AlignedStride`, and `NoAlias` are validated through ONE
/// single owner for both external/aux tensors and internal scratch tensors.
pub fn validate_manifest_obligations_with_scratch(
    manifest: &ExecutableManifest,
    bound_tensors: &BoundManifestTensors<'_>,
    bound_scalars: &BoundManifestScalars<'_>,
    scratch_tensor_layouts: &[DispatchScratchTensorLayout],
    cache: &ValidatedIndexCache,
) -> Result<(), DispatchError> {
    validate_manifest_obligations_inner(
        "<manifest>",
        manifest,
        bound_tensors,
        bound_scalars,
        scratch_tensor_layouts,
        cache,
        None,
        None,
        None,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_manifest_obligations_inner(
    entry_name: &str,
    manifest: &ExecutableManifest,
    bound_tensors: &BoundManifestTensors<'_>,
    bound_scalars: &BoundManifestScalars<'_>,
    scratch_tensor_layouts: &[DispatchScratchTensorLayout],
    cache: &ValidatedIndexCache,
    args: Option<&DispatchArgs<'_>>,
    producer_overlay: Option<StepProducerOverlayView<'_>>,
    mut pins_out: Option<&mut Vec<ExecutionHazardPin>>,
    mut weight_proofs_out: Option<&mut Vec<crate::storage::WeightProof>>,
    mut verified_f16_ordinals_out: Option<&mut HashSet<usize>>,
    mut warm_obligations_out: Option<&mut Vec<WarmObligationCheck>>,
) -> Result<(), DispatchError> {
    use seismic_operand::BindRequirement;
    use crate::storage::WeightRequirement;
    use seismic_schedule::planning::region_compose::ProofObligation;

    // Collect weight obligations separately so we acquire pins
    // in canonical ascending `allocation_id` order (preserving lock/pin order).
    let mut deferred_weights: Vec<(&str, TensorId, WeightRequirement)> = Vec::new();

    // 1. Enforce every `ProofObligation`.
    for ob in &manifest.proof_obligations {
        match ob {
            ProofObligation::ExtentAtMost {
                origin,
                expr,
                max_cap,
            } => {
                let actual =
                    eval_sym_expr(expr, bound_scalars.val_env, bound_scalars.tensor_extents_env)?;
                if actual < 0 || (actual as u64) > *max_cap {
                    return Err(DispatchError::SymEval(format!(
                        "manifest proof obligation ExtentAtMost violated for `{entry_name}` at `{origin}`: runtime extent {actual} exceeds compiled cap {max_cap}"
                    )));
                }
            }
            ProofObligation::DimEqual { origin, lhs, rhs } => {
                let lhs_val =
                    eval_sym_expr(lhs, bound_scalars.val_env, bound_scalars.tensor_extents_env)?;
                let rhs_val =
                    eval_sym_expr(rhs, bound_scalars.val_env, bound_scalars.tensor_extents_env)?;
                if lhs_val != rhs_val {
                    return Err(DispatchError::SymEval(format!(
                        "manifest proof obligation DimEqual violated for `{entry_name}` at `{origin}`: lhs={lhs_val} != rhs={rhs_val}"
                    )));
                }
            }
            ProofObligation::AlignedOrigin {
                origin,
                tensor,
                align_bytes,
            } => {
                if *align_bytes == 0 {
                    return Err(DispatchError::SymEval(format!(
                        "manifest proof obligation AlignedOrigin at `{origin}` has zero alignment"
                    )));
                }
                if let Some(&bound) = bound_tensors.by_tensor_id.get(tensor) {
                    if bound.byte_offset() % u64::from(*align_bytes) != 0 {
                        return Err(DispatchError::SymEval(format!(
                            "manifest proof obligation AlignedOrigin violated for `{entry_name}` at `{origin}` on {tensor:?}: byte_offset {} is not aligned to {align_bytes} bytes",
                            bound.byte_offset()
                        )));
                    }
                } else if let Some(scratch) = scratch_tensor_layouts
                    .iter()
                    .find(|s| s.tensor_id == *tensor)
                {
                    let align_u64 = u64::from(*align_bytes);
                    if ARENA_ALIGN_BYTES % align_u64 != 0 {
                        return Err(DispatchError::SymEval(format!(
                            "manifest proof obligation AlignedOrigin violated for `{entry_name}` at `{origin}` on internal scratch {tensor:?}: arena alignment {ARENA_ALIGN_BYTES} is not aligned to {align_bytes} bytes"
                        )));
                    }
                    let eff_offset_i64 = eval_sym_expr(
                        &scratch.effective_byte_offset,
                        bound_scalars.val_env,
                        bound_scalars.tensor_extents_env,
                    )?;
                    let eff_offset = u64::try_from(eff_offset_i64).map_err(|_| {
                        DispatchError::SymEval(format!(
                            "manifest proof obligation AlignedOrigin at `{origin}` on internal scratch {tensor:?}: negative effective byte offset {eff_offset_i64}"
                        ))
                    })?;
                    if eff_offset % align_u64 != 0 {
                        return Err(DispatchError::SymEval(format!(
                            "manifest proof obligation AlignedOrigin violated for `{entry_name}` at `{origin}` on internal scratch {tensor:?}: effective byte offset {eff_offset} is not aligned to {align_bytes} bytes"
                        )));
                    }
                } else {
                    return Err(DispatchError::MissingArg {
                        param: format!("{tensor:?} (AlignedOrigin at `{origin}`)"),
                    });
                }
            }
            ProofObligation::AlignedStride {
                origin,
                tensor,
                axis,
                align_bytes,
            } => {
                if *align_bytes == 0 {
                    return Err(DispatchError::SymEval(format!(
                        "manifest proof obligation AlignedStride at `{origin}` has zero alignment"
                    )));
                }
                let byte_stride = if let Some(&bound) = bound_tensors.by_tensor_id.get(tensor) {
                    let Some(&unit_stride) = bound.strides().get(*axis) else {
                        return Err(DispatchError::RankMismatch {
                            param: format!("{tensor:?} (AlignedStride at `{origin}`)"),
                            expected: axis.saturating_add(1),
                            actual: bound.strides().len(),
                        });
                    };
                    let Some(unit_width) = tensor_unit_width_bytes(bound) else {
                        return Err(DispatchError::SymEval(format!(
                            "manifest proof obligation AlignedStride at `{origin}` on {tensor:?}: cannot determine unit byte width"
                        )));
                    };
                    unit_stride.checked_mul(unit_width).ok_or_else(|| {
                        DispatchError::SymEval(format!(
                            "manifest proof obligation AlignedStride at `{origin}` on {tensor:?} axis {axis}: stride overflow"
                        ))
                    })?
                } else if let Some(scratch) = scratch_tensor_layouts
                    .iter()
                    .find(|s| s.tensor_id == *tensor)
                {
                    let Some(stride_expr) = scratch.strides.get(*axis) else {
                        return Err(DispatchError::RankMismatch {
                            param: format!("{tensor:?} (AlignedStride at `{origin}`)"),
                            expected: axis.saturating_add(1),
                            actual: scratch.strides.len(),
                        });
                    };
                    let unit_stride_i64 = eval_sym_expr(
                        stride_expr,
                        bound_scalars.val_env,
                        bound_scalars.tensor_extents_env,
                    )?;
                    let unit_stride = u64::try_from(unit_stride_i64).map_err(|_| {
                        DispatchError::SymEval(format!(
                            "manifest proof obligation AlignedStride at `{origin}` on internal scratch {tensor:?} axis {axis}: negative stride {unit_stride_i64}"
                        ))
                    })?;
                    unit_stride.checked_mul(scratch.elem_bytes).ok_or_else(|| {
                        DispatchError::SymEval(format!(
                            "manifest proof obligation AlignedStride at `{origin}` on internal scratch {tensor:?} axis {axis}: stride overflow"
                        ))
                    })?
                } else {
                    return Err(DispatchError::MissingArg {
                        param: format!("{tensor:?} (AlignedStride at `{origin}`)"),
                    });
                };
                if byte_stride % u64::from(*align_bytes) != 0 {
                    return Err(DispatchError::SymEval(format!(
                        "manifest proof obligation AlignedStride violated for `{entry_name}` at `{origin}` on {tensor:?} axis {axis}: byte stride {byte_stride} is not aligned to {align_bytes} bytes"
                    )));
                }
            }
            ProofObligation::DecodedWeightFitsF16 { origin, tensor } => {
                deferred_weights.push((origin.as_str(), *tensor, WeightRequirement::DecodedWeightFitsF16));
            }
            ProofObligation::NoAlias { origin, a, b } => {
                if a == b {
                    return Err(DispatchError::SymEval(format!(
                        "manifest proof obligation NoAlias violated for `{entry_name}` at `{origin}`: identical storage {a:?}"
                    )));
                }
                let ext_a = bound_tensors
                    .by_storage_id
                    .get(a)
                    .filter(|v| !v.is_empty());
                let scr_a: Vec<&DispatchScratchTensorLayout> = scratch_tensor_layouts
                    .iter()
                    .filter(|s| s.storage_id == *a)
                    .collect();
                if ext_a.is_none() && scr_a.is_empty() {
                    return Err(DispatchError::MissingArg {
                        param: format!("{a:?} (NoAlias at `{origin}`)"),
                    });
                }
                let ext_b = bound_tensors
                    .by_storage_id
                    .get(b)
                    .filter(|v| !v.is_empty());
                let scr_b: Vec<&DispatchScratchTensorLayout> = scratch_tensor_layouts
                    .iter()
                    .filter(|s| s.storage_id == *b)
                    .collect();
                if ext_b.is_none() && scr_b.is_empty() {
                    return Err(DispatchError::MissingArg {
                        param: format!("{b:?} (NoAlias at `{origin}`)"),
                    });
                }
                if let (Some(tensors_a), Some(tensors_b)) = (ext_a, ext_b) {
                    for &ta in tensors_a {
                        let ga = tensor_geometry(ta);
                        for &tb in tensors_b {
                            let gb = tensor_geometry(tb);
                            if ta.alias_identity() == tb.alias_identity() && ta.is_slab_view() {
                                return Err(DispatchError::SymEval(format!(
                                    "manifest proof obligation NoAlias violated for `{entry_name}` at `{origin}`: {a:?} and {b:?} share slab alias identity {}",
                                    ta.alias_identity()
                                )));
                            }
                            validate_buffer_byte_disjoint(&ga, &gb, 1).map_err(|error| {
                                DispatchError::CertValidation {
                                    entry: entry_name.to_owned(),
                                    param: origin.clone(),
                                    error,
                                }
                            })?;
                        }
                    }
                }
                // Two exclusively-internal scratch storages (or scratch views on both
                // storages): verify every pair `(sa, sb)` has either distinct backing
                // ordinals or disjoint byte intervals within a shared workspace buffer.
                // (External vs exclusively-internal scratch is proven disjoint because
                // internal scratch is allocated separately from caller buffers and both
                // counterparts were verified present above.)
                if !scr_a.is_empty() && !scr_b.is_empty() {
                    for sa in &scr_a {
                        for sb in &scr_b {
                            match (sa.buffer_ordinal, sb.buffer_ordinal) {
                                (Some(ord_a), Some(ord_b)) if ord_a != ord_b => {}
                                (Some(ord_a), Some(ord_b)) if ord_a == ord_b => {
                                    let off_a = eval_sym_expr(
                                        &sa.effective_byte_offset,
                                        bound_scalars.val_env,
                                        bound_scalars.tensor_extents_env,
                                    )?;
                                    let len_a = eval_sym_expr(
                                        &sa.byte_len,
                                        bound_scalars.val_env,
                                        bound_scalars.tensor_extents_env,
                                    )?;
                                    let off_b = eval_sym_expr(
                                        &sb.effective_byte_offset,
                                        bound_scalars.val_env,
                                        bound_scalars.tensor_extents_env,
                                    )?;
                                    let len_b = eval_sym_expr(
                                        &sb.byte_len,
                                        bound_scalars.val_env,
                                        bound_scalars.tensor_extents_env,
                                    )?;
                                    let end_a = off_a.checked_add(len_a).ok_or_else(|| {
                                        DispatchError::SymEval(format!(
                                            "manifest proof obligation NoAlias at `{origin}`: scratch {a:?} byte range overflow"
                                        ))
                                    })?;
                                    let end_b = off_b.checked_add(len_b).ok_or_else(|| {
                                        DispatchError::SymEval(format!(
                                            "manifest proof obligation NoAlias at `{origin}`: scratch {b:?} byte range overflow"
                                        ))
                                    })?;
                                    if off_a < 0
                                        || len_a < 0
                                        || off_b < 0
                                        || len_b < 0
                                        || (end_a > off_b && end_b > off_a)
                                    {
                                        return Err(DispatchError::SymEval(format!(
                                            "manifest proof obligation NoAlias violated for `{entry_name}` at `{origin}`: scratch {a:?} [{off_a}..{end_a}) overlaps scratch {b:?} [{off_b}..{end_b}) in workspace ordinal {ord_a}"
                                        )));
                                    }
                                }
                                _ => {
                                    return Err(DispatchError::SymEval(format!(
                                        "manifest proof obligation NoAlias violated for `{entry_name}` at `{origin}`: unplaced internal scratch storage {a:?} vs {b:?}"
                                    )));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Residual requirements retain their exact owner through manifest replay.
    for binding in &manifest.bind_requirements {
        let tid = binding.tensor;
        let owned = || bound_tensors.by_tensor_id.get(&tid).copied().ok_or_else(|| {
            DispatchError::MissingArg {
                param: format!("{tid:?} ({:?} in `{entry_name}`)", binding.requirement),
            }
        });
        match &binding.requirement {
            BindRequirement::AlignedStride { plane_index, align_bytes } => {
                if *align_bytes == 0 {
                    return Err(DispatchError::SymEval(format!(
                        "manifest bind requirement AlignedStride for `{entry_name}` has zero alignment"
                    )));
                }
                let p_idx = usize::from(*plane_index);
                let primary = owned()?;
                let plane = if p_idx == 0 {
                    primary
                } else {
                    *bound_tensors.planes_by_tensor_id.get(&tid)
                        .and_then(|planes| planes.get(p_idx))
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: format!("{tid:?} plane {p_idx} (AlignedStride)"),
                        })?
                };
                // ABI-only auxiliary planes have no IR TensorId on which to
                // seal the selected vector load's separate origin proof.
                if p_idx != 0 && plane.byte_offset() % u64::from(*align_bytes) != 0 {
                    return Err(DispatchError::SymEval(format!(
                        "manifest AlignedOrigin violated for `{entry_name}` on {tid:?} plane {p_idx}: byte_offset {} is not aligned to {align_bytes} bytes",
                        plane.byte_offset(),
                    )));
                }
                let strides = plane.strides();
                let row_axis = strides.len().checked_sub(2).ok_or_else(|| {
                    DispatchError::RankMismatch {
                        param: format!("{tid:?} plane {p_idx} (AlignedStride)"),
                        expected: 2,
                        actual: strides.len(),
                    }
                })?;
                let Some(unit_width) = tensor_unit_width_bytes(plane) else {
                    return Err(DispatchError::SymEval(format!(
                        "manifest bind requirement AlignedStride for `{entry_name}` on {tid:?} plane {p_idx}: cannot determine unit byte width"
                    )));
                };
                let byte_stride = strides[row_axis].checked_mul(unit_width).ok_or_else(|| {
                    DispatchError::SymEval(format!(
                        "manifest bind requirement AlignedStride for `{entry_name}` on {tid:?} plane {p_idx}: stride overflow"
                    ))
                })?;
                if byte_stride % u64::from(*align_bytes) != 0 {
                    return Err(DispatchError::SymEval(format!(
                        "manifest bind requirement AlignedStride violated for `{entry_name}` on {tid:?} plane {p_idx} axis {row_axis}: byte stride {byte_stride} is not aligned to {align_bytes} bytes"
                    )));
                }
            }
            BindRequirement::AlignedPageBytes(align_bytes) => {
                let t = owned()?;
                let align = u64::from(*align_bytes);
                // A subview may have a non-page-aligned offset within this mapping.
                let alloc = t.allocation();
                let base_addr = t.device().allocation_address(alloc, 0);
                let alloc_bytes = alloc.bytes();
                let view_end = t.byte_offset().checked_add(t.byte_len());
                if align == 0
                    || base_addr % align != 0
                    || alloc_bytes < align
                    || alloc_bytes % align != 0
                    || view_end.is_none_or(|end| end > alloc_bytes)
                {
                    return Err(DispatchError::SymEval(format!(
                        "manifest bind requirement AlignedPageBytes({align_bytes}) violated for `{entry_name}` on {tid:?}: mapping base=0x{base_addr:x} alloc_bytes={alloc_bytes} view=[{}..+{})",
                        t.byte_offset(), t.byte_len()
                    )));
                }
            }
            BindRequirement::ContiguousLayout => {
                let t = owned()?;
                if !t.is_contiguous() {
                    return Err(DispatchError::SymEval(format!(
                        "manifest bind requirement ContiguousLayout violated for `{entry_name}` on {tid:?}: extents={:?} strides={:?}",
                        t.extents(), t.strides()
                    )));
                }
            }
            BindRequirement::RingSlotLayout { align_bytes, contiguous, min_bytes } => {
                let t = owned()?;
                if *align_bytes == 0 || t.byte_offset() % u64::from(*align_bytes) != 0 {
                    return Err(DispatchError::SymEval(format!(
                        "manifest bind requirement RingSlotLayout violated for `{entry_name}` on {tid:?}: byte_offset {} not aligned to {align_bytes}",
                        t.byte_offset()
                    )));
                }
                if *contiguous && !t.is_contiguous() {
                    return Err(DispatchError::SymEval(format!(
                        "manifest bind requirement RingSlotLayout violated for `{entry_name}` on {tid:?}: non-contiguous layout"
                    )));
                }
                if t.byte_len() < *min_bytes {
                    return Err(DispatchError::SymEval(format!(
                        "manifest bind requirement RingSlotLayout violated for `{entry_name}` on {tid:?}: byte_len {} < min_bytes {min_bytes}",
                        t.byte_len()
                    )));
                }
            }
            BindRequirement::DecodedWeightFitsF16 | BindRequirement::NvFp4ScaleBit7Clear => {
                let requirement = if binding.requirement == BindRequirement::NvFp4ScaleBit7Clear {
                    WeightRequirement::NvFp4ScaleBit7Clear
                } else {
                    WeightRequirement::DecodedWeightFitsF16
                };
                if !deferred_weights.iter().any(|&(_, owner, check)| owner == tid && check == requirement) {
                    deferred_weights.push(("bind requirement", tid, requirement));
                }
            }
            BindRequirement::G2CertifiedPartnerBounds => {
                return Err(DispatchError::SymEval(format!(
                    "no certified partner bounds for packed lanes on {tid:?} in `{entry_name}`"
                )));
            }
            // Target-capability requirements verified during recipe formation.
            BindRequirement::MlaHalfStagingAllowed
            | BindRequirement::VulkanCoopMatScope { .. }
            | BindRequirement::CpuSme2StreamingActive => {}
        }
    }

    // Discharge deferred weight predicates in ascending
    // `allocation_id` order under `ValidatedIndexCache` pins.
    if !deferred_weights.is_empty() {
        deferred_weights.sort_by_key(|(_, tid, _)| {
            bound_tensors
                .by_tensor_id
                .get(tid)
                .map_or(u64::MAX, |t| t.allocation().identity())
        });
        for (origin, tid, requirement) in deferred_weights {
            let Some(&tensor) = bound_tensors.by_tensor_id.get(&tid) else {
                return Err(DispatchError::Execution(
                    ExecutionError::SubmissionFailed(format!(
                        "manifest proof obligation {requirement:?} for `{entry_name}` at `{origin}` references unbound tensor {tid:?}"
                    )),
                ));
            };
            if let Some(call_args) = args {
                if is_tensor_mutated_in_args(tensor, call_args) {
                    return Err(DispatchError::Execution(
                        ExecutionError::SubmissionFailed(format!(
                            "manifest proof obligation {requirement:?} for `{entry_name}` at `{origin}` on {tid:?}: weight view is mutated by the same call"
                        )),
                    ));
                }
            }
            let geom = tensor_geometry(tensor);
            if producer_overlay.is_some_and(|ov| ov.overlaps_written(&geom)) {
                return Err(DispatchError::Execution(
                    ExecutionError::SubmissionFailed(format!(
                        "manifest proof obligation {requirement:?} for `{entry_name}` at `{origin}` on {tid:?}: weight view is mutated earlier in the same step"
                    )),
                ));
            }
            let pin_guard = cache
                .pin_allocation(geom.allocation_id)
                .map_err(DispatchError::Cert)?;
            let proof = tensor.verify_weight(requirement).map_err(|err| {
                DispatchError::Execution(ExecutionError::SubmissionFailed(format!(
                    "manifest proof obligation {requirement:?} failed for `{entry_name}` at `{origin}` on {tid:?}: {err}"
                )))
            })?;
            if let Some(ref mut pins) = pins_out {
                pins.push(pin_guard.handoff_to_execution_hazard());
            }
            if let Some(ref mut proofs) = weight_proofs_out {
                proofs.push(proof);
            }
            if let Some(ref mut warm) = warm_obligations_out {
                warm.push(WarmObligationCheck::Weight {
                    entry_name: entry_name.to_owned(),
                    allocation_id: geom.allocation_id,
                    tensor: Arc::downgrade(tensor),
                    requirement,
                });
            }
            if let Some(ref mut ords) = verified_f16_ordinals_out {
                if let Some(&ord) = bound_tensors.ordinal_by_tensor_id.get(&tid)
                    .filter(|_| requirement == WeightRequirement::DecodedWeightFitsF16) {
                    ords.insert(ord);
                }
            }
        }
    }

    Ok(())
}

fn pack_launch_words(
    entry_name: &str,
    layout: &DispatchLayout,
    val_env: &HashMap<ValId, i64>,
    tensor_extents_env: &HashMap<(TensorId, usize), i64>,
    raw_param_words: &HashMap<ValId, u64>,
    scalar_u64_by_name: &HashMap<&str, u64>,
) -> Result<Vec<u64>, DispatchError> {
    let mut words = vec![0u64; layout.word_count];
    for ext in &layout.all_tensor_extents {
        let val = eval_sym_expr(&ext.expr, val_env, tensor_extents_env)?;
        if ext.word_offset < words.len() {
            words[ext.word_offset] = val as u64;
        }
    }
    for sw in &layout.slab_rows_words {
        let slab_rows = if let Some(vid) = sw.rows_param_val {
            raw_param_words
                .get(&vid)
                .copied()
                .or_else(|| val_env.get(&vid).map(|&v| v as u64))
                .ok_or_else(|| {
                    DispatchError::SymEval(format!(
                        "unbound slab rows parameter {vid:?} in entry `{entry_name}`"
                    ))
                })?
        } else if let Some(&slab_rows) = scalar_u64_by_name.get("slab_rows") {
            slab_rows
        } else {
            return Err(DispatchError::SymEval(format!(
                "slab-backed tensor {:?} has no bound rows-per-slab scalar",
                sw.tensor_id
            )));
        };
        if slab_rows == 0 {
            return Err(DispatchError::SymEval(format!(
                "slab-backed tensor {:?} has zero rows-per-slab divisor",
                sw.tensor_id
            )));
        }
        if sw.word_offset < words.len() {
            words[sw.word_offset] = slab_rows;
        }
    }
    for &(vid, dtype, word_offset) in &layout.param_words {
        let word = if let Some(&raw) = raw_param_words.get(&vid) {
            raw
        } else if let Some(&v) = val_env.get(&vid) {
            let overflow = |_| DispatchError::SymEval(format!(
                "symbolic scalar {vid:?} = {v} does not fit {dtype:?} in entry `{entry_name}`"
            ));
            match dtype {
                DType::I32 => u64::from(i32::try_from(v).map_err(overflow)? as u32),
                DType::U32 => u64::from(u32::try_from(v).map_err(overflow)?),
                DType::U64 => u64::try_from(v).map_err(overflow)?,
                DType::Bool => u64::from(v != 0),
                _ => v as u64,
            }
        } else {
            return Err(DispatchError::SymEval(format!(
                "unbound symbolic scalar parameter {vid:?} in entry `{entry_name}`"
            )));
        };
        if word_offset < words.len() {
            words[word_offset] = word;
        }
    }

    Ok(words)
}

fn resolve_launches(
    entry_name: &str,
    layout: &DispatchLayout,
    val_env: &HashMap<ValId, i64>,
    tensor_extents_env: &HashMap<(TensorId, usize), i64>,
    bound_tensors: &[Option<&Arc<TensorInner>>],
    target: &seismic_operand::DeviceSpec,
) -> Result<Vec<PreparedKernelLaunch>, DispatchError> {
    // A kernel-local wait executes within its scheduled launch. In contrast,
    // an explicit host/page action needs a host participant. Never erase it
    // from the launch sequence of a standalone dispatch.
    let mut launches = Vec::with_capacity(layout.launches.len());
    let mut resolve = |idx: usize| -> Result<(), DispatchError> {
        let launch_meta = &layout.launches[idx];
        let grid = resolve_launch_grid(
            launch_meta,
            val_env,
            tensor_extents_env,
            bound_tensors,
            &layout.dedicated_scratch_buffers,
        )?;
        let resolved = PreparedKernelLaunch {
            dispatch_base: [0; 3],
            launch_index: idx,
            check_status_ordinal: layout.check_status_ordinal.filter(|_| launch_meta.checked),
            grid,
            block: launch_meta.block,
            dynamic_smem_bytes: launch_meta.dynamic_smem_bytes,
        };
        resolved.checked_grid(entry_name, idx, target)?;
        launches.push(resolved);
        Ok(())
    };
    if layout.step_ops.is_empty() {
        for idx in 0..layout.launches.len() {
            resolve(idx)?;
        }
    } else {
        for op in &layout.step_ops {
            match op {
                DispatchStepOp::Kernel { launch_index, .. } => resolve(*launch_index)?,
                DispatchStepOp::HostWait { step_node, .. }
                | DispatchStepOp::HostPublish { step_node, .. }
                | DispatchStepOp::RequestPages { step_node, .. }
                | DispatchStepOp::AwaitPages { step_node, .. } => {
                    return Err(ExecutionError::SubmissionFailed(format!(
                        "entry `{entry_name}` requires a host action at {step_node:?}"
                    )).into());
                }
            }
        }
    }

    Ok(launches)
}

fn check_cpu_placement(
    executor: &seismic_cpu::Executor,
    target: &seismic_operand::DeviceSpec,
) -> Result<(), DispatchError> {
    if executor.workers() != seismic_schedule::physics::device_num_sms(target) as usize
        // Workers are addressed as a prefix. Unscheduled siblings never
        // participate, but every scheduled owner must match in order.
        || !executor.sibling_owners().starts_with(target.cpu_sibling_owners())
    {
        return Err(DispatchError::SymEval("CPU placement changed since scheduling".into()));
    }
    Ok(())
}

fn cpu_grid_volume(groups: [u64; 3]) -> Result<u64, DispatchError> {
    groups.into_iter().try_fold(1u64, u64::checked_mul)
        .ok_or_else(|| DispatchError::SymEval("CPU grid volume exceeds u64".into()))
}

fn eval_scratch_requirements(
    layout: &DispatchLayout,
    val_env: &HashMap<ValId, i64>,
    tensor_extents_env: &HashMap<(TensorId, usize), i64>,
) -> Result<(HashMap<usize, u64>, Vec<(usize, u64)>, u64), DispatchError> {
    let mut scratch_ordinals: HashMap<usize, u64> = HashMap::new();
    let mut scratch_slots: Vec<(usize, u64)> = Vec::new();
    let mut scratch_padded_bytes: u64 = 0;

    if let Some((ws_ord, ref size_expr)) = layout.scratch_workspace {
        let raw_bytes = eval_sym_expr(size_expr, val_env, tensor_extents_env)?;
        let alloc_bytes = if raw_bytes > 0 {
            (raw_bytes as u64).max(16)
        } else {
            16
        };
        let padded = align_up_256(alloc_bytes);
        let rel_offset = scratch_padded_bytes;
        scratch_padded_bytes = scratch_padded_bytes.saturating_add(padded);
        scratch_slots.push((ws_ord, rel_offset));
        scratch_ordinals.insert(ws_ord, rel_offset);
    }
    for ded in &layout.dedicated_scratch_buffers {
        let raw_bytes = eval_sym_expr(&ded.byte_size, val_env, tensor_extents_env)?;
        let min_bytes = if ded.is_indirect_command { 12u64 } else { 16u64 };
        let alloc_bytes = if raw_bytes > 0 {
            (raw_bytes as u64).max(min_bytes)
        } else {
            min_bytes
        };
        let padded = align_up_256(alloc_bytes.max(16));
        let rel_offset = scratch_padded_bytes;
        scratch_padded_bytes = scratch_padded_bytes.saturating_add(padded);
        scratch_slots.push((ded.buffer_ordinal, rel_offset));
        scratch_ordinals.insert(ded.buffer_ordinal, rel_offset);
    }
    if let Some(ord) = layout.check_status_ordinal {
        scratch_slots.push((ord, scratch_padded_bytes));
        scratch_ordinals.insert(ord, scratch_padded_bytes);
        // Only one checked launch can be live at a time. A retiring lane
        // emits at most one structured report, including grid-stride loops.
        let mut bytes = 4 * layout.checks.header_words() as u64;
        if layout.checks.stride() != 0 {
            for launch in layout.launches.iter().filter(|launch| launch.checked) {
                let bounds = match &launch.grid {
                    DispatchGrid::Direct(bounds) => bounds,
                    DispatchGrid::Indirect { max_grid, .. } => max_grid,
                };
                let mut grid = [0; 3];
                for (dim, bound) in grid.iter_mut().zip(bounds) {
                    *dim = u64::try_from(eval_sym_expr(bound, val_env, tensor_extents_env)?)
                        .map_err(|_| DispatchError::SymEval("negative checked grid".into()))?;
                }
                bytes = bytes.max(layout.checks.bytes(grid, launch.block)
                    .ok_or_else(|| DispatchError::SymEval("checked report address overflow".into()))?);
            }
        }
        scratch_padded_bytes = scratch_padded_bytes.checked_add(align_up_256(bytes))
            .ok_or_else(|| DispatchError::SymEval("checked launch scratch size overflow".into()))?;
    }
    Ok((scratch_ordinals, scratch_slots, scratch_padded_bytes))
}

/// Pure scratch-sizing pass for an indirect-count-gated (or conditionally
/// reachable) kernel: binds scalar/tensor extents and evaluates scratch
/// workspace + dedicated scratch buffer `SymExpr`s with **ZERO** allocations,
/// **ZERO** obligation discharge, and **ZERO** producer-overlay side effects.
pub(crate) fn eval_launch_scratch_padded_bytes(
    device: &Arc<DeviceInner>,
    formed: &FormedCompiledKernel,
    args: &DispatchArgs<'_>,
) -> Result<u64, DispatchError> {
    let (_, bytes) = measure_launch(
        device, formed, args, Destinations::Provided,
    )?;
    Ok(bytes)
}

/// Storage and dimension requirements before issuing an invocation or
/// allocating any of its destinations. Result bytes exclude caller storage.
pub struct LaunchRequirements {
    pub val_env: HashMap<ValId, i64>,
    pub scratch_padded_bytes: u64,
    pub result_bytes: u64,
}

pub fn launch_requirements(
    device: &Arc<DeviceInner>,
    formed: &FormedCompiledKernel,
    args: &DispatchArgs<'_>,
) -> Result<LaunchRequirements, DispatchError> {
    require_executable(device, formed)?;
    let mut result_bytes = 0;
    let (val_env, scratch_padded_bytes) = measure_launch(
        device, formed, args, Destinations::Measure(&mut result_bytes),
    )?;
    Ok(LaunchRequirements { val_env, scratch_padded_bytes, result_bytes })
}

fn measure_launch(
    device: &Arc<DeviceInner>,
    formed: &FormedCompiledKernel,
    args: &DispatchArgs<'_>,
    destinations: Destinations<'_>,
) -> Result<(HashMap<ValId, i64>, u64), DispatchError> {
    let prepared = formed.prepared();
    let layout = prepared.dispatch_layout();
    let mut ring_pins = Vec::new();
    let cache = device_index_cache(device);
    let env = bind_launch_env_with_cache(
        device,
        prepared.entry_name(),
        layout,
        prepared.channel_abis(),
        args,
        &mut ring_pins,
        &cache,
        None,
        destinations,
    )?;
    let scratch_padded_bytes = layout.scratch_padded_bytes(&env.val_env, &env.tensor_extents_env)?;
    Ok((env.val_env, scratch_padded_bytes))
}

/// One resolved ABI buffer slot exported from [`prepare_launch_unbound`]
/// in exact DirectLaunchAbi ordinal order (`0..layout.buffer_count`).
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedOfflineBufferSlot {
    /// ABI buffer ordinal (`0..layout.buffer_count`).
    pub ordinal: usize,
    /// Parameter or internal scratch slot name.
    pub name: String,
    /// Backing allocation identity for external tensors (`Some(alloc_id)`), or
    /// `None` for internal scratch slots (which share the launch's scratch slab).
    pub allocation_id: Option<u64>,
    /// True byte offset into the backing allocation (non-zero for sliced/strided
    /// views, or relative byte offset inside the scratch slab for scratch slots).
    pub byte_offset: u64,
    /// Byte length of this view or scratch slot.
    pub byte_len: u64,
    /// Logical tensor extents (empty for untyped scratch slots).
    pub shape: Vec<u64>,
    /// Logical tensor strides (empty for untyped scratch slots).
    pub strides: Vec<u64>,
    /// Canonical dtype name (`"f32"`, `"bf16"`, `"f16"`, `"u8"`, etc.).
    pub dtype: String,
    /// Whether this binding is mutable / written by the kernel.
    pub mutable: bool,
    /// Whether this slot is an internal scratch allocation (workspace or dedicated).
    pub is_scratch: bool,
}

/// One resolved kernel sub-launch exported from [`prepare_launch_unbound`]
/// in exact `StepGraph` execution order.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedOfflineSubLaunch {
    pub dispatch_base: [u32; 3],
    pub check_status_ordinal: Option<usize>,
    pub indirect_command: Option<IndirectCommand>,
    /// Index into `prepared.lowered_kernels()` (`PreparedKernelLaunch::launch_index`).
    pub launch_index: usize,
    /// Resolved 3D workgroup grid (`Direct(g)` or `Indirect { max_grid, .. }`).
    pub grid: [u64; 3],
    /// 3D threads-per-workgroup block dimensions.
    pub block: [u32; 3],
    /// Dynamic shared memory bytes for this sub-launch.
    pub dynamic_smem_bytes: u32,
}

/// Summary of an offline `bind_launch_env_with_cache` + scratch + launch-limit
/// verification pass against a target [`seismic_operand::DeviceSpec`].
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct VerifiedOfflineLaunch {
    pub(super) checks: seismic_loop_ir::CheckLayout,
    pub(super) identity: Vec<crate::artifacts::ArtifactKey>,
    pub workspace_bytes: u64,
    pub launch_count: usize,
    pub grids: Vec<[u64; 3]>,
    /// Resolved sub-launches in exact `prepare_launch_unbound` execution order.
    pub launches: Vec<VerifiedOfflineSubLaunch>,
    /// Resolved ABI buffer slots in exact DirectLaunchAbi ordinal order (`0..buffer_count`),
    /// preserving true `byte_offset`, backing `allocation_id`, and scratch slots.
    pub buffer_slots: Vec<VerifiedOfflineBufferSlot>,
    /// Exact DirectLaunchAbi packed 64-bit parameter words (`all_tensor_extents`,
    /// `slab_rows_words`, and `param_words`) from `prepare_launch_unbound`.
    pub words: Vec<u64>,
}

/// Offline bind + post-mono obligation + scratch + grid/resource-limit verifier
/// exercising the exact production [`prepare_launch_unbound`] pre-issue core
/// without executing on a hardware driver.
#[doc(hidden)]
pub fn verify_bind_and_launch_limits_offline(
    device: &Arc<DeviceInner>,
    device_spec: &seismic_operand::DeviceSpec,
    formed: &FormedCompiledKernel,
    args: &DispatchArgs<'_>,
) -> Result<VerifiedOfflineLaunch, DispatchError> {
    let prepared = formed.prepared();
    let layout = prepared.dispatch_layout();
    let entry_name = prepared.entry_name();
    let unbound = prepare_launch_unbound(device, formed, args, None)?;
    let mut grids = Vec::with_capacity(unbound.launches.len());
    let mut launches = Vec::with_capacity(unbound.launches.len());
    for (idx, launch) in unbound.launches.iter().enumerate() {
        let grid = launch.checked_grid(entry_name, idx, device_spec)?;
        grids.push(grid);
        launches.push(VerifiedOfflineSubLaunch {
            dispatch_base: launch.dispatch_base,
            check_status_ordinal: launch.check_status_ordinal,
            indirect_command: match launch.grid {
                ResolvedGrid::Indirect { command, .. } => Some(command),
                ResolvedGrid::Direct(_) => None,
            },
            launch_index: launch.launch_index,
            grid,
            block: launch.block,
            dynamic_smem_bytes: launch.dynamic_smem_bytes,
        });
    }

    // Export resolved ABI buffer slots in exact DirectLaunchAbi ordinal order
    // from `unbound.buffer_bindings` and `unbound.scratch_slots`.
    let arg_map: HashMap<&str, &BoundArg<'_>> =
        args.params.iter().map(|(name, val)| (*name, val)).collect();
    let mut tensor_meta_by_ord: HashMap<usize, (String, &Arc<TensorInner>, bool)> =
        HashMap::with_capacity(unbound.buffer_bindings.len());
    for tp in &layout.tensor_params {
        if let Some((_, tensor)) = args.outputs.iter().find(|(name, _)| *name == tp.name) {
            tensor_meta_by_ord.insert(tp.buffer_ordinal, (tp.name.clone(), *tensor, true));
            continue;
        }
        let Some(&arg) = arg_map.get(tp.name.as_str()) else {
            continue;
        };
        match arg {
            BoundArg::Tensor {
                tensor, mutable, ..
            } => {
                tensor_meta_by_ord.insert(
                    tp.buffer_ordinal,
                    (tp.name.clone(), *tensor, *mutable),
                );
            }
            BoundArg::MultiPlaneTensor { planes, mutable } => {
                let is_mut = *mutable;
                if let Some(&primary) = planes.first() {
                    tensor_meta_by_ord
                        .insert(tp.buffer_ordinal, (tp.name.clone(), primary, is_mut));
                }
                for (aux_idx, (aux_plane, &aux_tensor)) in
                    tp.aux_planes.iter().zip(planes.iter().skip(1)).enumerate()
                {
                    tensor_meta_by_ord.insert(
                        aux_plane.buffer_ordinal,
                        (format!("{}.plane{}", tp.name, aux_idx + 1), aux_tensor, is_mut),
                    );
                }
            }
            _ => {}
        }
    }

    let mut scratch_meta_by_ord: HashMap<usize, (u64, u64)> =
        HashMap::with_capacity(unbound.scratch_slots.len());
    for (slot_idx, &(ord, rel_off)) in unbound.scratch_slots.iter().enumerate() {
        let next_off = unbound
            .scratch_slots
            .get(slot_idx + 1)
            .map_or(unbound.scratch_padded_bytes, |&(_, next)| next);
        scratch_meta_by_ord.insert(ord, (rel_off, next_off.saturating_sub(rel_off)));
    }

    let mut buffer_slots = Vec::with_capacity(unbound.buffer_bindings.len());
    for (ord, binding) in unbound.buffer_bindings.iter().enumerate() {
        match binding {
            Some((alloc, byte_offset)) => {
                if let Some((name, tensor, mutable)) = tensor_meta_by_ord.get(&ord) {
                    buffer_slots.push(VerifiedOfflineBufferSlot {
                        ordinal: ord,
                        name: name.clone(),
                        allocation_id: Some(alloc.identity()),
                        byte_offset: *byte_offset,
                        byte_len: tensor.byte_len(),
                        shape: tensor.extents().to_vec(),
                        strides: tensor.strides().to_vec(),
                        dtype: representation_info(tensor.representation()).name.to_owned(),
                        mutable: *mutable,
                        is_scratch: false,
                    });
                } else {
                    buffer_slots.push(VerifiedOfflineBufferSlot {
                        ordinal: ord,
                        name: format!("buf_{ord}"),
                        allocation_id: Some(alloc.identity()),
                        byte_offset: *byte_offset,
                        byte_len: alloc.bytes().saturating_sub(*byte_offset),
                        shape: Vec::new(),
                        strides: Vec::new(),
                        dtype: "u8".to_owned(),
                        mutable: false,
                        is_scratch: false,
                    });
                }
            }
            None => {
                let (rel_off, size_bytes) = scratch_meta_by_ord
                    .get(&ord)
                    .copied()
                    .unwrap_or((0, 0));
                let name = if layout.scratch_workspace.as_ref().is_some_and(|(ws_ord, _)| *ws_ord == ord) {
                    "scratch_workspace".to_owned()
                } else {
                    format!("scratch_dedicated_{ord}")
                };
                buffer_slots.push(VerifiedOfflineBufferSlot {
                    ordinal: ord,
                    name,
                    allocation_id: None,
                    byte_offset: rel_off,
                    byte_len: size_bytes,
                    shape: Vec::new(),
                    strides: Vec::new(),
                    dtype: "u8".to_owned(),
                    mutable: true,
                    is_scratch: true,
                });
            }
        }
    }

    Ok(VerifiedOfflineLaunch {
        checks: layout.checks.clone(),
        identity: formed.launch_keys().to_vec(),
        workspace_bytes: unbound.scratch_padded_bytes,
        launch_count: unbound.launches.len(),
        grids,
        launches,
        buffer_slots,
        words: unbound.words,
    })
}

fn resolve_ring_param_tensors(
    device: &Arc<DeviceInner>,
    layout: &DispatchLayout,
    channel_abis: &[(RingId, ChannelAbi)],
    arg_map: &HashMap<&str, &BoundArg<'_>>,
    val_env: &HashMap<ValId, i64>,
) -> Result<Vec<Option<Arc<TensorInner>>>, DispatchError> {
    if !layout
        .tensor_params
        .iter()
        .any(|tp| matches!(tp.source, DispatchTensorSource::Ring { .. }))
    {
        return Ok(Vec::new());
    }
    let mut pins = Vec::with_capacity(layout.tensor_params.len());
    for tp in &layout.tensor_params {
        let DispatchTensorSource::Ring {
            ring: id,
            port,
            projection,
            ..
        } = &tp.source
        else {
            pins.push(None);
            continue;
        };
        let header_abi = || {
            &channel_abis
                .iter()
                .find(|(ring_id, _)| ring_id == id)
                .expect("compiled ring parameter must have a channel ABI")
                .1
        };
        let base_param = &layout.region_bindings.external_ports[*port].external_name;
        let arg = arg_map
            .get(base_param.as_str())
            .ok_or_else(|| DispatchError::MissingArg {
                param: base_param.clone(),
            })?;
        let tensor = match (*arg, projection) {
            (BoundArg::Ring(ring), RingProjection::Header) => {
                check_header_layout(
                    &tp.name,
                    header_abi(),
                    ring.abi().header_stride_bytes,
                    ring.abi().origin_align_bytes,
                )?;
                ring.instance().device_header_tensor(device).map_err(|e| {
                    DispatchError::SymEval(format!("bind ring `{}` header buffer: {e}", tp.name))
                })?
            }
            (BoundArg::Ring(ring), RingProjection::SignalPlane { plane, address }) => {
                let (record, epoch) = address.as_ref();
                let physical_record = eval_sym_expr(record, val_env, &HashMap::new())?;
                let epoch = eval_sym_expr(epoch, val_env, &HashMap::new())?;
                if !(0..i64::from(ring.record_count())).contains(&physical_record)
                    || !(1..=super::ChannelHeaderWord::MAX_EPOCH as i64).contains(&epoch)
                {
                    return Err(DispatchError::SymEval(format!(
                        "invalid signal coordinates ({physical_record}, {epoch}) for `{base_param}`"
                    )));
                }
                let key = ChannelRecordKey {
                    ring_instance_id: ring.instance_id(),
                    physical_record: physical_record as u32,
                    epoch: epoch as u64,
                };
                lease_plane(ring.instance().reaper().payload(key), key, plane, &tp.name)?
            }
            (BoundArg::Lease(lease), RingProjection::LeaseHeader) => {
                let key = lease.key();
                let binding = lease.payload().ok_or_else(|| {
                    DispatchError::SymEval(format!("lease `{}` ({key:?}) has no bound device header buffer", tp.name))
                })?;
                check_header_layout(&tp.name, header_abi(), binding.header.stride as u32, binding.header.align)?;
                Arc::clone(&binding.header.tensor)
            }
            (BoundArg::Lease(lease), RingProjection::LeasePlane(plane)) => {
                let key = lease.key();
                lease_plane(lease.payload(), key, plane, &tp.name)?
            }
            _ => {
                return Err(DispatchError::UnexpectedArgKind {
                    param: base_param.clone(),
                    expected: match projection {
                        RingProjection::Header | RingProjection::SignalPlane { .. } => {
                            "ring handle"
                        }
                        RingProjection::LeaseHeader | RingProjection::LeasePlane(_) => {
                            "lease handle"
                        }
                    },
                });
            }
        };
        pins.push(Some(tensor));
    }
    Ok(pins)
}

#[cfg(test)]
fn bind_launch_env<'a>(
    device: &Arc<DeviceInner>,
    entry_name: &str,
    layout: &'a DispatchLayout,
    args: &'a DispatchArgs<'a>,
) -> Result<(), DispatchError> {
    let cache = device_index_cache(device);
    bind_launch_env_with_cache(
        device, entry_name, layout, &[], args, &mut Vec::new(), &cache, None,
        Destinations::Provided,
    ).map(drop)
}

/// A graph already owns its destinations. A standalone invocation may
/// supply some and delegate the rest to the runtime. Measurement computes
/// the same shapes without acquiring device storage or validating data.
enum Destinations<'a> {
    Measure(&'a mut u64),
    Provided,
    /// Caller-owned destinations with standalone exclusivity checks.
    Batch,
    Allocate {
        charges: Option<&'a crate::memory::Charges>,
        results: &'a mut Vec<ReturnedLeaf>,
    },
}

impl<'a> Destinations<'a> {
    #[allow(clippy::too_many_arguments)]
    fn bind(
        mut self,
        device: &Arc<DeviceInner>,
        layout: &'a DispatchLayout,
        args: &'a DispatchArgs<'a>,
        arg_map: &HashMap<&str, &BoundArg<'a>>,
        values: &HashMap<ValId, i64>,
        extents: &mut HashMap<(TensorId, usize), i64>,
        mut bind: impl FnMut(&'a DispatchTensorParam, &'a Arc<TensorInner>),
    ) -> Result<(), DispatchError> {
        for (idx, (name, _)) in args.outputs.iter().enumerate() {
            if !layout.result_ports().any(|(tp, _)| tp.name == *name)
                || args.outputs[..idx].iter().any(|(prev, _)| prev == name)
                || arg_map.contains_key(name)
            {
                return Err(DispatchError::UnexpectedArgKind {
                    param: (*name).to_owned(),
                    expected: "a distinct result destination",
                });
            }
        }
        let tally = OnceLock::new();
        for (tp, result) in layout.result_ports() {
            let repr = result.repr;
            let refinement = if let Some((kind, bound)) = &result.refinement {
                let value = eval_sym_expr(bound, values, extents)?;
                Some((*kind, u64::try_from(value).map_err(|_| DispatchError::SymEval(format!(
                    "negative bound {value} for result `{}`", tp.name
                )))?))
            } else {
                None
            };
            let mut shape = Vec::with_capacity(tp.extents.len());
            for (axis, expr) in tp.extents.iter().enumerate() {
                let value = eval_sym_expr(expr, values, extents)?;
                shape.push(u64::try_from(value).map_err(|_| DispatchError::SymEval(format!(
                    "negative extent {value} for result `{}` axis {axis}", tp.name
                )))?);
                extents.insert((tp.tensor_id, axis), value);
            }

            let supplied = match arg_map.get(tp.name.as_str()) {
                Some(BoundArg::Tensor { tensor, mutable: true, .. }) => Some(*tensor),
                Some(_) => return Err(DispatchError::UnexpectedArgKind {
                    param: tp.name.clone(),
                    expected: "writable tensor destination",
                }),
                None => args.outputs.iter().find(|(name, _)| *name == tp.name).map(|(_, t)| *t),
            };
            let allocation_error = |error| DispatchError::ResultAllocation {
                param: tp.name.clone(), error,
            };
            if let Some(tensor) = supplied {
                // A returned value only exists after semantic success. An
                // external destination could expose a failed lane's peers
                // or an earlier return leaf through an alias. Ordered mutable
                // parameters instead keep their explicit effect semantics.
                if layout.check_status_ordinal.is_some() {
                    return Err(DispatchError::UnexpectedArgKind {
                        param: tp.name.clone(),
                        expected: "a private runtime-allocated result for a checked invocation",
                    });
                }
                if !Arc::ptr_eq(tensor.device(), device) {
                    return Err(DispatchError::DeviceMismatch { param: tp.name.clone() });
                }
                if tensor.representation() != repr || tensor.extents() != shape.as_slice()
                    || !tensor.is_contiguous() || tensor.is_slab_view() || tensor.is_read_only()
                {
                    return Err(DispatchError::SymEval(format!(
                        "result `{}` requires a writable contiguous {} tensor of shape {shape:?}",
                        tp.name, representation_info(repr).name,
                    )));
                }
                match &mut self {
                    Self::Allocate { results, .. } => results.push(ReturnedLeaf {
                        tensor: Arc::clone(tensor), refinement,
                    }),
                    _ => bind(tp, tensor),
                }
            } else {
                match &mut self {
                    Self::Provided | Self::Batch => {
                        return Err(DispatchError::MissingArg { param: tp.name.clone() });
                    }
                    Self::Measure(total) => {
                        let bytes = TensorInner::canonical_byte_len(repr, &shape)
                            .map_err(allocation_error)?;
                        **total = total.checked_add(bytes).ok_or_else(|| {
                            DispatchError::SymEval("result byte count overflow".to_owned())
                        })?;
                    }
                    Self::Allocate { charges, results } => {
                        let charges = charges.unwrap_or_else(|| {
                            tally.get_or_init(|| crate::memory::Charges::tally(device))
                        });
                        let tensor = TensorInner::zeros(charges, repr, &shape).map_err(allocation_error)?;
                        results.push(ReturnedLeaf { tensor: Arc::new(tensor), refinement });
                    }
                }
            }
        }
        // Freeze the collection before borrowing its elements into the ABI.
        if let Self::Allocate { results, .. } = self {
            for ((tp, _), leaf) in layout.result_ports().zip(results.iter()) {
                bind(tp, &leaf.tensor);
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn bind_launch_env_with_cache<'a>(
    device: &Arc<DeviceInner>,
    entry_name: &str,
    layout: &'a DispatchLayout,
    channel_abis: &[(RingId, ChannelAbi)],
    args: &'a DispatchArgs<'a>,
    ring_pins: &'a mut Vec<Option<Arc<TensorInner>>>,
    cache: &ValidatedIndexCache,
    producer_overlay: Option<StepProducerOverlayView<'_>>,
    destinations: Destinations<'a>,
) -> Result<BoundLaunchEnv<'a>, DispatchError> {
    let standalone = !matches!(destinations, Destinations::Provided);
    let measuring = matches!(destinations, Destinations::Measure(_));
    let (arg_map, supplied_dims) = shape::index(args)?;
    let mut val_env: HashMap<ValId, i64> = HashMap::new();
    let mut raw_param_words: HashMap<ValId, u64> = HashMap::new();
    let mut scalar_u64_by_name: HashMap<&'a str, u64> = HashMap::new();

    // 1. Bind explicit scalar parameters (and cross-launch `Lease` slot/epoch scalars).
    for sp in &layout.scalar_params {
        if let DispatchScalarSource::FixedU32(value) = sp.source {
            val_env.insert(sp.val_id, i64::from(value));
            raw_param_words.insert(sp.val_id, u64::from(value));
            continue;
        }
        let param = match sp.source {
            DispatchScalarSource::Parameter | DispatchScalarSource::Refined(..) => &sp.name,
            DispatchScalarSource::LeaseRecord(port) | DispatchScalarSource::LeaseEpoch(port) => {
                &layout.region_bindings.external_ports[port].external_name
            }
            DispatchScalarSource::FixedU32(_) => unreachable!("handled above"),
        };
        let arg = arg_map.get(param.as_str())
            .ok_or_else(|| DispatchError::MissingArg { param: param.clone() })?;
        let sv_owned = match (&sp.source, *arg) {
            (DispatchScalarSource::Parameter, BoundArg::Scalar(value))
                if !matches!(value, ScalarArg::OptIndex(_) | ScalarArg::Range(..)) => *value,
            (DispatchScalarSource::Refined(kind, _), BoundArg::Scalar(value))
                if matches!((kind, value),
                    (ScalarRefinement::Index, ScalarArg::U32(_) | ScalarArg::U64(_))
                    | (ScalarRefinement::OptionalIndex, ScalarArg::OptIndex(_))
                    | (ScalarRefinement::Range, ScalarArg::Range(..))
                ) => *value,
            (DispatchScalarSource::LeaseRecord(_), BoundArg::Lease(lease)) => {
                ScalarArg::U32(lease.key().physical_record)
            }
            (DispatchScalarSource::LeaseEpoch(_), BoundArg::Lease(lease)) => {
                ScalarArg::U64(lease.key().epoch)
            }
            _ => return Err(DispatchError::UnexpectedArgKind {
                param: param.clone(),
                expected: match sp.source {
                    DispatchScalarSource::Parameter => "scalar",
                    DispatchScalarSource::Refined(ScalarRefinement::Index, _) => "index",
                    DispatchScalarSource::Refined(ScalarRefinement::OptionalIndex, _) => "optional index",
                    DispatchScalarSource::Refined(ScalarRefinement::Range, _) => "range",
                    _ => "lease handle",
                },
            }),
        };
        let sv = &sv_owned;
        let (int_val, raw_word) = shape::scalar(*sv, &sp.name, matches!(sp.source, DispatchScalarSource::Refined(ScalarRefinement::Index, _)))?;
        if !matches!(*sv, ScalarArg::F32(_)) {
            val_env.insert(sp.val_id, int_val);
            scalar_u64_by_name.insert(sp.name.as_str(), raw_word);
        }
        raw_param_words.insert(sp.val_id, raw_word);
    }

    shape::seed(entry_name, &layout.inferred_dim_params, &layout.explicit_dim_params, &arg_map, &mut val_env)?;

    *ring_pins = resolve_ring_param_tensors(device, layout, channel_abis, &arg_map, &val_env)?;

    // 2. Bind tensor parameters, verify device/rank/dim consistency, and record extents.
    let has_manifest = layout.manifest.is_some();
    let manifest_cap = if has_manifest { layout.tensor_params.len() } else { 0 };
    let mut bound_tensors: Vec<Option<&Arc<TensorInner>>> = vec![None; layout.buffer_count];
    let mut tensor_by_name: HashMap<&str, (&Arc<TensorInner>, Option<&BufferCert>)> =
        HashMap::with_capacity(layout.tensor_params.len());
    let mut tensor_extents_env: HashMap<(TensorId, usize), i64> = HashMap::new();
    let mut manifest_by_tensor_id: HashMap<TensorId, &Arc<TensorInner>> =
        HashMap::with_capacity(manifest_cap);
    let mut manifest_by_storage_id: HashMap<seismic_loop_ir::StorageId, Vec<&Arc<TensorInner>>> =
        HashMap::with_capacity(manifest_cap);
    let mut manifest_planes_by_tensor_id: HashMap<TensorId, Vec<&Arc<TensorInner>>> =
        HashMap::with_capacity(layout.tensor_params.len());
    let mut manifest_ordinal_by_tensor_id: HashMap<TensorId, usize> =
        HashMap::with_capacity(manifest_cap);

    for (tp_idx, tp) in layout.tensor_params.iter().enumerate() {
        if matches!(tp.source, DispatchTensorSource::Result(_)) {
            continue;
        }
        let lookup_name = match &tp.source {
            DispatchTensorSource::Ring { port, .. } => {
                layout.region_bindings.external_ports[*port].external_name.as_str()
            }
            _ => tp.name.as_str(),
        };
        let arg = arg_map
            .get(lookup_name)
            .ok_or_else(|| DispatchError::MissingArg {
                param: lookup_name.to_owned(),
            })?;
        let expected_planes = 1 + tp.aux_planes.len();
        let (primary, primary_cert, aux_planes): (
            &Arc<TensorInner>,
            Option<&BufferCert>,
            &[&Arc<TensorInner>],
        ) = match *arg {
            BoundArg::Ring(_) | BoundArg::Lease(_) if matches!(tp.source, DispatchTensorSource::Ring { .. }) => {
                let ring_tensor = ring_pins
                    .get(tp_idx)
                    .and_then(|t| t.as_ref())
                    .ok_or_else(|| DispatchError::MissingArg {
                        param: tp.name.clone(),
                    })?;
                (ring_tensor, None, &[])
            }
            BoundArg::Tensor { tensor, cert, .. } if !matches!(tp.source, DispatchTensorSource::Ring { .. }) => {
                if expected_planes != 1 {
                    return Err(DispatchError::UnexpectedArgKind {
                        param: tp.name.clone(),
                        expected: "multi-plane tensor",
                    });
                }
                (*tensor, *cert, &[])
            }
            BoundArg::MultiPlaneTensor { ref planes, .. } => {
                if planes.len() != expected_planes {
                    return Err(DispatchError::PlaneCountMismatch {
                        param: tp.name.clone(),
                        expected: expected_planes,
                        actual: planes.len(),
                    });
                }
                (planes[0], None, &planes[1..])
            }
            _ => {
                return Err(DispatchError::UnexpectedArgKind {
                    param: tp.name.clone(),
                    expected: if expected_planes > 1 {
                        "multi-plane tensor"
                    } else {
                        "tensor"
                    },
                });
            }
        };

        match tp.source {
            DispatchTensorSource::Parameter(_, repr) | DispatchTensorSource::Ring { repr, .. }
                if primary.representation() != repr => {
                return Err(DispatchError::UnexpectedArgKind {
                    param: tp.name.clone(),
                    expected: representation_info(repr).name,
                });
            }
            DispatchTensorSource::OptionalIndex32(_) => {
                let storage = primary.representation();
                if storage != seismic_lang::registry::dense(DType::I32)
                    && storage != seismic_lang::registry::dense(DType::U32)
                {
                    return Err(DispatchError::UnexpectedArgKind {
                        param: tp.name.clone(),
                        expected: "32-bit optional index words (i32 or u32)",
                    });
                }
            }
            _ => {}
        }
        let expected_rank = tp.extents.len();
        let exclusive = tp.source.exclusive(standalone);
        if exclusive && !matches!(*arg, BoundArg::Tensor { mutable: true, .. }
            | BoundArg::MultiPlaneTensor { mutable: true, .. }) {
            return Err(DispatchError::UnexpectedArgKind {
                param: tp.name.clone(),
                expected: "a writable tensor argument",
            });
        }
        for plane in std::iter::once(primary).chain(aux_planes.iter().copied()) {
            shape::check_plane(device, plane, &tp.name, expected_rank, tp.is_slab, exclusive)?;
        }

        let primary_extents = primary.extents();
        let mut logical_last = 0u64;
        for (axis, (sym_ext, &actual_ext)) in
            tp.extents.iter().zip(primary_extents.iter()).enumerate()
        {
            let ext_i64 = shape::extent(&tp.name, axis, expected_rank, actual_ext, tp.multi_plane)?;
            if axis + 1 == expected_rank {
                logical_last = ext_i64 as u64;
            }
            tensor_extents_env.insert((tp.tensor_id, axis), ext_i64);
            if let SymExpr::Param(vid) = sym_ext {
                bind_dimension(&mut val_env, *vid, ext_i64)?;
            }
        }

        // Validate auxiliary plane extents match leading dimensions (and KV coeffs
        // last-axis geometry when `tp.multi_plane` is present).
        for (aux_idx, &aux_tensor) in aux_planes.iter().enumerate() {
            let expected_repr = tp.aux_planes[aux_idx].repr;
            if aux_tensor.representation() != expected_repr {
                return Err(DispatchError::UnexpectedArgKind {
                    param: format!("{} auxiliary plane {aux_idx}", tp.name),
                    expected: representation_info(expected_repr).name,
                });
            }
            let aux_extents = aux_tensor.extents();
            for axis in 0..expected_rank.saturating_sub(1) {
                if aux_extents[axis] != primary_extents[axis] {
                    return Err(DispatchError::SymEval(format!(
                        "multi-plane tensor `{}` aux plane {aux_idx} axis {axis} extent {} != primary extent {}",
                        tp.name, aux_extents[axis], primary_extents[axis]
                    )));
                }
            }
            if aux_idx == 0 {
                if let (Some(mp), Some(&aux_last)) = (tp.multi_plane, aux_extents.last()) {
                    let expected_coeffs =
                        logical_last.div_ceil(u64::from(mp.group)) * u64::from(mp.coeffs_per_group);
                    if aux_last != expected_coeffs {
                        return Err(DispatchError::SymEval(format!(
                            "multi-plane tensor `{}` coeffs plane last extent {aux_last} != expected {expected_coeffs} (logical_last={logical_last}, group={}, coeffs_per_group={})",
                            tp.name, mp.group, mp.coeffs_per_group
                        )));
                    }
                }
            }
        }

        if tp.buffer_ordinal < bound_tensors.len() {
            bound_tensors[tp.buffer_ordinal] = Some(primary);
        }
        if has_manifest {
            manifest_by_tensor_id.insert(tp.tensor_id, primary);
            manifest_by_storage_id
                .entry(tp.storage_id)
                .or_default()
                .push(primary);
            manifest_ordinal_by_tensor_id.insert(tp.tensor_id, tp.buffer_ordinal);
        }
        for (aux_plane, &aux_tensor) in tp.aux_planes.iter().zip(aux_planes.iter()) {
            if aux_plane.buffer_ordinal < bound_tensors.len() {
                bound_tensors[aux_plane.buffer_ordinal] = Some(aux_tensor);
            }
            if has_manifest {
                if let Some(aux_tid) = aux_plane.tensor_id {
                    manifest_by_tensor_id.insert(aux_tid, aux_tensor);
                    manifest_ordinal_by_tensor_id.insert(aux_tid, aux_plane.buffer_ordinal);
                }
                if let Some(aux_storage_id) = aux_plane.storage_id {
                    manifest_by_storage_id
                        .entry(aux_storage_id)
                        .or_default()
                        .push(aux_tensor);
                }
            }
        }
        let mut planes_vec = Vec::with_capacity(1 + aux_planes.len());
        planes_vec.push(primary);
        planes_vec.extend(aux_planes.iter().copied());
        manifest_planes_by_tensor_id.insert(tp.tensor_id, planes_vec);
        tensor_by_name.insert(tp.name.as_str(), (primary, primary_cert));
    }

    // 2a. Iteratively solve composite symbolic extents (e.g. `C - 1 + T`, `2 * CH`,
    // `H * D`) once direct tensor extents and scalars are bound.
    let mut extent_eqs = Vec::new();
    for tp in &layout.tensor_params {
        for (axis, sym_ext) in tp.extents.iter().enumerate() {
            if !matches!(sym_ext, SymExpr::Param(_)) {
                if let Some(&ext_i64) = tensor_extents_env.get(&(tp.tensor_id, axis)) {
                    // An incoming lease indexes its own record in a shared
                    // allocation. Its lowered one-record view is a minimum,
                    // while a direct ring or a payload has an exact shape.
                    let lease_header = matches!(
                        tp.source,
                        DispatchTensorSource::Ring { projection: RingProjection::LeaseHeader, .. }
                    );
                    extent_eqs.push((sym_ext, ext_i64, lease_header));
                }
            }
        }
    }
    shape::solve(entry_name, &mut val_env, &tensor_extents_env, extent_eqs,
        &layout.inferred_dim_params, &layout.elided_dim_vals, supplied_dims.then_some(&arg_map))?;

    // Every specialization, including a measured, cached or captured one,
    // must satisfy its checked domain before allocating results or issuing.
    layout.check_domains(&val_env)?;

    // A workflow must reject invalid external scalars before any preceding
    // move commits. Measurement and issue see the same resolved bounds.
    for sp in &layout.scalar_params {
        if let DispatchScalarSource::Refined(kind, bound) = &sp.source {
            let value = eval_sym_expr(bound, &val_env, &tensor_extents_env)?;
            let bound = u64::try_from(value).map_err(|_| DispatchError::SymEval(format!(
                "negative bound {value} for parameter `{}`", sp.name
            )))?;
            kind.check_word(raw_param_words[&sp.val_id], bound)
                .map_err(|error| DispatchError::CertValidation {
                    entry: entry_name.to_owned(), param: sp.name.clone(), error,
                })?;
        }
    }

    // Results consume solved dimensions. A caller-provided tensor cannot
    // change result shape or supply missing evidence for input dimensions.
    destinations.bind(
        device, layout, args, &arg_map, &val_env, &mut tensor_extents_env,
        |tp, tensor| {
            bound_tensors[tp.buffer_ordinal] = Some(tensor);
            manifest_by_tensor_id.insert(tp.tensor_id, tensor);
            manifest_by_storage_id.entry(tp.storage_id).or_default().push(tensor);
            manifest_planes_by_tensor_id.insert(tp.tensor_id, vec![tensor]);
            manifest_ordinal_by_tensor_id.insert(tp.tensor_id, tp.buffer_ordinal);
            tensor_by_name.insert(tp.name.as_str(), (tensor, None));
        },
    )?;
    // Standalone calls have no graph-level ownership checks. Every moved
    // input and every physical return must also be exclusive inside a graph.
    let exclusive = |i: usize| layout.tensor_params[i].source.exclusive(standalone);
    let count = layout.tensor_params.len();
    if (0..count).any(exclusive) {
        use crate::api::tensor::{exclusive_pairs, Reaching};
        for (a, b) in exclusive_pairs(count, exclusive) {
            let lhs = &layout.tensor_params[a];
            let rhs = &layout.tensor_params[b];
            if measuring && (bound_tensors[lhs.buffer_ordinal].is_none()
                || bound_tensors[rhs.buffer_ordinal].is_none())
            {
                continue;
            }
            for left in &manifest_planes_by_tensor_id[&lhs.tensor_id] {
                let reach = Reaching::new(left);
                for right in &manifest_planes_by_tensor_id[&rhs.tensor_id] {
                    if reach.meets(0..left.byte_len(), &Reaching::new(right), 0..right.byte_len()) {
                        return Err(DispatchError::CertValidation {
                            entry: entry_name.to_owned(),
                            param: format!("{} / {}", lhs.name, rhs.name),
                            error: CertValidationError::BufferByteOverlap {
                                allocation_id: left.allocation().identity(),
                            },
                        });
                    }
                }
            }
        }
    }

    if measuring {
        return Ok(BoundLaunchEnv {
            val_env, raw_param_words, scalar_u64_by_name, bound_tensors, tensor_by_name,
            tensor_extents_env, manifest_hazard_pins: Vec::new(),
            manifest_weight_proofs: Vec::new(), manifest_verified_f16_ordinals: HashSet::new(),
            manifest_warm_obligations: Vec::new(),
        });
    }

    // 2d. Unified fail-closed manifest validation across cold compile, cache
    //     hit, AND graph replay paths (enforcing every `ProofObligation` and
    //     `BindRequirement` under `ExecutionHazardPin`s).
    let mut manifest_hazard_pins: Vec<ExecutionHazardPin> = Vec::new();
    let mut manifest_weight_proofs: Vec<crate::storage::WeightProof> = Vec::new();
    let mut manifest_verified_f16_ordinals: HashSet<usize> = HashSet::new();
    let mut manifest_warm_obligations: Vec<WarmObligationCheck> = Vec::new();
    if let Some(ref manifest) = layout.manifest {
        let bound_manifest_tensors = BoundManifestTensors {
            by_tensor_id: manifest_by_tensor_id,
            by_storage_id: manifest_by_storage_id,
            planes_by_tensor_id: manifest_planes_by_tensor_id,
            ordinal_by_tensor_id: manifest_ordinal_by_tensor_id,
        };
        let bound_manifest_scalars = BoundManifestScalars {
            val_env: &val_env,
            tensor_extents_env: &tensor_extents_env,
        };
        validate_manifest_obligations_inner(
            entry_name,
            manifest,
            &bound_manifest_tensors,
            &bound_manifest_scalars,
            &layout.scratch_tensor_layouts,
            cache,
            Some(args),
            producer_overlay,
            Some(&mut manifest_hazard_pins),
            Some(&mut manifest_weight_proofs),
            Some(&mut manifest_verified_f16_ordinals),
            Some(&mut manifest_warm_obligations),
        )?;
    } else {
        // Legacy fallback when a synthetic `DispatchLayout` has `manifest: None`.
        for (sym_ext, max_cap) in &layout.specialized_extent_bounds {
            let actual = eval_sym_expr(sym_ext, &val_env, &tensor_extents_env)?;
            if actual < 0 || actual > i64::from(*max_cap) {
                return Err(DispatchError::SymEval(format!(
                    "specialized extent bound violated for `{entry_name}`: runtime extent {actual} exceeds compiled cap {max_cap}"
                )));
            }
        }
    }

    Ok(BoundLaunchEnv {
        val_env,
        raw_param_words,
        scalar_u64_by_name,
        bound_tensors,
        tensor_by_name,
        tensor_extents_env,
        manifest_hazard_pins,
        manifest_weight_proofs,
        manifest_verified_f16_ordinals,
        manifest_warm_obligations,
    })
}

/// Pure requirements pass for one formed kernel invocation:
/// evaluates all tensor/scalar bindings, discharges all bind obligations, packs
/// ABI parameter words, resolves launch grids, and computes exact internal
/// scratch ordinals and 256-byte-padded sizes — performing **ZERO** device
/// scratch allocations.
pub(crate) fn prepare_launch_unbound<'a>(
    device: &Arc<DeviceInner>,
    formed: &'a FormedCompiledKernel,
    args: &DispatchArgs<'_>,
    producer_overlay: Option<StepProducerOverlayView<'_>>,
) -> Result<UnboundPreparedLaunch<'a>, DispatchError> {
    prepare_launch_destinations(
        device, KernelPin::Step(formed), args, producer_overlay, Destinations::Provided,
    )
}

/// Step actions selected from their actual bindings own the executable.
pub(super) fn prepare_launch_unbound_owned(
    device: &Arc<DeviceInner>,
    formed: Arc<FormedCompiledKernel>,
    args: &DispatchArgs<'_>,
    producer_overlay: Option<StepProducerOverlayView<'_>>,
) -> Result<UnboundPreparedLaunch<'static>, DispatchError> {
    prepare_launch_destinations(
        device, KernelPin::Batch(formed), args, producer_overlay, Destinations::Provided,
    )
}

fn prepare_launch_destinations<'a>(
    device: &Arc<DeviceInner>,
    selection: KernelPin<'a>,
    args: &DispatchArgs<'_>,
    producer_overlay: Option<StepProducerOverlayView<'_>>,
    destinations: Destinations<'_>,
) -> Result<UnboundPreparedLaunch<'a>, DispatchError> {
    let formed = selection.formed();
    let prepared = formed.prepared();
    let layout = prepared.dispatch_layout();
    let cache = prepared.index_cache();
    let entry_name = prepared.entry_name();
    let mut ring_pins = Vec::new();
    let BoundLaunchEnv {
        val_env,
        raw_param_words,
        scalar_u64_by_name,
        bound_tensors,
        tensor_by_name,
        tensor_extents_env,
        manifest_hazard_pins,
        manifest_weight_proofs,
        manifest_verified_f16_ordinals,
        manifest_warm_obligations,
    } = bind_launch_env_with_cache(
        device,
        entry_name,
        layout,
        prepared.channel_abis(),
        args,
        &mut ring_pins,
        cache,
        producer_overlay,
        destinations,
    )?;

    // 3. Discharge all post-monomorphization BindObligations via ValidatedIndexCache.
    let mut hazard_pins: Vec<ExecutionHazardPin> = manifest_hazard_pins;
    let mut weight_proofs = manifest_weight_proofs;
    let mut warm_obligations: Option<Vec<WarmObligationCheck>> = Some(manifest_warm_obligations);
    let seq = QueueSeq::reserve(device.device_id(), 0);

    for ob in &layout.obligations {
        match ob {
            ObligationTemplate::IndexBounds {
                param_name,
                bound,
                absent_sentinel,
                present_indices: expected,
            } => {
                let bound_val = eval_sym_expr(bound, &val_env, &tensor_extents_env)?;
                if bound_val < 0 {
                    return Err(DispatchError::SymEval(format!(
                        "negative IndexBounds bound {bound_val} for ({entry_name}, {param_name})"
                    )));
                }
                let bound_u64 = bound_val as u64;
                if let Some(&(tensor, cert)) = tensor_by_name.get(param_name.as_str()) {
                    let geom = tensor_geometry(tensor);
                    let resolved = ResolvedObligation::IndexBounds {
                        bound: bound_u64,
                        absent_sentinel: *absent_sentinel,
                    };
                    if expected.is_none()
                        && cert.is_none()
                        && producer_overlay.is_some_and(|ov| ov.satisfies(&geom, &resolved))
                    {
                        continue;
                    }
                    let overwritten_in_step =
                        producer_overlay.is_some_and(|ov| ov.overlaps_written(&geom));
                    if let Some(cert) = cert {
                        let snapshot = InputGenSnapshot {
                            write_gen: cache.current_write_gen(geom.allocation_id),
                            geometry: geom,
                        };
                        let key = ObligationKey::from_resolved(&resolved);
                        let guard = cache
                            .bind_consumer_cert(cert, &[snapshot], key, seq)
                            .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                        if let Some(n) = expected {
                            if overwritten_in_step || present_indices(cache, tensor) != Some(*n) {
                                return Err(DispatchError::SymEval(format!(
                                    "{entry_name}.{param_name} requires {n} present indices"
                                )));
                            }
                        }
                        warm_obligations = None;
                        hazard_pins.push(guard.handoff_to_execution_hazard());
                    } else {
                        let check = WarmObligationCheck::IndexBounds {
                            entry_name: entry_name.to_owned(),
                            param_name: param_name.clone(),
                            tensor: Arc::downgrade(tensor),
                            resolved,
                            expected_present: *expected,
                            overwritten_in_step,
                        };
                        let alive = check.discharge(cache, &mut hazard_pins, &mut weight_proofs)?;
                        debug_assert!(alive, "strong tensor held in prepare_launch_destinations");
                        if let Some(ref mut warm) = warm_obligations {
                            warm.push(check);
                        }
                    }
                } else {
                    return Err(DispatchError::MissingArg {
                        param: param_name.clone(),
                    });
                }
            }
            ObligationTemplate::RangeBounds { param_name, bound } => {
                let bound_val = eval_sym_expr(bound, &val_env, &tensor_extents_env)?;
                let bound_val = u64::try_from(bound_val).map_err(|_| {
                    DispatchError::SymEval(format!(
                        "negative RangeBounds bound {bound_val} for ({entry_name}, {param_name})"
                    ))
                })?;
                let &(tensor, cert) =
                    tensor_by_name
                        .get(param_name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: param_name.clone(),
                        })?;
                let geom = tensor_geometry(tensor);
                let resolved = ResolvedObligation::RangeBounds { bound: bound_val };
                if cert.is_none()
                    && producer_overlay.is_some_and(|ov| ov.satisfies(&geom, &resolved))
                {
                    continue;
                }
                let overwritten_in_step =
                    producer_overlay.is_some_and(|ov| ov.overlaps_written(&geom));
                if let Some(cert) = cert {
                    let snapshot = InputGenSnapshot {
                        write_gen: cache.current_write_gen(geom.allocation_id),
                        geometry: geom,
                    };
                    let key = ObligationKey::from_resolved(&resolved);
                    let guard = cache
                        .bind_consumer_cert(cert, &[snapshot], key, seq)
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    warm_obligations = None;
                    hazard_pins.push(guard.handoff_to_execution_hazard());
                } else {
                    let check = WarmObligationCheck::RangeBounds {
                        entry_name: entry_name.to_owned(),
                        param_name: param_name.clone(),
                        tensor: Arc::downgrade(tensor),
                        resolved,
                        overwritten_in_step,
                    };
                    let alive = check.discharge(cache, &mut hazard_pins, &mut weight_proofs)?;
                    debug_assert!(alive, "strong tensor held in prepare_launch_destinations");
                    if let Some(ref mut warm) = warm_obligations {
                        warm.push(check);
                    }
                }
            }
            ObligationTemplate::SegmentDisjoint { param_name, bound } => {
                let &(tensor, cert) =
                    tensor_by_name
                        .get(param_name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: param_name.clone(),
                        })?;
                let bound_val = eval_sym_expr(bound, &val_env, &tensor_extents_env)? as u64;
                let resolved = ResolvedObligation::SegmentDisjoint { bound: bound_val };
                if let Some(cert) = cert {
                    let geom = tensor_geometry(tensor);
                    let snapshot = InputGenSnapshot {
                        write_gen: cache.current_write_gen(geom.allocation_id),
                        geometry: geom,
                    };
                    let key = ObligationKey::from_resolved(&resolved);
                    let guard = cache
                        .bind_consumer_cert(cert, &[snapshot], key, seq)
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    warm_obligations = None;
                    hazard_pins.push(guard.handoff_to_execution_hazard());
                } else {
                    let check = WarmObligationCheck::SegmentDisjoint {
                        entry_name: entry_name.to_owned(),
                        param_name: param_name.clone(),
                        tensor: Arc::downgrade(tensor),
                        resolved,
                    };
                    let alive = check.discharge(cache, &mut hazard_pins, &mut weight_proofs)?;
                    debug_assert!(alive, "strong tensor held in prepare_launch_destinations");
                    if let Some(ref mut warm) = warm_obligations {
                        warm.push(check);
                    }
                }
            }
            ObligationTemplate::UniqueIndex {
                param_name,
                bound,
                ignore_absent_sentinel,
            } => {
                let &(tensor, cert) =
                    tensor_by_name
                        .get(param_name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: param_name.clone(),
                        })?;
                let bound_val = eval_sym_expr(bound, &val_env, &tensor_extents_env)? as u64;
                let resolved = ResolvedObligation::UniqueIndex {
                    bound: bound_val,
                    ignore_absent_sentinel: *ignore_absent_sentinel,
                };
                if let Some(cert) = cert {
                    let geom = tensor_geometry(tensor);
                    let snapshot = InputGenSnapshot {
                        write_gen: cache.current_write_gen(geom.allocation_id),
                        geometry: geom,
                    };
                    let key = ObligationKey::from_resolved(&resolved);
                    let guard = cache
                        .bind_consumer_cert(cert, &[snapshot], key, seq)
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    warm_obligations = None;
                    hazard_pins.push(guard.handoff_to_execution_hazard());
                } else {
                    let check = WarmObligationCheck::UniqueIndex {
                        entry_name: entry_name.to_owned(),
                        param_name: param_name.clone(),
                        tensor: Arc::downgrade(tensor),
                        resolved,
                    };
                    let alive = check.discharge(cache, &mut hazard_pins, &mut weight_proofs)?;
                    debug_assert!(alive, "strong tensor held in prepare_launch_destinations");
                    if let Some(ref mut warm) = warm_obligations {
                        warm.push(check);
                    }
                }
            }
            ObligationTemplate::IndexValueDisjoint {
                lhs_name,
                rhs_name,
                allow_same_index,
            } => {
                let &(lhs, lhs_cert) =
                    tensor_by_name
                        .get(lhs_name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: lhs_name.clone(),
                        })?;
                let &(rhs, _) =
                    tensor_by_name
                        .get(rhs_name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: rhs_name.clone(),
                        })?;
                let resolved = ResolvedObligation::IndexValueDisjoint {
                    allow_same_index: *allow_same_index,
                };
                if let Some(cert) = lhs_cert {
                    let pair_name = format!("{lhs_name},{rhs_name}");
                    let lhs_geom = tensor_geometry(lhs);
                    let rhs_geom = tensor_geometry(rhs);
                    let snapshots = [
                        InputGenSnapshot {
                            write_gen: cache.current_write_gen(lhs_geom.allocation_id),
                            geometry: lhs_geom,
                        },
                        InputGenSnapshot {
                            write_gen: cache.current_write_gen(rhs_geom.allocation_id),
                            geometry: rhs_geom,
                        },
                    ];
                    let key = ObligationKey::from_resolved(&resolved);
                    let guard = cache
                        .bind_consumer_cert(cert, &snapshots, key, seq)
                        .map_err(|e| map_cert_err(entry_name, &pair_name, e))?;
                    warm_obligations = None;
                    hazard_pins.push(guard.handoff_to_execution_hazard());
                } else {
                    let check = WarmObligationCheck::IndexValueDisjoint {
                        entry_name: entry_name.to_owned(),
                        lhs_name: lhs_name.clone(),
                        rhs_name: rhs_name.clone(),
                        lhs: Arc::downgrade(lhs),
                        rhs: Arc::downgrade(rhs),
                        resolved,
                    };
                    let alive = check.discharge(cache, &mut hazard_pins, &mut weight_proofs)?;
                    debug_assert!(alive, "strong tensor held in prepare_launch_destinations");
                    if let Some(ref mut warm) = warm_obligations {
                        warm.push(check);
                    }
                }
            }
            ObligationTemplate::BufferByteDisjoint {
                lhs_name,
                rhs_name,
                granule_bytes,
            } => {
                let &(lhs, _) =
                    tensor_by_name
                        .get(lhs_name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: lhs_name.clone(),
                        })?;
                let &(rhs, _) =
                    tensor_by_name
                        .get(rhs_name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: rhs_name.clone(),
                        })?;
                validate_buffer_byte_disjoint(
                    &tensor_geometry(lhs),
                    &tensor_geometry(rhs),
                    *granule_bytes,
                )
                .map_err(|error| DispatchError::CertValidation {
                    entry: entry_name.to_owned(),
                    param: format!("{lhs_name},{rhs_name}"),
                    error,
                })?;
            }
            ObligationTemplate::ScalarPositive { param_name } => {
                let &val = scalar_u64_by_name
                    .get(param_name.as_str())
                    .ok_or_else(|| DispatchError::MissingArg {
                        param: param_name.clone(),
                    })?;
                validate_scalar_positive(val).map_err(|error| DispatchError::CertValidation {
                    entry: entry_name.to_owned(),
                    param: param_name.clone(),
                    error,
                })?;
            }
            ObligationTemplate::SelectionCapacity {
                span_names,
                block_rows_name,
                bitmap_bits,
            } => {
                let &block_rows = scalar_u64_by_name
                    .get(block_rows_name.as_str())
                    .ok_or_else(|| DispatchError::MissingArg {
                        param: block_rows_name.clone(),
                    })?;
                let bits = eval_sym_expr(bitmap_bits, &val_env, &tensor_extents_env)? as u64;
                let mut span_tensors = Vec::with_capacity(span_names.len());
                for name in span_names {
                    let &(tensor, _) = tensor_by_name.get(name.as_str()).ok_or_else(|| {
                        DispatchError::MissingArg {
                            param: name.clone(),
                        }
                    })?;
                    span_tensors.push(Arc::downgrade(tensor));
                }
                let resolved = ResolvedObligation::SelectionCapacity {
                    block_rows,
                    bitmap_bits: bits,
                };
                let check = WarmObligationCheck::SelectionCapacity {
                    entry_name: entry_name.to_owned(),
                    block_rows_name: block_rows_name.clone(),
                    span_names: span_names.clone(),
                    span_tensors,
                    resolved,
                };
                let alive = check.discharge(cache, &mut hazard_pins, &mut weight_proofs)?;
                debug_assert!(alive, "strong tensor held in prepare_launch_destinations");
                if let Some(ref mut warm) = warm_obligations {
                    warm.push(check);
                }
            }
            ObligationTemplate::NicheEnumValid {
                param_name,
                valid_ranges,
            } => {
                let &(tensor, cert) =
                    tensor_by_name
                        .get(param_name.as_str())
                        .ok_or_else(|| DispatchError::MissingArg {
                            param: param_name.clone(),
                        })?;
                let mut ranges = Vec::with_capacity(valid_ranges.len());
                for (lo, hi) in valid_ranges {
                    let lo_i = eval_sym_expr(lo, &val_env, &tensor_extents_env)?;
                    let hi_i = eval_sym_expr(hi, &val_env, &tensor_extents_env)?;
                    if lo_i <= hi_i && lo_i >= 0 {
                        ranges.push((lo_i as u64, hi_i as u64));
                    }
                }
                let geom = tensor_geometry(tensor);
                let resolved = ResolvedObligation::NicheEnumValid {
                    valid_ranges: ranges,
                };
                if cert.is_none()
                    && producer_overlay.is_some_and(|ov| ov.satisfies(&geom, &resolved))
                {
                    continue;
                }
                let overwritten_in_step =
                    producer_overlay.is_some_and(|ov| ov.overlaps_written(&geom));
                if let Some(cert) = cert {
                    let snapshot = InputGenSnapshot {
                        write_gen: cache.current_write_gen(geom.allocation_id),
                        geometry: geom,
                    };
                    let key = ObligationKey::from_resolved(&resolved);
                    let guard = cache
                        .bind_consumer_cert(cert, &[snapshot], key, seq)
                        .map_err(|e| map_cert_err(entry_name, param_name, e))?;
                    warm_obligations = None;
                    hazard_pins.push(guard.handoff_to_execution_hazard());
                } else {
                    let check = WarmObligationCheck::NicheEnumValid {
                        entry_name: entry_name.to_owned(),
                        param_name: param_name.clone(),
                        tensor: Arc::downgrade(tensor),
                        resolved,
                        overwritten_in_step,
                    };
                    let alive = check.discharge(cache, &mut hazard_pins, &mut weight_proofs)?;
                    debug_assert!(alive, "strong tensor held in prepare_launch_destinations");
                    if let Some(ref mut warm) = warm_obligations {
                        warm.push(check);
                    }
                }
            }
        }
    }

    // 3b. Discharge any remaining legacy `BindRequirement::DecodedWeightFitsF16`
    //     buffer ordinals not already verified and pinned by
    //     `validate_manifest_obligations` inside `bind_launch_env_with_cache`.
    let remaining_f16_ords: Vec<usize> = layout
        .decoded_weight_fits_f16_buffers
        .iter()
        .copied()
        .filter(|ord| !manifest_verified_f16_ordinals.contains(ord))
        .collect();
    if !remaining_f16_ords.is_empty() {
        let mut f16_ords = remaining_f16_ords;
        f16_ords.sort_by_key(|&ord| {
            bound_tensors
                .get(ord)
                .and_then(|t| *t)
                .map_or(u64::MAX, |t| t.allocation().identity())
        });
        for ord in f16_ords {
            let Some(tensor) = bound_tensors.get(ord).and_then(|t| *t) else {
                return Err(DispatchError::Execution(
                    ExecutionError::SubmissionFailed(format!(
                        "Seismic entry `{entry_name}` requires DecodedWeightFitsF16 on missing buffer ordinal {ord}",
                    )),
                ));
            };
            if is_tensor_mutated_in_args(tensor, args) {
                return Err(DispatchError::Execution(
                    ExecutionError::SubmissionFailed(format!(
                        "Seismic entry `{entry_name}` cannot certify DecodedWeightFitsF16 on buffer ordinal {ord}: weight view is mutated by the same call",
                    )),
                ));
            }
            let geom = tensor_geometry(tensor);
            if producer_overlay.is_some_and(|ov| ov.overlaps_written(&geom)) {
                return Err(DispatchError::Execution(
                    ExecutionError::SubmissionFailed(format!(
                        "Seismic entry `{entry_name}` cannot certify DecodedWeightFitsF16 on buffer ordinal {ord}: weight view is mutated earlier in the same step",
                    )),
                ));
            }
            let pin_guard = cache
                .pin_allocation(geom.allocation_id)
                .map_err(DispatchError::Cert)?;
            let proof = tensor.verify_weight(crate::storage::WeightRequirement::DecodedWeightFitsF16).map_err(|err| {
                DispatchError::Execution(ExecutionError::SubmissionFailed(format!(
                    "Seismic entry `{entry_name}` failed DecodedWeightFitsF16 on buffer ordinal {ord}: {err}",
                )))
            })?;
            hazard_pins.push(pin_guard.handoff_to_execution_hazard());
            weight_proofs.push(proof);
            if let Some(ref mut warm) = warm_obligations {
                warm.push(WarmObligationCheck::Weight {
                    entry_name: entry_name.to_owned(),
                    allocation_id: geom.allocation_id,
                    tensor: Arc::downgrade(tensor),
                    requirement: crate::storage::WeightRequirement::DecodedWeightFitsF16,
                });
            }
        }
    }

    let words = pack_launch_words(entry_name, layout, &val_env, &tensor_extents_env,
        &raw_param_words, &scalar_u64_by_name)?;

    // 5. Pure scratch requirements pass: evaluate scratch workspace and any
    //    dedicated non-workspace scratch buffer sizes without allocating.
    let (scratch_ordinals, scratch_slots, scratch_padded_bytes) =
        eval_scratch_requirements(layout, &val_env, &tensor_extents_env)?;

    // Assemble ordered `Option<(Arc<Allocation>, byte_offset)>` slots for every
    // ABI buffer ordinal (caller tensors bound now; scratch ordinals left `None`
    // until `UnboundPreparedLaunch::bind_scratch` runs after placement + admission).
    let mut buffer_bindings: Vec<Option<(Arc<Allocation>, u64)>> =
        Vec::with_capacity(layout.buffer_count);
    for (ord, maybe_tensor) in bound_tensors.iter().enumerate() {
        if let Some(tensor) = maybe_tensor {
            buffer_bindings.push(Some((Arc::clone(tensor.allocation()), tensor.byte_offset())));
        } else if scratch_ordinals.contains_key(&ord) {
            buffer_bindings.push(None);
        } else {
            return Err(DispatchError::SymEval(format!(
                "unbound buffer ordinal {ord} in DirectLaunchAbi"
            )));
        }
    }

    let launches = resolve_launches(entry_name, layout, &val_env, &tensor_extents_env,
        &bound_tensors, prepared.artifact().target())?;
    #[cfg(not(target_os = "macos"))]
    let launches = vulkan::attention_windows(device, formed, layout, launches);

    // 7. Compute step-private planned GPU-producer facts (zero global cache
    // mutation until the enclosing step actually submits to the device).
    let mut written_ranges = Vec::new();
    let mut written_allocations: Vec<Arc<Allocation>> = Vec::new();
    let mut record_written = |tensor: &Arc<TensorInner>| {
        let r = WrittenByteRange::from_geometry(&tensor_geometry(tensor));
        if !written_ranges.contains(&r) {
            written_ranges.push(r);
        }
        let alloc = tensor.allocation();
        if !written_allocations
            .iter()
            .any(|a| a.identity() == alloc.identity())
        {
            written_allocations.push(Arc::clone(alloc));
        }
    };
    for (_, val) in &args.params {
        match val {
            BoundArg::Tensor {
                tensor,
                mutable: true,
                ..
            } => {
                record_written(tensor);
            }
            BoundArg::MultiPlaneTensor {
                planes,
                mutable: true,
            } => {
                for tensor in planes {
                    record_written(tensor);
                }
            }
            _ => {}
        }
    }
    for (tp, _) in layout.result_ports() {
        record_written(bound_tensors[tp.buffer_ordinal].expect("bound result destination"));
    }
    let mut planned_producer_certs = Vec::new();
    if !layout.produced_obligations.is_empty() {
        let digest: [u8; 32] = {
            use sha2::Digest;
            sha2::Sha256::digest(entry_name.as_bytes()).into()
        };
        let producer_entry: seismic_lang::ids::StableEntryId =
            postcard::from_bytes(&digest).expect("32-byte digest deserializes StableEntryId");
        for prod in &layout.produced_obligations {
            let (param_name, resolved) = match prod {
                ObligationTemplate::IndexBounds {
                    param_name,
                    bound,
                    absent_sentinel,
                    ..
                } => {
                    let b = eval_sym_expr(bound, &val_env, &tensor_extents_env)?;
                    if b < 0 {
                        return Err(DispatchError::SymEval(format!(
                            "negative produced IndexBounds bound {b} for ({entry_name}, {param_name})"
                        )));
                    }
                    (
                        param_name.as_str(),
                        ResolvedObligation::IndexBounds {
                            bound: b as u64,
                            absent_sentinel: *absent_sentinel,
                        },
                    )
                }
                ObligationTemplate::RangeBounds { param_name, bound } => {
                    let b = eval_sym_expr(bound, &val_env, &tensor_extents_env)?;
                    if b < 0 {
                        return Err(DispatchError::SymEval(format!(
                            "negative produced RangeBounds bound {b} for ({entry_name}, {param_name})"
                        )));
                    }
                    (
                        param_name.as_str(),
                        ResolvedObligation::RangeBounds { bound: b as u64 },
                    )
                }
                _ => continue,
            };
            let Some(&(tensor, _)) = tensor_by_name.get(param_name) else {
                continue;
            };
            let geom = tensor_geometry(tensor);
            planned_producer_certs.push(PlannedProducerCert {
                producer_entry,
                coverage: super::cert::WriteCoverageProof::FullDenseRange,
                geometry: geom,
                obligation: resolved,
            });
        }
    }

    let mut retained_tensors: Vec<Arc<TensorInner>> = Vec::with_capacity(bound_tensors.len());
    let mut seen_tensor_ptrs: HashSet<usize> = HashSet::with_capacity(bound_tensors.len());
    for maybe_t in &bound_tensors {
        if let Some(t) = maybe_t {
            let ptr = Arc::as_ptr(t) as usize;
            if seen_tensor_ptrs.insert(ptr) {
                retained_tensors.push(Arc::clone(t));
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    let vulkan_rings = if matches!(formed.route(), FormedCompiledRoute::Vulkan { .. })
        && layout.has_ring_actions()
    {
        VulkanRings::bind(layout, args, &val_env, &tensor_extents_env,
            &mut buffer_bindings, &mut retained_tensors, &mut written_allocations)?
    } else {
        VulkanRings::default()
    };
    Ok(UnboundPreparedLaunch {
        #[cfg(not(target_os = "macos"))]
        vulkan_rings,
        selection,
        launches,
        buffer_bindings,
        retained_tensors,
        words,
        hazard_pins,
        scratch_padded_bytes,
        scratch_slots,
        written_ranges,
        planned_producer_certs,
        weight_proofs,
        written_allocations,
        warm_obligations,
    })
}

struct StepTraceState {
    sequence: TraceSequence,
    sink: Arc<TraceSink>,
    encode_start: f64,
    labels: Vec<TracedLaunch>,
    entry_counts: HashMap<(String, usize), usize>,
    cpu_first_start: Option<f64>,
    cpu_last_end: Option<f64>,
    cpu_launch_intervals: Vec<Option<(f64, f64)>>,
    #[cfg(not(target_os = "macos"))]
    vulkan_launch_capacity: usize,
}

impl StepTraceState {
    fn new(sink: Arc<TraceSink>, encode_start: Option<f64>) -> Self {
        Self {
            sink,
            encode_start: encode_start.unwrap_or_else(host_seconds),
            sequence: TraceSequence::default(),
            labels: Vec::new(),
            entry_counts: HashMap::new(),
            cpu_first_start: None,
            cpu_last_end: None,
            cpu_launch_intervals: Vec::new(),
            #[cfg(not(target_os = "macos"))]
            vulkan_launch_capacity: 0,
        }
    }

    #[inline]
    fn push_launch(
        &mut self, call: &BoundKernel<'_>, launch: &PreparedKernelLaunch,
        groups: [u64; 3], device: &DeviceInner,
    ) {
        if self.sink.captures_sequence() {
            if let Some(formed) = call.formed {
                launch.record_identity(&mut self.sequence, formed, groups);
            }
        }
        if self.sink.detail() == TraceDetail::Launches {
            let mut label = launch.traced(call.entry_name, groups, &mut self.entry_counts);
            if let Some(formed) = call.formed {
                label.artifact = Some(formed.launch_keys()[launch.launch_index].as_str().to_owned());
                label.program = device.qualification.as_ref().map(|log| log.program(device, formed));
                label.algorithm = if formed.is_native() {
                    Some("authored".into())
                } else {
                    formed.prepared().launches().nth(launch.launch_index)
                        .and_then(|l| l.kernel().resolved_alternative())
                        .map(|a| a.physical_spec.id.clone())
                };
                label.work = TracedWork::extract(
                    formed.prepared(), launch, groups, device.device_physics(), call.words,
                );
            }
            self.labels.push(label);
        }
    }

    fn reset_segment(&mut self) {
        self.sequence = TraceSequence::default();
        self.labels.clear();
        self.entry_counts.clear();
        self.cpu_first_start = None;
        self.cpu_last_end = None;
        self.cpu_launch_intervals.clear();
        self.encode_start = host_seconds();
    }
}

#[cfg(not(target_os = "macos"))]
mod vulkan;
#[cfg(any(test, not(target_os = "macos")))]
mod slices;
#[cfg(not(target_os = "macos"))]
mod vulkan_rings;
#[cfg(not(target_os = "macos"))]
use vulkan_rings::VulkanRings;

/// Reusable scratch buffer for Vulkan `(&seismic_vulkan::Buffer, u64)` binding
/// slices, avoiding per-launch `Vec` heap allocations across a step.
///
/// The backing `Vec` is always cleared on scope exit (including early returns
/// and panics), so no erased `'static` reference can ever outlive the borrow of
/// the source `Allocation` slice.
#[cfg(not(target_os = "macos"))]
struct VulkanTypedScratch(Vec<(&'static seismic_vulkan::Buffer, u64)>);

#[cfg(not(target_os = "macos"))]
impl VulkanTypedScratch {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn with_bindings<'a, R>(
        &mut self,
        bindings: &'a [(Arc<Allocation>, u64)],
        f: impl FnOnce(&[(&'a seismic_vulkan::Buffer, u64)]) -> R,
    ) -> R {
        struct ClearOnDrop<'b>(&'b mut Vec<(&'static seismic_vulkan::Buffer, u64)>);
        impl Drop for ClearOnDrop<'_> {
            fn drop(&mut self) {
                self.0.clear();
            }
        }
        self.0.clear();
        self.0.reserve(bindings.len());
        let mut guard = ClearOnDrop(&mut self.0);
        for (alloc, off) in bindings {
            let buf: &'a seismic_vulkan::Buffer = crate::backends::vulkan_buffer(alloc);
            // SAFETY: `guard` clears `self.0` before `'a` ends (even on panic or
            // early return), and elements are only observed as `&'a Buffer` inside `f`.
            let erased: &'static seismic_vulkan::Buffer = unsafe { std::mem::transmute(buf) };
            guard.0.push((erased, *off));
        }
        // SAFETY: `(&'static Buffer, u64)` and `(&'a Buffer, u64)` differ only in
        // lifetime and therefore have identical layout; `'a` outlives the call to `f`.
        let slice: &[(&'a seismic_vulkan::Buffer, u64)] =
            unsafe { std::slice::from_raw_parts(guard.0.as_ptr().cast(), guard.0.len()) };
        f(slice)
    }
}

enum StepBatchBackend {
    Cpu {
        device: Arc<DeviceInner>,
        buf_addrs: Vec<u64>,
        executed_launches: usize,
    },
    #[cfg(target_os = "macos")]
    Metal {
        device: Arc<DeviceInner>,
        batch: Option<seismic_metal::DirectBatch>,
        word_bytes: Vec<u8>,
        encoded_launches: usize,
    },
    Cuda {
        device: Arc<DeviceInner>,
        batch: Option<seismic_cuda::direct::DirectBatch>,
        word_bytes: Vec<u8>,
        encoded_launches: usize,
        host_gated: bool,
    },
    #[cfg(not(target_os = "macos"))]
    Vulkan {
        device: Arc<DeviceInner>,
        batch: vulkan::Batches,
        word_bytes: Vec<u8>,
        typed_bufs: VulkanTypedScratch,
        encoded_launches: usize,
    },
}

#[cfg(target_os = "macos")]
fn open_metal_batch(
    service: &seismic_metal::MetalDevice,
    trace: Option<&StepTraceState>,
) -> Result<seismic_metal::DirectBatch, ExecutionError> {
    match trace {
        None => seismic_metal::DirectBatch::new(service),
        Some(t) if t.sink.detail() == TraceDetail::Launches => {
            seismic_metal::DirectBatch::timed(service, t.sink.metal_timestamps())
        }
        Some(_) => seismic_metal::DirectBatch::observed(service),
    }
}

fn open_cuda_batch(
    service: &seismic_cuda::Device,
    stream: seismic_cuda::NativeStream,
    trace: Option<&StepTraceState>,
) -> Result<seismic_cuda::direct::DirectBatch, ExecutionError> {
    match trace {
        None => seismic_cuda::direct::DirectBatch::unobserved(
            service,
            stream,
        ),
        Some(t) if t.sink.detail() == TraceDetail::Launches => {
            seismic_cuda::direct::DirectBatch::timed(service, stream)
        }
        Some(_) => {
            seismic_cuda::direct::DirectBatch::new(service, stream)
        }
    }
}

/// Merge physical aliases before taking host exclusion. Slab table entries,
/// lenders and aliased allocations all participate in the same submission.
pub(super) fn launch_access<'a>(
    tensors: &'a [Arc<TensorInner>],
    writes: &'a [Arc<Allocation>],
) -> impl Iterator<Item = (Arc<Allocation>, bool)> + 'a {
    tensors.iter().flat_map(move |tensor| {
        let write = writes.iter().any(|alloc| alloc.shares_access_with(tensor.allocation()));
        tensor.bound_allocations()
            .filter(move |alloc| write || !alloc.storage().read_only())
            .map(move |alloc| (alloc, write))
    })
}

/// Borrowed backend issue data. The live binding or the loaded archive owns
/// both the immutable formation and every buffer until the submission retires.
#[derive(Clone, Copy)]
struct BoundKernel<'a> {
    formed: Option<&'a FormedCompiledKernel>,
    checks: Option<&'a seismic_loop_ir::CheckLayout>,
    #[cfg(not(target_os = "macos"))]
    vulkan_rings: Option<&'a VulkanRings>,
    entry_name: &'a str,
    target: &'a seismic_operand::DeviceSpec,
    route: &'a FormedCompiledRoute,
    #[cfg(not(target_os = "macos"))]
    launch_keys: &'a [crate::artifacts::ArtifactKey],
    launches: &'a [PreparedKernelLaunch],
    buffer_bindings: &'a [(Arc<Allocation>, u64)],
    words: &'a [u64],
}

/// The last completed submission supplies the terminal fence if no suffix
/// follows. Earlier releases remain part of the step's physical issue count.
struct RetiredPrefix {
    last: BackendSubmission,
    submissions: usize,
    checked: bool,
}

/// Step-scoped backend batch encoder that encodes all kernel nodes in a
/// [`super::step_graph::ComposedStepGraph`] into one or more ordered command buffers (Metal/Vulkan),
/// a single compute stream batch (CUDA), or a zero-allocation sequential loop (CPU)
/// without per-node `.wait()` synchronization.
pub(super) struct StepBatchEncoder<'d> {
    device: &'d Arc<DeviceInner>,
    issue: Option<LaunchIssue<'d>>,
    backend: StepBatchBackend,
    trace: Option<StepTraceState>,
    prefix: Option<RetiredPrefix>,
    fill: bool,
}

/// Whether a submission on `queue` must yield outside allocation permits and
/// `device.native.order` to a pending CUDA `Context::changing_memory()`
/// operation. Only host-gated `NativeQueue::Compute` work yields; ordinary
/// compute launches and `NativeQueue::Fill` answerers must never stall behind
/// a writer waiting on an already-active host-gated flight.
#[inline]
fn should_yield_cuda_changing_memory(queue: NativeQueue, host_gated: bool) -> bool {
    queue == NativeQueue::Compute && host_gated
}

/// Yield outside allocation permits and `device.native.order` whenever a
/// background CUDA `Context::changing_memory()` operation is waiting or active.
/// Single lock-free atomic load on the uncontended hot path.
#[inline]
pub(super) fn yield_cuda_changing_memory(device: &DeviceInner) {
    if let OpenedKind::Cuda(opened) = &device.kind {
        if opened.service().has_changing_memory_pending() {
            opened.service().wait_for_changing_memory();
        }
    }
}

/// Enforce `native.order < memory_gate` writer priority before taking
/// `QueueIssue` (allocation permits + `device.native.order`): host-gated
/// `NativeQueue::Compute` work yields via `wait_changing_memory` BEFORE
/// `acquire_issue`, while `NativeQueue::Fill` and ordinary compute work
/// proceed directly without yielding.
#[inline]
pub(super) fn acquire_after_changing_memory_yield<I, E>(
    queue: NativeQueue,
    host_gated: bool,
    wait_changing_memory: impl FnOnce(),
    acquire_issue: impl FnOnce() -> Result<I, E>,
) -> Result<I, E> {
    if should_yield_cuda_changing_memory(queue, host_gated) {
        wait_changing_memory();
    }
    acquire_issue()
}

/// Acquire the native queue first. A checked batch needs a host answer
/// between launches, so it cannot queue behind a gate that the submitting
/// thread might need to resolve. Keep that exclusion until the last decision.
struct LaunchIssue<'d> {
    _drain: Option<seismic_cuda::HostGatedDrainGuard<'d>>,
    queue: QueueIssue<'d>,
}

impl<'d> LaunchIssue<'d> {
    fn acquire(
        device: &'d DeviceInner,
        queue: NativeQueue,
        access: &[(Arc<Allocation>, bool)],
        checked: bool,
        host_gated: bool,
    ) -> Result<Self, ExecutionError> {
        let queue = acquire_after_changing_memory_yield(
            queue,
            host_gated,
            || yield_cuda_changing_memory(device),
            || QueueIssue::acquire(device, queue, access),
        )?;
        let drain = match &device.kind {
            OpenedKind::Cuda(cuda) if checked => {
                Some(cuda.service().try_drain_host_gated_flights()?.ok_or_else(||
                    ExecutionError::SubmissionFailed(
                        "checked CUDA launch conflicts with a host gate or memory change".into(),
                    )
                )?)
            }
            _ => None,
        };
        Ok(Self { _drain: drain, queue })
    }

    // A host decision can fail after submitting a prefix. Close access
    // before dropping any permit, even if the remaining batch is empty.
    fn quarantine_unfenced(&self, error: &DispatchError) {
        if let DispatchError::Execution(e) = error {
            if e.is_unfenced() {
                self.queue.quarantine(e);
            }
        }
    }

    fn publish(self, fence: &Arc<dyn DeviceCompletion>) {
        // Checked decisions are complete. Never retire displaced graph
        // owners under our own exclusive CUDA memory-change permit.
        drop(self._drain);
        self.queue.publish(fence);
    }
}

impl<'d> StepBatchEncoder<'d> {
    pub(super) fn mark_cuda_host_gated(&mut self) {
        if !self.fill {
            if let StepBatchBackend::Cuda { host_gated, .. } = &mut self.backend {
                *host_gated = true;
            }
        }
    }

    pub(super) fn begin_segment(
        &mut self,
        access: &[(Arc<Allocation>, bool)],
        checked: bool,
        host_gated: bool,
    ) -> Result<(), ExecutionError> {
        assert!(self.issue.is_none(), "a new segment must follow retirement of its predecessor");
        let issue = LaunchIssue::acquire(self.device, NativeQueue::Compute, access, checked, host_gated)?;
        if host_gated {
            self.mark_cuda_host_gated();
        }
        self.follow_prior_uses(&issue.queue.after)?;
        self.issue = Some(issue);
        Ok(())
    }

    /// Synchronous CPU work ends inside encode. Release its permits before a
    /// host callback or an indirect-grid read can touch the same allocation.
    pub(super) fn end_synchronous_segment(&mut self) {
        if !self.has_pending_gpu_work() {
            if let Some(issue) = self.issue.take() {
                issue.queue.invalidate_writes();
            }
        }
    }

    /// Commit the current step segment, publishing its physical fence to the
    /// exact same allocation groups as direct dispatch and captured graphs.
    pub(super) fn commit_segment(mut self) -> Result<(Arc<dyn DeviceCompletion>, usize), DispatchError> {
        let issue = self.issue.take();
        let retired = self.prefix.as_ref().map_or(0, |prefix| prefix.submissions);
        let has_suffix = self.has_pending_gpu_work();
        match self.commit() {
            Ok((submission, did_submit)) => {
                let count = if retired != 0 && !has_suffix {
                    retired
                } else {
                    retired + submission.queue_submission_count().max(usize::from(did_submit))
                };
                let (fence, _) = submission.into_fence(None);
                if let Some(issue) = issue {
                    if did_submit { issue.publish(&fence); }
                }
                Ok((fence, count))
            }
            Err(error) => {
                if let Some(issue) = issue {
                    issue.queue.invalidate_writes();
                    issue.quarantine_unfenced(&error);
                }
                Err(error)
            }
        }
    }

    /// Open the device's independent fill stream before any cross-queue
    /// dependency is encoded. Every following launch shares this batch.
    fn begin_fill(&mut self, wait: Option<&TransferSync>) -> Result<(), ExecutionError> {
        let StepBatchBackend::Cuda { device, batch, .. } = &mut self.backend else {
            return Err(ExecutionError::SubmissionFailed(
                "kernel fill dispatch requires a CUDA fill stream".into(),
            ));
        };
        let OpenedKind::Cuda(opened) = &device.kind else {
            unreachable!("CUDA batch owns a CUDA device")
        };
        let mut fill = open_cuda_batch(
            opened.service(), seismic_cuda::NativeStream::Fill, self.trace.as_ref(),
        )?;
        if let Some(wait) = wait {
            wait.validate_for_device(device)?;
            let event = wait.cuda_event().expect("validated CUDA transfer has an event");
            fill.follow_event(&event)?;
        }
        *batch = Some(fill);
        self.fill = true;
        Ok(())
    }

    /// Wait on preceding fill work in the compute batch when the producer
    /// exposes a device event. A host-gated producer must end before encoding.
    pub(super) fn follow_prior_uses(
        &mut self,
        after: &[Arc<dyn DeviceCompletion>],
    ) -> Result<(), ExecutionError> {
        for fence in after {
            match (&mut self.backend, fence.native().map(|r| r.committed())) {
                (StepBatchBackend::Cuda { device, batch, .. }, Some(Committed::Cuda(previous))) => {
                    let OpenedKind::Cuda(opened) = &device.kind else {
                        unreachable!("CUDA batch owns a CUDA device")
                    };
                    let batch = match batch {
                        Some(b) => b,
                        None => batch.insert(open_cuda_batch(opened.service(), seismic_cuda::NativeStream::Compute, self.trace.as_ref())?),
                    };
                    batch.follow(previous)?;
                }
                #[cfg(not(target_os = "macos"))]
                (StepBatchBackend::Vulkan { batch, .. }, _) => {
                    if let Some(wait) = fence.ready_vulkan_wait() {
                        batch.follow(wait);
                    } else {
                        fence.ended()?;
                    }
                }
                _ => fence.ended()?,
            }
        }
        Ok(())
    }

    /// Open a step-scoped batch encoder for `device`. Backend command buffers
    /// are created lazily on first encoded launch so empty/skipped steps incur
    /// zero GPU submission overhead.
    pub(crate) fn new(
        device: &'d Arc<DeviceInner>,
        trace: Option<Arc<TraceSink>>,
        encode_start: Option<f64>,
    ) -> Self {
        let backend = match &device.kind {
            OpenedKind::Cpu(_) => StepBatchBackend::Cpu {
                device: Arc::clone(device),
                buf_addrs: Vec::new(),
                executed_launches: 0,
            },
            #[cfg(target_os = "macos")]
            OpenedKind::Metal(_) => StepBatchBackend::Metal {
                device: Arc::clone(device),
                batch: None,
                word_bytes: Vec::new(),
                encoded_launches: 0,
            },
            OpenedKind::Cuda(_) => StepBatchBackend::Cuda {
                device: Arc::clone(device),
                batch: None,
                word_bytes: Vec::new(),
                encoded_launches: 0,
                host_gated: false,
            },
            #[cfg(not(target_os = "macos"))]
            OpenedKind::Vulkan(_) => StepBatchBackend::Vulkan {
                device: Arc::clone(device),
                batch: vulkan::Batches::default(),
                word_bytes: Vec::new(),
                typed_bufs: VulkanTypedScratch::new(),
                encoded_launches: 0,
            },
        };
        let trace = trace.map(|sink| StepTraceState::new(sink, encode_start));
        Self { device, issue: None, backend, trace, prefix: None, fill: false }
    }

    /// Provide an upper bound on the number of launches that will be encoded
    /// into this batch (used by Vulkan `DirectBatch::timed` query pool sizing).
    #[allow(unused_mut)]
    pub(crate) fn with_vulkan_launch_capacity(mut self, capacity: usize) -> Self {
        #[cfg(not(target_os = "macos"))]
        if let Some(t) = self.trace.as_mut() {
            t.vulkan_launch_capacity = capacity;
        }
        #[cfg(target_os = "macos")]
        let _ = capacity;
        self
    }

    /// Number of launches encoded into the currently open batch segment.
    pub(crate) fn encoded_launches(&self) -> usize {
        match &self.backend {
            StepBatchBackend::Cpu {
                executed_launches, ..
            } => *executed_launches,
            #[cfg(target_os = "macos")]
            StepBatchBackend::Metal {
                encoded_launches, ..
            } => *encoded_launches,
            StepBatchBackend::Cuda {
                encoded_launches, ..
            } => *encoded_launches,
            #[cfg(not(target_os = "macos"))]
            StepBatchBackend::Vulkan {
                encoded_launches, ..
            } => *encoded_launches,
        }
    }

    /// Whether this encoder currently holds uncommitted GPU work (always `false`
    /// on CPU because CPU launches execute synchronously).
    pub fn has_pending_gpu_work(&self) -> bool {
        match &self.backend {
            StepBatchBackend::Cpu { .. } => false,
            #[cfg(target_os = "macos")]
            StepBatchBackend::Metal {
                batch,
                encoded_launches,
                ..
            } => batch.is_some() && *encoded_launches > 0,
            StepBatchBackend::Cuda {
                batch,
                encoded_launches,
                ..
            } => batch.is_some() && *encoded_launches > 0,
            #[cfg(not(target_os = "macos"))]
            StepBatchBackend::Vulkan { encoded_launches, .. } => *encoded_launches > 0,
        }
    }

    /// Encode an in-batch memory/ordering barrier without flushing the command buffer.
    pub fn barrier(&mut self) {
        match &mut self.backend {
            StepBatchBackend::Cpu { .. } => {}
            #[cfg(target_os = "macos")]
            StepBatchBackend::Metal {
                batch: Some(b),
                encoded_launches,
                ..
            } if *encoded_launches > 0 => {
                b.group(1);
            }
            #[cfg(target_os = "macos")]
            StepBatchBackend::Metal { .. } => {}
            // CUDA compute stream and Vulkan `DirectBatch::launch` are strictly
            // barriered/ordered between launches by default.
            StepBatchBackend::Cuda { .. } => {}
            #[cfg(not(target_os = "macos"))]
            StepBatchBackend::Vulkan { .. } => {}
        }
    }

    /// Encode a device-to-device copy inline on the active CUDA compute stream
    /// without flushing the batch. Returns `Ok(true)` if encoded inline, or
    /// `Ok(false)` on backends that require host-coordinated transfer.
    pub fn encode_inline_d2d_copy(
        &mut self,
        dst: &Arc<TensorInner>,
        src: &Arc<TensorInner>,
        byte_len: u64,
    ) -> Result<bool, DispatchError> {
        let trace = self.trace.as_ref();
        match &mut self.backend {
            StepBatchBackend::Cuda {
                device,
                batch,
                encoded_launches,
                ..
            } => {
                let OpenedKind::Cuda(opened) = &device.kind else {
                    return Ok(false);
                };
                let b = match batch {
                    Some(b) => b,
                    None => batch.insert(open_cuda_batch(opened.service(), seismic_cuda::NativeStream::Compute, trace)?),
                };
                let dst_addr = device
                    .kind
                    .allocation_address(dst.allocation(), dst.byte_offset());
                let src_addr = device
                    .kind
                    .allocation_address(src.allocation(), src.byte_offset());
                b.copy(dst_addr, src_addr, byte_len)?;
                *encoded_launches += 1;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// The caller holds the issue permits and has rechecked all proofs.
    fn encode_prepared(
        &mut self,
        prepared: &PreparedLaunch<'_>,
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<(), DispatchError> {
        let formed = prepared.formed();
        self.encode_selected(BoundKernel {
            formed: Some(formed),
            checks: Some(&formed.prepared().dispatch_layout().checks),
            #[cfg(not(target_os = "macos"))]
            vulkan_rings: (!prepared.vulkan_rings.is_empty()).then_some(&prepared.vulkan_rings),
            entry_name: formed.prepared().entry_name(),
            target: formed.prepared().artifact().target(),
            route: formed.route(),
            #[cfg(not(target_os = "macos"))]
            launch_keys: formed.launch_keys(),
            launches: &prepared.launches,
            buffer_bindings: &prepared.buffer_bindings,
            words: &prepared.words,
        }, cancelled).map_err(|mut error| {
            if let Some(issue) = &self.issue {
                issue.quarantine_unfenced(&error);
            }
            if let DispatchError::CheckFailed { status, origin, span, .. } = &mut error {
                let (source, location) = formed.prepared().dispatch_layout().check_sites[&*status];
                *origin = Some(source);
                *span = location;
            }
            error
        })
    }

    fn encode_selected(
        &mut self,
        prepared: BoundKernel<'_>,
        #[cfg_attr(target_os = "macos", allow(unused_variables))]
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<(), DispatchError> {
        let mut start = 0;
        for (idx, launch) in prepared.launches.iter().enumerate() {
            let check = launch.check_status_ordinal;
            #[cfg(not(target_os = "macos"))]
            let rings = prepared.vulkan_rings.filter(|_| {
                !matches!(launch.grid, ResolvedGrid::Direct(grid) if grid.contains(&0))
            });
            #[cfg(not(target_os = "macos"))]
            let before = rings.filter(|r| r.needs_before(launch.launch_index));
            #[cfg(not(target_os = "macos"))]
            let after = rings.filter(|r| r.needs_after(launch.launch_index));
            #[cfg(not(target_os = "macos"))]
            let (acquire, release) = (before.is_some(), after.is_some());
            #[cfg(target_os = "macos")]
            let (acquire, release) = (false, false);

            // Retire earlier uses before changing a shadow or clearing a
            // fault word. A CPU expert may need the queue to finish adopting
            // a weight slab before it can answer the request.
            if check.is_some() || acquire {
                if start < idx {
                    self.encode_uninterrupted(BoundKernel {
                        launches: &prepared.launches[start..idx], ..prepared
                    })?;
                }
                if self.has_pending_gpu_work() {
                    self.finish_decision_segment(false)?;
                }
                #[cfg(not(target_os = "macos"))]
                if let Some(rings) = before {
                    let poll = || rings.before(launch.launch_index, cancelled);
                    if poll()?.is_pending() {
                        self.wait_for_ring(poll)?;
                    }
                }
                if let Some(ord) = check {
                    let (allocation, offset) = &prepared.buffer_bindings[ord];
                    let checks = prepared.checks.expect("checked launch has a report layout");
                    let bytes = checks.header_words() * 4;
                    if bytes <= 256 {
                        allocation.storage().write(*offset, &[0; 256][..bytes])?;
                    } else {
                        allocation.storage().write(*offset, &vec![0; bytes])?;
                    }
                }
                start = idx;
            }

            // A read-only acquire stays batched with the suffix. Conversely
            // a release can share the preceding batch up to its last writer.
            if check.is_none() && !release {
                continue;
            }
            self.encode_uninterrupted(BoundKernel {
                launches: &prepared.launches[start..=idx], ..prepared
            })?;
            if self.has_pending_gpu_work() {
                self.finish_decision_segment(check.is_some())?;
            }
            if let Some(ord) = check {
                let (allocation, offset) = &prepared.buffer_bindings[ord];
                let checks = prepared.checks.expect("checked launch has a report layout");
                let mut local = [0; 256];
                let mut large;
                let len = checks.header_words() * 4;
                let header = if len <= local.len() {
                    &mut local[..len]
                } else {
                    large = vec![0; len];
                    &mut large[..]
                };
                allocation.storage().read(*offset, header)?;
                if header.iter().any(|byte| *byte != 0) {
                    let decode = |bytes: &[u8]| bytes.chunks_exact(4)
                        .map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
                    let header = decode(header);
                    let (status, coordinates) = if checks.stride() == 0 {
                        checks.first(&header, &[]).unwrap()
                    } else {
                        // Bound host memory even if every participant fails.
                        // Chunking doesn't change the lexicographic minimum.
                        let stride = checks.stride() as usize * 4;
                        let count = header[0] as usize;
                        let batch = count.min((65_536 / stride).max(1));
                        let mut scratch = vec![0; batch * stride];
                        let mut best: Option<(u32, Vec<u32>)> = None;
                        for start in (0..count).step_by(batch) {
                            let n = batch.min(count - start);
                            let bytes = &mut scratch[..n * stride];
                            allocation.storage().read(*offset + 4 + (start * stride) as u64, bytes)?;
                            let winner = checks.first(&[n as u32], &decode(bytes)).unwrap();
                            if best.as_ref().is_none_or(|old| winner.1 < old.1) {
                                best = Some(winner);
                            }
                        }
                        best.unwrap()
                    };
                    return Err(DispatchError::CheckFailed {
                        entry: prepared.entry_name.to_owned(),
                        launch: launch.launch_index,
                        status,
                        coordinates,
                        origin: None,
                        span: None,
                    });
                }
            }
            #[cfg(not(target_os = "macos"))]
            if let Some(rings) = after {
                rings.after(launch.launch_index)?;
            }
            start = idx + 1;
        }
        if start < prepared.launches.len() {
            self.encode_uninterrupted(BoundKernel { launches: &prepared.launches[start..], ..prepared })?;
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn wait_for_ring(
        &mut self,
        poll: impl Fn() -> Result<std::task::Poll<()>, DispatchError>,
    ) -> Result<(), DispatchError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::SyncWait, || self.device.device_id().to_string());
        // A ring cannot run in capture or replay. Both direct and step
        // dispatch own their write reservations across this decision.
        let mut issue = self.issue.take().expect("a live ring owns submission order");
        let StepBatchBackend::Vulkan { batch, encoded_launches, .. } = &mut self.backend else {
            unreachable!("only Vulkan uses a private ring header")
        };
        assert_eq!(*encoded_launches, 0);
        // A first-launch wait can have inherited fill dependencies without
        // recording commands yet. Replace those waits on reacquisition.
        *batch = vulkan::Batches::default();
        let (queue, answer) = issue.queue.outside_order(&self.device.native, || {
            while poll()?.is_pending() {
                std::thread::yield_now();
            }
            Ok::<_, DispatchError>(())
        });
        issue.queue = queue;
        let result = match answer {
            Ok(Ok(())) => self.follow_prior_uses(&issue.queue.after).map_err(DispatchError::Execution),
            Ok(Err(error)) => Err(error),
            Err(error) => Err(error.into()),
        };
        self.issue = Some(issue);
        result
    }

    /// Keep the issue reservation across the semantic decision. A successful
    /// prefix cannot publish completion on behalf of the remaining launches.
    fn finish_decision_segment(&mut self, checked: bool) -> Result<(), DispatchError> {
        let mut next = self.next_segment();
        next.issue = self.issue.take();
        let previous = std::mem::replace(self, next);
        let fill = previous.fill;
        let (retired, checked) = previous.prefix.as_ref()
            .map_or((0, checked), |prefix| (prefix.submissions, checked || prefix.checked));
        let (submission, issued) = previous.commit_backend()?;
        assert!(issued, "decision segment lost its pending launches");
        {
            let _host_phase = crate::host_trace::phase(crate::host_trace::Phase::SyncWait);
            submission.ended()?;
        }
        self.prefix = Some(RetiredPrefix {
            submissions: retired + submission.queue_submission_count(),
            last: submission,
            checked,
        });
        if fill {
            self.begin_fill(None)?;
        }
        Ok(())
    }

    fn encode_uninterrupted(&mut self, prepared: BoundKernel<'_>) -> Result<(), DispatchError> {
        let entry_name = prepared.entry_name;
        match (&mut self.backend, prepared.route) {
            (_, FormedCompiledRoute::Inspection) => Err(DispatchError::NotFormed),
            (
                StepBatchBackend::Cpu {
                    device,
                    buf_addrs,
                    executed_launches,
                },
                FormedCompiledRoute::Cpu { opened, launches },
            ) => {
                struct CpuNativeLaunch<'a> {
                    kernel: &'a seismic_codegen::cpu::CompiledCpuKernel,
                    groups: [u64; 3],
                    block_x: u32,
                    work: seismic_schedule::planner::CpuWorkPlan<'a>,
                }
                struct CpuNativeSteps<'a> {
                    bufs: &'a [u64],
                    words: &'a [u64],
                    launches: &'a [CpuNativeLaunch<'a>],
                }
                impl seismic_cpu::NativeSteps for CpuNativeSteps<'_> {
                    fn count(&self) -> usize {
                        self.launches.len()
                    }
                    fn step(&self, index: usize) -> seismic_cpu::NativeStep {
                        let l = &self.launches[index];
                        seismic_cpu::NativeStep {
                            items: l.work.participants() as u64,
                            shared_bytes: 0,
                            workers: l.work.participants(),
                        }
                    }
                    fn run(&self, index: usize, item: u64, _shared: &mut [u8]) {
                        let l = &self.launches[index];
                        // SAFETY: all bound buffers, scratch allocations, and word tables are
                        // live across synchronous `executor.run_native`, all BindObligations
                        // were discharged in `prepare_launch`, and distinct CTAs operate
                        // on disjoint output tiles.
                        unsafe {
                            crate::native::cpu::run_compiled_cpu_cta_item(
                                l.kernel,
                                self.bufs,
                                self.words,
                                l.groups,
                                l.block_x,
                                l.work.range(item as usize),
                            );
                        }
                    }
                }

                buf_addrs.clear();
                buf_addrs.reserve(prepared.buffer_bindings.len());
                for (alloc, off) in prepared.buffer_bindings {
                    buf_addrs.push(device.kind.allocation_address(alloc, *off));
                }

                let executor = opened.executor();
                let target = prepared.target;
                check_cpu_placement(executor, target)?;
                let bind = |launch: &PreparedKernelLaunch, groups: [u64; 3]| {
                    // Indirect grids are read at issue. Narrowing CTA coordinates requires all three axes.
                    ResolvedGrid::Direct(groups).checked_dimensions(
                        entry_name, launch.launch_index, target.limits().max_grid_dim,
                    )?;
                    let total = cpu_grid_volume(groups)?;
                    Ok::<_, DispatchError>(CpuNativeLaunch {
                        kernel: &launches[launch.launch_index],
                        groups,
                        block_x: launch.block[0],
                        work: seismic_schedule::planner::CpuWorkPlan::bind(target, total),
                    })
                };
                let trace_launches = self
                    .trace
                    .as_ref()
                    .is_some_and(|t| t.sink.detail() == TraceDetail::Launches);
                let all_direct = prepared
                    .launches
                    .iter()
                    .all(|l| matches!(l.grid, ResolvedGrid::Direct(_)));

                if !trace_launches && all_direct {
                    let mut batch = Vec::with_capacity(prepared.launches.len());
                    for launch in prepared.launches {
                        let ResolvedGrid::Direct([gx, gy, gz]) = launch.grid else {
                            unreachable!("checked all_direct above");
                        };
                        if gx == 0 || gy == 0 || gz == 0 {
                            continue;
                        }
                        batch.push(bind(launch, [gx, gy, gz])?);
                        if let Some(t) = self.trace.as_mut() {
                            t.push_launch(&prepared, launch, [gx, gy, gz], self.device);
                        }
                    }
                    if !batch.is_empty() {
                        let steps = CpuNativeSteps {
                            bufs: buf_addrs,
                            words: prepared.words,
                            launches: &batch,
                        };
                        let (outcome, (t0, t1)) = executor.run_native(&steps, host_seconds);
                        outcome?;
                        if let Some(t) = self.trace.as_mut() {
                            t.cpu_first_start.get_or_insert(t0);
                            t.cpu_last_end = Some(t1);
                        }
                        *executed_launches += batch.len();
                    }
                    return Ok(());
                }

                for launch in prepared.launches {
                    let groups = match launch.grid {
                        ResolvedGrid::Direct(groups) => groups,
                        ResolvedGrid::Indirect { command, max_grid } => {
                            let (allocation, offset) = &prepared.buffer_bindings[command.ordinal()];
                            read_cpu_indirect_grid(command, device, allocation, *offset, max_grid)?.map(u64::from)
                        }
                    };
                    if groups.contains(&0) {
                        continue;
                    }
                    let item = bind(launch, groups)?;
                    let steps = CpuNativeSteps {
                        bufs: buf_addrs,
                        words: prepared.words,
                        launches: std::slice::from_ref(&item),
                    };
                    let (outcome, (t0, t1)) = executor.run_native(&steps, host_seconds);
                    outcome?;
                    if let Some(t) = self.trace.as_mut() {
                        t.cpu_first_start.get_or_insert(t0);
                        t.cpu_last_end = Some(t1);
                        if t.sink.detail() == TraceDetail::Launches {
                            t.cpu_launch_intervals.push(Some((t0, t1)));
                        }
                        t.push_launch(&prepared, launch, groups, self.device);
                    }
                    *executed_launches += 1;
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            (
                StepBatchBackend::Metal {
                    batch,
                    word_bytes,
                    encoded_launches,
                    ..
                },
                FormedCompiledRoute::Metal { opened, launches },
            ) => {
                pack_words_le_into(prepared.words, word_bytes);
                let typed: Vec<(&seismic_metal::MetalBuffer, u64)> = prepared
                    .buffer_bindings
                    .iter()
                    .map(|(alloc, off)| (crate::backends::metal_buffer(alloc), *off))
                    .collect();
                let b = match batch {
                    Some(b) => b,
                    None => batch.insert(open_metal_batch(opened.service(), self.trace.as_ref())?),
                };
                for launch in prepared.launches {
                    let (groups, indirect_grid) = match launch.grid {
                        ResolvedGrid::Direct(g) => {
                            if g[0] == 0 || g[1] == 0 || g[2] == 0 {
                                continue;
                            }
                            (g, None)
                        }
                        ResolvedGrid::Indirect {
                            command,
                            max_grid,
                        } => (max_grid, Some(typed[command.ordinal()])),
                    };
                    if *encoded_launches > 0 {
                        // Insert an in-encoder buffer memory barrier inside the SAME
                        // concurrent compute encoder and SAME command buffer so dependent
                        // launches observe prior writes without cutting command buffers.
                        b.group(1);
                    }
                    let (pipelines, pipe_idx, _) = launches
                        .formed(launch.launch_index)
                        .expect("formed Metal pipeline for every launch");
                    let threads = [
                        u64::from(launch.block[0].max(1)),
                        u64::from(launch.block[1].max(1)),
                        u64::from(launch.block[2].max(1)),
                    ];
                    let shared_bytes = u64::from(launch.dynamic_smem_bytes);
                    b.encode(&seismic_metal::DirectLaunch {
                        pipeline: &pipelines[pipe_idx],
                        buffers: &typed,
                        words: word_bytes,
                        scalar_results: None,
                        threadgroups: groups,
                        grid: indirect_grid,
                        threads_per_threadgroup: threads,
                        threadgroup_bytes: shared_bytes,
                    })?;
                    if let Some(t) = self.trace.as_mut() {
                        t.push_launch(&prepared, launch, groups, self.device);
                    }
                    *encoded_launches += 1;
                }
                Ok(())
            }
            (
                StepBatchBackend::Cuda {
                    batch,
                    word_bytes,
                    encoded_launches,
                    ..
                },
                FormedCompiledRoute::Cuda { opened, launches, .. },
            ) => {
                pack_words_le_into(prepared.words, word_bytes);
                let typed: Vec<(&seismic_cuda::Buffer, u64)> = prepared
                    .buffer_bindings
                    .iter()
                    .map(|(alloc, off)| (crate::backends::cuda_buffer(alloc), *off))
                    .collect();
                let b = match batch {
                    Some(b) => b,
                    None => batch.insert(open_cuda_batch(opened.service(), seismic_cuda::NativeStream::Compute, self.trace.as_ref())?),
                };
                for launch in prepared.launches {
                    // CUDA has no native indirect launch; indirect grids launch with
                    // their proven `max_grid` envelope and read the device command
                    // buffer inside the kernel.
                    let groups = match launch.grid {
                        ResolvedGrid::Direct(g) => g,
                        ResolvedGrid::Indirect { max_grid, .. } => max_grid,
                    };
                    if groups[0] == 0 || groups[1] == 0 || groups[2] == 0 {
                        continue;
                    }
                    let (module, function, _) = launches
                        .formed(launch.launch_index)
                        .expect("formed CUDA module for every launch");
                    let block = [
                        u64::from(launch.block[0].max(1)),
                        u64::from(launch.block[1].max(1)),
                        u64::from(launch.block[2].max(1)),
                    ];
                    let shared_bytes = u64::from(launch.dynamic_smem_bytes);
                    b.launch(&seismic_cuda::direct::DirectLaunch {
                        module,
                        function,
                        buffers: &typed,
                        words: word_bytes,
                        scalar_results: None,
                        grid: groups,
                        block,
                        shared_bytes,
                    })?;
                    if let Some(t) = self.trace.as_mut() {
                        t.push_launch(&prepared, launch, groups, self.device);
                    }
                    *encoded_launches += 1;
                }
                Ok(())
            }
            #[cfg(not(target_os = "macos"))]
            (
                StepBatchBackend::Vulkan {
                    batch,
                    word_bytes,
                    typed_bufs,
                    encoded_launches,
                    ..
                },
                FormedCompiledRoute::Vulkan { opened, launches },
            ) => {
                pack_words_le_into(prepared.words, word_bytes);
                typed_bufs.with_bindings(prepared.buffer_bindings, |typed| {
                    for launch in prepared.launches {
                        let (groups, indirect_grid) = match launch.grid {
                            ResolvedGrid::Direct(g) => {
                                if g[0] == 0 || g[1] == 0 || g[2] == 0 {
                                    continue;
                                }
                                (g, None)
                            }
                            ResolvedGrid::Indirect {
                                command,
                                max_grid,
                            } => (max_grid, Some(typed[command.ordinal()])),
                        };
                        let (module, function, _) = launches
                            .formed(launch.launch_index)
                            .expect("formed Vulkan module for every launch");
                        let direct_launch = seismic_vulkan::direct::DirectLaunch {
                            module,
                            function,
                            buffers: typed,
                            words: word_bytes,
                            scalar_results: None,
                            groups,
                            grid: indirect_grid,
                        };
                        batch.launch(
                            opened,
                            &prepared.launch_keys[launch.launch_index],
                            &direct_launch,
                            launch.dispatch_base,
                            self.trace.as_ref(),
                            prepared.launches.len(),
                        )?;
                        if let Some(t) = self.trace.as_mut() {
                            t.push_launch(&prepared, launch, groups, self.device);
                        }
                        *encoded_launches += 1;
                    }
                    Ok(())
                })
            }
            _ => Err(DispatchError::DeviceMismatch {
                param: "formed_kernel_backend".to_owned(),
            }),
        }
    }

    fn next_segment(&self) -> Self {
        #[allow(unused_mut)]
        let mut next = Self::new(self.device, self.trace.as_ref().map(|t| Arc::clone(&t.sink)), None);
        #[cfg(not(target_os = "macos"))]
        if let (Some(current), Some(next)) = (&self.trace, &mut next.trace) {
            next.vulkan_launch_capacity = current.vulkan_launch_capacity;
        }
        next
    }

    /// Publish the segment before waiting, so a host gate can be answered
    /// by a separate submission while the current segment is in flight.
    pub fn flush(&mut self) -> Result<usize, DispatchError> {
        let next = self.next_segment();
        let (fence, count) = std::mem::replace(self, next).commit_segment()?;
        {
            let _host_phase = crate::host_trace::phase(crate::host_trace::Phase::SyncWait);
            fence.ended()?;
        }
        if let Some(trace) = &mut self.trace {
            trace.reset_segment();
        }
        Ok(count)
    }

    /// Discard unissued commands and wait for every issued prefix. CUDA can
    /// enqueue while encoding, and Metal may already have committed a prefix.
    /// Merely dropping their submission handles loses the retirement result.
    pub fn abandon(mut self) -> Result<(), DispatchError> {
        let issue = self.issue.take();
        let result = self.abandon_backend();
        if let Some(issue) = issue {
            issue.queue.invalidate_writes();
            if let Err(error) = &result {
                issue.quarantine_unfenced(error);
            }
        }
        result
    }

    /// Preserve both the encoding failure and any failed prefix completion.
    /// In particular, neither can hide the other's missing physical fence.
    pub(super) fn abandon_after(self, error: DispatchError) -> DispatchError {
        match self.abandon() {
            Ok(()) => error,
            Err(completion) => {
                let execution = |failure: DispatchError| match failure {
                    DispatchError::Execution(error) => error,
                    other => ExecutionError::SubmissionFailed(other.to_string()),
                };
                ExecutionError::IssueAndCompletionFailed {
                    issue: Box::new(execution(error)),
                    completion: Box::new(execution(completion)),
                }.into()
            }
        }
    }

    fn abandon_backend(self) -> Result<(), DispatchError> {
        match self.backend {
            StepBatchBackend::Cpu { .. } => {}
            #[cfg(target_os = "macos")]
            StepBatchBackend::Metal { batch, .. } => {
                if let Some(prefix) = batch.and_then(|b| b.abandon()) {
                    prefix.finish()?;
                }
            }
            StepBatchBackend::Cuda { batch, .. } => {
                if let Some(b) = batch {
                    b.retire_abandoned()?;
                }
            }
            #[cfg(not(target_os = "macos"))]
            StepBatchBackend::Vulkan { .. } => {}
        }
        Ok(())
    }

    /// Commit the accumulated step batch once without waiting for completion.
    /// Returns `(submission, did_submit)` where `did_submit` is `true` if at
    /// least one launch was encoded or executed in this batch.
    pub(crate) fn commit(mut self) -> Result<(BackendSubmission, bool), DispatchError> {
        let prefix = self.prefix.take();
        let (submission, issued) = self.commit_backend()?;
        if let Some(prefix) = prefix {
            if !issued {
                return Ok((prefix.last, true));
            }
            if prefix.checked {
                // The next replay may initialize its status on the host while
                // this unchecked suffix still uses the same scratch backing.
                submission.ended()?;
            }
        }
        Ok((submission, issued))
    }

    fn commit_backend(self) -> Result<(BackendSubmission, bool), DispatchError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::Submit, || self.device.device_id().to_string());
        let trace = self.trace;
        match self.backend {
            StepBatchBackend::Cpu {
                device,
                executed_launches,
                ..
            } => {
                let did_submit = executed_launches > 0;
                if did_submit {
                    device.ran_work();
                    if let Some(t) = trace {
                        let committed = host_seconds();
                        let interval = match (t.cpu_first_start, t.cpu_last_end) {
                            (Some(s), Some(e)) => (s, e),
                            _ => (t.encode_start, committed),
                        };
                        let launches = (t.sink.detail() == TraceDetail::Launches)
                            .then_some(t.cpu_launch_intervals);
                        let route = Arc::new(RouteSubmission::Committed(Committed::Cpu {
                            outcome: Ok(()),
                            interval,
                            launches,
                        }));
                        t.sink.record(route, IssueCounts::direct(executed_launches, t.sequence), t.labels, t.encode_start, committed);
                    }
                }
                Ok((BackendSubmission::Completed, did_submit))
            }
            #[cfg(target_os = "macos")]
            StepBatchBackend::Metal {
                device,
                mut batch,
                encoded_launches,
                ..
            } => {
                if let Some(b) = batch.take() {
                    if encoded_launches > 0 {
                        device.ran_work();
                        let sub = b.commit();
                        if let Some(t) = trace {
                            let committed = host_seconds();
                            let route = Arc::new(RouteSubmission::Committed(Committed::Metal(sub)));
                            t.sink
                                .record(Arc::clone(&route), IssueCounts::direct(encoded_launches, t.sequence), t.labels, t.encode_start, committed);
                            return Ok((BackendSubmission::Traced(route), true));
                        }
                        return Ok((BackendSubmission::Metal(sub), true));
                    }
                    if let Some(prefix) = b.abandon() {
                        prefix.finish()?;
                        panic!("zero-launch Metal batch had a committed command buffer prefix");
                    }
                }
                Ok((BackendSubmission::Completed, false))
            }
            StepBatchBackend::Cuda {
                device,
                mut batch,
                encoded_launches,
                host_gated,
                ..
            } => {
                if let Some(b) = batch.take() {
                    if encoded_launches > 0 {
                        device.ran_work();
                        let sub = if host_gated {
                            b.commit_no_sync()?
                        } else {
                            b.commit()?
                        };
                        if let Some(t) = trace {
                            let committed = host_seconds();
                            let route = Arc::new(RouteSubmission::Committed(Committed::Cuda(sub)));
                            t.sink
                                .record(Arc::clone(&route), IssueCounts::direct(encoded_launches, t.sequence), t.labels, t.encode_start, committed);
                            return Ok((BackendSubmission::Traced(route), true));
                        }
                        return Ok((BackendSubmission::Cuda(sub), true));
                    }
                    b.retire_abandoned()?;
                }
                Ok((BackendSubmission::Completed, false))
            }
            #[cfg(not(target_os = "macos"))]
            StepBatchBackend::Vulkan {
                device,
                batch,
                encoded_launches,
                ..
            } => {
                if encoded_launches == 0 {
                    return Ok((BackendSubmission::Completed, false));
                }
                let mut trace = trace;
                let sub = batch.commit(&device, trace.as_mut())?;
                Ok((BackendSubmission::Vulkan(sub), true))
            }
        }
    }
}

/// Encode a host-prepared [`PreparedLaunch`] into a step-scoped [`StepBatchEncoder`].
pub(super) fn encode_into_step_batch(
    encoder: &mut StepBatchEncoder<'_>,
    prepared: &PreparedLaunch<'_>,
    cancel: Option<&super::step_graph::StepCancellationToken>,
) -> Result<(), DispatchError> {
    assert_launch_pinned(prepared)?;
    let cancelled = || cancel.is_some_and(super::step_graph::StepCancellationToken::is_cancelled);
    encoder.encode_prepared(prepared, cancel.map(|_| &cancelled as &dyn Fn() -> bool))
}

/// Encode a pre-bound warm-replay kernel directly into a [`StepBatchEncoder`]
/// through the single-owner [`StepBatchEncoder::encode_selected`] path.
/// Caller MUST have already verified `WeightProof::assert_pinned()` after
/// `encoder.begin_segment`.
pub(super) fn encode_warm_direct_launch(
    encoder: &mut StepBatchEncoder<'_>,
    formed: &FormedCompiledKernel,
    launches: &[PreparedKernelLaunch],
    buffer_bindings: &[(Arc<Allocation>, u64)],
    words: &[u64],
    cancel: Option<&super::step_graph::StepCancellationToken>,
) -> Result<(), DispatchError> {
    let cancelled = || cancel.is_some_and(super::step_graph::StepCancellationToken::is_cancelled);
    encoder
        .encode_selected(
            BoundKernel {
                formed: Some(formed),
                checks: Some(&formed.prepared().dispatch_layout().checks),
                #[cfg(not(target_os = "macos"))]
                vulkan_rings: None,
                entry_name: formed.prepared().entry_name(),
                target: formed.prepared().artifact().target(),
                route: formed.route(),
                #[cfg(not(target_os = "macos"))]
                launch_keys: formed.launch_keys(),
                launches,
                buffer_bindings,
                words,
            },
            cancel.map(|_| &cancelled as &dyn Fn() -> bool),
        )
        .map_err(|mut error| {
            if let Some(issue) = &encoder.issue {
                issue.quarantine_unfenced(&error);
            }
            if let DispatchError::CheckFailed {
                status,
                origin,
                span,
                ..
            } = &mut error
            {
                let (source, location) =
                    formed.prepared().dispatch_layout().check_sites[&*status];
                *origin = Some(source);
                *span = location;
            }
            error
        })
}

fn assert_launch_pinned(prepared: &PreparedLaunch<'_>) -> Result<(), DispatchError> {
    for proof in &prepared.weight_proofs {
        proof.assert_pinned().map_err(DispatchError::Execution)?;
    }
    Ok(())
}

/// Whether `device` is an opened CUDA device capable of CUDA Graph capture/replay.
pub(crate) fn is_cuda_device(device: &DeviceInner) -> bool {
    matches!(device.kind, OpenedKind::Cuda(_))
}

/// Whether `device` is an opened device capable of step-graph capture/replay
/// (CUDA `CUgraphExec` or Vulkan `SIMULTANEOUS_USE` secondary command buffer).
pub(crate) fn is_graph_capturable_device(device: &DeviceInner) -> bool {
    match &device.kind {
        OpenedKind::Cuda(_) => true,
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(_) => true,
        _ => false,
    }
}

/// Ordered effects at a cut in the step's topological kernel order.
/// Word identity is structural because the graph retains its mapped owner.
/// Values and collective arguments are rebound for every submission.
pub(crate) enum CudaBoundaryOp<'a> {
    Timeline(crate::native::timeline::TimelineOperation),
    External(&'a seismic_cuda::direct::DirectExternalOp),
}

pub(crate) struct CudaGraphBoundary<'a> {
    pub before: usize,
    pub operation: CudaBoundaryOp<'a>,
}

#[derive(PartialEq, Eq)]
enum CudaBoundaryKind {
    Timeline(crate::native::timeline::TimelineAction, u64),
    External((u64, u64, u64), bool),
}

impl CudaGraphBoundary<'_> {
    fn layout(&self) -> (usize, CudaBoundaryKind) {
        let kind = match &self.operation {
            CudaBoundaryOp::Timeline(op) =>
                CudaBoundaryKind::Timeline(op.action(), op.cuda_word().0.identity()),
            CudaBoundaryOp::External(op) =>
                CudaBoundaryKind::External(op.structure_key(), op.is_host_gated()),
        };
        (self.before, kind)
    }

    /// Whether this boundary parks the GPU waiting on a host signal.
    /// Signal-only (`TimelineAction::Signal`) boundaries never park waiting on
    /// the host and return `false`.
    pub(super) fn is_host_gated(&self) -> bool {
        use crate::native::timeline::TimelineAction;
        match &self.operation {
            CudaBoundaryOp::Timeline(op) => op.action() == TimelineAction::Wait,
            CudaBoundaryOp::External(op) => op.is_host_gated(),
        }
    }

    fn as_direct_timeline_binding(&self) -> Option<seismic_cuda::direct::DirectTimelineBinding<'_>> {
        use crate::native::timeline::TimelineAction;
        use seismic_cuda::direct::DirectTimelineBinding;
        match &self.operation {
            CudaBoundaryOp::Timeline(op) => {
                let (word, value) = op.cuda_word();
                Some(match op.action() {
                    TimelineAction::Wait => DirectTimelineBinding::Wait { word, value },
                    TimelineAction::Signal => DirectTimelineBinding::Signal { word, value },
                })
            }
            CudaBoundaryOp::External(_) => None,
        }
    }

    fn append(
        &self,
        builder: &mut seismic_cuda::direct::DirectGraphBuilder,
        deps: &[seismic_cuda::direct::DagToken],
    ) -> Result<seismic_cuda::direct::DagToken, ExecutionError> {
        use crate::native::timeline::TimelineAction;
        match &self.operation {
            CudaBoundaryOp::Timeline(op) => {
                let (word, value) = op.cuda_word();
                match op.action() {
                    TimelineAction::Wait => builder.wait_word_deps(Arc::clone(word), value, deps),
                    TimelineAction::Signal => builder.write_word_deps(Arc::clone(word), value, deps),
                }
            }
            CudaBoundaryOp::External(op) => builder.external_op_deps((*op).clone(), deps),
        }
    }
}

/// Cached CUDA `CUgraphExec` (via [`seismic_cuda::direct::DirectGraph`]) for one
/// [`super::step_graph::TopologyKey`].
pub(crate) struct CudaCapturedStepGraph {
    sequence: std::sync::OnceLock<TraceSequence>,
    graph: seismic_cuda::direct::DirectGraph,
    pdl_edges: Vec<CapturedPdlEdge>,
    boundaries: Vec<(usize, CudaBoundaryKind)>,
}

/// Maximum launches recorded into a single Vulkan secondary command buffer
/// segment so each `SIMULTANEOUS_USE` segment fits comfortably inside a single
/// RADV IB2 chunk. A watchdog slice can replay multiple such segments.
#[cfg(not(target_os = "macos"))]
const VULKAN_GRAPH_SEGMENT_LAUNCHES: usize = 64;

/// Cached Vulkan `DirectGraph` (`SIMULTANEOUS_USE` secondary command buffer) for
/// one [`super::step_graph::TopologyKey`].
#[cfg(not(target_os = "macos"))]
pub(crate) struct VulkanCapturedStepGraph {
    graph: seismic_vulkan::direct::DirectGraph,
    plan: vulkan::GraphPlan,
    sequence: std::sync::OnceLock<TraceSequence>,
}

/// Backend-polymorphic captured step graph held in `CompiledStepPlan`'s LRU cache.
pub(crate) enum CapturedStepGraph {
    Cuda(CudaCapturedStepGraph),
    #[cfg(not(target_os = "macos"))]
    Vulkan(VulkanCapturedStepGraph),
}

impl CapturedStepGraph {
    /// Whether this captured executable is a CUDA graph that can park waiting
    /// on the host (dynamic Wait timeline, host-gated external op,
    /// `InDispatchWait` / inline `await_slot`, or in-kernel ring wait).
    /// Signal-only graphs return `false`.
    pub(super) fn is_cuda_host_gated(&self) -> bool {
        match self {
            Self::Cuda(captured) => captured.graph.is_host_gated(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(_) => false,
        }
    }

    /// Census of the actual backend graph, including its argument layout.
    pub(super) fn census(&self) -> seismic_native_target::graph_cost::GraphCensus {
        match self {
            Self::Cuda(c) => c.graph.census(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(v) => v.graph.census(),
        }
    }

    #[inline]
    pub(crate) fn vulkan_barriers(&self) -> Option<usize> {
        match self {
            Self::Cuda(_) => None,
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(v) => Some(v.graph.barriers()),
        }
    }
}

/// One kernel node lowered into a CUDA [`DirectGraph`] with its physical-DAG
/// predecessor indices (into the `nodes` slice) and the single-authority
/// [`super::step_graph::EdgeMode`] derived once in `PhysicalDagWorkspacePlan`.
pub(crate) struct CudaStepGraphNode<'a> {
    pub prepared: &'a PreparedLaunch<'a>,
    pub edge_mode: super::step_graph::EdgeMode,
    pub enabled: bool,
    pub predecessors: &'a [usize],
}

impl CudaStepGraphNode<'_> {
    /// The same predicate feeds command recording, rebinding and tracing.
    /// A Vulkan indirect command is submitted even for an empty envelope.
    fn dispatch(&self, launch: &PreparedKernelLaunch) -> ([u64; 3], bool) {
        let (grid, indirect) = match launch.grid {
            ResolvedGrid::Direct(grid) => (grid, false),
            ResolvedGrid::Indirect { max_grid, .. } => (max_grid, true),
        };
        #[cfg(not(target_os = "macos"))]
        let indirect_command = indirect && matches!(self.prepared.formed().route(), FormedCompiledRoute::Vulkan { .. });
        #[cfg(target_os = "macos")]
        let indirect_command = { let _ = indirect; false };
        (grid, self.enabled && (indirect_command || !grid.contains(&0)))
    }
}

/// Ordinary graph capture, rebinding and submission do not build trace
/// metadata. Tracing retains one compact sequence per active configuration.
/// Matching replays share it, even when collected after another rebind.
fn traced_graph<'a>(
    trace: Option<(&'a TraceSink, f64)>,
    cache: &std::sync::OnceLock<TraceSequence>,
    nodes: &[CudaStepGraphNode<'_>],
) -> Option<(&'a TraceSink, f64, TraceSequence)> {
    let (sink, start) = trace?;
    let sequence = cache.get_or_init(|| {
        let mut sequence = TraceSequence::default();
        for node in nodes {
            for launch in &node.prepared.launches {
                let (groups, active) = node.dispatch(launch);
                if active {
                    launch.record_identity(&mut sequence, node.prepared.formed(), groups);
                }
            }
        }
        sequence
    });
    Some((sink, start, sequence.clone()))
}

/// Pure canonical host-gated predicate combining kernel-internal host waits
/// (`InDispatchWait`, inline `await_slot`, ring `LeaseHeader`/`SignalPlane`)
/// and graph Wait boundaries (`TimelineAction::Wait` or host-gated external
/// op). Signal-only timelines (`has_wait_boundary == false`) and ordinary
/// kernels (`has_in_kernel_host_wait == false`) return `false`.
#[inline]
pub(super) fn has_host_gated_step_work(
    has_in_kernel_host_wait: bool,
    has_wait_boundary: bool,
) -> bool {
    has_in_kernel_host_wait || has_wait_boundary
}

/// Single canonical host-gated predicate for a CUDA step graph matching
/// [`CapturedStepGraph::is_cuda_host_gated`] across capture, cached rebind,
/// and direct fallback.
pub(super) fn step_is_cuda_host_gated(
    nodes: &[CudaStepGraphNode<'_>],
    boundaries: &[CudaGraphBoundary<'_>],
) -> bool {
    let has_in_kernel_wait = nodes.iter().any(|node| {
        !node.prepared.launches.is_empty()
            && node
                .prepared
                .formed()
                .prepared()
                .dispatch_layout()
                .has_in_kernel_host_wait()
    });
    let has_wait_boundary = boundaries.iter().any(CudaGraphBoundary::is_host_gated);
    has_host_gated_step_work(has_in_kernel_wait, has_wait_boundary)
}

/// Separates **pre-issue rejection** (zero GPU work was enqueued, so uncaptured
/// `DirectBatch` fallback is safe) from **post-issue / uncertain completion**
/// (GPU work may already have been enqueued; NEVER recapture or resubmit!).
#[derive(Debug)]
pub(crate) enum CudaGraphReplayError {
    /// Rejected before `cuGraphLaunch` / `DirectBatch::replay` was invoked.
    PreIssue(DispatchError),
    /// `replay` or `commit` failed after GPU work may have been enqueued.
    PostIssueUncertain(DispatchError),
    /// A coordinator cannot prove a gate opened. No drain or retry is safe.
    Unfenced(String),
}

impl From<seismic_cuda::direct::WholeStepLaunchError> for CudaGraphReplayError {
    fn from(err: seismic_cuda::direct::WholeStepLaunchError) -> Self {
        match err {
            seismic_cuda::direct::WholeStepLaunchError::NotSubmitted(e) => {
                Self::PreIssue(e.into())
            }
            seismic_cuda::direct::WholeStepLaunchError::IssuedUnfenced(e) => {
                Self::Unfenced(e.to_string())
            }
        }
    }
}

fn collect_unique_pred_tokens<T: Copy + PartialEq>(
    predecessors: &[usize],
    terminal_tokens: &[Vec<T>],
    out: &mut Vec<T>,
) {
    out.clear();
    for &pred_idx in predecessors {
        if let Some(pred_toks) = terminal_tokens.get(pred_idx) {
            for &tok in pred_toks {
                if !out.contains(&tok) {
                    out.push(tok);
                }
            }
        }
    }
}

/// The graph compatibility digest fixes the device, loaded kernel, launch
/// order, block and dynamic shared memory. Rebinding can change the grid or
/// disable a node, but cannot change a captured CUDA dependency edge.
struct CapturedPdlEdge {
    producer: usize,
    consumer: usize,
    wave_capacity: u64,
    admitted: bool,
}

impl CapturedPdlEdge {
    fn matches(&self, nodes: &[CudaStepGraphNode<'_>]) -> bool {
        self.admitted == cuda_pdl_admitted(
            &nodes[self.producer],
            &nodes[self.consumer],
            self.wave_capacity,
        )
    }
}

fn cuda_pdl_admitted(
    producer: &CudaStepGraphNode<'_>,
    consumer: &CudaStepGraphNode<'_>,
    wave_capacity: u64,
) -> bool {
    producer.enabled
        && consumer.enabled
        && producer.prepared.launches.last().is_some_and(|launch| {
            cuda_grid_fits_wave(launch.grid, wave_capacity)
        })
        && consumer.prepared.launches.first().is_some_and(|launch| {
            matches!(launch.grid, ResolvedGrid::Direct(grid) if !grid.contains(&0))
        })
}

fn cuda_grid_fits_wave(grid: ResolvedGrid, capacity: u64) -> bool {
    let ResolvedGrid::Direct(dims) = grid else {
        return false;
    };
    dims.into_iter()
        .try_fold(1u64, u64::checked_mul)
        .is_some_and(|ctas| ctas != 0 && ctas <= capacity)
}

fn cuda_pdl_predecessor(
    sub_idx: usize,
    edge_mode: super::step_graph::EdgeMode,
    predecessors: &[usize],
    programmatic: bool,
) -> Option<usize> {
    match (sub_idx, edge_mode, predecessors, programmatic) {
        (0, super::step_graph::EdgeMode::ProgrammaticOverlap, &[pred], true) => Some(pred),
        _ => None,
    }
}

/// The scheduler authorizes overlap. Only the loaded producer can establish
/// the actual one-wave limit after register allocation and SMEM placement.
fn capture_pdl_edge(
    opened: &crate::backends::CudaOpened,
    nodes: &[CudaStepGraphNode<'_>],
    producer: usize,
    consumer: usize,
) -> Result<Option<CapturedPdlEdge>, DispatchError> {
    let pred = &nodes[producer];
    let Some(last) = pred.prepared.launches.last() else {
        // An empty node forwards dependency tokens but has no launch protocol.
        return Ok(None);
    };
    let FormedCompiledRoute::Cuda { launches, .. } = pred.prepared.formed().route() else {
        unreachable!("all predecessors were captured on this CUDA device");
    };
    let (module, function, _) = launches
        .formed(last.launch_index)
        .expect("formed CUDA module for every launch");
    if !module.programmatic() {
        return Ok(None);
    }
    let Some(threads) = last.block.into_iter().try_fold(1u32, u32::checked_mul) else {
        return Ok(None);
    };
    if threads == 0 {
        return Ok(None);
    }
    let blocks_per_sm = module.active_blocks(
        opened.service(),
        function,
        u64::from(threads),
        u64::from(last.dynamic_smem_bytes),
    )?;
    let wave_capacity = blocks_per_sm.saturating_mul(opened.info().properties.units.get());
    Ok(Some(CapturedPdlEdge {
        producer,
        consumer,
        wave_capacity,
        admitted: cuda_pdl_admitted(pred, &nodes[consumer], wave_capacity),
    }))
}

/// Capture a DAG of [`CudaStepGraphNode`]s into an instantiated CUDA
/// [`DirectGraph`] (`CUgraphExec`), preserving actual physical-DAG predecessor
/// sets via [`seismic_cuda::direct::DirectGraphBuilder::launch_deps`] and
/// checking Programmatic Dependent Launch against the loaded SM90+ kernel.
pub(crate) fn build_cuda_step_graph(
    device: &Arc<DeviceInner>,
    nodes: &[CudaStepGraphNode<'_>],
    boundaries: &[CudaGraphBoundary<'_>],
) -> Result<CudaCapturedStepGraph, DispatchError> {
    let OpenedKind::Cuda(opened) = &device.kind else {
        return Err(DispatchError::DeviceMismatch {
            param: "cuda_graph_capture".to_owned(),
        });
    };

    let pdl_supported = opened.info().compute_capability.major >= 9;
    let mut pdl_edges = Vec::new();
    let mut builder = seismic_cuda::direct::DirectGraphBuilder::new(opened.service())?;
    let mut word_bytes = Vec::new();
    let mut terminal_tokens: Vec<Vec<seismic_cuda::direct::DagToken>> =
        Vec::with_capacity(nodes.len());
    let mut dep_tokens: Vec<seismic_cuda::direct::DagToken> = Vec::new();

    let mut pending = boundaries.iter().peekable();
    let mut barrier = None;
    let mut segment_start = 0;
    let mut has_in_kernel_host_wait = false;
    for node_idx in 0..=nodes.len() {
        while pending.peek().is_some_and(|b| b.before == node_idx) {
            // Include all terminals, even producers overlapped by PDL.
            // A consecutive boundary waits on the preceding boundary.
            dep_tokens.clear();
            for (offset, terminal) in terminal_tokens[segment_start..].iter().enumerate() {
                if !nodes[segment_start + offset].prepared.launches.is_empty() {
                    dep_tokens.extend_from_slice(terminal);
                }
            }
            if dep_tokens.is_empty() { dep_tokens.extend(barrier); }
            barrier = Some(pending.next().unwrap().append(&mut builder, &dep_tokens)?);
            segment_start = node_idx;
        }
        let Some(node) = nodes.get(node_idx) else { break };
        let FormedCompiledRoute::Cuda { launches, .. } = node.prepared.formed().route() else {
            return Err(DispatchError::DeviceMismatch {
                param: "cuda_graph_capture_kernel".to_owned(),
            });
        };
        if node.prepared.launches.is_empty() {
            let mut forwarded = Vec::new();
            collect_unique_pred_tokens(node.predecessors, &terminal_tokens, &mut forwarded);
            terminal_tokens.push(forwarded);
            continue;
        }
        has_in_kernel_host_wait |= node
            .prepared
            .formed()
            .prepared()
            .dispatch_layout()
            .has_in_kernel_host_wait();
        pack_words_le_into(&node.prepared.words, &mut word_bytes);
        let typed: Vec<(&seismic_cuda::Buffer, u64)> = node
            .prepared
            .buffer_bindings
            .iter()
            .map(|(alloc, off)| (crate::backends::cuda_buffer(alloc), *off))
            .collect();
        let mut last_token: Option<seismic_cuda::direct::DagToken> = None;

        for (sub_idx, launch) in node.prepared.launches.iter().enumerate() {
            let (groups, active) = node.dispatch(launch);
            let (module, function, _) = launches
                .formed(launch.launch_index)
                .expect("formed CUDA module for every launch");
            let block = [
                u64::from(launch.block[0].max(1)),
                u64::from(launch.block[1].max(1)),
                u64::from(launch.block[2].max(1)),
            ];
            let direct_launch = seismic_cuda::direct::DirectLaunch {
                module,
                function,
                buffers: &typed,
                words: &word_bytes,
                scalar_results: None,
                grid: groups,
                block,
                shared_bytes: u64::from(launch.dynamic_smem_bytes),
            };
            dep_tokens.clear();
            if sub_idx == 0 {
                collect_unique_pred_tokens(node.predecessors, &terminal_tokens, &mut dep_tokens);
                if let Some(fence) = barrier {
                    if !node.predecessors.iter().any(|&pred| pred >= segment_start
                        && !nodes[pred].prepared.launches.is_empty())
                    {
                        dep_tokens.push(fence);
                    }
                }
            } else if let Some(prev_tok) = last_token {
                dep_tokens.push(prev_tok);
            }
            let mut allow_pdl = false;
            if let Some(pred) = cuda_pdl_predecessor(
                sub_idx,
                node.edge_mode,
                node.predecessors,
                pdl_supported && module.programmatic() && dep_tokens.len() == 1,
            ) {
                if let Some(edge) = capture_pdl_edge(opened, nodes, pred, node_idx)? {
                    allow_pdl = edge.admitted;
                    pdl_edges.push(edge);
                }
            }
            let (_idx, tok) =
                builder.launch_deps(&direct_launch, &[], &dep_tokens, allow_pdl, active)?;
            last_token = Some(tok);
        }
        terminal_tokens.push(last_token.into_iter().collect());
    }

    assert!(pending.next().is_none(), "boundary outside topological kernel order");
    // Mark after all `launch_deps` nodes are recorded so `DirectGraph::is_host_gated()`
    // covers in-kernel ring waits without altering unrelated layers' explicit PDL edges.
    if has_in_kernel_host_wait {
        builder.mark_host_gated();
    }
    let graph = builder.instantiate()?;
    Ok(CudaCapturedStepGraph {
        sequence: Default::default(), graph, pdl_edges,
        boundaries: boundaries.iter().map(CudaGraphBoundary::layout).collect(),
    })
}

/// Resolve the outcome of `DirectBatch::replay` across host-gated, traced, and
/// collective-enrolled CUDA step graphs BEFORE touching stream drain.
///
/// - Pre-issue (non-unfenced) errors return [`CudaGraphReplayError::PreIssue`]
///   immediately without notifying peers or quarantining the host gate.
/// - Collective-enrolled graphs ALWAYS notify the rank first
///   (`notify_rank(replay.is_ok())`) before unwinding or fencing; if peer
///   release is unproved (`Err`) OR `replay` failed unfenced on a host-gated
///   graph, the host gate is quarantined and [`CudaGraphReplayError::Unfenced`]
///   is returned so callers NEVER enter a blind stream drain.
/// - Traced (non-collective) host-gated graphs with an unfenced `replay` error
///   likewise quarantine the host gate and return
///   [`CudaGraphReplayError::Unfenced`] (NEVER [`CudaGraphReplayError::PostIssueUncertain`]).
pub(super) fn resolve_cuda_replay_attempt(
    replay: Result<(), ExecutionError>,
    host_gated: bool,
    notify_rank: Option<&dyn Fn(bool) -> Result<(), String>>,
    quarantine_host_gate: impl FnOnce(&str),
) -> Result<(), CudaGraphReplayError> {
    if let Err(error) = &replay {
        if !error.is_unfenced() {
            return Err(CudaGraphReplayError::PreIssue(
                replay.unwrap_err().into(),
            ));
        }
    }
    if let Some(notify) = notify_rank {
        // A launch error can follow a successful enqueue. Report it before
        // unwinding or fencing so the coordinator can also release peers.
        if let Err(reason) = notify(replay.is_ok()) {
            // A peer may still be parked. Retain the entire issued prefix,
            // including dependencies, without entering a stream drain.
            let cause = match replay {
                Ok(()) => reason,
                Err(error) => format!("{reason}, CUDA replay failed: {error}"),
            };
            quarantine_host_gate(&cause);
            return Err(CudaGraphReplayError::Unfenced(cause));
        }
    }
    match replay {
        Ok(()) => Ok(()),
        Err(error) => {
            if host_gated {
                let cause = error.to_string();
                quarantine_host_gate(&cause);
                Err(CudaGraphReplayError::Unfenced(cause))
            } else {
                Err(CudaGraphReplayError::PostIssueUncertain(error.into()))
            }
        }
    }
}

/// Replay a newly captured [`CudaCapturedStepGraph`] directly via `cuGraphLaunch`
/// without redundant parameter rebinding.
///
/// Errors before `batch.replay` are returned as [`CudaGraphReplayError::PreIssue`];
/// errors during `batch.replay` or `batch.commit` are returned as
/// [`CudaGraphReplayError::PostIssueUncertain`] so callers NEVER retry or fall
/// back after GPU work may have been enqueued.
pub(crate) fn replay_cuda_step_graph(
    device: &Arc<DeviceInner>,
    cached: &CudaCapturedStepGraph,
    trace: Option<(&TraceSink, f64, TraceSequence)>,
    after: &[Arc<dyn DeviceCompletion>],
    collective_graph: Option<&super::step_graph::RankCollectiveGraph>,
) -> Result<BackendSubmission, CudaGraphReplayError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::Submit, || device.device_id().to_string());
    let OpenedKind::Cuda(opened) = &device.kind else {
        return Err(CudaGraphReplayError::PreIssue(
            DispatchError::DeviceMismatch {
                param: "cuda_graph_replay".to_owned(),
            },
        ));
    };
    if cached.graph.is_host_gated() && trace.is_none() && collective_graph.is_none() {
        let mut after_cuda = Vec::with_capacity(after.len());
        for fence in after {
            match fence.native().map(|r| r.committed()) {
                Some(Committed::Cuda(previous)) => after_cuda.push(previous),
                _ => fence
                    .ended()
                    .map_err(|e| CudaGraphReplayError::PreIssue(e.into()))?,
            }
        }
        let pending = seismic_cuda::direct::DirectBatch::launch_whole_step_no_sync(
            opened.service(),
            seismic_cuda::NativeStream::Compute,
            &cached.graph,
            &after_cuda,
        )?;
        device.ran_work();
        return Ok(BackendSubmission::Cuda(pending));
    }
    let mut batch = if trace.is_some() {
        seismic_cuda::direct::DirectBatch::new(
            opened.service(),
            seismic_cuda::NativeStream::Compute,
        )
    } else {
        seismic_cuda::direct::DirectBatch::unobserved(
            opened.service(),
            seismic_cuda::NativeStream::Compute,
        )
    }
    .map_err(|e| CudaGraphReplayError::PreIssue(e.into()))?;
    for fence in after {
        match fence.native().map(|r| r.committed()) {
            Some(Committed::Cuda(previous)) => batch.follow(previous),
            _ => fence.ended(),
        }.map_err(|e| CudaGraphReplayError::PreIssue(e.into()))?;
    }
    let mut batch = Some(batch);
    let replay = batch
        .as_mut()
        .expect("batch present for CUDA graph replay")
        .replay(&cached.graph);
    let notify_cb = collective_graph.map(|rank| move |certain| rank.issued(certain));
    let notify_rank = notify_cb
        .as_ref()
        .map(|cb| cb as &dyn Fn(bool) -> Result<(), String>);
    resolve_cuda_replay_attempt(
        replay,
        cached.graph.is_host_gated(),
        notify_rank,
        |cause| {
            batch
                .take()
                .expect("batch quarantined at most once")
                .quarantine_host_gate(cause);
        },
    )?;
    let batch = batch.expect("batch remains live after successful CUDA graph replay");
    device.ran_work();
    let pending = if cached.graph.is_host_gated() {
        batch
            .commit_no_sync()
            .map_err(|e| CudaGraphReplayError::Unfenced(e.to_string()))?
    } else {
        batch
            .commit()
            .map_err(|e| CudaGraphReplayError::PostIssueUncertain(e.into()))?
    };
    if let Some((sink, encode_start, sequence)) = trace {
        let route = Arc::new(RouteSubmission::Committed(Committed::Cuda(pending)));
        sink.record(
            Arc::clone(&route),
            IssueCounts { sequence, dispatches: cached.graph.enabled_launches(), graph_replays: 1 },
            Vec::new(), encode_start, host_seconds(),
        );
        Ok(BackendSubmission::Traced(route))
    } else {
        Ok(BackendSubmission::Cuda(pending))
    }
}

/// Bind the privately removed CUDA executable before taking queue order.
/// Updating a previous launch may pace behind it or release module owners.
/// No work is issued here. A changed PDL edge or node count needs capture.
pub(crate) fn rebind_cuda_step_graph(
    device: &Arc<DeviceInner>,
    cached: &mut CudaCapturedStepGraph,
    nodes: &[CudaStepGraphNode<'_>],
    boundaries: &[CudaGraphBoundary<'_>],
    rebind_kernels: bool,
) -> Result<bool, DispatchError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::Rebind, || device.device_id().to_string());
    let OpenedKind::Cuda(opened) = &device.kind else {
        return Err(DispatchError::DeviceMismatch {
            param: "cuda_graph_rebind".to_owned(),
        });
    };
    if rebind_kernels {
        let total_launches: usize = nodes.iter().map(|n| n.prepared.launches.len()).sum();
        if total_launches != cached.graph.nodes()
            || !cached.pdl_edges.iter().all(|edge| edge.matches(nodes))
        {
            return Ok(false);
        }
    }

    if cached.boundaries.len() != boundaries.len()
        || !cached.boundaries.iter().zip(boundaries).all(|(key, b)| *key == b.layout()) {
        return Ok(false);
    }
    let timeline_bindings: Vec<seismic_cuda::direct::DirectTimelineBinding<'_>> = boundaries
        .iter()
        .filter_map(CudaGraphBoundary::as_direct_timeline_binding)
        .collect();
    if !timeline_bindings.is_empty() || cached.graph.words() != 0 {
        cached.graph.bind_timelines(&timeline_bindings)?;
    }
    let mut external_index = 0;
    for boundary in boundaries {
        if let CudaBoundaryOp::External(op) = &boundary.operation {
            cached.graph.bind_external_op(external_index, op)?;
            external_index += 1;
        }
    }

    if !rebind_kernels {
        return Ok(true);
    }
    let mut word_bytes = Vec::new();
    let mut node_idx = 0usize;
    for node in nodes {
        let FormedCompiledRoute::Cuda { launches, .. } = node.prepared.formed().route() else {
            return Err(DispatchError::DeviceMismatch {
                param: "cuda_graph_rebind_kernel".to_owned(),
            });
        };
        pack_words_le_into(&node.prepared.words, &mut word_bytes);
        let typed: Vec<(&seismic_cuda::Buffer, u64)> = node
            .prepared
            .buffer_bindings
            .iter()
            .map(|(alloc, off)| (crate::backends::cuda_buffer(alloc), *off))
            .collect();
        for launch in &node.prepared.launches {
            let (groups, active) = node.dispatch(launch);
            let (module, function, _) = launches
                .formed(launch.launch_index)
                .expect("formed CUDA module for every launch");
            let block = [
                u64::from(launch.block[0].max(1)),
                u64::from(launch.block[1].max(1)),
                u64::from(launch.block[2].max(1)),
            ];
            let direct_launch = seismic_cuda::direct::DirectLaunch {
                module,
                function,
                buffers: &typed,
                words: &word_bytes,
                scalar_results: None,
                grid: groups,
                block,
                shared_bytes: u64::from(launch.dynamic_smem_bytes),
            };
            cached
                .graph
                .bind(opened.service(), node_idx, &direct_launch, active)?;
            node_idx += 1;
        }
    }

    cached.sequence.take();
    Ok(true)
}

/// One physical order for secondary command recording and later argument
/// updates. A repeated kernel index still consumes one block per active slice.
#[cfg(not(target_os = "macos"))]
fn visit_vulkan_graph_launches(
    nodes: &[CudaStepGraphNode<'_>],
    mut visit: impl FnMut(
        &CudaStepGraphNode<'_>,
        &PreparedKernelLaunch,
        &seismic_vulkan::direct::DirectLaunch<'_>,
    ) -> Result<(), DispatchError>,
) -> Result<(), DispatchError> {
    let mut word_bytes = Vec::new();
    let mut typed_bufs = VulkanTypedScratch::new();
    for node in nodes {
        let FormedCompiledRoute::Vulkan { launches, .. } = node.prepared.formed().route() else {
            return Err(DispatchError::DeviceMismatch {
                param: "vulkan_graph_capture_kernel".to_owned(),
            });
        };
        if !node.enabled || node.prepared.launches.is_empty() {
            continue;
        }
        pack_words_le_into(&node.prepared.words, &mut word_bytes);
        typed_bufs.with_bindings(&node.prepared.buffer_bindings, |typed| {
            for launch in &node.prepared.launches {
                let (groups, active) = node.dispatch(launch);
                if !active { continue; }
                let indirect_grid = match launch.grid {
                    ResolvedGrid::Direct(_) => None,
                    ResolvedGrid::Indirect { command, .. } => Some(typed[command.ordinal()]),
                };
                let (module, function, _) = launches
                    .formed(launch.launch_index)
                    .expect("formed Vulkan module for every launch");
                let direct_launch = seismic_vulkan::direct::DirectLaunch {
                    module,
                    function,
                    buffers: typed,
                    words: &word_bytes,
                    scalar_results: None,
                    groups,
                    grid: indirect_grid,
                };
                visit(node, launch, &direct_launch)?;
            }
            Ok::<(), DispatchError>(())
        })?;
    }

    Ok(())
}

/// Capture a topological sequence of [`CudaStepGraphNode`]s into a Vulkan
/// [`seismic_vulkan::direct::DirectGraph`] (`SIMULTANEOUS_USE` secondary CB).
#[cfg(not(target_os = "macos"))]
pub(crate) fn build_vulkan_step_graph(
    device: &Arc<DeviceInner>,
    nodes: &[CudaStepGraphNode<'_>],
) -> Result<VulkanCapturedStepGraph, DispatchError> {
    let OpenedKind::Vulkan(opened) = &device.kind else {
        return Err(DispatchError::DeviceMismatch {
            param: "vulkan_graph_capture".to_owned(),
        });
    };

    let mut builder = seismic_vulkan::direct::DirectGraphBuilder::new(opened.service())?;
    let mut recording = vulkan::GraphRecording::default();

    visit_vulkan_graph_launches(nodes, |node, launch, direct| {
        let kernel = node.prepared.formed();
        recording.launch(
            &mut builder,
            opened,
            &kernel.launch_keys()[launch.launch_index],
            direct,
            launch.dispatch_base,
        )?;
        Ok(())
    })?;

    let graph = builder.instantiate()?;
    Ok(VulkanCapturedStepGraph {
        graph,
        plan: recording.finish(),
        sequence: Default::default(),
    })
}

/// Replay a captured graph using its measured queue boundaries. No argument
/// blocks change on initial capture or an exact cache hit.
#[cfg(not(target_os = "macos"))]
pub(crate) fn replay_vulkan_step_graph(
    device: &Arc<DeviceInner>,
    cached: &VulkanCapturedStepGraph,
    trace: Option<(&TraceSink, f64, TraceSequence)>,
    after: &[Arc<dyn DeviceCompletion>],
) -> Result<BackendSubmission, CudaGraphReplayError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::Submit, || device.device_id().to_string());
    let OpenedKind::Vulkan(opened) = &device.kind else {
        return Err(CudaGraphReplayError::PreIssue(
            DispatchError::DeviceMismatch {
                param: "vulkan_graph_replay".to_owned(),
            },
        ));
    };
    cached.plan.replay(
        opened,
        device,
        vulkan::Bindings::Existing(&cached.graph),
        trace,
        after,
    )
}

/// Update changed argument blocks on a cached [`VulkanCapturedStepGraph`] via
/// [`DirectBatch::rebind`] (queue-ordered `vkCmdUpdateBuffer` only where bytes
/// changed) and replay via `vkCmdExecuteCommands`. The graph cache admits
/// word-only updates after exact per-node launch and buffer comparison.
#[cfg(not(target_os = "macos"))]
pub(super) fn rebind_and_replay_vulkan_step_graph(
    device: &Arc<DeviceInner>,
    cached: &mut VulkanCapturedStepGraph,
    nodes: &[CudaStepGraphNode<'_>],
    trace: Option<(&TraceSink, f64)>,
    after: &[Arc<dyn DeviceCompletion>],
) -> Result<BackendSubmission, CudaGraphReplayError> {
        let _host_phase = crate::host_trace::device_phase(crate::host_trace::Phase::Rebind, || device.device_id().to_string());
    let OpenedKind::Vulkan(opened) = &device.kind else {
        return Err(CudaGraphReplayError::PreIssue(
            DispatchError::DeviceMismatch {
                param: "vulkan_graph_rebind".to_owned(),
            },
        ));
    };
    let mut blocks = Vec::with_capacity(cached.graph.launches());
    visit_vulkan_graph_launches(nodes, |_, _, direct| {
        blocks.push(direct.argument_block());
        Ok(())
    }).map_err(CudaGraphReplayError::PreIssue)?;
    assert_eq!(blocks.len(), cached.graph.launches());
    let _submit = crate::host_trace::device_phase(crate::host_trace::Phase::Submit, || device.device_id().to_string());
    let result = cached.plan.replay(
        opened,
        device,
        vulkan::Bindings::Update(&mut cached.graph, blocks),
        traced_graph(trace, &cached.sequence, nodes),
        after,
    );
    if result.is_err() {
        // A failed primary may have advanced the host copy of its argument
        // blocks before the matching device write was committed.
        cached.graph.unbind();
    }
    result
}

/// Capture a step graph for either CUDA (`CUgraphExec`) or Vulkan (`DirectGraph`).
pub(crate) fn build_step_graph(
    device: &Arc<DeviceInner>,
    nodes: &[CudaStepGraphNode<'_>],
    boundaries: &[CudaGraphBoundary<'_>],
) -> Result<CapturedStepGraph, DispatchError> {
    match &device.kind {
        OpenedKind::Cuda(_) => build_cuda_step_graph(device, nodes, boundaries).map(CapturedStepGraph::Cuda),
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(_) => {
            build_vulkan_step_graph(device, nodes).map(CapturedStepGraph::Vulkan)
        }
        _ => Err(DispatchError::DeviceMismatch {
            param: "step_graph_capture".to_owned(),
        }),
    }
}

/// Replay a cached [`CapturedStepGraph`] directly without rebinding.
pub(crate) fn replay_step_graph(
    device: &Arc<DeviceInner>,
    cached: &CapturedStepGraph,
    nodes: &[CudaStepGraphNode<'_>],
    trace: Option<(&TraceSink, f64)>,
    after: &[Arc<dyn DeviceCompletion>],
    collective_graph: Option<&super::step_graph::RankCollectiveGraph>,
) -> Result<BackendSubmission, CudaGraphReplayError> {
    match cached {
        CapturedStepGraph::Cuda(g) => replay_cuda_step_graph(device, g, traced_graph(trace, &g.sequence, nodes), after, collective_graph),
        #[cfg(not(target_os = "macos"))]
        CapturedStepGraph::Vulkan(g) => replay_vulkan_step_graph(device, g, traced_graph(trace, &g.sequence, nodes), after),
    }
}

/// Enqueue a formed Seismic kernel on `device`, discharging all
/// [`BindObligation`]s via `formed.prepared().index_cache()`, packing the
/// compiled `DirectLaunchAbi`, and submitting all launches in one batch.
pub fn enqueue_formed(
    device: &Arc<DeviceInner>,
    formed: &FormedCompiledKernel,
    args: &DispatchArgs<'_>,
) -> Result<PendingDispatch, DispatchError> {
    enqueue_formed_impl(device, KernelPin::Step(formed), args, None, || {})
}

/// Enqueue against explicit memory charges. The hook transfers moved
/// arguments only once all binding and pre-issue reservations have succeeded.
/// It runs under the submission lock and must only update host ownership.
pub fn enqueue_formed_with_commit(
    device: &Arc<DeviceInner>,
    formed: &FormedCompiledKernel,
    args: &DispatchArgs<'_>,
    charges: &crate::memory::Charges,
    before_issuing: impl FnOnce(),
) -> Result<PendingDispatch, DispatchError> {
    enqueue_formed_impl(device, KernelPin::Step(formed), args, Some(charges), before_issuing)
}

/// Only replayable measurements can consume a measured entry. Never
/// expose its formed kernel through the ordinary dispatch batch.
pub struct MeasurementBatch {
    batch: DispatchBatch,
    implementations: Vec<seismic_measure::MeasuredImplementation>,
}

impl MeasurementBatch {
    pub fn new(device: &Arc<DeviceInner>) -> Self {
        Self { batch: DispatchBatch::new(device), implementations: Vec::new() }
    }

    pub fn enqueue(
        &mut self,
        entry: &super::step_graph::builder::MeasuredEntry,
        args: &DispatchArgs<'_>,
    ) -> Result<(), DispatchError> {
        self.batch.enqueue(&entry.kernel, args)?;
        self.implementations.push(entry.evidence.clone());
        Ok(())
    }

    pub fn launches(&self) -> impl Iterator<Item = &PreparedKernelLaunch> {
        self.batch.launches()
    }

    pub fn into_replay(self, charges: &crate::memory::Charges) -> Result<ReplayBatch, DispatchError> {
        let mut replay = self.batch.into_replay(charges)?;
        assert_eq!(replay.calls.len(), self.implementations.len());
        replay.implementations = self.implementations.into();
        Ok(replay)
    }
}

/// A sequence of typed calls in issue order. Argument borrows end at enqueue.
/// The prepared bindings retain their tensors, proofs and formed kernels until
/// the group can be submitted under one reservation and one completion.
pub struct DispatchBatch {
    device: Arc<DeviceInner>,
    kernels: Vec<UnboundPreparedLaunch<'static>>,
    boundaries: Vec<(usize, crate::native::timeline::TimelineOperation)>,
    writes: StepProducerOverlay,
    has_tickets: bool,
}

impl DispatchBatch {
    pub fn new(device: &Arc<DeviceInner>) -> Self {
        Self {
            device: Arc::clone(device),
            kernels: Vec::new(),
            boundaries: Vec::new(),
            writes: StepProducerOverlay::default(),
            has_tickets: false,
        }
    }

    /// Ordered host interaction between two groups of prepared launches.
    pub fn timeline(&mut self, operation: crate::native::timeline::TimelineOperation) -> Result<(), DispatchError> {
        if !operation.belongs_to(&self.device) {
            return Err(DispatchError::DeviceMismatch { param: "timeline".into() });
        }
        self.boundaries.push((self.kernels.len(), operation));
        Ok(())
    }

    pub fn enqueue(
        &mut self,
        formed: &Arc<FormedCompiledKernel>,
        args: &DispatchArgs<'_>,
    ) -> Result<(), DispatchError> {
        require_executable(&self.device, formed)?;
        if self.kernels.is_empty() {
            self.device.pending_slab_repairs.flush()?;
        }
        let node = u32::try_from(self.kernels.len()).map_err(|_| {
            ExecutionError::SubmissionFailed("batch exceeds the node identifier space".into())
        })?;
        let launch = prepare_launch_destinations(
            &self.device, KernelPin::Batch(Arc::clone(formed)), args, Some(self.writes.as_view()), Destinations::Batch,
        )?;
        self.writes.record_node_for(
            super::step_graph::StepNodeId(node),
            &launch.written_ranges,
            &launch.planned_producer_certs,
        );
        self.has_tickets |= args.params.iter()
            .any(|(_, value)| matches!(value, BoundArg::Ring(_) | BoundArg::Lease(_)));
        self.kernels.push(launch);
        Ok(())
    }

    /// The resolved launches in submission order. Inspecting a batch neither
    /// allocates scratch nor repeats the selection or binding pass.
    pub fn launches(&self) -> impl Iterator<Item = &PreparedKernelLaunch> {
        self.kernels.iter().flat_map(|call| &call.launches)
    }

    pub fn submit(self) -> Result<PendingDispatch, DispatchError> {
        self.submit_to(DispatchQueue::Compute, None).map(|(pending, _)| pending)
    }

    pub fn submit_with_charges(
        self,
        charges: &crate::memory::Charges,
    ) -> Result<PendingDispatch, DispatchError> {
        self.submit_to(DispatchQueue::Compute, Some(charges)).map(|(pending, _)| pending)
    }

    /// Wait on an optional upstream transfer on the GPU. The returned fence
    /// orders downstream transfers after every launch in the batch.
    pub fn submit_on_fill(
        self,
        charges: &crate::memory::Charges,
        wait: Option<&TransferSync>,
    ) -> Result<(PendingDispatch, TransferSync), DispatchError> {
        let (pending, sync) = self.submit_to(DispatchQueue::Fill(wait), Some(charges))?;
        Ok((pending, sync.expect("nonempty CUDA fill always records an event")))
    }

    /// Launches run in order, so they can reuse one peak-sized scratch region.
    fn bind(
        &mut self,
        charges: Option<&crate::memory::Charges>,
    ) -> Result<Vec<PreparedLaunch<'static>>, DispatchError> {
        self.device.pending_slab_repairs.flush()?;
        let peak = self.kernels.iter()
            .map(|launch| launch.scratch_padded_bytes)
            .max().unwrap_or(0);
        let scratch = dispatch_scratch(&self.device, charges, peak)?;
        let mut calls = Vec::with_capacity(self.kernels.len());
        for unbound in self.kernels.drain(..) {
            let backing = scratch.as_ref().map(|alloc| (alloc, 0));
            let prepared = unbound.bind_scratch(backing, Vec::new())?;
            calls.push(prepared);
        }
        if let Some(scratch) = scratch {
            calls[0].temp_scratch_allocs.push(scratch);
        }
        Ok(calls)
    }

    fn submit_to(
        mut self,
        queue: DispatchQueue<'_>,
        charges: Option<&crate::memory::Charges>,
    ) -> Result<(PendingDispatch, Option<TransferSync>), DispatchError> {
        if !self.boundaries.is_empty() && !matches!(queue, DispatchQueue::Compute) {
            return Err(ExecutionError::SubmissionFailed("host timeline operations require the compute queue".into()).into());
        }
        let mut calls = self.bind(charges)?;
        let target = if self.boundaries.is_empty() {
            queue
        } else {
            let mut first = 0;
            let prefixes = self.boundaries.into_iter().map(|(end, operation)| {
                let access = DispatchStorage::access(&calls[first..end]);
                first = end;
                TimelinePrefix { end, operation, access }
            }).collect();
            DispatchQueue::Timeline { prefixes, tail: DispatchStorage::access(&calls[first..]) }
        };
        let (storage, pins) = DispatchStorage::take(&mut calls);
        issue_dispatches(&self.device, &calls, storage, pins, target, Vec::new(), || {})
    }

    /// Freeze a repeatable measurement. Keep immutable index inputs pinned
    /// for every replay slot and every outstanding submission. A ticket or
    /// a proof whose input changes cannot be reused across invocations.
    pub fn into_replay(
        mut self,
        charges: &crate::memory::Charges,
    ) -> Result<ReplayBatch, DispatchError> {
        if self.device.qualification.is_some() {
            return Err(ExecutionError::SubmissionFailed(
                "private sessions do not authorize benchmark replay".into(),
            ).into());
        }
        if self.has_tickets || !self.boundaries.is_empty() {
            return Err(ExecutionError::SubmissionFailed(
                "replay requires ordinary bindings with no live tickets or host timeline operations".into(),
            ).into());
        }
        let mut calls = self.bind(Some(charges))?;
        if calls.iter().any(|call| call.formed().prepared().dispatch_layout().has_ring_actions()) {
            return Err(ExecutionError::SubmissionFailed(
                "replay cannot reuse a live ring epoch".into(),
            ).into());
        }
        let device = self.device;
        let (mut storage, pins) = DispatchStorage::take(&mut calls);
        if !pins.is_empty() {
            if pins.iter().flat_map(ExecutionHazardPin::pinned_generations)
                .any(|(id, _)| storage.written_alloc_ids.binary_search(id).is_ok())
            {
                return Err(ExecutionError::SubmissionFailed(
                    "replay writes a pinned input and needs fresh validation".into(),
                ).into());
            }
            Arc::get_mut(&mut storage).expect("unshared replay bindings")._input_pins =
                Some(Arc::from(pins));
        }
        Ok(ReplayBatch { device, calls, storage, implementations: Arc::default() })
    }
}

fn dispatch_scratch(
    device: &Arc<DeviceInner>,
    charges: Option<&crate::memory::Charges>,
    bytes: u64,
) -> Result<Option<Arc<Allocation>>, DispatchError> {
    if charges.is_some_and(|charges| !Arc::ptr_eq(charges.device(), device)) {
        return Err(DispatchError::DeviceMismatch { param: "dispatch charges".into() });
    }
    if bytes == 0 {
        return Ok(None);
    }
    let tally = OnceLock::new();
    let charges = charges.unwrap_or_else(|| tally.get_or_init(|| crate::memory::Charges::tally(device)));
    allocate_device_scratch_buffer(device, charges, bytes).map(Some)
}

/// Fully bound, repeatable compute calls. Multiple outstanding submissions
/// share their bindings safely because they run on the same ordered queue.
pub struct ReplayBatch {
    implementations: Arc<[seismic_measure::MeasuredImplementation]>,
    device: Arc<DeviceInner>,
    calls: Vec<PreparedLaunch<'static>>,
    storage: Arc<DispatchStorage>,
}

impl ReplayBatch {
    pub fn measured_implementations(&self) -> &[seismic_measure::MeasuredImplementation] {
        &self.implementations
    }

    #[cfg(test)]
    fn calls(&self) -> &[PreparedLaunch<'static>] {
        &self.calls
    }

    pub fn submit(&self, passes: usize) -> Result<PendingDispatch, DispatchError> {
        self.run(passes, None)
    }

    pub fn submit_measured(
        &self,
        passes: usize,
    ) -> Result<(PendingDispatch, crate::native::trace::BatchTiming), DispatchError> {
        let timing = crate::native::trace::BatchTiming::new();
        let pending = self.run(passes, Some(timing.sink()))?;
        Ok((pending, timing))
    }

    fn run(
        &self,
        passes: usize,
        trace: Option<Arc<TraceSink>>,
    ) -> Result<PendingDispatch, DispatchError> {
        self.device.pending_slab_repairs.flush()?;
        issue_dispatches(
            &self.device, &self.calls, self.storage.clone(), Vec::new(),
            DispatchQueue::Replay { passes, trace }, Vec::new(), || {},
        ).map(|(pending, _)| pending)
    }

    /// Measure the requested direct replay once. Only a private, stable
    /// output and the exact resident inputs can qualify a comparison.
    pub fn observe_candidate<K>(
        &self,
        challenge: &super::step_graph::builder::KernelChallenge<K>,
        candidate: usize,
        expected: &[u8],
        member: &FormedCompiledKernel,
    ) -> Result<crate::operational::ReplayObservation, String> {
        use sha2::{Digest, Sha256};
        let [call] = self.calls.as_slice() else {
            return Err("a paired observation needs exactly one complete entry".into());
        };
        let kernel = call.formed();
        let layout = kernel.prepared().dispatch_layout();
        let dispatch = layout.manifest.as_ref().expect("sealed dispatch manifest").graph_compat_digest;
        let admitted = challenge.candidates().get(candidate).ok_or("unknown challenge member")?;
        if !std::ptr::eq(kernel, member) || dispatch != admitted.dispatch_digest {
            return Err("replay does not bind this challenge member".into());
        }
        let [written] = call.written_ranges.as_slice() else {
            return Err("replay needs one private output".into());
        };
        let mut bindings = Vec::new();
        let mut inputs = Vec::new();
        let mut output = None;
        for param in &layout.tensor_params {
            if param.is_slab || !param.aux_planes.is_empty() || param.multi_plane.is_some() {
                return Err("operational replay requires ordinary single-plane bindings".into());
            }
            let (storage, offset) = &call.buffer_bindings[param.buffer_ordinal];
            let mut views = self.storage.tensors.iter().filter(|view| {
                Arc::ptr_eq(view.allocation(), storage) && view.byte_offset() == *offset
            });
            let view = views.next().ok_or("missing resident tensor view")?;
            let mut geometry = tensor_geometry(view);
            if views.any(|v| tensor_geometry(v) != geometry) {
                return Err("ambiguous resident tensor view".into());
            }
            let generation = storage.effective_write_generation()
                .ok_or("untracked external writes prevent replay qualification")?;
            let epoch = match param.source {
                DispatchTensorSource::Parameter(TensorAccess::Shared, _) => {
                    inputs.push((storage, generation));
                    Some(generation)
                }
                DispatchTensorSource::Parameter(TensorAccess::Mutable, _) => {
                    if output.replace(view).is_some()
                        || WrittenByteRange::from_geometry(&geometry) != *written
                    {
                        return Err("replay output does not match the only declared write".into());
                    }
                    // The two private destinations have different identities.
                    // Their incoming bytes and complete view geometry must match.
                    geometry.allocation_id = 0;
                    geometry.slab_lease = None;
                    None
                }
                _ => return Err("binding cannot participate in a private replay".into()),
            };
            bindings.push((&param.name, geometry, epoch));
        }
        let output = output.ok_or("missing private replay destination")?;
        if inputs.iter().any(|(a, _)| a.shares_access_with(output.allocation())) {
            return Err("replay destination shares storage with an input".into());
        }
        let mut launches = Vec::new();
        for launch in call.launches() {
            let ResolvedGrid::Direct(grid) = launch.grid else {
                return Err("indirect replay needs a resolved issue witness".into());
            };
            launches.push((launch.launch_index, grid, launch.block, launch.dynamic_smem_bytes));
        }
        let verify = || -> Result<(), String> {
            if output.read_to_host().map_err(|e| e.to_string())? != expected {
                return Err("replay destination differs from the validated fixed point".into());
            }
            if inputs.iter().any(|(a, generation)| a.effective_write_generation() != Some(*generation)) {
                return Err("resident inputs changed during replay".into());
            }
            Ok(())
        };
        let request = Sha256::new().chain_update(b"seismic.checked-resident-replay.v1")
            .chain_update(challenge.problem_key())
            .chain_update(postcard::to_allocvec(&(bindings, call.words())).map_err(|e| e.to_string())?)
            .chain_update(expected).finalize().into();
        let program = Sha256::digest(postcard::to_allocvec(&(
            &kernel.artifact_identity().0, dispatch, launches,
        )).map_err(|e| e.to_string())?).into();
        let mut physical = Sha256::new();
        for (allocation, offset) in &call.buffer_bindings {
            physical.update(allocation.identity().to_le_bytes());
            physical.update(offset.to_le_bytes());
        }
        let scope = crate::operational::ReplayScope {
            opening: self.device.device_id(), request, program,
            bindings: physical.finalize().into(),
        };
        verify()?;
        let (pending, timing) = self.submit_measured(1).map_err(|e| e.to_string())?;
        pending.wait().map_err(|e| e.to_string())?;
        let seconds = timing.device_seconds().map_err(|e| e.to_string())?;
        verify()?;
        scope.observe(seconds * 1e9)
    }

    /// Retain the measured tensors but obtain distinct scratch for another
    /// gauge slot. All device allocation happens outside the timed interval.
    pub fn fresh(&self, charges: &crate::memory::Charges) -> Result<Self, DispatchError> {
        let peak = self.calls.iter()
            .map(|launch| launch.scratch_padded_bytes)
            .max().unwrap_or(0);
        let scratch = dispatch_scratch(&self.device, Some(charges), peak)?;
        let mut calls = Vec::with_capacity(self.calls.len());
        for launch in &self.calls {
            let mut fresh = PreparedLaunch {
                #[cfg(not(target_os = "macos"))]
                vulkan_rings: VulkanRings::default(),
                selection: launch.selection.clone(),
                launches: launch.launches.clone(),
                buffer_bindings: launch.buffer_bindings.clone(),
                words: launch.words.clone(),
                scratch_padded_bytes: launch.scratch_padded_bytes,
                scratch_slots: launch.scratch_slots.clone(),
                written_ranges: launch.written_ranges.clone(),
                written_allocations: launch.written_allocations.clone(),
                planned_producer_certs: launch.planned_producer_certs.clone(),
                retained_tensors: Vec::new(),
                hazard_pins: Vec::new(),
                weight_proofs: launch.weight_proofs.clone(),
                temp_scratch_allocs: Vec::new(),
                warm_obligations: None,
            };
            if let Some(backing) = &scratch {
                fresh.rebind_scratch(backing, 0);
            }
            calls.push(fresh);
        }
        let storage = Arc::new(DispatchStorage {
            _scratch: scratch.into_iter().collect(),
            ..self.storage.as_ref().clone()
        });
        Ok(Self { device: self.device.clone(), calls, storage, implementations: self.implementations.clone() })
    }
}

struct TimelinePrefix {
    end: usize,
    operation: crate::native::timeline::TimelineOperation,
    access: Vec<(Arc<Allocation>, bool)>,
}

enum DispatchQueue<'a> {
    Timeline { prefixes: Vec<TimelinePrefix>, tail: Vec<(Arc<Allocation>, bool)> },
    Compute,
    Fill(Option<&'a TransferSync>),
    Replay { passes: usize, trace: Option<Arc<TraceSink>> },
}

/// Retains the exact views used for issue, including slab and pooling holds.
/// Replay shares this one ownership record across all outstanding commands.
#[derive(Clone)]
struct DispatchStorage {
    selections: Vec<Arc<FormedCompiledKernel>>,
    _input_pins: Option<Arc<[ExecutionHazardPin]>>,
    _scratch: Vec<Arc<Allocation>>,
    tensors: Vec<Arc<TensorInner>>,
    access: Vec<(Arc<Allocation>, bool)>,
    written_alloc_ids: Vec<u64>,
    launch_count: usize,
}

impl DispatchStorage {
    // The original queue may still use every input or output. Block new
    // access through aliases and retain the views, pins and scratch together.
    fn quarantine(self: &Arc<Self>, error: &ExecutionError, pins: Vec<ExecutionHazardPin>) {
        for allocation in self.access.iter().map(|(a, _)| a).chain(&self._scratch) {
            allocation.quarantine_unfenced(error.clone());
        }
        std::mem::forget((Arc::clone(self), pins));
    }

    fn access(calls: &[PreparedLaunch<'_>]) -> Vec<(Arc<Allocation>, bool)> {
        crate::native::merge_access(calls.iter().flat_map(|launch| {
            launch_access(&launch.retained_tensors, &launch.written_allocations)
        }))
    }

    fn take(calls: &mut [PreparedLaunch<'_>]) -> (Arc<Self>, Vec<ExecutionHazardPin>) {
        let mut written_alloc_ids: Vec<u64> = calls.iter()
            .flat_map(|launch| launch.written_ranges.iter().map(|r| r.allocation_id))
            .collect();
        written_alloc_ids.sort_unstable();
        written_alloc_ids.dedup();
        let access = Self::access(calls);
        let mut pins = Vec::new();
        let mut tensors = Vec::new();
        let mut scratch = Vec::new();
        let mut launch_count = 0;
        let mut selections = Vec::new();
        for launch in calls {
            if let KernelPin::Batch(selected) = &launch.selection {
                selections.push(Arc::clone(selected));
            }
            launch_count += launch.launches.len();
            pins.append(&mut launch.hazard_pins);
            tensors.append(&mut launch.retained_tensors);
            scratch.append(&mut launch.temp_scratch_allocs);
        }
        let storage = Arc::new(Self { selections, _input_pins: None, _scratch: scratch, tensors, access, written_alloc_ids, launch_count });
        (storage, pins)
    }
}

/// Typed dispatch transfers its selected executable to the completion
/// owner. Both caller-provided and allocated results use this same path.
pub fn enqueue_selected(
    device: &Arc<DeviceInner>,
    formed: Arc<FormedCompiledKernel>,
    args: &DispatchArgs<'_>,
    charges: Option<&crate::memory::Charges>,
) -> Result<PendingDispatch, DispatchError> {
    enqueue_formed_impl(device, KernelPin::Batch(formed), args, charges, || {})
}

fn enqueue_formed_impl(
    device: &Arc<DeviceInner>,
    selection: KernelPin<'_>,
    args: &DispatchArgs<'_>,
    charges: Option<&crate::memory::Charges>,
    before_issuing: impl FnOnce(),
) -> Result<PendingDispatch, DispatchError> {
    if charges.is_some_and(|c| !Arc::ptr_eq(c.device(), device)) {
        return Err(DispatchError::DeviceMismatch { param: "dispatch charges".into() });
    }
    require_executable(device, selection.formed())?;
    device.pending_slab_repairs.flush()?;
    let mut results = Vec::new();
    let unbound = prepare_launch_destinations(
        device, selection, args, None, Destinations::Allocate { charges, results: &mut results },
    )?;
    let prepared = bind_launch_scratch(device, unbound, None, charges)?;
    let mut calls = [prepared];
    let (storage, pins) = DispatchStorage::take(&mut calls);
    issue_dispatches(
        device, &calls, storage, pins, DispatchQueue::Compute, results, before_issuing,
    ).map(|(pending, _)| pending)
}

trait IssueCall {
    fn record_qualification(&self, device: &DeviceInner, log: &super::qualification::QualificationLog);
    fn checked(&self) -> bool;
    fn host_gated(&self) -> bool;
    fn check_pins(&self) -> Result<(), DispatchError>;
    fn encode(&self, encoder: &mut StepBatchEncoder<'_>) -> Result<(), DispatchError>;
}

impl IssueCall for PreparedLaunch<'_> {
    fn record_qualification(&self, device: &DeviceInner, log: &super::qualification::QualificationLog) {
        log.submitted(device, self);
    }
    fn checked(&self) -> bool {
        self.formed().prepared().dispatch_layout().check_status_ordinal.is_some()
    }
    fn host_gated(&self) -> bool {
        self.formed().prepared().dispatch_layout().has_in_kernel_host_wait()
    }
    fn check_pins(&self) -> Result<(), DispatchError> {
        assert_launch_pinned(self)
    }
    fn encode(&self, encoder: &mut StepBatchEncoder<'_>) -> Result<(), DispatchError> {
        encoder.encode_prepared(self, None)
    }
}

impl IssueCall for BoundKernel<'_> {
    fn record_qualification(&self, _: &DeviceInner, _: &super::qualification::QualificationLog) {
        unreachable!("archived replay requires a separate opening")
    }
    fn checked(&self) -> bool {
        self.launches.iter().any(|l| l.check_status_ordinal.is_some())
    }
    fn host_gated(&self) -> bool {
        false
    }
    fn check_pins(&self) -> Result<(), DispatchError> {
        // Archived invocations use fresh, private backing. No live tensor
        // certificates are reused or published by replay.
        Ok(())
    }
    fn encode(&self, encoder: &mut StepBatchEncoder<'_>) -> Result<(), DispatchError> {
        encoder.encode_selected(*self, None)
    }
}

pub(super) fn issue_recorded(
    kernel: &super::replay::RecordedKernel<'_>,
    bindings: &[(Arc<Allocation>,u64)],
) -> Result<(), DispatchError> {
    let device = kernel.device;
    if device.qualification.is_some() {
        return Err(ExecutionError::SubmissionFailed("cannot issue archived replay in a private session".into()).into());
    }
    let call = BoundKernel {
        formed: None,
        checks: kernel.launch.check_status_ordinal.as_ref().map(|(_, layout)| layout),
        #[cfg(not(target_os = "macos"))]
        vulkan_rings: None,
        route: &kernel.route,
        target: device.device_spec(),
        entry_name: &kernel.launch.entry_name,
        #[cfg(not(target_os = "macos"))]
        launch_keys: &kernel.keys,
        launches: std::slice::from_ref(&kernel.geometry),
        buffer_bindings: bindings,
        words: &kernel.launch.scalar_words,
    };
    let access = crate::native::merge_access(bindings.iter().map(|(a,_)| (a.clone(),true)));
    let storage = Arc::new(DispatchStorage {
        selections: Vec::new(),
        _input_pins: None,
        _scratch: vec![],
        tensors: vec![],
        written_alloc_ids: access.iter().map(|(a,_)| a.identity()).collect(),
        access,
        launch_count: 1,
    });
    let (pending, _) = issue_dispatches(
        device, &[call], storage, vec![], DispatchQueue::Compute, vec![], || {},
    )?;
    pending.wait()
}

/// Single calls, grouped calls and replay share submission order, access
/// accounting, tracing, and recovery from partially issued work.
fn issue_dispatches<C: IssueCall>(
    device: &Arc<DeviceInner>,
    calls: &[C],
    storage: Arc<DispatchStorage>,
    hazard_pins: Vec<ExecutionHazardPin>,
    target: DispatchQueue<'_>,
    results: Vec<ReturnedLeaf>,
    before_issuing: impl FnOnce(),
) -> Result<(PendingDispatch, Option<TransferSync>), DispatchError> {
    let (queue, passes, timing) = match &target {
        DispatchQueue::Compute | DispatchQueue::Timeline { .. } => (NativeQueue::Compute, 1, None),
        DispatchQueue::Replay { passes, trace } => (NativeQueue::Compute, *passes, trace.clone()),
        DispatchQueue::Fill(_) => {
            for tensor in &storage.tensors {
                tensor.wait_adopted()?;
            }
            (NativeQueue::Fill, 1, None)
        }
    };
    let launch_count = storage.launch_count.checked_mul(passes).filter(|_| passes > 0)
        .ok_or_else(|| ExecutionError::SubmissionFailed("invalid dispatch pass count".into()))?;
    let trace = timing.or_else(|| device.active_trace());
    let encode_start = trace.as_ref().map(|_| host_seconds());
    let cache = device_index_cache(device);
    let access = &storage.access;
    let written_alloc_ids = &storage.written_alloc_ids;
    let write_reservation = cache
        .reserve_pre_issue_write_exclusion(written_alloc_ids, &[], &hazard_pins)
        .map_err(DispatchError::Cert)?;
    // A producer certificate may authorize a later segment. Hold the
    // batch's exclusion across host interactions, but release native
    // queue order and allocation permits before waiting for a host.
    let mut before = Some(before_issuing);
    let mut submit = |segment: &[C], access: &[(Arc<Allocation>, bool)]|
        -> Result<(Arc<dyn DeviceCompletion>, Option<TransferSync>), DispatchError> {
        let host_gated = segment.iter().any(IssueCall::host_gated);
        let issue = LaunchIssue::acquire(
            device,
            queue,
            access,
            segment.iter().any(IssueCall::checked),
            host_gated,
        )?;
        for launch in segment {
            launch.check_pins()?;
        }
        let mut encoder = StepBatchEncoder::new(device, trace.clone(), encode_start)
            .with_vulkan_launch_capacity(launch_count);
        if let DispatchQueue::Fill(wait) = &target {
            encoder.begin_fill(*wait)?;
        } else if host_gated {
            encoder.mark_cuda_host_gated();
        }
        encoder.follow_prior_uses(&issue.queue.after)?;
        if let Some(hook) = before.take() {
            hook();
        }
        encoder.issue = Some(issue);
        let encoded = (0..passes).try_for_each(|_| {
            segment.iter().try_for_each(|launch| launch.encode(&mut encoder))
        });
        let issue = encoder.issue.take().expect("direct dispatch retains its issue");
        let submitted = match encoded {
            Ok(()) if queue == NativeQueue::Fill && !encoder.has_pending_gpu_work()
                && encoder.prefix.is_none() => {
                encoder.abandon()?;
                return Err(ExecutionError::SubmissionFailed(
                    "an empty fill batch cannot signal a transfer".into(),
                ).into());
            }
            Ok(()) => encoder.commit(),
            Err(error) => Err(encoder.abandon_after(error)),
        };
        let (submission, did_submit) = submitted.inspect_err(|error| {
            issue.queue.invalidate_writes();
            issue.quarantine_unfenced(error);
        })?;
        let (submission, sync) = submission.into_fence(
            (queue == NativeQueue::Fill).then_some(device.as_ref()),
        );
        if did_submit {
            issue.publish(&submission);
            if let Some(log) = &device.qualification {
                for call in segment {
                    call.record_qualification(device, log);
                }
            }
        }
        Ok((submission, sync))
    };
    let submitted = (|| -> Result<_, DispatchError> {
        let mut first = 0;
        let mut remaining = access;
        if let DispatchQueue::Timeline { prefixes, tail } = &target {
            for prefix in prefixes {
                if first < prefix.end {
                    submit(&calls[first..prefix.end], &prefix.access)?.0.ended()?;
                }
                prefix.operation.execute(None)?;
                first = prefix.end;
            }
            remaining = tail;
        }
        submit(&calls[first..], remaining)
    })();
    let (submission, sync) = match submitted {
        Ok(done) => done,
        Err(err) => {
            if before.is_none() {
                if let DispatchError::Execution(error) = &err {
                    if error.is_unfenced() {
                        storage.quarantine(error, hazard_pins);
                    }
                }
                cache.invalidate_after_uncertain_submit_with_reservation(
                    written_alloc_ids, write_reservation,
                );
            }
            return Err(err);
        }
    };
    if let Err(cert_err) = cache.commit_writes_with_reservation(
        written_alloc_ids, &hazard_pins, write_reservation,
    ) {
        let retirement = submission.retire();
        if let Err(error) = &retirement {
            storage.quarantine(error, hazard_pins);
        }
        cache.invalidate_after_uncertain_submit(written_alloc_ids);
        if let Err(completion) = retirement {
            return Err(ExecutionError::IssueAndCompletionFailed {
                issue: Box::new(ExecutionError::SubmissionFailed(cert_err.to_string())),
                completion: Box::new(completion),
            }.into());
        }
        return Err(DispatchError::Cert(cert_err));
    }
    Ok((PendingDispatch {
        submission: Some(submission),
        hazard_pins,
        storage,
        results,
        cache,
    }, sync))
}

/// Execute a formed Seismic kernel on `device` one scheduled launch at a
/// time, synchronizing the device after each launch.
///
/// Every launch shares the exact same `prepare_launch` bindings, words, and
/// scratch allocations as [`enqueue_formed`]. `on_before_launch` is invoked
/// immediately before each launch is submitted; if any launch fails during
/// encoding, commit, or device synchronization, the failing launch position,
/// descriptor, and error are returned.
pub fn execute_formed_per_launch_synced(
    device: &Arc<DeviceInner>,
    formed: &FormedCompiledKernel,
    args: &DispatchArgs<'_>,
    mut on_before_launch: impl FnMut(usize, &PreparedKernelLaunch),
) -> Result<Vec<PreparedKernelLaunch>, (Option<(usize, PreparedKernelLaunch)>, DispatchError)> {
    // Flush any deferred absent-slab address-table repoints before preparing
    // bindings, acquiring allocation permits, or taking submission order.
    device
        .pending_slab_repairs
        .flush()
        .map_err(|e| (None, DispatchError::Execution(e)))?;
    let mut prepared = prepare_launch(device, formed, args, None)
        .map_err(|e| (None, e))?;
    let written_alloc_ids: Vec<u64> = prepared
        .written_ranges
        .iter()
        .map(|r| r.allocation_id)
        .collect();
    let cache = device_index_cache(device);
    let write_reservation = cache
        .reserve_pre_issue_write_exclusion(&written_alloc_ids, &[], &prepared.hazard_pins)
        .map_err(|e| (None, DispatchError::Cert(e)))?;

    // RAII invalidation-on-unwind guard: if `on_before_launch` or any per-launch
    // step panics or errors after an earlier launch may have mutated device memory,
    // Drop releases pins and invalidates the cache under the held reservation.
    // QueueIssue records physical writes once per issued launch.
    struct PerLaunchWriteGuard<'a> {
        cache: &'a ValidatedIndexCache,
        written_alloc_ids: Vec<u64>,
        hazard_pins: Vec<ExecutionHazardPin>,
        reservation: Option<super::cert::WriteReservationGuard>,
    }
    impl Drop for PerLaunchWriteGuard<'_> {
        fn drop(&mut self) {
            if let Some(reservation) = self.reservation.take() {
                self.hazard_pins.clear();
                self.cache.invalidate_after_uncertain_submit_with_reservation(
                    &self.written_alloc_ids,
                    reservation,
                );
            }
        }
    }

    let mut write_guard = PerLaunchWriteGuard {
        cache: &cache,
        written_alloc_ids,
        hazard_pins: std::mem::take(&mut prepared.hazard_pins),
        reservation: Some(write_reservation),
    };

    let access = crate::native::merge_access(launch_access(
        &prepared.retained_tensors,
        &prepared.written_allocations,
    ));
    let all_launches = std::mem::take(&mut prepared.launches);
    let mut executed = Vec::with_capacity(all_launches.len());

    for (pos, launch) in all_launches.into_iter().enumerate() {
        on_before_launch(pos, &launch);
        if let Err(err) = device.pending_slab_repairs.flush() {
            drop(write_guard);
            return Err((Some((pos, launch)), DispatchError::Execution(err)));
        }
        prepared.launches = vec![launch];
        let mut encoder = StepBatchEncoder::new(device, None, None).with_vulkan_launch_capacity(1);
        let step_res = (|| -> Result<(), DispatchError> {
            encoder.begin_segment(&access, prepared.checked(), prepared.host_gated())?;
            if let Err(error) = encode_into_step_batch(&mut encoder, &prepared, None) {
                return Err(encoder.abandon_after(error));
            }
            let (fence, _) = encoder.commit_segment()?;
            fence.ended()?;
            Ok(())
        })();
        if let Err(err) = step_res {
            if let DispatchError::Execution(error) = &err {
                if error.is_unfenced() {
                    for (allocation, _) in &prepared.buffer_bindings {
                        allocation.quarantine_unfenced(error.clone());
                    }
                    prepared.hazard_pins = std::mem::take(&mut write_guard.hazard_pins);
                    std::mem::forget(prepared);
                }
            }
            drop(write_guard);
            return Err((Some((pos, launch)), err));
        }
        executed.push(launch);
    }

    let reservation = write_guard
        .reservation
        .take()
        .expect("write reservation armed until commit");
    if let Err(cert_err) = cache.commit_writes_with_reservation(
        &write_guard.written_alloc_ids,
        &write_guard.hazard_pins,
        reservation,
    ) {
        write_guard.hazard_pins.clear();
        cache.invalidate_after_uncertain_submit(&write_guard.written_alloc_ids);
        return Err((None, DispatchError::Cert(cert_err)));
    }

    Ok(executed)
}

#[cfg(test)]
pub(super) const CHECKED_PARALLEL_MUTATIONS: [(&str, usize); 2] = [
    ("fn probe(dst: &mut [65] i32, d: &[65] i32) {
        par for i in 0..65 { dst[i] = 42 / d[i]; }
    }", 65),
    ("fn probe(dst: &mut [65] i32, d: &[65] i32) {
        par for i in 0..65 { if i < 64 { dst[i] = dst[i] / d[i]; } }
    }", 64),
];

#[cfg(test)]
pub(super) const CHECKED_PREFIX_SOURCE: &str = "
    fn helper(d: i32) -> i32 { let unused = 42 / d; 7 }
    fn probe(dst: &mut [2] i32, d: i32) {
        dst[0] = 7;
        let unused = helper(d);
        dst[1] = 9;
    }";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::Devices;
    use seismic_lang::registry::BackendName;

    #[test]
    fn dispatch_retains_storage_and_pins_only_when_retirement_is_unknown() {
        for observe in [false, true] {
            for lost in [false, true] {
                let cache = Arc::new(ValidatedIndexCache::new());
                let pin = cache.pin_allocation(17).unwrap().handoff_to_execution_hazard();
                let storage = Arc::new(DispatchStorage {
                    selections: Vec::new(),
                    _input_pins: None,
                    _scratch: vec![],
                    tensors: vec![],
                    access: vec![],
                    written_alloc_ids: vec![17],
                    launch_count: 1,
                });
                let retained = Arc::downgrade(&storage);
                let error = if lost {
                    ExecutionError::SynchronizationFailed("event was not observed".into()).unfenced()
                } else {
                    ExecutionError::SubmissionFailed("terminal fault".into())
                };
                let pending = PendingDispatch {
                    submission: Some(Arc::new(Committed::Cpu {
                        outcome: Err(error),
                        interval: (0.0, 0.0),
                        launches: None,
                    })),
                    storage,
                    hazard_pins: vec![pin],
                    cache: Arc::clone(&cache),
                    results: vec![],
                };
                if observe {
                    assert!(matches!(pending.wait(), Err(DispatchError::Execution(e)) if e.is_unfenced() == lost));
                } else {
                    drop(pending);
                }
                assert_eq!(retained.upgrade().is_some(), lost);
                assert_eq!(cache.active_pins(17), usize::from(lost));
                assert_eq!(cache.evict_allocation(17).is_err(), lost);
            }
        }
    }

    #[test]
    fn specialized_dimension_rejects_different_direct_and_affine_views() {
        let m = ValId(0);
        let mut values = HashMap::new();
        assert!(bind_dimension(&mut values, m, 64).unwrap());
        assert!(!bind_dimension(&mut values, m, 64).unwrap());
        let affine = SymExpr::Add(SymExpr::Const(2).into(), SymExpr::Param(m).into());
        for result in [
            bind_dimension(&mut values, m, 63),
            try_solve_sym_extent(&affine, 65, &mut values, &HashMap::new()),
        ] {
            assert!(matches!(result, Err(DispatchError::DimensionMismatch {
                val_id, expected: 64, actual: 63,
            }) if val_id == m));
        }
        assert_eq!(values[&m], 64);
    }

    #[test]
    fn inferred_dimensions_reject_negative_solutions_but_allow_zero() {
        let n = ValId(0);
        let extents = HashMap::new();
        let mut values = HashMap::new();
        let width = SymExpr::Add(SymExpr::Param(n).into(), SymExpr::Const(1).into());
        assert!(matches!(
            try_solve_sym_extent(&width, 0, &mut values, &extents),
            Err(DispatchError::SymEval(message)) if message.contains("negative inferred dimension")
        ));
        assert!(values.is_empty());
        assert!(try_solve_sym_extent(&width, 1, &mut values, &extents).unwrap());
        assert_eq!(values[&n], 0);
    }

    #[test]
    fn symbolic_extent_dispatch_uses_checked_signed_arithmetic() {
        use SymExpr::*;
        let mut values = HashMap::new();
        let extents = HashMap::new();
        let ceil = |n, d| {
            eval_sym_expr(&CeilDiv(Const(n).into(), Const(d).into()), &values, &extents)
        };
        assert_eq!(ceil(-5, 2).unwrap(), -2);
        assert_eq!(ceil(i64::MAX, 2).unwrap(), 1 << 62);
        assert!(ceil(1, 0).is_err());
        let overflow = FloorDiv(Const(i64::MIN).into(), Const(-1).into());
        assert!(eval_sym_expr(&overflow, &values, &extents).is_err());
        let x = Param(ValId(1));
        for (expr, target) in [
            (Add(x.clone().into(), Const(-1).into()), i64::MAX),
            (Sub(x.clone().into(), Const(1).into()), i64::MAX),
            (Mul(x.into(), Const(-1).into()), i64::MIN),
        ] {
            assert!(try_solve_sym_extent(&expr, target, &mut values, &extents).is_err());
            assert!(values.is_empty());
        }
    }

    // These controls exercise actual execution, failure order and reuse.
    // They make no optimality claim about the checked movement body.
    fn checked_cpu_fixture() -> Arc<DeviceInner> {
        let devices = Devices::discover_for_numerical_qualification(&[]).unwrap();
        let id = devices.executor_of(BackendName::Cpu).unwrap();
        devices.open_numerical_fixture(id).unwrap()
    }

    #[test]
    fn checked_launch_preserves_prefix_and_rejects_fault_before_reuse() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::{precision::PrecisionContract, program::StagedBindings, registry::dense};
        use super::CHECKED_PREFIX_SOURCE as SRC;
        let device = checked_cpu_fixture();
        let charges = crate::memory::Charges::tally(&device);
        let formed = form_for_device(
            &device, SRC, "probe", &StagedBindings::default(), PrecisionContract::Exact,
        ).unwrap();
        let dst = Arc::new(TensorInner::zeros(&charges, dense(DType::I32), &[2]).unwrap());
        let bytes = |a: i32, b: i32| [a.to_le_bytes(), b.to_le_bytes()].concat();
        for d in [0, 1] {
            dst.write_from_host(&bytes(2, 3)).unwrap();
            let mut args = DispatchArgs::with_capacity(2, 0);
            args.params.push(("dst", BoundArg::Tensor { tensor: &dst, cert: None, mutable: true }));
            args.params.push(("d", BoundArg::Scalar(ScalarArg::I32(d))));
            let result = enqueue_formed_with_commit(&device, &formed, &args, &charges, || {})
                .and_then(PendingDispatch::wait);
            if d == 0 {
                let Err(DispatchError::CheckFailed {
                    status, span: Some(span), origin: Some(_), ..
                }) = result else {
                    panic!("expected a checked failure, got {result:?}");
                };
                assert_eq!(status & 255, 4);
                assert_eq!(&SRC[span.start as usize..span.end as usize], "42 / d");
                assert_eq!(dst.read_to_host().unwrap(), bytes(7, 3));
            } else {
                result.unwrap();
                assert_eq!(dst.read_to_host().unwrap(), bytes(7, 9));
            }
        }
    }

    #[test]
    fn checked_parallel_mutation_commits_only_after_all_lanes_pass() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::{precision::PrecisionContract, program::StagedBindings, registry::dense};

        let device = checked_cpu_fixture();
        let charges = crate::memory::Charges::tally(&device);
        let tensor = || Arc::new(TensorInner::zeros(&charges, dense(DType::I32), &[65]).unwrap());
        let dst = tensor();
        let divisors = tensor();
        let bytes = |xs: &[i32]| xs.iter().copied().flat_map(i32::to_le_bytes).collect::<Vec<_>>();
        for (src, count) in super::CHECKED_PARALLEL_MUTATIONS {
            let formed = form_for_device(
                &device, src, "probe", &StagedBindings::default(), PrecisionContract::Exact,
            ).unwrap();
            let mut expected: Vec<_> = (0..65).map(|i| 900 + i * 12).collect();
            dst.write_from_host(&bytes(&expected)).unwrap();
            for (bad, divisor) in [(Some(count - 1), 7), (None, 2), (Some(1), 3), (None, 6)] {
                let mut input = [divisor; 65];
                if let Some(index) = bad { input[index] = 0; }
                divisors.write_from_host(&bytes(&input)).unwrap();
                let mut args = DispatchArgs::with_capacity(2, 0);
                args.params.push(("dst", BoundArg::Tensor { tensor: &dst, cert: None, mutable: true }));
                args.params.push(("d", BoundArg::Tensor { tensor: &divisors, cert: None, mutable: false }));
                let result = enqueue_formed_with_commit(&device, &formed, &args, &charges, || {})
                    .and_then(PendingDispatch::wait);
                if bad.is_some() {
                    assert!(matches!(result, Err(DispatchError::CheckFailed {
                        status, span: Some(_), origin: Some(_), ..
                    }) if status & 255 == 4));
                } else {
                    result.unwrap();
                    for x in &mut expected[..count] {
                        *x = if count == 65 { 42 } else { *x } / divisor;
                    }
                }
                assert_eq!(dst.read_to_host().unwrap(), bytes(&expected), "{src} {bad:?}");
            }
        }
    }

    #[test]
    fn checked_launch_preserves_private_map_failure_and_reuse() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::{precision::PrecisionContract, program::StagedBindings, registry::dense};

        let device = checked_cpu_fixture();
        let charges = crate::memory::Charges::tally(&device);
        let formed = form_for_device(
            &device,
            "fn narrow(x: &[65] u64) -> [65] Index<4> { par for i in 0..65 { x[i] } }",
            "narrow",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        ).unwrap();
        let x = Arc::new(TensorInner::zeros(&charges, dense(DType::U64), &[65]).unwrap());
        let expected: Vec<u32> = (0..65).map(|i| i % 4).collect();
        // Fail one interior lane before narrowing, then the last active
        // lane of a partial group. Reuse the same executable after each.
        for bad in [Some((1, 1u64 << 32)), None, Some((64, 4)), None] {
            let mut values: Vec<u64> = expected.iter().copied().map(u64::from).collect();
            if let Some((i, value)) = bad {
                values[i] = value;
                values[64] = 4; // another contender at the same source site
            }
            let bytes: Vec<_> = values.into_iter().flat_map(u64::to_le_bytes).collect();
            x.write_from_host(&bytes).unwrap();
            let mut args = DispatchArgs::with_capacity(1, 0);
            args.params.push(("x", BoundArg::Tensor { tensor: &x, cert: None, mutable: false }));
            let result = enqueue_formed_with_commit(&device, &formed, &args, &charges, || {})
                .and_then(PendingDispatch::wait_results);
            if let Some((i, _)) = bad {
                assert!(matches!(result, Err(DispatchError::CheckFailed {
                    status, coordinates, origin: Some(_), ..
                }) if status & 255 == 2 && coordinates == [i as u32]));
            } else {
                let outputs = result.unwrap();
                assert_eq!(outputs.len(), 1);
                let want: Vec<_> = expected.iter().copied().flat_map(u32::to_le_bytes).collect();
                assert_eq!(outputs[0].read_to_host().unwrap(), want);
            }
        }

        let sentinel = 7u32.to_le_bytes().repeat(65);
        let supplied = Arc::new(TensorInner::from_host(
            &charges, dense(DType::U32), &[65], &sentinel,
        ).unwrap());
        let result_name = seismic_lang::program::result_port_name(0);
        let mut args = DispatchArgs::with_capacity(1, 1);
        args.params.push(("x", BoundArg::Tensor { tensor: &x, cert: None, mutable: false }));
        args.outputs.push((&result_name, &supplied));
        let mut issued = false;
        assert!(matches!(
            enqueue_formed_with_commit(&device, &formed, &args, &charges, || issued = true),
            Err(DispatchError::UnexpectedArgKind { param, .. }) if param == result_name
        ));
        assert!(!issued);
        assert_eq!(supplied.read_to_host().unwrap(), sentinel);
    }

    #[test]
    fn dispatch_result_leaves_share_one_shape_and_ownership_contract() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::{result_port_name, StagedBindings};
        use seismic_lang::registry::dense;

        let device = Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let formed = form_for_device(
            &device,
            "fn transform<dim N>(x: [N] f32, tag: i32) -> (i32, [N] f32) {
                let y: [N] f32 = par for i in 0..N { x[i] + 1.0 };
                (tag, y)
            }",
            "transform",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        ).expect("form mixed return");
        let shape = [3];
        let input = Arc::new(TensorInner::zeros(&charges, dense(DType::F32), &shape).unwrap());
        let input_lifetime = Arc::downgrade(&input);
        let supplied = Arc::new(TensorInner::zeros(&charges, dense(DType::F32), &shape).unwrap());
        let wrong = Arc::new(TensorInner::zeros(&charges, dense(DType::F32), &[1]).unwrap());
        let name = result_port_name(1);
        let mut args = DispatchArgs::with_capacity(2, 1);
        args.params.push(("x", BoundArg::Tensor { tensor: &input, cert: None, mutable: true }));
        args.params.push(("tag", BoundArg::Scalar(ScalarArg::I32(-7))));
        assert_eq!(launch_requirements(&device, &formed, &args).unwrap().result_bytes, 16);

        let mut consumed = false;
        for invalid in [&wrong, &input] {
            args.outputs.push((&name, invalid));
            assert!(launch_requirements(&device, &formed, &args).is_err());
            let refused = enqueue_formed_with_commit(&device, &formed, &args, &charges, || {
                consumed = true;
            });
            assert!(refused.is_err());
            assert!(!consumed);
            args.outputs.clear();
        }

        args.outputs.push((&name, &supplied));
        assert_eq!(launch_requirements(&device, &formed, &args).unwrap().result_bytes, 4);
        let pending = enqueue_formed_with_commit(&device, &formed, &args, &charges, || {
            consumed = true;
        }).unwrap();
        assert!(consumed);
        drop(args);
        drop(input);
        assert!(input_lifetime.upgrade().is_some());
        let results = pending.wait_results().unwrap();
        assert!(input_lifetime.upgrade().is_none());
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].read_to_host().unwrap(), (-7i32).to_le_bytes());
        assert!(Arc::ptr_eq(&results[1], &supplied));
        assert_eq!(results[1].read_to_host().unwrap(), 1f32.to_le_bytes().repeat(3));
    }

    #[test]
    fn refined_scalar_result_checks_the_declared_bound_and_reserved_code() {
        use ScalarRefinement::{Index, OptionalIndex, Range};
        for kind in [Index, OptionalIndex] {
            kind.validate(&1u32.to_le_bytes(), 2).unwrap();
            for invalid in [2u32, 6] {
                assert!(kind.validate(&invalid.to_le_bytes(), 2).is_err());
            }
            assert!(kind.validate(&[], 2).is_err());
        }
        let absent = u32::MAX.to_le_bytes();
        OptionalIndex.validate(&absent, 0).unwrap();
        assert!(Index.validate(&absent, 2).is_err());
        Range.validate(&(2u64 << 32 | 2).to_le_bytes(), 2).unwrap();
        assert!(Range.validate(&(3u64 << 32).to_le_bytes(), 2).is_err());
        assert!(Range.validate(&1u64.to_le_bytes(), 2).is_err());
    }

    #[test]
    fn dispatch_range_argument_validates_both_endpoints_before_issuing() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::StagedBindings;
        use seismic_lang::registry::dense;

        let device = Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let formed = form_for_device(
            &device,
            "fn window<dim N>(x: &[N] f32, span: Range<N>) -> Range<N> { span }",
            "window",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        ).expect("form range return");
        let x = Arc::new(TensorInner::zeros(&charges, dense(DType::F32), &[3]).unwrap());
        for (start, end) in [(3, 1), (1, 4), (1, 3)] {
            let args = DispatchArgs {
                params: vec![
                    ("x", BoundArg::Tensor { tensor: &x, cert: None, mutable: false }),
                    ("span", BoundArg::Scalar(ScalarArg::Range(start, end))),
                ],
                outputs: Vec::new(),
            };
            assert_eq!(launch_requirements(&device, &formed, &args).is_ok(), start <= end && end <= 3);
            let mut issued = false;
            let outcome = enqueue_formed_with_commit(&device, &formed, &args, &charges, || {
                issued = true;
            });
            if start > end || end > 3 {
                assert!(!issued);
                assert!(matches!(outcome, Err(DispatchError::CertValidation {
                    error: CertValidationError::RangeOutOfBounds { .. }, ..
                })));
            } else {
                let result = outcome.unwrap().wait_results().unwrap();
                assert!(issued);
                assert_eq!(result[0].read_to_host().unwrap(), [1u32.to_le_bytes(), 3u32.to_le_bytes()].concat());
            }
        }
    }

    #[test]
    fn step_scratch_arena_reuses_persistent_backing_across_steps_with_zero_steady_state_allocs() {
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");

        let charges = crate::memory::Charges::tally(&device);
        let mut slot_offsets = BTreeMap::new();
        slot_offsets.insert(ScratchSlotId(0), 0u64);
        let mut arena = StepScratchArena::new(&slot_offsets, 512, charges);

        arena.reset_for_step(&device).expect("step 1 reset");
        assert_eq!(arena.allocation_count(), 1);
        let (s0_alloc, s0_off) = arena.slot_binding(ScratchSlotId(0)).expect("slot 0 binding");
        assert_eq!(s0_off, 0);
        drop(s0_alloc);

        // Step 1 suballocates two kernel scratch regions exceeding initial 4096B backing.
        let _ = arena.suballocate(&device, 4096, 256).expect("suballoc 0");
        let _ = arena.suballocate(&device, 2048, 256).expect("suballoc 1");

        // Step 2 consolidates high_water_bytes into ONE persistent backing allocation.
        arena.reset_for_step(&device).expect("step 2 reset");
        let steady_allocs = arena.allocation_count();
        let steady_id = arena.backing_identity().expect("backing identity");
        let (a2_0, off2_0) = arena.suballocate(&device, 4096, 256).expect("step 2 suballoc 0");
        let (a2_1, off2_1) = arena.suballocate(&device, 2048, 256).expect("step 2 suballoc 1");
        assert!(Arc::ptr_eq(&a2_0, &a2_1), "regions must share one persistent backing buffer");
        assert!(off2_0 >= 512 && off2_1 >= off2_0 + 4096, "regions must be disjoint");
        assert_eq!(arena.allocation_count(), steady_allocs, "step 2 must do zero per-launch allocs");

        // Step 3 reuses the exact same persistent backing buffer with zero allocations.
        arena.reset_for_step(&device).expect("step 3 reset");
        let (a3_0, off3_0) = arena.suballocate(&device, 4096, 256).expect("step 3 suballoc 0");
        let (a3_1, off3_1) = arena.suballocate(&device, 2048, 256).expect("step 3 suballoc 1");
        assert!(Arc::ptr_eq(&a2_0, &a3_0) && Arc::ptr_eq(&a2_0, &a3_1));
        assert_eq!(arena.backing_identity(), Some(steady_id));
        assert_eq!((off3_0, off3_1), (off2_0, off2_1));
        assert_eq!(arena.allocation_count(), steady_allocs, "step 3 must do zero allocs");
    }

    #[test]
    fn step_scratch_arena_resets_cursor_across_sequential_kernels_and_promotes_step1_backing() {
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");

        let charges = crate::memory::Charges::tally(&device);
        let mut arena = StepScratchArena::new(&BTreeMap::new(), 0, charges);
        arena.reset_for_step(&device).expect("step 1 reset");
        // Zero plan_reserved_bytes => zero upfront allocation before any kernel asks.
        assert_eq!(arena.allocation_count(), 0);
        assert_eq!(arena.capacity_bytes(), 0);

        // Simulate 32 sequential layers where layer 0 grows from 8 KiB -> 1 MiB,
        // and layers 1..31 all reuse the promoted 1 MiB backing at offset 0.
        let (a0, off0) = arena.suballocate(&device, 8 * 1024, 256).expect("k0");
        assert_eq!(off0, 0);
        assert_eq!(arena.allocation_count(), 1);

        arena.reset_kernel_cursor();
        let (a1, off1) = arena.suballocate(&device, 1024 * 1024, 256).expect("k1");
        assert_eq!(off1, 0);
        assert_eq!(arena.allocation_count(), 2, "promoted to backing once");
        assert_eq!(arena.overflow_count(), 1, "old 8 KiB backing retained in overflow for k0");
        assert!(!Arc::ptr_eq(&a0, &a1));

        for _ in 0..31 {
            arena.reset_kernel_cursor();
            let (ak, offk) = arena.suballocate(&device, 1024 * 1024, 256).expect("layer k");
            assert_eq!(offk, 0);
            assert!(Arc::ptr_eq(&ak, &a1), "sequential layers must reuse promoted 1 MiB backing");
        }
        assert_eq!(
            arena.allocation_count(),
            2,
            "32 sequential layers must NOT allocate 32 separate buffers on Step 1"
        );
        assert_eq!(
            arena.high_water_bytes(),
            1024 * 1024,
            "high_water_bytes must be max(ws_i) = 1 MiB, NOT sum(ws_i) = 32 MiB"
        );

        // Step 2 drops the 8 KiB overflow and reuses the 1 MiB backing with zero allocs.
        arena.reset_for_step(&device).expect("step 2 reset");
        assert_eq!(arena.overflow_count(), 0);
        assert_eq!(arena.allocation_count(), 2);
        let (a2, off2) = arena.suballocate(&device, 1024 * 1024, 256).expect("step 2 k");
        assert_eq!(off2, 0);
        assert!(Arc::ptr_eq(&a2, &a1));
        assert_eq!(arena.allocation_count(), 2);
    }

    #[test]
    fn step_scratch_arena_lease_retains_backing_and_overflow_across_reset_and_drop() {
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");

        let charges = crate::memory::Charges::tally(&device);
        let mut slot_offsets = BTreeMap::new();
        slot_offsets.insert(ScratchSlotId(0), 0u64);
        let mut arena = StepScratchArena::new(&slot_offsets, 512, charges);

        arena.reset_for_step(&device).expect("step 1 reset");
        let backing_id_1 = arena.backing_identity().expect("step 1 backing");
        // Exceed initial backing capacity so an overflow allocation is created.
        let overflow_req = arena.capacity_bytes().saturating_add(4096);
        let (ov_alloc, _) = arena.suballocate(&device, overflow_req, 256).expect("overflow alloc");
        let overflow_id_1 = ov_alloc.identity();
        let weak_ov = Arc::downgrade(&ov_alloc);
        drop(ov_alloc);
        assert_eq!(arena.overflow_count(), 1);

        // Acquire the step's RAII lease (what StepCompletion holds in flight).
        let lease1 = arena.lease_current_step();
        assert!(arena.is_backing_in_flight());
        let ids1 = lease1.identities();
        assert!(ids1.contains(&backing_id_1));
        assert!(ids1.contains(&overflow_id_1));

        // Resetting for step 2 while step 1 is still in flight clears arena.overflow
        // and leases a distinct backing — but lease1 MUST keep BOTH backing_id_1
        // and overflow_id_1 alive!
        arena.reset_for_step(&device).expect("step 2 reset");
        assert_eq!(arena.overflow_count(), 0);
        assert!(
            weak_ov.upgrade().is_some(),
            "overflow allocation must remain alive inside in-flight lease1 after reset_for_step"
        );
        let backing_id_2 = arena.backing_identity().expect("step 2 leased backing");
        assert_ne!(
            backing_id_2, backing_id_1,
            "overlapping step must lease a distinct backing while lease1 is active"
        );

        // Dropping lease1 releases the overflow allocation cleanly.
        drop(lease1);
        assert!(
            weak_ov.upgrade().is_none(),
            "overflow allocation must be freed once lease1 drops"
        );
    }

    #[test]
    fn multi_plane_affine_k8_v4_compiles_reserves_aux_ordinals_and_binds_codes_and_coeffs() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::types::StagedBindings;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);

        let k8_id = representation("AffineK8").expect("AffineK8 must be registered");
        let v4_id = representation("AffineV4").expect("AffineV4 must be registered");
        let u32_id = representation("u32").expect("u32");
        let f16_id = representation("f16").expect("f16");
        let f32_id = representation("f32").expect("f32");

        let source = r#"
fn kv_probe<dim T, dim KV, dim W, K: Numeric, V: Numeric>(
    history_k: &[T, KV, W] K,
    history_v: &[T, KV, W] V,
    out: &mut [T, KV, W] f32,
) {
    par for (t, kv, c) in (0..T, 0..KV, 0..W) {
        out[t, kv, c] = f32(history_k[t, kv, c]) + f32(history_v[t, kv, c]);
    }
}
"#;
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("K".to_owned(), k8_id);
        bindings.reprs.insert("V".to_owned(), v4_id);

        let formed = super::super::compile::form_for_device(
            &device,
            source,
            "kv_probe",
            &bindings,
            PrecisionContract::Exact,
        )
        .expect("form_for_device with AffineK8/AffineV4 must succeed");

        let layout = formed.prepared().dispatch_layout();
        let hk_param = layout
            .tensor_params
            .iter()
            .find(|p| p.name == "history_k")
            .expect("history_k param");
        let hv_param = layout
            .tensor_params
            .iter()
            .find(|p| p.name == "history_v")
            .expect("history_v param");
        let out_param = layout
            .tensor_params
            .iter()
            .find(|p| p.name == "out")
            .expect("out param");

        assert_eq!(
            hk_param
                .aux_planes
                .iter()
                .map(|p| p.buffer_ordinal)
                .collect::<Vec<_>>(),
            vec![hk_param.buffer_ordinal + 1]
        );
        assert_eq!(
            hk_param.multi_plane,
            Some(DispatchMultiPlaneSpec {
                codes_elems_per_u32: 4,
                group: 32,
                coeffs_per_group: 2,
            })
        );
        assert_eq!(
            hv_param
                .aux_planes
                .iter()
                .map(|p| p.buffer_ordinal)
                .collect::<Vec<_>>(),
            vec![hv_param.buffer_ordinal + 1]
        );
        assert_eq!(
            hv_param.multi_plane,
            Some(DispatchMultiPlaneSpec {
                codes_elems_per_u32: 8,
                group: 32,
                coeffs_per_group: 2,
            })
        );
        assert!(out_param.aux_planes.is_empty());
        assert_eq!(out_param.multi_plane, None);
        assert!(layout.buffer_count >= 5);

        // Logical shape: T=4, KV=2, W=64.
        // AffineK8: codes u32 [4, 2, 16] (64/4), coeffs f16 [4, 2, 4] ((64/32)*2).
        // AffineV4: codes u32 [4, 2, 8]  (64/8), coeffs f16 [4, 2, 4] ((64/32)*2).
        let hk_codes = Arc::new(TensorInner::zeros(&charges, u32_id, &[4, 2, 16]).unwrap());
        let hk_coeffs = Arc::new(TensorInner::zeros(&charges, f16_id, &[4, 2, 4]).unwrap());
        let hv_codes = Arc::new(TensorInner::zeros(&charges, u32_id, &[4, 2, 8]).unwrap());
        let hv_coeffs = Arc::new(TensorInner::zeros(&charges, f16_id, &[4, 2, 4]).unwrap());
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[4, 2, 64]).unwrap());

        let mut args = DispatchArgs::with_capacity(3, 0);
        args.params.push((
            "history_k",
            BoundArg::MultiPlaneTensor {
                planes: vec![&hk_codes, &hk_coeffs],
                mutable: false,
            },
        ));
        args.params.push((
            "history_v",
            BoundArg::MultiPlaneTensor {
                planes: vec![&hv_codes, &hv_coeffs],
                mutable: false,
            },
        ));
        args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out,
                cert: None,
                mutable: true,
            },
        ));

        let prepared = prepare_launch(&device, &formed, &args, None)
            .expect("prepare_launch must bind multi-plane AffineK8/AffineV4 codes + coeffs");
        assert_eq!(prepared.buffer_bindings.len(), layout.buffer_count);
        assert!(Arc::ptr_eq(
            &prepared.buffer_bindings[hk_param.buffer_ordinal].0,
            hk_codes.allocation()
        ));
        assert!(Arc::ptr_eq(
            &prepared.buffer_bindings[hk_param.aux_planes[0].buffer_ordinal].0,
            hk_coeffs.allocation()
        ));
        assert!(Arc::ptr_eq(
            &prepared.buffer_bindings[hv_param.buffer_ordinal].0,
            hv_codes.allocation()
        ));
        assert!(Arc::ptr_eq(
            &prepared.buffer_bindings[hv_param.aux_planes[0].buffer_ordinal].0,
            hv_coeffs.allocation()
        ));
        assert!(Arc::ptr_eq(
            &prepared.buffer_bindings[out_param.buffer_ordinal].0,
            out.allocation()
        ));

        // Matching shapes cannot substitute for the declared code and coefficient types.
        let float_codes = Arc::new(TensorInner::zeros(&charges, f32_id, &[4, 2, 16]).unwrap());
        let float_coeffs = Arc::new(TensorInner::zeros(&charges, f32_id, &[4, 2, 4]).unwrap());
        for (codes, coeffs, expected) in [
            (&float_codes, &hk_coeffs, "u32"),
            (&hk_codes, &float_coeffs, "f16"),
        ] {
            args.params[0].1 = BoundArg::MultiPlaneTensor {
                planes: vec![codes, coeffs],
                mutable: false,
            };
            assert!(matches!(
                prepare_launch(&device, &formed, &args, None),
                Err(DispatchError::UnexpectedArgKind { expected: actual, .. }) if actual == expected
            ));
        }

        // Fail-closed: single-plane Tensor for AffineK8 must be rejected.
        let mut bad_single = DispatchArgs::with_capacity(3, 0);
        bad_single.params.push((
            "history_k",
            BoundArg::Tensor {
                tensor: &hk_codes,
                cert: None,
                mutable: false,
            },
        ));
        bad_single.params.push((
            "history_v",
            BoundArg::MultiPlaneTensor {
                planes: vec![&hv_codes, &hv_coeffs],
                mutable: false,
            },
        ));
        bad_single.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out,
                cert: None,
                mutable: true,
            },
        ));
        assert!(matches!(
            prepare_launch(&device, &formed, &bad_single, None),
            Err(DispatchError::UnexpectedArgKind { ref param, .. }) if param == "history_k"
        ));

        // Fail-closed: wrong plane count must return PlaneCountMismatch.
        let mut bad_count = DispatchArgs::with_capacity(3, 0);
        bad_count.params.push((
            "history_k",
            BoundArg::MultiPlaneTensor {
                planes: vec![&hk_codes],
                mutable: false,
            },
        ));
        bad_count.params.push((
            "history_v",
            BoundArg::MultiPlaneTensor {
                planes: vec![&hv_codes, &hv_coeffs],
                mutable: false,
            },
        ));
        bad_count.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out,
                cert: None,
                mutable: true,
            },
        ));
        assert!(matches!(
            prepare_launch(&device, &formed, &bad_count, None),
            Err(DispatchError::PlaneCountMismatch {
                ref param,
                expected: 2,
                actual: 1,
            }) if param == "history_k"
        ));

        // Fail-closed: mismatched coeffs last extent must be rejected.
        let bad_coeffs = Arc::new(TensorInner::zeros(&charges, f16_id, &[4, 2, 2]).unwrap());
        let mut bad_geom = DispatchArgs::with_capacity(3, 0);
        bad_geom.params.push((
            "history_k",
            BoundArg::MultiPlaneTensor {
                planes: vec![&hk_codes, &bad_coeffs],
                mutable: false,
            },
        ));
        bad_geom.params.push((
            "history_v",
            BoundArg::MultiPlaneTensor {
                planes: vec![&hv_codes, &hv_coeffs],
                mutable: false,
            },
        ));
        bad_geom.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out,
                cert: None,
                mutable: true,
            },
        ));
        assert!(matches!(
            prepare_launch(&device, &formed, &bad_geom, None),
            Err(DispatchError::SymEval(_))
        ));
    }

    #[test]
    fn explicit_logical_dim_enforces_index_bound_and_rejects_omission_and_oob() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;

        const TARGET_SRC: &str =
            include_str!("../../../../engine/kernels/computations/target.seismic");

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);
        let f16_id = representation("f16").expect("f16");
        let i32_id = representation("i32").expect("i32");

        // 1. `stored_rows` with `directory = Some`: physical slot capacity is C*P = 8,
        //    while logical vocabulary `V` is independent and MUST be explicitly bound.
        let mut spec_dir = StagedBindings::default();
        spec_dir.reprs.insert("A".to_owned(), f16_id);
        spec_dir.reprs.insert("E".to_owned(), f16_id);
        spec_dir.optional_ports.insert("directory".to_owned(), true);
        let formed_dir = form_for_device(
            &device,
            TARGET_SRC,
            "stored_rows",
            &spec_dir,
            PrecisionContract::Exact,
        )
        .expect("form stored_rows with directory");

        use crate::pool::{Pool, PoolCharges, SlabGeometry, SlabStore, BLOCK_ALIGNMENT};
        let pool = Pool::open(
            &PoolCharges::one(&charges), Contract::DeviceOnly, 1 << 16, 1 << 18,
        )
        .unwrap();
        let slot_store = SlabStore::in_pool(
            &charges,
            &pool,
            SlabGeometry {
                rows_per_slab: 2,
                logical_rows: 2,
                capacity: 1,
                slab_bytes: BLOCK_ALIGNMENT,
                slab_alignment: BLOCK_ALIGNMENT,
                regions: vec![(f16_id, vec![4, 4], 0)],
            },
            &[Arc::new(TensorInner::zeros(&charges, f16_id, &[2, 4, 4]).unwrap())],
        )
        .unwrap();
        let slots = Arc::new(slot_store.logical_region(0).unwrap());
        let dir_bytes: Vec<u8> = (0i32..8).flat_map(i32::to_le_bytes).collect();
        let directory = Arc::new(TensorInner::from_host(&charges, i32_id, &[8, 1], &dir_bytes).unwrap());
        let tok_bytes: Vec<u8> = [3i32, 4i32].into_iter().flat_map(i32::to_le_bytes).collect();
        let tokens = Arc::new(TensorInner::from_host(&charges, i32_id, &[2], &tok_bytes).unwrap());
        let rows = Arc::new(TensorInner::zeros(&charges, f16_id, &[2, 4]).unwrap());

        let make_args = |logical_v: Option<u64>| {
            let mut args = DispatchArgs::with_capacity(6, 0);
            args.params.push(("records_per_slab", BoundArg::Scalar(ScalarArg::U32(2))));
            args.params.push(("slots", BoundArg::Tensor { tensor: &slots, cert: None, mutable: false }));
            args.params.push(("tokens", BoundArg::Tensor { tensor: &tokens, cert: None, mutable: false }));
            args.params.push(("directory", BoundArg::Tensor { tensor: &directory, cert: None, mutable: false }));
            args.params.push(("rows", BoundArg::Tensor { tensor: &rows, cert: None, mutable: true }));
            if let Some(v) = logical_v {
                args.params.push(("V", BoundArg::Dim(v)));
            }
            args
        };

        // Omitting explicit logical dim `V` MUST fail closed (never fabricate 0 or u32::MAX).
        assert!(matches!(
            prepare_launch(&device, &formed_dir, &make_args(None), None),
            Err(DispatchError::MissingDim { ref entry, ref dim })
                if entry == "stored_rows" && dim == "V"
        ));

        // Same physical tensors: logical V = 5 accepts [3, 4].
        assert!(
            prepare_launch(&device, &formed_dir, &make_args(Some(5)), None).is_ok(),
            "tokens [3, 4] must pass when logical V = 5"
        );

        // The optional index has a single word encoding. The all-ones
        // sentinel represents None in either signed or unsigned storage.
        for (storage, accepted) in [("i32", true), ("u32", true), ("f32", false)] {
            let encoded = [3u32, u32::MAX].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            let candidate = Arc::new(
                TensorInner::from_host(&charges, representation(storage).unwrap(), &[2], &encoded)
                    .unwrap(),
            );
            let mut args = make_args(Some(5));
            let (_, token_arg) = args.params.iter_mut().find(|(name, _)| *name == "tokens").unwrap();
            *token_arg = BoundArg::Tensor { tensor: &candidate, cert: None, mutable: false };
            let result = prepare_launch(&device, &formed_dir, &args, None);
            if accepted {
                result.expect("valid signed or unsigned optional index words");
            } else {
                assert!(matches!(
                    result,
                    Err(DispatchError::UnexpectedArgKind { param, .. }) if param == "tokens"
                ));
            }
        }

        // Same physical tensors: logical V = 4 rejects index == V (`tokens[1] = 4`)
        // with named (entry, param) CertValidation error!
        let err = match prepare_launch(&device, &formed_dir, &make_args(Some(4)), None) {
            Err(e) => e,
            Ok(_) => panic!("tokens[1] == V (4) must fail BufferCert validation"),
        };
        assert!(
            matches!(
                err,
                DispatchError::CertValidation {
                    ref entry,
                    ref param,
                    error: CertValidationError::IndexOutOfBounds {
                        index: 1,
                        value: 4,
                        bound: 4,
                    }
                } if entry == "stored_rows" && param == "tokens"
            ),
            "expected CertValidation(stored_rows, tokens, index 1 val 4 bound 4), got {err:?}"
        );

        // 2. `stored_rows` with `directory = None`: slot capacity C*P = 8,
        //    invalid present slot `8` (>= C*P) MUST fail BufferCert, never silently zero!
        let mut spec_nodir = StagedBindings::default();
        spec_nodir.reprs.insert("A".to_owned(), f16_id);
        spec_nodir.reprs.insert("E".to_owned(), f16_id);
        spec_nodir.optional_ports.insert("directory".to_owned(), false);
        let formed_nodir = form_for_device(
            &device,
            TARGET_SRC,
            "stored_rows",
            &spec_nodir,
            PrecisionContract::Exact,
        )
        .expect("form stored_rows without directory");
        let bad_slot_bytes: Vec<u8> = [0i32, 8i32].into_iter().flat_map(i32::to_le_bytes).collect();
        let bad_tokens =
            Arc::new(TensorInner::from_host(&charges, i32_id, &[2], &bad_slot_bytes).unwrap());
        let mut nodir_args = DispatchArgs::with_capacity(6, 0);
        nodir_args.params.push(("records_per_slab", BoundArg::Scalar(ScalarArg::U32(2))));
        nodir_args.params.push(("slots", BoundArg::Tensor { tensor: &slots, cert: None, mutable: false }));
        nodir_args.params.push(("tokens", BoundArg::Tensor { tensor: &bad_tokens, cert: None, mutable: false }));
        nodir_args.params.push(("directory", BoundArg::Absent));
        nodir_args.params.push(("rows", BoundArg::Tensor { tensor: &rows, cert: None, mutable: true }));
        nodir_args.params.push(("V", BoundArg::Dim(8)));
        let err_slot = match prepare_launch(&device, &formed_nodir, &nodir_args, None) {
            Err(e) => e,
            Ok(_) => panic!("invalid present slot 8 (>= C*P = 8) must fail BufferCert"),
        };
        assert!(
            matches!(
                err_slot,
                DispatchError::CertValidation {
                    ref entry,
                    ref param,
                    error: CertValidationError::IndexOutOfBounds {
                        index: 1,
                        value: 8,
                        bound: 8,
                    }
                } if entry == "stored_rows" && param == "tokens"
            ),
            "expected CertValidation(stored_rows, tokens, index 1 val 8 bound 8), got {err_slot:?}"
        );

        // 3. A dimension `D` appearing ONLY in an absent optional port but STILL
        //    live in a launch grid / loop body MUST be rejected as MissingDim,
        //    never silently elided to 0!
        let live_grid_src = r#"
fn live_absent_dim<dim M, dim D>(
    x: &[M] f32,
    opt: Option<&[D] f32>,
    out: &mut [M] f32,
) {
    par for i in 0..M {
        let acc: f32 = reduce(Sum) for j in 0..D {
            if let Some(o) = opt { o[j] } else { 1.0f32 }
        };
        out[i] = x[i] + acc;
    }
}
"#;
        let mut live_spec = StagedBindings::default();
        live_spec.optional_ports.insert("opt".to_owned(), false);
        let formed_live = form_for_device(
            &device,
            live_grid_src,
            "live_absent_dim",
            &live_spec,
            PrecisionContract::Exact,
        )
        .expect("form live_absent_dim");
        let f32_id = representation("f32").expect("f32");
        let x = Arc::new(TensorInner::zeros(&charges, f32_id, &[4]).unwrap());
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[4]).unwrap());
        let mut live_args = DispatchArgs::with_capacity(3, 0);
        live_args.params.push(("x", BoundArg::Tensor { tensor: &x, cert: None, mutable: false }));
        live_args.params.push(("opt", BoundArg::Absent));
        live_args.params.push(("out", BoundArg::Tensor { tensor: &out, cert: None, mutable: true }));
        let err_live = match prepare_launch(&device, &formed_live, &live_args, None) {
            Err(e) => e,
            Ok(_) => panic!("dim D live in body/grid must NOT be elided to 0 when opt is absent"),
        };
        assert!(
            matches!(
                err_live,
                DispatchError::MissingDim { ref entry, ref dim }
                    if entry == "live_absent_dim" && dim == "D"
            ),
            "expected MissingDim(live_absent_dim, D), got {err_live:?}"
        );
    }

    #[test]
    fn decoded_weight_fits_f16_rejects_unsafe_cold_cached_and_mutated_before_issue() {
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;

        use super::super::compile::form_for_device;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);

        // Simple kernel reading a quantized `gguf_q8_0` weight `[1, 32]` and writing `out[0] = 42.0`.
        let src = r#"
fn q8_check<dim K>(
    w: &[1, K] gguf_q8_0,
    out: &mut [1] f32,
) {
    par for i in 0..1 {
        let s: f32 = reduce(Sum) for k in 0..K {
            f32(w[i, k])
        };
        out[i] = 42.0f32 + s * 0.0f32;
    }
}
"#;
        let formed_base = form_for_device(
            &device,
            src,
            "q8_check",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form q8_check");

        // Attach `DecodedWeightFitsF16` on the `w` buffer ordinal (matching Metal 8x8x8 F16 / Vulkan coopmat F16).
        let w_ord = formed_base
            .prepared()
            .dispatch_layout()
            .tensor_params
            .iter()
            .find(|p| p.name == "w")
            .expect("w param")
            .buffer_ordinal;
        let formed = formed_base.into_with_decoded_weight_fits_f16_buffers(vec![w_ord]);

        // IEEE 754 binary16 bit patterns: 32768.0 = 0x7800, 0.25 = 0x3400.
        const F16_SCALE_32768: u16 = 0x7800;
        const F16_SCALE_0_25: u16 = 0x3400;
        let make_q8_block = |scale_f16_bits: u16, code: i8| -> Vec<u8> {
            let mut buf = vec![0u8; 34];
            let scale_f16 = scale_f16_bits.to_le_bytes();
            buf[0] = scale_f16[0];
            buf[1] = scale_f16[1];
            buf[2..34].fill(code as u8);
            buf
        };

        let q8_id = representation("gguf_q8_0").expect("gguf_q8_0");
        let f32_id = representation("f32").expect("f32");
        let w = Arc::new(TensorInner::zeros(&charges, q8_id, &[1, 32]).expect("w tensor"));
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[1]).expect("out tensor"));
        let sentinel = 7.25f32.to_le_bytes();
        out.write_from_host(&sentinel).expect("write sentinel");

        let read_out = |t: &TensorInner| -> f32 {
            let b = t.read_to_host().expect("read_to_host");
            f32::from_le_bytes(b[0..4].try_into().unwrap())
        };

        let make_args = || {
            let mut args = DispatchArgs::with_capacity(2, 0);
            args.params.push((
                "w",
                BoundArg::Tensor {
                    tensor: &w,
                    cert: None,
                    mutable: false,
                },
            ));
            args.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ));
            args
        };

        // 1. Cold path: unsafe Q8 scale 32768.0 (128 * 32768 > 65504) MUST fail closed BEFORE issue.
        w.write_from_host(&make_q8_block(F16_SCALE_32768, 1))
            .expect("write unsafe q8");
        let err_cold = match enqueue_formed(&device, &formed, &make_args()) {
            Err(e) => e,
            Ok(_) => panic!("cold unsafe Q8 scale 32768 must be rejected"),
        };
        assert!(
            err_cold.to_string().contains("DecodedWeightFitsF16"),
            "expected DecodedWeightFitsF16 error on cold path, got: {err_cold}"
        );
        assert_eq!(
            read_out(&out),
            7.25,
            "cold rejection must occur before execution (output bytes unchanged)"
        );

        // 2. Cached path: second dispatch with same unsafe binding MUST still fail closed before issue.
        let err_cached = match enqueue_formed(&device, &formed, &make_args()) {
            Err(e) => e,
            Ok(_) => panic!("cached unsafe Q8 scale 32768 must be rejected"),
        };
        assert!(
            err_cached.to_string().contains("DecodedWeightFitsF16"),
            "expected DecodedWeightFitsF16 error on cached path, got: {err_cached}"
        );
        assert_eq!(
            read_out(&out),
            7.25,
            "cached rejection must occur before execution (output bytes unchanged)"
        );

        // 3. Safe scale 0.25 passes on BOTH cold and cached paths and executes the kernel.
        w.write_from_host(&make_q8_block(F16_SCALE_0_25, 2))
            .expect("write safe q8");
        enqueue_formed(&device, &formed, &make_args())
            .expect("cold safe Q8 scale must pass")
            .wait()
            .expect("wait cold safe");
        assert_eq!(read_out(&out), 42.0);

        out.write_from_host(&sentinel).expect("reset sentinel");
        enqueue_formed(&device, &formed, &make_args())
            .expect("cached safe Q8 scale must pass")
            .wait()
            .expect("wait cached safe");
        assert_eq!(read_out(&out), 42.0);

        // 4. Mutate formerly safe binding to unsafe scale 32768.0 -> write_gen advances,
        //    re-verification runs and MUST reject before issue!
        out.write_from_host(&sentinel).expect("reset sentinel");
        w.write_from_host(&make_q8_block(F16_SCALE_32768, 1))
            .expect("mutate q8 to unsafe");
        let err_mutated = match enqueue_formed(&device, &formed, &make_args()) {
            Err(e) => e,
            Ok(_) => panic!("mutated formerly-safe Q8 binding must be re-verified and rejected"),
        };
        assert!(
            err_mutated.to_string().contains("DecodedWeightFitsF16"),
            "expected DecodedWeightFitsF16 error after mutation, got: {err_mutated}"
        );
        assert_eq!(
            read_out(&out),
            7.25,
            "post-mutation rejection must occur before execution (output bytes unchanged)"
        );
    }

    #[test]
    fn ordered_replay_owns_arguments_and_measures_all_passes() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::StagedBindings;
        use seismic_lang::registry::representation;

        let devices = Devices::discover(&[]).unwrap();
        let device = devices.open_backend(BackendName::Cpu).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let mut spec = StagedBindings::default();
        spec.known_dims.insert("N".into(), 4);
        let formed = Arc::new(form_for_device(
            &device,
            r#"
fn bump<dim N>(x: &[N] u32, y: &mut [N] u32) {
    par for i in 0..N {
        y[i] = x[i] + 1u32;
    }
}
"#,
            "bump",
            &spec,
            PrecisionContract::Exact,
        ).unwrap());
        let values = || Arc::new(TensorInner::zeros(&charges, representation("u32").unwrap(), &[4]).unwrap());
        let other = devices.open_own(
            device.info().id(),
            Default::default(),
            vec![Arc::new(seismic_memory::entry::Tally::unbounded(
                seismic_topology::StoreIdentity::HostRam,
            ))],
        ).unwrap();
        // A second opening has the same physical identity and target. Even
        // with no arguments to reveal a foreign tensor, reject before binding.
        let empty = DispatchArgs::with_capacity(0, 0);
        assert!(matches!(
            prepare_launch(&other, &formed, &empty, None),
            Err(DispatchError::DeviceMismatch { .. })
        ));
        assert!(matches!(
            DispatchBatch::new(&other).enqueue(&formed, &empty),
            Err(DispatchError::DeviceMismatch { .. })
        ));
        assert!(matches!(
            execute_formed_per_launch_synced(&other, &formed, &empty, |_, _| unreachable!()),
            Err((None, DispatchError::DeviceMismatch { .. }))
        ));
        let x = values();
        let mut batch = DispatchBatch::new(&device);
        {
            let intermediate = values();
            for (source, destination) in [(&x, &intermediate), (&intermediate, &x)] {
                let mut args = DispatchArgs::with_capacity(2, 0);
                args.params.push(("x", BoundArg::Tensor { tensor: source, cert: None, mutable: false }));
                args.params.push(("y", BoundArg::Tensor { tensor: destination, cert: None, mutable: true }));
                batch.enqueue(&formed, &args).unwrap();
            }
        }
        let launches = batch.launches().count();
        let replay = batch.into_replay(&charges).unwrap();
        assert_eq!(replay.calls().len(), 2);
        assert_eq!(launches, replay.calls().iter().map(|c| c.launches().len()).sum::<usize>());
        assert!(replay.calls().iter().all(|c| std::ptr::eq(c.formed(), formed.as_ref())));
        drop(formed);
        assert!(replay.submit(0).is_err());
        let fresh = replay.fresh(&charges).unwrap();
        for (before, after) in replay.calls().iter().zip(fresh.calls()) {
            assert!(std::ptr::eq(before.formed(), after.formed()));
            assert_eq!(before.words(), after.words());
        }
        let (pending, timing) = replay.submit_measured(3).unwrap();
        drop(replay);
        pending.wait().unwrap();
        assert!(timing.device_seconds().unwrap().is_finite());
        assert_eq!(x.read_to_host().unwrap(), 6u32.to_le_bytes().repeat(4));
        fresh.submit(1).unwrap().wait().unwrap();
        assert_eq!(x.read_to_host().unwrap(), 8u32.to_le_bytes().repeat(4));
    }

    #[test]
    fn enqueue_formed_standalone_write_advances_index_cache_and_evicts_shadow() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);

        // Standalone writer kernel that overwrites `idx[i]` with an out-of-range index `99`.
        const WRITER_SRC: &str = r#"
fn write_oob_indices<dim N>(
    idx: &mut [N] u32,
) {
    par for i in 0..N {
        idx[i] = 99u32;
    }
}
"#;
        let formed_writer = form_for_device(
            &device,
            WRITER_SRC,
            "write_oob_indices",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form write_oob_indices");

        let u32_id = representation("u32").expect("u32");
        let idx = Arc::new(TensorInner::zeros(&charges, u32_id, &[4]).expect("idx tensor"));
        let safe_vals: [u32; 4] = [0, 1, 2, 3];
        let safe_bytes: Vec<u8> = safe_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        idx.write_from_host(&safe_bytes).expect("write safe indices");
        record_host_tensor_shadow(&idx, &safe_bytes);

        let cache = device_index_cache(&device);
        let geom = tensor_geometry(&idx);
        let gen_before = cache.current_write_gen(geom.allocation_id);
        let snap_before = InputGenSnapshot {
            geometry: geom.clone(),
            write_gen: gen_before,
        };
        let cert = certify_host_indices_u32(&idx, &safe_vals, 8, None)
            .expect("certify safe indices in [0, 8)");
        assert!(
            cache.host_shadow(&snap_before).is_some(),
            "host shadow must be present before standalone write"
        );

        // Overwrite `idx` via standalone `enqueue_formed` with out-of-range values (99 >= 8).
        let mut args = DispatchArgs::with_capacity(1, 0);
        args.params.push((
            "idx",
            BoundArg::Tensor {
                tensor: &idx,
                cert: None,
                mutable: true,
            },
        ));
        enqueue_formed(&device, &formed_writer, &args)
            .expect("standalone write enqueue")
            .wait()
            .expect("standalone write wait");

        // 1. ValidatedIndexCache write_gen must have advanced AND stale host shadow must be evicted.
        let gen_after = cache.current_write_gen(geom.allocation_id);
        assert!(
            gen_after > gen_before,
            "standalone enqueue_formed write must advance ValidatedIndexCache write_gen ({gen_before} -> {gen_after})"
        );
        assert!(
            cache.host_shadow(&snap_before).is_none(),
            "standalone enqueue_formed write must evict stale host shadow"
        );
        let snap_after = InputGenSnapshot {
            geometry: geom,
            write_gen: gen_after,
        };
        assert!(
            cache.host_shadow(&snap_after).is_none(),
            "no stale host shadow may exist at new write_gen"
        );

        // 2. Stale certificate MUST be rejected both at the old snapshot (StaleGeneration)
        //    and at the live post-write snapshot (CertificateMismatch).
        let ob = ResolvedObligation::IndexBounds {
            bound: 8,
            absent_sentinel: None,
        };
        let key = ObligationKey::from_resolved(&ob);
        assert!(
            matches!(
                cache.pin_and_lookup(std::slice::from_ref(&snap_before), key, |_| true),
                Err(CertError::StaleWriteGen { .. })
            ),
            "stale snapshot must be rejected as StaleGeneration after standalone write"
        );
        assert!(
            matches!(
                cache.bind_consumer_cert(
                    &cert,
                    std::slice::from_ref(&snap_after),
                    key,
                    QueueSeq {
                        queue_id: 1,
                        submit_seq: 1,
                    },
                ),
                Err(CertError::CertificateMismatch)
            ),
            "stale BufferCert must be rejected as CertificateMismatch at live post-write gen"
        );

        // 3. Re-reading device bytes confirms the out-of-range values (99) were actually written.
        let raw = idx.read_to_host().expect("read_to_host");
        let written: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(written, vec![99, 99, 99, 99]);
    }

    #[test]
    fn write_from_host_between_prepare_and_issue_rejected_for_cert_and_f16_proof() {
        use crate::execution::compile::form_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);

        const SRC: &str = r#"
fn q8_check<dim K>(
    w: &[1, K] gguf_q8_0,
    out: &mut [1] f32,
) {
    par for i in 0..1 {
        let s: f32 = reduce(Sum) for k in 0..K {
            f32(w[i, k])
        };
        out[i] = 42.0f32 + s * 0.0f32;
    }
}
"#;
        let formed_base = form_for_device(
            &device,
            SRC,
            "q8_check",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form q8_check");
        let w_ord = formed_base
            .prepared()
            .dispatch_layout()
            .tensor_params
            .iter()
            .find(|p| p.name == "w")
            .expect("w param")
            .buffer_ordinal;
        let formed = formed_base.into_with_decoded_weight_fits_f16_buffers(vec![w_ord]);

        const F16_SCALE_32768: u16 = 0x7800;
        const F16_SCALE_0_25: u16 = 0x3400;
        let make_q8_block = |scale_f16_bits: u16, code: i8| -> Vec<u8> {
            let mut buf = vec![0u8; 34];
            let scale_f16 = scale_f16_bits.to_le_bytes();
            buf[0] = scale_f16[0];
            buf[1] = scale_f16[1];
            buf[2..34].fill(code as u8);
            buf
        };

        let q8_id = representation("gguf_q8_0").expect("gguf_q8_0");
        let f32_id = representation("f32").expect("f32");
        let w = Arc::new(TensorInner::zeros(&charges, q8_id, &[1, 32]).expect("w tensor"));
        let out = Arc::new(TensorInner::zeros(&charges, f32_id, &[1]).expect("out tensor"));
        let safe_bytes = make_q8_block(F16_SCALE_0_25, 2);
        let unsafe_bytes = make_q8_block(F16_SCALE_32768, 1);
        w.write_from_host(&safe_bytes).expect("write safe q8");

        let mut args = DispatchArgs::with_capacity(2, 0);
        args.params.push((
            "w",
            BoundArg::Tensor {
                tensor: &w,
                cert: None,
                mutable: false,
            },
        ));
        args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out,
                cert: None,
                mutable: true,
            },
        ));

        // 1. Prepare launch (pins `w` in ValidatedIndexCache AND verifies mutable F16 proof).
        let prepared = prepare_launch(&device, &formed, &args, None)
            .expect("prepare_launch with safe q8");

        // 2. Attempt `write_from_host` BETWEEN prepare and issue: MUST be rejected fail-closed
        //    BEFORE mutating host bytes or invalidating the mutable F16 proof!
        let err = w
            .write_from_host(&unsafe_bytes)
            .expect_err("write_from_host must fail closed while prepared launch pins allocation");
        assert!(
            err.to_string().contains("ValidatedIndexCache"),
            "expected ValidatedIndexCache pin rejection, got: {err}"
        );
        assert_eq!(
            w.read_to_host().expect("read w after rejected write"),
            safe_bytes,
            "rejected write_from_host must NOT mutate host bytes"
        );
        for proof in &prepared.weight_proofs {
            proof
                .assert_pinned()
                .expect("rejected write_from_host must NOT bump storage write_generation");
        }

        // 3. Also verify certified index pin rejects `write_from_host` before byte mutation.
        let u32_id = representation("u32").expect("u32");
        let idx = Arc::new(TensorInner::zeros(&charges, u32_id, &[4]).expect("idx tensor"));
        let good_idx: Vec<u8> = [0u32, 1, 2, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bad_idx: Vec<u8> = [99u32; 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        idx.write_from_host(&good_idx).expect("write good idx");
        let idx_cache = device_index_cache(&device);
        let idx_pin = idx_cache
            .pin_allocation(idx.allocation().identity())
            .expect("pin idx allocation");
        let idx_err = idx
            .write_from_host(&bad_idx)
            .expect_err("write_from_host must fail closed while idx is pinned");
        assert!(
            idx_err.to_string().contains("ValidatedIndexCache"),
            "expected ValidatedIndexCache rejection on pinned idx, got: {idx_err}"
        );
        assert_eq!(
            idx.read_to_host().expect("read idx after rejected write"),
            good_idx,
            "rejected write_from_host must NOT mutate idx bytes"
        );
        drop(idx_pin);
        idx.write_from_host(&bad_idx)
            .expect("write_from_host succeeds after idx pin drops");

        // 4. Once prepared launch drops (releasing its pins), `write_from_host` succeeds cleanly.
        drop(prepared);
        w.write_from_host(&unsafe_bytes)
            .expect("write_from_host succeeds after prepared launch pins drop");
        assert_eq!(w.read_to_host().expect("read w"), unsafe_bytes);
    }

    #[test]
    fn write_chunks_panic_unwind_invalidates_stale_cert_and_host_shadow() {
        use seismic_lang::registry::representation;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);
        let u32_id = representation("u32").expect("u32");
        let idx = Arc::new(TensorInner::zeros(&charges, u32_id, &[4]).expect("idx tensor"));
        let good_vals = [0u32, 1, 2, 3];
        let good_bytes: Vec<u8> = good_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bad_bytes: Vec<u8> = [99u32, 99, 99, 99]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        idx.write_from_host(&good_bytes).expect("write good idx");

        // Certify the allocation and record its host shadow at `gen_before`.
        let cache = device_index_cache(&device);
        let alloc_id = idx.allocation().identity();
        let geom = tensor_geometry(&idx);
        let gen_before = cache.current_write_gen(alloc_id);
        let snap_before = InputGenSnapshot {
            write_gen: gen_before,
            geometry: geom.clone(),
        };
        record_host_tensor_shadow(&idx, &good_bytes);
        let cert = certify_host_indices_u32(&idx, &good_vals, 4, None)
            .expect("certify_host_indices_u32");
        assert!(
            cache.host_shadow(&snap_before).is_some(),
            "host shadow must be present before write_chunks"
        );

        // Panic mid-`write_chunks` AFTER mutating host bytes.
        let idx_ref = Arc::clone(&idx);
        let bad_ref = bad_bytes.clone();
        let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _ = idx_ref.write_chunks(|write| {
                write(0, &bad_ref)?;
                panic!("simulated caller panic mid-write_chunks");
            });
        }));
        assert!(
            unwind_res.is_err(),
            "simulated panic inside write_chunks closure must unwind"
        );

        // Unwind drop of armed `HostWriteCacheGuard` must advance `write_gen`,
        // evict the stale host shadow, and reject the previously issued cert.
        let gen_after = cache.current_write_gen(alloc_id);
        assert!(
            gen_after > gen_before,
            "write_gen must advance on write_chunks unwind (before={gen_before}, after={gen_after})"
        );
        let snap_after = InputGenSnapshot {
            write_gen: gen_after,
            geometry: geom,
        };
        assert!(
            cache.host_shadow(&snap_before).is_none(),
            "stale host shadow at gen_before must be evicted on unwind"
        );
        assert!(
            cache.host_shadow(&snap_after).is_none(),
            "no host shadow may exist at gen_after after uncertain unwind"
        );
        let resolved = ResolvedObligation::IndexBounds {
            bound: 4,
            absent_sentinel: None,
        };
        let key = ObligationKey::from_resolved(&resolved);
        assert!(
            cache
                .bind_consumer_cert(
                    &cert,
                    std::slice::from_ref(&snap_after),
                    key,
                    QueueSeq {
                        queue_id: 1,
                        submit_seq: 1,
                    },
                )
                .is_err(),
            "stale BufferCert from before write_chunks unwind must be rejected"
        );

        // The write reservation must also have been cleanly released on unwind so
        // subsequent host writes succeed.
        idx.write_from_host(&good_bytes)
            .expect("write_from_host must succeed after write_chunks unwind releases reservation");
        assert_eq!(idx.read_to_host().expect("read idx"), good_bytes);
    }

    #[test]
    fn specialized_extent_bound_rejects_runtime_exceeding_cap_and_allows_interleaved_q_last() {
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let p_val = ValId(0);
        let s_val = ValId(1);
        let i_val = ValId(2);
        // Specialized cap: `W = 2*P + S <= 128` (NOT `q.last = 2*P + S + I`!).
        let w_sym = SymExpr::Add(
            Box::new(SymExpr::Mul(
                Box::new(SymExpr::Const(2)),
                Box::new(SymExpr::Param(p_val)),
            )),
            Box::new(SymExpr::Param(s_val)),
        );
        let layout = DispatchLayout {
            tensor_params: vec![],
            scalar_params: vec![],
            inferred_dim_params: vec![],
            domains: vec![],
            explicit_dim_params: vec![
                DispatchDimParam {
                    name: "P".into(),
                    val_id: p_val,
                    specialized: None,
                },
                DispatchDimParam {
                    name: "S".into(),
                    val_id: s_val,
                    specialized: Some(0),
                },
                DispatchDimParam {
                    name: "I".into(),
                    val_id: i_val,
                    specialized: None,
                },
            ],
            elided_dim_vals: vec![],
            all_tensor_extents: vec![],
            slab_rows_words: vec![],
            param_words: vec![],
            buffer_count: 0,
            word_count: 0,
            scratch_workspace: None,
            dedicated_scratch_buffers: vec![],
            check_status_ordinal: None,
            checks: Default::default(),
            check_sites: HashMap::new(),
            scratch_tensor_layouts: vec![],
            launches: vec![],
            step_ops: vec![],
            obligations: vec![],
            produced_obligations: vec![],
            decoded_weight_fits_f16_buffers: vec![],
            specialized_extent_bounds: vec![(w_sym, 128)],
            region_bindings: DispatchRegionBindings::default(),
            manifest: None,
        };

        // Case 1: W = 2*64 + 0 = 128 <= 128 with interleaved gate I = 128 (`q.last = 256`) -> PASS!
        let args_ok = DispatchArgs {
            params: vec![
                ("P", BoundArg::Dim(64)),
                ("S", BoundArg::Dim(0)),
                ("I", BoundArg::Dim(128)),
            ],
            outputs: vec![],
        };
        assert!(
            bind_launch_env(&device, "attention_kv", &layout, &args_ok).is_ok(),
            "W=128 with interleaved I=128 (q.last=256) must pass W<=128 bound"
        );

        let wrong_specialization = DispatchArgs {
            params: vec![
                ("P", BoundArg::Dim(32)),
                ("S", BoundArg::Dim(32)),
                ("I", BoundArg::Dim(0)),
            ],
            outputs: vec![],
        };
        // 2*32 + 32 fits the capacity, but contradicts the exact S=0 fact.
        assert!(matches!(
            bind_launch_env(&device, "attention_kv", &layout, &wrong_specialization),
            Err(DispatchError::DimensionMismatch { val_id, expected: 0, actual: 32 })
                if val_id == s_val
        ));

        // Case 2: Runtime W = 2*80 + 0 = 160 > 128 -> MUST FAIL CLOSED!
        let args_exceed = DispatchArgs {
            params: vec![
                ("P", BoundArg::Dim(80)),
                ("S", BoundArg::Dim(0)),
                ("I", BoundArg::Dim(0)),
            ],
            outputs: vec![],
        };
        let err = bind_launch_env(&device, "attention_kv", &layout, &args_exceed)
            .err()
            .expect("runtime W=160 exceeding compiled cap W=128 must fail closed!");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("160") && msg.contains("128"),
            "error must cite runtime extent 160 and compiled cap 128, got: {msg}"
        );
    }

    fn admit_host_scratch_binding(
        device: &Arc<DeviceInner>,
        scope: &seismic_memory::ledger::Ledgers,
        group: &seismic_memory::ledger::StoreGroupLedgers,
        owner: seismic_memory::ledger::OwnerId,
        tag: seismic_memory::ledger::OwnerTag,
        bytes: u64,
    ) -> (crate::memory::Charges, seismic_memory::ledger::Claim) {
        use seismic_memory::ledger::{AdmitIntent, AdmitOutcome, StoreRequirement};
        use seismic_topology::StoreIdentity;

        scope.changes().change(|keeping| {
            let claiming = keeping.claims();
            let req = StoreRequirement::committed(StoreIdentity::HostRam, tag, bytes);
            match group.admit(&claiming, AdmitIntent::new(owner, vec![req])) {
                AdmitOutcome::Admitted(mut grouped) => {
                    let entry = grouped
                        .charges_for(0)
                        .expect("admitted arena charges")
                        .require(&StoreIdentity::HostRam)
                        .clone();
                    let runtime_charges =
                        crate::memory::Charges::in_store(device, Contract::DeviceOnly, entry);
                    let claim = grouped.take_claim(0).expect("admitted arena claim");
                    (runtime_charges, claim)
                }
                AdmitOutcome::Short(short) => {
                    panic!("expected Admitted for {bytes} bytes, got Short({short:?})")
                }
                AdmitOutcome::Pending(_) => {
                    panic!("expected Admitted for {bytes} bytes, got Pending")
                }
            }
        })
    }

    fn cpu_device_and_isolated_ledger(
        capacity: u64,
    ) -> (
        Arc<DeviceInner>,
        crate::memory::Charges,
        seismic_memory::ledger::Ledgers,
        seismic_memory::ledger::StoreGroupLedgers,
        seismic_memory::ledger::OwnerId,
        seismic_memory::ledger::OwnerTag,
    ) {
        use std::time::{Duration, Instant};

        use seismic_memory::ledger::{Ledgers, OwnerTag, Reading, Sampled};
        use seismic_memory::Lag;
        use seismic_topology::StoreIdentity;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(seismic_lang::registry::BackendName::Cpu)
            .expect("open CPU device");
        let base_charges = crate::memory::Charges::tally(&device);
        let scope = Ledgers::new();
        let owner = scope.mint_owner();
        let tag = OwnerTag::new(owner, 0x77);
        let group = scope.group([StoreIdentity::HostRam]);
        let at = Sampled::attempt(scope.changes(), &Instant::now, &|| (), 0)
            .expect("clean ledger sample")
            .0;
        group.ledger(&StoreIdentity::HostRam).expect("host ledger").read(
            at,
            Reading::device(
                capacity,
                capacity,
                Lag {
                    release: Duration::ZERO,
                    growth: Duration::ZERO,
                },
            ),
        );
        (device, base_charges, scope, group, owner, tag)
    }

    #[test]
    fn scratch_backing_owner_drop_arena_before_lease_keeps_alloc_and_claim_until_release() {
        use seismic_topology::StoreIdentity;

        let (device, base_charges, scope, group, owner, tag) =
            cpu_device_and_isolated_ledger(64 * 1024 * 1024);
        let _owner_guard = scope.changes().own();
        let ledger = group.ledger(&StoreIdentity::HostRam).expect("host ledger");

        let mut arena = StepScratchArena::new(&BTreeMap::new(), 0, base_charges);
        let plan = arena.plan_step(4096);
        let target_bytes = plan.residual_bytes();
        assert!(target_bytes >= 4096);

        let binding = admit_host_scratch_binding(&device, &scope, &group, owner, tag, target_bytes);
        arena
            .bind_planned(&device, plan, Some(binding))
            .expect("cold bind_planned succeeds");
        let mut lease = arena.lease_current_step();
        assert!(arena.is_backing_in_flight());

        // Drop the arena (simulating `drop(plan)` before `StepCompletion::wait()`).
        drop(arena);

        // Both the allocation AND its admitted ledger claim MUST remain alive while
        // the in-flight `StepScratchLease` is held.
        let mid = ledger.estimate();
        assert_eq!(mid.committed(), target_bytes);
        assert_eq!(mid.allocated(), target_bytes);

        // Releasing the lease drops `alloc` FIRST and `_claim` SECOND, returning to
        // baseline 0 exactly once.
        lease.release();
        let after = ledger.estimate();
        assert_eq!(after.allocated(), 0);
        assert_eq!(after.committed(), 0);
    }

    #[test]
    fn scratch_backing_owner_six_overlapping_flights_cross_standby_capacity_cleanly() {
        use seismic_topology::StoreIdentity;

        let (device, base_charges, scope, group, owner, tag) =
            cpu_device_and_isolated_ledger(64 * 1024 * 1024);
        let _owner_guard = scope.changes().own();
        let ledger = group.ledger(&StoreIdentity::HostRam).expect("host ledger");

        let mut arena = StepScratchArena::new(&BTreeMap::new(), 0, base_charges);
        let mut leases = Vec::new();
        let mut total_target = 0u64;

        // 6 overlapping flights cross `MAX_STANDBY_BACKINGS = 4`: evicted in-flight
        // `BackingSlot`s drop from the arena, but each flight's `StepScratchLease`
        // retains its `Arc<ScratchBackingOwner>` (keeping both `alloc` and `_claim` alive).
        for _ in 0..6 {
            let plan = arena.plan_step(4096);
            let target_bytes = plan.residual_bytes();
            assert!(target_bytes >= 4096);
            let binding =
                admit_host_scratch_binding(&device, &scope, &group, owner, tag, target_bytes);
            arena
                .bind_planned(&device, plan, Some(binding))
                .expect("overlapping bind_planned succeeds");
            total_target += target_bytes;
            leases.push(arena.lease_current_step());
        }

        let peak = ledger.estimate();
        assert_eq!(peak.committed(), total_target);
        assert_eq!(peak.allocated(), total_target);

        // Release all 6 flights and drop the arena; ledger must return to baseline 0 cleanly.
        for mut lease in leases {
            lease.release();
        }
        drop(arena);

        let after = ledger.estimate();
        assert_eq!(after.allocated(), 0);
        assert_eq!(after.committed(), 0);
    }

    #[test]
    fn scratch_backing_owner_failed_alloc_alongside_in_flight_preserves_primary() {
        use seismic_topology::StoreIdentity;

        let (device, base_charges, scope, group, owner, tag) =
            cpu_device_and_isolated_ledger(64 * 1024 * 1024);
        let _owner_guard = scope.changes().own();
        let ledger = group.ledger(&StoreIdentity::HostRam).expect("host ledger");

        let mut arena = StepScratchArena::new(&BTreeMap::new(), 0, base_charges);
        let plan1 = arena.plan_step(4096);
        let target1 = plan1.residual_bytes();
        let binding1 = admit_host_scratch_binding(&device, &scope, &group, owner, tag, target1);
        arena
            .bind_planned(&device, plan1, Some(binding1))
            .expect("initial bind_planned succeeds");
        let primary_id = arena.backing_identity().expect("primary backing id");
        let mut lease1 = arena.lease_current_step();
        assert!(arena.is_backing_in_flight());

        // Plan an `AllocateAlongsideInFlight` step, then fail allocation via a tight
        // `Tally` entry whose limit is smaller than `target2`.
        let plan2 = arena.plan_step(4096);
        assert!(matches!(
            plan2,
            super::super::layout::ArenaReusePlan::AllocateAlongsideInFlight { .. }
        ));
        let tight_entry: Arc<dyn seismic_memory::entry::Entry> =
            Arc::new(seismic_memory::entry::Tally::limited(StoreIdentity::HostRam, 16));
        let tight_charges =
            crate::memory::Charges::in_store(&device, Contract::DeviceOnly, tight_entry);
        let (_, dummy_claim) =
            admit_host_scratch_binding(&device, &scope, &group, owner, tag, 4096);

        let err = arena.bind_planned(&device, plan2, Some((tight_charges, dummy_claim)));
        assert!(err.is_err(), "tight charges must fail allocation");

        // Primary backing MUST remain intact and in-flight (never swapped out or dropped!).
        assert_eq!(arena.backing_identity(), Some(primary_id));
        assert!(arena.is_backing_in_flight());

        // Releasing flight 1 and dropping the arena returns the ledger to baseline 0 cleanly.
        lease1.release();
        drop(arena);
        let after = ledger.estimate();
        assert_eq!(after.allocated(), 0);
        assert_eq!(after.committed(), 0);
    }

    #[test]
    fn enqueue_formed_flushes_pending_slab_repairs_before_issue_and_preserves_reallocated_slot() {
        use crate::pool::{Pool, PoolCharges, SlabFill, SlabGeometry, SlabStore, BLOCK_ALIGNMENT};
        use crate::execution::compile::form_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;
        use seismic_native_target::errors::RefusalReading;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);

        const MARKER_SRC: &str = r#"
fn write_marker<dim N>(
    out: &mut [N] u32,
) {
    par for i in 0..N {
        out[i] = 0x1234_5678u32;
    }
}
"#;
        let formed = form_for_device(
            &device,
            MARKER_SRC,
            "write_marker",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form write_marker");

        let u32_id = representation("u32").expect("u32");
        let out = Arc::new(TensorInner::zeros(&charges, u32_id, &[4]).expect("out tensor"));
        let read_out = |t: &TensorInner| -> Vec<u32> {
            t.read_to_host()
                .expect("read out")
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let make_args = || {
            let mut args = DispatchArgs::with_capacity(1, 0);
            args.params.push((
                "out",
                BoundArg::Tensor {
                    tensor: &out,
                    cert: None,
                    mutable: true,
                },
            ));
            args
        };

        let (granule, block) = (1 << 16, 1 << 18);
        let pool = Pool::open(&PoolCharges::one(&charges), Contract::DeviceOnly, granule, block)
            .expect("open pool");
        let i32s = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
        let geometry = SlabGeometry {
            rows_per_slab: 4,
            logical_rows: 4 * 4,
            capacity: 4,
            slab_bytes: BLOCK_ALIGNMENT,
            slab_alignment: BLOCK_ALIGNMENT,
            regions: vec![(i32s, vec![2], 0)],
        };
        let slabs = SlabStore::in_pool(&charges, &pool, geometry, &[]).expect("create slab store");
        assert_eq!(slabs.add_slabs(4, SlabFill::Unwritten).unwrap(), vec![0, 1, 2, 3]);

        // 1. Inject repoint failure and free slots 1 & 2 -> deferred absent repoints registered.
        let refusal = ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::Host,
        };
        slabs.set_inject_point_error(Some(refusal.clone()));
        assert_eq!(slabs.free_slabs(&[1, 2]).unwrap(), 2);
        assert!(device.pending_slab_repairs.has_pending());

        // 2. Formed submission MUST fail BEFORE issue with pending repair retained.
        let err = match enqueue_formed(&device, &formed, &make_args()) {
            Err(e) => e,
            Ok(_) => panic!("enqueue_formed must fail while pending slab repair fails"),
        };
        assert!(
            matches!(err, DispatchError::Execution(ExecutionError::DeviceRefused { .. })),
            "expected Execution(DeviceRefused), got: {err}"
        );
        assert_eq!(
            read_out(&out),
            vec![0, 0, 0, 0],
            "kernel must NOT have issued when pending slab repair failed"
        );
        assert!(
            device.pending_slab_repairs.has_pending(),
            "pending slab repair must remain retained after failed flush"
        );

        // 3. Reallocate slot 1 (clearing pressure for add_slabs), then defer slot 3 under
        //    injected error so a pending repair is still active before retry.
        slabs.set_inject_point_error(None);
        assert_eq!(slabs.add_slabs(1, SlabFill::Unwritten).unwrap(), vec![1]);
        slabs.set_inject_point_error(Some(refusal));
        assert!(slabs.free_slab(3).unwrap());
        assert!(device.pending_slab_repairs.has_pending());
        assert!(matches!(
            enqueue_formed(&device, &formed, &make_args()),
            Err(DispatchError::Execution(ExecutionError::DeviceRefused { .. }))
        ));
        assert_eq!(read_out(&out), vec![0, 0, 0, 0]);

        // 4. Clear error -> retry succeeds repair + issues ONCE, and reallocated slot 1 survives.
        slabs.set_inject_point_error(None);
        enqueue_formed(&device, &formed, &make_args())
            .expect("enqueue_formed must succeed once repair clears")
            .wait()
            .expect("wait");
        assert!(
            !device.pending_slab_repairs.has_pending(),
            "pending slab repairs must be cleared after successful flush"
        );
        assert_eq!(read_out(&out), vec![0x1234_5678u32; 4]);

        let table = slabs.table(0).unwrap().read_to_host().unwrap();
        let slot1 = u64::from_le_bytes(table[8..16].try_into().unwrap());
        let slot2 = u64::from_le_bytes(table[16..24].try_into().unwrap());
        let slot3 = u64::from_le_bytes(table[24..32].try_into().unwrap());
        assert_ne!(
            slot1,
            slabs.absent_address(),
            "reallocated slot 1 must retain its new granule address"
        );
        assert_eq!(slot2, slabs.absent_address(), "freed slot 2 repaired to pool.absent");
        assert_eq!(slot3, slabs.absent_address(), "freed slot 3 repaired to pool.absent");
    }

    #[test]
    fn aligned_page_bytes_checks_mapping_base_and_length_not_subview_offset() {
        use seismic_lang::registry::representation;

        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");
        let cache = device_index_cache(&device);

        // 256-byte allocation (64-byte aligned base & length) with a +16 byte subview
        // (not 64-byte aligned offset). `AlignedPageBytes(64)` must check the
        // underlying mapping base+length and ACCEPT the +16 subview.
        let backing = Arc::new(TensorInner::zeros(&charges, f32_id, &[64]).expect("256B backing"));
        let subview = Arc::new(backing.slice_leading(4, 16).expect("+16B subview"));
        assert_eq!(subview.byte_offset(), 16);
        let undersized = Arc::new(TensorInner::zeros(&charges, f32_id, &[4]).expect("16B backing"));

        let manifest = ExecutableManifest {
            fingerprint: [0u8; 32],
            compile_equiv_digest: [0u8; 32],
            graph_compat_digest: [0u8; 32],
            bind_requirements: vec![seismic_schedule::TensorBindRequirement {
                tensor: TensorId(7),
                requirement: seismic_operand::BindRequirement::AlignedPageBytes(64),
            }],
            proof_obligations: Vec::new(),
            origin_manifests: Vec::new(),
        };
        let val_env = HashMap::new();
        let tensor_extents_env = HashMap::new();
        let bound_scalars = BoundManifestScalars {
            val_env: &val_env,
            tensor_extents_env: &tensor_extents_env,
        };

        let ok_tensors = BoundManifestTensors {
            by_tensor_id: HashMap::from([(TensorId(7), &subview), (TensorId(8), &undersized)]),
            by_storage_id: HashMap::new(),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::new(),
        };
        validate_manifest_obligations(&manifest, &ok_tensors, &bound_scalars, &cache)
            .expect("AlignedPageBytes must accept a +16 subview inside a 64B-aligned mapping");

        let bad_tensors = BoundManifestTensors {
            by_tensor_id: HashMap::from([(TensorId(7), &undersized), (TensorId(8), &subview)]),
            by_storage_id: HashMap::new(),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::new(),
        };
        assert!(
            validate_manifest_obligations(&manifest, &bad_tensors, &bound_scalars, &cache).is_err(),
            "AlignedPageBytes must reject a mapping shorter than the required page size"
        );
    }

    #[test]
    fn no_alias_checks_all_scratch_views_on_same_storage_id() {
        use seismic_loop_ir::StorageId;
        use seismic_schedule::planning::region_compose::ProofObligation;

        let cache = ValidatedIndexCache::new();
        let manifest = ExecutableManifest {
            fingerprint: [0u8; 32],
            compile_equiv_digest: [0u8; 32],
            graph_compat_digest: [0u8; 32],
            proof_obligations: vec![ProofObligation::NoAlias {
                origin: "scratch_multi_view".to_owned(),
                a: StorageId(1),
                b: StorageId(2),
            }],
            bind_requirements: Vec::new(),
            origin_manifests: Vec::new(),
        };
        let val_env = HashMap::new();
        let tensor_extents_env = HashMap::new();
        let bound_scalars = BoundManifestScalars {
            val_env: &val_env,
            tensor_extents_env: &tensor_extents_env,
        };
        let empty_tensors = BoundManifestTensors {
            by_tensor_id: HashMap::new(),
            by_storage_id: HashMap::new(),
            planes_by_tensor_id: HashMap::new(),
            ordinal_by_tensor_id: HashMap::new(),
        };

        let make_layout = |tid: u32, sid: u32, off: i64, len: i64| DispatchScratchTensorLayout {
            tensor_id: TensorId(tid),
            storage_id: StorageId(sid),
            buffer_ordinal: Some(0),
            elem_bytes: 4,
            effective_byte_offset: SymExpr::Const(off),
            byte_len: SymExpr::Const(len),
            strides: Vec::new(),
        };

        // First view on StorageId(1) is disjoint [0..64) vs StorageId(2) [128..192),
        // but the SECOND view on StorageId(1) [160..224) overlaps StorageId(2).
        let overlapping = vec![
            make_layout(10, 1, 0, 64),
            make_layout(11, 1, 160, 64),
            make_layout(20, 2, 128, 64),
        ];
        let err = validate_manifest_obligations_with_scratch(
            &manifest,
            &empty_tensors,
            &bound_scalars,
            &overlapping,
            &cache,
        )
        .expect_err("overlapping second scratch view on same StorageId must be rejected");
        assert!(
            matches!(err, DispatchError::SymEval(ref msg) if msg.contains("overlaps")),
            "expected SymEval overlap error, got: {err}"
        );

        // Moving the second view to a disjoint interval [256..320) must pass.
        let disjoint = vec![
            make_layout(10, 1, 0, 64),
            make_layout(11, 1, 256, 64),
            make_layout(20, 2, 128, 64),
        ];
        validate_manifest_obligations_with_scratch(
            &manifest,
            &empty_tensors,
            &bound_scalars,
            &disjoint,
            &cache,
        )
        .expect("all pairwise-disjoint scratch views must pass NoAlias");

        // Missing peer StorageId(2) must still fail closed with MissingArg.
        let missing_peer = vec![make_layout(10, 1, 0, 64)];
        assert!(matches!(
            validate_manifest_obligations_with_scratch(
                &manifest,
                &empty_tensors,
                &bound_scalars,
                &missing_peer,
                &cache,
            ),
            Err(DispatchError::MissingArg { .. })
        ));
    }

    #[test]
    fn physical_slice_traces_preserve_launch_index_and_offset() {
        let mut counts = HashMap::new();
        for (occurrence, (offset, size)) in [(0, 16), (16, 16), (32, 1)].into_iter().enumerate() {
            let groups = [size, 2, 1];
            let launch = PreparedKernelLaunch {
                dispatch_base: [offset, 0, 0],
                launch_index: 4,
                check_status_ordinal: None,
                grid: ResolvedGrid::Direct(groups),
                block: [32, 1, 1],
                dynamic_smem_bytes: 0,
            };
            let trace = launch.traced("sliced", groups, &mut counts);
            assert_eq!((trace.launch, trace.occurrence), (4, occurrence));
            let geometry = trace.geometry.unwrap();
            assert_eq!(geometry.dispatch_base, [offset, 0, 0]);
            assert_eq!(geometry.workgroups, groups);
        }
    }

    #[test]
    fn native_indirect_grid_requires_xyz_even_with_scalar_envelope() {
        use crate::compile_bridge::{metal_device_spec_from_props, vulkan_device_spec_from_props};

        let launch = |command| PreparedKernelLaunch {
            dispatch_base: [0; 3],
            launch_index: 0,
            check_status_ordinal: None,
            grid: ResolvedGrid::Indirect { command, max_grid: [4, 1, 1] },
            block: [1; 3],
            dynamic_smem_bytes: 0,
        };
        for target in [metal_device_spec_from_props(None, false), vulkan_device_spec_from_props(None)] {
            assert!(matches!(
                launch(IndirectCommand::Count(0)).checked_grid("bound", 0, &target),
                Err(DispatchError::InvalidIndirectGrid(_))
            ));
            assert_eq!(
                launch(IndirectCommand::Xyz(0)).checked_grid("bound", 0, &target).unwrap(),
                [4, 1, 1]
            );
        }
    }

    #[test]
    fn indirect_command_width_follows_offset_view_and_scratch_declaration() {
        let device = Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let words = [0u32, 2, 0, 1].into_iter().flat_map(u32::to_ne_bytes).collect::<Vec<_>>();
        let backing = TensorInner::from_host(
            &charges, seismic_lang::registry::representation("u32").unwrap(), &[4], &words,
        ).unwrap();
        let launch = DispatchLaunch {
            independent_simt_attention: false,
            has_in_dispatch_wait: false,
            ring_actions: vec![],
            checked: false,
            grid: DispatchGrid::Indirect {
                command_tensor: TensorId(0),
                producer_step: seismic_schedule::StepNodeId(0),
                max_grid: [4, 3, 2].map(SymExpr::Const),
            },
            block: [1; 3],
            dynamic_smem_bytes: 0,
            indirect_command_ordinal: Some(0),
        };
        for (len, expected) in [(1, [2, 1, 1]), (3, [2, 0, 1])] {
            let view = Arc::new(backing.slice_leading(1, 1 + len).unwrap());
            let grid = resolve_launch_grid(
                &launch, &HashMap::new(), &HashMap::new(), &[Some(&view)], &[],
            ).unwrap();
            let ResolvedGrid::Indirect { command, max_grid } = grid else { panic!() };
            let wire = serde_json::to_vec(&command).unwrap();
            assert_eq!(serde_json::from_slice::<IndirectCommand>(&wire).unwrap(), command);
            assert_eq!(read_cpu_indirect_grid(
                command, &device, view.allocation(), view.byte_offset(), max_grid,
            ).unwrap(), expected);
            let scratch = DedicatedScratchBuffer {
                tensor_id: TensorId(0),
                buffer_ordinal: 0,
                byte_size: SymExpr::Const(4 * len as i64),
                is_indirect_command: true,
            };
            assert_eq!(resolve_launch_grid(
                &launch, &HashMap::new(), &HashMap::new(), &[None], &[scratch],
            ).unwrap(), grid);
        }
        let short = Arc::new(backing.slice_leading(1, 3).unwrap());
        assert!(resolve_launch_grid(
            &launch, &HashMap::new(), &HashMap::new(), &[Some(&short)], &[],
        ).is_err());
        let alloc = backing.allocation();
        assert!(read_cpu_indirect_grid(
            IndirectCommand::Xyz(0), &device, alloc, alloc.bytes() - 4, [1; 3],
        ).is_err());
        // Out-of-bounds indirect grid must fail closed rather than silently clamping.
        let oob_view = Arc::new(backing.slice_leading(1, 4).unwrap());
        assert!(matches!(
            read_cpu_indirect_grid(
                IndirectCommand::Xyz(0), &device, oob_view.allocation(), oob_view.byte_offset(), [1, 3, 2],
            ),
            Err(DispatchError::InvalidIndirectGrid(_))
        ));
    }

    #[test]
    fn launch_grid_limits_are_per_axis_at_binding() {
        for grid in [[256, 256, 1], [65_536, 1, 1], [1, 1, 65_536]] {
            for resolved in [
                ResolvedGrid::Direct(grid),
                ResolvedGrid::Indirect { command: IndirectCommand::Xyz(0), max_grid: grid },
            ] {
                let result = resolved.checked_dimensions("bound", 0, [65_535; 3]);
                if grid == [256, 256, 1] {
                    assert_eq!(result.unwrap(), grid);
                } else {
                    assert!(matches!(result, Err(DispatchError::SymEval(_))));
                }
            }
        }
    }

    #[test]
    fn cuda_pdl_checks_the_loaded_wave_limit_for_each_bound_grid() {
        use ResolvedGrid::{Direct, Indirect};
        let capacity = 170 * 2;
        assert!(cuda_grid_fits_wave(Direct([340, 1, 1]), capacity));
        assert!(cuda_grid_fits_wave(Direct([17, 5, 4]), capacity));
        assert!(!cuda_grid_fits_wave(Direct([341, 1, 1]), capacity));
        // A loaded kernel using more registers may allow only one CTA per SM.
        assert!(!cuda_grid_fits_wave(Direct([200, 1, 1]), 170));
        assert!(!cuda_grid_fits_wave(Direct([1, 1, 1]), 0));
        assert!(!cuda_grid_fits_wave(Direct([1, 0, 1]), capacity));
        assert!(!cuda_grid_fits_wave(Direct([u64::MAX, 2, 1]), u64::MAX));
        assert!(!cuda_grid_fits_wave(
            Indirect { command: IndirectCommand::Xyz(0), max_grid: [1, 1, 1] },
            capacity,
        ));
    }

    #[test]
    fn cuda_step_graph_pdl_restricted_to_first_sublaunch_and_zero_launch_forwards_deps() {
        use super::super::step_graph::EdgeMode;

        // PDL is allowed ONLY on inter-node edge (sub_idx == 0) with ProgrammaticOverlap.
        let overlap = EdgeMode::ProgrammaticOverlap;
        assert_eq!(cuda_pdl_predecessor(0, overlap, &[7], true), Some(7));
        assert_eq!(cuda_pdl_predecessor(1, overlap, &[7], true), None);
        assert_eq!(cuda_pdl_predecessor(2, overlap, &[7], true), None);
        assert_eq!(cuda_pdl_predecessor(0, EdgeMode::Strict, &[7], true), None);
        assert_eq!(cuda_pdl_predecessor(1, EdgeMode::Strict, &[7], true), None);
        assert_eq!(cuda_pdl_predecessor(0, overlap, &[7], false), None);
        assert_eq!(cuda_pdl_predecessor(0, overlap, &[], true), None);
        assert_eq!(cuda_pdl_predecessor(0, overlap, &[7, 8], true), None);

        // Transitive dependency forwarding across 0-launch nodes (including multi-pred fan-in):
        // Node 0 -> [10], Node 1 -> [20], Node 2 (0 launches, preds=[0, 1]) -> [10, 20],
        // Node 3 (0 launches, preds=[2, 0]) -> [10, 20] (deduped),
        // Node 4 (preds=[3]) sees [10, 20].
        let mut terminal_tokens: Vec<Vec<u32>> = vec![vec![10], vec![20]];
        let mut forwarded_2 = Vec::new();
        collect_unique_pred_tokens(&[0, 1], &terminal_tokens, &mut forwarded_2);
        assert_eq!(forwarded_2, vec![10, 20]);
        terminal_tokens.push(forwarded_2);

        let mut forwarded_3 = Vec::new();
        collect_unique_pred_tokens(&[2, 0], &terminal_tokens, &mut forwarded_3);
        assert_eq!(forwarded_3, vec![10, 20]);
        terminal_tokens.push(forwarded_3);

        let mut deps_4 = Vec::new();
        collect_unique_pred_tokens(&[3], &terminal_tokens, &mut deps_4);
        assert_eq!(deps_4, vec![10, 20]);
    }

    #[test]
    fn cpu_dispatch_schedules_multi_cta_grid_on_worker_pool() {
        use super::super::compile::form_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::registry::representation;
        use seismic_lang::program::StagedBindings;

        // Exercise the same distribution that prices the multi-CTA grid.
        const SRC: &str = r#"
fn scale_2d<dim M, dim N>(
    src: &[M, N] f32,
    out: &mut [M, N] f32,
) {
    par for i in 0..M {
        par for j in 0..N {
            out[i, j] = src[i, j] * 2.0f32 + 1.0f32;
        }
    }
}
"#;
        let devices = Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("open CPU backend");
        let charges = crate::memory::Charges::tally(&device);
        let f32_id = representation("f32").expect("f32 repr");

        let formed = form_for_device(
            &device,
            SRC,
            "scale_2d",
            &StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect("form scale_2d on CPU");

        let (m, n) = (64usize, 256usize);
        let input: Vec<f32> = (0..m * n).map(|k| (k as f32) * 0.25).collect();
        let src_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        let src = Arc::new(
            TensorInner::from_host(&charges, f32_id, &[m as u64, n as u64], &src_bytes)
                .expect("upload src"),
        );
        let out = Arc::new(
            TensorInner::zeros(&charges, f32_id, &[m as u64, n as u64]).expect("alloc out"),
        );
        let mut args = DispatchArgs::with_capacity(2, 0);
        args.params.push((
            "src",
            BoundArg::Tensor {
                tensor: &src,
                cert: None,
                mutable: false,
            },
        ));
        args.params.push((
            "out",
            BoundArg::Tensor {
                tensor: &out,
                cert: None,
                mutable: true,
            },
        ));
        enqueue_formed(&device, &formed, &args)
            .expect("enqueue_formed on CPU")
            .wait()
            .expect("wait");

        let got_bytes = out.read_to_host().expect("read out");
        let got: Vec<f32> = got_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got.len(), input.len());
        for (idx, (&g, &x)) in got.iter().zip(&input).enumerate() {
            let expected = x * 2.0 + 1.0;
            assert!(
                (g - expected).abs() < 1e-6,
                "mismatch at {idx}: got {g}, expected {expected}"
            );
        }
    }

    #[test]
    fn changing_memory_yield_blocks_host_gated_compute_outside_order_and_never_stalls_fill_or_idle() {
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering as AtomicOrdering};
        use std::sync::{Condvar, Mutex};

        struct GateState {
            active_host_gated: u32,
            changing_memory_waiting: u32,
            changing_memory_active: bool,
            yielders_waiting: u32,
        }

        struct MockMemoryGate {
            state: Mutex<GateState>,
            changed: Condvar,
            pending: AtomicU32,
        }

        impl MockMemoryGate {
            fn new() -> Self {
                Self {
                    state: Mutex::new(GateState {
                        active_host_gated: 0,
                        changing_memory_waiting: 0,
                        changing_memory_active: false,
                        yielders_waiting: 0,
                    }),
                    changed: Condvar::new(),
                    pending: AtomicU32::new(0),
                }
            }

            fn sync_pending(&self, s: &GateState) {
                self.pending.store(
                    s.changing_memory_waiting + u32::from(s.changing_memory_active),
                    AtomicOrdering::Release,
                );
            }

            fn begin_flight(&self) {
                let mut s = self.state.lock().unwrap();
                s.active_host_gated += 1;
            }

            fn end_flight(&self) {
                let mut s = self.state.lock().unwrap();
                s.active_host_gated -= 1;
                self.changed.notify_all();
            }

            fn has_changing_memory_pending(&self) -> bool {
                self.pending.load(AtomicOrdering::Acquire) > 0
            }

            fn wait_for_changing_memory(&self) -> bool {
                if !self.has_changing_memory_pending() {
                    return false;
                }
                let mut s = self.state.lock().unwrap();
                let mut blocked = false;
                while s.changing_memory_active || s.changing_memory_waiting > 0 {
                    blocked = true;
                    s.yielders_waiting += 1;
                    self.changed.notify_all();
                    s = self.changed.wait(s).unwrap();
                    s.yielders_waiting -= 1;
                }
                blocked
            }

            fn run_changing_memory(&self, seq: &AtomicUsize) -> (usize, usize) {
                let mut s = self.state.lock().unwrap();
                s.changing_memory_waiting += 1;
                self.sync_pending(&s);
                self.changed.notify_all();
                while s.active_host_gated > 0 || s.changing_memory_active {
                    s = self.changed.wait(s).unwrap();
                }
                s.changing_memory_waiting -= 1;
                s.changing_memory_active = true;
                self.sync_pending(&s);
                drop(s);
                let entered = seq.fetch_add(1, AtomicOrdering::SeqCst);
                let done = seq.fetch_add(1, AtomicOrdering::SeqCst);
                let mut s = self.state.lock().unwrap();
                s.changing_memory_active = false;
                self.sync_pending(&s);
                self.changed.notify_all();
                (entered, done)
            }
        }

        let gate = Arc::new(MockMemoryGate::new());
        let order = Arc::new(Mutex::new(()));
        let seq = Arc::new(AtomicUsize::new(1));

        // 1. Idle path: no changing_memory pending -> host-gated Compute never stalls.
        let mut idle_blocked = true;
        let _idle_guard = acquire_after_changing_memory_yield(
            NativeQueue::Compute,
            true,
            || {
                idle_blocked = gate.wait_for_changing_memory();
            },
            || Ok::<_, ()>(order.try_lock().expect("order uncontended when idle")),
        )
        .unwrap();
        assert!(!idle_blocked, "host-gated compute must not block when no changing_memory is pending");
        drop(_idle_guard);

        // 2. Active flight + pending changing_memory writer -> host-gated Compute
        //    must yield OUTSIDE `order` so Fill and ordinary Compute never deadlock.
        gate.begin_flight();

        let writer_gate = Arc::clone(&gate);
        let writer_seq = Arc::clone(&seq);
        let writer = std::thread::spawn(move || writer_gate.run_changing_memory(&writer_seq));

        // Deterministically wait until writer has published `changing_memory_waiting > 0`.
        {
            let s = gate.state.lock().unwrap();
            let _s = gate
                .changed
                .wait_while(s, |s| s.changing_memory_waiting == 0)
                .unwrap();
        }
        assert!(gate.has_changing_memory_pending());

        let sub_gate = Arc::clone(&gate);
        let sub_order = Arc::clone(&order);
        let sub_seq = Arc::clone(&seq);
        let submitter = std::thread::spawn(move || {
            let mut blocked = false;
            let acquired_seq = acquire_after_changing_memory_yield(
                NativeQueue::Compute,
                true,
                || {
                    blocked = sub_gate.wait_for_changing_memory();
                },
                || {
                    let _guard = sub_order.lock().unwrap();
                    Ok::<_, ()>(sub_seq.fetch_add(1, AtomicOrdering::SeqCst))
                },
            )
            .unwrap();
            (blocked, acquired_seq)
        });

        // Deterministically wait until submitter is parked inside `wait_for_changing_memory`.
        {
            let s = gate.state.lock().unwrap();
            let _s = gate
                .changed
                .wait_while(s, |s| s.yielders_waiting == 0)
                .unwrap();
        }

        // Ordinary (non-host-gated) Compute acquires `order` immediately without yielding.
        {
            let _guard = acquire_after_changing_memory_yield(
                NativeQueue::Compute,
                false,
                || panic!("non-host-gated compute must not yield to changing_memory"),
                || {
                    Ok::<_, ()>(
                        order
                            .try_lock()
                            .expect("host-gated submitter held order while yielding"),
                    )
                },
            )
            .unwrap();
        }

        // `NativeQueue::Fill` answerer (even with `host_gated = true`) acquires `order`
        // immediately without yielding and retires Flight 0 to unblock the writer.
        let fill_seq = {
            let _guard = acquire_after_changing_memory_yield(
                NativeQueue::Fill,
                true,
                || panic!("Fill answerer must never yield to changing_memory"),
                || {
                    Ok::<_, ()>(
                        order
                            .try_lock()
                            .expect("host-gated submitter held order while yielding"),
                    )
                },
            )
            .unwrap();
            let stamp = seq.fetch_add(1, AtomicOrdering::SeqCst);
            gate.end_flight();
            stamp
        };

        let (writer_entered, writer_done) = writer.join().unwrap();
        let (submitter_blocked, submitter_acquired) = submitter.join().unwrap();
        assert!(submitter_blocked, "host-gated compute must yield while changing_memory is pending");
        assert!(
            fill_seq < writer_entered && writer_entered < writer_done && writer_done < submitter_acquired,
            "expected strict causal order fill({fill_seq}) < writer_enter({writer_entered}) < writer_done({writer_done}) < submitter({submitter_acquired})"
        );
        assert!(!gate.has_changing_memory_pending());
    }

    #[test]
    fn dispatch_layout_in_kernel_host_wait_classification() {
        let repr = seismic_lang::registry::representation("u64").expect("u64 repr");
        let make_layout = |source: DispatchTensorSource| DispatchLayout {
            tensor_params: vec![DispatchTensorParam {
                source,
                name: "p".into(),
                tensor_id: TensorId(0),
                storage_id: seismic_loop_ir::StorageId(0),
                buffer_ordinal: 0,
                aux_planes: Vec::new(),
                multi_plane: None,
                extents: Vec::new(),
                is_slab: false,
            }],
            scalar_params: Vec::new(),
            inferred_dim_params: Vec::new(),
            domains: Vec::new(),
            explicit_dim_params: Vec::new(),
            elided_dim_vals: Vec::new(),
            all_tensor_extents: Vec::new(),
            slab_rows_words: Vec::new(),
            param_words: Vec::new(),
            buffer_count: 1,
            word_count: 0,
            scratch_workspace: None,
            dedicated_scratch_buffers: Vec::new(),
            checks: seismic_loop_ir::CheckLayout::default(),
            check_sites: HashMap::new(),
            check_status_ordinal: None,
            scratch_tensor_layouts: Vec::new(),
            launches: Vec::new(),
            step_ops: Vec::new(),
            obligations: Vec::new(),
            produced_obligations: Vec::new(),
            decoded_weight_fits_f16_buffers: Vec::new(),
            specialized_extent_bounds: Vec::new(),
            manifest: None,
            region_bindings: DispatchRegionBindings::default(),
        };

        assert!(!make_layout(DispatchTensorSource::Parameter(TensorAccess::Shared, repr)).has_in_kernel_host_wait());
        assert!(!make_layout(DispatchTensorSource::Ring {
            ring: RingId(0),
            port: 0,
            repr,
            projection: RingProjection::Header,
        }).has_in_kernel_host_wait());
        assert!(make_layout(DispatchTensorSource::Ring {
            ring: RingId(0),
            port: 0,
            repr,
            projection: RingProjection::LeaseHeader,
        }).has_in_kernel_host_wait());
        assert!(make_layout(DispatchTensorSource::Ring {
            ring: RingId(0),
            port: 0,
            repr,
            projection: RingProjection::SignalPlane {
                plane: "conveyor_up".into(),
                address: Box::new((SymExpr::Const(0), SymExpr::Const(1))),
            },
        }).has_in_kernel_host_wait());

        // `InDispatchWait` launches unify into the exact same host-gated
        // predicate, while non-waiting launches keep it false.
        let mut with_in_dispatch_wait =
            make_layout(DispatchTensorSource::Parameter(TensorAccess::Shared, repr));
        with_in_dispatch_wait.launches.push(DispatchLaunch {
            independent_simt_attention: false,
            has_in_dispatch_wait: true,
            ring_actions: vec![],
            checked: false,
            grid: DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            block: [32, 1, 1],
            dynamic_smem_bytes: 0,
            indirect_command_ordinal: None,
        });
        assert!(with_in_dispatch_wait.has_in_kernel_host_wait());
        assert!(has_host_gated_step_work(true, false));
        assert!(has_host_gated_step_work(false, true));
        assert!(!has_host_gated_step_work(false, false));

        let mut without_in_dispatch_wait = with_in_dispatch_wait;
        without_in_dispatch_wait.launches[0].has_in_dispatch_wait = false;
        assert!(!without_in_dispatch_wait.has_in_kernel_host_wait());

        // `WholeStepLaunchError` must never flatten `NotSubmitted` and
        // `IssuedUnfenced` into the same recovery class.
        let pre = CudaGraphReplayError::from(
            seismic_cuda::direct::WholeStepLaunchError::NotSubmitted(
                ExecutionError::SubmissionFailed("pre-launch validation failed".into()),
            ),
        );
        assert!(matches!(pre, CudaGraphReplayError::PreIssue(_)));
        let post = CudaGraphReplayError::from(
            seismic_cuda::direct::WholeStepLaunchError::IssuedUnfenced(
                ExecutionError::SubmissionFailed("post-launch event record failed".into()),
            ),
        );
        assert!(matches!(post, CudaGraphReplayError::Unfenced(reason) if reason.contains("post-launch")));
    }
}

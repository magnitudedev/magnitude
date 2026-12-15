//! Device, tensor and submission interfaces exposed through the `seismic` crate.
//! Backend selection and raw storage stay private to the runtime.

pub use seismic_native_target::errors::{ExecutionError, RefusalReading, TargetError};
pub use seismic_native_target::{LaunchProgram, ProgramStatistic, StatisticValue};
pub use seismic_native_target::blocks::BLOCK_CAP_BYTES as DEVICE_BLOCK_CAP_BYTES;
pub use seismic_native_target::graph_cost::{
    argument_bytes as graph_argument_bytes, GraphBytes, GraphCensus, GraphCost, LaunchGraphs,
    LaunchedGraph,
};
use seismic_lang::registry::BackendName;
use std::fmt;

pub mod host;
pub mod measure;

/// The process share and worker entry points used by embedders.
pub mod threads {
    pub use seismic_threads::{
        ending, main, quota, recoverable, run, set_share, share, spawn, spawn_scoped,
        Panic, Submitter,
    };
}

/// Replay one phase of ordered (owner, bytes) requests against the executor's
/// block allocator. Only unavoidable tails count toward the admission claim.
pub fn replay_device_blocks(
    executor: &seismic_topology::Executor,
    allocations: &[(usize, u64)],
    spare_budget: Option<u64>,
) -> Result<u64, String> {
    use seismic_native_target::blocks::{
        CUDA_MINIMUM_ALIGNMENT, Packing, VULKAN_MINIMUM_ALIGNMENT, vulkan_block_cap,
    };
    if let seismic_topology::Availability::Unavailable { reason } = executor.availability() {
        return Err(reason.clone());
    }
    let limits = executor.limits().allocations();
    let (cap, alignment) = match executor.backend() {
        BackendName::Cuda => (DEVICE_BLOCK_CAP_BYTES, CUDA_MINIMUM_ALIGNMENT),
        BackendName::Vulkan => (vulkan_block_cap(limits.max_allocation), VULKAN_MINIMUM_ALIGNMENT),
        BackendName::Metal | BackendName::Cpu => return Ok(0),
    };
    let mut claims = std::collections::BTreeMap::<usize, u64>::new();
    for &(owner, bytes) in allocations {
        let total = claims.entry(owner).or_default();
        *total = total.checked_add(bytes).ok_or("device owner claim overflows")?;
    }
    let mut packing = Packing::new(cap, limits.granularity, alignment).with_owner_claims(claims);
    if let Some(spare) = spare_budget {
        packing = packing.with_spare_budget(spare);
    }
    for &(owner, bytes) in allocations {
        packing.allocate_for_owner(owner, bytes, 1).map_err(|error| error.to_string())?;
    }
    Ok(packing.stranded_bytes())
}

#[cfg(test)]
#[test]
fn replay_uses_each_executors_reported_granularity() {
    use seismic_topology::fixtures::{rtx3090, topology};
    const MIB: u64 = 1 << 20;
    for granularity in [MIB, 2 * MIB, 8 * MIB] {
        let mut reports = rtx3090();
        reports.cuda[0].allocation_granularity = granularity;
        let topology = topology(&reports);
        let cuda = topology.executors().iter().find(|e| e.backend() == BackendName::Cuda).unwrap();
        let stranded = replay_device_blocks(cuda, &[(0, MIB), (1, MIB)], None).unwrap();
        assert_eq!(stranded, 2 * (granularity - MIB));
    }
}

#[cfg(test)]
#[test]
fn replay_uses_the_vulkan_allocation_limit_before_sharing() {
    use seismic_topology::fixtures::{rtx3090, topology};
    const MIB: u64 = 1 << 20;
    // A 16 MiB cap dedicates both blocks. With 64 MiB they can share,
    // but the spare budget halves the 24 MiB claim to 12 MiB, stranding 3.
    for (cap, expected) in [(16 * MIB, 0), (64 * MIB, 3 * MIB)] {
        let mut reports = rtx3090();
        reports.vulkan[0].max_allocation = cap;
        reports.vulkan[0].least_object = Ok(8 * MIB);
        let topology = topology(&reports);
        let vulkan = topology.executors().iter().find(|e| e.backend() == BackendName::Vulkan).unwrap();
        let allocations = [(0, 9 * MIB), (0, 15 * MIB)];
        assert_eq!(replay_device_blocks(vulkan, &allocations, Some(4 * MIB)), Ok(expected));
    }
}

/// Resolve caller dimensions before any implementation is formed.
pub fn specialize_dimensions(
    entry: &str,
    mut bindings: seismic_lang::program::StagedBindings,
    dimensions: &[(&str, u64)],
) -> Result<seismic_lang::program::StagedBindings, crate::execution::CompilationError> {
    for &(name, value) in dimensions {
        let invalid = || crate::execution::CompilationError::Schedule(seismic_schedule::ScheduleError::InvalidOption {
            detail: format!("invalid or conflicting specialization {name}={value} for {}", entry),
        });
        let dim = u32::try_from(value).map_err(|_| invalid())?;
        if bindings.known_dims.insert(name.to_owned(), dim).is_some_and(|old| old != dim) {
            return Err(invalid());
        }
    }
    Ok(bindings)
}

/// A stable, immutable host mapping lent to a device. The owner is retained
/// by backend storage through every submission that reads the mapping.
#[derive(Clone)]
pub struct HostRegion {
    pointer: std::ptr::NonNull<u8>,
    len: usize,
    owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
}

unsafe impl Send for HostRegion {}
unsafe impl Sync for HostRegion {}

impl HostRegion {
    /// # Safety
    /// The pointer must name `len` readable, unchanging bytes for the whole
    /// lifetime of `owner`. The range must be page-aligned for device import.
    pub unsafe fn new(
        pointer: std::ptr::NonNull<u8>,
        len: usize,
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Self {
        Self {
            pointer,
            len,
            owner,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub(crate) fn pointer(&self) -> std::ptr::NonNull<u8> {
        self.pointer
    }
    pub(crate) fn owner(&self) -> std::sync::Arc<dyn std::any::Any + Send + Sync> {
        self.owner.clone()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallError {
    Execution(ExecutionError),
}

impl CallError {
    /// Preserve a failed prefix's issue and its independent completion.
    pub(crate) fn with_completion(self, completion: ExecutionError) -> Self {
        let Self::Execution(issue) = self;
        Self::Execution(ExecutionError::IssueAndCompletionFailed {
            issue: Box::new(issue),
            completion: Box::new(completion),
        })
    }

    /// The observation failure that prevents reuse of issued work's resources.
    pub fn unfenced_error(&self) -> Option<&ExecutionError> {
        let Self::Execution(error) = self;
        error.is_unfenced().then_some(error)
    }

    /// The memory-capacity refusal `(required, available)` carried by this call
    /// error, if any.
    pub fn capacity_refusal(&self) -> Option<(u64, u64)> {
        let Self::Execution(error) = self;
        error.capacity_refusal()
    }

    /// Whether this call failure came from a terminal logical-device loss
    /// (`ExecutionError::DeviceLost`).
    pub fn is_device_lost(&self) -> bool {
        let Self::Execution(error) = self;
        error.is_device_lost()
    }
}

impl fmt::Display for CallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self::Execution(error) = self;
        error.fmt(f)
    }
}
impl std::error::Error for CallError {}

/// Real failures of public tensor construction/view creation. These cannot
/// carry a schema parameter id and therefore are not invocation failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorError {
    SlabLayout(String),
    UnsupportedRepresentation {
        backend: BackendName,
        representation: &'static str,
    },
    HostByteLength {
        expected: u64,
        actual: u64,
    },
    HostIo(String),
    HostRegion(String),
    SliceOutOfBounds {
        extent: u64,
        start: u64,
        end: u64,
    },
    UnalignedPacketSlice {
        group: u32,
        start: u64,
        end: u64,
    },
    /// A row-layout view may select whole rows only: never its packing axis,
    /// and on an `mma16` row axis only whole 16-row tiles; a view of a planar
    /// source (rows sharing their matrix's grid) whole matrices only.
    UnalignedRowSlice {
        representation: &'static str,
        start: u64,
        end: u64,
    },
    /// A row-layout reshape must keep the packing axis (and the `mma16` row
    /// axis) whose extents define its row geometry.
    RowLayoutReshape {
        representation: &'static str,
        extents: Vec<u64>,
    },
    ReshapeStorage {
        current_bytes: u64,
        requested_bytes: u64,
    },
    /// A reshape of a view whose storage is not contiguous row-major.
    ReshapeLayout {
        extents: Vec<u64>,
        strides: Vec<u64>,
    },
    /// A view's store charges cannot be read.
    ViewCharge(ViewChargeError),
    /// A typed region of a view's bytes cannot be formed.
    Region(RegionError),
    /// A host-shared word of a view cannot be accessed.
    SharedWord(SharedWordError),
    /// A raw host read (`read_shared`) of a dense floating tensor: its values leave only through
    /// a read that gives every NaN as the registry's one NaN (`read_with`).
    FloatingSharedRead {
        representation: &'static str,
    },
    Execution(ExecutionError),
}

impl TensorError {
    /// The memory-capacity refusal `(required, available)` carried by this
    /// tensor error, if any.
    pub fn capacity_refusal(&self) -> Option<(u64, u64)> {
        match self {
            Self::Execution(error) => error.capacity_refusal(),
            _ => None,
        }
    }

    /// Whether this tensor error came from a terminal logical-device loss.
    pub fn is_device_lost(&self) -> bool {
        match self {
            Self::Execution(error) => error.is_device_lost(),
            _ => false,
        }
    }
}

/// Why a 32-bit word of a view cannot be accessed in place by the host
/// (`load_acquire`, `store_release`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedWordError {
    /// The view's storage is not one allocation the host addresses in place
    /// (device memory, a slabbed tensor, a read-only mapping).
    NotHostAddressed,
    /// The word at `offset` reaches past the view's `view_bytes`.
    Outside { offset: u64, view_bytes: u64 },
    /// The word at `offset` is not aligned to its width in host memory.
    Unaligned { offset: u64 },
}

impl fmt::Display for SharedWordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotHostAddressed => {
                f.write_str("a shared word needs a view of one host-addressed allocation")
            }
            Self::Outside { offset, view_bytes } => write!(
                f,
                "a shared word at {offset} reaches past its view's {view_bytes} bytes"
            ),
            Self::Unaligned { offset } => {
                write!(f, "a shared word at {offset} is not aligned to its width")
            }
        }
    }
}

/// Why a typed region of a view's bytes cannot be formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionError {
    /// The view is no one contiguous byte range of an allocation: it is
    /// slabbed or strided.
    NotContiguous,
    /// The region's `bytes` from `offset` reach past the view's.
    Outside {
        offset: u64,
        bytes: u64,
        view_bytes: u64,
    },
    /// The region would start at `offset` in its allocation, off its
    /// layout's `alignment`.
    Unaligned { offset: u64, alignment: u64 },
    /// The view at `offset` has no records of its own: no leading rows each
    /// in bytes of their own.
    Unrecorded { offset: u64 },
    /// A region of a dense floating tensor would view its bytes as another
    /// representation, letting a host read skip NaN canonicalization.
    FloatingReinterpret {
        from: &'static str,
        to: &'static str,
    },
}

impl fmt::Display for RegionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotContiguous => {
                f.write_str("a region needs a contiguous view of an allocation")
            }
            Self::Outside {
                offset,
                bytes,
                view_bytes,
            } => write!(
                f,
                "a region of {bytes} bytes at {offset} reaches past its view's {view_bytes}"
            ),
            Self::Unaligned { offset, alignment } => write!(
                f,
                "a region at allocation offset {offset} is off its layout's {alignment}-byte alignment"
            ),
            Self::Unrecorded { offset } => write!(
                f,
                "the view at allocation offset {offset} has no records of its own"
            ),
            Self::FloatingReinterpret { from, to } => write!(
                f,
                "a floating `{from}` view cannot be re-viewed as `{to}`; its values stay `{from}` so every host read canonicalizes its NaNs"
            ),
        }
    }
}

/// Canonicalizes every NaN in `bytes` (whole elements of `representation` when
/// it is a dense floating type) to the registry's one NaN (`layout::canonicalize_in_place`).
pub fn canonicalize_in_place(
    representation: seismic_lang::ids::RepresentationId,
    bytes: &mut [u8],
) {
    crate::layout::canonicalize_in_place(representation, bytes);
}

/// Why a view's store charges cannot be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewChargeError {
    /// The view is not contiguous, so it covers no one byte range.
    NotContiguous,
    /// The view reaches past what its allocation is charged for.
    BeyondCharge,
}

impl fmt::Display for ViewChargeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotContiguous => "store charges require a contiguous tensor view",
            Self::BeyondCharge => "tensor view exceeds its allocation charge",
        })
    }
}
impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SlabLayout(reason) => write!(f, "slab layout: {reason}"),
            Self::UnsupportedRepresentation {
                backend,
                representation,
            } => write!(
                f,
                "{backend:?} does not support tensor representation `{representation}`"
            ),
            Self::HostByteLength { expected, actual } => write!(
                f,
                "host data has {actual} bytes; tensor requires {expected}"
            ),
            Self::HostIo(reason) => write!(f, "host input: {reason}"),
            Self::HostRegion(reason) => write!(f, "host mapping: {reason}"),
            Self::SliceOutOfBounds { extent, start, end } => {
                write!(f, "slice {start}..{end} is outside leading extent {extent}")
            }
            Self::UnalignedPacketSlice { group, start, end } => write!(
                f,
                "packed slice {start}..{end} is not aligned to packet group {group}"
            ),
            Self::UnalignedRowSlice {
                representation,
                start,
                end,
            } => write!(
                f,
                "`{representation}` slice {start}..{end} does not select whole rows, row tiles or matrices"
            ),
            Self::RowLayoutReshape {
                representation,
                extents,
            } => write!(
                f,
                "reshape to {extents:?} changes the row geometry of `{representation}` storage"
            ),
            Self::ReshapeStorage {
                current_bytes,
                requested_bytes,
            } => write!(
                f,
                "reshape requires {requested_bytes} bytes but the tensor view contains {current_bytes}"
            ),
            Self::ReshapeLayout { extents, strides } => write!(
                f,
                "reshape requires contiguous storage, but the view of extents {extents:?} has strides {strides:?}"
            ),
            Self::ViewCharge(error) => write!(f, "{error}"),
            Self::Region(error) => write!(f, "{error}"),
            Self::SharedWord(error) => write!(f, "{error}"),
            Self::FloatingSharedRead { representation } => write!(
                f,
                "a raw shared read of `{representation}` values; a floating tensor is read only with its NaNs canonical"
            ),
            Self::Execution(error) => write!(f, "{error}"),
        }
    }
}
impl std::error::Error for TensorError {}
impl From<ExecutionError> for TensorError {
    fn from(value: ExecutionError) -> Self {
        Self::Execution(value)
    }
}

pub mod device {
    use crate::backends::OpenedKind;
    use crate::storage::Allocation;
    use seismic_topology::{Contract, DeviceTopology, Executor, StoreId, StoreIdentity};
    use std::sync::Arc;

    /// One opened executor: its immutable description, execution resources
    /// and the stores it charges.
    pub struct DeviceInner {
        pub(crate) selections: crate::execution::compile::OpenedSelections,
        /// Borrowed grids have one independently calibrated caller, even
        /// when the device's native CPU pool also owns SMT participants.
        pub(crate) caller: std::sync::Mutex<Option<Arc<DeviceInner>>>,
        /// Shared only by openings of a single qualification invocation.
        pub(crate) qualification: Option<Arc<crate::execution::qualification::QualificationLog>>,
        /// Process-unique monotonic identifier of this opened device, used to
        /// scope cross-queue synchronization handles (`TransferSync`).
        pub(crate) device_id: u64,
        /// The tests that opened the device, which its work is recorded for
        /// where the test runner asks (`seismic_lang::registry::TestDevice`).
        pub(crate) test: Option<seismic_lang::registry::TestDevice>,
        pub(crate) info: Executor,
        pub(crate) topology: Arc<DeviceTopology>,
        pub(crate) memory: Arc<crate::memory::DeviceStores>,
        pub(crate) memory_limits: Arc<seismic_topology::MemoryLimits>,
        pub(crate) capabilities: std::sync::OnceLock<Vec<String>>,
        pub(crate) kind: OpenedKind,
        /// The device's properties, described once by its backend when it
        /// opened.
        pub(crate) properties: seismic_lang::device::DeviceProperties,
        /// The observations and complete service calibration of this opening.
        pub(crate) calibration: crate::hardware_profile::Calibration,
        /// Forms this device's native programs.
        pub(crate) programs: crate::backends::DevicePrograms,
        pub(crate) formation_trace: crate::execution::trace::FormationSink,
        /// The active submission trace, if any (`native::trace`).
        pub(crate) trace: std::sync::Mutex<Option<Arc<crate::native::trace::TraceSink>>>,
        /// The program store this device was opened with; its program
        /// former forms through it. A device is shared with callers naming
        /// no store or the same one.
        pub(crate) artifacts: Arc<crate::artifacts::ProgramStore>,
        /// Native submission order and CUDA graph replays.
        pub(crate) native: crate::native::NativeState,
        /// Slab stores whose freed slots deferred absent-table repoints after a
        /// device error, flushed before subsequent compute submissions.
        pub(crate) pending_slab_repairs: crate::pool::PendingSlabRepairs,
        /// What the device's recorded graphs hold for their census,
        /// measured on opening where the driver takes it.
        pub(crate) graph_cost: seismic_native_target::graph_cost::GraphCost,
    }
    /// Convert a driver-reported host-tier `(available, excess)` reading (Vulkan
    /// non-device-local GTT / WDDM shared heap, or Windows WDDM CUDA
    /// `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`) into [`crate::HostTierHeadroom`].
    ///
    /// Neither Linux CUDA (`cuMemHostRegister_v2`) nor Linux Vulkan
    /// (`vkAllocateMemory` on `HOST_VISIBLE` / GTT heaps) uses POSIX `mlock(2)`,
    /// so process `RLIMIT_MEMLOCK` (commonly 8 MiB under `systemd --user` or
    /// non-root containers) never bounds host-tier headroom (#511).
    fn host_tier_headroom_from_driver(
        driver: Option<(u64, u64)>,
    ) -> Option<crate::HostTierHeadroom> {
        driver.map(|(available, excess)| crate::HostTierHeadroom { available, excess })
    }

    pub(crate) fn apply_device_local_limit(
        raw: crate::DeviceLocalHeadroom,
        limit: seismic_topology::StoreMemoryLimit,
        allocated: u64,
    ) -> crate::DeviceLocalHeadroom {
        let mut budget = raw.budget;
        let mut left = raw.left;
        if let Some(reserve) = limit.reserve_bytes {
            budget = budget.saturating_sub(reserve);
            left = left.saturating_sub(reserve);
        }
        if let Some(max_bytes) = limit.max_bytes {
            budget = budget.min(max_bytes);
            left = left.min(max_bytes.saturating_sub(allocated));
        }
        crate::DeviceLocalHeadroom { budget, left }
    }

    impl DeviceInner {
        pub fn is_qualification(&self) -> bool {
            self.qualification.as_ref().is_some_and(|log| !log.is_step_experiment())
        }

        pub fn is_step_experiment(&self) -> bool {
            self.qualification.as_ref().is_some_and(|log| log.is_step_experiment())
        }

        pub fn step_experiment_receipt(&self) -> Option<crate::execution::qualification::StepExperimentReceipt> {
            self.qualification.as_ref().filter(|log| log.is_step_experiment()).map(|log| log.step_receipt(self))
        }

        pub fn qualification_dispatch_count(&self) -> Option<u64> {
            self.qualification.as_ref().filter(|log| !log.is_step_experiment()).map(|log| log.dispatch_count())
        }

        pub fn qualification_receipt(&self) -> Option<crate::execution::qualification::QualificationReceipt> {
            self.qualification.as_ref().filter(|log| !log.is_step_experiment()).map(|log| log.receipt())
        }

        /// The device did work, a submission or an allocation: its test
        /// ran there (`seismic_lang::registry::TestDevice::ran`).
        pub(crate) fn ran_work(&self) {
            if let Some(test) = &self.test {
                test.ran();
            }
        }

        pub(crate) fn active_trace(&self) -> Option<Arc<crate::native::trace::TraceSink>> {
            self.trace
                .lock()
                .expect("trace slot lock is never poisoned")
                .clone()
        }
        pub fn info(&self) -> &Executor {
            &self.info
        }
        /// Configured RAM/VRAM limits active on the inventory this device was
        /// opened from.
        pub fn memory_limits(&self) -> &Arc<seismic_topology::MemoryLimits> {
            &self.memory_limits
        }
        /// Fresh host RAM sample read with this device's configured host limits.
        pub fn host_sample(&self) -> seismic_discovery::HostSample {
            seismic_discovery::host_sample_with_limits(&self.memory_limits.host)
        }
        /// Process-unique monotonic identifier of this opened device.
        pub fn device_id(&self) -> u64 {
            self.device_id
        }
        /// Whether this opened device exposes a distinct side queue for async
        /// transfers / fill DMA beside compute.
        pub fn has_side_queue(&self) -> bool {
            match &self.kind {
                OpenedKind::Cuda(_) => true,
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(opened) => opened.service().has_side_queue(),
                OpenedKind::Cpu(_) => false,
                #[cfg(target_os = "macos")]
                OpenedKind::Metal(_) => false,
            }
        }
        /// Whether this opened device runs fill/transfer DMA beside compute.
        pub fn fills_beside_compute(&self) -> bool {
            self.info.backend().fills_beside_compute() && self.has_side_queue()
        }
        /// Whether this opened device runs under Windows WDDM
        /// ([`seismic_topology::Executor::is_wddm`]).
        pub fn is_wddm(&self) -> bool {
            self.info.is_wddm()
        }
        /// Whether this opened logical device has observed a terminal device
        /// loss (e.g. `VK_ERROR_DEVICE_LOST` from a GPU driver timeout / TDR).
        pub fn is_lost(&self) -> bool {
            match &self.kind {
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(opened) => opened.service().is_lost(),
                OpenedKind::Cuda(_) | OpenedKind::Cpu(_) => false,
                #[cfg(target_os = "macos")]
                OpenedKind::Metal(_) => false,
            }
        }
        /// Live headroom of a discrete device's driver-capped non-device-local /
        /// shared system heap (Vulkan GTT / WDDM shared heap, Windows WDDM CUDA
        /// `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`), keeping command-submission
        /// headroom free; `None` on backends or platforms without a separate
        /// driver-bounded host-tier aperture (#511).
        pub fn host_tier_headroom(&self) -> Option<crate::HostTierHeadroom> {
            let driver = match &self.kind {
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(opened) => opened.service().host_tier_room(),
                OpenedKind::Cuda(opened) => {
                    let service = opened.service();
                    if service.memory_is_host() {
                        return None;
                    }
                    let registered = service.registered_host_bytes();
                    service
                        .luid()
                        .and_then(seismic_discovery::dxgi_non_local_video_memory)
                        .and_then(|info| {
                            seismic_cuda::wddm_non_local_room(
                                info.budget,
                                info.current_usage,
                                registered,
                            )
                        })
                }
                _ => None,
            };
            host_tier_headroom_from_driver(driver)
        }
        /// Live local VRAM budget and remaining headroom on a Windows WDDM
        /// discrete device (`DXGI_MEMORY_SEGMENT_GROUP_LOCAL` bounded by
        /// `cuMemGetInfo` on WDDM CUDA, or `VK_EXT_memory_budget` over
        /// `DEVICE_LOCAL` heaps on WDDM Vulkan); `None` on non-WDDM or unified
        /// devices.
        pub fn device_local_headroom(&self) -> Option<crate::DeviceLocalHeadroom> {
            if !self.info.is_wddm() {
                return None;
            }
            let own_memory = self
                .topology
                .physical_device(self.info.physical())
                .is_some_and(|physical| physical.memory() == seismic_topology::DeviceMemory::Own);
            if !own_memory {
                return None;
            }
            let raw = match &self.kind {
                OpenedKind::Cuda(opened) => {
                    let service = opened.service();
                    let dxgi = service.luid().and_then(seismic_discovery::dxgi_local_video_memory);
                    let cuda = service.memory_info().ok();
                    match (dxgi, cuda) {
                        (Some(d), Some(c)) => Some(crate::DeviceLocalHeadroom {
                            budget: d.budget.min(c.total_bytes),
                            left: d.headroom().min(c.free_bytes),
                        }),
                        (Some(d), None) => Some(crate::DeviceLocalHeadroom {
                            budget: d.budget,
                            left: d.headroom(),
                        }),
                        (None, Some(c)) => Some(crate::DeviceLocalHeadroom {
                            budget: self.allocated().saturating_add(c.free_bytes).min(c.total_bytes),
                            left: c.free_bytes,
                        }),
                        (None, None) => None,
                    }
                }
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(opened) => {
                    let mb = opened.service().memory_budget();
                    Some(crate::DeviceLocalHeadroom {
                        budget: mb.heap_budget_bytes,
                        left: mb.heap_budget_bytes.saturating_sub(mb.heap_usage_bytes),
                    })
                }
                _ => None,
            }?;
            let limit = self
                .memory_limits
                .for_physical(&self.topology, self.info.physical());
            Some(apply_device_local_limit(raw, limit, self.allocated()))
        }
        /// Live read-only Vulkan heap headroom (`left`, `device_local_left`,
        /// `max_block_left`) on a unified Vulkan device (`DeviceMemory::Host`)
        /// without mutating driver-memory charges, for per-block elastic bank
        /// growth guards; `None` on discrete or non-Vulkan devices.
        pub fn unified_heap_headroom(&self) -> Option<crate::memory::Grant> {
            let unified_host = self
                .topology
                .physical_device(self.info.physical())
                .is_some_and(|physical| physical.memory() == seismic_topology::DeviceMemory::Host);
            if !unified_host {
                return None;
            }
            match &self.kind {
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(opened) => {
                    let h = opened.service().heap_headroom();
                    Some(crate::memory::Grant {
                        left: h.left,
                        device_local_left: Some(h.device_local_left),
                        max_block_left: Some(h.max_block_left),
                    })
                }
                _ => None,
            }
        }
        /// The device's properties (`seismic_lang::device`).
        pub fn properties(&self) -> &seismic_lang::device::DeviceProperties {
            &self.properties
        }
        /// Empirically measured [`HardwareProfile`](crate::hardware_profile::HardwareProfile)
        /// for this opened device.
        pub fn hardware_profile(&self) -> &crate::hardware_profile::HardwareProfile {
            &self.calibration.profile
        }
        /// Eligibility and emission description for this exact context.
        pub fn device_spec(&self) -> &Arc<seismic_operand::DeviceSpec> {
            self.calibration.physics.spec()
        }
        /// Calibrated topology and services required for physical selection.
        pub fn device_physics(&self) -> &Arc<seismic_operand::DevicePhysics> {
            &self.calibration.physics
        }
        /// Whether a Vulkan device has cooperative matrices to form
        /// (`FormationTarget::matrix_hardware`, whether or not the
        /// projection GEMMs choose the path), which a matrix program is
        /// empty without; `None` on every other backend.
        pub fn forms_matrix_path(&self) -> Option<bool> {
            match &self.kind {
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(opened) => Some(opened.service().formation().matrix_hardware),
                _ => None,
            }
        }
        /// What this device's graphs cost its submissions so far: graphs
        /// recorded (a submission during which that count grew recorded one
        /// on the host, so its duration is not its launches' alone) and
        /// replays that updated a graph's parameters first.
        pub fn graph_replays(&self) -> crate::native::GraphReplays {
            self.native.graph_replays()
        }
        /// `(replayed, direct_fallback)` counts for whole-step `DirectGraph`
        /// submissions on this device.
        pub fn whole_step_graph_counts(&self) -> (u64, u64) {
            self.native.whole_step_counts()
        }
        /// Cumulative host wall time (seconds) spent recording/instantiating
        /// graphs on this device.
        pub fn graph_record_seconds(&self) -> f64 {
            self.native.graph_record_seconds()
        }
        /// What the graphs the device keeps may be made of: what every
        /// live graph slot's runs may record.
        pub fn graph_budget(&self) -> seismic_native_target::graph_cost::GraphCensus {
            self.native.graph_budget()
        }
        /// What the device's recorded graphs hold for their census.
        pub fn graph_cost(&self) -> seismic_native_target::graph_cost::GraphCost {
            self.graph_cost
        }
        /// Physical bytes charged to a ledger `Entry` for a single
        /// `Contract::DeviceOnly` allocation of `logical_bytes` on this device
        /// (accounting for CPU carved block minimums and Metal page rounding).
        pub fn backing_bytes_for_allocation(&self, logical_bytes: u64) -> u64 {
            crate::execution::layout::backing_bytes_for_device(self, logical_bytes)
        }
        /// Device bytes currently charged to the driver's retained graph pool
        /// (non-zero on CUDA after graphs are instantiated; `0` on backends
        /// whose recorded-graph memory is not pre-charged through a context
        /// pool).
        pub fn recorded_graph_bytes(&self) -> u64 {
            match &self.kind {
                OpenedKind::Cuda(opened) => opened.service().recorded_graph_bytes(),
                #[allow(unreachable_patterns)]
                _ => 0,
            }
        }
        /// The topology revision this device was opened in; its identifiers
        /// are the ones this device's charges and limits name.
        pub fn topology(&self) -> &Arc<DeviceTopology> {
            &self.topology
        }
        /// The host threads this device's own execution keeps busy while
        /// its work runs: a CPU device's worker pool's participants, the
        /// submitting thread among them; an accelerator's submitting thread
        /// alone.
        pub fn host_threads(&self) -> usize {
            match &self.kind {
                OpenedKind::Cpu(opened) => opened.executor().workers(),
                #[allow(unreachable_patterns)]
                _ => 1,
            }
        }
        /// The host memory node the device is attached to
        /// ([`seismic_topology::HostNode`]).
        pub fn host_node(&self) -> seismic_topology::HostNode {
            self.topology
                .physical_device(self.info.physical())
                .expect("an executor's device is of its revision")
                .host_node()
        }
        /// The native programs this device has formed, and the time it took.
        pub fn programs_formed(&self) -> crate::formation::FormedPrograms {
            self.programs.programs_formed()
        }
        pub fn capabilities(&self) -> &[String] {
            self.capabilities
                .get_or_init(|| self.kind.capabilities())
                .as_slice()
        }
        pub(crate) fn allocation_address(&self, allocation: &Arc<Allocation>, offset: u64) -> u64 {
            self.kind.allocation_address(allocation, offset)
        }
        /// Device, backend and program-forming toolchain identity. The
        /// backend build keys stored programs separately through
        /// [`seismic_native_target::ToolchainIdentity::stored`].
        pub fn tuning_identity(&self) -> String {
            let mut identity = format!("{};{}", self.info.name(), self.kind.tuning_identity());
            if let Some(toolchain) = self.programs.toolchain() {
                identity = format!("{identity};toolchain {}", toolchain.material);
            }
            identity
        }
        /// Lend the device `workers` for the programs it forms off the
        /// calling thread, or take them back (none). The device starts no
        /// thread of its own: without workers it forms in turn on the
        /// thread that asks.
        pub fn staff(&self, workers: Option<Arc<seismic_native_target::workers::Workers>>) {
            self.programs.staff(workers);
        }
        /// The threads currently lent to this device for program formation, if
        /// any.
        pub fn workers(&self) -> Option<Arc<seismic_native_target::workers::Workers>> {
            self.programs.workers()
        }
        /// Narrow concurrent background artifact persistence on this device's
        /// [`ProgramStore`] to at most `max_concurrent.max(1)` active workers
        /// until the returned guard drops.
        pub fn narrow_store_persistence(
            &self,
            max_concurrent: usize,
        ) -> crate::artifacts::PersistenceNarrow {
            self.artifacts.narrow_persistence(max_concurrent)
        }
        /// Drop cached program-store lookup entries held by this device's
        /// program formers once load-time formation has completed.
        pub fn release_formation_cache(&self) {
            self.programs.release_formation_cache();
        }
        /// Whether this device forms Metal tensor operations: what its
        /// executor reports ([`seismic_topology::Executor::forms_tensor_operations`]),
        /// false on every other backend.
        pub fn forms_tensor_operations(&self) -> bool {
            self.info().forms_tensor_operations()
        }
        /// Policy for submitting large multi-kernel step graphs on this device.
        pub fn graph_replay_policy(&self) -> seismic_topology::GraphReplayPolicy {
            match &self.kind {
                OpenedKind::Cuda(opened) => opened.service().graph_replay_policy(),
                _ => seismic_topology::GraphReplayPolicy::AlwaysGraphed,
            }
        }
        pub(crate) fn supports_representation(
            &self,
            representation: seismic_lang::ids::RepresentationId,
        ) -> bool {
            self.kind.supports_representation(representation)
        }
        /// Whether the process's footprint (`ProcessMemory`) holds this
        /// device's allocations. CPU allocations are ordinary process memory;
        /// Metal resources enter the task's physical-footprint ledger; a CUDA
        /// device whose memory is the host's has its driver's count of the
        /// process in the footprint. Other CUDA and Vulkan driver allocations
        /// are accounted separately from it.
        pub fn allocations_in_process_footprint(&self) -> bool {
            match &self.kind {
                OpenedKind::Cpu(_) => true,
                #[cfg(target_os = "macos")]
                OpenedKind::Metal(_) => true,
                OpenedKind::Cuda(opened) => opened.service().allocations_in_process_footprint(),
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(_) => false,
            }
        }
        /// Raw CUDA driver `CUstream` handle for this device's compute stream,
        /// or `None` on non-CUDA backends.
        pub fn cuda_compute_stream_raw(&self) -> Option<*mut std::ffi::c_void> {
            self.kind.cuda_compute_stream_raw()
        }
        /// CUDA device ordinal for this device, or `None` on non-CUDA backends.
        pub fn cuda_ordinal(&self) -> Option<u32> {
            self.kind.cuda_ordinal()
        }
        /// Whether uploads should be mirrored from
        /// pinned host memory into device-local VRAM before GPU kernels read
        /// them. Discrete CUDA GPUs map `Contract::Upload` over PCIe
        /// (`CU_MEMHOSTALLOC_DEVICEMAP`), which is uncached in GPU L1/L2;
        /// unified-memory devices (Apple Silicon Metal, CPU, integrated/NUMA
        /// CUDA such as GB10) read host memory directly through cache.
        pub fn mirrors_upload_to_device(&self) -> bool {
            match &self.kind {
                OpenedKind::Cuda(opened) => !opened.service().memory_is_host(),
                _ => false,
            }
        }
        /// Charges of this device, each store's entry the one `entry_in`
        /// names for it, called once with the identity of each store the
        /// device reaches: how the embedder's ledger mints what its holdings
        /// allocate through ([`crate::memory::Charges`]). Handed no store,
        /// it cannot name a store's own entry.
        ///
        /// # Panics
        /// Where `entry_in` names an entry of another store than it was given.
        pub fn charges(
            self: &Arc<Self>,
            entry_in: impl FnMut(&StoreIdentity) -> Arc<dyn crate::memory::Entry>,
        ) -> crate::memory::Charges {
            crate::memory::Charges::mint(self, entry_in)
        }
        /// The bytes the embedder's ledger counts the process holding in the
        /// store device storage is placed on ([`crate::memory::Store::allocated`]).
        pub fn allocated(&self) -> u64 {
            self.memory.store(Contract::DeviceOnly).allocated()
        }
        /// Bring the driver's own memory up to date before a reading: on
        /// Vulkan the memory its driver took that only asking shows
        /// (`seismic_vulkan::Device::reconcile_driver_memory`), charged to
        /// the device's own entries, and the grant read in that same query;
        /// on Metal the residency set requested resident, which a lapse
        /// while the device idled may have un-wired
        /// (`seismic_metal::MetalDevice::request_residency`), which re-wires
        /// it with no completion the OS reports: the host's wired count, read
        /// after this, may still fall short of our wired buffers. Every other backend
        /// charges its driver's memory as it is taken and reads no grant
        /// here.
        pub fn reconcile_driver_memory(&self) -> Option<crate::memory::Grant> {
            match &self.kind {
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(opened) => {
                    let h = opened.service().reconcile_driver_headroom();
                    Some(crate::memory::Grant {
                        left: h.left,
                        device_local_left: Some(h.device_local_left),
                        max_block_left: Some(h.max_block_left),
                    })
                }
                #[cfg(target_os = "macos")]
                OpenedKind::Metal(opened) => {
                    opened.service().request_residency();
                    None
                }
                _ => None,
            }
        }
        /// Ensure the device's command queue can hold at least `count`
        /// uncompleted command buffers at once. On Metal, sizes or grows the
        /// idle `MTLCommandQueue` with
        /// `newCommandQueueWithMaxCommandBufferCount:`; no-op on backends
        /// whose queues have no fixed command-buffer ceiling.
        pub fn ensure_command_buffer_capacity(&self, count: usize) -> Result<(), super::ExecutionError> {
            let _ = count;
            match &self.kind {
                #[cfg(target_os = "macos")]
                OpenedKind::Metal(opened) => opened.service().ensure_command_buffer_capacity(count),
                _ => Ok(()),
            }
        }
        /// The most [`Self::allocated`] has been since the last
        /// [`Self::restart_high_water`].
        pub fn high_water(&self) -> u64 {
            self.memory.store(Contract::DeviceOnly).high_water()
        }
        /// Start [`Self::high_water`] again from what is allocated now.
        pub fn restart_high_water(&self) {
            self.memory.store(Contract::DeviceOnly).restart_high_water()
        }
        /// What an allocation of `contract` storage can take now
        /// ([`crate::memory::Store::room`]): one needing more is refused as a
        /// capacity shortfall.
        pub fn room(&self, contract: Contract) -> u64 {
            self.memory.store(contract).room()
        }
        /// The store device storage is placed on first.
        pub fn device_store(&self) -> StoreId {
            let path = self
                .info
                .paths(Contract::DeviceOnly)
                .first()
                .expect("an opened executor places device storage");
            self.topology.access_path(*path).expect("a placement's path belongs to its topology").store()
        }
    }

    #[cfg(test)]
    mod host_tier_headroom_tests {
        use super::host_tier_headroom_from_driver;

        #[test]
        fn driver_host_tier_headroom_passes_through_without_rlimit_memlock_clamp() {
            const GIB: u64 = 1 << 30;
            // Issue #511: Linux discrete Vulkan GTT (e.g. ~30.8 GiB on a 62 GiB host)
            // and Windows WDDM non-local readings pass straight through without POSIX
            // `RLIMIT_MEMLOCK` clamping (which defaults to 8 MiB under `systemd --user`).
            assert_eq!(
                host_tier_headroom_from_driver(Some((30 * GIB, 0))),
                Some(crate::HostTierHeadroom {
                    available: 30 * GIB,
                    excess: 0,
                })
            );
            assert_eq!(
                host_tier_headroom_from_driver(Some((0, 2 * GIB))),
                Some(crate::HostTierHeadroom {
                    available: 0,
                    excess: 2 * GIB,
                })
            );
            // Linux discrete CUDA / unified devices without a separate driver aperture: unconstrained.
            assert_eq!(host_tier_headroom_from_driver(None), None);
        }
    }
}

pub mod tensor {
    mod snapshot;
    use super::{
        device::DeviceInner, HostRegion, RegionError, SharedWordError, TensorError,
        ViewChargeError,
    };
    use crate::storage::Allocation;
    use crate::memory::Charges;
    use crate::pool::{SlabHold, Slots};
    use crate::layout;
    use seismic_native_target::errors::ExecutionError;
    pub use seismic_native_target::invocation::TensorDescriptor;
    use seismic_lang::ids::RepresentationId;
    use seismic_lang::program::contract::SlabLeaseId;
    use seismic_lang::registry::{representation_info, RepresentationKind};
    use seismic_topology::Contract;
    use std::sync::{
        atomic::{fence, AtomicU32, AtomicU64, Ordering},
        Arc, Mutex, OnceLock, Weak,
    };

    mod sealed_atomic_word {
        pub trait Sealed {}
    }

    /// Certified host-shared atomic word types (`AtomicU32`, `AtomicU64`) whose
    /// layout matches their underlying integer and for which any initialized
    /// byte pattern is valid (`mvrdbs #1`).
    ///
    /// # Safety
    /// Implementors must be lock-free atomic integer wrappers with no invalid
    /// bit patterns and alignment equal to their width.
    unsafe trait SharedAtomicWord: sealed_atomic_word::Sealed {}
    impl sealed_atomic_word::Sealed for AtomicU32 {}
    impl sealed_atomic_word::Sealed for AtomicU64 {}
    unsafe impl SharedAtomicWord for AtomicU32 {}
    unsafe impl SharedAtomicWord for AtomicU64 {}

    /// A non-owning observation of one physical tensor allocation. It keeps
    /// no storage alive and reads the same charge as the device ledger.
    #[derive(Clone)]
    pub struct TensorStorageObserver {
        allocation: Weak<Allocation>,
        identity: u64,
        topology: Arc<seismic_topology::DeviceTopology>,
    }

    impl TensorStorageObserver {
        /// The bytes the allocation charges to each store, while it lives.
        pub fn store_charges(&self) -> Option<Vec<(seismic_topology::StoreId, u64)>> {
            let paths = self.path_charges()?;
            Some(
                crate::memory::store_charges(&self.topology, paths)
                    .into_iter()
                    .collect(),
            )
        }
        /// The bytes the allocation charges along each access path, while
        /// it lives.
        pub fn path_charges(&self) -> Option<Vec<(seismic_topology::AccessPathId, u64)>> {
            let allocation = self.allocation.upgrade()?;
            Some(vec![(allocation.path(), allocation.bytes())])
        }
        pub fn identity(&self) -> u64 {
            self.identity
        }

        pub fn charged_bytes(&self) -> Option<u64> {
            self.allocation.upgrade().map(|allocation| allocation.bytes())
        }
    }

    /// One charged device view of an immutable host window. Tensor views
    /// share its Metal buffer and retain it through submitted device work.
    pub struct MappedRegionInner {
        device: Arc<DeviceInner>,
        allocation: Arc<Allocation>,
    }

    impl MappedRegionInner {
        pub fn new(device: &Arc<DeviceInner>, region: HostRegion) -> Result<Self, TensorError> {
            let allocation = device.map_read_only_host_region(region, 256)?;
            Ok(Self {
                device: device.clone(),
                allocation,
            })
        }

        /// Whether a canonical-layout tensor of `representation` and
        /// `extents` over a region's bytes from `byte_offset` keeps the
        /// layout's alignment, which a kernel reading it assumes: a region
        /// starts at a host page, so its bytes from an offset are aligned as
        /// the offset is (to the page).
        pub fn keeps_alignment(
            representation: RepresentationId,
            extents: &[u64],
            byte_offset: u64,
        ) -> Result<bool, TensorError> {
            let layout = layout::canonical(representation, extents)?;
            Ok(byte_offset.is_multiple_of(layout.alignment))
        }

        /// A canonical-layout tensor of `representation` and `extents` over
        /// the region's bytes from `byte_offset`, which must keep the
        /// layout's alignment ([`Self::keeps_alignment`]).
        pub fn tensor(
            &self,
            representation: RepresentationId,
            extents: &[u64],
            byte_offset: u64,
        ) -> Result<TensorInner, TensorError> {
            if !self.device.supports_representation(representation) {
                return Err(TensorError::UnsupportedRepresentation {
                    backend: self.device.info().backend(),
                    representation: representation_info(representation).name,
                });
            }
            let layout = layout::canonical(representation, extents)?;
            let end = byte_offset
                .checked_add(layout.byte_len)
                .ok_or_else(|| TensorError::HostRegion("view offset overflows".into()))?;
            if end > self.allocation.bytes() {
                return Err(TensorError::HostRegion(
                    "tensor view exceeds mapped region".into(),
                ));
            }
            if !Self::keeps_alignment(representation, extents, byte_offset)? {
                return Err(TensorError::Region(RegionError::Unaligned {
                    offset: byte_offset,
                    alignment: layout.alignment,
                }));
            }
            Ok(TensorInner::new_view(
                self.device.clone(),
                self.allocation.clone(),
                byte_offset,
                layout.byte_len,
                representation,
                extents.to_vec(),
                layout.strides,
            ))
        }
    }

    /// How a tensor view is backed: either elements directly in its allocation
    /// (optionally holding the slab granule it lies in), or a logical slab view
    /// addressed through a region table with its own alias identity.
    enum TensorBacking {
        Plain {
            /// The slab this view lies in, held while any view of it lives: its
            /// store's slot, and its granule where it is a pool's
            /// (`crate::pool::SlabHold`).
            hold: Option<Arc<SlabHold>>,
            /// Paired host-addressed allocation when `allocation` is a
            /// device-local VRAM mirror whose authoritative writer is the host
            /// (`TensorInner::mirrored`, synced via `submit_fill_copies`).
            host_mirror: Option<Arc<Allocation>>,
        },
        Slabs {
            view: SlabView,
            alias_identity: u64,
        },
    }

    pub struct TensorInner {
        device: Arc<DeviceInner>,
        allocation: Arc<Allocation>,
        byte_offset: u64,
        byte_len: u64,
        representation: RepresentationId,
        extents: Vec<u64>,
        strides: Vec<u64>,
        backing: TensorBacking,
        /// Byte stride between leading-axis records when padded beyond
        /// canonical `record_bytes` (e.g. page-aligned staging slots for
        /// zero-bounce direct I/O); `None` for canonical contiguous tensors.
        record_stride: Option<u64>,
    }

    /// Where a view's records lie in its storage: records of a nonzero size
    /// one after another from the view's first byte. Only a view with
    /// records has one ([`TensorInner::record_placement`]).
    #[derive(Clone, Copy, Debug)]
    pub struct RecordPlacement {
        start: u64,
        record: std::num::NonZeroU64,
    }

    impl RecordPlacement {
        /// The bytes of one record.
        pub fn record(&self) -> u64 {
            self.record.get()
        }

        /// Where record `index` lies, in bytes from the view's first.
        pub fn offset(&self, index: u64) -> u64 {
            index * self.record()
        }

        /// Where record `index` lies, in bytes from the storage's first.
        fn at(&self, index: u64) -> u64 {
            self.start + self.offset(index)
        }
    }

    /// Physical backing of the slots in a slab view. The slot order handles
    /// ordinary views. External aliases can arrange the same bytes in a
    /// different order, so index by allocation and offset on first use.
    struct SlabReach {
        slab_bytes: u64,
        backed: Vec<(usize, (u64, u64, u64))>,
        physical_order: OnceLock<Box<[usize]>>,
    }

    /// The slots of `slab_bytes` each that hold bytes `[offset, offset +
    /// bytes)` of a slab view, slot `s` its bytes from `s` slabs' on.
    fn slots_holding(slab_bytes: u64, offset: u64, bytes: u64) -> std::ops::Range<usize> {
        if bytes == 0 {
            return 0..0;
        }
        (offset / slab_bytes) as usize..(offset + bytes).div_ceil(slab_bytes) as usize
    }

    impl SlabReach {
        fn new(slab_bytes: u64, backed: Vec<(usize, (u64, u64, u64))>) -> Self {
            Self { slab_bytes, backed, physical_order: OnceLock::new() }
        }

        /// Whether any of `slots` is backed.
        fn any_backed(&self, slots: std::ops::Range<usize>) -> bool {
            let start = self.backed.partition_point(|&(slot, _)| slot < slots.start);
            self.backed.get(start).is_some_and(|&(slot, _)| slot < slots.end)
        }

        /// Search only slots whose physical interval can intersect `range`.
        /// They are all the same width. Clip each candidate to the bytes of
        /// the logical view that the caller actually binds.
        fn overlaps(
            &self,
            span: &std::ops::Range<u64>,
            allocation: u64,
            range: &std::ops::Range<u64>,
        ) -> bool {
            if span.is_empty() || range.is_empty() {
                return false;
            }
            let order = self.physical_order.get_or_init(|| {
                let mut order: Vec<_> = (0..self.backed.len()).collect();
                order.sort_unstable_by_key(|&i| self.backed[i].1);
                order.into_boxed_slice()
            });
            let lower = order.partition_point(|&i| {
                let (id, start, _) = self.backed[i].1;
                (id, start + self.slab_bytes) <= (allocation, range.start)
            });
            let bytes = span.end - span.start;
            let slots = slots_holding(self.slab_bytes, span.start, bytes);
            for &i in &order[lower..] {
                let (slot, region @ (id, start, _)) = self.backed[i];
                if id != allocation || start >= range.end {
                    break;
                }
                if slots.contains(&slot) && meet(&self.region_bytes(slot, region, span.start, bytes).1, range) {
                    return true;
                }
            }
            false
        }

        /// The bytes device work reaches in backed slot `slot` for the view's
        /// bytes `[offset, offset + bytes)`, which it holds some of: the
        /// slab's bytes that hold them (`Allocation::identity`, range).
        fn region_bytes(
            &self,
            slot: usize,
            (allocation, start, _): (u64, u64, u64),
            offset: u64,
            bytes: u64,
        ) -> (u64, std::ops::Range<u64>) {
            let first = slot as u64 * self.slab_bytes;
            let from = offset.max(first) - first;
            let to = (offset + bytes).min(first + self.slab_bytes) - first;
            (allocation, start + from..start + to)
        }

        /// The bytes device work reaches in slot `slot` for the view's bytes
        /// `[offset, offset + bytes)`, which it holds some of: the slab's
        /// bytes that hold them (`Allocation::identity`, range); none for a
        /// free slot.
        fn slot_bytes(&self, slot: usize, offset: u64, bytes: u64) -> Option<(u64, std::ops::Range<u64>)> {
            let index = self.backed.binary_search_by_key(&slot, |&(s, _)| s).ok()?;
            Some(self.region_bytes(slot, self.backed[index].1, offset, bytes))
        }

        /// The bytes device work reaches for the view's bytes `[offset,
        /// offset + bytes)`: in each backed slot holding some, the slab's
        /// bytes that hold them ([`Self::region_bytes`]); free slots emit none.
        fn bytes(
            &self,
            offset: u64,
            bytes: u64,
        ) -> impl Iterator<Item = (u64, std::ops::Range<u64>)> + '_ {
            let slots = slots_holding(self.slab_bytes, offset, bytes);
            let start = self.backed.partition_point(|&(slot, _)| slot < slots.start);
            self.backed[start..]
                .iter()
                .take_while(move |&&(slot, _)| slot < slots.end)
                .map(move |&(slot, region)| self.region_bytes(slot, region, offset, bytes))
        }
    }

    /// Whether two byte ranges share a byte (an empty range shares none).
    pub(crate) fn meet(first: &std::ops::Range<u64>, second: &std::ops::Range<u64>) -> bool {
        first.start.max(second.start) < first.end.min(second.end)
    }

    /// Pairs of bound buffers where at least one is written. Their byte
    /// ranges must be disjoint, including any backing slabs reached by
    /// address ([`Reaching::meets`]).
    pub(crate) fn exclusive_pairs(
        count: usize,
        written: impl Fn(usize) -> bool,
    ) -> impl Iterator<Item = (usize, usize)> {
        (0..count)
            .flat_map(move |first| (first + 1..count).map(move |second| (first, second)))
            .filter(move |&(first, second)| written(first) || written(second))
    }

    /// A tensor as binding's no-alias check reaches it ([`Self::meets`]): a
    /// slab view's reach is read at most once, by the first of its pairs
    /// that needs it, however many pairs it is in.
    pub(crate) struct Reaching<'a> {
        tensor: &'a TensorInner,
        reach: std::cell::OnceCell<Arc<SlabReach>>,
    }

    impl<'a> Reaching<'a> {
        pub(crate) fn new(tensor: &'a TensorInner) -> Self {
            Self { tensor, reach: std::cell::OnceCell::new() }
        }

        /// What `slabs`, the tensor's slab view, reaches now.
        fn reach(&self, slabs: &SlabView) -> &SlabReach {
            self.reach.get_or_init(|| slabs.reach())
        }

        /// Whether the bytes device work reaches for the tensor's bytes
        /// `span` and `other`'s bytes `other_span` share one: what binding
        /// refuses of an exclusive pair ([`exclusive_pairs`]). For ordinary
        /// slabs the store and slot identify the bytes. External aliases
        /// additionally require comparing the physical backing, even across
        /// different stores or regions.
        pub(crate) fn meets(
            &self,
            span: std::ops::Range<u64>,
            other: &Reaching<'_>,
            other_span: std::ops::Range<u64>,
        ) -> bool {
            match (&self.tensor.backing, &other.tensor.backing) {
                (TensorBacking::Plain { .. }, TensorBacking::Plain { .. }) => {
                    let (identity, range) = self.tensor.plain_bytes(span);
                    let (other_identity, other_range) = other.tensor.plain_bytes(other_span);
                    identity == other_identity && meet(&range, &other_range)
                }
                (TensorBacking::Slabs { view, .. }, TensorBacking::Plain { hold, .. }) => {
                    self.meets_plain(view, span, other.tensor, hold.as_ref(), other_span)
                }
                (TensorBacking::Plain { hold, .. }, TensorBacking::Slabs { view, .. }) => {
                    other.meets_plain(view, other_span, self.tensor, hold.as_ref(), span)
                }
                (
                    TensorBacking::Slabs { view, .. },
                    TensorBacking::Slabs {
                        view: other_view, ..
                    },
                ) => {
                    if view.slots.has_aliased_backings() || other_view.slots.has_aliased_backings() {
                        let rhs = other.reach(other_view);
                        return self.reach(view).bytes(span.start, span.end - span.start)
                            .any(|(id, range)| rhs.overlaps(&other_span, id, &range));
                    }
                    self.meets_slabs(view, span, other_view, other_span)
                }
            }
        }

        /// [`Self::meets`] of this slab view, `slabs`, and `plain`, a plain
        /// view: in a lent slab, or in the one slab whose region `plain`
        /// views, where it is one of this view's store's
        /// ([`TensorInner::slab_hold`]).
        fn meets_plain(
            &self,
            slabs: &SlabView,
            span: std::ops::Range<u64>,
            plain: &TensorInner,
            hold: Option<&Arc<SlabHold>>,
            plain_span: std::ops::Range<u64>,
        ) -> bool {
            let (identity, range) = plain.plain_bytes(plain_span);
            if slabs.slots.has_aliased_backings() {
                return self.reach(slabs).overlaps(&span, identity, &range);
            }
            if slabs.lent_bytes(&span).is_some_and(|(lender, lent)| lender == identity && meet(&lent, &range)) {
                return true;
            }
            let Some(hold) = hold.filter(|hold| hold.store() == slabs.slots.id()) else {
                return false;
            };
            let bytes = span.end - span.start;
            hold.slot()
                .checked_sub(slabs.first)
                .filter(|slot| slots_holding(slabs.slab_bytes, span.start, bytes).contains(slot))
                .and_then(|slot| self.reach(slabs).slot_bytes(slot, span.start, bytes))
                .is_some_and(|(allocation, bound)| allocation == identity && meet(&bound, &range))
        }

        /// [`Self::meets`] of two slab views, this one's `slabs` and the
        /// other's `other_slabs`: in their lent slabs, by lender, or in
        /// slabs of one store's one region, where each view's bytes lie as
        /// the region's from its first slot's, which meet in a backed slot
        /// of the store's own (read from this view's reach: those slots lie
        /// in both).
        fn meets_slabs(
            &self,
            slabs: &SlabView,
            span: std::ops::Range<u64>,
            other_slabs: &SlabView,
            other_span: std::ops::Range<u64>,
        ) -> bool {
            if let (Some((lender, lent)), Some((other_lender, other_lent))) =
                (slabs.lent_bytes(&span), other_slabs.lent_bytes(&other_span))
            {
                if lender == other_lender && meet(&lent, &other_lent) {
                    return true;
                }
            }
            if !Arc::ptr_eq(&slabs.slots, &other_slabs.slots) || slabs.region != other_slabs.region {
                return false;
            }
            assert_eq!(slabs.slab_bytes, other_slabs.slab_bytes, "invariant violated: views of one slab region differ in its slab bytes");
            let in_region = |view: &SlabView, span: &std::ops::Range<u64>| {
                let first = view.first as u64 * view.slab_bytes;
                first + span.start..first + span.end
            };
            let (mine, theirs) = (in_region(slabs, &span), in_region(other_slabs, &other_span));
            let common = mine.start.max(theirs.start)..mine.end.min(theirs.end);
            if common.is_empty() {
                return false;
            }
            // The store's own slots of those holding the common bytes; the
            // lent ones were compared above.
            let slots = slots_holding(slabs.slab_bytes, common.start, common.end - common.start);
            let own = slots.start.max(slabs.slots.lent())..slots.end;
            !own.is_empty() && self.reach(slabs).any_backed(own.start - slabs.first..own.end - slabs.first)
        }
    }

    /// A slab view's region of its store: its slots as they are when it is
    /// read, never a snapshot, so the view stays valid as slabs are added,
    /// freed and moved.
    struct SlabView {
        slots: Arc<Slots>,
        region: usize,
        /// The store's first slot in this view, and the slots it spans.
        first: usize,
        count: usize,
        rows_per_slab: u64,
        /// One slab's rows of the region, as this view shapes them:
        /// `[rows_per_slab, ...]`.
        slab_extents: Vec<u64>,
        /// The bytes of one slab's rows of the region.
        slab_bytes: u64,
        /// What device work bound to the view reaches, with the store's
        /// slab generation it was read at ([`SlabView::reach`]): formed
        /// again only once a slab is added, freed or moved, so a dispatch
        /// takes it without allocating.
        reach: Mutex<Option<(u64, Arc<SlabReach>)>>,
    }

    impl SlabView {
        fn new(
            slots: Arc<Slots>,
            region: usize,
            first: usize,
            count: usize,
            rows_per_slab: u64,
            slab_extents: Vec<u64>,
            slab_bytes: u64,
        ) -> Self {
            Self {
                slots,
                region,
                first,
                count,
                rows_per_slab,
                slab_extents,
                slab_bytes,
                reach: Mutex::new(None),
            }
        }

        /// What device work bound to the view reaches now: its address-table
        /// entries (`[count, 2]` u32 from `first`) and each backed slab's
        /// region in `first..first + count`. The generation is read before
        /// the slabs, and the store moves it under its slab lock with every
        /// change, so a reach is never kept past a change it does not show.
        fn reach(&self) -> Arc<SlabReach> {
            let mut cached = self.reach.lock().expect("slab reach lock poisoned");
            let generation = self.slots.generation();
            match &*cached {
                Some((read, reach)) if *read == generation => reach.clone(),
                _ => {
                    let reach = Arc::new(SlabReach::new(
                        self.slab_bytes,
                        self.slots.reach(self.region, self.first, self.count, self.slab_bytes),
                    ));
                    *cached = Some((generation, reach.clone()));
                    reach
                }
            }
        }

        /// The bytes of the view's `span` that lie in its store's lent slabs,
        /// which never move nor free: one range of the allocation they are
        /// lent from (`Allocation::identity`, range), as each slot's lies a
        /// slab after the one before; none where none do.
        fn lent_bytes(&self, span: &std::ops::Range<u64>) -> Option<(u64, std::ops::Range<u64>)> {
            let (lender, start) = self.slots.lent_region(self.region)?;
            let lent = self.slots.lent().saturating_sub(self.first).min(self.count) as u64 * self.slab_bytes;
            let first = start + self.first as u64 * self.slab_bytes;
            let end = span.end.min(lent);
            (span.start < end).then(|| (lender.identity(), first + span.start..first + end))
        }

        /// The region's rows of each slot's slab in `first..first + count`
        /// now, `None` a free slot's.
        fn regions(
            &self,
            representation: RepresentationId,
        ) -> Result<Vec<Option<Arc<TensorInner>>>, TensorError> {
            self.slots.region_views(
                self.region,
                self.first,
                self.count,
                representation,
                &self.slab_extents,
            )
        }
    }

    /// Recover the owning opening when constructing a public tensor handle.
    /// Borrowing a tensor in a dispatch argument grants no access to the opening.
    pub fn opening(tensor: &TensorInner) -> &Arc<DeviceInner> {
        tensor.device()
    }

    impl TensorInner {
        /// The logical tensor of region `region` of a slab store's `slots`:
        /// `logical_rows` rows of `row_shape`, `rows_per_slab` a slab, bound
        /// through the region's address table, which device work reads as it
        /// runs. Every slab of the store shares the table's hazard domain,
        /// save its lent slabs ([`Self::bound_allocations`]).
        pub(crate) fn slabbed(
            slots: &Arc<Slots>,
            region: usize,
            representation: RepresentationId,
            rows_per_slab: u64,
            logical_rows: u64,
            row_shape: &[u64],
            alias_identity: u64,
        ) -> Result<Self, TensorError> {
            if rows_per_slab == 0 {
                return Err(TensorError::SlabLayout("empty slab tensor".into()));
            }
            let capacity = slots.capacity() as u64;
            let capacity_rows = capacity
                .checked_mul(rows_per_slab)
                .ok_or_else(|| TensorError::SlabLayout("logical slab extent overflows".into()))?;
            if logical_rows == 0
                || logical_rows > capacity_rows
                || logical_rows <= capacity_rows - rows_per_slab
            {
                return Err(TensorError::SlabLayout(
                    "logical extent does not match slab capacity".into(),
                ));
            }
            let extents = std::iter::once(logical_rows).chain(row_shape.iter().copied()).collect::<Vec<_>>();
            let layout = layout::canonical(representation, &extents)?;
            let slab_extents = std::iter::once(rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
            let slab_bytes = layout::canonical(representation, &slab_extents)?.byte_len;
            Ok(Self {
                device: slots.device().clone(),
                allocation: slots.table().clone(),
                byte_offset: slots.region_offset(region),
                byte_len: layout.byte_len,
                representation,
                extents,
                strides: layout.strides,
                backing: TensorBacking::Slabs {
                    view: SlabView::new(slots.clone(), region, 0, slots.capacity(), rows_per_slab, slab_extents, slab_bytes),
                    alias_identity,
                },
                record_stride: None,
            })
        }

        /// A canonical view of `representation` over `extents` at `offset`
        /// of `allocation`, a slab's region, holding its granule where it is
        /// a pool's.
        pub(crate) fn in_slab(
            device: &Arc<DeviceInner>,
            allocation: Arc<Allocation>,
            offset: u64,
            representation: RepresentationId,
            extents: &[u64],
            hold: Option<Arc<SlabHold>>,
        ) -> Result<Self, TensorError> {
            let layout = layout::canonical(representation, extents)?;
            Ok(Self::new_with_backing(
                device.clone(),
                allocation,
                offset,
                layout.byte_len,
                representation,
                extents.to_vec(),
                layout.strides,
                TensorBacking::Plain {
                    hold,
                    host_mirror: None,
                },
            ))
        }

        /// The allocations device work bound to this view reaches, each in
        /// its own hazard domain: its own (a slab view's table, which every
        /// pooled slab of its store shares a domain with), a slab view's lent
        /// slabs' storage, and any external aliased backings.
        pub(crate) fn bound_allocations(&self) -> impl Iterator<Item = Arc<Allocation>> + '_ {
            let (lenders, aliased) = match &self.backing {
                TensorBacking::Plain { .. } => (None, Vec::new()),
                TensorBacking::Slabs { view, .. } => (
                    Some(view.slots.lenders().cloned()),
                    view.slots.aliased_backings(),
                ),
            };
            std::iter::once(self.allocation.clone())
                .chain(lenders.into_iter().flatten())
                .chain(aliased)
        }

        /// Whether the tensor is a slab view: its binding is an address table,
        /// not its elements.
        pub(crate) fn is_slab_view(&self) -> bool {
            match &self.backing {
                TensorBacking::Plain { .. } => false,
                TensorBacking::Slabs { .. } => true,
            }
        }

        /// A slab port accepts a slab view or an empty tensor with no row
        /// to address.
        pub(crate) fn binds_slab_port(&self) -> bool {
            self.is_slab_view() || self.extents.contains(&0)
        }

        /// The slab a view of a slab's region lies in ([`SlabHold`]): its
        /// store's slot; none for any other view.
        pub(crate) fn slab_hold(&self) -> Option<&Arc<SlabHold>> {
            match &self.backing {
                TensorBacking::Plain { hold, .. } => hold.as_ref(),
                TensorBacking::Slabs { .. } => None,
            }
        }

        /// Monotonic typed slab lease identity when this view belongs to a slab
        /// (`SlabHold`) or a slabbed logical table snapshot (`Slots::table_lease`);
        /// `None` for non-slabbed plain allocations.
        pub fn slab_lease(&self) -> Option<SlabLeaseId> {
            match &self.backing {
                TensorBacking::Plain { hold, .. } => hold.as_ref().map(|h| h.lease_id()),
                TensorBacking::Slabs { view, .. } => Some(view.slots.table_lease()),
            }
        }

        /// Non-slab backing cloned for subviews (`slice_leading`, `reshape`,
        /// `carried_records`, `region_as`, `record_region`).
        fn derived_backing(&self) -> Result<TensorBacking, TensorError> {
            match &self.backing {
                TensorBacking::Plain { hold, host_mirror } => Ok(TensorBacking::Plain {
                    hold: hold.clone(),
                    host_mirror: host_mirror.clone(),
                }),
                TensorBacking::Slabs { .. } => Err(TensorError::Region(RegionError::NotContiguous)),
            }
        }

        /// Whether the view has canonical row-major contiguous strides.
        pub(crate) fn is_contiguous(&self) -> bool {
            self.record_stride.is_none()
                && layout::canonical(self.representation, &self.extents)
                    .is_ok_and(|layout| layout.strides == self.strides)
        }

        /// Read-only storage and device-local mirrors reject writes.
        /// Only a fill copy from the paired host allocation may update a
        /// mirror ([`Self::is_host_mirror_of`]).
        pub(crate) fn is_read_only(&self) -> bool {
            self.allocation.storage().read_only()
                || matches!(
                    &self.backing,
                    TensorBacking::Plain {
                        host_mirror: Some(_),
                        ..
                    }
                )
        }

        /// Whether `self` is a host-mirrored device tensor (`TensorInner::mirrored`)
        /// whose paired authoritative host allocation is `source`'s allocation
        /// (at identical `byte_offset == 0`). Used exclusively by
        /// `submit_fill_copies` to sanction host→mirror sync while keeping
        /// `self.is_read_only() == true` against every other host or device writer.
        pub(crate) fn is_host_mirror_of(&self, source: &TensorInner) -> bool {
            matches!(
                &self.backing,
                TensorBacking::Plain {
                    host_mirror: Some(host),
                    ..
                } if Arc::ptr_eq(host, &source.allocation)
                    && source.byte_offset == 0
                    && self.byte_offset == 0
            )
        }

        /// Wait for any pending slab-adoption copy (`Slots::adopt`) populating
        /// this view's slab to finish. Lock-free no-op for non-slab views and
        /// already settled slabs.
        pub fn wait_adopted(&self) -> Result<(), ExecutionError> {
            match self.slab_hold() {
                Some(hold) => hold.wait_adopted(),
                None => Ok(()),
            }
        }

        /// Whether any pending slab-adoption copy (`Slots::adopt`) populating
        /// this view's slab has settled. Lock-free and driver-free; safe inside
        /// a no-blocking-allocation scope.
        pub fn is_adopted(&self) -> bool {
            match self.slab_hold() {
                Some(hold) => hold.is_adopted(),
                None => true,
            }
        }

        /// The bytes device work bound to this plain view's bytes `span`
        /// reaches: its own (`Self::alias_identity`, range).
        fn plain_bytes(&self, span: std::ops::Range<u64>) -> (u64, std::ops::Range<u64>) {
            (self.alias_identity(), self.byte_offset + span.start..self.byte_offset + span.end)
        }

        pub fn canonical_layout(
            representation: RepresentationId,
            extents: &[u64],
        ) -> Result<(u64, u64), TensorError> {
            let layout = layout::canonical(representation, extents)?;
            Ok((layout.byte_len, layout.alignment))
        }

        /// A canonical-layout tensor of `representation` and `extents` over
        /// this view's bytes from `offset`: its allocation remains shared
        /// with this view and every sibling region, so each view carries the
        /// allocation's lifetime into a launch. This view must be one
        /// contiguous byte range of an allocation (not slabbed), and the
        /// region must lie within it, starting at a multiple of its layout's
        /// alignment in the allocation. A dense floating view is viewed only
        /// as its own representation ([`RegionError::FloatingReinterpret`]).
        pub fn region(
            &self,
            representation: RepresentationId,
            extents: &[u64],
            offset: u64,
        ) -> Result<Self, TensorError> {
            self.region_as(representation, extents, offset, false)
        }

        /// [`Self::region`] of another form's records this view's records
        /// carry whole (an expert bank's lent records, carrying its conveyor
        /// or its scratch): a dense floating view may also be viewed as a
        /// non-dense form, whose records its own lend their bytes to.
        pub fn carried_region(
            &self,
            representation: RepresentationId,
            extents: &[u64],
            offset: u64,
        ) -> Result<Self, TensorError> {
            self.region_as(representation, extents, offset, true)
        }

        /// A strided-record view of another representation carried by this
        /// contiguous allocation (e.g. a unified byte-typed staging pool
        /// carrying multiple stored quant forms at a shared `slot_bytes`
        /// stride). Zero-copy: shares the backing allocation and reuses any
        /// matching record address table.
        pub fn carried_records(
            &self,
            representation: RepresentationId,
            extents: &[u64],
            slot_bytes: u64,
        ) -> Result<Self, TensorError> {
            if !self.device.supports_representation(representation) {
                return Err(TensorError::UnsupportedRepresentation {
                    backend: self.device.info().backend(),
                    representation: representation_info(representation).name,
                });
            }
            let from = representation_info(self.representation);
            let to = representation_info(representation);
            let carries_packed = !matches!(to.kind, RepresentationKind::Dense(_));
            if matches!(from.kind, RepresentationKind::Dense(dtype) if dtype.is_float())
                && representation != self.representation
                && !carries_packed
            {
                return Err(TensorError::Region(RegionError::FloatingReinterpret {
                    from: from.name,
                    to: to.name,
                }));
            }
            let backing = self.derived_backing()?;
            if layout::canonical(self.representation, &self.extents)?.strides != self.strides {
                return Err(TensorError::Region(RegionError::NotContiguous));
            }
            let layout = layout::canonical(representation, extents)?;
            let count = *extents
                .first()
                .ok_or_else(|| TensorError::SlabLayout("carried_records requires a leading record axis".into()))?;
            let record = seismic_lang::registry::record_bytes(representation, extents)
                .ok_or(TensorError::Region(RegionError::Unrecorded { offset: self.byte_offset }))?
                .get();
            if slot_bytes < record || !slot_bytes.is_multiple_of(layout.alignment) {
                return Err(TensorError::SlabLayout(format!(
                    "carried_records slot_bytes ({slot_bytes}) must be >= record ({record}) and aligned to {}",
                    layout.alignment,
                )));
            }
            let total_bytes = count
                .checked_mul(slot_bytes)
                .ok_or_else(|| TensorError::SlabLayout("carried_records total bytes overflowed".into()))?;
            if total_bytes > self.byte_len {
                return Err(TensorError::Region(RegionError::Outside {
                    offset: 0,
                    bytes: total_bytes,
                    view_bytes: self.byte_len,
                }));
            }
            if self.byte_offset % layout.alignment != 0 {
                return Err(TensorError::Region(RegionError::Unaligned {
                    offset: self.byte_offset,
                    alignment: layout.alignment,
                }));
            }
            let mut inner = Self::new_with_backing(
                self.device.clone(),
                self.allocation.clone(),
                self.byte_offset,
                total_bytes,
                representation,
                extents.to_vec(),
                layout.strides,
                backing,
            );
            inner.record_stride = (slot_bytes != record).then_some(slot_bytes);
            Ok(inner)
        }

        fn region_as(
            &self,
            representation: RepresentationId,
            extents: &[u64],
            offset: u64,
            carried: bool,
        ) -> Result<Self, TensorError> {
            if !self.device.supports_representation(representation) {
                return Err(TensorError::UnsupportedRepresentation {
                    backend: self.device.info().backend(),
                    representation: representation_info(representation).name,
                });
            }
            let from = representation_info(self.representation);
            let to = representation_info(representation);
            let carries_packed = carried && !matches!(to.kind, RepresentationKind::Dense(_));
            if matches!(from.kind, RepresentationKind::Dense(dtype) if dtype.is_float())
                && representation != self.representation
                && !carries_packed
            {
                return Err(TensorError::Region(RegionError::FloatingReinterpret {
                    from: from.name,
                    to: to.name,
                }));
            }
            let backing = self.derived_backing()?;
            if layout::canonical(self.representation, &self.extents)?.strides != self.strides {
                return Err(TensorError::Region(RegionError::NotContiguous));
            }
            let layout = layout::canonical(representation, extents)?;
            if offset.checked_add(layout.byte_len).is_none_or(|end| end > self.byte_len) {
                return Err(TensorError::Region(RegionError::Outside {
                    offset,
                    bytes: layout.byte_len,
                    view_bytes: self.byte_len,
                }));
            }
            let start = self.byte_offset + offset;
            if start % layout.alignment != 0 {
                return Err(TensorError::Region(RegionError::Unaligned {
                    offset: start,
                    alignment: layout.alignment,
                }));
            }
            Ok(Self::new_with_backing(
                self.device.clone(),
                self.allocation.clone(),
                start,
                layout.byte_len,
                representation,
                extents.to_vec(),
                layout.strides,
                backing,
            ))
        }

        /// Records `start..end` of this view (its leading-axis rows, where
        /// [`Self::record_placement`] lays them) as a region of their own:
        /// the view a [`Self::region`] of its storage at the first of them
        /// forms.
        pub fn record_region(&self, start: u64, end: u64) -> Result<Self, TensorError> {
            let placement = self
                .record_placement()
                .ok_or(TensorError::Region(RegionError::Unrecorded { offset: self.byte_offset }))?;
            let backing = self.derived_backing()?;
            if layout::canonical(self.representation, &self.extents)?.strides != self.strides {
                return Err(TensorError::Region(RegionError::NotContiguous));
            }
            let extent = self.extents[0];
            if start >= end || end > extent {
                return Err(TensorError::SliceOutOfBounds { extent, start, end });
            }
            if end - start > 1 && self.record_stride.is_some() {
                return Err(TensorError::Region(RegionError::NotContiguous));
            }
            let extents = std::iter::once(end - start)
                .chain(self.extents[1..].iter().copied())
                .collect::<Vec<_>>();
            let layout = layout::canonical(self.representation, &extents)?;
            Ok(Self::new_with_backing(
                self.device.clone(),
                self.allocation.clone(),
                placement.at(start),
                layout.byte_len,
                self.representation,
                extents,
                layout.strides,
                backing,
            ))
        }

        pub fn device_address(&self) -> u64 {
            self.device.allocation_address(&self.allocation, self.byte_offset)
        }

        /// Where this canonical view's records (leading-axis rows) lie: one
        /// after another from its first byte. None for a view without
        /// records of their own ([`record_bytes`]).
        ///
        /// [`record_bytes`]: seismic_lang::registry::record_bytes
        pub fn record_placement(&self) -> Option<RecordPlacement> {
            let record = seismic_lang::registry::record_bytes(self.representation, &self.extents)?;
            let record = self
                .record_stride
                .and_then(std::num::NonZeroU64::new)
                .unwrap_or(record);
            Some(RecordPlacement {
                start: self.byte_offset,
                record,
            })
        }

        /// Exact canonical storage charge for a representation and logical
        /// shape, without allocating a device tensor.
        pub fn canonical_byte_len(
            representation: RepresentationId,
            extents: &[u64],
        ) -> Result<u64, TensorError> {
            Ok(layout::canonical(representation, extents)?.byte_len)
        }

        /// Whether a canonical tensor of `representation` and `extents` admits
        /// `slice_leading(start, end)`, without allocating a device tensor.
        pub fn can_leading_slice(
            representation: RepresentationId,
            extents: &[u64],
            start: u64,
            end: u64,
        ) -> bool {
            layout::can_leading_slice(representation, extents, start, end)
        }

        /// A zero-filled tensor in storage the host writes and reads in
        /// place while device work that uses it is queued or running
        /// (`Contract::Shared`).
        pub fn shared(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
        ) -> Result<Self, TensorError> {
            Self::canonical_in(charges, representation, extents, |charges, bytes, alignment| {
                charges.allocate_mapped_zeroed(Contract::Shared, bytes, alignment)
            })
        }

        /// A zero-filled host-shared tensor (`Contract::Shared`) whose
        /// leading-axis records are spaced `slot_bytes` apart (at least
        /// `record_bytes` and aligned to `slot_bytes`'s power-of-two/4096
        /// boundary) so each record slot has direct-I/O alignment headroom
        /// while keeping the logical shape `extents`.
        pub fn shared_records(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
            slot_bytes: u64,
        ) -> Result<Self, TensorError> {
            let device = charges.device();
            if !device.supports_representation(representation) {
                return Err(TensorError::UnsupportedRepresentation {
                    backend: device.info().backend(),
                    representation: representation_info(representation).name,
                });
            }
            let layout = layout::canonical(representation, extents)?;
            let count = *extents
                .first()
                .ok_or_else(|| TensorError::SlabLayout("shared_records requires a leading record axis".into()))?;
            let record = seismic_lang::registry::record_bytes(representation, extents)
                .ok_or(TensorError::Region(RegionError::Unrecorded { offset: 0 }))?
                .get();
            if slot_bytes < record || !slot_bytes.is_multiple_of(layout.alignment) {
                return Err(TensorError::SlabLayout(format!(
                    "shared_records slot_bytes ({slot_bytes}) must be >= record ({record}) and aligned to {}",
                    layout.alignment,
                )));
            }
            let total_bytes = count
                .checked_mul(slot_bytes)
                .ok_or_else(|| TensorError::SlabLayout("shared_records total bytes overflowed".into()))?;
            let alloc_align = layout
                .alignment
                .max(1u64 << slot_bytes.trailing_zeros().min(8));
            let allocation = charges.allocate_mapped_zeroed(Contract::Shared, total_bytes, alloc_align)?;
            let mut inner = Self::new_with_backing(
                device.clone(),
                allocation,
                0,
                total_bytes,
                representation,
                extents.to_vec(),
                layout.strides,
                TensorBacking::Plain {
                    hold: None,
                    host_mirror: None,
                },
            );
            inner.record_stride = (slot_bytes != record).then_some(slot_bytes);
            Ok(inner)
        }

        /// A zero-filled tensor of coherent words the host and device work
        /// load and store while either is running (`Contract::Words`).
        pub fn words(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
        ) -> Result<Self, TensorError> {
            Self::canonical_in(charges, representation, extents, |charges, bytes, alignment| {
                charges.allocate_mapped_zeroed(Contract::Words, bytes, alignment)
            })
        }

        /// A [`Self::words`] tensor whose device accesses the protocol of
        /// the work that uses it orders across device queues, not their
        /// fences (`Allocation::order_by_protocol`).
        pub fn protocol_words(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
        ) -> Result<Self, TensorError> {
            let tensor = Self::words(charges, representation, extents)?;
            tensor.allocation().order_by_protocol();
            Ok(tensor)
        }

        /// A zero-filled tensor in storage the host only writes in place
        /// while device work reads it (`Contract::Upload`: a
        /// graph run's inputs' storage, which a large BAR may hold).
        pub fn upload(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
        ) -> Result<Self, TensorError> {
            Self::canonical_in(charges, representation, extents, |charges, bytes, alignment| {
                charges.allocate_mapped_zeroed(Contract::Upload, bytes, alignment)
            })
        }

        /// Write `bytes` at `offset` bytes into this view without waiting
        /// for device work that uses its storage.
        ///
        /// # Safety
        /// The tensor was made by [`Self::shared`] (or is a view of one),
        /// and no device work in flight reads or writes these bytes.
        pub unsafe fn write_shared(&self, offset: u64, bytes: &[u8]) -> Result<(), TensorError> {
            if self.is_read_only() {
                return Err(TensorError::HostRegion("mapped tensor is read-only".into()));
            }
            offset
                .checked_add(bytes.len() as u64)
                .filter(|end| *end <= self.byte_len)
                .ok_or(TensorError::HostByteLength {
                    expected: self.byte_len,
                    actual: offset.saturating_add(bytes.len() as u64),
                })?;
            if bytes.is_empty() {
                return Ok(());
            }
            self.allocation
                .mark_host_pointer_exposed()
                .map_err(TensorError::Execution)?;
            self.allocation.bump_write_generation();
            self.allocation
                .storage()
                .write(self.byte_offset + offset, bytes)
                .map_err(TensorError::Execution)
        }

        /// Read `into.len()` bytes at `offset` bytes into this view without
        /// waiting for device work that uses its storage. A dense floating
        /// tensor is refused ([`TensorError::FloatingSharedRead`]): its values
        /// leave only through the canonicalizing read (`read_with`).
        ///
        /// # Safety
        /// The tensor was made by [`Self::shared`] (or is a view of one),
        /// and no device work in flight writes these bytes.
        pub unsafe fn read_shared(&self, offset: u64, into: &mut [u8]) -> Result<(), TensorError> {
            let info = representation_info(self.representation);
            if matches!(info.kind, RepresentationKind::Dense(dtype) if dtype.is_float()) {
                return Err(TensorError::FloatingSharedRead {
                    representation: info.name,
                });
            }
            offset
                .checked_add(into.len() as u64)
                .filter(|end| *end <= self.byte_len)
                .ok_or(TensorError::HostByteLength {
                    expected: self.byte_len,
                    actual: offset.saturating_add(into.len() as u64),
                })?;
            self.allocation
                .storage()
                .read(self.byte_offset + offset, into)
                .map_err(TensorError::Execution)
        }

        /// Internal host address of this view's first byte without exporting
        /// untracked writable pointer authority (used by borrowed/tracked
        /// atomic word operations like `load_acquire_u64` / `store_release_u64`).
        fn host_address_internal(&self) -> Option<std::ptr::NonNull<u8>> {
            if self.is_slab_view() {
                return None;
            }
            let base = self.allocation.storage().host_address()?;
            // In bounds: a backed view's bytes lie inside its allocation.
            Some(unsafe { base.add(self.byte_offset as usize) })
        }

        /// The host address of this view's first byte, where the host
        /// addresses its storage in place: a view of one host-addressed
        /// allocation (see [`Self::shared`]), not slabbed. Valid while the
        /// view lives, for staging writes and in-engine co-processor storage;
        /// floating values read out to a caller leave through `read_with` or
        /// `canonicalize_in_place` so NaN bits are never exposed.
        pub fn host_address(&self) -> Option<std::ptr::NonNull<u8>> {
            if self.is_slab_view() || self.is_read_only() {
                return None;
            }
            let base = self.allocation.storage().host_address()?;
            self.allocation.mark_host_pointer_exposed().ok()?;
            // In bounds: a backed view's bytes lie inside its allocation.
            Some(unsafe { base.add(self.byte_offset as usize) })
        }

        /// The word of certified atomic `A` (`AtomicU32` or `AtomicU64`) at
        /// `offset` bytes into this view, which the host addresses in place: a
        /// view of one host-addressed allocation (see [`Self::shared`]), the
        /// word aligned to its width and inside the view.
        ///
        /// Private by construction (`mvrdbs #1`): no caller or test can obtain
        /// an untracked `&AtomicU32` / `&AtomicU64` handle; every read/write
        /// must go through the tracked methods below.
        fn shared_word<A: SharedAtomicWord>(&self, offset: u64) -> Result<&A, TensorError> {
            let info = representation_info(self.representation);
            if matches!(info.kind, RepresentationKind::Dense(dtype) if dtype.is_float()) {
                return Err(TensorError::FloatingSharedRead {
                    representation: info.name,
                });
            }
            let width = std::mem::size_of::<A>() as u64;
            if offset.checked_add(width).is_none_or(|end| end > self.byte_len) {
                return Err(TensorError::SharedWord(SharedWordError::Outside {
                    offset,
                    view_bytes: self.byte_len,
                }));
            }
            let base = self
                .host_address_internal()
                .ok_or(TensorError::SharedWord(SharedWordError::NotHostAddressed))?;
            // In bounds: the word lies inside the view.
            let address = unsafe { base.as_ptr().add(offset as usize) };
            if address as usize % std::mem::align_of::<A>() != 0 {
                return Err(TensorError::SharedWord(SharedWordError::Unaligned { offset }));
            }
            // SAFETY: Aligned, in-bounds, and live while `self` holds the
            // allocation; `A: SharedAtomicWord` is sealed to `AtomicU32` and
            // `AtomicU64`, whose layout is its integer's and valid for any
            // initialized bit pattern.
            Ok(unsafe { &*address.cast::<A>() })
        }

        /// Simulate a concurrent device-side 64-bit store with tracked
        /// `write_generation` accounting (without exposing a raw `&AtomicU64`
        /// handle or marking the host pointer exposed).
        #[cfg(test)]
        pub(super) fn simulate_device_store_u64(&self, offset: u64, value: u64) -> Result<(), TensorError> {
            if self.is_read_only() {
                return Err(TensorError::HostRegion("mapped tensor is read-only".into()));
            }
            let word = self.shared_word::<AtomicU64>(offset)?;
            word.store(value, Ordering::Release);
            fence(Ordering::SeqCst);
            self.allocation.bump_write_generation();
            Ok(())
        }

        /// A 64-bit word's acquire load: one access, as [`Self::load_acquire`]
        /// is of a 32-bit one; the word 8-byte aligned.
        pub fn load_acquire_u64(&self, offset: u64) -> Result<u64, TensorError> {
            Ok(self.shared_word::<AtomicU64>(offset)?.load(Ordering::Acquire))
        }

        /// Publish a 64-bit word as one store, as [`Self::store_release`]
        /// publishes a 32-bit one: no reader assembles a value the host never
        /// held. The word 8-byte aligned.
        pub fn store_release_u64(&self, offset: u64, value: u64) -> Result<(), TensorError> {
            if self.is_read_only() {
                return Err(TensorError::HostRegion("mapped tensor is read-only".into()));
            }
            let word = self.shared_word::<AtomicU64>(offset)?;
            self.allocation
                .mark_host_pointer_exposed()
                .map_err(TensorError::Execution)?;
            word.store(value, Ordering::Release);
            fence(Ordering::SeqCst);
            self.allocation.bump_write_generation();
            Ok(())
        }

        /// Publish `update` of a 64-bit word as one read-modify-write, where
        /// it returns a value for what the word holds (acquire), as
        /// [`Self::store_release_u64`] publishes a store; none leaves the
        /// word as it is. Whether it published. The word 8-byte aligned.
        pub fn update_release_u64(
            &self,
            offset: u64,
            mut update: impl FnMut(u64) -> Option<u64>,
        ) -> Result<bool, TensorError> {
            if self.is_read_only() {
                return Err(TensorError::HostRegion("mapped tensor is read-only".into()));
            }
            let word = self.shared_word::<AtomicU64>(offset)?;
            let mut current = word.load(Ordering::Acquire);
            loop {
                let Some(next) = update(current) else {
                    return Ok(false);
                };
                let exposure = self
                    .allocation
                    .begin_host_pointer_exposure()
                    .map_err(TensorError::Execution)?;
                match word.compare_exchange_weak(
                    current,
                    next,
                    Ordering::Release,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        fence(Ordering::SeqCst);
                        exposure.commit();
                        self.allocation.bump_write_generation();
                        return Ok(true);
                    }
                    Err(observed) => {
                        drop(exposure);
                        current = observed;
                    }
                }
            }
        }

        /// The cross-agent publication contract of host-shared words: the
        /// device publishes a word with a system-scope release (a store after
        /// a system-scope fence); this acquire load then makes what the
        /// device wrote before it visible to the host. Polling takes no full
        /// fence per load: `store_release` ends with the sequentially
        /// consistent fence that orders a host store before its later loads.
        /// It neither waits for nor excludes submitted device work.
        pub fn load_acquire(&self, offset: u64) -> Result<u32, TensorError> {
            Ok(self.shared_word::<AtomicU32>(offset)?.load(Ordering::Acquire))
        }

        /// Publish a word to device work that may be running: every earlier
        /// host write (`write_shared` or a word store) is visible to a device
        /// load of this word under a system-scope acquire (a system-coherent
        /// load, then a system-scope fence). A sequentially consistent fence
        /// follows, so the store is ordered before every later host load.
        /// It neither waits for nor excludes submitted device work.
        pub fn store_release(&self, offset: u64, value: u32) -> Result<(), TensorError> {
            if self.is_read_only() {
                return Err(TensorError::HostRegion("mapped tensor is read-only".into()));
            }
            let word = self.shared_word::<AtomicU32>(offset)?;
            self.allocation
                .mark_host_pointer_exposed()
                .map_err(TensorError::Execution)?;
            word.store(value, Ordering::Release);
            fence(Ordering::SeqCst);
            self.allocation.bump_write_generation();
            Ok(())
        }

        /// The view's 32-bit words, as the host stores them in place: words
        /// that order nothing, which a device reading them sees in time.
        pub fn shared_words(&self) -> Result<&[AtomicU32], TensorError> {
            let info = representation_info(self.representation);
            if matches!(info.kind, RepresentationKind::Dense(dtype) if dtype.is_float()) {
                return Err(TensorError::FloatingSharedRead {
                    representation: info.name,
                });
            }
            if self.is_read_only() {
                return Err(TensorError::HostRegion("mapped tensor is read-only".into()));
            }
            let words = usize::try_from(self.byte_len / 4).expect("a host-addressed view fits the host");
            if words == 0 {
                return Ok(&[]);
            }
            self.shared_word::<AtomicU32>(0)?;
            let base = self.host_address().ok_or(TensorError::SharedWord(SharedWordError::NotHostAddressed))?;
            // Aligned (`shared_word`) and within the view, live while `self`
            // holds the allocation, and the host touches them only through
            // atomics.
            Ok(unsafe { std::slice::from_raw_parts(base.as_ptr().cast::<AtomicU32>(), words) })
        }

        pub fn zeros(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
        ) -> Result<Self, TensorError> {
            Self::canonical_in(charges, representation, extents, Charges::allocate_zeroed)
        }

        /// A zero-filled device-local mirror paired with an authoritative
        /// host-addressed `host` tensor of identical layout. GPU kernels read
        /// the fast device allocation while host-evaluated launch conditions
        /// (`HostWord::Port`) read `host` (`condition_allocation()`). GPU
        /// kernels and device transfers cannot write to the mirror; host
        /// updates are synced into device storage via `Device::submit_fill_copies`.
        pub fn mirrored(charges: &Charges, host: &TensorInner) -> Result<Self, TensorError> {
            let device = charges.device();
            if !Arc::ptr_eq(host.device(), device) {
                return Err(TensorError::HostRegion(
                    "mirrored host tensor belongs to another device".into(),
                ));
            }
            if !matches!(
                &host.backing,
                TensorBacking::Plain {
                    hold: None,
                    host_mirror: None,
                }
            ) || host.record_stride.is_some()
                || host.byte_offset != 0
            {
                return Err(TensorError::HostRegion(
                    "mirrored host tensor must be a direct, unpooled, unoffset plain tensor".into(),
                ));
            }
            if host.allocation().storage().host_address().is_none() {
                return Err(TensorError::HostRegion(
                    "mirrored host tensor is not host-addressed".into(),
                ));
            }
            let layout = layout::canonical(host.representation, &host.extents)?;
            if host.strides != layout.strides || host.byte_len != layout.byte_len {
                return Err(TensorError::HostRegion(
                    "mirrored host tensor must have canonical contiguous layout".into(),
                ));
            }
            let allocation = charges.allocate_zeroed(layout.byte_len, layout.alignment)?;
            Ok(Self::new_with_backing(
                device.clone(),
                allocation,
                0,
                layout.byte_len,
                host.representation,
                host.extents.clone(),
                layout.strides,
                TensorBacking::Plain {
                    hold: None,
                    host_mirror: Some(host.allocation.clone()),
                },
            ))
        }

        /// Allocate a canonical tensor without writing its storage. The
        /// caller must fully initialize all bytes, including representation
        /// padding, before any host read or device input use.
        pub unsafe fn uninitialized(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
        ) -> Result<Self, TensorError> {
            Self::canonical_in(charges, representation, extents, Charges::allocate)
        }

        /// A canonical tensor over the storage `allocate` makes for it
        /// through `charges`.
        fn canonical_in(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
            allocate: impl FnOnce(&Charges, u64, u64) -> Result<Arc<Allocation>, ExecutionError>,
        ) -> Result<Self, TensorError> {
            let device = charges.device();
            if !device.supports_representation(representation) {
                return Err(TensorError::UnsupportedRepresentation {
                    backend: device.info().backend(),
                    representation: representation_info(representation).name,
                });
            }
            let layout = layout::canonical(representation, extents)?;
            let allocation = allocate(charges, layout.byte_len, layout.alignment)?;
            Ok(Self::new_view(
                device.clone(),
                allocation,
                0,
                layout.byte_len,
                representation,
                extents.to_vec(),
                layout.strides,
            ))
        }
        pub fn from_host(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
            bytes: &[u8],
        ) -> Result<Self, TensorError> {
            Self::from_host_in(charges, representation, extents, bytes, None)
        }

        pub(crate) fn from_host_in(
            charges: &Charges,
            representation: RepresentationId,
            extents: &[u64],
            bytes: &[u8],
            access: Option<Arc<crate::storage::AccessGroup>>,
        ) -> Result<Self, TensorError> {
            let device = charges.device();
            if !device.supports_representation(representation) {
                return Err(TensorError::UnsupportedRepresentation {
                    backend: device.info().backend(),
                    representation: representation_info(representation).name,
                });
            }
            let layout = layout::canonical(representation, extents)?;
            let actual = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
            if actual != layout.byte_len {
                return Err(TensorError::HostByteLength {
                    expected: layout.byte_len,
                    actual,
                });
            }
            let allocation = charges.allocate_in(layout.byte_len, layout.alignment, access)?;
            allocation.storage().write(0, bytes)?;
            Ok(Self::new_view(
                device.clone(),
                allocation,
                0,
                layout.byte_len,
                representation,
                extents.to_vec(),
                layout.strides,
            ))
        }

        pub(crate) fn new_view(
            device: Arc<DeviceInner>,
            allocation: Arc<Allocation>,
            byte_offset: u64,
            byte_len: u64,
            representation: RepresentationId,
            extents: Vec<u64>,
            strides: Vec<u64>,
        ) -> Self {
            Self::new_with_backing(
                device,
                allocation,
                byte_offset,
                byte_len,
                representation,
                extents,
                strides,
                TensorBacking::Plain {
                    hold: None,
                    host_mirror: None,
                },
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn new_with_backing(
            device: Arc<DeviceInner>,
            allocation: Arc<Allocation>,
            byte_offset: u64,
            byte_len: u64,
            representation: RepresentationId,
            extents: Vec<u64>,
            strides: Vec<u64>,
            backing: TensorBacking,
        ) -> Self {
            assert_eq!(
                extents.len(),
                strides.len(),
                "TensorInner view rank differs from stride count"
            );
            let end = byte_offset
                .checked_add(byte_len)
                .expect("TensorInner view byte range overflowed");
            assert!(
                end <= allocation.bytes(),
                "TensorInner view exceeds its physical allocation"
            );
            if let TensorBacking::Plain {
                host_mirror: Some(host),
                ..
            } = &backing
            {
                assert!(
                    end <= host.bytes(),
                    "TensorInner mirrored host view exceeds its physical allocation"
                );
            }
            Self {
                device,
                allocation,
                byte_offset,
                byte_len,
                representation,
                extents,
                strides,
                backing,
                record_stride: None,
            }
        }
        pub fn read_to_host(&self) -> Result<Vec<u8>, TensorError> {
            match &self.backing {
                TensorBacking::Slabs { view: slabs, .. } => {
                    let length = usize::try_from(self.byte_len).map_err(|_| {
                        ExecutionError::AllocationFailed(
                            "slab tensor is too large for a host byte vector".into(),
                        )
                    })?;
                    let slab_bytes = usize::try_from(slabs.slab_bytes).map_err(|_| {
                        ExecutionError::AllocationFailed("slab exceeds host byte domain".into())
                    })?;
                    let mut bytes = vec![0u8; length];
                    for (index, region) in slabs.regions(self.representation)?.iter().enumerate() {
                        if let Some(region) = region {
                            let start = index * slab_bytes;
                            let keep = slab_bytes.min(length - start);
                            bytes[start..start + keep]
                                .copy_from_slice(&region.read_to_host()?[..keep]);
                        }
                    }
                    Ok(bytes)
                }
                TensorBacking::Plain { .. } => {
                    self.wait_adopted()?;
                    let access = self.allocation.acquire(false)?;
                    self.read_with(&access)
                }
            }
        }
        pub(crate) fn read_with(
            &self,
            access: &crate::storage::AllocationPermit,
        ) -> Result<Vec<u8>, TensorError> {
            let canonical = crate::layout::canonical(self.representation, &self.extents)?;
            let length = usize::try_from(canonical.byte_len).map_err(|_| {
                ExecutionError::AllocationFailed(
                    "tensor is too large for a host byte vector".to_owned(),
                )
            })?;
            let mut bytes = vec![0u8; length];
            crate::layout::transfer_ranges(
                self.representation,
                &self.extents,
                &self.strides,
                self.record_stride,
                |offset, host| {
                    let offset = self.byte_offset.checked_add(offset).ok_or_else(|| {
                        ExecutionError::AllocationFailed(
                            "tensor host transfer address overflow".to_owned(),
                        )
                    })?;
                    access.read(&self.allocation, offset, &mut bytes[host])
                },
            )?;
            // The one way a tensor's bytes leave the engine: every NaN reads out as the registry's
            // one NaN (`layout::canonicalize_in_place`).
            crate::layout::canonicalize_in_place(self.representation, &mut bytes);
            Ok(bytes)
        }
        pub fn write_from_host(&self, bytes: &[u8]) -> Result<(), TensorError> {
            match &self.backing {
                TensorBacking::Slabs { view: slabs, .. } => {
                    let actual = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
                    if actual != self.byte_len {
                        return Err(TensorError::HostByteLength {
                            expected: self.byte_len,
                            actual,
                        });
                    }
                    let regions = slabs.regions(self.representation)?;
                    if regions.iter().any(Option::is_none) {
                        return Err(TensorError::SlabLayout(
                            "host write reaches a free slab".into(),
                        ));
                    }
                    let slab_bytes = usize::try_from(slabs.slab_bytes).map_err(|_| {
                        TensorError::SlabLayout("slab exceeds host byte domain".into())
                    })?;
                    for (index, region) in regions.iter().enumerate() {
                        let start = index * slab_bytes;
                        let keep = slab_bytes.min(bytes.len() - start);
                        let region = region.as_ref().expect("checked backed slab");
                        if keep == slab_bytes {
                            region.write_from_host(&bytes[start..start + keep])?;
                        } else {
                            let rows = u64::try_from(keep)
                                .ok()
                                .and_then(|count| count.checked_div(self.byte_len / self.extents[0]))
                                .ok_or_else(|| {
                                    TensorError::SlabLayout("partial slab row count overflows".into())
                                })?;
                            region
                                .slice_leading(0, rows)?
                                .write_from_host(&bytes[start..start + keep])?;
                        }
                    }
                    Ok(())
                }
                TensorBacking::Plain { .. } => self.write_whole(bytes),
            }
        }

        /// Write a complete unslabbed view after all device uses finish.
        fn write_whole(&self, bytes: &[u8]) -> Result<(), TensorError> {
            if self.is_read_only() {
                return Err(TensorError::HostRegion("mapped tensor is read-only".into()));
            }
            let canonical = crate::layout::canonical(self.representation, &self.extents)?;
            let actual = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
            if actual != canonical.byte_len {
                return Err(TensorError::HostByteLength {
                    expected: canonical.byte_len,
                    actual,
                });
            }
            self.wait_adopted()?;
            let mut cache_write = crate::execution::dispatch::reserve_device_index_cache_host_write(
                &self.device,
                &self.allocation,
            )?;
            let permit = self.allocation.acquire(true)?;
            cache_write.arm_dirty();
            let write_res = self.write_prefix_with(&permit, bytes);
            match write_res {
                Ok(()) => {
                    cache_write.commit();
                    Ok(())
                }
                Err(err) => {
                    cache_write.invalidate_uncertain();
                    Err(err.into())
                }
            }
        }

        /// A plain view under a host write permit and a cache reservation
        /// owned by the caller. A step transfer may cover only its prefix.
        pub(crate) fn write_prefix_with(
            &self,
            permit: &crate::storage::AllocationPermit,
            bytes: &[u8],
        ) -> Result<(), ExecutionError> {
            assert!(permit.owns(&self.allocation) && !self.is_slab_view() && !self.is_read_only());
            crate::layout::transfer_ranges(
                self.representation,
                &self.extents,
                &self.strides,
                self.record_stride,
                |offset, host| {
                    if host.start >= bytes.len() {
                        return Ok(());
                    }
                    let offset = self.byte_offset.checked_add(offset).ok_or_else(|| {
                        ExecutionError::AllocationFailed(
                            "tensor host transfer address overflow".to_owned(),
                        )
                    })?;
                    self.allocation
                        .storage()
                        .write(offset, &bytes[host.start..host.end.min(bytes.len())])
                },
            )
        }

        /// Write a canonical, contiguous tensor's physical bytes in place as
        /// `fill` hands them over, chunk by chunk, each at its byte offset
        /// into the tensor, holding its host access until `fill` returns: a
        /// whole upload filled as a stream lands, never held on the host at
        /// once. A chunk outside the tensor fails `fill`'s write; covering
        /// every byte is `fill`'s to do, and on error the tensor is only
        /// partly initialized.
        pub fn write_chunks(
            &self,
            fill: impl FnOnce(&mut dyn FnMut(u64, &[u8]) -> std::io::Result<()>) -> std::io::Result<()>,
        ) -> Result<(), TensorError> {
            match &self.backing {
                TensorBacking::Slabs { .. } => {
                    return Err(TensorError::SlabLayout(
                        "a chunked upload requires one contiguous allocation".into(),
                    ));
                }
                TensorBacking::Plain { .. } => {}
            }
            if self.is_read_only() {
                return Err(TensorError::HostRegion("mapped tensor is read-only".into()));
            }
            let canonical = crate::layout::canonical(self.representation, &self.extents)?;
            if self.strides != canonical.strides || self.byte_len != canonical.byte_len {
                return Err(TensorError::HostRegion(
                    "a chunked upload requires a canonical contiguous tensor".into(),
                ));
            }
            self.wait_adopted()?;
            let mut cache_write = crate::execution::dispatch::reserve_device_index_cache_host_write(
                &self.device,
                &self.allocation,
            )?;
            let _guard = self.allocation.acquire(true)?;
            let res = {
                let mut write = |at: u64, bytes: &[u8]| -> std::io::Result<()> {
                    let end = at
                        .checked_add(bytes.len() as u64)
                        .filter(|end| *end <= self.byte_len);
                    if end.is_none() {
                        return Err(std::io::Error::other(format!(
                            "a chunk of {} bytes at {at} of a tensor of {}",
                            bytes.len(),
                            self.byte_len
                        )));
                    }
                    if bytes.is_empty() {
                        return Ok(());
                    }
                    cache_write.arm_dirty();
                    self.allocation
                        .storage()
                        .write(self.byte_offset + at, bytes)
                        .map_err(std::io::Error::other)
                };
                fill(&mut write)
            };
            match res {
                Ok(()) => {
                    cache_write.commit();
                    Ok(())
                }
                Err(error) => {
                    if cache_write.is_armed() {
                        cache_write.invalidate_uncertain();
                    }
                    Err(TensorError::HostIo(error.to_string()))
                }
            }
        }
        pub(crate) fn device(&self) -> &Arc<DeviceInner> {
            &self.device
        }
        pub fn representation(&self) -> RepresentationId {
            self.representation
        }
        pub fn extents(&self) -> &[u64] {
            &self.extents
        }
        pub fn strides(&self) -> &[u64] {
            &self.strides
        }
        pub fn byte_len(&self) -> u64 {
            self.byte_len
        }
        pub(crate) fn byte_offset(&self) -> u64 {
            self.byte_offset
        }
        pub(crate) fn allocation(&self) -> &Arc<Allocation> {
            &self.allocation
        }
        /// Discharge a physical weight predicate
        /// against this tensor view's actual weight bytes (fail-closed on slabbed
        /// or non-contiguous views, cached per allocation write generation).
        pub(crate) fn verify_weight(
            &self,
            requirement: crate::storage::WeightRequirement,
        ) -> Result<crate::storage::WeightProof, ExecutionError> {
            if self.is_slab_view() {
                return Err(ExecutionError::SubmissionFailed(
                    "weight proof cannot verify a slabbed tensor view".to_owned(),
                ));
            }
            if !self.is_contiguous() {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "{requirement:?} requires contiguous layout, got extents={:?} strides={:?}",
                    self.extents, self.strides
                )));
            }
            self.allocation.verify_weight(
                requirement, self.representation,
                &self.extents,
                self.byte_offset,
                self.byte_len,
            )
        }
        pub(crate) fn alias_identity(&self) -> u64 {
            match &self.backing {
                TensorBacking::Plain { .. } => self.allocation.identity(),
                TensorBacking::Slabs { alias_identity, .. } => *alias_identity,
            }
        }
        #[doc(hidden)]
        pub fn shares_allocation(&self, other: &Self) -> bool {
            Arc::ptr_eq(&self.allocation, &other.allocation)
        }
        #[doc(hidden)]
        pub fn storage_bytes(&self) -> u64 {
            self.allocation.bytes()
        }
        /// Bytes charged for the physical allocation, including any padding.
        pub fn charged_bytes(&self) -> u64 {
            self.storage_bytes()
        }
        /// A non-owning observation of this tensor's allocation.
        pub fn observe_storage(&self) -> TensorStorageObserver {
            TensorStorageObserver {
                allocation: Arc::downgrade(&self.allocation),
                identity: self.allocation.identity(),
                topology: self.device.topology.clone(),
            }
        }
        /// The bytes of this contiguous view charged to each store: the
        /// share of its allocation's path charges its byte range covers.
        pub fn view_store_charges(
            &self,
        ) -> Result<Vec<(seismic_topology::StoreId, u64)>, TensorError> {
            if layout::canonical(self.representation, &self.extents)?.strides != self.strides {
                return Err(TensorError::ViewCharge(ViewChargeError::NotContiguous));
            }
            if self.byte_offset.checked_add(self.byte_len).is_none_or(|end| end > self.allocation.bytes()) {
                return Err(TensorError::ViewCharge(ViewChargeError::BeyondCharge));
            }
            let held = (self.byte_len != 0).then(|| (self.allocation.path(), self.byte_len));
            Ok(crate::memory::store_charges(&self.device.topology, held)
                .into_iter()
                .collect())
        }
        #[doc(hidden)]
        pub fn reclaimable_bytes<'a>(
            tensors: impl IntoIterator<Item = &'a Arc<Self>>,
        ) -> Result<u64, TensorError> {
            use std::collections::{HashMap, HashSet};

            let mut handles = HashSet::new();
            let mut inners: HashMap<*const Self, (usize, &Arc<Self>)> = HashMap::new();
            for tensor in tensors {
                if !handles.insert(tensor as *const Arc<Self>) {
                    continue;
                }
                let entry = inners.entry(Arc::as_ptr(tensor)).or_insert((0, tensor));
                entry.0 += 1;
            }

            let mut allocations: HashMap<*const Allocation, (usize, &Arc<Allocation>)> =
                HashMap::new();
            for (selected, inner) in inners.values() {
                if *selected != Arc::strong_count(inner) {
                    continue;
                }
                let allocation = &inner.allocation;
                let entry = allocations
                    .entry(Arc::as_ptr(allocation))
                    .or_insert((0, allocation));
                entry.0 += 1;
            }
            allocations
                .values()
                .try_fold(0u64, |total, (selected, allocation)| {
                    let bytes = if *selected == Arc::strong_count(allocation) {
                        allocation.bytes()
                    } else {
                        0
                    };
                    total.checked_add(bytes).ok_or_else(|| {
                        TensorError::Execution(ExecutionError::AllocationFailed(
                            "reclaimable allocation total overflow".to_owned(),
                        ))
                    })
                })
        }
        fn slab_subview(
            &self,
            slabs: &SlabView,
            alias_identity: u64,
            first: usize,
            count: usize,
            rows: u64,
        ) -> Result<Self, TensorError> {
            let mut extents = self.extents.clone();
            extents[0] = rows;
            let layout = layout::canonical(self.representation, &extents)?;
            Ok(Self {
                device: self.device.clone(),
                allocation: self.allocation.clone(),
                byte_offset: slabs.slots.entry(slabs.region, first),
                byte_len: layout.byte_len,
                representation: self.representation,
                extents,
                strides: layout.strides,
                backing: TensorBacking::Slabs {
                    view: SlabView::new(
                        slabs.slots.clone(),
                        slabs.region,
                        first,
                        count,
                        slabs.rows_per_slab,
                        slabs.slab_extents.clone(),
                        slabs.slab_bytes,
                    ),
                    alias_identity,
                },
                record_stride: None,
            })
        }

        pub fn slice_leading(&self, start: u64, end: u64) -> Result<Self, TensorError> {
            match &self.backing {
                TensorBacking::Slabs {
                    view: slabs,
                    alias_identity,
                } => {
                    if start > end || end > self.extents[0] {
                        return Err(TensorError::SliceOutOfBounds {
                            extent: self.extents[0],
                            start,
                            end,
                        });
                    }
                    // An empty view names no slab: a zero-slot slab view anchored
                    // at its slot boundary in the region's address table.
                    if start == end {
                        let local = usize::try_from(start / slabs.rows_per_slab)
                            .unwrap_or(slabs.count)
                            .min(slabs.count);
                        return self.slab_subview(
                            slabs,
                            *alias_identity,
                            slabs.first + local,
                            0,
                            0,
                        );
                    }
                    // A span of whole slabs starting on a slab boundary (including
                    // a partial final slab at the view's end) stays a slab view
                    // over those slots' table entries, holding no granule.
                    if start % slabs.rows_per_slab == 0
                        && (end % slabs.rows_per_slab == 0 || end == self.extents[0])
                    {
                        let local = usize::try_from(start / slabs.rows_per_slab).map_err(|_| {
                            TensorError::SlabLayout("slab index exceeds host domain".into())
                        })?;
                        let count = usize::try_from((end - start).div_ceil(slabs.rows_per_slab))
                            .map_err(|_| {
                                TensorError::SlabLayout("slab count exceeds host domain".into())
                            })?;
                        return self.slab_subview(
                            slabs,
                            *alias_identity,
                            slabs.first + local,
                            count,
                            end - start,
                        );
                    }
                    self.physical_slab_slice(start, end)
                }
                TensorBacking::Plain { .. } => {
                    if let Some(stride) = self.record_stride {
                        let extent = *self
                            .extents
                            .first()
                            .ok_or_else(|| TensorError::SlabLayout("strided record tensor lacks leading axis".into()))?;
                        if start > end || end > extent {
                            return Err(TensorError::SliceOutOfBounds { extent, start, end });
                        }
                        let mut extents = self.extents.clone();
                        extents[0] = end - start;
                        let byte_offset = self
                            .byte_offset
                            .checked_add(
                                start
                                    .checked_mul(stride)
                                    .ok_or_else(|| TensorError::SlabLayout("strided slice offset overflowed".into()))?,
                            )
                            .ok_or_else(|| TensorError::SlabLayout("strided slice byte_offset overflowed".into()))?;
                        let byte_len = (end - start)
                            .checked_mul(stride)
                            .ok_or_else(|| TensorError::SlabLayout("strided slice byte_len overflowed".into()))?;
                        let mut inner = Self::new_with_backing(
                            self.device.clone(),
                            self.allocation.clone(),
                            byte_offset,
                            byte_len,
                            self.representation,
                            extents,
                            self.strides.clone(),
                            self.derived_backing()?,
                        );
                        inner.record_stride = Some(stride);
                        return Ok(inner);
                    }
                    self.view(
                        &layout::ViewOperation::LeadingSlice { start, end },
                        self.derived_backing()?,
                    )
                }
            }
        }
        /// Return a plain (non-slab) leading slice over `[start, end)` within a
        /// single backing slab, even when `[start, end)` spans an entire slab
        /// (unlike `slice_leading`, which keeps whole-slab spans as slab views).
        /// For plain tensors, identical to `slice_leading(start, end)`.
        pub fn physical_slab_slice(&self, start: u64, end: u64) -> Result<Self, TensorError> {
            match &self.backing {
                TensorBacking::Slabs { view: slabs, .. } => {
                    if start > end || end > self.extents[0] {
                        return Err(TensorError::SliceOutOfBounds {
                            extent: self.extents[0],
                            start,
                            end,
                        });
                    }
                    if start == end {
                        return Err(TensorError::SlabLayout(
                            "physical slab slice requires a non-empty row range".into(),
                        ));
                    }
                    if start / slabs.rows_per_slab != (end - 1) / slabs.rows_per_slab {
                        return Err(TensorError::SlabLayout(
                            "slice crosses a slab boundary".into(),
                        ));
                    }
                    let local = usize::try_from(start / slabs.rows_per_slab).map_err(|_| {
                        TensorError::SlabLayout("slab index exceeds host domain".into())
                    })?;
                    let region = slabs
                        .slots
                        .region_view(
                            slabs.first + local,
                            slabs.region,
                            self.representation,
                            &slabs.slab_extents,
                        )?
                        .ok_or_else(|| {
                            TensorError::SlabLayout("slice refers to a free slab".into())
                        })?;
                    let local_start = start % slabs.rows_per_slab;
                    region.slice_leading(local_start, local_start + (end - start))
                }
                TensorBacking::Plain { .. } => {
                    self.slice_leading(start, end)
                }
            }
        }

        pub fn reshape(&self, extents: &[u64]) -> Result<Self, TensorError> {
            match &self.backing {
                TensorBacking::Slabs {
                    view: slabs,
                    alias_identity,
                } => {
                    if extents.first() != self.extents.first() {
                        return Err(TensorError::SlabLayout(
                            "slab reshape must preserve its leading row axis".into(),
                        ));
                    }
                    let view = layout::apply_view(
                        self.representation,
                        layout::ViewGeometry {
                            extents: self.extents.clone(),
                            strides: self.strides.clone(),
                            byte_offset: 0,
                            byte_len: self.byte_len,
                        },
                        &layout::ViewOperation::Reshape {
                            extents: extents.to_vec(),
                        },
                    )?;
                    let slab_extents = std::iter::once(slabs.rows_per_slab)
                        .chain(extents.iter().skip(1).copied())
                        .collect::<Vec<_>>();
                    Ok(Self {
                        device: self.device.clone(),
                        allocation: self.allocation.clone(),
                        byte_offset: self.byte_offset,
                        byte_len: view.byte_len,
                        representation: self.representation,
                        extents: view.extents,
                        strides: view.strides,
                        backing: TensorBacking::Slabs {
                            view: SlabView::new(
                                slabs.slots.clone(),
                                slabs.region,
                                slabs.first,
                                slabs.count,
                                slabs.rows_per_slab,
                                slab_extents,
                                slabs.slab_bytes,
                            ),
                            alias_identity: *alias_identity,
                        },
                        record_stride: None,
                    })
                }
                TensorBacking::Plain { .. } => self.view(
                    &layout::ViewOperation::Reshape {
                        extents: extents.to_vec(),
                    },
                    self.derived_backing()?,
                ),
            }
        }
        /// This plain tensor seen through one view operation (`layout::apply_view`).
        fn view(
            &self,
            operation: &layout::ViewOperation,
            backing: TensorBacking,
        ) -> Result<Self, TensorError> {
            let view = layout::apply_view(
                self.representation,
                layout::ViewGeometry {
                    extents: self.extents.clone(),
                    strides: self.strides.clone(),
                    byte_offset: self.byte_offset,
                    byte_len: self.byte_len,
                },
                operation,
            )?;
            Ok(Self::new_with_backing(
                self.device.clone(),
                self.allocation.clone(),
                view.byte_offset,
                view.byte_len,
                self.representation,
                view.extents,
                view.strides,
                backing,
            ))
        }
        /// The view's range in its alias space. A slab view's alias space is
        /// its region's logical tensor, where slot `first` starts at
        /// `first * slab_bytes`; its `byte_offset` is where its address
        /// table's entries lie, what it binds, not where its elements do.
        pub fn descriptor(&self) -> TensorDescriptor {
            let (allocation, byte_offset) = match &self.backing {
                TensorBacking::Plain { .. } => {
                    (self.allocation.identity(), self.byte_offset)
                }
                TensorBacking::Slabs {
                    view,
                    alias_identity,
                } => (*alias_identity, view.first as u64 * view.slab_bytes),
            };
            TensorDescriptor {
                device: self.device.kind.identity(),
                representation: self.representation,
                extents: self.extents.clone(),
                strides: self.strides.clone(),
                allocation,
                byte_offset,
                byte_len: self.byte_len,
            }
        }
    }

    #[cfg(test)]
    mod chunk_tests {
        use super::TensorInner;
        use seismic_lang::registry;
        use seismic_lang::types::DType;

        #[test]
        fn slab_overlap_clips_external_aliases_to_bound_bytes() {
            // Logical slots 0 and 3 alias the same physical bytes. Slot 1
            // precedes them in storage and slot 2 has no backing.
            let view = super::SlabReach::new(
                16,
                vec![(0, (7, 32, 16)), (1, (7, 16, 16)), (3, (7, 32, 16))],
            );
            assert!(view.overlaps(&(16..32), 7, &(20..21)));
            assert!(!view.overlaps(&(32..48), 7, &(16..48)));
            assert!(!view.overlaps(&(48..52), 7, &(36..40)));
            assert!(view.overlaps(&(48..53), 7, &(36..40)));
            assert!(!view.overlaps(&(0..64), 8, &(32..48)));
            assert!(!view.overlaps(&(0..64), 7, &(48..52)));
            assert!(!view.overlaps(&(0..64), 7, &(36..36)));
        }

        /// A chunked upload lands each chunk at its offset, whatever order
        /// they come in, and refuses one past the tensor.
        #[test]
        fn a_chunked_upload_lands_each_chunk_at_its_offset() {
            let devices = crate::devices::Devices::discover(&[]).unwrap();
            let device = devices.open_backend(registry::BackendName::Cpu).unwrap();
            let count = 3 * 1024 * 1024 / 4 + 5;
            let tensor = TensorInner::from_host(&crate::memory::Charges::tally(&device), registry::dense(DType::F32), &[count], &vec![0; count as usize * 4]).unwrap();
            // Finite elements: a NaN reads out as the registry's one NaN.
            let bytes = (0..count * 4).map(|i| if i % 4 == 3 { 0x3f } else { i as u8 }).collect::<Vec<_>>();
            let half = bytes.len() / 2;
            tensor.write_chunks(|write| {
                write(half as u64, &bytes[half..])?;
                write(0, &bytes[..half])
            })
            .unwrap();
            assert_eq!(tensor.read_to_host().unwrap(), bytes);
            assert!(tensor.write_chunks(|write| write(1, &bytes)).is_err());
        }

        /// Every NaN of a dense floating tensor the host gives, of any sign and payload, reads back
        /// as the registry's one NaN: through a whole write, an in-place write and a chunked upload
        /// whose chunks end inside elements.
        #[test]
        fn host_nans_read_back_as_the_registrys_one_nan() {
            let devices = crate::devices::Devices::discover(&[]).unwrap();
            let device = devices.open_backend(registry::BackendName::Cpu).unwrap();
            let words = |dtype: DType, odd: &[u32], one: u32, finite: u32| -> (Vec<u8>, Vec<u8>) {
                let width = if dtype == DType::F32 { 4 } else { 2 };
                let (mut given, mut held) = (Vec::new(), Vec::new());
                for bits in odd.iter().copied().chain([finite]) {
                    given.extend_from_slice(&bits.to_le_bytes()[..width]);
                    held.extend_from_slice(&if bits == finite { bits } else { one }.to_le_bytes()[..width]);
                }
                (given, held)
            };
            for (dtype, odd, one, finite) in [
                (DType::F32, vec![0x7f80_0001, 0xffc0_0000, 0x7fff_ffff, 0xff80_0001, 0x7fc0_0000], 0x7fc0_0000, 0x3f80_0000),
                (DType::BF16, vec![0x7f81, 0xffc0, 0x7fff, 0xff81, 0x7fc0], 0x7fc0, 0x3f80),
                (DType::F16, vec![0x7c01, 0xfe00, 0x7fff, 0xfc01, 0x7e00], 0x7e00, 0x3c00),
            ] {
                let (given, held) = words(dtype, &odd, one, finite);
                let count = odd.len() as u64 + 1;
                let representation = registry::dense(dtype);
                let whole = TensorInner::from_host(&crate::memory::Charges::tally(&device), representation, &[count], &given).unwrap();
                assert_eq!(whole.read_to_host().unwrap(), held, "{dtype:?} from_host");
                let written = TensorInner::zeros(&crate::memory::Charges::tally(&device), representation, &[count]).unwrap();
                written.write_from_host(&given).unwrap();
                assert_eq!(written.read_to_host().unwrap(), held, "{dtype:?} write_from_host");
                for chunk in [1, 3, 5] {
                    let chunked = TensorInner::zeros(&crate::memory::Charges::tally(&device), representation, &[count]).unwrap();
                    chunked
                        .write_chunks(|write| {
                            for (index, bytes) in given.chunks(chunk).enumerate() {
                                write((index * chunk) as u64, bytes)?;
                            }
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(chunked.read_to_host().unwrap(), held, "{dtype:?} chunks of {chunk}");
                }
            }
        }

        /// A NaN a kernel leaves in a dense floating tensor, whatever its sign and payload, reads back
        /// as the registry's one NaN: the way out of the engine canonicalizes, so a kernel's own NaN
        /// bits (a sign a negation flipped, an operation's default NaN) are unobservable.
        #[test]
        fn device_nans_leave_as_the_registrys_one_nan() {
            let device = crate::devices::Devices::discover(&[])
                .unwrap()
                .open_backend(registry::BackendName::Cpu)
                .unwrap();
            for (dtype, left, one, finite) in [
                (DType::F32, vec![0xffc0_0000u32, 0x7fff_ffff, 0xff80_0001, 0x7f80_0001], 0x7fc0_0000u32, 0x3f80_0000u32),
                (DType::BF16, vec![0xffc0, 0x7fff, 0xff81, 0x7f81], 0x7fc0, 0x3f80),
                (DType::F16, vec![0xfe00, 0x7fff, 0xfc01, 0x7c01], 0x7e00, 0x3c00),
            ] {
                let width = if dtype == DType::F32 { 4 } else { 2 };
                let tensor = TensorInner::zeros(&crate::memory::Charges::tally(&device), registry::dense(dtype), &[left.len() as u64 + 1]).unwrap();
                let raw = left.iter().chain([&finite]).flat_map(|bits| bits.to_le_bytes()[..width].to_vec()).collect::<Vec<_>>();
                tensor.allocation.storage().write(0, &raw).unwrap();
                let held = left.iter().map(|_| one).chain([finite]).flat_map(|bits| bits.to_le_bytes()[..width].to_vec()).collect::<Vec<_>>();
                assert_eq!(tensor.read_to_host().unwrap(), held, "{dtype:?}");
            }
        }

        #[test]
        fn contiguous_record_views_use_direct_offsets_and_share_one_charge() {
            let device = crate::devices::Devices::discover(&[])
                .unwrap()
                .open_backend(registry::BackendName::Cpu)
                .unwrap();
            let tensor = TensorInner::zeros(
                &crate::memory::Charges::tally(&device), registry::dense(DType::U32), &[4, 8],
            ).unwrap();
            let first = tensor.record_region(1, 3).unwrap();
            let later = tensor.record_region(2, 4).unwrap();
            assert!(first.shares_allocation(&later));
            assert_eq!((first.byte_offset(), later.byte_offset()), (32, 64));
            let pair = first.reshape(&[1, 2, 8]).unwrap();
            assert_eq!(pair.record_placement().unwrap().record(), 64);
            assert_eq!(pair.byte_offset(), 32);
            assert_eq!(tensor.charged_bytes(), 128);
        }

        #[test]
        fn padded_records_copy_payloads_without_treating_padding_as_data() {
            let device = crate::devices::Devices::discover(&[])
                .unwrap()
                .open_backend(registry::BackendName::Cpu)
                .unwrap();
            let tensor = TensorInner::shared_records(
                &crate::memory::Charges::tally(&device), registry::dense(DType::U32), &[3, 2], 16,
            ).unwrap();
            let bytes: Vec<u8> = (0..24).collect();
            tensor.write_from_host(&bytes).unwrap();
            assert_eq!(tensor.read_to_host().unwrap(), bytes);
            let second = tensor.record_region(1, 2).unwrap();
            assert_eq!(second.byte_offset(), 16);
            assert_eq!(second.read_to_host().unwrap(), bytes[8..16]);
            assert!(matches!(
                tensor.record_region(0, 2),
                Err(super::TensorError::Region(super::RegionError::NotContiguous))
            ));
        }

        #[test]
        fn a_view_reports_only_its_owned_byte_interval() {
            let device = crate::devices::Devices::discover(&[])
                .unwrap()
                .open_backend(registry::BackendName::Cpu)
                .unwrap();
            let tensor = TensorInner::zeros(&crate::memory::Charges::tally(&device), registry::dense(DType::U32), &[4, 8]).unwrap();
            let view = tensor.slice_leading(1, 3).unwrap();
            assert_eq!(
                view.view_store_charges().unwrap(),
                vec![(device.topology().host_ram().id(), 64)]
            );
            assert_eq!(view.observe_storage().charged_bytes(), Some(128));
        }

        #[test]
        fn a_view_past_its_storage_reaches_past_the_charge() {
            let device = crate::devices::Devices::discover(&[])
                .unwrap()
                .open_backend(registry::BackendName::Cpu)
                .unwrap();
            let tensor = TensorInner::zeros(&crate::memory::Charges::tally(&device), registry::dense(DType::U32), &[4, 8]).unwrap();
            assert_eq!(tensor.charged_bytes(), 128);
            let mut past = tensor.slice_leading(3, 4).unwrap();
            past.byte_offset += 8;
            assert!(matches!(
                past.view_store_charges(),
                Err(crate::api::TensorError::ViewCharge(
                    crate::api::ViewChargeError::BeyondCharge
                ))
            ));
        }

        /// A dense floating tensor refuses raw shared reads, word accesses and
        /// re-interpretation as another representation, while admitting
        /// same-representation regions and, as carried regions, records
        /// lent to a non-dense weight form.
        #[test]
        fn floating_views_refuse_shared_word_and_reinterpreted_region_bypasses() {
            use crate::api::{RegionError, TensorError};
            let device = crate::devices::Devices::discover(&[])
                .unwrap()
                .open_backend(registry::BackendName::Cpu)
                .unwrap();
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let repr = registry::dense(dtype);
                let shared = TensorInner::shared(&crate::memory::Charges::tally(&device), repr, &[8]).unwrap();
                let mut scratch = [0u8; 4];
                assert!(matches!(
                    unsafe { shared.read_shared(0, &mut scratch) },
                    Err(TensorError::FloatingSharedRead { .. })
                ));
                assert!(matches!(
                    shared.load_acquire(0),
                    Err(TensorError::FloatingSharedRead { .. })
                ));
                assert!(matches!(
                    shared.load_acquire_u64(0),
                    Err(TensorError::FloatingSharedRead { .. })
                ));
                assert!(matches!(
                    shared.store_release(0, 1),
                    Err(TensorError::FloatingSharedRead { .. })
                ));
                assert!(matches!(
                    shared.shared_words(),
                    Err(TensorError::FloatingSharedRead { .. })
                ));
                let empty = TensorInner::shared(&crate::memory::Charges::tally(&device), repr, &[0]).unwrap();
                assert!(matches!(
                    empty.shared_words(),
                    Err(TensorError::FloatingSharedRead { .. })
                ));
            }

            let f32_repr = registry::dense(DType::F32);
            let bf16_repr = registry::dense(DType::BF16);
            let i32_repr = registry::dense(DType::I32);
            let bool_repr = registry::dense(DType::Bool);
            let q8_repr = registry::representation("q8g32").unwrap();
            let float_view = TensorInner::shared(&crate::memory::Charges::tally(&device), f32_repr, &[64]).unwrap();
            assert!(float_view.region(f32_repr, &[16], 0).is_ok());
            for bad in [i32_repr, bool_repr, bf16_repr, q8_repr] {
                assert!(
                    matches!(
                        float_view.region(bad, &[32], 0),
                        Err(TensorError::Region(RegionError::FloatingReinterpret { .. }))
                    ),
                    "expected FloatingReinterpret for {}",
                    registry::representation_info(bad).name
                );
            }

            let carrier = TensorInner::zeros(&crate::memory::Charges::tally(&device), bf16_repr, &[4, 2048]).unwrap();
            assert!(matches!(
                carrier.region(q8_repr, &[1, 64], 0),
                Err(TensorError::Region(RegionError::FloatingReinterpret { .. }))
            ));
            assert!(carrier.carried_region(q8_repr, &[1, 64], 0).is_ok());
            assert!(matches!(
                carrier.carried_region(i32_repr, &[32], 0),
                Err(TensorError::Region(RegionError::FloatingReinterpret { .. }))
            ));
        }

        #[test]
        fn apply_device_local_limit_clamps_budget_and_left() {
            const GIB: u64 = 1 << 30;
            let raw = crate::DeviceLocalHeadroom {
                budget: 24 * GIB,
                left: 18 * GIB,
            };
            // Default limit is a no-op.
            assert_eq!(
                crate::api::device::apply_device_local_limit(
                    raw,
                    seismic_topology::StoreMemoryLimit::default(),
                    6 * GIB,
                ),
                raw
            );
            // Reserve reduces both budget and left; max_bytes caps budget and remaining headroom
            // relative to currently allocated bytes.
            let limited = crate::api::device::apply_device_local_limit(
                raw,
                seismic_topology::StoreMemoryLimit {
                    max_bytes: Some(12 * GIB),
                    reserve_bytes: Some(2 * GIB),
                },
                8 * GIB,
            );
            assert_eq!(limited.budget, 12 * GIB);
            assert_eq!(limited.left, 4 * GIB);
            // Allocated beyond max_bytes saturates left to 0.
            let over = crate::api::device::apply_device_local_limit(
                raw,
                seismic_topology::StoreMemoryLimit {
                    max_bytes: Some(10 * GIB),
                    reserve_bytes: None,
                },
                12 * GIB,
            );
            assert_eq!(over.budget, 10 * GIB);
            assert_eq!(over.left, 0);
        }
    }
}

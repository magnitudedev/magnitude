//! The graph: physical devices, executors and stores, the
//! access and transfer paths between them, and each executor's placements.
//!
//! A [`DeviceTopology`] is one immutable revision. Its identifiers carry that
//! revision, are issued when the revision is built and are never renumbered:
//! a lookup with an identifier of another revision finds nothing. Only the
//! [`Builder`] constructs a topology, and it states the invariants by its
//! shape: every path is created between nodes it issued, and an executor's
//! placements name only the access paths created for that executor.

use crate::kind::{Kind, KindMemory, KindReport, NativeKind};
use crate::placement::Contract;
use crate::processors::{HostNode, Processors};
use crate::selector::ExecutorSelector;
use crate::system::SystemIdentity;
use seismic_lang::registry::BackendName;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// One topology revision. Revisions are unique within the process, so an
/// identifier of one topology never resolves in another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Revision(u64);

impl Revision {
    /// A revision no topology of this process has had.
    pub fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

macro_rules! identifier {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name {
            revision: Revision,
            index: u32,
        }

        impl $name {
            /// The revision that issued this identifier.
            pub fn revision(self) -> Revision {
                self.revision
            }
        }
    };
}

identifier!(
    /// A physical device of one revision.
    PhysicalDeviceId
);
identifier!(
    /// An executor of one revision.
    ExecutorId
);
identifier!(
    /// A store of one revision.
    StoreId
);
identifier!(
    /// An access path of one revision.
    AccessPathId
);
identifier!(
    /// A transfer path of one revision.
    TransferPathId
);
identifier!(
    /// A storage kind of one revision.
    KindId
);

fn index(position: usize) -> u32 {
    u32::try_from(position).expect("a topology holds fewer than 2^32 nodes of a kind")
}

/// Evaluate ordered sources in priority order, returning the first `Some`
/// paired with its source tag, or `default()` tagged with `fallback`.
pub fn resolve<S: Copy, T>(
    sources: &[(S, &dyn Fn() -> Option<T>)],
    fallback: S,
    default: impl FnOnce() -> T,
) -> (T, S) {
    for &(source, reader) in sources {
        if let Some(value) = reader() {
            return (value, source);
        }
    }
    (default(), fallback)
}

/// A value an API reports, with the API that reported it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Reported<T> {
    /// The value, as the API reports it.
    pub value: T,
    /// The API, and the figure of it, that reported the value.
    pub by: ReportedBy,
}

impl<T> Reported<T> {
    /// `value`, as `by` reports it.
    pub fn new(value: T, by: ReportedBy) -> Self {
        Self { value, by }
    }
}

/// The interface, and the figure of it, a reported value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum ReportedBy {
    /// Linux `/proc/meminfo` `MemTotal`: RAM the OS can use.
    LinuxMemTotal,
    /// Linux `sysinfo(2)` `totalram`: fallback when `/proc/meminfo` is unanswered.
    LinuxSysinfo,
    /// macOS `sysctl hw.memsize`: installed RAM.
    MacOsMemsize,
    /// Windows `GlobalMemoryStatusEx` `ullTotalPhys`: RAM the OS can use.
    WindowsTotalPhys,
    /// The CPU backend's largest allocation, the host's address-size limit.
    CpuAddressSpace,
    /// `MTLDevice.maxBufferLength`.
    MetalMaxBufferLength,
    /// `MTLDevice.recommendedMaxWorkingSetSize`.
    MetalRecommendedWorkingSet,
    /// `recommendedMaxWorkingSetSize` less `currentAllocatedSize`.
    MetalWorkingSetUnallocated,
    /// `cuDeviceTotalMem`: memory of the exposed device or partition.
    CudaTotalMemory,
    /// NVML physical bytes less driver reserve and the measured first context.
    CudaUsableMemory,
    /// NVML total less driver reserve, before context costs.
    CudaNvmlPhysical,
    /// cuMemGetInfo total, before any process-level adjustment.
    CudaDriverTotal,
    /// `cuMemGetInfo` free memory of an opened discrete device.
    CudaFree,
    /// The size of one Vulkan memory heap.
    VulkanHeap,
    /// `VK_EXT_memory_budget`: the heaps' budgets less their usage, attributed
    /// along the executor's placement.
    VulkanHeapBudget,
    /// The sizes of a Vulkan device's memory heaps together.
    VulkanHeaps,
    /// The sizes of a Vulkan device's heaps together, less the dedicated
    /// memory the OS reports for its adapter.
    VulkanHeapsBeyondDedicated,
    /// `min(maxMemoryAllocationSize, maxBufferSize)`.
    VulkanMaxAllocation,
    /// CUDA's device total less the dedicated memory the OS reports for
    /// its adapter.
    CudaTotalBeyondDedicated,
    /// DXGI `DXGI_ADAPTER_DESC1::DedicatedVideoMemory` and
    /// `DedicatedSystemMemory` together: the memory the OS does not manage
    /// that it reports as the adapter's.
    DxgiDedicatedMemory,
    /// DXGI `DXGI_ADAPTER_DESC1::SharedSystemMemory`: WDDM's static ceiling
    /// on non-local (shared GPU / system) host memory mappable by the adapter
    /// (typically 50% of system RAM).
    DxgiSharedSystemMemory,
    /// Linux DRM sysfs `mem_info_vram_total` (e.g. AMD `amdgpu` BIOS UMA
    /// carve-out excluded from `/proc/meminfo` `MemTotal`).
    LinuxDrmVramTotal,
    /// DXGI `IDXGIAdapter3::QueryVideoMemoryInfo(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)`:
    /// WDDM's per-process local video memory budget (and remaining headroom
    /// `Budget - CurrentUsage`) on Windows.
    DxgiLocalBudget,
    /// DXGI `IDXGIAdapter3::QueryVideoMemoryInfo(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)`:
    /// WDDM's per-process non-local (shared GPU / system) video memory budget
    /// headroom (`Budget - CurrentUsage`) on Windows.
    DxgiNonLocalBudget,
    /// The filesystem's size (`statvfs` blocks, `GetDiskFreeSpaceExW`
    /// total).
    FilesystemSize,
    /// The filesystem's space available to this process (`statvfs`
    /// available blocks, `GetDiskFreeSpaceExW` free to the caller).
    FilesystemAvailable,
}

/// A device's reported cache size and whether it is the full last-level cache
/// before main memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct CacheSize {
    pub bytes: u64,
    /// True when `bytes` is the full last-level cache before main memory
    /// (Linux sysfs, Windows `RelationCache`, CUDA L2 before device-local
    /// memory). False when a larger system cache may sit behind it (macOS
    /// L2, CUDA on host RAM) or when no API reported one.
    pub is_last_level: bool,
}

impl CacheSize {
    /// Documented value when no API reports a cache size for the device.
    pub const UNREPORTED: Self = Self {
        bytes: 0,
        is_last_level: false,
    };
}

/// Static properties of the host machine, discovered once per topology revision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Host {
    /// Persistent host identity for measurement keying (`<cpu_identity>;ram=<bytes>`).
    pub identity: String,
    /// Human-readable CPU brand string (e.g. `"Apple M4 Pro"`).
    pub cpu_model: String,
    /// OS version and build string.
    pub os_build: String,
    /// Host memory page size in bytes.
    pub page_bytes: u64,
    /// Host CPU topology, memory nodes, and process thread quota.
    pub processors: Processors,
    /// Firmware / enclosure identity.
    pub system: SystemIdentity,
}

/// One piece of hardware, by the identity its drivers share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalDevice {
    id: PhysicalDeviceId,
    identity: PhysicalIdentity,
    memory: DeviceMemory,
    cache: CacheSize,
    host_node: HostNode,
}

impl PhysicalDevice {
    /// The device's identifier in its revision.
    pub fn id(&self) -> PhysicalDeviceId {
        self.id
    }
    /// The identity the device's drivers share, across revisions.
    pub fn identity(&self) -> &PhysicalIdentity {
        &self.identity
    }
    /// Whose memory the device's is, as discovery decided it once for the
    /// device from its backends' reports.
    pub fn memory(&self) -> DeviceMemory {
        self.memory
    }
    /// The device's cache size and whether it is the full last-level cache
    /// before main memory.
    pub fn cache(&self) -> CacheSize {
        self.cache
    }
    /// The host NUMA memory node this device is attached to.
    pub fn host_node(&self) -> HostNode {
        self.host_node
    }
}

/// Whose memory a physical device's is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum DeviceMemory {
    /// The host's, which the OS manages: the host CPU's, and a GPU's whose
    /// backends report it so (Vulkan's device type, CUDA's `integrated` or
    /// NUMA node, Metal's `hasUnifiedMemory`). Its executors place on the
    /// memory the OS reports as dedicated to its adapter first, then on
    /// host RAM.
    Host,
    /// Its own, which the OS does not manage.
    Own,
    /// Its backends report it differently, or none states it, so no rule
    /// places on it: its executors are unavailable.
    Undecided,
}

/// The identity a physical device's drivers share.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PhysicalIdentity {
    /// The host: its CPU as the OS reports it (model, instruction set,
    /// caches) and its RAM, whose change invalidates what was measured on
    /// it.
    Host { machine: String },
    /// A GPU's device UUID, which CUDA (`cuDeviceGetUuid_v2`) and Vulkan
    /// (`VkPhysicalDeviceIDProperties::deviceUUID`) report alike, so their
    /// views of one GPU share it. It is the device's across boots, unlike
    /// the OS adapter LUID (WDDM issues a new one each boot), which only
    /// matches the dedicated memory the OS reports to its adapter.
    Uuid([u8; 16]),
    /// `MTLDevice.registryID`.
    Registry(u64),
}

impl fmt::Display for PhysicalIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Host { .. } => f.write_str("host"),
            Self::Registry(id) => write!(f, "registry:{id:016x}"),
            Self::Uuid(uuid) => {
                f.write_str("uuid:")?;
                for byte in uuid {
                    write!(f, "{byte:02x}")?;
                }
                Ok(())
            }
        }
    }
}

/// An executor's hardware and driver across revisions: the physical
/// device, the backend and the driver as the backend reports it. What a
/// measurement of work on the executor is keyed by, so it is taken again
/// when the hardware or driver under it changes.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Identity {
    /// The physical device's identity.
    pub physical: PhysicalIdentity,
    /// The backend.
    pub backend: BackendName,
    /// The driver, as the backend reports it.
    pub driver: String,
}

/// A store across revisions.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StoreIdentity {
    /// The host's RAM.
    HostRam,
    /// The own memory of the physical device of this identity.
    DeviceMemory(PhysicalIdentity),
    /// The volume of this identity.
    Volume(VolumeId),
}

impl fmt::Display for StoreIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostRam => f.write_str("host-ram"),
            Self::DeviceMemory(device) => write!(f, "device-memory:{device}"),
            Self::Volume(volume) => {
                write!(f, "volume:{:x}", volume.device)?;
                if let Some(uuid) = &volume.uuid {
                    write!(f, ":{uuid}")?;
                }
                Ok(())
            }
        }
    }
}

/// Whether an executor can run, with the reason when it cannot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum Availability {
    /// The executor can run.
    Available,
    /// The executor cannot run, for `reason`.
    Unavailable { reason: String },
}

/// What an executor's API reports of single allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The largest single allocation; neither capacity nor availability.
    pub max_allocation: AllocationLimit,
    /// How it makes its native allocations: what a granule pool's blocks
    /// are sized by (`seismic_memory::pool::block_bytes`), at load and in
    /// the plan alike; why it cannot report them, which leaves the executor
    /// unavailable ([`Self::allocations`]).
    pub(crate) allocations: Result<NativeAllocations, String>,
}

impl Limits {
    /// How it makes its native allocations.
    ///
    /// # Panics
    /// Where it cannot report them: such an executor is unavailable
    /// (`Availability::Unavailable`), so nothing plans for or opens it.
    pub fn allocations(&self) -> NativeAllocations {
        let mut allocations = self.allocations.clone().unwrap_or_else(|error| {
            panic!("invariant violated: the allocations of an unavailable executor are read: {error}")
        });
        allocations.max_allocation = allocations.max_allocation.min(self.max_allocation.bytes());
        allocations
    }
}

/// How an executor's API makes its native allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeAllocations {
    /// The least bytes it makes an allocation of, where it bounds their
    /// count (Vulkan's least memory object, which keeps the device's memory
    /// objects under `maxMemoryAllocationCount`); 0 where it bounds none.
    pub least: u64,
    /// What it rounds each allocation's bytes up to, at least 1 (CUDA's
    /// allocation granularity, `cuMemGetAllocationGranularity`).
    pub granularity: u64,
    /// The largest single allocation the device permits
    /// (`Limits::max_allocation.bytes()`, e.g. Vulkan `maxMemoryAllocationSize`
    /// such as 4 GiB - 4 on Linux RADV or 2 GiB on Windows AMD); `u64::MAX`
    /// when unbounded.
    pub max_allocation: u64,
}

impl NativeAllocations {
    /// An API that bounds no count, rounds nothing, and imposes no single-allocation cap.
    pub const EXACT: Self = Self { least: 0, granularity: 1, max_allocation: u64::MAX };
}

/// What bounds an executor's single allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationLimit {
    /// The device's own bound, `bytes`, as its API reports it `by`.
    Device { bytes: u64, by: ReportedBy },
    /// No device bound: the host's address-size limit, `bytes` of it (the
    /// CPU backend's).
    AddressSpace(u64),
}

impl AllocationLimit {
    /// The largest single allocation, in bytes.
    pub fn bytes(&self) -> u64 {
        match *self {
            Self::Device { bytes, .. } | Self::AddressSpace(bytes) => bytes,
        }
    }

    /// The limit as reported, with the figure that reported it.
    pub fn reported(&self) -> Reported<u64> {
        match *self {
            Self::Device { bytes, by } => Reported::new(bytes, by),
            Self::AddressSpace(bytes) => Reported::new(bytes, ReportedBy::CpuAddressSpace),
        }
    }
}

/// The kinds a buffer of one contract is allocated from, in order,
/// and their access paths, each once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Placed {
    kinds: Vec<KindId>,
    paths: Vec<AccessPathId>,
}

/// Policy for submitting large multi-kernel step graphs on an executor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GraphReplayPolicy {
    /// Replay captured graphs across all batch sizes (default).
    #[default]
    AlwaysGraphed,
    /// Prefer direct stream-ordered launches for large compute-bound bulk
    /// steps while keeping small latency-sensitive steps graphed.
    DirectBulkLaunch,
}

/// One backend's handle on a physical device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Executor {
    id: ExecutorId,
    physical: PhysicalDeviceId,
    selector: ExecutorSelector,
    kind: ExecutorKind,
    name: String,
    availability: Availability,
    driver: String,
    limits: Limits,
    tensor_operations: bool,
    cuda_compute_capability: Option<(u16, u16)>,
    metal_gpu_family: Option<u8>,
    /// Policy for submitting large multi-kernel step graphs on this executor.
    graph_replay_policy: GraphReplayPolicy,
    /// Whether this executor exposes a distinct side queue for async transfers
    /// / fill DMA beside compute (CUDA: always true; Vulkan: true when
    /// `DeviceInfo::side_family.is_some()`; Metal / CPU: false).
    has_side_queue: bool,
    /// Whether this executor runs under Windows WDDM (`CudaReport::luid.is_some()`
    /// on CUDA or non-CPU `VulkanMemory::luid.is_some()` on Vulkan; false on
    /// Linux, macOS, Windows TCC, and CPU/software executors).
    wddm: bool,
    /// Hardware properties queried from the backend API for contract evaluation
    /// (shared memory, threadgroup size, subgroup width, compute units).
    properties: Option<seismic_lang::device::DeviceProperties>,
    /// Each contract's placement, in [`Contract::ALL`] order.
    placed: [Placed; Contract::COUNT],
}

impl Executor {
    /// The executor's identifier in its revision.
    pub fn id(&self) -> ExecutorId {
        self.id
    }
    /// The physical device the executor is a handle on.
    pub fn physical(&self) -> PhysicalDeviceId {
        self.physical
    }
    /// The backend the executor is of.
    pub fn backend(&self) -> BackendName {
        self.selector.backend()
    }
    /// The identity the executor's own API opens it by.
    pub fn selector(&self) -> ExecutorSelector {
        self.selector
    }
    /// What the executor runs on, as its API describes it.
    pub fn kind(&self) -> ExecutorKind {
        self.kind
    }
    /// The device's name as the backend reports it.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Whether the executor can run.
    pub fn availability(&self) -> &Availability {
        &self.availability
    }
    /// The driver this executor runs on, as its backend reports it without
    /// opening the executor (the OS build for the CPU and Metal).
    pub fn driver(&self) -> &str {
        &self.driver
    }
    /// What the executor's API reports it cannot exceed.
    pub fn limits(&self) -> &Limits {
        &self.limits
    }
    /// Whether the executor forms Metal tensor operations: Apple GPU family
    /// 10 or later with a compiler that forms the tensor probe
    /// (`seismic_metal::profile::MetalProbeAnswers::forms_tensor_operations`), the condition the
    /// opened device's native sources are formed under. Always false on the
    /// other backends, whose kernels have no such form.
    pub fn forms_tensor_operations(&self) -> bool {
        self.tensor_operations
    }
    /// CUDA compute capability `(major, minor)` when this executor is CUDA.
    pub fn cuda_compute_capability(&self) -> Option<(u16, u16)> {
        self.cuda_compute_capability
    }
    /// Highest observed Apple Silicon GPU family generation when this executor is Metal.
    pub fn metal_gpu_family(&self) -> Option<u8> {
        self.metal_gpu_family
    }
    /// Policy for submitting large multi-kernel step graphs on this executor.
    pub fn graph_replay_policy(&self) -> GraphReplayPolicy {
        self.graph_replay_policy
    }
    /// Whether this executor exposes a distinct side queue for async transfers
    /// / fill DMA beside compute (CUDA: always true; Vulkan: true iff
    /// `DeviceInfo::side_family.is_some()`; Metal / CPU: false).
    pub fn has_side_queue(&self) -> bool {
        self.has_side_queue
    }
    /// Whether this executor can run fill/transfer DMA beside compute: its
    /// backend supports it AND the device actually exposes a side queue.
    pub fn fills_beside_compute(&self) -> bool {
        self.backend().fills_beside_compute() && self.has_side_queue
    }
    /// Whether this executor runs under Windows WDDM (`cuDeviceGetLuid`
    /// returns `Some` on CUDA; always false on Linux, Windows TCC, and
    /// non-CUDA backends).
    pub fn is_wddm(&self) -> bool {
        self.wddm
    }
    /// Hardware properties queried from the backend API, when reported.
    pub fn properties(&self) -> Option<seismic_lang::device::DeviceProperties> {
        self.properties
    }
    /// The kinds a buffer of `contract` is allocated from, in order: an
    /// allocation lands on the first with room along its paths
    /// (`placement::place`). Non-empty for every available executor; empty
    /// for an unavailable executor.
    pub fn placement(&self, contract: Contract) -> &[KindId] {
        &self.placed[contract as usize].kinds
    }
    /// The access paths of [`Self::placement`], in order, each once.
    pub fn paths(&self, contract: Contract) -> &[AccessPathId] {
        &self.placed[contract as usize].paths
    }
}

/// What an executor runs on, as its API describes it (Vulkan's device type,
/// CUDA's `integrated`, Metal's `hasUnifiedMemory`). Descriptive only:
/// whose memory a device's is, discovery decides once per physical device
/// ([`PhysicalDevice::memory`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ExecutorKind {
    /// A CPU.
    Cpu,
    /// A GPU its API describes as integrated.
    IntegratedGpu,
    /// A GPU its API describes as discrete.
    DiscreteGpu,
    /// A device type that states neither.
    Other,
}

/// A place bytes live, with one ledger per process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Store {
    id: StoreId,
    kind: StoreKind,
    capacity: Reported<u64>,
}

impl Store {
    /// The store's identifier in its revision.
    pub fn id(&self) -> StoreId {
        self.id
    }
    /// What the store is.
    pub fn kind(&self) -> &StoreKind {
        &self.kind
    }
    /// The store's size, as an API reports it.
    pub fn capacity(&self) -> Reported<u64> {
        self.capacity
    }
}

/// A shared physical or OS memory constraint that multiple executors or stores
/// may draw from simultaneously.
///
/// Keyed by stable physical identity ([`PhysicalIdentity`]) across topology
/// revisions so rediscovering the same adapter always maps to the exact same
/// constraint.
///
/// Constraints intersect applicable allocations rather than summing per-GPU
/// allowances independently.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ConstraintId {
    /// Host RAM (and its applicable process limits): shared by the CPU and
    /// every unified-memory GPU or discrete host-tier allocation.
    HostRam,
    /// Unified GPU wired ceiling within host RAM (e.g. macOS Metal
    /// `iogpu.wired_limit_mb` / `recommendedMaxWorkingSetSize`).
    WiredCeiling,
    /// Discrete GPU driver-capped host-RAM aperture (e.g. Vulkan
    /// non-device-local GTT/shared heap), keyed by stable physical adapter
    /// identity across topology revisions.
    DiscreteHostAperture(PhysicalIdentity),
    /// Windows WDDM non-local (shared GPU / system) video memory segment
    /// budget, keyed by stable physical adapter identity across topology
    /// revisions.
    WddmNonLocal(PhysicalIdentity),
    /// Process-wide virtual commit limit (e.g. Windows commit charge / job
    /// commit limit where GPU VRAM allocations consume host virtual commit
    /// 1:1).
    ProcessCommit,
}

/// What a store is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreKind {
    /// Memory the OS manages.
    HostRam,
    /// Memory the OS does not manage, owned by one physical device.
    DeviceMemory(PhysicalDeviceId),
    /// A filesystem on a block device.
    Volume(VolumeId),
}

/// A volume by the OS's identity of it: the device number its files report
/// (`st_dev`; the volume serial number on Windows) and, where the OS gives
/// one, the volume's UUID.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct VolumeId {
    /// The device number the volume's files report.
    pub device: u64,
    /// The volume's UUID, where the OS gives one.
    pub uuid: Option<String>,
}

/// An executor reading and writing a store directly, through one grant:
/// what the driver lets this process charge there. The kinds the executor
/// allocates are charged along their paths ([`Kind::paths`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessPath {
    id: AccessPathId,
    executor: ExecutorId,
    store: StoreId,
    grant: Option<AccessGrant>,
}

/// What a driver grants along an access path, with its semantic kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Grant {
    pub bytes: Reported<u64>,
    pub kind: GrantKind,
}

/// How an access path's grant behaves at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum GrantKind {
    /// Unified GPU wired ceiling within host RAM (Metal unified).
    Wired,
    /// Static device ceiling within host RAM (CUDA unified).
    HostLimit,
    /// Dynamic driver heap budget within host RAM (Vulkan unified, `VK_EXT_memory_budget`).
    HostBudget,
    /// Device's own dedicated memory, queried without opening an executor (Metal discrete, Vulkan discrete).
    DeviceUnopened,
    /// Device's own dedicated memory, queried only through an opened executor (CUDA discrete).
    DeviceOpened,
    /// Discrete GPU's driver-capped non-local / shared host-RAM aperture
    /// (Windows WDDM `NON_LOCAL` shared GPU memory on CUDA/Vulkan, or Vulkan
    /// discrete non-device-local GTT/shared heap).
    DiscreteHostAperture,
}

/// A path's grant, and where its live status is read without an opened
/// executor, where it can be.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AccessGrant {
    grant: Grant,
    source: Option<GrantSource>,
}

impl AccessPath {
    /// The path's identifier in its revision.
    pub fn id(&self) -> AccessPathId {
        self.id
    }
    /// The executor reading and writing along the path.
    pub fn executor(&self) -> ExecutorId {
        self.executor
    }
    /// The store the path reaches.
    pub fn store(&self) -> StoreId {
        self.store
    }
    /// What the driver lets this process charge along the path, with its
    /// semantic kind; none for a path no driver grants, which only the store's
    /// own headroom bounds.
    pub fn grant(&self) -> Option<Grant> {
        self.grant.as_ref().map(|grant| grant.grant)
    }
    /// Where the grant's live status is read without an opened executor.
    pub(crate) fn grant_source(&self) -> Option<(u64, &GrantSource)> {
        let grant = self.grant.as_ref()?;
        Some((grant.grant.bytes.value, grant.source.as_ref()?))
    }
}

/// A shared physical bandwidth or routing contention domain traversed by
/// directed transfer paths.
///
/// Bandwidth contention belongs in resource pricing, distinct from scarce
/// memory-pool [`ConstraintId`]s.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ContentionDomainId {
    /// Shared host system memory bus.
    HostMemoryBus,
    /// Shared PCIe root complex attached to a host NUMA node.
    PcieRootComplex(HostNode),
    /// Shared PCIe switch upstream bridge (`domain`, `bus`).
    PcieSwitch { domain: u16, bus: u8 },
    /// Shared NVLink / NVSwitch fabric domain.
    NvLinkFabric(u32),
}

impl ContentionDomainId {
    fn sort_key(&self) -> (u8, Option<usize>, u16, u8, u32) {
        match *self {
            Self::HostMemoryBus => (0, None, 0, 0, 0),
            Self::PcieRootComplex(HostNode::Any) => (1, None, 0, 0, 0),
            Self::PcieRootComplex(HostNode::Node(n)) => (1, Some(n), 0, 0, 0),
            Self::PcieSwitch { domain, bus } => (2, None, domain, bus, 0),
            Self::NvLinkFabric(id) => (3, None, 0, 0, id),
        }
    }
}

impl Ord for ContentionDomainId {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for ContentionDomainId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Descriptive discovery label for a directed GPU-to-GPU transfer path.
///
/// This label describes the physical/discovered route only; it is **not** an
/// endpoint transport authorization or collective determinism authority.
/// Enabled endpoint contexts authorize concrete operations (peer copy, remote
/// load/store, scoped atomics) on directed paths, and host staging is two
/// physical legs (`src -> HostRam`, `HostRam -> dst`) plus a live pinned
/// buffer charged against scarce memory [`ConstraintId`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InterconnectKind {
    /// Direct high-speed GPU-to-GPU fabric (NVLink / NVSwitch), isolated from
    /// PCIe and host RAM contention domains.
    NvLink,
    /// Direct peer-to-peer DMA over PCIe (`cuDeviceCanAccessPeer == 1` without
    /// NVLink-class native peer atomics), sharing PCIe link bandwidth.
    PcieP2p,
    /// Staged through pinned/mapped host memory (`HostRam`), traversing two
    /// physical legs and sharing both PCIe link bandwidth and host RAM
    /// bandwidth.
    HostStaged,
}

/// Bytes moved from one store to another by an executor's copy mechanism.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferPath {
    id: TransferPathId,
    from: StoreId,
    to: StoreId,
    by: ExecutorId,
    interconnect: Option<InterconnectKind>,
}

impl TransferPath {
    /// The path's identifier in its revision.
    pub fn id(&self) -> TransferPathId {
        self.id
    }
    /// The store the bytes are copied from.
    pub fn from(&self) -> StoreId {
        self.from
    }
    /// The store the bytes are copied to.
    pub fn to(&self) -> StoreId {
        self.to
    }
    /// The executor whose copy mechanism moves them.
    pub fn by(&self) -> ExecutorId {
        self.by
    }
    /// The GPU-to-GPU interconnect fabric for peer transfers; `None` for
    /// `HostRam <-> DeviceMemory` and `Volume -> HostRam` paths.
    pub fn interconnect(&self) -> Option<InterconnectKind> {
        self.interconnect
    }
}

/// Who a discovery diagnostic is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticSource {
    /// A backend's enumeration.
    Backend(BackendName),
    /// The OS's adapter interface (DXGI).
    Adapters,
    /// The host's memory limits: a container whose own cgroup sets none.
    Host,
}

/// An enumeration problem retained from discovery: an absent driver, a
/// device that could not be described.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// Who the problem is about.
    pub source: DiagnosticSource,
    /// The problem, as its source reported it.
    pub message: String,
}

impl Diagnostic {
    /// The diagnostic of a backend whose enumeration succeeded with no
    /// device: every backend yields devices or a diagnostic.
    pub fn no_device(backend: BackendName) -> Self {
        Self {
            source: DiagnosticSource::Backend(backend),
            message: format!("{} reports no device", backend.as_str()),
        }
    }
}

/// One immutable revision of the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceTopology {
    revision: Revision,
    host: Host,
    physical: Vec<PhysicalDevice>,
    executors: Vec<Executor>,
    stores: Vec<Store>,
    access: Vec<AccessPath>,
    kinds: Vec<Kind>,
    transfer: Vec<TransferPath>,
    /// Each path the inventory serves and the volume it is on.
    volumes: Vec<(PathBuf, StoreId)>,
    diagnostics: Vec<Diagnostic>,
}

/// Where a grant's live status is read without an opened executor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GrantSource {
    /// The `VK_EXT_memory_budget` of the Vulkan device `uuid`'s `heaps`:
    /// their budgets less usage, of which the path's grant takes what is
    /// left once `before` bytes of usage are attributed to the paths placed
    /// ahead of it, up to the grant.
    VulkanHeaps {
        uuid: [u8; 16],
        heaps: Vec<usize>,
        before: u64,
    },
    /// The Metal device's recommended working set less what this process
    /// has allocated on it, attributed as `VulkanHeaps` is.
    MetalWorkingSet { registry_id: u64, before: u64 },
    /// Windows WDDM local video memory budget less current process usage
    /// (`IDXGIAdapter3::QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL)`),
    /// matched by the adapter's LUID.
    DxgiLocalBudget { luid: [u8; 8] },
    /// Windows WDDM non-local (shared GPU / system) video memory budget less
    /// current process usage
    /// (`IDXGIAdapter3::QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)`),
    /// matched by the adapter's LUID.
    DxgiNonLocalBudget { luid: [u8; 8] },
}

impl DeviceTopology {
    /// The revision this topology is.
    pub fn revision(&self) -> Revision {
        self.revision
    }
    /// Static properties of the host machine.
    pub fn host(&self) -> &Host {
        &self.host
    }
    /// The host physical device; every topology has exactly one.
    pub fn host_device(&self) -> &PhysicalDevice {
        &self.physical[HOST]
    }
    /// The persistent identity of an executor of this revision; none for an
    /// executor of another.
    pub fn executor_identity(&self, executor: ExecutorId) -> Option<Identity> {
        let executor = self.executor(executor)?;
        Some(Identity {
            physical: self
                .physical_device(executor.physical())
                .expect("an executor's device is of its revision")
                .identity()
                .clone(),
            backend: executor.backend(),
            driver: executor.driver().to_owned(),
        })
    }
    /// The persistent identity of a store of this revision; none for a
    /// store of another.
    pub fn store_identity(&self, id: StoreId) -> Option<StoreIdentity> {
        Some(match self.store(id)?.kind() {
            StoreKind::HostRam => StoreIdentity::HostRam,
            StoreKind::DeviceMemory(device) => StoreIdentity::DeviceMemory(
                self.physical_device(*device)
                    .expect("store device belongs to its revision")
                    .identity()
                    .clone(),
            ),
            StoreKind::Volume(volume) => StoreIdentity::Volume(volume.clone()),
        })
    }
    /// Every physical device, the host's first.
    pub fn physical_devices(&self) -> &[PhysicalDevice] {
        &self.physical
    }
    /// Every executor, available or not.
    pub fn executors(&self) -> &[Executor] {
        &self.executors
    }
    /// The executor `selector` opens, when this revision has it.
    pub fn resolve(&self, selector: ExecutorSelector) -> Option<&Executor> {
        self.executors
            .iter()
            .find(|executor| executor.selector == selector)
    }
    /// Every store, host RAM first.
    pub fn stores(&self) -> &[Store] {
        &self.stores
    }
    /// Every access path.
    pub fn access_paths(&self) -> &[AccessPath] {
        &self.access
    }

    /// Every executor's storage kinds.
    pub fn kinds(&self) -> &[Kind] {
        &self.kinds
    }
    /// Every transfer path.
    pub fn transfer_paths(&self) -> &[TransferPath] {
        &self.transfer
    }
    /// The enumeration problems discovery retained.
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// The physical device `id`; none for an identifier of another revision.
    pub fn physical_device(&self, id: PhysicalDeviceId) -> Option<&PhysicalDevice> {
        (id.revision == self.revision).then(|| &self.physical[id.index as usize])
    }
    /// The executor `id`; none for an identifier of another revision.
    pub fn executor(&self, id: ExecutorId) -> Option<&Executor> {
        (id.revision == self.revision).then(|| &self.executors[id.index as usize])
    }
    /// The store `id`; none for an identifier of another revision.
    pub fn store(&self, id: StoreId) -> Option<&Store> {
        (id.revision == self.revision).then(|| &self.stores[id.index as usize])
    }
    /// The access path `id`; none for an identifier of another revision.
    pub fn access_path(&self, id: AccessPathId) -> Option<&AccessPath> {
        (id.revision == self.revision).then(|| &self.access[id.index as usize])
    }

    pub fn kind(&self, id: KindId) -> Option<&Kind> {
        (id.revision == self.revision).then(|| &self.kinds[id.index as usize])
    }
    /// The transfer path `id`; none for an identifier of another revision.
    /// The store a buffer of `contract` on `executor` lands in first.
    pub fn first_store(&self, executor: &Executor, contract: Contract) -> Option<StoreId> {
        executor
            .paths(contract)
            .first()
            .and_then(|path| self.access_path(*path))
            .map(AccessPath::store)
    }
    /// True iff `executor`'s physical device shares host memory
    /// ([`DeviceMemory::Host`]): CPU, Apple Silicon unified Metal, and
    /// integrated CUDA/Vulkan APUs — even when an OS-unmanaged BIOS carve-out
    /// (`dedicated >= raw_total`) omits a separate `HostRam` placement path.
    pub fn is_unified_host(&self, executor: &Executor) -> bool {
        self.physical_device(executor.physical())
            .is_some_and(|physical| physical.memory() == DeviceMemory::Host)
    }

    /// The shared physical/OS memory constraints that allocations along `path`
    /// draw against, deduplicated in canonical order.
    ///
    /// Returns `None` if `path` does not belong to this topology revision (an
    /// unknown revision lookup never silently means unconstrained).
    pub fn path_constraints(&self, path: AccessPathId) -> Option<Vec<ConstraintId>> {
        let path = self.access_path(path)?;
        let store = self
            .store(path.store())
            .expect("invariant violated: access path references missing store");
        let exec = self
            .executor(path.executor())
            .expect("invariant violated: access path references missing executor");
        let physical = self
            .physical_device(exec.physical())
            .expect("invariant violated: executor references missing physical device");
        let mut constraints = Vec::new();
        match store.kind() {
            StoreKind::HostRam => {
                constraints.push(ConstraintId::HostRam);
                if let Some(grant) = path.grant() {
                    match grant.kind {
                        GrantKind::Wired => constraints.push(ConstraintId::WiredCeiling),
                        GrantKind::DiscreteHostAperture => {
                            if exec.is_wddm() {
                                constraints.push(ConstraintId::WddmNonLocal(
                                    physical.identity().clone(),
                                ));
                            } else {
                                constraints.push(ConstraintId::DiscreteHostAperture(
                                    physical.identity().clone(),
                                ));
                            }
                        }
                        GrantKind::HostLimit
                        | GrantKind::HostBudget
                        | GrantKind::DeviceUnopened
                        | GrantKind::DeviceOpened => {}
                    }
                }
                if exec.is_wddm() {
                    constraints.push(ConstraintId::ProcessCommit);
                }
            }
            StoreKind::DeviceMemory(_) => {
                if exec.is_wddm() {
                    constraints.push(ConstraintId::ProcessCommit);
                }
            }
            StoreKind::Volume(_) => {}
        }
        constraints.sort_unstable();
        constraints.dedup();
        Some(constraints)
    }

    /// All shared physical/OS memory constraints associated with `store`,
    /// deduplicated in canonical order.
    ///
    /// Returns `None` if `store` does not belong to this topology revision.
    pub fn store_constraints(&self, store: StoreId) -> Option<Vec<ConstraintId>> {
        let store_node = self.store(store)?;
        let mut constraints = Vec::new();
        if matches!(store_node.kind(), StoreKind::HostRam) {
            constraints.push(ConstraintId::HostRam);
        }
        for path in &self.access {
            if path.store == store {
                if let Some(pc) = self.path_constraints(path.id) {
                    constraints.extend(pc);
                }
            }
        }
        constraints.sort_unstable();
        constraints.dedup();
        Some(constraints)
    }

    /// All shared physical/OS memory constraints along `executor`'s placement
    /// for `contract`, deduplicated in canonical order.
    ///
    /// Returns `None` if `executor` does not belong to this topology revision.
    pub fn executor_constraints(
        &self,
        executor: ExecutorId,
        contract: Contract,
    ) -> Option<Vec<ConstraintId>> {
        let exec = self.executor(executor)?;
        let mut constraints = Vec::new();
        for &path_id in exec.paths(contract) {
            let pc = self
                .path_constraints(path_id)
                .expect("invariant violated: executor references missing access path");
            constraints.extend(pc);
        }
        constraints.sort_unstable();
        constraints.dedup();
        Some(constraints)
    }

    /// Whether two access paths draw against at least one shared physical or
    /// OS memory constraint.
    ///
    /// Returns `None` if either path does not belong to this topology revision.
    pub fn shares_constraint(&self, a: AccessPathId, b: AccessPathId) -> Option<bool> {
        let ca = self.path_constraints(a)?;
        let cb = self.path_constraints(b)?;
        if ca.is_empty() {
            return Some(false);
        }
        Some(ca.iter().any(|c| cb.contains(c)))
    }

    /// All access paths in this topology that draw against `constraint`.
    pub fn paths_sharing_constraint(&self, constraint: &ConstraintId) -> Vec<AccessPathId> {
        self.access
            .iter()
            .filter(|path| {
                self.path_constraints(path.id)
                    .is_some_and(|c| c.contains(constraint))
            })
            .map(|path| path.id)
            .collect()
    }

    /// Whether memory the host and `executor` share lies where the device's
    /// own does: the store of `Shared` is that of `DeviceOnly`, so a buffer
    /// the host writes in place reads as device memory, with no copy across
    /// a link.
    pub fn shared_ranges_lie_in_device_memory(&self, executor: &Executor) -> bool {
        let store = |contract| self.first_store(executor, contract);
        store(Contract::Shared).is_some() && store(Contract::Shared) == store(Contract::DeviceOnly)
    }

    /// Whether `Contract::Upload` reaches every non-window device-local heap
    /// that `Contract::DeviceOnly` places on `executor`.
    ///
    /// False on discrete GPUs without ReBAR and on integrated GPUs (such as
    /// non-ReBAR Windows AMD APUs) whose large `device_local` carve-out heap is
    /// unmapped (`Reach::Device` only), restricting `Contract::Upload` to the
    /// smaller shared heap.
    pub fn upload_covers_device_memory(&self, executor: &Executor) -> bool {
        if !self.shared_ranges_lie_in_device_memory(executor) {
            return false;
        }
        let upload = executor.placement(Contract::Upload);
        executor.placement(Contract::DeviceOnly).iter().all(|&id| {
            let Some(kind) = self.kind(id) else {
                return false;
            };
            match kind.memory() {
                KindMemory::Heap {
                    index,
                    device_local: true,
                    bytes,
                } if bytes > crate::placement::WINDOW_BYTES => upload.iter().any(|&uid| {
                    matches!(
                        self.kind(uid).map(Kind::memory),
                        Some(KindMemory::Heap { index: u_index, .. }) if u_index == index
                    )
                }),
                _ => true,
            }
        })
    }
    /// Whether `executor` has a host-to-device transfer path (`HostRam -> DeviceMemory`)
    /// that shares the physical `HostRam` store with a host CPU executor's `AccessPath`
    /// to `HostRam`.
    ///
    /// True for discrete GPUs whose DMA engine reads from `HostRam` concurrently with
    /// CPU-site compute; false for unified-memory GPUs (which have no separate
    /// `HostRam -> DeviceMemory` transfer path) and for the CPU executor itself.
    pub fn shares_host_ram_bus(&self, executor: &Executor) -> bool {
        let host_ram = self.host_ram().id();
        let has_dma_from_host = self.transfer.iter().any(|path| {
            path.by == executor.id()
                && path.from == host_ram
                && matches!(
                    self.store(path.to).map(Store::kind),
                    Some(StoreKind::DeviceMemory(_))
                )
        });
        if !has_dma_from_host {
            return false;
        }
        self.access.iter().any(|path| {
            path.store == host_ram
                && self
                    .executor(path.executor)
                    .is_some_and(|exec| exec.kind() == ExecutorKind::Cpu)
        })
    }
    pub fn transfer_path(&self, id: TransferPathId) -> Option<&TransferPath> {
        (id.revision == self.revision).then(|| &self.transfer[id.index as usize])
    }

    /// Look up the directed transfer path `from -> to` executed by `by`.
    pub fn directed_transfer_path(
        &self,
        from: StoreId,
        to: StoreId,
        by: ExecutorId,
    ) -> Option<&TransferPath> {
        self.transfer
            .iter()
            .find(|path| path.from == from && path.to == to && path.by == by)
    }

    /// Whether a directed transfer path is a direct peer GPU-to-GPU physical
    /// path (`NvLink` or `PcieP2p`), evaluated strictly for this direction
    /// (never inferred from the reverse direction).
    ///
    /// Returns `None` if `path` does not belong to this topology revision.
    pub fn transfer_path_is_direct_peer(&self, path: TransferPathId) -> Option<bool> {
        let path = self.transfer_path(path)?;
        let from_kind = self
            .store(path.from)
            .expect("invariant violated: transfer path references missing source store")
            .kind();
        let to_kind = self
            .store(path.to)
            .expect("invariant violated: transfer path references missing destination store")
            .kind();
        let distinct_devices = matches!(
            (from_kind, to_kind),
            (StoreKind::DeviceMemory(a), StoreKind::DeviceMemory(b)) if a != b
        );
        Some(
            distinct_devices
                && matches!(
                    path.interconnect,
                    Some(InterconnectKind::NvLink | InterconnectKind::PcieP2p)
                ),
        )
    }

    /// The shared physical bandwidth/routing contention domains traversed by
    /// directed transfer `path`, deduplicated in canonical order.
    ///
    /// Returns `None` if `path` does not belong to this topology revision.
    pub fn transfer_contention_domains(
        &self,
        path: TransferPathId,
    ) -> Option<Vec<ContentionDomainId>> {
        let path = self.transfer_path(path)?;
        let from_store = self
            .store(path.from)
            .expect("invariant violated: transfer path references missing source store");
        let to_store = self
            .store(path.to)
            .expect("invariant violated: transfer path references missing destination store");
        let mut domains = Vec::new();
        match (from_store.kind(), to_store.kind()) {
            (StoreKind::DeviceMemory(src_phys), StoreKind::DeviceMemory(dst_phys)) => {
                let src_dev = self
                    .physical_device(*src_phys)
                    .expect("invariant violated: store references missing physical device");
                let dst_dev = self
                    .physical_device(*dst_phys)
                    .expect("invariant violated: store references missing physical device");
                match path.interconnect {
                    Some(InterconnectKind::NvLink) => {
                        domains.push(ContentionDomainId::NvLinkFabric(0));
                    }
                    Some(InterconnectKind::PcieP2p) => {
                        domains.push(ContentionDomainId::PcieRootComplex(src_dev.host_node()));
                        domains.push(ContentionDomainId::PcieRootComplex(dst_dev.host_node()));
                    }
                    Some(InterconnectKind::HostStaged) | None => {
                        domains.push(ContentionDomainId::HostMemoryBus);
                        domains.push(ContentionDomainId::PcieRootComplex(src_dev.host_node()));
                        domains.push(ContentionDomainId::PcieRootComplex(dst_dev.host_node()));
                    }
                }
            }
            (StoreKind::HostRam, StoreKind::DeviceMemory(phys))
            | (StoreKind::DeviceMemory(phys), StoreKind::HostRam) => {
                domains.push(ContentionDomainId::HostMemoryBus);
                let dev = self
                    .physical_device(*phys)
                    .expect("invariant violated: store references missing physical device");
                if dev.memory() == DeviceMemory::Own {
                    domains.push(ContentionDomainId::PcieRootComplex(dev.host_node()));
                }
            }
            _ => {
                domains.push(ContentionDomainId::HostMemoryBus);
            }
        }
        domains.sort_unstable();
        domains.dedup();
        Some(domains)
    }

    /// Whether two directed transfer paths traverse at least one shared
    /// physical contention domain.
    ///
    /// Returns `None` if either path does not belong to this topology revision.
    pub fn transfer_paths_share_contention_domain(
        &self,
        a: TransferPathId,
        b: TransferPathId,
    ) -> Option<bool> {
        let da = self.transfer_contention_domains(a)?;
        let db = self.transfer_contention_domains(b)?;
        Some(da.iter().any(|d| db.contains(d)))
    }

    /// Scarce memory [`ConstraintId`]s charged once per live pinned host
    /// staging buffer mapped by `executor`, deduplicated in canonical order.
    ///
    /// Always includes [`ConstraintId::HostRam`] and aliases any existing
    /// shared adapter aperture constraint (such as
    /// [`ConstraintId::DiscreteHostAperture`] or [`ConstraintId::WddmNonLocal`])
    /// rather than minting a duplicate constraint identity.
    ///
    /// Returns `None` if `executor` does not belong to this topology revision.
    pub fn staging_constraints(&self, executor: ExecutorId) -> Option<Vec<ConstraintId>> {
        let _exec = self.executor(executor)?;
        let host_ram = self.host_ram().id();
        let mut constraints = vec![ConstraintId::HostRam];
        for path in &self.access {
            if path.executor == executor && path.store == host_ram {
                if let Some(pc) = self.path_constraints(path.id) {
                    constraints.extend(pc);
                }
            }
        }
        constraints.sort_unstable();
        constraints.dedup();
        Some(constraints)
    }

    /// Scarce memory [`ConstraintId`]s charged once over the lifetime of a
    /// live pinned staging buffer backing a host-staged transfer between `src`
    /// and `dst` alongside [`ConstraintId::HostRam`].
    ///
    /// Returns `None` if either executor does not belong to this topology
    /// revision.
    pub fn host_staged_transfer_constraints(
        &self,
        src: ExecutorId,
        dst: ExecutorId,
    ) -> Option<Vec<ConstraintId>> {
        let mut constraints = self.staging_constraints(src)?;
        constraints.extend(self.staging_constraints(dst)?);
        constraints.sort_unstable();
        constraints.dedup();
        Some(constraints)
    }

    /// The host RAM store; every topology has exactly one.
    pub fn host_ram(&self) -> &Store {
        &self.stores[HOST_RAM]
    }

    /// The paths the inventory serves on volume `store`.
    pub fn volume_paths(&self, store: StoreId) -> impl Iterator<Item = &Path> {
        self.volumes
            .iter()
            .filter(move |(_, on)| *on == store)
            .map(|(path, _)| path.as_path())
    }

    /// Each grant whose status is read without an opened executor: its
    /// path, its size and where it is read.
    pub fn grant_sources(&self) -> impl Iterator<Item = (&AccessPath, u64, &GrantSource)> {
        self.access.iter().filter_map(|path| {
            let (grant, source) = path.grant_source()?;
            Some((path, grant, source))
        })
    }
}

/// The host RAM store's and the host CPU's index in every revision.
const HOST_RAM: usize = 0;
const HOST: usize = 0;

/// Builds one revision. Nodes are added before the paths between them, and
/// each executor's paths and placements through its [`ExecutorBuilder`].
pub(crate) struct Builder {
    topology: DeviceTopology,
}

impl Builder {
    /// A revision holding `host`, whose CPU's cache is `cache`, and host RAM
    /// of `capacity`.
    pub(crate) fn new(
        revision: Revision,
        host: Host,
        cache: CacheSize,
        capacity: Reported<u64>,
    ) -> Self {
        let identity = PhysicalIdentity::Host {
            machine: host.identity.clone(),
        };
        let mut builder = Self {
            topology: DeviceTopology {
                revision,
                host,
                physical: Vec::new(),
                executors: Vec::new(),
                stores: Vec::new(),
                access: Vec::new(),
                kinds: Vec::new(),
                transfer: Vec::new(),
                volumes: Vec::new(),
                diagnostics: Vec::new(),
            },
        };
        builder.physical(identity, DeviceMemory::Host, cache, HostNode::Any);
        builder.store(StoreKind::HostRam, capacity);
        builder
    }

    pub(crate) fn host(&self) -> PhysicalDeviceId {
        self.topology.physical[HOST].id
    }

    pub(crate) fn host_ram(&self) -> StoreId {
        self.topology.stores[HOST_RAM].id
    }

    /// The physical device of `identity`, already added.
    pub(crate) fn device(&self, identity: &PhysicalIdentity) -> PhysicalDeviceId {
        self.topology
            .physical
            .iter()
            .find(|device| device.identity == *identity)
            .expect("physical devices are added before their executors")
            .id
    }

    /// The physical device of `identity`, whose memory is `memory`, cache is
    /// `cache`, and host NUMA node is `host_node`, added when it is new.
    pub(crate) fn physical(
        &mut self,
        identity: PhysicalIdentity,
        memory: DeviceMemory,
        cache: CacheSize,
        host_node: HostNode,
    ) -> PhysicalDeviceId {
        if let Some(device) = self
            .topology
            .physical
            .iter()
            .find(|device| device.identity == identity)
        {
            assert_eq!(device.memory, memory, "a device's memory is decided once");
            assert_eq!(device.cache, cache, "a device's cache is decided once");
            assert_eq!(device.host_node, host_node, "a device's host NUMA node is decided once");
            return device.id;
        }
        let id = PhysicalDeviceId {
            revision: self.topology.revision,
            index: index(self.topology.physical.len()),
        };
        self.topology.physical.push(PhysicalDevice {
            id,
            identity,
            memory,
            cache,
            host_node,
        });
        id
    }

    pub(crate) fn store(&mut self, kind: StoreKind, capacity: Reported<u64>) -> StoreId {
        let id = StoreId {
            revision: self.topology.revision,
            index: index(self.topology.stores.len()),
        };
        self.topology.stores.push(Store { id, kind, capacity });
        id
    }

    /// The store of `kind`, when one was added.
    pub(crate) fn find_store(&self, kind: &StoreKind) -> Option<StoreId> {
        self.topology
            .stores
            .iter()
            .find(|store| store.kind == *kind)
            .map(|store| store.id)
    }

    /// Records that the inventory serves `path`, on volume `store`.
    pub(crate) fn serve(&mut self, path: PathBuf, store: StoreId) {
        self.topology.volumes.push((path, store));
    }

    pub(crate) fn executor(&mut self, executor: ExecutorReport) -> ExecutorBuilder<'_> {
        let id = ExecutorId {
            revision: self.topology.revision,
            index: index(self.topology.executors.len()),
        };
        self.topology.executors.push(Executor {
            id,
            physical: executor.physical,
            selector: executor.selector,
            kind: executor.kind,
            name: executor.name,
            availability: executor.availability,
            driver: executor.driver,
            limits: executor.limits,
            tensor_operations: executor.tensor_operations,
            cuda_compute_capability: executor.cuda_compute_capability,
            metal_gpu_family: executor.metal_gpu_family,
            graph_replay_policy: executor.graph_replay_policy,
            has_side_queue: executor.has_side_queue,
            wddm: executor.wddm,
            properties: executor.properties,
            placed: Default::default(),
        });
        ExecutorBuilder {
            builder: self,
            executor: id,
            paths: Vec::new(),
            kinds: Vec::new(),
        }
    }

    pub(crate) fn transfer(
        &mut self,
        from: StoreId,
        to: StoreId,
        by: ExecutorId,
        interconnect: Option<InterconnectKind>,
    ) {
        let id = TransferPathId {
            revision: self.topology.revision,
            index: index(self.topology.transfer.len()),
        };
        self.topology.transfer.push(TransferPath {
            id,
            from,
            to,
            by,
            interconnect,
        });
    }

    pub(crate) fn diagnostic(&mut self, diagnostic: Diagnostic) {
        self.topology.diagnostics.push(diagnostic);
    }

    pub(crate) fn topology(&self) -> &DeviceTopology {
        &self.topology
    }

    pub(crate) fn finish(self) -> DeviceTopology {
        for executor in &self.topology.executors {
            if executor.availability == Availability::Available {
                for contract in Contract::ALL {
                    assert!(
                        !executor.paths(contract).is_empty(),
                        "invariant violated: available executor {} places no kind for {contract:?}",
                        executor.selector
                    );
                }
            }
        }
        self.topology
    }
}

/// An executor's node fields, before its paths.
pub(crate) struct ExecutorReport {
    pub(crate) physical: PhysicalDeviceId,
    pub(crate) selector: ExecutorSelector,
    pub(crate) kind: ExecutorKind,
    pub(crate) name: String,
    pub(crate) availability: Availability,
    pub(crate) driver: String,
    pub(crate) limits: Limits,
    /// Metal tensor operations; false for every other backend.
    pub(crate) tensor_operations: bool,
    pub(crate) cuda_compute_capability: Option<(u16, u16)>,
    pub(crate) metal_gpu_family: Option<u8>,
    /// Policy for submitting large multi-kernel step graphs on this executor.
    pub(crate) graph_replay_policy: GraphReplayPolicy,
    /// Distinct side queue for async transfers / fill DMA beside compute.
    pub(crate) has_side_queue: bool,
    /// Windows WDDM display driver model (`CudaReport::luid.is_some()` on CUDA
    /// or non-CPU `VulkanMemory::luid.is_some()` on Vulkan).
    pub(crate) wddm: bool,
    /// Hardware properties queried from the backend API, when reported.
    pub(crate) properties: Option<seismic_lang::device::DeviceProperties>,
}

/// Adds one executor's access paths and kinds, and places its storage in
/// them.
pub(crate) struct ExecutorBuilder<'a> {
    builder: &'a mut Builder,
    executor: ExecutorId,
    /// The access paths created for this executor.
    paths: Vec<AccessPathId>,
    /// The kinds created for this executor.
    kinds: Vec<KindId>,
}

/// One of the executor's own access paths, by its position among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OwnPath(usize);

/// One of the executor's own kinds, by its position among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OwnKind(usize);

impl ExecutorBuilder<'_> {
    /// The access path to `store` that no driver grants: one per store.
    pub(crate) fn ungranted(&mut self, store: StoreId) -> OwnPath {
        let topology = &self.builder.topology;
        if let Some(position) = self.paths.iter().position(|id| {
            let path = &topology.access[id.index as usize];
            path.store == store && path.grant.is_none()
        }) {
            return OwnPath(position);
        }
        self.access(store, None)
    }

    /// A new access path to `store` under `grant`, whose live status is
    /// read from `source` where it needs no opened executor.
    pub(crate) fn granted(
        &mut self,
        store: StoreId,
        grant: Grant,
        source: Option<GrantSource>,
    ) -> OwnPath {
        self.access(store, Some(AccessGrant { grant, source }))
    }

    fn access(&mut self, store: StoreId, grant: Option<AccessGrant>) -> OwnPath {
        let topology = &mut self.builder.topology;
        let id = AccessPathId {
            revision: topology.revision,
            index: index(topology.access.len()),
        };
        topology.access.push(AccessPath {
            id,
            executor: self.executor,
            store,
            grant,
        });
        self.paths.push(id);
        OwnPath(self.paths.len() - 1)
    }

    /// The kind `report` describes, charged along `paths` in order. A
    /// backend reports each of its kinds once.
    pub(crate) fn kind(&mut self, report: &KindReport, paths: &[OwnPath]) -> OwnKind {
        let backend = self.builder.topology.executors[self.executor.index as usize].backend();
        let native = NativeKind {
            backend,
            id: report.id,
        };
        let topology = &mut self.builder.topology;
        assert!(
            !self
                .kinds
                .iter()
                .any(|id| topology.kinds[id.index as usize].native == native),
            "an executor reports each of its kinds once"
        );
        assert!(
            !paths.is_empty(),
            "a kind is charged along at least one path"
        );
        let id = KindId {
            revision: topology.revision,
            index: index(topology.kinds.len()),
        };
        topology.kinds.push(Kind {
            id,
            executor: self.executor,
            native,
            name: report.name.clone(),
            reach: report.reach,
            memory: report.memory,
            paths: paths.iter().map(|path| self.paths[path.0]).collect(),
        });
        self.kinds.push(id);
        OwnKind(self.kinds.len() - 1)
    }

    /// A buffer of `contract` is allocated from `kinds`, in order, and so
    /// along their paths, each once.
    pub(crate) fn place(&mut self, contract: Contract, kinds: &[OwnKind]) {
        let topology = &mut self.builder.topology;
        let kinds = kinds
            .iter()
            .map(|kind| self.kinds[kind.0])
            .collect::<Vec<_>>();
        let mut paths = Vec::new();
        for kind in &kinds {
            for path in &topology.kinds[kind.index as usize].paths {
                if !paths.contains(path) {
                    paths.push(*path);
                }
            }
        }
        topology.executors[self.executor.index as usize].placed[contract as usize] = Placed { kinds, paths };
    }

    pub(crate) fn id(&self) -> ExecutorId {
        self.executor
    }
}

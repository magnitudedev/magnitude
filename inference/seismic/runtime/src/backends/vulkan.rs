//! Vulkan device storage, driver watchdog limits and SPIR-V formation.

use crate::devices::OpenError;
use crate::memory::DeviceStores;
use crate::storage::{self, Allocation, AllocationLimits, Storage};
use seismic_native_target::errors::{ExecutionError, TargetError};
use seismic_native_target::invocation::DeviceIdentity;
use seismic_topology::Executor;
use std::any::Any;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, OnceLock};

/// Largest alignment an allocation may request; the block allocator admits
/// any power of two up to its block size.
const MAX_ALLOCATION_ALIGNMENT: u64 = 4096;

/// An opened Vulkan device: the service, its facts, and the stores its
/// storage kinds lie in.
pub(crate) struct VulkanOpened {
    identity: DeviceIdentity,
    service: seismic_vulkan::Device,
    memory: Arc<DeviceStores>,
    /// Per-device observations. Pipeline handles and timings are device-local.
    pub(crate) watchdog: Option<Arc<LaunchCosts<WatchdogKey>>>,
}

impl VulkanOpened {
    pub(super) fn open(
        uuid: [u8; 16],
        info: &Executor,
        memory: Arc<DeviceStores>,
        probed: &seismic_vulkan::Probed,
    ) -> Result<Self, OpenError> {
        let stores = seismic_vulkan::MemoryStores {
            // The store of every kind the device's placements allocate in.
            kinds: memory.kind_stores(),
            host: memory.host_store(),
        };
        let service = seismic_vulkan::Device::open(uuid, stores, probed).map_err(|error| match error {
            seismic_vulkan::OpenError::Missing => OpenError::IdentityChanged(info.selector()),
            busy @ seismic_vulkan::OpenError::Busy(_) => {
                OpenError::Backend(TargetError::DeviceBusy(busy.to_string()))
            }
            lost @ seismic_vulkan::OpenError::DeviceLost(_) => {
                OpenError::Backend(TargetError::DeviceLost(lost.to_string()))
            }
            other => OpenError::Backend(TargetError::DeviceUnavailable(other.to_string())),
        })?;
        Ok(Self {
            identity: storage::fresh_device_identity(),
            service,
            memory,
            watchdog: WatchdogBudget::current()
                .submission_seconds
                .map(|_| Arc::new(LaunchCosts::default())),
        })
    }

    pub(crate) fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    pub(crate) fn service(&self) -> &seismic_vulkan::Device {
        &self.service
    }

    /// A buffer charged as `charge` says, landing on the first of its kinds
    /// with room, ordered by
    /// `access`'s hazard domain where given; it lies along the path of the
    /// kind it landed in ([`seismic_vulkan::Buffer::kind`]).
    pub(crate) fn allocate_contract(
        &self,
        charge: crate::memory::AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<storage::AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let crate::memory::AllocationCharge { entry, kinds } = charge;
        storage::allocate_in(
            self.allocation_limits(),
            &self.memory,
            bytes,
            alignment,
            access,
            || {
                let buffer = self.service.allocate_kinds(kinds, bytes, alignment, entry)?;
                let kind = buffer.kind();
                let storage: Box<dyn Storage> = Box::new(VulkanStorage {
                    service: self.service.clone(),
                    buffer: Arc::new(buffer),
                });
                Ok((kind, storage))
            },
        )
    }

    /// One block of a granule pool, one memory object on the first kind of
    /// `kinds` with room and the buffer bound to it, lying along the landed
    /// kind's path (`driver::Opened::allocate_block`).
    pub(crate) fn allocate_block(
        &self,
        kinds: &[u32],
        bytes: u64,
        entry: &Arc<dyn crate::memory::Entry>,
        access: Arc<storage::AccessGroup>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        self.allocation_limits().admit_bytes(bytes)?;
        let buffer = self.service.allocate_block_kinds(kinds, bytes, entry, fill)?;
        let kind = buffer.kind();
        Ok(Allocation::new_in(
            storage::fresh_allocation_identity(),
            bytes,
            self.memory.path_of(kind),
            Box::new(VulkanStorage {
                service: self.service.clone(),
                buffer: Arc::new(buffer),
            }),
            Some(access),
        ))
    }

    fn allocation_limits(&self) -> AllocationLimits {
        AllocationLimits {
            max_allocation_bytes: self.service.info().limits.max_allocation_bytes,
            max_allocation_alignment: MAX_ALLOCATION_ALIGNMENT,
        }
    }
}

/// Storage of one buffer.
struct VulkanStorage {
    service: seismic_vulkan::Device,
    buffer: Arc<seismic_vulkan::Buffer>,
}

impl Storage for VulkanStorage {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        self.service.read(&self.buffer, offset, into)
    }
    fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        self.service.write(&self.buffer, offset, bytes)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn host_address(&self) -> Option<std::ptr::NonNull<u8>> {
        self.buffer.host_address()
    }
}

/// The device address of byte `offset` of a Vulkan allocation.
pub(crate) fn vulkan_address(allocation: &Allocation, offset: u64) -> u64 {
    vulkan_buffer(allocation).address() + offset
}

/// Byte `offset` of a Vulkan allocation as a transfer reaches it.
pub(crate) fn vulkan_transfer_end(
    allocation: &Allocation,
    offset: u64,
) -> seismic_vulkan::transfer::TransferEnd<'_> {
    seismic_vulkan::transfer::TransferEnd(vulkan_buffer(allocation), offset)
}

/// The Vulkan buffer of an allocation of a Vulkan device.
pub(crate) fn vulkan_buffer(allocation: &Allocation) -> &seismic_vulkan::Buffer {
    &allocation
        .storage()
        .as_any()
        .downcast_ref::<VulkanStorage>()
        .unwrap_or_else(|| {
            panic!("Tensor allocation backend invariant violated after successful WrongDevice validation")
        })
        .buffer
}

/// The stores a test opens a device of `info` with: one unbounded store
/// for every kind and the host.
#[cfg(test)]
pub(crate) fn test_stores(info: &seismic_vulkan::DeviceInfo) -> seismic_vulkan::MemoryStores {
    let store: Arc<dyn crate::memory::Store> = Arc::new(seismic_memory::entry::Tally::unbounded(
        seismic_topology::StoreIdentity::HostRam,
    ));
    let kinds = (0..info.memory.types.len() as u32)
        .map(|kind| (kind, store.clone()))
        .collect();
    seismic_vulkan::MemoryStores { kinds, host: store }
}

/// Direct SPIR-V 1.5/1.6 toolchain for Seismic compiler outputs on Vulkan,
/// forming validated SPIR-V modules into [`seismic_vulkan::formation::DirectModule`]
/// through [`crate::formation::ProgramFormer`].
pub(crate) struct VulkanSpirvToolchain {
    device: seismic_vulkan::Device,
    identity: seismic_native_target::ToolchainIdentity,
}

impl VulkanSpirvToolchain {
    pub(crate) fn new(device: seismic_vulkan::Device) -> Self {
        let material = format!(
            "vulkan-spirv;{};{}",
            crate::compile_cache::SEISMIC_COMPILER_BUILD_ID,
            seismic_vulkan::formation::identity(&device),
        );
        let identity = seismic_native_target::ToolchainIdentity {
            namespace: "vulkan-spirv",
            material,
            stored: format!(
                "build {};spirv-pipelines",
                seismic_vulkan::toolchain::FORMATION_BUILD
            ),
        };
        Self { device, identity }
    }
}

impl seismic_native_target::Toolchain for VulkanSpirvToolchain {
    type Artifact = seismic_vulkan::toolchain::SpirvPipelines;
    type Program = seismic_vulkan::formation::DirectModule;
    type Pending = seismic_vulkan::toolchain::SpirvPipelines;

    fn identity(&self) -> &seismic_native_target::ToolchainIdentity {
        &self.identity
    }

    fn compile(
        &self,
        source: &seismic_native_target::ProgramSource,
    ) -> Result<
        (
            seismic_vulkan::toolchain::SpirvPipelines,
            seismic_vulkan::formation::DirectModule,
        ),
        seismic_native_target::NativeCompilationError,
    > {
        let (words, subgroup_mode) = crate::compile_bridge::lookup_spirv_module(&source.text)
            .map_err(|detail| {
                seismic_native_target::NativeCompilationError::MalformedToolchainOutput(detail)
            })?;
        let reads_subgroups = seismic_vulkan::direct_module::spirv_reads_subgroups(&words)?;
        let entries = source
            .entries
            .iter()
            .map(|entry| seismic_vulkan::direct_module::DirectSpirvEntry {
                words: words.as_ref(),
                entry,
                reads_subgroups,
                subgroup_mode,
            })
            .collect::<Vec<_>>();
        let (program, pipelines) =
            seismic_vulkan::formation::DirectModule::compile_entries(&self.device, &entries)?;
        let artifact = seismic_vulkan::toolchain::SpirvPipelines::new(&entries, pipelines);
        Ok((artifact, program))
    }

    fn artifact(
        &self,
        pending: seismic_vulkan::toolchain::SpirvPipelines,
    ) -> Result<Vec<u8>, seismic_native_target::NativeCompilationError> {
        Ok(pending.encode())
    }

    fn load(
        &self,
        artifact: &seismic_vulkan::toolchain::SpirvPipelines,
        entries: &[seismic_native_target::ProgramEntry],
    ) -> Result<seismic_vulkan::formation::DirectModule, seismic_native_target::Declined> {
        artifact.load(&self.device, entries)
    }

    fn statistics(
        program: &seismic_vulkan::formation::DirectModule,
        entry: usize,
    ) -> &[seismic_native_target::ProgramStatistic] {
        program.statistics(entry)
    }
}

/// Queue-submission slicing budget derived from the OS/driver GPU watchdog
/// timeout (`None` when the host/driver has no watchdog, e.g. headless compute
/// GPUs with `amdgpu.lockup_timeout=0`, so whole graphs submit without
/// artificial slicing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WatchdogBudget {
    /// Target device time per queue submission (`None` = unbounded).
    pub(crate) submission_seconds: Option<f64>,
    /// Upper bound before a recorded division is re-divided (`None` = unbounded).
    pub(crate) division_limit_seconds: Option<f64>,
}

impl WatchdogBudget {
    /// Headless / watchdog-disabled budget: never splits measured launches
    /// artificially and never re-divides recorded graphs on time alone.
    pub(crate) const fn unbounded() -> Self {
        Self {
            submission_seconds: None,
            division_limit_seconds: None,
        }
    }

    /// Derive submission target (`timeout / 20`, 5% safety margin) and
    /// re-division limit (`timeout / 5`, 20% safety margin) from a finite
    /// OS/driver watchdog timeout in seconds (e.g. 2.0 s WDDM TDR -> 0.1 s / 0.4 s;
    /// 10.0 s Linux amdgpu -> 0.5 s / 2.0 s). Returns [`Self::unbounded`] when
    /// `timeout_s <= 0.0` or non-finite.
    pub(crate) fn from_watchdog_seconds(timeout_s: f64) -> Self {
        if !timeout_s.is_finite() || timeout_s <= 0.0 {
            return Self::unbounded();
        }
        Self {
            submission_seconds: Some(timeout_s / 20.0),
            division_limit_seconds: Some(timeout_s / 5.0),
        }
    }

    /// Process-wide detected OS/driver watchdog budget (queried once).
    pub(crate) fn current() -> Self {
        static BUDGET: OnceLock<WatchdogBudget> = OnceLock::new();
        *BUDGET.get_or_init(Self::detect)
    }

    /// Derive a watchdog budget from Linux
    /// `/sys/module/amdgpu/parameters/lockup_timeout`.
    ///
    /// Explicitly disabled (`0` or `0,0,...`) yields [`Self::unbounded`];
    /// empty or unparseable sysfs values retain a conservative finite watchdog
    /// budget because Linux `amdgpu_device.c` keeps finite scheduler timeout
    /// defaults when `lockup_timeout` is empty/unspecified.
    fn from_amdgpu_lockup_timeout(raw: &str) -> Self {
        match parse_amdgpu_lockup_timeout(raw) {
            AmdgpuLockupTimeout::FiniteSeconds(timeout_s) => Self::from_watchdog_seconds(timeout_s),
            AmdgpuLockupTimeout::Disabled => Self::unbounded(),
            AmdgpuLockupTimeout::Unspecified => Self::from_watchdog_seconds(2.0),
        }
    }

    fn detect() -> Self {
        #[cfg(target_os = "linux")]
        {
            // Check Linux amdgpu kernel module watchdog (`lockup_timeout`, ms;
            // 0 = disabled/unbounded, empty = kernel default finite timeout,
            // comma-separated per ring).
            if let Ok(raw) = std::fs::read_to_string("/sys/module/amdgpu/parameters/lockup_timeout") {
                return Self::from_amdgpu_lockup_timeout(&raw);
            }
            // Check if any DRM connector is actively connected to a display.
            // Headless Linux compute nodes without a display watchdog need no
            // artificial submission slicing.
            if !linux_has_connected_drm_display() {
                return Self::unbounded();
            }
            // Conservative 2.0 s fallback when a display-attached DRM driver
            // does not expose a sysfs lockup timeout.
            Self::from_watchdog_seconds(2.0)
        }
        #[cfg(target_os = "windows")]
        {
            // Windows WDDM TDR default is 2.0 s unless overridden in registry.
            Self::from_watchdog_seconds(2.0)
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            Self::from_watchdog_seconds(2.0)
        }
    }
}

/// Parsed state of Linux `/sys/module/amdgpu/parameters/lockup_timeout`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum AmdgpuLockupTimeout {
    /// Minimum explicit positive ring timeout, in seconds.
    FiniteSeconds(f64),
    /// Explicitly disabled (`0` or `0,0,...` across all specified rings).
    Disabled,
    /// Empty or unparseable sysfs value (kernel retains finite defaults).
    Unspecified,
}

/// Parse Linux `/sys/module/amdgpu/parameters/lockup_timeout` (milliseconds,
/// optionally comma-separated across `non-compute,gfx,compute,sdma` rings).
/// Distinguishes explicitly disabled (`0`) from empty/unparseable input so
/// empty sysfs defaults never resolve to unbounded.
fn parse_amdgpu_lockup_timeout(raw: &str) -> AmdgpuLockupTimeout {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return AmdgpuLockupTimeout::Unspecified;
    }
    let mut min_ms: Option<u64> = None;
    let mut saw_zero = false;
    let mut saw_invalid = false;
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            saw_invalid = true;
            continue;
        }
        match token.parse::<u64>() {
            Ok(0) => saw_zero = true,
            Ok(ms) => min_ms = Some(min_ms.map_or(ms, |cur| cur.min(ms))),
            Err(_) => saw_invalid = true,
        }
    }
    if let Some(ms) = min_ms {
        AmdgpuLockupTimeout::FiniteSeconds(ms as f64 / 1000.0)
    } else if saw_zero && !saw_invalid {
        AmdgpuLockupTimeout::Disabled
    } else {
        AmdgpuLockupTimeout::Unspecified
    }
}

#[cfg(target_os = "linux")]
fn linux_has_connected_drm_display() -> bool {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return false;
    };
    for entry in entries.flatten() {
        let status = entry.path().join("status");
        if let Ok(text) = std::fs::read_to_string(status) {
            if text.trim() == "connected" {
                return true;
            }
        }
    }
    false
}

/// Count in first-use order, without a quadratic scan of a large captured step.
pub(crate) fn counted<K: Copy + Eq + Hash>(launches: &[K]) -> Vec<(K, u32)> {
    if let [only] = launches {
        return vec![(*only, 1)];
    }
    let mut index = HashMap::new();
    let mut kinds = Vec::new();
    for &kind in launches {
        let ordinal = *index.entry(kind).or_insert_with(|| {
            kinds.push((kind, 0u32));
            kinds.len() - 1
        });
        kinds[ordinal].1 += 1;
    }
    kinds
}

/// A driver can reuse a raw pipeline handle after hot reload. Key measurements
/// by the formed artifact and entry so a short-lived shader cannot lend its
/// estimate to different code that later happens to receive the same handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WatchdogKey {
    base: [u32; 3],
    artifact: [u8; 64],
    function: usize,
    groups: [u64; 3],
    indirect: bool,
}

impl WatchdogKey {
    pub(crate) fn new(
        artifact: &seismic_native_target::ArtifactKey,
        function: usize,
        groups: [u64; 3],
        indirect: bool,
        base: [u32; 3],
    ) -> Self {
        Self {
            artifact: artifact
                .as_str()
                .as_bytes()
                .try_into()
                .expect("artifact keys are SHA-256 hex"),
            function,
            groups,
            indirect,
            base,
        }
    }
}

/// Accumulates a contiguous range of launches. Unknown durations stand alone
/// so their first measurement never includes a different launch's work.
#[derive(Default)]
pub(crate) struct SubmissionWindow {
    seconds: Option<f64>,
    count: usize,
}

impl SubmissionWindow {
    pub(crate) fn accepts(&self, next: Option<f64>, limit: Option<f64>) -> bool {
        self.count == 0 || fits_submission_within(self.seconds, next, limit)
    }

    pub(crate) fn include(&mut self, next: Option<f64>) {
        self.seconds = if self.count == 0 {
            next
        } else {
            self.seconds.zip(next).map(|(total, next)| total + next)
        };
        self.count += 1;
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }

    pub(crate) fn seconds(&self) -> Option<f64> {
        self.seconds
    }
}

/// Measured device time per launch kind, learned from completed queue
/// submissions.
pub(crate) struct LaunchCosts<K> {
    seconds: Mutex<HashMap<K, f64>>,
    /// Estimated device time queued in unmeasured batches since the last
    /// measured one ([`Self::measures`]).
    unmeasured: Mutex<f64>,
}

impl<K> Default for LaunchCosts<K> {
    fn default() -> Self {
        Self {
            seconds: Mutex::new(HashMap::new()),
            unmeasured: Mutex::new(0.0),
        }
    }
}

impl<K: Copy + Eq + Hash> LaunchCosts<K> {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<K, f64>> {
        self.seconds.lock().expect("launch cost lock is never poisoned")
    }

    #[cfg(test)]
    fn estimates(&self, launches: &[K]) -> Vec<Option<f64>> {
        let seconds = self.lock();
        launches
            .iter()
            .map(|launch| seconds.get(launch).copied())
            .collect()
    }

    /// Whether a batch whose first part is estimated at `estimate` writes
    /// its timestamps: where its kinds are unmeasured (`None`), and
    /// otherwise once a submission budget of estimated work has gone
    /// unmeasured since the last, so every kind's estimate is relearned
    /// within that much of its work (a launch whose time grows, attention
    /// over a lengthening history, is caught before a submission formed by
    /// it could reach a watchdog) at a measured batch's cost (two
    /// timestamps and a query reset, about 5 µs on an RTX 3090) per
    /// submission budget of device work.
    pub(crate) fn measures(&self, estimate: Option<f64>) -> bool {
        self.measures_within(estimate, WatchdogBudget::current().submission_seconds)
    }

    fn measures_within(&self, estimate: Option<f64>, limit: Option<f64>) -> bool {
        let Some(estimate) = estimate else {
            return true;
        };
        let Some(limit) = limit else {
            return false;
        };
        let mut unmeasured = self
            .unmeasured
            .lock()
            .expect("launch cost lock is never poisoned");
        *unmeasured += estimate;
        if *unmeasured >= limit {
            *unmeasured = 0.0;
            return true;
        }
        false
    }

    /// A part of `estimate` joined an unmeasured batch: its work goes
    /// unmeasured too ([`Self::measures`]).
    pub(crate) fn accrue(&self, estimate: f64) {
        *self
            .unmeasured
            .lock()
            .expect("launch cost lock is never poisoned") += estimate;
    }

    /// The estimated time of one launch of kind `kind`, if measured.
    pub(crate) fn estimate_one(&self, kind: K) -> Option<f64> {
        self.lock().get(&kind).copied()
    }

    /// The estimated time of launches counted by kind; `None` when a kind
    /// has not been measured.
    pub(crate) fn estimate(&self, kinds: &[(K, u32)]) -> Option<f64> {
        let seconds = self.lock();
        sum(&seconds, kinds)
    }

    /// Learn from a completed queue submission that ran `kinds` in
    /// `measured` seconds: the estimates of its kinds are scaled to sum to
    /// it, and unmeasured kinds take an equal share per launch.
    pub(crate) fn observe(&self, kinds: &[(K, u32)], measured: f64) {
        // An interval below timestamp resolution cannot authorize a larger
        // grid or a zero-cost submission. Keep polling it as a cold launch.
        if kinds.is_empty() || !measured.is_finite() || measured <= 0.0 {
            return;
        }
        let mut seconds = self.lock();
        match sum(&seconds, kinds) {
            Some(estimated) if estimated > 0.0 => {
                // Keep a monotonic upper bound per launch kind for watchdog
                // slicing: launches with data-dependent work (attention over
                // growing KV length `T`, early-returning `repeat` rounds, or
                // indirect MoE grids) must never have their safety estimate
                // collapsed by an empty round or short-context call.
                if measured > estimated {
                    let scale = measured / estimated;
                    for (kind, _) in kinds {
                        if let Some(value) = seconds.get_mut(kind) {
                            *value *= scale;
                        }
                    }
                }
            }
            _ => {
                let launches = kinds.iter().map(|(_, count)| *count as f64).sum::<f64>();
                for (kind, _) in kinds {
                    let share = measured / launches;
                    let value = seconds.entry(*kind).or_insert(share);
                    if *value <= 0.0 {
                        *value = share;
                    }
                }
            }
        }
    }
}

fn sum<K: Eq + Hash>(seconds: &HashMap<K, f64>, kinds: &[(K, u32)]) -> Option<f64> {
    kinds.iter().try_fold(0.0, |total, (kind, count)| {
        seconds.get(kind).map(|value| total + value * f64::from(*count))
    })
}

fn fits_submission_within(queued: Option<f64>, estimate: Option<f64>, limit: Option<f64>) -> bool {
    match (queued, estimate) {
        (Some(queued), Some(estimate)) => limit.is_none_or(|limit| queued + estimate <= limit),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;

    fn divide(estimates: &[Option<f64>], limit: Option<f64>) -> Vec<Range<usize>> {
        let mut window = SubmissionWindow::default();
        let mut ranges = Vec::new();
        for (index, &estimate) in estimates.iter().enumerate() {
            if !window.accepts(estimate, limit) {
                ranges.push(index - window.count()..index);
                window = SubmissionWindow::default();
            }
            window.include(estimate);
        }
        if window.count() != 0 {
            ranges.push(estimates.len() - window.count()..estimates.len());
        }
        ranges
    }

    /// A batch is measured where its kinds are unmeasured, and otherwise
    /// once a submission's worth of estimated work went unmeasured, joined
    /// parts' work counted with the opening part's.
    #[test]
    fn a_batch_is_measured_once_a_submissions_worth_of_work_went_unmeasured() {
        let costs = LaunchCosts::<u32>::default();
        assert!(costs.measures(None), "unmeasured kinds are measured");
        assert!(!costs.measures_within(Some(0.04), Some(0.1)));
        costs.accrue(0.04);
        assert!(
            costs.measures_within(Some(0.03), Some(0.1)),
            "0.11 s went unmeasured"
        );
        assert!(
            !costs.measures_within(Some(0.05), Some(0.1)),
            "the count starts again"
        );
        assert!(
            !costs.measures_within(Some(5.0), None),
            "unbounded headless budget does not force re-measurement"
        );
    }

    #[test]
    fn unmeasured_launches_are_divided_alone() {
        assert_eq!(divide(&[None, None, None], Some(0.1)), vec![0..1, 1..2, 2..3]);
        assert_eq!(
            divide(&[Some(0.01), None, Some(0.01), Some(0.01)], Some(0.1)),
            vec![0..1, 1..2, 2..4]
        );
    }

    #[test]
    fn measured_launches_are_grouped_within_the_budget() {
        assert_eq!(divide(&[Some(0.001); 50], Some(0.1)), vec![0..50]);
        assert_eq!(
            divide(&[Some(0.04), Some(0.04), Some(0.04), Some(0.04)], Some(0.1)),
            vec![0..2, 2..4]
        );
        // A launch beyond the budget stands alone.
        assert_eq!(
            divide(&[Some(0.01), Some(0.5), Some(0.01)], Some(0.1)),
            vec![0..1, 1..2, 2..3]
        );
        // Measured repeat rounds coalesce within the watchdog budget instead of
        // forcing a separate queue submission per microsecond round, and still
        // split whenever accumulated estimated time exceeds the watchdog budget
        // or when a round is unmeasured.
        assert_eq!(
            divide(
                &[Some(0.001), Some(0.001), Some(0.001), Some(0.001), Some(0.001)],
                Some(0.1)
            ),
            vec![0..5]
        );
        assert!(divide(&[], Some(0.1)).is_empty());
        // Unbounded headless compute budget never splits measured launches.
        assert_eq!(divide(&[Some(0.5), Some(0.5), Some(0.5)], None), vec![0..3]);
    }

    #[test]
    fn watchdog_budget_scales_with_driver_timeout_and_supports_headless_unbounded() {
        let tdr = WatchdogBudget::from_watchdog_seconds(2.0);
        assert_eq!(tdr.submission_seconds, Some(0.1));
        assert_eq!(tdr.division_limit_seconds, Some(0.4));

        let amdgpu = WatchdogBudget::from_watchdog_seconds(10.0);
        assert_eq!(amdgpu.submission_seconds, Some(0.5));
        assert_eq!(amdgpu.division_limit_seconds, Some(2.0));

        let unbounded = WatchdogBudget::unbounded();
        assert_eq!(unbounded.submission_seconds, None);
        assert_eq!(unbounded.division_limit_seconds, None);
        assert_eq!(WatchdogBudget::from_watchdog_seconds(0.0), unbounded);

        assert_eq!(
            parse_amdgpu_lockup_timeout("10000\n"),
            AmdgpuLockupTimeout::FiniteSeconds(10.0)
        );
        assert_eq!(parse_amdgpu_lockup_timeout("0\n"), AmdgpuLockupTimeout::Disabled);
        assert_eq!(
            parse_amdgpu_lockup_timeout("10000,10000,10000,5000"),
            AmdgpuLockupTimeout::FiniteSeconds(5.0)
        );
        assert_eq!(
            parse_amdgpu_lockup_timeout("0,0,0,0"),
            AmdgpuLockupTimeout::Disabled
        );
        assert_eq!(parse_amdgpu_lockup_timeout(""), AmdgpuLockupTimeout::Unspecified);
        assert_eq!(
            parse_amdgpu_lockup_timeout("\n"),
            AmdgpuLockupTimeout::Unspecified
        );
        assert_eq!(
            parse_amdgpu_lockup_timeout(" , "),
            AmdgpuLockupTimeout::Unspecified
        );
        assert_eq!(
            parse_amdgpu_lockup_timeout("0,bogus"),
            AmdgpuLockupTimeout::Unspecified
        );

        // Empty/unspecified amdgpu lockup_timeout retains a safe finite budget
        // and still splits long repeated submissions instead of coalescing
        // past the kernel scheduler watchdog.
        let empty_budget = WatchdogBudget::from_amdgpu_lockup_timeout("");
        assert_eq!(empty_budget, tdr);
        assert_eq!(
            divide(
                &[Some(0.06), Some(0.06), Some(0.06), Some(0.06)],
                empty_budget.submission_seconds
            ),
            vec![0..1, 1..2, 2..3, 3..4]
        );
        assert_eq!(
            divide(
                &[Some(0.04), Some(0.04), Some(0.04), Some(0.04)],
                empty_budget.submission_seconds
            ),
            vec![0..2, 2..4]
        );
        assert_eq!(WatchdogBudget::from_amdgpu_lockup_timeout("0\n"), unbounded);
    }

    #[test]
    fn costs_learn_unmeasured_kinds_and_scale_measured_ones() {
        let costs = LaunchCosts::<u32>::default();
        assert_eq!(costs.estimate(&[(1, 1)]), None);
        costs.observe(&[(1, 1)], 0.02);
        costs.observe(&[(2, 1)], 0.01);
        assert_eq!(costs.estimates(&[1, 2, 3]), vec![Some(0.02), Some(0.01), None]);
        // Four launches of kind 1 and two of kind 2 estimated 0.1 s took
        // 0.2 s: both kinds double.
        costs.observe(&[(1, 4), (2, 2)], 0.2);
        let estimate = costs.estimate(&[(1, 1), (2, 1)]).expect("both measured");
        assert!((estimate - 0.06).abs() < 1e-12);
        // Repeated launches of one kind share the measured time.
        costs.observe(&[(3, 4)], 0.08);
        assert!((costs.estimate(&[(3, 1)]).expect("measured") - 0.02).abs() < 1e-12);
        // An early-returning repeat round or short-context call never shrinks
        // an existing watchdog safety bound.
        costs.observe(&[(3, 1)], 0.00001);
        assert!((costs.estimate(&[(3, 1)]).expect("measured") - 0.02).abs() < 1e-12);
    }

    #[test]
    fn counted_kinds_keep_first_use_order() {
        assert_eq!(counted(&[3, 1, 3, 3, 2, 1]), vec![(3, 3), (1, 2), (2, 1)]);
    }

    #[test]
    fn fits_submission_splits_unmeasured_and_over_budget_launches() {
        let costs = LaunchCosts::<u32>::default();
        costs.observe(&[(1, 1)], 0.);
        assert_eq!(costs.estimate_one(1), None);
        assert!(!fits_submission_within(Some(0.01), None, Some(0.1)));
        assert!(!fits_submission_within(None, Some(0.01), Some(0.1)));
        assert!(!fits_submission_within(None, None, Some(0.1)));
        costs.observe(&[(1, 1)], 0.04);
        assert_eq!(costs.estimate_one(1), Some(0.04));
        assert!(fits_submission_within(
            Some(0.04),
            costs.estimate_one(1),
            Some(0.1)
        ));
        assert!(!fits_submission_within(
            Some(0.08),
            costs.estimate_one(1),
            Some(0.1)
        ));
        // Unbounded headless budget admits any two measured launches together.
        assert!(fits_submission_within(Some(5.0), costs.estimate_one(1), None));
        assert!(!fits_submission_within(Some(5.0), None, None));
    }

    #[test]
    fn repeating_cost_key_isolates_single_round_from_multi_round_estimates() {
        let costs = LaunchCosts::<(u64, bool)>::default();
        let single = (1u64, false);
        let repeating = (1u64, true);
        // A fast single-round call (e.g. m512-c0) must not populate the cost
        // estimate for multi-round calls sharing the same pipeline and grid.
        costs.observe(&[(single, 1)], 0.002);
        assert_eq!(costs.estimate_one(single), Some(0.002));
        assert_eq!(costs.estimate_one(repeating), None);
        assert!(!fits_submission_within(
            Some(0.002),
            costs.estimate_one(repeating),
            Some(0.1)
        ));
    }
}

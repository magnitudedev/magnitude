//! CUDA device service, event pool, and memory management for the direct native route.

use crate::blocks::Blocks;
use crate::buffer::Buffer;
use crate::driver::{Context, Driver, DriverError, Event, HostMapped, Stream};
use seismic_memory::entry::{Entry, Store};
use seismic_native_target::errors::{ExecutionError, RefusalReading, TargetError};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Exclusive guard proving no host-gated `WAIT_VALUE_32` flight is active on
/// the CUDA device for its lifetime ([`Device::drain_host_gated_flights`],
/// [`Device::try_drain_host_gated_flights`]).
pub struct HostGatedDrainGuard<'a>(#[allow(dead_code)] crate::driver::ChangingMemoryGuard<'a>);

/// Per-device pool of completed CUDA [`Event`] handles, eliminating per-submission
/// and per-transfer `cuEventCreate`/`cuEventDestroy_v2` driver calls on hot decode
/// and DMA paths (those calls take `libcuda`'s context `pthread_rwlock_wrlock`,
/// which deadlocks if a compute-stream `cuGraphLaunch` is waiting behind a
/// host-gated `WAIT_VALUE_32` flight).
///
/// Only events whose recorded stream work has already completed (or events that
/// were never recorded) are returned to a ready list; events dropped while still
/// in flight or while a host-gated flight is active are deferred until safe.
pub(crate) struct EventPool {
    /// Timed events (`CU_EVENT_BLOCKING_SYNC`) for observed/timed batches.
    timed: Mutex<Vec<Event>>,
    /// Sync-only events (`CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING`)
    /// for unobserved production batches.
    sync: Mutex<Vec<Event>>,
    /// Non-blocking stream-ordering events (`CU_EVENT_DISABLE_TIMING`) for
    /// `TransferQueue::copy_after_events` / `TransferSync`.
    stream_sync: Mutex<StreamSyncPool>,
    /// Overflow events whose destruction (`cuEventDestroy_v2`) was deferred
    /// because a host-gated `WAIT_VALUE_32` flight was active on the device.
    deferred_destroy: Mutex<Vec<Event>>,
}

#[derive(Default)]
struct StreamSyncPool {
    /// Idle events ready for immediate reuse without any CUDA driver call.
    ready: Vec<Event>,
    /// Dropped `PooledEvent`s whose recorded transfer had not yet completed
    /// when dropped; reclaimed once `cuEventQuery` reports complete.
    in_flight: Vec<Event>,
}

/// Upper bound on idle pooled events per kind so a burst never hoards handles.
const MAX_POOLED_EVENTS: usize = 512;

/// Number of `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING` events
/// pre-warmed at device open for unobserved compute submissions (large enough
/// that 40–80+ layer models with pipelined step overlap never call
/// `cuEventCreate` while a host-gated `WAIT_VALUE_32` flight is active).
const PREWARM_SYNC_EVENTS: usize = 256;

/// Number of `CU_EVENT_DISABLE_TIMING` events pre-warmed at device open for
/// `TransferQueue` / `TransferSync` batches and host-gated flight tracking.
const PREWARM_STREAM_SYNC_EVENTS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PooledEventKind {
    Timed,
    Sync,
    StreamSync,
}

/// A pooled CUDA [`Event`] returned automatically to its owning [`EventPool`]
/// on drop without invoking `cuEventDestroy_v2` on hot or host-gated paths.
///
/// Wrapped in `Arc<PooledEvent>` whenever shared across streams via
/// `cuStreamWaitEvent`, so the underlying `CUevent` handle cannot return to
/// [`EventPool`] (and be re-recorded by another stream) until BOTH its
/// producer submission AND every waiting stream submission have completed.
pub struct PooledEvent {
    event: Option<Event>,
    pool: Arc<EventPool>,
    kind: PooledEventKind,
    recycle: AtomicBool,
}

impl PooledEvent {
    /// Prevent this event from being returned to the pool on drop (e.g. when
    /// its producing submission failed to synchronize on drop or faulted).
    pub(crate) fn disable_recycle(&self) {
        self.recycle.store(false, Ordering::Relaxed);
    }
}

impl std::ops::Deref for PooledEvent {
    type Target = Event;

    fn deref(&self) -> &Self::Target {
        self.event
            .as_ref()
            .expect("PooledEvent holds its Event until Drop")
    }
}

impl Drop for PooledEvent {
    fn drop(&mut self) {
        if let Some(event) = self.event.take() {
            if !self.recycle.load(Ordering::Relaxed) {
                self.pool.defer_or_drop(event);
                return;
            }
            match self.kind {
                PooledEventKind::Timed => self.pool.release_timed(event),
                PooledEventKind::Sync => self.pool.release_sync(event),
                PooledEventKind::StreamSync => self.pool.release_stream_sync(event),
            }
        }
    }
}

impl EventPool {
    pub(crate) fn new(context: &Arc<Context>) -> Result<Self, DriverError> {
        let mut sync = Vec::with_capacity(PREWARM_SYNC_EVENTS);
        for _ in 0..PREWARM_SYNC_EVENTS {
            sync.push(Event::blocking_sync_only(context)?);
        }
        let mut ready = Vec::with_capacity(PREWARM_STREAM_SYNC_EVENTS);
        for _ in 0..PREWARM_STREAM_SYNC_EVENTS {
            ready.push(Event::sync_only(context)?);
        }
        Ok(Self {
            timed: Mutex::new(Vec::new()),
            sync: Mutex::new(sync),
            stream_sync: Mutex::new(StreamSyncPool {
                ready,
                in_flight: Vec::new(),
            }),
            deferred_destroy: Mutex::new(Vec::new()),
        })
    }

    fn defer_or_drop(&self, event: Event) {
        if event.context().has_active_host_gated_flight() {
            self.deferred_destroy
                .lock()
                .expect("CUDA deferred event destroy lock")
                .push(event);
        } else {
            let drained = {
                let mut deferred = self
                    .deferred_destroy
                    .lock()
                    .expect("CUDA deferred event destroy lock");
                if deferred.is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut *deferred)
                }
            };
            drop(event);
            drop(drained);
        }
    }

    fn drain_deferred_if_safe(&self, context: &Context) {
        if context.has_active_host_gated_flight() {
            return;
        }
        let drained = {
            let mut deferred = self
                .deferred_destroy
                .lock()
                .expect("CUDA deferred event destroy lock");
            if deferred.is_empty() {
                return;
            }
            std::mem::take(&mut *deferred)
        };
        drop(drained);
    }

    pub(crate) fn acquire_timed(&self, context: &Arc<Context>) -> Result<Event, DriverError> {
        if let Some(event) = self.timed.lock().expect("CUDA timed event pool lock").pop() {
            return Ok(event);
        }
        Event::new(context)
    }

    pub(crate) fn acquire_sync(&self, context: &Arc<Context>) -> Result<Event, DriverError> {
        if let Some(event) = self.sync.lock().expect("CUDA sync event pool lock").pop() {
            return Ok(event);
        }
        Event::blocking_sync_only(context)
    }

    pub(crate) fn acquire_timed_pooled(
        self: &Arc<Self>,
        context: &Arc<Context>,
    ) -> Result<PooledEvent, DriverError> {
        let event = self.acquire_timed(context)?;
        Ok(PooledEvent {
            event: Some(event),
            pool: Arc::clone(self),
            kind: PooledEventKind::Timed,
            recycle: AtomicBool::new(true),
        })
    }

    pub(crate) fn acquire_sync_pooled(
        self: &Arc<Self>,
        context: &Arc<Context>,
    ) -> Result<PooledEvent, DriverError> {
        let event = self.acquire_sync(context)?;
        Ok(PooledEvent {
            event: Some(event),
            pool: Arc::clone(self),
            kind: PooledEventKind::Sync,
            recycle: AtomicBool::new(true),
        })
    }

    pub(crate) fn acquire_stream_sync(
        self: &Arc<Self>,
        context: &Arc<Context>,
    ) -> Result<PooledEvent, DriverError> {
        let mut reclaimed: Option<Event> = None;
        let mut overflow: Vec<Event> = Vec::new();
        {
            let mut pool = self
                .stream_sync
                .lock()
                .expect("CUDA stream-sync event pool lock");
            if let Some(event) = pool.ready.pop() {
                reclaimed = Some(event);
            } else if !pool.in_flight.is_empty() {
                let mut idx = 0;
                while idx < pool.in_flight.len() {
                    if pool.in_flight[idx].query().unwrap_or(false) {
                        let event = pool.in_flight.swap_remove(idx);
                        if reclaimed.is_none() {
                            reclaimed = Some(event);
                        } else if pool.ready.len() < MAX_POOLED_EVENTS {
                            pool.ready.push(event);
                        } else {
                            overflow.push(event);
                        }
                    } else {
                        idx += 1;
                    }
                }
            }
        }
        for event in overflow {
            self.defer_or_drop(event);
        }
        let event = match reclaimed {
            Some(event) => event,
            None => Event::sync_only(context)?,
        };
        Ok(PooledEvent {
            event: Some(event),
            pool: Arc::clone(self),
            kind: PooledEventKind::StreamSync,
            recycle: AtomicBool::new(true),
        })
    }

    pub(crate) fn release_timed(&self, event: Event) {
        if !event.query().unwrap_or(false) {
            self.defer_or_drop(event);
            return;
        }
        let overflow = {
            let mut pool = self.timed.lock().expect("CUDA timed event pool lock");
            if pool.len() < MAX_POOLED_EVENTS {
                pool.push(event);
                None
            } else {
                Some(event)
            }
        };
        if let Some(event) = overflow {
            self.defer_or_drop(event);
        }
    }

    pub(crate) fn release_sync(&self, event: Event) {
        if !event.query().unwrap_or(false) {
            self.defer_or_drop(event);
            return;
        }
        let overflow = {
            let mut pool = self.sync.lock().expect("CUDA sync event pool lock");
            if pool.len() < MAX_POOLED_EVENTS {
                pool.push(event);
                None
            } else {
                Some(event)
            }
        };
        if let Some(event) = overflow {
            self.defer_or_drop(event);
        }
    }

    fn release_stream_sync(&self, event: Event) {
        let context = event.context().clone();
        let completed = event.query().unwrap_or(false);
        let overflow = {
            let mut pool = self
                .stream_sync
                .lock()
                .expect("CUDA stream-sync event pool lock");
            if !completed {
                pool.in_flight.push(event);
                None
            } else if pool.ready.len() < MAX_POOLED_EVENTS {
                pool.ready.push(event);
                None
            } else {
                Some(event)
            }
        };
        if let Some(event) = overflow {
            self.defer_or_drop(event);
        } else {
            self.drain_deferred_if_safe(&context);
        }
    }
}

/// A native stream of the device: the one its native work runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeStream {
    /// Compute.
    Compute,
    /// Fill work beside compute: moves into device memory and their waits,
    /// whose spins hold only later fills.
    Fill,
}

/// The embedder's ledgers of the stores a device's memory lies in, which it
/// is opened with: its device memory (`device`: blocks, graphs' driver
/// memory, the stack the driver grows) and host RAM (`host`: pinned host
/// memory, staging and the words device work signals). Where the device's
/// memory is the host's, one store twice.
#[derive(Clone)]
pub struct CudaStores {
    pub device: Arc<dyn Store>,
    pub host: Arc<dyn Store>,
}

#[derive(Clone)]
pub struct Device {
    context: Arc<Context>,
    stores: CudaStores,
    stream: Arc<Stream>,
    /// The fill stream ([`NativeStream::Fill`]).
    fill: Arc<Stream>,
    blocks: Arc<Blocks>,
    graphs: Arc<crate::graph_cost::GraphPool>,
    events: Arc<EventPool>,
    /// The word a graph's word nodes name as it is recorded, before a
    /// replay binds its run's own ([`Self::placeholder_word`]).
    placeholder: Arc<crate::direct::HostWord>,
    launch_limits: crate::profile::DeviceLaunchLimits,
    compute_capability: crate::profile::ComputeCapability,
    /// Whether the device shares host memory (integrated or NUMA host-backed,
    /// e.g. GB10) rather than having discrete VRAM across PCIe.
    memory_is_host: bool,
    /// Policy for submitting large multi-kernel step graphs on this device.
    graph_replay_policy: seismic_topology::GraphReplayPolicy,
    /// OS adapter LUID reported by `cuDeviceGetLuid` under Windows WDDM;
    /// `None` on Linux and Windows TCC.
    luid: Option<[u8; 8]>,
    /// Live NVML handle for discrete Windows WDDM devices (`luid.is_some() &&
    /// !memory_is_host`) so [`Self::memory_info`] sees external processes'
    /// VRAM allocations immediately while this process is idle (WDDM VidMm
    /// lazily defers lowering an idle process's DXGI budget / `cuMemGetInfo`
    /// free figure until it next submits GPU work).
    nvml: Option<crate::nvml::NvmlDevice>,
}

/// One `cuMemGetInfo` sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// `context`'s device memory as a refusal reads it ([`memory_info`]).
pub(crate) fn device_free(context: &Context) -> RefusalReading {
    memory_info(context).map_or(RefusalReading::Unread, |info| RefusalReading::DeviceFree {
        free: info.free_bytes,
        total: info.total_bytes,
    })
}

/// `cuMemGetInfo` on `context`: device-wide free memory and the total
/// memory of the exposed device ([`Device::memory_info`]).
pub(crate) fn memory_info(context: &Context) -> Result<MemoryInfo, ExecutionError> {
    let _current = context.enter().map_err(submission_error)?;
    let driver = &context.driver;
    let (mut free, mut total) = (0usize, 0usize);
    unsafe {
        driver
            .check((driver.memory_info)(&mut free, &mut total), "memory info")
            .map_err(submission_error)?;
    }
    Ok(MemoryInfo {
        free_bytes: free as u64,
        total_bytes: total as u64,
    })
}

impl Device {
    /// Device `ordinal`, what it holds that no caller names charged to its
    /// stores' own entries.
    pub fn open(ordinal: u32, stores: CudaStores) -> Result<Self, TargetError> {
        let unavailable = |error: ExecutionError| TargetError::DeviceUnavailable(error.to_string());
        let driver = Driver::load().map_err(|error| unavailable(ExecutionError::SubmissionFailed(error)))?;
        let ordinal = i32::try_from(ordinal).map_err(|_| {
            unavailable(ExecutionError::SubmissionFailed("CUDA device ordinal exceeds driver ABI".into()))
        })?;
        let context = Context::retain(driver, ordinal).map_err(opening_error)?;
        let stream = Stream::new(&context).map_err(opening_error)?;
        let fill = Stream::new(&context).map_err(opening_error)?;
        let blocks = Arc::new(Blocks::new(context.clone(), stores.device.own()).map_err(opening_error)?);
        count_context_memory(&context).map_err(unavailable)?;
        let placeholder = Arc::new(crate::direct::HostWord::on(&context, &stores.host.own()).map_err(unavailable)?);
        let descriptor = crate::profile::describe(context.ordinal() as u32)?;
        let graphs = Arc::new(crate::graph_cost::GraphPool::new(
            descriptor.uuid,
            stores.device.own(),
            context.clone(),
        ));
        let events = Arc::new(EventPool::new(&context).map_err(opening_error)?);
        let launch_limits = crate::profile::DeviceLaunchLimits::query(&context.driver, context.ordinal())?;
        let memory_is_host = descriptor.memory_is_host();
        let luid = descriptor.luid;
        let errata = crate::errata::detect(&crate::errata::DriverInfo {
            is_windows_wddm: cfg!(target_os = "windows") && luid.is_some(),
            driver_api: Some(descriptor.driver_api),
            compute_capability: descriptor.compute_capability,
            memory_is_host,
        });
        crate::errata::log_matched(&descriptor.name, &errata);
        let graph_replay_policy = errata.graph_replay_policy();
        tracing::debug!(
            device = %descriptor.name,
            flush_after_system_signal = errata.flush_after_system_signal(),
            ?graph_replay_policy,
            "CUDA device errata state"
        );
        let nvml = (luid.is_some() && !memory_is_host)
            .then(|| crate::nvml::NvmlDevice::open(descriptor.uuid))
            .flatten();
        context.charge_own_to(stores.device.own());
        Ok(Self {
            context,
            stores,
            stream,
            fill,
            blocks,
            graphs,
            events,
            placeholder,
            launch_limits,
            compute_capability: descriptor.compute_capability,
            memory_is_host,
            graph_replay_policy,
            luid,
            nvml,
        })
    }

    /// Compute capability of this CUDA device.
    pub(crate) fn compute_capability(&self) -> crate::profile::ComputeCapability {
        self.compute_capability
    }

    /// Whether the device shares host memory (integrated or NUMA host-backed)
    /// rather than having discrete VRAM across PCIe.
    pub fn memory_is_host(&self) -> bool {
        self.memory_is_host
    }

    /// Policy for submitting large multi-kernel step graphs on this device.
    pub fn graph_replay_policy(&self) -> seismic_topology::GraphReplayPolicy {
        self.graph_replay_policy
    }

    /// OS adapter LUID reported by `cuDeviceGetLuid` under Windows WDDM, or
    /// `None` on Linux and Windows TCC.
    pub fn luid(&self) -> Option<[u8; 8]> {
        self.luid
    }

    /// Live host bytes currently registered with `cuMemHostRegister` on this
    /// device's context.
    pub fn registered_host_bytes(&self) -> u64 {
        self.context.registered_host_bytes()
    }

    pub(crate) fn event_pool(&self) -> &Arc<EventPool> {
        &self.events
    }

    /// Whether the process's footprint holds this device's allocations
    /// (`seismic_native_target::process::ProcessMemory`): where the device's
    /// memory is the host's, its context counts what the driver holds for
    /// the process.
    pub fn allocations_in_process_footprint(&self) -> bool {
        self.context.driver_memory.get().is_some()
    }
    pub fn ordinal(&self) -> u32 {
        self.context.ordinal() as u32
    }

    /// Acquire a shared permit before submitting a compute-stream flight that
    /// may park on a host-signaled `WAIT_VALUE_32` gate.
    pub(crate) fn begin_host_gated_flight(&self) -> Result<crate::driver::HostGatedFlightGuard, DriverError> {
        self.context.begin_host_gated_flight()
    }

    /// Whether any compute-stream flight that may park on a host-signaled
    /// `WAIT_VALUE_32` gate is currently active on this device. Lock-free on
    /// the idle path; acquires no exclusive guard.
    pub fn has_active_host_gated_flight(&self) -> bool {
        self.context.has_active_host_gated_flight()
    }

    /// Lock-free check for whether any `Context::changing_memory()` call is
    /// currently waiting or active on this device.
    pub fn has_changing_memory_pending(&self) -> bool {
        self.context.has_changing_memory_pending()
    }

    /// Wait (outside `device.native.order` and allocation permits) until all
    /// active and waiting `Context::changing_memory()` calls have completed.
    pub fn wait_for_changing_memory(&self) {
        self.context.wait_for_changing_memory();
    }

    /// Wait until every active host-gated `WAIT_VALUE_32` flight on the compute
    /// stream has completed, returning an exclusive [`HostGatedDrainGuard`].
    ///
    /// **Lock-ordering invariant**: `device.native.order` strictly precedes
    /// `StackGrowth::memory_gate`. Callers MUST NEVER acquire
    /// `device.native.order` while holding [`HostGatedDrainGuard`] (compute
    /// submissions acquire `device.native.order` before
    /// `begin_host_gated_flight()`, so reversing that order AB-BA deadlocks).
    pub fn drain_host_gated_flights(&self) -> Result<HostGatedDrainGuard<'_>, ExecutionError> {
        self.context.changing_memory().map(HostGatedDrainGuard).map_err(synchronization_error)
    }

    /// Non-blocking variant of [`Self::drain_host_gated_flights`]: acquires
    /// the exclusive drain guard iff no host-gated `WAIT_VALUE_32` flight and
    /// no concurrent memory change is active, otherwise returns `None`
    /// immediately. Safe to call *inside* `device.native.order` because it
    /// never blocks; callers MUST drop the returned guard before acquiring
    /// any outer lock (and never acquire `device.native.order` while holding it).
    pub fn try_drain_host_gated_flights(&self) -> Result<Option<HostGatedDrainGuard<'_>>, ExecutionError> {
        self.context.try_changing_memory().map(|guard| guard.map(HostGatedDrainGuard)).map_err(synchronization_error)
    }

    /// The device's memory as a refusal reads it ([`device_free`]).
    pub(crate) fn refusal_reading(&self) -> RefusalReading {
        device_free(&self.context)
    }

    /// `cuMemGetInfo` on this opened context: device-wide free memory (other
    /// processes' and this process's allocations already excluded) and the
    /// total memory of the exposed device.
    ///
    /// Under Windows WDDM, VidMm lazily defers updating an idle process's
    /// per-process DXGI budget (and `cuMemGetInfo().free`, which wraps it)
    /// until the process next submits GPU work. Bounding `free_bytes` by live
    /// device-wide NVML free VRAM (`nvmlDeviceGetMemoryInfo_v2`) surfaces
    /// external VRAM contention immediately while idle without lowering
    /// uncontended WDDM headroom (where `cuMemGetInfo().free < nvml.free`).
    pub fn memory_info(&self) -> Result<MemoryInfo, ExecutionError> {
        let mut info = memory_info(&self.context)?;
        if let Some(nvml) = &self.nvml {
            match nvml.sample() {
                Ok(sample) => info.free_bytes = info.free_bytes.min(sample.free),
                Err(error) => tracing::debug!(%error, "only cuMemGetInfo reported live CUDA headroom"),
            }
        }
        Ok(info)
    }

    /// Device storage of `bytes` as a range of a block, its bytes carved
    /// for `entry`, an entry of the device store.
    pub fn allocate_device(&self, bytes: u64, alignment: u64, entry: &Arc<dyn Entry>) -> Result<Buffer, ExecutionError> {
        if alignment > 256 || !alignment.is_power_of_two() {
            panic!("prepared CUDA allocation asks for unsupported alignment")
        }
        self.blocks.allocate(bytes, alignment, entry).map(Buffer::device)
    }

    /// The word every graph's word nodes name as it is recorded, held from
    /// the device's opening so a recording allocates no memory of the
    /// device's ledger.
    pub fn placeholder_word(&self) -> &crate::direct::HostWord {
        &self.placeholder
    }

    /// What the device's instantiated graphs hold
    /// ([`crate::graph_cost::GraphPool`]).
    pub(crate) fn graphs(&self) -> &Arc<crate::graph_cost::GraphPool> {
        &self.graphs
    }

    /// Install the device's resolved [`seismic_native_target::graph_cost::GraphCost`]
    /// on its retained graph pool so graph instantiation charges at the exact
    /// same cost as `Device::graph_cost()` even when a cached cost skips
    /// per-process probing.
    pub fn set_graph_cost(&self, cost: seismic_native_target::graph_cost::GraphCost) {
        self.graphs.set_cost(cost);
    }

    /// The resolved [`seismic_native_target::graph_cost::GraphCost`] recorded on this
    /// opened device's graph pool, if any.
    pub(crate) fn resolved_graph_cost(&self) -> Option<seismic_native_target::graph_cost::GraphCost> {
        self.graphs.resolved_cost()
    }

    /// Device bytes currently charged to the driver's retained graph pool.
    pub fn recorded_graph_bytes(&self) -> u64 {
        self.graphs.peak_bytes()
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.context
    }

    pub(crate) fn launch_contract(
        &self,
        max_threads_per_block: u64,
    ) -> seismic_native_target::direct_launch::DirectLaunchContract {
        seismic_native_target::direct_launch::DirectLaunchContract {
            max_buffer_slots: None,
            max_grid: self.launch_limits.max_grid,
            workgroup: seismic_native_target::direct_launch::WorkgroupContract::Dynamic {
                max_size: self.launch_limits.max_block,
                max_threads: max_threads_per_block,
                max_shared_bytes: self.launch_limits.max_shared_bytes,
            },
            max_param_bytes: Some(self.launch_limits.max_param_bytes),
        }
    }

    /// The stores the device was opened with.
    pub(crate) fn stores(&self) -> &CudaStores {
        &self.stores
    }

    /// The compute stream.
    pub(crate) fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    /// Raw CUDA driver `CUstream` handle for the compute stream, enabling
    /// cross-device collectives to enqueue directly in stream order with zero
    /// host synchronization.
    pub fn compute_stream_raw(&self) -> *mut std::ffi::c_void {
        self.stream.raw()
    }

    /// Native stream `which`.
    pub(crate) fn native_stream(&self, which: NativeStream) -> &Arc<Stream> {
        match which {
            NativeStream::Compute => &self.stream,
            NativeStream::Fill => &self.fill,
        }
    }

    /// Wait until every launch queued so far on the device's native streams
    /// has completed, sleeping ([`crate::driver::Stream::synchronize`]) and
    /// then retiring stream-level state via `cuStreamSynchronize` so
    /// [`Self::idle`] (`cuStreamQuery`) observes an idle stream on WDDM.
    pub fn drain(&self) -> Result<(), ExecutionError> {
        self.stream.synchronize().map_err(submission_error)?;
        self.stream.synchronize_direct().map_err(submission_error)?;
        self.fill.synchronize().map_err(submission_error)?;
        self.fill.synchronize_direct().map_err(submission_error)
    }

    /// Whether every launch queued on `(compute, fill)` streams has completed,
    /// as of now: it waits for nothing.
    pub fn idle_streams(&self) -> Result<(bool, bool), ExecutionError> {
        Ok((
            self.stream.query().map_err(submission_error)?,
            self.fill.query().map_err(submission_error)?,
        ))
    }

    /// Whether every launch queued on the device's native streams has
    /// completed, as of now: it waits for nothing.
    pub fn idle(&self) -> Result<bool, ExecutionError> {
        let (compute, fill) = self.idle_streams()?;
        Ok(compute && fill)
    }

    /// Pinned host memory mapped into the device address space, for inputs
    /// the host fills before each submission: the host writes it in place,
    /// without a driver copy that would wait for queued device work. Its
    /// whole host pages are charged to `entry`, an entry of host RAM.
    pub fn allocate_mapped(&self, bytes: u64, entry: &Arc<dyn Entry>) -> Result<Buffer, ExecutionError> {
        let bytes = usize::try_from(bytes).map_err(|_| {
            ExecutionError::AllocationFailed("CUDA allocation exceeds host address space".into())
        })?;
        HostMapped::new(&self.context, entry, bytes).map(Buffer::mapped)
    }

    /// One block of a granule pool, of `kind`: a native allocation of its
    /// own (never a range of a shared block), every byte backed and zero,
    /// charged exactly to `entry` and returned to the driver and the OS as
    /// it drops. Device memory is one `cuMemAlloc`; host memory is a range
    /// of host pages (large pages where the host has them) backed whole and
    /// registered for the device (`cuMemHostRegister`), which reads it in
    /// place.
    pub fn allocate_block(&self, kind: u32, bytes: u64, entry: &Arc<dyn Entry>, fill: seismic_memory::SlabFill) -> Result<Buffer, ExecutionError> {
        match kind {
            crate::topology::DEVICE_KIND => self.blocks.allocate_block(bytes, entry, fill).map(Buffer::block),
            crate::topology::PINNED_KIND => {
                if self.allocations_in_process_footprint()
                    && crate::driver::can_alloc_managed(&self.context).map_err(submission_error)?
                {
                    crate::driver::ManagedBlock::new(&self.context, entry, bytes).map(Buffer::managed)
                } else if self.allocations_in_process_footprint()
                    && crate::driver::can_create_host_node(&self.context).map_err(submission_error)?
                {
                    crate::driver::HostNodeBlock::new(&self.context, entry, bytes).map(Buffer::host_node)
                } else {
                    crate::registered::RegisteredBlock::new(&self.context, entry, bytes).map(Buffer::registered)
                }
            }
            kind => panic!("invariant violated: CUDA has no memory kind {kind}"),
        }
    }

}


impl Device {
    /// Storage of `kind` (`crate::topology`): a range of a device block, or
    /// pinned host memory.
    pub fn allocate(
        &self,
        kind: u32,
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Buffer, ExecutionError> {
        match kind {
            crate::topology::DEVICE_KIND => self.allocate_device(bytes, alignment, entry),
            crate::topology::PINNED_KIND => self.allocate_mapped(bytes, entry),
            kind => panic!("invariant violated: CUDA has no memory kind {kind}"),
        }
    }
    pub fn write(&self, buffer: &Buffer, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        let offset = usize::try_from(offset)
            .unwrap_or_else(|_| panic!("prepared CUDA upload offset exceeds usize"));
        buffer
            .upload_at(offset, bytes)
            .map_err(|error| transfer_error(error, bytes.len() as u64, || device_free(&self.context)))
    }
    pub fn read(&self, buffer: &Buffer, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        let offset = usize::try_from(offset)
            .unwrap_or_else(|_| panic!("prepared CUDA download offset exceeds usize"));
        buffer
            .download_at(offset, into)
            .map_err(|error| transfer_error(error, into.len() as u64, || device_free(&self.context)))
    }
    pub fn buffer_len(&self, buffer: &Buffer) -> u64 {
        buffer.len()
    }
    pub fn host_address(&self, buffer: &Buffer) -> Option<std::ptr::NonNull<u8>> {
        buffer.host_address()
    }
}

pub struct Executor {
    device: Device,
}
impl Executor {
    pub fn new(device: Device) -> Self {
        Self { device }
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// `CUDA_ERROR_OUT_OF_MEMORY`.
pub(crate) const OUT_OF_MEMORY: i32 = 2;

pub(crate) fn allocation_error(
    bytes: u64,
    reading: impl FnOnce() -> RefusalReading,
) -> impl FnOnce(DriverError) -> ExecutionError {
    move |error| {
        if error.is_device_loss() {
            ExecutionError::DeviceLost(error.to_string())
        } else if error.code == OUT_OF_MEMORY {
            ExecutionError::DeviceRefused { required: bytes, reading: reading() }
        } else {
            ExecutionError::AllocationFailed(error.to_string())
        }
    }
}
pub(crate) fn count_context_memory(context: &Context) -> Result<(), ExecutionError> {
    if let Some(memory) = counted_driver_memory(context.ordinal() as u32)? {
        assert!(
            context.driver_memory.set(memory).is_ok(),
            "a context's driver memory is counted once, at its opening"
        );
    }
    Ok(())
}

/// Where device `ordinal`'s memory is the host's, its driver's memory of
/// this process, counted in the process's footprint while held: what its
/// context holds, read from NVML once, and every allocation made on it.
/// Windows reports no footprint at all.
#[cfg(not(target_os = "windows"))]
fn counted_driver_memory(
    ordinal: u32,
) -> Result<Option<Arc<seismic_native_target::process::DriverMemory>>, ExecutionError> {
    let descriptor = crate::profile::describe(ordinal)
        .map_err(|error| ExecutionError::SubmissionFailed(error.to_string()))?;
    if !descriptor.memory_is_host() {
        return Ok(None);
    }
    seismic_native_target::process::count_driver_memory(u128::from_le_bytes(descriptor.uuid), || {
        crate::nvml::context_bytes(descriptor.uuid)
    })
    .map(Some)
    .map_err(|error| {
        ExecutionError::SubmissionFailed(format!("the context's driver memory is unread: {error}"))
    })
}

#[cfg(target_os = "windows")]
fn counted_driver_memory(
    _ordinal: u32,
) -> Result<Option<Arc<seismic_native_target::process::DriverMemory>>, ExecutionError> {
    Ok(None)
}

/// Opening the device failed on `error`: busy where the driver is out of
/// memory or another process holds the device ([`DriverError::is_busy`]),
/// stated as the submission's failure.
fn opening_error(error: DriverError) -> TargetError {
    let busy = error.is_busy();
    let reason = submission_error(error).to_string();
    match busy {
        true => TargetError::DeviceBusy(reason),
        false => TargetError::DeviceUnavailable(reason),
    }
}

/// Available headroom for additional `cuMemHostRegister(..., DEVICEMAP)` host-tier
/// pool blocks on a Windows WDDM discrete CUDA adapter, derived from DXGI's
/// `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` (`Budget`, `CurrentUsage`) and live
/// tracked registered host bytes (`tracked_registered`).
///
/// Reserves `(budget / 16).clamp(256 MiB, 1024 MiB).min(budget)` below `budget`
/// for CUDA command-submission staging, pinned control words, upload buffers,
/// and WDDM VidMm non-local overhead (continuous and strictly monotone in
/// `budget`), and floors usage at `tracked_registered` to guard against DXGI
/// `CurrentUsage` counter lag right after `cuMemHostRegister`.
///
/// Returns `None` when `budget == 0` (no non-local cap reported).
/// Live `(available, excess)` headroom on a Windows WDDM non-local shared GPU
/// memory segment (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`), keeping a bounded
/// submission reserve free and guarding against lagging `CurrentUsage` via
/// `tracked_registered`.
pub fn wddm_non_local_room(
    budget: u64,
    current_usage: u64,
    tracked_registered: u64,
) -> Option<(u64, u64)> {
    seismic_topology::wddm_non_local_room(budget, current_usage, tracked_registered)
}

pub fn wddm_non_local_headroom(
    budget: u64,
    current_usage: u64,
    tracked_registered: u64,
) -> Option<u64> {
    seismic_topology::wddm_non_local_headroom(budget, current_usage, tracked_registered)
}

fn transfer_error(
    error: DriverError,
    bytes: u64,
    reading: impl FnOnce() -> RefusalReading,
) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else if error.code == OUT_OF_MEMORY {
        ExecutionError::DeviceRefused {
            required: bytes.max(1),
            reading: reading(),
        }
    } else {
        ExecutionError::SubmissionFailed(error.to_string())
    }
}

pub(crate) fn submission_error(error: DriverError) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else {
        ExecutionError::SubmissionFailed(error.to_string())
    }
}
fn synchronization_error(error: DriverError) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else {
        ExecutionError::SynchronizationFailed(error.to_string())
    }
}


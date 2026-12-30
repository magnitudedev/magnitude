//! CUDA execution of the core-owned command vocabulary.

use crate::blocks::Blocks;
use crate::buffer::Buffer;
use crate::command::{CompiledKernel, LaunchFrame};
use crate::driver::{Context, Driver, DriverError, Event, HostMapped, PinnedUpload, Stream};
use crate::{Cuda, CudaLaunchMode};
use seismic_compiler::errors::{ExecutionError, RefusalReading, TargetError};
use seismic_compiler::executable::{
    CompiledBufferView, CompiledLocalClassTotals, CompiledLocalLayout, DeviceService,
    ExecutableAllocationId, ExecutableCommand, ExecutableKernelId, ExecutionEnvironment,
    KernelAbiBindings, NativeExecution, NativeExecutor, NativeSubmission, RuntimeBuffer,
};
use seismic_ir::physical_target::{KernelAbiAllocationRole, KernelWordValues, LocalWordValues};
use seismic_ir::schedule::{AnyScalarSlot, FillValue};
use seismic_lang::expr::compiled::InvocationValues;
use seismic_memory::entry::{Entry, Store};
use std::ffi::c_void;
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
    /// Whether the device shares host memory (integrated or NUMA host-backed,
    /// e.g. GB10) rather than having discrete VRAM across PCIe.
    memory_is_host: bool,
    /// Whether this device prefers direct stream-ordered launches over CUDA
    /// graph replay for large compute-heavy prefill runs.
    prefers_direct_prefill: bool,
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
        let descriptor = crate::profile::describe(context.ordinal() as u32)?;
        if let Some(memory) = counted_driver_memory(&descriptor) {
            assert!(
                context.driver_memory.set(memory).is_ok(),
                "a context's driver memory is counted once, at its opening"
            );
        }
        let placeholder = Arc::new(crate::direct::HostWord::on(&context, &stores.host.own()).map_err(unavailable)?);
        let graphs = Arc::new(crate::graph_cost::GraphPool::new(
            context.ordinal() as u32,
            stores.device.own(),
            context.clone(),
        ));
        let events = Arc::new(EventPool::new(&context).map_err(opening_error)?);
        let launch_limits = crate::profile::DeviceLaunchLimits::query(&context.driver, context.ordinal())?;
        let memory_is_host = descriptor.memory_is_host();
        let prefers_direct_prefill = descriptor.prefers_direct_prefill();
        let luid = descriptor.luid;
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
            memory_is_host,
            prefers_direct_prefill,
            luid,
            nvml,
        })
    }

    /// Whether the device shares host memory (integrated or NUMA host-backed)
    /// rather than having discrete VRAM across PCIe.
    pub fn memory_is_host(&self) -> bool {
        self.memory_is_host
    }

    /// Whether this device prefers direct stream-ordered launches over CUDA
    /// graph replay for large compute-heavy prefill runs (`sm_121` / GB10).
    pub fn prefers_direct_prefill(&self) -> bool {
        self.prefers_direct_prefill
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
    pub(crate) fn begin_host_gated_flight(&self) -> crate::driver::HostGatedFlightGuard {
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
    pub fn drain_host_gated_flights(&self) -> HostGatedDrainGuard<'_> {
        HostGatedDrainGuard(self.context.changing_memory())
    }

    /// Non-blocking variant of [`Self::drain_host_gated_flights`]: acquires
    /// the exclusive drain guard iff no host-gated `WAIT_VALUE_32` flight and
    /// no concurrent memory change is active, otherwise returns `None`
    /// immediately. Safe to call *inside* `device.native.order` because it
    /// never blocks; callers MUST drop the returned guard before acquiring
    /// any outer lock (and never acquire `device.native.order` while holding it).
    pub fn try_drain_host_gated_flights(&self) -> Option<HostGatedDrainGuard<'_>> {
        self.context.try_changing_memory().map(HostGatedDrainGuard)
    }

    /// The device's memory as a refusal reads it ([`device_free`]).
    pub(crate) fn refusal_reading(&self) -> RefusalReading {
        device_free(&self.context)
    }

    /// Classify a submission, copy, or transfer driver failure on this opened
    /// device, attaching live [`Self::refusal_reading`] on
    /// `CUDA_ERROR_OUT_OF_MEMORY` so callers treat WDDM/driver OOM during
    /// stream enqueue as a typed capacity refusal rather than an unrecoverable
    /// submission error (Issue #634).
    pub(crate) fn classify_submission(&self, error: DriverError) -> ExecutionError {
        classify_driver_error(error, 0, || self.refusal_reading())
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
    /// When `cuMemGetInfo` transiently refuses with `CUDA_ERROR_OUT_OF_MEMORY`
    /// under WDDM/commit pressure (Issue #714), fall back to live NVML memory
    /// info while preserving fatal errors such as `DeviceLost`.
    pub fn memory_info(&self) -> Result<MemoryInfo, ExecutionError> {
        resolve_memory_info(memory_info(&self.context), || {
            self.nvml.as_ref().and_then(crate::nvml::NvmlDevice::sample)
        })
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

    /// Install the device's resolved [`seismic_compiler::graph_cost::GraphCost`]
    /// on its retained graph pool so graph instantiation charges at the exact
    /// same cost as `Device::graph_cost()` even when a cached cost skips
    /// per-process probing.
    pub fn set_graph_cost(&self, cost: seismic_compiler::graph_cost::GraphCost) {
        self.graphs.set_cost(cost);
    }

    /// The resolved [`seismic_compiler::graph_cost::GraphCost`] recorded on this
    /// opened device's graph pool, if any.
    pub(crate) fn resolved_graph_cost(&self) -> Option<seismic_compiler::graph_cost::GraphCost> {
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
    ) -> seismic_compiler::direct_launch::DirectLaunchContract {
        seismic_compiler::direct_launch::DirectLaunchContract {
            max_buffer_slots: None,
            max_grid: self.launch_limits.max_grid,
            workgroup: seismic_compiler::direct_launch::WorkgroupContract::Dynamic {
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
                    crate::driver::ManagedBlock::new(&self.context, entry, bytes, fill)
                        .map(Buffer::managed)
                } else if self.allocations_in_process_footprint()
                    && crate::driver::can_create_host_node(&self.context).map_err(submission_error)?
                {
                    crate::driver::HostNodeBlock::new(&self.context, entry, bytes, fill)
                        .map(Buffer::host_node)
                } else {
                    crate::registered::RegisteredBlock::new(&self.context, entry, bytes).map(Buffer::registered)
                }
            }
            kind => panic!("invariant violated: CUDA has no memory kind {kind}"),
        }
    }

}

impl DeviceService<Cuda> for Device {
    type Buffer = Buffer;
    /// CUDA maps no read-only host memory: every buffer is one it allocated.
    type Writable = Buffer;
    /// Storage of `kind` (`crate::topology`): a range of a device block, or
    /// pinned host memory.
    fn allocate(&self, kind: u32, bytes: u64, alignment: u64, entry: &Arc<dyn Entry>) -> Result<Buffer, ExecutionError> {
        match kind {
            crate::topology::DEVICE_KIND => self.allocate_device(bytes, alignment, entry),
            crate::topology::PINNED_KIND => self.allocate_mapped(bytes, entry),
            kind => panic!("invariant violated: CUDA has no memory kind {kind}"),
        }
    }
    fn write(&self, buffer: &Buffer, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        let offset = usize::try_from(offset)
            .unwrap_or_else(|_| panic!("prepared CUDA upload offset exceeds usize"));
        buffer
            .upload_at(offset, bytes)
            .map_err(|error| transfer_error(error, bytes.len() as u64, || device_free(&self.context)))
    }
    fn read(&self, buffer: &Buffer, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        let offset = usize::try_from(offset)
            .unwrap_or_else(|_| panic!("prepared CUDA download offset exceeds usize"));
        buffer
            .download_at(offset, into)
            .map_err(|error| transfer_error(error, into.len() as u64, || device_free(&self.context)))
    }
    fn buffer_len(&self, buffer: &Buffer) -> u64 {
        buffer.len()
    }
    fn host_address(&self, buffer: &Buffer) -> Option<std::ptr::NonNull<u8>> {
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

impl NativeExecutor<Cuda> for Executor {
    type Handle = CompiledKernel;
    type Device = Device;
    type Submission = Submission;

    fn begin_submission(&self) -> Result<Self::Submission, ExecutionError> {
        Ok(Submission {
            device: self.device.clone(),
            in_flight_uploads: InFlightUploads::new(self.device.stream.clone()),
        })
    }
}

trait PendingStream {
    fn synchronize(&self) -> Result<(), DriverError>;
}

impl PendingStream for Arc<Stream> {
    fn synchronize(&self) -> Result<(), DriverError> {
        Stream::synchronize(self)
    }
}

struct InFlightUploads<S: PendingStream = Arc<Stream>, U = PinnedUpload> {
    stream: S,
    uploads: Vec<U>,
    enqueued: bool,
}

impl<S: PendingStream, U> InFlightUploads<S, U> {
    fn new(stream: S) -> Self {
        Self {
            stream,
            uploads: Vec::new(),
            enqueued: false,
        }
    }

    fn mark_enqueued(&mut self) {
        self.enqueued = true;
    }

    fn push(&mut self, upload: U) {
        self.enqueued = true;
        self.uploads.push(upload);
    }

    fn complete(&mut self) -> Result<(), ExecutionError> {
        self.stream
            .synchronize()
            .map_err(synchronization_error)?;
        self.uploads.clear();
        self.enqueued = false;
        Ok(())
    }
}

impl<S: PendingStream, U> Drop for InFlightUploads<S, U> {
    fn drop(&mut self) {
        if !self.enqueued && self.uploads.is_empty() {
            return;
        }
        if self.stream.synchronize().is_ok() {
            self.uploads.clear();
            self.enqueued = false;
        } else if !self.uploads.is_empty() {
            // Never free pinned memory that a live DMA may still read. On a
            // lost device/context this is a bounded process-lifetime leak;
            // it is safer than violating the CUDA async-copy contract.
            std::mem::forget(std::mem::take(&mut self.uploads));
        }
    }
}

pub struct Submission {
    device: Device,
    in_flight_uploads: InFlightUploads,
}

pub struct Execution {
    in_flight_uploads: InFlightUploads,
}

impl NativeSubmission<Cuda> for Submission {
    type Handle = CompiledKernel;
    type Device = Device;
    type Execution = Execution;
    fn execute(
        &mut self,
        command: &ExecutableCommand<Cuda>,
        env: &mut ExecutionEnvironment<'_, Cuda, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        match command {
            ExecutableCommand::Launch {
                kernel,
                descriptor,
                grid,
                workgroup,
                empty,
                bindings,
                nat_args,
                scalar_args,
                result_slots,
                locals,
                addressable_resources,
                local_totals,
                scratch,
                abi,
            } => self.launch(
                *kernel,
                *descriptor,
                grid,
                workgroup,
                empty,
                bindings,
                nat_args,
                scalar_args,
                result_slots,
                locals,
                addressable_resources,
                local_totals,
                *scratch,
                abi,
                env,
            ),
            ExecutableCommand::Copy {
                source,
                destination,
                bytes,
            } => self.copy(source, destination, evaluate(bytes, env.values()), env),
            ExecutableCommand::Fill {
                destination,
                value,
                bytes,
            } => self.fill(destination, *value, evaluate(bytes, env.values()), env),
            ExecutableCommand::ScalarMove { from, to } => {
                let value = env
                    .values()
                    .get(from.symbol())
                    .unwrap_or_else(|| panic!("prepared scalar move reads an unbound slot"));
                env.set_slot(*to, value);
                Ok(())
            }
            ExecutableCommand::ScalarRead {
                source,
                bounds: _,
                byte_offset,
                to,
            } => self.scalar_read(source, evaluate(byte_offset, env.values()), *to, env),
        }
    }
    fn complete_prefix(&mut self) -> Result<(), ExecutionError> {
        self.synchronize_pending()
    }

    fn submit(self) -> Self::Execution {
        Execution {
            in_flight_uploads: self.in_flight_uploads,
        }
    }
}

impl NativeExecution for Execution {
    fn complete(&mut self) -> Result<(), ExecutionError> {
        self.in_flight_uploads.complete()
    }
}

impl Submission {
    /// One fill of `bytes` bytes at device address `pointer`
    /// ([`Submission::fill`]).
    fn fill_piece(
        device: &Device,
        in_flight: &mut InFlightUploads,
        issue: &crate::enqueue::Enqueue,
        pointer: u64,
        value: FillValue,
        bytes: u64,
    ) -> Result<(), ExecutionError> {
        let count = usize::try_from(bytes / value.width())
            .unwrap_or_else(|_| panic!("prepared CUDA fill exceeds usize"));
        let driver = &device.context.driver;
        unsafe {
            match value {
                FillValue::U8(pattern) => {
                    driver
                        .check(
                            issue.memset_d8_async(pointer, pattern[0], count, device.stream.raw()),
                            "device fill",
                        )
                        .map_err(submission_error)?;
                    in_flight.mark_enqueued();
                    Ok(())
                }
                FillValue::U16(pattern) => {
                    driver
                        .check(
                            issue.memset_d16_async(
                                pointer,
                                u16::from_le_bytes(pattern),
                                count,
                                device.stream.raw(),
                            ),
                            "device fill",
                        )
                        .map_err(submission_error)?;
                    in_flight.mark_enqueued();
                    Ok(())
                }
                FillValue::U32(pattern) => {
                    driver
                        .check(
                            issue.memset_d32_async(
                                pointer,
                                u32::from_le_bytes(pattern),
                                count,
                                device.stream.raw(),
                            ),
                            "device fill",
                        )
                        .map_err(submission_error)?;
                    in_flight.mark_enqueued();
                    Ok(())
                }
                // Each 32-bit half of every element: one strided pass per half,
                // or a single pass when the halves agree.
                FillValue::U64(pattern) => {
                    let low = u32::from_le_bytes([pattern[0], pattern[1], pattern[2], pattern[3]]);
                    let high = u32::from_le_bytes([pattern[4], pattern[5], pattern[6], pattern[7]]);
                    if low == high {
                        driver
                            .check(
                                issue.memset_d32_async(
                                    pointer,
                                    low,
                                    count * 2,
                                    device.stream.raw(),
                                ),
                                "device fill",
                            )
                            .map_err(submission_error)?;
                        in_flight.mark_enqueued();
                        Ok(())
                    } else {
                        for (offset, half) in [(0, low), (4, high)] {
                            driver
                                .check(
                                    issue.memset_d2d32_async(
                                        pointer + offset,
                                        8,
                                        half,
                                        1,
                                        count,
                                        device.stream.raw(),
                                    ),
                                    "device fill",
                                )
                                .map_err(submission_error)?;
                            in_flight.mark_enqueued();
                        }
                        Ok(())
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &mut self,
        kernel_id: ExecutableKernelId,
        mode: CudaLaunchMode,
        grid_exprs: &[seismic_lang::expr::compiled::CompiledNat; 3],
        workgroup_exprs: &[seismic_lang::expr::compiled::CompiledNat; 3],
        empty: &seismic_lang::expr::compiled::CompiledPredicate,
        bindings: &[CompiledBufferView],
        nat_args: &[seismic_lang::expr::compiled::CompiledNat],
        scalar_args: &[seismic_lang::expr::SymbolId],
        result_slots: &[seismic_ir::schedule::AnyScalarSlot],
        locals: &[CompiledLocalLayout],
        addressable_resources: &[seismic_compiler::executable::CompiledAddressableResource],
        totals: &CompiledLocalClassTotals,
        scratch_bindings: seismic_compiler::executable::LaunchScratchBindings,
        abi: &KernelAbiBindings,
        env: &mut ExecutionEnvironment<'_, Cuda, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        if env.predicate(empty) {
            return Ok(());
        }
        let kernel = env.kernel_handle(kernel_id);
        let grid = grid_exprs
            .each_ref()
            .map(|value| evaluate(value, env.values()));
        let workgroup = workgroup_exprs
            .each_ref()
            .map(|value| evaluate(value, env.values()));
        if grid.contains(&0) || workgroup.contains(&0) {
            return Ok(());
        }
        let mut resolved_views = Vec::with_capacity(bindings.len());
        for binding in bindings {
            resolved_views.push(env.resolve_view(binding)?);
        }
        let buffer_words = resolved_views
            .iter()
            .map(|resolved| {
                resolved
                    .buffer
                    .pointer()
                    .checked_add(resolved.byte_offset)
                    .unwrap_or_else(|| panic!("prepared CUDA buffer address overflows"))
            })
            .collect::<Vec<_>>();
        let values = env.values();
        let workgroup_bytes = evaluate(&totals.workgroup_bytes, values);
        let participant_bytes = evaluate(&totals.participant_bytes, values);
        let register_bytes = evaluate(&totals.register_bytes, values);
        let words = kernel
            .layout
            .words
            .populate(KernelWordValues {
                nat_args: nat_args.iter().map(|value| evaluate(value, values)),
                scalar_args: scalar_args.iter().copied().map(|symbol| {
                    values
                        .get(symbol)
                        .unwrap_or_else(|| panic!("prepared CUDA scalar argument is unbound"))
                }),
                bindings: resolved_views
                    .iter()
                    .map(|view| (view.extents.as_slice(), view.strides.as_slice())),
                locals: locals.iter().map(|local| LocalWordValues {
                    byte_offset: evaluate(&local.byte_offset, values),
                    extents: local
                        .extents
                        .iter()
                        .map(move |value| evaluate(value, values)),
                    strides: local
                        .strides
                        .iter()
                        .map(move |value| evaluate(value, values)),
                }),
                addressable_resources: addressable_resources.iter().map(|resource| {
                    (
                        evaluate(&resource.offset_units, values),
                        evaluate(&resource.units, values),
                    )
                }),
                grid,
                workgroup,
                local_totals: [workgroup_bytes, participant_bytes, register_bytes],
            })
            .map_err(|error| {
                ExecutionError::ConstructionContradiction(format!(
                    "native scalar ABI quantity does not fit its planned word: {error:?}"
                ))
            })?;

        let buffers = abi_buffer(abi, KernelAbiAllocationRole::BufferTable, env);
        let word_table = abi_buffer(abi, KernelAbiAllocationRole::WordTable, env);
        let results = abi_buffer(abi, KernelAbiAllocationRole::ScalarResults, env);
        if scratch_bindings
            .allocation(seismic_ir::storage::LaunchLocalKind::Workgroup)
            .is_some()
        {
            panic!("CUDA native-dynamic workgroup storage received an invocation scratch binding");
        }
        let participant = scratch_pointer(
            scratch_bindings.allocation(seismic_ir::storage::LaunchLocalKind::Participant),
            env,
        );
        let registers = scratch_pointer(
            scratch_bindings.allocation(seismic_ir::storage::LaunchLocalKind::Register),
            env,
        );
        let frame = LaunchFrame {
            buffers: abi_pointer(buffers),
            words: abi_pointer(word_table),
            results: abi_pointer(results),
            participant_scratch: participant,
            register_scratch: registers,
        };
        let frame_alloc = abi_buffer(abi, KernelAbiAllocationRole::LaunchFrame, env);
        let buffer_bytes = words_bytes(&buffer_words);
        let word_bytes = words_bytes(&words);
        let frame_bytes = unsafe {
            std::slice::from_raw_parts(
                (&frame as *const LaunchFrame).cast::<u8>(),
                std::mem::size_of::<LaunchFrame>(),
            )
        };
        self.enqueue_uploads(&[
            (buffers, buffer_bytes.as_slice()),
            (word_table, word_bytes.as_slice()),
            (frame_alloc, frame_bytes),
        ])?;
        launch(
            &self.device,
            kernel,
            mode,
            abi_pointer(frame_alloc),
            grid,
            workgroup,
            workgroup_bytes,
        )?;
        self.in_flight_uploads.mark_enqueued();
        // Ordinary launches remain asynchronous in the opened device's
        // production stream. A
        // schedule scalar is a host-side dependency for subsequent command
        // evaluation, so only a publishing launch synchronizes and reads its
        // canonical result table here. The prepared invocation's final
        // synchronize covers every non-publishing launch.
        if !result_slots.is_empty() {
            self.synchronize_pending()?;
            let mut result_words = vec![0u8; result_slots.len() * 8];
            results
                .buffer
                .download_at(abi_offset(results), &mut result_words)
                .map_err(synchronization_error)?;
            for (index, slot) in result_slots.iter().enumerate() {
                let raw = u64::from_le_bytes(
                    result_words[index * 8..index * 8 + 8]
                        .try_into()
                        .expect("fixed result word"),
                );
                env.set_slot(*slot, slot.kind().decode_word(raw));
            }
        }
        Ok(())
    }

    fn enqueue_uploads(
        &mut self,
        uploads: &[(&RuntimeBuffer<Buffer>, &[u8])],
    ) -> Result<(), ExecutionError> {
        let total = uploads
            .iter()
            .try_fold(0usize, |total, (_, bytes)| total.checked_add(bytes.len()))
            .unwrap_or_else(|| panic!("closed CUDA ABI upload batch exceeds host address space"));
        if total == 0 {
            return Ok(());
        }
        let mut staging = PinnedUpload::new(&self.device.context, &self.device.stores.host.own(), total)?;
        let mut segments = Vec::with_capacity(uploads.len());
        let mut source_offset = 0usize;
        for (buffer, bytes) in uploads {
            if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > buffer.accessible_bytes {
                panic!("closed CUDA ABI allocation is smaller than its canonical upload")
            }
            let end = source_offset + bytes.len();
            staging.bytes_mut()[source_offset..end].copy_from_slice(bytes);
            segments.push((source_offset, abi_pointer(buffer), bytes.len()));
            source_offset = end;
        }
        for (source_offset, destination, bytes) in segments {
            if let Err(error) =
                staging.upload(&self.device.stream, source_offset, destination, bytes)
            {
                // A successfully enqueued prefix may still read this memory.
                // Transfer ownership before reporting the real driver error.
                self.in_flight_uploads.push(staging);
                return Err(submission_error(error));
            }
        }
        self.in_flight_uploads.push(staging);
        Ok(())
    }

    fn synchronize_pending(&mut self) -> Result<(), ExecutionError> {
        self.in_flight_uploads.complete()
    }

    fn copy(
        &mut self,
        source: &CompiledBufferView,
        destination: &CompiledBufferView,
        bytes: u64,
        env: &ExecutionEnvironment<'_, Cuda, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        let source = env.resolve_view(source)?;
        let destination = env.resolve_view(destination)?;
        let _current = self.device.context.enter().map_err(|e| self.device.classify_submission(e))?;
        let issue = self.device.context.enqueue();
        let count =
            usize::try_from(bytes).unwrap_or_else(|_| panic!("prepared CUDA copy exceeds usize"));
        unsafe {
            self.device
                .context
                .driver
                .check(
                    issue.memcpy_device_async(
                        destination.buffer.pointer() + destination.byte_offset,
                        source.buffer.pointer() + source.byte_offset,
                        count,
                        self.device.stream.raw(),
                    ),
                    "device copy",
                )
                .map_err(|e| self.device.classify_submission(e))?;
        }
        self.in_flight_uploads.mark_enqueued();
        Ok(())
    }
    fn fill(
        &mut self,
        destination: &CompiledBufferView,
        value: FillValue,
        bytes: u64,
        env: &ExecutionEnvironment<'_, Cuda, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        let destination = env.resolve_view(destination)?;
        if bytes % value.width() != 0 || destination.byte_offset % value.width() != 0 {
            panic!("prepared CUDA fill is not element aligned")
        }
        let _current = self.device.context.enter().map_err(submission_error)?;
        let issue = self.device.context.enqueue();
        Self::fill_piece(
            &self.device,
            &mut self.in_flight_uploads,
            issue,
            destination.buffer.pointer() + destination.byte_offset,
            value,
            bytes,
        )
    }
    fn scalar_read(
        &mut self,
        source: &CompiledBufferView,
        offset: u64,
        to: AnyScalarSlot,
        env: &mut ExecutionEnvironment<'_, Cuda, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        // A schedule scalar is a host dependency. Complete the exact
        // production stream before the synchronous host read and release
        // any pinned uploads whose DMA has now completed.
        self.synchronize_pending()?;
        let source = env.resolve_view(source)?;
        let mut bytes = [0u8; 8];
        let width = to.kind().bytes() as usize;
        let absolute = source
            .byte_offset
            .checked_add(offset)
            .unwrap_or_else(|| panic!("prepared CUDA scalar-read offset overflows"));
        source
            .buffer
            .download_at(
                usize::try_from(absolute)
                    .unwrap_or_else(|_| panic!("prepared CUDA scalar-read offset exceeds usize")),
                &mut bytes[..width],
            )
            .map_err(synchronization_error)?;
        env.set_slot(to, to.kind().decode_word(u64::from_le_bytes(bytes)));
        Ok(())
    }
}

fn launch(
    device: &Device,
    kernel: &CompiledKernel,
    mode: CudaLaunchMode,
    frame: u64,
    grid: [u64; 3],
    block: [u64; 3],
    shared: u64,
) -> Result<(), ExecutionError> {
    let module = kernel.module();
    if module.context().ordinal() != device.context.ordinal() {
        panic!("compiled CUDA kernel and execution device use different primary contexts")
    }
    let grid = grid.map(|v| {
        u32::try_from(v).unwrap_or_else(|_| panic!("prepared CUDA grid exceeds driver ABI"))
    });
    let block = block.map(|v| {
        u32::try_from(v).unwrap_or_else(|_| panic!("prepared CUDA workgroup exceeds driver ABI"))
    });
    let shared = u32::try_from(shared)
        .unwrap_or_else(|_| panic!("prepared CUDA workgroup storage exceeds driver ABI"));
    let mut frame = frame;
    let mut params = [(&mut frame as *mut u64).cast::<c_void>()];
    let context = module.context();
    let _current = context.enter().map_err(submission_error)?;
    let status = unsafe {
        context.enqueue().launch(
            mode == CudaLaunchMode::CooperativeGrid,
            module.function(kernel.function),
            grid,
            block,
            shared,
            device.stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    context.driver.check(status, "kernel launch").map_err(submission_error)
}

fn scratch_pointer(
    allocation: Option<ExecutableAllocationId>,
    env: &ExecutionEnvironment<'_, Cuda, CompiledKernel, Device>,
) -> u64 {
    let Some(allocation) = allocation else {
        return 0;
    };
    let runtime = env.buffer(allocation);
    runtime
        .buffer
        .pointer()
        .checked_add(runtime.base_offset)
        .unwrap_or_else(|| panic!("core scratch binding address overflows"))
}
fn abi_buffer<'a>(
    bindings: &KernelAbiBindings,
    role: KernelAbiAllocationRole,
    env: &'a ExecutionEnvironment<'_, Cuda, CompiledKernel, Device>,
) -> &'a RuntimeBuffer<Buffer> {
    env.buffer(bindings.allocation(role))
}

fn abi_offset(buffer: &RuntimeBuffer<Buffer>) -> usize {
    usize::try_from(buffer.base_offset)
        .unwrap_or_else(|_| panic!("prepared CUDA ABI offset exceeds usize"))
}

fn abi_pointer(buffer: &RuntimeBuffer<Buffer>) -> u64 {
    buffer
        .buffer
        .pointer()
        .checked_add(buffer.base_offset)
        .unwrap_or_else(|| panic!("prepared CUDA ABI address overflows"))
}

fn words_bytes(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn evaluate(value: &seismic_lang::expr::compiled::CompiledNat, values: &InvocationValues) -> u64 {
    value
        .evaluate_u64(values)
        .unwrap_or_else(|error| panic!("prepared CUDA expression failed evaluation: {error:?}"))
}
/// The error of an allocation of `bytes` the driver failed: a device loss,
/// a capacity refusal where the driver is out of memory
/// (`CUDA_ERROR_OUT_OF_MEMORY`), as every backend reports one, else a
/// failure.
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
/// Resolve the initial per-context driver memory baseline for a unified-memory
/// non-Windows CUDA device from NVML's per-process count: uses NVML's exact
/// reading when available, and falls back to `0` (with a diagnostic warning
/// message) when NVML is unavailable or cannot observe this process (for
/// example Jetson/Tegra SoCs without NVML, or a container PID namespace where
/// NVML does not list our PID). Subsequent allocations on the context
/// (`cuMemAlloc`, managed/host-node blocks, modules, stack growth, and graph
/// pools) are still tracked verbatim in `DriverMemory`.
#[cfg(any(not(target_os = "windows"), test))]
fn resolve_context_driver_memory(
    nvml: Result<u64, crate::nvml::ProcessMemoryError>,
) -> (u64, Option<String>) {
    match nvml {
        Ok(bytes) => (bytes, None),
        Err(error) => (
            0,
            Some(format!(
                "{error}; tracking CUDA driver allocations without NVML context baseline"
            )),
        ),
    }
}

/// Where `descriptor`'s memory is the host's, its driver's memory of this
/// process, counted in the process's footprint while held: what its context
/// holds (read from NVML once when available, else `0`), and every allocation
/// made on it. Windows reports no footprint at all.
#[cfg(not(target_os = "windows"))]
fn counted_driver_memory(
    descriptor: &crate::DeviceDescriptor,
) -> Option<Arc<seismic_native_target::process::DriverMemory>> {
    if !descriptor.memory_is_host() {
        return None;
    }
    let ordinal = descriptor.ordinal;
    let uuid = descriptor.uuid;
    let Ok(memory) = seismic_native_target::process::count_driver_memory(
        u128::from_le_bytes(uuid),
        || -> Result<u64, std::convert::Infallible> {
            let (bytes, fallback) = resolve_context_driver_memory(crate::nvml::context_bytes(uuid));
            if let Some(reason) = fallback {
                tracing::warn!(
                    ordinal,
                    reason = %reason,
                    "CUDA unified-memory context baseline unavailable from NVML"
                );
            }
            Ok(bytes)
        },
    );
    Some(memory)
}

#[cfg(target_os = "windows")]
fn counted_driver_memory(
    _descriptor: &crate::DeviceDescriptor,
) -> Option<Arc<seismic_native_target::process::DriverMemory>> {
    None
}

/// Opening the device failed on `error`: busy where the driver is out of
/// memory or another process holds the device ([`DriverError::is_busy`]),
/// stated as the submission's failure.
fn opening_error(error: DriverError) -> TargetError {
    let busy = error.is_busy();
    let reason = if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else {
        ExecutionError::SubmissionFailed(error.to_string())
    }
    .to_string();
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

/// Single-owner CUDA driver error classifier for command, copy, transfer, and
/// graph submission (matching Vulkan's `Device::classify`):
/// - device/context loss -> [`ExecutionError::DeviceLost`]
/// - `CUDA_ERROR_OUT_OF_MEMORY` -> [`ExecutionError::DeviceRefused`] so WDDM /
///   driver OOM during `cuMemcpyDtoDAsync`, `cuLaunchKernel`, event recording,
///   or transfer enqueues surfaces as a typed capacity refusal rather than an
///   unrecoverable submission failure or cache-reclaim invariant panic (#634).
/// - any other error -> [`ExecutionError::SubmissionFailed`].
pub(crate) fn classify_driver_error(
    error: DriverError,
    required: u64,
    reading: impl FnOnce() -> RefusalReading,
) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else if error.code == OUT_OF_MEMORY {
        ExecutionError::DeviceRefused {
            required,
            reading: reading(),
        }
    } else {
        ExecutionError::SubmissionFailed(error.to_string())
    }
}

fn transfer_error(
    error: DriverError,
    bytes: u64,
    reading: impl FnOnce() -> RefusalReading,
) -> ExecutionError {
    classify_driver_error(error, bytes.max(1), reading)
}

pub(crate) fn submission_error(error: DriverError) -> ExecutionError {
    classify_driver_error(error, 0, || RefusalReading::Unread)
}

fn resolve_memory_info(
    cuda: Result<MemoryInfo, ExecutionError>,
    nvml: impl FnOnce() -> Option<crate::nvml::MemorySample>,
) -> Result<MemoryInfo, ExecutionError> {
    match cuda {
        Ok(mut info) => {
            if let Some(sample) = nvml() {
                info.free_bytes = info.free_bytes.min(sample.free);
            }
            Ok(info)
        }
        Err(error @ ExecutionError::DeviceRefused { .. }) => match nvml() {
            Some(sample) => Ok(MemoryInfo {
                free_bytes: sample.free,
                total_bytes: sample.total,
            }),
            None => Err(error),
        },
        Err(error) => Err(error),
    }
}
fn synchronization_error(error: DriverError) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else {
        ExecutionError::SynchronizationFailed(error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{InFlightUploads, PendingStream};
    use crate::driver::DriverError;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    #[derive(Clone)]
    struct MockStream {
        syncs: Arc<AtomicUsize>,
        fail: Arc<AtomicBool>,
    }

    impl MockStream {
        fn new(fail: bool) -> Self {
            Self {
                syncs: Arc::new(AtomicUsize::new(0)),
                fail: Arc::new(AtomicBool::new(fail)),
            }
        }
    }

    impl PendingStream for MockStream {
        fn synchronize(&self) -> Result<(), DriverError> {
            self.syncs.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                Err(DriverError {
                    operation: "stream synchronization",
                    code: 700,
                    description: "illegal address".into(),
                })
            } else {
                Ok(())
            }
        }
    }

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn empty_in_flight_does_not_synchronize_on_drop() {
        let stream = MockStream::new(false);
        let in_flight = InFlightUploads::<MockStream, DropCounter>::new(stream.clone());
        drop(in_flight);
        assert_eq!(stream.syncs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn enqueued_work_without_uploads_synchronizes_on_early_drop() {
        let stream = MockStream::new(false);
        let mut in_flight = InFlightUploads::<MockStream, DropCounter>::new(stream.clone());
        in_flight.mark_enqueued();
        drop(in_flight);
        assert_eq!(stream.syncs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn completed_work_does_not_synchronize_again_on_drop() {
        let stream = MockStream::new(false);
        let mut in_flight = InFlightUploads::<MockStream, DropCounter>::new(stream.clone());
        in_flight.mark_enqueued();
        in_flight.complete().unwrap();
        assert_eq!(stream.syncs.load(Ordering::SeqCst), 1);
        drop(in_flight);
        assert_eq!(stream.syncs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn drop_frees_uploads_when_sync_succeeds_and_leaks_when_sync_fails() {
        let drops = Arc::new(AtomicUsize::new(0));

        let ok_stream = MockStream::new(false);
        let mut ok_in_flight = InFlightUploads::new(ok_stream.clone());
        ok_in_flight.push(DropCounter(drops.clone()));
        drop(ok_in_flight);
        assert_eq!(ok_stream.syncs.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        let err_stream = MockStream::new(true);
        let mut err_in_flight = InFlightUploads::new(err_stream.clone());
        err_in_flight.push(DropCounter(drops.clone()));
        drop(err_in_flight);
        assert_eq!(err_stream.syncs.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn failed_complete_retains_enqueued_flag_so_drop_retries_sync_and_leaks_uploads() {
        let drops = Arc::new(AtomicUsize::new(0));
        let stream = MockStream::new(true);
        let mut in_flight = InFlightUploads::new(stream.clone());
        in_flight.push(DropCounter(drops.clone()));
        assert!(in_flight.complete().is_err());
        assert_eq!(stream.syncs.load(Ordering::SeqCst), 1);
        drop(in_flight);
        assert_eq!(stream.syncs.load(Ordering::SeqCst), 2);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn wddm_non_local_headroom_reserves_submission_margin_and_guards_dxgi_lag() {
        use super::wddm_non_local_headroom;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Zero budget means DXGI reported no non-local cap.
        assert_eq!(wddm_non_local_headroom(0, 0, 0), None);

        // 8 GiB shared GPU budget (16 GB RAM laptop): reserve = 512 MiB.
        assert_eq!(
            wddm_non_local_headroom(8 * GIB, 512 * MIB, 0),
            Some(8 * GIB - 512 * MIB - 512 * MIB)
        );
        // 16 GiB shared GPU budget (32 GB RAM laptop): reserve = 1 GiB.
        assert_eq!(
            wddm_non_local_headroom(16 * GIB, 2 * GIB, 0),
            Some(16 * GIB - GIB - 2 * GIB)
        );
        // 32 GiB shared GPU budget (64 GB RAM workstation): reserve capped at 1 GiB.
        assert_eq!(
            wddm_non_local_headroom(32 * GIB, 0, 0),
            Some(32 * GIB - GIB)
        );
        // Tracked registered host bytes guard against lagging DXGI CurrentUsage.
        assert_eq!(
            wddm_non_local_headroom(16 * GIB, GIB, 12 * GIB),
            Some(16 * GIB - GIB - 12 * GIB)
        );
        // Exhaustion clamps cleanly to 0 without underflow.
        assert_eq!(wddm_non_local_headroom(16 * GIB, 15 * GIB + 512 * MIB, 0), Some(0));
        assert_eq!(wddm_non_local_headroom(16 * GIB, 0, 16 * GIB), Some(0));
        assert_eq!(wddm_non_local_headroom(128 * MIB, 0, 0), Some(0));

        // Continuous and strictly monotone across the 4 GiB and 16 GiB clamp boundaries.
        for &(lo, hi) in &[
            (4 * GIB - 1, 4 * GIB),
            (4 * GIB, 4 * GIB + 1),
            (16 * GIB - 1, 16 * GIB),
            (16 * GIB, 16 * GIB + 1),
        ] {
            let lo_room = wddm_non_local_headroom(lo, 0, 0).unwrap();
            let hi_room = wddm_non_local_headroom(hi, 0, 0).unwrap();
            assert!(
                lo_room <= hi_room && hi_room - lo_room <= 1,
                "wddm_non_local_headroom must be continuous and monotone across {lo} -> {hi}: {lo_room} vs {hi_room}"
            );
        }
    }

    #[test]
    fn transfer_error_preserves_oom_as_device_refused_and_device_loss() {
        use super::{transfer_error, OUT_OF_MEMORY};
        use seismic_compiler::errors::{ExecutionError, RefusalReading};

        let oom = DriverError {
            operation: "upload",
            code: OUT_OF_MEMORY,
            description: "out of memory".into(),
        };
        let mapped = transfer_error(oom, 12, || RefusalReading::DeviceFree {
            free: 4096,
            total: 8 << 30,
        });
        assert!(
            mapped.capacity_refusal().is_some(),
            "CUDA upload OOM must produce a typed capacity refusal, got {mapped:?}"
        );
        assert!(matches!(
            mapped,
            ExecutionError::DeviceRefused {
                required: 12,
                reading: RefusalReading::DeviceFree { free: 4096, total },
            } if total == (8 << 30)
        ));

        let generic = DriverError {
            operation: "upload",
            code: 1, // CUDA_ERROR_INVALID_VALUE
            description: "invalid argument".into(),
        };
        assert!(matches!(
            transfer_error(generic, 12, || RefusalReading::Unread),
            ExecutionError::SubmissionFailed(_)
        ));
    }

    /// Regression for #634: CUDA stream/copy submission OOM (`CUDA_ERROR_OUT_OF_MEMORY`
    /// during `cuMemcpyDtoDAsync` in `Pool::vacate_emptiest`, kernel launch, or transfer
    /// enqueue) must classify as `ExecutionError::DeviceRefused` (never `SubmissionFailed`)
    /// so `Pool::return_freed_inner` defers block vacation instead of panicking reclaim.
    #[test]
    fn submission_error_classifies_device_copy_oom_as_device_refused() {
        use super::{classify_driver_error, submission_error, OUT_OF_MEMORY};
        use seismic_compiler::errors::{ExecutionError, RefusalReading};

        let copy_oom = DriverError {
            operation: "device copy",
            code: OUT_OF_MEMORY,
            description: "out of memory".into(),
        };
        let unsized_refusal = submission_error(copy_oom.clone());
        assert_eq!(
            unsized_refusal.capacity_refusal(),
            Some((0, 0)),
            "CUDA device copy OOM must surface as a typed capacity refusal, got {unsized_refusal:?}"
        );
        assert!(matches!(
            unsized_refusal,
            ExecutionError::DeviceRefused {
                required: 0,
                reading: RefusalReading::Unread,
            }
        ));

        let with_reading = classify_driver_error(copy_oom, 0, || RefusalReading::DeviceFree {
            free: 0,
            total: 32 << 30,
        });
        assert_eq!(with_reading.capacity_refusal(), Some((0, 0)));
        assert!(matches!(
            with_reading,
            ExecutionError::DeviceRefused {
                required: 0,
                reading: RefusalReading::DeviceFree { free: 0, total },
            } if total == (32 << 30)
        ));

        let lost = submission_error(DriverError {
            operation: "device copy",
            code: 700, // CUDA_ERROR_ILLEGAL_ADDRESS
            description: "illegal address".into(),
        });
        assert!(matches!(lost, ExecutionError::DeviceLost(_)));

        let invalid = submission_error(DriverError {
            operation: "device copy",
            code: 1, // CUDA_ERROR_INVALID_VALUE
            description: "invalid value".into(),
        });
        assert!(matches!(invalid, ExecutionError::SubmissionFailed(_)));
    }

    #[test]
    fn small_transfer_staging_threshold_covers_record_tables_and_control_writes() {
        use crate::driver::{use_pinned_transfer_staging, SMALL_TRANSFER_STAGING_BYTES};
        assert!(!use_pinned_transfer_staging(0));
        assert!(use_pinned_transfer_staging(4)); // window index
        assert!(use_pinned_transfer_staging(8)); // single-matrix record table
        assert!(use_pinned_transfer_staging(12)); // write_blocks [blocks, 0, 1]
        assert!(use_pinned_transfer_staging(64)); // 8-matrix record table
        assert!(use_pinned_transfer_staging(SMALL_TRANSFER_STAGING_BYTES));
        assert!(!use_pinned_transfer_staging(SMALL_TRANSFER_STAGING_BYTES + 1));
    }

    #[test]
    fn resolve_memory_info_falls_back_to_nvml_only_on_transient_device_refused() {
        use super::{resolve_memory_info, MemoryInfo};
        use crate::nvml::MemorySample;
        use seismic_compiler::errors::{ExecutionError, RefusalReading};
        const GIB: u64 = 1 << 30;

        let cuda_ok = MemoryInfo { free_bytes: 8 * GIB, total_bytes: 12 * GIB };
        let nvml_tighter = MemorySample { total: 12 * GIB, reserved: 0, free: 6 * GIB };
        let nvml_looser = MemorySample { total: 12 * GIB, reserved: 0, free: 10 * GIB };

        assert_eq!(
            resolve_memory_info(Ok(cuda_ok), || Some(nvml_tighter)).unwrap(),
            MemoryInfo { free_bytes: 6 * GIB, total_bytes: 12 * GIB }
        );
        assert_eq!(
            resolve_memory_info(Ok(cuda_ok), || Some(nvml_looser)).unwrap(),
            cuda_ok
        );
        assert_eq!(resolve_memory_info(Ok(cuda_ok), || None).unwrap(), cuda_ok);

        // Issue #714: transient CUDA_ERROR_OUT_OF_MEMORY from cuMemGetInfo falls
        // back to live NVML sample when available, or preserves DeviceRefused when absent.
        let oom = ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::Unread,
        };
        assert_eq!(
            resolve_memory_info(Err(oom), || Some(nvml_tighter)).unwrap(),
            MemoryInfo { free_bytes: 6 * GIB, total_bytes: 12 * GIB }
        );
        let oom2 = ExecutionError::DeviceRefused {
            required: 0,
            reading: RefusalReading::Unread,
        };
        assert!(matches!(
            resolve_memory_info(Err(oom2), || None),
            Err(ExecutionError::DeviceRefused {
                required: 0,
                reading: RefusalReading::Unread,
            })
        ));

        // Fatal errors (DeviceLost / SubmissionFailed) must NEVER be masked by NVML.
        let mut nvml_called = false;
        let lost = resolve_memory_info(Err(ExecutionError::DeviceLost("device lost".into())), || {
            nvml_called = true;
            Some(nvml_tighter)
        });
        assert!(matches!(lost, Err(ExecutionError::DeviceLost(_))));
        assert!(!nvml_called, "NVML fallback must not run on fatal DeviceLost");
    }

    /// Issue #900 (NVIDIA Jetson Orin / NVML-absent unified-memory CUDA):
    /// when NVML cannot report the context's baseline bytes (`Unavailable` on
    /// Tegra, `Unlisted` in a container PID namespace, `Unsupported`, etc.),
    /// `resolve_context_driver_memory` falls back to a `0` baseline with a
    /// diagnostic reason instead of failing device open, while still preserving
    /// exact NVML counts when available (e.g. GB10) and continuing to track
    /// subsequent driver allocations in `DriverMemory`.
    #[test]
    fn resolve_context_driver_memory_falls_back_when_nvml_unavailable() {
        use super::resolve_context_driver_memory;
        use crate::nvml::ProcessMemoryError;

        // GB10 / bare-metal Linux with NVML: exact baseline, no warning.
        assert_eq!(resolve_context_driver_memory(Ok(262 << 20)), (262 << 20, None));

        // Jetson Orin (no NVML), container PID namespace, or unsupported query:
        // zero context baseline + diagnostic warning, never an error.
        for error in [
            ProcessMemoryError::Unavailable,
            ProcessMemoryError::Unsupported,
            ProcessMemoryError::Query(3),
            ProcessMemoryError::Unlisted { pid: 42 },
            ProcessMemoryError::Unreported { pid: 42 },
        ] {
            let expected_fragment = error.to_string();
            let (bytes, warning) = resolve_context_driver_memory(Err(error));
            assert_eq!(bytes, 0);
            let warning = warning.expect("missing NVML context baseline must emit diagnostic");
            assert!(
                warning.contains(&expected_fragment),
                "warning `{warning}` should include `{expected_fragment}`"
            );
        }

        // Installing DriverMemory with a 0 baseline still tracks allocations verbatim.
        let key = u128::from_le_bytes(*b"jetson-orin-900!");
        let Ok(account) = seismic_native_target::process::count_driver_memory(
            key,
            || -> Result<u64, std::convert::Infallible> {
                Ok(resolve_context_driver_memory(Err(ProcessMemoryError::Unavailable)).0)
            },
        );
        assert_eq!(account.held_bytes(), 0);
        account.allocated(64 << 20);
        assert_eq!(account.held_bytes(), 64 << 20);
        account.freed(64 << 20);
        assert_eq!(account.held_bytes(), 0);
    }
}

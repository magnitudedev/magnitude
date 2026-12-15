//! Minimal dynamically loaded CUDA driver ABI. Symbols are resolved once per
//! process; every owned object keeps its driver and primary context alive.
//! No CUDA headers or libraries are required to build this crate, so it
//! builds on hosts without CUDA and fails at device discovery instead.
//!
//! Every wrapper here has one precondition: it is called with valid handles
//! it produced itself. Violating that from Seismic's own code is a bug of
//! this module (§13.3.3); the driver's own failures are typed
//! [`DriverError`]s.
//!
//! Contexts: the backend uses the device's *primary* context, retained by
//! ordinal. The current-context binding is thread-local driver state, so
//! every entry point makes the context current for the duration of the call
//! ([`Context::enter`]); the context object itself may be shared between
//! threads, which is why the handles below are `Send + Sync`.

use libloading::Library;
use std::ffi::{c_char, c_int, c_uchar, c_uint, c_void, CStr};
use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

type DeferredFlightDone = Box<dyn Fn() -> Result<bool, DriverError> + Send>;

#[derive(Default)]
struct MemoryGateState {
    /// Active compute-stream flights that may park on a host-signaled
    /// `WAIT_VALUE_32` (`DecodeReactor` unified decode flights).
    active_host_gated: u32,
    /// Event-backed completion predicates for launched host-gated flights,
    /// observed via `cuEventQuery` instead of `cuLaunchHostFunc`
    /// (which takes the CUDA driver's context write-lock and can deadlock
    /// against parked `WAIT_VALUE_32` graphs on WDDM).
    deferred_flights: Vec<DeferredFlightDone>,
    /// Threads waiting to enter `Context::changing_memory()`.
    changing_memory_waiting: u32,
    /// True while a thread holds `Context::changing_memory()`.
    changing_memory_active: bool,
}

#[derive(Default)]
struct MemoryGate {
    state: Mutex<MemoryGateState>,
    /// Published under state, also checked on context entry without locking.
    /// A lost gate fence persists across all opens of this primary context.
    failure: OnceLock<DriverError>,
    changed: Condvar,
    /// Lock-free mirror of `state.active_host_gated` so hot-path callers
    /// (such as `EventPool` drop/release and `moves::try_prepare`) can check
    /// without touching the gate mutex while a host-gated flight is active.
    active_host_gated: AtomicU32,
    /// Lock-free mirror of `state.changing_memory_waiting + u32::from(state.changing_memory_active)`
    /// so compute submitters can yield OUTSIDE `device.native.order` whenever
    /// a background memory operation is waiting or active, with a single atomic
    /// load on the uncontended hot path.
    changing_memory_pending: AtomicU32,
}

impl MemoryGate {
    fn check(&self) -> Result<(), DriverError> {
        match self.failure.get() {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    fn quarantine_locked(&self, _state: &mut MemoryGateState, cause: impl fmt::Display) {
        self.failure.get_or_init(|| DriverError {
            operation: "host-gated flight",
            code: 0,
            description: format!("primary context quarantined, completion unknown: {cause}"),
        });
        self.changed.notify_all();
    }

    fn sync_pending_locked(&self, state: &MemoryGateState) {
        let pending = state
            .changing_memory_waiting
            .saturating_add(u32::from(state.changing_memory_active));
        self.changing_memory_pending
            .store(pending, AtomicOrdering::Release);
    }

    /// Pop any completed `deferred_flights`, updating `active_host_gated` and
    /// returning the completed closures so callers drop them OUTSIDE
    /// `self.state` (avoiding re-entering `MemoryGate` from `PooledEvent::drop`).
    fn prune_deferred_locked(&self, state: &mut MemoryGateState) -> Vec<DeferredFlightDone> {
        let mut done = Vec::new();
        if self.failure.get().is_some() {
            return done;
        }
        let mut index = 0;
        while index < state.deferred_flights.len() {
            match state.deferred_flights[index]() {
                Ok(true) => done.push(state.deferred_flights.swap_remove(index)),
                Ok(false) => index += 1,
                Err(error) => {
                    // Keep the event, stream and permit. Retrying a permanent
                    // failure as NOT_READY would block every memory writer.
                    self.quarantine_locked(state, error);
                    break;
                }
            }
        }
        if !done.is_empty() {
            state.active_host_gated -= done.len() as u32;
            self.active_host_gated
                .store(state.active_host_gated, AtomicOrdering::Release);
            if state.active_host_gated == 0 && state.changing_memory_waiting > 0 {
                self.changed.notify_all();
            }
        }
        done
    }
}

pub(crate) struct ChangingMemoryGuard<'a> {
    gate: &'a MemoryGate,
}

impl Drop for ChangingMemoryGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        state.changing_memory_active = false;
        self.gate.sync_pending_locked(&state);
        self.gate.changed.notify_all();
    }
}

/// RAII permit held while a GPU compute stream has an unresolved host-signaled
/// `WAIT_VALUE_32` gate in flight. Defers background CUDA memory-management
/// calls (`Context::changing_memory`: `cuMemAlloc`, `cuMemFree`,
/// `cuMemHostRegister`, `cuMemHostUnregister`, etc.) until the gate is
/// signaled or self-gated, preventing `libcuda.so` context-lock deadlocks.
pub struct HostGatedFlightGuard {
    stack: Arc<StackGrowth>,
    state: FlightState,
}

enum FlightState {
    Reserved,
    Issued,
    Deferred,
}

impl HostGatedFlightGuard {
    /// From the first successful wait onward, dropping the permit without
    /// handing off a fence must fail all waiters, never release the context.
    pub(crate) fn issued(&mut self) {
        self.state = FlightState::Issued;
    }

    /// Transfer this flight permit to `MemoryGate` to be retired automatically
    /// once `done()` returns `Ok(true)` (e.g. a recorded `PooledEvent::query()`),
    /// eliminating `cuLaunchHostFunc` from the decode hot path.
    pub(crate) fn release_when(
        mut self,
        done: impl Fn() -> Result<bool, DriverError> + Send + 'static,
    ) -> Result<(), DriverError> {
        self.state = FlightState::Deferred;
        let gate = &self.stack.memory_gate;
        let retired = {
            let mut state = gate
                .state
                .lock()
                .expect("a device's driver memory gate lock is never poisoned");
            state.deferred_flights.push(Box::new(done));
            let retired = gate.prune_deferred_locked(&mut state);
            // Wake any `changing_memory()` waiter that entered indefinite
            // `wait()` while `deferred_flights` was empty so it transitions to
            // the bounded `wait_timeout` pruning loop for this deferred flight.
            if state.changing_memory_waiting > 0 {
                gate.changed.notify_all();
            }
            retired
        };
        drop(retired);
        gate.check()
    }
}

impl Drop for HostGatedFlightGuard {
    fn drop(&mut self) {
        if matches!(self.state, FlightState::Deferred) {
            return;
        }
        let gate = &self.stack.memory_gate;
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        if matches!(self.state, FlightState::Issued) {
            gate.quarantine_locked(&mut state, "issued wait lost its completion fence");
            return;
        }
        state.active_host_gated -= 1;
        gate.active_host_gated
            .store(state.active_host_gated, AtomicOrdering::Release);
        if state.changing_memory_waiting > 0
            && (state.active_host_gated == 0 || !state.deferred_flights.is_empty())
        {
            gate.changed.notify_all();
        }
    }
}

use seismic_memory::entry::{Backed, Change, Charge, DropInChange, Entry, ScopedDrop, Wiring};

pub type Handle = *mut c_void;
type ResultCode = c_int;

macro_rules! driver {
    (
        $( $field:ident: $ty:ty => $symbol:literal ),* $(,)?;
        optional { $( $optional:ident: $optional_ty:ty => $optional_symbol:literal ),* $(,)? }
    ) => {
        /// Required symbols fail driver loading. Optional symbols belong to
        /// newer driver API versions; their absence is reported by the one
        /// operation that needs them.
        pub(crate) struct Driver {
            $(pub $field:$ty,)*
            $(pub $optional: Option<$optional_ty>,)*
            /// The enqueue calls ([`crate::enqueue`]).
            pub enqueue: crate::enqueue::Enqueue,
            _library: Library,
        }
        impl Driver {
            fn load_library() -> Result<Self, String> {
                #[cfg(target_os = "windows")]
                let names = &["nvcuda.dll"];
                #[cfg(not(target_os = "windows"))]
                let names = &["libcuda.so.1"];
                let mut errors = Vec::new();
                for name in names {
                    // CUDA driver symbols have the documented C ABI. Keeping the
                    // library in `Driver` preserves every copied function pointer.
                    let library = match unsafe { Library::new(name) } {
                        Ok(library) => library,
                        Err(error) => {
                            errors.push(error.to_string());
                            continue;
                        }
                    };
                    unsafe {
                        $(let $field: $ty = *library
                            .get(concat!($symbol, "\0").as_bytes())
                            .map_err(|e| format!("CUDA driver symbol {}: {e}", $symbol))?;)*
                        $(let $optional: Option<$optional_ty> = library
                            .get::<$optional_ty>(concat!($optional_symbol, "\0").as_bytes())
                            .ok()
                            .map(|symbol| *symbol);)*
                        let enqueue = crate::enqueue::Enqueue::load(&library)?;
                        let driver = Self { $($field,)* $($optional,)* enqueue, _library: library };
                        driver.check((driver.init)(0), "initialization").map_err(|e| e.to_string())?;
                        return Ok(driver);
                    }
                }
                Err(format!("CUDA driver unavailable: {}", errors.join("; ")))
            }
        }
    }
}

driver! {
    init: unsafe extern "system" fn(c_uint) -> ResultCode => "cuInit",
    device_count: unsafe extern "system" fn(*mut c_int) -> ResultCode => "cuDeviceGetCount",
    device_get: unsafe extern "system" fn(*mut c_int, c_int) -> ResultCode => "cuDeviceGet",
    device_name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> ResultCode => "cuDeviceGetName",
    device_attribute: unsafe extern "system" fn(*mut c_int, c_int, c_int) -> ResultCode => "cuDeviceGetAttribute",
    device_can_access_peer: unsafe extern "system" fn(*mut c_int, c_int, c_int) -> ResultCode => "cuDeviceCanAccessPeer",
    ctx_enable_peer_access: unsafe extern "system" fn(Handle, c_uint) -> ResultCode => "cuCtxEnablePeerAccess",
    device_total_memory: unsafe extern "system" fn(*mut usize, c_int) -> ResultCode => "cuDeviceTotalMem_v2",
    memory_info: unsafe extern "system" fn(*mut usize, *mut usize) -> ResultCode => "cuMemGetInfo_v2",
    driver_version: unsafe extern "system" fn(*mut c_int) -> ResultCode => "cuDriverGetVersion",
    primary_context_retain: unsafe extern "system" fn(*mut Handle, c_int) -> ResultCode => "cuDevicePrimaryCtxRetain",
    primary_context_release: unsafe extern "system" fn(c_int) -> ResultCode => "cuDevicePrimaryCtxRelease_v2",
    primary_context_state: unsafe extern "system" fn(c_int, *mut c_uint, *mut c_int) -> ResultCode => "cuDevicePrimaryCtxGetState",
    context_get: unsafe extern "system" fn(*mut Handle) -> ResultCode => "cuCtxGetCurrent",
    context_set: unsafe extern "system" fn(Handle) -> ResultCode => "cuCtxSetCurrent",
    context_get_limit: unsafe extern "system" fn(*mut usize, c_int) -> ResultCode => "cuCtxGetLimit",
    context_set_limit: unsafe extern "system" fn(c_int, usize) -> ResultCode => "cuCtxSetLimit",
    stream_create: unsafe extern "system" fn(*mut Handle, c_uint) -> ResultCode => "cuStreamCreate",
    stream_destroy: unsafe extern "system" fn(Handle) -> ResultCode => "cuStreamDestroy_v2",
    stream_query: unsafe extern "system" fn(Handle) -> ResultCode => "cuStreamQuery",
    stream_synchronize: unsafe extern "system" fn(Handle) -> ResultCode => "cuStreamSynchronize",
    event_create: unsafe extern "system" fn(*mut Handle, c_uint) -> ResultCode => "cuEventCreate",
    event_destroy: unsafe extern "system" fn(Handle) -> ResultCode => "cuEventDestroy_v2",
    event_synchronize: unsafe extern "system" fn(Handle) -> ResultCode => "cuEventSynchronize",
    event_query: unsafe extern "system" fn(Handle) -> ResultCode => "cuEventQuery",
    event_elapsed_time: unsafe extern "system" fn(*mut f32, Handle, Handle) -> ResultCode => "cuEventElapsedTime",
    allocate: unsafe extern "system" fn(*mut u64, usize) -> ResultCode => "cuMemAlloc_v2",
    allocate_managed: unsafe extern "system" fn(*mut u64, usize, c_uint) -> ResultCode => "cuMemAllocManaged",
    free: unsafe extern "system" fn(u64) -> ResultCode => "cuMemFree_v2",
    allocate_host: unsafe extern "system" fn(*mut *mut c_void, usize) -> ResultCode => "cuMemAllocHost_v2",
    free_host: unsafe extern "system" fn(*mut c_void) -> ResultCode => "cuMemFreeHost",
    host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> ResultCode => "cuMemHostAlloc",
    host_device_pointer: unsafe extern "system" fn(*mut u64, *mut c_void, c_uint) -> ResultCode => "cuMemHostGetDevicePointer_v2",
    host_register: unsafe extern "system" fn(*mut c_void, usize, c_uint) -> ResultCode => "cuMemHostRegister_v2",
    host_unregister: unsafe extern "system" fn(*mut c_void) -> ResultCode => "cuMemHostUnregister",
    module_load: unsafe extern "system" fn(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> ResultCode => "cuModuleLoadDataEx",
    module_unload: unsafe extern "system" fn(Handle) -> ResultCode => "cuModuleUnload",
    module_function: unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> ResultCode => "cuModuleGetFunction",
    module_global: unsafe extern "system" fn(*mut u64, *mut usize, Handle, *const c_char) -> ResultCode => "cuModuleGetGlobal_v2",
    link_create: unsafe extern "system" fn(c_uint, *mut c_int, *mut *mut c_void, *mut Handle) -> ResultCode => "cuLinkCreate_v2",
    link_add_data: unsafe extern "system" fn(Handle, c_int, *mut c_void, usize, *const c_char, c_uint, *mut c_int, *mut *mut c_void) -> ResultCode => "cuLinkAddData_v2",
    link_complete: unsafe extern "system" fn(Handle, *mut *mut c_void, *mut usize) -> ResultCode => "cuLinkComplete",
    link_destroy: unsafe extern "system" fn(Handle) -> ResultCode => "cuLinkDestroy",
    function_attribute: unsafe extern "system" fn(*mut c_int, c_int, Handle) -> ResultCode => "cuFuncGetAttribute",
    function_set_attribute: unsafe extern "system" fn(Handle, c_int, c_int) -> ResultCode => "cuFuncSetAttribute",
    occupancy_max_active_blocks: unsafe extern "system" fn(*mut c_int, Handle, c_int, usize) -> ResultCode => "cuOccupancyMaxActiveBlocksPerMultiprocessor",
    error_string: unsafe extern "system" fn(ResultCode, *mut *const c_char) -> ResultCode => "cuGetErrorString";
    optional {
        // Driver API 5.5+: stream priority range and prioritized stream creation
        // (used to isolate high-priority decode demand H2D from background copies).
        ctx_get_stream_priority_range: unsafe extern "system" fn(*mut c_int, *mut c_int) -> ResultCode => "cuCtxGetStreamPriorityRange",
        stream_create_with_priority: unsafe extern "system" fn(*mut Handle, c_uint, c_int) -> ResultCode => "cuStreamCreateWithPriority",
        // Driver API 11.7+: a graph node of stream memory operations on a
        // 32-bit word (a host gate's wait, a device signal to the host), and
        // its word and value set on an executable graph.
        graph_add_batch_mem_op_node: unsafe extern "system" fn(*mut Handle, Handle, *const Handle, usize, *const BatchMemOpNodeParams) -> ResultCode => "cuGraphAddBatchMemOpNode",
        graph_exec_batch_mem_op_node_set_params: unsafe extern "system" fn(Handle, Handle, *const BatchMemOpNodeParams) -> ResultCode => "cuGraphExecBatchMemOpNodeSetParams",
        // Driver API 11.7+: batched stream memory operations on a stream.
        stream_batch_mem_op: unsafe extern "system" fn(Handle, c_uint, *mut StreamMemOp, c_uint) -> ResultCode => "cuStreamBatchMemOp_v2",
        // Driver API 8.0+: peer-to-peer link capability attributes.
        device_get_p2p_attribute: unsafe extern "system" fn(*mut c_int, c_int, c_int, c_int) -> ResultCode => "cuDeviceGetP2PAttribute",
        // Driver API 11.1+: event wait node in a graph.
        graph_add_event_wait_node: unsafe extern "system" fn(*mut Handle, Handle, *const Handle, usize, Handle) -> ResultCode => "cuGraphAddEventWaitNode",
        // Driver API 11.4+: identifies the exposed device, including a MIG
        // partition, rather than its parent GPU.
        device_uuid_v2: unsafe extern "system" fn(*mut [u8; 16], c_int) -> ResultCode => "cuDeviceGetUuid_v2",
        // Driver API 10.0+: the OS adapter LUID, supported under WDDM only.
        device_luid: unsafe extern "system" fn(*mut c_char, *mut c_uint, c_int) -> ResultCode
            => "cuDeviceGetLuid",
        // Driver API 12.0+: explicitly built kernel graphs (direct-native replay).
        graph_create: unsafe extern "system" fn(*mut Handle, c_uint) -> ResultCode => "cuGraphCreate",
        graph_add_kernel_node: unsafe extern "system" fn(*mut Handle, Handle, *const Handle, usize, *const KernelNodeParams) -> ResultCode => "cuGraphAddKernelNode_v2",
        graph_instantiate: unsafe extern "system" fn(*mut Handle, Handle, u64) -> ResultCode => "cuGraphInstantiateWithFlags",
        graph_exec_destroy: unsafe extern "system" fn(Handle) -> ResultCode => "cuGraphExecDestroy",
        graph_destroy: unsafe extern "system" fn(Handle) -> ResultCode => "cuGraphDestroy",
        graph_exec_kernel_node_set_params: unsafe extern "system" fn(Handle, Handle, *const KernelNodeParams) -> ResultCode => "cuGraphExecKernelNodeSetParams_v2",
        // Driver API 10.0+: a node that performs a host/device memcpy, and its
        // parameters updated on an executable graph.
        graph_add_memcpy_node: unsafe extern "system" fn(*mut Handle, Handle, *const Handle, usize, *const Memcpy3DParams, Handle) -> ResultCode => "cuGraphAddMemcpyNode",
        graph_exec_memcpy_node_set_params: unsafe extern "system" fn(Handle, Handle, *const Memcpy3DParams, Handle) -> ResultCode => "cuGraphExecMemcpyNodeSetParams",
        // Driver API 11.1+: a node that records an event, and that event set
        // on an executable graph.
        graph_add_event_record_node: unsafe extern "system" fn(*mut Handle, Handle, *const Handle, usize, Handle) -> ResultCode => "cuGraphAddEventRecordNode",
        graph_exec_event_record_node_set_event: unsafe extern "system" fn(Handle, Handle, Handle) -> ResultCode => "cuGraphExecEventRecordNodeSetEvent",
        // Driver API 11.6+: a node of an executable graph enabled or not.
        graph_node_set_enabled: unsafe extern "system" fn(Handle, Handle, c_uint) -> ResultCode => "cuGraphNodeSetEnabled",
        // Driver API 11.1+: a graph executable's device resources set up
        // ahead of its first launch.
        graph_upload: unsafe extern "system" fn(Handle, Handle) -> ResultCode => "cuGraphUpload",
        // Driver API 12.4+: a function loaded now rather than at its first
        // launch, where modules load lazily (`CUDA_MODULE_LOADING`).
        function_load: unsafe extern "system" fn(Handle) -> ResultCode => "cuFuncLoad",
        // Driver API 12.3+: typed graph edges (programmatic dependent launch).
        graph_add_dependencies: unsafe extern "system" fn(Handle, *const Handle, *const Handle, *const EdgeData, usize) -> ResultCode => "cuGraphAddDependencies_v2",
        // Driver API 8.0+: managed memory placement and page-table hints.
        memory_advise: unsafe extern "system" fn(u64, usize, c_int, c_int) -> ResultCode => "cuMemAdvise",
        // Driver API 10.2+: virtual memory management and host-NUMA physical blocks (CUDA 12.2+).
        memory_granularity: unsafe extern "system" fn(*mut usize, *const AllocationProperties, c_uint) -> ResultCode => "cuMemGetAllocationGranularity",
        address_reserve: unsafe extern "system" fn(*mut u64, usize, usize, u64, u64) -> ResultCode => "cuMemAddressReserve",
        address_free: unsafe extern "system" fn(u64, usize) -> ResultCode => "cuMemAddressFree",
        physical_create: unsafe extern "system" fn(*mut u64, usize, *const AllocationProperties, u64) -> ResultCode => "cuMemCreate",
        physical_release: unsafe extern "system" fn(u64) -> ResultCode => "cuMemRelease",
        map: unsafe extern "system" fn(u64, usize, usize, u64, u64) -> ResultCode => "cuMemMap",
        unmap: unsafe extern "system" fn(u64, usize) -> ResultCode => "cuMemUnmap",
        set_access: unsafe extern "system" fn(u64, usize, *const AccessDescription, usize) -> ResultCode => "cuMemSetAccess",
    }
}

// The driver's function pointers and the loaded library are plain data; the
// CUDA driver API is documented thread-safe.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

static DRIVER: OnceLock<Result<Arc<Driver>, String>> = OnceLock::new();

impl Driver {
    /// The process-wide driver, loaded on first use. A host without a usable
    /// driver reports the loader's message.
    pub fn load() -> Result<Arc<Self>, String> {
        DRIVER
            .get_or_init(|| Self::load_library().map(Arc::new))
            .clone()
    }

    pub fn check(&self, result: ResultCode, operation: &'static str) -> Result<(), DriverError> {
        if result == 0 {
            return Ok(());
        }
        let mut text = std::ptr::null();
        let description = unsafe {
            if (self.error_string)(result, &mut text) == 0 && !text.is_null() {
                CStr::from_ptr(text).to_string_lossy().into_owned()
            } else {
                "unknown driver error".into()
            }
        };
        Err(DriverError {
            operation,
            code: result,
            description,
        })
    }

    /// Whether the device's primary context exists in this process.
    #[cfg_attr(target_os = "windows", allow(dead_code))]
    pub fn primary_context_active(&self, ordinal: c_int) -> Result<bool, DriverError> {
        let (mut flags, mut active) = (0, 0);
        unsafe {
            self.check(
                (self.primary_context_state)(ordinal, &mut flags, &mut active),
                "primary context state",
            )?;
        }
        Ok(active != 0)
    }

    /// The driver's API version (`cuDriverGetVersion`): also the release of
    /// its PTX JIT compiler ([`compile_image`]).
    pub fn version(&self) -> Result<i32, DriverError> {
        let mut version = 0;
        unsafe {
            self.check((self.driver_version)(&mut version), "driver version")?;
        }
        Ok(version)
    }

    /// One `cuDeviceGetAttribute` query.
    pub fn attribute(&self, key: c_int, device: c_int) -> Result<i32, DriverError> {
        let mut value = 0;
        unsafe {
            self.check(
                (self.device_attribute)(&mut value, key, device),
                "device attribute",
            )?;
        }
        Ok(value)
    }

    /// `cuDeviceCanAccessPeer`: whether `device` can directly access `peer`'s
    /// memory over PCIe P2P or NVLink.
    pub fn can_access_peer(&self, device: c_int, peer: c_int) -> Result<bool, DriverError> {
        let mut can_access = 0;
        unsafe {
            self.check(
                (self.device_can_access_peer)(&mut can_access, device, peer),
                "peer access query",
            )?;
        }
        Ok(can_access != 0)
    }

    /// `cuDeviceGetP2PAttribute`: query one P2P link attribute between `src`
    /// and `dst` ordinals. Returns `Ok(None)` if the driver predates CUDA 8.0.
    pub fn p2p_attribute(
        &self,
        attrib: c_int,
        src: c_int,
        dst: c_int,
    ) -> Result<Option<i32>, DriverError> {
        let Some(query) = self.device_get_p2p_attribute else {
            return Ok(None);
        };
        let mut value = 0;
        unsafe {
            self.check(query(&mut value, attrib, src, dst), "P2P attribute query")?;
        }
        Ok(Some(value))
    }
}

/// One failed driver call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverError {
    pub operation: &'static str,
    pub code: i32,
    pub description: String,
}

impl DriverError {
    // CUDA result codes are nonnegative. A local refusal happens before CUDA
    // sees the request and must remain distinguishable from a driver OOM.
    pub(crate) const LEDGER_REFUSED: i32 = i32::MIN;

    /// The allocation did not fit, either in the ledger or on the device.
    pub fn is_capacity_refusal(&self) -> bool {
        matches!(self.code, Self::LEDGER_REFUSED | 2)
    }

    /// CUDA result codes that mean the device or its context is gone
    /// (`CUDA_ERROR_DEINITIALIZED`, `_ILLEGAL_ADDRESS`, `_LAUNCH_TIMEOUT`,
    /// `_LAUNCH_FAILED`, `_ASSERT`, `_HARDWARE_STACK_ERROR`,
    /// `_ILLEGAL_INSTRUCTION`, `_MISALIGNED_ADDRESS`, `_INVALID_ADDRESS_SPACE`,
    /// `_INVALID_PC`, `_ECC_UNCORRECTABLE`, `_DEVICE_UNAVAILABLE`).
    pub fn is_device_loss(&self) -> bool {
        matches!(
            self.code,
            4 | 46 | 214 | 700 | 702 | 710 | 714 | 715 | 716 | 717 | 718 | 719
        )
    }

    /// CUDA result codes that mean the device cannot be had now but may be
    /// later: the driver is out of memory (`CUDA_ERROR_OUT_OF_MEMORY`), or
    /// another process holds the device (`CUDA_ERROR_DEVICE_UNAVAILABLE`,
    /// as an exclusive-process device is).
    pub fn is_busy(&self) -> bool {
        self.is_capacity_refusal() || self.code == 46
    }
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CUDA {}: {} ({})",
            self.operation, self.description, self.code
        )
    }
}

impl std::error::Error for DriverError {}

/// Pre-allocated pinned host bounce page owned by a [`Context`] for small
/// synchronous uploads and downloads on `context.transfer`, avoiding per-call
/// driver unpinned-staging allocations (especially under Windows WDDM shared-
/// memory pressure) while keeping every transfer strictly on `context.transfer`
/// and synchronized to device completion via `cuEventSynchronize`.
struct SmallTransferStaging {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: Access is serialized by `ContextInner::small_transfer_staging`'s
// `Mutex`, and the underlying `cuMemAllocHost_v2` buffer remains valid until
// freed in `ContextInner::before_drop` after `context.transfer` is destroyed.
unsafe impl Send for SmallTransferStaging {}

pub(crate) struct ContextInner {
    pub driver: Arc<Driver>,
    raw: Handle,
    ordinal: c_int,
    /// A non-blocking stream for synchronous host reads. A read waits for
    /// its producer through the runtime's access fences; on the legacy
    /// default stream it would also wait for every later queued launch of
    /// the blocking execution streams (a pipelined next step).
    transfer: Handle,
    /// Pre-allocated `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING` events
    /// reused by [`Context::synchronize`] and [`transfer_and_sync`] so uploads,
    /// downloads, and stream waits never call `cuEventCreate` or
    /// `cuEventDestroy_v2` while a host-gated compute flight is active
    /// (avoiding driver context lock deadlocks on Windows WDDM).
    blocking_events: std::sync::Mutex<Vec<Handle>>,
    /// Pre-allocated pinned host bounce page (`SMALL_TRANSFER_STAGING_BYTES`)
    /// for small synchronous uploads/downloads on `context.transfer`.
    small_transfer_staging: std::sync::Mutex<Option<SmallTransferStaging>>,
    /// Where the device's memory is the host's, what the driver holds for
    /// the process outside its resident set: each allocation below adds
    /// itself as it is made and takes itself off as it is freed (device
    /// memory, graphs' driver memory;
    /// `cuMemHostAlloc` memory is resident shared memory, in the footprint
    /// already). Set once, at the device's opening.
    pub(crate) driver_memory: OnceLock<Arc<seismic_native_target::process::DriverMemory>>,
    /// The device's own entry (`Context::charge_own_to`): the stack the
    /// driver grew beyond `RESERVED_STACK_BYTES` and the modules loaded on
    /// the device are charged to it, the stack's charges held while this
    /// context lives, each module's while it is loaded.
    own_entry: OnceLock<Arc<dyn Entry>>,
    /// The device's stack growth, shared by every context on it.
    stack: Arc<StackGrowth>,
    /// The per-thread stack this context's retain of the primary context is
    /// known to reserve: it only grows while the retain holds, as the
    /// driver's limit does (a primary context reset on its last release
    /// takes the default again, for a later retain to raise).
    stack_limit: std::sync::atomic::AtomicUsize,
    /// The driver's stack limit calls (queries and raises) this context made.
    #[cfg(test)]
    limit_calls: std::sync::atomic::AtomicUsize,
    /// Context-lifetime stack growth recorded in `driver_memory` and its ledger
    /// charges; freed from `driver_memory` in `before_drop` alongside
    /// `graph_charge`.
    stack_charges: std::sync::Mutex<(u64, Vec<Charge>)>,
    /// Context-lifetime high-water mark and retained ledger charge for
    /// instantiated CUDA graphs (`graph_cost::GraphPool`): CUDA retains
    /// destroyed graph memory until the context is released, so this charge
    /// only grows while the context lives and drops inside `ScopedDrop`.
    graph_charge: std::sync::Mutex<(u64, Option<Charge>)>,
    /// Live host bytes currently registered with `cuMemHostRegister` on this
    /// context (`crate::registered::RegisteredBlock`), used alongside DXGI
    /// `NON_LOCAL` usage to guard against counter lag when sizing WDDM host
    /// tier headroom.
    registered_host_bytes: std::sync::atomic::AtomicU64,
}

/// The retained primary context of one device ordinal.
pub(crate) struct Context(ScopedDrop<ContextInner>);

impl std::ops::Deref for Context {
    type Target = ContextInner;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Context {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

// The raw handle is an opaque driver object usable from any thread once made
// current there (`enter`).
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    pub(crate) fn supports_graph_batch_mem_op(&self) -> bool {
        self.driver.graph_add_batch_mem_op_node.is_some()
            && self.driver.graph_exec_batch_mem_op_node_set_params.is_some()
    }

    /// Ordinal `ordinal`'s primary context.
    pub fn retain(driver: Arc<Driver>, ordinal: c_int) -> Result<Arc<Self>, DriverError> {
        let stack = stack_growth(ordinal);
        stack.memory_gate.check()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            driver.check(
                (driver.primary_context_retain)(&mut raw, ordinal),
                "primary context retain",
            )?;
        }
        let mut context = Self(ScopedDrop::new(ContextInner {
            driver,
            raw,
            ordinal,
            transfer: std::ptr::null_mut(),
            blocking_events: std::sync::Mutex::new(Vec::new()),
            small_transfer_staging: std::sync::Mutex::new(None),
            driver_memory: OnceLock::new(),
            own_entry: OnceLock::new(),
            stack,
            stack_limit: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            limit_calls: std::sync::atomic::AtomicUsize::new(0),
            stack_charges: std::sync::Mutex::new((0, Vec::new())),
            graph_charge: std::sync::Mutex::new((0, None)),
            registered_host_bytes: std::sync::atomic::AtomicU64::new(0),
        }));
        context.transfer = {
            let _current = context.enter()?;
            let mut stream = std::ptr::null_mut();
            unsafe { context.driver.check((context.driver.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING), "transfer stream creation")? };
            // Pre-warm blocking sync events and one pinned staging page while
            // the context is idle so runtime uploads/downloads/waits never call
            // `cuEventCreate` / `cuEventDestroy_v2` or allocate transient
            // unpinned staging during active flights.
            let mut events = Vec::with_capacity(2);
            for _ in 0..2 {
                let mut event = std::ptr::null_mut();
                if unsafe {
                    (context.driver.event_create)(&mut event, EVENT_BLOCKING_SYNC | EVENT_DISABLE_TIMING)
                } == 0
                    && !event.is_null()
                {
                    events.push(event);
                }
            }
            *context
                .blocking_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = events;
            let mut staging_ptr = std::ptr::null_mut();
            let staging = if unsafe {
                (context.driver.allocate_host)(&mut staging_ptr, SMALL_TRANSFER_STAGING_BYTES)
            } == 0
                && !staging_ptr.is_null()
            {
                Some(SmallTransferStaging {
                    ptr: staging_ptr.cast::<u8>(),
                    len: SMALL_TRANSFER_STAGING_BYTES,
                })
            } else {
                None
            };
            *context
                .small_transfer_staging
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = staging;
            stream
        };
        context.raise_stack(RESERVED_STACK_BYTES)?;
        Ok(Arc::new(context))
    }

    /// Borrow a pooled `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING`
    /// handle for this context, creating one only on pool miss. Caller must
    /// have already entered this context and must return the handle via
    /// [`Self::release_blocking_event`].
    fn acquire_blocking_event(&self, what: &'static str) -> Result<Handle, DriverError> {
        if let Some(event) = self
            .blocking_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
        {
            return Ok(event);
        }
        let mut event = std::ptr::null_mut();
        unsafe {
            self.driver.check(
                (self.driver.event_create)(&mut event, EVENT_BLOCKING_SYNC | EVENT_DISABLE_TIMING),
                what,
            )?
        };
        Ok(event)
    }

    /// Return a `CU_EVENT_BLOCKING_SYNC` handle to this context's pool so it
    /// is never destroyed via `cuEventDestroy_v2` during active flights.
    fn release_blocking_event(&self, event: Handle) {
        if !event.is_null() {
            self.blocking_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(event);
        }
    }

    /// Wait for every command queued on `stream` to complete, the thread
    /// sleeping: a blocking event ([`EVENT_BLOCKING_SYNC`]) recorded behind
    /// them. This is the one way the host waits for a stream.
    pub(crate) fn synchronize(&self, stream: Handle, what: &'static str) -> Result<(), DriverError> {
        let _current = self.enter()?;
        let event = self.acquire_blocking_event(what)?;
        let waited = self
            .driver
            .check(unsafe { self.enqueue().event_record(event, stream) }, what)
            .and_then(|()| self.driver.check(unsafe { (self.driver.event_synchronize)(event) }, what));
        self.release_blocking_event(event);
        waited
    }

    /// The driver's enqueue calls ([`crate::enqueue::Enqueue`]), the one way
    /// device work is enqueued.
    pub(crate) fn enqueue(&self) -> &crate::enqueue::Enqueue {
        &self.driver.enqueue
    }

    pub(crate) fn record_registered_host_bytes(&self, bytes: u64) {
        self.registered_host_bytes
            .fetch_add(bytes, AtomicOrdering::Relaxed);
    }

    pub(crate) fn release_registered_host_bytes(&self, bytes: u64) {
        self.registered_host_bytes
            .fetch_sub(bytes, AtomicOrdering::Relaxed);
    }

    pub(crate) fn registered_host_bytes(&self) -> u64 {
        self.registered_host_bytes.load(AtomicOrdering::Relaxed)
    }

    /// Raises the per-thread stack the driver reserves for this device in
    /// this process to at least `bytes`, returning the device memory the
    /// raise took. The driver reserves stack for every thread the device
    /// can hold at once and grows it, never shrinks it, at the first launch
    /// of a function that needs more; raising it here makes that growth
    /// happen at a known moment instead.
    ///
    /// A function the stack already covers costs no driver call and takes
    /// no lock: this context's known limit is read first
    /// ([`Context::stack_limit`]). A growth, which synchronizes the device,
    /// is serialized only with the device's other measured driver calls
    /// (its growths and module loads, [`Context::taken_by`]), so its free
    /// memory before and after is the raise's own, and never with work on
    /// any other device.
    fn raise_stack(&self, bytes: usize) -> Result<u64, DriverError> {
        if self.stack_limit.load(std::sync::atomic::Ordering::Acquire) >= bytes {
            return Ok(0);
        }
        let driver = &self.driver;
        let mut limit = 0usize;
        {
            let _current = self.enter()?;
            #[cfg(test)]
            self.limit_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            unsafe {
                driver.check(
                    (driver.context_get_limit)(&mut limit, CU_LIMIT_STACK_SIZE),
                    "stack limit query",
                )?;
            }
        }
        self.stack_limit.fetch_max(limit, std::sync::atomic::Ordering::AcqRel);
        if limit >= bytes {
            return Ok(0);
        }
        let (raised, taken) = self.taken_by(|| {
            if self.stack_limit.load(std::sync::atomic::Ordering::Acquire) >= bytes {
                return Ok(false);
            }
            #[cfg(test)]
            self.limit_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            unsafe {
                driver.check(
                    (driver.context_set_limit)(CU_LIMIT_STACK_SIZE, bytes),
                    "stack limit raise",
                )?;
            }
            self.stack_limit.fetch_max(bytes, std::sync::atomic::Ordering::AcqRel);
            Ok(true)
        })?;
        Ok(if raised { taken } else { 0 })
    }

    /// Run `work`, driver calls that take device memory no allocation of
    /// ours reports (a stack raise, a module's load), on this context, and
    /// read what they took: the device's free memory before and after,
    /// serialized with every other such call, and with every allocation and
    /// free of ours, on the device in the process ([`Self::changing_memory`]):
    /// no change of ours but `work` lies in the window.
    ///
    /// The device's free memory is device-wide, so other programs' moves in
    /// the window are not excluded, and the reading is a bound on what
    /// `work` took, not the exact figure: another program's allocation in
    /// the window reads as taken by `work`, at most what it allocated, and
    /// another's free reads as less taken, at least nothing (the work only
    /// takes).
    fn taken_by<T>(&self, work: impl FnOnce() -> Result<T, DriverError>) -> Result<(T, u64), DriverError> {
        let _measuring = self.changing_memory()?;
        let _current = self.enter()?;
        let driver = &self.driver;
        let free = || {
            let (mut free, mut total) = (0usize, 0usize);
            unsafe {
                driver
                    .check((driver.memory_info)(&mut free, &mut total), "memory info")
                    .map(|()| free as u64)
            }
        };
        let before = free()?;
        let done = work()?;
        Ok((done, before.saturating_sub(free()?)))
    }

    /// Held across every driver call of ours that takes or frees memory on
    /// this context's device (`cuMemAlloc` and `cuMemFree`, pinned and
    /// registered host memory, a module's load and unload, a graph's
    /// instantiation and destruction, a stack raise): one at a time on the
    /// device in the process, and never while a compute stream has an
    /// unresolved host-signaled `WAIT_VALUE_32` gate in flight (which would
    /// deadlock inside `libcuda.so`'s context lock).
    pub(crate) fn changing_memory(&self) -> Result<ChangingMemoryGuard<'_>, DriverError> {
        self.stack.changing_memory()
    }

    /// Non-blocking variant of [`Self::changing_memory`]: acquires the
    /// exclusive memory-change permit iff no host-gated `WAIT_VALUE_32` flight
    /// and no other memory change is active, otherwise returns `None`
    /// immediately.
    pub(crate) fn try_changing_memory(&self) -> Result<Option<ChangingMemoryGuard<'_>>, DriverError> {
        self.stack.try_changing_memory()
    }

    /// Acquire a shared permit before submitting a compute-stream flight that
    /// may park on a host-signaled `WAIT_VALUE_32` gate. Waits for any active
    /// `changing_memory()` call (or any waiting `changing_memory()` call once
    /// `active_host_gated == 0`), then blocks subsequent `changing_memory()`
    /// calls until this guard is dropped or its deferred completion predicate
    /// retires. Never blocks on `changing_memory_waiting > 0` while another
    /// host-gated flight is still active (`active_host_gated > 0`), so a
    /// submitter holding `device.native.order` can never block a
    /// `NativeQueue::Fill` answerer needed to retire the active flight.
    pub(crate) fn begin_host_gated_flight(&self) -> Result<HostGatedFlightGuard, DriverError> {
        StackGrowth::begin_host_gated_flight(&self.stack)
    }

    /// A cross-rank coordinator could not release this stream's start gate.
    /// Even a successfully recorded completion event may now stay pending.
    pub(crate) fn quarantine_host_gate(&self, cause: &str) {
        self.stack.quarantine_host_gate(cause);
    }

    /// Lock-free check for whether any `Context::changing_memory()` call is
    /// currently waiting or active on this device.
    pub(crate) fn has_changing_memory_pending(&self) -> bool {
        self.stack.has_changing_memory_pending()
    }

    /// Wait (without holding `device.native.order` or any `HostGatedFlightGuard`)
    /// until all active and waiting `Context::changing_memory()` calls have
    /// completed. Provides writer priority for background memory operations
    /// while keeping `device.native.order` free for `NativeQueue::Fill`
    /// answerers.
    pub(crate) fn wait_for_changing_memory(&self) {
        self.stack.wait_for_changing_memory();
    }

    /// Whether any compute-stream flight that may park on a host-signaled
    /// `WAIT_VALUE_32` gate is currently active on this device.
    pub(crate) fn has_active_host_gated_flight(&self) -> bool {
        let gate = &self.stack.memory_gate;
        if gate.active_host_gated.load(AtomicOrdering::Acquire) == 0 {
            return false;
        }
        let retired = if let Ok(mut state) = gate.state.try_lock() {
            gate.prune_deferred_locked(&mut state)
        } else {
            Vec::new()
        };
        drop(retired);
        gate.active_host_gated.load(AtomicOrdering::Acquire) > 0
    }

    /// Charge the driver memory of this context's device that no
    /// allocation reports to `entry`, its device store's own entry: the
    /// stack the driver holds beyond `RESERVED_STACK_BYTES`, what the
    /// process's earlier contexts grew it to now and each later growth as a
    /// function loaded here takes it, and each module loaded here from now
    /// while it is loaded ([`load_module`]). Called once, at the device's
    /// opening.
    pub(crate) fn charge_own_to(&self, entry: Arc<dyn Entry>) {
        // Memory the process's earlier contexts took, recorded now: a change
        // of its own, with no effect of this call beside it.
        let change = entry.change();
        let mut charges = self.stack_charges();
        charges.1.push(Charge::took(&change, &entry, self.stack.bytes(), Wiring::Pageable));
        assert!(
            self.own_entry.set(entry).is_ok(),
            "a context's driver memory is charged to one entry, at its device's opening"
        );
    }

    fn stack_charges(&self) -> std::sync::MutexGuard<'_, (u64, Vec<Charge>)> {
        self.stack_charges
            .lock()
            .expect("the stack charge lock is never poisoned")
    }

    /// Reserves the stack `function` needs before it first runs. What a
    /// reservation beyond `RESERVED_STACK_BYTES` takes is device memory no
    /// allocation charges: the driver keeps it for the life of the process
    /// (`stack_growth`), and this context charges it to its device store's
    /// own entry and, where the device's memory is the host's, to the driver
    /// memory.
    pub(crate) fn reserve_function_stack(&self, name: &str, function: Handle) -> Result<(), DriverError> {
        let mut local = 0;
        {
            let _current = self.enter()?;
            unsafe {
                self.driver.check(
                    (self.driver.function_attribute)(&mut local, LOCAL_SIZE_BYTES, function),
                    "native function attribute",
                )?;
            }
        }
        // The raise and the record of what it took are one change.
        let change = self.own_entry.get().map(|entry| (entry, entry.change()));
        let taken = self.raise_stack(usize::try_from(local).unwrap_or(0))?;
        if taken > 0 {
            self.stack.grew(taken);
            let mut stack = self.stack_charges();
            if let Some(memory) = self.driver_memory.get() {
                memory.allocated(taken);
                stack.0 = stack.0.saturating_add(taken);
            }
            if let Some((entry, change)) = &change {
                stack.1.push(Charge::took(change, entry, taken, Wiring::Pageable));
            }
        }
        if local > 1024 || taken > 0 {
            tracing::info!(
                kernel = name,
                local_bytes = local,
                taken_bytes = taken,
                stack_limit = self.stack_limit.load(std::sync::atomic::Ordering::Acquire),
                "CUDA kernel local stack reservation"
            );
        }
        Ok(())
    }

    /// Raise the context-lifetime charge held for instantiated graphs to
    /// `peak_bytes`: CUDA retains destroyed graph memory until the context is
    /// released, so this charge only grows while the context lives and drops
    /// in [`Context::drop`] alongside `stack_charges`.
    pub(crate) fn grow_graph_charge(&self, change: &Change, entry: &Arc<dyn Entry>, peak_bytes: u64) {
        let mut guard = self
            .graph_charge
            .lock()
            .expect("the graph charge lock is never poisoned");
        if peak_bytes <= guard.0 {
            return;
        }
        let delta = peak_bytes - guard.0;
        guard.0 = peak_bytes;
        // Take the new charge before dropping the old one so the entry never
        // dips below either.
        let next = Charge::took(change, entry, peak_bytes, Wiring::Pageable);
        drop(guard.1.replace(next));
        self.driver_allocated(delta);
        if delta >= (32 << 20) {
            tracing::info!(
                delta_bytes = delta,
                peak_bytes,
                "CUDA context graph pool charge grew"
            );
        }
    }

    pub fn ordinal(&self) -> c_int {
        self.ordinal
    }

    /// The raw `CUcontext` handle.
    pub(crate) fn raw(&self) -> Handle {
        self.raw
    }

    /// The driver allocated `bytes` outside the resident set
    /// ([`Context::driver_memory`]).
    pub(crate) fn driver_allocated(&self, bytes: u64) {
        if let Some(memory) = self.driver_memory.get() {
            memory.allocated(bytes);
        }
    }

    /// The driver freed `bytes` it allocated ([`Context::driver_allocated`]).
    pub(crate) fn driver_freed(&self, bytes: u64) {
        if let Some(memory) = self.driver_memory.get() {
            memory.freed(bytes);
        }
    }
}

impl ContextInner {
    /// Rejects new work once this primary context's memory gate has been
    /// quarantined by an incomplete host-gated flight.
    pub(crate) fn check_memory_gate(&self) -> Result<(), DriverError> {
        self.stack.memory_gate.check()
    }

    /// Makes this context current on the calling thread until the guard
    /// drops, restoring the previous binding afterwards.
    pub fn enter(&self) -> Result<Current<'_>, DriverError> {
        self.check_memory_gate()?;
        let mut previous = std::ptr::null_mut();
        unsafe {
            self.driver.check(
                (self.driver.context_get)(&mut previous),
                "current context query",
            )?;
            let switched = previous != self.raw;
            if switched {
                self.driver
                    .check((self.driver.context_set)(self.raw), "set current context")?;
            }
            Ok(Current {
                driver: &self.driver,
                previous,
                active: self.raw,
                switched,
            })
        }
    }
}

impl DropInChange for ContextInner {
    fn drop_entry(&self) -> Option<&Arc<dyn Entry>> {
        self.own_entry.get()
    }

    /// The context's release, which returns the stack and retained graph pool
    /// memory it holds, runs before the fields' charges drop inside one change.
    fn before_drop(&mut self) {
        if self.stack.memory_gate.failure.get().is_some() {
            // A parked wait may still reference context-owned storage.
            // Do not destroy streams, release the primary context or its charges.
            std::mem::forget(std::mem::take(self.stack_charges.get_mut().unwrap()));
            std::mem::forget(std::mem::take(self.graph_charge.get_mut().unwrap()));
            return;
        }
        let blocking_events = std::mem::take(
            &mut *self
                .blocking_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let small_transfer_staging = self
            .small_transfer_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if !self.transfer.is_null() || !blocking_events.is_empty() || small_transfer_staging.is_some() {
            if let Ok(_current) = self.enter() {
                for event in blocking_events {
                    if !event.is_null() {
                        unsafe {
                            (self.driver.event_destroy)(event);
                        }
                    }
                }
                if !self.transfer.is_null() {
                    unsafe {
                        (self.driver.stream_destroy)(self.transfer);
                    }
                }
                if let Some(staging) = small_transfer_staging {
                    unsafe {
                        (self.driver.free_host)(staging.ptr.cast());
                    }
                }
            }
        }
        unsafe {
            (self.driver.primary_context_release)(self.ordinal);
        }
        let stack_bytes = {
            let mut guard = self
                .stack_charges
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::replace(&mut guard.0, 0)
        };
        let graph_peak = {
            let mut guard = self
                .graph_charge
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::replace(&mut guard.0, 0)
        };
        let retained = stack_bytes.saturating_add(graph_peak);
        if retained > 0 {
            if let Some(memory) = self.driver_memory.get() {
                memory.freed(retained);
            }
        }
    }
}

/// `CU_LIMIT_STACK_SIZE`.
const CU_LIMIT_STACK_SIZE: c_int = 0;
/// `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`: a function's per-thread local
/// memory, its stack frame included.
const LOCAL_SIZE_BYTES: c_int = 3;

/// The per-thread stack every context of the process reserves when it is
/// retained, before anything measures the device: matches CUDA's default
/// 1024-byte stack limit (all tuned DS4/Qwen kernels stay well under 1024 B,
/// e.g. `<= 96 B` on SM120/SM86), avoiding ~340 MiB of unnecessary pre-reserved
/// stack on 170-SM GPUs while [`Context::reserve_function_stack`] still raises
/// the limit dynamically for any kernel whose `LOCAL_SIZE_BYTES` exceeds it.
pub(crate) const RESERVED_STACK_BYTES: usize = 1024;

/// Device memory the process's stack reservation took beyond
/// `RESERVED_STACK_BYTES`, per device ordinal: the driver keeps it for the
/// life of the process, whichever context grew it.
#[derive(Default)]
pub(crate) struct StackGrowth {
    bytes: std::sync::atomic::AtomicU64,
    // Shared across all opens of this CUDA primary context. Fill, memory
    // changes and ordinary queue submission never need the cohort lock.
    collective_issue: Mutex<()>,
    /// Coordinates exclusive driver memory calls (`Context::changing_memory`,
    /// `Context::taken_by`) with active host-gated `WAIT_VALUE_32` flights
    /// (`Context::begin_host_gated_flight`): one memory change at a time on
    /// the device in the process, and never concurrent with an unresolved
    /// host-signaled GPU gate.
    memory_gate: MemoryGate,
}

impl StackGrowth {
    fn grew(&self, bytes: u64) {
        self.bytes
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn changing_memory(&self) -> Result<ChangingMemoryGuard<'_>, DriverError> {
        let gate = &self.memory_gate;
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        state.changing_memory_waiting += 1;
        gate.sync_pending_locked(&state);
        loop {
            let retired = gate.prune_deferred_locked(&mut state);
            if !retired.is_empty() {
                drop(state);
                drop(retired);
                state = gate
                    .state
                    .lock()
                    .expect("a device's driver memory gate lock is never poisoned");
                continue;
            }
            if let Err(error) = gate.check() {
                state.changing_memory_waiting -= 1;
                gate.sync_pending_locked(&state);
                gate.changed.notify_all();
                return Err(error);
            }
            if !state.changing_memory_active && state.active_host_gated == 0 {
                break;
            }
            if state.active_host_gated > 0 && !state.deferred_flights.is_empty() {
                let (guard, _) = gate
                    .changed
                    .wait_timeout(state, Duration::from_micros(200))
                    .expect("a device's driver memory gate lock is never poisoned");
                state = guard;
            } else {
                state = gate
                    .changed
                    .wait(state)
                    .expect("a device's driver memory gate lock is never poisoned");
            }
        }
        state.changing_memory_waiting -= 1;
        state.changing_memory_active = true;
        gate.sync_pending_locked(&state);
        drop(state);
        Ok(ChangingMemoryGuard { gate })
    }

    fn try_changing_memory(&self) -> Result<Option<ChangingMemoryGuard<'_>>, DriverError> {
        let gate = &self.memory_gate;
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        let retired = gate.prune_deferred_locked(&mut state);
        if !retired.is_empty() {
            drop(state);
            drop(retired);
            state = gate
                .state
                .lock()
                .expect("a device's driver memory gate lock is never poisoned");
        }
        gate.check()?;
        if state.changing_memory_active || state.active_host_gated > 0 {
            return Ok(None);
        }
        state.changing_memory_active = true;
        gate.sync_pending_locked(&state);
        drop(state);
        Ok(Some(ChangingMemoryGuard { gate }))
    }

    fn quarantine_host_gate(&self, cause: &str) {
        let gate = &self.memory_gate;
        let mut state = gate.state.lock()
            .expect("a device's driver memory gate lock is never poisoned");
        gate.quarantine_locked(&mut state, cause);
    }

    fn has_changing_memory_pending(&self) -> bool {
        self.memory_gate
            .changing_memory_pending
            .load(AtomicOrdering::Acquire)
            > 0
    }

    fn wait_for_changing_memory(&self) {
        let gate = &self.memory_gate;
        if gate.changing_memory_pending.load(AtomicOrdering::Acquire) == 0 {
            return;
        }
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        while state.changing_memory_active || state.changing_memory_waiting > 0 {
            // Context entry will report the original error. No pending
            // writer may recover a permit by waiting on a quarantined gate.
            if gate.failure.get().is_some() {
                return;
            }
            let pruned = gate.prune_deferred_locked(&mut state);
            if !pruned.is_empty() {
                drop(state);
                drop(pruned);
                state = gate
                    .state
                    .lock()
                    .expect("a device's driver memory gate lock is never poisoned");
                continue;
            }
            state = gate
                .changed
                .wait(state)
                .expect("a device's driver memory gate lock is never poisoned");
        }
    }

    fn begin_host_gated_flight(self: &Arc<Self>) -> Result<HostGatedFlightGuard, DriverError> {
        let gate = &self.memory_gate;
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        loop {
            let pruned = gate.prune_deferred_locked(&mut state);
            if !pruned.is_empty() {
                drop(state);
                drop(pruned);
                state = gate
                    .state
                    .lock()
                    .expect("a device's driver memory gate lock is never poisoned");
                continue;
            }
            gate.check()?;
            // Block on `changing_memory_active` (guaranteed `active_host_gated == 0`,
            // bounded driver call that never acquires `device.native.order`), or on
            // `changing_memory_waiting > 0` once `active_host_gated == 0` (the waiter
            // is not blocked on any GPU flight). Never block on `changing_memory_waiting`
            // while `active_host_gated > 0`, because the caller may hold
            // `device.native.order` needed by `NativeQueue::Fill` to answer the active
            // flight (writer priority is enforced outside `device.native.order` via
            // `wait_for_changing_memory()`).
            if !state.changing_memory_active
                && (state.changing_memory_waiting == 0 || state.active_host_gated > 0)
            {
                break;
            }
            state = gate
                .changed
                .wait(state)
                .expect("a device's driver memory gate lock is never poisoned");
        }
        state.active_host_gated += 1;
        gate.active_host_gated
            .store(state.active_host_gated, AtomicOrdering::Release);
        drop(state);
        Ok(HostGatedFlightGuard {
            stack: Arc::clone(self),
            state: FlightState::Reserved,
        })
    }
}

/// A communicator can overlap another communicator on any subset of devices.
/// Serialize only their host-gated launch decisions, in physical device order
/// independent of logical rank order. No queue lock may precede acquisition.
#[derive(Clone)]
pub struct CollectiveIssueOrder(Arc<[Arc<StackGrowth>]>);

pub struct CollectiveIssue<'a> {
    order: &'a CollectiveIssueOrder,
    _held: Vec<std::sync::MutexGuard<'a, ()>>,
}

impl CollectiveIssueOrder {
    pub fn new(ordinals: std::collections::BTreeSet<c_int>) -> Self {
        Self(ordinals.into_iter().map(stack_growth).collect())
    }

    pub fn acquire(&self) -> CollectiveIssue<'_> {
        let held = self.0.iter().map(|stack| {
            stack.collective_issue.lock().expect("collective issue owner panicked")
        }).collect();
        CollectiveIssue { order: self, _held: held }
    }
}

impl CollectiveIssue<'_> {
    /// Publish a lost gate before letting another communicator enroll.
    pub fn quarantine(&self, cause: &str) {
        for stack in self.order.0.iter() {
            stack.quarantine_host_gate(cause);
        }
    }
}

pub(crate) fn stack_growth(ordinal: c_int) -> Arc<StackGrowth> {
    static GROWTH: OnceLock<std::sync::Mutex<std::collections::HashMap<c_int, Arc<StackGrowth>>>> =
        OnceLock::new();
    GROWTH
        .get_or_init(Default::default)
        .lock()
        .expect("the stack growth registry lock is never poisoned")
        .entry(ordinal)
        .or_default()
        .clone()
}

/// `CU_STREAM_NON_BLOCKING`: a stream that never synchronizes with the
/// legacy default stream.
const CU_STREAM_NON_BLOCKING: c_uint = 0x1;

/// `CUDA_ERROR_NOT_READY`: a queried stream or event has work still running.
pub(crate) const NOT_READY: c_int = 600;

/// One explicit CUDA stream bound to the opened production context. The
/// executor and profiler never rely on legacy-default-stream process state.
pub(crate) struct Stream {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Create a non-blocking CUDA stream (`CU_STREAM_NON_BLOCKING`) so work on
    /// compute, fill, and transfer streams never implicitly synchronizes with
    /// the legacy default stream on CUDA/WDDM.
    pub fn new(context: &Arc<Context>) -> Result<Arc<Self>, DriverError> {
        let _current = context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            context.driver.check(
                (context.driver.stream_create)(&mut raw, CU_STREAM_NON_BLOCKING),
                "stream creation",
            )?;
        }
        Ok(Arc::new(Self {
            raw,
            context: context.clone(),
        }))
    }

    /// Create a non-blocking CUDA stream at the device's highest priority
    /// (`greatestPriority` from `cuCtxGetStreamPriorityRange`), falling back to
    /// [`Self::new`] if the driver does not expose stream priorities.
    pub fn new_high_priority(context: &Arc<Context>) -> Result<Arc<Self>, DriverError> {
        let (Some(get_range), Some(create_prio)) = (
            context.driver.ctx_get_stream_priority_range,
            context.driver.stream_create_with_priority,
        ) else {
            return Self::new(context);
        };
        let _current = context.enter()?;
        let mut least: c_int = 0;
        let mut greatest: c_int = 0;
        unsafe {
            context.driver.check(
                get_range(&mut least, &mut greatest),
                "stream priority range query",
            )?;
        }
        let mut raw = std::ptr::null_mut();
        unsafe {
            context.driver.check(
                create_prio(&mut raw, CU_STREAM_NON_BLOCKING, greatest),
                "high-priority stream creation",
            )?;
        }
        Ok(Arc::new(Self {
            raw,
            context: context.clone(),
        }))
    }

    pub fn raw(&self) -> Handle {
        self.raw
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    pub fn synchronize(&self) -> Result<(), DriverError> {
        self.context.synchronize(self.raw, "stream synchronization")
    }

    /// Synchronize the stream directly via `cuStreamSynchronize`, without
    /// creating or destroying any CUDA event handles (`cuEventCreate` /
    /// `cuEventDestroy_v2` take the driver's context write-lock and deadlock
    /// against parked `WAIT_VALUE_32` host-gated compute graphs on WDDM).
    pub fn synchronize_direct(&self) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                (self.context.driver.stream_synchronize)(self.raw),
                "stream synchronization",
            )
        }
    }

    /// `true` once every command queued on the stream has completed; it
    /// waits for nothing.
    pub fn query(&self) -> Result<bool, DriverError> {
        let _current = self.context.enter()?;
        let status = unsafe { (self.context.driver.stream_query)(self.raw) };
        match classify_query_status(status) {
            Ok(done) => Ok(done),
            Err(code) => self.context.driver.check(code, "stream query").map(|()| true),
        }
    }

    /// Flush queued user-mode commands to the Windows WDDM kernel driver.
    ///
    /// On Windows WDDM, asynchronous CUDA submissions (`cuGraphLaunch`,
    /// `cuMemcpy*Async`, `cuEventRecord`, `cuLaunchHostFunc`) are batched in
    /// user mode and may not reach the GPU until a query or synchronization
    /// flushes the command buffer. Blocking on a host condition variable or
    /// mapped word written by the GPU before flushing deadlocks. Calling
    /// `cuStreamQuery` forces an immediate WDDM flush without blocking
    /// (`CUDA_SUCCESS` and `CUDA_ERROR_NOT_READY` both succeed; real device
    /// errors are propagated). On non-Windows platforms CUDA submits directly
    /// to the hardware queue and this is a no-op.
    #[inline]
    pub(crate) fn flush_submission(&self) -> Result<(), DriverError> {
        #[cfg(target_os = "windows")]
        {
            self.query().map(|_| ())
        }
        #[cfg(not(target_os = "windows"))]
        {
            Ok(())
        }
    }
}

/// Classify a `cuStreamQuery` / `cuEventQuery` status code: `Ok(true)` on
/// `CUDA_SUCCESS` (0), `Ok(false)` on `CUDA_ERROR_NOT_READY`, and `Err(code)`
/// on any real driver or device error.
pub(crate) fn classify_query_status(status: ResultCode) -> Result<bool, ResultCode> {
    if status == 0 {
        Ok(true)
    } else if status == NOT_READY {
        Ok(false)
    } else {
        Err(status)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.stream_destroy)(self.raw);
            }
        }
    }
}

/// CUDA event pair timing uses the device event timebase. Elapsed values are
/// returned in nanoseconds without discarding the driver's fractional
/// millisecond resolution; uncertainty is attached by profile acquisition.
pub struct Event {
    raw: Handle,
    context: Arc<Context>,
}

// An event is a driver object usable from any thread with its context
// current, which every method makes it; its owner serializes recording it.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

/// `CU_EVENT_BLOCKING_SYNC`: a thread synchronizing on the event sleeps
/// until the device reaches it. A default event's synchronization spins a
/// core for the work's whole run, even when the primary context's flags ask
/// for blocking sync (`cuDevicePrimaryCtxSetFlags`), as measured on the
/// driving thread of a decode step. Every host wait on the device therefore
/// goes through such an event ([`Context::synchronize`], [`Event::new`]).
const EVENT_BLOCKING_SYNC: c_uint = 0x1;
/// `CU_EVENT_DISABLE_TIMING`: an event used only for stream ordering
/// (`cuStreamWaitEvent`), with no GPU timestamp overhead.
const EVENT_DISABLE_TIMING: c_uint = 0x2;

impl Event {
    /// An event whose synchronization blocks ([`EVENT_BLOCKING_SYNC`]).
    pub fn new(context: &Arc<Context>) -> Result<Self, DriverError> {
        Self::with_flags(context, EVENT_BLOCKING_SYNC)
    }

    /// An event only timed, read once its work completed: nothing sleeps on
    /// it, so recording it wakes no host.
    pub fn stamp(context: &Arc<Context>) -> Result<Self, DriverError> {
        Self::with_flags(context, 0)
    }

    /// A stream-ordering event with timing disabled ([`EVENT_DISABLE_TIMING`]).
    pub(crate) fn sync_only(context: &Arc<Context>) -> Result<Self, DriverError> {
        Self::with_flags(context, EVENT_DISABLE_TIMING)
    }

    /// A completion event with blocking synchronization and timing disabled
    /// ([`EVENT_BLOCKING_SYNC`] | [`EVENT_DISABLE_TIMING`]): zero GPU timestamp
    /// overhead on record, blocking `cuEventSynchronize` for long waits, and
    /// non-blocking `cuEventQuery` for low-latency polling.
    pub(crate) fn blocking_sync_only(context: &Arc<Context>) -> Result<Self, DriverError> {
        Self::with_flags(context, EVENT_BLOCKING_SYNC | EVENT_DISABLE_TIMING)
    }

    fn with_flags(context: &Arc<Context>, flags: c_uint) -> Result<Self, DriverError> {
        let _current = context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            context
                .driver
                .check((context.driver.event_create)(&mut raw, flags), "event creation")?;
        }
        Ok(Self {
            raw,
            context: context.clone(),
        })
    }

    pub(crate) fn raw(&self) -> Handle {
        self.raw
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.context
    }

    pub fn record(&self, stream: &Stream) -> Result<(), DriverError> {
        assert!(
            Arc::ptr_eq(&self.context, stream.context()),
            "Event::record precondition: event and stream belong to one opened CUDA context"
        );
        let _current = self.context.enter()?;
        let status = unsafe { self.context.enqueue().event_record(self.raw, stream.raw()) };
        self.context.driver.check(status, "event record")
    }

    pub fn synchronize(&self) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                (self.context.driver.event_synchronize)(self.raw),
                "event synchronization",
            )
        }
    }

    /// `true` once every command recorded before the event has completed.
    pub fn query(&self) -> Result<bool, DriverError> {
        let _current = self.context.enter()?;
        let status = unsafe { (self.context.driver.event_query)(self.raw) };
        match classify_query_status(status) {
            Ok(done) => Ok(done),
            Err(code) => self.context.driver.check(code, "event query").map(|()| true),
        }
    }

    pub fn elapsed_ns(start: &Self, end: &Self) -> Result<f64, DriverError> {
        assert!(
            Arc::ptr_eq(&start.context, &end.context),
            "Event::elapsed_ns precondition: events belong to one opened CUDA context"
        );
        let _current = start.context.enter()?;
        let mut milliseconds = 0.0f32;
        unsafe {
            start.context.driver.check(
                (start.context.driver.event_elapsed_time)(&mut milliseconds, start.raw, end.raw),
                "event elapsed time",
            )?;
        }
        Ok(f64::from(milliseconds) * 1_000_000.0)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.event_destroy)(self.raw);
            }
        }
    }
}

pub(crate) struct Current<'a> {
    driver: &'a Driver,
    previous: Handle,
    active: Handle,
    switched: bool,
}

impl Current<'_> {
    /// Switch the calling thread's current CUDA context directly to `next`
    /// without re-querying `cuCtxGetCurrent` or restoring the caller's
    /// original context in between. On drop, the original `previous` binding
    /// captured by `enter()` is restored once if needed.
    pub(crate) fn switch_to(&mut self, next: &Context) -> Result<(), DriverError> {
        next.check_memory_gate()?;
        let target = next.raw();
        if self.active != target {
            unsafe {
                self.driver
                    .check((self.driver.context_set)(target), "set current context")?;
            }
            self.active = target;
            self.switched = self.active != self.previous;
        }
        Ok(())
    }
}

impl Drop for Current<'_> {
    fn drop(&mut self) {
        if self.switched {
            unsafe {
                (self.driver.context_set)(self.previous);
            }
        }
    }
}

/// One device allocation, freed with its context.
pub(crate) struct Allocation {
    pub pointer: u64,
    pub bytes: usize,
    pub context: Arc<Context>,
}

unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Allocation {
    pub fn new(context: &Arc<Context>, bytes: usize) -> Result<Self, DriverError> {
        let _current = context.enter()?;
        let mut pointer = 0;
        unsafe {
            let _changing = context.changing_memory()?;
            context.driver.check(
                (context.driver.allocate)(&mut pointer, bytes.max(1)),
                "allocation",
            )?;
        }
        context.driver_allocated(bytes.max(1) as u64);
        Ok(Self {
            pointer,
            bytes,
            context: context.clone(),
        })
    }

    /// Precondition (this module's own): `offset + bytes.len() <= self.bytes`.
    /// The generic runtime binds buffers whose extents the executable derived
    /// from the same layout roots, so a violation is a bug of this crate.
    pub fn download_at(&self, offset: usize, bytes: &mut [u8]) -> Result<(), DriverError> {
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.bytes),
            "Allocation::download_at precondition: [{offset}, {offset}+{}) exceeds {} bytes",
            bytes.len(),
            self.bytes
        );
        download(&self.context, self.pointer + offset as u64, bytes)
    }
}

/// `CUmemLocation`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MemoryLocation {
    kind: c_uint,
    id: c_int,
}

impl MemoryLocation {
    fn device(ordinal: c_int) -> Self {
        // CU_MEM_LOCATION_TYPE_DEVICE
        Self {
            kind: 1,
            id: ordinal,
        }
    }

    fn host_numa(node: c_int) -> Self {
        // CU_MEM_LOCATION_TYPE_HOST_NUMA
        Self { kind: 3, id: node }
    }

    fn host_for_device(driver: &Driver, ordinal: c_int) -> Result<Self, DriverError> {
        // CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID
        const HOST_NUMA_ID: c_int = 134;
        Ok(Self::host_numa(driver.attribute(HOST_NUMA_ID, ordinal)?.max(0)))
    }
}

/// `CUmemAccessDesc`.
#[repr(C)]
pub(crate) struct AccessDescription {
    location: MemoryLocation,
    flags: c_uint,
}

/// `CUmemAllocationProp`.
#[repr(C)]
pub(crate) struct AllocationProperties {
    kind: c_uint,
    requested_handle_types: c_uint,
    location: MemoryLocation,
    win32_metadata: *mut c_void,
    compression: c_uchar,
    rdma_capable: c_uchar,
    usage: u16,
    reserved: [c_uchar; 4],
}

impl AllocationProperties {
    /// Pinned memory at `location`, not exportable.
    fn at(location: MemoryLocation) -> Self {
        Self {
            // CU_MEM_ALLOCATION_TYPE_PINNED
            kind: 1,
            requested_handle_types: 0,
            location,
            win32_metadata: std::ptr::null_mut(),
            compression: 0,
            rdma_capable: 0,
            usage: 0,
            reserved: [0; 4],
        }
    }
}

fn memory_management_symbol<F: Copy>(symbol: Option<F>) -> Result<F, DriverError> {
    symbol.ok_or(DriverError {
        operation: "allocation granularity",
        code: 0,
        description: "the CUDA driver predates driver API 10.2".into(),
    })
}

/// The granularity in which the driver backs device memory: what one
/// allocation's size is rounded up to.
pub(crate) fn allocation_granularity(context: &Context) -> Result<u64, DriverError> {
    device_granularity(&context.driver, context.ordinal())
}

/// [`allocation_granularity`] of device `ordinal`, without a context: what
/// discovery reports (`DeviceDescriptor::allocation_granularity`).
pub(crate) fn device_granularity(driver: &Driver, ordinal: c_int) -> Result<u64, DriverError> {
    device_memory_granularity(virtual_memory(driver, ordinal)?, || {
        granularity(driver, MemoryLocation::device(ordinal))
    })
}

/// The GPU page `cuMemAlloc` backs device memory in, on every device the
/// kernels load on (`sm_80` and later, `PtxTarget::BASELINE`): 2 MiB, what
/// `cuMemGetAllocationGranularity` (recommended) reports for device memory
/// wherever the device supports virtual memory management.
const LINEAR_PAGE: u64 = 2 << 20;

/// Device memory's granularity on a device that supports virtual memory
/// management (`virtual_memory`) or not. Device memory is `cuMemAlloc`'s
/// (`blocks.rs`) either way: where the device supports it, the driver
/// reports the page (`query`, `cuMemGetAllocationGranularity`), and a failed
/// query is an error; where it does not (vGPU slices such as the A10-8Q,
/// which refuse the query with `CUDA_ERROR_NOT_SUPPORTED`), nothing is
/// queried and the granularity is `cuMemAlloc`'s [`LINEAR_PAGE`].
fn device_memory_granularity(
    virtual_memory: bool,
    query: impl FnOnce() -> Result<u64, DriverError>,
) -> Result<u64, DriverError> {
    let queried = if virtual_memory { Some(query()?) } else { None };
    Ok(seismic_topology::resolve(
        &[("cuMemGetAllocationGranularity", &|| queried)],
        "default",
        || LINEAR_PAGE,
    )
    .0)
}

/// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` of device
/// `ordinal`: whether the virtual-memory API (`cuMemCreate`,
/// `cuMemGetAllocationGranularity` and the rest) serves it.
fn virtual_memory(driver: &Driver, ordinal: c_int) -> Result<bool, DriverError> {
    const VIRTUAL_MEMORY_MANAGEMENT: c_int = 102;
    Ok(driver.attribute(VIRTUAL_MEMORY_MANAGEMENT, ordinal)? != 0)
}

/// `CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY`.
const MANAGED_MEMORY: c_int = 83;
/// `CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS`.
const CONCURRENT_MANAGED_ACCESS: c_int = 89;
/// `CU_MEM_ATTACH_GLOBAL`.
const MEM_ATTACH_GLOBAL: c_uint = 1;
/// `CU_MEM_ADVISE_SET_PREFERRED_LOCATION`.
const MEM_ADVISE_SET_PREFERRED_LOCATION: c_int = 3;
/// `CU_MEM_ADVISE_SET_ACCESSED_BY`.
const MEM_ADVISE_SET_ACCESSED_BY: c_int = 5;
/// `CUDA_ERROR_NOT_SUPPORTED`.
const NOT_SUPPORTED: c_int = 801;

/// Whether `context`'s device supports concurrent host/device managed memory
/// (`cuMemAllocManaged`). On unified-memory CUDA hosts (Grace Blackwell GB10),
/// managed memory is host-addressable and pageable while sustaining full
/// strided GEMV bandwidth (`~163 GB/s` vs `~55-117 GB/s` for `cuMemCreate`
/// `HOST_NUMA`), without the driver-pinned exhaustion of `cuMemAlloc`.
pub(crate) fn can_alloc_managed(context: &Context) -> Result<bool, DriverError> {
    let driver = &context.driver;
    let ordinal = context.ordinal();
    Ok(driver.attribute(MANAGED_MEMORY, ordinal)? != 0
        && driver.attribute(CONCURRENT_MANAGED_ACCESS, ordinal)? != 0)
}

/// One concurrent-access managed allocation (`cuMemAllocManaged` with
/// `CU_MEM_ATTACH_GLOBAL`) shared between host and device at one virtual
/// address: zeroed when made, charged to its entry while it lives, and freed
/// in one change when dropped.
pub(crate) struct ManagedBlock(Backed<Managed>);

impl std::ops::Deref for ManagedBlock {
    type Target = Managed;

    fn deref(&self) -> &Managed {
        &self.0
    }
}

pub(crate) struct Managed {
    base: u64,
    bytes: usize,
    context: Arc<Context>,
}

unsafe impl Send for Managed {}
unsafe impl Sync for Managed {}

impl ManagedBlock {
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: u64,
    ) -> Result<Self, seismic_native_target::errors::ExecutionError> {
        use seismic_native_target::errors::{ExecutionError, RefusalReading};
        let failed = |error: DriverError| crate::executor::allocation_error(bytes, || RefusalReading::Host)(error);
        let whole = bytes
            .max(1)
            .checked_next_multiple_of(4096)
            .ok_or_else(|| ExecutionError::AllocationFailed("CUDA managed block size overflows".into()))?;
        let whole_usize = usize::try_from(whole).map_err(|_| {
            ExecutionError::AllocationFailed("CUDA managed block exceeds host address space".into())
        })?;
        Backed::take(entry, whole, Wiring::Pageable, |_| {
            let driver = &context.driver;
            let managed = {
                let _current = context.enter().map_err(failed)?;
                let _changing = context.changing_memory().map_err(failed)?;
                let mut base = 0u64;
                unsafe {
                    driver.check(
                        (driver.allocate_managed)(&mut base, whole_usize, MEM_ATTACH_GLOBAL),
                        "managed allocation",
                    )
                }
                .map_err(failed)?;
                context.driver_allocated(whole);
                let managed = Managed {
                    base,
                    bytes: whole_usize,
                    context: context.clone(),
                };
                if let Some(advise) = driver.memory_advise {
                    let ordinal = context.ordinal();
                    for advice in [MEM_ADVISE_SET_PREFERRED_LOCATION, MEM_ADVISE_SET_ACCESSED_BY] {
                        let code = unsafe { advise(base, whole_usize, advice, ordinal) };
                        if code != 0 && code != NOT_SUPPORTED {
                            driver.check(code, "managed memory advise").map_err(failed)?;
                        }
                    }
                }
                managed
            };
            zero(context, managed.base, managed.bytes).map_err(failed)?;
            Ok::<_, ExecutionError>(managed)
        })
        .map(Self)
    }
}

impl Managed {
    pub fn device(&self) -> u64 {
        self.base
    }

    pub fn host(&self) -> std::ptr::NonNull<u8> {
        std::ptr::NonNull::new(self.base as *mut u8).expect("managed address is non-null")
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Managed {
    fn drop(&mut self) {
        let Ok(_current) = self.context.enter() else {
            tracing::warn!("CUDA managed block drop: failed to enter context; skipping teardown");
            return;
        };
        let Ok(_changing) = self.context.changing_memory() else { return };
        unsafe {
            if let Err(error) = self.context.driver.check((self.context.driver.free)(self.base), "managed free") {
                tracing::warn!("CUDA managed block drop: {error}");
            }
        }
        self.context.driver_freed(self.bytes as u64);
    }
}

/// The first driver API that places virtual-memory allocations on a host NUMA
/// node (`CU_MEM_LOCATION_TYPE_HOST_NUMA`, CUDA 12.2).
const HOST_NUMA_DRIVER: c_int = 12020;

/// Whether `context`'s device supports `cuMemCreate` physical allocations on
/// its host NUMA node (`HostNodeBlock`), which a unified-memory CUDA host
/// (Grace Blackwell GB10) reads at full device bandwidth (`242 GB/s` vs
/// `160 GB/s` for `cuMemHostRegister`).
pub(crate) fn can_create_host_node(context: &Context) -> Result<bool, DriverError> {
    let driver = &context.driver;
    if driver.address_reserve.is_none()
        || driver.address_free.is_none()
        || driver.physical_create.is_none()
        || driver.physical_release.is_none()
        || driver.map.is_none()
        || driver.unmap.is_none()
        || driver.set_access.is_none()
        || !virtual_memory(driver, context.ordinal())?
    {
        return Ok(false);
    }
    Ok(driver.version()? >= HOST_NUMA_DRIVER)
}

/// One host-NUMA physical allocation (`cuMemCreate` at
/// `CU_MEM_LOCATION_TYPE_HOST_NUMA`) mapped for both the device and the host
/// at one virtual address: zero when made, charged to its entry while it lives,
/// and unmapped and released in one change when dropped.
pub(crate) struct HostNodeBlock(Backed<HostNode>);

impl std::ops::Deref for HostNodeBlock {
    type Target = HostNode;

    fn deref(&self) -> &HostNode {
        &self.0
    }
}

pub(crate) struct HostNode {
    base: u64,
    bytes: usize,
    handle: u64,
    context: Arc<Context>,
}

unsafe impl Send for HostNode {}
unsafe impl Sync for HostNode {}

impl HostNodeBlock {
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: u64,
    ) -> Result<Self, seismic_native_target::errors::ExecutionError> {
        use seismic_native_target::errors::{ExecutionError, RefusalReading};
        let failed = |error: DriverError| crate::executor::allocation_error(bytes, || RefusalReading::Host)(error);
        let location = MemoryLocation::host_for_device(&context.driver, context.ordinal()).map_err(failed)?;
        let granule = granularity(&context.driver, location).map_err(failed)?;
        let whole = bytes
            .max(1)
            .checked_next_multiple_of(granule)
            .ok_or_else(|| ExecutionError::AllocationFailed("CUDA host-node block size overflows".into()))?;
        let whole_usize = usize::try_from(whole).map_err(|_| {
            ExecutionError::AllocationFailed("CUDA host-node block exceeds host address space".into())
        })?;
        let gran_usize = usize::try_from(granule).map_err(|_| {
            ExecutionError::AllocationFailed("CUDA host-node granularity exceeds host address space".into())
        })?;
        Backed::take(entry, whole, Wiring::Pageable, |_| {
            let driver = &context.driver;
            let reserve = memory_management_symbol(driver.address_reserve).map_err(failed)?;
            let free = memory_management_symbol(driver.address_free).map_err(failed)?;
            let create = memory_management_symbol(driver.physical_create).map_err(failed)?;
            let release = memory_management_symbol(driver.physical_release).map_err(failed)?;
            let map = memory_management_symbol(driver.map).map_err(failed)?;
            let unmap = memory_management_symbol(driver.unmap).map_err(failed)?;
            let set_access = memory_management_symbol(driver.set_access).map_err(failed)?;
            let node = {
                let _current = context.enter().map_err(failed)?;
                let _changing = context.changing_memory().map_err(failed)?;
                let mut base = 0u64;
                unsafe {
                    driver.check(reserve(&mut base, whole_usize, gran_usize, 0, 0), "address reservation")
                }
                .map_err(failed)?;
                let properties = AllocationProperties::at(location);
                let mut handle = 0u64;
                if let Err(error) = unsafe {
                    driver.check(create(&mut handle, whole_usize, &properties, 0), "physical allocation")
                } {
                    unsafe {
                        free(base, whole_usize);
                    }
                    return Err(failed(error));
                }
                if let Err(error) = unsafe { driver.check(map(base, whole_usize, 0, handle, 0), "map") } {
                    unsafe {
                        release(handle);
                        free(base, whole_usize);
                    }
                    return Err(failed(error));
                }
                let access = host_node_access(context.ordinal(), location);
                if let Err(error) = unsafe {
                    driver.check(set_access(base, whole_usize, access.as_ptr(), access.len()), "set access")
                } {
                    unsafe {
                        unmap(base, whole_usize);
                        release(handle);
                        free(base, whole_usize);
                    }
                    return Err(failed(error));
                }
                context.driver_allocated(whole);
                HostNode {
                    base,
                    bytes: whole_usize,
                    handle,
                    context: context.clone(),
                }
            };
            zero(context, node.base, node.bytes).map_err(failed)?;
            Ok::<_, ExecutionError>(node)
        })
        .map(Self)
    }
}

fn host_node_access(ordinal: c_int, host: MemoryLocation) -> [AccessDescription; 2] {
    // CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 for the device and the host.
    [
        AccessDescription { location: MemoryLocation::device(ordinal), flags: 3 },
        AccessDescription { location: host, flags: 3 },
    ]
}

impl HostNode {
    pub fn device(&self) -> u64 {
        self.base
    }

    pub fn host(&self) -> std::ptr::NonNull<u8> {
        std::ptr::NonNull::new(self.base as *mut u8).expect("mapped host-node address is non-null")
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for HostNode {
    fn drop(&mut self) {
        let driver = &self.context.driver;
        let (Some(unmap), Some(release), Some(free)) =
            (driver.unmap, driver.physical_release, driver.address_free)
        else {
            return;
        };
        let Ok(_current) = self.context.enter() else {
            tracing::warn!("CUDA host-node block drop: failed to enter context; skipping teardown");
            return;
        };
        let Ok(_changing) = self.context.changing_memory() else { return };
        unsafe {
            if let Err(error) = driver.check(unmap(self.base, self.bytes), "unmap") {
                tracing::warn!("CUDA host-node block drop: {error}");
            }
            if let Err(error) = driver.check(release(self.handle), "physical release") {
                tracing::warn!("CUDA host-node block drop: {error}");
            }
            if let Err(error) = driver.check(free(self.base, self.bytes), "address free") {
                tracing::warn!("CUDA host-node block drop: {error}");
            }
        }
        self.context.driver_freed(self.bytes as u64);
    }
}

/// `cuMemGetAllocationGranularity` (recommended) for pinned memory at
/// `location`, on a device that supports virtual memory management. A
/// failed query is an error, never a guessed granule: a driver without it
/// (before driver API 10.2) loads none of the kernels, whose least target,
/// `sm_80` (`PtxTarget::BASELINE`), CUDA 11.0 first supports.
fn granularity(driver: &Driver, location: MemoryLocation) -> Result<u64, DriverError> {
    let granularity_of = memory_management_symbol(driver.memory_granularity)?;
    let properties = AllocationProperties::at(location);
    let mut granularity = 0usize;
    unsafe {
        // CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        driver.check(
            granularity_of(&mut granularity, &properties, 1),
            "allocation granularity",
        )?;
    }
    Ok(granularity as u64)
}

/// Sequence for a synchronous transfer on `context.transfer`: create the
/// synchronization event *before* enqueueing the async DMA, record and wait on
/// it after enqueueing, and fall back to synchronous stream drain if recording
/// fails after the DMA is already in flight so a borrowed host slice is never
/// returned while DMA still references it.
fn run_transfer_and_sync<E, Ev>(
    create_event: impl FnOnce() -> Result<Ev, E>,
    enqueue: impl FnOnce() -> Result<(), E>,
    record_event: impl FnOnce(&Ev) -> Result<(), E>,
    sync_event: impl FnOnce(&Ev) -> Result<(), E>,
    sync_stream: impl FnOnce(),
    destroy_event: impl FnOnce(Ev),
) -> Result<(), E> {
    let event = create_event()?;
    let result = match enqueue() {
        Err(error) => Err(error),
        Ok(()) => match record_event(&event) {
            Ok(()) => sync_event(&event),
            Err(error) => {
                sync_stream();
                Err(error)
            }
        },
    };
    destroy_event(event);
    result
}

/// Enqueues a single transfer on `context.transfer` and waits for it to
/// complete before returning, even on synchronization-setup errors.
fn transfer_and_sync(
    context: &Context,
    operation: &'static str,
    sync_operation: &'static str,
    enqueue: impl FnOnce() -> ResultCode,
) -> Result<(), DriverError> {
    let _current = context.enter()?;
    let driver = &context.driver;
    run_transfer_and_sync(
        || context.acquire_blocking_event(sync_operation),
        || driver.check(enqueue(), operation),
        |&event| {
            driver.check(
                unsafe { context.enqueue().event_record(event, context.transfer) },
                sync_operation,
            )
        },
        |&event| driver.check(unsafe { (driver.event_synchronize)(event) }, sync_operation),
        || unsafe {
            (driver.stream_synchronize)(context.transfer);
        },
        |event| context.release_blocking_event(event),
    )
}

/// Upper byte bound for small synchronous host/device transfers that bounce
/// through [`ContextInner::small_transfer_staging`] on `context.transfer`.
///
/// Covers record tables (8..=64+ bytes), slab address tables, grid headers
/// (12 bytes), window indices (4 bytes), and small parameter uploads/downloads
/// without per-call driver unpinned-staging allocations on WDDM.
///
/// Crucially, `upload` NEVER uses legacy stream-0 `cuMemcpyHtoD_v2`: per the
/// CUDA Driver API synchronization rules, `cuMemcpyHtoD_v2` from pageable host
/// memory (`<= 64 KB`) returns as soon as the host slice is copied into the
/// driver's staging buffer—BEFORE the DMA lands in device memory. Because every
/// stream in this backend is `CU_STREAM_NON_BLOCKING` (never ordered with
/// stream 0), a subsequent kernel on `device.stream` can read uninitialized or
/// stale bytes (such as an 8-byte record table pointer) and fault with
/// `CUDA_ERROR_ILLEGAL_ADDRESS (700)`. Routing every upload through
/// `cuMemcpyHtoDAsync_v2` on `context.transfer` followed by `cuEventRecord` +
/// `cuEventSynchronize` guarantees device-memory visibility to every stream
/// before `upload` returns.
pub(crate) const SMALL_TRANSFER_STAGING_BYTES: usize = 4096;

pub(crate) fn use_pinned_transfer_staging(bytes: usize) -> bool {
    bytes > 0 && bytes <= SMALL_TRANSFER_STAGING_BYTES
}

/// Synchronous host copy into device memory at `pointer`, on the context's
/// non-blocking transfer stream (`transfer_and_sync`): small uploads
/// (`<= SMALL_TRANSFER_STAGING_BYTES`) bounce through the context's
/// pre-allocated pinned staging page to avoid per-call unpinned staging
/// allocations on WDDM while guaranteeing device completion before returning.
/// Callers hold the destination's access fence, so no queued launch still reads
/// or writes it.
pub(crate) fn upload(context: &Context, pointer: u64, bytes: &[u8]) -> Result<(), DriverError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if use_pinned_transfer_staging(bytes.len()) {
        let staging_guard = context
            .small_transfer_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(staging) = staging_guard.as_ref() {
            debug_assert!(bytes.len() <= staging.len);
            // SAFETY: `staging_guard` serializes access to `staging.ptr` across
            // both the copy and `transfer_and_sync` (which synchronizes
            // `context.transfer` before returning), and `bytes.len() <= staging.len`.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr, bytes.len());
            }
            return transfer_and_sync(context, "upload", "upload synchronization", || unsafe {
                context
                    .enqueue()
                    .upload_async(pointer, staging.ptr.cast(), bytes.len(), context.transfer)
            });
        }
    }
    transfer_and_sync(context, "upload", "upload synchronization", || unsafe {
        context
            .enqueue()
            .upload_async(pointer, bytes.as_ptr().cast(), bytes.len(), context.transfer)
    })
}

/// Synchronous zero fill of `bytes` of device memory at `pointer`, on the
/// context's non-blocking transfer stream: memory no queued work reaches
/// (a block just allocated), so it waits for nothing but itself.
pub(crate) fn zero(context: &Context, pointer: u64, bytes: usize) -> Result<(), DriverError> {
    if bytes == 0 {
        return Ok(());
    }
    transfer_and_sync(context, "zero fill", "zero fill synchronization", || unsafe {
        context
            .enqueue()
            .memset_d8_async(pointer, 0, bytes, context.transfer)
    })
}

/// Synchronous device-to-host copy from `pointer`, on the context's
/// non-blocking transfer stream: it waits for nothing but itself (callers
/// hold the producer's access fence). Small downloads
/// (`<= SMALL_TRANSFER_STAGING_BYTES`) bounce through the context's
/// pre-allocated pinned staging page to avoid per-call unpinned staging
/// allocations on WDDM.
pub(crate) fn download(
    context: &Context,
    pointer: u64,
    bytes: &mut [u8],
) -> Result<(), DriverError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if use_pinned_transfer_staging(bytes.len()) {
        let staging_guard = context
            .small_transfer_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(staging) = staging_guard.as_ref() {
            debug_assert!(bytes.len() <= staging.len);
            transfer_and_sync(context, "download", "download synchronization", || unsafe {
                context
                    .enqueue()
                    .download_async(staging.ptr.cast(), pointer, bytes.len(), context.transfer)
            })?;
            // SAFETY: `transfer_and_sync` waited for `download_async` to
            // complete into `staging.ptr`, `staging_guard` serializes access,
            // and `bytes.len() <= staging.len`.
            unsafe {
                std::ptr::copy_nonoverlapping(staging.ptr, bytes.as_mut_ptr(), bytes.len());
            }
            return Ok(());
        }
    }
    transfer_and_sync(context, "download", "download synchronization", || unsafe {
        context
            .enqueue()
            .download_async(bytes.as_mut_ptr().cast(), pointer, bytes.len(), context.transfer)
    })
}

/// `CUDA_MEMCPY3D_v2` (200 bytes on 64-bit targets).
#[repr(C)]
pub(crate) struct Memcpy3DParams {
    src_x_in_bytes: usize,
    src_y: usize,
    src_z: usize,
    src_lod: usize,
    src_memory_type: c_uint,
    src_host: *const c_void,
    src_device: u64,
    src_array: Handle,
    reserved0: *mut c_void,
    src_pitch: usize,
    src_height: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_z: usize,
    dst_lod: usize,
    dst_memory_type: c_uint,
    dst_host: *mut c_void,
    dst_device: u64,
    dst_array: Handle,
    reserved1: *mut c_void,
    dst_pitch: usize,
    dst_height: usize,
    width_in_bytes: usize,
    height: usize,
    depth: usize,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Memcpy3DParams>() == 200);

impl Memcpy3DParams {
    /// 1D host-to-device copy of `bytes` bytes (`CU_MEMORYTYPE_HOST = 1` ->
    /// `CU_MEMORYTYPE_DEVICE = 2`).
    pub(crate) fn host_to_device(dst_device: u64, src_host: *const u8, bytes: usize) -> Self {
        Self {
            src_x_in_bytes: 0,
            src_y: 0,
            src_z: 0,
            src_lod: 0,
            src_memory_type: 1,
            src_host: src_host.cast(),
            src_device: 0,
            src_array: std::ptr::null_mut(),
            reserved0: std::ptr::null_mut(),
            src_pitch: 0,
            src_height: 0,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            dst_lod: 0,
            dst_memory_type: 2,
            dst_host: std::ptr::null_mut(),
            dst_device,
            dst_array: std::ptr::null_mut(),
            reserved1: std::ptr::null_mut(),
            dst_pitch: 0,
            dst_height: 0,
            width_in_bytes: bytes,
            height: 1,
            depth: 1,
        }
    }

    /// 1D device-to-host copy of `bytes` bytes (`CU_MEMORYTYPE_DEVICE = 2` ->
    /// `CU_MEMORYTYPE_HOST = 1`).
    pub(crate) fn device_to_host(dst_host: *mut u8, src_device: u64, bytes: usize) -> Self {
        Self {
            src_x_in_bytes: 0,
            src_y: 0,
            src_z: 0,
            src_lod: 0,
            src_memory_type: 2,
            src_host: std::ptr::null(),
            src_device,
            src_array: std::ptr::null_mut(),
            reserved0: std::ptr::null_mut(),
            src_pitch: 0,
            src_height: 0,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            dst_lod: 0,
            dst_memory_type: 1,
            dst_host: dst_host.cast(),
            dst_device: 0,
            dst_array: std::ptr::null_mut(),
            reserved1: std::ptr::null_mut(),
            dst_pitch: 0,
            dst_height: 0,
            width_in_bytes: bytes,
            height: 1,
            depth: 1,
        }
    }
}

/// `CUDA_KERNEL_NODE_PARAMS_v2`.
#[repr(C)]
pub(crate) struct KernelNodeParams {
    pub function: Handle,
    pub grid: [c_uint; 3],
    pub block: [c_uint; 3],
    pub shared_bytes: c_uint,
    pub parameters: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kernel: Handle,
    pub context: Handle,
}

/// `CUgraphEdgeData`.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct EdgeData {
    from_port: c_uchar,
    to_port: c_uchar,
    kind: c_uchar,
    reserved: [c_uchar; 5],
}

/// How a graph node depends on the node before it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Edge {
    /// The node starts after its predecessor completes.
    Complete,
    /// The node may start once every block of its predecessor has triggered
    /// (`griddepcontrol.launch_dependents`) or exited; its kernel waits for
    /// the predecessor's completion itself (`griddepcontrol.wait`) before
    /// touching memory the predecessor may write.
    Programmatic,
}

fn graph_symbol<F: Copy>(symbol: Option<F>) -> Result<F, DriverError> {
    symbol.ok_or(DriverError {
        operation: "kernel graph",
        code: 0,
        description: "the CUDA driver predates driver API 12.0 kernel graphs".into(),
    })
}

/// `CUstreamBatchMemOpParams`: a union of 48 bytes, of which a 32-bit wait
/// or write (`CUstreamMemOpWaitValueParams_st`,
/// `CUstreamMemOpWriteValueParams_st`) uses the operation, the address, the
/// value, the flags and the alias.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct StreamMemOp {
    operation: u32,
    address: u64,
    value: u64,
    flags: u32,
    alias: u64,
    reserved: u64,
}

const _: () = assert!(size_of::<StreamMemOp>() == 48);

/// `CUDA_BATCH_MEM_OP_NODE_PARAMS`.
#[repr(C)]
pub(crate) struct BatchMemOpNodeParams {
    pub(crate) context: Handle,
    pub(crate) count: c_uint,
    pub(crate) operations: *mut StreamMemOp,
    pub(crate) flags: c_uint,
}

/// A 32-bit stream memory operation on a word at a device address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WordOperation {
    /// Wait until the word reaches the value (`CU_STREAM_WAIT_VALUE_GEQ`,
    /// compared cyclically: `word - value` as I32 at least 0).
    Wait,
    /// Wait until the word equals the value (`CU_STREAM_WAIT_VALUE_EQ`).
    WaitEq,
    /// Write the value once the work before completes, its writes visible
    /// first (`CU_STREAM_WRITE_VALUE_DEFAULT`, with its memory barrier).
    Write,
}

impl WordOperation {
    /// Its flags, a stream's (`cuStreamWaitValue32`, `cuStreamWriteValue32`)
    /// and a graph node's alike: `CU_STREAM_WAIT_VALUE_GEQ` (0),
    /// `CU_STREAM_WAIT_VALUE_EQ` (1), and `CU_STREAM_WRITE_VALUE_DEFAULT` (0).
    pub(crate) fn flags(self) -> u32 {
        match self {
            Self::Wait | Self::Write => 0,
            Self::WaitEq => 1,
        }
    }

    pub(crate) fn of(self, address: u64, value: u32) -> StreamMemOp {
        // CU_STREAM_MEM_OP_WAIT_VALUE_32 and _WRITE_VALUE_32.
        let operation = match self {
            Self::Wait | Self::WaitEq => 1,
            Self::Write => 2,
        };
        StreamMemOp { operation, address, value: u64::from(value), flags: self.flags(), alias: 0, reserved: 0 }
    }
}

/// DAG frontier state for [`Graph`]: tracks every current sink node (no
/// outgoing edges yet), the most recent non-kernel barrier (so every root
/// kernel after it still waits for it), the barrier added since the last
/// kernel node, the single direct kernel root of the current open segment,
/// and whether the latest barrier included a wait.
struct GraphFrontier {
    frontier: Vec<Handle>,
    barrier: Option<Handle>,
    since: Option<Handle>,
    /// First kernel node placed at graph entry (`barrier == None`) or directly
    /// after `barrier`.
    ///
    /// Anchoring subsequent barrier-root kernels onto `segment_root` prevents
    /// direct multi-kernel fan-out off non-kernel barriers (such as
    /// `BatchMemOp(WAIT_VALUE_32)` or `Memcpy`), while preserving full
    /// kernel-to-kernel DAG concurrency before the graph's first wait barrier
    /// (such as `routed_stage_host` ∥ `DecodeHits` + `Shared Expert`).
    segment_root: Option<Handle>,
    gated: bool,
    /// Set once the graph records any wait barrier (`WAIT_VALUE_32` or a
    /// host-gated external kernel). Every node after a wait barrier chains
    /// linearly onto the compute stream's single hardware queue
    /// (`frontier.len() <= 1`, preserving `Edge::Programmatic`), guaranteeing
    /// zero auxiliary CUDA hardware compute queues are ever blocked behind an
    /// unresolved `WAIT_VALUE_32` inside the graph (BUG-047).
    seen_wait: bool,
}

impl GraphFrontier {
    fn new() -> Self {
        Self {
            frontier: Vec::new(),
            barrier: None,
            since: None,
            segment_root: None,
            gated: false,
            seen_wait: false,
        }
    }

    fn barrier_dependencies(&self) -> &[Handle] {
        &self.frontier
    }

    fn commit_barrier(&mut self, raw: Handle, is_wait: bool) {
        self.frontier.clear();
        self.frontier.push(raw);
        self.barrier = Some(raw);
        self.since = Some(raw);
        self.segment_root = None;
        self.gated |= is_wait;
        self.seen_wait |= is_wait;
    }

    /// Transition the frontier into post-wait linear mode without inserting a
    /// separate non-kernel barrier node (for host-gated kernel waits such as
    /// `TimelineNode::Park`). The next kernel consumes every current sink as a
    /// completion dependency and all subsequent kernels chain linearly onto a
    /// single hardware compute queue (`frontier.len() <= 1`).
    fn mark_wait_barrier(&mut self) {
        self.segment_root = None;
        self.gated = true;
        self.seen_wait = true;
    }

    /// Compute `(programmatic, predecessors)` for a kernel node without
    /// mutating state so driver failures leave the DAG unchanged.
    #[cfg_attr(not(test), allow(dead_code))]
    fn kernel_plan(&self, edge: Edge, after: &[Handle]) -> (bool, Vec<Handle>) {
        self.kernel_plan_with_pred_check(edge, after, |_| true)
    }

    /// Compute `(programmatic, predecessors)` for a kernel node, requiring the
    /// single predecessor to ALSO be PDL-eligible (`pred_is_programmatic`) before
    /// admitting `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC` (`md6q9t #6`).
    fn kernel_plan_with_pred_check(
        &self,
        edge: Edge,
        after: &[Handle],
        pred_is_programmatic: impl Fn(Handle) -> bool,
    ) -> (bool, Vec<Handle>) {
        if self.seen_wait {
            let predecessors = self.frontier.clone();
            let programmatic = edge == Edge::Programmatic
                && predecessors.len() == 1
                && !self.gated
                && self.since.is_none()
                && pred_is_programmatic(predecessors[0]);
            return (programmatic, predecessors);
        }
        let mut predecessors = Vec::with_capacity(
            after.len() + usize::from(self.since.is_some() || self.barrier.is_some() || self.segment_root.is_some()),
        );
        for &handle in after {
            if !predecessors.contains(&handle) {
                predecessors.push(handle);
            }
        }
        if predecessors.is_empty() {
            if let Some(root) = self.segment_root {
                predecessors.push(root);
            }
        }
        // Programmatic dependent launch is only safe on a single direct
        // PDL-eligible (single-wave) kernel predecessor; multi-predecessor
        // fan-in joins or multi-wave producers wait to completion.
        let programmatic = edge == Edge::Programmatic
            && predecessors.len() == 1
            && !self.gated
            && pred_is_programmatic(predecessors[0]);
        if !programmatic {
            if let Some(since) = self.since {
                if !predecessors.contains(&since) {
                    predecessors.push(since);
                }
            } else if predecessors.is_empty() {
                if let Some(barrier) = self.barrier {
                    predecessors.push(barrier);
                }
            }
        }
        (programmatic, predecessors)
    }

    fn commit_kernel(&mut self, raw: Handle, predecessors: &[Handle]) {
        self.gated = false;
        self.since = None;
        if self.segment_root.is_none()
            && self.barrier.is_none_or(|barrier| predecessors.contains(&barrier))
        {
            self.segment_root = Some(raw);
        }
        self.frontier.retain(|handle| !predecessors.contains(handle));
        self.frontier.push(raw);
    }
}

/// Opaque node handle inside a [`Graph`] for explicit DAG dependencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DagNodeId(pub(crate) u32);

#[derive(Clone, Copy)]
struct DagNodeEntry {
    raw: Handle,
    is_kernel: bool,
    /// True only for kernel nodes whose module declared PDL eligibility
    /// (`Edge::Programmatic`, single-wave safe).
    is_programmatic_kernel: bool,
}

/// A kernel graph under construction: kernel nodes, each depending on the
/// earlier nodes it names, and event-record and word-operation nodes among
/// them, each after every current sink of the DAG (or explicit DAG edges via
/// [`DagNodeId`]).
pub(crate) struct Graph {
    raw: Handle,
    /// Host-to-device upload-mirror memcpy nodes, in order of addition.
    uploads: Vec<Handle>,
    /// Every kernel node, in order of addition.
    nodes: Vec<Handle>,
    /// Parallel to `nodes`: whether each kernel node is PDL-eligible
    /// (`Edge::Programmatic`, single-wave safe).
    node_programmatic: Vec<bool>,
    /// Every event-record node of a mark ([`Self::push_mark`]), in order of
    /// addition.
    marks: Vec<Handle>,
    /// Every word-operation node, in order of addition.
    operations: Vec<Handle>,
    /// Every external op node (`push_batch_mem_ops`, `push_raw_kernel`), in
    /// order of addition.
    external_ops: Vec<Handle>,
    /// All nodes recorded in this graph, indexed by [`DagNodeId`].
    dag_nodes: Vec<DagNodeEntry>,
    dag: GraphFrontier,
    context: Arc<Context>,
}

impl Graph {
    pub fn new(context: &Arc<Context>) -> Result<Self, DriverError> {
        let create = graph_symbol(context.driver.graph_create)?;
        let _current = context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            context
                .driver
                .check(create(&mut raw, 0), "kernel graph creation")?;
        }
        Ok(Self {
            raw,
            uploads: Vec::new(),
            nodes: Vec::new(),
            node_programmatic: Vec::new(),
            marks: Vec::new(),
            operations: Vec::new(),
            external_ops: Vec::new(),
            dag_nodes: Vec::new(),
            dag: GraphFrontier::new(),
            context: context.clone(),
        })
    }

    fn next_dag_node_id(&self) -> Result<DagNodeId, DriverError> {
        let idx = u32::try_from(self.dag_nodes.len()).map_err(|_| DriverError {
            operation: "kernel graph dag node",
            code: 0,
            description: "CUDA graph DAG node count exceeds u32".into(),
        })?;
        Ok(DagNodeId(idx))
    }

    fn push_dag_node(&mut self, raw: Handle, is_kernel: bool) -> Result<DagNodeId, DriverError> {
        let id = self.next_dag_node_id()?;
        self.dag_nodes.push(DagNodeEntry {
            raw,
            is_kernel,
            is_programmatic_kernel: false,
        });
        Ok(id)
    }

    fn is_programmatic_handle(&self, handle: Handle) -> bool {
        self.dag_nodes
            .iter()
            .any(|entry| entry.raw == handle && entry.is_programmatic_kernel)
    }

    fn resolve_dag_entries(&self, deps: &[DagNodeId]) -> Result<Vec<DagNodeEntry>, DriverError> {
        let mut entries: Vec<DagNodeEntry> = Vec::with_capacity(deps.len());
        for &DagNodeId(idx) in deps {
            let &entry = self.dag_nodes.get(idx as usize).ok_or(DriverError {
                operation: "kernel graph dag dependency",
                code: 0,
                description: "DAG dependency node id out of range".into(),
            })?;
            if !entries.iter().any(|e| e.raw == entry.raw) {
                entries.push(entry);
            }
        }
        Ok(entries)
    }

    fn resolve_dag_deps(&self, deps: &[DagNodeId]) -> Result<Vec<Handle>, DriverError> {
        Ok(self
            .resolve_dag_entries(deps)?
            .into_iter()
            .map(|e| e.raw)
            .collect())
    }

    fn add_memcpy_node_raw(
        &mut self,
        params: &Memcpy3DParams,
        dependencies: &[Handle],
    ) -> Result<(Handle, DagNodeId), DriverError> {
        let add = graph_symbol(self.context.driver.graph_add_memcpy_node)?;
        if params.width_in_bytes == 0 {
            return Err(DriverError {
                operation: "kernel graph memcpy node",
                code: 0,
                description: "memcpy graph node byte count must be > 0".into(),
            });
        }
        let id = self.next_dag_node_id()?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(
                    &mut raw,
                    self.raw,
                    dependencies.as_ptr(),
                    dependencies.len(),
                    params,
                    self.context.raw,
                ),
                "kernel graph memcpy node",
            )?;
        }
        self.dag_nodes.push(DagNodeEntry {
            raw,
            is_kernel: false,
            is_programmatic_kernel: false,
        });
        Ok((raw, id))
    }

    fn add_batch_mem_op_node_raw(
        &mut self,
        ops: &[StreamMemOp],
        dependencies: &[Handle],
    ) -> Result<(Handle, DagNodeId), DriverError> {
        let add = graph_symbol(self.context.driver.graph_add_batch_mem_op_node)?;
        if ops.is_empty() {
            return Err(DriverError {
                operation: "kernel graph batch mem op node",
                code: 0,
                description: "batch mem op node must contain >= 1 op".into(),
            });
        }
        let count = c_uint::try_from(ops.len()).map_err(|_| DriverError {
            operation: "kernel graph batch mem op node",
            code: 0,
            description: "batch mem op count exceeds u32".into(),
        })?;
        let id = self.next_dag_node_id()?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        let mut owned: Vec<StreamMemOp> = ops.to_vec();
        let params = BatchMemOpNodeParams {
            context: self.context.raw,
            count,
            operations: owned.as_mut_ptr(),
            flags: 0,
        };
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, dependencies.as_ptr(), dependencies.len(), &params),
                "kernel graph batch mem op node",
            )?;
        }
        self.dag_nodes.push(DagNodeEntry {
            raw,
            is_kernel: false,
            is_programmatic_kernel: false,
        });
        Ok((raw, id))
    }

    fn add_kernel_node_raw(
        &mut self,
        node: &KernelNodeParams,
        dependencies: &[Handle],
        programmatic_from: Option<&[Handle]>,
        is_programmatic_kernel: bool,
    ) -> Result<(Handle, DagNodeId), DriverError> {
        let add = graph_symbol(self.context.driver.graph_add_kernel_node)?;
        let connect = if programmatic_from.is_some() {
            Some(self.context.driver.graph_add_dependencies.ok_or(DriverError {
                operation: "kernel graph edge",
                code: 0,
                description: "the CUDA driver predates driver API 12.3 typed graph edges".into(),
            })?)
        } else {
            None
        };
        let id = self.next_dag_node_id()?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(
                    &mut raw,
                    self.raw,
                    dependencies.as_ptr(),
                    dependencies.len(),
                    node,
                ),
                "kernel graph node",
            )?;
        }
        if let (Some(connect), Some(from_nodes)) = (connect, programmatic_from) {
            // CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC out of the predecessor,
            // CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC.
            let data = EdgeData {
                from_port: 1,
                to_port: 0,
                kind: 1,
                reserved: [0; 5],
            };
            for from in from_nodes {
                unsafe {
                    self.context
                        .driver
                        .check(connect(self.raw, from, &raw, &data, 1), "kernel graph edge")?;
                }
            }
        }
        self.dag_nodes.push(DagNodeEntry {
            raw,
            is_kernel: true,
            is_programmatic_kernel,
        });
        Ok((raw, id))
    }

    /// Add a host-to-device memcpy node mirroring pinned host upload storage
    /// (`src_host`) into device VRAM (`dst_device`) for `bytes` bytes with
    /// explicit DAG predecessors `deps` (without consulting or mutating
    /// global `GraphFrontier` barriers).
    pub fn push_upload_deps(
        &mut self,
        dst_device: u64,
        src_host: *const u8,
        bytes: usize,
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let params = Memcpy3DParams::host_to_device(dst_device, src_host, bytes);
        let (raw, id) = self.add_memcpy_node_raw(&params, &dependencies)?;
        self.uploads.push(raw);
        Ok(id)
    }

    /// Add a device-to-host memcpy node (`cuGraphAddMemcpyNode`) copying
    /// `bytes` bytes from `src_device` to pinned `dst_host` with explicit DAG
    /// predecessors `deps` (without mutating global `GraphFrontier` barriers).
    pub fn push_memcpy_dtoh_deps(
        &mut self,
        dst_host: *mut u8,
        src_device: u64,
        bytes: usize,
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let params = Memcpy3DParams::device_to_host(dst_host, src_device, bytes);
        let (_raw, id) = self.add_memcpy_node_raw(&params, &dependencies)?;
        Ok(id)
    }

    /// Add a host-to-device memcpy node (`cuGraphAddMemcpyNode`) copying
    /// `bytes` bytes from pinned `src_host` to `dst_device` with explicit DAG
    /// predecessors `deps` (without mutating global `GraphFrontier` barriers).
    pub fn push_memcpy_htod_deps(
        &mut self,
        dst_device: u64,
        src_host: *const u8,
        bytes: usize,
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let params = Memcpy3DParams::host_to_device(dst_device, src_host, bytes);
        let (_raw, id) = self.add_memcpy_node_raw(&params, &dependencies)?;
        Ok(id)
    }

    /// Add a batched stream memory-operation node (`cuGraphAddBatchMemOpNode`)
    /// with explicit DAG predecessors `deps` (without mutating global
    /// `GraphFrontier` barriers).
    pub fn push_batch_mem_ops_deps(
        &mut self,
        ops: &[StreamMemOp],
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let (_raw, id) = self.add_batch_mem_op_node_raw(ops, &dependencies)?;
        Ok(id)
    }

    /// Index an explicit DAG operation for later executable rebinding. Only
    /// the builder can supply the just-created handle from this graph.
    pub(crate) fn register_external(&mut self, id: DagNodeId) {
        self.external_ops.push(self.dag_nodes[id.0 as usize].raw);
    }

    pub(crate) fn push_word_deps(
        &mut self, op: WordOperation, address: u64, value: u32, deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let id = self.push_batch_mem_ops_deps(&[op.of(address, value)], deps)?;
        self.operations.push(self.dag_nodes[id.0 as usize].raw);
        Ok(id)
    }

    /// Add an external kernel node (`cuGraphAddKernelNode_v2`) with explicit
    /// DAG predecessors `deps` (without mutating global `GraphFrontier`
    /// barriers).
    pub fn push_raw_kernel_deps(
        &mut self,
        node: &KernelNodeParams,
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let (_raw, id) = self.add_kernel_node_raw(node, &dependencies, None, false)?;
        Ok(id)
    }

    /// Add a kernel node after intra-kernel predecessors
    /// `after` (indexing `self.nodes`) and explicit DAG predecessors
    /// `external_deps`, preserving caller-declared cross-lane DAG edges without
    /// consulting or mutating global `GraphFrontier` barriers.
    pub fn push_kernel_deps(
        &mut self,
        node: &KernelNodeParams,
        edge: Edge,
        after: &[usize],
        external_deps: &[DagNodeId],
        allow_programmatic: bool,
    ) -> Result<DagNodeId, DriverError> {
        let ext_entries = self.resolve_dag_entries(external_deps)?;
        let mut predecessors = Vec::with_capacity(after.len() + ext_entries.len());
        let mut all_pdl_preds = true;
        for &node_idx in after {
            let handle = self.nodes[node_idx];
            if !predecessors.contains(&handle) {
                predecessors.push(handle);
                all_pdl_preds &= self.node_programmatic[node_idx];
            }
        }
        for entry in ext_entries {
            if !predecessors.contains(&entry.raw) {
                predecessors.push(entry.raw);
                all_pdl_preds &= entry.is_kernel && entry.is_programmatic_kernel;
            }
        }
        let is_pdl_node = edge == Edge::Programmatic;
        let programmatic = allow_programmatic
            && all_pdl_preds
            && is_pdl_node
            && predecessors.len() == 1
            && !self.dag.gated;
        let (raw, id) = if programmatic {
            self.add_kernel_node_raw(node, &[], Some(&predecessors), is_pdl_node)?
        } else {
            self.add_kernel_node_raw(node, &predecessors, None, is_pdl_node)?
        };
        self.nodes.push(raw);
        self.node_programmatic.push(is_pdl_node);
        Ok(id)
    }

    /// Add explicit completion dependency edges `from[i] -> to` via
    /// `cuGraphAddDependencies_v2` (Driver API 12.3+).
    #[allow(dead_code)]
    pub fn add_dag_dependencies(
        &mut self,
        from: &[DagNodeId],
        to: DagNodeId,
    ) -> Result<(), DriverError> {
        if from.is_empty() {
            return Ok(());
        }
        let connect = self.context.driver.graph_add_dependencies.ok_or(DriverError {
            operation: "kernel graph edge",
            code: 0,
            description: "the CUDA driver predates driver API 12.3 typed graph edges".into(),
        })?;
        let from_handles = self.resolve_dag_deps(from)?;
        let to_handle = self
            .dag_nodes
            .get(to.0 as usize)
            .ok_or(DriverError {
                operation: "kernel graph dag dependency",
                code: 0,
                description: "DAG target node id out of range".into(),
            })?
            .raw;
        let to_handles = vec![to_handle; from_handles.len()];
        let edge_data = vec![
            EdgeData {
                from_port: 0,
                to_port: 0,
                kind: 0,
                reserved: [0; 5],
            };
            from_handles.len()
        ];
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                connect(
                    self.raw,
                    from_handles.as_ptr(),
                    to_handles.as_ptr(),
                    edge_data.as_ptr(),
                    from_handles.len(),
                ),
                "kernel graph edge",
            )
        }
    }

    /// Add a host-to-device memcpy node mirroring pinned host upload storage
    /// into device VRAM, ordered after every current sink and before every
    /// subsequent node in the graph's DAG.
    pub fn push_upload(&mut self, dst_device: u64, src_host: *const u8, bytes: usize) -> Result<(), DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let params = Memcpy3DParams::host_to_device(dst_device, src_host, bytes);
        let (raw, _id) = self.add_memcpy_node_raw(&params, &dependencies)?;
        self.uploads.push(raw);
        self.dag.commit_barrier(raw, false);
        Ok(())
    }

    /// Add an event-record node of a mark, recording `event` once every
    /// current sink completes, or as the graph starts where none was
    /// ([`Self::push_event`]).
    pub fn push_mark(&mut self, event: &Event) -> Result<(), DriverError> {
        let raw = self.push_event(event)?;
        self.marks.push(raw);
        Ok(())
    }

    /// Add an event-record node recording `event` once every current sink
    /// completes, or as the graph starts where none was. A launch's chain
    /// runs through it, so the graph stays one chain, but for a programmatic
    /// edge, which only a kernel can source: there the node hangs off the
    /// chain (`push_kernel`) and remains in the frontier until the next
    /// barrier consumes it.
    pub fn push_event(&mut self, event: &Event) -> Result<Handle, DriverError> {
        let add = graph_symbol(self.context.driver.graph_add_event_record_node)?;
        let _ = self.next_dag_node_id()?;
        let mut raw = std::ptr::null_mut();
        {
            let _current = self.context.enter()?;
            let dependencies = self.dag.barrier_dependencies();
            unsafe {
                self.context.driver.check(
                    add(&mut raw, self.raw, dependencies.as_ptr(), dependencies.len(), event.raw()),
                    "kernel graph event record node",
                )?;
            }
        }
        let _ = self.push_dag_node(raw, false)?;
        self.dag.commit_barrier(raw, false);
        Ok(raw)
    }

    /// Add a node of one word operation on the word at device address
    /// `address`, once every current sink completes, or as the graph starts
    /// where none was. A wait holds every later node of the chain, a
    /// programmatic launch's too (`push_kernel`); a write hangs off a
    /// programmatic edge as an event-record node does.
    pub fn push_word(&mut self, operation: WordOperation, address: u64, value: u32) -> Result<(), DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let word = operation.of(address, value);
        let (raw, _id) = self.add_batch_mem_op_node_raw(&[word], &dependencies)?;
        self.operations.push(raw);
        self.dag.commit_barrier(raw, matches!(operation, WordOperation::Wait | WordOperation::WaitEq));
        Ok(())
    }

    /// Mark the graph frontier as having entered a host-gated wait (such as an
    /// in-kernel spinning `TimelineNode::Park`), sealing any pre-wait segment
    /// and linearizing all subsequent kernel nodes onto a single hardware queue.
    pub fn mark_wait_barrier(&mut self) {
        self.dag.mark_wait_barrier();
    }

    /// Add a kernel node after the nodes `after` names (by order of
    /// addition), by `edge` from each, and after a node added since them,
    /// unless the edge is programmatic: it starts before they complete,
    /// which waiting on that node would undo. After a wait it follows the
    /// wait to completion, whatever its edge. The driver copies the
    /// parameter values the node's `parameters` point to.
    pub fn push_kernel(&mut self, node: &KernelNodeParams, edge: Edge, after: &[usize]) -> Result<(), DriverError> {
        let after = after.iter().map(|&node| self.nodes[node]).collect::<Vec<_>>();
        let (programmatic, predecessors) =
            self.dag
                .kernel_plan_with_pred_check(edge, &after, |h| self.is_programmatic_handle(h));
        let is_pdl_node = edge == Edge::Programmatic;
        let (raw, _id) = if programmatic {
            self.add_kernel_node_raw(node, &[], Some(&predecessors), is_pdl_node)?
        } else {
            self.add_kernel_node_raw(node, &predecessors, None, is_pdl_node)?
        };
        self.nodes.push(raw);
        self.node_programmatic.push(is_pdl_node);
        self.dag.commit_kernel(raw, &predecessors);
        Ok(())
    }

    /// Add a batched stream memory-operation node (`cuGraphAddBatchMemOpNode`)
    /// as a DAG barrier after every current sink.
    pub fn push_batch_mem_ops(
        &mut self,
        ops: &[StreamMemOp],
        has_wait: bool,
    ) -> Result<Handle, DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let (raw, _id) = self.add_batch_mem_op_node_raw(ops, &dependencies)?;
        self.external_ops.push(raw);
        self.dag.commit_barrier(raw, has_wait);
        Ok(raw)
    }

    /// Add an external kernel node (`cuGraphAddKernelNode_v2`) as a DAG barrier
    /// after every current sink.
    pub fn push_raw_kernel(&mut self, node: &KernelNodeParams, host_gated: bool) -> Result<Handle, DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let (raw, _id) = self.add_kernel_node_raw(node, &dependencies, None, false)?;
        self.external_ops.push(raw);
        self.dag.commit_barrier(raw, host_gated);
        Ok(raw)
    }

    /// Add an external 1D memcpy node (`cuGraphAddMemcpyNode`) as a DAG barrier
    /// after every current sink.
    pub fn push_external_memcpy(&mut self, params: &Memcpy3DParams) -> Result<Handle, DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let (raw, _id) = self.add_memcpy_node_raw(params, &dependencies)?;
        self.external_ops.push(raw);
        self.dag.commit_barrier(raw, false);
        Ok(raw)
    }

    /// Upload-mirror memcpy node `index`, by order of addition.
    pub fn upload_node_at(&self, index: usize) -> Option<Handle> {
        self.uploads.get(index).copied()
    }

    /// Kernel node `index`, by order of addition.
    pub fn node(&self, index: usize) -> Handle {
        self.nodes[index]
    }

    /// Event-record node `index`, by order of addition.
    pub fn mark(&self, index: usize) -> Handle {
        self.marks[index]
    }

    /// Word-operation node `index`, by order of addition.
    pub fn word(&self, index: usize) -> Handle {
        self.operations[index]
    }

    /// External-op node `index`, by order of addition.
    pub fn external_op(&self, index: usize) -> Handle {
        self.external_ops[index]
    }

    /// An executable graph of the nodes added. The graph is kept by the
    /// caller while the executable's parameters may be set: they name its
    /// nodes ([`GraphExec::set_kernel`]).
    pub fn instantiate(&self) -> Result<GraphExec, DriverError> {
        let instantiate = graph_symbol(self.context.driver.graph_instantiate)?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            let _changing = self.context.changing_memory()?;
            self.context.driver.check(
                instantiate(&mut raw, self.raw, 0),
                "kernel graph instantiation",
            )?;
        }
        Ok(GraphExec {
            raw,
            context: self.context.clone(),
        })
    }
}

// A graph is a driver object usable from any thread with its context
// current; its owner serializes changes to it.
unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}

impl Drop for Graph {
    fn drop(&mut self) {
        if let (Some(destroy), Ok(_current)) =
            (self.context.driver.graph_destroy, self.context.enter())
        {
            unsafe {
                destroy(self.raw);
            }
        }
    }
}

/// An instantiated kernel graph. Launches of it already queued complete
/// even if it is destroyed.
pub(crate) struct GraphExec {
    raw: Handle,
    context: Arc<Context>,
}

// Graph executables are driver objects usable from any thread with their
// context current; launches of one are serialized by the owner.
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl GraphExec {
    /// Set up the executable's device resources on `stream` ahead of its
    /// first launch, which would otherwise do it: a driver call that can
    /// wait behind a kernel spinning on the host, so every graph is uploaded
    /// as it is instantiated, while no device work is queued.
    pub fn upload(&self, stream: &Stream) -> Result<(), DriverError> {
        let upload = graph_symbol(self.context.driver.graph_upload)?;
        let _current = self.context.enter()?;
        unsafe { self.context.driver.check(upload(self.raw, stream.raw()), "kernel graph upload") }
    }

    /// Set the parameters of `node`, a kernel node of the graph this
    /// executable was instantiated from, to `params` (the same function and
    /// geometry, other arguments) for every launch after this call. Launches
    /// already queued keep the parameters they were queued with, and the
    /// driver takes the new values at the next launch, in stream order, so
    /// no device work is waited for. The driver copies the values `params`
    /// points to.
    pub fn set_kernel(&self, node: Handle, params: &KernelNodeParams) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_kernel_node_set_params)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, params), "kernel graph node parameter update")
        }
    }

    /// Set the parameters of `node`, a host-to-device memcpy node of the graph
    /// this executable was instantiated from, for every launch after this call.
    pub fn set_upload(&self, node: Handle, dst_device: u64, src_host: *const u8, bytes: usize) -> Result<(), DriverError> {
        let params = Memcpy3DParams::host_to_device(dst_device, src_host, bytes);
        self.set_memcpy(node, &params)
    }

    /// Set the parameters of `node`, any 1D memcpy node of the graph this
    /// executable was instantiated from, for every launch after this call.
    pub fn set_memcpy(&self, node: Handle, params: &Memcpy3DParams) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_memcpy_node_set_params)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                set(self.raw, node, params, self.context.raw),
                "kernel graph memcpy node parameter update",
            )
        }
    }

    /// Have `node`, an event-record node of the graph this executable was
    /// instantiated from, record `event` for every launch after this call.
    /// Launches already queued keep the event they were queued with.
    pub fn set_event(&self, node: Handle, event: &Event) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_event_record_node_set_event)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, event.raw()), "kernel graph event update")
        }
    }

    /// Have `node`, a word-operation node of the graph this executable was
    /// instantiated from, do `operation` (its own) on the word at `address`
    /// with `value` for every launch after this call. Launches already
    /// queued keep what they were queued with.
    pub fn set_word(&self, node: Handle, operation: WordOperation, address: u64, value: u32) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_batch_mem_op_node_set_params)?;
        let _current = self.context.enter()?;
        let mut word = operation.of(address, value);
        let params = BatchMemOpNodeParams { context: self.context.raw, count: 1, operations: &mut word, flags: 0 };
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, &params), "kernel graph word operation update")
        }
    }

    /// Update a batched stream memory-operation node (`cuGraphExecBatchMemOpNodeSetParams`).
    pub fn set_batch_mem_ops(&self, node: Handle, ops: &[StreamMemOp]) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_batch_mem_op_node_set_params)?;
        let count = c_uint::try_from(ops.len()).map_err(|_| DriverError {
            operation: "kernel graph batch mem op update",
            code: 0,
            description: "batch mem op count exceeds u32".into(),
        })?;
        let _current = self.context.enter()?;
        let mut owned: Vec<StreamMemOp> = ops.to_vec();
        let params = BatchMemOpNodeParams {
            context: self.context.raw,
            count,
            operations: owned.as_mut_ptr(),
            flags: 0,
        };
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, &params), "kernel graph batch mem op update")
        }
    }

    /// Enable `node`, a node of the graph this executable was instantiated
    /// from, or disable it, for every launch after this call: a disabled
    /// node runs as an empty one, its dependencies kept. Launches already
    /// queued are unaffected.
    pub fn set_enabled(&self, node: Handle, enabled: bool) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_node_set_enabled)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, c_uint::from(enabled)), "kernel graph node enable")
        }
    }

    /// An outer error proves that cuGraphLaunch was never called. Once it
    /// runs, an error can refer to earlier asynchronous work and cannot
    /// certify absence of this graph from the stream.
    pub(crate) fn launch_attempt(&self, stream: &Stream) -> Result<Result<(), DriverError>, DriverError> {
        let _current = self.context.enter()?;
        let Some(status) = (unsafe { self.context.enqueue().graph_launch(self.raw, stream.raw()) }) else {
            return graph_symbol::<()>(None).map(Ok);
        };
        Ok(self.context.driver.check(status, "kernel graph launch"))
    }

    pub fn launch(&self, stream: &Stream) -> Result<(), DriverError> {
        self.launch_attempt(stream)?
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if let (Some(destroy), Ok(_current)) =
            (self.context.driver.graph_exec_destroy, self.context.enter())
        {
            let Ok(_changing) = self.context.changing_memory() else { return };
            unsafe {
                destroy(self.raw);
            }
        }
    }
}

/// Pinned host memory mapped into the device address space, with its bytes
/// charged: allocated and freed inside the change that records them
/// ([`Backed`]).
pub(crate) struct HostMapped(Backed<Mapped>);

impl std::ops::Deref for HostMapped {
    type Target = Mapped;

    fn deref(&self) -> &Mapped {
        &self.0
    }
}

impl HostMapped {
    /// Mapped host memory of `bytes`, its whole host pages charged to
    /// `entry`.
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: usize,
    ) -> Result<Self, seismic_native_target::errors::ExecutionError> {
        Backed::take(entry, host_pages_of(bytes)?, Wiring::Wired, |_| Mapped::allocate(context, bytes)).map(Self)
    }
}

/// Pinned host memory mapped into the device address space. The host writes
/// and reads it directly; kernels address it through `device`. A host write
/// made before a launch is visible to that launch, so filling it needs no
/// driver call and never waits for the device stream.
pub(crate) struct Mapped {
    host: *mut u8,
    pub device: u64,
    pub bytes: usize,
    context: Arc<Context>,
}

// The CUDA driver owns the pinned allocation; host access is plain memory
// access, and the owner serializes host access against device use.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    fn allocate(
        context: &Arc<Context>,
        bytes: usize,
    ) -> Result<Self, seismic_native_target::errors::ExecutionError> {
        // CU_MEMHOSTALLOC_DEVICEMAP
        const DEVICE_MAP: c_uint = 2;
        let failed = || crate::executor::allocation_error(bytes as u64, || seismic_native_target::errors::RefusalReading::Host);
        let _current = context.enter().map_err(failed())?;
        let mut host = std::ptr::null_mut();
        let changing = context.changing_memory().map_err(failed())?;
        unsafe {
            context
                .driver
                .check(
                    (context.driver.host_alloc)(&mut host, bytes.max(1), DEVICE_MAP),
                    "mapped host allocation",
                )
                .map_err(failed())?;
            // Owned from here, so a failed mapping query frees it.
            let mut mapped = Self {
                host: host.cast(),
                device: 0,
                bytes,
                context: context.clone(),
            };
            drop(changing);
            context
                .driver
                .check(
                    (context.driver.host_device_pointer)(&mut mapped.device, host, 0),
                    "mapped host device pointer",
                )
                .map_err(failed())?;
            Ok(mapped)
        }
    }

    /// Precondition (this module's own): `offset + bytes.len() <= self.bytes`.
    pub fn write_at(&self, offset: usize, bytes: &[u8]) {
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.bytes),
            "Mapped::write_at precondition: [{offset}, {offset}+{}) exceeds {} bytes",
            bytes.len(),
            self.bytes
        );
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.host.add(offset), bytes.len());
        }
    }

    /// The allocation's first byte on the host.
    pub fn host(&self) -> *mut u8 {
        self.host
    }

    /// Precondition (this module's own): `offset + bytes.len() <= self.bytes`.
    pub fn read_at(&self, offset: usize, bytes: &mut [u8]) {
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.bytes),
            "Mapped::read_at precondition: [{offset}, {offset}+{}) exceeds {} bytes",
            bytes.len(),
            self.bytes
        );
        unsafe {
            std::ptr::copy_nonoverlapping(self.host.add(offset), bytes.as_mut_ptr(), bytes.len());
        }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let Ok(_changing) = self.context.changing_memory() else { return };
            unsafe {
                (self.context.driver.free_host)(self.host.cast());
            }
        }
    }
}

/// The bytes a pinned host allocation of `bytes` takes: whole host pages,
/// which the driver pins.
pub(crate) fn host_pages_of(bytes: usize) -> Result<u64, seismic_native_target::errors::ExecutionError> {
    let page = seismic_memory::host_page()
        .map_err(|error| seismic_native_target::errors::ExecutionError::AllocationFailed(format!("the host page: {error}")))?;
    (bytes.max(1) as u64)
        .checked_next_multiple_of(page)
        .ok_or_else(|| seismic_native_target::errors::ExecutionError::AllocationFailed("a pinned host allocation overflows".into()))
}

/// Pinned host staging retained until every asynchronous upload that reads
/// it has completed on the submission stream, with its bytes charged:
/// allocated and freed inside the change that records them ([`Backed`]).
pub(crate) struct PinnedUpload(Backed<Pinned>);

impl std::ops::Deref for PinnedUpload {
    type Target = Pinned;

    fn deref(&self) -> &Pinned {
        &self.0
    }
}

impl std::ops::DerefMut for PinnedUpload {
    fn deref_mut(&mut self) -> &mut Pinned {
        &mut self.0
    }
}

impl PinnedUpload {
    /// Pinned host staging of `bytes`, its whole host pages charged to
    /// `entry`.
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: usize,
    ) -> Result<Self, seismic_native_target::errors::ExecutionError> {
        Backed::take(entry, host_pages_of(bytes)?, Wiring::Wired, |_| Pinned::allocate(context, bytes)).map(Self)
    }
}

/// The pinned allocation of a [`PinnedUpload`].
pub(crate) struct Pinned {
    pointer: *mut u8,
    bytes: usize,
    context: Arc<Context>,
}

// The CUDA driver owns the pinned allocation and accepts it from any host
// thread while its primary context is current there.
unsafe impl Send for Pinned {}

impl Pinned {
    fn allocate(
        context: &Arc<Context>,
        bytes: usize,
    ) -> Result<Self, seismic_native_target::errors::ExecutionError> {
        let failed = || crate::executor::allocation_error(bytes as u64, || seismic_native_target::errors::RefusalReading::Host);
        let _current = context.enter().map_err(failed())?;
        let mut pointer = std::ptr::null_mut();
        unsafe {
            let _changing = context.changing_memory().map_err(failed())?;
            context
                .driver
                .check(
                    (context.driver.allocate_host)(&mut pointer, bytes.max(1)),
                    "pinned host allocation",
                )
                .map_err(failed())?;
        }
        Ok(Self {
            pointer: pointer.cast(),
            bytes,
            context: context.clone(),
        })
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.pointer, self.bytes) }
    }

    /// Enqueues a copy from this retained staging allocation on the exact
    /// production stream owned by the opened CUDA service.
    pub fn upload(
        &self,
        stream: &Stream,
        source_offset: usize,
        destination: u64,
        bytes: usize,
    ) -> Result<(), DriverError> {
        assert!(
            source_offset
                .checked_add(bytes)
                .is_some_and(|end| end <= self.bytes),
            "PinnedUpload::upload source range exceeds its private staging allocation"
        );
        if bytes == 0 {
            return Ok(());
        }
        assert!(
            Arc::ptr_eq(&self.context, stream.context()),
            "PinnedUpload::upload precondition: staging and stream belong to one opened CUDA context"
        );
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context.enqueue().upload_async(destination, self.pointer.add(source_offset).cast(), bytes, stream.raw())
        };
        self.context.driver.check(status, "asynchronous upload")
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // The executor synchronizes the stream before releasing an in-flight
        // staging allocation. Driver teardown/device loss is the only path
        // where entering the context may fail; free is then best-effort.
        if let Ok(_current) = self.context.enter() {
            let Ok(_changing) = self.context.changing_memory() else { return };
            unsafe {
                (self.context.driver.free_host)(self.pointer.cast());
            }
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                let Ok(_changing) = self.context.changing_memory() else { return };
                (self.context.driver.free)(self.pointer);
            }
            self.context.driver_freed(self.bytes.max(1) as u64);
        }
    }
}

/// One loaded module; unloaded with its context. The device memory its
/// load took is charged to the device's own entry while it is loaded, where
/// the device was opened with one (`Context::charge_own_to`).
pub(crate) struct ModuleInner {
    pub raw: Handle,
    pub context: Arc<Context>,
    /// What its load took, as the device's free memory read it.
    taken: u64,
    /// Those bytes on the device's own entry; freed after the unload.
    _charge: Option<Charge>,
}

impl DropInChange for ModuleInner {
    fn drop_entry(&self) -> Option<&Arc<dyn Entry>> {
        self._charge.as_ref().map(Charge::entry)
    }

    /// The unload and the free of its bytes are one change.
    fn before_drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                let Ok(_changing) = self.context.changing_memory() else { return };
                (self.context.driver.module_unload)(self.raw);
            }
            self.context.driver_freed(self.taken);
        }
    }
}

pub(crate) struct Module(ScopedDrop<ModuleInner>);

impl std::ops::Deref for Module {
    type Target = ModuleInner;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

unsafe impl Send for Module {}
unsafe impl Sync for Module {}

/// A JIT link state; retains its log buffers until destroyed.
struct Linker {
    raw: Handle,
    context: Arc<Context>,
    info: Vec<u8>,
    error: Vec<u8>,
}

impl Drop for Linker {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.link_destroy)(self.raw);
            }
        }
    }
}

/// A toolchain (JIT) failure with the driver's log.
#[derive(Clone, Debug)]
pub(crate) enum JitError {
    /// The driver rejected the PTX or failed to link it.
    Toolchain { error: DriverError, log: String },
    /// A driver call unrelated to the PTX text failed.
    Driver(DriverError),
    /// The driver returned an empty or oversized image.
    MalformedImage(String),
}

fn log_text(buffer: &[u8]) -> String {
    let end = buffer.iter().position(|b| *b == 0).unwrap_or(buffer.len());
    String::from_utf8_lossy(&buffer[..end]).into_owned()
}

/// PTX -> cubin through the driver JIT.
///
/// Omits `CU_JIT_LOG_VERBOSE` on the normal production link path to avoid
/// driver info-log formatting overhead, retrying once with `LOG_VERBOSE = 1`
/// on link or image error so failure diagnostics remain identical.
pub(crate) fn compile_image(context: &Arc<Context>, source: &str) -> Result<Vec<u8>, JitError> {
    match compile_image_with_verbosity(context, source, false) {
        Ok(image) => Ok(image),
        Err(JitError::Toolchain { .. } | JitError::MalformedImage(_)) => {
            compile_image_with_verbosity(context, source, true)
        }
        Err(error) => Err(error),
    }
}

fn compile_image_with_verbosity(
    context: &Arc<Context>,
    source: &str,
    verbose: bool,
) -> Result<Vec<u8>, JitError> {
    let _current = context.enter().map_err(JitError::Driver)?;
    let driver = &context.driver;
    let mut info = vec![0u8; 16384];
    let mut error = vec![0u8; 16384];
    // CUDA driver JIT options: INFO_LOG_BUFFER(3)/SIZE(4), ERROR_LOG_BUFFER(5)/SIZE(6),
    // TARGET_FROM_CUCONTEXT(8), and optionally LOG_VERBOSE(12) on diagnostic retry.
    let mut options = [3, 4, 5, 6, 8, 12];
    let mut values = [
        info.as_mut_ptr().cast(),
        info.len() as *mut c_void,
        error.as_mut_ptr().cast(),
        error.len() as *mut c_void,
        std::ptr::null_mut(),
        std::ptr::without_provenance_mut::<c_void>(1),
    ];
    let option_count = if verbose { options.len() } else { options.len() - 1 };
    let mut raw = std::ptr::null_mut();
    unsafe {
        driver
            .check(
                (driver.link_create)(
                    option_count as u32,
                    options.as_mut_ptr(),
                    values.as_mut_ptr(),
                    &mut raw,
                ),
                "JIT link creation",
            )
            .map_err(JitError::Driver)?;
    }
    let linker = Linker {
        raw,
        context: context.clone(),
        info,
        error,
    };
    // The emitter never writes a NUL byte into PTX text (all text is
    // formatted from ASCII mnemonics and decimal/hex literals).
    let mut input = std::ffi::CString::new(source)
        .expect("PTX emitter precondition: emitted text contains no NUL byte")
        .into_bytes_with_nul();
    let status = unsafe {
        // CU_JIT_INPUT_PTX = 1
        (driver.link_add_data)(
            linker.raw,
            1,
            input.as_mut_ptr().cast(),
            input.len(),
            c"seismic.ptx".as_ptr(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    let toolchain = |status, operation| {
        driver
            .check(status, operation)
            .map_err(|error| JitError::Toolchain {
                error,
                log: log_text(&linker.error),
            })
    };
    toolchain(status, "PTX compilation")?;
    let mut image = std::ptr::null_mut();
    let mut size = 0;
    toolchain(
        unsafe { (driver.link_complete)(linker.raw, &mut image, &mut size) },
        "native image linking",
    )?;
    if image.is_null() || size == 0 || size > isize::MAX as usize {
        return Err(JitError::MalformedImage(format!(
            "driver returned an invalid native image ({size} bytes); log: {}",
            log_text(&linker.info)
        )));
    }
    // The image remains valid until `cuLinkDestroy`; copy before the linker
    // drops.
    Ok(unsafe { std::slice::from_raw_parts(image.cast::<u8>(), size) }.to_vec())
}

/// Load a CUBIN/PTX image and every entry function of it inside one
/// [`Context::taken_by`] window: where modules load lazily (the default from
/// driver API 12.2), `cuFuncLoad` allocates device memory on demand (and could
/// otherwise wait behind a kernel spinning on the host at first launch), so
/// every function is looked up and loaded here before measuring the module's
/// memory delta. A driver that loads lazily without `cuFuncLoad` (12.2 and
/// 12.3) still loads at first launch.
pub(crate) fn load_module(
    context: &Arc<Context>,
    image: &[u8],
    entries: &[&str],
) -> Result<(Module, Vec<Handle>), JitError> {
    let driver = &context.driver;
    // Entry names are ASCII without NUL.
    let names: Vec<std::ffi::CString> = entries
        .iter()
        .map(|entry| {
            std::ffi::CString::new(*entry)
                .expect("PTX emitter precondition: entry names contain no NUL byte")
        })
        .collect();
    let mut log = vec![0u8; 16384];
    // ERROR_LOG_BUFFER(5)/SIZE(6)
    let mut options = [5, 6];
    let mut values = [log.as_mut_ptr().cast::<c_void>(), log.len() as *mut c_void];
    // The load (module + eager cuFuncLoad of every kernel) and the record of
    // what it took are one change.
    let change = context.own_entry.get().map(|entry| (entry, entry.change()));
    let loaded = context.taken_by(|| {
        let mut raw = std::ptr::null_mut();
        let status = unsafe {
            (driver.module_load)(
                &mut raw,
                image.as_ptr().cast(),
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        if let Err(error) = driver.check(status, "native image loading") {
            return Ok(Err(JitError::Toolchain {
                error,
                log: log_text(&log),
            }));
        }
        let mut functions = Vec::with_capacity(names.len());
        for name in &names {
            let mut function: Handle = std::ptr::null_mut();
            let lookup = unsafe {
                driver.check(
                    (driver.module_function)(&mut function, raw, name.as_ptr()),
                    "kernel lookup",
                )
            };
            if let Err(error) = lookup {
                unsafe {
                    (driver.module_unload)(raw);
                }
                return Ok(Err(JitError::Driver(error)));
            }
            if let Some(load) = driver.function_load {
                let loaded = unsafe { driver.check(load(function), "kernel loading") };
                if let Err(error) = loaded {
                    unsafe {
                        (driver.module_unload)(raw);
                    }
                    return Ok(Err(JitError::Driver(error)));
                }
            }
            functions.push(function);
        }
        Ok(Ok((raw, functions)))
    });
    let (loaded, taken) = loaded.map_err(JitError::Driver)?;
    let (raw, functions) = loaded?;
    context.driver_allocated(taken);
    let module = Module(ScopedDrop::new(ModuleInner {
        raw,
        context: context.clone(),
        taken,
        _charge: change
            .as_ref()
            .map(|(entry, change)| Charge::took(change, entry, taken, Wiring::Pageable)),
    }));
    drop(change);
    for (&name, &function) in entries.iter().zip(&functions) {
        context
            .reserve_function_stack(name, function)
            .map_err(JitError::Driver)?;
    }
    Ok((module, functions))
}

/// Whether the module defines the global variable `name`.
pub(crate) fn module_defines(module: &Module, name: &str) -> Result<bool, DriverError> {
    // CUDA_ERROR_NOT_FOUND
    const NOT_FOUND: ResultCode = 500;
    let _current = module.context.enter()?;
    let name = std::ffi::CString::new(name)
        .expect("module global precondition: names contain no NUL byte");
    let mut pointer = 0u64;
    let mut bytes = 0usize;
    let status = unsafe {
        (module.context.driver.module_global)(&mut pointer, &mut bytes, module.raw, name.as_ptr())
    };
    if status == NOT_FOUND {
        return Ok(false);
    }
    module.context.driver.check(status, "module global lookup")?;
    Ok(true)
}

/// Authoritative `cuFuncGetAttribute` reflection on one loaded function.
/// Native reconciliation consumes these attributes before planning admission.
pub(crate) fn function_attribute(
    context: &Arc<Context>,
    function: Handle,
    key: c_int,
) -> Result<i32, DriverError> {
    let _current = context.enter()?;
    let mut value = 0;
    unsafe {
        context.driver.check(
            (context.driver.function_attribute)(&mut value, key, function),
            "native function attribute",
        )?;
    }
    Ok(value)
}

/// `cuFuncSetAttribute` on a loaded function.
pub(crate) fn set_function_attribute(
    context: &Arc<Context>,
    function: Handle,
    key: c_int,
    value: c_int,
) -> Result<(), DriverError> {
    let _current = context.enter()?;
    unsafe {
        context.driver.check(
            (context.driver.function_set_attribute)(function, key, value),
            "native function attribute update",
        )
    }
}

/// Authoritative occupancy of one concrete loaded function for an exact
/// block size and dynamic-shared byte count.
pub(crate) fn occupancy_max_active_blocks(
    context: &Arc<Context>,
    function: Handle,
    block_threads: u32,
    dynamic_shared_bytes: u64,
) -> Result<u32, DriverError> {
    let _current = context.enter()?;
    let block_threads = c_int::try_from(block_threads).map_err(|_| DriverError {
        operation: "native function occupancy query",
        code: -1,
        description: "block thread count exceeds driver ABI".into(),
    })?;
    let dynamic_shared_bytes = usize::try_from(dynamic_shared_bytes).map_err(|_| DriverError {
        operation: "native function occupancy query",
        code: -1,
        description: "dynamic shared byte count exceeds driver ABI".into(),
    })?;
    let mut blocks = 0;
    unsafe {
        context.driver.check(
            (context.driver.occupancy_max_active_blocks)(
                &mut blocks,
                function,
                block_threads,
                dynamic_shared_bytes,
            ),
            "native function occupancy query",
        )?;
    }
    u32::try_from(blocks).map_err(|_| DriverError {
        operation: "native function occupancy query",
        code: -1,
        description: "driver returned a negative active-block count".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device without virtual memory management (the A10-8Q vGPU slice)
    /// has `cuMemAlloc`'s page as its granularity, and nothing asks it the
    /// query it refuses; one that claims support and refuses the query
    /// (`CUDA_ERROR_NOT_SUPPORTED`, 801) is an error.
    #[test]
    fn device_granularity_follows_virtual_memory_support() {
        let refused = || -> Result<u64, DriverError> {
            Err(DriverError { operation: "allocation granularity", code: 801, description: "operation not supported".into() })
        };
        assert_eq!(device_memory_granularity(false, || panic!("a device without virtual memory is never queried")).unwrap(), LINEAR_PAGE);
        assert_eq!(device_memory_granularity(true, || Ok(4 << 20)).unwrap(), 4 << 20);
        assert_eq!(device_memory_granularity(true, refused).unwrap_err().code, 801);
    }

    #[test]
    fn host_node_access_uses_device_host_numa_location() {
        let host = MemoryLocation::host_numa(3);
        let access = host_node_access(2, host);
        assert_eq!(access[0].location.kind, 1);
        assert_eq!(access[0].location.id, 2);
        assert_eq!(access[0].flags, 3);
        assert_eq!(access[1].location.kind, 3);
        assert_eq!(access[1].location.id, 3);
        assert_eq!(access[1].flags, 3);
    }

    fn stack_limit(context: &Context) -> usize {
        let _current = context.enter().unwrap();
        let mut limit = 0usize;
        unsafe {
            context
                .driver
                .check(
                    (context.driver.context_get_limit)(&mut limit, CU_LIMIT_STACK_SIZE),
                    "stack limit query",
                )
                .unwrap();
        }
        limit
    }

    /// A function the reservation already covers is loaded with no stack
    /// limit call and no lock: a device's loads never serialize behind its
    /// own stack, or another device's, while it runs work.
    #[test]
    fn a_function_the_stack_covers_loads_without_a_limit_call() {
        let Some((_exclusive, opened)) = crate::test_device() else { return };
        let context = opened.service.context().clone();
        let driver = context.driver.clone();
        let ordinal = context.ordinal();
        let architecture = driver.attribute(75, ordinal).unwrap() as u32 * 10 + driver.attribute(76, ordinal).unwrap() as u32;
        // A frame of its own, within the reserved stack.
        let words = RESERVED_STACK_BYTES / 8;
        let source = format!(
            "extern \"C\" __global__ void framed(int* out, int seed) {{ volatile int frame[{words}]; \
             for (int i = 0; i < {words}; i++) frame[i] = i * seed; \
             out[threadIdx.x] = frame[(seed + threadIdx.x) % {words}]; }}"
        );
        let Ok(cubin) = crate::nvrtc::compile_cubin_named(&source, "framed.cu", architecture, &[]) else {
            return;
        };
        let calls = || context.limit_calls.load(std::sync::atomic::Ordering::Relaxed);
        let before = calls();
        for _ in 0..3 {
            let (_module, functions) = load_module(&context, &cubin.image, &["framed"]).unwrap();
            let local = function_attribute(&context, functions[0], LOCAL_SIZE_BYTES).unwrap() as usize;
            assert!(local > 0 && local <= RESERVED_STACK_BYTES, "the fixture's frame ({local} B) is within the reservation");
        }
        assert_eq!(calls(), before, "a covered function calls the driver's stack limit");
    }

    /// A retained context reserves `RESERVED_STACK_BYTES` per thread before
    /// anything measures the device, and a function whose frame is larger
    /// raises the reservation when it is loaded, not at its first launch,
    /// and holds what the raise took. Hosts without a CUDA device or NVRTC
    /// run nothing.
    #[test]
    fn a_function_beyond_the_reserved_stack_raises_it_at_load_and_holds_the_growth() {
        let Some((_exclusive, opened)) = crate::test_device() else { return };
        let context = opened.service.context().clone();
        let driver = context.driver.clone();
        let ordinal = context.ordinal();
        let reserved = stack_limit(&context);
        assert!(reserved >= RESERVED_STACK_BYTES);
        let architecture =
            driver.attribute(75, ordinal).unwrap() as u32 * 10 + driver.attribute(76, ordinal).unwrap() as u32;
        let words = RESERVED_STACK_BYTES / 2;
        let source = format!(
            "extern \"C\" __global__ void deep(int* out, int seed) {{ volatile int frame[{words}]; \
             for (int i = 0; i < {words}; i++) frame[i] = i * seed; \
             out[threadIdx.x] = frame[(seed + threadIdx.x) % {words}]; }}"
        );
        let Ok(cubin) = crate::nvrtc::compile_cubin_named(&source, "deep.cu", architecture, &[]) else {
            return;
        };
        let held = stack_growth(ordinal).bytes();
        let (_module, functions) = load_module(&context, &cubin.image, &["deep"]).unwrap();
        let local = function_attribute(&context, functions[0], LOCAL_SIZE_BYTES).unwrap() as usize;
        assert!(local > reserved, "the fixture's frame ({local} B) exceeds the reservation");
        assert!(stack_limit(&context) >= local);
        let sms = driver.attribute(16, ordinal).unwrap() as u64;
        let max_threads_per_sm = driver.attribute(39, ordinal).unwrap() as u64;
        let expected_max = (local - reserved) as u64 * sms * max_threads_per_sm;
        let expected_min = (local - reserved) as u64 * sms * max_threads_per_sm.min(1024);
        let grown = stack_growth(ordinal).bytes() - held;
        eprintln!(
            "reserved {reserved} B, frame {local} B, raise took {grown} bytes for {expected_min}..={expected_max} expected"
        );
        assert!(
            grown + (8 << 20) >= expected_min && grown <= expected_max + (64 << 20),
            "the raise took {grown} bytes; the reservation grew by {expected_min}..={expected_max}"
        );
    }

    #[test]
    fn graph_frontier_tracks_parallel_sinks_and_barrier_unions() {
        let handle = |id: usize| id as Handle;
        let (k1, k2, k3, e1, w1, k4, e2) = (
            handle(1),
            handle(2),
            handle(3),
            handle(4),
            handle(5),
            handle(6),
            handle(7),
        );

        let mut dag = GraphFrontier::new();
        // First root kernel at graph entry anchors `segment_root`; subsequent
        // independent roots (`after = &[]`) chain off `k1` (keeping a single
        // entry kernel root while allowing parallel branches off `k1`).
        let (prog, preds) = dag.kernel_plan(Edge::Complete, &[]);
        assert!(!prog && preds.is_empty());
        dag.commit_kernel(k1, &preds);
        let (prog, preds) = dag.kernel_plan(Edge::Complete, &[]);
        assert!(!prog && preds == vec![k1]);
        dag.commit_kernel(k2, &preds);
        let (prog, preds) = dag.kernel_plan(Edge::Complete, &[]);
        assert!(!prog && preds == vec![k1]);
        let k2b = handle(14);
        dag.commit_kernel(k2b, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k2, k2b]);

        // An event barrier waits on ALL current sinks, then becomes the sole sink.
        dag.commit_barrier(e1, false);
        assert_eq!(dag.barrier_dependencies(), &[e1]);

        // A non-programmatic kernel after k1 (with duplicate) while `since = Some(e1)`
        // depends on `after` union `since`, deduplicated.
        let (prog, preds) = dag.kernel_plan(Edge::Complete, &[k1, k1]);
        assert!(!prog);
        assert_eq!(preds, vec![k1, e1]);
        // Failing before commit leaves the frontier and `since` untouched.
        assert_eq!(dag.barrier_dependencies(), &[e1]);
        assert_eq!(dag.since, Some(e1));

        // Programmatic kernel after k2 with non-wait `since = Some(e1)` does NOT
        // wait on `e1`, so `e1` stays in the frontier beside `k3` and does NOT
        // claim `segment_root` (subsequent barrier-root kernels still wait on `e1`).
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[k2]);
        assert!(prog);
        assert_eq!(preds, vec![k2]);
        dag.commit_kernel(k3, &preds);
        assert_eq!(dag.barrier_dependencies(), &[e1, k3]);
        assert_eq!(dag.segment_root, None);

        // First barrier-root kernel after `e1` still waits on `e1` (NOT `k3`)
        // and becomes `segment_root`; a second barrier-root kernel chains off it.
        let (k3a, k3b) = (handle(15), handle(16));
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[]);
        assert!(!prog);
        assert_eq!(preds, vec![e1]);
        dag.commit_kernel(k3a, &preds);
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[]);
        assert!(prog);
        assert_eq!(preds, vec![k3a]);
        dag.commit_kernel(k3b, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k3, k3b]);

        // A wait barrier consumes all sinks, sets `gated`, and transitions
        // subsequent segments to single-chain post-wait linearization (`seen_wait`).
        dag.commit_barrier(w1, true);
        assert_eq!(dag.barrier_dependencies(), &[w1]);
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[k3]);
        assert!(!prog);
        assert_eq!(preds, vec![w1]);
        dag.commit_kernel(k4, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k4]);

        dag.commit_barrier(e2, false);
        assert_eq!(dag.barrier_dependencies(), &[e2]);

        // Post-wait kernels chain linearly (`e2 -> k5 -> k6 -> k7 -> k8`) while
        // preserving `Edge::Programmatic` between consecutive kernels so zero
        // auxiliary hardware queues can ever block behind `w1`.
        let (k5, k6, k7, k8) = (handle(8), handle(9), handle(10), handle(11));
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[]);
        assert!(!prog);
        assert_eq!(preds, vec![e2]);
        dag.commit_kernel(k5, &preds);
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[]);
        assert!(prog);
        assert_eq!(preds, vec![k5]);
        dag.commit_kernel(k6, &preds);
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[k5]);
        assert!(prog);
        assert_eq!(preds, vec![k6]);
        dag.commit_kernel(k7, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k7]);

        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[k6, k7]);
        assert!(prog);
        assert_eq!(preds, vec![k7]);
        dag.commit_kernel(k8, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k8]);
    }

    #[test]
    fn graph_frontier_linearizes_independent_successors_after_mark_wait_barrier() {
        let handle = |n: usize| n as Handle;
        let (k1, k2, k3, k_park, k_post1, k_post2, k_post3) = (
            handle(1),
            handle(2),
            handle(3),
            handle(4),
            handle(5),
            handle(6),
            handle(7),
        );

        // Pre-wait fork: k1 -> (k2 || k3), then mark_wait_barrier() for a
        // host-gated spinning park kernel.
        let mut dag = GraphFrontier::new();
        let (prog, preds) = dag.kernel_plan(Edge::Complete, &[]);
        assert!(!prog && preds.is_empty());
        dag.commit_kernel(k1, &preds);
        let (prog, preds) = dag.kernel_plan(Edge::Complete, &[k1]);
        assert!(!prog && preds == vec![k1]);
        dag.commit_kernel(k2, &preds);
        let (prog, preds) = dag.kernel_plan(Edge::Complete, &[k1]);
        assert!(!prog && preds == vec![k1]);
        dag.commit_kernel(k3, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k2, k3]);

        dag.mark_wait_barrier();
        // The parking kernel waits to completion on ALL current pre-wait sinks.
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[k2]);
        assert!(!prog);
        assert_eq!(preds, vec![k2, k3]);
        dag.commit_kernel(k_park, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k_park]);

        // Independent successors after the park kernel linearize onto a single
        // hardware compute queue rather than forking off `k_park` or rooting.
        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[k_park]);
        assert!(prog);
        assert_eq!(preds, vec![k_park]);
        dag.commit_kernel(k_post1, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k_post1]);

        let (prog, preds) = dag.kernel_plan(Edge::Programmatic, &[k_park]);
        assert!(prog);
        assert_eq!(preds, vec![k_post1]);
        dag.commit_kernel(k_post2, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k_post2]);

        let (prog, preds) = dag.kernel_plan(Edge::Complete, &[]);
        assert!(!prog);
        assert_eq!(preds, vec![k_post2]);
        dag.commit_kernel(k_post3, &preds);
        assert_eq!(dag.barrier_dependencies(), &[k_post3]);

        // Single-sink pre-wait case: `mark_wait_barrier` also blocks
        // programmatic overlap into the parking kernel itself (`gated = true`).
        let mut single = GraphFrontier::new();
        let (_, preds) = single.kernel_plan(Edge::Complete, &[]);
        single.commit_kernel(k1, &preds);
        single.mark_wait_barrier();
        let (prog, preds) = single.kernel_plan(Edge::Programmatic, &[k1]);
        assert!(!prog);
        assert_eq!(preds, vec![k1]);
        single.commit_kernel(k_park, &preds);
        let (prog, preds) = single.kernel_plan(Edge::Complete, &[]);
        assert!(!prog && preds == vec![k_park]);
        single.commit_kernel(k_post1, &preds);
        let (prog, preds) = single.kernel_plan(Edge::Complete, &[k_park]);
        assert!(!prog && preds == vec![k_post1]);
        single.commit_kernel(k_post2, &preds);
        assert_eq!(single.barrier_dependencies(), &[k_post2]);
    }

    #[test]
    fn pdl_requires_programmatic_predecessor_kernel() {
        let handle = |n: usize| n as Handle;
        let (k_multiwave, k_pdl_producer, k_pdl_consumer) = (handle(1), handle(2), handle(3));
        let mut dag = GraphFrontier::new();
        let (_, preds) = dag.kernel_plan_with_pred_check(Edge::Complete, &[], |_| false);
        dag.commit_kernel(k_multiwave, &preds);

        // A multi-wave (non-PDL) producer feeding a single-wave PDL consumer
        // MUST NOT receive a programmatic dependency edge (`md6q9t #6`).
        let (prog, preds) = dag.kernel_plan_with_pred_check(
            Edge::Programmatic,
            &[k_multiwave],
            |h| h == k_pdl_producer,
        );
        assert!(!prog, "non-PDL predecessor must not emit programmatic edge");
        assert_eq!(preds, vec![k_multiwave]);
        dag.commit_kernel(k_pdl_producer, &preds);

        // Once the predecessor itself is PDL-eligible, the single-predecessor
        // consumer may use a programmatic dependency edge.
        let (prog, preds) = dag.kernel_plan_with_pred_check(
            Edge::Programmatic,
            &[k_pdl_producer],
            |h| h == k_pdl_producer,
        );
        assert!(prog, "PDL-eligible predecessor should admit programmatic edge");
        assert_eq!(preds, vec![k_pdl_producer]);
        dag.commit_kernel(k_pdl_consumer, &preds);
    }

    #[test]
    fn transfer_and_sync_creates_event_first_and_drains_stream_on_record_failure() {
        let log = std::cell::RefCell::new(Vec::<&'static str>::new());
        let push = |step: &'static str| log.borrow_mut().push(step);

        // Event creation failure aborts before enqueueing any async DMA.
        let err = run_transfer_and_sync::<&'static str, ()>(
            || {
                push("create");
                Err("oom")
            },
            || {
                push("enqueue");
                Ok(())
            },
            |_| {
                push("record");
                Ok(())
            },
            |_| {
                push("sync_event");
                Ok(())
            },
            || push("sync_stream"),
            |_| push("destroy"),
        );
        assert_eq!(err, Err("oom"));
        assert_eq!(*log.borrow(), vec!["create"]);

        // Enqueue failure destroys the pre-created event without synchronizing.
        log.borrow_mut().clear();
        let err = run_transfer_and_sync::<&'static str, ()>(
            || {
                push("create");
                Ok(())
            },
            || {
                push("enqueue");
                Err("invalid")
            },
            |_| {
                push("record");
                Ok(())
            },
            |_| {
                push("sync_event");
                Ok(())
            },
            || push("sync_stream"),
            |_| push("destroy"),
        );
        assert_eq!(err, Err("invalid"));
        assert_eq!(*log.borrow(), vec!["create", "enqueue", "destroy"]);

        // Record failure after enqueue falls back to synchronous stream drain
        // before returning to the caller.
        log.borrow_mut().clear();
        let err = run_transfer_and_sync::<&'static str, ()>(
            || {
                push("create");
                Ok(())
            },
            || {
                push("enqueue");
                Ok(())
            },
            |_| {
                push("record");
                Err("record_failed")
            },
            |_| {
                push("sync_event");
                Ok(())
            },
            || push("sync_stream"),
            |_| push("destroy"),
        );
        assert_eq!(err, Err("record_failed"));
        assert_eq!(
            *log.borrow(),
            vec!["create", "enqueue", "record", "sync_stream", "destroy"]
        );

        // Happy path uses the blocking event without calling sync_stream.
        log.borrow_mut().clear();
        let ok = run_transfer_and_sync::<&'static str, ()>(
            || {
                push("create");
                Ok(())
            },
            || {
                push("enqueue");
                Ok(())
            },
            |_| {
                push("record");
                Ok(())
            },
            |_| {
                push("sync_event");
                Ok(())
            },
            || push("sync_stream"),
            |_| push("destroy"),
        );
        assert_eq!(ok, Ok(()));
        assert_eq!(
            *log.borrow(),
            vec!["create", "enqueue", "record", "sync_event", "destroy"]
        );
    }

    #[test]
    fn classify_query_status_treats_success_and_not_ready_as_non_error_flush() {
        assert_eq!(classify_query_status(0), Ok(true));
        assert_eq!(classify_query_status(NOT_READY), Ok(false));
        // Real CUDA errors (e.g. CUDA_ERROR_ILLEGAL_ADDRESS = 700,
        // CUDA_ERROR_LAUNCH_FAILED = 719) must propagate as errors.
        assert_eq!(classify_query_status(700), Err(700));
        assert_eq!(classify_query_status(719), Err(719));
    }

    /// Regression for lost wakeup in `HostGatedFlightGuard::release_when`:
    /// when a background thread enters `changing_memory()` while a host-gated
    /// flight is still un-deferred (`deferred_flights` empty), it parks in
    /// indefinite `Condvar::wait`. Calling `release_when()` with a still-running
    /// predicate must wake that waiter into the bounded polling loop so a
    /// subsequent `begin_host_gated_flight()` on the submitting thread never
    /// deadlocks once the first flight finishes.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "a test starts threads of its own"
    )]
    fn memory_gate_release_when_wakes_waiting_changing_memory_and_subsequent_flight() {
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;

        let stack = Arc::new(StackGrowth::default());
        let flight0_done = Arc::new(AtomicBool::new(false));
        let mut guard0 = stack.begin_host_gated_flight().unwrap();
        guard0.issued();

        // Background thread enters `changing_memory()` while `deferred_flights`
        // is empty and blocks with `changing_memory_waiting == 1`.
        let (mem_entered_tx, mem_entered_rx) = mpsc::channel();
        let (mem_done_tx, mem_done_rx) = mpsc::channel();
        let mem_stack = Arc::clone(&stack);
        let mem_thread = std::thread::spawn(move || {
            let _ = mem_entered_tx.send(());
            let _changing = mem_stack.changing_memory().unwrap();
            let _ = mem_done_tx.send(());
        });
        mem_entered_rx.recv().unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while stack.memory_gate.state.lock().unwrap().changing_memory_waiting == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "changing_memory waiter never entered MemoryGate"
            );
            std::thread::sleep(Duration::from_micros(50));
        }

        // Defer flight 0 while it is still running (`flight0_done == false`),
        // then simulate flight 0 completing shortly after the submitting thread
        // calls `begin_host_gated_flight()` for flight 1.
        let pred_flag = Arc::clone(&flight0_done);
        guard0.release_when(move || Ok(pred_flag.load(AtomicOrdering::Acquire))).unwrap();

        let completer_flag = Arc::clone(&flight0_done);
        let completer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            completer_flag.store(true, AtomicOrdering::Release);
        });

        let (flight1_tx, flight1_rx) = mpsc::channel();
        let f1_stack = Arc::clone(&stack);
        let f1_thread = std::thread::spawn(move || {
            let guard1 = StackGrowth::begin_host_gated_flight(&f1_stack).unwrap();
            drop(guard1);
            let _ = flight1_tx.send(());
        });

        mem_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("changing_memory() deadlocked waiting on deferred flight");
        flight1_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("subsequent begin_host_gated_flight() deadlocked behind changing_memory()");

        completer.join().unwrap();
        mem_thread.join().unwrap();
        f1_thread.join().unwrap();
        assert_eq!(
            stack.memory_gate.active_host_gated.load(AtomicOrdering::Acquire),
            0
        );
    }

    /// Regression for re-entrant `begin_host_gated_flight()` AB-BA deadlock:
    /// if a thread already holds an un-deferred `HostGatedFlightGuard` (such as
    /// `DirectBatch::reserve_host_gate`) while a background thread queues in
    /// `changing_memory()` (`changing_memory_waiting == 1`), a nested
    /// `begin_host_gated_flight()` on that same thread must proceed rather than
    /// blocking behind the waiting `changing_memory()`.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "a test starts threads of its own"
    )]
    fn memory_gate_reentrant_begin_host_gated_flight_never_deadlocks_against_waiting_changing_memory() {
        use std::sync::mpsc;

        let stack = Arc::new(StackGrowth::default());
        let (done_tx, done_rx) = mpsc::channel();
        let worker_stack = Arc::clone(&stack);
        let worker = std::thread::spawn(move || {
            let guard1 = StackGrowth::begin_host_gated_flight(&worker_stack).unwrap();

            let (mem_done_tx, mem_done_rx) = mpsc::channel();
            let mem_stack = Arc::clone(&worker_stack);
            let mem_thread = std::thread::spawn(move || {
                let _changing = mem_stack.changing_memory().unwrap();
                let _ = mem_done_tx.send(());
            });
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while worker_stack.memory_gate.state.lock().unwrap().changing_memory_waiting == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "changing_memory waiter never entered MemoryGate"
                );
                std::thread::sleep(Duration::from_micros(50));
            }

            // Re-entrant acquisition on the same thread must not block behind
            // the waiting `changing_memory()` call.
            let guard2 = StackGrowth::begin_host_gated_flight(&worker_stack).unwrap();
            drop(guard2);
            drop(guard1);

            mem_done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("changing_memory() did not wake after both guards dropped");
            mem_thread.join().unwrap();
            let _ = done_tx.send(());
        });

        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("re-entrant begin_host_gated_flight() deadlocked against waiting changing_memory()");
        worker.join().unwrap();
        assert_eq!(
            stack.memory_gate.active_host_gated.load(AtomicOrdering::Acquire),
            0
        );
    }

    #[test]
    fn memory_gate_first_peer_query_error_is_returned_without_permit_reuse() {
        let stack = Arc::new(StackGrowth::default());
        let mut flight = stack.begin_host_gated_flight().unwrap();
        flight.issued();
        let error = flight.release_when(|| {
            Err(DriverError { operation: "stream query", code: 719, description: "fault".into() })
        }).unwrap_err();
        assert!(error.description.contains("stream query"));
        assert_eq!(stack.try_changing_memory().err(), Some(error));
        assert_eq!(stack.memory_gate.active_host_gated.load(AtomicOrdering::Acquire), 1);
        let independent = StackGrowth::default();
        assert!(independent.try_changing_memory().unwrap().is_some());
    }

    #[test]
    #[allow(clippy::disallowed_methods, reason = "a test starts its own waiter")]
    fn memory_gate_query_failure_and_lost_flush_wake_writers_without_releasing() {
        use std::sync::mpsc;
        for lost_flush in [false, true] {
            let stack = Arc::new(StackGrowth::default());
            let mut flight = stack.begin_host_gated_flight().unwrap();
            flight.issued();
            let sibling = stack.begin_host_gated_flight().unwrap();
            let (tx, rx) = mpsc::channel();
            let writer = stack.clone();
            let thread = std::thread::spawn(move || {
                tx.send(writer.changing_memory().err()).unwrap();
            });
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while !stack.has_changing_memory_pending() {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            let queries = Arc::new(AtomicU32::new(0));
            if lost_flush {
                // No recorded event can be handed off on failed flush or unwind.
                drop(flight);
            } else {
                let calls = queries.clone();
                // The writer can observe the permanent fault between
                // handoff and return, or after the handoff has returned.
                let _ = flight.release_when(move || {
                    if calls.fetch_add(1, AtomicOrdering::Relaxed) == 0 {
                        Ok(false)
                    } else {
                        Err(DriverError { operation: "event query", code: 700, description: "fault".into() })
                    }
                });
            }
            let error = rx.recv_timeout(Duration::from_secs(2)).unwrap().expect("no mutation permit");
            thread.join().unwrap();
            drop(sibling);
            assert!(!stack.has_changing_memory_pending());
            assert_eq!(stack.try_changing_memory().err(), Some(error.clone()));
            assert_eq!(stack.begin_host_gated_flight().err(), Some(error));
            assert_eq!(stack.memory_gate.active_host_gated.load(AtomicOrdering::Acquire), 1);
            assert_eq!(queries.load(AtomicOrdering::Relaxed), if lost_flush { 0 } else { 2 });
            assert_eq!(Arc::strong_count(&queries), if lost_flush { 1 } else { 2 });
        }
    }

    #[test]
    #[allow(clippy::disallowed_methods, reason = "reproduce a pending memory writer")]
    fn memory_gate_unreleased_collective_quarantines_deferred_event_and_wakes_writer() {
        use std::sync::mpsc;
        let stack = Arc::new(StackGrowth::default());
        let mut flight = stack.begin_host_gated_flight().unwrap();
        flight.issued();
        let event = Arc::new(());
        let retained = Arc::clone(&event);
        flight.release_when(move || {
            let _keep_alive = &retained;
            Ok(false)
        }).unwrap();

        let (tx, rx) = mpsc::channel();
        let writer = Arc::clone(&stack);
        let thread = std::thread::spawn(move || tx.send(writer.changing_memory().err()).unwrap());
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !stack.has_changing_memory_pending() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        stack.quarantine_host_gate("rank launch unresolved");
        stack.quarantine_host_gate("later teardown");
        let error = rx.recv_timeout(Duration::from_secs(2)).unwrap().expect("no writer permit");
        thread.join().unwrap();
        assert!(error.description.contains("rank launch unresolved"));
        assert_eq!(stack.try_changing_memory().err(), Some(error.clone()));
        assert_eq!(stack.begin_host_gated_flight().err(), Some(error));
        assert_eq!(Arc::strong_count(&event), 2);
        assert_eq!(stack.memory_gate.active_host_gated.load(AtomicOrdering::Acquire), 1);
    }

    #[test]
    fn overlapping_collective_issues_share_only_common_primary_contexts() {
        let first = CollectiveIssueOrder::new([0, 1].into());
        let reversed = CollectiveIssueOrder::new([1, 0].into());
        let second = CollectiveIssueOrder::new([2, 1].into());
        for (a, b) in first.0.iter().zip(reversed.0.iter()) {
            assert!(Arc::ptr_eq(a, b));
        }
        let issue = first.acquire();
        assert!(second.0[0].collective_issue.try_lock().is_err());
        assert!(second.0[1].collective_issue.try_lock().is_ok());
        drop(issue);
        assert!(second.0[0].collective_issue.try_lock().is_ok());
    }

    #[test]
    fn try_changing_memory_defers_while_host_gated_and_succeeds_once_released() {
        let stack = Arc::new(StackGrowth::default());
        let flight = StackGrowth::begin_host_gated_flight(&stack).unwrap();
        assert!(
            stack.try_changing_memory().unwrap().is_none(),
            "try_changing_memory must return None immediately while a host-gated flight is active"
        );
        drop(flight);

        let guard = stack
            .try_changing_memory()
            .unwrap()
            .expect("try_changing_memory succeeds once no host-gated flight is active");
        assert!(
            stack.try_changing_memory().unwrap().is_none(),
            "a second concurrent try_changing_memory returns None while active"
        );
        drop(guard);

        // Deferred flight completion predicate pruned before returning Some.
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_flag = Arc::clone(&done);
        let mut deferred = stack.begin_host_gated_flight().unwrap();
        deferred.issued();
        deferred.release_when(move || Ok(done_flag.load(AtomicOrdering::Acquire))).unwrap();
        assert!(stack.try_changing_memory().unwrap().is_none());
        done.store(true, AtomicOrdering::Release);
        assert!(
            stack.try_changing_memory().unwrap().is_some(),
            "try_changing_memory prunes completed deferred flights and succeeds"
        );
    }

    /// Regression for BUG-002 class 4-link deadlock:
    /// 1. When a host-gated flight is already active (`active_host_gated > 0`)
    ///    and a background thread enters `changing_memory()`
    ///    (`changing_memory_waiting == 1`), a second thread calling
    ///    `begin_host_gated_flight()` (which may hold `device.native.order`)
    ///    MUST NOT block behind `changing_memory_waiting` (which would block
    ///    `NativeQueue::Fill` answerers needed to finish the active flight).
    /// 2. `wait_for_changing_memory()` (called OUTSIDE `device.native.order`)
    ///    yields until `changing_memory()` runs and completes once active
    ///    flights drain to 0, preserving writer priority with zero lock hold.
    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "a test starts threads of its own"
    )]
    fn memory_gate_active_flight_never_blocks_begin_behind_waiting_changing_memory_and_wait_yields_outside() {
        use std::sync::mpsc;

        let stack = Arc::new(StackGrowth::default());
        assert!(!stack.has_changing_memory_pending());

        let flight0 = StackGrowth::begin_host_gated_flight(&stack).unwrap();

        // Background thread enters `changing_memory()` and waits on `flight0`.
        let (mem_done_tx, mem_done_rx) = mpsc::channel();
        let mem_stack = Arc::clone(&stack);
        let mem_thread = std::thread::spawn(move || {
            let _changing = mem_stack.changing_memory().unwrap();
            let _ = mem_done_tx.send(());
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !stack.has_changing_memory_pending() {
            assert!(
                std::time::Instant::now() < deadline,
                "changing_memory waiter never published changing_memory_pending"
            );
            std::thread::sleep(Duration::from_micros(50));
        }

        // Another thread calling `begin_host_gated_flight()` while `flight0` is
        // still active must proceed immediately rather than blocking while
        // holding `device.native.order`.
        let (f1_done_tx, f1_done_rx) = mpsc::channel();
        let f1_stack = Arc::clone(&stack);
        let f1_thread = std::thread::spawn(move || {
            let flight1 = StackGrowth::begin_host_gated_flight(&f1_stack).unwrap();
            drop(flight1);
            let _ = f1_done_tx.send(());
        });
        f1_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("begin_host_gated_flight blocked on changing_memory_waiting while active_host_gated > 0");
        f1_thread.join().unwrap();

        // A caller yielding OUTSIDE `device.native.order` via
        // `wait_for_changing_memory()` waits until `flight0` finishes and
        // `changing_memory()` runs.
        let (yield_done_tx, yield_done_rx) = mpsc::channel();
        let yield_stack = Arc::clone(&stack);
        let yield_thread = std::thread::spawn(move || {
            yield_stack.wait_for_changing_memory();
            let _ = yield_done_tx.send(());
        });
        assert!(
            yield_done_rx.recv_timeout(Duration::from_millis(20)).is_err(),
            "wait_for_changing_memory must wait while changing_memory is pending"
        );

        drop(flight0);
        mem_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("changing_memory did not complete once flight0 dropped");
        yield_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("wait_for_changing_memory did not wake after changing_memory completed");

        mem_thread.join().unwrap();
        yield_thread.join().unwrap();
        assert!(!stack.has_changing_memory_pending());
        assert_eq!(
            stack.memory_gate.active_host_gated.load(AtomicOrdering::Acquire),
            0
        );
    }
}

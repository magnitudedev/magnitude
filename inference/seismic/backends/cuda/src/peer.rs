//! Public CUDA peer-to-peer, portable mapped memory, batched stream memory
//! operations, and explicit graph primitives for cross-device collectives
//! (`seismic-collectives`).
//!
//! Reuses `seismic-cuda`'s single loaded [`Driver`], primary [`Context`]
//! retention, and `changing_memory` deadlock-avoidance gate.

pub use crate::driver::DriverError;
use crate::driver::{
    BatchMemOpNodeParams, Context, Driver, Handle, KernelNodeParams, Memcpy3DParams, StreamMemOp,
    WordOperation,
};
use std::ffi::{c_int, c_uint, c_void, CString};
use std::sync::{Arc, Mutex};

/// `CU_STREAM_NON_BLOCKING`.
const CU_STREAM_NON_BLOCKING: c_uint = 1;
/// `CU_EVENT_BLOCKING_SYNC`.
const CU_EVENT_BLOCKING_SYNC: c_uint = 1;
/// `CU_EVENT_DISABLE_TIMING`.
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
/// `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`.
const CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP: c_uint = 1 | 2;
/// `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_WRITECOMBINED`.
const CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP_WC: c_uint = 1 | 2 | 4;
/// `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED`.
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;

/// `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`.
const CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID: c_int = 134;
/// `CU_MEMHOSTREGISTER_DEVICEMAP` (context-local device-mapped host memory;
/// intentionally omits `PORTABLE` so peer contexts never attach cross-context
/// tracking references to another context's primary registration).
const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 2;
/// `CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP`.
const CU_MEMHOSTREGISTER_PORTABLE_DEVICEMAP: c_uint = 1 | 2;

/// Backing storage for a [`PortableMapped`] pinned host allocation.
enum PortableMappedBacking {
    /// Allocated via `cuMemHostAlloc` and freed via `cuMemFreeHost`.
    CudaHostAlloc,
    /// Backed by an OS shared memory object (`memfd` / Windows pagefile
    /// section) whose primary virtual range is registered on the owning
    /// context with `PORTABLE | DEVICEMAP` and whose peer contexts each map
    /// and register their own local alias (`DEVICEMAP` without `PORTABLE`)
    /// over the same physical RAM pages.
    SharedRegistered(seismic_memory::SharedHostMapping),
    /// Virtual mapping permanently retained because `cuMemHostUnregister` failed.
    Quarantined,
}

/// Peer-context-local `CU_MEMHOSTREGISTER_DEVICEMAP` view of a
/// [`PortableMapped`] shared backing.
///
/// NVIDIA driver `595.x` hits a use-after-free SIGSEGV during
/// `cuDevicePrimaryCtxRelease_v2` if context B executes `cuStreamBatchMemOp_v2`,
/// `cuStreamWriteValue32_v2`, `cuStreamWaitValue32_v2`, or
/// `cuGraphAddBatchMemOpNode` against a portable host allocation registered on
/// a different context A. Giving each peer context its own local alias
/// registration over the same physical pages keeps every stream/graph memory
/// operation context-local by construction.
struct PeerMappedView {
    raw_ctx: usize,
    dev_ptr: u64,
    view: Option<seismic_memory::SharedHostView>,
    context: Arc<Context>,
}

impl Drop for PeerMappedView {
    fn drop(&mut self) {
        let Some(view) = self.view.take() else {
            return;
        };
        let host = view.as_ptr();
        let driver = &self.context.driver;
        let context = &self.context;
        let mut view = Some(view);
        let unmapped = teardown_mmap_registered(
            || {
                let Ok(_current) = context.enter() else {
                    return false;
                };
                let _changing = context.changing_memory();
                unsafe {
                    driver
                        .check((driver.host_unregister)(host.cast()), "peer host unregister")
                        .is_ok()
                }
            },
            || {
                drop(view.take());
            },
        );
        if !unmapped {
            if let Some(retained) = view.take() {
                retained.quarantine();
            }
        }
    }
}

/// `CUDA_ERROR_INVALID_VALUE`, `CUDA_ERROR_OPERATING_SYSTEM`, `CUDA_ERROR_NOT_SUPPORTED`:
/// non-terminal `cuMemHostRegister` refusals where falling back to `cuMemHostAlloc` is safe.
fn is_non_terminal_host_register_error(code: i32) -> bool {
    matches!(code, 1 | 304 | 801)
}

/// Transition `MmapRegistered` teardown: `munmap` is ONLY invoked when
/// `unregister` succeeds; on any indeterminate unregister failure the virtual
/// mapping is quarantined (retained) so live GPU/IOMMU DMA mappings never
/// alias recycled virtual pages.
fn teardown_mmap_registered<U, M>(unregister: U, unmap: M) -> bool
where
    U: FnOnce() -> bool,
    M: FnOnce(),
{
    if unregister() {
        unmap();
        true
    } else {
        false
    }
}

/// A single 32-bit stream/graph memory operation in a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BatchOpKind {
    /// `CU_STREAM_MEM_OP_WAIT_VALUE_32` with `CU_STREAM_WAIT_VALUE_GEQ`
    /// (cyclic signed 32-bit comparison: `(i32)(*addr - value) >= 0`).
    WaitGeq,
    /// `CU_STREAM_MEM_OP_WAIT_VALUE_32` with `CU_STREAM_WAIT_VALUE_EQ`
    /// (`*addr == value`).
    WaitEq,
    /// `CU_STREAM_MEM_OP_WRITE_VALUE_32` with `CU_STREAM_WRITE_VALUE_DEFAULT`
    /// (includes release memory barrier).
    Write,
}

impl BatchOpKind {
    pub(crate) fn to_raw(self, address: u64, value: u32) -> StreamMemOp {
        match self {
            Self::WaitGeq => WordOperation::Wait.of(address, value),
            Self::WaitEq => WordOperation::WaitEq.of(address, value),
            Self::Write => WordOperation::Write.of(address, value),
        }
    }

    pub(crate) fn is_wait(self) -> bool {
        matches!(self, Self::WaitGeq | Self::WaitEq)
    }

    pub(crate) fn tag(self) -> u64 {
        match self {
            Self::WaitGeq => 1,
            Self::WaitEq => 2,
            Self::Write => 3,
        }
    }
}

/// Retained primary CUDA context for one device ordinal, suitable for
/// cross-device collective coordination.
/// RAII guard keeping a [`PeerContext`] current on the calling thread until
/// dropped, eliminating redundant `cuCtxSetCurrent` round-trips across batched
/// calls on one rank.
pub struct PeerContextGuard<'a>(#[allow(dead_code)] crate::driver::Current<'a>);

#[derive(Clone)]
pub struct PeerContext {
    context: Arc<Context>,
}

impl PeerContext {
    /// Retain the primary CUDA context for `ordinal`.
    pub fn retain(ordinal: u32) -> Result<Self, DriverError> {
        let driver = Driver::load().map_err(|description| DriverError {
            operation: "driver load",
            code: 0,
            description,
        })?;
        let ordinal = c_int::try_from(ordinal).map_err(|_| DriverError {
            operation: "primary context retain",
            code: 0,
            description: "CUDA device ordinal exceeds driver ABI".into(),
        })?;
        let context = Context::retain(driver, ordinal)?;
        Ok(Self { context })
    }

    /// The CUDA device ordinal of this context.
    pub fn ordinal(&self) -> u32 {
        self.context.ordinal() as u32
    }

    /// Make this context current on the calling thread until the returned guard
    /// drops (allowing callers to batch multiple driver calls on one rank
    /// without redundant `cuCtxSetCurrent` round-trips).
    pub fn enter(&self) -> Result<PeerContextGuard<'_>, DriverError> {
        self.context.enter().map(PeerContextGuard)
    }

    /// The loaded CUDA driver API version (`cuDriverGetVersion`).
    pub fn driver_version(&self) -> Result<i32, DriverError> {
        self.context.driver.version()
    }

    /// `cuDeviceCanAccessPeer`: whether this device can directly access
    /// `peer`'s device memory.
    pub fn can_access_peer(&self, peer: &Self) -> Result<bool, DriverError> {
        self.context
            .driver
            .can_access_peer(self.context.ordinal(), peer.context.ordinal())
    }

    /// `cuCtxEnablePeerAccess`: enable direct peer memory access from this
    /// context to `peer`. Idempotent when peer access is already enabled.
    pub fn enable_peer_access(&self, peer: &Self) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        let status = unsafe { (self.context.driver.ctx_enable_peer_access)(peer.context.raw(), 0) };
        if status == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Ok(());
        }
        self.context.driver.check(status, "enable peer access")
    }

    /// Whether the loaded driver exposes `cuGraphAddBatchMemOpNode` and
    /// `cuGraphExecBatchMemOpNodeSetParams`.
    ///
    /// Note: intentionally does NOT gate on the deprecated
    /// `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1` attribute, which
    /// returns `0` on CUDA 12.8+ even though `BatchMemOp` is fully supported.
    pub fn supports_graph_batch_mem_op(&self) -> bool {
        self.context.driver.graph_add_batch_mem_op_node.is_some()
            && self
                .context
                .driver
                .graph_exec_batch_mem_op_node_set_params
                .is_some()
    }

    /// Whether the loaded driver exposes stream memory operations.
    pub fn supports_stream_mem_op(&self) -> bool {
        self.context.driver.stream_batch_mem_op.is_some()
            || self.context.driver.enqueue.stream_values()
    }

    /// Create a non-blocking CUDA stream on this context.
    pub fn create_stream(&self) -> Result<PeerStream, DriverError> {
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                (self.context.driver.stream_create)(&mut raw, CU_STREAM_NON_BLOCKING),
                "peer stream creation",
            )?;
        }
        Ok(PeerStream {
            raw,
            context: self.context.clone(),
        })
    }

    /// Create a CUDA event on this context.
    pub fn create_event(&self, timed: bool) -> Result<PeerEvent, DriverError> {
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        let flags = if timed {
            CU_EVENT_BLOCKING_SYNC
        } else {
            CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING
        };
        unsafe {
            self.context.driver.check(
                (self.context.driver.event_create)(&mut raw, flags),
                "peer event creation",
            )?;
        }
        Ok(PeerEvent {
            raw,
            context: self.context.clone(),
        })
    }

    /// Query currently free device memory in bytes (`cuMemGetInfo_v2`) on this
    /// context.
    pub fn free_memory_bytes(&self) -> Result<usize, DriverError> {
        let _current = self.context.enter()?;
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe {
            self.context.driver.check(
                (self.context.driver.memory_info)(&mut free, &mut total),
                "peer device memory info",
            )?;
        }
        Ok(free)
    }

    /// Enrich a non-zero allocation status with exact requested bytes, CUDA
    /// device ordinal, and (when `query_vram == true`) live `cuMemGetInfo_v2`
    /// free/total VRAM so upstream reclaim and error classification always see
    /// the exact allocation demand and remaining device headroom.
    fn check_alloc(
        &self,
        status: c_int,
        operation: &'static str,
        alloc_bytes: usize,
        query_vram: bool,
    ) -> Result<(), DriverError> {
        let Err(mut err) = self.context.driver.check(status, operation) else {
            return Ok(());
        };
        let vram = if query_vram {
            let (mut free, mut total) = (0usize, 0usize);
            let ok = unsafe { (self.context.driver.memory_info)(&mut free, &mut total) } == 0;
            ok.then_some((free, total))
        } else {
            None
        };
        err.description = format_alloc_refusal(alloc_bytes, self.ordinal(), vram, &err.description);
        Err(err)
    }

    /// Allocate `bytes` of device memory (`cuMemAlloc_v2`) on this context.
    pub fn alloc_device(&self, bytes: usize) -> Result<PeerDeviceBuffer, DriverError> {
        let _current = self.context.enter()?;
        let _changing = self.context.changing_memory();
        let alloc_bytes = bytes.max(1);
        let mut ptr = 0u64;
        let status = unsafe { (self.context.driver.allocate)(&mut ptr, alloc_bytes) };
        self.check_alloc(status, "peer device allocation", alloc_bytes, true)?;
        Ok(PeerDeviceBuffer {
            ptr,
            bytes,
            context: self.context.clone(),
        })
    }

    /// Allocate `bytes` of portable, device-mapped pinned host memory
    /// (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`), zero-initialized.
    pub fn alloc_portable_mapped(&self, bytes: usize) -> Result<PortableMapped, DriverError> {
        self.alloc_portable_mapped_flags(bytes, CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP)
    }

    /// Allocate write-combined portable device-mapped host memory (`WRITECOMBINED`)
    /// for GPU-to-host-to-GPU data staging without CPU cache-snoop overhead.
    pub fn alloc_portable_mapped_write_combined(
        &self,
        bytes: usize,
    ) -> Result<PortableMapped, DriverError> {
        self.alloc_portable_mapped_flags(bytes, CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP_WC)
    }

    /// Host NUMA node closest to this CUDA device, if reported by the driver
    /// (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`) or Linux PCI sysfs
    /// (`/sys/bus/pci/devices/<domain>:<bus>:<dev>.0/numa_node`).
    pub fn host_numa_node(&self) -> Option<u32> {
        let ord = self.context.ordinal();
        if let Ok(n) = self.context.driver.attribute(CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, ord) {
            if let Ok(node) = u32::try_from(n) {
                return Some(node);
            }
        }
        #[cfg(target_os = "linux")]
        {
            const PCI_BUS_ID: c_int = 33;
            const PCI_DEVICE_ID: c_int = 34;
            const PCI_DOMAIN_ID: c_int = 50;
            let domain = self.context.driver.attribute(PCI_DOMAIN_ID, ord).ok()?;
            let bus = self.context.driver.attribute(PCI_BUS_ID, ord).ok()?;
            let dev = self.context.driver.attribute(PCI_DEVICE_ID, ord).ok()?;
            let path = format!(
                "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.0/numa_node",
                domain as u32, bus as u32, dev as u32
            );
            let text = std::fs::read_to_string(path).ok()?;
            let parsed: i32 = text.trim().parse().ok()?;
            return u32::try_from(parsed).ok();
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    fn alloc_portable_mapped_flags(
        &self,
        bytes: usize,
        flags: c_uint,
    ) -> Result<PortableMapped, DriverError> {
        let _current = self.context.enter()?;
        let _changing = self.context.changing_memory();
        let alloc_bytes = bytes.max(1);
        if flags == CU_MEMHOSTALLOC_PORTABLE_DEVICEMAP {
            if let Some(mapping) =
                seismic_memory::SharedHostMapping::allocate(alloc_bytes, self.host_numa_node())
            {
                let ptr = mapping.as_ptr();
                let map_len = mapping.mapped_len();
                let reg_status = unsafe {
                    (self.context.driver.host_register)(
                        ptr.cast(),
                        map_len,
                        CU_MEMHOSTREGISTER_PORTABLE_DEVICEMAP,
                    )
                };
                let reg = self.check_alloc(
                    reg_status,
                    "portable mapped host register",
                    map_len,
                    false,
                );
                match reg {
                    Ok(()) => {
                        return Ok(PortableMapped {
                            host: ptr,
                            bytes: alloc_bytes,
                            peer_views: Mutex::new(Vec::new()),
                            backing: PortableMappedBacking::SharedRegistered(mapping),
                            context: self.context.clone(),
                        });
                    }
                    Err(err) if is_non_terminal_host_register_error(err.code) => {
                        drop(mapping);
                    }
                    Err(err) => {
                        drop(mapping);
                        return Err(err);
                    }
                }
            }
        }
        let mut host = std::ptr::null_mut();
        let status = unsafe { (self.context.driver.host_alloc)(&mut host, alloc_bytes, flags) };
        self.check_alloc(status, "portable mapped host allocation", alloc_bytes, false)?;
        unsafe {
            std::ptr::write_bytes(host.cast::<u8>(), 0, alloc_bytes);
        }
        Ok(PortableMapped {
            host: host.cast(),
            bytes: alloc_bytes,
            peer_views: Mutex::new(Vec::new()),
            backing: PortableMappedBacking::CudaHostAlloc,
            context: self.context.clone(),
        })
    }

    /// Load a PTX module on this context (`cuModuleLoadDataEx`).
    pub fn load_ptx(&self, ptx: &str) -> Result<PeerModule, DriverError> {
        let ptx_c = CString::new(ptx).map_err(|_| DriverError {
            operation: "load PTX module",
            code: 0,
            description: "PTX source contains interior NUL byte".into(),
        })?;
        let _current = self.context.enter()?;
        let _changing = self.context.changing_memory();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                (self.context.driver.module_load)(
                    &mut raw,
                    ptx_c.as_ptr().cast(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                "load PTX module",
            )?;
        }
        Ok(PeerModule {
            raw,
            context: self.context.clone(),
        })
    }

    /// Enqueue `cuMemcpyPeerAsync` on `stream`.
    pub fn memcpy_peer_async(
        &self,
        dst_ptr: u64,
        dst_ctx: &Self,
        src_ptr: u64,
        src_ctx: &Self,
        bytes: usize,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context.enqueue().memcpy_peer_async(
                dst_ptr,
                dst_ctx.context.raw(),
                src_ptr,
                src_ctx.context.raw(),
                bytes,
                stream.raw,
            )
        };
        self.context.driver.check(status, "asynchronous peer copy")
    }

    /// Enqueue `cuMemcpyDtoHAsync_v2` on `stream`.
    ///
    /// # Safety
    /// `dst_host` must point to at least `bytes` valid writable host bytes
    /// (typically pinned memory) that remain live until `stream` completes.
    pub unsafe fn memcpy_dtoh_async(
        &self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context
                .enqueue()
                .download_async(dst_host.cast(), src_dev, bytes, stream.raw)
        };
        self.context.driver.check(status, "asynchronous DtoH copy")
    }

    /// Enqueue `cuMemcpyHtoDAsync_v2` on `stream`.
    ///
    /// # Safety
    /// `src_host` must point to at least `bytes` valid readable host bytes
    /// (typically pinned memory) that remain live until `stream` completes.
    pub unsafe fn memcpy_htod_async(
        &self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context
                .enqueue()
                .upload_async(dst_dev, src_host.cast(), bytes, stream.raw)
        };
        self.context.driver.check(status, "asynchronous HtoD copy")
    }

    /// Enqueue `cuMemcpyDtoDAsync_v2` on `stream`.
    pub fn memcpy_dtod_async(
        &self,
        dst_dev: u64,
        src_dev: u64,
        bytes: usize,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context
                .enqueue()
                .memcpy_device_async(dst_dev, src_dev, bytes, stream.raw)
        };
        self.context.driver.check(status, "asynchronous DtoD copy")
    }

    /// Synchronous host-to-device upload.
    pub fn upload_sync(&self, dst_dev: u64, bytes: &[u8]) -> Result<(), DriverError> {
        crate::driver::upload(&self.context, dst_dev, bytes)
    }

    /// Synchronous device-to-host download.
    pub fn download_sync(&self, src_dev: u64, bytes: &mut [u8]) -> Result<(), DriverError> {
        crate::driver::download(&self.context, src_dev, bytes)
    }

    /// Enqueue a batch of 32-bit stream memory operations on `stream`.
    /// Uses `cuStreamBatchMemOp_v2` when available, otherwise falls back to
    /// sequential `cuStreamWaitValue32_v2` / `cuStreamWriteValue32_v2`.
    pub fn stream_batch_mem_op(
        &self,
        stream: impl Into<PeerStreamRef>,
        ops: &[(BatchOpKind, u64, u32)],
    ) -> Result<(), DriverError> {
        if ops.is_empty() {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        if let Some(batch_fn) = self.context.driver.stream_batch_mem_op {
            let mut raw_ops: Vec<StreamMemOp> = ops
                .iter()
                .map(|&(kind, addr, val)| kind.to_raw(addr, val))
                .collect();
            let count = c_uint::try_from(raw_ops.len()).map_err(|_| DriverError {
                operation: "stream batch mem op",
                code: 0,
                description: "batch mem op count exceeds u32".into(),
            })?;
            let status = unsafe { batch_fn(stream.raw, count, raw_ops.as_mut_ptr(), 0) };
            return self.context.driver.check(status, "stream batch mem op");
        }
        if !self.context.driver.enqueue.stream_values() {
            return Err(DriverError {
                operation: "stream mem op",
                code: 0,
                description: "CUDA driver lacks stream memory operations".into(),
            });
        }
        for &(kind, addr, val) in ops {
            let status = match kind {
                BatchOpKind::WaitGeq => unsafe {
                    self.context
                        .enqueue()
                        .wait_value_32(stream.raw, addr, val, 0)
                },
                BatchOpKind::WaitEq => unsafe {
                    self.context
                        .enqueue()
                        .wait_value_32(stream.raw, addr, val, 1)
                },
                BatchOpKind::Write => unsafe {
                    self.context
                        .enqueue()
                        .write_value_32(stream.raw, addr, val, 0)
                },
            };
            let Some(code) = status else {
                return Err(DriverError {
                    operation: "stream mem op",
                    code: 0,
                    description: "CUDA driver lacks stream memory operations".into(),
                });
            };
            self.context.driver.check(code, "stream mem op")?;
        }
        Ok(())
    }

    /// Record `event` on `stream`.
    pub fn event_record(
        &self,
        event: &PeerEvent,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe { self.context.enqueue().event_record(event.raw, stream.raw) };
        self.context.driver.check(status, "event record")
    }

    /// Make `stream` wait for `event` (may belong to a different device context).
    pub fn stream_wait_event(
        &self,
        stream: impl Into<PeerStreamRef>,
        event: &PeerEvent,
    ) -> Result<(), DriverError> {
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe { self.context.enqueue().stream_wait_event(stream.raw, event.raw) };
        self.context.driver.check(status, "stream wait event")
    }

    /// Block the host thread until `event` completes.
    pub fn event_synchronize(&self, event: &PeerEvent) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        let status = unsafe { (self.context.driver.event_synchronize)(event.raw) };
        self.context.driver.check(status, "event synchronize")
    }

    /// Elapsed seconds between two completed timed events.
    pub fn event_elapsed_seconds(
        &self,
        start: &PeerEvent,
        end: &PeerEvent,
    ) -> Result<f64, DriverError> {
        let _current = self.context.enter()?;
        let mut ms = 0.0f32;
        let status = unsafe { (self.context.driver.event_elapsed_time)(&mut ms, start.raw, end.raw) };
        self.context.driver.check(status, "event elapsed time")?;
        Ok(f64::from(ms) * 1e-3)
    }

    /// Block the host thread until all prior work on `stream` completes.
    pub fn stream_synchronize(&self, stream: impl Into<PeerStreamRef>) -> Result<(), DriverError> {
        let stream = stream.into();
        self.context.synchronize(stream.raw, "peer stream synchronize")
    }

    /// Launch a CUDA kernel directly on `stream`.
    ///
    /// # Safety
    /// `params` must match the ABI of `func` and all referenced device pointers
    /// must remain valid until `stream` completes.
    pub unsafe fn launch_kernel(
        &self,
        func: &PeerFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        stream: impl Into<PeerStreamRef>,
        params: &mut [*mut c_void],
    ) -> Result<(), DriverError> {
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context.enqueue().launch(
                false,
                func.raw,
                grid,
                block,
                shared_bytes,
                stream.raw,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.context.driver.check(status, "peer kernel launch")
    }
}

/// Non-owning handle to a CUDA `CUstream` (from [`PeerStream`] or a device's
/// native compute stream).
#[derive(Clone, Copy, Debug)]
pub struct PeerStreamRef {
    raw: Handle,
}

unsafe impl Send for PeerStreamRef {}
unsafe impl Sync for PeerStreamRef {}

impl PeerStreamRef {
    /// Wrap a raw `CUstream` handle without taking ownership.
    ///
    /// # Safety
    /// `raw` must be a valid `CUstream` handle belonging to the target CUDA
    /// context and remain alive for the duration of any enqueued work.
    pub unsafe fn from_raw(raw: *mut c_void) -> Self {
        Self { raw }
    }

    /// Raw `CUstream` handle.
    pub fn raw(self) -> *mut c_void {
        self.raw
    }
}

impl From<&PeerStream> for PeerStreamRef {
    fn from(stream: &PeerStream) -> Self {
        Self { raw: stream.raw }
    }
}

/// Non-blocking CUDA stream owned by a [`PeerContext`].
pub struct PeerStream {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for PeerStream {}
unsafe impl Sync for PeerStream {}

impl Drop for PeerStream {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.stream_destroy)(self.raw);
            }
        }
    }
}

/// CUDA event owned by a [`PeerContext`].
pub struct PeerEvent {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for PeerEvent {}
unsafe impl Sync for PeerEvent {}

impl Drop for PeerEvent {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.event_destroy)(self.raw);
            }
        }
    }
}

/// Owned device memory buffer (`cuMemAlloc_v2`).
pub struct PeerDeviceBuffer {
    ptr: u64,
    bytes: usize,
    context: Arc<Context>,
}

unsafe impl Send for PeerDeviceBuffer {}
unsafe impl Sync for PeerDeviceBuffer {}

impl PeerDeviceBuffer {
    /// Device virtual address.
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    /// Allocation size in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PeerDeviceBuffer {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let _changing = self.context.changing_memory();
            unsafe {
                (self.context.driver.free)(self.ptr);
            }
        }
    }
}

/// Portable, device-mapped pinned host memory (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`).
pub struct PortableMapped {
    host: *mut u8,
    bytes: usize,
    peer_views: Mutex<Vec<PeerMappedView>>,
    backing: PortableMappedBacking,
    context: Arc<Context>,
}

unsafe impl Send for PortableMapped {}
unsafe impl Sync for PortableMapped {}

impl PortableMapped {
    /// Host pointer to the start of the allocation.
    pub fn host_ptr(&self) -> *mut u8 {
        self.host
    }

    /// Allocation size in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether [`Self::device_pointer_for`] backs peer contexts with
    /// context-local `CU_MEMHOSTREGISTER_DEVICEMAP` aliases over shared
    /// physical host memory (required for safe multi-context `BatchMemOp` on
    /// CUDA drivers where cross-context stream memory ops corrupt primary
    /// context teardown).
    pub fn has_local_peer_mapping(&self) -> bool {
        matches!(self.backing, PortableMappedBacking::SharedRegistered(_))
    }

    /// Resolve the device pointer valid in `ctx` (`cuMemHostGetDevicePointer_v2`).
    ///
    /// When backed by [`PortableMappedBacking::SharedRegistered`] and `ctx` is
    /// not the owning context, lazily maps a distinct virtual alias of the
    /// same physical RAM pages and registers it locally on `ctx` with
    /// `CU_MEMHOSTREGISTER_DEVICEMAP` (without `PORTABLE`).
    pub fn device_pointer_for(&self, ctx: &PeerContext) -> Result<u64, DriverError> {
        if ctx.context.raw() != self.context.raw() {
            if let PortableMappedBacking::SharedRegistered(ref mapping) = self.backing {
                let target_raw = ctx.context.raw() as usize;
                let mut views = self
                    .peer_views
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(existing) = views.iter().find(|v| v.raw_ctx == target_raw) {
                    return Ok(existing.dev_ptr);
                }
                let view = mapping.map_alias().ok_or_else(|| DriverError {
                    operation: "peer shared host alias",
                    code: 0,
                    description: "failed to map shared host memory alias for peer CUDA context"
                        .into(),
                })?;
                let _current = ctx.context.enter()?;
                let _changing = ctx.context.changing_memory();
                let view_ptr = view.as_ptr();
                let view_len = view.mapped_len();
                unsafe {
                    ctx.context.driver.check(
                        (ctx.context.driver.host_register)(
                            view_ptr.cast(),
                            view_len,
                            CU_MEMHOSTREGISTER_DEVICEMAP,
                        ),
                        "peer local mapped host register",
                    )?;
                }
                let mut dev_ptr = 0u64;
                let dev_res = unsafe {
                    ctx.context.driver.check(
                        (ctx.context.driver.host_device_pointer)(&mut dev_ptr, view_ptr.cast(), 0),
                        "peer local mapped device pointer",
                    )
                };
                if let Err(err) = dev_res {
                    let mut view = Some(view);
                    let unmapped = teardown_mmap_registered(
                        || unsafe {
                            ctx.context
                                .driver
                                .check(
                                    (ctx.context.driver.host_unregister)(view_ptr.cast()),
                                    "peer host unregister rollback",
                                )
                                .is_ok()
                        },
                        || {
                            drop(view.take());
                        },
                    );
                    if !unmapped {
                        if let Some(retained) = view.take() {
                            retained.quarantine();
                        }
                    }
                    return Err(err);
                }
                views.push(PeerMappedView {
                    raw_ctx: target_raw,
                    dev_ptr,
                    view: Some(view),
                    context: ctx.context.clone(),
                });
                return Ok(dev_ptr);
            }
        }
        let _current = ctx.context.enter()?;
        let mut dev_ptr = 0u64;
        unsafe {
            ctx.context.driver.check(
                (ctx.context.driver.host_device_pointer)(&mut dev_ptr, self.host.cast(), 0),
                "portable mapped device pointer",
            )?;
        }
        Ok(dev_ptr)
    }
}

impl Drop for PortableMapped {
    fn drop(&mut self) {
        // Unregister all peer-local alias views before unregistering the
        // primary mapping.
        self.peer_views
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        match std::mem::replace(&mut self.backing, PortableMappedBacking::Quarantined) {
            PortableMappedBacking::CudaHostAlloc => {
                if let Ok(_current) = self.context.enter() {
                    let _changing = self.context.changing_memory();
                    unsafe {
                        (self.context.driver.free_host)(self.host.cast());
                    }
                }
            }
            PortableMappedBacking::SharedRegistered(mapping) => {
                let host = self.host;
                let driver = &self.context.driver;
                let context = &self.context;
                let mut mapping = Some(mapping);
                let unmapped = teardown_mmap_registered(
                    || {
                        let Ok(_current) = context.enter() else {
                            return false;
                        };
                        let _changing = context.changing_memory();
                        unsafe {
                            driver
                                .check((driver.host_unregister)(host.cast()), "host unregister")
                                .is_ok()
                        }
                    },
                    || {
                        drop(mapping.take());
                    },
                );
                if !unmapped {
                    if let Some(retained) = mapping.take() {
                        retained.quarantine();
                    }
                }
            }
            PortableMappedBacking::Quarantined => {}
        }
    }
}

/// Loaded CUDA PTX module on a [`PeerContext`].
pub struct PeerModule {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for PeerModule {}
unsafe impl Sync for PeerModule {}

impl PeerModule {
    /// Resolve a kernel function by name (`cuModuleGetFunction`).
    pub fn function(&self, name: &str) -> Result<PeerFunction, DriverError> {
        let cname = CString::new(name).map_err(|_| DriverError {
            operation: "module function",
            code: 0,
            description: "function name contains interior NUL".into(),
        })?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                (self.context.driver.module_function)(&mut raw, self.raw, cname.as_ptr()),
                "module function",
            )?;
        }
        Ok(PeerFunction { raw })
    }
}

impl Drop for PeerModule {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let _changing = self.context.changing_memory();
            unsafe {
                (self.context.driver.module_unload)(self.raw);
            }
        }
    }
}

/// Handle to a CUDA kernel function within a [`PeerModule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PeerFunction {
    raw: Handle,
}

impl PeerFunction {
    pub(crate) fn raw(self) -> Handle {
        self.raw
    }
}

unsafe impl Send for PeerFunction {}
unsafe impl Sync for PeerFunction {}

/// Opaque node handle inside a [`PeerGraph`].
#[derive(Clone, Copy)]
pub struct PeerGraphNode {
    raw: Handle,
}

unsafe impl Send for PeerGraphNode {}
unsafe impl Sync for PeerGraphNode {}

/// Explicit CUDA graph builder for linear chains of collective operations
/// (kernel nodes, batched stream memory-op nodes, event record/wait nodes).
pub struct PeerGraph {
    raw: Handle,
    tail: Option<Handle>,
    context: Arc<Context>,
}

unsafe impl Send for PeerGraph {}
unsafe impl Sync for PeerGraph {}

impl PeerGraph {
    /// Create an empty explicit CUDA graph on `ctx`.
    pub fn new(ctx: &PeerContext) -> Result<Self, DriverError> {
        let create = ctx.context.driver.graph_create.ok_or_else(|| DriverError {
            operation: "peer graph creation",
            code: 0,
            description: "CUDA driver lacks cuGraphCreate".into(),
        })?;
        let _current = ctx.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            ctx.context
                .driver
                .check(create(&mut raw, 0), "peer graph creation")?;
        }
        Ok(Self {
            raw,
            tail: None,
            context: ctx.context.clone(),
        })
    }

    fn deps(&self) -> (*const Handle, usize) {
        match &self.tail {
            Some(prev) => (prev as *const Handle, 1),
            None => (std::ptr::null(), 0),
        }
    }

    /// Append a kernel node after the current graph tail.
    ///
    /// # Safety
    /// `params` must match the ABI of `func`.
    pub unsafe fn add_kernel_node(
        &mut self,
        func: &PeerFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_kernel_node
            .ok_or_else(|| DriverError {
                operation: "peer graph kernel node",
                code: 0,
                description: "CUDA driver lacks cuGraphAddKernelNode_v2".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let node_params = KernelNodeParams {
            function: func.raw,
            grid,
            block,
            shared_bytes,
            parameters: params.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kernel: std::ptr::null_mut(),
            context: std::ptr::null_mut(),
        };
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, deps_ptr, deps_len, &node_params),
                "peer graph kernel node",
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    /// Append a batched stream memory-operation node (`cuGraphAddBatchMemOpNode`).
    pub fn add_batch_mem_op_node(
        &mut self,
        ops: &[(BatchOpKind, u64, u32)],
    ) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_batch_mem_op_node
            .ok_or_else(|| DriverError {
                operation: "peer graph batch mem op node",
                code: 0,
                description: "CUDA driver lacks cuGraphAddBatchMemOpNode".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let mut raw_ops: Vec<StreamMemOp> = ops
            .iter()
            .map(|&(kind, addr, val)| kind.to_raw(addr, val))
            .collect();
        let count = c_uint::try_from(raw_ops.len()).map_err(|_| DriverError {
            operation: "peer graph batch mem op node",
            code: 0,
            description: "batch mem op count exceeds u32".into(),
        })?;
        let node_params = BatchMemOpNodeParams {
            context: self.context.raw(),
            count,
            operations: raw_ops.as_mut_ptr(),
            flags: 0,
        };
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, deps_ptr, deps_len, &node_params),
                "peer graph batch mem op node",
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    fn add_memcpy_node(
        &mut self,
        operation: &'static str,
        params: &Memcpy3DParams,
    ) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_memcpy_node
            .ok_or_else(|| DriverError {
                operation,
                code: 0,
                description: "CUDA driver lacks cuGraphAddMemcpyNode".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(
                    &mut raw,
                    self.raw,
                    deps_ptr,
                    deps_len,
                    params,
                    self.context.raw(),
                ),
                operation,
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    /// Append a device-to-host memcpy node (`cuGraphAddMemcpyNode`).
    ///
    /// # Safety
    /// `dst_host` must point to at least `bytes` writable pinned host bytes
    /// and `src_dev` to at least `bytes` readable device bytes, outliving all
    /// replays of this graph.
    pub unsafe fn add_memcpy_dtoh_node(
        &mut self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
    ) -> Result<PeerGraphNode, DriverError> {
        let params = Memcpy3DParams::device_to_host(dst_host, src_dev, bytes);
        self.add_memcpy_node("peer graph memcpy DtoH node", &params)
    }

    /// Append a host-to-device memcpy node (`cuGraphAddMemcpyNode`).
    ///
    /// # Safety
    /// `dst_dev` must point to at least `bytes` writable device bytes and
    /// `src_host` to at least `bytes` readable pinned host bytes, outliving all
    /// replays of this graph.
    pub unsafe fn add_memcpy_htod_node(
        &mut self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
    ) -> Result<PeerGraphNode, DriverError> {
        let params = Memcpy3DParams::host_to_device(dst_dev, src_host, bytes);
        self.add_memcpy_node("peer graph memcpy HtoD node", &params)
    }

    /// Append an event-record node (`cuGraphAddEventRecordNode`).
    pub fn add_event_record_node(&mut self, event: &PeerEvent) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_event_record_node
            .ok_or_else(|| DriverError {
                operation: "peer graph event record node",
                code: 0,
                description: "CUDA driver lacks cuGraphAddEventRecordNode".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, deps_ptr, deps_len, event.raw),
                "peer graph event record node",
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    /// Append an event-wait node (`cuGraphAddEventWaitNode`).
    pub fn add_event_wait_node(&mut self, event: &PeerEvent) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_event_wait_node
            .ok_or_else(|| DriverError {
                operation: "peer graph event wait node",
                code: 0,
                description: "CUDA driver lacks cuGraphAddEventWaitNode".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, deps_ptr, deps_len, event.raw),
                "peer graph event wait node",
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    /// Instantiate this graph into an executable [`PeerGraphExec`].
    pub fn instantiate(&self) -> Result<PeerGraphExec, DriverError> {
        let instantiate = self
            .context
            .driver
            .graph_instantiate
            .ok_or_else(|| DriverError {
                operation: "peer graph instantiation",
                code: 0,
                description: "CUDA driver lacks cuGraphInstantiateWithFlags".into(),
            })?;
        let _current = self.context.enter()?;
        let _changing = self.context.changing_memory();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                instantiate(&mut raw, self.raw, 0),
                "peer graph instantiation",
            )?;
        }
        Ok(PeerGraphExec {
            raw,
            context: self.context.clone(),
        })
    }
}

impl Drop for PeerGraph {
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

/// Instantiated CUDA graph executable for collective replay.
pub struct PeerGraphExec {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for PeerGraphExec {}
unsafe impl Sync for PeerGraphExec {}

impl PeerGraphExec {
    /// Pre-upload graph resources onto `stream` (`cuGraphUpload`).
    pub fn upload(&self, stream: &PeerStream) -> Result<(), DriverError> {
        let Some(upload) = self.context.driver.graph_upload else {
            return Ok(());
        };
        let _current = self.context.enter()?;
        unsafe {
            self.context
                .driver
                .check(upload(self.raw, stream.raw), "peer graph upload")
        }
    }

    /// Update a batch mem-op node's parameters in place (`cuGraphExecBatchMemOpNodeSetParams`).
    pub fn set_batch_mem_op_node(
        &self,
        node: PeerGraphNode,
        ops: &[(BatchOpKind, u64, u32)],
    ) -> Result<(), DriverError> {
        let set = self
            .context
            .driver
            .graph_exec_batch_mem_op_node_set_params
            .ok_or_else(|| DriverError {
                operation: "peer graph batch mem op update",
                code: 0,
                description: "CUDA driver lacks cuGraphExecBatchMemOpNodeSetParams".into(),
            })?;
        let _current = self.context.enter()?;
        let mut raw_ops: Vec<StreamMemOp> = ops
            .iter()
            .map(|&(kind, addr, val)| kind.to_raw(addr, val))
            .collect();
        let count = c_uint::try_from(raw_ops.len()).map_err(|_| DriverError {
            operation: "peer graph batch mem op update",
            code: 0,
            description: "batch mem op count exceeds u32".into(),
        })?;
        let node_params = BatchMemOpNodeParams {
            context: self.context.raw(),
            count,
            operations: raw_ops.as_mut_ptr(),
            flags: 0,
        };
        unsafe {
            self.context.driver.check(
                set(self.raw, node.raw, &node_params),
                "peer graph batch mem op update",
            )
        }
    }

    /// Update a kernel node's parameters in place (`cuGraphExecKernelNodeSetParams_v2`).
    ///
    /// # Safety
    /// `params` must match the ABI of `func`.
    pub unsafe fn set_kernel_node(
        &self,
        node: PeerGraphNode,
        func: &PeerFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), DriverError> {
        let set = self
            .context
            .driver
            .graph_exec_kernel_node_set_params
            .ok_or_else(|| DriverError {
                operation: "peer graph kernel node update",
                code: 0,
                description: "CUDA driver lacks cuGraphExecKernelNodeSetParams_v2".into(),
            })?;
        let _current = self.context.enter()?;
        let node_params = KernelNodeParams {
            function: func.raw,
            grid,
            block,
            shared_bytes,
            parameters: params.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kernel: std::ptr::null_mut(),
            context: std::ptr::null_mut(),
        };
        unsafe {
            self.context.driver.check(
                set(self.raw, node.raw, &node_params),
                "peer graph kernel node update",
            )
        }
    }

    /// Launch this graph executable on `stream` (`cuGraphLaunch`).
    pub fn launch(&self, stream: &PeerStream) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        let Some(status) = (unsafe { self.context.enqueue().graph_launch(self.raw, stream.raw) })
        else {
            return Err(DriverError {
                operation: "peer graph launch",
                code: 0,
                description: "CUDA driver lacks cuGraphLaunch".into(),
            });
        };
        self.context.driver.check(status, "peer graph launch")
    }
}

impl Drop for PeerGraphExec {
    fn drop(&mut self) {
        if let (Some(destroy), Ok(_current)) =
            (self.context.driver.graph_exec_destroy, self.context.enter())
        {
            let _changing = self.context.changing_memory();
            unsafe {
                destroy(self.raw);
            }
        }
    }
}

fn format_alloc_refusal(
    alloc_bytes: usize,
    ord: u32,
    vram: Option<(usize, usize)>,
    desc: &str,
) -> String {
    match vram {
        Some((free, total)) => format!(
            "the driver refused an allocation of {alloc_bytes} bytes on cuda:{ord}: the device has {free} of its {total} bytes free ({desc})"
        ),
        None => format!(
            "the driver refused an allocation of {alloc_bytes} bytes on cuda:{ord} ({desc})"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{format_alloc_refusal, teardown_mmap_registered};

    #[test]
    fn format_alloc_refusal_includes_requested_ordinal_and_vram_info() {
        let with_vram = format_alloc_refusal(
            41_943_040,
            1,
            Some((12_582_912, 25_769_803_776)),
            "out of memory",
        );
        assert_eq!(
            with_vram,
            "the driver refused an allocation of 41943040 bytes on cuda:1: the device has 12582912 of its 25769803776 bytes free (out of memory)"
        );

        let host_only = format_alloc_refusal(41_943_040, 0, None, "out of memory");
        assert_eq!(
            host_only,
            "the driver refused an allocation of 41943040 bytes on cuda:0 (out of memory)"
        );
    }

    #[test]
    fn mmap_registered_teardown_quarantines_mapping_on_unregister_failure() {
        let mut unmapped = false;
        assert!(!teardown_mmap_registered(|| false, || {
            unmapped = true;
        }));
        assert!(
            !unmapped,
            "failed cuMemHostUnregister must retain/quarantine mmap instead of calling munmap"
        );

        assert!(teardown_mmap_registered(|| true, || {
            unmapped = true;
        }));
        assert!(
            unmapped,
            "successful cuMemHostUnregister must release the mmap via munmap"
        );
    }
}

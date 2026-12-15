//! Minimal dynamically loaded CUDA Driver ABI (`libcuda.so.1` / `nvcuda.dll`).
//!
//! Zero compile-time CUDA SDK dependency: builds cleanly on macOS and Linux
//! hosts without CUDA installed, and loads the live driver at runtime on CUDA
//! silicon.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, OnceLock};

use libloading::Library;

use crate::support::abi::{BoundTensorMap, GpuBuffer, L2PersistPolicy, RetainedAllocation};
use crate::support::ExecError;

pub type Handle = *mut c_void;
pub type CuResult = c_int;

pub const CUDA_SUCCESS: CuResult = 0;

// CUdevice_attribute
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;

// CUfunction_attribute
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;

// CUlimit
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 6;

// CUstreamAttrID & CUaccessProperty
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;

// CUstreamCaptureMode
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

// CU_MEMHOSTALLOC flags
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 2;

// CUstream flags
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;

// CUjit_option for cuModuleLoadDataEx error log
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

/// `CUaccessPolicyWindow` prefix inside the 64-byte `CUstreamAttrValue` union.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuAccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
}

/// 64-byte `CUstreamAttrValue` union matching CUDA Driver API 11.0+.
#[repr(C)]
#[derive(Clone, Copy)]
pub union CuStreamAttrValue {
    pub access_policy_window: CuAccessPolicyWindow,
    pub _pad: [u64; 8],
}

impl CuStreamAttrValue {
    pub fn access_policy(policy: &L2PersistPolicy) -> Self {
        let mut v = Self { _pad: [0; 8] };
        v.access_policy_window = CuAccessPolicyWindow {
            base_ptr: policy.base_ptr as *mut c_void,
            num_bytes: policy.num_bytes,
            hit_ratio: policy.hit_ratio,
            hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        };
        v
    }

    pub fn clear_access_policy() -> Self {
        let mut v = Self { _pad: [0; 8] };
        v.access_policy_window = CuAccessPolicyWindow {
            base_ptr: ptr::null_mut(),
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: CU_ACCESS_PROPERTY_NORMAL,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        };
        v
    }
}

/// Opaque 128-byte, 64-byte-aligned CUDA TMA tensor map descriptor (`CUtensorMap`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CUtensorMap {
    pub opaque: [u64; 16],
}

impl Default for CUtensorMap {
    fn default() -> Self {
        Self { opaque: [0; 16] }
    }
}

/// Element data type for `cuTensorMapEncodeTiled` (`CUtensorMapDataType` in `cuda.h`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CUtensorMapDataType {
    Uint8 = 0,
    Uint16 = 1,
    Uint32 = 2,
    Int32 = 3,
    Uint64 = 4,
    Int64 = 5,
    Float16 = 6,
    Float32 = 7,
    Float64 = 8,
    Bfloat16 = 9,
    Float32Ftz = 10,
    Tfloat32 = 11,
    Tfloat32Ftz = 12,
    U4x16Align8B = 13,
    U4x16Align16B = 14,
    U6x16Align16B = 15,
}

/// Interleave mode for `cuTensorMapEncodeTiled` (`CUtensorMapInterleave` in `cuda.h`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CUtensorMapInterleave {
    None = 0,
    B16 = 1,
    B32 = 2,
}

/// Shared memory swizzle mode for `cuTensorMapEncodeTiled` (`CUtensorMapSwizzle` in `cuda.h`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CUtensorMapSwizzle {
    None = 0,
    B32 = 1,
    B64 = 2,
    B128 = 3,
    B128Atom32B = 4,
    B128Atom32BFlip8 = 5,
    B128Atom64B = 6,
}

/// L2 cache promotion mode for `cuTensorMapEncodeTiled` (`CUtensorMapL2promotion` in `cuda.h`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CUtensorMapL2promotion {
    None = 0,
    L2_64B = 1,
    L2_128B = 2,
    L2_256B = 3,
}

/// Out-of-bounds fill mode for `cuTensorMapEncodeTiled` (`CUtensorMapFloatOOBfill` in `cuda.h`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CUtensorMapFloatOOBfill {
    None = 0,
    NanRequestZeroFma = 1,
}

pub type CuTensorMapEncodeTiledFn = unsafe extern "system" fn(
    tensor_map: *mut CUtensorMap,
    tensor_data_type: CUtensorMapDataType,
    tensor_rank: c_uint,
    global_address: *mut c_void,
    global_dim: *const u64,
    global_strides: *const u64,
    box_dim: *const u32,
    element_strides: *const u32,
    interleave: CUtensorMapInterleave,
    swizzle: CUtensorMapSwizzle,
    l2_promotion: CUtensorMapL2promotion,
    oob_fill: CUtensorMapFloatOOBfill,
) -> CuResult;

/// Dynamically resolved CUDA Driver API function table.
pub struct CudaDriver {
    _lib: Library,
    pub cu_init: unsafe extern "system" fn(c_uint) -> CuResult,
    pub cu_device_get_count: unsafe extern "system" fn(*mut c_int) -> CuResult,
    pub cu_device_get: unsafe extern "system" fn(*mut c_int, c_int) -> CuResult,
    pub cu_device_get_name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> CuResult,
    pub cu_device_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, c_int) -> CuResult,
    pub cu_device_primary_ctx_retain: unsafe extern "system" fn(*mut Handle, c_int) -> CuResult,
    pub cu_device_primary_ctx_release: unsafe extern "system" fn(c_int) -> CuResult,
    pub cu_ctx_set_current: unsafe extern "system" fn(Handle) -> CuResult,
    pub cu_ctx_set_limit: unsafe extern "system" fn(c_int, usize) -> CuResult,
    pub cu_stream_create: unsafe extern "system" fn(*mut Handle, c_uint) -> CuResult,
    pub cu_stream_destroy: unsafe extern "system" fn(Handle) -> CuResult,
    pub cu_stream_synchronize: unsafe extern "system" fn(Handle) -> CuResult,
    pub cu_stream_set_attribute:
        Option<unsafe extern "system" fn(Handle, c_int, *const CuStreamAttrValue) -> CuResult>,
    pub cu_event_create: unsafe extern "system" fn(*mut Handle, c_uint) -> CuResult,
    pub cu_event_destroy: unsafe extern "system" fn(Handle) -> CuResult,
    pub cu_event_record: unsafe extern "system" fn(Handle, Handle) -> CuResult,
    pub cu_event_synchronize: unsafe extern "system" fn(Handle) -> CuResult,
    pub cu_event_elapsed_time: unsafe extern "system" fn(*mut f32, Handle, Handle) -> CuResult,
    pub cu_mem_alloc: unsafe extern "system" fn(*mut u64, usize) -> CuResult,
    pub cu_mem_free: unsafe extern "system" fn(u64) -> CuResult,
    pub cu_memcpy_htod: unsafe extern "system" fn(u64, *const c_void, usize) -> CuResult,
    pub cu_memcpy_dtoh: unsafe extern "system" fn(*mut c_void, u64, usize) -> CuResult,
    pub cu_mem_host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub cu_mem_free_host: unsafe extern "system" fn(*mut c_void) -> CuResult,
    pub cu_mem_host_get_device_ptr:
        unsafe extern "system" fn(*mut u64, *mut c_void, c_uint) -> CuResult,
    pub cu_module_load_data_ex: unsafe extern "system" fn(
        *mut Handle,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CuResult,
    pub cu_module_unload: unsafe extern "system" fn(Handle) -> CuResult,
    pub cu_module_get_function:
        unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> CuResult,
    pub cu_func_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, Handle) -> CuResult,
    pub cu_func_set_attribute: unsafe extern "system" fn(Handle, c_int, c_int) -> CuResult,
    pub cu_launch_kernel: unsafe extern "system" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    pub cu_stream_begin_capture: Option<unsafe extern "system" fn(Handle, c_int) -> CuResult>,
    pub cu_stream_end_capture: Option<unsafe extern "system" fn(Handle, *mut Handle) -> CuResult>,
    pub cu_graph_instantiate_with_flags:
        Option<unsafe extern "system" fn(*mut Handle, Handle, u64) -> CuResult>,
    pub cu_graph_launch: Option<unsafe extern "system" fn(Handle, Handle) -> CuResult>,
    pub cu_graph_exec_destroy: Option<unsafe extern "system" fn(Handle) -> CuResult>,
    pub cu_graph_destroy: Option<unsafe extern "system" fn(Handle) -> CuResult>,
    pub cu_tensor_map_encode_tiled: Option<CuTensorMapEncodeTiledFn>,
    pub cu_get_error_string: unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

macro_rules! load_sym {
    ($lib:expr, $name:literal) => {{
        let sym = unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.map_err(|e| {
            ExecError::DriverUnavailable(format!("missing CUDA symbol `{}`: {e}", $name))
        })?;
        *sym
    }};
}

macro_rules! load_opt_sym {
    ($lib:expr, $name:literal) => {{
        unsafe { $lib.get(concat!($name, "\0").as_bytes()) }
            .ok()
            .map(|s| *s)
    }};
}

impl CudaDriver {
    /// Load and initialize `libcuda` once per process.
    pub fn global() -> Result<Arc<Self>, ExecError> {
        static DRIVER: OnceLock<Result<Arc<CudaDriver>, String>> = OnceLock::new();
        let res = DRIVER.get_or_init(|| Self::load().map(Arc::new).map_err(|e| e.to_string()));
        match res {
            Ok(d) => Ok(Arc::clone(d)),
            Err(msg) => Err(ExecError::DriverUnavailable(msg.clone())),
        }
    }

    fn load() -> Result<Self, ExecError> {
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &["nvcuda.dll"]
        } else if cfg!(target_os = "macos") {
            &["libcuda.dylib", "libcuda.so.1", "libcuda.so"]
        } else {
            &[
                "libcuda.so.1",
                "libcuda.so",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            ]
        };
        let mut errors = Vec::new();
        let mut loaded = None;
        for &path in candidates {
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => errors.push(format!("{path}: {e}")),
            }
        }
        let lib = loaded.ok_or_else(|| {
            ExecError::DriverUnavailable(format!(
                "failed to load CUDA driver library ({})",
                errors.join("; ")
            ))
        })?;

        let driver = Self {
            cu_init: load_sym!(lib, "cuInit"),
            cu_device_get_count: load_sym!(lib, "cuDeviceGetCount"),
            cu_device_get: load_sym!(lib, "cuDeviceGet"),
            cu_device_get_name: load_sym!(lib, "cuDeviceGetName"),
            cu_device_get_attribute: load_sym!(lib, "cuDeviceGetAttribute"),
            cu_device_primary_ctx_retain: load_sym!(lib, "cuDevicePrimaryCtxRetain"),
            cu_device_primary_ctx_release: load_sym!(lib, "cuDevicePrimaryCtxRelease_v2"),
            cu_ctx_set_current: load_sym!(lib, "cuCtxSetCurrent"),
            cu_ctx_set_limit: load_sym!(lib, "cuCtxSetLimit"),
            cu_stream_create: load_sym!(lib, "cuStreamCreate"),
            cu_stream_destroy: load_sym!(lib, "cuStreamDestroy_v2"),
            cu_stream_synchronize: load_sym!(lib, "cuStreamSynchronize"),
            cu_stream_set_attribute: load_opt_sym!(lib, "cuStreamSetAttribute"),
            cu_event_create: load_sym!(lib, "cuEventCreate"),
            cu_event_destroy: load_sym!(lib, "cuEventDestroy_v2"),
            cu_event_record: load_sym!(lib, "cuEventRecord"),
            cu_event_synchronize: load_sym!(lib, "cuEventSynchronize"),
            cu_event_elapsed_time: load_sym!(lib, "cuEventElapsedTime"),
            cu_mem_alloc: load_sym!(lib, "cuMemAlloc_v2"),
            cu_mem_free: load_sym!(lib, "cuMemFree_v2"),
            cu_memcpy_htod: load_sym!(lib, "cuMemcpyHtoD_v2"),
            cu_memcpy_dtoh: load_sym!(lib, "cuMemcpyDtoH_v2"),
            cu_mem_host_alloc: load_sym!(lib, "cuMemHostAlloc"),
            cu_mem_free_host: load_sym!(lib, "cuMemFreeHost"),
            cu_mem_host_get_device_ptr: load_sym!(lib, "cuMemHostGetDevicePointer_v2"),
            cu_module_load_data_ex: load_sym!(lib, "cuModuleLoadDataEx"),
            cu_module_unload: load_sym!(lib, "cuModuleUnload"),
            cu_module_get_function: load_sym!(lib, "cuModuleGetFunction"),
            cu_func_get_attribute: load_sym!(lib, "cuFuncGetAttribute"),
            cu_func_set_attribute: load_sym!(lib, "cuFuncSetAttribute"),
            cu_launch_kernel: load_sym!(lib, "cuLaunchKernel"),
            cu_stream_begin_capture: load_opt_sym!(lib, "cuStreamBeginCapture_v2"),
            cu_stream_end_capture: load_opt_sym!(lib, "cuStreamEndCapture"),
            cu_graph_instantiate_with_flags: load_opt_sym!(lib, "cuGraphInstantiateWithFlags"),
            cu_graph_launch: load_opt_sym!(lib, "cuGraphLaunch"),
            cu_graph_exec_destroy: load_opt_sym!(lib, "cuGraphExecDestroy"),
            cu_graph_destroy: load_opt_sym!(lib, "cuGraphDestroy"),
            cu_tensor_map_encode_tiled: load_opt_sym!(lib, "cuTensorMapEncodeTiled"),
            cu_get_error_string: load_sym!(lib, "cuGetErrorString"),
            _lib: lib,
        };
        let rc = unsafe { (driver.cu_init)(0) };
        driver.check(rc, "cuInit")?;
        Ok(driver)
    }

    pub fn check(&self, code: CuResult, op: &'static str) -> Result<(), ExecError> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut msg_ptr: *const c_char = ptr::null();
        let desc = unsafe {
            if (self.cu_get_error_string)(code, &mut msg_ptr) == CUDA_SUCCESS && !msg_ptr.is_null()
            {
                CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
            } else {
                format!("CUDA error code {code}")
            }
        };
        Err(ExecError::CudaDriver { op, code, desc })
    }
}

/// Queried metadata for one CUDA device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub max_persisting_l2_bytes: usize,
}

impl CudaDeviceInfo {
    /// Target `ptxas -arch=...` string (`sm_{major}{minor}a` on SM120+, otherwise `sm_{major}{minor}`).
    pub fn ptxas_arch(&self) -> String {
        if self.sm_major >= 12 {
            format!("sm_{}{}a", self.sm_major, self.sm_minor)
        } else {
            format!("sm_{}{}", self.sm_major, self.sm_minor)
        }
    }
}

/// Retained primary CUDA context for one device.
pub struct CudaContext {
    pub driver: Arc<CudaDriver>,
    pub device: c_int,
    pub(crate) handle: Handle,
    pub info: CudaDeviceInfo,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn retain(ordinal: i32) -> Result<Arc<Self>, ExecError> {
        let driver = CudaDriver::global()?;
        let mut count: c_int = 0;
        driver.check(
            unsafe { (driver.cu_device_get_count)(&mut count) },
            "cuDeviceGetCount",
        )?;
        if ordinal < 0 || ordinal >= count {
            return Err(ExecError::DriverUnavailable(format!(
                "CUDA device ordinal {ordinal} out of range (found {count} devices)"
            )));
        }
        let mut dev: c_int = 0;
        driver.check(
            unsafe { (driver.cu_device_get)(&mut dev, ordinal) },
            "cuDeviceGet",
        )?;
        let mut name_buf = [0u8; 256];
        driver.check(
            unsafe {
                (driver.cu_device_get_name)(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    name_buf.len() as c_int,
                    dev,
                )
            },
            "cuDeviceGetName",
        )?;
        let nul_pos = name_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_buf.len());
        let name = String::from_utf8_lossy(&name_buf[..nul_pos]).into_owned();

        let mut sm_major: c_int = 0;
        let mut sm_minor: c_int = 0;
        let mut max_l2_persist: c_int = 0;
        driver.check(
            unsafe {
                (driver.cu_device_get_attribute)(
                    &mut sm_major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                )
            },
            "cuDeviceGetAttribute(SM_MAJOR)",
        )?;
        driver.check(
            unsafe {
                (driver.cu_device_get_attribute)(
                    &mut sm_minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    dev,
                )
            },
            "cuDeviceGetAttribute(SM_MINOR)",
        )?;
        let _ = unsafe {
            (driver.cu_device_get_attribute)(
                &mut max_l2_persist,
                CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                dev,
            )
        };

        let mut handle: Handle = ptr::null_mut();
        driver.check(
            unsafe { (driver.cu_device_primary_ctx_retain)(&mut handle, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;
        let ctx = Arc::new(Self {
            driver,
            device: dev,
            handle,
            info: CudaDeviceInfo {
                ordinal,
                name,
                sm_major,
                sm_minor,
                max_persisting_l2_bytes: usize::try_from(max_l2_persist).unwrap_or(0),
            },
        });
        ctx.make_current()?;
        Ok(ctx)
    }

    pub fn make_current(&self) -> Result<(), ExecError> {
        self.driver.check(
            unsafe { (self.driver.cu_ctx_set_current)(self.handle) },
            "cuCtxSetCurrent",
        )
    }

    /// Load cubin or null-terminated PTX bytes via `cuModuleLoadDataEx`, returning
    /// the detailed JIT error log on failure.
    pub fn load_module_data(self: &Arc<Self>, image: &[u8]) -> Result<CudaModule, ExecError> {
        self.make_current()?;
        let mut log_buf = vec![0u8; 16 * 1024];
        let mut log_len = log_buf.len();
        let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut vals: [*mut c_void; 2] = [
            log_buf.as_mut_ptr().cast::<c_void>(),
            log_len as *mut c_void,
        ];
        let mut module: Handle = ptr::null_mut();
        let rc = unsafe {
            (self.driver.cu_module_load_data_ex)(
                &mut module,
                image.as_ptr().cast::<c_void>(),
                opts.len() as c_uint,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            log_len = (vals[1] as usize).min(log_buf.len());
            let nul = log_buf[..log_len]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(log_len);
            let jit_log = String::from_utf8_lossy(&log_buf[..nul]).into_owned();
            let base = self.driver.check(rc, "cuModuleLoadDataEx").unwrap_err();
            return Err(ExecError::Compile(format!("{base}; JIT log: {jit_log}")));
        }
        Ok(CudaModule {
            ctx: Arc::clone(self),
            handle: module,
        })
    }

    /// Encode a 2D tiled TMA descriptor (`CUtensorMap`) via `cuTensorMapEncodeTiled`
    /// targeting `buf` at `byte_offset`, retaining `buf`'s backing allocation.
    ///
    /// Enforces CUDA Driver API hard constraints before FFI:
    /// - `byte_offset` must be within `buf.logical_bytes()`.
    /// - `global_address` must be non-zero and 16-byte aligned.
    /// - `global_stride_bytes` must be a multiple of 16 bytes and `< 2^40`.
    /// - `box_dim[i]` must be in `1..=256`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tensor_map_2d(
        &self,
        data_type: CUtensorMapDataType,
        buf: &impl GpuBuffer,
        byte_offset: u64,
        global_dim: [u64; 2],
        global_stride_bytes: u64,
        box_dim: [u32; 2],
        swizzle: CUtensorMapSwizzle,
        l2_promotion: CUtensorMapL2promotion,
    ) -> Result<BoundTensorMap, ExecError> {
        let logical = buf.logical_bytes() as u64;
        if byte_offset > logical {
            return Err(ExecError::InvalidConfig(format!(
                "cuTensorMapEncodeTiled byte_offset {byte_offset} exceeds logical buffer length {logical}"
            )));
        }
        let global_address = buf.device_address().checked_add(byte_offset).ok_or_else(|| {
            ExecError::InvalidConfig("cuTensorMapEncodeTiled global_address overflow".into())
        })?;
        if global_address == 0 || global_address % 16 != 0 {
            return Err(ExecError::InvalidConfig(format!(
                "cuTensorMapEncodeTiled requires 16-byte aligned non-zero global_address, got 0x{global_address:x}"
            )));
        }
        if global_stride_bytes == 0 || global_stride_bytes % 16 != 0 || global_stride_bytes >= (1u64 << 40) {
            return Err(ExecError::InvalidConfig(format!(
                "cuTensorMapEncodeTiled requires 16B-aligned global_stride_bytes in (0, 2^40), got {global_stride_bytes}"
            )));
        }
        if global_dim[0] == 0 || global_dim[1] == 0 {
            return Err(ExecError::InvalidConfig(format!(
                "cuTensorMapEncodeTiled requires non-zero global_dim, got {global_dim:?}"
            )));
        }
        if !(1..=256).contains(&box_dim[0]) || !(1..=256).contains(&box_dim[1]) {
            return Err(ExecError::InvalidConfig(format!(
                "cuTensorMapEncodeTiled requires box_dim in 1..=256, got {box_dim:?}"
            )));
        }
        let encode = self.driver.cu_tensor_map_encode_tiled.ok_or_else(|| {
            ExecError::DriverUnavailable("cuTensorMapEncodeTiled unavailable in libcuda".into())
        })?;
        self.make_current()?;
        let mut desc = CUtensorMap::default();
        let strides = [global_stride_bytes];
        let elem_strides = [1u32, 1u32];
        let rc = unsafe {
            encode(
                &mut desc,
                data_type,
                2,
                global_address as *mut c_void,
                global_dim.as_ptr(),
                strides.as_ptr(),
                box_dim.as_ptr(),
                elem_strides.as_ptr(),
                CUtensorMapInterleave::None,
                swizzle,
                l2_promotion,
                CUtensorMapFloatOOBfill::None,
            )
        };
        self.driver.check(rc, "cuTensorMapEncodeTiled")?;
        Ok(BoundTensorMap::new(desc, buf.retain_allocation()))
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        let _ = unsafe { (self.driver.cu_device_primary_ctx_release)(self.device) };
    }
}

/// RAII wrapper for a loaded `CUmodule`.
pub struct CudaModule {
    ctx: Arc<CudaContext>,
    pub(crate) handle: Handle,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn load(ctx: &Arc<CudaContext>, image: &[u8]) -> Result<Self, ExecError> {
        ctx.load_module_data(image)
    }

    pub fn function(&self, name: &str) -> Result<Handle, ExecError> {
        let c_name = CString::new(name)
            .map_err(|_| ExecError::Abi(format!("kernel name `{name}` contains NUL byte")))?;
        let mut func: Handle = ptr::null_mut();
        self.ctx.driver.check(
            unsafe { (self.ctx.driver.cu_module_get_function)(&mut func, self.handle, c_name.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(func)
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver.cu_module_unload)(self.handle) };
        }
    }
}

/// RAII wrapper for a `CUstream`.
pub struct CudaStream {
    ctx: Arc<CudaContext>,
    pub(crate) handle: Handle,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, ExecError> {
        ctx.make_current()?;
        let mut handle: Handle = ptr::null_mut();
        ctx.driver.check(
            unsafe { (ctx.driver.cu_stream_create)(&mut handle, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            handle,
        })
    }

    pub fn synchronize(&self) -> Result<(), ExecError> {
        self.ctx.make_current()?;
        self.ctx.driver.check(
            unsafe { (self.ctx.driver.cu_stream_synchronize)(self.handle) },
            "cuStreamSynchronize",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver.cu_stream_destroy)(self.handle) };
        }
    }
}

/// RAII wrapper for a `CUevent` (for GPU-side `cuEventElapsedTime` timing).
pub struct CudaEvent {
    ctx: Arc<CudaContext>,
    pub(crate) handle: Handle,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, ExecError> {
        ctx.make_current()?;
        let mut handle: Handle = ptr::null_mut();
        ctx.driver.check(
            unsafe { (ctx.driver.cu_event_create)(&mut handle, 0) },
            "cuEventCreate",
        )?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            handle,
        })
    }

    pub fn record(&self, stream: &CudaStream) -> Result<(), ExecError> {
        self.ctx.make_current()?;
        self.ctx.driver.check(
            unsafe { (self.ctx.driver.cu_event_record)(self.handle, stream.handle) },
            "cuEventRecord",
        )
    }

    pub fn synchronize(&self) -> Result<(), ExecError> {
        self.ctx.make_current()?;
        self.ctx.driver.check(
            unsafe { (self.ctx.driver.cu_event_synchronize)(self.handle) },
            "cuEventSynchronize",
        )
    }

    /// GPU-side elapsed time in nanoseconds between `start` and `self` (`stop`).
    pub fn elapsed_ns_since(&self, start: &CudaEvent) -> Result<f64, ExecError> {
        self.ctx.make_current()?;
        let mut ms: f32 = 0.0;
        self.ctx.driver.check(
            unsafe { (self.ctx.driver.cu_event_elapsed_time)(&mut ms, start.handle, self.handle) },
            "cuEventElapsedTime",
        )?;
        Ok(f64::from(ms) * 1_000_000.0)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver.cu_event_destroy)(self.handle) };
        }
    }
}

struct DeviceBufferInner {
    ctx: Arc<CudaContext>,
    ptr: u64,
    logical_bytes: usize,
}

unsafe impl Send for DeviceBufferInner {}
unsafe impl Sync for DeviceBufferInner {}

impl Drop for DeviceBufferInner {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver.cu_mem_free)(self.ptr) };
        }
    }
}

/// Reference-counted RAII wrapper for a `CUdeviceptr` allocation.
///
/// The underlying device allocation is freed only after both this handle and
/// every in-flight launch or captured CUDA Graph retaining it have retired.
pub struct DeviceBuffer {
    inner: Arc<DeviceBufferInner>,
}

impl DeviceBuffer {
    pub fn alloc(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self, ExecError> {
        ctx.make_current()?;
        let alloc_bytes = bytes.max(4);
        let mut ptr: u64 = 0;
        ctx.driver.check(
            unsafe { (ctx.driver.cu_mem_alloc)(&mut ptr, alloc_bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(Self {
            inner: Arc::new(DeviceBufferInner {
                ctx: Arc::clone(ctx),
                ptr,
                logical_bytes: bytes,
            }),
        })
    }

    pub fn device_ptr(&self) -> u64 {
        self.inner.ptr
    }

    /// Logical byte length requested at allocation time (not the minimum driver padding).
    pub fn bytes(&self) -> usize {
        self.inner.logical_bytes
    }

    pub fn copy_from_host(&self, src: &[u8]) -> Result<(), ExecError> {
        if src.len() > self.inner.logical_bytes {
            return Err(ExecError::InvalidConfig(format!(
                "HtoD copy of {} bytes exceeds logical device buffer size {}",
                src.len(),
                self.inner.logical_bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.inner.ctx.make_current()?;
        self.inner.ctx.driver.check(
            unsafe {
                (self.inner.ctx.driver.cu_memcpy_htod)(
                    self.inner.ptr,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                )
            },
            "cuMemcpyHtoD_v2",
        )
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), ExecError> {
        if dst.len() > self.inner.logical_bytes {
            return Err(ExecError::InvalidConfig(format!(
                "DtoH copy of {} bytes exceeds logical device buffer size {}",
                dst.len(),
                self.inner.logical_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.inner.ctx.make_current()?;
        self.inner.ctx.driver.check(
            unsafe {
                (self.inner.ctx.driver.cu_memcpy_dtoh)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    self.inner.ptr,
                    dst.len(),
                )
            },
            "cuMemcpyDtoH_v2",
        )
    }
}

impl GpuBuffer for DeviceBuffer {
    fn device_address(&self) -> u64 {
        self.inner.ptr
    }

    fn logical_bytes(&self) -> usize {
        self.inner.logical_bytes
    }

    fn retain_allocation(&self) -> RetainedAllocation {
        Arc::clone(&self.inner) as RetainedAllocation
    }
}

struct HostMappedU64Inner {
    ctx: Arc<CudaContext>,
    host_ptr: *mut AtomicU64,
    dev_ptr: u64,
    len: usize,
}

unsafe impl Send for HostMappedU64Inner {}
unsafe impl Sync for HostMappedU64Inner {}

impl Drop for HostMappedU64Inner {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            let _ = self.ctx.make_current();
            let _ = unsafe { (self.ctx.driver.cu_mem_free_host)(self.host_ptr.cast::<c_void>()) };
        }
    }
}

/// Zero-copy pinned host-mapped `u64` array (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`)
/// for real host-device system-scope release/acquire protocol signaling.
pub struct HostMappedU64 {
    inner: Arc<HostMappedU64Inner>,
}

impl HostMappedU64 {
    pub fn alloc_zeroed(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, ExecError> {
        if len == 0 {
            return Err(ExecError::InvalidConfig(
                "HostMappedU64 length must be > 0".into(),
            ));
        }
        ctx.make_current()?;
        let bytes = len
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| ExecError::InvalidConfig("HostMappedU64 byte size overflow".into()))?;
        let mut raw_host: *mut c_void = ptr::null_mut();
        ctx.driver.check(
            unsafe {
                (ctx.driver.cu_mem_host_alloc)(
                    &mut raw_host,
                    bytes,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                )
            },
            "cuMemHostAlloc",
        )?;
        unsafe {
            ptr::write_bytes(raw_host.cast::<u8>(), 0, bytes);
        }
        let mut dev_ptr: u64 = 0;
        if let Err(e) = ctx.driver.check(
            unsafe { (ctx.driver.cu_mem_host_get_device_ptr)(&mut dev_ptr, raw_host, 0) },
            "cuMemHostGetDevicePointer_v2",
        ) {
            let _ = unsafe { (ctx.driver.cu_mem_free_host)(raw_host) };
            return Err(e);
        }
        Ok(Self {
            inner: Arc::new(HostMappedU64Inner {
                ctx: Arc::clone(ctx),
                host_ptr: raw_host.cast::<AtomicU64>(),
                dev_ptr,
                len,
            }),
        })
    }

    pub fn device_ptr(&self) -> u64 {
        self.inner.dev_ptr
    }

    pub fn as_atomics(&self) -> &[AtomicU64] {
        unsafe { std::slice::from_raw_parts(self.inner.host_ptr, self.inner.len) }
    }
}

impl GpuBuffer for HostMappedU64 {
    fn device_address(&self) -> u64 {
        self.inner.dev_ptr
    }

    fn logical_bytes(&self) -> usize {
        self.inner.len * std::mem::size_of::<u64>()
    }

    fn retain_allocation(&self) -> RetainedAllocation {
        Arc::clone(&self.inner) as RetainedAllocation
    }
}

/// RAII wrapper for an instantiated `CUgraphExec` ready for `~1.5 us` replay.
pub struct CudaGraphExec {
    ctx: Arc<CudaContext>,
    pub(crate) handle: Handle,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    /// Wrap a raw `CUgraphExec` handle created on `ctx`.
    ///
    /// # Safety
    /// `handle` must be a valid, uniquely owned `CUgraphExec` created on `ctx`
    /// (or null) that will be destroyed with `cuGraphExecDestroy` on drop.
    pub(crate) unsafe fn from_raw(ctx: &Arc<CudaContext>, handle: Handle) -> Self {
        Self {
            ctx: Arc::clone(ctx),
            handle,
        }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = self.ctx.make_current();
            if let Some(destroy) = self.ctx.driver.cu_graph_exec_destroy {
                let _ = unsafe { destroy(self.handle) };
            }
        }
    }
}

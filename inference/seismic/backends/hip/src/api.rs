use libloading::Library;

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::OnceLock;

pub(crate) type Handle = *mut c_void;
type Str = *const c_char;
type Strs = *const Str;

/// Linux x86-64 layout of the versioned hipGetDevicePropertiesR0600 argument.
/// Unused fields retain their space in the ROCm ABI. Keeping the projection here
/// lets Linux binaries build and run on hosts without ROCm headers.
#[repr(C)]
pub(crate) struct Properties {
    pub name: [c_char; 256],
    pub uuid: [u8; 16],
    luid_and_mask: [u8; 16],
    pub global_memory: usize,
    shared_mem_and_regs: [u8; 12],
    pub wave_size: i32,
    device_limits: [u8; 848],
    pub architecture: [c_char; 256],
    extended: [u8; 56],
}

const _: () = {
    assert!(std::mem::size_of::<Properties>() == 1472);
    assert!(std::mem::offset_of!(Properties, architecture) == 1160);
};

macro_rules! library {
    ($api:ident, $soname:literal, { $($field:ident: $symbol:ident($($arg:ty),*) -> $out:ty),+ $(,)? }) => {
        pub(crate) struct $api {
            $(pub $field: unsafe extern "C" fn($($arg),*) -> $out,)+
            _lib: Library,
        }
        impl $api {
            pub fn get() -> Result<&'static Self, String> {
                static INSTANCE: OnceLock<Result<$api, String>> = OnceLock::new();
                INSTANCE.get_or_init(|| unsafe {
                    let lib = Library::new($soname).map_err(|e| format!("{}: {e}", $soname))?;
                    Ok(Self {
                        $($field: *lib.get(stringify!($symbol).as_bytes()).map_err(|e| e.to_string())?,)+
                        _lib: lib,
                    })
                }).as_ref().map_err(Clone::clone)
            }
        }
    }
}

library!(Hip, "libamdhip64.so.7", {
    count: hipGetDeviceCount(*mut i32) -> i32,
    properties: hipGetDevicePropertiesR0600(*mut Properties, i32) -> i32,
    pci: hipDeviceGetPCIBusId(*mut c_char, c_int, c_int) -> i32,
    attribute: hipDeviceGetAttribute(*mut i32, i32, i32) -> i32,
    version: hipRuntimeGetVersion(*mut i32) -> i32,
    free_memory: hipMemGetInfo(*mut usize, *mut usize) -> i32,
    set_device: hipSetDevice(i32) -> i32,
    error: hipGetErrorString(i32) -> Str,
    create_stream: hipStreamCreateWithFlags(*mut Handle, c_uint) -> i32,
    destroy_stream: hipStreamDestroy(Handle) -> i32,
    sync: hipStreamSynchronize(Handle) -> i32,
    alloc: hipMalloc(*mut Handle, usize) -> i32,
    free: hipFree(Handle) -> i32,
    transfer: hipMemcpyAsync(Handle, *const c_void, usize, i32, Handle) -> i32,
    load: hipModuleLoadData(*mut Handle, *const c_void) -> i32,
    unload: hipModuleUnload(Handle) -> i32,
    function: hipModuleGetFunction(*mut Handle, Handle, Str) -> i32,
    launch: hipModuleLaunchKernel(Handle, u32,u32,u32, u32,u32,u32, u32, Handle, *mut Handle,*mut Handle) -> i32
});

library!(Rtc, "libhiprtc.so.7", {
    version: hiprtcVersion(*mut i32, *mut i32) -> i32,
    error: hiprtcGetErrorString(i32) -> Str,
    create: hiprtcCreateProgram(*mut Handle, Str, Str, i32, Strs, Strs) -> i32,
    destroy: hiprtcDestroyProgram(*mut Handle) -> i32,
    compile: hiprtcCompileProgram(Handle, i32, Strs) -> i32,
    log_size: hiprtcGetProgramLogSize(Handle, *mut usize) -> i32,
    log: hiprtcGetProgramLog(Handle, *mut c_char) -> i32,
    code_size: hiprtcGetCodeSize(Handle, *mut usize) -> i32,
    code: hiprtcGetCode(Handle, *mut c_char) -> i32
});

pub(crate) fn check(
    code: i32,
    op: &str,
    error: unsafe extern "C" fn(i32) -> Str,
) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    let message = unsafe { error(code) };
    if message.is_null() {
        Err(format!("{op}: error {code}"))
    } else {
        Err(format!(
            "{op}: {} ({code})",
            unsafe { CStr::from_ptr(message) }.to_string_lossy()
        ))
    }
}

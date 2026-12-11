use crate::api::{check, Handle, Rtc};
use std::{ffi::CString, ptr};

struct Program(&'static Rtc, Handle);

impl Drop for Program {
    fn drop(&mut self) {
        unsafe { (self.0.destroy)(&mut self.1) };
    }
}

/// Compile for the exact architecture (including target features) reported by HIP.
pub fn compile(name: &str, source: &str, architecture: &str) -> Result<Vec<u8>, String> {
    let rtc = Rtc::get()?;
    let cstr = |s: &str| CString::new(s).map_err(|e| e.to_string());
    let name = cstr(name)?;
    let source = cstr(source)?;
    let target = cstr(&format!("--gpu-architecture={architecture}"))?;
    let mut handle = ptr::null_mut();
    unsafe {
        check(
            (rtc.create)(
                &mut handle,
                source.as_ptr(),
                name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            ),
            "hiprtcCreateProgram",
            rtc.error,
        )?;
        let program = Program(rtc, handle);
        let status = (rtc.compile)(program.1, 1, &target.as_ptr());
        if let Err(message) = check(status, "hiprtcCompileProgram", rtc.error) {
            let mut size = 0;
            check(
                (rtc.log_size)(handle, &mut size),
                "hiprtcGetProgramLogSize",
                rtc.error,
            )?;
            let mut log = vec![0; size];
            if size > 0 {
                check(
                    (rtc.log)(handle, log.as_mut_ptr().cast()),
                    "hiprtcGetProgramLog",
                    rtc.error,
                )?;
            }
            return Err(format!(
                "{message} ({} for {architecture}): {}",
                name.to_string_lossy(),
                String::from_utf8_lossy(&log).trim_end_matches('\0')
            ));
        }
        let mut size = 0;
        check(
            (rtc.code_size)(handle, &mut size),
            "hiprtcGetCodeSize",
            rtc.error,
        )?;
        let mut code = vec![0; size];
        check(
            (rtc.code)(handle, code.as_mut_ptr().cast()),
            "hiprtcGetCode",
            rtc.error,
        )?;
        Ok(code)
    }
}

use crate::{Module, Queue};
use seismic_native_target::ArtifactKey;
pub use seismic_native_target::ArtifactStore;
use std::rc::Rc;

/// Compile or load a HIP program from the same artifact store as other native backends.
/// Each record carries the code object digest so a partial or corrupt entry is rebuilt.
pub fn compile_module(
    queue: &Rc<Queue>,
    name: &str,
    source: &str,
    store: Option<&dyn ArtifactStore>,
) -> Result<Module, String> {
    let device = queue.device();
    let rtc = Rtc::get()?;
    let (mut major, mut minor) = (0, 0);
    unsafe {
        check(
            (rtc.version)(&mut major, &mut minor),
            "hiprtcVersion",
            rtc.error,
        )?;
    }
    let key = ArtifactKey::of(&[
        b"hiprtc-code-v1",
        name.as_bytes(),
        source.as_bytes(),
        device.architecture.as_bytes(),
        &device.runtime.to_le_bytes(),
        &major.to_le_bytes(),
        &minor.to_le_bytes(),
    ]);
    const NAMESPACE: &str = "hiprtc";
    if let Some(record) = store.and_then(|s| s.get(NAMESPACE, &key)) {
        if let Some((digest, code)) = record.split_at_checked(64) {
            if code.starts_with(b"\x7fELF")
                && ArtifactKey::of(&[code]).as_str().as_bytes() == digest
            {
                // This is the complete artifact previously written after a successful module load.
                if let Ok(module) = unsafe { queue.load(code) } {
                    return Ok(module);
                }
            }
        }
    }
    let code = compile(name, source, &device.architecture)?;
    let module = unsafe { queue.load(&code)? };
    if let Some(store) = store {
        let mut record = ArtifactKey::of(&[&code]).as_str().as_bytes().to_vec();
        record.extend_from_slice(&code);
        store.put(NAMESPACE, &key, &record);
    }
    Ok(module)
}

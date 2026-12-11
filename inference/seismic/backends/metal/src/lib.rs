//! The Metal backend for the direct native route.
//!
//! Metal exists on macOS only; the crate is empty elsewhere.
#![cfg(target_os = "macos")]
#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

pub mod device;
pub mod device_info;
pub mod direct;
pub mod profile;
pub mod toolchain;
pub mod topology;

mod errata;
mod registry_entry;
mod timing;

#[cfg(test)]
mod test_support;

pub use device::{DeviceHandle, MetalBuffer, MetalDevice, WritableMetalBuffer};
pub use device_info::MetalDeviceInfo;
pub use direct::{
    host_seconds, DirectBatch, DirectLaunch, DirectPipeline, DirectSubmission, LaunchTimestamps,
    SharedEvent, DIRECT_BUFFER_SLOTS, DIRECT_WORD_BYTES_LIMIT,
};

/// The programs of one opened Metal device: the one way this backend forms
/// a program ([`seismic_native_target::Programs`]).
pub type MetalPrograms =
    std::sync::Arc<dyn seismic_native_target::Programs<toolchain::MetalToolchain>>;

/// Revision of this backend's implementation.
pub const BACKEND_REVISION: &str = "seismic-metal-v12";

/// Run `work`, which calls into Metal or Foundation, and release what
/// those calls autoreleased when it returns.
pub(crate) fn pooled<R>(work: impl FnOnce() -> R) -> R {
    objc2::rc::autoreleasepool(|_| work())
}

/// Metal requires `setThreadgroupMemoryLength:atIndex:` lengths to be
/// multiples of 16 bytes.
pub(crate) const THREADGROUP_MEMORY_ALIGNMENT: u64 = 16;

/// Round a threadgroup memory byte length up to Metal's required 16-byte
/// multiple (`0` stays `0`). Returns `None` on `u64` overflow.
pub(crate) fn checked_threadgroup_memory_bytes(bytes: u64) -> Option<u64> {
    bytes.checked_next_multiple_of(THREADGROUP_MEMORY_ALIGNMENT)
}

/// Bind dynamic threadgroup memory on `encoder` at `index`, rounding `bytes`
/// up to Metal's required 16-byte multiple. No-op when `bytes == 0`.
pub(crate) unsafe fn set_threadgroup_memory_length(
    encoder: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    bytes: u64,
    index: usize,
) {
    use objc2_metal::MTLComputeCommandEncoder;
    if bytes != 0 {
        let aligned = checked_threadgroup_memory_bytes(bytes)
            .expect("validated threadgroup memory length fits u64");
        let aligned = usize::try_from(aligned)
            .expect("validated threadgroup memory length fits usize");
        unsafe { encoder.setThreadgroupMemoryLength_atIndex(aligned, index) };
    }
}

#[cfg(test)]
mod threadgroup_memory_tests {
    use super::checked_threadgroup_memory_bytes;

    #[test]
    fn rounds_up_to_16_byte_multiple_and_detects_overflow() {
        assert_eq!(checked_threadgroup_memory_bytes(0), Some(0));
        assert_eq!(checked_threadgroup_memory_bytes(1), Some(16));
        assert_eq!(checked_threadgroup_memory_bytes(15), Some(16));
        assert_eq!(checked_threadgroup_memory_bytes(16), Some(16));
        assert_eq!(checked_threadgroup_memory_bytes(17), Some(32));
        assert_eq!(checked_threadgroup_memory_bytes(31), Some(32));
        assert_eq!(checked_threadgroup_memory_bytes(32), Some(32));
        let max_aligned = u64::MAX - (u64::MAX % 16);
        assert_eq!(checked_threadgroup_memory_bytes(max_aligned), Some(max_aligned));
        assert_eq!(checked_threadgroup_memory_bytes(max_aligned + 1), None);
        assert_eq!(checked_threadgroup_memory_bytes(u64::MAX), None);
    }
}

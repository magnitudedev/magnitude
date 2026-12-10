//! CUDA backend composition over one exact native context and stream.

use crate::{Cuda, CudaStores, Device};
use seismic_compiler::errors::{ExecutionError, TargetError};
use seismic_compiler::evaluation::AnalyticalEvaluationContext;

pub struct OpenedCuda {
    pub service: Device,
    pub device: std::sync::Arc<seismic_native_target::DeviceDescription<Cuda>>,
}

/// Device `ordinal`, what it holds that no caller names charged to its
/// `stores`' own entries.
pub fn open(ordinal: u32, stores: CudaStores) -> Result<OpenedCuda, TargetError> {
    // Verify admission (including the one-time CUDA graph probe) before
    // retaining the live primary context so the probe's temporary primary
    // context is released cleanly and leaves the live context's graph pool
    // pristine for graph-cost measurement.
    crate::profile::describe(ordinal)?.admission()?;
    let service = Device::open(ordinal, stores)?;
    let device = crate::profile::device_for_opened(ordinal).map_err(|error| {
        TargetError::DeviceUnavailable(ExecutionError::SubmissionFailed(error.to_string()).to_string())
    })?;
    Ok(OpenedCuda { service, device })
}

/// The device memory this process can use for its own work: the device's
/// total less what the driver reserves, what the operating system withholds
/// from a process, and this process's context. It does not depend on other
/// programs. The context is released afterwards, so a process that only
/// measures holds no device.
///
/// Under WDDM `cuMemGetInfo` free, read once the context exists and before
/// the process allocates, reports physical VRAM less driver reserve and this
/// process's context, without enforcing WDDM's per-process local video memory
/// budget (`IDXGIAdapter3::QueryVideoMemoryInfo`), so Windows topology and
/// live status further bound CUDA VRAM by WDDM's local budget. Elsewhere
/// (Linux) `cuMemGetInfo` is the whole device's free memory, which other
/// programs' allocations lower, so the figure is NVML's total less its reserve
/// less what this process's context holds, as NVML counts the process once its
/// context, its first, exists: never a fall in the device's free memory, which
/// other programs move while the context opens.
pub fn usable_memory_bytes(ordinal: u32, uuid: [u8; 16]) -> Result<u64, ExecutionError> {
    usable_memory_report(ordinal, uuid).map(|(bytes, _)| bytes)
}

/// [`usable_memory_bytes`], together with a diagnostic message when NVML could
/// not measure per-process context overhead on a non-Windows host.
///
/// Static `CudaUsableMemory` MUST reflect physical usable VRAM (independent of
/// competing processes' momentary allocations) so a startup VRAM dip never
/// permanently caps usable capacity (`#382`):
/// - Under Windows WDDM, `cuMemGetInfo().total_bytes` reports physical VRAM
///   while live per-process WDDM headroom is tracked dynamically via
///   `GrantSource::DxgiLocalBudget`.
/// - On Linux/non-Windows, NVML `total - reserved - context` is preferred; when
///   only `nvml.sample()` succeeds (e.g. Docker PID namespace hiding our PID
///   from NVML), `total - reserved` is used; when NVML is unavailable, physical
///   `cuMemGetInfo().total_bytes` is used — never momentary `free_bytes`.
pub(crate) fn usable_memory_report(
    ordinal: u32,
    uuid: [u8; 16],
) -> Result<(u64, Option<String>), ExecutionError> {
    #[cfg(target_os = "windows")]
    {
        let _ = uuid;
        let context = context(ordinal)?;
        let info = crate::executor::memory_info(&context)?;
        Ok((info.total_bytes.max(info.free_bytes), None))
    }
    #[cfg(not(target_os = "windows"))]
    {
        // The context's cost is measurable only while this process has no
        // context yet. When NVML is unavailable or cannot see our PID (e.g. a
        // container PID namespace), preserve physical usable VRAM rather than
        // freezing transient `cuMemGetInfo().free_bytes` into static capacity.
        let driver = crate::driver::Driver::load().map_err(ExecutionError::SubmissionFailed)?;
        let fresh = !driver
            .primary_context_active(ordinal as std::ffi::c_int)
            .map_err(|error| ExecutionError::SubmissionFailed(error.to_string()))?;
        let nvml = fresh.then(|| crate::nvml::NvmlDevice::open(uuid));
        let context = context(ordinal)?;
        let info = crate::executor::memory_info(&context)?;
        let free = info.free_bytes;
        let total = info.total_bytes;
        let mut fallback = None;
        let accounting = match nvml {
            None => None,
            Some(None) => {
                fallback = Some(
                    "NVML is unavailable for the device; using physical cuMemGetInfo total bytes"
                        .to_owned(),
                );
                None
            }
            Some(Some(nvml)) => match nvml.sample() {
                None => {
                    fallback = Some(
                        "NVML memory query failed; using physical cuMemGetInfo total bytes"
                            .to_owned(),
                    );
                    None
                }
                Some(sample) => match nvml.process_bytes(std::process::id()) {
                    Ok(context_bytes) => Some(DeviceAccounting {
                        total: sample.total,
                        reserved: sample.reserved,
                        context: context_bytes,
                    }),
                    Err(error) => {
                        fallback = Some(format!(
                            "{error}; using NVML physical usable capacity (total - reserved)"
                        ));
                        Some(DeviceAccounting {
                            total: sample.total,
                            reserved: sample.reserved,
                            context: 0,
                        })
                    }
                },
            },
        };
        drop(context);
        if let Some(reason) = &fallback {
            tracing::warn!(ordinal, reason = %reason, "CUDA usable memory query fell back to physical capacity");
        }
        let nvml_usable = accounting.map(|accounting| usable_capacity(free, total, Some(accounting)));
        let usable = seismic_topology::resolve(
            &[("NVML", &|| nvml_usable)],
            "cuMemGetInfo",
            || usable_capacity(free, total, None),
        )
        .0;
        Ok((usable, fallback))
    }
}

/// Ordinal `ordinal`'s primary context, retained: what a measurement of the
/// context's cost opens, allocating nothing.
fn context(ordinal: u32) -> Result<std::sync::Arc<crate::driver::Context>, ExecutionError> {
    let driver = crate::driver::Driver::load().map_err(ExecutionError::SubmissionFailed)?;
    let ordinal = std::ffi::c_int::try_from(ordinal)
        .map_err(|_| ExecutionError::SubmissionFailed("CUDA device ordinal exceeds driver ABI".into()))?;
    crate::driver::Context::retain(driver, ordinal).map_err(|error| ExecutionError::SubmissionFailed(error.to_string()))
}

/// A device's memory accounting across opening this process's context, in
/// one device-wide basis (NVML).
#[cfg_attr(target_os = "windows", allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceAccounting {
    total: u64,
    reserved: u64,
    /// What this process's context holds, as NVML counts the process.
    context: u64,
}

/// Usable capacity from the opened context's memory info and, when available,
/// the device's NVML accounting: `total - reserved - context`. When NVML
/// accounting is unavailable, uses physical `total_bytes` (never momentary
/// `free_with_context`, which external processes lower at startup and would
/// permanently cap capacity under `#382`). Never returns less than
/// `free_with_context`.
#[cfg_attr(target_os = "windows", allow(dead_code))]
fn usable_capacity(
    free_with_context: u64,
    total_bytes: u64,
    accounting: Option<DeviceAccounting>,
) -> u64 {
    let Some(accounting) = accounting else {
        return total_bytes.max(free_with_context);
    };
    accounting
        .total
        .saturating_sub(accounting.reserved)
        .saturating_sub(accounting.context)
        .max(free_with_context)
}

/// The analytical evaluation context of `service`, its probe kernels formed
/// through `programs`, the device's.
pub fn open_analytical(
    service: &Device,
    device: std::sync::Arc<seismic_native_target::DeviceDescription<Cuda>>,
    programs: &crate::CudaPtxPrograms,
) -> Result<AnalyticalEvaluationContext<Cuda>, TargetError> {
    crate::profile::profile_for_opened(service, device, programs)
}

#[cfg(test)]
mod tests {
    use super::{usable_capacity, DeviceAccounting};

    const MIB: u64 = 1 << 20;

    fn a10g() -> DeviceAccounting {
        DeviceAccounting { total: 23_028 * MIB, reserved: 439 * MIB, context: 262 * MIB }
    }

    /// What the device's free memory reads with the context open, while
    /// other programs hold `others`.
    fn free(others: u64) -> u64 {
        (23_028 - 439 - 262) * MIB - others
    }

    #[test]
    fn capacity_is_total_less_reserve_less_context() {
        assert_eq!(usable_capacity(free(0), 23_028 * MIB, Some(a10g())), (23_028 - 439 - 262) * MIB);
    }

    /// Other programs' memory, held before the context opens or taken and
    /// freed while it does, changes neither the context's count nor the
    /// capacity: the count is the process's own.
    #[test]
    fn other_programs_do_not_change_capacity() {
        assert_eq!(
            usable_capacity(free(5 << 30), 23_028 * MIB, Some(a10g())),
            usable_capacity(free(0), 23_028 * MIB, Some(a10g()))
        );
    }

    /// Issue #382 (Docker PID namespace): when NVML `sample()` succeeds but
    /// per-process lookup fails (`context = 0`), static capacity stays at
    /// physical `total - reserved`, unaffected by external startup contention.
    #[test]
    fn pid_namespace_fallback_keeps_physical_total_minus_reserved() {
        let pid_ns = DeviceAccounting { context: 0, ..a10g() };
        assert_eq!(
            usable_capacity(free(10 << 30), 23_028 * MIB, Some(pid_ns)),
            (23_028 - 439) * MIB
        );
    }

    /// Issue #382: without NVML accounting, physical `total_bytes` stands
    /// rather than freezing transient `free_bytes` lowered by other programs.
    #[test]
    fn without_accounting_physical_total_stands_despite_external_usage() {
        assert_eq!(usable_capacity(4_000 * MIB, 12_288 * MIB, None), 12_288 * MIB);
    }

    /// A misreported count never leaves less than the process can take now.
    #[test]
    fn capacity_is_never_below_free_memory() {
        let overcounted = DeviceAccounting { context: 4 << 30, ..a10g() };
        assert_eq!(usable_capacity(free(0), 23_028 * MIB, Some(overcounted)), free(0));
    }
}

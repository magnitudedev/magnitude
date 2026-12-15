//! CUDA backend composition over one exact native context and stream.

use crate::{CudaDeviceInfo, CudaStores, Device};
use seismic_native_target::errors::{ExecutionError, TargetError};

pub struct OpenedCuda {
    pub service: Device,
    pub info: CudaDeviceInfo,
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
    let info = crate::profile::device_for_opened(ordinal).map_err(|error| {
        TargetError::DeviceUnavailable(
            ExecutionError::SubmissionFailed(error.to_string()).to_string(),
        )
    })?;
    Ok(OpenedCuda { service, info })
}

/// Physical capacity is independent of transient competition (#382).
/// Only an uncontaminated first context and matching process accounting
/// establish the capacity after this process's context. Otherwise keep
/// the physical ceiling distinct. Every path still requires live grants.
pub(crate) fn memory_capacity(
    ordinal: u32,
    uuid: [u8; 16],
    warn: impl FnMut(String),
) -> Result<seismic_topology::CudaCapacity, ExecutionError> {
    let driver = crate::driver::Driver::load().map_err(ExecutionError::SubmissionFailed)?;
    let ordinal = std::ffi::c_int::try_from(ordinal)
        .map_err(|_| ExecutionError::SubmissionFailed("CUDA device ordinal exceeds driver ABI".into()))?;
    #[cfg(not(target_os = "windows"))]
    let accounting = {
        use crate::nvml::{NvmlDevice, ProcessMemoryError};
        let active = driver.primary_context_active(ordinal).map_err(crate::executor::submission_error)?;
        NvmlDevice::open(uuid).ok_or(ProcessMemoryError::Unavailable).map(|nvml| {
            let prior = PriorHoldings::observe(active, || nvml.process_bytes(std::process::id()));
            (nvml, prior)
        })
    };
    let context = crate::driver::Context::retain(driver, ordinal).map_err(crate::executor::submission_error)?;
    let info = crate::executor::memory_info(&context)?;
    #[cfg(target_os = "windows")]
    {
        let _ = (uuid, warn);
        Ok(seismic_topology::CudaCapacity::DriverTotal(info.total_bytes))
    }
    #[cfg(not(target_os = "windows"))]
    {
        let mut warn = warn;
        let read = accounting.and_then(|(nvml, prior)| {
            nvml.sample().map(|sample| (nvml, prior, sample))
        });
        match read {
            Err(error) => {
                warn(format!("{error}, reporting the CUDA driver total"));
                Ok(seismic_topology::CudaCapacity::DriverTotal(info.total_bytes))
            }
            Ok((nvml, prior, sample)) => Ok(reconcile_capacity(
                info.total_bytes,
                sample,
                prior,
                || nvml.process_bytes(std::process::id()),
                warn,
            )),
        }
    }
}

#[cfg(any(test, not(target_os = "windows")))]
enum PriorHoldings {
    Unlisted,
    Existing,
    Unavailable(crate::nvml::ProcessMemoryError),
}

#[cfg(any(test, not(target_os = "windows")))]
impl PriorHoldings {
    // An inactive CUDA primary context alone cannot rule out an existing
    // graphics allocation or a colliding host PID in a container.
    fn observe(active: bool, query: impl FnOnce() -> Result<u64, crate::nvml::ProcessMemoryError>) -> Self {
        if active {
            return Self::Existing;
        }
        match query() {
            Err(crate::nvml::ProcessMemoryError::Unlisted { .. }) => Self::Unlisted,
            Ok(_) => Self::Existing,
            Err(error) => Self::Unavailable(error),
        }
    }
}

#[cfg(any(test, not(target_os = "windows")))]
fn reconcile_capacity(
    total: u64,
    sample: crate::nvml::MemorySample,
    prior: PriorHoldings,
    current: impl FnOnce() -> Result<u64, crate::nvml::ProcessMemoryError>,
    mut warn: impl FnMut(String),
) -> seismic_topology::CudaCapacity {
    use seismic_topology::CudaCapacity;
    let Some(physical) = sample.total.checked_sub(sample.reserved)
        .filter(|&bytes| bytes >= sample.free && bytes <= total) else {
        warn("inconsistent NVML capacity, reporting the CUDA driver total".into());
        return CudaCapacity::DriverTotal(total);
    };
    let charge = match prior {
        PriorHoldings::Unlisted => current(),
        PriorHoldings::Existing => return CudaCapacity::NvmlPhysical(physical),
        PriorHoldings::Unavailable(error) => Err(error),
    };
    match charge {
        // NVML can publish a process before its memory use catches up.
        // Never wait on accounting or cache a zero charge as measured.
        Ok(0) => warn("NVML has not attributed context memory, reporting the physical ceiling".into()),
        Ok(bytes) => {
            if let Some(usable) = physical.checked_sub(bytes).filter(|&n| n >= sample.free) {
                return CudaCapacity::ContextAdjusted(usable);
            }
            warn("NVML process holdings exceed device use, reporting the physical ceiling".into());
        }
        Err(error) => warn(format!("{error}, reporting the physical ceiling")),
    }
    CudaCapacity::NvmlPhysical(physical)
}

#[cfg(test)]
mod tests {
    use super::{PriorHoldings, reconcile_capacity};
    use crate::nvml::{MemorySample, ProcessMemoryError};
    use seismic_topology::CudaCapacity;

    const MIB: u64 = 1 << 20;

    #[test]
    fn capacity_is_total_less_reserve_less_context() {
        let total = 23_028 * MIB;
        let physical = total - 439 * MIB;
        for free in [physical - 262 * MIB, physical - 12_000 * MIB] {
            let sample = MemorySample { total, reserved: 439 * MIB, free };
            assert_eq!(
                reconcile_capacity(total, sample, PriorHoldings::Unlisted, || Ok(262 * MIB), |_| panic!()),
                CudaCapacity::ContextAdjusted(physical - 262 * MIB),
            );
            assert_eq!(
                reconcile_capacity(total, sample, PriorHoldings::Existing, || panic!(), |_| panic!()),
                CudaCapacity::NvmlPhysical(physical),
            );
            let mut warnings = Vec::new();
            assert_eq!(
                reconcile_capacity(total, sample, PriorHoldings::Unlisted,
                    || Err(ProcessMemoryError::Unlisted { pid: 1 }),
                    |warning| warnings.push(warning)),
                CudaCapacity::NvmlPhysical(physical),
            );
            assert_eq!(warnings.len(), 1);
        }
    }

    #[test]
    fn capacity_requires_an_isolated_and_accounted_first_context() {
        let sample = MemorySample { total: 2048, reserved: 16, free: 2000 };
        let prior = || PriorHoldings::observe(false, || Err(ProcessMemoryError::Unlisted { pid: 1 }));
        for before in [
            PriorHoldings::observe(true, || panic!()),
            PriorHoldings::observe(false, || Ok(32)),
            PriorHoldings::observe(false, || Err(ProcessMemoryError::Query(1))),
        ] {
            assert_eq!(reconcile_capacity(2048, sample, before, || panic!(), |_| {}),
                CudaCapacity::NvmlPhysical(2032));
        }
        assert_eq!(reconcile_capacity(2048, sample, prior(), || Ok(0), |_| {}),
            CudaCapacity::NvmlPhysical(2032));
        assert_eq!(reconcile_capacity(2048, sample, prior(), || Ok(32), |_| panic!()),
            CudaCapacity::ContextAdjusted(2000));
    }

    #[test]
    fn capacity_never_turns_contradictory_readings_into_a_context_charge() {
        let sample = MemorySample { total: 2048, reserved: 16, free: 2000 };
        assert_eq!(reconcile_capacity(2048, sample, PriorHoldings::Unlisted, || Ok(512), |_| {}),
            CudaCapacity::NvmlPhysical(2032));
        assert_eq!(reconcile_capacity(2048, MemorySample { reserved: 2049, ..sample },
            PriorHoldings::Unlisted, || panic!(), |_| {}), CudaCapacity::DriverTotal(2048));
    }
}

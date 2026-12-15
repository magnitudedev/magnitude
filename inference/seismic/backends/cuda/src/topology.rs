//! The CUDA backend's description of its devices in the topology's terms
//! (`seismic_topology::CudaReport`): the memory it allocates, as kinds.

use seismic_lang::registry::BackendName;
use seismic_topology::{
    CudaCapacity, CudaMemory, CudaPeerReport, CudaReport, Diagnostic, DiagnosticSource, HostNode, HostReads,
    KindMemory, KindReport, PciLocation, Reach,
};

/// Device memory (`cuMemAlloc`).
pub const DEVICE_KIND: u32 = 0;
/// Pinned host memory (`cuMemHostAlloc`).
pub const PINNED_KIND: u32 = 1;

/// The kinds CUDA allocates: device memory, which the host cannot map, and
/// pinned host memory.
pub fn kinds() -> Vec<KindReport> {
    let kind = |id, name: &str, reach, memory| KindReport { id, name: name.into(), reach, memory };
    vec![
        kind(DEVICE_KIND, "device memory", Reach::Device, KindMemory::DeviceMemory),
        kind(PINNED_KIND, "pinned host memory", Reach::Mapped { reads: HostReads::Cached }, KindMemory::HostRam),
    ]
}

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Every CUDA device's report, paired with its PCI bus location; what cannot
/// be read, as `diagnostics`.
pub fn describe(diagnostics: &mut Vec<Diagnostic>) -> Vec<(CudaReport, Option<PciLocation>)> {
    let diagnostic = |message: String| Diagnostic {
        source: DiagnosticSource::Backend(BackendName::Cuda),
        message,
    };
    tracing::debug!("querying CUDA device count");
    let count = match crate::device_count() {
        Ok(0) => {
            tracing::debug!("no CUDA devices reported");
            diagnostics.push(Diagnostic::no_device(BackendName::Cuda));
            return Vec::new();
        }
        Ok(count) => {
            tracing::debug!(count, "enumerating CUDA devices");
            count
        }
        Err(error) => {
            tracing::debug!(%error, "CUDA device count query failed");
            diagnostics.push(diagnostic(error.to_string()));
            return Vec::new();
        }
    };
    let mut described = Vec::new();
    for ordinal in 0..count {
        tracing::debug!(ordinal, "describing CUDA device");
        match crate::describe(ordinal) {
            Ok(descriptor) => {
                tracing::debug!(
                    ordinal,
                    name = %descriptor.name,
                    compute_capability = %descriptor.compute_capability,
                    driver_api = %descriptor.driver_api,
                    integrated = descriptor.integrated,
                    numa_node = descriptor.numa_node,
                    "described CUDA device"
                );
                described.push(descriptor);
            }
            Err(error) => {
                tracing::debug!(ordinal, %error, "failed to describe CUDA device");
                diagnostics.push(diagnostic(format!("device ordinal {ordinal}: {error}")));
            }
        }
    }
    let driver = crate::driver::Driver::load().ok();
    let mut reports = Vec::new();
    for descriptor in &described {
        let (ordinal, uuid) = (descriptor.ordinal, descriptor.uuid);
        let [domain, bus, device] = descriptor.pci;
        let admission = descriptor.admission().map_err(|error| error.to_string());
        match &admission {
            Ok(()) => {
                tracing::debug!(
                    ordinal,
                    name = %descriptor.name,
                    compute_capability = %descriptor.compute_capability,
                    driver_api = %descriptor.driver_api,
                    "CUDA device admitted"
                );
            }
            Err(reason) => {
                tracing::warn!(
                    ordinal,
                    name = %descriptor.name,
                    compute_capability = %descriptor.compute_capability,
                    driver_api = %descriptor.driver_api,
                    reason = %reason,
                    "CUDA device rejected during admission"
                );
            }
        }
        let memory = cuda_memory(
            descriptor.memory_is_host(),
            &admission,
            uuid,
            || crate::open::memory_capacity(ordinal, uuid, |message| {
                diagnostics.push(diagnostic(format!("device ordinal {ordinal}: {message}")));
            }).map_err(|error| error.to_string()),
        );
        let peers = driver
            .as_deref()
            .map(|driver| probe_peers(driver, descriptor, &described, |message| diagnostics.push(diagnostic(message))))
            .unwrap_or_default();
        reports.push((
            CudaReport {
                uuid,
                luid: descriptor.luid,
                name: descriptor.name.clone(),
                compute_capability: (
                    descriptor.compute_capability.major as u16,
                    descriptor.compute_capability.minor as u16,
                ),
                driver: format!("cuda driver {}", descriptor.driver_api),
                admission,
                total: descriptor.total_memory_bytes,
                max_allocation: crate::max_allocation_bytes(descriptor.total_memory_bytes),
                allocation_granularity: descriptor.allocation_granularity,
                integrated: descriptor.integrated,
                graph_replay_policy: descriptor.graph_replay_policy(),
                l2: (descriptor.l2_cache_bytes > 0).then_some(descriptor.l2_cache_bytes),
                host_node: HostNode::Any,
                memory,
                kinds: kinds(),
                properties: Some(seismic_lang::device::DeviceProperties::Cuda(
                    descriptor.properties,
                )),
                peers,
            },
            Some(PciLocation { domain, bus, device }),
        ));
    }
    tracing::debug!(device_count = reports.len(), "described CUDA topology");
    reports
}

/// Probe pairwise P2P capabilities from `source` to every other discovered
/// CUDA device using `cuDeviceCanAccessPeer` and `cuDeviceGetP2PAttribute`.
fn probe_peers(
    driver: &crate::driver::Driver,
    source: &crate::DeviceDescriptor,
    all: &[crate::DeviceDescriptor],
    mut on_warning: impl FnMut(String),
) -> Vec<CudaPeerReport> {
    // CUdevice_P2PAttribute values from cuda.h.
    const P2P_PERFORMANCE_RANK: std::ffi::c_int = 1;
    const P2P_NATIVE_ATOMIC_SUPPORTED: std::ffi::c_int = 3;
    const P2P_CUDA_ARRAY_ACCESS_SUPPORTED: std::ffi::c_int = 4;

    let Ok(src_ord) = std::ffi::c_int::try_from(source.ordinal) else {
        return Vec::new();
    };
    let mut peers = Vec::with_capacity(all.len().saturating_sub(1));
    for target in all {
        if target.ordinal == source.ordinal {
            continue;
        }
        let Ok(dst_ord) = std::ffi::c_int::try_from(target.ordinal) else {
            continue;
        };
        let can_access_peer = match driver.can_access_peer(src_ord, dst_ord) {
            Ok(can) => can,
            Err(error) => {
                on_warning(format!(
                    "peer query {}->{}: {error}",
                    source.ordinal, target.ordinal
                ));
                false
            }
        };
        let (native_atomic_supported, performance_rank, cuda_array_access_supported) =
            if can_access_peer {
                let atomic = driver
                    .p2p_attribute(P2P_NATIVE_ATOMIC_SUPPORTED, src_ord, dst_ord)
                    .ok()
                    .flatten()
                    .is_some_and(|v| v != 0);
                let rank = driver
                    .p2p_attribute(P2P_PERFORMANCE_RANK, src_ord, dst_ord)
                    .ok()
                    .flatten();
                let array = driver
                    .p2p_attribute(P2P_CUDA_ARRAY_ACCESS_SUPPORTED, src_ord, dst_ord)
                    .ok()
                    .flatten()
                    .is_some_and(|v| v != 0);
                (atomic, rank, array)
            } else {
                (false, None, false)
            };
        peers.push(CudaPeerReport {
            peer_uuid: target.uuid,
            can_access_peer,
            native_atomic_supported,
            performance_rank,
            cuda_array_access_supported,
        });
    }
    peers
}

/// How a CUDA device's memory is reported: host memory directly, or its own
/// device memory, querying usable bytes through a CUDA context only when the
/// device passes backend admission.
fn cuda_memory(
    memory_is_host: bool,
    admission: &Result<(), String>,
    uuid: [u8; 16],
    read: impl FnOnce() -> Result<CudaCapacity, String>,
) -> CudaMemory {
    if memory_is_host {
        return CudaMemory::Host;
    }
    let capacity = admission.clone().and_then(|()| first_context_capacity(uuid, read));
    CudaMemory::Own { capacity }
}

/// Reuse only an actual isolated first-context observation. Physical
/// ceilings remain useful live, but a transient query failure must never
/// freeze a missing context charge for the rest of the process.
fn first_context_capacity(
    uuid: [u8; 16],
    read: impl FnOnce() -> Result<CudaCapacity, String>,
) -> Result<CudaCapacity, String> {
    static USABLE: OnceLock<Mutex<HashMap<[u8; 16], u64>>> = OnceLock::new();
    let mut usable = USABLE
        .get_or_init(Mutex::default)
        .lock()
        .expect("the usable-memory registry lock is never poisoned");
    if let Some(&bytes) = usable.get(&uuid) {
        return Ok(CudaCapacity::ContextAdjusted(bytes));
    }
    let capacity = read()?;
    if let CudaCapacity::ContextAdjusted(bytes) = capacity {
        usable.insert(uuid, bytes);
    }
    Ok(capacity)
}

#[cfg(test)]
mod tests {
    use super::{cuda_memory, first_context_capacity, CudaCapacity, CudaMemory};

    #[test]
    fn unadmitted_device_skips_usable_memory_read() {
        let reason = "not admitted".to_owned();
        let memory = cuda_memory(false, &Err(reason.clone()), [0x5a; 16], || panic!());
        assert!(matches!(memory, CudaMemory::Own { capacity: Err(err) } if err == reason));
        assert!(matches!(cuda_memory(true, &Ok(()), [0x5b; 16], || panic!()), CudaMemory::Host));
    }

    #[test]
    fn usable_memory_is_kept_for_the_process_and_a_failure_is_not() {
        let uuid = [0xa5; 16];
        assert_eq!(first_context_capacity(uuid, || Err("busy".into())), Err("busy".into()));
        for capacity in [CudaCapacity::DriverTotal(8 << 30), CudaCapacity::NvmlPhysical(7 << 30),
                         CudaCapacity::ContextAdjusted(6 << 30)] {
            let memory = cuda_memory(false, &Ok(()), uuid, || Ok(capacity));
            assert!(matches!(memory, CudaMemory::Own { capacity: Ok(observed) } if observed == capacity));
        }
        assert_eq!(first_context_capacity(uuid, || panic!()), Ok(CudaCapacity::ContextAdjusted(6 << 30)));
    }

    /// The recorded fixtures' CUDA kinds are the ones this backend declares.
    #[test]
    fn the_fixtures_kinds_are_the_backends() {
        let rtx3090 = seismic_topology::fixtures::rtx3090_cuda(seismic_topology::fixtures::rtx3090_uuid());
        assert_eq!(super::kinds(), rtx3090.kinds);
        let gb10 = seismic_topology::fixtures::gb10().cuda.remove(0);
        assert_eq!(super::kinds(), gb10.kinds);
    }
}

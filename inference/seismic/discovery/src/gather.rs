//! Discovery: what the backend crates and the OS report of the
//! machine, read into the reports `seismic_topology::build` turns into a
//! topology revision.

use crate::host;
use seismic_native_target::ArtifactStore;
use seismic_topology::{
    Availability, CpuReport, HostNode, Processors, Reported, Reports, SystemIdentity, VolumeReport,
};
use std::fmt;
use std::path::PathBuf;

/// Why no topology could be discovered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscoveryError {
    /// The host's page, which its allocations round to, could not be read.
    HostPage(String),
    /// A served path's volume could not be identified or sized.
    Volume { path: PathBuf, message: String },
}

impl fmt::Display for DiscoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostPage(message) => write!(f, "the host's page could not be read: {message}"),
            Self::Volume { path, message } => {
                write!(
                    f,
                    "the volume of {} could not be read: {message}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for DiscoveryError {}

/// What discovery reads, with the native handles status sampling reads
/// again.
pub(crate) struct Gathered {
    pub(crate) reports: Reports,
    pub(crate) natives: Natives,
}

/// Unopened native handles a sample reads.
#[derive(Default)]
pub(crate) struct Natives {
    #[cfg(target_os = "macos")]
    pub(crate) metal: Vec<seismic_metal::DeviceHandle>,
    /// Each Vulkan device's handle, by UUID.
    #[cfg(not(target_os = "macos"))]
    pub(crate) vulkan: Vec<([u8; 16], seismic_vulkan::DeviceHandle)>,
}

/// Read the backend crates and the OS. Only cheap native queries run, except
/// what the backends themselves need to establish availability, grants and
/// capability: a Metal device's capability probes (compiles), whose answers
/// are read from `store` and run only where it lacks them, and a discrete
/// CUDA device's usable memory, which needs its context (once per process).
pub(crate) fn gather(paths: &[PathBuf], store: &dyn ArtifactStore) -> Result<Gathered, DiscoveryError> {
    gather_with(paths, store, false)
}

/// Re-gather topology for [`crate::Inventory::refresh`], creating a fresh
/// Vulkan instance so a live GPU driver upgrade or TDR cannot leave
/// discovery reusing a poisoned cached `VkInstance`.
pub(crate) fn refresh(paths: &[PathBuf], store: &dyn ArtifactStore) -> Result<Gathered, DiscoveryError> {
    gather_with(paths, store, true)
}

fn gather_with(
    paths: &[PathBuf],
    store: &dyn ArtifactStore,
    fresh_vulkan: bool,
) -> Result<Gathered, DiscoveryError> {
    tracing::debug!(served_paths = paths.len(), "starting host discovery");
    let HostReports {
        host,
        cpu_model,
        os_build,
        processors,
        system,
        cpu,
    } = host_reports(&host::LiveSys);
    let page = seismic_memory::host_page().map_err(|error| DiscoveryError::HostPage(error.to_string()))?;
    let mut diagnostics = host::diagnostics(&host::LiveSys);
    tracing::debug!(
        os_build = %os_build,
        cpu_model = %cpu_model,
        host_ram_bytes = host.value,
        page_bytes = page,
        "finished host discovery"
    );

    #[cfg(target_os = "macos")]
    let (metal, natives) = {
        tracing::debug!("starting Metal device discovery");
        let (metal, handles): (Vec<_>, Vec<_>) =
            seismic_metal::topology::describe(&mut diagnostics, store)
                .into_iter()
                .unzip();
        tracing::debug!(device_count = metal.len(), "finished Metal device discovery");
        (metal, Natives { metal: handles })
    };
    #[cfg(not(target_os = "macos"))]
    let mut natives = Natives::default();
    #[cfg(not(target_os = "macos"))]
    let metal = Vec::new();

    tracing::debug!("starting CUDA device discovery");
    let cuda: Vec<_> = seismic_cuda::topology::describe(&mut diagnostics)
        .into_iter()
        .map(|(mut report, pci)| {
            report.host_node = pci.map_or(HostNode::Any, |location| {
                host::device_node(&host::LiveSys, location)
            });
            report
        })
        .collect();
    tracing::debug!(device_count = cuda.len(), "finished CUDA device discovery");

    #[cfg(not(target_os = "macos"))]
    let vulkan = {
        tracing::debug!(fresh_vulkan, "starting Vulkan device discovery");
        let described = if fresh_vulkan {
            seismic_vulkan::topology::describe_fresh(&mut diagnostics)
        } else {
            seismic_vulkan::topology::describe(&mut diagnostics)
        };
        natives.vulkan = described
            .iter()
            .map(|(report, handle, _)| (report.uuid, handle.clone()))
            .collect();
        let reports: Vec<_> = described
            .into_iter()
            .map(|(mut report, _, pci)| {
                if let Some(location) = pci {
                    report.host_node = host::device_node(&host::LiveSys, location);
                    report.memory.drm = host::device_drm_memory(&host::LiveSys, location);
                }
                report
            })
            .collect();
        tracing::debug!(device_count = reports.len(), "finished Vulkan device discovery");
        reports
    };
    // Vulkan is not built on macOS (MoltenVK is not supported).
    #[cfg(target_os = "macos")]
    let vulkan = {
        diagnostics.push(seismic_topology::Diagnostic {
            source: seismic_topology::DiagnosticSource::Backend(
                seismic_topology::BackendName::Vulkan,
            ),
            message: "this build has no Vulkan runtime".into(),
        });
        Vec::new()
    };

    #[cfg(windows)]
    let adapters = {
        tracing::debug!("starting Windows DXGI adapter discovery");
        let adapters = match crate::adapters::adapters() {
            Ok(adapters) => adapters,
            Err(message) => {
                diagnostics.push(seismic_topology::Diagnostic {
                    source: seismic_topology::DiagnosticSource::Adapters,
                    message,
                });
                Vec::new()
            }
        };
        tracing::debug!(
            adapter_count = adapters.len(),
            "finished Windows DXGI adapter discovery"
        );
        adapters
    };
    #[cfg(not(windows))]
    let adapters = Vec::new();

    let volumes: Vec<_> = paths
        .iter()
        .map(|path| {
            let failed = |error: std::io::Error| DiscoveryError::Volume {
                path: path.clone(),
                message: error.to_string(),
            };
            Ok(VolumeReport {
                path: path.clone(),
                id: crate::volume::identify(path).map_err(failed)?,
                size: crate::volume::size(path).map_err(failed)?,
            })
        })
        .collect::<Result<_, DiscoveryError>>()?;
    tracing::debug!(
        volume_count = volumes.len(),
        diagnostic_count = diagnostics.len(),
        "finished machine discovery"
    );

    let mut reports = Reports {
        host,
        cpu_model,
        os_build,
        page,
        processors,
        system,
        cpu,
        metal,
        cuda,
        vulkan,
        adapters,
        volumes,
        diagnostics,
    };
    #[cfg(not(target_os = "macos"))]
    apply_vulkan_floor_probes(&mut reports, store);

    Ok(Gathered { reports, natives })
}

/// Disqualify any discovered Vulkan device whose stored floor-gating probe
/// (`logical_subgroup_ops`, `compute_numerics`) failed or returned unanswerable
/// at the current probe revision, marking its `floor` as `Err(reason)` so
/// topology building marks the executor `Availability::Unavailable { reason }`,
/// hardware reporting surfaces the diagnostic, and automatic device selection
/// falls back cleanly to a healthy peer GPU or host CPU (#717, #749, #757).
#[cfg(not(target_os = "macos"))]
pub(crate) fn apply_vulkan_floor_probes(reports: &mut Reports, store: &dyn ArtifactStore) {
    let host_identity = reports.host_identity();
    for report in &mut reports.vulkan {
        if report.floor.is_err() {
            continue;
        }
        let identity = report.executor_identity(&host_identity);
        let subgroup_lanes = match report.properties {
            Some(seismic_lang::device::DeviceProperties::Vulkan(props)) => {
                Some(props.subgroup_width.get())
            }
            _ => None,
        };
        if let Some(reason) = seismic_vulkan::stored_floor_probe_failure(
            store,
            &identity,
            &report.name,
            &report.driver,
            subgroup_lanes,
        ) {
            tracing::warn!(
                name = %report.name,
                reason = %reason,
                "disqualifying Vulkan device during discovery due to stored floor probe failure"
            );
            report.floor = Err(reason);
        }
    }
}

/// What discovery reads of the host itself, from the OS's readings.
pub(crate) struct HostReports {
    pub(crate) host: Reported<u64>,
    pub(crate) cpu_model: String,
    pub(crate) os_build: String,
    pub(crate) processors: Processors,
    pub(crate) system: SystemIdentity,
    pub(crate) cpu: CpuReport,
}

/// The host's reports from `sys`: host RAM's capacity, the CPU brand string,
/// the OS build (the CPU's and Metal's driver, which compiled programs are
/// kept by), the host's processors and firmware identity, the CPU's identity
/// (which measurements are kept by) and its last-level caches, each from its
/// sources in order or its documented value.
pub(crate) fn host_reports(sys: &impl host::Sys) -> HostReports {
    let cache = host::last_level_cache(sys);
    let processors = host::processors(sys);
    struct HostCores(u64);
    impl seismic_lang::device::cpu::Queries for HostCores {
        fn worker_cores(&self) -> Option<u64> {
            Some(self.0)
        }

        fn bf16_tiles(&self) -> Option<bool> {
            Some(seismic_lang::cpu::host_bf16_tiles())
        }
    }
    let cpu_properties = seismic_lang::device::cpu::describe(
        &HostCores(
            processors
                .cores()
                .map_or(1, |cores| u64::try_from(cores.get()).unwrap_or(1)),
        ),
        &Default::default(),
    )
    .ok()
    .map(seismic_lang::device::DeviceProperties::Cpu);
    HostReports {
        host: host::capacity(sys),
        cpu_model: host::cpu_model(sys),
        os_build: host::os_build(sys),
        processors,
        system: SystemIdentity::from_firmware(host::firmware(sys)),
        cpu: CpuReport {
            name: format!("Host CPU ({})", std::env::consts::ARCH),
            identity: host::cpu_identity(sys, cache),
            cache,
            availability: cpu_availability(seismic_native_cpu::Tier::detected()),
            max_allocation: seismic_cpu::MAX_ALLOCATION_BYTES,
            kind: seismic_cpu::topology::kind(),
            properties: cpu_properties,
        },
    }
}

/// Discovery must enforce the same minimum instruction set as native
/// specialization. Otherwise assessment promises a CPU that cannot form even
/// the first import kernel (for example QEMU's default virtual CPU).
pub(crate) fn cpu_availability(tier: Option<seismic_native_cpu::Tier>) -> Availability {
    match tier {
        Some(_) => Availability::Available,
        None => Availability::Unavailable {
            reason: format!(
                "CPU execution requires {} ({}) or higher; \
                 expose these CPU features to the virtual machine",
                seismic_native_cpu::Tier::all()[0].name(),
                seismic_native_cpu::Tier::all()[0].features(),
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::cpu_availability;
    use seismic_topology::Availability;

    #[test]
    fn cpu_discovery_enforces_the_native_instruction_set_floor() {
        let Availability::Unavailable { reason } = cpu_availability(None) else {
            panic!("a CPU with no native instruction-set tier was admitted");
        };
        assert!(reason.contains(seismic_native_cpu::Tier::all()[0].features()));
        for tier in seismic_native_cpu::Tier::all() {
            assert_eq!(cpu_availability(Some(*tier)), Availability::Available);
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn vulkan_discovery_disqualifies_gpu_with_stored_floor_probe_failure_and_keeps_healthy_peer() {
        use seismic_lang::device::{ProbeResult, Probes};
        use seismic_native_target::{ArtifactStore, MemoryStore, PROBES};
        use seismic_topology::{Availability, ExecutorSelector, Revision};

        let mut reports = seismic_topology::fixtures::ryzen_igpu_and_rtx4070();
        let store = MemoryStore::default();
        let host_id = reports.host_identity();
        let bad_uuid = reports.vulkan[0].uuid;
        let good_uuid = reports.vulkan[1].uuid;

        let mut failed = seismic_vulkan::Probed::default();
        failed
            .record(
                "compute_numerics",
                ProbeResult::Unanswerable(
                    "gemv bfly row 0: got -1.1972498e4, expected -3.6859227e1 (32 mismatches)".into(),
                ),
            )
            .unwrap();
        let bad_identity = reports.vulkan[0].executor_identity(&host_id);
        let key = seismic_native_target::probe_artifact_key::<seismic_vulkan::Probed>(
            &postcard::to_allocvec(&bad_identity).unwrap(),
            seismic_vulkan::probe::REVISION,
        );
        store.put(PROBES, &key, &postcard::to_allocvec(&failed).unwrap());

        super::apply_vulkan_floor_probes(&mut reports, &store);
        let topology = seismic_topology::build(Revision::next(), &reports);

        let bad_exec = topology
            .resolve(ExecutorSelector::Vulkan { uuid: bad_uuid })
            .expect("bad GPU present in topology");
        match bad_exec.availability() {
            Availability::Unavailable { reason } => {
                assert!(reason.contains("compute_numerics"), "{reason}");
                assert!(reason.contains("gemv bfly row 0"), "{reason}");
            }
            Availability::Available => panic!("floor-failed Vulkan GPU must be Unavailable"),
        }

        let good_exec = topology
            .resolve(ExecutorSelector::Vulkan { uuid: good_uuid })
            .expect("healthy peer GPU present in topology");
        assert_eq!(
            good_exec.availability(),
            &Availability::Available,
            "healthy peer Vulkan GPU must remain Available"
        );
    }
}

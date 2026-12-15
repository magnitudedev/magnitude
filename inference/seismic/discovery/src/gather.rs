//! Discovery: what the backend crates and the OS report of the
//! machine, read into the reports `seismic_topology::build` turns into a
//! topology revision.

use crate::host;
use seismic_native_target::ArtifactStore;
use seismic_topology::{
    CpuReport, HostNode, Processors, Reported, Reports, SystemIdentity, VolumeReport,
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
    let _ = store;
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
        tracing::debug!("starting Vulkan device discovery");
        let described = seismic_vulkan::topology::describe(&mut diagnostics);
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

    Ok(Gathered {
        reports: Reports {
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
        },
        natives,
    })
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
pub(crate) fn host_reports(sys: &host::LiveSys) -> HostReports {
    let cache = host::last_level_cache(sys);
    // Inventory describes the pool available to the process, even when
    // the caller is temporarily confined to the serving executor's CPUs.
    let processors = crate::unplaced_processors();
    let cpu = seismic_cpu::topology::report(host::cpu_identity(sys), cache, &processors);
    HostReports {
        host: host::capacity(sys),
        cpu_model: host::cpu_model(sys),
        os_build: host::os_build(sys),
        processors,
        system: SystemIdentity::from_firmware(host::firmware(sys)),
        cpu,
    }
}

/// The placement changes every thread, so exercise it in an isolated process.
#[cfg(all(test, target_os = "linux"))]
#[test]
fn inventory_distinguishes_process_placement_from_changed_cpu_permissions() {
    const CHILD: &str = "SEISMIC_CPU_INVENTORY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "gather::inventory_distinguishes_process_placement_from_changed_cpu_permissions"])
            .env(CHILD, "1")
            .output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
        return;
    }
    let allowed = crate::discover_processors();
    let cpus = allowed.allowed().iter().copied().collect::<Vec<_>>();
    if cpus.len() < 2 {
        return;
    }
    let first = cpus[0];
    let last = *cpus.last().unwrap();
    host::place_process(&[first, last]).unwrap();
    let before = host_reports(&host::LiveSys).processors;
    assert_eq!(before.allowed().iter().copied().collect::<Vec<_>>(), [first, last]);
    {
        let _placement = crate::place_process(&[last]).unwrap();
        assert_eq!(crate::discover_processors().allowed().len(), 1);
        let placed = host_reports(&host::LiveSys).processors;
        assert_eq!(placed.allowed(), before.allowed());
        assert_eq!(placed.quota(), before.quota());
    }
    host::place_process(&[first]).unwrap();
    let changed = host_reports(&host::LiveSys).processors;
    assert_eq!(changed.allowed().iter().copied().collect::<Vec<_>>(), [first]);
}

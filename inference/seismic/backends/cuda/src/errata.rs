//! CUDA driver errata registry: single-owner table of known driver/OS bugs,
//! their exact matching predicates, and the private workarounds they activate.
//!
//! Unknown driver versions are always treated as affected (`unknown != fixed`).

use crate::profile::{ComputeCapability, DriverApiVersion};

/// Driver, OS, and architecture facts inspected by CUDA errata rules.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DriverInfo {
    /// Whether the device runs under the Windows WDDM driver model.
    pub(crate) is_windows_wddm: bool,
    /// Driver API version from `cuDriverGetVersion`, or `None` when unknown / 0.
    pub(crate) driver_api: Option<DriverApiVersion>,
    pub(crate) compute_capability: ComputeCapability,
    pub(crate) memory_is_host: bool,
}

/// Strictly private CUDA backend workarounds activated by [`DriverErratum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CudaWorkaround {
    /// Flush queued user-mode submissions (`cuStreamQuery`) after host-gated
    /// graph launches / system signals on Windows WDDM so work reaches the GPU
    /// before the host waits on device completion.
    FlushAfterSystemSignal,
    /// Prefer direct stream-ordered launches over CUDA graph replay for large
    /// bulk steps on unified-memory Blackwell (`sm_121`).
    DirectBulkLaunch,
}

/// One CUDA driver erratum entry.
struct DriverErratum {
    id: &'static str,
    matches: fn(&DriverInfo) -> bool,
    workaround: CudaWorkaround,
    remove_when: &'static str,
}

impl std::fmt::Debug for DriverErratum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DriverErratum")
            .field("id", &self.id)
            .field("workaround", &self.workaround)
            .field("remove_when", &self.remove_when)
            .finish()
    }
}

/// Normalize a raw `DriverApiVersion`, treating `0` as unknown (`None`).
fn normalized_driver_api(version: Option<DriverApiVersion>) -> Option<DriverApiVersion> {
    version.filter(|v| v.0 != 0)
}

/// Returns `true` when `version` is `None` (`unknown != fixed`), when no
/// upstream fix version is known (`fixed_at == None`), or when `version < fix`.
fn version_affected<V: Ord>(version: Option<V>, fixed_at: Option<V>) -> bool {
    match (version, fixed_at) {
        (None, _) => true,
        (Some(_), None) => true,
        (Some(v), Some(fix)) => v < fix,
    }
}

const ERRATA: &[DriverErratum] = &[
    DriverErratum {
        id: "cuda.wddm.flush_after_system_signal",
        matches: |info| {
            info.is_windows_wddm && version_affected(normalized_driver_api(info.driver_api), None)
        },
        workaround: CudaWorkaround::FlushAfterSystemSignal,
        remove_when: "NVIDIA Windows WDDM driver flushes host-gated stream and graph submissions without requiring an explicit cuStreamQuery flush",
    },
    DriverErratum {
        id: "cuda.sm121.direct_bulk_launch",
        matches: |info| {
            info.compute_capability == ComputeCapability::SM121
                && info.memory_is_host
                && version_affected(normalized_driver_api(info.driver_api), None)
        },
        workaround: CudaWorkaround::DirectBulkLaunch,
        remove_when: "CUDA driver cuGraphLaunch replay on unified-memory Blackwell (sm_121) matches direct stream launch throughput for large bulk step graphs",
    },
];

/// Active CUDA driver workarounds detected for one device.
#[derive(Clone, Debug, Default)]
pub(crate) struct CudaWorkarounds {
    matched: Vec<&'static DriverErratum>,
}

impl CudaWorkarounds {
    fn has(&self, workaround: CudaWorkaround) -> bool {
        self.matched.iter().any(|entry| entry.workaround == workaround)
    }

    pub(crate) fn flush_after_system_signal(&self) -> bool {
        self.has(CudaWorkaround::FlushAfterSystemSignal)
    }

    pub(crate) fn direct_bulk_launch(&self) -> bool {
        self.has(CudaWorkaround::DirectBulkLaunch)
    }

    pub(crate) fn graph_replay_policy(&self) -> seismic_topology::GraphReplayPolicy {
        if self.direct_bulk_launch() {
            seismic_topology::GraphReplayPolicy::DirectBulkLaunch
        } else {
            seismic_topology::GraphReplayPolicy::AlwaysGraphed
        }
    }

    /// Diagnostic IDs of every matched erratum, in table order.
    pub(crate) fn ids(&self) -> Vec<&'static str> {
        self.matched.iter().map(|entry| entry.id).collect()
    }
}

/// Evaluate the CUDA errata table against `info`.
pub(crate) fn detect(info: &DriverInfo) -> CudaWorkarounds {
    let matched = ERRATA
        .iter()
        .filter(|entry| (entry.matches)(info))
        .collect();
    CudaWorkarounds { matched }
}

/// Log any active CUDA driver errata workarounds at device open.
pub(crate) fn log_matched(device_name: &str, workarounds: &CudaWorkarounds) {
    if workarounds.matched.is_empty() {
        return;
    }
    let ids = workarounds.ids();
    tracing::info!(
        device = device_name,
        errata = ?ids,
        "active CUDA driver errata workarounds"
    );
    for entry in &workarounds.matched {
        tracing::debug!(
            device = device_name,
            erratum = entry.id,
            remove_when = entry.remove_when,
            "matched CUDA driver erratum"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wddm_flush_after_system_signal_positive_negative_and_unknown_version() {
        // Positive: Windows WDDM with known CUDA 12.8 driver.
        let positive = detect(&DriverInfo {
            is_windows_wddm: true,
            driver_api: Some(DriverApiVersion(12_080)),
            compute_capability: ComputeCapability::SM80,
            memory_is_host: false,
        });
        assert!(positive.flush_after_system_signal());
        assert_eq!(positive.ids(), vec!["cuda.wddm.flush_after_system_signal"]);

        // Adjacent negative: Linux / Windows TCC (not WDDM).
        let negative = detect(&DriverInfo {
            is_windows_wddm: false,
            driver_api: Some(DriverApiVersion(12_080)),
            compute_capability: ComputeCapability::SM80,
            memory_is_host: false,
        });
        assert!(!negative.flush_after_system_signal());
        assert!(negative.ids().is_empty());

        // Unknown driver version (None and 0) => treated as affected (unknown != fixed).
        let unknown_none = detect(&DriverInfo {
            is_windows_wddm: true,
            driver_api: None,
            compute_capability: ComputeCapability::SM80,
            memory_is_host: false,
        });
        assert!(unknown_none.flush_after_system_signal());

        let unknown_zero = detect(&DriverInfo {
            is_windows_wddm: true,
            driver_api: Some(DriverApiVersion(0)),
            compute_capability: ComputeCapability::SM80,
            memory_is_host: false,
        });
        assert!(unknown_zero.flush_after_system_signal());
    }

    #[test]
    fn sm121_direct_bulk_launch_positive_negative_and_unknown_version() {
        // Positive: unified-memory Blackwell (sm_121 / GB10) with known driver.
        let positive = detect(&DriverInfo {
            is_windows_wddm: false,
            driver_api: Some(DriverApiVersion(12_090)),
            compute_capability: ComputeCapability::SM121,
            memory_is_host: true,
        });
        assert!(positive.direct_bulk_launch());
        assert_eq!(
            positive.graph_replay_policy(),
            seismic_topology::GraphReplayPolicy::DirectBulkLaunch
        );
        assert_eq!(positive.ids(), vec!["cuda.sm121.direct_bulk_launch"]);

        // Adjacent negative: discrete Blackwell (sm_120) and non-unified sm_121.
        let discrete_sm120 = detect(&DriverInfo {
            is_windows_wddm: false,
            driver_api: Some(DriverApiVersion(12_090)),
            compute_capability: ComputeCapability { major: 12, minor: 0 },
            memory_is_host: false,
        });
        assert!(!discrete_sm120.direct_bulk_launch());
        assert_eq!(
            discrete_sm120.graph_replay_policy(),
            seismic_topology::GraphReplayPolicy::AlwaysGraphed
        );
        assert!(discrete_sm120.ids().is_empty());

        let discrete_sm121 = detect(&DriverInfo {
            is_windows_wddm: false,
            driver_api: Some(DriverApiVersion(12_090)),
            compute_capability: ComputeCapability::SM121,
            memory_is_host: false,
        });
        assert!(!discrete_sm121.direct_bulk_launch());

        // Unknown driver version => treated as affected (unknown != fixed).
        let unknown = detect(&DriverInfo {
            is_windows_wddm: false,
            driver_api: None,
            compute_capability: ComputeCapability::SM121,
            memory_is_host: true,
        });
        assert!(unknown.direct_bulk_launch());
        assert_eq!(unknown.ids(), vec!["cuda.sm121.direct_bulk_launch"]);
    }

    #[test]
    fn version_affected_enforces_unknown_not_fixed_and_upper_bound() {
        assert!(version_affected::<DriverApiVersion>(
            None,
            Some(DriverApiVersion(13_000))
        ));
        assert!(version_affected(
            Some(DriverApiVersion(12_090)),
            Some(DriverApiVersion(13_000))
        ));
        assert!(!version_affected(
            Some(DriverApiVersion(13_000)),
            Some(DriverApiVersion(13_000))
        ));
    }
}

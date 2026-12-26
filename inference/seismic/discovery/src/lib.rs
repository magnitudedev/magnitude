//! What the machine has: the reports
//! the backend crates and the OS give of it, gathered into the inventory of
//! its topology (`seismic_topology`), its status samples (host RAM at one
//! instant among them), the OS's memory pressure events, the host's
//! processors and their pinning, and the machine as its firmware names it.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

#[cfg(windows)]
mod adapters;
#[cfg(any(test, feature = "fixtures"))]
pub mod fixtures;
mod gather;
mod host;
mod inventory;
mod pressure;
mod processors;
mod status;
mod volume;

#[cfg(test)]
mod tests;

pub use gather::DiscoveryError;
pub use host::{
    host_commit_headroom, host_sample, host_sample_with_limits, reset_host_sample_history,
    ColdPages, Counted, Harm, HostSample, Lag, OwnReclaimed, PressureLevel, PsiStallUs, Supply,
    WiredFigures, WiredLimit, IOGPU_WIRE_RELEASE_LAG, MACOS_STATISTICS_WINDOW,
    PSI_FULL_CRITICAL_PCT,
};
pub use inventory::Inventory;
pub use pressure::{PressureEvents, PressureWaker, Wake};
pub use processors::{
    device_node, discover_processors, pin, place_process, unplaced_processors, Core, HostNode,
    MemoryNode, PciLocation, ProcessPlacement, Processors,
};
pub use seismic_topology::{
    parse_gpu_physical_identity, FormFactor, HardwareIdentity, MemoryLimits, StoreMemoryLimit,
    SystemIdentity,
};
pub use status::{ObservationError, RuntimeStatus, Sample, Status};
pub use volume::{identify as volume_identity, volume_available};

/// WDDM per-process video memory budget and current usage for one DXGI memory
/// segment group (`IDXGIAdapter3::QueryVideoMemoryInfo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxgiVideoMemory {
    pub budget: u64,
    pub current_usage: u64,
}

impl DxgiVideoMemory {
    /// Headroom remaining under WDDM's segment budget (`budget - current_usage`).
    pub fn headroom(self) -> u64 {
        self.budget.saturating_sub(self.current_usage)
    }
}

/// Query live WDDM local (dedicated VRAM) video memory budget and current
/// usage for the DXGI adapter matching `luid`
/// (`DXGI_MEMORY_SEGMENT_GROUP_LOCAL`). Returns `None` outside Windows or when
/// the adapter cannot be queried.
pub fn dxgi_local_video_memory(luid: [u8; 8]) -> Option<DxgiVideoMemory> {
    #[cfg(windows)]
    {
        adapters::local_video_memory(luid).ok()
    }
    #[cfg(not(windows))]
    {
        let _ = luid;
        None
    }
}

/// Combine an adapter's own `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` reading with
/// this process's per-adapter hardware `CurrentUsage` readings across all WDDM
/// adapters. On single-GPU processes unused adapters report `0`, leaving
/// `own.current_usage` unchanged; on multi-GPU WDDM processes (`P >= 2`),
/// summing captures `P`-way non-local shared-segment pressure (#714).
pub fn aggregate_non_local_video_memory(
    own: DxgiVideoMemory,
    hardware_usages: impl IntoIterator<Item = u64>,
) -> DxgiVideoMemory {
    let total_usage = hardware_usages
        .into_iter()
        .fold(0u64, u64::saturating_add);
    DxgiVideoMemory {
        budget: own.budget,
        current_usage: total_usage.max(own.current_usage),
    }
}

/// Query live WDDM non-local (shared GPU / system) video memory budget and
/// aggregate per-process hardware current usage for the DXGI adapter matching
/// `luid` (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`). Returns `None` outside
/// Windows or when the adapter cannot be queried.
pub fn dxgi_non_local_video_memory(luid: [u8; 8]) -> Option<DxgiVideoMemory> {
    #[cfg(windows)]
    {
        adapters::non_local_video_memory(luid).ok()
    }
    #[cfg(not(windows))]
    {
        let _ = luid;
        None
    }
}

#[cfg(test)]
mod dxgi_tests {
    use super::*;

    #[test]
    fn aggregate_non_local_video_memory_preserves_single_gpu_and_sums_multi_gpu_wddm() {
        const GIB: u64 = 1 << 30;
        let own = DxgiVideoMemory {
            budget: 32 * GIB,
            current_usage: 17 * GIB,
        };
        // Single active GPU (peer adapter idle at 0 usage) -> identical to own.
        assert_eq!(aggregate_non_local_video_memory(own, [17 * GIB, 0]), own);
        // Dual active WDDM GPUs (2x RTX 3060 on 64 GiB RAM: 17 GiB + 17 GiB = 34 GiB > 32 GiB).
        let agg = aggregate_non_local_video_memory(own, [17 * GIB, 17 * GIB]);
        assert_eq!(agg.budget, 32 * GIB);
        assert_eq!(agg.current_usage, 34 * GIB);
        assert_eq!(agg.headroom(), 0);
        // Empty iterator never under-reports below `own.current_usage`.
        assert_eq!(aggregate_non_local_video_memory(own, []), own);
    }
}

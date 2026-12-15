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
    ColdPages, Counted, Harm, HostSample, Lag, OwnReclaimed, PressureLevel, Supply, WiredFigures,
    WiredLimit,
};
pub use inventory::Inventory;
pub use pressure::{PressureEvents, PressureWaker, Wake};
pub use processors::{
    device_node, discover_processors, pin, place_process, unplaced_processors, Core, HostNode,
    MemoryNode, PciLocation, ProcessPlacement, Processors,
};
pub use seismic_topology::{
    parse_gpu_physical_identity, parse_memory_size_bytes, FormFactor, HardwareIdentity,
    MemoryLimits, StoreMemoryLimit, SystemIdentity, ENV_RAM_MAX, ENV_RAM_RESERVE, ENV_VRAM_MAX,
    ENV_VRAM_RESERVE,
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

/// Query live WDDM non-local (shared GPU / system) video memory budget and
/// current usage for the DXGI adapter matching `luid`
/// (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`). Returns `None` outside Windows or
/// when the adapter cannot be queried.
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

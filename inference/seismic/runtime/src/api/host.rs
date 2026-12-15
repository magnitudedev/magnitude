//! Host and device observations used when selecting and opening an executor.
pub use seismic_discovery::{
    ColdPages, Core, Counted, DiscoveryError, FormFactor, HardwareIdentity, Harm, HostNode,
    HostSample, Inventory, Lag, MemoryNode, ObservationError, OwnReclaimed, PciLocation,
    PressureEvents, PressureLevel, PressureWaker, ProcessPlacement, Processors, RuntimeStatus,
    Sample, Status, Supply, SystemIdentity, Wake, WiredFigures, WiredLimit, device_node,
    discover_processors, host_commit_headroom, host_sample, host_sample_with_limits, pin,
    place_process, reset_host_sample_history, unplaced_processors, volume_available,
    volume_identity,
};
pub use seismic_topology::{
    AccessPath, AccessPathId, AllocationLimit, Availability, CacheSize, ConstraintId, Contract,
    DeviceMemory, DeviceTopology, Diagnostic, DiagnosticSource, DrmMemory, ENV_RAM_MAX,
    ENV_RAM_RESERVE, ENV_VRAM_MAX, ENV_VRAM_RESERVE, Executor, ExecutorId, ExecutorKind,
    ExecutorSelector, Grant, GrantKind, GraphReplayPolicy, Host, HostReads, Identity,
    InterconnectKind, Kind, KindId, KindMemory, Limits, MemoryLimits, NativeKind, PhysicalDevice,
    PhysicalDeviceId, PhysicalIdentity, Reach, Reported, ReportedBy, Revision, Store, StoreId,
    StoreIdentity, StoreKind, StoreMemoryLimit, TransferPath, TransferPathId, VolumeId,
    discrete_host_aperture_reserve, discrete_host_aperture_usable, mirrors_upload_to_device,
    parse_gpu_physical_identity, parse_memory_size_bytes, vulkan_non_device_local_submit_reserve,
    wddm_non_local_headroom, wddm_non_local_reserve, wddm_non_local_room,
};

/// Immutable host observations recorded on hardware.
#[cfg(feature = "fixtures")]
pub mod host_samples {
    pub use seismic_discovery::fixtures::m4_pro;
}

/// Recorded inputs for placement, admission and opening controls.
#[cfg(feature = "fixtures")]
pub mod fixtures {
    pub mod attention;
    pub mod formation;
    pub use crate::execution::compile::FormationAudit;
    pub use crate::execution::step_graph::builder::{inspect_qualification_census, measured_step_report, measured_projection_report, optimize_region_entries, qualify_region_entries, verify_qualification_bind};
    pub use seismic_topology::fixtures::{
        AdapterReport, CudaCapacity, CudaMemory, GB, LUNAR_LAKE_UUID, LUNAR_LAKE_WINDOWS_HEAP,
        M4_PRO_WORKING_SET, NVIDIA_VULKAN_MAX_ALLOCATION, RADEON_780M_WINDOWS_HEAPS,
        RADEON_780M_WINDOWS_UUID, RTX3090_CUDA_TOTAL, RTX3090_VULKAN_DRIVER, RTX4070_LAYOUT,
        RYZEN_7530U_WINDOWS_HEAPS, RYZEN_7530U_WINDOWS_UUID, STRIX_HALO_WINDOWS_HOST,
        STRIX_HALO_WINDOWS_OS, assert_consistent, executor, gb10, linux_host, lunar_lake_windows,
        rtx3090, rtx3090_cuda, rtx3090_granting, rtx3090_host, rtx3090_most_granted, rtx3090_uuid,
        rtx3090_vulkan, strix_halo_linux_vulkan, strix_halo_windows, topology, uuid, vulkan,
        windows_host,
    };

    pub mod recorded {
        pub use seismic_topology::fixtures::recorded::{
            a10_8q, arrow_lake_linux, gb10, lunar_lake, lunar_lake_windows, m4_pro,
            m4_pro_with_metal_refused, m4_pro_without_unified_memory, radeon_780m_windows, rtx3090,
            ryzen_7530u_windows, ryzen_igpu_and_rtx4070, strix_halo_linux, strix_halo_windows,
        };
    }
}

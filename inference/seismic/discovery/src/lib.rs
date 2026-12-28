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

/// `D3DKMT_ADAPTERTYPE` bit positions from Windows WDK `d3dkmthk.h`.
pub const D3DKMT_ADAPTERTYPE_RENDER_SUPPORTED: u32 = 1 << 0;
pub const D3DKMT_ADAPTERTYPE_SOFTWARE_DEVICE: u32 = 1 << 2;
pub const D3DKMT_ADAPTERTYPE_INDIRECT_DISPLAY_DEVICE: u32 = 1 << 6;
pub const D3DKMT_ADAPTERTYPE_COMPUTE_ONLY: u32 = 1 << 11;

/// Whether a WDDM `D3DKMT_ADAPTERTYPE.Value` bitmask identifies a hardware
/// render/compute adapter whose `NON_LOCAL` usage reflects independent GPU
/// occupancy rather than a software, display-only (KMDOD), or Indirect Display
/// (IddCx) virtual display adapter (#956).
pub const fn is_hardware_compute_adapter(adapter_type: u32) -> bool {
    (adapter_type & D3DKMT_ADAPTERTYPE_INDIRECT_DISPLAY_DEVICE) == 0
        && (adapter_type & D3DKMT_ADAPTERTYPE_SOFTWARE_DEVICE) == 0
        && (adapter_type & (D3DKMT_ADAPTERTYPE_RENDER_SUPPORTED | D3DKMT_ADAPTERTYPE_COMPUTE_ONLY))
            != 0
}

/// One enumerated WDDM adapter candidate for `NON_LOCAL` aggregation.
///
/// Kept platform-independent so LUID deduplication, unconditional `own`
/// inclusion, `D3DKMT_ADAPTERTYPE` filtering, and conservative fallback when
/// the kernel query fails are exercised identically on every OS.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EnumeratedAdapter<A> {
    pub luid: [u8; 8],
    pub is_software: bool,
    pub adapter: A,
}

/// Filter, deduplicate by `AdapterLuid`, and aggregate per-process WDDM
/// `NON_LOCAL` memory usage across enumerated DXGI adapters.
///
/// - Duplicate `luid` entries are ignored after their first occurrence.
/// - The adapter matching `own_luid` is always included unconditionally.
/// - Non-own software adapters (`DXGI_ADAPTER_FLAG_SOFTWARE`) are skipped.
/// - Non-own non-software adapters are included only when
///   `is_hardware_compute_adapter` holds for their `D3DKMT_ADAPTERTYPE` value,
///   or conservatively when `query_adapter_type` returns `None` so real
///   multi-GPU accounting (#714) never regresses in restricted environments.
#[cfg(any(windows, test))]
pub(crate) fn collect_non_local_video_memory<A>(
    own_luid: [u8; 8],
    adapters: impl IntoIterator<Item = EnumeratedAdapter<A>>,
    mut query_adapter_type: impl FnMut(&A) -> Option<u32>,
    mut query_non_local: impl FnMut(&A) -> Option<DxgiVideoMemory>,
) -> Option<DxgiVideoMemory> {
    let mut seen_luids = std::collections::HashSet::new();
    let mut own: Option<DxgiVideoMemory> = None;
    let mut hardware_usages = Vec::new();
    for EnumeratedAdapter {
        luid,
        is_software,
        adapter,
    } in adapters
    {
        if !seen_luids.insert(luid) {
            continue;
        }
        if luid == own_luid {
            if let Some(info) = query_non_local(&adapter) {
                own = Some(info);
                hardware_usages.push(info.current_usage);
            }
            continue;
        }
        if is_software {
            continue;
        }
        if !query_adapter_type(&adapter).is_none_or(is_hardware_compute_adapter) {
            continue;
        }
        if let Some(info) = query_non_local(&adapter) {
            hardware_usages.push(info.current_usage);
        }
    }
    own.map(|own| aggregate_non_local_video_memory(own, hardware_usages))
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

    const GIB: u64 = 1 << 30;
    const DISCRETE_GPU_TYPE: u32 = 0x231B;
    const SUDOVDA_IDDCX_TYPE: u32 = 0x0342;
    const KMDOD_DISPLAY_ONLY_TYPE: u32 = 0x0002;
    const WARP_SOFTWARE_TYPE: u32 = 0x0005;
    const MCDM_COMPUTE_ONLY_TYPE: u32 = 0x0800;

    fn luid(id: u32) -> [u8; 8] {
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&id.to_le_bytes());
        bytes
    }

    #[test]
    fn is_hardware_compute_adapter_classifies_wddm_adapter_types() {
        // Real observed WDDM D3DKMT_ADAPTERTYPE bitmasks.
        assert!(is_hardware_compute_adapter(DISCRETE_GPU_TYPE));
        assert!(is_hardware_compute_adapter(MCDM_COMPUTE_ONLY_TYPE));
        assert!(!is_hardware_compute_adapter(SUDOVDA_IDDCX_TYPE));
        assert!(!is_hardware_compute_adapter(KMDOD_DISPLAY_ONLY_TYPE));
        assert!(!is_hardware_compute_adapter(WARP_SOFTWARE_TYPE));

        // Edge bit combinations.
        assert!(!is_hardware_compute_adapter(0));
        assert!(is_hardware_compute_adapter(
            D3DKMT_ADAPTERTYPE_RENDER_SUPPORTED
        ));
        assert!(!is_hardware_compute_adapter(
            D3DKMT_ADAPTERTYPE_RENDER_SUPPORTED | D3DKMT_ADAPTERTYPE_INDIRECT_DISPLAY_DEVICE
        ));
        assert!(!is_hardware_compute_adapter(
            D3DKMT_ADAPTERTYPE_COMPUTE_ONLY | D3DKMT_ADAPTERTYPE_INDIRECT_DISPLAY_DEVICE
        ));
        assert!(!is_hardware_compute_adapter(
            D3DKMT_ADAPTERTYPE_COMPUTE_ONLY | D3DKMT_ADAPTERTYPE_SOFTWARE_DEVICE
        ));
    }

    #[test]
    fn aggregate_non_local_video_memory_preserves_single_gpu_and_sums_multi_gpu_wddm() {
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

    #[test]
    fn collect_non_local_video_memory_excludes_virtual_display_and_kmdod_adapters() {
        #[derive(Clone, Copy)]
        struct FakeAdapter {
            adapter_type: Option<u32>,
            info: DxgiVideoMemory,
        }

        let own_info = DxgiVideoMemory {
            budget: 32 * GIB,
            current_usage: 17 * GIB,
        };
        // Virtual display (SudoVDA IddCx) and KMDOD mirror the physical GPU's NON_LOCAL usage
        // while reporting DXGI_ADAPTER_FLAG_SOFTWARE == 0 (#956).
        let adapters = [
            EnumeratedAdapter {
                luid: luid(1),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(DISCRETE_GPU_TYPE),
                    info: own_info,
                },
            },
            EnumeratedAdapter {
                luid: luid(2),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(SUDOVDA_IDDCX_TYPE),
                    info: own_info,
                },
            },
            EnumeratedAdapter {
                luid: luid(3),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(KMDOD_DISPLAY_ONLY_TYPE),
                    info: own_info,
                },
            },
            EnumeratedAdapter {
                luid: luid(4),
                is_software: true,
                adapter: FakeAdapter {
                    adapter_type: Some(WARP_SOFTWARE_TYPE),
                    info: own_info,
                },
            },
        ];

        let mut d3dkmt_queries = 0usize;
        let mut memory_queries = 0usize;
        let result = collect_non_local_video_memory(
            luid(1),
            adapters,
            |adapter| {
                d3dkmt_queries += 1;
                adapter.adapter_type
            },
            |adapter| {
                memory_queries += 1;
                Some(adapter.info)
            },
        );
        assert_eq!(result, Some(own_info));
        // Only the two non-own, non-software peers (IddCx and KMDOD) should be probed via D3DKMT.
        assert_eq!(d3dkmt_queries, 2);
        // Only `own` should be queried for NON_LOCAL memory; rejected peers are skipped.
        assert_eq!(memory_queries, 1);
    }

    #[test]
    fn collect_non_local_video_memory_sums_multi_gpu_and_deduplicates_luids() {
        #[derive(Clone, Copy)]
        struct FakeAdapter {
            adapter_type: Option<u32>,
            info: DxgiVideoMemory,
        }

        let gpu0 = DxgiVideoMemory {
            budget: 32 * GIB,
            current_usage: 17 * GIB,
        };
        let gpu1 = DxgiVideoMemory {
            budget: 32 * GIB,
            current_usage: 17 * GIB,
        };
        let mcdm = DxgiVideoMemory {
            budget: 32 * GIB,
            current_usage: 4 * GIB,
        };

        let adapters = [
            // Own discrete GPU.
            EnumeratedAdapter {
                luid: luid(1),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(DISCRETE_GPU_TYPE),
                    info: gpu0,
                },
            },
            // Duplicate LUID of own GPU must not double-count.
            EnumeratedAdapter {
                luid: luid(1),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(DISCRETE_GPU_TYPE),
                    info: gpu0,
                },
            },
            // Second physical discrete GPU (#714).
            EnumeratedAdapter {
                luid: luid(2),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(DISCRETE_GPU_TYPE),
                    info: gpu1,
                },
            },
            // Duplicate LUID of second GPU must not double-count.
            EnumeratedAdapter {
                luid: luid(2),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(DISCRETE_GPU_TYPE),
                    info: gpu1,
                },
            },
            // MCDM compute-only hardware adapter.
            EnumeratedAdapter {
                luid: luid(3),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(MCDM_COMPUTE_ONLY_TYPE),
                    info: mcdm,
                },
            },
            // SudoVDA virtual display mirroring usage -> excluded.
            EnumeratedAdapter {
                luid: luid(4),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: Some(SUDOVDA_IDDCX_TYPE),
                    info: gpu0,
                },
            },
        ];

        let result = collect_non_local_video_memory(
            luid(1),
            adapters,
            |adapter| adapter.adapter_type,
            |adapter| Some(adapter.info),
        );
        assert_eq!(
            result,
            Some(DxgiVideoMemory {
                budget: 32 * GIB,
                current_usage: 38 * GIB,
            })
        );
    }

    #[test]
    fn collect_non_local_video_memory_falls_back_when_d3dkmt_fails_and_includes_own_unconditionally(
    ) {
        #[derive(Clone, Copy)]
        struct FakeAdapter {
            adapter_type: Option<u32>,
            info: DxgiVideoMemory,
        }

        let own_info = DxgiVideoMemory {
            budget: 32 * GIB,
            current_usage: 10 * GIB,
        };
        let peer_info = DxgiVideoMemory {
            budget: 32 * GIB,
            current_usage: 12 * GIB,
        };

        // Even if `own` is flagged software, `own` is included unconditionally;
        // a non-software peer whose D3DKMT query returns `None` falls back to
        // inclusion so multi-GPU accounting (#714) never regresses.
        let adapters = [
            EnumeratedAdapter {
                luid: luid(10),
                is_software: true,
                adapter: FakeAdapter {
                    adapter_type: Some(WARP_SOFTWARE_TYPE),
                    info: own_info,
                },
            },
            EnumeratedAdapter {
                luid: luid(11),
                is_software: false,
                adapter: FakeAdapter {
                    adapter_type: None,
                    info: peer_info,
                },
            },
        ];

        let result = collect_non_local_video_memory(
            luid(10),
            adapters,
            |adapter| adapter.adapter_type,
            |adapter| Some(adapter.info),
        );
        assert_eq!(
            result,
            Some(DxgiVideoMemory {
                budget: 32 * GIB,
                current_usage: 22 * GIB,
            })
        );

        // Unmatched own LUID yields `None`.
        let missing = collect_non_local_video_memory(
            luid(99),
            adapters,
            |adapter| adapter.adapter_type,
            |adapter| Some(adapter.info),
        );
        assert_eq!(missing, None);
    }
}

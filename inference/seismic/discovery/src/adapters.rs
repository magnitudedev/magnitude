//! The OS's display adapters on Windows (DXGI): the memory WDDM reports as
//! dedicated to each adapter (`DedicatedVideoMemory` and
//! `DedicatedSystemMemory`) and its per-process local and non-local (shared
//! system) video memory budgets (`IDXGIAdapter3::QueryVideoMemoryInfo`), by
//! the adapter's LUID, which Vulkan reports as
//! `VkPhysicalDeviceIDProperties::deviceLUID` and CUDA as `cuDeviceGetLuid`.

use crate::DxgiVideoMemory;
use seismic_topology::AdapterReport;
use windows::core::Interface;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter1, IDXGIAdapter3, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE,
    DXGI_ERROR_NOT_FOUND, DXGI_MEMORY_SEGMENT_GROUP, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
};

fn luid_bytes(luid: windows::Win32::Foundation::LUID) -> [u8; 8] {
    let mut bytes = [0u8; 8];
    bytes[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
    bytes[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
    bytes
}

fn query_adapter_video_memory(
    adapter: &IDXGIAdapter1,
    group: DXGI_MEMORY_SEGMENT_GROUP,
) -> Option<DxgiVideoMemory> {
    let adapter3: IDXGIAdapter3 = adapter.cast().ok()?;
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    unsafe { adapter3.QueryVideoMemoryInfo(0, group, &mut info) }.ok()?;
    Some(DxgiVideoMemory {
        budget: info.Budget,
        current_usage: info.CurrentUsage,
    })
}

/// Every adapter DXGI enumerates.
pub(crate) fn adapters() -> Result<Vec<AdapterReport>, String> {
    let factory: IDXGIFactory1 =
        unsafe { CreateDXGIFactory1() }.map_err(|error| format!("CreateDXGIFactory1: {error}"))?;
    let mut adapters = Vec::new();
    let mut index = 0;
    loop {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => return Ok(adapters),
            Err(error) => return Err(format!("IDXGIFactory1::EnumAdapters1({index}): {error}")),
        };
        let description = unsafe { adapter.GetDesc1() }
            .map_err(|error| format!("IDXGIAdapter1::GetDesc1 of adapter {index}: {error}"))?;
        // Both figures are memory the OS does not manage: video memory on
        // the adapter, and system memory the firmware reserved for it.
        // Live per-process local/non-local budgets are queried dynamically via
        // `local_video_memory` / `non_local_video_memory`, never frozen at
        // discovery time (#382).
        adapters.push(AdapterReport {
            luid: luid_bytes(description.AdapterLuid),
            dedicated: description.DedicatedVideoMemory as u64
                + description.DedicatedSystemMemory as u64,
            shared: description.SharedSystemMemory as u64,
        });
        index += 1;
    }
}

fn video_memory_for_luid(
    luid: [u8; 8],
    group: DXGI_MEMORY_SEGMENT_GROUP,
    group_name: &str,
) -> Result<DxgiVideoMemory, String> {
    let factory: IDXGIFactory1 =
        unsafe { CreateDXGIFactory1() }.map_err(|error| format!("CreateDXGIFactory1: {error}"))?;
    let mut index = 0;
    loop {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => {
                return Err("no DXGI adapter matched the device LUID".into());
            }
            Err(error) => return Err(format!("IDXGIFactory1::EnumAdapters1({index}): {error}")),
        };
        let description = unsafe { adapter.GetDesc1() }
            .map_err(|error| format!("IDXGIAdapter1::GetDesc1 of adapter {index}: {error}"))?;
        if luid_bytes(description.AdapterLuid) == luid {
            return query_adapter_video_memory(&adapter, group).ok_or_else(|| {
                format!("IDXGIAdapter3::QueryVideoMemoryInfo({group_name}) failed")
            });
        }
        index += 1;
    }
}

/// Query live WDDM local video memory budget and current usage for the DXGI
/// adapter matching `luid` (`DXGI_MEMORY_SEGMENT_GROUP_LOCAL`).
pub(crate) fn local_video_memory(luid: [u8; 8]) -> Result<DxgiVideoMemory, String> {
    video_memory_for_luid(
        luid,
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
        "DXGI_MEMORY_SEGMENT_GROUP_LOCAL",
    )
}

/// Query live WDDM non-local (shared GPU / system) video memory budget for the
/// DXGI adapter matching `luid` paired with this process's aggregate non-local
/// `CurrentUsage` across all hardware WDDM adapters
/// (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`).
///
/// On single-GPU processes unused adapters report `CurrentUsage == 0`, so the
/// result equals the single adapter's own reading. On multi-GPU WDDM processes
/// (`P >= 2`), pinned host memory is charged against each active adapter's
/// non-local segment, so summing per-process `CurrentUsage` across hardware
/// adapters exposes total WDDM shared-segment occupancy (#714).
pub(crate) fn non_local_video_memory(luid: [u8; 8]) -> Result<DxgiVideoMemory, String> {
    let factory: IDXGIFactory1 =
        unsafe { CreateDXGIFactory1() }.map_err(|error| format!("CreateDXGIFactory1: {error}"))?;
    let mut own: Option<DxgiVideoMemory> = None;
    let mut hardware_usages = Vec::new();
    let mut index = 0;
    loop {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(error) => return Err(format!("IDXGIFactory1::EnumAdapters1({index}): {error}")),
        };
        let description = unsafe { adapter.GetDesc1() }
            .map_err(|error| format!("IDXGIAdapter1::GetDesc1 of adapter {index}: {error}"))?;
        let is_own = luid_bytes(description.AdapterLuid) == luid;
        let is_software = (description.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
        if is_own || !is_software {
            if let Some(info) =
                query_adapter_video_memory(&adapter, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)
            {
                if is_own {
                    own = Some(info);
                }
                if !is_software {
                    hardware_usages.push(info.current_usage);
                }
            }
        }
        index += 1;
    }
    let own = own.ok_or_else(|| {
        "no DXGI adapter matched the device LUID for DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL".to_owned()
    })?;
    Ok(crate::aggregate_non_local_video_memory(own, hardware_usages))
}

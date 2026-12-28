//! The OS's display adapters on Windows (DXGI): the memory WDDM reports as
//! dedicated to each adapter (`DedicatedVideoMemory` and
//! `DedicatedSystemMemory`) and its per-process local and non-local (shared
//! system) video memory budgets (`IDXGIAdapter3::QueryVideoMemoryInfo`), by
//! the adapter's LUID, which Vulkan reports as
//! `VkPhysicalDeviceIDProperties::deviceLUID` and CUDA as `cuDeviceGetLuid`.

use crate::{collect_non_local_video_memory, DxgiVideoMemory, EnumeratedAdapter};
use seismic_topology::AdapterReport;
use windows::core::Interface;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter1, IDXGIAdapter3, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE,
    DXGI_ERROR_NOT_FOUND, DXGI_MEMORY_SEGMENT_GROUP, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
};
use windows_sys::Wdk::Graphics::Direct3D::{
    D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo, D3DKMT_ADAPTERTYPE,
    D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID, D3DKMT_QUERYADAPTERINFO,
    KMTQAITYPE_ADAPTERTYPE,
};
use windows_sys::Win32::Foundation::{LUID as SysLuid, STATUS_SUCCESS};

struct D3dkmtAdapterGuard(u32);

impl Drop for D3dkmtAdapterGuard {
    fn drop(&mut self) {
        let close = D3DKMT_CLOSEADAPTER { hAdapter: self.0 };
        unsafe {
            let _ = D3DKMTCloseAdapter(&close);
        }
    }
}

/// Query `D3DKMT_ADAPTERTYPE.Value` for the WDDM adapter identified by `luid`.
/// Returns `None` if the kernel adapter cannot be opened or queried.
fn query_d3dkmt_adapter_type(luid: windows::Win32::Foundation::LUID) -> Option<u32> {
    let mut open = D3DKMT_OPENADAPTERFROMLUID {
        AdapterLuid: SysLuid {
            LowPart: luid.LowPart,
            HighPart: luid.HighPart,
        },
        hAdapter: 0,
    };
    let status = unsafe { D3DKMTOpenAdapterFromLuid(&mut open) };
    if status != STATUS_SUCCESS || open.hAdapter == 0 {
        return None;
    }
    let _guard = D3dkmtAdapterGuard(open.hAdapter);

    let mut adapter_type = D3DKMT_ADAPTERTYPE::default();
    let mut query = D3DKMT_QUERYADAPTERINFO {
        hAdapter: open.hAdapter,
        Type: KMTQAITYPE_ADAPTERTYPE,
        pPrivateDriverData: std::ptr::from_mut(&mut adapter_type).cast(),
        PrivateDriverDataSize: std::mem::size_of::<D3DKMT_ADAPTERTYPE>() as u32,
    };
    let status = unsafe { D3DKMTQueryAdapterInfo(&mut query) };
    if status != STATUS_SUCCESS {
        return None;
    }
    Some(unsafe { adapter_type.Anonymous.Value })
}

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
/// `CurrentUsage` across all hardware compute/render WDDM adapters
/// (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`).
///
/// On single-GPU processes unused hardware adapters report `CurrentUsage == 0`,
/// so the result equals the single adapter's own reading. Indirect Display
/// (IddCx) virtual display adapters and WDDM display-only (KMDOD) adapters
/// mirror the physical GPU's `NON_LOCAL` usage despite
/// `DXGI_ADAPTER_FLAG_SOFTWARE == 0`, so non-own peer adapters are filtered via
/// `D3DKMT_ADAPTERTYPE` (#956). On multi-GPU WDDM processes (`P >= 2`), pinned
/// host memory is charged against each active hardware adapter's non-local
/// segment, so summing per-process `CurrentUsage` across hardware adapters
/// exposes total WDDM shared-segment occupancy (#714).
pub(crate) fn non_local_video_memory(luid: [u8; 8]) -> Result<DxgiVideoMemory, String> {
    let factory: IDXGIFactory1 =
        unsafe { CreateDXGIFactory1() }.map_err(|error| format!("CreateDXGIFactory1: {error}"))?;
    let mut enumerated = Vec::new();
    for index in 0u32.. {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(error) => return Err(format!("IDXGIFactory1::EnumAdapters1({index}): {error}")),
        };
        let description = unsafe { adapter.GetDesc1() }
            .map_err(|error| format!("IDXGIAdapter1::GetDesc1 of adapter {index}: {error}"))?;
        let is_software = (description.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
        enumerated.push(EnumeratedAdapter {
            luid: luid_bytes(description.AdapterLuid),
            is_software,
            adapter: (adapter, description.AdapterLuid),
        });
    }
    collect_non_local_video_memory(
        luid,
        enumerated,
        |(_, adapter_luid)| query_d3dkmt_adapter_type(*adapter_luid),
        |(adapter, _)| query_adapter_video_memory(adapter, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL),
    )
    .ok_or_else(|| {
        "no DXGI adapter matched the device LUID for DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL".to_owned()
    })
}

//! The Vulkan backend's description of its devices in the topology's terms
//! (`seismic_topology::VulkanReport`): its memory types, as kinds.

use crate::DeviceHandle;
use seismic_lang::registry::BackendName;
use seismic_topology::{
    Diagnostic, DiagnosticSource, ExecutorKind, HostNode, HostReads, KindMemory, KindReport,
    PciLocation, Reach, VulkanHeap, VulkanMemory, VulkanReport,
};

/// The kinds of `layout`: each usable memory type a kind on its heap (keeping
/// its native Vulkan `memoryTypeIndex` as `id`), omitting types unusable for
/// unprotected buffers (e.g. `PROTECTED`, `LAZILY_ALLOCATED`,
/// `DEVICE_COHERENT_AMD`, `DEVICE_UNCACHED_AMD`). The host maps where the type
/// is mappable, through its caches where it is host-cached, and only the device
/// reaches otherwise.
pub(crate) fn layout_kinds(layout: &crate::MemoryLayout) -> Vec<KindReport> {
    (0u32..)
        .zip(&layout.types)
        .filter(|(_, memory)| memory.usable)
        .map(|(id, memory)| {
            let heap = &layout.heaps[memory.heap as usize];
            KindReport {
                id,
                name: format!("memory type {id}"),
                reach: match (memory.mappable(), memory.host_cached) {
                    (true, true) => Reach::Mapped { reads: HostReads::Cached },
                    (true, false) => Reach::Mapped { reads: HostReads::Uncached },
                    (false, _) => Reach::Device,
                },
                memory: KindMemory::Heap { index: memory.heap as usize, device_local: heap.device_local, bytes: heap.bytes },
            }
        })
        .collect()
}

/// The kinds `info` allocates.
pub(crate) fn kinds(info: &crate::DeviceInfo) -> Vec<KindReport> {
    layout_kinds(&info.memory)
}

/// `layout`'s physical heaps as its report states them. Dynamic
/// `VK_EXT_memory_budget` `heapBudget` is read live through status samples,
/// never frozen into static `DeviceTopology` capacity (#382).
fn heaps(layout: &crate::MemoryLayout) -> Vec<VulkanHeap> {
    layout
        .heaps
        .iter()
        .map(|heap| VulkanHeap {
            bytes: heap.bytes,
            device_local: heap.device_local,
        })
        .collect()
}

/// Every Vulkan device's report, with its handle, which status samples
/// read, and its PCI bus location when reported; why none can be enumerated,
/// as `diagnostics`.
pub fn describe(
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<(VulkanReport, DeviceHandle, Option<PciLocation>)> {
    tracing::debug!("describing Vulkan topology");
    describe_result(crate::discover_reported(), diagnostics)
}

/// Like [`describe`], forcing a freshly created `VkInstance` so explicit
/// inventory refreshes bypass any cached instance poisoned by a live GPU
/// driver hot-swap or TDR.
pub fn describe_fresh(
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<(VulkanReport, DeviceHandle, Option<PciLocation>)> {
    tracing::debug!("describing Vulkan topology on fresh VkInstance");
    describe_result(crate::discover_reported_fresh(), diagnostics)
}

fn describe_result(
    discovered: Result<(Vec<crate::Description>, Vec<String>), crate::LoaderError>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<(VulkanReport, DeviceHandle, Option<PciLocation>)> {
    match discovered {
        Err(error) => {
            tracing::debug!(%error, "Vulkan discovery unavailable");
            diagnostics.push(Diagnostic {
                source: DiagnosticSource::Backend(BackendName::Vulkan),
                message: error.to_string(),
            });
            Vec::new()
        }
        Ok((descriptions, skipped)) => {
            let skipped_count = skipped.len();
            for message in skipped {
                diagnostics.push(Diagnostic {
                    source: DiagnosticSource::Backend(BackendName::Vulkan),
                    message,
                });
            }
            if descriptions.is_empty() && skipped_count == 0 {
                diagnostics.push(Diagnostic::no_device(BackendName::Vulkan));
            }
            tracing::debug!(
                device_count = descriptions.len(),
                skipped_count,
                "described Vulkan topology"
            );
            descriptions
                .iter()
                .map(|description| {
                    (
                        vulkan_report(description),
                        description.handle.clone(),
                        description.info.pci,
                    )
                })
                .collect()
        }
    }
}

/// The Vulkan backend's description of one device.
fn vulkan_report(description: &crate::Description) -> VulkanReport {
    let device = &description.info;
    let kind = match device.device_type {
        crate::DeviceType::Cpu => ExecutorKind::Cpu,
        crate::DeviceType::Integrated => ExecutorKind::IntegratedGpu,
        crate::DeviceType::Discrete => ExecutorKind::DiscreteGpu,
        crate::DeviceType::Other => ExecutorKind::Other,
    };
    VulkanReport {
        uuid: device.uuid,
        kind,
        memory_is_host: (device.device_type != crate::DeviceType::Other)
            .then(|| device.device_type.memory_is_host()),
        name: device.name.clone(),
        floor: description.floor.clone(),
        driver: format!(
            "vulkan driver {} version {}",
            device.driver_id, device.driver_version
        ),
        max_allocation: device.limits.max_allocation_bytes,
        least_object: crate::memory::least_object(device),
        host_node: HostNode::Any,
        memory: VulkanMemory {
            luid: device.luid,
            heaps: heaps(&device.memory),
            drm: None,
        },
        kinds: kinds(device),
        properties: description
            .properties(&Default::default())
            .ok()
            .map(seismic_lang::device::DeviceProperties::Vulkan),
        has_side_queue: device.side_family.is_some(),
    }
}

#[cfg(test)]
mod tests {
    use super::layout_kinds;
    use crate::{MemoryHeap, MemoryLayout, MemoryType};
    use seismic_topology::fixtures::{self, Layout};
    use seismic_topology::{Reports, VulkanReport};

    /// `report`'s memory layout, its types' flags from `recorded`.
    fn layout(report: &VulkanReport, recorded: Layout<'_>) -> MemoryLayout {
        let types = recorded.iter().enumerate().flat_map(|(heap, types)| {
            types.iter().map(move |flags| {
                let has = |flag: &str| flags.split('|').any(|each| each == flag);
                MemoryType {
                    heap: heap as u32,
                    device_local: has("DL"),
                    host_visible: has("HV"),
                    host_coherent: has("HC"),
                    host_cached: has("C"),
                    usable: !has("P") && !has("LA") && !has("DCA") && !has("DUA"),
                }
            })
        });
        MemoryLayout {
            types: types.collect(),
            heaps: report
                .memory
                .heaps
                .iter()
                .map(|heap| MemoryHeap { bytes: heap.bytes, device_local: heap.device_local })
                .collect(),
        }
    }

    /// Every recorded Vulkan device's memory types are the kinds this
    /// backend declares for its memory layout: each kind's reach and
    /// memory.
    #[test]
    fn the_recorded_vulkan_kinds_are_the_backends() {
        let only = |reports: Reports| reports.vulkan.into_iter().next().unwrap();
        let [ryzen_igpu, rtx4070]: [VulkanReport; 2] = fixtures::ryzen_igpu_and_rtx4070().vulkan.try_into().unwrap();
        for (report, recorded) in [
            (only(fixtures::rtx3090()), fixtures::RTX3090_LAYOUT),
            (only(fixtures::gb10()), fixtures::GB10_LAYOUT),
            (fixtures::strix_halo_linux_vulkan(), fixtures::RADV_LAYOUT),
            (only(fixtures::strix_halo_windows()), fixtures::STRIX_HALO_WINDOWS_LAYOUT),
            (only(fixtures::radeon_780m_windows()), fixtures::RADEON_780M_WINDOWS_LAYOUT),
            (only(fixtures::ryzen_7530u_windows()), fixtures::RADEON_780M_WINDOWS_LAYOUT),
            (only(fixtures::lunar_lake()), fixtures::LUNAR_LAKE_LAYOUT),
            (only(fixtures::arrow_lake_linux()), fixtures::ARROW_LAKE_ANV_LAYOUT),
            (ryzen_igpu, fixtures::RADV_LAYOUT),
            (rtx4070, fixtures::RTX4070_LAYOUT),
            (only(fixtures::a10_8q()), fixtures::A10_8Q_LAYOUT),
            (only(fixtures::adreno_x2_90_windows()), fixtures::ADRENO_X2_90_LAYOUT),
        ] {
            let layout = layout(&report, recorded);
            assert_eq!(layout_kinds(&layout), report.kinds, "{}", report.name);
        }
    }

    #[test]
    fn heaps_report_physical_sizes_without_freezing_discovery_budgets() {
        let layout = MemoryLayout {
            heaps: vec![
                MemoryHeap { bytes: 9_126_805_504, device_local: true },
                MemoryHeap { bytes: 16 << 30, device_local: false },
                MemoryHeap { bytes: 256 << 20, device_local: true },
            ],
            types: Vec::new(),
        };
        let reported = super::heaps(&layout);
        assert_eq!(reported.len(), 3);
        assert_eq!((reported[0].bytes, reported[0].device_local), (9_126_805_504, true));
        assert_eq!((reported[1].bytes, reported[1].device_local), (16 << 30, false));
        assert_eq!((reported[2].bytes, reported[2].device_local), (256 << 20, true));
    }
}

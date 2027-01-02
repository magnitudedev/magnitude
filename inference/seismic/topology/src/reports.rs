//! What the backend crates and the OS report of the machine, and the rules
//! that turn those reports into a topology revision.
//!
//! [`build`] applies the placement and grant rules to the reports
//! (`seismic-discovery` gathers them). The rules branch only on what the
//! reports state (whether a device's memory is the host's, its heaps, the
//! dedicated memory the OS reports for its adapter, the capabilities its
//! backend requires), never on a vendor, driver or model.
//!
//! Whose memory a device's is, `build` decides once per physical device from
//! every backend's report of it ([`device_memory`]); every executor of the
//! device then places by that one decision.

use crate::kind::{KindMemory, KindReport};
use crate::model::{
    AllocationLimit, Availability, Builder, CacheSize, DeviceMemory, DeviceTopology, Diagnostic,
    ExecutorBuilder, ExecutorKind, ExecutorReport, Grant, GrantKind, GrantSource, Host,
    InterconnectKind, Limits, NativeAllocations, OwnKind, OwnPath, PhysicalDeviceId,
    PhysicalIdentity, Reported, ReportedBy, Revision, StoreId, StoreKind, VolumeId,
};
use crate::placement::{is_usable_unified_heap, is_window, place, Contract};
use crate::processors::{HostNode, Processors};
use crate::selector::ExecutorSelector;
use crate::system::SystemIdentity;
use std::collections::HashMap;
use std::path::PathBuf;

/// Everything discovery reads, before the rules apply.
#[derive(Debug)]
pub struct Reports {
    /// Host RAM capacity.
    pub host: Reported<u64>,
    /// Human-readable CPU brand string.
    pub cpu_model: String,
    /// The OS build: the CPU's and Metal's driver.
    pub os_build: String,
    /// The host's page: what the host's allocations, the CPU's and Metal's,
    /// round each one's bytes up to.
    pub page: u64,
    /// Host CPU topology, memory nodes, and process thread quota.
    pub processors: Processors,
    /// Firmware / enclosure identity.
    pub system: SystemIdentity,
    pub cpu: CpuReport,
    pub metal: Vec<MetalReport>,
    pub cuda: Vec<CudaReport>,
    pub vulkan: Vec<VulkanReport>,
    /// The OS's display adapters (DXGI); empty where the OS has no adapter
    /// interface.
    pub adapters: Vec<AdapterReport>,
    pub volumes: Vec<VolumeReport>,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug)]
pub struct CpuReport {
    pub name: String,
    /// The CPU as the OS reports it: model, instruction set and caches.
    pub identity: String,
    /// Its last-level cache size and whether it is the full LLC before RAM.
    pub cache: CacheSize,
    pub availability: Availability,
    pub max_allocation: u64,
    /// Its one kind, which every contract is allocated in.
    pub kind: KindReport,
    /// Hardware properties queried from the host, when reported.
    pub properties: Option<seismic_lang::device::DeviceProperties>,
}

#[derive(Debug)]
pub struct MetalReport {
    pub registry_id: u64,
    pub name: String,
    /// `MTLDevice.hasUnifiedMemory`: its memory is the host's.
    pub unified: bool,
    /// What the backend's kernels require: a compiler accepting one of the
    /// language versions it emits (`seismic_metal::profile::MetalProbeAnswers::language`).
    pub admission: Result<(), String>,
    /// `seismic_metal::profile::MetalProbeAnswers::forms_tensor_operations`, for a device the
    /// backend admits.
    pub tensor_operations: bool,
    /// `recommendedMaxWorkingSetSize`: on a unified device the share of
    /// host RAM it may take, on one whose memory is its own that memory.
    pub working_set: u64,
    pub max_allocation: u64,
    /// Its kinds: shared storage, and on a device whose memory is its own
    /// private storage too (`seismic_metal::topology::kinds`).
    pub kinds: Vec<KindReport>,
    /// Hardware properties queried from the Metal device, when reported.
    pub properties: Option<seismic_lang::device::DeviceProperties>,
}

#[derive(Debug)]
pub struct CudaReport {
    pub uuid: [u8; 16],
    /// `cuDeviceGetLuid`, where the driver reports one (WDDM): what matches
    /// the device to the dedicated memory the OS reports for its adapter.
    pub luid: Option<[u8; 8]>,
    pub name: String,
    /// `cuDriverGetVersion`.
    pub driver: String,
    /// The compute-capability and driver floors of the backend's kernels.
    pub admission: Result<(), String>,
    /// `cuDeviceTotalMem`.
    pub total: u64,
    pub max_allocation: u64,
    /// What one allocation of its device memory's size is rounded up to:
    /// `cuMemGetAllocationGranularity` (recommended) where the device
    /// supports virtual memory management, `cuMemAlloc`'s page where not.
    pub allocation_granularity: u64,
    /// `CU_DEVICE_ATTRIBUTE_INTEGRATED`, which describes the device.
    pub integrated: bool,
    /// Whether large compute-heavy prefill runs should bypass CUDA graph
    /// replay and execute as direct stream launches (`sm_121` / GB10).
    pub prefers_direct_prefill: bool,
    /// `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE`; none where it reads zero.
    pub l2: Option<u64>,
    /// The host NUMA memory node this device is attached to.
    pub host_node: HostNode,
    pub memory: CudaMemory,
    /// The kinds it allocates.
    pub kinds: Vec<KindReport>,
    /// Hardware properties queried from the CUDA device, when reported.
    pub properties: Option<seismic_lang::device::DeviceProperties>,
    /// Peer-to-peer capabilities to other discovered CUDA devices, queried via
    /// `cuDeviceCanAccessPeer` and `cuDeviceGetP2PAttribute`.
    pub peers: Vec<CudaPeerReport>,
}

/// Peer-to-peer capability from one CUDA device to `peer_uuid`, as reported
/// by `cuDeviceCanAccessPeer` and `cuDeviceGetP2PAttribute`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaPeerReport {
    /// Target peer device UUID (`cuDeviceGetUuid_v2`).
    pub peer_uuid: [u8; 16],
    /// `cuDeviceCanAccessPeer != 0`.
    pub can_access_peer: bool,
    /// `CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED != 0`.
    pub native_atomic_supported: bool,
    /// `CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK`, when reported.
    pub performance_rank: Option<i32>,
    /// `CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED != 0`.
    pub cuda_array_access_supported: bool,
}

impl CudaPeerReport {
    /// Classify the physical interconnect fabric from standard CUDA driver
    /// P2P capability queries without vendor/model hardcoding.
    pub fn interconnect_kind(&self) -> InterconnectKind {
        if !self.can_access_peer {
            InterconnectKind::HostStaged
        } else if self.native_atomic_supported {
            InterconnectKind::NvLink
        } else {
            InterconnectKind::PcieP2p
        }
    }
}

/// Whose memory a CUDA device reports its memory is.
#[derive(Debug)]
pub enum CudaMemory {
    /// The host's: an integrated device (`CU_DEVICE_ATTRIBUTE_INTEGRATED`),
    /// or one whose memory is an OS NUMA node
    /// (`CU_DEVICE_ATTRIBUTE_NUMA_CONFIG`).
    Host,
    /// Its own, of which the device lets this process use `usable`.
    Own { usable: Result<u64, String> },
}

#[derive(Debug)]
pub struct VulkanReport {
    pub uuid: [u8; 16],
    /// Its device type, which describes it.
    pub kind: ExecutorKind,
    /// Whether its memory is the host's, as its device type states it
    /// (`seismic_vulkan::DeviceType::memory_is_host`); none for a type that
    /// states neither.
    pub memory_is_host: Option<bool>,
    pub name: String,
    /// The device floor: `Err` names the first missing item.
    pub floor: Result<(), String>,
    /// `VkDriverId` and the driver version.
    pub driver: String,
    pub max_allocation: u64,
    /// The least bytes of each of its memory objects: its heaps over
    /// `maxMemoryAllocationCount`; why it has none (it allows no memory
    /// object), which leaves the device unavailable.
    pub least_object: Result<u64, String>,
    /// The host NUMA memory node this device is attached to.
    pub host_node: HostNode,
    pub memory: VulkanMemory,
    /// The kinds it allocates: its memory types, each on its heap, and
    /// imported host pages where it imports them.
    pub kinds: Vec<KindReport>,
    /// Hardware properties queried from the Vulkan device, when reported.
    pub properties: Option<seismic_lang::device::DeviceProperties>,
    /// Whether the device exposes a second queue (`side_family`) for async
    /// transfers / fill DMA beside its compute queue.
    pub has_side_queue: bool,
}

impl VulkanReport {
    /// The persistent executor [`crate::Identity`] that [`build`] assigns to this
    /// Vulkan report (`PhysicalIdentity::Host` for software CPU devices,
    /// `PhysicalIdentity::Uuid` for GPUs).
    pub fn executor_identity(&self, host_identity: &str) -> crate::Identity {
        let physical = if self.kind == ExecutorKind::Cpu {
            PhysicalIdentity::Host {
                machine: host_identity.to_owned(),
            }
        } else {
            PhysicalIdentity::Uuid(self.uuid)
        };
        crate::Identity {
            physical,
            backend: crate::BackendName::Vulkan,
            driver: self.driver.clone(),
        }
    }
}

/// A Vulkan device's memory as the backend reports it.
#[derive(Debug)]
pub struct VulkanMemory {
    /// `VkPhysicalDeviceIDProperties::deviceLUID`, when valid: what matches
    /// the device to the dedicated memory the OS reports for its adapter.
    pub luid: Option<[u8; 8]>,
    pub heaps: Vec<VulkanHeap>,
    /// Structural DRM memory limits read from Linux sysfs (`mem_info_vram_total`
    /// and `mem_info_gtt_total`), when reported by the kernel driver (e.g.
    /// `amdgpu` APUs). Static kernel/BIOS ceilings, never transient live
    /// cross-process dips (#382, #492).
    pub drm: Option<DrmMemory>,
}

/// Structural GPU memory limits reported by the Linux DRM kernel driver in
/// sysfs (`mem_info_vram_total`, `mem_info_gtt_total`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrmMemory {
    /// Dedicated / BIOS-carved VRAM (`mem_info_vram_total`), excluded from
    /// Linux `/proc/meminfo` `MemTotal`.
    pub vram_total: u64,
    /// Host-backed GTT aperture ceiling (`mem_info_gtt_total`, bounded by
    /// `ttm.pages_limit` / `amdgpu.gttsize`).
    pub gtt_total: u64,
}

#[derive(Debug)]
pub struct VulkanHeap {
    pub bytes: u64,
    /// `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`.
    pub device_local: bool,
}

/// One display adapter as the OS reports it.
#[derive(Debug)]
pub struct AdapterReport {
    /// The adapter's LUID, in `LUID` memory layout.
    pub luid: [u8; 8],
    /// Memory the OS reports as dedicated to the adapter, which it does not
    /// manage.
    pub dedicated: u64,
    /// Shared system memory WDDM permits the adapter to map
    /// (`DXGI_ADAPTER_DESC1::SharedSystemMemory`), typically 50% of RAM.
    pub shared: u64,
}

#[derive(Debug)]
pub struct VolumeReport {
    pub path: PathBuf,
    pub id: VolumeId,
    pub size: Reported<u64>,
}

fn availability(admission: Result<(), String>) -> Availability {
    match admission {
        Ok(()) => Availability::Available,
        Err(reason) => Availability::Unavailable { reason },
    }
}

/// Whether the memory of the GPU of `uuid` is the host's, as each of its
/// views that states it reports it.
fn stated_memory(reports: &Reports, uuid: [u8; 16]) -> Vec<bool> {
    reports
        .cuda
        .iter()
        .filter(|cuda| cuda.uuid == uuid)
        .map(|cuda| matches!(cuda.memory, CudaMemory::Host))
        .chain(
            reports
                .vulkan
                .iter()
                .filter(|vulkan| vulkan.uuid == uuid)
                .filter_map(|vulkan| vulkan.memory_is_host),
        )
        .collect()
}

/// Whose memory the GPU of `uuid` is, from every report that states it: the
/// host's or its own when they all agree, undecided when they disagree or
/// none states it.
fn device_memory(reports: &Reports, uuid: [u8; 16]) -> DeviceMemory {
    let stated = stated_memory(reports, uuid);
    match stated.first() {
        Some(&host) if stated.iter().all(|&each| each == host) => {
            if host {
                DeviceMemory::Host
            } else {
                DeviceMemory::Own
            }
        }
        _ => DeviceMemory::Undecided,
    }
}

/// The cache of the GPU of `uuid`, as its CUDA view reports it:
/// Vulkan reports no cache size, so a device without a CUDA view gets
/// [`CacheSize::UNREPORTED`].
fn device_cache(reports: &Reports, uuid: [u8; 16]) -> CacheSize {
    reports
        .cuda
        .iter()
        .filter(|cuda| cuda.uuid == uuid)
        .find_map(|cuda| cuda.l2)
        .map_or(CacheSize::UNREPORTED, |bytes| CacheSize {
            bytes,
            is_last_level: false,
        })
}

/// The host NUMA memory node of the GPU of `uuid`, as any of its views reports it.
fn device_host_node(reports: &Reports, uuid: [u8; 16]) -> HostNode {
    reports
        .cuda
        .iter()
        .filter(|cuda| cuda.uuid == uuid)
        .map(|cuda| cuda.host_node)
        .chain(
            reports
                .vulkan
                .iter()
                .filter(|vulkan| vulkan.uuid == uuid)
                .map(|vulkan| vulkan.host_node),
        )
        .find(|node| !matches!(node, HostNode::Any))
        .unwrap_or(HostNode::Any)
}

/// The OS adapter LUID of the GPU of `uuid`, as any of its views reports it.
fn adapter_luid(reports: &Reports, uuid: [u8; 16]) -> Option<[u8; 8]> {
    reports
        .vulkan
        .iter()
        .filter(|vulkan| vulkan.uuid == uuid)
        .find_map(|vulkan| vulkan.memory.luid)
        .or_else(|| {
            reports
                .cuda
                .iter()
                .filter(|cuda| cuda.uuid == uuid)
                .find_map(|cuda| cuda.luid)
        })
}

/// Why an executor of the GPU of `uuid`, whose memory is undecided, cannot
/// run: its views state its memory differently, or none states it.
fn undecided(reports: &Reports, uuid: [u8; 16]) -> String {
    if stated_memory(reports, uuid).is_empty() {
        "no backend reports whether its memory is the host's or its own".to_owned()
    } else {
        "its backends report its memory differently: as the host's and as its own".to_owned()
    }
}

impl Reports {
    /// The persistent machine identity [`build`] assigns to
    /// [`PhysicalIdentity::Host`].
    pub fn host_identity(&self) -> String {
        format!("{};ram={}", self.cpu.identity, self.host.value)
    }
}

/// The revision `revision` of the machine `reports` describe.
pub fn build(revision: Revision, reports: &Reports) -> DeviceTopology {
    let host_info = Host {
        identity: reports.host_identity(),
        cpu_model: reports.cpu_model.clone(),
        os_build: reports.os_build.clone(),
        page_bytes: reports.page,
        processors: reports.processors.clone(),
        system: reports.system.clone(),
    };
    let mut builder = Builder::new(revision, host_info, reports.cpu.cache, reports.host);
    let host = builder.host();
    let host_ram = builder.host_ram();

    // Physical devices, by the identity their drivers share (a GPU's device
    // UUID, which its CUDA and Vulkan views report alike), each with whose
    // memory it is. A software Vulkan device (lavapipe) is no device of its
    // own: it runs on the host's CPU, and is an executor of the host.
    for metal in &reports.metal {
        let memory = if metal.unified {
            DeviceMemory::Host
        } else {
            DeviceMemory::Own
        };
        builder.physical(
            PhysicalIdentity::Registry(metal.registry_id),
            memory,
            CacheSize::UNREPORTED,
            HostNode::Any,
        );
    }
    for uuid in reports.cuda.iter().map(|cuda| cuda.uuid).chain(
        reports
            .vulkan
            .iter()
            .filter(|vulkan| vulkan.kind != ExecutorKind::Cpu)
            .map(|vulkan| vulkan.uuid),
    ) {
        builder.physical(
            PhysicalIdentity::Uuid(uuid),
            device_memory(reports, uuid),
            device_cache(reports, uuid),
            device_host_node(reports, uuid),
        );
    }

    // Each GPU's own memory. A device whose memory is its own has its
    // device-local memory, as each report states it, of which the smallest
    // report is the store's capacity; a device whose memory is the host's
    // has the dedicated memory the OS reports for its adapter.
    let mut own: Vec<(PhysicalIdentity, Reported<u64>)> = Vec::new();
    for metal in reports.metal.iter().filter(|metal| !metal.unified) {
        own.push((
            PhysicalIdentity::Registry(metal.registry_id),
            Reported::new(metal.working_set, ReportedBy::MetalRecommendedWorkingSet),
        ));
    }
    for cuda in &reports.cuda {
        if device_memory(reports, cuda.uuid) == DeviceMemory::Own {
            own.push((
                PhysicalIdentity::Uuid(cuda.uuid),
                Reported::new(cuda.total, ReportedBy::CudaTotalMemory),
            ));
        }
    }
    for vulkan in &reports.vulkan {
        if device_memory(reports, vulkan.uuid) != DeviceMemory::Own {
            continue;
        }
        let mut heaps = Vec::new();
        for id in place(&vulkan.kinds, false, Contract::DeviceOnly) {
            if let KindMemory::Heap { index, device_local: true, bytes } = reported_kind(&vulkan.kinds, id).memory {
                if !heaps.contains(&(index, bytes)) {
                    heaps.push((index, bytes));
                }
            }
        }
        let local = heaps.iter().map(|&(_, bytes)| bytes).reduce(|total, bytes| total + bytes);
        if let Some(bytes) = local {
            own.push((
                PhysicalIdentity::Uuid(vulkan.uuid),
                Reported::new(bytes, ReportedBy::VulkanHeap),
            ));
        }
    }
    let devices = builder.topology().physical_devices().to_vec();
    for device in devices {
        let capacity = match (device.memory(), device.identity()) {
            (DeviceMemory::Host, PhysicalIdentity::Uuid(uuid)) => {
                dedicated(&reports.adapters, adapter_luid(reports, *uuid))
                    .map(|bytes| Reported::new(bytes, ReportedBy::DxgiDedicatedMemory))
                    .or_else(|| {
                        drm_vram_total(reports, *uuid)
                            .map(|bytes| Reported::new(bytes, ReportedBy::LinuxDrmVramTotal))
                    })
            }
            (DeviceMemory::Own, identity) => own
                .iter()
                .filter(|(of, _)| of == identity)
                .map(|(_, reported)| *reported)
                .min_by_key(|reported| reported.value),
            _ => None,
        };
        if let Some(capacity) = capacity {
            builder.store(StoreKind::DeviceMemory(device.id()), capacity);
        }
    }

    for volume in &reports.volumes {
        let kind = StoreKind::Volume(volume.id.clone());
        let store = match builder.find_store(&kind) {
            Some(store) => store,
            None => builder.store(kind, volume.size),
        };
        builder.serve(volume.path.clone(), store);
    }

    // CPU: both kinds on host RAM, ungranted.
    let (cpu, cpu_available) = {
        let placements = match &reports.cpu.availability {
            Availability::Available => {
                plan_placements(std::slice::from_ref(&reports.cpu.kind), true)
            }
            Availability::Unavailable { reason } => Err(reason.clone()),
        };
        let cpu_availability = availability(placements.as_ref().map(|_| ()).map_err(Clone::clone));
        let is_available = cpu_availability == Availability::Available;
        let mut executor = builder.executor(ExecutorReport {
            physical: host,
            selector: ExecutorSelector::HostCpu,
            kind: ExecutorKind::Cpu,
            name: reports.cpu.name.clone(),
            availability: cpu_availability,
            driver: reports.os_build.clone(),
            limits: Limits {
                max_allocation: AllocationLimit::AddressSpace(reports.cpu.max_allocation),
                allocations: Ok(NativeAllocations {
                    least: 0,
                    granularity: reports.page,
                    max_allocation: reports.cpu.max_allocation,
                    target_pool_objects: 0,
                }),
            },
            tensor_operations: false,
            prefers_direct_prefill: false,
            has_side_queue: false,
            wddm: crate::WddmMode::None,
            properties: reports.cpu.properties,
        });
        if let Ok(placements) = placements {
            let path = executor.ungranted(host_ram);
            place_kinds(
                &mut executor,
                std::slice::from_ref(&reports.cpu.kind),
                &placements,
                |executor, kind| executor.kind(kind, &[path]),
            );
        }
        (executor.id(), is_available)
    };

    // Metal: a device whose memory is the host's places as every such
    // device does, under its recommended working set; one whose memory is
    // its own (an Intel Mac's discrete AMD GPU) places as every such device
    // does, its own kinds in that memory under the working set, which Metal
    // reports as its size, and its shared kind in host RAM.
    for metal in &reports.metal {
        let physical = builder.device(&PhysicalIdentity::Registry(metal.registry_id));
        let own = own_memory(&builder, physical);
        let placements = metal
            .admission
            .clone()
            .and_then(|()| plan_placements(&metal.kinds, metal.unified));
        let mut executor = builder.executor(ExecutorReport {
            physical,
            selector: ExecutorSelector::Metal {
                registry_id: metal.registry_id,
            },
            kind: if metal.unified {
                ExecutorKind::IntegratedGpu
            } else {
                ExecutorKind::DiscreteGpu
            },
            name: metal.name.clone(),
            availability: availability(placements.as_ref().map(|_| ()).map_err(Clone::clone)),
            driver: reports.os_build.clone(),
            limits: Limits {
                max_allocation: AllocationLimit::Device {
                    bytes: metal.max_allocation,
                    by: ReportedBy::MetalMaxBufferLength,
                },
                // Its buffers are mappings of whole host pages.
                allocations: Ok(NativeAllocations {
                    least: 0,
                    granularity: reports.page,
                    max_allocation: metal.max_allocation,
                    target_pool_objects: 0,
                }),
            },
            tensor_operations: metal.tensor_operations,
            prefers_direct_prefill: false,
            has_side_queue: false,
            wddm: crate::WddmMode::None,
            properties: metal.properties,
        });
        let Ok(placements) = placements else {
            continue;
        };
        let working_set = Reported::new(metal.working_set, ReportedBy::MetalRecommendedWorkingSet);
        let status = Some(GrantSource::MetalWorkingSet { registry_id: metal.registry_id, before: 0 });
        let paths = match metal.unified {
            true => KindPaths::Alike(vec![executor.granted(
                host_ram,
                Grant { bytes: working_set, kind: GrantKind::Wired },
                status,
            )]),
            false => KindPaths::Own {
                device: executor.granted(
                    own.expect("a Metal device whose memory is its own has a store").0,
                    Grant { bytes: working_set, kind: GrantKind::DeviceUnopened },
                    status,
                ),
                host: executor.ungranted(host_ram),
            },
        };
        place_kinds(&mut executor, &metal.kinds, &placements, |executor, kind| {
            executor.kind(kind, &paths.along(kind))
        });
    }

    // CUDA: a device whose memory is its own places device storage on it
    // under its usable memory and upload storage on host RAM (pinned),
    // ungranted; one whose memory is the host's places as every such device
    // does, under its total.
    for cuda in &reports.cuda {
        let memory = device_memory(reports, cuda.uuid);
        let physical = builder.device(&PhysicalIdentity::Uuid(cuda.uuid));
        let own = own_memory(&builder, physical);
        // CUDA's own report is one of those the device's memory is decided
        // from, so a decided device's memory is the one CUDA reports.
        let placement = cuda.admission.clone().and_then(|()| {
            if memory == DeviceMemory::Undecided {
                return Err(undecided(reports, cuda.uuid));
            }
            let usable = match &cuda.memory {
                CudaMemory::Host => None,
                CudaMemory::Own { usable: Ok(usable) } => Some(*usable),
                CudaMemory::Own { usable: Err(error) } => {
                    return Err(format!("its CUDA context could not be created: {error}"));
                }
            };
            let contracts = plan_placements(&cuda.kinds, memory == DeviceMemory::Host)?;
            Ok((usable, contracts))
        });
        let mut executor = builder.executor(ExecutorReport {
            physical,
            selector: ExecutorSelector::Cuda { uuid: cuda.uuid },
            kind: if cuda.integrated {
                ExecutorKind::IntegratedGpu
            } else {
                ExecutorKind::DiscreteGpu
            },
            name: cuda.name.clone(),
            availability: availability(placement.as_ref().map(|_| ()).map_err(Clone::clone)),
            driver: cuda.driver.clone(),
            limits: Limits {
                max_allocation: AllocationLimit::Device {
                    bytes: cuda.max_allocation,
                    by: ReportedBy::CudaTotalMemory,
                },
                allocations: Ok(NativeAllocations {
                    least: 0,
                    granularity: cuda.allocation_granularity,
                    max_allocation: cuda.max_allocation,
                    target_pool_objects: 0,
                }),
            },
            tensor_operations: false,
            prefers_direct_prefill: cuda.prefers_direct_prefill,
            has_side_queue: true,
            wddm: wddm_mode(cuda.luid, &reports.adapters),
            properties: cuda.properties,
        });
        let Ok((usable, contracts)) = placement else {
            continue;
        };
        let paths = match usable {
            None => KindPaths::Alike(host_class_paths(
                &mut executor,
                own,
                host_ram,
                Reported::new(cuda.total, ReportedBy::CudaTotalMemory),
                ReportedBy::CudaTotalBeyondDedicated,
                GrantKind::HostLimit,
                // What is left of these grants only the opened executor
                // knows (`RuntimeStatus`).
                |_| None,
            )),
            Some(usable) => {
                // Static `DeviceTopology` capacity stays equal to physical
                // usable VRAM (`CudaUsableMemory`) so a momentary dip at
                // discovery time never permanently caps usable VRAM (#382).
                // On Windows WDDM (`cuda.luid` matched to a DXGI adapter),
                // attach a live `GrantSource::DxgiLocalBudget` so status
                // readings enforce WDDM's per-process local VRAM budget
                // dynamically at runtime.
                let status = cuda
                    .luid
                    .filter(|luid| reports.adapters.iter().any(|adapter| adapter.luid == *luid))
                    .map(|luid| GrantSource::DxgiLocalBudget { luid });
                // On Windows WDDM (`cuda.luid` matched to a DXGI adapter with
                // `SharedSystemMemory > 0`), bound the discrete `HostRam`
                // access path (`Contract::Shared`/`Upload`/`Words`) by WDDM's
                // static `SharedSystemMemory` ceiling and attach a live
                // `GrantSource::DxgiNonLocalBudget` so static assessment, live
                // preview, and runtime enforcement share the same non-local
                // aperture ceiling. Non-WDDM CUDA (Linux, Windows TCC) stays
                // ungranted.
                let host = match cuda.luid.and_then(|luid| {
                    shared_system_memory(&reports.adapters, Some(luid)).map(|shared| (luid, shared))
                }) {
                    Some((luid, shared)) => executor.granted(
                        host_ram,
                        Grant {
                            bytes: Reported::new(shared, ReportedBy::DxgiSharedSystemMemory),
                            kind: GrantKind::DiscreteHostAperture,
                        },
                        Some(GrantSource::DxgiNonLocalBudget { luid }),
                    ),
                    None => executor.ungranted(host_ram),
                };
                KindPaths::Own {
                    device: executor.granted(
                        own.expect("a CUDA device whose memory is its own has a store")
                            .0,
                        Grant {
                            bytes: Reported::new(usable, ReportedBy::CudaUsableMemory),
                            kind: GrantKind::DeviceOpened,
                        },
                        status,
                    ),
                    host,
                }
            }
        };
        place_kinds(
            &mut executor,
            &cuda.kinds,
            &contracts,
            |executor, kind| executor.kind(kind, &paths.along(kind)),
        );
    }

    for vulkan in &reports.vulkan {
        let memory = device_memory(reports, vulkan.uuid);
        let physical = if vulkan.kind == ExecutorKind::Cpu {
            host
        } else {
            builder.device(&PhysicalIdentity::Uuid(vulkan.uuid))
        };
        let own = own_memory(&builder, physical);
        let heaps = &vulkan.memory;
        // A device without a least memory object or a complete placement
        // across every contract is unavailable for it.
        let placement = vulkan
            .floor
            .clone()
            .and(vulkan.least_object.clone().map(drop))
            .and_then(|()| {
                let decided = match memory {
                    DeviceMemory::Host => Decided::Host,
                    DeviceMemory::Own => Decided::Own,
                    DeviceMemory::Undecided => return Err(undecided(reports, vulkan.uuid)),
                };
                let contracts =
                    plan_placements(&vulkan.kinds, matches!(decided, Decided::Host))?;
                Ok((decided, contracts))
            });
        let wddm = if vulkan.kind == ExecutorKind::Cpu {
            crate::WddmMode::None
        } else {
            wddm_mode(vulkan.memory.luid, &reports.adapters)
        };
        let mut executor = builder.executor(ExecutorReport {
            physical,
            selector: ExecutorSelector::Vulkan { uuid: vulkan.uuid },
            kind: vulkan.kind,
            name: vulkan.name.clone(),
            availability: availability(placement.as_ref().map(|_| ()).map_err(Clone::clone)),
            driver: vulkan.driver.clone(),
            limits: Limits {
                max_allocation: AllocationLimit::Device {
                    bytes: vulkan.max_allocation,
                    by: ReportedBy::VulkanMaxAllocation,
                },
                allocations: vulkan.least_object.clone().map(|least| NativeAllocations {
                    least,
                    granularity: 1,
                    max_allocation: vulkan.max_allocation,
                    target_pool_objects: if wddm.is_native() {
                        crate::WDDM_TARGET_POOL_OBJECTS
                    } else {
                        0
                    },
                }),
            },
            tensor_operations: false,
            prefers_direct_prefill: false,
            has_side_queue: vulkan.has_side_queue,
            wddm,
            properties: vulkan.properties,
        });
        let Ok((decided, contracts)) = placement else {
            continue;
        };
        // A device whose memory is the host's: its heaps together state one
        // total, split across heaps only as a presentation; the heaps'
        // live budget is attributed along the placement, which every kind is
        // charged along. A device whose memory is its own: one access path
        // per non-window device-local heap its kinds lie on, to its own memory,
        // granted the heap's size; one to host RAM, ungranted, for every kind
        // on a host heap, on a small BAR window (<= WINDOW_BYTES), and for
        // imported host pages.
        let alike = match decided {
            Decided::Host => {
                let included = (0..heaps.heaps.len())
                    .filter(|&index| is_usable_unified_heap(&vulkan.kinds, index))
                    .collect::<Vec<_>>();
                let raw_total = included
                    .iter()
                    .map(|&index| heaps.heaps[index].bytes)
                    .sum::<u64>();
                let bounded_total = match heaps.drm {
                    Some(drm) if drm.vram_total > 0 || drm.gtt_total > 0 => {
                        raw_total.min(drm.vram_total.saturating_add(drm.gtt_total))
                    }
                    _ => raw_total,
                };
                let bounded_total = match wddm_unified_memory_cap(
                    &reports.adapters,
                    heaps.luid,
                    reports.host.value,
                ) {
                    Some(wddm_cap) => bounded_total.min(wddm_cap),
                    None => bounded_total,
                };
                let total = Reported::new(bounded_total, ReportedBy::VulkanHeaps);
                Some(host_class_paths(
                    &mut executor,
                    own,
                    host_ram,
                    total,
                    ReportedBy::VulkanHeapsBeyondDedicated,
                    GrantKind::HostBudget,
                    |before| {
                        Some(GrantSource::VulkanHeaps {
                            uuid: vulkan.uuid,
                            heaps: included.clone(),
                            before,
                        })
                    },
                ))
            }
            Decided::Own => None,
        };
        let mut local: HashMap<usize, OwnPath> = HashMap::new();
        let mut host_heaps: HashMap<usize, OwnPath> = HashMap::new();
        let dxgi_shared = shared_system_memory(&reports.adapters, vulkan.memory.luid);
        place_kinds(
            &mut executor,
            &vulkan.kinds,
            &contracts,
            |executor, kind| {
                let along = match (&alike, kind.memory) {
                    (Some(paths), _) => paths.clone(),
                    (None, KindMemory::Heap { index, device_local: true, bytes })
                        if !is_window(kind) =>
                    {
                        vec![*local.entry(index).or_insert_with(|| {
                            executor.granted(
                                own.expect("a device-local heap is its own memory").0,
                                Grant {
                                    bytes: Reported::new(bytes, ReportedBy::VulkanHeap),
                                    kind: GrantKind::DeviceUnopened,
                                },
                                Some(GrantSource::VulkanHeaps {
                                    uuid: vulkan.uuid,
                                    heaps: vec![index],
                                    before: 0,
                                }),
                            )
                        })]
                    }
                    (None, KindMemory::Heap { index, device_local: false, bytes }) => {
                        let cap = dxgi_shared.map_or(bytes, |shared| bytes.min(shared));
                        vec![*host_heaps.entry(index).or_insert_with(|| {
                            executor.granted(
                                host_ram,
                                Grant {
                                    bytes: Reported::new(cap, ReportedBy::VulkanHeap),
                                    kind: GrantKind::DiscreteHostAperture,
                                },
                                Some(GrantSource::VulkanHeaps {
                                    uuid: vulkan.uuid,
                                    heaps: vec![index],
                                    before: 0,
                                }),
                            )
                        })]
                    }
                    (None, KindMemory::Heap { .. } | KindMemory::HostRam) => {
                        vec![executor.ungranted(host_ram)]
                    }
                    (None, KindMemory::DeviceMemory) => {
                        unreachable!("a Vulkan kind lies on a heap or in host RAM")
                    }
                };
                executor.kind(kind, &along)
            },
        );
    }

    // Transfer paths: each executor's copies between host RAM and the other
    // stores it reaches, the CPU's file reads from each volume, and pairwise
    // GPU-to-GPU transfers between discrete device-memory stores.
    let mut transfers: Vec<(StoreId, StoreId, crate::model::ExecutorId, Option<InterconnectKind>)> =
        Vec::new();
    let topology = builder.topology();
    for executor in topology.executors() {
        let mut reached: Vec<StoreId> = Vec::new();
        for path in topology.access_paths() {
            if path.executor() == executor.id()
                && path.store() != host_ram
                && !reached.contains(&path.store())
            {
                reached.push(path.store());
            }
        }
        for store in reached {
            transfers.push((host_ram, store, executor.id(), None));
            transfers.push((store, host_ram, executor.id(), None));
        }
    }
    if cpu_available {
        for store in topology.stores() {
            if let StoreKind::Volume(_) = store.kind() {
                transfers.push((store.id(), host_ram, cpu, None));
            }
        }
    }
    // Pairwise GPU-to-GPU transfer paths between available discrete GPU
    // executors owning distinct `DeviceMemory` stores on the same backend.
    let gpu_stores: Vec<(&crate::model::Executor, StoreId)> = topology
        .executors()
        .iter()
        .filter(|executor| *executor.availability() == Availability::Available)
        .filter_map(|executor| {
            let store = topology.stores().iter().find(|store| {
                matches!(store.kind(), StoreKind::DeviceMemory(physical) if *physical == executor.physical())
            })?;
            Some((executor, store.id()))
        })
        .collect();
    for &(src_exec, src_store) in &gpu_stores {
        for &(dst_exec, dst_store) in &gpu_stores {
            if src_store == dst_store || src_exec.backend() != dst_exec.backend() {
                continue;
            }
            let interconnect = match (src_exec.selector(), dst_exec.selector()) {
                (
                    ExecutorSelector::Cuda { uuid: src_uuid },
                    ExecutorSelector::Cuda { uuid: dst_uuid },
                ) => reports
                    .cuda
                    .iter()
                    .find(|cuda| cuda.uuid == src_uuid)
                    .and_then(|cuda| cuda.peers.iter().find(|peer| peer.peer_uuid == dst_uuid))
                    .map_or(InterconnectKind::HostStaged, CudaPeerReport::interconnect_kind),
                _ => InterconnectKind::HostStaged,
            };
            transfers.push((src_store, dst_store, src_exec.id(), Some(interconnect)));
        }
    }
    for (from, to, by, interconnect) in transfers {
        builder.transfer(from, to, by, interconnect);
    }

    for diagnostic in &reports.diagnostics {
        builder.diagnostic(diagnostic.clone());
    }
    builder.finish()
}

/// Whose memory a device's is, once decided.
#[derive(Clone, Copy)]
enum Decided {
    Host,
    Own,
}

/// The store of `physical`'s own memory and its capacity, when it has one.
fn own_memory(builder: &Builder, physical: PhysicalDeviceId) -> Option<(StoreId, Reported<u64>)> {
    let store = builder.find_store(&StoreKind::DeviceMemory(physical))?;
    let capacity = builder
        .topology()
        .store(store)
        .expect("a found store is of the revision")
        .capacity();
    Some((store, capacity))
}

/// The kind of `id` among a backend's `kinds`.
fn reported_kind(kinds: &[KindReport], id: u32) -> &KindReport {
    kinds
        .iter()
        .find(|kind| kind.id == id)
        .expect("the rule places only kinds a backend reports")
}

/// The paths a device's kinds are charged along: on a device whose memory
/// is the host's, alike, along the host-class paths ([`host_class_paths`]);
/// on one whose memory is its own, along the path of the memory a kind lies
/// in, its own (granted) or host RAM (ungranted).
enum KindPaths {
    Alike(Vec<OwnPath>),
    Own { device: OwnPath, host: OwnPath },
}

impl KindPaths {
    fn along(&self, kind: &KindReport) -> Vec<OwnPath> {
        match (self, kind.memory) {
            (Self::Alike(paths), _) => paths.clone(),
            (Self::Own { device, .. }, KindMemory::DeviceMemory) => vec![*device],
            (Self::Own { host, .. }, KindMemory::HostRam) => vec![*host],
            (Self::Own { .. }, memory) => panic!(
                "invariant violated: a kind of a device whose memory is its own lies in that memory or host RAM, not {memory:?}"
            ),
        }
    }
}

/// Compute each contract's placement among `kinds`, returning an
/// unavailability reason if any contract in [`Contract::ALL`] receives no
/// storage kind. Checked before marking an executor [`Availability::Available`]
/// so every available executor places every contract by construction.
fn plan_placements(
    kinds: &[KindReport],
    memory_is_host: bool,
) -> Result<[Vec<u32>; Contract::COUNT], String> {
    let mut placements = std::array::from_fn(|_| Vec::new());
    for contract in Contract::ALL {
        let placed = place(kinds, memory_is_host, contract);
        if placed.is_empty() {
            return Err(format!(
                "no reported storage kind satisfies the {contract:?} contract"
            ));
        }
        placements[contract as usize] = placed;
    }
    Ok(placements)
}

/// Apply pre-verified contract `placements` to `executor`: every kind placed
/// anywhere joins the executor by `add`, in the order the placements name
/// them, which is the order their paths are made in.
fn place_kinds(
    executor: &mut ExecutorBuilder<'_>,
    kinds: &[KindReport],
    placements: &[Vec<u32>; Contract::COUNT],
    mut add: impl FnMut(&mut ExecutorBuilder<'_>, &KindReport) -> OwnKind,
) {
    let mut added: Vec<(u32, OwnKind)> = Vec::new();
    for contract in Contract::ALL {
        let mut placed = Vec::new();
        for &id in &placements[contract as usize] {
            let own = match added.iter().find(|(kind, _)| *kind == id) {
                Some((_, own)) => *own,
                None => {
                    let own = add(executor, reported_kind(kinds, id));
                    added.push((id, own));
                    own
                }
            };
            placed.push(own);
        }
        executor.place(contract, &placed);
    }
}

/// The access paths of an executor of a device whose memory is the host's,
/// which every kind of it is charged along: its own memory `own` (the store
/// of the dedicated memory the OS reports for its adapter, and that
/// memory's size), where it has some, under the lesser of it and the
/// executor's `total`, then host RAM under what `total` leaves beyond it
/// (`beyond`). `status` names each path's live grant source from the bytes
/// placed ahead of it.
fn host_class_paths(
    executor: &mut ExecutorBuilder<'_>,
    own: Option<(StoreId, Reported<u64>)>,
    host_ram: StoreId,
    total: Reported<u64>,
    beyond: ReportedBy,
    kind: GrantKind,
    status: impl Fn(u64) -> Option<GrantSource>,
) -> Vec<OwnPath> {
    let mut paths = Vec::new();
    let mut before = 0;
    let mut grant =
        |executor: &mut ExecutorBuilder<'_>, store: StoreId, reported: Reported<u64>| {
            let path = executor.granted(store, Grant { bytes: reported, kind }, status(before));
            before += reported.value;
            paths.push(path);
        };
    match own {
        Some((store, dedicated)) => {
            grant(
                executor,
                store,
                if dedicated.value <= total.value {
                    dedicated
                } else {
                    total
                },
            );
            if total.value > dedicated.value {
                grant(
                    executor,
                    host_ram,
                    Reported::new(total.value - dedicated.value, beyond),
                );
            }
        }
        None => grant(executor, host_ram, total),
    }
    paths
}

/// Classify an executor's WDDM governance from its backend-reported adapter
/// LUID and the host's enumerated Windows DXGI adapters:
/// - `Native`: LUID matches a Windows DXGI adapter (native Windows WDDM).
/// - `Paravirtual`: LUID reported without a matched DXGI adapter (WSL2 `/dev/dxg`).
/// - `None`: no WDDM LUID (native Linux, macOS, Windows TCC).
fn wddm_mode(luid: Option<[u8; 8]>, adapters: &[AdapterReport]) -> crate::WddmMode {
    match luid {
        Some(luid) if adapters.iter().any(|adapter| adapter.luid == luid) => crate::WddmMode::Native,
        Some(_) => crate::WddmMode::Paravirtual,
        None => crate::WddmMode::None,
    }
}

/// The dedicated memory the OS reports for the adapter of `luid`, when it
/// reports some.
fn dedicated(adapters: &[AdapterReport], luid: Option<[u8; 8]>) -> Option<u64> {
    let luid = luid?;
    adapters
        .iter()
        .find(|adapter| adapter.luid == luid)
        .map(|adapter| adapter.dedicated)
        .filter(|bytes| *bytes > 0)
}

/// The shared system memory WDDM permits the adapter of `luid` to map
/// (`DXGI_ADAPTER_DESC1::SharedSystemMemory`), when non-zero.
fn shared_system_memory(adapters: &[AdapterReport], luid: Option<[u8; 8]>) -> Option<u64> {
    let luid = luid?;
    adapters
        .iter()
        .find(|adapter| adapter.luid == luid)
        .map(|adapter| adapter.shared)
        .filter(|bytes| *bytes > 0)
}

/// Static Windows WDDM ceiling for a unified (`DeviceMemory::Host`) GPU:
/// `adapter.dedicated + min(adapter.shared, host_total / 2)` when the matched
/// DXGI adapter reports non-zero `SharedSystemMemory`.
///
/// Preserves OS-unmanaged BIOS/VGM carve-outs (`adapter.dedicated`, e.g.
/// Strix Halo 96 GiB + 16 GiB = 112 GiB) while capping unified iGPU drivers
/// that advertise >50% `SharedSystemMemory` (such as Intel Core Ultra Series
/// 2/3 Lunar Lake / Arrow Lake / Panther Lake default 57% Shared GPU Memory
/// Override, where `igvk64.dll` / WDDM `dxgmms2.sys` hard-cliffs with
/// `VK_ERROR_DEVICE_LOST` at `50% RAM + dedicated` even while
/// `DXGI_ADAPTER_DESC1.SharedSystemMemory` and `VK_EXT_memory_budget` report
/// 57%).
fn wddm_unified_memory_cap(
    adapters: &[AdapterReport],
    luid: Option<[u8; 8]>,
    host_total: u64,
) -> Option<u64> {
    let luid = luid?;
    let adapter = adapters.iter().find(|adapter| adapter.luid == luid)?;
    if adapter.shared == 0 {
        return None;
    }
    Some(adapter.dedicated.saturating_add(adapter.shared.min(host_total / 2)))
}

/// The BIOS-carved VRAM (`mem_info_vram_total`) reported by the Linux DRM
/// driver for `uuid`, when non-zero.
fn drm_vram_total(reports: &Reports, uuid: [u8; 16]) -> Option<u64> {
    reports
        .vulkan
        .iter()
        .filter(|vulkan| vulkan.uuid == uuid)
        .find_map(|vulkan| vulkan.memory.drm)
        .map(|drm| drm.vram_total)
        .filter(|bytes| *bytes > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kind::{HostReads, Reach};
    use crate::placement::WINDOW_BYTES;

    #[test]
    fn vulkan_window_only_device_is_unavailable_without_panicking() {
        let mut reports = crate::fixtures::rtx3090_host();
        let uuid = [0x42; 16];
        reports.vulkan.push(VulkanReport {
            uuid,
            kind: ExecutorKind::DiscreteGpu,
            memory_is_host: Some(false),
            name: "Window-only discrete GPU".into(),
            floor: Ok(()),
            driver: "vulkan driver 1".into(),
            max_allocation: WINDOW_BYTES,
            least_object: Ok(4096),
            host_node: HostNode::Any,
            memory: VulkanMemory {
                luid: None,
                heaps: vec![VulkanHeap {
                    bytes: WINDOW_BYTES,
                    device_local: true,
                }],
                drm: None,
            },
            kinds: vec![KindReport {
                id: 0,
                name: "bar window".into(),
                reach: Reach::Mapped {
                    reads: HostReads::Uncached,
                },
                memory: KindMemory::Heap {
                    index: 0,
                    device_local: true,
                    bytes: WINDOW_BYTES,
                },
            }],
            properties: None,
            has_side_queue: false,
        });

        let topology = build(Revision::next(), &reports);
        crate::fixtures::assert_consistent(&topology);
        let executor = topology
            .resolve(ExecutorSelector::Vulkan { uuid })
            .expect("window-only Vulkan executor should be present");
        assert!(
            matches!(
                executor.availability(),
                Availability::Unavailable { reason } if reason.contains("DeviceOnly")
            ),
            "discrete GPU with no own heap must be Unavailable (not Available with empty DeviceOnly), got {:?}",
            executor.availability()
        );
        assert!(
            topology
                .stores()
                .iter()
                .all(|store| !matches!(store.kind(), StoreKind::DeviceMemory(id) if *id == executor.physical())),
            "a device whose only device-local heap is a BAR window has no own DeviceMemory store"
        );
        for contract in Contract::ALL {
            assert!(executor.paths(contract).is_empty());
        }
    }

    #[test]
    fn vulkan_discrete_bar_window_routes_window_heap_to_host_ram_without_panicking() {
        let mut reports = crate::fixtures::rtx3090_host();
        let uuid = [0x43; 16];
        let vram_bytes = 8 * crate::fixtures::GB;
        reports.vulkan.push(VulkanReport {
            uuid,
            kind: ExecutorKind::DiscreteGpu,
            memory_is_host: Some(false),
            name: "Discrete GPU with VRAM + BAR window".into(),
            floor: Ok(()),
            driver: "vulkan driver 1".into(),
            max_allocation: vram_bytes,
            least_object: Ok(4096),
            host_node: HostNode::Any,
            memory: VulkanMemory {
                luid: None,
                heaps: vec![
                    VulkanHeap {
                        bytes: vram_bytes,
                        device_local: true,
                    },
                    VulkanHeap {
                        bytes: WINDOW_BYTES,
                        device_local: true,
                    },
                ],
                drm: None,
            },
            kinds: vec![
                KindReport {
                    id: 0,
                    name: "device local".into(),
                    reach: Reach::Device,
                    memory: KindMemory::Heap {
                        index: 0,
                        device_local: true,
                        bytes: vram_bytes,
                    },
                },
                KindReport {
                    id: 1,
                    name: "bar window".into(),
                    reach: Reach::Mapped {
                        reads: HostReads::Uncached,
                    },
                    memory: KindMemory::Heap {
                        index: 1,
                        device_local: true,
                        bytes: WINDOW_BYTES,
                    },
                },
            ],
            properties: None,
            has_side_queue: false,
        });

        let topology = build(Revision::next(), &reports);
        crate::fixtures::assert_consistent(&topology);
        let executor = topology
            .resolve(ExecutorSelector::Vulkan { uuid })
            .expect("Vulkan executor should be present");
        assert_eq!(executor.availability(), &Availability::Available);
        let host_ram = topology.host_ram().id();
        for contract in [Contract::Upload, Contract::Shared, Contract::Words] {
            let paths = executor.paths(contract);
            assert_eq!(paths.len(), 1);
            let path = topology.access_path(paths[0]).expect("path belongs to topology");
            assert_eq!(path.store(), host_ram, "BAR window kind routes to host_ram for {contract:?}");
            assert!(path.grant().is_none(), "host_ram fallback path is ungranted");
        }
    }

    /// Issue #670: Qualcomm Adreno X2-90 exposes a protected-only `DEVICE_LOCAL`
    /// heap (`heap[1]`, type 8 `0x0021 = DEVICE_LOCAL | PROTECTED`) alongside
    /// its main unified heap (`heap[0]`). Heaps with no reported usable kinds
    /// must be excluded from both static `VulkanHeaps` capacity and live
    /// `GrantSource::VulkanHeaps` sampling, and must never be placed for any
    /// buffer contract.
    #[test]
    fn vulkan_unified_protected_only_heap_excluded_from_capacity_and_budget() {
        let reports = crate::fixtures::adreno_x2_90_windows();
        let topology = build(Revision::next(), &reports);
        crate::fixtures::assert_consistent(&topology);
        let uuid = crate::fixtures::uuid(crate::fixtures::ADRENO_X2_90_WINDOWS_UUID);
        let executor = topology
            .resolve(ExecutorSelector::Vulkan { uuid })
            .expect("Adreno X2-90 Vulkan executor should be present");
        assert_eq!(executor.availability(), &Availability::Available);

        // No protected or lazily-allocated memory type (e.g. type 8 on heap 1,
        // types 9..=10 on heap 2) may appear in any contract's placement.
        let placed_kinds: Vec<_> = topology
            .kinds()
            .iter()
            .filter(|kind| kind.executor() == executor.id())
            .collect();
        assert!(!placed_kinds.is_empty(), "Adreno X2-90 must place usable kinds");
        for kind in placed_kinds {
            assert_ne!(kind.native().id, 8, "protected memory type 8 must never be placed");
            assert!(
                matches!(kind.memory(), KindMemory::Heap { index: 0, .. }),
                "Adreno X2-90 must place only on usable heap 0, got {:?}",
                kind.memory()
            );
        }

        // Static VulkanHeaps grant sums ONLY usable heap 0, never protected heap 1 or heap 2.
        let heap0_bytes = crate::fixtures::ADRENO_X2_90_WINDOWS_HEAPS[0];
        let total_granted: u64 = topology
            .grant_sources()
            .filter(|(path, _, _)| path.executor() == executor.id())
            .map(|(_, bytes, source)| {
                match source {
                    GrantSource::VulkanHeaps { heaps, .. } => {
                        assert_eq!(
                            heaps,
                            &[0],
                            "live VulkanHeaps budget must track only usable heap 0, excluding protected heap 1 and unusable heap 2"
                        );
                    }
                    other => panic!("unexpected grant source on unified Vulkan device: {other:?}"),
                }
                bytes
            })
            .sum();
        assert_eq!(
            total_granted, heap0_bytes,
            "static grant must equal heap 0 alone (not heap 0 + protected heap 1 + heap 2)"
        );
    }

    #[test]
    fn vulkan_discrete_protected_only_heap_excluded_from_vram_capacity() {
        let mut reports = crate::fixtures::rtx3090_host();
        let uuid = [0x44; 16];
        let vram_bytes = 16 * crate::fixtures::GB;
        let protected_bytes = 2 * crate::fixtures::GB;
        let host_bytes = 32 * crate::fixtures::GB;
        reports.vulkan.push(VulkanReport {
            uuid,
            kind: ExecutorKind::DiscreteGpu,
            memory_is_host: Some(false),
            name: "Discrete GPU with protected heap".into(),
            floor: Ok(()),
            driver: "vulkan driver 1".into(),
            max_allocation: vram_bytes,
            least_object: Ok(4096),
            host_node: HostNode::Any,
            memory: VulkanMemory {
                luid: None,
                heaps: vec![
                    VulkanHeap { bytes: vram_bytes, device_local: true },
                    VulkanHeap { bytes: protected_bytes, device_local: true },
                    VulkanHeap { bytes: host_bytes, device_local: false },
                ],
                drm: None,
            },
            // Only usable kinds are reported by seismic-vulkan (protected heap 1 has no kinds).
            kinds: vec![
                KindReport {
                    id: 0,
                    name: "memory type 0".into(),
                    reach: Reach::Device,
                    memory: KindMemory::Heap { index: 0, device_local: true, bytes: vram_bytes },
                },
                KindReport {
                    id: 2,
                    name: "memory type 2".into(),
                    reach: Reach::Mapped { reads: HostReads::Cached },
                    memory: KindMemory::Heap { index: 2, device_local: false, bytes: host_bytes },
                },
            ],
            properties: None,
            has_side_queue: false,
        });

        let topology = build(Revision::next(), &reports);
        crate::fixtures::assert_consistent(&topology);
        let executor = topology
            .resolve(ExecutorSelector::Vulkan { uuid })
            .expect("discrete Vulkan executor should be present");
        assert_eq!(executor.availability(), &Availability::Available);
        let own_store = topology
            .stores()
            .iter()
            .find(|s| matches!(s.kind(), StoreKind::DeviceMemory(id) if *id == executor.physical()))
            .expect("discrete GPU must have a DeviceMemory store");
        assert_eq!(
            own_store.capacity().value,
            vram_bytes,
            "discrete VRAM capacity must exclude protected-only heap 1"
        );
    }
}

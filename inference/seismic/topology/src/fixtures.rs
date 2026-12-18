//! Recorded machines: the driver reports of the machine shapes the topology
//! handles, as a machine of ours or a public report recorded them, and the topologies discovery
//! builds from them ([`recorded`]). This crate's tests and other crates'
//! tests (through the `fixtures` feature) read the machines here.
//!
//! Every recorded value names its source: a driver report on our hardware,
//! a Vulkan Hardware Database report
//! (vulkan.gpuinfo.org/displayreport.php?id=N), or the issue that reported
//! the machine. A Vulkan device records its report's memory types, heap by
//! heap (a report gives no global order), from which the placement rule
//! decides.

use crate::kind::{HostReads, KindMemory, KindReport, Reach};
use crate::model::{
    Availability, CacheSize, DeviceTopology, Executor, ExecutorKind, Grant, PhysicalDeviceId,
    PhysicalIdentity, Reported, ReportedBy, Revision, StoreId, StoreKind, VolumeId,
};
use crate::processors::{HostNode, Processors};
pub use crate::reports::{AdapterReport, CudaMemory};
use crate::reports::{
    build, CpuReport, CudaReport, MetalReport, Reports, VolumeReport,
    VulkanHeap, VulkanMemory, VulkanReport,
};
use crate::system::SystemIdentity;
use seismic_lang::registry::BackendName;
use std::collections::BTreeSet;
use std::fmt::Write;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

pub const GB: u64 = 1_000_000_000;

/// The CPU backend's largest allocation on a 64-bit host
/// (`seismic_cpu::MAX_ALLOCATION_BYTES`): `isize::MAX` down to its 4 KiB
/// scratch alignment.
const CPU_MAX_ALLOCATION: u64 = 0x7fff_ffff_ffff_f000;

/// The host memory the CPU backend allocates, its one kind
/// (`seismic_cpu::kind`).
fn cpu_kind() -> KindReport {
    KindReport {
        id: 0,
        name: "host memory".into(),
        reach: Reach::Mapped {
            reads: HostReads::Cached,
        },
        memory: KindMemory::HostRam,
    }
}

/// Metal's shared storage mode, its one kind on a unified device
/// (`seismic_metal::topology::kinds`).
fn metal_kind() -> KindReport {
    KindReport {
        id: 0,
        name: "shared storage".into(),
        reach: Reach::Mapped {
            reads: HostReads::Cached,
        },
        memory: KindMemory::HostRam,
    }
}

/// CUDA's kinds, as it declares them (`seismic_cuda::topology::kinds`):
/// device memory, which the host cannot map, and pinned host memory.
fn cuda_kinds() -> Vec<KindReport> {
    let mapped = Reach::Mapped {
        reads: HostReads::Cached,
    };
    let kind = |id, name: &str, reach, memory| KindReport {
        id,
        name: name.into(),
        reach,
        memory,
    };
    vec![
        kind(0, "device memory", Reach::Device, KindMemory::DeviceMemory),
        kind(1, "pinned host memory", mapped, KindMemory::HostRam),
    ]
}

/// `report` with the kinds CUDA declares for it ([`cuda_kinds`]).
fn cuda(mut report: CudaReport) -> CudaReport {
    report.kinds = cuda_kinds();
    report
}

/// A recorded Vulkan memory layout: each heap's memory types' flags (`DL`,
/// `HV`, `HC`, `C`, plus disqualifying flags `P` = `PROTECTED`, `LA` =
/// `LAZILY_ALLOCATED`, `DCA` = `DEVICE_COHERENT_AMD`, `DUA` =
/// `DEVICE_UNCACHED_AMD`), heap by heap.
pub type Layout<'a> = &'a [&'a [&'a str]];

/// The Vulkan kinds of `layout` on `heaps`, as the backend reports them
/// (`seismic_vulkan`'s topology holds itself to these): each usable memory type
/// a kind on its heap (preserving its native Vulkan `memoryTypeIndex` as `id`),
/// omitting unusable types (`P`, `LA`, `DCA`, `DUA`).
fn recorded_vulkan_kinds(layout: Layout<'_>, heaps: &[(u64, bool)]) -> Vec<KindReport> {
    let has = |flags: &str, flag: &str| flags.split('|').any(|each| each == flag);
    let usable = |flags: &str| {
        !has(flags, "P") && !has(flags, "LA") && !has(flags, "DCA") && !has(flags, "DUA")
    };
    let mappable = |flags: &str| usable(flags) && has(flags, "HV") && has(flags, "HC");
    let types = layout.iter().enumerate().flat_map(|(heap, types)| types.iter().map(move |flags| (heap, *flags)));
    (0..)
        .zip(types)
        .filter(|(_, (_, flags))| usable(flags))
        .map(|(id, (heap, flags))| {
            let (bytes, device_local) = heaps[heap];
            KindReport {
                id,
                name: format!("memory type {id}"),
                reach: match (mappable(flags), has(flags, "C")) {
                    (true, true) => Reach::Mapped { reads: HostReads::Cached },
                    (true, false) => Reach::Mapped { reads: HostReads::Uncached },
                    (false, _) => Reach::Device,
                },
                memory: KindMemory::Heap { index: heap, device_local, bytes },
            }
        })
        .collect()
}

/// The topology of each recorded machine, each built at a revision of its
/// own.
pub mod recorded {
    use crate::model::DeviceTopology;

    /// macOS on an M4 Pro, 48 GB: CPU and Metal on host RAM, Metal
    /// under its recommended working set.
    pub fn m4_pro() -> DeviceTopology {
        super::topology(&super::m4_pro())
    }

    /// The m4-pro report with `hasUnifiedMemory` false: the rule's input for
    /// a discrete Metal GPU (no host of ours has one), whose Metal executor
    /// places in the device's own memory.
    pub fn m4_pro_without_unified_memory() -> DeviceTopology {
        super::topology(&super::m4_pro_without_unified_memory())
    }

    /// The m4-pro report with its Metal device refused by the backend: the
    /// rule's input for an unavailable executor, which places nothing.
    pub fn m4_pro_with_metal_refused() -> DeviceTopology {
        super::topology(&super::m4_pro_with_metal_refused())
    }

    /// rtx3090 (Linux, RTX 3090): CPU, and CUDA and Vulkan on the 3090.
    pub fn rtx3090() -> DeviceTopology {
        super::topology(&super::rtx3090())
    }

    /// Linux on a GB10: CPU, and CUDA and Vulkan on host RAM.
    pub fn gb10() -> DeviceTopology {
        super::topology(&super::gb10())
    }

    /// Windows 11 ARM64 RTX Spark N1X (`sm_121`, Issue #630): 128 GB physical
    /// unified memory split into a 96 GiB DXGI dedicated GPU carve-out and
    /// 30.5 GiB Windows host-visible RAM (`cuDeviceTotalMem` ~111.77 GiB).
    pub fn rtx_spark_n1x_windows() -> DeviceTopology {
        super::topology(&super::rtx_spark_n1x_windows())
    }

    /// Strix Halo on Linux (#199, RADV heaps of report 42266).
    pub fn strix_halo_linux() -> DeviceTopology {
        super::topology(&super::strix_halo_linux())
    }

    /// Strix Halo on Windows (#207, heaps of report 52227, 96 GB dedicated).
    pub fn strix_halo_windows() -> DeviceTopology {
        super::topology(&super::strix_halo_windows())
    }

    /// Windows 11 Radeon 780M iGPU with 12 GiB BIOS UMA carve-out and no ReBAR
    /// (#458, Adrenalin 26.11.2): 12.64 GB unmapped `DL` heap 0, 6.32 GB
    /// shared `HV|HC`/`HV|HC|C` heap 1, and 256 MiB `DL|HV|HC` BAR heap 2.
    pub fn radeon_780m_windows() -> DeviceTopology {
        super::topology(&super::radeon_780m_windows())
    }

    /// Windows 11 Ryzen 5 7530U integrated Radeon with 256 MiB BIOS UMA
    /// carve-out and 16 GB system RAM (#539): 256 MiB unmapped `DL` heap 0,
    /// 7.45 GiB (`8,000,634,880` B) shared `HV|HC`/`HV|HC|C` heap 1, and
    /// 256 MiB `DL|HV|HC` BAR heap 2.
    pub fn ryzen_7530u_windows() -> DeviceTopology {
        super::topology(&super::ryzen_7530u_windows())
    }

    /// Lunar Lake (#206, ANV heap of report 52450).
    pub fn lunar_lake() -> DeviceTopology {
        super::topology(&super::lunar_lake())
    }

    /// Lunar Lake on Windows 11 (#275, Arc 140V iGPU with 128 MiB DXGI
    /// dedicated compatibility figure and shared unified Vulkan heap).
    pub fn lunar_lake_windows() -> DeviceTopology {
        super::topology(&super::lunar_lake_windows())
    }

    /// Intel Arrow Lake / Arc 140T on Linux with non-LLC Mesa ANV (#423):
    /// unified heap with `DL`, `DL|HV|HC` (uncached coherent), and `DL|HV|C`
    /// (non-coherent cached) — no `HV|HC|C` memory type.
    pub fn arrow_lake_linux() -> DeviceTopology {
        super::topology(&super::arrow_lake_linux())
    }

    /// A Ryzen iGPU (report 39430) and an RTX 4070 (report 51857).
    pub fn ryzen_igpu_and_rtx4070() -> DeviceTopology {
        super::topology(&super::ryzen_igpu_and_rtx4070())
    }

    /// The A10-8Q vGPU slice: CUDA and Vulkan on an 8 GiB partition.
    pub fn a10_8q() -> DeviceTopology {
        super::topology(&super::a10_8q())
    }
}

pub fn topology(reports: &Reports) -> DeviceTopology {
    build(Revision::next(), reports)
}

// Linux on an RTX 3090.
pub const RTX3090_HOST: u64 = 50_437_746_688;
pub const RTX3090_OS: &str = "Linux";
pub const RTX3090_CUDA_TOTAL: u64 = 25_298_141_184;
pub const RTX3090_CUDA_USABLE: u64 = 25_024_135_168;
/// The RTX 3090's L2, as CUDA reported it.
pub const RTX3090_CUDA_L2: u64 = 6_291_456;
pub const RTX3090_CUDA_DRIVER: &str = "cuda driver 12.8";
pub const RTX3090_VOLUME: (u64, Option<&str>, u64) = (82, None, 128_849_018_880);
// Report 52089 (NVIDIA 615.71.09, Linux).
pub const RTX3090_UUID: &str = "D37CB696763FCACE0D8DCBA6B3D100D0";
pub const RTX3090_VULKAN_DRIVER: &str = "vulkan driver 4 version 615.71.9";
pub const RTX3090_VULKAN_HEAP: u64 = 25_769_803_776;
/// NVIDIA's `min(maxMemoryAllocationSize, maxBufferSize)`: 2^64 − 1 and
/// 2^40 alike in reports 52089 (RTX 3090) and 51857 (RTX 4070), of driver
/// 615.71.09, and 52552 (GB10).
pub const NVIDIA_VULKAN_MAX_ALLOCATION: u64 = 1_099_511_627_776;
/// The device memory's granularity discovery reports on every recorded CUDA
/// device: 2 MiB. Where the device supports virtual memory management, it is
/// `cuMemGetAllocationGranularity` (recommended); where not (the A10-8Q vGPU
/// slice, which refuses that query with `CUDA_ERROR_NOT_SUPPORTED`), it is
/// `cuMemAlloc`'s page, the same 2 MiB.
pub const CUDA_DEVICE_GRANULARITY: u64 = 2 << 20;
/// `maxMemoryAllocationCount` of every recorded Vulkan device: 4096.
pub const VULKAN_MEMORY_OBJECTS: u64 = 4096;

/// The CPU executor of a host, as discovery reads it there.
fn cpu() -> CpuReport {
    CpuReport {
        name: "Host CPU (x86_64)".into(),
        identity: "recorded x86_64 host".into(),
        cache: CacheSize::UNREPORTED,
        availability: Availability::Available,
        max_allocation: CPU_MAX_ALLOCATION,
        kind: cpu_kind(),
        properties: None,
    }
}

fn flat_processors(count: usize) -> Processors {
    Processors::flat(
        (0..count).collect::<BTreeSet<_>>(),
        NonZeroUsize::new(count).expect("fixture processor count is nonzero"),
    )
}

fn reports(
    host: Reported<u64>,
    cpu_model: &str,
    os_build: &str,
    page: u64,
    cpu: CpuReport,
) -> Reports {
    Reports {
        host,
        cpu_model: cpu_model.into(),
        os_build: os_build.into(),
        page,
        processors: flat_processors(8),
        system: SystemIdentity::default(),
        cpu,
        metal: Vec::new(),
        cuda: Vec::new(),
        vulkan: Vec::new(),
        adapters: Vec::new(),
        volumes: Vec::new(),
        diagnostics: Vec::new(),
    }
}

/// The RTX 3090 machine's host: its RAM, OS and CPU.
pub fn rtx3090_host() -> Reports {
    reports(
        Reported::new(RTX3090_HOST, ReportedBy::LinuxMemTotal),
        "recorded x86_64 host",
        RTX3090_OS,
        4096,
        cpu(),
    )
}

/// A Linux host whose RAM an issue reports, with rtx3090's OS and CPU
/// standing in for the parts the issue does not report.
pub fn linux_host(bytes: u64) -> Reports {
    let mut reports = rtx3090_host();
    reports.host = Reported::new(bytes, ReportedBy::LinuxMemTotal);
    reports
}

pub fn uuid(hex: &str) -> [u8; 16] {
    let mut uuid = [0u8; 16];
    for (index, byte) in uuid.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16).unwrap();
    }
    uuid
}

/// A Vulkan device meeting the floor, as the backend reports it: its heaps
/// (each one's size and whether it is device-local), its memory `layout`,
/// and whose largest allocation is `max_allocation`: the report's
/// `min(maxMemoryAllocationSize, maxBufferSize)`, as the backend reads it.
#[allow(clippy::too_many_arguments)]
pub fn vulkan(
    uuid: [u8; 16],
    name: &str,
    driver: &str,
    memory_is_host: bool,
    heaps: &[(u64, bool)],
    layout: Layout<'_>,
    max_allocation: u64,
    luid: Option<[u8; 8]>,
) -> VulkanReport {
    let kinds = recorded_vulkan_kinds(layout, heaps);
    let usable_heap_bytes: u64 = heaps
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            kinds
                .iter()
                .any(|kind| matches!(kind.memory, KindMemory::Heap { index: heap, .. } if heap == *index))
        })
        .map(|(_, &(bytes, _))| bytes)
        .sum();
    VulkanReport {
        uuid,
        kind: if memory_is_host {
            ExecutorKind::IntegratedGpu
        } else {
            ExecutorKind::DiscreteGpu
        },
        memory_is_host: Some(memory_is_host),
        name: name.into(),
        floor: Ok(()),
        driver: driver.into(),
        max_allocation,
        least_object: Ok(usable_heap_bytes.div_ceil(VULKAN_MEMORY_OBJECTS)),
        host_node: HostNode::Any,
        memory: VulkanMemory {
            luid,
            heaps: heaps
                .iter()
                .map(|&(bytes, device_local)| VulkanHeap {
                    bytes,
                    device_local,
                })
                .collect(),
            drm: None,
        },
        kinds,
        properties: None,
        has_side_queue: true,
    }
}

/// Report 52089's layout (RTX 3090).
pub const RTX3090_LAYOUT: Layout<'static> = &[&["DL", "DL", "DL|HV|HC"], &["", "HV|HC", "HV|HC|C"]];
/// Report 52552's layout (GB10): one heap holding every type.
pub const GB10_LAYOUT: Layout<'static> = &[&["DL", "DL", "DL|HV|HC", "DL|HV|HC|C"]];
/// RADV's layout, reports 42266 (Strix Halo) and 39430 (Ryzen iGPU): the
/// GTT heap, then the device-local heap.
pub const RADV_LAYOUT: Layout<'static> = &[
    &["HV|HC", "HV|HC|C", "HV|HC|C", "HV|HC", "HV|HC|C"],
    &["DL", "DL", "DL|HV|HC", "DL|HV|HC", "DL", "DL|HV|HC"],
];
/// Report 52227's layout (Strix Halo on Windows).
pub const STRIX_HALO_WINDOWS_LAYOUT: Layout<'static> = &[
    &[
        "HV|HC", "HV|HC|C", "HV|HC", "HV|HC|C", "HV|HC", "HV|HC|C", "HV|HC", "HV|HC|C",
    ],
    &[
        "DL", "DL|HV|HC", "DL", "DL|HV|HC", "DL", "DL|HV|HC", "DL", "DL|HV|HC",
    ],
];
/// Windows 11 AMD Radeon 780M (Ryzen 7 8845HS, 32 GB RAM, 12 GiB BIOS carve-out,
/// Adrenalin 26.11.2, #458): unmapped `DL` heap 0, host-visible shared heap 1,
/// and 256 MiB BAR window heap 2.
pub const RADEON_780M_WINDOWS_LAYOUT: Layout<'static> = &[
    &["DL"],
    &["HV|HC", "HV|HC|C"],
    &["DL|HV|HC"],
];
/// Report 52450's layout (Lunar Lake): one heap.
pub const LUNAR_LAKE_LAYOUT: Layout<'static> =
    &[&["DL", "DL|HV|HC", "DL|HV|HC|C", "DL|HV|HC", "DL|HV|HC|C"]];
/// Intel Meteor Lake / Arrow Lake (`has_llc == false`) on Mesa ANV without
/// cached-coherent PAT (#423): one unified heap splitting `DL|HV|HC`
/// (uncached coherent) and `DL|HV|C` (non-coherent cached), with zero
/// `HV|HC|C` types.
pub const ARROW_LAKE_ANV_LAYOUT: Layout<'static> = &[&["DL", "DL|HV|HC", "DL|HV|C"]];
/// Report 51857's layout (RTX 4070).
pub const RTX4070_LAYOUT: Layout<'static> = &[&["DL", "DL|HV|HC"], &["", "HV|HC", "HV|HC|C"]];
/// The A10-8Q vGPU slice's one heap, as its record gives it.
pub const A10_8Q_LAYOUT: Layout<'static> = &[&["DL", "DL|HV|HC"]];
/// Qualcomm Adreno X2-90 on Windows ARM64 (Issue #670): 11 memory types across
/// 3 heaps, with type 0 (`0x0001 = DL`) and type 6 (`0x000f = DL|HV|HC|C`) on
/// heap 0, protected type 8 (`0x0021 = DL|P`) on heap 1, and special-purpose
/// unusable types 9..=10 on heap 2.
pub const ADRENO_X2_90_LAYOUT: Layout<'static> = &[
    &[
        "DL",
        "DL|HV|HC",
        "DL|HV|C",
        "DL|LA",
        "DL",
        "DL|HV|HC",
        "DL|HV|HC|C",
        "DL|HV|C",
    ],
    &["DL|P"],
    &["DL|LA", "DL|P"],
];

/// RTX 3090, report 52089 (NVIDIA 615.71.09, Linux).
pub fn rtx3090_vulkan(uuid: [u8; 16]) -> VulkanReport {
    rtx3090_vulkan_of(uuid, RTX3090_VULKAN_HEAP)
}

/// Report 52089 with a device-local heap of `heap` bytes, each memory type
/// on it reporting it as the report does.
fn rtx3090_vulkan_of(uuid: [u8; 16], heap: u64) -> VulkanReport {
    vulkan(
        uuid,
        "NVIDIA GeForce RTX 3090",
        RTX3090_VULKAN_DRIVER,
        false,
        &[(heap, true), (101_123_254_272, false)],
        RTX3090_LAYOUT,
        NVIDIA_VULKAN_MAX_ALLOCATION,
        None,
    )
}

/// CUDA's view of the RTX 3090 machine's GPU.
pub fn rtx3090_cuda(uuid: [u8; 16]) -> CudaReport {
    rtx3090_cuda_of(uuid, RTX3090_CUDA_USABLE)
}

/// CUDA's view of the RTX 3090 letting this process use `usable` bytes.
fn rtx3090_cuda_of(uuid: [u8; 16], usable: u64) -> CudaReport {
    cuda(
        CudaReport {
            uuid,
            luid: None,
            name: "NVIDIA GeForce RTX 3090".into(),
            driver: RTX3090_CUDA_DRIVER.into(),
            admission: Ok(()),
            total: RTX3090_CUDA_TOTAL,
            max_allocation: RTX3090_CUDA_TOTAL,
            allocation_granularity: CUDA_DEVICE_GRANULARITY,
            integrated: false,
            prefers_direct_prefill: false,
            l2: Some(RTX3090_CUDA_L2),
            host_node: HostNode::Any,
            memory: CudaMemory::Own {
                usable: Ok(usable),
            },
            kinds: Vec::new(),
            properties: None,
            peers: Vec::new(),
        },
    )
}

/// The RTX 3090's UUID, as report 52089 gives it.
pub fn rtx3090_uuid() -> [u8; 16] {
    uuid(RTX3090_UUID)
}

/// The rtx3090 machine: its host, and the CUDA and Vulkan views of its RTX
/// 3090.
pub fn rtx3090() -> Reports {
    let gpu = rtx3090_uuid();
    let mut reports = rtx3090_host();
    reports.cuda.push(rtx3090_cuda(gpu));
    reports.vulkan.push(rtx3090_vulkan(gpu));
    reports
}

/// The most the RTX 3090 grants `backend`'s device storage: the memory
/// the backend reports of the card, CUDA's total or Vulkan's device-local
/// heap.
pub fn rtx3090_most_granted(backend: BackendName) -> u64 {
    match backend {
        BackendName::Cuda => RTX3090_CUDA_TOTAL,
        BackendName::Vulkan => RTX3090_VULKAN_HEAP,
        other => panic!("the RTX 3090 grants device storage on CUDA and Vulkan, not {other:?}"),
    }
}

/// The rtx3090 machine with its RTX 3090 granting `grant` bytes to
/// `backend`'s device storage, the grant stable fit plans against: CUDA's
/// usable memory, or Vulkan's device-local heap, as the heap and each
/// memory type on it report it. The other backend reports as recorded. A
/// grant is of the memory the backend reports of the card
/// ([`rtx3090_most_granted`]).
pub fn rtx3090_granting(backend: BackendName, grant: u64) -> Reports {
    let most = rtx3090_most_granted(backend);
    assert!(grant <= most, "the RTX 3090 grants {backend:?} no more than its {most} bytes");
    let gpu = rtx3090_uuid();
    let mut reports = rtx3090_host();
    let (usable, heap) = match backend {
        BackendName::Vulkan => (RTX3090_CUDA_USABLE, grant),
        _ => (grant, RTX3090_VULKAN_HEAP),
    };
    reports.cuda.push(rtx3090_cuda_of(gpu, usable));
    reports.vulkan.push(rtx3090_vulkan_of(gpu, heap));
    reports
}

// macOS on an M4 Pro, 48 GB.
pub const M4_PRO_HOST: u64 = 51_539_607_552;
pub const M4_PRO_OS: &str = "Version 15.7.9 (Build 24G830)";
pub const M4_PRO_REGISTRY: u64 = 4_294_968_578;
pub const M4_PRO_WORKING_SET: u64 = 38_654_705_664;
pub const M4_PRO_MAX_BUFFER: u64 = 28_991_029_248;
/// Two 16 MiB performance-cluster L2s and one 4 MiB efficiency-cluster L2,
/// as macOS reported them.
pub const M4_PRO_CPU_CACHE: u64 = 37_748_736;

pub fn m4_pro() -> Reports {
    let mut reports = reports(
        Reported::new(M4_PRO_HOST, ReportedBy::MacOsMemsize),
        "Apple M4 Pro",
        M4_PRO_OS,
        16384,
        CpuReport {
            name: "Host CPU (aarch64)".into(),
            identity: "Apple M4 Pro".into(),
            cache: CacheSize {
                bytes: M4_PRO_CPU_CACHE,
                is_last_level: false,
            },
            availability: Availability::Available,
            max_allocation: CPU_MAX_ALLOCATION,
            kind: cpu_kind(),
            properties: None,
        },
    );
    reports.metal.push(MetalReport {
        registry_id: M4_PRO_REGISTRY,
        name: "Apple M4 Pro".into(),
        unified: true,
        admission: Ok(()),
        // The M4 Pro's GPU is of Apple GPU family 9, below the
        // tensor-operation floor (family 10).
        tensor_operations: false,
        working_set: M4_PRO_WORKING_SET,
        max_allocation: M4_PRO_MAX_BUFFER,
        kinds: vec![metal_kind()],
        properties: None,
    });
    reports
}

/// The m4-pro report with `hasUnifiedMemory` false, its kinds those Metal
/// reports for a device whose memory is its own, private storage before
/// shared (`seismic_metal::topology::kinds`): the rule's input (no host of
/// ours has a discrete Metal GPU).
pub fn m4_pro_without_unified_memory() -> Reports {
    let mut reports = m4_pro();
    reports.metal[0].unified = false;
    reports.metal[0].kinds.insert(
        0,
        KindReport { id: 1, name: "private storage".into(), reach: Reach::Device, memory: KindMemory::DeviceMemory },
    );
    reports
}

/// The m4-pro report with the Metal backend's admission of its device
/// refused, as for a Metal language below the backend's floor.
pub fn m4_pro_with_metal_refused() -> Reports {
    let mut reports = m4_pro();
    reports.metal[0].admission = Err("its Metal language is below the backend's floor".into());
    reports
}

// Linux on a GB10; the Vulkan layout's types are report 52552's (one heap holding every type).
pub const GB10_HOST: u64 = 130_663_231_488;
pub const GB10_UUID: [u8; 16] = [
    126, 167, 120, 13, 84, 128, 7, 101, 28, 72, 157, 41, 75, 23, 164, 144,
];
pub const GB10_CUDA_TOTAL: u64 = 130_663_231_488;
pub const GB10_CUDA_DRIVER: &str = "cuda driver 13.0";
pub const GB10_VULKAN_HEAP: u64 = 97_997_423_616;
pub const GB10_VULKAN_DRIVER: &str = "vulkan driver 4 version 2435301568";
pub const GB10_OS: &str =
    "Linux 6.17.0-1026-nvidia #26-Ubuntu SMP PREEMPT_DYNAMIC Thu Jun 25 00:57:17 UTC 2026";
/// The CPU's last-level caches together, and the GPU's L2, as Linux and
/// CUDA reported them.
pub const GB10_CPU_CACHE: u64 = 25_165_824;
pub const GB10_CUDA_L2: u64 = 25_165_824;

pub fn gb10() -> Reports {
    let mut reports = reports(
        Reported::new(GB10_HOST, ReportedBy::LinuxMemTotal),
        "NVIDIA GB10",
        GB10_OS,
        4096,
        CpuReport {
            name: "Host CPU (aarch64)".into(),
            identity: "NVIDIA GB10".into(),
            cache: CacheSize {
                bytes: GB10_CPU_CACHE,
                is_last_level: true,
            },
            availability: Availability::Available,
            max_allocation: CPU_MAX_ALLOCATION,
            kind: cpu_kind(),
            properties: None,
        },
    );
    reports.cuda.push(cuda(
        CudaReport {
            uuid: GB10_UUID,
            luid: None,
            name: "NVIDIA GB10".into(),
            driver: GB10_CUDA_DRIVER.into(),
            admission: Ok(()),
            total: GB10_CUDA_TOTAL,
            max_allocation: GB10_CUDA_TOTAL,
            allocation_granularity: CUDA_DEVICE_GRANULARITY,
            integrated: true,
            prefers_direct_prefill: true,
            l2: Some(GB10_CUDA_L2),
            host_node: HostNode::Any,
            memory: CudaMemory::Host,
            kinds: Vec::new(),
            properties: None,
            peers: Vec::new(),
        },
    ));
    reports.vulkan.push(vulkan(
        GB10_UUID,
        "NVIDIA GB10",
        GB10_VULKAN_DRIVER,
        true,
        &[(GB10_VULKAN_HEAP, true)],
        GB10_LAYOUT,
        NVIDIA_VULKAN_MAX_ALLOCATION,
        None,
    ));
    reports
}

/// Windows 11 ARM64 RTX Spark N1X (`sm_121`, ASUS ProArt P16 H7607BA,
/// Issue #630): 128 GB physical unified memory split by Windows/BIOS into a
/// 96 GiB (`98,304 MiB`) DXGI dedicated GPU pool and 30.5 GiB Windows
/// host-visible RAM (`GlobalMemoryStatusEx.ullTotalPhys = 32,742,236,160`).
pub const RTX_SPARK_N1X_WINDOWS_HOST: u64 = 32_742_236_160;
pub const RTX_SPARK_N1X_WINDOWS_DEDICATED: u64 = 98_304 << 20;
pub const RTX_SPARK_N1X_WINDOWS_CUDA_TOTAL: u64 = 120_010_272_768;
pub const RTX_SPARK_N1X_WINDOWS_UUID: [u8; 16] = [
    0x63, 0x00, 0x12, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x30,
];
pub const RTX_SPARK_N1X_WINDOWS_LUID: [u8; 8] = [0x30, 0x06, 0x12, 0x10, 0, 0, 0, 0];

pub fn rtx_spark_n1x_windows() -> Reports {
    let mut reports = windows_host(RTX_SPARK_N1X_WINDOWS_HOST, STRIX_HALO_WINDOWS_OS);
    reports.adapters.push(AdapterReport {
        luid: RTX_SPARK_N1X_WINDOWS_LUID,
        dedicated: RTX_SPARK_N1X_WINDOWS_DEDICATED,
        shared: RTX_SPARK_N1X_WINDOWS_HOST / 2,
    });
    reports.cuda.push(cuda(CudaReport {
        uuid: RTX_SPARK_N1X_WINDOWS_UUID,
        luid: Some(RTX_SPARK_N1X_WINDOWS_LUID),
        name: "NVIDIA RTX Spark N1X".into(),
        driver: "cuda driver 13.0".into(),
        admission: Ok(()),
        total: RTX_SPARK_N1X_WINDOWS_CUDA_TOTAL,
        max_allocation: RTX_SPARK_N1X_WINDOWS_CUDA_TOTAL,
        allocation_granularity: CUDA_DEVICE_GRANULARITY,
        integrated: true,
        prefers_direct_prefill: true,
        l2: Some(GB10_CUDA_L2),
        host_node: HostNode::Any,
        memory: CudaMemory::Host,
        kinds: Vec::new(),
        properties: None,
        peers: Vec::new(),
    }));
    reports
}

// Strix Halo on Linux, RADV: report 42266 (Mesa 25.0.7), whose heaps are
// RADV's split of GTT plus carve-out. The RAM is #199's ("58GB of
// RAM available"); the report's machine is a larger one, whose RAM the
// database does not record.
pub const STRIX_HALO_LINUX_HOST: u64 = 58 * GB;
pub const STRIX_HALO_LINUX_UUID: &str = "00000000C60000000000000000000000";
pub const STRIX_HALO_LINUX_HEAPS: [u64; 2] = [39_904_485_376, 79_808_970_752];
/// RADV's `maxMemoryAllocationSize` and `maxBufferSize`, both 2^32 − 4 in
/// reports 42266 (Strix Halo) and 39430 (Ryzen iGPU).
pub const RADV_MAX_ALLOCATION: u64 = 4_294_967_292;

pub fn strix_halo_linux_vulkan() -> VulkanReport {
    let [gtt, device_local] = STRIX_HALO_LINUX_HEAPS;
    vulkan(
        uuid(STRIX_HALO_LINUX_UUID),
        "AMD Radeon Graphics (RADV GFX1151)",
        "vulkan driver 3 version 25.0.7",
        true,
        &[(gtt, false), (device_local, true)],
        RADV_LAYOUT,
        RADV_MAX_ALLOCATION,
        None,
    )
}

pub fn strix_halo_linux() -> Reports {
    let mut reports = linux_host(STRIX_HALO_LINUX_HOST);
    reports.vulkan.push(strix_halo_linux_vulkan());
    reports
}

// Strix Halo on Windows: report 52227 (AMD 26.9.2, Radeon 8060S), its LUID
// 313A010000000000. #207's machine (128 GB, "96 assigned to gpu", Windows
// reporting "32Gb unified memory") supplies the DXGI dedicated memory and
// host RAM, in GB as the issue states them.
pub const STRIX_HALO_WINDOWS_HOST: u64 = 32 * GB;
pub const STRIX_HALO_WINDOWS_DEDICATED: u64 = 96 * GB;
pub const STRIX_HALO_WINDOWS_UUID: &str = "00000000BC0000000000000000000000";
pub const STRIX_HALO_WINDOWS_LUID: [u8; 8] = [0x31, 0x3A, 0x01, 0, 0, 0, 0, 0];
pub const STRIX_HALO_WINDOWS_HEAPS: [u64; 2] = [36_692_557_824, 73_385_115_648];
/// The OS as report 52227 states it (Windows 11, x86_64). The report gives
/// no build number, which discovery's `Windows <major>.<minor>.<build>`
/// carries.
pub const STRIX_HALO_WINDOWS_OS: &str = "Windows 11";
/// AMD's Windows driver's `maxMemoryAllocationSize` and `maxBufferSize`,
/// both 2^31 in report 52227.
pub const STRIX_HALO_WINDOWS_MAX_ALLOCATION: u64 = 2_147_483_648;

/// A Windows host whose RAM and OS a record reports, with an x86_64 CPU.
pub fn windows_host(bytes: u64, os_build: &str) -> Reports {
    reports(
        Reported::new(bytes, ReportedBy::WindowsTotalPhys),
        "recorded x86_64 host",
        os_build,
        4096,
        cpu(),
    )
}

pub fn strix_halo_windows() -> Reports {
    let [shared, device_local] = STRIX_HALO_WINDOWS_HEAPS;
    let mut reports = windows_host(STRIX_HALO_WINDOWS_HOST, STRIX_HALO_WINDOWS_OS);
    reports.adapters.push(AdapterReport {
        luid: STRIX_HALO_WINDOWS_LUID,
        dedicated: STRIX_HALO_WINDOWS_DEDICATED,
        shared: STRIX_HALO_WINDOWS_HOST / 2,
    });
    reports.vulkan.push(vulkan(
        uuid(STRIX_HALO_WINDOWS_UUID),
        "AMD Radeon(TM) 8060S Graphics",
        "vulkan driver 1 version 2.0.406",
        true,
        &[(shared, false), (device_local, true)],
        STRIX_HALO_WINDOWS_LAYOUT,
        STRIX_HALO_WINDOWS_MAX_ALLOCATION,
        Some(STRIX_HALO_WINDOWS_LUID),
    ));
    reports
}

pub const RADEON_780M_WINDOWS_OS_RAM: u64 = 20 * GB;
pub const RADEON_780M_WINDOWS_UUID: &str = "00000000780E00000000000000000000";
pub const RADEON_780M_WINDOWS_LUID: [u8; 8] = [0x42, 0x10, 0x01, 0, 0, 0, 0, 0];
pub const RADEON_780M_WINDOWS_HEAPS: [u64; 3] = [12_637_700_096, 6_318_850_048, 268_435_456];

pub fn radeon_780m_windows() -> Reports {
    let [local, shared, bar] = RADEON_780M_WINDOWS_HEAPS;
    let mut reports = windows_host(RADEON_780M_WINDOWS_OS_RAM, STRIX_HALO_WINDOWS_OS);
    reports.adapters.push(AdapterReport {
        luid: RADEON_780M_WINDOWS_LUID,
        dedicated: local,
        shared: RADEON_780M_WINDOWS_OS_RAM / 2,
    });
    let vk = vulkan(
        uuid(RADEON_780M_WINDOWS_UUID),
        "AMD Radeon(TM) 780M Graphics",
        "AMD proprietary driver 26.11.2",
        true,
        &[(local, true), (shared, false), (bar, true)],
        RADEON_780M_WINDOWS_LAYOUT,
        STRIX_HALO_WINDOWS_MAX_ALLOCATION,
        Some(RADEON_780M_WINDOWS_LUID),
    );
    reports.vulkan.push(vk);
    reports
}

/// Windows 11 Ryzen 5 7530U integrated Radeon (16 GB RAM, 256 MiB BIOS
/// carve-out, #539): exact 3-heap topology from `inference.log`:
/// `heap[0]` = 256 MiB unmapped `DL`, `heap[1]` = 8,000,634,880 B shared
/// `HV|HC`/`HV|HC|C`, `heap[2]` = 256 MiB `DL|HV|HC` BAR window.
pub const RYZEN_7530U_WINDOWS_OS_RAM: u64 = 16_001_269_760;
pub const RYZEN_7530U_WINDOWS_UUID: &str = "00000000753000000000000000000000";
pub const RYZEN_7530U_WINDOWS_LUID: [u8; 8] = [0x30, 0x75, 0x01, 0, 0, 0, 0, 0];
pub const RYZEN_7530U_WINDOWS_HEAPS: [u64; 3] = [268_435_456, 8_000_634_880, 268_435_456];

pub fn ryzen_7530u_windows() -> Reports {
    let [local, shared, bar] = RYZEN_7530U_WINDOWS_HEAPS;
    let mut reports = windows_host(RYZEN_7530U_WINDOWS_OS_RAM, STRIX_HALO_WINDOWS_OS);
    reports.adapters.push(AdapterReport {
        luid: RYZEN_7530U_WINDOWS_LUID,
        dedicated: local,
        shared,
    });
    let vk = vulkan(
        uuid(RYZEN_7530U_WINDOWS_UUID),
        "AMD Radeon(TM) Graphics",
        "AMD proprietary driver 26.11.2",
        true,
        &[(local, true), (shared, false), (bar, true)],
        RADEON_780M_WINDOWS_LAYOUT,
        STRIX_HALO_WINDOWS_MAX_ALLOCATION,
        Some(RYZEN_7530U_WINDOWS_LUID),
    );
    reports.vulkan.push(vk);
    reports
}

/// Windows 11 ARM64 Qualcomm Adreno X2-90 (Snapdragon X2 Elite Extreme, 48 GB
/// unified RAM, Issues #653/#670): 3 heaps (`heap[0]` = main unified
/// `DEVICE_LOCAL` heap, `heap[1]` = protected-only `DEVICE_LOCAL` heap holding
/// memory type 8 `0x0021`, `heap[2]` = special-purpose unusable heap) and 11
/// memory types.
pub const ADRENO_X2_90_WINDOWS_HOST: u64 = 48 * GB;
pub const ADRENO_X2_90_WINDOWS_DEDICATED: u64 = 128 << 20;
pub const ADRENO_X2_90_WINDOWS_UUID: &str = "00000000A29000000000000000000000";
pub const ADRENO_X2_90_WINDOWS_LUID: [u8; 8] = [0x90, 0xA2, 0x01, 0, 0, 0, 0, 0];
pub const ADRENO_X2_90_WINDOWS_HEAPS: [u64; 3] = [24 * GB, 512 << 20, 256 << 20];

pub fn adreno_x2_90_windows() -> Reports {
    let [unified, protected, special] = ADRENO_X2_90_WINDOWS_HEAPS;
    let mut reports = windows_host(ADRENO_X2_90_WINDOWS_HOST, STRIX_HALO_WINDOWS_OS);
    reports.adapters.push(AdapterReport {
        luid: ADRENO_X2_90_WINDOWS_LUID,
        dedicated: ADRENO_X2_90_WINDOWS_DEDICATED,
        shared: ADRENO_X2_90_WINDOWS_HOST / 2,
    });
    let vk = vulkan(
        uuid(ADRENO_X2_90_WINDOWS_UUID),
        "Qualcomm(R) Adreno(TM) X2-90 GPU",
        "vulkan driver 8 version 32.0.149.0",
        true,
        &[(unified, true), (protected, true), (special, true)],
        ADRENO_X2_90_LAYOUT,
        LUNAR_LAKE_MAX_ALLOCATION,
        Some(ADRENO_X2_90_WINDOWS_LUID),
    );
    reports.vulkan.push(vk);
    reports
}

// Lunar Lake: report 52450 (Mesa 26.2.3, ANV), one heap. The RAM is #206's
// ("14.8 GB unified memory"); the report's machine is another, whose RAM
// the database does not record.
pub const LUNAR_LAKE_HOST: u64 = 14_800_000_000;
pub const LUNAR_LAKE_UUID: &str = "8680A064040000000002000000000000";
pub const LUNAR_LAKE_HEAP: u64 = 24_869_332_992;
/// ANV's `maxBufferSize`, 2^32, below its `maxMemoryAllocationSize` (the
/// heap's size) in report 52450.
pub const LUNAR_LAKE_MAX_ALLOCATION: u64 = 4_294_967_296;

pub fn lunar_lake() -> Reports {
    let mut reports = linux_host(LUNAR_LAKE_HOST);
    reports.vulkan.push(vulkan(
        uuid(LUNAR_LAKE_UUID),
        "Intel(R) Graphics (LNL)",
        "vulkan driver 6 version 26.2.3",
        true,
        &[(LUNAR_LAKE_HEAP, true)],
        LUNAR_LAKE_LAYOUT,
        LUNAR_LAKE_MAX_ALLOCATION,
        None,
    ));
    reports
}

// Lunar Lake on Windows 11 (#275): Intel Core Ultra 200V / Arc 140V iGPU.
// DXGI reports a fixed 128 MiB compatibility `DedicatedVideoMemory`, while
// Vulkan exposes a unified `DEVICE_LOCAL` heap backed by shared system RAM.
pub const LUNAR_LAKE_WINDOWS_HOST: u64 = 32 * GB;
pub const LUNAR_LAKE_WINDOWS_DEDICATED: u64 = 128 << 20;
pub const LUNAR_LAKE_WINDOWS_LUID: [u8; 8] = [0x14, 0x0A, 0x01, 0, 0, 0, 0, 0];
pub const LUNAR_LAKE_WINDOWS_HEAP: u64 = 19_284_472_012;

pub fn lunar_lake_windows() -> Reports {
    let mut reports = windows_host(LUNAR_LAKE_WINDOWS_HOST, STRIX_HALO_WINDOWS_OS);
    reports.adapters.push(AdapterReport {
        luid: LUNAR_LAKE_WINDOWS_LUID,
        dedicated: LUNAR_LAKE_WINDOWS_DEDICATED,
        shared: LUNAR_LAKE_WINDOWS_HOST / 2,
    });
    reports.vulkan.push(vulkan(
        uuid(LUNAR_LAKE_UUID),
        "Intel(R) Arc(TM) 140V GPU (16GB)",
        "vulkan driver 5 version 101.6651.0",
        true,
        &[(LUNAR_LAKE_WINDOWS_HEAP, true)],
        LUNAR_LAKE_LAYOUT,
        LUNAR_LAKE_MAX_ALLOCATION,
        Some(LUNAR_LAKE_WINDOWS_LUID),
    ));
    reports
}

// Intel Arrow Lake / Arc 140T on Ubuntu 24.04 Mesa ANV (#423): `has_llc == false`
// splits host-visible memory into uncached coherent (`DL|HV|HC`) and cached
// non-coherent (`DL|HV|C`) on one unified heap.
pub const ARROW_LAKE_LINUX_HOST: u64 = 32 * GB;
pub const ARROW_LAKE_LINUX_UUID: &str = "86807D51040000000002000000000000";
pub const ARROW_LAKE_LINUX_HEAP: u64 = 24 * GB;

pub fn arrow_lake_linux() -> Reports {
    let mut reports = linux_host(ARROW_LAKE_LINUX_HOST);
    reports.vulkan.push(vulkan(
        uuid(ARROW_LAKE_LINUX_UUID),
        "Intel(R) Graphics (ARL)",
        "vulkan driver 6 version 25.0.7",
        true,
        &[(ARROW_LAKE_LINUX_HEAP, true)],
        ARROW_LAKE_ANV_LAYOUT,
        LUNAR_LAKE_MAX_ALLOCATION,
        None,
    ));
    reports
}

// A Ryzen iGPU, report 39430 (RADV GFX1103_R1, Mesa 24.2.8), and an RTX
// 4070, report 51857 (NVIDIA 615.71.09, Linux), on the RTX 3090 machine's RAM:
// no report pairs them with RAM or with the 4070's CUDA view, so the 4070
// is its Vulkan view alone.
pub const RYZEN_IGPU_UUID: &str = "00000000C40000000000000000000000";
pub const RYZEN_IGPU_HEAPS: [u64; 2] = [11_902_001_152, 23_804_002_304];
pub const RTX4070_UUID: &str = "BC93928CFFA26FA92292A87860C54187";
pub const RTX4070_HEAP: u64 = 12_878_610_432;

pub fn ryzen_igpu_and_rtx4070() -> Reports {
    let [gtt, device_local] = RYZEN_IGPU_HEAPS;
    let mut reports = rtx3090_host();
    reports.vulkan.push(vulkan(
        uuid(RYZEN_IGPU_UUID),
        "AMD Radeon Graphics (RADV GFX1103_R1)",
        "vulkan driver 3 version 24.2.8",
        true,
        &[(gtt, false), (device_local, true)],
        // RADV's layout, as Strix Halo's.
        RADV_LAYOUT,
        RADV_MAX_ALLOCATION,
        None,
    ));
    reports.vulkan.push(vulkan(
        uuid(RTX4070_UUID),
        "NVIDIA GeForce RTX 4070",
        "vulkan driver 4 version 615.71.9",
        false,
        &[(RTX4070_HEAP, true), (25_065_572_352, false)],
        RTX4070_LAYOUT,
        NVIDIA_VULKAN_MAX_ALLOCATION,
        None,
    ));
    reports
}

// The A10-8Q vGPU slice (CUDA and Vulkan under WDDM): CUDA's usable memory
// and total, and Vulkan's heap, as commit 157ab9413 recorded them in the
// runtime catalog's test "The A10-8Q vGPU slice"
// (`seismic/runtime/src/devices/catalog.rs` at that commit). The record
// gives no host, UUID, drivers, L2 or Vulkan limits, and the Vulkan
// Hardware Database holds no A10-8Q report: the RTX 3090 machine's host,
// the RTX 3090's UUID and drivers, and NVIDIA's Vulkan allocation limit stand in,
// and the slice has no L2, which no record gives. The slice does not
// support virtual memory management, so its device memory's granularity is
// `cuMemAlloc`'s page (`CUDA_DEVICE_GRANULARITY`), never a query it refuses.
pub const A10_8Q_CUDA_TOTAL: u64 = 8_589_475_840;
pub const A10_8Q_CUDA_USABLE: u64 = 6_603_640_832;
pub const A10_8Q_VULKAN_HEAP: u64 = 7_643_791_360;

pub fn a10_8q() -> Reports {
    let slice = rtx3090_uuid();
    let mut reports = rtx3090_host();
    reports.cuda.push(cuda(
        CudaReport {
            uuid: slice,
            luid: None,
            name: "NVIDIA A10-8Q".into(),
            driver: RTX3090_CUDA_DRIVER.into(),
            admission: Ok(()),
            total: A10_8Q_CUDA_TOTAL,
            max_allocation: A10_8Q_CUDA_TOTAL,
            allocation_granularity: CUDA_DEVICE_GRANULARITY,
            integrated: false,
            prefers_direct_prefill: false,
            l2: None,
            host_node: HostNode::Any,
            memory: CudaMemory::Own {
                usable: Ok(A10_8Q_CUDA_USABLE),
            },
            kinds: Vec::new(),
            properties: None,
            peers: Vec::new(),
        },
    ));
    reports.vulkan.push(vulkan(
        slice,
        "NVIDIA A10-8Q",
        RTX3090_VULKAN_DRIVER,
        false,
        &[(A10_8Q_VULKAN_HEAP, true)],
        A10_8Q_LAYOUT,
        NVIDIA_VULKAN_MAX_ALLOCATION,
        None,
    ));
    reports
}

// Reading topologies in tests: this crate's, and the inventory's in
// `seismic-discovery`.

/// The executor of `backend` on the physical device of `identity`.
pub fn executor<'a>(
    topology: &'a DeviceTopology,
    backend: BackendName,
    identity: &PhysicalIdentity,
) -> &'a Executor {
    topology
        .executors()
        .iter()
        .find(|executor| {
            executor.backend() == backend
                && topology
                    .physical_device(executor.physical())
                    .unwrap()
                    .identity()
                    == identity
        })
        .unwrap()
}

/// Where a placement lands: each path's store and grant.
pub fn placement(
    topology: &DeviceTopology,
    executor: &Executor,
    contract: crate::Contract,
) -> Vec<(StoreKind, Option<Grant>)> {
    executor
        .paths(contract)
        .iter()
        .map(|&id| {
            let path = topology.access_path(id).unwrap();
            (
                topology.store(path.store()).unwrap().kind().clone(),
                path.grant(),
            )
        })
        .collect()
}

/// The volume store the inventory serves `path` on.
pub fn volume(topology: &DeviceTopology, path: &Path) -> Option<StoreId> {
    topology
        .stores()
        .iter()
        .map(|store| store.id())
        .find(|&store| topology.volume_paths(store).any(|served| served == path))
}

/// The topology as text: what each row's test produced.
pub fn describe(topology: &DeviceTopology) -> String {
    let store = |id: StoreId| match topology.store(id).unwrap().kind() {
        StoreKind::HostRam => "host".to_owned(),
        StoreKind::DeviceMemory(device) => format!("device{}", physical_index(topology, *device)),
        StoreKind::Volume(volume) => format!("volume {}", volume.device),
    };
    let mut text = String::new();
    for each in topology.stores() {
        writeln!(
            text,
            "  store {}: {} ({:?})",
            store(each.id()),
            gb(each.capacity().value),
            each.capacity().by
        )
        .unwrap();
    }
    for executor in topology.executors() {
        write!(
            text,
            "  {:?} on device{} ({:?} memory) [{}]",
            executor.backend(),
            physical_index(topology, executor.physical()),
            topology
                .physical_device(executor.physical())
                .unwrap()
                .memory(),
            executor.driver(),
        )
        .unwrap();
        if let Availability::Unavailable { reason } = executor.availability() {
            writeln!(text, ": unavailable ({reason})").unwrap();
            continue;
        }
        for contract in crate::Contract::ALL {
            let places = executor
                .paths(contract)
                .iter()
                .map(|&id| {
                    let path = topology.access_path(id).unwrap();
                    match path.grant() {
                        Some(grant) => format!(
                            "{} under {} ({:?}, {:?})",
                            store(path.store()),
                            gb(grant.bytes.value),
                            grant.bytes.by,
                            grant.kind,
                        ),
                        None => format!("{} ungranted", store(path.store())),
                    }
                })
                .collect::<Vec<_>>();
            write!(text, "; {contract:?} -> [{}]", places.join(", ")).unwrap();
        }
        writeln!(text).unwrap();
    }
    for path in topology.transfer_paths() {
        writeln!(
            text,
            "  transfer {} -> {} by {:?}",
            store(path.from()),
            store(path.to()),
            topology.executor(path.by()).unwrap().backend()
        )
        .unwrap();
    }
    text
}

fn physical_index(topology: &DeviceTopology, id: PhysicalDeviceId) -> usize {
    topology
        .physical_devices()
        .iter()
        .position(|device| device.id() == id)
        .unwrap()
}

fn gb(bytes: u64) -> String {
    format!("{:.2} GB ({bytes})", bytes as f64 / GB as f64)
}

pub fn show(row: &str, topology: &DeviceTopology) {
    eprintln!("{row}\n{}", describe(topology));
}

/// Every path names nodes of its revision, every placement names the
/// executor's own access paths, every available executor places every
/// contract, and no unavailable executor places any contract.
pub fn assert_consistent(topology: &DeviceTopology) {
    for path in topology.access_paths() {
        assert!(topology.executor(path.executor()).is_some());
        assert!(topology.store(path.store()).is_some());
    }
    for path in topology.transfer_paths() {
        assert!(topology.store(path.from()).is_some() && topology.store(path.to()).is_some());
        assert!(topology.executor(path.by()).is_some());
    }
    for executor in topology.executors() {
        let available = *executor.availability() == Availability::Available;
        for contract in crate::Contract::ALL {
            if available {
                assert!(
                    !executor.paths(contract).is_empty(),
                    "available executor {} must place {contract:?}",
                    executor.selector()
                );
            } else {
                assert!(
                    executor.paths(contract).is_empty(),
                    "unavailable executor {} must not place {contract:?}",
                    executor.selector()
                );
            }
            for &id in executor.paths(contract) {
                assert_eq!(topology.access_path(id).unwrap().executor(), executor.id());
            }
        }
    }
}

/// The RTX 3090 host's evaluation volume, served at two paths.
pub fn rtx3090_volume(path: &str) -> VolumeReport {
    let (device, uuid, size) = RTX3090_VOLUME;
    VolumeReport {
        path: PathBuf::from(path),
        id: VolumeId {
            device,
            uuid: uuid.map(str::to_owned),
        },
        size: Reported::new(size, ReportedBy::FilesystemSize),
    }
}

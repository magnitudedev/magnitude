//! Topologies built from recorded driver reports for each machine shape,
//! their placements and grants, revisions, and identities. The
//! recorded machines and their sources are `crate::fixtures`'.

use crate::fixtures::{
    a10_8q, arrow_lake_linux, assert_consistent, executor, gb10, linux_host, lunar_lake,
    lunar_lake_windows, m4_pro, m4_pro_without_unified_memory, placement, radeon_780m_windows,
    rtx3090, rtx3090_cuda,
    rtx3090_granting, rtx3090_host, rtx3090_most_granted, rtx3090_uuid, rtx3090_volume,
    rtx3090_vulkan, rtx_spark_n1x_windows, ryzen_7530u_windows, ryzen_igpu_and_rtx4070, show,
    strix_halo_linux, strix_halo_windows, topology, uuid, volume, vulkan, windows_host,
    A10_8Q_CUDA_USABLE, A10_8Q_VULKAN_HEAP, ARROW_LAKE_LINUX_HEAP, ARROW_LAKE_LINUX_UUID,
    CUDA_DEVICE_GRANULARITY, GB,
    GB10_CUDA_TOTAL, GB10_HOST, GB10_UUID, GB10_VULKAN_HEAP, LUNAR_LAKE_HEAP,
    LUNAR_LAKE_MAX_ALLOCATION, LUNAR_LAKE_UUID, LUNAR_LAKE_WINDOWS_DEDICATED,
    LUNAR_LAKE_WINDOWS_HEAP, LUNAR_LAKE_WINDOWS_HOST, LUNAR_LAKE_WINDOWS_LUID, M4_PRO_REGISTRY,
    M4_PRO_WORKING_SET,
    RADEON_780M_WINDOWS_HEAPS, RADEON_780M_WINDOWS_UUID, RTX3090_CUDA_TOTAL, RTX3090_CUDA_USABLE,
    RTX3090_HOST, RTX3090_VULKAN_DRIVER, RTX3090_VULKAN_HEAP, RTX4070_HEAP, RTX4070_UUID,
    RTX_SPARK_N1X_WINDOWS_DEDICATED, RTX_SPARK_N1X_WINDOWS_UUID, RYZEN_7530U_WINDOWS_HEAPS, RYZEN_7530U_WINDOWS_UUID, RYZEN_IGPU_HEAPS, RYZEN_IGPU_UUID,
    STRIX_HALO_LINUX_HEAPS, STRIX_HALO_LINUX_UUID, STRIX_HALO_WINDOWS_DEDICATED,
    STRIX_HALO_WINDOWS_HEAPS, STRIX_HALO_WINDOWS_LUID, STRIX_HALO_WINDOWS_OS,
    STRIX_HALO_WINDOWS_UUID,
};
use crate::model::{
    Availability, CacheSize, DeviceMemory, DeviceTopology, ExecutorKind, Grant, GrantKind,
    GrantSource, PhysicalIdentity, Reported, ReportedBy, StoreId, StoreKind,
};
use crate::placement::Contract;
use crate::processors::HostNode;
use crate::reports::{CudaMemory, CudaReport, Reports};
use crate::selector::ExecutorSelector;
use crate::system::{FormFactor, HardwareIdentity, SystemIdentity};
use seismic_lang::registry::BackendName;
use std::path::Path;
use std::sync::Arc;

fn device_memory(topology: &DeviceTopology, uuid: [u8; 16]) -> StoreKind {
    let executor = topology
        .resolve(ExecutorSelector::Vulkan { uuid })
        .or_else(|| topology.resolve(ExecutorSelector::Cuda { uuid }))
        .unwrap();
    StoreKind::DeviceMemory(executor.physical())
}

fn store_of(topology: &DeviceTopology, kind: &StoreKind) -> StoreId {
    topology
        .stores()
        .iter()
        .find(|store| store.kind() == kind)
        .unwrap()
        .id()
}

fn grant(value: u64, by: ReportedBy, kind: GrantKind) -> Option<Grant> {
    Some(Grant {
        bytes: Reported::new(value, by),
        kind,
    })
}

#[test]
fn m4_pro_places_metal_on_host_ram_under_its_working_set() {
    let topology = topology(&m4_pro());
    show("M4 Pro, 48 GB", &topology);
    assert_consistent(&topology);
    assert_eq!(topology.stores().len(), 1);
    let registry = PhysicalIdentity::Registry(M4_PRO_REGISTRY);
    let metal = executor(&topology, BackendName::Metal, &registry);
    let cpu = topology.resolve(ExecutorSelector::HostCpu).unwrap();
    let working_set = grant(
        M4_PRO_WORKING_SET,
        ReportedBy::MetalRecommendedWorkingSet,
        GrantKind::Wired,
    );
    for kind in Contract::ALL {
        assert_eq!(
            placement(&topology, metal, kind),
            [(StoreKind::HostRam, working_set)]
        );
        assert_eq!(
            placement(&topology, cpu, kind),
            [(StoreKind::HostRam, None)]
        );
    }
    assert!(topology.transfer_paths().is_empty());
}

/// A machine granting a backend's device storage other bytes than it
/// recorded grants them on that backend's device path, the grant stable fit
/// plans against, and leaves the other backend's as recorded: a test that
/// plans a card at a grant plans at it.
#[test]
fn rtx3090_granting_grants_the_backends_device_path_alone() {
    let gpu = PhysicalIdentity::Uuid(rtx3090_uuid());
    let grant_of = |topology: &DeviceTopology, backend| {
        placement(topology, executor(topology, backend, &gpu), Contract::DeviceOnly)
            .into_iter()
            .map(|(_, grant)| grant.map(|grant| grant.bytes.value))
            .collect::<Vec<_>>()
    };
    for (backend, other, recorded) in [
        (BackendName::Cuda, BackendName::Vulkan, RTX3090_VULKAN_HEAP),
        (BackendName::Vulkan, BackendName::Cuda, RTX3090_CUDA_USABLE),
    ] {
        for grant in [20 * GB, rtx3090_most_granted(backend) - GB] {
            let topology = topology(&rtx3090_granting(backend, grant));
            assert_consistent(&topology);
            assert_eq!(grant_of(&topology, backend), [Some(grant)], "{backend:?} at {grant}");
            assert_eq!(grant_of(&topology, other), [Some(recorded)], "{other:?} beside {backend:?} at {grant}");
        }
    }
}

#[test]
fn rtx3090_cuda_and_vulkan_share_its_memory_under_their_own_grants() {
    let gpu = rtx3090_uuid();
    let topology = topology(&rtx3090());
    show("Linux, RTX 3090", &topology);
    assert_consistent(&topology);
    let own = device_memory(&topology, gpu);
    let store = topology.store(store_of(&topology, &own)).unwrap();
    // The smallest report of the memory: CUDA's total, below Vulkan's heap.
    assert_eq!(
        store.capacity(),
        Reported::new(RTX3090_CUDA_TOTAL, ReportedBy::CudaTotalMemory)
    );
    let cuda = executor(&topology, BackendName::Cuda, &PhysicalIdentity::Uuid(gpu));
    let vulkan = executor(&topology, BackendName::Vulkan, &PhysicalIdentity::Uuid(gpu));
    assert_eq!(cuda.physical(), vulkan.physical());
    assert_eq!(
        placement(&topology, cuda, Contract::DeviceOnly),
        [(
            own.clone(),
            grant(
                RTX3090_CUDA_USABLE,
                ReportedBy::CudaUsableMemory,
                GrantKind::DeviceOpened,
            )
        )]
    );
    for kind in [Contract::Upload, Contract::Shared] {
        assert_eq!(
            placement(&topology, cuda, kind),
            [(StoreKind::HostRam, None)]
        );
    }
    assert_eq!(
        cuda.paths(Contract::Upload),
        cuda.paths(Contract::Shared)
    );
    // ReBAR: the device-local host-visible type is on the 24 GiB heap, so
    // upload storage shares device storage's path; host storage is host RAM
    // whatever upload storage maps to.
    for kind in [Contract::DeviceOnly, Contract::Upload] {
        assert_eq!(
            placement(&topology, vulkan, kind),
            [(
                own.clone(),
                grant(
                    RTX3090_VULKAN_HEAP,
                    ReportedBy::VulkanHeap,
                    GrantKind::DeviceUnopened,
                )
            )]
        );
    }
    assert_eq!(
        vulkan.paths(Contract::DeviceOnly),
        vulkan.paths(Contract::Upload)
    );
    assert_eq!(
        placement(&topology, vulkan, Contract::Shared),
        [(
            StoreKind::HostRam,
            grant(
                101_123_254_272,
                ReportedBy::VulkanHeap,
                GrantKind::DiscreteHostAperture,
            )
        )]
    );
    assert_eq!(topology.transfer_paths().len(), 4);
}

#[test]
fn gb10_places_every_executor_on_host_ram() {
    let topology = topology(&gb10());
    show("GB10, 128 GB", &topology);
    assert_consistent(&topology);
    assert_eq!(topology.stores().len(), 1);
    let gpu = PhysicalIdentity::Uuid(GB10_UUID);
    let cuda = executor(&topology, BackendName::Cuda, &gpu);
    let vulkan = executor(&topology, BackendName::Vulkan, &gpu);
    for kind in Contract::ALL {
        // CUDA's grant is its total, which on a GB10 is host RAM's capacity.
        assert_eq!(
            placement(&topology, cuda, kind),
            [(
                StoreKind::HostRam,
                grant(
                    GB10_CUDA_TOTAL,
                    ReportedBy::CudaTotalMemory,
                    GrantKind::HostLimit,
                )
            )]
        );
        assert_eq!(
            placement(&topology, vulkan, kind),
            [(
                StoreKind::HostRam,
                grant(
                    GB10_VULKAN_HEAP,
                    ReportedBy::VulkanHeaps,
                    GrantKind::HostBudget,
                )
            )]
        );
    }
    assert!(topology.transfer_paths().is_empty());
}

/// Issue #900 (NVIDIA Jetson Orin Nano Super 8 GB, ARM64 Linux, CUDA 13.2):
/// an integrated Tegra CUDA GPU (`integrated: true`, `CudaMemory::Host`, no
/// dedicated carve-out) places every contract on `StoreKind::HostRam` under
/// `GrantKind::HostLimit` (`CudaTotalMemory`), has no separate `DeviceMemory`
/// store (`vramBytes: null` = Unified), and shares the exact same unified-memory
/// topology contract as Linux GB10 without requiring NVML.
#[test]
fn jetson_orin_nano_8gb_places_integrated_cuda_on_host_ram() {
    const ORIN_HOST: u64 = 7_989_010_432;
    const ORIN_UUID: [u8; 16] = [
        0x09, 0x00, 0x87, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09,
        0x00,
    ];
    let mut reports = linux_host(ORIN_HOST);
    reports.cpu_model = "ARM Cortex-A78AE".into();
    reports.cuda.push(CudaReport {
        uuid: ORIN_UUID,
        luid: None,
        name: "Orin".into(),
        driver: "cuda driver 13.2".into(),
        admission: Ok(()),
        total: ORIN_HOST,
        max_allocation: ORIN_HOST,
        allocation_granularity: CUDA_DEVICE_GRANULARITY,
        integrated: true,
        prefers_direct_prefill: false,
        l2: Some(2 << 20),
        host_node: HostNode::Any,
        memory: CudaMemory::Host,
        kinds: gb10().cuda.remove(0).kinds,
        properties: None,
        peers: Vec::new(),
    });
    let topology = topology(&reports);
    assert_consistent(&topology);
    assert_eq!(topology.stores().len(), 1);
    assert!(matches!(topology.stores()[0].kind(), StoreKind::HostRam));
    let gpu = PhysicalIdentity::Uuid(ORIN_UUID);
    let cuda = executor(&topology, BackendName::Cuda, &gpu);
    assert_eq!(cuda.kind(), ExecutorKind::IntegratedGpu);
    assert_eq!(cuda.availability(), &Availability::Available);
    assert!(topology.shared_ranges_lie_in_device_memory(cuda));
    assert!(topology.upload_covers_device_memory(cuda));
    assert!(!crate::mirrors_upload_to_device(&topology, cuda));
    for kind in Contract::ALL {
        assert_eq!(
            placement(&topology, cuda, kind),
            [(
                StoreKind::HostRam,
                grant(ORIN_HOST, ReportedBy::CudaTotalMemory, GrantKind::HostLimit)
            )]
        );
    }
    assert!(topology.transfer_paths().is_empty());
}

#[test]
fn strix_halo_on_linux_is_granted_its_heaps_together() {
    let topology = topology(&strix_halo_linux());
    show("Strix Halo, Linux (#199; heaps of report 42266)", &topology);
    assert_consistent(&topology);
    assert_eq!(topology.stores().len(), 1);
    let gpu = PhysicalIdentity::Uuid(uuid(STRIX_HALO_LINUX_UUID));
    let vulkan = executor(&topology, BackendName::Vulkan, &gpu);
    for kind in Contract::ALL {
        assert_eq!(
            placement(&topology, vulkan, kind),
            [(
                StoreKind::HostRam,
                grant(
                    STRIX_HALO_LINUX_HEAPS.iter().sum(),
                    ReportedBy::VulkanHeaps,
                    GrantKind::HostBudget,
                )
            )]
        );
    }
}

#[test]
fn strix_halo_on_windows_places_its_dedicated_memory_first() {
    let topology = topology(&strix_halo_windows());
    show(
        "Strix Halo, Windows (#207; heaps of report 52227)",
        &topology,
    );
    assert_consistent(&topology);
    let gpu = uuid(STRIX_HALO_WINDOWS_UUID);
    let radeon = device_memory(&topology, gpu);
    assert_eq!(
        topology
            .store(store_of(&topology, &radeon))
            .unwrap()
            .capacity(),
        Reported::new(
            STRIX_HALO_WINDOWS_DEDICATED,
            ReportedBy::DxgiDedicatedMemory
        )
    );
    let vulkan = topology
        .resolve(ExecutorSelector::Vulkan { uuid: gpu })
        .unwrap();
    assert_eq!(
        topology
            .physical_device(vulkan.physical())
            .unwrap()
            .identity(),
        &PhysicalIdentity::Uuid(gpu)
    );
    let total: u64 = STRIX_HALO_WINDOWS_HEAPS.iter().sum();
    for kind in Contract::ALL {
        assert_eq!(
            placement(&topology, vulkan, kind),
            [
                (
                    radeon.clone(),
                    grant(
                        STRIX_HALO_WINDOWS_DEDICATED,
                        ReportedBy::DxgiDedicatedMemory,
                        GrantKind::HostBudget,
                    )
                ),
                (
                    StoreKind::HostRam,
                    grant(
                        total - STRIX_HALO_WINDOWS_DEDICATED,
                        ReportedBy::VulkanHeapsBeyondDedicated,
                        GrantKind::HostBudget,
                    )
                ),
            ]
        );
    }
    assert_eq!(topology.transfer_paths().len(), 2);
}

#[test]
fn lunar_lake_is_granted_its_one_heap() {
    let topology = topology(&lunar_lake());
    show("Lunar Lake (#206; heap of report 52450)", &topology);
    assert_consistent(&topology);
    assert_eq!(topology.stores().len(), 1);
    let gpu = PhysicalIdentity::Uuid(uuid(LUNAR_LAKE_UUID));
    let vulkan = executor(&topology, BackendName::Vulkan, &gpu);
    assert_eq!(
        placement(&topology, vulkan, Contract::DeviceOnly),
        [(
            StoreKind::HostRam,
            grant(
                LUNAR_LAKE_HEAP,
                ReportedBy::VulkanHeaps,
                GrantKind::HostBudget,
            )
        )]
    );
}

#[test]
fn lunar_lake_on_windows_uses_shared_system_ram_beyond_128mb_dedicated() {
    let topology = topology(&lunar_lake_windows());
    show("Lunar Lake, Windows (#275; Arc 140V 128 MiB dedicated + shared)", &topology);
    assert_consistent(&topology);
    let gpu = uuid(LUNAR_LAKE_UUID);
    let arc = device_memory(&topology, gpu);
    assert_eq!(
        topology.store(store_of(&topology, &arc)).unwrap().capacity(),
        Reported::new(LUNAR_LAKE_WINDOWS_DEDICATED, ReportedBy::DxgiDedicatedMemory)
    );
    let vulkan = topology.resolve(ExecutorSelector::Vulkan { uuid: gpu }).unwrap();
    // LUNAR_LAKE_WINDOWS_HEAP (19.28 GB) exceeds WDDM's DXGI dedicated + shared
    // (128 MiB + 16 GB); the unified HostBudget grant must cap at 128 MiB + 16 GB.
    let expected_shared = LUNAR_LAKE_WINDOWS_HOST / 2;
    assert!(LUNAR_LAKE_WINDOWS_HEAP > LUNAR_LAKE_WINDOWS_DEDICATED + expected_shared);
    for kind in Contract::ALL {
        assert_eq!(
            placement(&topology, vulkan, kind),
            [
                (
                    arc.clone(),
                    grant(
                        LUNAR_LAKE_WINDOWS_DEDICATED,
                        ReportedBy::DxgiDedicatedMemory,
                        GrantKind::HostBudget,
                    )
                ),
                (
                    StoreKind::HostRam,
                    grant(
                        expected_shared,
                        ReportedBy::VulkanHeapsBeyondDedicated,
                        GrantKind::HostBudget,
                    )
                ),
            ]
        );
    }
}

#[test]
fn panther_lake_b390_57pct_shared_override_is_capped_to_wddm_half_ram_plus_dedicated() {
    // Real Intel Arc B390 Win11 (32 GiB LPDDR5x, igvk64.dll 32.0.101.9033):
    // Intel Core Ultra default 57% Shared GPU Memory Override reports
    // SharedSystemMemory = 19,324,372,377 (57% of 33,902,407,680) and
    // Vulkan heap[0] = 19,324,372,377, while WDDM hard-cliffs at
    // 50% RAM + 128 MiB dedicated (~16.125 GiB).
    const B390_HOST: u64 = 33_902_407_680;
    const B390_DEDICATED: u64 = 128 << 20;
    const B390_SHARED_57PCT: u64 = 19_324_372_377;
    let mut reports = windows_host(B390_HOST, STRIX_HALO_WINDOWS_OS);
    reports.adapters.push(crate::reports::AdapterReport {
        luid: LUNAR_LAKE_WINDOWS_LUID,
        dedicated: B390_DEDICATED,
        shared: B390_SHARED_57PCT,
    });
    reports.vulkan.push(vulkan(
        uuid(LUNAR_LAKE_UUID),
        "Intel(R) Arc(TM) B390 GPU",
        "vulkan driver 5 version 101.9033.0",
        true,
        &[(B390_SHARED_57PCT, true)],
        &[&["DL", "DL", "DL|HV|HC", "DL|HV|HC|C"]],
        LUNAR_LAKE_MAX_ALLOCATION,
        Some(LUNAR_LAKE_WINDOWS_LUID),
    ));
    let topo = topology(&reports);
    assert_consistent(&topo);
    let gpu = uuid(LUNAR_LAKE_UUID);
    let arc = device_memory(&topo, gpu);
    let exec = topo.resolve(ExecutorSelector::Vulkan { uuid: gpu }).unwrap();
    let expected_shared = B390_HOST / 2;
    assert_eq!(
        placement(&topo, exec, Contract::DeviceOnly),
        [
            (
                arc,
                grant(B390_DEDICATED, ReportedBy::DxgiDedicatedMemory, GrantKind::HostBudget)
            ),
            (
                StoreKind::HostRam,
                grant(
                    expected_shared,
                    ReportedBy::VulkanHeapsBeyondDedicated,
                    GrantKind::HostBudget,
                )
            ),
        ]
    );
    let total_granted: u64 = topo
        .grant_sources()
        .filter(|(path, _, _)| path.executor() == exec.id())
        .map(|(_, bytes, _)| bytes)
        .sum();
    assert_eq!(total_granted, B390_DEDICATED + expected_shared);
}

#[test]
fn strix_halo_windows_preserves_full_bios_carveout_plus_shared_grant() {
    let topo = topology(&strix_halo_windows());
    assert_consistent(&topo);
    let gpu = uuid(STRIX_HALO_WINDOWS_UUID);
    let exec = topo.resolve(ExecutorSelector::Vulkan { uuid: gpu }).unwrap();
    let expected_total: u64 = STRIX_HALO_WINDOWS_HEAPS.iter().sum();
    let total_granted: u64 = topo
        .grant_sources()
        .filter(|(path, _, _)| path.executor() == exec.id())
        .map(|(_, bytes, _)| bytes)
        .sum();
    assert_eq!(
        total_granted, expected_total,
        "Strix Halo Windows BIOS carve-out (96 GB + 16 GB = 112 GB) must preserve full 110.08 GB Vulkan heaps"
    );
}

#[test]
fn windows_igpu_with_128mb_device_local_and_large_shared_heap_grants_both() {
    const DEDICATED: u64 = 128 << 20;
    const SHARED_HEAP: u64 = 16 * GB;
    let mut reports = windows_host(32 * GB, STRIX_HALO_WINDOWS_OS);
    reports.adapters.push(crate::reports::AdapterReport {
        luid: LUNAR_LAKE_WINDOWS_LUID,
        dedicated: DEDICATED,
        shared: SHARED_HEAP,
    });
    reports.vulkan.push(vulkan(
        uuid(LUNAR_LAKE_UUID),
        "Intel(R) Arc(TM) 140V GPU",
        "vulkan driver 5 version 101.6651.0",
        true,
        &[(DEDICATED, true), (SHARED_HEAP, false)],
        &[&["DL", "DL|HV|HC"], &["HV|HC", "HV|HC|C"]],
        LUNAR_LAKE_MAX_ALLOCATION,
        Some(LUNAR_LAKE_WINDOWS_LUID),
    ));
    let topo = topology(&reports);
    assert_consistent(&topo);
    let gpu = uuid(LUNAR_LAKE_UUID);
    let arc = device_memory(&topo, gpu);
    let exec = topo.resolve(ExecutorSelector::Vulkan { uuid: gpu }).unwrap();
    assert_eq!(
        placement(&topo, exec, Contract::DeviceOnly),
        [
            (
                arc,
                grant(DEDICATED, ReportedBy::DxgiDedicatedMemory, GrantKind::HostBudget)
            ),
            (
                StoreKind::HostRam,
                grant(SHARED_HEAP, ReportedBy::VulkanHeapsBeyondDedicated, GrantKind::HostBudget)
            ),
        ]
    );
}

#[test]
fn an_igpu_and_a_discrete_gpu_are_both_physical_devices() {
    let (igpu, gpu) = (uuid(RYZEN_IGPU_UUID), uuid(RTX4070_UUID));
    let topology = topology(&ryzen_igpu_and_rtx4070());
    show("Ryzen iGPU + RTX 4070 (reports 39430, 51857)", &topology);
    assert_consistent(&topology);
    assert_eq!(topology.physical_devices().len(), 3);
    assert_eq!(topology.stores().len(), 2);
    let on_igpu = executor(
        &topology,
        BackendName::Vulkan,
        &PhysicalIdentity::Uuid(igpu),
    );
    assert_eq!(
        placement(&topology, on_igpu, Contract::DeviceOnly),
        [(
            StoreKind::HostRam,
            grant(
                RYZEN_IGPU_HEAPS.iter().sum(),
                ReportedBy::VulkanHeaps,
                GrantKind::HostBudget,
            )
        )]
    );
    let on_gpu = executor(&topology, BackendName::Vulkan, &PhysicalIdentity::Uuid(gpu));
    assert_eq!(
        placement(&topology, on_gpu, Contract::DeviceOnly),
        [(
            device_memory(&topology, gpu),
            grant(
                RTX4070_HEAP,
                ReportedBy::VulkanHeap,
                GrantKind::DeviceUnopened,
            )
        )]
    );
}

/// Two RTX 3090s, each the RTX 3090 machine's: each gets its own device
/// memory store, and CUDA and Vulkan place device storage on it.
#[test]
fn two_discrete_gpus_have_separate_device_memory_stores() {
    let (first, second) = (rtx3090_uuid(), uuid("D37CB696763FCACE0D8DCBA6B3D100D1"));
    let mut reports = linux_host(RTX3090_HOST);
    reports.cuda.push(rtx3090_cuda(first));
    reports.cuda.push(rtx3090_cuda(second));
    reports.vulkan.push(rtx3090_vulkan(first));
    reports.vulkan.push(rtx3090_vulkan(second));
    let topology = topology(&reports);
    show("2 x RTX 3090", &topology);
    assert_consistent(&topology);
    assert_eq!(topology.stores().len(), 3);
    for each in [first, second] {
        let own = device_memory(&topology, each);
        for backend in [BackendName::Cuda, BackendName::Vulkan] {
            let executor = executor(&topology, backend, &PhysicalIdentity::Uuid(each));
            assert_eq!(
                placement(&topology, executor, Contract::DeviceOnly)[0].0,
                own
            );
        }
    }
}

/// The native kinds a buffer of `contract` is allocated from.
fn natives(
    topology: &DeviceTopology,
    executor: &crate::Executor,
    contract: Contract,
) -> Vec<u32> {
    executor
        .placement(contract)
        .iter()
        .map(|id| topology.kind(*id).unwrap().native().id)
        .collect()
}

/// The rule's outcomes on the recorded topologies:
/// each contract in each shape, by the backend's kind identifiers.
#[test]
fn the_rule_places_every_contract_as_the_spec_states() {
    let reports = rtx3090();
    let discrete = topology(&reports);
    let uuid = PhysicalIdentity::Uuid(rtx3090_uuid());
    let cuda = executor(&discrete, BackendName::Cuda, &uuid);
    let of = |topology, executor| Contract::ALL.map(|contract| natives(topology, executor, contract));
    assert_eq!(
        of(&discrete, cuda),
        [vec![0], vec![1], vec![1], vec![1]]
    );
    let vulkan = executor(&discrete, BackendName::Vulkan, &uuid);
    assert_eq!(
        of(&discrete, vulkan),
        [vec![0], vec![2], vec![5], vec![5]]
    );
    assert!(discrete.first_store(cuda, Contract::Shared) != discrete.first_store(cuda, Contract::DeviceOnly));
    assert!(!discrete.shared_ranges_lie_in_device_memory(cuda));
    assert!(discrete.shares_host_ram_bus(cuda));
    assert!(discrete.shares_host_ram_bus(vulkan));
    let discrete_cpu = discrete
        .executors()
        .iter()
        .find(|executor| executor.backend() == BackendName::Cpu)
        .unwrap();
    assert!(!discrete.shares_host_ram_bus(discrete_cpu));

    let reports = gb10();
    let unified = topology(&reports);
    let uuid = PhysicalIdentity::Uuid(crate::fixtures::GB10_UUID);
    let cuda = executor(&unified, BackendName::Cuda, &uuid);
    assert_eq!(
        of(&unified, cuda),
        [vec![0], vec![1], vec![1], vec![1]]
    );
    assert!(unified.shared_ranges_lie_in_device_memory(cuda));
    assert!(!unified.shares_host_ram_bus(cuda));
    let vulkan = executor(&unified, BackendName::Vulkan, &uuid);
    assert_eq!(
        of(&unified, vulkan),
        [vec![0], vec![2], vec![3], vec![3]]
    );
    assert!(unified.shared_ranges_lie_in_device_memory(vulkan));
    assert!(!unified.shares_host_ram_bus(vulkan));

    let reports = m4_pro();
    let apple = topology(&reports);
    let metal = apple
        .executors()
        .iter()
        .find(|executor| executor.backend() == BackendName::Metal)
        .unwrap();
    assert_eq!(
        of(&apple, metal),
        [vec![0], vec![0], vec![0], vec![0]]
    );
    assert!(apple.shared_ranges_lie_in_device_memory(metal));
    assert!(!apple.shares_host_ram_bus(metal));
}

/// A device-local mappable heap of at most `WINDOW_BYTES` counts as host
/// RAM: upload storage takes the host heap's first type, not the window.
#[test]
fn a_small_bar_counts_as_host_ram() {
    let mut reports = rtx3090_host();
    let mut vulkan = rtx3090_vulkan(rtx3090_uuid());
    vulkan.memory.heaps.push(crate::VulkanHeap {
        bytes: crate::WINDOW_BYTES,
        device_local: true,
    });
    let window = vulkan.memory.heaps.len() - 1;
    vulkan.kinds[2].memory = crate::KindMemory::Heap { index: window, device_local: true, bytes: crate::WINDOW_BYTES };
    reports.vulkan.push(vulkan);
    let topology = topology(&reports);
    let vulkan = executor(
        &topology,
        BackendName::Vulkan,
        &PhysicalIdentity::Uuid(rtx3090_uuid()),
    );
    assert_eq!(
        natives(&topology, vulkan, Contract::Upload),
        [4]
    );
}

#[test]
fn a_discrete_gpu_has_an_access_path_to_host_ram() {
    let gpu = rtx3090_uuid();
    let mut reports = rtx3090_host();
    reports.cuda.push(rtx3090_cuda(gpu));
    let topology = topology(&reports);
    let cuda = executor(&topology, BackendName::Cuda, &PhysicalIdentity::Uuid(gpu));
    assert!(topology
        .access_paths()
        .iter()
        .any(|path| path.executor() == cuda.id() && path.store() == topology.host_ram().id()));
}

#[test]
fn a_served_volume_is_read_into_host_ram_by_the_cpu() {
    let mut reports = rtx3090();
    reports.volumes.push(rtx3090_volume("/models"));
    reports.volumes.push(rtx3090_volume("/cache"));
    let topology = topology(&reports);
    show("Streaming", &topology);
    assert_consistent(&topology);
    let store = volume(&topology, Path::new("/models")).unwrap();
    assert_eq!(volume(&topology, Path::new("/cache")), Some(store));
    let cpu = topology.resolve(ExecutorSelector::HostCpu).unwrap();
    let reads = topology
        .transfer_paths()
        .iter()
        .filter(|path| path.from() == store)
        .collect::<Vec<_>>();
    assert_eq!(reads.len(), 1);
    assert_eq!(
        (reads[0].to(), reads[0].by()),
        (topology.host_ram().id(), cpu.id())
    );
}

#[test]
fn a_machine_has_one_host_ram_store() {
    // A container's cgroup limit is a grant on host RAM, read with its
    // status (the RTX 3090 machine runs under one, and the cgroup fixtures in
    // `host::linux` read them): the structure is the machine's, and the one
    // host RAM store is what the limit bounds.
    let topology = topology(&rtx3090());
    show("Container (rtx3090)", &topology);
    let host_ram = topology
        .stores()
        .iter()
        .filter(|store| *store.kind() == StoreKind::HostRam)
        .map(|store| store.id())
        .collect::<Vec<_>>();
    assert_eq!(host_ram, [topology.host_ram().id()]);
}

#[test]
fn a_vgpu_slice_is_the_device_its_apis_expose() {
    let slice = rtx3090_uuid();
    let topology = topology(&a10_8q());
    show("A10-8Q vGPU slice", &topology);
    assert_consistent(&topology);
    let own = device_memory(&topology, slice);
    assert_eq!(
        topology
            .store(store_of(&topology, &own))
            .unwrap()
            .capacity(),
        Reported::new(A10_8Q_VULKAN_HEAP, ReportedBy::VulkanHeap)
    );
    let cuda = executor(&topology, BackendName::Cuda, &PhysicalIdentity::Uuid(slice));
    let vulkan = executor(
        &topology,
        BackendName::Vulkan,
        &PhysicalIdentity::Uuid(slice),
    );
    assert_eq!(
        placement(&topology, cuda, Contract::DeviceOnly),
        [(
            own.clone(),
            grant(
                A10_8Q_CUDA_USABLE,
                ReportedBy::CudaUsableMemory,
                GrantKind::DeviceOpened,
            )
        )]
    );
    assert_eq!(
        placement(&topology, vulkan, Contract::DeviceOnly),
        [(
            own,
            grant(
                A10_8Q_VULKAN_HEAP,
                ReportedBy::VulkanHeap,
                GrantKind::DeviceUnopened,
            )
        )]
    );
}

/// A Metal device whose memory is its own runs as every such device does:
/// device work's own buffers in its private storage, in that memory under
/// the working set Metal reports as its size, and what the host maps in
/// shared storage, in host RAM.
#[test]
fn a_metal_device_without_unified_memory_places_in_its_own_memory() {
    let topology = topology(&m4_pro_without_unified_memory());
    show("Discrete Metal GPU", &topology);
    let registry = PhysicalIdentity::Registry(M4_PRO_REGISTRY);
    let metal = executor(&topology, BackendName::Metal, &registry);
    assert_eq!(*metal.availability(), Availability::Available);
    let own = StoreKind::DeviceMemory(metal.physical());
    assert_eq!(
        placement(&topology, metal, Contract::DeviceOnly),
        [(
            own,
            grant(
                M4_PRO_WORKING_SET,
                ReportedBy::MetalRecommendedWorkingSet,
                GrantKind::DeviceUnopened,
            )
        )]
    );
    for contract in [Contract::Upload, Contract::Shared, Contract::Words] {
        assert_eq!(placement(&topology, metal, contract), [(StoreKind::HostRam, None)], "{contract:?}");
    }
    assert_consistent(&topology);
}

/// An integrated device's kinds are each charged along every path of its
/// placement, the heaps' one total presented across them; a discrete
/// device's kinds each along the path of the heap they lie on, and its host
/// storage's kinds (host-visible types, imported host pages) along its one
/// path to host RAM.
#[test]
fn integrated_kinds_share_their_paths_but_discrete_kinds_lie_on_their_heaps() {
    let integrated = topology(&strix_halo_windows());
    let gpu = integrated
        .executors()
        .iter()
        .find(|executor| executor.backend() == BackendName::Vulkan)
        .unwrap();
    let placement = gpu.paths(Contract::DeviceOnly);
    assert_eq!(placement.len(), 2);
    for id in gpu.placement(Contract::DeviceOnly) {
        assert_eq!(integrated.kind(*id).unwrap().paths(), placement);
    }
    let mut reports = strix_halo_windows();
    reports.vulkan = vec![rtx3090_vulkan(rtx3090_uuid())];
    let discrete = topology(&reports);
    let vulkan = discrete
        .executors()
        .iter()
        .find(|executor| executor.backend() == BackendName::Vulkan)
        .unwrap();
    let paths = |contract| {
        vulkan
            .placement(contract)
            .iter()
            .map(|id| discrete.kind(*id).unwrap().paths().to_vec())
            .collect::<Vec<_>>()
    };
    let [device] = vulkan.paths(Contract::DeviceOnly) else {
        panic!("one device storage path")
    };
    assert_eq!(paths(Contract::DeviceOnly), [vec![*device]]);
    assert_eq!(
        paths(Contract::Upload),
        [vec![*device]],
        "ReBAR: the device-local heap"
    );
    let [host] = vulkan.paths(Contract::Shared) else {
        panic!("one host storage path")
    };
    assert_eq!(paths(Contract::Shared), [vec![*host]]);
    assert_eq!(
        discrete
            .store(discrete.access_path(*host).unwrap().store())
            .unwrap()
            .kind(),
        &StoreKind::HostRam
    );
}

/// CUDA and Vulkan views reporting one device UUID are one physical device,
/// each keeping its own selector.
#[test]
fn views_sharing_a_device_uuid_are_one_physical_device() {
    let topology = topology(&rtx3090());
    let gpu = rtx3090_uuid();
    let cuda = topology
        .resolve(ExecutorSelector::Cuda { uuid: gpu })
        .unwrap();
    let vulkan = topology
        .resolve(ExecutorSelector::Vulkan { uuid: gpu })
        .unwrap();
    assert_eq!(cuda.physical(), vulkan.physical());
    assert_eq!(
        topology
            .physical_device(cuda.physical())
            .unwrap()
            .identity(),
        &PhysicalIdentity::Uuid(gpu)
    );
    assert_eq!(topology.physical_devices().len(), 2);
    for executor in topology.executors() {
        assert_eq!(
            executor.selector().to_string().parse(),
            Ok(executor.selector())
        );
    }
}

/// A software Vulkan device (lavapipe) beside a GPU's CUDA and Vulkan views
/// is an executor of the host, not a second physical device: the machine
/// has one GPU, and the software device owns no memory of its own.
#[test]
fn a_software_vulkan_device_is_an_executor_of_the_host() {
    let mut reports = rtx3090();
    let software = uuid("6d65736132342e302e340000000000ff");
    let mut lavapipe = crate::fixtures::vulkan(
        software,
        "llvmpipe (LLVM 17.0.6, 256 bits)",
        "vulkan driver MESA_LLVMPIPE version 24.0.9",
        true,
        &[(RTX3090_HOST, true)],
        &[&["DL|HV|HC|C"]],
        1 << 31,
        None,
    );
    lavapipe.kind = crate::model::ExecutorKind::Cpu;
    lavapipe.floor = Err("missing VK_KHR_workgroup_memory_explicit_layout".into());
    reports.vulkan.push(lavapipe);
    let topology = topology(&reports);

    let gpus = topology
        .physical_devices()
        .iter()
        .filter(|physical| !matches!(physical.identity(), PhysicalIdentity::Host { .. }))
        .count();
    assert_eq!(gpus, 1);
    let software = topology
        .resolve(ExecutorSelector::Vulkan { uuid: software })
        .unwrap();
    assert!(matches!(
        topology
            .physical_device(software.physical())
            .unwrap()
            .identity(),
        PhysicalIdentity::Host { .. }
    ));
    assert_eq!(
        topology
            .stores()
            .iter()
            .filter(|store| matches!(store.kind(), StoreKind::DeviceMemory(_)))
            .count(),
        1
    );
    assert_consistent(&topology);
}

/// Whose memory a device's is, discovery decides once from every view's
/// report: views that disagree leave it undecided and make every executor
/// of the device unavailable, with the reason.
#[test]
fn views_that_disagree_on_whose_memory_it_is_make_the_device_unavailable() {
    let mut reports = gb10();
    let topology_agreed = topology(&reports);
    let gpu = PhysicalIdentity::Uuid(GB10_UUID);
    let device = |topology: &DeviceTopology| {
        let cuda = executor(topology, BackendName::Cuda, &gpu);
        topology.physical_device(cuda.physical()).unwrap().memory()
    };
    assert_eq!(device(&topology_agreed), DeviceMemory::Host);
    reports.vulkan[0].memory_is_host = Some(false);
    let disputed = topology(&reports);
    assert_eq!(device(&disputed), DeviceMemory::Undecided);
    for backend in [BackendName::Cuda, BackendName::Vulkan] {
        let executor = executor(&disputed, backend, &gpu);
        assert!(matches!(
            executor.availability(),
            Availability::Unavailable { reason } if reason.contains("differently")
        ));
        assert!(executor
            .paths(Contract::DeviceOnly)
            .is_empty());
    }
}

/// A device none of whose views states whose memory it is stays undecided,
/// and its executors say that none states it rather than that they disagree.
#[test]
fn a_device_no_view_states_the_memory_of_is_undecided_for_that_reason() {
    let mut reports = gb10();
    reports.cuda.clear();
    reports.vulkan[0].memory_is_host = None;
    let topology = topology(&reports);
    let gpu = PhysicalIdentity::Uuid(GB10_UUID);
    let vulkan = executor(&topology, BackendName::Vulkan, &gpu);
    assert_eq!(
        topology
            .physical_device(vulkan.physical())
            .unwrap()
            .memory(),
        DeviceMemory::Undecided
    );
    assert!(matches!(
        vulkan.availability(),
        Availability::Unavailable { reason } if reason.contains("no backend reports")
    ));
    assert!(vulkan.paths(Contract::DeviceOnly).is_empty());
}

/// On Windows WDDM, a discrete CUDA device matched to a DXGI adapter retains
/// its physical usable VRAM as static grant capacity while attaching a live
/// `GrantSource::DxgiLocalBudget` so status readings enforce WDDM's dynamic
/// local budget without freezing discovery-time dips (#382).
#[test]
fn windows_wddm_discrete_cuda_keeps_physical_grant_and_attaches_live_dxgi_source() {
    let mut reports = rtx3090_host();
    let uuid = rtx3090_uuid();
    let luid = [0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0];
    let mut cuda_report = rtx3090_cuda(uuid);
    cuda_report.luid = Some(luid);
    cuda_report.memory = crate::reports::CudaMemory::Own {
        usable: Ok(15 * GB),
    };
    reports.cuda.push(cuda_report);
    reports.adapters.push(crate::reports::AdapterReport {
        luid,
        dedicated: 16 * GB,
        shared: 32 * GB,
    });

    let topology = topology(&reports);
    assert_consistent(&topology);
    let gpu = PhysicalIdentity::Uuid(uuid);
    let cuda = executor(&topology, BackendName::Cuda, &gpu);
    assert!(cuda.is_wddm(), "CUDA device with an adapter LUID is Windows WDDM");
    let cpu = topology
        .executors()
        .iter()
        .find(|exec| exec.backend() == BackendName::Cpu)
        .expect("CPU executor exists");
    assert!(!cpu.is_wddm(), "CPU executor is never WDDM");
    let linux_rtx = crate::fixtures::recorded::rtx3090();
    let linux_cuda = linux_rtx
        .executors()
        .iter()
        .find(|exec| exec.backend() == BackendName::Cuda)
        .expect("Linux RTX 3090 CUDA executor exists");
    assert!(!linux_cuda.is_wddm(), "CUDA device without an adapter LUID (Linux / TCC) is not WDDM");
    let device_path = topology
        .access_path(cuda.paths(Contract::DeviceOnly)[0])
        .expect("CUDA DeviceOnly path exists");
    let grant = device_path.grant().expect("discrete CUDA path is granted");
    assert_eq!(grant.bytes.value, 15 * GB);
    assert_eq!(grant.bytes.by, ReportedBy::CudaUsableMemory);
    assert_eq!(grant.kind, GrantKind::DeviceOpened);
    assert_eq!(
        device_path.grant_source(),
        Some((15 * GB, &crate::GrantSource::DxgiLocalBudget { luid }))
    );
}

/// The dedicated memory the OS reports for an adapter applies to every view
/// of a device whose memory is the host's, CUDA's included, matched by its
/// LUID: it is placed first, under the lesser of it and the view's own
/// total, then host RAM under what the total leaves.
#[test]
fn every_view_of_a_device_whose_memory_is_the_hosts_places_its_dedicated_memory_first() {
    let mut reports = gb10();
    let luid = [0x42, 0x01, 0, 0, 0, 0, 0, 0];
    let dedicated = 32 * GB;
    reports.adapters.push(crate::reports::AdapterReport {
        luid,
        dedicated,
        shared: GB10_HOST / 2,
    });
    reports.cuda[0].luid = Some(luid);
    let topology = topology(&reports);
    assert_consistent(&topology);
    let own = device_memory(&topology, GB10_UUID);
    let gpu = PhysicalIdentity::Uuid(GB10_UUID);
    let cuda = executor(&topology, BackendName::Cuda, &gpu);
    let vulkan = executor(&topology, BackendName::Vulkan, &gpu);
    assert_eq!(
        placement(&topology, cuda, Contract::DeviceOnly),
        [
            (
                own.clone(),
                grant(
                    dedicated,
                    ReportedBy::DxgiDedicatedMemory,
                    GrantKind::HostLimit,
                )
            ),
            (
                StoreKind::HostRam,
                grant(
                    GB10_CUDA_TOTAL - dedicated,
                    ReportedBy::CudaTotalBeyondDedicated,
                    GrantKind::HostLimit,
                )
            ),
        ]
    );
    assert_eq!(
        placement(&topology, vulkan, Contract::DeviceOnly),
        [
            (
                own,
                grant(
                    dedicated,
                    ReportedBy::DxgiDedicatedMemory,
                    GrantKind::HostBudget,
                )
            ),
            (
                StoreKind::HostRam,
                grant(
                    GB10_VULKAN_HEAP - dedicated,
                    ReportedBy::VulkanHeapsBeyondDedicated,
                    GrantKind::HostBudget,
                )
            ),
        ]
    );
}

/// WDDM issues an adapter a new LUID each boot. The LUID only matches the
/// adapter's dedicated memory, so a reboot changes neither the graph nor a
/// measurement key.
#[test]
fn a_new_adapter_luid_changes_no_identity() {
    let reboot = |luid: [u8; 8]| {
        let mut reports = strix_halo_windows();
        reports.adapters[0].luid = luid;
        reports.vulkan[0].memory.luid = Some(luid);
        topology(&reports)
    };
    let before = reboot(STRIX_HALO_WINDOWS_LUID);
    let after = reboot([0x7f, 0x42, 0x02, 0, 0, 0, 0, 0]);
    assert_eq!(before.normalized(), after.normalized());
    let gpu = uuid(STRIX_HALO_WINDOWS_UUID);
    let identity = |topology: &DeviceTopology| {
        let vulkan = topology
            .resolve(ExecutorSelector::Vulkan { uuid: gpu })
            .unwrap();
        topology
            .physical_device(vulkan.physical())
            .unwrap()
            .identity()
            .clone()
    };
    assert_eq!(identity(&before), PhysicalIdentity::Uuid(gpu));
    assert_eq!(identity(&after), PhysicalIdentity::Uuid(gpu));
}

/// The CPU's identity is its reported hardware, not only the OS build: a
/// change of either is a new executor identity, and so a new measurement
/// key.
#[test]
fn cpu_hardware_changes_change_the_cpu_executor_identity() {
    let mut reports = m4_pro();
    let identity = |reports: &Reports| {
        let topology = topology(reports);
        let cpu = topology.resolve(ExecutorSelector::HostCpu).unwrap().id();
        topology.executor_identity(cpu).unwrap()
    };
    let before = identity(&reports);
    assert_eq!(identity(&reports), before);
    reports.cpu.identity.push_str(";processor-revision-changed");
    assert_ne!(identity(&reports), before);
}

/// A device's cache is what an API reports for it: the host's is its CPU's
/// last-level total, a GPU's is its CUDA L2 for its CUDA and Vulkan views
/// alike, and a device no API reports one for gets [`CacheSize::UNREPORTED`].
#[test]
fn a_device_carries_the_cache_its_apis_report() {
    let topology = topology(&gb10());
    let cache = |identity: &PhysicalIdentity| {
        topology
            .physical_devices()
            .iter()
            .find(|device| device.identity() == identity)
            .unwrap()
            .cache()
    };
    let host = topology.host_device().identity().clone();
    assert!(matches!(host, PhysicalIdentity::Host { .. }));
    assert_eq!(
        cache(&host),
        CacheSize {
            bytes: crate::fixtures::GB10_CPU_CACHE,
            is_last_level: true,
        }
    );
    assert_eq!(
        cache(&PhysicalIdentity::Uuid(GB10_UUID)),
        CacheSize {
            bytes: crate::fixtures::GB10_CUDA_L2,
            is_last_level: false,
        }
    );
    let mac = crate::fixtures::topology(&m4_pro());
    assert_eq!(
        mac.host_device().cache(),
        CacheSize {
            bytes: crate::fixtures::M4_PRO_CPU_CACHE,
            is_last_level: false,
        }
    );
    let mut vulkan_only = gb10();
    vulkan_only.cuda.clear();
    let topology = crate::fixtures::topology(&vulkan_only);
    let gpu = topology
        .physical_devices()
        .iter()
        .find(|device| *device.identity() == PhysicalIdentity::Uuid(GB10_UUID))
        .unwrap();
    assert_eq!(gpu.cache(), CacheSize::UNREPORTED);
}

/// Static host metadata is carried on `topology.host()`, and `topology.host_device()`
/// returns the host physical device.
#[test]
fn host_metadata_and_host_device_are_exposed_on_topology() {
    let mut reports = m4_pro();
    reports.system = SystemIdentity {
        identity: Some(HardwareIdentity {
            manufacturer: "Apple".into(),
            model: "Mac16,7".into(),
            family: Some("MacBook Pro".into()),
            version: None,
        }),
        form_factor: FormFactor::Portable,
        name: Some("MacBook Pro".into()),
    };
    let topology = topology(&reports);
    let host = topology.host();
    assert_eq!(
        host.identity,
        format!("{};ram={}", reports.cpu.identity, reports.host.value)
    );
    assert_eq!(host.cpu_model, "Apple M4 Pro");
    assert_eq!(host.os_build, crate::fixtures::M4_PRO_OS);
    assert_eq!(host.page_bytes, 16384);
    assert_eq!(host.processors, reports.processors);
    assert_eq!(host.system, reports.system);

    let device = topology.host_device();
    assert_eq!(device, &topology.physical_devices()[0]);
    assert_eq!(
        device.identity(),
        &PhysicalIdentity::Host {
            machine: host.identity.clone(),
        }
    );
    assert_eq!(device.memory(), DeviceMemory::Host);
    assert_eq!(device.host_node(), HostNode::Any);
}

/// Every backend and memory-ownership combination receives its semantic `GrantKind`.
#[test]
fn grant_kind_matches_each_backend_and_memory_ownership() {
    let grant_kind = |topology: &DeviceTopology, backend: BackendName, identity: &PhysicalIdentity| {
        let exec = executor(topology, backend, identity);
        placement(topology, exec, Contract::DeviceOnly)
            .into_iter()
            .map(|(_, grant)| grant.unwrap().kind)
            .collect::<Vec<_>>()
    };

    let metal_id = PhysicalIdentity::Registry(M4_PRO_REGISTRY);
    assert_eq!(
        grant_kind(&topology(&m4_pro()), BackendName::Metal, &metal_id),
        [GrantKind::Wired]
    );
    assert_eq!(
        grant_kind(
            &topology(&m4_pro_without_unified_memory()),
            BackendName::Metal,
            &metal_id,
        ),
        [GrantKind::DeviceUnopened]
    );

    let gb10_id = PhysicalIdentity::Uuid(GB10_UUID);
    let gb10_topology = topology(&gb10());
    assert_eq!(
        grant_kind(&gb10_topology, BackendName::Cuda, &gb10_id),
        [GrantKind::HostLimit]
    );
    assert_eq!(
        grant_kind(&gb10_topology, BackendName::Vulkan, &gb10_id),
        [GrantKind::HostBudget]
    );

    let rtx_id = PhysicalIdentity::Uuid(rtx3090_uuid());
    let rtx_topology = topology(&rtx3090());
    assert_eq!(
        grant_kind(&rtx_topology, BackendName::Cuda, &rtx_id),
        [GrantKind::DeviceOpened]
    );
    assert_eq!(
        grant_kind(&rtx_topology, BackendName::Vulkan, &rtx_id),
        [GrantKind::DeviceUnopened]
    );
}

/// Host NUMA affinity reported on CUDA or Vulkan views propagates onto the physical device.
#[test]
fn host_node_propagates_from_cuda_and_vulkan_reports() {
    let gpu = PhysicalIdentity::Uuid(rtx3090_uuid());
    let node_of = |reports: &Reports| {
        let topology = topology(reports);
        topology
            .physical_devices()
            .iter()
            .find(|device| device.identity() == &gpu)
            .unwrap()
            .host_node()
    };

    let mut reports = rtx3090();
    assert_eq!(node_of(&reports), HostNode::Any);

    reports.cuda[0].host_node = HostNode::Node(1);
    assert_eq!(node_of(&reports), HostNode::Node(1));

    reports.cuda[0].host_node = HostNode::Any;
    reports.vulkan[0].host_node = HostNode::Node(2);
    assert_eq!(node_of(&reports), HostNode::Node(2));

    reports.cuda.clear();
    assert_eq!(node_of(&reports), HostNode::Node(2));
}

/// A driver update changes the identity of that driver's executor only.
#[test]
fn a_driver_update_changes_only_its_executor_identity() {
    let gpu = PhysicalIdentity::Uuid(rtx3090_uuid());
    let identities = |driver: &str| {
        let topology = rtx3090_topology(driver);
        [BackendName::Cpu, BackendName::Cuda, BackendName::Vulkan].map(|backend| {
            let executor = match backend {
                BackendName::Cpu => topology.resolve(ExecutorSelector::HostCpu).unwrap(),
                backend => executor(&topology, backend, &gpu),
            };
            topology.executor_identity(executor.id()).unwrap()
        })
    };
    let [cpu, cuda, vulkan] = identities(RTX3090_VULKAN_DRIVER);
    let [cpu_after, cuda_after, vulkan_after] = identities("vulkan driver 4 version 616.92.0");
    assert_eq!((cpu, cuda), (cpu_after, cuda_after));
    assert_ne!(vulkan, vulkan_after);
    assert_eq!(vulkan_after.driver, "vulkan driver 4 version 616.92.0");
    assert_eq!(vulkan.physical, gpu);
}

/// The rtx3090 machine with Vulkan driver `driver`.
fn rtx3090_topology(driver: &str) -> Arc<DeviceTopology> {
    let mut reports = rtx3090();
    reports.vulkan[0].driver = driver.into();
    Arc::new(topology(&reports))
}

/// Discrete Vulkan devices retain their physical heap size on both the
/// `DeviceMemory` store and the static `DeviceOnly` grant, with a live
/// `GrantSource::VulkanHeaps` so `VK_EXT_memory_budget` is always sampled
/// dynamically rather than frozen at discovery time (#382).
#[test]
fn vulkan_discrete_grant_keeps_physical_heap_capacity_with_live_budget_source() {
    const HEAP_BYTES: u64 = 9_126_805_504; // 8.50 GiB AMD V710 device-local heap

    let mut reports = rtx3090_host();
    let mut vulkan = rtx3090_vulkan(rtx3090_uuid());
    vulkan.memory.heaps[0].bytes = HEAP_BYTES;
    for kind in &mut vulkan.kinds {
        if let crate::KindMemory::Heap { index: 0, bytes, .. } = &mut kind.memory {
            *bytes = HEAP_BYTES;
        }
    }
    reports.vulkan.push(vulkan);

    let topo = topology(&reports);
    let gpu = PhysicalIdentity::Uuid(rtx3090_uuid());
    let exec = executor(&topo, BackendName::Vulkan, &gpu);
    let path = topo
        .access_path(exec.paths(Contract::DeviceOnly)[0])
        .expect("Vulkan device-local access path");
    let store = topo.store(path.store()).expect("device-local store");
    assert_eq!(
        store.capacity(),
        Reported::new(HEAP_BYTES, ReportedBy::VulkanHeap),
        "physical DeviceMemory store retains full VRAM heap size"
    );
    assert_eq!(
        path.grant().expect("Vulkan grant").bytes,
        Reported::new(HEAP_BYTES, ReportedBy::VulkanHeap),
        "Vulkan DeviceOnly static grant retains physical heap size"
    );
    assert_eq!(
        path.grant_source(),
        Some((
            HEAP_BYTES,
            &crate::GrantSource::VulkanHeaps {
                uuid: rtx3090_uuid(),
                heaps: vec![0],
                before: 0,
            }
        ))
    );
    assert!(
        !exec.is_wddm(),
        "Vulkan device without an adapter LUID (Linux) must not report is_wddm()"
    );
}

/// Non-CPU Vulkan executors whose adapter LUID (`deviceLUIDValid`) matches a
/// Windows DXGI adapter in `Reports::adapters` run under Windows WDDM
/// (`Executor::is_wddm() == true`), matching CUDA parity; Linux Vulkan
/// (`luid: None`), unmatched LUIDs (e.g. WSL2 with no DXGI adapters), and
/// software CPU Vulkan (`ExecutorKind::Cpu`) report `is_wddm() == false`.
#[test]
fn windows_vulkan_with_adapter_luid_reports_is_wddm() {
    let luid = [0x9a, 0x6d, 0, 0, 0, 0, 0, 0];
    let mut reports = rtx3090_host();
    let uuid = rtx3090_uuid();
    let mut discrete_vk = rtx3090_vulkan(uuid);
    discrete_vk.memory.luid = Some(luid);
    reports.vulkan.push(discrete_vk);
    reports.adapters.push(crate::reports::AdapterReport {
        luid,
        dedicated: RTX3090_VULKAN_HEAP,
        shared: 32 * GB,
    });

    let mut cpu_vk = rtx3090_vulkan([0xee; 16]);
    cpu_vk.kind = crate::ExecutorKind::Cpu;
    cpu_vk.memory_is_host = Some(true);
    cpu_vk.memory.luid = Some(luid);
    reports.vulkan.push(cpu_vk);

    let topo = topology(&reports);
    let discrete = executor(&topo, BackendName::Vulkan, &PhysicalIdentity::Uuid(uuid));
    assert!(
        discrete.is_wddm(),
        "discrete Windows Vulkan GPU with DXGI-matched adapter LUID must report is_wddm()"
    );
    assert!(
        discrete.uses_wddm_scheduler(),
        "native Windows WDDM Vulkan GPU must report uses_wddm_scheduler()"
    );
    assert_eq!(discrete.wddm_mode(), crate::WddmMode::Native);
    let sw_vk = topo
        .executors()
        .iter()
        .find(|exec| exec.backend() == BackendName::Vulkan && exec.kind() == crate::ExecutorKind::Cpu)
        .expect("CPU Vulkan executor exists");
    assert!(
        !sw_vk.is_wddm(),
        "software CPU Vulkan executor must never report is_wddm()"
    );
    assert!(
        !sw_vk.uses_wddm_scheduler(),
        "software CPU Vulkan executor must never report uses_wddm_scheduler()"
    );
    assert_eq!(sw_vk.wddm_mode(), crate::WddmMode::None);

    let strix_win = crate::fixtures::recorded::strix_halo_windows();
    let integrated_win = strix_win
        .executors()
        .iter()
        .find(|exec| exec.backend() == BackendName::Vulkan)
        .expect("Windows integrated Vulkan executor");
    assert!(
        integrated_win.is_wddm(),
        "integrated Windows Vulkan GPU with DXGI-matched adapter LUID must report is_wddm()"
    );
    assert!(integrated_win.uses_wddm_scheduler());
    assert_eq!(integrated_win.wddm_mode(), crate::WddmMode::Native);

    let linux_rtx = crate::fixtures::recorded::rtx3090();
    let linux_vk = linux_rtx
        .executors()
        .iter()
        .find(|exec| exec.backend() == BackendName::Vulkan)
        .expect("Linux RTX 3090 Vulkan executor");
    assert!(
        !linux_vk.is_wddm(),
        "Linux Vulkan GPU without adapter LUID must report is_wddm() == false"
    );
    assert!(
        !linux_vk.uses_wddm_scheduler(),
        "Linux Vulkan GPU without adapter LUID must report uses_wddm_scheduler() == false"
    );
    assert_eq!(linux_vk.wddm_mode(), crate::WddmMode::None);
}

/// Issue #986 + #1034: On WSL2 (`/dev/dxg`), NVIDIA's `libcuda.so` passthrough
/// (and WSL2 Vulkan over `/dev/dxg`) returns a Windows host adapter LUID while
/// Linux discovery leaves `Reports::adapters` empty (no Windows DXGI).
/// Because Windows DXGI / VidMm memory accounting requires a matched DXGI
/// adapter in `Reports::adapters`, WSL2 reports `is_wddm() == false` and
/// attaches no `DxgiLocalBudget` `grant_source()` (#986). Because GPU
/// submissions still execute under Windows WDDM VidSch, WSL2 reports
/// `wddm_mode() == WddmMode::Paravirtual` and `uses_wddm_scheduler() == true`
/// (#1034).
#[test]
fn wsl2_cuda_with_luid_and_no_dxgi_adapters_is_not_wddm() {
    let mut reports = rtx3090_host();
    let uuid = rtx3090_uuid();
    let luid = [0x50, 0x70, 0x74, 0x69, 0, 0, 0, 0];
    let mut cuda_report = rtx3090_cuda(uuid);
    cuda_report.luid = Some(luid);
    cuda_report.total = 17_066_360_832;
    cuda_report.max_allocation = 17_066_360_832;
    cuda_report.memory = crate::reports::CudaMemory::Own {
        usable: Ok(17_066_360_832),
    };
    reports.cuda.push(cuda_report);
    let mut vk_report = rtx3090_vulkan(uuid);
    vk_report.memory.luid = Some(luid);
    reports.vulkan.push(vk_report);
    assert!(
        reports.adapters.is_empty(),
        "Linux / WSL2 reports no Windows DXGI adapters"
    );

    let topo = topology(&reports);
    assert_consistent(&topo);
    let cuda = executor(&topo, BackendName::Cuda, &PhysicalIdentity::Uuid(uuid));
    assert_eq!(cuda.wddm_mode(), crate::WddmMode::Paravirtual);
    assert!(
        !cuda.is_wddm(),
        "WSL2 CUDA with LUID and empty DXGI adapters must not be classified as native DXGI WDDM (#986)"
    );
    assert!(
        cuda.uses_wddm_scheduler(),
        "WSL2 CUDA with Windows host LUID still executes under WDDM VidSch (#1034)"
    );
    let device_path = topo
        .access_path(cuda.paths(Contract::DeviceOnly)[0])
        .expect("CUDA DeviceOnly path exists");
    assert_eq!(
        device_path.grant_source(),
        None,
        "WSL2 CUDA with no matched DXGI adapter must not attach DxgiLocalBudget"
    );
    let grant = device_path.grant().expect("discrete CUDA path is granted");
    assert_eq!(grant.bytes.value, 17_066_360_832);
    assert_eq!(grant.bytes.by, ReportedBy::CudaUsableMemory);

    let vk = executor(&topo, BackendName::Vulkan, &PhysicalIdentity::Uuid(uuid));
    assert_eq!(vk.wddm_mode(), crate::WddmMode::Paravirtual);
    assert!(
        !vk.is_wddm(),
        "WSL2 Vulkan with LUID and empty DXGI adapters must not be classified as native DXGI WDDM"
    );
    assert!(
        vk.uses_wddm_scheduler(),
        "WSL2 Vulkan with Windows host LUID still executes under WDDM VidSch"
    );
    assert_eq!(
        vk.limits().allocations().target_pool_objects,
        0,
        "WSL2 Vulkan with no matched DXGI adapter keeps target_pool_objects == 0"
    );
}

/// Unified Vulkan devices retain the physical sum of their heaps on static
/// `HostBudget` grants, attaching live `GrantSource::VulkanHeaps` so
/// `VK_EXT_memory_budget` is always read dynamically (#382).
#[test]
fn vulkan_unified_grant_keeps_physical_heap_total_with_live_budget_source() {
    let reports = strix_halo_windows();
    let expected_total: u64 = reports.vulkan[0]
        .memory
        .heaps
        .iter()
        .map(|heap| heap.bytes)
        .sum();
    let topo = topology(&reports);
    let exec = topo
        .executors()
        .iter()
        .find(|exec| exec.backend() == BackendName::Vulkan)
        .expect("unified Vulkan executor");
    let granted_total: u64 = exec
        .paths(Contract::DeviceOnly)
        .iter()
        .map(|&id| {
            let path = topo.access_path(id).unwrap();
            assert!(
                matches!(path.grant_source(), Some((_, crate::GrantSource::VulkanHeaps { .. }))),
                "unified Vulkan path carries live VulkanHeaps source"
            );
            path.grant().unwrap().bytes.value
        })
        .sum();
    assert_eq!(granted_total, expected_total);
}

/// Pairwise GPU-to-GPU transfer paths carry `Some(InterconnectKind)` derived
/// from `CudaPeerReport`, while host↔device and volume→host paths carry `None`.
#[test]
fn pairwise_gpu_transfer_paths_carry_interconnect_kind() {
    use crate::{CudaPeerReport, InterconnectKind};

    let uuid0 = rtx3090_uuid();
    let mut uuid1 = uuid0;
    uuid1[15] ^= 0x01;
    let mut uuid2 = uuid0;
    uuid2[15] ^= 0x02;

    let mut gpu0 = rtx3090_cuda(uuid0);
    let mut gpu1 = rtx3090_cuda(uuid1);
    let mut gpu2 = rtx3090_cuda(uuid2);

    // 0 <-> 1: NVLink (P2P + native atomics)
    // 0 <-> 2: PCIe P2P (P2P, no native atomics)
    // 1 <-> 2: HostStaged (no P2P)
    gpu0.peers = vec![
        CudaPeerReport {
            peer_uuid: uuid1,
            can_access_peer: true,
            native_atomic_supported: true,
            performance_rank: Some(0),
            cuda_array_access_supported: true,
        },
        CudaPeerReport {
            peer_uuid: uuid2,
            can_access_peer: true,
            native_atomic_supported: false,
            performance_rank: Some(1),
            cuda_array_access_supported: true,
        },
    ];
    gpu1.peers = vec![
        CudaPeerReport {
            peer_uuid: uuid0,
            can_access_peer: true,
            native_atomic_supported: true,
            performance_rank: Some(0),
            cuda_array_access_supported: true,
        },
        CudaPeerReport {
            peer_uuid: uuid2,
            can_access_peer: false,
            native_atomic_supported: false,
            performance_rank: None,
            cuda_array_access_supported: false,
        },
    ];
    gpu2.peers = vec![
        CudaPeerReport {
            peer_uuid: uuid0,
            can_access_peer: true,
            native_atomic_supported: false,
            performance_rank: Some(1),
            cuda_array_access_supported: true,
        },
        CudaPeerReport {
            peer_uuid: uuid1,
            can_access_peer: false,
            native_atomic_supported: false,
            performance_rank: None,
            cuda_array_access_supported: false,
        },
    ];

    let mut reports = rtx3090_host();
    reports.cuda.push(gpu0);
    reports.cuda.push(gpu1);
    reports.cuda.push(gpu2);

    let topo = topology(&reports);
    assert_consistent(&topo);

    let store_of = |uuid: [u8; 16]| {
        let exec = executor(&topo, BackendName::Cuda, &PhysicalIdentity::Uuid(uuid));
        let store = topo
            .stores()
            .iter()
            .find(|s| matches!(s.kind(), StoreKind::DeviceMemory(p) if *p == exec.physical()))
            .expect("discrete GPU device-memory store");
        (exec.id(), store.id())
    };
    let (e0, s0) = store_of(uuid0);
    let (e1, s1) = store_of(uuid1);
    let (e2, s2) = store_of(uuid2);

    let find_interconnect = |from, to, by| {
        topo.transfer_paths()
            .iter()
            .find(|p| p.from() == from && p.to() == to && p.by() == by)
            .expect("expected transfer path")
            .interconnect()
    };

    assert_eq!(find_interconnect(s0, s1, e0), Some(InterconnectKind::NvLink));
    assert_eq!(find_interconnect(s1, s0, e1), Some(InterconnectKind::NvLink));
    assert_eq!(find_interconnect(s0, s2, e0), Some(InterconnectKind::PcieP2p));
    assert_eq!(find_interconnect(s2, s0, e2), Some(InterconnectKind::PcieP2p));
    assert_eq!(find_interconnect(s1, s2, e1), Some(InterconnectKind::HostStaged));
    assert_eq!(find_interconnect(s2, s1, e2), Some(InterconnectKind::HostStaged));

    // All HostRam <-> DeviceMemory and Volume -> HostRam paths have interconnect == None.
    let host_ram = topo.host_ram().id();
    for path in topo.transfer_paths() {
        let involves_host = path.from() == host_ram || path.to() == host_ram;
        if involves_host {
            assert_eq!(path.interconnect(), None);
        } else {
            assert!(path.interconnect().is_some());
        }
    }

    // Single GPU has zero GPU-to-GPU transfer paths.
    let single = topology(&rtx3090());
    assert!(single
        .transfer_paths()
        .iter()
        .all(|p| p.interconnect().is_none()));
}

/// Intel Arrow Lake / Meteor Lake non-LLC Mesa ANV (#423): memory types split
/// into `DL` (type 0), `DL|HV|HC` (type 1, uncached coherent), and `DL|HV|C`
/// (type 2, non-coherent cached) with zero `HV|HC|C` types. Every contract
/// places, `Shared` and `Words` fall back to coherent uncached `DL|HV|HC`
/// (never non-coherent `DL|HV|C`), and the executor is `Available`.
#[test]
fn arrow_lake_anv_without_cached_coherent_places_all_contracts_on_coherent_uncached() {
    let topo = topology(&arrow_lake_linux());
    show("Arrow Lake / Arc 140T Linux ANV (#423)", &topo);
    assert_consistent(&topo);

    let gpu = PhysicalIdentity::Uuid(uuid(ARROW_LAKE_LINUX_UUID));
    let vk = executor(&topo, BackendName::Vulkan, &gpu);
    assert_eq!(*vk.availability(), Availability::Available);

    // Type 0 = DL (Reach::Device), type 1 = DL|HV|HC (Mapped Uncached),
    // type 2 = DL|HV|C (non-coherent -> Reach::Device, never mapped).
    assert_eq!(natives(&topo, vk, Contract::DeviceOnly), [0]);
    assert_eq!(natives(&topo, vk, Contract::Upload), [1]);
    assert_eq!(natives(&topo, vk, Contract::Shared), [1]);
    assert_eq!(natives(&topo, vk, Contract::Words), [1]);

    for contract in [Contract::Upload, Contract::Shared, Contract::Words] {
        let kind = topo.kind(vk.placement(contract)[0]).unwrap();
        assert_eq!(
            kind.reach(),
            crate::Reach::Mapped {
                reads: crate::HostReads::Uncached,
            },
            "{contract:?} must use coherent uncached memory, never non-coherent DL|HV|C"
        );
    }
    for contract in Contract::ALL {
        assert_eq!(
            placement(&topo, vk, contract),
            [(
                StoreKind::HostRam,
                grant(
                    ARROW_LAKE_LINUX_HEAP,
                    ReportedBy::VulkanHeaps,
                    GrantKind::HostBudget,
                )
            )]
        );
    }
    assert!(topo.shared_ranges_lie_in_device_memory(vk));
}

/// Discrete Vulkan GPU without any `HOST_CACHED` type, exposing both a
/// device-local ReBAR heap (`DL`, `DL|HV|HC`) and a host heap (`HV|HC`):
/// `Upload` stays on ReBAR VRAM (`Lies::Own`), while `Shared` and `Words`
/// prefer host RAM (`Lies::Host`) over ReBAR VRAM so `shared_ranges_lie_in_device_memory`
/// remains false and host-tier allocations land on the host heap.
#[test]
fn discrete_gpu_without_cached_prefers_host_over_own_for_shared_and_words() {
    let gpu_uuid = [0x99; 16];
    let vram = 16 * GB;
    let host_heap = 32 * GB;
    let mut reports = rtx3090_host();
    reports.vulkan.push(vulkan(
        gpu_uuid,
        "Discrete GPU without HOST_CACHED",
        "vulkan driver 1",
        false,
        &[(vram, true), (host_heap, false)],
        &[&["DL", "DL|HV|HC"], &["HV|HC"]],
        vram,
        None,
    ));

    let topo = topology(&reports);
    assert_consistent(&topo);

    let gpu = PhysicalIdentity::Uuid(gpu_uuid);
    let vk = executor(&topo, BackendName::Vulkan, &gpu);
    assert_eq!(*vk.availability(), Availability::Available);
    assert_eq!(natives(&topo, vk, Contract::DeviceOnly), [0]);
    assert_eq!(natives(&topo, vk, Contract::Upload), [1]);
    assert_eq!(natives(&topo, vk, Contract::Shared), [2]);
    assert_eq!(natives(&topo, vk, Contract::Words), [2]);

    assert_eq!(
        placement(&topo, vk, Contract::Shared),
        [(
            StoreKind::HostRam,
            grant(host_heap, ReportedBy::VulkanHeap, GrantKind::DiscreteHostAperture)
        )]
    );
    assert_eq!(
        placement(&topo, vk, Contract::Words),
        [(
            StoreKind::HostRam,
            grant(host_heap, ReportedBy::VulkanHeap, GrantKind::DiscreteHostAperture)
        )]
    );
    assert!(!topo.shared_ranges_lie_in_device_memory(vk));
}

/// Single-heap discrete vGPU (`a10_8q`: `&[&["DL", "DL|HV|HC"]]`, no host
/// heap and no `HOST_CACHED` type) places all 4 contracts cleanly on Vulkan,
/// falling back to `DL|HV|HC` (`Lies::Own`) for `Shared` and `Words`.
#[test]
fn a10_8q_vulkan_places_all_four_contracts() {
    let topo = topology(&a10_8q());
    assert_consistent(&topo);

    let slice = PhysicalIdentity::Uuid(rtx3090_uuid());
    let vk = executor(&topo, BackendName::Vulkan, &slice);
    assert_eq!(*vk.availability(), Availability::Available);
    assert_eq!(natives(&topo, vk, Contract::DeviceOnly), [0]);
    assert_eq!(natives(&topo, vk, Contract::Upload), [1]);
    assert_eq!(natives(&topo, vk, Contract::Shared), [1]);
    assert_eq!(natives(&topo, vk, Contract::Words), [1]);
}

/// Regression: every recorded Vulkan GPU that exposes a `HOST_CACHED` coherent
/// memory type (`HV|HC|C`) keeps bit-for-bit identical `Cached` placements for
/// `Shared` and `Words` (never mixing in uncached types).
#[test]
fn gpus_with_cached_coherent_memory_keep_exact_cached_placements() {
    let cases: [(&str, DeviceTopology, PhysicalIdentity, [Vec<u32>; 4]); 6] = [
        (
            "strix_halo_linux",
            topology(&strix_halo_linux()),
            PhysicalIdentity::Uuid(uuid(STRIX_HALO_LINUX_UUID)),
            // Heap 0 = GTT [HV|HC, HV|HC|C, ...], Heap 1 = DL [DL, DL, DL|HV|HC, ...]
            [vec![5, 0], vec![7, 0], vec![1], vec![1]],
        ),
        (
            "strix_halo_windows",
            topology(&strix_halo_windows()),
            PhysicalIdentity::Uuid(uuid(STRIX_HALO_WINDOWS_UUID)),
            // Heap 0 = Shared [HV|HC, HV|HC|C, ...], Heap 1 = DL [DL, DL|HV|HC, ...]
            [vec![8, 0], vec![9, 0], vec![1], vec![1]],
        ),
        (
            "rtx3090",
            topology(&rtx3090()),
            PhysicalIdentity::Uuid(rtx3090_uuid()),
            [vec![0], vec![2], vec![5], vec![5]],
        ),
        (
            "gb10",
            topology(&gb10()),
            PhysicalIdentity::Uuid(GB10_UUID),
            [vec![0], vec![2], vec![3], vec![3]],
        ),
        (
            "lunar_lake",
            topology(&lunar_lake()),
            PhysicalIdentity::Uuid(uuid(LUNAR_LAKE_UUID)),
            [vec![0], vec![1], vec![2], vec![2]],
        ),
        (
            "rtx4070",
            topology(&ryzen_igpu_and_rtx4070()),
            PhysicalIdentity::Uuid(uuid(RTX4070_UUID)),
            [vec![0], vec![1], vec![4], vec![4]],
        ),
    ];

    for (label, topo, gpu, expected) in cases {
        assert_consistent(&topo);
        let vk = executor(&topo, BackendName::Vulkan, &gpu);
        let actual = Contract::ALL.map(|contract| natives(&topo, vk, contract));
        assert_eq!(actual, expected, "{label} placements changed");
        for contract in [Contract::Shared, Contract::Words] {
            for &kind_id in vk.placement(contract) {
                assert_eq!(
                    topo.kind(kind_id).unwrap().reach(),
                    crate::Reach::Mapped {
                        reads: crate::HostReads::Cached,
                    },
                    "{label} {contract:?} must stay Cached"
                );
            }
        }
    }
}

/// Regression for #458: Windows 11 Radeon 780M iGPU with 12 GiB unmapped `DL`
/// carve-out (`heap[0]`), 6 GiB shared host heap (`heap[1]`), and 256 MiB
/// `DL|HV|HC` BAR window (`heap[2]`).
///
/// - `DeviceOnly` must reach `[heap[0], heap[1]]` (~18.01 GiB) so resident
///   ~13.5 GiB models still fit, while excluding the 256 MiB BAR `heap[2]`.
/// - `Upload` must place only in `[heap[1]]` (never spilling into `heap[2]`),
///   and `upload_covers_device_memory` must report `false` because `heap[0]`
///   is unmapped (`Reach::Device` only), while `Strix Halo Windows` reports `true`.
/// - `VulkanHeaps` grant must sum `heap[0] + heap[1]` budgets without counting
///   the secondary 256 MiB BAR aperture.
#[test]
fn radeon_780m_windows_3heap_excludes_bar_window_and_reports_unmapped_device_local() {
    let topo = topology(&radeon_780m_windows());
    assert_consistent(&topo);

    let gpu = PhysicalIdentity::Uuid(uuid(RADEON_780M_WINDOWS_UUID));
    let vk = executor(&topo, BackendName::Vulkan, &gpu);
    assert_eq!(*vk.availability(), Availability::Available);

    // heap[0]: kind 0 (`DL`), heap[1]: kind 1 (`HV|HC`), kind 2 (`HV|HC|C`),
    // heap[2]: kind 3 (`DL|HV|HC`, 256 MiB BAR window — must be excluded).
    assert_eq!(natives(&topo, vk, Contract::DeviceOnly), [0, 1]);
    assert_eq!(natives(&topo, vk, Contract::Upload), [1]);
    assert_eq!(natives(&topo, vk, Contract::Shared), [2]);
    assert_eq!(natives(&topo, vk, Contract::Words), [2]);

    assert!(topo.shared_ranges_lie_in_device_memory(vk));
    assert!(!topo.upload_covers_device_memory(vk));

    let expected_capacity = RADEON_780M_WINDOWS_HEAPS[0] + RADEON_780M_WINDOWS_HEAPS[1];
    let granted_total: u64 = vk
        .paths(Contract::DeviceOnly)
        .iter()
        .map(|&id| topo.access_path(id).unwrap().grant().unwrap().bytes.value)
        .sum();
    assert_eq!(granted_total, expected_capacity);
    let shared_path = topo.access_path(vk.paths(Contract::DeviceOnly)[1]).unwrap();
    match shared_path.grant_source() {
        Some((bytes, GrantSource::VulkanHeaps { heaps, before, .. })) => {
            assert_eq!(*before, RADEON_780M_WINDOWS_HEAPS[0]);
            assert_eq!(bytes + before, expected_capacity);
            assert_eq!(heaps, &[0, 1]);
        }
        other => panic!("expected VulkanHeaps, got {other:?}"),
    }

    // ReBAR Strix Halo Windows covers its device-local carve-out with Upload.
    let strix = topology(&strix_halo_windows());
    let strix_vk = executor(
        &strix,
        BackendName::Vulkan,
        &PhysicalIdentity::Uuid(uuid(STRIX_HALO_WINDOWS_UUID)),
    );
    assert!(strix.upload_covers_device_memory(strix_vk));
}

/// Regression for #630: Windows 11 ARM64 RTX Spark N1X (`sm_121`) with a 96 GiB
/// DXGI dedicated GPU carve-out beside 30.5 GiB Windows host RAM:
/// - `shared_ranges_lie_in_device_memory` stays `true` (unified memory, no host tier).
/// - `upload_covers_device_memory` MUST be `false` because `Contract::DeviceOnly`
///   (`KindMemory::DeviceMemory`, `cuMemAlloc`) reaches the 96 GiB carve-out while
///   `Contract::Upload` (`KindMemory::HostRam`, pinned/registered host memory) is
///   confined to Windows's 30.5 GiB host RAM.
/// - Non-carveout Linux GB10 (`gb10()`) has no `StoreKind::DeviceMemory` store, so
///   `upload_covers_device_memory` remains `true`.
/// - `mirrors_upload_to_device` stays `false` for unified CUDA even when
///   `cuda.total <= dedicated` (so `host_class_paths` omits `HostRam`).
#[test]
fn rtx_spark_n1x_windows_split_carveout_reports_unmapped_device_memory_while_gb10_stays_mapped() {
    let n1x = topology(&rtx_spark_n1x_windows());
    assert_consistent(&n1x);
    let n1x_gpu = PhysicalIdentity::Uuid(RTX_SPARK_N1X_WINDOWS_UUID);
    let n1x_cuda = executor(&n1x, BackendName::Cuda, &n1x_gpu);
    assert_eq!(*n1x_cuda.availability(), Availability::Available);
    assert!(n1x.shared_ranges_lie_in_device_memory(n1x_cuda));
    assert!(!n1x.upload_covers_device_memory(n1x_cuda));
    assert!(!crate::mirrors_upload_to_device(&n1x, n1x_cuda));

    // When `cuda.total == dedicated` (no HostRam overflow path), `mirrors_upload_to_device`
    // must still agree with runtime `!memory_is_host()` (`false`).
    let mut exact_carveout = rtx_spark_n1x_windows();
    exact_carveout.cuda[0].total = RTX_SPARK_N1X_WINDOWS_DEDICATED;
    exact_carveout.cuda[0].max_allocation = RTX_SPARK_N1X_WINDOWS_DEDICATED;
    let exact_topo = topology(&exact_carveout);
    let exact_cuda = executor(&exact_topo, BackendName::Cuda, &n1x_gpu);
    assert!(!exact_topo.upload_covers_device_memory(exact_cuda));
    assert!(!crate::mirrors_upload_to_device(&exact_topo, exact_cuda));

    // Linux GB10 has no OS-unmanaged dedicated carve-out store, so Upload covers device memory.
    let gb10 = topology(&gb10());
    let gb10_cuda = executor(&gb10, BackendName::Cuda, &PhysicalIdentity::Uuid(GB10_UUID));
    assert!(gb10.shared_ranges_lie_in_device_memory(gb10_cuda));
    assert!(gb10.upload_covers_device_memory(gb10_cuda));
    assert!(!crate::mirrors_upload_to_device(&gb10, gb10_cuda));
}

/// Issue #539: Windows 11 Ryzen 5 7530U integrated Radeon with a 256 MiB BIOS
/// UMA carve-out (`heap[0] == WINDOW_BYTES`, unmapped `DL`), 7.45 GiB shared
/// heap (`heap[1]`), and 256 MiB BAR window (`heap[2]`, `DL|HV|HC`):
/// `heap[2]` MUST still be excluded as a secondary BAR window even though
/// `heap[0]` is `<= WINDOW_BYTES`, so the 256 MiB carve-out is never
/// double-counted in `VulkanHeaps` or granted capacity.
#[test]
fn ryzen_7530u_windows_256mb_carveout_excludes_secondary_bar_window() {
    let topo = topology(&ryzen_7530u_windows());
    assert_consistent(&topo);

    let gpu = PhysicalIdentity::Uuid(uuid(RYZEN_7530U_WINDOWS_UUID));
    let vk = executor(&topo, BackendName::Vulkan, &gpu);
    assert_eq!(*vk.availability(), Availability::Available);

    assert_eq!(natives(&topo, vk, Contract::DeviceOnly), [0, 1]);
    assert_eq!(natives(&topo, vk, Contract::Upload), [1]);
    assert_eq!(natives(&topo, vk, Contract::Shared), [2]);
    assert_eq!(natives(&topo, vk, Contract::Words), [2]);

    let expected_capacity = RYZEN_7530U_WINDOWS_HEAPS[0] + RYZEN_7530U_WINDOWS_HEAPS[1];
    let granted_total: u64 = vk
        .paths(Contract::DeviceOnly)
        .iter()
        .map(|&id| topo.access_path(id).unwrap().grant().unwrap().bytes.value)
        .sum();
    assert_eq!(granted_total, expected_capacity);
    let shared_path = topo.access_path(vk.paths(Contract::DeviceOnly)[1]).unwrap();
    match shared_path.grant_source() {
        Some((bytes, GrantSource::VulkanHeaps { heaps, before, .. })) => {
            assert_eq!(*before, RYZEN_7530U_WINDOWS_HEAPS[0]);
            assert_eq!(bytes + before, expected_capacity);
            assert_eq!(heaps, &[0, 1]);
        }
        other => panic!("expected VulkanHeaps, got {other:?}"),
    }
}

/// Issue #492: Linux `amdgpu` DRM sysfs (`mem_info_vram_total` + `mem_info_gtt_total`)
/// - models BIOS-carved VRAM as an OS-unmanaged `DeviceMemory` store (`LinuxDrmVramTotal`)
///   so a 64 GiB BIOS carve-out + 32 GiB GTT on a 128 GiB Strix Halo isn't clamped away
///   by `/proc/meminfo` `MemTotal` (64 GiB), AND
/// - bounds the host-backed aperture by `vram_total + gtt_total` so a 32 GiB APU with
///   512 MiB carve-out and default 50% `ttm.pages_limit` (15.75 GiB GTT) isn't over-granted
///   to 100% of RAM when RADV reports larger combined heaps.
#[test]
fn linux_amdgpu_drm_models_bios_carveout_and_bounds_gtt_aperture() {
    use crate::reports::DrmMemory;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    // 1. 32 GiB Linux Ryzen APU: 512 MiB BIOS carve-out, 31.5 GiB MemTotal,
    //    default 50% TTM GTT = 15.75 GiB, while RADV reports 32 GiB across heaps.
    let mut reports_32g = linux_host(31 * GIB + 512 * MIB);
    let mut vk_32g = crate::fixtures::strix_halo_linux_vulkan();
    vk_32g.memory.heaps = vec![
        crate::reports::VulkanHeap { bytes: 16 * GIB, device_local: false },
        crate::reports::VulkanHeap { bytes: 16 * GIB, device_local: true },
    ];
    vk_32g.memory.drm = Some(DrmMemory {
        vram_total: 512 * MIB,
        gtt_total: 15 * GIB + 768 * MIB,
    });
    let uuid_32g = vk_32g.uuid;
    reports_32g.vulkan.push(vk_32g);
    let topo_32g = topology(&reports_32g);
    assert_consistent(&topo_32g);
    let own_32g = device_memory(&topo_32g, uuid_32g);
    assert_eq!(
        topo_32g.store(store_of(&topo_32g, &own_32g)).unwrap().capacity(),
        Reported::new(512 * MIB, ReportedBy::LinuxDrmVramTotal),
    );
    let exec_32g = topo_32g.resolve(ExecutorSelector::Vulkan { uuid: uuid_32g }).unwrap();
    assert_eq!(
        placement(&topo_32g, exec_32g, Contract::DeviceOnly),
        [
            (own_32g, grant(512 * MIB, ReportedBy::LinuxDrmVramTotal, GrantKind::HostBudget)),
            (
                StoreKind::HostRam,
                grant(15 * GIB + 768 * MIB, ReportedBy::VulkanHeapsBeyondDedicated, GrantKind::HostBudget),
            ),
        ],
        "RADV heap sum must be bounded by DRM vram_total + gtt_total (16.25 GiB), not 32 GiB"
    );

    // 2. 128 GiB Linux Strix Halo with 64 GiB BIOS carve-out, 64 GiB MemTotal,
    //    and 32 GiB GTT: total aperture is 96 GiB (64 GiB DeviceMemory + 32 GiB HostRam),
    //    NOT clamped to 64 GiB MemTotal.
    let mut reports_halo = linux_host(64 * GIB);
    let mut vk_halo = crate::fixtures::strix_halo_linux_vulkan();
    vk_halo.memory.drm = Some(DrmMemory {
        vram_total: 64 * GIB,
        gtt_total: 32 * GIB,
    });
    let uuid_halo = vk_halo.uuid;
    reports_halo.vulkan.push(vk_halo);
    let topo_halo = topology(&reports_halo);
    assert_consistent(&topo_halo);
    let own_halo = device_memory(&topo_halo, uuid_halo);
    assert_eq!(
        topo_halo.store(store_of(&topo_halo, &own_halo)).unwrap().capacity(),
        Reported::new(64 * GIB, ReportedBy::LinuxDrmVramTotal),
    );
    let exec_halo = topo_halo.resolve(ExecutorSelector::Vulkan { uuid: uuid_halo }).unwrap();
    assert_eq!(
        placement(&topo_halo, exec_halo, Contract::DeviceOnly),
        [
            (own_halo, grant(64 * GIB, ReportedBy::LinuxDrmVramTotal, GrantKind::HostBudget)),
            (
                StoreKind::HostRam,
                grant(32 * GIB, ReportedBy::VulkanHeapsBeyondDedicated, GrantKind::HostBudget),
            ),
        ],
        "64 GiB BIOS carve-out must be preserved alongside 32 GiB GTT on HostRam"
    );
}

#[test]
fn windows_wddm_discrete_cuda_and_vulkan_grant_discrete_host_aperture_while_linux_cuda_and_unified_stay_unchanged() {
    const GIB: u64 = 1 << 30;
    let uuid = rtx3090_uuid();
    let luid = [0x40, 0x60, 0x08, 0, 0, 0, 0, 0];

    let mut reports = windows_host(16 * GIB, STRIX_HALO_WINDOWS_OS);
    let mut cuda_report = rtx3090_cuda(uuid);
    cuda_report.luid = Some(luid);
    cuda_report.total = 8 * GIB;
    cuda_report.max_allocation = 8 * GIB;
    cuda_report.memory = crate::reports::CudaMemory::Own {
        usable: Ok(7 * GIB + (512 << 20)),
    };
    reports.cuda.push(cuda_report);
    reports.vulkan.push(vulkan(
        uuid,
        "NVIDIA GeForce RTX 4060 Laptop GPU",
        RTX3090_VULKAN_DRIVER,
        false,
        &[(8 * GIB, true), (8 * GIB, false)],
        crate::fixtures::RTX4070_LAYOUT,
        crate::fixtures::NVIDIA_VULKAN_MAX_ALLOCATION,
        Some(luid),
    ));
    reports.adapters.push(crate::reports::AdapterReport {
        luid,
        dedicated: 8 * GIB,
        shared: 8 * GIB,
    });

    let topo = topology(&reports);
    assert_consistent(&topo);

    let gpu = PhysicalIdentity::Uuid(uuid);
    let cuda = executor(&topo, BackendName::Cuda, &gpu);
    let vk = executor(&topo, BackendName::Vulkan, &gpu);
    assert!(cuda.is_wddm());
    assert!(vk.is_wddm());

    // Windows WDDM discrete CUDA: HostRam path carries SharedSystemMemory + DxgiNonLocalBudget.
    for contract in [Contract::Upload, Contract::Shared, Contract::Words] {
        assert_eq!(
            placement(&topo, cuda, contract),
            [(
                StoreKind::HostRam,
                grant(
                    8 * GIB,
                    ReportedBy::DxgiSharedSystemMemory,
                    GrantKind::DiscreteHostAperture,
                )
            )],
            "WDDM CUDA {contract:?}"
        );
    }
    let cuda_shared_path = topo.access_path(cuda.paths(Contract::Shared)[0]).unwrap();
    assert_eq!(
        cuda_shared_path.grant_source(),
        Some((8 * GIB, &GrantSource::DxgiNonLocalBudget { luid }))
    );

    // Windows WDDM discrete Vulkan: Shared/Words carry VulkanHeap + DiscreteHostAperture + live VulkanHeaps source.
    for contract in [Contract::Shared, Contract::Words] {
        assert_eq!(
            placement(&topo, vk, contract),
            [(
                StoreKind::HostRam,
                grant(8 * GIB, ReportedBy::VulkanHeap, GrantKind::DiscreteHostAperture)
            )],
            "WDDM Vulkan {contract:?}"
        );
    }
    let vk_shared_path = topo.access_path(vk.paths(Contract::Shared)[0]).unwrap();
    assert_eq!(
        vk_shared_path.grant_source(),
        Some((
            8 * GIB,
            &GrantSource::VulkanHeaps {
                uuid,
                heaps: vec![1],
                before: 0,
            }
        ))
    );

    // Negative controls: Linux discrete CUDA remains ungranted on HostRam; unified APUs & Metal never emit DiscreteHostAperture.
    let linux_rtx = crate::fixtures::recorded::rtx3090();
    let linux_cuda = executor(&linux_rtx, BackendName::Cuda, &PhysicalIdentity::Uuid(rtx3090_uuid()));
    assert_eq!(placement(&linux_rtx, linux_cuda, Contract::Shared), [(StoreKind::HostRam, None)]);

    for unified_topo in [
        crate::fixtures::recorded::m4_pro(),
        crate::fixtures::recorded::gb10(),
        crate::fixtures::recorded::strix_halo_windows(),
        crate::fixtures::recorded::lunar_lake_windows(),
    ] {
        for path in unified_topo.access_paths() {
            assert!(
                path.grant().is_none_or(|g| g.kind != GrantKind::DiscreteHostAperture),
                "unified topology must never carry DiscreteHostAperture"
            );
        }
    }
}

#[test]
fn vulkan_report_executor_identity_matches_built_topology_for_gpu_and_cpu() {
    let mut reports = crate::fixtures::ryzen_igpu_and_rtx4070();
    let mut lavapipe = crate::fixtures::rtx3090_vulkan([0xaa; 16]);
    lavapipe.kind = crate::ExecutorKind::Cpu;
    lavapipe.memory_is_host = Some(true);
    lavapipe.name = "llvmpipe".into();
    reports.vulkan.push(lavapipe);

    let host_identity = reports.host_identity();
    let topology = crate::build(crate::Revision::next(), &reports);
    for report in &reports.vulkan {
        let executor = topology
            .resolve(ExecutorSelector::Vulkan { uuid: report.uuid })
            .expect("Vulkan report appears in topology");
        assert_eq!(
            Some(report.executor_identity(&host_identity)),
            topology.executor_identity(executor.id()),
            "VulkanReport::executor_identity must match DeviceTopology::executor_identity for {}",
            report.name
        );
    }
}

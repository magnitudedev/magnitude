#![allow(dead_code)]

use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::{
    CpuArchKind, DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor,
    HardExecutionLimits, HostNode, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec,
    PhysicalIdentity, PhysicalService, SharedPoolSpec,
};
use seismic_schedule::physics::ResourceGraph;

struct TestDeviceParams {
    uuid_byte: u8,
    num_sms: u32,
    vec_fp32_tflops: f64,
    tc_tflops: f64,
    stream_bw_gb_s: f64,
    l2_bw_gb_s: f64,
    l2_bytes: u64,
    max_smem_bytes_per_cta: u32,
    max_smem_bytes_per_sm: u32,
    wg_backing: MemoryBackingKind,
    shared_pool_bytes: Option<u64>,
    register_union_tax: f64,
    max_regs_per_thread: u32,
    reg_alloc_granularity: u32,
    max_threads_per_cta: u32,
    max_ctas_per_sm: u32,
    max_warps_per_sm: u32,
    subgroup: SubgroupContract,
    launch_overhead_us: f64,
    barrier_latency_ns: f64,
    mem_latency_ns: f64,
    dialect_floor: DialectVersionFloor,
}

fn build_device_spec(p: TestDeviceParams) -> DeviceSpec {
    let has_wg = p.max_smem_bytes_per_cta > 0;
    let shared_pool_id = if matches!(p.wg_backing, MemoryBackingKind::SharedCapacity) {
        Some(0u16)
    } else {
        None
    };

    let l2_level = MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::L2,
        level_name: "l2".to_string(),
        backing: MemoryBackingKind::CacheBacked,
        capacity_bytes: Some(p.l2_bytes),
        shared_pool_id: None,
    };
    let dram_level = MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::Dram,
        level_name: "dram".to_string(),
        backing: MemoryBackingKind::Dedicated,
        capacity_bytes: None,
        shared_pool_id: None,
    };

    let memory_levels = if has_wg {
        let wg_level = MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::Workgroup,
            level_name: "workgroup".to_string(),
            backing: p.wg_backing,
            capacity_bytes: Some(u64::from(p.max_smem_bytes_per_sm)),
            shared_pool_id,
        };
        vec![wg_level, l2_level, dram_level]
    } else {
        let l1_level = MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::L1,
            level_name: "l1".to_string(),
            backing: MemoryBackingKind::CacheBacked,
            capacity_bytes: Some(128 * 1024),
            shared_pool_id: None,
        };
        vec![l1_level, l2_level, dram_level]
    };

    let shared_pools = match (shared_pool_id, p.shared_pool_bytes) {
        (Some(id), Some(total_bytes)) => vec![SharedPoolSpec {
            id,
            total_bytes,
            register_union_tax: p.register_union_tax,
        }],
        _ => Vec::new(),
    };

    let max_local_size = if p.max_threads_per_cta == 1 {
        [1, 1, 1]
    } else {
        [p.max_threads_per_cta, p.max_threads_per_cta, 64.min(p.max_threads_per_cta)]
    };

    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([p.uuid_byte; 16]),
        DeviceCapabilities {
            subgroup: p.subgroup,
            subgroup_ops: if has_wg {
                SubgroupOps::FULL
            } else {
                SubgroupOps::default()
            },
            matrix_atoms: Vec::new(),
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: p.max_threads_per_cta,
            max_local_size,
            residency: if matches!(p.dialect_floor, DialectVersionFloor::CpuIsa { .. }) {
                seismic_operand::ResidencyLimits::Cpu
            } else {
                seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: p.max_ctas_per_sm,
                    max_warps_per_sm: p.max_warps_per_sm,
                    max_regs_per_thread: p.max_regs_per_thread,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: p.reg_alloc_granularity,
                })
            },
            max_smem_bytes_per_cta: p.max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: p.max_smem_bytes_per_cta,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        p.dialect_floor,
        OnChipHierarchySpec {
            memory_levels,
            shared_pools,
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..p.num_sms).collect(),
        },
    )
    .expect("test DeviceSpec must be valid")
}

fn build_device_physics(p: TestDeviceParams) -> DevicePhysics {
    let smem_bw = (p.l2_bw_gb_s * 3.0).max(p.stream_bw_gb_s * 4.0);
    let stream_bw = p.stream_bw_gb_s;
    let l2_bw = p.l2_bw_gb_s;
    let vec_ops = p.vec_fp32_tflops * 1_000.0;
    let tc_ops = p.tc_tflops * 1_000.0;
    let barrier_ns = p.barrier_latency_ns.max(1.0);
    let launch_ns = p.launch_overhead_us * 1_000.0;
    let spec = build_device_spec(p);
    DevicePhysics::test_fixture(&spec, |service| {
        Ok(match service {
            PhysicalService::DramRead => stream_bw,
            PhysicalService::L2Read => l2_bw,
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => smem_bw,
            PhysicalService::WorkgroupBarrier => barrier_ns,
            PhysicalService::SubgroupBarrier => (barrier_ns * 0.5).max(1.0),
            PhysicalService::Launch => launch_ns,
            PhysicalService::VectorF32 => vec_ops,
            PhysicalService::Matrix(_) => tc_ops,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => vec_ops.max(1.0),
        })
    })
    .expect("test DevicePhysics must be valid")
}

pub fn apple8_device_spec() -> DeviceSpec {
    build_device_spec(TestDeviceParams {
        uuid_byte: 0xA8,
        num_sms: 19,
        vec_fp32_tflops: 6.8,
        tc_tflops: 13.6,
        stream_bw_gb_s: 200.0,
        l2_bw_gb_s: 800.0,
        l2_bytes: 24 * 1024 * 1024,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        wg_backing: MemoryBackingKind::SharedCapacity,
        shared_pool_bytes: Some(144 * 1024),
        register_union_tax: 1.0,
        max_regs_per_thread: 128,
        reg_alloc_granularity: 4,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 8,
        max_warps_per_sm: 32,
        subgroup: SubgroupContract::GuaranteedFixed(32),
        launch_overhead_us: 4.0,
        barrier_latency_ns: 25.0,
        mem_latency_ns: 150.0,
        dialect_floor: DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 1,
        },
    })
}

pub fn apple9_device_spec() -> DeviceSpec {
    build_device_spec(TestDeviceParams {
        uuid_byte: 0xA9,
        num_sms: 20,
        vec_fp32_tflops: 10.0,
        tc_tflops: 20.0,
        stream_bw_gb_s: 240.0,
        l2_bw_gb_s: 1000.0,
        l2_bytes: 24 * 1024 * 1024,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        wg_backing: MemoryBackingKind::SharedCapacity,
        shared_pool_bytes: Some(144 * 1024),
        register_union_tax: 1.0,
        max_regs_per_thread: 128,
        reg_alloc_granularity: 4,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 8,
        max_warps_per_sm: 32,
        subgroup: SubgroupContract::GuaranteedFixed(32),
        launch_overhead_us: 3.5,
        barrier_latency_ns: 22.0,
        mem_latency_ns: 140.0,
        dialect_floor: DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 3,
            msl_minor: 2,
        },
    })
}

pub fn rdna3_device_spec() -> DeviceSpec {
    build_device_spec(TestDeviceParams {
        uuid_byte: 0xD3,
        num_sms: 96,
        vec_fp32_tflops: 61.4,
        tc_tflops: 122.8,
        stream_bw_gb_s: 960.0,
        l2_bw_gb_s: 3500.0,
        l2_bytes: 96 * 1024 * 1024,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        wg_backing: MemoryBackingKind::Dedicated,
        shared_pool_bytes: None,
        register_union_tax: 0.0,
        max_regs_per_thread: 256,
        reg_alloc_granularity: 8,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_warps_per_sm: 32,
        subgroup: SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: true,
        },
        launch_overhead_us: 3.0,
        barrier_latency_ns: 20.0,
        mem_latency_ns: 260.0,
        dialect_floor: DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
    })
}

fn sm86_params(wg_backing: MemoryBackingKind) -> TestDeviceParams {
    TestDeviceParams {
        uuid_byte: 0x86,
        num_sms: 82,
        vec_fp32_tflops: 35.6,
        tc_tflops: 142.0,
        stream_bw_gb_s: 936.0,
        l2_bw_gb_s: 2800.0,
        l2_bytes: 6 * 1024 * 1024,
        max_smem_bytes_per_cta: 100 * 1024,
        max_smem_bytes_per_sm: 100 * 1024,
        wg_backing,
        shared_pool_bytes: None,
        register_union_tax: 0.0,
        max_regs_per_thread: 255,
        reg_alloc_granularity: 8,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_warps_per_sm: 48,
        subgroup: SubgroupContract::GuaranteedFixed(32),
        launch_overhead_us: 2.5,
        barrier_latency_ns: 18.0,
        mem_latency_ns: 320.0,
        dialect_floor: DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
    }
}

pub fn sm86_device_spec_with_backing(wg_backing: MemoryBackingKind) -> DeviceSpec {
    build_device_spec(sm86_params(wg_backing))
}

pub fn sm86_device_physics_with_backing(wg_backing: MemoryBackingKind) -> DevicePhysics {
    build_device_physics(sm86_params(wg_backing))
}

pub fn sm86_device_spec() -> DeviceSpec {
    sm86_device_spec_with_backing(MemoryBackingKind::Dedicated)
}

pub fn sm86_device_physics() -> DevicePhysics {
    sm86_device_physics_with_backing(MemoryBackingKind::Dedicated)
}

pub fn sm120_device_spec() -> DeviceSpec {
    build_device_spec(TestDeviceParams {
        uuid_byte: 0xC0,
        num_sms: 170,
        vec_fp32_tflops: 104.8,
        tc_tflops: 419.0,
        stream_bw_gb_s: 1792.0,
        l2_bw_gb_s: 5400.0,
        l2_bytes: 96 * 1024 * 1024,
        max_smem_bytes_per_cta: 100 * 1024,
        max_smem_bytes_per_sm: 100 * 1024,
        wg_backing: MemoryBackingKind::Dedicated,
        shared_pool_bytes: None,
        register_union_tax: 0.0,
        max_regs_per_thread: 255,
        reg_alloc_granularity: 8,
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 24,
        max_warps_per_sm: 48,
        subgroup: SubgroupContract::GuaranteedFixed(32),
        launch_overhead_us: 1.8,
        barrier_latency_ns: 15.0,
        mem_latency_ns: 280.0,
        dialect_floor: DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
    })
}

pub fn cpu_device_spec() -> DeviceSpec {
    build_device_spec(TestDeviceParams {
        uuid_byte: 0xC1,
        num_sms: 16,
        vec_fp32_tflops: 1.5,
        tc_tflops: 1.5,
        stream_bw_gb_s: 100.0,
        l2_bw_gb_s: 400.0,
        l2_bytes: 32 * 1024 * 1024,
        max_smem_bytes_per_cta: 0,
        max_smem_bytes_per_sm: 0,
        wg_backing: MemoryBackingKind::CacheBacked,
        shared_pool_bytes: None,
        register_union_tax: 0.0,
        max_regs_per_thread: 64,
        reg_alloc_granularity: 1,
        max_threads_per_cta: 1,
        max_ctas_per_sm: 1,
        max_warps_per_sm: 1,
        subgroup: SubgroupContract::NoSubgroup,
        launch_overhead_us: 0.5,
        barrier_latency_ns: 5.0,
        mem_latency_ns: 80.0,
        dialect_floor: DialectVersionFloor::CpuIsa {
            simd_lanes: 4,
            arch: CpuArchKind::Aarch64,
        },
    })
}

pub fn sm86_resource_graph(wg_backing: MemoryBackingKind) -> ResourceGraph {
    ResourceGraph::from_physics(&sm86_device_physics_with_backing(wg_backing))
}

pub fn mma_atom(
    m: u32,
    n: u32,
    k: u32,
    elem: MatrixElem,
    subgroup_size: u32,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a: elem,
        b: elem,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(subgroup_size),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

pub fn with_mma_atoms(spec: DeviceSpec, atoms: Vec<MatrixAtomSpec>) -> DeviceSpec {
    let (id, mut caps, limits, dialect, hierarchy) = spec.into_parts();
    caps.matrix_atoms = atoms;
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).expect("valid test DeviceSpec")
}

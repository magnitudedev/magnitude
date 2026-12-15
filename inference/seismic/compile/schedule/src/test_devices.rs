use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixLayoutTransparency, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, PhysicalService, SharedPoolSpec,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};

#[derive(Clone, Debug)]
pub(crate) struct TestDeviceParams {
    pub name: String,
    pub max_threads_per_cta: u32,
    pub max_ctas_per_sm: u32,
    pub max_warps_per_sm: u32,
    pub max_smem_bytes_per_cta: u32,
    pub max_smem_bytes_per_sm: u32,
    pub max_regs_per_thread: u32,
    pub max_regs_per_sm: u32,
    pub reg_alloc_granularity: u32,
    pub subgroup_sizes: [u32; 2],
    pub matrix_atoms: Vec<MatrixAtomSpec>,
    pub supports_in_dispatch_host_poll: bool,
    pub supports_shared_u16: bool,
    pub max_grid_dim: [u32; 3],
    pub dialect_floor: DialectVersionFloor,
    pub num_sms: u32,
    pub l2_bytes: u64,
    pub stream_bw_gb_s: f64,
    pub l2_bw_gb_s: f64,
    pub vec_fp32_tflops: f64,
    pub tc_tflops: f64,
    pub mem_latency_ns: f64,
    pub launch_overhead_us: f64,
    pub wg_backing: MemoryBackingKind,
}

impl Default for TestDeviceParams {
    fn default() -> Self {
        Self {
            name: "test-gpu".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_warps_per_sm: 48,
            max_smem_bytes_per_cta: 96 * 1024,
            max_smem_bytes_per_sm: 100 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            subgroup_sizes: [32, 32],
            matrix_atoms: Vec::new(),
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: [i32::MAX as u32, 65_535, 65_535],
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            num_sms: 64,
            l2_bytes: 32 * 1024 * 1024,
            stream_bw_gb_s: 1000.0,
            l2_bw_gb_s: 3000.0,
            vec_fp32_tflops: 32.0,
            tc_tflops: 128.0,
            mem_latency_ns: 300.0,
            launch_overhead_us: 2.0,
            wg_backing: MemoryBackingKind::Dedicated,
        }
    }
}

pub(crate) fn build_device_spec(p: TestDeviceParams) -> DeviceSpec {
    let subgroup = if p.subgroup_sizes[0] <= 1 && p.subgroup_sizes[1] <= 1 {
        SubgroupContract::NoSubgroup
    } else if p.subgroup_sizes[0] == p.subgroup_sizes[1] {
        SubgroupContract::GuaranteedFixed(p.subgroup_sizes[0])
    } else {
        SubgroupContract::RequestableSet {
            sizes: vec![p.subgroup_sizes[0], p.subgroup_sizes[1]],
            require_full_subgroups: true,
        }
    };
    let mut storage = StorageCapabilities::default();
    storage.workgroup_16bit = p.supports_shared_u16;
    storage.storage_buffer_16bit = true;
    storage.shader_float16 = true;
    storage.shader_int8 = true;
    storage.shader_int16 = true;
    storage.shader_int64 = true;
    storage.buffer_int64_atomics = true;
    storage.shader_fma_float32 = true;
    let matrix_atoms: Vec<MatrixAtomSpec> = p
        .matrix_atoms
        .into_iter()
        .map(|mut atom| {
            if atom.scope == MatrixAtomScope::Subgroup && atom.required_subgroup_size.is_none() {
                match p.dialect_floor {
                    DialectVersionFloor::CudaPtx { .. } => {
                        atom.required_subgroup_size = Some(p.subgroup_sizes[0].max(1));
                    }
                    DialectVersionFloor::MetalMsl { .. }
                    | DialectVersionFloor::VulkanSpirv { .. } => {
                        atom.required_subgroup_size = Some(p.subgroup_sizes[0].max(1));
                        atom.layout = MatrixLayoutTransparency::OpaqueCooperative;
                    }
                    DialectVersionFloor::CpuIsa { .. } => {}
                }
            }
            atom
        })
        .collect();
    let capabilities = DeviceCapabilities {
        subgroup,
        subgroup_ops: if matches!(p.dialect_floor, DialectVersionFloor::CpuIsa { .. }) {
            SubgroupOps::NONE
        } else {
            SubgroupOps {
                basic: true,
                vote: true,
                ballot: true,
                shuffle: true,
                arithmetic: true,
                quad: true,
            }
        },
        matrix_atoms,
        packed_dots: Vec::new(),
        storage,
        float_controls: Default::default(),
        execution_mode_edges: Vec::new(),
    };
    let limits = HardExecutionLimits {
        max_threads_per_cta: p.max_threads_per_cta.max(1),
        max_local_size: [
            p.max_threads_per_cta.max(1),
            p.max_threads_per_cta.max(1),
            64u32.min(p.max_threads_per_cta.max(1)),
        ],
        residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
            max_ctas_per_sm: p.max_ctas_per_sm.max(1),
            max_warps_per_sm: p.max_warps_per_sm.max(1),
            max_regs_per_thread: p.max_regs_per_thread.max(1),
            max_regs_per_sm: p.max_regs_per_sm,
            reg_alloc_granularity: p.reg_alloc_granularity.max(1),
        }),
        max_smem_bytes_per_cta: p.max_smem_bytes_per_cta,
        max_static_smem_bytes_per_cta: p.max_smem_bytes_per_cta,
        reserved_smem_bytes_per_cta: 0,
        max_param_bytes: 4096,
        max_grid_dim: [
            p.max_grid_dim[0].max(1),
            p.max_grid_dim[1].max(1),
            p.max_grid_dim[2].max(1),
        ],
        min_buffer_alignment_bytes: 16,
        supports_in_dispatch_host_poll: p.supports_in_dispatch_host_poll,
        max_subgroups_per_cta: None,
    };
    let is_shared_pool = matches!(p.wg_backing, MemoryBackingKind::SharedCapacity);
    let mut memory_levels = Vec::new();
    if p.max_smem_bytes_per_sm > 0 {
        memory_levels.push(MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::Workgroup,
            level_name: "smem".to_string(),
            backing: p.wg_backing,
            capacity_bytes: Some(u64::from(p.max_smem_bytes_per_sm)),
            shared_pool_id: is_shared_pool.then_some(0),
        });
    }
    if p.l2_bytes > 0 {
        memory_levels.push(MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::L2,
            level_name: "l2".to_string(),
            backing: MemoryBackingKind::CacheBacked,
            capacity_bytes: Some(p.l2_bytes),
            shared_pool_id: None,
        });
    }
    memory_levels.push(MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::Dram,
        level_name: "dram".to_string(),
        backing: MemoryBackingKind::Dedicated,
        capacity_bytes: Some(16 * 1024 * 1024 * 1024),
        shared_pool_id: None,
    });
    let shared_pools = if is_shared_pool {
        vec![SharedPoolSpec {
            id: 0,
            total_bytes: u64::from(p.max_regs_per_sm).saturating_mul(4),
            register_union_tax: 1.0,
        }]
    } else {
        Vec::new()
    };
    let hierarchy = OnChipHierarchySpec {
        memory_levels,
        shared_pools,
        host_numa_node: HostNode::Node(0),
        execution_domain_ids: (0..p.num_sms.max(1)).collect(),
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Host { machine: p.name },
        capabilities,
        limits,
        p.dialect_floor,
        hierarchy,
    )
    .expect("valid test DeviceSpec")
}

#[allow(dead_code)]
pub(crate) fn build_device_physics(p: TestDeviceParams) -> DevicePhysics {
    let stream_bw = p.stream_bw_gb_s;
    let l2_bw = p.l2_bw_gb_s;
    let vec_ops = p.vec_fp32_tflops * 1e3;
    let tc_ops = p.tc_tflops * 1e3;
    let launch_ns = p.launch_overhead_us * 1e3;
    let spec = build_device_spec(p);
    DevicePhysics::test_fixture(&spec, |service| {
        Ok(match service {
            PhysicalService::DramRead => stream_bw,
            PhysicalService::L2Read => l2_bw,
            PhysicalService::LoadStore => 8000.0,
            PhysicalService::WorkgroupMemory => 8000.0,
            PhysicalService::WorkgroupBarrier => 50.0,
            PhysicalService::SubgroupBarrier => 25.0,
            PhysicalService::Launch => launch_ns,
            PhysicalService::VectorF32 => vec_ops,
            PhysicalService::Matrix(_) => tc_ops,
            PhysicalService::GpuGroup
            | PhysicalService::GpuFmaStep
            | PhysicalService::GpuFmaWave => 1e6,
            _ => vec_ops.max(1.0),
        })
    })
    .expect("valid test DevicePhysics")
}

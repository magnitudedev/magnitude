//! Offline profiles shared by attention regressions and the model formation audit.

use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::{
    DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
    MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
};

#[allow(clippy::too_many_arguments)]
pub fn reference_hierarchy(
    num_sms: u32,
    smem_per_cta: u32,
    smem_per_sm: u32,
    l2_bytes: u64,
    _stream_bw: f64,
    _l2_bw: f64,
    _vec_tflops: f64,
    _tc_tflops: Option<f64>,
) -> OnChipHierarchySpec {
    let mut memory_levels = Vec::new();
    if smem_per_cta > 0 {
        memory_levels.push(MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::Workgroup,
            level_name: "workgroup".into(),
            backing: MemoryBackingKind::Dedicated,
            capacity_bytes: Some(u64::from(smem_per_sm)),
            shared_pool_id: None,
        });
    }
    memory_levels.push(MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::L2,
        level_name: "l2".into(),
        backing: MemoryBackingKind::CacheBacked,
        capacity_bytes: Some(l2_bytes),
        shared_pool_id: None,
    });
    memory_levels.push(MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::Dram,
        level_name: "dram".into(),
        backing: MemoryBackingKind::Dedicated,
        capacity_bytes: None,
        shared_pool_id: None,
    });
    OnChipHierarchySpec {
        memory_levels,
        shared_pools: Vec::new(),
        host_numa_node: HostNode::Node(0),
        execution_domain_ids: (0..num_sms.max(1)).collect(),
    }
}

pub fn gpu_storage_full() -> StorageCapabilities {
    StorageCapabilities {
        storage_buffer_16bit: true,
        storage_buffer_8bit: true,
        push_constant_16bit: true,
        workgroup_16bit: true,
        workgroup_explicit_layout_16bit: true,
        workgroup_8bit: true,
        buffer_device_address: true,
        descriptor_only_fallback: false,
        max_storage_buffer_range: u64::MAX,
        min_storage_buffer_offset_alignment: 16,
        native_shared_load_width_bytes: 16,
        device_coherent_memory: true,
        shader_int8: true,
        shader_int16: true,
        shader_float16: true,
        shader_int64: true,
        buffer_int64_atomics: true,
        workgroup_int64_atomics: true,
        shader_fma_float16: true,
        shader_fma_float32: true,
        shader_fma_float64: false,
    }
}

pub fn make_atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    layout: MatrixLayoutTransparency,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

pub fn metal_apple9_spec() -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA0; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![make_atom(
                8,
                8,
                8,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixLayoutTransparency::OpaqueCooperative,
            )],
            packed_dots: Vec::new(),
            storage: gpu_storage_full(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 1024],
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 4,
                },
            ),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 3,
            msl_minor: 2,
        },
        reference_hierarchy(
            20,
            32 * 1024,
            32 * 1024,
            16 * 1024 * 1024,
            273.0,
            900.0,
            12.0,
            Some(24.0),
        ),
    )
    .expect("valid metal apple9 spec")
}

pub fn cuda_sm86_spec() -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![make_atom(
                16,
                8,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixLayoutTransparency::ExplicitLaneMap,
            )],
            packed_dots: Vec::new(),
            storage: gpu_storage_full(),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                },
            ),
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        reference_hierarchy(
            82,
            48 * 1024,
            100 * 1024,
            6 * 1024 * 1024,
            936.0,
            3000.0,
            35.0,
            Some(142.0),
        ),
    )
    .expect("valid cuda sm_86 spec")
}

use seismic_lang::registry::BackendName;
// Production legality with the reference hierarchy and geometry.
// Apple9 exercises all supported floating simdgroup combinations.
// Neither target is a live capability probe or timing calibration.
pub fn qwen_audit_targets() -> [(BackendName, DeviceSpec); 2] {
    use crate::compile_bridge::{
        cuda_device_spec_from_props, metal_device_spec_from_props, metal_simdgroup_atoms,
    };
    use seismic_operand::recipe::MatrixElem::{BF16, F16, F32};
    let (id, _, mut limits, dialect, hierarchy) = metal_apple9_spec().into_parts();
    let (_, mut caps, floor, _, _) = metal_device_spec_from_props(None, false).into_parts();
    let types = [F16, BF16, F32];
    let combinations = types.into_iter().flat_map(|a| {
        types
            .into_iter()
            .flat_map(move |b| types.into_iter().map(move |acc| (a, b, acc)))
    });
    caps.matrix_atoms = metal_simdgroup_atoms((3, 2), true, combinations);
    limits.residency = floor.residency;
    limits.max_subgroups_per_cta = Some(limits.max_threads_per_cta.div_ceil(32));
    let metal = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();

    let (id, _, mut limits, dialect, hierarchy) = cuda_sm86_spec().into_parts();
    let (_, caps, floor, _, _) = cuda_device_spec_from_props(None, Some((8, 6))).into_parts();
    limits.min_buffer_alignment_bytes = floor.min_buffer_alignment_bytes;
    limits.max_subgroups_per_cta = Some(limits.max_threads_per_cta.div_ceil(32));
    let cuda = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
    [(BackendName::Metal, metal), (BackendName::Cuda, cuda)]
}

//! Shared synthetic Metal descriptors for source-generation controls.

use super::*;
use seismic_operand::{
    DeviceCapabilities, HardExecutionLimits, OnChipHierarchySpec, PhysicalIdentity,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};

fn test_metal_atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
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
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn test_metal_device_spec(
    gpu_family: u32,
    msl_major: u16,
    msl_minor: u16,
    matrix_atoms: Vec<MatrixAtomSpec>,
) -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Registry(gpu_family as u64),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::default(),
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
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
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 4,
                },
            ),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::MetalMsl {
            gpu_family,
            msl_major,
            msl_minor,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid Metal test DeviceSpec")
}

mod abi;
mod arithmetic;
mod memory;
mod mma;
mod pipeline;

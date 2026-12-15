use super::*;
use seismic_operand::MatrixLayoutTransparency;
use seismic_schedule::AccessMode;

fn test_matrix_atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    scale_support: MatrixScaleSupport,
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
        scale_support,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn cuda_test_device(
    dialect_floor: DialectVersionFloor,
    matrix_atoms: Vec<MatrixAtomSpec>,
) -> DeviceSpec {
    use seismic_operand::{
        DeviceCapabilities, HardExecutionLimits, OnChipHierarchySpec, PhysicalIdentity,
    };

    DeviceSpec::try_new(
        PhysicalIdentity::Registry(1),
        DeviceCapabilities {
            subgroup: seismic_operand::recipe::SubgroupContract::GuaranteedFixed(32),
            matrix_atoms,
            ..DeviceCapabilities::default()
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
                    reg_alloc_granularity: 256,
                },
            ),
            max_smem_bytes_per_cta: 49_152,
            max_static_smem_bytes_per_cta: 49_152,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        dialect_floor,
        OnChipHierarchySpec::default(),
    )
    .expect("valid test DeviceSpec")
}

fn test_wgmma_atom(
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
) -> MatrixAtomSpec {
    MatrixAtomSpec::new_dense(
        64,
        n,
        k,
        a,
        b,
        acc,
        MatrixAtomScope::Warpgroup { warps: 4 },
        Some(32),
        MatrixLayoutTransparency::ExplicitLaneMap,
    )
}

mod abi;
mod arithmetic;
mod memory;
mod mma;
mod occupancy;
mod pdl;
mod target;
mod wgmma;

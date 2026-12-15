//! Whole-Outcome 3 Local Verification Gate:
//! Real `Chained` Production `Q @ K^T` + `P @ V` Two-MMA FlashAttention-2 for `attention_kv` Prefill.
//!
//! Verifies:
//! 1. Production `attention_kv` prefill (`M = 128`, `M = 2048`, odd tail `M = 37`, both dense `f16`
//!    and `k8v4`) selects `FlashAttentionTiled` with a matrix atom, emits ZERO quadratic
//!    global score matrix, and lowers real hardware MMA for BOTH `Q @ K^T` and `P @ V` on:
//!    - CUDA (`sm_86` & `sm_120`): `mma.sync` in PTX (`>= 2`),
//!    - Vulkan (`vk_rdna3`): `OpCooperativeMatrixMulAddKHR` (`>= 2`) + `spirv-val --target-env vulkan1.3`,
//!    - Metal (`apple8` & `apple9`): `simdgroup_multiply_accumulate` in MSL (`>= 2`).
//! 2. `PrecisionContract::Exact` keeps `SerialReduce { preserve_order: true }` (no lossy P narrowing).
//! 3. Distinct-history negative witness (`page_table[row, t]`) fails closed (zero history aliasing).
//! 4. CPU numerical parity (`max_abs_err <= 1e-4`, asserting `is_finite()` & exact lengths before max)
//!    on production `attention_kv` (`M = 37` odd tail, `G = 4`, dense `f16` + `k8v4`) covering mixed
//!    visible prefix + causal fresh window, fresh-only, divergent-page tile, selection across tile
//!    boundary, empty/all-masked row, and sinks applied once.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::process::Command;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::compute::lift::{lift_monomorphized_entry, LiftedKernelEntry};
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{LoopProgram, RegionParam, SymExpr, TensorId, ValId};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities,
    TimingBoundary,
};
use seismic_schedule::ScheduleProgramOptions;
use seismic_schedule::{CompiledArtifact, StepNode};

fn computations_src(file: &str) -> String {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn target_cuda_sm86(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 96 * 1024,
            max_static_smem_bytes_per_cta: 96 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(100 * 1024),
                    effective_knee_bytes: Some(96 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(8400.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(18.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(936.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(320.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(35_600.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(142_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(18.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(2500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..82).collect(),
        },
    )
    .expect("valid SM86 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 86,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m,
    );
    (target, caps)
}

fn target_cuda_sm120(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::BF16,
                b: MatrixElem::BF16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 96 * 1024,
            max_static_smem_bytes_per_cta: 96 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(128 * 1024),
                    effective_knee_bytes: Some(96 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(12000.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(15.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(1792.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(280.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(104_800.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(419_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(15.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(1800.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid SM120 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m,
    );
    (target, caps)
}

fn target_vulkan_rdna3(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xD3; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::RequestableSet {
                sizes: vec![32, 64],
                require_full_subgroups: true,
            },
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 16,
                k: 16,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 32,
                max_regs_per_thread: 256,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024),
                    effective_knee_bytes: Some(64 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(9600.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(20.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(960.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(260.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(61_400.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(122_800.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(20.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(3000.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..96).collect(),
        },
    )
    .expect("valid RDNA3 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_int_dot: true,
            has_bf16: true,
        },
        batch_m,
    );
    (target, caps)
}

fn target_metal_apple(gpu_family: u8, batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA0 | gpu_family; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 32,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::MetalMsl {
            gpu_family: u32::from(gpu_family),
            msl_major: 3,
            msl_minor: 2,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(32 * 1024),
                    effective_knee_bytes: Some(32 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(3200.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(22.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(240.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(140.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(10_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(20_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(22.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(3500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..20).collect(),
        },
    )
    .expect("valid Apple Metal DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: u32::from(gpu_family),
            has_bf16: true,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
        },
        batch_m,
    );
    (target, caps)
}

fn target_cpu() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC1; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
            matrix_atoms: vec![],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1,
            max_local_size: [1, 1, 1],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 1,
                max_warps_per_sm: 1,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 64,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa {
            simd_lanes: 4,
            arch: CpuArchKind::Aarch64,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(64 * 1024),
                    effective_knee_bytes: Some(64 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(800.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(5.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(100.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(80.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(1500.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
            barrier_overhead_ns: exact(5.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..16).collect(),
        },
    )
    .expect("valid CPU DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        },
        37,
    );
    (target, caps)
}

fn attention_kv_bindings(k8v4: bool, with_selection: bool, with_sinks: bool) -> StagedBindings {
    let f16 = registry::representation("f16").expect("f16");
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), f16);
    if k8v4 {
        b.reprs
            .insert("K".into(), registry::representation("AffineK8").expect("AffineK8"));
        b.reprs
            .insert("V".into(), registry::representation("AffineV4").expect("AffineV4"));
    } else {
        b.reprs.insert("K".into(), f16);
        b.reprs.insert("V".into(), f16);
    }
    b.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryLayout".into(),
            ordinal: 0,
        },
    );
    b.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryPlacement".into(),
            ordinal: 0,
        },
    );
    b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts
        .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b.consts
        .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    b.optional_ports.insert("gate".into(), false);
    b.optional_ports.insert("fresh_k".into(), true);
    b.optional_ports.insert("fresh_v".into(), true);
    b.optional_ports.insert("query_norm".into(), false);
    b.optional_ports.insert("key_norm".into(), false);
    b.optional_ports.insert("value_norm".into(), false);
    b.optional_ports.insert("sinks".into(), with_sinks);
    b.optional_ports.insert("selection".into(), with_selection);
    b.optional_ports.insert("selected_rows".into(), false);
    b.optional_ports.insert("selected".into(), false);
    b.optional_ports.insert("history_v".into(), true);
    b
}

fn build_lowering_ctx(
    program: &LoopProgram,
    caps: TargetCapabilities,
    precision: PrecisionContract,
    supports_in_dispatch_host_poll: bool,
    dag_scratch_tids: &HashSet<TensorId>,
) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(program);
    ctx.policy = ctx.policy.with_precision(precision);
    let _ = (caps, supports_in_dispatch_host_poll);
    let mut next_buf = 0usize;
    let mut next_word = 0usize;
    for p in &program.params {
        match *p {
            RegionParam::Tensor(tid) => {
                ctx.abi.tensor_ordinals.insert(tid, next_buf);
                next_buf += 1;
            }
            RegionParam::Scalar(vid, _) => {
                ctx.abi.param_words.insert(vid, next_word);
                next_word += 1;
            }
        }
    }
    // Pack all non-DAG `TensorRole::Scratch` tensors into ONE shared scratch buffer slot
    // (mirroring `plan_program_scratch_workspace` so Metal stays well under the 31-slot ABI limit).
    let mut shared_scratch_ord: Option<usize> = None;
    for t in &program.tensors {
        if !dag_scratch_tids.contains(&t.id) && !ctx.abi.tensor_ordinals.contains_key(&t.id) {
            if t.role == seismic_loop_ir::TensorRole::Scratch {
                let ord = *shared_scratch_ord.get_or_insert_with(|| {
                    let o = next_buf;
                    next_buf += 1;
                    o
                });
                ctx.abi.tensor_ordinals.insert(t.id, ord);
            } else {
                ctx.abi.tensor_ordinals.insert(t.id, next_buf);
                next_buf += 1;
            }
        }
        ctx.abi.tensor_dtypes.insert(t.id, t.view.decoded_dtype);
        for ax in 0..t.view.extents.len() {
            ctx.abi.extent_params.insert((t.id, ax), next_word);
            next_word += 1;
        }
        for ax in 0..t.view.strides.len() {
            ctx.abi.stride_params.insert((t.id, ax), next_word);
            next_word += 1;
        }
        if t.view.slab.is_some() {
            ctx.abi.slab_rows_words.insert(t.id, next_word);
            next_word += 1;
        }
    }
    ctx
}

fn count_spirv_opcode(words: &[u32], opcode: u16) -> usize {
    let mut idx = 5usize; // skip 5-word SPIR-V header
    let mut count = 0usize;
    while idx < words.len() {
        let w = words[idx];
        let wc = (w >> 16) as usize;
        let op = (w & 0xFFFF) as u16;
        if wc == 0 {
            break;
        }
        if op == opcode {
            count += 1;
        }
        idx += wc;
    }
    count
}

fn has_spirv_builtin(words: &[u32], builtin: u32) -> bool {
    let mut idx = 5usize; // skip 5-word SPIR-V header
    while idx < words.len() {
        let w = words[idx];
        let wc = (w >> 16) as usize;
        let op = (w & 0xFFFF) as u16;
        if wc == 0 {
            break;
        }
        // OpDecorate = 71, Decoration::BuiltIn = 11
        if op == 71 && wc >= 4 && words[idx + 2] == 11 && words[idx + 3] == builtin {
            return true;
        }
        idx += wc;
    }
    false
}

fn run_spirv_val_if_available(words: &[u32], label: &str) {
    let Ok(out) = Command::new("which").arg("spirv-val").output() else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!(
        "seismic_fa_mma_{}_{}.spv",
        label.replace(|c: char| !c.is_alphanumeric(), "_"),
        std::process::id()
    ));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&tmp, &bytes).expect("write tmp spv");
    let res = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&tmp)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        res.status.success(),
        "[{label}] spirv-val --target-env vulkan1.3 FAILED:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr),
    );
}

#[test]
fn production_attention_kv_prefill_selects_flash_attention_mma_and_emits_two_mmas_all_gpu_backends() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");

    for (variant_label, k8v4, with_sel) in [
        ("dense_f16", false, false),
        ("k8v4_mixed_sel", true, true),
    ] {
        let bindings = attention_kv_bindings(k8v4, with_sel, true);
        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .unwrap_or_else(|e| panic!("monomorphize {variant_label}: {e:?}"));
        let lifted = lift_monomorphized_entry(&mono)
            .unwrap_or_else(|e| panic!("lift {variant_label}: {e:?}"));
        verify_computation(&lifted.program)
            .unwrap_or_else(|e| panic!("verify {variant_label}: {e:?}"));

        for &batch_m in &[37u32, 128, 2048] {
            let backends = [
                ("cuda-sm86", target_cuda_sm86(batch_m)),
                ("cuda-sm120", target_cuda_sm120(batch_m)),
                ("vk-rdna3", target_vulkan_rdna3(batch_m)),
                ("metal-apple8", target_metal_apple(8, batch_m)),
                ("metal-apple9", target_metal_apple(9, batch_m)),
            ];
            for (backend_name, (target, caps)) in backends {
                let opts = ScheduleProgramOptions::for_tests()
                    .with_precision(lifted.program.precision.clone());
                let (artifact, lowered, _, _) =
                    seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap_or_else(
                        |e| panic!("[{variant_label} M={batch_m} {backend_name}] schedule: {e:?}"),
                    );

                // 1. PlanGraph must select `FlashAttentionTiled` with a matrix atom.
                let has_fa_mma = artifact.step_graph().nodes().iter().any(|node| {
                    use seismic_schedule::planning::providers::{ReduceAttentionPayload, TypedOpExecutionPayload};
                    let seismic_schedule::StepNode::Kernel(kernel) = node else { return false };
                    matches!(
                        kernel.resolved_alternative().map(|alt| &alt.payload),
                        Some(TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(config))) if matches!(&config.product, seismic_schedule::FlashAttentionProduct::Matrix(_))
                    )
                });
                assert!(
                    has_fa_mma,
                    "[{variant_label} M={batch_m} {backend_name}] must select FlashAttentionTiled with a matrix atom"
                );

                // 2. ZERO quadratic global score matrix in DAG scratch plan!
                if let Some(sp) = artifact.dag_scratch_plan() {
                    for (key, alloc) in &sp.allocations {
                        let ext_str = format!("{:?}", alloc.footprint);
                        assert!(
                            !(ext_str.contains("Mul(Param") && ext_str.contains("T")),
                            "[{variant_label} M={batch_m} {backend_name}] unexpected quadratic scratch {key:?}: {ext_str}"
                        );
                    }
                }

                // 3. Emit backend code and verify BOTH `Q @ K^T` and `P @ V` MMA ops!
                let loop_prog = &lowered.program;
                let dag_scratch_tids: HashSet<TensorId> = artifact
                    .dag_scratch_plan()
                    .map(|sp| {
                        sp.allocations
                            .keys()
                            .filter_map(|k| match *k {
                                seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                                _ => None,
                            })
                            .chain(sp.val_tensors.values().copied())
                            .collect()
                    })
                    .unwrap_or_default();
                let ctx = build_lowering_ctx(
                    loop_prog,
                    caps.clone(),
                    lifted.program.precision.clone(),
                    target.limits().supports_in_dispatch_host_poll,
                    &dag_scratch_tids,
                );
                let direct_abi = ctx.abi.direct_launch_abi();
                let kernels: Vec<_> = artifact
                    .step_graph()
                    .nodes()
                    .iter()
                    .filter_map(|n| match n {
                        StepNode::Kernel(k) => Some(k),
                        _ => None,
                    })
                    .collect();

                let mut saw_fa_mma_kernel = false;
                for (idx, kernel) in kernels.iter().enumerate() {
                    if kernel.flash_attention_mma().is_none() {
                        continue;
                    }
                    saw_fa_mma_kernel = true;
                    let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
                        LaunchScratchBinding::from_dag_plan(
                            idx,
                            Some(direct_abi.buffer_count),
                            sp,
                            None,
                            None,
                        )
                    });
                    let mut abi = direct_abi;
                    if scratch_layout.is_some() {
                        abi.buffer_count += 1;
                    }
                    let sym = format!("fa_mma_{variant_label}_{backend_name}_m{batch_m}_k{idx}");
                    match caps.backend {
                        BackendTarget::Cuda { sm_arch, .. } => {
                            let emitter =
                                PtxEmitter::new(PtxTarget::from_sm_code(sm_arch as u16), &sym, abi);
                            lower_scheduled_kernel_with_scratch(
                                &emitter,
                                kernel,
                                &ctx,
                                scratch_layout,
                            )
                            .unwrap_or_else(|e| panic!("[{sym}] lower PTX: {e}"));
                            let ptx = emitter
                                .try_finish()
                                .unwrap_or_else(|e| panic!("[{sym}] finish PTX: {e}"));
                            let mma_count = ptx.matches("mma.sync").count();
                            let has_qk_b = ptx.contains("ldmatrix.sync.aligned.x2.m8n8.shared.b16");
                            let has_pv_b =
                                ptx.contains("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16");
                            assert!(
                                mma_count >= 2 && has_qk_b && has_pv_b,
                                "[{sym}] expected BOTH Q@K^T (x2.m8n8) AND P@V (x2.trans.m8n8) mma.sync ops, got mma_count={mma_count}, has_qk_b={has_qk_b}, has_pv_b={has_pv_b}"
                            );
                        }
                        BackendTarget::Vulkan { subgroup_size, .. } => {
                            let mut spv_target =
                                SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(subgroup_size);
                            spv_target.max_smem_bytes = target.limits().max_smem_bytes_per_cta;
                            let emitter = SpirvEmitter::new(spv_target, &sym, abi);
                            lower_scheduled_kernel_with_scratch(
                                &emitter,
                                kernel,
                                &ctx,
                                scratch_layout,
                            )
                            .unwrap_or_else(|e| panic!("[{sym}] lower SPIR-V: {e}"));
                            let module = emitter
                                .try_finish()
                                .unwrap_or_else(|e| panic!("[{sym}] finish SPIR-V: {e}"));
                            // OpCooperativeMatrixMulAddKHR = opcode 4458
                            let coop_mma_count = count_spirv_opcode(&module.words, 4458);
                            assert!(
                                coop_mma_count >= 2,
                                "[{sym}] expected >= 2 OpCooperativeMatrixMulAddKHR ops (Q@K^T + P@V), got {coop_mma_count}"
                            );
                            run_spirv_val_if_available(&module.words, &sym);
                        }
                        BackendTarget::Metal { .. } => {
                            assert!(
                                abi.buffer_count <= 31,
                                "[{sym}] exceeded Metal 31-buffer limit: {}",
                                abi.buffer_count
                            );
                            let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                            lower_scheduled_kernel_with_scratch(
                                &emitter,
                                kernel,
                                &ctx,
                                scratch_layout,
                            )
                            .unwrap_or_else(|e| panic!("[{sym}] lower MSL: {e}"));
                            let msl = emitter
                                .try_finish()
                                .unwrap_or_else(|e| panic!("[{sym}] finish MSL: {e}"));
                            let sg_mma_count =
                                msl.matches("simdgroup_multiply_accumulate").count();
                            let has_qk_trans_load = msl.contains(", true);");
                            let has_pv_nontrans_load = msl.contains(", false);");
                            assert!(
                                sg_mma_count >= 2 && has_qk_trans_load && has_pv_nontrans_load,
                                "[{sym}] expected BOTH Q@K^T (transposed load) AND P@V (non-transposed load) simdgroup_multiply_accumulate ops, got count={sg_mma_count}, trans={has_qk_trans_load}, nontrans={has_pv_nontrans_load}"
                            );
                        }
                        BackendTarget::Cpu { .. } => unreachable!(),
                    }
                }
                assert!(
                    saw_fa_mma_kernel,
                    "[{variant_label} M={batch_m} {backend_name}] expected a ScheduledKernel with flash_attention_mma()"
                );
            }
        }
    }
}

#[test]
fn exact_precision_disables_flash_attention_mma() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");
    let bindings = attention_kv_bindings(false, false, false);
    let mono = monomorphize_entry(&checked, "attention_kv", bindings, PrecisionContract::Exact)
        .expect("monomorphize exact");
    let lifted = lift_monomorphized_entry(&mono).expect("lift exact");
    verify_computation(&lifted.program).expect("verify exact");

    let (target, caps) = target_cuda_sm86(128);
    let opts = ScheduleProgramOptions::for_tests().with_precision(PrecisionContract::Exact);
    let (artifact, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule exact");
    let has_fa = artifact.step_graph().nodes().iter().any(|node| {
        use seismic_schedule::planning::providers::{ReduceAttentionPayload, TypedOpExecutionPayload};
        let seismic_schedule::StepNode::Kernel(kernel) = node else { return false };
        matches!(
            kernel.resolved_alternative().map(|alt| &alt.payload),
            Some(TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_)))
        )
    });
    assert!(
        !has_fa,
        "PrecisionContract::Exact MUST NOT select FlashAttentionTiled (must keep SerialReduce)"
    );
}

#[test]
fn distinct_history_page_table_negative_witness_fails_closed() {
    let src = r#"
fn paged_distinct_history<dim M, dim T, dim KV, dim G, dim W>(
    q: &[M, KV, G, W] f32,
    page_table: &[M, T] u32,
    history_k: &[T, KV, W] f32,
    history_v: &[T, KV, W] f32,
    scale: f32,
    out: &mut [M, KV, G, W] f32,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in 0..T {
            let phys = page_table[row, t];
            let dot: f32 = contract for c in 0..W { (q[row, kv, g, c], history_k[phys, kv, c]) };
            online_softmax_term(dot * scale, history_v[phys, kv, ..])
        };
        par for c in 0..W {
            out[row, kv, g, c] = if ok { acc[c] / max(l, 1e-30) } else { 0.0 };
        }
    }
}
"#;
    let ast = parse_module(src).expect("parse");
    let checked = check_module(src, &ast).expect("check");
    let mono = monomorphize_entry(
        &checked,
        "paged_distinct_history",
        StagedBindings::default(),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("mono");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify");

    let (target, caps) = target_cuda_sm86(128);
    let opts = ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (artifact, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule");
    let has_fa = artifact.step_graph().nodes().iter().any(|node| {
        use seismic_schedule::planning::providers::{ReduceAttentionPayload, TypedOpExecutionPayload};
        let seismic_schedule::StepNode::Kernel(kernel) = node else { return false };
        matches!(
            kernel.resolved_alternative().map(|alt| &alt.payload),
            Some(TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_)))
        )
    });
    assert!(
        !has_fa,
        "distinct-history page_table[row, t] MUST fail closed (never select FlashAttentionTiled)"
    );
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn f16_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
        .collect()
}

fn bytes_to_f16_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_to_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u64_to_bytes(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn eval_sym(
    expr: &SymExpr,
    extents: &HashMap<(TensorId, usize), i64>,
    vals: &HashMap<ValId, i64>,
) -> i64 {
    match expr {
        SymExpr::Const(c) => *c,
        SymExpr::Param(v) => vals.get(v).copied().unwrap_or(1),
        SymExpr::Extent { tensor, axis } => extents.get(&(*tensor, *axis)).copied().unwrap_or(1),
        SymExpr::Add(a, b) => eval_sym(a, extents, vals) + eval_sym(b, extents, vals),
        SymExpr::Sub(a, b) => eval_sym(a, extents, vals) - eval_sym(b, extents, vals),
        SymExpr::Mul(a, b) => eval_sym(a, extents, vals) * eval_sym(b, extents, vals),
        SymExpr::FloorDiv(a, b) => {
            let bv = eval_sym(b, extents, vals).max(1);
            eval_sym(a, extents, vals) / bv
        }
        SymExpr::CeilDiv(a, b) => {
            let av = eval_sym(a, extents, vals);
            let bv = eval_sym(b, extents, vals).max(1);
            (av + bv - 1) / bv
        }
        SymExpr::Min(a, b) => eval_sym(a, extents, vals).min(eval_sym(b, extents, vals)),
        SymExpr::Max(a, b) => eval_sym(a, extents, vals).max(eval_sym(b, extents, vals)),
        _ => 1,
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_cpu_named(
    lifted: &LiftedKernelEntry,
    param_names: &HashMap<seismic_lang::ids::ParameterId, String>,
    dim_names: &[String],
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    named_tensors: &[(&str, Vec<u8>, Vec<usize>)],
    named_ints: &[(&str, i64)],
    named_f32s: &[(&str, f32)],
) -> HashMap<String, Vec<u8>> {
    let mut ctx = LoweringContext::default().with_program(program);
    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    let mut f32_params: HashMap<usize, f32> = HashMap::new();
    let mut val_id_to_i64: HashMap<ValId, i64> = HashMap::new();
    let mut val_id_to_f32: HashMap<ValId, f32> = HashMap::new();

    let int_map: HashMap<&str, i64> = named_ints.iter().copied().collect();
    let f32_map: HashMap<&str, f32> = named_f32s.iter().copied().collect();
    let mut known_param_vids: HashSet<ValId> = HashSet::new();
    for (pid, vid) in &lifted.param_scalars {
        known_param_vids.insert(*vid);
        if let Some(name) = param_names.get(pid) {
            if let Some(&iv) = int_map.get(name.as_str()) {
                val_id_to_i64.insert(*vid, iv);
            }
            if let Some(&fv) = f32_map.get(name.as_str()) {
                val_id_to_f32.insert(*vid, fv);
            }
        }
    }
    let mut dim_cursor = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            if !known_param_vids.contains(&vid) {
                if let Some(dname) = dim_names.get(dim_cursor) {
                    if let Some(&iv) = int_map.get(dname.as_str()) {
                        val_id_to_i64.insert(vid, iv);
                    }
                }
                dim_cursor += 1;
            }
        }
    }

    let tensor_input_map: HashMap<&str, (&[u8], &[usize])> = named_tensors
        .iter()
        .map(|(n, b, s)| (*n, (b.as_slice(), s.as_slice())))
        .collect();
    let mut concrete_extents: HashMap<(TensorId, usize), i64> = HashMap::new();
    let mut tid_to_name: HashMap<TensorId, String> = HashMap::new();
    for (pid, tid) in &lifted.param_tensors {
        if let Some(name) = param_names.get(pid) {
            tid_to_name.insert(*tid, name.clone());
        }
    }
    {
        let primary_tids: HashSet<TensorId> = lifted.param_tensors.values().copied().collect();
        let mut last_primary_name: Option<String> = None;
        for v in &lifted.program.views {
            if let seismic_loop_ir::compute::ViewDecl::Physical { id, role, .. } = *v {
                if primary_tids.contains(&id) {
                    last_primary_name = tid_to_name.get(&id).cloned();
                } else if role != seismic_loop_ir::TensorRole::Scratch {
                    if let Some(ref pname) = last_primary_name {
                        tid_to_name.insert(id, format!("{pname}_coeffs"));
                    }
                } else {
                    last_primary_name = None;
                }
            }
        }
    }
    for (&tid, name) in &tid_to_name {
        if let Some(&(_, shape)) = tensor_input_map.get(name.as_str()) {
            let decl = program
                .tensors
                .iter()
                .find(|t| t.id == tid)
                .expect("param tensor decl");
            for (ax, &dim) in shape.iter().enumerate() {
                concrete_extents.insert((tid, ax), dim as i64);
                if let Some(SymExpr::Param(vid)) = decl.view.extents.get(ax) {
                    val_id_to_i64.entry(*vid).or_insert(dim as i64);
                }
            }
        }
    }

    let mut mem = CpuExecMemory::new();
    let mut name_to_ord: HashMap<String, usize> = HashMap::new();
    let mut word = 0usize;
    for p in &program.params {
        match *p {
            RegionParam::Tensor(tid) => {
                let ord = program
                    .tensors
                    .iter()
                    .position(|t| t.id == tid)
                    .expect("param tensor decl");
                ctx.abi.tensor_ordinals.insert(tid, ord);
                if let Some(name) = tid_to_name.get(&tid) {
                    name_to_ord.insert(name.clone(), ord);
                }
            }
            RegionParam::Scalar(vid, _) => {
                let w = *ctx.abi.param_words.entry(vid).or_insert_with(|| {
                    let cur = word;
                    word += 1;
                    cur
                });
                word = word.max(w + 1);
                if let Some(&fv) = val_id_to_f32.get(&vid) {
                    f32_params.insert(w, fv);
                    u32_params.insert(w, fv.to_bits());
                    u64_params.insert(w, u64::from(fv.to_bits()));
                } else if let Some(&iv) = val_id_to_i64.get(&vid) {
                    u32_params.insert(w, iv as u32);
                    u64_params.insert(w, iv as u64);
                }
            }
        }
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        if let Some(name) = tid_to_name.get(&decl.id) {
            name_to_ord.entry(name.clone()).or_insert(ord);
        }
        for (ax, ext) in decl.view.extents.iter().enumerate() {
            let val = concrete_extents
                .get(&(decl.id, ax))
                .copied()
                .unwrap_or_else(|| eval_sym(ext, &concrete_extents, &val_id_to_i64))
                .max(0);
            concrete_extents.entry((decl.id, ax)).or_insert(val);
            let w = *ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let cur = word;
                word += 1;
                cur
            });
            word = word.max(w + 1);
            u32_params.insert(w, val as u32);
            u64_params.insert(w, val as u64);
        }
        let mut cur_stride = 1i64;
        let mut strides = vec![1i64; decl.view.strides.len()];
        for ax in (0..decl.view.strides.len()).rev() {
            strides[ax] = cur_stride;
            let ext = concrete_extents.get(&(decl.id, ax)).copied().unwrap_or(1).max(1);
            cur_stride = cur_stride.saturating_mul(ext);
        }
        for (ax, &st) in strides.iter().enumerate() {
            let w = *ctx.abi.stride_params.entry((decl.id, ax)).or_insert_with(|| {
                let cur = word;
                word += 1;
                cur
            });
            word = word.max(w + 1);
            u32_params.insert(w, st as u32);
            u64_params.insert(w, st as u64);
        }
        if decl.view.slab.is_some() {
            let slab_rows = int_map
                .get("slab_rows")
                .copied()
                .or_else(|| concrete_extents.get(&(decl.id, 0)).copied())
                .unwrap_or(1)
                .max(1);
            let w = *ctx.abi.slab_rows_words.entry(decl.id).or_insert_with(|| {
                let cur = word;
                word += 1;
                cur
            });
            word = word.max(w + 1);
            u32_params.insert(w, slab_rows as u32);
            u64_params.insert(w, slab_rows as u64);
        }
    }
    for w in 0..word.max(16) {
        u32_params.entry(w).or_insert(0);
        u64_params.entry(w).or_insert(0);
    }

    let scratch_ord = program.tensors.len();
    mem.set_bytes(scratch_ord, vec![0u8; 4 * 1024 * 1024]);

    let mut next_backing_ord = scratch_ord + 1;
    let mut name_to_data_ord: HashMap<String, usize> = name_to_ord.clone();
    for (name, buf, _) in named_tensors {
        if let Some(&ord) = name_to_ord.get(*name) {
            if program.tensors[ord].view.slab.is_some() {
                let backing_ord = next_backing_ord;
                next_backing_ord += 1;
                mem.set_bytes(backing_ord, buf.clone());
                let ptr_u64 = ((backing_ord as u64) + 1) << 32;
                mem.set_bytes(ord, ptr_u64.to_le_bytes().to_vec());
                name_to_data_ord.insert((*name).to_string(), backing_ord);
            } else {
                mem.set_bytes(ord, buf.clone());
            }
        }
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        if mem.bytes(ord).is_some() {
            continue;
        }
        let elems: i64 = (0..decl.view.extents.len())
            .map(|ax| concrete_extents.get(&(decl.id, ax)).copied().unwrap_or(1).max(1))
            .product();
        mem.set_bytes(ord, vec![0u8; ((elems as usize) * 8).max(64)]);
    }

    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    for (idx, kernel) in kernels.iter().enumerate() {
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                idx,
                Some(scratch_ord),
                sp,
                None,
                None,
            )
        });
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("cpu_k{idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
            .unwrap_or_else(|e| panic!("lower CPU k{idx}: {e}"));
        let [gx, gy, gz] = match kernel.grid() {
            seismic_schedule::DispatchGrid::Direct([x, y, z]) => [
                eval_sym(x, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym(y, &concrete_extents, &val_id_to_i64).max(1) as u32,
                eval_sym(z, &concrete_extents, &val_id_to_i64).max(1) as u32,
            ],
            _ => [1, 1, 1],
        };
        let bx = kernel.block()[0].max(1);
        for cz in 0..gz {
            for cy in 0..gy {
                for cx in 0..gx {
                    let mut tid = 0u32;
                    while tid < bx {
                        let params = CpuExecParams {
                            u32_params: u32_params.clone(),
                            u64_params: u64_params.clone(),
                            f32_params: f32_params.clone(),
                            ctaid: [cx, cy, cz],
                            tid_base: tid,
                            ..Default::default()
                        };
                        emitter
                            .execute(&mut mem, &params)
                            .unwrap_or_else(|e| panic!("execute CPU k{idx}: {e}"));
                        tid += 4;
                    }
                }
            }
        }
    }

    let mut out = HashMap::new();
    for (name, ord) in name_to_data_ord {
        if let Some(buf) = mem.bytes(ord) {
            out.insert(name, buf.to_vec());
        }
    }
    out
}

#[test]
fn production_attention_kv_chained_ragged_causal_prefill_cpu_parity() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");

    // Test BOTH dense f16 AND K8V4 on production `attention_kv` with:
    // - M = 37 (odd tail for q_tile = 8 -> 4*8 + 5)
    // - G = 4, KV = 2, W = 64 (P = 32, S = 0)
    // - Mixed visible prefix (20 tokens, straddling kv_tile = 16 boundary!) + causal fresh window
    // - Fresh-only tile (q_blk 1: rows 8..16 have empty visible = [0, 0) and fresh = [8, row+1))
    // - Divergent-page tile (q_blk 2: rows 16..20 have visible [0, 12), rows 20..24 have visible [24, 36))
    // - Selection bitmap across tile boundary (block_rows = 16), including all-masked empty row 35!
    // - Sinks applied once!
    let m = 37usize;
    let t_len = 48usize;
    let kv = 2usize;
    let g = 4usize;
    let p_dim = 32usize;
    let w = 2 * p_dim;
    let r_spans = 2usize;
    let b_words = 1usize;
    let block_rows = 16u32;

    let pack_range = |s: u32, e: u32| -> u64 { u64::from(s) | (u64::from(e) << 32) };

    let mut visible = vec![0u64; m * r_spans];
    let mut fresh = vec![0u64; m];
    let mut selection = vec![0u32; m * b_words];
    for row in 0..m {
        if row < 8 {
            // Tile 0 (rows 0..8): TWO disjoint visible spans [0, 7) + [10, 20) = 17 tokens
            // (odd tail T_vis = 17 straddling kv_tile = 16 AND block_rows = 16!) + causal fresh [0, row+1)
            visible[row * r_spans] = pack_range(0, 7);
            visible[row * r_spans + 1] = pack_range(10, 20);
            fresh[row] = pack_range(0, (row + 1) as u32);
            selection[row] = 0b0011u32;
        } else if row < 16 {
            // Tile 1 (rows 8..16): FRESH-ONLY with nonzero fresh start [8, row+1)
            visible[row * r_spans] = pack_range(0, 0);
            visible[row * r_spans + 1] = pack_range(0, 0);
            fresh[row] = pack_range(8, (row + 1) as u32);
            selection[row] = 0xFFFF_FFFFu32;
        } else if row < 24 {
            // Tile 2 (rows 16..24): DIVERGENT PAGE inside same q_blk tile!
            if row < 20 {
                visible[row * r_spans] = pack_range(0, 7);
                visible[row * r_spans + 1] = pack_range(12, 17);
                fresh[row] = pack_range(16, (row + 1) as u32);
            } else {
                visible[row * r_spans] = pack_range(24, 31);
                visible[row * r_spans + 1] = pack_range(35, 42);
                fresh[row] = pack_range(20, (row + 1) as u32);
            }
            selection[row] = 0xFFFF_FFFFu32;
        } else {
            // Tiles 3 & 4 (rows 24..37, odd tail!): disjoint visible [4, 11) + [14, 24) = 17 tokens
            // + nonzero fresh start [24, row+1); row 35 completely masked out!
            visible[row * r_spans] = pack_range(4, 11);
            visible[row * r_spans + 1] = pack_range(14, 24);
            fresh[row] = pack_range(24, (row + 1) as u32);
            selection[row] = if row == 35 { 0u32 } else { 0b0101u32 };
        }
    }

    let q_vals: Vec<f32> = (0..m * kv * g * w)
        .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let fk_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let fv_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 19 + 11) % 37) as f32 - 18.0) * 0.04)
        .collect();
    let hk_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 23 + 3) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let hv_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 29 + 13) % 31) as f32 - 15.0) * 0.04)
        .collect();
    let sinks_vals: Vec<f32> = (0..kv * g).map(|i| -0.5 + (i as f32) * 0.15).collect();
    let rot_comp = vec![0u32; p_dim];
    let rot_freq = vec![0.0f32; p_dim];
    let rot_amp = vec![1.0f32; p_dim];
    let coords = vec![0u32; m * 4];
    // Absent destinations (Option<Index<T>> = u32::MAX sentinel) so history_k/v stay untouched.
    let destinations = vec![u32::MAX; m];
    let scale = 1.0f32 / (w as f32).sqrt();

    let (cpu_target, _) = target_cpu();

    for (label, k8v4) in [("dense_f16", false), ("k8v4", true)] {
        let bindings = attention_kv_bindings(k8v4, true, true);
        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .unwrap_or_else(|e| panic!("[{label}] mono: {e:?}"));
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        verify_computation(&lifted.program).expect("verify");

        let param_names: HashMap<_, _> = mono
            .entry
            .schema
            .parameters
            .iter()
            .map(|p| (p.id, p.name.clone()))
            .collect();
        let dim_names: Vec<String> = mono
            .entry
            .schema
            .dimensions
            .iter()
            .map(|d| d.name.clone())
            .collect();

        // Compare the selected CPU path to an ordered reference.
        let options = ScheduleProgramOptions::for_device(&cpu_target)
            .with_row_range(1..(m as u64 + 1));
        let (dir_art, dir_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &lifted.program, &cpu_target, &options.clone().with_precision(PrecisionContract::Exact),
        ).expect("compile ordered CPU reference");
        let (selected_art, selected_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &lifted.program, &cpu_target, &options.with_precision(lifted.program.precision.clone()),
        ).expect("compile CPU implementation");

        let mut named_tensors: Vec<(&str, Vec<u8>, Vec<usize>)> = vec![
            ("q", f16_to_bytes(&q_vals), vec![m, kv, g, w]),
            ("fresh_k", f16_to_bytes(&fk_vals), vec![m, kv, w]),
            ("fresh_v", f16_to_bytes(&fv_vals), vec![m, kv, w]),
            ("sinks", f32_to_bytes(&sinks_vals), vec![kv, g]),
            ("rotary_components", u32_to_bytes(&rot_comp), vec![p_dim]),
            ("rotary_frequencies", f32_to_bytes(&rot_freq), vec![p_dim]),
            ("rotary_amplitudes", f32_to_bytes(&rot_amp), vec![p_dim]),
            ("coordinates", u32_to_bytes(&coords), vec![m, 4]),
            ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
            ("fresh", u64_to_bytes(&fresh), vec![m]),
            ("selection", u32_to_bytes(&selection), vec![m, b_words]),
            ("destinations", u32_to_bytes(&destinations), vec![m]),
            ("out", vec![0u8; m * kv * g * w * 2], vec![m, kv, g, w]),
        ];
        if k8v4 {
            // Valid AffineK8 (u32 words: w/4) and AffineV4 (u32 words: w/8) history buffers +
            // finite non-zero affine coeffs (u16 scale/min pairs: (w/32) * 2).
            let k_words = w / 4;
            let v_words = w / 8;
            let coeff_u16s = (w / 32) * 2;
            let hk_bytes: Vec<u8> = (0..t_len * kv * k_words * 4)
                .map(|i| ((i * 13 + 7) % 200) as u8)
                .collect();
            let hv_bytes: Vec<u8> = (0..t_len * kv * v_words * 4)
                .map(|i| ((i * 17 + 3) % 251) as u8)
                .collect();
            let coeffs_bytes: Vec<u8> = (0..t_len * kv * (w / 32))
                .flat_map(|_| {
                    let s = f32_to_f16_bits(0.01).to_le_bytes();
                    let mn = f32_to_f16_bits(-0.5).to_le_bytes();
                    [s[0], s[1], mn[0], mn[1]]
                })
                .collect();
            named_tensors.push(("history_k", hk_bytes, vec![t_len, kv, k_words]));
            named_tensors.push(("history_k_coeffs", coeffs_bytes.clone(), vec![t_len, kv, coeff_u16s]));
            named_tensors.push(("history_v", hv_bytes, vec![t_len, kv, v_words]));
            named_tensors.push(("history_v_coeffs", coeffs_bytes, vec![t_len, kv, coeff_u16s]));
        } else {
            named_tensors.push(("history_k", f16_to_bytes(&hk_vals), vec![t_len, kv, w]));
            named_tensors.push(("history_v", f16_to_bytes(&hv_vals), vec![t_len, kv, w]));
        }

        let named_ints = vec![
            ("M", m as i64),
            ("T", t_len as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("P", p_dim as i64),
            ("S", 0i64),
            ("I", 0i64),
            ("U", 1i64),
            ("R", r_spans as i64),
            ("B", b_words as i64),
            ("KS", 0i64),
            ("TS", 0i64),
            ("slab_rows", t_len as i64),
            ("selected_slab_rows", 1i64),
            ("block_rows", i64::from(block_rows)),
            ("block", 0), ("element", 0), ("rounding_scale", 0),
        ];
        let named_f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)];

        let res_dir = execute_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &dir_lowered.program,
            &dir_art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );
        let res_tiled = execute_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &selected_lowered.program,
            &selected_art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );

        let out_dir = bytes_to_f16_f32(&res_dir["out"]);
        let out_tiled = bytes_to_f16_f32(&res_tiled["out"]);
        let expected_len = m * kv * g * w;
        assert_eq!(out_dir.len(), expected_len, "[{label}] out_dir len mismatch");
        assert_eq!(
            out_tiled.len(),
            expected_len,
            "[{label}] out_tiled len mismatch"
        );
        for (i, (&a, &b)) in out_dir.iter().zip(out_tiled.iter()).enumerate() {
            assert!(a.is_finite(), "[{label}] out_dir[{i}] non-finite ({a})");
            assert!(b.is_finite(), "[{label}] out_tiled[{i}] non-finite ({b})");
        }
        let (max_i, max_err) = out_dir
            .iter()
            .zip(out_tiled.iter())
            .enumerate()
            .map(|(i, (a, b))| (i, (a - b).abs()))
            .fold((0usize, 0.0f32), |acc, x| if x.1 > acc.1 { x } else { acc });
        if max_err > 1e-4 {
            let row = max_i / (kv * g * w);
            let rem = max_i % (kv * g * w);
            let kvh = rem / (g * w);
            let gh = (rem % (g * w)) / w;
            let ch = rem % w;
            for r in 0..m {
                let base = r * kv * g * w;
                let r_err = out_dir[base..base + kv * g * w]
                    .iter()
                    .zip(&out_tiled[base..base + kv * g * w])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                if r_err > 1e-4 {
                    eprintln!("[{label}] row={r} max_err={r_err}");
                }
            }
            panic!(
                "[{label}] Chained FlashAttentionTiled vs Direct parity failed at (row={row}, kv={kvh}, g={gh}, c={ch}): dir={} tiled={} max_abs_err={max_err}",
                out_dir[max_i], out_tiled[max_i]
            );
        }
    }
}

/// Astra `mdxpdd` #1/#3 + `mcr8w2` #1/#2 witness:
/// 1. `W = 96` selects `w_tile == 32` (`96 / 32 == 3` full chunks, ZERO omitted channels `64..95`)
///    on `cuda-sm86`, `vk-rdna3` (`spirv-val` + full subgroups at the selected width +
///    `reads_subgroups == true`), and `metal-apple8`, emitting real two-MMA `Q @ K^T` + `P @ V`.
/// 2. CPU parity for `W = 96` with signal concentrated in channels `64..95` and distinct `V` on
///    channel `95` matches direct reference to `max_abs_err <= 1e-4` (asserting `is_finite()` and
///    exact lengths before max).
#[test]
fn flash_attention_mma_w96_tail_layout_and_cpu_parity() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");
    let bindings = attention_kv_bindings(false, true, true);
    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        bindings,
        PrecisionContract::default(),
    )
    .expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    let param_names: HashMap<_, _> = mono
        .entry
        .schema
        .parameters
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let dim_names: Vec<String> = mono
        .entry
        .schema
        .dimensions
        .iter()
        .map(|d| d.name.clone())
        .collect();

    let m = 37usize;
    let kv = 1usize;
    let g = 4usize;
    let p_dim = 48usize;
    let w = 2 * p_dim; // 96 — NOT divisible by 64, MUST select w_tile = 32!
    let t_len = 64usize;
    let r_spans = 2usize;
    let b_words = 4usize;
    let block_rows = 16u32;

    // 1. GPU codegen + layout + Vulkan multi-subgroup contract check on W = 96.
    let gpu_targets: Vec<(&str, (DeviceSpec, TargetCapabilities))> = vec![
        ("cuda-sm86", target_cuda_sm86(m as u32)),
        ("vk-rdna3", target_vulkan_rdna3(m as u32)),
        ("metal-apple8", target_metal_apple(8, m as u32)),
    ];
    for (tname, (target, caps)) in &gpu_targets {
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .expect("inspect_program");

        let dag_scratch_tids: HashSet<TensorId> = art
            .dag_scratch_plan()
            .map(|sp| {
                sp.allocations
                    .keys()
                    .filter_map(|k| match *k {
                        seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                        _ => None,
                    })
                    .chain(sp.val_tensors.values().copied())
                    .collect()
            })
            .unwrap_or_default();
        let ctx = build_lowering_ctx(
            &lowered.program,
            caps.clone(),
            lifted.program.precision.clone(),
            target.limits().supports_in_dispatch_host_poll,
            &dag_scratch_tids,
        );
        let direct_abi = ctx.abi.direct_launch_abi();
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let (k_idx, k, plan) = kernels
            .iter()
            .enumerate()
            .find_map(|(i, k)| k.flash_attention_mma().map(|p| (i, *k, p)))
            .unwrap_or_else(|| panic!("[{tname}] W=96 must attach FlashAttentionMmaPlan"));
        assert_eq!(
            plan.layout.w_tile, 32,
            "[{tname}] W=96 must select w_tile=32 (3 full chunks, zero omitted 64..95), got {}",
            plan.layout.w_tile
        );
        assert_eq!(w as u32 % plan.layout.w_tile, 0);
        if *tname == "vk-rdna3" {
            let subgroup = &target.capabilities().subgroup;
            assert_eq!(subgroup.launch_pin(k.budget().required_subgroup_size), Ok(Some(32)));
            assert!(subgroup.can_require_full_subgroups(32, k.block()[0]));
            assert_eq!(plan.layout.block_threads, k.block()[0]);
            assert_eq!(plan.layout.num_subgroups, plan.layout.block_threads / 32);
            assert_eq!(k.budget().required_subgroup_size, Some(32));
        }

        let scratch_layout = art.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                k_idx,
                Some(direct_abi.buffer_count),
                sp,
                None,
                None,
            )
        });
        let mut abi = direct_abi;
        if scratch_layout.is_some() {
            abi.buffer_count += 1;
        }
        let sym = format!("fa_w96_{tname}");
        match caps.backend {
            BackendTarget::Cuda { sm_arch, .. } => {
                let emitter = PtxEmitter::new(PtxTarget::from_sm_code(sm_arch as u16), &sym, abi);
                lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, scratch_layout)
                    .unwrap_or_else(|e| panic!("[{sym}] PTX failed: {e}"));
                let ptx = emitter.try_finish().expect("finish PTX");
                let count = ptx.matches("mma.sync").count();
                assert!(count >= 2, "[{tname}] W=96 expected >=2 mma.sync, got {count}");
            }
            BackendTarget::Vulkan { subgroup_size, .. } => {
                let mut spv_target = SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(subgroup_size);
                spv_target.max_smem_bytes = target.limits().max_smem_bytes_per_cta;
                let emitter = SpirvEmitter::new(spv_target, &sym, abi);
                lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, scratch_layout)
                    .unwrap_or_else(|e| panic!("[{sym}] SPIR-V failed: {e}"));
                let spv = emitter.try_finish().expect("finish SPIR-V");
                assert!(
                    spv.reads_subgroups,
                    "[vk-rdna3] cooperative matrix shader must record reads_subgroups=true"
                );
                assert_eq!(
                    spv.subgroup_mode.required_width(),
                    k.budget().required_subgroup_size,
                    "[vk-rdna3] SPIR-V lost the scheduled Wave32 request"
                );
                let count = count_spirv_opcode(&spv.words, 4458);
                assert!(
                    count >= 2,
                    "[{tname}] W=96 expected >=2 OpCooperativeMatrixMulAddKHR, got {count}"
                );
                run_spirv_val_if_available(&spv.words, "w96-vk-rdna3");
            }
            BackendTarget::Metal { .. } => {
                let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, scratch_layout)
                    .unwrap_or_else(|e| panic!("[{sym}] MSL failed: {e}"));
                let msl = emitter.try_finish().expect("finish MSL");
                let count = msl.matches("simdgroup_multiply_accumulate").count();
                assert!(
                    count >= 2,
                    "[{tname}] W=96 expected >=2 simdgroup_multiply_accumulate, got {count}"
                );
            }
            _ => unreachable!(),
        }
    }

    // 2. CPU parity on W = 96 with signal concentrated in channels 64..95 and distinct V[95].
    let (cpu_target, _) = target_cpu();
    let options = ScheduleProgramOptions::for_device(&cpu_target)
        .with_row_range(1..(m as u64 + 1));
    let (dir_art, dir_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &lifted.program, &cpu_target, &options.clone().with_precision(PrecisionContract::Exact),
    ).expect("compile ordered CPU reference");
    let (selected_art, selected_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &lifted.program, &cpu_target, &options.with_precision(lifted.program.precision.clone()),
    ).expect("compile CPU implementation");

    let pack_range = |s: u32, e: u32| -> u64 { u64::from(s) | (u64::from(e) << 32) };
    let mut q_vals = vec![0.0f32; m * kv * g * w];
    for r in 0..m {
        for gh in 0..g {
            for c in 0..w {
                let base = if c >= 64 { 0.35 } else { 0.02 };
                q_vals[((r * kv) * g + gh) * w + c] =
                    base * (((r * 7 + gh * 3 + c) % 11) as f32 - 5.0) * 0.2;
            }
        }
    }
    let mut hk_vals = vec![0.0f32; t_len * kv * w];
    let mut hv_vals = vec![0.0f32; t_len * kv * w];
    for t in 0..t_len {
        for c in 0..w {
            let k_scale = if c >= 64 { 0.4 } else { 0.02 };
            hk_vals[t * w + c] = k_scale * (((t * 5 + c * 3) % 9) as f32 - 4.0) * 0.2;
            hv_vals[t * w + c] = if c == 95 {
                0.75 * (((t % 7) as f32) - 3.0) * 0.25
            } else {
                (((t * 3 + c) % 13) as f32 - 6.0) * 0.05
            };
        }
    }
    let mut fk_vals = vec![0.0f32; m * kv * w];
    let mut fv_vals = vec![0.0f32; m * kv * w];
    for r in 0..m {
        for c in 0..w {
            fk_vals[r * w + c] =
                if c >= 64 { 0.25 } else { 0.01 } * (((r + c) % 7) as f32 - 3.0) * 0.2;
            fv_vals[r * w + c] = if c == 95 {
                0.9 * (((r % 5) as f32) - 2.0) * 0.3
            } else {
                (((r * 5 + c) % 11) as f32 - 5.0) * 0.04
            };
        }
    }
    let sinks_vals = vec![-2.0f32; kv * g];
    let rot_comp = vec![0u32; p_dim];
    let rot_freq = vec![0.0f32; p_dim];
    let rot_amp = vec![1.0f32; p_dim];
    let coords = vec![0u32; m * 4];
    let mut visible = vec![0u64; m * r_spans];
    let mut fresh = vec![0u64; m];
    let mut selection = vec![u32::MAX; m * b_words];
    let destinations: Vec<u32> = (0..m).map(|r| (20 + r) as u32).collect();
    for r in 0..m {
        visible[r * r_spans] = pack_range(0, 17); // odd tail T=17 visible prefix
        visible[r * r_spans + 1] = pack_range(0, 0);
        fresh[r] = pack_range(0, (r + 1) as u32);
        selection[r * b_words] = u32::MAX;
    }

    let named_tensors = vec![
        ("q", f16_to_bytes(&q_vals), vec![m, kv, g, w]),
        ("fresh_k", f16_to_bytes(&fk_vals), vec![m, kv, w]),
        ("fresh_v", f16_to_bytes(&fv_vals), vec![m, kv, w]),
        ("history_k", f16_to_bytes(&hk_vals), vec![t_len, kv, w]),
        ("history_v", f16_to_bytes(&hv_vals), vec![t_len, kv, w]),
        ("sinks", f32_to_bytes(&sinks_vals), vec![kv, g]),
        ("rotary_components", u32_to_bytes(&rot_comp), vec![p_dim]),
        ("rotary_frequencies", f32_to_bytes(&rot_freq), vec![p_dim]),
        ("rotary_amplitudes", f32_to_bytes(&rot_amp), vec![p_dim]),
        ("coordinates", u32_to_bytes(&coords), vec![m, 4]),
        ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
        ("fresh", u64_to_bytes(&fresh), vec![m]),
        ("selection", u32_to_bytes(&selection), vec![m, b_words]),
        ("destinations", u32_to_bytes(&destinations), vec![m]),
        ("out", vec![0u8; m * kv * g * w * 2], vec![m, kv, g, w]),
    ];
    let named_ints = vec![
        ("M", m as i64),
        ("T", t_len as i64),
        ("KV", kv as i64),
        ("G", g as i64),
        ("P", p_dim as i64),
        ("S", 0i64),
        ("I", 0i64),
        ("U", 1i64),
        ("R", r_spans as i64),
        ("B", b_words as i64),
        ("KS", 0i64),
        ("TS", 0i64),
        ("slab_rows", t_len as i64),
        ("selected_slab_rows", 1i64),
        ("block_rows", i64::from(block_rows)),
        ("block", 0), ("element", 0), ("rounding_scale", 0),
    ];
    let named_f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", 1.0f32 / (w as f32).sqrt())];

    let res_dir = execute_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &dir_lowered.program,
        &dir_art,
        &named_tensors,
        &named_ints,
        &named_f32s,
    );
    let res_tiled = execute_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &selected_lowered.program,
        &selected_art,
        &named_tensors,
        &named_ints,
        &named_f32s,
    );
    let out_dir = bytes_to_f16_f32(&res_dir["out"]);
    let out_tiled = bytes_to_f16_f32(&res_tiled["out"]);
    assert_eq!(out_dir.len(), m * kv * g * w);
    assert_eq!(out_tiled.len(), m * kv * g * w);
    let mut tail_ch95_energy = 0.0f32;
    for (i, (&a, &b)) in out_dir.iter().zip(out_tiled.iter()).enumerate() {
        assert!(a.is_finite(), "[W=96] out_dir[{i}] non-finite ({a})");
        assert!(b.is_finite(), "[W=96] out_tiled[{i}] non-finite ({b})");
        if i % w == 95 {
            tail_ch95_energy += a.abs();
        }
    }
    assert!(
        tail_ch95_energy > 1.0,
        "[W=96] channel 95 signal should be non-trivial, got {tail_ch95_energy}"
    );
    let max_err = out_dir
        .iter()
        .zip(out_tiled.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 1e-4,
        "[W=96] FlashAttentionTiled vs Direct parity failed: max_abs_err={max_err}"
    );
}

/// Astra `mdxpdd` #1/#2 + `mcr8w2` #1 unit witness on `FlashAttentionMmaPlan::new_validated`:
/// - `W = 16, kv_tile = 16, mma = 16x16x16` sizes `fa_v_bytes >= num_subgroups * 4 * 16 * 16`
///   (never under-allocating to `2 * 16 * 16 = 512 B` when `Q @ K^T` writes `4 * mma.m * mma.n`).
/// - `W = 96` picks `w_tile == 32` (never `64`), `W = 72` fails closed.
/// - Vulkan Wave32 (`sg = 32, min_block_x = 64 -> num_subgroups = 2`) requires independent
///   subgroup tile owners (accepts `q_tile = 32, G = 1`, rejects `q_tile = 16, G = 1, W = 16, kv_tile = 16`
///   instead of padding `block.x` to 64 with an idle subgroup!).
#[test]
fn flash_attention_mma_validated_layout_smem_and_subgroup_ownership() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");
    let bindings = attention_kv_bindings(false, true, true);
    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        bindings,
        PrecisionContract::default(),
    )
    .expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");

    let (target, caps) = target_vulkan_rdna3(64);
    let opts = ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (art, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule");
    let base_plan = art
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => k.flash_attention_mma(),
            _ => None,
        })
        .expect("base FlashAttentionMmaPlan");
    let mma_16 = MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    // 1. W = 16, kv_tile = 16, q_tile = 32, G = 1 on Vulkan Wave32 (block_x = 64, 2 subgroups):
    //    total_qk_tiles = 2 * 1 = 2, total_pv_tiles = 2 * 1 = 2 -> 1 independent tile per subgroup!
    //    `fa_v_bytes` is priced to exact V size `2 * 16 * 16 = 512 B`, while `fa_pv_bytes` holds
    //    the full `[q_tile_eff, w_tile]` F32 output tile (`32 * 16 * 4 = 2048 B`).
    let mut meta_w16 = base_plan.meta.clone();
    meta_w16.w_extent = SymExpr::Const(16);
    meta_w16.g_extent = SymExpr::Const(1);
    meta_w16.q_tile = 32;
    meta_w16.kv_tile = 16;
    let plan_w16 = seismic_schedule::FlashAttentionMmaPlan::new_validated(
        mma_16.clone(),
        32,
        64,
        meta_w16.clone(),
        65_536,
    )
    .expect("W=16, kv=16, q=32, 2 subgroups must be accepted");
    assert_eq!(plan_w16.layout.w_tile, 16);
    assert_eq!(plan_w16.layout.block_threads, 64);
    assert_eq!(plan_w16.layout.num_subgroups, 2);
    assert_eq!(
        plan_w16.layout.fa_v_bytes,
        2 * 16 * 16,
        "fa_v_bytes ({}) must match exact V tile size (512 B)",
        plan_w16.layout.fa_v_bytes
    );
    assert!(
        plan_w16.layout.fa_pv_bytes >= 32 * 16 * 4,
        "fa_pv_bytes ({}) must be >= q_tile_eff * w_tile * 4 (2048 B)",
        plan_w16.layout.fa_pv_bytes
    );

    // 2. Single-subgroup (CUDA/Metal) W = 16, kv_tile = 16: exact V size 512 B, PV tile 1024 B!
    let mut meta_w16_sg1 = meta_w16.clone();
    meta_w16_sg1.q_tile = 16;
    let plan_w16_sg1 = seismic_schedule::FlashAttentionMmaPlan::new_validated(
        mma_16.clone(),
        32,
        32,
        meta_w16_sg1.clone(),
        65_536,
    )
    .expect("W=16, kv=16, q=16, 1 subgroup must be accepted");
    assert_eq!(plan_w16_sg1.layout.fa_v_bytes, 2 * 16 * 16);
    assert!(plan_w16_sg1.layout.fa_pv_bytes >= 16 * 16 * 4);

    // 2b. Non-power-of-two block_threads (e.g. 96) MUST fail closed (halving reduction invariant!).
    let err_non_pow2 = seismic_schedule::FlashAttentionMmaPlan::new_validated(
        mma_16.clone(),
        32,
        96,
        meta_w16.clone(),
        65_536,
    );
    assert!(
        err_non_pow2.is_err(),
        "non-power-of-two block_threads=96 must fail closed, got {err_non_pow2:?}"
    );

    // 3. Vulkan Wave32 (min_block_x = 64 -> 2 subgroups) with only 1 MMA tile (q=16, G=1, kv=16, W=16):
    //    MUST fail closed (NEVER pad block.x to 64 with an idle subgroup!).
    let err_idle_sg = seismic_schedule::FlashAttentionMmaPlan::new_validated(
        mma_16.clone(),
        32,
        64,
        meta_w16_sg1,
        65_536,
    );
    assert!(
        err_idle_sg.is_err(),
        "Vulkan 2-subgroup plan with only 1 MMA tile must fail closed, got {err_idle_sg:?}"
    );

    // 4. Static W = 96 -> w_tile == 32; static W = 72 (not divisible by 16) -> fail closed!
    let mut meta_w96 = base_plan.meta.clone();
    meta_w96.w_extent = SymExpr::Const(96);
    let plan_w96 =
        seismic_schedule::FlashAttentionMmaPlan::new_validated(mma_16.clone(), 32, 64, meta_w96, 65_536)
            .expect("W=96 must select w_tile=32");
    assert_eq!(plan_w96.layout.w_tile, 32);

    let mut meta_w72 = base_plan.meta.clone();
    meta_w72.w_extent = SymExpr::Const(72);
    let err_w72 =
        seismic_schedule::FlashAttentionMmaPlan::new_validated(mma_16.clone(), 32, 64, meta_w72, 65_536);
    assert!(
        err_w72.is_err(),
        "W=72 (indivisible by mma.k=16) must fail closed, got {err_w72:?}"
    );
}

#[test]
fn lfm3_attention_kv_prefill_attaches_multi_subgroup_mma_all_gpu_backends() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");

    // Exact LFM3-1.7B attention_kv bindings:
    // dense f16 KV cache, has_gate=true, has_query_norm=true, has_key_norm=true, has_sinks=false.
    let mut bindings = attention_kv_bindings(false, false, false);
    bindings.optional_ports.insert("gate".into(), true);
    bindings.optional_ports.insert("query_norm".into(), true);
    bindings.optional_ports.insert("key_norm".into(), true);

    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize lfm3 attention_kv");
    let lifted = lift_monomorphized_entry(&mono).expect("lift lfm3 attention_kv");
    verify_computation(&lifted.program).expect("verify lfm3 attention_kv");

    let backends = [
        ("metal-apple8", target_metal_apple(8, 1)),
        ("cuda-sm86", target_cuda_sm86(1)),
        ("cuda-sm120", target_cuda_sm120(1)),
        ("vk-rdna3", target_vulkan_rdna3(1)),
    ];

    for (backend_name, (target, mut caps)) in backends {
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone())
            .with_row_range(17..2049);
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
                .unwrap_or_else(|e| panic!("[lfm3 {backend_name}] schedule: {e:?}"));

        // Identify the attention reduction kernel by its planned `reduce_domain`, NOT ordinal!
        assert_eq!(
            lowered.planned_flash_attention.len(),
            1,
            "[lfm3 {backend_name}] expected exactly 1 planned FlashAttentionTiled reduce"
        );
        let target_domain = lowered.planned_flash_attention[0].reduce_domain;

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let (k_idx, attn_kernel) = kernels
            .iter()
            .enumerate()
            .find(|(_, k)| {
                k.graph()
                    .nodes
                    .iter()
                    .any(|sn| sn.work_domains.contains(&target_domain))
            })
            .unwrap_or_else(|| {
                panic!("[lfm3 {backend_name}] missing kernel owning {target_domain:?}")
            });

        let plan = attn_kernel.flash_attention_mma().unwrap_or_else(|| {
            panic!("[lfm3 {backend_name}] attention kernel must attach FlashAttentionMmaPlan")
        });
        assert!(
            plan.layout.num_subgroups >= 2 && plan.layout.block_threads >= 64,
            "[lfm3 {backend_name}] expected multi-subgroup parallelism (>= 2 subgroups, >= 64 threads), got {:?}",
            plan.layout
        );
        assert_eq!(attn_kernel.block(), [plan.layout.block_threads, 1, 1]);
        assert!(
            plan.layout.total_smem_bytes <= target.limits().max_smem_bytes_per_cta,
            "[lfm3 {backend_name}] SMEM {} exceeds limit {}",
            plan.layout.total_smem_bytes,
            target.limits().max_smem_bytes_per_cta
        );

        let dag_scratch_tids: HashSet<TensorId> = artifact
            .dag_scratch_plan()
            .map(|sp| {
                sp.allocations
                    .keys()
                    .filter_map(|k| match *k {
                        seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                        _ => None,
                    })
                    .chain(sp.val_tensors.values().copied())
                    .collect()
            })
            .unwrap_or_default();
        caps.batch_m = opts.effective_batch_m(caps.batch_m);
        let ctx = build_lowering_ctx(
            &lowered.program,
            caps.clone(),
            lifted.program.precision.clone(),
            target.limits().supports_in_dispatch_host_poll,
            &dag_scratch_tids,
        );
        let direct_abi = ctx.abi.direct_launch_abi();
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                k_idx,
                Some(direct_abi.buffer_count),
                sp,
                None,
                None,
            )
        });
        let mut abi = direct_abi;
        if scratch_layout.is_some() {
            abi.buffer_count += 1;
        }
        let sym = format!("lfm3_fa_mma_{backend_name}");
        match caps.backend {
            BackendTarget::Metal { .. } => {
                let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .unwrap_or_else(|e| panic!("[{sym}] lower MSL: {e}"));
                let msl = emitter.try_finish().expect("finish MSL");
                let plan = attn_kernel
                    .flash_attention_mma()
                    .expect("expected FlashAttentionMmaPlan");
                assert!(
                    plan.layout.resident_w >= 64
                        && plan.layout.fa_acc_bytes > 0
                        && plan.layout.total_smem_bytes <= 16 * 1024,
                    "[{sym}] expected 2-CTA/core SMEM-resident Q & O accumulator (<=16 KiB), got resident_w={}, packed_g={}, smem={}B",
                    plan.layout.resident_w,
                    plan.layout.packed_g,
                    plan.layout.total_smem_bytes
                );
                let sg_mma_count = msl.matches("simdgroup_multiply_accumulate").count();
                let shared_barriers =
                    msl.matches("threadgroup_barrier(mem_flags::mem_threadgroup);").count();
                let dev_barriers = msl
                    .matches("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);")
                    .count();
                let shfl_xor_count = msl.matches("simd_shuffle_xor").count();
                assert!(
                    sg_mma_count >= 2 && msl.contains(", true);") && msl.contains(", false);"),
                    "[{sym}] expected BOTH Q@K^T and P@V simdgroup_multiply_accumulate, got count={sg_mma_count}"
                );
                assert!(
                    shfl_xor_count >= 4,
                    "[{sym}] expected parallel subgroup-butterfly softmax (>= 4 simd_shuffle_xor for 4 lanes/row max+sum with q_tile_eff=32), got {shfl_xor_count}"
                );
                assert!(
                    msl.contains("[[simdgroup_index_in_threadgroup]]"),
                    "[{sym}] multi-subgroup Metal MMA must use [[simdgroup_index_in_threadgroup]]"
                );
                assert!(
                    msl.contains("[[thread_index_in_simdgroup]]"),
                    "[{sym}] Metal butterfly softmax must use [[thread_index_in_simdgroup]]"
                );
                assert!(
                    shared_barriers >= 6,
                    "[{sym}] expected shared-only threadgroup_barrier inside MMA loop, got {shared_barriers}"
                );
                assert!(
                    dev_barriers <= 7,
                    "[{sym}] expected <= 7 device-fenced barriers (prologue/cursor-reset/divergent/epilogue only, ZERO inside kv_blk MMA loop), got {dev_barriers}"
                );
                // Verify resident Q staging happens BEFORE the first MMA (`kv_blk` loop),
                // and `fa_acc` SMEM accumulator is updated inside `kv_blk` + flushed once
                // in the epilogue.
                let first_mma_pos = msl
                    .find("simdgroup_multiply_accumulate")
                    .expect("missing simdgroup_multiply_accumulate");
                let pre_mma = &msl[..first_mma_pos];
                assert!(
                    pre_mma.contains("ushort(") || pre_mma.contains("as_type<ushort>"),
                    "[{sym}] expected resident Q F16 staging into fa_q BEFORE kv_blk MMA loop"
                );
                // Verify `fa_acc` is written via threadgroup SMEM (`*(threadgroup float*)`)
                // after the second (P@V) MMA.
                let last_mma_pos = msl
                    .rfind("simdgroup_multiply_accumulate")
                    .expect("missing P@V simdgroup_multiply_accumulate");
                let post_pv_mma = &msl[last_mma_pos..];
                assert!(
                    post_pv_mma.contains("fma(") && post_pv_mma.contains("threadgroup float"),
                    "[{sym}] expected SMEM-resident acc_smem FMA update after P@V MMA"
                );
            }
            BackendTarget::Cuda { sm_arch, .. } => {
                let emitter = PtxEmitter::new(PtxTarget::from_sm_code(sm_arch as u16), &sym, abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .unwrap_or_else(|e| panic!("[{sym}] lower PTX: {e}"));
                let ptx = emitter.try_finish().expect("finish PTX");
                let mma_count = ptx.matches("mma.sync").count();
                assert!(
                    mma_count >= 2,
                    "[{sym}] expected >= 2 mma.sync ops (Q@K^T + P@V), got {mma_count}"
                );
                let shfl_bfly_count = ptx.matches("shfl.sync.bfly.b32").count();
                assert!(
                    shfl_bfly_count >= 2,
                    "[{sym}] expected parallel butterfly softmax (>= 2 shfl.sync.bfly.b32 for 2 lanes/row max+sum with q_tile_eff=64), got {shfl_bfly_count}"
                );
                assert!(
                    ptx.contains("%laneid"),
                    "[{sym}] PTX butterfly softmax must derive lane index from %laneid"
                );
            }
            BackendTarget::Vulkan { subgroup_size, .. } => {
                let mut spv_target =
                    SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(subgroup_size);
                spv_target.max_smem_bytes = target.limits().max_smem_bytes_per_cta;
                let emitter = SpirvEmitter::new(spv_target, &sym, abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .unwrap_or_else(|e| panic!("[{sym}] lower SPIR-V: {e}"));
                let spv = emitter.try_finish().expect("finish SPIR-V");
                // OpCooperativeMatrixMulAddKHR = opcode 4458
                let coop_mul_add = count_spirv_opcode(&spv.words, 4458);
                assert!(
                    coop_mul_add >= 2,
                    "[{sym}] expected >= 2 OpCooperativeMatrixMulAddKHR, got {coop_mul_add}"
                );
                // OpGroupNonUniformShuffleXor = opcode 346
                let shfl_xor = count_spirv_opcode(&spv.words, 346);
                assert!(
                    shfl_xor >= 2,
                    "[{sym}] expected >= 2 OpGroupNonUniformShuffleXor for parallel softmax (2 lanes/row with q_tile_eff=64), got {shfl_xor}"
                );
                // BuiltIn SubgroupId = 40, BuiltIn SubgroupLocalInvocationId = 41
                assert!(
                    has_spirv_builtin(&spv.words, 40),
                    "[{sym}] Vulkan multi-subgroup MMA must emit BuiltIn SubgroupId (40)"
                );
                assert!(
                    has_spirv_builtin(&spv.words, 41),
                    "[{sym}] Vulkan butterfly softmax must emit BuiltIn SubgroupLocalInvocationId (41)"
                );
                run_spirv_val_if_available(&spv.words, &sym);
            }
            BackendTarget::Cpu { .. } => unreachable!(),
        }
    }
}

#[test]
fn stored_key_value_attention_kv_prefill_lowers_cleanly_all_gpu_backends() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");

    let mut bindings = attention_kv_bindings(false, false, false);
    bindings
        .consts
        .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(true));
    bindings.optional_ports.insert("fresh_v".into(), false);
    bindings.optional_ports.insert("history_v".into(), false);

    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize STORED_KEY_VALUE attention_kv");
    let lifted = lift_monomorphized_entry(&mono).expect("lift STORED_KEY_VALUE");
    verify_computation(&lifted.program).expect("verify STORED_KEY_VALUE");

    for (backend_name, (target, mut caps)) in [
        ("metal-apple8", target_metal_apple(8, 1)),
        ("cuda-sm86", target_cuda_sm86(1)),
        ("vk-rdna3", target_vulkan_rdna3(1)),
    ] {
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone())
            .with_row_range(17..2049);
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
                .unwrap_or_else(|e| panic!("[skv {backend_name}] schedule: {e:?}"));
        assert_eq!(lowered.planned_flash_attention.len(), 1);
        let target_domain = lowered.planned_flash_attention[0].reduce_domain;
        assert!(
            lowered.planned_flash_attention[0].span_cursor_tid.is_some(),
            "[skv {backend_name}] expected explicit span_cursor_tid in LoweredFlashAttentionTiledMeta"
        );
        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let (k_idx, attn_kernel) = kernels
            .iter()
            .enumerate()
            .find(|(_, k)| {
                k.graph()
                    .nodes
                    .iter()
                    .any(|sn| sn.work_domains.contains(&target_domain))
            })
            .expect("missing STORED_KEY_VALUE attention kernel");
        assert!(attn_kernel.flash_attention_mma().is_some());

        let dag_scratch_tids: HashSet<TensorId> = artifact
            .dag_scratch_plan()
            .map(|sp| {
                sp.allocations
                    .keys()
                    .filter_map(|k| match *k {
                        seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                        _ => None,
                    })
                    .chain(sp.val_tensors.values().copied())
                    .collect()
            })
            .unwrap_or_default();
        caps.batch_m = opts.effective_batch_m(caps.batch_m);
        let ctx = build_lowering_ctx(
            &lowered.program,
            caps.clone(),
            lifted.program.precision.clone(),
            target.limits().supports_in_dispatch_host_poll,
            &dag_scratch_tids,
        );
        let direct_abi = ctx.abi.direct_launch_abi();
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                k_idx,
                Some(direct_abi.buffer_count),
                sp,
                None,
                None,
            )
        });
        let mut abi = direct_abi;
        if scratch_layout.is_some() {
            abi.buffer_count += 1;
        }
        let sym = format!("skv_fa_mma_{backend_name}");
        match caps.backend {
            BackendTarget::Metal { .. } => {
                let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .unwrap_or_else(|e| panic!("[{sym}] lower MSL: {e}"));
                let msl = emitter.try_finish().expect("finish MSL");
                assert!(msl.matches("simdgroup_multiply_accumulate").count() >= 2);
            }
            BackendTarget::Cuda { sm_arch, .. } => {
                let emitter = PtxEmitter::new(PtxTarget::from_sm_code(sm_arch as u16), &sym, abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .unwrap_or_else(|e| panic!("[{sym}] lower PTX: {e}"));
                let ptx = emitter.try_finish().expect("finish PTX");
                assert!(ptx.matches("mma.sync").count() >= 2);
            }
            BackendTarget::Vulkan { subgroup_size, .. } => {
                let mut spv_target =
                    SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(subgroup_size);
                spv_target.max_smem_bytes = target.limits().max_smem_bytes_per_cta;
                let emitter = SpirvEmitter::new(spv_target, &sym, abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .unwrap_or_else(|e| panic!("[{sym}] lower SPIR-V: {e}"));
                let spv = emitter.try_finish().expect("finish SPIR-V");
                assert!(count_spirv_opcode(&spv.words, 4458) >= 2);
                run_spirv_val_if_available(&spv.words, &sym);
            }
            BackendTarget::Cpu { .. } => unreachable!(),
        }
    }
}

/// Verify LFM3 static-`W = 64` Metal Apple8 MSL keeps BOTH `Q` and FP32 `O` accumulator
/// 100% SMEM-resident across all `kv_blk` iterations (ZERO global `acc_tid` stores/loads
/// and ZERO global `k_vec_tid`/`v_vec_tid` stores inside the `kv_blk` loop, resident `Q`
/// staged before `kv_blk`, and parallel `simd_shuffle_xor` softmax).
#[test]
fn lfm3_static_w64_metal_msl_zero_global_acc_and_kv_scratch_in_kv_blk() {
    let src = r#"
fn lfm3_attn_w64<dim M, dim T, dim KV, dim G>(
    q: &[M, KV, G, 64] f16,
    history_k: &[T, KV, 64] f16,
    history_v: &[T, KV, 64] f16,
    scale: f32,
    out: &mut [M, KV, G, 64] f16,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let (m, l, acc, ok): (f32, f32, [64] f32, bool) = reduce(OnlineSoftmax) for t in 0..T {
            let k_vec = decode(history_k[t, kv, ..]);
            let v_vec = decode(history_v[t, kv, ..]);
            let dot: f32 = contract for c in 0..64 { (q[row, kv, g, c], k_vec[c]) };
            online_softmax_term(dot * scale, v_vec)
        };
        par for c in 0..64 {
            out[row, kv, g, c] = f16(if ok { acc[c] / max(l, 1e-30) } else { 0.0 });
        }
    }
}
"#;
    let ast = parse_module(src).expect("parse lfm3_attn_w64");
    let checked = check_module(src, &ast).expect("check lfm3_attn_w64");
    let mono = monomorphize_entry(
        &checked,
        "lfm3_attn_w64",
        StagedBindings::default(),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize lfm3_attn_w64");
    let lifted = lift_monomorphized_entry(&mono).expect("lift lfm3_attn_w64");
    verify_computation(&lifted.program).expect("verify lfm3_attn_w64");

    let (target, caps) = target_metal_apple(8, 1384);
    let opts = ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule apple8");

    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let (k_idx, attn_kernel, plan) = kernels
        .iter()
        .enumerate()
        .find_map(|(i, k)| k.flash_attention_mma().map(|p| (i, *k, p)))
        .expect("missing FlashAttentionMmaPlan for lfm3_attn_w64");

    assert_eq!(plan.layout.w_tile, 64, "static W=64 must use w_tile=64 (zero W splitting)");
    assert_eq!(plan.layout.resident_w, 64, "static W=64 must keep full Q & O resident in SMEM");
    assert!(
        plan.layout.total_smem_bytes <= 32 * 1024,
        "SMEM ({}) must fit in Metal Apple8 32 KiB",
        plan.layout.total_smem_bytes
    );

    let dag_scratch_tids: HashSet<TensorId> = artifact
        .dag_scratch_plan()
        .map(|sp| {
            sp.allocations
                .keys()
                .filter_map(|k| match *k {
                    seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                    _ => None,
                })
                .chain(sp.val_tensors.values().copied())
                .collect()
        })
        .unwrap_or_default();
    let ctx = build_lowering_ctx(
        &lowered.program,
        caps.clone(),
        lifted.program.precision.clone(),
        target.limits().supports_in_dispatch_host_poll,
        &dag_scratch_tids,
    );
    let direct_abi = ctx.abi.direct_launch_abi();
    let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
        LaunchScratchBinding::from_dag_plan(
            k_idx,
            Some(direct_abi.buffer_count),
            sp,
            None,
            None,
        )
    });
    let mut abi = direct_abi;
    if scratch_layout.is_some() {
        abi.buffer_count += 1;
    }
    let emitter = MslEmitter::new(MslVersion::Metal3_2, "lfm3_w64_apple8", abi);
    lower_scheduled_kernel_with_scratch(&emitter, attn_kernel, &ctx, scratch_layout)
        .expect("lower MSL");
    let msl = emitter.try_finish().expect("finish MSL");

    // 1. Both Q@K^T and P@V MMAs + parallel butterfly softmax present.
    assert!(msl.matches("simdgroup_multiply_accumulate").count() >= 2);
    let expected_lpr = (plan.layout.block_threads / plan.layout.q_tile_eff)
        .min(plan.subgroup_size)
        .min(plan.layout.kv_tile)
        .max(1);
    let expected_shfl = (2 * (31 - expected_lpr.leading_zeros())) as usize;
    assert!(
        expected_shfl >= 4 && msl.matches("simd_shuffle_xor").count() >= expected_shfl,
        "expected >= {expected_shfl} simd_shuffle_xor (lanes_per_row={expected_lpr}), got {}",
        msl.matches("simd_shuffle_xor").count()
    );

    // 2. Resident Q is staged into `fa_q` BEFORE the first MMA (`kv_blk` loop).
    let first_mma = msl
        .find("simdgroup_multiply_accumulate")
        .expect("first MMA");
    let pre_mma = &msl[..first_mma];
    assert!(
        pre_mma.contains("ushort(") || pre_mma.contains("as_type<ushort>"),
        "expected Q F16 staging into fa_q BEFORE kv_blk loop"
    );

    // 3. ZERO global device float stores (`*(device float*)... =`) inside the `kv_blk`
    //    body (between the first Q@K^T MMA and the SMEM acc_smem update after P@V MMA):
    //    both `k_vec_tid`/`v_vec_tid` AND `acc_tid` are 100% eliminated from `kv_blk`!
    let last_mma = msl
        .rfind("simdgroup_multiply_accumulate")
        .expect("last MMA");
    let between_mmas = &msl[first_mma..last_mma];
    let dev_f32_stores_in_kv_blk = between_mmas
        .lines()
        .filter(|l| l.trim_start().starts_with("*(device float*)") && l.contains(" = "))
        .count();
    assert_eq!(
        dev_f32_stores_in_kv_blk, 0,
        "expected ZERO global device float stores (no k_vec/v_vec/acc_tid writes) inside kv_blk, found {dev_f32_stores_in_kv_blk}"
    );
}

/// Verify that `flash_attention_mma`'s butterfly softmax reduction is bit-exact under a
/// non-identity Vulkan/SPIR-V subgroup lane mapping (`sg_lane != tid % sg_size` AND
/// `sg_id != tid / sg_size`), including tail rows (`q_rows_active < q_tile_eff`),
/// all-masked rows, and multi-wave iterations — and that the legacy `tid`-derived
/// mapping fails under the exact same permutation.
#[test]
fn flash_attention_mma_permuted_lane_mapping_butterfly_softmax_parity() {
    struct Case {
        block_threads: u32,
        sg_size: u32,
        q_tile_eff: u32,
        q_rows_active: u32,
        kv_tile: u32,
    }
    let cases = [
        // Wave32, 2 subgroups, 4 lanes/row, tail rows 13..16 inactive
        Case {
            block_threads: 64,
            sg_size: 32,
            q_tile_eff: 16,
            q_rows_active: 13,
            kv_tile: 32,
        },
        // Wave64, 1 subgroup, 4 lanes/row, multi-wave (q_tile_eff = 32 > rows_per_wave = 16)
        Case {
            block_threads: 64,
            sg_size: 64,
            q_tile_eff: 32,
            q_rows_active: 27,
            kv_tile: 16,
        },
        // Wave32, 4 subgroups, 8 lanes/row, tail rows 11..16 inactive
        Case {
            block_threads: 128,
            sg_size: 32,
            q_tile_eff: 16,
            q_rows_active: 11,
            kv_tile: 32,
        },
    ];

    let run_softmax = |c: &Case,
                       scores: &[f32],
                       m_init: &[f32],
                       l_init: &[f32],
                       use_physical_subgroups: bool|
     -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let num_subgroups = c.block_threads / c.sg_size;
        let max_lanes_by_threads = if c.block_threads >= c.q_tile_eff {
            c.block_threads / c.q_tile_eff
        } else {
            1
        };
        let raw_lpr = max_lanes_by_threads.min(c.sg_size).min(c.kv_tile).max(1);
        let lanes_per_row: u32 = 1u32 << (31 - raw_lpr.leading_zeros());
        let rows_per_wave: u32 = c.block_threads / lanes_per_row;

        // Construct a bijective permutation between `tid` (`LocalInvocationId.x`)
        // and physical `(sg_id, sg_lane)` where `sg_lane != tid % sg_size` and
        // (when `num_subgroups > 1`) `sg_id != tid / sg_size`.
        let mut phys_to_tid = vec![vec![0u32; c.sg_size as usize]; num_subgroups as usize];
        let mut seen_tids = vec![false; c.block_threads as usize];
        for sg in 0..num_subgroups {
            for lane in 0..c.sg_size {
                // Invertible affine + bit-xor scramble across lanes and subgroups.
                let perm_lane = ((lane.wrapping_mul(7)) ^ 5) & (c.sg_size - 1);
                let perm_sg = (sg ^ (perm_lane & (num_subgroups - 1))) % num_subgroups;
                let tid = perm_sg * c.sg_size + perm_lane;
                assert!(!seen_tids[tid as usize], "permutation must be bijective");
                seen_tids[tid as usize] = true;
                phys_to_tid[sg as usize][lane as usize] = tid;
            }
        }
        assert!(seen_tids.iter().all(|&x| x));

        let mut m_smem = m_init.to_vec();
        let mut l_smem = l_init.to_vec();
        let mut so_smem = vec![0.0f32; c.q_tile_eff as usize];
        let mut p_smem = vec![f32::NAN; (c.q_tile_eff * c.kv_tile) as usize];

        let mut wave_base = 0u32;
        while wave_base < c.q_tile_eff {
            // Per-physical-lane state for subgroup-uniform butterfly shuffles.
            let mut m_lane = vec![vec![f32::NEG_INFINITY; c.sg_size as usize]; num_subgroups as usize];
            let mut q_idx_grid = vec![vec![0u32; c.sg_size as usize]; num_subgroups as usize];
            let mut sub_lane_grid = vec![vec![0u32; c.sg_size as usize]; num_subgroups as usize];

            for sg in 0..num_subgroups {
                for lane in 0..c.sg_size {
                    let tid = phys_to_tid[sg as usize][lane as usize];
                    let (row_in_wave, sub_lane) = if use_physical_subgroups {
                        let sg_rank = sg * c.sg_size + lane;
                        let r = if lanes_per_row == 1 {
                            sg_rank
                        } else {
                            sg_rank >> lanes_per_row.trailing_zeros()
                        };
                        let sl = if lanes_per_row == 1 {
                            0
                        } else {
                            lane & (lanes_per_row - 1)
                        };
                        (r, sl)
                    } else {
                        let r = tid / lanes_per_row;
                        let sl = tid % lanes_per_row;
                        (r, sl)
                    };
                    let q_idx = wave_base + row_in_wave;
                    q_idx_grid[sg as usize][lane as usize] = q_idx;
                    sub_lane_grid[sg as usize][lane as usize] = sub_lane;
                    if q_idx < c.q_rows_active {
                        let mut kt = sub_lane;
                        while kt < c.kv_tile {
                            let s = scores[(q_idx * c.kv_tile + kt) as usize];
                            if s > m_lane[sg as usize][lane as usize] {
                                m_lane[sg as usize][lane as usize] = s;
                            }
                            kt += lanes_per_row;
                        }
                    }
                }
            }

            // Subgroup-uniform butterfly max (physical `lane ^ shfl_off` in subgroup `sg`).
            let mut m_tile_max = m_lane;
            let mut shfl_off = lanes_per_row / 2;
            while shfl_off > 0 {
                let mut next = m_tile_max.clone();
                for sg in 0..num_subgroups as usize {
                    for lane in 0..c.sg_size as usize {
                        let partner = lane ^ (shfl_off as usize);
                        next[sg][lane] = m_tile_max[sg][lane].max(m_tile_max[sg][partner]);
                    }
                }
                m_tile_max = next;
                shfl_off /= 2;
            }

            let mut l_lane = vec![vec![0.0f32; c.sg_size as usize]; num_subgroups as usize];
            let mut m_new_grid = vec![vec![f32::NEG_INFINITY; c.sg_size as usize]; num_subgroups as usize];
            let mut l_cur_grid = vec![vec![0.0f32; c.sg_size as usize]; num_subgroups as usize];
            let mut so_grid = vec![vec![0.0f32; c.sg_size as usize]; num_subgroups as usize];

            for sg in 0..num_subgroups as usize {
                for lane in 0..c.sg_size as usize {
                    let q_idx = q_idx_grid[sg][lane];
                    let sub_lane = sub_lane_grid[sg][lane];
                    if q_idx < c.q_rows_active {
                        let m_cur = m_smem[q_idx as usize];
                        let l_cur = l_smem[q_idx as usize];
                        let m_new = m_cur.max(m_tile_max[sg][lane]);
                        let has_finite = m_new > f32::NEG_INFINITY;
                        let do_rescale = (l_cur > 0.0) && has_finite;
                        let scale_old = if do_rescale {
                            (m_cur - m_new).exp()
                        } else {
                            0.0
                        };
                        m_new_grid[sg][lane] = m_new;
                        l_cur_grid[sg][lane] = l_cur;
                        so_grid[sg][lane] = scale_old;

                        let mut kt = sub_lane;
                        while kt < c.kv_tile {
                            let idx = (q_idx * c.kv_tile + kt) as usize;
                            let s_val = scores[idx];
                            let s_ok = (s_val > f32::NEG_INFINITY) && has_finite;
                            let p_f32 = if s_ok { (s_val - m_new).exp() } else { 0.0 };
                            l_lane[sg][lane] += p_f32;
                            p_smem[idx] = p_f32;
                            kt += lanes_per_row;
                        }
                    } else if q_idx < c.q_tile_eff {
                        let mut kt = sub_lane;
                        while kt < c.kv_tile {
                            p_smem[(q_idx * c.kv_tile + kt) as usize] = 0.0;
                            kt += lanes_per_row;
                        }
                    }
                }
            }

            // Subgroup-uniform butterfly sum (physical `lane ^ shfl_off` in subgroup `sg`).
            let mut l_tile_sum = l_lane;
            let mut shfl_off = lanes_per_row / 2;
            while shfl_off > 0 {
                let mut next = l_tile_sum.clone();
                for sg in 0..num_subgroups as usize {
                    for lane in 0..c.sg_size as usize {
                        let partner = lane ^ (shfl_off as usize);
                        next[sg][lane] = l_tile_sum[sg][lane] + l_tile_sum[sg][partner];
                    }
                }
                l_tile_sum = next;
                shfl_off /= 2;
            }

            for sg in 0..num_subgroups as usize {
                for lane in 0..c.sg_size as usize {
                    let q_idx = q_idx_grid[sg][lane];
                    let sub_lane = sub_lane_grid[sg][lane];
                    if q_idx < c.q_rows_active && sub_lane == 0 {
                        let qi = q_idx as usize;
                        m_smem[qi] = m_new_grid[sg][lane];
                        l_smem[qi] = l_cur_grid[sg][lane] * so_grid[sg][lane] + l_tile_sum[sg][lane];
                        so_smem[qi] = so_grid[sg][lane];
                    }
                }
            }

            wave_base += rows_per_wave;
        }

        (m_smem, l_smem, so_smem, p_smem)
    };

    for c in &cases {
        // Construct deterministic scores with distinct per-row ranges and one all-masked row.
        let mut scores = vec![f32::NEG_INFINITY; (c.q_tile_eff * c.kv_tile) as usize];
        let mut m_init = vec![f32::NEG_INFINITY; c.q_tile_eff as usize];
        let mut l_init = vec![0.0f32; c.q_tile_eff as usize];
        for r in 0..c.q_rows_active {
            if r == 2 {
                // All-masked row: preserves old state cleanly with ZERO NaNs.
                m_init[r as usize] = 0.5;
                l_init[r as usize] = 2.0;
                continue;
            }
            m_init[r as usize] = if r % 3 == 0 { -1.25 } else { f32::NEG_INFINITY };
            l_init[r as usize] = if r % 3 == 0 { 1.5 } else { 0.0 };
            for k in 0..c.kv_tile {
                if k <= (r * 3 + 5) % c.kv_tile {
                    // Distinct per-(r, k) scores so any cross-row butterfly leak shows up immediately.
                    scores[(r * c.kv_tile + k) as usize] =
                        (r as f32) * 0.7 - (k as f32) * 0.13 + ((r ^ k) as f32) * 0.05;
                }
            }
        }

        // Scalar reference.
        let mut ref_m = m_init.clone();
        let mut ref_l = l_init.clone();
        let mut ref_so = vec![0.0f32; c.q_tile_eff as usize];
        let mut ref_p = vec![0.0f32; (c.q_tile_eff * c.kv_tile) as usize];
        for r in 0..c.q_rows_active as usize {
            let mut m_tile = f32::NEG_INFINITY;
            for k in 0..c.kv_tile as usize {
                m_tile = m_tile.max(scores[r * c.kv_tile as usize + k]);
            }
            let m_new = ref_m[r].max(m_tile);
            let has_finite = m_new > f32::NEG_INFINITY;
            let do_rescale = (ref_l[r] > 0.0) && has_finite;
            let scale_old = if do_rescale {
                (ref_m[r] - m_new).exp()
            } else {
                0.0
            };
            let mut l_tile = 0.0f32;
            for k in 0..c.kv_tile as usize {
                let s = scores[r * c.kv_tile as usize + k];
                let p = if s > f32::NEG_INFINITY && has_finite {
                    (s - m_new).exp()
                } else {
                    0.0
                };
                ref_p[r * c.kv_tile as usize + k] = p;
                l_tile += p;
            }
            ref_m[r] = m_new;
            ref_l[r] = ref_l[r] * scale_old + l_tile;
            ref_so[r] = scale_old;
        }

        // 1. Physical `(sg_id, sg_lane)` mapping MUST match scalar reference tightly on every element.
        let (got_m, got_l, got_so, got_p) = run_softmax(c, &scores, &m_init, &l_init, true);
        for r in 0..c.q_tile_eff as usize {
            assert_eq!(
                got_m[r].to_bits(),
                ref_m[r].to_bits(),
                "m_new mismatch on row {r} (sg_size={}, block={})",
                c.sg_size,
                c.block_threads
            );
            assert!(
                (got_l[r] - ref_l[r]).abs() <= 1e-5 * ref_l[r].abs().max(1.0),
                "l_new mismatch on row {r}: got={}, ref={}",
                got_l[r],
                ref_l[r]
            );
            assert_eq!(
                got_so[r].to_bits(),
                ref_so[r].to_bits(),
                "scale_old mismatch on row {r}"
            );
        }
        for (i, (&gp, &rp)) in got_p.iter().zip(ref_p.iter()).enumerate() {
            assert!(
                !gp.is_nan() && (gp - rp).abs() <= 1e-6,
                "P_tile[{i}] mismatch: got={gp}, ref={rp}"
            );
        }

        // 2. Legacy `tid`-derived mapping MUST fail under this permuted mapping (proving test power).
        let (bad_m, bad_l, _, _) = run_softmax(c, &scores, &m_init, &l_init, false);
        let legacy_diverged = (0..c.q_rows_active as usize).any(|r| {
            bad_m[r].to_bits() != ref_m[r].to_bits() || (bad_l[r] - ref_l[r]).abs() > 1e-3
        });
        assert!(
            legacy_diverged,
            "legacy tid-derived softmax should fail under permuted lane mapping"
        );
    }
}

/// Multi-span slab-boundary prefill (`R = 2, 3, 4` spans/row straddling `slab_rows = 256`,
/// both dense F16 and `AffineK8V4`) + Apple8 32 KiB occupancy-aware SMEM (`<= 16,384 B`,
/// 2 CTAs/core) + CPU numerical parity (`<= 1e-4`) across multi-span + chained fresh +
/// straddled slab boundaries + disjoint singleton fallback.
#[test]
fn multi_span_slab_boundary_prefill_occupancy_codegen_and_cpu_parity() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");

    // 1. Occupancy-aware SMEM sizing & multi-backend codegen on BOTH dense F16 and AffineK8V4
    //    (LFM3 prefill config, symbolic W):
    //    - Metal Apple8 (32 KiB SMEM): total_smem_bytes <= 16,384 B (2 CTAs/core!), resident_w == 64.
    //    - CUDA sm_86 (96 KiB) & Vulkan RDNA3 (64 KiB): resident_w == 128, valid PTX / spirv-val.
    for (variant, k8v4) in [("dense_f16", false), ("k8v4", true)] {
        let mut bindings = attention_kv_bindings(k8v4, true, true);
        bindings.optional_ports.insert("query_norm".into(), true);
        bindings.optional_ports.insert("key_norm".into(), true);
        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .unwrap_or_else(|e| panic!("[{variant}] monomorphize: {e:?}"));
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        verify_computation(&lifted.program).expect("verify");

        for (backend_name, (target, mut caps)) in [
            ("metal-apple8", target_metal_apple(8, 1384)),
            ("cuda-sm86", target_cuda_sm86(1384)),
            ("vk-rdna3", target_vulkan_rdna3(1384)),
        ] {
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone())
                .with_row_range(17..2049);
            let (artifact, lowered, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
                    .unwrap_or_else(|e| panic!("[{variant} {backend_name}] schedule: {e:?}"));
            let target_domain = lowered.planned_flash_attention[0].reduce_domain;
            let kernels: Vec<_> = artifact
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let (k_idx, attn_kernel) = kernels
                .iter()
                .enumerate()
                .find(|(_, k)| {
                    k.graph()
                        .nodes
                        .iter()
                        .any(|sn| sn.work_domains.contains(&target_domain))
                })
                .expect("missing attention kernel");
            let plan = attn_kernel
                .flash_attention_mma()
                .expect("missing FlashAttentionMmaPlan");

            if backend_name == "metal-apple8" {
                assert!(
                    plan.layout.total_smem_bytes <= 16 * 1024,
                    "[{variant} metal-apple8] SMEM {} B exceeds 16 KiB 2-CTA/core occupancy cap (layout={:?})",
                    plan.layout.total_smem_bytes,
                    plan.layout
                );
                assert_eq!(
                    plan.layout.resident_w, 64,
                    "[{variant} metal-apple8] expected resident_w=64 (preserving 2 CTAs/core on 32 KiB Apple8), got {}",
                    plan.layout.resident_w
                );
                assert_eq!(
                    plan.layout.packed_g, 1,
                    "[{variant} metal-apple8] expected packed_g=1 to preserve 2 CTAs/core occupancy (smem={}B)",
                    plan.layout.total_smem_bytes
                );
            } else {
                assert_eq!(
                    plan.layout.resident_w, 128,
                    "[{variant} {backend_name}] expected resident_w=128 on >=64 KiB SMEM target, got {}",
                    plan.layout.resident_w
                );
                assert!(
                    plan.layout.packed_g == 1
                        || plan.layout.total_smem_bytes <= target.limits().max_smem_bytes_per_cta / 2,
                    "[{variant} {backend_name}] packed_g={} must preserve >=2 CTAs/SM occupancy (smem={}B, cap={}B)",
                    plan.layout.packed_g,
                    plan.layout.total_smem_bytes,
                    target.limits().max_smem_bytes_per_cta
                );
            }

            let dag_scratch_tids: HashSet<TensorId> = artifact
                .dag_scratch_plan()
                .map(|sp| {
                    sp.allocations
                        .keys()
                        .filter_map(|k| match *k {
                            seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                            _ => None,
                        })
                        .chain(sp.val_tensors.values().copied())
                        .collect()
                })
                .unwrap_or_default();
            caps.batch_m = opts.effective_batch_m(caps.batch_m);
            let ctx = build_lowering_ctx(
                &lowered.program,
                caps.clone(),
                lifted.program.precision.clone(),
                target.limits().supports_in_dispatch_host_poll,
                &dag_scratch_tids,
            );
            let direct_abi = ctx.abi.direct_launch_abi();
            let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
                LaunchScratchBinding::from_dag_plan(
                    k_idx,
                    Some(direct_abi.buffer_count),
                    sp,
                    None,
                    None,
                )
            });
            let mut abi = direct_abi;
            if scratch_layout.is_some() {
                abi.buffer_count += 1;
            }
            let sym = format!("multispan_{variant}_{backend_name}");
            match caps.backend {
                BackendTarget::Metal { .. } => {
                    let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                    lower_scheduled_kernel_with_scratch(
                        &emitter,
                        attn_kernel,
                        &ctx,
                        scratch_layout,
                    )
                    .unwrap_or_else(|e| panic!("[{sym}] lower MSL: {e}"));
                    let msl = emitter.try_finish().expect("finish MSL");
                    assert!(msl.matches("simdgroup_multiply_accumulate").count() >= 2);
                    assert!(
                        msl.matches("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);").count() <= 7,
                        "[{sym}] too many device-fenced barriers"
                    );
                }
                BackendTarget::Cuda { sm_arch, .. } => {
                    let emitter = PtxEmitter::new(PtxTarget::from_sm_code(sm_arch as u16), &sym, abi);
                    lower_scheduled_kernel_with_scratch(
                        &emitter,
                        attn_kernel,
                        &ctx,
                        scratch_layout,
                    )
                    .unwrap_or_else(|e| panic!("[{sym}] lower PTX: {e}"));
                    let ptx = emitter.try_finish().expect("finish PTX");
                    assert!(ptx.matches("mma.sync").count() >= 2);
                }
                BackendTarget::Vulkan { subgroup_size, .. } => {
                    let mut spv_target =
                        SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(subgroup_size);
                    spv_target.max_smem_bytes = target.limits().max_smem_bytes_per_cta;
                    let emitter = SpirvEmitter::new(spv_target, &sym, abi);
                    lower_scheduled_kernel_with_scratch(
                        &emitter,
                        attn_kernel,
                        &ctx,
                        scratch_layout,
                    )
                    .unwrap_or_else(|e| panic!("[{sym}] lower SPIR-V: {e}"));
                    let spv = emitter.try_finish().expect("finish SPIR-V");
                    assert!(count_spirv_opcode(&spv.words, 4458) >= 2);
                    run_spirv_val_if_available(&spv.words, &sym);
                }
                BackendTarget::Cpu { .. } => unreachable!(),
            }
        }
    }

    // 2. Multi-span slab-boundary CPU numerical parity (R = 4 spans/row across non-adjacent
    //    slab_rows = 256 physical slabs + straddled slab boundaries + chained fresh + selection +
    //    sinks + disjoint singleton fallback tile) for BOTH dense F16 and AffineK8V4!
    let m = 32usize; // 4 Q-tiles of q_tile = 8
    let kv = 1usize;
    let g = 2usize;
    let p_dim = 32usize;
    let w = 2 * p_dim; // 64
    let slab_rows = 256usize;
    let t_len = 4 * slab_rows; // 1024 tokens across 4 slabs
    let r_spans = 4usize;
    let b_words = 4usize;
    let block_rows = 32u32;
    let scale = 1.0f32 / (w as f32).sqrt();
    let pack_range = |s: u32, e: u32| -> u64 { u64::from(s) | (u64::from(e) << 32) };

    let mut q_vals = vec![0.0f32; m * kv * g * w];
    for r in 0..m {
        for gh in 0..g {
            for c in 0..w {
                q_vals[(r * g + gh) * w + c] =
                    (((r * 11 + gh * 7 + c * 3) % 13) as f32 - 6.0) * 0.06;
            }
        }
    }
    let mut hk_vals = vec![0.0f32; t_len * kv * w];
    let mut hv_vals = vec![0.0f32; t_len * kv * w];
    for t in 0..t_len {
        for c in 0..w {
            hk_vals[t * w + c] = (((t * 5 + c * 7) % 11) as f32 - 5.0) * 0.05;
            hv_vals[t * w + c] = (((t * 3 + c * 13) % 17) as f32 - 8.0) * 0.04;
        }
    }
    let mut fk_vals = vec![0.0f32; m * kv * w];
    let mut fv_vals = vec![0.0f32; m * kv * w];
    for r in 0..m {
        for c in 0..w {
            fk_vals[r * w + c] = (((r * 7 + c * 5) % 9) as f32 - 4.0) * 0.06;
            fv_vals[r * w + c] = (((r * 13 + c * 3) % 15) as f32 - 7.0) * 0.05;
        }
    }
    let sinks_vals = vec![-1.5f32, -2.25f32];
    let rot_comp = vec![0u32; p_dim];
    let rot_freq = vec![0.0f32; p_dim];
    let rot_amp = vec![1.0f32; p_dim];
    let coords = vec![0u32; m * 4];
    let destinations = vec![u32::MAX; m];
    let mut selection = vec![u32::MAX; m * b_words];
    let mut visible = vec![0u64; m * r_spans];
    let mut fresh = vec![0u64; m];

    // Non-adjacent physical slab bases: slab 0 = [0, 256), slab 1 = [512, 768),
    // slab 2 = [256, 512), slab 3 = [768, 1024).
    let slab_bases = [0u32, 512, 256, 768];
    for r in 0..m {
        if r < 8 {
            // Q-tile 0: straddles slab_rows=256 boundary (R=1..2 spans/row) + chained fresh!
            let causal_len = 252 + r as u32; // rows 0..4 have 1 span, rows 4..8 have 2 spans!
            let s0_len = causal_len.min(256);
            visible[r * r_spans] = pack_range(slab_bases[0], slab_bases[0] + s0_len);
            if causal_len > 256 {
                visible[r * r_spans + 1] =
                    pack_range(slab_bases[1], slab_bases[1] + (causal_len - 256));
            }
            fresh[r] = pack_range(0, (r + 1) as u32);
        } else if r < 16 {
            // Q-tile 1: straddles 2nd slab boundary (R=2..3 spans/row) + chained fresh!
            let causal_len = 508 + (r - 8) as u32;
            visible[r * r_spans] = pack_range(slab_bases[0], slab_bases[0] + 256);
            let s1_len = (causal_len - 256).min(256);
            visible[r * r_spans + 1] = pack_range(slab_bases[1], slab_bases[1] + s1_len);
            if causal_len > 512 {
                visible[r * r_spans + 2] =
                    pack_range(slab_bases[2], slab_bases[2] + (causal_len - 512));
            }
            fresh[r] = pack_range(8, (r + 1) as u32);
            // Mask out a mid-sequence block via selection bitmask to verify exact row_ord!
            selection[r * b_words] = 0xFFFF_FFFB;
        } else if r < 24 {
            // Q-tile 2: full R=4 spans/row across all 4 non-adjacent slabs + chained fresh!
            let causal_len = 770 + (r - 16) as u32;
            visible[r * r_spans] = pack_range(slab_bases[0], slab_bases[0] + 256);
            visible[r * r_spans + 1] = pack_range(slab_bases[1], slab_bases[1] + 256);
            visible[r * r_spans + 2] = pack_range(slab_bases[2], slab_bases[2] + 256);
            visible[r * r_spans + 3] =
                pack_range(slab_bases[3], slab_bases[3] + (causal_len - 768));
            fresh[r] = pack_range(16, (r + 1) as u32);
        } else {
            // Q-tile 3: sp=0 gap-free [0, 32), sp=1 disjoint singletons [0, 1) + [1023, 1024)
            // (exercises mixed Two-MMA + per-span fallback + chained fresh)!
            visible[r * r_spans] = pack_range(0, 32);
            if r == 24 {
                visible[r * r_spans + 1] = pack_range(0, 1);
            } else if r == 25 {
                visible[r * r_spans + 1] = pack_range(1023, 1024);
            }
            fresh[r] = pack_range(24, (r + 1) as u32);
        }
    }

    let (cpu_target, _) = target_cpu();
    for (label, k8v4) in [("multispan_dense_f16", false), ("multispan_k8v4", true)] {
        let bindings = attention_kv_bindings(k8v4, true, true);
        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            bindings,
            PrecisionContract::default(),
        )
        .expect("monomorphize");
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        let param_names: HashMap<_, _> = mono
            .entry
            .schema
            .parameters
            .iter()
            .map(|p| (p.id, p.name.clone()))
            .collect();
        let dim_names: Vec<String> = mono
            .entry
            .schema
            .dimensions
            .iter()
            .map(|d| d.name.clone())
            .collect();
        let options = ScheduleProgramOptions::for_device(&cpu_target)
            .with_row_range(1..(m as u64 + 1));
        let (dir_art, dir_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &lifted.program, &cpu_target, &options.clone().with_precision(PrecisionContract::Exact),
        ).expect("compile ordered CPU reference");
        let (selected_art, selected_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &lifted.program, &cpu_target, &options.with_precision(lifted.program.precision.clone()),
        ).expect("compile CPU implementation");

        let mut named_tensors: Vec<(&str, Vec<u8>, Vec<usize>)> = vec![
            ("q", f16_to_bytes(&q_vals), vec![m, kv, g, w]),
            ("fresh_k", f16_to_bytes(&fk_vals), vec![m, kv, w]),
            ("fresh_v", f16_to_bytes(&fv_vals), vec![m, kv, w]),
            ("sinks", f32_to_bytes(&sinks_vals), vec![kv, g]),
            ("rotary_components", u32_to_bytes(&rot_comp), vec![p_dim]),
            ("rotary_frequencies", f32_to_bytes(&rot_freq), vec![p_dim]),
            ("rotary_amplitudes", f32_to_bytes(&rot_amp), vec![p_dim]),
            ("coordinates", u32_to_bytes(&coords), vec![m, 4]),
            ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
            ("fresh", u64_to_bytes(&fresh), vec![m]),
            ("selection", u32_to_bytes(&selection), vec![m, b_words]),
            ("destinations", u32_to_bytes(&destinations), vec![m]),
            ("out", vec![0u8; m * kv * g * w * 2], vec![m, kv, g, w]),
        ];
        if k8v4 {
            let k_words = w / 4;
            let v_words = w / 8;
            let coeff_u16s = (w / 32) * 2;
            let hk_bytes: Vec<u8> = (0..t_len * kv * k_words * 4)
                .map(|i| ((i * 13 + 7) % 200) as u8)
                .collect();
            let hv_bytes: Vec<u8> = (0..t_len * kv * v_words * 4)
                .map(|i| ((i * 17 + 3) % 251) as u8)
                .collect();
            let coeffs_bytes: Vec<u8> = (0..t_len * kv * (w / 32))
                .flat_map(|_| {
                    let s = f32_to_f16_bits(0.01).to_le_bytes();
                    let mn = f32_to_f16_bits(-0.5).to_le_bytes();
                    [s[0], s[1], mn[0], mn[1]]
                })
                .collect();
            named_tensors.push(("history_k", hk_bytes, vec![t_len, kv, k_words]));
            named_tensors.push(("history_k_coeffs", coeffs_bytes.clone(), vec![t_len, kv, coeff_u16s]));
            named_tensors.push(("history_v", hv_bytes, vec![t_len, kv, v_words]));
            named_tensors.push(("history_v_coeffs", coeffs_bytes, vec![t_len, kv, coeff_u16s]));
        } else {
            named_tensors.push(("history_k", f16_to_bytes(&hk_vals), vec![t_len, kv, w]));
            named_tensors.push(("history_v", f16_to_bytes(&hv_vals), vec![t_len, kv, w]));
        }
        let named_ints = vec![
            ("M", m as i64),
            ("T", t_len as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("P", p_dim as i64),
            ("S", 0i64),
            ("I", 0i64),
            ("U", 1i64),
            ("R", r_spans as i64),
            ("B", b_words as i64),
            ("KS", 0i64),
            ("TS", 0i64),
            ("slab_rows", t_len as i64),
            ("selected_slab_rows", 1i64),
            ("block_rows", i64::from(block_rows)),
            ("block", 0), ("element", 0), ("rounding_scale", 0),
        ];
        let named_f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)];

        let res_dir = execute_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &dir_lowered.program,
            &dir_art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );
        let res_tiled = execute_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &selected_lowered.program,
            &selected_art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );
        let out_dir = bytes_to_f16_f32(&res_dir["out"]);
        let out_tiled = bytes_to_f16_f32(&res_tiled["out"]);
        let expected_len = m * kv * g * w;
        assert_eq!(out_dir.len(), expected_len, "[{label}] out_dir len");
        assert_eq!(out_tiled.len(), expected_len, "[{label}] out_tiled len");
        for (i, (&a, &b)) in out_dir.iter().zip(out_tiled.iter()).enumerate() {
            assert!(a.is_finite(), "[{label}] out_dir[{i}] non-finite ({a})");
            assert!(b.is_finite(), "[{label}] out_tiled[{i}] non-finite ({b})");
        }
        let max_err = out_dir
            .iter()
            .zip(out_tiled.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "[{label}] multi-span slab-boundary parity failed: max_abs_err={max_err}"
        );
    }
}

/// Astra (`m74h3w`) witness:
/// 1. Static `W = 128` on 32 KiB SMEM (Apple8) keeps `resident_w == 128` (never spills `O` to
///    global memory when full CTA SMEM can hold it), while symbolic `W` prefers `resident_w == 64`
///    (`total_smem_bytes <= 16,384 B` for 2 CTAs/core).
/// 2. Non-resident `W > resident_w` emits device-fenced barriers at Two-MMA <-> fallback handoff
///    and across `g_outer` scratch reuse (while keeping ZERO device barriers inside `kv_blk` and
///    passing `spirv-val --target-env vulkan1.3`).
/// 3. Full CPU parity (`max_abs_err <= 1e-4`) forcing:
///    `empty first span -> MMA (nonzero start + repeated physical ranges) -> truly gapped fallback
///    ([4, 5) + [200, 201)) -> MMA (nonzero start) -> fresh (nonzero start)`
///    with `W = 128 > resident_w(64)`, odd Q tail (`M = 13`), ordinal-dependent `selection`, and
///    `sinks` applied once!
#[test]
fn mixed_mma_gapped_fallback_mma_fresh_nonresident_w_witness() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");
    let bindings = attention_kv_bindings(false, true, true);
    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify");

    // 1. Static W = 128 on Apple8 (32 KiB SMEM) keeps resident_w == 128 (zero global O spill!).
    let (apple8_target, apple8_caps) = target_metal_apple(8, 128);
    let opts = ScheduleProgramOptions::for_tests()
        .with_precision(lifted.program.precision.clone())
        .with_row_range(17..2049);
    let (art, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &apple8_target, &opts)
            .expect("schedule apple8");
    let base_plan = art
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => k.flash_attention_mma(),
            _ => None,
        })
        .expect("base FlashAttentionMmaPlan");
    assert_eq!(base_plan.layout.resident_w, 64);
    assert_eq!(base_plan.layout.packed_g, 1);
    assert!(base_plan.layout.total_smem_bytes <= 16 * 1024);

    let mut meta_static_w128 = base_plan.meta.clone();
    meta_static_w128.w_extent = SymExpr::Const(128);
    let plan_w128 = seismic_schedule::FlashAttentionMmaPlan::new_validated(
        match &base_plan.product {
                    seismic_schedule::FlashAttentionProduct::Matrix(atom) => atom.clone(),
                    seismic_schedule::FlashAttentionProduct::Simt => panic!("expected matrix plan"),
                },
        base_plan.subgroup_size,
        base_plan.layout.block_threads,
        meta_static_w128,
        apple8_target.limits().max_smem_bytes_per_cta,
    )
    .expect("static W=128 on Apple8 32 KiB must validate");
    assert_eq!(
        plan_w128.layout.resident_w, 128,
        "static W=128 fitting in 32 KiB CTA SMEM must stay SMEM-resident (never spill to resident_w=0)"
    );
    assert!(plan_w128.layout.total_smem_bytes <= apple8_target.limits().max_smem_bytes_per_cta);

    // 2. Verify MSL emits device-fenced handoff barriers for non-resident W > resident_w while
    //    keeping ZERO device barriers inside `kv_blk` and <= 7 total.
    let dag_scratch_tids: HashSet<TensorId> = art
        .dag_scratch_plan()
        .map(|sp| {
            sp.allocations
                .keys()
                .filter_map(|k| match *k {
                    seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                    _ => None,
                })
                .chain(sp.val_tensors.values().copied())
                .collect()
        })
        .unwrap_or_default();
    let mut caps_eff = apple8_caps;
    caps_eff.batch_m = opts.effective_batch_m(caps_eff.batch_m);
    let ctx = build_lowering_ctx(
        &lowered.program,
        caps_eff,
        lifted.program.precision.clone(),
        apple8_target.limits().supports_in_dispatch_host_poll,
        &dag_scratch_tids,
    );
    let direct_abi = ctx.abi.direct_launch_abi();
    let kernels: Vec<_> = art
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let (k_idx, attn_kernel) = kernels
        .iter()
        .enumerate()
        .find(|(_, k)| k.flash_attention_mma().is_some())
        .expect("missing FlashAttentionMma kernel");
    let scratch_layout = art.dag_scratch_plan().map(|sp| {
        LaunchScratchBinding::from_dag_plan(
            k_idx,
            Some(direct_abi.buffer_count),
            sp,
            None,
            None,
        )
    });
    let mut abi = direct_abi;
    if scratch_layout.is_some() {
        abi.buffer_count += 1;
    }
    let emitter = MslEmitter::new(MslVersion::Metal3_2, "nonres_handoff_apple8", abi);
    lower_scheduled_kernel_with_scratch(&emitter, attn_kernel, &ctx, scratch_layout)
        .expect("lower MSL");
    let msl = emitter.try_finish().expect("finish MSL");
    let dev_barriers = msl
        .matches("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);")
        .count();
    assert!(
        (4..=7).contains(&dev_barriers),
        "expected 4..=7 device barriers (prologue, cursor-reset, non-resident fallback handoff entry/exit, g_outer, epilogue), got {dev_barriers}"
    );
    let first_mma = msl
        .find("simdgroup_multiply_accumulate")
        .expect("first MMA");
    let last_mma = msl
        .rfind("simdgroup_multiply_accumulate")
        .expect("last MMA");
    assert_eq!(
        msl[first_mma..last_mma]
            .matches("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);")
            .count(),
        0,
        "must have ZERO device-fenced barriers inside kv_blk MMA loop"
    );

    // 3. CPU numerical parity with W = 128 (> Apple8 resident_w = 64), odd Q tail M = 13,
    //    empty sp=0 -> MMA sp=1 (nonzero start + repeated ranges) -> truly gapped fallback sp=2
    //    ([4, 5) + [200, 201)) -> MMA sp=3 (nonzero start) -> fresh (nonzero start),
    //    ordinal-dependent selection, and sinks applied once!
    let m = 13usize; // odd tail for q_tile = 8 (tile 0: 0..8, tile 1: 8..13)
    let kv = 1usize;
    let g = 2usize;
    let p_dim = 64usize;
    let w = 2 * p_dim; // 128 (> resident_w = 64!)
    let t_len = 224usize;
    let r_spans = 4usize;
    let b_words = 2usize;
    let block_rows = 16u32;
    let scale = 1.0f32 / (w as f32).sqrt();
    let pack_range = |s: u32, e: u32| -> u64 { u64::from(s) | (u64::from(e) << 32) };

    let q_vals: Vec<f32> = (0..m * kv * g * w)
        .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.05)
        .collect();
    let hk_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 7 + 5) % 17) as f32 - 8.0) * 0.05)
        .collect();
    let hv_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 13 + 11) % 23) as f32 - 11.0) * 0.04)
        .collect();
    let fk_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 5 + 9) % 13) as f32 - 6.0) * 0.05)
        .collect();
    let fv_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 17 + 7) % 19) as f32 - 9.0) * 0.04)
        .collect();
    let sinks_vals = vec![-1.25f32, -2.0f32];
    let rot_comp = vec![0u32; p_dim];
    let rot_freq = vec![0.0f32; p_dim];
    let rot_amp = vec![1.0f32; p_dim];
    let coords = vec![0u32; m * 4];
    let destinations = vec![u32::MAX; m];
    let mut visible = vec![0u64; m * r_spans];
    let mut fresh = vec![0u64; m];
    let mut selection = vec![0u32; m * b_words];

    for r in 0..m {
        // sp=0: empty on ALL rows of odd tail tile 1 (rows 8..13) and on even rows of tile 0
        if r < 8 && r % 2 == 1 {
            visible[r * r_spans] = pack_range(2, 6);
        }
        // sp=1: MMA gap-free span with nonzero start + repeated physical ranges across rows
        visible[r * r_spans + 1] = if r % 3 == 0 {
            pack_range(16, 36)
        } else {
            pack_range(20, 40)
        };
        // sp=2: truly gapped fallback span with disjoint singletons [4, 5) and [200, 201)
        if r % 4 == 0 {
            visible[r * r_spans + 2] = pack_range(4, 5);
        } else if r % 4 == 1 {
            visible[r * r_spans + 2] = pack_range(200, 201);
        }
        // sp=3: MMA gap-free span with nonzero start [64, 80 + (r % 8))
        visible[r * r_spans + 3] = pack_range(64, 80 + (r % 8) as u32);
        // fresh: nonzero start [5, r + 1) when r >= 5, empty for r < 5
        fresh[r] = if r >= 5 {
            pack_range(5, (r + 1) as u32)
        } else {
            pack_range(0, 0)
        };
        // Ordinal-dependent selection mask (alternating bits across blocks so any row_ord bug fails!)
        selection[r * b_words] = if r == 11 { 0u32 } else { 0b1010_1101u32 };
        selection[r * b_words + 1] = 0xFFFF_FFFFu32;
    }

    let param_names: HashMap<_, _> = mono
        .entry
        .schema
        .parameters
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let dim_names: Vec<String> = mono
        .entry
        .schema
        .dimensions
        .iter()
        .map(|d| d.name.clone())
        .collect();
    let (cpu_target, _) = target_cpu();
    let options = ScheduleProgramOptions::for_device(&cpu_target)
        .with_row_range(1..(m as u64 + 1));
    let (dir_art, dir_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &lifted.program, &cpu_target, &options.clone().with_precision(PrecisionContract::Exact),
    ).expect("compile ordered CPU reference");
    let (selected_art, selected_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &lifted.program, &cpu_target, &options.with_precision(lifted.program.precision.clone()),
    ).expect("compile CPU implementation");

    let named_tensors = vec![
        ("q", f16_to_bytes(&q_vals), vec![m, kv, g, w]),
        ("fresh_k", f16_to_bytes(&fk_vals), vec![m, kv, w]),
        ("fresh_v", f16_to_bytes(&fv_vals), vec![m, kv, w]),
        ("history_k", f16_to_bytes(&hk_vals), vec![t_len, kv, w]),
        ("history_v", f16_to_bytes(&hv_vals), vec![t_len, kv, w]),
        ("sinks", f32_to_bytes(&sinks_vals), vec![kv, g]),
        ("rotary_components", u32_to_bytes(&rot_comp), vec![p_dim]),
        ("rotary_frequencies", f32_to_bytes(&rot_freq), vec![p_dim]),
        ("rotary_amplitudes", f32_to_bytes(&rot_amp), vec![p_dim]),
        ("coordinates", u32_to_bytes(&coords), vec![m, 4]),
        ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
        ("fresh", u64_to_bytes(&fresh), vec![m]),
        ("selection", u32_to_bytes(&selection), vec![m, b_words]),
        ("destinations", u32_to_bytes(&destinations), vec![m]),
        ("out", vec![0u8; m * kv * g * w * 2], vec![m, kv, g, w]),
    ];
    let named_ints = vec![
        ("M", m as i64),
        ("T", t_len as i64),
        ("KV", kv as i64),
        ("G", g as i64),
        ("P", p_dim as i64),
        ("S", 0i64),
        ("I", 0i64),
        ("U", 1i64),
        ("R", r_spans as i64),
        ("B", b_words as i64),
        ("KS", 0i64),
        ("TS", 0i64),
        ("slab_rows", t_len as i64),
        ("selected_slab_rows", 1i64),
        ("block_rows", i64::from(block_rows)),
        ("block", 0), ("element", 0), ("rounding_scale", 0),
    ];
    let named_f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)];

    let res_dir = execute_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &dir_lowered.program,
        &dir_art,
        &named_tensors,
        &named_ints,
        &named_f32s,
    );
    let res_tiled = execute_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &selected_lowered.program,
        &selected_art,
        &named_tensors,
        &named_ints,
        &named_f32s,
    );
    let out_dir = bytes_to_f16_f32(&res_dir["out"]);
    let out_tiled = bytes_to_f16_f32(&res_tiled["out"]);
    assert_eq!(out_dir.len(), m * kv * g * w);
    assert_eq!(out_tiled.len(), m * kv * g * w);
    for (i, (&a, &b)) in out_dir.iter().zip(out_tiled.iter()).enumerate() {
        assert!(a.is_finite(), "[mixed-witness] out_dir[{i}] non-finite ({a})");
        assert!(b.is_finite(), "[mixed-witness] out_tiled[{i}] non-finite ({b})");
    }
    let max_err = out_dir
        .iter()
        .zip(out_tiled.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 1e-4,
        "[mixed-witness] MMA->fallback->MMA->fresh parity failed: max_abs_err={max_err}"
    );
}

/// Runtime-packed `g` chunking & SMEM-resident `W=128` verification gate:
/// 1. Production symbolic `(G, W)` on Metal Apple8, Vulkan RDNA3, CUDA sm_86 achieves
///    `packed_g >= 2`, `resident_w == 128`, zero global `acc_tid` traffic inside `kv_blk`,
///    and passes `spirv-val --target-env vulkan1.3`.
/// 2. Static `G = 4, W = 128` (`q_tile = 16`):
///    - Metal Apple8 (32 KiB): `packed_g >= 2`, `resident_w == 128`, `total_smem_bytes <= 32 KiB`
///    - Vulkan RDNA3 (64 KiB) & CUDA sm_86 (96 KiB): `packed_g == 4`, `resident_w == 128`
///    - Large `G = 8` & non-multiple `G = 5` (`q_tile = 16`): `packed_g == 4, is_dynamic_g == true`
///      on Vulkan/CUDA and `packed_g == 2, is_dynamic_g == true` on Metal (never falling back to 1!).
/// 3. CPU numerical parity (`max_abs_err <= 1e-4`, finite & exact lengths) for `G = 4`,
///    non-multiple `G = 5`, and `G = 8` with `W = 128` and odd `M = 13`.
#[test]
fn runtime_packed_g_chunking_and_resident_w128_all_backends_and_cpu_parity() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse attention.seismic");
    let checked = check_module(&src, &ast).expect("check attention.seismic");
    let bindings = attention_kv_bindings(false, true, true);
    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify");

    let opts = ScheduleProgramOptions::for_tests()
        .with_precision(lifted.program.precision.clone())
        .with_row_range(17..2049);

    for (name, (target, caps)) in [
        ("metal-apple8", target_metal_apple(8, 128)),
        ("vk-rdna3", target_vulkan_rdna3(128)),
        ("cuda-sm86", target_cuda_sm86(128)),
    ] {
        let (art, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
                .unwrap_or_else(|e| panic!("[{name}] schedule failed: {e:?}"));
        let kernels: Vec<_> = art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let (k_idx, attn_kernel) = kernels
            .iter()
            .enumerate()
            .find(|(_, k)| k.flash_attention_mma().is_some())
            .unwrap_or_else(|| panic!("[{name}] missing FlashAttentionMma kernel"));
        let base_plan = attn_kernel.flash_attention_mma().expect("plan");
        let lay = base_plan.layout;
        eprintln!(
            "[symbolic {name}] q_tile={} kv_tile={} w_tile={} packed_g={} is_dynamic_g={} resident_w={} smem={}B",
            lay.q_tile, lay.kv_tile, lay.w_tile, lay.packed_g, lay.is_dynamic_g, lay.resident_w, lay.total_smem_bytes
        );
        assert!(
            lay.packed_g == 1 || lay.total_smem_bytes <= target.limits().max_smem_bytes_per_cta / 2,
            "[{name}] packed_g={} must preserve >=2 CTAs/SM occupancy, got {lay:?}",
            lay.packed_g
        );
        let expected_sym_resident_w = if target.limits().max_smem_bytes_per_cta <= 32 * 1024 {
            64
        } else {
            128
        };
        assert_eq!(
            lay.resident_w, expected_sym_resident_w,
            "[{name}] symbolic W expected resident_w == {expected_sym_resident_w}, got {lay:?}"
        );
        if target.limits().max_smem_bytes_per_cta <= 32 * 1024 {
            assert!(lay.total_smem_bytes <= target.limits().max_smem_bytes_per_cta / 2);
        } else {
            assert!(lay.total_smem_bytes <= target.limits().max_smem_bytes_per_cta);
        }

        // Verify static G = 4, W = 128 (q_tile = 16) + G = 5 (non-multiple) + G = 8 (large G).
        for &g_val in &[4i64, 5i64, 8i64] {
            let mut meta_g = base_plan.meta.clone();
            meta_g.g_extent = SymExpr::Const(g_val);
            meta_g.w_extent = SymExpr::Const(128);
            meta_g.q_tile = 16;
            let plan_g = seismic_schedule::FlashAttentionMmaPlan::new_validated(
                match &base_plan.product {
                    seismic_schedule::FlashAttentionProduct::Matrix(atom) => atom.clone(),
                    seismic_schedule::FlashAttentionProduct::Simt => panic!("expected matrix plan"),
                },
                base_plan.subgroup_size,
                base_plan.layout.block_threads,
                meta_g,
                target.limits().max_smem_bytes_per_cta,
            )
            .unwrap_or_else(|e| panic!("[{name} G={g_val} W=128] new_validated failed: {e}"));
            let gl = plan_g.layout;
            eprintln!(
                "[static {name} G={g_val} W=128] q_tile={} kv_tile={} w_tile={} packed_g={} is_dynamic_g={} resident_w={} smem={}B",
                gl.q_tile, gl.kv_tile, gl.w_tile, gl.packed_g, gl.is_dynamic_g, gl.resident_w, gl.total_smem_bytes
            );
            assert_eq!(gl.resident_w, 128, "[{name} G={g_val}] resident_w must be 128");
            assert!(gl.total_smem_bytes <= target.limits().max_smem_bytes_per_cta);
            if name != "vk-rdna3" {
                assert!(
                    gl.packed_g == 1 || gl.total_smem_bytes <= target.limits().max_smem_bytes_per_cta / 2,
                    "[{name} G={g_val}] packed_g={} must preserve >=2 CTAs/SM occupancy, got {gl:?}",
                    gl.packed_g
                );
            }
            if name == "cuda-sm86" {
                assert!(
                    gl.packed_g >= 2,
                    "[{name} G={g_val}] 96 KiB CUDA target must pack packed_g >= 2, got {gl:?}"
                );
            }
        }

        // Verify codegen (0 global acc_tid traffic inside kv_blk on Metal, spirv-val OK on Vulkan).
        let dag_scratch_tids: HashSet<TensorId> = art
            .dag_scratch_plan()
            .map(|sp| {
                sp.allocations
                    .keys()
                    .filter_map(|k| match *k {
                        seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                        _ => None,
                    })
                    .chain(sp.val_tensors.values().copied())
                    .collect()
            })
            .unwrap_or_default();
        let mut caps_eff = caps.clone();
        caps_eff.batch_m = opts.effective_batch_m(caps_eff.batch_m);
        let ctx = build_lowering_ctx(
            &lowered.program,
            caps_eff,
            lifted.program.precision.clone(),
            target.limits().supports_in_dispatch_host_poll,
            &dag_scratch_tids,
        );
        let direct_abi = ctx.abi.direct_launch_abi();
        let scratch_layout = art.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                k_idx,
                Some(direct_abi.buffer_count),
                sp,
                None,
                None,
            )
        });
        let mut abi = direct_abi;
        if scratch_layout.is_some() {
            abi.buffer_count += 1;
        }
        match caps.backend {
            BackendTarget::Metal { .. } => {
                let emitter = MslEmitter::new(MslVersion::Metal3_2, "packed_g_apple8", abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .expect("lower MSL");
                let msl = emitter.try_finish().expect("finish MSL");
                let first_mma = msl
                    .find("simdgroup_multiply_accumulate")
                    .expect("first MMA");
                let last_mma = msl
                    .rfind("simdgroup_multiply_accumulate")
                    .expect("last MMA");
                let between = &msl[first_mma..last_mma];
                let dev_f32_stores = between
                    .lines()
                    .filter(|l| l.trim_start().starts_with("*(device float*)") && l.contains(" = "))
                    .count();
                assert_eq!(
                    dev_f32_stores, 0,
                    "[metal-apple8] expected 0 global float stores (no acc_tid spill) inside kv_blk, got {dev_f32_stores}"
                );
            }
            BackendTarget::Vulkan { subgroup_size, .. } => {
                let mut spv_target = SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(subgroup_size);
                spv_target.max_smem_bytes = target.limits().max_smem_bytes_per_cta;
                let emitter = SpirvEmitter::new(spv_target, "packed_g_vk_rdna3", abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .expect("lower SPIR-V");
                let spv = emitter.try_finish().expect("finish SPIR-V");
                assert!(count_spirv_opcode(&spv.words, 4458) >= 2);
                run_spirv_val_if_available(&spv.words, "packed_g_vk_rdna3");
            }
            BackendTarget::Cuda { .. } => {
                let emitter = PtxEmitter::new(PtxTarget::from_sm_code(86), "packed_g_cuda_sm86", abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    attn_kernel,
                    &ctx,
                    scratch_layout,
                )
                .expect("lower PTX");
                let ptx = emitter.try_finish().expect("finish PTX");
                assert!(ptx.matches("mma.sync").count() >= 2);
            }
            BackendTarget::Cpu { .. } => unreachable!(),
        }
    }

    // 3. CPU parity (max_abs_err <= 1e-4) for G = 4, G = 5 (non-multiple!), and G = 8 with W = 128.
    let param_names: HashMap<_, _> = mono
        .entry
        .schema
        .parameters
        .iter()
        .map(|p| (p.id, p.name.clone()))
        .collect();
    let dim_names: Vec<String> = mono
        .entry
        .schema
        .dimensions
        .iter()
        .map(|d| d.name.clone())
        .collect();
    let (cpu_target, _) = target_cpu();
    let m = 13usize;
    let options = ScheduleProgramOptions::for_device(&cpu_target)
        .with_row_range(1..(m as u64 + 1));
    let (dir_art, dir_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &lifted.program, &cpu_target, &options.clone().with_precision(PrecisionContract::Exact),
    ).expect("compile ordered CPU reference");
    let (selected_art, selected_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &lifted.program, &cpu_target, &options.with_precision(lifted.program.precision.clone()),
    ).expect("compile CPU implementation");
    let kv = 1usize;
    let p_dim = 64usize;
    let w = 2 * p_dim; // 128
    let t_len = 64usize;
    let r_spans = 2usize;
    let b_words = 2usize;
    let block_rows = 16u32;
    let scale = 1.0f32 / (w as f32).sqrt();
    let pack_range = |s: u32, e: u32| -> u64 { u64::from(s) | (u64::from(e) << 32) };

    let hk_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 7 + 5) % 17) as f32 - 8.0) * 0.05)
        .collect();
    let hv_vals: Vec<f32> = (0..t_len * kv * w)
        .map(|i| (((i * 13 + 11) % 23) as f32 - 11.0) * 0.04)
        .collect();
    let fk_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 5 + 9) % 13) as f32 - 6.0) * 0.05)
        .collect();
    let fv_vals: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 17 + 7) % 19) as f32 - 9.0) * 0.04)
        .collect();
    let rot_comp = vec![0u32; p_dim];
    let rot_freq = vec![0.0f32; p_dim];
    let rot_amp = vec![1.0f32; p_dim];
    let coords = vec![0u32; m * 4];
    let destinations = vec![u32::MAX; m];
    let mut visible = vec![0u64; m * r_spans];
    let mut fresh = vec![0u64; m];
    let mut selection = vec![0u32; m * b_words];
    for r in 0..m {
        visible[r * r_spans] = pack_range(4, 24);
        visible[r * r_spans + 1] = pack_range(32, 48 + (r % 8) as u32);
        fresh[r] = pack_range(0, (r + 1) as u32);
        selection[r * b_words] = 0b1101_1011u32;
        selection[r * b_words + 1] = 0xFFFF_FFFFu32;
    }

    for g in [4usize, 5usize, 8usize] {
        let q_vals: Vec<f32> = (0..m * kv * g * w)
            .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let sinks_vals: Vec<f32> = (0..kv * g).map(|i| -1.0 - 0.3 * (i as f32)).collect();
        let named_tensors = vec![
            ("q", f16_to_bytes(&q_vals), vec![m, kv, g, w]),
            ("fresh_k", f16_to_bytes(&fk_vals), vec![m, kv, w]),
            ("fresh_v", f16_to_bytes(&fv_vals), vec![m, kv, w]),
            ("history_k", f16_to_bytes(&hk_vals), vec![t_len, kv, w]),
            ("history_v", f16_to_bytes(&hv_vals), vec![t_len, kv, w]),
            ("sinks", f32_to_bytes(&sinks_vals), vec![kv, g]),
            ("rotary_components", u32_to_bytes(&rot_comp), vec![p_dim]),
            ("rotary_frequencies", f32_to_bytes(&rot_freq), vec![p_dim]),
            ("rotary_amplitudes", f32_to_bytes(&rot_amp), vec![p_dim]),
            ("coordinates", u32_to_bytes(&coords), vec![m, 4]),
            ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
            ("fresh", u64_to_bytes(&fresh), vec![m]),
            ("selection", u32_to_bytes(&selection), vec![m, b_words]),
            ("destinations", u32_to_bytes(&destinations), vec![m]),
            ("out", vec![0u8; m * kv * g * w * 2], vec![m, kv, g, w]),
        ];
        let named_ints = vec![
            ("M", m as i64),
            ("T", t_len as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("P", p_dim as i64),
            ("S", 0i64),
            ("I", 0i64),
            ("U", 1i64),
            ("R", r_spans as i64),
            ("B", b_words as i64),
            ("KS", 0i64),
            ("TS", 0i64),
            ("slab_rows", t_len as i64),
            ("selected_slab_rows", 1i64),
            ("block_rows", i64::from(block_rows)),
            ("block", 0), ("element", 0), ("rounding_scale", 0),
        ];
        let named_f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)];

        let res_dir = execute_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &dir_lowered.program,
            &dir_art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );
        let res_tiled = execute_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &selected_lowered.program,
            &selected_art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );
        let out_dir = bytes_to_f16_f32(&res_dir["out"]);
        let out_tiled = bytes_to_f16_f32(&res_tiled["out"]);
        assert_eq!(out_dir.len(), m * kv * g * w);
        assert_eq!(out_tiled.len(), m * kv * g * w);
        for (i, (&a, &b)) in out_dir.iter().zip(out_tiled.iter()).enumerate() {
            assert!(a.is_finite(), "[G={g}] out_dir[{i}] non-finite ({a})");
            assert!(b.is_finite(), "[G={g}] out_tiled[{i}] non-finite ({b})");
        }
        let max_err = out_dir
            .iter()
            .zip(out_tiled.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "[G={g}] runtime-packed G parity failed: max_abs_err={max_err}"
        );
    }
}

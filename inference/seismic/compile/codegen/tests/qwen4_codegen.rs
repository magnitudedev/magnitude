//! Multi-backend Seismic schedule + codegen verification for Qwen4-35B-A3B
//! kernels across CUDA (`sm_86`, `sm_120`), Vulkan RDNA3 (Wave64), Metal 3.2,
//! and CPU (NEON SDOT).
//!
//! Exercises the production pipeline:
//!   `parse_module` -> `check_module` -> `monomorphize_entry`
//!   -> `lift_monomorphized_entry` -> `inspect_program`
//!   -> `lower_scheduled_kernel_with_scratch` -> PTX / SPIR-V / MSL / CPU SIMD.

use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::program::ast::{ConstTypeAst, ReprBoundAst, StagedParamAst};
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, CheckedProgram, ConstValue, StagedBindings,
};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::{RegionParam, SymExpr, TensorRole};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities,
    TimingBoundary,
};
use seismic_schedule::{ScheduleProgramOptions, StepNode};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn target_cuda_sm86() -> (DeviceSpec, TargetCapabilities) {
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
        1,
    );
    (target, caps)
}

fn target_cuda_sm120() -> (DeviceSpec, TargetCapabilities) {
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
        1,
    );
    (target, caps)
}

fn target_vulkan_rdna3_sg64() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xD3; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(64),
            subgroup_ops: SubgroupOps::FULL,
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
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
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
            supports_in_dispatch_host_poll: true,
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
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(61_400.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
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
            subgroup_size: 64,
            has_coop_mat: false,
            has_int8_coop_mat: false,
            has_int_dot: true,
            has_bf16: true,
        },
        1,
    );
    (target, caps)
}

fn target_metal_apple9() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA9; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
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
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 32,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 4,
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
            gpu_family: 9,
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
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(10_000.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
            barrier_overhead_ns: exact(22.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(3500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..20).collect(),
        },
    )
    .expect("valid Apple9 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 9,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: true,
        },
        1,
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
            max_threads_per_cta: 4,
            max_local_size: [4, 4, 4],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 8,
                max_warps_per_sm: 8,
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
        1,
    );
    (target, caps)
}

#[path = "../../tests/ports.rs"]
mod ports;

fn default_bindings(
    checked: &CheckedProgram,
    entry_name: &str,
    optional_present: bool,
    repr_override: &[(&str, &str)],
    const_override: &[(&str, ConstValue)],
) -> StagedBindings {
    let entry = checked
        .entries
        .get(entry_name)
        .unwrap_or_else(|| panic!("missing checked entry `{entry_name}`"));
    let mut b = StagedBindings::default();
    let f16 = registry::representation("f16").expect("f16");
    let bf16 = registry::representation("bf16").expect("bf16");

    for sp in &entry.decl.staged_params {
        match sp {
            StagedParamAst::Dim { .. } => {}
            StagedParamAst::Repr { name, bound, .. } => {
                if let Some((_, repr_name)) = repr_override.iter().find(|(k, _)| k == name) {
                    let r = registry::representation(repr_name)
                        .unwrap_or_else(|| panic!("unknown repr `{repr_name}`"));
                    b.reprs.insert(name.clone(), r);
                } else {
                    let r = match bound {
                        Some(ReprBoundAst::Float) | Some(ReprBoundAst::Numeric) => bf16,
                        _ => f16,
                    };
                    b.reprs.insert(name.clone(), r);
                }
            }
            StagedParamAst::Const { name, ty, .. } => {
                if let Some((_, val)) = const_override.iter().find(|(k, _)| k == name) {
                    b.consts.insert(name.clone(), val.clone());
                    continue;
                }
                let val = match ty {
                    ConstTypeAst::Bool => Some(ConstValue::Bool(optional_present)),
                    ConstTypeAst::I32 => Some(ConstValue::I32(1)),
                    ConstTypeAst::U32 => Some(ConstValue::U32(4)),
                    ConstTypeAst::U64 => Some(ConstValue::U64(4)),
                    ConstTypeAst::F32 => Some(ConstValue::F32Bits(1.0f32.to_bits())),
                    ConstTypeAst::Named(enum_name) => Some(ConstValue::EnumVariant {
                        enum_name: enum_name.clone(),
                        ordinal: 0,
                    }),
                    ConstTypeAst::Option(_) => None,
                };
                if let Some(v) = val {
                    b.consts.insert(name.clone(), v);
                }
            }
        }
    }

    ports::OptionalPorts { values: optional_present, leases: optional_present }
        .bind(&entry.decl, &mut b);
    b
}

fn build_lowering_ctx(
    program: &seismic_loop_ir::LoopProgram,
    caps: TargetCapabilities,
    precision: PrecisionContract,
    supports_poll: bool,
) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(program);
    ctx.policy = ctx
        .policy
        .clone()
        .resolve_for_precision(precision, caps.backend, supports_poll);

    let mut next_buf_ord = 0usize;
    let mut next_word = 0usize;
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
        for axis in 0..decl.view.extents.len() {
            ctx.abi.extent_params.insert((decl.id, axis), next_word);
            next_word += 1;
        }
        if decl.view.slab.is_some() {
            ctx.abi.slab_rows_words.insert(decl.id, next_word);
            next_word += 1;
        }
    }
    for decl in &program.tensors {
        if decl.role == TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
    }
    for param in &program.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            ctx.abi.param_words.insert(vid, next_word);
            next_word += if matches!(dtype, seismic_lang::types::DType::U64) {
                2
            } else {
                1
            };
        }
    }
    let _ = next_buf_ord;
    ctx
}

fn verify_kernel_on_all_backends(
    file: &str,
    entry_name: &str,
    optional_present: bool,
    repr_override: &[(&str, &str)],
    const_override: &[(&str, ConstValue)],
    optional_override: &[(&str, bool)],
    label: &str,
) {
    let src = computations_src(file);
    let ast = parse_module(&src).unwrap_or_else(|e| panic!("[{label}] parse {file}: {e}"));
    let checked = check_module(&src, &ast).unwrap_or_else(|e| panic!("[{label}] check {file}: {e}"));
    let mut bindings = default_bindings(&checked, entry_name, optional_present, repr_override, const_override);
    for &(name, present) in optional_override {
        bindings.optional_ports.insert(name.to_string(), present);
    }
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .unwrap_or_else(|e| panic!("[{label}] monomorphize {entry_name}: {e:?}"));
    let lifted = lift_monomorphized_entry(&mono)
        .unwrap_or_else(|e| panic!("[{label}] lift {entry_name}: {e:?}"));

    let targets: Vec<(&str, DeviceSpec, TargetCapabilities)> = vec![
        ("cuda-sm86", target_cuda_sm86().0, target_cuda_sm86().1),
        ("cuda-sm120", target_cuda_sm120().0, target_cuda_sm120().1),
        ("vulkan-rdna3-sg64", target_vulkan_rdna3_sg64().0, target_vulkan_rdna3_sg64().1),
        ("metal-3.2", target_metal_apple9().0, target_metal_apple9().1),
        ("cpu-neon", target_cpu().0, target_cpu().1),
    ];

    let mut failures = Vec::new();
    for (tname, target, caps) in targets {
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered_ir, _, _) =
            match seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)) {
                Ok(r) => r,
                Err(e) => {
                    failures.push(format!("[{label}][{tname}] schedule {entry_name}: {e}"));
                    continue;
                }
            };

        let ctx = build_lowering_ctx(
            &lowered_ir.program,
            caps.clone(),
            lifted.program.precision.clone(),
            target.limits().supports_in_dispatch_host_poll,
        );
        let direct_abi = ctx.abi.direct_launch_abi();

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|s| match s {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();

        for (idx, kernel) in kernels.iter().enumerate() {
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
            let sym = format!("{entry_name}_k{idx}");
            let res: Result<(), String> = match caps.backend {
                BackendTarget::Cuda { sm_arch, .. } => {
                    let ptx_target = PtxTarget::from_sm_code(sm_arch as u16);
                    let emitter = PtxEmitter::new(ptx_target, &sym, abi);
                    lower_scheduled_kernel_with_scratch(
                        &emitter,
                        kernel,
                        &ctx,
                        scratch_layout,
                    )
                    .and_then(|_| emitter.try_finish().map(|_| ()))
                }
                BackendTarget::Vulkan { subgroup_size, .. } => {
                    let emitter = SpirvEmitter::new(
                        SpirvTarget::vulkan_1_3().with_subgroup_size(subgroup_size),
                        &sym,
                        abi,
                    );
                    lower_scheduled_kernel_with_scratch(
                        &emitter,
                        kernel,
                        &ctx,
                        scratch_layout,
                    )
                    .and_then(|_| emitter.try_finish().map(|_| ()))
                }
                BackendTarget::Metal { .. } => {
                    let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                    lower_scheduled_kernel_with_scratch(
                        &emitter,
                        kernel,
                        &ctx,
                        scratch_layout,
                    )
                    .and_then(|_| emitter.try_finish().map(|_| ()))
                }
                BackendTarget::Cpu { .. } => {
                    let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &sym);
                    lower_scheduled_kernel_with_scratch(
                        &emitter,
                        kernel,
                        &ctx,
                        scratch_layout,
                    )
                    .and_then(|_| emitter.try_finish().map(|_| ()))
                }
            };
            if let Err(e) = res {
                failures.push(format!(
                    "[{label}][{tname}] codegen `{entry_name}` kernel[{idx}]: {e}"
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "Qwen4 codegen failures for `{label}`:\n{}",
        failures.join("\n")
    );
}

#[test]
fn qwen4_indexer_score_all_backends() {
    verify_kernel_on_all_backends(
        "attention.seismic",
        "indexer_score",
        true,
        &[("A", "bf16")],
        &[("ROUNDING", ConstValue::Bool(false))],
        &[],
        "indexer_score_opt_true_no_round",
    );
    verify_kernel_on_all_backends(
        "attention.seismic",
        "indexer_score",
        false,
        &[("A", "bf16")],
        &[("ROUNDING", ConstValue::Bool(false))],
        &[],
        "indexer_score_opt_false_no_round",
    );
    verify_kernel_on_all_backends(
        "attention.seismic",
        "indexer_score",
        true,
        &[("A", "bf16")],
        &[("ROUNDING", ConstValue::Bool(true))],
        &[],
        "indexer_score_opt_true_round",
    );
}

#[test]
fn qwen4_indexer_family_all_backends() {
    verify_kernel_on_all_backends(
        "attention.seismic",
        "indexer_keys",
        false,
        &[("A", "bf16")],
        &[("ROUNDING", ConstValue::Bool(false))],
        &[],
        "indexer_keys",
    );
    verify_kernel_on_all_backends(
        "indexer.seismic",
        "rows_topk",
        false,
        &[],
        &[("K", ConstValue::U32(16))],
        &[],
        "rows_topk",
    );
    verify_kernel_on_all_backends(
        "indexer.seismic",
        "unit_reads",
        true,
        &[],
        &[],
        &[],
        "unit_reads",
    );
    verify_kernel_on_all_backends(
        "attention.seismic",
        "pool_rows",
        false,
        &[("A", "bf16")],
        &[],
        &[],
        "pool_rows",
    );
}

#[test]
fn qwen4_routed_moe_all_backends() {
    verify_kernel_on_all_backends(
        "routed.seismic",
        "routed_group",
        false,
        &[],
        &[],
        &[],
        "routed_group",
    );
    verify_kernel_on_all_backends(
        "routed.seismic",
        "routed_experts",
        false,
        &[("A", "bf16"), ("W", "bf16")],
        &[],
        &[],
        "routed_experts",
    );
    verify_kernel_on_all_backends(
        "routed.seismic",
        "routed_combine",
        false,
        &[("A", "bf16"), ("Y", "bf16")],
        &[],
        &[],
        "routed_combine",
    );
}

#[test]
fn qwen4_attention_qsa_k8v4_all_backends() {
    verify_kernel_on_all_backends(
        "attention.seismic",
        "attention_kv",
        false,
        &[
            ("A", "bf16"),
            ("Y", "bf16"),
            ("K", "AffineK8"),
            ("V", "AffineV4"),
        ],
        &[],
        &[
            ("fresh_k", true),
            ("fresh_v", true),
            ("query_norm", true),
            ("key_norm", true),
            ("history_v", true),
            ("selection", true),
            ("selected_rows", true),
            ("selected", true),
        ],
        "attention_kv_qsa_k8v4",
    );
    verify_kernel_on_all_backends(
        "attention.seismic",
        "attention_append",
        false,
        &[("A", "bf16"), ("K", "AffineK8"), ("V", "AffineV4")],
        &[],
        &[("fresh_v", true), ("history_v", true)],
        "attention_append_k8v4",
    );
    verify_kernel_on_all_backends(
        "attention.seismic",
        "attention_project",
        true,
        &[("A", "bf16"), ("W", "bf16")],
        &[],
        &[],
        "attention_project",
    );
    verify_kernel_on_all_backends(
        "attention.seismic",
        "attention_output",
        false,
        &[("A", "bf16"), ("W", "bf16"), ("Y", "bf16")],
        &[],
        &[],
        "attention_output",
    );
}

#[test]
fn qwen4_streams_ngram_readout_all_backends() {
    verify_kernel_on_all_backends(
        "streams.seismic",
        "stream_mix_down",
        false,
        &[("A", "bf16"), ("NW", "bf16"), ("DW", "bf16"), ("IW", "bf16")],
        &[],
        &[],
        "stream_mix_down",
    );
    verify_kernel_on_all_backends(
        "streams.seismic",
        "stream_mix_up",
        false,
        &[("A", "bf16"), ("UW", "bf16")],
        &[],
        &[],
        "stream_mix_up",
    );
    verify_kernel_on_all_backends(
        "streams.seismic",
        "stream_mix_sinkhorn",
        false,
        &[("A", "bf16"), ("NW", "bf16"), ("DW", "bf16"), ("UW", "bf16")],
        &[],
        &[],
        "stream_mix_sinkhorn",
    );
    verify_kernel_on_all_backends(
        "ngram.seismic",
        "ngram_rows",
        false,
        &[],
        &[],
        &[],
        "ngram_rows",
    );
    verify_kernel_on_all_backends(
        "ngram.seismic",
        "ngram_gate",
        false,
        &[("NW", "bf16")],
        &[],
        &[],
        "ngram_gate",
    );
    verify_kernel_on_all_backends(
        "ngram.seismic",
        "ngram_inject",
        false,
        &[("NW", "bf16")],
        &[],
        &[],
        "ngram_inject",
    );
    verify_kernel_on_all_backends(
        "readout.seismic",
        "readout_features_rows",
        false,
        &[("A", "bf16"), ("W", "bf16")],
        &[],
        &[],
        "readout_features_rows",
    );
    verify_kernel_on_all_backends(
        "readout.seismic",
        "readout_head_rows",
        false,
        &[("A", "bf16"), ("W", "bf16")],
        &[],
        &[],
        "readout_head_rows",
    );
    verify_kernel_on_all_backends(
        "readout.seismic",
        "readout_exact_rows",
        false,
        &[("A", "bf16"), ("W", "bf16")],
        &[],
        &[],
        "readout_exact_rows",
    );
}

#[test]
fn qwen4_routed_output_sm86_m1_workspace_shrink_and_cpu_parity() {
    use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams};
    use seismic_schedule::{plan_program_scratch_workspace_with_smem_cap, DispatchGrid};
    use std::collections::{HashMap, HashSet};

    fn eval_sym(
        expr: &SymExpr,
        extents: &HashMap<(seismic_loop_ir::TensorId, usize), i64>,
        params: &HashMap<seismic_loop_ir::ValId, i64>,
    ) -> i64 {
        match expr {
            SymExpr::Const(c) => *c,
            SymExpr::Param(vid) => *params
                .get(vid)
                .unwrap_or_else(|| panic!("missing param {vid:?}")),
            SymExpr::Extent { tensor, axis } => *extents
                .get(&(*tensor, *axis))
                .unwrap_or_else(|| panic!("missing extent ({tensor:?}, {axis})")),
            SymExpr::Add(a, b) => eval_sym(a, extents, params) + eval_sym(b, extents, params),
            SymExpr::Sub(a, b) => eval_sym(a, extents, params) - eval_sym(b, extents, params),
            SymExpr::Mul(a, b) => eval_sym(a, extents, params) * eval_sym(b, extents, params),
            SymExpr::FloorDiv(a, b) => {
                eval_sym(a, extents, params).div_euclid(eval_sym(b, extents, params))
            }
            SymExpr::CeilDiv(a, b) => {
                let lhs = eval_sym(a, extents, params);
                let rhs = eval_sym(b, extents, params);
                (lhs + rhs - 1) / rhs
            }
            SymExpr::Min(a, b) => eval_sym(a, extents, params).min(eval_sym(b, extents, params)),
            SymExpr::Max(a, b) => eval_sym(a, extents, params).max(eval_sym(b, extents, params)),
            other => panic!("unexpected sym expr in workspace size: {other:?}"),
        }
    }

    fn collect_stmt_tensors(
        stmt: &seismic_loop_ir::Stmt,
        out: &mut HashSet<seismic_loop_ir::TensorId>,
    ) {
        match stmt {
            seismic_loop_ir::Stmt::Load { tensor, .. }
            | seismic_loop_ir::Stmt::Store { tensor, .. }
            | seismic_loop_ir::Stmt::Atomic { tensor, .. } => {
                out.insert(*tensor);
            }
            seismic_loop_ir::Stmt::Repack { src, dst, .. } => {
                out.insert(*src);
                out.insert(*dst);
            }
            seismic_loop_ir::Stmt::For { body, .. } => {
                for (_, s) in &body.stmts {
                    collect_stmt_tensors(s, out);
                }
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (_, s) in &then_block.stmts {
                    collect_stmt_tensors(s, out);
                }
                for (_, s) in &else_block.stmts {
                    collect_stmt_tensors(s, out);
                }
            }
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                for (_, s) in &cond_block.stmts {
                    collect_stmt_tensors(s, out);
                }
                for (_, s) in &body.stmts {
                    collect_stmt_tensors(s, out);
                }
            }
            _ => {}
        }
    }

    fn index_stmts<'a>(
        block: &'a seismic_loop_ir::Block,
        map: &mut HashMap<seismic_loop_ir::StmtId, &'a seismic_loop_ir::Stmt>,
    ) {
        for (sid, s) in &block.stmts {
            map.insert(*sid, s);
            match s {
                seismic_loop_ir::Stmt::For { body, .. } => index_stmts(body, map),
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    index_stmts(then_block, map);
                    index_stmts(else_block, map);
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    index_stmts(cond_block, map);
                    index_stmts(body, map);
                }
                _ => {}
            }
        }
    }

    fn collect_kernel_refs(
        program: &seismic_loop_ir::LoopProgram,
        kernels: &[&seismic_schedule::ScheduledKernel],
    ) -> Vec<(
        HashSet<seismic_loop_ir::ValId>,
        HashSet<seismic_loop_ir::TensorId>,
    )> {
        let mut stmt_map = HashMap::new();
        index_stmts(&program.body, &mut stmt_map);
        kernels
            .iter()
            .map(|k| {
                let mut tids = HashSet::new();
                for n in &k.graph().nodes {
                    match &n.kind {
                        seismic_schedule::ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts,
                            ..
                        }
                        | seismic_schedule::ScheduledNodeKind::PartitionedReduce { stmts, .. }
                        | seismic_schedule::ScheduledNodeKind::Contract { stmts, .. } => {
                            for sid in stmts {
                                if let Some(s) = stmt_map.get(sid) {
                                    collect_stmt_tensors(s, &mut tids);
                                }
                            }
                        }
                        seismic_schedule::ScheduledNodeKind::ControlOrScalar { block } => {
                            for (_, s) in &block.stmts {
                                collect_stmt_tensors(s, &mut tids);
                            }
                        }
                        _ => {}
                    }
                }
                (HashSet::new(), tids)
            })
            .collect()
    }

    let src = computations_src("routed.seismic");
    let ast = parse_module(&src).expect("parse routed.seismic");
    let checked = check_module(&src, &ast).expect("check routed.seismic");

    // 1. Qwen4 M=1 sm_86 workspace witness (both tier_down=false and tier_down=true):
    //    must drop from 32.04 MiB (64.04 MiB with tier_down) to <= 256 KiB (exact 36 KiB)
    //    and lower cleanly to PTX.
    for tier_down_present in [false, true] {
        let mut bindings = default_bindings(
            &checked,
            "routed_output",
            false,
            &[("A", "bf16"), ("EDW", "nvfp4g16a4"), ("SDW", "nvfp4g16a4")],
            &[],
        );
        bindings.optional_ports.insert("inject".into(), false);
        bindings
            .optional_ports
            .insert("tier_down".into(), tier_down_present);

        let mono = monomorphize_entry(
            &checked,
            "routed_output",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize routed_output");
        let lifted = lift_monomorphized_entry(&mono).expect("lift routed_output");
        let (target, caps) = target_cuda_sm86();
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered_ir, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule routed_output");

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|s| match s {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let scratch_decls: Vec<_> = lowered_ir
            .program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let kernel_refs = collect_kernel_refs(&lowered_ir.program, &kernels);
        let smem_cap = target.limits().max_smem_bytes_per_cta;
        let ws = plan_program_scratch_workspace_with_smem_cap(
            &lowered_ir.program,
            artifact.dag_scratch_plans(),
            &kernels,
            &scratch_decls,
            &HashSet::new(),
            &kernel_refs,
            smem_cap,
            target.capabilities().storage.workgroup_16bit,
        )
        .expect("plan_program_scratch_workspace_with_smem_cap");

        // Concrete Qwen4 M=1 extents: M=1, H=2048, SN=1, E=256, K=8, F=512, S=512, TR=8
        let mut param_dims: Vec<Vec<i64>> = vec![
            vec![1, 1, 2048],     // residual
            vec![1, 8, 512],      // expert_product
            vec![1, 512],         // shared_product
            vec![1, 8],           // sources
            vec![1, 8],           // scores
            vec![1],              // coefficient
            vec![256, 2048, 512], // expert_down
        ];
        if tier_down_present {
            param_dims.push(vec![8, 2048, 512]); // tier_down
        }
        param_dims.push(vec![2048, 512]); // shared_down
        param_dims.push(vec![1, 1, 2048]); // out
        let mut ext_map: HashMap<(seismic_loop_ir::TensorId, usize), i64> = HashMap::new();
        let non_scratch: Vec<_> = lowered_ir
            .program
            .tensors
            .iter()
            .filter(|d| d.role != TensorRole::Scratch)
            .collect();
        assert_eq!(non_scratch.len(), param_dims.len());
        for (decl, dims) in non_scratch.iter().zip(param_dims.iter()) {
            for (ax, &val) in dims.iter().enumerate() {
                ext_map.insert((decl.id, ax), val);
            }
        }
        let mut param_map: HashMap<seismic_loop_ir::ValId, i64> = HashMap::new();
        let dim_vals = [1i64, 2048, 1, 256, 8, 512, 512, 8]; // M, H, SN, E, K, F, S, TR
        let scalar_params: Vec<_> = lowered_ir
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .collect();
        for (vid, &val) in scalar_params.iter().zip(dim_vals.iter()) {
            param_map.insert(*vid, val);
        }

        let total_bytes = eval_sym(&ws.total_workspace_bytes, &ext_map, &param_map);
        assert!(
            total_bytes <= 256 * 1024,
            "routed_output (tier_down={tier_down_present}) sm_86 M=1 workspace must be <= 256 KiB (was 32/64 MiB), got {total_bytes} B ({:.2} KiB)",
            total_bytes as f64 / 1024.0
        );
        assert_eq!(
            total_bytes,
            36 * 1024,
            "routed_output (tier_down={tier_down_present}) sm_86 M=1 workspace should be exact 36 KiB (32 KiB published + 4 KiB shared)"
        );

        // Verify PTX codegen with the workspace plan succeeds for every launch.
        let mut ctx = build_lowering_ctx(
            &lowered_ir.program,
            caps.clone(),
            lifted.program.precision.clone(),
            target.limits().supports_in_dispatch_host_poll,
        );
        let direct_abi = ctx.abi.direct_launch_abi();
        let ws_ord = direct_abi.buffer_count;
        for &tid in &ws.dag_global_tensors {
            ctx.abi.tensor_ordinals.insert(tid, ws_ord);
        }
        for alloc in &ws.intra_stage_allocations {
            ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
        }
        for (idx, kernel) in kernels.iter().enumerate() {
            let layout = Some(LaunchScratchBinding::from_workspace_plan(
                idx,
                ws.workspace_allocated.then_some(ws_ord),
                &ws,
                artifact.dag_scratch_plans(),
                None,
            ));
            let mut abi = direct_abi;
            if ws.workspace_allocated {
                abi.buffer_count += 1;
            }
            let emitter = PtxEmitter::new(
                PtxTarget::from_sm_code(86),
                &format!("routed_output_td{tier_down_present}_k{idx}"),
                abi,
            );
            lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, layout)
                .unwrap_or_else(|e| {
                    panic!("PTX lower routed_output (tier_down={tier_down_present}) k{idx}: {e}")
                });
            emitter.try_finish().unwrap_or_else(|e| {
                panic!("PTX finish routed_output (tier_down={tier_down_present}) k{idx}: {e}")
            });
        }
    }

    // 2. CPU numerical parity witness on `routed_output` (tier_down=false and true)
    //    exercising Absent (-1), Bank (r >= 0), and Tier (-2 - t) slots across
    //    multiple rows, streams, choices, and hidden cols.
    for tier_down_present in [false, true] {
        let mut bindings = default_bindings(
            &checked,
            "routed_output",
            false,
            &[("A", "f32"), ("EDW", "f32"), ("SDW", "f32")],
            &[],
        );
        bindings.optional_ports.insert("inject".into(), false);
        bindings
            .optional_ports
            .insert("tier_down".into(), tier_down_present);

        let mono = monomorphize_entry(
            &checked,
            "routed_output",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize routed_output cpu");
        let lifted = lift_monomorphized_entry(&mono).expect("lift routed_output cpu");
        let (target, caps) = target_cpu();
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered_ir, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule routed_output cpu");

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|s| match s {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let scratch_decls: Vec<_> = lowered_ir
            .program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let kernel_refs = collect_kernel_refs(&lowered_ir.program, &kernels);
        let smem_cap = target.limits().max_smem_bytes_per_cta;
        let ws = plan_program_scratch_workspace_with_smem_cap(
            &lowered_ir.program,
            artifact.dag_scratch_plans(),
            &kernels,
            &scratch_decls,
            &HashSet::new(),
            &kernel_refs,
            smem_cap,
            target.capabilities().storage.workgroup_16bit,
        )
        .expect("plan cpu workspace");

        let (m, h, sn, e, k_choices, f_dim, s_dim, tr) = (2usize, 16, 2, 4, 4, 8, 6, 2);
        let residual: Vec<f32> = (0..m * sn * h)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let expert_product: Vec<f32> = (0..m * k_choices * f_dim)
            .map(|i| ((i as f32) * 0.27 + 0.1).cos() * 0.4)
            .collect();
        let shared_product: Vec<f32> = (0..m * s_dim)
            .map(|i| ((i as f32) * 0.31 - 0.2).sin() * 0.3)
            .collect();
        // Mix of Absent (-1), Bank(0..E-1), and Tier(-2 - t for t in 0..TR).
        let sources: Vec<i32> = vec![
            0, -1, -2, 3, // row 0: Bank(0), Absent, Tier(0), Bank(3)
            -3, 1, 2, -1, // row 1: Tier(1), Bank(1), Bank(2), Absent
        ];
        let scores: Vec<f32> = vec![0.4, 0.25, 0.2, 0.15, 0.35, 0.3, 0.2, 0.15];
        let coefficient: Vec<f32> = vec![0.6, 0.8];
        let expert_down: Vec<f32> = (0..e * h * f_dim)
            .map(|i| ((i as f32) * 0.19).sin() * 0.25)
            .collect();
        let tier_down: Vec<f32> = (0..tr * h * f_dim)
            .map(|i| ((i as f32) * 0.23 + 0.5).cos() * 0.25)
            .collect();
        let shared_down: Vec<f32> = (0..h * s_dim)
            .map(|i| ((i as f32) * 0.17 - 0.3).sin() * 0.25)
            .collect();
        let out_init = vec![0.0f32; m * sn * h];

        // Exact mathematical reference.
        let mut expected = vec![0.0f32; m * sn * h];
        for row in 0..m {
            for col in 0..h {
                let mut selected = 0.0f32;
                for ch in 0..k_choices {
                    let src_code = sources[row * k_choices + ch];
                    let contrib = if src_code == -1 {
                        0.0
                    } else if src_code >= 0 {
                        let r = src_code as usize;
                        (0..f_dim)
                            .map(|f| {
                                expert_product[(row * k_choices + ch) * f_dim + f]
                                    * expert_down[(r * h + col) * f_dim + f]
                            })
                            .sum::<f32>()
                    } else if tier_down_present {
                        let t = (-2 - src_code) as usize;
                        (0..f_dim)
                            .map(|f| {
                                expert_product[(row * k_choices + ch) * f_dim + f]
                                    * tier_down[(t * h + col) * f_dim + f]
                            })
                            .sum::<f32>()
                    } else {
                        0.0
                    };
                    selected += scores[row * k_choices + ch] * contrib;
                }
                let shared_dot: f32 = (0..s_dim)
                    .map(|f| shared_product[row * s_dim + f] * shared_down[col * s_dim + f])
                    .sum();
                let shared_val = shared_dot * coefficient[row];
                for s in 0..sn {
                    let idx = (row * sn + s) * h + col;
                    expected[idx] = residual[idx] + selected + shared_val;
                }
            }
        }

        // Build LoweringContext + CpuExecMemory + params matching `build_lowering_ctx`.
        let mut ctx = build_lowering_ctx(
            &lowered_ir.program,
            caps.clone(),
            lifted.program.precision.clone(),
            target.limits().supports_in_dispatch_host_poll,
        );
        let ws_ord = lowered_ir
            .program
            .tensors
            .iter()
            .filter(|d| d.role != TensorRole::Scratch)
            .count();
        for &tid in &ws.dag_global_tensors {
            ctx.abi.tensor_ordinals.insert(tid, ws_ord);
        }
        for alloc in &ws.intra_stage_allocations {
            ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
        }

        let mut param_dims: Vec<Vec<i64>> = vec![
            vec![m as i64, sn as i64, h as i64],
            vec![m as i64, k_choices as i64, f_dim as i64],
            vec![m as i64, s_dim as i64],
            vec![m as i64, k_choices as i64],
            vec![m as i64, k_choices as i64],
            vec![m as i64],
            vec![e as i64, h as i64, f_dim as i64],
        ];
        if tier_down_present {
            param_dims.push(vec![tr as i64, h as i64, f_dim as i64]);
        }
        param_dims.push(vec![h as i64, s_dim as i64]);
        param_dims.push(vec![m as i64, sn as i64, h as i64]);

        let mut ext_map: HashMap<(seismic_loop_ir::TensorId, usize), i64> = HashMap::new();
        let non_scratch: Vec<_> = lowered_ir
            .program
            .tensors
            .iter()
            .filter(|d| d.role != TensorRole::Scratch)
            .collect();
        for (decl, dims) in non_scratch.iter().zip(param_dims.iter()) {
            for (ax, &val) in dims.iter().enumerate() {
                ext_map.insert((decl.id, ax), val);
            }
        }
        let dim_vals = [
            m as i64,
            h as i64,
            sn as i64,
            e as i64,
            k_choices as i64,
            f_dim as i64,
            s_dim as i64,
            tr as i64,
        ];
        let mut param_map: HashMap<seismic_loop_ir::ValId, i64> = HashMap::new();
        let scalar_params: Vec<_> = lowered_ir
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .collect();
        for (vid, &val) in scalar_params.iter().zip(dim_vals.iter()) {
            param_map.insert(*vid, val);
        }
        // Also populate scratch tensor extents for extent_params words.
        for decl in &lowered_ir.program.tensors {
            if decl.role == TensorRole::Scratch {
                for (ax, ext_expr) in decl.view.extents.iter().enumerate() {
                    let v = eval_sym(ext_expr, &ext_map, &param_map);
                    ext_map.insert((decl.id, ax), v);
                }
            }
        }

        let mut u32_params: HashMap<usize, u32> = HashMap::new();
        for (&(tid, ax), &word) in &ctx.abi.extent_params {
            u32_params.insert(word, ext_map[&(tid, ax)] as u32);
        }
        for (&vid, &word) in &ctx.abi.param_words {
            u32_params.insert(word, param_map[&vid] as u32);
        }

        let ws_bytes = eval_sym(&ws.total_workspace_bytes, &ext_map, &param_map).max(0) as usize;
        let to_bytes = |xs: &[f32]| -> Vec<u8> {
            xs.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let to_i32_bytes = |xs: &[i32]| -> Vec<u8> {
            xs.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let mut mem = CpuExecMemory::new();
        let mut buffers: Vec<Vec<u8>> = vec![
            to_bytes(&residual),
            to_bytes(&expert_product),
            to_bytes(&shared_product),
            to_i32_bytes(&sources),
            to_bytes(&scores),
            to_bytes(&coefficient),
            to_bytes(&expert_down),
        ];
        if tier_down_present {
            buffers.push(to_bytes(&tier_down));
        }
        buffers.push(to_bytes(&shared_down));
        let out_ord = buffers.len();
        buffers.push(to_bytes(&out_init));
        assert_eq!(buffers.len(), ws_ord);
        for (ord, buf) in buffers.into_iter().enumerate() {
            mem.set_bytes(ord, buf);
        }
        if ws.workspace_allocated {
            mem.set_bytes(ws_ord, vec![0u8; ws_bytes.max(256)]);
        }

        for (idx, kernel) in kernels.iter().enumerate() {
            let layout = Some(LaunchScratchBinding::from_workspace_plan(
                idx,
                ws.workspace_allocated.then_some(ws_ord),
                &ws,
                artifact.dag_scratch_plans(),
                None,
            ));
            let emitter =
                CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("routed_output_cpu_k{idx}"));
            lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, layout)
                .unwrap_or_else(|e| {
                    panic!("CPU lower routed_output (tier_down={tier_down_present}) k{idx}: {e}")
                });
            let [gx, gy, gz] = match kernel.grid() {
                DispatchGrid::Direct([x, y, z]) => [
                    eval_sym(x, &ext_map, &param_map).max(1) as u32,
                    eval_sym(y, &ext_map, &param_map).max(1) as u32,
                    eval_sym(z, &ext_map, &param_map).max(1) as u32,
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
                                ctaid: [cx, cy, cz],
                                tid_base: tid,
                                ..Default::default()
                            };
                            emitter.execute(&mut mem, &params).unwrap_or_else(|e| {
                                panic!(
                                    "CPU execute routed_output (tier_down={tier_down_present}) k{idx}: {e}"
                                )
                            });
                            tid += 4;
                        }
                    }
                }
            }
        }

        let got_bytes = mem.bytes(out_ord).expect("out buffer");
        let got: Vec<f32> = got_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got.len(), expected.len());
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-5,
            "CPU numerical parity failed for routed_output (tier_down={tier_down_present}): max_abs_err={max_err}"
        );
    }
}

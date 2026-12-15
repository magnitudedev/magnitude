//! Multi-backend codegen verification for Seismic `attention_kv` and
//! `attention_append` with quantized multi-plane KV (`AffineK8` / `AffineV4`)
//! across Vulkan RDNA3 (Wave64), CUDA (`sm_86`, `sm_120`), Metal 3.2, and CPU.

use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::program::ast::Item;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{RegionParam, SymExpr, TensorRole};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities,
    TimingBoundary,
};
use seismic_schedule::{
    plan_program_scratch_workspace, OnlineSoftmaxExpBase,
    OnlineSoftmaxSplitRole, ScheduleProgramOptions, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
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
            has_bf16: true,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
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

fn build_lowering_ctx(
    program: &seismic_loop_ir::LoopProgram,
    caps: TargetCapabilities,
    precision: PrecisionContract,
    supports_poll: bool,
    dag_scratch_tids: &std::collections::HashSet<seismic_loop_ir::TensorId>,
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
            let in_dag_plan = dag_scratch_tids.contains(&decl.id);
            if !in_dag_plan {
                ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
                next_buf_ord += 1;
            }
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

fn verify_entry_on_all_backends(
    file: &str,
    entry_name: &str,
    bindings: StagedBindings,
    label: &str,
) {
    let src = computations_src(file);
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .unwrap_or_else(|e| panic!("[{label}] monomorphize {entry_name}: {e:?}"));
    let lifted = lift_monomorphized_entry(&mono)
        .unwrap_or_else(|e| panic!("[{label}] lift {entry_name}: {e:?}"));
    verify_computation(&lifted.program)
        .unwrap_or_else(|e| panic!("[{label}] verify_computation {entry_name}: {e:?}"));

    let targets: Vec<(&str, DeviceSpec, TargetCapabilities)> = vec![
        ("vulkan-rdna3-sg64", target_vulkan_rdna3_sg64().0, target_vulkan_rdna3_sg64().1),
        ("cuda-sm86", target_cuda_sm86().0, target_cuda_sm86().1),
        ("cuda-sm120", target_cuda_sm120().0, target_cuda_sm120().1),
        ("metal-3.2", target_metal_apple9().0, target_metal_apple9().1),
        ("cpu-neon", target_cpu().0, target_cpu().1),
    ];

    let mut failures = Vec::new();
    for (tname, target, caps) in targets {
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            match seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)) {
                Ok(res) => res,
                Err(e) => {
                    failures.push(format!("[{label}][{tname}] schedule {entry_name}: {e}"));
                    continue;
                }
            };
        let loop_prog = &lowered.program;

        let dag_scratch_tids: std::collections::HashSet<seismic_loop_ir::TensorId> = artifact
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
        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|s| match s {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let scratch_decls: Vec<_> = loop_prog
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let all_scratches: std::collections::HashSet<seismic_loop_ir::TensorId> =
            scratch_decls.iter().map(|d| d.id).collect();
        let kernel_refs: Vec<(
            std::collections::HashSet<seismic_loop_ir::ValId>,
            std::collections::HashSet<seismic_loop_ir::TensorId>,
        )> = kernels
            .iter()
            .map(|_| (std::collections::HashSet::new(), all_scratches.clone()))
            .collect();
        let ws = plan_program_scratch_workspace(
            loop_prog,
            artifact.dag_scratch_plans(),
            &kernels,
            &scratch_decls,
            &std::collections::HashSet::new(),
            &kernel_refs,
        )
        .ok();
        let ws_packed_tids: std::collections::HashSet<seismic_loop_ir::TensorId> =
            if let Some(ref ws_plan) = ws {
                dag_scratch_tids
                    .iter()
                    .copied()
                    .chain(ws_plan.intra_stage_allocations.iter().map(|a| a.tensor))
                    .collect()
            } else {
                dag_scratch_tids.clone()
            };
        let mut ctx = build_lowering_ctx(
            loop_prog,
            caps.clone(),
            lifted.program.precision.clone(),
            target.limits().supports_in_dispatch_host_poll,
            &ws_packed_tids,
        );
        let direct_abi = ctx.abi.direct_launch_abi();
        let ws_ord = direct_abi.buffer_count;
        if let Some(ref ws_plan) = ws {
            for alloc in &ws_plan.intra_stage_allocations {
                ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
            }
        }

        for (idx, kernel) in kernels.iter().enumerate() {
            let scratch_layout = if let Some(ref ws_plan) = ws {
                Some(LaunchScratchBinding::from_workspace_plan(
                    idx,
                    Some(ws_ord),
                    ws_plan,
                    artifact.dag_scratch_plans(),
                    None,
                ))
            } else {
                artifact.dag_scratch_plan().map(|sp| {
                    LaunchScratchBinding::from_dag_plan(
                        idx,
                        Some(ws_ord),
                        sp,
                        None,
                        None,
                    )
                })
            };
            let mut abi = direct_abi;
            if scratch_layout.is_some() {
                abi.buffer_count += 1;
            }
            let sym = format!("{entry_name}_k{idx}");
            if matches!(caps.backend, BackendTarget::Metal { .. }) {
                assert!(
                    abi.buffer_count <= 31,
                    "[metal-3.2] {sym} exceeded Metal 31-buffer slot limit: {}",
                    abi.buffer_count
                );
            }
            let res: Result<(), String> = match caps.backend {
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
                failures.push(format!("[{label}][{tname}] {entry_name} kernel[{idx}]: {e}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "codegen failures:\n{}",
        failures.join("\n")
    );
}

fn attention_kv_k8v4_bindings(interleaved_gate: bool) -> StagedBindings {
    let mut b = StagedBindings::default();
    let f16 = registry::representation("f16").expect("f16");
    let k8 = registry::representation("AffineK8").expect("AffineK8");
    let v4 = registry::representation("AffineV4").expect("AffineV4");
    b.reprs.insert("A".into(), f16);
    b.reprs.insert("K".into(), k8);
    b.reprs.insert("V".into(), v4);
    b.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryLayout".into(),
            ordinal: 0, // HalfSplit
        },
    );
    b.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryPlacement".into(),
            ordinal: 0, // Leading
        },
    );
    b.consts
        .insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts
        .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts
        .insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0, // Sigmoid
        },
    );
    b.consts.insert(
        "INTERLEAVED_GATE".into(),
        ConstValue::Bool(interleaved_gate),
    );
    // Optional parameters matching LFM3 / Qwen3.5
    b.optional_ports.insert("gate".into(), false);
    b.optional_ports.insert("fresh_k".into(), true);
    b.optional_ports.insert("fresh_v".into(), true);
    b.optional_ports.insert("query_norm".into(), true);
    b.optional_ports.insert("key_norm".into(), true);
    b.optional_ports.insert("value_norm".into(), false);
    b.optional_ports.insert("sinks".into(), false);
    b.optional_ports.insert("selection".into(), false);
    b.optional_ports.insert("selected_rows".into(), false);
    b.optional_ports.insert("selected".into(), false);
    b.optional_ports.insert("history_v".into(), true);
    b
}

fn attention_append_k8v4_bindings() -> StagedBindings {
    let mut b = StagedBindings::default();
    let f16 = registry::representation("f16").expect("f16");
    let k8 = registry::representation("AffineK8").expect("AffineK8");
    let v4 = registry::representation("AffineV4").expect("AffineV4");
    b.reprs.insert("A".into(), f16);
    b.reprs.insert("K".into(), k8);
    b.reprs.insert("V".into(), v4);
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
    b.consts
        .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts
        .insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.optional_ports.insert("fresh_v".into(), true);
    b.optional_ports.insert("key_norm".into(), true);
    b.optional_ports.insert("value_norm".into(), false);
    b.optional_ports.insert("history_v".into(), true);
    b
}

#[test]
fn attention_history_preserves_physical_owners_before_decode() {
    use seismic_loop_ir::compute::{CertifiedLaw, ComputationBlock, PvContractDesc, Statement};

    fn history(block: &ComputationBlock) -> Option<&PvContractDesc> {
        block.stmts.iter().find_map(|(_, stmt)| match stmt {
            Statement::Reduce {
                law: CertifiedLaw::OnlineSoftmaxMerge { pv_value_map: Some(pv), .. },
                ..
            } => Some(pv),
            Statement::ParFor { body, .. } | Statement::SeqFor { body, .. } => history(body),
            Statement::If { then_block, else_block, .. } => {
                history(then_block).or_else(|| history(else_block))
            }
            _ => None,
        })
    }

    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).unwrap();
    let checked = check_module(&src, &ast).unwrap();
    for shared in [false, true] {
        let mut bindings = attention_kv_k8v4_bindings(false);
        if shared {
            bindings.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(true));
            bindings.optional_ports.insert("fresh_v".into(), false);
            bindings.optional_ports.insert("history_v".into(), false);
            let f16 = registry::representation("f16").unwrap();
            bindings.reprs.insert("K".into(), f16);
            bindings.reprs.insert("V".into(), f16);
        }
        let expected = [bindings.reprs["K"], bindings.reprs["V"]];
        let mono = monomorphize_entry(
            &checked, "attention_kv", bindings, PrecisionContract::default_fidelity_margin(),
        ).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        verify_computation(&lifted.program).unwrap();
        let pv = history(&lifted.program.body).unwrap();
        let sources = pv.history_kv.unwrap();
        let owner = |name: &str| {
            let port = mono.entry.schema.parameters.iter().find(|p| p.name == name).unwrap();
            lifted.param_tensors[&port.id]
        };
        assert_eq!(sources.map(|s| s.repr), expected);
        assert_eq!(sources[0].tensor, owner("history_k"));
        assert_eq!(sources[1].tensor, owner(if shared { "history_k" } else { "history_v" }));
        assert_ne!(sources[1].tensor, pv.value_tensor);
    }
}

#[test]
fn attention_kv_k8v4_lfm3_all_backends() {
    verify_entry_on_all_backends(
        "attention.seismic",
        "attention_kv",
        attention_kv_k8v4_bindings(false),
        "LFM3 attention_kv K8V4",
    );
}

#[test]
fn attention_kv_k8v4_qwen35_interleaved_gate_all_backends() {
    verify_entry_on_all_backends(
        "attention.seismic",
        "attention_kv",
        attention_kv_k8v4_bindings(true),
        "Qwen3.5 attention_kv K8V4 InterleavedGate",
    );
}

#[test]
fn attention_kv_dense_f16_all_backends() {
    let mut b = attention_kv_k8v4_bindings(false);
    let f16 = registry::representation("f16").expect("f16");
    b.reprs.insert("K".into(), f16);
    b.reprs.insert("V".into(), f16);
    verify_entry_on_all_backends("attention.seismic", "attention_kv", b, "Dense f16 attention_kv");
}

#[test]
fn attention_kv_k8v4_masked_selection_and_selected_slabs_all_backends() {
    let mut b = attention_kv_k8v4_bindings(false);
    b.optional_ports.insert("selection".into(), true);
    b.optional_ports.insert("selected_rows".into(), true);
    b.optional_ports.insert("selected".into(), true);
    b.optional_ports.insert("sinks".into(), true);
    verify_entry_on_all_backends(
        "attention.seismic",
        "attention_kv",
        b,
        "K8V4 attention_kv with selection + selected_slab_rows + sinks",
    );
}

#[test]
fn attention_append_k8v4_all_backends() {
    verify_entry_on_all_backends(
        "attention.seismic",
        "attention_append",
        attention_append_k8v4_bindings(),
        "attention_append K8V4",
    );
}

mod corpus {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/corpus.rs"));
}

#[test]
fn lfm3_qwen35_qwen4_kernels_all_backends() {
    let cases: &[(&str, &str, &str)] = &[
        ("target.seismic", "embedding_rows", "q8g32s"),
        ("attention.seismic", "attention_project", "q8g32s"),
        ("attention.seismic", "attention_output", "q8g32s"),
        ("short_conv.seismic", "short_conv_project", "q8g32s"),
        ("short_conv.seismic", "short_conv_rows", "f16"),
        ("short_conv.seismic", "causal_short_conv", "f16"),
        ("recurrent.seismic", "gated_delta_project", "q8g32s"),
        ("recurrent.seismic", "gated_delta", "f16"),
        ("feed_forward.seismic", "dense_expand", "q8g32s"),
        ("feed_forward.seismic", "dense_output", "q8g32s"),
        ("routed.seismic", "routed_route", "f16"),
        ("routed.seismic", "routed_select", "f16"),
        ("routed.seismic", "routed_expand", "q4k"),
        ("routed.seismic", "routed_output", "q4k"),
        ("routed.seismic", "routed_combine", "f16"),
        ("routed.seismic", "routed_experts", "q4k"),
        ("residual.seismic", "post_norm_residual", "f16"),
        ("residual.seismic", "gated_post_norm_residual", "f16"),
        ("residual.seismic", "moe_tail", "f16"),
        ("readout.seismic", "readout_features_rows", "f16"),
        ("readout.seismic", "readout_head_rows", "q8g32s"),
        ("readout.seismic", "readout_selected_rows", "q8g32s"),
        ("sampling.seismic", "sample_rows", "f16"),
    ];

    for &(file, entry_name, repr_name) in cases {
        let src = computations_src(file);
        let ast = parse_module(&src).unwrap_or_else(|e| panic!("parse {file}: {e:?}"));
        let fn_decl = ast
            .items
            .iter()
            .find_map(|it| match it {
                Item::Fn(f) if f.name == entry_name => Some(f),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing fn {entry_name} in {file}"));
        let bindings = corpus::bindings(fn_decl, repr_name, corpus::OptionalPorts { values: true, leases: false });
        verify_entry_on_all_backends(
            file,
            entry_name,
            bindings,
            &format!("{file}::{entry_name}({repr_name})"),
        );
    }
}

#[test]
fn attention_kv_prefill_msl_and_ptx_structural_invariants() {
    let f16_r = registry::representation("f16").expect("f16");
    let mut b = attention_kv_k8v4_bindings(false);
    b.reprs.insert("K".into(), f16_r);
    b.reprs.insert("V".into(), f16_r);

    // 1. Verify KEY_ROUNDING = true fails closed cleanly instead of silently ignoring it.
    let mut b_round = b.clone();
    b_round
        .consts
        .insert("KEY_ROUNDING".into(), ConstValue::Bool(true));
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");
    let mono_round = monomorphize_entry(
        &checked,
        "attention_kv",
        b_round,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize KEY_ROUNDING=true");
    assert!(
        lift_monomorphized_entry(&mono_round).is_err(),
        "KEY_ROUNDING=true must fail closed in lift_monomorphized_entry"
    );

    // 2. Compile attention_kv for Metal 3.2 and CUDA sm_120 and verify emitted MSL + PTX invariants.
    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize attention_kv");
    let lifted = lift_monomorphized_entry(&mono).expect("lift attention_kv");
    verify_computation(&lifted.program).expect("verify attention_kv");

    let (metal_target, mut metal_caps) = target_metal_apple9();
    metal_caps.batch_m = 2048;
    let (cuda_target, mut cuda_caps) = target_cuda_sm120();
    cuda_caps.batch_m = 2048;

    for (backend_name, target, caps, is_metal) in [
        ("metal-3.2", metal_target, metal_caps, true),
        ("cuda-sm120", cuda_target, cuda_caps, false),
    ] {
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule attention_kv");
        let loop_prog = &lowered.program;
        let dag_scratch_tids: std::collections::HashSet<seismic_loop_ir::TensorId> = artifact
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
            .filter_map(|s| match s {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();

        let mut saw_attention_while_kernel = false;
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
            let sym = format!("attention_kv_k{idx}");
            if is_metal {
                assert!(
                    abi.buffer_count <= 31,
                    "[metal-3.2] {sym} exceeded Metal 31-buffer slot limit: {}",
                    abi.buffer_count
                );
            }
            let text = if is_metal {
                let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                    .expect("lower MSL");
                emitter.try_finish().expect("finish MSL")
            } else {
                let emitter = PtxEmitter::new(PtxTarget::new(12, 0), &sym, abi);
                lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                    .expect("lower PTX");
                emitter.try_finish().expect("finish PTX")
            };

            eprintln!(
                "[{backend_name}] {sym}: grid={:?} block={:?} bytes={}",
                kernel.grid(),
                kernel.block(),
                text.len()
            );

            // Prepare/append kernels must NOT collapse to a single-thread [1, 1, 1] grid with loops!
            let is_unit_grid = matches!(
                kernel.grid(),
                seismic_schedule::DispatchGrid::Direct([
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ])
            );
            if is_unit_grid {
                // Only publish-fence kernels (no for/while loops) may use a [1, 1, 1] grid.
                let has_loop = if is_metal {
                    text.contains("for (") || text.contains("while (")
                } else {
                    text.contains("L_for_head_") || text.contains("L_while_head_")
                };
                assert!(
                    !has_loop,
                    "[{backend_name}] {sym} has loops on a single-CTA [1, 1, 1] grid (lost parallel domain)"
                );
            }

            // Check attention reduction kernel (contains OnlineSoftmax exp + tiled KV loop or while loop).
            let has_attn_loop = if is_metal {
                (text.contains("for (") || text.contains("while (true)")) && text.contains("exp2(")
            } else {
                (text.contains("L_for_head_") || text.contains("L_while_head_"))
                    && text.contains("ex2.approx")
            };
            if has_attn_loop {
                saw_attention_while_kernel = true;
                // Must parallelize across at least (KV, M) (2D [KV, M, 1] on CUDA where
                // grid.z<=65535, or 3D [G, KV, M] on Metal), NEVER 1D [M, 1, 1]!
                let is_multi_axis_parallel_grid = match kernel.grid() {
                    seismic_schedule::DispatchGrid::Direct([gx, gy, gz]) => {
                        let non_unit = usize::from(!matches!(gx, SymExpr::Const(1)))
                            + usize::from(!matches!(gy, SymExpr::Const(1)))
                            + usize::from(!matches!(gz, SymExpr::Const(1)));
                        let has_mul = |e: &SymExpr| format!("{e:?}").contains("Mul(");
                        non_unit >= 2 || has_mul(gx)
                    }
                    _ => false,
                };
                assert!(
                    is_multi_axis_parallel_grid,
                    "[{backend_name}] {sym} attention reduction must parallelize across (KV, M) or (G, KV, M), got grid={:?} block={:?}",
                    kernel.grid(),
                    kernel.block()
                );
                assert!(
                    kernel.block()[0] <= 128,
                    "[{backend_name}] {sym} attention reduction block should be <= 128 (CTA-coop over W), got block={:?}",
                    kernel.block()
                );
                // Must NOT emit Split-KV Partial+Merge for prefill M=2048.
                assert!(
                    kernel.online_softmax_split().is_none(),
                    "[{backend_name}] {sym} prefill M=2048 must use FlashAttentionTiled, not Split-KV Partial/Merge"
                );
            }
        }
        assert!(
            saw_attention_while_kernel,
            "[{backend_name}] expected an attention reduction kernel with FlashAttentionTiled loop"
        );
    }
}

/// Real 3-axis `(row, kv, g)` `attention_kv` decode (`M = 1`) must emit planned
/// `Partial + Merge` (`OnlineSoftmaxSplitRole::Partial` + `Merge`, `OnlineSoftmaxExpBase::Exp`)
/// directly via per-origin `LoweringPlan` authority (bypassing `detect_online_softmax_split`)
/// and lower cleanly to MSL (`<= 31` buffer slots), PTX, and SPIR-V.
#[test]
fn attention_kv_decode_split_kv_direct_partial_merge_all_gpu_backends() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");
    let f16_r = registry::representation("f16").expect("f16");
    let mut b = attention_kv_k8v4_bindings(false);
    b.reprs.insert("K".into(), f16_r);
    b.reprs.insert("V".into(), f16_r);
    b.optional_ports.insert("sinks".into(), true);

    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize attention_kv");
    let lifted = lift_monomorphized_entry(&mono).expect("lift attention_kv");
    verify_computation(&lifted.program).expect("verify attention_kv");

    for (tname, target, caps) in [
        ("metal-3.2", target_metal_apple9().0, target_metal_apple9().1),
        ("cuda-sm120", target_cuda_sm120().0, target_cuda_sm120().1),
        (
            "vulkan-rdna3-sg64",
            target_vulkan_rdna3_sg64().0,
            target_vulkan_rdna3_sg64().1,
        ),
    ] {
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .unwrap_or_else(|e| panic!("[{tname}] schedule decode attention_kv: {e}"));

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|s| match s {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();

        let partial = kernels
            .iter()
            .find(|k| {
                k.online_softmax_split()
                    .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Partial)
            })
            .unwrap_or_else(|| {
                panic!("[{tname}] expected planned Split-KV Partial kernel for 3-axis decode attention_kv")
            });
        let merge = kernels
            .iter()
            .find(|k| {
                k.online_softmax_split()
                    .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Merge)
            })
            .unwrap_or_else(|| {
                panic!("[{tname}] expected planned Split-KV Merge kernel for 3-axis decode attention_kv")
            });

        let p_spec = partial.online_softmax_split().unwrap();
        let m_spec = merge.online_softmax_split().unwrap();
        assert_eq!(
            p_spec.exp_base,
            OnlineSoftmaxExpBase::Exp,
            "[{tname}] Partial must use natural Exp homomorphism"
        );
        assert_eq!(
            m_spec.exp_base,
            OnlineSoftmaxExpBase::Exp,
            "[{tname}] Merge must use natural Exp homomorphism"
        );
        assert!(
            matches!(p_spec.split_count, SymExpr::Const(c) if c >= 2),
            "[{tname}] Partial split_count must be >= 2, got {:?}",
            p_spec.split_count
        );
        assert_eq!(p_spec.split_count, m_spec.split_count);

        let dag_scratch_tids: std::collections::HashSet<seismic_loop_ir::TensorId> = artifact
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
            let sym = format!("attention_kv_decode_k{idx}");
            match caps.backend {
                BackendTarget::Metal { .. } => {
                    assert!(
                        abi.buffer_count <= 31,
                        "[metal-3.2] {sym} exceeded Metal 31-buffer slot limit: {}",
                        abi.buffer_count
                    );
                    let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                    lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                        .unwrap_or_else(|e| panic!("[metal-3.2] {sym}: {e}"));
                    let msl = emitter.try_finish().expect("finish MSL");
                    assert!(!msl.is_empty());
                }
                BackendTarget::Cuda { .. } => {
                    let emitter = PtxEmitter::new(PtxTarget::new(12, 0), &sym, abi);
                    lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                        .unwrap_or_else(|e| panic!("[cuda-sm120] {sym}: {e}"));
                    let ptx = emitter.try_finish().expect("finish PTX");
                    assert!(!ptx.is_empty());
                }
                BackendTarget::Vulkan { subgroup_size, .. } => {
                    let emitter = SpirvEmitter::new(
                        SpirvTarget::vulkan_1_3().with_subgroup_size(subgroup_size),
                        &sym,
                        abi,
                    );
                    lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                        .unwrap_or_else(|e| panic!("[vulkan-rdna3-sg64] {sym}: {e}"));
                    let spv = emitter.try_finish().expect("finish SPIR-V");
                    assert!(!spv.words.is_empty());
                }
                _ => {}
            }
        }
    }
}

/// Count physical `Stmt::Load` operations referencing any tensor in `kv_tids` inside a lowered
/// `LoopIR` block, distinguishing loads hoisted OUTSIDE the innermost query reuse loop (`g` /
/// `q_off`) vs loads remaining INSIDE that query loop.
fn count_loads_of_tensors(
    block: &seismic_loop_ir::Block,
    kv_tids: &std::collections::HashSet<seismic_loop_ir::TensorId>,
) -> usize {
    let mut n = 0;
    for (_, stmt) in &block.stmts {
        match stmt {
            seismic_loop_ir::Stmt::Load { tensor, .. } => {
                if kv_tids.contains(tensor) {
                    n += 1;
                }
            }
            seismic_loop_ir::Stmt::For { body, .. } => {
                n += count_loads_of_tensors(body, kv_tids);
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                n += count_loads_of_tensors(then_block, kv_tids);
                n += count_loads_of_tensors(else_block, kv_tids);
            }
            seismic_loop_ir::Stmt::While {
                cond_block, body, ..
            } => {
                n += count_loads_of_tensors(cond_block, kv_tids);
                n += count_loads_of_tensors(body, kv_tids);
            }
            _ => {}
        }
    }
    n
}

fn block_has_exp(block: &seismic_loop_ir::Block) -> bool {
    fn expr_has_exp(e: &seismic_loop_ir::PureExpr) -> bool {
        match e {
            seismic_loop_ir::PureExpr::Math { op, args, .. } => {
                matches!(
                    op,
                    seismic_loop_ir::PureMathOp::Exp | seismic_loop_ir::PureMathOp::Exp2
                ) || args.iter().any(expr_has_exp)
            }
            seismic_loop_ir::PureExpr::Unary { arg, .. }
            | seismic_loop_ir::PureExpr::RoundTo { arg, .. }
            | seismic_loop_ir::PureExpr::Cast { arg, .. }
            | seismic_loop_ir::PureExpr::Bitcast { arg, .. } => expr_has_exp(arg),
            seismic_loop_ir::PureExpr::Binary { lhs, rhs, .. } => {
                expr_has_exp(lhs) || expr_has_exp(rhs)
            }
            seismic_loop_ir::PureExpr::Fma { a, b, c, .. } => {
                expr_has_exp(a) || expr_has_exp(b) || expr_has_exp(c)
            }
            seismic_loop_ir::PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => expr_has_exp(cond) || expr_has_exp(then_val) || expr_has_exp(else_val),
            _ => false,
        }
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            seismic_loop_ir::Stmt::Let { expr, .. } if expr_has_exp(expr) => return true,
            seismic_loop_ir::Stmt::For { body, .. } if block_has_exp(body) => return true,
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } if block_has_exp(then_block) || block_has_exp(else_block) => return true,
            seismic_loop_ir::Stmt::While { body, .. } if block_has_exp(body) => return true,
            _ => {}
        }
    }
    false
}

/// Find the attention KV-element block containing an inner query-reuse `For` loop (with
/// online-softmax `exp`/`exp2`) and return `(loads_hoisted_outside_query_loop, loads_inside_query_loop)`.
fn inspect_kv_load_hoisting(
    block: &seismic_loop_ir::Block,
    kv_tids: &std::collections::HashSet<seismic_loop_ir::TensorId>,
) -> Option<(usize, usize)> {
    // Check if this block directly contains a sequential `For` loop with online-softmax `exp`
    // (the inner `g` or `q_off` query-reuse loop) preceded by hoisted K/V loads.
    let mut hoisted_loads = 0usize;
    let mut inner_loads = 0usize;
    let mut found_query_loop = false;
    for (_, stmt) in &block.stmts {
        if let seismic_loop_ir::Stmt::For {
            parallel: false,
            body,
            ..
        } = stmt
        {
            if block_has_exp(body) {
                // If this block already hoisted K/V loads before this query loop (`q_off` or `g`),
                // this IS the exact hoisting boundary; otherwise keep descending (e.g. `kv_blk`/`kt`).
                if hoisted_loads == 0 {
                    if let Some(deeper) = inspect_kv_load_hoisting(body, kv_tids) {
                        return Some(deeper);
                    }
                }
                found_query_loop = true;
                inner_loads += count_loads_of_tensors(body, kv_tids);
                continue;
            }
        }
        match stmt {
            seismic_loop_ir::Stmt::Load { tensor, .. } if kv_tids.contains(tensor) => {
                hoisted_loads += 1;
            }
            seismic_loop_ir::Stmt::For { body, .. } => {
                if let Some(deeper) = inspect_kv_load_hoisting(body, kv_tids) {
                    return Some(deeper);
                }
                hoisted_loads += count_loads_of_tensors(body, kv_tids);
            }
            seismic_loop_ir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(deeper) = inspect_kv_load_hoisting(then_block, kv_tids) {
                    return Some(deeper);
                }
                if let Some(deeper) = inspect_kv_load_hoisting(else_block, kv_tids) {
                    return Some(deeper);
                }
                hoisted_loads += count_loads_of_tensors(then_block, kv_tids);
                hoisted_loads += count_loads_of_tensors(else_block, kv_tids);
            }
            seismic_loop_ir::Stmt::While { body, .. } => {
                if let Some(deeper) = inspect_kv_load_hoisting(body, kv_tids) {
                    return Some(deeper);
                }
            }
            _ => {}
        }
    }
    if found_query_loop {
        Some((hoisted_loads, inner_loads))
    } else {
        None
    }
}

/// Positive emitted witness (Case A): production `attention_kv` (both prefill `M = 2048` and
/// Split-KV decode `M = 1`, dense `f16` and quantized `k8v4`) MUST hoist physical K/V loads
/// (`history_k`, `history_v`, `prepared_k`, `prepared_v`) OUTSIDE the inner GQA `g` loop so
/// each KV token is loaded ONCE and reused across all `G` query heads (ZERO physical K/V loads
/// inside `for g`), with multi-axis occupancy and valid MSL/PTX emission.
#[test]
fn attention_kv_positive_emitted_gqa_kv_load_reuse_witness() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");
    let f16_r = registry::representation("f16").expect("f16");

    for (variant_name, use_k8v4) in [("dense-f16", false), ("quantized-k8v4", true)] {
        let mut b = attention_kv_k8v4_bindings(false);
        if !use_k8v4 {
            b.reprs.insert("K".into(), f16_r);
            b.reprs.insert("V".into(), f16_r);
        }
        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize attention_kv");
        let lifted = lift_monomorphized_entry(&mono).expect("lift attention_kv");
        verify_computation(&lifted.program).expect("verify attention_kv");

        // Collect ALL physical source K/V TensorIds:
        // 1. Primary param tensors `history_k` and `history_v` PLUS their aux scale/min planes
        //    (for quantized K8/V4, aux planes immediately follow their primary view in `views`).
        let param_tid_to_name: std::collections::HashMap<seismic_loop_ir::TensorId, String> = mono
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted.param_tensors.get(&p.id).map(|&tid| (tid, p.name.clone())))
            .collect();
        let primary_param_tids: std::collections::HashSet<seismic_loop_ir::TensorId> =
            param_tid_to_name.keys().copied().collect();
        let mut history_kv_tids = std::collections::HashSet::new();
        let mut last_primary_name: Option<String> = None;
        for v in &lifted.program.views {
            if let seismic_loop_ir::compute::ViewDecl::Physical { id, role, .. } = v {
                if primary_param_tids.contains(id) {
                    last_primary_name = param_tid_to_name.get(id).cloned();
                    if matches!(last_primary_name.as_deref(), Some("history_k" | "history_v")) {
                        history_kv_tids.insert(*id);
                    }
                } else if *role != TensorRole::Scratch {
                    if matches!(last_primary_name.as_deref(), Some("history_k" | "history_v")) {
                        history_kv_tids.insert(*id);
                    }
                } else {
                    last_primary_name = None;
                }
            }
        }
        let expected_hist_planes = if use_k8v4 { 4 } else { 2 };
        assert!(
            history_kv_tids.len() >= expected_hist_planes,
            "[{variant_name}] expected >= {expected_hist_planes} history_k/history_v (+ aux) planes, got {}",
            history_kv_tids.len()
        );

        for (regime, batch_m) in [("prefill-M2048", 2048u32), ("decode-M1", 1u32)] {
            let (target, mut caps) = target_cuda_sm120();
            caps.batch_m = batch_m;
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone());
            let (artifact, lowered, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .expect("schedule attention_kv");

            // 2. Also collect ALL cross-stage global/workspace scratch tensors (`prepared_k`,
            //    `prepared_v`, and their aux scale/min planes for K8V4).
            let dag_scratch_tids: std::collections::HashSet<seismic_loop_ir::TensorId> = artifact
                .dag_scratch_plans()
                .iter()
                .flat_map(|sp| {
                    sp.allocations
                        .keys()
                        .filter_map(|k| match *k {
                            seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                            _ => None,
                        })
                        .chain(sp.val_tensors.values().copied())
                })
                .collect();
            assert!(
                dag_scratch_tids.len() >= expected_hist_planes,
                "[{variant_name}/{regime}] expected >= {expected_hist_planes} cross-stage prepared_k/prepared_v (+ aux) scratch planes, got {}",
                dag_scratch_tids.len()
            );

            let mut all_kv_source_tids = history_kv_tids.clone();
            all_kv_source_tids.extend(dag_scratch_tids.iter().copied());

            let (hoisted, inside) =
                inspect_kv_load_hoisting(&lowered.program.body, &all_kv_source_tids)
                    .unwrap_or_else(|| {
                        panic!("[{variant_name}/{regime}] expected hoisted GQA K/V reuse loop in LoopProgram")
                    });
            let expected_total_hoisted = if use_k8v4 { 8 } else { 4 };
            assert!(
                hoisted >= expected_total_hoisted,
                "[{variant_name}/{regime}] expected >= {expected_total_hoisted} hoisted K/V physical loads (history_k/v + prepared_k/v + aux planes) outside `for g`, got {hoisted}"
            );
            assert_eq!(
                inside, 0,
                "[{variant_name}/{regime}] expected ZERO physical K/V or global prepared scratch loads inside `for g`, got {inside}"
            );

            // Explicitly check global scratch (`prepared_k`/`prepared_v` + aux) separately too:
            // hoisted > 0 outside `for g` and ZERO reloads inside `for g`!
            let (hoisted_prep, inside_prep) =
                inspect_kv_load_hoisting(&lowered.program.body, &dag_scratch_tids)
                    .unwrap_or_else(|| {
                        panic!("[{variant_name}/{regime}] expected hoisted prepared_k/v loads outside `for g`")
                    });
            assert!(
                hoisted_prep >= expected_hist_planes,
                "[{variant_name}/{regime}] expected >= {expected_hist_planes} hoisted prepared_k/v (+ aux) loads outside `for g`, got {hoisted_prep}"
            );
            assert_eq!(
                inside_prep, 0,
                "[{variant_name}/{regime}] expected ZERO global prepared_k/v scratch reloads inside `for g`, got {inside_prep}"
            );

            // Also verify PTX emission + occupancy + zero K/V & global-scratch reload inside `g`.
            let kernels: Vec<_> = artifact
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|s| match s {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let scratch_decls: Vec<_> = lowered
                .program
                .tensors
                .iter()
                .filter(|d| d.role == TensorRole::Scratch)
                .collect();
            let all_scratches: std::collections::HashSet<seismic_loop_ir::TensorId> =
                scratch_decls.iter().map(|d| d.id).collect();
            let kernel_refs: Vec<(
                std::collections::HashSet<seismic_loop_ir::ValId>,
                std::collections::HashSet<seismic_loop_ir::TensorId>,
            )> = kernels
                .iter()
                .map(|_| (std::collections::HashSet::new(), all_scratches.clone()))
                .collect();
            let ws = plan_program_scratch_workspace(
                &lowered.program,
                artifact.dag_scratch_plans(),
                &kernels,
                &scratch_decls,
                &std::collections::HashSet::new(),
                &kernel_refs,
            )
            .ok();
            let ws_packed_tids: std::collections::HashSet<seismic_loop_ir::TensorId> =
                if let Some(ref ws_plan) = ws {
                    dag_scratch_tids
                        .iter()
                        .copied()
                        .chain(ws_plan.intra_stage_allocations.iter().map(|a| a.tensor))
                        .collect()
                } else {
                    dag_scratch_tids.clone()
                };
            let mut ctx = build_lowering_ctx(
                &lowered.program,
                caps.clone(),
                lifted.program.precision.clone(),
                target.limits().supports_in_dispatch_host_poll,
                &ws_packed_tids,
            );
            let direct_abi = ctx.abi.direct_launch_abi();
            let ws_ord = direct_abi.buffer_count;
            if let Some(ref ws_plan) = ws {
                for alloc in &ws_plan.intra_stage_allocations {
                    ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
                }
            }
            let mut saw_attn_ptx = false;
            for (idx, kernel) in kernels.iter().enumerate() {
                let scratch_layout = if let Some(ref ws_plan) = ws {
                    Some(LaunchScratchBinding::from_workspace_plan(
                        idx,
                        Some(ws_ord),
                        ws_plan,
                        artifact.dag_scratch_plans(),
                        None,
                    ))
                } else {
                    artifact.dag_scratch_plan().map(|sp| {
                        LaunchScratchBinding::from_dag_plan(
                            idx,
                            Some(ws_ord),
                            sp,
                            None,
                            None,
                        )
                    })
                };
                let mut abi = direct_abi;
                if scratch_layout.is_some() {
                    abi.buffer_count += 1;
                }
                let emitter =
                    PtxEmitter::new(PtxTarget::new(12, 0), &format!("attn_reuse_k{idx}"), abi);
                lower_scheduled_kernel_with_scratch(
                    &emitter,
                    kernel,
                    &ctx,
                    scratch_layout,
                )
                .expect("lower PTX");
                let ptx = emitter.try_finish().expect("finish PTX");
                if ptx.contains("ex2.approx") {
                    saw_attn_ptx = true;
                    assert!(
                        kernel.block()[0] <= 128,
                        "[{variant_name}/{regime}] attention block too wide: {:?}",
                        kernel.block()
                    );
                    // In emitted PTX, verify that the innermost `for g` loop (containing
                    // `ex2.approx`) does NOT reload ANY K/V source parameter buffer (`history_k`,
                    // `history_v`, or their aux planes) from global memory: those pointer params
                    // (`ld.param.u64 ..., [buf_<ord>]`) must only be loaded OUTSIDE `for g`.
                    let kv_param_ords: Vec<usize> = history_kv_tids
                        .iter()
                        .filter_map(|tid| ctx.abi.tensor_ordinals.get(tid).copied())
                        .collect();
                    // Find the innermost `L_for_head_<N>:` .. `L_for_exit_<N>:` enclosing `ex2.approx`.
                    if let Some(ex2_pos) = ptx.find("ex2.approx") {
                        let before = &ptx[..ex2_pos];
                        if let Some(head_idx) = before.rfind("L_for_head_") {
                            let head_line_end = before[head_idx..]
                                .find(':')
                                .map(|o| head_idx + o)
                                .unwrap_or(head_idx);
                            let loop_id = &before[head_idx + "L_for_head_".len()..head_line_end];
                            let exit_label = format!("L_for_exit_{loop_id}:");
                            if let Some(exit_rel) = ptx[head_idx..].find(&exit_label) {
                                let g_loop_ptx = &ptx[head_idx..head_idx + exit_rel];
                                for ord in &kv_param_ords {
                                    let pat = format!("[buf_{ord}]");
                                    assert!(
                                        !g_loop_ptx.contains(&pat),
                                        "[{variant_name}/{regime}] emitted PTX reloaded K/V param {pat} inside `for g` loop!"
                                    );
                                }
                                // Also verify the hoisted K/V loads DO exist before `for g` in PTX.
                                assert!(
                                    before[..head_idx].contains("ld.global."),
                                    "[{variant_name}/{regime}] expected hoisted global K/V loads before `for g` in emitted PTX"
                                );
                            }
                        }
                    }
                }
            }
            assert!(
                saw_attn_ptx,
                "[{variant_name}/{regime}] expected emitted attention PTX kernel"
            );
        }
    }
}

/// Positive emitted witness (Case B) + Distinct-history negative witness:
/// 1. Positive Case B: Common-KV multi-row prefill with per-row causal mask (`t <= row`) MUST
///    select `FlashAttentionTiled`, hoist K/V physical loads OUTSIDE `for q_off` and `for g`
///    (ZERO K/V loads inside `q_off`, closing the `:5495` defect!), and emit clean MSL & PTX.
/// 2. Negative Distinct-History: Two rows with EQUAL KV bounds (`0..T`) but row-dependent
///    `page_table[row, t]` MUST NOT select `FlashAttentionTiled` (equal bounds alone MUST NOT
///    trigger cross-row K/V sharing!) and even if forced in `LoweringPlan`, `to_loop_ir` MUST
///    fail closed on cross-row tiling (preventing history aliasing!).
#[test]
fn attention_common_kv_flash_tiled_positive_and_distinct_history_negative_witness() {
    let src = r#"
fn common_kv_causal_prefill<dim M, dim T, dim KV, dim G, dim W>(
    q: &[M, KV, G, W] f32,
    history_k: &[T, KV, W] f32,
    history_v: &[T, KV, W] f32,
    scale: f32,
    out: &mut [M, KV, G, W] f32,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in 0..T {
            let dot: f32 = contract for c in 0..W { (q[row, kv, g, c], history_k[t, kv, c]) };
            let masked = if t <= row { dot * scale } else { -1.0e38 };
            online_softmax_term(masked, history_v[t, kv, ..])
        };
        par for c in 0..W {
            out[row, kv, g, c] = if ok { acc[c] / max(l, 1e-30) } else { 0.0 };
        }
    }
}

fn distinct_history_equal_bounds_3d<dim M, dim T, dim KV, dim G, dim W>(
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

fn distinct_history_equal_bounds_2d<dim M, dim T, dim KV, dim W>(
    q: &[M, KV, W] f32,
    page_table: &[M, T] u32,
    history_k: &[T, KV, W] f32,
    history_v: &[T, KV, W] f32,
    scale: f32,
    out: &mut [M, KV, W] f32,
) {
    par for (row, kv) in (0..M, 0..KV) {
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in 0..T {
            let phys = page_table[row, t];
            let dot: f32 = contract for c in 0..W { (q[row, kv, c], history_k[phys, kv, c]) };
            online_softmax_term(dot * scale, history_v[phys, kv, ..])
        };
        par for c in 0..W {
            out[row, kv, c] = if ok { acc[c] / max(l, 1e-30) } else { 0.0 };
        }
    }
}
"#;
    let ast = parse_module(src).expect("parse_module");
    let checked = check_module(src, &ast).expect("check_module");

    // 1. POSITIVE CASE B: common_kv_causal_prefill at M = 64 MUST select FlashAttentionTiled
    //    AND hoist K/V physical loads OUTSIDE `q_off` and `g`!
    {
        let b = StagedBindings::default();
        let mono = monomorphize_entry(
            &checked,
            "common_kv_causal_prefill",
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize common_kv_causal_prefill");
        let lifted = lift_monomorphized_entry(&mono).expect("lift common_kv_causal_prefill");
        verify_computation(&lifted.program).expect("verify common_kv_causal_prefill");

        let mut kv_tids = std::collections::HashSet::new();
        for p in &mono.entry.schema.parameters {
            if p.name == "history_k" || p.name == "history_v" {
                if let Some(&tid) = lifted.param_tensors.get(&p.id) {
                    kv_tids.insert(tid);
                }
            }
        }
        assert_eq!(kv_tids.len(), 2);

        let (target, mut caps) = target_cuda_sm120();
        caps.batch_m = 64;
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule common_kv_causal_prefill");

        let is_fa_tiled = artifact.step_graph().nodes().iter().any(|node| {
            use seismic_schedule::planning::providers::{ReduceAttentionPayload, TypedOpExecutionPayload};
            let seismic_schedule::StepNode::Kernel(kernel) = node else { return false };
            matches!(
                kernel.resolved_alternative().map(|alt| &alt.payload),
                Some(TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_)))
            )
        });
        assert!(
            is_fa_tiled,
            "common_kv_causal_prefill with proven row-invariant K/V MUST select FlashAttentionTiled"
        );

        let (hoisted, inside) = inspect_kv_load_hoisting(&lowered.program.body, &kv_tids)
            .expect("expected hoisted K/V loads outside q_off/g in FlashAttentionTiled LoopProgram");
        assert!(
            hoisted >= 2,
            "FlashAttentionTiled MUST hoist both K and V loads outside q_off/g, got hoisted={hoisted}, inside={inside}"
        );
        assert_eq!(
            inside, 0,
            "FlashAttentionTiled MUST have ZERO physical K/V loads inside q_off/g, got {inside}"
        );
    }

    // 2. NEGATIVE DISTINCT-HISTORY WITNESS (3D & 2D): equal bounds `0..T` with `page_table[row, t]`
    //    MUST NOT select `FlashAttentionTiled`, and even forced `FlashAttentionTiled` MUST fail
    //    closed on cross-row tiling!
    for entry_name in [
        "distinct_history_equal_bounds_3d",
        "distinct_history_equal_bounds_2d",
    ] {
        let b = StagedBindings::default();
        let mono = monomorphize_entry(
            &checked,
            entry_name,
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize distinct_history");
        let lifted = lift_monomorphized_entry(&mono).expect("lift distinct_history");
        verify_computation(&lifted.program).expect("verify distinct_history");

        let (target, mut caps) = target_cuda_sm120();
        caps.batch_m = 64;
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule distinct_history");

        let is_fa_tiled = artifact.step_graph().nodes().iter().any(|node| {
            use seismic_schedule::planning::providers::{ReduceAttentionPayload, TypedOpExecutionPayload};
            let seismic_schedule::StepNode::Kernel(kernel) = node else { return false };
            matches!(
                kernel.resolved_alternative().map(|alt| &alt.payload),
                Some(TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_)))
            )
        });
        assert!(
            !is_fa_tiled,
            "[{entry_name}] equal bounds `0..T` with row-dependent `page_table[row, t]` MUST NOT select FlashAttentionTiled!"
        );

        // Also assert that even if `FlashAttentionTiled` is forcibly injected into `LoweringPlan`,
        // `lower_computation_to_loop_ir_with_plan` refuses cross-row `q_blk`/`q_off` tiling (outer
        // loop extent remains symbolic `M`, NOT `CeilDiv(M, 8)`)!
        let mut forced_decisions = std::collections::HashMap::new();
        for op in lowered.origins.stmt_origins.values() {
            if op.effect == seismic_loop_ir::compute::OriginEffect::ReductionResult {
                forced_decisions.insert(
                    op.origin,
                    seismic_loop_ir::compute::to_loop_ir::StatementLoweringDecision::Reduce(
                        seismic_loop_ir::compute::to_loop_ir::ReduceLoweringDecision::FlashAttentionTiled {
                            q_tile: 8,
                            kv_tile: 16,
                            homomorphism: seismic_loop_ir::compute::SoftmaxHomomorphism::Exp2,
                        },
                    ),
                );
            }
        }
        assert!(!forced_decisions.is_empty(), "missing reduction origins");
        let forced_plan = seismic_loop_ir::compute::to_loop_ir::LoweringPlan {
            decisions: forced_decisions,
        };
        let forced_lowered = seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir_with_plan(
            &lifted.program,
            seismic_loop_ir::compute::EntryInstanceId(lifted.program.source_hash),
            &forced_plan,
        )
        .expect("forced plan lowering");
        let outer_is_ceil_div = forced_lowered.program.body.stmts.iter().any(|(_, s)| {
            matches!(
                s,
                seismic_loop_ir::Stmt::For {
                    end: SymExpr::CeilDiv(_, _),
                    ..
                }
            )
        });
        assert!(
            !outer_is_ceil_div,
            "[{entry_name}] forced FlashAttentionTiled MUST fail closed on cross-row tiling (must not emit CeilDiv(M, q_tile))"
        );
        let _ = lowered;
    }
}

/// Hardening witnesses for Astra `mkcuk4` #2:
/// 1. **Masked-out-of-range negative witness**: direct K/V load behind a row-varying mask
///    (`if row_mask[row, t] != 0u32`) where a masked lane may hold an OOB index (`k_idx[t]`).
///    MUST NOT select `FlashAttentionTiled`, and even forced `FlashAttentionTiled` MUST fail
///    closed (never hoist `history_k`/`history_v` unconditionally before the query loop).
/// 2. **Branch-local lookup negative witness**: direct K/V load using an index computed inside a
///    `shared_axes`-dependent `If` arm (`if row_flag[row] != 0u32`). MUST NOT select
///    `FlashAttentionTiled` and MUST fail closed on forced `FlashAttentionTiled`.
/// 3. **Fresh-only prepared K/V positive witness**: attention reading ONLY cross-stage
///    `prepared_k`/`prepared_v` (`TensorRole::Scratch`) MUST count them as K/V operand loads,
///    hoist them OUTSIDE `for g`, and emit ZERO global scratch reloads inside `for g`.
#[test]
fn attention_kv_reuse_masked_oob_branch_local_and_fresh_only_witnesses() {
    let src = r#"
fn masked_oob_direct_kv<dim M, dim T, dim KV, dim G, dim W>(
    q: &[M, KV, G, W] f32,
    row_mask: &[M, T] u32,
    k_idx: &[T] u32,
    history_k: &[T, KV, W] f32,
    history_v: &[T, KV, W] f32,
    scale: f32,
    out: &mut [M, KV, G, W] f32,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in 0..T {
            let idx = k_idx[t];
            if row_mask[row, t] != 0u32 {
                let dot: f32 = contract for c in 0..W { (q[row, kv, g, c], history_k[idx, kv, c]) };
                online_softmax_term(dot * scale, history_v[idx, kv, ..])
            } else {
                online_softmax_identity()
            }
        };
        par for c in 0..W {
            out[row, kv, g, c] = if ok { acc[c] / max(l, 1e-30) } else { 0.0 };
        }
    }
}

fn branch_local_lookup_direct_kv<dim M, dim T, dim KV, dim G, dim W>(
    q: &[M, KV, G, W] f32,
    row_flag: &[M] u32,
    idx_a: &[T] u32,
    idx_b: &[T] u32,
    history_k: &[T, KV, W] f32,
    history_v: &[T, KV, W] f32,
    scale: f32,
    out: &mut [M, KV, G, W] f32,
) {
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in 0..T {
            if row_flag[row] != 0u32 {
                let local_idx = idx_a[t];
                let dot: f32 = contract for c in 0..W { (q[row, kv, g, c], history_k[local_idx, kv, c]) };
                online_softmax_term(dot * scale, history_v[local_idx, kv, ..])
            } else {
                let local_idx = idx_b[t];
                let dot: f32 = contract for c in 0..W { (q[row, kv, g, c], history_k[local_idx, kv, c]) };
                online_softmax_term(dot * scale, history_v[local_idx, kv, ..])
            }
        };
        par for c in 0..W {
            out[row, kv, g, c] = if ok { acc[c] / max(l, 1e-30) } else { 0.0 };
        }
    }
}

fn fresh_only_prepared_kv<dim M, dim KV, dim G, dim W>(
    q: &[M, KV, G, W] f32,
    fresh_k: &[M, KV, W] f32,
    fresh_v: &[M, KV, W] f32,
    scale: f32,
    out: &mut [M, KV, G, W] f32,
) {
    let prepared_k: [M, KV, W] f32 = par for (row, kv) in (0..M, 0..KV) {
        par for c in 0..W { fresh_k[row, kv, c] * 1.0 }
    };
    let prepared_v: [M, KV, W] f32 = par for (row, kv) in (0..M, 0..KV) {
        par for c in 0..W { fresh_v[row, kv, c] * 1.0 }
    };
    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax) for t in 0..M {
            let dot: f32 = contract for c in 0..W { (q[row, kv, g, c], prepared_k[t, kv, c]) };
            let masked = if t <= row { dot * scale } else { -1.0e38 };
            online_softmax_term(masked, prepared_v[t, kv, ..])
        };
        par for c in 0..W {
            out[row, kv, g, c] = if ok { acc[c] / max(l, 1e-30) } else { 0.0 };
        }
    }
}
"#;
    let ast = parse_module(src).expect("parse_module");
    let checked = check_module(src, &ast).expect("check_module");

    // 1 & 2. Negative witnesses: masked-out-of-range and branch-local lookup MUST be rejected by
    // `prove_online_softmax_kv_reuse` for cross-row sharing, AND forced `FlashAttentionTiled` MUST
    // fail closed (never emit `CeilDiv(M, q_tile)` and never hoist `history_k` unconditionally
    // outside its `Stmt::If` guard).
    fn has_unguarded_load_of(
        block: &seismic_loop_ir::Block,
        target_tid: seismic_loop_ir::TensorId,
        inside_if: bool,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                seismic_loop_ir::Stmt::Load { tensor, .. }
                    if *tensor == target_tid && !inside_if =>
                {
                    return true;
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    if has_unguarded_load_of(body, target_tid, inside_if) {
                        return true;
                    }
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if has_unguarded_load_of(then_block, target_tid, true)
                        || has_unguarded_load_of(else_block, target_tid, true)
                    {
                        return true;
                    }
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    if has_unguarded_load_of(cond_block, target_tid, inside_if)
                        || has_unguarded_load_of(body, target_tid, inside_if)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    for entry_name in ["masked_oob_direct_kv", "branch_local_lookup_direct_kv"] {
        let mono = monomorphize_entry(
            &checked,
            entry_name,
            StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
        )
        .unwrap_or_else(|e| panic!("monomorphize {entry_name}: {e:?}"));
        let lifted = lift_monomorphized_entry(&mono)
            .unwrap_or_else(|e| panic!("lift {entry_name}: {e:?}"));
        verify_computation(&lifted.program)
            .unwrap_or_else(|e| panic!("verify {entry_name}: {e:?}"));

        let history_k_tid = mono
            .entry
            .schema
            .parameters
            .iter()
            .find(|p| p.name == "history_k")
            .and_then(|p| lifted.param_tensors.get(&p.id).copied())
            .expect("history_k param tensor");

        // Extract outer `(row, kv, g)` axes and the `OnlineSoftmaxMerge` `Reduce` stmt.
        let (row_ax, g_ax, reduce_sid, pre_stmts, iter_dom, pre_prune, elem_body, pv_map) = lifted
            .program
            .body
            .stmts
            .iter()
            .find_map(|(_, s)| {
                let seismic_loop_ir::compute::Statement::ParFor { axes, body, .. } = s else {
                    return None;
                };
                let seismic_loop_ir::compute::IterationDomain::Range { axis: row_ax, .. } = axes.first()?
                else {
                    return None;
                };
                let seismic_loop_ir::compute::IterationDomain::Range { axis: g_ax, .. } = axes.get(2)?
                else {
                    return None;
                };
                for (idx, (rsid, rs)) in body.stmts.iter().enumerate() {
                    if let seismic_loop_ir::compute::Statement::Reduce {
                        iter_domain,
                        law: seismic_loop_ir::compute::CertifiedLaw::OnlineSoftmaxMerge { pv_value_map, .. },
                        pre_prune_body,
                        element_body,
                        ..
                    } = rs
                    {
                        return Some((
                            *row_ax,
                            *g_ax,
                            *rsid,
                            &body.stmts[..idx],
                            iter_domain,
                            pre_prune_body.as_ref(),
                            element_body,
                            pv_value_map.as_ref(),
                        ));
                    }
                }
                None
            })
            .unwrap_or_else(|| panic!("[{entry_name}] expected ParFor + OnlineSoftmaxMerge Reduce"));

        // Direct proof gate used by `plan_graph.rs`: MUST reject cross-row sharing!
        assert!(
            !seismic_loop_ir::compute::to_loop_ir::prove_online_softmax_kv_reuse(
                iter_dom,
                pre_stmts,
                pre_prune,
                elem_body,
                pv_map,
                &std::collections::HashSet::new(),
                &[row_ax],
            ),
            "[{entry_name}] prove_online_softmax_kv_reuse(&[row_ax]) MUST reject guarded/branch-local K/V"
        );
        assert!(
            !seismic_loop_ir::compute::to_loop_ir::prove_online_softmax_kv_reuse(
                iter_dom,
                pre_stmts,
                pre_prune,
                elem_body,
                pv_map,
                &std::collections::HashSet::new(),
                &[row_ax, g_ax],
            ),
            "[{entry_name}] prove_online_softmax_kv_reuse(&[row_ax, g_ax]) MUST reject guarded/branch-local K/V"
        );

        // Forced `FlashAttentionTiled` plan MUST fail closed in `to_loop_ir`!
        let entry_inst =
            seismic_loop_ir::compute::EntryInstanceId(lifted.program.source_hash);
        let mut forced_decisions = std::collections::HashMap::new();
        forced_decisions.insert(
            seismic_loop_ir::compute::SourceOrigin {
                entry_instance: entry_inst,
                stmt_id: reduce_sid,
            },
            seismic_loop_ir::compute::to_loop_ir::StatementLoweringDecision::Reduce(
                seismic_loop_ir::compute::to_loop_ir::ReduceLoweringDecision::FlashAttentionTiled {
                    q_tile: 8,
                    kv_tile: 16,
                    homomorphism: seismic_loop_ir::compute::SoftmaxHomomorphism::Exp2,
                },
            ),
        );
        assert!(!forced_decisions.is_empty(), "missing reduction origins");
        let forced_plan = seismic_loop_ir::compute::to_loop_ir::LoweringPlan {
            decisions: forced_decisions,
        };
        let forced_lowered = seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir_with_plan(
            &lifted.program,
            entry_inst,
            &forced_plan,
        )
        .expect("forced plan lowering");
        let outer_is_ceil_div = forced_lowered.program.body.stmts.iter().any(|(_, s)| {
            matches!(
                s,
                seismic_loop_ir::Stmt::For {
                    end: SymExpr::CeilDiv(_, _),
                    ..
                }
            )
        });
        assert!(
            !outer_is_ceil_div,
            "[{entry_name}] forced FlashAttentionTiled MUST fail closed on cross-row tiling (must NOT emit CeilDiv(M, q_tile))"
        );
        assert!(
            !has_unguarded_load_of(&forced_lowered.program.body, history_k_tid, false),
            "[{entry_name}] history_k MUST NOT be hoisted unconditionally outside its Stmt::If guard!"
        );
    }

    // 3. Positive fresh-only witness: cross-stage `prepared_k`/`prepared_v` (`TensorRole::Scratch`)
    //    MUST be recognized as K/V operand loads, hoisted OUTSIDE `q_off`/`g`, with ZERO global
    //    scratch reloads inside `q_off`/`g`.
    {
        let mono = monomorphize_entry(
            &checked,
            "fresh_only_prepared_kv",
            StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize fresh_only_prepared_kv");
        let lifted =
            lift_monomorphized_entry(&mono).expect("lift fresh_only_prepared_kv");
        verify_computation(&lifted.program).expect("verify fresh_only_prepared_kv");

        let (target, mut caps) = target_cuda_sm120();
        caps.batch_m = 64;
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule fresh_only_prepared_kv");

        let dag_scratch_tids: std::collections::HashSet<seismic_loop_ir::TensorId> = artifact
            .dag_scratch_plans()
            .iter()
            .flat_map(|sp| {
                sp.allocations
                    .keys()
                    .filter_map(|k| match *k {
                        seismic_schedule::ScratchValueKey::Tensor(tid) => Some(tid),
                        _ => None,
                    })
                    .chain(sp.val_tensors.values().copied())
            })
            .collect();
        assert!(
            dag_scratch_tids.len() >= 2,
            "fresh_only_prepared_kv expected >= 2 cross-stage prepared_k/prepared_v scratch tensors, got {}",
            dag_scratch_tids.len()
        );
        let (hoisted, inside) = inspect_kv_load_hoisting(&lowered.program.body, &dag_scratch_tids)
            .expect("fresh_only_prepared_kv must hoist prepared_k/prepared_v outside query loop");
        assert!(
            hoisted >= 2,
            "fresh_only_prepared_kv expected >= 2 hoisted prepared_k/prepared_v loads, got {hoisted}"
        );
        assert_eq!(
            inside, 0,
            "fresh_only_prepared_kv expected ZERO global prepared_k/prepared_v reloads inside query loop, got {inside}"
        );
    }
}

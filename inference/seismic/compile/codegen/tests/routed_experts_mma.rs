//! End-to-end verification for Seismic `routed.seismic::routed_experts`
//! indirect batched rank-3 MMA lowering across CUDA (`sm_86`, `sm_120`),
//! Metal (`Apple8`), Vulkan (`RDNA3` + `spirv-val`), and CPU numerical parity.

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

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
use seismic_loop_ir::{LoopProgram, RegionParam, SymExpr, TensorId, TensorRole, ValId};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, OperandFormat,
    PhysicalIdentity, RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps,
    TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    CompiledArtifact, DispatchGrid,
    ScheduleProgramOptions, ScheduledNodeKind, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn routed_experts_bindings(
    act_repr: &str,
    weight_repr: &str,
    with_records: bool,
    with_scales: bool,
) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert(
        "ACT".to_string(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".to_string(),
            ordinal: 0, // Silu
        },
    );
    b.reprs.insert(
        "A".to_string(),
        registry::representation(act_repr).unwrap_or_else(|| panic!("unknown repr {act_repr}")),
    );
    let w =
        registry::representation(weight_repr).unwrap_or_else(|| panic!("unknown repr {weight_repr}"));
    b.reprs.insert("EGW".to_string(), w);
    b.reprs.insert("EUW".to_string(), w);
    b.reprs.insert("EDW".to_string(), w);
    for name in ["records_gate", "records_up", "records_down"] {
        b.optional_ports.insert(name.to_string(), with_records);
    }
    for name in ["gate_scale", "up_scale"] {
        b.optional_ports.insert(name.to_string(), with_scales);
    }
    b
}

fn lift_routed_experts(bindings: StagedBindings) -> LiftedKernelEntry {
    let src = computations_src("routed.seismic");
    let ast = parse_module(&src).expect("parse routed.seismic");
    let checked = check_module(&src, &ast).expect("check routed.seismic");
    let mono = monomorphize_entry(
        &checked,
        "routed_experts",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize routed_experts");
    let lifted = lift_monomorphized_entry(&mono).expect("lift routed_experts");
    verify_computation(&lifted.program).expect("verify routed_experts");
    lifted
}

fn target_cuda_sm86_prefill() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![
                MatrixAtomSpec {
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
                },
                MatrixAtomSpec {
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
                },
                MatrixAtomSpec {
                    m: 16,
                    n: 8,
                    k: 32,
                    a: MatrixElem::S8,
                    b: MatrixElem::S8,
                    acc: MatrixElem::S32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::ExplicitLaneMap,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
            ],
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
    .expect("valid SM86 prefill DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 86,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        64,
    );
    (target, caps)
}

fn target_cuda_sm120_prefill(has_nvfp4_mma: bool) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![
                MatrixAtomSpec {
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
                },
                MatrixAtomSpec {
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
                },
                MatrixAtomSpec {
                    m: 16,
                    n: 8,
                    k: 32,
                    a: MatrixElem::S8,
                    b: MatrixElem::S8,
                    acc: MatrixElem::S32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::ExplicitLaneMap,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
            ],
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
    .expect("valid SM120 prefill DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma,
            has_dp4a: true,
            has_bf16: true,
        },
        64,
    );
    (target, caps)
}

fn target_metal_apple8_prefill() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA8; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![
                MatrixAtomSpec {
                    m: 8,
                    n: 8,
                    k: 8,
                    a: MatrixElem::BF16,
                    b: MatrixElem::BF16,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
                MatrixAtomSpec {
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
                },
            ],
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
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 1,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(64 * 1024),
                    effective_knee_bytes: Some(32 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(2400.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(25.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(200.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(150.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(6800.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(13_600.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(25.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(4000.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..19).collect(),
        },
    )
    .expect("valid Apple8 prefill DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 8,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: true,
        },
        64,
    );
    (target, caps)
}

fn target_vulkan_rdna3_prefill() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xD3; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![
                MatrixAtomSpec {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: MatrixElem::BF16,
                    b: MatrixElem::BF16,
                    acc: MatrixElem::F32,
                    scope: MatrixAtomScope::Subgroup,
                    required_subgroup_size: Some(32),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                },
                MatrixAtomSpec {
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
                },
            ],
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
    .expect("valid RDNA3 prefill DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: false,
            has_int_dot: true,
            has_bf16: true,
        },
        64,
    );
    (target, caps)
}

fn target_cpu() -> (DeviceSpec, TargetCapabilities) {
    target_cpu_with_cta(4, CpuIsa::ArmNeonSdot.native_simd_lanes())
}

fn target_cpu_with_cta(max_threads: u32, simd_lanes: u32) -> (DeviceSpec, TargetCapabilities) {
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
            max_threads_per_cta: max_threads,
            max_local_size: [max_threads, max_threads, max_threads],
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
            simd_lanes,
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

fn build_lowering_ctx(program: &LoopProgram) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(program);
    ctx.policy.quant_accum_admission =
        seismic_codegen::lower::QuantAccumulationAdmission::QuantizedActI8;
    let mut word = 0usize;
    for p in &program.params {
        match *p {
            RegionParam::Tensor(tid) => {
                if let Some(ord) = program.tensors.iter().position(|t| t.id == tid) {
                    ctx.abi.tensor_ordinals.insert(tid, ord);
                }
            }
            RegionParam::Scalar(vid, _) => {
                ctx.abi.param_words.entry(vid).or_insert_with(|| {
                    let w = word;
                    word += 1;
                    w
                });
            }
        }
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = word;
                word += 1;
                w
            });
        }
        if decl.role != TensorRole::Scratch {
            for ax in 0..decl.view.extents.len() {
                ctx.abi.stride_params.entry((decl.id, ax)).or_insert_with(|| {
                    let w = word;
                    word += 1;
                    w
                });
            }
        }
    }
    ctx
}

fn validate_spirv_if_available(words: &[u32], label: &str) {
    let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return;
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&bytes).expect("write spirv to spirv-val");
    }
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed for {label}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn routed_experts_prefill_mma_all_backends() {
    let cases = [
        ("nvfp4g16_bf16", "bf16", "nvfp4g16"),
        ("q8g32s_bf16", "bf16", "q8g32s"),
    ];
    for (case_label, act_repr, weight_repr) in cases {
        let bindings = routed_experts_bindings(act_repr, weight_repr, false, true);
        let lifted = lift_routed_experts(bindings);

        // 1. CUDA sm_86
        {
            let (target, caps) = target_cuda_sm86_prefill();
            let mut opts =
                ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
            opts.admit_quantized_act_i8 = true;
            let (artifact, lowered_ir, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .unwrap_or_else(|e| panic!("schedule sm_86 {case_label}: {e}"));
            let ctx = build_lowering_ctx(&lowered_ir.program);
            let direct_abi = ctx.abi.direct_launch_abi();

            let mut mma_contract_count = 0usize;
            let mut single_thread_contract_fallback = 0usize;
            let mut gather_parallel_ctas = false;
            let mut launch_idx = 0usize;
            for node in artifact.step_graph().nodes() {
                let StepNode::Kernel(kernel) = node else {
                    continue;
                };
                let has_mma = kernel.tile_pipeline().is_some();
                let has_contract = kernel
                    .graph()
                    .nodes
                    .iter()
                    .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }));
                let block_threads: u32 = kernel.block().iter().product();
                if has_contract && block_threads == 1 {
                    single_thread_contract_fallback += 1;
                }
                if let DispatchGrid::Direct([gx, gy, _gz]) = kernel.grid() {
                    if !has_contract
                        && block_threads >= 32
                        && (*gx != SymExpr::Const(1) || *gy != SymExpr::Const(1))
                    {
                        gather_parallel_ctas = true;
                    }
                }
                let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
                    LaunchScratchBinding::from_dag_plan(
                        launch_idx,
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
                let emitter = PtxEmitter::new(
                    PtxTarget::from_sm_code(86),
                    &format!("routed_experts_{case_label}_sm86_k{launch_idx}"),
                    abi,
                );
                lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                    .unwrap_or_else(|e| panic!("lower sm_86 {case_label} k{launch_idx}: {e:?}"));
                let ptx = emitter
                    .try_finish()
                    .unwrap_or_else(|e| panic!("finish sm_86 {case_label} k{launch_idx}: {e}"));
                if has_mma {
                    kernel.tile_pipeline().expect("tile_pipeline");
                    let b3 = kernel.graph().nodes.iter()
                        .find_map(seismic_schedule::ScheduledNode::contraction_map)
                        .and_then(|m| m.batched_rank3.as_ref())
                        .expect("MMA kernel must carry verified BatchedRank3ContractLayout");
                    assert_eq!(b3.a_group_axis, 0, "expected [B, T, K] a_group_axis=0");
                    assert_eq!(b3.c_group_axis, 0, "expected [B, T, N] c_group_axis=0");
                    assert!(
                        b3.b_group_expr.is_some(),
                        "expected indirect b_group_expr = s_idx from placement[blocks[b]]"
                    );
                    assert!(
                        !b3.cta_guards.is_empty(),
                        "expected CTA-uniform guards (b < used[0] && placement[blocks[b]] == Tier)"
                    );
                    assert!(
                        ptx.contains("mma.sync"),
                        "sm_86 {case_label} k{launch_idx} MMA kernel must emit mma.sync:\n{}",
                        &ptx[..ptx.len().min(2000)]
                    );
                    assert!(
                        ptx.matches("setp.lt.u32").count() >= 2 && ptx.contains("0xFFFFFFFE"),
                        "sm_86 {case_label} k{launch_idx} must emit CTA-uniform u32(b) < used[0], placement[e] < -1, and s_idx = -2 - slot"
                    );
                    mma_contract_count += 1;
                }
                launch_idx += 1;
            }
            assert_eq!(
                single_thread_contract_fallback, 0,
                "sm_86 {case_label} must have ZERO single-thread scalar contraction fallbacks"
            );
            assert!(
                mma_contract_count >= 3,
                "sm_86 {case_label} must emit >= 3 MMA contractions (gate, up, down), got {mma_contract_count}"
            );
            assert!(
                gather_parallel_ctas,
                "sm_86 {case_label} x_tile gather must emit parallel multi-thread leaf CTAs"
            );
            eprintln!("PASS CUDA sm_86 {case_label}: {mma_contract_count} MMA kernels, {launch_idx} total kernels");
        }

        // 2. CUDA sm_120
        {
            let (target, caps) = target_cuda_sm120_prefill(weight_repr != "nvfp4g16");
            let mut opts =
                ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
            opts.admit_quantized_act_i8 = true;
            let (artifact, lowered_ir, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .unwrap_or_else(|e| panic!("schedule sm_120 {case_label}: {e}"));
            let ctx = build_lowering_ctx(&lowered_ir.program);
            let direct_abi = ctx.abi.direct_launch_abi();
            let mut mma_count = 0usize;
            let mut launch_idx = 0usize;
            for node in artifact.step_graph().nodes() {
                let StepNode::Kernel(kernel) = node else {
                    continue;
                };
                let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
                    LaunchScratchBinding::from_dag_plan(
                        launch_idx,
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
                let emitter = PtxEmitter::new(
                    PtxTarget::from_sm_code(120),
                    &format!("routed_experts_{case_label}_sm120_k{launch_idx}"),
                    abi,
                );
                lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                    .unwrap_or_else(|e| panic!("lower sm_120 {case_label} k{launch_idx}: {e:?}"));
                let ptx = emitter
                    .try_finish()
                    .unwrap_or_else(|e| panic!("finish sm_120 {case_label} k{launch_idx}: {e}"));
                if kernel.tile_pipeline().is_some() {
                    assert!(
                        ptx.contains("mma.sync"),
                        "sm_120 {case_label} k{launch_idx} must emit mma.sync"
                    );
                    mma_count += 1;
                }
                launch_idx += 1;
            }
            assert!(
                mma_count >= 3,
                "sm_120 {case_label} must emit >= 3 MMA contractions, got {mma_count}"
            );
            eprintln!("PASS CUDA sm_120 {case_label}: {mma_count} MMA kernels");
        }

        // 3. Metal Apple8
        {
            let (target, caps) = target_metal_apple8_prefill();
            let mut opts =
                ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
            opts.admit_quantized_act_i8 = true;
            let (artifact, lowered_ir, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .unwrap_or_else(|e| panic!("schedule metal {case_label}: {e}"));
            let ctx = build_lowering_ctx(&lowered_ir.program);
            let direct_abi = ctx.abi.direct_launch_abi();
            let mut mma_count = 0usize;
            let mut launch_idx = 0usize;
            for node in artifact.step_graph().nodes() {
                let StepNode::Kernel(kernel) = node else {
                    continue;
                };
                let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
                    LaunchScratchBinding::from_dag_plan(
                        launch_idx,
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
                let emitter = MslEmitter::new(
                    MslVersion::Metal3_2,
                    &format!("routed_experts_{case_label}_metal_k{launch_idx}"),
                    abi,
                );
                lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                    .unwrap_or_else(|e| panic!("lower metal {case_label} k{launch_idx}: {e:?}"));
                let msl = emitter
                    .try_finish()
                    .unwrap_or_else(|e| panic!("finish metal {case_label} k{launch_idx}: {e}"));
                if kernel.tile_pipeline().is_some() {
                    assert!(
                        msl.contains("simdgroup_multiply_accumulate"),
                        "Metal Apple8 {case_label} k{launch_idx} must emit simdgroup_multiply_accumulate"
                    );
                    mma_count += 1;
                }
                launch_idx += 1;
            }
            assert!(
                mma_count >= 3,
                "Metal Apple8 {case_label} must emit >= 3 MMA contractions, got {mma_count}"
            );
            eprintln!("PASS Metal Apple8 {case_label}: {mma_count} MMA kernels");
        }

        // 4. Vulkan RDNA3 (CoopMat + spirv-val)
        {
            let (target, caps) = target_vulkan_rdna3_prefill();
            let mut opts =
                ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
            opts.admit_quantized_act_i8 = true;
            let (artifact, lowered_ir, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .unwrap_or_else(|e| panic!("schedule vulkan {case_label}: {e}"));
            let ctx = build_lowering_ctx(&lowered_ir.program);
            let direct_abi = ctx.abi.direct_launch_abi();
            let mut mma_count = 0usize;
            let mut launch_idx = 0usize;
            for node in artifact.step_graph().nodes() {
                let StepNode::Kernel(kernel) = node else {
                    continue;
                };
                let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
                    LaunchScratchBinding::from_dag_plan(
                        launch_idx,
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
                let emitter = SpirvEmitter::new(
                    SpirvTarget::vulkan_1_3_coop_mat().with_subgroup_size(32),
                    &format!("routed_experts_{case_label}_vk_k{launch_idx}"),
                    abi,
                );
                lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                    .unwrap_or_else(|e| panic!("lower vulkan {case_label} k{launch_idx}: {e:?}"));
                let spv = emitter
                    .try_finish()
                    .unwrap_or_else(|e| panic!("finish vulkan {case_label} k{launch_idx}: {e}"));
                validate_spirv_if_available(
                    &spv.words,
                    &format!("routed_experts_{case_label}_vk_k{launch_idx}"),
                );
                if kernel.tile_pipeline().is_some() {
                    mma_count += 1;
                }
                launch_idx += 1;
            }
            assert!(
                mma_count >= 3,
                "Vulkan RDNA3 {case_label} must emit >= 3 CoopMat MMA contractions, got {mma_count}"
            );
            eprintln!("PASS Vulkan RDNA3 {case_label}: {mma_count} CoopMat MMA kernels");
        }
    }
}

fn eval_sym(
    expr: &SymExpr,
    extents: &HashMap<(TensorId, usize), i64>,
    param_vals: &HashMap<ValId, i64>,
) -> i64 {
    match expr {
        SymExpr::Const(c) => *c,
        SymExpr::Param(vid) => *param_vals.get(vid).unwrap_or(&1),
        SymExpr::Extent { tensor, axis } => *extents.get(&(*tensor, *axis)).unwrap_or(&1),
        SymExpr::Add(a, b) => eval_sym(a, extents, param_vals) + eval_sym(b, extents, param_vals),
        SymExpr::Sub(a, b) => eval_sym(a, extents, param_vals) - eval_sym(b, extents, param_vals),
        SymExpr::Mul(a, b) => eval_sym(a, extents, param_vals) * eval_sym(b, extents, param_vals),
        SymExpr::FloorDiv(a, b) => {
            let bv = eval_sym(b, extents, param_vals).max(1);
            eval_sym(a, extents, param_vals) / bv
        }
        SymExpr::CeilDiv(a, b) => {
            let bv = eval_sym(b, extents, param_vals).max(1);
            (eval_sym(a, extents, param_vals) + bv - 1) / bv
        }
        SymExpr::Max(a, b) => {
            eval_sym(a, extents, param_vals).max(eval_sym(b, extents, param_vals))
        }
        SymExpr::Min(a, b) => {
            eval_sym(a, extents, param_vals).min(eval_sym(b, extents, param_vals))
        }
        _ => 1,
    }
}

fn execute_artifact_cpu(
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    param_buffers: &[Vec<u8>],
    param_shapes: &[Vec<usize>],
) -> Vec<Vec<u8>> {
    let mut ctx = LoweringContext::default().with_program(program);
    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    let f32_params: HashMap<usize, f32> = HashMap::new();

    let mut val_id_to_i64: HashMap<ValId, i64> = HashMap::new();
    let mut param_tensor_ids: Vec<TensorId> = Vec::new();
    for p in &program.params {
        if let RegionParam::Tensor(tid) = *p {
            param_tensor_ids.push(tid);
        }
    }
    let mut concrete_extents: HashMap<(TensorId, usize), i64> = HashMap::new();
    for (idx, shape) in param_shapes.iter().enumerate() {
        let tid = param_tensor_ids[idx];
        let decl = program
            .tensors
            .iter()
            .find(|t| t.id == tid)
            .expect("param tensor decl");
        for (ax, &dim) in shape.iter().enumerate() {
            concrete_extents.insert((tid, ax), dim as i64);
            if let Some(SymExpr::Param(vid)) = decl.view.extents.get(ax) {
                val_id_to_i64.insert(*vid, dim as i64);
            }
        }
    }

    let mut mem = CpuExecMemory::new();
    let mut param_tensor_ords: Vec<usize> = Vec::new();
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
                param_tensor_ords.push(ord);
            }
            RegionParam::Scalar(vid, _dt) => {
                let w = *ctx.abi.param_words.entry(vid).or_insert_with(|| {
                    let cur = word;
                    word += 1;
                    cur
                });
                word = word.max(w + 1);
                if let Some(&iv) = val_id_to_i64.get(&vid) {
                    u32_params.insert(w, iv as u32);
                    u64_params.insert(w, iv as u64);
                }
            }
        }
    }
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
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
    }
    for (&(tid, ax), &w) in &ctx.abi.extent_params {
        if let Some(&val) = concrete_extents.get(&(tid, ax)) {
            u32_params.entry(w).or_insert(val as u32);
            u64_params.entry(w).or_insert(val as u64);
        }
    }
    for w in 0..word.max(16) {
        u32_params.entry(w).or_insert(0);
        u64_params.entry(w).or_insert(0);
    }
    let workspace_ord = program.tensors.len();
    mem.set_bytes(workspace_ord, vec![0u8; 512 * 1024]);

    for (idx, buf) in param_buffers.iter().enumerate() {
        mem.set_bytes(param_tensor_ords[idx], buf.clone());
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

    let mut launch_idx = 0usize;
    for node in artifact.step_graph().nodes() {
        let StepNode::Kernel(kernel) = node else {
            continue;
        };
        let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                launch_idx,
                Some(workspace_ord),
                sp,
                None,
                None,
            )
        });
        let emitter = CpuSimdEmitter::from_device_spec(
            artifact.target(),
            format!("routed_cpu_k{launch_idx}"),
        ).expect("CPU target");
        let lane_step = emitter.target().simd_lanes;
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
            .unwrap_or_else(|e| panic!("lower CPU kernel {launch_idx}: {e:?}"));

        let [gx, gy, gz] = match kernel.grid() {
            DispatchGrid::Direct([x, y, z]) => [
                eval_sym(x, &concrete_extents, &val_id_to_i64).max(0) as u32,
                eval_sym(y, &concrete_extents, &val_id_to_i64).max(0) as u32,
                eval_sym(z, &concrete_extents, &val_id_to_i64).max(0) as u32,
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
                            .execute_active(&mut mem, &params, (bx - tid).min(lane_step) as usize)
                            .unwrap_or_else(|e| {
                                panic!("execute CPU k{launch_idx} cta=({cx},{cy},{cz}): {e:?}")
                            });
                        tid += lane_step;
                    }
                }
            }
        }
        launch_idx += 1;
    }

    param_tensor_ords
        .iter()
        .map(|&ord| mem.bytes(ord).expect("param buf").to_vec())
        .collect()
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e + 13);
        return sign | (m as u16);
    }
    let round = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (round & 0x0080_0000) != 0 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | ((round >> 13) as u16)
    }
}
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}
fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding)) >> 16) as u16
}
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn encode_f16_slice(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
        .collect()
}
fn encode_bf16_slice(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
        .collect()
}
fn encode_i32_slice(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}
fn encode_u32_slice(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}
fn encode_f32_slice(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

/// Encode a 3D `[S, N, K]` tensor in `nvfp4g16` format (64-element packets:
/// 32 code bytes of packed E2M1 nibbles + 4 UE4M3 block scales = 36 bytes/packet)
/// using exact representable E2M1 nibble values with UE4M3 scale = `0.5` (`0x30`),
/// returning `(packed_bytes, exact_f32_decoded_values)`.
fn make_nvfp4g16_tensor(s: usize, n: usize, k: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(k % 64, 0);
    let fmt = OperandFormat::from_registry_name("nvfp4g16").expect("nvfp4g16 format");
    let block_bytes = fmt.bytes_per_block() as usize;
    assert_eq!(block_bytes, 36, "nvfp4g16 packet is 32 code bytes + 4 UE4M3 scale bytes");
    const E2M1_TABLE: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    // UE4M3 scale byte `0x30` = 2^(6 - 7) * 1.0 = 0.5.
    let scale_byte: u8 = 0x30;
    let scale_f32: f32 = 0.5;
    let packets_per_row = k / 64;
    let mut raw = Vec::with_capacity(s * n * packets_per_row * block_bytes);
    let mut decoded = Vec::with_capacity(s * n * k);
    let mut state = seed.wrapping_mul(0x9E37_79B9) ^ 0x1234_5678;
    let mut next_nib = || -> u8 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let mag = ((state >> 24) % 4) as u8; // 0..=3 -> {0, 0.5, 1.0, 1.5}
        let sign = (((state >> 20) & 1) as u8) << 3;
        sign | mag
    };
    for _ in 0..(s * n * packets_per_row) {
        let mut pkt = [0u8; 36];
        for i in 0..32 {
            let lo = next_nib();
            let hi = next_nib();
            pkt[i] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            decoded.push(E2M1_TABLE[lo as usize] * scale_f32);
            decoded.push(E2M1_TABLE[hi as usize] * scale_f32);
        }
        pkt[32..36].fill(scale_byte);
        raw.extend_from_slice(&pkt);
    }
    (raw, decoded)
}

#[test]
fn routed_experts_cpu_no_records_no_scales_codegen() {
    for &(act, w, mtc, simd_lanes, sme2, exact) in &[
        ("f16", "f16", 16u32, 16u32, true, true),
        ("f32", "f32", 4u32, 4u32, false, false),
        ("f32", "f32", 1u32, 1u32, false, false),
        ("f32", "f32", 16u32, 16u32, true, false),
        ("bf16", "f16", 16u32, 16u32, true, false),
        ("bf16", "q8g32s", 16u32, 16u32, true, false),
    ] {
        let bindings = routed_experts_bindings(act, w, false, false);
        let lifted = lift_routed_experts(bindings);
        let (target, mut caps) = target_cpu_with_cta(mtc, simd_lanes);
        caps.backend = BackendTarget::Cpu {
            has_sme2: sme2,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        };
        caps.batch_m = 20;
        let opts = if exact {
            ScheduleProgramOptions::for_tests()
                .with_precision(seismic_lang::precision::PrecisionContract::Exact)
        } else {
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone())
        };
        let (artifact, lowered_ir, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .unwrap_or_else(|e| panic!("schedule CPU {act}/{w}: {e}"));
        let ctx = build_lowering_ctx(&lowered_ir.program);
        let workspace_ord = lowered_ir.program.tensors.len();
        for (idx, node) in artifact.step_graph().nodes().iter().enumerate() {
            let StepNode::Kernel(kernel) = node else {
                continue;
            };
            let scratch_layout = artifact.dag_scratch_plan().map(|sp| {
                LaunchScratchBinding::from_dag_plan(
                    idx,
                    Some(workspace_ord),
                    sp,
                    None,
                    None,
                )
            });
            let emitter = CpuSimdEmitter::new(
                if sme2 { CpuIsa::ArmSme2 } else { CpuIsa::ArmNeonSdot },
                &format!("re_{act}_{w}_k{idx}"),
            );
            lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
                .unwrap_or_else(|e| {
                    eprintln!("FAILED {act}/{w} mtc={mtc} sme2={sme2} k{idx}: grid={:?} nodes={:?}", kernel.grid(), kernel.graph().nodes);
                    panic!("lower {act}/{w} k{idx}: {e:?}");
                });
        }
    }
}

#[test]
fn routed_experts_cpu_parity_f16_and_nvfp4() {
    let m = 8usize;
    let h = 64usize;
    let e = 4usize;
    let f = 64usize;
    let b = 4usize;
    let t = 4usize;
    let r = 2usize;

    // Input activations normalized[M, H]
    let norm_f32: Vec<f32> = (0..(m * h))
        .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * 0.125)
        .collect();

    // Non-identity placement[E]:
    //   e=0 -> Tier(2)   (niche: -2 - 2 = -4)
    //   e=1 -> Bank(1)   (niche: 1)
    //   e=2 -> Absent    (niche: -1)
    //   e=3 -> Tier(0)   (niche: -2 - 0 = -2)
    let placement_i32: Vec<i32> = vec![-4, 1, -1, -2];

    // Per-expert scales
    let gate_scale_f32: Vec<f32> = vec![0.9, 1.1, 0.5, 0.8];
    let up_scale_f32: Vec<f32> = vec![1.05, 0.85, 0.5, 1.2];

    // Partial order[B, T]: mix of Some(row) and None (-1)
    let order_i32: Vec<i32> = vec![
        0, 3, -1, 5, // b=0
        1, -1, 6, 2, // b=1
        4, 7, 0, -1, // b=2
        2, 3, 4, 5,  // b=3 (inactive when used[0] <= 3)
    ];

    let sentinel = 42.5f32;

    // Run both dense `f16` and quantized `nvfp4g16` (with `bf16` activations),
    // across full -> sparse (with Absent) -> empty (used[0] = 0) replays!
    for &(label, act_repr, weight_repr, is_bf16) in &[
        ("f16_f16", "f16", "f16", false),
        ("bf16_nvfp4g16", "bf16", "nvfp4g16", true),
    ] {
        let bindings = routed_experts_bindings(act_repr, weight_repr, true, true);
        let lifted = lift_routed_experts(bindings);
        let (target, mut caps) = target_cpu();
    caps.batch_m = 16;
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .unwrap_or_else(|err| panic!("schedule CPU {label}: {err}"));

        let round_act = |v: f32| -> f32 {
            if is_bf16 {
                bf16_bits_to_f32(f32_to_bf16_bits(v))
            } else {
                f16_bits_to_f32(f32_to_f16_bits(v))
            }
        };
        let norm_rounded: Vec<f32> = norm_f32.iter().map(|&v| round_act(v)).collect();
        let norm_bytes = if is_bf16 {
            encode_bf16_slice(&norm_rounded)
        } else {
            encode_f16_slice(&norm_rounded)
        };

        let (eg_bytes, eg_ref, eu_bytes, eu_ref, ed_bytes, ed_ref, rg_bytes, rg_ref, ru_bytes, ru_ref, rd_bytes, rd_ref) =
            if weight_repr == "nvfp4g16" {
                let (eg_b, eg_r) = make_nvfp4g16_tensor(e, f, h, 1);
                let (eu_b, eu_r) = make_nvfp4g16_tensor(e, f, h, 2);
                let (ed_b, ed_r) = make_nvfp4g16_tensor(e, h, f, 3);
                let (rg_b, rg_r) = make_nvfp4g16_tensor(r, f, h, 4);
                let (ru_b, ru_r) = make_nvfp4g16_tensor(r, f, h, 5);
                let (rd_b, rd_r) = make_nvfp4g16_tensor(r, h, f, 6);
                (eg_b, eg_r, eu_b, eu_r, ed_b, ed_r, rg_b, rg_r, ru_b, ru_r, rd_b, rd_r)
            } else {
                let mk = |len: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
                    let vals: Vec<f32> = (0..len)
                        .map(|i| {
                            let x = (((i * 11 + seed * 5) % 17) as f32 - 8.0) * 0.0625;
                            f16_bits_to_f32(f32_to_f16_bits(x))
                        })
                        .collect();
                    (encode_f16_slice(&vals), vals)
                };
                let (eg_b, eg_r) = mk(e * f * h, 1);
                let (eu_b, eu_r) = mk(e * f * h, 2);
                let (ed_b, ed_r) = mk(e * h * f, 3);
                let (rg_b, rg_r) = mk(r * f * h, 4);
                let (ru_b, ru_r) = mk(r * f * h, 5);
                let (rd_b, rd_r) = mk(r * h * f, 6);
                (eg_b, eg_r, eu_b, eu_r, ed_b, ed_r, rg_b, rg_r, ru_b, ru_r, rd_b, rd_r)
            };

        // Replay 1 (full with repeated expert + bank + poisoned tail b=3):
        //   used[0] = 3, blocks = [0, 0, 1, 999999]
        // Replay 2 (sparse with Absent expert + Tier(0) + poisoned tail b=2,3):
        //   used[0] = 2, blocks = [2, 3, -999, 777777]
        // Replay 3 (empty):
        //   used[0] = 0, blocks = [999999, -1, 123456, -777]
        let replays: &[(&str, u32, [i32; 4])] = &[
            ("full_repeated_and_bank_poisoned_tail", 3, [0, 0, 1, 999_999]),
            ("sparse_absent_and_tier0_poisoned_tail", 2, [2, 3, -999, 777_777]),
            ("empty_used_zero_all_poisoned", 0, [999_999, -1, 123_456, -777]),
        ];

        for &(replay_name, used_cnt, blocks_arr) in replays {
            let sentinel_rounded = round_act(sentinel);
            let out_init = vec![sentinel_rounded; b * t * h];
            let out_bytes = if is_bf16 {
                encode_bf16_slice(&out_init)
            } else {
                encode_f16_slice(&out_init)
            };

            let param_buffers = vec![
                norm_bytes.clone(),
                encode_i32_slice(&order_i32),
                encode_i32_slice(&blocks_arr),
                encode_u32_slice(&[used_cnt]),
                encode_i32_slice(&placement_i32),
                eg_bytes.clone(),
                eu_bytes.clone(),
                ed_bytes.clone(),
                rg_bytes.clone(),
                ru_bytes.clone(),
                rd_bytes.clone(),
                encode_f32_slice(&gate_scale_f32),
                encode_f32_slice(&up_scale_f32),
                out_bytes,
            ];
            let param_shapes = vec![
                vec![m, h],
                vec![b, t],
                vec![b],
                vec![1],
                vec![e],
                vec![e, f, h],
                vec![e, f, h],
                vec![e, h, f],
                vec![r, f, h],
                vec![r, f, h],
                vec![r, h, f],
                vec![e],
                vec![e],
                vec![b, t, h],
            ];

            let out_all = execute_artifact_cpu(&lowered.program, &artifact, &param_buffers, &param_shapes);
            let out_raw = out_all.last().expect("out buffer");
            let actual: Vec<f32> = out_raw
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    if is_bf16 {
                        bf16_bits_to_f32(bits)
                    } else {
                        f16_bits_to_f32(bits)
                    }
                })
                .collect();

            // Exact reference
            let mut expected = out_init.clone();
            for bi in 0..(used_cnt as usize) {
                let ei = blocks_arr[bi] as usize;
                let slot = placement_i32[ei];
                if slot == -1 {
                    continue; // Absent -> out untouched
                }
                let (gw, uw, dw, w_slot) = if slot >= 0 {
                    (&rg_ref, &ru_ref, &rd_ref, slot as usize)
                } else {
                    (&eg_ref, &eu_ref, &ed_ref, (-2 - slot) as usize)
                };
                let gs = gate_scale_f32[ei];
                let us = up_scale_f32[ei];
                for lane in 0..t {
                    let ord = order_i32[bi * t + lane];
                    if ord < 0 {
                        continue; // Padding lane -> out untouched
                    }
                    let row = ord as usize;
                    let mut prod_row = vec![0.0f32; f];
                    for fi in 0..f {
                        let mut g_acc = 0.0f32;
                        let mut u_acc = 0.0f32;
                        for ki in 0..h {
                            let x = norm_rounded[row * h + ki];
                            g_acc += x * gw[(w_slot * f + fi) * h + ki];
                            u_acc += x * uw[(w_slot * f + fi) * h + ki];
                        }
                        let g = round_act(g_acc * gs);
                        let u = round_act(u_acc * us);
                        let act = g / (1.0 + (-g).exp());
                        prod_row[fi] = round_act(act * u);
                    }
                    for col in 0..h {
                        let mut d_acc = 0.0f32;
                        for fi in 0..f {
                            d_acc += prod_row[fi] * dw[(w_slot * h + col) * f + fi];
                        }
                        expected[(bi * t + lane) * h + col] = round_act(d_acc);
                    }
                }
            }

            let mut max_err = 0.0f32;
            for (idx, (&got, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
                assert!(
                    got.is_finite(),
                    "{label}/{replay_name}: non-finite output at idx {idx}: {got}"
                );
                let err = (got - exp).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err <= 1e-3,
                    "{label}/{replay_name}: mismatch at idx {idx}: got={got}, expected={exp}, err={err}"
                );
            }
            eprintln!(
                "PASS {label}/{replay_name}: max_err={max_err:.6} (B={b}, used={used_cnt})"
            );
        }
    }
}

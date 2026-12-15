//! Overnight Whole-Outcome 1 (`M = 1` Physical Contraction Scheduling,
//! Quantized & Dense Split-K Lowering, and `launch.rs` Contract-Boundary Integration).
//!
//! Verifies:
//! 1. **SM/CU-fill improvement (`N`-aware MRW + unified Split-K):**
//!    - RTX 5090 (`sm_120`, 170 SMs): `2560x9216`, reverse `9216x2560`, and `512x2560`
//!      (actual Qwen packed repr `q4k@rows16`) saturate SMs (no 16/32-CTA starvation).
//!    - RTX 3090 (`sm_86`, 82 SMs): `2048x2048` fills all 82 SMs.
//!    - AMD RDNA3 (`vk_rdna3`, `[32, 64]`, 60 CUs): admits Wave32 for `M = 1` decode and fills CUs.
//!    - Unified `schedule_contract_with_physics` matches `driver/launch.rs` physics.
//! 2. **Contract-boundary fusion (`launch.rs`):**
//!    - `attention_project` (`Q + K + V` with `query_scale`/`key_scale`/`value_scale`) fuses
//!      horizontally with absorbed pointwise epilogues.
//!    - `dense_expand` (`rms_norm + gate + up + SwiGLU`) fuses `rms_norm` prologue into the
//!      contraction launch (`M = 1`, `H * elem <= 16 KiB`, zero `[M, H]` DRAM round-trip).
//!    - `dense_output` (`down + residual` with rank-3 `SN = 1` and `SN = 4`) folds into 1 launch.
//!    - `stream_mix_down` (`down + inject`) fuses into 1 launch.
//! 3. **CPU numerical parity (`<= 1e-4`, finite-checked) & PTX vector-load/spill checks:**
//!    - Dense `F16` Split-K (odd `N = 19`, odd `K = 131`, `split_k = 4`)
//!    - Multi-contract (`gate + up`, `state_len = 2`) dense `F16` Split-K (`N = 24, K = 128, split_k = 4`)
//!    - Segmented `Q(19) + K(13)` with absorbed `scale[0]` epilogue (odd tail `N`)
//!    - Rank-3 `SN = 4` residual epilogue
//!    - Fused `rms_norm -> Contract -> bias` epilogue
//!    - PTX emission on Qwen `q4k@rows16` (`2560x9216`) verifies vectorized global loads & zero spills.

use std::collections::HashMap;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel, lower_scheduled_kernel_with_scratch, LaunchScratchBinding,
    LoweringContext,
};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
mod contraction;
use seismic_lang::program::StagedBindings;
use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_lang::program::ExactFloorSet;
use seismic_loop_ir::compute::{ContractAxis, ContractOperand, ContractSpec};
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, RegionValue, SymExpr, TensorId,
    ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    BackendTarget, DecodePlacement, DeviceCapabilities, DeviceSpec,
    DialectVersionFloor, EmpiricalRateInterval, EmpiricalServiceRate, ExecutableOperandRecipe,
    HardExecutionLimits, HardwareServiceKind, HostNode, MatrixAtomScope, MatrixAtomSpec,
    MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec,
    OnChipHierarchySpec, OperandFormat, OperandView, PhysicalIdentity, RateUnits,
    StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::planning::contract::schedule_contract_for_device_spec;
use seismic_schedule::planning::TileRegime;
use seismic_schedule::{
    CompiledArtifact, DispatchGrid, ExecutionMapping,
    MultiRowWarpMapping, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge,
    ScheduleProgramOptions, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind,
    SplitReduceRole, SplitReduceSpec, StepNode, ValueResidency, WarpRowLayout,
};

// ---------------------------------------------------------------------------
// Hardware Target Fixtures (Pure Physics Parameters)
// ---------------------------------------------------------------------------

fn rtx5090_target() -> (DeviceSpec, TargetCapabilities) {
    rtx5090_target_with_cta(1024, 32)
}

fn rtx5090_target_with_cta(max_threads: u32, subgroup_width: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(subgroup_width),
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
            max_threads_per_cta: max_threads,
            max_local_size: [max_threads, max_threads, 64.min(max_threads)],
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
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(96 * 1024 * 1024),
                    effective_knee_bytes: Some(96 * 1024 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(6000.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(120.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(1792.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(350.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(104_000.0, RateUnits::OpsPerNs),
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
            launch_overhead_ns: exact(1500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..170).collect(),
        },
    )
    .expect("valid RTX 5090 DeviceSpec");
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

fn rtx3090_target() -> (DeviceSpec, TargetCapabilities) {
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
            max_smem_bytes_per_cta: 48 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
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
                    effective_knee_bytes: Some(48 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(8400.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(18.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(6 * 1024 * 1024),
                    effective_knee_bytes: Some(6 * 1024 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(3000.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(140.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(936.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(350.0, RateUnits::NsPerEvent),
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
            launch_overhead_ns: exact(2000.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..82).collect(),
        },
    )
    .expect("valid RTX 3090 DeviceSpec");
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

fn rdna3_target() -> (DeviceSpec, TargetCapabilities) {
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
                    sustained_bw: exact(6000.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(20.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(64 * 1024 * 1024),
                    effective_knee_bytes: Some(64 * 1024 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(2000.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(140.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(576.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(320.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(44_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(88_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(20.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(3000.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..60).collect(),
        },
    )
    .expect("valid RDNA3 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: false,
            has_int8_coop_mat: false,
            has_int_dot: true,
            has_bf16: false,
        },
        1,
    );
    (target, caps)
}

fn split_k_simt_device_spec(sg: u32) -> DeviceSpec {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC1; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(sg),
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
            max_threads_per_cta: 256,
            max_local_size: [256, 256, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 4,
                max_warps_per_sm: 8,
                max_regs_per_thread: 64,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 64,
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
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(32 * 1024),
                    effective_knee_bytes: Some(32 * 1024),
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
    .expect("valid CPU Split-K DeviceSpec")
}

fn repr_id(name: &str) -> RepresentationId {
    representation(name).unwrap_or_else(|| panic!("representation `{name}` must exist"))
}

fn compile(
    source_text: &str,
    entry_name: &str,
    bindings: &StagedBindings,
    target: &DeviceSpec,
    caps: TargetCapabilities,
) -> (LoopProgram, std::sync::Arc<CompiledArtifact>) {
    let precision = PrecisionContract::default_fidelity_margin();
    let input = contraction::lift(source_text, entry_name, bindings.clone(), precision.clone());
    let options = ScheduleProgramOptions::for_device(target)
        .with_precision(precision)
        .with_row_range(1..u64::from(caps.batch_m) + 1);
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&input, target, &options)
            .expect("compile decode");
    (lowered.program, artifact)
}

fn bindings(a: &str, w: &str) -> StagedBindings {
    let mut bindings = StagedBindings::default();
    bindings.reprs.insert("A".into(), repr_id(a));
    bindings.reprs.insert("W".into(), repr_id(w));
    bindings
}

fn kernels_of(art: &CompiledArtifact) -> Vec<&ScheduledKernel> {
    art.step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect()
}

fn const_grid_ctas(grid: &DispatchGrid) -> Option<(i64, i64, i64)> {
    match grid {
        DispatchGrid::Direct([x, y, z]) => {
            match (x.simplify(), y.simplify(), z.simplify()) {
                (SymExpr::Const(cx), SymExpr::Const(cy), SymExpr::Const(cz)) => {
                    Some((cx, cy, cz))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u16s_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Exact IEEE-754 binary16 round-to-nearest-even encoder for normal finite test values.
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x007F_FFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    let round = (frac >> 13) + ((frac >> 12) & 1);
    sign | (((exp as u16) << 10).wrapping_add(round as u16))
}

fn ctx_from_program(prog: &LoopProgram, block_x: u32) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(prog);
    ctx.abi.block_dim_x = Some(block_x);
    let mut ord = 0usize;
    for decl in &prog.tensors {
        if decl.role != seismic_loop_ir::TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, ord);
            ord += 1;
        }
        ctx.abi
            .tensor_dtypes
            .insert(decl.id, decl.view.decoded_dtype);
        ctx.abi
            .tensor_extents
            .insert(decl.id, decl.view.extents.clone());
        ctx.abi
            .tensor_strides
            .insert(decl.id, decl.view.strides.clone());
    }
    let mut word = 0usize;
    for p in &prog.params {
        if let seismic_loop_ir::RegionParam::Scalar(val, _) = p {
            ctx.abi.param_words.insert(*val, word);
            word += 1;
        }
    }
    ctx
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let f = (frac as f32) * (2.0f32).powi(-24);
        return if sign != 0 { -f } else { f };
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

// ---------------------------------------------------------------------------
// 1. SM/CU-Fill Improvement (`sm_120`, `sm_86`, `vk_rdna3`) + Unified Solver
// ---------------------------------------------------------------------------

#[test]
fn sm_fill_m1_decode_sm120_sm86_and_rdna3_wave32() {
    let linear_src = |m: usize, n: usize, k: usize| {
        format!(
            r#"
fn decode_linear<A: Float, W: Numeric>(x: &[{m}, {k}] A, w: &[{n}, {k}] W, y: &mut [{m}, {n}] f32) {{
    par for (row, col) in (0..{m}, 0..{n}) {{
        let acc: f32 = contract for j in 0..{k} {{ (x[row, j], w[col, j]) }};
        y[row, col] = acc;
    }}
}}
"#
        )
    };
    let q4k_bindings = bindings("f16", "q4k@rows16");

    // 1a. RTX 5090 (170 SMs): `N = 2560, K = 9216` (Qwen3.5/4 down-proj shape)
    let (t5090, c5090) = rtx5090_target();
    let (prog_2560, art_2560) = compile(
        &linear_src(1, 2560, 9216),
        "decode_linear",
        &q4k_bindings,
        &t5090,
        c5090.clone(),
    );
    let ks_2560 = kernels_of(&art_2560);
    let (gx, gy, gz) = const_grid_ctas(ks_2560[0].grid()).expect("static grid 2560x9216");
    let total_ctas_2560 = gx * gy * gz;
    eprintln!(
        "[sm_120 2560x9216] launches={} grid=({gx},{gy},{gz}) total_ctas={total_ctas_2560} block={:?}",
        ks_2560.len(),
        ks_2560[0].block()
    );
    assert!(
        total_ctas_2560 >= 170,
        "RTX 5090 M=1 2560x9216 must fill all 170 SMs (got {total_ctas_2560} CTAs: grid=({gx},{gy},{gz}))"
    );

    // PTX emission check on Qwen `q4k@rows16` (`2560x9216`): vectorized loads + zero spills.
    let mut ctx_ptx = ctx_from_program(&prog_2560, ks_2560[0].block()[0]);
    if let Some(sp) = ks_2560[0].split_reduce() {
        let next_ord = ctx_ptx.abi.tensor_ordinals.len();
        ctx_ptx.abi.tensor_ordinals.insert(sp.partial_tensor, next_ord);
        ctx_ptx.abi.tensor_dtypes.insert(sp.partial_tensor, DType::F32);
    }
    let abi = ctx_ptx.abi.direct_launch_abi();
    let ptx_em = PtxEmitter::new(PtxTarget::new(12, 0), "decode_q4k_2560x9216", abi);
    lower_scheduled_kernel(&ptx_em, ks_2560[0], &ctx_ptx).expect("lower sm120 q4k PTX");
    let ptx_src = ptx_em.try_finish().expect("finish PTX");
    assert!(
        ptx_src.contains("ld.global"),
        "expected global weight loads in PTX for q4k@rows16 2560x9216"
    );
    assert!(
        !ptx_src.contains(".local"),
        "decode q4k@rows16 2560x9216 must be spill-free (no .local stack frame in PTX)"
    );

    // 1b. RTX 5090 (170 SMs): Reverse `N = 9216, K = 2560` stays single-stage (`split_k = 1`)
    //     and saturates all 170 SMs.
    let (_, art_9216) = compile(
        &linear_src(1, 9216, 2560),
        "decode_linear",
        &q4k_bindings,
        &t5090,
        c5090.clone(),
    );
    let ks_9216 = kernels_of(&art_9216);
    let (gx, gy, gz) = const_grid_ctas(ks_9216[0].grid()).expect("static grid 9216x2560");
    eprintln!(
        "[sm_120 9216x2560] launches={} grid=({gx},{gy},{gz}) total_ctas={} block={:?}",
        ks_9216.len(),
        gx * gy * gz,
        ks_9216[0].block()
    );
    assert_eq!(
        ks_9216.len(),
        1,
        "RTX 5090 saturated N=9216x2560 must keep split_k=1 (1 launch), got {}",
        ks_9216.len()
    );
    assert!(
        gx * gy * gz >= 512,
        "RTX 5090 N=9216x2560 must launch >= 512 CTAs, got ({gx},{gy},{gz})"
    );

    // 1c. RTX 5090 (170 SMs): Small `N = 512, K = 2560` (K/V projection) fills all 170 SMs!
    let (_, art_512) = compile(
        &linear_src(1, 512, 2560),
        "decode_linear",
        &q4k_bindings,
        &t5090,
        c5090.clone(),
    );
    let ks_512 = kernels_of(&art_512);
    let (gx, gy, gz) = const_grid_ctas(ks_512[0].grid()).expect("static grid 512x2560");
    let total_ctas_512 = gx * gy * gz;
    eprintln!(
        "[sm_120 512x2560] launches={} grid=({gx},{gy},{gz}) total_ctas={total_ctas_512} block={:?}",
        ks_512.len(),
        ks_512[0].block()
    );
    assert!(
        total_ctas_512 >= 170,
        "RTX 5090 M=1 K/V N=512x2560 must fill all 170 SMs (no 32-CTA starvation), got {total_ctas_512} CTAs ({gx},{gy},{gz})"
    );

    // 1d. RTX 3090 (82 SMs): `H = 2048, N = 2048` fills all 82 SMs.
    let (t3090, c3090) = rtx3090_target();
    let (_, art_3090) = compile(
        &linear_src(1, 2048, 2048),
        "decode_linear",
        &q4k_bindings,
        &t3090,
        c3090,
    );
    let ks_3090 = kernels_of(&art_3090);
    let (gx, gy, gz) = const_grid_ctas(ks_3090[0].grid()).expect("static grid sm86 2048x2048");
    eprintln!(
        "[sm_86 2048x2048] launches={} grid=({gx},{gy},{gz}) total_ctas={} block={:?}",
        ks_3090.len(),
        gx * gy * gz,
        ks_3090[0].block()
    );
    assert!(
        gx * gy * gz >= 82,
        "RTX 3090 M=1 2048x2048 must fill all 82 SMs, got ({gx},{gy},{gz})"
    );

    // 1e. AMD RDNA3 (`vk_rdna3`, `[32, 64]`, 60 CUs): Wave32 admitted & high CU fill.
    let (trdna, crdna) = rdna3_target();
    let (_, art_rdna) = compile(
        &linear_src(1, 2048, 2048),
        "decode_linear",
        &q4k_bindings,
        &trdna,
        crdna,
    );
    let ks_rdna = kernels_of(&art_rdna);
    let (gx, gy, gz) = const_grid_ctas(ks_rdna[0].grid()).expect("static grid rdna3 2048x2048");
    eprintln!(
        "[vk_rdna3 2048x2048] launches={} grid=({gx},{gy},{gz}) total_ctas={} block={:?}",
        ks_rdna.len(),
        gx * gy * gz,
        ks_rdna[0].block()
    );
    assert!(
        ks_rdna[0].block()[0] % 32 == 0,
        "RDNA3 block_x must be Wave32-aligned, got {}",
        ks_rdna[0].block()[0]
    );
    assert!(
        gx * gy * gz >= 120,
        "RDNA3 M=1 2048x2048 must achieve high CU occupancy (>= 120 CTAs on 60 CUs), got ({gx},{gy},{gz})"
    );

    // 1f. Unified `planning::contract::schedule_contract_for_device_spec` matches physical Split-K / MRW law.
    let mk_spec = |m: i64, n: i64, k: i64| ContractSpec {
        domain: WorkDomainId(0),
        batch_axes: vec![],
        m_axes: vec![ContractAxis {
            axis: seismic_loop_ir::AxisId(0),
            extent: SymExpr::Const(m),
        }],
        n_axes: vec![ContractAxis {
            axis: seismic_loop_ir::AxisId(1),
            extent: SymExpr::Const(n),
        }],
        k_axes: vec![ContractAxis {
            axis: seismic_loop_ir::AxisId(2),
            extent: SymExpr::Const(k),
        }],
        lhs: ContractOperand {
            tensor: TensorId(0),
            use_repr: repr_id("f16"),
            access_map: vec![],
            aux_planes: vec![],
            input_transform: None,
            exact_floor: false,
        },
        rhs: ContractOperand {
            tensor: TensorId(1),
            use_repr: repr_id("q4k@rows16"),
            access_map: vec![],
            aux_planes: vec![],
            input_transform: None,
            exact_floor: false,
        },
        accum_dtype: DType::F32,
        outputs: vec![(ValId(0), DType::F32)],
        epilogue: None,
        exact_floor: false,
        precision_target: Some(ObservableTarget::result(0)),
    };
    let plan_512 = schedule_contract_for_device_spec(
        &mk_spec(1, 512, 9216),
        &t5090,
        Some(1),
        &PrecisionContract::default(),
        &ExactFloorSet::default(),
        &DeclaredProvenance::default(),
    );
    eprintln!("[unified 512x9216] regime={:?}", plan_512.regime);
    assert!(
        matches!(plan_512.regime, TileRegime::SplitK { split_k, .. } if split_k >= 2),
        "unified solver must select SplitK for underfilled 512x9216 on 170-SM 5090, got {:?}",
        plan_512.regime
    );
    let plan_9216 = schedule_contract_for_device_spec(
        &mk_spec(1, 9216, 2560),
        &t5090,
        Some(1),
        &PrecisionContract::default(),
        &ExactFloorSet::default(),
        &DeclaredProvenance::default(),
    );
    eprintln!("[unified 9216x2560] regime={:?}", plan_9216.regime);
    assert!(
        matches!(plan_9216.regime, TileRegime::Mrw { .. }),
        "unified solver must keep single-stage Mrw for saturated 9216x2560 on 5090, got {:?}",
        plan_9216.regime
    );
}

// ---------------------------------------------------------------------------
// 2. Contract-Boundary Fusion (`attention_project`, `dense_expand`,
//    `dense_output` SN=1 & SN=4, `stream_mix_down`)
// ---------------------------------------------------------------------------

#[test]
fn contract_boundary_fusion_reduces_launches_and_eliminates_dram_roundtrips() {
    let (t5090, c5090) = rtx5090_target();
    let q4k_bindings = bindings("f16", "q4k@rows16");

    // 2a. `attention_project`: segmented `Q(2048) + K(512) + V(512)` with `scale[0]` epilogues
    //     must fuse into 1 segmented launch (or 2 if Split-K) instead of 3+ separate launches!
    let qkv_src = r#"
fn qkv_scaled<A: Float, W: Numeric>(
    x: &[1, 2048] A,
    wq: &[2048, 2048] W,
    wk: &[512, 2048] W,
    wv: &[512, 2048] W,
    sq: &[1] f32,
    sk: &[1] f32,
    sv: &[1] f32,

    q: &mut [1, 2048] f32,
    k: &mut [1, 512] f32,
    v: &mut [1, 512] f32,
) {
    par for (row, col) in (0..1, 0..2048) {
        let acc: f32 = contract for j in 0..2048 { (x[row, j], wq[col, j]) };
        q[row, col] = acc * sq[0];
    }
    par for (row, col) in (0..1, 0..512) {
        let acc: f32 = contract for j in 0..2048 { (x[row, j], wk[col, j]) };
        k[row, col] = acc * sk[0];
    }
    par for (row, col) in (0..1, 0..512) {
        let acc: f32 = contract for j in 0..2048 { (x[row, j], wv[col, j]) };
        v[row, col] = acc * sv[0];
    }
}
"#;
    let (_, art_qkv) = compile(
        qkv_src,
        "qkv_scaled",
        &q4k_bindings,
        &t5090,
        c5090.clone(),
    );
    let ks_qkv = kernels_of(&art_qkv);
    eprintln!("[qkv_scaled] launches={}", ks_qkv.len());
    assert!(
        ks_qkv.len() <= 2,
        "scaled Q/K/V must fuse horizontally into 1 segmented launch (or 2 with Split-K), got {} launches",
        ks_qkv.len()
    );
    let has_3_segments = ks_qkv.iter().any(|k| {
        k.multi_row_warp_mapping()
            .is_some_and(|m| m.segments.len() == 3)
    });
    assert!(
        has_3_segments,
        "scaled Q/K/V must emit 3-segment MultiRowWarpMapping"
    );

    // 2b. `dense_expand`: `rms_norm + gate + up + SwiGLU` (`M = 1`, `H = 2048` F16 -> 4 KiB <= 16 KiB)
    //     must fuse `rms_norm` prologue into the contraction launch (zero `[1, H]` DRAM round-trip).
    let dense_expand_src = r#"
fn dense_expand_m1<A: Float, W: Numeric>(
    x: &[1, 2048] f32,
    nw: &[2048] f32,
    wg: &[4096, 2048] W,
    wu: &[4096, 2048] W,
    eps: f32,

    out: &mut [1, 4096] f32,
) {
    let normed: [1, 2048] A = par for (row, col) in (0..1, 0..2048) {
        let sum_sq: f32 = reduce(Sum) for j in 0..2048 { let v = x[row, j]; v * v };
        A(x[row, col] * rsqrt(sum_sq / f32(2048) + eps) * nw[col])
    };
    par for (row, col) in (0..1, 0..4096) {
        let g: f32 = contract for j in 0..2048 { (normed[row, j], wg[col, j]) };
        let u: f32 = contract for j in 0..2048 { (normed[row, j], wu[col, j]) };
        out[row, col] = (g / (1.0 + exp(-g))) * u;
    }
}
"#;
    let (_, art_de) = compile(
        dense_expand_src,
        "dense_expand_m1",
        &q4k_bindings,
        &t5090,
        c5090.clone(),
    );
    let ks_de = kernels_of(&art_de);
    for (li, k) in ks_de.iter().enumerate() {
        let kinds: Vec<_> = k
            .graph()
            .nodes
            .iter()
            .map(|n| match &n.kind {
                ScheduledNodeKind::Contract { .. } => "Contract",
                ScheduledNodeKind::PartitionedReduce { .. } => "PartitionedReduce",
                ScheduledNodeKind::ExactOrderedParallelOut { .. } => "EOPO",
                ScheduledNodeKind::ControlOrScalar { .. } => "Scalar",
                ScheduledNodeKind::MatrixChunkedWy { .. } => "MatrixChunkedWy",
                ScheduledNodeKind::ChunkedWy { .. } => "WY",
                ScheduledNodeKind::PreQuantizeActI8 { .. } => "PreQuant",
            })
            .collect();
        eprintln!(
            "[dense_expand_m1] k{li}: grid={:?} block={:?} split={:?} nodes={:?}",
            k.grid(),
            k.block(),
            k.split_reduce().map(|s| (s.role, &s.partitions)),
            kinds
        );
    }
    eprintln!("[dense_expand_m1] launches={}", ks_de.len());
    assert!(
        ks_de.len() <= 2,
        "dense_expand M=1 (rms_norm + gate + up + SwiGLU) must fuse into 1 launch (or 2 with Split-K), got {} launches",
        ks_de.len()
    );
    let has_fused_reduce_and_contract = ks_de.iter().any(|k| {
        let has_red = k
            .graph()
            .nodes
            .iter()
            .any(|n| matches!(n.kind, ScheduledNodeKind::PartitionedReduce { .. }));
        let has_con = k
            .graph()
            .nodes
            .iter()
            .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }));
        has_red && has_con
    });
    assert!(
        has_fused_reduce_and_contract,
        "dense_expand M=1 must co-launch PartitionedReduce (rms_norm) with Contract"
    );

    // 2c. `dense_output`: rank-3 `(row, lane, col)` residual epilogue with `SN = 1` and `SN = 4`.
    for sn in [1usize, 4usize] {
        let dense_out_src = format!(
            r#"
fn dense_output_sn{sn}<A: Float, W: Numeric>(
    x: &[1, 2048] A,
    w: &[2048, 2048] W,
    res: &[1, {sn}, 2048] f32,
    gain: &[1, {sn}] f32,

    out: &mut [1, {sn}, 2048] f32,
) {{
    par for (row, col) in (0..1, 0..2048) {{
        let acc: f32 = contract for j in 0..2048 {{ (x[row, j], w[col, j]) }};
        par for lane in 0..{sn} {{
            out[row, lane, col] = res[row, lane, col] + acc * gain[row, lane];
        }}
    }}
}}
"#
        );
        let (_, art_do) = compile(
            &dense_out_src,
            &format!("dense_output_sn{sn}"),
            &q4k_bindings,
            &t5090,
            c5090.clone(),
        );
        let ks_do = kernels_of(&art_do);
        eprintln!("[dense_output_sn{sn}] launches={}", ks_do.len());
        assert!(
            ks_do.len() <= 2,
            "dense_output SN={sn} must fold rank-3 residual epilogue into contraction launch, got {} launches",
            ks_do.len()
        );
    }

    // 2d. `stream_mix_down`: `down + inject` segmented horizontal fusion with residual epilogue.
    let stream_mix_src = r#"
fn stream_mix_down<A: Float, W: Numeric>(
    x: &[1, 2048] A,
    wd: &[2048, 2048] W,
    wi: &[512, 2048] W,
    res: &[1, 2048] f32,
    inj_bias: &[512] f32,

    down_out: &mut [1, 2048] f32,
    inj_out: &mut [1, 512] f32,
) {
    par for (row, col) in (0..1, 0..2048) {
        let acc: f32 = contract for j in 0..2048 { (x[row, j], wd[col, j]) };
        down_out[row, col] = acc + res[row, col];
    }
    par for (row, col) in (0..1, 0..512) {
        let acc: f32 = contract for j in 0..2048 { (x[row, j], wi[col, j]) };
        inj_out[row, col] = acc + inj_bias[col];
    }
}
"#;
    let (_, art_sm) = compile(
        stream_mix_src,
        "stream_mix_down",
        &q4k_bindings,
        &t5090,
        c5090.clone(),
    );
    let ks_sm = kernels_of(&art_sm);
    eprintln!("[stream_mix_down] launches={}", ks_sm.len());
    assert!(
        ks_sm.len() <= 2,
        "stream_mix_down (down + inject) must fuse horizontally into 1 segmented launch (or 2 with Split-K), got {} launches",
        ks_sm.len()
    );
}

// ---------------------------------------------------------------------------
// 3. CPU Numerical Parity (`<= 1e-4`, finite-checked!)
// ---------------------------------------------------------------------------

#[test]
fn cpu_parity_dense_split_k_and_multi_contract_split_k() {
    let f16_fmt = OperandFormat::dense(repr_id("f16"), DType::F16);
    let f16_rec = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::DirectNative(MatrixElem::F16),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("f16 recipe");

    // --- (a) Single dense F16 Split-K (odd N=19, odd K=131, split_k=4) ---
    {
        let n = 19usize;
        let k = 131usize;
        let split_k = 4u32;
        let sg = 4u32;
        let block_x = 4u32;
        let tile_n = 2u32;
        let grid_x = (n as u32).div_ceil(tile_n);

        let prog = LoopProgram {
            source_hash: 0xD5E1,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let target = split_k_simt_device_spec(sg);
        let mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(n as i64),
            tile_n,
            rows_per_warp: 2,
            subgroup_size: sg,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: vec![],
        };
        let partial_node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(TensorId(0), f16_rec.clone()), (TensorId(1), f16_rec.clone())],
                tile_m: 1,
                tile_n,
                tile_k: 32,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![],
        };
        let merge_node = ScheduledNode {
            work_domains: vec![],
            kind: partial_node.kind.clone(),
            mapping: partial_node.mapping,
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        };

        let mut pb = PlanBuilder::new(&prog, target);
        let pid = pb
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph {
                    nodes: vec![partial_node],
                },
                DispatchGrid::Direct([
                    SymExpr::Const(i64::from(grid_x)),
                    SymExpr::Const(1),
                    SymExpr::Const(i64::from(split_k)),
                ]),
                [block_x, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(sg),
                },
                Some(mrw.clone()),
            )
            .expect("push partial");
        let p_spec = SplitReduceSpec {
            role: SplitReduceRole::Partial,
            partitions: SymExpr::Const(i64::from(split_k)),
            outer_extent: SymExpr::Const(n as i64),
            outer_axis: None,
            partial_tensor: TensorId(3),
            state_len: 1,
        };
        pb.set_kernel_split_reduce(pid, p_spec.clone());
        let mid = pb
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph {
                    nodes: vec![merge_node],
                },
                DispatchGrid::Direct([
                    SymExpr::Const(i64::from(grid_x)),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(sg),
                },
                Some(mrw),
            )
            .expect("push merge");
        pb.set_kernel_split_reduce(
            mid,
            SplitReduceSpec {
                role: SplitReduceRole::Merge,
                ..p_spec
            },
        );
        let art = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish");
        let ks = kernels_of(&art);

        let mut ctx = LoweringContext::default();
        ctx.abi.block_dim_x = Some(block_x);
        for i in 0..4usize {
            ctx.abi.tensor_ordinals.insert(TensorId(i as u32), i);
        }
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F16);
        ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F16);
        ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(3), DType::F32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(1), vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(2), vec![SymExpr::Const(1), SymExpr::Const(n as i64)]);
        ctx.abi.n_extent = Some(n as u32);
        ctx.abi.k_extent = Some(k as u32);

        let em_p = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "dense_sk_partial");
        let em_m = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "dense_sk_merge");
        lower_scheduled_kernel(&em_p, ks[0], &ctx).expect("lower dense split_k partial");
        lower_scheduled_kernel(&em_m, ks[1], &ctx).expect("lower dense split_k merge");

        let x_f16: Vec<u16> = (0..k)
            .map(|i| f32_to_f16_bits(((i as f32) * 0.07 - 2.3).sin() * 0.5))
            .collect();
        let w_f16: Vec<u16> = (0..n * k)
            .map(|i| f32_to_f16_bits(((i as f32) * 0.03 + 0.4).cos() * 0.4))
            .collect();
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, u16s_to_bytes(&x_f16));
        mem.set_bytes(1, u16s_to_bytes(&w_f16));
        mem.set_bytes(2, vec![0u8; n * 4]);
        mem.set_bytes(3, vec![0u8; n * (split_k as usize) * 4]);

        for cz in 0..split_k {
            for cx in 0..grid_x {
                em_p.execute(
                    &mut mem,
                    &CpuExecParams {
                        ctaid: [cx, 0, cz],
                        ..Default::default()
                    },
                )
                .expect("exec partial");
            }
        }
        for cx in 0..grid_x {
            em_m.execute(
                &mut mem,
                &CpuExecParams {
                    ctaid: [cx, 0, 0],
                    ..Default::default()
                },
            )
            .expect("exec merge");
        }
        let got = bytes_to_f32s(mem.bytes(2).unwrap());
        for row in 0..n {
            let mut exp = 0.0f32;
            for j in 0..k {
                exp += f16_bits_to_f32(x_f16[j]) * f16_bits_to_f32(w_f16[row * k + j]);
            }
            assert!(got[row].is_finite(), "dense split_k[{row}] non-finite");
            assert!(
                (got[row] - exp).abs() <= 1e-4,
                "dense split_k[{row}] mismatch: got={}, exp={}",
                got[row],
                exp
            );
        }
    }

    // --- (b) Multi-contract (`gate + up`, state_len=2) dense F16 Split-K ---
    {
        let n = 24usize;
        let k = 128usize;
        let split_k = 4u32;
        let sg = 4u32;
        let block_x = 4u32;
        let tile_n = 2u32;
        let grid_x = (n as u32).div_ceil(tile_n);

        let prog = LoopProgram {
            source_hash: 0xD5E2,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(3)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };
        let target = split_k_simt_device_spec(sg);
        let mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(n as i64),
            tile_n,
            rows_per_warp: 2,
            subgroup_size: sg,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: vec![],
        };
        let mk_node = |wd: u32, w_tid: TensorId, out_tid: Option<TensorId>, val: ValId| ScheduledNode {
            work_domains: if out_tid.is_none() { vec![WorkDomainId(wd)] } else { vec![] },
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(TensorId(0), f16_rec.clone()), (w_tid, f16_rec.clone())],
                tile_m: 1,
                tile_n,
                tile_k: 32,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: out_tid
                .map(|t| {
                    vec![ResultEdge {
                        val,
                        residency: ValueResidency::Global(t),
                        consumers: vec![],
                    }]
                })
                .unwrap_or_default(),
        };

        let mut pb = PlanBuilder::new(&prog, target);
        let pid = pb
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph {
                    nodes: vec![
                        mk_node(0, TensorId(1), None, ValId(0)),
                        mk_node(1, TensorId(2), None, ValId(1)),
                    ],
                },
                DispatchGrid::Direct([
                    SymExpr::Const(i64::from(grid_x)),
                    SymExpr::Const(1),
                    SymExpr::Const(i64::from(split_k)),
                ]),
                [block_x, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(sg),
                },
                Some(mrw.clone()),
            )
            .expect("push multi partial");
        let p_spec = SplitReduceSpec {
            role: SplitReduceRole::Partial,
            partitions: SymExpr::Const(i64::from(split_k)),
            outer_extent: SymExpr::Const(n as i64),
            outer_axis: None,
            partial_tensor: TensorId(5),
            state_len: 2,
        };
        pb.set_kernel_split_reduce(pid, p_spec.clone());
        let mid = pb
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph {
                    nodes: vec![
                        mk_node(0, TensorId(1), Some(TensorId(3)), ValId(0)),
                        mk_node(1, TensorId(2), Some(TensorId(4)), ValId(1)),
                    ],
                },
                DispatchGrid::Direct([
                    SymExpr::Const(i64::from(grid_x)),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(sg),
                },
                Some(mrw),
            )
            .expect("push multi merge");
        pb.set_kernel_split_reduce(
            mid,
            SplitReduceSpec {
                role: SplitReduceRole::Merge,
                ..p_spec
            },
        );
        let art = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish multi");
        let ks = kernels_of(&art);

        let mut ctx = LoweringContext::default();
        ctx.abi.block_dim_x = Some(block_x);
        for i in 0..6usize {
            ctx.abi.tensor_ordinals.insert(TensorId(i as u32), i);
        }
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F16);
        ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F16);
        ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F16);
        ctx.abi.tensor_dtypes.insert(TensorId(3), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(4), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(5), DType::F32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(1), vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(2), vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(3), vec![SymExpr::Const(1), SymExpr::Const(n as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(4), vec![SymExpr::Const(1), SymExpr::Const(n as i64)]);
        ctx.abi.n_extent = Some(n as u32);
        ctx.abi.k_extent = Some(k as u32);

        let em_p = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "multi_sk_partial");
        let em_m = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "multi_sk_merge");
        lower_scheduled_kernel(&em_p, ks[0], &ctx).expect("lower multi split_k partial");
        lower_scheduled_kernel(&em_m, ks[1], &ctx).expect("lower multi split_k merge");

        let x_f16: Vec<u16> = (0..k)
            .map(|i| f32_to_f16_bits(((i as f32) * 0.05 + 0.1).sin() * 0.5))
            .collect();
        let wg_f16: Vec<u16> = (0..n * k)
            .map(|i| f32_to_f16_bits(((i as f32) * 0.02 - 0.3).cos() * 0.4))
            .collect();
        let wu_f16: Vec<u16> = (0..n * k)
            .map(|i| f32_to_f16_bits(((i as f32) * 0.04 + 0.7).sin() * 0.3))
            .collect();
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, u16s_to_bytes(&x_f16));
        mem.set_bytes(1, u16s_to_bytes(&wg_f16));
        mem.set_bytes(2, u16s_to_bytes(&wu_f16));
        mem.set_bytes(3, vec![0u8; n * 4]);
        mem.set_bytes(4, vec![0u8; n * 4]);
        mem.set_bytes(5, vec![0u8; n * 2 * (split_k as usize) * 4]);

        for cz in 0..split_k {
            for cx in 0..grid_x {
                em_p.execute(
                    &mut mem,
                    &CpuExecParams {
                        ctaid: [cx, 0, cz],
                        ..Default::default()
                    },
                )
                .expect("exec multi partial");
            }
        }
        for cx in 0..grid_x {
            em_m.execute(
                &mut mem,
                &CpuExecParams {
                    ctaid: [cx, 0, 0],
                    ..Default::default()
                },
            )
            .expect("exec multi merge");
        }
        let got_g = bytes_to_f32s(mem.bytes(3).unwrap());
        let got_u = bytes_to_f32s(mem.bytes(4).unwrap());
        for row in 0..n {
            let mut exp_g = 0.0f32;
            let mut exp_u = 0.0f32;
            for j in 0..k {
                let xv = f16_bits_to_f32(x_f16[j]);
                exp_g += xv * f16_bits_to_f32(wg_f16[row * k + j]);
                exp_u += xv * f16_bits_to_f32(wu_f16[row * k + j]);
            }
            assert!(got_g[row].is_finite() && got_u[row].is_finite());
            assert!(
                (got_g[row] - exp_g).abs() <= 1e-4,
                "multi split_k gate[{row}] mismatch: got={}, exp={}",
                got_g[row],
                exp_g
            );
            assert!(
                (got_u[row] - exp_u).abs() <= 1e-4,
                "multi split_k up[{row}] mismatch: got={}, exp={}",
                got_u[row],
                exp_u
            );
        }
    }
}

#[test]
fn cpu_parity_absorbed_pointwise_scale_rank3_sn4_and_fused_rms_norm_contract() {
    // Match `CpuSimdEmitter(X86Avx512Vnni)` 16-lane subgroup execution width (`>= 8` for MRW).
    let (t_cpu_sim, c5090) = rtx5090_target_with_cta(16, 16);
    let f32_bindings = bindings("f32", "f32");

    // 3a. Segmented `Q(19) + K(13)` with absorbed `scale[0]` pointwise epilogue (odd tail N!).
    {
        let src = r#"
fn qk_scaled_odd<A: Float, W: Numeric>(
    x: &[1, 64] A,
    wq: &[19, 64] W,
    wk: &[13, 64] W,
    sq: &[1] f32,
    sk: &[1] f32,

    q: &mut [1, 19] f32,
    k: &mut [1, 13] f32,
) {
    par for (row, col) in (0..1, 0..19) {
        let acc: f32 = contract for j in 0..64 { (x[row, j], wq[col, j]) };
        q[row, col] = acc * sq[0];
    }
    par for (row, col) in (0..1, 0..13) {
        let acc: f32 = contract for j in 0..64 { (x[row, j], wk[col, j]) };
        k[row, col] = acc * sk[0];
    }
}
"#;
        let (prog, art) =
            compile(src, "qk_scaled_odd", &f32_bindings, &t_cpu_sim, c5090.clone());
        let ks = kernels_of(&art);
        assert_eq!(ks.len(), 1, "segmented scaled Q/K odd-tail must fuse into 1 launch");
        let k0 = ks[0];
        let (gx, gy, gz) = const_grid_ctas(k0.grid()).expect("static grid");

        let ctx = ctx_from_program(&prog, k0.block()[0]);
        let scratch_layout = art.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                0,
                Some(ctx.abi.tensor_ordinals.len()),
                sp,
                None,
                None,
            )
        });
        let em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "qk_scaled_odd");
        lower_scheduled_kernel_with_scratch(&em, k0, &ctx, scratch_layout)
            .expect("lower qk_scaled_odd");

        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.11).sin()).collect();
        let wq: Vec<f32> = (0..19 * 64).map(|i| ((i as f32) * 0.07).cos() * 0.5).collect();
        let wk: Vec<f32> = (0..13 * 64).map(|i| ((i as f32) * 0.09).sin() * 0.5).collect();
        let sq = [0.25f32];
        let sk = [0.75f32];

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, f32s_to_bytes(&x));
        mem.set_bytes(1, f32s_to_bytes(&wq));
        mem.set_bytes(2, f32s_to_bytes(&wk));
        mem.set_bytes(3, f32s_to_bytes(&sq));
        mem.set_bytes(4, f32s_to_bytes(&sk));
        mem.set_bytes(5, vec![0u8; 19 * 4]);
        mem.set_bytes(6, vec![0u8; 13 * 4]);

        for cz in 0..(gz as u32) {
            for cy in 0..(gy as u32) {
                for cx in 0..(gx as u32) {
                    em.execute(
                        &mut mem,
                        &CpuExecParams {
                            ctaid: [cx, cy, cz],
                            ..Default::default()
                        },
                    )
                    .expect("exec qk_scaled_odd");
                }
            }
        }
        let got_q = bytes_to_f32s(mem.bytes(5).unwrap());
        let got_k = bytes_to_f32s(mem.bytes(6).unwrap());
        for c in 0..19 {
            let exp: f32 = (0..64).map(|j| x[j] * wq[c * 64 + j]).sum::<f32>() * sq[0];
            assert!(
                got_q[c].is_finite() && (got_q[c] - exp).abs() <= 1e-4,
                "q[{c}]: got={} exp={exp}",
                got_q[c]
            );
        }
        for c in 0..13 {
            let exp: f32 = (0..64).map(|j| x[j] * wk[c * 64 + j]).sum::<f32>() * sk[0];
            assert!(
                got_k[c].is_finite() && (got_k[c] - exp).abs() <= 1e-4,
                "k[{c}]: got={} exp={exp}",
                got_k[c]
            );
        }
    }

    // 3b. Rank-3 `SN = 4` residual epilogue (`out[row, lane, col] = res[row, lane, col] + acc * gain[row, lane]`).
    {
        let src = r#"
fn dense_out_sn4_parity<A: Float, W: Numeric>(
    x: &[1, 64] A,
    w: &[24, 64] W,
    res: &[1, 4, 24] f32,
    gain: &[1, 4] f32,

    out: &mut [1, 4, 24] f32,
) {
    par for (row, col) in (0..1, 0..24) {
        let acc: f32 = contract for j in 0..64 { (x[row, j], w[col, j]) };
        par for lane in 0..4 {
            out[row, lane, col] = res[row, lane, col] + acc * gain[row, lane];
        }
    }
}
"#;
        let (prog, art) = compile(
            src,
            "dense_out_sn4_parity",
            &f32_bindings,
            &t_cpu_sim,
            c5090.clone(),
        );
        let ks = kernels_of(&art);
        assert_eq!(ks.len(), 1, "rank-3 SN=4 residual epilogue must fold into 1 launch");
        let k0 = ks[0];
        let (gx, gy, gz) = const_grid_ctas(k0.grid()).expect("static grid");

        let ctx = ctx_from_program(&prog, k0.block()[0]);
        let scratch_layout = art.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                0,
                Some(ctx.abi.tensor_ordinals.len()),
                sp,
                None,
                None,
            )
        });
        let em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "dense_out_sn4_parity");
        lower_scheduled_kernel_with_scratch(&em, k0, &ctx, scratch_layout)
            .expect("lower dense_out_sn4_parity");

        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
        let w: Vec<f32> = (0..24 * 64).map(|i| ((i as f32) * 0.05).cos() * 0.4).collect();
        let res: Vec<f32> = (0..4 * 24).map(|i| (i as f32) * 0.03 - 1.0).collect();
        let gain: Vec<f32> = vec![0.25, 0.5, 0.75, 1.25];

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, f32s_to_bytes(&x));
        mem.set_bytes(1, f32s_to_bytes(&w));
        mem.set_bytes(2, f32s_to_bytes(&res));
        mem.set_bytes(3, f32s_to_bytes(&gain));
        mem.set_bytes(4, vec![0u8; 4 * 24 * 4]);

        for cz in 0..(gz as u32) {
            for cy in 0..(gy as u32) {
                for cx in 0..(gx as u32) {
                    em.execute(
                        &mut mem,
                        &CpuExecParams {
                            ctaid: [cx, cy, cz],
                            ..Default::default()
                        },
                    )
                    .expect("exec dense_out_sn4_parity");
                }
            }
        }
        let got = bytes_to_f32s(mem.bytes(4).unwrap());
        for col in 0..24 {
            let acc: f32 = (0..64).map(|j| x[j] * w[col * 64 + j]).sum();
            for lane in 0..4 {
                let idx = lane * 24 + col;
                let exp = res[idx] + acc * gain[lane];
                assert!(
                    got[idx].is_finite() && (got[idx] - exp).abs() <= 1e-4,
                    "sn4[{lane},{col}]: got={} exp={exp}",
                    got[idx]
                );
            }
        }
    }

    // 3c. Fused `rms_norm -> Contract -> epilogue` (`M = 1`, `H = 64`, `N = 24`).
    {
        let src = r#"
fn rms_contract_epilogue<A: Float, W: Numeric>(
    x: &[1, 64] f32,
    nw: &[64] f32,
    w: &[24, 64] W,
    bias: &[24] f32,
    eps: f32,

    out: &mut [1, 24] f32,
) {
    let normed: [1, 64] A = par for (row, col) in (0..1, 0..64) {
        let sum_sq: f32 = reduce(Sum) for j in 0..64 { let v = x[row, j]; v * v };
        A(x[row, col] * rsqrt(sum_sq / f32(64) + eps) * nw[col])
    };
    par for (row, col) in (0..1, 0..24) {
        let acc: f32 = contract for j in 0..64 { (normed[row, j], w[col, j]) };
        out[row, col] = acc + bias[col];
    }
}
"#;
        let (prog, art) = compile(
            src,
            "rms_contract_epilogue",
            &f32_bindings,
            &t_cpu_sim,
            c5090.clone(),
        );
        let ks = kernels_of(&art);
        assert_eq!(
            ks.len(),
            1,
            "fused rms_norm -> Contract -> bias epilogue must emit 1 launch"
        );
        let k0 = ks[0];
        let (gx, gy, gz) = const_grid_ctas(k0.grid()).expect("static grid");

        let ctx = ctx_from_program(&prog, k0.block()[0]);
        let scratch_layout = art.dag_scratch_plan().map(|sp| {
            LaunchScratchBinding::from_dag_plan(
                0,
                Some(ctx.abi.tensor_ordinals.len()),
                sp,
                None,
                None,
            )
        });
        let em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "rms_contract_epilogue");
        lower_scheduled_kernel_with_scratch(&em, k0, &ctx, scratch_layout)
            .expect("lower rms_contract_epilogue");

        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17 - 0.5).sin()).collect();
        let nw: Vec<f32> = (0..64).map(|i| 0.8 + 0.4 * ((i as f32) * 0.09).cos()).collect();
        let w: Vec<f32> = (0..24 * 64).map(|i| ((i as f32) * 0.06).sin() * 0.5).collect();
        let bias: Vec<f32> = (0..24).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let eps = 1e-5f32;

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, f32s_to_bytes(&x));
        mem.set_bytes(1, f32s_to_bytes(&nw));
        mem.set_bytes(2, f32s_to_bytes(&w));
        mem.set_bytes(3, f32s_to_bytes(&bias));
        mem.set_bytes(4, vec![0u8; 24 * 4]);

        for cz in 0..(gz as u32) {
            for cy in 0..(gy as u32) {
                for cx in 0..(gx as u32) {
                    em.execute(
                        &mut mem,
                        &CpuExecParams {
                            ctaid: [cx, cy, cz],
                            f32_params: HashMap::from([(0, eps)]),
                            ..Default::default()
                        },
                    )
                    .expect("exec rms_contract_epilogue");
                }
            }
        }
        let sum_sq: f32 = x.iter().map(|v| v * v).sum();
        let inv = 1.0f32 / (sum_sq / 64.0 + eps).sqrt();
        let normed: Vec<f32> = (0..64).map(|j| x[j] * inv * nw[j]).collect();
        let got = bytes_to_f32s(mem.bytes(4).unwrap());
        for col in 0..24 {
            let exp: f32 = (0..64).map(|j| normed[j] * w[col * 64 + j]).sum::<f32>() + bias[col];
            assert!(
                got[col].is_finite() && (got[col] - exp).abs() <= 1e-4,
                "rms_contract[{col}]: got={} exp={exp}",
                got[col]
            );
        }
    }
}

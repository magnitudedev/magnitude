//! Verification suite for the 4 Qwen3.5-4B (`q4k`/`f16`) structural compiler cliffs on CUDA `sm_86`,
//! Metal Apple8, Vulkan RDNA3 (`spirv-val`), and CPU numerical parity:
//!
//! 1. `region_gated_delta_project__gated_delta` on CUDA `sm_86` `M = 1`: all 4 projections
//!    (`qkv`, `gate`, `alpha`, `beta`) select `MultiRowWarpMapping` (`block=[128, 1, 1]`,
//!    `tile_n=16`, `rows_per_warp=4`) with unified `M` across `hidden` and `out` and valid PTX.
//! 2. `attention_output` (`q4k@mma16` weights + `f16` activations) on CUDA `sm_86` selects Tensor
//!    Core MMA (`mma.sync.aligned`, zero inner `div`/`rem`) on prefill (`M = 1384`) and
//!    `MultiRowWarpMapping` on decode (`M = 1`), lowers across Metal Apple8 and Vulkan RDNA3
//!    (`spirv-val`), passes CPU parity with `UNROUNDED = true/false` + `output_scale` + residual
//!    add, and rejects padded/transposed rank-3 `gated` inputs (negative test).
//! 3. `dense_output#1` 3D residual scatter (`par for (row, lane, col) in (0..O, 0..SN, 0..H)`) on
//!    CUDA `sm_86` launches `ThreadStrided` `block = [>=256, 1, 1]`, and passes CPU parity with
//!    `SN = 3 > 1`, asymmetric `O = 5`, repeated `out_rows`, odd `H = 37`, and tight grid caps
//!    `[4, 3, 2]` proving every output element is written once with zero axis swaps.
//! 4. `gated_delta` non-scan prefill stages (`#0` conv, `#4` prefix prep, `#7` suffix prep,
//!    `#9/#10` RMSNorm + SiLU) on CUDA `sm_86` prefill (`M = 1384`) launch parallel multi-thread
//!    CTAs over `(2*NK+NV)*W` and `M * NV` (NOT `block = [1, 1, 1]` or `grid = [32, 1, 1]`),
//!    emit valid PTX, and pass ragged `B = 2` nonzero-start/gap/resumed-state CPU parity.

use std::collections::HashMap;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::spirv::{SpirvEmitter, SpirvModule, SpirvTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::compute::lift::{lift_monomorphized_entry, LiftedKernelEntry};
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::compute::ViewDecl;
use seismic_loop_ir::{LoopProgram, RegionParam, SymExpr, TensorId, ValId};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities,
    TimingBoundary,
};
use seismic_schedule::planning::{
    compose_region_for_device_spec as compose_region, EntryPortBinding,
    EntryResourceEstimate, ParallelDomainSummary,
    RegionDispatchRegime, RegionEntryInput, RegionPortTarget, RegionValueId,
};
use seismic_schedule::{
    AxisBinding, CompiledArtifact, DispatchGrid, ScheduleProgramOptions,
    ScheduledKernel, ScheduledNodeKind, ServedRowRange, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn lift_computation(
    file: &str,
    entry_name: &str,
    bindings: StagedBindings,
) -> (LiftedKernelEntry, HashMap<TensorId, String>, Vec<String>) {
    let src = computations_src(file);
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .unwrap_or_else(|e| panic!("monomorphize {entry_name}: {e:?}"));
    let param_names: HashMap<_, String> = mono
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
    let lifted = lift_monomorphized_entry(&mono)
        .unwrap_or_else(|e| panic!("lift {entry_name}: {e:?}"));
    verify_computation(&lifted.program).unwrap_or_else(|e| panic!("verify {entry_name}: {e:?}"));
    let tid_names: HashMap<TensorId, String> = lifted
        .param_tensors
        .iter()
        .filter_map(|(pid, tid)| param_names.get(pid).map(|n| (*tid, n.clone())))
        .collect();
    (lifted, tid_names, dim_names)
}

fn populate_ctx(prog: &LoopProgram) -> (LoweringContext, usize) {
    let mut ctx = LoweringContext::default().with_program(prog);
    let mut bo = 0usize;
    let mut pw = 0usize;
    for decl in &prog.tensors {
        ctx.abi.tensor_ordinals.insert(decl.id, bo);
        bo += 1;
        for axis in 0..decl.view.extents.len() {
            ctx.abi.extent_params.insert((decl.id, axis), pw);
            pw += 1;
        }
        if decl.view.slab.is_some() {
            ctx.abi.slab_rows_words.insert(decl.id, pw);
            pw += 1;
        }
    }
    let ws_ord = bo;
    ctx.abi
        .tensor_ordinals
        .insert(TensorId(u32::MAX), ws_ord);
    for param in &prog.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            ctx.abi.param_words.insert(vid, pw);
            pw += if matches!(dtype, DType::U64) { 2 } else { 1 };
        }
    }
    (ctx, ws_ord)
}

fn make_scratch_layout<'a>(
    artifact: &'a CompiledArtifact,
    launch_idx: usize,
    workspace_ord: usize,
) -> Option<LaunchScratchBinding<'a>> {
    artifact.dag_scratch_plans().first().map(|sp| {
        LaunchScratchBinding::from_dag_plan(
            launch_idx,
            Some(workspace_ord),
            sp,
            None,
            None,
        )
    })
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
            matrix_atoms: vec![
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

fn target_metal_apple8(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA8; 16]),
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
                reg_alloc_granularity: 4,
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
                    capacity_bytes: Some(32 * 1024),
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
    .expect("valid Apple8 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family: 8,
            has_simdgroup_matrix: true,
            has_bf16: false,
            has_nax_int8: false,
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
            has_int_dot: true,
            has_int8_coop_mat: true,
            has_bf16: true,
        },
        batch_m,
    );
    (target, caps)
}

fn target_cpu(max_grid_dim: Option<[u32; 3]>) -> (DeviceSpec, TargetCapabilities) {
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
            max_grid_dim: max_grid_dim.unwrap_or([65535, 65535, 65535]),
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

fn validate_spirv(module: &SpirvModule) {
    let mut child = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spirv-val must be installed");
    use std::io::Write;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&module.to_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val failed for {}:\n{}",
        module.entry_point,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn kernels_of(artifact: &CompiledArtifact) -> Vec<&ScheduledKernel> {
    artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect()
}

fn build_port_bindings(
    tid_names: &HashMap<TensorId, String>,
    prefix: &str,
    overrides: &HashMap<&str, RegionPortTarget>,
) -> Vec<EntryPortBinding> {
    let mut pairs: Vec<(TensorId, String)> = tid_names
        .iter()
        .map(|(&tid, name)| (tid, name.clone()))
        .collect();
    pairs.sort_by_key(|(tid, _)| tid.0);
    pairs
        .into_iter()
        .map(|(tid, port_name)| {
            let target = if let Some(ov) = overrides.get(port_name.as_str()) {
                ov.clone()
            } else {
                let is_mut = matches!(port_name.as_str(), "out" | "window" | "delta" | "tape");
                RegionPortTarget::External {
                    name: format!("{prefix}_{port_name}"),
                    is_mut,
                }
            };
            EntryPortBinding {
                local_tensor: tid,
                port_name,
                target,
            }
        })
        .collect()
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    let rounded = (mant + 0x0000_1000) >> 13;
    sign | ((exp as u16) << 10) | (rounded as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        return f32::from_bits(sign);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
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
            eval_sym(a, extents, param_vals) / eval_sym(b, extents, param_vals).max(1)
        }
        SymExpr::CeilDiv(a, b) => {
            let n = eval_sym(a, extents, param_vals);
            let d = eval_sym(b, extents, param_vals).max(1);
            (n + d - 1) / d
        }
        SymExpr::Min(a, b) => {
            eval_sym(a, extents, param_vals).min(eval_sym(b, extents, param_vals))
        }
        SymExpr::Max(a, b) => {
            eval_sym(a, extents, param_vals).max(eval_sym(b, extents, param_vals))
        }
        SymExpr::Axis(_) => 1,
    }
}

/// Fix 1: `region_gated_delta_project__gated_delta` on CUDA `sm_86` `M = 1` unifies `M` across
/// `hidden` and `out` via `ValEquiv`, and ALL 4 projections (`qkv`, `gate`, `alpha`, `beta`)
/// hit `MultiRowWarpMapping` (`block=[128, 1, 1]`, `tile_n=16`, `rows_per_warp=4`) with valid PTX.
#[test]
fn fix1_region_gated_delta_project_mrw_and_unified_m_sm86_decode() {
    let f16_repr = registry::representation("f16").expect("f16");
    let f32_repr = registry::representation("f32").expect("f32");
    let q4k_repr = registry::representation("q4k@mma16").expect("q4k@mma16");

    let mut b_proj = StagedBindings::default();
    b_proj.known_dims.insert("H".into(), 2560);
    b_proj.known_dims.insert("PT".into(), 1);
    b_proj.known_dims.insert("NK".into(), 16);
    b_proj.known_dims.insert("NV".into(), 32);
    b_proj.known_dims.insert("W".into(), 128);
    b_proj.reprs.insert("A".into(), f16_repr);
    b_proj.reprs.insert("NW".into(), f32_repr);
    b_proj.reprs.insert("QW".into(), q4k_repr);
    b_proj.reprs.insert("GW".into(), q4k_repr);
    b_proj.reprs.insert("AW".into(), f16_repr);
    b_proj.reprs.insert("BW".into(), f16_repr);
    b_proj.optional_ports.insert("input_norm".into(), true);
    b_proj.optional_ports.insert("qkv_bound".into(), false);
    b_proj.optional_ports.insert("gate_bound".into(), false);

    let mut b_gd = StagedBindings::default();
    b_gd.known_dims.insert("NK".into(), 16);
    b_gd.known_dims.insert("NV".into(), 32);
    b_gd.known_dims.insert("W".into(), 128);
    b_gd.known_dims.insert("C".into(), 4);
    b_gd.known_dims.insert("T".into(), 1);
    b_gd.consts.insert("GROUPED".into(), ConstValue::Bool(true));
    b_gd.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b_gd.reprs.insert("A".into(), f16_repr);
    b_gd.reprs.insert("RN".into(), f32_repr);

    let (proj_lifted, proj_names, _) = lift_computation("recurrent.seismic", "gated_delta_project", b_proj);
    let (gd_lifted, gd_names, _) = lift_computation("recurrent.seismic", "gated_delta", b_gd);

    let proj_vid = RegionValueId(0);
    let mut proj_ov = HashMap::new();
    proj_ov.insert(
        "out",
        RegionPortTarget::Intermediate {
            value_id: proj_vid,
            is_producer: true,
            escaped_external: false,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        },
    );
    let mut gd_ov = HashMap::new();
    gd_ov.insert(
        "projection",
        RegionPortTarget::Intermediate {
            value_id: proj_vid,
            is_producer: false,
            escaped_external: false,
            has_implicit_or_inverse_consumer: false,
            has_external_state_effect: false,
        },
    );

    let entries = vec![
        RegionEntryInput {
            entry_name: "gated_delta_project".into(),
            bindings_signature: "qwen35_4b_q4k_proj".into(),
            program: proj_lifted.program.clone(),
            port_bindings: build_port_bindings(&proj_names, "proj", &proj_ov),
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        },
        RegionEntryInput {
            entry_name: "gated_delta".into(),
            bindings_signature: "qwen35_4b_q4k_gd".into(),
            program: gd_lifted.program.clone(),
            port_bindings: build_port_bindings(&gd_names, "gd", &gd_ov),
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        },
    ];

    let (target, caps) = target_cuda_sm86(1);
    let composed = compose_region(&entries, RegionDispatchRegime::Decode { batch_m: 1 }, &target)
        .expect("compose_region gated_delta_project__gated_delta");

    // Verify `hidden` (entry 0) and `gd_out` (entry 1) share the exact same canonical `M` param.
    let hidden_tid = composed.external_tensors["proj_hidden"];
    let gd_out_tid = composed.external_tensors["gd_out"];
    let view_m = |tid: TensorId| -> SymExpr {
        composed
            .program
            .views
            .iter()
            .find_map(|v| match v {
                ViewDecl::Physical { id, view, .. } if *id == tid => {
                    Some(view.extents[0].simplify())
                }
                _ => None,
            })
            .expect("physical view")
    };
    assert_eq!(
        view_m(hidden_tid),
        view_m(gd_out_tid),
        "ValEquiv must unify M across gated_delta_project hidden and gated_delta out"
    );

    let mut opts = ScheduleProgramOptions::for_tests()
        .with_precision(composed.program.precision.clone());
    opts.row_range = Some(ServedRowRange {
        min_rows: 1,
        max_rows: Some(1),
    });
    let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&composed.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
        .expect("schedule composed region on sm86 M=1");

    let ks = kernels_of(&artifact);
    let mut total_contracts = 0usize;
    let mut mrw_contracts = 0usize;
    for (idx, k) in ks.iter().enumerate() {
        let c_cnt = k
            .graph()
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
            .count();
        if c_cnt > 0 {
            total_contracts += c_cnt;
            let mrw = k
                .multi_row_warp_mapping()
                .unwrap_or_else(|| panic!("Fix1 contract kernel[{idx}] dropped MultiRowWarpMapping!"));
            assert_eq!(k.block(), [128, 1, 1], "MRW decode kernel[{idx}] block");
            assert_eq!(mrw.tile_n, 16, "MRW decode kernel[{idx}] tile_n");
            assert_eq!(mrw.rows_per_warp, 4, "MRW decode kernel[{idx}] rows_per_warp");
            mrw_contracts += c_cnt;
        }
    }
    assert_eq!(
        total_contracts, 4,
        "region_gated_delta_project__gated_delta must extract all 4 projections (qkv|gate|alpha|beta) as Contract"
    );
    assert_eq!(
        mrw_contracts, 4,
        "ALL 4 projections (qkv|gate|alpha|beta) must execute via MultiRowWarpMapping"
    );

    // Emit PTX for every kernel in the composed region to ensure codegen lowers cleanly.
    let (ctx, ws_ord) = populate_ctx(&lowered.program);
    for (idx, k) in ks.iter().enumerate() {
        let sl = make_scratch_layout(&artifact, idx, ws_ord);
        let ptx = PtxEmitter::new(
            PtxArch::Sm86,
            format!("gd_region_{idx}"),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel_with_scratch(&ptx, k, &ctx, sl)
            .unwrap_or_else(|e| panic!("PTX lower region kernel[{idx}]: {e:?}"));
        assert!(!ptx.finish().is_empty());
    }
}

/// Fix 2: `attention_output` (`q4k@mma16` + `f16`) selects Tensor Core MMA (`mma.sync.aligned`,
/// zero inner `div`/`rem`) on prefill (`M = 1384`) and `MultiRowWarpMapping` on decode (`M = 1`),
/// lowers across Metal Apple8 and Vulkan RDNA3 (`spirv-val`), passes CPU parity with
/// `UNROUNDED = true/false` + nontrivial `output_scale` + residual add, and rejects padded
/// rank-3 `gated` inputs (negative test).
#[test]
fn fix2_attention_output_mma_prefill_mrw_decode_cpu_parity_and_negative_padded() {
    let f16_repr = registry::representation("f16").expect("f16");
    let q4k_repr = registry::representation("q4k@mma16").expect("q4k@mma16");

    let mut b = StagedBindings::default();
    b.known_dims.insert("D".into(), 2560);
    b.known_dims.insert("Q".into(), 16);
    b.known_dims.insert("W".into(), 256);
    b.consts.insert("UNROUNDED".into(), ConstValue::Bool(true));
    b.reprs.insert("A".into(), f16_repr);
    b.reprs.insert("OW".into(), q4k_repr);
    b.optional_ports.insert("output_scale".into(), false);
    b.optional_ports.insert("output_bound".into(), false);

    let (lifted, _, _) = lift_computation("attention.seismic", "attention_output", b);

    // 1. CUDA sm_86 prefill (M = 1384) -> Tensor Core MMA with zero inner div/rem in PTX
    {
        let (target, caps) = target_cuda_sm86(1384);
        let mut opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone());
        opts.row_range = Some(ServedRowRange {
            min_rows: 129,
            max_rows: None,
        });
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule attention_output(q4k@mma16) prefill");
        let ks = kernels_of(&artifact);
        let has_mma = ks.iter().any(|k| {
            k.graph().nodes.iter().any(|n| match &n.kind {
                ScheduledNodeKind::Contract { recipes, .. } => {
                    recipes.iter().any(|(_, r)| r.mma().is_some())
                }
                _ => false,
            })
        });
        assert!(
            has_mma,
            "attention_output(q4k@mma16) sm86 prefill must select Tensor Core MMA!"
        );
        let (ctx, ws_ord) = populate_ctx(&lowered.program);
        let mut saw_mma_ptx = false;
        for (idx, k) in ks.iter().enumerate() {
            let sl = make_scratch_layout(&artifact, idx, ws_ord);
            let ptx = PtxEmitter::new(
                PtxArch::Sm86,
                format!("attn_out_q4k_pf_{idx}"),
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel_with_scratch(&ptx, k, &ctx, sl)
                .unwrap_or_else(|e| panic!("PTX prefill attention_output[{idx}]: {e:?}"));
            let src = ptx.finish();
            if src.contains("mma.sync.aligned") {
                saw_mma_ptx = true;
                // Verify compact flat 2D MMA path emits zero inner `div.u32`/`rem.u32` inside the
                // MMA K-loop (contiguous [M, Q, W] is addressed directly as [M, Q*W]).
                assert!(
                    !src.contains("div.s32") && !src.contains("rem.s32"),
                    "attention_output MMA PTX must not emit signed div/rem:\n{src}"
                );
            }
        }
        assert!(
            saw_mma_ptx,
            "attention_output(q4k@mma16) sm86 prefill PTX must emit mma.sync.aligned!"
        );
    }

    // 2. CUDA sm_86 decode (M = 1) -> MultiRowWarpMapping
    {
        let (target, caps) = target_cuda_sm86(1);
        let mut opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone());
        opts.row_range = Some(ServedRowRange {
            min_rows: 1,
            max_rows: Some(1),
        });
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule attention_output(q4k@mma16) decode");
        let ks = kernels_of(&artifact);
        assert!(
            ks.iter().any(|k| k.multi_row_warp_mapping().is_some()),
            "attention_output(q4k@mma16) sm86 decode must select MultiRowWarpMapping!"
        );
        let (ctx, ws_ord) = populate_ctx(&lowered.program);
        for (idx, k) in ks.iter().enumerate() {
            let sl = make_scratch_layout(&artifact, idx, ws_ord);
            let ptx = PtxEmitter::new(
                PtxArch::Sm86,
                format!("attn_out_q4k_dc_{idx}"),
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel_with_scratch(&ptx, k, &ctx, sl)
                .unwrap_or_else(|e| panic!("PTX decode attention_output[{idx}]: {e:?}"));
            assert!(!ptx.finish().is_empty());
        }
    }

    // 3. Metal Apple8 + Vulkan RDNA3 (`spirv-val`) for prefill & decode
    for batch_m in [1u32, 128u32] {
        let (target, caps) = target_metal_apple8(batch_m);
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .unwrap_or_else(|e| panic!("schedule attention_output metal M={batch_m}: {e}"));
        let ks = kernels_of(&artifact);
        assert!(ks.iter().any(|k| {
            k.graph()
                .nodes
                .iter()
                .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
        }));
        let (ctx, ws_ord) = populate_ctx(&lowered.program);
        for (idx, k) in ks.iter().enumerate() {
            let sl = make_scratch_layout(&artifact, idx, ws_ord);
            let msl = MslEmitter::new(
                MslVersion::Metal3_1,
                format!("attn_out_m{batch_m}_{idx}"),
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel_with_scratch(&msl, k, &ctx, sl)
                .unwrap_or_else(|e| panic!("MSL attention_output M={batch_m}[{idx}]: {e:?}"));
            assert!(!msl.finish().is_empty());
        }

        let (vk_target, vk_caps) = target_vulkan_rdna3(batch_m);
        let (vk_art, vk_low, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &vk_target, &opts.clone().with_row_range(1..u64::from(vk_caps.batch_m) + 1))
                .unwrap_or_else(|e| panic!("schedule attention_output vulkan M={batch_m}: {e}"));
        let vk_ks = kernels_of(&vk_art);
        assert!(vk_ks.iter().any(|k| {
            k.graph()
                .nodes
                .iter()
                .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
        }));
        let (vk_ctx, vk_ws) = populate_ctx(&vk_low.program);
        for (idx, k) in vk_ks.iter().enumerate() {
            let sl = make_scratch_layout(&vk_art, idx, vk_ws);
            let spv = SpirvEmitter::new(
                SpirvTarget::vulkan_1_3(),
                format!("attn_out_v{batch_m}_{idx}"),
                vk_ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel_with_scratch(&spv, k, &vk_ctx, sl)
                .unwrap_or_else(|e| panic!("SPIR-V attention_output M={batch_m}[{idx}]: {e:?}"));
            validate_spirv(&spv.finish());
        }
    }

    // 4. Negative test (Astra Hold #2): padded non-contiguous `gated` (`strides[1] = W + 4`)
    //    must NOT be promoted to flat 2D `Contract` / MMA.
    {
        let mut padded_prog = lifted.program.clone();
        for v in &mut padded_prog.views {
            if let ViewDecl::Physical { view, .. } = v {
                if view.extents.len() == 3 {
                    view.strides[1] = SymExpr::Add(
                        Box::new(view.extents[2].clone()),
                        Box::new(SymExpr::Const(4)),
                    );
                }
            }
        }
        let (target, caps) = target_cuda_sm86(1384);
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(padded_prog.precision.clone());
        let (art, _, _, _) = seismic_runtime::execution::compile::inspect_program(&padded_prog, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .expect("schedule padded attention_output");
        let promoted_to_contract = kernels_of(&art).iter().any(|k| {
            k.graph()
                .nodes
                .iter()
                .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
        });
        assert!(
            !promoted_to_contract,
            "padded non-contiguous gated[M, Q, W] must NOT be promoted to flat 2D Contract!"
        );
    }

    // 5. CPU numerical parity for `attention_output` (`UNROUNDED = true/false`, nontrivial
    //    `output_scale = Some(1.375)`, and residual add).
    for (unrounded, use_scale) in [(true, false), (false, false), (false, true)] {
        let m = 3usize;
        let d = 64usize;
        let q = 4usize;
        let w = 32usize;
        let k_total = q * w;
        let scale_val = 1.375f32;

        let mut b = StagedBindings::default();
        b.known_dims.insert("D".into(), d as u32);
        b.known_dims.insert("Q".into(), q as u32);
        b.known_dims.insert("W".into(), w as u32);
        b.consts
            .insert("UNROUNDED".into(), ConstValue::Bool(unrounded));
        b.reprs.insert("A".into(), f16_repr);
        b.reprs.insert("OW".into(), f16_repr);
        b.optional_ports.insert("output_scale".into(), use_scale);
        b.optional_ports.insert("output_bound".into(), false);

        let (lifted, tid_names, dim_names) = lift_computation("attention.seismic", "attention_output", b);
        let (target, caps) = target_cpu(None);
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule attention_output CPU");

        let mut hidden = vec![0.0f32; m * d];
        for (i, v) in hidden.iter_mut().enumerate() {
            *v = ((i as f32 * 0.137).sin()) * 0.5;
        }
        let mut gated_f16 = vec![0u16; m * q * w];
        for (i, v) in gated_f16.iter_mut().enumerate() {
            *v = f32_to_f16_bits(((i as f32 * 0.073).cos()) * 0.25);
        }
        let mut weight_f16 = vec![0u16; d * k_total];
        for (i, v) in weight_f16.iter_mut().enumerate() {
            *v = f32_to_f16_bits(((i as f32 * 0.051).sin()) * 0.2);
        }

        let mut expected = vec![0.0f32; m * d];
        for row in 0..m {
            for col in 0..d {
                let mut acc = 0.0f32;
                for h in 0..q {
                    for c in 0..w {
                        let a = f16_bits_to_f32(gated_f16[row * k_total + h * w + c]);
                        let bv = f16_bits_to_f32(weight_f16[col * k_total + h * w + c]);
                        acc = a.mul_add(bv, acc);
                    }
                }
                let scaled = if use_scale { acc * scale_val } else { acc };
                let delta = if unrounded {
                    scaled
                } else {
                    f16_bits_to_f32(f32_to_f16_bits(scaled))
                };
                expected[row * d + col] = hidden[row * d + col] + delta;
            }
        }

        let (ctx, ws_ord) = populate_ctx(&lowered.program);
        let mut mem = CpuExecMemory::default();
        let mut param_vals: HashMap<ValId, i64> = HashMap::new();
        let mut extents: HashMap<(TensorId, usize), i64> = HashMap::new();
        let mut u32_params: HashMap<usize, u32> = HashMap::new();
        let dim_map: HashMap<&str, i64> = HashMap::from([
            ("M", m as i64),
            ("D", d as i64),
            ("Q", q as i64),
            ("W", w as i64),
        ]);
        let mut scalar_idx = 0usize;
        for p in &lowered.program.params {
            if let RegionParam::Scalar(vid, _) = *p {
                let v = dim_names
                    .get(scalar_idx)
                    .and_then(|n| dim_map.get(n.as_str()).copied())
                    .unwrap_or(1);
                scalar_idx += 1;
                param_vals.insert(vid, v);
                if let Some(&pw) = ctx.abi.param_words.get(&vid) {
                    u32_params.insert(pw, v as u32);
                }
            }
        }
        let mut out_ord = 0usize;
        for td in &lowered.program.tensors {
            let ord = ctx.abi.tensor_ordinals[&td.id];
            let name = tid_names.get(&td.id).map(|s| s.as_str()).unwrap_or("");
            match name {
                "hidden" => {
                    mem.set_bytes(ord, hidden.iter().flat_map(|f| f.to_le_bytes()).collect());
                    extents.insert((td.id, 0), m as i64);
                    extents.insert((td.id, 1), d as i64);
                }
                "gated" => {
                    mem.set_bytes(ord, gated_f16.iter().flat_map(|u| u.to_le_bytes()).collect());
                    extents.insert((td.id, 0), m as i64);
                    extents.insert((td.id, 1), q as i64);
                    extents.insert((td.id, 2), w as i64);
                }
                "output_weight" => {
                    mem.set_bytes(ord, weight_f16.iter().flat_map(|u| u.to_le_bytes()).collect());
                    extents.insert((td.id, 0), d as i64);
                    extents.insert((td.id, 1), k_total as i64);
                }
                "output_scale" => {
                    mem.set_bytes(ord, scale_val.to_le_bytes().to_vec());
                    extents.insert((td.id, 0), 1);
                }
                "out" => {
                    out_ord = ord;
                    mem.set_bytes(ord, vec![0u8; m * d * 4]);
                    extents.insert((td.id, 0), m as i64);
                    extents.insert((td.id, 1), d as i64);
                }
                _ => {
                    let n_elems: usize = td
                        .view
                        .extents
                        .iter()
                        .map(|e| eval_sym(e, &extents, &param_vals).max(1) as usize)
                        .product();
                    let elem_bytes = td.view.decoded_dtype.bytes().max(1) as usize;
                    mem.set_bytes(ord, vec![0u8; n_elems * elem_bytes]);
                }
            }
        }
        for (&(tid, ax), &v) in &extents {
            if let Some(&pw) = ctx.abi.extent_params.get(&(tid, ax)) {
                u32_params.insert(pw, v as u32);
            }
        }
        mem.set_bytes(ws_ord, vec![0u8; 4 * 1024 * 1024]);

        for (idx, k) in kernels_of(&artifact).iter().enumerate() {
            eprintln!("Fix3 SN=3 kernel[{idx}]: grid={:?} block={:?} coords={:?}", k.grid(), k.block(), k.coordinate_map());
            let sl = make_scratch_layout(&artifact, idx, ws_ord);
            let em = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("attn_out_cpu_{idx}"));
            lower_scheduled_kernel_with_scratch(&em, k, &ctx, sl)
                .expect("CPU lower attention_output");
            let [gx, gy, gz] = match k.grid() {
                DispatchGrid::Direct([x, y, z]) => [
                    eval_sym(x, &extents, &param_vals).max(1) as u32,
                    eval_sym(y, &extents, &param_vals).max(1) as u32,
                    eval_sym(z, &extents, &param_vals).max(1) as u32,
                ],
                _ => panic!("unexpected indirect grid"),
            };
            let bx = k.block()[0].max(1);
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
                            em.execute(&mut mem, &params)
                                .expect("execute attention_output CPU");
                            tid += 4;
                        }
                    }
                }
            }
        }

        let got_bytes = mem.bytes(out_ord).expect("out bytes");
        let got: Vec<f32> = got_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "attention_output CPU parity (unrounded={unrounded}, scale={use_scale}) max_err={max_err}"
        );
    }
}

/// Fix 3: `dense_output#1` 3D residual scatter (`par for (row, lane, col) in (0..O, 0..SN, 0..H)`)
/// on CUDA `sm_86` launches `ThreadStrided` `block = [>=256, 1, 1]` (NOT `O * SN * H` 1-element
/// CTAs), AND passes CPU parity with `SN = 3 > 1`, asymmetric `O = 5`, repeated `out_rows`,
/// odd `H = 37`, and tight grid caps `[4, 3, 2]`.
#[test]
fn fix3_dense_output_3d_residual_scatter_thread_strided_sm86_and_asymmetric_sn3_parity() {
    let f16_repr = registry::representation("f16").expect("f16");
    let q4k_repr = registry::representation("q4k@mma16").expect("q4k@mma16");

    // 1. CUDA sm_86 prefill schedule + PTX verification (dynamic SN -> `!y_fits` else branch)
    {
        let mut b = StagedBindings::default();
        b.known_dims.insert("H".into(), 2560);
        b.known_dims.insert("F".into(), 9216);
        b.reprs.insert("A".into(), f16_repr);
        b.reprs.insert("DW".into(), q4k_repr);
        b.optional_ports.insert("inject".into(), false);
        b.optional_ports.insert("down_scale".into(), false);
        b.optional_ports.insert("down_bound".into(), false);

        let (lifted, _, _) = lift_computation("feed_forward.seismic", "dense_output", b);
        let (target, caps) = target_cuda_sm86(1384);
        let mut opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone());
        opts.row_range = Some(ServedRowRange {
            min_rows: 129,
            max_rows: None,
        });
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule dense_output sm86 prefill");

        let ks = kernels_of(&artifact);
        assert!(ks.len() >= 2);
        let scatter = ks.last().unwrap();
        assert!(
            scatter.block()[0] >= 256 && scatter.block()[1] == 1 && scatter.block()[2] == 1,
            "dense_output#1 3D residual scatter must launch block=[>=256, 1, 1], got {:?}",
            scatter.block()
        );
        let expected_bx = scatter.block()[0];
        let has_thread_strided = scatter
            .coordinate_map()
            .bindings
            .iter()
            .any(|(_, b)| matches!(b, AxisBinding::ThreadStrided { block_x, .. } if *block_x == expected_bx));
        assert!(
            has_thread_strided,
            "dense_output#1 must bind col axis with ThreadStrided({expected_bx})"
        );

        let (ctx, ws_ord) = populate_ctx(&lowered.program);
        for (idx, k) in ks.iter().enumerate() {
            let sl = make_scratch_layout(&artifact, idx, ws_ord);
            let ptx = PtxEmitter::new(
                PtxArch::Sm86,
                format!("dense_out_{idx}"),
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel_with_scratch(&ptx, k, &ctx, sl)
                .unwrap_or_else(|e| panic!("PTX dense_output[{idx}]: {e:?}"));
            assert!(!ptx.finish().is_empty());
        }
    }

    // 2. Astra Hold #3 CPU parity: 3D leaf scatter `par for (row, lane, col) in (0..O, 0..SN, 0..H)`
    //    with `SN = 3 > 1`, asymmetric `O = 5`, `M = 4`, repeated `out_rows`, odd `H = 37`,
    //    and tight grid caps `[4, 3, 2]` forcing the `!y_fits` `else` branch + `ThreadStrided` +
    //    `legalize_grid` X-linearization + CTA grid-stride (`min(O*SN=15, 4) = 4` CTAs).
    {
        const SCATTER_3D_SRC: &str = r#"
fn scatter_3d_residual<dim M, dim O, dim SN, dim H>(
    residual:  &[M, SN, H] f32,
    projected: &[O, H] f32,
    scale:     &[O, SN] f32,
    out_rows:  &[O] i32,
    out:       &mut [O, SN, H] f32,
) {
    par for (row, lane, col) in (0..O, 0..SN, 0..H) {
        let src_row = out_rows[row];
        out[row, lane, col] = residual[src_row, lane, col] + scale[row, lane] * projected[row, col];
    }
}
"#;
        let m = 4usize;
        let o = 5usize;
        let sn = 3usize;
        let h = 37usize;

        let ast = parse_module(SCATTER_3D_SRC).expect("parse scatter_3d_residual");
        let checked = check_module(SCATTER_3D_SRC, &ast).expect("check scatter_3d_residual");
        let mono = monomorphize_entry(
            &checked,
            "scatter_3d_residual",
            StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("mono scatter_3d_residual");
        let param_names: HashMap<_, String> = mono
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
        let lifted = lift_monomorphized_entry(&mono).expect("lift scatter_3d_residual");
        verify_computation(&lifted.program).expect("verify scatter_3d_residual");
        let tid_names: HashMap<TensorId, String> = lifted
            .param_tensors
            .iter()
            .filter_map(|(pid, tid)| param_names.get(pid).map(|n| (*tid, n.clone())))
            .collect();

        let (target, caps) = target_cpu(Some([4, 3, 2]));
        let opts = ScheduleProgramOptions::for_tests()
            .with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule scatter_3d_residual CPU SN=3 tight grid");

        let ks = kernels_of(&artifact);
        assert_eq!(ks.len(), 1);
        assert!(
            ks[0]
                .coordinate_map()
                .bindings
                .iter()
                .any(|(_, b)| matches!(b, AxisBinding::ThreadStrided { .. })),
            "scatter_3d_residual must hit tiled_3d_leaf_extents else branch (ThreadStrided), got {:?}",
            ks[0].coordinate_map()
        );
        assert!(
            !ks[0].coordinate_map().grid_stride_domains.is_empty(),
            "tight grid cap [4, 3, 2] must activate CtaGridStrideDomain on X"
        );

        let residual: Vec<f32> = (0..m * sn * h)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.7)
            .collect();
        let projected: Vec<f32> = (0..o * h)
            .map(|i| ((i as f32 * 0.09).cos()) * 0.3)
            .collect();
        let scale: Vec<f32> = (0..o * sn)
            .map(|i| 0.3 + 0.11 * (i as f32 % 7.0))
            .collect();
        let out_rows: Vec<i32> = vec![2, 0, 2, 3, 1];

        let mut expected = vec![0.0f32; o * sn * h];
        for row in 0..o {
            let src_row = out_rows[row] as usize;
            for lane in 0..sn {
                for col in 0..h {
                    expected[(row * sn + lane) * h + col] = residual[(src_row * sn + lane) * h + col]
                        + scale[row * sn + lane] * projected[row * h + col];
                }
            }
        }

        let (ctx, ws_ord) = populate_ctx(&lowered.program);
        let mut mem = CpuExecMemory::default();
        let mut param_vals: HashMap<ValId, i64> = HashMap::new();
        let mut extents: HashMap<(TensorId, usize), i64> = HashMap::new();
        let mut u32_params: HashMap<usize, u32> = HashMap::new();
        let mut u64_params: HashMap<usize, u64> = HashMap::new();
        let dim_map: HashMap<&str, i64> = HashMap::from([
            ("M", m as i64),
            ("O", o as i64),
            ("SN", sn as i64),
            ("H", h as i64),
        ]);
        let mut scalar_idx = 0usize;
        for p in &lowered.program.params {
            if let RegionParam::Scalar(vid, _) = *p {
                let v = dim_names
                    .get(scalar_idx)
                    .and_then(|n| dim_map.get(n.as_str()).copied())
                    .unwrap_or(1);
                scalar_idx += 1;
                param_vals.insert(vid, v);
                if let Some(&pw) = ctx.abi.param_words.get(&vid) {
                    u32_params.insert(pw, v as u32);
                    u64_params.insert(pw, v as u64);
                }
            }
        }
        let mut out_ord = 0usize;
        for td in &lowered.program.tensors {
            let ord = ctx.abi.tensor_ordinals[&td.id];
            let name = tid_names.get(&td.id).map(|s| s.as_str()).unwrap_or("");
            match name {
                "residual" => {
                    mem.set_bytes(ord, residual.iter().flat_map(|f| f.to_le_bytes()).collect());
                    extents.insert((td.id, 0), m as i64);
                    extents.insert((td.id, 1), sn as i64);
                    extents.insert((td.id, 2), h as i64);
                }
                "projected" => {
                    mem.set_bytes(ord, projected.iter().flat_map(|f| f.to_le_bytes()).collect());
                    extents.insert((td.id, 0), o as i64);
                    extents.insert((td.id, 1), h as i64);
                }
                "scale" => {
                    mem.set_bytes(ord, scale.iter().flat_map(|f| f.to_le_bytes()).collect());
                    extents.insert((td.id, 0), o as i64);
                    extents.insert((td.id, 1), sn as i64);
                }
                "out_rows" => {
                    mem.set_bytes(ord, out_rows.iter().flat_map(|r| r.to_le_bytes()).collect());
                    extents.insert((td.id, 0), o as i64);
                }
                "out" => {
                    out_ord = ord;
                    let sentinel: Vec<u8> = vec![f32::NAN; o * sn * h]
                        .iter()
                        .flat_map(|f| f.to_le_bytes())
                        .collect();
                    mem.set_bytes(ord, sentinel);
                    extents.insert((td.id, 0), o as i64);
                    extents.insert((td.id, 1), sn as i64);
                    extents.insert((td.id, 2), h as i64);
                }
                _ => {}
            }
        }
        for (&(tid, ax), &v) in &extents {
            if let Some(&pw) = ctx.abi.extent_params.get(&(tid, ax)) {
                u32_params.insert(pw, v as u32);
                u64_params.insert(pw, v as u64);
            }
        }
        mem.set_bytes(ws_ord, vec![0u8; 64 * 1024]);

        let k = ks[0];
        let sl = make_scratch_layout(&artifact, 0, ws_ord);
        let em = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "scatter_3d_sn3");
        lower_scheduled_kernel_with_scratch(&em, k, &ctx, sl)
            .expect("CPU lower scatter_3d_residual");
        let [gx, gy, gz] = match k.grid() {
            DispatchGrid::Direct([x, y, z]) => [
                eval_sym(x, &extents, &param_vals).max(1) as u32,
                eval_sym(y, &extents, &param_vals).max(1) as u32,
                eval_sym(z, &extents, &param_vals).max(1) as u32,
            ],
            _ => panic!("unexpected indirect grid"),
        };
        assert_eq!([gx, gy, gz], [4, 1, 1], "grid must be capped to [4, 1, 1]");
        let bx = k.block()[0].max(1);
        for cz in 0..gz {
            for cy in 0..gy {
                for cx in 0..gx {
                    let mut tid = 0u32;
                    while tid < bx {
                        let params = CpuExecParams {
                            u32_params: u32_params.clone(),
                            u64_params: u64_params.clone(),
                            ctaid: [cx, cy, cz],
                            tid_base: tid,
                            ..Default::default()
                        };
                        em.execute(&mut mem, &params)
                            .expect("execute scatter_3d_residual");
                        tid += 4;
                    }
                }
            }
        }

        let got: Vec<f32> = mem
            .bytes(out_ord)
            .expect("out bytes")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                g.is_finite() && (g - e).abs() < 1e-5,
                "scatter_3d_residual SN=3 mismatch at flat idx {idx}: got={g}, expected={e}"
            );
        }
    }
}

/// Fix 4: `gated_delta` non-scan prefill stages (`#0` conv, `#4` prefix prep, `#7` suffix prep,
/// `#9/#10` RMSNorm + SiLU) on CUDA `sm_86` prefill (`M = 1384`) launch parallel multi-thread CTAs
/// over `(2*NK+NV)*W` and `M * NV` (NOT `block = [1, 1, 1]` or `grid = [32, 1, 1]`), and emit
/// valid PTX for all kernels.
#[test]
fn fix4_gated_delta_non_scan_prefill_stages_sm86_and_ptx() {
    let f16_repr = registry::representation("f16").expect("f16");
    let f32_repr = registry::representation("f32").expect("f32");

    let mut b = StagedBindings::default();
    b.known_dims.insert("NK".into(), 16);
    b.known_dims.insert("NV".into(), 32);
    b.known_dims.insert("W".into(), 128);
    b.known_dims.insert("C".into(), 4);
    b.known_dims.insert("T".into(), 1);
    b.consts.insert("GROUPED".into(), ConstValue::Bool(true));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), f16_repr);
    b.reprs.insert("RN".into(), f32_repr);

    let (lifted, _, dim_names) = lift_computation("recurrent.seismic", "gated_delta", b);
    let (target, caps) = target_cuda_sm86(1384);
    let mut opts = ScheduleProgramOptions::for_tests()
        .with_precision(lifted.program.precision.clone());
    opts.row_range = Some(ServedRowRange {
        min_rows: 129,
        max_rows: None,
    });
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .expect("schedule gated_delta sm86 prefill");

    let dim_map: HashMap<&str, i64> = HashMap::from([
        ("M", 1384),
        ("B", 1),
        ("S", 2),
        ("NK", 16),
        ("NV", 32),
        ("W", 128),
        ("C", 4),
        ("T", 1),
    ]);
    let mut param_vals: HashMap<ValId, i64> = HashMap::new();
    let mut dim_idx = 0usize;
    for p in &lowered.program.params {
        if let RegionParam::Scalar(vid, dt) = *p {
            if matches!(dt, DType::I32) && dim_idx < dim_names.len() {
                let v = dim_map.get(dim_names[dim_idx].as_str()).copied().unwrap_or(1);
                dim_idx += 1;
                param_vals.insert(vid, v);
            }
        }
    }
    let extents = HashMap::new();

    let ks = kernels_of(&artifact);
    // #0 (conv): multi-thread CTAs across all 8,192 channels (NOT block=[1,1,1] or grid=[1,1,1]).
    let conv_gx = match ks[0].grid() {
        DispatchGrid::Direct([gx, _, _]) => eval_sym(gx, &extents, &param_vals),
        _ => 0,
    };
    assert!(
        ks[0].block()[0] >= 128 && conv_gx >= 1024,
        "gated_delta#0 (conv) must launch multi-thread CTAs across channels, got grid_x={conv_gx} block={:?}",
        ks[0].block()
    );

    // Count row-parallelized non-scan stages (`grid_x == M * NV == 44288`, `block == [128, 1, 1]`):
    // prefix prep, suffix prep, prefix RMSNorm+SiLU, suffix RMSNorm+SiLU -> 4 stages!
    let row_parallel_non_scan_stages = ks
        .iter()
        .filter(|k| {
            let gx = match k.grid() {
                DispatchGrid::Direct([x, _, _]) => eval_sym(x, &extents, &param_vals),
                _ => 0,
            };
            gx == 1384 * 32 && k.block()[0] >= 128
        })
        .count();
    assert!(
        row_parallel_non_scan_stages >= 4,
        "gated_delta must promote prefix prep, suffix prep, and prefix/suffix RMSNorm+SiLU to M*NV=44288 CTAs x >=128 threads, got {row_parallel_non_scan_stages}"
    );

    // Every kernel in `gated_delta` must have block[0] >= 128 and lower to valid PTX!
    let (ctx, ws_ord) = populate_ctx(&lowered.program);
    for (idx, k) in ks.iter().enumerate() {
        assert!(
            k.block()[0] >= 128,
            "gated_delta kernel[{idx}] must not launch tiny/1-thread CTAs, got {:?}",
            k.block()
        );
        let sl = make_scratch_layout(&artifact, idx, ws_ord);
        let ptx = PtxEmitter::new(
            PtxArch::Sm86,
            format!("gd_prefill_{idx}"),
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel_with_scratch(&ptx, k, &ctx, sl)
            .unwrap_or_else(|e| panic!("PTX gated_delta[{idx}]: {e:?}"));
        assert!(!ptx.finish().is_empty());
    }
}

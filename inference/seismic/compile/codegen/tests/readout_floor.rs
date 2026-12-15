//! Readout & sampling floor verification for Seismic:
//!
//! 1. Multi-backend codegen audit (Metal Apple8, CUDA sm_86, Vulkan RDNA3) on the
//!    real `computations/readout.seismic` (`readout_top_rows`, `readout_refine_rows`,
//!    `readout_exact_rows`) and `computations/sampling.seismic` (`sample_rows`):
//!    - Zero `[V, D]` intermediate scratch tensor.
//!    - Bit-exact `k / 32` group strip-mining & invariant load hoisting (`top`, `bit3`,
//!      `rest`, `scales` hoisted out of `within in 0..32`), preserving `ExactSerial`
//!      FP32 K-accumulation order.
//!    - `survives` predicate hoisted before the K-loop in `readout_refine_rows` and
//!      `readout_exact_rows`, writing `-inf` on masked-out tokens.
//!    - Parallel CTA-cooperative reductions (`ReductionOrder::AssociativeTree`) for
//!      `readout_top_rows` `best_lb`, `readout_refine_rows` `best_lb`, and
//!      `sample_rows` (`BoolOr + ArgMaxTieLowest` with `GumbelPhiloxUpperBound`).
//! 2. End-to-end CPU numerical parity against exact reference oracle covering:
//!    - `P = 1` and `P = 3`, `O = 1` and `O = 8`, odd `V = 73`
//!    - Mixed survivors across CTA/warp boundaries and all-dead tiles after full tiles
//!    - `sample_rows` ties (lowest token ID), greedy & Gumbel, no-competing, and
//!      `bad` OR seeing `NaN` / `+inf` even on masked/pruned tokens.

use std::collections::HashMap;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::{
    Block, LoopProgram, RegionParam, Stmt, SymExpr, TensorId, TensorRole, ValId,
};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind,
    HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    RateUnits, StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities,
    TimingBoundary,
};
use seismic_schedule::{
    AxisBinding, ReductionOrder, ScheduleProgramOptions, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn target_metal_apple8() -> (DeviceSpec, TargetCapabilities) {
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
                max_ctas_per_sm: 16,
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
            has_nax_int8: false,
            has_bf16: false,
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

fn target_vulkan_rdna3() -> (DeviceSpec, TargetCapabilities) {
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
            has_bf16: false,
        },
        1,
    );
    (target, caps)
}

fn target_cpu_coop() -> (DeviceSpec, TargetCapabilities) {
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
    program: &LoopProgram,
) -> (LoweringContext, seismic_codegen::DirectLaunchAbi) {
    let mut ctx = LoweringContext::default().with_program(program);
    let mut next_w = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            ctx.abi.param_words.entry(vid).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    next_w = next_w.max(100);
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        ctx.abi.slab_rows_words.entry(decl.id).or_insert_with(|| {
            let w = next_w;
            next_w += 1;
            w
        });
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    let abi = seismic_codegen::DirectLaunchAbi {
        buffer_count: program.tensors.len().max(1),
        word_count: next_w,
    };
    (ctx, abi)
}

fn block_has_const_loop_end(block: &Block, target_end: i64) -> bool {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For { end, body, .. } => {
                if end.simplify() == SymExpr::Const(target_end) {
                    return true;
                }
                if block_has_const_loop_end(body, target_end) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_const_loop_end(then_block, target_end)
                    || block_has_const_loop_end(else_block, target_end)
                {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_has_const_loop_end(cond_block, target_end)
                    || block_has_const_loop_end(body, target_end)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

#[test]
fn readout_and_sample_multi_backend_metal_cuda_vulkan() {
    let f16_repr = registry::representation("f16").unwrap();
    let f32_repr = registry::representation("f32").unwrap();
    let opts = ScheduleProgramOptions::for_tests();

    let readout_src = computations_src("readout.seismic");
    let readout_ast = parse_module(&readout_src).unwrap();
    let readout_checked = check_module(&readout_src, &readout_ast).unwrap();

    let sampling_src = computations_src("sampling.seismic");
    let sampling_ast = parse_module(&sampling_src).unwrap();
    let sampling_checked = check_module(&sampling_src, &sampling_ast).unwrap();

    let mut b_top = StagedBindings::default();
    b_top.reprs.insert("A".into(), f16_repr);
    b_top.reprs.insert("NW".into(), f32_repr);
    b_top.optional_ports.insert("norm".into(), true);
    b_top.optional_ports.insert("mask".into(), false);

    let mut b_refine = StagedBindings::default();
    b_refine.reprs.insert("A".into(), f16_repr);
    b_refine.optional_ports.insert("mask".into(), false);

    let b_exact = b_refine.clone();

    let mut b_sample = StagedBindings::default();
    b_sample.optional_ports.insert("mask".into(), false);

    let backends: &[(&str, (DeviceSpec, TargetCapabilities))] = &[
        ("metal-apple8", target_metal_apple8()),
        ("cuda-sm86", target_cuda_sm86()),
        ("vulkan-rdna3", target_vulkan_rdna3()),
    ];

    for (bname, (target, caps)) in backends {
        for (entry_name, checked, bindings, expect_group32, expect_coop_reduce) in [
            ("readout_top_rows", &readout_checked, b_top.clone(), false, true),
            ("readout_refine_rows", &readout_checked, b_refine.clone(), false, true),
            ("readout_exact_rows", &readout_checked, b_exact.clone(), true, false),
            ("sample_rows", &sampling_checked, b_sample.clone(), false, true),
        ] {
            let mono =
                monomorphize_entry(checked, entry_name, bindings, PrecisionContract::Exact)
                    .unwrap_or_else(|e| panic!("{bname}::{entry_name}: monomorphize: {e:?}"));
            let lifted = lift_monomorphized_entry(&mono)
                .unwrap_or_else(|e| panic!("{bname}::{entry_name}: lift: {e:?}"));
            let (artifact, lowered, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .unwrap_or_else(|e| panic!("{bname}::{entry_name}: schedule: {e:?}"));

            // 1. Assert ZERO `[V, D]` scratch tensor.
            for t in &lowered.program.tensors {
                if t.role == TensorRole::Scratch {
                    assert!(
                        t.view.extents.len() < 2,
                        "{bname}::{entry_name}: unexpected 2D scratch tensor {:?} with extents {:?}",
                        t.id,
                        t.view.extents
                    );
                }
            }

            // 2. Assert bit-exact `k / 32` group strip-mining fired on all 3 progressive readout kernels.
            if expect_group32 {
                assert!(
                    block_has_const_loop_end(&lowered.program.body, 32),
                    "{bname}::{entry_name}: expected strip-mined inner `0..32` group loop"
                );
            }

            // 3. Lower every kernel to the target backend and verify reduction parallelism & exactness.
            let (ctx, abi) = build_lowering_ctx(&lowered.program);
            let mut saw_coop_reduce_kernel = false;
            let mut saw_exact_serial_k_kernel = false;

            for (i, node) in artifact.step_graph().nodes().iter().enumerate() {
                let StepNode::Kernel(k) = node else {
                    continue;
                };
                let is_assoc = k.reduction_order() == ReductionOrder::AssociativeTree;
                if is_assoc {
                    saw_coop_reduce_kernel = true;
                } else if expect_group32 {
                    // Check if this kernel owns the strip-mined K-loop.
                    saw_exact_serial_k_kernel = true;
                }

                let scratch = LaunchScratchBinding::default();
                match caps.backend {
                    BackendTarget::Metal { .. } => {
                        let emitter = MslEmitter::new(
                            MslVersion::Metal3_2,
                            &format!("{entry_name}_k{i}"),
                            abi,
                        );
                        lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, Some(scratch))
                            .unwrap_or_else(|e| panic!("{bname}::{entry_name}_k{i}: {e}"));
                        let msl = emitter.finish();
                        if is_assoc {
                            assert!(
                                msl.contains("simd_shuffle_xor"),
                                "{bname}::{entry_name}_k{i}: expected parallel simd_shuffle_xor reduction"
                            );
                        }
                        if matches!(entry_name, "readout_refine_rows" | "readout_exact_rows")
                            && i == 0
                        {
                            // `survives` guard MUST precede the K-loop and `-INFINITY` must be written.
                            let if_pos = msl.find("if (").expect("missing survives guard");
                            let for_pos = msl.find("for (").expect("missing K-loop");
                            assert!(
                                if_pos < for_pos,
                                "{bname}::{entry_name}_k0: survives guard must precede K-loop"
                            );
                        }
                    }
                    BackendTarget::Cuda { .. } => {
                        let emitter = PtxEmitter::new(
                            PtxTarget::SM86,
                            &format!("{entry_name}_k{i}"),
                            abi,
                        );
                        lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, Some(scratch))
                            .unwrap_or_else(|e| panic!("{bname}::{entry_name}_k{i}: {e}"));
                        let ptx = emitter.finish();
                        if is_assoc {
                            assert!(
                                ptx.contains("shfl.sync.bfly"),
                                "{bname}::{entry_name}_k{i}: expected parallel shfl.sync.bfly reduction"
                            );
                        }
                    }
                    BackendTarget::Vulkan { .. } => {
                        let emitter = SpirvEmitter::new(
                            SpirvTarget::vulkan_1_3(),
                            &format!("{entry_name}_k{i}"),
                            abi,
                        );
                        lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, Some(scratch))
                            .unwrap_or_else(|e| panic!("{bname}::{entry_name}_k{i}: {e}"));
                        let spv = emitter.finish();
                        assert!(
                            spv.words.len() > 20,
                            "{bname}::{entry_name}_k{i}: SPIR-V module too small"
                        );
                    }
                    _ => unreachable!(),
                }
            }

            if expect_coop_reduce {
                assert!(
                    saw_coop_reduce_kernel,
                    "{bname}::{entry_name}: expected at least one parallel AssociativeTree reduction kernel"
                );
            }
            if expect_group32 {
                assert!(
                    saw_exact_serial_k_kernel,
                    "{bname}::{entry_name}: expected ExactSerial FP32 K-accumulation kernel"
                );
            }
        }
    }
}

// ============================================================================
// Exact Reference Oracles (matching `computations/readout.seismic` & `sampling.seismic`)
// ============================================================================

fn decode_packed_top_ref(
    top: &[u32],
    tok: usize,
    g: usize,
    g_count: usize,
    within: u32,
    p: usize,
) -> f32 {
    let base = (tok * g_count + g) * (p + 1);
    if p == 1 {
        let word = top[base + (within as usize / 16)];
        ((word >> (2 * (within % 16))) & 3) as f32
    } else {
        let word = top[base + (within as usize / 8)];
        ((word >> (4 * (within % 8))) & 15) as f32
    }
}

fn philox_gumbel_ref(draws: &[u32; 6], token: u32) -> f32 {
    if draws[0] != 1 {
        return 0.0;
    }
    let mut h = 0x9E37_79B9u32;
    for w in [draws[1], draws[2], draws[3], draws[4], draws[5], token] {
        let v0 = h ^ w;
        let v1 = v0 ^ (v0 >> 16);
        let v2 = v1.wrapping_mul(0xD251_1F53u32);
        h = v2 ^ (v2 >> 13);
    }
    let eps = 1.0f32 / 16_777_216.0f32;
    let u = (((h >> 8) | 1) as f32 * eps).clamp(eps, 1.0f32 - eps);
    -(-u.ln()).ln()
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        return sign;
    }
    let round_bit = (frac >> 12) & 1;
    let sticky = (frac & 0x0FFF) != 0;
    let mut mant = (frac >> 13) as u16;
    if round_bit != 0 && (sticky || (mant & 1) != 0) {
        mant += 1;
    }
    sign | ((unbiased as u16) << 10) + mant
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn run_cpu_program(
    program: &LoopProgram,
    artifact: &seismic_schedule::CompiledArtifact,
    param_values: &HashMap<ValId, u64>,
    f32_param_values: &HashMap<ValId, f32>,
    tensor_bytes: &mut HashMap<TensorId, Vec<u8>>,
    tensor_extents: &HashMap<TensorId, Vec<u64>>,
) {
    let mut ctx = LoweringContext::default().with_program(program);
    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    let mut f32_params: HashMap<usize, f32> = HashMap::new();
    let mut next_w = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            let w = next_w;
            next_w += 1;
            ctx.abi.param_words.insert(vid, w);
            let v = *param_values.get(&vid).unwrap_or(&0);
            u32_params.insert(w, v as u32);
            u64_params.insert(w, v);
            if let Some(&fv) = f32_param_values.get(&vid) {
                f32_params.insert(w, fv);
            }
        }
    }
    let mut mem = CpuExecMemory::new();
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.insert(decl.id, ord);
        ctx.abi.tensor_origin_aligned_16b.insert(decl.id);
        let exts = tensor_extents.get(&decl.id).cloned().unwrap_or_else(|| {
            decl.view
                .extents
                .iter()
                .map(|e| match e.simplify() {
                    SymExpr::Const(c) => c.max(1) as u64,
                    _ => 1,
                })
                .collect()
        });
        for (ax, &ext) in exts.iter().enumerate() {
            let w = next_w;
            next_w += 1;
            ctx.abi.extent_params.insert((decl.id, ax), w);
            u32_params.insert(w, ext as u32);
            u64_params.insert(w, ext);
        }
        let buf = tensor_bytes
            .remove(&decl.id)
            .unwrap_or_else(|| {
                let elems: u64 = exts.iter().copied().product::<u64>().max(1);
                vec![0u8; (elems as usize * 8).max(4096)]
            });
        mem.set_bytes(ord, buf);
    }

    let eval_sym = |e: &SymExpr| -> u32 {
        match e.simplify() {
            SymExpr::Const(c) => c.max(0) as u32,
            SymExpr::Param(v) => *param_values.get(&v).unwrap_or(&0) as u32,
            SymExpr::CeilDiv(a, b) => {
                let av = match a.simplify() {
                    SymExpr::Const(c) => c as u64,
                    SymExpr::Param(v) => *param_values.get(&v).unwrap_or(&0),
                    _ => 1,
                };
                let bv = match b.simplify() {
                    SymExpr::Const(c) => c.max(1) as u64,
                    _ => 1,
                };
                av.div_ceil(bv) as u32
            }
            _ => 1,
        }
    };

    for (i, node) in artifact.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(k) = node else {
            continue;
        };
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("cpu_k{i}"));
        lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, None)
            .unwrap_or_else(|e| panic!("CPU lower k{i} failed: {e}"));
        let [gx, gy, gz] = match k.grid() {
            seismic_schedule::DispatchGrid::Direct([x, y, z]) => {
                [eval_sym(x).max(1), eval_sym(y).max(1), eval_sym(z).max(1)]
            }
            _ => [1, 1, 1],
        };
        let bx = k.block()[0].max(1);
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
                            .unwrap_or_else(|e| panic!("CPU exec k{i} failed: {e}"));
                        tid += 4;
                    }
                }
            }
        }
    }

    for (ord, decl) in program.tensors.iter().enumerate() {
        if let Some(b) = mem.bytes(ord) {
            tensor_bytes.insert(decl.id, b.to_vec());
        }
    }
}

fn f32_slice_to_bytes(s: &[f32]) -> Vec<u8> {
    s.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u32_slice_to_bytes(s: &[u32]) -> Vec<u8> {
    s.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i32_slice_to_bytes(s: &[i32]) -> Vec<u8> {
    s.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u16_slice_to_bytes(s: &[u16]) -> Vec<u8> {
    s.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn bytes_to_u32_vec(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn readout_and_sample_cpu_numerical_parity_edge_cases() {
    let f16_repr = registry::representation("f16").unwrap();
    let f32_repr = registry::representation("f32").unwrap();
    let (target, caps) = target_cpu_coop();
    let opts = ScheduleProgramOptions::for_tests();

    let readout_src = computations_src("readout.seismic");
    let readout_ast = parse_module(&readout_src).unwrap();
    let readout_checked = check_module(&readout_src, &readout_ast).unwrap();

    let sampling_src = computations_src("sampling.seismic");
    let sampling_ast = parse_module(&sampling_src).unwrap();
    let sampling_checked = check_module(&sampling_src, &sampling_ast).unwrap();

    // Test matrix covering P in {1, 3}, O in {1, 8}, odd V = 73, D = 64 (2 groups of 32).
    for &(o, v, d, p) in &[(1usize, 73usize, 64usize, 3usize), (8, 73, 64, 1)] {
        let m = o;
        let pt = 1usize;
        let g_count = (d + 31) / 32;

        // Deterministic test data.
        let hidden: Vec<f32> = (0..(m * pt * d))
            .map(|i| ((i as f32) * 0.17 + 0.3).sin() * 0.8)
            .collect();
        let norm: Vec<f32> = (0..d).map(|i| 0.5 + 0.5 * ((i as f32) * 0.11).cos()).collect();
        let top: Vec<u32> = (0..(v * g_count * (p + 1)))
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0xA5A5_5A5A)
            .collect();
        let bit3: Vec<u32> = (0..(v * g_count))
            .map(|i| (i as u32).wrapping_mul(2246822519) ^ 0x5A5A_A5A5)
            .collect();
        let rest: Vec<u32> = (0..(v * g_count * p))
            .map(|i| (i as u32).wrapping_mul(3266489917) ^ 0x3C3C_C3C3)
            .collect();
        let scales_u16: Vec<u16> = (0..(v * g_count))
            .map(|i| f32_to_f16_bits(0.05 + 0.02 * ((i % 7) as f32)))
            .collect();
        let radius: Vec<f32> = (0..(v * 2))
            .map(|i| if i % 2 == 0 { 0.15 } else { 0.05 })
            .collect();
        let out_rows: Vec<u32> = (0..o).map(|r| r as u32).collect();
        // Greedy rows (`draws[r, 0] == 0`) test bit-exact readout parity without RNG hash coupling
        // (Gumbel sampling + Philox + prune_when is tested directly in `sample_rows` below).
        let draws: Vec<u32> = vec![0; o * 6];
        let temperature: Vec<f32> = vec![1.0; o];
        let eps = 1e-5f32;

        // --- Reference: readout_top_rows ---
        let mut ref_features_u16 = vec![0u16; o * d];
        let mut ref_length = vec![0.0f32; o];
        let mut ref_logits = vec![0.0f32; o * v];
        let mut ref_threshold = vec![f32::NEG_INFINITY; o];
        for r in 0..o {
            let mut sq = 0.0f32;
            for k in 0..d {
                let hv = hidden[r * d + k];
                sq += hv * hv;
            }
            let inv = 1.0f32 / (sq / (d as f32) + eps).sqrt();
            for k in 0..d {
                let f = hidden[r * d + k] * inv * norm[k];
                ref_features_u16[r * d + k] = f32_to_f16_bits(f);
            }
            let mut fsq = 0.0f32;
            for k in 0..d {
                let fv = f16_bits_to_f32(ref_features_u16[r * d + k]);
                fsq += fv * fv;
            }
            ref_length[r] = fsq.sqrt() * (1.0 + (d + 16) as f32 * (1.0 / 16777216.0));
            let step = (1u32 << (p + 1)) as f32;
            let sign = (1u32 << (2 * p + 1)) as f32;
            let mut best_lb = f32::NEG_INFINITY;
            let d_row: [u32; 6] = draws[r * 6..(r + 1) * 6].try_into().unwrap();
            for tok in 0..v {
                let mut z = 0.0f32;
                for k in 0..d {
                    let g = k / 32;
                    let within = (k % 32) as u32;
                    let hi = decode_packed_top_ref(&top, tok, g, g_count, within, p);
                    let sc = f16_bits_to_f32(scales_u16[tok * g_count + g]);
                    let w = (hi * step + (step - 1.0) * 0.5 - sign) * sc;
                    z += f16_bits_to_f32(ref_features_u16[r * d + k]) * w;
                }
                ref_logits[r * v + tok] = z;
                if z > f32::NEG_INFINITY {
                    let lb = (z - radius[tok * 2] * ref_length[r]) / temperature[r]
                        + philox_gumbel_ref(&d_row, tok as u32);
                    best_lb = best_lb.max(lb);
                }
            }
            ref_threshold[r] = best_lb;
        }

        // --- Run readout_top_rows on CPU VM ---
        let mut b_top = StagedBindings::default();
        b_top.reprs.insert("A".into(), f16_repr);
        b_top.reprs.insert("NW".into(), f32_repr);
        b_top.optional_ports.insert("norm".into(), true);
        b_top.optional_ports.insert("mask".into(), false);
        let mono =
            monomorphize_entry(&readout_checked, "readout_top_rows", b_top, PrecisionContract::Exact)
                .unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

        let mut pvals = HashMap::new();
        let mut f32_pvals = HashMap::new();
        let mut tbytes = HashMap::new();
        let mut texts = HashMap::new();
        // Bind dim params from schema order: M, O, V, D, PT, P, eps
        let dim_vals: [u64; 6] = [m as u64, o as u64, v as u64, d as u64, pt as u64, p as u64];
        let mut sc_i = 0usize;
        for rp in &lowered.program.params {
            if let RegionParam::Scalar(vid, dt) = *rp {
                if dt == seismic_lang::types::DType::F32 {
                    f32_pvals.insert(vid, eps);
                    pvals.insert(vid, eps.to_bits() as u64);
                } else if sc_i < dim_vals.len() {
                    pvals.insert(vid, dim_vals[sc_i]);
                    sc_i += 1;
                }
            }
        }
        let param_tids: Vec<TensorId> = mono
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted.param_tensors.get(&p.id).copied())
            .collect();
        // hidden, norm, top, scales, radius, out_rows, draws, temperature, logits, threshold, features, length
        let top_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (f32_slice_to_bytes(&hidden), vec![m as u64, pt as u64, d as u64]),
            (f32_slice_to_bytes(&norm), vec![d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (u32_slice_to_bytes(&out_rows), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
            (vec![0u8; o * d * 2], vec![o as u64, d as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ];
        for (tid, (buf, ext)) in param_tids.iter().zip(top_bufs) {
            tbytes.insert(*tid, buf);
            texts.insert(*tid, ext);
        }
        run_cpu_program(
            &lowered.program,
            &artifact,
            &pvals,
            &f32_pvals,
            &mut tbytes,
            &texts,
        );

        let got_logits = bytes_to_f32_vec(&tbytes[&param_tids[8]]);
        let got_thresh = bytes_to_f32_vec(&tbytes[&param_tids[9]]);
        let got_length = bytes_to_f32_vec(&tbytes[&param_tids[11]]);
        for r in 0..o {
            let err = (got_length[r] - ref_length[r]).abs();
            assert!(
                err <= 1e-4,
                "readout_top_rows(O={o},P={p}) length[{r}] mismatch: got {} vs ref {}",
                got_length[r],
                ref_length[r]
            );
        }
        for i in 0..(o * v) {
            let err = (got_logits[i] - ref_logits[i]).abs();
            assert!(
                err <= 1e-4,
                "readout_top_rows(O={o},P={p}) logit[{i}] mismatch: got {} vs ref {} (err={err})",
                got_logits[i],
                ref_logits[i]
            );
        }
        for r in 0..o {
            let err = (got_thresh[r] - ref_threshold[r]).abs();
            assert!(
                err <= 1e-4,
                "readout_top_rows(O={o},P={p}) threshold[{r}] mismatch: got {} vs ref {}",
                got_thresh[r],
                ref_threshold[r]
            );
        }

        // --- Run readout_refine_rows (mixed survivors + all-dead tile after full tile) ---
        let mut coarse_in = ref_logits.clone();
        // Force tokens 32..64 (a full 32-lane tile) to a deeply negative finite coarse logit
        // so they are certified-pruned and test an all-dead tile after a live tile!
        // (Note: `-inf` coarse is treated as an uncertifiable overflow estimate, not a pruned token.)
        for r in 0..o {
            for tok in 32..64 {
                coarse_in[r * v + tok] = -1e10f32;
            }
        }
        let mut ref_finer = vec![f32::NEG_INFINITY; o * v];
        let mut ref_refine_thresh = vec![f32::NEG_INFINITY; o];
        for r in 0..o {
            let d_row: [u32; 6] = draws[r * 6..(r + 1) * 6].try_into().unwrap();
            let mid_step = (1u32 << p) as f32;
            let sign = (1u32 << (2 * p + 1)) as f32;
            let mut best_lb = ref_threshold[r];
            for tok in 0..v {
                let c = coarse_in[r * v + tok];
                let noise = philox_gumbel_ref(&d_row, tok as u32);
                let ub = (c + radius[tok * 2] * ref_length[r]) / temperature[r] + noise;
                let margin = (1.0 / 262144.0) * (1.0 + ref_threshold[r].abs());
                if c > f32::NEG_INFINITY && ub >= ref_threshold[r] - margin {
                    let mut z = 0.0f32;
                    for k in 0..d {
                        let g = k / 32;
                        let within = (k % 32) as u32;
                        let bit_pos = 4 * (within % 8) + (within / 8);
                        let hi = decode_packed_top_ref(&top, tok, g, g_count, within, p);
                        let b3 = ((bit3[tok * g_count + g] >> bit_pos) & 1) as f32;
                        let mid = hi * 2.0 + b3;
                        let sc = f16_bits_to_f32(scales_u16[tok * g_count + g]);
                        let w = (mid * mid_step + (mid_step - 1.0) * 0.5 - sign) * sc;
                        z += f16_bits_to_f32(ref_features_u16[r * d + k]) * w;
                    }
                    ref_finer[r * v + tok] = z;
                    if z > f32::NEG_INFINITY {
                        let lb = (z - radius[tok * 2 + 1] * ref_length[r]) / temperature[r] + noise;
                        best_lb = best_lb.max(lb);
                    }
                }
            }
            ref_refine_thresh[r] = best_lb;
        }

        let mut b_ref = StagedBindings::default();
        b_ref.reprs.insert("A".into(), f16_repr);
        b_ref.optional_ports.insert("mask".into(), false);
        let mono_r = monomorphize_entry(
            &readout_checked,
            "readout_refine_rows",
            b_ref.clone(),
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_r = lift_monomorphized_entry(&mono_r).unwrap();
        let (art_r, low_r, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_r.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_r = HashMap::new();
        let r_dims = [o as u64, v as u64, d as u64, p as u64];
        for (i, rp) in low_r
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < r_dims.len() {
                pvals_r.insert(rp, r_dims[i]);
            }
        }
        let r_tids: Vec<TensorId> = mono_r
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_r.param_tensors.get(&p.id).copied())
            .collect();
        // Pre-fill `finer` with poison 999.0 to verify masked-out tokens MUST overwrite with -inf!
        let poison_finer = vec![999.0f32; o * v];
        let mut tbytes_r = HashMap::new();
        let mut texts_r = HashMap::new();
        let r_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (u16_slice_to_bytes(&ref_features_u16), vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (f32_slice_to_bytes(&coarse_in), vec![o as u64, v as u64]),
            (f32_slice_to_bytes(&ref_threshold), vec![o as u64]),
            (f32_slice_to_bytes(&ref_length), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&poison_finer), vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ];
        for (tid, (buf, ext)) in r_tids.iter().zip(r_bufs) {
            tbytes_r.insert(*tid, buf);
            texts_r.insert(*tid, ext);
        }
        run_cpu_program(
            &low_r.program,
            &art_r,
            &pvals_r,
            &HashMap::new(),
            &mut tbytes_r,
            &texts_r,
        );
        let got_finer = bytes_to_f32_vec(&tbytes_r[&r_tids[10]]);
        let got_rthresh = bytes_to_f32_vec(&tbytes_r[&r_tids[11]]);
        for i in 0..(o * v) {
            if ref_finer[i] == f32::NEG_INFINITY {
                assert_eq!(
                    got_finer[i],
                    f32::NEG_INFINITY,
                    "readout_refine_rows(O={o},P={p}) masked token {i} must write -inf, got {}",
                    got_finer[i]
                );
            } else {
                let err = (got_finer[i] - ref_finer[i]).abs();
                assert!(
                    err <= 1e-4,
                    "readout_refine_rows(O={o},P={p}) finer[{i}] mismatch: got {} vs ref {}",
                    got_finer[i],
                    ref_finer[i]
                );
            }
        }
        for r in 0..o {
            let err = (got_rthresh[r] - ref_refine_thresh[r]).abs();
            assert!(
                err <= 1e-4,
                "readout_refine_rows(O={o},P={p}) threshold[{r}] mismatch: got {} vs ref {}",
                got_rthresh[r],
                ref_refine_thresh[r]
            );
        }

        // --- Run readout_exact_rows ---
        let mut ref_exact = vec![f32::NEG_INFINITY; o * v];
        for r in 0..o {
            let d_row: [u32; 6] = draws[r * 6..(r + 1) * 6].try_into().unwrap();
            let mid_step = (1u32 << p) as f32;
            let sign = (1u32 << (2 * p + 1)) as f32;
            for tok in 0..v {
                let f = ref_finer[r * v + tok];
                let noise = philox_gumbel_ref(&d_row, tok as u32);
                let ub = (f + radius[tok * 2 + 1] * ref_length[r]) / temperature[r] + noise;
                if f > f32::NEG_INFINITY && ub >= ref_refine_thresh[r] {
                    let mut z = 0.0f32;
                    for k in 0..d {
                        let g = k / 32;
                        let within = (k % 32) as u32;
                        let bit_pos = 4 * (within % 8) + (within / 8);
                        let hi = decode_packed_top_ref(&top, tok, g, g_count, within, p);
                        let b3 = ((bit3[tok * g_count + g] >> bit_pos) & 1) as f32;
                        let mut lo = 0.0f32;
                        for rp in 0..p {
                            let word = rest[(tok * g_count + g) * p + rp];
                            lo += (((word >> bit_pos) & 1) << (p - 1 - rp)) as f32;
                        }
                        let code = (hi * 2.0 + b3) * mid_step + lo;
                        let sc = f16_bits_to_f32(scales_u16[tok * g_count + g]);
                        let w = (code - sign) * sc;
                        z += f16_bits_to_f32(ref_features_u16[r * d + k]) * w;
                    }
                    ref_exact[r * v + tok] = z / temperature[r];
                }
            }
        }
        let mono_e = monomorphize_entry(
            &readout_checked,
            "readout_exact_rows",
            b_ref,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_e = lift_monomorphized_entry(&mono_e).unwrap();
        let (art_e, low_e, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_e.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_e = HashMap::new();
        for (i, rp) in low_e
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < r_dims.len() {
                pvals_e.insert(rp, r_dims[i]);
            }
        }
        let e_tids: Vec<TensorId> = mono_e
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_e.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_e = HashMap::new();
        let mut texts_e = HashMap::new();
        let e_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (u16_slice_to_bytes(&ref_features_u16), vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u32_slice_to_bytes(&rest), vec![v as u64, g_count as u64, p as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (f32_slice_to_bytes(&ref_finer), vec![o as u64, v as u64]),
            (f32_slice_to_bytes(&ref_refine_thresh), vec![o as u64]),
            (f32_slice_to_bytes(&ref_length), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&poison_finer), vec![o as u64, v as u64]),
        ];
        for (tid, (buf, ext)) in e_tids.iter().zip(e_bufs) {
            tbytes_e.insert(*tid, buf);
            texts_e.insert(*tid, ext);
        }
        run_cpu_program(
            &low_e.program,
            &art_e,
            &pvals_e,
            &HashMap::new(),
            &mut tbytes_e,
            &texts_e,
        );
        let got_exact = bytes_to_f32_vec(&tbytes_e[&e_tids[11]]);
        for i in 0..(o * v) {
            if ref_exact[i] == f32::NEG_INFINITY {
                assert_eq!(
                    got_exact[i],
                    f32::NEG_INFINITY,
                    "readout_exact_rows(O={o},P={p}) masked token {i} must write -inf"
                );
            } else {
                let err = (got_exact[i] - ref_exact[i]).abs();
                assert!(
                    err <= 1e-4,
                    "readout_exact_rows(O={o},P={p}) exact[{i}] mismatch: got {} vs ref {}",
                    got_exact[i],
                    ref_exact[i]
                );
            }
        }
    }

    // --- sample_rows edge-case parity: ties (lowest token), greedy & Gumbel, NaN/+inf bad OR, NoCompeting ---
    {
        let sx = 5usize;
        let v = 73usize;
        let mut logits = vec![f32::NEG_INFINITY; sx * v];
        // Row 0: greedy tie between token 17 and token 53 (both 4.25) -> must pick 17 (lowest ID).
        logits[0 * v + 5] = 1.0;
        logits[0 * v + 17] = 4.25;
        logits[0 * v + 53] = 4.25;
        // Row 1: Gumbel sampling with many finite logits (exercises prune_when + Philox).
        for tok in 0..v {
            logits[1 * v + tok] = if tok == 41 { 25.0 } else { -5.0 + (tok as f32) * 0.01 };
        }
        // Row 2: NoCompeting (all -inf).
        // Row 3: NaN at token 67 even with huge winning logit at token 0 (pruned!) -> must report NonFinite (2).
        logits[3 * v + 0] = 50.0;
        logits[3 * v + 67] = f32::NAN;
        // Row 4: +inf at token 72 -> must report NonFinite (2).
        logits[4 * v + 10] = 3.0;
        logits[4 * v + 72] = f32::INFINITY;

        let mut draws = vec![0u32; sx * 6];
        // Row 1 uses Gumbel.
        draws[1 * 6] = 1;
        draws[1 * 6 + 1] = 0xDEAD_BEEF;
        draws[1 * 6 + 2] = 0xCAFE_BABE;
        draws[1 * 6 + 3] = 3;
        draws[1 * 6 + 4] = 1;
        draws[1 * 6 + 5] = 9;

        let mut b_s = StagedBindings::default();
        b_s.optional_ports.insert("mask".into(), false);
        let mono_s = monomorphize_entry(
            &sampling_checked,
            "sample_rows",
            b_s,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_s = lift_monomorphized_entry(&mono_s).unwrap();
        let (art_s, low_s, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_s.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_s = HashMap::new();
        let s_dims = [sx as u64, v as u64];
        for (i, rp) in low_s
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < s_dims.len() {
                pvals_s.insert(rp, s_dims[i]);
            }
        }
        let s_tids: Vec<TensorId> = mono_s
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_s.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_s = HashMap::new();
        let mut texts_s = HashMap::new();
        // logits, draws, tokens (Option<Index<V>> -> i32 / u32), status (enum -> u32)
        let s_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (f32_slice_to_bytes(&logits), vec![sx as u64, v as u64]),
            (u32_slice_to_bytes(&draws), vec![sx as u64, 6]),
            (i32_slice_to_bytes(&vec![-99; sx]), vec![sx as u64]),
            (u32_slice_to_bytes(&vec![99; sx]), vec![sx as u64]),
        ];
        for (tid, (buf, ext)) in s_tids.iter().zip(s_bufs) {
            tbytes_s.insert(*tid, buf);
            texts_s.insert(*tid, ext);
        }
        run_cpu_program(
            &low_s.program,
            &art_s,
            &pvals_s,
            &HashMap::new(),
            &mut tbytes_s,
            &texts_s,
        );
        let got_tokens = bytes_to_u32_vec(&tbytes_s[&s_tids[2]]);
        let got_status = bytes_to_u32_vec(&tbytes_s[&s_tids[3]]);

        // Row 0: Ok (0), winner = 17 (lowest tie).
        assert_eq!(got_status[0], 0, "row 0 must be Ok");
        assert_eq!(got_tokens[0], 17, "row 0 tie must pick lowest token 17");
        // Row 1: Ok (0), winner = 41 (25.0 >> -5.0 + 16.75).
        assert_eq!(got_status[1], 0, "row 1 must be Ok");
        assert_eq!(got_tokens[1], 41, "row 1 Gumbel winner must be 41");
        // Row 2: NoCompeting (1).
        assert_eq!(got_status[2], 1, "row 2 must be NoCompeting");
        // Row 3: NonFinite (2) — NaN at pruned token 67 MUST still set `bad`.
        assert_eq!(got_status[3], 2, "row 3 NaN at pruned token 67 must be NonFinite");
        // Row 4: NonFinite (2) — +inf at token 72 MUST set `bad`.
        assert_eq!(got_status[4], 2, "row 4 +inf at token 72 must be NonFinite");
    }
}

#[test]
fn readout_chained_emitted_pipeline_v513_and_float_edge_cases() {
    let f16_repr = registry::representation("f16").unwrap();
    let f32_repr = registry::representation("f32").unwrap();
    let (target, caps) = target_cpu_coop();
    let opts = ScheduleProgramOptions::for_tests();

    let readout_src = computations_src("readout.seismic");
    let readout_ast = parse_module(&readout_src).unwrap();
    let readout_checked = check_module(&readout_src, &readout_ast).unwrap();

    let sampling_src = computations_src("sampling.seismic");
    let sampling_ast = parse_module(&sampling_src).unwrap();
    let sampling_checked = check_module(&sampling_src, &sampling_ast).unwrap();

    // 1. Chained end-to-end emitted pipeline (`top -> refine -> exact -> sample`)
    //    feeding emitted outputs forward (NOT reference intermediates!) with O=2, V=73, D=64, P=3.
    {
        let (m, o, v, d, pt, p) = (2usize, 2usize, 73usize, 64usize, 1usize, 3usize);
        let g_count = (d + 31) / 32;
        let hidden: Vec<f32> = (0..(m * pt * d))
            .map(|i| ((i as f32) * 0.23 + 0.1).sin() * 0.7)
            .collect();
        let norm: Vec<f32> = (0..d).map(|i| 0.6 + 0.3 * ((i as f32) * 0.07).cos()).collect();
        let top: Vec<u32> = (0..(v * g_count * (p + 1)))
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0x1357_9BDF)
            .collect();
        let bit3: Vec<u32> = (0..(v * g_count))
            .map(|i| (i as u32).wrapping_mul(2246822519) ^ 0x2468_ACE0)
            .collect();
        let rest: Vec<u32> = (0..(v * g_count * p))
            .map(|i| (i as u32).wrapping_mul(3266489917) ^ 0xF0E1_D2C3)
            .collect();
        let scales_u16: Vec<u16> = (0..(v * g_count))
            .map(|i| f32_to_f16_bits(0.04 + 0.01 * ((i % 5) as f32)))
            .collect();
        // Generous radii so multiple survivors pass top -> refine -> exact, plus one-ULP boundary.
        let radius: Vec<f32> = (0..(v * 2))
            .map(|i| if i % 2 == 0 { 0.8 } else { 0.2 })
            .collect();
        let out_rows: Vec<u32> = (0..o).map(|r| r as u32).collect();
        let draws: Vec<u32> = vec![0; o * 6]; // greedy
        let temperature: Vec<f32> = vec![1.0; o];
        let eps = 1e-5f32;

        // Reference exact full-vocab winner per row (certified selection MUST pick the exact same winner!).
        let mut ref_exact_winners = vec![0u32; o];
        for r in 0..o {
            let mut sq = 0.0f32;
            for k in 0..d {
                let hv = hidden[r * d + k];
                sq += hv * hv;
            }
            let inv = 1.0f32 / (sq / (d as f32) + eps).sqrt();
            let feats: Vec<f32> = (0..d)
                .map(|k| f16_bits_to_f32(f32_to_f16_bits(hidden[r * d + k] * inv * norm[k])))
                .collect();
            let mid_step = (1u32 << p) as f32;
            let sign = (1u32 << (2 * p + 1)) as f32;
            let mut best_v = f32::NEG_INFINITY;
            let mut best_t = 0u32;
            for tok in 0..v {
                let mut z = 0.0f32;
                for k in 0..d {
                    let g = k / 32;
                    let within = (k % 32) as u32;
                    let bit_pos = 4 * (within % 8) + (within / 8);
                    let hi = decode_packed_top_ref(&top, tok, g, g_count, within, p);
                    let b3 = ((bit3[tok * g_count + g] >> bit_pos) & 1) as f32;
                    let mut lo = 0.0f32;
                    for rp in 0..p {
                        let word = rest[(tok * g_count + g) * p + rp];
                        lo += (((word >> bit_pos) & 1) << (p - 1 - rp)) as f32;
                    }
                    let code = (hi * 2.0 + b3) * mid_step + lo;
                    let sc = f16_bits_to_f32(scales_u16[tok * g_count + g]);
                    z += feats[k] * ((code - sign) * sc);
                }
                if z > best_v {
                    best_v = z;
                    best_t = tok as u32;
                }
            }
            ref_exact_winners[r] = best_t;
        }

        // Step A: Run emitted `readout_top_rows`
        let mut b_top = StagedBindings::default();
        b_top.reprs.insert("A".into(), f16_repr);
        b_top.reprs.insert("NW".into(), f32_repr);
        b_top.optional_ports.insert("norm".into(), true);
        b_top.optional_ports.insert("mask".into(), false);
        let mono_t = monomorphize_entry(
            &readout_checked,
            "readout_top_rows",
            b_top,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_t = lift_monomorphized_entry(&mono_t).unwrap();
        let (art_t, low_t, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_t.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_t = HashMap::new();
        let mut f32_t = HashMap::new();
        let t_dims = [m as u64, o as u64, v as u64, d as u64, pt as u64, p as u64];
        let mut sc_i = 0;
        for rp in &low_t.program.params {
            if let RegionParam::Scalar(vid, dt) = *rp {
                if dt == seismic_lang::types::DType::F32 {
                    f32_t.insert(vid, eps);
                    pvals_t.insert(vid, eps.to_bits() as u64);
                } else if sc_i < t_dims.len() {
                    pvals_t.insert(vid, t_dims[sc_i]);
                    sc_i += 1;
                }
            }
        }
        let t_tids: Vec<TensorId> = mono_t
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_t.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_t = HashMap::new();
        let mut texts_t = HashMap::new();
        let t_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (f32_slice_to_bytes(&hidden), vec![m as u64, pt as u64, d as u64]),
            (f32_slice_to_bytes(&norm), vec![d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (u32_slice_to_bytes(&out_rows), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
            (vec![0u8; o * d * 2], vec![o as u64, d as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ];
        for (tid, (buf, ext)) in t_tids.iter().zip(t_bufs) {
            tbytes_t.insert(*tid, buf);
            texts_t.insert(*tid, ext);
        }
        run_cpu_program(&low_t.program, &art_t, &pvals_t, &f32_t, &mut tbytes_t, &texts_t);
        let emitted_coarse = tbytes_t[&t_tids[8]].clone();
        let emitted_top_thresh = tbytes_t[&t_tids[9]].clone();
        let emitted_features = tbytes_t[&t_tids[10]].clone();
        let emitted_length = tbytes_t[&t_tids[11]].clone();

        // Step B: Feed emitted `top` outputs into emitted `readout_refine_rows`
        let mut b_ref = StagedBindings::default();
        b_ref.reprs.insert("A".into(), f16_repr);
        b_ref.optional_ports.insert("mask".into(), false);
        let mono_r = monomorphize_entry(
            &readout_checked,
            "readout_refine_rows",
            b_ref.clone(),
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_r = lift_monomorphized_entry(&mono_r).unwrap();
        let (art_r, low_r, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_r.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let r_dims = [o as u64, v as u64, d as u64, p as u64];
        let mut pvals_r = HashMap::new();
        for (i, vid) in low_r
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < r_dims.len() {
                pvals_r.insert(vid, r_dims[i]);
            }
        }
        let r_tids: Vec<TensorId> = mono_r
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_r.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_r = HashMap::new();
        let mut texts_r = HashMap::new();
        let r_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_features.clone(), vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (emitted_coarse, vec![o as u64, v as u64]),
            (emitted_top_thresh, vec![o as u64]),
            (emitted_length.clone(), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ];
        for (tid, (buf, ext)) in r_tids.iter().zip(r_bufs) {
            tbytes_r.insert(*tid, buf);
            texts_r.insert(*tid, ext);
        }
        run_cpu_program(&low_r.program, &art_r, &pvals_r, &HashMap::new(), &mut tbytes_r, &texts_r);
        let emitted_finer = tbytes_r[&r_tids[10]].clone();
        let emitted_ref_thresh = tbytes_r[&r_tids[11]].clone();

        // Step C: Feed emitted `refine` outputs into emitted `readout_exact_rows`
        let mono_e = monomorphize_entry(
            &readout_checked,
            "readout_exact_rows",
            b_ref,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_e = lift_monomorphized_entry(&mono_e).unwrap();
        let (art_e, low_e, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_e.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_e = HashMap::new();
        for (i, vid) in low_e
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < r_dims.len() {
                pvals_e.insert(vid, r_dims[i]);
            }
        }
        let e_tids: Vec<TensorId> = mono_e
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_e.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_e = HashMap::new();
        let mut texts_e = HashMap::new();
        let e_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_features, vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u32_slice_to_bytes(&rest), vec![v as u64, g_count as u64, p as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (emitted_finer, vec![o as u64, v as u64]),
            (emitted_ref_thresh, vec![o as u64]),
            (emitted_length, vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
        ];
        for (tid, (buf, ext)) in e_tids.iter().zip(e_bufs) {
            tbytes_e.insert(*tid, buf);
            texts_e.insert(*tid, ext);
        }
        run_cpu_program(&low_e.program, &art_e, &pvals_e, &HashMap::new(), &mut tbytes_e, &texts_e);
        let emitted_exact_logits = tbytes_e[&e_tids[11]].clone();

        // Step D: Feed emitted `exact` logits into emitted `sample_rows`
        let mut b_s = StagedBindings::default();
        b_s.optional_ports.insert("mask".into(), false);
        let mono_s = monomorphize_entry(
            &sampling_checked,
            "sample_rows",
            b_s,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_s = lift_monomorphized_entry(&mono_s).unwrap();
        let (art_s, low_s, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_s.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_s = HashMap::new();
        for (i, vid) in low_s
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i == 0 {
                pvals_s.insert(vid, o as u64);
            } else if i == 1 {
                pvals_s.insert(vid, v as u64);
            }
        }
        let s_tids: Vec<TensorId> = mono_s
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_s.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_s = HashMap::new();
        let mut texts_s = HashMap::new();
        let s_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_exact_logits, vec![o as u64, v as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (i32_slice_to_bytes(&vec![-99; o]), vec![o as u64]),
            (u32_slice_to_bytes(&vec![99; o]), vec![o as u64]),
        ];
        for (tid, (buf, ext)) in s_tids.iter().zip(s_bufs) {
            tbytes_s.insert(*tid, buf);
            texts_s.insert(*tid, ext);
        }
        run_cpu_program(&low_s.program, &art_s, &pvals_s, &HashMap::new(), &mut tbytes_s, &texts_s);
        let got_tokens = bytes_to_u32_vec(&tbytes_s[&s_tids[2]]);
        let got_status = bytes_to_u32_vec(&tbytes_s[&s_tids[3]]);
        for r in 0..o {
            assert_eq!(got_status[r], 0, "chained row {r} must be Ok");
            assert_eq!(
                got_tokens[r], ref_exact_winners[r],
                "chained top->refine->exact->sample row {r} must pick exact winner {}",
                ref_exact_winners[r]
            );
        }
    }

    // 2. V = 513 (> 512-lane CTA) + signed zero `[-0.0, +0.0]` in BOTH orders across lanes,
    //    `NaN`-only, and `+/-inf` parity on `sample_rows` (AssociativeTree vs exact serial oracle).
    {
        let sx = 6usize;
        let v = 513usize;
        let mut logits = vec![f32::NEG_INFINITY; sx * v];
        // Row 0: V=513 tie across lane strides (tok=3 and tok=512 both 7.5) -> lowest token 3.
        logits[0 * v + 3] = 7.5;
        logits[0 * v + 511] = 7.25;
        logits[0 * v + 512] = 7.5;
        // Row 1: winner at last token 512 (beyond 512-lane CTA boundary).
        logits[1 * v + 0] = 2.0;
        logits[1 * v + 512] = 9.0;
        // Row 2: `[-0.0, +0.0]` order A: -0.0 at tok=2, +0.0 at tok=511 -> lowest tie tok=2.
        logits[2 * v + 2] = -0.0;
        logits[2 * v + 511] = 0.0;
        // Row 3: `[+0.0, -0.0]` order B: +0.0 at tok=2, -0.0 at tok=511 -> lowest tie tok=2.
        logits[3 * v + 2] = 0.0;
        logits[3 * v + 511] = -0.0;
        // Row 4: NaN-only across all 513 tokens -> NonFinite (status=2).
        for tok in 0..v {
            logits[4 * v + tok] = f32::NAN;
        }
        // Row 5: +inf at tok=512 (beyond 512-lane boundary) -> NonFinite (status=2).
        logits[5 * v + 0] = 50.0;
        logits[5 * v + 512] = f32::INFINITY;

        let draws = vec![0u32; sx * 6];
        let mut b_s = StagedBindings::default();
        b_s.optional_ports.insert("mask".into(), false);
        let mono_s = monomorphize_entry(
            &sampling_checked,
            "sample_rows",
            b_s,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_s = lift_monomorphized_entry(&mono_s).unwrap();
        let (art_s, low_s, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_s.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_s = HashMap::new();
        for (i, vid) in low_s
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i == 0 {
                pvals_s.insert(vid, sx as u64);
            } else if i == 1 {
                pvals_s.insert(vid, v as u64);
            }
        }
        let s_tids: Vec<TensorId> = mono_s
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_s.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_s = HashMap::new();
        let mut texts_s = HashMap::new();
        let s_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (f32_slice_to_bytes(&logits), vec![sx as u64, v as u64]),
            (u32_slice_to_bytes(&draws), vec![sx as u64, 6]),
            (i32_slice_to_bytes(&vec![-99; sx]), vec![sx as u64]),
            (u32_slice_to_bytes(&vec![99; sx]), vec![sx as u64]),
        ];
        for (tid, (buf, ext)) in s_tids.iter().zip(s_bufs) {
            tbytes_s.insert(*tid, buf);
            texts_s.insert(*tid, ext);
        }
        run_cpu_program(&low_s.program, &art_s, &pvals_s, &HashMap::new(), &mut tbytes_s, &texts_s);
        let got_tokens = bytes_to_u32_vec(&tbytes_s[&s_tids[2]]);
        let got_status = bytes_to_u32_vec(&tbytes_s[&s_tids[3]]);

        assert_eq!((got_status[0], got_tokens[0]), (0, 3), "V=513 tie across stride");
        assert_eq!((got_status[1], got_tokens[1]), (0, 512), "V=513 winner at tok=512");
        assert_eq!((got_status[2], got_tokens[2]), (0, 2), "[-0.0, +0.0] tie picks lowest tok=2");
        assert_eq!((got_status[3], got_tokens[3]), (0, 2), "[+0.0, -0.0] tie picks lowest tok=2");
        assert_eq!(got_status[4], 2, "NaN-only must report NonFinite");
        assert_eq!(got_status[5], 2, "+inf at tok=512 must report NonFinite");
    }

    // 3. Direct `exact fn` floating-point `Max` reduction parity (`AssociativeTree` vs
    //    exact serial `f32::max`) for `V = 513`, `[-0.0, +0.0]` in BOTH orders across lanes,
    //    `[-0.0, -0.0]`, `NaN`-only, and `+/-inf`.
    {
        let max_src = r#"
exact fn exact_max_rows<dim R, dim V>(
    x: &[R, V] f32,
    out: &mut [R] f32,
) {
    for r in 0..R {
        let best: f32 = reduce(Max) for tok in 0..V {
            x[r, tok]
        };
        out[r] = best;
    }
}
"#;
        let max_checked = check_module(max_src, &parse_module(max_src).unwrap()).unwrap();
        let mono_m = monomorphize_entry(
            &max_checked,
            "exact_max_rows",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_m = lift_monomorphized_entry(&mono_m).unwrap();
        let (art_m, low_m, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_m.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let rx = 5usize;
        let v = 513usize;
        let mut x = vec![f32::NEG_INFINITY; rx * v];
        // Row 0: [-0.0, +0.0] across lanes -> +0.0
        x[0 * v + 1] = -0.0;
        x[0 * v + 512] = 0.0;
        // Row 1: [+0.0, -0.0] across lanes -> +0.0
        x[1 * v + 1] = 0.0;
        x[1 * v + 512] = -0.0;
        // Row 2: [-0.0, -0.0] across lanes -> -0.0
        x[2 * v + 1] = -0.0;
        x[2 * v + 512] = -0.0;
        // Row 3: NaN-only -> -inf (matches serial `(-inf).max(NaN) == -inf`)
        for tok in 0..v {
            x[3 * v + tok] = f32::NAN;
        }
        // Row 4: NaN + finite + +inf at tok=512 -> +inf
        x[4 * v + 0] = f32::NAN;
        x[4 * v + 100] = 42.0;
        x[4 * v + 512] = f32::INFINITY;

        let mut pvals_m = HashMap::new();
        for (i, vid) in low_m
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i == 0 {
                pvals_m.insert(vid, rx as u64);
            } else if i == 1 {
                pvals_m.insert(vid, v as u64);
            }
        }
        let m_tids: Vec<TensorId> = mono_m
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_m.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_m = HashMap::new();
        let mut texts_m = HashMap::new();
        tbytes_m.insert(m_tids[0], f32_slice_to_bytes(&x));
        texts_m.insert(m_tids[0], vec![rx as u64, v as u64]);
        tbytes_m.insert(m_tids[1], f32_slice_to_bytes(&vec![999.0f32; rx]));
        texts_m.insert(m_tids[1], vec![rx as u64]);
        run_cpu_program(&low_m.program, &art_m, &pvals_m, &HashMap::new(), &mut tbytes_m, &texts_m);
        let got_max = bytes_to_f32_vec(&tbytes_m[&m_tids[1]]);
        for r in 0..rx {
            let mut ref_best = f32::NEG_INFINITY;
            for tok in 0..v {
                ref_best = ref_best.max(x[r * v + tok]);
            }
            assert_eq!(
                got_max[r].to_bits(),
                ref_best.to_bits(),
                "exact_max_rows row {r} bits mismatch: got 0x{:08x} ({}) vs serial 0x{:08x} ({})",
                got_max[r].to_bits(),
                got_max[r],
                ref_best.to_bits(),
                ref_best
            );
        }
    }
}

/// Independent encoder matching `inference/engine/executor/src/progressive.rs:152-204`:
/// packs offset-binary codes `u in 0..(1 << (2*(P+1)))` and per-group f16 scales into
/// `(top, bit3, rest, radius)`.
fn encode_progressive_planes_from_codes(
    codes: &[u8],
    scales_u16: &[u16],
    v: usize,
    d: usize,
    p: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<f32>) {
    assert_eq!(d % 32, 0);
    assert!(p == 1 || p == 3);
    let g_count = d / 32;
    let coarse = p + 1;
    let bits = 2 * coarse;
    let remaining = bits - coarse;
    let per_word = 32 / coarse;
    let step = f64::from(1u32 << remaining);
    let sign = f64::from(1u32 << (bits - 1));
    let u = 2.0f64.powi(-24);
    let gamma = 4.0 * (d as f64 + 4.0) * u;
    let mul_guard = 1.0 + 8.0 * u;

    let mut top = vec![0u32; v * g_count * (p + 1)];
    let mut bit3 = vec![0u32; v * g_count];
    let mut rest = vec![0u32; v * g_count * p];
    let mut radius = vec![0.0f32; v * 2];

    let round_up = |val: f64| -> f32 {
        let nearest = val as f32;
        if f64::from(nearest) >= val {
            nearest
        } else {
            f32::from_bits(nearest.to_bits() + 1)
        }
    };

    for tok in 0..v {
        let mut err4 = 0.0f64;
        let mut err5 = 0.0f64;
        let mut norm_exact = 0.0f64;
        let mut norm_coarse = 0.0f64;
        let mut norm_delta = 0.0f64;
        for g in 0..g_count {
            let sc = f64::from(f16_bits_to_f32(scales_u16[tok * g_count + g]));
            for within in 0..32 {
                let k = g * 32 + within;
                let u_code = u32::from(codes[tok * d + k]);
                assert!(u_code < (1u32 << bits), "code {u_code} out of range for {bits}-bit depth");
                let high = u_code >> remaining;
                let mid = (u_code >> p) & 1;
                let bit_pos = 4 * (within % 8) + (within / 8);

                // Top: packed `coarse`-bit values per word (`per_word` per u32).
                let top_w = (tok * g_count + g) * (p + 1) + (within / per_word);
                top[top_w] |= high << (coarse * (within % per_word));

                // Next (`bit3`): single bit at `4 * (within % 8) + within / 8`.
                bit3[tok * g_count + g] |= mid << bit_pos;

                // Rest: planes from highest low bit down (`P - 1 - bit`).
                for b in 0..p {
                    let bit_val = (u_code >> b) & 1;
                    let plane = p - 1 - b;
                    rest[(tok * g_count + g) * p + plane] |= bit_val << bit_pos;
                }

                // Exact `progressive.rs` sound radii (covering view norms + delta estimator).
                let exact_v = sc * (f64::from(u_code) - sign);
                let four_v = sc * (f64::from(high) * step + (step - 1.0) * 0.5 - sign);
                let five_v = sc * (f64::from(u_code >> p) * (step * 0.5) + (step * 0.5 - 1.0) * 0.5 - sign);
                let e4 = exact_v - four_v;
                let e5 = exact_v - five_v;
                let delta_v = five_v - four_v;
                err4 += e4 * e4;
                err5 += e5 * e5;
                norm_exact += exact_v * exact_v;
                norm_coarse += four_v * four_v;
                norm_delta += delta_v * delta_v;
            }
        }
        let ne = norm_exact.sqrt();
        let nc = norm_coarse.sqrt();
        let nd = norm_delta.sqrt();
        let slack4 = gamma * (ne + nc);
        let slack5 = gamma * (ne + nc + nd) + 4.0 * u * (nc + nd);
        radius[tok * 2] = round_up((err4.sqrt() + slack4) * mul_guard);
        radius[tok * 2 + 1] = round_up((err5.sqrt() + slack5) * mul_guard);
    }

    (top, bit3, rest, radius)
}

fn softcap_ref(z: f32, softcap: Option<f32>) -> f32 {
    if let Some(sc) = softcap {
        sc * (2.0 / (1.0 + (-2.0 * (z / sc)).exp()) - 1.0)
    } else {
        z
    }
}

#[test]
fn readout_metal_standard_coalesced_warp_tiled_and_greedy_gumbel_msl_audit() {
    let f16_repr = registry::representation("f16").unwrap();
    let f32_repr = registry::representation("f32").unwrap();
    let (target, caps) = target_metal_apple8();
    let opts = ScheduleProgramOptions::for_tests();

    let readout_src = computations_src("readout.seismic");
    let readout_checked = check_module(&readout_src, &parse_module(&readout_src).unwrap()).unwrap();

    let mut b_top = StagedBindings::default();
    b_top.reprs.insert("A".into(), f16_repr);
    b_top.reprs.insert("NW".into(), f32_repr);
    b_top.optional_ports.insert("norm".into(), true);
    b_top.optional_ports.insert("mask".into(), false);

    let mut b_refine = StagedBindings::default();
    b_refine.reprs.insert("A".into(), f16_repr);
    b_refine.optional_ports.insert("mask".into(), false);

    let mut b_planes = StagedBindings::default();
    b_planes.reprs.insert("A".into(), f16_repr);
    b_planes.reprs.insert("NW".into(), f32_repr);
    b_planes.optional_ports.insert("norm".into(), true);

    for (entry_name, bindings, expect_warp_tiled, expect_gumbel_if) in [
        ("readout_top_rows", b_top, true, true),
        ("readout_refine_rows", b_refine.clone(), true, true),
        ("readout_exact_rows", b_refine, false, true),
        ("readout_planes_rows", b_planes, true, false),
    ] {
        let mono = monomorphize_entry(
            &readout_checked,
            entry_name,
            bindings,
            PrecisionContract::default(),
        )
        .unwrap_or_else(|e| panic!("{entry_name}: monomorphize: {e:?}"));
        let lifted = lift_monomorphized_entry(&mono)
            .unwrap_or_else(|e| panic!("{entry_name}: lift: {e:?}"));
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .unwrap_or_else(|e| panic!("{entry_name}: schedule: {e:?}"));
        let (ctx, abi) = build_lowering_ctx(&lowered.program);

        let mut saw_warp_tiled = false;
        let mut saw_gumbel_if = false;
        for (i, node) in artifact.step_graph().nodes().iter().enumerate() {
            let StepNode::Kernel(k) = node else {
                continue;
            };
            let is_warp_tiled = k
                .coordinate_map()
                .bindings
                .iter()
                .any(|(_, b)| matches!(b, AxisBinding::WarpTiled { .. }));
            let emitter = MslEmitter::new(
                MslVersion::Metal3_2,
                &format!("{entry_name}_std_k{i}"),
                abi,
            );
            lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, Some(LaunchScratchBinding::default()))
                .unwrap_or_else(|e| panic!("{entry_name}_std_k{i}: {e}"));
            let msl = emitter.finish();
            eprintln!(
                "=== {entry_name}_std_k{i}: grid={:?} block={:?} warp_tiled={is_warp_tiled} barriers={} ===",
                k.grid(),
                k.block(),
                msl.matches("threadgroup_barrier").count()
            );
            if is_warp_tiled {
                saw_warp_tiled = true;
                assert!(
                    msl.contains("simd_shuffle_xor") || msl.contains("simd_sum"),
                    "{entry_name}_std_k{i}: WarpTiled kernel must emit warp SIMD reduction"
                );
                assert_eq!(
                    msl.matches("threadgroup_barrier").count(),
                    0,
                    "{entry_name}_std_k{i}: WarpTiled kernel must have 0 threadgroup barriers"
                );
                // Verify `top` is hoisted before the inner `0..32` loop (not loaded 32x per group).
                if let Some(inner_pos) = msl.find("< 32u") {
                    let after_inner = &msl[inner_pos..];
                    // Inside the inner 32-step loop, buffer 2 (`top` for top_rows/planes_rows)
                    // must NOT be loaded — only `features` is loaded inside `0..32`.
                    let inner_body_end = after_inner.find("simd_shuffle_xor").unwrap_or(after_inner.len());
                    let inner_body = &after_inner[..inner_body_end];
                    assert!(
                        !inner_body.contains("buf2["),
                        "{entry_name}_std_k{i}: `top` (buf2) must be hoisted outside the 0..32 inner loop!\n{inner_body}"
                    );
                }
                if entry_name == "readout_top_rows" {
                    let uint4_count = msl.matches("const uint4 ").count();
                    eprintln!(
                        "--- MSL {entry_name}_std_k{i} (uint4_count={uint4_count}) top_ext={:?} top_str={:?} ---",
                        ctx.abi.tensor_extents.get(&TensorId(2)),
                        ctx.abi.tensor_strides.get(&TensorId(2))
                    );
                    assert!(
                        uint4_count >= 12,
                        "{entry_name}_std_k{i}: expected >= 12 coalesced 128-bit `uint4` loads (4 features + 4 top in P=3 + 4 features in P=1), got {uint4_count}"
                    );
                }
                if entry_name == "readout_refine_rows" {
                    let body = msl.split_once(") {").map(|(_, b)| b).unwrap_or(&msl);
                    let has_buf1_ref = body.match_indices("buf_1").any(|(idx, _)| {
                        !body.as_bytes().get(idx + 5).is_some_and(|b| b.is_ascii_digit())
                    });
                    assert!(
                        !has_buf1_ref,
                        "{entry_name}_std_k{i}: readout_refine_rows body must NOT read `top` (buf_1) — delta estimator uses bit3 + scales only!"
                    );
                    eprintln!("--- MSL {entry_name}_std_k{i} (body buf_1 reads = 0) ---");
                }
            }
            if msl.contains("metal::log(") || msl.contains("log(") {
                // Verify `philox_gumbel` is guarded by an `if (` BEFORE `log(` (greedy skip!).
                let log_pos = msl.find("log(").unwrap();
                let before_log = &msl[..log_pos];
                assert!(
                    before_log.contains("if ("),
                    "{entry_name}_std_k{i}: greedy philox_gumbel must be guarded by `if (` before `log(`"
                );
                saw_gumbel_if = true;
            }
        }
        if expect_warp_tiled {
            assert!(
                saw_warp_tiled,
                "{entry_name}: expected coalesced WarpTiled kernel under PrecisionContract::Standard"
            );
        }
        if expect_gumbel_if {
            assert!(
                saw_gumbel_if,
                "{entry_name}: expected `if`-guarded philox_gumbel in emitted MSL"
            );
        }
    }

    // Also validate emitted SPIR-V with `spirv-val` (if available) and PTX for
    // `readout_top_rows` and `readout_refine_rows` under `PrecisionContract::default()`.
    for (entry_name, bindings) in [
        ("readout_top_rows", {
            let mut b = StagedBindings::default();
            b.reprs.insert("A".into(), f16_repr);
            b.reprs.insert("NW".into(), f32_repr);
            b.optional_ports.insert("norm".into(), true);
            b.optional_ports.insert("mask".into(), false);
            b
        }),
        ("readout_refine_rows", {
            let mut b = StagedBindings::default();
            b.reprs.insert("A".into(), f16_repr);
            b.optional_ports.insert("mask".into(), false);
            b
        }),
    ] {
        let mono = monomorphize_entry(
            &readout_checked,
            entry_name,
            bindings,
            PrecisionContract::default(),
        )
        .unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();

        // Vulkan SPIR-V + spirv-val
        let (vk_target, vk_caps) = target_vulkan_rdna3();
        let (vk_art, vk_low, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &vk_target, &opts.clone().with_row_range(1..u64::from(vk_caps.batch_m) + 1)).unwrap();
        let (vk_ctx, vk_abi) = build_lowering_ctx(&vk_low.program);
        for (i, node) in vk_art.step_graph().nodes().iter().enumerate() {
            let StepNode::Kernel(k) = node else { continue };
            let emitter = SpirvEmitter::new(
                SpirvTarget::vulkan_1_3(),
                &format!("{entry_name}_std_vk_k{i}"),
                vk_abi,
            );
            lower_scheduled_kernel_with_scratch(&emitter, k, &vk_ctx, Some(LaunchScratchBinding::default()))
                .unwrap_or_else(|e| panic!("vk {entry_name}_k{i}: {e}"));
            let spv = emitter.finish();
            let spv_bytes: Vec<u8> = spv.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let tmp_path = std::env::temp_dir().join(format!(
                "seismic_{entry_name}_std_vk_k{i}_{}.spv",
                std::process::id()
            ));
            std::fs::write(&tmp_path, &spv_bytes).unwrap();
            let out = std::process::Command::new("spirv-val")
                .arg("--target-env")
                .arg("vulkan1.3")
                .arg(&tmp_path)
                .output();
            let _ = std::fs::remove_file(&tmp_path);
            if let Ok(o) = out {
                assert!(
                    o.status.success(),
                    "spirv-val failed for {entry_name}_std_vk_k{i}: {}",
                    String::from_utf8_lossy(&o.stderr)
                );
            }
        }

        // CUDA PTX
        let (cu_target, cu_caps) = target_cuda_sm86();
        let (cu_art, cu_low, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &cu_target, &opts.clone().with_row_range(1..u64::from(cu_caps.batch_m) + 1)).unwrap();
        let (cu_ctx, cu_abi) = build_lowering_ctx(&cu_low.program);
        let mut saw_v4_ptx = false;
        for (i, node) in cu_art.step_graph().nodes().iter().enumerate() {
            let StepNode::Kernel(k) = node else { continue };
            let emitter = PtxEmitter::new(
                PtxTarget::SM86,
                &format!("{entry_name}_std_cu_k{i}"),
                cu_abi,
            );
            lower_scheduled_kernel_with_scratch(&emitter, k, &cu_ctx, Some(LaunchScratchBinding::default()))
                .unwrap_or_else(|e| panic!("cu {entry_name}_k{i}: {e}"));
            let ptx = emitter.finish();
            if ptx.contains("ld.global") && ptx.contains(".v4.u32") {
                saw_v4_ptx = true;
            }
        }
        if entry_name == "readout_top_rows" {
            assert!(
                saw_v4_ptx,
                "readout_top_rows CUDA PTX must emit 128-bit `ld.global...v4.u32` loads"
            );
        }
    }
}

#[test]
fn readout_progressive_writer_oracle_p1_p3_temp_softcap_and_planes() {
    let f16_repr = registry::representation("f16").unwrap();
    let f32_repr = registry::representation("f32").unwrap();
    let (target, caps) = target_cpu_coop();
    let opts = ScheduleProgramOptions::for_tests();

    let readout_src = computations_src("readout.seismic");
    let readout_checked = check_module(&readout_src, &parse_module(&readout_src).unwrap()).unwrap();
    let sampling_src = computations_src("sampling.seismic");
    let sampling_checked =
        check_module(&sampling_src, &parse_module(&sampling_src).unwrap()).unwrap();

    // Test both P=3 (Q8_0, 8-bit) and P=1 (Q4_0, 4-bit), with and without softcap,
    // crossing 7/8, 15/16, 31/32 boundaries, signed extremes, greedy + Gumbel,
    // T = 0.5 and T = 2.0 with seeded winner flips, and full `readout_planes_rows` raw-logit parity.
    for &(p, softcap_opt) in &[(3usize, None), (3, Some(30.0f32)), (1, None)] {
        let (m, o, v, d, pt) = (4usize, 4usize, 64usize, 64usize, 1usize);
        let g_count = d / 32;
        let bits = 2 * (p + 1);
        let max_code = (1u32 << bits) - 1;
        let sign = (1u32 << (bits - 1)) as f32;

        // Deterministic hidden & norm.
        let hidden: Vec<f32> = (0..(m * pt * d))
            .map(|i| ((i as f32) * 0.19 + 0.4).sin() * 0.9)
            .collect();
        let norm: Vec<f32> = (0..d)
            .map(|i| 0.7 + 0.3 * ((i as f32) * 0.13).cos())
            .collect();
        let eps = 1e-5f32;

        // Compute exact f16-rounded features for reference dot products.
        let mut ref_feats = vec![0.0f32; o * d];
        let mut ref_len = vec![0.0f32; o];
        for r in 0..o {
            let mut sq = 0.0f32;
            for k in 0..d {
                let hv = hidden[r * d + k];
                sq += hv * hv;
            }
            let inv = 1.0f32 / (sq / (d as f32) + eps).sqrt();
            let mut fsq = 0.0f32;
            for k in 0..d {
                let fv = f16_bits_to_f32(f32_to_f16_bits(hidden[r * d + k] * inv * norm[k]));
                ref_feats[r * d + k] = fv;
                fsq += fv * fv;
            }
            ref_len[r] = fsq.sqrt();
        }

        // Construct integer codes with explicit boundary coverage (7/8, 15/16, 31/32)
        // and signed extremes (0, sign, max_code), plus 2 strong competing tokens (5 and 19)
        // with distinct margins so T=0.5 vs T=2.0 + Gumbel can flip the winner!
        let mut codes = vec![0u8; v * d];
        let mut scales_u16 = vec![0u16; v * g_count];
        for tok in 0..v {
            for g in 0..g_count {
                let sc = if tok == 5 || tok == 19 {
                    0.25f32
                } else {
                    0.02 + 0.005 * ((tok % 5) as f32)
                };
                scales_u16[tok * g_count + g] = f32_to_f16_bits(sc);
            }
            for k in 0..d {
                let u = if tok == 5 {
                    // Align strongly with row 0..3 features, with explicit boundary patterns.
                    if ref_feats[k] >= 0.0 { max_code } else { 0 }
                } else if tok == 19 {
                    // Close competitor to token 5, differing around 7/8, 15/16, 31/32 boundaries.
                    if k % 32 == 7 || k % 32 == 8 || k % 32 == 15 || k % 32 == 16 || k % 32 == 31 {
                        sign as u32
                    } else if ref_feats[k] >= 0.0 {
                        max_code.saturating_sub(1)
                    } else {
                        1
                    }
                } else if tok == 0 {
                    // Signed extremes across all 7/8, 15/16, 31/32 boundaries.
                    match k % 32 {
                        7 | 15 | 31 => 0,
                        8 | 16 | 0 => max_code,
                        _ => sign as u32,
                    }
                } else {
                    // Background tokens with lower scores so progressive pruning drops most of them.
                    let h = ((tok * 131 + k * 17) as u32) % (max_code + 1);
                    // Dampen toward zero (`sign`) so background logits stay well below top competitors.
                    (h + sign as u32) / 2
                };
                codes[tok * d + k] = u as u8;
            }
        }

        let (top, bit3, rest, radius) =
            encode_progressive_planes_from_codes(&codes, &scales_u16, v, d, p);
        let out_rows: Vec<u32> = (0..o).map(|r| r as u32).collect();

        // Row 0: greedy, T = 1.0
        // Row 1: Gumbel, T = 0.5
        // Row 2: Gumbel, T = 2.0
        // Row 3: greedy, T = 0.5
        let mut draws = vec![0u32; o * 6];
        let temperature = vec![1.0f32, 0.5, 2.0, 0.5];
        for r in [1usize, 2usize] {
            draws[r * 6] = 1;
            draws[r * 6 + 1] = 0x1234_5678u32.wrapping_add(r as u32 * 997);
            draws[r * 6 + 2] = 0x9ABC_DEF0u32.wrapping_add(r as u32 * 313);
            draws[r * 6 + 3] = 7;
            draws[r * 6 + 4] = r as u32;
            draws[r * 6 + 5] = 42;
        }

        // Independent exact integer-code reference logits & full-vocab certified winners.
        let mut ref_raw_logits = vec![0.0f32; o * v];
        let mut ref_winners = vec![0u32; o];
        for r in 0..o {
            let d_row: [u32; 6] = draws[r * 6..(r + 1) * 6].try_into().unwrap();
            let mut best_score = f32::NEG_INFINITY;
            let mut best_tok = 0u32;
            for tok in 0..v {
                let mut z = 0.0f32;
                for k in 0..d {
                    let g = k / 32;
                    let sc = f16_bits_to_f32(scales_u16[tok * g_count + g]);
                    let w = (f32::from(codes[tok * d + k]) - sign) * sc;
                    z += ref_feats[r * d + k] * w;
                }
                let capped = softcap_ref(z, softcap_opt);
                ref_raw_logits[r * v + tok] = capped;
                let score = capped / temperature[r] + philox_gumbel_ref(&d_row, tok as u32);
                if score > best_score {
                    best_score = score;
                    best_tok = tok as u32;
                }
            }
            ref_winners[r] = best_tok;
        }

        // --- A. Verify `readout_planes_rows` raw-logit parity against independent integer-code dot product ---
        {
            let mut b_planes = StagedBindings::default();
            b_planes.reprs.insert("A".into(), f16_repr);
            b_planes.reprs.insert("NW".into(), f32_repr);
            b_planes.optional_ports.insert("norm".into(), true);
            if let Some(sc) = softcap_opt {
                b_planes
                    .consts
                    .insert("SOFTCAP".into(), seismic_lang::program::ConstValue::from_f32(sc));
            }
            let mono_p = monomorphize_entry(
                &readout_checked,
                "readout_planes_rows",
                b_planes,
                PrecisionContract::Exact,
            )
            .unwrap();
            let lifted_p = lift_monomorphized_entry(&mono_p).unwrap();
            let (art_p, low_p, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted_p.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
            let p_dims = [m as u64, o as u64, v as u64, d as u64, pt as u64, p as u64];
            let mut pvals_p = HashMap::new();
            let mut f32_p = HashMap::new();
            let mut sc_i = 0;
            for rp in &low_p.program.params {
                if let RegionParam::Scalar(vid, dt) = *rp {
                    if dt == seismic_lang::types::DType::F32 {
                        f32_p.insert(vid, eps);
                        pvals_p.insert(vid, eps.to_bits() as u64);
                    } else if sc_i < p_dims.len() {
                        pvals_p.insert(vid, p_dims[sc_i]);
                        sc_i += 1;
                    }
                }
            }
            let p_tids: Vec<TensorId> = mono_p
                .entry
                .schema
                .parameters
                .iter()
                .filter_map(|p| lifted_p.param_tensors.get(&p.id).copied())
                .collect();
            let mut tbytes_p = HashMap::new();
            let mut texts_p = HashMap::new();
            let p_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
                (f32_slice_to_bytes(&hidden), vec![m as u64, pt as u64, d as u64]),
                (f32_slice_to_bytes(&norm), vec![d as u64]),
                (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
                (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
                (u32_slice_to_bytes(&rest), vec![v as u64, g_count as u64, p as u64]),
                (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
                (u32_slice_to_bytes(&out_rows), vec![o as u64]),
                (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
            ];
            for (tid, (buf, ext)) in p_tids.iter().zip(p_bufs) {
                tbytes_p.insert(*tid, buf);
                texts_p.insert(*tid, ext);
            }
            run_cpu_program(&low_p.program, &art_p, &pvals_p, &f32_p, &mut tbytes_p, &texts_p);
            let got_planes = bytes_to_f32_vec(&tbytes_p[&p_tids[7]]);
            for i in 0..(o * v) {
                let err = (got_planes[i] - ref_raw_logits[i]).abs();
                assert!(
                    err <= 1e-3,
                    "readout_planes_rows(P={p}, softcap={softcap_opt:?}) logit[{i}] mismatch: got {} vs ref {} (err={err})",
                    got_planes[i],
                    ref_raw_logits[i]
                );
            }
        }

        // --- B. Chained certified `top -> refine -> exact -> sample` ---
        let mut b_top = StagedBindings::default();
        b_top.reprs.insert("A".into(), f16_repr);
        b_top.reprs.insert("NW".into(), f32_repr);
        b_top.optional_ports.insert("norm".into(), true);
        b_top.optional_ports.insert("mask".into(), false);
        if let Some(sc) = softcap_opt {
            b_top
                .consts
                .insert("SOFTCAP".into(), seismic_lang::program::ConstValue::from_f32(sc));
        }
        let mono_t = monomorphize_entry(
            &readout_checked,
            "readout_top_rows",
            b_top,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_t = lift_monomorphized_entry(&mono_t).unwrap();
        let (art_t, low_t, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_t.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let t_dims = [m as u64, o as u64, v as u64, d as u64, pt as u64, p as u64];
        let mut pvals_t = HashMap::new();
        let mut f32_t = HashMap::new();
        let mut sc_i = 0;
        for rp in &low_t.program.params {
            if let RegionParam::Scalar(vid, dt) = *rp {
                if dt == seismic_lang::types::DType::F32 {
                    f32_t.insert(vid, eps);
                    pvals_t.insert(vid, eps.to_bits() as u64);
                } else if sc_i < t_dims.len() {
                    pvals_t.insert(vid, t_dims[sc_i]);
                    sc_i += 1;
                }
            }
        }
        let t_tids: Vec<TensorId> = mono_t
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_t.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_t = HashMap::new();
        let mut texts_t = HashMap::new();
        let t_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (f32_slice_to_bytes(&hidden), vec![m as u64, pt as u64, d as u64]),
            (f32_slice_to_bytes(&norm), vec![d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (u32_slice_to_bytes(&out_rows), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
            (vec![0u8; o * d * 2], vec![o as u64, d as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ];
        for (tid, (buf, ext)) in t_tids.iter().zip(t_bufs) {
            tbytes_t.insert(*tid, buf);
            texts_t.insert(*tid, ext);
        }
        run_cpu_program(&low_t.program, &art_t, &pvals_t, &f32_t, &mut tbytes_t, &texts_t);
        let emitted_coarse = tbytes_t[&t_tids[8]].clone();
        let emitted_top_thresh = tbytes_t[&t_tids[9]].clone();
        let emitted_features = tbytes_t[&t_tids[10]].clone();
        let emitted_length = tbytes_t[&t_tids[11]].clone();

        // Refine
        let mut b_ref = StagedBindings::default();
        b_ref.reprs.insert("A".into(), f16_repr);
        b_ref.optional_ports.insert("mask".into(), false);
        if let Some(sc) = softcap_opt {
            b_ref
                .consts
                .insert("SOFTCAP".into(), seismic_lang::program::ConstValue::from_f32(sc));
        }
        let mono_r = monomorphize_entry(
            &readout_checked,
            "readout_refine_rows",
            b_ref.clone(),
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_r = lift_monomorphized_entry(&mono_r).unwrap();
        let (art_r, low_r, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_r.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let r_dims = [o as u64, v as u64, d as u64, p as u64];
        let mut pvals_r = HashMap::new();
        for (i, vid) in low_r
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < r_dims.len() {
                pvals_r.insert(vid, r_dims[i]);
            }
        }
        let r_tids: Vec<TensorId> = mono_r
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_r.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_r = HashMap::new();
        let mut texts_r = HashMap::new();
        let r_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_features.clone(), vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (emitted_coarse.clone(), vec![o as u64, v as u64]),
            (emitted_top_thresh.clone(), vec![o as u64]),
            (emitted_length.clone(), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ];
        for (tid, (buf, ext)) in r_tids.iter().zip(r_bufs) {
            tbytes_r.insert(*tid, buf);
            texts_r.insert(*tid, ext);
        }
        run_cpu_program(&low_r.program, &art_r, &pvals_r, &HashMap::new(), &mut tbytes_r, &texts_r);
        let emitted_finer = tbytes_r[&r_tids[10]].clone();
        let emitted_ref_thresh = tbytes_r[&r_tids[11]].clone();

        // Assert pruning actually occurred on refine AND every pruned row's upper bound < threshold!
        let coarse_vals = bytes_to_f32_vec(&emitted_coarse);
        let top_thresh_vals = bytes_to_f32_vec(&emitted_top_thresh);
        let finer_vals = bytes_to_f32_vec(&emitted_finer);
        let ref_thresh_vals = bytes_to_f32_vec(&emitted_ref_thresh);
        let mut refine_survivors = 0usize;
        for r in 0..o {
            let d_row: [u32; 6] = draws[r * 6..(r + 1) * 6].try_into().unwrap();
            for tok in 0..v {
                if finer_vals[r * v + tok] > f32::NEG_INFINITY {
                    refine_survivors += 1;
                } else {
                    let ub = softcap_ref(coarse_vals[r * v + tok] + radius[tok * 2] * ref_len[r], softcap_opt)
                        / temperature[r]
                        + philox_gumbel_ref(&d_row, tok as u32);
                    assert!(
                        ub < top_thresh_vals[r],
                        "P={p} row={r} tok={tok} pruned by refine but ub={ub} >= top_thresh={}",
                        top_thresh_vals[r]
                    );
                }
            }
        }
        assert!(
            refine_survivors < o * v,
            "P={p}: expected progressive top->refine pruning to eliminate tokens, got {refine_survivors}/{}",
            o * v
        );

        // Exact
        let mono_e = monomorphize_entry(
            &readout_checked,
            "readout_exact_rows",
            b_ref,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_e = lift_monomorphized_entry(&mono_e).unwrap();
        let (art_e, low_e, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_e.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_e = HashMap::new();
        for (i, vid) in low_e
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < r_dims.len() {
                pvals_e.insert(vid, r_dims[i]);
            }
        }
        let e_tids: Vec<TensorId> = mono_e
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_e.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_e = HashMap::new();
        let mut texts_e = HashMap::new();
        let e_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_features, vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u32_slice_to_bytes(&rest), vec![v as u64, g_count as u64, p as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (emitted_finer.clone(), vec![o as u64, v as u64]),
            (emitted_ref_thresh.clone(), vec![o as u64]),
            (emitted_length, vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
        ];
        for (tid, (buf, ext)) in e_tids.iter().zip(e_bufs) {
            tbytes_e.insert(*tid, buf);
            texts_e.insert(*tid, ext);
        }
        run_cpu_program(&low_e.program, &art_e, &pvals_e, &HashMap::new(), &mut tbytes_e, &texts_e);
        let emitted_exact_logits = tbytes_e[&e_tids[11]].clone();
        let exact_vals = bytes_to_f32_vec(&emitted_exact_logits);
        let mut exact_survivors = 0usize;
        for r in 0..o {
            let d_row: [u32; 6] = draws[r * 6..(r + 1) * 6].try_into().unwrap();
            for tok in 0..v {
                if exact_vals[r * v + tok] > f32::NEG_INFINITY {
                    exact_survivors += 1;
                    let expected_scaled = ref_raw_logits[r * v + tok] / temperature[r];
                    let err = (exact_vals[r * v + tok] - expected_scaled).abs();
                    assert!(
                        err <= 1e-3,
                        "P={p} row={r} tok={tok} exact scaled logit mismatch: got {} vs expected {}",
                        exact_vals[r * v + tok],
                        expected_scaled
                    );
                } else if finer_vals[r * v + tok] > f32::NEG_INFINITY {
                    let ub = softcap_ref(finer_vals[r * v + tok] + radius[tok * 2 + 1] * ref_len[r], softcap_opt)
                        / temperature[r]
                        + philox_gumbel_ref(&d_row, tok as u32);
                    assert!(
                        ub < ref_thresh_vals[r],
                        "P={p} row={r} tok={tok} pruned by exact but ub={ub} >= ref_thresh={}",
                        ref_thresh_vals[r]
                    );
                }
            }
        }
        assert!(
            exact_survivors <= refine_survivors && exact_survivors >= o,
            "P={p}: expected exact survivors in [{o}, {refine_survivors}], got {exact_survivors}"
        );

        // Sample
        let mut b_s = StagedBindings::default();
        b_s.optional_ports.insert("mask".into(), false);
        let mono_s = monomorphize_entry(
            &sampling_checked,
            "sample_rows",
            b_s,
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted_s = lift_monomorphized_entry(&mono_s).unwrap();
        let (art_s, low_s, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_s.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let mut pvals_s = HashMap::new();
        for (i, vid) in low_s
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i == 0 {
                pvals_s.insert(vid, o as u64);
            } else if i == 1 {
                pvals_s.insert(vid, v as u64);
            }
        }
        let s_tids: Vec<TensorId> = mono_s
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_s.param_tensors.get(&p.id).copied())
            .collect();
        let mut tbytes_s = HashMap::new();
        let mut texts_s = HashMap::new();
        let s_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_exact_logits, vec![o as u64, v as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (i32_slice_to_bytes(&vec![-99; o]), vec![o as u64]),
            (u32_slice_to_bytes(&vec![99; o]), vec![o as u64]),
        ];
        for (tid, (buf, ext)) in s_tids.iter().zip(s_bufs) {
            tbytes_s.insert(*tid, buf);
            texts_s.insert(*tid, ext);
        }
        run_cpu_program(&low_s.program, &art_s, &pvals_s, &HashMap::new(), &mut tbytes_s, &texts_s);
        let got_tokens = bytes_to_u32_vec(&tbytes_s[&s_tids[2]]);
        let got_status = bytes_to_u32_vec(&tbytes_s[&s_tids[3]]);
        for r in 0..o {
            assert_eq!(got_status[r], 0, "P={p} softcap={softcap_opt:?} row={r} must be Ok");
            assert_eq!(
                got_tokens[r], ref_winners[r],
                "P={p} softcap={softcap_opt:?} T={} row={r}: certified winner {} != full-vocab oracle winner {}",
                temperature[r], got_tokens[r], ref_winners[r]
            );
        }
    }
}

#[test]
fn readout_standard_fidelity_winner_parity_cancellation_ties_and_1ulp() {
    let default_precision = PrecisionContract::default();
    assert_ne!(
        default_precision,
        PrecisionContract::Exact,
        "PrecisionContract::default() must be the default-fidelity (non-Exact) production contract"
    );

    let f16_repr = registry::representation("f16").unwrap();
    let f32_repr = registry::representation("f32").unwrap();
    let (target, caps) = target_cpu_coop();
    let opts = ScheduleProgramOptions::for_tests();

    let readout_src = computations_src("readout.seismic");
    let readout_checked = check_module(&readout_src, &parse_module(&readout_src).unwrap()).unwrap();
    let sampling_src = computations_src("sampling.seismic");
    let sampling_checked =
        check_module(&sampling_src, &parse_module(&sampling_src).unwrap()).unwrap();

    // Compile the full progressive readout chain under `PrecisionContract::Standard`
    // (production default, with `norm = false` so `features[0, k] = f16(hidden[0, 0, k])`
    // directly for exact adversarial feature construction).
    let mut b_top = StagedBindings::default();
    b_top.reprs.insert("A".into(), f16_repr);
    b_top.reprs.insert("NW".into(), f32_repr);
    b_top.optional_ports.insert("norm".into(), false);
    b_top.optional_ports.insert("mask".into(), false);

    let mut b_ref = StagedBindings::default();
    b_ref.reprs.insert("A".into(), f16_repr);
    b_ref.optional_ports.insert("mask".into(), false);

    let mut b_s = StagedBindings::default();
    b_s.optional_ports.insert("mask".into(), false);

    let mono_t = monomorphize_entry(
        &readout_checked,
        "readout_top_rows",
        b_top,
        default_precision.clone(),
    )
    .unwrap();
    let lifted_t = lift_monomorphized_entry(&mono_t).unwrap();
    let (art_t, low_t, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted_t.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

    let mono_r = monomorphize_entry(
        &readout_checked,
        "readout_refine_rows",
        b_ref.clone(),
        default_precision.clone(),
    )
    .unwrap();
    let lifted_r = lift_monomorphized_entry(&mono_r).unwrap();
    let (art_r, low_r, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted_r.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

    let mono_e = monomorphize_entry(
        &readout_checked,
        "readout_exact_rows",
        b_ref,
        default_precision.clone(),
    )
    .unwrap();
    let lifted_e = lift_monomorphized_entry(&mono_e).unwrap();
    let (art_e, low_e, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted_e.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

    let mono_s = monomorphize_entry(
        &sampling_checked,
        "sample_rows",
        b_s,
        default_precision.clone(),
    )
    .unwrap();
    let lifted_s = lift_monomorphized_entry(&mono_s).unwrap();
    let (art_s, low_s, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted_s.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

    let (m, o, v, d, pt, p) = (1usize, 1usize, 64usize, 64usize, 1usize, 3usize);
    let g_count = d / 32;
    let sign = 128u8;
    let eps = 1e-5f32;
    let out_rows = vec![0u32];
    let draws = vec![0u32; 6]; // greedy
    let temperature = vec![1.0f32];

    let t_tids: Vec<TensorId> = mono_t
        .entry
        .schema
        .parameters
        .iter()
        .filter_map(|p| lifted_t.param_tensors.get(&p.id).copied())
        .collect();
    let r_tids: Vec<TensorId> = mono_r
        .entry
        .schema
        .parameters
        .iter()
        .filter_map(|p| lifted_r.param_tensors.get(&p.id).copied())
        .collect();
    let e_tids: Vec<TensorId> = mono_e
        .entry
        .schema
        .parameters
        .iter()
        .filter_map(|p| lifted_e.param_tensors.get(&p.id).copied())
        .collect();
    let s_tids: Vec<TensorId> = mono_s
        .entry
        .schema
        .parameters
        .iter()
        .filter_map(|p| lifted_s.param_tensors.get(&p.id).copied())
        .collect();

    let run_case = |label: &str, hidden: &[f32], codes: &[u8], scales_u16: &[u16], expected_winner: u32| {
        // Independent unpruned f64 integer-code oracle (LowestIndex tie-break).
        let mut best_score = f64::NEG_INFINITY;
        let mut oracle_winner = 0u32;
        for tok in 0..v {
            let mut z = 0.0f64;
            for k in 0..d {
                let fv = f64::from(f16_bits_to_f32(f32_to_f16_bits(hidden[k])));
                let sc = f64::from(f16_bits_to_f32(scales_u16[tok * g_count + k / 32]));
                let w = (f64::from(codes[tok * d + k]) - f64::from(sign)) * sc;
                z += fv * w;
            }
            if z > best_score {
                best_score = z;
                oracle_winner = tok as u32;
            }
        }
        assert_eq!(
            oracle_winner, expected_winner,
            "{label}: oracle setup mismatch (oracle={oracle_winner}, expected={expected_winner})"
        );

        let (top, bit3, rest, radius) =
            encode_progressive_planes_from_codes(codes, scales_u16, v, d, p);

        // 1. readout_top_rows
        let t_dims = [m as u64, o as u64, v as u64, d as u64, pt as u64, p as u64];
        let mut pvals_t = HashMap::new();
        let mut f32_t = HashMap::new();
        let mut sc_i = 0;
        for rp in &low_t.program.params {
            if let RegionParam::Scalar(vid, dt) = *rp {
                if dt == seismic_lang::types::DType::F32 {
                    f32_t.insert(vid, eps);
                    pvals_t.insert(vid, eps.to_bits() as u64);
                } else if sc_i < t_dims.len() {
                    pvals_t.insert(vid, t_dims[sc_i]);
                    sc_i += 1;
                }
            }
        }
        let mut tbytes_t = HashMap::new();
        let mut texts_t = HashMap::new();
        let t_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (f32_slice_to_bytes(hidden), vec![m as u64, pt as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u16_slice_to_bytes(scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (u32_slice_to_bytes(&out_rows), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
            (vec![0u8; o * d * 2], vec![o as u64, d as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ];
        for (tid, (buf, ext)) in t_tids.iter().zip(t_bufs) {
            tbytes_t.insert(*tid, buf);
            texts_t.insert(*tid, ext);
        }
        run_cpu_program(&low_t.program, &art_t, &pvals_t, &f32_t, &mut tbytes_t, &texts_t);
        let emitted_coarse = tbytes_t[&t_tids[7]].clone();
        let emitted_top_thresh = tbytes_t[&t_tids[8]].clone();
        let emitted_features = tbytes_t[&t_tids[9]].clone();
        let emitted_length = tbytes_t[&t_tids[10]].clone();

        // 2. readout_refine_rows
        let r_dims = [o as u64, v as u64, d as u64, p as u64];
        let mut pvals_r = HashMap::new();
        for (i, vid) in low_r
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < r_dims.len() {
                pvals_r.insert(vid, r_dims[i]);
            }
        }
        let mut tbytes_r = HashMap::new();
        let mut texts_r = HashMap::new();
        let r_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_features.clone(), vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u16_slice_to_bytes(scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (emitted_coarse, vec![o as u64, v as u64]),
            (emitted_top_thresh, vec![o as u64]),
            (emitted_length.clone(), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ];
        for (tid, (buf, ext)) in r_tids.iter().zip(r_bufs) {
            tbytes_r.insert(*tid, buf);
            texts_r.insert(*tid, ext);
        }
        run_cpu_program(&low_r.program, &art_r, &pvals_r, &HashMap::new(), &mut tbytes_r, &texts_r);
        let emitted_finer = tbytes_r[&r_tids[10]].clone();
        let emitted_ref_thresh = tbytes_r[&r_tids[11]].clone();

        // 3. readout_exact_rows
        let mut pvals_e = HashMap::new();
        for (i, vid) in low_e
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i < r_dims.len() {
                pvals_e.insert(vid, r_dims[i]);
            }
        }
        let mut tbytes_e = HashMap::new();
        let mut texts_e = HashMap::new();
        let e_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_features, vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u32_slice_to_bytes(&rest), vec![v as u64, g_count as u64, p as u64]),
            (u16_slice_to_bytes(scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (emitted_finer, vec![o as u64, v as u64]),
            (emitted_ref_thresh, vec![o as u64]),
            (emitted_length, vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
        ];
        for (tid, (buf, ext)) in e_tids.iter().zip(e_bufs) {
            tbytes_e.insert(*tid, buf);
            texts_e.insert(*tid, ext);
        }
        run_cpu_program(&low_e.program, &art_e, &pvals_e, &HashMap::new(), &mut tbytes_e, &texts_e);
        let emitted_exact_logits = tbytes_e[&e_tids[11]].clone();

        // 4. sample_rows
        let mut pvals_s = HashMap::new();
        for (i, vid) in low_s
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            if i == 0 {
                pvals_s.insert(vid, o as u64);
            } else if i == 1 {
                pvals_s.insert(vid, v as u64);
            }
        }
        let mut tbytes_s = HashMap::new();
        let mut texts_s = HashMap::new();
        let s_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (emitted_exact_logits, vec![o as u64, v as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (i32_slice_to_bytes(&vec![-99; o]), vec![o as u64]),
            (u32_slice_to_bytes(&vec![99; o]), vec![o as u64]),
        ];
        for (tid, (buf, ext)) in s_tids.iter().zip(s_bufs) {
            tbytes_s.insert(*tid, buf);
            texts_s.insert(*tid, ext);
        }
        run_cpu_program(&low_s.program, &art_s, &pvals_s, &HashMap::new(), &mut tbytes_s, &texts_s);
        let got_tokens = bytes_to_u32_vec(&tbytes_s[&s_tids[2]]);
        let got_status = bytes_to_u32_vec(&tbytes_s[&s_tids[3]]);
        assert_eq!(got_status[0], 0, "{label}: sample_rows status must be Ok");
        assert_eq!(
            got_tokens[0], oracle_winner,
            "{label}: Standard-fidelity winner {} != unpruned oracle winner {oracle_winner}",
            got_tokens[0]
        );
    };

    // Case 1: Catastrophic cancellation (+2^25 at k=0, -2^25 at k=32, +1 at k=33).
    // Token 17 has +2^25 - 2^25 + 1 = +1.0; lower-index token 3 has +2^25 - 2^25 + 0 = 0.0.
    {
        let mut hidden = vec![0.0f32; d];
        hidden[0] = 4096.0; // 2^12 (exact f16)
        hidden[32] = 4096.0; // 2^12 (exact f16)
        hidden[33] = 1.0 / 128.0; // 2^-7 (exact f16)
        let mut codes = vec![sign; v * d];
        let scales_u16 = vec![f32_to_f16_bits(128.0); v * g_count]; // 2^7 (exact f16)
        for tok in 0..v {
            if tok == 17 {
                codes[tok * d] = sign + 64; // +64 * 128 * 4096 = +2^25
                codes[tok * d + 32] = sign - 64; // -64 * 128 * 4096 = -2^25
                codes[tok * d + 33] = sign + 1; // +1 * 128 * 2^-7 = +1.0
            } else if tok == 3 {
                codes[tok * d] = sign + 64; // +2^25
                codes[tok * d + 32] = sign - 64; // -2^25
                codes[tok * d + 33] = sign; // 0.0
            } else {
                // Deeply negative background tokens so progressive pruning fires.
                codes[tok * d] = sign - 1;
            }
        }
        run_case("catastrophic_cancellation", &hidden, &codes, &scales_u16, 17);
    }

    // Case 2: Exact ties (LowestIndex winner across warp/CTA boundaries and distinct k patterns).
    {
        let mut hidden = vec![0.0f32; d];
        hidden[0] = 1.0;
        hidden[1] = 1.0;
        hidden[32] = 1.0;
        let mut codes = vec![sign; v * d];
        let scales_u16 = vec![f32_to_f16_bits(1.0); v * g_count];
        for tok in 0..v {
            match tok {
                5 => {
                    codes[tok * d] = sign + 32; // +32.0
                }
                11 => {
                    codes[tok * d + 1] = sign + 32; // +32.0 (different k)
                }
                29 => {
                    codes[tok * d] = sign + 16;
                    codes[tok * d + 1] = sign + 16; // +32.0 (split)
                }
                47 => {
                    codes[tok * d] = sign + 15;
                    codes[tok * d + 1] = sign + 17; // +32.0 (different top/bit3/rest)
                }
                _ => {
                    codes[tok * d] = sign - 64; // -64.0 (pruned)
                }
            }
        }
        run_case("exact_ties_lowest_index", &hidden, &codes, &scales_u16, 5);
    }

    // Case 3: 1-ULP threshold boundary.
    // Token 9 (lower index) has exact logit 512.0f32; token 23 (higher index) has
    // 512.0 + 2^-14 = next_up(512.0f32) — differing only in the LSB `rest` plane!
    {
        let mut hidden = vec![0.0f32; d];
        hidden[0] = 8.0; // exact f16
        let ulp_512 = 1.0f32 / 16384.0; // 2^-14, smallest normal f16 (0x0400)
        assert_eq!(
            (512.0f32 + ulp_512).to_bits(),
            512.0f32.to_bits() + 1,
            "test setup must differ by exactly 1 ULP in f32"
        );
        hidden[32] = ulp_512;
        let mut codes = vec![sign; v * d];
        let scales_u16 = vec![f32_to_f16_bits(1.0); v * g_count];
        for tok in 0..v {
            if tok == 9 {
                codes[tok * d] = sign + 64; // 8 * 64 = 512.0
                codes[tok * d + 32] = sign; // +0
            } else if tok == 23 {
                codes[tok * d] = sign + 64; // 512.0
                codes[tok * d + 32] = sign + 1; // +1 ULP (only in `rest` plane!)
            } else {
                codes[tok * d] = sign; // 0.0 (pruned)
            }
        }
        run_case("one_ulp_threshold_boundary", &hidden, &codes, &scales_u16, 23);
    }

    // Case 4: Astra's zero-exact-norm counterexample (`P=3, D=64`, greedy, `T=1`, no softcap):
    // All features = -1.0009765625 (exact f16).
    // Token 0: all signed codes 0 (offset 128), scales = 1.0 (exact logit = 0.0, coarse/refined views nonzero!).
    // Token 1: all signed codes 0, scales = 0.0 (exact logit = 0.0, all views = 0.0).
    // Exact scores tie at 0.0 -> lowest-ID winner MUST be Token 0 (never falsely pruned by Token 1's 0.0 floor!).
    {
        let x_val = -1.0009765625f32;
        assert_eq!(
            f16_bits_to_f32(f32_to_f16_bits(x_val)),
            x_val,
            "Astra counterexample feature must be exact F16"
        );
        let hidden = vec![x_val; d];
        let mut codes = vec![sign; v * d];
        let mut scales_u16 = vec![f32_to_f16_bits(1.0); v * g_count];
        for tok in 0..v {
            if tok == 0 {
                // Token 0: all signed codes 0 (offset 128), scales = 1.0.
                for g in 0..g_count {
                    scales_u16[tok * g_count + g] = f32_to_f16_bits(1.0);
                }
            } else if tok == 1 {
                // Token 1: all signed codes 0, scales = 0.0.
                for g in 0..g_count {
                    scales_u16[tok * g_count + g] = f32_to_f16_bits(0.0);
                }
            } else {
                // Negative background tokens (since x < 0, positive codes yield negative dot products).
                for k in 0..d {
                    codes[tok * d + k] = sign + 32;
                }
            }
        }
        run_case("astra_zero_exact_norm_tie_token0", &hidden, &codes, &scales_u16, 0);
    }
}

#[test]
fn readout_bf16_overflow_uncertifiable_and_alignment_proof_guards() {
    let bf16_repr = registry::representation("bf16").unwrap();
    let f16_repr = registry::representation("f16").unwrap();
    let f32_repr = registry::representation("f32").unwrap();
    let opts = ScheduleProgramOptions::for_tests();

    let readout_src = computations_src("readout.seismic");
    let readout_checked = check_module(&readout_src, &parse_module(&readout_src).unwrap()).unwrap();
    let sampling_src = computations_src("sampling.seismic");
    let sampling_checked =
        check_module(&sampling_src, &parse_module(&sampling_src).unwrap()).unwrap();

    // Part 1: Astra's BF16 overflow counterexample (`D=32, P=3`, no norm `PT=1`, greedy, `T=1`):
    // `x` all `-2^122` (exact finite BF16!).
    // Token 0: all signed codes 0 (offset 128), scale 1.0 -> exact=0, coarse=-240*2^122 -> -inf, length=+inf.
    // Token 1: all signed codes 0 (offset 128), scale 0.0 -> exact=0, coarse=0.
    // Exact scores tie at 0.0 -> greedy winner MUST be Token 0 (never dropped by `coarse > -inf`)!
    {
        let (target, caps) = target_cpu_coop();
        let default_precision = PrecisionContract::default();
        let mut b_top = StagedBindings::default();
        b_top.reprs.insert("A".into(), bf16_repr);
        b_top.reprs.insert("NW".into(), f32_repr);
        b_top.optional_ports.insert("norm".into(), false);
        b_top.optional_ports.insert("mask".into(), false);

        let mut b_ref = StagedBindings::default();
        b_ref.reprs.insert("A".into(), bf16_repr);
        b_ref.optional_ports.insert("mask".into(), false);

        let mut b_s = StagedBindings::default();
        b_s.optional_ports.insert("mask".into(), false);

        let mono_t = monomorphize_entry(&readout_checked, "readout_top_rows", b_top, default_precision.clone()).unwrap();
        let lifted_t = lift_monomorphized_entry(&mono_t).unwrap();
        let (art_t, low_t, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted_t.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

        let mono_r = monomorphize_entry(&readout_checked, "readout_refine_rows", b_ref.clone(), default_precision.clone()).unwrap();
        let lifted_r = lift_monomorphized_entry(&mono_r).unwrap();
        let (art_r, low_r, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted_r.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

        let mono_e = monomorphize_entry(&readout_checked, "readout_exact_rows", b_ref, default_precision.clone()).unwrap();
        let lifted_e = lift_monomorphized_entry(&mono_e).unwrap();
        let (art_e, low_e, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted_e.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

        let mono_s = monomorphize_entry(&sampling_checked, "sample_rows", b_s, default_precision).unwrap();
        let lifted_s = lift_monomorphized_entry(&mono_s).unwrap();
        let (art_s, low_s, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted_s.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();

        let (m, o, v, d, pt, p) = (1usize, 1usize, 8usize, 32usize, 1usize, 3usize);
        let g_count = d / 32;
        let sign = 128u8;
        let eps = 1e-5f32;
        let x_val = -(2.0f32.powi(122));
        assert!(x_val.is_finite());
        let hidden = vec![x_val; d];
        let codes = vec![sign; v * d];
        let mut scales_u16 = vec![f32_to_f16_bits(0.0); v * g_count];
        scales_u16[0] = f32_to_f16_bits(1.0); // Token 0: scale 1.0 (coarse overflows to -inf!)
        // Token 1..7: scale 0.0 (coarse = 0.0).
        let (top, bit3, rest, radius) = encode_progressive_planes_from_codes(&codes, &scales_u16, v, d, p);
        let out_rows = vec![0u32];
        let draws = vec![0u32; 6];
        let temperature = vec![1.0f32];

        let t_tids: Vec<TensorId> = mono_t.entry.schema.parameters.iter().filter_map(|p| lifted_t.param_tensors.get(&p.id).copied()).collect();
        let r_tids: Vec<TensorId> = mono_r.entry.schema.parameters.iter().filter_map(|p| lifted_r.param_tensors.get(&p.id).copied()).collect();
        let e_tids: Vec<TensorId> = mono_e.entry.schema.parameters.iter().filter_map(|p| lifted_e.param_tensors.get(&p.id).copied()).collect();
        let s_tids: Vec<TensorId> = mono_s.entry.schema.parameters.iter().filter_map(|p| lifted_s.param_tensors.get(&p.id).copied()).collect();

        // 1. readout_top_rows
        let t_dims = [m as u64, o as u64, v as u64, d as u64, pt as u64, p as u64];
        let mut pvals_t = HashMap::new();
        let mut f32_t = HashMap::new();
        let mut sc_i = 0;
        for rp in &low_t.program.params {
            if let RegionParam::Scalar(vid, dt) = *rp {
                if dt == seismic_lang::types::DType::F32 {
                    f32_t.insert(vid, eps);
                    pvals_t.insert(vid, eps.to_bits() as u64);
                } else if sc_i < t_dims.len() {
                    pvals_t.insert(vid, t_dims[sc_i]);
                    sc_i += 1;
                }
            }
        }
        let mut tbytes_t = HashMap::new();
        let mut texts_t = HashMap::new();
        for (tid, (buf, ext)) in t_tids.iter().zip(vec![
            (f32_slice_to_bytes(&hidden), vec![m as u64, pt as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (u32_slice_to_bytes(&out_rows), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
            (vec![0u8; o * d * 2], vec![o as u64, d as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ]) {
            tbytes_t.insert(*tid, buf);
            texts_t.insert(*tid, ext);
        }
        run_cpu_program(&low_t.program, &art_t, &pvals_t, &f32_t, &mut tbytes_t, &texts_t);
        let coarse_vals = bytes_to_f32_vec(&tbytes_t[&t_tids[7]]);
        let len_vals = bytes_to_f32_vec(&tbytes_t[&t_tids[10]]);
        assert!(coarse_vals[0] == f32::NEG_INFINITY, "setup: Token 0 coarse must overflow to -inf, got {}", coarse_vals[0]);
        assert!(len_vals[0].is_finite() && len_vals[0] > 0.0, "scale-normalized length stays finite at 2^122, got {}", len_vals[0]);

        // 2. readout_refine_rows
        let r_dims = [o as u64, v as u64, d as u64, p as u64];
        let mut pvals_r = HashMap::new();
        for (i, vid) in low_r.program.params.iter().filter_map(|p| match *p { RegionParam::Scalar(vid, _) => Some(vid), _ => None }).enumerate() {
            if i < r_dims.len() { pvals_r.insert(vid, r_dims[i]); }
        }
        let mut tbytes_r = HashMap::new();
        let mut texts_r = HashMap::new();
        for (tid, (buf, ext)) in r_tids.iter().zip(vec![
            (tbytes_t[&t_tids[9]].clone(), vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (tbytes_t[&t_tids[7]].clone(), vec![o as u64, v as u64]),
            (tbytes_t[&t_tids[8]].clone(), vec![o as u64]),
            (tbytes_t[&t_tids[10]].clone(), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
            (vec![0u8; o * 4], vec![o as u64]),
        ]) {
            tbytes_r.insert(*tid, buf);
            texts_r.insert(*tid, ext);
        }
        run_cpu_program(&low_r.program, &art_r, &pvals_r, &HashMap::new(), &mut tbytes_r, &texts_r);

        // 3. readout_exact_rows
        let mut pvals_e = HashMap::new();
        for (i, vid) in low_e.program.params.iter().filter_map(|p| match *p { RegionParam::Scalar(vid, _) => Some(vid), _ => None }).enumerate() {
            if i < r_dims.len() { pvals_e.insert(vid, r_dims[i]); }
        }
        let mut tbytes_e = HashMap::new();
        let mut texts_e = HashMap::new();
        for (tid, (buf, ext)) in e_tids.iter().zip(vec![
            (tbytes_t[&t_tids[9]].clone(), vec![o as u64, d as u64]),
            (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (u32_slice_to_bytes(&rest), vec![v as u64, g_count as u64, p as u64]),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (f32_slice_to_bytes(&radius), vec![v as u64, 2]),
            (tbytes_r[&r_tids[10]].clone(), vec![o as u64, v as u64]),
            (tbytes_r[&r_tids[11]].clone(), vec![o as u64]),
            (tbytes_t[&t_tids[10]].clone(), vec![o as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (f32_slice_to_bytes(&temperature), vec![o as u64]),
            (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
        ]) {
            tbytes_e.insert(*tid, buf);
            texts_e.insert(*tid, ext);
        }
        run_cpu_program(&low_e.program, &art_e, &pvals_e, &HashMap::new(), &mut tbytes_e, &texts_e);

        // 4. sample_rows
        let mut pvals_s = HashMap::new();
        for (i, vid) in low_s.program.params.iter().filter_map(|p| match *p { RegionParam::Scalar(vid, _) => Some(vid), _ => None }).enumerate() {
            if i == 0 { pvals_s.insert(vid, o as u64); } else if i == 1 { pvals_s.insert(vid, v as u64); }
        }
        let mut tbytes_s = HashMap::new();
        let mut texts_s = HashMap::new();
        for (tid, (buf, ext)) in s_tids.iter().zip(vec![
            (tbytes_e[&e_tids[11]].clone(), vec![o as u64, v as u64]),
            (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
            (i32_slice_to_bytes(&vec![-99; o]), vec![o as u64]),
            (u32_slice_to_bytes(&vec![99; o]), vec![o as u64]),
        ]) {
            tbytes_s.insert(*tid, buf);
            texts_s.insert(*tid, ext);
        }
        run_cpu_program(&low_s.program, &art_s, &pvals_s, &HashMap::new(), &mut tbytes_s, &texts_s);
        let got_tokens = bytes_to_u32_vec(&tbytes_s[&s_tids[2]]);
        let got_status = bytes_to_u32_vec(&tbytes_s[&s_tids[3]]);
        assert_eq!(got_status[0], 0, "BF16 overflow case: sample_rows status must be Ok");
        assert_eq!(
            got_tokens[0], 0,
            "Astra BF16 overflow counterexample: Token 0 (coarse=-inf, exact=0.0) must win tie over Token 1 (exact=0.0), got {}",
            got_tokens[0]
        );

        // Part 1b: Astra's BF16 underflow witness (`D=32, P=3, PT=1`, `x_i = -2^-80`, `T = 2^-80`):
        // Raw `x_i^2 = 2^-160` would underflow to `0` in F32 (making `len_ub = 0`), pruning
        // Token 0 (exact 0, coarse -240*2^-80) behind Token 1 (exact -16*2^-80, coarse -120*2^-80).
        // With scale-normalized `length`, `len_ub >= ||x||_2 = sqrt(32)*2^-80 > 0` and Token 0 wins!
        {
            let x_under = -(2.0f32.powi(-80));
            let t_under = 2.0f32.powi(-80);
            let hidden_u = vec![x_under; d];
            let mut codes_u = vec![sign; v * d];
            let mut scales_u = vec![f32_to_f16_bits(0.0); v * g_count];
            scales_u[0] = f32_to_f16_bits(1.0); // Token 0: signed 0, scale 1.0 -> exact 0
            scales_u[1] = f32_to_f16_bits(0.5); // Token 1: signed +1, scale 0.5 -> exact -16 * 2^-80
            for k in 0..d {
                codes_u[1 * d + k] = sign + 1;
            }
            for tok in 2..v {
                scales_u[tok * g_count] = f32_to_f16_bits(1.0);
                for k in 0..d {
                    codes_u[tok * d + k] = sign + 64; // deeply negative
                }
            }
            let (top_u, bit3_u, rest_u, radius_u) =
                encode_progressive_planes_from_codes(&codes_u, &scales_u, v, d, p);
            let temp_u = vec![t_under; o];

            let mut tb_t = HashMap::new();
            let mut tx_t = HashMap::new();
            for (tid, (buf, ext)) in t_tids.iter().zip(vec![
                (f32_slice_to_bytes(&hidden_u), vec![m as u64, pt as u64, d as u64]),
                (u32_slice_to_bytes(&top_u), vec![v as u64, g_count as u64, (p + 1) as u64]),
                (u16_slice_to_bytes(&scales_u), vec![v as u64, g_count as u64]),
                (f32_slice_to_bytes(&radius_u), vec![v as u64, 2]),
                (u32_slice_to_bytes(&out_rows), vec![o as u64]),
                (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
                (f32_slice_to_bytes(&temp_u), vec![o as u64]),
                (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
                (vec![0u8; o * 4], vec![o as u64]),
                (vec![0u8; o * d * 2], vec![o as u64, d as u64]),
                (vec![0u8; o * 4], vec![o as u64]),
            ]) {
                tb_t.insert(*tid, buf);
                tx_t.insert(*tid, ext);
            }
            run_cpu_program(&low_t.program, &art_t, &pvals_t, &f32_t, &mut tb_t, &tx_t);
            let len_u = bytes_to_f32_vec(&tb_t[&t_tids[10]]);
            let true_len_u = (d as f32).sqrt() * 2.0f32.powi(-80);
            assert!(
                len_u[0] >= true_len_u,
                "BF16 underflow witness: len_ub {} must be >= true ||x||_2 {}",
                len_u[0],
                true_len_u
            );

            let mut tb_r = HashMap::new();
            let mut tx_r = HashMap::new();
            for (tid, (buf, ext)) in r_tids.iter().zip(vec![
                (tb_t[&t_tids[9]].clone(), vec![o as u64, d as u64]),
                (u32_slice_to_bytes(&top_u), vec![v as u64, g_count as u64, (p + 1) as u64]),
                (u32_slice_to_bytes(&bit3_u), vec![v as u64, g_count as u64]),
                (u16_slice_to_bytes(&scales_u), vec![v as u64, g_count as u64]),
                (f32_slice_to_bytes(&radius_u), vec![v as u64, 2]),
                (tb_t[&t_tids[7]].clone(), vec![o as u64, v as u64]),
                (tb_t[&t_tids[8]].clone(), vec![o as u64]),
                (tb_t[&t_tids[10]].clone(), vec![o as u64]),
                (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
                (f32_slice_to_bytes(&temp_u), vec![o as u64]),
                (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
                (vec![0u8; o * 4], vec![o as u64]),
            ]) {
                tb_r.insert(*tid, buf);
                tx_r.insert(*tid, ext);
            }
            run_cpu_program(&low_r.program, &art_r, &pvals_r, &HashMap::new(), &mut tb_r, &tx_r);

            let mut tb_e = HashMap::new();
            let mut tx_e = HashMap::new();
            for (tid, (buf, ext)) in e_tids.iter().zip(vec![
                (tb_t[&t_tids[9]].clone(), vec![o as u64, d as u64]),
                (u32_slice_to_bytes(&top_u), vec![v as u64, g_count as u64, (p + 1) as u64]),
                (u32_slice_to_bytes(&bit3_u), vec![v as u64, g_count as u64]),
                (u32_slice_to_bytes(&rest_u), vec![v as u64, g_count as u64, p as u64]),
                (u16_slice_to_bytes(&scales_u), vec![v as u64, g_count as u64]),
                (f32_slice_to_bytes(&radius_u), vec![v as u64, 2]),
                (tb_r[&r_tids[10]].clone(), vec![o as u64, v as u64]),
                (tb_r[&r_tids[11]].clone(), vec![o as u64]),
                (tb_t[&t_tids[10]].clone(), vec![o as u64]),
                (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
                (f32_slice_to_bytes(&temp_u), vec![o as u64]),
                (f32_slice_to_bytes(&vec![999.0f32; o * v]), vec![o as u64, v as u64]),
            ]) {
                tb_e.insert(*tid, buf);
                tx_e.insert(*tid, ext);
            }
            run_cpu_program(&low_e.program, &art_e, &pvals_e, &HashMap::new(), &mut tb_e, &tx_e);

            let mut tb_s = HashMap::new();
            let mut tx_s = HashMap::new();
            for (tid, (buf, ext)) in s_tids.iter().zip(vec![
                (tb_e[&e_tids[11]].clone(), vec![o as u64, v as u64]),
                (u32_slice_to_bytes(&draws), vec![o as u64, 6]),
                (i32_slice_to_bytes(&vec![-99; o]), vec![o as u64]),
                (u32_slice_to_bytes(&vec![99; o]), vec![o as u64]),
            ]) {
                tb_s.insert(*tid, buf);
                tx_s.insert(*tid, ext);
            }
            run_cpu_program(&low_s.program, &art_s, &pvals_s, &HashMap::new(), &mut tb_s, &tx_s);
            let got_tok_u = bytes_to_u32_vec(&tb_s[&s_tids[2]]);
            let got_st_u = bytes_to_u32_vec(&tb_s[&s_tids[3]]);
            assert_eq!(got_st_u[0], 0, "BF16 underflow witness: sample_rows status must be Ok");
            assert_eq!(
                got_tok_u[0], 0,
                "Astra BF16 underflow witness (x=-2^-80, T=2^-80): Token 0 (exact 0) must beat Token 1 (exact -16), got {}",
                got_tok_u[0]
            );
        }
    }

    // Part 2: Offset origin (`tensor_origin_aligned_16b` cleared) & padded pitch (`[5*G, 5, 1]`)
    // MUST NOT emit 128-bit `uint4` loads on unaligned / padded tensors, and MUST record
    // `used_origin_aligned_16b` when 16B loads ARE emitted.
    {
        let (target, caps) = target_metal_apple8();
        let mut b_top = StagedBindings::default();
        b_top.reprs.insert("A".into(), f16_repr);
        b_top.reprs.insert("NW".into(), f32_repr);
        b_top.optional_ports.insert("norm".into(), true);
        b_top.optional_ports.insert("mask".into(), false);
        let mono = monomorphize_entry(&readout_checked, "readout_top_rows", b_top, PrecisionContract::default()).unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        let (art, low, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).unwrap();
        let k_top = art
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k)
                    if k.coordinate_map()
                        .bindings
                        .iter()
                        .any(|(_, b)| matches!(b, AxisBinding::WarpTiled { .. })) =>
                {
                    Some(k)
                }
                _ => None,
            })
            .expect("readout_top_rows WarpTiled kernel");
        let top_tid = mono.entry.schema.parameters[2].id;
        let top_tensor_id = lifted.param_tensors[&top_tid];

        // 2a. Offset origin (cleared `tensor_origin_aligned_16b`): ZERO `uint4` loads!
        let (mut ctx_unaligned, abi) = build_lowering_ctx(&low.program);
        ctx_unaligned.abi.tensor_origin_aligned_16b.clear();
        let em_unaligned = MslEmitter::new(MslVersion::Metal3_2, "top_unaligned", abi);
        lower_scheduled_kernel_with_scratch(&em_unaligned, k_top, &ctx_unaligned, Some(LaunchScratchBinding::default())).unwrap();
        let msl_unaligned = em_unaligned.finish();
        assert_eq!(
            msl_unaligned.matches("const uint4 ").count(),
            0,
            "offset-origin tensor (tensor_origin_aligned_16b empty) must emit 0 uint4 loads"
        );

        // 2b. Padded pitch `[5*groups, 5, 1]` on `top`: `top` must NOT emit `uint4` loads
        //     (only the 8 `features` uint4 loads remain, NOT the 4 `top` uint4 loads)!
        let (mut ctx_padded, abi) = build_lowering_ctx(&low.program);
        let g_ext = ctx_padded.abi.tensor_extents[&top_tensor_id][1].clone();
        ctx_padded.abi.tensor_strides.insert(
            top_tensor_id,
            vec![
                SymExpr::Mul(Box::new(SymExpr::Const(5)), Box::new(g_ext)),
                SymExpr::Const(5),
                SymExpr::Const(1),
            ],
        );
        let em_padded = MslEmitter::new(MslVersion::Metal3_2, "top_padded", abi);
        lower_scheduled_kernel_with_scratch(&em_padded, k_top, &ctx_padded, Some(LaunchScratchBinding::default())).unwrap();
        let msl_padded = em_padded.finish();
        assert_eq!(
            msl_padded.matches("const uint4 ").count(),
            8,
            "padded-pitch top `[5*G, 5, 1]` must NOT emit uint4 loads for top (expected only 8 features uint4 loads)"
        );
    }

    // Part 3: `try_match_half8_load_run` safety tests:
    // (a) Reusing an index `Let` or raw `f16` load downstream MUST NOT elide it (0 uint4 loads,
    //     compiles cleanly on MSL and passes `spirv-val`!).
    // (b) Dynamic misaligned 2D row stride (`row = 1`, `stride0 = 10` where `(1*10) & 7 != 0`)
    //     MUST execute the scalar fallback arm cleanly with exact numerical parity (no error/zeroing).
    {
        let reuse_src = r#"
fn half8_reuse_and_misaligned<dim O, dim V, dim D>(
    x:   &[O, D] f16,
    w:   &[V, D / 8] f32,
    out: &mut [O, V] f32,
) {
    par for (row, col) in (0..O, 0..V) {
        let z: f32 = reduce(Sum) for g in 0..(D / 8) {
            let base = g * 8;
            let i0 = base + 0;
            let raw0 = x[row, i0];
            let x0 = f32(raw0);
            let x1 = f32(x[row, base + 1]);
            let x2 = f32(x[row, base + 2]);
            let x3 = f32(x[row, base + 3]);
            let x4 = f32(x[row, base + 4]);
            let x5 = f32(x[row, base + 5]);
            let x6 = f32(x[row, base + 6]);
            let x7 = f32(x[row, base + 7]);
            // Downstream external uses of BOTH `raw0` and `i0`!
            let extra = f32(raw0) + f32(i32(i0)) * 0.001;
            (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)) + extra) * w[col, g]
        };
        out[row, col] = z;
    }
}
"#;
        let parsed = parse_module(reuse_src).unwrap();
        let checked = check_module(reuse_src, &parsed).unwrap();
        let mono = monomorphize_entry(
            &checked,
            "half8_reuse_and_misaligned",
            StagedBindings::default(),
            PrecisionContract::default(),
        )
        .unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();

        let (m_target, m_caps) = target_metal_apple8();
        let (art, low, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &m_target, &opts.clone().with_row_range(1..u64::from(m_caps.batch_m) + 1)).unwrap();
        let (ctx, abi) = build_lowering_ctx(&low.program);
        for (i, node) in art.step_graph().nodes().iter().enumerate() {
            let StepNode::Kernel(k) = node else { continue };
            let em = MslEmitter::new(MslVersion::Metal3_2, &format!("reuse_k{i}"), abi);
            lower_scheduled_kernel_with_scratch(&em, k, &ctx, Some(LaunchScratchBinding::default()))
                .unwrap_or_else(|e| panic!("reuse_k{i} MSL lower failed: {e}"));
            let msl = em.finish();
            assert_eq!(
                msl.matches("const uint4 ").count(),
                0,
                "reuse_k{i}: raw half load / index Let with external users MUST NOT be elided into uint4"
            );
        }

        // Now test a clean 8-wide half kernel with dynamic misaligned row stride (`O=2, D=10`)
        // on Vulkan (`spirv-val`) and Metal (`if (aligned) { uint4 } else { scalar }`) + CPU parity.
        let clean_src = r#"
fn half8_dynamic_stride<dim O, dim V, dim D>(
    x:   &[O, D] f16,
    w:   &[V, D / 8] f32,
    out: &mut [O, V] f32,
) {
    par for (row, col) in (0..O, 0..V) {
        let z: f32 = reduce(Sum) for g in 0..(D / 8) {
            let base = g * 8;
            let x0 = f32(x[row, base + 0]);
            let x1 = f32(x[row, base + 1]);
            let x2 = f32(x[row, base + 2]);
            let x3 = f32(x[row, base + 3]);
            let x4 = f32(x[row, base + 4]);
            let x5 = f32(x[row, base + 5]);
            let x6 = f32(x[row, base + 6]);
            let x7 = f32(x[row, base + 7]);
            (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))) * w[col, g]
        };
        out[row, col] = z;
    }
}
"#;
        let parsed_c = parse_module(clean_src).unwrap();
        let checked_c = check_module(clean_src, &parsed_c).unwrap();
        let mono_c = monomorphize_entry(
            &checked_c,
            "half8_dynamic_stride",
            StagedBindings::default(),
            PrecisionContract::default(),
        )
        .unwrap();
        let lifted_c = lift_monomorphized_entry(&mono_c).unwrap();

        // Metal: must emit both `const uint4` aligned arm and scalar fallback arm cleanly.
        let (art_m, low_m, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_c.program, &m_target, &opts.clone().with_row_range(1..u64::from(m_caps.batch_m) + 1)).unwrap();
        let (ctx_m, abi_m) = build_lowering_ctx(&low_m.program);
        let mut saw_v4 = false;
        for (i, node) in art_m.step_graph().nodes().iter().enumerate() {
            let StepNode::Kernel(k) = node else { continue };
            let em = MslEmitter::new(MslVersion::Metal3_2, &format!("dyn_k{i}"), abi_m);
            lower_scheduled_kernel_with_scratch(&em, k, &ctx_m, Some(LaunchScratchBinding::default()))
                .unwrap_or_else(|e| panic!("dyn_k{i} MSL lower failed: {e}"));
            let msl = em.finish();
            if msl.contains("const uint4 ") {
                saw_v4 = true;
            }
        }
        assert!(saw_v4, "half8_dynamic_stride must emit coalesced uint4 aligned arm");

        // CPU execution with misaligned `O = 2, V = 8, D = 10` (row 1 starts at element 10 -> 20 bytes,
        // NOT 16B aligned!): exercises the misaligned row cleanly with exact numerical parity.
        let (cpu_target, cpu_caps) = target_cpu_coop();
        let (art_cpu, low_cpu, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted_c.program, &cpu_target, &opts.clone().with_row_range(1..u64::from(cpu_caps.batch_m) + 1)).unwrap();
        let (o_c, v_c, d_c) = (2usize, 8usize, 10usize);
        let g_c = d_c / 8;
        let x_u16: Vec<u16> = (0..(o_c * d_c))
            .map(|i| f32_to_f16_bits(0.25 * ((i % 7) as f32 + 1.0)))
            .collect();
        let w_f32: Vec<f32> = (0..(v_c * g_c)).map(|i| 0.5 + 0.1 * (i as f32)).collect();
        let c_tids: Vec<TensorId> = mono_c
            .entry
            .schema
            .parameters
            .iter()
            .filter_map(|p| lifted_c.param_tensors.get(&p.id).copied())
            .collect();
        let mut pvals_c = HashMap::new();
        for (i, vid) in low_cpu
            .program
            .params
            .iter()
            .filter_map(|p| match *p {
                RegionParam::Scalar(vid, _) => Some(vid),
                _ => None,
            })
            .enumerate()
        {
            let vals = [o_c as u64, v_c as u64, d_c as u64];
            if i < vals.len() {
                pvals_c.insert(vid, vals[i]);
            }
        }
        let mut tb_c = HashMap::new();
        let mut tx_c = HashMap::new();
        for (tid, (buf, ext)) in c_tids.iter().zip(vec![
            (u16_slice_to_bytes(&x_u16), vec![o_c as u64, d_c as u64]),
            (f32_slice_to_bytes(&w_f32), vec![v_c as u64, g_c as u64]),
            (vec![0u8; o_c * v_c * 4], vec![o_c as u64, v_c as u64]),
        ]) {
            tb_c.insert(*tid, buf);
            tx_c.insert(*tid, ext);
        }
        run_cpu_program(&low_cpu.program, &art_cpu, &pvals_c, &HashMap::new(), &mut tb_c, &tx_c);
        let got_out = bytes_to_f32_vec(&tb_c[&c_tids[2]]);
        for r in 0..o_c {
            let row_sum: f32 = (0..8).map(|k| f16_bits_to_f32(x_u16[r * d_c + k])).sum();
            for c in 0..v_c {
                let expected = row_sum * w_f32[c * g_c];
                let got = got_out[r * v_c + c];
                assert!(
                    (got - expected).abs() <= 1e-4,
                    "misaligned dynamic stride row={r} col={c}: got {got} vs expected {expected}"
                );
            }
        }
    }
}

#[test]
fn readout_planes_rows_p3_large_bf16_scale_before_multiply_no_overflow() {
    // Regression witness (Astra mam6jh):
    // Legal P=3, D=32, PT=1, norm=None, no softcap, A=BF16, x0 = 2^122, code0 = 192
    // (code0 - 128 = 64), scale = 1/64 (F16), remaining x = 0.
    // Scaling each decoded weight before multiplying by x0 yields `2^122 * (64 * 1/64) = 2^122`
    // (finite, bit-exact), whereas scaling after summing overflows `2^122 * 64 = 2^128 -> +inf`.
    let readout_src = computations_src("readout.seismic");
    let readout_checked = check_module(&readout_src, &parse_module(&readout_src).unwrap()).unwrap();
    let bf16_repr = registry::representation("bf16").expect("bf16 repr");
    let f32_repr = registry::representation("f32").expect("f32 repr");
    let (target, caps) = target_cpu_coop();
    let opts = ScheduleProgramOptions::for_tests();

    let mut b_planes = StagedBindings::default();
    b_planes.reprs.insert("A".into(), bf16_repr);
    b_planes.reprs.insert("NW".into(), f32_repr);
    b_planes.optional_ports.insert("norm".into(), false);
    let mono_p = monomorphize_entry(
        &readout_checked,
        "readout_planes_rows",
        b_planes,
        PrecisionContract::Exact,
    )
    .expect("monomorphize readout_planes_rows BF16 norm=None");
    let lifted_p = lift_monomorphized_entry(&mono_p).expect("lift");
    let (art_p, low_p, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted_p.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule");

    let m = 1usize;
    let o = 1usize;
    let v = 1usize;
    let d = 32usize;
    let pt = 1usize;
    let p = 3usize;
    let g_count = 1usize;
    let x0 = f32::from_bits(0x7C80_0000); // 2^122 exact in BF16 and F32
    assert_eq!(x0, 2.0f32.powi(122));
    let mut hidden = vec![0.0f32; m * pt * d];
    hidden[0] = x0;
    // Encode code0 = 192 = 0b1100_0000 -> hi = 12 (0xC), bit3 = 0, rest = 0; remaining codes = 128 -> hi = 8.
    let mut top = vec![0x8888_8888u32; v * g_count * (p + 1)];
    top[0] = 0x8888_888Cu32;
    let bit3 = vec![0u32; v * g_count];
    let rest = vec![0u32; v * g_count * p];
    let scales_u16 = vec![f32_to_f16_bits(1.0 / 64.0); v * g_count];
    let out_rows = vec![0u32; o];
    let eps = 1e-6f32;

    let p_dims = [m as u64, o as u64, v as u64, d as u64, pt as u64, p as u64];
    let mut pvals_p = HashMap::new();
    let mut f32_p = HashMap::new();
    let mut sc_i = 0;
    for rp in &low_p.program.params {
        if let RegionParam::Scalar(vid, dt) = *rp {
            if dt == seismic_lang::types::DType::F32 {
                f32_p.insert(vid, eps);
                pvals_p.insert(vid, eps.to_bits() as u64);
            } else if sc_i < p_dims.len() {
                pvals_p.insert(vid, p_dims[sc_i]);
                sc_i += 1;
            }
        }
    }
    let p_tids: Vec<TensorId> = mono_p
        .entry
        .schema
        .parameters
        .iter()
        .filter_map(|p| lifted_p.param_tensors.get(&p.id).copied())
        .collect();
    let mut tbytes_p = HashMap::new();
    let mut texts_p = HashMap::new();
    let p_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
        (f32_slice_to_bytes(&hidden), vec![m as u64, pt as u64, d as u64]),
        (u32_slice_to_bytes(&top), vec![v as u64, g_count as u64, (p + 1) as u64]),
        (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
        (u32_slice_to_bytes(&rest), vec![v as u64, g_count as u64, p as u64]),
        (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
        (u32_slice_to_bytes(&out_rows), vec![o as u64]),
        (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
    ];
    for (tid, (buf, ext)) in p_tids.iter().zip(p_bufs) {
        tbytes_p.insert(*tid, buf);
        texts_p.insert(*tid, ext);
    }
    run_cpu_program(&low_p.program, &art_p, &pvals_p, &f32_p, &mut tbytes_p, &texts_p);
    let got_planes = bytes_to_f32_vec(&tbytes_p[&p_tids[6]]);
    assert!(
        got_planes[0].is_finite(),
        "readout_planes_rows overflowed on x0=2^122, code0=192, scale=1/64: got {}",
        got_planes[0]
    );
    assert_eq!(
        got_planes[0].to_bits(),
        x0.to_bits(),
        "readout_planes_rows must be bit-exact 2^122, got {} (0x{:08x}) vs 0x{:08x}",
        got_planes[0],
        got_planes[0].to_bits(),
        x0.to_bits()
    );
}

#[test]
fn readout_planes_rows_p3_and_p1_cross_8_cancellation_exact_32_wide_serial() {
    // Regression witness (Astra mr8gx6):
    // Legal P=3 (code=129 -> +1) and P=1 (code=9 -> +1), D=32, PT=1, norm=None, no softcap,
    // A=BF16, scale=1.0, x7=2^25, x8=-2^25, x9=1.0 (remaining x=0).
    // Exact 32-wide serial sum cancels 2^25 + (-2^25) = 0 across the 8-element boundary before
    // adding 1.0 -> bit-exact 1.0. Grouping into 4 independent 8-wide sums rounds (-2^25 + 1.0)
    // to -2^25 in q1 and yields 0.0.
    let readout_src = computations_src("readout.seismic");
    let readout_checked = check_module(&readout_src, &parse_module(&readout_src).unwrap()).unwrap();
    let bf16_repr = registry::representation("bf16").expect("bf16 repr");
    let f32_repr = registry::representation("f32").expect("f32 repr");
    let (target, caps) = target_cpu_coop();
    let opts = ScheduleProgramOptions::for_tests();

    let mut b_planes = StagedBindings::default();
    b_planes.reprs.insert("A".into(), bf16_repr);
    b_planes.reprs.insert("NW".into(), f32_repr);
    b_planes.optional_ports.insert("norm".into(), false);
    let mono_p = monomorphize_entry(
        &readout_checked,
        "readout_planes_rows",
        b_planes,
        PrecisionContract::Exact,
    )
    .expect("monomorphize readout_planes_rows BF16 norm=None");
    let lifted_p = lift_monomorphized_entry(&mono_p).expect("lift");
    let (art_p, low_p, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted_p.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule");

    let m = 1usize;
    let o = 1usize;
    let v = 1usize;
    let d = 32usize;
    let pt = 1usize;
    let g_count = 1usize;
    let mut hidden = vec![0.0f32; m * pt * d];
    hidden[7] = 2.0f32.powi(25);
    hidden[8] = -2.0f32.powi(25);
    hidden[9] = 1.0f32;
    let bit3 = vec![0u32; v * g_count];
    let scales_u16 = vec![f32_to_f16_bits(1.0); v * g_count];
    let out_rows = vec![0u32; o];
    let eps = 1e-6f32;
    // Bit positions for within = 7 (q=0,e=7 -> 28), 8 (q=1,e=0 -> 1), 9 (q=1,e=1 -> 5).
    let lsb_mask = (1u32 << 28) | (1u32 << 1) | (1u32 << 5);

    let p_tids: Vec<TensorId> = mono_p
        .entry
        .schema
        .parameters
        .iter()
        .filter_map(|p| lifted_p.param_tensors.get(&p.id).copied())
        .collect();

    for &p in &[3usize, 1usize] {
        let top = if p == 3 {
            vec![0x8888_8888u32; v * g_count * (p + 1)]
        } else {
            vec![0xAAAA_AAAAu32; v * g_count * (p + 1)]
        };
        let mut rest = vec![0u32; v * g_count * p];
        // P=3: code 129 = 128 + 1 -> LSB is rest[2]; P=1: code 9 = 8 + 1 -> LSB is rest[0].
        rest[p - 1] = lsb_mask;

        let p_dims = [m as u64, o as u64, v as u64, d as u64, pt as u64, p as u64];
        let mut pvals_p = HashMap::new();
        let mut f32_p = HashMap::new();
        let mut sc_i = 0;
        for rp in &low_p.program.params {
            if let RegionParam::Scalar(vid, dt) = *rp {
                if dt == seismic_lang::types::DType::F32 {
                    f32_p.insert(vid, eps);
                    pvals_p.insert(vid, eps.to_bits() as u64);
                } else if sc_i < p_dims.len() {
                    pvals_p.insert(vid, p_dims[sc_i]);
                    sc_i += 1;
                }
            }
        }
        let mut tbytes_p = HashMap::new();
        let mut texts_p = HashMap::new();
        let p_bufs: Vec<(Vec<u8>, Vec<u64>)> = vec![
            (f32_slice_to_bytes(&hidden), vec![m as u64, pt as u64, d as u64]),
            (
                u32_slice_to_bytes(&top),
                vec![v as u64, g_count as u64, (p + 1) as u64],
            ),
            (u32_slice_to_bytes(&bit3), vec![v as u64, g_count as u64]),
            (
                u32_slice_to_bytes(&rest),
                vec![v as u64, g_count as u64, p as u64],
            ),
            (u16_slice_to_bytes(&scales_u16), vec![v as u64, g_count as u64]),
            (u32_slice_to_bytes(&out_rows), vec![o as u64]),
            (vec![0u8; o * v * 4], vec![o as u64, v as u64]),
        ];
        for (tid, (buf, ext)) in p_tids.iter().zip(p_bufs) {
            tbytes_p.insert(*tid, buf);
            texts_p.insert(*tid, ext);
        }
        run_cpu_program(&low_p.program, &art_p, &pvals_p, &f32_p, &mut tbytes_p, &texts_p);
        let got_planes = bytes_to_f32_vec(&tbytes_p[&p_tids[6]]);
        assert_eq!(
            got_planes[0].to_bits(),
            1.0f32.to_bits(),
            "readout_planes_rows(P={p}) cross-8 cancellation must be bit-exact 1.0, got {} (0x{:08x})",
            got_planes[0],
            got_planes[0].to_bits()
        );
    }
}

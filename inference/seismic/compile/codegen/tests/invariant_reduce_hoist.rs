//! End-to-end verification for compiler inner-axis invariant reduction hoisting
//! (`seismic_loop_ir::compute::hoist_par_for`):
//!
//! 1. Compiles real `computations/feed_forward.seismic::dense_expand`,
//!    `computations/short_conv.seismic::short_conv_project`, and
//!    `computations/attention.seismic::attention_project` for Metal Apple8, CUDA sm_86,
//!    and Vulkan RDNA3 (`spirv-val --target-env vulkan1.3`):
//!    - Asserts kernel `#0` is `PartitionedReduce` with a 1D grid over logical rows
//!      (`O(M · H)` work, NEVER `O(M · H²)`).
//! 2. Exact CPU numerical parity (`<= 1e-4`) covering:
//!    - Non-identity & repeated `out_rows`,
//!    - Odd tail `H` (`H = 73`),
//!    - Optional norm absent (`has_norm = false`) vs present (`has_norm = true`) for both
//!      monomorphized `Option<&[H] NW>` and runtime `has_norm: bool`,
//!    - `PrecisionContract::Exact` (ordered sum once per row, 1D grid) vs `Standard`
//!      (`PartitionedReduce`).

use std::path::PathBuf;

use seismic_codegen::lower::{lower_scheduled_kernel_with_scratch, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::spirv::{SpirvEmitter, SpirvModule, SpirvTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry;
use seismic_lang::types::DType;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::interp::{eval_program, InterpArg, InterpTensor};
use seismic_loop_ir::compute::hoist_par_for::hoist_invariant_par_for_program;
use seismic_loop_ir::compute::interp::eval_computation;
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::compute::Computation;
use seismic_loop_ir::{RegionParam, SymExpr};
use seismic_operand::{
    BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits, StorageCapabilities,
    SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    DispatchGrid, ScheduleProgramOptions, ScheduledKernel,
    ScheduledNodeKind, StepNode,
};

// ---------------------------------------------------------------------------
// Helpers: targets, real `computations` loading, and SPIR-V validation
// ---------------------------------------------------------------------------

fn computations_src(file: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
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

fn target_vulkan_rdna3(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xD3; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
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
                reg_alloc_granularity: 4,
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

fn validate_spirv(module: &SpirvModule) {
    let mut child = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spirv-val must be installed for Vulkan SPIR-V validation");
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
        "spirv-val --target-env vulkan1.3 failed for {}:\n{}",
        module.entry_point,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn lift_computation(
    src: &str,
    entry: &str,
    bindings: StagedBindings,
    precision: PrecisionContract,
) -> Computation {
    let ast = parse_module(src).unwrap_or_else(|e| panic!("parse {entry}: {e:?}"));
    let checked = check_module(src, &ast).unwrap_or_else(|e| panic!("check {entry}: {e:?}"));
    let mono = monomorphize_entry(&checked, entry, bindings, precision)
        .unwrap_or_else(|e| panic!("monomorphize {entry}: {e:?}"));
    let lifted = lift_monomorphized_entry(&mono)
        .unwrap_or_else(|e| panic!("lift {entry}: {e:?}"));
    verify_computation(&lifted.program).unwrap_or_else(|e| panic!("verify {entry}: {e:?}"));
    lifted.program
}

fn kernels_of(art: &seismic_schedule::CompiledArtifact) -> Vec<&ScheduledKernel> {
    art.step_graph()
        .nodes()
        .iter()
        .filter_map(|s| match s {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect()
}

fn populate_ctx(prog: &seismic_loop_ir::LoopProgram) -> LoweringContext {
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
    }
    for param in &prog.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            ctx.abi.param_words.insert(vid, pw);
            pw += if matches!(dtype, DType::U64) { 2 } else { 1 };
        }
    }
    ctx
}

/// Asserts the dispatch grid is strictly 1D (one CTA per logical row, NEVER 2D `row × col`).
fn is_1d_row_grid(grid: &DispatchGrid) -> bool {
    let dims = match grid {
        DispatchGrid::Direct(d) => d,
        DispatchGrid::Indirect { max_grid, .. } => max_grid,
    };
    let x = dims[0].simplify();
    let y = dims[1].simplify();
    let z = dims[2].simplify();
    let one = SymExpr::Const(1);
    (x != one && y == one && z == one) || (y != one && x == one && z == one)
}

fn emit_and_check_all_backends(label: &str, computation: &Computation, batch_m: u32) {
    let backends: &[(&str, fn(u32) -> (DeviceSpec, TargetCapabilities))] = &[
        ("metal-apple8", target_metal_apple8),
        ("cuda-sm86", target_cuda_sm86),
        ("vulkan-rdna3", target_vulkan_rdna3),
    ];

    for &(backend_name, target_fn) in backends {
        let (target, caps) = target_fn(batch_m);
        let opts = ScheduleProgramOptions::for_tests();
        let (art, ir, _, _) = seismic_runtime::execution::compile::inspect_program(computation, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
            .unwrap_or_else(|e| panic!("[{label}/{backend_name}] schedule failed: {e:?}"));
        let ks = kernels_of(&art);
        assert!(
            !ks.is_empty(),
            "[{label}/{backend_name}] expected at least 1 kernel launch"
        );
        let k0 = ks[0];
        let k0_kinds: Vec<&str> = k0
            .graph()
            .nodes
            .iter()
            .map(|n| match &n.kind {
                ScheduledNodeKind::PartitionedReduce { .. } => "PartitionedReduce",
                ScheduledNodeKind::Contract { .. } => "Contract",
                ScheduledNodeKind::ExactOrderedParallelOut { .. } => "ExactOrderedParallelOut",
                ScheduledNodeKind::ControlOrScalar { .. } => "ControlOrScalar",
                ScheduledNodeKind::MatrixChunkedWy { .. } => "MatrixChunkedWy",
                ScheduledNodeKind::ChunkedWy { .. } => "ChunkedWy",
                ScheduledNodeKind::PreQuantizeActI8 { .. } => "PreQuantizeActI8",
            })
            .collect();
        eprintln!(
            "[{label}/{backend_name}] k0: grid={:?} block={:?} nodes={:?} (total_launches={})",
            k0.grid(),
            k0.block(),
            k0_kinds,
            ks.len()
        );

        let has_partitioned_reduce = k0
            .graph()
            .nodes
            .iter()
            .any(|n| matches!(n.kind, ScheduledNodeKind::PartitionedReduce { .. }));
        assert!(
            has_partitioned_reduce,
            "[{label}/{backend_name}] kernel #0 MUST be PartitionedReduce, got nodes={k0_kinds:?} grid={:?} block={:?}",
            k0.grid(),
            k0.block()
        );
        assert!(
            is_1d_row_grid(k0.grid()),
            "[{label}/{backend_name}] kernel #0 grid MUST be 1D over logical rows (O(M·H) work, never O(M·H²)), got {:?}",
            k0.grid()
        );

        let ctx = populate_ctx(&ir.program);
        for (idx, k) in ks.iter().enumerate() {
            let entry_name = format!("{label}_k{idx}");
            match backend_name {
                "metal-apple8" => {
                    let emitter = MslEmitter::new(
                        MslVersion::Metal3_1,
                        &entry_name,
                        ctx.direct_launch_abi(),
                    );
                    lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, None).unwrap_or_else(
                        |e| panic!("[{label}/{backend_name}] MSL lower k{idx} failed: {e:?}"),
                    );
                    let src = emitter.finish();
                    assert!(
                        !src.is_empty(),
                        "[{label}/{backend_name}] empty MSL for k{idx}"
                    );
                }
                "cuda-sm86" => {
                    let emitter =
                        PtxEmitter::new(PtxArch::Sm86, &entry_name, ctx.direct_launch_abi());
                    lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, None).unwrap_or_else(
                        |e| panic!("[{label}/{backend_name}] PTX lower k{idx} failed: {e:?}"),
                    );
                    let src = emitter.finish();
                    assert!(
                        !src.is_empty(),
                        "[{label}/{backend_name}] empty PTX for k{idx}"
                    );
                }
                "vulkan-rdna3" => {
                    let emitter = SpirvEmitter::new(
                        SpirvTarget::vulkan_1_3_coop_mat(),
                        &entry_name,
                        ctx.direct_launch_abi(),
                    );
                    lower_scheduled_kernel_with_scratch(&emitter, k, &ctx, None).unwrap_or_else(
                        |e| panic!("[{label}/{backend_name}] SPIR-V lower k{idx} failed: {e:?}"),
                    );
                    let spv = emitter.finish();
                    validate_spirv(&spv);
                }
                _ => unreachable!(),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Real `computations` verification across Metal Apple8, CUDA sm_86, Vulkan RDNA3
// ---------------------------------------------------------------------------

#[test]
fn real_computations_hoist_to_partitioned_reduce_all_backends() {
    let f16 = registry::dense(DType::F16);
    let f32_r = registry::dense(DType::F32);
    let q8 = registry::representation("q8g32s").expect("q8g32s repr");
    let std_prec = PrecisionContract::default_fidelity_margin();

    // 1a. `feed_forward.seismic::dense_expand` (norm=Some)
    {
        let src = computations_src("feed_forward.seismic");
        let mut b = StagedBindings::default();
        b.consts.insert(
            "ACT".into(),
            ConstValue::EnumVariant {
                enum_name: "GluActivation".into(),
                ordinal: 0,
            },
        );
        b.reprs.insert("A".into(), f16);
        b.reprs.insert("NW".into(), f32_r);
        b.reprs.insert("GW".into(), q8);
        b.reprs.insert("UW".into(), q8);
        b.optional_ports.insert("norm".into(), true);
        b.optional_ports.insert("gate_scale".into(), false);
        b.optional_ports.insert("up_scale".into(), false);
        b.optional_ports.insert("gate_bound".into(), false);
        b.optional_ports.insert("up_bound".into(), false);

        let prog = lift_computation(&src, "dense_expand", b, std_prec.clone());
        let hoisted = hoist_invariant_par_for_program(&prog);
        verify_computation(&hoisted).expect("hoisted dense_expand must verify");
        emit_and_check_all_backends("dense_expand", &prog, 64);
    }

    // 1b. `short_conv.seismic::short_conv_project`
    {
        let src = computations_src("short_conv.seismic");
        let mut b = StagedBindings::default();
        b.reprs.insert("A".into(), f16);
        b.reprs.insert("NW".into(), f32_r);
        b.reprs.insert("BW".into(), q8);
        b.reprs.insert("CW".into(), q8);
        b.reprs.insert("XW".into(), q8);
        b.optional_ports.insert("b_scale".into(), false);
        b.optional_ports.insert("c_scale".into(), false);
        b.optional_ports.insert("x_scale".into(), false);

        let prog = lift_computation(&src, "short_conv_project", b, std_prec.clone());
        let hoisted = hoist_invariant_par_for_program(&prog);
        verify_computation(&hoisted).expect("hoisted short_conv_project must verify");
        emit_and_check_all_backends("short_conv_project", &prog, 64);
    }

    // 1c. `attention.seismic::attention_project` (input_norm=Some)
    {
        let src = computations_src("attention.seismic");
        let mut b = StagedBindings::default();
        b.consts.insert(
            "MODE".into(),
            ConstValue::EnumVariant {
                enum_name: "ProjectMode".into(),
                ordinal: 0,
            },
        );
        b.reprs.insert("A".into(), f16);
        b.reprs.insert("NW".into(), f32_r);
        b.reprs.insert("Y".into(), f16);
        b.reprs.insert("IY".into(), f16);
        b.reprs.insert("QW".into(), q8);
        b.reprs.insert("GW".into(), q8);
        b.reprs.insert("KW".into(), q8);
        b.reprs.insert("VW".into(), q8);
        b.reprs.insert("IQW".into(), q8);
        b.reprs.insert("IKW".into(), q8);
        b.optional_ports.insert("input_norm".into(), true);
        b.optional_ports.insert("query_weight".into(), true);
        b.optional_ports.insert("query_out".into(), true);
        b.optional_ports.insert("key_weight".into(), true);
        b.optional_ports.insert("key_out".into(), true);
        b.optional_ports.insert("value_weight".into(), true);
        b.optional_ports.insert("value_out".into(), true);
        b.optional_ports.insert("gate_weight".into(), false);
        b.optional_ports.insert("gate_out".into(), false);
        b.optional_ports.insert("indexer_query_weight".into(), false);
        b.optional_ports.insert("indexer_query_out".into(), false);
        b.optional_ports.insert("indexer_key_weight".into(), false);
        b.optional_ports.insert("indexer_key_out".into(), false);
        b.optional_ports.insert("query_scale".into(), false);
        b.optional_ports.insert("gate_scale".into(), false);
        b.optional_ports.insert("key_scale".into(), false);
        b.optional_ports.insert("value_scale".into(), false);
        b.optional_ports.insert("query_bound".into(), false);
        b.optional_ports.insert("gate_bound".into(), false);
        b.optional_ports.insert("key_bound".into(), false);
        b.optional_ports.insert("value_bound".into(), false);

        let prog = lift_computation(&src, "attention_project", b, std_prec);
        let hoisted = hoist_invariant_par_for_program(&prog);
        verify_computation(&hoisted).expect("hoisted attention_project must verify");
        emit_and_check_all_backends("attention_project", &prog, 64);
    }
}

// ---------------------------------------------------------------------------
// 2. CPU numerical parity: non-identity & repeated `out_rows`, odd tail `H=73`,
//    optional norm absent vs present, and `Exact` vs `Standard`
// ---------------------------------------------------------------------------

const RMS_NORM_GATHER_SRC: &str = r#"
fn rms_norm_gather<dim M, dim O, dim H, A: Float>(
    residual: &[M, H] f32,
    norm:     Option<&[H] f32>,
    out_rows: &[O] Index<M>,
    eps:      f32,
    out:      &mut [O, H] A,
) {
    par for (row, col) in (0..O, 0..H) {
        let r = residual[out_rows[row], col];
        if let Some(n) = norm {
            let sq: f32 = reduce(Sum) for k in 0..H {
                let v = residual[out_rows[row], k];
                v * v
            };
            out[row, col] = A(r * rsqrt(sq / f32(H) + eps) * n[col]);
        } else {
            out[row, col] = A(r);
        }
    }
}

fn rms_norm_runtime_flag<dim M, dim O, dim H>(
    residual: &[M, H] f32,
    norm:     &[H] f32,
    out_rows: &[O] Index<M>,
    has_norm: bool,
    eps:      f32,
    out:      &mut [O, H] f32,
) {
    par for (row, col) in (0..O, 0..H) {
        let r = residual[out_rows[row], col];
        if has_norm {
            let sq: f32 = reduce(Sum) for k in 0..H {
                let v = residual[out_rows[row], k];
                v * v
            };
            out[row, col] = r * rsqrt(sq / f32(H) + eps) * norm[col];
        } else {
            out[row, col] = r;
        }
    }
}
"#;

fn f32_tensor(shape: &[usize], data: &[f32]) -> InterpTensor {
    InterpTensor::from_scalars(
        registry::dense(DType::F32),
        shape.to_vec(),
        data.iter()
            .map(|&v| ReferenceScalar::F32(v.to_bits()))
            .collect(),
    )
}

fn u32_tensor(shape: &[usize], data: &[u32]) -> InterpTensor {
    InterpTensor::from_scalars(
        registry::dense(DType::U32),
        shape.to_vec(),
        data.iter().map(|&v| ReferenceScalar::U32(v)).collect(),
    )
}

fn read_f32_vec(t: &InterpTensor) -> Vec<f32> {
    t.data
        .iter()
        .map(|s| match *s {
            ReferenceScalar::F32(bits) => f32::from_bits(bits),
            other => panic!("unexpected scalar {other:?}"),
        })
        .collect()
}

#[test]
fn cpu_parity_repeated_out_rows_odd_h_optional_norm_and_exact_vs_standard() {
    let m = 3usize;
    let o = 5usize;
    let h = 73usize; // Odd tail H (not divisible by 32 or 4)
    let eps = 1e-5_f32;

    // Non-identity & repeated `out_rows`: rows 0 and 2 appear twice!
    let out_rows: Vec<u32> = vec![2, 0, 2, 1, 0];

    let residual: Vec<f32> = (0..m * h)
        .map(|i| ((i as f32 * 0.37).sin() * 1.75) + ((i % 7) as f32 - 3.0) * 0.125)
        .collect();
    let norm_w: Vec<f32> = (0..h)
        .map(|c| 0.75 + 0.5 * ((c as f32 * 0.23).cos()))
        .collect();

    // Direct reference math (exact ordered sum once per row).
    let reference = |has_norm: bool| -> Vec<f32> {
        let mut expected = vec![0.0_f32; o * h];
        for row in 0..o {
            let src = out_rows[row] as usize;
            let mut sq = 0.0_f32;
            for k in 0..h {
                let v = residual[src * h + k];
                sq += v * v;
            }
            let inv = 1.0_f32 / (sq / (h as f32) + eps).sqrt();
            for col in 0..h {
                let r = residual[src * h + col];
                expected[row * h + col] = if has_norm {
                    r * inv * norm_w[col]
                } else {
                    r
                };
            }
        }
        expected
    };

    // --- Case A: Monomorphized `Option<&[H] f32>` (has_norm = true & false), Exact & Standard ---
    for &(has_norm, is_exact) in &[(true, false), (true, true), (false, false), (false, true)] {
        let mut b = StagedBindings::default();
        b.reprs.insert("A".into(), registry::dense(DType::F32));
        b.optional_ports.insert("norm".into(), has_norm);

        let precision = if is_exact {
            PrecisionContract::Exact
        } else {
            PrecisionContract::default_fidelity_margin()
        };

        let prog = lift_computation(RMS_NORM_GATHER_SRC, "rms_norm_gather", b, precision);
        let hoisted = hoist_invariant_par_for_program(&prog);
        verify_computation(&hoisted).expect("hoisted rms_norm_gather must verify");

        // Verify schedule mode:
        // - has_norm && Standard => PartitionedReduce with 1D grid over O
        // - has_norm && Exact    => ExactOrderedParallelOut with 1D grid over O (NEVER PartitionedReduce, NEVER 2D O×H!)
        // - !has_norm            => untouched 2D copy (no PartitionedReduce)
        let (target, caps) = target_cuda_sm86(o as u32);
        let (art, _, _, _) =
            seismic_runtime::execution::compile::inspect_program(&prog, &target, &ScheduleProgramOptions::for_tests().with_row_range(1..u64::from(caps.batch_m)+1))
                .expect("schedule rms_norm_gather");
        let ks = kernels_of(&art);
        assert!(!ks.is_empty());
        let k0 = ks[0];
        let has_pr = k0
            .graph()
            .nodes
            .iter()
            .any(|n| matches!(n.kind, ScheduledNodeKind::PartitionedReduce { .. }));
        if has_norm && !is_exact {
            assert!(
                has_pr,
                "Standard rms_norm_gather (odd H=73) must schedule PartitionedReduce"
            );
            assert!(
                is_1d_row_grid(k0.grid()),
                "Standard rms_norm_gather must have 1D grid over O, got {:?}",
                k0.grid()
            );
        } else if has_norm && is_exact {
            assert!(
                !has_pr,
                "Exact rms_norm_gather must NOT reassociate into PartitionedReduce"
            );
            assert!(
                is_1d_row_grid(k0.grid()),
                "Exact rms_norm_gather must STILL hoist to 1D grid over O (ordered sum once per row), got {:?}",
                k0.grid()
            );
        } else {
            assert!(!has_pr, "has_norm=false must not emit PartitionedReduce");
        }

        // `init_builder_from_logical_entry` orders params: scalars (`eps`), dims (`M, O, H`), then tensors.
        let mut args = vec![
            InterpArg::Scalar(ReferenceScalar::F32(eps.to_bits())),
            InterpArg::Scalar(ReferenceScalar::I32(m as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(o as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(h as i32)),
            InterpArg::Tensor(f32_tensor(&[m, h], &residual)),
        ];
        if has_norm {
            args.push(InterpArg::Tensor(f32_tensor(&[h], &norm_w)));
        }
        args.push(InterpArg::Tensor(u32_tensor(&[o], &out_rows)));
        args.push(InterpArg::Tensor(f32_tensor(&[o, h], &vec![0.0; o * h])));

        let out_tid = prog
            .params
            .iter()
            .rev()
            .find_map(|p| match *p {
                RegionParam::Tensor(tid) => Some(tid),
                _ => None,
            })
            .expect("out tensor param");

        let res_orig = eval_computation(&prog, &args);
        let res_hoisted = eval_computation(&hoisted, &args);
        let lowered = lower_computation_to_loop_ir(&prog).expect("lower to loop_ir");
        let res_lowered = eval_program(&lowered, &args);

        let low_idx = lowered
            .tensors
            .iter()
            .position(|t| t.id == out_tid)
            .expect("out tensor in lowered");

        let v_orig = read_f32_vec(&res_orig.tensors[&out_tid]);
        let v_hoisted = read_f32_vec(&res_hoisted.tensors[&out_tid]);
        let v_lowered = read_f32_vec(&res_lowered.tensors[low_idx]);
        let v_ref = reference(has_norm);

        for i in 0..(o * h) {
            assert!(v_lowered[i].is_finite(), "non-finite output at {i}");
            assert_eq!(
                v_orig[i].to_bits(),
                v_hoisted[i].to_bits(),
                "hoisted must be bit-exact with unhoisted (has_norm={has_norm}, exact={is_exact}, i={i})"
            );
            assert!(
                (v_lowered[i] - v_ref[i]).abs() <= 1e-4,
                "lowered loop_ir mismatch at {i} (has_norm={has_norm}, exact={is_exact}): got {}, expected {}",
                v_lowered[i],
                v_ref[i]
            );
        }
    }

    // --- Case B: Runtime `has_norm: bool` `If` wrapping reduce + store ---
    for &has_norm in &[true, false] {
        let prog = lift_computation(
            RMS_NORM_GATHER_SRC,
            "rms_norm_runtime_flag",
            StagedBindings::default(),
            PrecisionContract::default_fidelity_margin(),
        );
        let hoisted = hoist_invariant_par_for_program(&prog);
        verify_computation(&hoisted).expect("hoisted rms_norm_runtime_flag must verify");

        // Params order: scalars (`has_norm`, `eps`), dims (`M, O, H`), then tensors.
        let args = vec![
            InterpArg::Scalar(ReferenceScalar::Bool(has_norm)),
            InterpArg::Scalar(ReferenceScalar::F32(eps.to_bits())),
            InterpArg::Scalar(ReferenceScalar::I32(m as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(o as i32)),
            InterpArg::Scalar(ReferenceScalar::I32(h as i32)),
            InterpArg::Tensor(f32_tensor(&[m, h], &residual)),
            InterpArg::Tensor(f32_tensor(&[h], &norm_w)),
            InterpArg::Tensor(u32_tensor(&[o], &out_rows)),
            InterpArg::Tensor(f32_tensor(&[o, h], &vec![0.0; o * h])),
        ];

        let out_tid = prog
            .params
            .iter()
            .rev()
            .find_map(|p| match *p {
                RegionParam::Tensor(tid) => Some(tid),
                _ => None,
            })
            .expect("out tensor param");

        let res_orig = eval_computation(&prog, &args);
        let res_hoisted = eval_computation(&hoisted, &args);
        let lowered = lower_computation_to_loop_ir(&prog).expect("lower runtime_flag");
        let res_lowered = eval_program(&lowered, &args);

        let low_idx = lowered
            .tensors
            .iter()
            .position(|t| t.id == out_tid)
            .expect("out tensor in lowered");

        let v_orig = read_f32_vec(&res_orig.tensors[&out_tid]);
        let v_hoisted = read_f32_vec(&res_hoisted.tensors[&out_tid]);
        let v_lowered = read_f32_vec(&res_lowered.tensors[low_idx]);
        let v_ref = reference(has_norm);

        for i in 0..(o * h) {
            assert_eq!(
                v_orig[i].to_bits(),
                v_hoisted[i].to_bits(),
                "runtime_flag hoisted must be bit-exact with unhoisted (has_norm={has_norm}, i={i})"
            );
            assert!(
                (v_lowered[i] - v_ref[i]).abs() <= 1e-4,
                "runtime_flag lowered mismatch at {i} (has_norm={has_norm}): got {}, expected {}",
                v_lowered[i],
                v_ref[i]
            );
        }
    }
}

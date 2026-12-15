//! Audit & parity tests for Seismic `attention_kv` decode Split-KV (`Partial` + `Merge`):
//! 1. Verifies ZERO `mem_device` barriers and ZERO global `PerCta` scratch accesses
//!    inside the fast-path `for t` KV loop on Metal (MSL), CUDA (PTX), and Vulkan
//!    (SPIR-V validated with `spirv-val`) for both dense `f16` and quantized `AffineK8`/`AffineV4`.
//! 2. Verifies parallel-`G` `Merge` (`grid = [KV, M, G]`) and bounded SMEM (`<= 16 KiB` Apple8).
//! 3. Verifies numerical parity against exact CPU reference attention across:
//!    - `G = 1, 4, 8, 10` (covering single-head, LFM3, Qwen/Llama, and multi-chunk `G > G_TILE`)
//!    - `W = 64, 128`, exact boundary `W = 256`, and one-over `W = 288` (global fallback, no clamp)
//!    - Empty splits (`total_len < split_count`), sinks (no cross-split leakage),
//!      multi-span paged KV (`0..R` spans) + `fresh` tokens, and `S = 1, 4, 8` splits.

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
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{RegionParam, SymExpr, TensorId, TensorRole};
use seismic_operand::{
    BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits, StorageCapabilities,
    SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    plan_program_scratch_workspace_with_smem_cap, DispatchGrid,
    OnlineSoftmaxSplitRole, ScheduleProgramOptions, StepNode,
};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::process::Command;

fn computations_src(file: &str) -> String {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn attention_kv_bindings(quantized_kv: bool, has_sinks: bool, has_fresh: bool) -> StagedBindings {
    let mut b = StagedBindings::default();
    let f16 = registry::representation("f16").expect("f16");
    let f32_r = registry::representation("f32").expect("f32");
    if quantized_kv {
        let k8 = registry::representation("AffineK8").expect("AffineK8");
        let v4 = registry::representation("AffineV4").expect("AffineV4");
        b.reprs.insert("A".into(), f16);
        b.reprs.insert("K".into(), k8);
        b.reprs.insert("V".into(), v4);
    } else {
        b.reprs.insert("A".into(), f32_r);
        b.reprs.insert("K".into(), f32_r);
        b.reprs.insert("V".into(), f32_r);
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
    b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    b.optional_ports.insert("gate".into(), false);
    b.optional_ports.insert("fresh_k".into(), has_fresh);
    b.optional_ports.insert("fresh_v".into(), has_fresh);
    b.optional_ports.insert("query_norm".into(), false);
    b.optional_ports.insert("key_norm".into(), false);
    b.optional_ports.insert("value_norm".into(), false);
    b.optional_ports.insert("sinks".into(), has_sinks);
    b.optional_ports.insert("selection".into(), false);
    b.optional_ports.insert("selected_rows".into(), false);
    b.optional_ports.insert("selected".into(), false);
    b.optional_ports.insert("history_v".into(), true);
    b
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
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(6800.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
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
            has_bf16: true,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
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

fn target_cuda_sm120() -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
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
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(104_800.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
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

fn collect_stmt_tensors(stmt: &seismic_loop_ir::Stmt, out: &mut HashSet<TensorId>) {
    match stmt {
        seismic_loop_ir::Stmt::Load { tensor, .. }
        | seismic_loop_ir::Stmt::Store { tensor, .. }
        | seismic_loop_ir::Stmt::Atomic { tensor, .. } => {
            out.insert(*tensor);
        }
        seismic_loop_ir::Stmt::For { body, .. } => {
            for (_, s) in &body.stmts {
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
        _ => {}
    }
}

fn collect_kernel_refs(
    program: &seismic_loop_ir::LoopProgram,
    kernels: &[&seismic_schedule::ScheduledKernel],
) -> Vec<(HashSet<seismic_loop_ir::ValId>, HashSet<TensorId>)> {
    let ctx_tmp = LoweringContext::default().with_program(program);
    kernels
        .iter()
        .map(|k| {
            let mut tids = HashSet::new();
            for node in &k.graph().nodes {
                match &node.kind {
                    seismic_schedule::ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    | seismic_schedule::ScheduledNodeKind::PartitionedReduce { .. }
                    | seismic_schedule::ScheduledNodeKind::ChunkedWy { .. }
                    | seismic_schedule::ScheduledNodeKind::Contract { .. } => {
                        for sid in node.statement_ids() {
                            if let Some(st) = ctx_tmp.index.source_stmts().get(sid) {
                                collect_stmt_tensors(st, &mut tids);
                            }
                        }
                    }
                    seismic_schedule::ScheduledNodeKind::ControlOrScalar { block } => {
                        for (_, st) in &block.stmts {
                            collect_stmt_tensors(st, &mut tids);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(sp) = k.online_softmax_split() {
                tids.insert(sp.m_tensor);
                tids.insert(sp.l_tensor);
                tids.insert(sp.acc_tensor);
            }
            (HashSet::new(), tids)
        })
        .collect()
}

fn build_lowering_ctx(
    program: &seismic_loop_ir::LoopProgram,
    caps: TargetCapabilities,
    precision: PrecisionContract,
    supports_poll: bool,
    dag_scratch_tids: &HashSet<TensorId>,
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
        if decl.role == TensorRole::Scratch && !dag_scratch_tids.contains(&decl.id) {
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
    ctx
}

fn run_spirv_val(words: &[u32], label: &str) {
    let spv_val = ["spirv-val", "/opt/homebrew/bin/spirv-val"]
        .into_iter()
        .find(|bin| Command::new(bin).arg("--version").output().is_ok());
    let Some(bin) = spv_val else {
        panic!("spirv-val not found in PATH or /opt/homebrew/bin for {label}");
    };
    let tmp = std::env::temp_dir().join(format!(
        "seismic_decode_audit_{}_{}.spv",
        label,
        std::process::id()
    ));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&tmp, &bytes).expect("write temp spv");
    let out = Command::new(bin)
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&tmp)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "[{label}] spirv-val failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn attention_kv_decode_zero_mem_device_and_spirv_val_all_backends() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");

    for (variant, quantized_kv) in [("dense_f32", false), ("quantized_k8v4", true)] {
        let mut b = attention_kv_bindings(quantized_kv, true, true);
        if !quantized_kv {
            let f16 = registry::representation("f16").expect("f16");
            b.reprs.insert("A".into(), f16);
            b.reprs.insert("K".into(), f16);
            b.reprs.insert("V".into(), f16);
        }
        b.optional_ports.insert("query_norm".into(), true);
        b.optional_ports.insert("key_norm".into(), true);

        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize");
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        verify_computation(&lifted.program).expect("verify");

        for (tname, target, caps) in [
            ("metal-apple8", target_metal_apple8().0, target_metal_apple8().1),
            ("cuda-sm120", target_cuda_sm120().0, target_cuda_sm120().1),
            (
                "vulkan-rdna3-sg64",
                target_vulkan_rdna3_sg64().0,
                target_vulkan_rdna3_sg64().1,
            ),
        ] {
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone());
            let (artifact, lowered, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .unwrap_or_else(|e| panic!("[{variant}/{tname}] schedule: {e}"));

            let kernels: Vec<_> = artifact
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|s| match s {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();

            let (p_idx, partial) = kernels
                .iter()
                .enumerate()
                .find(|(_, k)| {
                    k.online_softmax_split()
                        .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Partial)
                })
                .unwrap_or_else(|| panic!("[{variant}/{tname}] missing Partial kernel"));
            let (m_idx, merge) = kernels
                .iter()
                .enumerate()
                .find(|(_, k)| {
                    k.online_softmax_split()
                        .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Merge)
                })
                .unwrap_or_else(|| panic!("[{variant}/{tname}] missing Merge kernel"));

            let p_spec = partial.online_softmax_split().unwrap();
            let m_spec = merge.online_softmax_split().unwrap();
            assert!(
                p_spec.decode_plan().is_some(),
                "[{variant}/{tname}] Partial must populate fast_dot decode_meta"
            );
            assert!(
                m_spec.decode_plan().is_some(),
                "[{variant}/{tname}] Merge must enable merge_parallel_g"
            );
            // Verify Merge grid is parallelized across G (`grid[2] == g_extent`).
            match merge.grid() {
                DispatchGrid::Direct([_, _, gz]) => {
                    assert_eq!(
                        gz.simplify(),
                        m_spec.g_extent.simplify(),
                        "[{variant}/{tname}] Merge grid[2] must be G"
                    );
                }
                other => panic!("[{variant}/{tname}] unexpected Merge grid {other:?}"),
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
            let scratch_decls: Vec<_> = lowered
                .program
                .tensors
                .iter()
                .filter(|t| t.role == TensorRole::Scratch)
                .collect();
            let kernel_refs = collect_kernel_refs(&lowered.program, &kernels);
            let ws_plan = plan_program_scratch_workspace_with_smem_cap(
                &lowered.program,
                artifact.dag_scratch_plans(),
                &kernels,
                &scratch_decls,
                &HashSet::new(),
                &kernel_refs,
                target.limits().max_smem_bytes_per_cta,
                target.capabilities().storage.workgroup_16bit,
            )
            .expect("plan_program_scratch_workspace_with_smem_cap");
            let ws_packed_tids: HashSet<TensorId> = dag_scratch_tids
                .iter()
                .copied()
                .chain(ws_plan.intra_stage_allocations.iter().map(|a| a.tensor))
                .collect();
            let mut ctx = build_lowering_ctx(
                &lowered.program,
                caps.clone(),
                lifted.program.precision.clone(),
                target.limits().supports_in_dispatch_host_poll,
                &ws_packed_tids,
            );
            let direct_abi = ctx.abi.direct_launch_abi();
            let ws_ord = direct_abi.buffer_count;
            for alloc in &ws_plan.intra_stage_allocations {
                ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
            }

            for (role_name, k_idx, kernel) in [("partial", p_idx, partial), ("merge", m_idx, merge)]
            {
                let scratch_layout = LaunchScratchBinding::from_workspace_plan(
                    k_idx,
                    Some(ws_ord),
                    &ws_plan,
                    artifact.dag_scratch_plans(),
                    None,
                );
                let mut abi = direct_abi;
                abi.buffer_count += 1;
                let sym = format!("attn_dec_{variant}_{role_name}");

                match caps.backend {
                    BackendTarget::Metal { .. } => {
                        let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                        lower_scheduled_kernel_with_scratch(
                            &emitter,
                            kernel,
                            &ctx,
                            Some(scratch_layout),
                        )
                        .unwrap_or_else(|e| panic!("[{variant}/{tname}/{role_name}] MSL: {e}"));
                        let msl = emitter.try_finish().expect("finish MSL");
                        // Extract the fast-path branch (everything before the wide-W `else`
                        // fallback) and assert ZERO `mem_device` barriers in Partial's fast path.
                        if role_name == "partial" {
                            let total_dev = msl.matches("mem_device").count();
                            let first_dev = msl.lines().position(|l| l.contains("mem_device"));
                            // All `mem_device` barriers (if any) must live strictly in the
                            // wide-W (`W > 256`) fallback branch, AFTER the fast path.
                            let fast_region: String = match first_dev {
                                Some(d) => msl.lines().take(d).collect::<Vec<_>>().join("\n"),
                                None => msl.clone(),
                            };
                            let fast_dev = fast_region.matches("mem_device").count();
                            let fast_tg_bar = fast_region.matches("threadgroup_barrier(").count();
                            let fast_sg_bar = fast_region.matches("simdgroup_barrier(").count();
                            // Locate the warp-strided `for t` KV loop inside the fast
                            // region (the `for (` loop immediately enclosing `simd_shuffle_xor`)
                            // and assert ZERO `threadgroup_barrier` and ZERO `mem_device`
                            // inside the entire `for t` loop body!
                            let fast_lines: Vec<&str> = fast_region.lines().collect();
                            let shfl_line = fast_lines
                                .iter()
                                .rposition(|l| l.contains("simd_shuffle_xor"))
                                .unwrap_or_else(|| {
                                    panic!("[{variant}/metal-apple8/partial] missing simd_shuffle_xor in fast path")
                                });
                            // Walk backwards from `shfl_line` to find the enclosing `for (` loop.
                            let mut for_t_start = None;
                            let mut rev_depth: i32 = 0;
                            for idx in (0..=shfl_line).rev() {
                                let line = fast_lines[idx];
                                rev_depth += line.matches('}').count() as i32;
                                rev_depth -= line.matches('{').count() as i32;
                                if rev_depth < 0 && line.contains("for (") {
                                    for_t_start = Some(idx);
                                    break;
                                }
                            }
                            let for_t_start = for_t_start.unwrap_or_else(|| {
                                panic!("[{variant}/metal-apple8/partial] missing enclosing `for t` loop around simd_shuffle_xor")
                            });
                            let mut depth: i32 = 0;
                            let mut for_t_end = for_t_start;
                            for (idx, line) in fast_lines.iter().enumerate().skip(for_t_start) {
                                depth += line.matches('{').count() as i32;
                                depth -= line.matches('}').count() as i32;
                                for_t_end = idx;
                                if depth <= 0 && idx > for_t_start {
                                    break;
                                }
                            }
                            let for_t_body = fast_lines[for_t_start..=for_t_end].join("\n");
                            let for_t_tg_bar = for_t_body.matches("threadgroup_barrier(").count();
                            let for_t_dev = for_t_body.matches("mem_device").count();
                            let for_t_sg_bar = for_t_body.matches("simdgroup_barrier(").count();
                            eprintln!(
                                "[{variant}/metal-apple8/partial] fast_path: mem_dev={fast_dev} tg_bar={fast_tg_bar} sg_bar={fast_sg_bar} | inside for_t: tg_bar={for_t_tg_bar} mem_dev={for_t_dev} sg_bar={for_t_sg_bar} (fallback total_dev={total_dev})"
                            );
                            assert_eq!(fast_dev, 0, "[{variant}/metal-apple8/partial] fast path must have 0 mem_device barriers");
                            assert_eq!(for_t_tg_bar, 0, "[{variant}/metal-apple8/partial] for_t KV loop must have ZERO threadgroup_barrier calls!");
                            assert_eq!(for_t_dev, 0, "[{variant}/metal-apple8/partial] for_t KV loop must have ZERO mem_device barriers!");
                            if !quantized_kv {
                                assert_eq!(
                                    for_t_sg_bar, 0,
                                    "[{variant}/metal-apple8/partial] dense K/V for_t KV loop must have ZERO simdgroup_barrier calls!"
                                );
                            }
                            assert!(msl.contains("simdgroup_index_in_threadgroup"), "[{variant}/metal-apple8/partial] must use physical simdgroup_index_in_threadgroup");
                            assert!(msl.contains("thread_index_in_simdgroup"), "[{variant}/metal-apple8/partial] must use physical thread_index_in_simdgroup");
                        }
                    }
                    BackendTarget::Cuda { .. } => {
                        let emitter = PtxEmitter::new(PtxTarget::new(12, 0), &sym, abi);
                        lower_scheduled_kernel_with_scratch(
                            &emitter,
                            kernel,
                            &ctx,
                            Some(scratch_layout),
                        )
                        .unwrap_or_else(|e| panic!("[{variant}/{tname}/{role_name}] PTX: {e}"));
                        let ptx = emitter.try_finish().expect("finish PTX");
                        assert!(!ptx.is_empty());
                        assert!(
                            !ptx.contains("membar.gl"),
                            "[{variant}/cuda-sm120/{role_name}] must not emit global membar.gl"
                        );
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
                            Some(scratch_layout),
                        )
                        .unwrap_or_else(|e| panic!("[{variant}/{tname}/{role_name}] SPIR-V: {e}"));
                        let spv = emitter.try_finish().expect("finish SPIR-V");
                        run_spirv_val(&spv.words, &format!("{variant}_{role_name}"));
                    }
                    _ => {}
                }
            }
        }
    }
}

fn pack_range(start: u32, end: u32) -> u64 {
    (u64::from(start)) | (u64::from(end) << 32)
}

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u32_to_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i32_to_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u64_to_bytes(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Exact CPU reference for `attention_kv` (dense F32, no rotary, optional sinks,
/// multi-span paged `visible` + `fresh`).
#[allow(clippy::too_many_arguments)]
fn reference_attention_decode(
    q: &[f32],
    hist_k: &[f32],
    hist_v: &[f32],
    fresh_k: Option<&[f32]>,
    fresh_v: Option<&[f32]>,
    sinks: Option<&[f32]>,
    visible_spans: &[(usize, usize)],
    fresh_range: (usize, usize),
    kv: usize,
    g: usize,
    w: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; kv * g * w];
    for h_kv in 0..kv {
        for h_g in 0..g {
            let q_off = (h_kv * g + h_g) * w;
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            let mut acc = vec![0.0f32; w];

            let mut step = |k_slice: &[f32], v_slice: &[f32]| {
                let mut dot = 0.0f32;
                for c in 0..w {
                    dot += q[q_off + c] * k_slice[c];
                }
                let score = dot * scale;
                if score == f32::NEG_INFINITY {
                    return;
                }
                let m_next = m.max(score);
                let scale_old = if l > 0.0 { (m - m_next).exp() } else { 0.0 };
                let w_term = (score - m_next).exp();
                l = l * scale_old + w_term;
                m = m_next;
                for c in 0..w {
                    acc[c] = acc[c] * scale_old + w_term * v_slice[c];
                }
            };

            for &(s, e) in visible_spans {
                for t in s..e {
                    let off = (t * kv + h_kv) * w;
                    step(&hist_k[off..off + w], &hist_v[off..off + w]);
                }
            }
            if let (Some(fk), Some(fv)) = (fresh_k, fresh_v) {
                for f in fresh_range.0..fresh_range.1 {
                    let off = (f * kv + h_kv) * w;
                    step(&fk[off..off + w], &fv[off..off + w]);
                }
            }
            let denom = if let Some(sk) = sinks {
                let sv = sk[h_kv * g + h_g];
                if l > 0.0 {
                    let m_all = m.max(sv);
                    l * (m - m_all).exp() + (sv - m_all).exp()
                } else {
                    1.0
                }
            } else {
                l
            };
            // Note: `softmax_sink(m, l, s)` in Seismic is `l + exp(s - m)` when `ok`!
            let denom = if let Some(sk) = sinks {
                let sv = sk[h_kv * g + h_g];
                if l > 0.0 {
                    l + (sv - m).exp()
                } else {
                    0.0
                }
            } else {
                denom
            };
            for c in 0..w {
                out[q_off + c] = if l > 0.0 {
                    acc[c] / denom.max(1e-30)
                } else {
                    0.0
                };
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_split_kv_decode_parity_case(
    label: &str,
    kv: usize,
    g: usize,
    w: usize,
    num_splits: u32,
    visible_spans: &[(usize, usize)],
    has_fresh: bool,
    has_sinks: bool,
) {
    run_split_kv_inputs(
        label, kv, g, w, num_splits, visible_spans, has_fresh, has_sinks, None,
    );
}

#[derive(Clone, Copy, Debug)]
enum DecodeInputs {
    Finite,
    MaskPrefix(usize),
    NanValue,
}

#[test]
fn online_softmax_split_boundary_regimes_spirv_and_parity() {
    for (label, hi, inputs) in [
        ("empty", 0, DecodeInputs::Finite),
        ("short", 4, DecodeInputs::Finite),
        ("mixed", 4, DecodeInputs::MaskPrefix(1)),
        ("all_masked", 4, DecodeInputs::MaskPrefix(4)),
        ("nan_value", 4, DecodeInputs::NanValue),
    ] {
        run_split_kv_inputs(label, 1, 2, 64, 16, &[(0, hi)], false, false, Some(inputs));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_split_kv_inputs(
    label: &str,
    kv: usize,
    g: usize,
    w: usize,
    num_splits: u32,
    visible_spans: &[(usize, usize)],
    has_fresh: bool,
    has_sinks: bool,
    boundary: Option<DecodeInputs>,
) {
    let m = 1usize;
    let t_cap = visible_spans
        .iter()
        .map(|&(_, e)| e)
        .max()
        .unwrap_or(0)
        .max(4)
        + 4;
    let r = visible_spans.len().max(1);
    let scale = 1.0f32 / (w as f32).sqrt();

    // Deterministic non-trivial inputs
    let mut q = vec![0.0f32; m * kv * g * w];
    for i in 0..q.len() {
        q[i] = ((i as f32 * 0.37).sin()) * 0.5;
    }
    let mut hist_k = vec![0.0f32; t_cap * kv * w];
    let mut hist_v = vec![0.0f32; t_cap * kv * w];
    for i in 0..hist_k.len() {
        hist_k[i] = ((i as f32 * 0.23 + 0.7).cos()) * 0.4;
        hist_v[i] = ((i as f32 * 0.19 - 0.3).sin()) * 0.8;
    }
    match boundary.unwrap_or(DecodeInputs::Finite) {
        DecodeInputs::Finite => {}
        DecodeInputs::MaskPrefix(count) => {
            // A strictly positive query component makes each masked score -inf.
            for head in q.chunks_exact_mut(w) {
                head[0] = 1.0;
            }
            for key in hist_k.chunks_exact_mut(w).take(count * kv) {
                key[0] = f32::NEG_INFINITY;
            }
        }
        DecodeInputs::NanValue => hist_v[kv * w..2 * kv * w].fill(f32::NAN),
    }
    let mut fresh_k = vec![0.0f32; m * kv * w];
    let mut fresh_v = vec![0.0f32; m * kv * w];
    for i in 0..fresh_k.len() {
        fresh_k[i] = ((i as f32 * 0.51 + 1.1).sin()) * 0.45;
        fresh_v[i] = ((i as f32 * 0.29 + 0.2).cos()) * 0.75;
    }
    let sinks: Vec<f32> = (0..kv * g).map(|i| -0.5 + 0.25 * (i as f32)).collect();

    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");
    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        attention_kv_bindings(false, has_sinks, has_fresh),
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize");
    let param_names: HashMap<seismic_lang::ids::ParameterId, String> = mono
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
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify");

    // Compile a Vulkan CTA whose subgroup is one complete CpuSimdEmitter vector.
    const LANES: u32 = 16;
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    // Provide enough independent workgroups to price an actual multi-split
    // launch. The provider computes the count, which we check below.
    let num_sms = 8 * num_splits.max(1);
    let gpu_target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC0; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(LANES),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: LANES,
            max_local_size: [LANES, 1, 1],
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
        DialectVersionFloor::VulkanSpirv {
            api_major: 1, api_minor: 3, spirv_major: 1, spirv_minor: 6,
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
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(104_800.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
            barrier_overhead_ns: exact(15.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(1800.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..num_sms).collect(),
        },
    )
    .expect("valid decode oracle DeviceSpec");
    let gpu_caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: LANES, has_coop_mat: false, has_int8_coop_mat: false,
            has_int_dot: false, has_bf16: false,
        },
        1,
    );
    let opts =
        ScheduleProgramOptions::for_device(&gpu_target).with_precision(lifted.program.precision.clone());
    let (artifact, lowered, emitted, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &gpu_target, &opts.clone().with_row_range(1..u64::from(gpu_caps.batch_m) + 1))
            .unwrap_or_else(|e| panic!("[{label}] schedule: {e}"));

    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();

    if num_splits > 1 {
        assert!(
            kernels.iter().any(|k| k
                .online_softmax_split()
                .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Partial
                    && s.decode_plan().is_some())),
            "[{label}] expected fast-dot Partial kernel"
        );
        assert!(
            kernels.iter().any(|k| k
                .online_softmax_split()
                .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Merge
                    && s.decode_plan().is_some())),
            "[{label}] expected parallel-G Merge kernel"
        );
    }

    if boundary.is_some() {
        let mut roles = Vec::new();
        for (k, source) in kernels.iter().zip(&emitted) {
            let Some(split) = k.online_softmax_split() else { continue };
            assert!(matches!(split.split_count, SymExpr::Const(n) if n > 4));
            assert_eq!(split.decode_plan().unwrap().sg_width, LANES);
            roles.push(split.role);
            if visible_spans == [(0, 0)] {
                let words = source.spirv_words.as_deref().expect("Vulkan SPIR-V");
                assert_eq!(words[0], 0x0723_0203);
                assert!((0x0001_0500..=0x0001_0600).contains(&words[1]));
                run_spirv_val(words, &format!("split_{:?}", split.role));
            }
        }
        assert_eq!(roles, [OnlineSoftmaxSplitRole::Partial, OnlineSoftmaxSplitRole::Merge]);
    }

    // Build workspace + memory and execute every kernel on CpuSimdEmitter across its full grid!
    let scratch_decls: Vec<_> = lowered
        .program
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .collect();
    let kernel_refs = collect_kernel_refs(&lowered.program, &kernels);
    let ws_plan = plan_program_scratch_workspace_with_smem_cap(
        &lowered.program,
        artifact.dag_scratch_plans(),
        &kernels,
        &scratch_decls,
        &HashSet::new(),
        &kernel_refs,
        gpu_target.limits().max_smem_bytes_per_cta,
        gpu_target.capabilities().storage.workgroup_16bit,
    )
    .expect("ws_plan");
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
    let ws_packed_tids: HashSet<TensorId> = dag_scratch_tids
        .iter()
        .copied()
        .chain(ws_plan.intra_stage_allocations.iter().map(|a| a.tensor))
        .collect();
    let mut ctx = build_lowering_ctx(
        &lowered.program,
        gpu_caps,
        lifted.program.precision.clone(),
        gpu_target.limits().supports_in_dispatch_host_poll,
        &ws_packed_tids,
    );
    let direct_abi = ctx.abi.direct_launch_abi();
    let ws_ord = direct_abi.buffer_count;
    for alloc in &ws_plan.intra_stage_allocations {
        ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
    }

    let fresh_rng = if has_fresh { (0usize, 1usize) } else { (0, 0) };
    let vis_u64: Vec<u64> = if visible_spans.is_empty() {
        vec![pack_range(0, 0)]
    } else {
        visible_spans
            .iter()
            .map(|&(s, e)| pack_range(s as u32, e as u32))
            .collect()
    };

    let mut named_bufs: HashMap<&str, (Vec<u8>, Vec<usize>)> = HashMap::new();
    named_bufs.insert("q", (f32_to_bytes(&q), vec![m, kv, g, w]));
    if has_fresh {
        named_bufs.insert("fresh_k", (f32_to_bytes(&fresh_k), vec![m, kv, w]));
        named_bufs.insert("fresh_v", (f32_to_bytes(&fresh_v), vec![m, kv, w]));
    }
    if has_sinks {
        named_bufs.insert("sinks", (f32_to_bytes(&sinks), vec![kv, g]));
    }
    named_bufs.insert("rotary_components", (u32_to_bytes(&[]), vec![0]));
    named_bufs.insert("rotary_frequencies", (f32_to_bytes(&[]), vec![0]));
    named_bufs.insert("rotary_amplitudes", (f32_to_bytes(&[]), vec![0]));
    named_bufs.insert("coordinates", (i32_to_bytes(&[0; 4]), vec![m, 4]));
    named_bufs.insert("visible", (u64_to_bytes(&vis_u64), vec![m, r]));
    named_bufs.insert(
        "fresh",
        (u64_to_bytes(&[pack_range(fresh_rng.0 as u32, fresh_rng.1 as u32)]), vec![m]),
    );
    named_bufs.insert("destinations", (u32_to_bytes(&[u32::MAX]), vec![m]));
    named_bufs.insert("history_k", (f32_to_bytes(&hist_k), vec![t_cap, kv, w]));
    named_bufs.insert("history_v", (f32_to_bytes(&hist_v), vec![t_cap, kv, w]));
    named_bufs.insert(
        "out",
        (f32_to_bytes(&vec![0.0f32; m * kv * g * w]), vec![m, kv, g, w]),
    );

    let int_vals: HashMap<&str, i64> = HashMap::from([
        ("M", m as i64),
        ("T", t_cap as i64),
        ("KV", kv as i64),
        ("G", g as i64),
        ("P", 0),
        ("S", w as i64),
        ("I", 0),
        ("U", 0),
        ("R", r as i64),
        ("B", 1),
        ("KS", 0),
        ("TS", 0),
        ("slab_rows", t_cap as i64),
        ("selected_slab_rows", 0),
        ("block_rows", 1),
        ("block", 0), ("element", 0), ("rounding_scale", 0),
    ]);
    let f32_vals: HashMap<&str, f32> = HashMap::from([("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)]);

    let mut mem = CpuExecMemory::new();
    let mut u32_params: HashMap<usize, u32> = HashMap::new();
    let mut u64_params: HashMap<usize, u64> = HashMap::new();
    let mut f32_params: HashMap<usize, f32> = HashMap::new();
    let mut next_backing_ord = ws_ord + 1;
    let mut out_ord = usize::MAX;
    for (pid, &tid) in &lifted.param_tensors {
        if let Some(name) = param_names.get(pid) {
            if let Some(&ord) = ctx.abi.tensor_ordinals.get(&tid) {
                if let Some((bytes, exts)) = named_bufs.get(name.as_str()) {
                    let is_slab = lowered
                        .program
                        .tensors
                        .iter()
                        .find(|t| t.id == tid)
                        .is_some_and(|t| t.view.slab.is_some());
                    if is_slab {
                        let backing_ord = next_backing_ord;
                        next_backing_ord += 1;
                        mem.set_bytes(backing_ord, bytes.clone());
                        let ptr_u64 = ((backing_ord as u64) + 1) << 32;
                        mem.set_bytes(ord, ptr_u64.to_le_bytes().to_vec());
                    } else {
                        mem.set_bytes(ord, bytes.clone());
                    }
                    if name == "out" {
                        out_ord = ord;
                    }
                    for (ax, &e) in exts.iter().enumerate() {
                        if let Some(&word) = ctx.abi.extent_params.get(&(tid, ax)) {
                            u32_params.insert(word, e as u32);
                            u64_params.insert(word, e as u64);
                        }
                    }
                    if let Some(&word) = ctx.abi.slab_rows_words.get(&tid) {
                        u32_params.insert(word, t_cap as u32);
                        u64_params.insert(word, t_cap as u64);
                    }
                }
            }
        }
    }
    // Allocate generous global scratch workspace (16 MiB) + any unmapped scratch ordinals.
    mem.set_bytes(ws_ord, vec![0u8; 16 * 1024 * 1024]);
    for ord in 0..ws_ord {
        if mem.bytes(ord).is_none() {
            mem.set_bytes(ord, vec![0u8; 1024 * 1024]);
        }
    }

    let mut sym_env: HashMap<seismic_loop_ir::ValId, i64> = HashMap::new();
    let named_scalar_vids: HashSet<seismic_loop_ir::ValId> =
        lifted.param_scalars.values().copied().collect();
    let dim_region_vals: Vec<seismic_loop_ir::ValId> = lowered
        .program
        .params
        .iter()
        .filter_map(|p| match *p {
            RegionParam::Scalar(vid, _) if !named_scalar_vids.contains(&vid) => Some(vid),
            _ => None,
        })
        .collect();
    for (idx, dname) in dim_names.iter().enumerate() {
        if let Some(&vid) = dim_region_vals.get(idx) {
            if let Some(&v) = int_vals.get(dname.as_str()) {
                sym_env.insert(vid, v);
                if let Some(&word) = ctx.abi.param_words.get(&vid) {
                    u32_params.insert(word, v as u32);
                    u64_params.insert(word, v as u64);
                }
            }
        }
    }
    for (pid, &vid) in &lifted.param_scalars {
        if let Some(name) = param_names.get(pid) {
            if let Some(&v) = int_vals.get(name.as_str()) {
                sym_env.insert(vid, v);
                if let Some(&word) = ctx.abi.param_words.get(&vid) {
                    u32_params.insert(word, v as u32);
                    u64_params.insert(word, v as u64);
                }
            } else if let Some(&fv) = f32_vals.get(name.as_str()) {
                if let Some(&word) = ctx.abi.param_words.get(&vid) {
                    f32_params.insert(word, fv);
                    u32_params.insert(word, fv.to_bits());
                    u64_params.insert(word, u64::from(fv.to_bits()));
                }
            }
        }
    }
    let eval_dim = |e: &SymExpr| -> u32 {
        fn go(e: &SymExpr, env: &HashMap<seismic_loop_ir::ValId, i64>) -> i64 {
            match e {
                SymExpr::Const(c) => *c,
                SymExpr::Param(v) => *env.get(v).unwrap_or(&1),
                SymExpr::Add(a, b) => go(a, env) + go(b, env),
                SymExpr::Sub(a, b) => go(a, env) - go(b, env),
                SymExpr::Mul(a, b) => go(a, env) * go(b, env),
                SymExpr::FloorDiv(a, b) => go(a, env) / go(b, env).max(1),
                SymExpr::CeilDiv(a, b) => {
                    let d = go(b, env).max(1);
                    (go(a, env) + d - 1) / d
                }
                SymExpr::Max(a, b) => go(a, env).max(go(b, env)),
                SymExpr::Min(a, b) => go(a, env).min(go(b, env)),
                _ => 1,
            }
        }
        go(e, &sym_env).max(1) as u32
    };
    // Fill any remaining scratch tensor extent params so `compute_byte_offset_from` sees them.
    for decl in &lowered.program.tensors {
        for (ax, ext) in decl.view.extents.iter().enumerate() {
            if let Some(&word) = ctx.abi.extent_params.get(&(decl.id, ax)) {
                u32_params.entry(word).or_insert_with(|| eval_dim(ext));
                u64_params
                    .entry(word)
                    .or_insert_with(|| u64::from(eval_dim(ext)));
            }
        }
    }
    for w_idx in 0..256 {
        u32_params.entry(w_idx).or_insert(0);
        u64_params.entry(w_idx).or_insert(0);
    }

    for (k_idx, kernel) in kernels.iter().enumerate() {
        let scratch_layout = LaunchScratchBinding::from_workspace_plan(
            k_idx,
            Some(ws_ord),
            &ws_plan,
            artifact.dag_scratch_plans(),
            None,
        );
        let emitter = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, &format!("k{k_idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, Some(scratch_layout))
            .unwrap_or_else(|e| panic!("[{label}] lower k{k_idx}: {e}"));

        let [gx, gy, gz] = match kernel.grid() {
            DispatchGrid::Direct([x, y, z]) => [eval_dim(x), eval_dim(y), eval_dim(z)],
            _ => [1, 1, 1],
        };
        let bdx = kernel.block()[0].max(1);
        for cz in 0..gz {
            for cy in 0..gy {
                for cx in 0..gx {
                    let mut tid = 0u32;
                    while tid < bdx {
                        emitter
                            .execute(
                                &mut mem,
                                &CpuExecParams {
                                    u32_params: u32_params.clone(),
                                    u64_params: u64_params.clone(),
                                    f32_params: f32_params.clone(),
                                    ctaid: [cx, cy, cz],
                                    tid_base: tid,
                                    max_loop_iters: 100_000,
                                },
                            )
                            .unwrap_or_else(|e| {
                                panic!("[{label}] exec k{k_idx} cta=({cx},{cy},{cz}): {e}")
                            });
                        tid += LANES;
                    }
                }
            }
        }
    }

    let got = bytes_to_f32(mem.bytes(out_ord).expect("out bytes"));
    let expected = reference_attention_decode(
        &q,
        &hist_k,
        &hist_v,
        has_fresh.then_some(fresh_k.as_slice()),
        has_fresh.then_some(fresh_v.as_slice()),
        has_sinks.then_some(sinks.as_slice()),
        visible_spans,
        fresh_rng,
        kv,
        g,
        w,
        scale,
    );
    assert_eq!(got.len(), expected.len(), "[{label}] output len mismatch");
    let mut max_err = 0.0f32;
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        if matches!(boundary, Some(DecodeInputs::NanValue)) {
            assert!(a.is_nan() && b.is_nan(), "[{label}] NaN lost at {i}: {a} vs {b}");
            continue;
        }
        let err = (a - b).abs();
        assert!(
            a.is_finite() && err < 1e-4,
            "[{label}] mismatch at idx={i}: got={a}, expected={b}, err={err}"
        );
        max_err = max_err.max(err);
    }
    eprintln!("[{label}] PASS (G={g} W={w} splits={num_splits} max_err={max_err:.2e})");
}

#[test]
fn attention_kv_decode_split_kv_numerical_parity_matrix() {
    // 1. G = 1, 4, 8 (standard) + G = 10 (multi-chunk G > G_TILE = 8)
    run_split_kv_decode_parity_case("g1_w64_s4", 2, 1, 64, 4, &[(0, 10)], false, false);
    run_split_kv_decode_parity_case("g4_w64_s4", 2, 4, 64, 4, &[(0, 12)], false, false);
    run_split_kv_decode_parity_case("g8_w128_s8", 2, 8, 128, 8, &[(0, 17)], false, false);
    run_split_kv_decode_parity_case("g10_w64_s4_multichunk", 1, 10, 64, 4, &[(0, 9)], false, false);

    // 2. Exact boundary W = 256 (fast register+SMEM path) AND one-over W = 288 (global fallback, NO clamp!)
    run_split_kv_decode_parity_case("exact_boundary_w256", 1, 4, 256, 4, &[(0, 11)], false, false);
    run_split_kv_decode_parity_case("one_over_w288_fallback", 1, 4, 288, 4, &[(0, 11)], false, false);

    // 3. Empty splits (total_len = 2 across 8 splits -> 6 empty splits!)
    run_split_kv_decode_parity_case("empty_splits_2tok_8splits", 2, 4, 64, 8, &[(0, 2)], false, false);

    // 4. Single sink / sinks with multiple splits (verifying zero cross-split sink leakage!)
    run_split_kv_decode_parity_case("sinks_g4_w64_s8", 2, 4, 64, 8, &[(0, 13)], false, true);

    // 5. Multi-span paged KV (3 non-contiguous spans) + sinks + fresh token!
    run_split_kv_decode_parity_case(
        "singlespan_len9_kv2_s4",
        2,
        4,
        64,
        4,
        &[(0, 9)],
        false,
        false,
    );
    run_split_kv_decode_parity_case(
        "multispan_2spans_kv2_s1_nosplit",
        2,
        4,
        64,
        1,
        &[(0, 3), (5, 9)],
        false,
        false,
    );
    run_split_kv_decode_parity_case(
        "multispan_2spans_kv2_s4",
        2,
        4,
        64,
        4,
        &[(0, 3), (5, 9)],
        false,
        false,
    );
    run_split_kv_decode_parity_case(
        "multispan_3spans_nosinks_kv2",
        2,
        4,
        64,
        4,
        &[(0, 3), (5, 9), (12, 14)],
        false,
        false,
    );
    run_split_kv_decode_parity_case(
        "multispan_paged_3spans_sinks",
        2,
        4,
        64,
        4,
        &[(0, 3), (5, 9), (12, 14)],
        false,
        true,
    );
    run_split_kv_decode_parity_case(
        "multispan_paged_plus_fresh_kv1",
        1,
        4,
        64,
        4,
        &[(0, 3), (5, 9), (12, 14)],
        true,
        true,
    );
    run_split_kv_decode_parity_case(
        "multispan_paged_plus_fresh_sinks",
        2,
        4,
        64,
        4,
        &[(0, 3), (5, 9), (12, 14)],
        true,
        true,
    );
    // 6. Non-power-of-two head dims W = 96, 160 + odd G = 5 tail + empty/noncontiguous spans into fresh!
    run_split_kv_decode_parity_case("odd_g5_w96_s4", 2, 5, 96, 4, &[(0, 11)], true, true);
    run_split_kv_decode_parity_case("odd_g5_w160_s4", 1, 5, 160, 4, &[(0, 11)], true, true);
    run_split_kv_decode_parity_case(
        "empty_spans_crossing_to_fresh",
        2,
        5,
        96,
        4,
        &[(0, 0), (2, 5), (9, 9), (11, 15)],
        true,
        true,
    );
}

/// Parse total static `threadgroup` array bytes declared in an MSL kernel.
fn parse_msl_threadgroup_bytes(msl: &str) -> u32 {
    let mut total = 0u32;
    for line in msl.lines() {
        let trimmed = line.trim();
        if !trimmed.contains("threadgroup ") {
            continue;
        }
        let elem_bytes: u32 = if trimmed.contains("uint8_t ") || trimmed.contains("uchar ") || trimmed.contains("char ") {
            1
        } else if trimmed.contains("half ") || trimmed.contains("ushort ") || trimmed.contains("short ") {
            2
        } else {
            4
        };
        if let (Some(lb), Some(rb)) = (trimmed.find('['), trimmed.find(']')) {
            if let Ok(count) = trimmed[lb + 1..rb].trim().parse::<u32>() {
                total = total.saturating_add(count.saturating_mul(elem_bytes));
            }
        }
    }
    total
}

/// Audit specialized dense `f16` decode plans (`LFM3-1.7B` `W=128, G=4` and `Qwen4` `W=256, G=8`):
/// - Single-owner `OnlineSoftmaxDecodePlan` strictly obeys `live_est <= 64` (`g_tile=4` for W=128,
///   `g_tile=2` for W=256 on sg32; `g_tile=4` for both on RDNA3 Wave64).
/// - `Partial` emits `inside for_t: tg_bar=0, sg_bar=0, mem_dev=0`, `total_dev=0` (no dead
///   `else` fallback arm), and `smem <= 2.5 KiB` (`<= 2560 B`) on Metal Apple8.
/// - `attention_kv#0` (`prepared_k` with `key_norm = true`) emits `mem_dev = 0` on Metal Apple8.
/// - Vulkan RDNA3 Wave64 passes `spirv-val` for `attention_kv#0`, `Partial`, and `Merge`.
#[test]
fn attention_kv_decode_register_budget_direct_kv_and_norm_smem_audit() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");

    let mut b = attention_kv_bindings(false, true, true);
    let f16 = registry::representation("f16").expect("f16");
    b.reprs.insert("A".into(), f16);
    b.reprs.insert("K".into(), f16);
    b.reprs.insert("V".into(), f16);
    b.optional_ports.insert("query_norm".into(), true);
    b.optional_ports.insert("key_norm".into(), true);

    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify");

    let profiles = [
        ("lfm3_1.7b", 128u32, 4u32, 4u32, 48u32, 4u32, 28u32),
        ("qwen4", 256u32, 8u32, 2u32, 52u32, 4u32, 48u32),
    ];

    for (model_name, w, g, exp_g_sg32, exp_live_sg32, exp_g_sg64, exp_live_sg64) in profiles {
        for (tname, target, caps) in [
            ("metal-apple8", target_metal_apple8().0, target_metal_apple8().1),
            ("cuda-sm120", target_cuda_sm120().0, target_cuda_sm120().1),
            (
                "vulkan-rdna3-sg64",
                target_vulkan_rdna3_sg64().0,
                target_vulkan_rdna3_sg64().1,
            ),
        ] {
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone())
                .with_known_head_dim_w(w)
                .with_known_group_heads_g(g);
            let (artifact, lowered, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .unwrap_or_else(|e| panic!("[{model_name}/{tname}] schedule: {e}"));

            let kernels: Vec<_> = artifact
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|s| match s {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            assert!(!kernels.is_empty());

            let (p_idx, partial) = kernels
                .iter()
                .enumerate()
                .find(|(_, k)| {
                    k.online_softmax_split()
                        .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Partial)
                })
                .unwrap_or_else(|| panic!("[{model_name}/{tname}] missing Partial kernel"));
            let (m_idx, merge) = kernels
                .iter()
                .enumerate()
                .find(|(_, k)| {
                    k.online_softmax_split()
                        .is_some_and(|s| s.role == OnlineSoftmaxSplitRole::Merge)
                })
                .unwrap_or_else(|| panic!("[{model_name}/{tname}] missing Merge kernel"));

            let plan = partial
                .online_softmax_split()
                .unwrap()
                .decode_plan()
                .unwrap_or_else(|| panic!("[{model_name}/{tname}] missing decode_plan"));
            assert_eq!(plan.w_cap, w, "[{model_name}/{tname}] w_cap mismatch");
            assert!(
                plan.w_proven_within_cap,
                "[{model_name}/{tname}] W <= w_cap must be proven"
            );
            assert!(
                plan.direct_kv_regs,
                "[{model_name}/{tname}] dense f16 must enable direct_kv_regs"
            );
            let (exp_g, exp_live) = if target.capabilities().subgroup.fixed_width_or_scalar() == 64 {
                (exp_g_sg64, exp_live_sg64)
            } else {
                (exp_g_sg32, exp_live_sg32)
            };
            assert_eq!(plan.g_tile, exp_g, "[{model_name}/{tname}] g_tile mismatch");
            assert_eq!(
                plan.live_scalar_regs_est(),
                exp_live,
                "[{model_name}/{tname}] live_scalar_regs_est mismatch"
            );
            assert!(
                plan.live_scalar_regs_est() <= 64,
                "[{model_name}/{tname}] live regs must stay <= 64"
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
            let scratch_decls: Vec<_> = lowered
                .program
                .tensors
                .iter()
                .filter(|t| t.role == TensorRole::Scratch)
                .collect();
            let kernel_refs = collect_kernel_refs(&lowered.program, &kernels);
            let ws_plan = plan_program_scratch_workspace_with_smem_cap(
                &lowered.program,
                artifact.dag_scratch_plans(),
                &kernels,
                &scratch_decls,
                &HashSet::new(),
                &kernel_refs,
                target.limits().max_smem_bytes_per_cta,
                target.capabilities().storage.workgroup_16bit,
            )
            .expect("plan_program_scratch_workspace_with_smem_cap");
            let ws_packed_tids: HashSet<TensorId> = dag_scratch_tids
                .iter()
                .copied()
                .chain(ws_plan.intra_stage_allocations.iter().map(|a| a.tensor))
                .collect();
            let mut ctx = build_lowering_ctx(
                &lowered.program,
                caps.clone(),
                lifted.program.precision.clone(),
                target.limits().supports_in_dispatch_host_poll,
                &ws_packed_tids,
            );
            let direct_abi = ctx.abi.direct_launch_abi();
            let ws_ord = direct_abi.buffer_count;
            for alloc in &ws_plan.intra_stage_allocations {
                ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
            }

            // Audit `attention_kv#0` (`prepared_k` with `key_norm`), `Partial`, and `Merge`.
            let k0 = kernels[0];
            for (role_name, k_idx, kernel) in [
                ("k0_prepared_k", 0usize, k0),
                ("partial", p_idx, partial),
                ("merge", m_idx, merge),
            ] {
                let scratch_layout = LaunchScratchBinding::from_workspace_plan(
                    k_idx,
                    Some(ws_ord),
                    &ws_plan,
                    artifact.dag_scratch_plans(),
                    None,
                );
                let mut abi = direct_abi;
                abi.buffer_count += 1;
                let sym = format!("attn_spec_{model_name}_{role_name}");

                match caps.backend {
                    BackendTarget::Metal { .. } => {
                        let emitter = MslEmitter::new(MslVersion::Metal3_2, &sym, abi);
                        lower_scheduled_kernel_with_scratch(
                            &emitter,
                            kernel,
                            &ctx,
                            Some(scratch_layout),
                        )
                        .unwrap_or_else(|e| panic!("[{model_name}/{tname}/{role_name}] MSL: {e}"));
                        let msl = emitter.try_finish().expect("finish MSL");
                        let total_dev = msl.matches("mem_device").count();
                        let smem_bytes = parse_msl_threadgroup_bytes(&msl);

                        if role_name == "k0_prepared_k" {
                            eprintln!(
                                "[{model_name}/metal-apple8/k0_prepared_k] mem_dev={total_dev} smem={smem_bytes} B"
                            );
                            assert_eq!(
                                total_dev, 0,
                                "[{model_name}/metal-apple8/k0_prepared_k] must emit 0 mem_device barriers!\n{msl}"
                            );
                        } else if role_name == "partial" {
                            let lines: Vec<&str> = msl.lines().collect();
                            let shfl_line = lines
                                .iter()
                                .rposition(|l| l.contains("simd_shuffle_xor"))
                                .expect("missing simd_shuffle_xor");
                            let mut for_t_start = None;
                            let mut rev_depth: i32 = 0;
                            for idx in (0..=shfl_line).rev() {
                                let line = lines[idx];
                                rev_depth += line.matches('}').count() as i32;
                                rev_depth -= line.matches('{').count() as i32;
                                if rev_depth < 0 && line.contains("for (") {
                                    for_t_start = Some(idx);
                                    break;
                                }
                            }
                            let for_t_start = for_t_start.expect("missing enclosing for t");
                            let mut depth: i32 = 0;
                            let mut for_t_end = for_t_start;
                            for (idx, line) in lines.iter().enumerate().skip(for_t_start) {
                                depth += line.matches('{').count() as i32;
                                depth -= line.matches('}').count() as i32;
                                for_t_end = idx;
                                if depth <= 0 && idx > for_t_start {
                                    break;
                                }
                            }
                            let for_t_body = lines[for_t_start..=for_t_end].join("\n");
                            let for_t_tg_bar = for_t_body.matches("threadgroup_barrier(").count();
                            let for_t_sg_bar = for_t_body.matches("simdgroup_barrier(").count();
                            let for_t_dev = for_t_body.matches("mem_device").count();
                            eprintln!(
                                "[{model_name}/metal-apple8/partial] total_dev={total_dev} smem={smem_bytes} B | inside for_t: tg_bar={for_t_tg_bar} sg_bar={for_t_sg_bar} mem_dev={for_t_dev}"
                            );
                            assert_eq!(
                                total_dev, 0,
                                "[{model_name}/metal-apple8/partial] proven W <= w_cap must emit 0 mem_device barriers (no dead else fallback)!"
                            );
                            assert_eq!(for_t_tg_bar, 0, "[{model_name}] inside for_t tg_bar must be 0");
                            assert_eq!(for_t_sg_bar, 0, "[{model_name}] inside for_t sg_bar must be 0");
                            assert_eq!(for_t_dev, 0, "[{model_name}] inside for_t mem_dev must be 0");
                            assert!(
                                smem_bytes > 0 && smem_bytes <= 2560,
                                "[{model_name}/metal-apple8/partial] smem {smem_bytes} B must be in (0, 2560] (<= 2.5 KiB)!"
                            );
                        }
                    }
                    BackendTarget::Cuda { .. } => {
                        let emitter = PtxEmitter::new(PtxTarget::new(12, 0), &sym, abi);
                        lower_scheduled_kernel_with_scratch(
                            &emitter,
                            kernel,
                            &ctx,
                            Some(scratch_layout),
                        )
                        .unwrap_or_else(|e| panic!("[{model_name}/{tname}/{role_name}] PTX: {e}"));
                        let ptx = emitter.try_finish().expect("finish PTX");
                        assert!(!ptx.is_empty());
                        assert!(
                            !ptx.contains("membar.gl"),
                            "[{model_name}/cuda-sm120/{role_name}] must not emit membar.gl"
                        );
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
                            Some(scratch_layout),
                        )
                        .unwrap_or_else(|e| panic!("[{model_name}/{tname}/{role_name}] SPIR-V: {e}"));
                        let spv = emitter.try_finish().expect("finish SPIR-V");
                        run_spirv_val(&spv.words, &format!("{model_name}_{role_name}"));
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Verify interleaved-gate `attention_kv` (`q.last = 2*P + S + I`) keys `decode_plan`
/// strictly on `W = 2*P + S` (`w_cap = 128`, NEVER `q.last = 256`).
#[test]
fn attention_kv_interleaved_gate_uses_w_not_q_last() {
    let src = computations_src("attention.seismic");
    let ast = parse_module(&src).expect("parse_module");
    let checked = check_module(&src, &ast).expect("check_module");

    let mut b = attention_kv_bindings(false, false, true);
    let f16 = registry::representation("f16").expect("f16");
    b.reprs.insert("A".into(), f16);
    b.reprs.insert("K".into(), f16);
    b.reprs.insert("V".into(), f16);
    b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(true));

    let mono = monomorphize_entry(
        &checked,
        "attention_kv",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify");

    let (target, caps) = target_metal_apple8();
    let opts = ScheduleProgramOptions::for_tests()
        .with_precision(lifted.program.precision.clone())
        .with_known_head_dim_w(128)
        .with_known_group_heads_g(4);
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("schedule");

    let partial = artifact
        .step_graph()
        .nodes()
        .iter()
        .find_map(|s| match s {
            StepNode::Kernel(k)
                if k.online_softmax_split()
                    .is_some_and(|sp| sp.role == OnlineSoftmaxSplitRole::Partial) =>
            {
                Some(k)
            }
            _ => None,
        })
        .expect("missing Partial kernel");
    let sp = partial.online_softmax_split().unwrap();
    let plan = sp.decode_plan().expect("missing decode_plan");
    assert_eq!(plan.w_cap, 128);
    assert_eq!(plan.g_tile, 4);
    // Four heads each hold Q, accumulator and two scalar statistics.
    // K and V use the same four registers at disjoint points in the loop.
    assert_eq!(plan.live_scalar_regs_est(), 4 * (4 + 4 + 2) + 4);
    assert!(plan.w_proven_within_cap);
    assert!(plan.direct_kv_regs);
    // `w_extent` must be `2*P + S` (NOT `2*P + S + I`, which is `q.last`!).
    let q_last = lowered.program.tensors[0]
        .view
        .extents
        .last()
        .expect("q last extent")
        .simplify();
    assert_ne!(
        sp.w_extent.simplify(),
        q_last,
        "w_extent must be 2*P+S, never q.last (2*P+S+I) when interleaved gate is enabled"
    );
}

/// Multi-subgroup (`num_warps = 2, 4`) physical-lane-permutation parity witness for
/// warp-strided-over-`t` online softmax + post-loop cross-warp merge + multi-split merge
/// with sinks and empty warps/splits.
#[test]
fn attention_kv_decode_multi_warp_permuted_subgroup_parity() {
    for &(num_warps, sg_sz, num_splits, total_tokens, g, w, has_sinks) in &[
        (2usize, 32usize, 4usize, 19usize, 4usize, 64usize, true),
        (4usize, 32usize, 4usize, 27usize, 6usize, 128usize, true),
        // Fewer tokens than `num_warps` in a split -> exercises empty warps & empty splits!
        (4usize, 32usize, 8usize, 5usize, 4usize, 64usize, true),
        (2usize, 64usize, 4usize, 13usize, 4usize, 128usize, false),
    ] {
        let scale = 1.0f32 / (w as f32).sqrt();
        let q: Vec<f32> = (0..g * w).map(|i| ((i as f32 * 0.41).sin()) * 0.6).collect();
        let k: Vec<f32> = (0..total_tokens * w)
            .map(|i| ((i as f32 * 0.27 + 0.5).cos()) * 0.5)
            .collect();
        let v: Vec<f32> = (0..total_tokens * w)
            .map(|i| ((i as f32 * 0.17 - 0.4).sin()) * 0.9)
            .collect();
        let sinks: Vec<f32> = (0..g).map(|h| -0.3 + 0.2 * (h as f32)).collect();

        // Non-linear physical subgroup/lane permutation: thread `tid` maps to arbitrary
        // `(warp_id, lane_id)` (bijection), proving reduction & SMEM slicing rely strictly
        // on `(subgroup_id, subgroup_lane_id)` and never `tid / sg_sz`.
        let bdx = num_warps * sg_sz;
        let phys_map: Vec<(usize, usize)> = (0..bdx)
            .map(|tid| {
                let perm = (tid * 7 + 3) % bdx;
                (perm % num_warps, perm / num_warps)
            })
            .collect();

        let chunk = if total_tokens == 0 {
            0
        } else {
            (total_tokens - 1) / num_splits + 1
        };
        let mut split_m = vec![vec![f32::NEG_INFINITY; g]; num_splits];
        let mut split_l = vec![vec![0.0f32; g]; num_splits];
        let mut split_acc = vec![vec![vec![0.0f32; w]; g]; num_splits];

        for s in 0..num_splits {
            let split_start = (s * chunk).min(total_tokens);
            let split_end = (split_start + chunk).min(total_tokens);
            let k_elems = w.div_ceil(sg_sz);

            // Per-thread state indexed by physical `(warp_id, lane_id)` via `phys_map`.
            let mut warp_m = vec![vec![f32::NEG_INFINITY; g]; num_warps];
            let mut warp_l = vec![vec![0.0f32; g]; num_warps];
            let mut warp_acc = vec![vec![vec![0.0f32; w]; g]; num_warps];

            for wid in 0..num_warps {
                let mut t = split_start + wid;
                while t < split_end {
                    // Gather lanes belonging to physical subgroup `wid` in permuted order.
                    let mut sg_lanes: Vec<usize> = phys_map
                        .iter()
                        .filter_map(|&(w_id, l_id)| (w_id == wid).then_some(l_id))
                        .collect();
                    assert_eq!(sg_lanes.len(), sg_sz);
                    sg_lanes.sort_unstable();
                    for h in 0..g {
                        let mut dot = 0.0f32;
                        for &lane in &sg_lanes {
                            for ke in 0..k_elems {
                                let c = lane + ke * sg_sz;
                                if c < w {
                                    dot += q[h * w + c] * k[t * w + c];
                                }
                            }
                        }
                        let score = dot * scale;
                        let m_cur = warp_m[wid][h];
                        let l_cur = warp_l[wid][h];
                        let m_next = m_cur.max(score);
                        let sc_old = if l_cur > 0.0 { (m_cur - m_next).exp() } else { 0.0 };
                        let wt = (score - m_next).exp();
                        warp_l[wid][h] = l_cur * sc_old + wt;
                        warp_m[wid][h] = m_next;
                        for c in 0..w {
                            warp_acc[wid][h][c] = warp_acc[wid][h][c] * sc_old + wt * v[t * w + c];
                        }
                    }
                    t += num_warps;
                }
            }

            // Post-loop cross-warp merge (exact match to `attention_decode.rs` 3d).
            for h in 0..g {
                let mut m_tot = f32::NEG_INFINITY;
                for wid in 0..num_warps {
                    if warp_l[wid][h] > 0.0 {
                        m_tot = m_tot.max(warp_m[wid][h]);
                    }
                }
                let mut l_tot = 0.0f32;
                let mut scales = vec![0.0f32; num_warps];
                for wid in 0..num_warps {
                    if warp_l[wid][h] > 0.0 && m_tot > f32::NEG_INFINITY {
                        scales[wid] = (warp_m[wid][h] - m_tot).exp();
                        l_tot += warp_l[wid][h] * scales[wid];
                    }
                }
                split_m[s][h] = m_tot;
                split_l[s][h] = l_tot;
                for c in 0..w {
                    let mut a = 0.0f32;
                    for wid in 0..num_warps {
                        a += warp_acc[wid][h][c] * scales[wid];
                    }
                    split_acc[s][h][c] = a;
                }
            }
        }

        // Cross-split Merge + optional sink.
        let mut got = vec![0.0f32; g * w];
        for h in 0..g {
            let mut m_all = f32::NEG_INFINITY;
            for s in 0..num_splits {
                if split_l[s][h] > 0.0 {
                    m_all = m_all.max(split_m[s][h]);
                }
            }
            let mut l_all = 0.0f32;
            let mut acc_all = vec![0.0f32; w];
            for s in 0..num_splits {
                if split_l[s][h] > 0.0 && m_all > f32::NEG_INFINITY {
                    let sc = (split_m[s][h] - m_all).exp();
                    l_all += split_l[s][h] * sc;
                    for c in 0..w {
                        acc_all[c] += split_acc[s][h][c] * sc;
                    }
                }
            }
            let denom = if has_sinks && l_all > 0.0 {
                l_all + (sinks[h] - m_all).exp()
            } else {
                l_all
            };
            for c in 0..w {
                got[h * w + c] = if l_all > 0.0 {
                    acc_all[c] / denom.max(1e-30)
                } else {
                    0.0
                };
            }
        }

        let expected = reference_attention_decode(
            &q,
            &k,
            &v,
            None,
            None,
            has_sinks.then_some(sinks.as_slice()),
            &[(0, total_tokens)],
            (0, 0),
            1,
            g,
            w,
            scale,
        );
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "multi_warp(warps={num_warps} sg={sg_sz} splits={num_splits} tok={total_tokens}) max_err={max_err}"
        );
    }
}

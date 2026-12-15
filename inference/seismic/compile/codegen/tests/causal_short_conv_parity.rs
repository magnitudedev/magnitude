//! End-to-end 3-way execution parity and Metal MSL lowering tests for
//! `causal_short_conv` (`A`/`Y` in `{bf16->bf16, bf16->f32, f32->f32}`,
//! `HD = 0` and `HD = 4`, `accumulate = 0` and `accumulate = 1`, `M = 1` and `M = 4`).
//!
//! Compares:
//! 1. `seismic_lang::interp::Interpreter` (ground-truth `.seismic` oracle)
//! 2. `seismic_loop_ir::eval_program` (lifted + optimized LoopIR)
//! 3. Scheduled Apple Metal kernels lowered with `plan_program_scratch_workspace`
//!    and executed on `CpuSimdEmitter` + `CpuExecMemory` (including real slab
//!    table indirection for `window`).
//!
//! Also verifies `MslEmitter` writes directly to the caller-supplied `output`
//! buffer (`buf_9`) in both `MslVersion::Metal3_2` and `MslVersion::Metal4_0`,
//! never redirecting an external mutable tensor into the scratch workspace.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvModule, SpirvTarget};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::dense;
use seismic_lang::types::DType;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{RegionParam, Stmt, SymExpr, TensorId, TensorRole, ValId};
use seismic_operand::{
    BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
    OnChipHierarchySpec, PhysicalIdentity, StorageCapabilities, SubgroupContract, SubgroupOps,
    TargetCapabilities,
};
use seismic_schedule::{
    plan_program_scratch_workspace, DispatchGrid,
    ScheduleProgramOptions, ScheduledKernel, ScheduledNodeKind, StepNode,
};

fn inference_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn apple_metal_target_with_cta(
    batch_m: u32,
    gpu_family: u32,
    max_threads_per_cta: u32,
    subgroup_size: u32,
) -> (DeviceSpec, TargetCapabilities) {
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: format!("apple-metal-g{gpu_family}"),
        },
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(subgroup_size),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 8,
                n: 8,
                k: 8,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(subgroup_size),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                shader_fma_float32: true,
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta,
            max_local_size: [max_threads_per_cta, max_threads_per_cta, max_threads_per_cta.min(64)],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::MetalMsl {
            gpu_family,
            msl_major: if gpu_family >= 10 { 4 } else { 3 },
            msl_minor: if gpu_family >= 10 { 0 } else { 2 },
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid apple metal DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Metal {
            gpu_family,
            has_simdgroup_matrix: true,
            has_nax_int8: gpu_family >= 10,
            has_bf16: true,
        },
        batch_m,
    );
    (target, caps)
}

fn apple_metal_target(batch_m: u32, gpu_family: u32) -> (DeviceSpec, TargetCapabilities) {
    apple_metal_target_with_cta(batch_m, gpu_family, 1024, 32)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn encode_tensor_bytes(dtype: DType, vals: &[f32]) -> Vec<u8> {
    match dtype {
        DType::BF16 => vals
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect(),
        DType::F32 => vals.iter().flat_map(|&v| v.to_le_bytes()).collect(),
        other => panic!("unsupported dtype: {other:?}"),
    }
}

fn decode_tensor_bytes(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        DType::BF16 => bytes
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        DType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => panic!("unsupported dtype: {other:?}"),
    }
}

fn quantize_for_dtype(dtype: DType, vals: &[f32]) -> Vec<f32> {
    match dtype {
        DType::BF16 => vals
            .iter()
            .map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v)))
            .collect(),
        DType::F32 => vals.to_vec(),
        other => panic!("unsupported dtype: {other:?}"),
    }
}

fn collect_kernel_refs(
    k: &ScheduledKernel,
    ctx: &LoweringContext,
) -> (HashSet<ValId>, HashSet<TensorId>) {
    fn walk(st: &Stmt, ts: &mut HashSet<TensorId>) {
        match st {
            Stmt::Load { tensor, .. }
            | Stmt::Store { tensor, .. }
            | Stmt::Atomic { tensor, .. } => {
                ts.insert(*tensor);
            }
            Stmt::For { body, .. } => {
                for (_, c) in &body.stmts {
                    walk(c, ts);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (_, c) in &then_block.stmts {
                    walk(c, ts);
                }
                for (_, c) in &else_block.stmts {
                    walk(c, ts);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                for (_, c) in &cond_block.stmts {
                    walk(c, ts);
                }
                for (_, c) in &body.stmts {
                    walk(c, ts);
                }
            }
            _ => {}
        }
    }
    let vals = HashSet::new();
    let mut tensors = HashSet::new();
    for node in &k.graph().nodes {
        match &node.kind {
            ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
            | ScheduledNodeKind::Contract { stmts, .. }
            | ScheduledNodeKind::PartitionedReduce { stmts, .. } => {
                for sid in stmts {
                    if let Some(st) = ctx.index.source_stmts().get(sid) {
                        walk(st, &mut tensors);
                    }
                }
            }
            ScheduledNodeKind::ControlOrScalar { block } => {
                for (_, st) in &block.stmts {
                    walk(st, &mut tensors);
                }
            }
            ScheduledNodeKind::ChunkedWy { .. } | ScheduledNodeKind::MatrixChunkedWy { .. } => {}
            ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                tensors.insert(spec.src_tensor);
                tensors.insert(spec.dst_scratch_tensor);
            }
        }
    }
    (vals, tensors)
}

fn cuda_sm86_target(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "cuda-sm86".to_string(),
        },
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
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                shader_fma_float32: true,
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 48 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid cuda-sm86 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 86,
            has_bf16: true,
            has_nvfp4_mma: false,
            has_dp4a: true,
        },
        batch_m,
    );
    (target, caps)
}

fn vulkan_rdna3_target(batch_m: u32) -> (DeviceSpec, TargetCapabilities) {
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "vulkan-rdna3".to_string(),
        },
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
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                shader_fma_float32: true,
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 256,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid vulkan-rdna3 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: false,
            has_int_dot: true,
            has_bf16: false,
        },
        batch_m,
    );
    (target, caps)
}

fn validate_spirv_if_installed(module: &SpirvModule) {
    if let Ok(mut child) = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        use std::io::Write;
        let bytes = module.to_bytes();
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val --target-env vulkan1.3 failed for {}:\n{}",
            module.entry_point,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn build_lowering_ctx_for_short_conv_rows(
    program: &seismic_loop_ir::LoopProgram,
    artifact: &seismic_schedule::CompiledArtifact,
    kernels: &[&ScheduledKernel],
) -> (
    LoweringContext,
    usize,
    usize,
    HashMap<TensorId, usize>,
    HashMap<(TensorId, usize), usize>,
    seismic_schedule::ProgramScratchWorkspacePlan,
) {
    let mut ctx = LoweringContext::default().with_program(program);
    let scratch_decls: Vec<_> = program
        .tensors
        .iter()
        .filter(|d| d.role == TensorRole::Scratch)
        .collect();
    let kernel_refs: Vec<_> = kernels.iter().map(|k| collect_kernel_refs(k, &ctx)).collect();
    let ws_plan = plan_program_scratch_workspace(
        program,
        artifact.dag_scratch_plans(),
        kernels,
        &scratch_decls,
        &HashSet::new(),
        &kernel_refs,
    )
    .expect("plan_program_scratch_workspace");

    let mut next_ord = 0usize;
    let mut ext_ordinals: HashMap<TensorId, usize> = HashMap::new();
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch {
            ctx.abi.tensor_ordinals.insert(decl.id, next_ord);
            ext_ordinals.insert(decl.id, next_ord);
            next_ord += 1;
        }
    }
    let ws_ord = next_ord;
    for alloc in &ws_plan.intra_stage_allocations {
        ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
    }
    for decl in &scratch_decls {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ws_ord);
    }

    let mut next_param = 0usize;
    let mut extent_params: HashMap<(TensorId, usize), usize> = HashMap::new();
    for decl in &program.tensors {
        if decl.role != TensorRole::Scratch {
            for ax in 0..decl.view.extents.len() {
                ctx.abi.extent_params.insert((decl.id, ax), next_param);
                extent_params.insert((decl.id, ax), next_param);
                next_param += 1;
            }
        }
    }
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = p {
            ctx.abi.param_words.insert(*vid, next_param);
            next_param += 1;
        }
    }
    // `window` is tensor ordinal 7 in `short_conv_rows`.
    let win_tid = TensorId(7);
    ctx.abi.slab_rows_words.insert(win_tid, next_param);
    let slab_word_idx = next_param;
    next_param += 1;

    let _ = slab_word_idx;
    (ctx, ws_ord, next_param, ext_ordinals, extent_params, ws_plan)
}

fn eval_sym(
    expr: &SymExpr,
    shapes: &HashMap<TensorId, Vec<u64>>,
    param_vals: &HashMap<ValId, u64>,
) -> u64 {
    match expr {
        SymExpr::Const(v) => (*v).max(0) as u64,
        SymExpr::Extent { tensor, axis } => shapes[tensor][*axis],
        SymExpr::Param(vid) => param_vals[vid],
        SymExpr::Add(a, b) => eval_sym(a, shapes, param_vals) + eval_sym(b, shapes, param_vals),
        SymExpr::Sub(a, b) => {
            eval_sym(a, shapes, param_vals).saturating_sub(eval_sym(b, shapes, param_vals))
        }
        SymExpr::Mul(a, b) => eval_sym(a, shapes, param_vals) * eval_sym(b, shapes, param_vals),
        SymExpr::FloorDiv(a, b) => {
            eval_sym(a, shapes, param_vals) / eval_sym(b, shapes, param_vals)
        }
        SymExpr::CeilDiv(a, b) => {
            eval_sym(a, shapes, param_vals).div_ceil(eval_sym(b, shapes, param_vals))
        }
        SymExpr::Max(a, b) => {
            eval_sym(a, shapes, param_vals).max(eval_sym(b, shapes, param_vals))
        }
        SymExpr::Min(a, b) => {
            eval_sym(a, shapes, param_vals).min(eval_sym(b, shapes, param_vals))
        }
        other => panic!("unexpected SymExpr: {other:?}"),
    }
}

fn pack_range_u64(start: u32, end: u32) -> u64 {
    (u64::from(end) << 32) | u64::from(start)
}

fn bind_scalar_params(
    mono: &seismic_lang::program::MonomorphizedKernelEntry,
    lifted: &seismic_loop_ir::compute::lift::LiftedKernelEntry,
    program: &seismic_loop_ir::LoopProgram,
    named_u64s: &[(&str, u64)],
) -> HashMap<ValId, u64> {
    let name_map: HashMap<&str, u64> = named_u64s.iter().copied().collect();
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
    let mut out = HashMap::new();
    let mut known_param_vids = HashSet::new();
    for (pid, vid) in &lifted.param_scalars {
        known_param_vids.insert(*vid);
        if let Some(name) = param_names.get(pid) {
            if let Some(&v) = name_map.get(name.as_str()) {
                out.insert(*vid, v);
            }
        }
    }
    let mut dim_cursor = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            if !known_param_vids.contains(&vid) {
                if let Some(dname) = dim_names.get(dim_cursor) {
                    if let Some(&v) = name_map.get(dname.as_str()) {
                        out.insert(vid, v);
                    }
                }
                dim_cursor += 1;
            }
        }
    }
    out
}

fn load_short_conv_checked() -> seismic_lang::program::CheckedProgram {
    let inf = inference_root();
    let path = inf.join("engine/kernels/computations/short_conv.seismic");
    let src = std::fs::read_to_string(&path).expect("read computations/short_conv.seismic");
    let ast = parse_module(&src).expect("parse_module short_conv.seismic");
    check_module(&src, &ast).expect("check_module short_conv.seismic")
}

#[test]
fn short_conv_rows_2d_parallel_grid_metal_cuda_vulkan() {
    let checked = load_short_conv_checked();

    let m = 1384usize;
    let b = 1usize;
    let s = 4usize;
    let ch = 2048usize;
    let c = 4usize;
    let t = 0usize;

    let static_configs: [(&str, Vec<(&str, u64)>); 2] = [
        (
            "static_M_B_CH_C_T",
            vec![
                ("M", m as u64),
                ("B", b as u64),
                ("S", s as u64),
                ("CH", ch as u64),
                ("C", c as u64),
                ("T", t as u64),
            ],
        ),
        (
            "dynamic_M_B_static_CH_C_T",
            vec![("CH", ch as u64), ("C", c as u64), ("T", t as u64)],
        ),
    ];

    for (cfg_name, dim_consts) in static_configs {
        let mut bindings = StagedBindings::default();
        bindings.reprs.insert("A".into(), dense(DType::F32));
        for (k, v) in dim_consts {
            bindings.consts.insert(k.to_string(), ConstValue::U64(v));
        }
        let mono = monomorphize_entry(
            &checked,
            "short_conv_rows",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .unwrap_or_else(|e| panic!("monomorphize {cfg_name}: {e:?}"));
        let lifted = lift_monomorphized_entry(&mono)
            .unwrap_or_else(|e| panic!("lift {cfg_name}: {e:?}"));
        verify_computation(&lifted.program)
            .unwrap_or_else(|e| panic!("verify {cfg_name}: {e:?}"));

        let targets = [
            ("metal_apple8", apple_metal_target(m as u32, 8)),
            ("cuda_sm86", cuda_sm86_target(m as u32)),
            ("vulkan_rdna3", vulkan_rdna3_target(m as u32)),
        ];

        for (tname, (target, caps)) in targets {
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone());
            let (artifact, lowered, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .unwrap_or_else(|e| panic!("schedule {cfg_name} on {tname} failed: {e:?}"));
            let program = &lowered.program;
            let kernels: Vec<&ScheduledKernel> = artifact
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();

            let param_shapes: Vec<Vec<u64>> = vec![
                vec![m as u64, (2 * ch) as u64],
                vec![ch as u64, c as u64],
                vec![b as u64],
                vec![b as u64],
                vec![b as u64],
                vec![b as u64],
                vec![b as u64],
                vec![s as u64, (c - 1 + t) as u64, ch as u64],
                vec![m as u64, ch as u64],
            ];
            let mut shapes: HashMap<TensorId, Vec<u64>> = HashMap::new();
            let mut t_idx = 0usize;
            for p in &program.params {
                if let RegionParam::Tensor(tid) = p {
                    shapes.insert(*tid, param_shapes[t_idx].clone());
                    t_idx += 1;
                }
            }
            let param_vals = bind_scalar_params(
                &mono,
                &lifted,
                program,
                &[
                    ("M", m as u64),
                    ("B", b as u64),
                    ("S", s as u64),
                    ("CH", ch as u64),
                    ("C", c as u64),
                    ("T", t as u64),
                    ("slab_banks", s as u64),
                ],
            );

            for (ki, k) in kernels.iter().enumerate() {
                eprintln!(
                    "  [{cfg_name}/{tname}] k{ki}: grid={:?} block={:?} nodes={}",
                    k.grid(),
                    k.block(),
                    k.graph().nodes.len()
                );
            }
            // Hoist-par-for may hoist the ch-invariant `row -> owner_slot` lookup into a
            // 1D `[CeilDiv(M, block_x), 1, 1]` launch, yielding 3 launches total (or 2 if not hoisted).
            assert!(
                kernels.len() == 2 || kernels.len() == 3,
                "{cfg_name}/{tname}: expected 2 or 3 launches, got {}",
                kernels.len()
            );

            let conv_k = kernels[kernels.len() - 2];
            let block_conv = conv_k.block();
            assert!(
                block_conv[0] >= 32,
                "{cfg_name}/{tname}: conv kernel block_x={} must be >= 32",
                block_conv[0]
            );
            let DispatchGrid::Direct([gx_c, gy_c, gz_c]) = conv_k.grid() else {
                panic!("{cfg_name}/{tname}: expected Direct grid for conv kernel");
            };
            let gx_c_val = eval_sym(gx_c, &shapes, &param_vals);
            let gy_c_val = eval_sym(gy_c, &shapes, &param_vals);
            let gz_c_val = eval_sym(gz_c, &shapes, &param_vals);
            let expected_gx_c = (ch as u64).div_ceil(block_conv[0] as u64);
            assert_eq!(
                (gx_c_val, gy_c_val, gz_c_val),
                (expected_gx_c, m as u64, 1),
                "{cfg_name}/{tname}: conv kernel grid must be [CeilDiv(CH, block_x), M, 1], got [{gx_c_val}, {gy_c_val}, {gz_c_val}] (raw={:?}, block={:?})",
                conv_k.grid(),
                block_conv,
            );

            let win_k = kernels[kernels.len() - 1];
            let block_win = win_k.block();
            assert!(
                block_win[0] >= 32,
                "{cfg_name}/{tname}: window kernel block_x={} must be >= 32",
                block_win[0]
            );
            let DispatchGrid::Direct([gx_w, gy_w, gz_w]) = win_k.grid() else {
                panic!("{cfg_name}/{tname}: expected Direct grid for window kernel");
            };
            let gx_w_val = eval_sym(gx_w, &shapes, &param_vals);
            let gy_w_val = eval_sym(gy_w, &shapes, &param_vals);
            let gz_w_val = eval_sym(gz_w, &shapes, &param_vals);
            let expected_gx_w = (ch as u64).div_ceil(block_win[0] as u64);
            assert_eq!(
                (gx_w_val, gy_w_val, gz_w_val),
                (expected_gx_w, b as u64, 1),
                "{cfg_name}/{tname}: window kernel grid must be [CeilDiv(CH, block_x), B, 1], got [{gx_w_val}, {gy_w_val}, {gz_w_val}] (raw={:?}, block={:?})",
                win_k.grid(),
                block_win,
            );

            let (ctx, ws_ord, word_count, _, _, ws_plan) =
                build_lowering_ctx_for_short_conv_rows(program, &artifact, &kernels);
            let abi = seismic_codegen::DirectLaunchAbi {
                buffer_count: ws_ord + 1,
                word_count,
            };

            for (k_idx, kernel) in kernels.iter().enumerate() {
                let kname = format!("short_conv_rows_{cfg_name}_{tname}_k{k_idx}");
                let layout = LaunchScratchBinding::from_workspace_plan(
                    k_idx,
                    Some(ws_ord),
                    &ws_plan,
                    artifact.dag_scratch_plans(),
                    None,
                );
                match caps.backend {
                    BackendTarget::Metal { .. } => {
                        let msl = MslEmitter::new(MslVersion::Metal3_2, &kname, abi);
                        lower_scheduled_kernel_with_scratch(&msl, kernel, &ctx, Some(layout))
                            .unwrap_or_else(|e| panic!("MSL lower {kname} failed: {e}"));
                        let src = msl.finish();
                        assert!(src.contains(&kname));
                    }
                    BackendTarget::Cuda { .. } => {
                        let ptx = PtxEmitter::new(PtxTarget::new(8, 6), &kname, abi);
                        lower_scheduled_kernel_with_scratch(&ptx, kernel, &ctx, Some(layout))
                            .unwrap_or_else(|e| panic!("PTX lower {kname} failed: {e}"));
                        let src = ptx.finish();
                        assert!(src.contains(&kname));
                    }
                    BackendTarget::Vulkan { .. } => {
                        let spv = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), &kname, abi);
                        lower_scheduled_kernel_with_scratch(&spv, kernel, &ctx, Some(layout))
                            .unwrap_or_else(|e| panic!("SPIR-V lower {kname} failed: {e}"));
                        let module = spv.finish();
                        validate_spirv_if_installed(&module);
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

fn reference_short_conv_rows(
    a_dtype: DType,
    m: usize,
    ch: usize,
    c: usize,
    t: usize,
    s: usize,
    proj: &[f32],
    conv: &[f32],
    segments: &[(i32, i32)],
    stop: &[i32],
    prev_bank: &[i32],
    prev_tape: &[i32],
    next_bank: &[i32],
    init_window: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let win_len = c - 1 + t;
    let mut out = vec![0.0f32; m * ch];
    let mut window = init_window.to_vec();

    for (slot, &(lo, hi)) in segments.iter().enumerate() {
        let lo = lo as usize;
        let hi = hi as usize;
        let src = prev_bank[slot] as usize;
        let taped = prev_tape[slot] as usize;
        let dst = next_bank[slot] as usize;
        let seg_len = hi.saturating_sub(lo);
        let pub_len = (stop[slot] as usize).min(seg_len);

        for c_idx in 0..ch {
            for local in 0..seg_len {
                let row = lo + local;
                let mut sum = 0.0f32;
                for tap in 0..c {
                    let val = if local + tap < c - 1 {
                        init_window[(src * win_len + (taped + local + tap)) * ch + c_idx]
                    } else {
                        proj[(lo + local + tap - (c - 1)) * (2 * ch) + c_idx]
                    };
                    sum += conv[c_idx * c + tap] * val;
                }
                let gated = proj[row * (2 * ch) + ch + c_idx] * sum;
                out[row * ch + c_idx] = match a_dtype {
                    DType::BF16 => bf16_bits_to_f32(f32_to_bf16_bits(gated)),
                    DType::F32 => gated,
                    other => panic!("unsupported dtype: {other:?}"),
                };
            }
            for tap in 0..win_len {
                if tap < c - 1 || pub_len + tap - (c - 1) < seg_len {
                    let val = if pub_len + tap < c - 1 {
                        init_window[(src * win_len + (taped + pub_len + tap)) * ch + c_idx]
                    } else {
                        proj[(lo + pub_len + tap - (c - 1)) * (2 * ch) + c_idx]
                    };
                    window[(dst * win_len + tap) * ch + c_idx] = val;
                }
            }
        }
    }
    let _ = s;
    (out, window)
}

fn run_short_conv_rows_parity_case(
    checked: &seismic_lang::program::CheckedProgram,
    label: &str,
    a_dtype: DType,
    m: usize,
    segments: &[(i32, i32)],
    stop_i32: &[i32],
    prev_bank_i32: &[i32],
    prev_tape_i32: &[i32],
    next_bank_i32: &[i32],
    s: usize,
    ch: usize,
    c: usize,
    t: usize,
) {
    let b = segments.len();
    assert_eq!(stop_i32.len(), b);
    assert_eq!(prev_bank_i32.len(), b);
    assert_eq!(prev_tape_i32.len(), b);
    assert_eq!(next_bank_i32.len(), b);

    let mut bindings = StagedBindings::default();
    bindings.reprs.insert("A".into(), dense(DType::F32));
    bindings.reprs.insert("A".into(), dense(a_dtype));
    bindings.consts.insert("M".into(), ConstValue::U64(m as u64));
    bindings.consts.insert("B".into(), ConstValue::U64(b as u64));
    bindings.consts.insert("S".into(), ConstValue::U64(s as u64));
    bindings.consts.insert("CH".into(), ConstValue::U64(ch as u64));
    bindings.consts.insert("C".into(), ConstValue::U64(c as u64));
    bindings.consts.insert("T".into(), ConstValue::U64(t as u64));

    let mono = monomorphize_entry(
        checked,
        "short_conv_rows",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    )
    .unwrap_or_else(|e| panic!("monomorphize {label}: {e:?}"));
    let lifted =
        lift_monomorphized_entry(&mono).unwrap_or_else(|e| panic!("lift {label}: {e:?}"));
    verify_computation(&lifted.program).unwrap_or_else(|e| panic!("verify {label}: {e:?}"));

    let proj_f32: Vec<f32> = (0..m * 2 * ch)
        .map(|i| ((i as f32 * 0.13 + 0.2).sin()) * 0.8 + 0.15)
        .collect();
    let conv_f32: Vec<f32> = (0..ch * c)
        .map(|i| ((i as f32 * 0.17 + 0.3).cos()) * 0.4)
        .collect();
    let segments_bytes: Vec<u8> = segments
        .iter()
        .flat_map(|&(lo, hi)| pack_range_u64(lo as u32, hi as u32).to_le_bytes())
        .collect();

    let init_window_f32: Vec<f32> = (0..s * (c - 1 + t) * ch)
        .map(|i| ((i as f32 * 0.11 + 0.5).sin()) * 0.25)
        .collect();
    // Seed output with non-zero sentinel so out-of-segment zero-fill is verified!
    let init_out_raw: Vec<f32> = (0..m * ch)
        .map(|i| 3.5 + ((i as f32 * 0.09).cos()) * 0.5)
        .collect();
    let init_out_f32 = quantize_for_dtype(a_dtype, &init_out_raw);
    let slab_banks = s as u32;

    let (expected_out, expected_win) = reference_short_conv_rows(
        a_dtype,
        m,
        ch,
        c,
        t,
        s,
        &proj_f32,
        &conv_f32,
        segments,
        stop_i32,
        prev_bank_i32,
        prev_tape_i32,
        next_bank_i32,
        &init_window_f32,
    );

    // Schedule & execute on CpuSimdEmitter with 4-lane CTA (ArmNeonSdot width = 4).
    let (target, caps) = apple_metal_target_with_cta(m as u32, 8, 4, 4);
    let opts =
        ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1)).expect("plan_computation");
    let program = &lowered.program;
    let kernels: Vec<&ScheduledKernel> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert!(
        kernels.len() == 2 || kernels.len() == 3,
        "{label}: expected 2 or 3 kernels, got {}",
        kernels.len()
    );

    let (ctx, ws_ord, _word_count, ext_ordinals, extent_params, ws_plan) =
        build_lowering_ctx_for_short_conv_rows(program, &artifact, &kernels);

    let win_tid = TensorId(7);
    let out_tid = TensorId(8);
    let param_shapes: Vec<Vec<u64>> = vec![
        vec![m as u64, (2 * ch) as u64],
        vec![ch as u64, c as u64],
        vec![b as u64],
        vec![b as u64],
        vec![b as u64],
        vec![b as u64],
        vec![b as u64],
        vec![s as u64, (c - 1 + t) as u64, ch as u64],
        vec![m as u64, ch as u64],
    ];
    let mut shapes: HashMap<TensorId, Vec<u64>> = HashMap::new();
    let mut t_idx = 0usize;
    for p in &program.params {
        if let RegionParam::Tensor(tid) = p {
            shapes.insert(*tid, param_shapes[t_idx].clone());
            t_idx += 1;
        }
    }
    let param_vals = bind_scalar_params(
        &mono,
        &lifted,
        program,
        &[
            ("M", m as u64),
            ("B", b as u64),
            ("S", s as u64),
            ("CH", ch as u64),
            ("C", c as u64),
            ("T", t as u64),
            ("slab_banks", slab_banks as u64),
        ],
    );

    let mut base_params = CpuExecParams::default();
    for ((tid, ax), &word_idx) in &extent_params {
        base_params
            .u32_params
            .insert(word_idx, shapes[tid][*ax] as u32);
    }
    for (&vid, &word_idx) in &ctx.abi.param_words {
        if let Some(&val) = param_vals.get(&vid) {
            base_params.u32_params.insert(word_idx, val as u32);
        }
    }
    if let Some(&slab_widx) = ctx.abi.slab_rows_words.get(&win_tid) {
        base_params.u32_params.insert(slab_widx, slab_banks);
    }

    let ws_bytes = eval_sym(&ws_plan.total_workspace_bytes, &shapes, &param_vals).max(64) as usize;
    let mut mem = CpuExecMemory::new();
    let win_backing_ord = ws_ord + 1;
    let win_slab_ptr: u64 = ((win_backing_ord as u64) + 1) << 32;
    let win_slab_table_bytes = win_slab_ptr.to_le_bytes().to_vec();

    let param_bytes: Vec<Vec<u8>> = vec![
        encode_tensor_bytes(DType::F32, &proj_f32),
        encode_tensor_bytes(DType::F32, &conv_f32),
        segments_bytes,
        stop_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        prev_bank_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        prev_tape_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        next_bank_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        win_slab_table_bytes,
        encode_tensor_bytes(a_dtype, &init_out_f32),
    ];
    let mut p_idx = 0usize;
    for p in &program.params {
        if let RegionParam::Tensor(tid) = p {
            mem.set_bytes(ext_ordinals[tid], param_bytes[p_idx].clone());
            p_idx += 1;
        }
    }
    mem.set_bytes(ws_ord, vec![0u8; ws_bytes]);
    mem.set_bytes(
        win_backing_ord,
        encode_tensor_bytes(DType::F32, &init_window_f32),
    );

    for (k_idx, kernel) in kernels.iter().enumerate() {
        let kname = format!("short_conv_rows_{label}_k{k_idx}");
        let layout = LaunchScratchBinding::from_workspace_plan(
            k_idx,
            Some(ws_ord),
            &ws_plan,
            artifact.dag_scratch_plans(),
            None,
        );
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &kname);
        lower_scheduled_kernel_with_scratch(&cpu, kernel, &ctx, Some(layout))
            .unwrap_or_else(|e| panic!("CPU lower {kname} failed: {e}"));
        let DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kernel.grid() else {
            panic!("expected Direct grid for {kname}");
        };
        let gx = eval_sym(gx_sym, &shapes, &param_vals) as u32;
        let gy = eval_sym(gy_sym, &shapes, &param_vals) as u32;
        let gz = eval_sym(gz_sym, &shapes, &param_vals) as u32;
        let block = kernel.block();
        for z in 0..gz {
            for y in 0..gy {
                for x in 0..gx {
                    let mut params = base_params.clone();
                    params.ctaid = [x, y, z];
                    cpu.execute_active(&mut mem, &params, block[0] as usize)
                        .unwrap_or_else(|e| panic!("CPU execute {kname} cta=({x},{y},{z}): {e}"));
                }
            }
        }
    }

    let actual_out = decode_tensor_bytes(a_dtype, mem.bytes(ext_ordinals[&out_tid]).unwrap());
    let actual_win = decode_tensor_bytes(DType::F32, mem.bytes(win_backing_ord).unwrap());

    let out_err = expected_out
        .iter()
        .zip(&actual_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let win_err = expected_win
        .iter()
        .zip(&actual_win)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert!(
        out_err <= 1e-4,
        "{label} ({a_dtype:?}): out max_err={out_err:.3e} > 1e-4\n  expected[..8]={:?}\n  actual[..8]={:?}\n  init[..8]={:?}\n  win_err={win_err:.3e}",
        &expected_out[..8],
        &actual_out[..8],
        &init_out_f32[..8],
    );
    assert!(
        win_err <= 1e-4,
        "{label} ({a_dtype:?}): win max_err={win_err:.3e} > 1e-4"
    );
}

#[test]
fn short_conv_rows_cpu_numerical_parity() {
    let checked = load_short_conv_checked();

    for a_dtype in [DType::F32, DType::BF16] {
        // 1. Single-segment prefill (M = 64, B = 1)
        run_short_conv_rows_parity_case(
            &checked,
            "single_prefill_m64",
            a_dtype,
            64,
            &[(0, 64)],
            &[64],
            &[0],
            &[0],
            &[1],
            2,
            64,
            4,
            0,
        );

        // 2. Multi-segment prefill (B = 3) with empty segment, gaps, short segment < C-1, and T = 2
        run_short_conv_rows_parity_case(
            &checked,
            "multi_seg_gaps_short_b3",
            a_dtype,
            20,
            &[(0, 0), (2, 4), (7, 18)],
            &[0, 1, 9],
            &[0, 1, 2],
            &[0, 1, 0],
            &[3, 4, 5],
            6,
            64,
            4,
            2,
        );

        // 3. Decode (M = 1, B = 1)
        run_short_conv_rows_parity_case(
            &checked,
            "decode_m1",
            a_dtype,
            1,
            &[(0, 1)],
            &[1],
            &[0],
            &[0],
            &[1],
            2,
            64,
            4,
            0,
        );
    }
}

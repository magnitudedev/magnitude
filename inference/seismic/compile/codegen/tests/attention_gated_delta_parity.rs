//! End-to-end CPU numerical-oracle parity tests for Seismic:
//! 1. `attention_kv` with non-identity QK-RMSNorm + nonzero 3-axis M-RoPE partial rotary +
//!    interleaved output gate + KV history append (`max_abs_err < 1e-4` on BOTH `out` and
//!    appended `history_k`).
//! 2. `gated_delta` with causal depthwise conv + tape replay + multi-step `[W, W]` Householder
//!    matrix state (prefix + taped suffix) + RMSNorm + SiLU gate (`max_abs_err < 1e-4` on
//!    `out`, published `delta` `[W, W]` state, `tape`, and `window`).

use std::collections::HashMap;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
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
    HostNode, MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits,
    StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    plan_program_scratch_workspace, CompiledArtifact,
    OnlineSoftmaxExpBase, OnlineSoftmaxSplitRole, ScheduleProgramOptions, StepNode,
};

fn computations_src(file: &str) -> String {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir
        .join("../../../engine/kernels/computations")
        .join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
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

fn compile_cpu(
    file: &str,
    entry_name: &str,
    bindings: StagedBindings,
) -> (
    LiftedKernelEntry,
    HashMap<seismic_lang::ids::ParameterId, String>,
    Vec<String>,
    LoopProgram,
    std::sync::Arc<CompiledArtifact>,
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
    .unwrap_or_else(|e| panic!("monomorphize {entry_name}: {e:?}"));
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
    let lifted = lift_monomorphized_entry(&mono)
        .unwrap_or_else(|e| panic!("lift {entry_name}: {e:?}"));
    verify_computation(&lifted.program)
        .unwrap_or_else(|e| panic!("verify {entry_name}: {e:?}"));
    let (target, caps) = target_cpu();
    let opts = ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
        .unwrap_or_else(|e| panic!("schedule {entry_name} on CPU: {e}"));
    (lifted, param_names, dim_names, lowered.program, artifact)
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

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn i32_to_bytes(v: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u32_to_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u64_to_bytes(v: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pack_range(start: u32, end: u32) -> u64 {
    (u64::from(end) << 32) | u64::from(start)
}

fn execute_artifact_cpu_named(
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
    let mut known_param_vids: std::collections::HashSet<ValId> = std::collections::HashSet::new();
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
    // Bind declared symbolic dimension params (`dim M, dim P, ...`) in declaration order.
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
        let Some(name) = param_names.get(pid) else {
            continue;
        };
        tid_to_name.insert(*tid, name.clone());
    }
    // Map multi-plane auxiliary planes (e.g. `history_k_coeffs`, `history_v_coeffs`) that
    // immediately follow their primary tensor in `lifted.program.views`.
    {
        let primary_tids: std::collections::HashSet<TensorId> =
            lifted.param_tensors.values().copied().collect();
        let mut last_primary_name: Option<String> = None;
        for v in &lifted.program.views {
            if let seismic_loop_ir::compute::ViewDecl::Physical { id, role, .. } = v {
                if primary_tids.contains(id) {
                    last_primary_name = tid_to_name.get(id).cloned();
                } else if *role != seismic_loop_ir::TensorRole::Scratch {
                    if let Some(ref pname) = last_primary_name {
                        tid_to_name.insert(*id, format!("{pname}_coeffs"));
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
            RegionParam::Scalar(vid, _dt) => {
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
        if decl.view.slab.is_some() {
            let slab_rows = concrete_extents
                .get(&(decl.id, 0))
                .copied()
                .unwrap_or(1)
                .max(1);
            let w = *ctx
                .abi
                .slab_rows_words
                .entry(decl.id)
                .or_insert_with(|| {
                    let cur = word;
                    word += 1;
                    cur
                });
            word = word.max(w + 1);
            u32_params.insert(w, slab_rows as u32);
            u64_params.insert(w, slab_rows as u64);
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
    mem.set_bytes(workspace_ord, vec![0u8; 4 * 1024 * 1024]);

    let mut next_backing_ord = workspace_ord + 1;
    let mut name_to_data_ord: HashMap<String, usize> = name_to_ord.clone();
    for (name, buf, _) in named_tensors {
        if let Some(&ord) = name_to_ord.get(*name) {
            let is_slab = program.tensors[ord].view.slab.is_some();
            if is_slab {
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
    let scratch_decls: Vec<_> = program
        .tensors
        .iter()
        .filter(|d| d.role == seismic_loop_ir::TensorRole::Scratch)
        .collect();
    fn collect_stmt_tensors(
        stmt: &seismic_loop_ir::Stmt,
        out: &mut std::collections::HashSet<TensorId>,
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
    let kernel_refs: Vec<(
        std::collections::HashSet<ValId>,
        std::collections::HashSet<TensorId>,
    )> = kernels
        .iter()
        .map(|k| {
            let mut tids = std::collections::HashSet::new();
            for node in &k.graph().nodes {
                match &node.kind {
                    seismic_schedule::ScheduledNodeKind::ExactOrderedParallelOut { .. }
                    | seismic_schedule::ScheduledNodeKind::PartitionedReduce { .. }
                    | seismic_schedule::ScheduledNodeKind::ChunkedWy { .. }
                    | seismic_schedule::ScheduledNodeKind::Contract { .. } => {
                        for sid in node.statement_ids() {
                            if let Some(st) = ctx.index.source_stmts().get(sid) {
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
            (std::collections::HashSet::new(), tids)
        })
        .collect();
    let ws_plan = plan_program_scratch_workspace(
        program,
        artifact.dag_scratch_plans(),
        &kernels,
        &scratch_decls,
        &std::collections::HashSet::new(),
        &kernel_refs,
    )
    .ok();
    if let Some(ref ws) = ws_plan {
        for alloc in &ws.intra_stage_allocations {
            ctx.abi.tensor_ordinals.insert(alloc.tensor, workspace_ord);
        }
    }

    let mut launch_idx = 0usize;
    for node in artifact.step_graph().nodes() {
        let StepNode::Kernel(kernel) = node else {
            continue;
        };
        let scratch_layout = if let Some(ref ws) = ws_plan {
            Some(LaunchScratchBinding::from_workspace_plan(
                launch_idx,
                Some(workspace_ord),
                ws,
                artifact.dag_scratch_plans(),
                None,
            ))
        } else {
            artifact.dag_scratch_plan().map(|sp| {
                LaunchScratchBinding::from_dag_plan(
                    launch_idx,
                    Some(workspace_ord),
                    sp,
                    None,
                    None,
                )
            })
        };
        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("parity_k{launch_idx}"));
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, scratch_layout)
            .unwrap_or_else(|e| panic!("lower CPU kernel {launch_idx}: {e:?}"));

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
                            .unwrap_or_else(|e| panic!("execute CPU kernel {launch_idx}: {e}"));
                        tid += 4;
                    }
                }
            }
        }
        launch_idx += 1;
    }

    name_to_data_ord
        .into_iter()
        .map(|(n, ord)| (n, mem.bytes(ord).unwrap().to_vec()))
        .collect()
}

/// Pure-Rust reference oracle for `prepare_head` (RMSNorm + partial M-RoPE HalfSplit Leading).
fn ref_prepare_head_half_split_leading(
    raw: &[f32],
    norm: Option<&[f32]>,
    coord: &[i32; 4],
    comps: &[i32],
    freqs: &[f32],
    amps: &[f32],
    eps: f32,
) -> Vec<f32> {
    let w = raw.len();
    let p = freqs.len();
    let mut out = raw.to_vec();
    if let Some(nw) = norm {
        let sq: f32 = out.iter().map(|&x| x * x).sum();
        let inv = 1.0 / (sq / (w as f32) + eps).sqrt();
        for c in 0..w {
            out[c] = out[c] * inv * nw[c];
        }
    }
    let normed = out.clone();
    for pair in 0..p {
        let angle = (coord[comps[pair] as usize] as f32) * freqs[pair];
        let c_val = angle.cos() * amps[pair];
        let s_val = angle.sin() * amps[pair];
        let lo = pair;
        let hi = pair + p;
        out[lo] = normed[lo] * c_val - normed[hi] * s_val;
        out[hi] = normed[hi] * c_val + normed[lo] * s_val;
    }
    out
}

#[test]
fn attention_kv_qk_rmsnorm_mrope_cpu_parity() {
    let f32_r = registry::representation("f32").expect("f32 repr");
    let mut b = StagedBindings::default();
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
    b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0, // Sigmoid
        },
    );
    b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(true));
    b.reprs.insert("A".into(), f32_r);
    b.reprs.insert("K".into(), f32_r);
    b.reprs.insert("V".into(), f32_r);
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

    let (lifted, param_names, dim_names, loop_prog, artifact) =
        compile_cpu("attention.seismic", "attention_kv", b);

    let m = 2usize;
    let t = 6usize;
    let kv = 2usize;
    let g = 2usize;
    let p = 8usize;
    let s = 16usize;
    let w = 2 * p + s; // 32
    let i_gate = w; // 32 interleaved gate
    let r_spans = 1usize;
    let eps = 1e-6f32;
    let scale = 1.0f32 / (w as f32).sqrt();

    // Deterministic non-trivial inputs.
    let mut q = vec![0.0f32; m * kv * g * (w + i_gate)];
    for (idx, v) in q.iter_mut().enumerate() {
        *v = (((idx * 37 + 11) % 97) as f32 - 48.0) * 0.04;
    }
    let mut fresh_k = vec![0.0f32; m * kv * w];
    for (idx, v) in fresh_k.iter_mut().enumerate() {
        *v = (((idx * 29 + 7) % 89) as f32 - 44.0) * 0.05;
    }
    let mut fresh_v = vec![0.0f32; m * kv * w];
    for (idx, v) in fresh_v.iter_mut().enumerate() {
        *v = (((idx * 41 + 13) % 83) as f32 - 41.0) * 0.03;
    }
    // Distinct non-identity QK-RMSNorm weights.
    let query_norm: Vec<f32> = (0..w).map(|c| 0.75 + 0.03 * (c as f32)).collect();
    let key_norm: Vec<f32> = (0..w).map(|c| 1.25 - 0.02 * (c as f32)).collect();

    // Non-zero 3-axis M-RoPE components, frequencies, amplitudes, coordinates.
    let rotary_components: Vec<i32> = (0..p).map(|pair| (pair % 3) as i32).collect();
    let rotary_frequencies: Vec<f32> = (0..p)
        .map(|pair| 10000.0f32.powf(-(pair as f32) / (p as f32)))
        .collect();
    let rotary_amplitudes: Vec<f32> = (0..p).map(|pair| 0.9 + 0.02 * (pair as f32)).collect();
    let coordinates: Vec<i32> = vec![
        5, 2, 7, 0, // row 0 (3-axis M-RoPE coords!)
        9, 4, 3, 0, // row 1
    ];

    // Pre-populated history rows 0..3; rows 3 and 4 will be appended from fresh_k/fresh_v.
    let mut history_k = vec![0.0f32; t * kv * w];
    let mut history_v = vec![0.0f32; t * kv * w];
    for row in 0..3 {
        for kh in 0..kv {
            for c in 0..w {
                let idx = (row * kv + kh) * w + c;
                history_k[idx] = (((idx * 19 + 5) % 71) as f32 - 35.0) * 0.04;
                history_v[idx] = (((idx * 23 + 3) % 67) as f32 - 33.0) * 0.04;
            }
        }
    }

    let destinations: Vec<i32> = vec![3, 4];
    let visible: Vec<u64> = vec![pack_range(0, 4), pack_range(0, 5)];
    let fresh: Vec<u64> = vec![pack_range(0, 0), pack_range(0, 0)];
    let out_init = vec![0.0f32; m * kv * g * w];

    let results = execute_artifact_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &loop_prog,
        &artifact,
        &[
            ("q", f32_to_bytes(&q), vec![m, kv, g, w + i_gate]),
            ("fresh_k", f32_to_bytes(&fresh_k), vec![m, kv, w]),
            ("fresh_v", f32_to_bytes(&fresh_v), vec![m, kv, w]),
            ("query_norm", f32_to_bytes(&query_norm), vec![w]),
            ("key_norm", f32_to_bytes(&key_norm), vec![w]),
            (
                "rotary_components",
                i32_to_bytes(&rotary_components),
                vec![p],
            ),
            (
                "rotary_frequencies",
                f32_to_bytes(&rotary_frequencies),
                vec![p],
            ),
            (
                "rotary_amplitudes",
                f32_to_bytes(&rotary_amplitudes),
                vec![p],
            ),
            ("coordinates", i32_to_bytes(&coordinates), vec![m, 4]),
            ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
            ("fresh", u64_to_bytes(&fresh), vec![m]),
            ("destinations", i32_to_bytes(&destinations), vec![m]),
            ("history_k", f32_to_bytes(&history_k), vec![t, kv, w]),
            ("history_v", f32_to_bytes(&history_v), vec![t, kv, w]),
            ("out", f32_to_bytes(&out_init), vec![m, kv, g, w]),
        ],
        &[
            ("M", m as i64),
            ("T", t as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("P", p as i64),
            ("S", s as i64),
            ("I", i_gate as i64),
            ("U", 1),
            ("R", r_spans as i64),
            ("B", 1),
            ("KS", 1),
            ("TS", 1),
            ("slab_rows", t as i64),
            ("selected_slab_rows", 1),
            ("block_rows", 16),
            ("block", 0), ("element", 0), ("rounding_scale", 0),
        ],
        &[("amax_floor", 0.0f32), ("eps", eps), ("scale", scale)],
    );

    // Independent pure-Rust reference oracle.
    let mut ref_hist_k = history_k.clone();
    let mut ref_hist_v = history_v.clone();
    for row in 0..m {
        let dst = destinations[row] as usize;
        let coord = [
            coordinates[row * 4],
            coordinates[row * 4 + 1],
            coordinates[row * 4 + 2],
            coordinates[row * 4 + 3],
        ];
        for kh in 0..kv {
            let fk = &fresh_k[(row * kv + kh) * w..][..w];
            let k_prep = ref_prepare_head_half_split_leading(
                fk,
                Some(&key_norm),
                &coord,
                &rotary_components,
                &rotary_frequencies,
                &rotary_amplitudes,
                eps,
            );
            ref_hist_k[(dst * kv + kh) * w..][..w].copy_from_slice(&k_prep);
            let fv = &fresh_v[(row * kv + kh) * w..][..w];
            ref_hist_v[(dst * kv + kh) * w..][..w].copy_from_slice(fv);
        }
    }

    let mut ref_out = vec![0.0f32; m * kv * g * w];
    for row in 0..m {
        let coord = [
            coordinates[row * 4],
            coordinates[row * 4 + 1],
            coordinates[row * 4 + 2],
            coordinates[row * 4 + 3],
        ];
        let vis_end = (visible[row] >> 32) as usize;
        for kh in 0..kv {
            for gh in 0..g {
                let q_base = ((row * kv + kh) * g + gh) * (w + i_gate);
                let qh = ref_prepare_head_half_split_leading(
                    &q[q_base..q_base + w],
                    Some(&query_norm),
                    &coord,
                    &rotary_components,
                    &rotary_frequencies,
                    &rotary_amplitudes,
                    eps,
                );
                let mut scores = Vec::with_capacity(vis_end);
                for kt in 0..vis_end {
                    let k_row = &ref_hist_k[(kt * kv + kh) * w..][..w];
                    let dot: f32 = qh.iter().zip(k_row.iter()).map(|(a, b)| a * b).sum();
                    scores.push(dot * scale);
                }
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let denom: f32 = weights.iter().sum();
                let out_base = ((row * kv + kh) * g + gh) * w;
                for c in 0..w {
                    let mut acc = 0.0f32;
                    for kt in 0..vis_end {
                        acc += weights[kt] * ref_hist_v[(kt * kv + kh) * w + c];
                    }
                    let attended = acc / denom.max(1e-30);
                    let gv = q[q_base + w + c];
                    let gated = attended / (1.0 + (-gv).exp());
                    ref_out[out_base + c] = gated;
                }
            }
        }
    }

    let actual_hist_k = bytes_to_f32(&results["history_k"]);
    let actual_out = bytes_to_f32(&results["out"]);

    let max_k_err = actual_hist_k
        .iter()
        .zip(ref_hist_k.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_out_err = actual_out
        .iter()
        .zip(ref_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    eprintln!(
        "[attention_kv CPU parity] max_abs_err(history_k) = {max_k_err:.3e}, max_abs_err(out) = {max_out_err:.3e}"
    );
    assert!(
        max_k_err < 1e-4,
        "attention_kv appended history_k diverged: max_abs_err={max_k_err}"
    );
    assert!(
        max_out_err < 1e-4,
        "attention_kv out diverged: max_abs_err={max_out_err}"
    );
}

#[test]
fn attention_kv_mixed_visible_and_fresh_with_absent_destination_cpu_parity() {
    let f32_r = registry::representation("f32").expect("f32 repr");
    let mut b = StagedBindings::default();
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
    b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0, // Sigmoid
        },
    );
    b.consts.insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    b.reprs.insert("A".into(), f32_r);
    b.reprs.insert("K".into(), f32_r);
    b.reprs.insert("V".into(), f32_r);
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

    let (lifted, param_names, dim_names, loop_prog, artifact) =
        compile_cpu("attention.seismic", "attention_kv", b);

    let m = 3usize;
    let t = 6usize;
    let kv = 2usize;
    let g = 2usize;
    let p = 8usize;
    let s = 16usize;
    let w = 2 * p + s; // 32
    let r_spans = 2usize;
    let eps = 1e-6f32;
    let scale = 1.0f32 / (w as f32).sqrt();

    let mut q = vec![0.0f32; m * kv * g * w];
    for (idx, v) in q.iter_mut().enumerate() {
        *v = (((idx * 31 + 5) % 89) as f32 - 44.0) * 0.04;
    }
    let mut fresh_k = vec![0.0f32; m * kv * w];
    for (idx, v) in fresh_k.iter_mut().enumerate() {
        *v = (((idx * 23 + 9) % 83) as f32 - 41.0) * 0.05;
    }
    let mut fresh_v = vec![0.0f32; m * kv * w];
    for (idx, v) in fresh_v.iter_mut().enumerate() {
        *v = (((idx * 43 + 3) % 79) as f32 - 39.0) * 0.03;
    }
    let query_norm: Vec<f32> = (0..w).map(|c| 0.8 + 0.025 * (c as f32)).collect();
    let key_norm: Vec<f32> = (0..w).map(|c| 1.15 - 0.015 * (c as f32)).collect();
    let rotary_components: Vec<i32> = (0..p).map(|pair| (pair % 3) as i32).collect();
    let rotary_frequencies: Vec<f32> = (0..p)
        .map(|pair| 10000.0f32.powf(-(pair as f32) / (p as f32)))
        .collect();
    let rotary_amplitudes: Vec<f32> = (0..p).map(|pair| 0.85 + 0.03 * (pair as f32)).collect();
    let coordinates: Vec<i32> = vec![
        4, 1, 6, 0, // row 0 (dst = 3)
        7, 3, 2, 0, // row 1 (dst = None / -1!)
        11, 5, 9, 0, // row 2 (dst = 5)
    ];

    // Pre-populated history rows 0..6 (sentinel values in rows 3, 4, 5 to verify exact writes).
    let mut history_k = vec![0.0f32; t * kv * w];
    let mut history_v = vec![0.0f32; t * kv * w];
    for row in 0..t {
        for kh in 0..kv {
            for c in 0..w {
                let idx = (row * kv + kh) * w + c;
                history_k[idx] = (((idx * 17 + 7) % 73) as f32 - 36.0) * 0.04;
                history_v[idx] = (((idx * 29 + 11) % 61) as f32 - 30.0) * 0.04;
            }
        }
    }

    // Row 1 has NO destination (u32::MAX / -1), yet fresh[1] = 0..2 and fresh[2] = 0..3 attend to it!
    // Visible spans include a non-zero start [1, 3) and an empty span [0, 0).
    let destinations: Vec<i32> = vec![3, -1, 5];
    let visible: Vec<u64> = vec![
        pack_range(0, 1),
        pack_range(1, 3),
        pack_range(1, 3),
        pack_range(0, 0),
        pack_range(0, 2),
        pack_range(2, 3),
    ];
    let fresh: Vec<u64> = vec![pack_range(0, 1), pack_range(0, 2), pack_range(0, 3)];
    let out_init = vec![0.0f32; m * kv * g * w];

    let results = execute_artifact_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &loop_prog,
        &artifact,
        &[
            ("q", f32_to_bytes(&q), vec![m, kv, g, w]),
            ("fresh_k", f32_to_bytes(&fresh_k), vec![m, kv, w]),
            ("fresh_v", f32_to_bytes(&fresh_v), vec![m, kv, w]),
            ("query_norm", f32_to_bytes(&query_norm), vec![w]),
            ("key_norm", f32_to_bytes(&key_norm), vec![w]),
            (
                "rotary_components",
                i32_to_bytes(&rotary_components),
                vec![p],
            ),
            (
                "rotary_frequencies",
                f32_to_bytes(&rotary_frequencies),
                vec![p],
            ),
            (
                "rotary_amplitudes",
                f32_to_bytes(&rotary_amplitudes),
                vec![p],
            ),
            ("coordinates", i32_to_bytes(&coordinates), vec![m, 4]),
            ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
            ("fresh", u64_to_bytes(&fresh), vec![m]),
            ("destinations", i32_to_bytes(&destinations), vec![m]),
            ("history_k", f32_to_bytes(&history_k), vec![t, kv, w]),
            ("history_v", f32_to_bytes(&history_v), vec![t, kv, w]),
            ("out", f32_to_bytes(&out_init), vec![m, kv, g, w]),
        ],
        &[
            ("M", m as i64),
            ("T", t as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("P", p as i64),
            ("S", s as i64),
            ("I", 0),
            ("U", 1),
            ("R", r_spans as i64),
            ("B", 1),
            ("KS", 1),
            ("TS", 1),
            ("slab_rows", t as i64),
            ("selected_slab_rows", 1),
            ("block_rows", 16),
            ("block", 0), ("element", 0), ("rounding_scale", 0),
        ],
        &[("amax_floor", 0.0f32), ("eps", eps), ("scale", scale)],
    );

    // Independent pure-Rust reference oracle.
    let mut ref_prep_k = vec![0.0f32; m * kv * w];
    let mut ref_hist_k = history_k.clone();
    let mut ref_hist_v = history_v.clone();
    for row in 0..m {
        let coord = [
            coordinates[row * 4],
            coordinates[row * 4 + 1],
            coordinates[row * 4 + 2],
            coordinates[row * 4 + 3],
        ];
        for kh in 0..kv {
            let src_off = (row * kv + kh) * w;
            let pk = ref_prepare_head_half_split_leading(
                &fresh_k[src_off..src_off + w],
                Some(&key_norm),
                &coord,
                &rotary_components,
                &rotary_frequencies,
                &rotary_amplitudes,
                eps,
            );
            ref_prep_k[src_off..src_off + w].copy_from_slice(&pk);
            if destinations[row] >= 0 {
                let dst_off = ((destinations[row] as usize) * kv + kh) * w;
                ref_hist_k[dst_off..dst_off + w].copy_from_slice(&pk);
                ref_hist_v[dst_off..dst_off + w]
                    .copy_from_slice(&fresh_v[src_off..src_off + w]);
            }
        }
    }

    let mut ref_out = vec![0.0f32; m * kv * g * w];
    let vis_spans: Vec<Vec<(usize, usize)>> = vec![
        vec![(0, 1), (1, 3)],
        vec![(1, 3), (0, 0)],
        vec![(0, 2), (2, 3)],
    ];
    let fresh_spans: Vec<(usize, usize)> = vec![(0, 1), (0, 2), (0, 3)];
    for row in 0..m {
        let coord = [
            coordinates[row * 4],
            coordinates[row * 4 + 1],
            coordinates[row * 4 + 2],
            coordinates[row * 4 + 3],
        ];
        for kh in 0..kv {
            for gh in 0..g {
                let q_off = ((row * kv + kh) * g + gh) * w;
                let qh = ref_prepare_head_half_split_leading(
                    &q[q_off..q_off + w],
                    Some(&query_norm),
                    &coord,
                    &rotary_components,
                    &rotary_frequencies,
                    &rotary_amplitudes,
                    eps,
                );
                let mut scores = Vec::new();
                let mut vals: Vec<&[f32]> = Vec::new();
                for &(vs, ve) in &vis_spans[row] {
                    for tk in vs..ve {
                        let k_off = (tk * kv + kh) * w;
                        let dot: f32 = (0..w).map(|c| qh[c] * ref_hist_k[k_off + c]).sum();
                        scores.push(dot * scale);
                        vals.push(&ref_hist_v[k_off..k_off + w]);
                    }
                }
                let (fs, fe) = fresh_spans[row];
                for fk in fs..fe {
                    let k_off = (fk * kv + kh) * w;
                    let dot: f32 = (0..w).map(|c| qh[c] * ref_prep_k[k_off + c]).sum();
                    scores.push(dot * scale);
                    vals.push(&fresh_v[k_off..k_off + w]);
                }
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for c in 0..w {
                    let acc: f32 = exps
                        .iter()
                        .zip(vals.iter())
                        .map(|(&e, v)| e * v[c])
                        .sum();
                    ref_out[q_off + c] = acc / denom.max(1e-30);
                }
            }
        }
    }

    let got_hist_k = bytes_to_f32(&results["history_k"]);
    let got_hist_v = bytes_to_f32(&results["history_v"]);
    let got_out = bytes_to_f32(&results["out"]);
    let max_k_err = got_hist_k
        .iter()
        .zip(ref_hist_k.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_v_err = got_hist_v
        .iter()
        .zip(ref_hist_v.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_out_err = got_out
        .iter()
        .zip(ref_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[attention_kv mixed visible+fresh absent-dst parity] max_err(hist_k)={max_k_err:.3e}, max_err(hist_v)={max_v_err:.3e}, max_err(out)={max_out_err:.3e}"
    );
    assert!(
        max_k_err < 1e-4,
        "mixed visible+fresh history_k diverged: {max_k_err}"
    );
    assert!(
        max_v_err < 1e-4,
        "mixed visible+fresh history_v diverged: {max_v_err}"
    );
    assert!(
        max_out_err < 1e-4,
        "mixed visible+fresh out diverged: {max_out_err}"
    );
}

fn ref_f32_to_f16_bits(v: f32) -> u16 {
    // Exact IEEE-754 binary32 -> binary16 round-to-nearest-even.
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let full = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let rounded = (full + ((1u32 << (shift - 1)) - 1) + ((full >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }
    let h_exp = ((unbiased + 15) as u32) << 10;
    let round_bit = 0x1000u32;
    let lsb = (mant >> 13) & 1;
    let rounded_mant = mant + (round_bit - 1) + lsb;
    let h_val = h_exp + (rounded_mant >> 13);
    sign | (h_val as u16)
}

fn ref_f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

/// Independent pure-Rust reference encoder+decoder for AffineK8 (`code_bits=8`) / AffineV4 (`code_bits=4`).
/// Returns `(packed_u32_words, coeff_f16_bits, dequantized_f32_values)`.
fn ref_affine_kv_pack_and_dequant(
    vals: &[f32],
    group: usize,
    code_bits: u32,
) -> (Vec<u32>, Vec<u16>, Vec<f32>) {
    let elems_per_word = (32 / code_bits) as usize;
    let max_code = (1u32 << code_bits) - 1;
    let max_code_f = max_code as f32;
    let num_groups = vals.len() / group;
    let words_per_group = group / elems_per_word;
    let mut words = Vec::with_capacity(num_groups * words_per_group);
    let mut coeffs = Vec::with_capacity(num_groups * 2);
    let mut dequant = Vec::with_capacity(vals.len());

    for g in 0..num_groups {
        let slice = &vals[g * group..(g + 1) * group];
        let lo = slice.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scale_h = ref_f32_to_f16_bits((hi - lo) * (1.0f32 / max_code_f));
        let bias_h = ref_f32_to_f16_bits(lo);
        coeffs.push(scale_h);
        coeffs.push(bias_h);
        let scale = ref_f16_bits_to_f32(scale_h);
        let bias = ref_f16_bits_to_f32(bias_h);
        let inv = if scale > 0.0 { 1.0f32 / scale } else { 0.0f32 };
        for w in 0..words_per_group {
            let mut packed = 0u32;
            for b in 0..elems_per_word {
                let x = slice[w * elems_per_word + b];
                let q = ((x - bias) * inv).round_ties_even().clamp(0.0, max_code_f);
                let q_u32 = q as u32;
                packed |= q_u32 << ((b as u32) * code_bits);
                dequant.push(q.mul_add(scale, bias));
            }
            words.push(packed);
        }
    }
    (words, coeffs, dequant)
}

#[test]
fn attention_kv_k8v4_mixed_visible_and_fresh_absent_dst_cpu_parity() {
    let f32_r = registry::representation("f32").expect("f32 repr");
    let k8_r = registry::representation("AffineK8").expect("AffineK8 repr");
    let v4_r = registry::representation("AffineV4").expect("AffineV4 repr");
    let mut b = StagedBindings::default();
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
    b.reprs.insert("A".into(), f32_r);
    b.reprs.insert("K".into(), k8_r);
    b.reprs.insert("V".into(), v4_r);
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

    let (lifted, param_names, dim_names, loop_prog, artifact) =
        compile_cpu("attention.seismic", "attention_kv", b);

    let m = 2usize;
    let t = 4usize;
    let kv = 1usize;
    let g = 2usize;
    let p = 8usize;
    let s = 16usize;
    let w = 2 * p + s; // 32 (1 AffineK8/AffineV4 group)
    let r_spans = 1usize;
    let eps = 1e-6f32;
    let scale = 1.0f32 / (w as f32).sqrt();

    // Non-representable inputs (wide dynamic range so AffineV4 4-bit quantization is visibly lossy,
    // catching any mismatch if fresh V bypassed AffineV4 codec round-tripping!).
    let q: Vec<f32> = (0..m * kv * g * w)
        .map(|i| (((i * 29 + 3) % 71) as f32 - 35.0) * 0.05)
        .collect();
    let fresh_k: Vec<f32> = (0..m * kv * w)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.13)
        .collect();
    let fresh_v: Vec<f32> = (0..m * kv * w)
        .map(|i| {
            let row = i / w;
            let lane = i % w;
            if row == 0 {
                // Astra's exact non-idempotent V4 counterexample on row 0 (dst = 2):
                // single-pass encode gives f16 bias=1.0, scale=6.6637993e-5, codes=[7,12,15,...],
                // whereas double-encode (encode(decode(encode(x)))) corrupts scale to 3.5524368e-5
                // and codes to [13,15,15,...]!
                match lane {
                    0 => 1.00048f32,
                    1 => 1.0008f32,
                    2 => 1.00148f32,
                    _ => 1.0008f32,
                }
            } else {
                // Row 1 (dst = None / -1): outlier + fine values so 4-bit V4 quantization
                // visibly differs from unquantized f32!
                if lane == 0 {
                    7.31
                } else if lane == 1 {
                    -6.89
                } else {
                    (((i * 19 + 7) % 53) as f32 - 26.0) * 0.073
                }
            }
        })
        .collect();
    let query_norm: Vec<f32> = (0..w).map(|c| 0.9 + 0.01 * (c as f32)).collect();
    let key_norm: Vec<f32> = (0..w).map(|c| 1.1 - 0.01 * (c as f32)).collect();
    let rotary_components: Vec<i32> = (0..p).map(|pair| (pair % 3) as i32).collect();
    let rotary_frequencies: Vec<f32> = (0..p)
        .map(|pair| 10000.0f32.powf(-(pair as f32) / (p as f32)))
        .collect();
    let rotary_amplitudes: Vec<f32> = (0..p).map(|pair| 0.9 + 0.02 * (pair as f32)).collect();
    let coordinates: Vec<i32> = vec![
        3, 1, 5, 0, // row 0 (dst = 2)
        8, 2, 4, 0, // row 1 (dst = None / -1!)
    ];

    // Pre-populate cached history rows 0..2 using the reference AffineK8 / AffineV4 packer.
    let k_words_per_head = w / 4; // 8 u32 words per 32-elem K8 group
    let v_words_per_head = w / 8; // 4 u32 words per 32-elem V4 group
    let coeffs_per_head = 2usize; // [scale, bias] f16 per 32-elem group
    let mut hist_k_codes = vec![0u32; t * kv * k_words_per_head];
    let mut hist_k_coeffs = vec![0u16; t * kv * coeffs_per_head];
    let mut hist_v_codes = vec![0u32; t * kv * v_words_per_head];
    let mut hist_v_coeffs = vec![0u16; t * kv * coeffs_per_head];
    let mut ref_cached_k_f32 = vec![0.0f32; t * kv * w];
    let mut ref_cached_v_f32 = vec![0.0f32; t * kv * w];
    for row in 0..2 {
        let raw_k: Vec<f32> = (0..w)
            .map(|c| (((row * 53 + c * 17 + 5) % 67) as f32 - 33.0) * 0.09)
            .collect();
        let raw_v: Vec<f32> = (0..w)
            .map(|c| (((row * 41 + c * 23 + 9) % 61) as f32 - 30.0) * 0.11)
            .collect();
        let (kw, kc, kd) = ref_affine_kv_pack_and_dequant(&raw_k, 32, 8);
        let (vw, vc, vd) = ref_affine_kv_pack_and_dequant(&raw_v, 32, 4);
        hist_k_codes[row * k_words_per_head..(row + 1) * k_words_per_head].copy_from_slice(&kw);
        hist_k_coeffs[row * coeffs_per_head..(row + 1) * coeffs_per_head].copy_from_slice(&kc);
        hist_v_codes[row * v_words_per_head..(row + 1) * v_words_per_head].copy_from_slice(&vw);
        hist_v_coeffs[row * coeffs_per_head..(row + 1) * coeffs_per_head].copy_from_slice(&vc);
        ref_cached_k_f32[row * w..(row + 1) * w].copy_from_slice(&kd);
        ref_cached_v_f32[row * w..(row + 1) * w].copy_from_slice(&vd);
    }

    // Row 0 appends to dst=2; Row 1 has NO destination (-1), yet fresh[1]=0..2 attends to row 1!
    let destinations: Vec<i32> = vec![2, -1];
    let visible: Vec<u64> = vec![pack_range(0, 2), pack_range(0, 2)];
    let fresh: Vec<u64> = vec![pack_range(0, 1), pack_range(0, 2)];
    let out_init = vec![0.0f32; m * kv * g * w];

    let u32_to_bytes = |xs: &[u32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };
    let u16_to_bytes = |xs: &[u16]| -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 2);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };

    let results = execute_artifact_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &loop_prog,
        &artifact,
        &[
            ("q", f32_to_bytes(&q), vec![m, kv, g, w]),
            ("fresh_k", f32_to_bytes(&fresh_k), vec![m, kv, w]),
            ("fresh_v", f32_to_bytes(&fresh_v), vec![m, kv, w]),
            ("query_norm", f32_to_bytes(&query_norm), vec![w]),
            ("key_norm", f32_to_bytes(&key_norm), vec![w]),
            (
                "rotary_components",
                i32_to_bytes(&rotary_components),
                vec![p],
            ),
            (
                "rotary_frequencies",
                f32_to_bytes(&rotary_frequencies),
                vec![p],
            ),
            (
                "rotary_amplitudes",
                f32_to_bytes(&rotary_amplitudes),
                vec![p],
            ),
            ("coordinates", i32_to_bytes(&coordinates), vec![m, 4]),
            ("visible", u64_to_bytes(&visible), vec![m, r_spans]),
            ("fresh", u64_to_bytes(&fresh), vec![m]),
            ("destinations", i32_to_bytes(&destinations), vec![m]),
            (
                "history_k",
                u32_to_bytes(&hist_k_codes),
                vec![t, kv, k_words_per_head],
            ),
            (
                "history_k_coeffs",
                u16_to_bytes(&hist_k_coeffs),
                vec![t, kv, coeffs_per_head],
            ),
            (
                "history_v",
                u32_to_bytes(&hist_v_codes),
                vec![t, kv, v_words_per_head],
            ),
            (
                "history_v_coeffs",
                u16_to_bytes(&hist_v_coeffs),
                vec![t, kv, coeffs_per_head],
            ),
            ("out", f32_to_bytes(&out_init), vec![m, kv, g, w]),
        ],
        &[
            ("M", m as i64),
            ("T", t as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("P", p as i64),
            ("S", s as i64),
            ("I", 0),
            ("U", 1),
            ("R", r_spans as i64),
            ("B", 1),
            ("KS", 1),
            ("TS", 1),
            ("slab_rows", t as i64),
            ("selected_slab_rows", 1),
            ("block_rows", 16),
            ("block", 0), ("element", 0), ("rounding_scale", 0),
        ],
        &[("amax_floor", 0.0f32), ("eps", eps), ("scale", scale)],
    );

    // Independent pure-Rust oracle round-tripping BOTH cached and fresh through AffineK8/AffineV4!
    let mut ref_k_codes = hist_k_codes.clone();
    let mut ref_k_coeffs = hist_k_coeffs.clone();
    let mut ref_v_codes = hist_v_codes.clone();
    let mut ref_v_coeffs = hist_v_coeffs.clone();
    let mut ref_fresh_k_rt = vec![0.0f32; m * kv * w];
    let mut ref_fresh_v_rt = vec![0.0f32; m * kv * w];
    for row in 0..m {
        let coord = [
            coordinates[row * 4],
            coordinates[row * 4 + 1],
            coordinates[row * 4 + 2],
            coordinates[row * 4 + 3],
        ];
        let src_off = row * w;
        let pk = ref_prepare_head_half_split_leading(
            &fresh_k[src_off..src_off + w],
            Some(&key_norm),
            &coord,
            &rotary_components,
            &rotary_frequencies,
            &rotary_amplitudes,
            eps,
        );
        let (kw, kc, kd) = ref_affine_kv_pack_and_dequant(&pk, 32, 8);
        let (vw, vc, vd) = ref_affine_kv_pack_and_dequant(&fresh_v[src_off..src_off + w], 32, 4);
        ref_fresh_k_rt[src_off..src_off + w].copy_from_slice(&kd);
        ref_fresh_v_rt[src_off..src_off + w].copy_from_slice(&vd);
        if destinations[row] >= 0 {
            let dst = destinations[row] as usize;
            ref_k_codes[dst * k_words_per_head..(dst + 1) * k_words_per_head].copy_from_slice(&kw);
            ref_k_coeffs[dst * coeffs_per_head..(dst + 1) * coeffs_per_head].copy_from_slice(&kc);
            ref_v_codes[dst * v_words_per_head..(dst + 1) * v_words_per_head].copy_from_slice(&vw);
            ref_v_coeffs[dst * coeffs_per_head..(dst + 1) * coeffs_per_head].copy_from_slice(&vc);
        }
    }

    // 1. Verify published K8/V4 codes + coeffs planes match oracle (row 2 written, row 3 untouched)!
    let got_k_codes: Vec<u32> = results["history_k"]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let got_k_coeffs: Vec<u16> = results["history_k_coeffs"]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let got_v_codes: Vec<u32> = results["history_v"]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let got_v_coeffs: Vec<u16> = results["history_v_coeffs"]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(got_k_coeffs, ref_k_coeffs, "published K8 coeffs mismatch");
    assert_eq!(got_k_codes, ref_k_codes, "published K8 codes mismatch");
    assert_eq!(got_v_coeffs, ref_v_coeffs, "published V4 coeffs mismatch");
    assert_eq!(got_v_codes, ref_v_codes, "published V4 codes mismatch");

    // 2. Verify attention output matches AffineK8/AffineV4 round-tripped oracle!
    let mut ref_out = vec![0.0f32; m * kv * g * w];
    let mut ref_out_unquant_fresh = vec![0.0f32; m * kv * g * w];
    for row in 0..m {
        let coord = [
            coordinates[row * 4],
            coordinates[row * 4 + 1],
            coordinates[row * 4 + 2],
            coordinates[row * 4 + 3],
        ];
        for gh in 0..g {
            let q_off = (row * g + gh) * w;
            let qh = ref_prepare_head_half_split_leading(
                &q[q_off..q_off + w],
                Some(&query_norm),
                &coord,
                &rotary_components,
                &rotary_frequencies,
                &rotary_amplitudes,
                eps,
            );
            let mut scores = Vec::new();
            let mut vals_rt: Vec<&[f32]> = Vec::new();
            let mut vals_raw: Vec<&[f32]> = Vec::new();
            for tk in 0..2 {
                let dot: f32 = (0..w).map(|c| qh[c] * ref_cached_k_f32[tk * w + c]).sum();
                scores.push(dot * scale);
                vals_rt.push(&ref_cached_v_f32[tk * w..(tk + 1) * w]);
                vals_raw.push(&ref_cached_v_f32[tk * w..(tk + 1) * w]);
            }
            for fk in 0..(row + 1) {
                let dot: f32 = (0..w).map(|c| qh[c] * ref_fresh_k_rt[fk * w + c]).sum();
                scores.push(dot * scale);
                vals_rt.push(&ref_fresh_v_rt[fk * w..(fk + 1) * w]);
                vals_raw.push(&fresh_v[fk * w..(fk + 1) * w]);
            }
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let denom: f32 = exps.iter().sum();
            for c in 0..w {
                ref_out[q_off + c] = exps
                    .iter()
                    .zip(vals_rt.iter())
                    .map(|(&e, v)| e * v[c])
                    .sum::<f32>()
                    / denom.max(1e-30);
                ref_out_unquant_fresh[q_off + c] = exps
                    .iter()
                    .zip(vals_raw.iter())
                    .map(|(&e, v)| e * v[c])
                    .sum::<f32>()
                    / denom.max(1e-30);
            }
        }
    }

    let got_out = bytes_to_f32(&results["out"]);
    let max_out_err = got_out
        .iter()
        .zip(ref_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let raw_vs_rt_gap = ref_out
        .iter()
        .zip(ref_out_unquant_fresh.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[attention_kv K8V4 mixed visible+fresh absent-dst parity] max_err(out)={max_out_err:.3e}, unquant_gap={raw_vs_rt_gap:.3e}"
    );
    assert!(
        raw_vs_rt_gap > 1e-2,
        "test inputs must distinguish V4-quantized from unquantized fresh V (gap={raw_vs_rt_gap})"
    );
    assert!(
        max_out_err < 1e-4,
        "K8V4 mixed visible+fresh attention out diverged: {max_out_err}"
    );
}

#[test]
fn gated_delta_householder_matrix_state_tape_conv_cpu_parity() {
    let f32_r = registry::representation("f32").expect("f32 repr");
    let mut b = StagedBindings::default();
    b.consts.insert("GROUPED".into(), ConstValue::Bool(true));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0, // Silu
        },
    );
    b.reprs.insert("A".into(), f32_r);
    b.reprs.insert("RN".into(), f32_r);

    let (lifted, param_names, dim_names, loop_prog, artifact) =
        compile_cpu("recurrent.seismic", "gated_delta", b);

    let m = 4usize;
    let b_slots = 1usize;
    let s_banks = 2usize;
    let nk = 1usize;
    let nv = 2usize;
    let w = 32usize;
    let c_conv = 4usize;
    let t_tape = 2usize;
    let ch = (2 * nk + nv) * w; // 128
    let proj_cols = ch + nv * w + 2 * nv; // 128 + 64 + 4 = 196
    let tape_cols = nv * w + nk * w + nv; // 64 + 32 + 2 = 98
    let norm_eps = 1e-6f32;
    let eps = 1e-6f32;

    let mut projection = vec![0.0f32; m * proj_cols];
    for (idx, v) in projection.iter_mut().enumerate() {
        *v = (((idx * 31 + 13) % 89) as f32 - 44.0) * 0.03;
    }
    let mut convolution = vec![0.0f32; ch * c_conv];
    for (idx, v) in convolution.iter_mut().enumerate() {
        *v = (((idx * 17 + 5) % 53) as f32 - 26.0) * 0.04;
    }
    let rate: Vec<f32> = vec![-0.45, -0.75];
    let time_bias: Vec<f32> = vec![0.25, -0.35];
    let recurrent_norm: Vec<f32> = (0..w).map(|c| 0.8 + 0.02 * (c as f32)).collect();

    // 1 slot covering rows 0..4, stop = 2 (2 prefix + 2 taped suffix), previous_tape = 1 (1 replay step).
    let segments: Vec<u64> = vec![pack_range(0, m as u32)];
    let stop: Vec<u32> = vec![2];
    let previous_bank: Vec<u32> = vec![0];
    let previous_tape: Vec<u32> = vec![1];
    let following_bank: Vec<u32> = vec![1];

    let win_rows = c_conv - 1 + t_tape; // 5
    let mut window = vec![0.0f32; s_banks * win_rows * ch];
    for tap in 0..win_rows {
        for c in 0..ch {
            let idx = tap * ch + c; // bank 0
            window[idx] = (((idx * 23 + 7) % 73) as f32 - 36.0) * 0.03;
        }
    }

    let mut delta = vec![0.0f32; s_banks * nv * w * w];
    for vh in 0..nv {
        for r in 0..w {
            for c in 0..w {
                let idx = (vh * w + r) * w + c; // bank 0
                delta[idx] = (((idx * 13 + 3) % 61) as f32 - 30.0) * 0.02;
            }
        }
    }

    let mut tape = vec![0.0f32; s_banks * t_tape * tape_cols];
    // Populate bank 0, tape entry 0 for replay.
    for col in 0..tape_cols {
        tape[col] = if col >= nv * w + nk * w {
            0.85 - 0.05 * ((col - (nv * w + nk * w)) as f32)
        } else {
            (((col * 19 + 11) % 59) as f32 - 29.0) * 0.03
        };
    }

    let out_init = vec![0.0f32; m * nv * w];

    let results = execute_artifact_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &loop_prog,
        &artifact,
        &[
            ("projection", f32_to_bytes(&projection), vec![m, proj_cols]),
            ("convolution", f32_to_bytes(&convolution), vec![ch, c_conv]),
            ("rate", f32_to_bytes(&rate), vec![nv]),
            ("time_bias", f32_to_bytes(&time_bias), vec![nv]),
            ("recurrent_norm", f32_to_bytes(&recurrent_norm), vec![w]),
            ("segments", u64_to_bytes(&segments), vec![b_slots]),
            ("stop", u32_to_bytes(&stop), vec![b_slots]),
            ("previous_bank", u32_to_bytes(&previous_bank), vec![b_slots]),
            ("previous_tape", u32_to_bytes(&previous_tape), vec![b_slots]),
            (
                "following_bank",
                u32_to_bytes(&following_bank),
                vec![b_slots],
            ),
            (
                "window",
                f32_to_bytes(&window),
                vec![s_banks, win_rows, ch],
            ),
            ("delta", f32_to_bytes(&delta), vec![s_banks, nv, w, w]),
            (
                "tape",
                f32_to_bytes(&tape),
                vec![s_banks, t_tape, tape_cols],
            ),
            ("out", f32_to_bytes(&out_init), vec![m, nv, w]),
        ],
        &[
            ("M", m as i64),
            ("B", b_slots as i64),
            ("S", s_banks as i64),
            ("NK", nk as i64),
            ("NV", nv as i64),
            ("W", w as i64),
            ("C", c_conv as i64),
            ("T", t_tape as i64),
            ("slab_banks", s_banks as i64),
        ],
        &[("norm_eps", norm_eps), ("eps", eps)],
    );

    // Independent pure-Rust reference oracle for `gated_delta`.
    let src = previous_bank[0] as usize;
    let dst = following_bank[0] as usize;
    let taped = previous_tape[0] as usize;
    let pub_len = (stop[0] as usize).min(m);

    // 1. Causal depthwise conv + SiLU + window update.
    let mut ref_conv = vec![0.0f32; m * ch];
    let mut ref_window = window.clone();
    for c in 0..ch {
        for local in 0..m {
            let mut sum = 0.0f32;
            for tap in 0..c_conv {
                let raw = if local + tap < c_conv - 1 {
                    window[(src * win_rows + (taped + local + tap)) * ch + c]
                } else {
                    projection[(local + tap - (c_conv - 1)) * proj_cols + c]
                };
                sum += convolution[c * c_conv + tap] * raw;
            }
            ref_conv[local * ch + c] = sum / (1.0 + (-sum).exp());
        }
        for tap in 0..win_rows {
            if tap < c_conv - 1 || pub_len + tap - (c_conv - 1) < m {
                ref_window[(dst * win_rows + tap) * ch + c] = if pub_len + tap < c_conv - 1 {
                    window[(src * win_rows + (taped + pub_len + tap)) * ch + c]
                } else {
                    projection[(pub_len + tap - (c_conv - 1)) * proj_cols + c]
                };
            }
        }
    }

    // 2. Per-head replay + Householder matrix state + taped suffix + RMSNorm + SiLU gate.
    let mut ref_delta = delta.clone();
    let mut ref_tape = tape.clone();
    let mut ref_out = vec![0.0f32; m * nv * w];

    for vh in 0..nv {
        let kh = vh / (nv / nk);
        let mut state = vec![0.0f32; w * w];
        for r in 0..w {
            for c in 0..w {
                state[r * w + c] = delta[((src * nv + vh) * w + r) * w + c];
            }
        }
        // Replay `previous_tape` steps.
        for j in 0..taped {
            let t_base = (src * t_tape + j) * tape_cols;
            let d_j = tape[t_base + nv * w + nk * w + vh];
            for r in 0..w {
                let u_r = tape[t_base + vh * w + r];
                for c in 0..w {
                    let k_c = tape[t_base + nv * w + kh * w + c];
                    state[r * w + c] = state[r * w + c] * d_j + u_r * k_c;
                }
            }
        }
        if pub_len == 0 {
            ref_delta[((dst * nv + vh) * w) * w..][..w * w].copy_from_slice(&state);
        }

        for row in 0..m {
            let q_raw = &ref_conv[row * ch + kh * w..][..w];
            let k_raw = &ref_conv[row * ch + (nk + kh) * w..][..w];
            let v_raw = &ref_conv[row * ch + (2 * nk + vh) * w..][..w];
            let q_sq: f32 = q_raw.iter().map(|&x| x * x).sum();
            let q_inv = (1.0 / (q_sq + norm_eps).sqrt()) * (1.0 / (w as f32).sqrt());
            let q_vec: Vec<f32> = q_raw.iter().map(|&x| x * q_inv).collect();
            let k_sq: f32 = k_raw.iter().map(|&x| x * x).sum();
            let k_inv = 1.0 / (k_sq + norm_eps).sqrt();
            let k_vec: Vec<f32> = k_raw.iter().map(|&x| x * k_inv).collect();

            let alpha = projection[row * proj_cols + ch + nv * w + vh];
            let b_in = projection[row * proj_cols + ch + nv * w + nv + vh];
            let beta = 1.0 / (1.0 + (-b_in).exp());
            let shifted = alpha + time_bias[vh];
            let softplus = shifted.max(0.0) + (1.0 + (-shifted.abs()).exp()).ln();
            let decay = (rate[vh] * softplus).exp();

            let mut mixed = vec![0.0f32; w];
            for r in 0..w {
                let mut proj = 0.0f32;
                for c in 0..w {
                    proj += (state[r * w + c] * decay) * k_vec[c];
                }
                let innov = (v_raw[r] - proj) * beta;
                if row >= pub_len && row - pub_len < t_tape {
                    let ti = row - pub_len;
                    ref_tape[(dst * t_tape + ti) * tape_cols + vh * w + r] = innov;
                }
                for c in 0..w {
                    state[r * w + c] = state[r * w + c] * decay + innov * k_vec[c];
                }
                let mut y_r = 0.0f32;
                for c in 0..w {
                    y_r += state[r * w + c] * q_vec[c];
                }
                mixed[r] = y_r;
            }
            if row >= pub_len && row - pub_len < t_tape {
                let ti = row - pub_len;
                for c in 0..w {
                    ref_tape[(dst * t_tape + ti) * tape_cols + nv * w + kh * w + c] = k_vec[c];
                }
                ref_tape[(dst * t_tape + ti) * tape_cols + nv * w + nk * w + vh] = decay;
            }
            if row + 1 == pub_len {
                ref_delta[((dst * nv + vh) * w) * w..][..w * w].copy_from_slice(&state);
            }

            // RMSNorm + SiLU gate.
            let m_sq: f32 = mixed.iter().map(|&x| x * x).sum();
            let inv = 1.0 / (m_sq / (w as f32) + eps).sqrt();
            for c in 0..w {
                let n = mixed[c] * inv * recurrent_norm[c];
                let z = projection[row * proj_cols + ch + vh * w + c];
                let g_val = z / (1.0 + (-z).exp());
                ref_out[(row * nv + vh) * w + c] = n * g_val;
            }
        }
    }

    let actual_out = bytes_to_f32(&results["out"]);
    let actual_delta = bytes_to_f32(&results["delta"]);
    let actual_tape = bytes_to_f32(&results["tape"]);
    let actual_window = bytes_to_f32(&results["window"]);

    let max_out_err = actual_out
        .iter()
        .zip(ref_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_delta_err = actual_delta
        .iter()
        .zip(ref_delta.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_tape_err = actual_tape
        .iter()
        .zip(ref_tape.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_win_err = actual_window
        .iter()
        .zip(ref_window.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    eprintln!(
        "[gated_delta CPU parity] max_abs_err(out) = {max_out_err:.3e}, max_abs_err(delta) = {max_delta_err:.3e}, max_abs_err(tape) = {max_tape_err:.3e}, max_abs_err(window) = {max_win_err:.3e}"
    );
    assert!(
        max_win_err < 1e-4,
        "gated_delta window diverged: max_abs_err={max_win_err}"
    );
    assert!(
        max_delta_err < 1e-4,
        "gated_delta [W, W] state diverged: max_abs_err={max_delta_err}"
    );
    assert!(
        max_tape_err < 1e-4,
        "gated_delta tape diverged: max_abs_err={max_tape_err}"
    );
    assert!(
        max_out_err < 1e-4,
        "gated_delta out diverged: max_abs_err={max_out_err}"
    );
}

/// Astra's exact singleton-split `Exp` numerical contract witness:
/// Two singleton splits with `scores = [0.0, ln(2)]`, `values = [0.0, 1.0]`:
/// - With `sink = 0.0` -> output `0.5`
/// - Without sink      -> output `2/3`
/// - All-masked row    -> output `0.0` (zero NaNs)
/// Verified on BOTH direct CPU execution AND real planned Split-KV `Partial + Merge`
/// (including empty splits when `split_count > len`, executed via `CpuSimdEmitter`).
#[test]
fn astra_singleton_split_exp_sink_and_empty_partition_witness() {
    let f32_r = registry::representation("f32").expect("f32");
    let make_bindings = |has_sinks: bool, has_selection: bool| {
        let mut b = StagedBindings::default();
        b.reprs.insert("A".into(), f32_r);
        b.reprs.insert("K".into(), f32_r);
        b.reprs.insert("V".into(), f32_r);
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
        b.optional_ports.insert("fresh_k".into(), false);
        b.optional_ports.insert("fresh_v".into(), false);
        b.optional_ports.insert("query_norm".into(), false);
        b.optional_ports.insert("key_norm".into(), false);
        b.optional_ports.insert("value_norm".into(), false);
        b.optional_ports.insert("sinks".into(), has_sinks);
        b.optional_ports.insert("selection".into(), has_selection);
        b.optional_ports.insert("selected_rows".into(), false);
        b.optional_ports.insert("selected".into(), false);
        b.optional_ports.insert("history_v".into(), true);
        b
    };

    let m = 1usize;
    let t_cap = 4usize;
    let kv = 1usize;
    let g = 1usize;
    let p = 0usize;
    let s = 32usize;
    let w = 2 * p + s;
    let r = 1usize;
    let ln2 = std::f32::consts::LN_2;

    // q = [1, 0, ...], history_k[0] = [0, ...], history_k[1] = [ln(2), 0, ...],
    // history_v[0] = [0, ...], history_v[1] = [1, 1, ...].
    // -> scores = [0.0, ln(2)], values = [0.0, 1.0].
    let mut q = vec![0.0f32; m * kv * g * w];
    q[0] = 1.0;
    let mut hist_k = vec![0.0f32; t_cap * kv * w];
    hist_k[w] = ln2;
    let mut hist_v = vec![0.0f32; t_cap * kv * w];
    for c in 0..w {
        hist_v[w + c] = 1.0;
    }

    let run_case = |has_sinks: bool, has_selection: bool, sel_mask: u32, use_split_kv: bool| -> Vec<f32> {
        let src = computations_src("attention.seismic");
        let ast = parse_module(&src).expect("parse_module");
        let checked = check_module(&src, &ast).expect("check_module");
        let mono = monomorphize_entry(
            &checked,
            "attention_kv",
            make_bindings(has_sinks, has_selection),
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

        let (artifact, lowered) = if use_split_kv {
            // Schedule with a GPU target so `PlanGraph` emits real planned Split-KV
            // `Partial + Merge` (`split_count >= 2`, `OnlineSoftmaxExpBase::Exp`), then
            // execute the emitted `Partial + Merge` StepGraph on `CpuSimdEmitter`!
            let exact = |v: f64, u: RateUnits| {
                EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
            };
            let gpu_target = DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0xC0; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(4),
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
                    max_threads_per_cta: 4,
                    max_local_size: [4, 4, 4],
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
                    execution_domain_ids: vec![0, 1], // 2 * 2 = 4 splits -> 2 singleton splits + 2 empty splits!
                },
            )
            .expect("valid Split-KV oracle DeviceSpec");
            let gpu_caps = TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 120,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                    has_bf16: true,
                },
                1,
            );
            let opts = ScheduleProgramOptions::for_device(&gpu_target)
                .with_precision(lifted.program.precision.clone());
            let (art, low, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &gpu_target, &opts.clone().with_row_range(1..u64::from(gpu_caps.batch_m) + 1))
                .expect("schedule Split-KV");
            let ks: Vec<_> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let p_spec = ks
                .iter()
                .find_map(|k| {
                    k.online_softmax_split()
                        .filter(|s| s.role == OnlineSoftmaxSplitRole::Partial)
                })
                .expect("Split-KV Partial kernel must be emitted");
            let m_spec = ks
                .iter()
                .find_map(|k| {
                    k.online_softmax_split()
                        .filter(|s| s.role == OnlineSoftmaxSplitRole::Merge)
                })
                .expect("Split-KV Merge kernel must be emitted");
            assert_eq!(p_spec.exp_base, OnlineSoftmaxExpBase::Exp);
            assert_eq!(m_spec.exp_base, OnlineSoftmaxExpBase::Exp);
            assert_eq!(p_spec.split_count, SymExpr::Const(4));
            (art, low)
        } else {
            let (cpu_target, cpu_caps) = target_cpu();
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone());
            let (art, low, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &cpu_target, &opts.clone().with_row_range(1..u64::from(cpu_caps.batch_m) + 1))
                    .expect("schedule CPU");
            (art, low)
        };

        let mut tensors: Vec<(&str, Vec<u8>, Vec<usize>)> = vec![
            ("q", f32_to_bytes(&q), vec![m, kv, g, w]),
            ("rotary_components", u32_to_bytes(&[]), vec![p]),
            ("rotary_frequencies", f32_to_bytes(&[]), vec![p]),
            ("rotary_amplitudes", f32_to_bytes(&[]), vec![p]),
            ("coordinates", i32_to_bytes(&[0; 4]), vec![m, 4]),
            ("visible", u64_to_bytes(&[pack_range(0, 2)]), vec![m, r]),
            ("fresh", u64_to_bytes(&[pack_range(0, 0)]), vec![m]),
            ("destinations", u32_to_bytes(&[u32::MAX]), vec![m]),
            ("history_k", f32_to_bytes(&hist_k), vec![t_cap, kv, w]),
            ("history_v", f32_to_bytes(&hist_v), vec![t_cap, kv, w]),
            ("out", f32_to_bytes(&vec![0.0f32; m * kv * g * w]), vec![m, kv, g, w]),
        ];
        if has_sinks {
            tensors.push(("sinks", f32_to_bytes(&[0.0f32]), vec![kv, g]));
        }
        if has_selection {
            tensors.push(("selection", u32_to_bytes(&[sel_mask]), vec![m, 1]));
        }
        let ints = vec![
            ("M", m as i64),
            ("T", t_cap as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("P", p as i64),
            ("S", s as i64),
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
        ];
        let f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", 1.0f32)];
        let res = execute_artifact_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &lowered.program,
            &artifact,
            &tensors,
            &ints,
            &f32s,
        );
        bytes_to_f32(&res["out"])
    };

    for use_split_kv in [false, true] {
        let mode = if use_split_kv { "Split-KV(4 splits: 2 singletons + 2 empty)" } else { "Direct" };
        // 1. With sink = 0.0 -> 0.5
        let out_sink = run_case(true, false, 0, use_split_kv);
        for (c, &v) in out_sink.iter().enumerate() {
            assert!(
                (v - 0.5).abs() < 1e-5,
                "[{mode}] sink=0.0 witness failed at col {c}: got {v}, expected 0.5"
            );
        }
        // 2. Without sink -> 2/3
        let out_nosink = run_case(false, false, 0, use_split_kv);
        let expected = 2.0f32 / 3.0f32;
        for (c, &v) in out_nosink.iter().enumerate() {
            assert!(
                (v - expected).abs() < 1e-5,
                "[{mode}] no-sink witness failed at col {c}: got {v}, expected {expected}"
            );
        }
        // 3. All-masked row -> 0.0 (zero NaNs)
        let out_masked = run_case(true, true, 0u32, use_split_kv);
        for (c, &v) in out_masked.iter().enumerate() {
            assert!(
                v.is_finite() && v == 0.0,
                "[{mode}] all-masked row must produce 0.0 without NaN at col {c}: got {v}"
            );
        }
    }
}

/// Ragged multi-row + sparse `selection` across span/fresh boundary + odd tails +
/// `dst = None` + `STORED_KEY_VALUE = true` CPU numerical-oracle parity test.
#[test]
fn attention_kv_ragged_selection_boundary_odd_tails_stored_kv_parity() {
    let f32_r = registry::representation("f32").expect("f32");
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), f32_r);
    b.reprs.insert("K".into(), f32_r);
    b.reprs.insert("V".into(), f32_r);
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
    b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(true));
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
    b.optional_ports.insert("fresh_k".into(), true);
    b.optional_ports.insert("fresh_v".into(), false);
    b.optional_ports.insert("query_norm".into(), false);
    b.optional_ports.insert("key_norm".into(), false);
    b.optional_ports.insert("value_norm".into(), false);
    b.optional_ports.insert("sinks".into(), false);
    b.optional_ports.insert("selection".into(), true);
    b.optional_ports.insert("selected_rows".into(), false);
    b.optional_ports.insert("selected".into(), false);
    b.optional_ports.insert("history_v".into(), false);

    let (lifted, param_names, dim_names, loop_prog, artifact) =
        compile_cpu("attention.seismic", "attention_kv", b);

    // M = 3 (odd tail), R = 2 spans/row, KV = 1, G = 2, W = 32 (P = 0, S = 32), block_rows = 2.
    let m = 3usize;
    let t_cap = 8usize;
    let kv = 1usize;
    let g = 2usize;
    let p = 0usize;
    let s = 32usize;
    let w = 2 * p + s;
    let r = 2usize;
    let block_rows = 2usize;
    let scale = 1.0f32 / (w as f32).sqrt();

    let mut q = vec![0.0f32; m * kv * g * w];
    for i in 0..q.len() {
        q[i] = ((i as f32) * 0.13).sin() * 0.6;
    }
    let mut fresh_k = vec![0.0f32; m * kv * w];
    for i in 0..fresh_k.len() {
        fresh_k[i] = ((i as f32) * 0.21 + 0.5).cos() * 0.7;
    }
    let mut hist_k = vec![0.0f32; t_cap * kv * w];
    for i in 0..hist_k.len() {
        hist_k[i] = ((i as f32) * 0.17 - 0.3).sin() * 0.8;
    }

    // Adjacent rows have COMPLETELY DIFFERENT histories and sparse selection masks:
    // - Row 0: visible = [0..2, 4..5] (ordinals 0,1,2), fresh = 0..2 (ordinals 3,4) -> 5 tokens
    //   selection = 0b010 (block 1 = ordinals {2, 3}, straddling span-1 and fresh!)
    // - Row 1: visible = [2..4, 0..0] (ordinals 0,1), fresh = 1..2 (ordinal 2) -> 3 tokens, dst = None!
    //   selection = 0b011 (blocks 0,1 = ordinals {0,1,2})
    // - Row 2: visible = [0..0, 0..0] (empty!), fresh = 2..3 (ordinal 0) -> 1 token, dst = Some(7)
    //   selection = 0b001 (block 0 = ordinal {0})
    let visible_spans = [
        pack_range(0, 2),
        pack_range(4, 5),
        pack_range(2, 4),
        pack_range(0, 0),
        pack_range(0, 0),
        pack_range(0, 0),
    ];
    let fresh_ranges = [pack_range(0, 2), pack_range(1, 2), pack_range(2, 3)];
    let destinations = [6u32, u32::MAX, 7u32]; // Row 1 has dst = None!
    let selection = [0b010u32, 0b011u32, 0b001u32];

    let tensors: Vec<(&str, Vec<u8>, Vec<usize>)> = vec![
        ("q", f32_to_bytes(&q), vec![m, kv, g, w]),
        ("fresh_k", f32_to_bytes(&fresh_k), vec![m, kv, w]),
        ("rotary_components", u32_to_bytes(&[]), vec![p]),
        ("rotary_frequencies", f32_to_bytes(&[]), vec![p]),
        ("rotary_amplitudes", f32_to_bytes(&[]), vec![p]),
        ("coordinates", i32_to_bytes(&vec![0i32; m * 4]), vec![m, 4]),
        ("visible", u64_to_bytes(&visible_spans), vec![m, r]),
        ("fresh", u64_to_bytes(&fresh_ranges), vec![m]),
        ("selection", u32_to_bytes(&selection), vec![m, 1]),
        ("destinations", u32_to_bytes(&destinations), vec![m]),
        ("history_k", f32_to_bytes(&hist_k), vec![t_cap, kv, w]),
        ("out", f32_to_bytes(&vec![0.0f32; m * kv * g * w]), vec![m, kv, g, w]),
    ];
    let ints = vec![
        ("M", m as i64),
        ("T", t_cap as i64),
        ("KV", kv as i64),
        ("G", g as i64),
        ("P", p as i64),
        ("S", s as i64),
        ("I", 0),
        ("U", 0),
        ("R", r as i64),
        ("B", 1),
        ("KS", 0),
        ("TS", 0),
        ("slab_rows", t_cap as i64),
        ("selected_slab_rows", 0),
        ("block_rows", block_rows as i64),
        ("block", 0), ("element", 0), ("rounding_scale", 0),
    ];
    let f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)];

    let results = execute_artifact_cpu_named(
        &lifted,
        &param_names,
        &dim_names,
        &loop_prog,
        &artifact,
        &tensors,
        &ints,
        &f32s,
    );
    let actual_out = bytes_to_f32(&results["out"]);
    let actual_hist_k = bytes_to_f32(&results["history_k"]);

    // Independent CPU reference oracle:
    let mut ref_hist_k = hist_k.clone();
    for row in 0..m {
        if destinations[row] != u32::MAX {
            let dst = destinations[row] as usize;
            ref_hist_k[dst * w..(dst + 1) * w]
                .copy_from_slice(&fresh_k[row * w..(row + 1) * w]);
        }
    }
    let mut ref_out = vec![0.0f32; m * kv * g * w];
    for row in 0..m {
        // Build exact chain of (is_fresh, idx) with monotonic 0-based ordinal.
        let mut chain_items: Vec<(bool, usize)> = Vec::new();
        for sp in 0..r {
            let packed = visible_spans[row * r + sp];
            let s0 = (packed & 0xFFFF_FFFF) as usize;
            let e0 = (packed >> 32) as usize;
            for t in s0..e0 {
                chain_items.push((false, t));
            }
        }
        let f_packed = fresh_ranges[row];
        let fs = (f_packed & 0xFFFF_FFFF) as usize;
        let fe = (f_packed >> 32) as usize;
        for f in fs..fe {
            chain_items.push((true, f));
        }

        for h in 0..g {
            let q_slice = &q[((row * kv) * g + h) * w..][..w];
            let mut m_val = f32::NEG_INFINITY;
            let mut l_val = 0.0f32;
            let mut acc = vec![0.0f32; w];
            let mut ok = false;
            for (ord, &(is_fresh, idx)) in chain_items.iter().enumerate() {
                let blk = ord / block_rows;
                if ((selection[row] >> blk) & 1) == 0 {
                    continue;
                }
                let kv_vec = if is_fresh {
                    &fresh_k[idx * w..(idx + 1) * w]
                } else {
                    &ref_hist_k[idx * w..(idx + 1) * w]
                };
                let dot: f32 = q_slice.iter().zip(kv_vec.iter()).map(|(a, b)| a * b).sum();
                let sc = dot * scale;
                let m_new = m_val.max(sc);
                let s_old = if ok { (m_val - m_new).exp() } else { 0.0 };
                let w_t = (sc - m_new).exp();
                l_val = l_val * s_old + w_t;
                for c in 0..w {
                    acc[c] = acc[c] * s_old + w_t * kv_vec[c];
                }
                m_val = m_new;
                ok = true;
            }
            for c in 0..w {
                ref_out[((row * kv) * g + h) * w + c] = if ok {
                    acc[c] / l_val.max(1e-30)
                } else {
                    0.0
                };
            }
        }
    }

    let max_out_err = actual_out
        .iter()
        .zip(ref_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_hist_err = actual_hist_k
        .iter()
        .zip(ref_hist_k.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_hist_err < 1e-5,
        "history_k publish/dst=None parity failed: max_abs_err={max_hist_err}"
    );
    assert!(
        max_out_err < 1e-4,
        "ragged selection-boundary STORED_KEY_VALUE parity failed: max_abs_err={max_out_err}"
    );
}

/// CPU numerical parity witness for Wave 2 Lane 2B:
/// 1. Case A (Production `attention_kv`): ragged multi-row prefill (`M=4`, `KV=2`, `G=4`, `W=32`)
///    with distinct per-row visible spans, distinct per-row fresh causal ranges, and per-row
///    selection masks at prefix/fringe boundaries. Compares Direct (`PrecisionContract::exact()`)
///    against Case A GQA K/V-reused (`PrecisionContract::default_fidelity_margin()`) on CPU and
///    asserts `max_abs_err <= 1e-5` (bit-accurate).
/// 2. Case B (Multi-row common-KV `FlashAttentionTiled`): `M=6` (exercising odd tail tile with
///    `q_tile=4, kv_tile=4`), `T=6`, `KV=2`, `G=4`, `W=32`, per-row causal mask `t <= row`.
///    Compares Direct vs FlashAttentionTiled (with K/V physical loads hoisted outside `q_off` and
///    `g`) on CPU and asserts `max_abs_err <= 1e-5`.
#[test]
fn attention_kv_reuse_direct_vs_tiled_gqa_ragged_causal_cpu_parity() {
    // --- Part 1: Case A (Production `attention_kv`, G=4, ragged distinct histories + causal + selection) ---
    {
        let f32_r = registry::representation("f32").expect("f32");
        let mut b = StagedBindings::default();
        b.reprs.insert("A".into(), f32_r);
        b.reprs.insert("K".into(), f32_r);
        b.reprs.insert("V".into(), f32_r);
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
        b.optional_ports.insert("sinks".into(), false);
        b.optional_ports.insert("selection".into(), true);
        b.optional_ports.insert("selected_rows".into(), false);
        b.optional_ports.insert("selected".into(), false);
        b.optional_ports.insert("history_v".into(), true);

        let m = 4usize;
        let t_cap = 12usize;
        let kv = 2usize;
        let g = 4usize;
        let p = 0usize;
        let s = 32usize;
        let w = 2 * p + s;
        let r = 2usize;
        let b_words = 1usize;
        let block_rows = 2usize;

        let src = computations_src("attention.seismic");
        let ast = parse_module(&src).expect("parse_module");
        let checked = check_module(&src, &ast).expect("check_module");

        let compile_with_precision = |prec: PrecisionContract| {
            let mono = monomorphize_entry(&checked, "attention_kv", b.clone(), prec.clone())
                .expect("monomorphize attention_kv");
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
            let lifted = lift_monomorphized_entry(&mono).expect("lift attention_kv");
            verify_computation(&lifted.program).expect("verify attention_kv");
            let (target, caps) = target_cpu();
            let opts = ScheduleProgramOptions::for_tests().with_precision(prec);
            let (artifact, lowered, _, _) =
                seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                    .expect("schedule attention_kv CPU");
            (lifted, param_names, dim_names, lowered.program, artifact)
        };

        let (lifted_dir, pnames_dir, dnames_dir, prog_dir, art_dir) =
            compile_with_precision(PrecisionContract::Exact);
        let (lifted_reuse, pnames_reuse, dnames_reuse, prog_reuse, art_reuse) =
            compile_with_precision(PrecisionContract::default_fidelity_margin());

        // Verify Case A CPU (`prog_reuse`) ACTUALLY took the GQA K/V-reuse path (hoisting
        // `history_k`/`history_v` + cross-stage `prepared_k`/`prepared_v` outside `for g` with
        // ZERO loads inside `for g`), while `prog_dir` preserved Direct lowering.
        fn count_loads_of(
            block: &seismic_loop_ir::Block,
            tids: &std::collections::HashSet<TensorId>,
        ) -> usize {
            let mut n = 0;
            for (_, stmt) in &block.stmts {
                match stmt {
                    seismic_loop_ir::Stmt::Load { tensor, .. } if tids.contains(tensor) => n += 1,
                    seismic_loop_ir::Stmt::For { body, .. } => n += count_loads_of(body, tids),
                    seismic_loop_ir::Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        n += count_loads_of(then_block, tids) + count_loads_of(else_block, tids);
                    }
                    seismic_loop_ir::Stmt::While {
                        cond_block, body, ..
                    } => {
                        n += count_loads_of(cond_block, tids) + count_loads_of(body, tids);
                    }
                    _ => {}
                }
            }
            n
        }
        fn has_exp(block: &seismic_loop_ir::Block) -> bool {
            fn expr_exp(e: &seismic_loop_ir::PureExpr) -> bool {
                match e {
                    seismic_loop_ir::PureExpr::Math { op, args, .. } => {
                        matches!(
                            op,
                            seismic_loop_ir::PureMathOp::Exp | seismic_loop_ir::PureMathOp::Exp2
                        ) || args.iter().any(expr_exp)
                    }
                    seismic_loop_ir::PureExpr::Unary { arg, .. }
                    | seismic_loop_ir::PureExpr::RoundTo { arg, .. }
                    | seismic_loop_ir::PureExpr::Cast { arg, .. }
                    | seismic_loop_ir::PureExpr::Bitcast { arg, .. } => expr_exp(arg),
                    seismic_loop_ir::PureExpr::Binary { lhs, rhs, .. } => {
                        expr_exp(lhs) || expr_exp(rhs)
                    }
                    seismic_loop_ir::PureExpr::Fma { a, b, c, .. } => {
                        expr_exp(a) || expr_exp(b) || expr_exp(c)
                    }
                    seismic_loop_ir::PureExpr::Select {
                        cond,
                        then_val,
                        else_val,
                        ..
                    } => expr_exp(cond) || expr_exp(then_val) || expr_exp(else_val),
                    _ => false,
                }
            }
            block.stmts.iter().any(|(_, s)| match s {
                seismic_loop_ir::Stmt::Let { expr, .. } => expr_exp(expr),
                seismic_loop_ir::Stmt::For { body, .. } => has_exp(body),
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => has_exp(then_block) || has_exp(else_block),
                seismic_loop_ir::Stmt::While { body, .. } => has_exp(body),
                _ => false,
            })
        }
        fn find_gqa_hoist_boundary(
            block: &seismic_loop_ir::Block,
            tids: &std::collections::HashSet<TensorId>,
        ) -> Option<(usize, usize)> {
            let mut hoisted = 0usize;
            let mut inside = 0usize;
            let mut found = false;
            for (_, stmt) in &block.stmts {
                if let seismic_loop_ir::Stmt::For {
                    parallel: false,
                    body,
                    ..
                } = stmt
                {
                    if has_exp(body) {
                        if hoisted == 0 {
                            if let Some(deeper) = find_gqa_hoist_boundary(body, tids) {
                                return Some(deeper);
                            }
                        }
                        found = true;
                        inside += count_loads_of(body, tids);
                        continue;
                    }
                }
                match stmt {
                    seismic_loop_ir::Stmt::Load { tensor, .. } if tids.contains(tensor) => {
                        hoisted += 1;
                    }
                    seismic_loop_ir::Stmt::For { body, .. } => {
                        if let Some(deeper) = find_gqa_hoist_boundary(body, tids) {
                            return Some(deeper);
                        }
                        hoisted += count_loads_of(body, tids);
                    }
                    seismic_loop_ir::Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        if let Some(deeper) = find_gqa_hoist_boundary(then_block, tids) {
                            return Some(deeper);
                        }
                        if let Some(deeper) = find_gqa_hoist_boundary(else_block, tids) {
                            return Some(deeper);
                        }
                        hoisted += count_loads_of(then_block, tids) + count_loads_of(else_block, tids);
                    }
                    seismic_loop_ir::Stmt::While { body, .. } => {
                        if let Some(deeper) = find_gqa_hoist_boundary(body, tids) {
                            return Some(deeper);
                        }
                    }
                    _ => {}
                }
            }
            if found {
                Some((hoisted, inside))
            } else {
                None
            }
        }
        let reuse_kv_tids: std::collections::HashSet<TensorId> = lifted_reuse
            .param_tensors
            .iter()
            .filter_map(|(pid, &tid)| {
                let name = pnames_reuse.get(pid)?.as_str();
                matches!(name, "history_k" | "history_v").then_some(tid)
            })
            .collect();
        let (hoisted_reuse, inside_reuse) =
            find_gqa_hoist_boundary(&prog_reuse.body, &reuse_kv_tids).expect(
                "Case A CPU prog_reuse MUST take the GQA K/V-reuse path with hoisted K/V loads outside `for g`",
            );
        assert!(
            hoisted_reuse >= 2 && inside_reuse == 0,
            "Case A CPU prog_reuse must hoist history_k/history_v outside `for g` (got hoisted={hoisted_reuse}, inside={inside_reuse})"
        );
        let dir_kv_tids: std::collections::HashSet<TensorId> = lifted_dir
            .param_tensors
            .iter()
            .filter_map(|(pid, &tid)| {
                let name = pnames_dir.get(pid)?.as_str();
                matches!(name, "history_k" | "history_v").then_some(tid)
            })
            .collect();
        assert!(
            find_gqa_hoist_boundary(&prog_dir.body, &dir_kv_tids)
                .map_or(true, |(h, _)| h == 0),
            "Direct PrecisionContract::Exact must NOT hoist K/V into GQA reuse path"
        );

        let q: Vec<f32> = (0..m * kv * g * w)
            .map(|i| (((i * 19 + 7) % 31) as f32 - 15.0) * 0.09)
            .collect();
        let fresh_k: Vec<f32> = (0..m * kv * w)
            .map(|i| (((i * 23 + 3) % 29) as f32 - 14.0) * 0.08)
            .collect();
        let fresh_v: Vec<f32> = (0..m * kv * w)
            .map(|i| (((i * 17 + 11) % 37) as f32 - 18.0) * 0.07)
            .collect();
        let history_k: Vec<f32> = (0..t_cap * kv * w)
            .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.06)
            .collect();
        let history_v: Vec<f32> = (0..t_cap * kv * w)
            .map(|i| (((i * 29 + 2) % 43) as f32 - 21.0) * 0.05)
            .collect();
        let coords = vec![0i32; m * 4];
        // Distinct per-row visible spans + causal fresh ranges (different histories & lengths!).
        let visible_spans = vec![
            pack_range(0, 3),
            pack_range(0, 0), // row 0: [0..3)
            pack_range(2, 5),
            pack_range(0, 0), // row 1: [2..5)
            pack_range(0, 2),
            pack_range(5, 7), // row 2: [0..2) U [5..7)
            pack_range(4, 8),
            pack_range(0, 0), // row 3: [4..8)
        ];
        let fresh_ranges = vec![
            pack_range(0, 1), // row 0: causal fresh [0..1)
            pack_range(0, 2), // row 1: causal fresh [0..2)
            pack_range(0, 3), // row 2: causal fresh [0..3)
            pack_range(0, 4), // row 3: causal fresh [0..4)
        ];
        // Per-row selection masks exercising prefix/fringe boundaries!
        let selection = vec![0b0011u32, 0b0101u32, 0b1011u32, 0b1101u32];
        // Absent destinations (row 1 absent) + distinct present destinations.
        let destinations = vec![
            u32::MAX, // absent -> None
            8u32,
            9u32,
            10u32,
        ];
        let scale = 1.0f32 / (w as f32).sqrt();
        let named_tensors = vec![
            ("q", f32_to_bytes(&q), vec![m, kv, g, w]),
            ("fresh_k", f32_to_bytes(&fresh_k), vec![m, kv, w]),
            ("fresh_v", f32_to_bytes(&fresh_v), vec![m, kv, w]),
            ("rotary_components", i32_to_bytes(&[]), vec![0]),
            ("rotary_frequencies", f32_to_bytes(&[]), vec![0]),
            ("rotary_amplitudes", f32_to_bytes(&[]), vec![0]),
            ("coordinates", i32_to_bytes(&coords), vec![m, 4]),
            ("visible", u64_to_bytes(&visible_spans), vec![m, r]),
            ("fresh", u64_to_bytes(&fresh_ranges), vec![m]),
            ("selection", u32_to_bytes(&selection), vec![m, b_words]),
            ("destinations", u32_to_bytes(&destinations), vec![m]),
            ("history_k", f32_to_bytes(&history_k), vec![t_cap, kv, w]),
            ("history_v", f32_to_bytes(&history_v), vec![t_cap, kv, w]),
            ("out", vec![0u8; m * kv * g * w * 4], vec![m, kv, g, w]),
        ];
        let named_ints = vec![
            ("M", m as i64),
            ("T", t_cap as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("P", p as i64),
            ("S", s as i64),
            ("I", 0),
            ("U", 1),
            ("R", r as i64),
            ("B", b_words as i64),
            ("KS", 1),
            ("TS", 1),
            ("slab_rows", t_cap as i64),
            ("selected_slab_rows", 1),
            ("block_rows", block_rows as i64),
            ("block", 0), ("element", 0), ("rounding_scale", 0),
        ];
        let named_f32s = vec![("amax_floor", 0.0f32), ("eps", 1e-6f32), ("scale", scale)];

        let res_dir = execute_artifact_cpu_named(
            &lifted_dir,
            &pnames_dir,
            &dnames_dir,
            &prog_dir,
            &art_dir,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );
        let res_reuse = execute_artifact_cpu_named(
            &lifted_reuse,
            &pnames_reuse,
            &dnames_reuse,
            &prog_reuse,
            &art_reuse,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );

        let out_dir = bytes_to_f32(&res_dir["out"]);
        let out_reuse = bytes_to_f32(&res_reuse["out"]);
        let expected_len = m * kv * g * w;
        assert_eq!(out_dir.len(), expected_len, "Case A out_dir length mismatch");
        assert_eq!(
            out_reuse.len(),
            expected_len,
            "Case A out_reuse length mismatch"
        );
        for (idx, (&a, &b)) in out_dir.iter().zip(out_reuse.iter()).enumerate() {
            assert!(
                a.is_finite(),
                "Case A out_dir[{idx}] is non-finite ({a})"
            );
            assert!(
                b.is_finite(),
                "Case A out_reuse[{idx}] is non-finite ({b})"
            );
        }
        let max_err = out_dir
            .iter()
            .zip(out_reuse.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-5,
            "Case A production attention_kv direct vs GQA K/V-reused parity failed: max_abs_err={max_err}"
        );
    }

    // --- Part 2: Case B (Multi-row common-KV FlashAttentionTiled, M=6 odd tail, G=4, causal mask) ---
    {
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
"#;
        let m = 6usize;
        let t_len = 6usize;
        let kv = 2usize;
        let g = 4usize;
        let w = 32usize;
        let b = StagedBindings::default();

        let ast = parse_module(src).expect("parse_module");
        let checked = check_module(src, &ast).expect("check_module");
        let mono = monomorphize_entry(
            &checked,
            "common_kv_causal_prefill",
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize common_kv_causal_prefill");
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
        let lifted = lift_monomorphized_entry(&mono).expect("lift common_kv_causal_prefill");
        verify_computation(&lifted.program).expect("verify common_kv_causal_prefill");

        let (target, _) = target_cpu();
        let options = ScheduleProgramOptions::for_device(&target)
            .with_row_range(1..(m as u64 + 1));
        let (dir_art, dir_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &lifted.program, &target, &options.clone().with_precision(PrecisionContract::Exact),
        ).expect("compile ordered CPU reference");
        let (selected_art, selected_lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &lifted.program, &target, &options.with_precision(lifted.program.precision.clone()),
        ).expect("compile CPU implementation");

        let q: Vec<f32> = (0..m * kv * g * w)
            .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.08)
            .collect();
        let history_k: Vec<f32> = (0..t_len * kv * w)
            .map(|i| (((i * 11 + 3) % 31) as f32 - 15.0) * 0.07)
            .collect();
        let history_v: Vec<f32> = (0..t_len * kv * w)
            .map(|i| (((i * 23 + 7) % 37) as f32 - 18.0) * 0.06)
            .collect();
        let scale = 1.0f32 / (w as f32).sqrt();
        let named_tensors = vec![
            ("q", f32_to_bytes(&q), vec![m, kv, g, w]),
            ("history_k", f32_to_bytes(&history_k), vec![t_len, kv, w]),
            ("history_v", f32_to_bytes(&history_v), vec![t_len, kv, w]),
            ("out", vec![0u8; m * kv * g * w * 4], vec![m, kv, g, w]),
        ];
        let named_ints = vec![
            ("M", m as i64),
            ("T", t_len as i64),
            ("KV", kv as i64),
            ("G", g as i64),
            ("W", w as i64),
        ];
        let named_f32s = vec![("scale", scale)];

        let res_dir = execute_artifact_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &dir_lowered.program,
            &dir_art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );
        let res_tiled = execute_artifact_cpu_named(
            &lifted,
            &param_names,
            &dim_names,
            &selected_lowered.program,
            &selected_art,
            &named_tensors,
            &named_ints,
            &named_f32s,
        );

        let out_dir = bytes_to_f32(&res_dir["out"]);
        let out_tiled = bytes_to_f32(&res_tiled["out"]);
        let expected_len = m * kv * g * w;
        assert_eq!(out_dir.len(), expected_len, "Case B out_dir length mismatch");
        assert_eq!(
            out_tiled.len(),
            expected_len,
            "Case B out_tiled length mismatch"
        );
        for (idx, (&a, &b)) in out_dir.iter().zip(out_tiled.iter()).enumerate() {
            assert!(
                a.is_finite(),
                "Case B out_dir[{idx}] is non-finite ({a})"
            );
            assert!(
                b.is_finite(),
                "Case B out_tiled[{idx}] is non-finite ({b})"
            );
        }
        let max_err = out_dir
            .iter()
            .zip(out_tiled.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-5,
            "Case B FlashAttentionTiled (q_tile=4, kv_tile=4, M=6 odd tail, G=4, causal) parity failed: max_abs_err={max_err}"
        );
    }
}

/// Pure-Rust reference oracle for one `gated_delta` step (matching `recurrent.seismic`).
#[allow(clippy::too_many_arguments)]
fn ref_gated_delta_step(
    grouped: bool,
    m: usize,
    nk: usize,
    nv: usize,
    w: usize,
    c_conv: usize,
    t_tape: usize,
    prev_bank: usize,
    prev_tape: usize,
    next_bank: usize,
    split: usize,
    projection: &[f32],
    convolution: &[f32],
    rate: &[f32],
    time_bias: &[f32],
    recurrent_norm: &[f32],
    window: &mut [f32],
    delta: &mut [f32],
    tape: &mut [f32],
    norm_eps: f32,
    eps: f32,
) -> Vec<f32> {
    let ch = (2 * nk + nv) * w;
    let proj_cols = ch + nv * w + 2 * nv;
    let tape_cols = nv * w + nk * w + nv;
    let win_rows = c_conv - 1 + t_tape;

    let mut convolved = vec![0.0f32; m * (2 * nk + nv) * w];
    for c_idx in 0..ch {
        for local in 0..m {
            let mut sum = 0.0f32;
            for tap in 0..c_conv {
                let raw = if local + tap < c_conv - 1 {
                    window[(prev_bank * win_rows + prev_tape + local + tap) * ch + c_idx]
                } else {
                    projection[(local + tap - (c_conv - 1)) * proj_cols + c_idx]
                };
                sum += convolution[c_idx * c_conv + tap] * raw;
            }
            let act = sum / (1.0 + (-sum).exp());
            let h = c_idx / w;
            let k = c_idx % w;
            convolved[(local * (2 * nk + nv) + h) * w + k] = act;
        }
        for tap in 0..win_rows {
            if tap < c_conv - 1 || split + tap - (c_conv - 1) < m {
                window[(next_bank * win_rows + tap) * ch + c_idx] = if split + tap < c_conv - 1 {
                    window[(prev_bank * win_rows + prev_tape + split + tap) * ch + c_idx]
                } else {
                    projection[(split + tap - (c_conv - 1)) * proj_cols + c_idx]
                };
            }
        }
    }

    let mut ref_out = vec![0.0f32; m * nv * w];
    for vh in 0..nv {
        let kh = if grouped { vh / (nv / nk) } else { vh % nk };
        let mut s = vec![0.0f32; w * w];
        for r in 0..w {
            for c in 0..w {
                s[r * w + c] = delta[((prev_bank * nv + vh) * w + r) * w + c];
            }
        }
        // Replay `previous_tape` steps.
        for j in 0..prev_tape {
            let base = (prev_bank * t_tape + j) * tape_cols;
            let d_j = tape[base + nv * w + nk * w + vh];
            for r in 0..w {
                let u_r = tape[base + vh * w + r];
                for c in 0..w {
                    let k_c = tape[base + nv * w + kh * w + c];
                    s[r * w + c] = s[r * w + c] * d_j + u_r * k_c;
                }
            }
        }

        let mut mixed = vec![0.0f32; m * w];
        for row in 0..m {
            let q_base = (row * (2 * nk + nv) + kh) * w;
            let k_base = (row * (2 * nk + nv) + nk + kh) * w;
            let v_base = (row * (2 * nk + nv) + 2 * nk + vh) * w;
            let q_sq: f32 = convolved[q_base..q_base + w].iter().map(|x| x * x).sum();
            let k_sq: f32 = convolved[k_base..k_base + w].iter().map(|x| x * x).sum();
            let q_inv = (q_sq + norm_eps).sqrt().recip() * (w as f32).sqrt().recip();
            let k_inv = (k_sq + norm_eps).sqrt().recip();
            let q_vec: Vec<f32> = convolved[q_base..q_base + w]
                .iter()
                .map(|x| x * q_inv)
                .collect();
            let k_vec: Vec<f32> = convolved[k_base..k_base + w]
                .iter()
                .map(|x| x * k_inv)
                .collect();
            let v_vec = &convolved[v_base..v_base + w];

            let alpha = projection[row * proj_cols + ch + nv * w + vh];
            let b_in = projection[row * proj_cols + ch + nv * w + nv + vh];
            let b_val = 1.0 / (1.0 + (-b_in).exp());
            let shifted = alpha + time_bias[vh];
            let sp = shifted.max(0.0) + (1.0 + (-shifted.abs()).exp()).ln();
            let d_val = (rate[vh] * sp).exp();

            let mut innov = vec![0.0f32; w];
            for r in 0..w {
                let mut proj = 0.0f32;
                for c in 0..w {
                    proj += (s[r * w + c] * d_val) * k_vec[c];
                }
                innov[r] = (v_vec[r] - proj) * b_val;
                for c in 0..w {
                    s[r * w + c] = s[r * w + c] * d_val + innov[r] * k_vec[c];
                }
                let mut y_r = 0.0f32;
                for c in 0..w {
                    y_r += s[r * w + c] * q_vec[c];
                }
                mixed[row * w + r] = y_r;
            }

            if row + 1 == split {
                for r in 0..w {
                    for c in 0..w {
                        delta[((next_bank * nv + vh) * w + r) * w + c] = s[r * w + c];
                    }
                }
            }
            if row >= split {
                let t_idx = row - split;
                if t_idx < t_tape {
                    let base = (next_bank * t_tape + t_idx) * tape_cols;
                    for r in 0..w {
                        tape[base + vh * w + r] = innov[r];
                    }
                    for c in 0..w {
                        tape[base + nv * w + kh * w + c] = k_vec[c];
                    }
                    tape[base + nv * w + nk * w + vh] = d_val;
                }
            }
        }
        if split == 0 {
            // Replayed state is published directly when split == 0 (before suffix).
            // Reconstruct s0 by running replay only:
            let mut s0 = vec![0.0f32; w * w];
            for r in 0..w {
                for c in 0..w {
                    s0[r * w + c] = delta[((prev_bank * nv + vh) * w + r) * w + c];
                }
            }
            for j in 0..prev_tape {
                let base = (prev_bank * t_tape + j) * tape_cols;
                let d_j = tape[base + nv * w + nk * w + vh];
                for r in 0..w {
                    let u_r = tape[base + vh * w + r];
                    for c in 0..w {
                        let k_c = tape[base + nv * w + kh * w + c];
                        s0[r * w + c] = s0[r * w + c] * d_j + u_r * k_c;
                    }
                }
            }
            for r in 0..w {
                for c in 0..w {
                    delta[((next_bank * nv + vh) * w + r) * w + c] = s0[r * w + c];
                }
            }
        }

        for row in 0..m {
            let sq: f32 = mixed[row * w..(row + 1) * w].iter().map(|x| x * x).sum();
            let inv = (sq / (w as f32) + eps).sqrt().recip();
            for c in 0..w {
                let n = mixed[row * w + c] * inv * recurrent_norm[c];
                let z = projection[row * proj_cols + ch + vh * w + c];
                let g_val = z / (1.0 + (-z).exp());
                ref_out[(row * nv + vh) * w + c] = n * g_val;
            }
        }
    }
    ref_out
}

/// Verifies `gated_delta` split boundaries (`split = 0, 1, len-1, len`),
/// nonempty `previous_tape` replay, tiny/underflowing decay (`d -> 0.0` with zero NaNs),
/// grouped vs interleaved `kh`, AND a second resumed step replaying Step 1's emitted tape.
#[test]
fn gated_delta_split_boundary_and_resumed_step_parity() {
    let f32_r = registry::representation("f32").expect("f32 repr");
    for grouped in [true, false] {
        let mut b = StagedBindings::default();
        b.consts.insert("GROUPED".into(), ConstValue::Bool(grouped));
        b.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0, // Silu
            },
        );
        b.reprs.insert("A".into(), f32_r);
        b.reprs.insert("RN".into(), f32_r);

        let (lifted, param_names, dim_names, loop_prog, artifact) =
            compile_cpu("recurrent.seismic", "gated_delta", b);

        let m = 5usize;
        let b_slots = 1usize;
        let s_banks = 2usize;
        let nk = 2usize;
        let nv = 4usize;
        let w = 32usize;
        let c_conv = 4usize;
        let t_tape = 5usize;
        let ch = (2 * nk + nv) * w;
        let proj_cols = ch + nv * w + 2 * nv;
        let tape_cols = nv * w + nk * w + nv;
        let win_rows = c_conv - 1 + t_tape;
        let norm_eps = 1e-6f32;
        let eps = 1e-6f32;

        // Include extreme negative rate (-80.0) on head 0 so `d = exp(rate * softplus(...))`
        // underflows to 0.0 on some steps, proving zero division-by-decay NaNs!
        let rate: Vec<f32> = vec![-80.0, -0.45, -0.75, -1.25];
        let time_bias: Vec<f32> = vec![2.0, 0.25, -0.35, 0.1];
        let recurrent_norm: Vec<f32> = (0..w).map(|c| 0.8 + 0.02 * (c as f32)).collect();
        let mut convolution = vec![0.0f32; ch * c_conv];
        for (idx, v) in convolution.iter_mut().enumerate() {
            *v = (((idx * 17 + 5) % 53) as f32 - 26.0) * 0.04;
        }

        for split in [0usize, 1, m - 1, m] {
            let mut proj1 = vec![0.0f32; m * proj_cols];
            for (idx, v) in proj1.iter_mut().enumerate() {
                *v = (((idx * 31 + 13 + split * 7) % 89) as f32 - 44.0) * 0.03;
            }
            let mut window = vec![0.0f32; s_banks * win_rows * ch];
            for tap in 0..win_rows {
                for c in 0..ch {
                    let idx = tap * ch + c;
                    window[idx] = (((idx * 23 + 7) % 73) as f32 - 36.0) * 0.03;
                }
            }
            let mut delta = vec![0.0f32; s_banks * nv * w * w];
            for vh in 0..nv {
                for r in 0..w {
                    for c in 0..w {
                        let idx = (vh * w + r) * w + c;
                        delta[idx] = (((idx * 13 + 3) % 61) as f32 - 30.0) * 0.02;
                    }
                }
            }
            let mut tape = vec![0.0f32; s_banks * t_tape * tape_cols];
            // Populate 2 initial replay tape entries in bank 0.
            let prev_tape_1 = 2usize;
            for j in 0..prev_tape_1 {
                for col in 0..tape_cols {
                    let idx = j * tape_cols + col;
                    tape[idx] = if col >= nv * w + nk * w {
                        0.8 - 0.05 * ((col - (nv * w + nk * w)) as f32)
                    } else {
                        (((idx * 19 + 11) % 59) as f32 - 29.0) * 0.03
                    };
                }
            }

            let mut ref_window = window.clone();
            let mut ref_delta = delta.clone();
            let mut ref_tape = tape.clone();
            let ref_out1 = ref_gated_delta_step(
                grouped,
                m,
                nk,
                nv,
                w,
                c_conv,
                t_tape,
                0,
                prev_tape_1,
                1,
                split,
                &proj1,
                &convolution,
                &rate,
                &time_bias,
                &recurrent_norm,
                &mut ref_window,
                &mut ref_delta,
                &mut ref_tape,
                norm_eps,
                eps,
            );

            let res1 = execute_artifact_cpu_named(
                &lifted,
                &param_names,
                &dim_names,
                &loop_prog,
                &artifact,
                &[
                    ("projection", f32_to_bytes(&proj1), vec![m, proj_cols]),
                    ("convolution", f32_to_bytes(&convolution), vec![ch, c_conv]),
                    ("rate", f32_to_bytes(&rate), vec![nv]),
                    ("time_bias", f32_to_bytes(&time_bias), vec![nv]),
                    ("recurrent_norm", f32_to_bytes(&recurrent_norm), vec![w]),
                    (
                        "segments",
                        u64_to_bytes(&[pack_range(0, m as u32)]),
                        vec![b_slots],
                    ),
                    ("stop", u32_to_bytes(&[split as u32]), vec![b_slots]),
                    ("previous_bank", u32_to_bytes(&[0]), vec![b_slots]),
                    (
                        "previous_tape",
                        u32_to_bytes(&[prev_tape_1 as u32]),
                        vec![b_slots],
                    ),
                    ("following_bank", u32_to_bytes(&[1]), vec![b_slots]),
                    (
                        "window",
                        f32_to_bytes(&window),
                        vec![s_banks, win_rows, ch],
                    ),
                    (
                        "delta",
                        f32_to_bytes(&delta),
                        vec![s_banks, nv, w, w],
                    ),
                    (
                        "tape",
                        f32_to_bytes(&tape),
                        vec![s_banks, t_tape, tape_cols],
                    ),
                    (
                        "out",
                        f32_to_bytes(&vec![0.0f32; m * nv * w]),
                        vec![m, nv, w],
                    ),
                ],
                &[
                    ("M", m as i64),
                    ("B", b_slots as i64),
                    ("S", s_banks as i64),
                    ("NK", nk as i64),
                    ("NV", nv as i64),
                    ("W", w as i64),
                    ("C", c_conv as i64),
                    ("T", t_tape as i64),
                    ("slab_banks", s_banks as i64),
                ],
                &[("norm_eps", norm_eps), ("eps", eps)],
            );

            let act_out1 = bytes_to_f32(&res1["out"]);
            let act_delta1 = bytes_to_f32(&res1["delta"]);
            let act_tape1 = bytes_to_f32(&res1["tape"]);
            let act_win1 = bytes_to_f32(&res1["window"]);
            let max_err = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| {
                        assert!(x.is_finite() && y.is_finite(), "non-finite value");
                        (x - y).abs()
                    })
                    .fold(0.0f32, f32::max)
            };
            assert!(
                max_err(&act_out1, &ref_out1) < 1e-4,
                "step1 out mismatch (grouped={grouped}, split={split})"
            );
            assert!(
                max_err(&act_delta1, &ref_delta) < 1e-4,
                "step1 delta mismatch (grouped={grouped}, split={split})"
            );
            assert!(
                max_err(&act_tape1, &ref_tape) < 1e-4,
                "step1 tape mismatch (grouped={grouped}, split={split})"
            );
            assert!(
                max_err(&act_win1, &ref_window) < 1e-4,
                "step1 window mismatch (grouped={grouped}, split={split})"
            );

            // Step 2: resume from bank 1 -> bank 0, replaying the exact `m - split` taped
            // suffix tokens produced by Step 1!
            let prev_tape_2 = m - split;
            let m2 = 3usize;
            let split2 = 2usize;
            let mut proj2 = vec![0.0f32; m2 * proj_cols];
            for (idx, v) in proj2.iter_mut().enumerate() {
                *v = (((idx * 29 + 17 + split * 5) % 83) as f32 - 41.0) * 0.03;
            }
            let ref_out2 = ref_gated_delta_step(
                grouped,
                m2,
                nk,
                nv,
                w,
                c_conv,
                t_tape,
                1,
                prev_tape_2,
                0,
                split2,
                &proj2,
                &convolution,
                &rate,
                &time_bias,
                &recurrent_norm,
                &mut ref_window,
                &mut ref_delta,
                &mut ref_tape,
                norm_eps,
                eps,
            );
            let res2 = execute_artifact_cpu_named(
                &lifted,
                &param_names,
                &dim_names,
                &loop_prog,
                &artifact,
                &[
                    ("projection", f32_to_bytes(&proj2), vec![m2, proj_cols]),
                    ("convolution", f32_to_bytes(&convolution), vec![ch, c_conv]),
                    ("rate", f32_to_bytes(&rate), vec![nv]),
                    ("time_bias", f32_to_bytes(&time_bias), vec![nv]),
                    ("recurrent_norm", f32_to_bytes(&recurrent_norm), vec![w]),
                    (
                        "segments",
                        u64_to_bytes(&[pack_range(0, m2 as u32)]),
                        vec![b_slots],
                    ),
                    ("stop", u32_to_bytes(&[split2 as u32]), vec![b_slots]),
                    ("previous_bank", u32_to_bytes(&[1]), vec![b_slots]),
                    (
                        "previous_tape",
                        u32_to_bytes(&[prev_tape_2 as u32]),
                        vec![b_slots],
                    ),
                    ("following_bank", u32_to_bytes(&[0]), vec![b_slots]),
                    ("window", res1["window"].clone(), vec![s_banks, win_rows, ch]),
                    ("delta", res1["delta"].clone(), vec![s_banks, nv, w, w]),
                    ("tape", res1["tape"].clone(), vec![s_banks, t_tape, tape_cols]),
                    (
                        "out",
                        f32_to_bytes(&vec![0.0f32; m2 * nv * w]),
                        vec![m2, nv, w],
                    ),
                ],
                &[
                    ("M", m2 as i64),
                    ("B", b_slots as i64),
                    ("S", s_banks as i64),
                    ("NK", nk as i64),
                    ("NV", nv as i64),
                    ("W", w as i64),
                    ("C", c_conv as i64),
                    ("T", t_tape as i64),
                    ("slab_banks", s_banks as i64),
                ],
                &[("norm_eps", norm_eps), ("eps", eps)],
            );

            let act_out2 = bytes_to_f32(&res2["out"]);
            let act_delta2 = bytes_to_f32(&res2["delta"]);
            let act_tape2 = bytes_to_f32(&res2["tape"]);
            let act_win2 = bytes_to_f32(&res2["window"]);
            assert!(
                max_err(&act_out2, &ref_out2) < 1e-4,
                "step2 resumed out mismatch (grouped={grouped}, split={split})"
            );
            assert!(
                max_err(&act_delta2, &ref_delta) < 1e-4,
                "step2 resumed delta mismatch (grouped={grouped}, split={split})"
            );
            assert!(
                max_err(&act_tape2, &ref_tape) < 1e-4,
                "step2 resumed tape mismatch (grouped={grouped}, split={split})"
            );
            assert!(
                max_err(&act_win2, &ref_window) < 1e-4,
                "step2 resumed window mismatch (grouped={grouped}, split={split})"
            );
        }
    }
}

/// Multi-backend proof for `gated_delta` on CUDA `sm_86`, Metal 3.2, and Vulkan 1.3:
/// verifies 3D `[W, NV, B]` = `[128, 32, 1]` (4,096-CTA) scan launches, CTA-local
/// `ScratchTier::Shared` state row residency, and clean PTX/MSL/SPIR-V lowering.
#[test]
fn gated_delta_3d_grid_smem_multi_backend_proof() {
    use seismic_codegen::msl::{MslEmitter, MslVersion};
    use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
    use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
    use seismic_schedule::{DispatchGrid, ScratchTier};

    let f16_r = registry::representation("f16").expect("f16");
    let mut b = StagedBindings::default();
    b.consts.insert("GROUPED".into(), ConstValue::Bool(true));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), f16_r);
    b.reprs.insert("RN".into(), f16_r);

    let src = computations_src("recurrent.seismic");
    let ast = parse_module(&src).expect("parse recurrent.seismic");
    let checked = check_module(&src, &ast).expect("check recurrent.seismic");
    let mono = monomorphize_entry(
        &checked,
        "gated_delta",
        b,
        PrecisionContract::default_fidelity_margin(),
    )
    .expect("monomorphize gated_delta");
    let lifted = lift_monomorphized_entry(&mono).expect("lift gated_delta");
    verify_computation(&lifted.program).expect("verify gated_delta");

    let dim_names: Vec<String> = mono
        .entry
        .schema
        .dimensions
        .iter()
        .map(|d| d.name.clone())
        .collect();

    // Schedule for CUDA sm_86 (RTX 3090).
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target_sm86 = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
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
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(35_600.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
            barrier_overhead_ns: exact(18.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(2500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..82).collect(),
        },
    )
    .expect("valid SM86 DeviceSpec");
    let caps_sm86 = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 86,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        1,
    );
    let opts = ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
    let (artifact, lowered, _, _) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, &target_sm86, &opts.clone().with_row_range(1..u64::from(caps_sm86.batch_m) + 1))
            .expect("schedule gated_delta on sm_86");
    let loop_prog = &lowered.program;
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
        .filter(|d| d.role == seismic_loop_ir::TensorRole::Scratch)
        .collect();
    // Use real references and the selected target's shared memory.
    // Declaring every scratch live on every launch prevents promotion.
    let kernel_refs = seismic_schedule::scratch::collect_all_kernel_refs(loop_prog, &kernels);
    let ws_plan = seismic_schedule::plan_program_scratch_workspace_with_smem_cap(
        loop_prog,
        artifact.dag_scratch_plans(),
        &kernels,
        &scratch_decls,
        &std::collections::HashSet::new(),
        &kernel_refs,
        seismic_schedule::physics::device_avail_smem_per_cta(&target_sm86),
        target_sm86.capabilities().storage.workgroup_16bit,
    ).unwrap();
    let mut ctx = LoweringContext::default().with_program(loop_prog);
    ctx.policy.precision = lifted.program.precision.clone();
    ctx.policy.supports_in_dispatch_host_poll = target_sm86.limits().supports_in_dispatch_host_poll;
    let dag_scratch_tids: std::collections::HashSet<TensorId> = artifact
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
    let ws_packed_tids: std::collections::HashSet<TensorId> = dag_scratch_tids
        .iter()
        .copied()
        .chain(ws_plan.intra_stage_allocations.iter().map(|a| a.tensor))
        .collect();
    let mut next_buf = 0usize;
    let mut next_word = 0usize;
    for t in &loop_prog.tensors {
        if t.role != seismic_loop_ir::TensorRole::Scratch && !ws_packed_tids.contains(&t.id) {
            ctx.abi.tensor_ordinals.insert(t.id, next_buf);
            next_buf += 1;
            if t.view.slab.is_some() {
                ctx.abi.slab_rows_words.insert(t.id, next_word);
                next_word += 1;
            }
        }
    }
    for p in &loop_prog.params {
        if let RegionParam::Scalar(vid, _) = *p {
            ctx.abi.param_words.insert(vid, next_word);
            next_word += 1;
        }
    }
    for t in &loop_prog.tensors {
        if t.role == seismic_loop_ir::TensorRole::Scratch && !ws_packed_tids.contains(&t.id) {
            ctx.abi.tensor_ordinals.insert(t.id, next_buf);
            next_buf += 1;
        }
    }
    let ws_ord = next_buf;
    for &tid in &ws_packed_tids {
        ctx.abi.tensor_ordinals.insert(tid, ws_ord);
    }

    // Map symbolic dims to Qwen4-35B-A3B geometry: M=1352, B=1, S=2, NK=16, NV=32, W=128, C=4, T=0.
    let known_params: std::collections::HashSet<ValId> =
        lifted.param_scalars.values().copied().collect();
    let qwen4_dims: HashMap<&str, i64> = [
        ("M", 1352),
        ("B", 1),
        ("S", 2),
        ("NK", 16),
        ("NV", 32),
        ("W", 128),
        ("C", 4),
        ("T", 0),
    ]
    .into_iter()
    .collect();
    let mut param_vals: HashMap<ValId, i64> = HashMap::new();
    let mut d_cur = 0usize;
    for p in &loop_prog.params {
        if let RegionParam::Scalar(vid, _) = *p {
            if !known_params.contains(&vid) {
                if let Some(dn) = dim_names.get(d_cur) {
                    if let Some(&val) = qwen4_dims.get(dn.as_str()) {
                        param_vals.insert(vid, val);
                    }
                }
                d_cur += 1;
            }
        }
    }
    let ext_map: HashMap<(TensorId, usize), i64> = HashMap::new();

    let mut scan_3d_count = 0usize;
    let mut shared_row_state_count = 0usize;
    let mut kernel_idx = 0usize;
    for (idx, step) in artifact.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(kernel) = step else {
            continue;
        };
        let layout = LaunchScratchBinding::from_workspace_plan(
            kernel_idx,
            Some(ws_ord),
            &ws_plan,
            artifact.dag_scratch_plans(),
            None,
        );
        let kname = format!("gated_delta_sm86_k{idx}");
        let ptx_em = PtxEmitter::new(PtxTarget::SM86, &kname, ctx.abi.direct_launch_abi());
        lower_scheduled_kernel_with_scratch(&ptx_em, kernel, &ctx, Some(layout))
            .unwrap_or_else(|e| panic!("{kname} PTX lower failed: {e}"));
        let ptx = ptx_em.finish();

        let msl_em = MslEmitter::new(MslVersion::Metal3_2, &kname, ctx.abi.direct_launch_abi());
        lower_scheduled_kernel_with_scratch(&msl_em, kernel, &ctx, Some(layout))
            .unwrap_or_else(|e| panic!("{kname} MSL lower failed: {e}"));
        assert!(!msl_em.finish().is_empty());

        let spv_em = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3_coop_mat(),
            &kname,
            ctx.abi.direct_launch_abi(),
        );
        lower_scheduled_kernel_with_scratch(&spv_em, kernel, &ctx, Some(layout))
            .unwrap_or_else(|e| panic!("{kname} SPIR-V lower failed: {e}"));
        assert!(!spv_em.finish().words.is_empty());

        let g = match kernel.grid() {
            DispatchGrid::Direct([gx, gy, gz]) => [
                eval_sym(gx, &ext_map, &param_vals),
                eval_sym(gy, &ext_map, &param_vals),
                eval_sym(gz, &ext_map, &param_vals),
            ],
            _ => [0, 0, 0],
        };
        let has_shared_row_s = artifact.dag_scratch_plans().iter().any(|dp| {
            dp.allocations.values().any(|a| {
                a.producer_launch == kernel_idx
                    && a.local_forwarding == Some(ScratchTier::Shared)
                    && a.byte_len >= 512
            })
        }) || ws_plan.intra_stage_shared_allocations.iter().any(|a| {
            a.launch_idx == kernel_idx && a.shared_slot.byte_len >= 512
        });
        let bar_sync_count = ptx.matches("bar.sync").count();
        let has_shfl = ptx.contains("shfl.sync");
        eprintln!(
            "  [gated_delta sm_86 k{idx}] raw_grid={:?} grid={g:?} block={:?} smem={}B shared_row_s={has_shared_row_s} bar.sync={bar_sync_count} shfl={has_shfl}",
            kernel.grid(),
            kernel.block(),
            kernel.budget().smem_bytes,
        );
        if g[0] * g[1] * g[2] == 4096 {
            scan_3d_count += 1;
            assert!(
                ptx.contains("%ctaid.x"),
                "{kname}: 4096-CTA scan kernel must use %ctaid.x"
            );
            if has_shared_row_s {
                shared_row_state_count += 1;
            }
        }
        kernel_idx += 1;
    }

    assert_eq!(
        scan_3d_count, 3,
        "only replay, prefix and suffix own a full state grid; no plane copy"
    );
    assert!(
        shared_row_state_count >= 3,
        "expected >= 3 scan kernels with CTA-local ScratchTier::Shared row_s state, got {shared_row_state_count}"
    );
}

/// Astra `m9yuun` witness:
/// 1. Shared `K` tape write-multiplicity / unique-owner proof for `NV=4, NK=2` (both
///    grouped `vh == kh * (NV/NK)` and interleaved `vh == kh`) with nonempty suffix,
///    verifying `K` tape writes are separately predicated from `vh`-indexed `decay` writes.
/// 2. State parity at W = 256 and W = 288, including a non-power-of-two width.
/// 3. Vulkan `max_grid_dim = [65535, 65535, 65535]` X grid-striding above 65535 (`B*NV*W = 65536`).
#[test]
fn gated_delta_k_tape_unique_owner_and_smem_boundary_witness() {
    use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
    use seismic_loop_ir::{PureBinaryOp, PureExpr, Stmt};
    use seismic_schedule::DispatchGrid;

    let f32_r = registry::representation("f32").expect("f32 repr");

    // Helper: count `Stmt::If` conditions in `block` that guard a `Store` to `tape_tid`
    // and check whether the `K` tape `If` has an extra `LogicalAnd` unique-owner predicate.
    fn collect_tape_if_conds(
        block: &seismic_loop_ir::Block,
        tape_tid: TensorId,
        out: &mut Vec<(PureExpr, usize)>,
    ) {
        fn count_tape_stores(b: &seismic_loop_ir::Block, tape_tid: TensorId) -> usize {
            let mut n = 0;
            for (_, s) in &b.stmts {
                match s {
                    Stmt::Store { tensor, .. } if *tensor == tape_tid => n += 1,
                    Stmt::For { body, .. } | Stmt::While { body, .. } => {
                        n += count_tape_stores(body, tape_tid);
                    }
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        n += count_tape_stores(then_block, tape_tid);
                        n += count_tape_stores(else_block, tape_tid);
                    }
                    _ => {}
                }
            }
            n
        }
        fn and_depth(e: &PureExpr) -> usize {
            match e {
                PureExpr::Binary {
                    op: PureBinaryOp::LogicalAnd,
                    lhs,
                    rhs,
                    ..
                } => 1 + and_depth(lhs) + and_depth(rhs),
                _ => 0,
            }
        }
        for (_, s) in &block.stmts {
            match s {
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    ..
                } => {
                    let st_cnt = count_tape_stores(then_block, tape_tid);
                    if st_cnt > 0 {
                        out.push((cond.clone(), and_depth(cond)));
                    }
                    collect_tape_if_conds(then_block, tape_tid, out);
                    collect_tape_if_conds(else_block, tape_tid, out);
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    collect_tape_if_conds(body, tape_tid, out);
                }
                _ => {}
            }
        }
    }

    // 1. Unique-owner `K` tape structural + exact write-multiplicity evaluation across every
    //    `(vh, r)` for BOTH grouped & interleaved with `NV = 4, NK = 2, W = 32, T = 2`!
    fn collect_val_defs(
        block: &seismic_loop_ir::Block,
        lets: &mut HashMap<ValId, PureExpr>,
        divrems: &mut HashMap<ValId, (bool, PureExpr, PureExpr)>,
    ) {
        for (_, s) in &block.stmts {
            match s {
                Stmt::Let { dst, expr, .. } => {
                    lets.insert(*dst, expr.clone());
                }
                Stmt::DivRem {
                    dst,
                    is_rem,
                    lhs,
                    rhs,
                    ..
                } => {
                    divrems.insert(*dst, (*is_rem, lhs.clone(), rhs.clone()));
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    collect_val_defs(body, lets, divrems);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_val_defs(then_block, lets, divrems);
                    collect_val_defs(else_block, lets, divrems);
                }
                _ => {}
            }
        }
    }
    fn eval_pure_int(
        e: &PureExpr,
        axes: &HashMap<seismic_loop_ir::AxisId, i64>,
        params: &HashMap<ValId, i64>,
        lets: &HashMap<ValId, PureExpr>,
        divrems: &HashMap<ValId, (bool, PureExpr, PureExpr)>,
        extents: &HashMap<(TensorId, usize), i64>,
    ) -> i64 {
        use seismic_lang::reference_math::ReferenceScalar;
        match e {
            PureExpr::Const(ReferenceScalar::I32(v)) => i64::from(*v),
            PureExpr::Const(ReferenceScalar::U32(v)) => i64::from(*v),
            PureExpr::Const(ReferenceScalar::U64(v)) => *v as i64,
            PureExpr::Const(ReferenceScalar::Bool(b)) => i64::from(*b),
            PureExpr::Axis(ax) => *axes.get(ax).unwrap_or(&0),
            PureExpr::Extent { tensor, axis } => *extents.get(&(*tensor, *axis)).unwrap_or(&2),
            PureExpr::Cast { arg, .. } => {
                eval_pure_int(arg, axes, params, lets, divrems, extents)
            }
            PureExpr::Val(v) => {
                if let Some(&pv) = params.get(v) {
                    return pv;
                }
                if let Some(le) = lets.get(v) {
                    return eval_pure_int(le, axes, params, lets, divrems, extents);
                }
                if let Some((is_rem, lhs, rhs)) = divrems.get(v) {
                    let l = eval_pure_int(lhs, axes, params, lets, divrems, extents);
                    let r = eval_pure_int(rhs, axes, params, lets, divrems, extents).max(1);
                    return if *is_rem { l % r } else { l / r };
                }
                0
            }
            PureExpr::Binary { op, lhs, rhs, .. } => {
                let l = eval_pure_int(lhs, axes, params, lets, divrems, extents);
                let r = eval_pure_int(rhs, axes, params, lets, divrems, extents);
                match op {
                    PureBinaryOp::Add => l + r,
                    PureBinaryOp::Sub => l - r,
                    PureBinaryOp::Mul => l * r,
                    PureBinaryOp::Eq => i64::from(l == r),
                    PureBinaryOp::Ne => i64::from(l != r),
                    PureBinaryOp::Lt => i64::from(l < r),
                    PureBinaryOp::Le => i64::from(l <= r),
                    PureBinaryOp::Gt => i64::from(l > r),
                    PureBinaryOp::Ge => i64::from(l >= r),
                    PureBinaryOp::LogicalAnd => i64::from(l != 0 && r != 0),
                    PureBinaryOp::LogicalOr => i64::from(l != 0 || r != 0),
                    _ => 0,
                }
            }
            _ => 0,
        }
    }

    for grouped in [true, false] {
        let mut b = StagedBindings::default();
        b.consts.insert("GROUPED".into(), ConstValue::Bool(grouped));
        b.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        b.reprs.insert("A".into(), f32_r);
        b.reprs.insert("RN".into(), f32_r);
        let (lifted, param_names, dim_names, loop_prog, _) =
            compile_cpu("recurrent.seismic", "gated_delta", b);
        let tape_tid = lifted
            .param_tensors
            .iter()
            .find_map(|(pid, tid)| {
                param_names
                    .get(pid)
                    .filter(|n| n.as_str() == "tape")
                    .map(|_| *tid)
            })
            .expect("tape tensor");

        // Locate the top-level suffix MatrixScan `Stmt::For` that writes `tape_tid`.
        let suffix_for = loop_prog
            .body
            .stmts
            .iter()
            .rev()
            .find_map(|(_, s)| match s {
                Stmt::For { axis, body, .. } => {
                    let mut cs = Vec::new();
                    collect_tape_if_conds(body, tape_tid, &mut cs);
                    if cs.iter().any(|(_, d)| *d >= 2) {
                        Some((*axis, body, cs))
                    } else {
                        None
                    }
                }
                _ => None,
            })
            .unwrap_or_else(|| {
                panic!("grouped={grouped}: missing fissioned suffix MatrixScan with unique-owner K tape guard")
            });
        let (cta_ax, suffix_body, conds) = suffix_for;
        let decay_cond = conds
            .iter()
            .find(|(_, d)| *d == 1)
            .map(|(c, _)| c.clone())
            .expect("decay tape guard (and_depth == 1)");
        let k_cond = conds
            .iter()
            .find(|(_, d)| *d >= 2)
            .map(|(c, _)| c.clone())
            .expect("unique-owner K tape guard (and_depth >= 2)");

        // Bind concrete dims: B=1, NK=2, NV=4, W=32, T=2, M=3, C=4, S=2.
        let known_params: std::collections::HashSet<ValId> =
            lifted.param_scalars.values().copied().collect();
        let dim_vals: HashMap<&str, i64> = [
            ("M", 3),
            ("B", 1),
            ("S", 2),
            ("NK", 2),
            ("NV", 4),
            ("W", 32),
            ("C", 4),
            ("T", 2),
        ]
        .into_iter()
        .collect();
        let mut params: HashMap<ValId, i64> = HashMap::new();
        let mut d_cur = 0usize;
        for p in &loop_prog.params {
            if let RegionParam::Scalar(vid, _) = *p {
                if !known_params.contains(&vid) {
                    if let Some(dn) = dim_names.get(d_cur) {
                        if let Some(&val) = dim_vals.get(dn.as_str()) {
                            params.insert(vid, val);
                        }
                    }
                    d_cur += 1;
                }
            }
        }
        let mut lets = HashMap::new();
        let mut divrems = HashMap::new();
        collect_val_defs(suffix_body, &mut lets, &mut divrems);
        let mut extents = HashMap::new();
        extents.insert((tape_tid, 1), 2i64); // T = 2

        // Evaluate `decay_cond` and `k_cond` across EVERY CTA `flat_idx = vh * W + r`
        // for `(vh in 0..4, r in 0..32)` at suffix token `t_idx = 0 < T`.
        let mut decay_writes_per_vh = [0usize; 4];
        let mut k_writes_per_kh = [0usize; 2];
        for vh in 0..4usize {
            let kh = if grouped { vh / 2 } else { vh % 2 };
            for r in 0..32usize {
                let mut axes = HashMap::new();
                axes.insert(cta_ax, (vh * 32 + r) as i64);
                // The suffix token axis defaults to zero.
                if eval_pure_int(&decay_cond, &axes, &params, &lets, &divrems, &extents) != 0 {
                    decay_writes_per_vh[vh] += 1;
                }
                if eval_pure_int(&k_cond, &axes, &params, &lets, &divrems, &extents) != 0 {
                    k_writes_per_kh[kh] += 1;
                }
            }
        }
        assert_eq!(
            decay_writes_per_vh,
            [1, 1, 1, 1],
            "grouped={grouped}: decay tape must be written EXACTLY once per vh"
        );
        assert_eq!(
            k_writes_per_kh,
            [1, 1],
            "grouped={grouped}: shared K tape must be written EXACTLY once per kh (zero multi-CTA races!)"
        );
    }

    // 2. State parity for both power-of-two and non-power-of-two widths.
    {
        let mut b = StagedBindings::default();
        b.consts.insert("GROUPED".into(), ConstValue::Bool(true));
        b.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        b.reprs.insert("A".into(), f32_r);
        b.reprs.insert("RN".into(), f32_r);
        let (lifted, param_names, dim_names, loop_prog, artifact) =
            compile_cpu("recurrent.seismic", "gated_delta", b);

        for w in [256usize, 288usize] {
            let m = 2usize;
            let b_slots = 1usize;
            let s_banks = 2usize;
            let nk = 1usize;
            let nv = 2usize;
            let c_conv = 4usize;
            let t_tape = 2usize;
            let split = 1usize;
            let ch = (2 * nk + nv) * w;
            let proj_cols = ch + nv * w + 2 * nv;
            let tape_cols = nv * w + nk * w + nv;
            let win_rows = c_conv - 1 + t_tape;
            let norm_eps = 1e-6f32;
            let eps = 1e-6f32;

            let projection: Vec<f32> = (0..m * proj_cols)
                .map(|i| (((i * 29 + 7) % 71) as f32 - 35.0) * 0.02)
                .collect();
            let convolution: Vec<f32> = (0..ch * c_conv)
                .map(|i| (((i * 13 + 3) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let rate = vec![-0.5f32, -0.8];
            let time_bias = vec![0.1f32, -0.2];
            let recurrent_norm: Vec<f32> = (0..w).map(|c| 0.9 + 0.001 * (c as f32)).collect();
            let mut window = vec![0.0f32; s_banks * win_rows * ch];
            for i in 0..win_rows * ch {
                window[i] = (((i * 19 + 5) % 53) as f32 - 26.0) * 0.02;
            }
            let mut delta = vec![0.0f32; s_banks * nv * w * w];
            for i in 0..nv * w * w {
                delta[i] = (((i * 11 + 1) % 37) as f32 - 18.0) * 0.01;
            }
            let tape = vec![0.0f32; s_banks * t_tape * tape_cols];

            let mut ref_window = window.clone();
            let mut ref_delta = delta.clone();
            let mut ref_tape = tape.clone();
            let ref_out = ref_gated_delta_step(
                true,
                m,
                nk,
                nv,
                w,
                c_conv,
                t_tape,
                0,
                0,
                1,
                split,
                &projection,
                &convolution,
                &rate,
                &time_bias,
                &recurrent_norm,
                &mut ref_window,
                &mut ref_delta,
                &mut ref_tape,
                norm_eps,
                eps,
            );
            let res = execute_artifact_cpu_named(
                &lifted,
                &param_names,
                &dim_names,
                &loop_prog,
                &artifact,
                &[
                    ("projection", f32_to_bytes(&projection), vec![m, proj_cols]),
                    ("convolution", f32_to_bytes(&convolution), vec![ch, c_conv]),
                    ("rate", f32_to_bytes(&rate), vec![nv]),
                    ("time_bias", f32_to_bytes(&time_bias), vec![nv]),
                    ("recurrent_norm", f32_to_bytes(&recurrent_norm), vec![w]),
                    (
                        "segments",
                        u64_to_bytes(&[pack_range(0, m as u32)]),
                        vec![b_slots],
                    ),
                    ("stop", u32_to_bytes(&[split as u32]), vec![b_slots]),
                    ("previous_bank", u32_to_bytes(&[0]), vec![b_slots]),
                    ("previous_tape", u32_to_bytes(&[0]), vec![b_slots]),
                    ("following_bank", u32_to_bytes(&[1]), vec![b_slots]),
                    ("window", f32_to_bytes(&window), vec![s_banks, win_rows, ch]),
                    ("delta", f32_to_bytes(&delta), vec![s_banks, nv, w, w]),
                    (
                        "tape",
                        f32_to_bytes(&tape),
                        vec![s_banks, t_tape, tape_cols],
                    ),
                    (
                        "out",
                        f32_to_bytes(&vec![0.0f32; m * nv * w]),
                        vec![m, nv, w],
                    ),
                ],
                &[
                    ("M", m as i64),
                    ("B", b_slots as i64),
                    ("S", s_banks as i64),
                    ("NK", nk as i64),
                    ("NV", nv as i64),
                    ("W", w as i64),
                    ("C", c_conv as i64),
                    ("T", t_tape as i64),
                    ("slab_banks", s_banks as i64),
                ],
                &[("norm_eps", norm_eps), ("eps", eps)],
            );
            let max_err = |a: &[f32], b: &[f32]| -> f32 {
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max)
            };
            let out_err = max_err(&bytes_to_f32(&res["out"]), &ref_out);
            let delta_err = max_err(&bytes_to_f32(&res["delta"]), &ref_delta);
            let tape_err = max_err(&bytes_to_f32(&res["tape"]), &ref_tape);
            let win_err = max_err(&bytes_to_f32(&res["window"]), &ref_window);
            eprintln!(
                "[gated_delta W={w} boundary parity] out={out_err:.3e} delta={delta_err:.3e} tape={tape_err:.3e} win={win_err:.3e}"
            );
            assert!(out_err < 1e-4, "W={w} out_err={out_err}");
            assert!(delta_err < 1e-4, "W={w} delta_err={delta_err}");
            assert!(tape_err < 1e-4, "W={w} tape_err={tape_err}");
            assert!(win_err < 1e-4, "W={w} win_err={win_err}");
        }
    }

    // 3. Vulkan X grid-striding above 65535 (`max_grid_dim = [65535, 65535, 65535]`,
    //    `B = 16, NV = 32, W = 128` -> `B * NV * W = 65536 > 65535`).
    {
        let f16_r = registry::representation("f16").expect("f16");
        let mut b = StagedBindings::default();
        b.consts.insert("GROUPED".into(), ConstValue::Bool(true));
        b.consts.insert(
            "GATE_FN".into(),
            ConstValue::EnumVariant {
                enum_name: "GateFunction".into(),
                ordinal: 0,
            },
        );
        b.reprs.insert("A".into(), f16_r);
        b.reprs.insert("RN".into(), f16_r);
        let src = computations_src("recurrent.seismic");
        let ast = parse_module(&src).expect("parse");
        let checked = check_module(&src, &ast).expect("check");
        let mono = monomorphize_entry(
            &checked,
            "gated_delta",
            b,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("mono");
        let lifted = lift_monomorphized_entry(&mono).expect("lift");
        let dim_names: Vec<String> = mono
            .entry
            .schema
            .dimensions
            .iter()
            .map(|d| d.name.clone())
            .collect();
        let exact = |v: f64, u: RateUnits| {
            EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
        };
        let target_vk_65k = DeviceSpec::try_new(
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
        .expect("valid Vulkan 65k DeviceSpec");
        let caps_vk = TargetCapabilities::from_backend(
            BackendTarget::Vulkan {
                subgroup_size: 64,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: true,
                has_bf16: true,
            },
            1,
        );
        let opts =
            ScheduleProgramOptions::for_tests().with_precision(lifted.program.precision.clone());
        let (artifact, lowered, _, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target_vk_65k, &opts.clone().with_row_range(1..u64::from(caps_vk.batch_m) + 1))
                .expect("schedule gated_delta on vulkan-65535-cap");
        let loop_prog = &lowered.program;
        let known_params: std::collections::HashSet<ValId> =
            lifted.param_scalars.values().copied().collect();
        let big_dims: HashMap<&str, i64> = [
            ("M", 64),
            ("B", 16),
            ("S", 32),
            ("NK", 16),
            ("NV", 32),
            ("W", 128),
            ("C", 4),
            ("T", 2),
        ]
        .into_iter()
        .collect();
        let mut param_vals: HashMap<ValId, i64> = HashMap::new();
        let mut d_cur = 0usize;
        for p in &loop_prog.params {
            if let RegionParam::Scalar(vid, _) = *p {
                if !known_params.contains(&vid) {
                    if let Some(dn) = dim_names.get(d_cur) {
                        if let Some(&val) = big_dims.get(dn.as_str()) {
                            param_vals.insert(vid, val);
                        }
                    }
                    d_cur += 1;
                }
            }
        }
        let ext_map: HashMap<(TensorId, usize), i64> = HashMap::new();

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
            .filter(|d| d.role == seismic_loop_ir::TensorRole::Scratch)
            .collect();
        // Use real references and the selected target's shared memory.
        // Declaring every scratch live on every launch prevents promotion.
        let kernel_refs = seismic_schedule::scratch::collect_all_kernel_refs(loop_prog, &kernels);
        let ws_plan = seismic_schedule::plan_program_scratch_workspace_with_smem_cap(
            loop_prog,
            artifact.dag_scratch_plans(),
            &kernels,
            &scratch_decls,
            &std::collections::HashSet::new(),
            &kernel_refs,
            seismic_schedule::physics::device_avail_smem_per_cta(&target_vk_65k),
            target_vk_65k.capabilities().storage.workgroup_16bit,
        ).unwrap();
        let mut ctx = LoweringContext::default().with_program(loop_prog);
        ctx.policy.precision = lifted.program.precision.clone();
        ctx.policy.supports_in_dispatch_host_poll = true;
        let ws_packed_tids: std::collections::HashSet<TensorId> = artifact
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
        let mut next_buf = 0usize;
        let mut next_word = 0usize;
        for t in &loop_prog.tensors {
            if t.role != seismic_loop_ir::TensorRole::Scratch && !ws_packed_tids.contains(&t.id) {
                ctx.abi.tensor_ordinals.insert(t.id, next_buf);
                next_buf += 1;
                if t.view.slab.is_some() {
                    ctx.abi.slab_rows_words.insert(t.id, next_word);
                    next_word += 1;
                }
            }
        }
        for p in &loop_prog.params {
            if let RegionParam::Scalar(vid, _) = *p {
                ctx.abi.param_words.insert(vid, next_word);
                next_word += 1;
            }
        }
        for t in &loop_prog.tensors {
            if t.role == seismic_loop_ir::TensorRole::Scratch && !ws_packed_tids.contains(&t.id) {
                ctx.abi.tensor_ordinals.insert(t.id, next_buf);
                next_buf += 1;
            }
        }
        let ws_ord = next_buf;
        for &tid in &ws_packed_tids {
            ctx.abi.tensor_ordinals.insert(tid, ws_ord);
        }

        let mut capped_count = 0usize;
        for (kidx, kernel) in kernels.iter().enumerate() {
            let g = match kernel.grid() {
                DispatchGrid::Direct([gx, gy, gz]) => [
                    eval_sym(gx, &ext_map, &param_vals),
                    eval_sym(gy, &ext_map, &param_vals),
                    eval_sym(gz, &ext_map, &param_vals),
                ],
                _ => [0, 0, 0],
            };
            assert!(
                g[0] <= 65535 && g[1] <= 65535 && g[2] <= 65535,
                "Vulkan 65535 cap exceeded on k{kidx}: grid={g:?}"
            );
            if g[0] == 65535 {
                capped_count += 1;
            }
            let layout = LaunchScratchBinding::from_workspace_plan(
                kidx,
                Some(ws_ord),
                &ws_plan,
                artifact.dag_scratch_plans(),
                None,
            );
            let spv = SpirvEmitter::new(
                SpirvTarget::vulkan_1_3_coop_mat(),
                &format!("gd_vk65k_k{kidx}"),
                ctx.abi.direct_launch_abi(),
            );
            lower_scheduled_kernel_with_scratch(&spv, kernel, &ctx, Some(layout))
                .unwrap_or_else(|e| panic!("vk65k k{kidx} SPIR-V lower failed: {e}"));
            assert!(!spv.finish().words.is_empty());
        }
        assert!(
            capped_count >= 3,
            "expected >= 3 grid-strided Vulkan 65535-capped scan kernels when B*NV*W=65536, got {capped_count}"
        );
    }
}
#[test]
fn attention_relative_projection_bf16_decode_and_prefill() {
    let mut bindings = StagedBindings::default();
    bindings
        .reprs
        .insert("A".into(), registry::representation("bf16").unwrap());
    bindings.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    for (name, present) in [
        ("gate", false),
        ("rel_query", true),
        ("rel_proj", true),
        ("rel_bias", false),
        ("sinks", false),
    ] {
        bindings.optional_ports.insert(name.into(), present);
    }
    let (lifted, names, dims, program, artifact) =
        compile_cpu("attention.seismic", "attention_rel_bias", bindings);
    let bf16 = |xs: &[f32]| -> Vec<u8> {
        xs.iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    };
    for m in [1usize, 4] {
        let w = 8;
        let q = vec![0.5f32; m * w];
        let keys: Vec<_> = (0..m * w).map(|i| (i / w) as f32 * 0.25).collect();
        let values: Vec<_> = (0..m * w).map(|i| (i + 1) as f32 / 16.0).collect();
        let rel: Vec<_> = (0..m).map(|i| i as f32 * 0.5).collect();
        let spans: Vec<_> = (0..m).map(|r| pack_range(0, (r + 1) as u32)).collect();
        let results = execute_artifact_cpu_named(
            &lifted,
            &names,
            &dims,
            &program,
            &artifact,
            &[
                ("query", bf16(&q), vec![m, 1, 1, w]),
                ("fresh_k", bf16(&keys), vec![m, 1, w]),
                ("fresh_v", bf16(&values), vec![m, 1, w]),
                ("rel_query", bf16(&vec![1.0; m]), vec![m, 1, 1, 1]),
                ("rel_proj", bf16(&rel), vec![m, 1]),
                ("visible", u64_to_bytes(&vec![0; m]), vec![m, 1]),
                ("fresh", u64_to_bytes(&spans), vec![m]),
                (
                    "destinations",
                    u32_to_bytes(&(0..m as u32).collect::<Vec<_>>()),
                    vec![m],
                ),
                ("history_k", vec![0; m * w * 2], vec![m, 1, w]),
                ("history_v", vec![0; m * w * 2], vec![m, 1, w]),
                ("out", vec![0; m * w * 2], vec![m, 1, 1, w]),
            ],
            &[
                ("M", m as i64),
                ("T", m as i64),
                ("KV", 1),
                ("G", 1),
                ("W", w as i64),
                ("EXT", 1),
                ("DR", 1),
                ("RE", m as i64),
                ("U", 1),
                ("SK", 1),
                ("R", 1),
                ("slab_rows", m as i64),
            ],
            &[("scale", 0.25)],
        );
        assert_eq!(results["history_k"], bf16(&keys));
        assert_eq!(results["history_v"], bf16(&values));
        for (i, pair) in results["out"].chunks_exact(2).enumerate() {
            let row = i / w;
            let actual = f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16);
            let mut sum = 0.0;
            let mut denominator = 0.0;
            for source in 0..=row {
                let dot = (0..w)
                    .map(|c| q[row * w + c] * keys[source * w + c])
                    .sum::<f32>();
                let weight = (dot * 0.25 + rel[row - source]).exp();
                sum += weight * values[source * w + i % w];
                denominator += weight;
            }
            assert!(
                (actual - sum / denominator).abs() < 0.008,
                "M={m} element {i}"
            );
        }
    }
}

#[test]
fn vision_attention_f16_span_parity() {
    for normalized in [false, true] {
        check_vision_span(normalized);
    }
}

fn check_vision_span(normalized: bool) {
    let mut bindings = StagedBindings::default();
    bindings
        .reprs
        .insert("A".into(), registry::representation("f16").unwrap());
    bindings
        .consts
        .insert("UNIT_SCALE".into(), ConstValue::Bool(false));
    for name in ["query_norm", "key_norm"] {
        bindings.optional_ports.insert(name.into(), normalized);
    }
    bindings.optional_ports.insert("value_norm".into(), false);
    bindings.optional_ports.insert("spans".into(), true);
    let (lifted, names, dims, program, artifact) =
        compile_cpu("vision.seismic", "vision_attention", bindings);
    let (m, kv, w) = (4usize, 16usize, 64usize);
    let row_width = kv * w;
    let data = |i: usize| (i % 17) as f32 / 8.0 - 1.0;
    let fp16 = |x: f32| ref_f32_to_f16_bits(x).to_le_bytes();
    let results = execute_artifact_cpu_named(
        &lifted,
        &names,
        &dims,
        &program,
        &artifact,
        &[
            ("query", (0..m * row_width).flat_map(|i| {
                fp16(if i / row_width % 2 == 1 && i % w == 0 { 1.0 } else { 0.0 })
            }).collect(), vec![m, kv, w]),
            ("key", (0..m * row_width).flat_map(|i| {
                fp16(if i / row_width % 2 == 1 && i % w == 0 { 8.0 } else { 0.0 })
            }).collect(), vec![m, kv, w]),
            ("query_norm", f32_to_bytes(&vec![0.25; w]), vec![w]),
            ("key_norm", f32_to_bytes(&vec![1.0; w]), vec![w]),
            (
                "value",
                (0..m * row_width).flat_map(|i| fp16(data(i))).collect(),
                vec![m, kv, w],
            ),
            (
                "coordinates",
                i32_to_bytes(&[0, 0, 0, 1, 1, 0, 1, 1]),
                vec![m, 2],
            ),
            (
                "spans",
                u64_to_bytes(&[
                    pack_range(0, 2),
                    pack_range(0, 2),
                    pack_range(2, 4),
                    pack_range(2, 4),
                ]),
                vec![m],
            ),
            ("out", vec![0; 2 * m * row_width], vec![m, kv, w]),
        ],
        &[("M", 4), ("KV", 16), ("G", 1), ("P", 16)],
        &[("log_base", 0.0), ("eps", 1e-6)],
    );
    // Even queries produce the exact mean. Odd queries have logits [0, 1].
    // With norms enabled their query becomes 2 after fp16 rounding and the
    // key stays 8, so the logits become [0, 2].
    for (i, pair) in results["out"].chunks_exact(2).enumerate() {
        let start = i / (2 * row_width) * (2 * row_width) + i % row_width;
        let (a, b) = (data(start), data(start + row_width));
        if i / row_width % 2 == 0 {
            assert_eq!(pair, fp16((a + b) * 0.5), "vision span output {i}");
        } else {
            let weight = if normalized { 2.0f32 } else { 1.0f32 }.exp();
            let expected = (a + b * weight) / (1.0 + weight);
            let got = ref_f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
            assert!((got - expected).abs() < 0.0005, "vision span output {i}: {got} vs {expected}");
        }
    }
}

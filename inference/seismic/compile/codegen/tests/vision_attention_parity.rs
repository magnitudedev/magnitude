//! End-to-end execution parity tests for `vision_attention`
//! (`A = f16`, `KV = 16, G = 1, P = 16, NQ = 0, NV = 0, WS = 1`)
//! comparing:
//! 1. `seismic_lang::interp::Interpreter` (ground-truth oracle)
//! 2. `seismic_loop_ir::eval_program` (lifted + optimized LoopIR)
//! 3. Scheduled CUDA SM120 kernels lowered to `CpuSimdEmitter` and executed on
//!    `CpuExecMemory` with `plan_program_scratch_workspace`, covering both
//!    `log_base != 0.0` (rotary `then` branch) and `log_base == 0.0` (`else` branch)
//!    so `Stmt::If` tensor joins (`q = vision_rotate(...)`, `k = vision_rotate(...)`)
//!    are verified end-to-end.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchLayout, LoweringContext,
};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::interp::{Arg, Interpreter, OutcomeValue, TensorData};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::interp::{eval_program, InterpArg, InterpTensor, InterpValue};
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{
    AdmitContract, LoopProgram, RegionParam, RegionValue, Stmt, SymExpr, TensorId, TensorRole,
    ValId,
};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{
    plan_program_scratch_workspace, schedule_program, DispatchGrid, ScheduledKernel,
    ScheduledNodeKind, StepNode, TargetContext, SM120_NVFP4_MMA,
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

fn load_corpus() -> CheckedModule {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap_or_else(|e| panic!("failed to load corpus: {e}"))
        .module
}

fn sm120_target() -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: "sm120-cuda".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 99 * 1024,
        max_regs_per_thread: 256,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![
            SM120_NVFP4_MMA,
            MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            },
            MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::BF16,
                b: MmaElem::BF16,
                acc: MmaElem::F32,
                block_scaled: false,
            },
        ],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m: 1,
    };
    (target, caps)
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - exp);
        return sign | (((m + 0x1000) >> 13) as u16);
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | (((mant + 0x1000) >> 13) as u16)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

fn eval_sym(expr: &SymExpr, shapes: &HashMap<TensorId, Vec<u64>>) -> u64 {
    match expr {
        SymExpr::Const(v) => (*v).max(0) as u64,
        SymExpr::Extent { tensor, axis } => shapes[tensor][*axis],
        SymExpr::Add(a, b) => eval_sym(a, shapes) + eval_sym(b, shapes),
        SymExpr::Sub(a, b) => eval_sym(a, shapes).saturating_sub(eval_sym(b, shapes)),
        SymExpr::Mul(a, b) => eval_sym(a, shapes) * eval_sym(b, shapes),
        SymExpr::FloorDiv(a, b) => eval_sym(a, shapes) / eval_sym(b, shapes),
        SymExpr::CeilDiv(a, b) => eval_sym(a, shapes).div_ceil(eval_sym(b, shapes)),
        SymExpr::Max(a, b) => eval_sym(a, shapes).max(eval_sym(b, shapes)),
        SymExpr::Min(a, b) => eval_sym(a, shapes).min(eval_sym(b, shapes)),
        other => panic!("unexpected SymExpr: {other:?}"),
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
            ScheduledNodeKind::ChunkedWy { .. } => {}
            ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                tensors.insert(spec.src_tensor);
                tensors.insert(spec.dst_scratch_tensor);
            }
        }
    }
    (vals, tensors)
}

fn run_vision_attention_case(
    module: &CheckedModule,
    log_base: f32,
    unit_scale: i32,
) {
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "vision_attention")
        .expect("vision_attention entry");
    let bindings = ElementBindings::new().bind("A", dense(DType::F16));
    let entry = module
        .entry(info.id, &bindings)
        .expect("instantiate vision_attention[A=f16]");

    let statics: BTreeMap<String, u64> = [
        ("KV".to_string(), 16),
        ("G".to_string(), 1),
        ("P".to_string(), 16),
        ("NQ".to_string(), 0),
        ("NV".to_string(), 0),
        ("WS".to_string(), 1),
    ]
    .into_iter()
    .collect();

    let prog: LoopProgram = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
        .expect("lift vision_attention");

    let m = 4usize;
    let kv = 16usize;
    let g = 1usize;
    let p = 16usize;
    let d = 4 * p; // 64
    let h = kv * g; // 16
    let ws = 1usize;

    let q_f16: Vec<u16> = (0..m * h * d)
        .map(|i| f32_to_f16_bits(((i as f32 * 0.17).sin()) * 0.6))
        .collect();
    let k_f16: Vec<u16> = (0..m * kv * d)
        .map(|i| f32_to_f16_bits(((i as f32 * 0.23 + 0.3).cos()) * 0.6))
        .collect();
    let v_f16: Vec<u16> = (0..m * kv * d)
        .map(|i| f32_to_f16_bits(((i as f32 * 0.13 - 0.2).sin()) * 0.7))
        .collect();
    let q_f64: Vec<f64> = q_f16.iter().map(|&b| f16_bits_to_f32(b) as f64).collect();
    let k_f64: Vec<f64> = k_f16.iter().map(|&b| f16_bits_to_f32(b) as f64).collect();
    let v_f64: Vec<f64> = v_f16.iter().map(|&b| f16_bits_to_f32(b) as f64).collect();

    let coords_i32: Vec<i32> = vec![0, 0, 0, 1, 1, 0, 1, 1];
    let spans_i32: Vec<i32> = vec![0, 2, 0, 2, 2, 4, 2, 4];
    let epsilon: f32 = 1e-6;

    // 1. Oracle via seismic-lang Interpreter.
    let mut oracle = Interpreter::new(&entry);
    let o_q = oracle.add_tensor(TensorData::dense(DType::F16, vec![m, h, d], q_f64));
    let o_k = oracle.add_tensor(TensorData::dense(DType::F16, vec![m, kv, d], k_f64));
    let o_v = oracle.add_tensor(TensorData::dense(DType::F16, vec![m, kv, d], v_f64));
    let o_qn = oracle.add_tensor(TensorData::dense(DType::F32, vec![0, d], vec![]));
    let o_kn = oracle.add_tensor(TensorData::dense(DType::F32, vec![0, d], vec![]));
    let o_vn = oracle.add_tensor(TensorData::dense(DType::F32, vec![0, d], vec![]));
    let o_coords = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![m, 2],
        coords_i32.iter().map(|&x| x as f64).collect(),
    ));
    let o_spans = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![ws, m, 2],
        spans_i32.iter().map(|&x| x as f64).collect(),
    ));
    let oracle_res = oracle
        .run(&[
            Arg::Tensor(o_q),
            Arg::Tensor(o_k),
            Arg::Tensor(o_v),
            Arg::Tensor(o_qn),
            Arg::Tensor(o_kn),
            Arg::Tensor(o_vn),
            Arg::Tensor(o_coords),
            Arg::Tensor(o_spans),
            Arg::Scalar(ReferenceScalar::F32(log_base.to_bits())),
            Arg::Scalar(ReferenceScalar::F32(epsilon.to_bits())),
            Arg::Scalar(ReferenceScalar::I32(unit_scale)),
        ])
        .expect("oracle run vision_attention");
    let oracle_binding = oracle_res.results().next().expect("oracle result");
    let oracle_out = match oracle_binding.value() {
        OutcomeValue::Tensor(t) => t,
        _ => panic!("unexpected oracle result"),
    };
    let expected: Vec<f32> = (0..m * h * d)
        .map(|i| oracle_out.read(i).expect("oracle read") as f32)
        .collect();

    // 2. LoopIR reference interpreter check.
    {
        let f16_repr = dense(DType::F16);
        let f32_repr = dense(DType::F32);
        let i32_repr = dense(DType::I32);
        let to_f16_sc = |xs: &[u16]| -> Vec<ReferenceScalar> {
            xs.iter().map(|&b| ReferenceScalar::F16(b)).collect()
        };
        let ir_out = eval_program(
            &prog,
            &[
                InterpArg::Tensor(InterpTensor::from_scalars(
                    f16_repr,
                    vec![m, h, d],
                    to_f16_sc(&q_f16),
                )),
                InterpArg::Tensor(InterpTensor::from_scalars(
                    f16_repr,
                    vec![m, kv, d],
                    to_f16_sc(&k_f16),
                )),
                InterpArg::Tensor(InterpTensor::from_scalars(
                    f16_repr,
                    vec![m, kv, d],
                    to_f16_sc(&v_f16),
                )),
                InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![0, d], vec![])),
                InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![0, d], vec![])),
                InterpArg::Tensor(InterpTensor::from_scalars(f32_repr, vec![0, d], vec![])),
                InterpArg::Tensor(InterpTensor::from_scalars(
                    i32_repr,
                    vec![m, 2],
                    coords_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
                )),
                InterpArg::Tensor(InterpTensor::from_scalars(
                    i32_repr,
                    vec![ws, m, 2],
                    spans_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
                )),
                InterpArg::Scalar(ReferenceScalar::F32(log_base.to_bits())),
                InterpArg::Scalar(ReferenceScalar::F32(epsilon.to_bits())),
                InterpArg::Scalar(ReferenceScalar::I32(unit_scale)),
            ],
        );
        let InterpValue::Tensor(ref ir_t) = ir_out.result else {
            panic!("expected tensor result from LoopIR eval_program");
        };
        for (i, sc) in ir_t.data.iter().enumerate() {
            let ReferenceScalar::F16(bits) = *sc else {
                panic!("expected F16");
            };
            let diff = (f16_bits_to_f32(bits) - expected[i]).abs();
            assert!(
                !diff.is_nan() && diff <= 1e-3,
                "LoopIR eval_program mismatch at idx {i} (log_base={log_base}, unit_scale={unit_scale}): diff={diff}"
            );
        }
    }

    // 3. Verify full CUDA SM120 PTX lowering succeeds cleanly.
    {
        let (full_target, full_caps) = sm120_target();
        let full_art = schedule_program(&prog, &full_target, full_caps)
            .expect("schedule full SM120 vision_attention");
        let full_ks: Vec<_> = full_art
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let mut full_ctx = LoweringContext::default().with_program(&prog);
        let scratch_decls: Vec<_> = prog
            .tensors
            .iter()
            .filter(|t| t.role == TensorRole::Scratch)
            .collect();
        let krefs: Vec<_> = full_ks
            .iter()
            .map(|k| collect_kernel_refs(k, &full_ctx))
            .collect();
        let ws_plan = plan_program_scratch_workspace(
            &prog,
            full_art.dag_scratch_plans(),
            &full_ks,
            &scratch_decls,
            &HashSet::new(),
            &krefs,
        )
        .expect("plan full SM120 scratch");
        let mut next_ord = 0usize;
        for decl in &prog.tensors {
            if decl.role != TensorRole::Scratch {
                full_ctx.abi.tensor_ordinals.insert(decl.id, next_ord);
                next_ord += 1;
            }
        }
        let ws_ord = next_ord;
        for decl in &scratch_decls {
            full_ctx.abi.tensor_ordinals.insert(decl.id, ws_ord);
        }
        let mut next_param = 0usize;
        for decl in &prog.tensors {
            if decl.role != TensorRole::Scratch {
                for ax in 0..decl.view.extents.len() {
                    full_ctx.abi.extent_params.insert((decl.id, ax), next_param);
                    next_param += 1;
                }
            }
        }
        for p in &prog.params {
            if let RegionParam::Scalar(vid, _) = p {
                full_ctx.abi.param_words.insert(*vid, next_param);
                next_param += 1;
            }
        }
        for (k_idx, (kernel, spec)) in full_ks.iter().zip(ws_plan.launch_specs.iter()).enumerate() {
            let layout = LaunchScratchLayout::from_dag_scratch_plan(
                &full_art.dag_scratch_plans()[spec.plan_index],
                spec.local_launch_idx,
                Some(ws_ord),
                spec.global_arena_base.clone(),
                spec.cta_privatization.clone(),
            )
            .expect("from_dag_scratch_plan")
            .with_intra_stage_allocations(&ws_plan.intra_stage_allocations)
            .with_intra_stage_shared_allocations(k_idx, &ws_plan.intra_stage_shared_allocations);
            let ptx = PtxEmitter::new(PtxArch::Sm120, &format!("vision_attention_sm120_k{k_idx}"), seismic_codegen::DirectLaunchAbi::new(16, 16));
            lower_scheduled_kernel_with_scratch(&ptx, kernel, &full_ctx, Some(&layout))
                .unwrap_or_else(|e| panic!("SM120 PTX lower k{k_idx} failed: {e}"));
        }
    }

    // 4. Schedule with 4-lane CTA so CpuSimdEmitter executes every thread of each CTA.
    let (mut target, caps) = sm120_target();
    target.max_threads_per_cta = 4;
    target.supported_subgroup_sizes = [4, 4];
    let artifact = schedule_program(&prog, &target, caps).expect("schedule vision_attention");
    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();

    let mut ctx = LoweringContext::default().with_program(&prog);
    let scratch_decls: Vec<_> = prog
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .collect();
    let kernel_refs: Vec<(HashSet<ValId>, HashSet<TensorId>)> = kernels
        .iter()
        .map(|k| collect_kernel_refs(k, &ctx))
        .collect();
    let ws_plan = plan_program_scratch_workspace(
        &prog,
        artifact.dag_scratch_plans(),
        &kernels,
        &scratch_decls,
        &HashSet::new(),
        &kernel_refs,
    )
    .expect("plan_program_scratch_workspace");

    let mut next_ord = 0usize;
    let mut ext_ordinals: HashMap<TensorId, usize> = HashMap::new();
    for decl in &prog.tensors {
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
    for decl in &prog.tensors {
        if decl.role != TensorRole::Scratch {
            for ax in 0..decl.view.extents.len() {
                ctx.abi.extent_params.insert((decl.id, ax), next_param);
                extent_params.insert((decl.id, ax), next_param);
                next_param += 1;
            }
        }
    }
    let mut base_params = CpuExecParams::default();
    let mut scalar_idx = 0usize;
    for p in &prog.params {
        if let RegionParam::Scalar(vid, dtype) = p {
            ctx.abi.param_words.insert(*vid, next_param);
            match dtype {
                DType::F32 => {
                    let v = if scalar_idx == 0 { log_base } else { epsilon };
                    base_params.f32_params.insert(next_param, v);
                }
                DType::I32 => {
                    base_params.u32_params.insert(next_param, unit_scale as u32);
                }
                other => panic!("unexpected scalar param dtype: {other:?}"),
            }
            scalar_idx += 1;
            next_param += 1;
        }
    }

    let layouts: Vec<LaunchScratchLayout> = ws_plan
        .launch_specs
        .iter()
        .enumerate()
        .map(|(k_idx, spec)| {
            LaunchScratchLayout::from_dag_scratch_plan(
                &artifact.dag_scratch_plans()[spec.plan_index],
                spec.local_launch_idx,
                Some(ws_ord),
                spec.global_arena_base.clone(),
                spec.cta_privatization.clone(),
            )
            .expect("from_dag_scratch_plan")
            .with_intra_stage_allocations(&ws_plan.intra_stage_allocations)
            .with_intra_stage_shared_allocations(k_idx, &ws_plan.intra_stage_shared_allocations)
        })
        .collect();

    let mut shapes: HashMap<TensorId, Vec<u64>> = HashMap::new();
    let param_shapes: Vec<Vec<u64>> = vec![
        vec![m as u64, h as u64, d as u64],
        vec![m as u64, kv as u64, d as u64],
        vec![m as u64, kv as u64, d as u64],
        vec![0, d as u64],
        vec![0, d as u64],
        vec![0, d as u64],
        vec![m as u64, 2],
        vec![ws as u64, m as u64, 2],
    ];
    let mut t_idx = 0usize;
    for p in &prog.params {
        if let RegionParam::Tensor(tid) = p {
            shapes.insert(*tid, param_shapes[t_idx].clone());
            t_idx += 1;
        }
    }
    let RegionValue::Tensor(out_tid) = prog.result else {
        panic!("expected tensor result");
    };
    shapes.insert(out_tid, vec![m as u64, h as u64, d as u64]);

    let ws_bytes = eval_sym(&ws_plan.total_workspace_bytes, &shapes).max(64) as usize;

    let mut mem = CpuExecMemory::new();
    let param_bytes: Vec<Vec<u8>> = vec![
        q_f16.iter().flat_map(|b| b.to_le_bytes()).collect(),
        k_f16.iter().flat_map(|b| b.to_le_bytes()).collect(),
        v_f16.iter().flat_map(|b| b.to_le_bytes()).collect(),
        vec![],
        vec![],
        vec![],
        coords_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        spans_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
    ];
    let mut p_idx = 0usize;
    for p in &prog.params {
        if let RegionParam::Tensor(tid) = p {
            let ord = ext_ordinals[tid];
            let mut buf = param_bytes[p_idx].clone();
            if buf.is_empty() {
                buf.resize(16, 0);
            }
            mem.set_bytes(ord, buf);
            p_idx += 1;
        }
    }
    let out_ord = ext_ordinals[&out_tid];
    mem.set_bytes(out_ord, vec![0u8; m * h * d * 2]);
    mem.set_bytes(ws_ord, vec![0u8; ws_bytes]);

    for ((tid, ax), &word_idx) in &extent_params {
        base_params
            .u32_params
            .insert(word_idx, shapes[tid][*ax] as u32);
    }

    for (k_idx, kernel) in kernels.iter().enumerate() {
        let kname = format!("vision_attention_k{k_idx}");
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &kname);
        lower_scheduled_kernel_with_scratch(&cpu, kernel, &ctx, Some(&layouts[k_idx]))
            .unwrap_or_else(|e| panic!("CPU lower {kname} failed: {e}"));
        let DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kernel.grid() else {
            panic!("expected Direct grid for {kname}");
        };
        let gx = eval_sym(gx_sym, &shapes) as u32;
        let gy = eval_sym(gy_sym, &shapes) as u32;
        let gz = eval_sym(gz_sym, &shapes) as u32;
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

    let out_bytes = mem.bytes(out_ord).expect("out buffer");
    let actual: Vec<f32> = out_bytes
        .chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();

    let mut max_diff = 0.0f32;
    let mut bad = 0usize;
    for i in 0..expected.len() {
        let diff = (expected[i] - actual[i]).abs();
        if diff.is_nan() || diff > 1e-2 {
            bad += 1;
        }
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert_eq!(
        bad, 0,
        "vision_attention mismatch (log_base={log_base}, unit_scale={unit_scale}): max_diff={max_diff}, bad={bad}/{}",
        expected.len()
    );
}

#[test]
fn vision_attention_f16_kv16_g1_p16_nq0_nv0_ws1_cuda_schedule_parity() {
    let module = load_corpus();
    // Rotary `then` branch + 1/sqrt(4P) scale.
    run_vision_attention_case(&module, 10000.0f32.ln(), 0);
    // Non-rotary `else` branch + unit scale.
    run_vision_attention_case(&module, 0.0, 1);
}

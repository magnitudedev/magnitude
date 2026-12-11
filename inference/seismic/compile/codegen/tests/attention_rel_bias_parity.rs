//! End-to-end 3-way execution parity and Metal MSL lowering tests for
//! `attention_rel_bias` (`A = bf16`, `KV = 2, G = 2, W = 32, DR = 16, RE = 16,
//! R = 1, EXT = 0, U = 0, SK = 0`) at both `M = 1` and `M = 4`.
//!
//! Compares:
//! 1. `seismic_lang::interp::Interpreter` (ground-truth `.seismic` oracle)
//! 2. `seismic_loop_ir::eval_program` (lifted + optimized LoopIR)
//! 3. Scheduled Apple Metal kernels lowered with `plan_program_scratch_workspace`
//!    and executed on `CpuSimdEmitter` + `CpuExecMemory`
//!
//! Also verifies `MslEmitter` lowers both `MslVersion::Metal3_2` and
//! `MslVersion::Metal4_0` under `seismic_codegen::DirectLaunchAbi` with scratch
//! workspace layout attached.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchLayout, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_lang::checked::SourceSet;
use seismic_lang::entry::ElementBindings;
use seismic_lang::interp::{Arg, Interpreter, OutcomeValue, TensorData};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::interp::{eval_program, InterpArg, InterpTensor, InterpValue};
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{
    AdmitContract, RegionParam, RegionValue, Stmt, SymExpr, TensorId, TensorRole, ValId,
};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{
    plan_program_scratch_workspace, schedule_program, DispatchGrid, ScheduledKernel,
    ScheduledNodeKind, StepNode, TargetContext,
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

fn apple_metal_target(batch_m: u32, gpu_family: u32) -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: format!("apple-metal-g{gpu_family}"),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 4,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![MmaSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        }],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family,
            has_simdgroup_matrix: true,
            has_nax_int8: gpu_family >= 10,
            has_bf16: true,
        },
        batch_m,
    };
    (target, caps)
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

fn bf16_slice_to_bytes(xs: &[u16]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32_slice_to_bytes(xs: &[i32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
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

fn run_attention_rel_bias_case(m: usize) {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "attention_rel_bias")
        .expect("attention_rel_bias entry");
    let entry = module
        .entry(info.id, &ElementBindings::new().bind("A", dense(DType::BF16)))
        .unwrap();

    // Inkling-2-Mini-NVFP4 geometry: KV=2, G=2, W=32, DR=16, RE=16, R=1, EXT=0, U=0, SK=0.
    let statics: BTreeMap<String, u64> = [
        ("KV".to_string(), 2),
        ("G".to_string(), 2),
        ("W".to_string(), 32),
        ("EXT".to_string(), 0),
        ("DR".to_string(), 16),
        ("RE".to_string(), 16),
        ("U".to_string(), 0),
        ("SK".to_string(), 0),
        ("R".to_string(), 1),
    ]
    .into_iter()
    .collect();
    let program = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
        .expect("try_lift_entry_with_statics");

    let t = 8usize;
    let kv = 2usize;
    let g = 2usize;
    let w = 32usize;
    let ext = 0usize;
    let dr = 16usize;
    let re = 16usize;
    let u = 0usize;
    let sk = 0usize;
    let r = 1usize;
    let h = kv * g;
    let slab_rows: u32 = t as u32;
    let scale: f32 = 1.0 / (w as f32).sqrt();
    let gate_function: i32 = 0;

    let query_bf16: Vec<u16> = (0..m * h * w)
        .map(|i| f32_to_bf16_bits(((i as f32 * 0.11).sin()) * 0.5))
        .collect();
    let key_bf16: Vec<u16> = (0..m * kv * w)
        .map(|i| f32_to_bf16_bits(((i as f32 * 0.13).cos()) * 0.5))
        .collect();
    let value_bf16: Vec<u16> = (0..m * kv * w)
        .map(|i| f32_to_bf16_bits((((i % w) as f32 * 0.17).sin()) * 0.5))
        .collect();
    let rel_query_bf16: Vec<u16> = (0..m * h * dr)
        .map(|i| f32_to_bf16_bits(((i as f32 * 0.07).cos()) * 0.4))
        .collect();
    let rel_proj_bf16: Vec<u16> = (0..re * dr)
        .map(|i| f32_to_bf16_bits(((i as f32 * 0.09).sin()) * 0.4))
        .collect();
    let hist_k_bf16 = vec![0u16; t * kv * w];
    let hist_v_bf16 = vec![0u16; t * kv * w];

    // Valid contract-compliant causal spans: visible=[0,0] (disjoint from destinations),
    // fresh=[0, row+1], destinations=[-1] (CPU-VM has no GPU slab address table).
    let mut visible_i32 = Vec::new();
    let mut fresh_i32 = Vec::new();
    let mut dest_i32 = Vec::new();
    for row in 0..m {
        visible_i32.push(0i32);
        visible_i32.push(0i32);
        fresh_i32.push(0i32);
        fresh_i32.push((row + 1) as i32);
        dest_i32.push(-1i32);
    }

    // 1. Ground-truth oracle via seismic-lang Interpreter.
    let to_f64 = |xs: &[u16]| -> Vec<f64> { xs.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect() };
    let mut oracle = Interpreter::new(&entry);
    let o_q = oracle.add_tensor(TensorData::dense(DType::BF16, vec![m, h, w], to_f64(&query_bf16)));
    let o_gate = oracle.add_tensor(TensorData::dense(DType::BF16, vec![m, h, u], vec![]));
    let o_k = oracle.add_tensor(TensorData::dense(DType::BF16, vec![m, kv, w], to_f64(&key_bf16)));
    let o_v = oracle.add_tensor(TensorData::dense(DType::BF16, vec![m, kv, w], to_f64(&value_bf16)));
    let o_rb = oracle.add_tensor(TensorData::dense(DType::F32, vec![m, h, ext], vec![]));
    let o_rq = oracle.add_tensor(TensorData::dense(DType::BF16, vec![m, h, dr], to_f64(&rel_query_bf16)));
    let o_rp = oracle.add_tensor(TensorData::dense(DType::BF16, vec![re, dr], to_f64(&rel_proj_bf16)));
    let o_sinks = oracle.add_tensor(TensorData::dense(DType::F32, vec![sk, h], vec![]));
    let o_vis = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![m, r, 2],
        visible_i32.iter().map(|&x| x as f64).collect(),
    ));
    let o_fresh = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![m, 2],
        fresh_i32.iter().map(|&x| x as f64).collect(),
    ));
    let o_dest = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![m],
        dest_i32.iter().map(|&x| x as f64).collect(),
    ));
    let o_hk = oracle.add_tensor(TensorData::dense(DType::BF16, vec![t, kv, w], to_f64(&hist_k_bf16)));
    let o_hv = oracle.add_tensor(TensorData::dense(DType::BF16, vec![t, kv, w], to_f64(&hist_v_bf16)));

    let oracle_res = oracle
        .run(&[
            Arg::Tensor(o_q),
            Arg::Tensor(o_gate),
            Arg::Tensor(o_k),
            Arg::Tensor(o_v),
            Arg::Tensor(o_rb),
            Arg::Tensor(o_rq),
            Arg::Tensor(o_rp),
            Arg::Tensor(o_sinks),
            Arg::Tensor(o_vis),
            Arg::Tensor(o_fresh),
            Arg::Tensor(o_dest),
            Arg::Tensor(o_hk),
            Arg::Tensor(o_hv),
            Arg::Scalar(ReferenceScalar::F32(scale.to_bits())),
            Arg::Scalar(ReferenceScalar::I32(gate_function)),
            Arg::Scalar(ReferenceScalar::U32(slab_rows)),
        ])
        .expect("oracle run");
    let oracle_binding = oracle_res.results().next().unwrap();
    let oracle_out = match oracle_binding.value() {
        OutcomeValue::Tensor(t) => t,
        _ => panic!("unexpected oracle result"),
    };
    let expected: Vec<f32> = (0..m * h * w)
        .map(|i| oracle_out.read(i).unwrap() as f32)
        .collect();
    assert!(
        expected.iter().all(|v| v.is_finite()),
        "M={m}: oracle produced non-finite value"
    );
    let exp_max_abs = expected.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(exp_max_abs > 0.1, "M={m}: oracle should be non-zero, got max_abs={exp_max_abs}");

    // 2. LoopIR interpreter parity.
    let bf16_r = dense(DType::BF16);
    let f32_r = dense(DType::F32);
    let i32_r = dense(DType::I32);
    let to_bf16_sc = |xs: &[u16]| -> Vec<ReferenceScalar> {
        xs.iter().map(|&b| ReferenceScalar::BF16(b)).collect()
    };
    let ir_out = eval_program(
        &program,
        &[
            InterpArg::Tensor(InterpTensor::from_scalars(bf16_r, vec![m, h, w], to_bf16_sc(&query_bf16))),
            InterpArg::Tensor(InterpTensor::from_scalars(bf16_r, vec![m, h, u], vec![])),
            InterpArg::Tensor(InterpTensor::from_scalars(bf16_r, vec![m, kv, w], to_bf16_sc(&key_bf16))),
            InterpArg::Tensor(InterpTensor::from_scalars(bf16_r, vec![m, kv, w], to_bf16_sc(&value_bf16))),
            InterpArg::Tensor(InterpTensor::from_scalars(f32_r, vec![m, h, ext], vec![])),
            InterpArg::Tensor(InterpTensor::from_scalars(bf16_r, vec![m, h, dr], to_bf16_sc(&rel_query_bf16))),
            InterpArg::Tensor(InterpTensor::from_scalars(bf16_r, vec![re, dr], to_bf16_sc(&rel_proj_bf16))),
            InterpArg::Tensor(InterpTensor::from_scalars(f32_r, vec![sk, h], vec![])),
            InterpArg::Tensor(InterpTensor::from_scalars(
                i32_r,
                vec![m, r, 2],
                visible_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                i32_r,
                vec![m, 2],
                fresh_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(
                i32_r,
                vec![m],
                dest_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
            )),
            InterpArg::Tensor(InterpTensor::from_scalars(bf16_r, vec![t, kv, w], to_bf16_sc(&hist_k_bf16))),
            InterpArg::Tensor(InterpTensor::from_scalars(bf16_r, vec![t, kv, w], to_bf16_sc(&hist_v_bf16))),
            InterpArg::Scalar(ReferenceScalar::F32(scale.to_bits())),
            InterpArg::Scalar(ReferenceScalar::I32(gate_function)),
            InterpArg::Scalar(ReferenceScalar::U32(slab_rows)),
        ],
    );
    let ir_vals: Vec<f32> = match ir_out.result {
        InterpValue::Tensor(t) => (0..m * h * w)
            .map(|i| match t.data[i] {
                ReferenceScalar::BF16(b) => bf16_bits_to_f32(b),
                other => panic!("unexpected scalar {other:?}"),
            })
            .collect(),
        _ => panic!("expected tensor"),
    };
    assert!(ir_vals.iter().all(|v| v.is_finite()), "M={m}: LoopIR non-finite");
    let ir_max_err = expected
        .iter()
        .zip(&ir_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(ir_max_err <= 1e-3, "M={m}: LoopIR max_err={ir_max_err:.3e}");

    // 3. Scheduled Metal kernels (4-lane CTA so CpuSimdEmitter runs all threads of every CTA).
    let (mut target, caps) = apple_metal_target(m as u32, 10);
    target.max_threads_per_cta = 4;
    target.supported_subgroup_sizes = [4, 4];
    let artifact = schedule_program(&program, &target, caps).expect("schedule_program");
    let kernels: Vec<&ScheduledKernel> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();

    let mut ctx = LoweringContext::default().with_program(&program);
    let scratch_decls: Vec<_> = program
        .tensors
        .iter()
        .filter(|d| d.role == TensorRole::Scratch)
        .collect();
    let kernel_refs: Vec<_> = kernels.iter().map(|k| collect_kernel_refs(k, &ctx)).collect();
    let ws_plan = plan_program_scratch_workspace(
        &program,
        artifact.dag_scratch_plans(),
        &kernels,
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
    let mut base_params = CpuExecParams::default();
    for p in &program.params {
        if let RegionParam::Scalar(vid, dtype) = p {
            ctx.abi.param_words.insert(*vid, next_param);
            match dtype {
                DType::F32 => {
                    base_params.f32_params.insert(next_param, scale);
                }
                DType::I32 => {
                    base_params.u32_params.insert(next_param, gate_function as u32);
                }
                DType::U32 => {
                    base_params.u32_params.insert(next_param, slab_rows);
                }
                other => panic!("unexpected scalar param dtype: {other:?}"),
            }
            next_param += 1;
        }
    }
    let slab_rows_widx = next_param;
    base_params.u32_params.insert(slab_rows_widx, slab_rows);
    ctx.abi.slab_rows_words.insert(TensorId(11), slab_rows_widx);
    ctx.abi.slab_rows_words.insert(TensorId(12), slab_rows_widx);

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
        vec![m as u64, h as u64, w as u64],
        vec![m as u64, h as u64, u as u64],
        vec![m as u64, kv as u64, w as u64],
        vec![m as u64, kv as u64, w as u64],
        vec![m as u64, h as u64, ext as u64],
        vec![m as u64, h as u64, dr as u64],
        vec![re as u64, dr as u64],
        vec![sk as u64, h as u64],
        vec![m as u64, r as u64, 2],
        vec![m as u64, 2],
        vec![m as u64],
        vec![t as u64, kv as u64, w as u64],
        vec![t as u64, kv as u64, w as u64],
    ];
    let mut t_idx = 0usize;
    for p in &program.params {
        if let RegionParam::Tensor(tid) = p {
            shapes.insert(*tid, param_shapes[t_idx].clone());
            t_idx += 1;
        }
    }
    let RegionValue::Tensor(out_tid) = program.result else {
        panic!("expected tensor result");
    };
    shapes.insert(out_tid, vec![m as u64, h as u64, w as u64]);

    let ws_bytes = eval_sym(&ws_plan.total_workspace_bytes, &shapes).max(64) as usize;
    let mut mem = CpuExecMemory::new();
    let param_bytes: Vec<Vec<u8>> = vec![
        bf16_slice_to_bytes(&query_bf16),
        vec![0u8; 16],
        bf16_slice_to_bytes(&key_bf16),
        bf16_slice_to_bytes(&value_bf16),
        vec![0u8; 16],
        bf16_slice_to_bytes(&rel_query_bf16),
        bf16_slice_to_bytes(&rel_proj_bf16),
        vec![0u8; 16],
        i32_slice_to_bytes(&visible_i32),
        i32_slice_to_bytes(&fresh_i32),
        i32_slice_to_bytes(&dest_i32),
        vec![0u8; 16],
        vec![0u8; 16],
    ];
    let mut p_idx = 0usize;
    for p in &program.params {
        if let RegionParam::Tensor(tid) = p {
            let ord = ext_ordinals[tid];
            mem.set_bytes(ord, param_bytes[p_idx].clone());
            p_idx += 1;
        }
    }
    let out_ord = ext_ordinals[&out_tid];
    mem.set_bytes(out_ord, vec![0u8; m * h * w * 2]);
    mem.set_bytes(ws_ord, vec![0u8; ws_bytes]);

    for ((tid, ax), &word_idx) in &extent_params {
        base_params
            .u32_params
            .insert(word_idx, shapes[tid][*ax] as u32);
    }

    for (k_idx, kernel) in kernels.iter().enumerate() {
        let kname = format!("attention_rel_bias_k{k_idx}");
        for version in [MslVersion::Metal3_2, MslVersion::Metal4_0] {
            let msl = MslEmitter::new(
                version,
                &kname,
        seismic_codegen::DirectLaunchAbi {
                    buffer_count: ws_ord + 1,
                    word_count: next_param + 1,
                },
             );
            lower_scheduled_kernel_with_scratch(&msl, kernel, &ctx, Some(&layouts[k_idx]))
                .unwrap_or_else(|e| panic!("MSL ({version:?}) lower {kname} failed: {e}"));
            let src = msl.finish();
            assert!(
                src.contains(&format!("kernel void {kname}(")),
                "MSL ({version:?}) missing kernel signature for {kname}"
            );
        }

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
        .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    assert!(
        actual.iter().all(|v| v.is_finite()),
        "M={m}: CPU-VM produced non-finite values"
    );
    let got_max_abs = actual.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        got_max_abs > 0.1,
        "M={m}: CPU-VM output is all zero (max_abs={got_max_abs})"
    );
    let max_err = expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 1e-3,
        "M={m}: CPU-VM parity mismatch: max_err={max_err:.3e}, expected={:?}, got={:?}",
        &expected[..8],
        &actual[..8]
    );
}

#[test]
fn attention_rel_bias_m1_and_m4_parity() {
    run_attention_rel_bias_case(1);
    run_attention_rel_bias_case(4);
}

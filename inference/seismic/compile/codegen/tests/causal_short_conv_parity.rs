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

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchLayout, LoweringContext,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_lang::checked::SourceSet;
use seismic_lang::entry::ElementBindings;
use seismic_lang::interp::{Arg, Interpreter, TensorData};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::interp::{eval_program, InterpArg, InterpTensor};
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{AdmitContract, RegionParam, Stmt, SymExpr, TensorId, TensorRole, ValId};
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

fn to_ref_scalars(dtype: DType, vals: &[f32]) -> Vec<ReferenceScalar> {
    match dtype {
        DType::BF16 => vals
            .iter()
            .map(|&v| ReferenceScalar::BF16(f32_to_bf16_bits(v)))
            .collect(),
        DType::F32 => vals
            .iter()
            .map(|&v| ReferenceScalar::F32(v.to_bits()))
            .collect(),
        other => panic!("unsupported dtype: {other:?}"),
    }
}

fn ref_scalar_to_f32(s: ReferenceScalar) -> f32 {
    match s {
        ReferenceScalar::BF16(b) => bf16_bits_to_f32(b),
        ReferenceScalar::F32(b) => f32::from_bits(b),
        other => panic!("unexpected scalar: {other:?}"),
    }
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

fn run_case(
    module: &seismic_lang::checked::CheckedModule,
    a_dtype: DType,
    y_dtype: DType,
    m: usize,
    hd: usize,
    accumulate: i32,
) {
    let info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "causal_short_conv")
        .expect("causal_short_conv entry");
    let entry = module
        .entry(
            info.id,
            &ElementBindings::new()
                .bind("A", dense(a_dtype))
                .bind("Y", dense(y_dtype)),
        )
        .unwrap();

    let b = 1usize;
    let s = 2usize;
    let ch = 64usize;
    let c = 4usize;
    let t = 0usize;
    let residual_scale = 0.75f32;
    let slab_banks = s as u32;

    let statics: BTreeMap<String, u64> = [
        ("M".to_string(), m as u64),
        ("B".to_string(), b as u64),
        ("S".to_string(), s as u64),
        ("CH".to_string(), ch as u64),
        ("C".to_string(), c as u64),
        ("T".to_string(), t as u64),
        ("HD".to_string(), hd as u64),
    ]
    .into_iter()
    .collect();
    let program = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
        .expect("try_lift_entry_with_statics");

    let input_raw: Vec<f32> = (0..m * ch)
        .map(|i| ((i as f32 * 0.13 + 0.2).sin()) * 0.8 + 0.15)
        .collect();
    let input_f32 = quantize_for_dtype(a_dtype, &input_raw);
    let conv_f32: Vec<f32> = (0..ch * c)
        .map(|i| ((i as f32 * 0.17 + 0.3).cos()) * 0.4)
        .collect();
    let dyn_taps_f32: Vec<f32> = (0..m * hd * c)
        .map(|i| ((i as f32 * 0.23 + 0.1).sin()) * 0.3)
        .collect();
    // Active segment [0, m) + trailing sentinel [m, m] (for M=1: [0, 1, 1, 1]).
    let segments_i32: Vec<i32> = vec![0, m as i32, m as i32, m as i32];
    let stop_i32: Vec<i32> = vec![m as i32];
    let prev_bank_i32: Vec<i32> = vec![0];
    let prev_tape_i32: Vec<i32> = vec![0];
    let next_bank_i32: Vec<i32> = vec![1];
    let init_window_f32: Vec<f32> = (0..s * (c - 1 + t) * ch)
        .map(|i| ((i as f32 * 0.11 + 0.5).sin()) * 0.25)
        .collect();
    let init_out_raw: Vec<f32> = (0..m * ch)
        .map(|i| 1.25 + ((i as f32 * 0.07).cos()) * 0.3)
        .collect();
    let init_out_f32 = quantize_for_dtype(y_dtype, &init_out_raw);

    // 1. Ground-truth oracle via seismic-lang Interpreter.
    let mut oracle = Interpreter::new(&entry);
    let o_input = oracle.add_tensor(TensorData::dense(
        a_dtype,
        vec![m, ch],
        input_f32.iter().map(|&v| v as f64).collect(),
    ));
    let o_conv = oracle.add_tensor(TensorData::dense(
        DType::F32,
        vec![ch, c],
        conv_f32.iter().map(|&v| v as f64).collect(),
    ));
    let o_dyn = oracle.add_tensor(TensorData::dense(
        DType::F32,
        vec![m, hd, c],
        dyn_taps_f32.iter().map(|&v| v as f64).collect(),
    ));
    let o_seg = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![b + 1, 2],
        segments_i32.iter().map(|&v| v as f64).collect(),
    ));
    let o_stop = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![b],
        stop_i32.iter().map(|&v| v as f64).collect(),
    ));
    let o_pbank = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![b],
        prev_bank_i32.iter().map(|&v| v as f64).collect(),
    ));
    let o_ptape = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![b],
        prev_tape_i32.iter().map(|&v| v as f64).collect(),
    ));
    let o_nbank = oracle.add_tensor(TensorData::dense(
        DType::I32,
        vec![b],
        next_bank_i32.iter().map(|&v| v as f64).collect(),
    ));
    let o_win = oracle.add_tensor(TensorData::dense(
        DType::F32,
        vec![s, c - 1 + t, ch],
        init_window_f32.iter().map(|&v| v as f64).collect(),
    ));
    let o_out = oracle.add_tensor(TensorData::dense(
        y_dtype,
        vec![m, ch],
        init_out_f32.iter().map(|&v| v as f64).collect(),
    ));

    let oracle_res = oracle
        .run(&[
            Arg::Tensor(o_input),
            Arg::Tensor(o_conv),
            Arg::Tensor(o_dyn),
            Arg::Tensor(o_seg),
            Arg::Tensor(o_stop),
            Arg::Tensor(o_pbank),
            Arg::Tensor(o_ptape),
            Arg::Tensor(o_nbank),
            Arg::Tensor(o_win),
            Arg::Tensor(o_out),
            Arg::Scalar(ReferenceScalar::F32(residual_scale.to_bits())),
            Arg::Scalar(ReferenceScalar::U32(slab_banks)),
            Arg::Scalar(ReferenceScalar::I32(accumulate)),
        ])
        .expect("oracle run");
    let oracle_win_inp = oracle_res
        .inputs()
        .find(|inp| inp.ordinal() == 8)
        .expect("window input");
    let oracle_win_reader = oracle_win_inp.tensor();
    let oracle_out_inp = oracle_res
        .inputs()
        .find(|inp| inp.ordinal() == 9)
        .expect("output input");
    let oracle_out_reader = oracle_out_inp.tensor();
    let expected_win: Vec<f32> = (0..s * (c - 1 + t) * ch)
        .map(|i| oracle_win_reader.read(i).unwrap() as f32)
        .collect();
    let expected_out: Vec<f32> = (0..m * ch)
        .map(|i| oracle_out_reader.read(i).unwrap() as f32)
        .collect();

    let oracle_delta = expected_out
        .iter()
        .zip(&init_out_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        oracle_delta > 0.05,
        "oracle output unexpectedly unchanged from init_out_f32 (delta={oracle_delta})"
    );

    // 2. LoopIR interpreter parity.
    let a_r = dense(a_dtype);
    let y_r = dense(y_dtype);
    let f32_r = dense(DType::F32);
    let i32_r = dense(DType::I32);
    let ir_args = vec![
        InterpArg::Tensor(InterpTensor::from_scalars(
            a_r,
            vec![m, ch],
            to_ref_scalars(a_dtype, &input_f32),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            f32_r,
            vec![ch, c],
            to_ref_scalars(DType::F32, &conv_f32),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            f32_r,
            vec![m, hd, c],
            to_ref_scalars(DType::F32, &dyn_taps_f32),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            i32_r,
            vec![b + 1, 2],
            segments_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            i32_r,
            vec![b],
            stop_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            i32_r,
            vec![b],
            prev_bank_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            i32_r,
            vec![b],
            prev_tape_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            i32_r,
            vec![b],
            next_bank_i32.iter().map(|&x| ReferenceScalar::I32(x)).collect(),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            f32_r,
            vec![s, c - 1 + t, ch],
            to_ref_scalars(DType::F32, &init_window_f32),
        )),
        InterpArg::Tensor(InterpTensor::from_scalars(
            y_r,
            vec![m, ch],
            to_ref_scalars(y_dtype, &init_out_f32),
        )),
        InterpArg::Scalar(ReferenceScalar::F32(residual_scale.to_bits())),
        InterpArg::Scalar(ReferenceScalar::U32(slab_banks)),
        InterpArg::Scalar(ReferenceScalar::I32(accumulate)),
    ];
    let ir_out = eval_program(&program, &ir_args);
    let win_tid = TensorId(8);
    let out_tid = TensorId(9);
    let ir_win_vals: Vec<f32> = ir_out.tensors[win_tid.0 as usize]
        .data
        .iter()
        .map(|&v| ref_scalar_to_f32(v))
        .collect();
    let ir_out_vals: Vec<f32> = ir_out.tensors[out_tid.0 as usize]
        .data
        .iter()
        .map(|&v| ref_scalar_to_f32(v))
        .collect();
    let ir_out_err = expected_out
        .iter()
        .zip(&ir_out_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let ir_win_err = expected_win
        .iter()
        .zip(&ir_win_vals)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        ir_out_err <= 1e-3,
        "LoopIR output mismatch (A={a_dtype:?} Y={y_dtype:?} M={m} HD={hd} acc={accumulate}): err={ir_out_err:.3e}"
    );
    assert!(
        ir_win_err <= 1e-3,
        "LoopIR window mismatch (A={a_dtype:?} Y={y_dtype:?} M={m} HD={hd} acc={accumulate}): err={ir_win_err:.3e}"
    );

    // 3a. Verify real Apple M5 Metal target (1024 threads/CTA, 32-lane SIMD):
    //     no DagScratchPlan hijacking, and MSL writes directly to mutable `buf_9`.
    {
        let (real_target, real_caps) = apple_metal_target(m as u32, 10);
        let real_artifact =
            schedule_program(&program, &real_target, real_caps).expect("real schedule_program");
        for plan in real_artifact.dag_scratch_plans() {
            for &key in plan.allocations.keys() {
                let tid = plan.tensor_for_key(key);
                assert!(
                    tid != Some(out_tid) && tid != Some(win_tid),
                    "real Metal DagScratchPlan hijacked external tensor {tid:?} via {key:?}"
                );
            }
        }
        let real_kernels: Vec<&ScheduledKernel> = real_artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let mut rctx = LoweringContext::default().with_program(&program);
        let rscratch: Vec<_> = program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let rrefs: Vec<_> = real_kernels
            .iter()
            .map(|k| collect_kernel_refs(k, &rctx))
            .collect();
        let rws = plan_program_scratch_workspace(
            &program,
            real_artifact.dag_scratch_plans(),
            &real_kernels,
            &rscratch,
            &HashSet::new(),
            &rrefs,
        )
        .expect("real plan_program_scratch_workspace");
        let mut rord = 0usize;
        for decl in &program.tensors {
            if decl.role != TensorRole::Scratch {
                rctx.abi.tensor_ordinals.insert(decl.id, rord);
                rord += 1;
            }
        }
        let rws_ord = rord;
        for alloc in &rws.intra_stage_allocations {
            rctx.abi.tensor_ordinals.insert(alloc.tensor, rws_ord);
        }
        let mut rparam = 0usize;
        for decl in &program.tensors {
            if decl.role != TensorRole::Scratch {
                for ax in 0..decl.view.extents.len() {
                    rctx.abi.extent_params.insert((decl.id, ax), rparam);
                    rparam += 1;
                }
            }
        }
        for p in &program.params {
            if let RegionParam::Scalar(vid, _) = p {
                rctx.abi.param_words.insert(*vid, rparam);
                rparam += 1;
            }
        }
        rctx.abi.slab_rows_words.insert(win_tid, rparam);
        for (k_idx, (kernel, spec)) in real_kernels.iter().zip(&rws.launch_specs).enumerate() {
            let layout = LaunchScratchLayout::from_dag_scratch_plan(
                &real_artifact.dag_scratch_plans()[spec.plan_index],
                spec.local_launch_idx,
                Some(rws_ord),
                spec.global_arena_base.clone(),
                spec.cta_privatization.clone(),
            )
            .expect("real from_dag_scratch_plan")
            .with_intra_stage_allocations(&rws.intra_stage_allocations)
            .with_intra_stage_shared_allocations(k_idx, &rws.intra_stage_shared_allocations);
            let kname = format!("causal_short_conv_real_k{k_idx}");
            for version in [MslVersion::Metal3_2, MslVersion::Metal4_0] {
                let msl = MslEmitter::new(
                    version,
                    &kname,
        seismic_codegen::DirectLaunchAbi {
                        buffer_count: rws_ord + 1,
                        word_count: rparam + 1,
                    },
                 );
                lower_scheduled_kernel_with_scratch(&msl, kernel, &rctx, Some(&layout))
                    .unwrap_or_else(|e| panic!("MSL ({version:?}) lower {kname} failed: {e}"));
                let src = msl.finish();
                assert!(
                    src.contains("device uint8_t* buf_9 [[buffer(9)]]"),
                    "MSL ({version:?}) {kname} must write directly to mutable caller output buf_9:\n{src}"
                );
            }
        }
    }

    // 3b. Schedule for 4-lane CTA so CpuSimdEmitter executes all threads of every CTA.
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

    // Structural invariant: no DagScratchPlan may ever claim external `output` or `window`.
    for plan in artifact.dag_scratch_plans() {
        for &key in plan.allocations.keys() {
            let tid = plan.tensor_for_key(key);
            assert!(
                tid != Some(out_tid) && tid != Some(win_tid),
                "DagScratchPlan hijacked external tensor {tid:?} via {key:?}"
            );
        }
    }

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
                    base_params.f32_params.insert(next_param, residual_scale);
                }
                DType::U32 => {
                    base_params.u32_params.insert(next_param, slab_banks);
                }
                DType::I32 => {
                    base_params.u32_params.insert(next_param, accumulate as u32);
                }
                other => panic!("unexpected scalar param dtype: {other:?}"),
            }
            next_param += 1;
        }
    }
    let slab_banks_widx = next_param;
    base_params.u32_params.insert(slab_banks_widx, slab_banks);
    ctx.abi.slab_rows_words.insert(win_tid, slab_banks_widx);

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

    let param_shapes: Vec<Vec<u64>> = vec![
        vec![m as u64, ch as u64],
        vec![ch as u64, c as u64],
        vec![m as u64, hd as u64, c as u64],
        vec![(b + 1) as u64, 2],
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

    let ws_bytes = eval_sym(&ws_plan.total_workspace_bytes, &shapes).max(64) as usize;
    let mut mem = CpuExecMemory::new();
    // Real slab table in `buf_8` pointing to backing buffer `win_backing_ord`
    // using CpuExecMemory's tagged pointer encoding `((ord + 1) << 32) | 0`.
    let win_backing_ord = ws_ord + 1;
    let win_slab_ptr: u64 = ((win_backing_ord as u64) + 1) << 32;
    let win_slab_table_bytes = win_slab_ptr.to_le_bytes().to_vec();

    let param_bytes: Vec<Vec<u8>> = vec![
        encode_tensor_bytes(a_dtype, &input_f32),
        encode_tensor_bytes(DType::F32, &conv_f32),
        if dyn_taps_f32.is_empty() {
            vec![0u8; 16]
        } else {
            encode_tensor_bytes(DType::F32, &dyn_taps_f32)
        },
        segments_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        stop_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        prev_bank_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        prev_tape_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        next_bank_i32.iter().flat_map(|x| x.to_le_bytes()).collect(),
        win_slab_table_bytes,
        encode_tensor_bytes(y_dtype, &init_out_f32),
    ];
    let mut p_idx = 0usize;
    for p in &program.params {
        if let RegionParam::Tensor(tid) = p {
            let ord = ext_ordinals[tid];
            mem.set_bytes(ord, param_bytes[p_idx].clone());
            p_idx += 1;
        }
    }
    mem.set_bytes(ws_ord, vec![0u8; ws_bytes]);
    mem.set_bytes(
        win_backing_ord,
        encode_tensor_bytes(DType::F32, &init_window_f32),
    );

    for ((tid, ax), &word_idx) in &extent_params {
        base_params
            .u32_params
            .insert(word_idx, shapes[tid][*ax] as u32);
    }

    for (k_idx, kernel) in kernels.iter().enumerate() {
        let kname = format!("causal_short_conv_k{k_idx}");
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
                src.contains("device uint8_t* buf_9 [[buffer(9)]]"),
                "MSL ({version:?}) {kname} must write directly to mutable caller output buf_9:\n{src}"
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

    let out_ord = ext_ordinals[&out_tid];
    let actual_out = decode_tensor_bytes(y_dtype, mem.bytes(out_ord).expect("out buffer"));
    let actual_win =
        decode_tensor_bytes(DType::F32, mem.bytes(win_backing_ord).expect("win buffer"));

    assert!(
        actual_out.iter().all(|v| v.is_finite()),
        "CPU-VM output contains non-finite values"
    );
    assert!(
        actual_win.iter().all(|v| v.is_finite()),
        "CPU-VM window contains non-finite values"
    );

    let out_delta = actual_out
        .iter()
        .zip(&init_out_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        out_delta > 0.05,
        "CPU-VM output was NOT written (unchanged from init_out_f32, delta={out_delta:.3e})"
    );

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
        out_err <= 1e-3,
        "CPU-VM output mismatch (A={a_dtype:?} Y={y_dtype:?} M={m} HD={hd} acc={accumulate}): \
         max_err={out_err:.3e}, init={:?}, expected={:?}, got={:?}",
        &init_out_f32[..8],
        &expected_out[..8],
        &actual_out[..8],
    );
    assert!(
        win_err <= 1e-3,
        "CPU-VM window mismatch (A={a_dtype:?} Y={y_dtype:?} M={m} HD={hd} acc={accumulate}): \
         max_err={win_err:.3e}",
    );
}

#[test]
fn causal_short_conv_parity_matrix() {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let module = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap()
        .module;

    for (a_dtype, y_dtype) in [
        (DType::BF16, DType::BF16),
        (DType::BF16, DType::F32),
        (DType::F32, DType::F32),
    ] {
        for m in [1usize, 4] {
            for hd in [0usize, 4] {
                for accumulate in [0i32, 1] {
                    run_case(&module, a_dtype, y_dtype, m, hd, accumulate);
                }
            }
        }
    }
}

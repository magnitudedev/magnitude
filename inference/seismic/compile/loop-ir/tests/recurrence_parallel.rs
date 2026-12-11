//! Structural & bit-exact CPU-oracle parity tests for generic recurrence
//! independent-axis parallelization and state-row distribution (`gated_delta_step`
//! and `gated_delta_chunk`).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::OnceLock;

use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::{ElementBindings, LogicalEntry};
use seismic_lang::interp::{Arg, Interpreter, OutcomeValue, TensorData};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{
    eval_program, lift_entry, AdmitContract, InterpArg, InterpTensor, InterpValue, LoopProgram,
    Stmt, SymExpr, TensorRole, WorkDomainId, WorkDomainKind,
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

fn corpus() -> &'static CheckedModule {
    static CORPUS: OnceLock<CheckedModule> = OnceLock::new();
    CORPUS.get_or_init(|| {
        let inf = inference_root();
        let roots = [
            inf.join("seismic-std/lib"),
            inf.join("engine/kernels/kernels"),
        ];
        load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
            .unwrap_or_else(|e| panic!("failed to load corpus: {e}"))
            .module
    })
}

fn instantiate_gated_delta(name: &str) -> LogicalEntry {
    let module = corpus();
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry `{name}` not found"));
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::F32))
        .bind("RN", dense(DType::F32));
    module
        .entry(info.id, &bindings)
        .unwrap_or_else(|e| panic!("failed to instantiate `{name}`: {e:?}"))
}

fn make_f32_tensor(shape: Vec<usize>, seed: u32) -> (TensorData, InterpTensor) {
    let n: usize = shape.iter().product();
    let mut vals = Vec::with_capacity(n);
    let mut f64s = Vec::with_capacity(n);
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(17);
    for _ in 0..n {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let f = (((s >> 8) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.4;
        vals.push(ReferenceScalar::F32(f.to_bits()));
        f64s.push(f as f64);
    }
    let td = TensorData::dense(DType::F32, shape.clone(), f64s);
    let it = InterpTensor::from_scalars(dense(DType::F32), shape, vals);
    (td, it)
}

fn make_i32_tensor(shape: Vec<usize>, data: Vec<i32>) -> (TensorData, InterpTensor) {
    let f64s: Vec<f64> = data.iter().map(|&v| v as f64).collect();
    let vals: Vec<ReferenceScalar> = data.into_iter().map(ReferenceScalar::I32).collect();
    let td = TensorData::dense(DType::I32, shape.clone(), f64s);
    let it = InterpTensor::from_scalars(dense(DType::I32), shape, vals);
    (td, it)
}

fn assert_tensors_close(label: &str, got: &[ReferenceScalar], expected: &[ReferenceScalar], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    let mut max_diff = 0.0f32;
    for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        let (ReferenceScalar::F32(gb), ReferenceScalar::F32(eb)) = (*g, *e) else {
            assert_eq!(g, e, "{label}[{i}]: non-F32 mismatch");
            continue;
        };
        let gf = f32::from_bits(gb);
        let ef = f32::from_bits(eb);
        let diff = (gf - ef).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff <= tol,
            "{label}[{i}]: got={gf} (0x{gb:08x}) expected={ef} (0x{eb:08x}) diff={diff} > {tol}"
        );
    }
}

fn verify_recurrence_structure_and_parity(
    entry_name: &str,
    m: usize,
    t: usize,
    segs_data: Vec<i32>,
    stop_data: Vec<i32>,
    pbank_data: Vec<i32>,
    ptape_data: Vec<i32>,
    fbank_data: Vec<i32>,
    s: usize,
    statics: &BTreeMap<String, u64>,
) {
    let entry = instantiate_gated_delta(entry_name);
    let prog: LoopProgram = try_lift_entry_with_statics(&entry, AdmitContract::Standard, statics)
        .unwrap_or_else(|e| panic!("failed to lift {entry_name} with statics {statics:?}: {e}"));

    // 1. Structural check: the 3D `[NV, W, W]` state scratch must be privatized to 1D `[W]`,
    //    and no top-level `ControlLoop` may remain in the program body.
    let domains: HashMap<WorkDomainId, WorkDomainKind> =
        prog.work_domains.iter().map(|d| (d.id, d.kind)).collect();
    for (_, stmt) in &prog.body.stmts {
        if let Stmt::For {
            domain, parallel, ..
        } = stmt
        {
            assert!(
                *parallel && domains.get(domain) == Some(&WorkDomainKind::Parallel),
                "{entry_name}: top-level For domain {domain:?} must be Parallel after recurrence distribution, got {:?}",
                domains.get(domain)
            );
        }
    }
    let has_1d_state_scratch = prog.tensors.iter().any(|t| {
        t.role == TensorRole::Scratch
            && t.view.decoded_dtype == DType::F32
            && t.view.extents.len() == 1
    });
    assert!(
        has_1d_state_scratch,
        "{entry_name}: expected privatized 1D [W] f32 state scratch tensor"
    );

    // 2. Numerical parity against the ground-truth `seismic-lang` sequential interpreter.
    let b = stop_data.len();
    let nk = 2usize;
    let nv = 4usize;
    let w = 8usize;
    let c = 4usize;
    let ch = (2 * nk + nv) * w;
    let proj_cols = ch + nv * w + 2 * nv;

    let (proj_o, proj_l) = make_f32_tensor(vec![m, proj_cols], 101 + m as u32 + b as u32);
    let (conv_o, conv_l) = make_f32_tensor(vec![ch, c], 202);
    let (rate_o, rate_l) = make_f32_tensor(vec![nv], 303);
    let (bias_o, bias_l) = make_f32_tensor(vec![nv], 404);
    let (norm_o, norm_l) = make_f32_tensor(vec![w], 505);
    let (segs_o, segs_l) = make_i32_tensor(vec![b + 1, 2], segs_data);
    let (stop_o, stop_l) = make_i32_tensor(vec![b], stop_data);
    let (pbank_o, pbank_l) = make_i32_tensor(vec![b], pbank_data);
    let (ptape_o, ptape_l) = make_i32_tensor(vec![b], ptape_data);
    let (fbank_o, fbank_l) = make_i32_tensor(vec![b], fbank_data);
    let (win_o, win_l) = make_f32_tensor(vec![s, c - 1 + t, ch], 606);
    let (delta_o, delta_l) = make_f32_tensor(vec![s, nv, w, w], 707);
    let (tape_o, tape_l) = make_f32_tensor(vec![s, t, nv * w + nk * w + nv], 808);

    let norm_eps = ReferenceScalar::F32(1e-6f32.to_bits());
    let eps = ReferenceScalar::F32(1e-6f32.to_bits());
    let grouped = ReferenceScalar::Bool(true);
    let gate_fn = ReferenceScalar::I32(0);
    let slab_banks = ReferenceScalar::U32(s as u32);

    let loop_args = vec![
        InterpArg::Tensor(proj_l),
        InterpArg::Tensor(conv_l),
        InterpArg::Tensor(rate_l),
        InterpArg::Tensor(bias_l),
        InterpArg::Tensor(norm_l),
        InterpArg::Tensor(segs_l),
        InterpArg::Tensor(stop_l),
        InterpArg::Tensor(pbank_l),
        InterpArg::Tensor(ptape_l),
        InterpArg::Tensor(fbank_l),
        InterpArg::Tensor(win_l),
        InterpArg::Tensor(delta_l),
        InterpArg::Tensor(tape_l),
        InterpArg::Scalar(norm_eps),
        InterpArg::Scalar(eps),
        InterpArg::Scalar(grouped),
        InterpArg::Scalar(gate_fn),
        InterpArg::Scalar(slab_banks),
    ];
    let mut oracle = Interpreter::new(&entry);
    let o_proj = oracle.add_tensor(proj_o);
    let o_conv = oracle.add_tensor(conv_o);
    let o_rate = oracle.add_tensor(rate_o);
    let o_bias = oracle.add_tensor(bias_o);
    let o_norm = oracle.add_tensor(norm_o);
    let o_segs = oracle.add_tensor(segs_o);
    let o_stop = oracle.add_tensor(stop_o);
    let o_pbank = oracle.add_tensor(pbank_o);
    let o_ptape = oracle.add_tensor(ptape_o);
    let o_fbank = oracle.add_tensor(fbank_o);
    let o_win = oracle.add_tensor(win_o);
    let o_delta = oracle.add_tensor(delta_o);
    let o_tape = oracle.add_tensor(tape_o);

    let oracle_out = oracle
        .run(&[
            Arg::Tensor(o_proj),
            Arg::Tensor(o_conv),
            Arg::Tensor(o_rate),
            Arg::Tensor(o_bias),
            Arg::Tensor(o_norm),
            Arg::Tensor(o_segs),
            Arg::Tensor(o_stop),
            Arg::Tensor(o_pbank),
            Arg::Tensor(o_ptape),
            Arg::Tensor(o_fbank),
            Arg::Tensor(o_win),
            Arg::Tensor(o_delta),
            Arg::Tensor(o_tape),
            Arg::Scalar(norm_eps),
            Arg::Scalar(eps),
            Arg::Scalar(grouped),
            Arg::Scalar(gate_fn),
            Arg::Scalar(slab_banks),
        ])
        .unwrap_or_else(|e| panic!("oracle failed on {entry_name}: {e:?}"));

    let exact_prog = lift_entry(&entry, AdmitContract::Exact);
    let exact_out = eval_program(&exact_prog, &loop_args);
    let loop_out = eval_program(&prog, &loop_args);

    let InterpValue::Tensor(got_gated) = &loop_out.result else {
        panic!("expected Tensor result from LoopIR");
    };
    let oracle_results: Vec<_> = oracle_out.results().collect();
    assert_eq!(oracle_results.len(), 1);
    let OutcomeValue::Tensor(ot) = oracle_results[0].value() else {
        panic!("expected Tensor result from oracle");
    };
    let expected_gated: Vec<ReferenceScalar> = (0..ot.element_count())
        .map(|i| ReferenceScalar::F32(ot.read_bits(i).expect("read_bits") as u32))
        .collect();
    assert_tensors_close(
        &format!("{entry_name}(B={b},M={m},T={t}).gated"),
        &got_gated.data,
        &expected_gated,
        0.0,
    );

    // Also verify all 3 mutated state arenas (`window` = t10, `delta` = t11, `tape` = t12)
    // bit-for-bit against the un-fissioned `AdmitContract::Exact` LoopIR oracle!
    assert_tensors_close(
        &format!("{entry_name}(B={b},M={m},T={t}).window"),
        &loop_out.tensors[10].data,
        &exact_out.tensors[10].data,
        0.0,
    );
    assert_tensors_close(
        &format!("{entry_name}(B={b},M={m},T={t}).delta"),
        &loop_out.tensors[11].data,
        &exact_out.tensors[11].data,
        0.0,
    );
    assert_tensors_close(
        &format!("{entry_name}(B={b},M={m},T={t}).tape"),
        &loop_out.tensors[12].data,
        &exact_out.tensors[12].data,
        0.0,
    );
}

#[test]
fn gated_delta_step_and_chunk_recurrence_parallel_cpu_oracle_parity() {
    let empty = BTreeMap::new();
    let statics: BTreeMap<String, u64> = [
        ("NK".to_string(), 2),
        ("NV".to_string(), 4),
        ("W".to_string(), 8),
        ("C".to_string(), 4),
    ]
    .into_iter()
    .collect();
    for entry in ["gated_delta_step", "gated_delta_chunk"] {
        for map in [&empty, &statics] {
            // B=1, M=1 decode (T=0, stop=1) — dynamic B (no B=1 static!)
            verify_recurrence_structure_and_parity(
                entry,
                1,
                0,
                vec![0, 1, 0, 0],
                vec![1],
                vec![0],
                vec![0],
                vec![1],
                2,
                map,
            );
            // B=1, M=4 multi-step chunk (T=2, stop=2, prev_tape=1 — exercises tape replay + recording!)
            verify_recurrence_structure_and_parity(
                entry,
                4,
                2,
                vec![0, 4, 0, 0],
                vec![2],
                vec![0],
                vec![1],
                vec![1],
                2,
                map,
            );
            // B=2, M=6 multi-slot batch (T=2, both slots exercise tape replay + recording!)
            verify_recurrence_structure_and_parity(
                entry,
                6,
                2,
                vec![0, 3, 3, 6, 0, 0],
                vec![1, 2],
                vec![0, 0],
                vec![1, 1],
                vec![1, 2],
                3,
                map,
            );
        }
    }
}

#[test]
fn gated_delta_step_and_chunk_qwen4_cuda_statics_dynamic_b_structure() {
    // Qwen3.5-4B's EXACT live CUDA static dims — WITHOUT `B=1`!
    let qwen4_statics: BTreeMap<String, u64> = [
        ("NK".to_string(), 16),
        ("NV".to_string(), 32),
        ("W".to_string(), 128),
        ("C".to_string(), 4),
    ]
    .into_iter()
    .collect();
    for entry_name in ["gated_delta_step", "gated_delta_chunk"] {
        let entry = instantiate_gated_delta(entry_name);
        let prog: LoopProgram =
            try_lift_entry_with_statics(&entry, AdmitContract::Standard, &qwen4_statics)
                .unwrap_or_else(|e| panic!("failed to lift {entry_name}: {e}"));
        let domains: HashMap<WorkDomainId, WorkDomainKind> =
            prog.work_domains.iter().map(|d| (d.id, d.kind)).collect();
        for (_, stmt) in &prog.body.stmts {
            if let Stmt::For {
                domain, parallel, ..
            } = stmt
            {
                assert!(
                    *parallel && domains.get(domain) == Some(&WorkDomainKind::Parallel),
                    "{entry_name}: top-level For domain {domain:?} must be Parallel for dynamic B, got {:?}",
                    domains.get(domain)
                );
            }
        }
        let state_scratch_1d_count = prog
            .tensors
            .iter()
            .filter(|t| {
                t.role == TensorRole::Scratch
                    && t.view.decoded_dtype == DType::F32
                    && t.view.extents.len() == 1
                    && t.view.extents[0].simplify() == SymExpr::Const(128)
            })
            .count();
        assert_eq!(
            state_scratch_1d_count, 1,
            "{entry_name}: expected exactly 1 privatized 1D [W=128] f32 state scratch (512B) for dynamic B"
        );
    }
}

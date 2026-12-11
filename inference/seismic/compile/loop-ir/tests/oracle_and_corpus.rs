//! Independent oracle & full-corpus verification tests for `seismic-loop-ir`.
//!
//! Every differential test runs the real linked `.seismic` -> `LogicalEntry` ->
//! `lift_entry` -> `eval_program` path against `seismic_lang::interp::Interpreter`
//! and panics on any unexpected error (zero `Err` catch-and-fallback).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::OnceLock;

use seismic_lang::checked::{
    check_source, CheckedModule, ElementTarget, EntryInfo, SourceFile, SourceSet,
};
use seismic_lang::entry::{ElementBindings, LogicalEntry};
use seismic_lang::ids::RepresentationId;
use seismic_lang::interp::{Arg, Interpreter, OutcomeValue, TensorData};
use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::{dense, representation_conversions, representations};
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;

use seismic_loop_ir::{
    eval_program, eval_program_with_hook, lift_entry, AdmitContract, Block, ControlScopeId,
    InterpArg, InterpTensor, InterpValue, LoopProgram, MemoryOrdering, PhysicalView, PureBinaryOp,
    PureExpr, RegionParam, RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, SyncScope,
    TensorDecl, TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
    WorkDomainStatus,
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

fn full_production_corpus() -> &'static CheckedModule {
    static CORPUS: OnceLock<CheckedModule> = OnceLock::new();
    CORPUS.get_or_init(|| {
        let inf = inference_root();
        let roots = [
            inf.join("seismic-std/lib"),
            inf.join("engine/kernels/kernels"),
        ];
        load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
            .unwrap_or_else(|e| panic!("failed to load linked production corpus: {e}"))
            .module
    })
}

/// Mechanically synthesizes valid `ElementBindings` for ANY entry using only
/// its checked `ElementDomain` (zero entry-name dispatch).
fn synthesize_valid_bindings(entry: &EntryInfo) -> ElementBindings {
    let domain = &entry.element_domain;
    let all_reps = representations();
    let all_convs = representation_conversions();

    let mut assigned: BTreeMap<String, RepresentationId> = BTreeMap::new();

    for conv in domain.conversions() {
        let src_uses = domain
            .parameters()
            .iter()
            .find(|p| p.name == conv.source)
            .map(|p| p.uses);
        match &conv.target {
            ElementTarget::Concrete(dst_id) => {
                if let Some(c) = all_convs.iter().find(|c| {
                    c.destination == *dst_id && src_uses.is_none_or(|u| u.admits(c.source))
                }) {
                    assigned.insert(conv.source.clone(), c.source);
                }
            }
            ElementTarget::Parameter(dst_param) => {
                let dst_uses = domain
                    .parameters()
                    .iter()
                    .find(|p| p.name == *dst_param)
                    .map(|p| p.uses);
                if let Some(c) = all_convs.iter().find(|c| {
                    src_uses.is_none_or(|u| u.admits(c.source))
                        && dst_uses.is_none_or(|u| u.admits(c.destination))
                }) {
                    assigned.insert(conv.source.clone(), c.source);
                    assigned.insert(dst_param.clone(), c.destination);
                }
            }
        }
    }

    let preferred = [dense(DType::F16), dense(DType::BF16), dense(DType::F32)];
    for param in domain.parameters() {
        if assigned.contains_key(&param.name) {
            continue;
        }
        let chosen = preferred
            .iter()
            .copied()
            .find(|&id| param.uses.admits(id))
            .or_else(|| {
                all_reps
                    .iter()
                    .map(|r| r.id)
                    .find(|&id| param.uses.admits(id))
            })
            .unwrap_or_else(|| {
                panic!(
                    "no admissible representation for `{}` in entry `{}`",
                    param.name, entry.name
                )
            });
        assigned.insert(param.name.clone(), chosen);
    }

    let mut bindings = ElementBindings::new();
    for (k, v) in assigned {
        bindings = bindings.bind(&k, v);
    }
    bindings
}

fn check_single_source(path: &str, text: &str) -> CheckedModule {
    let mut set = SourceSet::default();
    set.push(SourceFile {
        path: path.to_string(),
        text: text.to_string(),
    });
    check_source(set).unwrap_or_else(|d| panic!("check_source failed for {path}:\n{d}"))
}

fn build_entry(module: &CheckedModule, name: &str, bindings: ElementBindings) -> LogicalEntry {
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry `{name}` not found"));
    module
        .entry(info.id, &bindings)
        .unwrap_or_else(|e| panic!("failed to instantiate entry `{name}`: {e:?}"))
}

fn assert_interp_matches_oracle(
    entry: &LogicalEntry,
    oracle_args: Vec<(Option<TensorData>, Option<ReferenceScalar>)>,
    loop_args: &[InterpArg],
    admit: AdmitContract,
) {
    let program = lift_entry(entry, admit);
    let loop_out = eval_program(&program, loop_args);

    let mut oracle = Interpreter::new(entry);
    let mut flat_args = Vec::with_capacity(oracle_args.len());
    for (tensor, scalar) in oracle_args {
        if let Some(td) = tensor {
            let tid = oracle.add_tensor(td);
            flat_args.push(Arg::Tensor(tid));
        } else if let Some(sc) = scalar {
            flat_args.push(Arg::Scalar(sc));
        }
    }
    let oracle_out = oracle
        .run(&flat_args)
        .unwrap_or_else(|e| panic!("seismic-lang oracle failed: {e:?}"));

    // Flatten LoopIR result leaves in declaration order and compare bit-for-bit.
    let mut loop_leaves = Vec::new();
    flatten_interp_value(&loop_out.result, &mut loop_leaves);
    let oracle_results: Vec<_> = oracle_out.results().collect();
    assert_eq!(
        loop_leaves.len(),
        oracle_results.len(),
        "result leaf count mismatch: LoopIR={}, oracle={}",
        loop_leaves.len(),
        oracle_results.len()
    );

    for (idx, (leaf, o_res)) in loop_leaves.iter().zip(oracle_results.iter()).enumerate() {
        match (leaf, o_res.value()) {
            (InterpValue::Scalar(ls), OutcomeValue::Scalar(os)) => {
                assert_eq!(
                    ls.bits(),
                    os.bits(),
                    "scalar result leaf {idx} bit mismatch: LoopIR={ls:?} (0x{:x}), oracle={os:?} (0x{:x})",
                    ls.bits(),
                    os.bits()
                );
            }
            (InterpValue::Tensor(lt), OutcomeValue::Tensor(ot)) => {
                assert_eq!(
                    lt.shape,
                    ot.shape(),
                    "tensor result leaf {idx} shape mismatch"
                );
                for i in 0..ot.element_count() {
                    let obits = ot.read_bits(i).expect("oracle tensor read_bits");
                    let lbits = lt.data[i].bits();
                    assert_eq!(
                        lbits, obits,
                        "tensor result leaf {idx} element {i} bit mismatch: LoopIR={:?} (0x{lbits:x}), oracle=0x{obits:x}",
                        lt.data[i]
                    );
                }
            }
            (l, _) => panic!("result leaf {idx} kind mismatch: LoopIR={l:?}"),
        }
    }
}

fn flatten_interp_value<'a>(val: &'a InterpValue, out: &mut Vec<&'a InterpValue>) {
    match val {
        InterpValue::Tuple(items) => {
            for item in items {
                flatten_interp_value(item, out);
            }
        }
        other => out.push(other),
    }
}

fn count_stmts(block: &Block, pred: &dyn Fn(&Stmt) -> bool) -> usize {
    let mut count = 0;
    for (_, s) in &block.stmts {
        if pred(s) {
            count += 1;
        }
        match s {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                count += count_stmts(then_block, pred);
                count += count_stmts(else_block, pred);
            }
            Stmt::For { body, .. } => {
                count += count_stmts(body, pred);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                count += count_stmts(cond_block, pred);
                count += count_stmts(body, pred);
            }
            _ => {}
        }
    }
    count
}

fn has_fma_expr(block: &Block) -> bool {
    fn expr_has_fma(e: &PureExpr) -> bool {
        match e {
            PureExpr::Fma { .. } => true,
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => expr_has_fma(arg),
            PureExpr::Binary { lhs, rhs, .. } => expr_has_fma(lhs) || expr_has_fma(rhs),
            PureExpr::Math { args, .. } => args.iter().any(expr_has_fma),
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => expr_has_fma(cond) || expr_has_fma(then_val) || expr_has_fma(else_val),
            _ => false,
        }
    }
    count_stmts(block, &|s| match s {
        Stmt::Let { expr, .. } => expr_has_fma(expr),
        Stmt::Store { value, .. } => expr_has_fma(value),
        _ => false,
    }) > 0
}

// ============================================================================
// 1. Full 59-File Corpus Lift Test (0 drops, 0 panics)
// ============================================================================

#[test]
fn lift_all_linked_entries_across_59_seismic_files_with_zero_drops() {
    let inf = inference_root();
    let engine_files: Vec<_> = std::fs::read_dir(inf.join("engine/kernels/kernels"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "seismic"))
        .collect();
    let std_files: Vec<_> = std::fs::read_dir(inf.join("seismic-std/lib/kernels"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "seismic"))
        .collect();
    assert_eq!(engine_files.len(), 32, "expected 32 engine .seismic files");
    assert!(
        std_files.len() >= 25,
        "expected >=25 seismic-std kernel files, found {}",
        std_files.len()
    );

    let module = full_production_corpus();
    let entries = module.entries();
    assert!(!entries.is_empty());

    let mut lifted = 0usize;
    let mut internal_helpers = 0usize;
    let mut domain_counts: HashMap<WorkDomainKind, usize> = HashMap::new();
    let mut while_loops_total = 0usize;
    let mut load_acquire_total = 0usize;

    for info in entries {
        let bindings = synthesize_valid_bindings(info);
        let logical = match module.entry(info.id, &bindings) {
            Ok(l) => l,
            Err(e) if e.to_string().contains("external entry dimensions") => {
                internal_helpers += 1;
                continue;
            }
            Err(e) => panic!("failed to instantiate entry `{}`: {e}", info.name),
        };
        let prog = lift_entry(&logical, AdmitContract::Standard);

        assert!(
            !prog.work_domains.is_empty(),
            "entry `{}` produced 0 work domains",
            info.name
        );
        for wd in &prog.work_domains {
            *domain_counts.entry(wd.kind).or_default() += 1;
        }
        while_loops_total += count_stmts(&prog.body, &|s| matches!(s, Stmt::While { .. }));
        load_acquire_total += count_stmts(&prog.body, &|s| {
            matches!(
                s,
                Stmt::Atomic {
                    op: AtomicOp::LoadAcquireU64,
                    ..
                }
            )
        });
        lifted += 1;
    }

    assert_eq!(
        lifted + internal_helpers,
        entries.len(),
        "every linked entry must lift with 0 drops"
    );
    assert!(lifted >= 250, "expected >= 250 lifted entries, got {lifted}");
    assert_eq!(
        while_loops_total, 0,
        "one-shot load_acquire_u64 in .seismic source must never synthesize heuristic Stmt::While loops"
    );
    assert!(
        load_acquire_total > 0,
        "expected routed.seismic awaited entries to lift LoadAcquireU64 atomics"
    );
    assert!(
        domain_counts.get(&WorkDomainKind::Contraction).copied().unwrap_or(0) > 0,
        "expected structural Contraction work domains"
    );
    assert!(
        domain_counts.get(&WorkDomainKind::Parallel).copied().unwrap_or(0) > 0,
        "expected structural Parallel work domains"
    );
}

// ============================================================================
// 2. Guarded Load Invariant (`attention.seismic:624-634` `block_read`)
// ============================================================================

#[test]
fn guarded_load_block_read_never_reads_oob_and_matches_oracle() {
    // Test the REAL linked `block_read` from `attention.seismic:624-634`!
    let corpus = full_production_corpus();
    let entry = build_entry(corpus, "block_read", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Exact);

    // Structural invariant: the load must live inside a nested Stmt::If, NOT at root scope.
    let root_loads = prog
        .body
        .stmts
        .iter()
        .filter(|(_, s)| matches!(s, Stmt::Load { .. }))
        .count();
    assert_eq!(root_loads, 0, "guarded bitmap load must NEVER be hoisted to root scope");
    let total_loads = count_stmts(&prog.body, &|s| matches!(s, Stmt::Load { .. }));
    assert_eq!(total_loads, 1, "expected 1 guarded Stmt::Load inside Stmt::If");

    // Case 1: B=1, ordinal=32, block_rows=1 -> block=32, block/32=1 == B (OOB if not guarded!)
    let bitmap_vals = [0x0000_0005u32]; // bits 0 and 2 set
    for (ordinal, block_rows) in [(32, 1), (0, 1), (1, 1), (2, 1), (-1, 1), (0, 0), (100, 1)] {
        let td = TensorData::dense(DType::U32, vec![1], vec![bitmap_vals[0] as f64]);
        let it = InterpTensor::from_u32(vec![1], &bitmap_vals);
        assert_interp_matches_oracle(
            &entry,
            vec![
                (Some(td), None),
                (None, Some(ReferenceScalar::I32(ordinal))),
                (None, Some(ReferenceScalar::I32(block_rows))),
            ],
            &[
                InterpArg::Tensor(it),
                InterpArg::Scalar(ReferenceScalar::I32(ordinal)),
                InterpArg::Scalar(ReferenceScalar::I32(block_rows)),
            ],
            AdmitContract::Exact,
        );
    }
}

// ============================================================================
// 3. Exact FMA vs Separate Mul+Add (`recurrent.seismic`)
// ============================================================================

#[test]
fn recurrent_fma_vs_separate_mul_add_strictly_distinct_and_matches_oracle() {
    // Choose a, b, c where fma(a, b, c) != (a * b) + c in IEEE-754 f32 due to
    // intermediate rounding cancellation:
    // a = 1.0 + 2^-23, b = 1.0 - 2^-23, c = -1.0
    // Exact a*b = 1 - 2^-46; rounded (a*b) = 1.0 -> (a*b) + c = 0.0
    // FMA(a, b, c) = -2^-46 != 0.0!
    let a = f32::from_bits(0x3f80_0001); // 1.0 + 2^-23
    let b = f32::from_bits(0x3f7f_ffff); // 1.0 - 2^-24
    let c = -1.0f32;

    let src = r#"
fn fma_vs_mul_add(a: f32, b: f32, c: f32) -> (f32, f32):
    let fused = fma(a, b, c)
    let separate = (a * b) + c
    return (fused, separate)
"#;
    let module = check_single_source("fma_test.seismic", src);
    let entry = build_entry(&module, "fma_vs_mul_add", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Exact);

    assert!(has_fma_expr(&prog.body), "PureExpr::Fma must be preserved");

    let args = [
        InterpArg::Scalar(ReferenceScalar::F32(a.to_bits())),
        InterpArg::Scalar(ReferenceScalar::F32(b.to_bits())),
        InterpArg::Scalar(ReferenceScalar::F32(c.to_bits())),
    ];
    let out = eval_program(&prog, &args);
    let InterpValue::Tuple(items) = &out.result else {
        panic!("expected tuple return");
    };
    let InterpValue::Scalar(fused) = items[0] else { panic!() };
    let InterpValue::Scalar(sep) = items[1] else { panic!() };
    assert_ne!(
        fused.bits(),
        sep.bits(),
        "FMA and separate mul+add must produce distinct bit patterns on cancellation input"
    );

    assert_interp_matches_oracle(
        &entry,
        vec![
            (None, Some(ReferenceScalar::F32(a.to_bits()))),
            (None, Some(ReferenceScalar::F32(b.to_bits()))),
            (None, Some(ReferenceScalar::F32(c.to_bits()))),
        ],
        &args,
        AdmitContract::Exact,
    );

    // Also verify real `recurrent.seismic` entries in the linked corpus preserve `PureExpr::Fma`.
    let corpus = full_production_corpus();
    let rec_entry_info = corpus
        .entries()
        .iter()
        .find(|e| e.name.contains("recurrent") || e.name.contains("delta"))
        .expect("corpus must contain a recurrent/delta entry");
    let rec_entry = build_entry(corpus, &rec_entry_info.name, synthesize_valid_bindings(rec_entry_info));
    let rec_prog = lift_entry(&rec_entry, AdmitContract::Exact);
    assert!(
        has_fma_expr(&rec_prog.body),
        "real recurrent entry `{}` must preserve PureExpr::Fma",
        rec_entry_info.name
    );
}

// ============================================================================
// 4. Multi-Output Tuple & Rounded vs Unrounded Dual-Use `UseEdge` (`streams.seismic`)
// ============================================================================

#[test]
fn streams_reordered_tuple_and_dual_use_edges_match_oracle() {
    let corpus = full_production_corpus();
    let entry_info = corpus
        .entries()
        .iter()
        .find(|e| e.name == "stream_mix_down")
        .expect("stream_mix_down must exist in corpus");
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::F16))
        .bind("NW", dense(DType::F32))
        .bind("DW", dense(DType::F32))
        .bind("IW", dense(DType::F32));
    let entry = build_entry(corpus, &entry_info.name, bindings);
    let prog = lift_entry(&entry, AdmitContract::Standard);

    // Exact 3-tensor tuple return: (low, inject, inverse)
    let RegionValue::Tuple(ref ret_items) = prog.result else {
        panic!("stream_mix_down must return RegionValue::Tuple, got {:?}", prog.result);
    };
    assert_eq!(ret_items.len(), 3, "stream_mix_down returns 3 tensors");
    assert!(
        ret_items.iter().all(|r| matches!(r, RegionValue::Tensor(_))),
        "all 3 return items must be tensors"
    );
    // Distinct tensors in exact order (low, inject, inverse)
    let tids: Vec<TensorId> = ret_items
        .iter()
        .map(|r| match r {
            RegionValue::Tensor(t) => *t,
            _ => unreachable!(),
        })
        .collect();
    assert_ne!(tids[0], tids[1]);
    assert_ne!(tids[1], tids[2]);
    assert_ne!(tids[0], tids[2]);

    // Verify UseEdge captures BOTH rounded (F16) and unrounded (None) uses!
    let has_rounded_edge = prog.use_edges.iter().any(|e| e.rounded_repr == Some(dense(DType::F16)));
    let has_unrounded_edge = prog.use_edges.iter().any(|e| e.rounded_repr.is_none());
    assert!(has_rounded_edge, "expected rounded_repr=Some(F16) UseEdge in stream_mix_down");
    assert!(has_unrounded_edge, "expected rounded_repr=None UseEdge in stream_mix_down");

    // Differential check against seismic-lang oracle: M=1, H=2, S=2, LR=2, C=1
    let hidden_v = [0.5f32, -0.25, 1.0, 0.75]; // [1, 2, 2]
    let norm_v = [1.0f32, 0.5, 0.75, 1.25]; // [2, 2]
    let dw_v = [0.2f32, -0.1, 0.3, 0.4, -0.5, 0.6, 0.1, -0.2]; // [2, 4]
    let iw_v = [0.1f32, 0.2, -0.3, 0.4, 0.5, -0.1, 0.2, 0.3]; // [2, 4]
    let eps = 1e-5f32;

    assert_interp_matches_oracle(
        &entry,
        vec![
            (Some(TensorData::dense(DType::F32, vec![1, 2, 2], hidden_v.iter().map(|&x| x as f64).collect())), None),
            (Some(TensorData::dense(DType::F32, vec![2, 2], norm_v.iter().map(|&x| x as f64).collect())), None),
            (Some(TensorData::dense(DType::F32, vec![2, 4], dw_v.iter().map(|&x| x as f64).collect())), None),
            (Some(TensorData::dense(DType::F32, vec![2, 4], iw_v.iter().map(|&x| x as f64).collect())), None),
            (None, Some(ReferenceScalar::F32(eps.to_bits()))),
        ],
        &[
            InterpArg::Tensor(InterpTensor::from_f32(vec![1, 2, 2], &hidden_v)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &norm_v)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 4], &dw_v)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![2, 4], &iw_v)),
            InterpArg::Scalar(ReferenceScalar::F32(eps.to_bits())),
        ],
        AdmitContract::Standard,
    );
}

// ============================================================================
// 5. Routed Host-Device One-Shot `LoadAcquireU64` Lifting & Oracle Equivalence
// ============================================================================

#[test]
fn routed_down_sited_lifts_acquire_and_matches_oracle() {
    let corpus = full_production_corpus();
    let entry_info = corpus
        .entries()
        .iter()
        .find(|e| e.name == "routed_down_sited")
        .expect("routed_down_sited must exist in corpus");
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::F32))
        .bind("R", dense(DType::F32));
    let entry = build_entry(corpus, &entry_info.name, bindings);
    let prog = lift_entry(&entry, AdmitContract::Standard);

    // One-shot `load_acquire_u64` in `.seismic` source must ALWAYS lift as a
    // single `Stmt::Atomic { op: LoadAcquireU64, ordering: Acquire, scope: System }`
    // with ZERO heuristic `Stmt::While` synthesis (100% semantically identical to
    // `seismic-lang::Interpreter`).
    let while_count = count_stmts(&prog.body, &|s| matches!(s, Stmt::While { .. }));
    assert_eq!(
        while_count, 0,
        "routed_down_sited must NOT synthesize heuristic Stmt::While loops, found {while_count}"
    );
    let system_acquires = count_stmts(&prog.body, &|s| {
        matches!(
            s,
            Stmt::Atomic {
                op: AtomicOp::LoadAcquireU64,
                ordering: MemoryOrdering::Acquire,
                scope: SyncScope::System,
                ..
            }
        )
    });
    assert!(
        system_acquires >= 1,
        "routed_down_sited must lift awaited load_acquire_u64 to system-scoped Stmt::Atomic, found {system_acquires}"
    );

    // Differential test against oracle: M=1, H=2, K=1, FLIGHT=2, SW=8 (SLOT_PAYLOAD=8)
    // step: [q_low=7, q_high=0, front=0, guesses=0, rows=1]
    // slot = 7 % 2 = 1.
    // Case A (succeeded):   site[1, SLOT_REQUEST(0..2)] = 7, site[1, SLOT_ANSWER(2..4)] = 7
    // Case B (failed):      site[1, SLOT_REQUEST(0..2)] = 7, site[1, SLOT_ANSWER(2..4)] = 7 | (1 << 63)
    // Case C (unrequested): site[1, SLOT_REQUEST(0..2)] = 0, site[1, SLOT_ANSWER(2..4)] = 0
    // Case D (unanswered):  site[1, SLOT_REQUEST(0..2)] = 7, site[1, SLOT_ANSWER(2..4)] = 0
    // Case E (withdrawn):   site[1, SLOT_REQUEST(0..2)] = 9, site[1, SLOT_ANSWER(2..4)] = 0
    let base_v = [1.0f32, 2.0];
    let pub_v = [0.5f32, -0.5]; // [1, 1, 2]
    let sources_v = [-1i32, 1]; // SOURCE_ROWS=2: row 0 = record (-1), row 1 = site (1 => any_sited true!)
    let weights_v = [0.25f32]; // [1, 1]
    let step_v = [7i32, 0, 0, 0, 1];
    let site_out_v = vec![3.0f32; 2 * 16 * 2]; // [FLIGHT=2, VERIFY_ROWS=16, H=2]

    for (req_lo, ans_lo, ans_hi, _label) in [
        (7i32, 7i32, 0i32, "succeeded"),
        (7i32, 7i32, i32::MIN, "failed_bit"),
        (0i32, 0i32, 0i32, "unrequested"),
        (7i32, 0i32, 0i32, "unanswered_one_shot"),
        (9i32, 0i32, 0i32, "withdrawn"),
    ] {
        let mut site_v = vec![0i32; 2 * 8];
        // slot 1: SLOT_REQUEST=0 (lo=req_lo, hi=0), SLOT_ANSWER=2 (lo=ans_lo, hi=ans_hi)
        site_v[8 + 0] = req_lo;
        site_v[8 + 1] = 0;
        site_v[8 + 2] = ans_lo;
        site_v[8 + 3] = ans_hi;

        assert_interp_matches_oracle(
            &entry,
            vec![
                (Some(TensorData::dense(DType::F32, vec![1, 2], base_v.iter().map(|&x| x as f64).collect())), None),
                (Some(TensorData::dense(DType::F32, vec![1, 1, 2], pub_v.iter().map(|&x| x as f64).collect())), None),
                (Some(TensorData::dense(DType::I32, vec![2, 1, 1], sources_v.iter().map(|&x| x as f64).collect())), None),
                (Some(TensorData::dense(DType::F32, vec![1, 1], weights_v.iter().map(|&x| x as f64).collect())), None),
                (Some(TensorData::dense(DType::I32, vec![5], step_v.iter().map(|&x| x as f64).collect())), None),
                (Some(TensorData::dense(DType::I32, vec![2, 8], site_v.iter().map(|&x| x as f64).collect())), None),
                (Some(TensorData::dense(DType::F32, vec![2, 16, 2], site_out_v.iter().map(|&x| x as f64).collect())), None),
            ],
            &[
                InterpArg::Tensor(InterpTensor::from_f32(vec![1, 2], &base_v)),
                InterpArg::Tensor(InterpTensor::from_f32(vec![1, 1, 2], &pub_v)),
                InterpArg::Tensor(InterpTensor::from_i32(vec![2, 1, 1], &sources_v)),
                InterpArg::Tensor(InterpTensor::from_f32(vec![1, 1], &weights_v)),
                InterpArg::Tensor(InterpTensor::from_i32(vec![5], &step_v)),
                InterpArg::Tensor(InterpTensor::from_i32(vec![2, 8], &site_v)),
                InterpArg::Tensor(InterpTensor::from_f32(vec![2, 16, 2], &site_out_v)),
            ],
            AdmitContract::Standard,
        );
    }

    // One-shot observation on awaited storage must NEVER spin (Astra mka2ca):
    // `return load_acquire_u64(x[0]) != q` with x=[4, 0], q=7 must return `true`
    // on the very first acquire (polls == 1) without lifting a While loop.
    {
        let src = r#"
fn one_shot_obs(x: &tensor[2] i32, q: u64) -> bool:
    return load_acquire_u64(x[0]) != q
"#;
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "one_shot_obs.seismic".to_owned(),
            text: src.to_owned(),
        }]))
        .expect("check one_shot_obs");
        let entry = build_entry(&module, "one_shot_obs", ElementBindings::new());
        let mut obs_prog = lift_entry(&entry, AdmitContract::Standard);
        obs_prog.tensors[0].view.access = seismic_loop_ir::StorageAccess::Awaited;
        let mut polls = 0usize;
        let mut hook = |_tid: TensorId, _idxs: &[i64], _tensors: &mut [InterpTensor]| {
            polls += 1;
        };
        let outcome = eval_program_with_hook(
            &obs_prog,
            &[
                InterpArg::Tensor(InterpTensor::from_i32(vec![2], &[4, 0])),
                InterpArg::Scalar(ReferenceScalar::U64(7)),
            ],
            Some(&mut hook),
        );
        assert_eq!(polls, 1, "one-shot load_acquire_u64 != q must execute exactly 1 acquire");
        assert_eq!(
            outcome.result,
            InterpValue::Scalar(ReferenceScalar::Bool(true))
        );
    }
}

#[test]
fn interpreter_executes_multi_iteration_while_wait_loop_with_host_update() {
    // Construct a Stmt::While that polls an awaited u64 slot until it equals 42,
    // using the pre-acquire hook to simulate the host publishing 42 on poll #3.
    let slot_tid = TensorId(0);
    let observed = ValId(0);
    let prog = LoopProgram {
        source_hash: 0,
        params: vec![RegionParam::Tensor(slot_tid)],
        tensors: vec![TensorDecl {
            id: slot_tid,
            view: PhysicalView {
                storage: StorageId(0),
                repr: dense(DType::I32),
                decoded_dtype: DType::I32,
                extents: vec![SymExpr::Const(2)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::Awaited,
                slab: None,
            },
            role: TensorRole::InOut,
        }],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![RegionParam::Tensor(slot_tid)],
            stmts: vec![(
                StmtId(0),
                Stmt::While {
                    domain: WorkDomainId(1),
                    cond_block: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::Atomic {
                                scope_id: ControlScopeId(1),
                                dst_val: observed,
                                op: AtomicOp::LoadAcquireU64,
                                tensor: slot_tid,
                                indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                                args: vec![],
                                ordering: MemoryOrdering::Acquire,
                                scope: SyncScope::System,
                                dtype: DType::U64,
                                slot_view: None,
                            },
                        )],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    cond: PureExpr::Binary {
                        op: PureBinaryOp::Ne,
                        lhs: Box::new(PureExpr::Val(observed)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                        dtype: DType::Bool,
                    },
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(2),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                },
            )],
            yields: vec![RegionValue::Scalar(PureExpr::Val(observed), DType::U64)],
                        local_scratches: Vec::new(),
        },
        result: RegionValue::Scalar(PureExpr::Val(observed), DType::U64),
        use_edges: vec![],
        admit: AdmitContract::Exact,
        work_domains: vec![
            WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
            WorkDomainRecord {
                id: WorkDomainId(1),
                kind: WorkDomainKind::ControlLoop,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            },
        ],
    };

    let mut polls = 0usize;
    let mut hook = |tid: TensorId, _idxs: &[i64], tensors: &mut [InterpTensor]| {
        polls += 1;
        if polls == 3 {
            tensors[tid.0 as usize].write(&[0], ReferenceScalar::I32(42));
            tensors[tid.0 as usize].write(&[1], ReferenceScalar::I32(0));
        }
    };
    let out = eval_program_with_hook(
        &prog,
        &[InterpArg::Tensor(InterpTensor::from_i32(vec![2], &[0, 0]))],
        Some(&mut hook),
    );
    assert_eq!(polls, 3, "wait loop must poll until host writes 42");
    assert_eq!(out.result, InterpValue::Scalar(ReferenceScalar::U64(42)));
}

// ============================================================================
// 6. Renamed & Restructured Program Equivalence (Zero Op-Name Sensitivity)
// ============================================================================

#[test]
fn renamed_and_restructured_programs_produce_identical_results() {
    let src_a = r#"
fn dot_orig[M, K](x: &tensor[M, K] f32, w: &tensor[K] f32) -> tensor[M] f32:
    let mut y = tensor[M] f32
    parallel for row in 0..M:
        let mut acc = f32(0.0)
        for col in 0..K:
            acc = fma(x[row, col], w[col], acc)
        y[row] = acc
    return y
"#;
    let src_b = r#"
fn helper_inner[K](row_vec: &tensor[K] f32, weights: &tensor[K] f32) -> f32:
    let mut s = f32(0.0)
    for idx in 0..K:
        s = fma(row_vec[idx], weights[idx], s)
    return s

fn completely_different_name[R, C](mat: &tensor[R, C] f32, vec: &tensor[C] f32) -> tensor[R] f32:
    let mut out = tensor[R] f32
    parallel for r in 0..R:
        out[r] = helper_inner(mat[r, :], vec)
    return out
"#;
    let mod_a = check_single_source("a.seismic", src_a);
    let mod_b = check_single_source("b.seismic", src_b);
    let entry_a = build_entry(&mod_a, "dot_orig", ElementBindings::new());
    let entry_b = build_entry(&mod_b, "completely_different_name", ElementBindings::new());

    let prog_a = lift_entry(&entry_a, AdmitContract::Exact);
    let prog_b = lift_entry(&entry_b, AdmitContract::Exact);

    // Both must classify the inner loop as Contraction and outer as Parallel!
    for (name, p) in [("orig", &prog_a), ("renamed", &prog_b)] {
        assert!(
            p.work_domains.iter().any(|d| d.kind == WorkDomainKind::Parallel),
            "{name} must classify outer loop as Parallel"
        );
        assert!(
            p.work_domains.iter().any(|d| d.kind == WorkDomainKind::Contraction),
            "{name} must classify inner FMA loop as Contraction"
        );
    }

    let x_v = [1.25f32, -0.5, 2.0, 0.75, -1.5, 3.0];
    let w_v = [0.5f32, -2.0, 1.5];
    let args = [
        InterpArg::Tensor(InterpTensor::from_f32(vec![2, 3], &x_v)),
        InterpArg::Tensor(InterpTensor::from_f32(vec![3], &w_v)),
    ];

    let out_a = eval_program(&prog_a, &args);
    let out_b = eval_program(&prog_b, &args);
    assert_eq!(out_a.result, out_b.result, "renamed & restructured programs must match bit-for-bit");

    assert_interp_matches_oracle(
        &entry_a,
        vec![
            (Some(TensorData::dense(DType::F32, vec![2, 3], x_v.iter().map(|&v| v as f64).collect())), None),
            (Some(TensorData::dense(DType::F32, vec![3], w_v.iter().map(|&v| v as f64).collect())), None),
        ],
        &args,
        AdmitContract::Exact,
    );
    assert_interp_matches_oracle(
        &entry_b,
        vec![
            (Some(TensorData::dense(DType::F32, vec![2, 3], x_v.iter().map(|&v| v as f64).collect())), None),
            (Some(TensorData::dense(DType::F32, vec![3], w_v.iter().map(|&v| v as f64).collect())), None),
        ],
        &args,
        AdmitContract::Exact,
    );
}

// ============================================================================
// 7. Interpreter Panics on OOB Access (Zero Silent Fallback)
// ============================================================================

#[test]
#[should_panic(expected = "out-of-bounds tensor access")]
fn interpreter_panics_immediately_on_oob_load() {
    let tid = TensorId(0);
    let dst = ValId(0);
    let prog = LoopProgram {
        source_hash: 0,
        params: vec![RegionParam::Tensor(tid)],
        tensors: vec![TensorDecl {
            id: tid,
            view: PhysicalView {
                storage: StorageId(0),
                repr: dense(DType::U32),
                decoded_dtype: DType::U32,
                extents: vec![SymExpr::Const(1)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access: StorageAccess::DeviceRead,
                slab: None,
            },
            role: TensorRole::Input,
        }],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![RegionParam::Tensor(tid)],
            stmts: vec![(
                StmtId(0),
                Stmt::Load {
                    scope: ControlScopeId(0),
                    dst,
                    tensor: tid,
                    indices: vec![PureExpr::Const(ReferenceScalar::I32(1))],
                    dtype: DType::U32,
                    component: None,
                },
            )],
            yields: vec![RegionValue::Scalar(PureExpr::Val(dst), DType::U32)],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Scalar(PureExpr::Val(dst), DType::U32),
        use_edges: vec![],
        admit: AdmitContract::Exact,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let _ = eval_program(&prog, &[InterpArg::Tensor(InterpTensor::from_u32(vec![1], &[7]))]);
}

// ============================================================================
// 8. `readout.seismic:368` 4-Tensor Tuple & Reduce/Elementwise Oracle Parity
// ============================================================================

#[test]
fn readout_top_rows_tuple_and_reduce_elementwise_match_oracle() {
    let corpus = full_production_corpus();
    let entry_info = corpus
        .entries()
        .iter()
        .find(|e| e.name == "readout_top_rows")
        .expect("readout_top_rows must exist in corpus");
    let bindings = ElementBindings::new()
        .bind("A", dense(DType::F16))
        .bind("NW", dense(DType::F32));
    let entry = build_entry(corpus, &entry_info.name, bindings);
    let prog = lift_entry(&entry, AdmitContract::Standard);

    let RegionValue::Tuple(ref items) = prog.result else {
        panic!("readout_top_rows must return RegionValue::Tuple");
    };
    assert_eq!(items.len(), 4, "readout_top_rows returns (logits, threshold, features, length)");
    let tids: Vec<TensorId> = items
        .iter()
        .map(|r| match r {
            RegionValue::Tensor(t) => *t,
            other => panic!("expected Tensor in readout_top_rows tuple, got {other:?}"),
        })
        .collect();
    assert_eq!(prog.tensors[tids[0].0 as usize].view.repr, dense(DType::F32));
    assert_eq!(prog.tensors[tids[1].0 as usize].view.repr, dense(DType::F32));
    assert_eq!(prog.tensors[tids[2].0 as usize].view.repr, dense(DType::F16));
    assert_eq!(prog.tensors[tids[3].0 as usize].view.repr, dense(DType::F32));

    // Differential test of Reduce (sum, max, min, argmax) + Elementwise against oracle.
    let src = r#"
fn reduce_all[N](x: &tensor[N] f32) -> (f32, f32, f32, i32) where N >= 1:
    let sq = x * x
    let s = reduce(sq, 0, sum)
    let mx = reduce(x, 0, max)
    let mn = reduce(x, 0, min)
    let am = reduce(x, 0, argmax)
    return (s, mx, mn, am)
"#;
    let module = check_single_source("reduce_all.seismic", src);
    let red_entry = build_entry(&module, "reduce_all", ElementBindings::new());
    let x_v = [-1.5f32, 3.25, 3.25, 0.5, -2.0]; // tie at index 1 and 2 -> argmax must pick 1!
    assert_interp_matches_oracle(
        &red_entry,
        vec![(
            Some(TensorData::dense(
                DType::F32,
                vec![5],
                x_v.iter().map(|&v| v as f64).collect(),
            )),
            None,
        )],
        &[InterpArg::Tensor(InterpTensor::from_f32(vec![5], &x_v))],
        AdmitContract::Exact,
    );
}

// ============================================================================
// 9. Same `ValId` Rounded vs Unrounded Dual-Use `UseEdge` Distinction
// ============================================================================

#[test]
fn dual_use_edge_distinguishes_same_val_id_rounded_vs_unrounded() {
    let src = r#"
fn dual_use[N](x: &tensor[N] f32) -> (tensor[N] f16, tensor[N] f32):
    let mut rounded = tensor[N] f16
    let mut exact = tensor[N] f32
    parallel for i in 0..N:
        let v = x[i] * f32(1.3333333)
        rounded[i] = f16(v)
        exact[i] = v + f32(0.1)
    return (rounded, exact)
"#;
    let module = check_single_source("dual_use.seismic", src);
    let entry = build_entry(&module, "dual_use", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);

    // Find a ValId that has BOTH a rounded_repr=Some(F16) edge AND a rounded_repr=None edge.
    let dual_val = prog.use_edges.iter().find_map(|e1| {
        let r1 = e1.rounded_repr?;
        prog.use_edges
            .iter()
            .find(|e2| e2.val == e1.val && e2.rounded_repr.is_none() && e2.consumer != e1.consumer)
            .map(|_| (e1.val, r1))
    });
    assert!(
        dual_val.is_some(),
        "expected same ValId to carry distinct rounded_repr=Some(F16) and rounded_repr=None UseEdges"
    );

    let x_v = [0.1234567f32, -0.9876543, 1.5, 2.7182817];
    assert_interp_matches_oracle(
        &entry,
        vec![(
            Some(TensorData::dense(
                DType::F32,
                vec![4],
                x_v.iter().map(|&v| v as f64).collect(),
            )),
            None,
        )],
        &[InterpArg::Tensor(InterpTensor::from_f32(vec![4], &x_v))],
        AdmitContract::Standard,
    );
}

// ============================================================================
// 10. Returned Tensor Slice Views Preserve Exact Offset & Extents
// ============================================================================

#[test]
fn returned_tensor_slice_views_match_oracle_exact_offset_and_extents() {
    // 1. Returning a 1D slice view `x[1:3]` of an owned [4] tensor (matches
    //    `p20-call-returns-view-of-owned.seismic`).
    let src_1d = r#"
fn part(x: tensor[4] f32) -> tensor[2] f32:
    return x[1:3]
fn probe(x: &tensor[4] f32) -> tensor[2] f32:
    return part(to_owned(x))
"#;
    let mod_1d = check_single_source("ret_slice_1d.seismic", src_1d);
    let entry_1d = build_entry(&mod_1d, "probe", ElementBindings::new());
    let x1 = [10.0f32, 20.0, 30.0, 40.0];
    assert_interp_matches_oracle(
        &entry_1d,
        vec![(
            Some(TensorData::dense(
                DType::F32,
                vec![4],
                x1.iter().map(|&v| v as f64).collect(),
            )),
            None,
        )],
        &[InterpArg::Tensor(InterpTensor::from_f32(vec![4], &x1))],
        AdmitContract::Exact,
    );

    // 2. Returning a 2D slice view `a[1:3, 1:4]` and a 1D row slice `b[2, 2:4]` in a tuple.
    let src_2d = r#"
fn slice_2d(x: &tensor[3, 5] f32) -> (tensor[2, 3] f32, tensor[2] f32):
    let a = to_owned(x)
    let b = to_owned(x)
    return (a[1:3, 1:4], b[2, 2:4])
"#;
    let mod_2d = check_single_source("ret_slice_2d.seismic", src_2d);
    let entry_2d = build_entry(&mod_2d, "slice_2d", ElementBindings::new());
    let x2: Vec<f32> = (1..=15).map(|i| i as f32).collect();
    assert_interp_matches_oracle(
        &entry_2d,
        vec![(
            Some(TensorData::dense(
                DType::F32,
                vec![3, 5],
                x2.iter().map(|&v| v as f64).collect(),
            )),
            None,
        )],
        &[InterpArg::Tensor(InterpTensor::from_f32(vec![3, 5], &x2))],
        AdmitContract::Exact,
    );

    // 3. Direct `interp.rs` PhysicalView alias check: a returned `TensorDecl`
    //    sharing `StorageId(0)` with `byte_offset = 4` and `extents = [2]`
    //    must return `[x[1], x[2]]`, not the full base `[4]` tensor.
    let base_tid = TensorId(0);
    let view_tid = TensorId(1);
    let prog = LoopProgram {
        source_hash: 0,
        params: vec![RegionParam::Tensor(base_tid)],
        tensors: vec![
            TensorDecl {
                id: base_tid,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(4)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Input,
            },
            TensorDecl {
                id: view_tid,
                view: PhysicalView {
                    storage: StorageId(0),
                    repr: dense(DType::F32),
                    decoded_dtype: DType::F32,
                    extents: vec![SymExpr::Const(2)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(4),
                    generation: 0,
                    access: StorageAccess::DeviceRead,
                    slab: None,
                },
                role: TensorRole::Output,
            },
        ],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![RegionParam::Tensor(base_tid)],
            stmts: vec![],
            yields: vec![RegionValue::Tensor(view_tid)],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(view_tid),
        use_edges: vec![],
        admit: AdmitContract::Exact,
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::StraightLine,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let out = eval_program(&prog, &[InterpArg::Tensor(InterpTensor::from_f32(vec![4], &x1))]);
    assert_eq!(
        out.result,
        InterpValue::Tensor(InterpTensor::from_f32(vec![2], &[20.0, 30.0]))
    );
}

#[test]
fn awaited_or_flag_does_not_synthesize_spin_wait() {
    // Astra mg6q7p counterexample: `(load_acquire_u64(x[0]) != q) or flag` on
    // awaited storage must NOT synthesize a spin-wait `Stmt::While` (which would
    // exhaust the 100,000-iteration limit when x=[4, 0], q=7, flag=false).
    let src = r#"
fn f(x: &await tensor[2] i32, q: u64, flag: bool) -> bool:
    return (load_acquire_u64(x[0]) != q) or flag
"#;
    let module = check_single_source("awaited_or_flag.seismic", src);
    let entry = build_entry(&module, "f", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);

    assert_eq!(
        prog.tensors[0].view.access,
        seismic_loop_ir::StorageAccess::Awaited,
        "parameter x must lift as Awaited storage"
    );
    let mut while_count = 0usize;
    count_whiles_recursive(&prog.body, &mut while_count);
    assert_eq!(
        while_count, 0,
        "arbitrary `Or` consuming an acquire comparison must NOT emit Stmt::While"
    );

    let mut polls = 0usize;
    let mut hook = |_tid: TensorId, _idxs: &[i64], _tensors: &mut [InterpTensor]| {
        polls += 1;
    };
    let args = [
        InterpArg::Tensor(InterpTensor::from_i32(vec![2], &[4, 0])),
        InterpArg::Scalar(ReferenceScalar::U64(7)),
        InterpArg::Scalar(ReferenceScalar::Bool(false)),
    ];
    let outcome = eval_program_with_hook(&prog, &args, Some(&mut hook));
    assert_eq!(polls, 1, "must execute exactly 1 acquire");
    assert_eq!(
        outcome.result,
        InterpValue::Scalar(ReferenceScalar::Bool(true))
    );
}

#[test]
fn awaited_ne_and_flag_does_not_synthesize_spin_wait() {
    // Astra matduu counterexample: `(load_acquire_u64(x[0]) != q) and flag` on
    // awaited storage must NOT synthesize a spin-wait `Stmt::While` (which would
    // hit the 100,000-iteration limit when x=[4, 0], q=7, flag=true).
    // Also verify `(load_acquire_u64(x[0]) == q) and flag` with an arbitrary
    // boolean parameter (not from a prior LoadAcquireU64) does NOT synthesize a spin-wait.
    let ne_and_src = r#"
fn f(x: &await tensor[2] i32, q: u64, flag: bool) -> bool:
    return (load_acquire_u64(x[0]) != q) and flag
"#;
    let module = check_single_source("awaited_ne_and_flag.seismic", ne_and_src);
    let entry = build_entry(&module, "f", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);

    assert_eq!(
        prog.tensors[0].view.access,
        seismic_loop_ir::StorageAccess::Awaited,
        "parameter x must lift as Awaited storage"
    );
    let mut while_count = 0usize;
    count_whiles_recursive(&prog.body, &mut while_count);
    assert_eq!(
        while_count, 0,
        "`(load_acquire_u64(x[0]) != q) and flag` must NOT emit Stmt::While"
    );

    let mut polls = 0usize;
    let mut hook = |_tid: TensorId, _idxs: &[i64], _tensors: &mut [InterpTensor]| {
        polls += 1;
    };
    let args = [
        InterpArg::Tensor(InterpTensor::from_i32(vec![2], &[4, 0])),
        InterpArg::Scalar(ReferenceScalar::U64(7)),
        InterpArg::Scalar(ReferenceScalar::Bool(true)),
    ];
    let outcome = eval_program_with_hook(&prog, &args, Some(&mut hook));
    assert_eq!(polls, 1, "must execute exactly 1 acquire");
    assert_eq!(
        outcome.result,
        InterpValue::Scalar(ReferenceScalar::Bool(true))
    );

    let eq_and_src = r#"
fn g(x: &await tensor[2] i32, q: u64, flag: bool) -> bool:
    return (load_acquire_u64(x[0]) == q) and flag
"#;
    let eq_mod = check_single_source("awaited_eq_and_flag.seismic", eq_and_src);
    let eq_entry = build_entry(&eq_mod, "g", ElementBindings::new());
    let eq_prog = lift_entry(&eq_entry, AdmitContract::Standard);
    let mut eq_while_count = 0usize;
    count_whiles_recursive(&eq_prog.body, &mut eq_while_count);
    assert_eq!(
        eq_while_count, 0,
        "`(load_acquire_u64(x[0]) == q) and flag` with non-acquire flag must NOT emit Stmt::While"
    );
    let mut eq_polls = 0usize;
    let mut eq_hook = |_tid: TensorId, _idxs: &[i64], _tensors: &mut [InterpTensor]| {
        eq_polls += 1;
    };
    let eq_out = eval_program_with_hook(&eq_prog, &args, Some(&mut eq_hook));
    assert_eq!(eq_polls, 1, "must execute exactly 1 acquire");
    assert_eq!(
        eq_out.result,
        InterpValue::Scalar(ReferenceScalar::Bool(false))
    );
}

#[test]
fn multi_carry_loop_with_nonlinear_carry_is_sequential_carry() {
    // Astra matduu counterexample: a loop carrying BOTH a linear contraction
    // `sum = fma(x[k], x[k], sum)` AND a nonlinear recurrence
    // `state = fma(state, state, state)` MUST classify as `SequentialCarry`,
    // never `Contraction`.
    let src = r#"
fn mixed_carries[K](x: &tensor[K] f32, init: f32) -> f32:
    let mut sum = f32(0.0)
    let mut state = init
    for k in 0..K:
        sum = fma(x[k], x[k], sum)
        state = fma(state, state, state)
    return sum + state
"#;
    let module = check_single_source("mixed_carries.seismic", src);
    let entry = build_entry(&module, "mixed_carries", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);
    assert!(
        !prog
            .work_domains
            .iter()
            .any(|d| d.kind == WorkDomainKind::Contraction),
        "multi-carry loop with nonlinear carry must NOT classify as Contraction, got {:?}",
        prog.work_domains
    );
    assert!(
        prog.work_domains
            .iter()
            .any(|d| d.kind == WorkDomainKind::SequentialCarry),
        "multi-carry loop with nonlinear carry must classify as SequentialCarry, got {:?}",
        prog.work_domains
    );
}

#[test]
fn nonlinear_fma_and_mul_recurrences_are_not_contractions() {
    // Nonlinear recurrences where a loop carry appears in a multiplicand
    // (`s = fma(s, s, s)`, `s = fma(s, w[k], s)`, `s = s * s`) MUST NOT be
    // classified as `WorkDomainKind::Contraction`.
    let nonlinear_fma_src = r#"
fn nonlinear_fma[K](w: &tensor[K] f32, init: f32) -> f32:
    let mut s = init
    for k in 0..K:
        s = fma(s, s, s)
    return s
"#;
    let nonlinear_left_src = r#"
fn nonlinear_left[K](w: &tensor[K] f32, init: f32) -> f32:
    let mut s = init
    for k in 0..K:
        s = fma(s, w[k], s)
    return s
"#;
    let nonlinear_mul_src = r#"
fn nonlinear_mul[K](w: &tensor[K] f32, init: f32) -> f32:
    let mut s = init
    for k in 0..K:
        s = s * s
    return s
"#;
    let linear_contraction_src = r#"
fn linear_dot[K](x: &tensor[K] f32, w: &tensor[K] f32) -> f32:
    let mut acc = f32(0.0)
    for k in 0..K:
        acc = fma(x[k], w[k], acc)
    return acc
"#;

    for (name, src) in [
        ("nonlinear_fma", nonlinear_fma_src),
        ("nonlinear_left", nonlinear_left_src),
        ("nonlinear_mul", nonlinear_mul_src),
    ] {
        let module = check_single_source(&format!("{name}.seismic"), src);
        let entry = build_entry(&module, name, ElementBindings::new());
        let prog = lift_entry(&entry, AdmitContract::Standard);
        assert!(
            !prog
                .work_domains
                .iter()
                .any(|d| d.kind == WorkDomainKind::Contraction),
            "{name} must NOT be classified as Contraction, got {:?}",
            prog.work_domains
        );
        assert!(
            prog.work_domains
                .iter()
                .any(|d| d.kind == WorkDomainKind::SequentialCarry),
            "{name} should be classified as SequentialCarry, got {:?}",
            prog.work_domains
        );
    }

    let dot_mod = check_single_source("linear_dot.seismic", linear_contraction_src);
    let dot_entry = build_entry(&dot_mod, "linear_dot", ElementBindings::new());
    let dot_prog = lift_entry(&dot_entry, AdmitContract::Standard);
    assert!(
        dot_prog
            .work_domains
            .iter()
            .any(|d| d.kind == WorkDomainKind::Contraction),
        "linear `acc = fma(x[k], w[k], acc)` must be classified as Contraction, got {:?}",
        dot_prog.work_domains
    );
}

#[test]
fn awaited_bitor_non_slot_failed_mask_does_not_synthesize_spin_wait() {
    // Astra m8ghkf counterexample: `(v == q) or (v == (q | u64(2)))` on awaited
    // storage must NOT synthesize a spin-wait `Stmt::While` because `u64(2)` is
    // NOT `SLOT_FAILED_BIT` (`1u64 << 63`). With `x = [6, 0]` and `q = 4`,
    // `v == 6 == (4 | 2)`, so one-shot acquire returns `true` in 1 poll.
    let src = r#"
fn f(x: &await tensor[2] i32, q: u64) -> bool:
    let v = load_acquire_u64(x[0])
    return (v == q) or (v == (q | u64(2)))
"#;
    let module = check_single_source("awaited_bitor_mask2.seismic", src);
    let entry = build_entry(&module, "f", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);

    assert_eq!(
        prog.tensors[0].view.access,
        seismic_loop_ir::StorageAccess::Awaited,
        "parameter x must lift as Awaited storage"
    );
    let mut while_count = 0usize;
    count_whiles_recursive(&prog.body, &mut while_count);
    assert_eq!(
        while_count, 0,
        "`(v == q) or (v == (q | u64(2)))` must NOT emit Stmt::While"
    );

    let mut polls = 0usize;
    let mut hook = |_tid: TensorId, _idxs: &[i64], _tensors: &mut [InterpTensor]| {
        polls += 1;
    };
    let args = [
        InterpArg::Tensor(InterpTensor::from_i32(vec![2], &[6, 0])),
        InterpArg::Scalar(ReferenceScalar::U64(4)),
    ];
    let outcome = eval_program_with_hook(&prog, &args, Some(&mut hook));
    assert_eq!(polls, 1, "must execute exactly 1 acquire");
    assert_eq!(
        outcome.result,
        InterpValue::Scalar(ReferenceScalar::Bool(true))
    );
}

#[test]
fn deep_16_chain_carry_in_fma_is_sequential_carry() {
    // Astra m8ghkf counterexample: 16 chained `+1`s from carry `s` fed into
    // `s = fma(t16, t16, s)` MUST classify as `SequentialCarry`, NEVER
    // `Contraction` (previously missed because `expr_refs_any_carry` stopped at depth 8).
    let src = r#"
fn deep_carry_chain[K](w: &tensor[K] f32, init: f32) -> f32:
    let mut s = init
    for k in 0..K:
        let t1 = s + f32(1.0)
        let t2 = t1 + f32(1.0)
        let t3 = t2 + f32(1.0)
        let t4 = t3 + f32(1.0)
        let t5 = t4 + f32(1.0)
        let t6 = t5 + f32(1.0)
        let t7 = t6 + f32(1.0)
        let t8 = t7 + f32(1.0)
        let t9 = t8 + f32(1.0)
        let t10 = t9 + f32(1.0)
        let t11 = t10 + f32(1.0)
        let t12 = t11 + f32(1.0)
        let t13 = t12 + f32(1.0)
        let t14 = t13 + f32(1.0)
        let t15 = t14 + f32(1.0)
        let t16 = t15 + f32(1.0)
        s = fma(t16, t16, s)
    return s
"#;
    let module = check_single_source("deep_carry_chain.seismic", src);
    let entry = build_entry(&module, "deep_carry_chain", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);

    assert!(
        !prog
            .work_domains
            .iter()
            .any(|d| d.kind == WorkDomainKind::Contraction),
        "16-deep carry chain in fma multiplicand must NOT classify as Contraction, got {:?}",
        prog.work_domains
    );
    assert!(
        prog.work_domains
            .iter()
            .any(|d| d.kind == WorkDomainKind::SequentialCarry),
        "16-deep carry chain in fma multiplicand must classify as SequentialCarry, got {:?}",
        prog.work_domains
    );
}

#[test]
fn awaited_bitor_slot_failed_mask_is_one_shot_and_matches_oracle() {
    // Astra mhvydc #1 counterexample: even with `1 << 63` (`SLOT_FAILED_BIT`),
    // `load_acquire_u64` in `.seismic` source is ALWAYS a one-shot acquire,
    // never heuristically rewritten into a spin-wait `Stmt::While`.
    let src = r#"
fn f(x: &await tensor[2] i32, q: u64) -> bool:
    let v = load_acquire_u64(x[0])
    return (v == q) or (v == (q | (u64(1) << u64(63))))
"#;
    let module = check_single_source("awaited_bitor_slot_failed.seismic", src);
    let entry = build_entry(&module, "f", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);

    assert_eq!(
        prog.tensors[0].view.access,
        seismic_loop_ir::StorageAccess::Awaited,
        "parameter x must lift as Awaited storage"
    );
    let mut while_count = 0usize;
    count_whiles_recursive(&prog.body, &mut while_count);
    assert_eq!(
        while_count, 0,
        "one-shot load_acquire_u64 must NEVER emit Stmt::While"
    );

    let mut polls = 0usize;
    let mut hook = |_tid: TensorId, _idxs: &[i64], _tensors: &mut [InterpTensor]| {
        polls += 1;
    };
    let args = [
        InterpArg::Tensor(InterpTensor::from_i32(vec![2], &[6, 0])),
        InterpArg::Scalar(ReferenceScalar::U64(4)),
    ];
    let outcome = eval_program_with_hook(&prog, &args, Some(&mut hook));
    assert_eq!(polls, 1, "must execute exactly 1 acquire");
    assert_eq!(
        outcome.result,
        InterpValue::Scalar(ReferenceScalar::Bool(false))
    );

    assert_interp_matches_oracle(
        &entry,
        vec![
            (
                Some(TensorData::dense(
                    DType::I32,
                    vec![2],
                    vec![6.0, 0.0],
                )),
                None,
            ),
            (None, Some(ReferenceScalar::U64(4))),
        ],
        &args,
        AdmitContract::Standard,
    );
}

#[test]
fn divrem_and_if_carry_taint_in_fma_are_sequential_carry() {
    // Astra mgmqq5 counterexamples:
    // 1. `t = 1.0 / s; s = fma(t, x, s)` — `t` is defined by `Stmt::DivRem`,
    //    NOT `Stmt::Let`, so carry taint MUST propagate through `Stmt::DivRem`.
    // 2. `let t = if s > 0.0: ...` — `t` is defined by `Stmt::If` whose
    //    condition depends on `s`, so carry taint MUST propagate through `Stmt::If`.
    let div_carry_src = r#"
fn div_carry(x: f32, init: f32) -> f32:
    let mut s = init
    for i in 0..4:
        let t = f32(1.0) / s
        s = fma(t, x, s)
    return s
"#;
    let if_carry_src = r#"
fn if_carry(x: f32, init: f32) -> f32:
    let mut s = init
    for i in 0..4:
        let mut t = f32(-1.0)
        if s > f32(0.0):
            t = f32(1.0)
        s = fma(t, x, s)
    return s
"#;

    for (name, src) in [("div_carry", div_carry_src), ("if_carry", if_carry_src)] {
        let module = check_single_source(&format!("{name}.seismic"), src);
        let entry = build_entry(&module, name, ElementBindings::new());
        let prog = lift_entry(&entry, AdmitContract::Standard);

        assert!(
            !prog
                .work_domains
                .iter()
                .any(|d| d.kind == WorkDomainKind::Contraction),
            "{name} must NOT classify as Contraction, got {:?}",
            prog.work_domains
        );
        assert!(
            prog.work_domains
                .iter()
                .any(|d| d.kind == WorkDomainKind::SequentialCarry),
            "{name} must classify as SequentialCarry, got {:?}",
            prog.work_domains
        );
    }
}

fn count_whiles_recursive(block: &Block, count: &mut usize) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::While {
                cond_block, body, ..
            } => {
                *count += 1;
                count_whiles_recursive(cond_block, count);
                count_whiles_recursive(body, count);
            }
            Stmt::For { body, .. } => count_whiles_recursive(body, count),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                count_whiles_recursive(then_block, count);
                count_whiles_recursive(else_block, count);
            }
            _ => {}
        }
    }
}

// ============================================================================
// Lazy Elementwise Expression Deforestation Regressions & Soundness Tests
// ============================================================================

#[test]
fn lazy_elementwise_deforestation_eliminates_loop_scratch_and_preserves_contractions() {
    let corpus = full_production_corpus();

    let lift_corpus_entry = |name: &str| -> LoopProgram {
        let info = corpus
            .entries()
            .into_iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("missing corpus entry `{name}`"));
        let bindings = synthesize_valid_bindings(info);
        let entry = build_entry(corpus, name, bindings);
        lift_entry(&entry, AdmitContract::Standard)
    };

    // 1. `readout_project_rows` (draft.seismic):
    //    `reduce(f32(rows[row]) * f32(weight[token]), 0, sum)` inside nested
    //    `(row, col)` parallel loops must allocate ZERO 1D `[D]` scratch tensors!
    //    Only the explicit `let mut rows = tensor[O, D] A` staging tensor (2D)
    //    remains as `TensorRole::Scratch`.
    let readout = lift_corpus_entry("readout_project_rows");
    let readout_scratches: Vec<&TensorDecl> = readout
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .collect();
    let readout_1d_scratches: Vec<&TensorDecl> = readout_scratches
        .iter()
        .copied()
        .filter(|t| t.view.extents.len() == 1)
        .collect();
    let vision_norm = lift_corpus_entry("vision_norm");
    let vision_scratches = vision_norm
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .count();
    let embedding_rows = lift_corpus_entry("embedding_rows");
    let embedding_scratches = embedding_rows
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .count();
    let attention_decode = lift_corpus_entry("attention_decode");
    let attention_scratches = attention_decode
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .count();
    eprintln!(
        "[deforest] readout_project_rows: total_scratch={} (1d={}), vision_norm={vision_scratches}, embedding_rows={embedding_scratches}, attention_decode={attention_scratches}",
        readout_scratches.len(),
        readout_1d_scratches.len(),
    );
    assert_eq!(
        readout_1d_scratches.len(),
        0,
        "readout_project_rows must allocate ZERO 1D [D] scratch tensors inside (row, col) loop, got {readout_1d_scratches:?}"
    );
    assert_eq!(
        readout_scratches.len(),
        1,
        "readout_project_rows should only have the 1 explicit 2D `rows` staging scratch tensor, got {readout_scratches:?}"
    );
    assert_eq!(
        embedding_scratches, 0,
        "embedding_rows should allocate ZERO scratch tensors (outputs are TensorRole::Output)"
    );
    assert!(
        vision_scratches <= 10,
        "vision_norm should drastically reduce scratch tensors, got {vision_scratches}"
    );

    // 3. `Contract` lifting on `linear` / `dense_expand` / `dense_output` must remain intact.
    for name in ["linear", "dense_expand", "dense_output"] {
        if corpus.entries().iter().any(|e| e.name == name) {
            let prog = lift_corpus_entry(name);
            assert!(
                prog.work_domains
                    .iter()
                    .any(|d| d.kind == WorkDomainKind::Contraction),
                "{name} must preserve WorkDomainKind::Contraction"
            );
        }
    }
}

#[test]
fn lazy_elementwise_deforestation_mutation_and_aliasing_soundness_matches_oracle() {
    // Case 1: Underlying tensor mutated between lazy def and reduce use.
    let mut_before_use_src = r#"
fn mut_before_use[N](x: &mut tensor[N] f32, y: &tensor[N] f32) -> f32:
    let v = x + y
    x[0] = f32(99.0)
    return reduce(v, 0, sum)
"#;
    // Case 2: Cross-index self-aliasing slice store `x[0..N-1] = x[1..N] + 1.0`.
    let cross_alias_src = r#"
fn cross_alias[N](x: &mut tensor[N] f32) -> f32 where N >= 3:
    x[0 : N - 1] = x[1 : N] + f32(1.0)
    return x[0] * f32(100.0) + x[1] * f32(10.0) + x[2]
"#;
    // Case 3: Same-index in-place elementwise self-update `x = x * 2.0 + 1.0` (must allocate ZERO scratch!).
    let same_idx_src = r#"
fn same_idx[N](x: &mut tensor[N] f32) -> f32:
    x = x * f32(2.0) + f32(1.0)
    return reduce(x, 0, sum)
"#;
    // Case 4: `v = x + 1.0` stored into `x`, then `v` used AGAIN after `x` was overwritten.
    let reuse_after_store_src = r#"
fn reuse_after_store[N](x: &mut tensor[N] f32) -> f32:
    let v = x + f32(1.0)
    x = v
    x[0] = f32(100.0)
    return reduce(v + f32(2.0), 0, sum)
"#;
    // Case 5: Diamond DAG `c = x - mean; reduce(c * c, 0, sum)` (ZERO scratch!).
    let diamond_src = r#"
fn diamond[N](x: &tensor[N] f32) -> f32:
    let mean = reduce(x, 0, sum) / f32(N)
    let c = x - mean
    return reduce(c * c, 0, sum)
"#;

    let x_vals = [1.0f32, 2.0, 3.0, 4.0];
    let y_vals = [10.0f32, 20.0, 30.0, 40.0];
    let x_f64: Vec<f64> = x_vals.iter().map(|&v| v as f64).collect();
    let y_f64: Vec<f64> = y_vals.iter().map(|&v| v as f64).collect();

    // Case 1
    {
        let module = check_single_source("mut_before_use.seismic", mut_before_use_src);
        let entry = build_entry(&module, "mut_before_use", ElementBindings::new());
        assert_interp_matches_oracle(
            &entry,
            vec![
                (Some(TensorData::dense(DType::F32, vec![4], x_f64.clone())), None),
                (Some(TensorData::dense(DType::F32, vec![4], y_f64.clone())), None),
            ],
            &[
                InterpArg::Tensor(InterpTensor::from_f32(vec![4], &x_vals)),
                InterpArg::Tensor(InterpTensor::from_f32(vec![4], &y_vals)),
            ],
            AdmitContract::Standard,
        );
    }
    // Case 2
    {
        let module = check_single_source("cross_alias.seismic", cross_alias_src);
        let entry = build_entry(&module, "cross_alias", ElementBindings::new());
        assert_interp_matches_oracle(
            &entry,
            vec![(Some(TensorData::dense(DType::F32, vec![4], x_f64.clone())), None)],
            &[InterpArg::Tensor(InterpTensor::from_f32(vec![4], &x_vals))],
            AdmitContract::Standard,
        );
    }
    // Case 3 (also verify ZERO scratch!)
    {
        let module = check_single_source("same_idx.seismic", same_idx_src);
        let entry = build_entry(&module, "same_idx", ElementBindings::new());
        let prog = lift_entry(&entry, AdmitContract::Standard);
        let scratches = prog.tensors.iter().filter(|t| t.role == TensorRole::Scratch).count();
        assert_eq!(scratches, 0, "same-index in-place update must allocate ZERO scratch");
        assert_interp_matches_oracle(
            &entry,
            vec![(Some(TensorData::dense(DType::F32, vec![4], x_f64.clone())), None)],
            &[InterpArg::Tensor(InterpTensor::from_f32(vec![4], &x_vals))],
            AdmitContract::Standard,
        );
    }
    // Case 4
    {
        let module = check_single_source("reuse_after_store.seismic", reuse_after_store_src);
        let entry = build_entry(&module, "reuse_after_store", ElementBindings::new());
        assert_interp_matches_oracle(
            &entry,
            vec![(Some(TensorData::dense(DType::F32, vec![4], x_f64.clone())), None)],
            &[InterpArg::Tensor(InterpTensor::from_f32(vec![4], &x_vals))],
            AdmitContract::Standard,
        );
    }
    // Case 5 (also verify ZERO scratch!)
    {
        let module = check_single_source("diamond.seismic", diamond_src);
        let entry = build_entry(&module, "diamond", ElementBindings::new());
        let prog = lift_entry(&entry, AdmitContract::Standard);
        let scratches = prog.tensors.iter().filter(|t| t.role == TensorRole::Scratch).count();
        assert_eq!(scratches, 0, "diamond elementwise DAG into reduce must allocate ZERO scratch");
        assert_interp_matches_oracle(
            &entry,
            vec![(Some(TensorData::dense(DType::F32, vec![4], x_f64.clone())), None)],
            &[InterpArg::Tensor(InterpTensor::from_f32(vec![4], &x_vals))],
            AdmitContract::Standard,
        );
    }
}

#[test]
fn as35_inlined_lazy_calls_do_not_alias_in_cse() {
    let src = r#"
fn double[N](x: &tensor[N] f32) -> tensor[N] f32:
    return x + x

fn sum_double[N](a: &tensor[N] f32, b: &tensor[N] f32) -> f32:
    let out = double(a) + double(b)
    return reduce(out, 0, sum)
"#;
    let module = check_single_source("as35_inlined_lazy_calls.seismic", src);
    let entry = build_entry(&module, "sum_double", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);
    let scratches = prog.tensors.iter().filter(|t| t.role == TensorRole::Scratch).count();
    assert_eq!(scratches, 0, "inlined lazy calls into reduce must allocate ZERO scratch");

    let a_vals = [1.0f32];
    let b_vals = [3.0f32];
    let loop_args = [
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &a_vals)),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &b_vals)),
    ];
    assert_interp_matches_oracle(
        &entry,
        vec![
            (Some(TensorData::dense(DType::F32, vec![1], vec![1.0])), None),
            (Some(TensorData::dense(DType::F32, vec![1], vec![3.0])), None),
        ],
        &loop_args,
        AdmitContract::Standard,
    );
    // f(1) + f(3) = 2 + 6 = 8 (NOT 4 from cross-call SemanticValueId CSE aliasing).
    let loop_out = eval_program(&prog, &loop_args);
    match loop_out.result {
        seismic_loop_ir::interp::InterpValue::Scalar(ReferenceScalar::F32(bits)) => {
            let v = f32::from_bits(bits);
            assert_eq!(v, 8.0, "expected f(1) + f(3) = 8.0, got {v}");
        }
        other => panic!("expected F32 scalar return, got {other:?}"),
    }
}

#[test]
fn as37_deep_diamond_lazy_chain_lifts_in_linear_time() {
    let mut body = String::from("fn diamond25[N](x: &tensor[N] f32) -> f32:\n");
    body.push_str("    let x0 = x + x\n");
    for i in 1..25 {
        body.push_str(&format!("    let x{i} = x{} + x{}\n", i - 1, i - 1));
    }
    body.push_str("    return reduce(x24, 0, sum)\n");

    let module = check_single_source("as37_diamond25.seismic", &body);
    let entry = build_entry(&module, "diamond25", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Standard);
    let scratches = prog.tensors.iter().filter(|t| t.role == TensorRole::Scratch).count();
    assert_eq!(scratches, 0, "25-step diamond chain must allocate ZERO scratch");

    // Verify statement count is O(25), not O(2^25).
    fn count_stmts(block: &Block) -> usize {
        let mut n = block.stmts.len();
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::For { body, .. } => n += count_stmts(body),
                Stmt::While { cond_block, body, .. } => {
                    n += count_stmts(cond_block) + count_stmts(body);
                }
                Stmt::If { then_block, else_block, .. } => {
                    n += count_stmts(then_block) + count_stmts(else_block);
                }
                _ => {}
            }
        }
        n
    }
    let total_stmts = count_stmts(&prog.body);
    assert!(
        total_stmts < 100,
        "25-step diamond chain must lift to O(25) stmts, got {total_stmts}"
    );

    let loop_args = [InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[1.0f32]))];
    assert_interp_matches_oracle(
        &entry,
        vec![(Some(TensorData::dense(DType::F32, vec![1], vec![1.0])), None)],
        &loop_args,
        AdmitContract::Standard,
    );
    let loop_out = eval_program(&prog, &loop_args);
    match loop_out.result {
        seismic_loop_ir::interp::InterpValue::Scalar(ReferenceScalar::F32(bits)) => {
            let v = f32::from_bits(bits);
            assert_eq!(v, 33_554_432.0, "expected 2^25 = 33554432.0, got {v}");
        }
        other => panic!("expected F32 scalar return, got {other:?}"),
    }
}

#[test]
fn online_softmax_streaming_and_unit_sroa_eliminate_o_t_and_scalar_scratches_with_parity() {
    use seismic_loop_ir::lift::try_lift_entry_with_statics;
    use std::collections::BTreeMap;

    let corpus = full_production_corpus();

    // 1. `attention_update` (std library): Standard contract streams 0..K with ZERO
    //    `TensorRole::Scratch` tensors, while Exact preserves original order; both match
    //    numerically within f32 online-softmax tolerance (~1e-5).
    let attn_entry = build_entry(
        corpus,
        "attention_update",
        ElementBindings::new().bind("A", dense(DType::F16)),
    );
    let attn_std = lift_entry(&attn_entry, AdmitContract::Standard);
    let attn_exact = lift_entry(&attn_entry, AdmitContract::Exact);
    let std_scratches: Vec<&TensorDecl> = attn_std
        .tensors
        .iter()
        .filter(|t| t.role == TensorRole::Scratch)
        .collect();
    assert_eq!(
        std_scratches.len(),
        0,
        "streamed attention_update under Standard must allocate ZERO scratch tensors, got {std_scratches:?}"
    );

    // Numerical parity of `attention_update` (M=4, K=11, W=8) between Standard and Exact.
    let (m_dim, k_dim, w_dim) = (4usize, 11usize, 8usize);
    let mk_f16 = |n: usize, seed: u32| -> InterpTensor {
        let data: Vec<ReferenceScalar> = (0..n)
            .map(|i| {
                let raw = ((i as u32).wrapping_mul(2654435761) ^ seed) as u16;
                let sign = (raw & 1) << 15;
                let mant = raw & 0x03FF;
                // Normalized F16 in ±[0.25, 1.0) (exponent 13 or 14)
                let exp = (13 + ((raw >> 1) & 1)) << 10;
                ReferenceScalar::F16(sign | exp | mant)
            })
            .collect();
        InterpTensor {
            shape: vec![n / w_dim, w_dim],
            dtype: DType::F16,
            repr: dense(DType::F16),
            data,
            encoded_bytes: None,
        }
    };
    let qt = mk_f16(m_dim * w_dim, 11);
    let kt = mk_f16(k_dim * w_dim, 29);
    let vt = mk_f16(k_dim * w_dim, 47);
    let m_init = vec![f32::NEG_INFINITY; m_dim];
    let l_init = vec![0.0f32; m_dim];
    let acc_init = vec![0.0f32; m_dim * w_dim];
    let scale = 1.0f32 / (w_dim as f32).sqrt();
    let mk_args = || {
        vec![
            InterpArg::Tensor(qt.clone()),
            InterpArg::Tensor(kt.clone()),
            InterpArg::Tensor(vt.clone()),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m_dim], &m_init)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m_dim], &l_init)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![m_dim, w_dim], &acc_init)),
            InterpArg::Scalar(ReferenceScalar::F32(scale.to_bits())),
        ]
    };
    let out_std = eval_program(&attn_std, &mk_args());
    let out_exact = eval_program(&attn_exact, &mk_args());
    for (label, tid_idx) in [("m", 3usize), ("l", 4usize), ("acc", 5usize)] {
        let a = &out_std.tensors[tid_idx].data;
        let b = &out_exact.tensors[tid_idx].data;
        assert_eq!(a.len(), b.len(), "{label} length mismatch");
        for (i, (sa, sb)) in a.iter().zip(b.iter()).enumerate() {
            let (ReferenceScalar::F32(ba), ReferenceScalar::F32(bb)) = (*sa, *sb) else {
                panic!("expected F32");
            };
            let (fa, fb) = (f32::from_bits(ba), f32::from_bits(bb));
            let diff = (fa - fb).abs();
            assert!(
                diff <= 1e-5 * (1.0 + fb.abs()),
                "attention_update {label}[{i}] mismatch: std={fa} exact={fb} diff={diff}"
            );
        }
    }

    // 2. `readout_selected_rows` with Qwen3.5-4B statics (`V=248320, D=2560, PT=1, NM=2560`):
    //    must allocate ZERO 1-element `[1, 1]` scratch tensors inside the `(O, Sv)` loop!
    let readout_entry = build_entry(
        corpus,
        "readout_selected_rows",
        ElementBindings::new()
            .bind("A", dense(DType::BF16))
            .bind("NW", dense(DType::F32))
            .bind("OW", dense(DType::BF16)),
    );
    let readout_statics = BTreeMap::from([
        ("V".to_string(), 248_320u64),
        ("D".to_string(), 2_560u64),
        ("PT".to_string(), 1u64),
        ("NM".to_string(), 2_560u64),
    ]);
    let readout_prog = try_lift_entry_with_statics(
        &readout_entry,
        AdmitContract::Standard,
        &readout_statics,
    )
    .expect("lift readout_selected_rows");
    let unit_scratches: Vec<&TensorDecl> = readout_prog
        .tensors
        .iter()
        .filter(|t| {
            t.role == TensorRole::Scratch
                && t.view.extents.iter().all(|e| matches!(e, SymExpr::Const(1)))
        })
        .collect();
    assert_eq!(
        unit_scratches.len(),
        0,
        "readout_selected_rows must allocate ZERO 1-element scratch tensors, got {unit_scratches:?}"
    );

    // 3. `attention_prefill` & `attention_decode` with Qwen3.5-4B statics:
    //    must allocate ZERO dynamic-span (`hi - lo` / `fresh_hi - fresh_lo`) score scratch tensors!
    for entry_name in ["attention_decode", "attention_prefill"] {
        let info = corpus
            .entries()
            .iter()
            .find(|e| e.name == entry_name)
            .unwrap_or_else(|| panic!("missing {entry_name}"));
        let entry = build_entry(corpus, entry_name, synthesize_valid_bindings(info));
        let mut statics = BTreeMap::from([
            ("KV".to_string(), 4u64),
            ("G".to_string(), 4u64),
            ("P".to_string(), 32u64),
            ("S".to_string(), 192u64),
            ("I".to_string(), 256u64),
            ("U".to_string(), 0u64),
            ("F".to_string(), 1u64),
            ("NQ".to_string(), 1u64),
            ("N".to_string(), 1u64),
            ("NV".to_string(), 0u64),
            ("R".to_string(), 1u64),
            ("SK".to_string(), 0u64),
            ("RA".to_string(), 0u64),
            ("RT".to_string(), 0u64),
            ("RO".to_string(), 0u64),
            ("VK".to_string(), 0u64),
            ("KR".to_string(), 0u64),
            ("AB".to_string(), 0u64),
            ("KS".to_string(), 0u64),
            ("TS".to_string(), 0u64),
        ]);
        if entry_name == "attention_prefill" {
            statics.insert("B".to_string(), 0u64);
            statics.insert("BR".to_string(), 1u64);
        }
        let prog = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
            .unwrap_or_else(|e| panic!("lift {entry_name}: {e}"));
        let dynamic_score_scratches: Vec<&TensorDecl> = prog
            .tensors
            .iter()
            .filter(|t| {
                t.role == TensorRole::Scratch
                    && t.view.extents.len() == 2
                    && matches!(t.view.extents[0], SymExpr::Const(4))
                    && !matches!(t.view.extents[1], SymExpr::Const(_))
            })
            .collect();
        assert_eq!(
            dynamic_score_scratches.len(),
            0,
            "{entry_name} must allocate ZERO dynamic [G, hi-lo] score scratch tensors, got {dynamic_score_scratches:?}"
        );
    }
}

#[test]
fn as37_lazy_transpose_chain_memoizes_in_linear_time() {
    // 20-step `t = t + transpose(t)` diamond over a square tensor.
    // Without coordinate-keyed memoization across `LazyTensorKind::View`,
    // lifting blows up as O(2^20) (> 1M statements). With `(LazyExprId, coords)`
    // memoization, each step evaluates at most 2 coordinate tuples `([i, j], [j, i])`.
    let mut src = String::from(
        "fn transpose_chain_20[N](x: &tensor[N, N] f32) -> tensor[N, N] f32 where N >= 1:\n",
    );
    src.push_str("    let t0 = x + x.T\n");
    for step in 1..20 {
        src.push_str(&format!(
            "    let t{step} = t{prev} + t{prev}.T\n",
            prev = step - 1
        ));
    }
    src.push_str("    return t19\n");

    let module = check_single_source("transpose_chain_20.seismic", &src);
    let entry = build_entry(&module, "transpose_chain_20", ElementBindings::new());
    let prog = lift_entry(&entry, AdmitContract::Exact);

    fn count_stmts(block: &Block) -> usize {
        block
            .stmts
            .iter()
            .map(|(_, s)| {
                1 + match s {
                    Stmt::For { body, .. } | Stmt::While { body, .. } => count_stmts(body),
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => count_stmts(then_block) + count_stmts(else_block),
                    _ => 0,
                }
            })
            .sum()
    }

    let total_stmts = count_stmts(&prog.body);
    assert!(
        total_stmts < 128,
        "20-step transpose diamond must lift in linear O(N) statements, got {total_stmts}"
    );

    let x_vals = [1.0f32, 2.0, 3.0, 4.0];
    assert_interp_matches_oracle(
        &entry,
        vec![(
            Some(TensorData::dense(
                DType::F32,
                vec![2, 2],
                x_vals.iter().map(|&v| v as f64).collect(),
            )),
            None,
        )],
        &[InterpArg::Tensor(InterpTensor::from_f32(
            vec![2, 2],
            &x_vals,
        ))],
        AdmitContract::Exact,
    );
}

#[test]
fn as45_and_as48_online_softmax_streaming_soundness_and_work_domain_pruning() {
    use seismic_loop_ir::WorkDomainId;
    use std::collections::HashSet;

    let corpus = full_production_corpus();
    let attn_entry = build_entry(
        corpus,
        "attention_update",
        ElementBindings::new().bind("A", dense(DType::F16)),
    );
    let attn_std = lift_entry(&attn_entry, AdmitContract::Standard);
    let attn_exact = lift_entry(&attn_entry, AdmitContract::Exact);

    // AS-48: Every WorkDomainRecord in `attn_std.work_domains` must be referenced
    // by a live AST node in `attn_std.body` (no stale replaced work domains).
    fn collect_live_domains(block: &Block, out: &mut HashSet<WorkDomainId>) {
        out.insert(block.domain);
        for (_, s) in &block.stmts {
            match s {
                Stmt::For { domain, body, .. } => {
                    out.insert(*domain);
                    collect_live_domains(body, out);
                }
                Stmt::While {
                    domain,
                    cond_block,
                    body,
                    ..
                } => {
                    out.insert(*domain);
                    collect_live_domains(cond_block, out);
                    collect_live_domains(body, out);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_live_domains(then_block, out);
                    collect_live_domains(else_block, out);
                }
                _ => {}
            }
        }
    }
    let mut live_domains = HashSet::new();
    collect_live_domains(&attn_std.body, &mut live_domains);
    let stale: Vec<WorkDomainId> = attn_std
        .work_domains
        .iter()
        .map(|d| d.id)
        .filter(|id| !live_domains.contains(id))
        .collect();
    assert!(
        stale.is_empty(),
        "AS-48: opt.rs left stale unreferenced WorkDomainRecords: {stale:?}"
    );

    let mk_f16_t = |shape: Vec<usize>, bits: &[u16]| InterpTensor {
        shape,
        dtype: DType::F16,
        repr: dense(DType::F16),
        data: bits.iter().map(|&b| ReferenceScalar::F16(b)).collect(),
        encoded_bytes: None,
    };
    const F16_ZERO: u16 = 0x0000;
    const F16_ONE: u16 = 0x3C00;
    const F16_NEG_ONE: u16 = 0xBC00;
    const F16_NEG_TWO: u16 = 0xC000;
    const F16_NEG_INF: u16 = 0xFC00;

    // 1. AS-45 Witness: `scores = [-inf, 0]`, `V = [1, 1]`, `m = -inf, l = 0, acc = 0`, `scale = 1.0`
    //    Must yield `m = 0.0, l = 1.0, acc = 1.0` with ZERO NaNs!
    let neg_inf_args = vec![
        InterpArg::Tensor(mk_f16_t(vec![1, 1], &[F16_ONE])),
        InterpArg::Tensor(mk_f16_t(vec![2, 1], &[F16_NEG_INF, F16_ZERO])),
        InterpArg::Tensor(mk_f16_t(vec![2, 1], &[F16_ONE, F16_ONE])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[f32::NEG_INFINITY])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1, 1], &[0.0])),
        InterpArg::Scalar(ReferenceScalar::F32(1.0f32.to_bits())),
    ];
    let out_neg_inf = eval_program(&attn_std, &neg_inf_args);
    let get_f32 = |t: &InterpTensor, idx: usize| match t.data[idx] {
        ReferenceScalar::F32(b) => f32::from_bits(b),
        other => panic!("expected F32, got {other:?}"),
    };
    let m0 = get_f32(&out_neg_inf.tensors[3], 0);
    let l0 = get_f32(&out_neg_inf.tensors[4], 0);
    let acc0 = get_f32(&out_neg_inf.tensors[5], 0);
    assert!(!m0.is_nan() && !l0.is_nan() && !acc0.is_nan(), "NaN in online softmax: m={m0} l={l0} acc={acc0}");
    assert_eq!(m0, 0.0, "expected m=0.0, got {m0}");
    assert_eq!(l0, 1.0, "expected l=1.0, got {l0}");
    assert_eq!(acc0, 1.0, "expected acc=1.0, got {acc0}");

    // 1b. AS-52 Witness: ALL scores `-inf` (`scores = [-inf, -inf]`, `m_old = -inf`, `K = 2 > 0`)
    //     Source `attention_update` computes `exp(-inf - (-inf)) = NaN` -> `m = -inf, l = NaN, acc = NaN`.
    let all_neg_inf_args = vec![
        InterpArg::Tensor(mk_f16_t(vec![1, 1], &[F16_ONE])),
        InterpArg::Tensor(mk_f16_t(vec![2, 1], &[F16_NEG_INF, F16_NEG_INF])),
        InterpArg::Tensor(mk_f16_t(vec![2, 1], &[F16_ONE, F16_ONE])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[f32::NEG_INFINITY])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1, 1], &[0.0])),
        InterpArg::Scalar(ReferenceScalar::F32(1.0f32.to_bits())),
    ];
    let out_all_neg_inf_std = eval_program(&attn_std, &all_neg_inf_args);
    let out_all_neg_inf_exact = eval_program(&attn_exact, &all_neg_inf_args);
    let m_std = get_f32(&out_all_neg_inf_std.tensors[3], 0);
    let l_std = get_f32(&out_all_neg_inf_std.tensors[4], 0);
    let acc_std = get_f32(&out_all_neg_inf_std.tensors[5], 0);
    let m_ex = get_f32(&out_all_neg_inf_exact.tensors[3], 0);
    let l_ex = get_f32(&out_all_neg_inf_exact.tensors[4], 0);
    let acc_ex = get_f32(&out_all_neg_inf_exact.tensors[5], 0);
    assert_eq!(m_std, m_ex, "AS-52: m must match exact oracle on all-`-inf`");
    assert!(m_std.is_infinite() && m_std.is_sign_negative());
    assert!(
        l_ex.is_nan() && l_std.is_nan(),
        "AS-52: l must be NaN on all-`-inf` matching exact oracle (std={l_std}, exact={l_ex})"
    );
    assert!(
        acc_ex.is_nan() && acc_std.is_nan(),
        "AS-52: acc must be NaN on all-`-inf` matching exact oracle (std={acc_std}, exact={acc_ex})"
    );

    // 2. AS-45 Witness: `scale = -1.0`, `scores = [-1.0, -2.0]`, `V = [1.0, 1.0]`
    //    Serial `rowmax = max(-1, -2) = -1`, `m2 = max(-inf, -1 * -1) = 1.0` (NOT `2.0`!).
    let neg_scale_args = vec![
        InterpArg::Tensor(mk_f16_t(vec![1, 1], &[F16_ONE])),
        InterpArg::Tensor(mk_f16_t(vec![2, 1], &[F16_NEG_ONE, F16_NEG_TWO])),
        InterpArg::Tensor(mk_f16_t(vec![2, 1], &[F16_ONE, F16_ONE])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[f32::NEG_INFINITY])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1, 1], &[0.0])),
        InterpArg::Scalar(ReferenceScalar::F32((-1.0f32).to_bits())),
    ];
    let out_neg_scale_std = eval_program(&attn_std, &neg_scale_args);
    let out_neg_scale_exact = eval_program(&attn_exact, &neg_scale_args);
    let m_std = get_f32(&out_neg_scale_std.tensors[3], 0);
    let m_exact = get_f32(&out_neg_scale_exact.tensors[3], 0);
    let l_std = get_f32(&out_neg_scale_std.tensors[4], 0);
    let l_exact = get_f32(&out_neg_scale_exact.tensors[4], 0);
    let acc_std = get_f32(&out_neg_scale_std.tensors[5], 0);
    let acc_exact = get_f32(&out_neg_scale_exact.tensors[5], 0);
    assert_eq!(m_std, 1.0, "AS-45: negative scale must produce m=1.0, got {m_std}");
    assert_eq!(m_std, m_exact);
    assert!((l_std - l_exact).abs() <= 1e-5 * (1.0 + l_exact.abs()), "l mismatch: std={l_std} exact={l_exact}");
    assert!((acc_std - acc_exact).abs() <= 1e-5 * (1.0 + acc_exact.abs()), "acc mismatch: std={acc_std} exact={acc_exact}");

    // 2b. AS-57 Witness: `scale = -1.0`, `scores = [0.0, -101.0, -100.0]`, `V = [1.0, 1.0, -1.0]`
    //     Source computes `rowmax = 0`, `m2 = 0`, `p = [1, exp(101)=+inf, exp(100)=+inf]`,
    //     so `acc = 1 + (+inf)*1 + (+inf)*(-1) = NaN` (NOT `+inf` from `m_run` post-rescale!).
    const F16_NEG_101: u16 = 0xD650; // -101.0 in IEEE 754 binary16
    const F16_NEG_100: u16 = 0xD640; // -100.0 in IEEE 754 binary16
    let neg_overflow_args = vec![
        InterpArg::Tensor(mk_f16_t(vec![1, 1], &[F16_ONE])),
        InterpArg::Tensor(mk_f16_t(vec![3, 1], &[F16_ZERO, F16_NEG_101, F16_NEG_100])),
        InterpArg::Tensor(mk_f16_t(vec![3, 1], &[F16_ONE, F16_ONE, F16_NEG_ONE])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[f32::NEG_INFINITY])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1, 1], &[0.0])),
        InterpArg::Scalar(ReferenceScalar::F32((-1.0f32).to_bits())),
    ];
    let out_neg_ovf_std = eval_program(&attn_std, &neg_overflow_args);
    let out_neg_ovf_exact = eval_program(&attn_exact, &neg_overflow_args);
    let m_ovf_std = get_f32(&out_neg_ovf_std.tensors[3], 0);
    let m_ovf_ex = get_f32(&out_neg_ovf_exact.tensors[3], 0);
    let acc_ovf_std = get_f32(&out_neg_ovf_std.tensors[5], 0);
    let acc_ovf_ex = get_f32(&out_neg_ovf_exact.tensors[5], 0);
    assert_eq!(m_ovf_std, m_ovf_ex, "AS-57: m must match exact oracle");
    assert!(
        acc_ovf_ex.is_nan() && acc_ovf_std.is_nan(),
        "AS-57: negative scale overflow must yield NaN matching exact oracle (std={acc_ovf_std}, exact={acc_ovf_ex})"
    );

    // 3. AS-45 Witness: dynamic `K == 0` must preserve the `FirstElement` non-empty Check trap!
    let k0_args = vec![
        InterpArg::Tensor(mk_f16_t(vec![1, 1], &[F16_ONE])),
        InterpArg::Tensor(mk_f16_t(vec![0, 1], &[])),
        InterpArg::Tensor(mk_f16_t(vec![0, 1], &[])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[f32::NEG_INFINITY])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1, 1], &[0.0])),
        InterpArg::Scalar(ReferenceScalar::F32(1.0f32.to_bits())),
    ];
    let k0_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        eval_program(&attn_std, &k0_args)
    }));
    assert!(
        k0_res.is_err(),
        "AS-45: dynamic K == 0 must preserve FirstElement non-empty Check trap"
    );

    // 4. AS-45 Witness: score reads `m` (`score[i, j] = m[i] + f32(j) + 1.0`) —
    //    must be rejected from streaming and match Exact serial semantics!
    let alias_src = r#"
fn score_reads_m[M, K, W](vt: &tensor[K, W] f32, m: &mut tensor[M] f32, l: &mut tensor[M] f32, acc: &mut tensor[M, W] f32):
    let mut s = tensor[M, K] f32
    for i in 0..M:
        for j in 0..K:
            s[i, j] = m[i] + f32(j) + 1.0
    let rowmax = reduce(s, 1, max)
    let mut m2 = tensor[M] f32
    for i in 0..M:
        m2[i] = max(m[i], rowmax[i])
    for i in 0..M:
        for j in 0..K:
            s[i, j] = exp(s[i, j] - m2[i])
    let mut a = tensor[M] f32
    for i in 0..M:
        a[i] = exp(m[i] - m2[i])
    let rowsum = reduce(s, 1, sum)
    for i in 0..M:
        l[i] = fma(l[i], a[i], rowsum[i])
    for i in 0..M:
        for j in 0..W:
            acc[i, j] = acc[i, j] * a[i]
    for k in 0..K:
        for i in 0..M:
            for j in 0..W:
                acc[i, j] = fma(s[i, k], vt[k, j], acc[i, j])
    for i in 0..M:
        m[i] = m2[i]
"#;
    let alias_mod = check_single_source("score_reads_m.seismic", alias_src);
    let alias_entry = build_entry(&alias_mod, "score_reads_m", ElementBindings::new());
    let alias_std = lift_entry(&alias_entry, AdmitContract::Standard);
    let alias_exact = lift_entry(&alias_entry, AdmitContract::Exact);
    let alias_args = vec![
        InterpArg::Tensor(InterpTensor::from_f32(vec![3, 1], &[1.0, 2.0, 3.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[0.5])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[1.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![1, 1], &[0.25])),
    ];
    let out_alias_std = eval_program(&alias_std, &alias_args);
    let out_alias_exact = eval_program(&alias_exact, &alias_args);
    for tid_idx in [1usize, 2, 3] {
        let a = get_f32(&out_alias_std.tensors[tid_idx], 0);
        let b = get_f32(&out_alias_exact.tensors[tid_idx], 0);
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "AS-45: score reading `m` must not stream and must match serial exactly (tensor {tid_idx}: std={a}, exact={b})"
        );
    }
}

#[test]
fn as46_unit_sroa_and_compaction_tensor_escape_and_bounds_witnesses() {
    // 1. `select(cond, a=[3], b=[7])[0]` via tensor-valued `if` join on 1-element scratch tensors:
    //    must evaluate to 3.0 (cond=true) / 7.0 (cond=false) with no dangling TensorId and no trap.
    let join_src = r#"
fn select_unit_scratch(cond: bool) -> f32:
    let mut a = tensor[1] f32
    a[0] = 3.0
    let mut b = tensor[1] f32
    b[0] = 7.0
    let chosen = select(cond, a, b)
    return chosen[0]
"#;
    let join_mod = check_single_source("select_unit_scratch.seismic", join_src);
    let join_entry = build_entry(&join_mod, "select_unit_scratch", ElementBindings::new());
    let join_prog = lift_entry(&join_entry, AdmitContract::Standard);

    for (cond, expected) in [(true, 3.0f32), (false, 7.0f32)] {
        let out = eval_program(
            &join_prog,
            &[InterpArg::Scalar(ReferenceScalar::Bool(cond))],
        );
        match out.result {
            InterpValue::Scalar(ReferenceScalar::F32(bits)) => {
                assert_eq!(
                    f32::from_bits(bits),
                    expected,
                    "AS-46: select({cond}, [3], [7])[0] must return {expected}"
                );
            }
            other => panic!("expected F32 return, got {other:?}"),
        }
    }

    // 2. Singleton scratch indexed dynamically (`tmp[i]` with `i = 1`) must NOT be scalarized
    //    and must preserve its out-of-bounds trap!
    let oob_src = r#"
fn unit_scratch_oob(i: i32) -> f32:
    let mut tmp = tensor[1] f32
    tmp[0] = 42.0
    return tmp[i]
"#;
    let oob_mod = check_single_source("unit_scratch_oob.seismic", oob_src);
    let oob_entry = build_entry(&oob_mod, "unit_scratch_oob", ElementBindings::new());
    let oob_prog = lift_entry(&oob_entry, AdmitContract::Standard);

    // Valid index i = 0 returns 42.0
    let ok_out = eval_program(
        &oob_prog,
        &[InterpArg::Scalar(ReferenceScalar::I32(0))],
    );
    match ok_out.result {
        InterpValue::Scalar(ReferenceScalar::F32(bits)) => {
            assert_eq!(f32::from_bits(bits), 42.0);
        }
        other => panic!("expected F32 return, got {other:?}"),
    }
    // Out-of-bounds index i = 1 must trap!
    let err_out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        eval_program(&oob_prog, &[InterpArg::Scalar(ReferenceScalar::I32(1))])
    }));
    assert!(
        err_out.is_err(),
        "AS-46: tmp[i] with i = 1 on 1-element scratch must preserve out-of-bounds trap"
    );
}

#[test]
fn as53_recurrence_dependence_fission_and_producer_hoist_soundness() {
    let get_f32_vec = |t: &InterpTensor| -> Vec<f32> {
        t.data
            .iter()
            .map(|sc| match sc {
                ReferenceScalar::F32(bits) => f32::from_bits(*bits),
                other => panic!("expected F32, got {other:?}"),
            })
            .collect()
    };

    // 1. Zero-distance dependence along hoisted axis:
    //    `for t in 0..2: S[i,j] = A[i+1,j]; A[i,j] = S[i,j]` with initial A rows [1,1], [2,2], [3,3].
    //    Serial result after 2 steps: row 0 = 3, row 1 = 3, row 2 = 3.
    let dep_src = r#"
fn shift_dep(a: &mut tensor[3, 2] f32):
    let mut s = tensor[2, 2] f32
    for t in 0..2:
        for i in 0..2:
            for j in 0..2:
                s[i, j] = a[i + 1, j]
        for i in 0..2:
            for j in 0..2:
                a[i, j] = s[i, j]
"#;
    let dep_mod = check_single_source("as53_shift_dep.seismic", dep_src);
    let dep_entry = build_entry(&dep_mod, "shift_dep", ElementBindings::new());
    let dep_std = lift_entry(&dep_entry, AdmitContract::Standard);
    let dep_exact = lift_entry(&dep_entry, AdmitContract::Exact);
    let dep_init = vec![1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0];
    let out_dep_std = eval_program(
        &dep_std,
        &[InterpArg::Tensor(InterpTensor::from_f32(vec![3, 2], &dep_init))],
    );
    let out_dep_exact = eval_program(
        &dep_exact,
        &[InterpArg::Tensor(InterpTensor::from_f32(vec![3, 2], &dep_init))],
    );
    let a_std = get_f32_vec(&out_dep_std.tensors[0]);
    let a_exact = get_f32_vec(&out_dep_exact.tensors[0]);
    assert_eq!(a_exact, vec![3.0, 3.0, 3.0, 3.0, 3.0, 3.0]);
    assert_eq!(
        a_std, a_exact,
        "AS-53: distance-1 shifted access A[i]=A[i+1] must not interchange"
    );

    // 2. Fission outer-loop unread proof:
    //    `snapshot[o] = published[o]` after inner time loop reads `published`,
    //    so fission MUST be rejected and `snapshot` must observe the written values.
    let fission_src = r#"
fn fission_outer_read(inp: &tensor[2, 2] f32, published: &mut tensor[2] f32, snapshot: &mut tensor[2] f32, out: &mut tensor[2, 2, 2] f32):
    for o in 0..2:
        let mut state = tensor[2, 2] f32
        for i in 0..2:
            for j in 0..2:
                state[i, j] = 0.0
        for t in 0..2:
            published[o] = inp[o, t] + 10.0
            for i in 0..2:
                for j in 0..2:
                    state[i, j] = state[i, j] + inp[o, t]
                    out[o, i, j] = state[i, j]
        snapshot[o] = published[o]
"#;
    let fis_mod = check_single_source("as53_fission_outer_read.seismic", fission_src);
    let fis_entry = build_entry(&fis_mod, "fission_outer_read", ElementBindings::new());
    let fis_std = lift_entry(&fis_entry, AdmitContract::Standard);
    let fis_exact = lift_entry(&fis_entry, AdmitContract::Exact);
    let fis_args = vec![
        InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &[1.0, 2.0, 3.0, 4.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[0.0, 0.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2, 2], &[0.0; 8])),
    ];
    let out_fis_std = eval_program(&fis_std, &fis_args);
    let out_fis_exact = eval_program(&fis_exact, &fis_args);
    assert_eq!(
        get_f32_vec(&out_fis_std.tensors[2]),
        get_f32_vec(&out_fis_exact.tensors[2]),
        "AS-53: snapshot[o] = published[o] after inner loop must reject fission"
    );
    assert_eq!(get_f32_vec(&out_fis_std.tensors[2]), vec![12.0, 14.0]);

    // 3. Producer hoisting def-use order:
    //    `let v = inp[t]; p[0] = v` inside inner loop: `Store(P, [0], Val(v))`
    //    depends on `v` defined by `Load(inp, [t])` inside the inner loop, so it
    //    must never be hoisted above `v`'s definition.
    let hoist_src = r#"
fn hoist_def_use(inp: &tensor[2] f32, out: &mut tensor[2, 2] f32):
    for o in 0..2:
        for t in 0..2:
            let mut p = tensor[1] f32
            let v = inp[t] + 5.0
            p[0] = v
            out[o, t] = p[0] + f32(o)
"#;
    let hoist_mod = check_single_source("as53_hoist_def_use.seismic", hoist_src);
    let hoist_entry = build_entry(&hoist_mod, "hoist_def_use", ElementBindings::new());
    let hoist_std = lift_entry(&hoist_entry, AdmitContract::Standard);
    let hoist_exact = lift_entry(&hoist_entry, AdmitContract::Exact);
    let hoist_args = vec![
        InterpArg::Tensor(InterpTensor::from_f32(vec![2], &[1.0, 2.0])),
        InterpArg::Tensor(InterpTensor::from_f32(vec![2, 2], &[0.0; 4])),
    ];
    let out_h_std = eval_program(&hoist_std, &hoist_args);
    let out_h_exact = eval_program(&hoist_exact, &hoist_args);
    assert_eq!(
        get_f32_vec(&out_h_std.tensors[1]),
        get_f32_vec(&out_h_exact.tensors[1]),
        "AS-53: producer hoist must respect def-use order of Load -> Store"
    );
    assert_eq!(get_f32_vec(&out_h_std.tensors[1]), vec![6.0, 7.0, 7.0, 8.0]);
}

// ============================================================================
// 26. Generic Producer-Consumer Deforestation & Post-Mask Pushdown on Readout
// ============================================================================

#[test]
fn readout_progressive_deforestation_and_mask_pushdown_match_oracle() {
    use seismic_loop_ir::TensorRole;

    let corpus = full_production_corpus();

    // Helper: assert no [V, D] 2D scratch tensor survives in `prog.tensors`.
    // In readout_*_rows, the only 2D f32 scratch tensor with extent D (dim 1)
    // and extent V (dim 0) is `view[V, D]`. Checking all scratch tensors'
    // ranks/extents verifies `view[V, D]` was completely eliminated.
    let assert_no_vd_scratch = |name: &str, prog: &seismic_loop_ir::LoopProgram| {
        let scratches: Vec<_> = prog
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        // Generic exact check: no scratch tensor has both extents equal to (V, D).
        // `top` is always an Input with rank 3 [V, (D+31)/32, P+1]; `features` (or `hidden`) has last extent D.
        let v_ext = prog
            .tensors
            .iter()
            .find(|d| d.role == TensorRole::Input && d.view.extents.len() == 3 && d.view.decoded_dtype == DType::U32)
            .expect("top input tensor")
            .view
            .extents[0]
            .simplify();
        let d_ext = prog
            .tensors
            .iter()
            .find(|d| d.role == TensorRole::Input && d.view.extents.len() >= 2 && (d.view.decoded_dtype == DType::F32 || d.view.decoded_dtype == DType::F16))
            .expect("hidden/features input tensor")
            .view
            .extents
            .last()
            .unwrap()
            .simplify();
        for s in &scratches {
            assert!(
                !(s.view.extents.len() == 2
                    && s.view.extents[0].simplify() == v_ext
                    && s.view.extents[1].simplify() == d_ext),
                "{name}: scratch view[V, D] was NOT eliminated! remaining scratch: {:?}",
                s.view.extents
            );
        }
    };

    // Dimensions for small deterministic differential oracle test:
    // M = 2, O = 2, V = 8, D = 32, PT = 1, NM = 32, P = 3 (1 group of 32).
    let (m, o, v, d, pt, nm, p) = (2usize, 2usize, 8usize, 32usize, 1usize, 32usize, 3usize);
    let groups = (d + 31) / 32; // 1
    let mask_words = (v + 31) / 32; // 1

    let hidden_f32: Vec<f32> = (0..(m * pt * d))
        .map(|i| ((i as f32) * 0.13 - 1.7).sin() * 0.5)
        .collect();
    let norm_f32: Vec<f32> = (0..nm).map(|i| 0.8 + 0.01 * (i as f32)).collect();
    let top_u32: Vec<u32> = (0..(v * groups * (p + 1)))
        .map(|i| 0x1234_5678u32.wrapping_mul((i as u32) + 1).wrapping_add(0x9e37_79b9))
        .collect();
    let bit3_u32: Vec<u32> = (0..(v * groups))
        .map(|i| 0xa5a5_5a5au32.wrapping_mul((i as u32) + 3))
        .collect();
    let rest_u32: Vec<u32> = (0..(v * groups * p))
        .map(|i| 0x0f0f_f0f0u32.wrapping_mul((i as u32) + 5))
        .collect();
    let scales_f16_vals: Vec<f32> = (0..(v * groups))
        .map(|i| 0.03125 * ((i % 5 + 1) as f32))
        .collect();
    let interp_f16 = |shape: Vec<usize>, vals: &[f32]| -> InterpTensor {
        let recipe = seismic_lang::reference_math::scalar_recipe(
            seismic_lang::reference_math::ScalarOp::Cast(DType::F16),
            &[DType::F32],
        );
        let data = vals
            .iter()
            .map(|&x| {
                seismic_lang::reference_math::evaluate(
                    &recipe,
                    &[ReferenceScalar::F32(x.to_bits())],
                )
                .unwrap()
            })
            .collect();
        InterpTensor::from_scalars(dense(DType::F16), shape, data)
    };
    let radius_f32: Vec<f32> = (0..(v * 2))
        .map(|i| if i % 2 == 0 { 0.4 } else { 0.15 })
        .collect();
    let out_rows_i32: Vec<i32> = vec![0, 1];
    let draws_u32: Vec<u32> = (0..(o * 6)).map(|i| (i as u32) * 17 + 1).collect();
    let temperature_f32: Vec<f32> = vec![1.0, 0.75];
    let mask_u32: Vec<u32> = vec![0xff, 0x55]; // row 1 constrained to even tokens
    let constrained_i32: Vec<i32> = vec![0, 1];
    let epsilon = 1e-5f32;
    let softcap = 30.0f32;

    let td_f32 = |shape: Vec<usize>, data: &[f32]| -> (Option<TensorData>, Option<ReferenceScalar>) {
        (
            Some(TensorData::dense(
                DType::F32,
                shape,
                data.iter().map(|&x| x as f64).collect(),
            )),
            None,
        )
    };
    let td_f16 = |shape: Vec<usize>, data: &[f32]| -> (Option<TensorData>, Option<ReferenceScalar>) {
        (
            Some(TensorData::dense(
                DType::F16,
                shape,
                data.iter().map(|&x| x as f64).collect(),
            )),
            None,
        )
    };
    let td_u32 = |shape: Vec<usize>, data: &[u32]| -> (Option<TensorData>, Option<ReferenceScalar>) {
        (
            Some(TensorData::dense(
                DType::U32,
                shape,
                data.iter().map(|&x| x as f64).collect(),
            )),
            None,
        )
    };
    let td_i32 = |shape: Vec<usize>, data: &[i32]| -> (Option<TensorData>, Option<ReferenceScalar>) {
        (
            Some(TensorData::dense(
                DType::I32,
                shape,
                data.iter().map(|&x| x as f64).collect(),
            )),
            None,
        )
    };

    // --- 1. readout_top_rows ---
    let top_bindings = ElementBindings::new()
        .bind("A", dense(DType::F16))
        .bind("NW", dense(DType::F32));
    let top_entry = build_entry(corpus, "readout_top_rows", top_bindings);
    let top_prog = lift_entry(&top_entry, AdmitContract::Standard);
    assert_no_vd_scratch("readout_top_rows", &top_prog);

    assert_interp_matches_oracle(
        &top_entry,
        vec![
            td_f32(vec![m, pt, d], &hidden_f32),
            td_f32(vec![nm], &norm_f32),
            td_u32(vec![v, groups, p + 1], &top_u32),
            td_u32(vec![v, groups], &bit3_u32),
            td_u32(vec![v, groups, p], &rest_u32),
            td_f16(vec![v, groups], &scales_f16_vals),
            td_f32(vec![v, 2], &radius_f32),
            td_i32(vec![o], &out_rows_i32),
            td_u32(vec![o, 6], &draws_u32),
            td_f32(vec![o], &temperature_f32),
            td_u32(vec![o, mask_words], &mask_u32),
            td_i32(vec![o], &constrained_i32),
            (None, Some(ReferenceScalar::F32(epsilon.to_bits()))),
            (None, Some(ReferenceScalar::F32(softcap.to_bits()))),
        ],
        &[
            InterpArg::Tensor(InterpTensor::from_f32(vec![m, pt, d], &hidden_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![nm], &norm_f32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups, p + 1], &top_u32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups], &bit3_u32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups, p], &rest_u32)),
            InterpArg::Tensor(interp_f16(vec![v, groups], &scales_f16_vals)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![v, 2], &radius_f32)),
            InterpArg::Tensor(InterpTensor::from_i32(vec![o], &out_rows_i32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![o, 6], &draws_u32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o], &temperature_f32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![o, mask_words], &mask_u32)),
            InterpArg::Tensor(InterpTensor::from_i32(vec![o], &constrained_i32)),
            InterpArg::Scalar(ReferenceScalar::F32(epsilon.to_bits())),
            InterpArg::Scalar(ReferenceScalar::F32(softcap.to_bits())),
        ],
        AdmitContract::Standard,
    );

    // --- 2. readout_refine_rows ---
    let features_f32: Vec<f32> = (0..(o * d))
        .map(|i| ((i as f32) * 0.21).cos() * 0.5)
        .collect();
    // Mix of high/low coarse logits so some tokens survive and some are masked to -inf.
    let coarse_f32: Vec<f32> = vec![
        5.0, -10.0, 4.9, -8.0, 0.0, -9.0, 4.8, -12.0,
        -5.0, 3.0, 2.9, -9.0, 3.1, -8.0, 0.0, -11.0,
    ];
    let floor_f32: Vec<f32> = vec![-100.0, -100.0];
    let length_f32: Vec<f32> = vec![1.5, 1.2];

    let refine_bindings = ElementBindings::new().bind("A", dense(DType::F16));
    let refine_entry = build_entry(corpus, "readout_refine_rows", refine_bindings.clone());
    let refine_prog = lift_entry(&refine_entry, AdmitContract::Standard);
    assert_no_vd_scratch("readout_refine_rows", &refine_prog);
    // Verify post-mask was pushed into the linear loop (so linear's Contraction loop is
    // now nested inside a `Stmt::If`, and no trailing separate post-mask loop remains).
    let has_guarded_contraction = |prog: &seismic_loop_ir::LoopProgram| -> bool {
        fn walk(stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::Stmt)], in_if: bool) -> bool {
            for (_, s) in stmts {
                match s {
                    seismic_loop_ir::Stmt::If { then_block, else_block, .. } => {
                        if walk(&then_block.stmts, true) || walk(&else_block.stmts, true) {
                            return true;
                        }
                    }
                    seismic_loop_ir::Stmt::For { parallel, carries, body, .. } => {
                        if in_if && !parallel && !carries.is_empty() {
                            return true;
                        }
                        if walk(&body.stmts, in_if) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        walk(&prog.body.stmts, false)
    };
    assert!(
        has_guarded_contraction(&refine_prog),
        "readout_refine_rows must push post-mask Stmt::If around the linear contraction loop"
    );

    assert_interp_matches_oracle(
        &refine_entry,
        vec![
            td_f16(vec![o, d], &features_f32),
            td_u32(vec![v, groups, p + 1], &top_u32),
            td_u32(vec![v, groups], &bit3_u32),
            td_u32(vec![v, groups, p], &rest_u32),
            td_f16(vec![v, groups], &scales_f16_vals),
            td_f32(vec![v, 2], &radius_f32),
            td_f32(vec![o, v], &coarse_f32),
            td_f32(vec![o], &floor_f32),
            td_f32(vec![o], &length_f32),
            td_u32(vec![o, 6], &draws_u32),
            td_f32(vec![o], &temperature_f32),
            td_u32(vec![o, mask_words], &mask_u32),
            td_i32(vec![o], &constrained_i32),
            (None, Some(ReferenceScalar::F32(softcap.to_bits()))),
        ],
        &[
            InterpArg::Tensor(interp_f16(vec![o, d], &features_f32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups, p + 1], &top_u32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups], &bit3_u32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups, p], &rest_u32)),
            InterpArg::Tensor(interp_f16(vec![v, groups], &scales_f16_vals)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![v, 2], &radius_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o, v], &coarse_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o], &floor_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o], &length_f32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![o, 6], &draws_u32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o], &temperature_f32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![o, mask_words], &mask_u32)),
            InterpArg::Tensor(InterpTensor::from_i32(vec![o], &constrained_i32)),
            InterpArg::Scalar(ReferenceScalar::F32(softcap.to_bits())),
        ],
        AdmitContract::Standard,
    );

    // --- 3. readout_exact_rows ---
    let exact_entry = build_entry(corpus, "readout_exact_rows", refine_bindings);
    let exact_prog = lift_entry(&exact_entry, AdmitContract::Standard);
    assert_no_vd_scratch("readout_exact_rows", &exact_prog);
    assert!(
        has_guarded_contraction(&exact_prog),
        "readout_exact_rows must push post-mask Stmt::If around the linear contraction loop"
    );

    assert_interp_matches_oracle(
        &exact_entry,
        vec![
            td_f16(vec![o, d], &features_f32),
            td_u32(vec![v, groups, p + 1], &top_u32),
            td_u32(vec![v, groups], &bit3_u32),
            td_u32(vec![v, groups, p], &rest_u32),
            td_f16(vec![v, groups], &scales_f16_vals),
            td_f32(vec![v, 2], &radius_f32),
            td_f32(vec![o, v], &coarse_f32),
            td_f32(vec![o], &floor_f32),
            td_f32(vec![o], &length_f32),
            td_u32(vec![o, 6], &draws_u32),
            td_f32(vec![o], &temperature_f32),
            td_u32(vec![o, mask_words], &mask_u32),
            td_i32(vec![o], &constrained_i32),
            (None, Some(ReferenceScalar::F32(softcap.to_bits()))),
        ],
        &[
            InterpArg::Tensor(interp_f16(vec![o, d], &features_f32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups, p + 1], &top_u32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups], &bit3_u32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![v, groups, p], &rest_u32)),
            InterpArg::Tensor(interp_f16(vec![v, groups], &scales_f16_vals)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![v, 2], &radius_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o, v], &coarse_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o], &floor_f32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o], &length_f32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![o, 6], &draws_u32)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![o], &temperature_f32)),
            InterpArg::Tensor(InterpTensor::from_u32(vec![o, mask_words], &mask_u32)),
            InterpArg::Tensor(InterpTensor::from_i32(vec![o], &constrained_i32)),
            InterpArg::Scalar(ReferenceScalar::F32(softcap.to_bits())),
        ],
        AdmitContract::Standard,
    );
}

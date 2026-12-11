//! Structural loop-independence (4-rule proof) and scratch owner-scope tests
//! for `seismic-loop-ir`.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::OnceLock;

use seismic_lang::checked::{
    check_source, CheckedModule, ElementTarget, EntryInfo, SourceFile, SourceSet,
};
use seismic_lang::entry::{ElementBindings, LogicalEntry};
use seismic_lang::ids::RepresentationId;
use seismic_lang::registry::{dense, representation_conversions, representations};
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;

use seismic_loop_ir::{
    lift_entry, AdmitContract, Block, ControlScopeId, LoopProgram, Stmt, TensorRole, WorkDomainId,
    WorkDomainKind,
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

fn lift_corpus_entry(name: &str, admit: AdmitContract) -> LoopProgram {
    let module = full_production_corpus();
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry `{name}` not found in corpus"));
    let bindings = synthesize_valid_bindings(info);
    let entry: LogicalEntry = module
        .entry(info.id, &bindings)
        .unwrap_or_else(|e| panic!("failed to instantiate `{name}`: {e:?}"));
    lift_entry(&entry, admit)
}

fn lift_inline_source(src: &str, entry_name: &str, admit: AdmitContract) -> LoopProgram {
    let mut set = SourceSet::default();
    set.push(SourceFile {
        path: "inline_test.seismic".to_string(),
        text: src.to_string(),
    });
    let module = check_source(set).unwrap_or_else(|d| panic!("check_source failed:\n{d}"));
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == entry_name)
        .unwrap_or_else(|| panic!("entry `{entry_name}` not found"));
    let bindings = synthesize_valid_bindings(info);
    let entry = module
        .entry(info.id, &bindings)
        .unwrap_or_else(|e| panic!("failed to instantiate `{entry_name}`: {e:?}"));
    lift_entry(&entry, admit)
}

fn domain_kind_map(prog: &LoopProgram) -> HashMap<WorkDomainId, WorkDomainKind> {
    prog.work_domains.iter().map(|d| (d.id, d.kind)).collect()
}

fn top_level_for_loops(block: &Block) -> Vec<(WorkDomainId, bool, &Block)> {
    let mut out = Vec::new();
    for (_, stmt) in &block.stmts {
        if let Stmt::For {
            domain,
            parallel,
            body,
            ..
        } = stmt
        {
            out.push((*domain, *parallel, body));
        }
    }
    out
}

fn collect_all_for_loops<'a>(
    block: &'a Block,
    depth: usize,
    out: &mut Vec<(usize, WorkDomainId, bool, bool, &'a Block)>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For {
                domain,
                parallel,
                carries,
                body,
                ..
            } => {
                out.push((depth, *domain, *parallel, !carries.is_empty(), body));
                collect_all_for_loops(body, depth + 1, out);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_all_for_loops(then_block, depth, out);
                collect_all_for_loops(else_block, depth, out);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                collect_all_for_loops(cond_block, depth, out);
                collect_all_for_loops(body, depth, out);
            }
            _ => {}
        }
    }
}

fn block_contains_scope(block: &Block, target: ControlScopeId) -> bool {
    if block.scope == target {
        return true;
    }
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::For { body, .. } => {
                if block_contains_scope(body, target) {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_contains_scope(then_block, target)
                    || block_contains_scope(else_block, target)
                {
                    return true;
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if block_contains_scope(cond_block, target) || block_contains_scope(body, target) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Verify that `attention_decode` and `attention_prefill` (which inline
/// `attention_rows`) prove their outer `(row, kv_head)` attention loops
/// `WorkDomainKind::Parallel`, keep their inner `span`/`layer`/`pick`
/// accumulation loops sequential, and report exact `scratch_owner_scopes`.
#[test]
fn production_attention_decode_and_prefill_prove_outer_parallel_and_keep_span_sequential() {
    for entry_name in [
        "attention_decode",
        "attention_prefill",
        "attention_decode_k8v4",
        "attention_prefill_k8v4",
    ] {
        for admit in [AdmitContract::Standard, AdmitContract::Exact] {
            let prog = lift_corpus_entry(entry_name, admit);
            let kinds = domain_kind_map(&prog);
            let top_loops = top_level_for_loops(&prog.body);
            // `attention_prefill_k8v4` begins with an `append_rows_k8v4` scatter loop
            // before `fresh_kv`, `attention_rows`, and `history_write`.
            let base = if entry_name == "attention_prefill_k8v4" { 1 } else { 0 };
            assert!(
                top_loops.len() >= base + 3,
                "{entry_name} ({admit:?}) expected >= {} top-level for loops (fresh_kv, attention_rows, history_write), got {}",
                base + 3,
                top_loops.len()
            );

            // Top-level loop `base + 0`: `for layer in 0..F: for row in 0..M: for head in 0..KV:`
            // writes `fresh_key[layer, row, head]` and `fresh_value[layer, row, head]`.
            let (fresh_dom, fresh_par, fresh_body) = top_loops[base];
            assert!(
                fresh_par && kinds[&fresh_dom] == WorkDomainKind::Parallel,
                "{entry_name}: fresh_kv outer `for layer` must be Parallel, got {:?}",
                kinds[&fresh_dom]
            );
            let fresh_row_loops = top_level_for_loops(fresh_body);
            assert!(
                !fresh_row_loops.is_empty() && fresh_row_loops[0].1,
                "{entry_name}: fresh_kv `for row` must be Parallel"
            );

            // Top-level loop `base + 1`: `for row in 0..M: for kv_head in 0..KV:` (main attention loop!)
            let (row_dom, row_par, row_body) = top_loops[base + 1];
            assert!(
                row_par && kinds[&row_dom] == WorkDomainKind::Parallel,
                "{entry_name}: attention outer `for row` must be Parallel, got {:?}",
                kinds[&row_dom]
            );
            let kv_loops = top_level_for_loops(row_body);
            assert_eq!(kv_loops.len(), 1, "{entry_name}: expected single `for kv_head` inside `for row`");
            let (kv_dom, kv_par, kv_body) = kv_loops[0];
            assert!(
                kv_par && kinds[&kv_dom] == WorkDomainKind::Parallel,
                "{entry_name}: attention `for kv_head` must be Parallel, got {:?}",
                kinds[&kv_dom]
            );

            // Inside `for kv_head`, there must be sequential loops (`for span in 0..R`,
            // `for layer in 0..F`, and `for pick in 0..KS` on dense) that mutate running
            // `maximum`/`denominator`/`accumulator` and MUST remain non-parallel!
            let inner_kv_loops = top_level_for_loops(kv_body);
            let sequential_inner = inner_kv_loops
                .iter()
                .filter(|(d, par, _)| {
                    !*par
                        && matches!(
                            kinds[d],
                            WorkDomainKind::ControlLoop | WorkDomainKind::SequentialCarry
                        )
                })
                .count();
            let min_seq = if entry_name.ends_with("_k8v4") { 2 } else { 3 };
            assert!(
                sequential_inner >= min_seq,
                "{entry_name}: expected >= {min_seq} sequential inner loops inside `for kv_head`, got {sequential_inner}"
            );

            // Top-level loop `base + 2`: `for layer in 0..F: for row in 0..M: if destinations[row] >= 0: for head in 0..KV:`
            // Outer `layer` and `row` scatter via indirect `destinations[row]` -> MUST stay ControlLoop!
            let (hist_dom, hist_par, _) = top_loops[base + 2];
            assert!(
                !hist_par && kinds[&hist_dom] == WorkDomainKind::ControlLoop,
                "{entry_name}: indirect history_key scatter outer `for layer` must stay ControlLoop, got {:?}",
                kinds[&hist_dom]
            );

            // Every `TensorRole::Scratch` tensor must have an owner scope, and
            // scratch tensors local to `(row, kv_head)` must be owned inside `kv_body`!
            let owners = prog.scratch_owner_scopes();
            let scratch_count = prog
                .tensors
                .iter()
                .filter(|d| d.role == TensorRole::Scratch)
                .count();
            assert_eq!(
                owners.len(),
                scratch_count,
                "{entry_name}: scratch_owner_scopes must cover every TensorRole::Scratch tensor"
            );
            let kv_private_scratches = owners
                .values()
                .filter(|&&scope| block_contains_scope(kv_body, scope))
                .count();
            assert!(
                kv_private_scratches >= 4,
                "{entry_name}: expected >= 4 scratch tensors (qt, maximum, denominator, accumulator, ...) owned inside `for kv_head`, got {kv_private_scratches}"
            );
        }
    }
}

/// Rule (c) + Rule (d) positive: nested `for row` / `for kv` / `for head`
/// writing `out[row, kv * G + head]` with iteration-private scratch tensors
/// proves all three loops `Parallel`.
#[test]
fn affine_injective_gqa_and_iteration_private_scratch_are_parallel() {
    let src = r#"
fn gqa_write[M, KV, G](x: &tensor[M, KV * G] f32, kv_ref: &tensor[KV] f32) -> tensor[M, KV * G] f32
    where M >= 1 and KV >= 1 and G >= 1:
    let mut out = tensor[M, KV * G] f32
    for row in 0..M:
        for kv in 0..KV:
            let mut local_buf = tensor[G] f32
            for head in 0..G:
                local_buf[head] = x[row, kv * G + head] * kv_ref[kv]
            for head in 0..G:
                out[row, kv * G + head] = local_buf[head] + 1.0
    return out
"#;
    let prog = lift_inline_source(src, "gqa_write", AdmitContract::Standard);
    let kinds = domain_kind_map(&prog);
    let mut all_loops = Vec::new();
    collect_all_for_loops(&prog.body, 0, &mut all_loops);
    assert_eq!(all_loops.len(), 4, "expected row, kv, head(init), head(out)");
    for (depth, dom, par, _has_carries, _) in &all_loops {
        assert!(
            *par && kinds[dom] == WorkDomainKind::Parallel,
            "loop at depth {depth} (domain {dom:?}) should be Parallel, got {:?}",
            kinds[dom]
        );
    }

    // `local_buf` is the only Scratch tensor and must be owned by the `for kv` body scope!
    let owners = prog.scratch_owner_scopes();
    let kv_scope = all_loops[1].4.scope;
    assert_eq!(owners.len(), 1);
    assert_eq!(*owners.values().next().unwrap(), kv_scope);
}

/// Rule (c) positive: same-iteration read-after-write on an external scratch
/// tensor indexed identically by the loop axis is proven `Parallel`.
#[test]
fn same_iteration_raw_on_external_tensor_is_parallel() {
    let src = r#"
fn same_iter_raw[N](x: &tensor[N] f32) -> tensor[N] f32 where N >= 1:
    let mut mid = tensor[N] f32
    let mut out = tensor[N] f32
    for i in 0..N:
        mid[i] = x[i] * 3.0
        out[i] = mid[i] + 1.0
    return out
"#;
    let prog = lift_inline_source(src, "same_iter_raw", AdmitContract::Standard);
    let kinds = domain_kind_map(&prog);
    let top = top_level_for_loops(&prog.body);
    assert_eq!(top.len(), 1);
    assert!(
        top[0].1 && kinds[&top[0].0] == WorkDomainKind::Parallel,
        "same-iteration RAW on mid[i] should be Parallel, got {:?}",
        kinds[&top[0].0]
    );
}

/// Rule (d) soundness: a scratch tensor declared OUTSIDE a loop and mutated
/// across iterations without indexing by the loop axis MUST stay `ControlLoop`
/// (never misclassified as `Parallel`), even if never accessed outside the loop!
#[test]
fn outer_scratch_accumulated_across_iterations_stays_control_loop() {
    let src = r#"
fn span_accum[R, G](x: &tensor[R, G] f32) -> tensor[G] f32 where R >= 1 and G >= 1:
    let mut acc = tensor[G] f32
    for g in 0..G:
        acc[g] = 0.0
    for span in 0..R:
        for g in 0..G:
            acc[g] = acc[g] + x[span, g]
    return acc
"#;
    let prog = lift_inline_source(src, "span_accum", AdmitContract::Standard);
    let kinds = domain_kind_map(&prog);
    let top = top_level_for_loops(&prog.body);
    assert_eq!(top.len(), 2);
    // Init `for g in 0..G` IS parallel.
    assert!(top[0].1 && kinds[&top[0].0] == WorkDomainKind::Parallel);
    // Accumulation `for span in 0..R` MUST stay ControlLoop!
    assert!(
        !top[1].1 && kinds[&top[1].0] == WorkDomainKind::ControlLoop,
        "`for span` mutating outer `acc[g]` must stay ControlLoop, got {:?}",
        kinds[&top[1].0]
    );
    // Inner `for g in 0..G` inside `for span` IS parallel (each g is independent within one span)!
    let inner_g = top_level_for_loops(top[1].2);
    assert_eq!(inner_g.len(), 1);
    assert!(inner_g[0].1 && kinds[&inner_g[0].0] == WorkDomainKind::Parallel);
}

/// Rule (d) subtle soundness: a scratch tensor declared OUTSIDE a loop that is
/// ONLY accessed inside the loop (never before or after) still carries state
/// across iterations via its outer declaration lifetime -> MUST stay `ControlLoop`!
#[test]
fn outer_scratch_accessed_only_inside_loop_stays_control_loop() {
    let src = r#"
fn outer_scratch_carry[N](x: &tensor[N] f32) -> tensor[N] f32 where N >= 1:
    let mut running = tensor[1] f32
    let mut out = tensor[N] f32
    for i in 0..N:
        if i == 0:
            running[0] = x[i]
        else:
            running[0] = running[0] + x[i]
        out[i] = running[0]
    return out
"#;
    let prog = lift_inline_source(src, "outer_scratch_carry", AdmitContract::Standard);
    let kinds = domain_kind_map(&prog);
    let top = top_level_for_loops(&prog.body);
    assert_eq!(top.len(), 1);
    assert!(
        !top[0].1 && kinds[&top[0].0] == WorkDomainKind::ControlLoop,
        "outer-declared `running` accessed only inside loop must stay ControlLoop, got {:?}",
        kinds[&top[0].0]
    );
}

/// Rule (c) soundness: aliased stores (constant index, indirect scatter index,
/// cross-iteration RAW `out[i - 1]`, or conflicting store dimensions) MUST stay
/// `ControlLoop`.
#[test]
fn aliased_and_indirect_stores_stay_control_loop() {
    // 1. Indirect scatter `out[idx[i]] = x[i]`
    let scatter_src = r#"
fn indirect_scatter[N](x: &tensor[N] f32, idx: &tensor[N] i32) -> tensor[N] f32 where N >= 1:
    let mut out = tensor[N] f32
    for i in 0..N:
        out[i] = 0.0
    for i in 0..N:
        if idx[i] >= 0 and idx[i] < N:
            out[idx[i]] = x[i]
    return out
"#;
    let prog = lift_inline_source(scatter_src, "indirect_scatter", AdmitContract::Standard);
    let kinds = domain_kind_map(&prog);
    let top = top_level_for_loops(&prog.body);
    assert_eq!(top.len(), 2);
    assert!(top[0].1 && kinds[&top[0].0] == WorkDomainKind::Parallel);
    assert!(
        !top[1].1 && kinds[&top[1].0] == WorkDomainKind::ControlLoop,
        "indirect scatter must stay ControlLoop, got {:?}",
        kinds[&top[1].0]
    );

    // 2. Cross-iteration RAW `out[i] = out[i - 1] + x[i]`
    let prefix_src = r#"
fn prefix_sum[N](x: &tensor[N] f32) -> tensor[N] f32 where N >= 1:
    let mut out = tensor[N] f32
    for i in 0..N:
        out[i] = 0.0
    for i in 0..N:
        if i == 0:
            out[i] = x[i]
        else:
            out[i] = out[i - 1] + x[i]
    return out
"#;
    let prog = lift_inline_source(prefix_src, "prefix_sum", AdmitContract::Standard);
    let kinds = domain_kind_map(&prog);
    let top = top_level_for_loops(&prog.body);
    assert_eq!(top.len(), 2);
    assert!(top[0].1 && kinds[&top[0].0] == WorkDomainKind::Parallel);
    assert!(
        !top[1].1 && kinds[&top[1].0] == WorkDomainKind::ControlLoop,
        "cross-iteration RAW prefix sum must stay ControlLoop, got {:?}",
        kinds[&top[1].0]
    );

    // 3. Conflicting store dimensions (`out[i, j]` and `out[j, i]`)
    let conflict_src = r#"
fn conflicting_dims[N](x: &tensor[N, N] f32) -> tensor[N, N] f32 where N >= 1:
    let mut out = tensor[N, N] f32
    for i in 0..N:
        for j in 0..N:
            out[i, j] = x[i, j]
            out[j, i] = x[i, j]
    return out
"#;
    let prog = lift_inline_source(conflict_src, "conflicting_dims", AdmitContract::Standard);
    let kinds = domain_kind_map(&prog);
    let top = top_level_for_loops(&prog.body);
    assert_eq!(top.len(), 1);
    assert!(
        !top[0].1 && kinds[&top[0].0] == WorkDomainKind::ControlLoop,
        "conflicting store dimensions must stay ControlLoop, got {:?}",
        kinds[&top[0].0]
    );
}

/// Rule (b) soundness: loops with `Stmt::Atomic` (`load_acquire_u64` on
/// awaited storage) or `HostWrite` MUST stay `ControlLoop`.
#[test]
fn atomic_loop_stays_control_loop() {
    let src = r#"
fn atomic_poll[N](flag: &await tensor[2] i32, x: &tensor[N] f32, target: u64) -> tensor[N] f32 where N >= 1:
    let mut out = tensor[N] f32
    for i in 0..N:
        let seen = load_acquire_u64(flag[0])
        if seen != target:
            out[i] = x[i]
        else:
            out[i] = 0.0
    return out
"#;
    let prog = lift_inline_source(src, "atomic_poll", AdmitContract::Standard);
    let kinds = domain_kind_map(&prog);
    let top = top_level_for_loops(&prog.body);
    assert_eq!(top.len(), 1);
    assert!(
        !top[0].1 && kinds[&top[0].0] == WorkDomainKind::ControlLoop,
        "loop with load_acquire_u64 atomic must stay ControlLoop, got {:?}",
        kinds[&top[0].0]
    );
}

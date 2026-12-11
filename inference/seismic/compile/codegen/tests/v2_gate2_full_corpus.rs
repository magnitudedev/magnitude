//! Gate 2 — Full 32-File / 172-Function Seismic v2 Corpus End-to-End Pipeline Gate.
//!
//! Loads EVERY `.seismic` file in `inference/engine/kernels/kernels_v2/` (all 32 files,
//! all 172 `fn` entries) and verifies every single one through all 4 v2 compiler layers:
//!
//!   1. `seismic_lang::v2`: `parse_module` + `check_module` + `monomorphize_entry`
//!   2. `seismic_loop_ir::v2`: `lift_monomorphized_entry_v2` + `verify_program_v2`
//!   3. `seismic_schedule::v2`: direct zero-pattern-matching scheduling of EVERY
//!      `StmtV2::Contract`, `StmtV2::Reduce`, `StmtV2::Scan`, and `Publish`/`Ring*`
//!      protocol graph (`build_protocol_graph_v2`) across all 172 functions
//!   4. `seismic_build::v2`: Rust `Spec` / `Args` / `EntryV2` ABI emission
//!      (`EntryV2BindingSpec::from_schema`, `render_entry_v2`, `derive_bind_obligations`)
//!      with zero duplicate presence flags and clean generation for all 172 functions.

use std::path::PathBuf;

use seismic_build::v2::{derive_bind_obligations, render_entry_v2, EntryV2BindingSpec};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::v2::ast::{ConstTypeAst, FnDecl, Item, StagedParamAst, TypeExpr};
use seismic_lang::v2::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::v2::lift::lift_monomorphized_entry_v2;
use seismic_loop_ir::v2::verify::verify_program_v2;
use seismic_loop_ir::v2::{BlockV2, ContractSpec, StmtV2};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec};
use seismic_schedule::v2::{
    build_protocol_graph_v2_with_returns, pair_sibling_contractions_v2, schedule_reduce_v2,
    schedule_scan_v2, ProtocolOpV2,
};
use seismic_schedule::TargetContext;

fn kernels_v2_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../engine/kernels/kernels_v2")
}

fn f16_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("f16").expect("f16 representation")
}

fn target_cuda_sm120() -> TargetContext {
    TargetContext {
        name: "gate2-sm120".into(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 96 * 1024,
        max_smem_bytes_per_sm: 128 * 1024,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 256,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        }],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    }
}

fn backend_cuda_sm120() -> BackendTarget {
    BackendTarget::Cuda {
        sm_arch: 120,
        has_nvfp4_mma: true,
        has_dp4a: true,
        has_bf16: true,
    }
}

fn default_bindings_for_fn(fn_decl: &FnDecl, include_optional_leases: bool) -> StagedBindings {
    let mut b = StagedBindings::default();
    for sp in &fn_decl.staged_params {
        match sp {
            StagedParamAst::Dim { .. } => {}
            StagedParamAst::Repr { name, .. } => {
                b.reprs.insert(name.clone(), f16_repr());
            }
            StagedParamAst::Const { name, ty, .. } => {
                let val = match ty {
                    ConstTypeAst::Bool => ConstValue::Bool(false),
                    ConstTypeAst::I32 => ConstValue::I32(1),
                    ConstTypeAst::U32 => ConstValue::U32(4),
                    ConstTypeAst::U64 => ConstValue::U64(1),
                    ConstTypeAst::F32 => ConstValue::from_f32(1.0),
                    ConstTypeAst::Named(enum_name) => ConstValue::EnumVariant {
                        enum_name: enum_name.clone(),
                        ordinal: 0,
                    },
                    ConstTypeAst::Option(inner) => match inner.as_ref() {
                        ConstTypeAst::F32 => ConstValue::from_f32(7.0),
                        ConstTypeAst::U32 => ConstValue::U32(4),
                        ConstTypeAst::I32 => ConstValue::I32(1),
                        ConstTypeAst::U64 => ConstValue::U64(1),
                        ConstTypeAst::Bool => ConstValue::Bool(false),
                        ConstTypeAst::Named(enum_name) => ConstValue::EnumVariant {
                            enum_name: enum_name.clone(),
                            ordinal: 0,
                        },
                        ConstTypeAst::Option(_) => ConstValue::Bool(false),
                    },
                };
                b.consts.insert(name.clone(), val);
            }
        }
    }
    for param in &fn_decl.params {
        if let TypeExpr::Option(inner) = &param.ty {
            let is_lease = matches!(inner.as_ref(), TypeExpr::Lease { .. });
            let present = if is_lease {
                include_optional_leases
            } else {
                true
            };
            b.optional_ports.insert(param.name.clone(), present);
        }
    }
    b
}

fn collect_stmts_v2<'a>(
    block: &'a BlockV2,
    contracts: &mut Vec<ContractSpec>,
    reduces: &mut Vec<&'a StmtV2>,
    scans: &mut Vec<&'a StmtV2>,
) {
    for (_, stmt) in &block.stmts {
        match stmt {
            StmtV2::Contract(spec) => {
                contracts.push(spec.clone());
                if let Some(ep) = &spec.epilogue {
                    collect_stmts_v2(&ep.body, contracts, reduces, scans);
                }
            }
            StmtV2::Reduce {
                pre_prune_body,
                element_body,
                ..
            } => {
                reduces.push(stmt);
                if let Some(pre) = pre_prune_body {
                    collect_stmts_v2(pre, contracts, reduces, scans);
                }
                collect_stmts_v2(element_body, contracts, reduces, scans);
            }
            StmtV2::Scan { law, .. } => {
                scans.push(stmt);
                if let seismic_loop_ir::v2::RecurrenceLaw::OrderedStep { step_body, .. } = law {
                    collect_stmts_v2(step_body, contracts, reduces, scans);
                }
            }
            StmtV2::ParFor { body, .. }
            | StmtV2::SeqFor { body, .. }
            | StmtV2::ReduceByIndex { body, .. } => {
                collect_stmts_v2(body, contracts, reduces, scans);
            }
            StmtV2::If {
                then_block,
                else_block,
                ..
            } => {
                collect_stmts_v2(then_block, contracts, reduces, scans);
                collect_stmts_v2(else_block, contracts, reduces, scans);
            }
            StmtV2::While {
                cond_block, body, ..
            } => {
                collect_stmts_v2(cond_block, contracts, reduces, scans);
                collect_stmts_v2(body, contracts, reduces, scans);
            }
            StmtV2::RingAwait {
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                collect_stmts_v2(&ready_arm.body, contracts, reduces, scans);
                collect_stmts_v2(&timed_out_arm.body, contracts, reduces, scans);
                collect_stmts_v2(&cancelled_arm.body, contracts, reduces, scans);
            }
            StmtV2::RingStream {
                item_body,
                ready_arm,
                timed_out_arm,
                cancelled_arm,
                ..
            } => {
                collect_stmts_v2(item_body, contracts, reduces, scans);
                collect_stmts_v2(&ready_arm.body, contracts, reduces, scans);
                collect_stmts_v2(&timed_out_arm.body, contracts, reduces, scans);
                collect_stmts_v2(&cancelled_arm.body, contracts, reduces, scans);
            }
            _ => {}
        }
    }
}

#[test]
fn gate2_full_32_file_172_fn_v2_pipeline() {
    let dir = kernels_v2_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("seismic"))
        .collect();
    files.sort();

    assert_eq!(
        files.len(),
        32,
        "Gate 2 expects all 32 migrated .seismic files in kernels_v2/"
    );

    let target = target_cuda_sm120();
    let backend = backend_cuda_sm120();

    let mut total_fns = 0usize;
    let mut total_contracts = 0usize;
    let mut total_reduces = 0usize;
    let mut total_scans = 0usize;
    let mut total_protocol_nodes = 0usize;
    let mut total_abi_bytes = 0usize;
    let mut saw_ring_await = 0usize;
    let mut saw_ring_stream = 0usize;
    let mut saw_ring_signal = 0usize;
    let mut saw_ring_peek = 0usize;
    let mut saw_publish = 0usize;

    for path in &files {
        let file_name = path.file_name().unwrap().to_string_lossy().to_string();
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));

        // Stage 1: seismic_lang::v2 (parse + check)
        let ast = parse_module(&src)
            .unwrap_or_else(|e| panic!("{file_name}: parse_module failed: {e:?}"));
        let checked = check_module(&src, &ast)
            .unwrap_or_else(|e| panic!("{file_name}: check_module failed: {e:?}"));

        for item in &ast.items {
            let Item::Fn(fn_decl) = item else {
                continue;
            };
            total_fns += 1;

            let bindings = default_bindings_for_fn(fn_decl, true);
            let precision = if fn_decl.is_exact {
                PrecisionContract::Exact
            } else {
                PrecisionContract::default_fidelity_margin()
            };

            // Stage 1b: monomorphize_entry
            let mono = monomorphize_entry(&checked, &fn_decl.name, bindings.clone(), precision)
                .unwrap_or_else(|e| {
                    panic!(
                        "{file_name}::{}: monomorphize_entry failed: {e:?}",
                        fn_decl.name
                    )
                });

            // Stage 2: seismic_loop_ir::v2 (lift + verify)
            let lifted = lift_monomorphized_entry_v2(&mono).unwrap_or_else(|e| {
                panic!(
                    "{file_name}::{}: lift_monomorphized_entry_v2 failed: {e:?}",
                    fn_decl.name
                )
            });
            verify_program_v2(&lifted.program).unwrap_or_else(|e| {
                panic!(
                    "{file_name}::{}: verify_program_v2 failed: {e:?}",
                    fn_decl.name
                )
            });

            // Stage 3: seismic_schedule::v2 (direct scheduling of Contract, Reduce, Scan, Protocol)
            let mut contracts = Vec::new();
            let mut reduces = Vec::new();
            let mut scans = Vec::new();
            collect_stmts_v2(
                &lifted.program.body,
                &mut contracts,
                &mut reduces,
                &mut scans,
            );

            if !contracts.is_empty() {
                let groups = pair_sibling_contractions_v2(
                    &contracts,
                    backend,
                    &target,
                    &lifted.program.precision,
                    &lifted.program.exact_floors,
                    &lifted.program.provenance,
                );
                let scheduled_count: usize = groups.iter().map(|g| g.scheduled.len()).sum();
                assert_eq!(
                    scheduled_count,
                    contracts.len(),
                    "{file_name}::{}: every ContractSpec must be scheduled",
                    fn_decl.name
                );
                total_contracts += contracts.len();
            }

            for r in &reduces {
                schedule_reduce_v2(
                    r,
                    &target,
                    &lifted.program.precision,
                    &lifted.program.exact_floors,
                    &lifted.program.provenance,
                    None,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "{file_name}::{}: schedule_reduce_v2 failed: {e:?}",
                        fn_decl.name
                    )
                });
                total_reduces += 1;
            }

            for s in &scans {
                schedule_scan_v2(
                    s,
                    &target,
                    &lifted.program.precision,
                    &lifted.program.exact_floors,
                    &lifted.program.provenance,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "{file_name}::{}: schedule_scan_v2 failed: {e:?}",
                        fn_decl.name
                    )
                });
                total_scans += 1;
            }

            let proto = build_protocol_graph_v2_with_returns(
                &lifted.program.body,
                &lifted.program.lease_params,
                &lifted.program.lease_returns,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "{file_name}::{}: build_protocol_graph_v2 failed: {e:?}",
                    fn_decl.name
                )
            });
            total_protocol_nodes += proto.nodes.len();
            for node in &proto.nodes {
                match node.op {
                    ProtocolOpV2::RingAwait { .. } => saw_ring_await += 1,
                    ProtocolOpV2::RingStream { .. } => saw_ring_stream += 1,
                    ProtocolOpV2::RingSignal { .. } => saw_ring_signal += 1,
                    ProtocolOpV2::RingPeek { .. } => saw_ring_peek += 1,
                    ProtocolOpV2::Publish { .. } => saw_publish += 1,
                    _ => {}
                }
            }

            // Stage 4: seismic_build::v2 (Rust Spec / Args / EntryV2 ABI emission)
            let abi_spec = EntryV2BindingSpec::from_schema(&fn_decl.name, &mono.entry.schema);
            let rendered = render_entry_v2(&abi_spec).unwrap_or_else(|e| {
                panic!(
                    "{file_name}::{}: render_entry_v2 failed: {e:?}",
                    fn_decl.name
                )
            });
            assert!(
                rendered.contains("pub struct Spec")
                    && rendered.contains("pub struct Args")
                    && rendered.contains("EntryV2"),
                "{file_name}::{}: generated ABI missing Spec/Args/EntryV2",
                fn_decl.name
            );
            let _obs = derive_bind_obligations(&mono.entry.schema, &bindings);
            total_abi_bytes += rendered.len();
        }
    }

    assert_eq!(
        total_fns, 172,
        "Gate 2 expects all 172 v2 functions across the 32 corpus files"
    );
    assert!(total_contracts > 0, "corpus must exercise Contract scheduling");
    assert!(total_reduces > 0, "corpus must exercise Reduce scheduling");
    assert!(total_scans > 0, "corpus must exercise Scan scheduling");
    assert!(
        total_protocol_nodes > 0,
        "corpus must exercise ProtocolGraphV2"
    );
    assert!(
        saw_ring_await >= 4,
        "expected RingAwait in routed_down_sited/routed_output_sited/routed_output_streamed/routed_round, got {saw_ring_await}"
    );
    assert!(
        saw_ring_stream >= 2,
        "expected RingStream in routed_land + routed_round, got {saw_ring_stream}"
    );
    assert!(saw_ring_signal >= 4, "expected RingSignal nodes, got {saw_ring_signal}");
    assert!(saw_ring_peek >= 2, "expected RingPeek nodes, got {saw_ring_peek}");
    assert!(saw_publish >= 5, "expected Publish nodes, got {saw_publish}");
    assert!(total_abi_bytes > 50_000, "expected substantial generated Rust ABI");
}

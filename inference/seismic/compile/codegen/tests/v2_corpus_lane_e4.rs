//! Lane E4 — Seismic v2 Corpus Migration Verification Test.
//!
//! Loads all 6 migrated `.seismic` v2 files owned by Lane E4 from
//! `inference/engine/kernels/kernels_v2/`:
//!   1. `routed.seismic`
//!   2. `streaming_words.seismic`
//!   3. `streams.seismic`
//!   4. `cuda_streaming.seismic`
//!   5. `metal_streaming.seismic`
//!   6. `vulkan_streaming.seismic`
//!
//! For every file: parses (`parse_module`), typechecks (`check_module`), and
//! for EVERY `fn` item in the module: monomorphizes (`monomorphize_entry`),
//! lifts to `LoopProgramV2` (`lift_monomorphized_entry_v2`), and verifies
//! (`verify_program_v2`).

use std::path::PathBuf;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::v2::ast::{ConstTypeAst, Item, StagedParamAst, TypeExpr};
use seismic_lang::v2::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::v2::lift::lift_monomorphized_entry_v2;
use seismic_loop_ir::v2::verify::verify_program_v2;
use seismic_loop_ir::v2::MemoryEffect;
use seismic_schedule::v2::{build_protocol_graph_v2, ProtocolOpV2};

fn kernels_v2_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../engine/kernels/kernels_v2")
}

fn load_v2_file(name: &str) -> String {
    let path = kernels_v2_dir().join(name);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn f16_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("f16").expect("f16 representation")
}

fn default_bindings_for_fn(fn_decl: &seismic_lang::v2::ast::FnDecl) -> StagedBindings {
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
        if matches!(param.ty, TypeExpr::Option(_)) {
            b.optional_ports.insert(param.name.clone(), false);
        }
    }
    b
}

fn verify_all_fns_in_file(file_name: &str) -> usize {
    let src = load_v2_file(file_name);
    let ast = parse_module(&src)
        .unwrap_or_else(|e| panic!("{file_name}: parse_module failed: {e:?}"));
    let checked = check_module(&src, &ast)
        .unwrap_or_else(|e| panic!("{file_name}: check_module failed: {e:?}"));

    let mut verified = 0usize;
    for item in &ast.items {
        if let Item::Fn(fn_decl) = item {
            let bindings = default_bindings_for_fn(fn_decl);
            let precision = if fn_decl.is_exact {
                PrecisionContract::Exact
            } else {
                PrecisionContract::default_fidelity_margin()
            };
            let mono = monomorphize_entry(&checked, &fn_decl.name, bindings, precision)
                .unwrap_or_else(|e| {
                    panic!("{file_name}::{}: monomorphize_entry failed: {e:?}", fn_decl.name)
                });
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
            verified += 1;
        }
    }
    verified
}

#[test]
fn lane_e4_streams_all_fns_verify() {
    let count = verify_all_fns_in_file("streams.seismic");
    assert_eq!(count, 8, "streams.seismic should verify all 8 fns");
}

#[test]
fn lane_e4_streaming_words_all_fns_verify() {
    let count = verify_all_fns_in_file("streaming_words.seismic");
    assert_eq!(count, 1, "streaming_words.seismic should verify its helper fn");
}

#[test]
fn lane_e4_backend_streaming_stubs_parse_and_check() {
    for file in [
        "cuda_streaming.seismic",
        "metal_streaming.seismic",
        "vulkan_streaming.seismic",
    ] {
        let count = verify_all_fns_in_file(file);
        assert_eq!(
            count, 0,
            "{file} is subsumed by portable Ring/Lease protocol in routed.seismic"
        );
    }
}

#[test]
fn lane_e4_routed_all_fns_verify() {
    let count = verify_all_fns_in_file("routed.seismic");
    assert_eq!(count, 38, "routed.seismic should verify all 38 fns");
}

#[test]
fn lane_e4_routed_streaming_protocol_graphs() {
    let src = load_v2_file("routed.seismic");
    let ast = parse_module(&src).expect("parse routed.seismic");
    let checked = check_module(&src, &ast).expect("check routed.seismic");

    // 1. routed_round: RingSignal -> RingStream -> 2x RingDrain
    let mut b_round = StagedBindings::default();
    b_round.reprs.insert("SG".into(), f16_repr());
    b_round.reprs.insert("SU".into(), f16_repr());
    b_round.reprs.insert("SD".into(), f16_repr());
    b_round.reprs.insert("U".into(), f16_repr());
    b_round.optional_ports.insert("prev_ready".into(), false);
    b_round.optional_ports.insert("site_ticket".into(), false);
    b_round.optional_ports.insert("gate_dst".into(), false);
    let mono_round = monomorphize_entry(&checked, "routed_round", b_round, PrecisionContract::Exact)
        .expect("monomorphize routed_round");
    let lifted_round = lift_monomorphized_entry_v2(&mono_round).expect("lift routed_round");
    verify_program_v2(&lifted_round.program).expect("verify routed_round");
    let g_round = build_protocol_graph_v2(&lifted_round.program.body, &[])
        .expect("routed_round protocol graph");
    assert!(g_round
        .nodes
        .iter()
        .any(|n| matches!(n.op, ProtocolOpV2::RingSignal { .. })));
    assert!(g_round
        .nodes
        .iter()
        .any(|n| matches!(n.op, ProtocolOpV2::RingStream { .. })));
    assert_eq!(
        g_round
            .nodes
            .iter()
            .filter(|n| matches!(
                n.op,
                ProtocolOpV2::RingDrain {
                    single_record_epoch: true,
                    ..
                }
            ))
            .count(),
        2
    );

    // 2. routed_scratch_grids: RingPeek with AcquireRead + forbid_cse + forbid_licm_hoist
    let mono_grids = monomorphize_entry(
        &checked,
        "routed_scratch_grids",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize routed_scratch_grids");
    let lifted_grids =
        lift_monomorphized_entry_v2(&mono_grids).expect("lift routed_scratch_grids");
    verify_program_v2(&lifted_grids.program).expect("verify routed_scratch_grids");
    let g_grids = build_protocol_graph_v2(&lifted_grids.program.body, &[])
        .expect("routed_scratch_grids protocol graph");
    let peek = g_grids
        .nodes
        .iter()
        .find(|n| matches!(n.op, ProtocolOpV2::RingPeek { .. }))
        .expect("RingPeek node in routed_scratch_grids");
    assert_eq!(peek.memory_effect, MemoryEffect::AcquireRead);
    assert!(peek.forbid_cse);
    assert!(peek.forbid_licm_hoist);

    // 3. routed_seed_commit: RingPeek with AcquireRead + forbid_cse + forbid_licm_hoist
    let mono_seed = monomorphize_entry(
        &checked,
        "routed_seed_commit",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("monomorphize routed_seed_commit");
    let lifted_seed =
        lift_monomorphized_entry_v2(&mono_seed).expect("lift routed_seed_commit");
    verify_program_v2(&lifted_seed.program).expect("verify routed_seed_commit");
    let g_seed = build_protocol_graph_v2(&lifted_seed.program.body, &[])
        .expect("routed_seed_commit protocol graph");
    let seed_peek = g_seed
        .nodes
        .iter()
        .find(|n| matches!(n.op, ProtocolOpV2::RingPeek { .. }))
        .expect("RingPeek node in routed_seed_commit");
    assert_eq!(seed_peek.memory_effect, MemoryEffect::AcquireRead);
    assert!(seed_peek.forbid_cse);
    assert!(seed_peek.forbid_licm_hoist);

    // 4. routed_stage_host: Publish(back_sources) + RingSignal
    let mut b_stage = StagedBindings::default();
    b_stage.reprs.insert("UG".into(), f16_repr());
    b_stage.reprs.insert("UU".into(), f16_repr());
    b_stage.reprs.insert("UD".into(), f16_repr());
    b_stage.optional_ports.insert("tier_gate".into(), false);
    b_stage.optional_ports.insert("expert_gate".into(), false);
    let mono_stage = monomorphize_entry(
        &checked,
        "routed_stage_host",
        b_stage,
        PrecisionContract::Exact,
    )
    .expect("monomorphize routed_stage_host");
    let lifted_stage =
        lift_monomorphized_entry_v2(&mono_stage).expect("lift routed_stage_host");
    verify_program_v2(&lifted_stage.program).expect("verify routed_stage_host");
    let g_stage = build_protocol_graph_v2(&lifted_stage.program.body, &[])
        .expect("routed_stage_host protocol graph");
    assert!(g_stage
        .nodes
        .iter()
        .any(|n| matches!(n.op, ProtocolOpV2::Publish { .. })));
    assert!(g_stage
        .nodes
        .iter()
        .any(|n| matches!(n.op, ProtocolOpV2::RingSignal { .. })));

    // 5. routed_down_sited & routed_output_sited: cross-launch Option<Lease<SitePayload, InFlight>>
    // without `&Ring` emits StmtV2::RingAwait into ProtocolGraphV2!
    for (entry_name, repr_names) in [
        ("routed_down_sited", vec!["A", "R"]),
        ("routed_output_sited", vec!["A"]),
    ] {
        let mut b = StagedBindings::default();
        for rn in repr_names {
            b.reprs.insert(rn.into(), f16_repr());
        }
        b.optional_ports.insert("site_ticket".into(), true);
        b.optional_ports.insert("inject".into(), false);
        let mono = monomorphize_entry(&checked, entry_name, b, PrecisionContract::Exact)
            .unwrap_or_else(|e| panic!("monomorphize {entry_name}: {e:?}"));
        let lifted = lift_monomorphized_entry_v2(&mono)
            .unwrap_or_else(|e| panic!("lift {entry_name}: {e:?}"));
        verify_program_v2(&lifted.program)
            .unwrap_or_else(|e| panic!("verify {entry_name}: {e:?}"));
        let g = build_protocol_graph_v2(&lifted.program.body, &lifted.program.lease_params)
            .unwrap_or_else(|e| panic!("protocol graph {entry_name}: {e:?}"));
        assert!(
            g.nodes
                .iter()
                .any(|n| matches!(n.op, ProtocolOpV2::RingAwait { .. })),
            "{entry_name} must emit ProtocolOpV2::RingAwait when site_ticket is present"
        );
    }

    // 6. routed_land: cross-launch Option<Lease<FileBundle, InFlight>> without `&Ring`
    // emits StmtV2::RingStream into ProtocolGraphV2!
    let mut b_land = StagedBindings::default();
    for rn in ["SG", "SU", "SD", "U"] {
        b_land.reprs.insert(rn.into(), f16_repr());
    }
    b_land.optional_ports.insert("file_ticket".into(), true);
    b_land.optional_ports.insert("gate_dst".into(), false);
    let mono_land = monomorphize_entry(&checked, "routed_land", b_land, PrecisionContract::Exact)
        .expect("monomorphize routed_land");
    let lifted_land = lift_monomorphized_entry_v2(&mono_land).expect("lift routed_land");
    verify_program_v2(&lifted_land.program).expect("verify routed_land");
    let g_land = build_protocol_graph_v2(&lifted_land.program.body, &lifted_land.program.lease_params)
        .expect("routed_land protocol graph");
    assert!(
        g_land
            .nodes
            .iter()
            .any(|n| matches!(n.op, ProtocolOpV2::RingStream { .. })),
        "routed_land must emit ProtocolOpV2::RingStream when file_ticket is present"
    );
}

//! Lane E2 Corpus Migration Verification Test.
//!
//! Loads all 6 Lane E2 Seismic v2 kernel files from `inference/engine/kernels/kernels_v2/`:
//!   - `attention.seismic`
//!   - `attn_res.seismic`
//!   - `corrector.seismic`
//!   - `indexer.seismic`
//!   - `vision.seismic`
//!   - `clustered_readout.seismic`
//!
//! For EVERY file and EVERY `fn` entry inside it:
//!   1. `seismic_lang::v2::parse_module`
//!   2. `seismic_lang::v2::check_module`
//!   3. `seismic_lang::v2::monomorphize_entry`
//!   4. `seismic_loop_ir::v2::lift::lift_monomorphized_entry_v2`
//!   5. `seismic_loop_ir::v2::verify::verify_program_v2`

use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::v2::ast::{ConstTypeAst, Item, StagedParamAst, TypeExpr};
use seismic_lang::v2::{
    check_module, monomorphize_entry, parse_module, CheckedModuleV2, ConstValue, StagedBindings,
};
use seismic_loop_ir::v2::lift::lift_monomorphized_entry_v2;
use seismic_loop_ir::v2::verify::verify_program_v2;

const ATTENTION_V2: &str =
    include_str!("../../../../engine/kernels/kernels_v2/attention.seismic");
const ATTN_RES_V2: &str =
    include_str!("../../../../engine/kernels/kernels_v2/attn_res.seismic");
const CORRECTOR_V2: &str =
    include_str!("../../../../engine/kernels/kernels_v2/corrector.seismic");
const INDEXER_V2: &str =
    include_str!("../../../../engine/kernels/kernels_v2/indexer.seismic");
const VISION_V2: &str =
    include_str!("../../../../engine/kernels/kernels_v2/vision.seismic");
const CLUSTERED_READOUT_V2: &str =
    include_str!("../../../../engine/kernels/kernels_v2/clustered_readout.seismic");

fn f16_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("f16").expect("f16 representation")
}

fn bindings_for(
    checked: &CheckedModuleV2,
    entry_name: &str,
    optional_present: bool,
) -> StagedBindings {
    let entry = checked
        .entries
        .get(entry_name)
        .unwrap_or_else(|| panic!("missing checked entry `{entry_name}`"));
    let mut b = StagedBindings::default();
    let f16 = f16_repr();

    for sp in &entry.decl.staged_params {
        match sp {
            StagedParamAst::Dim { .. } => {}
            StagedParamAst::Repr { name, .. } => {
                b.reprs.insert(name.clone(), f16);
            }
            StagedParamAst::Const { name, ty, .. } => {
                let val = match ty {
                    ConstTypeAst::Bool => Some(ConstValue::Bool(optional_present)),
                    ConstTypeAst::I32 => Some(ConstValue::I32(1)),
                    ConstTypeAst::U32 => Some(ConstValue::U32(4)),
                    ConstTypeAst::U64 => Some(ConstValue::U64(4)),
                    ConstTypeAst::F32 => Some(ConstValue::F32Bits(1.0f32.to_bits())),
                    ConstTypeAst::Named(enum_name) => Some(ConstValue::EnumVariant {
                        enum_name: enum_name.clone(),
                        ordinal: 0,
                    }),
                    ConstTypeAst::Option(_) => None,
                };
                if let Some(v) = val {
                    b.consts.insert(name.clone(), v);
                }
            }
        }
    }

    for p in &entry.decl.params {
        if matches!(p.ty, TypeExpr::Option(_)) {
            b.optional_ports.insert(p.name.clone(), optional_present);
        }
    }

    b
}

fn verify_corpus_file(file_name: &str, src: &str, expected_fns: &[&str]) -> usize {
    let ast = parse_module(src)
        .unwrap_or_else(|e| panic!("{file_name}: parse_module failed: {e}"));
    let checked = check_module(src, &ast)
        .unwrap_or_else(|e| panic!("{file_name}: check_module failed: {e}"));

    let fn_names: Vec<String> = ast
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Fn(f) => Some(f.name.clone()),
            _ => None,
        })
        .collect();

    assert_eq!(
        fn_names.len(),
        expected_fns.len(),
        "{file_name}: expected {} fns {:?}, found {:?}",
        expected_fns.len(),
        expected_fns,
        fn_names
    );
    for expected in expected_fns {
        assert!(
            fn_names.iter().any(|n| n == expected),
            "{file_name}: missing expected fn `{expected}` in {fn_names:?}"
        );
    }

    let std_prec = PrecisionContract::default_fidelity_margin();
    for fn_name in &fn_names {
        for optional_present in [false, true] {
            let bindings = bindings_for(&checked, fn_name, optional_present);
            let mono = monomorphize_entry(&checked, fn_name, bindings, std_prec.clone())
                .unwrap_or_else(|e| {
                    panic!("{file_name}::{fn_name} (opt={optional_present}): monomorphize_entry failed: {e}")
                });
            let lifted = lift_monomorphized_entry_v2(&mono).unwrap_or_else(|e| {
                panic!("{file_name}::{fn_name} (opt={optional_present}): lift_monomorphized_entry_v2 failed: {e:?}")
            });
            verify_program_v2(&lifted.program).unwrap_or_else(|e| {
                panic!("{file_name}::{fn_name} (opt={optional_present}): verify_program_v2 failed: {e:?}")
            });
        }
    }

    fn_names.len()
}

#[test]
fn lane_e2_attention_v2_parse_check_lift_verify() {
    let ast = parse_module(ATTENTION_V2).expect("parse attention.seismic");
    let repr_names: Vec<&str> = ast
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Repr(r) => Some(r.name.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        repr_names.contains(&"AffineK8") && repr_names.contains(&"AffineV4"),
        "attention.seismic must declare AffineK8 and AffineV4 reprs, found {repr_names:?}"
    );

    let n = verify_corpus_file(
        "attention.seismic",
        ATTENTION_V2,
        &[
            "attention_project",
            "attention_output",
            "attention_kv",
            "attention_append",
            "head_l2_clip",
            "attention_rel_bias",
        ],
    );
    assert_eq!(n, 6);
}

#[test]
fn lane_e2_attn_res_v2_parse_check_lift_verify() {
    let n = verify_corpus_file(
        "attn_res.seismic",
        ATTN_RES_V2,
        &[
            "block_attn_res_mix",
            "block_attn_res_mix_norm",
            "rms_concat",
            "rms_concat_project",
            "message_gate_mix",
            "message_gate_mix_norm",
            "rel_bias_project",
            "inkling_head_prep",
        ],
    );
    assert_eq!(n, 8);
}

#[test]
fn lane_e2_corrector_v2_parse_check_lift_verify() {
    let n = verify_corpus_file(
        "corrector.seismic",
        CORRECTOR_V2,
        &[
            "corrector_features",
            "corrector_rows",
            "corrector_nodes",
            "corrector_attention",
            "corrector_factors",
            "corrector_path",
        ],
    );
    assert_eq!(n, 6);
}

#[test]
fn lane_e2_indexer_v2_parse_check_lift_verify() {
    let n = verify_corpus_file(
        "indexer.seismic",
        INDEXER_V2,
        &[
            "indexer_keys",
            "indexer_score",
            "rows_topk",
            "unit_reads",
            "candidate_blocks",
            "candidate_rows",
            "select_unit_segments",
        ],
    );
    assert_eq!(n, 7);
}

#[test]
fn lane_e2_vision_v2_parse_check_lift_verify() {
    let n = verify_corpus_file(
        "vision.seismic",
        VISION_V2,
        &[
            "vision_patch_stem",
            "vision_activate",
            "vision_norm",
            "vision_linear",
            "vision_clamp",
            "vision_rotate",
            "vision_attention",
            "vision_gated_convolution",
            "vision_pool",
            "vision_position",
        ],
    );
    assert_eq!(n, 10);
}

#[test]
fn lane_e2_clustered_readout_v2_parse_check_lift_verify() {
    let n = verify_corpus_file(
        "clustered_readout.seismic",
        CLUSTERED_READOUT_V2,
        &[
            "cluster_token_rows",
            "shortlist_token_rows",
            "place_logits_rows",
            "select_compact_rows",
        ],
    );
    assert_eq!(n, 4);
}

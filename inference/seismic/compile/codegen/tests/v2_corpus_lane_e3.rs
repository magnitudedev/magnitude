//! Lane E3 Corpus Migration Verification Test.
//!
//! Loads all 7 Seismic v2 files owned by Lane E3 from `inference/engine/kernels/kernels_v2/`:
//!   - `dense.seismic`
//!   - `feed_forward.seismic`
//!   - `readout.seismic`
//!   - `recurrent.seismic`
//!   - `state_space.seismic`
//!   - `short_conv.seismic`
//!   - `state.seismic`
//!
//! For every `fn` in every file, runs:
//!   `parse_module` -> `check_module` -> `monomorphize_entry` -> `lift_monomorphized_entry_v2` -> `verify_program_v2`.

use std::path::PathBuf;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry;
use seismic_lang::v2::ast::Item;
use seismic_lang::v2::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_loop_ir::v2::lift::lift_monomorphized_entry_v2;
use seismic_loop_ir::v2::verify::verify_program_v2;

fn kernels_v2_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../engine/kernels/kernels_v2")
}

fn load_v2_source(filename: &str) -> String {
    let path = kernels_v2_dir().join(filename);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn f16_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("f16").expect("f16 representation")
}

fn f32_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("f32").expect("f32 representation")
}

fn q4_k_repr() -> seismic_lang::ids::RepresentationId {
    registry::representation("q4_k")
        .or_else(|| registry::representation("gguf_q4_k"))
        .unwrap_or_else(f16_repr)
}

fn verify_entries_in_file(
    filename: &str,
    entry_configs: &[(&str, StagedBindings, PrecisionContract)],
) {
    let src = load_v2_source(filename);
    let ast = parse_module(&src)
        .unwrap_or_else(|e| panic!("{filename}: parse_module failed: {e}"));
    let checked = check_module(&src, &ast)
        .unwrap_or_else(|e| panic!("{filename}: check_module failed: {e}"));

    let mut fn_names: Vec<String> = ast
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) => Some(f.name.clone()),
            _ => None,
        })
        .collect();
    fn_names.sort();

    let mut tested_names: Vec<String> = entry_configs
        .iter()
        .map(|(name, _, _)| (*name).to_string())
        .collect();
    tested_names.sort();
    tested_names.dedup();

    assert_eq!(
        fn_names, tested_names,
        "{filename}: every `fn` in file must be covered by entry_configs"
    );

    for (entry_name, bindings, precision) in entry_configs {
        let mono = monomorphize_entry(&checked, entry_name, bindings.clone(), precision.clone())
            .unwrap_or_else(|e| {
                panic!("{filename}::{entry_name}: monomorphize_entry failed: {e}")
            });
        let lifted = lift_monomorphized_entry_v2(&mono).unwrap_or_else(|e| {
            panic!("{filename}::{entry_name}: lift_monomorphized_entry_v2 failed: {e}")
        });
        verify_program_v2(&lifted.program).unwrap_or_else(|e| {
            panic!("{filename}::{entry_name}: verify_program_v2 failed: {e:?}")
        });
    }
}

#[test]
fn lane_e3_dense_seismic() {
    let std_prec = PrecisionContract::default_fidelity_margin();

    let mut b_rows = StagedBindings::default();
    b_rows.reprs.insert("A".into(), f16_repr());
    b_rows.reprs.insert("W".into(), q4_k_repr());
    b_rows.reprs.insert("Y".into(), f32_repr());
    b_rows.optional_ports.insert("weight_scale".into(), false);

    let mut b_segs = StagedBindings::default();
    b_segs.reprs.insert("A".into(), f16_repr());
    b_segs.reprs.insert("W0".into(), q4_k_repr());
    b_segs.reprs.insert("W1".into(), q4_k_repr());
    b_segs.reprs.insert("W2".into(), q4_k_repr());
    b_segs.reprs.insert("W3".into(), q4_k_repr());
    b_segs.reprs.insert("Y".into(), f16_repr());
    b_segs.optional_ports.insert("w2".into(), true);
    b_segs.optional_ports.insert("w3".into(), false);
    b_segs.optional_ports.insert("y2".into(), true);
    b_segs.optional_ports.insert("y3".into(), false);
    b_segs.optional_ports.insert("w0_scale".into(), false);
    b_segs.optional_ports.insert("w1_scale".into(), false);
    b_segs.optional_ports.insert("w2_scale".into(), false);
    b_segs.optional_ports.insert("w3_scale".into(), false);

    verify_entries_in_file(
        "dense.seismic",
        &[
            ("project_rows", b_rows, std_prec.clone()),
            ("project_segments", b_segs, std_prec),
        ],
    );
}

#[test]
fn lane_e3_feed_forward_seismic() {
    let std_prec = PrecisionContract::default_fidelity_margin();

    let mut b_expand = StagedBindings::default();
    b_expand.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0,
        },
    );
    b_expand.reprs.insert("A".into(), f16_repr());
    b_expand.reprs.insert("NW".into(), f32_repr());
    b_expand.reprs.insert("GW".into(), q4_k_repr());
    b_expand.reprs.insert("UW".into(), q4_k_repr());
    b_expand.optional_ports.insert("norm".into(), true);
    b_expand.optional_ports.insert("gate_scale".into(), false);
    b_expand.optional_ports.insert("up_scale".into(), false);

    let mut b_output = StagedBindings::default();
    b_output.reprs.insert("A".into(), f16_repr());
    b_output.reprs.insert("DW".into(), q4_k_repr());
    b_output.optional_ports.insert("inject".into(), false);
    b_output.optional_ports.insert("down_scale".into(), false);

    let mut b_up = StagedBindings::default();
    b_up.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "UnaryActivation".into(),
            ordinal: 2,
        },
    );
    b_up.reprs.insert("A".into(), f16_repr());
    b_up.reprs.insert("NW".into(), f32_repr());
    b_up.reprs.insert("UW".into(), q4_k_repr());
    b_up.optional_ports.insert("up_scale".into(), false);

    verify_entries_in_file(
        "feed_forward.seismic",
        &[
            ("dense_expand", b_expand, std_prec.clone()),
            ("dense_output", b_output, std_prec.clone()),
            ("dense_up", b_up, std_prec),
        ],
    );
}

#[test]
fn lane_e3_readout_seismic() {
    let std_prec = PrecisionContract::default_fidelity_margin();

    let mut b_feat = StagedBindings::default();
    b_feat.reprs.insert("A".into(), f16_repr());
    b_feat.reprs.insert("NW".into(), f32_repr());
    b_feat.optional_ports.insert("norm".into(), true);

    let mut b_head = StagedBindings::default();
    b_head.reprs.insert("A".into(), f16_repr());
    b_head.reprs.insert("NW".into(), f32_repr());
    b_head.reprs.insert("OW".into(), q4_k_repr());
    b_head.optional_ports.insert("norm".into(), true);
    b_head.optional_ports.insert("weight_scale".into(), false);

    let mut b_sel = StagedBindings::default();
    b_sel.reprs.insert("A".into(), f16_repr());
    b_sel.reprs.insert("NW".into(), f32_repr());
    b_sel.reprs.insert("OW".into(), q4_k_repr());
    b_sel.optional_ports.insert("norm".into(), true);

    let mut b_top = StagedBindings::default();
    b_top.reprs.insert("A".into(), f16_repr());
    b_top.reprs.insert("NW".into(), f32_repr());
    b_top.optional_ports.insert("norm".into(), true);
    b_top.optional_ports.insert("mask".into(), false);

    let mut b_refine = StagedBindings::default();
    b_refine.reprs.insert("A".into(), f16_repr());
    b_refine.optional_ports.insert("mask".into(), false);

    let mut b_exact = StagedBindings::default();
    b_exact.reprs.insert("A".into(), f16_repr());
    b_exact.optional_ports.insert("mask".into(), false);

    let mut b_planes = StagedBindings::default();
    b_planes.reprs.insert("A".into(), f16_repr());
    b_planes.reprs.insert("NW".into(), f32_repr());
    b_planes.optional_ports.insert("norm".into(), true);

    verify_entries_in_file(
        "readout.seismic",
        &[
            ("readout_features_rows", b_feat, std_prec.clone()),
            ("readout_head_rows", b_head, std_prec.clone()),
            ("readout_selected_rows", b_sel, std_prec.clone()),
            ("readout_top_rows", b_top, PrecisionContract::Exact),
            ("readout_refine_rows", b_refine, PrecisionContract::Exact),
            ("readout_exact_rows", b_exact, PrecisionContract::Exact),
            ("readout_planes_rows", b_planes, std_prec),
        ],
    );
}

#[test]
fn lane_e3_recurrent_seismic() {
    let std_prec = PrecisionContract::default_fidelity_margin();

    let mut b_proj = StagedBindings::default();
    b_proj.reprs.insert("A".into(), f16_repr());
    b_proj.reprs.insert("NW".into(), f32_repr());
    b_proj.reprs.insert("QW".into(), q4_k_repr());
    b_proj.reprs.insert("GW".into(), q4_k_repr());
    b_proj.reprs.insert("AW".into(), q4_k_repr());
    b_proj.reprs.insert("BW".into(), q4_k_repr());
    b_proj.optional_ports.insert("input_norm".into(), true);

    let mut b_gdn = StagedBindings::default();
    b_gdn.consts.insert("GROUPED".into(), ConstValue::Bool(true));
    b_gdn.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b_gdn.reprs.insert("A".into(), f16_repr());
    b_gdn.reprs.insert("RN".into(), f32_repr());

    let mut b_kda = StagedBindings::default();
    b_kda.consts.insert("GROUPED".into(), ConstValue::Bool(true));
    b_kda.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b_kda.reprs.insert("A".into(), f16_repr());
    b_kda.reprs.insert("RN".into(), f32_repr());

    verify_entries_in_file(
        "recurrent.seismic",
        &[
            ("gated_delta_project", b_proj, std_prec.clone()),
            ("gated_delta", b_gdn, std_prec.clone()),
            ("kimi_delta", b_kda, std_prec),
        ],
    );
}

#[test]
fn lane_e3_state_space_seismic() {
    let std_prec = PrecisionContract::default_fidelity_margin();

    let mut b_ssm = StagedBindings::default();
    b_ssm.reprs.insert("A".into(), f16_repr());

    let mut b_gate = StagedBindings::default();
    b_gate.reprs.insert("A".into(), f16_repr());

    verify_entries_in_file(
        "state_space.seismic",
        &[
            ("state_space", b_ssm, std_prec.clone()),
            ("state_space_gate", b_gate, std_prec),
        ],
    );
}

#[test]
fn lane_e3_short_conv_seismic() {
    let std_prec = PrecisionContract::default_fidelity_margin();

    let mut b_rows = StagedBindings::default();
    b_rows.reprs.insert("A".into(), f16_repr());

    let mut b_proj = StagedBindings::default();
    b_proj.reprs.insert("A".into(), f16_repr());
    b_proj.reprs.insert("NW".into(), f32_repr());
    b_proj.reprs.insert("BW".into(), q4_k_repr());
    b_proj.reprs.insert("CW".into(), q4_k_repr());
    b_proj.reprs.insert("XW".into(), q4_k_repr());
    b_proj.optional_ports.insert("b_scale".into(), false);
    b_proj.optional_ports.insert("c_scale".into(), false);
    b_proj.optional_ports.insert("x_scale".into(), false);

    let mut b_causal = StagedBindings::default();
    b_causal
        .consts
        .insert("ACCUMULATE".into(), ConstValue::Bool(false));
    b_causal.reprs.insert("A".into(), f16_repr());
    b_causal.reprs.insert("Y".into(), f32_repr());
    b_causal.optional_ports.insert("dynamic_taps".into(), false);

    verify_entries_in_file(
        "short_conv.seismic",
        &[
            ("short_conv_rows", b_rows, std_prec.clone()),
            ("short_conv_project", b_proj, std_prec.clone()),
            ("causal_short_conv", b_causal, std_prec),
        ],
    );
}

#[test]
fn lane_e3_state_seismic() {
    let mut b_copy = StagedBindings::default();
    b_copy.reprs.insert("A".into(), f16_repr());

    verify_entries_in_file(
        "state.seismic",
        &[("copy_rows", b_copy, PrecisionContract::Exact)],
    );
}

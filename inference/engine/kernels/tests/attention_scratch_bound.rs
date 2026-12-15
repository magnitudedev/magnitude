//! Time the scratch queries issued by planning after selection. A long
//! history and a wide head must not trigger another schedule search.

#[path = "common/formation.rs"]
mod formation;

use formation::{floor, selected_workspace};
use magnitude_kernels::entries::{
    attention_append as append, attention_kv as kv, attention_output as output,
    attention_project as project,
};
use seismic::{BackendName, Element};
use seismic_schedule::planning::providers::{ReduceAttentionPayload, TypedOpExecutionPayload};
use std::time::Duration;

#[test]
fn metal_attention_scratch_bounds_at_deepseek_v41_take_a_moment() {
    let target = floor(BackendName::Metal);
    let a = Element::bf16();
    let project = project::Spec {
        mode: project::ProjectMode::Full,
        a,
        nw: a,
        y: a,
        iy: a,
        qw: a,
        gw: a,
        kw: a,
        vw: a,
        iqw: a,
        ikw: a,
        has_input_norm: true,
        has_query_weight: true,
        has_gate_weight: false,
        has_key_weight: true,
        has_value_weight: false,
        has_indexer_query_weight: false,
        has_indexer_key_weight: false,
        has_query_scale: false,
        has_gate_scale: false,
        has_key_scale: false,
        has_value_scale: false,
        has_query_bound: false,
        has_gate_bound: false,
        has_key_bound: false,
        has_value_bound: false,
        has_query_out: true,
        has_gate_out: false,
        has_key_out: true,
        has_value_out: false,
        has_indexer_query_out: false,
        has_indexer_key_out: false,
        precision: Default::default(),
    };
    let output = output::Spec {
        a,
        ow: a,
        unrounded: false,
        has_output_scale: false,
        has_output_bound: false,
        precision: Default::default(),
    };

    // 64 heads over a single 512-column key. Adjacent trailing rotary,
    // key norm and sinks. The dense window also reads its value from K.
    let mut spent = Duration::ZERO;
    for m in [1, 4096] {
        spent += selected_workspace::<project::Entry>(
            &target,
            &project,
            "M",
            &[
                ("M", m),
                ("D", 4096),
                ("Q", 64 * 512),
                ("GR", 0),
                ("K", 512),
                ("V", 0),
                ("IQ", 0),
                ("IK", 0),
            ],
            &[("query_out", &[m, 64 * 512]), ("key_out", &[m, 512])],
        )
        .sizing_time;
        for affine in [false, true] {
            // The affine counterpart has a separate projected value.
            let (k, v) = if affine {
                (
                    Element::named("AffineK8").unwrap(),
                    Element::named("AffineV4").unwrap(),
                )
            } else {
                (a, a)
            };
            let mix = kv::Spec {
                a,
                k,
                v,
                rotary_layout: kv::RotaryLayout::Adjacent,
                rotary_placement: kv::RotaryPlacement::Trailing,
                output_rotary: true,
                stored_key_value: !affine,
                key_rounding: false,
                gate_fn: kv::GateFunction::Sigmoid,
                interleaved_gate: false,
                has_gate: false,
                has_fresh_k: true,
                has_fresh_v: affine,
                has_query_norm: false,
                has_key_norm: true,
                has_value_norm: false,
                has_sinks: true,
                has_selection: false,
                has_selected_rows: false,
                has_selected: false,
                has_history_v: affine,
                precision: Default::default(),
            };
            let append = append::Spec {
                a,
                k,
                v,
                rotary_layout: append::RotaryLayout::Adjacent,
                rotary_placement: append::RotaryPlacement::Trailing,
                stored_key_value: mix.stored_key_value,
                key_rounding: mix.key_rounding,
                has_fresh_v: mix.has_fresh_v,
                has_key_norm: mix.has_key_norm,
                has_value_norm: mix.has_value_norm,
                has_history_v: mix.has_history_v,
                precision: mix.precision.clone(),
            };
            let common = [("M", m), ("T", 4096), ("KV", 1), ("P", 32), ("S", 448)];
            let mut dims = common.to_vec();
            dims.extend([
                ("G", 64),
                ("I", 0),
                ("U", 0),
                ("R", 4096),
                ("B", 0),
                ("KS", 0),
                ("TS", 0),
            ]);
            spent += selected_workspace::<kv::Entry>(
                &target,
                &mix,
                "M",
                &dims,
                &[("out", &[m, 1, 64, 512]), ("history_k", &[4096, 1, 512])],
            )
            .sizing_time;
            spent += selected_workspace::<append::Entry>(
                &target,
                &append,
                "M",
                &common,
                &[("history_k", &[4096, 1, 512])],
            )
            .sizing_time;
        }
        spent += selected_workspace::<output::Entry>(
            &target,
            &output,
            "M",
            &[("M", m), ("D", 4096), ("Q", 64), ("W", 512)],
            &[("out", &[m, 4096]), ("gated", &[m, 64, 512])],
        )
        .sizing_time;
    }
    assert!(spent < Duration::from_secs(1), "sizing took {spent:?}");
}

#[test]
fn metal_attention_prefill_ks_admits_ragged_head_group_g33() {
    let a = Element::bf16();
    let mix = kv::Spec {
        a,
        k: a,
        v: a,
        rotary_layout: kv::RotaryLayout::HalfSplit,
        rotary_placement: kv::RotaryPlacement::Leading,
        output_rotary: false,
        stored_key_value: false,
        key_rounding: false,
        gate_fn: kv::GateFunction::Sigmoid,
        interleaved_gate: false,
        has_gate: false,
        has_fresh_k: true,
        has_fresh_v: true,
        has_query_norm: false,
        has_key_norm: false,
        has_value_norm: false,
        has_sinks: false,
        has_selection: false,
        has_selected_rows: true,
        has_selected: true,
        has_history_v: true,
        precision: Default::default(),
    };
    let workspace = selected_workspace::<kv::Entry>(
        &floor(BackendName::Metal),
        &mix,
        "M",
        &[
            ("M", 64),
            ("T", 1024),
            ("KV", 1),
            ("G", 33),
            ("P", 64),
            ("S", 0),
            ("I", 0),
            ("U", 0),
            ("R", 1024),
            ("B", 0),
            ("KS", 512),
            ("TS", 1024),
        ],
        &[
            ("out", &[64, 1, 33, 128]),
            ("selected_rows", &[64, 512]),
            ("selected", &[1024, 1, 128]),
        ],
    );
    // The committed head packing must cover all 33 heads without a
    // fractional group. Inspect the chosen launch rather than a default tile.
    let mut packs = workspace
        .program
        .artifact()
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|node| {
            let seismic_schedule::StepNode::Kernel(kernel) = node else {
                return None;
            };
            match &kernel.resolved_alternative()?.payload {
                TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(
                    plan,
                )) => Some(plan.layout.packed_g),
                _ => None,
            }
        })
        .peekable();
    assert!(packs.peek().is_some(), "no selected prefill head packing");
    for heads in packs {
        assert!(
            heads > 0 && 33 % heads == 0,
            "cannot pack G=33 into groups of {heads}"
        );
    }
}

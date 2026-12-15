//! Check the ordered CPU worker operations through their authored bodies.
//! Native packed arithmetic is qualified separately by worker-plan tests.
#[path = "common/evaluate.rs"]
mod evaluate;

use evaluate::{f32_arg, floats, portable, read_floats, u32_arg, zeros};
use magnitude_kernels::entries::{
    routed_site_accumulate as accumulate, routed_site_activate as activate,
    routed_site_inv_rms as inv_rms, routed_site_join as join, routed_site_project as project,
    routed_site_squares as squares,
};
use seismic::{Element, PrecisionContract::Exact, kernel::F32Bits};
use seismic_lang::types::DType;

#[test]
fn compact_input_preserves_parent_weight_pitch_and_k_block() {
    // A zero block origin or a one-row record would miss an offset or pitch error.
    let mut weights = vec![f32::NAN; 2 * 259];
    weights[256..259].copy_from_slice(&[3., 4., 5.]);
    weights[515..518].copy_from_slice(&[-1., 2., 0.]);
    let result = portable::<project::Entry>(
        &project::Spec {
            w: Element::f32(),
            precision: Exact,
        },
        &[("M", 2), ("K", 259), ("T", 2), ("C", 3)],
        vec![
            ("x", floats([2, 3], &[1., 2., 3., 0., 1., -1.])),
            ("weight", floats([2, 259], &weights)),
            ("k_block", u32_arg(1)),
            ("out", zeros(DType::F32, [2, 2])),
        ],
        &["out"],
    );
    assert_eq!(read_floats(&result["out"]), [26., 3., -1., 2.]);
}

#[test]
fn join_then_scale_before_optional_gate_and_situ() {
    let joined = portable::<join::Entry>(
        &join::Spec { precision: Exact },
        &[("N", 2)],
        vec![
            ("sum", floats([2], &[1., -3.])),
            ("partial", floats([2], &[2., 1.])),
        ],
        &["sum"],
    );
    let up = read_floats(&joined["sum"]);
    assert_eq!(up, [3., -2.]);
    let run = |act, has_gate, limit: Option<f32>, caps: Option<(f32, f32)>| {
        let result = portable::<activate::Entry>(
            &activate::Spec {
                act,
                has_gate,
                glu_limit: limit.map(F32Bits::from_f32),
                gate_cap: caps.map(|(g, _)| F32Bits::from_f32(g)),
                up_cap: caps.map(|(_, u)| F32Bits::from_f32(u)),
                precision: Exact,
            },
            &[("N", 2)],
            vec![
                ("gate", floats([2], &[8., -2.])),
                ("up", floats([2], &up)),
                ("gate_scale", f32_arg(0.5)),
                ("up_scale", f32_arg(2.)),
                ("out", zeros(DType::F32, [2])),
            ],
            &["out"],
        );
        read_floats(&result["out"])
    };
    use activate::UpActivation::{Gelu, Relu2, Silu};
    assert_eq!(run(Relu2, false, None, None), [36., 0.]);
    assert_eq!(run(Relu2, true, Some(2.), None), [8., 0.]);
    let negative = run(Gelu, false, None, None)[1];
    let z = 0.797_884_6_f32 * (-4.0 + 0.044715 * -64.0);
    let reference = -4.0 / (1.0 + (-2.0 * z).exp());
    assert!((negative - reference).abs() <= reference.abs() * 2e-6);
    let actual = run(Silu, true, None, Some((2., 3.)));
    for (value, (g, u)) in actual.iter().zip([(4f32, 6f32), (-1., -4.)]) {
        let expected = 2. * (g / 2.).tanh() / (1. + (-g).exp()) * (3. * (u / 3.).tanh());
        assert!((value - expected).abs() < 2e-6);
    }
}

#[test]
fn expert_norm_precedes_weighted_accumulation() {
    let result = portable::<squares::Entry>(
        &squares::Spec { precision: Exact },
        &[("N", 2)],
        vec![
            ("dots", floats([2], &[3., 4.])),
            ("sum", floats([1], &[f32::NAN])),
        ],
        &["sum"],
    );
    let partial = read_floats(&result["sum"])[0];
    assert_eq!(partial, 25.);
    let result = portable::<inv_rms::Entry>(
        &inv_rms::Spec { precision: Exact },
        &[("W", 2)],
        vec![
            ("sums", floats([2], &[partial, 35.])),
            ("inv_h", f32_arg(0.25)),
            ("eps", f32_arg(1.)),
            ("result", floats([1], &[f32::NAN])),
        ],
        &["result"],
    );
    let inv = read_floats(&result["result"])[0];
    assert_eq!(inv, 0.25);
    for (has_norm, expected) in [(false, [7., 11.]), (true, [4., -1.])] {
        let result = portable::<accumulate::Entry>(
            &accumulate::Spec {
                has_norm,
                precision: Exact,
            },
            &[("N", 2)],
            vec![
                ("dots", floats([2], &[3., 4.])),
                ("weight", f32_arg(2.)),
                ("norm", floats([2], &[2., -2.])),
                ("inv_rms", f32_arg(inv)),
                ("acc", floats([2], &[1., 3.])),
            ],
            &["acc"],
        );
        assert_eq!(read_floats(&result["acc"]), expected);
    }
}

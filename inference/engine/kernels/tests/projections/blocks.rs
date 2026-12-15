use super::*;
use magnitude_kernels::entries::{attention_output, attention_project, gated_delta_project};

/// One output allocation per segment. An omitted weight must leave that
/// segment absent. Draft history suppresses Q/gate but still produces K/V.
pub fn attention(
    device: &Device,
    m: usize,
    d: usize,
    segments: [Option<(Option<Format>, usize)>; 6],
    scaled: bool,
    history: bool,
) {
    let hidden = pattern(m * d, 17, 2.);
    let norm = pattern(d, 19, 0.25)
        .into_iter()
        .map(|v| v + 1.)
        .collect::<Vec<_>>();
    project_segments(device, &hidden, &norm, EPSILON, segments, scaled, history);
}

pub fn project_segments(
    device: &Device,
    hidden: &[f32],
    norm: &[f32],
    epsilon: f32,
    segments: [Option<(Option<Format>, usize)>; 6],
    scaled: bool,
    history: bool,
) -> Vec<Option<Tensor>> {
    let d = norm.len();
    let m = hidden.len() / d;
    let (x, slack) = normalized_at(device, hidden, norm, &(0..m as u32).collect::<Vec<_>>(), epsilon);
    let mut weights = Vec::new();
    let mut outputs = Vec::new();
    let mut dims = Vec::new();
    for (i, (name, segment)) in ["Q", "GR", "K", "V", "IQ", "IK"]
        .into_iter()
        .zip(segments)
        .enumerate()
    {
        let weight =
            segment.map(|(format, n)| Weight::new(device, format, &[n as u64, d as u64], 31 + 3 * i as u64));
        let output = segment.map(|(_, n)| {
            poison(
                device,
                if i == 5 { DType::F32 } else { DType::BF16 },
                &[m as u64, n as u64],
            )
        });
        if segment.is_none() {
            dims.push((name, 0));
        }
        weights.push(weight);
        outputs.push(output);
    }
    let [q, g, k, v, iq, ik] = std::array::from_fn(|i| weights[i].as_ref().map(|w| &w.tensor));
    let a = Element::bf16();
    let [qw, gw, kw, vw, iqw, ikw] = [q, g, k, v, iq, ik].map(|w| w.map_or(a, Tensor::element));
    let scales = [0.25, 0.375, 0.5, 0.875];
    let [qs, gs, ks, vs] = std::array::from_fn(|i| {
        (scaled && weights[i].is_some()).then(|| f32_tensor(device, &[1], &[scales[i]]))
    });
    let mode = if history {
        attention_project::ProjectMode::DraftHistoryOnly
    } else {
        attention_project::ProjectMode::Full
    };
    let spec = attention_project::Spec {
        mode,
        a,
        nw: Element::f32(),
        y: a,
        iy: Element::f32(),
        qw,
        gw,
        kw,
        vw,
        iqw,
        ikw,
        has_input_norm: true,
        has_query_weight: q.is_some(),
        has_gate_weight: g.is_some(),
        has_key_weight: k.is_some(),
        has_value_weight: v.is_some(),
        has_indexer_query_weight: iq.is_some(),
        has_indexer_key_weight: ik.is_some(),
        has_query_scale: qs.is_some(),
        has_gate_scale: gs.is_some(),
        has_key_scale: ks.is_some(),
        has_value_scale: vs.is_some(),
        has_query_bound: false,
        has_gate_bound: false,
        has_key_bound: false,
        has_value_bound: false,
        has_query_out: q.is_some(),
        has_gate_out: g.is_some(),
        has_key_out: k.is_some(),
        has_value_out: v.is_some(),
        has_indexer_query_out: iq.is_some(),
        has_indexer_key_out: ik.is_some(),
        precision: PrecisionContract::Exact,
    };
    let kernel = device
        .prepare_kernel_with_regime::<attention_project::Entry>(&spec, regime(m))
        .unwrap();
    let [qo, go, ko, vo, iqo, iko] = outputs.as_mut_slice() else {
        unreachable!()
    };
    let pending = kernel
        .enqueue_with_dims(
            &attention_project::Args {
                hidden: &f32_tensor(device, &[m as u64, d as u64], hidden),
                input_norm: Some(&f32_tensor(device, &[d as u64], norm)),
                query_weight: q,
                gate_weight: g,
                key_weight: k,
                value_weight: v,
                indexer_query_weight: iq,
                indexer_key_weight: ik,
                query_scale: qs.as_ref(),
                gate_scale: gs.as_ref(),
                key_scale: ks.as_ref(),
                value_scale: vs.as_ref(),
                query_bound: None,
                gate_bound: None,
                key_bound: None,
                value_bound: None,
                eps: epsilon,
                query_out: qo.as_mut(),
                gate_out: go.as_mut(),
                key_out: ko.as_mut(),
                value_out: vo.as_mut(),
                indexer_query_out: iqo.as_mut(),
                indexer_key_out: iko.as_mut(),
            },
            &Default::default(),
            &dims,
        )
        .unwrap();
    check_exact(pending.selections()[0].prepared());
    pending.wait().unwrap();
    for (i, (w, out)) in weights.iter().zip(&outputs).enumerate() {
        let (Some(w), Some(out)) = (w, out) else { continue };
        let dtype = if i == 5 { DType::F32 } else { DType::BF16 };
        let actual = read_floats(dtype, out);
        if i < 2 && history {
            assert!(actual.iter().all(|a| a.to_bits() == 0));
        } else {
            let expected = w
                .project(&x, &slack, 1, d, (scaled && i < 4).then(|| scales[i]))
                .into_iter()
                .map(|s| s.published(dtype))
                .collect::<Vec<_>>();
            check(&format!("attention segment {i} M={m}"), &actual, &expected);
        }
    }
    outputs
}

pub fn recurrent(device: &Device, m: usize, formats: [Option<Format>; 4], seed: u64) {
    let (h, nk, nv, w) = (512usize, 2usize, 4usize, 64usize);
    let widths = [(2 * nk + nv) * w, nv * w, nv, nv];
    let width = widths.iter().sum::<usize>();
    let weights: [Weight; 4] = std::array::from_fn(|i| {
        Weight::new(device, formats[i], &[widths[i] as u64, h as u64], seed + i as u64)
    });
    let [q, g, a, b] = &weights;
    let hidden = pattern(m * h, 11, 1.);
    let norm = pattern(h, 23, 1.);
    let (x, dx) = normalized(device, &hidden, &norm, &(0..m as u32).collect::<Vec<_>>());
    let mut out = poison(device, DType::BF16, &[m as u64, width as u64]);
    let kernel = device
        .prepare_kernel_with_regime::<gated_delta_project::Entry>(
            &gated_delta_project::Spec {
                a: Element::bf16(),
                nw: Element::f32(),
                qw: q.tensor.element(),
                gw: g.tensor.element(),
                aw: a.tensor.element(),
                bw: b.tensor.element(),
                has_input_norm: true,
                has_qkv_bound: false,
                has_gate_bound: false,
                precision: PrecisionContract::Exact,
            },
            regime(m),
        )
        .unwrap();
    let pending = kernel
        .enqueue_with_dims(
            &gated_delta_project::Args {
                hidden: &f32_tensor(device, &[m as u64, 1, h as u64], &hidden),
                input_norm: Some(&f32_tensor(device, &[h as u64], &norm)),
                qkv_weight: &q.tensor,
                gate_weight: &g.tensor,
                alpha_weight: &a.tensor,
                beta_weight: &b.tensor,
                qkv_bound: None,
                gate_bound: None,
                eps: EPSILON,
                out: &mut out,
            },
            &Default::default(),
            &[("NK", nk as u64), ("NV", nv as u64), ("W", w as u64)],
        )
        .unwrap();
    check_exact(pending.selections()[0].prepared());
    pending.wait().unwrap();
    let actual = read_bf16(&out);
    let mut start = 0;
    for (weight, n) in weights.iter().zip(widths) {
        let expected = weight
            .project(&x, &dx, 1, h, None)
            .into_iter()
            .map(|s| s.published(DType::BF16))
            .collect::<Vec<_>>();
        let segment = actual
            .chunks_exact(width)
            .flat_map(|row| row[start..start + n].iter().copied())
            .collect::<Vec<_>>();
        check(
            &format!("recurrent {formats:?} M={m} offset {start}"),
            &segment,
            &expected,
        );
        start += n;
    }
    assert_eq!(start, width);
}

pub fn output(
    device: &Device,
    format: Option<Format>,
    (m, d, q, w): (usize, usize, usize, usize),
    scale: Option<f32>,
    unrounded: bool,
) {
    let hidden = pattern(m * d, 23, 1.);
    let gated = stored(DType::BF16, &pattern(m * q * w, 37, 1.25));
    let weight = Weight::new(device, format, &[d as u64, (q * w) as u64], 113);
    let mut out = poison(device, DType::F32, &[m as u64, d as u64]);
    let output_scale = scale.map(|s| f32_tensor(device, &[1], &[s]));
    let kernel = device
        .prepare_kernel_with_regime::<attention_output::Entry>(
            &attention_output::Spec {
                unrounded,
                a: Element::bf16(),
                ow: weight.tensor.element(),
                has_output_scale: scale.is_some(),
                has_output_bound: false,
                precision: PrecisionContract::Exact,
            },
            regime(m),
        )
        .unwrap();
    let pending = kernel
        .enqueue(&attention_output::Args {
            hidden: &f32_tensor(device, &[m as u64, d as u64], &hidden),
            gated: &bf16_tensor(device, &[m as u64, q as u64, w as u64], &gated),
            output_weight: &weight.tensor,
            output_scale: output_scale.as_ref(),
            output_bound: None,
            out: &mut out,
        }, &Default::default())
        .unwrap();
    check_exact(pending.selections()[0].prepared());
    pending.wait().unwrap();
    let expected = weight
        .project(&gated, &vec![0.; gated.len()], 1, q * w, scale)
        .into_iter()
        .zip(hidden)
        .map(|(s, h)| {
            let delta = if unrounded { s } else { s.published(DType::BF16) };
            delta.residual(h)
        })
        .collect::<Vec<_>>();
    check("attention output", &read_f32(&out), &expected);
}

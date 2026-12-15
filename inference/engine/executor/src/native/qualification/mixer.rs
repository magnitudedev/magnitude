//! Non-degenerate numerical witnesses for the exact mixer specializations used
//! by the target. Each mixer exercises both `RowRegime::Decode` (`M = 1`) and
//! `RowRegime::Prefill` (`M = 32`, inside `RowRegime::Prefill`'s `17..2049`
//! served row range) with non-zero inputs, `T >= 4` history/window states, and
//! non-zero rotary/recurrence parameters so source, published state, and
//! visible output are verified independently.

use super::{Checks, dense_bytes};
use crate::experts::{PooledRecords, pooled_records};
use crate::native::{CatalogFailure, QualificationCase};
use crate::operators::compiled;
use crate::programs::decoder::bind;
use crate::{MixerProgramSlot, RecurrentForm, TargetProgramPlan};
use magnitude_kernels::entries::{
    attention_kv, gated_delta, kimi_delta, short_conv_rows, state_space, state_space_gate,
};
use seismic::kernel::{CertifiedTensor, DispatchEncoder, RowRegime, record_host_tensor_shadow};
use seismic::{Contract, Element, Tensor, float_literal};
use std::collections::HashSet;

const PREFILL_M: usize = 32;
const HISTORY_T: usize = 4;

#[derive(PartialEq, Eq, Hash)]
enum Mixer {
    Attention(attention_kv::Spec, crate::planning::RoundingArgs),
    Convolution(short_conv_rows::Spec),
    Recurrent(Delta),
    StateSpace(state_space::Spec, state_space_gate::Spec),
}

#[derive(PartialEq, Eq, Hash)]
enum Delta {
    Gated(gated_delta::Spec),
    Kimi(kimi_delta::Spec),
}

impl Mixer {
    fn new(slot: MixerProgramSlot, precision: seismic::PrecisionContract) -> Self {
        match slot {
            MixerProgramSlot::Attention(b) => Mixer::Attention(
                compiled::attention_kv_spec_from_binding(&b, precision),
                b.shape.key_rounding,
            ),
            MixerProgramSlot::ShortConv(b) => {
                Mixer::Convolution(compiled::short_conv_rows_spec(&b, precision))
            }
            MixerProgramSlot::Recurrent(b) => Mixer::Recurrent(match b.form {
                RecurrentForm::PerHead => {
                    Delta::Gated(compiled::gated_delta_spec_from_binding(&b, precision))
                }
                RecurrentForm::PerChannel { .. } => {
                    Delta::Kimi(compiled::kimi_delta_spec_from_binding(&b, precision))
                }
            }),
            MixerProgramSlot::StateSpace(b) => Mixer::StateSpace(
                bind::state_space_step_spec(&b, precision.clone()),
                bind::state_space_gate_spec(&b, precision),
            ),
        }
    }

    /// Each independent history plane, recurrent state or selected buffer
    /// occupies one pool for the lifetime of this numerical check.
    fn pool_count(&self) -> u64 {
        let planes = |element: Element| if element.dtype().is_some() { 1 } else { 2 };
        match self {
            Self::Attention(spec, _) => {
                planes(spec.k)
                    + if spec.has_history_v { planes(spec.v) } else { 0 }
                    + u64::from(spec.has_selected)
            }
            Self::Recurrent(_) | Self::StateSpace(..) => 3,
            Self::Convolution(_) => 1,
        }
    }
}

pub(super) fn pool_count(plan: &TargetProgramPlan) -> u64 {
    plan.blocks()
        .iter()
        .map(|block| Mixer::new(block.mixer(), seismic::PrecisionContract::Exact).pool_count())
        .max()
        .unwrap_or(0)
}

pub(super) fn qualify_mixers(
    check: &Checks<'_>,
    plan: &TargetProgramPlan,
    cases: &mut Vec<QualificationCase>,
    observe: &mut impl FnMut(Result<(), CatalogFailure>) -> Result<(), CatalogFailure>,
) -> Result<(), CatalogFailure> {
    let mut tested = HashSet::new();
    for block in plan.blocks() {
        let precision = check.catalog.precision().clone();
        let mixer = Mixer::new(block.mixer(), precision);
        if tested.contains(&mixer) {
            continue;
        }
        let case = match &mixer {
            Mixer::Attention(spec, rounding) => {
                observe(attention(check, spec, *rounding))?;
                QualificationCase::TargetAttention
            }
            Mixer::Convolution(spec) => {
                observe(short_conv(check, spec))?;
                QualificationCase::TargetShortConv
            }
            Mixer::Recurrent(spec) => {
                observe(recurrence(check, spec))?;
                QualificationCase::TargetRecurrent
            }
            Mixer::StateSpace(step, gate) => {
                observe(state_space(check, step, gate))?;
                QualificationCase::TargetStateSpace
            }
        };
        tested.insert(mixer);
        if !cases.contains(&case) {
            cases.push(case);
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn qualify_recurrent_mixers_for_test(
    check: &Checks<'_>,
) -> Result<(), CatalogFailure> {
    let precision = check.catalog.precision().clone();
    recurrence(
        check,
        &Delta::Gated(gated_delta::Spec {
            a: Element::bf16(),
            rn: Element::f32(),
            gate_fn: gated_delta::GateFunction::Silu,
            grouped: false,
            precision: precision.clone(),
        }),
    )?;
    recurrence(
        check,
        &Delta::Kimi(kimi_delta::Spec {
            a: Element::bf16(),
            rn: Element::f32(),
            gate_fn: kimi_delta::GateFunction::Sigmoid,
            grouped: false,
            precision,
        }),
    )
}

fn round_elem(a: Element, x: f32) -> f32 {
    float_literal(a.dtype().expect("dense float element"), f64::from(x)).to_f64() as f32
}

fn tol_for(element: Element) -> f32 {
    if element == Element::f32() {
        1e-3
    } else if element == Element::f16() {
        2e-2
    } else {
        5e-2
    }
}

fn expect_close(
    check: &Checks<'_>,
    entry: &'static str,
    tensor: &Tensor,
    expected: &[f32],
    tol: f32,
) -> Result<(), CatalogFailure> {
    #[cfg(test)]
    if check.audit.is_some() {
        return Ok(());
    }
    let raw = tensor.read_to_host().map_err(|e| check.error(entry, e))?;
    let got = tensor
        .element()
        .decode_host(tensor.extents(), &raw)
        .ok_or_else(|| {
            check.error(
                entry,
                format!("cannot decode {} {:?}", tensor.element().name(), tensor.extents()),
            )
        })?;
    if got.len() != expected.len() {
        check.comparison_failed.set(true);
        return Err(check.error(
            entry,
            format!("decoded {} values, expected {}", got.len(), expected.len()),
        ));
    }
    for (idx, (&g, &e)) in got.iter().zip(expected).enumerate() {
        let e = f64::from(e);
        let diff = (g - e).abs();
        let limit = f64::from(tol) * (1.0 + e.abs());
        if !g.is_finite() || diff > limit {
            check.comparison_failed.set(true);
            return Err(check.error(
                entry,
                format!(
                    "{} {:?} elem {idx} was {g}, expected {e} (diff {diff} > limit {limit})",
                    tensor.element().name(),
                    tensor.extents()
                ),
            ));
        }
    }
    Ok(())
}

fn ranges(check: &Checks<'_>, shape: &[u64], ends: &[u32]) -> Result<Tensor, CatalogFailure> {
    let bytes: Vec<u8> = ends
        .iter()
        .flat_map(|&end| (u64::from(end) << 32).to_le_bytes())
        .collect();
    let tensor = Tensor::from_host(check.charges, Element::u64(), shape, &bytes)
        .map_err(|e| check.error("mixer range", e))?;
    record_host_tensor_shadow(&tensor, &bytes);
    Ok(tensor)
}

fn slabs(
    check: &Checks<'_>,
    element: Element,
    shape: &[u64],
    count: u64,
) -> Result<PooledRecords, CatalogFailure> {
    pooled_records(
        check.charges,
        Contract::DeviceOnly,
        element,
        shape,
        count,
        count,
    )
    .map_err(|e| check.error("mixer slab", e))
}

struct Advance {
    segments: Tensor,
    stop: Tensor,
    previous_bank: Tensor,
    previous_tape: Tensor,
    following_bank: Tensor,
}

impl Advance {
    fn rows(check: &Checks<'_>, rows: u32, previous_tape: u32) -> Result<Self, CatalogFailure> {
        Ok(Self {
            segments: ranges(check, &[1], &[rows])?,
            stop: check.words(&[1], &[rows])?,
            previous_bank: check.words(&[1], &[0])?,
            previous_tape: check.words(&[1], &[previous_tape])?,
            following_bank: check.words(&[1], &[1])?,
        })
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn short_conv_case(
    check: &Checks<'_>,
    spec: &short_conv_rows::Spec,
    rows: usize,
) -> Result<(), CatalogFailure> {
    const CH: usize = 4;
    const C: usize = 4;
    const T: usize = HISTORY_T;
    let step = Advance::rows(check, rows as u32, 0)?;
    let win_len = C - 1 + T;
    let mut window = slabs(check, Element::f32(), &[win_len as u64, CH as u64], 2)?;
    let mut init_win = vec![0.0f32; win_len * CH];
    for tap in 0..(C - 1) {
        for ch in 0..CH {
            init_win[tap * CH + ch] = ((tap + 1) as f32) * 0.5 - (ch as f32) * 0.25;
        }
    }
    window.views[0]
        .write_from_host(&dense_bytes(Element::f32(), &init_win))
        .map_err(|e| check.error("short_conv_rows", e))?;
    let mut proj = vec![0.0f32; rows * 2 * CH];
    for r in 0..rows {
        for ch in 0..CH {
            proj[r * 2 * CH + ch] = ((r % 5) as f32 - 2.0) * 0.5 + (ch as f32) * 0.25;
            proj[r * 2 * CH + CH + ch] = 0.5 + ((r + ch) % 3) as f32 * 0.25;
        }
    }
    let mut conv = vec![0.0f32; CH * C];
    for ch in 0..CH {
        for tap in 0..C {
            conv[ch * C + tap] = if (ch + tap) % 2 == 0 { 0.5 } else { -0.25 };
        }
    }
    let mut out = check.zeros(spec.a, &[rows as u64, CH as u64])?;
    let scan_visits = seismic::measure::pricing::RecurrentScanVisits(
        std::sync::Arc::from([rows as u64]),
    );
    check.run_with_scan_visits::<short_conv_rows::Entry>(
        spec,
        &short_conv_rows::Args {
            projection: &check.tensor(Element::f32(), &[rows as u64, (2 * CH) as u64], &proj)?,
            convolution: &check.tensor(Element::f32(), &[CH as u64, C as u64], &conv)?,
            segments: CertifiedTensor::host(&step.segments),
            stop: CertifiedTensor::host(&step.stop),
            previous_bank: CertifiedTensor::host(&step.previous_bank),
            previous_tape: CertifiedTensor::host(&step.previous_tape),
            following_bank: CertifiedTensor::host(&step.following_bank),
            window: &mut window.records,
            slab_banks: 1,
            out: &mut out,
        },
        &[("T", T as u64)],
        &scan_visits,
    )?;
    let mut expected_out = vec![0.0f32; rows * CH];
    for r in 0..rows {
        for ch in 0..CH {
            let mut sum = 0.0f32;
            for tap in 0..C {
                let value = if r + tap < C - 1 {
                    init_win[(r + tap) * CH + ch]
                } else {
                    proj[(r + tap - (C - 1)) * 2 * CH + ch]
                };
                sum += conv[ch * C + tap] * value;
            }
            expected_out[r * CH + ch] = round_elem(spec.a, proj[r * 2 * CH + CH + ch] * sum);
        }
    }
    let mut expected_win = vec![0.0f32; win_len * CH];
    for tap in 0..(C - 1) {
        for ch in 0..CH {
            expected_win[tap * CH + ch] = if rows + tap < C - 1 {
                init_win[(rows + tap) * CH + ch]
            } else {
                proj[(rows + tap - (C - 1)) * 2 * CH + ch]
            };
        }
    }
    expect_close(check, "short_conv_rows", &out, &expected_out, tol_for(spec.a))?;
    expect_close(check, "short_conv_rows", &window.views[0], &init_win, 1e-5)?;
    expect_close(check, "short_conv_rows", &window.views[1], &expected_win, 1e-5)
}

fn short_conv(check: &Checks<'_>, spec: &short_conv_rows::Spec) -> Result<(), CatalogFailure> {
    short_conv_case(
        &Checks {
            regime: RowRegime::Decode,
            ..*check
        },
        spec,
        1,
    )?;
    short_conv_case(
        &Checks {
            regime: RowRegime::Prefill,
            ..*check
        },
        spec,
        PREFILL_M,
    )
}

fn recurrence_case(
    check: &Checks<'_>,
    kind: &Delta,
    rows: usize,
) -> Result<(), CatalogFailure> {
    const W: usize = 32;
    const C: usize = 2;
    const T: usize = HISTORY_T;
    let (entry, a, rn, projection_width, tape_width, is_sigmoid) = match kind {
        Delta::Gated(spec) => (
            "gated_delta",
            spec.a,
            spec.rn,
            130usize,
            65u64,
            matches!(spec.gate_fn, gated_delta::GateFunction::Sigmoid),
        ),
        Delta::Kimi(spec) => (
            "kimi_delta",
            spec.a,
            spec.rn,
            96usize,
            96u64,
            matches!(spec.gate_fn, kimi_delta::GateFunction::Sigmoid),
        ),
    };
    let step = Advance::rows(check, rows as u32, 1)?;
    let mut projected = vec![0.0f32; rows * projection_width];
    for r in 0..rows {
        let base = r * projection_width;
        for c in 0..W {
            let phase = ((r + c) % 4) as f32;
            projected[base + c] = 0.25 * (phase - 1.0); // q
            projected[base + W + c] = 0.25 * (((r * 3 + c) % 4) as f32 - 1.5); // k
            projected[base + 2 * W + c] = 0.5 + 0.125 * (phase - 1.0); // v
        }
        if matches!(kind, Delta::Gated(_)) {
            for c in 0..W {
                projected[base + 3 * W + c] = 0.5 + 0.125 * ((r + c) % 3) as f32; // z gate
            }
            projected[base + 4 * W] = 0.25 + 0.0625 * (r as f32); // alpha
            projected[base + 4 * W + 1] = 0.5 - 0.0625 * (r as f32); // beta
        }
    }
    let projected: Vec<f32> = projected.into_iter().map(|v| round_elem(a, v)).collect();
    let projection = check.tensor(a, &[rows as u64, projection_width as u64], &projected)?;
    let mut conv = vec![0.0f32; 96 * C];
    for ch in 0..96 {
        conv[ch * C] = 0.5;
        conv[ch * C + 1] = 1.0;
    }
    let convolution = check.tensor(Element::f32(), &[96, C as u64], &conv)?;
    let rate_val = -0.25f32;
    let rate = check.tensor(Element::f32(), &[1], &[rate_val])?;
    let norm_vals: Vec<f32> = (0..W).map(|c| round_elem(rn, 0.75 + 0.25 * ((c % 3) as f32))).collect();
    let norm = check.tensor(rn, &[W as u64], &norm_vals)?;

    let win_rows = C - 1 + T;
    let mut window = slabs(check, a, &[win_rows as u64, 96], 2)?;
    let mut init_win = vec![0.0f32; win_rows * 96];
    for ch in 0..96 {
        init_win[96 + ch] = round_elem(a, 0.25 * (((ch % 5) as f32) - 2.0));
    }
    window.views[0]
        .write_from_host(&dense_bytes(a, &init_win))
        .map_err(|e| check.error(entry, e))?;

    let mut tape = slabs(check, Element::f32(), &[T as u64, tape_width], 2)?;
    let mut init_tape = vec![0.0f32; T * tape_width as usize];
    init_tape[1] = 1.5;
    init_tape[W + 1] = 0.5;
    for d in &mut init_tape[2 * W..tape_width as usize] {
        *d = 0.875;
    }
    tape.views[0]
        .write_from_host(&dense_bytes(Element::f32(), &init_tape))
        .map_err(|e| check.error(entry, e))?;

    let mut delta = slabs(check, Element::f32(), &[1, W as u64, W as u64], 2)?;
    let mut initial = [0.0f32; W * W];
    for i in 0..W {
        initial[i * W + i] = 0.5 + 0.125 * ((i % 4) as f32);
    }
    delta.views[0]
        .write_from_host(&dense_bytes(Element::f32(), &initial))
        .map_err(|e| check.error(entry, e))?;

    let mut out = check.zeros(a, &[rows as u64, 1, W as u64])?;
    let time_bias_val = 0.5f32;
    let kimi_beta_vals: Vec<f32> = (0..rows).map(|r| round_elem(a, 0.5 - 0.0625 * (r as f32))).collect();
    let kimi_gate_vals: Vec<f32> = (0..rows * W)
        .map(|i| round_elem(a, 0.5 + 0.125 * ((i % 3) as f32)))
        .collect();
    let kimi_decay_vals: Vec<f32> = (0..rows * W)
        .map(|i| round_elem(a, 0.25 + 0.0625 * ((i % 4) as f32)))
        .collect();
    let decay_lower = -0.5f32;
    let norm_eps = 1e-5f32;
    let eps = 1e-5f32;
    let dims = &[("NK", 1)];
    let scan_visits = seismic::measure::pricing::RecurrentScanVisits::from_split_segments(
        &[[0, rows as i32]],
        &[1],
        &[rows as i32],
    )
    .map_err(|e| check.error(entry, e))?;
    match kind {
        Delta::Gated(spec) => check.run_with_scan_visits::<gated_delta::Entry>(
            spec,
            &gated_delta::Args {
                projection: &projection,
                convolution: &convolution,
                rate: &rate,
                time_bias: &check.tensor(Element::f32(), &[1], &[time_bias_val])?,
                recurrent_norm: &norm,
                segments: CertifiedTensor::host(&step.segments),
                stop: CertifiedTensor::host(&step.stop),
                previous_bank: CertifiedTensor::host(&step.previous_bank),
                previous_tape: CertifiedTensor::host(&step.previous_tape),
                following_bank: CertifiedTensor::host(&step.following_bank),
                window: &mut window.records,
                delta: &mut delta.records,
                tape: &mut tape.records,
                norm_eps,
                eps,
                slab_banks: 1,
                out: &mut out,
            },
            dims,
            &scan_visits,
        )?,
        Delta::Kimi(spec) => check.run_with_scan_visits::<kimi_delta::Entry>(
            spec,
            &kimi_delta::Args {
                projection: &projection,
                beta: &check.tensor(a, &[rows as u64, 1], &kimi_beta_vals)?,
                gate: &check.tensor(a, &[rows as u64, 1, W as u64], &kimi_gate_vals)?,
                decay: &check.tensor(a, &[rows as u64, 1, W as u64], &kimi_decay_vals)?,
                convolution: &convolution,
                rate: &rate,
                time_bias: &check.tensor(Element::f32(), &[1, W as u64], &[time_bias_val; W])?,
                recurrent_norm: &norm,
                segments: CertifiedTensor::host(&step.segments),
                stop: CertifiedTensor::host(&step.stop),
                previous_bank: CertifiedTensor::host(&step.previous_bank),
                previous_tape: CertifiedTensor::host(&step.previous_tape),
                following_bank: CertifiedTensor::host(&step.following_bank),
                window: &mut window.records,
                delta: &mut delta.records,
                tape: &mut tape.records,
                norm_eps,
                eps,
                decay_lower,
                slab_banks: 1,
                out: &mut out,
            },
            dims,
            &scan_visits,
        )?,
    }

    // Reference f32 evaluation matching `recurrent.seismic` exactly.
    let mut convolved = vec![0.0f32; rows * 96];
    for r in 0..rows {
        for ch in 0..96 {
            let mut sum = 0.0f32;
            for tap in 0..C {
                let raw = if r + tap < C - 1 {
                    init_win[(1 + r + tap) * 96 + ch]
                } else {
                    projected[(r + tap - (C - 1)) * projection_width + ch]
                };
                sum += conv[ch * C + tap] * raw;
            }
            convolved[r * 96 + ch] = silu(sum);
        }
    }
    let mut s = initial;
    // Replay 1 tape entry: S[v, k] = d[k] * S[v, k] + u[v] * k[k] (row = value, col = key).
    for k in 0..W {
        let dk = match kind {
            Delta::Gated(_) => init_tape[2 * W],
            Delta::Kimi(_) => init_tape[2 * W + k],
        };
        let kk = init_tape[W + k];
        for v in 0..W {
            s[v * W + k] = dk * s[v * W + k] + init_tape[v] * kk;
        }
    }
    let mut expected_out = vec![0.0f32; rows * W];
    for r in 0..rows {
        let q_raw = &convolved[r * 96..r * 96 + W];
        let k_raw = &convolved[r * 96 + W..r * 96 + 2 * W];
        let v_vec = &convolved[r * 96 + 2 * W..r * 96 + 3 * W];
        let q_inv = (q_raw.iter().map(|x| x * x).sum::<f32>() + norm_eps).sqrt().recip()
            * (W as f32).sqrt().recip();
        let k_inv = (k_raw.iter().map(|x| x * x).sum::<f32>() + norm_eps).sqrt().recip();
        let mut q = [0.0f32; W];
        let mut k = [0.0f32; W];
        for c in 0..W {
            q[c] = q_raw[c] * q_inv;
            k[c] = k_raw[c] * k_inv;
        }
        let (b, d_vec) = match kind {
            Delta::Gated(_) => {
                let alpha = projected[r * projection_width + 4 * W];
                let b_in = projected[r * projection_width + 4 * W + 1];
                let d = (rate_val * softplus(alpha + time_bias_val)).exp();
                (sigmoid(b_in), [d; W])
            }
            Delta::Kimi(_) => {
                let mut d = [0.0f32; W];
                for c in 0..W {
                    let shifted = kimi_decay_vals[r * W + c] + time_bias_val;
                    d[c] = (decay_lower / (1.0 + (rate_val * shifted).exp())).exp();
                }
                (sigmoid(kimi_beta_vals[r]), d)
            }
        };
        for vi in 0..W {
            for ki in 0..W {
                s[vi * W + ki] *= d_vec[ki];
            }
        }
        let mut pred = [0.0f32; W];
        for vi in 0..W {
            let mut acc = 0.0f32;
            for ki in 0..W {
                acc += s[vi * W + ki] * k[ki];
            }
            pred[vi] = acc;
        }
        let mut u = [0.0f32; W];
        for vi in 0..W {
            u[vi] = b * (v_vec[vi] - pred[vi]);
        }
        for vi in 0..W {
            for ki in 0..W {
                s[vi * W + ki] += u[vi] * k[ki];
            }
        }
        let mut y = [0.0f32; W];
        for vi in 0..W {
            let mut acc = 0.0f32;
            for ki in 0..W {
                acc += s[vi * W + ki] * q[ki];
            }
            y[vi] = round_elem(a, acc);
        }
        let rms_inv = (y.iter().map(|v| v * v).sum::<f32>() / (W as f32) + eps)
            .sqrt()
            .recip();
        for c in 0..W {
            let n = round_elem(a, y[c] * rms_inv * norm_vals[c]);
            let z = match kind {
                Delta::Gated(_) => projected[r * projection_width + 3 * W + c],
                Delta::Kimi(_) => kimi_gate_vals[r * W + c],
            };
            let g = round_elem(a, if is_sigmoid { sigmoid(z) } else { silu(z) });
            expected_out[r * W + c] = round_elem(a, n * g);
        }
    }
    assert!(
        expected_out.iter().any(|&v| v.abs() > 1e-3),
        "{entry} reference output must be non-degenerate"
    );
    expect_close(check, entry, &out, &expected_out, tol_for(a))?;
    expect_close(check, entry, &delta.views[0], &initial, 1e-5)?;
    expect_close(check, entry, &delta.views[1], &s, 2e-2)?;
    let mut expected_win = vec![0.0f32; win_rows * 96];
    for ch in 0..96 {
        expected_win[ch] = projected[(rows - 1) * projection_width + ch];
    }
    expect_close(check, entry, &window.views[1], &expected_win, tol_for(a))
}

fn recurrence(check: &Checks<'_>, kind: &Delta) -> Result<(), CatalogFailure> {
    recurrence_case(
        &Checks {
            regime: RowRegime::Decode,
            ..*check
        },
        kind,
        1,
    )?;
    recurrence_case(
        &Checks {
            regime: RowRegime::Prefill,
            ..*check
        },
        kind,
        PREFILL_M,
    )
}

fn state_space_case(
    check: &Checks<'_>,
    spec: &state_space::Spec,
    gate: &state_space_gate::Spec,
    rows: usize,
) -> Result<(), CatalogFailure> {
    const N: usize = 32;
    const C: usize = 2;
    const T: usize = HISTORY_T;
    const CONV_CH: usize = 1 + 2 * N; // 65
    const PROJ_W: usize = 2 + 2 * N + 1; // 67
    let step = Advance::rows(check, rows as u32, 0)?;
    let win_rows = C - 1 + T;
    let mut window = slabs(check, spec.a, &[win_rows as u64, CONV_CH as u64], 2)?;
    let mut init_win = vec![0.0f32; win_rows * CONV_CH];
    for ch in 0..CONV_CH {
        init_win[ch] = round_elem(spec.a, 0.25 * ((ch % 3) as f32));
    }
    window.views[0]
        .write_from_host(&dense_bytes(spec.a, &init_win))
        .map_err(|e| check.error("state_space", e))?;
    let mut tape = slabs(check, Element::f32(), &[T as u64, 34], 2)?;
    let mut state = slabs(check, Element::f32(), &[1, 1, N as u64], 2)?;
    let mut init_state = [0.0f32; N];
    for i in 0..N {
        init_state[i] = 0.25 * ((i % 4) as f32 + 1.0);
    }
    state.views[0]
        .write_from_host(&dense_bytes(Element::f32(), &init_state))
        .map_err(|e| check.error("state_space", e))?;

    let mut projection = vec![0.0f32; rows * PROJ_W];
    for r in 0..rows {
        let base = r * PROJ_W;
        projection[base + 1] = 0.5 + 0.125 * ((r % 4) as f32); // x
        for n in 0..N {
            projection[base + 2 + n] = 0.25 * (((r + n) % 4) as f32 + 1.0); // B
            projection[base + 2 + N + n] = 0.25 * (((r + 2 * n) % 3) as f32 + 1.0); // C
        }
        projection[base + 66] = 0.5 - 0.0625 * (r as f32); // dt_in
    }
    let projection: Vec<f32> = projection.into_iter().map(|v| round_elem(spec.a, v)).collect();
    let mut convolution = vec![0.0f32; CONV_CH * C];
    for ch in 0..CONV_CH {
        convolution[ch * C] = 0.25;
        convolution[ch * C + 1] = 0.75;
    }
    let conv_bias = [0.25f32; CONV_CH];
    let rate_val = -0.5f32;
    let time_bias_val = 0.5f32;
    let skip_val = 1.5f32;
    let mut out = check.zeros(spec.a, &[rows as u64, 1, 1])?;
    let scan_visits = seismic::measure::pricing::RecurrentScanVisits::from_split_segments(
        &[[0, rows as i32]],
        &[0],
        &[rows as i32],
    )
    .map_err(|e| check.error("state_space", e))?;
    check.run_with_scan_visits::<state_space::Entry>(
        spec,
        &state_space::Args {
            projection: &check.tensor(spec.a, &[rows as u64, PROJ_W as u64], &projection)?,
            convolution: &check.tensor(Element::f32(), &[CONV_CH as u64, C as u64], &convolution)?,
            convolution_bias: &check.tensor(Element::f32(), &[CONV_CH as u64], &conv_bias)?,
            rate: &check.tensor(Element::f32(), &[1], &[rate_val])?,
            time_bias: &check.tensor(Element::f32(), &[1], &[time_bias_val])?,
            skip: &check.tensor(Element::f32(), &[1], &[skip_val])?,
            segments: CertifiedTensor::host(&step.segments),
            stop: CertifiedTensor::host(&step.stop),
            previous_bank: CertifiedTensor::host(&step.previous_bank),
            previous_tape: CertifiedTensor::host(&step.previous_tape),
            following_bank: CertifiedTensor::host(&step.following_bank),
            window: &mut window.records,
            state: &mut state.records,
            tape: &mut tape.records,
            slab_banks: 1,
            out: &mut out,
        },
        &[("G", 1)],
        &scan_visits,
    )?;
    let mut s = init_state;
    let mut expected_out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut conv_row = [0.0f32; CONV_CH];
        for ch in 0..CONV_CH {
            let mut sum = 0.0f32;
            for tap in 0..C {
                let raw = if r + tap < C - 1 {
                    init_win[(r + tap) * CONV_CH + ch]
                } else {
                    projection[(r + tap - (C - 1)) * PROJ_W + 1 + ch]
                };
                sum += convolution[ch * C + tap] * raw;
            }
            conv_row[ch] = silu(sum + conv_bias[ch]);
        }
        let dt = softplus(projection[r * PROJ_W + 66] + time_bias_val);
        let decay = (rate_val * dt).exp();
        let x = conv_row[0];
        let mut y = skip_val * x;
        for n in 0..N {
            let b = conv_row[1 + n];
            let c = conv_row[1 + N + n];
            s[n] = decay * s[n] + dt * x * b;
            y += s[n] * c;
        }
        expected_out[r] = round_elem(spec.a, y);
    }
    expect_close(check, "state_space", &out, &expected_out, tol_for(spec.a))?;
    expect_close(check, "state_space", &state.views[0], &init_state, 1e-5)?;
    expect_close(check, "state_space", &state.views[1], &s, 2e-2)?;

    // Multi-column `state_space_gate` (`G = 2, U = 1, P = 4` -> 8 columns).
    let mixed_vals: Vec<f32> = (0..rows * 2 * 4)
        .map(|i| round_elem(gate.a, if i % 2 == 0 { 1.0 } else { -1.0 } * (1.0 + (i % 4) as f32 * 0.5)))
        .collect();
    let gate_proj_vals: Vec<f32> = (0..rows * 8)
        .map(|i| round_elem(gate.a, 0.5 + ((i % 4) as f32) * 0.25))
        .collect();
    let norm_vals = [1.0f32, 1.5, 2.0, 2.5, 0.5, 1.0, 1.5, 2.0];
    let mut gated = check.zeros(gate.a, &[rows as u64, 2, 4])?;
    check.run::<state_space_gate::Entry>(
        gate,
        &state_space_gate::Args {
            mixed: &check.tensor(gate.a, &[rows as u64, 2, 4], &mixed_vals)?,
            projection: &check.tensor(gate.a, &[rows as u64, 8], &gate_proj_vals)?,
            state_norm: &check.tensor(Element::f32(), &[2, 1, 4], &norm_vals)?,
            eps: 1e-5,
            out: &mut gated,
        },
        &[],
    )?;
    let mut expected_gated = vec![0.0f32; rows * 8];
    for r in 0..rows {
        for g in 0..2 {
            let mut vals = [0.0f32; 4];
            let mut sq = 0.0f32;
            for p in 0..4 {
                let idx = r * 8 + g * 4 + p;
                let v = mixed_vals[idx] * silu(gate_proj_vals[idx]);
                vals[p] = v;
                sq += v * v;
            }
            let inv = (sq / 4.0 + 1e-5).sqrt().recip();
            for p in 0..4 {
                expected_gated[r * 8 + g * 4 + p] = round_elem(gate.a, vals[p] * inv * norm_vals[g * 4 + p]);
            }
        }
    }
    expect_close(check, "state_space_gate", &gated, &expected_gated, tol_for(gate.a))
}

fn state_space(
    check: &Checks<'_>,
    spec: &state_space::Spec,
    gate: &state_space_gate::Spec,
) -> Result<(), CatalogFailure> {
    state_space_case(
        &Checks {
            regime: RowRegime::Decode,
            ..*check
        },
        spec,
        gate,
        1,
    )?;
    state_space_case(
        &Checks {
            regime: RowRegime::Prefill,
            ..*check
        },
        spec,
        gate,
        PREFILL_M,
    )
}

enum History {
    Dense(PooledRecords),
    Affine {
        codes: PooledRecords,
        coeffs: PooledRecords,
    },
}

impl History {
    // Populate `T` distinct historical rows so softmax weights and value mixing
    // are genuinely non-uniform across history positions.
    fn new(
        check: &Checks<'_>,
        element: Element,
        rows: usize,
        base: f32,
    ) -> Result<(Self, Vec<f32>), CatalogFailure> {
        const W: usize = 32;
        if element.dtype().is_some() {
            let mut values = Vec::with_capacity(rows * W);
            let mut data = slabs(check, element, &[1, W as u64], rows as u64)?;
            for t in 0..rows {
                let mut row_vals = [0.0f32; W];
                for c in 0..W {
                    let sign = if (t + c) % 2 == 0 { 1.0 } else { -1.0 };
                    row_vals[c] = round_elem(
                        element,
                        sign * (base + 0.25 * (t as f32) + 0.0625 * ((c % 4) as f32)),
                    );
                }
                data.views[t]
                    .write_from_host(&dense_bytes(element, &row_vals))
                    .map_err(|e| check.error("attention_kv", e))?;
                values.extend_from_slice(&row_vals);
            }
            return Ok((Self::Dense(data), values));
        }
        let planes = element.multi_plane_projection().ok_or_else(|| {
            check.error(
                "attention_kv",
                format!("unsupported history {}", element.name()),
            )
        })?;
        let mut all_values = Vec::with_capacity(rows * W);
        let mut encoded_rows: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(rows);
        let mut words_per_row = 0usize;
        for t in 0..rows {
            let row_base = base + (t as f32) * 0.5;
            let row_vals: Vec<f32> = (0..W)
                .map(|c| match c % 4 {
                    0 => row_base,
                    1 => row_base + 1.0,
                    2 => row_base + 2.0,
                    _ => row_base + (planes.max_code.min(7) as f32),
                })
                .collect();
            let (words, coefficients) = planes
                .encode_slice(&row_vals)
                .map_err(|e| check.error("attention_kv", e))?;
            words_per_row = words.len();
            let word_bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            encoded_rows.push((word_bytes, coefficients));
            all_values.extend_from_slice(&row_vals);
        }
        let n = planes
            .coeffs_last_extent(W as u64)
            .map_err(|e| check.error("attention_kv", e))?;
        let mut codes = slabs(
            check,
            Element::dense(planes.word_dtype),
            &[1, words_per_row as u64],
            rows as u64,
        )?;
        let mut coeffs = slabs(
            check,
            Element::dense(planes.coeff_dtype),
            &[1, n],
            rows as u64,
        )?;
        for (t, (word_bytes, coeff_bytes)) in encoded_rows.iter().enumerate() {
            codes.views[t]
                .write_from_host(word_bytes)
                .map_err(|e| check.error("attention_kv", e))?;
            coeffs.views[t]
                .write_from_host(coeff_bytes)
                .map_err(|e| check.error("attention_kv", e))?;
        }
        Ok((Self::Affine { codes, coeffs }, all_values))
    }

    fn encode<'a>(&'a self, enc: &mut DispatchEncoder<'a>, name: &'static str) {
        match self {
            Self::Dense(data) => enc.push_tensor(name, &data.records, true),
            Self::Affine { codes, coeffs } => {
                enc.push_kv_planes(name, &codes.records, &coeffs.records, true)
            }
        }
    }
}

fn apply_rotary_ref(
    vec: &[f32; 32],
    coord: [i32; 4],
    components: &[u32; 8],
    frequencies: &[f32; 8],
    amplitudes: &[f32; 8],
    layout: attention_kv::RotaryLayout,
    placement: attention_kv::RotaryPlacement,
    dir: f32,
) -> [f32; 32] {
    let mut out = *vec;
    let base = match placement {
        attention_kv::RotaryPlacement::Leading => 0usize,
        attention_kv::RotaryPlacement::Trailing => 16usize,
    };
    for p in 0..8 {
        let theta = dir * (coord[components[p] as usize] as f32) * frequencies[p];
        let c = theta.cos() * amplitudes[p];
        let s = theta.sin() * amplitudes[p];
        let (i0, i1) = match layout {
            attention_kv::RotaryLayout::HalfSplit => (base + p, base + p + 8),
            attention_kv::RotaryLayout::Adjacent => (base + 2 * p, base + 2 * p + 1),
        };
        let x0 = vec[i0];
        let x1 = vec[i1];
        out[i0] = x0 * c - x1 * s;
        out[i1] = x0 * s + x1 * c;
    }
    out
}

fn attention_case(
    check: &Checks<'_>,
    spec: &attention_kv::Spec,
    rounding: crate::planning::RoundingArgs,
    rows: usize,
) -> Result<(), CatalogFailure> {
    const W: usize = 32;
    const T: usize = HISTORY_T;
    let a = spec.a;
    let extra = if spec.interleaved_gate { W } else { 0 };
    let mut q_vals = vec![0.0f32; rows * (W + extra)];
    for r in 0..rows {
        let row_off = r * (W + extra);
        for c in 0..W {
            q_vals[row_off + c] =
                round_elem(a, 0.25 * ((((r + c) % 5) as f32) - 2.0) + 0.125);
        }
        if spec.interleaved_gate {
            for c in 0..W {
                q_vals[row_off + W + c] = round_elem(a, 0.5 + 0.125 * ((r + c) % 3) as f32);
            }
        }
    }
    let q = check.tensor(a, &[rows as u64, 1, 1, (W + extra) as u64], &q_vals)?;
    let gate_vals: Vec<f32> = (0..rows * W)
        .map(|i| round_elem(a, 0.5 + 0.125 * ((i % 3) as f32)))
        .collect();
    let gate = spec
        .has_gate
        .then(|| check.tensor(a, &[rows as u64, 1, 1, W as u64], &gate_vals))
        .transpose()?;
    let fresh_k_vals: Vec<f32> = (0..rows * W)
        .map(|i| round_elem(a, 0.25 * (((i % 4) as f32) - 1.5)))
        .collect();
    let fresh_k = spec
        .has_fresh_k
        .then(|| check.tensor(a, &[rows as u64, 1, W as u64], &fresh_k_vals))
        .transpose()?;
    let fresh_v = spec
        .has_fresh_v
        .then(|| check.tensor(a, &[rows as u64, 1, W as u64], &fresh_k_vals))
        .transpose()?;
    let norm_vals = [1.0f32; W];
    let norm = check.tensor(Element::f32(), &[W as u64], &norm_vals)?;
    let sink_val = 0.25f32;
    let sinks = spec
        .has_sinks
        .then(|| check.tensor(Element::f32(), &[1, 1], &[sink_val]))
        .transpose()?;
    let comp_vals = [0u32; 8];
    let components = check.words(&[8], &comp_vals)?;
    let freq_vals: [f32; 8] = std::array::from_fn(|p| 0.125 * ((p + 1) as f32));
    let frequencies = check.tensor(Element::f32(), &[8], &freq_vals)?;
    let amp_vals = [1.0f32; 8];
    let amplitudes = check.tensor(Element::f32(), &[8], &amp_vals)?;
    let mut coord_vals = Vec::with_capacity(rows * 4);
    for r in 0..rows {
        coord_vals.extend_from_slice(&[(r + 1) as i32, 0, 0, 0]);
    }
    let coordinates = check.signed(&[rows as u64, 4], &coord_vals)?;
    let visible = ranges(check, &[rows as u64, 1], &vec![T as u32; rows])?;
    let fresh = ranges(check, &[rows as u64], &vec![0u32; rows])?;
    let selection = spec
        .has_selection
        .then(|| check.words(&[rows as u64, 1], &vec![0b1111u32; rows]))
        .transpose()?;
    let selected_row_ids = vec![0u32; rows];
    let selected_rows = spec
        .has_selected_rows
        .then(|| check.words(&[rows as u64, 1], &selected_row_ids))
        .transpose()?;
    let selected_vec: [f32; W] = std::array::from_fn(|c| round_elem(a, 0.5 + 0.0625 * ((c % 4) as f32)));
    let selected = spec
        .has_selected
        .then(|| {
            let mut s = slabs(check, a, &[1, W as u64], 1)?;
            s.views[0]
                .write_from_host(&dense_bytes(a, &selected_vec))
                .map_err(|e| check.error("attention_kv", e))?;
            Ok(s)
        })
        .transpose()?;
    let destinations = check.words(&[rows as u64], &vec![u32::MAX; rows])?;
    let (key, key_values) = History::new(check, spec.k, T, 0.5)?;
    let value = spec
        .has_history_v
        .then(|| History::new(check, spec.v, T, 1.0))
        .transpose()?;
    let out = check.zeros(a, &[rows as u64, 1, 1, W as u64])?;
    let scale = 0.25f32;
    let eps = 1e-5f32;
    let mut enc = DispatchEncoder::with_capacity(29, 0);
    enc.push_dim("S", 16);
    enc.push_dim("I", extra as u64);
    enc.push_tensor("q", &q, false);
    enc.push_opt_tensor("gate", gate.as_ref(), false);
    enc.push_opt_tensor("fresh_k", fresh_k.as_ref(), false);
    enc.push_opt_tensor("fresh_v", fresh_v.as_ref(), false);
    enc.push_opt_tensor("query_norm", spec.has_query_norm.then_some(&norm), false);
    enc.push_opt_tensor("key_norm", spec.has_key_norm.then_some(&norm), false);
    enc.push_opt_tensor("value_norm", spec.has_value_norm.then_some(&norm), false);
    enc.push_opt_tensor("sinks", sinks.as_ref(), false);
    enc.push_tensor("rotary_components", &components, false);
    enc.push_tensor("rotary_frequencies", &frequencies, false);
    enc.push_tensor("rotary_amplitudes", &amplitudes, false);
    enc.push_tensor("coordinates", &coordinates, false);
    enc.push_tensor("visible", &visible, false);
    enc.push_tensor("fresh", &fresh, false);
    enc.push_opt_tensor("selection", selection.as_ref(), false);
    enc.push_opt_tensor("selected_rows", selected_rows.as_ref(), false);
    enc.push_opt_tensor("selected", selected.as_ref().map(|s| &s.records), false);
    enc.push_tensor("destinations", &destinations, false);
    key.encode(&mut enc, "history_k");
    if let Some((value, _)) = &value {
        value.encode(&mut enc, "history_v");
    } else {
        enc.push_opt_tensor("history_v", None, true);
    }
    enc.push_scalar_u32("slab_rows", 1);
    enc.push_scalar_u32("selected_slab_rows", 1);
    enc.push_scalar_u32("block_rows", 1);
    enc.push_scalar_f32("eps", eps);
    enc.push_scalar_i32("block", rounding.block);
    enc.push_scalar_i32("element", rounding.element);
    enc.push_scalar_i32("rounding_scale", rounding.scale);
    enc.push_scalar_f32("amax_floor", rounding.amax_floor());
    enc.push_scalar_f32("scale", scale);
    enc.push_tensor("out", &out, true);
    let observed = seismic::measure::pricing::ObservedHistory {
        primary: if rows == 1 {
            seismic::measure::pricing::HistoryTraversal::Uniform(T as u32)
        } else {
            seismic::measure::pricing::HistoryTraversal::Segmented {
                cached: vec![std::sync::Arc::from([T as u32]); rows].into(),
                fresh: vec![0u32; rows].into(),
                nested: true,
            }
        },
        picked: spec
            .has_selected_rows
            .then_some(seismic::measure::pricing::HistoryTraversal::Uniform(1)),
    };
    check.run_encoded_with_history::<attention_kv::Entry>(spec, enc, Some(&observed))?;

    let v_values = if spec.stored_key_value {
        &key_values
    } else {
        &value.as_ref().expect("separate KV storage binds a value plane").1
    };
    let mut expected = vec![0.0f32; rows * W];
    for r in 0..rows {
        let mut q_row = [0.0f32; W];
        q_row.copy_from_slice(&q_vals[r * (W + extra)..r * (W + extra) + W]);
        if spec.has_query_norm {
            let sq: f32 = q_row.iter().map(|v| v * v).sum();
            let inv = (sq / (W as f32) + eps).sqrt().recip();
            for c in 0..W {
                q_row[c] *= inv * norm_vals[c];
            }
        }
        let coord = [coord_vals[r * 4], 0, 0, 0];
        let q_rot = apply_rotary_ref(
            &q_row,
            coord,
            &comp_vals,
            &freq_vals,
            &amp_vals,
            spec.rotary_layout,
            spec.rotary_placement,
            1.0,
        );
        let qh: [f32; W] = q_rot.map(|v| round_elem(a, v));
        let mut scores = Vec::with_capacity(T + usize::from(spec.has_selected_rows));
        let mut vecs: Vec<&[f32]> = Vec::with_capacity(T + usize::from(spec.has_selected_rows));
        for t in 0..T {
            let k_t = &key_values[t * W..(t + 1) * W];
            let dot: f32 = qh.iter().zip(k_t).map(|(x, y)| x * y).sum();
            scores.push(dot * scale);
            vecs.push(&v_values[t * W..(t + 1) * W]);
        }
        if spec.has_selected_rows {
            let dot: f32 = qh.iter().zip(&selected_vec).map(|(x, y)| x * y).sum();
            scores.push(dot * scale);
            vecs.push(&selected_vec);
        }
        let mut peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if spec.has_sinks {
            peak = peak.max(sink_val);
        }
        let mut denom = 0.0f32;
        let mut acc = [0.0f32; W];
        for (sc, vv) in scores.iter().zip(&vecs) {
            let w = (sc - peak).exp();
            denom += w;
            for c in 0..W {
                acc[c] += w * vv[c];
            }
        }
        if spec.has_sinks {
            denom += (sink_val - peak).exp();
        }
        let mut attended = [0.0f32; W];
        for c in 0..W {
            attended[c] = acc[c] / denom.max(1e-30);
        }
        let rotated = if spec.output_rotary {
            let published = attended.map(|v| round_elem(a, v));
            apply_rotary_ref(
                &published,
                coord,
                &comp_vals,
                &freq_vals,
                &amp_vals,
                spec.rotary_layout,
                spec.rotary_placement,
                -1.0,
            )
        } else {
            attended
        };
        for c in 0..W {
            let gv = if spec.interleaved_gate {
                Some(q_vals[r * (W + extra) + W + c])
            } else if spec.has_gate {
                Some(gate_vals[r * W + c])
            } else {
                None
            };
            let val = match gv {
                Some(gv) => match spec.gate_fn {
                    attention_kv::GateFunction::Sigmoid => rotated[c] * sigmoid(gv),
                    attention_kv::GateFunction::Softplus => rotated[c] * softplus(gv),
                },
                None => rotated[c],
            };
            expected[r * W + c] = round_elem(a, val);
        }
    }
    expect_close(check, "attention_kv", &out, &expected, tol_for(a))
}

fn attention(
    check: &Checks<'_>,
    spec: &attention_kv::Spec,
    rounding: crate::planning::RoundingArgs,
) -> Result<(), CatalogFailure> {
    attention_case(
        &Checks {
            regime: RowRegime::Decode,
            ..*check
        },
        spec,
        rounding,
        1,
    )?;
    attention_case(
        &Checks {
            regime: RowRegime::Prefill,
            ..*check
        },
        spec,
        rounding,
        PREFILL_M,
    )
}

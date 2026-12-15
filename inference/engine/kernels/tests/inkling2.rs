//! Numerical parity tests for Inkling 2 kernels:
//! - `block_attn_res_mix` (Block Attention Residuals)
//! - `rms_concat` & `message_gate_mix` (Cross-Pass Message Controllers)
//! - `causal_short_conv` (static + per-head dynamic taps, decode/verify/prefill)
//! - `head_l2_clip` (optional scale, L2 clip, and global `tau` log-scaling)
//! - `attention_rel_bias` (in-kernel relative-position bias, static & dynamic
//!   per-token sinks, output gate, decode/verify/prefill + KV cache append)
//! - SITU with independent gate and up caps in `dense_expand`

mod common;
#[path = "common/tensors.rs"]
mod tensors;
mod versions_common;

use magnitude_kernels::entries::{
    attention_kv, attention_rel_bias, block_attn_res_mix, block_attn_res_mix_norm,
    causal_short_conv, dense_expand, head_l2_clip, inkling_head_prep, message_gate_mix,
    message_gate_mix_norm, project_rows, project_segments, rms_concat, rms_concat_project,
    rnn_markov_gate, vision_norm,
};
use seismic::kernel::F32Bits;
use seismic::{
    BackendName, Charges, Device, Element, PrecisionContract, Tensor, kernel::CertifiedTensor,
};
use versions_common::{Arena, slab_arenas};

fn devices() -> Vec<Device> {
    use BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

use tensors::{f32_tensor, i32_tensor, pattern, read_f32};

fn assert_close(label: &str, actual: &[f32], expected: &[f32], atol: f32, rtol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let bound = atol + rtol * e.abs();
        assert!(
            diff <= bound,
            "{label}[{i}]: actual={a}, expected={e}, diff={diff}, bound={bound}"
        );
    }
}

// The launch geometry must agree with the plan for the actual target and shape.
fn check<E: seismic::kernel::DirectEntry>(
    device: &Device,
    spec: &E::Spec,
    args: &E::Args<'_>,
    dims: &[(&'static str, u64)],
) where
    for<'a> E::OutputArgs<'a>: Default,
{
    let kernel = device.prepare_kernel::<E>(spec).unwrap();
    let trace = (device.backend() == BackendName::Cuda).then(|| {
        device
            .trace_submissions(seismic::TraceDetail::Launches)
            .unwrap()
    });
    let pending = kernel.enqueue_with_dims(args, &Default::default(), dims).unwrap();
    let selected = pending.selections()[0].clone();
    pending.wait().unwrap();
    if let Some(trace) = trace {
        let launches = trace.collect().unwrap();
        let mut checked = 0;
        for launch in launches.iter().flat_map(|s| &s.launches) {
            if let Some(geometry) = launch.geometry {
                let scheduled = &selected.prepared().lowered_kernels()[launch.launch];
                assert_eq!(
                    geometry.shared_bytes,
                    u64::from(scheduled.dynamic_smem_bytes),
                    "{} launch {}",
                    E::ENTRY_NAME,
                    launch.launch
                );
                checked += 1;
            }
        }
        assert!(checked > 0, "{} emitted no CUDA launch", E::ENTRY_NAME);
    }
}
fn ranges(device: &Device, shape: &[u64], words: &[i32]) -> Tensor {
    assert_eq!(words.len(), shape.iter().product::<u64>() as usize * 2);
    let bytes = words
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(
        &Charges::tally(device),
        Element::dense(seismic_lang::types::DType::U64),
        shape,
        &bytes,
    )
    .unwrap()
}
fn indices(device: &Device, values: &[i32]) -> Tensor {
    let words = values
        .iter()
        .map(|&v| u32::try_from(v).unwrap())
        .collect::<Vec<_>>();
    tensors::u32_tensor(device, &[words.len() as u64], &words)
}
fn mix_projected(
    device: &Device,
    dest: &Tensor,
    msg: &Tensor,
    low: &Tensor,
    w_gain: &Tensor,
    w_forget: &Tensor,
) -> Tensor {
    let charges = Charges::tally(device);
    let mut out = Tensor::zeros(&charges, Element::f32(), dest.extents()).unwrap();
    check::<message_gate_mix::Entry>(
        device,
        &message_gate_mix::Spec {
            a: low.element(),
            w: w_gain.element(),
            has_gain: false,
            has_forget: false,
            has_low: true,
            has_w_gain: true,
            has_w_forget: true,
            precision: PrecisionContract::Exact,
        },
        &message_gate_mix::Args {
            dest,
            msg,
            gain: None,
            forget: None,
            low: Some(low),
            w_gain: Some(w_gain),
            w_forget: Some(w_forget),
            out: &mut out,
        },
        &[],
    );
    out
}

#[test]
fn block_attn_res_mix_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        for &(s, m, h, q, norm_v) in &[
            (5usize, 1usize, 128usize, 1usize, 1i32),
            (4, 3, 256, 3, 1),
            (3, 2, 128, 2, 0),
            // Multiple queries per row across the shared-memory capacity boundary.
            (1, 1, 64, 1, 0),
            (1, 8, 2304, 3, 1),
            (4, 8, 64, 4, 1),
            (8, 8, 2304, 3, 0),
            (8, 16, 2304, 4, 1),
            (10, 8, 2304, 4, 1),
            (11, 8, 2304, 4, 0),
            (12, 8, 64, 4, 0),
            (12, 1, 2304, 4, 1),
            // General fallback path: unaligned H and Q > 4
            (4, 2, 65, 3, 1),
            (4, 2, 64, 5, 0),
        ] {
            let eps = 1e-6f32;
            let scale = 1.0f32 / (h as f32).sqrt();
            let sources = pattern(s * m * h, 11, 2.0);
            let queries = pattern(q * h, 17, 1.5);

            // Reference in F64
            let mut expected = vec![0.0f32; q * m * h];
            for qi in 0..q {
                for row in 0..m {
                    let mut inv = vec![0.0f64; s];
                    let mut logits = vec![0.0f64; s];
                    let mut max_l = f64::NEG_INFINITY;
                    for si in 0..s {
                        let base = (si * m + row) * h;
                        let sq: f64 = sources[base..base + h]
                            .iter()
                            .map(|&v| f64::from(v) * f64::from(v))
                            .sum();
                        let dot: f64 = sources[base..base + h]
                            .iter()
                            .zip(&queries[qi * h..(qi + 1) * h])
                            .map(|(&v, &qv)| f64::from(v) * f64::from(qv))
                            .sum();
                        inv[si] = 1.0 / (sq / h as f64 + f64::from(eps)).sqrt();
                        logits[si] = dot * inv[si] * f64::from(scale);
                        if logits[si] > max_l {
                            max_l = logits[si];
                        }
                    }
                    let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for hi in 0..h {
                        let mut acc = 0.0f64;
                        for si in 0..s {
                            let w = exps[si] / sum_e;
                            let c = if norm_v != 0 { w * inv[si] } else { w };
                            acc += c * f64::from(sources[(si * m + row) * h + hi]);
                        }
                        expected[(qi * m + row) * h + hi] = acc as f32;
                    }
                }
            }

            let src_t = f32_tensor(&device, &[s as u64, m as u64, h as u64], &sources);
            let q_t = f32_tensor(&device, &[q as u64, h as u64], &queries);
            let mut out =
                Tensor::zeros(&charges, Element::f32(), &[q as u64, m as u64, h as u64]).unwrap();
            check::<block_attn_res_mix::Entry>(
                &device,
                &block_attn_res_mix::Spec {
                    normalize_values: norm_v != 0,
                    precision: PrecisionContract::Exact,
                },
                &block_attn_res_mix::Args {
                    sources: &src_t,
                    queries: &q_t,
                    eps,
                    scale,
                    out: &mut out,
                },
                &[],
            );

            assert_close(
                &format!(
                    "block_attn_res_mix({:?}, S={s}, M={m}, H={h}, Q={q}, norm_v={norm_v})",
                    device.backend()
                ),
                &read_f32(&out),
                &expected,
                1e-5,
                1e-5,
            );
        }
    }
}

#[test]
fn message_controller_ops_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        let (m, h) = (3usize, 128usize);
        let eps = 1e-6f32;
        let dest = pattern(m * h, 21, 3.0);
        let msg = pattern(m * h, 23, 2.5);
        let gain = pattern(m * h, 29, 1.5);
        let forget = pattern(m * h, 31, 1.5);

        let mut exp_concat = vec![0.0f32; m * 2 * h];
        let mut exp_mix = vec![0.0f32; m * h];
        for row in 0..m {
            let sq_a: f64 = dest[row * h..(row + 1) * h]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let sq_b: f64 = msg[row * h..(row + 1) * h]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let inv_a = 1.0 / (sq_a / h as f64 + f64::from(eps)).sqrt();
            let inv_b = 1.0 / (sq_b / h as f64 + f64::from(eps)).sqrt();
            for i in 0..h {
                exp_concat[row * 2 * h + i] = (f64::from(dest[row * h + i]) * inv_a) as f32;
                exp_concat[row * 2 * h + h + i] = (f64::from(msg[row * h + i]) * inv_b) as f32;
                let tf = f64::from(forget[row * h + i]).tanh();
                let tg = f64::from(gain[row * h + i]).tanh();
                exp_mix[row * h + i] = ((1.0 - tf) * f64::from(dest[row * h + i])
                    + tg * f64::from(msg[row * h + i]))
                    as f32;
            }
        }

        let dest_t = f32_tensor(&device, &[m as u64, h as u64], &dest);
        let msg_t = f32_tensor(&device, &[m as u64, h as u64], &msg);
        let gain_t = f32_tensor(&device, &[m as u64, h as u64], &gain);
        let forget_t = f32_tensor(&device, &[m as u64, h as u64], &forget);

        let dest_3d = f32_tensor(&device, &[1, m as u64, h as u64], &dest);
        let msg_3d = f32_tensor(&device, &[1, m as u64, h as u64], &msg);
        let mut cat_out =
            Tensor::zeros(&charges, Element::f32(), &[m as u64, (2 * h) as u64]).unwrap();
        check::<rms_concat::Entry>(
            &device,
            &rms_concat::Spec {
                a: Element::f32(),
                precision: PrecisionContract::Exact,
            },
            &rms_concat::Args {
                a: &dest_3d,
                b: &msg_3d,
                eps,
                out: &mut cat_out,
            },
            &[],
        );
        assert_close(
            "rms_concat(Q=1)",
            &read_f32(&cat_out),
            &exp_concat,
            1e-5,
            1e-5,
        );

        // Multi-stream `rms_concat(QA in {1, 3}, Q = 3, M = 8)` -> `[M, 3 * 2 * H]`.
        let (q3, m8, h3) = (3usize, 8usize, 128usize);
        for qa in [q3, 1usize] {
            let a3 = pattern(qa * m8 * h3, 41, 2.5);
            let b3 = pattern(q3 * m8 * h3, 43, 2.0);
            let mut exp_cat3 = vec![0.0f32; m8 * q3 * 2 * h3];
            for q in 0..q3 {
                let qa_idx = if qa == 1 { 0 } else { q };
                for row in 0..m8 {
                    let off_a = (qa_idx * m8 + row) * h3;
                    let off_b = (q * m8 + row) * h3;
                    let sq_a: f64 = a3[off_a..off_a + h3]
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum();
                    let sq_b: f64 = b3[off_b..off_b + h3]
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum();
                    let inv_a = 1.0 / (sq_a / h3 as f64 + f64::from(eps)).sqrt();
                    let inv_b = 1.0 / (sq_b / h3 as f64 + f64::from(eps)).sqrt();
                    let dst_off = row * q3 * 2 * h3 + q * 2 * h3;
                    for i in 0..h3 {
                        exp_cat3[dst_off + i] = (f64::from(a3[off_a + i]) * inv_a) as f32;
                        exp_cat3[dst_off + h3 + i] = (f64::from(b3[off_b + i]) * inv_b) as f32;
                    }
                }
            }
            let a3_t = f32_tensor(&device, &[qa as u64, m8 as u64, h3 as u64], &a3);
            let b3_t = f32_tensor(&device, &[q3 as u64, m8 as u64, h3 as u64], &b3);
            let mut cat3_out =
                Tensor::zeros(&charges, Element::f32(), &[m8 as u64, (q3 * 2 * h3) as u64])
                    .unwrap();
            check::<rms_concat::Entry>(
                &device,
                &rms_concat::Spec {
                    a: Element::f32(),
                    precision: PrecisionContract::Exact,
                },
                &rms_concat::Args {
                    a: &a3_t,
                    b: &b3_t,
                    eps,
                    out: &mut cat3_out,
                },
                &[],
            );
            assert_close(
                &format!("rms_concat(QA={qa},Q=3,M=8)"),
                &read_f32(&cat3_out),
                &exp_cat3,
                1e-5,
                1e-5,
            );
        }

        let mut mix_out = Tensor::zeros(&charges, Element::f32(), &[m as u64, h as u64]).unwrap();
        check::<message_gate_mix::Entry>(
            &device,
            &message_gate_mix::Spec {
                a: Element::f32(),
                w: Element::f32(),
                has_gain: true,
                has_forget: true,
                has_low: false,
                has_w_gain: false,
                has_w_forget: false,
                precision: PrecisionContract::Exact,
            },
            &message_gate_mix::Args {
                dest: &dest_t,
                msg: &msg_t,
                gain: Some(&gain_t),
                forget: Some(&forget_t),
                low: None,
                w_gain: None,
                w_forget: None,
                out: &mut mix_out,
            },
            &[("K", 1)],
        );
        assert_close(
            "message_gate_mix",
            &read_f32(&mix_out),
            &exp_mix,
            1e-5,
            1e-5,
        );

        // Fused K=64/128 `gain`/`forget` path in BF16 (MMA fast path on CUDA + general fallback),
        // covering M=1, M=15/16/17/63/65 tile boundaries, and partial H tiles.
        for &(fm, fh, fk) in &[
            (1usize, 130usize, 64usize),
            (15, 193, 64),
            (16, 130, 128),
            (17, 259, 128),
            (17, 130, 24),
            (40, 2304, 64),
            (63, 256, 128),
            (65, 256, 64),
            (9, 130, 16),
        ] {
            let f_dest = pattern(fm * fh, 51, 2.0);
            let f_msg = pattern(fm * fh, 53, 2.0);
            let f_low = pattern(fm * fk, 59, 0.5);
            let f_wg = pattern(fh * fk, 61, 0.25);
            let f_wf = pattern(fh * fk, 67, 0.25);
            let f_low_t = bf16_tensor(&device, &[fm as u64, fk as u64], &f_low);
            let f_wg_t = bf16_tensor(&device, &[fh as u64, fk as u64], &f_wg);
            let f_wf_t = bf16_tensor(&device, &[fh as u64, fk as u64], &f_wf);
            let f_low_q = read_bf16(&f_low_t);
            let f_wg_q = read_bf16(&f_wg_t);
            let f_wf_q = read_bf16(&f_wf_t);

            let mut exp_fused = vec![0.0f32; fm * fh];
            for row in 0..fm {
                for i in 0..fh {
                    let mut gv = 0.0f64;
                    let mut fv = 0.0f64;
                    for k in 0..fk {
                        let lv = f64::from(f_low_q[row * fk + k]);
                        gv += lv * f64::from(f_wg_q[i * fk + k]);
                        fv += lv * f64::from(f_wf_q[i * fk + k]);
                    }
                    let tf = fv.tanh();
                    let tg = gv.tanh();
                    exp_fused[row * fh + i] = ((1.0 - tf) * f64::from(f_dest[row * fh + i])
                        + tg * f64::from(f_msg[row * fh + i]))
                        as f32;
                }
            }
            let f_dest_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_dest);
            let f_msg_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_msg);
            let label = format!(
                "message_gate_mix_fused({:?}, M={fm}, H={fh}, K={fk})",
                device.backend()
            );
            let out_fused = mix_projected(&device, &f_dest_t, &f_msg_t, &f_low_t, &f_wg_t, &f_wf_t);
            assert_close(&label, &read_f32(&out_fused), &exp_fused, 2e-2, 2e-2);
        }

        // Static non-MMA F32 fused path (`A = F32, W = F32`): must reserve 0 B SMEM on CUDA.
        {
            let (fm, fh, fk) = (17usize, 130usize, 64usize);
            let f_dest = pattern(fm * fh, 61, 2.0);
            let f_msg = pattern(fm * fh, 67, 2.0);
            let f_low = pattern(fm * fk, 71, 0.5);
            let f_wg = pattern(fh * fk, 73, 0.25);
            let f_wf = pattern(fh * fk, 79, 0.25);
            let mut exp_f32 = vec![0.0f32; fm * fh];
            for row in 0..fm {
                for i in 0..fh {
                    let mut gv = 0.0f64;
                    let mut fv = 0.0f64;
                    for k in 0..fk {
                        let lv = f64::from(f_low[row * fk + k]);
                        gv += lv * f64::from(f_wg[i * fk + k]);
                        fv += lv * f64::from(f_wf[i * fk + k]);
                    }
                    exp_f32[row * fh + i] = ((1.0 - fv.tanh()) * f64::from(f_dest[row * fh + i])
                        + gv.tanh() * f64::from(f_msg[row * fh + i]))
                        as f32;
                }
            }
            let f_dest_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_dest);
            let f_msg_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_msg);
            let f_low_t = f32_tensor(&device, &[fm as u64, fk as u64], &f_low);
            let f_wg_t = f32_tensor(&device, &[fh as u64, fk as u64], &f_wg);
            let f_wf_t = f32_tensor(&device, &[fh as u64, fk as u64], &f_wf);
            let label = format!(
                "message_gate_mix_fused_f32({:?}, M={fm}, H={fh}, K={fk})",
                device.backend()
            );
            let out_f32 = mix_projected(&device, &f_dest_t, &f_msg_t, &f_low_t, &f_wg_t, &f_wf_t);
            assert_close(&label, &read_f32(&out_f32), &exp_f32, 1e-4, 1e-4);
        }

        // Wide-K / wide-stride (> 65536) CUDA fused MMA parity check.
        if device.backend() == BackendName::Cuda {
            let (wm, wh, wk) = (65usize, 64usize, 65552usize);
            let w_dest = pattern(wm * wh, 103, 2.0);
            let w_msg = pattern(wm * wh, 107, 2.0);
            let w_low = pattern(wm * wk, 109, 0.05);
            let w_wg = pattern(wh * wk, 113, 0.05);
            let w_wf = pattern(wh * wk, 127, 0.05);
            let w_low_t = bf16_tensor(&device, &[wm as u64, wk as u64], &w_low);
            let w_wg_t = bf16_tensor(&device, &[wh as u64, wk as u64], &w_wg);
            let w_wf_t = bf16_tensor(&device, &[wh as u64, wk as u64], &w_wf);
            assert!(w_low_t.strides()[0] > 65536 && w_wg_t.strides()[0] > 65536);
            let w_low_q = read_bf16(&w_low_t);
            let w_wg_q = read_bf16(&w_wg_t);
            let w_wf_q = read_bf16(&w_wf_t);
            let mut exp_wide = vec![0.0f32; wm * wh];
            for row in 0..wm {
                for i in 0..wh {
                    let mut gv = 0.0f64;
                    let mut fv = 0.0f64;
                    for ki in 0..wk {
                        let lv = f64::from(w_low_q[row * wk + ki]);
                        gv += lv * f64::from(w_wg_q[i * wk + ki]);
                        fv += lv * f64::from(w_wf_q[i * wk + ki]);
                    }
                    exp_wide[row * wh + i] = ((1.0 - fv.tanh()) * f64::from(w_dest[row * wh + i])
                        + gv.tanh() * f64::from(w_msg[row * wh + i]))
                        as f32;
                }
            }
            let w_dest_t = f32_tensor(&device, &[wm as u64, wh as u64], &w_dest);
            let w_msg_t = f32_tensor(&device, &[wm as u64, wh as u64], &w_msg);
            let label = format!("message_gate_mix_fused_wide_k(M={wm}, H={wh}, K={wk})");
            let out_wide = mix_projected(&device, &w_dest_t, &w_msg_t, &w_low_t, &w_wg_t, &w_wf_t);
            assert_close(&label, &read_f32(&out_wide), &exp_wide, 1e-1, 2e-2);
        }

        // Mixed-range witness: BF16 activation 65536.0 * F16 weight 2^-16 = 1.0
        // (converting BF16 -> F16 for MMA would overflow past 65504 -> Inf/NaN).
        {
            let (mm, mh, mk) = (16usize, 64usize, 16usize);
            let m_dest = pattern(mm * mh, 71, 2.0);
            let m_msg = pattern(mm * mh, 73, 2.0);
            let mut m_low = vec![0.0f32; mm * mk];
            let mut m_wg = vec![0.0f32; mh * mk];
            let mut m_wf = vec![0.0f32; mh * mk];
            for r in 0..mm {
                m_low[r * mk] = 65536.0;
            }
            let tiny_w = 1.0f32 / 65536.0;
            for i in 0..mh {
                m_wg[i * mk] = tiny_w;
                m_wf[i * mk] = -tiny_w;
            }
            let m_low_t = bf16_tensor(&device, &[mm as u64, mk as u64], &m_low);
            let m_wg_t = f16_tensor(&device, &[mh as u64, mk as u64], &m_wg);
            let m_wf_t = f16_tensor(&device, &[mh as u64, mk as u64], &m_wf);
            let m_dest_t = f32_tensor(&device, &[mm as u64, mh as u64], &m_dest);
            let m_msg_t = f32_tensor(&device, &[mm as u64, mh as u64], &m_msg);
            let tf = (-1.0f64).tanh();
            let tg = 1.0f64.tanh();
            let exp_mixed: Vec<f32> = m_dest
                .iter()
                .zip(m_msg.iter())
                .map(|(&d, &m)| ((1.0 - tf) * f64::from(d) + tg * f64::from(m)) as f32)
                .collect();
            let label = format!("message_gate_mix_mixed_range({:?})", device.backend());
            let out_mixed = mix_projected(&device, &m_dest_t, &m_msg_t, &m_low_t, &m_wg_t, &m_wf_t);
            assert_close(&label, &read_f32(&out_mixed), &exp_mixed, 1e-5, 1e-5);
        }

        // Same-type F16 fused MMA path (`A = F16, W = F16`) at ragged M=17, H=130, K=128.
        {
            let (fm, fh, fk) = (17usize, 130usize, 128usize);
            let f_dest = pattern(fm * fh, 79, 2.0);
            let f_msg = pattern(fm * fh, 83, 2.0);
            let f_low = pattern(fm * fk, 89, 0.5);
            let f_wg = pattern(fh * fk, 97, 0.25);
            let f_wf = pattern(fh * fk, 101, 0.25);
            let f_low_t = f16_tensor(&device, &[fm as u64, fk as u64], &f_low);
            let f_wg_t = f16_tensor(&device, &[fh as u64, fk as u64], &f_wg);
            let f_wf_t = f16_tensor(&device, &[fh as u64, fk as u64], &f_wf);
            let f_low_q = read_f16(&f_low_t);
            let f_wg_q = read_f16(&f_wg_t);
            let f_wf_q = read_f16(&f_wf_t);
            let mut exp_f16 = vec![0.0f32; fm * fh];
            for row in 0..fm {
                for i in 0..fh {
                    let mut gv = 0.0f64;
                    let mut fv = 0.0f64;
                    for k in 0..fk {
                        let lv = f64::from(f_low_q[row * fk + k]);
                        gv += lv * f64::from(f_wg_q[i * fk + k]);
                        fv += lv * f64::from(f_wf_q[i * fk + k]);
                    }
                    let tf = fv.tanh();
                    let tg = gv.tanh();
                    exp_f16[row * fh + i] = ((1.0 - tf) * f64::from(f_dest[row * fh + i])
                        + tg * f64::from(f_msg[row * fh + i]))
                        as f32;
                }
            }
            let f_dest_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_dest);
            let f_msg_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_msg);
            let out_f16 = mix_projected(&device, &f_dest_t, &f_msg_t, &f_low_t, &f_wg_t, &f_wf_t);
            assert_close(
                &format!(
                    "message_gate_mix_fused_f16({:?}, M={fm}, H={fh}, K={fk})",
                    device.backend()
                ),
                &read_f32(&out_f16),
                &exp_f16,
                1e-2,
                1e-2,
            );
        }
    }
}

#[test]
fn causal_short_conv_static_and_dynamic_parity() {
    for device in devices() {
        let (ch, c, banks, t) = (64usize, 4usize, 4usize, 2usize);
        let slab_banks = 2u64;
        let win_rows = c - 1 + t;

        for &(m, hd, residual_scale) in &[
            (1usize, 0usize, 1.0f32 / 5.0f32.sqrt()),
            (4usize, 4usize, 1.0f32 / 3.0f32),
            (6usize, 0usize, 1.0f32 / 5.0f32.sqrt()),
            (135usize, 4usize, 1.0f32 / 5.0f32.sqrt()),
        ] {
            let input = pattern(m * ch, 41, 2.0);
            let conv = pattern(ch * c, 43, 0.5);
            let dyn_taps = pattern(m * hd * c, 47, 0.4);
            let mut window = vec![0.0f32; banks * win_rows * ch];
            // Populate bank 1 with past history frames
            for v in &mut window[win_rows * ch..2 * win_rows * ch] {
                *v = 0.25;
            }
            let init_hist = pattern((c - 1) * ch, 53, 1.2);
            window[win_rows * ch..win_rows * ch + (c - 1) * ch].copy_from_slice(&init_hist);

            let segments = [0i32, m as i32];
            let stop = vec![m as i32];
            let previous_bank = vec![1i32];
            let previous_tape = vec![0i32];
            let following_bank = vec![2i32];

            // Reference
            let mut exp_out = vec![0.0f32; m * ch];
            let mut exp_win = window.clone();
            let head_width = if hd > 0 { ch / hd } else { 1 };
            for row in 0..m {
                for channel in 0..ch {
                    let mut static_sum = 0.0f32;
                    let mut dyn_sum = 0.0f32;
                    for tap in 0..c {
                        let val = if row + tap < c - 1 {
                            window[win_rows * ch + (row + tap) * ch + channel]
                        } else {
                            input[(row + tap - (c - 1)) * ch + channel]
                        };
                        static_sum = conv[channel * c + tap].mul_add(val, static_sum);
                        if hd > 0 {
                            let head = channel / head_width;
                            dyn_sum = dyn_taps[(row * hd + head) * c + (c - 1 - tap)]
                                .mul_add(val, dyn_sum);
                        }
                    }
                    exp_out[row * ch + channel] =
                        (input[row * ch + channel] + static_sum + dyn_sum) * residual_scale;
                }
            }
            for tap in 0..c - 1 {
                for channel in 0..ch {
                    let val = if m + tap < c - 1 {
                        window[win_rows * ch + (m + tap) * ch + channel]
                    } else {
                        input[(m + tap - (c - 1)) * ch + channel]
                    };
                    exp_win[2 * win_rows * ch + tap * ch + channel] = val;
                }
            }

            let in_t = f32_tensor(&device, &[m as u64, ch as u64], &input);
            let conv_t = f32_tensor(&device, &[ch as u64, c as u64], &conv);
            let dyn_t =
                (hd > 0).then(|| f32_tensor(&device, &[m as u64, hd as u64, c as u64], &dyn_taps));
            let seg_t = ranges(&device, &[stop.len() as u64], &segments);
            let stop_t = indices(&device, &stop);
            let pb_t = indices(&device, &previous_bank);
            let pt_t = indices(&device, &previous_tape);
            let fb_t = indices(&device, &following_bank);
            let (_slabs, mut arenas) = slab_arenas(
                &device,
                banks,
                slab_banks,
                &[Arena {
                    element: Element::f32(),
                    bank_shape: vec![win_rows as u64, ch as u64],
                    values: &window,
                }],
                false,
            );
            let mut win_slab = arenas.remove(0);
            // Pre-fill output with non-zero sentinel to verify overwrite (`accumulate = 0`).
            let mut out = f32_tensor(&device, &[m as u64, ch as u64], &vec![99.0f32; m * ch]);

            check::<causal_short_conv::Entry>(
                &device,
                &causal_short_conv::Spec {
                    a: in_t.element(),
                    y: out.element(),
                    accumulate: false,
                    has_dynamic_taps: dyn_t.is_some(),
                    precision: PrecisionContract::Exact,
                },
                &causal_short_conv::Args {
                    input: &in_t,
                    convolution: &conv_t,
                    dynamic_taps: dyn_t.as_ref(),
                    segments: CertifiedTensor::host(&seg_t),
                    stop: CertifiedTensor::host(&stop_t),
                    previous_bank: CertifiedTensor::host(&pb_t),
                    previous_tape: CertifiedTensor::host(&pt_t),
                    following_bank: CertifiedTensor::host(&fb_t),
                    window: &mut win_slab,
                    output: &mut out,
                    residual_scale: residual_scale,
                    slab_banks: slab_banks as u32,
                },
                &[("T", t as u64), ("HD", hd.max(1) as u64)],
            );
            assert_close(
                &format!("causal_short_conv({:?}, M={m}, HD={hd})", device.backend()),
                &read_f32(&out),
                &exp_out,
                1e-5,
                1e-5,
            );
            let got_win = read_f32(&win_slab);
            assert_close(
                &format!(
                    "causal_short_conv_win({:?}, M={m}, HD={hd})",
                    device.backend()
                ),
                &got_win[2 * win_rows * ch..2 * win_rows * ch + (c - 1) * ch],
                &exp_win[2 * win_rows * ch..2 * win_rows * ch + (c - 1) * ch],
                1e-6,
                1e-6,
            );
        }
    }
}

#[test]
fn causal_short_conv_fused_residual_parity() {
    for device in devices() {
        let (ch, c, banks, t) = (64usize, 4usize, 4usize, 2usize);
        let slab_banks = 2u64;
        let win_rows = c - 1 + t;

        for &(m, active_rows, hd, residual_scale) in &[
            (1usize, 1usize, 0usize, 1.0f32 / 5.0f32.sqrt()),
            (8usize, 8usize, 4usize, 1.0f32 / 3.0f32),
            (12usize, 9usize, 0usize, 1.0f32 / 5.0f32.sqrt()),
        ] {
            let input = pattern(m * ch, 61, 2.0);
            let conv = pattern(ch * c, 67, 0.5);
            let dyn_taps = pattern(m * hd * c, 71, 0.4);
            let residual = pattern(m * ch, 73, 1.5);
            let mut window = vec![0.0f32; banks * win_rows * ch];
            let init_hist = pattern((c - 1) * ch, 79, 1.2);
            window[win_rows * ch..win_rows * ch + (c - 1) * ch].copy_from_slice(&init_hist);

            let segments = [0i32, active_rows as i32];
            let stop = vec![active_rows as i32];
            let previous_bank = vec![1i32];
            let previous_tape = vec![0i32];
            let following_bank = vec![2i32];

            let in_t = f32_tensor(&device, &[m as u64, ch as u64], &input);
            let conv_t = f32_tensor(&device, &[ch as u64, c as u64], &conv);
            let dyn_t =
                (hd > 0).then(|| f32_tensor(&device, &[m as u64, hd as u64, c as u64], &dyn_taps));
            let seg_t = ranges(&device, &[stop.len() as u64], &segments);
            let stop_t = indices(&device, &stop);
            let pb_t = indices(&device, &previous_bank);
            let pt_t = indices(&device, &previous_tape);
            let fb_t = indices(&device, &following_bank);

            let (_slabs_base, mut arenas_base) = slab_arenas(
                &device,
                banks,
                slab_banks,
                &[Arena {
                    element: Element::f32(),
                    bank_shape: vec![win_rows as u64, ch as u64],
                    values: &window,
                }],
                false,
            );
            let mut win_base = arenas_base.remove(0);
            let mut base_out = f32_tensor(&device, &[m as u64, ch as u64], &vec![-7.0f32; m * ch]);

            check::<causal_short_conv::Entry>(
                &device,
                &causal_short_conv::Spec {
                    a: in_t.element(),
                    y: base_out.element(),
                    accumulate: false,
                    has_dynamic_taps: dyn_t.is_some(),
                    precision: PrecisionContract::Exact,
                },
                &causal_short_conv::Args {
                    input: &in_t,
                    convolution: &conv_t,
                    dynamic_taps: dyn_t.as_ref(),
                    segments: CertifiedTensor::host(&seg_t),
                    stop: CertifiedTensor::host(&stop_t),
                    previous_bank: CertifiedTensor::host(&pb_t),
                    previous_tape: CertifiedTensor::host(&pt_t),
                    following_bank: CertifiedTensor::host(&fb_t),
                    window: &mut win_base,
                    output: &mut base_out,
                    residual_scale: residual_scale,
                    slab_banks: slab_banks as u32,
                },
                &[("T", t as u64), ("HD", hd.max(1) as u64)],
            );
            let (_slabs_fused, mut arenas_fused) = slab_arenas(
                &device,
                banks,
                slab_banks,
                &[Arena {
                    element: Element::f32(),
                    bank_shape: vec![win_rows as u64, ch as u64],
                    values: &window,
                }],
                false,
            );
            let mut win_fused = arenas_fused.remove(0);
            // Pre-populate output slot with residual and accumulate in-place (`accumulate = 1`).
            let mut fused_out = f32_tensor(&device, &[m as u64, ch as u64], &residual);

            check::<causal_short_conv::Entry>(
                &device,
                &causal_short_conv::Spec {
                    a: in_t.element(),
                    y: fused_out.element(),
                    accumulate: true,
                    has_dynamic_taps: dyn_t.is_some(),
                    precision: PrecisionContract::Exact,
                },
                &causal_short_conv::Args {
                    input: &in_t,
                    convolution: &conv_t,
                    dynamic_taps: dyn_t.as_ref(),
                    segments: CertifiedTensor::host(&seg_t),
                    stop: CertifiedTensor::host(&stop_t),
                    previous_bank: CertifiedTensor::host(&pb_t),
                    previous_tape: CertifiedTensor::host(&pt_t),
                    following_bank: CertifiedTensor::host(&fb_t),
                    window: &mut win_fused,
                    output: &mut fused_out,
                    residual_scale: residual_scale,
                    slab_banks: slab_banks as u32,
                },
                &[("T", t as u64), ("HD", hd.max(1) as u64)],
            );
            let base_vals = read_f32(&base_out);
            let expected: Vec<f32> = base_vals
                .iter()
                .zip(residual.iter())
                .map(|(&y, &r)| y + r)
                .collect();
            let got = read_f32(&fused_out);
            assert_close(
                &format!(
                    "causal_short_conv_fused_residual({:?}, M={m}, active={active_rows}, HD={hd})",
                    device.backend()
                ),
                &got,
                &expected,
                1e-6,
                1e-6,
            );
            assert_close(
                &format!(
                    "causal_short_conv_fused_residual_win({:?}, M={m}, active={active_rows}, HD={hd})",
                    device.backend()
                ),
                &read_f32(&win_fused)[2 * win_rows * ch..2 * win_rows * ch + (c - 1) * ch],
                &read_f32(&win_base)[2 * win_rows * ch..2 * win_rows * ch + (c - 1) * ch],
                0.0,
                0.0,
            );
        }
    }
}

#[test]
fn causal_short_conv_offset_bf16_and_interior_gap_parity() {
    for device in devices() {
        let (m, ch, banks, t, slab_banks) = (14usize, 13usize, 6usize, 2usize, 2u64);
        let segments = [2i32, 6, 8, 11];
        let stop = vec![4i32, 3];
        let previous_bank = vec![1i32, 2];
        let previous_tape = vec![0i32, 0];
        let following_bank = vec![3i32, 4];

        for &(c, accumulate) in &[
            (4usize, 0i32),
            (4usize, 1i32),
            (3usize, 0i32),
            (3usize, 1i32),
        ] {
            let win_rows = c - 1 + t;
            let input: Vec<f32> = pattern(m * ch, 83, 1.5)
                .into_iter()
                .map(bf16_round)
                .collect();
            let conv = pattern(ch * c, 89, 0.5);
            let hd = 0usize;
            let dyn_taps = Vec::<f32>::new();
            let mut window = vec![0.0f32; banks * win_rows * ch];
            let hist1 = pattern((c - 1) * ch, 97, 1.0);
            let hist2 = pattern((c - 1) * ch, 101, 1.0);
            window[win_rows * ch..win_rows * ch + (c - 1) * ch].copy_from_slice(&hist1);
            window[2 * win_rows * ch..2 * win_rows * ch + (c - 1) * ch].copy_from_slice(&hist2);

            let out_init: Vec<f32> = pattern((m + 1) * ch, 107, 1.25)
                .into_iter()
                .map(bf16_round)
                .collect();
            let mut expected = out_init[ch..].to_vec();
            for row in 0..m {
                let slot = if (2..6).contains(&row) {
                    Some((0usize, 2usize, 1usize))
                } else if (8..11).contains(&row) {
                    Some((1usize, 8usize, 2usize))
                } else {
                    None
                };
                for channel in 0..ch {
                    if let Some((_s, lo, src_bank)) = slot {
                        let local = row - lo;
                        let mut sum = 0.0f32;
                        for tap in 0..c {
                            let val = if local + tap < c - 1 {
                                window[src_bank * win_rows * ch + (local + tap) * ch + channel]
                            } else {
                                input[(lo + local + tap - (c - 1)) * ch + channel]
                            };
                            sum = conv[channel * c + tap].mul_add(val, sum);
                        }
                        let y = (input[row * ch + channel] + sum) * 0.5;
                        expected[row * ch + channel] = if accumulate != 0 {
                            bf16_round(y + out_init[(row + 1) * ch + channel])
                        } else {
                            bf16_round(y)
                        };
                    } else if accumulate == 0 {
                        expected[row * ch + channel] = 0.0;
                    }
                }
            }

            let in_t = bf16_tensor(&device, &[m as u64, ch as u64], &input);
            let conv_t = f32_tensor(&device, &[ch as u64, c as u64], &conv);
            let dyn_t =
                (hd > 0).then(|| f32_tensor(&device, &[m as u64, hd as u64, c as u64], &dyn_taps));
            let seg_t = ranges(&device, &[stop.len() as u64], &segments);
            let stop_t = indices(&device, &stop);
            let pb_t = indices(&device, &previous_bank);
            let pt_t = indices(&device, &previous_tape);
            let fb_t = indices(&device, &following_bank);
            let (_slabs, mut arenas) = slab_arenas(
                &device,
                banks,
                slab_banks,
                &[Arena {
                    element: Element::f32(),
                    bank_shape: vec![win_rows as u64, ch as u64],
                    values: &window,
                }],
                false,
            );
            let mut win_slab = arenas.remove(0);
            // Offset BF16 output view by 1 row of odd CH=13 (26 bytes = 2 mod 4).
            let out_backing = bf16_tensor(&device, &[(m + 1) as u64, ch as u64], &out_init);
            let mut out = out_backing.slice_leading(1, (m + 1) as u64).unwrap();

            check::<causal_short_conv::Entry>(
                &device,
                &causal_short_conv::Spec {
                    a: in_t.element(),
                    y: out.element(),
                    accumulate: accumulate != 0,
                    has_dynamic_taps: dyn_t.is_some(),
                    precision: PrecisionContract::Exact,
                },
                &causal_short_conv::Args {
                    input: &in_t,
                    convolution: &conv_t,
                    dynamic_taps: dyn_t.as_ref(),
                    segments: CertifiedTensor::host(&seg_t),
                    stop: CertifiedTensor::host(&stop_t),
                    previous_bank: CertifiedTensor::host(&pb_t),
                    previous_tape: CertifiedTensor::host(&pt_t),
                    following_bank: CertifiedTensor::host(&fb_t),
                    window: &mut win_slab,
                    output: &mut out,
                    residual_scale: 0.5,
                    slab_banks: slab_banks as u32,
                },
                &[("T", t as u64), ("HD", hd.max(1) as u64)],
            );

            let got_backing = read_bf16(&out_backing);
            assert_close(
                &format!(
                    "causal_short_conv_offset_bf16_sentinel({:?}, C={c}, acc={accumulate})",
                    device.backend()
                ),
                &got_backing[..ch],
                &out_init[..ch],
                0.0,
                0.0,
            );
            assert_close(
                &format!(
                    "causal_short_conv_offset_bf16_gap({:?}, C={c}, acc={accumulate})",
                    device.backend()
                ),
                &got_backing[ch..],
                &expected,
                2e-2,
                2e-2,
            );
        }
    }
}

#[test]
fn head_l2_clip_and_tau_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        for &(m, h, w, sc, threshold, log_floor, log_alpha) in &[
            (
                2usize,
                6usize,
                128usize,
                1usize,
                22.627417f32,
                8192.0f32,
                0.1f32,
            ),
            (2, 4, 128, 0, 22.627417, 8192.0, 0.0),
            (2, 6, 16, 1, 8.0, 8192.0, 0.1),
        ] {
            let eps = 1e-6f32;
            // Make norm exceed threshold on some heads and stay below on others
            let x = pattern(m * h * w, 61, 4.0);
            let scale = pattern(sc * w, 67, 1.5);
            // Row 0 below log_floor (tau=1), row 1 well above log_floor (tau > 1)
            let coords = vec![100i32, 0, 0, 0, 32767, 0, 0, 0];

            let mut expected = vec![0.0f32; m * h * w];
            for row in 0..m {
                let tau = if log_alpha != 0.0 {
                    let ratio = (f64::from(coords[row * 4]) + 1.0) / f64::from(log_floor);
                    1.0 + f64::from(log_alpha) * ratio.max(1.0).ln()
                } else {
                    1.0
                };
                for head in 0..h {
                    let base = (row * h + head) * w;
                    let mut sq = 0.0f64;
                    for c in 0..w {
                        let mut v = f64::from(x[base + c]);
                        if sc == 1 {
                            v *= f64::from(scale[c]);
                        }
                        sq += v * v;
                    }
                    let clip = (f64::from(threshold) / (sq.sqrt() + f64::from(eps))).min(1.0);
                    for c in 0..w {
                        let mut v = f64::from(x[base + c]);
                        if sc == 1 {
                            v *= f64::from(scale[c]);
                        }
                        expected[base + c] = (v * clip * tau) as f32;
                    }
                }
            }

            let x_t = f32_tensor(&device, &[m as u64, h as u64, w as u64], &x);
            let s_t = (sc > 0).then(|| f32_tensor(&device, &[sc as u64, w as u64], &scale));
            let c_t = i32_tensor(&device, &[m as u64, 4], &coords);
            let mut out =
                Tensor::zeros(&charges, Element::f32(), &[m as u64, h as u64, w as u64]).unwrap();
            check::<head_l2_clip::Entry>(
                &device,
                &head_l2_clip::Spec {
                    a: x_t.element(),
                    y: out.element(),
                    has_scale: s_t.is_some(),
                    precision: PrecisionContract::Exact,
                },
                &head_l2_clip::Args {
                    x: &x_t,
                    scale: s_t.as_ref(),
                    coordinates: &c_t,
                    threshold,
                    eps,
                    log_floor,
                    log_alpha,
                    out: &mut out,
                },
                &[("SC", sc.max(1) as u64)],
            );
            assert_close(
                &format!(
                    "head_l2_clip({:?}, W={w}, SC={sc}, alpha={log_alpha})",
                    device.backend()
                ),
                &read_f32(&out),
                &expected,
                1e-5,
                1e-5,
            );
        }
    }
}

enum RelativeBias<'a> {
    Table(&'a [f32]),
    Projection {
        query: &'a [f32],
        projection: &'a [f32],
    },
}

struct RelativeAttention<'a> {
    query: &'a [f32],
    gate: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    sinks: &'a [f32],
    visible: &'a [i32],
    fresh: &'a [i32],
    destinations: &'a [i32],
    bias: RelativeBias<'a>,
    gate_fn: attention_rel_bias::GateFunction,
    scale: f32,
}

fn relative_attention(
    device: &Device,
    history_k: &mut Tensor,
    history_v: &mut Tensor,
    slab_rows: u64,
    case: RelativeAttention<'_>,
) -> Tensor {
    let a = history_k.element();
    let m = case.destinations.len() as u64;
    let kv = history_k.extents()[1];
    let w = history_k.extents()[2];
    let g = case.query.len() as u64 / (m * kv * w);
    let u = case.gate.len() as u64 / (m * kv * g);
    let sk = case.sinks.len() as u64 / (kv * g);
    let activation =
        |shape: &[u64], values: &[f32]| tensors::tensor(device, a.dtype().unwrap(), shape, values);
    let query = activation(&[m, kv, g, w], case.query);
    let gate = (u > 0).then(|| activation(&[m, kv, g, u], case.gate));
    let key = activation(&[m, kv, w], case.key);
    let value = activation(&[m, kv, w], case.value);
    let sinks = (sk > 0).then(|| f32_tensor(device, &[sk, kv, g], case.sinks));
    let visible = ranges(device, &[m, 1], case.visible);
    let fresh = ranges(device, &[m], case.fresh);
    let destinations = i32_tensor(device, &[m], case.destinations);
    let (bias, rq, rp, mut dims) = match case.bias {
        RelativeBias::Table(bias) => {
            let ext = bias.len() as u64 / (m * kv * g);
            (
                Some(f32_tensor(device, &[m, kv, g, ext], bias)),
                None,
                None,
                vec![("DR", 0), ("RE", 0)],
            )
        }
        RelativeBias::Projection { query, projection } => {
            let dr = query.len() as u64 / (m * kv * g);
            let re = projection.len() as u64 / dr;
            (
                None,
                Some(activation(&[m, kv, g, dr], query)),
                Some(activation(&[re, dr], projection)),
                vec![("EXT", 0)],
            )
        }
    };
    let mut out = activation(query.extents(), &vec![f32::NAN; case.query.len()]);
    dims.extend([("SK", sk.max(1)), ("U", u)]);
    check::<attention_rel_bias::Entry>(
        device,
        &attention_rel_bias::Spec {
            a,
            gate_fn: case.gate_fn,
            has_gate: gate.is_some(),
            has_sinks: sinks.is_some(),
            has_rel_bias: bias.is_some(),
            has_rel_query: rq.is_some(),
            has_rel_proj: rp.is_some(),
            precision: PrecisionContract::Exact,
        },
        &attention_rel_bias::Args {
            query: &query,
            gate: gate.as_ref(),
            fresh_k: &key,
            fresh_v: &value,
            rel_bias: bias.as_ref(),
            rel_query: rq.as_ref(),
            rel_proj: rp.as_ref(),
            sinks: sinks.as_ref(),
            visible: CertifiedTensor::host(&visible),
            fresh: CertifiedTensor::host(&fresh),
            destinations: CertifiedTensor::host(&destinations),
            history_k,
            history_v,
            slab_rows: slab_rows as u32,
            scale: case.scale,
            out: &mut out,
        },
        &dims,
    );
    out
}

#[test]
fn attention_rel_bias_and_dynamic_sink_parity() {
    for device in devices() {
        let (kv, g, w, ext) = (2usize, 3usize, 128usize, 8usize);
        let q_heads = kv * g;
        let hist_len = 12usize;
        let t_cap = 32usize;
        let slab_rows = 8u64;
        let scale = 1.0f32 / (w as f32).sqrt();

        // Test decode (M=1), verify (M=4) with dynamic sinks, native prefill (M=17 > VERIFY_ROWS=16) with static sinks, and ungated/no-sink (M=2)
        for &(m, sk, u) in &[(1usize, 1usize, w), (4, 4, w), (17, 1, w), (2, 0, 0)] {
            let query = pattern(m * q_heads * w, 71, 0.8);
            let gate = pattern(m * q_heads * u, 73, 1.2);
            let key = pattern(m * kv * w, 79, 0.8);
            let value = pattern(m * kv * w, 83, 0.8);
            let rel_bias = pattern(m * q_heads * ext, 89, 0.5);
            let sinks = pattern(sk * q_heads, 97, 1.0);
            let mut h_key = vec![0.0f32; t_cap * kv * w];
            let mut h_val = vec![0.0f32; t_cap * kv * w];
            h_key[..hist_len * kv * w].copy_from_slice(&pattern(hist_len * kv * w, 101, 0.8));
            h_val[..hist_len * kv * w].copy_from_slice(&pattern(hist_len * kv * w, 103, 0.8));

            let mut visible = vec![0i32; m * 1 * 2];
            let mut fresh = vec![0i32; m * 2];
            let mut destinations = vec![0i32; m];
            for row in 0..m {
                visible[row * 2] = 0;
                visible[row * 2 + 1] = hist_len as i32;
                fresh[row * 2] = 0;
                fresh[row * 2 + 1] = (row + 1) as i32;
                destinations[row] = (hist_len + row) as i32;
            }

            // Reference in F64
            let mut expected = vec![0.0f32; m * q_heads * w];
            for row in 0..m {
                let total_keys = hist_len + (row + 1);
                for kv_h in 0..kv {
                    for head in 0..g {
                        let qh = kv_h * g + head;
                        let mut scores = Vec::with_capacity(total_keys);
                        let mut max_s = f64::NEG_INFINITY;
                        for o in 0..total_keys {
                            let k_slice = if o < hist_len {
                                &h_key[(o * kv + kv_h) * w..(o * kv + kv_h + 1) * w]
                            } else {
                                let t_idx = o - hist_len;
                                &key[(t_idx * kv + kv_h) * w..(t_idx * kv + kv_h + 1) * w]
                            };
                            let dot: f64 = query
                                [(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w]
                                .iter()
                                .zip(k_slice)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            let d = (total_keys - 1) - o;
                            let mut s = dot * f64::from(scale);
                            if d < ext {
                                s += f64::from(rel_bias[(row * q_heads + qh) * ext + d]);
                            }
                            if s > max_s {
                                max_s = s;
                            }
                            scores.push(s);
                        }
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                        let mut denom: f64 = exps.iter().sum();
                        if sk > 0 {
                            let sink = f64::from(sinks[(row % sk) * q_heads + qh]);
                            denom += (sink - max_s).exp();
                        }
                        for c in 0..w {
                            let mut acc = 0.0f64;
                            for o in 0..total_keys {
                                let v = if o < hist_len {
                                    h_val[(o * kv + kv_h) * w + c]
                                } else {
                                    value[((o - hist_len) * kv + kv_h) * w + c]
                                };
                                acc += exps[o] * f64::from(v);
                            }
                            let mut out_v = acc / denom.max(1e-30);
                            if u > 0 {
                                let gv = f64::from(gate[(row * q_heads + qh) * u + (c % u)]);
                                out_v /= 1.0 + (-gv).exp();
                            }
                            expected[(row * q_heads + qh) * w + c] = out_v as f32;
                        }
                    }
                }
            }

            let (_slabs, mut arenas) = slab_arenas(
                &device,
                t_cap,
                slab_rows,
                &[
                    Arena {
                        element: Element::f32(),
                        bank_shape: vec![kv as u64, w as u64],
                        values: &h_key,
                    },
                    Arena {
                        element: Element::f32(),
                        bank_shape: vec![kv as u64, w as u64],
                        values: &h_val,
                    },
                ],
                false,
            );
            let mut hk_slab = arenas.remove(0);
            let mut hv_slab = arenas.remove(0);

            let out = relative_attention(
                &device,
                &mut hk_slab,
                &mut hv_slab,
                slab_rows,
                RelativeAttention {
                    query: &query,
                    gate: &gate,
                    key: &key,
                    value: &value,
                    sinks: &sinks,
                    visible: &visible,
                    fresh: &fresh,
                    destinations: &destinations,
                    bias: RelativeBias::Table(&rel_bias),
                    gate_fn: attention_rel_bias::GateFunction::Sigmoid,
                    scale,
                },
            );
            assert_close(
                &format!(
                    "attention_rel_bias({:?}, M={m}, SK={sk}, U={u})",
                    device.backend()
                ),
                &read_f32(&out),
                &expected,
                1e-5,
                1e-5,
            );
            // Verify KV append (both K and V)
            let got_hk = read_f32(&hk_slab);
            assert_close(
                &format!("attention_rel_bias_append_k({:?}, M={m})", device.backend()),
                &got_hk[hist_len * kv * w..(hist_len + m) * kv * w],
                &key,
                1e-6,
                1e-6,
            );
            let got_hv = read_f32(&hv_slab);
            assert_close(
                &format!("attention_rel_bias_append_v({:?}, M={m})", device.backend()),
                &got_hv[hist_len * kv * w..(hist_len + m) * kv * w],
                &value,
                1e-6,
                1e-6,
            );
        }
    }
}

#[test]
fn attention_rel_bias_on_the_fly_and_tiled_prefill_parity() {
    for device in devices() {
        let (kv, g, w, dr, re) = (2usize, 3usize, 128usize, 16usize, 64usize);
        let q_heads = kv * g;
        let hist_len = 24usize;
        let slab_rows = 16u64;
        let scale = 1.0f32 / (w as f32).sqrt();

        // Cases: (M, SK, U, gate_fn, swa_window_or_0, use_bf16)
        // Covers grouped verify (M=1,4,8), tiled prefill (M=64, 129), SWA, full, static/dynamic/no sinks, sigmoid/softplus/none gate, F32 & BF16.
        for &(m, sk, u, gate_fn, swa_win, use_bf16) in &[
            (1usize, 1usize, w, 0i32, 0usize, true),
            (4, 4, w, 0, 16, true),
            (8, 1, 1, 1, 0, false),
            (64, 1, w, 0, 32, true),
            (64, 64, w, 0, 0, false),
            (129, 1, w, 0, 48, true),
            (33, 0, 0, 0, 0, true),
        ] {
            let t_cap = (hist_len + m + 16).next_multiple_of(slab_rows as usize);
            let round = |v: f32| if use_bf16 { bf16_round(v) } else { v };
            let query: Vec<f32> = pattern(m * q_heads * w, 131, 0.7)
                .into_iter()
                .map(round)
                .collect();
            let gate: Vec<f32> = pattern(m * q_heads * u, 137, 1.1)
                .into_iter()
                .map(round)
                .collect();
            let key: Vec<f32> = pattern(m * kv * w, 139, 0.7)
                .into_iter()
                .map(round)
                .collect();
            let value: Vec<f32> = pattern(m * kv * w, 149, 0.7)
                .into_iter()
                .map(round)
                .collect();
            let rel_query: Vec<f32> = pattern(m * q_heads * dr, 151, 0.5)
                .into_iter()
                .map(round)
                .collect();
            let rel_proj: Vec<f32> = pattern(re * dr, 157, 0.4).into_iter().map(round).collect();
            let sinks = pattern(sk * q_heads, 163, 1.0);
            let mut h_key = vec![0.0f32; t_cap * kv * w];
            let mut h_val = vec![0.0f32; t_cap * kv * w];
            let hk_init: Vec<f32> = pattern(hist_len * kv * w, 167, 0.7)
                .into_iter()
                .map(round)
                .collect();
            let hv_init: Vec<f32> = pattern(hist_len * kv * w, 173, 0.7)
                .into_iter()
                .map(round)
                .collect();
            h_key[..hist_len * kv * w].copy_from_slice(&hk_init);
            h_val[..hist_len * kv * w].copy_from_slice(&hv_init);

            let mut visible = vec![0i32; m * 1 * 2];
            let mut fresh = vec![0i32; m * 2];
            let mut destinations = vec![0i32; m];
            for row in 0..m {
                let abs_pos = hist_len + row;
                let win_start = if swa_win > 0 {
                    abs_pos.saturating_sub(swa_win - 1)
                } else {
                    0
                };
                if win_start < hist_len {
                    visible[row * 2] = win_start as i32;
                    visible[row * 2 + 1] = hist_len as i32;
                } else {
                    visible[row * 2] = 0;
                    visible[row * 2 + 1] = 0;
                }
                let f_lo = win_start.saturating_sub(hist_len);
                fresh[row * 2] = f_lo as i32;
                fresh[row * 2 + 1] = (row + 1) as i32;
                destinations[row] = (hist_len + row) as i32;
            }

            // Reference in F64
            let mut expected = vec![0.0f32; m * q_heads * w];
            for row in 0..m {
                let v_lo = visible[row * 2] as usize;
                let v_hi = visible[row * 2 + 1] as usize;
                let f_lo = fresh[row * 2] as usize;
                let f_hi = fresh[row * 2 + 1] as usize;
                let hist_cnt = v_hi.saturating_sub(v_lo);
                let fresh_cnt = f_hi.saturating_sub(f_lo);
                let total_keys = hist_cnt + fresh_cnt;
                for kv_h in 0..kv {
                    for head in 0..g {
                        let qh = kv_h * g + head;
                        let mut scores = Vec::with_capacity(total_keys);
                        let mut max_s = f64::NEG_INFINITY;
                        for o in 0..total_keys {
                            let k_slice = if o < hist_cnt {
                                let tok = v_lo + o;
                                &h_key[(tok * kv + kv_h) * w..(tok * kv + kv_h + 1) * w]
                            } else {
                                let tok = f_lo + (o - hist_cnt);
                                &key[(tok * kv + kv_h) * w..(tok * kv + kv_h + 1) * w]
                            };
                            let dot: f64 = query
                                [(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w]
                                .iter()
                                .zip(k_slice)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            let d = (total_keys - 1) - o;
                            let mut s = dot * f64::from(scale);
                            if d < re {
                                let rb: f64 = rel_query
                                    [(row * q_heads + qh) * dr..(row * q_heads + qh + 1) * dr]
                                    .iter()
                                    .zip(&rel_proj[d * dr..(d + 1) * dr])
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum();
                                s += rb;
                            }
                            if s > max_s {
                                max_s = s;
                            }
                            scores.push(s);
                        }
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                        let mut denom: f64 = exps.iter().sum();
                        if sk > 0 {
                            let sink = f64::from(sinks[(row % sk) * q_heads + qh]);
                            denom += (sink - max_s).exp();
                        }
                        for c in 0..w {
                            let mut acc = 0.0f64;
                            for o in 0..total_keys {
                                let v = if o < hist_cnt {
                                    let tok = v_lo + o;
                                    h_val[(tok * kv + kv_h) * w + c]
                                } else {
                                    let tok = f_lo + (o - hist_cnt);
                                    value[(tok * kv + kv_h) * w + c]
                                };
                                acc += exps[o] * f64::from(v);
                            }
                            let mut out_v = acc / denom.max(1e-30);
                            if u > 0 {
                                let gv = f64::from(gate[(row * q_heads + qh) * u + (c % u)]);
                                if gate_fn != 0 {
                                    out_v *= gv.max(0.0) + (-gv.abs()).exp().ln_1p();
                                } else {
                                    out_v /= 1.0 + (-gv).exp();
                                }
                            }
                            expected[(row * q_heads + qh) * w + c] = round(out_v as f32);
                        }
                    }
                }
            }

            let elem = if use_bf16 {
                Element::bf16()
            } else {
                Element::f32()
            };
            let (_slabs, mut arenas) = slab_arenas(
                &device,
                t_cap,
                slab_rows,
                &[
                    Arena {
                        element: elem,
                        bank_shape: vec![kv as u64, w as u64],
                        values: &h_key,
                    },
                    Arena {
                        element: elem,
                        bank_shape: vec![kv as u64, w as u64],
                        values: &h_val,
                    },
                ],
                false,
            );
            let mut hk_slab = arenas.remove(0);
            let mut hv_slab = arenas.remove(0);

            let out = relative_attention(
                &device,
                &mut hk_slab,
                &mut hv_slab,
                slab_rows,
                RelativeAttention {
                    query: &query,
                    gate: &gate,
                    key: &key,
                    value: &value,
                    sinks: &sinks,
                    visible: &visible,
                    fresh: &fresh,
                    destinations: &destinations,
                    bias: RelativeBias::Projection {
                        query: &rel_query,
                        projection: &rel_proj,
                    },
                    gate_fn: if gate_fn != 0 {
                        attention_rel_bias::GateFunction::Softplus
                    } else {
                        attention_rel_bias::GateFunction::Sigmoid
                    },
                    scale,
                },
            );
            let got = if use_bf16 {
                read_bf16(&out)
            } else {
                read_f32(&out)
            };
            let (atol, rtol) = if use_bf16 { (2e-2, 2e-2) } else { (1e-4, 1e-4) };
            assert_close(
                &format!(
                    "attention_rel_bias_otf({:?}, M={m}, SK={sk}, U={u}, gf={gate_fn}, swa={swa_win}, bf16={use_bf16})",
                    device.backend()
                ),
                &got,
                &expected,
                atol,
                rtol,
            );
            let got_hk = if use_bf16 {
                read_bf16(&hk_slab)
            } else {
                read_f32(&hk_slab)
            };
            assert_close(
                &format!(
                    "attention_rel_bias_otf_append_k({:?}, M={m}, bf16={use_bf16})",
                    device.backend()
                ),
                &got_hk[hist_len * kv * w..(hist_len + m) * kv * w],
                &key,
                1e-5,
                1e-5,
            );
        }
    }
}

use seismic_lang::registry::bf16_round;

fn bf16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    tensors::tensor(device, seismic_lang::types::DType::BF16, shape, values)
}

fn f16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    tensors::tensor(device, seismic_lang::types::DType::F16, shape, values)
}

fn read_bf16(tensor: &Tensor) -> Vec<f32> {
    assert_eq!(tensor.element(), Element::bf16());
    tensors::read_floats(seismic_lang::types::DType::BF16, tensor)
}

fn read_f16(tensor: &Tensor) -> Vec<f32> {
    assert_eq!(tensor.element(), Element::f16());
    tensors::read_floats(seismic_lang::types::DType::F16, tensor)
}

#[test]
fn situ_activation_in_dense_expand_parity() {
    let gate_cap = 4.0f32;
    let up_cap = 25.0f32;
    let (m, h, f) = (2usize, 256usize, 256usize);
    let eps = 1e-6f32;

    let residual = pattern(m * h, 107, 4.0);
    let norm = vec![1.0f32; h];
    let gate_w: Vec<f32> = pattern(f * h, 109, 1.5)
        .into_iter()
        .map(bf16_round)
        .collect();
    let up_w: Vec<f32> = pattern(f * h, 113, 2.5)
        .into_iter()
        .map(bf16_round)
        .collect();
    let out_rows: Vec<i32> = (0..m as i32).collect();

    // Reference in F64: SITU(g, u) = (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
    let mut expected = vec![0.0f32; m * f];
    for row in 0..m {
        let sq: f64 = residual[row * h..(row + 1) * h]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let inv = 1.0 / (sq / h as f64 + f64::from(eps)).sqrt();
        let normed: Vec<f64> = residual[row * h..(row + 1) * h]
            .iter()
            .map(|&v| f64::from(bf16_round((f64::from(v) * inv) as f32)))
            .collect();
        for col in 0..f {
            let g_sum: f64 = normed
                .iter()
                .zip(&gate_w[col * h..(col + 1) * h])
                .map(|(&x, &w)| x * f64::from(w))
                .sum();
            let u_sum: f64 = normed
                .iter()
                .zip(&up_w[col * h..(col + 1) * h])
                .map(|(&x, &w)| x * f64::from(w))
                .sum();
            let g = f64::from(bf16_round(g_sum as f32));
            let u = f64::from(bf16_round(u_sum as f32));
            let gc = f64::from(gate_cap);
            let uc = f64::from(up_cap);
            let sig = 1.0 / (1.0 + (-g).exp());
            expected[row * f + col] =
                bf16_round(((gc * (g / gc).tanh()) * sig * (uc * (u / uc).tanh())) as f32);
        }
    }

    for device in devices() {
        let charges = Charges::tally(&device);
        let res_t = f32_tensor(&device, &[m as u64, h as u64], &residual);
        let norm_t = f32_tensor(&device, &[h as u64], &norm);
        let gw_t = bf16_tensor(&device, &[f as u64, h as u64], &gate_w);
        let uw_t = bf16_tensor(&device, &[f as u64, h as u64], &up_w);
        let or_t = indices(&device, &out_rows);
        let mut out = Tensor::zeros(&charges, Element::bf16(), &[m as u64, f as u64]).unwrap();
        check::<dense_expand::Entry>(
            &device,
            &dense_expand::Spec {
                act: dense_expand::GluActivation::Silu,
                glu_limit: None,
                gate_cap: Some(F32Bits::from_f32(gate_cap)),
                up_cap: Some(F32Bits::from_f32(up_cap)),
                a: Element::bf16(),
                nw: Element::f32(),
                gw: Element::bf16(),
                uw: Element::bf16(),
                has_norm: true,
                has_gate_scale: false,
                has_up_scale: false,
                has_gate_bound: false,
                has_up_bound: false,
                precision: PrecisionContract::Exact,
            },
            &dense_expand::Args {
                residual: &res_t,
                norm: Some(&norm_t),
                gate_weight: &gw_t,
                up_weight: &uw_t,
                out_rows: CertifiedTensor::host(&or_t),
                gate_scale: None,
                up_scale: None,
                gate_bound: None,
                up_bound: None,
                eps,
                out: &mut out,
            },
            &[],
        );
        assert_close(
            &format!("situ_dense_expand({:?})", device.backend()),
            &read_bf16(&out),
            &expected,
            1e-1,
            2e-2,
        );
    }
}

#[test]
fn rnn_markov_gate_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        for &(s, r) in &[(1usize, 64usize), (3, 128), (2, 512)] {
            let h_prev = pattern(s * r, 71, 1.5);
            let base_frnn = pattern(s * 3 * r, 73, 0.8);
            let base_x = pattern(s * 3 * r, 79, 0.8);
            let he_h = pattern(s * 3 * r, 83, 0.8);
            let he_e = pattern(s * 3 * r, 89, 0.8);

            let mut exp_h_next = vec![0.0f32; s * r];
            let mut exp_latent = vec![0.0f32; s * r];
            for si in 0..s {
                for ri in 0..r {
                    let i0 = si * 3 * r + ri;
                    let i1 = i0 + r;
                    let i2 = i0 + 2 * r;
                    let g0 = f64::from(base_frnn[i0])
                        + f64::from(base_x[i0])
                        + f64::from(he_h[i0])
                        + f64::from(he_e[i0]);
                    let g1 = f64::from(base_frnn[i1])
                        + f64::from(base_x[i1])
                        + f64::from(he_h[i1])
                        + f64::from(he_e[i1]);
                    let g2 = f64::from(base_frnn[i2])
                        + f64::from(base_x[i2])
                        + f64::from(he_h[i2])
                        + f64::from(he_e[i2]);
                    let gate = 1.0 / (1.0 + (-g0).exp());
                    let cand = g1.tanh();
                    exp_h_next[si * r + ri] =
                        (gate * f64::from(h_prev[si * r + ri]) + (1.0 - gate) * cand) as f32;
                    exp_latent[si * r + ri] = g2.tanh() as f32;
                }
            }

            let hp_t = f32_tensor(&device, &[s as u64, r as u64], &h_prev);
            let bf_t = f32_tensor(&device, &[s as u64, 3, r as u64], &base_frnn);
            let bx_t = f32_tensor(&device, &[s as u64, 3, r as u64], &base_x);
            let hh_t = f32_tensor(&device, &[s as u64, 3, r as u64], &he_h);
            let he_t = f32_tensor(&device, &[s as u64, 3, r as u64], &he_e);

            let mut h_next =
                Tensor::zeros(&charges, Element::f32(), &[s as u64, r as u64]).unwrap();
            let mut h_next_a =
                Tensor::zeros(&charges, Element::bf16(), &[s as u64, r as u64]).unwrap();
            let mut latent =
                Tensor::zeros(&charges, Element::bf16(), &[s as u64, r as u64]).unwrap();
            check::<rnn_markov_gate::Entry>(
                &device,
                &rnn_markov_gate::Spec {
                    a: h_next_a.element(),
                    precision: PrecisionContract::Exact,
                },
                &rnn_markov_gate::Args {
                    h_prev: &hp_t,
                    base_frnn: &bf_t,
                    base_x: &bx_t,
                    he_h: &hh_t,
                    he_e: &he_t,
                    h_next: &mut h_next,
                    h_next_a: &mut h_next_a,
                    latent: &mut latent,
                },
                &[],
            );
            assert_close(
                &format!(
                    "rnn_markov_gate.h_next({:?}, S={s}, R={r})",
                    device.backend()
                ),
                &read_f32(&h_next),
                &exp_h_next,
                1e-5,
                1e-5,
            );
            assert_close(
                &format!(
                    "rnn_markov_gate.h_next_bf16({:?}, S={s}, R={r})",
                    device.backend()
                ),
                &read_bf16(&h_next_a),
                &exp_h_next,
                1e-2,
                1e-2,
            );
            assert_close(
                &format!(
                    "rnn_markov_gate.latent_bf16({:?}, S={s}, R={r})",
                    device.backend()
                ),
                &read_bf16(&latent),
                &exp_latent,
                1e-2,
                1e-2,
            );

            let mut h_next =
                Tensor::zeros(&charges, Element::f32(), &[s as u64, r as u64]).unwrap();
            let mut h_next_a =
                Tensor::zeros(&charges, Element::f32(), &[s as u64, r as u64]).unwrap();
            let mut latent =
                Tensor::zeros(&charges, Element::f32(), &[s as u64, r as u64]).unwrap();
            check::<rnn_markov_gate::Entry>(
                &device,
                &rnn_markov_gate::Spec {
                    a: h_next_a.element(),
                    precision: PrecisionContract::Exact,
                },
                &rnn_markov_gate::Args {
                    h_prev: &hp_t,
                    base_frnn: &bf_t,
                    base_x: &bx_t,
                    he_h: &hh_t,
                    he_e: &he_t,
                    h_next: &mut h_next,
                    h_next_a: &mut h_next_a,
                    latent: &mut latent,
                },
                &[],
            );
            assert_close(
                &format!(
                    "rnn_markov_gate.h_next_f32({:?}, S={s}, R={r})",
                    device.backend()
                ),
                &read_f32(&h_next_a),
                &exp_h_next,
                1e-5,
                1e-5,
            );
            assert_close(
                &format!(
                    "rnn_markov_gate.latent_f32({:?}, S={s}, R={r})",
                    device.backend()
                ),
                &read_f32(&latent),
                &exp_latent,
                1e-5,
                1e-5,
            );
        }
    }
}

#[test]
fn inkling_head_prep_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        let (hq, hk, w) = (6usize, 2usize, 128usize);
        for &(m, hr, dr, sq, sk, sr, log_alpha) in &[
            (1usize, hq, 16usize, hq, hk, hq, 0.1f32),
            (8usize, hq, 16usize, hq, hk, hq, 0.1f32),
            (1usize, 0usize, 0usize, 1usize, 0usize, 0usize, 0.0f32),
            (8usize, hq, 16usize, 0usize, 1usize, 1usize, 0.1f32),
        ] {
            let hv = hk;
            let q_threshold = 22.627417f32;
            let k_threshold = 22.627417f32;
            let r_threshold = 8.0f32;
            let q_eps = 1e-6f32;
            let k_eps = 1e-6f32;
            let v_eps = 1e-6f32;
            let r_eps = 1e-6f32;
            let log_floor = 8192.0f32;

            let q = pattern(m * hq * w, 211, 4.0);
            let q_scale = pattern(sq * w, 223, 1.5);
            let k = pattern(m * hk * w, 227, 4.0);
            let k_scale = pattern(sk * w, 229, 1.5);
            let v = pattern(m * hv * w, 233, 3.0);
            let r = pattern(m * hr * dr, 239, 3.5);
            let r_scale = pattern(sr * dr, 241, 1.5);
            let mut coords = vec![0i32; m * 4];
            for row in 0..m {
                coords[row * 4] = if row % 2 == 0 {
                    100 + row as i32
                } else {
                    32767 + row as i32 * 500
                };
            }

            let q_t = f32_tensor(&device, &[m as u64, hq as u64, w as u64], &q);
            let qs_t = (sq > 0).then(|| f32_tensor(&device, &[sq as u64, w as u64], &q_scale));
            let k_t = f32_tensor(&device, &[m as u64, hk as u64, w as u64], &k);
            let ks_t = (sk > 0).then(|| f32_tensor(&device, &[sk as u64, w as u64], &k_scale));
            let v_t = f32_tensor(&device, &[m as u64, hv as u64, w as u64], &v);
            let r_t = (hr > 0).then(|| f32_tensor(&device, &[m as u64, hr as u64, dr as u64], &r));
            let rs_t = (sr > 0).then(|| f32_tensor(&device, &[sr as u64, dr as u64], &r_scale));
            let c_t = i32_tensor(&device, &[m as u64, 4], &coords);
            let mut q_out =
                Tensor::zeros(&charges, Element::f32(), &[m as u64, hq as u64, w as u64]).unwrap();
            let mut k_out =
                Tensor::zeros(&charges, Element::f32(), &[m as u64, hk as u64, w as u64]).unwrap();
            let mut v_out =
                Tensor::zeros(&charges, Element::f32(), &[m as u64, hv as u64, w as u64]).unwrap();
            let mut r_out = (hr > 0).then(|| {
                Tensor::zeros(&charges, Element::f32(), &[m as u64, hr as u64, dr as u64]).unwrap()
            });
            check::<inkling_head_prep::Entry>(
                &device,
                &inkling_head_prep::Spec {
                    a: Element::f32(),
                    y: Element::f32(),
                    has_q_scale: qs_t.is_some(),
                    has_k_scale: ks_t.is_some(),
                    has_r_scale: rs_t.is_some(),
                    has_v: true,
                    has_r: r_t.is_some(),
                    has_v_out: true,
                    has_r_out: r_t.is_some(),
                    precision: PrecisionContract::Exact,
                },
                &inkling_head_prep::Args {
                    q: &q_t,
                    q_scale: qs_t.as_ref(),
                    k: &k_t,
                    k_scale: ks_t.as_ref(),
                    v: Some(&v_t),
                    r: r_t.as_ref(),
                    r_scale: rs_t.as_ref(),
                    coordinates: &c_t,
                    q_threshold,
                    q_eps,
                    k_threshold,
                    k_eps,
                    v_eps,
                    r_threshold,
                    r_eps,
                    log_floor,
                    log_alpha,
                    q_out: &mut q_out,
                    k_out: &mut k_out,
                    v_out: Some(&mut v_out),
                    r_out: r_out.as_mut(),
                },
                &[
                    ("SQ", sq.max(1) as u64),
                    ("SK", sk.max(1) as u64),
                    ("SR", sr.max(1) as u64),
                    ("HR", hr as u64),
                    ("DR", dr as u64),
                ],
            );
            let mut ref_q =
                Tensor::zeros(&charges, Element::f32(), &[m as u64, hq as u64, w as u64]).unwrap();
            check::<head_l2_clip::Entry>(
                &device,
                &head_l2_clip::Spec {
                    a: Element::f32(),
                    y: Element::f32(),
                    has_scale: qs_t.is_some(),
                    precision: PrecisionContract::Exact,
                },
                &head_l2_clip::Args {
                    x: &q_t,
                    scale: qs_t.as_ref(),
                    coordinates: &c_t,
                    threshold: q_threshold,
                    eps: q_eps,
                    log_floor,
                    log_alpha,
                    out: &mut ref_q,
                },
                &[("SC", sq.max(1) as u64)],
            );
            let mut ref_k =
                Tensor::zeros(&charges, Element::f32(), &[m as u64, hk as u64, w as u64]).unwrap();
            check::<head_l2_clip::Entry>(
                &device,
                &head_l2_clip::Spec {
                    a: Element::f32(),
                    y: Element::f32(),
                    has_scale: ks_t.is_some(),
                    precision: PrecisionContract::Exact,
                },
                &head_l2_clip::Args {
                    x: &k_t,
                    scale: ks_t.as_ref(),
                    coordinates: &c_t,
                    threshold: k_threshold,
                    eps: k_eps,
                    log_floor: 1.,
                    log_alpha: 0.,
                    out: &mut ref_k,
                },
                &[("SC", sk.max(1) as u64)],
            );
            let mut ref_v =
                Tensor::zeros(&charges, Element::f32(), &[m as u64, (hv * w) as u64]).unwrap();
            check::<vision_norm::Entry>(
                &device,
                &vision_norm::Spec {
                    kind: vision_norm::VisionNormKind::Rms,
                    interleave: false,
                    act: vision_norm::VisionActivation::None,
                    nwe: Element::f32(),
                    nbe: Element::f32(),
                    y: Element::f32(),
                    has_weight: false,
                    has_bias: false,
                    has_order: false,
                    precision: PrecisionContract::Exact,
                },
                &vision_norm::Args {
                    source: &v_t,
                    weight: None,
                    bias: None,
                    order: None,
                    eps: v_eps,
                    out: &mut ref_v,
                },
                &[],
            );
            let tag = format!(
                "inkling_head_prep({:?}, M={m}, HR={hr}, SQ={sq}, SK={sk}, SR={sr}, alpha={log_alpha})",
                device.backend()
            );
            assert_close(
                &format!("{tag}.q"),
                &read_f32(&q_out),
                &read_f32(&ref_q),
                1e-5,
                1e-5,
            );
            assert_close(
                &format!("{tag}.k"),
                &read_f32(&k_out),
                &read_f32(&ref_k),
                1e-5,
                1e-5,
            );
            assert_close(
                &format!("{tag}.v"),
                &read_f32(&v_out),
                &read_f32(&ref_v),
                1e-5,
                1e-5,
            );

            if hr > 0 {
                let r_t = r_t.unwrap();
                let mut ref_r =
                    Tensor::zeros(&charges, Element::f32(), &[m as u64, hr as u64, dr as u64])
                        .unwrap();
                check::<head_l2_clip::Entry>(
                    &device,
                    &head_l2_clip::Spec {
                        a: Element::f32(),
                        y: Element::f32(),
                        has_scale: rs_t.is_some(),
                        precision: PrecisionContract::Exact,
                    },
                    &head_l2_clip::Args {
                        x: &r_t,
                        scale: rs_t.as_ref(),
                        coordinates: &c_t,
                        threshold: r_threshold,
                        eps: r_eps,
                        log_floor,
                        log_alpha,
                        out: &mut ref_r,
                    },
                    &[("SC", sr.max(1) as u64)],
                );
                assert_close(
                    &format!("{tag}.r"),
                    &read_f32(r_out.as_ref().unwrap()),
                    &read_f32(&ref_r),
                    1e-5,
                    1e-5,
                );
            }
        }
    }
}

fn read_bf16_or_f32(tensor: &Tensor) -> Vec<f32> {
    match tensor.element() {
        e if e == Element::f32() => read_f32(tensor),
        e if e == Element::bf16() => read_bf16(tensor),
        other => panic!("unexpected element {other:?}"),
    }
}

fn project(
    device: &Device,
    source: &Tensor,
    weight: &Tensor,
    groups: u64,
    scale: Option<&Tensor>,
    y: Element,
    precision: PrecisionContract,
) -> Tensor {
    let m = source.extents()[0];
    let k = weight.extents()[1];
    let n = weight.extents()[0] / groups;
    let mut out = Tensor::zeros(&Charges::tally(device), y, &[m, groups, n]).unwrap();
    check::<project_rows::Entry>(
        &device,
        &project_rows::Spec {
            a: source.element(),
            w: weight.element(),
            y,
            has_weight_scale: scale.is_some(),
            has_weight_bound: false,
            precision,
        },
        &project_rows::Args {
            source: &source.reshape(&[m, groups, k]).unwrap(),
            weight: &weight.reshape(&[groups, n, k]).unwrap(),
            weight_scale: scale,
            weight_bound: None,
            out: &mut out,
        },
        &[],
    );
    out
}
fn segments(
    device: &Device,
    source: &Tensor,
    weights: &[&Tensor],
    scales: &[Option<&Tensor>],
    y: Element,
    precision: PrecisionContract,
) -> Vec<Tensor> {
    let m = source.extents()[0];
    assert!((2..=4).contains(&weights.len()));
    assert_eq!(weights.len(), scales.len());
    let charges = Charges::tally(device);
    let allocate = |w: &Tensor| Tensor::zeros(&charges, y, &[m, w.extents()[0]]).unwrap();
    let w0 = weights[0];
    let w1 = weights[1];
    let w2 = weights.get(2).copied();
    let w3 = weights.get(3).copied();
    let mut y0 = allocate(w0);
    let mut y1 = allocate(w1);
    let mut y2 = w2.map(allocate);
    let mut y3 = w3.map(allocate);
    let w0_scale = scales[0];
    let w1_scale = scales[1];
    let w2_scale = scales.get(2).copied().flatten();
    let w3_scale = scales.get(3).copied().flatten();
    check::<project_segments::Entry>(
        &device,
        &project_segments::Spec {
            a: source.element(),
            y,
            w0: w0.element(),
            w1: w1.element(),
            w2: w2.map_or(w0.element(), Tensor::element),
            w3: w3.map_or(w0.element(), Tensor::element),
            has_w2: w2.is_some(),
            has_w3: w3.is_some(),
            has_w0_scale: w0_scale.is_some(),
            has_w1_scale: w1_scale.is_some(),
            has_w2_scale: w2_scale.is_some(),
            has_w3_scale: w3_scale.is_some(),
            has_w0_bound: false,
            has_w1_bound: false,
            has_w2_bound: false,
            has_w3_bound: false,
            has_y2: y2.is_some(),
            has_y3: y3.is_some(),
            precision,
        },
        &project_segments::Args {
            source,
            w0,
            w1,
            w2,
            w3,
            w0_scale,
            w1_scale,
            w2_scale,
            w3_scale,
            w0_bound: None,
            w1_bound: None,
            w2_bound: None,
            w3_bound: None,
            y0: &mut y0,
            y1: &mut y1,
            y2: y2.as_mut(),
            y3: y3.as_mut(),
        },
        &[
            ("N2", w2.map_or(0, |w| w.extents()[0])),
            ("N3", w3.map_or(0, |w| w.extents()[0])),
        ],
    );
    [Some(y0), Some(y1), y2, y3].into_iter().flatten().collect()
}

#[test]
fn project_segments_parity() {
    for device in devices() {
        for &(m, k, n0, n1, n2, n3, y_elem, use_scales) in &[
            (
                1usize,
                128usize,
                64usize,
                64usize,
                0usize,
                0usize,
                Element::f32(),
                false,
            ),
            (8, 128, 64, 64, 0, 0, Element::f32(), true),
            (1, 128, 128, 64, 32, 0, Element::bf16(), false),
            (8, 128, 128, 64, 32, 0, Element::bf16(), true),
        ] {
            let src_t = bf16_tensor(&device, &[m as u64, k as u64], &pattern(m * k, 101, 1.));
            let ns = [n0, n1, n2, n3];
            let weights = ns
                .into_iter()
                .take_while(|n| *n > 0)
                .enumerate()
                .map(|(idx, n)| {
                    bf16_tensor(
                        &device,
                        &[n as u64, k as u64],
                        &pattern(n * k, 201 + idx as u32, 0.5),
                    )
                })
                .collect::<Vec<_>>();
            let scales = [0.75, 1.25, 0.5, 1.5]
                .into_iter()
                .take(weights.len())
                .map(|scale| use_scales.then(|| f32_tensor(&device, &[1], &[scale])))
                .collect::<Vec<_>>();
            let actual = segments(
                &device,
                &src_t,
                &weights.iter().collect::<Vec<_>>(),
                &scales.iter().map(Option::as_ref).collect::<Vec<_>>(),
                y_elem,
                PrecisionContract::Exact,
            );
            assert_eq!(actual.len(), weights.len());
            for (idx, got) in actual.iter().enumerate() {
                let ref_out = project(
                    &device,
                    &src_t,
                    &weights[idx],
                    1,
                    scales[idx].as_ref(),
                    y_elem,
                    PrecisionContract::Exact,
                );
                let tag = format!(
                    "project_segments({:?}, M={m}, N=[{n0},{n1},{n2},{n3}], Y={y_elem:?}, scaled={use_scales}).seg{idx}",
                    device.backend()
                );
                let tol = if y_elem == Element::bf16() {
                    1e-2
                } else {
                    1e-4
                };
                assert_close(
                    &tag,
                    &read_bf16_or_f32(got),
                    &read_bf16_or_f32(&ref_out),
                    tol,
                    tol,
                );
            }
        }
    }
}

#[test]
fn attention_rel_bias_verify_shared_kv_parity() {
    let (m, k_hist, kv, g, w, dr, re) = (
        8usize, 4096usize, 8usize, 3usize, 128usize, 16usize, 1024usize,
    );
    let q_heads = kv * g;
    let sk = m;
    let u = w;
    let slab_rows = 256u64;
    let t_cap = (k_hist + m + 16).next_multiple_of(slab_rows as usize);
    let scale = 1.0f32 / (w as f32).sqrt();

    let query: Vec<f32> = pattern(m * q_heads * w, 211, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let gate: Vec<f32> = pattern(m * q_heads * u, 223, 1.1)
        .into_iter()
        .map(bf16_round)
        .collect();
    let key: Vec<f32> = pattern(m * kv * w, 227, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let value: Vec<f32> = pattern(m * kv * w, 229, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let rel_query: Vec<f32> = pattern(m * q_heads * dr, 233, 0.5)
        .into_iter()
        .map(bf16_round)
        .collect();
    let rel_proj: Vec<f32> = pattern(re * dr, 239, 0.4)
        .into_iter()
        .map(bf16_round)
        .collect();
    let sinks = pattern(sk * q_heads, 241, 1.0);
    let mut h_key = vec![0.0f32; t_cap * kv * w];
    let mut h_val = vec![0.0f32; t_cap * kv * w];
    let hk_init: Vec<f32> = pattern(k_hist * kv * w, 251, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let hv_init: Vec<f32> = pattern(k_hist * kv * w, 257, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    h_key[..k_hist * kv * w].copy_from_slice(&hk_init);
    h_val[..k_hist * kv * w].copy_from_slice(&hv_init);

    // Uneven per-row visible and fresh masks (covers SWA-like starts, empty split-K parts, ragged G=3)
    let row_vis: [(usize, usize); 8] = [
        (0, k_hist),
        (17, k_hist),
        (33, k_hist),
        (512, k_hist),
        (1024, k_hist),
        (2048, k_hist),
        (3500, k_hist),
        (0, k_hist),
    ];
    let row_fresh: [(usize, usize); 8] = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 6),
        (2, 7),
        (0, 8),
    ];
    let mut visible = vec![0i32; m * 2];
    let mut fresh = vec![0i32; m * 2];
    let mut destinations = vec![0i32; m];
    for row in 0..m {
        visible[row * 2] = row_vis[row].0 as i32;
        visible[row * 2 + 1] = row_vis[row].1 as i32;
        fresh[row * 2] = row_fresh[row].0 as i32;
        fresh[row * 2 + 1] = row_fresh[row].1 as i32;
        destinations[row] = (k_hist + row) as i32;
    }

    // Exact FP32/FP64 reference
    let mut expected = vec![0.0f32; m * q_heads * w];
    for row in 0..m {
        let (v_lo, v_hi) = row_vis[row];
        let (f_lo, f_hi) = row_fresh[row];
        let hist_cnt = v_hi - v_lo;
        let fresh_cnt = f_hi - f_lo;
        let total_keys = hist_cnt + fresh_cnt;
        for kv_h in 0..kv {
            for head in 0..g {
                let qh = kv_h * g + head;
                let q_slice = &query[(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w];
                let rq_slice = &rel_query[(row * q_heads + qh) * dr..(row * q_heads + qh + 1) * dr];
                let mut scores = vec![0.0f64; total_keys];
                let mut max_s = f64::NEG_INFINITY;
                for o in 0..total_keys {
                    let k_slice = if o < hist_cnt {
                        let tok = v_lo + o;
                        &h_key[(tok * kv + kv_h) * w..(tok * kv + kv_h + 1) * w]
                    } else {
                        let tok = f_lo + (o - hist_cnt);
                        &key[(tok * kv + kv_h) * w..(tok * kv + kv_h + 1) * w]
                    };
                    let mut dot = 0.0f64;
                    for c in 0..w {
                        dot += f64::from(q_slice[c]) * f64::from(k_slice[c]);
                    }
                    let d = (total_keys - 1) - o;
                    let mut s = dot * f64::from(scale);
                    if d < re {
                        let rp_slice = &rel_proj[d * dr..(d + 1) * dr];
                        let mut rb = 0.0f64;
                        for k in 0..dr {
                            rb += f64::from(rq_slice[k]) * f64::from(rp_slice[k]);
                        }
                        s += rb;
                    }
                    if s > max_s {
                        max_s = s;
                    }
                    scores[o] = s;
                }
                let mut denom = 0.0f64;
                let mut exps = vec![0.0f64; total_keys];
                for o in 0..total_keys {
                    let p = (scores[o] - max_s).exp();
                    exps[o] = p;
                    denom += p;
                }
                let sink = f64::from(sinks[(row % sk) * q_heads + qh]);
                denom += (sink - max_s).exp();
                let inv_denom = 1.0 / denom.max(1e-30);
                let mut acc = [0.0f64; 128];
                for o in 0..total_keys {
                    let p = exps[o];
                    let v_slice = if o < hist_cnt {
                        let tok = v_lo + o;
                        &h_val[(tok * kv + kv_h) * w..(tok * kv + kv_h + 1) * w]
                    } else {
                        let tok = f_lo + (o - hist_cnt);
                        &value[(tok * kv + kv_h) * w..(tok * kv + kv_h + 1) * w]
                    };
                    for c in 0..w {
                        acc[c] += p * f64::from(v_slice[c]);
                    }
                }
                for c in 0..w {
                    let gv = f64::from(gate[(row * q_heads + qh) * u + c]);
                    let out_v = (acc[c] * inv_denom) / (1.0 + (-gv).exp());
                    expected[(row * q_heads + qh) * w + c] = bf16_round(out_v as f32);
                }
            }
        }
    }

    for device in devices() {
        let (_slabs, mut arenas) = slab_arenas(
            &device,
            t_cap,
            slab_rows,
            &[
                Arena {
                    element: Element::bf16(),
                    bank_shape: vec![kv as u64, w as u64],
                    values: &h_key,
                },
                Arena {
                    element: Element::bf16(),
                    bank_shape: vec![kv as u64, w as u64],
                    values: &h_val,
                },
            ],
            false,
        );
        let mut hk_slab = arenas.remove(0);
        let mut hv_slab = arenas.remove(0);

        let out = relative_attention(
            &device,
            &mut hk_slab,
            &mut hv_slab,
            slab_rows,
            RelativeAttention {
                query: &query,
                gate: &gate,
                key: &key,
                value: &value,
                sinks: &sinks,
                visible: &visible,
                fresh: &fresh,
                destinations: &destinations,
                bias: RelativeBias::Projection {
                    query: &rel_query,
                    projection: &rel_proj,
                },
                gate_fn: attention_rel_bias::GateFunction::Sigmoid,
                scale,
            },
        );
        let got = read_bf16(&out);
        let mut max_err = 0.0f32;
        let (mut dot_ae, mut norm_a, mut norm_e) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &e) in got.iter().zip(expected.iter()) {
            max_err = max_err.max((a - e).abs());
            dot_ae += f64::from(a) * f64::from(e);
            norm_a += f64::from(a) * f64::from(a);
            norm_e += f64::from(e) * f64::from(e);
        }
        let cos = dot_ae / (norm_a.sqrt() * norm_e.sqrt()).max(1e-30);
        println!(
            "verify_shared_kv_parity({:?}, M={m}, K_hist={k_hist}, KV={kv}, G={g}, W={w}, DR={dr}, RE={re}): max_abs_err={max_err:.6}, cosine={cos:.8}",
            device.backend()
        );
        assert_close(
            &format!("verify_shared_kv({:?})", device.backend()),
            &got,
            &expected,
            2e-2,
            2e-2,
        );
        assert!(cos >= 0.9999, "cosine too low: {cos}");

        let got_hk = read_bf16(&hk_slab);
        let got_hv = read_bf16(&hv_slab);
        assert_close(
            &format!("verify_shared_kv_append_k({:?})", device.backend()),
            &got_hk[k_hist * kv * w..(k_hist + m) * kv * w],
            &key,
            1e-5,
            1e-5,
        );
        assert_close(
            &format!("verify_shared_kv_append_v({:?})", device.backend()),
            &got_hv[k_hist * kv * w..(k_hist + m) * kv * w],
            &value,
            1e-5,
            1e-5,
        );
    }
}

#[test]
fn attention_rel_bias_disjoint_spans_no_gap_reads() {
    let (m, kv, g, w, dr, re) = (2usize, 2usize, 3usize, 128usize, 16usize, 128usize);
    let q_heads = kv * g;
    let sk = m;
    let u = w;
    let slab_rows = 64u64;
    let t_cap = 256usize;
    let scale = 1.0f32 / (w as f32).sqrt();

    let query: Vec<f32> = pattern(m * q_heads * w, 307, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let gate: Vec<f32> = pattern(m * q_heads * u, 311, 1.1)
        .into_iter()
        .map(bf16_round)
        .collect();
    let key: Vec<f32> = pattern(m * kv * w, 313, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let value: Vec<f32> = pattern(m * kv * w, 317, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let rel_query: Vec<f32> = pattern(m * q_heads * dr, 331, 0.5)
        .into_iter()
        .map(bf16_round)
        .collect();
    let rel_proj: Vec<f32> = pattern(re * dr, 337, 0.4)
        .into_iter()
        .map(bf16_round)
        .collect();
    let sinks = pattern(sk * q_heads, 347, 1.0);

    // Populate [0..64) and [128..192) with finite values and poison [64..128) with NaN.
    let mut h_key = vec![f32::NAN; t_cap * kv * w];
    let mut h_val = vec![f32::NAN; t_cap * kv * w];
    let seg0_k: Vec<f32> = pattern(64 * kv * w, 349, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let seg0_v: Vec<f32> = pattern(64 * kv * w, 353, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let seg1_k: Vec<f32> = pattern(64 * kv * w, 359, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    let seg1_v: Vec<f32> = pattern(64 * kv * w, 367, 0.7)
        .into_iter()
        .map(bf16_round)
        .collect();
    h_key[0..64 * kv * w].copy_from_slice(&seg0_k);
    h_val[0..64 * kv * w].copy_from_slice(&seg0_v);
    h_key[128 * kv * w..192 * kv * w].copy_from_slice(&seg1_k);
    h_val[128 * kv * w..192 * kv * w].copy_from_slice(&seg1_v);

    let row_vis: [(usize, usize); 2] = [(0, 64), (128, 192)];
    let row_fresh: [(usize, usize); 2] = [(0, 1), (1, 2)];
    let visible = vec![0i32, 64, 128, 192];
    let fresh = vec![0i32, 1, 1, 2];
    let destinations = vec![192i32, 193];

    let mut expected = vec![0.0f32; m * q_heads * w];
    for row in 0..m {
        let (v_lo, v_hi) = row_vis[row];
        let (f_lo, f_hi) = row_fresh[row];
        let hist_cnt = v_hi - v_lo;
        let fresh_cnt = f_hi - f_lo;
        let total_keys = hist_cnt + fresh_cnt;
        for kv_h in 0..kv {
            for head in 0..g {
                let qh = kv_h * g + head;
                let q_slice = &query[(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w];
                let rq_slice = &rel_query[(row * q_heads + qh) * dr..(row * q_heads + qh + 1) * dr];
                let mut scores = vec![0.0f64; total_keys];
                let mut max_s = f64::NEG_INFINITY;
                for o in 0..total_keys {
                    let k_slice = if o < hist_cnt {
                        let tok = v_lo + o;
                        &h_key[(tok * kv + kv_h) * w..(tok * kv + kv_h + 1) * w]
                    } else {
                        let tok = f_lo + (o - hist_cnt);
                        &key[(tok * kv + kv_h) * w..(tok * kv + kv_h + 1) * w]
                    };
                    let dot: f64 = q_slice
                        .iter()
                        .zip(k_slice)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let d = (total_keys - 1) - o;
                    let mut s = dot * f64::from(scale);
                    if d < re {
                        let rb: f64 = rq_slice
                            .iter()
                            .zip(&rel_proj[d * dr..(d + 1) * dr])
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        s += rb;
                    }
                    if s > max_s {
                        max_s = s;
                    }
                    scores[o] = s;
                }
                let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let mut denom: f64 = exps.iter().sum();
                let sink = f64::from(sinks[(row % sk) * q_heads + qh]);
                denom += (sink - max_s).exp();
                let inv_denom = 1.0 / denom.max(1e-30);
                for c in 0..w {
                    let mut acc = 0.0f64;
                    for o in 0..total_keys {
                        let v = if o < hist_cnt {
                            h_val[((v_lo + o) * kv + kv_h) * w + c]
                        } else {
                            value[((f_lo + (o - hist_cnt)) * kv + kv_h) * w + c]
                        };
                        acc += exps[o] * f64::from(v);
                    }
                    let gv = f64::from(gate[(row * q_heads + qh) * u + c]);
                    expected[(row * q_heads + qh) * w + c] =
                        bf16_round(((acc * inv_denom) / (1.0 + (-gv).exp())) as f32);
                }
            }
        }
    }

    for device in devices() {
        let (_slabs, mut arenas) = slab_arenas(
            &device,
            t_cap,
            slab_rows,
            &[
                Arena {
                    element: Element::bf16(),
                    bank_shape: vec![kv as u64, w as u64],
                    values: &h_key,
                },
                Arena {
                    element: Element::bf16(),
                    bank_shape: vec![kv as u64, w as u64],
                    values: &h_val,
                },
            ],
            false,
        );
        let mut hk_slab = arenas.remove(0);
        let mut hv_slab = arenas.remove(0);

        let out = relative_attention(
            &device,
            &mut hk_slab,
            &mut hv_slab,
            slab_rows,
            RelativeAttention {
                query: &query,
                gate: &gate,
                key: &key,
                value: &value,
                sinks: &sinks,
                visible: &visible,
                fresh: &fresh,
                destinations: &destinations,
                bias: RelativeBias::Projection {
                    query: &rel_query,
                    projection: &rel_proj,
                },
                gate_fn: attention_rel_bias::GateFunction::Sigmoid,
                scale,
            },
        );
        let got = read_bf16(&out);
        assert!(
            got.iter().all(|v| v.is_finite()),
            "disjoint_spans({:?}): non-finite output (gap read!)",
            device.backend()
        );
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&a, &e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        println!(
            "disjoint_spans_no_gap_reads({:?}): max_abs_err={max_err:.6}",
            device.backend()
        );
        assert_close(
            &format!("disjoint_spans({:?})", device.backend()),
            &got,
            &expected,
            2e-2,
            2e-2,
        );

        let got_hk = read_bf16(&hk_slab);
        let got_hv = read_bf16(&hv_slab);
        assert_close(
            &format!("disjoint_spans_append_k({:?})", device.backend()),
            &got_hk[192 * kv * w..194 * kv * w],
            &key,
            1e-5,
            1e-5,
        );
        assert_close(
            &format!("disjoint_spans_append_v({:?})", device.backend()),
            &got_hv[192 * kv * w..194 * kv * w],
            &value,
            1e-5,
            1e-5,
        );
    }
}

enum Gates<'a> {
    Separate(&'a Tensor, &'a Tensor),
    Packed(&'a Tensor),
    Projected {
        low: &'a Tensor,
        gain: &'a Tensor,
        forget: Option<&'a Tensor>,
    },
}

fn mix_norm(
    device: &Device,
    dest: &Tensor,
    msg: &Tensor,
    gates: Gates<'_>,
    norm: &Tensor,
    a: Element,
    eps: f32,
) -> Tensor {
    let (gain, gain_sep, forget_sep, low, w_gain_inter, w_gain_sep, w_forget_sep) = match gates {
        Gates::Separate(g, f) => (None, Some(g), Some(f), None, None, None, None),
        Gates::Packed(gf) => (Some(gf), None, None, None, None, None, None),
        Gates::Projected {
            low,
            gain,
            forget: Some(f),
        } => (None, None, None, Some(low), None, Some(gain), Some(f)),
        Gates::Projected {
            low,
            gain,
            forget: None,
        } => (None, None, None, Some(low), Some(gain), None, None),
    };
    let weight = w_gain_inter.or(w_gain_sep);
    let k = weight.map_or(1, |w| w.extents()[1]);
    let mut out = Tensor::zeros(&Charges::tally(device), a, msg.extents()).unwrap();
    let spec = message_gate_mix_norm::Spec {
        interleaved: gain.is_some() || w_gain_inter.is_some(),
        a,
        w: weight.map_or(a, Tensor::element),
        nw: norm.element(),
        has_gain: gain.is_some(),
        has_gain_sep: gain_sep.is_some(),
        has_forget_sep: forget_sep.is_some(),
        has_low: low.is_some(),
        has_w_gain_inter: w_gain_inter.is_some(),
        has_w_gain_sep: w_gain_sep.is_some(),
        has_w_forget_sep: w_forget_sep.is_some(),
        precision: PrecisionContract::Exact,
    };
    check::<message_gate_mix_norm::Entry>(
        device,
        &spec,
        &message_gate_mix_norm::Args {
            dest,
            msg,
            gain,
            gain_sep,
            forget_sep,
            low,
            w_gain_inter,
            w_gain_sep,
            w_forget_sep,
            norm,
            eps,
            out: &mut out,
        },
        &[("K", k)],
    );
    out
}

#[test]
fn message_gate_mix_norm_parity() {
    for device in devices() {
        let eps = 1e-6f32;
        for &(m, h) in &[(1usize, 256usize), (8, 2048), (12, 259)] {
            let dest = pattern(m * h, 101, 1.5);
            let msg = pattern(m * h, 103, 1.2);
            let gain = pattern(m * h, 107, 1.0);
            let forget = pattern(m * h, 109, 1.0);
            let norm = pattern(h, 113, 1.3);

            let mut exp_f32 = vec![0.0f32; m * h];
            for row in 0..m {
                let mut y = vec![0.0f32; h];
                let mut sq = 0.0f32;
                for i in 0..h {
                    let tf = 2.0 / (1.0 + (-2.0 * forget[row * h + i]).exp()) - 1.0;
                    let tg = 2.0 / (1.0 + (-2.0 * gain[row * h + i]).exp()) - 1.0;
                    let v = (1.0 - tf) * dest[row * h + i] + tg * msg[row * h + i];
                    y[i] = v;
                    sq = v.mul_add(v, sq);
                }
                let inv = (sq / (h as f32) + eps).sqrt().recip();
                for i in 0..h {
                    exp_f32[row * h + i] = (y[i] * inv) * norm[i];
                }
            }

            let dest_t = f32_tensor(&device, &[1, m as u64, h as u64], &dest);
            let msg_t = f32_tensor(&device, &[1, m as u64, h as u64], &msg);
            let gain_t = f32_tensor(&device, &[m as u64, h as u64], &gain);
            let forget_t = f32_tensor(&device, &[m as u64, h as u64], &forget);
            let norm_f32_t = f32_tensor(&device, &[1, h as u64], &norm);
            let norm_bf16_t = bf16_tensor(&device, &[1, h as u64], &norm);

            let out_f32 = mix_norm(
                &device,
                &dest_t,
                &msg_t,
                Gates::Separate(&gain_t, &forget_t),
                &norm_f32_t,
                Element::f32(),
                eps,
            );
            assert_close(
                &format!(
                    "message_gate_mix_norm_f32({:?}, Q=1, M={m}, H={h})",
                    device.backend()
                ),
                &read_f32(&out_f32),
                &exp_f32,
                1e-5,
                1e-5,
            );

            let out_bf16 = mix_norm(
                &device,
                &dest_t,
                &msg_t,
                Gates::Separate(&gain_t, &forget_t),
                &norm_bf16_t,
                Element::bf16(),
                eps,
            );
            assert_close(
                &format!(
                    "message_gate_mix_norm_bf16({:?}, Q=1, M={m}, H={h})",
                    device.backend()
                ),
                &read_bf16(&out_bf16),
                &exp_f32,
                2e-2,
                2e-2,
            );
        }

        // Packed `[gain || forget]` (`GH = Q * 2*H, FH = 0`) with both shared (`NG = 1`)
        // and per-stream (`NG = Q`) norms and shared/split `dest` (`QD in {1, Q}`).
        for &(q_dim, qd, m, ng, h) in &[
            (3usize, 3usize, 1usize, 1usize, 256usize),
            (3, 1, 1, 1, 256),
            (3, 3, 1, 3, 256),
            (3, 3, 8, 1, 2048),
            (3, 1, 8, 3, 259),
            (3, 3, 12, 3, 256),
        ] {
            let dest = pattern(qd * m * h, 201, 1.5);
            let msg = pattern(q_dim * m * h, 203, 1.2);
            let gain = pattern(q_dim * m * h, 207, 1.0);
            let forget = pattern(q_dim * m * h, 209, 1.0);
            let norm = pattern(ng * h, 213, 1.3);

            let mut packed_gf = vec![0.0f32; m * q_dim * 2 * h];
            let mut exp_f32 = vec![0.0f32; q_dim * m * h];
            for q in 0..q_dim {
                let qd_idx = if qd == 1 { 0 } else { q };
                let nr = if ng == 1 { 0 } else { q };
                for row in 0..m {
                    let dm = (qd_idx * m + row) * h;
                    let qm = (q * m + row) * h;
                    let gf_base = row * q_dim * 2 * h + q * 2 * h;
                    packed_gf[gf_base..gf_base + h].copy_from_slice(&gain[qm..qm + h]);
                    packed_gf[gf_base + h..gf_base + 2 * h].copy_from_slice(&forget[qm..qm + h]);
                    let mut y = vec![0.0f32; h];
                    let mut sq = 0.0f32;
                    for i in 0..h {
                        let tf = 2.0 / (1.0 + (-2.0 * forget[qm + i]).exp()) - 1.0;
                        let tg = 2.0 / (1.0 + (-2.0 * gain[qm + i]).exp()) - 1.0;
                        let v = (1.0 - tf) * dest[dm + i] + tg * msg[qm + i];
                        y[i] = v;
                        sq = v.mul_add(v, sq);
                    }
                    let inv = (sq / (h as f32) + eps).sqrt().recip();
                    for i in 0..h {
                        exp_f32[qm + i] = (y[i] * inv) * norm[nr * h + i];
                    }
                }
            }

            let dest_t = f32_tensor(&device, &[qd as u64, m as u64, h as u64], &dest);
            let msg_t = f32_tensor(&device, &[q_dim as u64, m as u64, h as u64], &msg);
            let gf_t = f32_tensor(&device, &[m as u64, (q_dim * 2 * h) as u64], &packed_gf);
            let norm_f32_t = f32_tensor(&device, &[ng as u64, h as u64], &norm);
            let norm_bf16_t = bf16_tensor(&device, &[ng as u64, h as u64], &norm);

            let out_f32 = mix_norm(
                &device,
                &dest_t,
                &msg_t,
                Gates::Packed(&gf_t),
                &norm_f32_t,
                Element::f32(),
                eps,
            );
            assert_close(
                &format!(
                    "message_gate_mix_norm_packed_f32({:?}, Q={q_dim}, QD={qd}, M={m}, NG={ng}, H={h})",
                    device.backend()
                ),
                &read_f32(&out_f32),
                &exp_f32,
                1e-5,
                1e-5,
            );

            let out_bf16 = mix_norm(
                &device,
                &dest_t,
                &msg_t,
                Gates::Packed(&gf_t),
                &norm_bf16_t,
                Element::bf16(),
                eps,
            );
            assert_close(
                &format!(
                    "message_gate_mix_norm_packed_bf16({:?}, Q={q_dim}, QD={qd}, M={m}, NG={ng}, H={h})",
                    device.backend()
                ),
                &read_bf16(&out_bf16),
                &exp_f32,
                2e-2,
                2e-2,
            );
        }

        // K-fused low-rank controller (`K > 0`) parity across `Q=1` (separate w_gain/w_forget),
        // `Q=2/3` (interleaved w_gain with WF=0), M=1/15/16/17 tile boundaries, K=128,
        // partial H tiles (130, 193, 259), and Inkling 2 shape (`H = 2304, K = 64/128`).
        for &(q_dim, qd, m, ng, h, k, tail_spike) in &[
            (1usize, 1usize, 1usize, 1usize, 130usize, 64usize, false),
            (1, 1, 15, 1, 193, 128, false),
            (1, 1, 16, 1, 130, 64, false),
            (1, 1, 17, 1, 259, 128, false),
            (1, 1, 17, 1, 130, 24, false),
            (1, 1, 17, 1, 2624, 64, false),
            (1, 1, 11, 1, 2304, 64, false),
            (2, 1, 17, 1, 2304, 128, false),
            (3, 1, 19, 1, 2304, 64, false),
            (3, 3, 17, 3, 2304, 64, false),
            (3, 3, 9, 1, 130, 16, false),
            // Tail-tile RMS witness: large value ONLY in the last partial H tile on rows 7, 15, 16.
            (2, 2, 17, 1, 130, 64, true),
            (2, 2, 17, 1, 193, 128, true),
        ] {
            let mut dest = pattern(qd * m * h, 301, if tail_spike { 0.1 } else { 1.5 });
            let msg = pattern(q_dim * m * h, 307, if tail_spike { 0.1 } else { 1.2 });
            if tail_spike {
                dest[7 * h + (h - 1)] = 200.0;
                dest[15 * h + (h - 2)] = 250.0;
                dest[(m + 16) * h + (h - 1)] = 300.0;
            }
            let low = pattern(m * q_dim * k, 311, 0.4);
            let norm = pattern(ng * h, 317, 1.3);

            let low_t = bf16_tensor(&device, &[m as u64, (q_dim * k) as u64], &low);
            let low_q = read_bf16(&low_t);
            let (w_gain_t, w_forget_t, wg_q, wf_q) = if q_dim == 1 {
                let wg = pattern(h * k, 313, 0.2);
                let wf = pattern(h * k, 331, 0.2);
                let wg_t = bf16_tensor(&device, &[h as u64, k as u64], &wg);
                let wf_t = bf16_tensor(&device, &[h as u64, k as u64], &wf);
                let wg_q = read_bf16(&wg_t);
                let wf_q = read_bf16(&wf_t);
                (wg_t, Some(wf_t), wg_q, wf_q)
            } else {
                let w_gf = pattern(q_dim * 2 * h * k, 313, 0.2);
                let w_gf_t = bf16_tensor(&device, &[(q_dim * 2 * h) as u64, k as u64], &w_gf);
                let w_gf_q = read_bf16(&w_gf_t);
                (w_gf_t, None, w_gf_q, Vec::new())
            };
            let mut exp_f32 = vec![0.0f32; q_dim * m * h];
            for q in 0..q_dim {
                let qd_idx = if qd == 1 { 0 } else { q };
                let nr = if ng == 1 { 0 } else { q };
                for row in 0..m {
                    let dm = (qd_idx * m + row) * h;
                    let qm = (q * m + row) * h;
                    let l_off = row * q_dim * k + q * k;
                    let mut y = vec![0.0f32; h];
                    let mut sq = 0.0f32;
                    for i in 0..h {
                        let mut gv = 0.0f32;
                        let mut fv = 0.0f32;
                        for ki in 0..k {
                            let lv = low_q[l_off + ki];
                            if q_dim == 1 {
                                gv = lv.mul_add(wg_q[i * k + ki], gv);
                                fv = lv.mul_add(wf_q[i * k + ki], fv);
                            } else {
                                let w_off = q * 2 * h * k;
                                gv = lv.mul_add(wg_q[w_off + i * k + ki], gv);
                                fv = lv.mul_add(wg_q[w_off + (h + i) * k + ki], fv);
                            }
                        }
                        let tf = 2.0 / (1.0 + (-2.0 * fv).exp()) - 1.0;
                        let tg = 2.0 / (1.0 + (-2.0 * gv).exp()) - 1.0;
                        let v = (1.0 - tf) * dest[dm + i] + tg * msg[qm + i];
                        y[i] = v;
                        sq = v.mul_add(v, sq);
                    }
                    let inv = (sq / (h as f32) + eps).sqrt().recip();
                    for i in 0..h {
                        exp_f32[qm + i] = (y[i] * inv) * norm[nr * h + i];
                    }
                }
            }
            let dest_t = f32_tensor(&device, &[qd as u64, m as u64, h as u64], &dest);
            let msg_t = f32_tensor(&device, &[q_dim as u64, m as u64, h as u64], &msg);
            let norm_t = f32_tensor(&device, &[ng as u64, h as u64], &norm);
            let label = format!(
                "message_gate_mix_norm_fused({:?}, Q={q_dim}, QD={qd}, M={m}, NG={ng}, H={h}, K={k})",
                device.backend()
            );
            let out_fused = mix_norm(
                &device,
                &dest_t,
                &msg_t,
                Gates::Projected {
                    low: &low_t,
                    gain: &w_gain_t,
                    forget: w_forget_t.as_ref(),
                },
                &norm_t,
                Element::bf16(),
                eps,
            );
            assert_close(&label, &read_bf16(&out_fused), &exp_f32, 2e-2, 2e-2);
        }

        // Mixed-range witness for `message_gate_mix_norm`:
        // BF16 activation 65536.0 * F16 weight 2^-16 = 1.0 (must use exact F32 fallback,
        // not convert BF16 activation to F16 MMA and overflow).
        {
            let (mm, mh, mk) = (16usize, 64usize, 16usize);
            let dest = pattern(mm * mh, 401, 1.5);
            let msg = pattern(mm * mh, 409, 1.2);
            let norm = pattern(mh, 419, 1.3);
            let mut low = vec![0.0f32; mm * mk];
            let mut wg = vec![0.0f32; mh * mk];
            let mut wf = vec![0.0f32; mh * mk];
            for r in 0..mm {
                low[r * mk] = 65536.0;
            }
            let tiny_w = 1.0f32 / 65536.0;
            for i in 0..mh {
                wg[i * mk] = tiny_w;
                wf[i * mk] = -tiny_w;
            }
            let tf = (-1.0f64).tanh();
            let tg = 1.0f64.tanh();
            let mut exp_mixed = vec![0.0f32; mm * mh];
            for r in 0..mm {
                let mut y = vec![0.0f32; mh];
                let mut sq = 0.0f32;
                for i in 0..mh {
                    let v = ((1.0 - tf) * f64::from(dest[r * mh + i])
                        + tg * f64::from(msg[r * mh + i])) as f32;
                    y[i] = v;
                    sq = v.mul_add(v, sq);
                }
                let inv = (sq / (mh as f32) + eps).sqrt().recip();
                for i in 0..mh {
                    exp_mixed[r * mh + i] = (y[i] * inv) * bf16_round(norm[i]);
                }
            }
            let dest_t = f32_tensor(&device, &[1, mm as u64, mh as u64], &dest);
            let msg_t = f32_tensor(&device, &[1, mm as u64, mh as u64], &msg);
            let low_t = bf16_tensor(&device, &[mm as u64, mk as u64], &low);
            let wg_t = f16_tensor(&device, &[mh as u64, mk as u64], &wg);
            let wf_t = f16_tensor(&device, &[mh as u64, mk as u64], &wf);
            let norm_t = bf16_tensor(&device, &[1, mh as u64], &norm);
            let label = format!("message_gate_mix_norm_mixed_range({:?})", device.backend());
            let out_mixed = mix_norm(
                &device,
                &dest_t,
                &msg_t,
                Gates::Projected {
                    low: &low_t,
                    gain: &wg_t,
                    forget: Some(&wf_t),
                },
                &norm_t,
                Element::bf16(),
                eps,
            );
            assert_close(&label, &read_bf16(&out_mixed), &exp_mixed, 2e-2, 2e-2);
        }

        // Same-type F16 fused MMA path (`NW = F16, A = F16, W = F16`) at M=17, H=130, K=128.
        {
            let (mm, mh, mk) = (17usize, 130usize, 128usize);
            let dest = pattern(mm * mh, 431, 1.5);
            let msg = pattern(mm * mh, 433, 1.2);
            let low = pattern(mm * mk, 439, 0.4);
            let wg = pattern(mh * mk, 443, 0.2);
            let wf = pattern(mh * mk, 449, 0.2);
            let norm = pattern(mh, 457, 1.3);
            let low_t = f16_tensor(&device, &[mm as u64, mk as u64], &low);
            let wg_t = f16_tensor(&device, &[mh as u64, mk as u64], &wg);
            let wf_t = f16_tensor(&device, &[mh as u64, mk as u64], &wf);
            let norm_t = f16_tensor(&device, &[1, mh as u64], &norm);
            let low_q = read_f16(&low_t);
            let wg_q = read_f16(&wg_t);
            let wf_q = read_f16(&wf_t);
            let norm_q = read_f16(&norm_t);
            let mut exp_f16 = vec![0.0f32; mm * mh];
            for r in 0..mm {
                let mut y = vec![0.0f32; mh];
                let mut sq = 0.0f32;
                for i in 0..mh {
                    let mut gv = 0.0f32;
                    let mut fv = 0.0f32;
                    for ki in 0..mk {
                        let lv = low_q[r * mk + ki];
                        gv = lv.mul_add(wg_q[i * mk + ki], gv);
                        fv = lv.mul_add(wf_q[i * mk + ki], fv);
                    }
                    let tf = 2.0 / (1.0 + (-2.0 * fv).exp()) - 1.0;
                    let tg = 2.0 / (1.0 + (-2.0 * gv).exp()) - 1.0;
                    let v = (1.0 - tf) * dest[r * mh + i] + tg * msg[r * mh + i];
                    y[i] = v;
                    sq = v.mul_add(v, sq);
                }
                let inv = (sq / (mh as f32) + eps).sqrt().recip();
                for i in 0..mh {
                    exp_f16[r * mh + i] = (y[i] * inv) * norm_q[i];
                }
            }
            let dest_t = f32_tensor(&device, &[1, mm as u64, mh as u64], &dest);
            let msg_t = f32_tensor(&device, &[1, mm as u64, mh as u64], &msg);
            let out_f16 = mix_norm(
                &device,
                &dest_t,
                &msg_t,
                Gates::Projected {
                    low: &low_t,
                    gain: &wg_t,
                    forget: Some(&wf_t),
                },
                &norm_t,
                Element::f16(),
                eps,
            );
            assert_close(
                &format!(
                    "message_gate_mix_norm_fused_f16({:?}, M={mm}, H={mh}, K={mk})",
                    device.backend()
                ),
                &read_f16(&out_f16),
                &exp_f16,
                2e-2,
                2e-2,
            );
        }

        // Static non-MMA F32 fused path (`NW = F32, A = F32, W = F32`): must reserve 256 B SMEM on CUDA.
        {
            let (mm, mh, mk) = (17usize, 130usize, 64usize);
            let dest = pattern(mm * mh, 461, 1.5);
            let msg = pattern(mm * mh, 463, 1.2);
            let low = pattern(mm * mk, 467, 0.4);
            let wg = pattern(mh * mk, 479, 0.2);
            let wf = pattern(mh * mk, 487, 0.2);
            let norm = pattern(mh, 491, 1.3);
            let mut exp_f32 = vec![0.0f32; mm * mh];
            for r in 0..mm {
                let mut y = vec![0.0f32; mh];
                let mut sq = 0.0f32;
                for i in 0..mh {
                    let mut gv = 0.0f32;
                    let mut fv = 0.0f32;
                    for ki in 0..mk {
                        let lv = low[r * mk + ki];
                        gv = lv.mul_add(wg[i * mk + ki], gv);
                        fv = lv.mul_add(wf[i * mk + ki], fv);
                    }
                    let tf = 2.0 / (1.0 + (-2.0 * fv).exp()) - 1.0;
                    let tg = 2.0 / (1.0 + (-2.0 * gv).exp()) - 1.0;
                    let v = (1.0 - tf) * dest[r * mh + i] + tg * msg[r * mh + i];
                    y[i] = v;
                    sq = v.mul_add(v, sq);
                }
                let inv = (sq / (mh as f32) + eps).sqrt().recip();
                for i in 0..mh {
                    exp_f32[r * mh + i] = (y[i] * inv) * norm[i];
                }
            }
            let dest_t = f32_tensor(&device, &[1, mm as u64, mh as u64], &dest);
            let msg_t = f32_tensor(&device, &[1, mm as u64, mh as u64], &msg);
            let low_t = f32_tensor(&device, &[mm as u64, mk as u64], &low);
            let wg_t = f32_tensor(&device, &[mh as u64, mk as u64], &wg);
            let wf_t = f32_tensor(&device, &[mh as u64, mk as u64], &wf);
            let norm_t = f32_tensor(&device, &[1, mh as u64], &norm);
            let label = format!(
                "message_gate_mix_norm_fused_f32({:?}, M={mm}, H={mh}, K={mk})",
                device.backend()
            );
            let out_f32 = mix_norm(
                &device,
                &dest_t,
                &msg_t,
                Gates::Projected {
                    low: &low_t,
                    gain: &wg_t,
                    forget: Some(&wf_t),
                },
                &norm_t,
                Element::f32(),
                eps,
            );
            assert_close(&label, &read_f32(&out_f32), &exp_f32, 1e-4, 1e-4);
        }

        // Wide-stride (`> 65536`) CUDA MMA parity & launch-SMEM verification:
        // 1. `Q=1025, M=17, H=64, K=64` forces `low.stride0 = 65600 > 65536`.
        // 2. `Q=1, M=17, H=64, K=65552` forces `K, low.stride0, wg_s0, wf_s0 > 65536`.
        if device.backend() == BackendName::Cuda {
            for &(q_dim, m, h, k, low_scale) in &[
                (1025usize, 17usize, 64usize, 64usize, 0.4f32),
                (1, 17, 64, 65552, 0.05),
            ] {
                let dest = pattern(m * h, 499, 1.5);
                let msg = pattern(q_dim * m * h, 503, 1.2);
                let low = pattern(m * q_dim * k, 509, low_scale);
                let norm = pattern(h, 521, 1.3);
                let low_t = bf16_tensor(&device, &[m as u64, (q_dim * k) as u64], &low);
                assert!(
                    low_t.strides()[0] > 65536,
                    "expected low.stride0 > 65536, got {:?}",
                    low_t.strides()
                );
                let low_q = read_bf16(&low_t);
                let (w_gain_t, w_forget_t, wg_q, wf_q) = if q_dim == 1 {
                    let wg = pattern(h * k, 523, 0.05);
                    let wf = pattern(h * k, 541, 0.05);
                    let wg_t = bf16_tensor(&device, &[h as u64, k as u64], &wg);
                    let wf_t = bf16_tensor(&device, &[h as u64, k as u64], &wf);
                    let wg_q = read_bf16(&wg_t);
                    let wf_q = read_bf16(&wf_t);
                    (wg_t, Some(wf_t), wg_q, wf_q)
                } else {
                    let w_gf = pattern(q_dim * 2 * h * k, 523, 0.2);
                    let w_gf_t = bf16_tensor(&device, &[(q_dim * 2 * h) as u64, k as u64], &w_gf);
                    let w_gf_q = read_bf16(&w_gf_t);
                    (w_gf_t, None, w_gf_q, Vec::new())
                };
                let mut exp_wide = vec![0.0f32; q_dim * m * h];
                for q in 0..q_dim {
                    for row in 0..m {
                        let dm = row * h;
                        let qm = (q * m + row) * h;
                        let l_off = row * q_dim * k + q * k;
                        let mut y = vec![0.0f32; h];
                        let mut sq = 0.0f32;
                        for i in 0..h {
                            let mut gv = 0.0f32;
                            let mut fv = 0.0f32;
                            for ki in 0..k {
                                let lv = low_q[l_off + ki];
                                if q_dim == 1 {
                                    gv = lv.mul_add(wg_q[i * k + ki], gv);
                                    fv = lv.mul_add(wf_q[i * k + ki], fv);
                                } else {
                                    let w_off = q * 2 * h * k;
                                    gv = lv.mul_add(wg_q[w_off + i * k + ki], gv);
                                    fv = lv.mul_add(wg_q[w_off + (h + i) * k + ki], fv);
                                }
                            }
                            let tf = 2.0 / (1.0 + (-2.0 * fv).exp()) - 1.0;
                            let tg = 2.0 / (1.0 + (-2.0 * gv).exp()) - 1.0;
                            let v = (1.0 - tf) * dest[dm + i] + tg * msg[qm + i];
                            y[i] = v;
                            sq = v.mul_add(v, sq);
                        }
                        let inv = (sq / (h as f32) + eps).sqrt().recip();
                        for i in 0..h {
                            exp_wide[qm + i] = (y[i] * inv) * norm[i];
                        }
                    }
                }
                let dest_t = f32_tensor(&device, &[1, m as u64, h as u64], &dest);
                let msg_t = f32_tensor(&device, &[q_dim as u64, m as u64, h as u64], &msg);
                let norm_t = f32_tensor(&device, &[1, h as u64], &norm);
                let label = format!(
                    "message_gate_mix_norm_wide(Q={q_dim}, M={m}, H={h}, K={k}, low_s0={})",
                    low_t.strides()[0]
                );
                let out_wide = mix_norm(
                    &device,
                    &dest_t,
                    &msg_t,
                    Gates::Projected {
                        low: &low_t,
                        gain: &w_gain_t,
                        forget: w_forget_t.as_ref(),
                    },
                    &norm_t,
                    Element::bf16(),
                    eps,
                );
                assert_close(&label, &read_bf16(&out_wide), &exp_wide, 2e-2, 2e-2);
            }
        }
    }
}

/// Preserve zero blocks and extreme scales at actual prefill and decode shapes.
#[test]
fn cuda_projection_precision_by_row_count() {
    for device in devices() {
        if device.backend() != BackendName::Cuda {
            continue;
        }
        let (k, n) = (2304usize, 2304usize);

        // Build BF16 weight [N, K] with normal values, all-zero rows, all-zero
        // 32-col blocks, tiny BF16 values (testing `amax <= 1e-35` guard), and
        // large BF16 values (testing per-32 rescaling without overflow).
        let mut w_vals = pattern(n * k, 701, 0.5);
        // All-zero rows: 0..16, 128..144, and last 4 rows
        for r in (0..16).chain(128..144).chain((n - 4)..n) {
            for c in 0..k {
                w_vals[r * k + c] = 0.0;
            }
        }
        // All-zero 32-col blocks inside nonzero rows
        for r in 16..64 {
            for c in (0..32).chain(64..96) {
                w_vals[r * k + c] = 0.0;
            }
        }
        // Extreme scales: tiny normal BF16 (~1e-36 and ~1e-20) and large BF16 (~64.0)
        for r in 64..96 {
            for c in 0..32 {
                w_vals[r * k + c] = if c % 2 == 0 { 1e-36 } else { -1e-36 };
            }
            for c in 32..64 {
                w_vals[r * k + c] = if c % 2 == 0 { 1e-20 } else { -1e-20 };
            }
            for c in 64..96 {
                w_vals[r * k + c] = if c % 2 == 0 { 64.0 } else { -32.0 };
            }
        }
        let w_t = bf16_tensor(&device, &[n as u64, k as u64], &w_vals);

        for &m in &[1usize, 8, 48, 1024] {
            let mut x_vals = pattern(m * k, 809 + m as u32, 0.7);
            if m >= 48 {
                // All-zero activation row 0 and zero 32-col block on row 1
                for c in 0..k {
                    x_vals[c] = 0.0;
                }
                for c in 0..32 {
                    x_vals[k + c] = 0.0;
                }
            }
            let x_t = bf16_tensor(&device, &[m as u64, k as u64], &x_vals);
            let ref_out = read_bf16_or_f32(&project(
                &device,
                &x_t,
                &w_t,
                1,
                None,
                Element::f32(),
                PrecisionContract::Exact,
            ));
            let actual = read_bf16_or_f32(&project(
                &device,
                &x_t,
                &w_t,
                1,
                None,
                Element::f32(),
                PrecisionContract::default_fidelity_margin(),
            ));
            assert_eq!(actual.len(), ref_out.len());

            if m <= 16 {
                // M <= VERIFY_ROWS: decode/verify GEMV path must be bit-for-bit untouched.
                for (i, (&a, &e)) in actual.iter().zip(ref_out.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "project_rows M={m} decode/verify bit mismatch at {i}: s8={a} ref={e}"
                    );
                }
                continue;
            }

            // Compute exact per-row/col L2 norms for Seismic's `r = eps / b <= alpha = 8` check
            // (b_ij = ||x_i||_2 * ||w_j||_2 * u_bf16 / sqrt(3) where u_bf16 = 2^-8 = 1/256;
            // using standard per-element BF16 step bound ||x_i||_2 * ||w_j||_2 * 2^-8).
            let mut x_norm2 = vec![0.0f64; m];
            for r in 0..m {
                let mut s = 0.0f64;
                for c in 0..k {
                    let v = bf16_round(x_vals[r * k + c]) as f64;
                    s += v * v;
                }
                x_norm2[r] = s.sqrt();
            }
            let mut w_norm2 = vec![0.0f64; n];
            for r in 0..n {
                let mut s = 0.0f64;
                for c in 0..k {
                    let v = bf16_round(w_vals[r * k + c]) as f64;
                    s += v * v;
                }
                w_norm2[r] = s.sqrt();
            }

            let mut sum_sq_err = 0.0f64;
            let mut sum_sq_ref = 0.0f64;
            let mut max_abs_err = 0.0f32;
            let mut max_alpha_ratio = 0.0f64;
            let u_bf16 = 1.0f64 / 256.0f64;
            for r in 0..m {
                for c in 0..n {
                    let idx = r * n + c;
                    let a = actual[idx];
                    let e = ref_out[idx];
                    assert!(
                        a.is_finite(),
                        "project_rows M={m} non-finite at ({r},{c}): {a}"
                    );
                    if r == 0 || c < 16 || (128..144).contains(&c) || c >= n - 4 {
                        assert_eq!(a, 0.0, "project_rows M={m} zero row/col ({r},{c}) got {a}");
                    }
                    let diff = (a - e).abs();
                    if diff > max_abs_err {
                        max_abs_err = diff;
                    }
                    let b = x_norm2[r] * w_norm2[c] * u_bf16;
                    if b > 1e-12 {
                        let ratio = (diff as f64) / b;
                        if ratio > max_alpha_ratio {
                            max_alpha_ratio = ratio;
                        }
                    }
                    sum_sq_err += (diff as f64) * (diff as f64);
                    sum_sq_ref += (e as f64) * (e as f64);
                }
            }
            let rms_rel = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
            assert!(
                rms_rel < 0.015,
                "project_rows(M={m}, K={k}, N={n}) fidelity RMS rel err {rms_rel:.5} >= 0.015 (max_abs={max_abs_err:.4}, max_r={max_alpha_ratio:.2})"
            );
            assert!(
                max_alpha_ratio <= 8.0,
                "project_rows(M={m}, K={k}, N={n}) fidelity max r={max_alpha_ratio:.2} > alpha=8.0"
            );
        }

        // Segmented prefill (`project_segments`, 2-way BF16 at M=8 verify and M=1024 prefill)
        let w1_vals = pattern(n * k, 709, 0.5);
        let w1_t = bf16_tensor(&device, &[n as u64, k as u64], &w1_vals);
        for &m in &[8usize, 1024] {
            let x_vals = pattern(m * k, 911 + m as u32, 0.7);
            let x_t = bf16_tensor(&device, &[m as u64, k as u64], &x_vals);
            let run = |precision| {
                segments(
                    &device,
                    &x_t,
                    &[&w_t, &w1_t],
                    &[None, None],
                    Element::f32(),
                    precision,
                )
            };
            let ref_out = run(PrecisionContract::Exact);
            let actual = run(PrecisionContract::default_fidelity_margin());
            for (seg_idx, (got_t, exp_t)) in actual.iter().zip(&ref_out).enumerate() {
                let got = read_f32(got_t);
                let exp = read_f32(exp_t);
                if m <= 16 {
                    for (i, (&a, &e)) in got.iter().zip(exp.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            e.to_bits(),
                            "project_segments.seg{seg_idx} M={m} decode/verify bit mismatch at {i}"
                        );
                    }
                    continue;
                }
                let mut sum_sq_err = 0.0f64;
                let mut sum_sq_ref = 0.0f64;
                for (i, (&a, &e)) in got.iter().zip(exp.iter()).enumerate() {
                    assert!(
                        a.is_finite(),
                        "project_segments.seg{seg_idx} M={m} non-finite at {i}: {a}"
                    );
                    let d = (a - e) as f64;
                    sum_sq_err += d * d;
                    sum_sq_ref += (e as f64) * (e as f64);
                }
                let rms_rel = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                assert!(
                    rms_rel < 0.015,
                    "project_segments.seg{seg_idx}(M={m}, K={k}, N={n}) fidelity RMS rel err {rms_rel:.5} >= 0.015"
                );
            }
        }
    }
}

/// Repeat projections across M=4, 5 and 8 to catch nondeterministic races.
#[test]
fn metal_project_segments_row_boundary_parity() {
    use seismic_lang::{lattice::RoundingCells, types::DType};

    let cells = RoundingCells::of(DType::BF16).unwrap();
    let (k, n0, n1, n2) = (2304usize, 3072usize, 3072usize, 384usize);

    for device in devices() {
        if device.backend() != BackendName::Metal {
            continue;
        }
        let w0_t = bf16_tensor(&device, &[n0 as u64, k as u64], &pattern(n0 * k, 301, 0.5));
        let w1_t = bf16_tensor(&device, &[n1 as u64, k as u64], &pattern(n1 * k, 307, 0.5));
        let w2_t = bf16_tensor(&device, &[n2 as u64, k as u64], &pattern(n2 * k, 311, 0.5));
        for &m in &[4usize, 5, 8] {
            let src_t = bf16_tensor(
                &device,
                &[m as u64, k as u64],
                &pattern(m * k, 401 + m as u32, 1.0),
            );
            let run = |precision| {
                segments(
                    &device,
                    &src_t,
                    &[&w0_t, &w1_t, &w2_t],
                    &[None, None, None],
                    Element::bf16(),
                    precision,
                )
            };
            let ref_out = run(PrecisionContract::Exact);
            let ref_bytes: [Vec<u8>; 3] = [
                ref_out[0].read_to_host().unwrap(),
                ref_out[1].read_to_host().unwrap(),
                ref_out[2].read_to_host().unwrap(),
            ];
            let seg_ns = [n0, n1, n2];
            for (seg_idx, (bytes, &n)) in ref_bytes.iter().zip(seg_ns.iter()).enumerate() {
                assert_eq!(
                    bytes.len(),
                    m * n * 2,
                    "M={m} seg{seg_idx} ref byte len mismatch"
                );
            }

            let mut worst_max_abs = [0.0f64; 3];
            let mut worst_r_bf16 = [0.0f64; 3];
            for rep in 0..5usize {
                let cand_out = run(PrecisionContract::default_fidelity_margin());
                let cand_bytes: [Vec<u8>; 3] = [
                    cand_out[0].read_to_host().unwrap(),
                    cand_out[1].read_to_host().unwrap(),
                    cand_out[2].read_to_host().unwrap(),
                ];

                for seg_idx in 0..3 {
                    let n = seg_ns[seg_idx];
                    assert_eq!(
                        cand_bytes[seg_idx].len(),
                        m * n * 2,
                        "M={m} rep={rep} seg{seg_idx} cand byte len mismatch"
                    );
                    let mut error_power = 0.0f64;
                    let mut step_power = 0.0f64;
                    let mut max_abs_err = 0.0f64;

                    for (elem_idx, (cb, rb)) in cand_bytes[seg_idx]
                        .chunks_exact(2)
                        .zip(ref_bytes[seg_idx].chunks_exact(2))
                        .enumerate()
                    {
                        let c_u16 = u16::from_le_bytes([cb[0], cb[1]]);
                        let r_u16 = u16::from_le_bytes([rb[0], rb[1]]);
                        let c_val = f32::from_bits(u32::from(c_u16) << 16);
                        let r_val = f32::from_bits(u32::from(r_u16) << 16);
                        assert!(
                            r_val.is_finite(),
                            "M={m} rep={rep} seg{seg_idx} elem={elem_idx} (row={}, col={}) ref non-finite: {r_val} (bits=0x{r_u16:04x})",
                            elem_idx / n,
                            elem_idx % n
                        );
                        assert!(
                            c_val.is_finite(),
                            "M={m} rep={rep} seg{seg_idx} elem={elem_idx} (row={}, col={}) cand non-finite: {c_val} (bits=0x{c_u16:04x}, ref={r_val})",
                            elem_idx / n,
                            elem_idx % n
                        );
                        let diff = (f64::from(c_val) - f64::from(r_val)).abs();
                        if diff > max_abs_err {
                            max_abs_err = diff;
                        }
                        error_power += diff * diff;
                        let w = cells
                            .width(u32::from(r_u16))
                            .expect("finite bf16 has rounding cell width");
                        step_power += w * w / 12.0;
                    }

                    let r_bf16 = if error_power == 0.0 {
                        0.0
                    } else {
                        (error_power / step_power.max(f64::MIN_POSITIVE)).sqrt()
                    };
                    if max_abs_err > worst_max_abs[seg_idx] {
                        worst_max_abs[seg_idx] = max_abs_err;
                    }
                    if r_bf16 > worst_r_bf16[seg_idx] {
                        worst_r_bf16[seg_idx] = r_bf16;
                    }
                    assert!(
                        r_bf16 <= 8.0,
                        "metal_project_segments_matrix_from_5_parity M={m} rep={rep} seg{seg_idx}: r_bf16={r_bf16:.4} > 8.0 (max_abs_err={max_abs_err:.6})"
                    );
                }
            }

            for seg_idx in 0..3 {
                eprintln!(
                    "metal_project_segments_matrix_from_5_parity M={m} seg{seg_idx} (N={}): worst_max_abs={:.6}, worst_r_bf16={:.4} (5 reps)",
                    seg_ns[seg_idx], worst_max_abs[seg_idx], worst_r_bf16[seg_idx]
                );
            }
        }
    }
}

/// Bidirectional fresh rows plus optional history and cache append.
#[test]
fn metal_attention_kv_fresh_parity() {
    use seismic_lang::{lattice::RoundingCells, types::DType};

    let cells = RoundingCells::of(DType::BF16).unwrap();
    let (kv, g, p, s) = (8usize, 4usize, 64usize, 0usize);
    let w = 2 * p + s; // 128
    let q_heads = kv * g; // 32
    let slab_rows = 64u64;
    let eps = 1e-6f32;
    let scale = 1.0f32 / (w as f32).sqrt();

    for device in devices() {
        if device.backend() != BackendName::Metal {
            continue;
        }
        let charges = Charges::tally(&device);
        let q_norm_t = f32_tensor(&device, &[w as u64], &pattern(w, 501, 1.2));
        let k_norm_t = f32_tensor(&device, &[w as u64], &pattern(w, 503, 1.2));
        let rot_comp_t = indices(&device, &vec![0; p]);
        let rot_freq_vals: Vec<f32> = (0..p)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / w as f32))
            .collect();
        let rot_freq_t = f32_tensor(&device, &[p as u64], &rot_freq_vals);
        let rot_amp_t = f32_tensor(&device, &[p as u64], &vec![1.0f32; p]);
        // Includes the 1-slab boundary case `(M=8, t_cap=64, visible=[58, 64], fresh=[0, 8])`:
        // the mixed tile starts at row 58 of a single 64-row slab, so trailing fresh-only
        // stripes (`simd >= 3`) have `stripe_history == 0` with `held.first + offset >= 64`
        // (past the 1-slab table), exercising zero-access empty-history tile loading.
        for &(m, t_cap, vis_lo, vis_hi, do_append) in &[
            (1usize, 256usize, 0usize, 73usize, true),
            (8, 256, 0, 0, true),
            (8, 256, 0, 73, true),
            (8, 64, 58, 64, false),
        ] {
            let seed_tag = (m + vis_lo + vis_hi) as u32;
            let query_t = bf16_tensor(
                &device,
                &[m as u64, kv as u64, g as u64, w as u64],
                &pattern(m * q_heads * w, 601 + seed_tag, 0.8),
            );
            let key_t = bf16_tensor(
                &device,
                &[m as u64, kv as u64, w as u64],
                &pattern(m * kv * w, 613 + seed_tag, 0.8),
            );
            let val_t = bf16_tensor(
                &device,
                &[m as u64, kv as u64, w as u64],
                &pattern(m * kv * w, 617 + seed_tag, 0.8),
            );

            let mut coords = vec![0i32; m * 4];
            let mut visible = vec![0i32; m * 1 * 2];
            let mut fresh = vec![0i32; m * 2];
            let mut destinations = vec![0i32; m];
            for row in 0..m {
                coords[row * 4] = (vis_hi + row) as i32;
                visible[row * 2] = vis_lo as i32;
                visible[row * 2 + 1] = vis_hi as i32;
                // Bidirectional DFlash 2 attention over all M fresh tokens.
                fresh[row * 2] = 0;
                fresh[row * 2 + 1] = m as i32;
                destinations[row] = if do_append { (vis_hi + row) as i32 } else { -1 };
            }
            let coords_t = i32_tensor(&device, &[m as u64, 4], &coords);
            let visible_t = ranges(&device, &[m as u64, 1], &visible);
            let fresh_t = ranges(&device, &[m as u64], &fresh);
            let dest_t = i32_tensor(&device, &[m as u64], &destinations);

            let mut h_key_init = vec![0.0f32; t_cap * kv * w];
            let mut h_val_init = vec![0.0f32; t_cap * kv * w];
            if vis_hi > vis_lo {
                let len = (vis_hi - vis_lo) * kv * w;
                h_key_init[vis_lo * kv * w..vis_hi * kv * w]
                    .copy_from_slice(&pattern(len, 701, 0.8));
                h_val_init[vis_lo * kv * w..vis_hi * kv * w]
                    .copy_from_slice(&pattern(len, 709, 0.8));
            }

            let (_slabs_ref, mut arenas_ref) = slab_arenas(
                &device,
                t_cap,
                slab_rows,
                &[
                    Arena {
                        element: Element::bf16(),
                        bank_shape: vec![kv as u64, w as u64],
                        values: &h_key_init,
                    },
                    Arena {
                        element: Element::bf16(),
                        bank_shape: vec![kv as u64, w as u64],
                        values: &h_val_init,
                    },
                ],
                false,
            );
            let mut hk_ref = arenas_ref.remove(0);
            let mut hv_ref = arenas_ref.remove(0);

            let run = |history_k: &mut Tensor, history_v: &mut Tensor, precision| {
                let mut out = Tensor::zeros(
                    &charges,
                    Element::bf16(),
                    &[m as u64, kv as u64, g as u64, w as u64],
                )
                .unwrap();
                check::<attention_kv::Entry>(
                    &device,
                    &attention_kv::Spec {
                        rotary_layout: attention_kv::RotaryLayout::HalfSplit,
                        rotary_placement: attention_kv::RotaryPlacement::Leading,
                        output_rotary: false,
                        stored_key_value: false,
                        key_rounding: false,
                        gate_fn: attention_kv::GateFunction::Sigmoid,
                        interleaved_gate: false,
                        a: Element::bf16(),
                        k: Element::bf16(),
                        v: Element::bf16(),
                        has_gate: false,
                        has_fresh_k: true,
                        has_fresh_v: true,
                        has_query_norm: true,
                        has_key_norm: true,
                        has_value_norm: false,
                        has_sinks: false,
                        has_selection: false,
                        has_selected_rows: false,
                        has_selected: false,
                        has_history_v: true,
                        precision,
                    },
                    &attention_kv::Args {
                        q: &query_t,
                        gate: None,
                        fresh_k: Some(&key_t),
                        fresh_v: Some(&val_t),
                        query_norm: Some(&q_norm_t),
                        key_norm: Some(&k_norm_t),
                        value_norm: None,
                        sinks: None,
                        rotary_components: CertifiedTensor::host(&rot_comp_t),
                        rotary_frequencies: &rot_freq_t,
                        rotary_amplitudes: &rot_amp_t,
                        coordinates: &coords_t,
                        visible: CertifiedTensor::host(&visible_t),
                        fresh: CertifiedTensor::host(&fresh_t),
                        selection: None,
                        selected_rows: None,
                        selected: None,
                        destinations: CertifiedTensor::host(&dest_t),
                        history_k,
                        history_v: Some(history_v),
                        slab_rows: slab_rows as u32,
                        selected_slab_rows: 1,
                        block_rows: 1,
                        eps,
                        block: 0,
                        element: 0,
                        rounding_scale: 0,
                        amax_floor: 0.,
                        scale,
                        out: &mut out,
                    },
                    &[
                        ("S", s as u64),
                        ("I", 0),
                        ("U", 0),
                        ("B", 0),
                        ("KS", 0),
                        ("TS", 0),
                    ],
                );
                out
            };
            let ref_out = run(&mut hk_ref, &mut hv_ref, PrecisionContract::Exact);
            let ref_bytes = ref_out.read_to_host().unwrap();
            assert_eq!(ref_bytes.len(), m * q_heads * w * 2);

            let (_slabs_cand, mut arenas_cand) = slab_arenas(
                &device,
                t_cap,
                slab_rows,
                &[
                    Arena {
                        element: Element::bf16(),
                        bank_shape: vec![kv as u64, w as u64],
                        values: &h_key_init,
                    },
                    Arena {
                        element: Element::bf16(),
                        bank_shape: vec![kv as u64, w as u64],
                        values: &h_val_init,
                    },
                ],
                false,
            );
            let mut hk_cand = arenas_cand.remove(0);
            let mut hv_cand = arenas_cand.remove(0);

            let mut worst_max_abs = 0.0f64;
            let mut worst_r_bf16 = 0.0f64;
            for rep in 0..5usize {
                let cand_out = run(
                    &mut hk_cand,
                    &mut hv_cand,
                    PrecisionContract::default_fidelity_margin(),
                );
                let cand_bytes = cand_out.read_to_host().unwrap();
                assert_eq!(cand_bytes.len(), m * q_heads * w * 2);

                let mut error_power = 0.0f64;
                let mut step_power = 0.0f64;
                let mut max_abs_err = 0.0f64;
                for (elem_idx, (cb, rb)) in cand_bytes
                    .chunks_exact(2)
                    .zip(ref_bytes.chunks_exact(2))
                    .enumerate()
                {
                    let c_u16 = u16::from_le_bytes([cb[0], cb[1]]);
                    let r_u16 = u16::from_le_bytes([rb[0], rb[1]]);
                    let c_val = f32::from_bits(u32::from(c_u16) << 16);
                    let r_val = f32::from_bits(u32::from(r_u16) << 16);
                    assert!(
                        r_val.is_finite(),
                        "attention_kv M={m} T={t_cap} vis=[{vis_lo},{vis_hi}] rep={rep} elem={elem_idx} ref non-finite: {r_val} (bits=0x{r_u16:04x})"
                    );
                    assert!(
                        c_val.is_finite(),
                        "attention_kv M={m} T={t_cap} vis=[{vis_lo},{vis_hi}] rep={rep} elem={elem_idx} cand non-finite: {c_val} (bits=0x{c_u16:04x}, ref={r_val})"
                    );
                    let diff = (f64::from(c_val) - f64::from(r_val)).abs();
                    if diff > max_abs_err {
                        max_abs_err = diff;
                    }
                    error_power += diff * diff;
                    let cw = cells
                        .width(u32::from(r_u16))
                        .expect("finite bf16 has rounding cell width");
                    step_power += cw * cw / 12.0;
                }
                let r_bf16 = if error_power == 0.0 {
                    0.0
                } else {
                    (error_power / step_power.max(f64::MIN_POSITIVE)).sqrt()
                };
                if max_abs_err > worst_max_abs {
                    worst_max_abs = max_abs_err;
                }
                if r_bf16 > worst_r_bf16 {
                    worst_r_bf16 = r_bf16;
                }
                assert!(
                    r_bf16 <= 8.0,
                    "metal_attention_kv_f1_matrix_1_parity M={m} T={t_cap} vis=[{vis_lo},{vis_hi}] rep={rep}: r_bf16={r_bf16:.4} > 8.0 (max_abs_err={max_abs_err:.6})"
                );
            }

            eprintln!(
                "metal_attention_kv_f1_matrix_1_parity M={m} T={t_cap} vis=[{vis_lo},{vis_hi}]: worst_max_abs={worst_max_abs:.6}, worst_r_bf16={worst_r_bf16:.4} (5 reps)"
            );
        }
    }
}

/// Repeated grouped projections with ragged vocabulary and short sequences.
#[test]
fn metal_block_attention_projection_parity() {
    use seismic_lang::{lattice::RoundingCells, types::DType};
    let cells = RoundingCells::of(DType::BF16).unwrap();

    for device in devices() {
        if device.backend() != BackendName::Metal {
            continue;
        }
        let row_cases: Vec<(&str, u64, u64, u64, Element, usize)> = vec![
            ("G3_down_M8", 3, 4608, 64, Element::bf16(), 8),
            ("G3_gf_M8", 3, 64, 4608, Element::f32(), 8),
            ("G1_lm_M8", 1, 2304, 200058, Element::f32(), 8),
            ("G1_lm_M1", 1, 2304, 200058, Element::f32(), 1),
            ("G1_o_M1", 1, 3072, 2304, Element::bf16(), 1),
            ("G1_sink_M8", 1, 2304, 24, Element::f32(), 8),
            ("G1_sink_M1", 1, 2304, 24, Element::f32(), 1),
            ("G1_kv_M8", 1, 2304, 1024, Element::bf16(), 8),
            ("G1_kv_M3", 1, 2304, 1024, Element::bf16(), 3),
            ("G1_kv_M4", 1, 2304, 1024, Element::bf16(), 4),
            ("G1_sink_M3", 1, 2304, 24, Element::f32(), 3),
            ("G1_sink_M4", 1, 2304, 24, Element::f32(), 4),
            ("G1_down_M4", 1, 4608, 64, Element::bf16(), 4),
            ("G1_down_M8", 1, 4608, 64, Element::bf16(), 8),
        ];

        for (label, g, k, n, y_elem, m) in row_cases {
            let src_t = bf16_tensor(
                &device,
                &[m as u64, g * k],
                &pattern(m * (g * k) as usize, 311, 1.0),
            );
            let w_t = bf16_tensor(
                &device,
                &[g * n, k],
                &pattern((g * n * k) as usize, 313, 0.5),
            );
            let ref_out = project(
                &device,
                &src_t,
                &w_t,
                g,
                None,
                y_elem,
                PrecisionContract::Exact,
            );
            let ref_vals = read_bf16_or_f32(&ref_out);

            let mut worst_r = 0.0f64;
            let mut worst_abs = 0.0f64;
            for rep in 0..5usize {
                let cand_out = project(
                    &device,
                    &src_t,
                    &w_t,
                    g,
                    None,
                    y_elem,
                    PrecisionContract::default_fidelity_margin(),
                );
                let cand_vals = read_bf16_or_f32(&cand_out);
                assert_eq!(cand_vals.len(), ref_vals.len());
                let mut err_pow = 0.0f64;
                let mut step_pow = 0.0f64;
                for (i, (&c, &r)) in cand_vals.iter().zip(ref_vals.iter()).enumerate() {
                    assert!(
                        r.is_finite(),
                        "{label} rep={rep} idx={i} ref non-finite: {r}"
                    );
                    assert!(
                        c.is_finite(),
                        "{label} rep={rep} idx={i} cand non-finite: {c} (ref={r})"
                    );
                    let d = (f64::from(c) - f64::from(r)).abs();
                    if d > worst_abs {
                        worst_abs = d;
                    }
                    err_pow += d * d;
                    let r_bits = (bf16_round(r).to_bits() >> 16) & 0xffff;
                    let cw = cells.width(r_bits).unwrap();
                    step_pow += cw * cw / 12.0;
                }
                let r_bf16 = if err_pow == 0.0 {
                    0.0
                } else {
                    (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt()
                };
                if r_bf16 > worst_r {
                    worst_r = r_bf16;
                }
                assert!(
                    r_bf16 <= 8.0,
                    "metal_wave14_block_attn_res_winners_parity {label} rep={rep}: r_bf16={r_bf16:.4} > 8.0 (max_abs={worst_abs:.6})"
                );
            }
            eprintln!(
                "metal_wave14_winners {label}: worst_abs={worst_abs:.6}, worst_r_bf16={worst_r:.4}"
            );
        }

        let seg_cases: Vec<(&str, u64, [u64; 4], Element, usize)> = vec![
            ("seg_gf_M8", 64, [2304, 2304, 0, 0], Element::f32(), 8),
            ("seg_qgr_M1", 2304, [3072, 3072, 384, 0], Element::bf16(), 1),
            ("seg_kv_M8", 2304, [1024, 1024, 0, 0], Element::bf16(), 8),
        ];
        for (label, k, ns, y_elem, m) in seg_cases {
            let src_t = bf16_tensor(&device, &[m as u64, k], &pattern(m * k as usize, 401, 1.0));
            let weights = ns
                .into_iter()
                .take_while(|n| *n != 0)
                .enumerate()
                .map(|(idx, n)| {
                    bf16_tensor(
                        &device,
                        &[n, k],
                        &pattern((n * k) as usize, 403 + 2 * idx as u32, 0.5),
                    )
                })
                .collect::<Vec<_>>();
            let run = |precision| {
                segments(
                    &device,
                    &src_t,
                    &weights.iter().collect::<Vec<_>>(),
                    &vec![None; weights.len()],
                    y_elem,
                    precision,
                )
                .iter()
                .map(read_bf16_or_f32)
                .collect::<Vec<_>>()
            };
            let ref_segs = run(PrecisionContract::Exact);
            let mut worst_r = 0.0f64;
            let mut worst_abs = 0.0f64;
            for rep in 0..5usize {
                let cand_segs = run(PrecisionContract::default_fidelity_margin());
                for s in 0..ref_segs.len() {
                    if ns[s] == 0 {
                        continue;
                    }
                    let mut err_pow = 0.0f64;
                    let mut step_pow = 0.0f64;
                    for (i, (&c, &r)) in cand_segs[s].iter().zip(ref_segs[s].iter()).enumerate() {
                        assert!(
                            r.is_finite(),
                            "{label}.s{s} rep={rep} idx={i} ref non-finite: {r}"
                        );
                        assert!(
                            c.is_finite(),
                            "{label}.s{s} rep={rep} idx={i} cand non-finite: {c} (ref={r})"
                        );
                        let d = (f64::from(c) - f64::from(r)).abs();
                        if d > worst_abs {
                            worst_abs = d;
                        }
                        err_pow += d * d;
                        let r_bits = (bf16_round(r).to_bits() >> 16) & 0xffff;
                        let cw = cells.width(r_bits).unwrap();
                        step_pow += cw * cw / 12.0;
                    }
                    let r_bf16 = if err_pow == 0.0 {
                        0.0
                    } else {
                        (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt()
                    };
                    if r_bf16 > worst_r {
                        worst_r = r_bf16;
                    }
                    assert!(
                        r_bf16 <= 8.0,
                        "metal_wave14_block_attn_res_winners_parity {label}.s{s} rep={rep}: r_bf16={r_bf16:.4} > 8.0 (max_abs={worst_abs:.6})"
                    );
                }
            }
            eprintln!(
                "metal_wave14_winners {label}: worst_abs={worst_abs:.6}, worst_r_bf16={worst_r:.4}"
            );
        }
    }
}

/// Check adversarial cancellation and the production BF16 rounding bound.
#[test]
fn cuda_prefill_precision_parity() {
    use seismic_lang::lattice::RoundingCells;
    use seismic_lang::types::DType;

    let cells = RoundingCells::of(DType::BF16).unwrap();
    for device in devices() {
        if device.backend() != BackendName::Cuda {
            continue;
        }
        // 1. project_rows at normal and large adversarial activation scale
        for (label, m, k, n, x_scale, w_scale) in [
            (
                "rows_normal_M128",
                128usize,
                2304u64,
                1024u64,
                1.0f32,
                0.25f32,
            ),
            (
                "rows_large_M128",
                128usize,
                2304u64,
                1024u64,
                10.0f32,
                0.5f32,
            ),
            (
                "rows_wide_M256",
                256usize,
                3072u64,
                2304u64,
                2.0f32,
                0.25f32,
            ),
        ] {
            let src_t = bf16_tensor(
                &device,
                &[m as u64, k],
                &pattern(m * k as usize, 401, x_scale),
            );
            let w_t = bf16_tensor(&device, &[n, k], &pattern((n * k) as usize, 403, w_scale));
            let ref_vals = read_bf16_or_f32(&project(
                &device,
                &src_t,
                &w_t,
                1,
                None,
                Element::bf16(),
                PrecisionContract::Exact,
            ));
            let cand_vals = read_bf16_or_f32(&project(
                &device,
                &src_t,
                &w_t,
                1,
                None,
                Element::bf16(),
                PrecisionContract::default_fidelity_margin(),
            ));
            let mut err_pow = 0.0f64;
            let mut step_pow = 0.0f64;
            let mut worst_abs = 0.0f64;
            for (i, (&c, &r)) in cand_vals.iter().zip(ref_vals.iter()).enumerate() {
                assert!(
                    r.is_finite() && c.is_finite(),
                    "{label} idx={i} non-finite c={c} r={r}"
                );
                let d = (f64::from(c) - f64::from(r)).abs();
                worst_abs = worst_abs.max(d);
                err_pow += d * d;
                let r_bits = (bf16_round(r).to_bits() >> 16) & 0xffff;
                let cw = cells.width(r_bits).unwrap();
                step_pow += cw * cw / 12.0;
            }
            let r_bf16 = if err_pow == 0.0 {
                0.0
            } else {
                (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt()
            };
            eprintln!("cuda_op1_f16acc {label}: worst_abs={worst_abs:.6}, r_bf16={r_bf16:.4}");
            assert!(r_bf16 <= 8.0, "{label}: r_bf16={r_bf16:.4} > 8.0");
        }

        // 2. project_segments (Inkling 2 Mini QKV [3072, 1024, 1024])
        {
            let (m, k, ns) = (128usize, 2304u64, [3072u64, 1024, 1024, 0]);
            let src_t = bf16_tensor(&device, &[m as u64, k], &pattern(m * k as usize, 411, 2.0));
            let w0_t = bf16_tensor(
                &device,
                &[ns[0], k],
                &pattern((ns[0] * k) as usize, 413, 0.25),
            );
            let w1_t = bf16_tensor(
                &device,
                &[ns[1], k],
                &pattern((ns[1] * k) as usize, 415, 0.25),
            );
            let w2_t = bf16_tensor(
                &device,
                &[ns[2], k],
                &pattern((ns[2] * k) as usize, 417, 0.25),
            );
            let run = |precision| {
                segments(
                    &device,
                    &src_t,
                    &[&w0_t, &w1_t, &w2_t],
                    &[None, None, None],
                    Element::bf16(),
                    precision,
                )
            };
            let ref_out = run(PrecisionContract::Exact);
            let cand_out = run(PrecisionContract::default_fidelity_margin());
            let ref_segs = [
                read_bf16_or_f32(&ref_out[0]),
                read_bf16_or_f32(&ref_out[1]),
                read_bf16_or_f32(&ref_out[2]),
            ];
            let cand_segs = [
                read_bf16_or_f32(&cand_out[0]),
                read_bf16_or_f32(&cand_out[1]),
                read_bf16_or_f32(&cand_out[2]),
            ];
            for s in 0..3 {
                let mut err_pow = 0.0f64;
                let mut step_pow = 0.0f64;
                let mut worst_abs = 0.0f64;
                for (i, (&c, &r)) in cand_segs[s].iter().zip(ref_segs[s].iter()).enumerate() {
                    assert!(
                        r.is_finite() && c.is_finite(),
                        "seg.s{s} idx={i} non-finite c={c} r={r}"
                    );
                    let d = (f64::from(c) - f64::from(r)).abs();
                    worst_abs = worst_abs.max(d);
                    err_pow += d * d;
                    let r_bits = (bf16_round(r).to_bits() >> 16) & 0xffff;
                    let cw = cells.width(r_bits).unwrap();
                    step_pow += cw * cw / 12.0;
                }
                let r_bf16 = if err_pow == 0.0 {
                    0.0
                } else {
                    (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt()
                };
                eprintln!(
                    "cuda_op1_f16acc seg_qkv.s{s}: worst_abs={worst_abs:.6}, r_bf16={r_bf16:.4}"
                );
                assert!(r_bf16 <= 8.0, "seg_qkv.s{s}: r_bf16={r_bf16:.4} > 8.0");
            }
        }

        // 3. Cancellation across multiple reduction blocks.
        // With BF16 A=16 and W=+16 for cols [0..512) and -16 for cols [512..1024),
        // each 64-product k-block accumulates +-16384 (exact in FP16) before widening
        // to FP32, so the full dot product cancels exactly to 0.0 instead of
        // overflowing FP16 (65504) across multiple k-blocks.
        {
            let (m, k, n) = (256usize, 1024u64, 256u64);
            let src_vals = vec![16.0f32; m * k as usize];
            let mut w_vals = vec![0.0f32; (n * k) as usize];
            for row in 0..n as usize {
                let row_off = row * k as usize;
                for col in 0..512 {
                    w_vals[row_off + col] = 16.0;
                }
                for col in 512..1024 {
                    w_vals[row_off + col] = -16.0;
                }
            }
            let src_t = bf16_tensor(&device, &[m as u64, k], &src_vals);
            let w_t = bf16_tensor(&device, &[n, k], &w_vals);
            let ref_vals = read_bf16_or_f32(&project(
                &device,
                &src_t,
                &w_t,
                1,
                None,
                Element::bf16(),
                PrecisionContract::Exact,
            ));
            let cand_vals = read_bf16_or_f32(&project(
                &device,
                &src_t,
                &w_t,
                1,
                None,
                Element::bf16(),
                PrecisionContract::default_fidelity_margin(),
            ));
            for (i, (&c, &r)) in cand_vals.iter().zip(ref_vals.iter()).enumerate() {
                assert!(
                    r == 0.0 && c == 0.0,
                    "cancellation_witness idx={i} c={c} r={r}"
                );
            }
        }
    }
}

#[test]
#[ignore = "timing at shape"]
fn cuda_message_gate_bench() {
    use seismic::measure::{Pending, Work};
    for device in devices() {
        if device.backend() != BackendName::Cuda {
            continue;
        }
        let charges = Charges::tally(&device);
        fn measure<E: seismic::kernel::DirectEntry>(
            device: &Device,
            spec: E::Spec,
            args: E::Args<'_>,
            k: usize,
        ) -> seismic::Point
        where
            for<'a> E::OutputArgs<'a>: Default,
        {
            let kernel = device.prepare_kernel::<E>(&spec).unwrap();
            E::validate_optional_ports(&spec, &args).unwrap();
            let outputs = E::OutputArgs::default();
            let mut encoded = E::bind_args(&args, Some(&outputs));
            encoded.push_dim("K", k.max(1) as u64);
            let mut batch = device.batch();
            batch
                .enqueue_encoded(&kernel.bind_encoded(&encoded).unwrap(), &encoded)
                .unwrap();
            batch
                .into_measurement(&Charges::tally(device), seismic::GraphTiming::Device, 1)
                .unwrap()
        }
        let eps = 1e-6;
        let a = Element::bf16();

        for &(q_dim, qd, m, ng, h, k) in &[
            (1usize, 1usize, 3821usize, 1usize, 2304usize, 64usize),
            (1, 1, 3821, 1, 2304, 128),
            (2, 1, 3821, 1, 2304, 64),
            (3, 1, 3821, 1, 2304, 64),
            (1, 1, 1, 1, 2304, 0),
            (1, 1, 1, 1, 2304, 64),
        ] {
            let dest_t = f32_tensor(
                &device,
                &[qd as u64, m as u64, h as u64],
                &pattern(qd * m * h, 11, 1.5),
            );
            let msg_t = f32_tensor(
                &device,
                &[q_dim as u64, m as u64, h as u64],
                &pattern(q_dim * m * h, 13, 1.2),
            );
            let norm_t = bf16_tensor(&device, &[ng as u64, h as u64], &pattern(ng * h, 17, 1.3));
            let gain = (k == 0)
                .then(|| f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 19, 1.)));
            let forget = (k == 0)
                .then(|| f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 23, 1.)));
            let low = (k > 0).then(|| {
                bf16_tensor(
                    &device,
                    &[m as u64, (q_dim * k) as u64],
                    &pattern(m * q_dim * k, 19, 0.4),
                )
            });
            let separate = k > 0 && q_dim == 1;
            let interleaved = q_dim > 1;
            let gain_sep = separate
                .then(|| bf16_tensor(&device, &[h as u64, k as u64], &pattern(h * k, 23, 0.2)));
            let forget_sep = separate
                .then(|| bf16_tensor(&device, &[h as u64, k as u64], &pattern(h * k, 29, 0.2)));
            let both = interleaved.then(|| {
                bf16_tensor(
                    &device,
                    &[(q_dim * 2 * h) as u64, k as u64],
                    &pattern(q_dim * 2 * h * k, 23, 0.2),
                )
            });
            let mut out = Tensor::zeros(&charges, a, msg_t.extents()).unwrap();
            let point = measure::<message_gate_mix_norm::Entry>(
                &device,
                message_gate_mix_norm::Spec {
                    a,
                    w: a,
                    nw: a,
                    interleaved,
                    has_gain: false,
                    has_gain_sep: k == 0,
                    has_forget_sep: k == 0,
                    has_low: k > 0,
                    has_w_gain_inter: interleaved,
                    has_w_gain_sep: separate,
                    has_w_forget_sep: separate,
                    precision: PrecisionContract::default_fidelity_margin(),
                },
                message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: None,
                    gain_sep: gain.as_ref(),
                    forget_sep: forget.as_ref(),
                    low: low.as_ref(),
                    w_gain_inter: both.as_ref(),
                    w_gain_sep: gain_sep.as_ref(),
                    w_forget_sep: forget_sep.as_ref(),
                    norm: &norm_t,
                    eps,
                    out: &mut out,
                },
                k,
            );
            let calls = if m > 100 { 20usize } else { 200usize };
            point.submit(calls).unwrap().wait().unwrap();
            let mut seconds = (0..15)
                .map(|_| point.submit(calls).unwrap().seconds().unwrap() / calls as f64)
                .collect::<Vec<_>>();
            seconds.sort_by(f64::total_cmp);
            eprintln!(
                "message_gate_mix_norm(Q={q_dim}, QD={qd}, M={m}, H={h}, K={k}): median {:.1} us (least {:.1} us)",
                1e6 * seconds[7],
                1e6 * seconds[0],
            );
        }

        for &(m, h, k) in &[
            (3821usize, 2304usize, 64usize),
            (3821, 2304, 128),
            (1, 2304, 0),
            (1, 2304, 64),
        ] {
            let dest_t = f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 31, 1.5));
            let msg_t = f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 37, 1.2));
            let gain = (k == 0)
                .then(|| f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 41, 1.)));
            let forget = (k == 0)
                .then(|| f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 43, 1.)));
            let low = (k > 0)
                .then(|| bf16_tensor(&device, &[m as u64, k as u64], &pattern(m * k, 41, 0.4)));
            let wg = (k > 0)
                .then(|| bf16_tensor(&device, &[h as u64, k as u64], &pattern(h * k, 43, 0.2)));
            let wf = (k > 0)
                .then(|| bf16_tensor(&device, &[h as u64, k as u64], &pattern(h * k, 47, 0.2)));
            let mut out = Tensor::zeros(&charges, Element::f32(), msg_t.extents()).unwrap();
            let point = measure::<message_gate_mix::Entry>(
                &device,
                message_gate_mix::Spec {
                    a,
                    w: a,
                    has_gain: k == 0,
                    has_forget: k == 0,
                    has_low: k > 0,
                    has_w_gain: k > 0,
                    has_w_forget: k > 0,
                    precision: PrecisionContract::default_fidelity_margin(),
                },
                message_gate_mix::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: gain.as_ref(),
                    forget: forget.as_ref(),
                    low: low.as_ref(),
                    w_gain: wg.as_ref(),
                    w_forget: wf.as_ref(),
                    out: &mut out,
                },
                k,
            );
            let calls = if m > 100 { 20usize } else { 200usize };
            point.submit(calls).unwrap().wait().unwrap();
            let mut seconds = (0..15)
                .map(|_| point.submit(calls).unwrap().seconds().unwrap() / calls as f64)
                .collect::<Vec<_>>();
            seconds.sort_by(f64::total_cmp);
            eprintln!(
                "message_gate_mix(M={m}, H={h}, K={k}): median {:.1} us (least {:.1} us)",
                1e6 * seconds[7],
                1e6 * seconds[0],
            );
        }
    }
}

#[test]
fn rms_concat_project_parity() {
    let to_bf16 = |v: f32| -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    };
    let from_bf16 = |b: u16| -> f32 { f32::from_bits((b as u32) << 16) };
    let eps = 1e-6f32;
    for device in devices() {
        let charges = Charges::tally(&device);
        for &(qa, q, m, h, r) in &[
            (1usize, 1, 37, 256, 64),
            (1, 3, 37, 256, 64),
            (3, 3, 21, 128, 64),
        ] {
            let a_vals = pattern(qa * m * h, 101 + (q as u32), 1.5);
            let b_vals = pattern(q * m * h, 203 + (qa as u32), 1.5);
            let w_vals = pattern(q * r * 2 * h, 307 + (h as u32), 0.2);

            let mut expected = vec![0.0f32; m * q * r];
            for qi in 0..q {
                let qai = if qa == 1 { 0 } else { qi };
                for row in 0..m {
                    let a_off = (qai * m + row) * h;
                    let b_off = (qi * m + row) * h;
                    let sq_a: f32 = a_vals[a_off..a_off + h].iter().map(|v| v * v).sum();
                    let sq_b: f32 = b_vals[b_off..b_off + h].iter().map(|v| v * v).sum();
                    let inv_a = 1.0f32 / (sq_a / h as f32 + eps).sqrt();
                    let inv_b = 1.0f32 / (sq_b / h as f32 + eps).sqrt();
                    for ri in 0..r {
                        let w_off = (qi * r + ri) * 2 * h;
                        let (mut dot_a, mut dot_b) = (0.0f32, 0.0f32);
                        for hi in 0..h {
                            let na = from_bf16(to_bf16(a_vals[a_off + hi] * inv_a));
                            let nb = from_bf16(to_bf16(b_vals[b_off + hi] * inv_b));
                            let wa = from_bf16(to_bf16(w_vals[w_off + hi]));
                            let wb = from_bf16(to_bf16(w_vals[w_off + h + hi]));
                            dot_a += na * wa;
                            dot_b += nb * wb;
                        }
                        expected[row * q * r + qi * r + ri] = from_bf16(to_bf16(dot_a + dot_b));
                    }
                }
            }

            let a_t = f32_tensor(&device, &[qa as u64, m as u64, h as u64], &a_vals);
            let b_t = f32_tensor(&device, &[q as u64, m as u64, h as u64], &b_vals);
            let w_t = bf16_tensor(&device, &[q as u64, r as u64, (2 * h) as u64], &w_vals);
            let mut out_t =
                Tensor::zeros(&charges, Element::bf16(), &[m as u64, (q * r) as u64]).unwrap();
            check::<rms_concat_project::Entry>(
                &device,
                &rms_concat_project::Spec {
                    a: Element::bf16(),
                    w: Element::bf16(),
                    precision: PrecisionContract::Exact,
                },
                &rms_concat_project::Args {
                    a: &a_t,
                    b: &b_t,
                    weight: &w_t,
                    eps: eps,
                    out: &mut out_t,
                },
                &[],
            );
            assert_close(
                &format!(
                    "rms_concat_project({:?}, QA={qa}, Q={q}, M={m}, H={h}, R={r})",
                    device.backend()
                ),
                &read_bf16(&out_t),
                &expected,
                5e-2,
                2e-2,
            );
        }

        // Edge case (a): large-magnitude overflow guard (`a ~ 1e17, b = 0, W_a ~ 1e22`).
        // Unnormalized `a @ W_a^T` would overflow F32 (`1e39 -> +inf`), whereas
        // normalizing before BF16 quantization produces finite exact output.
        {
            let (qa, q, m, h, r) = (1usize, 1usize, 4usize, 64usize, 64usize);
            let a_vals = vec![1.0e17f32; qa * m * h];
            let b_vals = vec![0.0f32; q * m * h];
            let mut w_vals = vec![0.0f32; q * r * 2 * h];
            for ri in 0..r {
                w_vals[ri * 2 * h] = 1.0e22f32;
            }
            let a_t = f32_tensor(&device, &[qa as u64, m as u64, h as u64], &a_vals);
            let b_t = f32_tensor(&device, &[q as u64, m as u64, h as u64], &b_vals);
            let w_t = bf16_tensor(&device, &[q as u64, r as u64, (2 * h) as u64], &w_vals);
            let mut out_t =
                Tensor::zeros(&charges, Element::bf16(), &[m as u64, (q * r) as u64]).unwrap();
            check::<rms_concat_project::Entry>(
                &device,
                &rms_concat_project::Spec {
                    a: Element::bf16(),
                    w: Element::bf16(),
                    precision: PrecisionContract::Exact,
                },
                &rms_concat_project::Args {
                    a: &a_t,
                    b: &b_t,
                    weight: &w_t,
                    eps: eps,
                    out: &mut out_t,
                },
                &[],
            );
            let got = read_bf16(&out_t);
            let exp_val = from_bf16(to_bf16(1.0e22f32));
            for (idx, &v) in got.iter().enumerate() {
                assert!(
                    v.is_finite(),
                    "overflow case produced non-finite value at {idx}: {v}"
                );
                assert!(
                    (v - exp_val).abs() <= exp_val.abs() * 2e-2,
                    "overflow case mismatch at {idx}: got={v}, expected={exp_val}"
                );
            }
        }

        // Edge case (b): ordinary-magnitude post-normalization BF16 cancellation
        // (`a = [1.0, 1.004, 0.8 x 62], b = 0, W_a = [1.0, -1.0, 0 x 62], H = 64, eps = 1e-5`).
        {
            let (qa, q, m, h, r) = (1usize, 1usize, 2usize, 64usize, 64usize);
            let mut a_vals = vec![0.8f32; qa * m * h];
            for row in 0..m {
                a_vals[row * h] = 1.0f32;
                a_vals[row * h + 1] = 1.004f32;
            }
            let b_vals = vec![0.0f32; q * m * h];
            let mut w_vals = vec![0.0f32; q * r * 2 * h];
            for ri in 0..r {
                w_vals[ri * 2 * h] = 1.0f32;
                w_vals[ri * 2 * h + 1] = -1.0f32;
            }
            let a_t = f32_tensor(&device, &[qa as u64, m as u64, h as u64], &a_vals);
            let b_t = f32_tensor(&device, &[q as u64, m as u64, h as u64], &b_vals);
            let w_t = bf16_tensor(&device, &[q as u64, r as u64, (2 * h) as u64], &w_vals);
            let mut out_t =
                Tensor::zeros(&charges, Element::bf16(), &[m as u64, (q * r) as u64]).unwrap();
            check::<rms_concat_project::Entry>(
                &device,
                &rms_concat_project::Spec {
                    a: Element::bf16(),
                    w: Element::bf16(),
                    precision: PrecisionContract::Exact,
                },
                &rms_concat_project::Args {
                    a: &a_t,
                    b: &b_t,
                    weight: &w_t,
                    eps: 1e-5,
                    out: &mut out_t,
                },
                &[],
            );
            let got = read_bf16(&out_t);
            let sq_a: f32 = a_vals[..h].iter().map(|v| v * v).sum();
            let inv_a = 1.0f32 / (sq_a / h as f32 + 1e-5f32).sqrt();
            let na0 = from_bf16(to_bf16(1.0f32 * inv_a));
            let na1 = from_bf16(to_bf16(1.004f32 * inv_a));
            let exp_val = from_bf16(to_bf16(na0 - na1));
            for (idx, &v) in got.iter().enumerate() {
                assert!(
                    (v - exp_val).abs() <= 1e-6,
                    "cancellation case mismatch on {:?} at {idx}: got={v}, expected={exp_val} (na0={na0}, na1={na1})",
                    device.backend()
                );
            }
        }

        // The authored computation adds two separate F32 dots. Finite
        // opposite dots cancel. When each dot overflows, +inf plus -inf
        // is NaN. The retired alternating order cancelled both cases.
        for magnitude in [1.0e36f32, 1.0e38f32] {
            let (qa, q, m, h, r) = (1usize, 1usize, 2usize, 64usize, 64usize);
            let a_vals = vec![1.0f32; qa * m * h];
            let b_vals = vec![1.0f32; q * m * h];
            let mut w_vals = vec![0.0f32; q * r * 2 * h];
            let w_pos = bf16_round(magnitude);
            let w_neg = -w_pos;
            for ri in 0..r {
                for hi in 0..h {
                    w_vals[ri * 2 * h + hi] = w_pos;
                    w_vals[ri * 2 * h + h + hi] = w_neg;
                }
            }
            let a_t = f32_tensor(&device, &[qa as u64, m as u64, h as u64], &a_vals);
            let b_t = f32_tensor(&device, &[q as u64, m as u64, h as u64], &b_vals);
            let w_t = bf16_tensor(&device, &[q as u64, r as u64, (2 * h) as u64], &w_vals);
            let mut out_t =
                Tensor::zeros(&charges, Element::bf16(), &[m as u64, (q * r) as u64]).unwrap();
            check::<rms_concat_project::Entry>(
                &device,
                &rms_concat_project::Spec {
                    a: Element::bf16(),
                    w: Element::bf16(),
                    precision: PrecisionContract::Exact,
                },
                &rms_concat_project::Args {
                    a: &a_t,
                    b: &b_t,
                    weight: &w_t,
                    eps: 1e-5,
                    out: &mut out_t,
                },
                &[],
            );
            let got = read_bf16(&out_t);
            for (idx, &v) in got.iter().enumerate() {
                if magnitude == 1.0e38f32 {
                    assert!(
                        v.is_nan(),
                        "separate overflowed dots on {:?} at {idx}: got {v}",
                        device.backend()
                    );
                } else {
                    assert_eq!(
                        v,
                        0.0,
                        "finite dot cancellation on {:?} at {idx}",
                        device.backend()
                    );
                }
            }
        }
    }
}

#[test]
fn block_attn_res_mix_multi_query_and_norm_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        // 1. Multi-query single-CTA SMEM-cached `block_attn_res_mix` (Q = 16 > 4).
        {
            let (s, m, h, q) = (8usize, 4usize, 256usize, 16usize);
            let eps = 1e-6f32;
            let scale = 1.0f32;
            let sources = pattern(s * m * h, 101, 1.3);
            let queries = pattern(q * h, 103, 0.9);
            let mut expected = vec![0.0f32; q * m * h];
            for qi in 0..q {
                for row in 0..m {
                    let mut inv = vec![0.0f64; s];
                    let mut logits = vec![0.0f64; s];
                    let mut max_l = f64::NEG_INFINITY;
                    for si in 0..s {
                        let mut sq = 0.0f64;
                        let mut dot = 0.0f64;
                        for hi in 0..h {
                            let v = f64::from(sources[(si * m + row) * h + hi]);
                            let qv = f64::from(queries[qi * h + hi]);
                            sq += v * v;
                            dot += qv * v;
                        }
                        inv[si] = 1.0 / (sq / h as f64 + f64::from(eps)).sqrt();
                        logits[si] = dot * inv[si] * f64::from(scale);
                        max_l = max_l.max(logits[si]);
                    }
                    let mut total = 0.0f64;
                    let mut w = vec![0.0f64; s];
                    for si in 0..s {
                        w[si] = (logits[si] - max_l).exp();
                        total += w[si];
                    }
                    for hi in 0..h {
                        let mut acc = 0.0f64;
                        for si in 0..s {
                            acc += (w[si] / total) * f64::from(sources[(si * m + row) * h + hi]);
                        }
                        expected[(qi * m + row) * h + hi] = acc as f32;
                    }
                }
            }
            let src_t = f32_tensor(&device, &[s as u64, m as u64, h as u64], &sources);
            let q_t = f32_tensor(&device, &[q as u64, h as u64], &queries);
            let mut out_t =
                Tensor::zeros(&charges, Element::f32(), &[q as u64, m as u64, h as u64]).unwrap();
            check::<block_attn_res_mix::Entry>(
                &device,
                &block_attn_res_mix::Spec {
                    normalize_values: false,
                    precision: PrecisionContract::Exact,
                },
                &block_attn_res_mix::Args {
                    sources: &src_t,
                    queries: &q_t,
                    eps,
                    scale,
                    out: &mut out_t,
                },
                &[],
            );
            assert_close(
                &format!("block_attn_res_mix_q16({:?})", device.backend()),
                &read_f32(&out_t),
                &expected,
                1e-4,
                1e-4,
            );
        }

        // 2. Fused `block_attn_res_mix_norm`: fast aligned shapes (H=256, H=2304),
        // non-fast unaligned shape (H=65), and multiple (NW, A) element pairs.
        for &(s, m, h, q, ng, norm_v) in &[
            (6usize, 4usize, 256usize, 1usize, 1usize, 0i32),
            (8, 4, 256, 3, 1, 0),
            (10, 4, 256, 3, 3, 1),
            (10, 3, 2304, 3, 3, 0),
            (6, 3, 65, 1, 1, 0),
            (8, 3, 65, 3, 3, 1),
        ] {
            let mix_eps = 1e-6f32;
            let norm_eps = 1e-5f32;
            let scale = 0.5f32;
            let sources = pattern(s * m * h, 107 + q as u32, 1.4);
            let queries = pattern(q * h, 109 + ng as u32, 0.8);
            let norm = pattern(ng * h, 113 + s as u32, 1.2);

            let mut expected = vec![0.0f32; q * m * h];
            for qi in 0..q {
                let nr = if ng == 1 { 0 } else { qi };
                for row in 0..m {
                    let mut inv = vec![0.0f64; s];
                    let mut logits = vec![0.0f64; s];
                    let mut max_l = f64::NEG_INFINITY;
                    for si in 0..s {
                        let mut sq = 0.0f64;
                        let mut dot = 0.0f64;
                        for hi in 0..h {
                            let v = f64::from(sources[(si * m + row) * h + hi]);
                            let qv = f64::from(queries[qi * h + hi]);
                            sq += v * v;
                            dot += qv * v;
                        }
                        inv[si] = 1.0 / (sq / h as f64 + f64::from(mix_eps)).sqrt();
                        logits[si] = dot * inv[si] * f64::from(scale);
                        max_l = max_l.max(logits[si]);
                    }
                    let mut total = 0.0f64;
                    let mut w = vec![0.0f64; s];
                    for si in 0..s {
                        w[si] = (logits[si] - max_l).exp();
                        total += w[si];
                    }
                    let mut mixed = vec![0.0f64; h];
                    let mut sq_out = 0.0f64;
                    for hi in 0..h {
                        let mut acc = 0.0f64;
                        for si in 0..s {
                            let c = if norm_v != 0 {
                                (w[si] / total) * inv[si]
                            } else {
                                w[si] / total
                            };
                            acc += c * f64::from(sources[(si * m + row) * h + hi]);
                        }
                        mixed[hi] = acc;
                        sq_out += acc * acc;
                    }
                    let inv_out = 1.0 / (sq_out / h as f64 + f64::from(norm_eps)).sqrt();
                    for hi in 0..h {
                        let val = (mixed[hi] * inv_out) * f64::from(norm[nr * h + hi]);
                        expected[(qi * m + row) * h + hi] = val as f32;
                    }
                }
            }

            let src_t = f32_tensor(&device, &[s as u64, m as u64, h as u64], &sources);
            let q_t = f32_tensor(&device, &[q as u64, h as u64], &queries);
            let n_t = f32_tensor(&device, &[ng as u64, h as u64], &norm);
            let mut out_t =
                Tensor::zeros(&charges, Element::bf16(), &[q as u64, m as u64, h as u64]).unwrap();
            check::<block_attn_res_mix_norm::Entry>(
                &device,
                &block_attn_res_mix_norm::Spec {
                    a: out_t.element(),
                    nw: n_t.element(),
                    normalize_values: norm_v != 0,
                    precision: PrecisionContract::Exact,
                },
                &block_attn_res_mix_norm::Args {
                    sources: &src_t,
                    queries: &q_t,
                    norm: &n_t,
                    mix_eps,
                    scale,
                    norm_eps,
                    out: &mut out_t,
                },
                &[],
            );
            assert_close(
                &format!(
                    "block_attn_res_mix_norm_f32_bf16({:?}, H={h}, Q={q}, NG={ng}, nv={norm_v})",
                    device.backend()
                ),
                &read_bf16(&out_t),
                &expected,
                2e-2,
                2e-2,
            );

            if h == 65 && q == 3 {
                let n_bf16 = bf16_tensor(&device, &[ng as u64, h as u64], &norm);
                let mut out_bb =
                    Tensor::zeros(&charges, Element::bf16(), &[q as u64, m as u64, h as u64])
                        .unwrap();
                check::<block_attn_res_mix_norm::Entry>(
                    &device,
                    &block_attn_res_mix_norm::Spec {
                        a: out_bb.element(),
                        nw: n_bf16.element(),
                        normalize_values: norm_v != 0,
                        precision: PrecisionContract::Exact,
                    },
                    &block_attn_res_mix_norm::Args {
                        sources: &src_t,
                        queries: &q_t,
                        norm: &n_bf16,
                        mix_eps,
                        scale,
                        norm_eps,
                        out: &mut out_bb,
                    },
                    &[],
                );
                assert_close(
                    &format!(
                        "block_attn_res_mix_norm_bf16_bf16({:?}, H={h}, Q={q})",
                        device.backend()
                    ),
                    &read_bf16(&out_bb),
                    &expected,
                    3e-2,
                    3e-2,
                );

                let mut out_f16 =
                    Tensor::zeros(&charges, Element::f16(), &[q as u64, m as u64, h as u64])
                        .unwrap();
                check::<block_attn_res_mix_norm::Entry>(
                    &device,
                    &block_attn_res_mix_norm::Spec {
                        a: out_f16.element(),
                        nw: n_t.element(),
                        normalize_values: norm_v != 0,
                        precision: PrecisionContract::Exact,
                    },
                    &block_attn_res_mix_norm::Args {
                        sources: &src_t,
                        queries: &q_t,
                        norm: &n_t,
                        mix_eps,
                        scale,
                        norm_eps,
                        out: &mut out_f16,
                    },
                    &[],
                );
                assert_close(
                    &format!(
                        "block_attn_res_mix_norm_f32_f16({:?}, H={h}, Q={q})",
                        device.backend()
                    ),
                    &read_f16(&out_f16),
                    &expected,
                    2e-2,
                    2e-2,
                );
            }
        }
    }
}
